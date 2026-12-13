"""Compare CSI preprocessing variants using recording-level cross-validation."""

import argparse
import csv
import json
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "signal"))
from csi_demo import BINS, decode_packet, denoise, hampel, plt, sanitize

LABELS = ("empty", "standing", "walking")
VARIANTS = ("baseline", "filtered_amplitude", "filtered_amplitude_phase")
STEP = 0.04
WINDOW = 50
HOP = 25
CONTEXT = 112
LEVEL = 4
MAX_GAP = 0.20
SEED = 42


def amplitude_features(amplitude, rssi):
    motion = np.abs(np.diff(amplitude, axis=0))
    mean_motion = motion.mean(axis=1)
    return np.r_[rssi.mean(), rssi.std(), mean_motion.mean(), mean_motion.std(),
                 amplitude.mean(axis=0), amplitude.std(axis=0), motion.mean(axis=0)]


def load_recording(path):
    packets = []
    timestamps = []
    rssi = []
    skipped = 0
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            packet = decode_packet(row)
            if packet is None or np.any(packet == 0):
                skipped += 1
                continue
            packets.append(packet)
            timestamps.append(float(row["pc_elapsed_s"]))
            rssi.append(float(row["rssi"]))
    if not packets:
        raise ValueError(f"{path.name}: no valid CSI packets")
    return np.asarray(packets), np.asarray(timestamps), np.asarray(rssi), skipped


def recording_features(path):
    csi, time, rssi, skipped = load_recording(path)
    if not np.isfinite(time).all() or np.any(np.diff(time) < 0):
        raise ValueError(f"{path.name}: expected nondecreasing timestamps")
    time, keep = np.unique(time, return_index=True)
    skipped += len(csi) - len(keep)
    csi = csi[keep]
    rssi = rssi[keep]
    _, _, phase = sanitize(csi)
    signal = np.column_stack((np.abs(csi), phase, rssi))
    rows = {variant: [] for variant in VARIANTS}
    breaks = np.flatnonzero(np.diff(time) > MAX_GAP) + 1
    for indices in np.split(np.arange(len(time)), breaks):
        segment_time = time[indices]
        grid = np.arange(segment_time[0], segment_time[-1], STEP)
        if len(grid) < CONTEXT:
            continue
        regular = np.column_stack([
            np.interp(grid, segment_time, series) for series in signal[indices].T
        ])
        for end in range(CONTEXT, len(grid) + 1, HOP):
            context = regular[end - CONTEXT:end]
            window = context[-WINDOW:]
            raw_amp = window[:, :len(BINS)]
            rssi_window = window[:, -1]
            filtered, _ = hampel(context[:, :-1])
            filtered = denoise(filtered, LEVEL)[-WINDOW:]
            amp = filtered[:, :len(BINS)]
            phi = filtered[:, len(BINS):]
            baseline = amplitude_features(raw_amp, rssi_window)
            filtered_amp = amplitude_features(amp, rssi_window)
            filtered_phase = np.r_[phi.std(axis=0), np.abs(np.diff(phi, axis=0)).mean(axis=0)]
            rows["baseline"].append(baseline)
            rows["filtered_amplitude"].append(filtered_amp)
            rows["filtered_amplitude_phase"].append(np.r_[filtered_amp, filtered_phase])
    if not rows["baseline"]:
        raise ValueError(f"{path.name}: no contiguous span covers {CONTEXT} grid samples")
    return {variant: np.stack(values) for variant, values in rows.items()}, skipped


def fit_model(features, labels):
    model = RandomForestClassifier(n_estimators=200, random_state=SEED,
                                   class_weight="balanced", n_jobs=-1)
    return model.fit(features, labels)


def evaluate(recordings, folds, variant):
    def stack(indices):
        features = [recordings[index][2][variant] for index in indices]
        labels = [np.repeat(recordings[index][0], len(values))
                  for index, values in zip(indices, features)]
        return np.concatenate(features), np.concatenate(labels)

    all_actual = []
    all_predicted = []
    fold_scores = []
    for train_indices, test_indices in folds:
        x_train, y_train = stack(train_indices)
        x_test, y_test = stack(test_indices)
        predicted = fit_model(x_train, y_train).predict(x_test)
        all_actual.extend(y_test)
        all_predicted.extend(predicted)
        fold_scores.append(balanced_accuracy_score(y_test, predicted))

    matrix = confusion_matrix(all_actual, all_predicted, labels=LABELS)
    x_all, y_all = stack(range(len(recordings)))
    metrics = {
        "feature_count": x_all.shape[1],
        "balanced_accuracy": balanced_accuracy_score(all_actual, all_predicted),
        "macro_f1": f1_score(all_actual, all_predicted, average="macro"),
        "fold_balanced_accuracy": fold_scores,
        "recall": dict(zip(LABELS, (matrix.diagonal() / matrix.sum(axis=1)).tolist())),
        "confusion_matrix": matrix.tolist(),
    }
    return metrics, fit_model(x_all, y_all)


def plot_results(results, output):
    fig, axes = plt.subplots(1, 3, figsize=(11, 4), layout="constrained")
    titles = ("Amplitude baseline", "Filtered amplitude", "Filtered amplitude + phase")
    for ax, title, metrics in zip(axes, titles, results.values()):
        counts = np.asarray(metrics["confusion_matrix"])
        normalized = counts / counts.sum(axis=1, keepdims=True)
        image = ax.imshow(normalized, cmap="Blues", vmin=0, vmax=1)
        for row, col in np.ndindex(counts.shape):
            ax.text(col, row, str(counts[row, col]), ha="center", va="center",
                    color="white" if normalized[row, col] > 0.5 else "black")
        ax.set_xticks(range(len(LABELS)), LABELS, rotation=25)
        ax.set_yticks(range(len(LABELS)), LABELS)
        ax.set_xlabel("Predicted")
        ax.set_title(f'{title}\nBalanced accuracy {metrics["balanced_accuracy"]:.1%}')
    axes[0].set_ylabel("Actual")
    fig.colorbar(image, ax=axes, label="Share of actual class", shrink=0.7)
    fig.savefig(output / "confusion_matrices.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/study_room")
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("results"))
    args = parser.parse_args()
    recordings = []
    skipped_packets = {}
    for label in LABELS:
        paths = sorted((args.data / label).glob("*.csv"))
        if len(paths) < 5:
            raise ValueError(f"{label}: need at least five recordings for five folds")
        for path in paths:
            features, skipped = recording_features(path)
            recordings.append((label, path.name, features))
            skipped_packets[path.name] = skipped
            print(f"{path.name}: {len(features['baseline'])} windows", flush=True)

    labels = [recording[0] for recording in recordings]
    folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
                 .split(recordings, labels))
    args.output.mkdir(parents=True, exist_ok=True)
    config = {"subcarriers": BINS.tolist(), "step_s": STEP, "window_samples": WINDOW,
              "hop_samples": HOP, "context_samples": CONTEXT, "wavelet": "sym4",
              "dwt_level": LEVEL, "max_gap_s": MAX_GAP, "hampel_radius": 5,
              "hampel_threshold_sigma": 3, "seed": SEED}
    results = {}
    for variant in VARIANTS:
        metrics, model = evaluate(recordings, folds, variant)
        results[variant] = metrics
        joblib.dump({"model": model, "variant": variant, "config": config},
                    args.output / f"{variant}.joblib")
        print(f'{variant}: balanced accuracy {metrics["balanced_accuracy"]:.2%}', flush=True)

    summary = {
        "config": config,
        "labels": LABELS,
        "recordings_per_label": {label: labels.count(label) for label in LABELS},
        "skipped_packets_by_recording": skipped_packets,
        "windows_per_recording": {name: len(features["baseline"])
                                  for _, name, features in recordings},
        "test_recordings_by_fold": [[recordings[index][1] for index in test]
                                    for _, test in folds],
        "variants": results,
    }
    (args.output / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n",
                                             encoding="utf-8")
    plot_results(results, args.output)


if __name__ == "__main__":
    main()
