"""Compare ESPectre-inspired CV and Hampel features on the study-room split."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from experiment import OUT, TOOLS, signal
from csi.training import report


HT_BINS = np.sort((signal.HTLTF_ACTIVE_IDX + 32) % 64)
HT_ORDER = np.argsort((signal.HTLTF_ACTIVE_IDX + 32) % 64)
SELECTED = [4, 8, 13, 18, 23, 28, 36, 41, 46, 51, 56, 60]
SELECTED_COLUMNS = np.searchsorted(HT_BINS, SELECTED)
NEIGHBORHOODS = [
    np.abs(HT_BINS - np.clip(bin_id, 6, 58)) <= 2 for bin_id in SELECTED
]
CV_NAMES = ["turb_autocorr_40ms", "turb_iqr_over_mean_aggr"]


def cv(amplitude):
    return amplitude.std(axis=1) / np.maximum(amplitude.mean(axis=1), signal.EPS)


def hampel(series):
    """Causal seven-sample Hampel on the scalar stream, using raw history."""
    filtered = series.copy()
    for i in range(2, len(series)):
        history = series[max(0, i - 6):i + 1]
        median = np.median(history)
        mad = np.median(np.abs(history - median))
        if mad > 1e-6 and abs(series[i] - median) > 5 * 1.4826 * mad:
            filtered[i] = median
    return filtered


def turbulence_features(turbulence, aggregated):
    centered = turbulence - turbulence.mean()
    denominator = np.dot(centered, centered)
    autocorr = np.dot(centered[:-1], centered[1:]) / max(denominator, signal.EPS)
    q25, q75 = np.quantile(aggregated, [0.25, 0.75])
    relative_iqr = (q75 - q25) / max(abs(aggregated.mean()), signal.EPS)
    return autocorr, relative_iqr


def evaluate(frame, phase1, phase2):
    y = frame.label.map(signal.LABELS).to_numpy()
    present = y != 0
    predicted_present = phase1.predict_proba(frame[list(phase1.feature_names_in_)])[:, 1] >= 0.5
    predicted_action = phase2.predict(frame[list(phase2.feature_names_in_)])
    return {
        "phase1": report(present, predicted_present, [0, 1], ["empty", "present"]),
        "phase2_true_presence": report(y[present], predicted_action[present],
                                       [1, 2], ["standing", "walking"]),
        "end_to_end": report(y, np.where(predicted_present, predicted_action, 0),
                             [0, 1, 2], list(signal.LABELS)),
        "windows": len(y),
        "sessions": int(frame.session_id.nunique()),
    }


def run():
    previous = TOOLS / "reports/latex_rf"
    manifest = signal.read_manifest(previous / "Data_study_room.csv")
    meta = json.loads((previous / "Data_study_room_features/metadata.json").read_text())
    fs = meta["fs_hz"]
    if meta["layout"] != "ht20_256" or fs != 25:
        raise ValueError("Expected study-room layout ht20_256 and 25 Hz grid")
    recordings = {}
    for row in manifest.itertuples():
        path = TOOLS / "Data_study_room" / row.label / Path(row.rx_csv).name
        segments = signal._dataset_segments(path, meta["layout"], fs,
                                            meta["time_column"], meta["time_scale"], 2)
        recordings[row.session_id] = []
        for times, amplitudes in segments:
            ht = amplitudes[:, signal.LLTF_N:][:, HT_ORDER]
            ht = ht / np.maximum(ht.mean(axis=1, keepdims=True), signal.EPS)
            aggregated = np.column_stack([ht[:, mask].mean(axis=1) for mask in NEIGHBORHOODS])
            normal_cv, aggregated_cv = cv(ht[:, SELECTED_COLUMNS]), cv(aggregated)
            recordings[row.session_id].append(
                (times, ht, normal_cv, aggregated_cv, hampel(normal_cv), hampel(aggregated_cv)))

    empty = [
        np.median(np.concatenate([segment[1] for segment in recordings[row.session_id]]), axis=0)
        for row in manifest.itertuples() if row.split == "train" and row.label == "empty"
    ]
    baseline = np.median(empty, axis=0)
    output = OUT / "espectre"
    output.mkdir(exist_ok=True)
    metrics = {"settings": dict(fs_hz=fs, window_s=meta["window_s"], step_s=meta["step_s"],
                                layout="HT-LTF from ht20_256", seed=42, trees=400,
                                baseline="Training empty only", lag_ms=40,
                                hampel_samples=7, hampel_mad=5)}
    for mode in ("cv", "cv_hampel"):
        rows = []
        for row in manifest.itertuples():
            for times, ht, raw, aggr_raw, clean, aggr_clean in recordings[row.session_id]:
                turb, aggr = (clean, aggr_clean) if mode == "cv_hampel" else (raw, aggr_raw)
                for window in signal.window_slices(len(times), fs, meta["window_s"], meta["step_s"]):
                    features = signal.extract_two_phase_features(ht[window], baseline, fs)
                    values = [*features, *turbulence_features(turb[window], aggr[window])]
                    rows.append(dict(zip(signal.ALL_FEATURE_NAMES + CV_NAMES, values),
                                     session_id=row.session_id, split=row.split, label=row.label,
                                     window_center_s=times[window].mean()))
        frame = pd.DataFrame(rows)
        if set(frame.session_id) != set(manifest.session_id):
            raise ValueError("Recording without windows")
        frame.to_csv(output / f"{mode}_features.csv", index=False)
        training = frame[frame.split == "train"]
        target = training.label.map(signal.LABELS)
        present = target != 0
        params = dict(n_estimators=400, random_state=42, class_weight="balanced", n_jobs=-1)
        phase1 = RandomForestClassifier(max_depth=5, **params)
        phase2 = RandomForestClassifier(max_depth=7, **params)
        phase1.fit(training[signal.FEATURE_NAMES + CV_NAMES], present)
        phase2.fit(training.loc[present, signal.MOTION_FEATURE_NAMES + CV_NAMES], target[present])
        metrics[mode] = {split: evaluate(frame[frame.split == split], phase1, phase2)
                         for split in ("val", "test")}
        joblib.dump(dict(phase1=phase1, phase2=phase2, baseline=baseline,
                         settings=metrics["settings"], mode=mode), output / f"{mode}.joblib")
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")


if __name__ == "__main__":
    run()
