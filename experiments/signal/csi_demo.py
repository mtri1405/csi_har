"""Run the CSI preprocessing experiment on one ESP32 HT20 action capture."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
import numpy as np
import pywt

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CAPTURE = ROOT / "data/study_room/walking/walking_1795868273371812200.csv"
# First LLTF block, in signed frequency order. Match har.pipeline.ACTIVE.
BINS = np.r_[np.arange(-26, 0), np.arange(2, 27)]


def decode_packet(row):
    if row["type"] != "CSI_DATA" or row["cwb"] != "0":
        return None
    raw = json.loads(row["data"])
    if len(raw) < 128 or len(raw) != int(row["len"]):
        return None
    iq = np.asarray(raw[:128], dtype=float).reshape(64, 2)[BINS % 64]
    return iq[:, 1] + 1j * iq[:, 0]


def load_capture(path):
    packets = []
    timestamps = []
    skipped = 0
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            packet = decode_packet(row)
            if packet is None:
                skipped += 1
                continue
            packets.append(packet)
            timestamps.append(float(row["pc_elapsed_s"]))
    csi = np.asarray(packets)
    if len(csi) < 56:
        raise ValueError("At least 56 HT20 packets are needed for sym4 level 3.")
    if np.any(np.abs(csi) == 0):
        raise ValueError("Capture contains zero-valued active bins with undefined phase.")
    return csi, np.asarray(timestamps), skipped


def sanitize(csi):
    raw = np.angle(csi)
    unwrapped = np.unwrap(raw, axis=1)
    slope = (unwrapped[:, -1] - unwrapped[:, 0]) / (BINS[-1] - BINS[0])
    offset = unwrapped.mean(axis=1)
    sanitized = unwrapped - slope[:, None] * BINS - offset[:, None]
    return raw, unwrapped, sanitized


def hampel(signal, radius=5):
    filtered = signal.copy()
    flagged = np.zeros_like(signal, dtype=bool)
    for t in range(radius, len(signal) - radius):
        window = signal[t - radius:t + radius + 1]
        median = np.median(window, axis=0)
        sigma = 1.4826 * np.median(np.abs(window - median), axis=0)
        flagged[t] = np.abs(signal[t] - median) > 3 * sigma
        filtered[t, flagged[t]] = median[flagged[t]]
    return filtered, flagged


def denoise(signal, level):
    coefficients = pywt.wavedec(signal, "sym4", mode="symmetric", level=level, axis=0)
    finest = coefficients[-1]
    sigma = np.median(np.abs(finest - np.median(finest, axis=0)), axis=0) / 0.67449
    threshold = sigma * np.sqrt(2 * np.log(len(signal)))
    details = [
        np.sign(detail) * np.maximum(np.abs(detail) - threshold, 0)
        for detail in coefficients[1:]
    ]
    return pywt.waverec([coefficients[0], *details], "sym4", mode="symmetric", axis=0)[:len(signal)]


def save_plots(out, raw, unwrapped, phase_stages, amp_stages, phase_flags, amp_flags):
    sanitized, _, phase_dwt = phase_stages
    packet = len(raw) // 2
    fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True, layout="constrained")
    axes[0].plot(BINS, raw[packet], ".-", label="Wrapped")
    axes[0].plot(BINS, unwrapped[packet], ".-", label="Unwrapped")
    axes[0].legend()
    axes[0].set_title(f"PhaseFi across subcarriers | packet {packet}")
    axes[1].plot(BINS, sanitized[packet], ".-", color="tab:green")
    axes[1].set_title("After linear sanitization")
    axes[1].set_xlabel("Signed LLTF subcarrier index")
    for ax in axes:
        ax.set_ylabel("Phase (rad)")
        ax.grid(alpha=0.25)
    fig.savefig(out / "01_phase_sanitization.png", dpi=150)
    plt.close(fig)

    for filename, stages, flags, ylabel, first_label in (
        ("02_phase_over_packets.png", phase_stages, phase_flags, "Phase (rad)", "PhaseFi"),
        ("03_amplitude_over_packets.png", amp_stages, amp_flags, "Amplitude (CSI units)", "Raw"),
    ):
        original, filtered, smoothed = stages
        columns = np.linspace(0, len(BINS) - 1, 3, dtype=int)
        fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True, layout="constrained")
        for ax, idx in zip(axes, columns):
            ax.plot(original[:, idx], color="0.70", lw=0.9, label=first_label)
            ax.plot(filtered[:, idx], color="tab:blue", lw=0.8, alpha=0.7, label="Hampel")
            ax.plot(smoothed[:, idx], color="tab:green", lw=1.4, label="Hampel + DWT")
            hits = np.flatnonzero(flags[:, idx])
            ax.scatter(hits, original[hits, idx], s=14, color="tab:red", label="Hampel flags")
            ax.set_title(f"Subcarrier {BINS[idx]:+d}", loc="left")
            ax.set_ylabel(ylabel)
            ax.grid(alpha=0.2)
        axes[0].legend(ncols=4, fontsize=9)
        axes[-1].set_xlabel("Packet index (capture order)")
        fig.savefig(out / filename, dpi=150)
        plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(12, 7), layout="constrained")
    for row, pair, label, tasks, cmap in (
        (0, (sanitized, phase_dwt), "Phase (rad)", ("After PhaseFi", "After Hampel + DWT"), "RdBu_r"),
        (1, (amp_stages[0], amp_stages[-1]), "Amplitude (CSI units)", ("Raw amplitude", "After Hampel + DWT"), "viridis"),
    ):
        limits = np.percentile(np.stack(pair), [2, 98])
        if row == 0:
            limits = [-np.max(np.abs(limits)), np.max(np.abs(limits))]
        for ax, values, title in zip(axes[row], pair, tasks):
            heat = ax.imshow(values.T, aspect="auto", origin="lower", cmap=cmap,
                             vmin=limits[0], vmax=limits[1], interpolation="nearest")
            ticks = [0, 12, 21, 30, 38, 50]
            ax.set_yticks(ticks, BINS[ticks])
            ax.set_title(title)
            ax.set_ylabel("LLTF subcarrier")
            ax.set_xlabel("Packet index")
        fig.colorbar(heat, ax=axes[row], label=label, extend="both")
    fig.savefig(out / "04_csi_heatmaps.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path, nargs="?", default=DEFAULT_CAPTURE)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("results"))
    parser.add_argument("--level", type=int, choices=(3, 4, 5), default=4)
    args = parser.parse_args()
    csi, timestamps, skipped = load_capture(args.capture)
    level = min(args.level, pywt.dwt_max_level(len(csi), "sym4"))
    raw, unwrapped, phase = sanitize(csi)
    amplitude = np.abs(csi)
    phase_filtered, phase_flags = hampel(phase)
    amp_filtered, amp_flags = hampel(amplitude)
    phase_dwt = denoise(phase_filtered, level)
    amp_dwt = denoise(amp_filtered, level)
    assert np.allclose(phase[:, 0], phase[:, -1])
    assert np.isfinite([phase_dwt, amp_dwt]).all()

    args.output.mkdir(parents=True, exist_ok=True)
    save_plots(args.output, raw, unwrapped, (phase, phase_filtered, phase_dwt),
               (amplitude, amp_filtered, amp_dwt), phase_flags, amp_flags)
    np.savez_compressed(args.output / "stages.npz", subcarriers=BINS, timestamps=timestamps,
                        phase_raw=raw, phase_unwrapped=unwrapped, phase_sanitized=phase,
                        phase_hampel=phase_filtered, phase_dwt=phase_dwt, phase_flags=phase_flags,
                        amplitude_raw=amplitude, amplitude_hampel=amp_filtered,
                        amplitude_dwt=amp_dwt, amplitude_flags=amp_flags)
    summary = {
        "capture": args.capture.name,
        "packets": len(csi),
        "skipped_rows": skipped,
        "subcarriers": len(BINS),
        "duration_s": float(timestamps[-1] - timestamps[0]),
        "packet_interval_ms_p05_p50_p95": (np.percentile(np.diff(timestamps), [5, 50, 95]) * 1000).tolist(),
        "dwt_level": level,
        "phase_hampel_flags": int(phase_flags.sum()),
        "amplitude_hampel_flags": int(amp_flags.sum()),
        "phase_median_absolute_step_rad": [
            float(np.median(np.abs(np.diff(stage, axis=0))))
            for stage in (phase, phase_filtered, phase_dwt)
        ],
        "amplitude_median_absolute_step_csi_units": [
            float(np.median(np.abs(np.diff(stage, axis=0))))
            for stage in (amplitude, amp_filtered, amp_dwt)
        ],
        "maximum_phase_endpoint_difference_rad": float(np.max(np.abs(phase[:, 0] - phase[:, -1]))),
    }
    report = json.dumps(summary, indent=2)
    (args.output / "summary.json").write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
