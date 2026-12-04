"""Paired study-room experiment. Run with the tools virtual environment."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
TOOLS = OUT.parent
sys.path.insert(0, str(TOOLS))
from csi import signal
from csi.training import train


def run():
    previous = TOOLS / "reports/latex_rf"
    manifest = signal.read_manifest(previous / "Data_study_room.csv")
    meta = json.loads((previous / "Data_study_room_features/metadata.json").read_text())
    fs = meta["fs_hz"]
    layout = meta["layout"]
    recordings = {}
    paths = {}
    for r in manifest.itertuples():
        path = TOOLS / "Data_study_room" / r.label / Path(r.rx_csv).name
        paths[r.session_id] = path
        recordings[r.session_id] = list(signal._dataset_segments(
            path, layout, fs, meta["time_column"], meta["time_scale"], 2))
    if set(paths.values()) != set((TOOLS / "Data_study_room").glob("*/*.csv")):
        raise ValueError("Manifest and recording directory differ")
    empty = [np.concatenate([a for _, a in recordings[r.session_id]])
             for r in manifest.itertuples() if r.split == "train" and r.label == "empty"]
    center = np.median([np.median(a, axis=0) for a in empty], axis=0)
    # Equal weight per recording, including between-recording offsets from center.
    width = np.median([np.quantile(np.abs(a-center), .90, axis=0) for a in empty],
                      axis=0).astype(np.float32)
    np.savez(OUT / "noise_profile.npz", center=center, width=width)
    diagnostics = []
    for mode in ("original", "filtered"):
        folder = OUT / mode
        folder.mkdir(exist_ok=True)
        rows = []
        baseline = center if mode == "original" else np.zeros_like(center)
        for r in manifest.itertuples():
            for t, a in recordings[r.session_id]:
                for s in signal.window_slices(len(t), fs, meta["window_s"], meta["step_s"]):
                    w = signal.temporal_smooth(a[s])
                    if mode == "filtered":
                        delta = w - center
                        w = np.sign(delta) * np.maximum(np.abs(delta)-width, 0)
                        diagnostics.append((paths[r.session_id].name, r.split, r.label,
                                            np.mean(delta**2), np.mean(w**2)))
                    values = signal.extract_two_phase_features(w, baseline, fs)
                    rows.append(dict(zip(signal.ALL_FEATURE_NAMES, values),
                                     session_id=r.session_id, split=r.split, label=r.label,
                                     phase1_y=int(r.label != "empty"), window_center_s=t[s].mean()))
        frame = pd.DataFrame(rows)
        if set(frame.session_id) != set(manifest.session_id):
            raise ValueError("Recording without windows")
        for split, part in frame.groupby("split"):
            part.to_csv(folder / f"{split}_features.csv", index=False)
        config = dict(meta, experiment=mode, noise_profile="../noise_profile.npz",
                      filter_order="after window smoothing, before features")
        (folder / "metadata.json").write_text(json.dumps(config, indent=2))
        manifest.to_csv(folder / "session_summary.csv", index=False)
        signal.save_baseline(folder / "empty_baseline.npz", baseline, layout=layout)
        train(folder, folder)
    d = pd.DataFrame(diagnostics, columns=["file", "split", "label", "before_mse", "after_mse"])
    d.groupby(["split", "label", "file"]).mean().to_csv(OUT / "residual_energy.csv")


if __name__ == "__main__":
    run()
