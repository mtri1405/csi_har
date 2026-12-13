# Wi-Fi CSI activity recognition

Two ESP32 receivers measure a common access point. A Python application pairs their USB streams, records labelled sessions and trains random forests for presence, activity group, individual activity or a named zone.

## Primary model

Choose **CSI-Activity-4.joblib** under **Dự đoán trực tiếp**. The model recognises empty, sitting, standing and walking. The local binary lives in `artifacts/serial/`. It keeps the eight-second signal check when enabled and applies no mean offsets.

The [four-class evaluation](report/evidence/activity4.json) covers 70 sessions and 1,987 accepted windows. Pooled five-fold balanced accuracy was 84.67%. The separate application holdout scored 73.41%. Sitting and standing account for 354 of 366 cross-validation errors. Use the [training recipe](experiments/README.md) to reproduce this exact class selection.

## Run the application

Use Python 3.10 or newer. Run commands from the repository root.

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m har web --open-browser
```

The local endpoint is http://127.0.0.1:8000. The Windows launcher opens LAN access. Use it only on a trusted network. The dashboard is in Vietnamese.

1. Follow the [hardware and capture guide](docs/operations.md) to flash the boards and check the streams.
2. Record at least two independent sessions per class. Keep one activity per file.
3. Choose a target and feature set, train, then inspect the held-out confusion matrix before using the saved model.
4. For live inference with the default features, leave the room empty for eight seconds when calibration is enabled.

## Repository map

| Path | Purpose |
|---|---|
| firmware/sender, rx1, rx2 | Separate ESP-IDF build targets |
| firmware/receiver | Shared receiver source compiled with a role identifier |
| har | Serial capture, windowing, training, inference and web UI |
| tests | Automated tests without physical boards |
| data/study_room | 33 single-link research recordings |
| data/sessions/serial | Local dual-link recordings, excluded from Git |
| artifacts/serial | Local trained models, excluded from Git |
| experiments | Offline studies and [reproduction instructions](experiments/README.md) |
| report | [Engineering report](report/WiFi-CSI-HAR.docx) and evaluation records |
| docs/history | Historical notes, superseded by the current guide |

Run `python -m unittest discover -s tests` in the configured environment. See the [data contract](docs/architecture.md) before changing feature order or recording format.
