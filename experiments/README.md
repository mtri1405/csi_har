# Reproducing CSI-Activity-4

Run `python -m experiments.activity4 --output artifacts/serial/reproduction.joblib --results artifacts/reproduction.json` from the project root. Use the main requirements and the original local recordings. Both output paths must be new. The script selects empty, sitting, standing and walking by header, evaluates each receiver and the pair, then fits on all selected files. Compare file identities and fold membership with `report/evidence/activity4.json` before comparing scores.

The final model omits mean correction. In an integration check on the original empty sessions, 49 of 295 matched windows retained the empty label after correction, compared with 295 without it. This replay used training recordings. It does not measure generalisation.

## Offline experiments

Run from the repository root in a Python environment with the main dependencies. The signal demo and filter comparison use single-receiver CSV files. Their output directories contain the original run. Use a separate output directory for new results.

```powershell
python -m pip install -r experiments/filters/requirements.txt
python experiments/signal/csi_demo.py --output artifacts/signal-run
python experiments/filters/train.py --output artifacts/filter-run
python -m experiments.ablation --output artifacts/ablation.json
```

The last command needs the local serial JSONL recordings. It fits three 200-tree forests per fold. The one-link models see a slice of each accepted two-link vector. This controls the sample set and cannot estimate standalone receiver availability. Fold assignment is stratified by activity and grouped by file. Each class needs five independent files with valid windows.

The filter comparison uses a trailing context of 112 samples and classifies the last 50. Keep the split by file when experimenting with overlap. Compare predictions only on the same set of windows. The accompanying Vietnamese notes describe the original studies.
