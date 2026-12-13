"""Reproduce the four-class activity evaluation and deployment fit."""
import argparse
import json
from pathlib import Path

from joblib import load

from experiments.ablation import evaluate
from har.sessions import read_metadata
from har.training import train

CLASSES = ("empty", "sitting", "standing", "walking")


def select_sessions(directory):
    selected = []
    for path in sorted(directory.glob("*.jsonl")):
        with path.open(encoding="utf8") as stream:
            if read_metadata(stream)["label"] in CLASSES:
                selected.append(path)
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/sessions/serial"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/serial/CSI-Activity-4.joblib"))
    parser.add_argument("--results", type=Path, default=Path("artifacts/activity4.json"))
    args = parser.parse_args()
    if args.output.exists() or args.results.exists():
        parser.error("Choose fresh output and results paths to preserve earlier runs.")
    paths = select_sessions(args.data)
    results = evaluate(paths)
    if tuple(results["classes"]) != CLASSES:
        parser.error("All four activity labels are required.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.results.parent.mkdir(parents=True, exist_ok=True)
    # Preserve the original feature coordinates used during cross-validation.
    results["holdout"] = train(paths, args.output, target="activity", store_empty_reference=False)
    bundle = load(args.output)
    if ("empty_reference" in bundle or tuple(bundle["model"].classes_) != CLASSES
            or bundle["model"].n_features_in_ != 315):
        raise RuntimeError("Unexpected model interface.")
    with args.results.open("x", encoding="utf8") as stream:
        json.dump(results, stream, indent=2)
    print(results["models"])


if __name__ == "__main__":
    main()
