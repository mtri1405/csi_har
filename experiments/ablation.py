"""Compare receiver subsets on identical accepted two-link windows."""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold

from har.pipeline import ACTIVE, windows
from har.serial_link import RECEIVERS
from har.sessions import read_events, read_metadata


def recording(path):
    with path.open(encoding="utf8") as source:
        header = read_metadata(source)
        events = list(read_events(source, serial=True))
    samples = [item[1] for _, item in events if item]
    features = np.stack([x for _, x in windows(events, RECEIVERS)])
    links = []
    for node in RECEIVERS:
        frames = [f for f in samples if f.node == node]
        links.append(dict(frames=len(frames), rssi=float(np.mean([f.rssi for f in frames])),
                          drops=max(f.queue_dropped for f in frames)-min(f.queue_dropped for f in frames),
                          boots=len({f.boot for f in frames})))
    return dict(file=path.name, activity=header["label"], zone=header["location"],
                seconds=(events[-1][0]-header["start_us"])/1e6, links=links,
                windows=len(features)), features


def evaluate(paths):
    records, arrays = zip(*(recording(p) for p in paths))
    labels = np.array([r["activity"] for r in records])
    classes, counts = np.unique(labels, return_counts=True)
    if len(classes) < 2 or counts.min() < 5:
        raise ValueError("Five sessions per class and two classes are required.")
    width = 4 + 3 * len(ACTIVE)
    views = {"RX1": slice(0, width), "RX2": slice(width, 2*width), "Both": slice(None)}
    report = {"classes": classes.tolist(), "sessions": records, "models": {}}
    folds = list(StratifiedKFold(5, shuffle=True, random_state=42).split(arrays, labels))
    y = np.repeat(labels, [len(x) for x in arrays])
    group = np.repeat(np.arange(len(paths)), [len(x) for x in arrays])
    x = np.concatenate(arrays)
    for name, columns in views.items():
        pred = np.empty_like(y)
        scores = []
        for fold, (train, test) in enumerate(folds, 1):
            for idx in test:
                records[idx]["fold"] = fold
            a, b = np.isin(group, train), np.isin(group, test)
            forest = RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42)
            forest.fit(x[a, columns], y[a])
            pred[b] = forest.predict(x[b, columns])
            scores.append(balanced_accuracy_score(y[b], pred[b]))
        for idx, record in enumerate(records):
            record[name] = int(np.sum((group == idx) & (pred == y)))
        report["models"][name] = dict(folds=scores, balanced=balanced_accuracy_score(y, pred),
                                      f1=f1_score(y, pred, average="macro"),
                                      matrix=confusion_matrix(y, pred, labels=classes).tolist())
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/sessions/serial"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/ablation.json"))
    args = parser.parse_args()
    result = evaluate(sorted(args.data.glob("*.jsonl")))
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    print(json.dumps(result["models"]))
