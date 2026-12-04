"""Evaluate on held-out recording sessions, then fit the deployment model."""

from collections import defaultdict
import random

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score, confusion_matrix

from .pipeline import SCHEMA, windows
from .sessions import read_events, read_header


def train(paths, output):
    by_label = defaultdict(list)
    if len({path.resolve() for path in paths}) != len(paths):
        raise ValueError("pass each session file only once")
    if output.resolve() in {path.resolve() for path in paths}:
        raise ValueError("model output must differ from session files")
    for path in sorted(paths):
        try:
            with path.open(encoding="utf-8") as handle:
                label = read_header(handle)
                features = [feature for _, feature in windows(read_events(handle))]
            if not features:
                raise ValueError("no complete three-node windows")
        except ValueError as error:
            raise ValueError(f"{path}: {error}") from error
        by_label[label].append((path, np.stack(features)))

    if len(by_label) < 2 or any(len(sessions) < 2 for sessions in by_label.values()):
        raise ValueError("provide at least two independent sessions per class and at least two classes")

    training, held_out = [], []
    rng = random.Random(42)
    for label, sessions in sorted(by_label.items()):
        rng.shuffle(sessions)
        test_count = max(1, len(sessions) // 5)
        for index, (path, features) in enumerate(sessions):
            subset = held_out if index < test_count else training
            subset.append((path, features, [label] * len(features)))

    train_x = np.concatenate([entry[1] for entry in training])
    train_y = [label for entry in training for label in entry[2]]
    test_x = np.concatenate([entry[1] for entry in held_out])
    test_y = [label for entry in held_out for label in entry[2]]
    model = RandomForestClassifier(n_estimators=200, random_state=42, class_weight="balanced")
    model.fit(train_x, train_y)
    predictions = model.predict(test_x)
    classes = sorted(by_label)
    metrics = {
        "labels": classes,
        "training_sessions": [str(entry[0]) for entry in training],
        "held_out_sessions": [str(entry[0]) for entry in held_out],
        "training_windows": len(train_y),
        "held_out_windows": len(test_y),
        "balanced_accuracy": balanced_accuracy_score(test_y, predictions),
        "confusion_matrix": confusion_matrix(test_y, predictions, labels=classes).tolist(),
    }
    model.fit(np.concatenate((train_x, test_x)), train_y + test_y)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as handle:
        joblib.dump({"schema": SCHEMA, "model": model}, handle)
    return metrics
