"""Evaluate on held-out recording sessions, then fit the deployment model."""

from collections import defaultdict
import random
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score, confusion_matrix

from .labels import TARGETS, target_label
from .pipeline import PHASE1_SCHEMA, RUVIEW_SCHEMA, SCHEMA, SERIAL_SCHEMA, phase1_features, windows
from .protocol import NODES
from .serial_link import RECEIVERS
from .sessions import SERIAL_FORMAT, read_events, read_metadata


def train(paths, output, *, target=None, overwrite=False, phase1=False, ruview=False,
          store_empty_reference=True):
    serial = target is not None
    if phase1 and not serial:
        raise ValueError("Phase 1 features require serial CSI sessions.")
    if ruview and (phase1 or not serial):
        raise ValueError("RuView features require serial CSI and the per-subcarrier feature set.")
    if serial and target not in TARGETS:
        raise ValueError("Chọn mục tiêu huấn luyện hợp lệ.")
    nodes = RECEIVERS if serial else NODES
    by_label = defaultdict(list)
    empty_features = {}
    if len({path.resolve() for path in paths}) != len(paths):
        raise ValueError("pass each session file only once")
    if output.resolve() in {path.resolve() for path in paths}:
        raise ValueError("model output must differ from session files")
    for path in sorted(paths):
        try:
            with path.open(encoding="utf-8") as handle:
                metadata = read_metadata(handle)
                if (metadata["format"] == SERIAL_FORMAT) != serial:
                    raise ValueError("Định dạng phiên thu không khớp với chế độ huấn luyện.")
                label = target_label(metadata, target) if serial else metadata["label"]
                is_empty = serial and metadata["label"] == "empty"
                if label is None and not is_empty:
                    raise ValueError("Phiên chưa có nhãn vùng. Chọn các phiên có vùng vị trí.")
                features = [feature for _, feature in windows(
                    read_events(handle, serial=serial), nodes, phase1=phase1, ruview=ruview)]
            if not features:
                raise ValueError(f"Không có cửa sổ CSI đủ dữ liệu từ {len(nodes)} thiết bị thu.")
        except ValueError as error:
            raise ValueError(f"{path}: {error}") from error
        samples = np.stack(features)
        if is_empty:
            empty_features[path] = samples
        if label is not None:
            by_label[label].append((path, samples))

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
    if phase1:
        test_paths = {entry[0] for entry in held_out}
        profiles = [np.median(samples[..., 8:], axis=0)
                    for path, samples in empty_features.items() if path not in test_paths]
        if not profiles:
            raise ValueError("Phase 1 features require an EMPTY reference session outside the test set.")
        baseline = np.median(np.stack(profiles), axis=0)
        train_x = phase1_features(train_x, baseline)
        test_x = phase1_features(test_x, baseline)
    model = RandomForestClassifier(n_estimators=200, random_state=42, class_weight="balanced")
    model.fit(train_x, train_y)
    predictions = model.predict(test_x)
    classes = sorted(by_label)
    metrics = {
        "feature_count": train_x.shape[1],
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
    schema = PHASE1_SCHEMA if phase1 else SERIAL_SCHEMA if serial else SCHEMA
    if ruview:
        schema = RUVIEW_SCHEMA
    bundle = {"schema": schema, "target": target, "model": model}
    if phase1:
        bundle["phase1_baseline"] = baseline
    elif empty_features and store_empty_reference:
        bundle["empty_reference"] = np.concatenate(list(empty_features.values())).mean(axis=0)
    if overwrite:
        with TemporaryDirectory(dir=output.parent) as directory:
            staged = Path(directory) / output.name
            with staged.open("xb") as handle:
                joblib.dump(bundle, handle)
            staged.replace(output)
    else:
        with output.open("xb") as handle:
            joblib.dump(bundle, handle)
    return metrics
