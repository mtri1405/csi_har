"""Load a trained model and classify complete CSI windows."""

from itertools import chain

import joblib
import numpy as np

from .pipeline import ACTIVE, PHASE1_SCHEMA, RUVIEW_SCHEMA, SCHEMA, SERIAL_SCHEMA, Windowing, phase1_features, windows
from .protocol import NODES
from .serial_link import RECEIVERS

CALIBRATION_SECONDS = 8


def load_bundle(path, *, serial=False):
    bundle = joblib.load(path)
    schemas = (SERIAL_SCHEMA, PHASE1_SCHEMA, RUVIEW_SCHEMA) if serial else (SCHEMA,)
    if not isinstance(bundle, dict) or bundle.get("schema") not in schemas or "model" not in bundle:
        raise ValueError("model schema is incompatible with this pipeline")
    if bundle["schema"] == PHASE1_SCHEMA and "phase1_baseline" not in bundle:
        raise ValueError("Phase 1 model is missing its EMPTY reference.")
    return bundle


def load_model(path, *, serial=False):
    return load_bundle(path, serial=serial)["model"]


def predictions(model, events, *, serial=False, offset=0, phase1_baseline=None, ruview=False):
    phase1 = phase1_baseline is not None
    for start, features in windows(events, RECEIVERS if serial else NODES, phase1=phase1, ruview=ruview):
        if phase1:
            features = phase1_features(features, phase1_baseline)
        probabilities = model.predict_proba((features + offset)[None, :])[0]
        index = int(probabilities.argmax())
        yield {"window_start_us": start, "label": str(model.classes_[index]),
               "confidence": float(probabilities[index])}


def live_predictions(bundle, events, *, calibration_status, calibrate=True):
    phase1 = bundle.get("schema") == PHASE1_SCHEMA
    ruview = bundle.get("schema") == RUVIEW_SCHEMA
    if phase1 or not calibrate:
        calibration_status(0)
        yield from predictions(bundle["model"], events, serial=True,
                               phase1_baseline=bundle["phase1_baseline"] if phase1 else None,
                               ruview=ruview)
        return
    events = iter(events)
    first = next(events, None)
    if first is None:
        return

    deadline = first[0] + CALIBRATION_SECONDS * 1_000_000
    calibration = Windowing(RECEIVERS, ruview=ruview)
    baseline = []
    remaining = CALIBRATION_SECONDS
    for now, item in chain((first,), events):
        if now >= deadline:
            break
        seconds = (deadline - now + 999_999) // 1_000_000
        if seconds != remaining:
            remaining = seconds
            calibration_status(remaining)
        if item is not None:
            calibration.add(*item)
        baseline.extend(features for _, features in calibration.advance(now))
    else:
        return

    if not baseline:
        raise ValueError("Không đủ dữ liệu CSI từ RX1 và RX2 để hiệu chỉnh. Kiểm tra hai cổng USB rồi thử lại.")
    offset = 0
    reference = bundle.get("empty_reference")
    if reference is not None:
        difference = reference - np.mean(baseline, axis=0)
        offset = np.zeros_like(difference)
        # Correct mean RSSI and mean amplitude; preserve temporal variation features.
        node_width = 4 + 3 * len(ACTIVE)
        for index in range(len(RECEIVERS)):
            start = index * node_width
            offset[start] = difference[start]
            offset[start + 4 : start + 4 + len(ACTIVE)] = difference[start + 4 : start + 4 + len(ACTIVE)]
    calibration_status(0)
    yield from predictions(bundle["model"], chain(((now, item),), events),
                           serial=True, offset=offset, ruview=ruview)
