"""Shared LLTF preprocessing, time grid and feature extraction."""

from itertools import combinations

import numpy as np

from .protocol import NODES
from .receiver import MAX_LATENESS_US

STEP_US = 40_000
MATCH_US = 30_000
WINDOW_SLOTS = 50
HOP_SLOTS = 25
MIN_SLOTS = 40
MAX_GAP_SLOTS = 4
# ESP32 HT20 LLTF ordering is 0..31, -32..-1. Exclude DC, guard bins
# and +1, whose complex sample can be in the invalid first four bytes.
ACTIVE = np.r_[np.arange(2, 27), np.arange(38, 64)]
SCHEMA = "lltf-ht20-25hz-2s-rf-v1"
SERIAL_SCHEMA = "serial-lltf-25hz-2s-rf-v1"
PHASE1_SCHEMA = "serial-lltf-25hz-2s-phase1-rf-v1"
RUVIEW_SCHEMA = "serial-lltf-25hz-2s-ruview-rf-v1"


def amplitudes(frame):
    iq = np.frombuffer(frame.raw, dtype=np.int8).reshape(64, 2)[ACTIVE]
    return np.hypot(iq[:, 0].astype(float), iq[:, 1].astype(float))


def phase1_features(samples, baseline):
    """Append five empty-room comparisons to each receiver's eight summaries."""
    profile = samples[..., 8:]
    difference = profile - baseline
    absolute = np.abs(difference)
    centered = profile - profile.mean(axis=-1, keepdims=True)
    reference = baseline - baseline.mean(axis=-1, keepdims=True)
    denominator = np.linalg.norm(centered, axis=-1) * np.linalg.norm(reference, axis=-1)
    correlation = np.divide((centered * reference).sum(axis=-1), denominator,
                            out=np.zeros_like(denominator), where=denominator > 1e-12)
    comparisons = np.stack((absolute.mean(axis=-1), np.median(absolute, axis=-1),
                            absolute.max(axis=-1), np.sqrt(np.mean(difference ** 2, axis=-1)),
                            correlation), axis=-1)
    combined = np.concatenate((samples[..., :8], comparisons), axis=-1)
    return combined.reshape(*combined.shape[:-2], -1)


class Windowing:
    def __init__(self, nodes=NODES, *, phase1=False, ruview=False):
        self.nodes = nodes
        self.phase1 = phase1
        self.ruview = ruview
        self.first_slot = None
        self.slots = {}

    def add(self, timestamp, frame):
        slot = (timestamp + STEP_US // 2) // STEP_US
        if self.first_slot is None:
            self.first_slot = ((slot + HOP_SLOTS - 1) // HOP_SLOTS) * HOP_SLOTS
        if slot < self.first_slot - 1:
            return
        center = slot * STEP_US
        key = (slot, frame.node, timestamp >= center)
        existing = self.slots.get(key)
        if existing is None or abs(timestamp - center) < abs(existing[0] - center):
            self.slots[key] = (timestamp, frame)

    def advance(self, now):
        if self.first_slot is None:
            return
        ready = (now - MAX_LATENESS_US - MATCH_US) // STEP_US
        while self.first_slot + WINDOW_SLOTS - 1 <= ready:
            start = self.first_slot
            features = self.features(start)
            self.first_slot += HOP_SLOTS
            for key in [key for key in self.slots if key[0] < self.first_slot - 1]:
                del self.slots[key]
            if features is not None:
                yield start * STEP_US, features
            if not self.slots and self.first_slot + WINDOW_SLOTS - 1 <= ready:
                skip = (ready - (self.first_slot + WINDOW_SLOTS - 1)) // HOP_SLOTS + 1
                self.first_slot += skip * HOP_SLOTS

    def match(self, start, node):
        candidates = []
        for slot in range(start - 1, start + WINDOW_SLOTS + 1):
            for after_center in (False, True):
                packet = self.slots.get((slot, node, after_center))
                if packet is not None:
                    candidates.append(packet)
        index = 0
        for offset in range(WINDOW_SLOTS):
            center = (start + offset) * STEP_US
            while index < len(candidates) and candidates[index][0] < center - MATCH_US:
                index += 1
            if index == len(candidates) or candidates[index][0] > center + MATCH_US:
                continue
            # Among packets that cannot fill the next slot, choose the closest.
            next_minimum = center + STEP_US - MATCH_US
            while (index + 1 < len(candidates) and candidates[index + 1][0] < next_minimum and
                   abs(candidates[index + 1][0] - center) < abs(candidates[index][0] - center)):
                index += 1
            yield offset, candidates[index][1]
            index += 1

    def features(self, start):
        channels = set()
        features = []
        motions = []
        ruview_features = []
        grid = np.arange(WINDOW_SLOTS)
        for node in self.nodes:
            frames = list(self.match(start, node))
            if len(frames) < MIN_SLOTS or len({frame.boot for _, frame in frames}) != 1:
                return None
            offsets = np.array([offset for offset, _ in frames])
            if np.diff(np.r_[-1, offsets, WINDOW_SLOTS]).max() > MAX_GAP_SLOTS + 1:
                return None
            channels.update(frame.channel for _, frame in frames)
            measured = np.array([amplitudes(frame) for _, frame in frames])
            signal = np.column_stack([np.interp(grid, offsets, column) for column in measured.T])
            if self.phase1:
                profile = signal.mean(axis=0)
                spread = signal.std(axis=0)
                diff = np.diff(signal, axis=0)
                summaries = [profile.mean(), profile.std(), np.median(profile),
                             spread.mean(), np.median(spread), spread.max(),
                             np.abs(diff).mean(), diff.std()]
                features.append(np.r_[summaries, profile])
                continue
            rssi = np.array([frame.rssi for _, frame in frames])
            absolute_change = np.abs(np.diff(signal, axis=0))
            motion = absolute_change.mean(axis=1)
            motions.append(motion)
            features.extend([rssi.mean(), rssi.std(), motion.mean(), motion.std()])
            features.extend(signal.mean(axis=0))
            features.extend(signal.std(axis=0))
            features.extend(absolute_change.mean(axis=0))
            if self.ruview:
                l2 = np.linalg.norm(absolute_change, axis=1)
                top_variances = np.sort(signal.var(axis=0))[-12:]
                ruview_features.extend((l2.mean(), l2.std(), np.percentile(l2, 90),
                                        l2.max(), top_variances.mean(), np.median(top_variances)))
        if len(channels) != 1:
            return None
        for a, b in combinations(motions, 2):
            features.append(float(np.corrcoef(a, b)[0, 1]) if a.std() > 1e-12 and b.std() > 1e-12 else 0.0)
        return np.asarray(features + ruview_features)


def windows(events, nodes=NODES, *, phase1=False, ruview=False):
    buffer = Windowing(nodes, phase1=phase1, ruview=ruview)
    for now, item in events:
        if item is not None:
            buffer.add(*item)
        yield from buffer.advance(now)
