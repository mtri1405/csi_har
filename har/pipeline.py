"""Shared LLTF preprocessing, time grid and feature extraction."""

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


def amplitudes(frame):
    iq = np.frombuffer(frame.raw, dtype=np.int8).reshape(64, 2)[ACTIVE]
    return np.hypot(iq[:, 0].astype(float), iq[:, 1].astype(float))


class Windowing:
    def __init__(self):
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
        grid = np.arange(WINDOW_SLOTS)
        for node in NODES:
            frames = list(self.match(start, node))
            if len(frames) < MIN_SLOTS or len({frame.boot for _, frame in frames}) != 1:
                return None
            offsets = np.array([offset for offset, _ in frames])
            if np.diff(np.r_[-1, offsets, WINDOW_SLOTS]).max() > MAX_GAP_SLOTS + 1:
                return None
            channels.update(frame.channel for _, frame in frames)
            measured = np.array([amplitudes(frame) for _, frame in frames])
            signal = np.column_stack([np.interp(grid, offsets, column) for column in measured.T])
            rssi = np.array([frame.rssi for _, frame in frames])
            motion = np.abs(np.diff(signal, axis=0)).mean(axis=1)
            motions.append(motion)
            features.extend([rssi.mean(), rssi.std(), motion.mean(), motion.std()])
            features.extend(signal.mean(axis=0))
            features.extend(signal.std(axis=0))
            features.extend(np.abs(np.diff(signal, axis=0)).mean(axis=0))
        if len(channels) != 1:
            return None
        for left, right in ((0, 1), (0, 2), (1, 2)):
            a, b = motions[left], motions[right]
            features.append(float(np.corrcoef(a, b)[0, 1]) if a.std() > 1e-12 and b.std() > 1e-12 else 0.0)
        return np.asarray(features)


def windows(events):
    buffer = Windowing()
    for now, item in events:
        if item is not None:
            buffer.add(*item)
        yield from buffer.advance(now)
