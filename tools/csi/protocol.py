"""Shared strict serial protocol and timestamp handling."""
import csv
import numpy as np
from csi.signal import LAYOUT_BYTES, raw_iq_to_amplitude

HEADER = ['type', 'seq', 'timestamp', 'rssi', 'noise_floor', 'channel',
          'second_channel', 'sig', 'mcs', 'cwb', 'stbc', 'len',
          'first_word_invalid', 'dropped', 'data']

def parse_packet(line, layout='ht20_256'):
    try:
        fields = next(csv.reader([line.strip()], strict=True))
        if len(fields) != len(HEADER) or fields[0] != 'CSI_DATA':
            return None
        packet = dict(zip(HEADER, fields))
        for name in ('seq', 'timestamp', 'rssi', 'channel', 'len', 'dropped'):
            packet[name] = int(packet[name])
        if packet['len'] != LAYOUT_BYTES.get(layout):
            return None
        packet['amplitude'] = raw_iq_to_amplitude(packet['data'], layout)
        return packet
    except (ValueError, TypeError, SyntaxError, OverflowError, csv.Error, StopIteration):
        return None

def unwrap_timestamps(values):
    """Preserve acquisition order; unwrap uint32 rollover, reject resets/reordering."""
    t = np.asarray(values, dtype=float)
    if not np.isfinite(t).all() or len(t) == 0:
        raise ValueError('Invalid timestamps')
    out = t.copy()
    offset = 0
    for i in range(1, len(t)):
        delta = t[i] - t[i-1]
        if delta < -(2**31):
            offset += 2**32
        elif delta <= 0:
            raise ValueError('Timestamp reset, duplicate or out-of-order packet; split recording')
        out[i] += offset
    return out
