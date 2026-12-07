"""Versioned UDP datagrams and host-clock alignment."""

from collections import deque
from dataclasses import dataclass
from struct import Struct

NODES = (1, 2, 3)
CSI = Struct("!4sIIIQbBBB128s")
SYNC_REQUEST = Struct("!4sI")
SYNC_REPLY = Struct("!4sIIIQQ")
MAX_RTT_US = 30_000
SYNC_PERIOD_US = 1_000_000
CLOCK_TTL_US = 10_000_000
LINK_TTL_US = 3_000_000


@dataclass(frozen=True)
class Frame:
    node: int
    boot: int
    sequence: int
    node_us: int
    rssi: int
    channel: int
    first_word_invalid: bool
    raw: bytes
    queue_dropped: int = 0


def decode(data):
    if len(data) != CSI.size:
        return None
    magic, node, boot, sequence, node_us, rssi, flag, channel, reserved, raw = CSI.unpack(data)
    if magic != b"HCS1" or node not in NODES or flag not in (0, 1) or reserved:
        return None
    if not 1 <= channel <= 14:
        return None
    return Frame(node, boot, sequence, node_us, rssi, channel, bool(flag), raw)


class Clock:
    def __init__(self):
        self.estimates = deque()

    def observe(self, sent, received, node_received, node_sent):
        if node_sent < node_received or received < sent:
            return
        rtt = (received - sent) - (node_sent - node_received)
        if not 0 <= rtt <= MAX_RTT_US:
            return
        offset = ((sent - node_received) + (received - node_sent)) // 2
        self.estimates.append((rtt, offset, received))

    def host_time(self, node_us, now):
        while self.estimates and now - self.estimates[0][2] > CLOCK_TTL_US:
            self.estimates.popleft()
        if not self.estimates:
            return None
        _, offset, _ = min(self.estimates, key=lambda entry: (entry[0], -entry[2]))
        return node_us + offset
