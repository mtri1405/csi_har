"""Replay session files on the recorded laptop monotonic clock."""

import json

from .protocol import CSI, decode
from .receiver import MAX_LATENESS_US, monotonic_us

FORMAT = "csi-har-session-v1"


def record(path, label, events, duration):
    started = monotonic_us()
    deadline = started + int(duration * 1_000_000) if duration is not None else None
    count = 0
    with path.open("x", encoding="utf-8") as handle:
        def write(value):
            handle.write(json.dumps(value, separators=(",", ":")) + "\n")

        write({"format": FORMAT, "label": label})
        try:
            for now, item in events:
                if deadline is not None and now >= deadline:
                    break
                if item is None:
                    continue
                timestamp, frame = item
                packet = CSI.pack(b"HCS1", frame.node, frame.boot, frame.sequence, frame.node_us,
                                  frame.rssi, frame.first_word_invalid, frame.channel, 0, frame.raw)
                write([now, timestamp, packet.hex()])
                count += 1
        except KeyboardInterrupt:
            pass
        write({"end_us": monotonic_us()})
    return count


def read_header(handle):
    header = json.loads(handle.readline())
    if (not isinstance(header, dict) or header.get("format") != FORMAT or
            not isinstance(header.get("label"), str) or not header["label"].strip()):
        raise ValueError("invalid session header")
    return header["label"]


def read_events(handle):
    previous = 0
    for line in handle:
        row = json.loads(line)
        if isinstance(row, dict) and type(row.get("end_us")) is int and row["end_us"] >= previous:
            if handle.read(1):
                raise ValueError("unexpected data after session end")
            yield row["end_us"], None
            return
        if not isinstance(row, list) or len(row) != 3:
            raise ValueError("invalid session row")
        now, timestamp, packet = row
        if (type(now) is not int or type(timestamp) is not int or now < previous or
                not -30_000 <= now - timestamp <= MAX_LATENESS_US or not isinstance(packet, str)):
            raise ValueError("invalid session timing or packet")
        frame = decode(bytes.fromhex(packet))
        if frame is None:
            raise ValueError("invalid CSI packet")
        previous = now
        yield now, (timestamp, frame)
    raise ValueError("session has no end marker")
