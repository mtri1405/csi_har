"""Replay session files on the recorded laptop monotonic clock."""

from dataclasses import replace
import json

from .labels import GROUPS, LEGACY_GROUPS, validate_labels
from .protocol import CSI, decode
from .receiver import MAX_LATENESS_US, monotonic_us
from .serial_link import RECEIVERS

FORMAT = "csi-har-session-v1"
SERIAL_FORMAT = "csi-har-serial-v1"


def record(path, label, events, duration, *, location=None):
    serial = location is not None
    header = {"format": FORMAT, "label": label}
    if serial:
        validate_labels(label, location)
        header.update(format=SERIAL_FORMAT, group=GROUPS[label], location=location or None)
    started = monotonic_us()
    deadline = started + int(duration * 1_000_000) if duration is not None else None
    count = 0
    with path.open("x", encoding="utf-8") as handle:
        def write(value):
            handle.write(json.dumps(value, separators=(",", ":")) + "\n")

        if serial:
            header["start_us"] = started
        write(header)
        try:
            for now, item in events:
                if deadline is not None and now >= deadline:
                    break
                if item is None:
                    continue
                timestamp, frame = item
                packet = CSI.pack(b"HCS1", frame.node, frame.boot, frame.sequence, frame.node_us,
                                  frame.rssi, frame.first_word_invalid, frame.channel, 0, frame.raw)
                row = [now, timestamp, packet.hex()]
                if serial:
                    row.append(frame.queue_dropped)
                write(row)
                count += 1
        except KeyboardInterrupt:
            pass
        finally:
            write({"end_us": monotonic_us()})
    return count


def read_metadata(handle):
    header = json.loads(handle.readline())
    if (not isinstance(header, dict) or header.get("format") not in (FORMAT, SERIAL_FORMAT) or
            not isinstance(header.get("label"), str) or not header["label"].strip()):
        raise ValueError("invalid session header")
    if header["format"] == SERIAL_FORMAT:
        location = header.get("location")
        activity = header["label"]
        validate_labels(activity, "" if location is None else location, allow_legacy=True)
        if (header.get("group") != (GROUPS | LEGACY_GROUPS)[activity]
                or type(header.get("start_us")) is not int):
            raise ValueError("invalid serial session metadata")
    return header


def read_header(handle):
    return read_metadata(handle)["label"]


def read_events(handle, *, serial=None):
    previous = 0
    expected = (3, 4) if serial is None else (4,) if serial else (3,)
    for line in handle:
        row = json.loads(line)
        if isinstance(row, dict) and type(row.get("end_us")) is int and row["end_us"] >= previous:
            if handle.read(1):
                raise ValueError("unexpected data after session end")
            yield row["end_us"], None
            return
        if not isinstance(row, list) or len(row) not in expected:
            raise ValueError("invalid session row")
        now, timestamp, packet = row[:3]
        if (type(now) is not int or type(timestamp) is not int or now < previous or
                not -30_000 <= now - timestamp <= MAX_LATENESS_US or not isinstance(packet, str)):
            raise ValueError("invalid session timing or packet")
        frame = decode(bytes.fromhex(packet))
        if frame is None:
            raise ValueError("invalid CSI packet")
        if len(row) == 4:
            dropped = row[3]
            if type(dropped) is not int or not 0 <= dropped <= 0xFFFFFFFF or frame.node not in RECEIVERS:
                raise ValueError("invalid serial CSI sample")
            frame = replace(frame, queue_dropped=dropped)
        previous = now
        yield now, (timestamp, frame)
    raise ValueError("session has no end marker")
