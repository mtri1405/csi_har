"""Read the two ESP32 CSI UART streams and timestamp them on the laptop."""

from contextlib import ExitStack
from dataclasses import replace
from struct import error as StructError
from time import sleep

from .protocol import CSI, decode
from .receiver import monotonic_us

RECEIVERS = (1, 2)
BAUD = 115200
MAX_LINE = 390


def serial_ports():
    try:
        from serial.tools.list_ports import comports
    except ImportError as error:
        raise ValueError("Không tìm thấy pySerial. Hãy cài các gói trong requirements.txt.") from error
    return [{"device": port.device, "description": port.description} for port in sorted(comports())]


def parse_line(line):
    if not line.startswith(b"CSI1,") or len(line) > MAX_LINE:
        return None
    try:
        _, node, boot, sequence, timestamp, rssi, channel, flag, dropped, raw = line.split(b",")
        node, boot, sequence, timestamp, rssi, channel, flag, dropped = map(
            int, (node, boot, sequence, timestamp, rssi, channel, flag, dropped))
        raw = bytes.fromhex(raw.decode("ascii"))
        if node not in RECEIVERS or len(raw) != 128 or not 0 <= dropped <= 0xFFFFFFFF:
            return None
        frame = decode(CSI.pack(b"HCS1", node, boot, sequence, timestamp, rssi, flag, channel, 0, raw))
        return replace(frame, queue_dropped=dropped) if frame else None
    except (ValueError, StructError):
        return None


def stream(ports):
    import serial

    if len(ports) != len(RECEIVERS) or len(set(ports)) != len(RECEIVERS):
        raise ValueError("Chọn hai cổng serial khác nhau cho RX1 và RX2.")

    with ExitStack() as stack:
        inputs = []
        for port in ports:
            connection = serial.Serial(port=None, baudrate=BAUD, timeout=0)
            connection.dtr = connection.rts = False
            connection.port = port
            stack.enter_context(connection)
            inputs.append((connection, bytearray()))
        idle_until = monotonic_us()
        while True:
            pending = False
            for expected, (connection, buffer) in zip(RECEIVERS, inputs):
                chunk = connection.read(min(connection.in_waiting, 4096))
                if not chunk:
                    continue
                pending = True
                buffer.extend(chunk)
                lines = buffer.split(b"\n")
                buffer[:] = lines.pop()
                if len(buffer) > MAX_LINE:
                    buffer.clear()
                for line in lines:
                    frame = parse_line(line)
                    if frame is None:
                        continue
                    if frame.node != expected:
                        raise ValueError(f"Cổng {connection.port} đang nhận RX{frame.node}, cần RX{expected}.")
                    now = monotonic_us()
                    idle_until = now + 20_000
                    yield now, (now, frame)
            now = monotonic_us()
            if now >= idle_until:
                idle_until = now + 20_000
                yield now, None
            if not pending:
                sleep(0.002)
