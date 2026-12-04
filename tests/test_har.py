import contextlib
from dataclasses import replace
import io
from pathlib import Path
import socket
import tempfile
import unittest

import joblib
import numpy as np

from har.pipeline import SCHEMA, STEP_US, Windowing, amplitudes, windows
from har.protocol import CSI, NODES, SYNC_REPLY, SYNC_REQUEST, Clock, decode
from har.receiver import Receiver
from har.sessions import read_events, read_header, record
from har.training import train


def packet(node=1, boot=42, sequence=1, timestamp=40_000, level=5):
    return CSI.pack(b"HCS1", node, boot, sequence, timestamp, -50, 1, 6, 0,
                    bytes([127, 127, 127, 127] + [level, 0] * 62))


def events(level, missing_node=None, reboot=False):
    for index in range(78):
        timestamp = index * STEP_US
        for node in reversed(NODES):
            if node == missing_node:
                continue
            boot = 43 if reboot and node == 2 and index >= 27 else 42
            frame = decode(packet(node, boot, index, timestamp, level + (index % 3)))
            yield timestamp + 4_000, (timestamp + node * 500, frame)
    yield 78 * STEP_US + 210_000, None


class ProtocolTests(unittest.TestCase):
    def test_packet_and_invalid_first_word(self):
        frame = decode(packet())
        self.assertEqual((frame.node, frame.boot, frame.channel), (1, 42, 6))
        np.testing.assert_array_equal(amplitudes(frame), np.full(51, 5.0))
        self.assertIsNone(decode(packet(node=4)))
        self.assertIsNone(decode(packet()[:-1]))

    def test_clock_uses_best_round_trip_and_expires(self):
        clock = Clock()
        clock.observe(99_000, 101_000, 10_000, 10_000)
        clock.observe(102_000, 112_000, 19_000, 19_000)
        clock.observe(110_000, 210_000, 20_000, 20_000)
        self.assertEqual(clock.host_time(11_000, 112_000), 101_000)
        self.assertIsNone(clock.host_time(11_000, 11_000_000))

    def test_udp_sync_for_three_nodes_and_reboot(self):
        with contextlib.ExitStack() as stack:
            host = stack.enter_context(socket.socket(socket.AF_INET, socket.SOCK_DGRAM))
            host.bind(("127.0.0.1", 0))
            host.settimeout(1)
            receiver = Receiver(host)
            peers = {}
            for node in NODES:
                peer = stack.enter_context(socket.socket(socket.AF_INET, socket.SOCK_DGRAM))
                peer.bind(("127.0.0.1", 0))
                peer.settimeout(1)
                peers[node] = peer
                peer.sendto(packet(node), host.getsockname())
                self.assertIsNone(receiver.ingest(*host.recvfrom(512), 101_000))
            receiver.probe(110_000)
            for node, peer in peers.items():
                request, address = peer.recvfrom(64)
                magic, nonce = SYNC_REQUEST.unpack(request)
                self.assertEqual(magic, b"HSQ1")
                peer.sendto(SYNC_REPLY.pack(b"HSR1", node, 42, nonce, 50_000, 50_000), address)
                receiver.ingest(*host.recvfrom(512), 112_000)
                peer.sendto(packet(node, timestamp=80_000), address)
                timestamp, frame = receiver.ingest(*host.recvfrom(512), 142_000)
                self.assertEqual((timestamp, frame.node), (141_000, node))
            address = peers[1].getsockname()
            with contextlib.redirect_stderr(io.StringIO()) as logs:
                self.assertIsNone(receiver.ingest(packet(1), peers[2].getsockname(), 143_000))
            self.assertIn("already assigned", logs.getvalue())
            self.assertIsNone(receiver.ingest(packet(1, boot=43), address, 144_000))
            self.assertIsNone(receiver.ingest(packet(1, boot=42), address, 145_000))
            self.assertEqual(receiver.nodes[1].boot, 43)


class PipelineTests(unittest.TestCase):
    def test_grid_phase_jitter_does_not_drop_every_other_sample(self):
        buffer = Windowing()
        for index in range(50):
            timestamp = index * STEP_US + (18_000 if index % 2 == 0 else 22_000)
            for node in NODES:
                buffer.add(timestamp, decode(packet(node, sequence=index)))
        self.assertEqual(len(list(buffer.match(0, 1))), 50)
        self.assertEqual(len(list(buffer.advance(2_300_000))), 1)

    def test_complete_missing_and_mixed_boot_windows(self):
        complete = list(windows(events(15)))
        self.assertEqual([start for start, _ in complete], [0, 1_000_000])
        self.assertEqual(len(complete[0][1]), 474)
        self.assertEqual(list(windows(events(15, missing_node=3))), [])
        self.assertEqual(list(windows(events(15, reboot=True))), [])

    def test_slot_prefers_closest_sample_and_rejects_channel_change(self):
        buffer = Windowing()
        for now, item in events(15):
            if item is None:
                continue
            timestamp, frame = item
            buffer.add(timestamp + 5_000, replace(frame, rssi=-90))
            buffer.add(timestamp, frame)
        first = next(buffer.advance(3_400_000))[1]
        self.assertEqual(first[0], -50)
        mixed = ((now, (item[0], replace(item[1], channel=11)))
                  if item is not None and item[1].node == 2 else (now, item)
                  for now, item in events(15))
        self.assertEqual(list(windows(mixed)), [])

    def test_record_train_and_predict(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sessions = []
            for label, level in (("empty", 10), ("walking", 80)):
                for index in range(2):
                    path = root / f"{label}-{index}.jsonl"
                    self.assertEqual(record(path, label, events(level + index), None), 234)
                    sessions.append(path)
            output = root / "har.joblib"
            result = train(sessions, output)
            self.assertTrue(set(result["training_sessions"]).isdisjoint(result["held_out_sessions"]))
            self.assertEqual(result["balanced_accuracy"], 1.0)
            bundle = joblib.load(output)
            self.assertEqual(bundle["schema"], SCHEMA)
            with sessions[-1].open() as handle:
                self.assertEqual(read_header(handle), "walking")
                _, features = next(windows(read_events(handle)))
            self.assertEqual(bundle["model"].predict(features[None, :])[0], "walking")
            with self.assertRaises(FileExistsError):
                train(sessions, output)


if __name__ == "__main__":
    unittest.main()
