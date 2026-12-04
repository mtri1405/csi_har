"""Receive CSI and exchange clock probes on the same UDP socket."""

from collections import deque
from dataclasses import dataclass, field
from secrets import randbits
import socket
import sys
import time

from .protocol import (
    Clock, LINK_TTL_US, MAX_RTT_US, SYNC_PERIOD_US, SYNC_REPLY, SYNC_REQUEST, decode,
)

MAX_LATENESS_US = 200_000


def monotonic_us():
    return time.monotonic_ns() // 1000


@dataclass
class Node:
    address: tuple
    boot: int
    last_seen: int
    clock: Clock = field(default_factory=Clock)
    nonce: int = 0
    last_request: int | None = None
    replied: bool = False
    retired_boots: deque = field(default_factory=lambda: deque(maxlen=8))
    last_collision_report: int | None = None


class Receiver:
    def __init__(self, sock):
        self.sock = sock
        self.nodes = {}

    def ingest(self, data, address, now):
        frame = decode(data)
        if frame is None:
            self.sync_reply(data, address, now)
            return None

        node = self.nodes.get(frame.node)
        if node and node.address != address and now - node.last_seen < LINK_TTL_US:
            if node.last_collision_report is None or now - node.last_collision_report >= LINK_TTL_US:
                print(f"Node ID {frame.node} already assigned to {node.address}; "
                      f"ignoring {address}", file=sys.stderr)
                node.last_collision_report = now
            return None
        if node is None or node.address != address:
            node = self.nodes[frame.node] = Node(address, frame.boot, now)
        elif node.boot != frame.boot:
            if frame.boot in node.retired_boots:
                return None
            node.retired_boots.append(node.boot)
            node.boot = frame.boot
            node.clock = Clock()
            node.last_request = None
            node.replied = False
        node.last_seen = now
        host_us = node.clock.host_time(frame.node_us, now)
        if host_us is None or not -MAX_RTT_US <= now - host_us <= MAX_LATENESS_US:
            return None
        return host_us, frame

    def sync_reply(self, data, address, now):
        if len(data) != SYNC_REPLY.size:
            return
        magic, node_id, boot, nonce, node_received, node_sent = SYNC_REPLY.unpack(data)
        node = self.nodes.get(node_id)
        if (magic == b"HSR1" and node and (address, boot, nonce) ==
                (node.address, node.boot, node.nonce) and node.last_request is not None and
                not node.replied):
            if now - node.last_request <= MAX_RTT_US * 2:
                node.replied = True
                node.clock.observe(node.last_request, now, node_received, node_sent)

    def probe(self, now):
        for node in self.nodes.values():
            if now - node.last_seen > LINK_TTL_US:
                continue
            if node.last_request is not None and now - node.last_request < SYNC_PERIOD_US:
                continue
            node.nonce = randbits(32)
            node.last_request = now
            node.replied = False
            try:
                self.sock.sendto(SYNC_REQUEST.pack(b"HSQ1", node.nonce), node.address)
            except OSError:
                continue


def stream(bind, port):
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.bind((bind, port))
        sock.settimeout(0.05)
        receiver = Receiver(sock)
        while True:
            try:
                data, address = sock.recvfrom(65535)
                now = monotonic_us()
                item = receiver.ingest(data, address, now)
            except (socket.timeout, ConnectionResetError):
                # Windows reports ICMP port-unreachable on the next UDP receive.
                now = monotonic_us()
                item = None
            receiver.probe(now)
            yield now, item
