# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to SGLang project

"""Intra-node Unix-socket rendezvous for EGM prefetch fanout."""

import os
import socket
import socketserver
import struct
import tempfile
import threading
import time
import uuid
from collections import OrderedDict

import msgspec

_MAX_FRAME_BYTES = 16 << 20
_MAX_TOMBSTONES = 1024
_TOMBSTONE_TTL_S = 60.0


def _send_frame(sock, obj):
    data = msgspec.msgpack.encode(obj)
    sock.sendall(struct.pack("!I", len(data)) + data)


def _recv_exact(sock, nbytes):
    chunks = []
    left = nbytes
    while left:
        chunk = sock.recv(left)
        if not chunk:
            raise EOFError("peer closed the fanout socket")
        chunks.append(chunk)
        left -= len(chunk)
    return b"".join(chunks)


def _recv_frame(sock):
    size = struct.unpack("!I", _recv_exact(sock, 4))[0]
    if size > _MAX_FRAME_BYTES:
        raise ValueError(f"fanout frame exceeds limit: {size}")
    return msgspec.msgpack.decode(_recv_exact(sock, size))


class _FanoutLocal(threading.local):
    conn = None


class _FanoutCoordinator:
    """Owner-rank rendezvous for one intra-node prefetch fanout sequence stream."""

    def __init__(self, path=None, expected_peers=None):
        self.path = path or os.path.join(
            tempfile.gettempdir(),
            f"egm-fanout-{os.getpid()}-{uuid.uuid4().hex}.sock",
        )
        try:
            os.unlink(self.path)
        except FileNotFoundError:
            pass
        self._expected_peers = (
            None
            if expected_peers is None
            else frozenset(int(rank) for rank in expected_peers)
        )
        self._entries = {}
        self._tombstones = OrderedDict()
        self._closed = False
        self._cond = threading.Condition()
        owner = self

        class Handler(socketserver.BaseRequestHandler):
            def handle(self):
                while True:
                    try:
                        request = _recv_frame(self.request)
                    except (
                        EOFError,
                        ConnectionError,
                        OSError,
                        ValueError,
                        msgspec.DecodeError,
                    ):
                        return
                    try:
                        response = owner._rpc(request)
                    except Exception as error:  # noqa: BLE001 - report RPC failure remotely
                        response = {"ok": False, "error": str(error)}
                    try:
                        _send_frame(self.request, response)
                    except (ConnectionError, OSError):
                        return

        class Server(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
            daemon_threads = True

        self._server = Server(self.path, Handler)
        os.chmod(self.path, 0o600)
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            kwargs={"poll_interval": 0.1},
            daemon=True,
            name="egm-fanout-coordinator",
        )
        self._thread.start()

    def _validate_peer_rank(self, peer_rank, op):
        if isinstance(peer_rank, bool) or not isinstance(peer_rank, int):
            raise ValueError(f"fanout {op} requires integer peer_rank")
        if self._expected_peers is not None and peer_rank not in self._expected_peers:
            raise ValueError(f"fanout {op} received unexpected peer_rank {peer_rank}")

    def _record_tombstone(self, seq, response):
        now = time.monotonic()
        self._tombstones[seq] = (now + _TOMBSTONE_TTL_S, response)
        self._tombstones.move_to_end(seq)
        while len(self._tombstones) > _MAX_TOMBSTONES:
            self._tombstones.popitem(last=False)
        while self._tombstones:
            oldest_seq, (expires_at, _) = next(iter(self._tombstones.items()))
            if expires_at > now or oldest_seq == seq:
                break
            self._tombstones.popitem(last=False)

    def _rpc(self, request):
        op = request.get("op")
        seq = int(request.get("seq", -1))
        if op == "ping":
            return True
        if op == "fetch":
            return self.fetch(seq, float(request.get("timeout", 0.0)))
        if op == "ack":
            peer_rank = request.get("peer_rank")
            self._validate_peer_rank(peer_rank, "ack")
            return self.ack(seq, peer_rank)
        if op == "abort":
            peer_rank = request.get("peer_rank")
            self._validate_peer_rank(peer_rank, "abort")
            return self.abort(seq, peer_rank)
        raise ValueError(f"unknown fanout op {op!r}")

    def _live_tombstone_locked(self, seq):
        tombstone = self._tombstones.get(seq)
        if tombstone is None:
            return None
        expires_at, response = tombstone
        if expires_at > time.monotonic():
            return response
        self._tombstones.pop(seq, None)
        return None

    def publish(self, seq, ok, src_pages, digest=b""):
        with self._cond:
            pre_aborted = self._live_tombstone_locked(seq) is not None
            entry = self._entries.setdefault(
                seq,
                {
                    "published": False,
                    "ok": False,
                    "src_pages": None,
                    "digest": b"",
                    "acks": set(),
                    "aborted": False,
                },
            )
            effective_ok = bool(ok) and not pre_aborted and not entry["aborted"]
            entry.update(
                published=True,
                ok=effective_ok,
                src_pages=src_pages if effective_ok else None,
                digest=bytes(digest),
                aborted=entry["aborted"] or pre_aborted,
            )
            if not effective_ok:
                self._record_tombstone(
                    seq,
                    {"ok": False, "src_pages": None, "digest": bytes(digest)},
                )
            self._cond.notify_all()

    def fetch(self, seq, timeout):
        deadline = time.monotonic() + timeout
        with self._cond:
            while not self._closed:
                entry = self._entries.get(seq)
                if entry is not None and entry["aborted"]:
                    return {
                        "ok": False,
                        "src_pages": None,
                        "digest": entry["digest"],
                    }
                if entry is not None and entry["published"]:
                    return {
                        "ok": entry["ok"],
                        "src_pages": entry["src_pages"],
                        "digest": entry["digest"],
                    }
                tombstone = self._live_tombstone_locked(seq)
                if tombstone is not None:
                    return dict(tombstone)
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return None
                self._cond.wait(remaining)
        return None

    def ack(self, seq, peer_rank):
        self._validate_peer_rank(peer_rank, "ack")
        with self._cond:
            entry = self._entries.get(seq)
            if entry is not None:
                entry["acks"].add(peer_rank)
                self._cond.notify_all()
        return True

    def abort(self, seq, peer_rank):
        self._validate_peer_rank(peer_rank, "abort")
        with self._cond:
            entry = self._entries.get(seq)
            if entry is not None:
                entry["aborted"] = True
                digest = entry["digest"]
            else:
                digest = b""
            # Never resurrect a completed/timed-out seq in _entries; record a
            # bounded negative tombstone so peers and owner fail fast without
            # unbounded memory growth.
            self._record_tombstone(
                seq,
                {"ok": False, "src_pages": None, "digest": digest},
            )
            self._cond.notify_all()
        return True

    def wait_acks(self, seq, expected, timeout):
        deadline = time.monotonic() + timeout
        with self._cond:
            while not self._closed:
                entry = self._entries.get(seq)
                if entry is not None and entry["aborted"]:
                    self._entries.pop(seq, None)
                    self._record_tombstone(
                        seq,
                        {
                            "ok": False,
                            "src_pages": None,
                            "digest": entry["digest"],
                        },
                    )
                    return False
                if entry is None and self._live_tombstone_locked(seq) is not None:
                    return False
                if entry is not None and len(entry["acks"]) >= expected:
                    self._entries.pop(seq, None)
                    if not entry["ok"]:
                        self._record_tombstone(
                            seq,
                            {
                                "ok": False,
                                "src_pages": None,
                                "digest": entry["digest"],
                            },
                        )
                    return True
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    popped = self._entries.pop(seq, None)
                    self._record_tombstone(
                        seq,
                        {
                            "ok": False,
                            "src_pages": None,
                            "digest": popped["digest"] if popped is not None else b"",
                        },
                    )
                    return False
                self._cond.wait(remaining)
        with self._cond:
            self._entries.pop(seq, None)
        return False

    def close(self):
        with self._cond:
            if self._closed:
                return
            self._closed = True
            self._cond.notify_all()
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=2)
        try:
            os.unlink(self.path)
        except FileNotFoundError:
            pass


class _FanoutClient:
    """Thread-local persistent Unix-socket client of an owner fanout coordinator."""

    def __init__(self, path):
        self.path = path
        self._local = _FanoutLocal()
        self._sockets = set()
        self._sockets_lock = threading.Lock()

    def _connection(self, timeout):
        conn = self._local.conn
        if conn is None:
            conn = socket.socket(socket.AF_UNIX)
            try:
                conn.settimeout(max(float(timeout), 0.1))
                conn.connect(self.path)
            except BaseException:
                try:
                    conn.close()
                except OSError:
                    pass
                raise
            self._local.conn = conn
            with self._sockets_lock:
                self._sockets.add(conn)
        return conn

    def _drop_connection(self):
        conn = self._local.conn
        if conn is not None:
            self._local.conn = None
            with self._sockets_lock:
                self._sockets.discard(conn)
            try:
                conn.close()
            except OSError:
                pass

    def _rpc(self, request, timeout):
        deadline = time.monotonic() + max(float(timeout), 0.0) + 1.0
        for _ in range(2):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return None
            conn = None
            try:
                conn = self._connection(remaining)
                conn.settimeout(remaining)
                _send_frame(conn, request)
                return _recv_frame(conn)
            except (TimeoutError, socket.timeout):
                if conn is not None:
                    self._drop_connection()
                return None
            except (
                EOFError,
                ConnectionError,
                OSError,
                ValueError,
                msgspec.DecodeError,
            ):
                if conn is not None:
                    self._drop_connection()
        return None

    def ping(self, timeout=5.0):
        return self._rpc({"op": "ping"}, timeout) is True

    def fetch(self, seq, timeout):
        return self._rpc({"op": "fetch", "seq": seq, "timeout": timeout}, timeout)

    def ack(self, seq, peer_rank):
        return (
            self._rpc({"op": "ack", "seq": seq, "peer_rank": int(peer_rank)}, 5.0)
            is True
        )

    def abort(self, seq, peer_rank):
        return (
            self._rpc({"op": "abort", "seq": seq, "peer_rank": int(peer_rank)}, 5.0)
            is True
        )

    def close(self):
        self._drop_connection()
        with self._sockets_lock:
            sockets = list(self._sockets)
            self._sockets.clear()
        for conn in sockets:
            try:
                conn.close()
            except OSError:
                pass
