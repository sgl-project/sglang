"""Bounded best-effort export. Encoding and socket I/O run off the scheduler."""

from __future__ import annotations

import logging
import queue
import threading
from collections.abc import Callable, Iterable

import zmq

from .contract import VERSION, Envelope, Gap, Message, encoder

logger = logging.getLogger(__name__)


class Publisher:
    def __init__(self, endpoint: str, producer_id: str, byte_limit: int):
        if byte_limit <= 0:
            raise ValueError("Export queue bytes must be positive")
        self.endpoint, self.producer_id = endpoint, producer_id
        self.byte_limit = byte_limit
        self._queue = queue.Queue()
        self._lock = threading.Lock()
        self._bytes = 0
        self._gap = False
        self._gaps = set()
        self._gap_bytes = 0
        self._closed = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def submit(
        self,
        make_messages: Callable[[], Iterable[Message]],
        size: int,
        requests: Iterable[tuple[str, int]] | None = None,
    ) -> bool:
        # There is no GPU synchronization, serialization or socket operation here.
        size = max(size, 256)  # Charge queue/callback metadata, even for empty jobs.
        with self._lock:
            if size > self.byte_limit - self._bytes:
                self._mark_gap(requests)
                return False
            self._bytes += size
            self._queue.put_nowait((make_messages, size, requests))
        return True

    def _mark_gap(self, requests):
        # Called under _lock. Unknown or excessive loss remains conservative.
        if requests is None:
            self._gap = True
            return
        for request in requests:
            if request in self._gaps:
                continue
            size = 256 + 4 * len(request[0])
            if size > self.byte_limit - self._gap_bytes:
                self._gap = True
                break
            self._gaps.add(request)
            self._gap_bytes += size

    def _run(self):
        context = zmq.Context()
        socket = context.socket(zmq.PUSH)
        socket.setsockopt(zmq.LINGER, 0)
        socket.setsockopt(zmq.IMMEDIATE, 1)
        socket.setsockopt(zmq.SNDHWM, 2)
        # Retry on this background thread; only the bounded queue drops work.
        # The timeout lets close() interrupt a disconnected or slow receiver.
        socket.setsockopt(zmq.SNDTIMEO, 50)
        socket.connect(self.endpoint)
        sequence = 0

        def send(message):
            nonlocal sequence
            envelope = Envelope(VERSION, sequence, message)
            payload = encoder.encode(envelope)
            while not self._closed.is_set():
                try:
                    socket.send(payload)
                    sequence += 1
                    return True
                except zmq.Again:
                    pass
            return False

        try:
            while not self._closed.is_set():
                with self._lock:
                    gap = self._gap
                    self._gap = False
                    gaps, self._gaps = self._gaps, set()
                    self._gap_bytes = 0
                if gap and not send(Gap(None, 0, self.producer_id)):
                    break
                for key, epoch in gaps:
                    if not send(Gap(key, 0, self.producer_id, epoch)):
                        break
                try:
                    make_messages, size, requests = self._queue.get(timeout=0.05)
                except queue.Empty:
                    continue
                try:
                    for message in make_messages():
                        if not send(message):
                            break
                except Exception:
                    logger.exception("Probe feature export failed; scores unavailable")
                    with self._lock:
                        self._mark_gap(requests)
                finally:
                    with self._lock:
                        self._bytes -= size
                    self._queue.task_done()
        finally:
            socket.close()
            context.term()

    def close(self):
        self._closed.set()
        self._thread.join(timeout=1)
