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
        size = max(size, 256)
        with self._lock:
            if self._closed.is_set():
                return False
            if size > self.byte_limit - self._bytes:
                self._mark_gap_locked(requests)
                return False
            self._bytes += size
            self._queue.put_nowait((make_messages, size, requests))
        return True

    def _mark_gap_locked(self, requests):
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

    def _drain_queue(self):
        while True:
            try:
                _, size, _ = self._queue.get_nowait()
            except queue.Empty:
                return
            with self._lock:
                self._bytes = max(0, self._bytes - size)
            self._queue.task_done()

    def _run(self):
        context = None
        socket = None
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

        def _send_job():
            make_messages, size, requests = self._queue.get(timeout=0.05)
            try:
                for message in make_messages():
                    if not send(message):
                        break
            except Exception:
                logger.exception("Probe feature export failed; scores unavailable")
                with self._lock:
                    self._mark_gap_locked(requests)
            return size

        try:
            context = zmq.Context()
            socket = context.socket(zmq.PUSH)
            socket.setsockopt(zmq.LINGER, 0)
            socket.setsockopt(zmq.IMMEDIATE, 1)
            socket.setsockopt(zmq.SNDHWM, 2)
            # The timeout lets close() interrupt a disconnected or slow receiver.
            socket.setsockopt(zmq.SNDTIMEO, 50)
            socket.connect(self.endpoint)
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
                    size = _send_job()
                except queue.Empty:
                    continue
                with self._lock:
                    self._bytes -= size
                self._queue.task_done()
        finally:
            with self._lock:
                self._closed.set()
            self._drain_queue()
            if socket is not None:
                socket.close()
            if context is not None:
                context.term()

    def close(self):
        with self._lock:
            self._closed.set()
        self._thread.join(timeout=1)
        self._drain_queue()
