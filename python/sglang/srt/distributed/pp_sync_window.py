from __future__ import annotations

import queue
import threading
from collections import deque
from typing import Any, Callable, Iterable, Protocol

import msgspec


class _Waitable(Protocol):
    def wait(self) -> None: ...


class PPSyncSendWindow:
    """Bounded window of un-waited gloo isends on a FIFO PP-sync channel.

    Gloo sends complete only after the peer posts its recv; deferring waits by
    ``rounds`` lets a stage run ahead by ``pp_async_batch_depth`` without
    throttling the pipeline to ``pp_size``.
    """

    def __init__(self, rounds: int) -> None:
        self.rounds = max(1, rounds)
        self._outstanding: deque[list[_Waitable]] = deque([[]])

    def begin_round(self) -> None:
        self._outstanding.append([])
        while len(self._outstanding) > self.rounds:
            for work in self._outstanding.popleft():
                work.wait()

    def add(self, works: Iterable[_Waitable]) -> None:
        self._outstanding[-1].extend(works)

    def drain(self) -> None:
        while self._outstanding:
            for work in self._outstanding.popleft():
                work.wait()
        self._outstanding.append([])

    def __len__(self) -> int:
        return len(self._outstanding)


class _ReceiveFailure(msgspec.Struct, frozen=True):
    exc: Exception


class PPReceiveAhead:
    """Single-consumer in-order receive-ahead thread for one gloo (source, tag) channel.

    Posts up to ``depth`` blocking ``recv_one`` calls ahead so peer gloo sends
    complete while the scheduler is busy. Owns the (source, tag) exclusively
    because gloo matches receives in posting order; an already-posted recv ends
    on peer send or group teardown.
    """

    def __init__(self, recv_one: Callable[[], Any], depth: int, name: str) -> None:
        assert depth >= 1, depth
        self._recv_one = recv_one
        self._permits = threading.Semaphore(depth)
        self._closed = threading.Event()
        self._queue: queue.Queue = queue.Queue()
        self._thread = threading.Thread(target=self._run, name=name, daemon=True)
        self._thread.start()

    def ready(self) -> bool:
        return not self._queue.empty()

    def pop(self) -> Any:
        if self._closed.is_set():
            raise RuntimeError(f"PP receive channel {self._thread.name} is closed")
        item = self._queue.get()
        if isinstance(item, _ReceiveFailure):
            self._queue.put(item)
            raise RuntimeError(
                f"PP receive thread {self._thread.name} failed"
            ) from item.exc
        self._permits.release()
        return item

    def close(self) -> None:
        self._closed.set()
        # Wakes a thread waiting for a permit, so it sees the flag and exits.
        self._permits.release()

    def _run(self) -> None:
        try:
            while True:
                self._permits.acquire()
                if self._closed.is_set():
                    return
                self._queue.put(self._recv_one())
        except Exception as exc:
            self._queue.put(_ReceiveFailure(exc=exc))
