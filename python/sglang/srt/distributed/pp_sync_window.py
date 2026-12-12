"""Bounded window of un-waited sends on a PP-sync channel, and an in-order
receiver that posts a PP host channel's receives ahead on a thread."""

from __future__ import annotations

import queue
import threading
from collections import deque
from datetime import timedelta
from typing import Any, Callable, Iterable, Optional, Protocol

import msgspec


class _Waitable(Protocol):
    def wait(self) -> None: ...


class PPSyncSendWindow:
    """Async sends of a PP-sync channel, waited only once they fall behind the window.

    A PP-sync channel forwards PP0's decision down the pipeline: every rank but
    the last issues gloo ``isend``s to the next rank, which consumes them with
    blocking recvs in FIFO order on the channel's tag. A gloo send completes only
    when the receiver has posted its recv, so waiting on the previous round's
    sends at the start of every round ties this rank's round k+1 to the next
    rank's round k, and so on down the pipeline: the whole pipeline then runs no
    more than ``pp_size`` rounds deep on that channel, whatever
    ``--pp-async-batch-depth`` says. Keeping ``rounds`` rounds un-waited lets a
    rank run ahead by the PP loop's own depth (``pp_size + pp_async_batch_depth``)
    while the backlog stays bounded; ``rounds == 1`` is the single-round drain.
    Receivers see the same FIFO stream either way.
    """

    def __init__(self, rounds: int) -> None:
        self.rounds = max(1, rounds)
        self._outstanding: deque[list[_Waitable]] = deque([[]])

    def begin_round(self) -> None:
        """Open a round and wait out the rounds that fell behind the window."""
        self._outstanding.append([])
        while len(self._outstanding) > self.rounds:
            for work in self._outstanding.popleft():
                work.wait()

    def add(self, works: Iterable[_Waitable]) -> None:
        """Record this round's sends, waited once the window moves past the round."""
        self._outstanding[-1].extend(works)

    def __len__(self) -> int:
        """Rounds currently held un-waited, the opened one included."""
        return len(self._outstanding)


# In effect no timeout (a gloo wait has no unbounded form). A sender that exits
# fails the posted receive through its closed connection; one that is alive but
# stuck is caught by ``pop``'s own timeout, not here.
RECEIVE_AHEAD_IDLE_TIMEOUT = timedelta(days=365)


class _ReceiveFailure(msgspec.Struct, frozen=True):
    exc: Exception


class PPReceiveAhead:
    """In-order receiver for one PP host (gloo) channel, with a single consumer.

    A daemon thread runs the channel's blocking ``recv_one`` back to back, at most
    ``depth`` receives ahead of ``pop`` (each in flight or done and queued). A gloo
    send completes only once its receive is posted, so the sender's window drains
    while the receiving scheduler is busy elsewhere. Gloo matches receives in
    posting order, so the channel (source and tag) belongs to this receiver: no
    other code may receive on it.

    A receive that raises fails that pop and every later one. ``close()`` ends the
    channel: no further receive is posted and later pops raise. A receive already
    posted stays posted until the sender's next message or its failure; destroying
    the group does not end it, and a process that exits with one posted may abort.

    A posted receive that waits longer than the group's timeout fails and closes
    the group's connections: on a channel that can stay idle, ``recv_one`` must
    wait with ``RECEIVE_AHEAD_IDLE_TIMEOUT``. ``pop`` is called only where a
    message is due, like the blocking receive it stands for, so it waits no longer
    than ``pop_timeout`` (the group's timeout) and then raises ``TimeoutError``.
    """

    def __init__(
        self,
        recv_one: Callable[[], Any],
        depth: int,
        name: str,
        pop_timeout: Optional[timedelta] = None,
    ) -> None:
        assert depth >= 1, depth
        self._recv_one = recv_one
        self._pop_timeout = pop_timeout
        self._permits = threading.Semaphore(depth)
        self._closed = threading.Event()
        self._queue: queue.Queue = queue.Queue()
        self._thread = threading.Thread(target=self._run, name=name, daemon=True)
        self._thread.start()

    def ready(self) -> bool:
        """Whether ``pop`` would return without blocking."""
        return not self._queue.empty()

    def pop(self) -> Any:
        if self._closed.is_set():
            raise RuntimeError(f"PP receive channel {self._thread.name} is closed")
        try:
            item = self._queue.get(
                timeout=self._pop_timeout and self._pop_timeout.total_seconds()
            )
        except queue.Empty:
            raise TimeoutError(
                f"PP receive channel {self._thread.name}: no message within the "
                f"group's timeout ({self._pop_timeout}); the sending stage is alive "
                "but not sending"
            ) from None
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
