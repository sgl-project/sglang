"""Best-effort Mooncake lease refresh for prefixes served entirely from device."""

import logging
import math
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Hashable, Sequence
from queue import Empty, Full, Queue
from typing import Generic, TypeVar

logger = logging.getLogger(__name__)
KeyT = TypeVar("KeyT", bound=Hashable)


class LeaseRefresher(Generic[KeyT]):
    """One store worker. Only the scheduler owns the per-key cooldowns.

    Hashes, unlike tree node IDs, survive a split and cannot alias a recycled
    node. The queue contains only immutable keys, never device buffers or tree
    refs.
    """

    def __init__(self, interval: float, renew: Callable[[list[KeyT]], None]):
        if not math.isfinite(interval) or interval <= 0:
            raise ValueError("lease_refresh_interval_s must be finite and positive")
        self.interval = interval
        self.renew = renew
        self.dropped_pages = 0
        self._recent: OrderedDict[KeyT, float] = OrderedDict()
        self._queue: Queue[list[KeyT] | None] = Queue(maxsize=64)
        self._worker = threading.Thread(
            target=self._run, daemon=True, name="moon-lease"
        )
        self._worker.start()

    def submit(self, keys: Sequence[KeyT]) -> None:
        now = time.monotonic()
        # Bound the backlog even for very long contexts. Drop work under
        # pressure instead of blocking admission or marking dropped pages hot.
        for start in range(0, len(keys), 512):
            pages = [
                k for k in keys[start : start + 512] if self._recent.get(k, 0) <= now
            ]
            if not pages:
                continue
            try:
                self._queue.put_nowait(pages)
            except Full:
                self.dropped_pages += len(pages)
                continue
            for h in pages:
                self._recent[h] = now + self.interval
                self._recent.move_to_end(h)
            while len(self._recent) > 65536:
                self._recent.popitem(last=False)

    def _run(self) -> None:
        while True:
            pages = self._queue.get()
            try:
                if pages is None:
                    return
                self.renew(pages)
            except Exception:
                # Keep the cooldown even on failure to avoid a retry storm.
                logger.warning("Mooncake lease refresh failed", exc_info=True)
            finally:
                self._queue.task_done()

    def reset(self) -> None:
        # The scheduler serializes submit, reset and close. Discard pending
        # renewals and wait only for the batch already owned by the worker.
        while True:
            try:
                pending = self._queue.get_nowait()
            except Empty:
                break
            if pending is not None:
                self.dropped_pages += len(pending)
            self._queue.task_done()
        self._queue.join()
        self._recent.clear()

    def close(self) -> None:
        self._queue.put(None)
        self._worker.join()
