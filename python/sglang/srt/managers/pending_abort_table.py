"""Aborts that arrive before the request they name, applied when it passes."""

import time
from collections import OrderedDict


class PendingAbortTable:
    """Rids whose abort arrived before the request; each entry is one-shot."""

    # The gap from an abort to its request measured up to 26 s in an abort storm.
    TTL = 30.0

    def __init__(self) -> None:
        # With a fixed TTL, moving refreshed entries to the tail keeps deadline order.
        # A fresh iterator over a plain dict rescans deleted slots at the head.
        self._deadlines: OrderedDict[str, float] = OrderedDict()

    def __len__(self) -> int:
        self._prune()
        return len(self._deadlines)

    def record(self, rid: str) -> None:
        self._prune()
        self._deadlines[rid] = time.monotonic() + self.TTL
        self._deadlines.move_to_end(rid)

    def __contains__(self, rid: str) -> bool:
        self._prune()
        return rid in self._deadlines

    def consume(self, rid: str) -> bool:
        self._prune()
        return self._deadlines.pop(rid, None) is not None

    def discard(self, rid: str) -> None:
        self._deadlines.pop(rid, None)

    def _prune(self) -> None:
        if not self._deadlines:
            return
        now = time.monotonic()
        while self._deadlines:
            rid = next(iter(self._deadlines))
            if self._deadlines[rid] > now:
                break
            del self._deadlines[rid]
