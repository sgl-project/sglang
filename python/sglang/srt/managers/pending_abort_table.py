"""Rid-addressed aborts that arrive before their request.

An abort only reaches what is held when it lands, and the generate it names is a
separate HTTP request that can come later. The process every request passes on
its way to the scheduler (the multi-tokenizer router, or the single tokenizer
manager) records it here and applies it when the request passes.
"""

import time
from typing import Dict


class PendingAbortTable:
    """Rids whose abort arrived before the request; each entry is one-shot."""

    # Measured gap between an abort and its request passing: up to 26 s in an
    # abort storm. An expired entry's abort is lost, as before this table.
    TTL = 30.0

    def __init__(self) -> None:
        # Insertion order is deadline order: the TTL is fixed and record()
        # re-inserts a refreshed rid at the end.
        self._deadlines: Dict[str, float] = {}

    def __len__(self) -> int:
        self._prune()
        return len(self._deadlines)

    def record(self, rid: str) -> None:
        self._prune()
        self._deadlines.pop(rid, None)
        self._deadlines[rid] = time.monotonic() + self.TTL

    def consume(self, rid: str) -> bool:
        self._prune()
        return self._deadlines.pop(rid, None) is not None

    def discard(self, rid: str) -> None:
        self._deadlines.pop(rid, None)

    def _prune(self) -> None:
        now = time.monotonic()
        while self._deadlines:
            rid, deadline = next(iter(self._deadlines.items()))
            if deadline > now:
                break
            del self._deadlines[rid]
