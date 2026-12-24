"""Aborts that arrive before the request they name, applied when it passes."""

import time
from typing import Dict


class PendingAbortTable:
    """Rids whose abort arrived before the request; each entry is one-shot."""

    # The gap from an abort to its request measured up to 26 s in an abort storm.
    TTL = 30.0

    def __init__(self) -> None:
        # Insertion order is deadline order: fixed TTL, and record() re-inserts.
        self._deadlines: Dict[str, float] = {}

    def __len__(self) -> int:
        self._prune()
        return len(self._deadlines)

    def record(self, rid: str) -> None:
        self._prune()
        self._deadlines.pop(rid, None)
        self._deadlines[rid] = time.monotonic() + self.TTL

    def __contains__(self, rid: str) -> bool:
        self._prune()
        return rid in self._deadlines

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
