"""Settle an L3 lookup miss at PP0 (--enable-hicache-l3-settle-miss-at-pp0).

In cache mode a request waits for its L3 lookup before admission. Every stage
queries its own storage when the request reaches it, the prefetch thread
MIN-reduces the hit count over every TP rank and PP stage, and the scheduler
tick drains the reduced count by PP0's queue size. The reduce waits for the
slowest query of any stage.

A hit below the threshold on one PP0 rank alone already decides the outcome:
the MIN over all ranks is at most that rank's own count, so the lookup is a
miss whatever the other ranks hold. With the flag:

- every rank numbers its lookups in issue order (the same on every rank);
- PP0 runs its own queries on a query-ahead thread, so they do not wait
  behind earlier lookups' reduces, and keeps each one's own hit tokens;
- each tick appends a fixed window to the existing ready-count exchange,
  which MIN-reduces it over PP0's TP ranks and relays it down the stages
  like the counts, so every rank reads the same window in the same tick;
- every rank revokes the lookups the window settles, if still current,
  before that step's admission, and arms no re-issue.

The lookups themselves still take every collective: their reduce (PP0's
query-ahead result goes into it unchanged, so the MIN is the same), then the
drain by count, which skips them by issue number. Cache mode allocates no
host memory before that drain, so a settled lookup holds none.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import msgspec

if TYPE_CHECKING:
    from sglang.srt.mem_cache.base_prefix_cache import CacheRequestHandle

# Arbitrary; lookups decided beyond it settle on a later tick.
SETTLE_WINDOW = 32
# Arbitrary; the line carries cumulative counts, so a slower cadence loses none.
_SUMMARY_PERIOD_S = 60.0


class SettleCounts(msgspec.Struct):
    """One stage's cumulative settle outcomes."""

    settled: int = 0
    settled_tokens: int = 0
    # Ticks where PP0 had decided more lookups than the window carries.
    window_overflows: int = 0
    # This rank's own queries that raised (the lookup is left unsettled);
    # only PP0 queries ahead.
    query_ahead_failures: int = 0

    def summary(self, *, stage: int) -> str:
        return (
            f"HiCache L3 settle stage {stage}: settled {self.settled} "
            f"({self.settled_tokens} tokens), window overflows "
            f"{self.window_overflows}, query-ahead failures "
            f"{self.query_ahead_failures}"
        )


class SettleWindow:
    """The relayed window of PP0's own lookup results (see module doc).

    Slots: [progress, no_overflow, *no_settle], where progress counts the
    lookups from ``base`` on that the rank has queried. The exchange takes
    the MIN over PP0's TP ranks, so a ``no_*`` slot reads 0 when any of them
    reports the event: one rank's miss already decides the lookup.

    It also holds this rank's lookups by issue number until their drain.
    """

    def __init__(self, *, width: int = SETTLE_WINDOW, base: int = 0):
        self.width = width
        # Issue number of the first lookup without a relayed verdict.
        self.base = base
        self.counts = SettleCounts()
        self._reported = msgspec.structs.astuple(self.counts)
        self._reported_at = float("-inf")
        # Lookups neither drained nor settled yet, by issue number.
        self._handles: dict[int, CacheRequestHandle] = {}
        # Settled lookups awaiting their drain.
        self._settled: set[int] = set()

    def reset(self) -> None:
        self.base = 0
        self._handles.clear()
        self._settled.clear()

    def register(self, seq: int, handle: CacheRequestHandle) -> None:
        self._handles[seq] = handle

    def pop_handle(self, seq: int) -> Optional[CacheRequestHandle]:
        return self._handles.pop(seq, None)

    def mark_settled(self, seq: int) -> None:
        self._settled.add(seq)

    def take_settled(self, seq: int) -> bool:
        """Whether lookup ``seq`` was settled; forgets it."""
        if seq not in self._settled:
            return False
        self._settled.remove(seq)
        return True

    def slots(
        self, own_hits: list[int | None], *, overflow: bool, threshold: int
    ) -> list[int]:
        """This rank's contribution: PP0 passes its own hit tokens of the
        lookups from ``base`` on (None for a query that did not run), other
        stages pass none (the relay overwrites theirs)."""
        no_settle = [int(hit is None or hit >= threshold) for hit in own_hits]
        no_settle += [1] * (self.width - len(no_settle))
        return [len(own_hits), int(not overflow), *no_settle]

    def apply(self, relayed: list[int]) -> list[int]:
        """Advance past the relayed verdicts; returns the issue numbers to
        settle, in order."""
        progress, no_overflow, no_settle = relayed[0], relayed[1], relayed[2:]
        self.counts.window_overflows += int(not no_overflow)
        settled = [self.base + i for i in range(progress) if not no_settle[i]]
        self.base += progress
        return settled

    def take_summary(self, *, now: float) -> bool:
        snapshot = msgspec.structs.astuple(self.counts)
        if snapshot == self._reported or now - self._reported_at < _SUMMARY_PERIOD_S:
            return False
        self._reported = snapshot
        self._reported_at = now
        return True
