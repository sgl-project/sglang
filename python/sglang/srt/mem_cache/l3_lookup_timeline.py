"""Per-request timeline of HiCache L3 lookups (SGLANG_LOG_HICACHE_L3_LOOKUP_TIMELINE).

A cache-mode L3 lookup gates the request's admission until the lookup is
settled: the prefetch thread queries the stage's own storage, MIN-reduces the
hit count over every TP rank and PP stage, and the scheduler's tick drains
the reduced result (revoking a miss, allocating a hit's transfer, which then
completes). This records, on PP0 TP rank 0, when each of those steps happened
for each request that issued a lookup, and when the scheduler polled and
admitted it, then logs one line per request at admission.

Every time is ``time.perf_counter()`` (the clock of ``ReqTimeStats``) and is
printed relative to the request's first lookup issue. The prefetch thread
stamps its two steps on the operation, which reaches the scheduler thread
through the hit queue; everything else runs on the scheduler thread.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Optional

import msgspec

# Arbitrary bound on requests tracked between lookup issue and admission; an
# aborted request is never admitted, so the oldest record is dropped unlogged.
_MAX_TRACKED = 1 << 16
# Arbitrary; the per-request lines carry every sample.
_SUMMARY_PERIOD_S = 60.0


def _offset(at: Optional[float], origin: float) -> str:
    return "-" if at is None else f"{(at - origin) * 1e3:+.1f}ms"


def _offset_with(at: Optional[float], origin: float, detail) -> str:
    return "-" if at is None else f"{_offset(at, origin)}/{detail}"


class LookupStamps(msgspec.Struct):
    """One request's lookup timeline; stage stamps are its latest attempt's."""

    issued_at: float
    requested_tokens: int
    reissues: int = 0
    local_at: Optional[float] = None
    local_tokens: int = 0
    reduced_at: Optional[float] = None
    reduced_tokens: int = 0
    drained_at: Optional[float] = None
    # "allocated" (a hit's transfer started), "revoked", or "settled" (a miss
    # PP0's own query decided; SGLANG_ENABLE_HICACHE_L3_SETTLE_MISS_AT_PP0).
    drained_outcome: str = ""
    completed_at: Optional[float] = None
    completed_tokens: int = 0
    queued_at: Optional[float] = None
    first_blocked_at: Optional[float] = None
    admitted_at: Optional[float] = None
    blocked_polls: int = 0

    @property
    def verdict(self) -> str:
        if self.drained_outcome == "settled":
            return "settled-miss"
        return "hit" if self.completed_at is not None else "miss"

    def line(self, rid: str) -> str:
        t0 = self.issued_at
        return (
            f"HiCache L3 lookup rid={rid} verdict={self.verdict} "
            f"requested={self.requested_tokens} "
            f"local={_offset_with(self.local_at, t0, self.local_tokens)} "
            f"reduced={_offset_with(self.reduced_at, t0, self.reduced_tokens)} "
            f"drained={_offset_with(self.drained_at, t0, self.drained_outcome)} "
            f"completed={_offset_with(self.completed_at, t0, self.completed_tokens)} "
            f"queued={_offset(self.queued_at, t0)} "
            f"first_blocked={_offset(self.first_blocked_at, t0)} "
            f"admitted={_offset(self.admitted_at, t0)} "
            f"blocked_polls={self.blocked_polls} reissues={self.reissues}"
        )


def _percentile(samples: list[float], fraction: float) -> float:
    ordered = sorted(samples)
    return ordered[min(len(ordered) - 1, int(fraction * len(ordered)))]


class L3LookupTimeline:
    """Lookup timelines keyed by request id, from first issue to admission."""

    def __init__(self, *, max_tracked: int = _MAX_TRACKED):
        self._max_tracked = max_tracked
        self._stamps: OrderedDict[str, LookupStamps] = OrderedDict()
        # Requests admitted since the last summary, and their samples in ms.
        self._admitted = 0
        self._reduce_waits: list[float] = []
        self._gate_waits: list[float] = []
        self._summarized_at = float("-inf")

    def on_issue(self, rid: str, *, now: float, requested_tokens: int) -> None:
        stamps = self._stamps.get(rid)
        if stamps is not None:
            stamps.reissues += 1
            return
        self._stamps[rid] = LookupStamps(
            issued_at=now, requested_tokens=requested_tokens
        )
        if len(self._stamps) > self._max_tracked:
            self._stamps.popitem(last=False)

    def on_drain(
        self,
        rid: str,
        *,
        now: float,
        outcome: str,
        local: Optional[tuple[float, int]],
        reduced: Optional[tuple[float, int]],
    ) -> None:
        stamps = self._stamps.get(rid)
        if stamps is None:
            return
        if local is not None:
            stamps.local_at, stamps.local_tokens = local
        if reduced is not None:
            stamps.reduced_at, stamps.reduced_tokens = reduced
        stamps.drained_at = now
        stamps.drained_outcome = outcome

    def on_complete(self, rid: str, *, now: float, tokens: int) -> None:
        stamps = self._stamps.get(rid)
        if stamps is not None:
            stamps.completed_at = now
            stamps.completed_tokens = tokens

    def on_poll(
        self, rid: str, *, now: float, ready: bool, queued_at: Optional[float]
    ) -> Optional[str]:
        """Record one admission poll; returns the request's line once the poll
        finds its lookup settled."""
        stamps = self._stamps.get(rid)
        if stamps is None:
            return None
        if stamps.queued_at is None:
            stamps.queued_at = queued_at
        if not ready:
            stamps.blocked_polls += 1
            if stamps.first_blocked_at is None:
                stamps.first_blocked_at = now
            return None
        stamps.admitted_at = now
        del self._stamps[rid]
        self._admitted += 1
        if stamps.local_at is not None and stamps.reduced_at is not None:
            self._reduce_waits.append((stamps.reduced_at - stamps.local_at) * 1e3)
        if stamps.queued_at is not None:
            self._gate_waits.append((now - stamps.queued_at) * 1e3)
        return stamps.line(rid)

    def take_summary(self, *, now: float, stage: int) -> Optional[str]:
        """The summary of requests admitted since the last one, at most once a
        period and only when there were any."""
        if not self._admitted or now - self._summarized_at < _SUMMARY_PERIOD_S:
            return None
        admitted, reduce_waits, gate_waits = (
            self._admitted,
            self._reduce_waits,
            self._gate_waits,
        )
        self._admitted, self._reduce_waits, self._gate_waits = 0, [], []
        self._summarized_at = now

        def p50_p90(samples: list[float]) -> str:
            if not samples:
                return "p50 - p90 -"
            return (
                f"p50 {_percentile(samples, 0.5):.1f}ms "
                f"p90 {_percentile(samples, 0.9):.1f}ms"
            )

        return (
            f"HiCache L3 lookup summary stage {stage}: lookups {admitted}, "
            f"reduce wait {p50_p90(reduce_waits)}, gate wait {p50_p90(gate_waits)}"
        )
