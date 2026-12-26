"""Soft session affinity for DP ranks inside a prefill engine."""

from __future__ import annotations

import math
import time
from collections import OrderedDict
from dataclasses import dataclass
from statistics import median


@dataclass(slots=True)
class _Session:
    rank: int
    last_input: int
    peak_input: int
    footprint: int
    slot: int | None
    last_seen: float


class PrefillQueueLoad:
    """Waiting requests and estimated uncached work, including sends awaiting receipt."""

    def __init__(self, size: int):
        self.waiting = [0] * size
        self.uncached = [0.0] * size
        self.miss_rate = [1.0] * size
        self.us_per_token = [0.0] * size

    def update(self, load, pending: int, pending_tokens: int) -> None:
        r = load.dp_rank
        self.miss_rate[r] = 1.0 - min(1.0, max(0.0, load.cache_hit_rate))
        self.waiting[r] = load.num_waiting_reqs + pending
        self.uncached[r] = (
            load.num_waiting_uncached_tokens + pending_tokens * self.miss_rate[r]
        )
        tokens = load.total_prefill_uncached_tokens
        self.us_per_token[r] = load.total_prefill_busy_us / tokens if tokens else 0.0

    def dispatched(self, rank: int, tokens: int) -> None:
        self.waiting[rank] += 1
        self.uncached[rank] += tokens * self.miss_rate[rank]

    def spill(self, home, candidates, prompt, warm_prefix, ratio, gap):
        if not candidates:
            return home
        waiting = self.waiting
        midpoint = median(waiting[r] for r in candidates)
        if waiting[home] < ratio * max(1, midpoint) or waiting[home] - midpoint < gap:
            return home
        alternatives = [r for r in candidates if waiting[r] < waiting[home]]
        if not alternatives:
            return home

        # Estimate time through prefill. A soft session key does not prove that a
        # prefix is resident. Credit its previous prompt on the home rank and
        # charge a cold prompt elsewhere to avoid gratuitous cache misses.
        def finish_us(r):
            work = self.uncached[r] + prompt
            if r == home and warm_prefix is not None:
                work -= warm_prefix
            return work * self.us_per_token[r]

        measured = [r for r in alternatives if self.us_per_token[r] > 0]
        if self.us_per_token[home] > 0 and measured:
            target = min(measured, key=lambda r: (finish_us(r), waiting[r], r))
            if finish_us(target) < finish_us(home):
                return target
            # Equal estimated work can still mean a shorter bootstrap queue.
            if warm_prefix is None and finish_us(target) == finish_us(home):
                return target
            return home
        if warm_prefix is not None:
            return home
        # Cold start: no throughput sample yet. Keep burst routing useful for
        # new work, while retaining a bound session until costs are comparable.
        return min(alternatives, key=lambda r: (waiting[r], self.uncached[r], r))


class PrefillSessionPlacement:
    def __init__(
        self,
        num_ranks: int,
        *,
        slots_per_rank: int = 3,
        skew_ratio: float = 3.0,
        skew_min_gap: int = 4,
        max_sessions: int = 4096,
        idle_seconds: int = 1800,
    ):
        if not 0 <= slots_per_rank <= 32:
            raise ValueError(
                "prefill session planning slots per rank must be between 0 and 32"
            )
        if max_sessions < 1 or idle_seconds < 1:
            raise ValueError(
                "prefill session history needs a positive size and timeout"
            )
        if not math.isfinite(skew_ratio) or skew_ratio < 1 or skew_min_gap < 1:
            raise ValueError("Prefill skew ratio must be finite and >= 1, and gap >= 1")
        self.skew_ratio = skew_ratio
        self.skew_min_gap = skew_min_gap
        self.sessions: OrderedDict[str, _Session] = OrderedDict()
        self.retained = [0] * num_ranks
        self.occupied = [set() for _ in range(num_ranks)]
        self.slots_per_rank = slots_per_rank
        self.max_sessions = max_sessions
        self.idle_seconds = idle_seconds

    def _remove(self, session_id: str) -> _Session:
        session = self.sessions.pop(session_id)
        self.retained[session.rank] -= session.footprint
        if session.slot is not None:
            self.occupied[session.rank].remove(session.slot)
        return session

    def drop_ranks(self, ranks: set[int]) -> None:
        for key in [
            key for key, session in self.sessions.items() if session.rank in ranks
        ]:
            self._remove(key)

    def _cold_slot(self, ranks, footprint, live_tokens, capacity):
        # Uniformly spaced small-to-large targets sum to each rank's capacity.
        # Account for the error of earlier placements in the remaining targets.
        count = self.slots_per_rank
        best = None
        for rank in ranks:
            free = [s for s in range(count) if s not in self.occupied[rank]]
            if not free:
                continue
            cap = capacity[rank]
            mean = cap / count
            targets = [
                mean if count == 1 else mean * (2 + 2 * s / (count - 1)) / 3
                for s in free
            ]
            used = max(self.retained[rank], live_tokens[rank])
            deviation = (used + sum(targets) - cap) / len(free)
            for slot, target in zip(free, targets):
                error = abs(footprint - target + deviation) / cap
                score = (error, len(self.occupied[rank]), used / cap, rank, slot)
                if best is None or score < best:
                    best = score
        return (best[-2], best[-1]) if best is not None else (None, None)

    def select(
        self,
        session_id: str | None,
        input_tokens: int,
        output_tokens: int,
        active: list[int],
        live_tokens: list[int],
        live_requests: list[int],
        capacity: list[int],
        forced_rank: int | None = None,
        queue: PrefillQueueLoad | None = None,
    ) -> int:
        if not active:
            raise RuntimeError("No active DP workers are available for prefill.")
        now = time.monotonic()
        while self.sessions:
            key, oldest = next(iter(self.sessions.items()))
            if now - oldest.last_seen < self.idle_seconds:
                break
            self._remove(key)

        previous = self._remove(session_id) if session_id in self.sessions else None
        peak = max(input_tokens, previous.peak_input) if previous else input_tokens
        growth = peak - previous.peak_input if previous else 0
        # Project one observed turn of growth and this request's output allowance.
        footprint = peak + growth + output_tokens
        if session_id and len(self.sessions) >= self.max_sessions:
            self._remove(next(iter(self.sessions)))

        normalize = all(capacity[r] > 0 for r in active)
        slot = None
        rank = forced_rank
        if rank is None and previous is not None and previous.rank in active:
            rank = previous.rank
        candidates = active
        fitting = active
        if forced_rank is None and normalize:
            fitting = [
                r
                for r in active
                if max(self.retained[r], live_tokens[r]) + footprint <= capacity[r]
            ]
            candidates = fitting or active
        if previous is not None and rank == previous.rank:
            slot = previous.slot
        if session_id and normalize and self.slots_per_rank and slot is None:
            slot_rank, slot = self._cold_slot(
                [rank] if rank is not None else candidates,
                footprint,
                live_tokens,
                capacity,
            )
            if rank is None:
                rank = slot_rank
        if rank is None:
            # Use raw token counts until every active rank has reported capacity.
            def score(r):
                used = max(self.retained[r], live_tokens[r])
                projected = used + footprint
                if normalize:
                    projected = (used + min(footprint, capacity[r])) / capacity[r]
                return projected, live_requests[r], r

            rank = min(candidates, key=score)

        if forced_rank is None and queue is not None:
            warm_prefix = (
                min(previous.last_input, input_tokens)
                if previous is not None and previous.rank == rank
                else None
            )
            target = queue.spill(
                rank,
                fitting,
                input_tokens,
                warm_prefix,
                self.skew_ratio,
                self.skew_min_gap,
            )
            if target != rank:
                rank, slot = target, None
                if session_id and normalize and self.slots_per_rank:
                    _, slot = self._cold_slot([rank], footprint, live_tokens, capacity)

        if session_id:
            estimate = min(footprint, capacity[rank]) if capacity[rank] else footprint
            self.sessions[session_id] = _Session(
                rank, input_tokens, peak, estimate, slot, now
            )
            self.retained[rank] += estimate
            if slot is not None:
                self.occupied[rank].add(slot)
        return rank
