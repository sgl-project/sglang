"""Online chunk selection for pipeline-parallel disaggregated prefill."""

from __future__ import annotations

import math
from collections import defaultdict, deque
from dataclasses import dataclass
from statistics import median
from typing import TYPE_CHECKING, NamedTuple

if TYPE_CHECKING:
    from sglang.srt.managers.req import Req
    from sglang.srt.managers.schedule_batch import ScheduleBatch
    from sglang.srt.managers.scheduler_components.dynamic_chunk_sizer import (
        DynamicChunkSizer,
    )


class PPChunkRelay(NamedTuple):
    """One scheduling pass, including passes with no new requests."""

    requests: list
    limit: int


@dataclass
class PPChunkInbox:
    """Mutable per-receiver state. A plain request list means full budget."""

    limit: int | None = None

    def take(self) -> int | None:
        limit, self.limit = self.limit, None
        return limit


class PPChunkBudget:
    """Estimate stage time as fixed + slope * tokens from PP0 forwards."""

    def __init__(self, stages: int, ceiling: int, alignment: int):
        self.stages = stages
        self.ceiling = ceiling
        self.alignment = alignment
        pages = ceiling // alignment
        self._candidates = tuple(
            math.ceil(pages / waves) * alignment
            for waves in range(1, min(pages, stages) + 1)
        )
        self._samples = deque(maxlen=4 * stages)
        self._seen = 0
        self.fixed_tokens = None
        self.retry_full = False

    def observe(self, tokens: int, elapsed_ms: float) -> None:
        if not (0 < tokens <= self.ceiling and 0 < elapsed_ms < math.inf):
            return
        self._samples.append((tokens, elapsed_ms))
        self._seen += 1
        if self._seen % self.stages or len(self._samples) < max(4, self.stages):
            return

        # Fit once per rotation. Collapse repeated lengths before taking the
        # outer thirds so jitter at a popular size cannot manufacture a slope.
        by_length = defaultdict(list)
        for size, ms in self._samples:
            by_length[size].append(ms)
        self.fixed_tokens = None
        if len(by_length) < 2:
            return
        points = sorted((size, median(ms)) for size, ms in by_length.items())
        width = max(1, len(points) // 3)
        x0, y0 = map(median, zip(*points[:width]))
        x1, y1 = map(median, zip(*points[-width:]))
        if x1 - x0 < self.alignment or y1 <= y0:
            return
        # Express the fixed cost in equivalent tokens (fixed / slope).
        fixed = (y0 * x1 - y1 * x0) / (y1 - y0)
        if 0 < fixed < math.inf:
            self.fixed_tokens = fixed

    def choose(
        self,
        batches: list[ScheduleBatch | None],
        slot: int,
        waiting: int,
        owner: Req | None,
        predictor: DynamicChunkSizer | None,
    ) -> int:
        """Trade pipeline fill time against repeated launches for ready work."""
        ready = waiting + int(owner is not None)
        if self.retry_full or not ready:
            return self.ceiling
        # Once a continuation competes with new work, leave the batch
        # budget to the history-based sizer and the split to the planner.
        # Make the prediction once on PP0 so every stage uses the same cap.
        if owner is not None and (waiting or self.fixed_tokens is None):
            if predictor is not None:
                predicted = predictor.predict(owner.prefix_len)
                aligned = (predicted or 0) // self.alignment * self.alignment
                if 0 < aligned < self.ceiling:
                    return aligned
            return self.ceiling
        if self.fixed_tokens is None or ready >= self.stages:
            return self.ceiling
        # The slot being replaced still contains its previous microbatch.
        busy = [
            batch.extend_num_tokens
            for i, batch in enumerate(batches)
            if i != slot and batch is not None
        ]
        fixed = self.fixed_tokens
        occupied = (len(busy) * fixed + sum(busy)) / (fixed + self.ceiling)
        if ready + occupied >= self.stages:
            return self.ceiling

        # Once a continuation starts, count launches over its original cache
        # miss, not its shrinking tail. Never probe the cache a second time.
        horizon = self.ceiling
        if owner is not None:
            total = len(owner.full_untruncated_fill_ids)
            history = owner.prefix_len
            if (
                owner.retracted_stain
                or total != len(owner.origin_input_ids)
                or not 0 < history == owner.extend_end < total
                or not isinstance(owner.cached_tokens, int)
                or not 0 <= owner.cached_tokens <= history
            ):
                return self.ceiling
            horizon = max(horizon, total - owner.cached_tokens)

        # Candidate-dependent cost in token units. A smaller first wave fills
        # idle stages sooner but pays the fixed cost for every extra launch.
        slack = self.stages - 1 - occupied
        best = math.inf
        result = self.ceiling
        # A new wave competes with both ready work and the stage time
        # already committed to batches in flight.
        pressure = ready + occupied
        for chunk in self._candidates:
            launches = math.ceil(horizon / chunk)
            cost = slack * chunk + pressure * launches * fixed
            if cost < best:
                best, result = cost, chunk
        return result
