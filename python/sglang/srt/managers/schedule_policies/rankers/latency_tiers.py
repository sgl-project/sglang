"""Rank a bounded group of waiting requests by first-token and streaming tiers."""

from __future__ import annotations

import weakref
from typing import TYPE_CHECKING

from sglang.srt.managers.schedule_policies.rankers.base import BaseRanker

if TYPE_CHECKING:
    from sglang.srt.managers.req import Req

# Limit a request's competition to six peers, even across ranking passes.
_WINDOW = 7
_WEIGHTS = {"slow": 0.0, "normal": 0.5, "fast": 0.75, "ultra_fast": 1.0}


def _weight(req: Req, key: str) -> float:
    params = req.sampling_params.custom_params
    level = params.get(key) if params else None
    return _WEIGHTS.get(level, 0.5) if isinstance(level, str) else 0.5


def _pressure(running: list[Req] | None) -> float:
    if not running:
        return 0.5
    return sum(max(0.0, 2 * _weight(r, "tpot_tier") - 1) for r in running) / len(
        running
    )


class LatencyTiersRanker(BaseRanker):
    def __init__(self):
        # Retraction requeues the same Req instance for a new wait.
        self._members: tuple[tuple[weakref.ReferenceType[Req], int], ...] = ()

    def sort(
        self,
        waiting_queue: list[Req],
        temporary_deprioritized: set[int],
        *,
        processed_tokens: int = 0,
        running_reqs: list[Req] | None = None,
    ) -> None:
        head = waiting_queue[:_WINDOW]
        positions = {id(req): i for i, req in enumerate(head)}
        group = [
            r
            for ref, count in self._members
            if (r := ref()) is not None
            and r.retraction_count == count
            and id(r) in positions
        ]
        if not group:
            group = head
            self._members = tuple((weakref.ref(r), r.retraction_count) for r in group)
        if len(group) < 2:
            return

        tiers = [(_weight(r, "ttft_tier"), _weight(r, "tpot_tier")) for r in group]
        if any(pair != (0.5, 0.5) for pair in tiers):
            pressure = _pressure(running_reqs)
            max_prompt = max(1, max(len(r.origin_input_ids) for r in group))
            max_cap = max(1, max(r.sampling_params.max_new_tokens or 0 for r in group))

            def score(i: int) -> float:
                req = group[i]
                first, stream = tiers[i]
                cap = req.sampling_params.max_new_tokens
                return (
                    first
                    + 0.25 * stream
                    - pressure * len(req.origin_input_ids) / max_prompt
                    - (1 - pressure) * (max_cap if cap is None else cap) / max_cap
                )

            group = [
                group[i] for i in sorted(range(len(group)), key=score, reverse=True)
            ]

        slots = sorted(positions[id(r)] for r in group)
        for i, req in zip(slots, group):
            waiting_queue[i] = req
