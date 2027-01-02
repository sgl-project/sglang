"""Longest prefix match."""

from __future__ import annotations

from typing import TYPE_CHECKING, List, Optional, Set

from sglang.srt.managers.schedule_policies.rankers.base import BaseRanker, QueueMatch

if TYPE_CHECKING:
    from sglang.srt.managers.req import Req


class LpmRanker(BaseRanker):
    match_plan = QueueMatch()
    falls_back_to_fcfs = True

    def __init__(self, priority_sign: Optional[int] = None, *, compute_weight: int = 0):
        """``priority_sign`` orders by request priority first; None skips it."""
        self.priority_sign = priority_sign
        self.compute_weight = compute_weight

    def sort(
        self,
        waiting_queue: List[Req],
        temporary_deprioritized: Set[int],
        *,
        processed_tokens: int = 0,
        running_reqs: Optional[List[Req]] = None,
    ) -> None:
        if self.compute_weight:

            def cost(r: Req):
                uncached = max(0, len(r.origin_input_ids) - r.num_matched_prefix_tokens)
                pending = max(0, r.host_hit_length - r.host_loaded_length)
                return (
                    r.priority * self.priority_sign
                    if self.priority_sign is not None
                    else 0,
                    r.rid in temporary_deprioritized,
                    self.compute_weight * uncached + pending,
                )

            waiting_queue.sort(key=cost)
            return
        if self.priority_sign is not None:
            waiting_queue.sort(
                key=lambda r: (
                    r.priority * self.priority_sign,
                    r.rid in temporary_deprioritized,
                    -r.num_matched_prefix_tokens,
                )
            )
            return
        waiting_queue.sort(
            key=lambda r: (
                -r.num_matched_prefix_tokens
                if r.rid not in temporary_deprioritized
                else float("inf")
            )
        )
