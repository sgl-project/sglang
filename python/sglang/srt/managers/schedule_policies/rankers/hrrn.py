"""Highest response ratio next."""

from __future__ import annotations

from typing import TYPE_CHECKING, List, Optional, Set

from sglang.srt.managers.schedule_policies.rankers.base import BaseRanker, QueueMatch

if TYPE_CHECKING:
    from sglang.srt.managers.req import Req


class HrrnRanker(BaseRanker):
    match_plan = QueueMatch()
    falls_back_to_fcfs = True

    @staticmethod
    def _uncached_len(r: Req) -> int:
        """Number of tokens that must actually be prefilled for this req
        (all cache levels, device and host via hicache, counted as cached)."""
        return max(0, len(r.origin_input_ids) - r.num_matched_prefix_tokens)

    def sort(
        self,
        waiting_queue: List[Req],
        temporary_deprioritized: Set[int],
        *,
        processed_tokens: int = 0,
        running_reqs: Optional[List[Req]] = None,
    ) -> None:
        """Token-based aging: ratio = 1 + (processed_tokens - arrival_processed_tokens)
        / uncached, which equals classic HRRN's 1 + wait_sec / est_prefill_time
        when throughput is constant.

        ``processed_tokens`` is the scheduler's running count of prefilled tokens,
        snapshotted into ``arrival_processed_tokens`` when a request enters the
        waiting queue. A queue without prefill work omits it and gets rid order.
        """

        def _key(r: Req):
            rid = r.rid
            if rid in temporary_deprioritized:
                return (float("inf"), rid)
            uncached = HrrnRanker._uncached_len(r)
            if uncached <= 0:
                # No prefill work; drain immediately.
                return (-float("inf"), rid)
            waited_tokens = max(0, processed_tokens - r.arrival_processed_tokens)
            ratio_delta = waited_tokens / uncached
            return (-ratio_delta, rid)

        waiting_queue.sort(key=_key)
