"""Depth-first search weighting over the prefix tree."""

from __future__ import annotations

from typing import TYPE_CHECKING, List, Optional, Set

from sglang.srt.managers.schedule_policies.rankers.base import BaseRanker, QueueMatch

if TYPE_CHECKING:
    from sglang.srt.managers.req import Req
    from sglang.srt.mem_cache.base_prefix_cache import BasePrefixCache


class DfsWeightRanker(BaseRanker):
    match_plan = QueueMatch(deduplicate=False)

    def __init__(
        self, tree_cache: BasePrefixCache, priority_sign: Optional[int] = None
    ):
        self.tree_cache = tree_cache
        self.priority_sign = priority_sign

    def sort(
        self,
        waiting_queue: List[Req],
        temporary_deprioritized: Set[int],
        *,
        processed_tokens: int = 0,
        running_reqs: Optional[List[Req]] = None,
    ) -> None:
        order = self.tree_cache.dfs_weight_order(
            [req.last_node for req in waiting_queue]
        )
        waiting_queue[:] = [waiting_queue[index] for index in order]
        if self.priority_sign is not None:
            waiting_queue.sort(key=lambda r: r.priority * self.priority_sign)
