"""Shortest prefill first: the least uncached prefill work goes first."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, List, Optional, Set, Tuple

from sglang.srt.managers.schedule_policies.rankers.base import (
    BaseRanker,
    QueueMatch,
    prefill_work,
)
from sglang.srt.managers.scheduler_components.shortest_prefill_tiers import (
    HARD_AGED,
    REST,
    SMALL,
    SOFT_AGED,
    ShortestPrefillTiers,
)

if TYPE_CHECKING:
    from sglang.srt.managers.req import Req
    from sglang.srt.mem_cache.base_prefix_cache import BasePrefixCache

logger = logging.getLogger(__name__)


class ShortestPrefillFirstRanker(BaseRanker):
    ranks_by_prefill_work = True

    def __init__(
        self,
        tree_cache: BasePrefixCache,
        aging_factor: float,
        priority_sign: Optional[int] = None,
        tiers: Optional[ShortestPrefillTiers] = None,
    ):
        self.tree_cache = tree_cache
        self.aging_factor = aging_factor
        self.priority_sign = priority_sign
        self.tiers = tiers
        # The attention group's agreed wall clock of the current ranking pass,
        # which `SchedulePlanner` sets before ranking.
        self.clock_now: Optional[float] = None
        self._sort_calls = 0
        # The request admitted first in the highest priority leads each shared
        # prefix: the shortest, or under the tiers the first of the tiers, or an
        # aged request waits behind a newer one it shares a prefix with.
        self.match_plan = QueueMatch(leader_key=self._leader_key)

    def priority_tier(self, r: Req) -> int:
        return r.priority * self.priority_sign if self.priority_sign is not None else 0

    def _leader_key(self, r: Req) -> tuple:
        work = prefill_work(self.tree_cache, r)
        if self.tiers is not None:
            return self.tiered_rank(r, work)
        return self.priority_tier(r), work

    def prefill_rank(
        self, r: Req, work: int, processed_tokens: int
    ) -> tuple[int, float]:
        # Aging lowers the rank by the prefill work done while the request
        # waited, bounding its wait to about work / factor processed tokens.
        waited_tokens = max(0, processed_tokens - r.arrival_processed_tokens)
        return self.priority_tier(r), work - self.aging_factor * waited_tokens

    def tier_rank(self, r: Req, work: int) -> Tuple[int, float]:
        return self.tiers.rank(
            work=work, entered=r.prefill_queue_clock, now=self.clock_now
        )

    def tiered_rank(self, r: Req, work: int) -> Tuple[int, int, float]:
        """(priority tier, class, key): the tiers order requests within a priority."""
        return (self.priority_tier(r), *self.tier_rank(r, work))

    def sort(
        self,
        waiting_queue: List[Req],
        temporary_deprioritized: Set[int],
        *,
        processed_tokens: int = 0,
        running_reqs: Optional[List[Req]] = None,
    ) -> None:
        def key(r: Req):
            work = prefill_work(self.tree_cache, r)
            if self.tiers is not None:
                tier, *rank = self.tiered_rank(r, work)
            else:
                tier, *rank = self.prefill_rank(r, work, processed_tokens)
            return (
                tier,
                r.rid in temporary_deprioritized,
                *rank,
                r.time_stats.wait_queue_entry_time,
            )

        waiting_queue.sort(key=key)
        self._sort_calls += 1
        if waiting_queue and self._sort_calls % 128 == 1:
            self._log(waiting_queue)

    def _log(self, waiting_queue: List[Req]) -> None:
        tiers = ""
        if self.tiers is not None:
            counts = [0, 0, 0, 0]
            for r in waiting_queue:
                counts[self.tier_rank(r, prefill_work(self.tree_cache, r))[0]] += 1
            tiers = (
                f" hard_aged={counts[HARD_AGED]} small={counts[SMALL]}"
                f" soft_aged={counts[SOFT_AGED]} rest={counts[REST]}"
            )
        logger.info(
            "Experimental shortest-prefill-first: queue=%d shortest_uncached=%d%s",
            len(waiting_queue),
            prefill_work(self.tree_cache, waiting_queue[0]),
            tiers,
        )
