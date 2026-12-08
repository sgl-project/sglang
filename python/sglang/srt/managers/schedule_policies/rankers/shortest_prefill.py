"""Shortest prefill first: the least uncached prefill work goes first."""

from __future__ import annotations

import logging
from functools import partial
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
        tiers: Optional[ShortestPrefillTiers] = None,
    ):
        self.tree_cache = tree_cache
        self.aging_factor = aging_factor
        self.tiers = tiers
        # The attention group's agreed wall clock of the current ranking pass,
        # which `SchedulePlanner` sets before ranking.
        self.clock_now: Optional[float] = None
        self._sort_calls = 0
        # The first of a shared-prefix group runs: make it the shortest, or a
        # short request waits behind a long one that SPF defers. Under the tiers
        # it is the member they admit first, or an aged request waits behind a
        # newer one it shares a prefix with.
        self.match_plan = QueueMatch(
            leader_key=(
                partial(prefill_work, tree_cache)
                if tiers is None
                else lambda r: self.tier_rank(r, prefill_work(tree_cache, r))
            )
        )

    def prefill_rank(self, r: Req, work: int, processed_tokens: int) -> float:
        # Aging lowers the rank by the prefill work done while the request
        # waited, bounding its wait to about work / factor processed tokens.
        waited_tokens = max(0, processed_tokens - r.arrival_processed_tokens)
        return work - self.aging_factor * waited_tokens

    def tier_rank(self, r: Req, work: int) -> Tuple[int, float]:
        return self.tiers.rank(
            work=work, entered=r.prefill_queue_clock, now=self.clock_now
        )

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
                return (
                    r.rid in temporary_deprioritized,
                    *self.tier_rank(r, work),
                    r.time_stats.wait_queue_entry_time,
                )
            return (
                r.rid in temporary_deprioritized,
                self.prefill_rank(r, work, processed_tokens),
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
