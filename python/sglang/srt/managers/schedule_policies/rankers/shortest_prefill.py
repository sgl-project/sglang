"""Shortest prefill first: the least uncached prefill work goes first."""

from __future__ import annotations

import logging
import math
from typing import TYPE_CHECKING, Callable, List, Optional, Set

import msgspec

from sglang.srt.managers.schedule_policies.rankers.base import (
    BaseRanker,
    QueueMatch,
    prefill_work,
)
from sglang.srt.utils.common import ceil_div

if TYPE_CHECKING:
    from sglang.srt.managers.req import Req
    from sglang.srt.mem_cache.base_prefix_cache import BasePrefixCache

logger = logging.getLogger(__name__)

# Admission classes of shortest-prefill-first with age caps, first to last.
HARD_AGED = 0
SMALL = 1
SOFT_AGED = 2
REST = 3


class ShortestPrefillTiers(msgspec.Struct, frozen=True, kw_only=True):
    small_tokens: int = 0
    soft_age_s: float = 0.0
    hard_age_s: float = math.inf

    def __post_init__(self) -> None:
        if (
            self.small_tokens < 0
            or not math.isfinite(self.soft_age_s)
            or self.soft_age_s < 0
        ):
            raise ValueError(
                "--shortest-prefill-small-bypass-tokens and "
                "--shortest-prefill-age-cap-s must be >= 0"
            )
        if self.soft_age_s:
            if not math.isfinite(self.hard_age_s) or self.hard_age_s < self.soft_age_s:
                raise ValueError(
                    "--shortest-prefill-hard-age-cap-s requires "
                    "--shortest-prefill-age-cap-s and must be at least it"
                )
        elif self.hard_age_s != math.inf:
            raise ValueError(
                "--shortest-prefill-hard-age-cap-s requires "
                "--shortest-prefill-age-cap-s and must be at least it"
            )

    @classmethod
    def from_args(
        cls,
        *,
        small_tokens: int,
        soft_age_s: Optional[float],
        hard_age_s: Optional[float],
    ) -> Optional[ShortestPrefillTiers]:
        soft = soft_age_s or 0.0
        if small_tokens == 0 and soft == 0.0 and hard_age_s is None:
            return None
        if hard_age_s is not None and not soft:
            raise ValueError(
                "--shortest-prefill-hard-age-cap-s requires "
                "--shortest-prefill-age-cap-s and must be at least it"
            )
        hard = (
            math.inf if not soft else (2 * soft if hard_age_s is None else hard_age_s)
        )
        return cls(small_tokens=small_tokens, soft_age_s=soft, hard_age_s=hard)

    @property
    def uses_clock(self) -> bool:
        return self.soft_age_s > 0

    def is_small(self, work: int) -> bool:
        return work <= self.small_tokens

    def rank(
        self, *, work: int, entered: Optional[float], now: Optional[float]
    ) -> tuple[int, float]:
        waited = 0.0
        if self.uses_clock and entered is not None and now is not None:
            waited = now - entered
        if waited >= self.hard_age_s:
            return (HARD_AGED, entered)
        if self.is_small(work):
            return (SMALL, work)
        if self.uses_clock and waited >= self.soft_age_s:
            return (SOFT_AGED, entered)
        return (REST, work)


def validate_chunk_share_and_tiers(
    *,
    policy: str,
    share_min_tokens: int,
    has_tiers: bool,
    aging_factor: float,
) -> None:
    if share_min_tokens < 0:
        raise ValueError(
            f"--prefill-chunk-share-min-tokens must be >= 0, got {share_min_tokens}"
        )
    if has_tiers and policy != "shortest-prefill-first":
        raise ValueError(
            "--shortest-prefill-small-bypass-tokens and --shortest-prefill-age-cap-s "
            "require --schedule-policy shortest-prefill-first"
        )
    if has_tiers and aging_factor:
        raise ValueError(
            "--shortest-prefill-small-bypass-tokens and --shortest-prefill-age-cap-s "
            "cannot be combined with --shortest-prefill-aging-factor"
        )
    if share_min_tokens and (
        policy == "uniboost" or (policy == "shortest-prefill-first" and not has_tiers)
    ):
        raise ValueError(
            "--prefill-chunk-share-min-tokens does not apply to --schedule-policy "
            f"{policy}, which reserves room for shorter prefills itself; "
            "with the shortest-prefill-first small class or age caps it sets "
            "the chunked prompt's floor"
        )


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
        self.clock_now: Optional[float] = None
        self._sort_calls = 0
        # First-admitted request in the highest priority leads each shared prefix,
        # so an aged request never waits behind a newer duplicate.
        self.match_plan = QueueMatch(leader_key=self._leader_key)

    @property
    def uses_consensus_clock(self) -> bool:
        return self.tiers is not None and self.tiers.uses_clock

    def set_consensus_clock(self, now: Optional[float]) -> None:
        self.clock_now = now

    def _priority_tier(self, r: Req) -> int:
        return r.priority * self.priority_sign if self.priority_sign is not None else 0

    def _leader_key(self, r: Req) -> tuple:
        work = prefill_work(self.tree_cache, r)
        if self.tiers is not None:
            return self.tiered_rank(r, work)
        return self._priority_tier(r), work

    def prefill_rank(
        self, r: Req, work: int, processed_tokens: int
    ) -> tuple[int, float]:
        # Aging lowers the rank by the prefill work done while the request
        # waited, bounding its wait to about work / factor processed tokens.
        waited_tokens = max(0, processed_tokens - r.arrival_processed_tokens)
        return self._priority_tier(r), work - self.aging_factor * waited_tokens

    def tiered_rank(
        self, r: Req, work: int, *, now: Optional[float] = None
    ) -> tuple[int, int, float]:
        return (
            self._priority_tier(r),
            *self.tiers.rank(
                work=work,
                entered=r.prefill_queue_clock,
                now=self.clock_now if now is None else now,
            ),
        )

    def chunk_share_rule(
        self,
        tree_cache: BasePrefixCache,
        chunked_req: Req,
        remaining: int,
        budget: int,
        min_tokens: int,
        page_size: int,
        *,
        processed_tokens: int = 0,
        now: Optional[float] = None,
    ) -> Optional[tuple[int, Callable[[Req], bool]]]:
        if self.tiers is None:
            return super().chunk_share_rule(
                tree_cache,
                chunked_req,
                remaining,
                budget,
                min_tokens,
                page_size,
                processed_tokens=processed_tokens,
                now=now,
            )
        chunked_rank = self.tiered_rank(chunked_req, remaining, now=now)
        chunked_priority, chunked_class, _ = chunked_rank
        hard_aged = chunked_class == HARD_AGED
        # Without an explicit floor, keep half the pass for a hard-aged prompt
        # so the small class cannot hold it to one page a pass.
        floor = min_tokens or (budget // 2 if hard_aged else 0)
        keep = max(page_size, ceil_div(floor, page_size) * page_size)

        def eligible(req: Req) -> bool:
            work = prefill_work(tree_cache, req)
            return self.tiered_rank(req, work, now=now) < chunked_rank or (
                hard_aged
                and self.tiers.is_small(work)
                and self._priority_tier(req) <= chunked_priority
            )

        return keep, eligible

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
        if (
            waiting_queue
            and self._sort_calls % 128 == 1
            and logger.isEnabledFor(logging.INFO)
        ):
            self._log(waiting_queue, processed_tokens=processed_tokens)

    def _log(self, waiting_queue: List[Req], *, processed_tokens: int) -> None:
        tiers = ""
        if self.tiers is not None:
            counts = [0, 0, 0, 0]
            for r in waiting_queue:
                counts[self.tiered_rank(r, prefill_work(self.tree_cache, r))[1]] += 1
            tiers = (
                f" hard_aged={counts[HARD_AGED]} small={counts[SMALL]}"
                f" soft_aged={counts[SOFT_AGED]} rest={counts[REST]}"
            )
        earliest = min(r.arrival_processed_tokens for r in waiting_queue)
        logger.info(
            "Experimental shortest-prefill-first: queue=%d shortest_uncached=%d%s"
            " max_waited_prefill_tokens=%d aging_factor=%g",
            len(waiting_queue),
            prefill_work(self.tree_cache, waiting_queue[0]),
            tiers,
            max(0, processed_tokens - earliest),
            self.aging_factor,
        )
