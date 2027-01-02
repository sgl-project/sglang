"""The interface every ranker implements, the prefix matching it asks
`SchedulePlanner` to run before ranking, and ``prefill_work``, which the
work-ranking rankers and the planner's chunk limit share."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, List, Optional, Set, Union

from sglang.srt.runtime_context import get_schedule

if TYPE_CHECKING:
    from sglang.srt.managers.req import Req
    from sglang.srt.mem_cache.base_prefix_cache import BasePrefixCache


@dataclass(frozen=True)
class NoMatch:
    """Rank without reading prefix matches."""


@dataclass(frozen=True)
class QueueMatch:
    """Match every waiting request, then deduplicate shared uncached prefixes:
    of the requests sharing one, the first by ``leader_key`` (or by queue order)
    runs and the rest are temporarily deprioritized."""

    leader_key: Optional[Callable[[Req], float | tuple[int, float]]] = None


@dataclass(frozen=True)
class HeadWindowMatch:
    """Match a request only when first seen and rank the queue, then match and
    deduplicate the first ``window`` requests, rank them, and move the
    deprioritized ones to the end of the queue."""

    window: int
    leader_key: Callable[[Req], float | tuple[int, float]]


MatchPlan = Union[NoMatch, QueueMatch, HeadWindowMatch]


def prefill_work(tree_cache: BasePrefixCache, r: Req) -> int:
    """The prompt and output tokens of ``r`` not yet cached on device or staged
    from storage, at least 1. A feasible SWA replay replaces its recovered prefix."""
    cached = max(
        r.num_matched_prefix_tokens,
        tree_cache.staged_storage_prefix_end(r.cache_request_handle),
    )
    work = len(r.origin_input_ids) + len(r.output_ids) - cached
    if r.swa_recompute_hit_length:
        from sglang.srt.mem_cache.unified_cache.swa_recompute import (
            swa_recompute_fits_chunk,
        )

        chunk = get_schedule().chunked_prefill_size
        if swa_recompute_fits_chunk(
            chunk if chunk and chunk > 0 else None,
            tree_cache.swa_recompute_len,
            tree_cache.page_size,
        ):
            work += tree_cache.swa_recompute_len - r.swa_recompute_hit_length
    return max(1, work)


class BaseRanker:
    """Orders the waiting queue for admission.

    A ranker reads requests, their prefix matches, and the tree cache. It never
    matches prefixes (`SchedulePlanner` does, following ``match_plan``) and
    writes no request or tree state.
    """

    match_plan: MatchPlan = NoMatch()
    # On a long waiting queue (`SchedulePlanner` sets the length), rank as plain
    # FCFS without matching.
    falls_back_to_fcfs: bool = False
    # Admission order follows uncached prefill work (``prefill_rank``):
    # `SchedulePlanner` polls storage prefetches before ranking and shares the
    # active prefill pass with requests ranked ahead of the chunk.
    ranks_by_prefill_work: bool = False
    uses_consensus_clock: bool = False

    def set_consensus_clock(self, now: Optional[float]) -> None:
        pass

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
        if not self.ranks_by_prefill_work:
            return None
        chunked_rank = self.prefill_rank(chunked_req, remaining, processed_tokens)
        return (
            page_size,
            lambda req: (
                self.prefill_rank(req, prefill_work(tree_cache, req), processed_tokens)
                < chunked_rank
            ),
        )

    def sort(
        self,
        waiting_queue: List[Req],
        temporary_deprioritized: Set[int],
        *,
        processed_tokens: int = 0,
        running_reqs: Optional[List[Req]] = None,
    ) -> None:
        """Sort ``waiting_queue`` in place, admitted first. ``temporary_deprioritized``
        holds the rids that share an uncached prefix with a request ahead."""
        raise NotImplementedError

    def prefill_rank(
        self, r: Req, work: int, processed_tokens: int
    ) -> float | tuple[int, float]:
        """The admission rank of ``r`` with ``work`` prefill tokens left; lower
        goes first."""
        raise NotImplementedError
