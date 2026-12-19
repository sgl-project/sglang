"""The interface every ranker implements, the prefix matching it asks
`SchedulePlanner` to run before ranking, and ``prefill_work``, which the
work-ranking rankers and the planner's chunk limit share."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, List, Optional, Set, Union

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
    from storage, at least 1."""
    cached = max(
        r.num_matched_prefix_tokens,
        tree_cache.staged_storage_prefix_end(r.cache_request_handle),
    )
    return max(1, len(r.origin_input_ids) + len(r.output_ids) - cached)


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
    # `SchedulePlanner` polls storage prefetches before ranking and caps the
    # active prefill chunk to leave room for requests ranked ahead of it.
    ranks_by_prefill_work: bool = False

    def match_leader_key(
        self, processed_tokens: int = 0
    ) -> Optional[Callable[[Req], Any]]:
        """Key that picks a shared-prefix group's leader, for plans that dedup."""
        if isinstance(self.match_plan, (QueueMatch, HeadWindowMatch)):
            return self.match_plan.leader_key
        return None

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
