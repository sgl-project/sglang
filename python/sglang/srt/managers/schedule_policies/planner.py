from __future__ import annotations

import logging
import math
import os
import random
from functools import partial
from typing import TYPE_CHECKING, Callable, Iterable, List, Optional, Set

import torch

from sglang.srt.environ import envs
from sglang.srt.managers.mm_cache_proof import is_mm_page_proof_namespace
from sglang.srt.managers.schedule_policies.bounded_lpm import BoundedLpmAdmission
from sglang.srt.managers.schedule_policies.policy import SchedulePolicy
from sglang.srt.managers.schedule_policies.rankers.base import (
    BaseRanker,
    NoMatch,
    QueueMatch,
    prefill_work,
)
from sglang.srt.managers.schedule_policies.rankers.cache_agnostic import (
    FcfsRanker,
    LofRanker,
    RandomRanker,
    RoutingKeyRanker,
)
from sglang.srt.managers.schedule_policies.rankers.dfs_weight import DfsWeightRanker
from sglang.srt.managers.schedule_policies.rankers.hrrn import HrrnRanker
from sglang.srt.managers.schedule_policies.rankers.lpm import LpmRanker
from sglang.srt.managers.schedule_policies.rankers.shortest_prefill import (
    ShortestPrefillFirstRanker,
)
from sglang.srt.managers.schedule_policies.rankers.uniboost import UniBoostRanker
from sglang.srt.managers.schedule_policies.uniboost_gamma_ada import (
    GammaAdaController,
)
from sglang.srt.managers.scheduler_components.prefill_admission import PrefillAdder
from sglang.srt.managers.scheduler_components.prefill_chunk_sharer import (
    PrefillChunkSharer,
)
from sglang.srt.managers.scheduler_components.shortest_prefill_tiers import (
    HARD_AGED,
    ShortestPrefillTiers,
)
from sglang.srt.mem_cache.base_prefix_cache import (
    BasePrefixCache,
    InsertParams,
    MatchPrefixParams,
    zero_match_result,
)
from sglang.srt.mem_cache.common import match_kv_cache, touch_waiting_prefix
from sglang.srt.mem_cache.radix_cache import RadixCache, RadixKey
from sglang.srt.runtime_context import get_disagg, get_memory
from sglang.srt.utils.common import ceil_align, ceil_div

if TYPE_CHECKING:
    from sglang.srt.managers.req import Req

logger = logging.getLogger(__name__)

# Requests with at most this many cached tokens are checked for prefixes shared
# within the waiting queue; -1 disables the check.
IN_BATCH_PREFIX_CACHING_CHECK_THRESHOLD = int(
    os.environ.get("IN_BATCH_PREFIX_CACHING_CHECK_THRESHOLD", "32")
)

# A checked request sharing at least this many tokens with one ahead of it in
# the waiting queue is deprioritized.
IN_BATCH_PREFIX_CACHING_DEPRIORITIZE_THRESHOLD = int(
    os.environ.get("IN_BATCH_PREFIX_CACHING_DEPRIORITIZE_THRESHOLD", "32")
)

# Arbitrary; bounds per-round prefix work on the waiting queue.
WAITING_QUEUE_PREFIX_MATCH_MAX = 128

# Bound the walk cost using scheduling passes, which agree across TP ranks.
WAITING_PREFIX_REFRESH_INTERVAL = 32

# A chunked request forced to skip this many passes in a row runs in the next.
FORCED_SKIP_MAX_IN_A_ROW = 4


class ForcedChunkSkip:
    def __init__(self, prob: float):
        self._prob = prob
        # Seeded, so the TP and PP ranks of one attention-DP group skip alike.
        self._rng = random.Random(0)
        self._in_a_row = 0

    def skips(self) -> bool:
        if (
            self._in_a_row < FORCED_SKIP_MAX_IN_A_ROW
            and self._rng.random() < self._prob
        ):
            self._in_a_row += 1
            return True
        self._in_a_row = 0
        return False


class SchedulePlanner:
    """Plans each scheduling pass: ranks the waiting queue under the configured
    policy, matches prefixes for it, and bounds the resumed chunked request."""

    def __init__(
        self,
        policy: str,
        tree_cache: BasePrefixCache,
        enable_hierarchical_cache: bool,
        enable_priority_scheduling: bool,
        schedule_low_priority_values_first: bool,
        shortest_prefill_aging_factor: float = 0.0,
        bounded_lpm_enabled: bool = True,
        *,
        uniboost_gamma: float = 10.0,
        enable_uniboost_gamma_ada: bool = False,
        uniboost_rank_invariant: bool = False,
        uniboost_step_clock: Optional[Callable[[], int]] = None,
        prefill_chunk_share_min_tokens: int = 0,
        shortest_prefill_tiers: Optional[ShortestPrefillTiers] = None,
    ):
        self.on_bounded_lpm_state_change: Optional[Callable[[bool], None]] = None
        try:
            policy_enum = SchedulePolicy(policy)
        except ValueError:
            raise ValueError(f"Unknown schedule_policy: {policy=}")
        if policy_enum == SchedulePolicy.SHORTEST_PREFILL_FIRST and tree_cache.disable:
            raise ValueError(
                "Experimental shortest-prefill-first requires prefix caching"
            )
        if not math.isfinite(shortest_prefill_aging_factor) or (
            shortest_prefill_aging_factor < 0
        ):
            raise ValueError(
                f"shortest_prefill_aging_factor must be finite and >= 0, got {shortest_prefill_aging_factor}"
            )
        if (
            shortest_prefill_aging_factor
            and policy_enum != SchedulePolicy.SHORTEST_PREFILL_FIRST
        ):
            raise ValueError(
                "shortest_prefill_aging_factor requires schedule_policy=shortest-prefill-first"
            )
        self.tree_cache = tree_cache
        priority_sign = (
            (1 if schedule_low_priority_values_first else -1)
            if enable_priority_scheduling
            else None
        )

        if enable_uniboost_gamma_ada and policy_enum != SchedulePolicy.UNIBOOST:
            raise ValueError(
                "enable_uniboost_gamma_ada requires schedule_policy=uniboost"
            )
        # Owned here: the scheduler feeds it finished requests, the planner stamps
        # first-seen steps, and the UniBoost ranker reads its gamma.
        self.uniboost_gamma_ada: Optional[GammaAdaController] = (
            GammaAdaController(
                uniboost_gamma,
                step_clock=uniboost_step_clock if uniboost_rank_invariant else None,
            )
            if enable_uniboost_gamma_ada
            else None
        )

        def make_ranker(p: SchedulePolicy) -> BaseRanker:
            if p == SchedulePolicy.FCFS:
                return FcfsRanker(priority_sign)
            elif p == SchedulePolicy.LOF:
                return LofRanker(priority_sign)
            elif p == SchedulePolicy.RANDOM:
                return RandomRanker()
            elif p == SchedulePolicy.ROUTING_KEY:
                return RoutingKeyRanker()
            elif p == SchedulePolicy.LPM:
                return LpmRanker(priority_sign)
            elif p == SchedulePolicy.DFS_WEIGHT:
                return DfsWeightRanker(tree_cache)
            elif p == SchedulePolicy.HRRN:
                return HrrnRanker()
            elif p == SchedulePolicy.SHORTEST_PREFILL_FIRST:
                return ShortestPrefillFirstRanker(
                    tree_cache,
                    shortest_prefill_aging_factor,
                    priority_sign,
                    shortest_prefill_tiers,
                )
            elif p == SchedulePolicy.UNIBOOST:
                return UniBoostRanker(
                    tree_cache,
                    uniboost_gamma,
                    self.uniboost_gamma_ada,
                    uniboost_rank_invariant,
                    priority_sign,
                )
            raise ValueError(f"No ranker for schedule_policy: {p}")

        self.ranker = make_ranker(policy_enum)
        # A ranker that matches every waiting request falls back to FCFS without
        # a prefix cache. UniBoost matches only a head window and still works
        # without one: every prompt token counts as uncached work.
        if isinstance(self.ranker.match_plan, QueueMatch) and tree_cache.disable:
            policy_enum = SchedulePolicy.FCFS
            self.ranker = make_ranker(policy_enum)
        if prefill_chunk_share_min_tokens < 0:
            raise ValueError(
                f"prefill_chunk_share_min_tokens must be >= 0, got {prefill_chunk_share_min_tokens}"
            )
        is_spf = policy_enum == SchedulePolicy.SHORTEST_PREFILL_FIRST
        if shortest_prefill_tiers is not None and not is_spf:
            raise ValueError(
                "the shortest-prefill-first small class and age caps require "
                "schedule_policy=shortest-prefill-first"
            )
        if prefill_chunk_share_min_tokens and (
            policy_enum == SchedulePolicy.UNIBOOST
            or (is_spf and shortest_prefill_tiers is None)
        ):
            raise ValueError(
                "prefill_chunk_share_min_tokens does not apply to schedule_policy="
                f"{policy_enum.value}, which reserves room for shorter prefills itself; "
                "with the shortest-prefill-first small class or age caps it sets "
                "the chunked prompt's floor"
            )
        self._tiers = shortest_prefill_tiers
        # Under the tiers it is only the chunked prompt's floor per pass.
        self._chunk_share_min_tokens = prefill_chunk_share_min_tokens
        self._chunk_sharer = (
            PrefillChunkSharer(
                min_tokens=prefill_chunk_share_min_tokens,
                match_prefix=self._match_for_ranking,
                prefill_work=partial(prefill_work, tree_cache),
                chunk_charge=self._continuing_chunk_charge,
                scan_limit=WAITING_QUEUE_PREFIX_MATCH_MAX,
            )
            if prefill_chunk_share_min_tokens and not is_spf
            else None
        )
        self._lpm_with_priority = (
            policy_enum == SchedulePolicy.LPM and enable_priority_scheduling
        )
        # A fixed bounded batch could hold a new higher-priority request behind
        # committed lower-priority members, so lpm with priority sorts per pass instead.
        if self._lpm_with_priority and bounded_lpm_enabled:
            logger.warning(
                "Disabling bounded LPM because --schedule-policy lpm is combined "
                "with --enable-priority-scheduling."
            )
            bounded_lpm_enabled = False
        self._bounded: Optional[BoundedLpmAdmission] = (
            BoundedLpmAdmission(
                tree_cache,
                enable_hierarchical_cache,
                self._rank_bounded_batch,
                WAITING_QUEUE_PREFIX_MATCH_MAX,
            )
            if policy_enum == SchedulePolicy.LPM and bounded_lpm_enabled
            else None
        )
        self._fcfs_fallback = FcfsRanker()
        self._priority_fcfs = FcfsRanker(priority_sign)
        self._waiting_prefix_refresh_calls = 0
        self._forced_skip = ForcedChunkSkip(
            envs.SGLANG_TEST_FORCE_SKIP_CHUNK_PROB.get()
        )

        self._in_batch_prefix_tree = RadixCache.create_simulated()

    def calc_priority(
        self,
        waiting: Iterable[Req],
        running_reqs: Optional[List[Req]] = None,
        processed_tokens: int = 0,
        bootstrap_queue: Iterable[Req] = (),
        consensus_now: Optional[float] = None,
    ) -> List[Req]:
        """The waiting requests in the order the policy admits them. Under the
        shortest-prefill-first age caps, `consensus_now` is the attention group's
        agreed wall clock (see `needs_consensus_clock`)."""
        waiting_queue = list(waiting)
        if self._tiers is not None:
            self._stamp_queue_clock(waiting_queue, consensus_now)
        if (
            self._bounded is not None
            and self._bounded.refresh(waiting_queue)
            and self.on_bounded_lpm_state_change is not None
        ):
            self.on_bounded_lpm_state_change(self._bounded.active)

        if self.bounded_lpm_active:
            self._bounded.reset_skipped()
            # Non-members keep the FCFS refresh cadence and cap.
            tail = self._bounded.outside_members(waiting_queue)
            self._prepare_unranked_tail(tail, bootstrap_queue)
            return self._bounded.order(tail)

        if self._lpm_with_priority:
            return self._sort_lpm_with_priority(waiting_queue, bootstrap_queue)

        ranker = self._active_ranker(waiting_queue)
        if (
            self._priority_fcfs.priority_sign is not None
            and not isinstance(ranker.match_plan, NoMatch)
            and get_disagg().disaggregation_mode == "decode"
        ):
            # Decode preallocation and retraction own the prefix metadata.
            self._priority_fcfs.sort(waiting_queue, set())
            return waiting_queue
        if self.uniboost_gamma_ada is not None:
            # gamma-Ada measures latency from a request's first ranking pass.
            self.uniboost_gamma_ada.stamp_first_seen(waiting_queue)
        plan = ranker.match_plan
        if isinstance(plan, NoMatch):
            # Cache-agnostic policies sort without matching; match anyway so the load
            # snapshot sees num_matched_prefix_tokens.
            if self._matches_unranked_waiting():
                for r in waiting_queue:
                    match_kv_cache(r, self.tree_cache)
            ranker.sort(
                waiting_queue,
                set(),
                processed_tokens=processed_tokens,
                running_reqs=running_reqs,
            )
        elif isinstance(plan, QueueMatch):
            temporary_deprioritized = self._compute_prefix_matches(
                waiting_queue, plan.leader_key
            )
            ranker.sort(
                waiting_queue,
                temporary_deprioritized,
                processed_tokens=processed_tokens,
                running_reqs=running_reqs,
            )
        else:
            self._match_head_window(
                waiting_queue, ranker, processed_tokens, running_reqs
            )

        # A queue match already touched every request while matching.
        if not isinstance(plan, QueueMatch):
            self._touch_waiting_prefixes(waiting_queue, bootstrap_queue)
        return waiting_queue

    def _sort_lpm_with_priority(
        self, waiting_queue: List[Req], bootstrap_queue: Iterable[Req]
    ) -> List[Req]:
        """Priority first, then longest cached prefix within a priority.

        Only the first WAITING_QUEUE_PREFIX_MATCH_MAX requests in (priority, arrival)
        order are prefix-matched; the tail keeps that order, so priority still holds
        where plain lpm falls back to unsorted FCFS.
        """
        self._priority_fcfs.sort(waiting_queue, set())
        # NOTE: a decode server's prefix_len and last_node come from prealloc or
        # retraction; matching here would overwrite them.
        if get_disagg().disaggregation_mode == "decode":
            return waiting_queue
        head = waiting_queue[:WAITING_QUEUE_PREFIX_MATCH_MAX]
        tail = waiting_queue[WAITING_QUEUE_PREFIX_MATCH_MAX:]
        if tail:
            self._prepare_unranked_tail(tail, bootstrap_queue)
        temporary_deprioritized = self._compute_prefix_matches(
            head, self.ranker.match_plan.leader_key
        )
        self.ranker.sort(head, temporary_deprioritized)
        return head + tail

    def _matches_unranked_waiting(self) -> bool:
        """Whether waiting requests the ranking does not match get a prefix match
        anyway: cheap on a fast-match cache, and never on decode, which does not
        prefill."""
        return (
            self.tree_cache.supports_fast_match_prefix()
            and get_disagg().disaggregation_mode != "decode"
        )

    def _prepare_unranked_tail(
        self, tail: List[Req], bootstrap_queue: Iterable[Req]
    ) -> None:
        """Before the head of the queue is matched: give the tail a prefix length
        on a fast-match cache and touch its prefixes, so the head's prefixes are
        the most recent."""
        if self._matches_unranked_waiting():
            for r in tail:
                r.init_next_round_input(self.tree_cache)
        self._touch_waiting_prefixes(tail, bootstrap_queue)

    @property
    def bounded_lpm_active(self) -> bool:
        """Whether admission is limited to bounded LPM's current batch."""
        return self._bounded is not None and self._bounded.active

    def retire_waiting_members(self, reqs: Iterable[Req]) -> None:
        if self._bounded is not None:
            self._bounded.retire(reqs)

    def mark_admission_skipped(self, req: Req) -> None:
        if self._bounded is not None:
            self._bounded.mark_skipped(req)

    def admission_candidates(self, waiting: Iterable[Req]) -> Iterable[Req]:
        """The requests admission may try, in order: the whole queue, or under
        bounded LPM its current batch and at most one fallback batch."""
        if not self.bounded_lpm_active:
            yield from waiting
            return
        yield from self._bounded.candidates(waiting)

    def allows_admission(self, req: Req) -> bool:
        return self._bounded is None or self._bounded.allows_admission(req)

    def _touch_waiting_prefixes(
        self,
        waiting_queue: List[Req],
        bootstrap_queue: Iterable[Req] = (),
    ) -> None:
        # Head last, so LRU evicts in reverse admission order; other eviction
        # strategies ignore recency.
        bootstrap_max = envs.SGLANG_WAITING_PREFIX_REFRESH_BOOTSTRAP_MAX.get()
        if (
            not (waiting_queue or (bootstrap_queue and bootstrap_max > 0))
            or not envs.SGLANG_ENABLE_WAITING_PREFIX_REFRESH.get()
            or get_disagg().disaggregation_mode == "decode"
            or get_memory().radix_eviction_policy.lower()
            not in ("lru", "joint_lru", "state_cost")
            or self.tree_cache.supports_fast_match_prefix()
            or not self.tree_cache.supports_prefix_sharing()
        ):
            return
        refresh = (
            self._waiting_prefix_refresh_calls % WAITING_PREFIX_REFRESH_INTERVAL == 0
        )
        self._waiting_prefix_refresh_calls += 1
        if not refresh:
            return
        # Bootstrap-queued requests run after the waiting queue, so touch them first.
        for r in reversed(list(bootstrap_queue)[:bootstrap_max]):
            touch_waiting_prefix(r, self.tree_cache)
        for r in reversed(waiting_queue[:WAITING_QUEUE_PREFIX_MATCH_MAX]):
            touch_waiting_prefix(r, self.tree_cache)

    def _active_ranker(self, waiting_queue: List[Req]) -> BaseRanker:
        if (
            self.ranker.falls_back_to_fcfs
            and len(waiting_queue) > WAITING_QUEUE_PREFIX_MATCH_MAX
        ):
            return self._fcfs_fallback
        return self.ranker

    def waiting_queue_prefix_matched(self, waiting_queue: List[Req]) -> bool:
        if self.bounded_lpm_active:
            return False
        ranker = self._active_ranker(waiting_queue)
        return (
            not isinstance(ranker.match_plan, NoMatch)
            or self.tree_cache.supports_fast_match_prefix()
        )

    def _rank_bounded_batch(self, batch: List[Req]) -> None:
        temporary_deprioritized = self._compute_prefix_matches(
            batch, self.ranker.match_plan.leader_key
        )
        self.ranker.sort(batch, temporary_deprioritized)

    def _compute_prefix_matches(
        self,
        waiting_queue: List[Req],
        leader_key: Optional[Callable[[Req], float | tuple[int, float]]] = None,
    ) -> Set[int]:
        temporary_deprioritized: Set[int] = set()
        self._in_batch_prefix_tree.reset()

        # In-batch prefix caching: of the requests with almost nothing cached that
        # share a prefix, only one runs, so the shared prefix is computed once.
        candidates = []
        for r in waiting_queue:
            prefix_ids = r.origin_input_ids + r.output_ids
            self._match_for_ranking(r, prefix_ids)
            if r.prefix_len <= IN_BATCH_PREFIX_CACHING_CHECK_THRESHOLD:
                threshold = IN_BATCH_PREFIX_CACHING_DEPRIORITIZE_THRESHOLD
                if is_mm_page_proof_namespace(r.cache_salt):
                    # the temporary tree compares single tokens, so require an
                    # entire cache page before counting a media match
                    threshold = ceil_align(threshold, self.tree_cache.page_size)
                candidates.append((r, prefix_ids[:threshold], threshold))

        if leader_key is not None:
            # The first of a shared-prefix group runs.
            candidates.sort(key=lambda c: leader_key(c[0]))

        for r, key_ids, threshold in candidates:
            key = RadixKey.from_req(r, key_ids)
            match_result = self._in_batch_prefix_tree.match_prefix(
                MatchPrefixParams(key=key)
            )
            if envs.SGLANG_RADIX_FORCE_MISS.get():
                match_result = zero_match_result(
                    self._in_batch_prefix_tree, match_result, extra_key=r.extra_key
                )
            if match_result.device_prefix_len >= threshold:
                temporary_deprioritized.add(r.rid)
            else:
                # Insert with a dummy value; only the keys are matched.
                self._in_batch_prefix_tree.insert(
                    InsertParams(
                        key=key,
                        value=torch.empty(len(key_ids), dtype=torch.bool),
                    )
                )
        return temporary_deprioritized

    def _match_for_ranking(self, r: Req, token_ids=None) -> None:
        # The external store lookup is a remote call plus a collective, so ranking
        # does it once per request and reuses the hit; admission looks up afresh.
        probe = r.external_hit_end is None
        match_kv_cache(r, self.tree_cache, token_ids, probe_external=probe)
        if not self.tree_cache.probes_external_store():
            return
        if probe:
            r.external_hit_end = r.num_matched_prefix_tokens
        else:
            r.num_matched_prefix_tokens = max(
                r.num_matched_prefix_tokens, r.external_hit_end
            )

    def _match_head_window(
        self,
        waiting_queue: List[Req],
        ranker: BaseRanker,
        processed_tokens: int,
        running_reqs: Optional[List[Req]],
    ) -> None:
        plan = ranker.match_plan

        def rank(queue: List[Req], temporary_deprioritized: Set[int]) -> None:
            ranker.sort(
                queue,
                temporary_deprioritized,
                processed_tokens=processed_tokens,
                running_reqs=running_reqs,
            )

        if self.tree_cache.disable:
            rank(waiting_queue, set())
            return
        if len(waiting_queue) > plan.window:
            # Past the head window, a request is matched only when first seen
            # (new or retracted: last_node is None); its count may go stale.
            for r in waiting_queue:
                if r.last_node is None:
                    self._match_for_ranking(r)
            rank(waiting_queue, set())
        window = waiting_queue[: plan.window]
        temporary_deprioritized = self._compute_prefix_matches(window, plan.leader_key)
        rank(window, temporary_deprioritized)
        # As in LPM and shortest-prefill-first, a request sharing a leader's
        # uncached prefix waits at the end of the queue until the leader has
        # cached it.
        waiting_queue[:] = (
            [r for r in window if r.rid not in temporary_deprioritized]
            + waiting_queue[plan.window :]
            + [r for r in window if r.rid in temporary_deprioritized]
        )
        if self._priority_fcfs.priority_sign is not None:
            # Shared-prefix followers wait at the end of their own priority.
            priority_sign = self._priority_fcfs.priority_sign
            waiting_queue.sort(key=lambda r: r.priority * priority_sign)

    def poll_storage_prefetches(self, waiting_queue: Iterable[Req]) -> None:
        """Observe finished storage prefetches before ranking. Completion is
        otherwise observed only when admission reaches a request, which a
        request still ranked by its unloaded prefix may never do."""
        if (
            not self.ranker.ranks_by_prefill_work
            or not self.tree_cache.can_poll_prefetch_progress()
        ):
            return
        self.tree_cache.poll_prefetch_progress(
            [req.cache_request_handle for req in waiting_queue]
        )

    def _ranked_chunk_tokens(
        self,
        chunked_req: Req,
        waiting_queue: List[Req],
        budget: int,
        page_size: int,
        *,
        processed_tokens: int,
    ) -> int:
        """Shorten the chunk for the waiting requests that rank ahead of it under
        shortest-prefill-first or UniBoost."""
        if not self.ranker.ranks_by_prefill_work or budget < 2 * page_size:
            return budget
        remaining = len(chunked_req.full_untruncated_fill_ids) - chunked_req.prefix_len
        chunked_rank = self.ranker.prefill_rank(
            chunked_req, remaining, processed_tokens
        )
        reserved = 0
        for req in waiting_queue:
            work = prefill_work(self.tree_cache, req)
            charge = self._continuing_chunk_charge(req, page_size)
            if (
                self.ranker.prefill_rank(req, work, processed_tokens) >= chunked_rank
                or reserved + charge > budget - page_size
            ):
                break
            reserved += charge
        if not reserved:
            return budget
        # Page alignment keeps continuation boundaries allocator-compatible.
        return (budget - reserved) // page_size * page_size

    def _continuing_chunk_charge(self, req: Req, page_size: int) -> int:
        """Pass tokens admission charges req beside a continuing chunk."""
        work = prefill_work(self.tree_cache, req)
        # Admission also charges the chunk a hit's encoder replay rows. It
        # re-matches the prefix, but a longer page-aligned match adds at most
        # as many replay rows as it drops extend tokens, so this still fits.
        cached = len(req.origin_input_ids) + len(req.output_ids) - work
        return ceil_div(work, page_size) * page_size + PrefillAdder._replay_len(
            req, cached
        )

    @property
    def needs_consensus_clock(self) -> bool:
        """Whether calc_priority needs `consensus_now`: the age caps compare
        waits, which ranks sharing a queue must agree on."""
        return self._tiers is not None and self._tiers.uses_clock

    def _stamp_queue_clock(
        self, waiting_queue: List[Req], consensus_now: Optional[float]
    ) -> None:
        self.ranker.clock_now = consensus_now
        if consensus_now is None or not self.needs_consensus_clock:
            return
        for r in waiting_queue:
            if r.prefill_queue_clock is None:
                r.prefill_queue_clock = consensus_now

    def _tiered_chunk_limit(
        self,
        chunked_req: Req,
        waiting_queue: List[Req],
        budget: int,
        page_size: int,
        *,
        join_slots: int,
        kv_admits: Callable[[Req], bool],
    ) -> Optional[int]:
        """Reserve room beside the continuing chunk for the waiting requests that
        rank ahead of it, and for the small class even when the chunk was
        hard-aged ahead of it, so a long aged prompt never holds a whole pass; the
        chunk keeps at least the --prefill-chunk-share-min-tokens floor."""
        if join_slots <= 0:
            return None
        remaining = len(chunked_req.full_untruncated_fill_ids) - chunked_req.prefix_len
        chunked_rank = self.ranker.tiered_rank(chunked_req, remaining)
        chunked_priority, chunked_class, _ = chunked_rank
        hard_aged = chunked_class == HARD_AGED
        floor = self._chunk_share_min_tokens
        if not floor and hard_aged:
            # Arbitrary: half the pass, so the small class cannot hold a hard-aged
            # prompt to one page a pass and its wait stays bounded.
            floor = budget // 2
        keep = max(page_size, ceil_div(floor, page_size) * page_size)
        reserved = 0
        joined = 0
        for req in waiting_queue[:WAITING_QUEUE_PREFIX_MATCH_MAX]:
            work = prefill_work(self.tree_cache, req)
            # A small chunk keeps the class's shortest-first order, and no
            # request passes the chunk's priority.
            if not (
                self.ranker.tiered_rank(req, work) < chunked_rank
                or (
                    hard_aged
                    and self._tiers.is_small(work)
                    and self.ranker.priority_tier(req) <= chunked_priority
                )
            ):
                continue
            charge = self._continuing_chunk_charge(req, page_size)
            # Admission passes over a request that does not fit, as here.
            if reserved + charge > budget - keep:
                continue
            if not kv_admits(req):
                # Admission ends at the first request the KV refuses, too.
                break
            reserved += charge
            joined += 1
            if joined == join_slots:
                break
        if not reserved:
            return None
        return (budget - reserved) // page_size * page_size

    def next_chunk_tokens(
        self,
        chunked_req: Req,
        waiting_queue: List[Req],
        budget: int,
        page_size: int,
        *,
        processed_tokens: int,
        join_slots: int,
        kv_admits: Callable[[Req], bool],
    ) -> int:
        """The most tokens the chunked request may take this pass out of
        ``budget``; 0 skips it. `join_slots` is how many requests admission could
        still add beside it, and `kv_admits(req)` whether req fits the KV beside
        the requests it admitted before, once a capped chunk commits its rest."""
        if self._forced_skip.skips():
            return 0
        # Chunk sharing and the tiers keep the chunk at least a page, so their
        # cap never skips it.
        if self._chunk_sharer is not None:
            limit = self._chunk_sharer.chunk_limit(
                chunked_req=chunked_req,
                waiting_queue=waiting_queue,
                budget=budget,
                page_size=page_size,
                prefix_matched=self.waiting_queue_prefix_matched(waiting_queue),
                join_slots=join_slots,
                kv_admits=kv_admits,
            )
        elif self._tiers is not None:
            limit = None
            if budget >= 2 * page_size:
                limit = self._tiered_chunk_limit(
                    chunked_req,
                    waiting_queue,
                    budget,
                    page_size,
                    join_slots=join_slots,
                    kv_admits=kv_admits,
                )
        else:
            return self._ranked_chunk_tokens(
                chunked_req,
                waiting_queue,
                budget,
                page_size,
                processed_tokens=processed_tokens,
            )
        return budget if limit is None else limit

    def fits_shared_chunk(
        self, req: Req, rem_chunk_tokens: Optional[int], page_size: int
    ) -> bool:
        """Whether req may try to join a pass beside a continuing chunk. With chunk
        sharing or the shortest-prefill-first tiers, a request longer than what the
        pass has left is passed over instead of ending admission; otherwise true."""
        if self._chunk_sharer is not None:
            return self._chunk_sharer.can_join(
                req=req, rem_chunk_tokens=rem_chunk_tokens, page_size=page_size
            )
        if self._tiers is not None:
            return (
                rem_chunk_tokens is None
                or self._continuing_chunk_charge(req, page_size) <= rem_chunk_tokens
            )
        return True
