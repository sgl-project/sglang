from __future__ import annotations

import logging
import math
import os
import random
import zlib
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    Iterable,
    List,
    NamedTuple,
    Optional,
    Set,
)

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
    ShortestPrefillTiers,
    validate_chunk_share_and_tiers,
)
from sglang.srt.managers.schedule_policies.rankers.uniboost import UniBoostRanker
from sglang.srt.managers.schedule_policies.uniboost_gamma_ada import (
    GammaAdaController,
)
from sglang.srt.mem_cache.base_prefix_cache import BasePrefixCache
from sglang.srt.mem_cache.common import match_kv_cache, touch_waiting_prefix
from sglang.srt.mem_cache.prefill_match import PrefixMatchMode
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.model_executor.encoder_swa_replay import prefill_replay_len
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

# Bounds per-round prefix work on the waiting queue.
WAITING_QUEUE_PREFIX_MATCH_MAX = envs.SGLANG_WAITING_QUEUE_PREFIX_MATCH_MAX.get()

# Bound the walk cost using scheduling passes, which agree across TP ranks.
WAITING_PREFIX_REFRESH_INTERVAL = 32

# A chunked request forced to skip this many passes in a row runs in the next.
FORCED_SKIP_MAX_IN_A_ROW = 4

# What a ranking match writes on a request (match_kv_cache), kept for reuse.
_RANK_MATCH_FIELDS = (
    "prefix_len",
    "last_node",
    "last_host_node",
    "best_match_node",
    "host_hit_length",
    "mamba_host_hit_length",
    "matched_window_host_hit_lengths",
    "num_matched_prefix_tokens",
    "swa_branching_seqlen",
    "mamba_branching_seqlen",
)
_BEST_MATCH_NODE = _RANK_MATCH_FIELDS.index("best_match_node")


class _RankStamp(NamedTuple):
    """A waiting request's last ranking match, reused while it holds."""

    prompt: Any  # the origin_input_ids object that was matched
    prompt_len: int
    output: Any
    cache_salt: Any
    offset: int  # staggers the periodic re-match across requests
    fields: tuple  # _RANK_MATCH_FIELDS right after the match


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
                return RandomRanker(priority_sign)
            elif p == SchedulePolicy.ROUTING_KEY:
                return RoutingKeyRanker(priority_sign)
            elif p == SchedulePolicy.LPM:
                return LpmRanker(priority_sign)
            elif p == SchedulePolicy.DFS_WEIGHT:
                return DfsWeightRanker(tree_cache, priority_sign)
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

        validate_chunk_share_and_tiers(
            policy=policy_enum.value,
            share_min_tokens=prefill_chunk_share_min_tokens,
            has_tiers=shortest_prefill_tiers is not None,
            aging_factor=shortest_prefill_aging_factor,
        )
        self.ranker = make_ranker(policy_enum)
        # A ranker that matches every waiting request falls back to FCFS without
        # a prefix cache. UniBoost matches only a head window and still works
        # without one: every prompt token counts as uncached work.
        if isinstance(self.ranker.match_plan, QueueMatch) and tree_cache.disable:
            policy_enum = SchedulePolicy.FCFS
            self.ranker = make_ranker(policy_enum)
        self._chunk_share_min_tokens = prefill_chunk_share_min_tokens
        self._is_lpm = policy_enum == SchedulePolicy.LPM
        self._lpm_with_priority = self._is_lpm and enable_priority_scheduling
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
            if self._is_lpm and bounded_lpm_enabled
            else None
        )
        self._fcfs_fallback = FcfsRanker()
        self._priority_fcfs = FcfsRanker(priority_sign)
        self._waiting_prefix_refresh_calls = 0
        # Passes each waiting request has spent in the unprioritized long-queue LPM head.
        self._long_lpm_head_passes: dict[int, int] = {}
        self._forced_skip = ForcedChunkSkip(
            envs.SGLANG_TEST_FORCE_SKIP_CHUNK_PROB.get()
        )
        # Opt-in: shortest-prefill-first reuses a waiting request's last ranking
        # match instead of walking the tree for every request on every pass.
        self._rank_reuse = envs.SGLANG_OPT_SPF_RANK_REUSE.get() and isinstance(
            self.ranker, ShortestPrefillFirstRanker
        )
        self._rank_reuse_window = max(0, envs.SGLANG_OPT_SPF_RANK_REUSE_W.get())
        self._rank_reuse_period = max(1, envs.SGLANG_OPT_SPF_RANK_REUSE_K.get())
        self._rank_pass = 0
        self._rank_head: Set[str] = set()
        self._rank_stamps: Dict[str, _RankStamp] = {}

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
        agreed monotonic clock (see `needs_consensus_clock`)."""
        waiting_queue = list(waiting)
        self.ranker.set_consensus_clock(consensus_now)
        if consensus_now is not None and self.needs_consensus_clock:
            for r in waiting_queue:
                if r.prefill_queue_clock is None:
                    r.prefill_queue_clock = consensus_now
        if (
            self._bounded is not None
            and self._bounded.refresh(waiting_queue)
            and self.on_bounded_lpm_state_change is not None
        ):
            self.on_bounded_lpm_state_change(self._bounded.active)

        if self.bounded_lpm_active:
            self._long_lpm_head_passes.clear()
            self._bounded.reset_skipped()
            # Non-members keep the FCFS refresh cadence and cap.
            tail = self._bounded.outside_members(waiting_queue)
            self._prepare_unranked_tail(tail, bootstrap_queue)
            return self._bounded.order(tail)

        if self._lpm_with_priority or (
            self._is_lpm and len(waiting_queue) > WAITING_QUEUE_PREFIX_MATCH_MAX
        ):
            return self._sort_lpm_with_priority(waiting_queue, bootstrap_queue)
        self._long_lpm_head_passes.clear()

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
                waiting_queue, plan.leader_key, allow_reuse=True
            )
            ranker.sort(
                waiting_queue,
                temporary_deprioritized,
                processed_tokens=processed_tokens,
                running_reqs=running_reqs,
            )
            if self._rank_reuse:
                # The likely admissions of the next pass are matched afresh.
                self._rank_head = {
                    r.rid for r in waiting_queue[: self._rank_reuse_window]
                }
        else:
            self._match_head_window(
                waiting_queue, ranker, processed_tokens, running_reqs
            )

        # A queue match already touched every request while matching.
        if not isinstance(plan, QueueMatch):
            self._touch_waiting_prefixes(waiting_queue, bootstrap_queue)
        return waiting_queue

    def _sort_lpm_with_priority(
        self, waiting_queue: list[Req], bootstrap_queue: Iterable[Req]
    ) -> list[Req]:
        """Longest cached prefix first, within a priority if priorities are on.

        Only the first WAITING_QUEUE_PREFIX_MATCH_MAX requests in (priority, arrival)
        order are prefix-matched; the tail keeps that order.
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
        head_order = {id(r): idx for idx, r in enumerate(head)}
        self.ranker.sort(head, temporary_deprioritized)
        if not self._lpm_with_priority and tail:
            # Cap how many passes a request in the head window can be passed over.
            next_passes = {
                id(r): self._long_lpm_head_passes.get(id(r), 0) + 1 for r in head
            }
            self._long_lpm_head_passes = next_passes
            starved = [
                r for r in head if next_passes[id(r)] > WAITING_QUEUE_PREFIX_MATCH_MAX
            ]
            if starved:
                starved.sort(key=lambda r: head_order[id(r)])
                starved_ids = {id(r) for r in starved}
                head = starved + [r for r in head if id(r) not in starved_ids]
        else:
            self._long_lpm_head_passes.clear()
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
                r.init_next_round_input(
                    self.tree_cache, match_mode=PrefixMatchMode.PROBE
                )
        self._touch_waiting_prefixes(tail, bootstrap_queue)

    @property
    def bounded_lpm_active(self) -> bool:
        """Whether admission is limited to bounded LPM's current batch."""
        return self._bounded is not None and self._bounded.active

    def retire_waiting_members(self, reqs: Iterable[Req]) -> None:
        if self._rank_reuse:
            for req in reqs:
                self._rank_stamps.pop(req.rid, None)
                self._rank_head.discard(req.rid)
            return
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
        *,
        allow_reuse: bool = False,
    ) -> Set[int]:
        temporary_deprioritized: Set[int] = set()
        reuse = (
            allow_reuse
            and self._rank_reuse
            and not self.tree_cache.probes_external_store()
            and not envs.SGLANG_RADIX_FORCE_MISS.get()
        )
        if reuse:
            self._rank_pass += 1
            live = {r.rid for r in waiting_queue}
            for rid in [rid for rid in self._rank_stamps if rid not in live]:
                del self._rank_stamps[rid]

        # In-batch prefix caching: of the requests with almost nothing cached that
        # share a prefix, only one runs, so the shared prefix is computed once.
        candidates = []
        for r in waiting_queue:
            if reuse and self._reuse_rank_match(r):
                prefix_ids = None
            else:
                prefix_ids = self._ranking_prefix_ids(r)
                result = self._match_for_ranking(r, prefix_ids)
                if reuse:
                    self._stamp_rank_match(r, result)
            if r.num_matched_prefix_tokens <= IN_BATCH_PREFIX_CACHING_CHECK_THRESHOLD:
                threshold = IN_BATCH_PREFIX_CACHING_DEPRIORITIZE_THRESHOLD
                if is_mm_page_proof_namespace(r.cache_salt):
                    # Require an entire cache page before counting a media match.
                    threshold = ceil_align(threshold, self.tree_cache.page_size)
                if prefix_ids is None:
                    prefix_ids = self._ranking_prefix_ids(r)
                candidates.append((r, prefix_ids[:threshold], threshold))

        if leader_key is not None:
            # The first of a shared-prefix group runs.
            candidates.sort(key=lambda c: leader_key(c[0]))

        force_miss = envs.SGLANG_RADIX_FORCE_MISS.get()
        seen_in_batch_prefixes: Set[tuple] = set()
        for r, key_ids, threshold in candidates:
            if threshold <= 0:
                temporary_deprioritized.add(r.rid)
            elif not force_miss and len(key_ids) >= threshold:
                in_batch_key = RadixKey.prefix_hash_key_from_req(r, key_ids)
                if in_batch_key in seen_in_batch_prefixes:
                    temporary_deprioritized.add(r.rid)
                else:
                    seen_in_batch_prefixes.add(in_batch_key)
        return temporary_deprioritized

    @staticmethod
    def _ranking_prefix_ids(r: Req):
        # A request that has not decoded matches on its prompt as is: adding the
        # empty output copied the whole prompt on every ranking pass.
        return r.origin_input_ids + r.output_ids if r.output_ids else r.origin_input_ids

    def _reuse_rank_match(self, r: Req) -> bool:
        """Keep r's last ranking match for this pass and replay its LRU refresh.

        A request is matched again when it has no stamp, its prompt or output
        changed, it was in the head of the last order, its periodic refresh is due,
        or its match node has left the tree. Admission matches afresh either way,
        so a kept match can only change the order.
        """
        stamp = self._rank_stamps.get(r.rid)
        if (
            stamp is None
            or stamp.prompt is not r.origin_input_ids
            or stamp.prompt_len != len(r.origin_input_ids)
            or stamp.output != r.output_ids
            or stamp.cache_salt != r.cache_salt
            or r.bidir_prefix_len >= 0
            or r.session_cut is not None
            or r.rid in self._rank_head
            or (self._rank_pass + stamp.offset) % self._rank_reuse_period == 0
            or not self.tree_cache.replay_rank_touch(stamp.fields[_BEST_MATCH_NODE])
        ):
            return False
        for name, value in zip(_RANK_MATCH_FIELDS, stamp.fields):
            setattr(r, name, dict(value) if isinstance(value, dict) else value)
        return True

    def _stamp_rank_match(self, r: Req, result) -> None:
        if (
            result is None
            or result.cache_protected_len is not None
            or r.bidir_prefix_len >= 0
        ):
            # A session's match protects KV; it is matched on every pass.
            self._rank_stamps.pop(r.rid, None)
            return
        fields = tuple(
            dict(v) if isinstance(v := getattr(r, name), dict) else v
            for name in _RANK_MATCH_FIELDS
        )
        self._rank_stamps[r.rid] = _RankStamp(
            r.origin_input_ids,
            len(r.origin_input_ids),
            r.output_ids[:],
            r.cache_salt,
            zlib.crc32(str(r.rid).encode()),
            fields,
        )

    def _match_for_ranking(self, r: Req, token_ids=None):
        # The external store lookup is a remote call plus a collective, so ranking
        # does it once per request and reuses the hit; admission looks up afresh.
        probe = r.external_hit_end is None
        result = match_kv_cache(r, self.tree_cache, token_ids, probe_external=probe)
        if not self.tree_cache.probes_external_store():
            return result
        if probe:
            r.external_hit_end = r.num_matched_prefix_tokens
        else:
            r.num_matched_prefix_tokens = max(
                r.num_matched_prefix_tokens, r.external_hit_end
            )
        return result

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

    def _priority_tier(self, req: Req) -> int:
        sign = self._priority_fcfs.priority_sign
        return req.priority * sign if sign is not None else 0

    @property
    def needs_consensus_clock(self) -> bool:
        return self.ranker.uses_consensus_clock

    def plan_chunked_req(
        self,
        chunked_req: Req,
        waiting_queue: Iterable[Req],
        budget: int,
        page_size: int,
        *,
        processed_tokens: int = 0,
        now: Optional[float] = None,
    ) -> tuple[int, Optional[Callable[[Req, int], bool]]]:
        """Return ``(tokens, share_allows)`` for the resumed chunked request:
        ``(0, None)`` skips it, ``(budget, None)`` runs it without sharing, and
        ``(floor, allows)`` holds ``floor`` tokens while waiters approved by
        ``allows(req, rem_chunk_tokens)`` join before expanding."""
        if self._forced_skip.skips():
            return 0, None
        if not self.ranker.ranks_by_prefill_work and not self._chunk_share_min_tokens:
            return budget, None
        candidates = list(waiting_queue)
        if not candidates:
            return budget, None
        remaining = len(chunked_req.full_untruncated_fill_ids) - chunked_req.prefix_len
        rule = self.ranker.chunk_share_rule(
            self.tree_cache,
            chunked_req,
            remaining,
            budget,
            self._chunk_share_min_tokens,
            page_size,
            processed_tokens=processed_tokens,
            now=now,
        )
        if rule is not None:
            keep, eligible = rule
        elif self._chunk_share_min_tokens:
            keep = ceil_div(self._chunk_share_min_tokens, page_size) * page_size
            eligible = None
        else:
            return budget, None
        if budget - keep < page_size:
            return budget, None
        if eligible is None:
            if (
                not self.tree_cache.disable
                and not self.waiting_queue_prefix_matched(candidates)
                and not (
                    self._is_lpm
                    and not self._lpm_with_priority
                    and not self.bounded_lpm_active
                    and len(candidates) > WAITING_QUEUE_PREFIX_MATCH_MAX
                    and self._long_lpm_head_passes
                )
                and get_disagg().disaggregation_mode != "decode"
            ):
                # Fit is judged by uncached length. Head last, as in
                # _touch_waiting_prefixes, so LRU evicts in reverse queue order.
                for r in reversed(candidates[:WAITING_QUEUE_PREFIX_MATCH_MAX]):
                    self._match_for_ranking(r)
            chunked_tier = self._priority_tier(chunked_req)

            def eligible(req: Req) -> bool:
                return (
                    self._priority_tier(req) <= chunked_tier
                    and prefill_work(self.tree_cache, req) < remaining
                )

        def allows(req: Req, rem_chunk_tokens: int) -> bool:
            if not eligible(req):
                return False
            work = prefill_work(self.tree_cache, req)
            # Admission also charges the chunk a hit's encoder replay rows. It
            # re-matches the prefix, but a longer page-aligned match adds at most
            # as many replay rows as it drops extend tokens, so this still fits.
            cached = len(req.origin_input_ids) + len(req.output_ids) - work
            charge = ceil_div(work, page_size) * page_size + prefill_replay_len(
                req, cached
            )
            return charge <= rem_chunk_tokens

        return keep, allows
