from __future__ import annotations

import logging
import math

from sglang.srt.environ import envs
from sglang.srt.layers.cp.base import get_cp_strategy, is_cp_sharded_padded
from sglang.srt.layers.cp.utils import (
    get_cp_sharded_padded_allocation_tokens,
)
from sglang.srt.layers.dsv41_sm90 import dsv41_sm90_on, dsv41_sm90_role
from sglang.srt.managers.prefill_delayer import PrefillDelayerSinglePassExecutor
from sglang.srt.runtime_context import (
    get_context,
    get_disagg,
    get_exec,
    get_memory,
    get_parallel,
    get_schedule,
    mamba_cache_chunk_size,
    mamba_checkpoint_grid,
)
from sglang.srt.utils import get_bool_env_var, is_gfx95_supported, is_hip

_ROUTING_KEY_POLICY_DEBUG_LOG = get_bool_env_var("SGLANG_ROUTING_KEY_POLICY_DEBUG_LOG")
logger = logging.getLogger(__name__)

# Copyright 2023-2024 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Request scheduler policy"""

import os
import random
from collections import Counter
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from enum import Enum, auto
from functools import lru_cache
from typing import (
    TYPE_CHECKING,
    Callable,
    Dict,
    Iterable,
    List,
    Mapping,
    Optional,
    Set,
    Union,
)


from sglang.srt.beam_search.batch_tail import beam_decode_budget
from sglang.srt.dllm.config import DllmConfig
from sglang.srt.managers.mm_cache_proof import is_mm_page_proof_namespace
from sglang.srt.managers.req import Req
from sglang.srt.managers.schedule_batch import (
    ScheduleBatch,
    split_cached_prefix_by_tier,
)
from sglang.srt.managers.uniboost_gamma_ada import GammaAdaController
from sglang.srt.mem_cache.allocation import retire_window
from sglang.srt.mem_cache.allocator.page_interleave import page_interleave_shard_size
from sglang.srt.mem_cache.base_prefix_cache import (
    BasePrefixCache,
    InitLoadBackParams,
)
from sglang.srt.mem_cache.capacity import capacity_decision, create_prefill_budget
from sglang.srt.mem_cache.common import (
    match_kv_cache,
    touch_waiting_prefix,
)
from sglang.srt.mem_cache.kv.alloc.demand import chunk_granule, largest_fitting_chunk
from sglang.srt.mem_cache.radix_cache import RadixKey, TreeNode
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.model_executor import encoder_swa_replay
from sglang.srt.utils.common import ceil_align

if TYPE_CHECKING:
    from sglang.srt.managers.scheduler_components.request_retirer import (
        RequestRetirer,
    )
    from sglang.srt.mem_cache.allocator import BaseTokenToKVPoolAllocator

# Clip the estimation of max_new_tokens for the request whose max_new_tokens is very large.
# This can prevent the server from being too conservative.
# Note that this only clips the estimation in the scheduler but does not change the stop
# condition. The request can still generate tokens until it hits the unclipped max_new_tokens.
CLIP_MAX_NEW_TOKENS = envs.SGLANG_CLIP_MAX_NEW_TOKENS_ESTIMATION.get()


@lru_cache(maxsize=1)
def _use_exact_chunk_fill() -> bool:
    """Whether to charge the chunked-prefill compute budget in tokens.

    On gfx95 the aiter absorb bmm picks its EVEN_MN specialization from
    M % BLOCK_SIZE_M, so a short batch costs 2x on that kernel, against 1% for the
    hipBLASLt GEMMs that just run one extra partial tile.

    On a DeepSeek-V4.1 SM90 prefill server page-ceiled billing leaves a batch of
    several requests up to a page per request short of a full chunk, and only a
    full chunk reaches the symmetric-memory CP MoE: on 8x H20 a 16320-token forward
    took 239 ms, a 16384-token one 213 ms.
    """
    return is_gfx95_supported() or (
        dsv41_sm90_on("runtime") and dsv41_sm90_role() in ("prefill", "mix")
    )


# Threshold for in-batch prefix cache.
# If a request has a matched prefix length (against existing cache) less than this value,
# the scheduler runs the in-batch prefix caching check for this request.
# If we set it to -1, it means we disable in-batch prefix caching.
IN_BATCH_PREFIX_CACHING_CHECK_THRESHOLD = int(
    os.environ.get("IN_BATCH_PREFIX_CACHING_CHECK_THRESHOLD", "32")
)

# Threshold for in-batch prefix cache.
# If a request has a matched prefix length (within the waiting queue) larger than this value,
# the scheduler deprioritizes this request
IN_BATCH_PREFIX_CACHING_DEPRIORITIZE_THRESHOLD = int(
    os.environ.get("IN_BATCH_PREFIX_CACHING_DEPRIORITIZE_THRESHOLD", "32")
)


IGNORE_EOS_RESERVE_TOKENS = 1
# AMD/HIP-only: the prefill tile-budget admission control is part of the AMD
# compact extend-attention work and is gated on HIP (see _check_prefill_tile_budget),
# so non-AMD vendors keep the exact legacy scheduler behavior.
_IS_HIP = is_hip()
PREFILL_TILE_BUDGET = envs.SGLANG_PREFILL_TILE_BUDGET.get()
PREFILL_TILE_BUDGET_MODE = envs.SGLANG_PREFILL_TILE_BUDGET_MODE.get().strip().lower()
if PREFILL_TILE_BUDGET_MODE not in {"legacy", "compact"}:
    logger.warning(
        "Unsupported SGLANG_PREFILL_TILE_BUDGET_MODE=%s. Falling back to compact.",
        PREFILL_TILE_BUDGET_MODE,
    )
    PREFILL_TILE_BUDGET_MODE = "compact"

# Arbitrary; bounds per-round prefix work on the waiting queue.
WAITING_QUEUE_PREFIX_MATCH_MAX = 128
# Bound the walk cost using scheduling passes, which agree across TP ranks.
WAITING_PREFIX_REFRESH_INTERVAL = 32

# Default bounded re-match window for shortest-prefill-first under DSV4.1 SM90.
SPF_DEFAULT_MATCH_WINDOW_SIZE = 64


def _spf_match_window_size() -> int:
    raw = os.environ.get("SGLANG_OPT_DSV41_SPF_MATCH_WINDOW")
    if raw is not None and raw.strip() != "":
        return max(0, int(raw))
    return SPF_DEFAULT_MATCH_WINDOW_SIZE if dsv41_sm90_on("runtime") else 0


def _spf_raw_reserve_enabled() -> bool:
    raw = os.environ.get("SGLANG_OPT_DSV41_SPF_RAW_RESERVE")
    if raw is not None and raw.strip() != "":
        return raw.strip().lower() not in ("0", "false", "no", "off")
    return dsv41_sm90_on("runtime")


def _ceil_div(value: int, divisor: int) -> int:
    return -(-value // divisor)


def late_tail_safe_chunk_len(*, remaining: int, budget: int, window: int) -> int:
    """Largest continuation chunk, up to budget, that keeps a decoder SWA bounded
    replay prefill readable when CP prefill chunks leaving at least a window of
    the request's `remaining` fill tokens skip their late layers
    (DeepseekV4AttnBackend._late_layer_tail_unread). The first chunk leaving less
    must hold a whole window, so its late layers read nothing written before it.
    0 means wait for more budget."""
    if remaining < window or budget >= window or remaining - budget >= window:
        return budget
    return remaining - window


def estimate_prefill_extend_tile_metrics(
    extend_lens: List[int], block_m: int
) -> Dict[str, Union[int, float, List[int], None]]:
    """Estimate extend-attention query tiles per head for a prefill batch."""
    normalized_lens = [max(0, int(length)) for length in extend_lens]
    q_tiles = [
        _ceil_div(length, block_m) if length > 0 else 0 for length in normalized_lens
    ]
    legacy_tiles = len(q_tiles) * max(q_tiles) if q_tiles else 0
    compact_tiles = sum(q_tiles)
    saved_tiles = legacy_tiles - compact_tiles
    saved_ratio = saved_tiles / legacy_tiles if legacy_tiles else None
    return {
        "block_m": int(block_m),
        "request_count": len(normalized_lens),
        "extend_lens": normalized_lens,
        "q_tiles_per_request": q_tiles,
        "max_extend_len": max(normalized_lens) if normalized_lens else 0,
        "sum_extend_len": sum(normalized_lens),
        "legacy_q_tiles_per_head": legacy_tiles,
        "compact_q_tiles_per_head": compact_tiles,
        "saved_q_tiles_per_head": saved_tiles,
        "saved_q_tile_ratio": saved_ratio,
    }


# Bound matching work and cross-batch overtaking without a new server argument.
BOUNDED_LPM_WINDOW_SIZE = 64


# UniBoost re-matches this many requests at the head of the sorted queue each pass.
UNIBOOST_MATCH_WINDOW_SIZE = 64


class CacheAwarePolicy(Enum):
    """Scheduling policies that are aware of the tree cache."""

    LPM = "lpm"  # longest prefix match
    DFS_WEIGHT = "dfs-weight"  # depth-first search weighting
    HRRN = "hrrn"  # highest response ratio next, token-based aging
    SHORTEST_PREFILL_FIRST = "shortest-prefill-first"
    UNIBOOST = "uniboost"  # tail-aware admission boosting (UniBoost)


class CacheAgnosticPolicy(Enum):
    """Scheduling policies that are not aware of the tree cache."""

    FCFS = "fcfs"  # first come first serve
    LOF = "lof"  # longest output first
    RANDOM = "random"
    ROUTING_KEY = "routing-key"  # prioritize by routing key frequency in running batch


class SchedulePolicy:
    Policy = Union[CacheAwarePolicy, CacheAgnosticPolicy]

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
    ):
        self._lpm_gate_calls = 0
        self._on_bounded_state_change = None
        self._bounded_lpm_enabled = bounded_lpm_enabled
        self._bounded_active = False
        self._bounded_members: List[Req] = []
        self._bounded_next_members: List[Req] = []
        self._bounded_next_selected = False
        self._bounded_skipped: set[int] = set()
        self.policy = self._validate_and_adjust_policy(policy, tree_cache)
        self._lpm_with_priority = (
            self.policy == CacheAwarePolicy.LPM and enable_priority_scheduling
        )
        # A fixed bounded batch could hold a new higher-priority request behind
        # committed lower-priority members, so lpm with priority sorts per pass instead.
        if self._lpm_with_priority and bounded_lpm_enabled:
            logger.warning(
                "Disabling bounded LPM because --schedule-policy lpm is combined "
                "with --enable-priority-scheduling."
            )
            self._bounded_lpm_enabled = False
        if not math.isfinite(shortest_prefill_aging_factor) or (
            shortest_prefill_aging_factor < 0
        ):
            raise ValueError(
                f"shortest_prefill_aging_factor must be finite and >= 0, got {shortest_prefill_aging_factor}"
            )
        if (
            shortest_prefill_aging_factor
            and self.policy != CacheAwarePolicy.SHORTEST_PREFILL_FIRST
        ):
            raise ValueError(
                "shortest_prefill_aging_factor requires schedule_policy=shortest-prefill-first"
            )
        self.tree_cache = tree_cache
        self.enable_hierarchical_cache = enable_hierarchical_cache
        self.enable_priority_scheduling = enable_priority_scheduling
        self.schedule_low_priority_values_first = schedule_low_priority_values_first
        self.priority_sign = 1 if schedule_low_priority_values_first else -1
        self.shortest_prefill_aging_factor = shortest_prefill_aging_factor
        self._shortest_prefill_calls = 0
        self._waiting_prefix_refresh_calls = 0
        self._spf_rr_offset = 0

        # UniBoost state; inert unless the schedule policy is "uniboost".
        self.uniboost_gamma = uniboost_gamma
        self.uniboost_alpha_s_per_token = (
            envs.SGLANG_UNIBOOST_ALPHA_US_PER_TOKEN.get() / 1e6
        )
        self.uniboost_rank_invariant = uniboost_rank_invariant
        self.uniboost_gamma_ada: Optional[GammaAdaController] = None
        if self.policy == CacheAwarePolicy.UNIBOOST:
            self._init_uniboost(enable_uniboost_gamma_ada, uniboost_step_clock)
        elif enable_uniboost_gamma_ada:
            raise ValueError(
                "enable_uniboost_gamma_ada requires schedule_policy=uniboost"
            )

    def calc_priority(
        self,
        waiting: Iterable[Req],
        running_batch: Optional[ScheduleBatch] = None,
        processed_tokens: int = 0,
        bootstrap_queue: Iterable[Req] = (),
    ) -> List[Req]:
        """The waiting requests in the order the policy admits them."""
        waiting_queue = list(waiting)
        if self._bounded_active or (
            len(waiting_queue) > WAITING_QUEUE_PREFIX_MATCH_MAX
            and self._bounded_lpm_enabled
            and self.policy == CacheAwarePolicy.LPM
        ):
            was_active = self._bounded_active
            if was_active:
                live = {id(req) for req in waiting_queue}
                self._bounded_members = [
                    r for r in self._bounded_members if id(r) in live
                ]
                self._bounded_next_members = [
                    r for r in self._bounded_next_members if id(r) in live
                ]
            if not self._bounded_members:
                self._bounded_members = self._bounded_next_members
                self._bounded_next_members = []
                self._bounded_next_selected = False
                if not self._bounded_members:
                    self._bounded_members = (
                        waiting_queue[:BOUNDED_LPM_WINDOW_SIZE]
                        if len(waiting_queue) > WAITING_QUEUE_PREFIX_MATCH_MAX
                        and self._should_start_bounded_batch(waiting_queue)
                        else []
                    )
            # Finish committed batches even after the queue drops below 128.
            self._bounded_active = bool(self._bounded_members)
            if (
                self._bounded_active != was_active
                and self._on_bounded_state_change is not None
            ):
                self._on_bounded_state_change(self._bounded_active)

        if self._bounded_active:
            self._bounded_skipped.clear()
            members = {id(req) for req in self._bounded_members}
            tail = [r for r in waiting_queue if id(r) not in members]
            # Keep the existing FCFS refresh cadence/cap for non-members.
            # Touch them first so matching the current batch makes its prefixes
            # more recent. Fast-match caches retain the existing match-anyway path.
            if (
                self.tree_cache.supports_fast_match_prefix()
                and get_disagg().disaggregation_mode != "decode"
            ):
                for r in tail:
                    r.init_next_round_input(self.tree_cache)
            self._touch_waiting_prefixes(
                CacheAgnosticPolicy.FCFS, tail, bootstrap_queue
            )
            if not self._bounded_members:
                return waiting_queue
            deprioritized = self._compute_prefix_matches(
                self._bounded_members, CacheAwarePolicy.LPM
            )
            self._sort_by_longest_prefix(self._bounded_members, deprioritized)
            next_ids = {id(r) for r in self._bounded_next_members}
            return (
                self._bounded_members
                + self._bounded_next_members
                + [r for r in tail if id(r) not in next_ids]
            )

        if self._lpm_with_priority:
            return self._sort_lpm_with_priority(waiting_queue, bootstrap_queue)

        policy = self._determine_active_policy(waiting_queue)

        # Cache-agnostic policies sort without matching; match anyway so the load
        # snapshot sees num_matched_prefix_tokens. Decode never prefills.
        if (
            not isinstance(policy, CacheAwarePolicy)
            and self.tree_cache.supports_fast_match_prefix()
            and get_disagg().disaggregation_mode != "decode"
        ):
            for r in waiting_queue:
                match_kv_cache(r, self.tree_cache)

        if self.policy == CacheAgnosticPolicy.FCFS:
            if self.enable_priority_scheduling:
                SchedulePolicy._sort_by_priority_and_fcfs(
                    waiting_queue, self.priority_sign
                )
        elif policy == CacheAwarePolicy.UNIBOOST:
            self._sort_by_uniboost(waiting_queue)
        elif isinstance(policy, CacheAwarePolicy):
            temporary_deprioritized = self._compute_prefix_matches(
                waiting_queue, policy
            )
            if policy == CacheAwarePolicy.LPM:
                SchedulePolicy._sort_by_longest_prefix(
                    waiting_queue, temporary_deprioritized
                )
            elif policy == CacheAwarePolicy.DFS_WEIGHT:
                SchedulePolicy._sort_by_dfs_weight(waiting_queue, self.tree_cache)
            elif policy == CacheAwarePolicy.HRRN:
                SchedulePolicy._sort_by_hrrn(
                    waiting_queue, temporary_deprioritized, processed_tokens
                )
            elif policy == CacheAwarePolicy.SHORTEST_PREFILL_FIRST:
                self._sort_by_shortest_prefill(
                    waiting_queue,
                    temporary_deprioritized,
                    processed_tokens=processed_tokens,
                )
                self._shortest_prefill_calls += 1
                if waiting_queue and self._shortest_prefill_calls % 128 == 1:
                    logger.info(
                        "Experimental shortest-prefill-first: queue=%d shortest_uncached=%d",
                        len(waiting_queue),
                        self._shortest_prefill_work(waiting_queue[0]),
                    )
            else:
                raise ValueError(f"Unknown CacheAware Policy: {policy=}")
        else:
            if policy == CacheAgnosticPolicy.FCFS:
                pass
            elif policy == CacheAgnosticPolicy.LOF:
                SchedulePolicy._sort_by_longest_output(
                    waiting_queue,
                    self.enable_priority_scheduling,
                    self.priority_sign,
                )
            elif policy == CacheAgnosticPolicy.RANDOM:
                SchedulePolicy._sort_randomly(waiting_queue)
            elif policy == CacheAgnosticPolicy.ROUTING_KEY:
                if running_batch is not None:
                    SchedulePolicy._sort_by_routing_key(waiting_queue, running_batch)
            else:
                raise ValueError(f"Unknown CacheAgnostic Policy: {policy=}")

        self._touch_waiting_prefixes(policy, waiting_queue, bootstrap_queue)
        return waiting_queue

    def _sort_lpm_with_priority(
        self, waiting_queue: List[Req], bootstrap_queue: Iterable[Req]
    ) -> List[Req]:
        """Priority first, then longest cached prefix within a priority.

        Only the first WAITING_QUEUE_PREFIX_MATCH_MAX requests in (priority, arrival)
        order are prefix-matched; the tail keeps that order, so priority still holds
        where plain lpm falls back to unsorted FCFS.
        """
        SchedulePolicy._sort_by_priority_and_fcfs(waiting_queue, self.priority_sign)
        # NOTE: a decode server's prefix_len and last_node come from prealloc or
        # retraction; matching here would overwrite them.
        if get_disagg().disaggregation_mode == "decode":
            return waiting_queue
        head = waiting_queue[:WAITING_QUEUE_PREFIX_MATCH_MAX]
        tail = waiting_queue[WAITING_QUEUE_PREFIX_MATCH_MAX:]
        if tail:
            # As for the bounded batch: touch the tail before matching the head, so
            # the head's prefixes are the most recent; fast-match caches still see
            # a prefix length for the tail.
            if self.tree_cache.supports_fast_match_prefix():
                for r in tail:
                    r.init_next_round_input(self.tree_cache)
            self._touch_waiting_prefixes(
                CacheAgnosticPolicy.FCFS, tail, bootstrap_queue
            )
        deprioritized = self._compute_prefix_matches(head, CacheAwarePolicy.LPM)
        head.sort(
            key=lambda r: (
                r.priority * self.priority_sign,
                r.rid in deprioritized,
                -r.num_matched_prefix_tokens,
            )
        )
        return head + tail

    def _should_start_bounded_batch(self, waiting_queue: List[Req]) -> bool:
        from sglang.srt.managers.lpm_opportunity import (
            RECHECK_PASSES,
            competition_opportunity,
        )
        from sglang.srt.mem_cache.radix_cache import RadixCache
        from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

        # Ranks sharing a queue execute the same eligible scheduling passes.
        # Wall-clock deadlines can disagree across TP ranks and split admission.
        self._lpm_gate_calls += 1
        if (self._lpm_gate_calls - 1) % RECHECK_PASSES:
            return False
        self._lpm_gate_competition = None
        cache = self.tree_cache
        # Fail closed for cache modes not represented in the observation study.
        if type(cache) not in (RadixCache, UnifiedRadixCache):
            return False
        if (
            cache.disable
            or self.enable_hierarchical_cache
            or cache.cache_controller is not None
            or getattr(cache, "is_swa_enabled", False)
            or getattr(cache, "is_mamba_enabled", False)
            or getattr(cache, "enable_session_radix_cache", False)
        ):
            return False
        allocator = cache.token_to_kv_pool_allocator
        capacity = getattr(allocator, "size", 0)
        if not isinstance(capacity, int) or capacity <= 0:
            return False
        candidates = waiting_queue[:BOUNDED_LPM_WINDOW_SIZE]
        self._lpm_gate_competition = competition_opportunity(
            candidates, capacity, include_pairs=False
        )
        return self._lpm_gate_competition["allowed"]

    def retire_waiting_members(self, reqs: Iterable[Req]) -> None:
        """Retire on departure; never refill the next batch within an epoch."""
        if self._bounded_members or self._bounded_next_members:
            leaving = {id(req) for req in reqs}
            self._bounded_members = [
                req for req in self._bounded_members if id(req) not in leaving
            ]
            self._bounded_next_members = [
                req for req in self._bounded_next_members if id(req) not in leaving
            ]
            self._bounded_skipped.difference_update(leaving)

    def mark_admission_skipped(self, req: Req) -> None:
        """Record only a current member skipped for a temporary prerequisite."""
        if self._bounded_active and any(
            req is member for member in self._bounded_members
        ):
            self._bounded_skipped.add(id(req))

    def admission_candidates(self, waiting: Iterable[Req]) -> Iterable[Req]:
        """Yield current members first, then at most one fixed fallback batch.

        The caller reports temporary skips. A resource/budget break closes this
        generator before it can expose next-batch candidates. Matching the next
        batch is lazy, so the normal path still sorts at most 64 requests.
        """
        if not self._bounded_active:
            yield from waiting
            return
        self._bounded_skipped.clear()
        yield from self._bounded_members
        if not self._bounded_skipped:
            return
        if not self._bounded_next_selected:
            members = {id(r) for r in self._bounded_members}
            self._bounded_next_members = [r for r in waiting if id(r) not in members][
                :BOUNDED_LPM_WINDOW_SIZE
            ]
            self._bounded_next_selected = True
        if self._bounded_next_members:
            deprioritized = self._compute_prefix_matches(
                self._bounded_next_members, CacheAwarePolicy.LPM
            )
            self._sort_by_longest_prefix(self._bounded_next_members, deprioritized)
            yield from self._bounded_next_members

    def allows_admission(self, req: Req) -> bool:
        if not self._bounded_active:
            return True
        return any(req is member for member in self._bounded_members) or (
            bool(self._bounded_skipped)
            and any(req is member for member in self._bounded_next_members)
        )

    def _touch_waiting_prefixes(
        self,
        policy: Policy,
        waiting_queue: List[Req],
        bootstrap_queue: Iterable[Req] = (),
    ) -> None:
        # Head last, so LRU evicts in reverse admission order; cache-aware policies
        # already touch while matching (UniBoost only its head window), and other
        # eviction strategies ignore recency.
        bootstrap_max = envs.SGLANG_WAITING_PREFIX_REFRESH_BOOTSTRAP_MAX.get()
        spf_window = (
            _spf_match_window_size()
            if policy == CacheAwarePolicy.SHORTEST_PREFILL_FIRST
            else 0
        )
        spf_windowed = spf_window > 0 and len(waiting_queue) > spf_window
        if (
            (
                isinstance(policy, CacheAwarePolicy)
                and policy != CacheAwarePolicy.UNIBOOST
                and not spf_windowed
            )
            or not (waiting_queue or (bootstrap_queue and bootstrap_max > 0))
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

    def _determine_active_policy(self, waiting_queue: List[Req]) -> Policy:
        if (
            self.policy
            in (
                CacheAwarePolicy.LPM,
                CacheAwarePolicy.HRRN,
            )
            and len(waiting_queue) > WAITING_QUEUE_PREFIX_MATCH_MAX
        ):
            # Turn off the expensive prefix matching and sorting when the #queue is large.
            return CacheAgnosticPolicy.FCFS
        return self.policy

    def waiting_queue_prefix_matched(self, waiting_queue: List[Req]) -> bool:
        if self._bounded_active:
            return False
        policy = self._determine_active_policy(waiting_queue)
        return (
            isinstance(policy, CacheAwarePolicy)
            or self.tree_cache.supports_fast_match_prefix()
        )

    def _validate_and_adjust_policy(
        self, policy: str, tree_cache: BasePrefixCache
    ) -> Policy:
        """
        Validates the policy and adjusts it if necessary based on tree cache settings.
        """
        try:
            policy_enum = CacheAwarePolicy(policy)
            if tree_cache.disable:
                if policy_enum == CacheAwarePolicy.UNIBOOST:
                    # UniBoost still works without a prefix cache: every
                    # prompt token counts as uncached work.
                    return policy_enum
                if policy_enum == CacheAwarePolicy.SHORTEST_PREFILL_FIRST:
                    raise ValueError(
                        "Experimental shortest-prefill-first requires prefix caching"
                    )
                # If tree_cache is disabled, using CacheAgnosticPolicy policy
                return CacheAgnosticPolicy.FCFS
            return policy_enum
        except ValueError:
            try:
                return CacheAgnosticPolicy(policy)
            except ValueError:
                raise ValueError(f"Unknown schedule_policy: {policy=}")

    def _select_spf_rematch_indices(
        self, waiting_queue: List[Req], window: int
    ) -> Optional[Set[int]]:
        """Select a deterministic, rank-identical subset of waiting_queue indices
        to re-match under shortest-prefill-first when ``len(waiting_queue) > window``.

        Requests never matched in their current retraction epoch always match;
        already-matched requests re-match the top ``window // 2`` shortest-work
        entries (tie-broken by queue position) plus a contiguous round-robin slice
        of ``window - window // 2`` entries driven solely by queue-length arithmetic.
        """
        if window <= 0 or len(waiting_queue) <= window:
            return None
        rematch: Set[int] = set()
        matched_indices: List[int] = []
        for idx, r in enumerate(waiting_queue):
            retraction_ct = getattr(r, "retraction_count", 0)
            if (
                not getattr(r, "_spf_matched_once", False)
                or getattr(r, "_spf_matched_retraction_count", -1) != retraction_ct
            ):
                rematch.add(idx)
            else:
                matched_indices.append(idx)
        if len(matched_indices) <= window:
            rematch.update(matched_indices)
            return rematch
        head_quota = window // 2
        rr_quota = window - head_quota
        ranked = sorted(
            matched_indices,
            key=lambda idx: (self._shortest_prefill_work(waiting_queue[idx]), idx),
        )
        head_set = set(ranked[:head_quota])
        rematch.update(head_set)
        if rr_quota > 0:
            rest = [idx for idx in matched_indices if idx not in head_set]
            if rest:
                n_rest = len(rest)
                start = self._spf_rr_offset % n_rest
                for k in range(min(rr_quota, n_rest)):
                    rematch.add(rest[(start + k) % n_rest])
                self._spf_rr_offset = (start + rr_quota) % n_rest
        return rematch

    def _compute_prefix_matches(
        self, waiting_queue: List[Req], policy: CacheAwarePolicy
    ) -> Set[int]:
        spf_policy = policy == CacheAwarePolicy.SHORTEST_PREFILL_FIRST
        spf_window = _spf_match_window_size() if spf_policy else 0
        rematch_indices = (
            self._select_spf_rematch_indices(waiting_queue, spf_window)
            if spf_window > 0
            else None
        )

        # In-batch prefix caching: of the requests with almost nothing cached that
        # share a prefix, only one runs, so the shared prefix is computed once.
        candidates = []
        for idx, r in enumerate(waiting_queue):
            prefix_ids = (
                r.origin_input_ids
                if not r.output_ids
                else (r.origin_input_ids + r.output_ids)
            )
            if rematch_indices is None or idx in rematch_indices:
                match_result = self._match_for_ranking(r, prefix_ids)
                tree_version = getattr(self.tree_cache, "tree_version", None)
                if tree_version is not None:
                    r._spf_matched_tree_version = tree_version
                    r._spf_matched_prefix_len = r.prefix_len
                    r._spf_matched_token_len = len(prefix_ids)
                    r._spf_matched_cache_protected_len = (
                        match_result.cache_protected_len
                    )
                if spf_policy:
                    r._spf_matched_once = True
                    r._spf_matched_retraction_count = getattr(
                        r, "retraction_count", 0
                    )
            if r.prefix_len <= IN_BATCH_PREFIX_CACHING_CHECK_THRESHOLD:
                threshold = IN_BATCH_PREFIX_CACHING_DEPRIORITIZE_THRESHOLD
                if is_mm_page_proof_namespace(r.cache_salt):
                    # Require an entire cache page before counting a media match.
                    threshold = ceil_align(threshold, self.tree_cache.page_size)
                if len(prefix_ids) >= threshold:
                    candidates.append((r, prefix_ids[: max(0, threshold)], threshold))

        if envs.SGLANG_RADIX_FORCE_MISS.get():
            return {r.rid for r, _, threshold in candidates if threshold <= 0}

        if policy == CacheAwarePolicy.SHORTEST_PREFILL_FIRST:
            # The first of a shared-prefix group runs: make it the shortest, or a
            # short request waits behind a long one that SPF defers.
            candidates.sort(key=lambda c: self._shortest_prefill_work(c[0]))
        elif policy == CacheAwarePolicy.UNIBOOST:
            # Likewise, the group's leader is its highest-priority member.
            candidates.sort(
                key=lambda c: self._uniboost_phi(
                    c[0], self._shortest_prefill_work(c[0])
                )
            )

        # Only equality over the first threshold tokens matters. A shorter
        # partial match can never cause another request to be deferred.
        seen = set()
        temporary_deprioritized: Set[int] = set()
        for r, key_ids, threshold in candidates:
            if threshold <= 0:
                temporary_deprioritized.add(r.rid)
                continue
            rk = RadixKey.from_req(r, key_ids)
            media_bounds = (
                rk.media_identity.slice(0, len(rk)).boundaries
                if rk.media_identity.boundaries
                else ()
            )
            key = (
                threshold,
                rk.extra_key,
                rk.cache_salt or None,
                media_bounds,
                tuple(rk),
            )
            if key in seen:
                temporary_deprioritized.add(r.rid)
            else:
                seen.add(key)
        return temporary_deprioritized

    def _match_for_ranking(self, r: Req, token_ids=None):
        # The external store lookup is a remote call plus a collective, so ranking
        # does it once per request and reuses the hit; admission looks up afresh.
        probe = r.external_hit_end is None
        match_result = match_kv_cache(
            r, self.tree_cache, token_ids, probe_external=probe
        )
        if not self.tree_cache.probes_external_store():
            return match_result
        if probe:
            r.external_hit_end = r.num_matched_prefix_tokens
        else:
            r.num_matched_prefix_tokens = max(
                r.num_matched_prefix_tokens, r.external_hit_end
            )
        return match_result

    def poll_storage_prefetches(self, waiting_queue: Iterable[Req]) -> None:
        """Observe finished storage prefetches before ranking. Completion is
        otherwise observed only when admission reaches a request, which a
        request still ranked by its unloaded prefix may never do."""
        if (
            self.policy
            not in (CacheAwarePolicy.SHORTEST_PREFILL_FIRST, CacheAwarePolicy.UNIBOOST)
            or not self.tree_cache.can_poll_prefetch_progress()
        ):
            return
        self.tree_cache.poll_prefetch_progress(
            [req.cache_request_handle for req in waiting_queue]
        )

    def _shortest_prefill_work(self, r: Req) -> int:
        cached = max(
            r.num_matched_prefix_tokens,
            self.tree_cache.staged_storage_prefix_end(r.cache_request_handle),
        )
        return max(1, len(r.origin_input_ids) + len(r.output_ids) - cached)

    def _prefill_rank(self, r: Req, work: int, processed_tokens: int) -> float:
        """Admission rank under shortest-prefill-first or UniBoost; lower goes first."""
        if self.policy == CacheAwarePolicy.UNIBOOST:
            return self._uniboost_phi(r, work)
        # Aging lowers the rank by the prefill work done while the request
        # waited, bounding its wait to about work / factor processed tokens.
        waited_tokens = max(0, processed_tokens - r.arrival_processed_tokens)
        return work - self.shortest_prefill_aging_factor * waited_tokens

    def _sort_by_shortest_prefill(
        self,
        waiting_queue: List[Req],
        temporary_deprioritized: Set[int],
        *,
        processed_tokens: int,
    ) -> None:
        # Prioritize short uncached prefills while deferring duplicate prefixes.
        waiting_queue.sort(
            key=lambda r: (
                r.rid in temporary_deprioritized,
                self._prefill_rank(r, self._shortest_prefill_work(r), processed_tokens),
                r.time_stats.wait_queue_entry_time,
            )
        )

    def _uses_exact_chunk_fill(self) -> bool:
        server_args = getattr(get_context(), "server_args", None)
        return (
            _use_exact_chunk_fill()
            and getattr(server_args, "dllm_algorithm", None) is None
            and not (
                self.tree_cache.supports_mamba()
                and self.tree_cache.supports_prefix_sharing()
            )
            and not get_exec().deterministic.enable_deterministic_inference
        )

    def shortest_prefill_chunk_limit(
        self,
        chunked_req: Req,
        waiting_queue: List[Req],
        budget: int,
        page_size: int,
        *,
        processed_tokens: int,
        exact_chunk_fill: Optional[bool] = None,
    ) -> Optional[int]:
        """Cap the active prefill chunk to reserve tokens for waiting requests
        that rank ahead of it under shortest-prefill-first or UniBoost."""
        if (
            self.policy
            not in (CacheAwarePolicy.SHORTEST_PREFILL_FIRST, CacheAwarePolicy.UNIBOOST)
            or budget < 2 * page_size
        ):
            return None
        use_raw_reserve = _spf_raw_reserve_enabled() and (
            self._uses_exact_chunk_fill()
            if exact_chunk_fill is None
            else exact_chunk_fill
        )
        remaining = len(chunked_req.full_untruncated_fill_ids) - chunked_req.prefix_len
        chunked_rank = self._prefill_rank(chunked_req, remaining, processed_tokens)
        reserved = 0
        for req in waiting_queue:
            work = self._shortest_prefill_work(req)
            # Under exact_chunk_fill, PrefillAdder bills raw extend lengths to the
            # compute chunk budget while memory_budget still enforces page-ceiled KV
            # safety; reserving raw work avoids losing up to a page per joined short
            # request while keeping the continuation cut below page-aligned.
            charge = work if use_raw_reserve else _ceil_div(work, page_size) * page_size
            # Admission also charges the chunk a hit's encoder replay rows. It
            # re-matches the prefix, but a longer page-aligned match adds at most
            # as many replay rows as it drops extend tokens, so this still fits.
            cached = len(req.origin_input_ids) + len(req.output_ids) - work
            charge += PrefillAdder._replay_len(req, cached)
            if (
                self._prefill_rank(req, work, processed_tokens) >= chunked_rank
                or reserved + charge > budget - page_size
            ):
                break
            reserved += charge
        if not reserved:
            return None
        # Page alignment keeps continuation boundaries allocator-compatible.
        return (budget - reserved) // page_size * page_size

    @staticmethod
    def _sort_by_longest_prefix(
        waiting_queue: List[Req], temporary_deprioritized: Set[int]
    ) -> None:
        """Sorts the waiting queue based on the longest prefix match."""
        waiting_queue.sort(
            key=lambda r: (
                -r.num_matched_prefix_tokens
                if r.rid not in temporary_deprioritized
                else float("inf")
            )
        )

    @staticmethod
    def _uncached_len(r: Req) -> int:
        """Number of tokens that must actually be prefilled for this req
        (all cache levels — device + host via hicache — counted as cached)."""
        return max(0, len(r.origin_input_ids) - r.num_matched_prefix_tokens)

    @staticmethod
    def _sort_by_hrrn(
        waiting_queue: List[Req],
        temporary_deprioritized: Set[int],
        processed_tokens: int,
    ) -> None:
        """Highest Response Ratio Next, with token-based aging.

        Equivalence with classic HRRN when throughput is constant:
            ratio = 1 + wait_sec / est_prefill_time
                  = 1 + (processed_tokens - arrival_processed_tokens) / uncached

        Caller (Scheduler) contract:
          - Maintain a monotonically increasing counter of prefill tokens processed so far
            (accumulate batch.extend_num_tokens per forward). Pass it in as `processed_tokens`.
          - Snapshot `req.arrival_processed_tokens = counter` when the req enters waiting_queue
            (move_bootstrapped for disagg prefill, _add_request_to_queue for unified).

        Call sites that omit `processed_tokens` (dllm, disagg decode)
        degrade to rid-lexicographic order; those queues carry no prefill work.
        """

        def _key(r: Req):
            rid = r.rid
            if rid in temporary_deprioritized:
                return (float("inf"), rid)
            uncached = SchedulePolicy._uncached_len(r)
            if uncached <= 0:
                # No prefill work; drain immediately.
                return (-float("inf"), rid)
            waited_tokens = max(0, processed_tokens - r.arrival_processed_tokens)
            ratio_delta = waited_tokens / uncached
            return (-ratio_delta, rid)

        waiting_queue.sort(key=_key)

    @staticmethod
    def _sort_by_dfs_weight(
        waiting_queue: List[Req], tree_cache: BasePrefixCache
    ) -> None:
        """Sorts the waiting queue based on a depth-first search weighting."""
        order = tree_cache.dfs_weight_order([req.last_node for req in waiting_queue])
        waiting_queue[:] = [waiting_queue[index] for index in order]

    @staticmethod
    def _sort_by_longest_output(
        waiting_queue: List[Req],
        enable_priority_scheduling: bool,
        priority_sign: int,
    ) -> None:
        """Sorts the waiting queue based on the longest output (max_new_tokens). If using priority scheduling, sort by priority first."""
        if enable_priority_scheduling:
            waiting_queue.sort(
                key=lambda x: (
                    x.priority * priority_sign,
                    -x.sampling_params.max_new_tokens,
                )
            )
        else:
            waiting_queue.sort(key=lambda x: -x.sampling_params.max_new_tokens)

    @staticmethod
    def _sort_randomly(waiting_queue: List[Req]) -> None:
        """Shuffles the waiting queue randomly."""
        random.shuffle(waiting_queue)

    @staticmethod
    def _sort_by_priority_and_fcfs(
        waiting_queue: List[Req], priority_sign: int
    ) -> None:
        """Sorts the waiting queue based on the request priority then received titmestamp."""
        waiting_queue.sort(
            key=lambda x: (
                x.priority * priority_sign,
                x.time_stats.wait_queue_entry_time,
            )
        )

    def _init_uniboost(
        self, enable_gamma_ada: bool, step_clock: Optional[Callable[[], int]]
    ) -> None:
        """``step_clock`` is a step counter identical on every rank; gamma-Ada
        measures latency with it under rank invariance."""
        gamma, alpha = self.uniboost_gamma, self.uniboost_alpha_s_per_token
        if not (math.isfinite(gamma) and gamma > 0):
            raise ValueError(f"uniboost_gamma must be finite and > 0, got {gamma}")
        if not (math.isfinite(alpha) and alpha > 0):
            raise ValueError(
                "SGLANG_UNIBOOST_ALPHA_US_PER_TOKEN must be finite and > 0, got "
                f"{alpha * 1e6}"
            )
        # The largest boost, b(alpha) ~= -ln(gamma * alpha) / gamma, must be finite.
        if not (gamma * alpha > 0 and math.isfinite(math.log(gamma * alpha) / gamma)):
            raise ValueError(f"uniboost_gamma={gamma} is too small for alpha={alpha}")
        if enable_gamma_ada:
            self.uniboost_gamma_ada = GammaAdaController(
                gamma,
                step_clock=step_clock if self.uniboost_rank_invariant else None,
            )
        logger.info(
            "UniBoost enabled: gamma=%.4g /s, alpha=%.1f us/token, gamma-Ada=%s, "
            "arrival clock=%s",
            self._uniboost_current_gamma(),
            self.uniboost_alpha_s_per_token * 1e6,
            "on" if enable_gamma_ada else "off",
            "processed tokens" if self.uniboost_rank_invariant else "wall",
        )

    def _uniboost_phi(self, r: Req, work: int) -> float:
        """``Phi = arrival - b(alpha * work)`` in seconds; lower is admitted first.

        ``b(w) = ln(1 / (1 - e^(-gamma * w))) / gamma`` decays to 0 for long work,
        so a long request keeps its FCFS place and is never starved.
        """
        if self.uniboost_rank_invariant:
            # Processed prefill tokens advance identically on every rank.
            arrival = self.uniboost_alpha_s_per_token * r.arrival_processed_tokens
        else:
            arrival = r.time_stats.wait_queue_entry_time
        gamma = self._uniboost_current_gamma()
        # A resumed chunk may have no work left; b(0) is unbounded.
        gamma_w = gamma * self.uniboost_alpha_s_per_token * max(work, 1)
        return arrival + math.log(-math.expm1(-gamma_w)) / gamma

    def _uniboost_current_gamma(self) -> float:
        if self.uniboost_gamma_ada is not None:
            return self.uniboost_gamma_ada.gamma
        return self.uniboost_gamma

    def _sort_by_uniboost(self, waiting_queue: List[Req]) -> None:
        if self.uniboost_gamma_ada is not None:
            self.uniboost_gamma_ada.stamp_first_seen(waiting_queue)

        def phi(r: Req) -> float:
            return self._uniboost_phi(r, self._shortest_prefill_work(r))

        if self.tree_cache.disable:
            waiting_queue.sort(key=phi)
            return
        if len(waiting_queue) > UNIBOOST_MATCH_WINDOW_SIZE:
            # Past the head window, a request is matched only when first seen
            # (new or retracted: last_node is None); its count may go stale.
            for r in waiting_queue:
                if r.last_node is None:
                    self._match_for_ranking(r)
            waiting_queue.sort(key=phi)
        window = waiting_queue[:UNIBOOST_MATCH_WINDOW_SIZE]
        deprioritized = self._compute_prefix_matches(window, CacheAwarePolicy.UNIBOOST)
        window.sort(key=phi)
        # As in LPM and SPF, a request sharing a leader's uncached prefix waits
        # at the end of the queue until the leader has cached it.
        waiting_queue[:] = (
            [r for r in window if r.rid not in deprioritized]
            + waiting_queue[UNIBOOST_MATCH_WINDOW_SIZE:]
            + [r for r in window if r.rid in deprioritized]
        )

    @staticmethod
    def _sort_by_routing_key(
        waiting_queue: List[Req], running_batch: ScheduleBatch
    ) -> None:
        """Sorts waiting queue by routing key frequency in running batch."""
        routing_key_counts = Counter(
            r.routing_key for r in running_batch.reqs if r.routing_key
        )

        if _ROUTING_KEY_POLICY_DEBUG_LOG:
            waiting_keys_before = [r.routing_key for r in waiting_queue]
            logger.info(
                f"routing_key_counts={dict(routing_key_counts)}, "
                f"waiting_keys_before={waiting_keys_before}"
            )

        if not routing_key_counts:
            return

        def sort_key(req: Req):
            key = req.routing_key
            if key and key in routing_key_counts:
                count = routing_key_counts[key]
                return (0, -count, key)
            else:
                return (1, 0, key or "")

        waiting_queue.sort(key=sort_key)

        if _ROUTING_KEY_POLICY_DEBUG_LOG:
            waiting_keys_after = [r.routing_key for r in waiting_queue]
            logger.info(f"waiting_keys_after={waiting_keys_after}")


class AddReqResult(Enum):
    CONTINUE = auto()  # Continue to add requests
    NO_TOKEN = auto()  # No token left
    OTHER = auto()  # Other reasons to stop adding requests
    # No memory comes back for a request no chunk of which fits now
    # (`PrefillBudget.unschedulable`): it is aborted, not queued.
    UNSCHEDULABLE = auto()


@dataclass(frozen=True, slots=True)
class _PrefillAdmission:
    prefix_len: int
    extend_len: int
    max_new_tokens: int
    is_chunked: bool
    replay_len: int
    # The chunk limit the memory budget priced the request at: its shape
    # check, load-back and commitment price the same chunk.
    chunk_limit: Optional[int] = None


def mamba_prefill_chunk_grid(tree_cache: Optional[BasePrefixCache] = None) -> int:
    """Grid a truncated prefill cut must land on, or 1 to leave the cut alone.

    DCP donates a mamba checkpoint only when the cached prefix is a whole
    number of kernel chunks from the extend start and also on the radix page.
    A cut off that grid costs the request every later donation. Without DCP,
    #40907 donates from a prefix-relative snapshot, so rounding the cut would
    only drop up to one grid of prefill budget, except where windows retire
    behind the checkpoints (`windows_retire_behind_checkpoints`): a chunk below
    the checkpoint grid takes none, so every cut lands on that grid. Under
    deterministic inference (`deterministic_cuts_on_grid`) every cut lands on
    the kernel chunk grid. A PrefillAdder built before the server config is
    published, as in unit tests, leaves the cut.
    """
    ctx = get_context()
    if not (
        ctx.is_config_namespace_published("exec")
        and ctx.is_config_namespace_published("parallel")
    ):
        return 1
    if get_exec().mamba.enable_mamba_extra_buffer:
        if get_parallel().dcp_enabled:
            return mamba_cache_chunk_size()
        if windows_retire_behind_checkpoints(tree_cache):
            return mamba_checkpoint_grid(tree_cache.page_size)
    if deterministic_cuts_on_grid(tree_cache):
        return mamba_cache_chunk_size()
    return 1


def deterministic_cuts_on_grid(tree_cache: Optional[BasePrefixCache]) -> bool:
    """Whether deterministic inference keeps prefill cuts on the mamba kernel
    chunk grid: the kernel chunks each extend from its start, so an off-grid
    cut changes the result."""
    return bool(
        tree_cache is not None
        and get_context().is_config_namespace_published("exec")
        and get_exec().deterministic.enable_deterministic_inference
        and tree_cache.supports_mamba()
    )


def windows_retire_behind_checkpoints(tree_cache: Optional[BasePrefixCache]) -> bool:
    """Whether a prefill retires window rows only behind the state checkpoints
    its chunks take, so no chunk but a prompt's last may be cut below the grid."""
    ctx = get_context()
    return bool(
        tree_cache is not None
        and ctx.is_config_namespace_published("exec")
        and ctx.is_config_namespace_published("parallel")
        and ctx.is_config_namespace_published("memory")
        and get_exec().mamba.enable_mamba_extra_buffer
        and not get_parallel().dcp_enabled
        and get_memory().enable_unified_memory
        and tree_cache.window_sub_pools()
        and tree_cache.window_checkpoint_interval() > 0
    )


class PrefillAdder:
    def __init__(
        self,
        page_size: int,
        tree_cache: BasePrefixCache,
        token_to_kv_pool_allocator: BaseTokenToKVPoolAllocator,
        running_batch: ScheduleBatch,
        new_token_ratio: float,
        rem_input_tokens: int,
        rem_chunk_tokens: Optional[int],
        num_mixed_decode_tokens: int = 0,
        priority_scheduling_preemption_threshold: int = 0,
        max_prefill_bs: int = 0,
        max_running_requests: Optional[int] = None,
        prefill_max_requests: Optional[int] = None,
        prefill_delayer_single_pass: Optional[PrefillDelayerSinglePassExecutor] = None,
        dllm_config: Optional[DllmConfig] = None,
        waiting_queue_len: int = 0,
        prefill_tile_block_m: int = 64,
        kv_awaiting_transfer: bool = False,
    ):
        self.page_size = page_size
        self.mamba_chunk_grid = mamba_prefill_chunk_grid(tree_cache)
        self.windows_retire_behind_checkpoints = windows_retire_behind_checkpoints(
            tree_cache
        )
        # Whether every cut must land on that grid, never below it.
        self.strict_chunk_grid = (
            self.windows_retire_behind_checkpoints
            or deterministic_cuts_on_grid(tree_cache)
        )
        self.prefill_tile_block_m = prefill_tile_block_m
        self.tree_cache = tree_cache
        self.token_to_kv_pool_allocator = token_to_kv_pool_allocator
        self.logical_page_size = self.page_size
        if is_cp_sharded_padded():
            self.logical_page_size *= get_cp_strategy().cp_size
        self.running_batch = running_batch
        # Finished prefills hold KV until decode pulls it (PD prefill).
        self.kv_awaiting_transfer = kv_awaiting_transfer
        self.new_token_ratio = new_token_ratio
        self.rem_input_tokens = rem_input_tokens - num_mixed_decode_tokens
        self.rem_chunk_tokens = rem_chunk_tokens
        self.chunked_req_limit: Optional[int] = None
        self._chunked_req_uncapped_limit: Optional[int] = None
        self.dllm_config = dllm_config
        # Mamba checkpoints only land on page-aligned chunk ends.
        # Exact fill ends a chunk off the page grid; deterministic mode keeps chunk
        # ends on pages, which some batch-invariant kernels depend on.
        self.exact_chunk_fill = (
            _use_exact_chunk_fill()
            and dllm_config is None
            and not (
                tree_cache.supports_mamba() and tree_cache.supports_prefix_sharing()
            )
            and not get_exec().deterministic.enable_deterministic_inference
        )

        if self.dllm_config is not None:
            self._init_dllm_meta(dllm_config)

        if self.rem_chunk_tokens is not None:
            self.rem_chunk_tokens -= num_mixed_decode_tokens
        self.memory_budget = create_prefill_budget(
            token_to_kv_pool_allocator,
            tree_cache,
            num_mixed_decode_tokens=num_mixed_decode_tokens,
        )

        self.req_states = None
        self.can_run_list = []
        self.preempt_list = []
        self.new_chunked_req = None
        # The unfinished chunked request could not run this pass; only one is
        # tracked, and others would take its room, so none is admitted.
        self.chunked_req_waits = False
        # Reason a parked continuation waited: "memory" vs "non_memory" (None if not parked).
        self.chunked_req_park_reason: Optional[str] = None
        # Active only when the scheduler opts into bypassing a parked continuation
        # with fitting 1-chunk waiting requests.
        self.parked_chunk_bypass = False
        self.log_hit_tokens = 0
        self.reprocessed_log_hit_tokens = 0
        self.log_device_hit_tokens = 0
        self.log_host_hit_tokens = 0
        self.log_storage_hit_tokens = 0
        self.log_input_tokens = 0
        self.log_replay_tokens = 0
        self.reprocessed_log_input_tokens = 0

        if running_batch is not None:
            # Estimate the offset in the remaining token space
            running_new_tokens = [
                self._get_running_request_total_token_offset(r)
                for r in running_batch.reqs
            ]
            self.memory_budget.total_offset += sum(running_new_tokens)
            self.memory_budget.reserve_running_windows(
                running_batch.reqs, max_new_tokens=running_new_tokens
            )

        self.is_hybrid_swa = self.token_to_kv_pool_allocator.has_window_pool
        self.is_hybrid_ssm_cache = self.tree_cache.supports_mamba()

        self.priority_scheduling_preemption_threshold = (
            priority_scheduling_preemption_threshold
        )
        self.max_running_requests = max_running_requests
        # Align sharded chunk boundaries to physical pages; 0 disables alignment.
        kv_shard_size = page_interleave_shard_size(self.token_to_kv_pool_allocator)
        self.kv_shard_granule = (
            self.token_to_kv_pool_allocator.page_size if kv_shard_size > 1 else 0
        )
        self.kv_shard_size = kv_shard_size
        # Each admission must fit the batch's prefix and chunk scratch regions.
        self.kv_shard_scratch_spec = (
            self.token_to_kv_pool_allocator.shard_spec if kv_shard_size > 1 else None
        )
        self.kv_shard_block_bound_pages = 0
        self.kv_shard_chunk_pages = 0
        # Reserve one extra page per shard class for allocation rounding.
        self.per_req_token_overhead = (
            kv_shard_size * self.kv_shard_granule
            if self.kv_shard_granule
            else self.logical_page_size
        )
        self.prefill_max_requests = prefill_max_requests
        # Window of late_tail_safe_chunk_len; 0 when no prefill chunk skips its
        # late layers.
        self.late_tail_window = 0
        if (
            dsv41_sm90_on("cp")
            and get_exec().features.enable_decoder_swa_bounded_replay
            and get_parallel().attn_cp_size > 1
        ):
            from sglang.srt.layers.attention.deepseek_v4_backend import SWA_WINDOW

            self.late_tail_window = SWA_WINDOW
        self.prefill_delayer_single_pass = prefill_delayer_single_pass
        self.max_prefill_bs = max_prefill_bs
        # Snapshot of scheduler waiting_queue length at the start of this
        # prefill pass. Used by PrefillDelayer's queue-based trigger.
        self.waiting_queue_len = waiting_queue_len

    def _admitted_extend_lens(self) -> List[int]:
        return [req.extend_len for req in self.can_run_list]

    def _tile_admission_metric_key(self) -> str:
        return f"{PREFILL_TILE_BUDGET_MODE}_q_tiles_per_head"

    def _candidate_tile_metrics(self, candidate_extend_len: int) -> Dict[str, object]:
        return estimate_prefill_extend_tile_metrics(
            [*self._admitted_extend_lens(), int(candidate_extend_len)],
            block_m=self.prefill_tile_block_m,
        )

    def _check_prefill_tile_budget(
        self, candidate_extend_len: int
    ) -> Optional[AddReqResult]:
        # AMD-only: leave non-AMD scheduler admission unchanged even if the env
        # budget is set.
        if not _IS_HIP or PREFILL_TILE_BUDGET <= 0:
            return None

        if not self.can_run_list:
            return None

        metrics = self._candidate_tile_metrics(candidate_extend_len)
        candidate_metric = int(metrics.get(self._tile_admission_metric_key()) or 0)
        if candidate_metric <= PREFILL_TILE_BUDGET:
            return None

        return AddReqResult.OTHER

    def _init_dllm_meta(self, dllm_config: DllmConfig):
        self.dllm_block_size = dllm_config.block_size
        max_running_reqs = dllm_config.max_running_requests

        self.rem_dllm_tokens = (
            self.rem_input_tokens
            if dllm_config.requires_separate_context_encoding
            else max_running_reqs * self.dllm_block_size
        )

    def _get_running_request_total_token_offset(self, req: Req) -> int:
        # Fixed-length requests cannot benefit from the early-EOS estimate.
        ratio = 1.0 if req.sampling_params.ignore_eos else self.new_token_ratio
        return beam_decode_budget(
            req,
            min(
                (req.sampling_params.max_new_tokens - len(req.output_ids)),
                CLIP_MAX_NEW_TOKENS,
            )
            * ratio,
        )

    @property
    def rem_total_tokens(self):
        return self.memory_budget.remaining_total

    @property
    def cur_rem_tokens(self):
        return self.memory_budget.remaining_current

    def _swa_new_tokens(self, req: Req) -> int:
        """Tokens a request may still decode, for SWA headroom sizing. Mirrors
        the remaining-then-clip order of add_one_req's max_new: clip-then-subtract
        would zero out a request that has already generated >= CLIP tokens but
        still has a long decode ahead, under-reserving its window."""
        return beam_decode_budget(
            req,
            min(
                max(req.sampling_params.max_new_tokens - len(req.output_ids), 0),
                CLIP_MAX_NEW_TOKENS,
            ),
        )

    def _check_prefill_budget(
        self,
        req: Req,
        *,
        extend_input_len: int,
        total_tokens: int,
        state_slots: int,
        window_host_hit_lengths: Mapping[str, int],
        chunk_limit: Optional[int],
        chunk_align: Optional[int] = None,
        host_hit_tokens: int = 0,
    ) -> tuple[bool, Optional[int]]:
        """Whether ``req`` is admitted, and the chunk limit it is priced at; a
        whole-request budget may admit at a smaller limit than ``chunk_limit``."""
        return self.memory_budget.check_prefill(
            extend_input_len=extend_input_len,
            total_tokens=total_tokens,
            state_slots=state_slots,
            request_rows=self._request_rows_for_req(req),
            max_new_tokens=self._swa_new_tokens(req),
            input_tokens=len(req.full_untruncated_fill_ids),
            chunk_limit=chunk_limit,
            window_host_hit_lengths=window_host_hit_lengths,
            chunk_align=chunk_align,
            host_hit_tokens=host_hit_tokens,
            held_state_slots=(
                self.memory_budget.request_held_state_slots(req)
                if self.memory_budget.has_state_slots
                else 0
            ),
        )

    def _refused(self) -> AddReqResult:
        """A request the memory budget refused: it waits for memory, or is
        unschedulable when nothing will give memory back."""
        if self.memory_budget.unschedulable:
            return AddReqResult.UNSCHEDULABLE
        return AddReqResult.NO_TOKEN

    def _state_slots_for_req(self, req: Req, *, include_host_hit: bool = False) -> int:
        """Number of state slots a request still needs.

        Admission includes the host checkpoint before load-back binds the
        request slot. Continuing chunks only need the request-state budget;
        their host-hit metadata may still describe an already consumed hit.
        The state owner includes initial tracking buffers. Future radix CoW
        checkpoints are allocated by the cache, outside request acquisition.
        """
        if not self.memory_budget.has_state_slots:
            return 0
        slots = self.memory_budget.request_state_slots(req)
        if include_host_hit and req.mamba_host_hit_length > 0:
            linker = (
                getattr(self.tree_cache, "linker", None)
                if isinstance(self.tree_cache, UnifiedRadixCache)
                else None
            )
            direct_linker_hit = linker is not None and linker.has_hit(req.rid) is True
            if direct_linker_hit and not req.kv.holds_mamba:
                # Direct external-linker Mamba load writes into the request's
                # working slot directly, sharing the slot already priced above.
                slots += max(0, req.mamba_host_hit_length - 1)
            else:
                slots += req.mamba_host_hit_length
        return slots

    def _request_rows_for_req(self, req: Req) -> int:
        return self.memory_budget.request_rows(req)

    def _request_slot_reserve_for_req(
        self, req: Req, *, extend_input_len: Optional[int] = None
    ) -> int:
        if extend_input_len is None:
            extend_input_len = len(req.full_untruncated_fill_ids) - req.prefix_len
        return self.token_to_kv_pool_allocator.request_slot_reserve(
            has_req_pool_slot=req.kv.req_pool_idx is not None,
            prefill_tokens=req.prefix_len + extend_input_len,
        )

    def ceil_paged_tokens(self, tokens: int) -> int:
        return -(-tokens // self.page_size) * self.page_size

    @staticmethod
    def _cuts_bidir_prompt(req: Req, cut: int) -> bool:
        # Only the prompt is indivisible;
        # replayed output attends causally, so a later chunk may continue it.
        return req.bidir_prefix_len >= 0 and cut < len(req.origin_input_ids)

    def floor_chunked_tokens(self, trunc_len: int, remaining: int) -> int:
        """Round a *truncated* chunk down to the mamba kernel chunk grid.

        The chunk that finishes a request may stop anywhere, so only shorten
        when `trunc_len` really is a cut. Leave the cut alone when rounding
        would empty it: making no progress is worse than losing a donation.
        Under `strict_chunk_grid` such a cut returns 0 and the caller waits.
        """
        if self.mamba_chunk_grid <= 1 or trunc_len >= remaining:
            return trunc_len
        floored = trunc_len // self.mamba_chunk_grid * self.mamba_chunk_grid
        if self.strict_chunk_grid:
            # A continuation still gets one unit: see `_add_chunked_req` and
            # `grid_continuation_limit`.
            return floored
        return floored or trunc_len

    def grid_continuation_limit(self, limit: int, remaining: int) -> int:
        """Where windows retire behind the checkpoints, a continuing request's
        chunk limit after the pass's runtime limits: floored onto the grid but
        at least one unit (or the prompt's rest), so it never starves.
        Elsewhere the limit may carry the memory bound, so it stays."""
        if not self.windows_retire_behind_checkpoints or limit >= remaining:
            return limit
        grid = self.mamba_chunk_grid
        return max(limit // grid * grid, min(grid, remaining))

    @capacity_decision
    def budget_state(self):
        no_token = self.chunked_req_waits or not self.memory_budget.admits_more()
        if no_token:
            return AddReqResult.NO_TOKEN

        if self.rem_input_tokens <= 0:
            return AddReqResult.OTHER

        if self.dllm_config is not None:
            if self.rem_dllm_tokens <= 0:
                return AddReqResult.OTHER
        else:
            if self.rem_chunk_tokens is not None and self.rem_chunk_tokens <= 0:
                return AddReqResult.OTHER

        return AddReqResult.CONTINUE

    def _update_prefill_budget(
        self,
        prefix_len: int,
        extend_input_len: int,
        max_new_tokens: int,
        retracted_stain: bool,
        state_slots: int = 0,
        request_rows: int = 0,
        request_slot_reserve: int = 0,
        is_chunked_continuation: bool = False,
        replay_len: int = 0,
        unfinished_input_len: int = 0,
        deferred_max_new_tokens: int = 0,
        admitted_chunk_limit: Optional[int] = None,
        cached_tokens: Optional[int] = None,
        reuses_kv: bool = False,
        commit_unfinished: bool = False,
    ):
        """Charge one admitted request against the prefill budgets.

        A chunk's unfinished rest (``unfinished_input_len``, then
        ``deferred_max_new_tokens``) goes to the KV budget; compute takes the chunk.

        The compute budgets (`rem_chunk_tokens`, `rem_input_tokens`,
        `rem_dllm_tokens`) take the rows the step runs: the extend, plus
        `replay_len` cached tokens that encoder replay recomputes. The KV
        budgets take only the page-ceiled extend. Exact-chunk-fill bills the
        compute budgets the raw extend instead, all alike, so none runs out
        first with rounding slack unspent. An extend that ``reuses_kv`` rows it
        holds takes compute alone.
        """
        # TODO(lsyin): check this workaround logic, which only ensures the prefill will not out of memory, and may be too conservative
        raw_extend_input_len = extend_input_len
        rounded_extend_input_len = self.ceil_paged_tokens(extend_input_len)
        compute_charge = (
            raw_extend_input_len if self.exact_chunk_fill else rounded_extend_input_len
        ) + replay_len
        if is_cp_sharded_padded():
            extend_input_len = get_cp_sharded_padded_allocation_tokens(
                raw_extend_input_len, prefix_tokens=prefix_len
            )
        else:
            extend_input_len = rounded_extend_input_len

        self.memory_budget.reserve(
            0 if reuses_kv else extend_input_len,
            max_new_tokens,
            # reserve() already charges one page; add the remaining shard pages.
            extra_tokens=(
                request_slot_reserve
                + self.per_req_token_overhead
                - self.logical_page_size
            ),
            # Debit only working/tracking state that still awaits allocation.
            state_slots=state_slots,
            request_rows=request_rows,
            chunk_limit=self.rem_chunk_tokens,
            is_chunked_continuation=is_chunked_continuation,
            unfinished_input_len=unfinished_input_len,
            deferred_max_new_tokens=deferred_max_new_tokens,
            # Committed as admission priced it: at its chosen limit, with the
            # prefix before the chunk cached (``prefix_len`` by default).
            admitted_chunk_limit=admitted_chunk_limit,
            cached_tokens=prefix_len if cached_tokens is None else cached_tokens,
            commit_unfinished=commit_unfinished,
            raw_extend_input_len=0 if reuses_kv else raw_extend_input_len,
        )
        self.rem_input_tokens -= compute_charge

        if self.dllm_config is not None:
            self.rem_dllm_tokens -= compute_charge
        elif self.rem_chunk_tokens is not None:
            self.rem_chunk_tokens -= compute_charge

        # reprocessed_log_* is a subset of log_*; metrics_reporter subtracts it
        # when computing the first-attempt prefix cache hit rate.
        if is_chunked_continuation:
            # Earlier chunks already accounted for this prefix; do not log
            # it again as prefix-cache hits. KV reservation above keeps it.
            prefix_len = 0
        self.log_hit_tokens += prefix_len
        self.log_input_tokens += raw_extend_input_len
        self.log_replay_tokens += replay_len
        if retracted_stain:
            self.reprocessed_log_hit_tokens += prefix_len
            self.reprocessed_log_input_tokens += raw_extend_input_len

    @staticmethod
    def _replay_len(req: Req, prefix_len: int) -> int:
        if (
            get_exec().features.enable_encoder_swa_bounded_replay
            and encoder_swa_replay.resets_swa_window(req)
        ):
            return encoder_swa_replay.replay_len(prefix_len)
        return 0

    def _account_prefill_cache_admission(self, req: Req, prefix_len: int) -> None:
        if req.retracted_stain:
            # Retraction attribution is intentionally omitted for now; discard
            # its lifecycle state so a later abort cannot report it as a drop.
            self.tree_cache.discard_storage_prefetch_accounting(
                req.cache_request_handle
            )
            self.tree_cache.finish_storage_prefetch_admission(
                req.cache_request_handle, fulfilled_tokens=0, reason=None
            )
            return

        if prefix_len > 0:
            device_hit, host_hit, storage_hit = split_cached_prefix_by_tier(
                prefix_len=prefix_len,
                host_hit_len=req.materialized_host_hit_len(),
                storage_hit_len=req.storage_hit_length,
                storage_hit_start=req.storage_hit_start,
                host_hit_is_storage=req.host_hit_is_storage,
            )
            self.log_device_hit_tokens += device_hit
            self.log_host_hit_tokens += host_hit
            self.log_storage_hit_tokens += storage_hit

        fulfilled_storage_hit = req.fulfilled_storage_hit_len(prefix_len)
        reason = None
        if fulfilled_storage_hit < req.storage_hit_length:
            reason = (
                "device_capacity"
                if req.needs_host_load_back()
                and req.host_loaded_length < req.host_hit_length
                else "cache_admission_shortfall"
            )
        self.tree_cache.finish_storage_prefetch_admission(
            req.cache_request_handle,
            fulfilled_tokens=fulfilled_storage_hit,
            reason=reason,
        )

    def _get_dllm_remain_tokens(
        self, req: Optional[Req] = None, *, reuses_kv: bool = False
    ) -> int:
        if self.memory_budget.prices_by_demand:
            return self._get_dllm_remain_tokens_by_demand(req, reuses_kv=reuses_kv)
        _rem_tokens = min(self.rem_dllm_tokens, int(self.rem_total_tokens))
        if not (
            self.dllm_config.requires_separate_context_encoding
            and req is not None
            and req.is_dllm_prefill()
        ):
            _rem_tokens = min(_rem_tokens, self.dllm_block_size)
        if _rem_tokens <= 0:
            _rem_tokens = self.rem_dllm_tokens

        if self.dllm_config.requires_separate_context_encoding:
            _rem_tokens = min(_rem_tokens, int(self.cur_rem_tokens) - self.page_size)
            if self.is_hybrid_swa:
                _rem_tokens = min(
                    _rem_tokens,
                    int(self.memory_budget.remaining_window_tokens) - self.page_size,
                )
        return _rem_tokens

    def _get_dllm_remain_tokens_by_demand(
        self, req: Optional[Req] = None, *, reuses_kv: bool = False
    ) -> int:
        """`_get_dllm_remain_tokens` over a budget that prices demands: the largest
        block it admits (beside this pass's writes, for separate context encoding).
        A block that ``reuses_kv`` takes no new rows, so only compute bounds it.
        Without separate context encoding a cut chunk is a whole block or none:
        its rows are checkpointed, and a later match must end on the block grid."""
        separate = self.dllm_config.requires_separate_context_encoding
        cap = self.rem_dllm_tokens
        if not (separate and req is not None and req.is_dllm_prefill()):
            cap = min(cap, self.dllm_block_size)
        if reuses_kv:
            return max(0, cap)
        # Priced as the block's own take: the pages past those its prefix fills,
        # with no rounding page (`per_req_token_overhead`) beyond them.
        block = dict(
            prefix_tokens=req.prefix_len if req is not None else 0,
            extra_tokens=(
                self._request_slot_reserve_for_req(req) if req is not None else 0
            ),
        )
        _rem_tokens = self.memory_budget.largest_block_tokens(
            cap, granule=1 if separate else self.dllm_block_size, **block
        )
        if _rem_tokens <= 0:
            # No block fits: the request waits (`NO_TOKEN`).
            return 0
        if separate:
            _rem_tokens = min(
                _rem_tokens,
                self.memory_budget.largest_block_tokens(_rem_tokens, now=True, **block),
            )
        return _rem_tokens

    def _get_dllm_extend_len(self, req: Req, prefix_len: int) -> int:
        if self.dllm_config.requires_separate_context_encoding:
            remaining = (
                req.dllm_block_offset - prefix_len
                if req.is_dllm_prefill()
                else len(req.full_untruncated_fill_ids) - prefix_len
            )
            limit = self.rem_dllm_tokens
            if not req.is_dllm_prefill():
                limit = min(limit, self.dllm_block_size)
            trunc_len = min(limit, remaining)
        else:
            trunc_len = (
                min(self.rem_dllm_tokens, self.dllm_block_size)
                // self.page_size
                * self.page_size
            )

        return trunc_len

    def _add_dllm_req(self, req: Req):
        prefix_len = req.prefix_len
        trunc_len = self._get_dllm_extend_len(req, prefix_len)
        req.extend_end = prefix_len + trunc_len

        self.can_run_list.append(req)

        self._update_prefill_budget(
            prefix_len,
            trunc_len,
            0,
            req.retracted_stain,
            state_slots=self._state_slots_for_req(req),
            request_rows=self._request_rows_for_req(req),
            replay_len=self._replay_len(req, prefix_len),
        )
        self._account_prefill_cache_admission(req, prefix_len)

    def _kv_shard_reserve_scratch(self, prefix_len: int, extend_len: int) -> bool:
        """Reserve scratch or return False to defer; no-op when sharding is off.

        Prefixes use N * sum_i ceil(prefix_pages_i / N) pages; extends use
        sum_i ceil(extend_i / ps). A request must fit an empty batch or raise.
        """
        if self.kv_shard_scratch_spec is None:
            return True
        ps = self.kv_shard_granule
        shard_size = self.kv_shard_size
        block = self.kv_shard_block_bound_pages + -(-(prefix_len // ps) // shard_size)
        chunk = self.kv_shard_chunk_pages + -(-extend_len // ps)
        if (
            shard_size * block * ps > self.kv_shard_scratch_spec.max_prefix_tokens
            or chunk * ps > self.kv_shard_scratch_spec.chunk_tokens
        ):
            if self.kv_shard_block_bound_pages == 0 and self.kv_shard_chunk_pages == 0:
                # Deferring a request that cannot fit an empty batch would livelock.
                raise RuntimeError(
                    "request cannot fit the sharded assembly scratch even in "
                    f"an empty batch (prefix_len={prefix_len}, extend_len="
                    f"{extend_len}, max_prefix_tokens="
                    f"{self.kv_shard_scratch_spec.max_prefix_tokens}, "
                    f"chunk_tokens={self.kv_shard_scratch_spec.chunk_tokens}); "
                    "KV sharding requires chunked prefill sized within the "
                    "assembly scratch"
                )
            return False
        self.kv_shard_block_bound_pages = block
        self.kv_shard_chunk_pages = chunk
        return True

    @capacity_decision
    def add_dllm_staging_req(self, req: Req):
        assert self.dllm_config is not None
        # A retained incomplete block runs on the rows it holds (the extend
        # allocation reuses them), so it is priced and charged no new rows.
        reuses_kv = (
            bool(req.dllm_incomplete_ids)
            and req.kv.holds_kv
            and self.memory_budget.prices_by_demand
        )
        if (
            self.memory_budget.prices_by_demand
            and self.tree_cache.supports_swa()
            and not self.tree_cache.supports_prefix_sharing()
        ):
            # The extend retires the window rows behind its prefix before it
            # allocates (`ScheduleBatch.maybe_evict_swa`, dLLM runs without
            # overlap); retire them first, so the block is priced on what it holds.
            retire_window(req, req.prefix_len, self.tree_cache)
        _rem_tokens = self._get_dllm_remain_tokens(req, reuses_kv=reuses_kv)

        if _rem_tokens <= 0:
            return AddReqResult.NO_TOKEN

        # Truncate input length to available tokens and update request metadata
        cand_extend_input_len = len(req.full_untruncated_fill_ids) - req.prefix_len
        if (
            self.dllm_config.requires_separate_context_encoding
            and req.is_dllm_prefill()
        ):
            cand_extend_input_len = min(
                cand_extend_input_len,
                req.dllm_block_offset - req.prefix_len,
            )
        if (
            req.dllm_incomplete_ids
            or (
                self.dllm_config.requires_separate_context_encoding
                and not req.is_dllm_prefill()
            )
        ) and cand_extend_input_len > _rem_tokens:
            return AddReqResult.NO_TOKEN
        truncated = cand_extend_input_len > _rem_tokens
        new_len = min(cand_extend_input_len, _rem_tokens)
        req.extend_end = req.prefix_len + new_len
        self.can_run_list.append(req)

        # Update budget: reserve max_new_tokens only if not truncated. A budget
        # pricing demands reserves only the rows past this block the request may
        # still write: rows up to extend_end are this block's or held already.
        if truncated:
            max_new_tokens = 0
        elif self.memory_budget.prices_by_demand:
            max_new_tokens = min(
                max(
                    len(req.origin_input_ids)
                    + req.sampling_params.max_new_tokens
                    - req.extend_end,
                    0,
                ),
                CLIP_MAX_NEW_TOKENS,
            )
        else:
            max_new_tokens = min(
                req.sampling_params.max_new_tokens, CLIP_MAX_NEW_TOKENS
            )
        self._update_prefill_budget(
            0,
            req.extend_len,
            max_new_tokens,
            req.retracted_stain,
            state_slots=self._state_slots_for_req(req),
            request_rows=self._request_rows_for_req(req),
            reuses_kv=reuses_kv,
        )

        if self.memory_budget.prices_by_demand:
            # Only compute stops the pass: each next request prices its own
            # demand, and a retained block takes no fresh rows.
            exhausted = self.rem_dllm_tokens <= 0
        else:
            exhausted = self._get_dllm_remain_tokens(req) <= 0
        return AddReqResult.NO_TOKEN if exhausted else AddReqResult.CONTINUE

    @capacity_decision
    def add_chunked_req(self, req: Req):
        """Add the unfinished chunked request's next chunk; returns it while it is
        unfinished. Returned but not added, it waits and closes this pass."""
        self.chunked_req_park_reason = None
        result = self._add_chunked_req(req)
        if result is req and not any(r is req for r in self.can_run_list):
            self.chunked_req_waits = True
            if self.chunked_req_park_reason is None:
                self.chunked_req_park_reason = "memory"
        return result

    @capacity_decision
    def enable_parked_chunk_bypass(
        self, saved_rem_chunk_tokens: Optional[int]
    ) -> bool:
        """Open this pass to non-chunked waiting requests while a continuation stays parked.

        Only bypasses non-memory parks (e.g. ``late_tail_window`` or SPF limit)
        so bypass admissions never steal KV memory from a memory-parked chunk.
        Clears ``chunked_req_waits``, restores ``rem_chunk_tokens`` if
        ``late_tail_window`` zeroed it, and reserves a KV/SWA safety margin so
        bypass admissions never drain the final headroom. Rolls back all state
        if no budget remains.
        """
        if self.chunked_req_park_reason != "non_memory":
            return False
        orig_waits = self.chunked_req_waits
        orig_bypass = self.parked_chunk_bypass
        orig_rem_chunk = self.rem_chunk_tokens
        restored_rem_chunk = orig_rem_chunk
        if (
            restored_rem_chunk == 0
            and saved_rem_chunk_tokens is not None
            and saved_rem_chunk_tokens > 0
        ):
            restored_rem_chunk = saved_rem_chunk_tokens
        self.chunked_req_waits = False
        self.parked_chunk_bypass = True
        self.rem_chunk_tokens = restored_rem_chunk
        margin = self.per_req_token_overhead
        if margin > 0:
            self.memory_budget.reserve_safety_margin(margin)
        if self.budget_state() != AddReqResult.CONTINUE:
            if margin > 0:
                self.memory_budget.release_safety_margin(margin)
            self.chunked_req_waits = orig_waits
            self.parked_chunk_bypass = orig_bypass
            self.rem_chunk_tokens = orig_rem_chunk
            return False
        return True

    def _add_chunked_req(self, req: Req):
        compute_limit: Optional[int] = None
        if self.dllm_config is not None:
            _rem_tokens = self._get_dllm_remain_tokens(req)
        else:
            compute_limit = self.rem_chunk_tokens
            _rem_tokens = self.memory_budget.available_chunk_tokens(
                self.rem_chunk_tokens
                if self.rem_chunk_tokens is not None
                else len(req.full_untruncated_fill_ids) - req.prefix_len
            )
            if _rem_tokens is None:
                self.chunked_req_park_reason = "memory"
                return req
            if self.kv_shard_granule:
                # Align the absolute boundary to keep pages within one scratch region.
                prefix_len = req.prefix_len
                floored = (
                    prefix_len + _rem_tokens
                ) // self.kv_shard_granule * self.kv_shard_granule - prefix_len
                if floored > 0:
                    _rem_tokens = floored
                elif _rem_tokens < self.rem_chunk_tokens:
                    # Memory holds less than one aligned step: wait for it.
                    self.chunked_req_park_reason = "memory"
                    return req
                # Otherwise the chunk itself is shorter than one aligned step;
                # take it unaligned to make progress.

        # A mid-chunk rank prefills this pass regardless of the delayer
        # verdict, so report prefillable=True and ignore the result.
        if self.prefill_delayer_single_pass is not None:
            self.prefill_delayer_single_pass.negotiate_should_allow_prefill(
                local_prefillable=True,
                running_batch=self.running_batch.batch_size(),
                max_prefill_bs=self.max_prefill_bs,
                max_running_requests=self.max_running_requests,
                waiting_queue_len=self.waiting_queue_len,
            )

        uncapped_limit = _rem_tokens
        if self.chunked_req_limit is not None:
            assert self.chunked_req_limit > 0
            limit = self.chunked_req_limit
            if self.strict_chunk_grid and not self.windows_retire_behind_checkpoints:
                # A cut below the grid waits: the room kept for shorter
                # requests must leave the continuation one grid unit.
                limit = max(limit, self.mamba_chunk_grid)
            _rem_tokens = min(_rem_tokens, limit)
            if compute_limit is not None:
                compute_limit = min(compute_limit, limit)

        cand_extend_input_len = len(req.full_untruncated_fill_ids) - req.prefix_len
        _rem_tokens = self.grid_continuation_limit(_rem_tokens, cand_extend_input_len)
        if compute_limit is not None:
            compute_limit = self.grid_continuation_limit(
                compute_limit, cand_extend_input_len
            )
        prefix_tokens = 0
        if is_cp_sharded_padded():
            # Existing prefix padding can supply part of this chunk's KV rows.
            prefix_tokens = req.prefix_len
        _rem_tokens = self.memory_budget.fit_chunk(
            req,
            state_slots=self._state_slots_for_req(req),
            extend_input_len=cand_extend_input_len,
            max_new_tokens=self._swa_new_tokens(req),
            chunk_limit=_rem_tokens,
            # A chunk cut short of the prompt lands on the cut grid.
            chunk_align=self.mamba_chunk_grid if self.mamba_chunk_grid > 1 else None,
        )
        if _rem_tokens is None:
            self.chunked_req_park_reason = "memory"
            return req
        if self.late_tail_window:
            _rem_tokens = late_tail_safe_chunk_len(
                remaining=cand_extend_input_len,
                budget=_rem_tokens,
                window=self.late_tail_window,
            )
            if _rem_tokens <= 0:
                compute_blocked = (
                    compute_limit is not None
                    and late_tail_safe_chunk_len(
                        remaining=cand_extend_input_len,
                        budget=compute_limit,
                        window=self.late_tail_window,
                    )
                    <= 0
                )
                self.chunked_req_park_reason = (
                    "non_memory" if compute_blocked else "memory"
                )
                # Parked, admitting no one else into the budget it waits for.
                self.rem_chunk_tokens = 0
                return req
        truncated = cand_extend_input_len > _rem_tokens
        new_len = self.floor_chunked_tokens(
            min(cand_extend_input_len, _rem_tokens), cand_extend_input_len
        )
        if new_len <= 0:
            # No progress this pass: wait rather than run an empty chunk.
            compute_blocked = (
                compute_limit is not None
                and self.floor_chunked_tokens(
                    min(cand_extend_input_len, compute_limit), cand_extend_input_len
                )
                <= 0
            )
            self.chunked_req_park_reason = (
                "non_memory" if compute_blocked else "memory"
            )
            return req
        request_slot_reserve = self._request_slot_reserve_for_req(
            req, extend_input_len=new_len
        )
        # The memory budget chose this chunk (`fit_chunk`); only a request
        # slot reserve, which it does not see, is checked again.
        if request_slot_reserve and not self.memory_budget.can_allocate_prefill(
            state_slots=self._state_slots_for_req(req),
            request_rows=self._request_rows_for_req(req),
            paged_input=(
                self.ceil_paged_tokens(new_len)
                + self.per_req_token_overhead
                + request_slot_reserve
            ),
            extend_input_len=new_len,
            max_new_tokens=self._swa_new_tokens(req) if not truncated else 0,
            chunk_limit=self.rem_chunk_tokens,
            admitted_chunk_limit=_rem_tokens,
            cached_tokens=req.prefix_len,
        ):
            self.chunked_req_park_reason = "memory"
            return req
        # The continuing chunk must fit. Keep reservation outside assert for -O.
        reserved = self._kv_shard_reserve_scratch(
            prefix_len=req.prefix_len, extend_len=new_len
        )
        if not reserved:
            raise RuntimeError("chunked request exceeds the sharded assembly scratch")
        if (
            truncated
            and self.chunked_req_limit is not None
            and self.chunked_req_limit < uncapped_limit
            and self.dllm_config is None
            and self.memory_budget.can_reclaim_chunk
            and not self.kv_shard_granule
            and not is_cp_sharded_padded()
            and not request_slot_reserve
            and not (
                get_exec().features.enable_encoder_swa_bounded_replay
                and encoder_swa_replay.resets_swa_window(req)
            )
            and envs.SGLANG_OPT_SPF_RECLAIM_CHUNK_BUDGET.get()
        ):
            # Fit against the pre-admission budget. After the waiting requests
            # have run admission, only this continuation's committed tail can move.
            self._chunked_req_uncapped_limit = self.memory_budget.fit_chunk(
                req,
                state_slots=self._state_slots_for_req(req),
                extend_input_len=cand_extend_input_len,
                max_new_tokens=self._swa_new_tokens(req),
                chunk_limit=self.grid_continuation_limit(
                    uncapped_limit, cand_extend_input_len
                ),
                chunk_align=(
                    self.mamba_chunk_grid if self.mamba_chunk_grid > 1 else None
                ),
            )
        req.extend_end = req.prefix_len + new_len
        self.can_run_list.append(req)
        self._update_prefill_budget(
            prefix_tokens,
            req.extend_len,
            (
                beam_decode_budget(
                    req, min(req.sampling_params.max_new_tokens, CLIP_MAX_NEW_TOKENS)
                )
                if not truncated
                else 0
            ),
            req.retracted_stain,
            state_slots=self._state_slots_for_req(req),
            request_rows=self._request_rows_for_req(req),
            request_slot_reserve=request_slot_reserve,
            is_chunked_continuation=True,
            # Its window rows behind the chunk are held, as its shape check
            # credits them.
            cached_tokens=req.prefix_len,
            unfinished_input_len=cand_extend_input_len - new_len,
            deferred_max_new_tokens=(
                beam_decode_budget(
                    req, min(req.sampling_params.max_new_tokens, CLIP_MAX_NEW_TOKENS)
                )
                if truncated
                else 0
            ),
            admitted_chunk_limit=_rem_tokens,
            # Under a chunk cap, requests are admitted after a chunk cut short;
            # holding its rest and decode keeps them off the KV later passes need.
            commit_unfinished=truncated and self.chunked_req_limit is not None,
        )

        # Return if chunked prefill not finished
        return req if truncated else None

    @capacity_decision
    def reclaim_chunked_req(self, req: Req) -> bool:
        """Grow the resumed chunk into unused shortest-prefill reservations.

        The unfinished prompt and decode already count against total KV. Charge
        only the new immediate pages and compute. Return whether the prompt ends.
        """
        limit = self._chunked_req_uncapped_limit
        if limit is None or self.rem_chunk_tokens is None:
            return False
        old_len = req.extend_len
        remaining = len(req.full_untruncated_fill_ids) - req.prefix_len
        unused = min(self.rem_chunk_tokens, self.rem_input_tokens)
        target = min(remaining, limit, old_len + unused)
        if target <= old_len:
            return False

        old_paged = self.ceil_paged_tokens(old_len)
        paged_extra = self.ceil_paged_tokens(target) - old_paged
        kv_capacity = self.memory_budget.reclaim_chunk_capacity(paged_extra)
        if kv_capacity <= 0:
            return False
        if not self.exact_chunk_fill:
            kv_capacity = min(kv_capacity, unused)
        target = min(target, old_paged + kv_capacity // self.page_size * self.page_size)
        align = chunk_granule(self.page_size, self.mamba_chunk_grid)
        if target < remaining:
            target = target // align * align
        if _IS_HIP and PREFILL_TILE_BUDGET > 0 and len(self.can_run_list) > 1:
            other_lens = [r.extend_len for r in self.can_run_list if r is not req]
            metric = self._tile_admission_metric_key()

            def fits_tiles(length):
                metrics = estimate_prefill_extend_tile_metrics(
                    [*other_lens, length], block_m=self.prefill_tile_block_m
                )
                return metrics[metric] <= PREFILL_TILE_BUDGET

            if not fits_tiles(target):
                target = largest_fitting_chunk(fits_tiles, target, align)
        if self.late_tail_window:
            # Alignment and tile limits can shorten a formerly safe chunk.
            # Apply the CP read boundary to the actual proposed cut.
            safe = late_tail_safe_chunk_len(
                remaining=remaining, budget=target, window=self.late_tail_window
            )
            if safe < target:
                target = safe // align * align
        if target <= old_len:
            return False

        extra = target - old_len
        delta_paged = self.ceil_paged_tokens(target) - old_paged
        compute_charge = extra if self.exact_chunk_fill else delta_paged
        req.extend_end = req.prefix_len + target
        self.memory_budget.commit_reclaim(delta_paged)
        self.rem_chunk_tokens -= compute_charge
        self.rem_input_tokens -= compute_charge
        self.log_input_tokens += extra
        if req.retracted_stain:
            self.reprocessed_log_input_tokens += extra
        return target == remaining

    @contextmanager
    def _lock_node(self, last_node: TreeNode, *, lock_host: bool = False):
        host_lock_params = (
            self.tree_cache.inc_host_lock_ref(last_node).to_dec_params()
            if lock_host
            else None
        )
        try:
            lock = self.tree_cache.lock(last_node)
            try:
                yield None
            finally:
                self.tree_cache.unlock(lock)
        finally:
            if host_lock_params is not None:
                self.tree_cache.dec_host_lock_ref(last_node, host_lock_params)

    @capacity_decision
    def add_one_req_ignore_eos(
        self, req: Req, truncation_align_size: Optional[int] = None
    ):
        cand_extend_input_len = len(req.full_untruncated_fill_ids) - req.prefix_len
        if is_cp_sharded_padded():
            # One physical page on each rank reserves a complete logical group.
            storage_input_len = get_cp_sharded_padded_allocation_tokens(
                cand_extend_input_len, prefix_tokens=0
            )
        else:
            storage_input_len = self.ceil_paged_tokens(cand_extend_input_len)
        paged_input = storage_input_len + self.per_req_token_overhead
        request_slot_reserve = self._request_slot_reserve_for_req(req)
        paged_input += request_slot_reserve
        max_new = min(
            max(req.sampling_params.max_new_tokens - len(req.output_ids), 0),
            CLIP_MAX_NEW_TOKENS,
        )
        # The chunk limit this request runs and commits at.
        chunk_limit = self.rem_chunk_tokens
        if self.memory_budget.admits_whole_requests:
            can_admit, chunk_limit = self._check_prefill_budget(
                req,
                extend_input_len=cand_extend_input_len,
                total_tokens=(
                    cand_extend_input_len
                    + max_new
                    + self.per_req_token_overhead
                    + request_slot_reserve
                ),
                state_slots=self._state_slots_for_req(req),
                window_host_hit_lengths={},
                chunk_limit=self.rem_chunk_tokens,
                chunk_align=truncation_align_size,
            )
            if not can_admit:
                return self._refused()
        if (
            req.bidir_prefix_len >= 0
            and chunk_limit is not None
            and cand_extend_input_len > chunk_limit
            and self._cuts_bidir_prompt(
                req=req,
                cut=req.prefix_len
                + self.floor_chunked_tokens(
                    trunc_len=chunk_limit, remaining=cand_extend_input_len
                ),
            )
        ):
            return AddReqResult.OTHER
        fits = self.memory_budget.can_allocate_prefill(
            state_slots=self._state_slots_for_req(req),
            request_rows=self._request_rows_for_req(req),
            paged_input=paged_input,
            extend_input_len=cand_extend_input_len,
            max_new_tokens=self._swa_new_tokens(req),
            chunk_limit=self.rem_chunk_tokens,
            admitted_chunk_limit=chunk_limit,
            cached_tokens=req.prefix_len,
        )
        if not fits:
            return AddReqResult.NO_TOKEN

        def add_req_state(r, insert_sort=False):
            new_token_ratio = (
                1.0 if r.sampling_params.ignore_eos else self.new_token_ratio
            )
            tokens_left = r.sampling_params.max_new_tokens * new_token_ratio - len(
                r.output_ids
            )
            tokens_occupied = len(r.origin_input_ids) + len(r.output_ids)

            if tokens_left <= 0:
                return

            if not insert_sort:
                self.req_states.append((tokens_left, tokens_occupied))
            else:
                i = 0
                for i in range(len(self.req_states)):
                    if tokens_left <= self.req_states[i][0]:
                        break
                self.req_states.insert(i, (tokens_left, tokens_occupied))

        if self.req_states is None:
            self.req_states = []
            add_req_state(req)
            if self.running_batch is not None:
                for r in self.running_batch.reqs:
                    add_req_state(r)
            for r in self.can_run_list:
                add_req_state(r)
            self.req_states.sort(key=lambda x: x[0])
        else:
            add_req_state(req, insert_sort=True)

        # Window pools skip it: they admit a prompt in chunks it cannot hold whole,
        # which this check, charging the whole prompt now, would refuse forever.
        if not self.is_hybrid_swa and not self.memory_budget.ignore_eos_decode_fits(
            self.req_states,
            paged_input=paged_input,
            reserve_tokens=IGNORE_EOS_RESERVE_TOKENS,
            extend_input_len=cand_extend_input_len,
            max_new_tokens=self._swa_new_tokens(req),
            chunk_limit=chunk_limit,
            state_slots=self._state_slots_for_req(req),
            request_rows=self._request_rows_for_req(req),
            cached_tokens=req.prefix_len,
        ):
            return AddReqResult.NO_TOKEN

        if (self.prefill_delayer_single_pass is not None) and (
            not self.prefill_delayer_single_pass.negotiate_should_allow_prefill(
                local_prefillable=True,
                running_batch=self.running_batch.batch_size(),
                max_prefill_bs=self.max_prefill_bs,
                max_running_requests=self.max_running_requests,
                waiting_queue_len=self.waiting_queue_len,
            )
        ):
            return AddReqResult.OTHER

        if self.dllm_config is not None:
            if self.rem_dllm_tokens <= 0:
                return AddReqResult.OTHER

            if (
                tile_stop := self._check_prefill_tile_budget(cand_extend_input_len)
            ) is not None:
                return tile_stop

            self._add_dllm_req(req)
        elif (
            chunk_limit is None  # chunked prefill is disabled
            or cand_extend_input_len <= chunk_limit  # it is the last chunk
        ):
            if (
                tile_stop := self._check_prefill_tile_budget(cand_extend_input_len)
            ) is not None:
                return tile_stop

            # Non-chunked prefill — the whole sequence is committed this iter.
            if not self._kv_shard_reserve_scratch(
                prefix_len=req.prefix_len,
                extend_len=cand_extend_input_len,
            ):
                return AddReqResult.OTHER
            req.extend_end = len(req.full_untruncated_fill_ids)
            self.can_run_list.append(req)
            self._update_prefill_budget(
                0,
                req.extend_len,
                min(req.sampling_params.max_new_tokens, CLIP_MAX_NEW_TOKENS),
                req.retracted_stain,
                state_slots=self._state_slots_for_req(req),
                request_rows=self._request_rows_for_req(req),
                request_slot_reserve=self._request_slot_reserve_for_req(req),
                admitted_chunk_limit=chunk_limit,
                cached_tokens=req.prefix_len,
            )
        else:
            if chunk_limit <= 0:
                return AddReqResult.OTHER

            # Chunked prefill
            trunc_len = self.floor_chunked_tokens(chunk_limit, cand_extend_input_len)
            if trunc_len <= 0:
                return AddReqResult.OTHER

            if (tile_stop := self._check_prefill_tile_budget(trunc_len)) is not None:
                return tile_stop

            # Reserve after the tile gate so rejected requests consume no scratch.
            # A streaming session lends its prefix even with the radix cache disabled.
            if not self._kv_shard_reserve_scratch(
                prefix_len=req.prefix_len, extend_len=trunc_len
            ):
                return AddReqResult.OTHER

            req.extend_end = req.prefix_len + trunc_len
            self.can_run_list.append(req)
            self.new_chunked_req = req
            self._update_prefill_budget(
                0,
                trunc_len,
                0,
                req.retracted_stain,
                state_slots=self._state_slots_for_req(req),
                request_rows=self._request_rows_for_req(req),
                request_slot_reserve=self._request_slot_reserve_for_req(
                    req, extend_input_len=trunc_len
                ),
                # A budget that admitted the whole request commits the rest.
                unfinished_input_len=cand_extend_input_len - trunc_len,
                deferred_max_new_tokens=min(
                    req.sampling_params.max_new_tokens, CLIP_MAX_NEW_TOKENS
                ),
                admitted_chunk_limit=chunk_limit,
                cached_tokens=req.prefix_len,
            )

        return self.budget_state()

    def _defer_staged_for_capacity_if_idle(self, req: Req, *, pool: str) -> None:
        # Running work, admitted prefills (including continuing chunks) and KV
        # awaiting a decode transfer can release capacity. Only idle budget
        # failures should force recomputation.
        if (
            self.can_run_list
            or (self.running_batch is not None and self.running_batch.reqs)
            or self.kv_awaiting_transfer
        ):
            return
        if self.tree_cache.buffer_pipeline is not None:
            self.tree_cache.buffer_pipeline.defer_staged_admission(req, pool)

    @staticmethod
    def release_request_slot(tree_cache, waiting_queue) -> bool:
        """reclaim a cache-owned request row when admission has no free row"""
        return False

    def should_defer(self, req: Req) -> bool:
        """whether admission must wait before staging cache transfers for this candidate"""
        return False

    def batch_is_full_after_rejection(self, req: Req) -> bool:
        """whether running work must finish before another admission attempt"""
        return bool(self.can_run_list) or not self.running_batch.is_empty()

    @capacity_decision
    def add_one_req(
        self, req: Req, has_chunked_req: bool, truncation_align_size: Optional[int]
    ):
        if (x := self.prefill_max_requests) is not None and len(self.can_run_list) >= x:
            return AddReqResult.OTHER

        if self.chunked_req_waits:
            return AddReqResult.NO_TOKEN

        if req.sampling_params.ignore_eos and self.tree_cache.disable:
            return self.add_one_req_ignore_eos(req, truncation_align_size)

        max_new = self._swa_new_tokens(req)
        total_tokens, state_slots = self._prefill_charge(req)
        if not self.memory_budget.state_slots_fit(state_slots):
            if (
                isinstance(self.tree_cache, UnifiedRadixCache)
                and self.tree_cache.buffer_pipeline is not None
            ):
                self.tree_cache.buffer_pipeline.defer_staged_admission(req, "mamba")
            return AddReqResult.NO_TOKEN

        # The temporary pin excludes this prefix from the evictable budget.
        # Selection itself neither allocates slots nor materializes host hits.
        with self._lock_node(req.last_node):
            admission = self._select_prefill_admission(
                req,
                total_tokens=total_tokens,
                state_slots=state_slots,
                host_hit_length=req.host_hit_length,
                window_host_hit_lengths=req.window_host_hit_lengths,
                truncation_align_size=truncation_align_size,
                has_chunked_req=has_chunked_req,
            )
            if isinstance(admission, AddReqResult):
                if admission is AddReqResult.NO_TOKEN:
                    self._defer_staged_for_capacity_if_idle(req, pool="prefill_budget")
                return admission

            # A rejected candidate must not report prefillable or queue H2D.
            if (self.prefill_delayer_single_pass is not None) and (
                not self.prefill_delayer_single_pass.negotiate_should_allow_prefill(
                    local_prefillable=True,
                    running_batch=self.running_batch.batch_size(),
                    max_prefill_bs=self.max_prefill_bs,
                    max_running_requests=self.max_running_requests,
                    waiting_queue_len=self.waiting_queue_len,
                )
            ):
                return AddReqResult.OTHER

            if not self.memory_budget.prepare_state_slots(state_slots):
                return AddReqResult.NO_TOKEN

            # Reserve sharded scratch before any load-back is queued: a load
            # must be consumed by this batch, whose prefix gather waits on it.
            scratch_mark = None
            if self.kv_shard_scratch_spec is not None:
                scratch_mark = (
                    self.kv_shard_block_bound_pages,
                    self.kv_shard_chunk_pages,
                )
                reserved_for = (admission.prefix_len, admission.extend_len)
                if not self._kv_shard_reserve_scratch(
                    prefix_len=admission.prefix_len, extend_len=admission.extend_len
                ):
                    return AddReqResult.OTHER

            def _restore_kv_shard_scratch() -> None:
                if scratch_mark is not None:
                    self.kv_shard_block_bound_pages, self.kv_shard_chunk_pages = (
                        scratch_mark
                    )

            if req.needs_host_load_back():
                load_max_new = min(max_new, admission.max_new_tokens)
                # Reclaim can write back device victims and evict host leaves.
                # Pin the selected host/aux match until load-back owns its locks.
                with (
                    self._lock_node(req.best_match_node, lock_host=True)
                    if isinstance(self.tree_cache, UnifiedRadixCache)
                    else nullcontext()
                ):
                    full_load_tokens = req.host_hit_length
                    if (
                        self.memory_budget.load_back_needs_full_tokens
                        and isinstance(self.tree_cache, UnifiedRadixCache)
                        and self.tree_cache.buffer_pipeline is None
                        and not (
                            self.tree_cache.linker is not None
                            and self.tree_cache.linker.has_hit(req.rid)
                        )
                    ):
                        full_load_tokens = self.tree_cache.full_load_back_tokens(
                            req.best_match_node
                        )
                    load_budget = dict(
                        state_slots=state_slots,
                        request_rows=self._request_rows_for_req(req),
                        full_tokens=(
                            full_load_tokens
                            + admission.extend_len
                            + load_max_new
                            + self.page_size
                        ),
                        extend_input_len=admission.extend_len,
                        max_new_tokens=load_max_new,
                        window_host_hit_lengths=req.window_host_hit_lengths,
                        chunk_limit=admission.chunk_limit,
                    )
                    if not self.memory_budget.prepare_load_back(**load_budget):
                        self._defer_staged_for_capacity_if_idle(
                            req, pool="load_back_budget"
                        )
                        _restore_kv_shard_scratch()
                        return AddReqResult.NO_TOKEN
                    promised_host_hit = req.host_hit_length
                    with self.memory_budget.load_back_scope(**load_budget):
                        loaded = self.tree_cache.init_load_back(
                            InitLoadBackParams(
                                best_match_node=req.best_match_node,
                                host_hit_length=req.host_hit_length,
                                req=req,
                            )
                        )
                if loaded is None:
                    _restore_kv_shard_scratch()
                    return AddReqResult.OTHER
                req.host_loaded_length, req.last_node = loaded
                state_slots = self._state_slots_for_req(req)
                if 0 < req.host_loaded_length < promised_host_hit:
                    raise RuntimeError(
                        "HiCache load-back must commit all promised FULL tokens or none: "
                        f"req={req.rid} promised={promised_host_hit} "
                        f"loaded={req.host_loaded_length}"
                    )
                if req.host_loaded_length > promised_host_hit:
                    # A load can expose resident FULL behind host-only aux state; its
                    # H2D is queued, so keep the approved budget and shrink the work.
                    prefix_len = req.prefix_len + req.host_loaded_length
                    extend_len = admission.extend_len
                    if self.dllm_config is None:
                        extend_len = min(
                            extend_len, len(req.full_untruncated_fill_ids) - prefix_len
                        )
                    is_chunked = admission.is_chunked and (
                        prefix_len + extend_len < len(req.full_untruncated_fill_ids)
                    )
                    max_new_tokens = admission.max_new_tokens
                    if admission.is_chunked and not is_chunked:
                        max_new_tokens = min(
                            req.sampling_params.max_new_tokens, CLIP_MAX_NEW_TOKENS
                        )
                    admission = _PrefillAdmission(
                        prefix_len,
                        extend_len,
                        max_new_tokens,
                        is_chunked,
                        self._replay_len(req, prefix_len),
                        admission.chunk_limit,
                    )
                elif req.host_loaded_length < promised_host_hit:
                    # No FULL was loaded; recomputation may no longer fit.
                    admission = self._select_prefill_admission(
                        req,
                        total_tokens=total_tokens,
                        state_slots=state_slots,
                        host_hit_length=0,
                        window_host_hit_lengths={},
                        truncation_align_size=truncation_align_size,
                        has_chunked_req=has_chunked_req,
                    )
                    if isinstance(admission, AddReqResult):
                        _restore_kv_shard_scratch()
                        return admission
                req.prefix_len += req.host_loaded_length
                if self.tree_cache.load_back_is_cache_owned():
                    req.kv.protect_prefix(req.prefix_len)

            if (
                self.kv_shard_scratch_spec is not None
                and (admission.prefix_len, admission.extend_len) != reserved_for
            ):
                # No FULL was loaded (sharded trees have no aux components),
                # so deferring here leaves no H2D without its consumer.
                _restore_kv_shard_scratch()
                if not self._kv_shard_reserve_scratch(
                    prefix_len=admission.prefix_len, extend_len=admission.extend_len
                ):
                    return AddReqResult.OTHER

            self._commit_prefill_admission(req, admission, state_slots)

        # This verdict controls the next candidate, not the committed request.
        return self.budget_state()

    def _prefill_charge(self, req: Req) -> tuple[int, int]:
        """The total tokens and state slots `add_one_req` prices ``req`` at."""
        # Reserve page_size for page-alignment overhead: the paged allocator may
        # consume one extra page per request (see alloc_extend), which
        # _update_prefill_budget also deducts.
        total_tokens = (
            len(req.full_untruncated_fill_ids)
            - req.prefix_len
            + self._swa_new_tokens(req)
            + self.per_req_token_overhead
            + self._request_slot_reserve_for_req(req)
        )
        # Reserve request and load-back state slots before init_load_back binds
        # the request slot. Once loaded, only unallocated state remains pending.
        return total_tokens, self._state_slots_for_req(req, include_host_hit=True)

    def _select_prefill_admission(
        self,
        req: Req,
        *,
        total_tokens: int,
        host_hit_length: int,
        window_host_hit_lengths: Mapping[str, int],
        truncation_align_size: Optional[int],
        has_chunked_req: bool = False,
        state_slots: int = 0,
    ) -> _PrefillAdmission | AddReqResult:
        """Select a prefill shape without allocating or publishing cached KV."""
        prefix_len = req.prefix_len + host_hit_length
        extend_len = len(req.full_untruncated_fill_ids) - prefix_len
        input_tokens = self.ceil_paged_tokens(extend_len)
        # Whether the request fits whole. Against the raw length under
        # exact-chunk-fill, so a request whose ceiled length would spill is
        # not needlessly split into a second chunk.
        chunk_fit_tokens = extend_len if self.exact_chunk_fill else input_tokens
        replay_len = self._replay_len(req, prefix_len)
        chunk_limit = self.rem_chunk_tokens
        if chunk_limit is not None and replay_len:
            # The replay rows share the chunk with the extend.
            chunk_limit -= replay_len
            if chunk_limit <= 0:
                return AddReqResult.OTHER
        can_admit, chunk_tokens_limit = self._check_prefill_budget(
            req,
            extend_input_len=extend_len,
            total_tokens=total_tokens,
            state_slots=state_slots,
            window_host_hit_lengths=window_host_hit_lengths,
            chunk_limit=chunk_limit,
            # The cut below lands on this alignment: no admitted limit is
            # below it, so a request is never cut to an empty chunk.
            chunk_align=truncation_align_size,
            host_hit_tokens=host_hit_length,
        )
        if not can_admit:
            return self._refused()

        # Without chunking, allow the first request even above the input cap.
        if (
            self.rem_chunk_tokens is None
            and self.can_run_list
            and input_tokens >= self.rem_input_tokens
        ):
            return AddReqResult.OTHER

        is_chunked = False
        max_new_tokens = min(req.sampling_params.max_new_tokens, CLIP_MAX_NEW_TOKENS)
        tile_tokens = input_tokens
        if self.dllm_config is not None:
            assert truncation_align_size is None, (
                "truncation_align_size is not supported for dllm prefill"
            )
            extend_len = self._get_dllm_extend_len(req, prefix_len)
            if extend_len <= 0:
                return AddReqResult.OTHER
            max_new_tokens = 0
        elif chunk_tokens_limit is not None and chunk_fit_tokens > chunk_tokens_limit:
            if has_chunked_req:
                # Only one unfinished chunked request can be tracked; a
                # continuation cut short by memory leaves chunk budget to spare.
                return AddReqResult.OTHER
            if self.exact_chunk_fill:
                # Take the remainder verbatim so the batch hits exactly
                # chunked_prefill_size. `chunk_fit_tokens > chunk_tokens_limit`
                # here, so this never runs past the end of the prompt. Uses the
                # limit rather than rem_chunk_tokens so an SWA-capped chunk stays
                # capped.
                extend_len = chunk_tokens_limit
                if truncation_align_size is not None:
                    extend_len = (
                        extend_len // truncation_align_size * truncation_align_size
                    )
            else:
                extend_len = chunk_tokens_limit // self.page_size * self.page_size
                if truncation_align_size is not None:
                    extend_len = (
                        extend_len // truncation_align_size * truncation_align_size
                    )
                end = (prefix_len + extend_len) // self.page_size * self.page_size
                extend_len = end - prefix_len
            if extend_len <= 0 or self._cuts_bidir_prompt(
                req=req, cut=prefix_len + extend_len
            ):
                return AddReqResult.OTHER
            is_chunked = True
            max_new_tokens = 0
            tile_tokens = extend_len

        if (
            self.dllm_config is None
            and self.memory_budget.requires_final_shape_check
            and not self.memory_budget.can_allocate_prefill(
                paged_input=(
                    self.ceil_paged_tokens(host_hit_length + extend_len)
                    + self.per_req_token_overhead
                    + self._request_slot_reserve_for_req(
                        req, extend_input_len=extend_len
                    )
                ),
                extend_input_len=extend_len,
                max_new_tokens=0 if is_chunked else self._swa_new_tokens(req),
                chunk_limit=chunk_limit,
                state_slots=state_slots,
                request_rows=self._request_rows_for_req(req),
                window_host_hit_lengths=window_host_hit_lengths,
                admitted_chunk_limit=chunk_tokens_limit,
                cached_tokens=prefix_len,
            )
        ):
            return AddReqResult.NO_TOKEN

        if (verdict := self._check_prefill_tile_budget(tile_tokens)) is not None:
            return verdict

        return _PrefillAdmission(
            prefix_len,
            extend_len,
            max_new_tokens,
            is_chunked,
            replay_len,
            chunk_tokens_limit,
        )

    def _commit_prefill_admission(
        self, req: Req, admission: _PrefillAdmission, state_slots: int
    ) -> None:
        assert req.prefix_len == admission.prefix_len
        req.extend_end = admission.prefix_len + admission.extend_len
        req.lock = self.tree_cache.lock(req.last_node)
        self.can_run_list.append(req)
        if admission.is_chunked:
            self.new_chunked_req = req
        self._update_prefill_budget(
            admission.prefix_len,
            admission.extend_len,
            (
                0
                if admission.is_chunked
                else beam_decode_budget(req, admission.max_new_tokens)
            ),
            req.retracted_stain,
            state_slots=state_slots,
            request_rows=self._request_rows_for_req(req),
            request_slot_reserve=self._request_slot_reserve_for_req(
                req, extend_input_len=admission.extend_len
            ),
            replay_len=admission.replay_len,
            unfinished_input_len=(
                len(req.full_untruncated_fill_ids)
                - admission.prefix_len
                - admission.extend_len
                if admission.is_chunked
                else 0
            ),
            deferred_max_new_tokens=(
                beam_decode_budget(
                    req, min(req.sampling_params.max_new_tokens, CLIP_MAX_NEW_TOKENS)
                )
                if admission.is_chunked
                else 0
            ),
            admitted_chunk_limit=admission.chunk_limit,
        )
        self._account_prefill_cache_admission(req, admission.prefix_len)

    def preempt_to_schedule(self, req: Req, request_retirer: RequestRetirer) -> bool:
        """
        Preempt running requests to serve the new request if the priority threshold is met and token count sum is verified.
        Returns True if preemption was committed, and the new request can be scheduled.
        """
        if self.chunked_req_waits or self.parked_chunk_bypass:
            # The pass admits no one while the unfinished chunked request
            # waits, so a preempted request would gain the new one nothing.
            return False
        # Iterate running requests to find preemptible requests
        priority_sign = 1 if get_schedule().schedule_low_priority_values_first else -1

        # NOTE: A request finishes in two phases:
        #   1) update_finish_state + release_kv_cache  (in process_batch_result)
        #   2) filter out of batch                (in get_next_batch_to_run / update_running_batch)
        # Preemption runs between these two phases (inside get_new_batch_prefill),
        # so running_batch may still contain requests whose KV cache is already freed.
        # We must skip them here to avoid a double-free on release_req.
        valid_running_reqs = (
            r
            for r in self.running_batch.reqs
            if r not in self.preempt_list and not r.finished() and r.beam_group is None
        )

        sorted_valid_running_reqs = sorted(
            valid_running_reqs,
            key=lambda x: (
                x.priority * (-priority_sign),
                -x.time_stats.wait_queue_entry_time,
            ),
        )

        preemptible_reqs = []
        min_tokens_to_remove = (
            len(req.full_untruncated_fill_ids)
            - req.prefix_len
            + min(req.sampling_params.max_new_tokens, CLIP_MAX_NEW_TOKENS)
            + self._request_slot_reserve_for_req(req)
            - self.rem_total_tokens
        )
        for running_req in sorted_valid_running_reqs:
            # Priority difference needs to meet the threshold to be preemptible.
            priority_diff = (req.priority - running_req.priority) * (-priority_sign)

            if priority_diff > self.priority_scheduling_preemption_threshold:
                preemptible_reqs.append(running_req)
                min_tokens_to_remove -= self._get_running_request_total_token_offset(
                    running_req
                )
                if min_tokens_to_remove <= 0:
                    break
            else:
                break

        # Check max token count limit can be met
        if len(preemptible_reqs) == 0 or min_tokens_to_remove > 0:
            return False

        # Preempt running requests. Release allocated resources for immediate usage.
        preemptible_reqs = set(preemptible_reqs)
        keep_indices = []
        release_counter = 0
        for i, running_req in enumerate(self.running_batch.reqs):
            if running_req in preemptible_reqs:
                self.memory_budget.total_offset -= (
                    self._get_running_request_total_token_offset(running_req)
                )
                release_counter += 1
                self.running_batch.release_req(
                    i,
                    len(self.running_batch.reqs) - release_counter,
                    request_retirer,
                )
            else:
                keep_indices.append(i)
        self.running_batch.filter_batch(keep_indices=keep_indices)
        self.preempt_list.extend(preemptible_reqs)
        return True
