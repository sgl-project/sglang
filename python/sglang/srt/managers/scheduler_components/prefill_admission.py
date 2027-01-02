from __future__ import annotations

import logging
import math
import time

import msgspec

from sglang.srt.environ import envs
from sglang.srt.layers.cp.base import get_cp_strategy, is_cp_sharded_padded
from sglang.srt.layers.cp.utils import (
    get_cp_sharded_padded_allocation_tokens,
)
from sglang.srt.managers.prefill_delayer import PrefillDelayerSinglePassExecutor
from sglang.srt.runtime_context import (
    get_schedule,
)
from sglang.srt.utils import is_gfx95_supported, is_hip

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
"""Prefill admission: fits waiting requests, in the order the schedule planner
gives, into one prefill batch within the token, KV, request, and state-slot
budgets. Nothing here depends on the schedule policy."""

from contextlib import contextmanager, nullcontext
from enum import Enum, auto
from functools import lru_cache
from typing import (
    TYPE_CHECKING,
    Dict,
    List,
    Mapping,
    Optional,
    Tuple,
    Union,
)

from sglang.srt.managers.req import Req, RetractionAction
from sglang.srt.managers.schedule_batch import (
    ScheduleBatch,
    retract_victim,
    split_cached_prefix_by_tier,
)
from sglang.srt.mem_cache.allocator.page_interleave import page_interleave_shard_size
from sglang.srt.mem_cache.base_prefix_cache import (
    BasePrefixCache,
    InitLoadBackParams,
)
from sglang.srt.mem_cache.capacity import capacity_decision, create_prefill_budget
from sglang.srt.mem_cache.common import evict_from_tree_cache
from sglang.srt.mem_cache.kv.alloc.demand import PrefillCost, PrefillWrite
from sglang.srt.mem_cache.prefill_budget import DecodeProjection, DecodingRequest
from sglang.srt.mem_cache.prefill_match import MatchScope
from sglang.srt.mem_cache.prefill_plan import PrefillCuts
from sglang.srt.mem_cache.radix_cache import TreeNode
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.model_executor.encoder_swa_replay import prefill_replay_len
from sglang.srt.observability.req_time_stats import RequestStage

if TYPE_CHECKING:
    from sglang.srt.managers.scheduler_components.decode_token_estimator import (
        DecodeTokenEstimator,
    )
    from sglang.srt.managers.scheduler_components.request_retirer import (
        RequestRetirer,
    )
    from sglang.srt.mem_cache.allocator import BaseTokenToKVPoolAllocator


@lru_cache(maxsize=1)
def _use_exact_chunk_fill() -> bool:
    """Whether to charge the chunked-prefill compute budget in tokens (gfx95 only).

    Gated on gfx95 because that is where the win is: the aiter absorb bmm picks
    its EVEN_MN specialization from M % BLOCK_SIZE_M, so a short batch costs 2x
    on that kernel, against 1% for the hipBLASLt GEMMs that just run one extra
    partial tile.
    """
    return is_gfx95_supported()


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


def _ceil_div(value: int, divisor: int) -> int:
    return -(-value // divisor)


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


# Logged at most this often; arbitrary.
_PREFILL_KV_BACKOFF_LOG_INTERVAL_S = 10.0


class PrefillKvBackoffStats(msgspec.Struct):
    """Process-wide counters behind the rate-limited back-off log line."""

    deferred: int = 0
    shrunk_chunks: int = 0
    skipped_chunks: int = 0
    last_log_time: float = 0.0


_prefill_kv_backoff_stats = PrefillKvBackoffStats()


def prefill_kv_backoff_stats() -> PrefillKvBackoffStats:
    return _prefill_kv_backoff_stats


def _prefill_kv_backoff_supported(adder: PrefillAdder) -> bool:
    """Single-pool allocators whose extend demand is the stock conservative
    count, on a prefix cache; other pools keep their own admission rules."""
    from sglang.srt.mem_cache.allocator.base import BaseTokenToKVPoolAllocator
    from sglang.srt.mem_cache.prefill_budget import PrefillBudget

    allocator = adder.token_to_kv_pool_allocator
    if not isinstance(allocator, BaseTokenToKVPoolAllocator):
        return False
    cls = type(allocator)
    return (
        adder.rem_block_tokens is None
        and adder.kv_shard_size <= 1
        and not is_cp_sharded_padded()
        and not allocator.has_window_pool
        and not adder.tree_cache.supports_mamba()
        and type(adder.memory_budget) is PrefillBudget
        and cls.evict_to_free_tokens is BaseTokenToKVPoolAllocator.evict_to_free_tokens
        and cls.get_extend_allocation_demand
        is BaseTokenToKVPoolAllocator.get_extend_allocation_demand
        and adder.tree_cache.supports_prefix_sharing()
    )


class AddReqResult(Enum):
    CONTINUE = auto()  # Continue to add requests
    NO_TOKEN = auto()  # No token left
    OTHER = auto()  # Other reasons to stop adding requests
    # No memory comes back for a request no chunk of which fits now
    # (`PrefillBudget.unschedulable`): it is aborted, not queued.
    UNSCHEDULABLE = auto()


class _ChunkedHold(msgspec.Struct, frozen=True, kw_only=True):
    req: Req
    new_len: int
    cost: PrefillCost
    shard_block_pages: int
    shard_chunk_pages: int
    mm_patches: int = 0


class PrefillOutcome(msgspec.Struct, frozen=True, kw_only=True):
    """A request can be admitted even when its verdict stops the scan."""

    admitted: bool
    scan_verdict: AddReqResult

    def __post_init__(self) -> None:
        if self.admitted and self.scan_verdict is AddReqResult.UNSCHEDULABLE:
            raise ValueError("An admitted request cannot be UNSCHEDULABLE")


# Outcomes are immutable and the same few decisions recur across the scan.
_REJECTED = {
    verdict: PrefillOutcome(admitted=False, scan_verdict=verdict)
    for verdict in AddReqResult
}
_ADMITTED = {
    verdict: PrefillOutcome(admitted=True, scan_verdict=verdict)
    for verdict in AddReqResult
    if verdict is not AddReqResult.UNSCHEDULABLE
}


class _PrefillAdmission(msgspec.Struct, frozen=True, kw_only=True):
    cost: PrefillCost
    prefix_len: int
    extend_len: int
    max_new_tokens: int
    is_chunked: bool
    replay_len: int
    # The chunk limit the memory budget priced the request at: its shape
    # check, load-back and commitment price the same chunk.
    chunk_limit: Optional[int] = None
    branch_cut: bool = False


class BlockConstraint(msgspec.Struct, frozen=True, kw_only=True):
    """An exact width, or a bounded extend up to an absolute input end."""

    input_tokens: int
    output_tokens: int
    width: Optional[int] = None
    end: Optional[int] = None

    def length(self, *, prefix_len: int, remaining: int) -> int:
        if self.end is None:
            assert self.width is not None, "An indivisible block needs a width"
            return self.width if remaining >= self.width else 0
        length = min(remaining, self.end - prefix_len)
        return length if self.width is None else min(length, self.width)


class PrefillAdder:
    def __init__(
        self,
        page_size: int,
        tree_cache: BasePrefixCache,
        token_to_kv_pool_allocator: BaseTokenToKVPoolAllocator,
        running_batch: ScheduleBatch,
        estimator: DecodeTokenEstimator,
        rem_input_tokens: int,
        rem_chunk_tokens: Optional[int],
        num_mixed_decode_tokens: int = 0,
        priority_scheduling_preemption_threshold: int = 0,
        max_prefill_bs: int = 0,
        max_running_requests: Optional[int] = None,
        prefill_max_requests: Optional[int] = None,
        max_prefill_mm_patch_tokens: Optional[int] = None,
        prefill_delayer_single_pass: Optional[PrefillDelayerSinglePassExecutor] = None,
        block_tokens: Optional[int] = None,
        waiting_queue_len: int = 0,
        prefill_tile_block_m: int = 64,
        kv_awaiting_transfer: bool = False,
    ):
        self.page_size = page_size
        self.cuts = PrefillCuts.for_cache(
            tree_cache,
            page_size=page_size,
            exact_fill=_use_exact_chunk_fill() and block_tokens is None,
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
        self.estimator = estimator
        self.rem_input_tokens = rem_input_tokens - num_mixed_decode_tokens
        self.rem_chunk_tokens = rem_chunk_tokens

        if self.has_chunk_budget:
            self.rem_chunk_tokens -= num_mixed_decode_tokens
        self.memory_budget = create_prefill_budget(
            token_to_kv_pool_allocator,
            tree_cache,
            num_mixed_decode_tokens=num_mixed_decode_tokens,
        )

        self.rem_block_tokens = block_tokens

        self.can_run_list: List[Req] = []
        # The requests holding this pass's budget: those it runs and a skipped
        # chunked request.
        self.counted_reqs: List[Req] = []
        self.preempt_list = []
        # `_decode_bound`'s share of the running batch, read once a pass.
        self._running_decode_tokens: Optional[float] = None
        self._decode_headroom = max(1.0, envs.SGLANG_DECODE_PROJECTION_HEADROOM.get())
        self.new_chunked_req = None
        self._chunked_hold: Optional[_ChunkedHold] = None
        # The unfinished chunked request could not run this pass; only one is
        # tracked, and others would take its room, so none is admitted. A
        # skipped one does not wait.
        self.chunked_req_waits = False
        self.log_hit_tokens = 0
        self.reprocessed_log_hit_tokens = 0
        self.log_device_hit_tokens = 0
        self.log_host_hit_tokens = 0
        self.log_storage_hit_tokens = 0
        self.log_input_tokens = 0
        self.log_replay_tokens = 0
        self.reprocessed_log_input_tokens = 0

        if running_batch is not None:
            running_new_tokens = [
                self.estimator.running_decode(r) for r in running_batch.reqs
            ]
            self.memory_budget.reserve_running_requests(
                running_batch.reqs, max_new_tokens=running_new_tokens
            )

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
        self.remaining_mm_patches = max_prefill_mm_patch_tokens
        self.prefill_delayer_single_pass = prefill_delayer_single_pass
        self.max_prefill_bs = max_prefill_bs
        # Snapshot of scheduler waiting_queue length at the start of this
        # prefill pass. Used by PrefillDelayer's queue-based trigger.
        self.waiting_queue_len = waiting_queue_len

        # Evict each admission's KV before committing it, and defer or shrink it to
        # what eviction freed, so prefill allocates only KV that is already free.
        self._kv_backoff = (
            envs.SGLANG_ENABLE_PREFILL_KV_BACKOFF.get()
            and _prefill_kv_backoff_supported(self)
        )
        # The extend demand of alloc_paged_token_slots_extend for this pass's
        # admissions: their extend plus one page each.
        self._kv_committed_tokens = 0
        self._kv_reclaim_exhausted = False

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

    def mm_patches_fit(
        self, req: Req, start: int = 0, end: Optional[int] = None
    ) -> bool:
        return (
            self.remaining_mm_patches is None
            or req.multimodal_inputs is None
            or req.multimodal_inputs.vit_patch_tokens(start, end)
            <= self.remaining_mm_patches
        )

    def _admit(self, req: Req) -> None:
        if self.remaining_mm_patches is not None and req.multimodal_inputs is not None:
            self.remaining_mm_patches -= req.multimodal_inputs.vit_patch_tokens(
                req.prefix_len, req.extend_end
            )
        self.can_run_list.append(req)
        self.counted_reqs.append(req)
        if self._kv_backoff:
            self._kv_committed_tokens += (
                req.extend_len + self.token_to_kv_pool_allocator.page_size
            )

    @property
    def rem_total_tokens(self):
        return self.memory_budget.remaining_total

    @property
    def cur_rem_tokens(self):
        return self.memory_budget.remaining_current

    def _prefill_lengths(
        self, req: Req, block: Optional[BlockConstraint]
    ) -> tuple[int, int]:
        if block is not None:
            return block.input_tokens, block.output_tokens
        return (
            len(req.full_untruncated_fill_ids),
            self.estimator.admitted_decode(req),
        )

    def _check_prefill_budget(
        self,
        req: Req,
        *,
        prefix_len: int,
        block: Optional[BlockConstraint],
        total_tokens: int,
        state_slots: int,
        window_host_hit_lengths: Mapping[str, int],
        chunk_limit: Optional[int],
        chunk_align: Optional[int] = None,
        host_hit_tokens: int = 0,
    ) -> tuple[bool, Optional[int]]:
        """Whether ``req`` is admitted, and the chunk limit it is priced at; a
        whole-request budget may admit at a smaller limit than ``chunk_limit``.
        A request of an exact length (`_exact_length`) on a budget that
        `projects_decodes` runs the exact decodes to their ends, fewest left
        first, instead of charging them all at once."""

        input_tokens, output_tokens = self._prefill_lengths(req, block)

        def check(decode_projection):
            return self.memory_budget.check_prefill(
                extend_input_len=input_tokens - prefix_len,
                total_tokens=total_tokens,
                state_slots=state_slots,
                request_rows=self.memory_budget.request_rows(req),
                max_new_tokens=output_tokens,
                input_tokens=input_tokens,
                chunk_limit=chunk_limit,
                window_host_hit_lengths=window_host_hit_lengths,
                chunk_align=chunk_align,
                host_hit_tokens=host_hit_tokens,
                held_state_slots=self.memory_budget.request_held_state_slots(req),
                decode_projection=decode_projection,
                credited_window_tokens=self.memory_budget.credited_window_tokens(
                    req, prefix_len
                ),
            )

        if not (self._exact_length(req) and self.memory_budget.projects_decodes):
            return check(None)
        # Charging every decode at once bounds the projection's peak from above:
        # what the bound admits, the projection admits at the same limit.
        admitted, limit = check(self._decode_bound(req))
        return (admitted, limit) if admitted else check(self._decode_projection(req))

    def _refused(self) -> AddReqResult:
        """A request the memory budget refused: it waits for memory, or is
        unschedulable when nothing will give memory back."""
        if self.memory_budget.unschedulable or (
            self.rem_block_tokens is not None and self.memory_budget.block_unschedulable
        ):
            return AddReqResult.UNSCHEDULABLE
        return AddReqResult.NO_TOKEN

    def ceil_paged_tokens(self, tokens: int) -> int:
        return -(-tokens // self.page_size) * self.page_size

    @capacity_decision
    def _obtainable_kv_tokens(self, need: int, *, extend_len: int) -> int:
        """Free KV tokens after reclaiming toward ``need``; a deterministic
        function of the tree and pool, so PP stages agree on it."""
        allocator = self.token_to_kv_pool_allocator
        available = allocator.available_size()
        if available >= need or self._kv_reclaim_exhausted:
            return available
        # Reclaim for the rest of the pass too, so a pass walks the tree once;
        # the four pages of per-request rounding are arbitrary.
        rem = (
            self.rem_chunk_tokens
            if self.rem_chunk_tokens is not None
            else self.rem_input_tokens
        )
        target = need + max(0, rem - extend_len) + 4 * allocator.page_size
        # The eviction alloc_paged_token_slots_extend would run, run earlier.
        evict_from_tree_cache(self.tree_cache, target)
        available = allocator.available_size()
        if available < target:
            self._kv_reclaim_exhausted = True
        return available

    def _realize_prefill_kv(self, extend_len: int, *, load_tokens: int = 0) -> bool:
        """Whether reclaim and the admitted match can cover this prefill's KV."""
        if not self._kv_backoff:
            return True
        extend_need = (
            self._kv_committed_tokens
            + extend_len
            + self.token_to_kv_pool_allocator.page_size
        )
        # Host load-back runs before match.keep() releases the tail.
        need = load_tokens + max(
            0, extend_need - self.memory_budget.pending_session_tail_tokens()
        )
        if self._obtainable_kv_tokens(need, extend_len=extend_len) >= need:
            return True
        _prefill_kv_backoff_stats.deferred += 1
        self._log_kv_backoff("deferred", need=need)
        return False

    def _realize_admission_kv(self, req: Req, admission: _PrefillAdmission) -> bool:
        if not self._kv_backoff or not req.needs_host_load_back():
            return self._realize_prefill_kv(admission.extend_len)
        # Reclaim can write back device victims and evict host leaves: pin
        # the host match as the load-back does, so reclaim cannot take it.
        with (
            self._lock_node(req.best_match_node, lock_host=True)
            if isinstance(self.tree_cache, UnifiedRadixCache)
            else nullcontext()
        ):
            return self._realize_prefill_kv(
                admission.extend_len,
                load_tokens=self.memory_budget.full_load_back_charge(req),
            )

    def _realize_chunk_kv(self, new_len: int) -> int:
        """The continuing chunk length whose KV is free now, page-floored when
        cut; 0 when not one page is."""
        if not self._kv_backoff:
            return new_len
        page = self.token_to_kv_pool_allocator.page_size
        base = self._kv_committed_tokens + page
        need = base + new_len
        available = self._obtainable_kv_tokens(need, extend_len=new_len)
        if available >= need:
            return new_len
        fit = max(0, (available - base) // page * page)
        if fit > 0:
            _prefill_kv_backoff_stats.shrunk_chunks += 1
            self._log_kv_backoff("chunk shrunk", need=need)
        else:
            _prefill_kv_backoff_stats.skipped_chunks += 1
            self._log_kv_backoff("chunk skipped", need=need)
        return fit

    def _log_kv_backoff(self, event: str, *, need: int) -> None:
        stats = _prefill_kv_backoff_stats
        now = time.monotonic()
        if now - stats.last_log_time < _PREFILL_KV_BACKOFF_LOG_INTERVAL_S:
            return
        stats.last_log_time = now
        logger.warning(
            "Prefill KV back-off: %s; need=%d available=%d evictable=%d "
            "admitted=%d; totals deferred=%d shrunk_chunks=%d skipped_chunks=%d",
            event,
            need,
            self.token_to_kv_pool_allocator.available_size(),
            self.tree_cache.evictable_size(),
            len(self.can_run_list),
            stats.deferred,
            stats.shrunk_chunks,
            stats.skipped_chunks,
        )

    @capacity_decision
    def budget_state(self):
        no_token = self.chunked_req_waits or not self.memory_budget.admits_more()
        if no_token:
            return AddReqResult.NO_TOKEN

        if self.rem_input_tokens <= 0:
            return AddReqResult.OTHER

        if self.rem_block_tokens is not None:
            if self.rem_block_tokens <= 0:
                return AddReqResult.OTHER
        elif self.has_chunk_budget and self.rem_chunk_tokens <= 0:
            return AddReqResult.OTHER

        return AddReqResult.CONTINUE

    def _price_prefill(
        self,
        req: Req,
        *,
        prefix_len: int,
        extend_len: int,
        max_new_tokens: int,
        state_slots: int,
        chunk_limit: int | None,
        is_chunked: bool,
        commit_unfinished: bool,
        continuation: bool = False,
        slot_reserve: int | None = None,
        host_hit_tokens: int = 0,
        window_host_hit_lengths: Mapping[str, int] | None = None,
    ) -> PrefillCost:
        if slot_reserve is None:
            slot_reserve = self.memory_budget.request_slot_reserve(
                req, extend_input_len=extend_len
            )
        return self.memory_budget.price(
            PrefillWrite(
                extend_input_len=extend_len,
                max_new_tokens=max_new_tokens,
                storage_tokens=self._storage_tokens(
                    extend_len, prefix_tokens=prefix_len
                )
                if is_cp_sharded_padded()
                else None,
                # The budget already charges one page for the write.
                extra_tokens=slot_reserve
                + self.per_req_token_overhead
                - self.logical_page_size,
                state_slots=state_slots,
                request_rows=self.memory_budget.request_rows(req),
                chunk_limit=self.rem_chunk_tokens,
                admitted_chunk_limit=chunk_limit,
                cached_tokens=prefix_len,
                credited_window_tokens=self.memory_budget.credited_window_tokens(
                    req, prefix_len
                ),
                is_chunked_continuation=continuation,
                unfinished_input_len=len(req.full_untruncated_fill_ids)
                - prefix_len
                - extend_len
                if is_chunked
                else 0,
                deferred_max_new_tokens=self.estimator.admitted_decode(req)
                if is_chunked
                else 0,
                commit_unfinished=commit_unfinished,
                checked_input_tokens=(
                    self.ceil_paged_tokens(host_hit_tokens + extend_len)
                    + self.per_req_token_overhead
                    + slot_reserve
                    if host_hit_tokens or self.page_size != self.memory_budget.page_size
                    else None
                ),
                window_host_hit_lengths=window_host_hit_lengths,
            )
        )

    def _update_prefill_budget(
        self,
        prefix_len: int,
        extend_input_len: int,
        cost: PrefillCost | None,
        retracted_stain: bool,
        replay_len: int = 0,
        *,
        sign: int = 1,
    ) -> None:
        """Reserve (sign=1) or refund (sign=-1) the selected KV write. Replay
        needs compute alone, as does a block whose fixed-pool rows are already
        resident."""
        compute_charge = (
            extend_input_len
            if self.cuts.exact_fill
            else self.ceil_paged_tokens(extend_input_len)
        ) + replay_len
        if cost is not None:
            if sign > 0:
                self.memory_budget.reserve(cost)
            else:
                self.memory_budget.unreserve(cost)
        self.rem_input_tokens -= sign * compute_charge

        if self.rem_block_tokens is not None:
            self.rem_block_tokens -= sign * compute_charge
        elif self.has_chunk_budget:
            self.rem_chunk_tokens -= sign * compute_charge

        # reprocessed_log_* is a subset of log_*; metrics_reporter subtracts it
        # when computing the first-attempt prefix cache hit rate.
        self.log_hit_tokens += sign * prefix_len
        self.log_input_tokens += sign * extend_input_len
        self.log_replay_tokens += sign * replay_len
        if retracted_stain:
            self.reprocessed_log_hit_tokens += sign * prefix_len
            self.reprocessed_log_input_tokens += sign * extend_input_len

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
        storage_hit_tokens = req.storage_hit_length
        reason = None
        if fulfilled_storage_hit < storage_hit_tokens:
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
        if storage_hit_tokens > 0 and req.time_stats.trace_ctx.tracing_enable:
            event = RequestStage.HICACHE_STORAGE_ADMISSION
            req.time_stats.trace_ctx.trace_event(
                event.stage_name,
                level=event.level,
                attrs={
                    "storage_hit_tokens": storage_hit_tokens,
                    "admitted_storage_tokens": fulfilled_storage_hit,
                    "device_prefix_tokens": prefix_len,
                    "outcome": reason or "fulfilled",
                },
            )

    def _kv_shard_scratch_delta(
        self, *, prefix_len: int, extend_len: int
    ) -> Optional[Tuple[int, int]]:
        """Page deltas for sharded assembly scratch, or None to defer.

        Prefixes use N * sum_i ceil(prefix_pages_i / N) pages; extends use
        sum_i ceil(extend_i / ps). A request must fit an empty batch or raise.
        """
        if self.kv_shard_scratch_spec is None:
            return 0, 0
        ps = self.kv_shard_granule
        shard_size = self.kv_shard_size
        block_delta = -(-(prefix_len // ps) // shard_size)
        chunk_delta = -(-extend_len // ps)
        block = self.kv_shard_block_bound_pages + block_delta
        chunk = self.kv_shard_chunk_pages + chunk_delta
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
            return None
        return block_delta, chunk_delta

    def _kv_shard_reserve_scratch(self, prefix_len: int, extend_len: int) -> bool:
        delta = self._kv_shard_scratch_delta(
            prefix_len=prefix_len, extend_len=extend_len
        )
        if delta is None:
            return False
        self.kv_shard_block_bound_pages += delta[0]
        self.kv_shard_chunk_pages += delta[1]
        return True

    def commit_staged_block(
        self, req: Req, *, extend_len: int, max_new_tokens: int, reuses_kv: bool
    ) -> None:
        """Charge a continuation once, retaining its lock and prior hit count."""
        req.extend_end = req.prefix_len + extend_len
        self._admit(req)
        cost = None
        if not reuses_kv or self.memory_budget.prices_by_demand:
            cost = self.memory_budget.price(
                PrefillWrite(
                    extend_input_len=0 if reuses_kv else extend_len,
                    max_new_tokens=max_new_tokens,
                    storage_tokens=(
                        self._storage_tokens(extend_len, prefix_tokens=0)
                        if not reuses_kv and is_cp_sharded_padded()
                        else None
                    ),
                    extra_tokens=self.per_req_token_overhead - self.logical_page_size,
                    state_slots=self.memory_budget.request_state_slots(req),
                    request_rows=self.memory_budget.request_rows(req),
                    chunk_limit=self.rem_chunk_tokens,
                )
            )
        self._update_prefill_budget(0, extend_len, cost, req.retracted_stain)

    @property
    def has_chunk_budget(self) -> bool:
        return self.rem_chunk_tokens is not None

    def chunk_budget(self, req: Req) -> int:
        if not self.has_chunk_budget:
            # A reuse cut can split a prompt even without a configured chunk limit.
            return len(req.full_untruncated_fill_ids) - req.prefix_len
        return max(self.rem_chunk_tokens, 0)

    @property
    def has_chunked_hold(self) -> bool:
        return self._chunked_hold is not None

    @capacity_decision
    def add_chunked_req(
        self,
        req: Req,
        chunk_tokens: int,
        truncation_align_size: Optional[int] = None,
        *,
        expandable: bool = False,
    ):
        """Add the unfinished chunked request's next chunk; returns it while it is
        unfinished. A 0-token chunk is a skip: it runs nothing and holds its rest;
        a chunk that finds no room waits and closes this pass. When ``expandable``
        is True, retains the committed floor for ``expand_chunked_req``."""
        assert not expandable or chunk_tokens > 0
        committed = self._commit_chunked_req(req, chunk_tokens, truncation_align_size)
        if committed is None:
            self.chunked_req_waits = True
            return req
        rest, hold = committed
        if expandable and rest:
            self._chunked_hold = hold
        return req if rest else None

    def _toggle_chunked_hold(
        self, hold: _ChunkedHold, *, apply: bool, at_front: bool = False
    ) -> None:
        req = hold.req
        sign = 1 if apply else -1
        # Earlier chunks have already counted this prefix as a cache hit.
        self._update_prefill_budget(
            0, hold.new_len, hold.cost, req.retracted_stain, sign=sign
        )
        self.kv_shard_block_bound_pages += sign * hold.shard_block_pages
        self.kv_shard_chunk_pages += sign * hold.shard_chunk_pages
        if self.remaining_mm_patches is not None:
            self.remaining_mm_patches -= sign * hold.mm_patches
        if self._kv_backoff and hold.new_len:
            self._kv_committed_tokens += sign * (
                hold.new_len + self.token_to_kv_pool_allocator.page_size
            )
        if apply:
            req.extend_end = req.prefix_len + hold.new_len
            if hold.new_len:
                if at_front:
                    self.can_run_list.insert(0, req)
                    self.counted_reqs.insert(0, req)
                else:
                    self.can_run_list.append(req)
                    self.counted_reqs.append(req)
            else:
                self.counted_reqs.append(req)
        else:
            if hold.new_len:
                self.can_run_list.remove(req)
            self.counted_reqs.remove(req)

    @capacity_decision
    def expand_chunked_req(
        self,
        truncation_align_size: Optional[int] = None,
    ) -> bool:
        """Expand the held chunk into remaining pass budget; returns True if it finished."""
        hold = self._chunked_hold
        if hold is None:
            return False
        self._chunked_hold = None
        req = hold.req
        if self.chunk_budget(req) <= 0:
            return False

        self._toggle_chunked_hold(hold, apply=False)
        budget = self.chunk_budget(req)
        if not self.cuts.exact_fill:
            # Page alignment keeps continuation boundaries allocator-compatible
            # and prevents ceiling-paged charges from exceeding rem_chunk_tokens.
            budget = budget // self.page_size * self.page_size
        target = max(hold.new_len, budget)
        committed = self._commit_chunked_req(
            req,
            target,
            truncation_align_size,
            min_new_len=hold.new_len,
        )
        if committed is None:
            # Restore the floor directly: DecodeProjection waiters can leave
            # remaining_total below hold.new_len, or MM/tile/scratch limits can reject expand.
            self._toggle_chunked_hold(hold, apply=True, at_front=True)
            return False
        rest, _ = committed
        return rest == 0

    def _commit_chunked_req(
        self,
        req: Req,
        chunk_tokens: int,
        truncation_align_size: Optional[int],
        *,
        min_new_len: int = 0,
    ) -> Optional[Tuple[int, _ChunkedHold]]:
        expanding = min_new_len > 0
        if chunk_tokens == 0:
            # Its rest is priced at the chunks later passes will cut it into.
            new_len, chunk_limit = 0, self.chunk_budget(req)
        else:
            fit = self._fit_next_chunk(
                req,
                chunk_tokens,
                truncation_align_size,
                negotiate_delayer=not expanding,
            )
            if fit is None:
                return None
            new_len, chunk_limit = fit
            kv_fit = self._realize_chunk_kv(new_len)
            if kv_fit < new_len:
                remaining = len(req.full_untruncated_fill_ids) - req.prefix_len
                new_len = self.cuts.continuation_length(kv_fit, remaining)
                if new_len <= 0:
                    return None
            if expanding and (
                new_len <= min_new_len
                or (
                    bool(self.can_run_list)
                    and (
                        not self.mm_patches_fit(
                            req, req.prefix_len, req.prefix_len + new_len
                        )
                        or self._check_prefill_tile_budget(new_len) is not None
                    )
                )
            ):
                return None
        rest = len(req.full_untruncated_fill_ids) - req.prefix_len - new_len
        slot_reserve = self.memory_budget.request_slot_reserve(
            req, extend_input_len=new_len
        )
        cost = self._price_prefill(
            req,
            slot_reserve=slot_reserve,
            prefix_len=req.prefix_len,
            extend_len=new_len,
            max_new_tokens=0 if rest else self.estimator.admitted_decode(req),
            state_slots=self.memory_budget.request_state_slots(req),
            chunk_limit=chunk_limit,
            is_chunked=bool(rest),
            continuation=True,
            commit_unfinished=rest > 0,
        )
        # fit_chunk has already checked everything except a request slot reserve.
        if (
            new_len
            and slot_reserve
            and not self.memory_budget.can_allocate_prefill(cost)
        ):
            return None
        if new_len:
            scratch_delta = self._kv_shard_scratch_delta(
                prefix_len=req.prefix_len, extend_len=new_len
            )
            if scratch_delta is None:
                if expanding:
                    return None
                raise RuntimeError(
                    "chunked request exceeds the sharded assembly scratch"
                )
        else:
            scratch_delta = (0, 0)
        mm_patches = (
            req.multimodal_inputs.vit_patch_tokens(
                req.prefix_len, req.prefix_len + new_len
            )
            if new_len
            and self.remaining_mm_patches is not None
            and req.multimodal_inputs is not None
            else 0
        )
        hold = _ChunkedHold(
            req=req,
            new_len=new_len,
            cost=cost,
            shard_block_pages=scratch_delta[0],
            shard_chunk_pages=scratch_delta[1],
            mm_patches=mm_patches,
        )
        self._toggle_chunked_hold(hold, apply=True, at_front=expanding)
        return rest, hold

    def _fit_next_chunk(
        self,
        req: Req,
        chunk_tokens: int,
        truncation_align_size: Optional[int],
        *,
        negotiate_delayer: bool = True,
    ) -> Optional[Tuple[int, int]]:
        """The next chunk's length and the limit admission chose for it; None
        when it finds no room this pass. Past the first memory check it
        negotiates the prefill delayer."""
        _rem_tokens = self.memory_budget.available_chunk_tokens(self.chunk_budget(req))
        if _rem_tokens is None:
            return None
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
                return None
            # Otherwise the chunk itself is shorter than one aligned step;
            # take it unaligned to make progress.

        # A mid-chunk rank prefills this pass regardless of the delayer
        # verdict, so report prefillable=True and ignore the result.
        if negotiate_delayer and self.prefill_delayer_single_pass is not None:
            self.prefill_delayer_single_pass.negotiate_should_allow_prefill(
                local_prefillable=True,
                running_batch=self.running_batch.batch_size(),
                max_prefill_bs=self.max_prefill_bs,
                max_running_requests=self.max_running_requests,
                waiting_queue_len=self.waiting_queue_len,
            )

        cand_extend_input_len = len(req.full_untruncated_fill_ids) - req.prefix_len
        limit = self.cuts.continuation_limit(
            req,
            remaining=cand_extend_input_len,
            available=_rem_tokens,
            requested=chunk_tokens,
            alignment=truncation_align_size,
        )
        _rem_tokens = self.memory_budget.fit_chunk(
            req,
            state_slots=self.memory_budget.request_state_slots(req),
            extend_input_len=cand_extend_input_len,
            max_new_tokens=self.estimator.admitted_decode(req),
            chunk_limit=limit,
            chunk_align=self.cuts.grid if self.cuts.grid > 1 else None,
        )
        if _rem_tokens is None:
            return None
        new_len = self.cuts.continuation_length(_rem_tokens, cand_extend_input_len)
        if new_len <= 0:
            # No progress this pass: wait rather than run an empty chunk.
            return None
        return new_len, _rem_tokens

    @contextmanager
    def _lock_node(
        self,
        last_node: TreeNode,
        *,
        lock_host: bool = False,
        track_window_lock: bool = False,
    ):
        host_lock_params = (
            self.tree_cache.inc_host_lock_ref(last_node).to_dec_params()
            if lock_host
            else None
        )
        try:
            if track_window_lock and hasattr(self.memory_budget, "lock_prefix"):
                with self.memory_budget.lock_prefix(last_node):
                    yield None
            else:
                lock = self.tree_cache.lock(last_node)
                try:
                    yield None
                finally:
                    self.tree_cache.unlock(lock)
        finally:
            if host_lock_params is not None:
                self.tree_cache.dec_host_lock_ref(last_node, host_lock_params)

    def _decode_projection(self, req: Req) -> DecodeProjection:
        running, admitted = self._running_reqs(), [*self.counted_reqs, req]
        # Paths are read fresh for each candidate: an earlier candidate's
        # match may have split a node on a running path.
        return DecodeProjection(
            requests=self._decoding_requests([*running, *admitted]),
            paged_input=self._paged_input(req),
            reserve_tokens=IGNORE_EOS_RESERVE_TOKENS,
            upfront_tokens=self._estimated_tokens(running, running=True)
            + self._estimated_tokens(admitted, running=False),
            headroom=self._decode_headroom,
        )

    def _decode_bound(self, req: Req) -> DecodeProjection:
        if self._running_decode_tokens is None:
            running = self._running_reqs()
            self._running_decode_tokens = self._exact_tokens(
                running
            ) + self._estimated_tokens(running, running=True)
        admitted = [*self.counted_reqs, req]
        return DecodeProjection.at_once(
            self._running_decode_tokens
            + self._exact_tokens(admitted)
            + self._estimated_tokens(admitted, running=False),
            paged_input=self._paged_input(req),
            reserve_tokens=IGNORE_EOS_RESERVE_TOKENS,
            headroom=self._decode_headroom,
        )

    def _paged_input(self, req: Req) -> int:
        """Rows the admitted prompts still allocate: ``req``'s whole prompt,
        its overhead and slot reserve, and each admitted or skipped chunk's
        rest."""
        rests = sum(
            self._storage_tokens(rest, prefix_tokens=r.extend_end)
            for r in self.counted_reqs
            if (rest := len(r.full_untruncated_fill_ids) - r.extend_end) > 0
        )
        prompt_tokens = len(req.full_untruncated_fill_ids) - req.prefix_len
        return (
            self._storage_tokens(prompt_tokens, prefix_tokens=0)
            + self.per_req_token_overhead
            + self.memory_budget.request_slot_reserve(req)
            + rests
        )

    def _storage_tokens(self, tokens: int, *, prefix_tokens: int) -> int:
        if is_cp_sharded_padded():
            # One physical page on each rank reserves a complete logical group.
            return get_cp_sharded_padded_allocation_tokens(
                tokens, prefix_tokens=prefix_tokens
            )
        return self.ceil_paged_tokens(tokens)

    def _running_reqs(self) -> List[Req]:
        # A finished request still in the batch has freed its KV (see
        # `preempt_to_schedule`).
        if self.running_batch is None:
            return []
        return [r for r in self.running_batch.reqs if not r.finished()]

    def _exact_length(self, req: Req) -> bool:
        """Whether ``req`` decodes exactly its ``max_new_tokens``, one token a
        step: a beam group's rows grow and finish as a group."""
        return (
            self.rem_block_tokens is None
            and req.sampling_params.ignore_eos
            and req.beam_group is None
        )

    def _tokens_left(self, req: Req) -> int:
        return req.sampling_params.max_new_tokens - len(req.output_ids)

    def _exact_tokens(self, reqs: List[Req]) -> float:
        """What the exact-length ``reqs`` decode to their ends, with the
        reserve of each."""
        tokens_left = (self._tokens_left(r) for r in reqs if self._exact_length(r))
        return sum(t + IGNORE_EOS_RESERVE_TOKENS for t in tokens_left if t > 0)

    def _estimated_tokens(self, reqs: List[Req], *, running: bool) -> float:
        """What the other ``reqs`` may decode, as the total budget charges
        them: a running request at the decode ratio, an admitted one whole."""
        return sum(
            (
                self.estimator.running_decode(r)
                if running
                else self.estimator.admitted_decode(r)
            )
            for r in reqs
            if not self._exact_length(r)
        )

    def _decoding_requests(self, reqs: List[Req]) -> List[DecodingRequest]:
        """Only input prefixes are shared: the tree prefix is the lock's path;
        the rest of the prompt and the output are the request's own."""
        shares_prefixes = self.tree_cache.supports_prefix_sharing()
        paths = (
            self.tree_cache.path_token_lens([r.last_node for r in reqs])
            if shares_prefixes
            else [()] * len(reqs)
        )
        requests = []
        for r, path in zip(reqs, paths, strict=True):
            # With sharing, the tree owns [0, cache_protected_len); a prefix the
            # lock path does not show (a session's) is held by its owner.
            tree_tokens = (
                max(sum(tokens for _, tokens in path), r.kv.cache_protected_len)
                if shares_prefixes
                else 0
            )
            requests.append(
                DecodingRequest(
                    tokens_left=(self._tokens_left(r) if self._exact_length(r) else 0),
                    private_tokens=len(r.origin_input_ids)
                    + len(r.output_ids)
                    - tree_tokens,
                    prefix_path=path,
                )
            )
        return requests

    def _defer_staged_for_capacity_if_idle(self, req: Req, *, pool: str) -> None:
        # Running work, counted prefills (including continuing chunks) and KV
        # awaiting a decode transfer can release capacity. Only idle budget
        # failures should force recomputation.
        if (
            self.counted_reqs
            or (self.running_batch is not None and self.running_batch.reqs)
            or self.kv_awaiting_transfer
        ):
            return
        if self.tree_cache.buffer_pipeline is not None:
            self.tree_cache.buffer_pipeline.defer_staged_admission(req, pool)

    @capacity_decision
    def add_one_req(
        self,
        req: Req,
        has_chunked_req: bool,
        truncation_align_size: Optional[int],
        *,
        block: Optional[BlockConstraint] = None,
        match: MatchScope | None = None,
    ) -> PrefillOutcome:
        assert (block is None) == (self.rem_block_tokens is None), (
            "A block constraint and its compute quota must be supplied together"
        )
        if (x := self.prefill_max_requests) is not None and len(self.can_run_list) >= x:
            req.time_stats.record_admission_wait(
                "prefill_max_requests",
                selected_requests=len(self.can_run_list),
                max_requests=x,
            )
            return _REJECTED[AddReqResult.OTHER]

        if self.chunked_req_waits:
            return _REJECTED[AddReqResult.NO_TOKEN]

        input_tokens, max_new = self._prefill_lengths(req, block)
        total_tokens, state_slots = self._prefill_charge(
            req, input_tokens=input_tokens, output_tokens=max_new
        )
        if not self.memory_budget.state_slots_fit(state_slots):
            self.memory_budget.defer_for_state_slots(req)
            return _REJECTED[AddReqResult.NO_TOKEN]

        # The temporary pin excludes this prefix from the evictable budget.
        # Selection itself neither allocates slots nor materializes host hits.
        with self._lock_node(req.last_node, track_window_lock=req.prefix_len > 0):
            admission = self._select_prefill_admission(
                req,
                block=block,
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
                return _REJECTED[admission]

            if (
                self.remaining_mm_patches is not None
                and req.multimodal_inputs is not None
            ):
                # A host load-back can change the prefix after shape selection.
                end = (
                    None
                    if req.needs_host_load_back()
                    else admission.prefix_len + admission.extend_len
                )
                if not self.mm_patches_fit(req, admission.prefix_len, end):
                    return _REJECTED[AddReqResult.OTHER]

            if not self._realize_admission_kv(req, admission):
                self._defer_staged_for_capacity_if_idle(req, pool="prefill_kv")
                return _REJECTED[AddReqResult.NO_TOKEN]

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
                return _REJECTED[AddReqResult.OTHER]

            if not self.memory_budget.prepare_state_slots(state_slots):
                return _REJECTED[AddReqResult.NO_TOKEN]

            # Check sharded scratch before any load-back is queued: a load
            # must be consumed by this batch, whose prefix gather waits on it.
            if (
                self._kv_shard_scratch_delta(
                    prefix_len=admission.prefix_len, extend_len=admission.extend_len
                )
                is None
            ):
                return _REJECTED[AddReqResult.OTHER]

            if req.needs_host_load_back():
                load_max_new = admission.max_new_tokens
                # Reclaim can write back device victims and evict host leaves.
                # Pin the selected host/aux match until load-back owns its locks.
                with (
                    self._lock_node(req.best_match_node, lock_host=True)
                    if isinstance(self.tree_cache, UnifiedRadixCache)
                    else nullcontext()
                ):
                    full_load_tokens = self.memory_budget.full_load_back_charge(req)
                    load_budget = dict(
                        state_slots=state_slots,
                        request_rows=self.memory_budget.request_rows(req),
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
                        return _REJECTED[AddReqResult.NO_TOKEN]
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
                    return _REJECTED[AddReqResult.OTHER]
                req.host_loaded_length, req.last_node = loaded
                state_slots = self.memory_budget.request_state_slots(req)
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
                    if block is None:
                        extend_len = min(
                            extend_len, len(req.full_untruncated_fill_ids) - prefix_len
                        )
                    is_chunked = admission.is_chunked and (
                        prefix_len + extend_len < len(req.full_untruncated_fill_ids)
                    )
                    max_new_tokens = admission.max_new_tokens
                    if admission.is_chunked and not is_chunked:
                        max_new_tokens = self.estimator.admitted_decode(req)
                    admission = msgspec.structs.replace(
                        admission,
                        prefix_len=prefix_len,
                        extend_len=extend_len,
                        max_new_tokens=max_new_tokens,
                        is_chunked=is_chunked,
                        replay_len=prefill_replay_len(req, prefix_len),
                    )
                elif req.host_loaded_length < promised_host_hit:
                    # No FULL was loaded; recomputation may no longer fit.
                    admission = self._select_prefill_admission(
                        req,
                        block=block,
                        total_tokens=total_tokens,
                        state_slots=state_slots,
                        host_hit_length=0,
                        window_host_hit_lengths={},
                        truncation_align_size=truncation_align_size,
                        has_chunked_req=has_chunked_req,
                    )
                    if isinstance(admission, AddReqResult):
                        return _REJECTED[admission]
                    if not self._realize_prefill_kv(admission.extend_len):
                        self._defer_staged_for_capacity_if_idle(req, pool="prefill_kv")
                        return _REJECTED[AddReqResult.NO_TOKEN]
                req.prefix_len += req.host_loaded_length
                if self.tree_cache.load_back_is_cache_owned():
                    req.kv.protect_prefix(req.prefix_len)
                # The transfer may have bound a slot, exposed additional FULL
                # or changed the placement of the remaining write.
                admission = msgspec.structs.replace(
                    admission,
                    cost=self._price_prefill(
                        req,
                        prefix_len=admission.prefix_len,
                        extend_len=admission.extend_len,
                        max_new_tokens=admission.max_new_tokens,
                        state_slots=state_slots,
                        chunk_limit=admission.chunk_limit,
                        is_chunked=admission.is_chunked,
                        commit_unfinished=admission.is_chunked and admission.branch_cut,
                    ),
                )

            if not self._kv_shard_reserve_scratch(
                prefix_len=admission.prefix_len, extend_len=admission.extend_len
            ):
                return _REJECTED[AddReqResult.OTHER]

            self._commit_prefill_admission(req, admission)

        if match is not None:
            match.keep()
        return _ADMITTED[self.budget_state()]

    def _prefill_charge(
        self, req: Req, input_tokens: int, output_tokens: int
    ) -> tuple[int, int]:
        """The total tokens and state slots `add_one_req` prices ``req`` at."""
        # Reserve page_size for page-alignment overhead: the paged allocator may
        # consume one extra page per request (see alloc_extend), which
        # _update_prefill_budget also deducts.
        total_tokens = (
            input_tokens
            - req.prefix_len
            + output_tokens
            + self.per_req_token_overhead
            + self.memory_budget.request_slot_reserve(req)
        )
        # Reserve request and load-back state slots before init_load_back binds
        # the request slot. Once loaded, only unallocated state remains pending.
        return total_tokens, self.memory_budget.state_slots_with_load_back(req)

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
        block: Optional[BlockConstraint] = None,
    ) -> _PrefillAdmission | AddReqResult:
        """Select a prefill shape without allocating or publishing cached KV."""
        prefix_len = req.prefix_len + host_hit_length
        extend_len = len(req.full_untruncated_fill_ids) - prefix_len
        input_tokens = self.ceil_paged_tokens(extend_len)
        # Whether the request fits whole. Against the raw length under
        # exact-chunk-fill, so a request whose ceiled length would spill is
        # not needlessly split into a second chunk.
        chunk_fit_tokens = extend_len if self.cuts.exact_fill else input_tokens
        replay_len = prefill_replay_len(req, prefix_len)
        chunk_limit = self.rem_chunk_tokens
        if block is not None and block.end is not None:
            # A bounded input can split even when ordinary chunking is off.
            chunk_limit = (
                self.rem_block_tokens
                if chunk_limit is None
                else min(chunk_limit, self.rem_block_tokens)
            )
        if chunk_limit is not None and replay_len:
            # The replay rows share the chunk with the extend.
            chunk_limit -= replay_len
            if chunk_limit <= 0:
                return AddReqResult.OTHER
        has_chunked_req = has_chunked_req or self.new_chunked_req is not None
        branch_cut = None
        if not has_chunked_req:
            branch_cut = self.cuts.preferred_cut(
                req,
                prefix_len=prefix_len,
                remaining=extend_len,
                limit=chunk_limit,
                alignment=math.lcm(self.page_size, truncation_align_size or 1),
            )
            chunk_limit = branch_cut or chunk_limit
        can_admit, chunk_tokens_limit = self._check_prefill_budget(
            req,
            prefix_len=prefix_len,
            block=block,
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
            not self.has_chunk_budget
            and self.can_run_list
            and input_tokens >= self.rem_input_tokens
        ):
            req.time_stats.record_admission_wait(
                "prefill_input_budget",
                input_tokens=input_tokens,
                remaining_input_tokens=self.rem_input_tokens,
                selected_requests=len(self.can_run_list),
            )
            return AddReqResult.OTHER

        is_chunked = False
        tile_tokens = input_tokens
        if block is not None:
            assert truncation_align_size is None, (
                "Block boundaries do not support an additional truncation alignment"
            )
            remaining = self.rem_block_tokens
            if block.end is not None and chunk_tokens_limit is not None:
                remaining = min(remaining, chunk_tokens_limit)
            extend_len = block.length(prefix_len=prefix_len, remaining=remaining)
            if extend_len <= 0:
                return AddReqResult.OTHER
            if block.end is None and not self.memory_budget.can_fit_block(
                req, width=extend_len
            ):
                return AddReqResult.OTHER
            max_new_tokens = 0
        elif chunk_tokens_limit is not None and chunk_fit_tokens > chunk_tokens_limit:
            if has_chunked_req:
                # Only one unfinished chunked request can be tracked; a
                # continuation cut short by memory or a branch cut, or
                # skipped, leaves chunk budget to spare.
                return AddReqResult.OTHER
            extend_len = self.cuts.first_length(
                req,
                prefix_len=prefix_len,
                limit=chunk_tokens_limit,
                alignment=truncation_align_size,
            )
            if not extend_len:
                return AddReqResult.OTHER
            is_chunked = True
            max_new_tokens = 0
            tile_tokens = extend_len
        else:
            max_new_tokens = self.estimator.admitted_decode(req)

        cost = self._price_prefill(
            req,
            prefix_len=prefix_len,
            extend_len=extend_len,
            max_new_tokens=max_new_tokens,
            state_slots=state_slots,
            chunk_limit=chunk_tokens_limit,
            is_chunked=is_chunked,
            commit_unfinished=is_chunked and branch_cut is not None,
            host_hit_tokens=host_hit_length,
            window_host_hit_lengths=window_host_hit_lengths,
        )
        if (
            block is None
            and self.memory_budget.requires_final_shape_check
            and not self.memory_budget.can_allocate_prefill(cost)
        ):
            return AddReqResult.NO_TOKEN

        if (verdict := self._check_prefill_tile_budget(tile_tokens)) is not None:
            return verdict

        return _PrefillAdmission(
            cost=cost,
            prefix_len=prefix_len,
            extend_len=extend_len,
            max_new_tokens=max_new_tokens,
            is_chunked=is_chunked,
            replay_len=replay_len,
            chunk_limit=chunk_tokens_limit,
            branch_cut=branch_cut is not None,
        )

    def _commit_prefill_admission(self, req: Req, admission: _PrefillAdmission) -> None:
        assert req.prefix_len == admission.prefix_len
        req.extend_end = admission.prefix_len + admission.extend_len
        req.lock = self.tree_cache.lock(req.last_node)
        self._admit(req)
        if admission.is_chunked:
            self.new_chunked_req = req
        self._update_prefill_budget(
            admission.prefix_len,
            admission.extend_len,
            admission.cost,
            req.retracted_stain,
            replay_len=admission.replay_len,
        )
        self._account_prefill_cache_admission(req, admission.prefix_len)

    def preempt_to_schedule(self, req: Req, request_retirer: RequestRetirer) -> bool:
        """Commit preemption only if eligible requests can free enough space."""
        # The prefix has not been matched yet. Use the whole request as an
        # upper bound before evicting a decode request for this candidate.
        if not self.mm_patches_fit(req):
            return False
        if self.chunked_req_waits:
            # The pass admits no one while the unfinished chunked request
            # waits, so a preempted request would gain the new one nothing.
            return False
        # Iterate running requests to find preemptible requests
        priority_sign = 1 if get_schedule().schedule_low_priority_values_first else -1

        # Finished requests can still be in the batch after their KV was freed.
        valid_running_reqs = (
            r
            for r in self.running_batch.reqs
            if r not in self.preempt_list
            and not r.finished()
            and r.beam_group is None
            and r.reprefill_action() is not RetractionAction.ABORT
        )

        sorted_valid_running_reqs = sorted(
            valid_running_reqs,
            key=lambda x: (
                x.priority * (-priority_sign),
                -x.time_stats.wait_queue_entry_time,
            ),
        )

        preemptible_reqs = []
        preemptible_tokens = []
        min_tokens_to_remove = (
            len(req.full_untruncated_fill_ids)
            - req.prefix_len
            + self.estimator.admitted_decode(req)
            - self.memory_budget.remaining_for_preemption(req)
        )
        for running_req in sorted_valid_running_reqs:
            # Priority difference needs to meet the threshold to be preemptible.
            priority_diff = (req.priority - running_req.priority) * (-priority_sign)

            if priority_diff > self.priority_scheduling_preemption_threshold:
                victim_tokens = self.estimator.running_decode(running_req)
                preemptible_reqs.append(running_req)
                preemptible_tokens.append(victim_tokens)
                min_tokens_to_remove -= victim_tokens
                if min_tokens_to_remove <= 0:
                    break
            else:
                break

        # Check max token count limit can be met
        if len(preemptible_reqs) == 0 or min_tokens_to_remove > 0:
            return False

        # Release budget headroom before retract_victim resets KV cursors.
        self.memory_budget.release_running_requests(
            preemptible_reqs, max_new_tokens=preemptible_tokens
        )
        preemptible_reqs = set(preemptible_reqs)
        keep_indices = []
        refused = []
        release_counter = 0
        for i, running_req in enumerate(self.running_batch.reqs):
            if running_req in preemptible_reqs:
                release_counter += 1
                if retract_victim(
                    running_req,
                    request_retirer=request_retirer,
                    evict_for_req_count=len(self.running_batch.reqs) - release_counter,
                ):
                    self.preempt_list.append(running_req)
                else:
                    refused.append(running_req)
            else:
                keep_indices.append(i)
        self.running_batch.filter_batch(keep_indices=keep_indices)
        self._running_decode_tokens = None
        for victim in refused:
            request_retirer.abort_retracted(victim, reason=victim.to_finish)
        return True
