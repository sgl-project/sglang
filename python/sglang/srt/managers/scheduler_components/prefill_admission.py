from __future__ import annotations

import logging
import math

from sglang.srt.environ import envs
from sglang.srt.layers.cp.base import get_cp_strategy, is_cp_sharded_padded
from sglang.srt.layers.cp.utils import (
    get_cp_sharded_padded_allocation_tokens,
)
from sglang.srt.managers.prefill_delayer import PrefillDelayerSinglePassExecutor
from sglang.srt.runtime_context import (
    get_context,
    get_exec,
    get_memory,
    get_parallel,
    get_schedule,
    mamba_cache_chunk_size,
    mamba_checkpoint_grid,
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
from dataclasses import dataclass
from enum import Enum, auto
from functools import lru_cache
from typing import (
    TYPE_CHECKING,
    Dict,
    List,
    Mapping,
    Optional,
    Union,
)

from sglang.srt.beam_search.batch_tail import beam_decode_budget
from sglang.srt.dllm.config import DllmConfig
from sglang.srt.managers.req import Req
from sglang.srt.managers.schedule_batch import (
    ScheduleBatch,
    split_cached_prefix_by_tier,
)
from sglang.srt.mem_cache.allocation import retire_window
from sglang.srt.mem_cache.allocator.page_interleave import page_interleave_shard_size
from sglang.srt.mem_cache.base_prefix_cache import (
    BasePrefixCache,
    InitLoadBackParams,
)
from sglang.srt.mem_cache.capacity import capacity_decision, create_prefill_budget
from sglang.srt.mem_cache.radix_cache import TreeNode
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.model_executor import encoder_swa_replay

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
        self._chunked_req_held: bool = False
        self._held_chunked_req: Optional[Req] = None
        self._held_chunked_min_len: int = 0
        self._held_chunked_unfinished_paged: int = 0
        self._chunked_req_hold_release = None
        self._chunked_req_delayer_negotiated: bool = False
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
        self.prefill_delayer_single_pass = prefill_delayer_single_pass
        self.max_prefill_bs = max_prefill_bs
        # Snapshot of scheduler waiting_queue length at the start of this
        # prefill pass. Used by PrefillDelayer's queue-based trigger.
        self.waiting_queue_len = waiting_queue_len

    def _admitted_extend_lens(self) -> List[int]:
        lens = [req.extend_len for req in self.can_run_list]
        if self._chunked_req_held:
            lens.append(self._held_chunked_min_len)
        return lens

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

        if not self.can_run_list and not self._chunked_req_held:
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
                self.tree_cache.linker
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

    def _min_continuation_progress(self, remaining: int) -> int:
        """Minimum tokens a continuing chunked request must be able to advance
        while higher-priority waiting requests are admitted ahead of it."""
        floor = self.logical_page_size
        if self.strict_chunk_grid or self.windows_retire_behind_checkpoints:
            floor = max(floor, self.mamba_chunk_grid)
        if self.kv_shard_granule:
            floor = max(floor, self.kv_shard_granule)
        return min(remaining, floor)

    def _negotiate_chunked_delayer(self) -> None:
        # A mid-chunk rank prefills this pass regardless of the delayer
        # verdict, so report prefillable=True once and ignore the result.
        if (
            self.prefill_delayer_single_pass is not None
            and not self._chunked_req_delayer_negotiated
        ):
            self.prefill_delayer_single_pass.negotiate_should_allow_prefill(
                local_prefillable=True,
                running_batch=self.running_batch.batch_size(),
                max_prefill_bs=self.max_prefill_bs,
                max_running_requests=self.max_running_requests,
                waiting_queue_len=self.waiting_queue_len,
            )
            self._chunked_req_delayer_negotiated = True

    def hold_chunked_req(self, req: Req) -> bool:
        """Reserve ``req``'s remaining KV memory and minimum progress floor so
        higher-priority waiting requests can be admitted before sizing ``req``.

        Returns True when the hold is active (caller must call
        ``release_chunked_req_hold`` before ``add_chunked_req(req)``). Returns
        False when there is no room to admit anything ahead of ``req`` or when
        ``req`` cannot fit its minimum progress now (caller runs
        ``add_chunked_req(req)`` directly).
        """
        if self.dllm_config is not None or self.rem_chunk_tokens is None:
            return False
        rem_tokens = self.memory_budget.available_chunk_tokens(self.rem_chunk_tokens)
        if rem_tokens is None:
            return False
        cand_extend_input_len = len(req.full_untruncated_fill_ids) - req.prefix_len
        if cand_extend_input_len <= 0:
            return False
        min_chunk = self._min_continuation_progress(cand_extend_input_len)
        min_charge = (
            min_chunk if self.exact_chunk_fill else self.ceil_paged_tokens(min_chunk)
        )
        if (
            min_chunk <= 0
            or self.rem_chunk_tokens <= min_charge
            or self.rem_input_tokens <= min_charge
        ):
            return False
        uncapped_limit = self.grid_continuation_limit(rem_tokens, cand_extend_input_len)
        min_limit = self.grid_continuation_limit(
            min(rem_tokens, min_chunk), cand_extend_input_len
        )
        fit = self.memory_budget.fit_chunk(
            req,
            state_slots=self._state_slots_for_req(req),
            extend_input_len=cand_extend_input_len,
            max_new_tokens=self._swa_new_tokens(req),
            chunk_limit=min_limit,
            chunk_align=self.mamba_chunk_grid if self.mamba_chunk_grid > 1 else None,
        )
        if fit is None:
            return False
        held_len = self.floor_chunked_tokens(
            min(cand_extend_input_len, fit), cand_extend_input_len
        )
        if held_len <= 0:
            return False
        truncated = cand_extend_input_len > held_len
        request_slot_reserve = self._request_slot_reserve_for_req(
            req, extend_input_len=held_len
        )
        if request_slot_reserve and not self.memory_budget.can_allocate_prefill(
            state_slots=self._state_slots_for_req(req),
            request_rows=self._request_rows_for_req(req),
            paged_input=(
                self.ceil_paged_tokens(held_len)
                + self.per_req_token_overhead
                + request_slot_reserve
            ),
            extend_input_len=held_len,
            max_new_tokens=self._swa_new_tokens(req) if not truncated else 0,
            chunk_limit=self.rem_chunk_tokens,
            admitted_chunk_limit=uncapped_limit,
            cached_tokens=req.prefix_len,
        ):
            return False
        scratch_before = (self.kv_shard_block_bound_pages, self.kv_shard_chunk_pages)
        if not self._kv_shard_reserve_scratch(
            prefix_len=req.prefix_len, extend_len=held_len
        ):
            return False
        scratch_after = (self.kv_shard_block_bound_pages, self.kv_shard_chunk_pages)

        self._negotiate_chunked_delayer()
        held_charge = (
            held_len if self.exact_chunk_fill else self.ceil_paged_tokens(held_len)
        )
        if is_cp_sharded_padded():
            mem_extend_len = get_cp_sharded_padded_allocation_tokens(
                held_len, prefix_tokens=req.prefix_len
            )
        else:
            mem_extend_len = self.ceil_paged_tokens(held_len)
        decode_budget = beam_decode_budget(
            req, min(req.sampling_params.max_new_tokens, CLIP_MAX_NEW_TOKENS)
        )
        release_mem = self.memory_budget.hold_reserve(
            mem_extend_len,
            0 if truncated else decode_budget,
            extra_tokens=(
                request_slot_reserve
                + self.per_req_token_overhead
                - self.logical_page_size
            ),
            state_slots=self._state_slots_for_req(req),
            request_rows=self._request_rows_for_req(req),
            chunk_limit=self.rem_chunk_tokens,
            is_chunked_continuation=True,
            unfinished_input_len=cand_extend_input_len - held_len,
            deferred_max_new_tokens=decode_budget if truncated else 0,
            admitted_chunk_limit=uncapped_limit,
            cached_tokens=req.prefix_len,
            commit_unfinished=truncated,
        )
        self.rem_input_tokens -= held_charge
        self.rem_chunk_tokens -= held_charge
        self._chunked_req_held = True
        self._held_chunked_req = req
        self._held_chunked_min_len = held_len
        self._held_chunked_unfinished_paged = (
            max(
                0,
                self.ceil_paged_tokens(len(req.full_untruncated_fill_ids))
                - self.ceil_paged_tokens(req.prefix_len + held_len),
            )
            if truncated and not self.is_hybrid_swa
            else 0
        )

        def _release() -> None:
            release_mem()
            self.rem_input_tokens += held_charge
            self.rem_chunk_tokens += held_charge
            self.kv_shard_block_bound_pages -= scratch_after[0] - scratch_before[0]
            self.kv_shard_chunk_pages -= scratch_after[1] - scratch_before[1]
            self._chunked_req_held = False
            self._held_chunked_req = None
            self._held_chunked_min_len = 0
            self._held_chunked_unfinished_paged = 0

        self._chunked_req_hold_release = _release
        return True

    def release_chunked_req_hold(self) -> None:
        """Release the temporary continuation hold before committing ``add_chunked_req``."""
        release = self._chunked_req_hold_release
        if release is not None:
            self._chunked_req_hold_release = None
            release()

    @capacity_decision
    def add_chunked_req(self, req: Req, *, commit_unfinished: bool = False):
        """Add the unfinished chunked request's next chunk; returns it while it is
        unfinished. Returned but not added, it waits and closes this pass."""
        result = self._add_chunked_req(req, commit_unfinished=commit_unfinished)
        if result is req and not any(r is req for r in self.can_run_list):
            self.chunked_req_waits = True
        return result

    def _add_chunked_req(self, req: Req, *, commit_unfinished: bool = False):
        if self.dllm_config is not None:
            _rem_tokens = self._get_dllm_remain_tokens(req)
        else:
            _rem_tokens = self.memory_budget.available_chunk_tokens(
                self.rem_chunk_tokens
            )
            if _rem_tokens is None:
                return req
            if self.kv_shard_scratch_spec is not None:
                scratch_rem = (
                    self.kv_shard_scratch_spec.chunk_tokens // self.kv_shard_granule
                    - self.kv_shard_chunk_pages
                ) * self.kv_shard_granule
                _rem_tokens = min(_rem_tokens, scratch_rem)
                if _rem_tokens <= 0:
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
                    return req
                # Otherwise the chunk itself is shorter than one aligned step;
                # take it unaligned to make progress.

        self._negotiate_chunked_delayer()

        cand_extend_input_len = len(req.full_untruncated_fill_ids) - req.prefix_len
        _rem_tokens = self.grid_continuation_limit(_rem_tokens, cand_extend_input_len)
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
            return req
        new_len = self.floor_chunked_tokens(
            min(cand_extend_input_len, _rem_tokens), cand_extend_input_len
        )
        if _IS_HIP and PREFILL_TILE_BUDGET > 0 and self.can_run_list:
            # Cap the chunk so the combined batch with ahead waiters stays in budget.
            other_lens = self._admitted_extend_lens()
            metric_key = self._tile_admission_metric_key()
            align = (
                math.lcm(self.page_size, self.mamba_chunk_grid)
                if self.mamba_chunk_grid > 1
                else self.page_size
            )
            min_len = self._min_continuation_progress(cand_extend_input_len)
            while new_len > min_len:
                metrics = estimate_prefill_extend_tile_metrics(
                    [*other_lens, int(new_len)],
                    block_m=self.prefill_tile_block_m,
                )
                if int(metrics.get(metric_key) or 0) <= PREFILL_TILE_BUDGET:
                    break
                new_len = max(min_len, (new_len - 1) // align * align)
        truncated = cand_extend_input_len > new_len
        if new_len <= 0:
            # No progress this pass: wait rather than run an empty chunk.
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
            return req
        # The continuing chunk must fit. Keep reservation outside assert for -O.
        reserved = self._kv_shard_reserve_scratch(
            prefix_len=req.prefix_len, extend_len=new_len
        )
        if not reserved:
            raise RuntimeError("chunked request exceeds the sharded assembly scratch")
        req.extend_end = req.prefix_len + new_len
        self.can_run_list.insert(0, req)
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
            commit_unfinished=truncated and commit_unfinished,
        )

        # Return if chunked prefill not finished
        return req if truncated else None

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
        self,
        req: Req,
        truncation_align_size: Optional[int] = None,
        *,
        has_chunked_req: bool = False,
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
            has_chunked_req
            and self.dllm_config is None
            and chunk_limit is not None
            and cand_extend_input_len > chunk_limit
        ):
            # Only one unfinished chunked request can be tracked per pass.
            return AddReqResult.OTHER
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
            if self._held_chunked_req is not None:
                add_req_state(self._held_chunked_req)
            for r in self.can_run_list:
                add_req_state(r)
            self.req_states.sort(key=lambda x: x[0])
        else:
            add_req_state(req, insert_sort=True)

        # Window pools skip it: they admit a prompt in chunks it cannot hold whole,
        # which this check, charging the whole prompt now, would refuse forever.
        if not self.is_hybrid_swa and not self.memory_budget.ignore_eos_decode_fits(
            self.req_states,
            paged_input=paged_input + self._held_chunked_unfinished_paged,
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
        return (
            bool(self.can_run_list)
            or self._chunked_req_held
            or not self.running_batch.is_empty()
        )

    @capacity_decision
    def add_one_req(
        self, req: Req, has_chunked_req: bool, truncation_align_size: Optional[int]
    ):
        if (x := self.prefill_max_requests) is not None and (
            len(self.can_run_list) + int(self._chunked_req_held) >= x
        ):
            return AddReqResult.OTHER

        if self.chunked_req_waits:
            return AddReqResult.NO_TOKEN

        if req.sampling_params.ignore_eos and self.tree_cache.disable:
            return self.add_one_req_ignore_eos(
                req, truncation_align_size, has_chunked_req=has_chunked_req
            )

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
            committed = False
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

            try:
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
                                extend_len,
                                len(req.full_untruncated_fill_ids) - prefix_len,
                            )
                        is_chunked = admission.is_chunked and (
                            prefix_len + extend_len < len(req.full_untruncated_fill_ids)
                        )
                        max_new_tokens = admission.max_new_tokens
                        if admission.is_chunked and not is_chunked:
                            max_new_tokens = min(
                                req.sampling_params.max_new_tokens,
                                CLIP_MAX_NEW_TOKENS,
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
                    self.kv_shard_block_bound_pages, self.kv_shard_chunk_pages = (
                        scratch_mark
                    )
                    if not self._kv_shard_reserve_scratch(
                        prefix_len=admission.prefix_len,
                        extend_len=admission.extend_len,
                    ):
                        return AddReqResult.OTHER

                self._commit_prefill_admission(req, admission, state_slots)
                committed = True
            finally:
                if not committed and scratch_mark is not None:
                    self.kv_shard_block_bound_pages, self.kv_shard_chunk_pages = (
                        scratch_mark
                    )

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
        if self.chunked_req_waits:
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
        # We must skip them here to avoid a double-free on retract.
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
                request_retirer.retract(
                    running_req,
                    evict_for_req_count=len(self.running_batch.reqs) - release_counter,
                    offload_kv=True,
                )
            else:
                keep_indices.append(i)
        self.running_batch.filter_batch(keep_indices=keep_indices)
        self.preempt_list.extend(preemptible_reqs)
        return True
