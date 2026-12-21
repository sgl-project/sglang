from __future__ import annotations

import bisect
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

from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import dataclass
from enum import Enum, auto
from functools import lru_cache
from typing import (
    TYPE_CHECKING,
    Callable,
    Collection,
    Dict,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Union,
)

import msgspec

from sglang.srt.beam_search.batch_tail import beam_decode_budget
from sglang.srt.dllm.config import DllmConfig
from sglang.srt.managers.req import Req, RetractionAction
from sglang.srt.managers.schedule_batch import (
    ScheduleBatch,
    retract_victim,
    split_cached_prefix_by_tier,
)
from sglang.srt.mem_cache.allocation import retire_window
from sglang.srt.mem_cache.allocator.page_interleave import page_interleave_shard_size
from sglang.srt.mem_cache.base_prefix_cache import (
    BasePrefixCache,
    InitLoadBackParams,
)
from sglang.srt.mem_cache.capacity import capacity_decision, create_prefill_budget
from sglang.srt.mem_cache.prefill_budget import (
    DecodeProjection,
    DecodingRequest,
    RunningRelease,
)
from sglang.srt.mem_cache.radix_cache import TreeNode
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.model_executor import encoder_swa_replay
from sglang.srt.observability.req_time_stats import RequestStage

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
    branch_cut: bool = False


class _PrefillPlan(msgspec.Struct, frozen=True):
    """A prefill `add_one_req` would run: the selected shape and what it is
    charged."""

    total_tokens: int
    state_slots: int
    admission: _PrefillAdmission


class _Refused(msgspec.Struct, frozen=True):
    """Why admission refused a request. ``staged_pool`` names the pool that
    was short, for a request whose staged prefetch counts its refusals
    (`_defer_staged`); None when the refusal is not about memory."""

    result: AddReqResult
    staged_pool: Optional[str] = None


def preemptible(running_req: Req) -> bool:
    """Whether preempting the running ``running_req`` frees its row and lets
    it resume, which a victim of a request that outranks it needs."""
    # NOTE: A request finishes in two phases:
    #   1. In process_batch_result_decode, it is marked finished_reason
    #      but stays in the running batch for one more step.
    #   2. In update_running_batch (next step), it is removed from the batch.
    # A phase-1 request is still listed here, but its KV is already
    # freed: releasing it again would free it twice, so skip it.
    return (
        not running_req.finished()
        and running_req.beam_group is None
        # The session keeps a preempted turn's row and KV, so it frees no row.
        and not (running_req.session is not None and running_req.session.streaming)
        and running_req.reprefill_action() is not RetractionAction.ABORT
    )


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
        can_requeue: Optional[Callable[[Sequence[Req], Sequence[Req]], bool]] = None,
    ):
        self.page_size = page_size
        self.mamba_chunk_grid = mamba_prefill_chunk_grid(tree_cache)
        self.mamba_branch_checkpoint_grid = (
            mamba_checkpoint_grid(tree_cache.page_size)
            if get_context().is_config_namespace_published("exec")
            and get_exec().mamba.enable_mamba_extra_buffer
            and tree_cache.supports_mamba()
            and not tree_cache.disable
            else 0
        )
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
        # Whether the waiting queue takes back preempted requests (first
        # argument) once the admitted ones (second) leave it; None: no limit.
        self.can_requeue = can_requeue
        self.new_token_ratio = new_token_ratio
        self.rem_input_tokens = rem_input_tokens - num_mixed_decode_tokens
        self.rem_chunk_tokens = rem_chunk_tokens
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

        if self.has_chunk_budget:
            self.rem_chunk_tokens -= num_mixed_decode_tokens
        self.memory_budget = create_prefill_budget(
            token_to_kv_pool_allocator,
            tree_cache,
            num_mixed_decode_tokens=num_mixed_decode_tokens,
        )

        self.can_run_list: List[Req] = []
        # The requests holding this pass's budget: those it runs and a skipped
        # chunked request.
        self.counted_reqs: List[Req] = []
        self.preempt_list = []
        # Preempted requests whose release found no way to resume them; the
        # scheduler aborts them instead of requeueing them.
        self.preempt_aborted: List[Req] = []
        # The running requests a release check credits (`_as_if_released`).
        self._leaving: Collection[Req] = ()
        # What the running decodes of `_leaving` add to `_decode_bound`, when
        # the caller keeps it up to date; None: read the running batch again.
        self._leaving_decode_tokens: Optional[float] = None
        # Admission leaves the decode projection out, which only adds limits.
        self._skip_decode_projection = False
        # The request preemption released memory for: admitted in this pass
        # even when its host hit does not load back (`add_one_req`).
        self._preempted_for: Optional[Req] = None
        # The request whose plans admission approved before `add_one_req`, after
        # a release or none: with the host hit loaded, and recomputed (None
        # without a host hit, or without a release).
        self._planned_for: Optional[Req] = None
        self._approved_plan = None
        self._approved_recompute_plan = None
        # `_decode_bound`'s share of the running batch, read once a pass.
        self._running_decode_tokens: Optional[float] = None
        self._decode_headroom = max(1.0, envs.SGLANG_DECODE_PROJECTION_HEADROOM.get())
        self.new_chunked_req = None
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
            # Estimate the offset in the remaining token space
            running_new_tokens = [
                self._get_running_request_total_token_offset(r)
                for r in running_batch.reqs
            ]
            self.memory_budget.reserve_running(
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
        return [req.extend_len for req in self.can_run_list]

    def _tile_admission_metric_key(self) -> str:
        return f"{PREFILL_TILE_BUDGET_MODE}_q_tiles_per_head"

    def _candidate_tile_metrics(self, candidate_extend_len: int) -> Dict[str, object]:
        return estimate_prefill_extend_tile_metrics(
            [*self._admitted_extend_lens(), int(candidate_extend_len)],
            block_m=self.prefill_tile_block_m,
        )

    def _tile_budget_applies(self) -> bool:
        # AMD-only: leave non-AMD scheduler admission unchanged even if the env
        # budget is set.
        return _IS_HIP and PREFILL_TILE_BUDGET > 0 and bool(self.can_run_list)

    def _check_prefill_tile_budget(
        self, candidate_extend_len: int
    ) -> Optional[AddReqResult]:
        if not self._tile_budget_applies():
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

    def _admitted_decode_tokens(self, req: Req) -> int:
        """The decode the total budget charges a request admitted whole, or a
        chunked one once its rest is committed: clipped, or a beam group's
        slots."""
        return beam_decode_budget(
            req, min(req.sampling_params.max_new_tokens, CLIP_MAX_NEW_TOKENS)
        )

    def _admit(self, req: Req) -> None:
        self.can_run_list.append(req)
        self.counted_reqs.append(req)

    @property
    def rem_total_tokens(self):
        return self.memory_budget.remaining_total

    @property
    def cur_rem_tokens(self):
        return self.memory_budget.remaining_current

    def _credited_window_tokens(
        self, req: Req, prefix_len: int
    ) -> Optional[Dict[str, int]]:
        """Of ``prefix_len``, the window rows a request holds already, by
        window; None for all of them. A streaming turn whose checkpoints stay
        in the session holds only its record's rows past each window's cursor:
        the session's tree lock stays where it is."""
        session = getattr(self.tree_cache, "session", None)
        windows = getattr(self.memory_budget, "windows", ())
        if (
            not windows
            or session is None
            or session.borrowed_slot(req) is None
            or session.checkpoints_into_tree(req)
        ):
            return None
        kv = req.kv
        dead_lo = kv.window_dead_lo(self.memory_budget.page_size)
        return {
            name: max(0, prefix_len - max(dead_lo, kv.get_evicted_seqlen(name)))
            for name, _ in windows
        }

    def _swa_new_tokens(self, req: Req) -> int:
        """Tokens a request may still decode, for SWA headroom sizing.
        Remaining, then clipped: clip-then-subtract would zero out a request
        that has already generated >= CLIP tokens but still has a long decode
        ahead, under-reserving its window."""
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
        whole-request budget may admit at a smaller limit than ``chunk_limit``.
        A request of an exact length (`_exact_length`) on a budget that
        `projects_decodes` runs the exact decodes to their ends, fewest left
        first, instead of charging them all at once."""

        def check(decode_projection):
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
                decode_projection=decode_projection,
                credited_window_tokens=self._credited_window_tokens(
                    req, len(req.full_untruncated_fill_ids) - extend_input_len
                ),
            )

        if self._skip_decode_projection or not (
            self._exact_length(req) and self.memory_budget.projects_decodes
        ):
            return check(None)
        # Charging every decode at once bounds the projection's peak from above:
        # what the bound admits, the projection admits at the same limit.
        admitted, limit = check(self._decode_bound(req))
        return (admitted, limit) if admitted else check(self._decode_projection(req))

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
            # A continuation still gets one unit: see `_fit_next_chunk` and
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
            if self.has_chunk_budget and self.rem_chunk_tokens <= 0:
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
        credited_window_tokens: Optional[Dict[str, int]] = None,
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
        extend_input_len = self._storage_tokens(
            raw_extend_input_len, prefix_tokens=prefix_len
        )

        if not reuses_kv or self.memory_budget.prices_by_demand:
            self.memory_budget.reserve(
                0 if reuses_kv else extend_input_len,
                max_new_tokens,
                # reserve() already charges one page, add the remaining shard pages.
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
                credited_window_tokens=credited_window_tokens,
                commit_unfinished=commit_unfinished,
                raw_extend_input_len=0 if reuses_kv else raw_extend_input_len,
            )
        self.rem_input_tokens -= compute_charge

        if self.dllm_config is not None:
            self.rem_dllm_tokens -= compute_charge
        elif self.has_chunk_budget:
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

    def _get_dllm_remain_tokens(
        self, req: Optional[Req] = None, *, reuses_kv: bool = False
    ) -> int:
        if self.memory_budget.prices_by_demand:
            return self._get_dllm_remain_tokens_by_demand(req, reuses_kv=reuses_kv)
        if reuses_kv or not self.dllm_config.requires_separate_context_encoding:
            # A fixed-width denoise row cannot be truncated. A revisit only
            # consumes compute, even when no fresh KV pages are available.
            if self.rem_dllm_tokens < self.dllm_block_size:
                return 0
            if not reuses_kv:
                need = self.ceil_paged_tokens(self.dllm_block_size)
                if int(self.cur_rem_tokens) < need:
                    return 0
                if (
                    self.is_hybrid_swa
                    and int(self.memory_budget.remaining_window_tokens) < need
                ):
                    return 0
            return self.dllm_block_size
        _rem_tokens = min(self.rem_dllm_tokens, int(self.rem_total_tokens))
        if req is None or not req.is_dllm_prefill():
            _rem_tokens = min(_rem_tokens, self.dllm_block_size)
        if _rem_tokens <= 0:
            _rem_tokens = self.rem_dllm_tokens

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
                self.dllm_block_size
                if self.rem_dllm_tokens >= self.dllm_block_size
                else 0
            )

        return trunc_len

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
        reuses_kv = bool(req.dllm_incomplete_ids) and req.kv.holds_kv
        if (
            self.memory_budget.prices_by_demand
            and self.tree_cache.supports_swa()
            and not self.tree_cache.supports_prefix_sharing()
        ):
            # The extend retires the window rows behind its prefix before it
            # allocates (`ScheduleBatch.maybe_evict_swa`). Retire them first,
            # so the block is priced on what it holds.
            retire_window(req, req.prefix_len, self.tree_cache)
        _rem_tokens = self._get_dllm_remain_tokens(req, reuses_kv=reuses_kv)

        if _rem_tokens <= 0:
            return AddReqResult.NO_TOKEN

        # Truncate input length to available tokens and update request metadata
        cand_extend_input_len = len(req.full_untruncated_fill_ids) - req.prefix_len
        if req.dllm_incomplete_ids:
            # An overlapped mixed block may still have trailing synthetic
            # masks in fill_ids. Its retained KV covers just the current row.
            cand_extend_input_len = len(req.dllm_incomplete_ids)
        elif (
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
        self._admit(req)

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

        if (
            self.memory_budget.prices_by_demand
            or not self.dllm_config.requires_separate_context_encoding
        ):
            # Only compute stops the pass: each next request prices its own
            # demand, and a retained block takes no fresh rows.
            exhausted = self.rem_dllm_tokens <= 0
        else:
            exhausted = self._get_dllm_remain_tokens(req) <= 0
        return AddReqResult.NO_TOKEN if exhausted else AddReqResult.CONTINUE

    @property
    def has_chunk_budget(self) -> bool:
        return self.rem_chunk_tokens is not None

    def chunk_budget(self, req: Req) -> int:
        if not self.has_chunk_budget:
            # Without chunked prefill, a mamba branch cut chunks the prompt.
            return len(req.full_untruncated_fill_ids) - req.prefix_len
        return max(self.rem_chunk_tokens, 0)

    @capacity_decision
    def add_chunked_req(
        self,
        req: Req,
        chunk_tokens: int,
        truncation_align_size: Optional[int] = None,
    ):
        """Add the unfinished chunked request's next chunk; returns it while it is
        unfinished. A 0-token chunk is a skip: it runs nothing and holds its rest;
        a chunk that finds no room waits and closes this pass."""
        if chunk_tokens == 0:
            # Its rest is priced at the chunks later passes will cut it into.
            new_len, chunk_limit = 0, self.chunk_budget(req)
        else:
            fit = self._fit_next_chunk(req, chunk_tokens, truncation_align_size)
            if fit is None:
                self.chunked_req_waits = True
                return req
            new_len, chunk_limit = fit
        req.extend_end = req.prefix_len + new_len
        if new_len:
            # The continuing chunk must fit. Keep reservation outside assert for -O.
            reserved = self._kv_shard_reserve_scratch(
                prefix_len=req.prefix_len, extend_len=new_len
            )
            if not reserved:
                raise RuntimeError(
                    "chunked request exceeds the sharded assembly scratch"
                )
            self._admit(req)
        else:
            self.counted_reqs.append(req)
        rest = len(req.full_untruncated_fill_ids) - req.extend_end
        decode = self._admitted_decode_tokens(req)
        self._update_prefill_budget(
            # Existing prefix padding can supply part of this chunk's KV rows.
            req.prefix_len if is_cp_sharded_padded() else 0,
            new_len,
            0 if rest else decode,
            req.retracted_stain,
            state_slots=self._state_slots_for_req(req),
            request_rows=self._request_rows_for_req(req),
            request_slot_reserve=self._request_slot_reserve_for_req(
                req, extend_input_len=new_len
            ),
            is_chunked_continuation=True,
            # Its window rows behind the chunk are held, as its shape check
            # credits them.
            cached_tokens=req.prefix_len,
            credited_window_tokens=self._credited_window_tokens(req, req.prefix_len),
            unfinished_input_len=rest,
            deferred_max_new_tokens=decode if rest else 0,
            admitted_chunk_limit=chunk_limit,
            # Requests admitted after it must stay off the KV its rest needs.
            commit_unfinished=rest > 0,
        )
        return req if rest else None

    def _fit_next_chunk(
        self, req: Req, chunk_tokens: int, truncation_align_size: Optional[int]
    ) -> Optional[Tuple[int, int]]:
        """The next chunk's length and the limit admission chose for it; None
        when it finds no room this pass. Past the first memory check it
        negotiates the prefill delayer."""
        if self.dllm_config is not None:
            _rem_tokens = self._get_dllm_remain_tokens(req)
        else:
            _rem_tokens = self.memory_budget.available_chunk_tokens(
                self.chunk_budget(req)
            )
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
        if self.prefill_delayer_single_pass is not None:
            self.prefill_delayer_single_pass.negotiate_should_allow_prefill(
                local_prefillable=True,
                running_batch=self.running_batch.batch_size(),
                max_prefill_bs=self.max_prefill_bs,
                max_running_requests=self.max_running_requests,
                waiting_queue_len=self.waiting_queue_len,
            )

        limit = chunk_tokens
        if self.strict_chunk_grid and not self.windows_retire_behind_checkpoints:
            # A cut below the grid waits: the room kept for shorter
            # requests must leave the continuation one grid unit.
            limit = max(limit, self.mamba_chunk_grid)
        _rem_tokens = min(_rem_tokens, limit)

        cand_extend_input_len = len(req.full_untruncated_fill_ids) - req.prefix_len
        branch_cut = self._mamba_branch_cut(
            req,
            prefix_len=req.prefix_len,
            chunk_limit=_rem_tokens,
            cut_alignment=math.lcm(self.mamba_chunk_grid, truncation_align_size or 1),
        )
        _rem_tokens = self.grid_continuation_limit(
            branch_cut or _rem_tokens, cand_extend_input_len
        )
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
            return None
        truncated = cand_extend_input_len > _rem_tokens
        new_len = self.floor_chunked_tokens(
            min(cand_extend_input_len, _rem_tokens), cand_extend_input_len
        )
        if new_len <= 0:
            # No progress this pass: wait rather than run an empty chunk.
            return None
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
            credited_window_tokens=self._credited_window_tokens(req, req.prefix_len),
        ):
            return None
        return new_len, _rem_tokens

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
        if self._leaving_decode_tokens is not None:
            running_tokens = self._all_running_decode_tokens() - (
                self._leaving_decode_tokens
            )
        else:
            running_tokens = self._running_decode_tokens
            if running_tokens is None or self._leaving:
                running = self._running_reqs()
                running_tokens = self._decode_tokens_of(running)
                if not self._leaving:
                    self._running_decode_tokens = running_tokens
        admitted = [*self.counted_reqs, req]
        return DecodeProjection.at_once(
            running_tokens
            + self._exact_tokens(admitted)
            + self._estimated_tokens(admitted, running=False),
            paged_input=self._paged_input(req),
            reserve_tokens=IGNORE_EOS_RESERVE_TOKENS,
            headroom=self._decode_headroom,
        )

    def _decode_tokens_of(self, running: List[Req]) -> float:
        return self._exact_tokens(running) + self._estimated_tokens(
            running, running=True
        )

    def _all_running_decode_tokens(self) -> float:
        """What the running batch decodes, none of it leaving."""
        if self._running_decode_tokens is None:
            self._running_decode_tokens = self._decode_tokens_of(
                self._running_reqs(leaving=())
            )
        return self._running_decode_tokens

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
            + self._request_slot_reserve_for_req(req)
            + rests
        )

    def _storage_tokens(self, tokens: int, *, prefix_tokens: int) -> int:
        if is_cp_sharded_padded():
            # One physical page on each rank reserves a complete logical group.
            return get_cp_sharded_padded_allocation_tokens(
                tokens, prefix_tokens=prefix_tokens
            )
        return self.ceil_paged_tokens(tokens)

    def _running_reqs(self, *, leaving: Optional[Collection[Req]] = None) -> List[Req]:
        # A finished request still in the batch has freed its KV (see
        # `preempt_to_schedule`).
        if self.running_batch is None:
            return []
        leaving = self._leaving if leaving is None else leaving
        return [
            r for r in self.running_batch.reqs if not r.finished() and r not in leaving
        ]

    def _exact_length(self, req: Req) -> bool:
        """Whether ``req`` decodes exactly its ``max_new_tokens``, one token a
        step: a beam group's rows grow and finish as a group."""
        return req.sampling_params.ignore_eos and req.beam_group is None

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
                self._get_running_request_total_token_offset(r)
                if running
                else self._admitted_decode_tokens(r)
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

    def _prefill_delayer_allows(self, *, leaving: int = 0) -> bool:
        """Ask the prefill delayer to let this pass prefill, once ``leaving``
        running requests are preempted; its first answer holds for the pass."""
        delayer = self.prefill_delayer_single_pass
        return delayer is None or delayer.negotiate_should_allow_prefill(
            local_prefillable=True,
            running_batch=self.running_batch.batch_size() - leaving,
            max_prefill_bs=self.max_prefill_bs,
            max_running_requests=self.max_running_requests,
            waiting_queue_len=self.waiting_queue_len,
        )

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
        # Selection's pin on the prefix stays until the request is committed.
        with ExitStack() as held_locks:
            if req is self._planned_for:
                # Planning again, with whatever else a release freed, could
                # pick a larger chunk that the tile budget refuses.
                held_locks.enter_context(self._lock_node(req.last_node))
                plan = self._approved_plan
            else:
                plan = self._plan_admission(
                    req,
                    has_chunked_req=has_chunked_req,
                    truncation_align_size=truncation_align_size,
                    held_locks=held_locks,
                )
            if isinstance(plan, _Refused):
                self._defer_staged(req, plan)
                return plan.result

            # A rejected candidate must not report prefillable or queue H2D.
            if not self._prefill_delayer_allows():
                return AddReqResult.OTHER

            total_tokens, state_slots = plan.total_tokens, plan.state_slots
            admission = plan.admission
            if not self.memory_budget.prepare_state_slots(state_slots):
                return AddReqResult.NO_TOKEN

            # Reserve sharded scratch before any load-back is queued: a load
            # must be consumed by this batch, whose prefix gather waits on it.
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

            if req.needs_host_load_back():
                load_max_new = min(self._swa_new_tokens(req), admission.max_new_tokens)
                # Preemption released memory for this request after checking
                # that it fits with its host hit recomputed, and that the hit
                # is FULL tokens only (`_recomputes_without_load`): when the
                # load cannot run, it recomputes, so the release is not wasted.
                recomputes_on_failure = req is self._preempted_for
                promised_host_hit = req.host_hit_length
                loaded = None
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
                    if self.memory_budget.prepare_load_back(**load_budget):
                        with self.memory_budget.load_back_scope(**load_budget):
                            loaded = self.tree_cache.init_load_back(
                                InitLoadBackParams(
                                    best_match_node=req.best_match_node,
                                    host_hit_length=req.host_hit_length,
                                    req=req,
                                )
                            )
                    elif not recomputes_on_failure:
                        self._defer_staged_for_capacity_if_idle(
                            req, pool="load_back_budget"
                        )
                        return AddReqResult.NO_TOKEN
                if loaded is None:
                    if not recomputes_on_failure:
                        return AddReqResult.OTHER
                    loaded = (0, req.last_node)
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
                        admission.branch_cut,
                    )
                elif req.host_loaded_length < promised_host_hit:
                    # No FULL was loaded; recomputation may no longer fit.
                    if recomputes_on_failure:
                        admission = self._approved_recompute_plan.admission
                    else:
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
                    prefix_len=admission.prefix_len, extend_len=admission.extend_len
                ):
                    return AddReqResult.OTHER

            self._commit_prefill_admission(req, admission, state_slots)

        # This verdict controls the next candidate, not the committed request.
        return self.budget_state()

    @capacity_decision
    def _plan_admission(
        self,
        req: Req,
        *,
        has_chunked_req: bool,
        truncation_align_size: Optional[int],
        recompute: bool = False,
        held_locks: Optional[ExitStack] = None,
    ) -> _PrefillPlan | _Refused:
        """What `add_one_req` runs for ``req``, chosen without committing; also
        asked while preemption credits a release (`_as_if_released`). With
        ``recompute`` the host hit is left out; ``held_locks`` keeps the prefix
        pinned after return."""
        if self._at_prefill_request_limit():
            req.time_stats.record_admission_wait(
                "prefill_max_requests",
                selected_requests=len(self.can_run_list),
                max_requests=self.prefill_max_requests,
            )
            return _Refused(AddReqResult.OTHER)

        if self.chunked_req_waits:
            return _Refused(AddReqResult.NO_TOKEN)

        total_tokens, state_slots = self._prefill_charge(req)
        if not self.memory_budget.state_slots_fit(state_slots):
            return _Refused(AddReqResult.NO_TOKEN, staged_pool="mamba")

        # The temporary pin excludes this prefix from the evictable budget.
        # Selection itself neither allocates slots nor materializes host hits.
        pin = self._lock_node(req.last_node)
        if held_locks is not None:
            held_locks.enter_context(pin)
            pin = nullcontext()
        with pin:
            admission = self._select_prefill_admission(
                req,
                total_tokens=total_tokens,
                state_slots=state_slots,
                host_hit_length=0 if recompute else req.host_hit_length,
                window_host_hit_lengths=(
                    {} if recompute else req.window_host_hit_lengths
                ),
                truncation_align_size=truncation_align_size,
                has_chunked_req=has_chunked_req,
            )
        if isinstance(admission, AddReqResult):
            no_token = admission is AddReqResult.NO_TOKEN
            return _Refused(admission, "prefill_budget" if no_token else None)
        return _PrefillPlan(total_tokens, state_slots, admission)

    def _defer_staged(self, req: Req, refused: _Refused) -> None:
        """Count ``refused`` against ``req``'s staged prefetch, if any."""
        if refused.staged_pool is None:
            return
        if refused.staged_pool != "mamba":
            self._defer_staged_for_capacity_if_idle(req, pool=refused.staged_pool)
        elif (
            isinstance(self.tree_cache, UnifiedRadixCache)
            and self.tree_cache.buffer_pipeline is not None
        ):
            self.tree_cache.buffer_pipeline.defer_staged_admission(req, "mamba")

    def _at_prefill_request_limit(self) -> bool:
        limit = self.prefill_max_requests
        return limit is not None and len(self.can_run_list) >= limit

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

    def _mamba_branch_cut(
        self,
        req: Req,
        *,
        prefix_len: int,
        chunk_limit: Optional[int],
        cut_alignment: int,
    ) -> Optional[int]:
        grid = self.mamba_branch_checkpoint_grid
        if not grid:
            return None
        branch = req.mamba_branching_seqlen
        end = len(req.full_untruncated_fill_ids)
        if (
            branch is not None
            and prefix_len < branch
            and end - branch >= grid
            and (branch - prefix_len) % mamba_cache_chunk_size() == 0
            and (chunk_limit is None or end - prefix_len - chunk_limit < grid)
        ):
            # One extend tracks one state: leave the prompt-end snapshot to
            # the next chunk instead of replacing it with the branch snapshot.
            cut = -(-(branch - prefix_len) // cut_alignment) * cut_alignment
            if end - prefix_len - cut >= grid and not self._cuts_bidir_prompt(
                req, prefix_len + cut
            ):
                return cut
        return None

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
        has_chunked_req = has_chunked_req or self.new_chunked_req is not None
        branch_cut = None
        if not has_chunked_req:
            branch_cut = self._mamba_branch_cut(
                req,
                prefix_len=prefix_len,
                chunk_limit=chunk_limit,
                cut_alignment=math.lcm(self.page_size, truncation_align_size or 1),
            )
            chunk_limit = branch_cut or chunk_limit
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
                # continuation cut short by memory or a branch cut, or
                # skipped, leaves chunk budget to spare.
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
                credited_window_tokens=self._credited_window_tokens(req, prefix_len),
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
            branch_cut=branch_cut is not None,
        )

    def _commit_prefill_admission(
        self, req: Req, admission: _PrefillAdmission, state_slots: int
    ) -> None:
        assert req.prefix_len == admission.prefix_len
        req.extend_end = admission.prefix_len + admission.extend_len
        req.lock = self.tree_cache.lock(req.last_node)
        self._admit(req)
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
            credited_window_tokens=self._credited_window_tokens(
                req, admission.prefix_len
            ),
            unfinished_input_len=(
                len(req.full_untruncated_fill_ids)
                - admission.prefix_len
                - admission.extend_len
                if admission.is_chunked
                else 0
            ),
            deferred_max_new_tokens=(
                self._admitted_decode_tokens(req) if admission.is_chunked else 0
            ),
            admitted_chunk_limit=admission.chunk_limit,
            commit_unfinished=admission.is_chunked and admission.branch_cut,
        )
        self._account_prefill_cache_admission(req, admission.prefix_len)

    def preempt_to_schedule(
        self,
        req: Req,
        request_retirer: RequestRetirer,
        *,
        has_chunked_req: bool = False,
        truncation_align_size: Optional[int] = None,
        min_victims: int = 0,
    ) -> bool:
        """
        Preempt running requests to serve the new request if the priority threshold is met and releasing them makes room.
        Returns True if preemption was committed, and the new request can be scheduled.
        A demand-priced budget needs ``req`` prepared: its prefix matched and staged,
        and releases at least ``min_victims`` requests (`preempt_after_matching`).
        """
        if self.chunked_req_waits or self._at_prefill_request_limit():
            # The pass admits no one more, so a preempted request would gain
            # the new one nothing.
            return False
        candidates = self._preemption_candidates(req)
        if not candidates:
            return False
        if self.memory_budget.prices_by_demand:
            return self._preempt_by_demand(
                req,
                request_retirer,
                candidates,
                has_chunked_req=has_chunked_req,
                truncation_align_size=truncation_align_size,
                min_victims=min_victims,
            )
        victims = self._victims_by_tokens(req, candidates)
        if not victims:
            return False
        self._release_victims(victims, request_retirer)
        return True

    @property
    def preempts_by_demand(self) -> bool:
        """Whether preemption waits until the request is matched and asks
        admission about it (`preempt_after_matching`), as a demand-priced
        budget needs; a fixed pool preempts before matching, by token counts."""
        return self.memory_budget.prices_by_demand

    def preempt_before_matching(
        self, req: Req, request_retirer: RequestRetirer
    ) -> bool:
        """Whether a full batch may still admit ``req``. A fixed pool preempts
        now; a demand-priced one only checks for candidates, and preempts once
        ``req`` is prepared (`preempt_after_matching`)."""
        if self.memory_budget.prices_by_demand:
            return (
                not self.chunked_req_waits
                and not self._at_prefill_request_limit()
                and any(self._outranks(req, r) for r in self.running_batch.reqs)
            )
        return self.preempt_to_schedule(req, request_retirer)

    def preempt_after_matching(
        self,
        req: Req,
        request_retirer: RequestRetirer,
        *,
        min_victims: int,
        has_chunked_req: bool,
        truncation_align_size: Optional[int],
    ) -> bool:
        """Under a demand-priced budget, preempt for the prepared ``req`` when
        the batch is full or admission would refuse it, so this pass admits it.
        ``min_victims`` is how many running requests must leave before the
        batch has a row for ``req`` (0: it has one). False when the batch is
        full and no release admits ``req``."""
        if not self.memory_budget.prices_by_demand:
            return True
        needs_row = min_victims > 0
        plan_args = dict(
            has_chunked_req=has_chunked_req,
            truncation_align_size=truncation_align_size,
        )
        if not needs_row:
            plan = self._plan_admission(req, **plan_args)
            if not isinstance(plan, _Refused):
                # `add_one_req` commits this plan instead of planning again.
                self._planned_for, self._approved_plan = req, plan
                return True
        if self.preempt_to_schedule(
            req, request_retirer, min_victims=min_victims, **plan_args
        ):
            return True
        if needs_row:
            # `add_one_req` does not run, so count its refusal here.
            self._defer_staged_after_failed_preemption(req, **plan_args)
        return not needs_row

    def _defer_staged_after_failed_preemption(self, req: Req, **plan_args) -> None:
        """Count a state-slot refusal against ``req``'s staged prefetch, as
        `add_one_req` does, when releasing every candidate would not free it."""
        if (
            not isinstance(self.tree_cache, UnifiedRadixCache)
            or self.tree_cache.buffer_pipeline is None
        ):
            return
        with (
            self._pinned_match(req),
            self._as_if_released(self._preemption_candidates(req)),
        ):
            plan = self._plan_admission(req, **plan_args)
        if isinstance(plan, _Refused) and plan.staged_pool == "mamba":
            self._defer_staged(req, plan)

    @contextmanager
    def _as_if_released(
        self,
        leaving: Collection[Req],
        *,
        release: Optional[RunningRelease] = None,
        leaving_decode_tokens: Optional[float] = None,
    ):
        """Answer admission questions as if the running ``leaving`` requests
        were released: the budget gives back what they free and the decode
        projection drops their decodes. A caller growing ``leaving`` one at a
        time passes the totals it keeps (``release``, ``leaving_decode_tokens``)."""
        budget = self.memory_budget
        if release is None:
            release = budget.released_by(leaving)
        with budget.crediting_release(release):
            self._leaving = leaving if isinstance(leaving, set) else set(leaving)
            self._leaving_decode_tokens = leaving_decode_tokens
            try:
                yield
            finally:
                self._leaving = ()
                self._leaving_decode_tokens = None

    def _preemption_candidates(self, req: Req) -> List[Req]:
        """The running requests ``req`` outranks, the first to preempt first."""
        priority_sign = 1 if get_schedule().schedule_low_priority_values_first else -1
        return sorted(
            (r for r in self.running_batch.reqs if self._outranks(req, r)),
            key=lambda x: (
                x.priority * (-priority_sign),
                -x.time_stats.wait_queue_entry_time,
            ),
        )

    def _outranks(self, req: Req, running_req: Req) -> bool:
        """Whether ``req`` may preempt ``running_req``: by more than the
        priority threshold, and only a victim not yet released."""
        priority_sign = 1 if get_schedule().schedule_low_priority_values_first else -1
        priority_diff = (req.priority - running_req.priority) * (-priority_sign)
        return (
            priority_diff > self.priority_scheduling_preemption_threshold
            and running_req not in self.preempt_list
            and preemptible(running_req)
        )

    def _victims_by_tokens(self, req: Req, candidates: List[Req]) -> List[Req]:
        """The fewest leading ``candidates`` whose decode headroom covers what
        ``req`` lacks in the remaining token count; empty when all do not."""
        min_tokens_to_remove = (
            len(req.full_untruncated_fill_ids)
            - req.prefix_len
            + min(req.sampling_params.max_new_tokens, CLIP_MAX_NEW_TOKENS)
            + self._request_slot_reserve_for_req(req)
            - self.rem_total_tokens
        )
        for i, running_req in enumerate(candidates):
            min_tokens_to_remove -= self._get_running_request_total_token_offset(
                running_req
            )
            if min_tokens_to_remove <= 0:
                return candidates[: i + 1]
        return []

    @contextmanager
    def _pinned_match(self, req: Req):
        """Hold the prefix ``req`` matched, as admission does, so that neither
        pricing counts it evictable nor a release evicts it."""
        host_pin = (
            self._lock_node(req.best_match_node, lock_host=True)
            if req.needs_host_load_back()
            and isinstance(self.tree_cache, UnifiedRadixCache)
            else nullcontext()
        )
        with self._lock_node(req.last_node), host_pin:
            yield

    def _preempt_by_demand(
        self,
        req: Req,
        request_retirer: RequestRetirer,
        candidates: List[Req],
        *,
        has_chunked_req: bool,
        truncation_align_size: Optional[int],
        min_victims: int = 0,
    ) -> bool:
        """Release the fewest leading ``candidates``, at least ``min_victims``,
        that let admission take ``req`` in this pass; none when all of them do
        not, or the queue or the prefill delayer would turn the swap down."""
        if req.needs_host_load_back() and not self._recomputes_without_load(req):
            return False
        with self._pinned_match(req):
            victims = self._victims_by_demand(
                req,
                candidates,
                has_chunked_req=has_chunked_req,
                truncation_align_size=truncation_align_size,
                min_victims=min_victims,
            )
            # The delayer last: asking it counts as this pass's prefill attempt.
            if not (
                victims
                and self._can_requeue_with(req, victims)
                and self._prefill_delayer_allows(leaving=len(victims))
            ):
                return False
            self._release_victims(victims, request_retirer)
        self._preempted_for = self._planned_for = req
        return True

    def _recomputes_without_load(self, req: Req) -> bool:
        """Whether ``req`` can run from its device prefix when its host hit does
        not load back, as a preemption for it relies on. Not when state or
        window rows of the prefix are on the host (the prefix is not whole), nor
        when only the load tells whether it runs (a failed one keeps its staging
        for a later pass)."""
        if req.mamba_host_hit_length > 0 or any(req.window_host_hit_lengths.values()):
            return False
        return not (
            isinstance(self.tree_cache, UnifiedRadixCache)
            and self.tree_cache.load_back_unpredictable(req)
        )

    def _can_requeue_with(self, req: Req, victims: Sequence[Req]) -> bool:
        """Whether the waiting queue takes back every request this pass would
        then have preempted, once it admits ``req``."""
        if self.can_requeue is None:
            return True
        return self.can_requeue(
            [*self.preempt_list, *victims], [*self.can_run_list, req]
        )

    def _victims_by_demand(
        self,
        req: Req,
        candidates: List[Req],
        *,
        has_chunked_req: bool,
        truncation_align_size: Optional[int],
        min_victims: int = 0,
    ) -> List[Req]:
        """The fewest leading ``candidates``, at least ``min_victims``, that,
        given back, let admission take ``req``; empty when all of them do not."""

        plan_args = dict(
            has_chunked_req=has_chunked_req,
            truncation_align_size=truncation_align_size,
        )
        counts = range(max(min_victims, 1), len(candidates) + 1)
        if self._tile_budget_applies():
            # A larger chunk can exceed the tile budget, so releasing more can
            # admit less.
            found = self._first_admitting_release(
                req, candidates, counts, plan_args, incremental=False
            )
        elif self._exact_length(req) and self.memory_budget.projects_decodes:
            # Releasing more can admit less: a decode that stays is credited
            # with the KV it frees on finishing. The capacity checks without
            # the decode projection only gain from a release, and the
            # projection only adds to them: releasing every candidate bounds
            # the search from above.
            found = (
                self._first_admitting_release(
                    req, candidates, counts, plan_args, incremental=True
                )
                if self._admits_with_all_released(req, candidates, plan_args)
                else None
            )
        else:
            # Releasing more frees more, so search for the first count that admits.
            plans = {}

            def admits_after_releasing(count: int) -> bool:
                with self._as_if_released(candidates[:count]):
                    plans[count] = self._plans_with_or_without_load(req, **plan_args)
                return plans[count] is not None

            index = bisect.bisect_left(counts, True, key=admits_after_releasing)
            found = None
            if index < len(counts):
                found = counts[index], plans[counts[index]]
        if found is None:
            return []
        count, (self._approved_plan, self._approved_recompute_plan) = found
        return candidates[:count]

    def _admits_with_all_released(
        self, req: Req, candidates: List[Req], plan_args: dict
    ) -> bool:
        """Whether admission, with every candidate released and the decode
        projection left out, takes ``req``: no smaller release does when not."""
        self._skip_decode_projection = True
        try:
            with self._as_if_released(candidates):
                return self._plans_with_or_without_load(req, **plan_args) is not None
        finally:
            self._skip_decode_projection = False

    def _first_admitting_release(
        self,
        req: Req,
        candidates: List[Req],
        counts: range,
        plan_args: dict,
        *,
        incremental: bool,
    ) -> Optional[Tuple[int, tuple]]:
        """The first of ``counts`` leading candidates whose release admits
        ``req``, with its plans. ``incremental`` adds one candidate to the last
        trial's totals instead of totalling the release again."""
        leaving: set = set()
        release = RunningRelease()
        leaving_tokens = 0.0
        for i, candidate in enumerate(candidates[: counts.stop - 1], start=1):
            if incremental:
                leaving.add(candidate)
                release = release + self.memory_budget.released_by([candidate])
                leaving_tokens += self._decode_tokens_of([candidate])
            if i not in counts:
                continue
            if incremental:
                trial = self._as_if_released(
                    leaving, release=release, leaving_decode_tokens=leaving_tokens
                )
            else:
                trial = self._as_if_released(candidates[:i])
            with trial:
                plans = self._plans_with_or_without_load(req, **plan_args)
            if plans is not None:
                return i, plans
        return None

    def _plans_with_or_without_load(self, req: Req, **plan_args) -> Optional[tuple]:
        """Admission's plan for ``req`` and its recompute fallback (None without
        a host hit); None unless admission takes both."""
        plan = self._plan_admission(req, **plan_args)
        if isinstance(plan, _Refused):
            return None
        recompute_plan = None
        if req.needs_host_load_back():
            recompute_plan = self._plan_admission(req, recompute=True, **plan_args)
            if isinstance(recompute_plan, _Refused):
                return None
        return plan, recompute_plan

    def _release_victims(
        self, victims: Sequence[Req], request_retirer: RequestRetirer
    ) -> None:
        """Release ``victims`` from the running batch for immediate reuse; one
        that cannot resume is aborted (`preempt_aborted`), as `retract_all` does."""
        batch = self.running_batch
        self.memory_budget.release_running(victims)
        victims = set(victims)
        keep_indices = []
        refused = []
        release_counter = 0
        for i, running_req in enumerate(batch.reqs):
            if running_req not in victims:
                keep_indices.append(i)
                continue
            release_counter += 1
            if retract_victim(
                running_req,
                request_retirer=request_retirer,
                evict_for_req_count=len(batch.reqs) - release_counter,
            ):
                self.preempt_list.append(running_req)
            else:
                self.preempt_aborted.append(running_req)
        batch.filter_batch(keep_indices=keep_indices)
        self._running_decode_tokens = None
