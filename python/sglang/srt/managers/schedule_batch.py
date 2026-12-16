from __future__ import annotations

from sglang.srt.runtime_context import (
    get_disagg,
    get_exec,
    get_parallel,
    get_platform,
    get_schedule,
    mamba_cache_chunk_size,
    mamba_checkpoint_grid,
    mamba_track_grid,
)
from sglang.srt.utils.common import ceil_align, flatten_arrays_to_pinned_cpu
from sglang.srt.utils.device import async_h2d, is_pin_memory_available
from sglang.srt.utils.pinned_staging import (
    stage_arrays_to_pinned_cpu,
    staged_h2d_1d,
)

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
"""
Store information about requests and batches.

The following is the flow of data structures for a batch:

ScheduleBatch -> ForwardBatch

- ScheduleBatch is managed by `scheduler.py::Scheduler`.
  It contains high-level scheduling data. Most of the data is on the CPU.
- ForwardBatch is managed by `model_runner.py::ModelRunner`.
  It contains low-level tensor data. Most of the data consists of GPU tensors.
  It is constructed directly from a ScheduleBatch by `ForwardBatch.init_new`.
"""

import dataclasses
import logging
import operator
import sys
from array import array
from functools import lru_cache
from http import HTTPStatus
from typing import TYPE_CHECKING, Any, List, NamedTuple, Optional, Tuple, Union

import msgspec
import torch

from sglang.kernels.ops.mamba.sconv_tracking import exact_track_seqlen
from sglang.srt.beam_search.batch_tail import (
    BeamTail,
    append_beam_tail,
    beam_launch_complete,
    beam_retraction_order,
    num_beam_member_rows,
    strip_beam_tail,
)
from sglang.srt.beam_search.fork import free_member_rows
from sglang.srt.disaggregation.decode_schedule_batch_mixin import (
    ScheduleBatchDisaggregationDecodeMixin,
)
from sglang.srt.disaggregation.encoder.prefix_prewarm import settle_late_prewarm
from sglang.srt.environ import envs
from sglang.srt.managers.decode_rows import DecodeRows
from sglang.srt.managers.req import Req
from sglang.srt.managers.req_types import FINISH_ABORT, TokenIdRows
from sglang.srt.managers.scheduler_components.new_token_ratio_tracker import (
    NewTokenRatioTracker,
)
from sglang.srt.mem_cache.allocation import (
    alloc_for_decode,
    alloc_for_extend,
    alloc_tracking_slots,
    retire_window,
)
from sglang.srt.mem_cache.allocation_sizing import decode_alloc_targets
from sglang.srt.mem_cache.allocator import BaseTokenToKVPoolAllocator
from sglang.srt.mem_cache.base_prefix_cache import BasePrefixCache
from sglang.srt.mem_cache.capacity import capacity_decision
from sglang.srt.mem_cache.common import evict_from_tree_cache
from sglang.srt.mem_cache.kv.advance import TrackingAdvance
from sglang.srt.mem_cache.kv.alloc.demand import windows_retire_by_forward
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.mem_cache.static_kv_storage import kv_storage_of
from sglang.srt.model_executor.encoder_swa_replay import resets_swa_window
from sglang.srt.model_executor.forward_batch_info import direct_load_back_ints_to_device
from sglang.srt.model_executor.forward_mode import CaptureHiddenMode, ForwardMode
from sglang.srt.multimodal.modality import Modality
from sglang.srt.observability.metrics_collector import DPBalanceStats, DPCooperationInfo
from sglang.srt.sampling.custom_logit_processor import has_first_row_only_processor
from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo
from sglang.srt.sampling.sampling_params_pool import SamplingRows

if TYPE_CHECKING:
    from typing import Any

    from sglang.srt.configs.model_config import ModelConfig
    from sglang.srt.dllm.config import DllmConfig
    from sglang.srt.layers.engram_staging import StagedRows
    from sglang.srt.managers.hisparse_coordinator import HiSparseCoordinator
    from sglang.srt.managers.scheduler_components.metrics_reporter import PrefillStats
    from sglang.srt.managers.scheduler_components.request_retirer import (
        RequestRetirer,
    )
    from sglang.srt.speculative.spec_info import SpecInput, SpeculativeAlgorithm

logger = logging.getLogger(__name__)


def get_batch_return_hidden_states_mode(reqs: List[Req]) -> CaptureHiddenMode:
    mode = CaptureHiddenMode.NULL
    for req in reqs:
        mode = max(mode, req.return_hidden_states_mode)
    return mode


def split_cached_prefix_by_tier(
    prefix_len: int,
    host_hit_len: int,
    storage_hit_len: int,
    storage_hit_start: Optional[int] = None,
    host_hit_is_storage: bool = False,
) -> tuple[int, int, int]:
    """Split a request's cached prefix into (device, host, storage) tokens.

    ``host_hit_len`` is the materialized host hit. An exact L3-loaded span is
    preserved after H2D promotion, while an evicted tail is clipped by
    ``prefix_len``. In buffer mode host memory is only L3 staging.
    """
    host_hit_len = min(prefix_len, host_hit_len)
    host_start = prefix_len - host_hit_len
    if storage_hit_start is None:
        if host_hit_is_storage:
            storage = host_hit_len
            host = 0
        else:
            storage = min(host_hit_len, storage_hit_len)
            host = host_hit_len - storage
    else:
        storage_end = storage_hit_start + storage_hit_len
        storage = max(
            0,
            min(prefix_len, storage_end) - max(0, storage_hit_start),
        )
        storage_in_host = max(
            0,
            min(prefix_len, storage_end) - max(host_start, storage_hit_start),
        )
        host = 0 if host_hit_is_storage else host_hit_len - storage_in_host
    device = prefix_len - host - storage
    return device, host, storage


def drop_tokens_from_tiers(
    tiers: tuple[int, int, int], *, num_tokens: int
) -> tuple[int, int, int]:
    """Take ``num_tokens`` off a (device, host, storage) split, device first.

    Used for the prefix an EPD image request's own prewarm computed: not a cache
    hit, and the newest KV, so device resident.
    """
    out = []
    for tier_tokens in tiers:
        taken = min(tier_tokens, num_tokens)
        out.append(tier_tokens - taken)
        num_tokens -= taken
    return tuple(out)


class _MambaRadixCacheV2TrackEntry(NamedTuple):
    track_mask: bool
    track_position: int
    track_seqlen: int


def _gather_mamba_track_indices(
    ping_pong_mapping: torch.Tensor,
    req_pool_indices: torch.Tensor,
    track_positions: torch.Tensor,
) -> torch.Tensor:
    """Each request's ping-pong slot id at its track position, read on the device.
    A negative position has no slot and gives the reserved slot 0, which a
    forward may write but nothing reads."""
    slots = ping_pong_mapping[req_pool_indices, track_positions.clamp(min=0)]
    return torch.where(track_positions >= 0, slots, 0)


def mamba_lazy_spec_in_window(
    req, mamba_track_interval: int, max_draft_tokens: int
) -> bool:
    """Whether a track-interval crossing is reachable by an in-flight verify.

    kv_committed_len lags device seq_lens by up to one verify under overlap;
    the 2x window absorbs it.
    """
    seq_len = req.kv.kv_committed_len
    window = 2 * max_draft_tokens
    return seq_len // mamba_track_interval != (seq_len + window) // mamba_track_interval


def set_mamba_track_indices_from_reqs(
    batch, track_positions: Optional[List[int]] = None
):
    """Build mamba_track_indices from req objects (authoritative source).

    track_positions: optional per-req ping-pong position override (the lazy
    spec track plan, see mamba_lazy_spec_prepare); -1 has no slot.
    """
    mapping = batch.req_to_token_pool.req_index_to_mamba_ping_pong_track_buffer_mapping
    if track_positions is None:
        track_positions = [req.kv.mamba_next_track_idx for req in batch.reqs]
    batch.mamba_track_buffer_indices = [0 if p is None else p for p in track_positions]
    # A request with no ping-pong buffer (none given yet in spec v2 verify, or
    # freed under overlap, when it may already belong to another request) has
    # no slot.
    positions = async_h2d(
        [
            -1 if req.kv.mamba_next_track_idx is None else position
            for req, position in zip(batch.reqs, track_positions)
        ],
        dtype=torch.int64,
        device=mapping.device,
    )
    batch.mamba_track_indices = _gather_mamba_track_indices(
        mapping, batch.req_pool_indices, positions
    )


def unresumable_abort_message(*, is_bidir: bool = False) -> str:
    if get_disagg().disaggregation_mode == "decode":
        if is_bidir:
            return (
                "Retracted request aborted: the rebootstrap recomputes the KV from "
                "token ids, which cannot rebuild bidir_prefix_len attention. Retry later."
            )
        return (
            "Retracted request aborted: the rebootstrap recomputes the KV from "
            "token ids, which cannot rebuild multimodal inputs or embeds. Retry later."
        )
    return (
        "Retracted request aborted: an input_embeds request that has sent output "
        "cannot be recomputed. Retry later."
    )


def release_req(
    *,
    req: Req,
    remaing_req_count: int,
    tree_cache: BasePrefixCache,
    request_retirer: RequestRetirer,
    offload_kv: bool = True,
) -> bool:
    """Returns whether the request can be resumed."""
    resumable = request_retirer.retract(req, offload_kv=offload_kv)
    # NOTE(lsyin): we should use the newly evictable memory instantly.
    num_tokens = remaing_req_count * envs.SGLANG_RETRACT_DECODE_STEPS.get()
    evict_from_tree_cache(tree_cache, num_tokens)

    req.reset_for_retract()
    return resumable


def free_beam_member_rows(
    req: Req, req_to_token_pool, token_to_kv_pool_allocator
) -> None:
    """Free a beam leader's member rows. Call before releasing the leader:
    the member rows are found through its lockstep allocated length."""
    free_member_rows(
        req.beam_group, kv_storage_of(req_to_token_pool, token_to_kv_pool_allocator)
    )


def retract_all(
    *,
    reqs: List[Req],
    tree_cache: BasePrefixCache,
    request_retirer: RequestRetirer,
    offload_kv: bool = True,
) -> List[Req]:
    """Returns the requests to abort, each with its abort reason recorded: those
    that cannot be resumed, and beam leaders, since beam groups cannot be
    requeued."""
    reqs_to_abort = []
    for idx, req in enumerate(reqs):
        if req.beam_group is not None:
            req.request_finish(
                FINISH_ABORT(
                    "Beam search group aborted: beam groups cannot be retracted, "
                    "so they are aborted instead of being requeued.",
                    status_code=HTTPStatus.SERVICE_UNAVAILABLE,
                )
            )
            free_beam_member_rows(
                req, tree_cache.req_to_token_pool, tree_cache.token_to_kv_pool_allocator
            )
            release_req(
                req=req,
                remaing_req_count=len(reqs) - idx,
                tree_cache=tree_cache,
                request_retirer=request_retirer,
                offload_kv=False,
            )
            reqs_to_abort.append(req)
            continue
        if not release_req(
            req=req,
            remaing_req_count=len(reqs) - idx,
            tree_cache=tree_cache,
            request_retirer=request_retirer,
            offload_kv=offload_kv,
        ):
            req.request_finish(
                FINISH_ABORT(
                    unresumable_abort_message(is_bidir=req.bidir_prefix_len >= 0),
                    status_code=HTTPStatus.SERVICE_UNAVAILABLE,
                )
            )
            reqs_to_abort.append(req)
    return reqs_to_abort


def token_id_rows_for_extend(
    rows: List[List[int]],
    *,
    logprob_start_len: int,
    first_scored_pos: int,
    num_scored: int,
) -> TokenIdRows:
    """The rows one extend scores: position q predicts token q + 1, so it reads
    ``rows[q - logprob_start_len]``, and the last input position an empty row."""
    first = first_scored_pos - logprob_start_len
    last = first + num_scored
    assert num_scored == 0 or (first >= 0 and last <= len(rows) + 1), (
        f"extend scores rows [{first}, {last}) of {len(rows)} token id rows"
    )
    picked = rows[first:last]
    return TokenIdRows(picked + [[]] * (num_scored - len(picked)))


def compute_extend_logprob_start_len(
    *,
    logprob_start_len: int,
    prefix_len: int,
    extend_len: int,
    full_untruncated_fill_len: int,
    output_only_prompt_len: Optional[int] = None,
) -> int:
    # Key variables:
    # - logprob_start_len: Absolute position in full sequence where logprob computation begins
    # - extend_logprob_start_len: Relative position within current extend batch where logprob computation begins
    # - extend_input_len: Number of tokens that need to be processed in this extend batch
    # - output_only_prompt_len: set only under decoder SWA bounded replay (see
    #   req_extend_logprob_start_len); the prompt length of a request whose
    #   logprob_start_len asks for output logprobs only.
    if (
        output_only_prompt_len is not None
        and logprob_start_len >= output_only_prompt_len
        and full_untruncated_fill_len > output_only_prompt_len
    ):
        # The fill already holds generated tokens (re-prefill after retract).
        # Positions at or past the prompt end are output positions whose
        # logprobs were returned while decoding, so no input logprob row is
        # wanted; same as a fresh request, where start == extend_len.
        logprob_start_len = -1
    if logprob_start_len == -1:
        resolved_start = full_untruncated_fill_len
    else:
        # logprob_start_len should be at least the length of the prefix indices
        resolved_start = max(logprob_start_len, prefix_len)
    return min(resolved_start - prefix_len, extend_len)


def req_extend_logprob_start_len(req: Req, *, prefix_len: int, extend_len: int) -> int:
    # Decoder SWA bounded replay runs a request's whole extend through the late
    # layers when it asks for logprob rows (late_layer_whole_extend). A retracted
    # request is re-prefilled over prompt + generated tokens while its
    # logprob_start_len stays at the prompt length, which would put the generated
    # tokens' rows in range and send its whole re-prefill through the late layers
    # for rows that are dropped anyway.
    replay = get_exec().features.enable_decoder_swa_bounded_replay
    return compute_extend_logprob_start_len(
        logprob_start_len=req.logprob_start_len,
        prefix_len=prefix_len,
        extend_len=extend_len,
        full_untruncated_fill_len=len(req.full_untruncated_fill_ids),
        output_only_prompt_len=len(req.origin_input_ids) if replay else None,
    )


def _compute_chunked_req_next_prompt_token(
    chunked_req: Optional[Req],
    vocab_size: int,
) -> Optional[int]:
    """Return the next real prompt token after the fill boundary, skipping
    multimodal placeholder (hash) tokens that lie outside the model vocab."""
    if chunked_req is None:
        return None
    fill_len = chunked_req.extend_end
    origin_ids = chunked_req.origin_input_ids
    if fill_len >= len(origin_ids):
        return None
    if origin_ids[fill_len] < vocab_size:
        return int(origin_ids[fill_len])
    return None


def prefill_checkpoint_boundary(
    prefix_len: int, extend_len: int, checkpoint_grid: int
) -> Optional[int]:
    """Depth a prefill extend checkpoints at without DCP: the last whole
    ``checkpoint_grid`` multiple past the prefix; None (no checkpoint, so no
    window row retires behind one) for an extend shorter than the grid."""
    if extend_len < checkpoint_grid:
        return None
    return prefix_len + extend_len // checkpoint_grid * checkpoint_grid


def branch_checkpoint(
    prefix_len: int,
    branching_seqlen: Optional[int],
    track_seqlen: int,
    cache_chunk_size: int,
) -> Optional[int]:
    """The branch depth (`branching_checkpoint_depth`) an extend tracks instead
    of its own checkpoint, when it lies inside the extend before ``track_seqlen``
    on the state-chunk grid past the prefix; else None."""
    if branching_seqlen is None:
        return None
    if (
        prefix_len < branching_seqlen < track_seqlen
        and (branching_seqlen - prefix_len) % cache_chunk_size == 0
    ):
        return branching_seqlen
    return None


@dataclasses.dataclass
class ScheduleBatch(ScheduleBatchDisaggregationDecodeMixin):
    """Store all information of a batch on the scheduler."""

    # === Core: request list (ForwardBatch derives lora_ids / rids / positions from it) ===
    reqs: List[Req]

    # === Global config and shared resources (engine-lifetime; identical across batches) ===
    # Memory pool and cache
    req_to_token_pool: ReqToTokenPool = None
    token_to_kv_pool_allocator: BaseTokenToKVPoolAllocator = None
    tree_cache: BasePrefixCache = None

    # Batch configs
    model_config: ModelConfig = None

    # Device
    device: str = "cuda"

    # HiSparse (engine-level coordinator ref, same across batches)
    hisparse_coordinator: Optional[HiSparseCoordinator] = None

    # === Batch-variant scheduler state (per-batch; not read by ForwardBatch) ===
    # Tell whether the current running batch is full so that we can skip
    # the check of whether to prefill new requests.
    # This is an optimization to reduce the overhead of the prefill check.
    batch_is_full: bool = False

    # For chunked prefill in PP
    chunked_req: Optional[Req] = None
    chunked_req_next_prompt_token: Optional[int] = None
    contains_last_prefill_chunk: bool = True
    # Carries an external-linker load verdict around the PP ring.
    pp_linker_load: bool = False

    # Tracks process_prefill_chunk() on the original scheduler batch only.
    prefill_chunk_processed: bool = False

    # The requests this batch was launched with; the in-flight counts are kept
    # over these.
    launched_reqs: Optional[Tuple[Req, ...]] = None

    # The last decode step's rows of this running batch, which the next decode
    # step of the same requests in the same slots reuses. Only ever replaced,
    # never mutated: in-flight launches still read the rows they launched with.
    decode_rows: Optional[DecodeRows] = None

    # For DP attention
    inner_idle_batch: Optional[ScheduleBatch] = None
    # Decode requests carried alongside a chunked-prefill batch
    decoding_reqs: List[Req] = None

    req_pool_indices_cpu: torch.Tensor = None  # shape: [b], int64

    # hicache pointer for synchronizing data loading from CPU to GPU
    hicache_consumer_index: int = -1

    # Metrics
    dp_cooperation_info: Optional[DPCooperationInfo] = None
    dp_balance_stats: Optional[DPBalanceStats] = None
    prefill_stats: Optional[PrefillStats] = None
    forward_iter: Optional[int] = None
    launch_ts: Optional[float] = None
    after_idle_gap: bool = False
    # The step every attention-DP rank launches together (see DPStepCounter);
    # None when no MLP-sync gather numbered this step.
    dp_step_id: Optional[int] = None

    # === GPU tensors crossing to ForwardBatch (clone targets for stream isolation) ===
    # Batched arguments to model runner
    input_ids: torch.Tensor = None  # shape: [b], int64
    # Staging consumed by resolve_forward_inputs (prefill H2D / mixed gather).
    prefill_input_ids_cpu: Optional[torch.Tensor] = None
    mix_running_indices: Optional[torch.Tensor] = None
    # CPU twin of mix_running_indices; lets the overlap tail resolve gather
    # pinned mirrors without a device sync.
    mix_running_indices_cpu: Optional[torch.Tensor] = None
    input_embeds: torch.Tensor = None  # shape: [b, hidden_size], float32

    # Token replacement embeddings and absolute positions (optional).
    replace_embeds: Optional[torch.Tensor] = None
    replace_positions: Optional[torch.Tensor] = None

    # Read by ForwardBatch ngram embedding init
    ne_token_table: torch.Tensor = None
    # Mask marking chunked (not-yet-finished) prefill requests whose sampled
    # pseudo next-token must NOT be written into the ngram token table.
    ne_skip_token_table_update: torch.Tensor = None
    # DeepSeek-V4.1 engram, extend batches only: [bs, n - 1] int32 predecessors
    # of each request's first extend token (NgramEmbeddingManager).
    engram_history: Optional[torch.Tensor] = None
    # Per engram layer, the rows the scheduler staged (EngramRowStager).
    engram_staged_rows: Optional[StagedRows] = None
    encoder_swa_reset: Optional[List[bool]] = None

    req_pool_indices: torch.Tensor = None  # shape: [b], int64
    seq_lens: torch.Tensor = None  # shape: [b], int64

    # The original sequence lengths, Qwen-1M related
    orig_seq_lens: torch.Tensor = None  # shape: [b], int32

    # The output locations of the KV cache
    out_cache_loc: torch.Tensor = None  # shape: [b], int64
    # DSV4-NPU: KV-only per-pool slot bundle from
    # DSV4NPUTokenToKVPoolAllocator (None elsewhere).
    out_cache_loc_dsv4: Optional[Any] = None

    # For hybrid GDN prefix cache
    mamba_track_indices: torch.Tensor = None  # shape: [b], int64
    # Per-batch snapshot of the logical ping-pong positions selected for this
    # forward (normally req.kv.mamba_next_track_idx; spec may override it). Result
    # processing uses it to update req.kv.mamba_last_track_idx, since both req-level
    # indices may advance under overlap.
    mamba_track_buffer_indices: Optional[List[int]] = None  # shape: [b], 0 or 1
    mamba_track_mask: torch.Tensor = None  # shape: [b], bool
    mamba_track_seqlens: torch.Tensor = None  # shape: [b], int64
    # TBO rejects Mamba tracking; enabling it must also slice these CPU lists.
    mamba_track_seqlens_cpu: Optional[List[int]] = None
    mamba_prefill_track_mask_cpu: Optional[List[bool]] = None
    mamba_track_mask_cpu: Optional[List[bool]] = None  # shape: [b]
    mamba_track_mask_next_cpu: Optional[List[bool]] = None  # shape: [b]
    mamba_decode_batch_idx_cpu: Optional[List[int]] = None  # shape: [b]
    # Lazy + spec: this iteration's per-req scatter positions, -1 for none
    # (see mamba_lazy_spec_prepare).
    mamba_lazy_spec_track_positions_cpu: Optional[List[int]] = None  # shape: [b]
    # Deferred mamba init ops: COW pairs and clear indices (performed on forward stream)
    mamba_cow_src_indices: torch.Tensor = None
    mamba_cow_dst_indices: torch.Tensor = None
    mamba_clear_indices: torch.Tensor = None

    # Encoder-decoder device tensors (host fields in the host metadata group)
    encoder_lens: Optional[torch.Tensor] = None
    encoder_out_cache_loc: Optional[torch.Tensor] = None

    # It comes empty list if logprob is not required.
    extend_input_logprob_token_ids: Optional[torch.Tensor] = None

    # === Config / flags crossing to ForwardBatch (by-value) ===
    forward_mode: ForwardMode = None
    global_forward_mode: Optional[ForwardMode] = None

    # Full-DP metadata from the existing scheduler gather.
    dp_spec_prefill_coordination_metadata: Optional[tuple] = None
    dp_spec_prefill_coordination_applied: bool = False

    # For DP attention
    is_extend_in_batch: bool = False
    can_run_decode_cuda_graph: bool = False
    # Rank-consistent EAGLE draft replay gate. Keep it separate so missing
    # draft-only state does not disable target verification or draft extend.
    can_run_dp_draft_cuda_graph: bool = False
    can_run_dp_prefill_cuda_graph: bool = False
    dp_prefill_cuda_graph_max_prefix_len: int = 0
    tbo_split_seq_index: Optional[int] = None
    # Rank-consistent forward mode for the recv skipper, derived from the MLP
    # sync all-gather (the TBO-only `global_forward_mode` is None without TBO).
    recv_skipper_forward_mode: Optional[ForwardMode] = None
    spec_verify_tier_num_tokens: int = -1

    # For processing logprobs
    return_logprob: bool = False

    # Whether this batch is prefill-only (no token generation needed)
    is_prefill_only: bool = False

    # Speculative decoding
    spec_algorithm: SpeculativeAlgorithm = None

    # Whether to return hidden states
    return_hidden_states: bool = False
    return_hidden_states_mode: CaptureHiddenMode = CaptureHiddenMode.NULL

    # Has grammar
    has_grammar: bool = False

    has_bidir_reqs: bool = False

    # The sum of all sequence lengths
    seq_lens_sum: int = None
    extend_num_tokens: Optional[int] = None

    # Diffusion LLM
    dllm_config: Optional[DllmConfig] = None

    # === Host metadata crossing to ForwardBatch (CPU lists / mirrors) ===
    seq_lens_cpu: torch.Tensor = None  # shape: [b], int64

    # For multimodal inputs
    multimodal_inputs: Optional[List] = None

    # For processing logprobs
    top_logprobs_nums: Optional[List[int]] = None
    token_ids_logprobs: Optional[List[Optional[Union[List[int], TokenIdRows]]]] = None

    # For encoder-decoder architectures
    encoder_cached: Optional[List[bool]] = None
    encoder_lens_cpu: Optional[List[int]] = None

    # For extend and mixed chunekd prefill
    prefix_lens: List[int] = None
    extend_lens: List[int] = None
    extend_logprob_start_lens: List[int] = None

    # For DP attention
    global_num_tokens: Optional[List[int]] = None
    global_num_tokens_for_logprob: Optional[List[int]] = None
    # The draft model can use a different MoE A2A backend than the target.
    draft_global_num_tokens: Optional[List[int]] = None
    draft_global_num_tokens_for_logprob: Optional[List[int]] = None
    # Full DP token vector retained for Aiter MegaMoE even when the normal MLP
    # TP gather path stores only this rank's token count.
    global_spec_verify_tier_num_tokens: Optional[List[int]] = None
    # Compact verify prefix bounds in DP rank order. A -1 vote means unknown.
    global_spec_verify_live_rows: Optional[List[int]] = None

    # Member rows riding one forward; None whenever reqs and rows are 1:1.
    beam_tail: Optional[BeamTail] = None

    # === Compound crossing to ForwardBatch (carry their own device tensors) ===
    # Sampling info
    sampling_info: SamplingBatchInfo = None

    # Speculative decoding
    # spec_info: Optional[SpecInput] = None
    spec_info: Optional[SpecInput] = None

    @classmethod
    def init_new(
        cls,
        reqs: List[Req],
        req_to_token_pool: ReqToTokenPool,
        token_to_kv_pool_allocator: BaseTokenToKVPoolAllocator,
        tree_cache: BasePrefixCache,
        model_config: ModelConfig,
        spec_algorithm: SpeculativeAlgorithm,
        chunked_req: Optional[Req] = None,
        dllm_config: Optional[DllmConfig] = None,
        has_bidir_reqs: Optional[bool] = None,
    ):
        return_logprob = any(req.return_logprob for req in reqs)

        return_hidden_states_mode = get_batch_return_hidden_states_mode(reqs)

        batch = cls(
            reqs=reqs,
            req_to_token_pool=req_to_token_pool,
            token_to_kv_pool_allocator=token_to_kv_pool_allocator,
            tree_cache=tree_cache,
            model_config=model_config,
            return_logprob=return_logprob,
            has_grammar=any(req.grammar for req in reqs),
            has_bidir_reqs=(
                any(req.bidir_prefix_len >= 0 for req in reqs)
                if has_bidir_reqs is None
                else has_bidir_reqs
            ),
            device=req_to_token_pool.device,
            spec_algorithm=spec_algorithm,
            return_hidden_states=return_hidden_states_mode.need_capture(),
            return_hidden_states_mode=return_hidden_states_mode,
            is_prefill_only=all(req.is_prefill_only for req in reqs),
            chunked_req=chunked_req,
            chunked_req_next_prompt_token=_compute_chunked_req_next_prompt_token(
                chunked_req,
                model_config.token_id_vocab_size,
            ),
            dllm_config=dllm_config,
        )
        return batch

    def batch_size(self):
        return len(self.reqs)

    def is_empty(self):
        return len(self.reqs) == 0

    def num_prefill_rows(self) -> int:
        """The leading rows of the batch that prefill; the rest decode. 0 unless the
        batch extends."""
        if not self.forward_mode.is_extend_without_speculative():
            return 0
        if self.forward_mode.is_mixed():
            return len(self.reqs) - len(self.mix_running_indices_cpu)
        if self.decoding_reqs is not None:
            return 0
        return len(self.reqs)

    def add_inflight_step(self) -> None:
        self.launched_reqs = tuple(self.reqs)
        for req in self.launched_reqs:
            req.inflight_steps += 1

    def drop_inflight_step(self) -> None:
        for req in self.launched_reqs:
            req.inflight_steps -= 1

    def is_dllm(self):
        return self.dllm_config is not None

    def grammar_needs_sync(self) -> bool:
        """Whether a spec algorithm that cannot advance the grammar FSM inside
        verify() needs this batch's result processed before the next schedule."""
        return (
            self.has_grammar
            and not self.spec_algorithm.is_none()
            and not self.spec_algorithm.supports_sampling_barrier()
        )

    def custom_logit_processor_needs_sync(self, *, mixed_chunk: bool) -> bool:
        """Whether a custom logit processor reads req.output_ids, which only result
        processing extends, without the sampling barrier's pending output ids. A
        speculative mixed step calls the barrier for grammar only."""
        info = self.sampling_info
        if info is None or not info.facts.custom_logit_processor:
            return False
        if not self.spec_algorithm.is_none() and (
            mixed_chunk or not self.spec_algorithm.supports_sampling_barrier()
        ):
            return True
        return has_first_row_only_processor(info)

    def prepare_encoder_info_extend(
        self, input_ids: List[array[int]], seq_lens: List[int]
    ):
        _pin = is_pin_memory_available(self.device)
        encoder_lens_cpu = []
        encoder_cached = []

        for req in self.reqs:
            im = req.multimodal_inputs
            if im is None or im.num_image_tokens is None:
                # No image input
                encoder_lens_cpu.append(0)
                encoder_cached.append(True)
            else:
                encoder_lens_cpu.append(im.num_image_tokens)
                encoder_cached.append(
                    self.forward_mode.is_decode()
                    or req.prefix_len >= im.num_image_tokens
                )
        self.encoder_lens_cpu = encoder_lens_cpu
        self.encoder_cached = encoder_cached

        reuse_pinned = envs.SGLANG_OPT_DSV41_REUSE_PINNED_EXTEND_META.get()
        if reuse_pinned:
            self.encoder_lens = staged_h2d_1d(
                "extend_encoder_lens",
                self.encoder_lens_cpu,
                dtype=torch.int64,
                device=self.device,
                pin=_pin,
            )
        else:
            self.encoder_lens = torch.tensor(
                self.encoder_lens_cpu, dtype=torch.int64, pin_memory=_pin
            ).to(self.device, non_blocking=True)

        # Strip encoder infos
        pt = 0
        decoder_out_cache_loc = []
        encoder_out_cache_loc = []
        extend_lens = self.extend_lens[:]
        prefix_lens = self.prefix_lens[:]
        for i, req in enumerate(self.reqs):
            encoder_len = self.encoder_lens_cpu[i]
            seq_lens[i] -= encoder_len

            if req.prefix_len < encoder_len:
                # NOTE: the encoder part should be considered as a whole
                assert req.prefix_len == 0
                input_ids[i] = input_ids[i][encoder_len:]
                encoder_out_cache_loc.append(self.out_cache_loc[pt : pt + encoder_len])
                decoder_out_cache_loc.append(
                    self.out_cache_loc[pt + encoder_len : pt + req.extend_len]
                )
                extend_lens[i] -= encoder_len
                self.extend_num_tokens = self.extend_num_tokens - encoder_len
            else:
                decoder_out_cache_loc.append(
                    self.out_cache_loc[pt : pt + req.extend_len]
                )
                prefix_lens[i] -= encoder_len

            pt += req.extend_len
        self.extend_lens = extend_lens
        self.prefix_lens = prefix_lens

        # ED stripping rebuilds batch-owned input IDs. resolve_forward_inputs
        # consumes them later on the forward stream.
        self.seq_lens_cpu = torch.tensor(seq_lens, dtype=torch.int64)
        if reuse_pinned:
            self.prefill_input_ids_cpu = stage_arrays_to_pinned_cpu(
                "extend_ed_input_ids", input_ids, pin=_pin
            )
            self.seq_lens = staged_h2d_1d(
                "extend_ed_seq_lens",
                self.seq_lens_cpu,
                dtype=torch.int64,
                device=self.device,
                pin=_pin,
            )
        else:
            self.prefill_input_ids_cpu = flatten_arrays_to_pinned_cpu(input_ids, _pin)
            self.seq_lens = torch.tensor(
                seq_lens, dtype=torch.int64, pin_memory=_pin
            ).to(self.device, non_blocking=True)

        if not decoder_out_cache_loc:
            self.out_cache_loc = torch.zeros(0, dtype=torch.int64).to(
                self.device, non_blocking=True
            )
        else:
            self.out_cache_loc = torch.cat(decoder_out_cache_loc)

        if not encoder_out_cache_loc:
            self.encoder_out_cache_loc = torch.zeros(0, dtype=torch.int64).to(
                self.device, non_blocking=True
            )
        else:
            self.encoder_out_cache_loc = torch.cat(encoder_out_cache_loc)

        assert len(self.out_cache_loc) == self.extend_num_tokens, (
            f"Expected {len(self.out_cache_loc)}, got {self.extend_num_tokens}"
        )

        if self.extend_input_logprob_token_ids is not None:
            new_token_ids_parts = []
            offset = 0
            extend_logprob_start_lens = self.extend_logprob_start_lens[:]
            for i, req in enumerate(self.reqs):
                encoder_len = self.encoder_lens_cpu[i]
                old_start_len = extend_logprob_start_lens[i]
                old_contribution = req.extend_len - old_start_len

                if req.prefix_len < encoder_len:
                    tokens_to_strip = max(0, encoder_len - old_start_len)
                    new_token_ids_parts.append(
                        self.extend_input_logprob_token_ids[
                            offset + tokens_to_strip : offset + old_contribution
                        ]
                    )
                    extend_logprob_start_lens[i] = max(0, old_start_len - encoder_len)
                else:
                    new_token_ids_parts.append(
                        self.extend_input_logprob_token_ids[
                            offset : offset + old_contribution
                        ]
                    )

                offset += old_contribution
            self.extend_logprob_start_lens = extend_logprob_start_lens

            if new_token_ids_parts:
                self.extend_input_logprob_token_ids = torch.cat(new_token_ids_parts)
            else:
                self.extend_input_logprob_token_ids = None

        for i, req in enumerate(self.reqs):
            encoder_len = self.encoder_lens_cpu[i]
            if encoder_len == 0:
                continue
            req.logprob_start_len = max(req.logprob_start_len, encoder_len)

    def prepare_for_extend(self):
        self.forward_mode = ForwardMode.EXTEND

        if self.is_dllm():
            # For DLLM, we use a separate forward mode
            self.forward_mode = ForwardMode.DLLM_EXTEND

        # Init tensors
        reqs = self.reqs
        input_ids = [r.get_extend_ids() for r in reqs]
        extend_num_tokens = sum(len(ids) for ids in input_ids)
        seq_lens = [r.extend_end for r in reqs]
        orig_seq_lens = [max(r.extend_end, len(r.origin_input_ids)) for r in reqs]
        prefix_lens = [r.prefix_len for r in reqs]
        extend_lens = [r.extend_len for r in reqs]
        extend_logprob_start_lens = [
            req_extend_logprob_start_len(
                r, prefix_len=prefix_lens[i], extend_len=extend_lens[i]
            )
            for i, r in enumerate(reqs)
        ]

        _pin = is_pin_memory_available(self.device)
        reuse_pinned = envs.SGLANG_OPT_DSV41_REUSE_PINNED_EXTEND_META.get()
        # Input IDs need batch-owned CPU storage until resolve_forward_inputs
        # enqueues their H2D on the forward stream.
        seq_lens_cpu = torch.tensor(seq_lens, dtype=torch.int64)
        if reuse_pinned:
            pinned_input_ids = stage_arrays_to_pinned_cpu(
                "extend_input_ids", input_ids, pin=_pin
            )
            seq_lens_tensor = staged_h2d_1d(
                "extend_seq_lens",
                seq_lens_cpu,
                dtype=torch.int64,
                device=self.device,
                pin=_pin,
            )
            orig_seq_lens_tensor = staged_h2d_1d(
                "extend_orig_seq_lens",
                orig_seq_lens,
                dtype=torch.int32,
                device=self.device,
                pin=_pin,
            )
        else:
            pinned_input_ids = flatten_arrays_to_pinned_cpu(input_ids, _pin)
            seq_lens_tensor = torch.tensor(
                seq_lens, dtype=torch.int64, pin_memory=_pin
            ).to(self.device, non_blocking=True)
            orig_seq_lens_tensor = torch.tensor(
                orig_seq_lens, dtype=torch.int32, pin_memory=_pin
            ).to(self.device, non_blocking=True)

        # Set batch fields needed by alloc_for_extend
        self.prefix_lens = prefix_lens
        self.extend_lens = extend_lens
        self.seq_lens = seq_lens_tensor
        self.seq_lens_cpu = seq_lens_cpu
        self.extend_num_tokens = extend_num_tokens

        if get_exec().features.enable_encoder_swa_bounded_replay:
            for req in reqs:
                if req.multimodal_inputs is not None and (
                    not get_platform().is_cuda
                    or any(
                        item.modality != Modality.IMAGE
                        for item in req.multimodal_inputs.mm_items
                    )
                ):
                    raise ValueError(
                        "encoder SWA replay supports multimodal inputs only for "
                        "image requests on CUDA"
                    )
                if (
                    req.input_embeds is not None
                    or req.positional_embed_overrides is not None
                ):
                    raise ValueError(
                        "encoder SWA replay does not support input_embeds or "
                        "positional_embed_overrides"
                    )
            self.encoder_swa_reset = [resets_swa_window(r) for r in reqs]
        # Allocate memory
        out_cache_loc, req_pool_indices_tensor, req_pool_indices_cpu = alloc_for_extend(
            self
        )

        # Set fields
        input_embeds = []
        all_replace_embeds: List[torch.Tensor] = []
        all_replace_positions: List[int] = []
        has_replace_embeds = False
        input_id_pointer = 0
        input_id_lens = [len(input_id) for input_id in input_ids]
        extend_input_logprob_token_ids = []
        multimodal_inputs = []
        mamba_track_mask_cpu = []
        mamba_track_positions_cpu = []
        mamba_track_seqlens_cpu = []

        for i, (req, seq_len, pre_len) in enumerate(zip(reqs, seq_lens, prefix_lens)):
            req.extend_batch_idx += 1

            # If input_embeds are available, store them
            if req.input_embeds is not None:
                # Slice to match extend_input_len — PrefillAdder truncates
                # fill_len/extend_input_len on chunk overflow but not input_embeds.
                input_embeds.extend(
                    req.input_embeds[pre_len : pre_len + req.extend_len]
                )

            if req.positional_embed_overrides is not None:
                # Override positions are absolute in the full sequence.
                # Convert to extend-tensor coordinates by subtracting pre_len,
                # then skip any that fall within the cached prefix.
                embeds_to_add = []
                for embed_idx, pos in enumerate(
                    req.positional_embed_overrides.positions
                ):
                    extend_pos = pos - pre_len
                    if extend_pos < 0 or extend_pos >= req.extend_len:
                        continue  # Outside current extend chunk, skip
                    embeds_to_add.append((embed_idx, input_id_pointer + extend_pos))
                if embeds_to_add:
                    has_replace_embeds = True
                    indices, positions = zip(*embeds_to_add)
                    all_replace_embeds.append(
                        req.positional_embed_overrides.embeds[list(indices)]
                    )
                    all_replace_positions.extend(positions)
            input_id_pointer += input_id_lens[i]

            multimodal_inputs.append(req.multimodal_inputs)

            # Only calculate cached_tokens once. Once retracted, the 'retracted_stain'
            # flag will always True
            if not req.retracted_stain:
                if req.epd_late_prewarm is not None:
                    settle_late_prewarm(req)
                new_cached = pre_len - req.already_computed
                if req.is_dllm() or req.epd_prewarmed:
                    # Denoising revisits the current block while only earlier
                    # blocks are a reusable prefix. Recomputing that block must
                    # not subtract its size from cross-request cache hits. An image
                    # request's match can be shorter than what its prewarm computed.
                    new_cached = max(0, new_cached)
                req.cached_tokens += new_cached

                # Calculate detailed breakdown of cached tokens by source (for HiCache)
                # Only compute once on FIRST chunk - subsequent chunks in chunked prefill
                # would incorrectly count previously computed tokens as cache hits.
                if not req._cache_breakdown_computed:
                    # storage_hit_length is set after pop_prefetch_loaded_span()
                    # returns a completed prefetch.
                    tiers = split_cached_prefix_by_tier(
                        prefix_len=req.prefix_len,
                        host_hit_len=req.materialized_host_hit_len(),
                        storage_hit_len=req.storage_hit_length,
                        storage_hit_start=req.storage_hit_start,
                        host_hit_is_storage=req.host_hit_is_storage,
                    )
                    if req.epd_prewarmed:
                        tiers = drop_tokens_from_tiers(
                            tiers, num_tokens=pre_len - new_cached
                        )
                    (
                        req.cached_tokens_device,
                        req.cached_tokens_host,
                        req.cached_tokens_storage,
                    ) = tiers
                    req._cache_breakdown_computed = True

                req.already_computed = seq_len
            req.is_retracted = False

            if get_exec().mamba.enable_mamba_extra_buffer:
                track_entry = self._mamba_radix_cache_v2_req_prepare_for_extend(req)
                mamba_track_mask_cpu.append(track_entry.track_mask)
                mamba_track_positions_cpu.append(track_entry.track_position)
                mamba_track_seqlens_cpu.append(track_entry.track_seqlen)

            if self.return_logprob:
                # Find input logprob token ids.
                # First, find a global index within origin_input_ids and slide it by 1
                # to compute input logprobs. It is because you need the next token
                # to compute input logprobs. E.g., (chunk size 2)
                #
                # input_logprobs = [1, 2, 3, 4]
                # get_fill_ids() = [1, 2]
                # extend_input_logprob_token_id = [2, 3]
                #
                # Note that it can also overflow. In this case, we pad it with 0.
                # input_logprobs = [1, 2, 3, 4]
                # get_fill_ids() = [3, 4]
                # extend_input_logprob_token_id = [4, 0]
                global_start_idx, global_end_idx = (
                    req.prefix_len,
                    req.extend_end,
                )
                if req.logprob_start_len == -1:
                    logprob_start_len = len(req.origin_input_ids)
                else:
                    logprob_start_len = req.logprob_start_len
                # Apply logprob_start_len
                if global_start_idx < logprob_start_len:
                    global_start_idx = logprob_start_len

                logprob_token_ids = req.origin_input_ids[
                    global_start_idx + 1 : global_end_idx + 1
                ]
                extend_input_logprob_token_ids.extend(logprob_token_ids)

                # We will need req.extend_len - extend_logprob_start_lens[i] number of
                # tokens, and logprob_token_ids is for input logprob, so pad the rest of them by 0.
                extend_input_logprob_token_ids.extend(
                    [0]
                    * (
                        req.extend_len
                        - extend_logprob_start_lens[i]
                        - len(logprob_token_ids)
                    )
                )

        if self.return_logprob:
            # Pin so the non_blocking H2D copy in ForwardBatch.init_new is stream-ordered
            extend_input_logprob_token_ids = torch.tensor(
                extend_input_logprob_token_ids,
                pin_memory=is_pin_memory_available(self.device),
            )
            # Clamp placeholder or out-of-range token IDs (e.g., multimodal hashes)
            # so they stay within the vocab boundary before being sent to GPU.
            extend_input_logprob_token_ids.clamp_(0, self.model_config.vocab_size - 1)
        else:
            extend_input_logprob_token_ids = None

        if has_replace_embeds:
            replace_embeds_tensor = torch.cat(all_replace_embeds, dim=0).to(
                self.device, non_blocking=True
            )
            replace_positions_tensor = torch.tensor(
                all_replace_positions, dtype=torch.long, device=self.device
            )
        else:
            replace_embeds_tensor = None
            replace_positions_tensor = None

        self.input_ids = None
        self.prefill_input_ids_cpu = pinned_input_ids
        self.req_pool_indices = req_pool_indices_tensor
        self.req_pool_indices_cpu = req_pool_indices_cpu
        self.orig_seq_lens = orig_seq_lens_tensor
        self.out_cache_loc = out_cache_loc
        self.input_embeds = (
            torch.tensor(input_embeds, pin_memory=_pin).to(
                self.device, non_blocking=True
            )
            if input_embeds
            else None
        )
        self.replace_embeds = replace_embeds_tensor
        self.replace_positions = replace_positions_tensor
        for mm_input in multimodal_inputs:
            if mm_input is None:
                continue
            if isinstance(mm_input.vision_position_ids, torch.Tensor):
                mm_input.vision_position_ids = mm_input.vision_position_ids.to(
                    self.device, non_blocking=True
                )
            if isinstance(mm_input.visible_frame_counts, torch.Tensor):
                mm_input.visible_frame_counts = mm_input.visible_frame_counts.to(
                    self.device, non_blocking=True
                )
        self.multimodal_inputs = multimodal_inputs
        self.seq_lens_sum = sum(seq_lens)

        if self.return_logprob:
            self.top_logprobs_nums = [r.logprob.top_logprobs_num for r in reqs]
            self.token_ids_logprobs = [
                (
                    r.logprob.token_ids_logprob
                    if r.logprob.token_ids_logprob_rows is None
                    else token_id_rows_for_extend(
                        r.logprob.token_ids_logprob_rows,
                        logprob_start_len=r.logprob_start_len,
                        first_scored_pos=prefix_lens[i] + extend_logprob_start_lens[i],
                        num_scored=extend_lens[i] - extend_logprob_start_lens[i],
                    )
                )
                for i, r in enumerate(reqs)
            ]

        self.extend_logprob_start_lens = extend_logprob_start_lens
        self.extend_input_logprob_token_ids = extend_input_logprob_token_ids

        if get_exec().mamba.enable_mamba_extra_buffer:
            self.mamba_prefill_track_mask_cpu = mamba_track_mask_cpu
            self.mamba_track_seqlens_cpu = mamba_track_seqlens_cpu
            # Ping-pong slot ids live on the device; gather them there.
            if reuse_pinned:
                track_positions = staged_h2d_1d(
                    "extend_mamba_track_positions",
                    mamba_track_positions_cpu,
                    dtype=torch.int64,
                    device=self.device,
                    pin=_pin,
                )
            else:
                track_positions = torch.tensor(
                    mamba_track_positions_cpu, dtype=torch.int64, pin_memory=_pin
                ).to(self.device, non_blocking=True)
            self.mamba_track_indices = _gather_mamba_track_indices(
                self.req_to_token_pool.req_index_to_mamba_ping_pong_track_buffer_mapping,
                self.req_pool_indices,
                track_positions,
            )
            if reuse_pinned:
                self.mamba_track_mask = staged_h2d_1d(
                    "extend_mamba_track_mask",
                    mamba_track_mask_cpu,
                    dtype=torch.bool,
                    device=self.device,
                    pin=_pin,
                )
                self.mamba_track_seqlens = staged_h2d_1d(
                    "extend_mamba_track_seqlens",
                    mamba_track_seqlens_cpu,
                    dtype=torch.int64,
                    device=self.device,
                    pin=_pin,
                )
            else:
                self.mamba_track_mask = torch.tensor(
                    mamba_track_mask_cpu, dtype=torch.bool, pin_memory=_pin
                ).to(self.device, non_blocking=True)
                self.mamba_track_seqlens = torch.tensor(
                    mamba_track_seqlens_cpu, dtype=torch.int64, pin_memory=_pin
                ).to(self.device, non_blocking=True)

        # Collect mamba init info for deferred ops on forward stream
        if any(req.kv.holds_mamba for req in reqs):
            self._collect_deferred_mamba_cow_and_clear(reqs)

        if self.model_config.is_encoder_decoder:
            self.prepare_encoder_info_extend(input_ids, seq_lens)

        # Per-request sampling state is built at each launch.
        self.sampling_info = SamplingBatchInfo(
            vocab_size=self.model_config.vocab_size, device=self.device
        )

    def _mamba_radix_cache_v2_req_prepare_for_extend(
        self,
        req: Req,
    ) -> _MambaRadixCacheV2TrackEntry:
        cache_chunk_size = mamba_cache_chunk_size()
        state_chunk_size = getattr(
            self.model_config.hf_text_config, "mamba_chunk_size", 64
        )
        # Donated depth must land on the actual DCP-widened radix page, while
        # kernel snapshots stay on the cache chunk grid.
        checkpoint_grid = mamba_checkpoint_grid(self.tree_cache.page_size)

        def _force_track_h(i: int) -> int:
            # h is indexed relative to the extend start, so check that offset.
            assert (i - req.prefix_len) % cache_chunk_size == 0, (
                f"The force track calculation only handles last-position or "
                f"unaligned seqlens, so it needs a chunk-aligned offset to "
                f"start from. But i={i} prefix_len={req.prefix_len} "
                f"chunk_size={cache_chunk_size} checkpoint_grid={checkpoint_grid}"
            )
            # There are 3 cases for mamba_track_seqlen passed to mamba_track_seqlens_cpu:
            # 1) aligned with cache_chunk_size-> retrieve from last_recurrent_state
            #    a) is the last position -> retrieve from last_recurrent_state
            #    b) is NOT the last position -> retrieve from h
            # 2) unaligned with cache_chunk_size -> retrieve from h
            # Currently, the math calculation only supports case 1a and 2. So for 1b, we need to add 1
            # to force the math calculation to retrieve the correct mamba state from h.
            return i + 1

        prefix_len = req.prefix_len
        seq_end = req.extend_end
        track_end = (
            min(seq_end, req.bidir_prefix_len) if req.bidir_prefix_len >= 0 else seq_end
        )
        track_extend_len = max(0, track_end - prefix_len)
        if req.shares_history and prefix_len % checkpoint_grid != 0:
            return self._streaming_turn_track_entry(
                req=req,
                checkpoint_grid=checkpoint_grid,
                state_chunk_size=state_chunk_size,
            )
        if get_parallel().dcp_enabled:
            # DCP widens radix pages beyond scheduler chunk boundaries. Pick an
            # absolute page depth only when the kernel produced an h snapshot.
            mamba_track_seqlen_aligned = (
                track_end // checkpoint_grid
            ) * checkpoint_grid
            mask = (
                mamba_track_seqlen_aligned > prefix_len
                and (mamba_track_seqlen_aligned - prefix_len) % cache_chunk_size == 0
            )
        else:
            # Chunked prefill can leave an active request off the absolute
            # checkpoint grid. Without DCP, keep tracking snapshots relative to
            # that request prefix so later chunks can continue donating states.
            boundary = prefill_checkpoint_boundary(
                prefix_len=prefix_len,
                extend_len=track_extend_len,
                checkpoint_grid=checkpoint_grid,
            )
            mask = boundary is not None
            mamba_track_seqlen_aligned = prefix_len if boundary is None else boundary
        track_position = req.kv.mamba_next_track_idx
        mamba_track_seqlen = -1
        if mask:
            # mamba_track_seqlen is used to calculate the indices to track in
            # hybrid_linear_attn_backend's _init_track_ssm_indices. Due to the
            # fact that the ssm state between aligned and non-aligned are retrieved differently,
            # if 1) last pos and 2) is aligned, then retrieved from the last_recurrent_state,
            # otherwise retrieved from h (i.e. unaligned).
            # We need to pass the non-aligned seqlen to the calculation. Even though
            # we pass in mamba_track_seqlen, the actual tracked seqlen is mamba_last_track_seqlen.
            mamba_track_seqlen = seq_end

            # A coarser checkpoint grid may not be a model-state boundary, so
            # force retrieval from the intermediate h state in that case.
            mamba_track_fla_chunk_aligned = (
                req.prefix_len + (req.extend_len // state_chunk_size) * state_chunk_size
            )
            if mamba_track_fla_chunk_aligned != mamba_track_seqlen_aligned:
                # We want to track mamba_track_seqlen_aligned, and it's not the last position,
                # so we need to add 1 to the seqlen to retrieve the correct mamba state from h.
                mamba_track_seqlen = _force_track_h(mamba_track_seqlen_aligned)

            # Track the branching point instead, if it lies within this extend.
            branch = branch_checkpoint(
                req.prefix_len,
                req.mamba_branching_seqlen,
                mamba_track_seqlen,
                cache_chunk_size,
            )
            if branch is not None:
                # We want to track mamba_track_seqlen_aligned, and it's not the last position,
                # so we need to add 1 to the seqlen to retrieve the correct mamba state from h.
                # See _force_track_h() for more details.
                mamba_track_seqlen = _force_track_h(branch)
                mamba_track_seqlen_aligned = branch
            self._advance_state_tracking(
                req, boundary=mamba_track_seqlen_aligned, track_position=track_position
            )

        return _MambaRadixCacheV2TrackEntry(
            track_mask=mask,
            track_position=track_position,
            track_seqlen=mamba_track_seqlen,
        )

    def _streaming_turn_track_entry(
        self, *, req: Req, checkpoint_grid: int, state_chunk_size: int
    ) -> _MambaRadixCacheV2TrackEntry:
        """A streaming turn resumes off the page grid, so a checkpoint counted from
        its prefix names no radix page: track the last page boundary the extend
        crosses at an exact depth, which must leave a full state chunk inside it."""
        boundary = req.extend_end // checkpoint_grid * checkpoint_grid
        track_position = req.kv.mamba_next_track_idx
        if boundary - req.prefix_len < state_chunk_size:
            return _MambaRadixCacheV2TrackEntry(
                track_mask=False, track_position=track_position, track_seqlen=-1
            )
        self._advance_state_tracking(
            req, boundary=boundary, track_position=track_position
        )
        return _MambaRadixCacheV2TrackEntry(
            track_mask=True,
            track_position=track_position,
            track_seqlen=exact_track_seqlen(boundary),
        )

    def _advance_state_tracking(
        self, req: Req, *, boundary: int, track_position: int
    ) -> None:
        kv_storage_of(self.req_to_token_pool, self.token_to_kv_pool_allocator).advance(
            req,
            tracking=TrackingAdvance(
                boundary=boundary,
                last_position=track_position,
                next_position=(
                    track_position
                    if get_exec().mamba.enable_mamba_extra_buffer_lazy
                    else self.req_to_token_pool.get_mamba_ping_pong_other_idx(
                        track_position
                    )
                ),
            ),
        )

    def _collect_deferred_mamba_cow_and_clear(self, reqs):
        """Collect deferred COW/clear info from requests."""
        cow_src_tensors = []
        cow_dst_tensors = []
        clear_tensors = []
        for req in reqs:
            if req.kv.mamba_cow_src_index is not None:
                cow_src_tensors.append(req.kv.mamba_cow_src_index)
                cow_dst_tensors.append(req.kv.mamba_pool_idx.unsqueeze(0))
                req.kv.mamba_cow_src_index = None
                req.kv.mamba_needs_clear = False
            elif req.kv.mamba_needs_clear:
                clear_tensors.append(req.kv.mamba_pool_idx.unsqueeze(0))
                req.kv.mamba_needs_clear = False
        self.mamba_cow_src_indices = (
            torch.cat(cow_src_tensors) if cow_src_tensors else None
        )
        self.mamba_cow_dst_indices = (
            torch.cat(cow_dst_tensors) if cow_dst_tensors else None
        )
        self.mamba_clear_indices = torch.cat(clear_tensors) if clear_tensors else None

    def mix_with_running(self, running_batch: ScheduleBatch):
        self.forward_mode = ForwardMode.MIXED
        running_bs = running_batch.batch_size()

        # Same invariant as convert_decode_to_extend: the caller ran
        # prepare_for_decode, so a tail's prefix is its row length - 1.
        if self.spec_algorithm.is_none():
            running_prefix_lens = [s - 1 for s in running_batch.seq_lens_cpu.tolist()]
        else:
            # Spec rows sit at the committed base; seq_lens is rebuilt below.
            running_prefix_lens = [r.seqlen - 1 for r in running_batch.reqs]
        for req, prefix_len in zip(
            running_batch.reqs, running_prefix_lens, strict=True
        ):
            req.refresh_fill_ids()
            # req.prefix_len still ends at the last prefill, so req.extend_len is
            # not 1 here; this row's prefix and extend length live on the batch.
            req.extend_end = prefix_len + 1

        # Decode tokens of the running portion live in future_map.output_tokens_buf.
        self.input_ids = None
        self.mix_running_indices = running_batch.req_pool_indices
        self.mix_running_indices_cpu = running_batch.req_pool_indices_cpu
        if not self.spec_algorithm.is_none():
            # Spec keeps no per-step out_cache_loc on the running batch; gather
            # each tail's bonus slot at the committed length (rebound under overlap).
            tail_base = torch.tensor(
                [r.seqlen - 1 for r in running_batch.reqs],
                dtype=torch.int64,
                device=self.seq_lens.device,
            )
            running_out_cache_loc = self.req_to_token_pool.req_to_token[
                running_batch.req_pool_indices.long(),
                tail_base,
            ].to(self.out_cache_loc.dtype)
            # The spec relay is unresolved at schedule time, so merge_batch
            # would null seq_lens_cpu; rebuild the tails from request state.
            running_seq_lens_cpu = torch.tensor(
                [int(r.seqlen) for r in running_batch.reqs], dtype=torch.int64
            )
            if self.seq_lens_cpu is None:
                merged_seq_lens_cpu = running_seq_lens_cpu
            else:
                merged_seq_lens_cpu = torch.cat(
                    [self.seq_lens_cpu, running_seq_lens_cpu]
                )
        else:
            # Non-spec: the running batch carries prepared seq_lens_cpu
            # (r.seqlen lags it under overlap); merge_batch concats it.
            tail_base = None
            running_out_cache_loc = running_batch.out_cache_loc
            merged_seq_lens_cpu = None
        out_cache_loc = torch.cat([self.out_cache_loc, running_out_cache_loc])

        # merge_batch drops the Mamba track fields, but checkpoint_kv_cache still
        # donates each prefill row's track slot after this forward, so keep the
        # prefill rows' tracking. Decode tails are not tracked in a mixed step.
        prefill_track = None
        if self.mamba_track_indices is not None:
            if get_exec().mamba.enable_mamba_extra_buffer_lazy:
                running_batch.mamba_lazy_undo_prealloc_at_boundary()
            prefill_track = (
                self.mamba_track_indices,
                self.mamba_track_mask,
                self.mamba_track_seqlens,
                self.mamba_prefill_track_mask_cpu,
                self.mamba_track_seqlens_cpu,
            )

        self.merge_batch(running_batch)
        self.out_cache_loc = out_cache_loc
        if prefill_track is not None:
            indices, mask, seqlens, mask_cpu, seqlens_cpu = prefill_track
            # Decode rows track nothing here; their index is the reserved slot 0.
            untracked = torch.zeros(
                running_bs, dtype=torch.int64, device=indices.device
            )
            self.mamba_track_indices = torch.cat([indices, untracked])
            self.mamba_track_mask = torch.cat(
                [mask, torch.zeros_like(untracked, dtype=torch.bool)]
            )
            self.mamba_track_seqlens = torch.cat(
                [seqlens, torch.full_like(untracked, -1)]
            )
            self.mamba_prefill_track_mask_cpu = mask_cpu + [False] * running_bs
            self.mamba_track_seqlens_cpu = seqlens_cpu + [-1] * running_bs
        if merged_seq_lens_cpu is not None:
            self.seq_lens_cpu = merged_seq_lens_cpu
        if tail_base is not None:
            # Spec seq_lens sit at the committed base (bonus token pending);
            # this step commits it, so tails carry base + 1 or attention drops the row.
            merged = self.seq_lens.clone()
            merged[-running_bs:] = tail_base + 1
            self.seq_lens = merged

        # NOTE: prefix_len is what has been cached, but we don't cache each decode step
        self.prefix_lens = self.prefix_lens + running_prefix_lens
        self.extend_lens = self.extend_lens + [1] * running_bs
        self.extend_num_tokens = self.extend_num_tokens + running_bs
        # TODO (lianmin): Revisit this. It should be seq_len - 1
        self.extend_logprob_start_lens = (
            self.extend_logprob_start_lens + [0] * running_bs
        )
        self.is_prefill_only = False

    def convert_decode_to_extend(self):
        """View every decode request as a 1-token extend with its context as
        prefix, making this a plain extend (prefill) batch. Called after the
        DP mlp-sync when a peer rank runs extend, so this rank replays the
        extend graphs; requires prepare_for_decode(); token count unchanged.
        """
        bs = self.batch_size()
        self.forward_mode = ForwardMode.EXTEND
        # Stale residue from this object's life as a prefill batch; the
        # extend-merge path would exclude (silently drop) that req otherwise.
        self.chunked_req = None
        # Also stale residue; None keeps the prefill result path from
        # re-reporting old prefill stats for what is decode work.
        self.prefill_stats = None
        # Also stale residue: decode rows are never fresh placements, so they
        # reset no encoder SWA window and fold no replay rows the vote missed.
        if self.encoder_swa_reset is not None:
            self.encoder_swa_reset = [False] * bs
        # A 1-token extend's position is arange(prefix, prefix + 1), so prefix
        # must be seq_len - 1; output_ids trails the row by one or zero and
        # cannot stand in for it. Rows past bs are a beam tail, not requests.
        seq_lens = self.seq_lens_cpu[:bs].tolist()
        for req, seq_len in zip(self.reqs, seq_lens, strict=True):
            req.refresh_fill_ids()
            # end runs one past full_untruncated_fill_ids while output_ids
            # trails; safe only while decoding_reqs suppresses the checkpoint insert.
            # As in mix_with_running, read prefix and extend length off the batch.
            req.extend_end = seq_len

        self.prefix_lens = [seq_len - 1 for seq_len in seq_lens]
        self.extend_lens = [1] * bs
        self.extend_num_tokens = bs
        self.extend_logprob_start_lens = [0] * bs
        self.decoding_reqs = self.reqs
        self.is_prefill_only = False

    def new_tokens_required_next_decode(
        self, selected_indices: Optional[List[int]] = None
    ):
        page_size = self.token_to_kv_pool_allocator.page_size
        requests = (
            self.reqs
            if selected_indices is None
            else [self.reqs[i] for i in selected_indices]
        )

        allocated_lens, target_lens, _ = decode_alloc_targets(
            requests, page_size=page_size
        )
        return sum(
            ceil_align(target, page_size) - ceil_align(allocated, page_size)
            for allocated, target in zip(allocated_lens, target_lens)
        ) + num_beam_member_rows(requests)

    @capacity_decision
    def check_decode_mem(self, selected_indices: Optional[List[int]] = None):
        """Whether the next decode step fits in the KV pool. The ALLOCATOR owns
        the capacity gate (eviction + any per-step reservations of its own) —
        the retract loop converges on this same check, so allocator-side
        shortfalls retract gracefully instead of tripping fail-loud alloc
        errors."""
        num_tokens = self.new_tokens_required_next_decode(selected_indices)
        requests = (
            self.reqs
            if selected_indices is None
            else [self.reqs[i] for i in selected_indices]
        )
        from sglang.srt.mem_cache.capacity import check_decode_capacity

        return check_decode_capacity(
            self.tree_cache,
            self.token_to_kv_pool_allocator,
            num_tokens=num_tokens,
            requests=requests,
            spec_algorithm=self.spec_algorithm,
        )

    @capacity_decision
    def retract_decode(
        self, request_retirer: RequestRetirer
    ) -> Tuple[List[Req], float, List[Req]]:
        """Retract the decoding requests when there is not enough memory."""
        sorted_indices = self._get_decode_retraction_order(self.reqs)
        sorted_indices = beam_retraction_order(sorted_indices, self.reqs)

        retracted_reqs = []
        reqs_to_abort: List[Req] = []
        first_iter = True
        while first_iter or (
            not self.check_decode_mem(selected_indices=sorted_indices)
        ):
            if len(sorted_indices) == 1:
                # Always keep at least one request
                break

            first_iter = False
            idx = sorted_indices.pop()
            req = self.reqs[idx]
            if req.beam_group is not None:
                req.request_finish(
                    FINISH_ABORT(
                        "Beam search group aborted: KV cache pool is full. Beam "
                        "groups cannot be retracted, so they are aborted instead "
                        "of being requeued.",
                        status_code=HTTPStatus.INTERNAL_SERVER_ERROR,
                    )
                )
                reqs_to_abort.append(req)
                free_beam_member_rows(
                    req, self.req_to_token_pool, self.token_to_kv_pool_allocator
                )
                # Aborting, so a host backup to resume from would be wasted.
                self.release_req(
                    idx, len(sorted_indices), request_retirer, offload_kv=False
                )
                continue
            # release memory and don't insert into the tree because we need the space instantly
            if self.release_req(idx, len(sorted_indices), request_retirer):
                retracted_reqs.append(req)
            else:
                # No backup or rebuild exists and the device KV is already freed.
                if get_disagg().disaggregation_mode != "decode":
                    message = unresumable_abort_message()
                    status_code = HTTPStatus.SERVICE_UNAVAILABLE
                elif (
                    get_disagg().disaggregation_decode_retraction_backup == "host_pool"
                ):
                    message = "Retraction host KV pool exhausted. Aborting the request."
                    status_code = HTTPStatus.INTERNAL_SERVER_ERROR
                else:
                    message = (
                        "Retracted under decode memory pressure without a KV "
                        "backup. Retry later."
                    )
                    status_code = HTTPStatus.SERVICE_UNAVAILABLE
                req.request_finish(FINISH_ABORT(message, status_code=status_code))
                reqs_to_abort.append(req)
                logger.warning(
                    "retract_decode: aborted request %s: %s", req.rid, message
                )

        if len(sorted_indices) <= 1 and not self.check_decode_mem(
            selected_indices=sorted_indices
        ):
            # Even the last remaining request cannot fit in memory.
            # Instead of crashing the scheduler, gracefully abort it.
            last_idx = sorted_indices.pop()
            last_req = self.reqs[last_idx]
            last_req.request_finish(
                FINISH_ABORT(
                    "Out of memory even after retracting all other requests "
                    "in the decode batch. Aborting the last request.",
                    status_code=HTTPStatus.INTERNAL_SERVER_ERROR,
                )
            )
            reqs_to_abort.append(last_req)
            if last_req.beam_group is not None:
                free_beam_member_rows(
                    last_req, self.req_to_token_pool, self.token_to_kv_pool_allocator
                )
            self.release_req(last_idx, 0, request_retirer, offload_kv=False)
            logger.warning(
                "retract_decode: aborted last request %s due to OOM", last_req.rid
            )

        self.filter_batch(keep_indices=sorted_indices)

        # Reqs in batch are filtered
        new_estimate_ratio = (
            NewTokenRatioTracker.estimate_new_token_ratio_after_retract(self.reqs)
        )

        return retracted_reqs, new_estimate_ratio, reqs_to_abort

    @staticmethod
    def _get_decode_retraction_order(reqs: List[Req]) -> List[int]:
        """Return indices ordered from most-preferred to least-preferred to keep.

        The retraction loop pops from the end of this list, so the least-preferred
        request is retracted first.
        """
        sorted_indices = list(range(len(reqs)))

        # TODO(lsyin): improve retraction policy for radix cache

        def length_key(req: Req) -> Tuple[int, int]:
            return (len(req.output_ids), -len(req.origin_input_ids))

        if get_schedule().retraction_policy == "priority":
            priority_sign = (
                1 if get_schedule().schedule_low_priority_values_first else -1
            )

            def retraction_key(req: Req) -> Tuple[int, int, int]:
                priority = req.priority
                if priority is None:
                    priority = (
                        sys.maxsize
                        if get_schedule().schedule_low_priority_values_first
                        else -sys.maxsize - 1
                    )
                return (priority * (-priority_sign), *length_key(req))

            sorted_indices.sort(
                key=lambda i: retraction_key(reqs[i]),
                reverse=True,
            )
            return sorted_indices

        sorted_indices.sort(
            key=lambda i: length_key(reqs[i]),
            reverse=True,
        )
        return sorted_indices

    def release_req(
        self,
        idx: int,
        remaing_req_count: int,
        request_retirer: RequestRetirer,
        offload_kv: bool = True,
    ) -> bool:
        return release_req(
            req=self.reqs[idx],
            remaing_req_count=remaing_req_count,
            tree_cache=self.tree_cache,
            request_retirer=request_retirer,
            offload_kv=offload_kv,
        )

    def prepare_encoder_info_decode(self):
        # Reset the encoder cached status
        self.encoder_cached = [True] * len(self.reqs)

    def prepare_for_idle(self):
        self.forward_mode = ForwardMode.IDLE
        self.input_ids = torch.empty(0, dtype=torch.int64, device=self.device)
        self.seq_lens = torch.empty(0, dtype=torch.int64, device=self.device)
        self.seq_lens_cpu = torch.empty(0, dtype=torch.int64)
        self.orig_seq_lens = torch.empty(0, dtype=torch.int32, device=self.device)
        self.out_cache_loc = torch.empty(0, dtype=torch.int64, device=self.device)
        self.req_pool_indices = torch.empty(0, dtype=torch.int64, device=self.device)
        self.req_pool_indices_cpu = torch.empty(0, dtype=torch.int64)
        self.seq_lens_sum = 0
        self.extend_num_tokens = 0
        self.sampling_info = SamplingBatchInfo(
            vocab_size=self.model_config.vocab_size, device=self.device
        )
        # Workers launch some idle batches themselves, without the scheduler's builds.
        self.sampling_info.set_launch_state(
            [], SamplingRows.empty(self.device), num_prefill_rows=0
        )

    def _alloc_tracking_slots(self, candidates: List[Tuple[Req, int]]) -> List[bool]:
        return alloc_tracking_slots(
            kv_storage_of(self.req_to_token_pool, self.token_to_kv_pool_allocator),
            self.token_to_kv_pool_allocator.state,
            candidates,
            self.tree_cache,
        )

    def mamba_lazy_prealloc_at_boundary(
        self, track_mask_cpu: torch.Tensor
    ) -> torch.Tensor:
        """Give each request at a track boundary a second ping-pong slot, so the
        forward writes the new snapshot there and never into the keep slot;
        mamba_lazy_post_decode_at_boundary frees the old one after the step.

        A request that gets no slot even after eviction has its bit cleared in
        the returned track mask: nothing is written, and the keep slot keeps the
        checkpoint at mamba_last_track_seqlen.
        """
        track_mask_cpu = track_mask_cpu.clone()
        rows = []
        for i, (req, at_boundary) in enumerate(zip(self.reqs, track_mask_cpu.tolist())):
            assert req.kv.mamba_ping_pong_track_buffer is not None
            other_idx = 1 - req.kv.mamba_next_track_idx
            if at_boundary and req.kv.mamba_ping_pong_empty[other_idx]:
                rows.append((i, req, other_idx))
            elif at_boundary:
                # A held other slot means the previous boundary's
                # post-processing (which frees it) has not run yet under overlap.
                track_mask_cpu[i] = False
        took = self._alloc_tracking_slots([(req, pos) for _, req, pos in rows])
        storage = kv_storage_of(self.req_to_token_pool, self.token_to_kv_pool_allocator)
        for (i, req, other_idx), ok in zip(rows, took):
            if ok:
                storage.advance(req, tracking=TrackingAdvance(next_position=other_idx))
            else:
                track_mask_cpu[i] = False
        return track_mask_cpu

    def mamba_lazy_undo_prealloc_at_boundary(self):
        """Give back the slots mamba_lazy_prealloc_at_boundary handed this decode
        batch before it rides a mixed forward, which writes no decode track state
        and whose result path never frees them."""
        if self.mamba_track_mask_cpu is None:
            return
        storage = kv_storage_of(self.req_to_token_pool, self.token_to_kv_pool_allocator)
        for req, at_boundary in zip(self.reqs, self.mamba_track_mask_cpu):
            if not at_boundary:
                continue
            next_idx = req.kv.mamba_next_track_idx
            storage.advance(
                req,
                tracking=TrackingAdvance(
                    next_position=1 - next_idx, release_positions=(next_idx,)
                ),
            )

    def mamba_lazy_spec_prepare(self, mamba_track_interval: int, max_draft_tokens: int):
        """Spec counterpart of mamba_lazy_prealloc_at_boundary.

        The accept length is unknown here, so a request whose next boundary is
        reachable gets a pending slot without moving mamba_next_track_idx; the
        verify writes it only on a real crossing, and _mamba_lazy_spec_update
        promotes it. The per-request positions are stored on the batch, which
        the result queue copies.
        """
        track_positions: List[int] = []
        rows = []
        for i, req in enumerate(self.reqs):
            assert req.kv.mamba_ping_pong_track_buffer is not None
            if req.bidir_prefix_len >= 0:
                # No slot (-1): a verify must not overwrite the state-block checkpoint.
                track_positions.append(-1)
                continue
            if not mamba_lazy_spec_in_window(
                req, mamba_track_interval, max_draft_tokens
            ):
                # No crossing reachable: the scatter mask stays -1, the
                # position is never written.
                track_positions.append(req.kv.mamba_next_track_idx)
                continue
            other_idx = 1 - req.kv.mamba_next_track_idx
            if req.kv.mamba_ping_pong_empty[other_idx]:
                rows.append((i, req, other_idx))
            track_positions.append(other_idx)
        took = self._alloc_tracking_slots([(req, pos) for _, req, pos in rows])
        # On failure the crossing's snapshot has no slot (-1), so the keep slot
        # still holds the checkpoint at mamba_last_track_seqlen.
        for (i, _, _), ok in zip(rows, took):
            if not ok:
                track_positions[i] = -1
        self.mamba_lazy_spec_track_positions_cpu = track_positions

    def prepare_for_decode(self):
        self.forward_mode = ForwardMode.DECODE
        self.mamba_track_seqlens_cpu = None
        self.mamba_prefill_track_mask_cpu = None
        # Decode embeds the last output token via embed_tokens; clear the stale
        # prefill-time tensors so they don't leak into ForwardBatch.
        self.input_embeds = None
        self.replace_embeds = None
        self.replace_positions = None

        self.mamba_cow_src_indices = None
        self.mamba_cow_dst_indices = None
        self.mamba_clear_indices = None

        if not self.spec_algorithm.is_none():
            # Spec decoding owns decode preparation (allocation, seq-lens bookkeeping).
            from sglang.srt.speculative.spec_utils import spec_prepare_for_decode

            self.mamba_track_mask_cpu = None
            self.mamba_track_mask_next_cpu = None
            self.mamba_decode_batch_idx_cpu = None
            spec_prepare_for_decode(self)
            return

        # Beam member rows ride this decode batch: append them to the row
        # tensors before allocation so alloc_for_decode covers them too.
        strip_beam_tail(self)
        append_beam_tail(self)

        # input_ids is set at end of previous run_batch (placeholder for
        # overlap; next_token_ids cast for non-overlap).

        if self.model_config.is_encoder_decoder:
            self.prepare_encoder_info_decode()

        # Allocate memory (DSV4-NPU c{4,128}_state alloc lens are computed inside
        # the allocator, triggered from mem_cache/common.py.)
        self.out_cache_loc = alloc_for_decode(self, token_per_req=1)

        for req in self.reqs:
            req.decode_batch_idx += 1

        # New-tensor avoids racing model_worker_batch refs queued for
        # overlap forward.
        self.seq_lens = self.seq_lens + 1
        self.seq_lens_cpu = self.seq_lens_cpu + 1
        self.orig_seq_lens = self.orig_seq_lens + 1
        # Sum is recomputed lazily by ForwardBatch.init_new.
        self.seq_lens_sum = None

        if self.hisparse_coordinator is not None:
            self.hisparse_coordinator.map_last_loc_to_buffer(
                self.seq_lens,
                self.out_cache_loc,
                self.req_pool_indices,
                self.seq_lens_cpu,
                self.req_pool_indices_cpu,
            )

        if get_exec().mamba.enable_mamba_decode_tracking:
            mamba_track_interval = mamba_track_grid(self.tree_cache.page_size)
            track_remainders_cpu = self.seq_lens_cpu % mamba_track_interval
            track_mask_cpu = track_remainders_cpu == 0
            if self.has_bidir_reqs and track_mask_cpu.any():
                for i, req in enumerate(self.reqs):
                    if req.bidir_prefix_len >= 0:
                        track_mask_cpu[i] = False

            if len(self.reqs) == 0:
                self.mamba_track_indices = torch.empty(
                    (0,), dtype=torch.int64, device=self.device
                )
                self.mamba_track_buffer_indices = []
            else:
                if get_exec().mamba.enable_mamba_extra_buffer_lazy:
                    track_mask_cpu = self.mamba_lazy_prealloc_at_boundary(
                        track_mask_cpu
                    )
                set_mamba_track_indices_from_reqs(self)

            self.mamba_track_mask_cpu = track_mask_cpu.tolist()
            if get_schedule().launches_before_result:
                track_mask_next = track_remainders_cpu == mamba_track_interval - 1
                if self.has_bidir_reqs and track_mask_next.any():
                    for i, req in enumerate(self.reqs):
                        if req.bidir_prefix_len >= 0:
                            track_mask_next[i] = False
                self.mamba_track_mask_next_cpu = track_mask_next.tolist()
            else:
                self.mamba_track_mask_next_cpu = None
            # ScheduleBatch.copy() snapshots the list of requests, but the Req
            # objects remain shared. The next overlapped decode can therefore
            # advance their counters before this batch's result is processed.
            self.mamba_decode_batch_idx_cpu = [
                req.decode_batch_idx for req in self.reqs
            ]
            # async H2D
            self.mamba_track_mask = track_mask_cpu.pin_memory().to(
                device=self.device, non_blocking=True
            )
        elif self.mamba_track_mask is not None or self.mamba_track_mask_cpu is not None:
            # An intact prefill batch can still point at its prompt checkpoint.
            self.mamba_track_mask = None
            self.mamba_track_indices = None
            self.mamba_track_seqlens = None
            self.mamba_track_buffer_indices = None
            self.mamba_track_mask_cpu = None
            self.mamba_track_mask_next_cpu = None
            self.mamba_decode_batch_idx_cpu = None

    def filter_batch(
        self,
        reqs_to_exclude: Optional[Union[Req, List[Req]]] = None,
        keep_indices: Optional[List[int]] = None,
    ):
        strip_beam_tail(self)
        if keep_indices is None:
            if isinstance(reqs_to_exclude, Req):
                excluded_ids = {id(reqs_to_exclude)}
            else:
                excluded_ids = {id(req) for req in reqs_to_exclude or ()}
            keep_indices = [
                i
                for i, req in enumerate(self.reqs)
                if not req.finished()
                and not beam_launch_complete(req)
                and id(req) not in excluded_ids
            ]

        if keep_indices is None or len(keep_indices) == 0:
            # Filter out all requests. Stale tensors are left as-is: is_empty()
            # keys off reqs, so callers drop the batch before a forward reads them.
            self.reqs = []
            self.has_bidir_reqs = False
            # Release the requests the decode rows hold.
            self.decode_rows = None
            self.return_hidden_states = False
            self.return_hidden_states_mode = CaptureHiddenMode.NULL
            return

        if len(keep_indices) == len(self.reqs):
            # No need to filter
            return

        keep_indices_device = direct_load_back_ints_to_device(
            keep_indices, self.device, non_blocking=True
        )

        if self.model_config.is_encoder_decoder:
            self.encoder_lens = self.encoder_lens[keep_indices_device]
            self.encoder_lens_cpu = [self.encoder_lens_cpu[i] for i in keep_indices]

        self.reqs = [self.reqs[i] for i in keep_indices]
        if self.multimodal_inputs is not None:
            self.multimodal_inputs = [self.multimodal_inputs[i] for i in keep_indices]
        self.req_pool_indices = self.req_pool_indices[keep_indices_device]
        self.req_pool_indices_cpu = self.req_pool_indices_cpu[keep_indices]
        self.seq_lens = self.seq_lens[keep_indices_device]
        self.orig_seq_lens = self.orig_seq_lens[keep_indices_device]
        self.out_cache_loc = None
        # Sum is recomputed lazily by ForwardBatch.init_new.
        self.seq_lens_sum = None

        if self.input_ids is not None:
            self.input_ids = self.input_ids[keep_indices_device]
        # Optional under no-verify-sync; resolve_seq_lens repopulates before forward.
        if self.seq_lens_cpu is not None:
            self.seq_lens_cpu = self.seq_lens_cpu[keep_indices]

        self.mamba_track_indices = None
        self.mamba_track_buffer_indices = None
        self.mamba_track_mask = None
        self.mamba_track_seqlens = None
        self.mamba_track_seqlens_cpu = None
        self.mamba_prefill_track_mask_cpu = None
        self.mamba_track_mask_cpu = None
        self.mamba_track_mask_next_cpu = None
        self.mamba_decode_batch_idx_cpu = None
        self.mamba_lazy_spec_track_positions_cpu = None
        self.mamba_cow_src_indices = None
        self.mamba_cow_dst_indices = None
        self.mamba_clear_indices = None
        self.return_logprob = any(req.return_logprob for req in self.reqs)
        if self.return_logprob:
            self.top_logprobs_nums = [self.top_logprobs_nums[i] for i in keep_indices]
            self.token_ids_logprobs = [self.token_ids_logprobs[i] for i in keep_indices]
        else:
            self.top_logprobs_nums = None
            self.token_ids_logprobs = None

        self.has_grammar = any(req.grammar for req in self.reqs)
        self.has_bidir_reqs = self.has_bidir_reqs and any(
            req.bidir_prefix_len >= 0 for req in self.reqs
        )
        self.return_hidden_states_mode = get_batch_return_hidden_states_mode(self.reqs)
        self.return_hidden_states = self.return_hidden_states_mode.need_capture()

        if self.spec_info:
            self.spec_info.filter_batch(
                new_indices=keep_indices_device,
                new_indices_cpu=keep_indices,
            )

    def merge_batch(self, other: ScheduleBatch):
        strip_beam_tail(self)
        strip_beam_tail(other)

        # Encoder-decoder infos
        if self.model_config.is_encoder_decoder:
            self.encoder_lens = torch.cat([self.encoder_lens, other.encoder_lens])
            self.encoder_lens_cpu = self.encoder_lens_cpu + other.encoder_lens_cpu
        self.req_pool_indices = torch.cat(
            [self.req_pool_indices, other.req_pool_indices]
        )
        self.req_pool_indices_cpu = torch.cat(
            [self.req_pool_indices_cpu, other.req_pool_indices_cpu]
        )
        self.seq_lens = torch.cat([self.seq_lens, other.seq_lens])
        self.orig_seq_lens = torch.cat([self.orig_seq_lens, other.orig_seq_lens])
        self.out_cache_loc = None
        # Sum is recomputed lazily by ForwardBatch.init_new.
        self.seq_lens_sum = None
        # Cat only when both sides hold a real token tensor; otherwise drop to
        # None and let resolve_forward_inputs rebuild from the merged
        # req_pool_indices. Mismatch arises e.g. with spec_v1, which keeps its
        # tensor while a relay-staged side is None -- there the worker rebuilds.
        if self.input_ids is not None and other.input_ids is not None:
            self.input_ids = torch.cat([self.input_ids, other.input_ids])
        else:
            self.input_ids = None
        # Optional under no-verify-sync; drop the mirror if either side absent.
        if self.seq_lens_cpu is None or other.seq_lens_cpu is None:
            self.seq_lens_cpu = None
        else:
            self.seq_lens_cpu = torch.cat([self.seq_lens_cpu, other.seq_lens_cpu])
        self.mamba_track_indices = None
        self.mamba_track_buffer_indices = None
        self.mamba_track_mask = None
        self.mamba_track_seqlens = None
        self.mamba_track_seqlens_cpu = None
        self.mamba_prefill_track_mask_cpu = None
        self.mamba_track_mask_cpu = None
        self.mamba_track_mask_next_cpu = None
        self.mamba_decode_batch_idx_cpu = None
        self.mamba_lazy_spec_track_positions_cpu = None
        if self.return_logprob and other.return_logprob:
            self.top_logprobs_nums = self.top_logprobs_nums + other.top_logprobs_nums
            self.token_ids_logprobs = self.token_ids_logprobs + other.token_ids_logprobs
        elif self.return_logprob:
            self.top_logprobs_nums = self.top_logprobs_nums + [0] * len(other.reqs)
            self.token_ids_logprobs = self.token_ids_logprobs + [None] * len(other.reqs)
        elif other.return_logprob:
            self.top_logprobs_nums = [0] * len(self.reqs) + other.top_logprobs_nums
            self.token_ids_logprobs = [None] * len(self.reqs) + other.token_ids_logprobs
        self.reqs = self.reqs + other.reqs
        if self.multimodal_inputs is not None:
            self.multimodal_inputs = self.multimodal_inputs + other.multimodal_inputs

        self.return_logprob = self.return_logprob or other.return_logprob
        self.has_grammar = self.has_grammar or other.has_grammar
        self.has_bidir_reqs = self.has_bidir_reqs or other.has_bidir_reqs
        self.return_hidden_states_mode = max(
            self.return_hidden_states_mode, other.return_hidden_states_mode
        )
        self.return_hidden_states = self.return_hidden_states_mode.need_capture()
        self.is_prefill_only = self.is_prefill_only and other.is_prefill_only

        if self.spec_info:
            self.spec_info.merge_batch(other.spec_info)

    def copy(self):
        # Only contain fields that will be used by process_batch_result.
        # Shallow-copy the reqs list as a defensive snapshot. filter_batch and
        # merge_batch historically mutated the list in place; they now rebind
        # new lists, but the slice stays so this snapshot never aliases the
        # original.
        return ScheduleBatch(
            reqs=self.reqs[:],
            launched_reqs=self.launched_reqs,
            chunked_req=self.chunked_req,
            pp_linker_load=self.pp_linker_load,
            extend_lens=self.extend_lens,
            prefix_lens=self.prefix_lens,
            req_to_token_pool=self.req_to_token_pool,
            token_to_kv_pool_allocator=self.token_to_kv_pool_allocator,
            req_pool_indices=self.req_pool_indices,
            req_pool_indices_cpu=self.req_pool_indices_cpu,
            model_config=self.model_config,
            forward_mode=self.forward_mode,
            out_cache_loc=self.out_cache_loc,
            return_logprob=self.return_logprob,
            has_grammar=self.has_grammar,
            has_bidir_reqs=self.has_bidir_reqs,
            return_hidden_states=self.return_hidden_states,
            return_hidden_states_mode=self.return_hidden_states_mode,
            decoding_reqs=self.decoding_reqs,
            spec_algorithm=self.spec_algorithm,
            spec_info=self.spec_info,
            dp_spec_prefill_coordination_metadata=self.dp_spec_prefill_coordination_metadata,
            dp_spec_prefill_coordination_applied=self.dp_spec_prefill_coordination_applied,
            global_num_tokens=self.global_num_tokens,
            global_num_tokens_for_logprob=self.global_num_tokens_for_logprob,
            can_run_decode_cuda_graph=self.can_run_decode_cuda_graph,
            can_run_dp_draft_cuda_graph=self.can_run_dp_draft_cuda_graph,
            can_run_dp_prefill_cuda_graph=self.can_run_dp_prefill_cuda_graph,
            dp_prefill_cuda_graph_max_prefix_len=self.dp_prefill_cuda_graph_max_prefix_len,
            is_extend_in_batch=self.is_extend_in_batch,
            is_prefill_only=self.is_prefill_only,
            seq_lens_cpu=self.seq_lens_cpu,
            mamba_track_indices=self.mamba_track_indices,
            mamba_track_buffer_indices=self.mamba_track_buffer_indices,
            mamba_track_mask=self.mamba_track_mask,
            mamba_track_seqlens=self.mamba_track_seqlens,
            mamba_track_seqlens_cpu=self.mamba_track_seqlens_cpu,
            mamba_prefill_track_mask_cpu=self.mamba_prefill_track_mask_cpu,
            mamba_track_mask_cpu=self.mamba_track_mask_cpu,
            mamba_track_mask_next_cpu=self.mamba_track_mask_next_cpu,
            mamba_decode_batch_idx_cpu=self.mamba_decode_batch_idx_cpu,
            mamba_lazy_spec_track_positions_cpu=self.mamba_lazy_spec_track_positions_cpu,
            dp_cooperation_info=self.dp_cooperation_info,
            dp_balance_stats=self.dp_balance_stats,
            prefill_stats=self.prefill_stats,
            forward_iter=self.forward_iter,
            launch_ts=self.launch_ts,
            after_idle_gap=self.after_idle_gap,
            dp_step_id=self.dp_step_id,
            extend_num_tokens=self.extend_num_tokens,
        )

    def _window_eviction_trigger(self, eviction_interval: int):
        """Pick this forward's per-request window eviction trigger, and the
        interval each window then checks its own cursor against.

        Default: a window evicts only once >= eviction_interval tokens have
        slid out of it, amortizing eviction work while keeping each request's
        overshoot within the interval the pool budget reserves; every window
        gates on its own cursor. Gating on accumulated tokens rather than an
        iteration-counter phase cannot starve, because seqlen progress is
        monotonic per KV handle.

        Aiter MegaMoE DSV4 keeps the older forward-interval cadence instead:
        per-request token gating synchronizes SWA pressure across DP ranks and
        triggers a retraction / re-prefill storm at high concurrency.
        """
        if windows_retire_by_forward():
            due_this_forward = (self.forward_iter or 0) % eviction_interval == 0
            return (lambda req: due_this_forward), 1
        windows = self.tree_cache.window_lengths()
        return (
            lambda req: any(
                req.seqlen - 1 - window
                >= req.kv.get_evicted_seqlen(sub_pool) + eviction_interval
                for sub_pool, window in windows
            )
        ), eviction_interval

    def maybe_evict_swa(self):
        if self.tree_cache.supports_swa():
            retain_window = self.tree_cache.swa_retain_window
            # With several windows each checks its own cursors and prefix locks.
            several_windows = len(self.tree_cache.window_sub_pools()) > 1

            release_leaf_lock = envs.SGLANG_OPT_RELEASE_PREFILL_SWA.get() and hasattr(
                self.tree_cache, "release_swa_prefix_lock"
            )

            eviction_interval = max(1, envs.SGLANG_SWA_EVICTION_INTERVAL.get())
            window_evict_due, window_interval = self._window_eviction_trigger(
                eviction_interval
            )
            self.token_to_kv_pool_allocator.free_group_begin()
            for idx, req in enumerate(self.reqs):
                if self.forward_mode.is_decode():
                    # In overlap scheduler, we cannot evict swa when
                    # req.decode_batch_idx == 0 since the prev extend batch is
                    # still running. `_window_eviction_trigger` owns the rest.
                    if (
                        req.decode_batch_idx >= 1
                        and req.kv.holds_kv
                        and window_evict_due(req)
                    ):
                        # Each window rechecks its own cursor against
                        # ``window_interval``.
                        self._evict_swa(
                            req, req.seqlen - 1, eviction_interval=window_interval
                        )

                    # Past the retain window the request no longer reads its prefill's
                    # SWA; release that part of the tree lock so SWA LRU can reclaim it.
                    if release_leaf_lock and (
                        several_windows or req.decode_batch_idx >= retain_window
                    ):
                        self.tree_cache.release_swa_prefix_lock(req)
                elif (
                    self.forward_mode.is_extend()
                    and not self.tree_cache.supports_prefix_sharing()
                ):
                    pre_len = self.prefix_lens[idx]
                    if get_schedule().launches_before_result:
                        # In chunked prefill case, when the second extend batch is scheduling, the first extend batch is still running, so we cannot evict swa tokens
                        if req.extend_batch_idx < 2:
                            continue
                        else:
                            pre_len = (
                                pre_len - get_schedule().chunked_prefill_size
                                if get_schedule().chunked_prefill_size > 0
                                else pre_len
                            )
                            self._evict_swa(req, pre_len)
                    else:
                        self._evict_swa(req, pre_len)
                elif (
                    self.forward_mode.is_extend()
                    and req.kv.holds_kv
                    and req.session is not None
                    and req.session.streaming
                ):
                    # A streaming session chunk extends the session's own row on a
                    # prefix-sharing cache; it retires SWA behind the window as decode
                    # does, otherwise a long session holds every SWA row it wrote and
                    # concurrent sessions exhaust the SWA pool. Later chunks of a plain
                    # chunked prefill also hold their row but keep their SWA until
                    # decode. Under overlap the previous extend of this row may still
                    # be in flight.
                    pre_len = self.prefix_lens[idx]
                    chunk = get_schedule().chunked_prefill_size
                    if get_schedule().launches_before_result and chunk > 0:
                        pre_len -= chunk
                    self._evict_swa(req, pre_len)
            self.token_to_kv_pool_allocator.free_group_end()

    def _evict_swa(self, req: Req, pre_len: int, *, eviction_interval: int = 1):
        assert self.tree_cache.supports_swa(), "prefix cache must support swa"
        retire_window(
            req, pre_len, self.tree_cache, eviction_interval=eviction_interval
        )

    def __str__(self):
        return (
            f"ScheduleBatch(forward_mode={self.forward_mode.name if self.forward_mode else 'None'}, "
            f"#req={(len(self.reqs))})"
        )


@lru_cache(maxsize=None)
def schedule_batch_field_names(cls: type) -> Tuple[str, ...]:
    """The dataclass field names of a ScheduleBatch class, computed once."""
    return tuple(f.name for f in dataclasses.fields(cls))


@lru_cache(maxsize=None)
def _schedule_batch_field_getter(cls: type):
    return operator.itemgetter(*schedule_batch_field_names(cls))


def schedule_batch_field_values(batch: ScheduleBatch) -> tuple:
    """Every field value of ``batch``, in field order (the per-step snapshot of the
    overlap scheduler), read in one C-level call."""
    try:
        return _schedule_batch_field_getter(type(batch))(batch.__dict__)
    except KeyError:
        # Preserve class-level dataclass defaults when a sparse instance omitted a field.
        names = schedule_batch_field_names(type(batch))
        return tuple(getattr(batch, name, None) for name in names)


class NextBatchPlan(msgspec.Struct):
    batch_to_run: Optional[ScheduleBatch]
    running_batch: ScheduleBatch
