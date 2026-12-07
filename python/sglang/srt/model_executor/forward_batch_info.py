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
Store information about a forward batch.

The following is the flow of data structures for a batch:

ScheduleBatch -> ForwardBatch

- ScheduleBatch is managed by `scheduler.py::Scheduler`.
  It contains high-level scheduling data. Most of the data is on the CPU.
- ForwardBatch is managed by `model_runner.py::ModelRunner`.
  It contains low-level tensor data. Most of the data consists of GPU tensors.
  It is constructed directly from a ScheduleBatch by `ForwardBatch.init_new`.
"""

from __future__ import annotations

import hashlib
import warnings
from dataclasses import dataclass
from functools import lru_cache
from math import lcm
from typing import (
    TYPE_CHECKING,
    Any,
    ClassVar,
    Dict,
    List,
    Optional,
    Sequence,
    Set,
    Tuple,
    Union,
)

import torch

from sglang.kernels.ops.attention.clamp_position import clamp_position
from sglang.kernels.ops.attention.position import compute_position_triton
from sglang.kernels.ops.memory.small_copy import write_host_ints
from sglang.srt.configs.hybrid_arch import mambaish_config
from sglang.srt.distributed.utils import all_gather_single
from sglang.srt.environ import envs
from sglang.srt.kv_canary.req_to_expected_token_ids_manager import (
    compute_req_all_ids_info,
)
from sglang.srt.layers.dp_attention import (
    DpPaddingMode,
    dp_slot_in,
    set_dp_buffer_len_from_batch,
    set_is_extend_in_batch,
    world_dp_gather_enabled,
)
from sglang.srt.model_executor.forward_batch_deepseek_mha_mixin import (
    ForwardBatchDeepSeekMHAMixin,
)
from sglang.srt.model_executor.forward_mode import CaptureHiddenMode, ForwardMode
from sglang.srt.runtime_context import (
    get_disagg,
    get_exec,
    get_flags,
    get_lora,
    get_memory,
    get_parallel,
    get_spec,
    mamba_cache_chunk_size,
)
from sglang.srt.speculative.spec_info import SpecInputType
from sglang.srt.true_on_policy import is_true_on_policy_enabled
from sglang.srt.utils import (
    is_cpu,
    is_hip,
    is_mlu,
    is_npu,
    support_triton,
)
from sglang.srt.utils.common import ceil_align
from sglang.srt.utils.device import (
    async_h2d_stack,
    is_cuda,
    is_pin_memory_available,
)

if TYPE_CHECKING:
    from sglang.srt.beam_search.forward_inputs import BeamForwardInputs
    from sglang.srt.configs.model_config import ModelConfig
    from sglang.srt.layers.cp.base import BaseContextParallelMetadata
    from sglang.srt.layers.dcp.metadata import DecodeContextParallelMetadata
    from sglang.srt.layers.engram_staging import StagedRows
    from sglang.srt.layers.layer_boundary.residual.stream import ResidualStream
    from sglang.srt.layers.logits_processor import LogitsProcessorOutput
    from sglang.srt.managers.req_types import MultimodalInputs, TokenIdRows
    from sglang.srt.managers.schedule_batch import ScheduleBatch
    from sglang.srt.mem_cache.kv.alloc.iteration_ids import Cols, IterationIds
    from sglang.srt.model_executor.model_runner import ModelRunner
    from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo
    from sglang.srt.speculative.ragged_verify import RaggedVerifyLayout
    from sglang.srt.speculative.spec_info import SpecInput, SpeculativeAlgorithm
    from sglang.srt.state_capturer.routed_experts_store import ForcingBatch

# Warn-once flag for the deprecated skip_attn_backend_init kwarg; see
# ForwardBatch.apply_deprecated_skip_attn_backend_init.
_skip_attn_backend_init_warned = False

_is_npu = is_npu()
_is_cpu = is_cpu()
_is_cuda = is_cuda()
_is_hip = is_hip()


def _build_forward_token_modalities(
    mm_inputs: Optional[List[MultimodalInputs]],
    extend_prefix_lens: Optional[List[int]],
    extend_seq_lens: Optional[List[int]],
    num_tokens: int,
    device: torch.device,
) -> Optional[torch.Tensor]:
    if not mm_inputs or extend_prefix_lens is None or extend_seq_lens is None:
        return None
    if not (len(mm_inputs) == len(extend_prefix_lens) == len(extend_seq_lens)):
        raise ValueError(
            "Multimodal metadata batch dimensions do not match: "
            f"mm_inputs={len(mm_inputs)}, prefixes={len(extend_prefix_lens)}, "
            f"extend_lens={len(extend_seq_lens)}"
        )

    if sum(extend_seq_lens) != num_tokens:
        raise ValueError(
            "Multimodal token metadata does not match the forward batch: "
            f"metadata_tokens={sum(extend_seq_lens)}, forward_tokens={num_tokens}"
        )

    # Each item's offsets give its tokens' modality; every other token is text (0).
    modalities = None
    batch_start = 0
    for mm_input, prefix_len, extend_len in zip(
        mm_inputs, extend_prefix_lens, extend_seq_lens
    ):
        end = prefix_len + extend_len
        for item in mm_input.mm_items if mm_input is not None else ():
            for span_start, span_end in item.offsets or ():
                lo, hi = max(span_start, prefix_len), min(span_end + 1, end)
                if lo < hi:
                    if modalities is None:
                        modalities = [0] * num_tokens
                    lo, hi = (
                        batch_start + lo - prefix_len,
                        batch_start + hi - prefix_len,
                    )
                    modalities[lo:hi] = [item.modality.value] * (hi - lo)
        batch_start += extend_len

    if modalities is None:
        return None
    return torch.tensor(
        modalities,
        dtype=torch.int8,
        pin_memory=is_pin_memory_available(device),
    ).to(device, non_blocking=True)


# write_host_ints passes every value as a kernel argument; one launch carries at
# most this many, so its arguments stay far below the kernel parameter limit.
_HOST_INTS_PER_LAUNCH = 256


def _host_ints_to_device(values: List[int], dtype: torch.dtype, device) -> torch.Tensor:
    """A 1-D ``dtype`` CUDA tensor holding ``values``, written by kernels that take
    the values as arguments. Unlike a pinned host-to-device copy, the write never
    queues on a copy engine behind bulk host-to-device transfers.

    The kernel writes a buffer padded to a power of two (or to whole launches past
    one launch), so a varying length compiles a bounded set of kernels; the
    result is the buffer's leading ``len(values)`` elements.
    """
    n = len(values)
    if n == 0:
        return torch.empty(0, dtype=dtype, device=device)
    if n <= _HOST_INTS_PER_LAUNCH:
        size = 1 << (n - 1).bit_length()
    else:
        size = -(-n // _HOST_INTS_PER_LAUNCH) * _HOST_INTS_PER_LAUNCH
    padded = list(values) + [0] * (size - n)
    out = torch.empty(size, dtype=dtype, device=device)
    for start in range(0, size, _HOST_INTS_PER_LAUNCH):
        stop = min(start + _HOST_INTS_PER_LAUNCH, size)
        write_host_ints((out[start:stop],), (padded[start:stop],))
    return out[:n]


def direct_load_back_ints_to_device(values, device, *, non_blocking=None):
    if (
        is_cuda()
        and torch.device(device).type == "cuda"
        and get_disagg().disaggregation_mode == "decode"
        and get_disagg().disaggregation_decode_host_receive_threshold < 1
        and get_memory().hicache_io_backend == "direct"
    ):
        return _host_ints_to_device(values, torch.int64, device)
    pin = is_pin_memory_available(device)
    return torch.tensor(values, dtype=torch.int64, pin_memory=pin).to(
        device, non_blocking=pin if non_blocking is None else non_blocking
    )


def _kernel_writes_metadata(device) -> bool:
    """Whether kernels write the forward's small metadata instead of pinned
    host-to-device copies: SGLANG_ENABLE_MLP_SYNC_METADATA_FILL, on CUDA."""
    return (
        envs.SGLANG_ENABLE_MLP_SYNC_METADATA_FILL.get()
        and torch.device(device).type == "cuda"
    )


def write_mlp_sync_counts(
    dsts: Sequence[torch.Tensor],
    values: Sequence[Sequence[int]],
) -> None:
    """Write per-rank host token counts into device tensors without stream sync."""
    if not dsts:
        return
    device = dsts[0].device
    if _kernel_writes_metadata(device):
        # One kernel writes all count tensors: a pinned host-to-device copy
        # would queue on the copy engine behind bulk transfers (such as host KV
        # restores) and hold up this forward.
        write_host_ints(tuple(dsts), tuple(values))
    else:
        pin_memory = is_pin_memory_available(device)
        for dst, row in zip(dsts, values, strict=True):
            dst.copy_(
                torch.tensor(row, dtype=torch.int64, pin_memory=pin_memory),
                non_blocking=pin_memory,
            )


def _maybe_build_forward_token_modalities(
    model_config: ModelConfig,
    mm_inputs: Optional[List[MultimodalInputs]],
    extend_prefix_lens: Optional[List[int]],
    extend_seq_lens: Optional[List[int]],
    num_tokens: int,
    device: torch.device,
) -> Optional[torch.Tensor]:
    if not model_config.requires_mm_token_modalities:
        return None
    return _build_forward_token_modalities(
        mm_inputs,
        extend_prefix_lens,
        extend_seq_lens,
        num_tokens,
        device,
    )


def _mega_moe_materializes_idle_rank(batch: ForwardBatch) -> bool:
    """Whether aiter MegaMoE needs this idle rank to carry a token anyway.

    MegaMoE's dispatch is rank-synchronous: when the batch is globally a
    prefill, a rank with nothing to do still has to enter the collective, so it
    runs a fabricated one-token extend instead of sitting the forward out.
    """
    return bool(
        _is_hip
        and envs.SGLANG_AITER_MEGA_RANK_SYNC.get()
        and batch.is_extend_in_batch
        and batch.forward_mode.is_idle()
    )


def _elastic_should_preserve_local_token_counts(
    *,
    model_runner: ModelRunner,
    dp_padding_mode: DpPaddingMode,
    global_num_tokens: List[int],
) -> bool:
    if not getattr(model_runner, "enable_elastic_ep", False):
        return False
    if not world_dp_gather_enabled():
        return False
    if not dp_padding_mode.is_max_len():
        return False
    if len(global_num_tokens) <= 1:
        return False

    uneven_token_count = len(set(global_num_tokens)) > 1
    return uneven_token_count


def _dspark_fixed_block_alignment(
    batch: ForwardBatch,
    model_runner: ModelRunner,
    attn_tp_size: int,
    sync_group_size: int,
) -> Optional[int]:
    """Align DSpark blocks using only rank-invariant state so DP counts agree."""
    if batch.spec_algorithm is None or not batch.spec_algorithm.is_dspark():
        return None
    if batch.is_extend_in_batch and not batch.dp_spec_prefill_coordination_applied:
        return None
    is_draft_worker = bool(getattr(model_runner, "is_draft_worker", False))
    if not is_draft_worker:
        from sglang.srt.speculative.ragged_verify import (
            RaggedVerifyMode,
            read_ragged_verify_mode,
        )

        if read_ragged_verify_mode() is RaggedVerifyMode.COMPACT:
            return None
        if batch.dp_spec_prefill_coordination_applied:
            prefill_mask = batch.dp_spec_prefill_coordination_prefills
            if prefill_mask is None or len(prefill_mask) != sync_group_size:
                return None
    decode_width_fn = getattr(model_runner, "decode_num_tokens_per_req", None)
    width = decode_width_fn() if callable(decode_width_fn) else None
    if isinstance(width, bool) or not isinstance(width, int) or width <= 1:
        return None
    return lcm(attn_tp_size, width)


def input_candidate_selectors(batch: ScheduleBatch) -> Optional[List[Optional[Any]]]:
    """The requests' input candidate selectors, or None when an extend batch
    has none: only prefill reads them."""
    if (
        not batch.return_logprob
        or not batch.forward_mode.is_extend_without_speculative()
    ):
        return None
    selectors = [req.logprob.input_candidate_selector for req in batch.reqs]
    return selectors if any(s is not None for s in selectors) else None


def get_server_return_hidden_states_mode() -> CaptureHiddenMode:
    features = get_exec().features
    mode = features.return_hidden_states_mode
    if mode == "last":
        return CaptureHiddenMode.LAST
    if mode == "full" or features.enable_return_hidden_states:
        return CaptureHiddenMode.FULL
    return CaptureHiddenMode.NULL


def get_required_capture_hidden_mode(
    capture_hidden_mode: CaptureHiddenMode,
    spec_info: Optional[SpecInput],
) -> CaptureHiddenMode:
    spec_capture_hidden_mode = (
        getattr(spec_info, "capture_hidden_mode", None) or CaptureHiddenMode.NULL
    )
    return max(capture_hidden_mode, spec_capture_hidden_mode)


def _attn_tp_local_shard_bounds(
    num_tokens_per_dp: int, *, sharded: bool
) -> Tuple[int, int]:
    """(tokens_per_rank, rank_offset) of this attn-TP rank's slice of the sequence.

    A replicated (non-sharded) forward keeps the full range on every rank. An
    uneven split matches torch.tensor_split: the first ranks get one extra row.
    """
    if not sharded:
        return num_tokens_per_dp, 0
    parallel = get_parallel()
    rank = parallel.attn_tp_rank
    width, extra = divmod(num_tokens_per_dp, parallel.attn_tp_size)
    return width + int(rank < extra), rank * width + min(rank, extra)


def compute_local_num_token_non_padded(
    global_num_token_non_padded: torch.Tensor,
    num_tokens_per_dp: int,
    *,
    sharded: bool,
) -> torch.Tensor:
    """Compute local non-padded token count for this attention-TP rank.

    The global count covers all attention-TP ranks in the current DP group.
    For a sharded batch, the padded DP bucket is split like ``torch.tensor_split``.
    The first ``num_tokens_per_dp % attn_tp_size`` ranks get one extra row.
    Each rank counts ``clamp(global - rank_offset, 0, rank_width)`` live rows.
    A replicated batch uses the entire bucket on every rank.
    """
    tokens_per_rank, rank_offset = _attn_tp_local_shard_bounds(
        num_tokens_per_dp, sharded=sharded
    )
    return torch.clamp(
        global_num_token_non_padded - rank_offset,
        0,
        tokens_per_rank,
    )


def compute_local_num_token_non_padded_cpu(
    global_num_token_non_padded: int,
    num_tokens_per_dp: int,
    *,
    sharded: bool,
) -> int:
    """Int-scalar twin of ``compute_local_num_token_non_padded`` for replay-time
    hooks that hold the global count as a host int."""
    tokens_per_rank, rank_offset = _attn_tp_local_shard_bounds(
        num_tokens_per_dp, sharded=sharded
    )
    return min(max(global_num_token_non_padded - rank_offset, 0), tokens_per_rank)


def prefill_graph_tolerates_sum_len() -> bool:
    """Whether MegaMoE may replay prefill graphs with per-rank SUM_LEN buckets.

    The graph body is captured with MAX_LEN geometry, so a graph that recorded
    a DP gather/scatter only replays correctly when every rank uses one bucket.
    """
    from sglang.srt.layers.attention.dsa.utils import is_dsa_enable_prefill_cp
    from sglang.srt.layers.cp.utils import is_mla_cp_enabled
    from sglang.srt.layers.moe.utils import get_moe_a2a_backend

    if not get_moe_a2a_backend().is_megamoe():
        return False
    if get_flags().dp.prefill_graph_has_dp_gather:
        return False
    return not (is_dsa_enable_prefill_cp() or is_mla_cp_enabled())


def extend_scoring_positions(
    positions: List[int],
    *,
    prefix_len: int,
    extend_logprob_start_len: int,
    extend_len: int,
) -> List[int]:
    """The scoring positions (prompt positions) this extend reads, relative to it:
    those from its logprob start to its end, so each is read by exactly one chunk."""
    start = prefix_len + extend_logprob_start_len
    end = prefix_len + extend_len
    return [p - prefix_len for p in positions if start <= p < end]


@dataclass
class DSV4OutCacheLoc:
    """Per-forward-pass KV cache allocation for DeepSeek-V4 on NPU.

    Bundles slot indices for full/SWA pools and the two compressed-KV pools
    (C4/C128). Compressor state uses fixed ring storage and explicit
    ``state_loc`` metadata, so it is not part of the token-allocation bundle.
    Populated by the NPU V4 allocator (DSV4NPUTokenToKVPoolAllocator) when
    the model is DeepSeek-V4 on NPU; left as ``None`` on ForwardBatch
    otherwise.

    All fields are token-level slot ids in their respective pools (NOT page
    ids). Attention backends convert to page ids via ``// page_size`` when
    constructing PA_ND block tables.

    """

    out_full_loc: torch.Tensor
    out_swa_loc: torch.Tensor
    out_c4_loc: torch.Tensor
    out_c128_loc: torch.Tensor


@dataclass
class NgramEmbeddingInfo:
    """Ngram embedding state for LongCat models."""

    token_table: torch.Tensor
    column_starts: torch.Tensor
    req_lens: torch.Tensor
    out_column_starts: torch.Tensor
    out_req_lens: torch.Tensor
    # Mask marking chunked (not-yet-finished) prefill requests whose sampled
    # pseudo next-token must NOT be written into the token table.
    skip_token_table_update: Optional[torch.Tensor] = None

    @classmethod
    def create(
        cls,
        token_table: torch.Tensor,
        batch_size: int,
        device: torch.device,
        column_starts=None,
        req_lens=None,
        skip_token_table_update=None,
    ) -> NgramEmbeddingInfo:
        info = cls(
            token_table=token_table,
            column_starts=torch.empty(batch_size, dtype=torch.int32, device=device),
            req_lens=torch.empty(batch_size, dtype=torch.int32, device=device),
            out_column_starts=torch.empty(batch_size, dtype=torch.int32, device=device),
            out_req_lens=torch.empty(batch_size, dtype=torch.int32, device=device),
            skip_token_table_update=skip_token_table_update,
        )
        if column_starts is not None:
            info.column_starts[:] = column_starts
        if req_lens is not None:
            info.req_lens[:] = req_lens
        return info

    def slice(self, bs: int) -> NgramEmbeddingInfo:
        return NgramEmbeddingInfo(
            token_table=self.token_table,
            column_starts=self.column_starts[:bs],
            req_lens=self.req_lens[:bs],
            out_column_starts=self.out_column_starts[:bs],
            out_req_lens=self.out_req_lens[:bs],
            skip_token_table_update=(
                self.skip_token_table_update[:bs]
                if self.skip_token_table_update is not None
                else None
            ),
        )


def spec_mrope_token_deltas(
    *,
    deltas: torch.Tensor,
    num_tokens: int,
    verify_lens: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Each spec-forward token's mRoPE delta: the tokens split evenly over the
    requests, or verify_lens[i] tokens for request i under a ragged verify,
    then graph-padding tokens with delta 0."""
    if verify_lens is None:
        return deltas.repeat_interleave(num_tokens // deltas.numel())
    ends = torch.cumsum(verify_lens.to(device=deltas.device, dtype=torch.int64), 0)
    req = torch.searchsorted(
        ends, torch.arange(num_tokens, device=deltas.device), right=True
    )
    return torch.cat((deltas, deltas.new_zeros(1)))[req]


def mamba_track_aligned_len(track_seqlen, prefix_len, chunk_size: int):
    """Extend tokens covered by the tracked mamba state, floored to the
    chunk_size boundary the scheduler snapshots at. Works on ints and tensors."""
    return (track_seqlen - prefix_len) // chunk_size * chunk_size


@dataclass
class ForwardBatch(ForwardBatchDeepSeekMHAMixin):
    """Store all inputs of a forward pass."""

    # === Required core inputs (no default; input_ids / req_pool_indices / seq_lens / out_cache_loc are borrowed from ScheduleBatch) ===
    # The forward mode
    forward_mode: ForwardMode
    # The batch size
    batch_size: int
    # The input ids
    input_ids: torch.Tensor
    # The indices of requests in the req_to_token_pool
    req_pool_indices: torch.Tensor
    # The sequence length
    seq_lens: torch.Tensor
    # The indices of output tokens in the token_to_kv_pool
    out_cache_loc: torch.Tensor
    # The sum of all sequence lengths
    seq_lens_sum: int

    # Allocator-global output slots before NPU DCP localizes ``out_cache_loc``.
    # DSA's replicated indexer cache uses the global slot identity.
    origin_out_cache_loc: Optional[torch.Tensor] = None

    # === Borrowed from ScheduleBatch: GPU tensors (cross-stream; clone targets for stream isolation) ===
    # FIXME(lsyin): these are currently aliased by reference from ScheduleBatch. Once
    # they are cloned/relayed into FB-owned copies at the boundary, move them out of
    # "Borrowed" into a dedicated "Forward-resolved snapshot" group.
    # The original sequence length without being chunked. Qwen-1M related.
    orig_seq_lens: Optional[torch.Tensor] = None

    # This iteration's KV ids, translated once per sub-pool (`IterationIds`).
    # Every forward of the iteration holds the same plan; `out_cache_loc` is
    # its write window in the full-attention ids this runner's pool indexes,
    # and a backend that writes another sub-pool asks the plan for its ids
    # (`RunnerIds.write_ids`).
    iteration_ids: Optional[IterationIds] = None
    # The part of the plan's window this forward writes (None: all of it).
    iteration_cols: Optional[Cols] = None
    # The same write ids in the virtual space when `out_cache_loc` holds
    # translated ones (None on a pool that indexes virtual ids), for the
    # scheduler's bookkeeping: lazy compaction's in-flight write set, TBO's
    # split, state capture.
    out_cache_loc_virtual: Optional[torch.Tensor] = None
    # DSV4-NPU only: per-pool slot bundle from DSV4NPUTokenToKVPoolAllocator,
    # consumed by the Ascend backend for PA_ND block tables. None elsewhere.
    out_cache_loc_dsv4: Optional[DSV4OutCacheLoc] = None
    # Whether `out_cache_loc` holds physical ids: set by `IterationIds.bind`.
    out_cache_loc_is_physical: bool = False
    # The indices to track mamba state with
    mamba_track_indices: Optional[torch.Tensor] = None  # shape: [b], int64
    # The mask to track mamba state if needed
    mamba_track_mask: Optional[torch.Tensor] = None  # shape: [b], bool
    # The seqlens to track mamba state if masked, prefill only.
    mamba_track_seqlens: Optional[torch.Tensor] = None  # shape: [b], int64
    mamba_prefill_track_mask_cpu: Optional[List[bool]] = None
    mamba_track_seqlens_cpu: Optional[List[int]] = None
    # Deferred mamba init ops: COW pairs and clear indices (performed on forward stream)
    mamba_cow_src_indices: Optional[torch.Tensor] = None
    mamba_cow_dst_indices: Optional[torch.Tensor] = None
    mamba_clear_indices: Optional[torch.Tensor] = None
    # recurrent history can survive a zero-length full-attention prefix after eviction
    retained_recurrent_state: Optional[torch.Tensor] = None

    # For input embeddings
    input_embeds: Optional[torch.Tensor] = None
    dllm_input_preparation_state: Optional[torch.Tensor] = None
    # For token embedding overrides (sparse replacement at specific positions)
    replace_embeds: Optional[torch.Tensor] = None
    replace_positions: Optional[torch.Tensor] = None
    # Routed-experts forcing: held routes for the tokens this extend recomputes.
    forced_routes: Optional[ForcingBatch] = None

    # For cross-encoder model
    token_type_ids: Optional[torch.Tensor] = None

    # Encoder-decoder device tensors
    encoder_lens: Optional[torch.Tensor] = None
    encoder_out_cache_loc: Optional[torch.Tensor] = None

    # === Borrowed from ScheduleBatch: config / flags (by-value) ===
    # For logprob
    return_logprob: bool = False
    # Whether this batch is prefill-only (no token generation needed)
    is_prefill_only: bool = False
    beam: Optional[BeamForwardInputs] = None
    spec_algorithm: SpeculativeAlgorithm = None
    # For matryoshka embeddings
    dimensions: Optional[list[int]] = None
    # Whether to return pooled hidden states (pre-head transformer output)
    return_pooled_hidden_states: bool = False

    # For DP attention
    is_extend_in_batch: bool = False
    dp_spec_prefill_coordination_applied: bool = False
    dp_spec_prefill_coordination_prefills: Optional[List[bool]] = None
    can_run_decode_cuda_graph: bool = False
    # Draft-only companion to the generic DP decode graph vote.
    can_run_dp_draft_cuda_graph: bool = False
    can_run_dp_prefill_cuda_graph: bool = False
    dp_prefill_cuda_graph_max_prefix_len: int = 0
    global_forward_mode: Optional[ForwardMode] = None

    # Current layer-stack invocation; each TBO child owns a separate stream.
    residual_stream: Optional[ResidualStream] = None

    # For two-batch overlap
    tbo_split_seq_index: Optional[int] = None

    # the decode graph owns input_ids and positions until replay or eager fallback
    input_ids_from_graph: bool = False

    # === Borrowed from ScheduleBatch: host metadata (CPU lists / mirrors) ===
    # Optional seq_lens on cpu (CPU mirror of seq_lens)
    seq_lens_cpu: Optional[torch.Tensor] = None
    # Fresh only for non-speculative extend; speculative modes use device slots.
    req_pool_indices_cpu: Optional[torch.Tensor] = None

    # For logprob
    top_logprobs_nums: Optional[List[int]] = None
    input_candidate_selectors: Optional[List[Optional[Any]]] = None
    token_ids_logprobs: Optional[List[Optional[Union[List[int], TokenIdRows]]]] = None

    # For multimodal
    mm_inputs: Optional[List[MultimodalInputs]] = None
    mm_token_modalities: Optional[torch.Tensor] = None
    multi_gate_indices: Optional[Tuple[torch.Tensor, torch.Tensor]] = None

    # Encoder-decoder host fields
    encoder_cached: Optional[List[bool]] = None
    encoder_lens_cpu: Optional[List[int]] = None

    # Pre-computed delimiter indices for multi-item scoring (CPU tensors, one per request)
    multi_item_delimiter_indices: Optional[List[torch.Tensor]] = None

    # Setwise pooling readout positions (CPU tensors, one per request)
    token_indices_to_pool: Optional[List[torch.Tensor]] = None
    # Per-request (state end, question end) token indices, (-1, -1) for causal;
    # the question block ends at the prompt, so re-prefilled outputs stay causal.
    bidir_blocks: Optional[List[Tuple[int, int]]] = None

    # Model-owned decision layouts (one per request, None if absent)
    decision_layouts: Optional[List[Optional[List[int]]]] = None

    # === Borrowed from ScheduleBatch: compound (carry their own device tensors) ===
    # Sampling info
    sampling_info: SamplingBatchInfo = None
    # Speculative decoding
    spec_info: Optional[SpecInput] = None
    # Per-request target-verify geometry.
    ragged_verify_layout: Optional[RaggedVerifyLayout] = None

    # === Derived from ScheduleBatch.reqs ===
    # True for synthetic capture batches; init_new snapshots real request ranges.
    # Running decode rows do not complete a prefill.
    contains_last_prefill_chunk: bool = True
    # Per-request completion of an extend (including resumed/retracted prompts).
    # None for decode and synthetic capture batches. Running decode requests in
    # a mixed batch also end at a prediction boundary.
    extend_is_final_cpu: Optional[List[bool]] = None
    # For LoRA
    lora_ids: Optional[List[str]] = None
    # For dumper: request IDs for cross-step sequence tracking
    rids: Optional[List[str]] = None
    # A one-request batch's committed KV length, which can lag one verify: a host-side
    # lower bound attention graph variants select on; None for several requests
    attention_kv_len_lower_bound: Optional[int] = None

    # === Per-forward overrides passed explicitly to init_new ===
    capture_hidden_mode: CaptureHiddenMode = None
    # CUDA-graph runners may capture only the transformer body and execute the
    # logits processor eagerly after replay.
    defer_logits_to_eager: bool = False
    # Full prefill graph capture uses a fixed request axis whose inactive slots
    # must not participate in data-dependent row selection.
    full_prefill_cuda_graph_capture: bool = False
    # For hidden states before normal
    return_hidden_states_before_norm: bool = False

    # Gate for reusing the first MTP draft step's indexer topk across steps;
    # the carried topk lives on spec_info (see EagleDraftInput.dsa_topk_indices).
    reuse_dsa_topk_indices: Optional[bool] = False

    minimax_m3_precached_sparse_layers: Optional[Set[int]] = None

    # === Forward-derived (built in init_new on the forward stream; FB-owned) ===
    # Position information
    positions: torch.Tensor = None
    # dLLM committed positions are immutable, including literal mask-token IDs.
    # None when no request in the batch has a literal mask ID.
    dllm_prompt_mask: Optional[torch.Tensor] = None

    # For extend
    extend_num_tokens: Optional[int] = None
    extend_seq_lens: Optional[torch.Tensor] = None
    extend_prefix_lens: Optional[torch.Tensor] = None
    extend_start_loc: Optional[torch.Tensor] = None
    extend_prefix_lens_cpu: Optional[List[int]] = None
    extend_seq_lens_cpu: Optional[List[int]] = None
    extend_logprob_start_lens_cpu: Optional[List[int]] = None
    extend_input_logprob_token_ids_gpu: Optional[torch.Tensor] = None

    # For MLU mixed batches: number of leading prefill requests, derived from
    # scheduler identity rather than query lengths. None on other platforms
    # and for non-mixed batches.
    mixed_prefill_reqs: Optional[int] = None

    # For DP attention (MLP sync sizes)
    original_global_num_tokens_cpu: Optional[List[int]] = None
    dp_all_num_tokens_cpu: Optional[List[int]] = None
    _original_batch_size: Optional[int] = None
    _original_forward_mode: Optional[ForwardMode] = None
    # Not a field: dataclasses.replace() drops it, so also set it on the final batch.
    eager_mixed_as_extend: ClassVar[bool] = False
    _original_num_tokens: Optional[int] = None
    global_num_tokens_cpu: Optional[List[int]] = None
    global_num_tokens_gpu: Optional[torch.Tensor] = None
    # Has to be None when cuda graph is captured.
    global_num_tokens_for_logprob_cpu: Optional[List[int]] = None
    global_num_tokens_for_logprob_gpu: Optional[torch.Tensor] = None

    # Real (non-padding) token count, held at two scopes whose meaning never
    # changes once set:
    #   GLOBAL — the real-token count across the attn-TP group before sharding.
    #     global_num_token_non_padded      GPU int32 scalar. The invariant source
    #                                      the eager forward and the cuda-graph
    #                                      registry localize from on each forward /
    #                                      replay. Present only when
    #                                      enable_num_token_non_padded().
    #     global_num_token_non_padded_cpu  host int. Host-side attention/backend
    #                                      slices read it directly; the prefill
    #                                      graph registry derives its per-rank GPU
    #                                      scalar from it.
    #   LOCAL — this attn-TP rank's owned count after sharding.
    #     num_token_non_padded             GPU int32 scalar, derived from
    #                                      global_num_token_non_padded (see
    #                                      compute_local_num_token_non_padded). The
    #                                      MoE topk kernel masks padded rows with
    #                                      it; replicated forwards keep the full
    #                                      count. Left None until localized (eager
    #                                      prep / graph replay). Present only when
    #                                      enable_num_token_non_padded().
    global_num_token_non_padded: Optional[torch.Tensor] = None  # scalar, GLOBAL
    global_num_token_non_padded_cpu: int = None  # host int, GLOBAL
    num_token_non_padded: Optional[torch.Tensor] = None  # scalar, LOCAL (derived)
    # Real rows per DP rank (int64 [attn_dp_size]) when the MoE input is a
    # MAX_LEN decode DP gather whose padding rows routing skips; None otherwise.
    # See _dp_tp_moe_skips_pad_rows.
    dp_real_rows_gpu: Optional[torch.Tensor] = None

    # Whether this forward's sequence is sharded across the attn-TP group (SP on)
    # vs. replicated; stamped per forward, defaults to replicated.
    attn_tp_sequence_sharded: bool = False

    # === Runtime-filled (set during the forward pass / cuda graph / managers; not at construction) ===
    # Preallocated piecewise-graph attention output, set by RadixAttention.
    _attn_output: Optional[torch.Tensor] = None

    # Decode-graph-owned destination for AuxHiddenStatePacker; None when eager.
    aux_hidden_states_buffer: Optional[torch.Tensor] = None

    # Prefill body-CUDA-graph context limit. Attention backends that allocate
    # context-shaped metadata use this fixed maximum instead of deriving a
    # shape from the live batch. None preserves eager/default graph behavior.
    max_seq_len_override: Optional[int] = None

    # Host-side max of the allocated seq lens (spec decode, mirrorless
    # opt-out); NPU attention metadata prep sizes the graph block-table
    # gather from it without a device sync.
    max_seq_len_host: Optional[int] = None

    # For logits and logprobs post processing
    next_token_logits_buffer: torch.Tensor = None
    temperature: torch.Tensor = None
    top_p: torch.Tensor = None

    # For multimodal
    mm_input_embeds: Optional[torch.Tensor] = None

    # spec.BuiltMegakernel's draft_step_fold for this EAGLE draft round
    draft_step_fold: Optional[Any] = None

    # Encoder-decoder cross-attention mask
    cross_attention_custom_mask: Optional[torch.Tensor] = None

    # LLaDA-Image conditioning text lengths, declared so batch rebuilds
    # carry them to the llada2_cfg_flashinfer backend
    llada_image_conditioning_text_lens_cpu: Optional[List[int]] = None

    # For DP attention (padding / local info)
    dp_padding_mode: Optional[DpPaddingMode] = None
    # for extend, local start pos and num tokens is different in logits processor
    # this will be computed in get_dp_local_info
    # this will be recomputed in LogitsMetadata.from_forward_batch
    dp_local_start_pos: Optional[torch.Tensor] = None  # cached info at runtime
    dp_local_num_tokens: Optional[torch.Tensor] = None  # cached info at runtime
    global_dp_buffer_len: Optional[int] = None
    # global_num_tokens_cpu as published for the DP gather: attn-TP aligned and,
    # under MAX_LEN, padded to the max. None when the raw list already is.
    global_num_tokens_padded_cpu: Optional[List[int]] = None
    # Each DP rank's rows from a late-layer row switch on; None on steps that skip
    # the exchange.
    global_late_layer_num_tokens_cpu: Optional[List[int]] = None
    global_late_layer_tail_graph_compatible: bool = False

    # For Qwen2-VL
    mrope_positions: torch.Tensor = None

    # For two-batch overlap
    tbo_parent_token_range: Optional[Tuple[int, int]] = None
    # This DP rank's first row in the parent's gathered layout; non-EP DP TBO only.
    tbo_parent_dp_offset: Optional[int] = None
    tbo_padded_len: Optional[int] = None
    tbo_children: Optional[List[ForwardBatch]] = None

    attn_cp_metadata: Optional[BaseContextParallelMetadata] = None
    # Capture-stable local views, populated only by PrefillCPBCGInput.prepare.
    cp_positions: Optional[torch.Tensor] = None
    cp_input_ids: Optional[torch.Tensor] = None

    # For decode context parallel.
    # NOTE: DecodeContextParallelMetadata is imported under TYPE_CHECKING only (see the
    # import block above) — available for annotations but NOT bound at runtime in this
    # module. Import it from sglang.srt.layers.dcp.metadata if a runtime use is added.
    attn_dcp_metadata: Optional[DecodeContextParallelMetadata] = None

    # Decode context parallel KV write mask.
    dcp_kv_mask: Optional[torch.Tensor] = None

    # For ngram embedding
    ngram_embedding_info: Optional[NgramEmbeddingInfo] = None
    encoder_swa_replay: bool = False
    # Encoder replay folded into the extend: per-row window floor [num_tokens]
    # int64 (the request's replay start, 0 for other requests).
    encoder_swa_row_floor: Optional[torch.Tensor] = None
    encoder_swa_compress_rows: Optional[torch.Tensor] = None  # non-replay rows, int64

    # DeepSeek-V4.1 engram, extend only: the n - 1 tokens before each request's
    # first extend token, oldest first, [bs, n - 1] int32 (see EngramHasher).
    engram_history: Optional[torch.Tensor] = None
    engram_staged_rows: Optional[StagedRows] = None

    # For dumper: int-hashed request / bootstrap-room IDs (derived from rids)
    rids_int: Optional[torch.Tensor] = None
    bootstrap_room_ids_int: Optional[torch.Tensor] = None

    # kv-canary token-id validator snapshot
    req_all_ids_flat: Optional[torch.Tensor] = None
    req_all_ids_lens: Optional[torch.Tensor] = None

    # Attention planning state. True iff attention metadata for this batch has
    # already been planned outside ModelRunner.forward (multi-step draft
    # pre-plan, plan-stream load_batch, hand-built spec batches), so the
    # forward path must not plan again. Only such pre-planners may set this —
    # ModelRunner / graph runners never mark after their own planning. The
    # marker is only valid for the planning regime (backend set) it was set
    # under; a fresh batch from init_new always starts unplanned.
    forward_metadata_ready: bool = False
    # Shapes the batch had when it was marked (plan record). Lets the
    # judgment predicate detect staleness when DP padding
    # (prepare_mlp_sync_batch) reshapes the batch after pre-planning.
    # Deliberately plain ints — no planner object ref on ForwardBatch
    # (runtime refs were removed from this dataclass on purpose).
    forward_metadata_planned_bs: Optional[int] = None
    forward_metadata_planned_num_tokens: Optional[int] = None
    # Whether the forward path may re-plan this batch when its shapes no
    # longer match the plan record. Only mark sites where the forward
    # path's own init_forward_metadata is equivalent to the pre-plan
    # (same backend object, no special context) may opt in; multi-step
    # wrapper plans and view-context plans must keep this False — a
    # forward-path re-plan would clobber their metadata.
    forward_metadata_replan_equivalent: bool = False
    ssmax_log1p_positions: Optional[Tuple[torch.Tensor, torch.Tensor]] = None

    def get_ssmax_log1p_positions(self, positions: torch.Tensor) -> torch.Tensor:
        cached = self.ssmax_log1p_positions
        if cached is not None:
            cached_pos, cached_log1p = cached
            if cached_pos is positions:
                return cached_log1p
            if (
                not torch.compiler.is_compiling()
                and cached_pos.device == positions.device
                and cached_pos.dtype == positions.dtype
                and cached_pos.ndim == 1
                and positions.ndim == 1
                and cached_pos.data_ptr() == positions.data_ptr()
                and cached_pos.stride(0) == positions.stride(0)
                and positions.shape[0] <= cached_pos.shape[0]
            ):
                # A leading slice of the cached positions (graph-padded rows trimmed off);
                # positions are never written in place during the forward.
                return cached_log1p[: positions.shape[0]]
        return torch.log1p(positions.to(torch.float32))

    def mark_forward_metadata_ready(self, replan_equivalent: bool = False):
        """Record that attention metadata was pre-planned for this batch.

        Call right next to the out-of-forward planning action
        (e.g. ``draft_attn_backend.init_forward_metadata(fb)`` or
        ``graph_runner.load_batch(fb)``). Records the batch shapes so
        staleness is detectable; pass ``replan_equivalent=True`` only when
        a forward-path re-plan is equivalent to the pre-plan (see field
        docs).
        """
        self.forward_metadata_ready = True
        self.forward_metadata_planned_bs = self.batch_size
        self.forward_metadata_planned_num_tokens = (
            self.input_ids.shape[0] if self.input_ids is not None else 0
        )
        self.forward_metadata_replan_equivalent = replan_equivalent

    def needs_forward_metadata_init(self) -> bool:
        """Single judgment point for whether the forward path must plan.

        A marked batch is treated as stale — and re-planned — when its
        shapes no longer match the plan record AND the mark site declared
        the re-plan safe (replan_equivalent). This runs after
        prepare_mlp_sync_batch in _forward_raw, so the re-plan sees the
        padded (final) shapes. Sites that cannot opt in (multi-step
        wrapper plans etc.) keep today's behavior: marked stays skipped,
        backends' defensive checks remain the backstop.
        """
        if not self.forward_metadata_ready:
            return True
        if not self.forward_metadata_replan_equivalent:
            return False
        num_tokens = self.input_ids.shape[0] if self.input_ids is not None else 0
        return (
            self.batch_size != self.forward_metadata_planned_bs
            or num_tokens != self.forward_metadata_planned_num_tokens
        )

    def apply_deprecated_skip_attn_backend_init(
        self, skip_attn_backend_init: Optional[bool]
    ) -> None:
        """Map the deprecated ``skip_attn_backend_init`` kwarg onto the marker.

        Mapped, not ignored: callers passing True relied on planning being
        skipped — ignoring the flag would silently re-plan and corrupt
        pre-planned multi-step draft metadata. Warns once per process (a
        module flag, not the warnings filter, so the hot decode loop never
        pays warnings.warn per forward).
        """
        if skip_attn_backend_init is None:
            return
        global _skip_attn_backend_init_warned
        if not _skip_attn_backend_init_warned:
            _skip_attn_backend_init_warned = True
            warnings.warn(
                "skip_attn_backend_init is deprecated and will be removed; "
                "pre-planners should call "
                "ForwardBatch.mark_forward_metadata_ready() after planning "
                "instead. The flag is mapped onto the marker for now.",
                DeprecationWarning,
                stacklevel=3,
            )
        if skip_attn_backend_init:
            self.mark_forward_metadata_ready()

    def init_mlp_sync_metadata(
        self,
        batch: ScheduleBatch,
        device: Optional[Union[str, torch.device]] = None,
        *,
        is_draft_worker: bool = False,
    ) -> None:
        """Populate host per-rank token counts for DP-attention MLP sync.

        GPU count tensors are materialized lazily on the paths that read them
        (``prepare_mlp_sync_batch`` for eager / prefill-graph forwards and
        ``DecodeCudaGraphRunner._set_dp_real_rows`` when decode graph replay
        skips DP padding rows). Decode CUDA-graph replay fills its own static
        count buffers, so skipping eager HtoD uploads here avoids dead copies
        on every replayed step.
        """
        del device
        self.dp_spec_prefill_coordination_applied = (
            batch.dp_spec_prefill_coordination_applied
        )
        self.dp_spec_prefill_coordination_prefills = getattr(
            batch, "dp_spec_prefill_coordination_prefills", None
        )
        global_num_tokens_source = batch.global_num_tokens
        global_num_tokens_for_logprob_source = batch.global_num_tokens_for_logprob
        # A DP spec/prefill coordination plan already wrote this phase's counts.
        if (
            is_draft_worker
            and batch.draft_global_num_tokens is not None
            and not batch.dp_spec_prefill_coordination_applied
        ):
            global_num_tokens_source = batch.draft_global_num_tokens
            global_num_tokens_for_logprob_source = (
                batch.draft_global_num_tokens_for_logprob
            )

        if global_num_tokens_source is None:
            return

        assert global_num_tokens_for_logprob_source is not None
        if (
            self.spec_info is not None
            and not batch.dp_spec_prefill_coordination_applied
        ):
            from sglang.srt.speculative.spec_info import spec_scale_global_num_tokens

            global_num_tokens, global_num_tokens_for_logprob = (
                spec_scale_global_num_tokens(
                    self.spec_info,
                    global_num_tokens_source,
                    global_num_tokens_for_logprob_source,
                )
            )
        else:
            global_num_tokens = global_num_tokens_source
            global_num_tokens_for_logprob = global_num_tokens_for_logprob_source

        self.original_global_num_tokens_cpu = global_num_tokens_source
        self.dp_all_num_tokens_cpu = batch.dp_all_num_tokens
        self.global_num_tokens_cpu = global_num_tokens
        self.global_num_tokens_for_logprob_cpu = global_num_tokens_for_logprob
        self.global_num_tokens_gpu = None
        self.global_num_tokens_for_logprob_gpu = None
        self.can_run_decode_cuda_graph = batch.can_run_decode_cuda_graph
        self.can_run_dp_draft_cuda_graph = batch.can_run_dp_draft_cuda_graph

    @classmethod
    def init_new(
        cls,
        batch: ScheduleBatch,
        model_runner: ModelRunner,
        *,
        capture_hidden_mode: Optional[CaptureHiddenMode] = None,
        return_hidden_states_before_norm: bool,
        ragged_verify_layout: Optional[RaggedVerifyLayout] = None,
        extend_position_info=None,
        spec_mrope_positions: Optional[torch.Tensor] = None,
        draft_position_shift_applied: bool = False,
        pp_loras: Optional[set[Optional[str]]] = None,
        iteration_ids: Optional[IterationIds] = None,
        write_cols: Optional[Cols] = None,
        input_ids_from_graph: bool = False,
    ):
        # init_new must not mutate ScheduleBatch; use explicit forward overrides.
        # Speculative forwards share iteration_ids and select their write_cols;
        # a standalone forward builds its own iteration plan.

        # capture_hidden_mode=None means no override: capture the server's
        # configured maximum so lower-mode requests can share one graph.
        if capture_hidden_mode is None:
            request_capture_hidden_mode = (
                CaptureHiddenMode.NULL
                if model_runner.is_draft_worker
                else max(
                    batch.return_hidden_states_mode,
                    get_server_return_hidden_states_mode(),
                )
            )
            capture_hidden_mode = get_required_capture_hidden_mode(
                request_capture_hidden_mode,
                batch.spec_info,
            )

        # extend-mode-only fields are None on decode/idle
        if batch.forward_mode.is_decode_or_idle():
            extend_seq_lens = extend_prefix_lens = extend_logprob_start_lens = None
        else:
            extend_seq_lens = batch.extend_lens
            extend_prefix_lens = batch.prefix_lens
            extend_logprob_start_lens = batch.extend_logprob_start_lens

        # ScheduleBatch.sampling_info is already swapped to the forward-only
        # copy by Scheduler.run_batch under overlap mode (see save/restore
        # block there). Use it directly.
        seq_lens_cpu = batch.seq_lens_cpu

        beam = None
        if batch.beam_tail is not None:
            from sglang.srt.beam_search.forward_inputs import (
                build_beam_forward_inputs,
            )

            beam = build_beam_forward_inputs(batch, model_runner)

        # TODO(seq-lens-removal): the whole ScheduleBatch seq_lens family
        # (incl. seq_lens_sum) is slated for removal in favor of kv-committed
        # lengths, so this init_new-time backfill onto the ScheduleBatch is
        # tolerated for now despite the init_new-must-not-mutate-SB rule.
        if batch.seq_lens_sum is None and seq_lens_cpu is not None:
            batch.seq_lens_sum = int(seq_lens_cpu.sum())

        contains_last_prefill_chunk = False
        extend_is_final_cpu = None
        bidir_blocks = None
        if batch.forward_mode.is_extend_without_speculative():
            decoding_req_ids = {id(req) for req in (batch.decoding_reqs or ())}
            extend_is_final_cpu = [
                id(req) in decoding_req_ids or req.extend_is_final for req in batch.reqs
            ]
            contains_last_prefill_chunk = any(
                final
                for req, final in zip(batch.reqs, extend_is_final_cpu)
                if id(req) not in decoding_req_ids
            )
            if batch.has_bidir_reqs and any(
                req.bidir_prefix_len >= 0 and id(req) not in decoding_req_ids
                for req in batch.reqs
            ):
                # Decoding rows are past the prompt and stay causal;
                # must agree with dp_attn._has_bidir_prefill_reqs, the DP graph vote.
                bidir_blocks = [
                    (
                        (req.bidir_prefix_len, len(req.origin_input_ids))
                        if req.bidir_prefix_len >= 0 and id(req) not in decoding_req_ids
                        else (-1, -1)
                    )
                    for req in batch.reqs
                ]

        ret = cls(
            # Required core inputs
            forward_mode=batch.forward_mode,
            batch_size=len(batch.seq_lens),
            input_ids=batch.input_ids,
            req_pool_indices=batch.req_pool_indices,
            seq_lens=batch.seq_lens,
            out_cache_loc=batch.out_cache_loc,
            seq_lens_sum=batch.seq_lens_sum,
            # MLU mixed request boundary derived from scheduler identity
            mixed_prefill_reqs=(
                len(batch.reqs) - len(batch.decoding_reqs or ())
                if is_mlu() and batch.forward_mode.is_mixed()
                else None
            ),
            # Inputs aliased by reference from ScheduleBatch
            seq_lens_cpu=seq_lens_cpu,
            max_seq_len_host=getattr(batch, "max_seq_len_host", None),
            req_pool_indices_cpu=(
                getattr(batch, "req_pool_indices_cpu", None)
                if batch.forward_mode.is_extend_without_speculative()
                else None
            ),
            orig_seq_lens=batch.orig_seq_lens,
            out_cache_loc_dsv4=batch.out_cache_loc_dsv4,
            engram_history=batch.engram_history,
            engram_staged_rows=batch.engram_staged_rows,
            mamba_track_indices=batch.mamba_track_indices,
            mamba_track_mask=batch.mamba_track_mask,
            mamba_track_seqlens=batch.mamba_track_seqlens,
            mamba_prefill_track_mask_cpu=(
                list(batch.mamba_prefill_track_mask_cpu)
                if batch.mamba_prefill_track_mask_cpu is not None
                else None
            ),
            mamba_track_seqlens_cpu=(
                list(batch.mamba_track_seqlens_cpu)
                if batch.mamba_track_seqlens_cpu is not None
                else None
            ),
            mamba_cow_src_indices=batch.mamba_cow_src_indices,
            mamba_cow_dst_indices=batch.mamba_cow_dst_indices,
            mamba_clear_indices=batch.mamba_clear_indices,
            encoder_lens=batch.encoder_lens,
            encoder_out_cache_loc=batch.encoder_out_cache_loc,
            input_embeds=batch.input_embeds,
            cp_positions=None,
            cp_input_ids=None,
            replace_embeds=batch.replace_embeds,
            replace_positions=batch.replace_positions,
            forced_routes=batch.forced_routes,
            # Scalar config / flags
            return_logprob=batch.return_logprob,
            is_extend_in_batch=batch.is_extend_in_batch,
            can_run_decode_cuda_graph=batch.can_run_decode_cuda_graph,
            can_run_dp_draft_cuda_graph=batch.can_run_dp_draft_cuda_graph,
            can_run_dp_prefill_cuda_graph=batch.can_run_dp_prefill_cuda_graph,
            dp_prefill_cuda_graph_max_prefix_len=batch.dp_prefill_cuda_graph_max_prefix_len,
            global_forward_mode=batch.global_forward_mode,
            is_prefill_only=batch.is_prefill_only,
            beam=beam,
            contains_last_prefill_chunk=contains_last_prefill_chunk,
            extend_is_final_cpu=extend_is_final_cpu,
            spec_algorithm=batch.spec_algorithm,
            capture_hidden_mode=capture_hidden_mode,
            return_hidden_states_before_norm=return_hidden_states_before_norm,
            tbo_split_seq_index=batch.tbo_split_seq_index,
            input_ids_from_graph=input_ids_from_graph,
            # Host-side metadata
            top_logprobs_nums=batch.top_logprobs_nums,
            input_candidate_selectors=input_candidate_selectors(batch),
            token_ids_logprobs=batch.token_ids_logprobs,
            mm_inputs=batch.multimodal_inputs,
            encoder_cached=batch.encoder_cached,
            encoder_lens_cpu=batch.encoder_lens_cpu,
            lora_ids=[req.lora_id for req in batch.reqs],
            rids=[req.rid for req in batch.reqs],
            bidir_blocks=bidir_blocks,
            attention_kv_len_lower_bound=(
                batch.reqs[0].kv.kv_committed_len if len(batch.reqs) == 1 else None
            ),
            # Compound (carry their own device tensors)
            sampling_info=batch.sampling_info,
            spec_info=batch.spec_info,
            ragged_verify_layout=ragged_verify_layout,
        )

        # ScheduleBatch and req_to_token keep allocator-global slot identities,
        # and so does the plan's window. An NPU DCP target writes rank-local
        # slots, which its `RunnerIds` maps the window to at `bind` below; keep
        # the global view for the consumers that read it.
        if _is_npu and get_parallel().dcp_enabled and not model_runner.is_draft_worker:
            ret.origin_out_cache_loc = ret.out_cache_loc
        ret._maybe_init_non_generation_fields(batch)

        device = model_runner.device

        ret.mm_token_modalities = _maybe_build_forward_token_modalities(
            model_runner.model_config,
            ret.mm_inputs,
            extend_prefix_lens if isinstance(extend_prefix_lens, list) else None,
            extend_seq_lens if isinstance(extend_seq_lens, list) else None,
            len(batch.input_ids) if batch.input_ids is not None else 0,
            device,
        )

        runner_ids = model_runner.runner_ids
        if iteration_ids is None:
            iteration_ids = runner_ids.own_plan(ret)
        iteration_ids.bind(ret, runner_ids, cols=write_cols)

        if envs.SGLANG_KV_CANARY_ENABLE_TOKEN_ORACLE.get():
            hashed = _hash_rids_to_tensor(
                rids=[req.rid for req in batch.reqs],
                device=device,
            )
            bootstrap_room_ids = _bootstrap_rooms_to_tensor(
                bootstrap_rooms=[req.bootstrap_room for req in batch.reqs],
                device=device,
            )
            batch.sampling_info.rids_int = hashed
            batch.sampling_info.bootstrap_room_ids_int = bootstrap_room_ids
            ret.rids_int = hashed
            ret.bootstrap_room_ids_int = bootstrap_room_ids

        if envs.SGLANG_KV_CANARY_ENABLE_VERIFY_TOKEN_ASSERT.get():
            ret.req_all_ids_flat, ret.req_all_ids_lens = compute_req_all_ids_info(
                batch.reqs
            )

        if batch.extend_input_logprob_token_ids is not None:
            ret.extend_input_logprob_token_ids_gpu = (
                batch.extend_input_logprob_token_ids.to(device, non_blocking=True)
            )

        ret._init_num_token_non_padded(
            device=device, is_draft_worker=model_runner.is_draft_worker
        )

        ret.init_mlp_sync_metadata(
            batch, device, is_draft_worker=model_runner.is_draft_worker
        )

        if ret.forward_mode.is_idle():
            ret.positions = torch.empty((0,), dtype=torch.int64, device=device)
            if model_runner.model_config.model_is_mrope:
                # DP padding can turn an idle rank into a target verify batch.
                ret.mrope_positions = ret.positions.unsqueeze(0).expand(3, -1)
            if model_runner.lora_manager is not None:
                model_runner.lora_manager.reset_lora_batch()
            return ret

        # A dLLM denoise pass rewrites a fixed-size block in place. Context
        # encoding uses the ordinary EXTEND position path below.
        if batch.dllm_config is not None and ret.forward_mode.is_dllm_extend():
            block_size = batch.dllm_config.block_size
            positions_dtype = torch.int64 if is_hip() or _is_npu else torch.int32
            positions = [
                i
                for block_offset in (req.dllm_block_offset for req in batch.reqs)
                for i in range(block_offset, block_offset + block_size)
            ]
            if any(req.dllm_has_literal_mask for req in batch.reqs):
                # Committed outputs are immutable too when a retracted request
                # rebuilds its KV. Transfer their lengths with the block
                # positions to avoid an extra, blocking H2D copy.
                committed_lens = [
                    len(req.origin_input_ids) + len(req.output_ids)
                    for req in batch.reqs
                ]
                position_info = torch.tensor(
                    positions + committed_lens,
                    dtype=positions_dtype,
                    pin_memory=is_pin_memory_available(device),
                ).to(device, non_blocking=True)
                ret.positions = position_info[: len(positions)]
                prompt_lens = position_info[len(positions) :]
                ret.dllm_prompt_mask = (
                    ret.positions.view(-1, block_size) < prompt_lens[:, None]
                )
            else:
                # Without literal mask IDs among committed tokens, every mask
                # ID in the block is still to be denoised.
                ret.positions = torch.tensor(positions, dtype=positions_dtype).to(
                    device, non_blocking=True
                )
        elif (
            ret.spec_info is not None
            and getattr(ret.spec_info, "positions", None) is not None
        ):
            ret.positions = ret.spec_info.positions

        # Init position information
        if ret.forward_mode.is_decode() or ret.forward_mode.is_target_verify():
            if ret.positions is None and not ret.input_ids_from_graph:
                ret.positions = clamp_position(batch.seq_lens)
        else:
            if isinstance(extend_seq_lens, list):
                # Main path: H2D from host lists; populate *_cpu mirrors.
                assert isinstance(extend_prefix_lens, list)
                if _kernel_writes_metadata(device):
                    # Written by kernels: a pinned host-to-device copy would queue
                    # on the copy engine behind bulk transfers (such as host KV
                    # load-backs) and hold up this forward.
                    ret.extend_seq_lens = _host_ints_to_device(
                        extend_seq_lens, torch.int32, device
                    )
                    ret.extend_prefix_lens = _host_ints_to_device(
                        extend_prefix_lens, torch.int32, device
                    )
                else:
                    pin_memory = is_pin_memory_available(device)
                    ret.extend_seq_lens = torch.tensor(
                        extend_seq_lens, dtype=torch.int32, pin_memory=pin_memory
                    ).to(device, non_blocking=True)
                    ret.extend_prefix_lens = torch.tensor(
                        extend_prefix_lens, dtype=torch.int32, pin_memory=pin_memory
                    ).to(device, non_blocking=True)
                ret.extend_prefix_lens_cpu = list(extend_prefix_lens)
                ret.extend_seq_lens_cpu = list(extend_seq_lens)
            else:
                # gpu_only: device tensors handed in directly; leave *_cpu unset.
                assert isinstance(extend_seq_lens, torch.Tensor)
                ret.extend_seq_lens = extend_seq_lens
                ret.extend_prefix_lens = extend_prefix_lens
            ret.extend_num_tokens = batch.extend_num_tokens
            if extend_position_info is None:
                positions, ret.extend_start_loc = compute_position(
                    model_runner.prefill_attention_backend_str,
                    ret.extend_prefix_lens,
                    ret.extend_seq_lens,
                    ret.extend_num_tokens,
                )
            else:
                positions, ret.extend_start_loc, _ = extend_position_info
            if ret.positions is None:
                ret.positions = positions
            ret.extend_logprob_start_lens_cpu = extend_logprob_start_lens
            if any(req.eviction_request is not None for req in batch.reqs):
                ret.retained_recurrent_state = torch.tensor(
                    [
                        req.eviction_request is not None
                        and req.eviction_request.physical_start > 0
                        for req in batch.reqs
                    ],
                    dtype=torch.bool,
                    device=device,
                )

        draft_shift = draft_input_position_shift(model_runner, ret.forward_mode)
        if draft_shift and not draft_position_shift_applied:
            ret.positions = ret.positions + draft_shift

        if model_runner.ngram_embedding_manager.enabled:
            ret._init_ngram_embedding_info(batch, device)
            if _is_npu and ret.forward_mode.is_target_verify():
                # Stage verify tokens before NPU ngram lookup reads the token table.
                model_runner.ngram_embedding_manager.prepare_for_verify(ret)

        if model_runner.model_config.model_is_mrope:
            # The shift covers mrope_positions too: a VLM NextN head rotates on
            # those axes, so shifting only the 1-D positions would leave the
            # draft rotating at a position its own tokens do not have.
            precomputed_mrope = spec_mrope_positions
            if precomputed_mrope is None and extend_position_info is not None:
                precomputed_mrope = extend_position_info[2]
            if precomputed_mrope is not None:
                ret.mrope_positions = (
                    precomputed_mrope + draft_shift
                    if draft_shift and not draft_position_shift_applied
                    else precomputed_mrope
                )
            elif (
                ret.spec_info is not None
                and getattr(ret.spec_info, "positions", None) is not None
            ) or ret.forward_mode.is_draft_extend_v2():
                # Spec and draft-extend rows are uniform text continuation; take
                # the axes from the input-consistent `ret.positions` rather than
                # the per-request rebuild (which mis-sizes mm requests).
                ret.compute_spec_mrope_positions(
                    model_runner, batch, seq_positions=ret.positions
                )
            else:
                ret._compute_mrope_positions(
                    model_runner, batch, token_shift=draft_shift
                )

        # Init lora information
        if (
            model_runner.lora_manager is not None
            and not model_runner.lora_manager.attn_dp_enabled
        ):
            # In the non-LoRA overlap loading case, we fetch LoRA adapters into the memory pool
            # as a batch, right before running the batch
            if not get_lora().enable_lora_overlap_loading:
                model_runner.lora_manager.fetch_new_loras(
                    set(ret.lora_ids), pp_loras=pp_loras
                )

            model_runner.lora_manager.prepare_lora_batch(ret)

        parallel = get_parallel()
        if parallel.attn_dcp_size > 1 and ret.out_cache_loc is not None and is_hip():
            ret.dcp_kv_mask = (
                ret.positions % parallel.attn_dcp_size == parallel.attn_dcp_rank
            )

        return ret

    def _maybe_init_non_generation_fields(self, batch: ScheduleBatch):
        """Derive non-generation (max_new_tokens==0) forward fields from reqs.

        token_type_ids gates on presence, not is_prefill_only: a missing
        tensor makes bert/roberta silently fall back to zeros.
        """
        if self.is_prefill_only:
            if batch.model_config.is_matryoshka and any(
                r.dimensions is not None for r in batch.reqs
            ):
                self.dimensions = [
                    r.dimensions if r.dimensions else batch.model_config.hidden_size
                    for r in batch.reqs
                ]

            self.return_pooled_hidden_states = any(
                r.return_pooled_hidden_states for r in batch.reqs
            )

            # --enable-mis: every request must carry delimiter indices (the score
            # endpoint always produces MIS-structured requests; consumers index
            # without None-checking).
            if get_exec().features.enable_mis and any(
                r.multi_item_delimiter_indices is not None for r in batch.reqs
            ):
                assert all(
                    r.multi_item_delimiter_indices is not None for r in batch.reqs
                ), "MIS batch must have delimiter indices on every request"
                self.multi_item_delimiter_indices = [
                    torch.tensor(r.multi_item_delimiter_indices, dtype=torch.int64)
                    for r in batch.reqs
                ]

            # Setwise readout: pool the head AT token_indices_to_pool instead of
            # the last token. The scheduler keeps readout batches homogeneous
            # (get_new_batch_prefill), so build only when every request carries
            # the field and otherwise fall back to standard pooling.
            if batch.reqs and all(
                r.token_indices_to_pool is not None for r in batch.reqs
            ):
                if batch.return_logprob:
                    # Logprob anchors are prompt positions; slice to this extend.
                    self.token_indices_to_pool = [
                        torch.tensor(
                            extend_scoring_positions(
                                r.token_indices_to_pool,
                                prefix_len=prefix_len,
                                extend_logprob_start_len=start,
                                extend_len=extend_len,
                            ),
                            dtype=torch.int64,
                        )
                        for r, prefix_len, start, extend_len in zip(
                            batch.reqs,
                            batch.prefix_lens,
                            batch.extend_logprob_start_lens,
                            batch.extend_lens,
                            strict=True,
                        )
                    ]
                else:
                    # Embedding and classification requests have no logprob_start_len.
                    self.token_indices_to_pool = [
                        torch.tensor(r.token_indices_to_pool, dtype=torch.int64)
                        for r in batch.reqs
                    ]

            if any(r.decision_layout is not None for r in batch.reqs):
                self.decision_layouts = [r.decision_layout for r in batch.reqs]

        token_type_ids = [
            r.token_type_ids for r in batch.reqs if r.token_type_ids is not None
        ]
        if token_type_ids:
            self.token_type_ids = torch.tensor(
                sum(token_type_ids, []),
                dtype=torch.int64,
                pin_memory=is_pin_memory_available(batch.device),
            ).to(batch.device, non_blocking=True)

    def _init_num_token_non_padded(self, *, device, is_draft_worker: bool) -> None:
        if self.input_ids is not None:
            num_tokens = len(self.input_ids)
        elif (
            is_draft_worker
            and self.spec_info is not None
            and self.forward_mode.is_decode()
        ):
            assert self.spec_info.num_tokens_per_req > 0
            num_tokens = self.batch_size * self.spec_info.num_tokens_per_req
        else:
            num_tokens = 0
        if enable_num_token_non_padded():
            if _kernel_writes_metadata(device):
                # A kernel writes the 0-dim count; see _host_ints_to_device.
                self.global_num_token_non_padded = _host_ints_to_device(
                    [num_tokens], torch.int32, device
                ).squeeze(0)
            else:
                self.global_num_token_non_padded = torch.tensor(
                    num_tokens,
                    dtype=torch.int32,
                    pin_memory=is_pin_memory_available(device),
                ).to(device, non_blocking=True)
        self.global_num_token_non_padded_cpu = num_tokens

    def set_local_num_token_non_padded(self, *, sharded: bool) -> None:
        """Derive the LOCAL num_token_non_padded from the invariant GLOBAL scalar.

        A replicated (``sharded=False``) forward keeps the full DP-group count.
        """
        from sglang.srt.layers.dp_attention import require_mlp_tp_gather

        if self.global_num_tokens_cpu is not None:
            # DP / MLP-sync path: per-DP padded width.
            if require_mlp_tp_gather():
                num_tokens_per_dp = self.global_num_tokens_cpu[
                    dp_slot_in(self.global_num_tokens_cpu)
                ]
            else:
                num_tokens_per_dp = self.global_num_tokens_cpu[0]
        else:
            # Pure TP+SP: local input width.
            num_tokens_per_dp = self._forward_num_tokens()

        self.num_token_non_padded = compute_local_num_token_non_padded(
            global_num_token_non_padded=self.global_num_token_non_padded,
            num_tokens_per_dp=num_tokens_per_dp,
            sharded=sharded,
        )

    def moe_dp_real_rows(self) -> Optional[torch.Tensor]:
        """Real rows per DP rank of a MAX_LEN DP-gathered MoE input, so routing
        sends the padding rows to no expert; None for any other input layout."""
        return self.dp_real_rows_gpu

    def moe_num_token_non_padded(self) -> Optional[torch.Tensor]:
        """Bound for masking a sparse MoE's padded rows, or None when the MoE
        input is a gathered buffer whose real rows are not a prefix of it."""
        from sglang.srt.layers.layer_boundary import batch_gathers_over_moe_cp
        from sglang.srt.layers.moe.utils import is_moe_input_scattered_across_dp_ranks

        if (
            is_moe_input_scattered_across_dp_ranks()
            and self.attn_cp_metadata is not None
            and self.forward_mode.is_context_parallel_extend()
        ):
            from sglang.srt.layers.cp.base import get_cp_strategy

            strategy = get_cp_strategy()
            if strategy is not None:
                return strategy.moe_num_token_non_padded(self)

        if self.num_token_non_padded is None:
            return None

        if is_moe_input_scattered_across_dp_ranks():
            # a2a dispatch, FP4 all-gather and dwdp all route the local shard.
            return self.num_token_non_padded
        if batch_gathers_over_moe_cp(self):
            return None
        # DSA / MLA CP all-gather across attention CP on a prefill, which leaves
        # the real rows zigzag-permuted rather than in a prefix.
        if get_parallel().attn_cp_size > 1 and self._moe_input_gathered_across_cp():
            return None
        if get_parallel().attn_dp_size != 1:
            # dp_gather concatenates one padded slot per attention-DP rank.
            return None
        # A single attention-DP group all-reduces instead of gathering, so the
        # buffer holds the whole sequence and the GLOBAL count bounds it.
        if not self.attn_tp_sequence_sharded:
            return self.num_token_non_padded
        # None under cuda-graph replay: its static batch carries no GLOBAL count.
        return self.global_num_token_non_padded

    def _moe_input_gathered_across_cp(self) -> bool:
        from sglang.srt.layers.attention.dsa.utils import dsa_use_prefill_cp
        from sglang.srt.layers.cp.utils import is_mla_cp_active

        return dsa_use_prefill_cp(self) or is_mla_cp_active(self)

    def mamba_track_aligned_lens(self) -> Optional[torch.Tensor]:
        """Tokens of this extend chunk covered by the tracked mamba state,
        floored to the mamba_cache_chunk_size boundary the scheduler snapshots at;
        the +1 that _force_track_h adds cancels under the floor.
        Every side state snapshotting alongside mamba shares mamba_track_aligned_len.
        None means tracking is skipped for this forward:
        no mask, or a prefill CUDA-graph replay without mamba_track_seqlens.
        Masked-off rows hold garbage.
        """
        if (
            self.mamba_track_mask is None
            or self.mamba_track_seqlens is None
            or self.extend_prefix_lens is None
        ):
            return None

        return mamba_track_aligned_len(
            self.mamba_track_seqlens, self.extend_prefix_lens, mamba_cache_chunk_size()
        )

    def contains_image_inputs(self) -> bool:
        if self.mm_inputs is None:
            return False
        return any(
            mm_input is not None and mm_input.contains_image_inputs()
            for mm_input in self.mm_inputs
        )

    def contains_audio_inputs(self) -> bool:
        if self.mm_inputs is None:
            return False
        return any(
            mm_input is not None and mm_input.contains_audio_inputs()
            for mm_input in self.mm_inputs
        )

    def contains_video_inputs(self) -> bool:
        if self.mm_inputs is None:
            return False
        return any(
            mm_input is not None and mm_input.contains_video_inputs()
            for mm_input in self.mm_inputs
        )

    def contains_mm_inputs(self) -> bool:
        return (
            self.contains_audio_inputs()
            or self.contains_video_inputs()
            or self.contains_image_inputs()
        )

    def _init_ngram_embedding_info(self, batch: ScheduleBatch, device: torch.device):
        if self.forward_mode.is_decode():
            column_starts, req_lens = self.seq_lens - 1, 1
        elif _is_npu and self.forward_mode.is_target_verify():
            # Verify seq_lens excludes the window of draft_token_num input tokens.
            column_starts = self.seq_lens
            req_lens = self.spec_info.draft_token_num
        else:
            column_starts, req_lens = self.extend_prefix_lens, self.extend_seq_lens
        self.ngram_embedding_info = NgramEmbeddingInfo.create(
            batch.ne_token_table,
            self.batch_size,
            device,
            column_starts=column_starts,
            req_lens=req_lens,
            skip_token_table_update=batch.ne_skip_token_table_update,
        )

    def compute_spec_mrope_positions(
        self, model_runner: ModelRunner, batch: ScheduleBatch, seq_positions=None
    ):
        ragged_layout = None
        if seq_positions is None:
            seq_positions = batch.spec_info.positions
            ragged_layout = self.ragged_verify_layout
        base = compute_spec_mrope_positions(
            seq_positions,
            batch.multimodal_inputs,
            self.seq_lens.shape[0],
            model_runner.device,
            verify_lens=None if ragged_layout is None else ragged_layout.verify_lens,
        )
        fm = getattr(self, "forward_mode", None)
        reqs = getattr(batch, "reqs", ()) if fm and fm.is_target_verify() else ()
        if any(getattr(req, "eviction_request", None) is not None for req in reqs):
            flat_positions = seq_positions.reshape(-1)
            if ragged_layout is not None and ragged_layout.verify_lens is not None:
                row_lens = [int(v) for v in ragged_layout.verify_lens.tolist()]
            else:
                row_len = flat_positions.numel() // len(batch.reqs)
                row_lens = [row_len] * len(batch.reqs)
            base_cpu = base.cpu()
            cols = []
            offset = 0
            for req, row_len in zip(batch.reqs, row_lens, strict=True):
                if req.eviction_request is not None:
                    start = int(flat_positions[offset].item()) if row_len > 0 else 0
                    cols.append(
                        torch.tensor(
                            req.eviction_request.position_slice(start, row_len),
                            dtype=torch.int64,
                        )
                    )
                else:
                    cols.append(base_cpu[:, offset : offset + row_len])
                offset += row_len
            self.mrope_positions = torch.cat(cols, dim=1).to(
                model_runner.device, non_blocking=True
            )
        else:
            self.mrope_positions = base

    @staticmethod
    def _expand_mrope_from_input(
        mm_input: MultimodalInputs,
        seq_len: int,
    ) -> torch.Tensor:
        # Some generation models precompute decode positions for future tokens.
        # For example, GLM-Image needs 2D spatial MRoPE positions instead of
        # sequential delta-based positions.
        # This is needed for image generation models (e.g. GlmImage) where
        # decode tokens require 2D spatial MRoPE positions, not sequential.
        if (
            mm_input.mrope_positions is not None
            and mm_input.mrope_positions.shape[1] >= seq_len
        ):
            pos = mm_input.mrope_positions[:, seq_len - 1 : seq_len]
            return pos

        # doing below compute on cpu to avoid frequent small kernels
        if mm_input.mrope_position_delta_repeated_cache is None:
            mm_input.mrope_position_delta_repeated_cache = (
                (mm_input.mrope_position_delta - 1).flatten().unsqueeze(0).repeat(3, 1)
            )
        mrope_positions = mm_input.mrope_position_delta_repeated_cache + seq_len
        return mrope_positions

    def _compute_mrope_positions(
        self,
        model_runner: ModelRunner,
        batch: ScheduleBatch,
        *,
        token_shift: int = 0,
    ):
        # mrope_positions shape: [3, total_seq_len]
        # The first dimension corresponds to temporal, height and width positions.
        forward_mode = self.forward_mode

        if forward_mode.is_decode():
            self._compute_mrope_positions_decode(model_runner, batch)
            return

        if not forward_mode.is_extend(include_draft_extend_v2=True):
            # Should not reach here: spec/draft_extend_v2 modes go through
            # compute_spec_mrope_positions in init_new.
            raise RuntimeError(
                f"_compute_mrope_positions called with unsupported forward_mode: {forward_mode}"
            )

        self._compute_mrope_positions_extend(
            model_runner, batch, token_shift=token_shift
        )

    def _compute_mrope_positions_decode(
        self, model_runner: ModelRunner, batch: ScheduleBatch
    ):
        seq_lens_cpu = self.seq_lens_cpu
        batch_size = seq_lens_cpu.shape[0]
        mm_inputs = batch.multimodal_inputs
        rl_on_policy_target = get_exec().deterministic.rl_on_policy_target
        seq_lens_int64 = self.seq_lens.to(torch.int64)
        has_explicit_positions = any(
            req.eviction_request is not None for req in batch.reqs
        )

        # Some multimodal models (e.g. image generation models) provide
        # precomputed MRoPE positions. In this case, positions cannot be
        # reconstructed only from mrope_position_delta and need the original
        # per-request computation path.
        has_precomputed_mrope = any(
            mm is not None
            and mm.mrope_positions is not None
            and mm.mrope_positions.shape[1] >= seq_lens_cpu[i]
            for i, mm in enumerate(mm_inputs)
        )
        has_multimodal_input = any(mm is not None for mm in mm_inputs)

        if not has_explicit_positions and (
            rl_on_policy_target is not None
            or is_true_on_policy_enabled()
            or not has_multimodal_input
        ):
            # Text-only
            positions_1d = seq_lens_int64 - 1
            self.mrope_positions = positions_1d.unsqueeze(0).repeat(3, 1)
            return

        if not has_precomputed_mrope and not has_explicit_positions:
            # Device-resident deltas avoid a host sync that stalls overlap scheduling.
            device = model_runner.device
            deltas_list = [
                (
                    mm.get_mrope_position_delta_on_device(device)
                    if mm is not None
                    else torch.zeros(1, dtype=torch.int64, device=device)
                )
                for mm in mm_inputs
            ]
            deltas = deltas_list[0] if batch_size == 1 else torch.cat(deltas_list)
            positions_1d = (deltas - 1) + seq_lens_int64
            self.mrope_positions = positions_1d.unsqueeze(0).repeat(3, 1)
            return

        # Fallback path for models with precomputed spatial MRoPE positions.
        # These positions cannot be derived from mrope_position_delta.
        mrope_positions_list = [None] * batch_size
        for batch_idx in range(batch_size):
            mm_input = mm_inputs[batch_idx]
            eviction_request = batch.reqs[batch_idx].eviction_request
            if eviction_request is not None:
                mrope_positions = torch.tensor(
                    eviction_request.position_slice(
                        int(seq_lens_cpu[batch_idx]) - 1, 1
                    ),
                    dtype=torch.int64,
                )
            elif mm_input is None:
                # text only
                mrope_positions = torch.full(
                    (3, 1),
                    seq_lens_cpu[batch_idx] - 1,
                    dtype=torch.int64,
                )
            else:
                mrope_positions = self._expand_mrope_from_input(
                    mm_input, seq_lens_cpu[batch_idx]
                )
            mrope_positions_list[batch_idx] = mrope_positions

        self.mrope_positions = torch.cat(
            mrope_positions_list,
            dim=1,
        ).to(
            dtype=torch.int64,
            device=model_runner.device,
            non_blocking=True,
        )

    def _compute_mrope_positions_extend(
        self,
        model_runner: ModelRunner,
        batch: ScheduleBatch,
        *,
        token_shift: int = 0,
    ):
        text_rows = self._text_only_mrope_positions(batch)
        if text_rows is not None:
            self.mrope_positions = text_rows
            return
        self.mrope_positions = ForwardBatch.extend_mrope_positions_cpu(
            batch, self.seq_lens_cpu, token_shift=token_shift
        ).to(dtype=torch.int64, device=model_runner.device, non_blocking=True)

    @staticmethod
    def extend_mrope_positions_cpu(
        batch: ScheduleBatch, seq_lens_cpu: torch.Tensor, *, token_shift: int = 0
    ) -> torch.Tensor:
        batch_size = seq_lens_cpu.shape[0]
        mm_inputs = batch.multimodal_inputs
        rl_on_policy_target = get_exec().deterministic.rl_on_policy_target
        extend_lens = batch.extend_lens
        prefix_lens = batch.prefix_lens

        # Optimize text-only branch with torch.arange
        mrope_positions_list = [None] * batch_size
        for batch_idx in range(batch_size):
            mm_input = mm_inputs[batch_idx]
            extend_seq_len = extend_lens[batch_idx]
            # An MTP draft row holds the next token, so it reads that token's
            # coordinates; inside an image they do not advance by (1, 1, 1).
            extend_prefix_len = prefix_lens[batch_idx] + token_shift
            eviction_request = batch.reqs[batch_idx].eviction_request
            if eviction_request is not None:
                mrope_positions = torch.tensor(
                    eviction_request.position_slice(extend_prefix_len, extend_seq_len),
                    dtype=torch.int64,
                )
            elif (
                mm_input is None
                or rl_on_policy_target is not None
                or is_true_on_policy_enabled()
            ):
                # text only
                mrope_positions = (
                    torch.arange(
                        extend_prefix_len,
                        extend_prefix_len + extend_seq_len,
                        dtype=torch.int64,
                    )
                    .unsqueeze(0)
                    .repeat(3, 1)
                )
            else:
                mrope_positions = mm_input.mrope_positions[
                    :,
                    extend_prefix_len : extend_prefix_len + extend_seq_len,
                ]
                if mrope_positions.shape[1] < extend_seq_len:
                    # Rows past the saved prompt coordinates: session history's
                    # generated and appended text, or an MTP draft's last row,
                    # which holds the token after the prompt. Both are text, so
                    # the three axes are linear + delta from there.
                    tail_len = extend_seq_len - mrope_positions.shape[1]
                    tail_start = extend_prefix_len + mrope_positions.shape[1]
                    text_positions = ForwardBatch._expand_mrope_from_input(
                        mm_input, tail_start + 1
                    ) + torch.arange(tail_len)
                    mrope_positions = torch.cat(
                        [mrope_positions, text_positions], dim=1
                    )
            mrope_positions_list[batch_idx] = mrope_positions

        return torch.cat(mrope_positions_list, dim=1)

    def _text_only_mrope_positions(
        self, batch: ScheduleBatch
    ) -> Optional[torch.Tensor]:
        """The text-only rows extend_mrope_positions_cpu's loop builds: the same
        values compute_position wrote into self.positions, repeated on the device.
        None sends any other batch to the loop."""
        extend_lens = batch.extend_lens
        prefix_lens = batch.prefix_lens
        positions = self.positions
        text_only = get_exec().deterministic.rl_on_policy_target is not None or all(
            mm_input is None for mm_input in batch.multimodal_inputs
        )
        if (
            batch.dllm_config is not None
            or not text_only
            or any(req.eviction_request is not None for req in batch.reqs)
            or not isinstance(extend_lens, list)
            or not isinstance(prefix_lens, list)
            or self.extend_seq_lens_cpu != extend_lens
            or self.extend_prefix_lens_cpu != prefix_lens
            or positions is None
            or positions.dim() != 1
            or positions.numel() != sum(extend_lens)
        ):
            return None
        return positions.to(torch.int64).unsqueeze(0).repeat(3, 1)

    def _pad_tensor_to_size(self, tensor: torch.Tensor, size: int, *, value: int = 0):
        if value == 0:
            return torch.cat(
                [tensor, tensor.new_zeros(size - tensor.shape[0], *tensor.shape[1:])],
                dim=0,
            )
        else:
            return torch.cat(
                [
                    tensor,
                    tensor.new_full((size - tensor.shape[0], *tensor.shape[1:]), value),
                ],
                dim=0,
            )

    @property
    def logical_forward_mode(self) -> ForwardMode:
        """The mode these rows actually carry.

        ``prepare_mlp_sync_batch`` may relabel a decode batch as a 1-token
        extend so every DP rank presents one shape to the collectives.
        Consumers that need the decode semantics behind the label -- mamba
        state updates, linear-attention gates -- read through it here.
        """
        original = self._original_forward_mode
        if (
            original is not None
            and original.is_decode()
            and self.forward_mode.is_extend()
        ):
            return original
        return self.forward_mode

    def prepare_mlp_sync_batch(self, model_runner: ModelRunner):
        from sglang.srt.batch_overlap.two_batch_overlap import TboForwardBatchPreparer

        assert self.global_num_tokens_cpu is not None
        assert self.global_num_tokens_for_logprob_cpu is not None

        self._original_batch_size = self.batch_size
        global_num_tokens = list(self.global_num_tokens_cpu)
        dp_real_rows = list(self.global_num_tokens_cpu)
        # MegaMoEv2 dispatch is rank-synchronous, so an idle rank still carries the
        # one row _run_mega_routed fabricates for it. HIP-only, False elsewhere.
        mega_moe_idle_materialize = _mega_moe_materializes_idle_rank(self)
        if mega_moe_idle_materialize:
            global_num_tokens = [1] * len(global_num_tokens)
        sync_group_size = len(global_num_tokens)
        attn_tp_size = get_parallel().attn_tp_size

        # Every DP rank must preserve the same complete draft/verify blocks.
        dspark_block_alignment = _dspark_fixed_block_alignment(
            self, model_runner, attn_tp_size, sync_group_size
        )
        prefill_mask = (
            self.dp_spec_prefill_coordination_prefills
            if self.dp_spec_prefill_coordination_applied
            else None
        )
        for i in range(sync_group_size):
            # make sure that the padded length is divisible by attn_tp_size because we may need reduce-scatter across attn_tp dim.
            # there is no reduce-scatter in LM logprob, so we do not need to adjust the padded length for logprob
            slot_alignment = (
                attn_tp_size
                if dspark_block_alignment is None
                or (
                    prefill_mask is not None
                    and len(prefill_mask) == sync_group_size
                    and prefill_mask[i]
                )
                else dspark_block_alignment
            )
            global_num_tokens[i] = ceil_align(global_num_tokens[i], slot_alignment)

        dp_padding_mode = DpPaddingMode.get_dp_padding_mode(
            self.is_extend_in_batch, global_num_tokens
        )
        if _elastic_should_preserve_local_token_counts(
            model_runner=model_runner,
            dp_padding_mode=dp_padding_mode,
            global_num_tokens=global_num_tokens,
        ):
            # Joined ranks require real token counts instead of MAX_LEN padding.
            dp_padding_mode = DpPaddingMode.SUM_LEN
        # Prefill CUDA graphs require every DP rank to run the same captured
        # shape. Under SUM_LEN each rank pads to its own local token
        # count and can select a different capture bucket. This mismatches the
        # rank-coupled communication geometry: DP gather/combine uses
        # all_gather_into_tensor / reduce_scatter_tensor, while MoE backends may
        # use A2A dispatch/combine. Force MAX_LEN so every rank pads to the global
        # max and picks the same bucket.
        #
        # Larger prefills fall back to eager and keep the memory-efficient
        # SUM_LEN. global_num_tokens is identical across ranks (all-gathered),
        # so the decision is consistent cluster-wide.
        #
        # Opt-in: with the env set, an idle (zero-token) DP rank keeps SUM_LEN
        # instead of being padded to the capture bucket, so the step runs
        # eagerly with only the rows that exist.  Off keeps the MAX_LEN path
        # used by GPU prefill on MoE-TP; turn on for EP prefill (e.g. Ascend
        # ascend_ops).
        prefill_cg = get_exec().graph.cuda_graph_config.prefill
        max_len_with_idle_allowed = (
            min(global_num_tokens) > 0
            if envs.SGLANG_ENABLE_PREFILL_GRAPH_IDLE_RANK_EAGER.get()
            else True
        )
        if (
            self.can_run_dp_prefill_cuda_graph
            and self.is_extend_in_batch
            and prefill_cg.bs
            and max(global_num_tokens) <= max(prefill_cg.bs)
            and max_len_with_idle_allowed
            and not prefill_graph_tolerates_sum_len()
        ):
            # Keep every DP rank on the same captured token bucket. The raw
            # global maximum can sit between buckets, while the BCG replay
            # requires a common padded shape for MoE collectives and attention.
            bucket = min(
                size for size in prefill_cg.bs if size >= max(global_num_tokens)
            )
            prefill_runner = model_runner.prefill_cuda_graph_runner
            if prefill_runner is not None and prefill_runner.can_replay_dp_padding(
                dp_real_rows, bucket
            ):
                dp_padding_mode = DpPaddingMode.MAX_LEN
                global_num_tokens = [bucket] * sync_group_size
            else:
                self.can_run_dp_prefill_cuda_graph = False
        if self.dp_spec_prefill_coordination_applied:
            # Preserve each rank's forward mode on coordinated steps.
            dp_padding_mode = DpPaddingMode.SUM_LEN
        self.dp_padding_mode = dp_padding_mode
        # Read once here, where dp_padding_mode is final: the idle-row branch
        # below runs after another arm may have rewritten self.forward_mode.
        materializes_dummy_extend = mega_moe_idle_materialize or (
            self.is_extend_in_batch and dp_padding_mode.is_max_len()
        )

        if dp_padding_mode.is_max_len():
            # when DP gather mode is all gather, we will use
            # all_gather_into_tensor to gather hidden states, where transferred
            # tokens should be padded to the same length. We will also use
            # reduce-scatter instead of all-reduce after MLP.
            max_num_tokens = max(global_num_tokens)
            global_num_tokens = [max_num_tokens] * sync_group_size
            buffer_len = max_num_tokens * sync_group_size
        else:
            buffer_len = sum(global_num_tokens)

        num_tokens = global_num_tokens[dp_slot_in(global_num_tokens)]

        self.attn_tp_sequence_sharded = model_runner.attn_tp_sequence_sharded(
            num_tokens
        )

        self.global_dp_buffer_len = buffer_len
        self.global_num_tokens_padded_cpu = global_num_tokens
        set_dp_buffer_len_from_batch(self)
        set_is_extend_in_batch(self.is_extend_in_batch)

        bs = self.batch_size

        if (
            self.forward_mode.is_decode()
            or self.forward_mode.is_target_verify()
            or self.forward_mode.is_draft_extend_v2()
            or self.forward_mode.is_idle()
        ):
            # TARGET_VERIFY counts as extend; hybrid-SSM verify batches keep their
            # verify layout. MTP draft workers ("*E", no mamba layer) count as hybrid.
            hybrid_ssm = mambaish_config(model_runner.model_config) is not None or (
                model_runner.is_draft_worker
                and getattr(
                    model_runner.model_config.hf_config,
                    "mtp_hybrid_override_pattern",
                    None,
                )
                is not None
            )
            if (
                hybrid_ssm
                and self.spec_info is not None
                and not self.spec_info.is_draft_input()
            ):
                if self.forward_mode.is_idle():
                    self._original_forward_mode = self.forward_mode
                    self.forward_mode = ForwardMode.TARGET_VERIFY
                # Invert the spec_scale_global_num_tokens scaling.
                bs = self.batch_size = num_tokens // self.spec_info.num_tokens_per_req
            elif materializes_dummy_extend:
                self._original_forward_mode = self.forward_mode
                self.forward_mode = ForwardMode.EXTEND
                # Fabricate a single dummy request covering num_tokens for an
                # empty (idle) rank. Ranks reach this once MAX_LEN is forced for
                # the prefill breakable CUDA graph (idle + prefill), which needs
                # every DP rank to run the same captured shape. The `else`
                # branch handles decode rows padded to a 1-token extend: full
                # attention runs them as real 1-token extends, while the mamba
                # layers read back through the relabel via logical_forward_mode.
                if self.seq_lens.shape[0] == 0:
                    dev = self.seq_lens.device
                    num_tokens_int = int(num_tokens)
                    self.extend_num_tokens = num_tokens_int
                    # Device-side fills avoid pageable H2D copies
                    # (torch.tensor(..., device=dev)), which call
                    # cudaStreamSynchronize and stall overlap scheduling on idle
                    # DP ranks.
                    self.extend_seq_lens = torch.full(
                        (1,), num_tokens_int, dtype=torch.int32, device=dev
                    )
                    self.extend_prefix_lens = torch.zeros(
                        1, dtype=self.seq_lens.dtype, device=dev
                    )
                    self.extend_start_loc = torch.zeros(
                        1, dtype=torch.int32, device=dev
                    )
                    self.seq_lens = torch.full(
                        (1,), num_tokens_int, dtype=self.seq_lens.dtype, device=dev
                    )
                    # orig_seq_lens is not padded by _pad_inputs_to_size, so
                    # fabricate it to match the dummy request (the breakable
                    # prefill CUDA graph runner reads it).
                    self.orig_seq_lens = torch.full(
                        (1,), num_tokens_int, dtype=self.orig_seq_lens.dtype, device=dev
                    )
                    self.seq_lens_sum = num_tokens_int
                    if self.seq_lens_cpu is not None:
                        self.seq_lens_cpu = torch.tensor(
                            [num_tokens_int], dtype=self.seq_lens.dtype
                        )
                    self.extend_prefix_lens_cpu = [0]
                    self.extend_seq_lens_cpu = [num_tokens_int]
                    self.extend_logprob_start_lens_cpu = [0]
                    bs = self.batch_size = 1
                    # Keep idle fabricated rows masked. Bump the GLOBAL scalar;
                    # the LOCAL count is derived from it downstream.
                    # (global_num_token_non_padded is None unless
                    # moe_ep_size > 1.)
                    if self._original_forward_mode.is_idle():
                        if self.global_num_token_non_padded is not None:
                            self.global_num_token_non_padded.fill_(0)
                        self.global_num_token_non_padded_cpu = 0
                    else:
                        if self.global_num_token_non_padded is not None:
                            self.global_num_token_non_padded.fill_(num_tokens_int)
                        self.global_num_token_non_padded_cpu = num_tokens_int
                else:
                    self.extend_num_tokens = bs
                    self.extend_seq_lens = torch.full_like(self.seq_lens, 1)
                    self.extend_prefix_lens = self.seq_lens - 1
                    self.extend_start_loc = torch.arange(
                        bs, dtype=torch.int32, device=self.seq_lens.device
                    )
                    self.extend_prefix_lens_cpu = (
                        (self.seq_lens_cpu - 1).tolist()
                        if self.seq_lens_cpu is not None
                        and self.seq_lens_cpu.shape[0] == self.seq_lens.shape[0]
                        else self.extend_prefix_lens.cpu().tolist()
                    )
                    self.extend_seq_lens_cpu = [1] * self.seq_lens.shape[0]
                    self.extend_logprob_start_lens_cpu = self.extend_prefix_lens_cpu
            else:
                if self.spec_info is not None:
                    # Invert the spec_scale_global_num_tokens scaling.
                    bs = self.batch_size = (
                        num_tokens // self.spec_info.num_tokens_per_req
                    )
                else:
                    bs = self.batch_size = num_tokens
        elif self.forward_mode.is_extend():
            self.extend_num_tokens = num_tokens

        # padding
        self._pad_inputs_to_size(model_runner, num_tokens, bs)
        self.global_num_tokens_cpu = global_num_tokens
        device = (
            self.global_num_tokens_gpu.device
            if self.global_num_tokens_gpu is not None
            else self.seq_lens.device
        )
        self.use_pin_memory = is_pin_memory_available(device)
        if self.global_num_tokens_gpu is None:
            self.global_num_tokens_gpu = torch.empty(
                len(global_num_tokens), dtype=torch.int64, device=device
            )
        dsts = [self.global_num_tokens_gpu]
        vals = [global_num_tokens]
        if self.global_num_tokens_for_logprob_gpu is None:
            self.global_num_tokens_for_logprob_gpu = torch.empty(
                len(self.global_num_tokens_for_logprob_cpu),
                dtype=torch.int64,
                device=device,
            )
            dsts.append(self.global_num_tokens_for_logprob_gpu)
            vals.append(self.global_num_tokens_for_logprob_cpu)
        if (
            dp_padding_mode.is_max_len()
            and not self.is_extend_in_batch
            and self.spec_info is None
            and _dp_tp_moe_skips_pad_rows()
            and _model_skips_dp_pad_rows(model_runner)
        ):
            self.dp_real_rows_gpu = torch.empty(
                len(dp_real_rows), dtype=torch.int64, device=device
            )
            dsts.append(self.dp_real_rows_gpu)
            vals.append(dp_real_rows)
        write_mlp_sync_counts(dsts, vals)
        # Exchanged here, not in the model forward: every rank reaches this point
        # after reshaping its batch and before it picks a prefill graph or eager.
        if (
            self.is_extend_in_batch
            and sync_group_size > 1
            and not model_runner.is_draft_worker
        ):
            local_late_rows = model_runner.attn_backend.late_layer_num_tokens(self)
            if local_late_rows is not None:
                tail_graph_compatible = (
                    self.forward_mode.is_idle()
                    or self.forward_mode.is_extend_without_speculative()
                )
                late_layout = torch.empty(2 * sync_group_size, dtype=torch.int64)
                all_gather_single(
                    late_layout,
                    torch.tensor(
                        [local_late_rows, tail_graph_compatible], dtype=torch.int64
                    ),
                    group=get_parallel().tp_group.cpu_group,
                )
                late_rows, tail_graph_votes = late_layout.view(-1, 2).T.tolist()
                self.global_late_layer_num_tokens_cpu = late_rows
                self.global_late_layer_tail_graph_compatible = all(tail_graph_votes)

        TboForwardBatchPreparer.prepare(
            batch=self, is_draft_worker=model_runner.is_draft_worker
        )
        # TODO: The following is added to make sure sub-batch input_ids are padded
        # to the multiple of attn_tp_size. It can likely be removed after this
        # function is refactored and merged into the Scheduler.
        if self.tbo_children:
            for child in self.tbo_children:
                child._pad_tbo_child_inputs(model_runner)

    def _pad_tbo_child_inputs(self, model_runner: ModelRunner):
        """A decode child pads its requests with its tokens, as the decode arm of
        ``prepare_mlp_sync_batch`` does for the whole batch."""
        bs = self.batch_size
        if self.forward_mode.is_decode() and self.spec_info is None:
            bs = self.batch_size = self.tbo_padded_len
        self._pad_inputs_to_size(model_runner, self.tbo_padded_len, bs)

    def _pad_inputs_to_size(self, model_runner: ModelRunner, num_tokens, bs):
        # padding
        self._original_num_tokens = self.positions.shape[0]
        self.input_ids = self._pad_tensor_to_size(self.input_ids, num_tokens)
        if self.input_embeds is not None:
            # Keep token-aligned inputs consistent after padding.
            self.input_embeds = self._pad_tensor_to_size(self.input_embeds, num_tokens)
        if (
            self.mm_input_embeds is not None
            and self.mm_input_embeds.shape[0] < num_tokens
        ):
            # A draft reads the target's mm embeds in place of its input_ids.
            self.mm_input_embeds = self._pad_tensor_to_size(
                self.mm_input_embeds, num_tokens
            )
        self.req_pool_indices = self._pad_tensor_to_size(self.req_pool_indices, bs)
        if self.req_pool_indices_cpu is not None:
            self.req_pool_indices_cpu = self._pad_tensor_to_size(
                self.req_pool_indices_cpu, bs
            )
        if self.lora_ids is not None:
            self.lora_ids.extend((bs - len(self.lora_ids)) * [None])

        seq_len_fill_value = (
            model_runner.attn_backend.get_cpu_graph_seq_len_fill_value()
            if _is_cpu
            else model_runner.attn_backend.get_cuda_graph_seq_len_fill_value()
        )
        # Keep gpu_only batches sync-free: leave seq_lens_sum None and let the
        # attention backend over-allocate from an upper bound (see #26738).
        if self.seq_lens_sum is not None:
            self.seq_lens_sum = self.seq_lens_sum + seq_len_fill_value * (
                bs - self.seq_lens.shape[0]
            )
        self.seq_lens = self._pad_tensor_to_size(
            self.seq_lens, bs, value=seq_len_fill_value
        )
        if self.seq_lens_cpu is not None:
            self.seq_lens_cpu = self._pad_tensor_to_size(
                self.seq_lens_cpu, bs, value=seq_len_fill_value
            )

        self.out_cache_loc = self._pad_tensor_to_size(self.out_cache_loc, num_tokens)
        if self.origin_out_cache_loc is not None:
            self.origin_out_cache_loc = self._pad_tensor_to_size(
                self.origin_out_cache_loc, num_tokens
            )
        if self.encoder_lens is not None:
            self.encoder_lens = self._pad_tensor_to_size(self.encoder_lens, bs)
        self.positions = self._pad_tensor_to_size(self.positions, num_tokens)
        if self.mamba_track_indices is not None:
            self.mamba_track_indices = self._pad_tensor_to_size(
                self.mamba_track_indices, bs
            )
        if self.mamba_prefill_track_mask_cpu is not None:
            self.mamba_prefill_track_mask_cpu = self.mamba_prefill_track_mask_cpu + [
                False
            ] * (bs - len(self.mamba_prefill_track_mask_cpu))
        if self.mamba_track_seqlens_cpu is not None:
            self.mamba_track_seqlens_cpu = self.mamba_track_seqlens_cpu + [0] * (
                bs - len(self.mamba_track_seqlens_cpu)
            )
        if self.mamba_track_mask is not None:
            self.mamba_track_mask = self._pad_tensor_to_size(self.mamba_track_mask, bs)
        if self.mamba_track_seqlens is not None:
            self.mamba_track_seqlens = self._pad_tensor_to_size(
                self.mamba_track_seqlens, bs
            )

        if self.mrope_positions is not None:
            self.mrope_positions = torch.cat(
                [
                    self.mrope_positions,
                    self.mrope_positions.new_zeros(
                        3, num_tokens - self.mrope_positions.shape[1]
                    ),
                ],
                dim=1,
            )

        # Draft-extend padding uses the fixed per-request token width.
        dummy_extend_len = 0
        if (
            self.spec_info is not None
            and self.forward_mode.is_draft_extend_v2()
            and self.spec_info.num_tokens_per_req > 0
        ):
            dummy_extend_len = self.spec_info.num_tokens_per_req

        if self.extend_seq_lens is not None:
            self.extend_seq_lens = self._pad_tensor_to_size(
                self.extend_seq_lens, bs, value=dummy_extend_len
            )
        if self.extend_prefix_lens is not None:
            self.extend_prefix_lens = self._pad_tensor_to_size(
                self.extend_prefix_lens, bs
            )
        # Rebind, never extend in place: pre-pad attention plans hold these lists,
        # and extend_logprob_start_lens_cpu aliases the ScheduleBatch's list.
        if self.extend_seq_lens_cpu is not None:
            self.extend_seq_lens_cpu = self.extend_seq_lens_cpu + [dummy_extend_len] * (
                bs - len(self.extend_seq_lens_cpu)
            )
        if self.extend_prefix_lens_cpu is not None:
            self.extend_prefix_lens_cpu = self.extend_prefix_lens_cpu + [0] * (
                bs - len(self.extend_prefix_lens_cpu)
            )
        if self.extend_logprob_start_lens_cpu is not None:
            self.extend_logprob_start_lens_cpu = self.extend_logprob_start_lens_cpu + (
                [0] * (bs - len(self.extend_logprob_start_lens_cpu))
            )

        if self.rids_int is not None:
            self.rids_int = self._pad_tensor_to_size(self.rids_int, bs)
            if self.sampling_info is not None:
                self.sampling_info.rids_int = self.rids_int
        if self.bootstrap_room_ids_int is not None:
            self.bootstrap_room_ids_int = self._pad_tensor_to_size(
                self.bootstrap_room_ids_int, bs, value=-1
            )
            if self.sampling_info is not None:
                self.sampling_info.bootstrap_room_ids_int = self.bootstrap_room_ids_int

        if self.spec_info is not None and self.spec_info.is_draft_input():
            spec_info = self.spec_info
            self.output_cache_loc_backup = self.out_cache_loc
            self.hidden_states_backup = spec_info.hidden_states
            # Draft input types carry different subsets of the shared fields.
            if getattr(spec_info, "topk_p", None) is not None:
                spec_info.topk_p = self._pad_tensor_to_size(spec_info.topk_p, bs)
            if getattr(spec_info, "topk_index", None) is not None:
                spec_info.topk_index = self._pad_tensor_to_size(
                    spec_info.topk_index, bs
                )
            if spec_info.hidden_states is not None:
                spec_info.hidden_states = self._pad_tensor_to_size(
                    spec_info.hidden_states, num_tokens
                )
            spec_info.pad_batch(self._pad_tensor_to_size, bs)

    def _forward_num_tokens(self) -> int:
        """Token width of this forward (``input_embeds`` over ``input_ids``), as
        the model counts it for its SP gate."""
        if self.input_embeds is not None:
            return self.input_embeds.shape[0]
        return self.input_ids.shape[0]

    def prepare_attn_tp_scatter_input(self, model_runner: ModelRunner):
        from sglang.srt.layers.layer_boundary import get_attn_tp_context

        # Pure TP+SP has no MLP-sync pass, so stamp the decision here.
        self.attn_tp_sequence_sharded = model_runner.attn_tp_sequence_sharded(
            self._forward_num_tokens()
        )

        attn_tp_context = get_attn_tp_context()
        input_scattered = attn_tp_context.use_input_scattered(self)
        if not input_scattered:
            return
        assert self.forward_mode.is_extend()
        tokens = self.input_ids.shape[0]
        rank_size = get_parallel().tp_size
        tokens_padded = (tokens + rank_size - 1) // rank_size * rank_size
        self._pad_inputs_to_size(model_runner, tokens_padded, self.batch_size)

    def post_forward_mlp_sync_batch(self, logits_output: LogitsProcessorOutput):
        if self._original_forward_mode is not None:
            self.forward_mode = self._original_forward_mode
        if self._original_batch_size is not None:
            self.batch_size = self._original_batch_size
        # The TBO split is derived from the padded batch; drop it with the padding
        # so a re-prepare (the rank-fault retry) rebuilds it instead of asserting.
        self.tbo_children = None
        bs = self.batch_size

        # MLP-sync padding appended dummy rows after the real ones; slice the
        # per-request tensors back so post-forward consumers (seeded sampling,
        # ngram token-table updates) never see the padding. The draft-decode
        # branch below does the same for speculative batches.
        if self.spec_info is None and self._original_num_tokens is not None:
            self.positions = self.positions[: self._original_num_tokens]
            self.seq_lens = self.seq_lens[:bs]
            self.req_pool_indices = self.req_pool_indices[:bs]
            if self.req_pool_indices_cpu is not None:
                self.req_pool_indices_cpu = self.req_pool_indices_cpu[:bs]
            if self.seq_lens_cpu is not None:
                self.seq_lens_cpu = self.seq_lens_cpu[:bs]

        if self.spec_info is not None:
            if self.forward_mode.is_decode():  # draft
                num_tokens = self.hidden_states_backup.shape[0]
                self.positions = self.positions[:num_tokens]
                self.seq_lens = self.seq_lens[:bs]
                self.req_pool_indices = self.req_pool_indices[:bs]
                if self.req_pool_indices_cpu is not None:
                    self.req_pool_indices_cpu = self.req_pool_indices_cpu[:bs]
                if self.seq_lens_cpu is not None:
                    self.seq_lens_cpu = self.seq_lens_cpu[:bs]
                if logits_output.next_token_logits is not None:
                    logits_output.next_token_logits = logits_output.next_token_logits[
                        :num_tokens
                    ]
                logits_output.hidden_states = logits_output.hidden_states[:num_tokens]
            elif self.forward_mode.is_target_verify():  # verify
                num_tokens = bs * self.spec_info.num_tokens_per_req
                if logits_output.next_token_logits is not None:
                    logits_output.next_token_logits = logits_output.next_token_logits[
                        :num_tokens
                    ]
                if logits_output.hidden_states is not None:
                    logits_output.hidden_states = logits_output.hidden_states[
                        :num_tokens
                    ]
            elif (
                self.spec_info.spec_input_type == SpecInputType.EAGLE_DRAFT_EXTEND
                and not self.forward_mode.is_draft_extend_v2()
            ):
                if self.spec_info.num_correct_drafts is not None:
                    self.spec_info.num_correct_drafts = (
                        self.spec_info.num_correct_drafts[:bs]
                    )
                if self.spec_info.num_accept_tokens is not None:
                    self.spec_info.num_accept_tokens = self.spec_info.num_accept_tokens[
                        :bs
                    ]
                if self.extend_seq_lens is not None:
                    self.extend_seq_lens = self.extend_seq_lens[:bs]
                if logits_output.next_token_logits is not None:
                    logits_output.next_token_logits = logits_output.next_token_logits[
                        :bs
                    ]
                if logits_output.hidden_states is not None:
                    logits_output.hidden_states = logits_output.hidden_states[:bs]
            elif self.forward_mode.is_draft_extend_v2():  # draft extend_v2
                bs = bs * self.spec_info.num_tokens_per_req
                if logits_output.next_token_logits is not None:
                    logits_output.next_token_logits = logits_output.next_token_logits[
                        :bs
                    ]
                if logits_output.hidden_states is not None:
                    logits_output.hidden_states = logits_output.hidden_states[:bs]
            elif self.forward_mode.is_extend() or self.forward_mode.is_idle():
                if self.forward_mode.is_idle():
                    self.positions = self.positions[:bs]
                    self.seq_lens = self.seq_lens[:bs]
                    self.req_pool_indices = self.req_pool_indices[:bs]
                    if self.seq_lens_cpu is not None:
                        self.seq_lens_cpu = self.seq_lens_cpu[:bs]
                if logits_output.next_token_logits is not None:
                    logits_output.next_token_logits = logits_output.next_token_logits[
                        :bs
                    ]
                if logits_output.hidden_states is not None:
                    logits_output.hidden_states = logits_output.hidden_states[:bs]

            if hasattr(self, "hidden_states_backup"):
                self.spec_info.hidden_states = self.hidden_states_backup
            if hasattr(self, "output_cache_loc_backup"):
                self.out_cache_loc = self.output_cache_loc_backup

        elif self.forward_mode.is_decode() or self.forward_mode.is_idle():
            logits_output.next_token_logits = logits_output.next_token_logits[:bs]
            if logits_output.hidden_states is not None:
                logits_output.hidden_states = logits_output.hidden_states[:bs]
        elif self.forward_mode.is_extend():
            # Drop the MLP-sync pad rows: a spec draft re-pads the hidden states to
            # its own bucket. seq_lens_sum also counts the cached prefix.
            num_tokens = (
                self._original_num_tokens
                if self._original_num_tokens is not None
                else self.seq_lens_sum
            )
            # A positions read returns only the requested input logprobs.
            if logits_output.next_token_logits is not None:
                logits_output.next_token_logits = logits_output.next_token_logits[
                    :num_tokens
                ]
            if logits_output.hidden_states is not None:
                logits_output.hidden_states = logits_output.hidden_states[:num_tokens]
            if logits_output.mm_input_embeds is not None:
                logits_output.mm_input_embeds = logits_output.mm_input_embeds[
                    :num_tokens
                ]

        # Full aux capture keeps both outputs on the same token rows.
        if (
            logits_output.hidden_states is not None
            and logits_output.last_hidden_states is not None
        ):
            logits_output.last_hidden_states = logits_output.last_hidden_states[
                : logits_output.hidden_states.shape[0]
            ]

    @property
    def can_run_tbo(self):
        return self.tbo_split_seq_index is not None


def enable_num_token_non_padded():
    from sglang.srt.layers.moe.utils import get_moe_a2a_backend

    # Elastic joiners also need graph padding masked after joining WORLD; a
    # customized A2A backend consumes the count whatever the EP size.
    if (
        get_parallel().moe_ep_size > 1
        or world_dp_gather_enabled()
        or get_moe_a2a_backend().is_customized()
    ):
        return True
    # DP attention + TP MoE gathers each rank's whole padded chunk into the MoE,
    # so the model needs the real count to zero the pad rows (see
    # deepseek_common.moe_transport).
    return _dp_tp_moe_masks_pad_rows()


@lru_cache(maxsize=1)
def _dp_tp_moe_skips_pad_rows() -> bool:
    """CUDA: route the padding rows of a MAX_LEN decode DP gather to no expert.

    DP attention + TP MoE gathers every rank's whole padded slot, and the router
    would send each padding row to experts like a real token. Covers the layout
    where each DP rank owns one contiguous slot of the gathered buffer.
    """
    from sglang.srt.layers.moe.utils import is_moe_input_scattered_across_dp_ranks

    parallel = get_parallel()
    return (
        _is_cuda
        and parallel.attn_dp_size > 1
        and parallel.attn_tp_size == 1
        and parallel.attn_cp_size == 1
        and parallel.moe_ep_size == 1
        and not is_moe_input_scattered_across_dp_ranks()
        and not world_dp_gather_enabled()
        and not get_exec().overlap.enable_two_batch_overlap
    )


def resolve_moe_skips_dp_pad_rows(model: torch.nn.Module) -> bool:
    """False for a model whose router keeps the padding rows routed
    (``moe_skips_dp_pad_rows = False``): decode builds no counts for it.
    ModelRunner resolves this once per loaded model."""
    return getattr(model, "moe_skips_dp_pad_rows", True)


def _model_skips_dp_pad_rows(model_runner: ModelRunner) -> bool:
    # Runners that never loaded a model (test stand-ins) keep the default.
    return getattr(model_runner, "moe_skips_dp_pad_rows", True)


@lru_cache(maxsize=1)
def _dp_tp_moe_masks_pad_rows() -> bool:
    from sglang.srt.layers.moe.utils import get_moe_a2a_backend

    return (
        _is_hip and get_parallel().attn_dp_size > 1 and get_moe_a2a_backend().is_none()
    )


def build_inner_fb_view(
    forward_batch: ForwardBatch,
    *,
    bs: int,
    forward_mode: ForwardMode,
    encoder_lens: Optional[torch.Tensor] = None,
):
    """Build a ForwardBatch-like view for MultiStep draft wrapper dispatch.

    MultiStep draft wrappers (FlashInferMultiStepDraftBackend,
    AiterMultiStepDraftBackend, TritonMultiStepDraftBackend, etc.) need
    to dispatch to per-step inner backends'
    :py:meth:`AttentionBackend.init_forward_metadata_out_graph` with an
    overridden ``forward_mode`` (typically pinned to ``DECODE``) and
    sometimes overridden ``encoder_lens``. The result is a thin
    namespace mirroring just the fields backend init reads, avoiding
    the cost of allocating a real ``ForwardBatch``.

    ``actual_forward_mode`` carries the original runtime
    ``forward_batch.forward_mode`` (e.g., spec-decode draft) so backends
    that check it for IDLE substitution (DSV4) see the unaltered value.
    """
    from types import SimpleNamespace

    return SimpleNamespace(
        batch_size=bs,
        forward_mode=forward_mode,
        actual_forward_mode=forward_batch.forward_mode,
        input_ids=getattr(forward_batch, "input_ids", None),
        positions=getattr(forward_batch, "positions", None),
        req_pool_indices=forward_batch.req_pool_indices,
        seq_lens=forward_batch.seq_lens,
        seq_lens_sum=forward_batch.seq_lens_sum,
        seq_lens_cpu=forward_batch.seq_lens_cpu,
        encoder_lens=encoder_lens,
        out_cache_loc=getattr(forward_batch, "out_cache_loc", None),
        # A caller may hand in another view that does not carry this field.
        out_cache_loc_virtual=getattr(forward_batch, "out_cache_loc_virtual", None),
        iteration_ids=getattr(forward_batch, "iteration_ids", None),
        iteration_cols=getattr(forward_batch, "iteration_cols", None),
        origin_out_cache_loc=getattr(forward_batch, "origin_out_cache_loc", None),
        out_cache_loc_dsv4=getattr(forward_batch, "out_cache_loc_dsv4", None),
        # A caller may hand in another view that does not carry this field.
        max_seq_len_host=getattr(forward_batch, "max_seq_len_host", None),
        spec_info=forward_batch.spec_info,
        ragged_verify_layout=forward_batch.ragged_verify_layout,
    )


class PPProxyTensors:
    # adapted from https://github.com/vllm-project/vllm/blob/d14e98d924724b284dc5eaf8070d935e214e50c0/vllm/sequence.py#L1103
    tensors: Dict[str, torch.Tensor]

    def __init__(self, tensors):
        # manually define this function, so that
        # Dynamo knows `IntermediateTensors()` comes from this file.
        # Otherwise, dataclass will generate this function by evaluating
        # a string, and we will lose the information about the source file.
        self.tensors = tensors

    def __getitem__(self, key: Union[str, slice]):
        if isinstance(key, str):
            return self.tensors[key]
        elif isinstance(key, slice):
            return self.__class__({k: v[key] for k, v in self.tensors.items()})

    def __setitem__(self, key: str, value: torch.Tensor):
        self.tensors[key] = value

    def __len__(self):
        return len(self.tensors)

    def __eq__(self, other: object):
        return isinstance(other, self.__class__) and self

    def __repr__(self) -> str:
        return f"PPProxyTensors(tensors={self.tensors})"


def draft_input_position_shift(
    model_runner: ModelRunner, forward_mode: ForwardMode
) -> int:
    """How far an MTP draft's rows lead the tokens their row index addresses.

    The draft's row ``t`` holds token ``t+1`` and the target hidden state ``h_t``,
    so it runs at that token's own position: training shifts the tokens and the
    position ids together, and inference shifts the tokens in the draft extends
    and in the decode loop. EAGLE3 and multi-layer EAGLE feed the draft
    unshifted tokens and take no shift.
    """
    return int(
        not forward_mode.is_idle()
        and model_runner.is_draft_worker
        and model_runner.spec_algorithm.is_eagle()
        and not model_runner.spec_algorithm.is_eagle3()
        and not get_spec().enable_multi_layer_eagle
    )


def compute_spec_mrope_positions(
    seq_positions: torch.Tensor,
    multimodal_inputs,
    batch_size: int,
    device,
    *,
    verify_lens: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Build rotary axes without changing the linear positions used for KV ids."""
    seq_positions = seq_positions.reshape(-1)
    if multimodal_inputs is None or all(mm is None for mm in multimodal_inputs):
        return seq_positions.to(torch.int64).flatten().unsqueeze(0).repeat(3, 1)
    deltas = async_h2d_stack(
        [
            torch.zeros(1, dtype=torch.int64)
            if multimodal_inputs[i] is None
            or multimodal_inputs[i].mrope_position_delta is None
            else multimodal_inputs[i].mrope_position_delta.reshape(1)
            for i in range(batch_size)
        ],
        device=device,
    )
    token_deltas = spec_mrope_token_deltas(
        deltas=deltas.reshape(-1),
        num_tokens=seq_positions.numel(),
        verify_lens=verify_lens,
    )
    return (seq_positions + token_deltas).unsqueeze(0).repeat(3, 1)


def compute_position(
    attn_backend: str,
    extend_prefix_lens: torch.Tensor,
    extend_seq_lens: torch.Tensor,
    extend_seq_lens_sum: int,
):
    if support_triton(attn_backend):
        positions, extend_start_loc = compute_position_triton(
            extend_prefix_lens,
            extend_seq_lens,
            extend_seq_lens_sum,
        )
    else:
        positions, extend_start_loc = compute_position_torch(
            extend_prefix_lens, extend_seq_lens
        )
    return positions, extend_start_loc


def compute_position_torch(
    extend_prefix_lens: torch.Tensor, extend_seq_lens: torch.Tensor
):
    positions = torch.cat(
        [
            torch.arange(
                prefix_len, prefix_len + extend_len, device=extend_prefix_lens.device
            )
            for prefix_len, extend_len in zip(extend_prefix_lens, extend_seq_lens)
        ],
        axis=0,
    )
    extend_start_loc = torch.zeros_like(extend_seq_lens)
    extend_start_loc[1:] = torch.cumsum(extend_seq_lens[:-1], dim=0)
    return positions.to(torch.int64), extend_start_loc


def _hash_rids_to_tensor(*, rids: List[str], device: torch.device) -> torch.Tensor:
    values: List[int] = [_stable_hash_str_to_i64(rid) for rid in rids]
    return torch.tensor(values, dtype=torch.int64, device=device)


def _bootstrap_rooms_to_tensor(
    *, bootstrap_rooms: List[Optional[int]], device: torch.device
) -> torch.Tensor:
    values: List[int] = [room if room is not None else -1 for room in bootstrap_rooms]
    return torch.tensor(values, dtype=torch.int64, device=device)


def _stable_hash_str_to_i64(rid: str) -> int:
    digest = hashlib.blake2b(rid.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little", signed=True)
