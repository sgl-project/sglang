from __future__ import annotations

import enum
import functools
import itertools
import logging
import os
from contextlib import nullcontext
from dataclasses import dataclass, field, replace
from typing import (
    TYPE_CHECKING,
    Callable,
    Dict,
    List,
    Literal,
    Optional,
    Tuple,
    TypeVar,
    Union,
)

import msgspec
import torch
import torch.nn.functional as F

from sglang.kernels.arch import current_arch
from sglang.kernels.ops.attention.dsv4.attn_metadata_kernels import (
    BuildCausalSwaPageIndices,
    BuildPageTablePositions,
    ExpandPrefillCausally,
    late_layer_tail_layout,
    late_layer_tail_lens,
)
from sglang.kernels.ops.attention.dsv4.decode_attention_sm100 import (
    can_use_swapab_attention,
)
from sglang.kernels.ops.attention.dsv4.dequant_k_cache import (
    dequantize_k_cache_paged_dsv4,
    fp8_dtype,
    gather_dequant_requant_fp8_paged_dsv4,
)
from sglang.kernels.ops.attention.dsv4.index_logits import (
    deep_gemm_paged_varlen,
    flat_index_logits_row_alignment,
)
from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
from sglang.kernels.ops.attention.dsv4.metadata_kernel import (
    fill_all_compressed_indices,
)
from sglang.kernels.ops.attention.dsv4.metadata_kernel import (
    init_compression_metadata as _init_compression_metadata_triton,
)
from sglang.kernels.ops.attention.dsv4.sparse_prefill_kernels import combined_topk_width
from sglang.kernels.ops.attention.dsv4.topk import TOPK_V2_DETERMINISTIC_MAX_ROW
from sglang.kernels.ops.speculative.dspark.dspark_attn_metadata import (
    BuildBlockSeqLensCausal,
    BuildDsparkSwaPageIndices,
    BuildDsparkSwaRingIndices,
    ComputeDsparkWindowGather,
    swa_ring_rows,
)
from sglang.srt.environ import envs
from sglang.srt.layers.attention.base_attn_backend import (
    AttentionBackend,
    SharedReadEnds,
)
from sglang.srt.layers.attention.dsa.dsa_topk_backend import DSATopKBackend
from sglang.srt.layers.attention.dsa.utils import dsa_use_prefill_cp
from sglang.srt.layers.attention.dsv4.compressor_v2 import (
    CompressorBackendMixin,
    FusedCompressMetadata,
    create_paged_compressor_data,
)
from sglang.srt.layers.attention.dsv4.dsv41_sparse import (
    _rope_fq4,
    fused_low_ratio_compress_supported,
    token_req_indices,
)
from sglang.srt.layers.attention.dsv4.indexer import C4IndexerBackendMixin
from sglang.srt.layers.attention.dsv4.metadata import (
    _LARGE_INDEXER_QUERY_THRESHOLD,
    PagedIndexerMetadata,
    copy_metadata,
    expand_index_page_table,
    maybe_copy_inplace,
)
from sglang.srt.layers.attention.dsv4.online_c128_mtp import OnlineC128MTPController
from sglang.srt.layers.attention.dsv4.sm90_decode import (
    PackedDraftSwa,
    fill_flashmla_sched_meta,
    flashmla_sched_tuned,
    forward_packed_draft,
    packed_draft_rows_per_req,
)
from sglang.srt.layers.attention.dsv4.sparse_prefill_utils import (
    SparsePrefillChunkCache,
    SparsePrefillKVBuffer,
    use_dsv4_q8kv8_sparse_prefill,
)
from sglang.srt.layers.attention.dsv4.v41_indexer import (
    CandidateMetadata,
    CapturedPrefillInputs,
    DecodeInputs,
    PrefillInputs,
    RowShard,
    TopKSelector,
    make_candidate_indexer,
    make_full_topk_indexer,
)
from sglang.srt.layers.attention.dsv4.v41_indexer.scoring import prefill_k_slots
from sglang.srt.layers.attention.dsv4.v41_indexer.sparse_table import (
    SparseTableBackend,
)
from sglang.srt.layers.attention.graph_utils import (
    padded_extend_real_tokens,
    real_rows_scope,
)
from sglang.srt.layers.attention.graph_variants import DSV41_EARLY_VERIFY_VARIANTS
from sglang.srt.layers.attention.verify_mask import (
    VerifyMask,
    maybe_create_verify_mask,
)
from sglang.srt.layers.cp.interleave import (
    InterleaveContextParallelMetadata,
    interleave_rows_per_request,
)
from sglang.srt.layers.cp.utils import (
    cp_materialize_global_token_order,
    is_cp_active,
)
from sglang.srt.layers.dp_attention import (
    get_local_dp_buffer_len,
    resolve_cp_tail_pull_max_bytes,
    set_local_dp_buffer_len,
)
from sglang.srt.layers.dsv41_sm90 import dsv41_sm90_on
from sglang.srt.mem_cache.deepseek_v4_compress_state import KVAndScore
from sglang.srt.mem_cache.deepseek_v4_memory_pool import DeepSeekV4TokenToKVPool
from sglang.srt.model_executor.encoder_swa_replay import folded_replay_lens
from sglang.srt.model_executor.forward_batch_info import (
    ForwardBatch,
    get_server_return_hidden_states_mode,
)
from sglang.srt.model_executor.forward_context import (
    get_attn_backend,
    get_forward_context,
    has_forward_context,
)
from sglang.srt.model_executor.forward_mode import CaptureHiddenMode, ForwardMode
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.breakable_cuda_graph import (
    _current_capture_var,
    eager_on_graph,
)
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.context import (
    is_in_breakable_cuda_graph,
)
from sglang.srt.model_executor.runner_backend_utils.tc_piecewise_cuda_graph import (
    get_tc_piecewise_forward_context,
    is_in_tc_piecewise_cuda_graph,
)
from sglang.srt.model_executor.runner_utils.forked_metadata_prep import (
    join_in_graph_metadata_prep,
)
from sglang.srt.models.deepseek_v4_batched_index_plan import (
    TailSkipPlan,
    bucket_tail_cp_rows,
    plan_per_request_tail_skip,
)
from sglang.srt.runtime_context import (
    get_exec,
    get_parallel,
    get_platform,
    get_spec,
)
from sglang.srt.speculative.eagle_utils import per_step_draft_out_cache_loc
from sglang.srt.speculative.ragged_verify import (
    RaggedVerifyMode,
    compute_target_verify_graph_key,
    compute_uniform_extend_lengths,
    read_ragged_verify_mode,
)
from sglang.srt.utils import ceil_align, is_cuda, is_xpu
from sglang.srt.utils.device import async_h2d, is_pin_memory_available

if TYPE_CHECKING:
    from flash_mla.flash_mla_interface import FlashMLASchedMeta

    from sglang.srt.layers.radix_attention import RadixAttention
    from sglang.srt.managers.schedule_batch import ScheduleBatch
    from sglang.srt.model_executor.model_runner import ModelRunner
    from sglang.srt.speculative.ragged_verify import RaggedVerifyLayout

_is_cuda = is_cuda()
_is_xpu = is_xpu()

logger = logging.getLogger(__name__)

SWA_WINDOW = 128
DEFAULT_INDEX_TOPK = 512
PAGE_INDEX_ALIGNED_SIZE = 64
DSV4_CUTEDSL_H16_PREFILL_BACKEND = "cutedsl_h16"


def _use_dsv4_cutedsl_h16_forward(
    dsv4_prefill_backend: str, forward_batch: ForwardBatch
) -> bool:
    if dsv4_prefill_backend != DSV4_CUTEDSL_H16_PREFILL_BACKEND:
        return False
    if (
        forward_batch.forward_mode != ForwardMode.EXTEND
        or forward_batch._original_forward_mode is not None
        or forward_batch.tbo_parent_token_range is not None
    ):
        return False

    piecewise_context = get_tc_piecewise_forward_context()
    if (
        is_in_breakable_cuda_graph()
        or is_in_tc_piecewise_cuda_graph()
        or (piecewise_context is not None and piecewise_context.full_graph)
        or (_is_cuda and torch.cuda.is_current_stream_capturing())
    ):
        return False

    return True


def _validate_dsv4_cutedsl_h16_combined_topk(max_context_len: int, c4_topk: int) -> int:
    """Validate configured widths and return the fixed C128 JIT bucket."""
    c128_width = combined_topk_width(max(max_context_len // 128, 1), SWA_WINDOW)
    if max(c128_width, combined_topk_width(c4_topk, SWA_WINDOW)) > 16384:
        raise ValueError(
            "cutedsl_h16 combined TOPK exceeds 16384; reduce context length or index_topk"
        )
    return c128_width


def _get_logical_forward_mode(forward_batch: ForwardBatch) -> ForwardMode:
    # IDLE is a real per-DP-rank mode. Do not let a stale _original_forward_mode
    # from a reused/padded ForwardBatch turn an empty rank into TARGET_VERIFY.
    if forward_batch.forward_mode.is_idle():
        return forward_batch.forward_mode
    if forward_batch.forward_mode == ForwardMode.EXTEND:
        return forward_batch.forward_mode
    return (
        getattr(forward_batch, "_original_forward_mode", None)
        or forward_batch.forward_mode
    )


def _get_target_verify_bs(forward_batch: ForwardBatch) -> int:
    actual_forward_mode = getattr(
        forward_batch, "actual_forward_mode", forward_batch.forward_mode
    )
    if actual_forward_mode.is_idle():
        return 0

    spec_info = getattr(forward_batch, "spec_info", None)
    draft_token_num = getattr(spec_info, "draft_token_num", 0)
    draft_token = getattr(spec_info, "draft_token", None)
    if draft_token is None:
        return forward_batch.batch_size
    if draft_token_num <= 0:
        return 0
    draft_count = len(draft_token)
    if draft_count % draft_token_num != 0:
        return 0
    return draft_count // draft_token_num


T = TypeVar("T", bound=Optional[torch.Tensor])


def _pad_last_dim(x: T, multiples_of: int = PAGE_INDEX_ALIGNED_SIZE) -> T:
    if x is None:
        return None
    curr_size = x.shape[-1]
    target_size = ceil_align(curr_size, multiples_of)
    if target_size == curr_size:
        return x  # F.pad would still copy
    return F.pad(x, pad=(0, target_size - curr_size), mode="constant", value=-1)


def _create_flashmla_metadata():
    if get_platform().is_sm120 or _is_xpu:
        return None
    from sglang.kernels.ops.attention.flash_mla_interface import get_mla_metadata

    return get_mla_metadata()[0]


# FlashMLA's head64 sm100 decode scheduling constants; not exported, so they hold
# only for that shape and go stale silently if FlashMLA retunes it.
_FLASHMLA_SCHED_BLOCK_SIZE_N = 64
_FLASHMLA_SCHED_FIXED_OVERHEAD = 5


@functools.lru_cache(maxsize=None)
def _num_sms(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def _fast_flashmla_sched_shape(q: torch.Tensor) -> bool:
    # These layouts use the head64 kernel's schedule constants. Native heads
    # require the newer kernel; V4's specialized head128 kernel stays excluded.
    num_heads, head_dim = q.shape[-2], q.shape[-1]
    if not (q.is_cuda and get_platform().is_blackwell):
        return False
    if num_heads == 64 or (num_heads == 128 and head_dim == 576):
        return True
    if not (1 <= num_heads < 128 and get_platform().is_sm100):
        return False
    from sglang.kernels.ops.attention import flash_mla_interface

    return flash_mla_interface.supports_native_heads()


def _maybe_precompute_flashmla_sched_meta(
    flashmla_metadata,
    *,
    q: torch.Tensor,
    indices: torch.Tensor,
    topk_length: Optional[torch.Tensor],
    extra_indices: Optional[torch.Tensor],
    extra_topk_length: Optional[torch.Tensor],
    schedule: Literal["serial", "parallel", "windowed"] = "serial",
) -> None:
    """Fill the split-KV schedule buffers so `sparse_decode_fwd` skips its own
    `<<<1, 32>>>` scheduling kernel on the decode critical path;
    `flashmla_sched_meta` produces the same schedule bit for bit, or with
    `schedule="windowed"` an equally balanced one in a fraction of the time."""
    if flashmla_metadata is None:
        return
    if getattr(flashmla_metadata, "tile_scheduler_metadata", None) is not None:
        return
    if not _fast_flashmla_sched_shape(q):
        return
    from sglang.kernels.ops.attention import flash_mla_interface
    from sglang.kernels.ops.attention.dsv4.flashmla_sched_meta import (
        META_INTS,
        flashmla_sched_meta,
    )

    b, s_q = q.shape[0], q.shape[1]
    if flash_mla_interface.supports_native_heads():
        # The native-head kernel divides the SMs across head blocks at small
        # batch sizes. The schedule must use the same partition count.
        num_sm_parts = flash_mla_interface.sparse_decode_num_sm_parts(
            b, s_q, q.shape[2]
        )
    else:
        num_sm_parts = max(_num_sms(q.device.index) // s_q, 1)
    if 4 * (5 * b + 1 + num_sm_parts * META_INTS) > 48 * 1024:
        return
    meta = torch.empty((num_sm_parts, META_INTS), dtype=torch.int32, device=q.device)
    num_splits = torch.empty((b + 1,), dtype=torch.int32, device=q.device)
    flashmla_sched_meta(
        meta,
        num_splits,
        topk_length=topk_length,
        extra_topk_length=extra_topk_length,
        block_size_n=_FLASHMLA_SCHED_BLOCK_SIZE_N,
        fixed_overhead_num_blocks=_FLASHMLA_SCHED_FIXED_OVERHEAD,
        topk=indices.shape[-1],
        extra_topk=0 if extra_indices is None else extra_indices.shape[-1],
        schedule=schedule,
    )
    flashmla_metadata.tile_scheduler_metadata = meta
    flashmla_metadata.num_splits = num_splits


def _fill_flashmla_sched_meta_skip_ghost(
    flashmla_metadata,
    *,
    q: torch.Tensor,
    indices: torch.Tensor,
    topk_length: Optional[torch.Tensor],
    extra_indices: Optional[torch.Tensor],
    extra_topk_length: Optional[torch.Tensor],
    live_num_tokens: Optional[torch.Tensor],
    use_q8kv8_cost: bool = False,
) -> None:
    """H20 cost-model schedule skipping trailing ghost rows on device (zero D2H)."""
    if (
        flashmla_metadata is None
        or flashmla_metadata.tile_scheduler_metadata is not None
        or topk_length is None
    ):
        return
    b, s_q, h_q = q.shape[0], q.shape[1], q.shape[2]
    if s_q != 1 or h_q not in (64, 128) or b > 1024:
        return
    from sglang.kernels.ops.attention.dsv4.flashmla_sparse_sched import (
        DEFAULT_OVERHEADS,
        H20_V2_OVERHEADS,
        can_use_h20_swa_nosplit,
        flashmla_sparse_sched_meta,
        flashmla_swa_nosplit_sched_meta,
        resolve_h20_mla_sched_cost,
        use_h20_mla_sched_v2,
    )

    num_sm_parts = max(_num_sms(q.device.index) // (h_q // 64), 1)
    topk = indices.shape[-1]
    extra_topk = 0 if extra_indices is None else extra_indices.shape[-1]
    if can_use_h20_swa_nosplit(
        b=b,
        topk=topk,
        extra_topk=extra_topk,
        num_sm_parts=num_sm_parts,
        extra_topk_length=extra_topk_length,
        device=q.device,
    ):
        meta, num_splits = flashmla_swa_nosplit_sched_meta(
            topk_length=topk_length,
            num_sm_parts=num_sm_parts,
            skip_ghost_rows=True,
            live_num_tokens=live_num_tokens,
        )
    else:
        v2 = use_h20_mla_sched_v2(q.device)
        meta, num_splits = flashmla_sparse_sched_meta(
            topk_length=topk_length,
            extra_topk_length=extra_topk_length,
            topk=topk,
            extra_topk=extra_topk,
            num_sm_parts=num_sm_parts,
            overheads=H20_V2_OVERHEADS if v2 else DEFAULT_OVERHEADS,
            cost=resolve_h20_mla_sched_cost(
                q.device, use_q8kv8_cost=use_q8kv8_cost
            ),
            per_part=True,
            skip_ghost_rows=True,
            live_num_tokens=live_num_tokens,
        )
    flashmla_metadata.tile_scheduler_metadata = meta
    flashmla_metadata.num_splits = num_splits


def _flashmla_v41_splits_kv(
    indices: torch.Tensor, extra_indices: Optional[torch.Tensor], min_topk: int
) -> bool:
    extra_topk = 0 if extra_indices is None else extra_indices.shape[-1]
    return indices.shape[-1] + extra_topk >= min_topk


def _bump_sparse_raw_indices_version(core, compress_ratio: int) -> None:
    bump = getattr(core, "bump_sparse_raw_indices_version", None)
    if callable(bump):
        bump(compress_ratio)

def _low_ratio_source_projections(
    layer, x, q_lora, positions, bufs, run_compressor, run_indexer
):
    if run_indexer and layer.indexer is not None and has_forward_context():
        # Captured candidate-consumer indexers overwrite sparse_raw_indices in
        # place inside the replayed graph segment without calling Python.
        metadata = getattr(get_attn_backend(), "forward_metadata", None)
        core = getattr(metadata, "core_metadata", None)
        get_raw = getattr(core, "sparse_raw_indices", None)
        if callable(get_raw) and get_raw(layer.compress_ratio) is not None:
            _bump_sparse_raw_indices_version(core, layer.compress_ratio)

    real = (
        get_tc_piecewise_forward_context().forward_batch.global_num_token_non_padded_cpu
    )
    if real is None:
        real = x.shape[0]

    # These GEMMs pick their algorithm by M, so at the bucket size the live rows
    # differ from eager; everything downstream is row-independent.
    def put(name, value):
        buf = bufs[name]
        buf[:real].copy_(value)
        buf[real:].zero_()

    if real == 0:
        # An idle DP-attention rank replays on fabricated rows with no live
        # token; a zero-row GEMM is a launch error, so only zero the buffers.
        for buf in bufs.values():
            buf.zero_()
        return

    if run_compressor and layer.compressor is not None:
        if layer.compressor.use_fused_gate:
            put("kv_score", layer.compressor.project_fused(x[:real]))
        else:
            kv, score = layer.compressor.project(x[:real])
            put("kv", kv)
            if score is not None:
                put("score", score)
    if run_indexer and layer.indexer is not None:
        # Only the captured consumers read these; a full top-k layer projects
        # once inside its eager break (index_q_and_weights), so skip them there.
        indexer = layer.indexer
        put("q", indexer.queries(q_lora[:real], layer.freqs_cis[positions[:real]]))
        put("w", indexer.head_weights(x[:real]))


def _prefill_graph_full_topk(layer, x, q_lora, pos, table):
    forward_batch = get_tc_piecewise_forward_context().forward_batch
    get_attn_backend()._prefill_graph_full_topk_break(
        layer, x, q_lora, pos, forward_batch, table
    )


_bcg_prefill_graph_full_topk = eager_on_graph(True)(_prefill_graph_full_topk)
_bcg_low_ratio_source_projections = eager_on_graph(True)(_low_ratio_source_projections)


def _first_rows(act, n: int):
    """First ``n`` rows of ``act``, cut field by field for HIP's quantized activations
    (``Mxfp8Activation``, ``Fp8GridActivation``), which refuse a slice."""
    if isinstance(act, msgspec.Struct):
        return msgspec.structs.replace(
            act, **{k: getattr(act, k)[:n] for k in act.__struct_fields__}
        )
    return act[:n]


def _as_int_list(values) -> Optional[List[int]]:
    if values is None:
        return None
    if isinstance(values, torch.Tensor):
        if values.device.type != "cpu":
            return None
        values = values.tolist()
    return [int(v) for v in values]


_CP_LOW_RATIO_HOIST: Optional[bool] = None


def _cp_low_ratio_hoist_on() -> bool:
    global _CP_LOW_RATIO_HOIST
    if _CP_LOW_RATIO_HOIST is None:
        import os

        _CP_LOW_RATIO_HOIST = os.environ.get(
            "SGLANG_DSV4_CP_HOIST_LOWRATIO", "0"
        ).strip().lower() in ("1", "true", "yes", "on")
    return _CP_LOW_RATIO_HOIST


_CP_FUSED_C2: Optional[bool] = None


def _cp_fused_c2_on() -> bool:
    """``SGLANG_DSV4_CP_FUSED_C2=1``: run the prefill-CP ratio-2 compressor through
    the fused extend kernel (``c2_prefill_norm_rope_store``) instead of the torch
    bring-up path.
    """
    global _CP_FUSED_C2
    if _CP_FUSED_C2 is None:
        import os

        _CP_FUSED_C2 = os.environ.get(
            "SGLANG_DSV4_CP_FUSED_C2", "0"
        ).strip().lower() in ("1", "true", "yes", "on")
    return _CP_FUSED_C2 and dsv41_sm90_on("cp")


def _cp_fused_kv_score(
    projected, total: Optional[int] = None
) -> Optional[torch.Tensor]:
    """``[n, 2 * head_dim]`` fp32 ``| kv | score |`` of an already gathered
    ``(kv, score)`` pair: the single buffer the fused ratio-2 kernel reads a row's
    kv from at ``row * 2D`` and its score at ``row * 2D + D``. None when the pair
    is not the fp32 pair that kernel pools, so the caller keeps the torch path."""
    if projected is None or len(projected) != 2:
        return None
    kv, score = projected
    if (
        kv is None
        or score is None
        or kv.dtype is not torch.float32
        or score.dtype is not torch.float32
        or kv.dim() != 2
        or score.shape != kv.shape
        or (total is not None and kv.shape[0] < total)
    ):
        return None
    if total is not None and kv.shape[0] != total:
        kv = kv[:total]
        score = score[:total]
    return torch.cat([kv, score], dim=1)


def _cp_low_ratio_rows(
    forward_batch, total: int, extend_lens_cpu: Optional[List[int]] = None
):
    """The CP low-ratio sources' per-forward rows, built once per forward.

    ``_forward_low_ratio_sources_cp`` rebuilds the per-request local row counts,
    the request ids and the int64 global positions in every ratio-1/2 layer, but
    all three read only this forward's row layout, so a 43-layer prefill-CP
    forward pays the rebuild once per layer for nothing. Non-CP prefill already
    hoists the same rows onto the metadata (``low_ratio_req_indices`` /
    ``low_ratio_pos_i64``); this is that hoist for the CP path, cached on the
    ForwardBatch the model runner builds per forward. The cached values are what
    the per-layer rebuild computes, so the consumers read the same rows bit for
    bit.

    Off by default (``SGLANG_DSV4_CP_HOIST_LOWRATIO=1``). Nothing is cached while
    a CUDA graph capture is in progress, so a capture never publishes a tensor
    out of the graph's private pool.
    """
    capturing = torch.cuda.is_initialized() and torch.cuda.is_current_stream_capturing()
    if not _cp_low_ratio_hoist_on() or capturing:
        return None
    cached = getattr(forward_batch, "_dsv4_cp_low_ratio_rows", None)
    if cached is not None and cached[0] == total:
        return cached[1]
    if extend_lens_cpu is None:
        extend_lens_cpu = _as_int_list(forward_batch.extend_seq_lens_cpu)
    rows = (
        interleave_rows_per_request(
            extend_lens_cpu,
            get_parallel().attn_cp_rank,
            get_parallel().attn_cp_size,
        ),
        token_req_indices(forward_batch, num_tokens=total),
        forward_batch.positions[:total].to(torch.int64),
    )
    forward_batch._dsv4_cp_low_ratio_rows = (total, rows)
    return rows


def _low_ratio_compression_metadata(
    compress_ratio: int, seq_lens_casual: torch.Tensor, raw_out_loc: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    num_write_tokens = raw_out_loc.shape[0]
    completes_group = seq_lens_casual[:num_write_tokens] % compress_ratio == 0
    out_loc = torch.where(
        completes_group, raw_out_loc.to(torch.int64) // compress_ratio, -1
    )
    topk_lengths_clamp1 = (seq_lens_casual // compress_ratio).clamp_min(1)
    return out_loc, topk_lengths_clamp1.to(torch.int32)


def _low_ratio_sparse_buffers(
    topk_lengths_clamp1: torch.Tensor, topk: int, is_prefill: bool
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    # Not the extra_topk_length the kernel reads: that one comes from positions.
    sparse_topk_lengths = torch.clamp(topk_lengths_clamp1, max=topk)
    page_indices = _pad_last_dim(
        torch.full(
            (topk_lengths_clamp1.size(0), topk),
            -1,
            dtype=torch.int32,
            device=topk_lengths_clamp1.device,
        )
    )
    raw_indices = torch.empty_like(page_indices) if is_prefill else None
    return sparse_topk_lengths, page_indices, raw_indices


def _create_dummy_paged_compress_data(compress_ratio: int):
    return None


def _copy_or_replace(dst, src):
    if dst is not None and src is not None:
        dst.copy_(src)
        return dst
    return src


@dataclass
class DSV4AttnMetadata:
    page_size: int
    page_table: torch.Tensor
    raw_out_loc: torch.Tensor
    cuda_int32_kwargs: dict

    seq_lens_casual: torch.Tensor
    positions_casual: torch.Tensor

    swa_page_indices: torch.Tensor
    swa_topk_lengths: torch.Tensor

    index_topk: int
    # Sorted compress ratios present in this stage; absent ratios keep no
    # buffers or schedules.
    present_ratios: Tuple[int, ...]
    request_window_layout: Optional[object] = None
    # Shared by all layer stores; locations are in SWA space.
    swa_out_cache_loc: Optional[torch.Tensor] = None
    c4_out_loc: Optional[torch.Tensor] = None
    c4_topk_lengths_raw: Optional[torch.Tensor] = None
    c4_topk_lengths_clamp1: Optional[torch.Tensor] = None
    c4_sparse_topk_lengths: torch.Tensor = field(init=False)
    c4_sparse_page_indices: torch.Tensor = field(init=False)
    c4_sparse_raw_indices: Optional[torch.Tensor] = field(init=False, default=None)

    c128_out_loc: Optional[torch.Tensor] = None
    c128_page_indices: Optional[torch.Tensor] = None
    c128_topk_lengths_clamp1: Optional[torch.Tensor] = None

    # The (1, 2) subset of present_ratios: one latent per ratio tokens, at slot
    # raw_out_loc // ratio of the c1 / c2 pool, attended through the extra cache.
    low_ratios: Tuple[int, ...] = ()
    c1_out_loc: Optional[torch.Tensor] = None
    c1_topk_lengths_clamp1: Optional[torch.Tensor] = None
    c1_sparse_topk_lengths: Optional[torch.Tensor] = field(init=False, default=None)
    c1_sparse_page_indices: Optional[torch.Tensor] = field(init=False, default=None)
    c1_sparse_raw_indices: Optional[torch.Tensor] = field(init=False, default=None)
    c2_out_loc: Optional[torch.Tensor] = None
    c2_topk_lengths_clamp1: Optional[torch.Tensor] = None
    c2_sparse_topk_lengths: Optional[torch.Tensor] = field(init=False, default=None)
    c2_sparse_page_indices: Optional[torch.Tensor] = field(init=False, default=None)
    c2_sparse_raw_indices: Optional[torch.Tensor] = field(init=False, default=None)
    # Monotonic per-ratio write counter for in-place ``sparse_raw_indices(ratio)``
    # updates so ``SparsePrefillChunkCache`` can reuse merged indices across
    # consumer layers and invalidate when an index-source layer overwrites in place.
    sparse_raw_indices_version: Dict[int, int] = field(
        init=False,
        default_factory=lambda: {1: 0, 2: 0, 4: 0},
        repr=False,
    )

    # Combined decode tables. Only the c4 tail and lens vary by layer.
    trtllm_swa_lens: Optional[torch.Tensor] = None
    trtllm_c4_indices: Optional[torch.Tensor] = None
    trtllm_c4_lens: Optional[torch.Tensor] = None
    trtllm_c128_indices: Optional[torch.Tensor] = None
    trtllm_c128_lens: Optional[torch.Tensor] = None
    # Lazy eager-prefill caches: qmeta and per-ratio combined tables.
    trtllm_prefill_qmeta: Optional[tuple] = None
    trtllm_prefill_swa_lens: Optional[torch.Tensor] = None
    trtllm_prefill_c4_indices: Optional[torch.Tensor] = None
    trtllm_prefill_c128: Optional[tuple] = None

    c0_flashmla_metadata: FlashMLASchedMeta = field(init=False, repr=False)
    c1_flashmla_metadata: Optional[FlashMLASchedMeta] = field(
        init=False, default=None, repr=False
    )
    c2_flashmla_metadata: Optional[FlashMLASchedMeta] = field(
        init=False, default=None, repr=False
    )
    c4_flashmla_metadata: FlashMLASchedMeta = field(init=False, repr=False)
    c128_flashmla_metadata: FlashMLASchedMeta = field(init=False, repr=False)
    # The packed DSpark draft attention's per-request tables (dsv41_sm90 "decode").
    dspark_packed_draft: Optional[PackedDraftSwa] = field(
        init=False, default=None, repr=False
    )
    # Optional device-side 0-D int32 scalar bounding live prefix rows for ghost-row
    # skipping in FlashMLA (< 0: unbounded). Populated only when
    # SGLANG_OPT_DSV41_FLASHMLA_SKIP_GHOST_ROWS is enabled.
    live_num_tokens: Optional[torch.Tensor] = None

    @property
    def positions(self) -> torch.Tensor:
        return self.positions_casual

    @property
    def has_c4(self) -> bool:
        return 4 in self.present_ratios

    @property
    def has_c128(self) -> bool:
        return 128 in self.present_ratios

    def get_flashmla_metadata(self, compress_ratio: Literal[0, 1, 2, 4, 128]):
        if compress_ratio == 0:
            return self.c0_flashmla_metadata
        elif compress_ratio == 1:
            return self.c1_flashmla_metadata
        elif compress_ratio == 2:
            return self.c2_flashmla_metadata
        elif compress_ratio == 4:
            return self.c4_flashmla_metadata
        elif compress_ratio == 128:
            return self.c128_flashmla_metadata
        else:
            raise ValueError(f"invalid {compress_ratio=}")

    # Per-ratio extra-cache metadata is stored as flat fields; these accessors
    # unify the read and write paths over the ratio.

    def sparse_page_indices(self, compress_ratio: int) -> torch.Tensor:
        """Slots into the ratio's extra cache, -1 padded: the indexer's top-k for
        c1 / c2 / c4, every compressed block up to the position for c128."""
        if compress_ratio == 1:
            return self.c1_sparse_page_indices
        elif compress_ratio == 2:
            return self.c2_sparse_page_indices
        elif compress_ratio == 4:
            return self.c4_sparse_page_indices
        elif compress_ratio == 128:
            return self.c128_page_indices
        raise ValueError(f"invalid {compress_ratio=}")

    def sparse_topk_lengths(self, compress_ratio: int) -> torch.Tensor:
        if compress_ratio == 1:
            return self.c1_sparse_topk_lengths
        elif compress_ratio == 2:
            return self.c2_sparse_topk_lengths
        elif compress_ratio == 4:
            return self.c4_sparse_topk_lengths
        elif compress_ratio == 128:
            return self.c128_topk_lengths_clamp1
        raise ValueError(f"invalid {compress_ratio=}")

    def sparse_raw_indices(self, compress_ratio: int) -> Optional[torch.Tensor]:
        """The top-k as request-local compressed positions, for the sparse
        prefill workspace; allocated for prefill metadata only. Only the indexer
        ratios have one (c128 remaps its page indices instead)."""
        if compress_ratio == 1:
            return self.c1_sparse_raw_indices
        elif compress_ratio == 2:
            return self.c2_sparse_raw_indices
        elif compress_ratio == 4:
            return self.c4_sparse_raw_indices
        raise ValueError(f"invalid {compress_ratio=}")

    def reset_sparse_raw_indices_version(self) -> None:
        self.sparse_raw_indices_version = {1: 0, 2: 0, 4: 0}

    def bump_sparse_raw_indices_version(self, compress_ratio: int) -> int:
        if compress_ratio not in (1, 2, 4):
            raise ValueError(f"invalid {compress_ratio=}")
        versions = getattr(self, "sparse_raw_indices_version", None)
        if versions is None:
            versions = {1: 0, 2: 0, 4: 0}
            self.sparse_raw_indices_version = versions
        next_version = versions.get(compress_ratio, 0) + 1
        versions[compress_ratio] = next_version
        return next_version

    def get_sparse_raw_indices_version(self, compress_ratio: int) -> Optional[int]:
        if compress_ratio not in (1, 2, 4):
            raise ValueError(f"invalid {compress_ratio=}")
        versions = getattr(self, "sparse_raw_indices_version", None)
        if versions is None:
            return None
        return versions.get(compress_ratio)

    def set_sparse_topk(
        self,
        compress_ratio: int,
        *,
        page_indices: torch.Tensor,
        topk_lengths: torch.Tensor,
        raw_indices: Optional[torch.Tensor] = None,
    ) -> None:
        """Writer counterpart of the accessors above."""
        if compress_ratio == 1:
            self.c1_sparse_page_indices = page_indices
            self.c1_sparse_topk_lengths = topk_lengths
            if raw_indices is not None:
                self.c1_sparse_raw_indices = raw_indices
                self.bump_sparse_raw_indices_version(1)
        elif compress_ratio == 2:
            self.c2_sparse_page_indices = page_indices
            self.c2_sparse_topk_lengths = topk_lengths
            if raw_indices is not None:
                self.c2_sparse_raw_indices = raw_indices
                self.bump_sparse_raw_indices_version(2)
        elif compress_ratio == 4:
            self.c4_sparse_page_indices = page_indices
            self.c4_sparse_topk_lengths = topk_lengths
            if raw_indices is not None:
                self.c4_sparse_raw_indices = raw_indices
                self.bump_sparse_raw_indices_version(4)
        elif compress_ratio == 128:
            assert raw_indices is None, "c128 has no raw top-k"
            self.c128_page_indices = page_indices
            self.c128_topk_lengths_clamp1 = topk_lengths
        else:
            raise ValueError(f"invalid {compress_ratio=}")

    def init_trtllm_sparse_buffers(self) -> None:
        """Build tile-padded TRT-LLM tables and lengths for indexed attention
        or SWA-only DSpark blocks; indexed tails are refreshed per layer."""

        num_tokens = self.seq_lens_casual.shape[0]
        swa_width = self.swa_page_indices.shape[1]
        assert self.swa_page_indices.shape[0] == num_tokens
        assert swa_width >= SWA_WINDOW

        # VarSeq reads rows to the 64-token tile boundary. Back every live view
        # with an aligned parent whose extra rows contain inert values.
        n_pad = (num_tokens + 63) // 64 * 64

        def _tile_padded(fill, src=None, width=None):
            shape = (n_pad,) if width is None else (n_pad, width)
            buf = torch.full(shape, fill, **self.cuda_int32_kwargs)
            if src is not None:
                buf[:num_tokens].copy_(src)
            return buf[:num_tokens]

        if n_pad != num_tokens:
            self.seq_lens_casual = _tile_padded(1, self.seq_lens_casual)
            self.swa_page_indices = _tile_padded(
                -1, self.swa_page_indices, width=swa_width
            )
        self.trtllm_swa_lens = _tile_padded(
            SWA_WINDOW,
            (
                self.swa_topk_lengths.clamp_min(SWA_WINDOW)
                if swa_width > SWA_WINDOW
                else None
            ),
        )
        for ratio in self.low_ratios:
            lengths = self.sparse_topk_lengths(ratio)
            if lengths is not None:
                # The FlashMLA metadata clamps empty compressed histories to
                # one. TRT-LLM needs the true zero length: -1 loads zero KV,
                # but does not by itself remove its softmax contribution.
                torch.minimum(lengths, self.seq_lens_casual // ratio, out=lengths)
        indexed_tables = [
            table
            for ratio in (1, 2, 4)
            if ratio in self.present_ratios
            if (table := self.sparse_page_indices(ratio)) is not None
        ]
        if indexed_tables:
            assert swa_width == SWA_WINDOW
            # Ratio 1/2/4 all select index_topk entries. Reuse the per-layer
            # table; its contents are overwritten before every attention call.
            w4 = indexed_tables[0].shape[-1]
            assert all(table.shape[-1] == w4 for table in indexed_tables)
            assert w4 % 4 == 0, f"{w4=}"
            # Unwritten indexed rows remain inert until the per-layer fill.
            self.trtllm_c4_indices = _tile_padded(-1, width=SWA_WINDOW + w4)
            self.trtllm_c4_indices[:, :SWA_WINDOW].copy_(self.swa_page_indices)
            self.trtllm_c4_lens = _tile_padded(SWA_WINDOW)
        if self.c128_page_indices is not None:
            assert swa_width == SWA_WINDOW
            w128 = self.c128_page_indices.shape[-1]
            assert w128 % 4 == 0, f"{w128=}"
            self.trtllm_c128_indices = _tile_padded(-1, width=SWA_WINDOW + w128)
            self.trtllm_c128_indices[:, :SWA_WINDOW].copy_(self.swa_page_indices)
            self.trtllm_c128_indices[:, SWA_WINDOW:].copy_(self.c128_page_indices)
            self.trtllm_c128_lens = _tile_padded(
                SWA_WINDOW,
                (self.c128_topk_lengths_clamp1 + SWA_WINDOW).to(torch.int32),
            )

    def copy_(self, other: DSV4AttnMetadata) -> None:
        copy_metadata(
            src=other,
            dst=self,
            check_eq_fields=[
                "index_topk",
                "page_size",
                "cuda_int32_kwargs",
                "present_ratios",
                "low_ratios",
            ],
            copy_fields=[
                "raw_out_loc",
                "seq_lens_casual",
                "positions_casual",
                "c4_out_loc",
                "c128_out_loc",
                "page_table",
                "swa_page_indices",
                "swa_topk_lengths",
                "c128_page_indices",
                "c128_topk_lengths_clamp1",
                "c4_topk_lengths_raw",
                "c4_topk_lengths_clamp1",
                "c4_sparse_topk_lengths",
                "c4_sparse_page_indices",
                "c4_sparse_raw_indices",
                "c1_out_loc",
                "c1_topk_lengths_clamp1",
                "c1_sparse_topk_lengths",
                "c1_sparse_page_indices",
                "c1_sparse_raw_indices",
                "c2_out_loc",
                "c2_topk_lengths_clamp1",
                "c2_sparse_topk_lengths",
                "c2_sparse_page_indices",
                "c2_sparse_raw_indices",
                "request_window_layout",
                "trtllm_swa_lens",
                "trtllm_c4_indices",
                "trtllm_c4_lens",
                "trtllm_c128_indices",
                "trtllm_c128_lens",
                "live_num_tokens",
            ],
            assign_fields=[
                # Recomputed by the recorded init_forward_metadata_in_graph op
                # each forward; not copied across replays.
                "swa_out_cache_loc",
                "c0_flashmla_metadata",
                "c1_flashmla_metadata",
                "c2_flashmla_metadata",
                "c4_flashmla_metadata",
                "c128_flashmla_metadata",
                "dspark_packed_draft",
                # Eager-only lazy caches are assigned, not content-copied.
                "trtllm_prefill_qmeta",
                "trtllm_prefill_swa_lens",
                "trtllm_prefill_c4_indices",
                "trtllm_prefill_c128",
                "sparse_raw_indices_version",
            ],
        )
        self.sparse_raw_indices_version = dict(other.sparse_raw_indices_version)

    def refresh_for_breakable_cuda_graph_replay_(self, other: DSV4AttnMetadata) -> None:
        assert self.index_topk == other.index_topk
        assert self.page_size == other.page_size
        assert self.cuda_int32_kwargs == other.cuda_int32_kwargs
        assert self.present_ratios == other.present_ratios
        assert self.low_ratios == other.low_ratios

        tensor_copy_fields = [
            "raw_out_loc",
            "seq_lens_casual",
            "positions_casual",
            "c4_out_loc",
            "c128_out_loc",
            "c4_topk_lengths_raw",
            "c4_topk_lengths_clamp1",
            "c4_sparse_topk_lengths",
            "c1_out_loc",
            "c1_topk_lengths_clamp1",
            "c1_sparse_topk_lengths",
            "c2_out_loc",
            "c2_topk_lengths_clamp1",
            "c2_sparse_topk_lengths",
            # Preserve graph-captured table addresses; refill c4 per layer.
            "trtllm_swa_lens",
            "trtllm_c4_indices",
            "trtllm_c4_lens",
            "trtllm_c128_indices",
            "trtllm_c128_lens",
            "live_num_tokens",
        ]
        reference_assign_fields = [
            "page_table",
            "swa_page_indices",
            "swa_topk_lengths",
            "c128_page_indices",
            "c128_topk_lengths_clamp1",
            "c0_flashmla_metadata",
            "c1_flashmla_metadata",
            "c2_flashmla_metadata",
            "c4_flashmla_metadata",
            "c128_flashmla_metadata",
            "dspark_packed_draft",
            # Reset eager-only caches so a replay cannot reuse another shape.
            "trtllm_prefill_qmeta",
            "trtllm_prefill_swa_lens",
            "trtllm_prefill_c4_indices",
            "trtllm_prefill_c128",
        ]
        if self.request_window_layout is not None:
            self.request_window_layout.copy_(other.request_window_layout)
        # Keep graph-captured tensor objects alive for fields that captured
        # kernels read by address; overwrite only their contents.
        for field_name in tensor_copy_fields:
            src_val = getattr(other, field_name)
            dst_val = getattr(self, field_name)
            if src_val is None and dst_val is None:
                continue
            assert dst_val is not None, f"{field_name=} {src_val=} {dst_val=}"
            shape_mismatch = dst_val.shape != src_val.shape
            assert not shape_mismatch or field_name in self._CP_GLOBAL_FIELDS, (
                f"Only CP-global replay metadata may use a shorter live prefix, "
                f"got {field_name=} {src_val.shape=} {dst_val.shape=}"
            )
            _copy_tensor_allowing_storage_alias(
                dst_val, src_val, pad_value=0 if shape_mismatch else None
            )

        # Safe to replace: captured kernels read only the per-replay objects, or
        # the field is produced in-graph before the attention graph break reads it.
        for field_name in reference_assign_fields:
            setattr(self, field_name, getattr(other, field_name))
        self.sparse_raw_indices_version = dict(other.sparse_raw_indices_version)

    def init_compression_metadata(
        self, num_tokens: Optional[int] = None, low_ratio_buffers=None
    ) -> None:
        assert self.page_table.dim() == 2
        # CP pads causal metadata per rank, but cache-write locations stay one per
        # logical token; num_tokens is that unpadded length.
        if num_tokens is None:
            num_tokens = self.seq_lens_casual.shape[0]
        assert (
            self.raw_out_loc.shape[0] == num_tokens
        ), f"{self.raw_out_loc.shape=}, {num_tokens=}"

        if self.has_c4 or self.has_c128:
            # One kernel produces both ratios; compute_page_indices=False only
            # drops the [T, max_c128_len] table, which is c128-only.
            (
                c4_out_loc,
                _,
                c4_topk_lengths_raw,
                c4_topk_lengths_clamp1,
                c128_out_loc,
                _,
                _,
                c128_topk_lengths_clamp1,
                c128_page_indices,
            ) = _init_compression_metadata_triton(
                self.seq_lens_casual,
                self.positions_casual,
                self.raw_out_loc,
                self.page_table,
                self.page_size,
                compute_page_indices=self.has_c128,
            )
            if self.has_c4:
                self.c4_out_loc = c4_out_loc
                self.c4_topk_lengths_raw = c4_topk_lengths_raw
                self.c4_topk_lengths_clamp1 = c4_topk_lengths_clamp1
            if self.has_c128:
                self.c128_out_loc = c128_out_loc
                self.c128_topk_lengths_clamp1 = c128_topk_lengths_clamp1
                self.c128_page_indices = _pad_last_dim(c128_page_indices)

        self.swa_page_indices = _pad_last_dim(self.swa_page_indices)

        if low_ratio_buffers is not None:
            self.c1_out_loc, self.c1_topk_lengths_clamp1 = low_ratio_buffers[:2]
            self.c2_out_loc, self.c2_topk_lengths_clamp1 = low_ratio_buffers[4:6]
            return
        if 1 in self.low_ratios:
            self.c1_out_loc, self.c1_topk_lengths_clamp1 = (
                _low_ratio_compression_metadata(
                    1, self.seq_lens_casual, self.raw_out_loc
                )
            )
        if 2 in self.low_ratios:
            self.c2_out_loc, self.c2_topk_lengths_clamp1 = (
                _low_ratio_compression_metadata(
                    2, self.seq_lens_casual, self.raw_out_loc
                )
            )

    # Cache-write locations stay in global logical order and are intentionally
    # excluded from CP reindexing.
    _CP_REINDEX_FIELDS = [
        "seq_lens_casual",
        "positions_casual",
        "swa_page_indices",
        "swa_topk_lengths",
        "page_table",
    ]
    # Same treatment, None for models without that compress ratio.
    _CP_REINDEX_OPTIONAL_FIELDS = [
        "c4_topk_lengths_raw",
        "c4_topk_lengths_clamp1",
        "c128_page_indices",
        "c128_topk_lengths_clamp1",
        "c1_topk_lengths_clamp1",
        "c2_topk_lengths_clamp1",
    ]
    _CP_GLOBAL_FIELDS = [
        "raw_out_loc",
        "swa_out_cache_loc",
        "c4_out_loc",
        "c128_out_loc",
        "c1_out_loc",
        "c2_out_loc",
    ]

    def apply_cp_reindex(
        self,
        num_tokens: Optional[int] = None,
        local_index: Optional[torch.Tensor] = None,
    ) -> None:
        cp_rank = get_parallel().attn_cp_rank
        cp_size = get_parallel().attn_cp_size
        pre_global_len = self.seq_lens_casual.shape[0]
        if local_index is not None:
            idx = local_index
            expected_local_len = local_index.shape[0]
        else:
            idx = slice(cp_rank, None, cp_size)
            assert pre_global_len % cp_size == 0, (
                f"apply_cp_reindex: global token count {pre_global_len} is not divisible by cp_size={cp_size}. "
                "CP round-robin requires padding to ensure divisibility."
            )
            expected_local_len = pre_global_len // cp_size
        if num_tokens is None:
            num_tokens = pre_global_len
        for field_name in self._CP_REINDEX_FIELDS + self._CP_REINDEX_OPTIONAL_FIELDS:
            val = getattr(self, field_name, None)
            if val is None:
                assert (
                    field_name in self._CP_REINDEX_OPTIONAL_FIELDS
                ), f"CP reindex: {field_name} is None"
                continue
            assert isinstance(
                val, torch.Tensor
            ), f"CP reindex: {field_name} is {type(val)}, expected Tensor"
            val = val[idx].contiguous()
            setattr(self, field_name, val)
            assert val.shape[0] == expected_local_len, (
                f"apply_cp_reindex post-condition: {field_name}.shape[0]={val.shape[0]} "
                f"!= expected_local_len={expected_local_len} (cp_size={cp_size})"
            )
        for field_name in self._CP_GLOBAL_FIELDS:
            val = getattr(self, field_name, None)
            if val is None:
                continue
            assert val.shape[0] == num_tokens, (
                f"apply_cp_reindex post-condition: global field {field_name}.shape[0]={val.shape[0]} "
                f"!= num_tokens={num_tokens} (must remain global for compressor write path)"
            )

    def init_flashmla_related(self, is_prefill: bool = False, low_ratio_buffers=None):
        self.reset_sparse_raw_indices_version()
        assert self.index_topk in (512, 1024), (
            f"unexpected index_topk={self.index_topk}; "
            "supported: 512 (small) or 1024 (large)"
        )
        if self.has_c4:
            assert self.c4_topk_lengths_clamp1 is not None
            self.c4_sparse_topk_lengths = torch.clamp(
                self.c4_topk_lengths_clamp1, max=self.index_topk
            )
            self.c4_sparse_page_indices = torch.full(
                (self.c4_topk_lengths_clamp1.size(0), self.index_topk),
                -1,
                dtype=torch.int32,
                device=self.c4_topk_lengths_clamp1.device,
            )
            self.c4_sparse_page_indices = _pad_last_dim(self.c4_sparse_page_indices)
            if is_prefill:
                self.c4_sparse_raw_indices = torch.empty_like(
                    self.c4_sparse_page_indices
                )
        else:
            self.c4_sparse_topk_lengths = None
            self.c4_sparse_page_indices = None
            self.c4_sparse_raw_indices = None
        self.c0_flashmla_metadata = _create_flashmla_metadata()
        self.c4_flashmla_metadata = _create_flashmla_metadata() if self.has_c4 else None
        self.c128_flashmla_metadata = (
            _create_flashmla_metadata() if self.has_c128 else None
        )
        if low_ratio_buffers is not None:
            assert not is_prefill and self.low_ratios == (1, 2)
            self.c1_sparse_topk_lengths, self.c1_sparse_page_indices = (
                low_ratio_buffers[2:4]
            )
            self.c2_sparse_topk_lengths, self.c2_sparse_page_indices = (
                low_ratio_buffers[6:8]
            )
            self.c1_flashmla_metadata = _create_flashmla_metadata()
            self.c2_flashmla_metadata = _create_flashmla_metadata()
            return
        if 1 in self.low_ratios:
            (
                self.c1_sparse_topk_lengths,
                self.c1_sparse_page_indices,
                self.c1_sparse_raw_indices,
            ) = _low_ratio_sparse_buffers(
                self.c1_topk_lengths_clamp1, self.index_topk, is_prefill
            )
            self.c1_flashmla_metadata = _create_flashmla_metadata()
        if 2 in self.low_ratios:
            (
                self.c2_sparse_topk_lengths,
                self.c2_sparse_page_indices,
                self.c2_sparse_raw_indices,
            ) = _low_ratio_sparse_buffers(
                self.c2_topk_lengths_clamp1, self.index_topk, is_prefill
            )
            self.c2_flashmla_metadata = _create_flashmla_metadata()


class LateLayerTail(msgspec.Struct, frozen=True):
    """Rows the layers from late_layer_start on run over under decoder SWA bounded
    replay: the last tail tokens of each request in the extend."""

    token_indices: torch.Tensor
    positions: torch.Tensor
    extend_seq_lens: torch.Tensor
    extend_seq_lens_cpu: List[int]
    swa_out_cache_loc: torch.Tensor
    # Set when the tail is the extend's last rows (one request): a view, not a gather.
    contiguous_start: Optional[int] = None
    # prefill CP: this rank's tail rows padded to the largest share; cp_metadata is that layout
    pad_rows: int = 0
    cp_metadata: Optional[InterleaveContextParallelMetadata] = None
    local_lens_cpu: Optional[List[int]] = None
    # Original extend rows in global request order; token_indices is rank-local under CP.
    global_token_indices: Optional[torch.Tensor] = None
    req_global: Optional[torch.Tensor] = None
    pos_global: Optional[torch.Tensor] = None
    # Prefill CUDA graph: token_indices/positions are persistent buffers of a fixed
    # capacity (real rows first, padding after); scatter_indices maps every row back
    # into the extend, padding rows to a dummy row past the end.
    scatter_indices: Optional[torch.Tensor] = None
    real_rows_count: Optional[int] = None
    # No request reads this forward's late layers, so they do not run; their
    # outputs keep this row layout (DeepseekV4AttnBackend._late_layer_tail_unread).
    skip_layers: bool = False

    def rows(self, t: torch.Tensor) -> torch.Tensor:
        rows = self.real_rows(t)
        if self.pad_rows:
            rows = torch.cat([rows, rows.new_zeros((self.pad_rows, *rows.shape[1:]))])
        return rows

    def real_rows(self, t: torch.Tensor) -> torch.Tensor:
        return _tail_rows(
            t, token_indices=self.token_indices, contiguous_start=self.contiguous_start
        )


class _LateLayerTailRows(msgspec.Struct, frozen=True):
    """Tail rows of a prefill extend (late_layer_tail_layout) on the batch's
    device, and the copies the CP rank layout is computed from."""

    token_indices: torch.Tensor
    tail_lens: torch.Tensor
    tail_lens_cpu: List[int]
    swa_replay_start: torch.Tensor
    # Host tensors under SGLANG_OPT_DSV41_TAIL_HOST_LAYOUT, else the device ones.
    cp_token_indices: torch.Tensor
    cp_tail_lens: torch.Tensor
    write_rows: Optional[torch.Tensor] = None


class SkippedLateLayerTail(msgspec.Struct, frozen=True):
    """tail_forward_metadata of a forward whose late layers do not run: the row
    layout their outputs keep, without attention metadata."""

    late_layer_tail: LateLayerTail


def _tail_rows(
    t: torch.Tensor, *, token_indices: torch.Tensor, contiguous_start: Optional[int]
) -> torch.Tensor:
    if contiguous_start is not None:
        # Same rows as t[token_indices]; t may carry MLP-sync padding past the extend.
        return t[contiguous_start : contiguous_start + token_indices.shape[0]]
    return t[token_indices]


class _TailCpRows(msgspec.Struct, frozen=True):
    """Rank assignment of the bounded-replay tail rows under interleave CP."""

    counts: List[int]
    max_local: int
    gather_index: torch.Tensor
    local_metadata_rows: torch.Tensor
    # This rank's tail rows as indices into the full extend.
    local_extend_rows: torch.Tensor
    local_lens_cpu: List[int]
    pad_rows: int


def _physical_tail_width(max_local: int, extend_rows: int, cp_size: int) -> int:
    bucket = bucket_tail_cp_rows(max_local)
    if bucket == max_local or bucket * cp_size > ceil_align(extend_rows, cp_size):
        return max_local
    from sglang.srt.models.deepseek_v4_cp_prefill import same_cp_tail_moe_path

    return bucket if same_cp_tail_moe_path(max_local, bucket, cp_size) else max_local


def _max_tail_shard(extend_lens, tail_lens, cp_size: int) -> int:
    # Ownership is in the original extend's interleave coordinates, even after
    # requests disappear from the compact tail.
    counts = [0] * cp_size
    end = 0
    for extend, tail in zip(extend_lens, tail_lens, strict=True):
        end += extend
        whole, extra = divmod(tail, cp_size)
        for rank in range(cp_size):
            counts[rank] += whole + ((rank - (end - tail)) % cp_size < extra)
    return max(counts)


def _tail_cp_rows(
    *,
    token_indices: torch.Tensor,
    tail_lens: torch.Tensor,
    batch_size: int,
    cp_rank: int,
    cp_size: int,
    extend_rows: int,
    bucket_rows: bool,
) -> _TailCpRows:
    """Computed on token_indices' device; host inputs keep it free of device syncs."""
    device = token_indices.device
    total = token_indices.shape[0]
    owner_rank = token_indices % cp_size
    counts = torch.bincount(owner_rank, minlength=cp_size).tolist()
    max_local = max(counts)
    if bucket_rows:
        max_local = _physical_tail_width(max_local, extend_rows, cp_size)
    order = torch.argsort(owner_rank, stable=True)
    rank_starts = torch.tensor(
        [sum(counts[:r]) for r in range(cp_size)],
        dtype=torch.int64,
        device=device,
    )
    slot = torch.empty_like(owner_rank)
    slot[order] = torch.arange(total, device=device) - rank_starts[owner_rank[order]]
    gather_index = owner_rank * max_local + slot

    local_tail_rows = (owner_rank == cp_rank).nonzero().squeeze(1)
    pad_rows = max_local - counts[cp_rank]
    # Give each rank distinct padding rows in the compact tail metadata.
    pad_start = total + sum(max_local - c for c in counts[:cp_rank])
    local_metadata_rows = torch.cat(
        [
            local_tail_rows,
            torch.arange(pad_start, pad_start + pad_rows, device=device),
        ]
    )
    tail_request_ids = torch.repeat_interleave(
        torch.arange(batch_size, device=device),
        tail_lens.to(torch.int64),
        output_size=total,
    )
    return _TailCpRows(
        counts=counts,
        max_local=max_local,
        gather_index=gather_index,
        local_metadata_rows=local_metadata_rows,
        local_extend_rows=token_indices[local_tail_rows],
        local_lens_cpu=torch.bincount(
            tail_request_ids[local_tail_rows], minlength=batch_size
        ).tolist(),
        pad_rows=pad_rows,
    )


def _host_tail_token_indices(
    extend_lens_cpu: List[int], tail_lens_cpu: List[int]
) -> torch.Tensor:
    """late_layer_tail_layout's token indices, built on the host: each request's
    tail is the last tail_len rows of its extend."""
    ends = list(itertools.accumulate(extend_lens_cpu))
    return torch.cat(
        [torch.arange(end - t, end) for end, t in zip(ends, tail_lens_cpu, strict=True)]
    )


def _skipped_requests_tail_rows(
    plan: TailSkipPlan, *, device: torch.device
) -> _LateLayerTailRows:
    """_LateLayerTailRows of a per-request tail skip. Each request's rows are the
    last of its extend, as _host_tail_token_indices rebuilds them for CP."""
    host_indices = torch.tensor(plan.token_indices, dtype=torch.int64, device="cpu")
    host_lens = torch.tensor(plan.tail_lens, dtype=torch.int32, device="cpu")
    return _LateLayerTailRows(
        token_indices=_async_h2d_tensor(host_indices, device),
        tail_lens=_async_h2d_tensor(host_lens, device),
        tail_lens_cpu=list(plan.tail_lens),
        swa_replay_start=async_h2d(
            plan.window_floors, dtype=torch.int32, device=device
        ),
        cp_token_indices=host_indices,
        cp_tail_lens=host_lens,
    )


def _async_h2d_tensor(t: torch.Tensor, device: torch.device) -> torch.Tensor:
    pin = is_pin_memory_available(device)
    return (t.pin_memory() if pin else t).to(device, non_blocking=pin)


def _late_layer_whole_extend(
    *,
    extend_lens: List[int],
    logprob_start_lens: Optional[List[int]],
    full_hidden_states: bool,
) -> Optional[List[bool]]:
    """Requests that run their whole extend with plain windows under decoder SWA
    bounded replay: those that read prompt rows (prompt logprobs, or every hidden
    state outside DSpark, whose draft reads tail rows only). None when no request
    in the batch does."""
    if full_hidden_states:
        return [True] * len(extend_lens)
    if logprob_start_lens is None:
        return None
    whole = [start < n for start, n in zip(logprob_start_lens, extend_lens)]
    return whole if any(whole) else None


def late_layer_whole_extend(
    forward_batch: ForwardBatch, *, dspark: bool
) -> Optional[List[bool]]:
    """`_late_layer_whole_extend` of a forward batch. dspark comes from the server:
    a capture batch carries DSpark's FULL capture mode without its spec_algorithm."""
    return _late_layer_whole_extend(
        extend_lens=forward_batch.extend_seq_lens_cpu,
        logprob_start_lens=(
            forward_batch.extend_logprob_start_lens_cpu
            if forward_batch.return_logprob
            else None
        ),
        full_hidden_states=forward_batch.capture_hidden_mode == CaptureHiddenMode.FULL
        and not dspark,
    )


def late_layer_num_tokens(forward_batch: ForwardBatch, *, dspark: bool) -> int:
    """Rows a rank runs from late_layer_start on: an extend's tail rows, as
    late_layer_tail_layout picks them, and every row otherwise."""
    if not forward_batch.forward_mode.is_extend_without_speculative():
        return forward_batch.input_ids.shape[0]
    whole_extend = late_layer_whole_extend(forward_batch, dspark=dspark)
    return sum(
        late_layer_tail_lens(
            forward_batch.extend_seq_lens_cpu, SWA_WINDOW, whole_extend
        )
    )


def _pad_rows(t: torch.Tensor, *, num_rows: int) -> torch.Tensor:
    assert t.shape[0] <= num_rows, (t.shape[0], num_rows)
    if t.shape[0] == num_rows:
        return t
    return torch.nn.functional.pad(t, (0, num_rows - t.shape[0]))


# Arbitrary floor: below it the dense scores are short enough that the
# all-gather's fixed latency eats most of what sharding saves.
_INDEXER_TP_SHARD_MIN_ROWS = 512


def _prefill_graph_max_seq_len() -> Optional[int]:
    from sglang.srt.runtime_context import get_exec

    return get_exec().graph.cuda_graph_config.prefill.max_seq_len


def _copy_tensor_allowing_storage_alias(
    dst: torch.Tensor, src: torch.Tensor, *, pad_value: Optional[int] = None
) -> None:
    """Copy replay metadata while preserving capture-stable destination addresses."""
    if dst is src:
        return
    if dst.untyped_storage().data_ptr() == src.untyped_storage().data_ptr():
        src = src.clone()
    if dst.shape == src.shape:
        dst.copy_(src)
        return
    assert (
        pad_value is not None
        and dst.ndim == src.ndim
        and dst.shape[0] >= src.shape[0]
        and dst.shape[1:] == src.shape[1:]
    ), f"Cannot copy replay metadata from {src.shape=} to {dst.shape=}"
    dst.fill_(pad_value)
    dst[: src.shape[0]].copy_(src)


@dataclass
class DSV4Metadata:
    core_attn_metadata: DSV4AttnMetadata
    indexer_metadata: Optional[PagedIndexerMetadata]

    # Low-ratio paged indexer metadata; ratio 4 uses indexer_metadata above.
    c1_indexer_metadata: Optional[PagedIndexerMetadata] = None
    c2_indexer_metadata: Optional[PagedIndexerMetadata] = None

    c4_compress_metadata: Optional[FusedCompressMetadata] = None
    c128_compress_metadata: Optional[FusedCompressMetadata] = None

    # Shared by all low-ratio source layers; graph replay refreshes them live.
    low_ratio_req_indices: Optional[torch.Tensor] = None
    low_ratio_pos_i64: Optional[torch.Tensor] = None
    # The prefill graph's int32 [2, request slots]: each request's first row and row
    # count, for the captured ratio-2 compressor. Slots past the batch hold no rows.
    low_ratio_extend_offsets: Optional[torch.Tensor] = None
    # Each low ratio's index-K slots (scoring.prefill_k_slots), gathered once by the
    # extend's metadata builder; the late-layer tail's metadata reads the same dict.
    low_ratio_k_slots: Optional[Dict[int, torch.Tensor]] = None
    # The indexer's batch-only plan per low ratio, filled by its first layer
    # (scoring.prefill_index_plan); one per metadata, as the rows differ. The
    # SM90 indexer adds its own entries (PrefillInputs.index_plans).
    low_ratio_index_plans: Optional[Dict[object, object]] = None
    # Normal rows only for a merged recovery/extend, in this core's coordinates.
    low_ratio_write_rows: Optional[torch.Tensor] = None

    # Per-step scratch for TP-padded query heads, zeroed by the first user.
    # Later layers overwrite real heads and preserve the zero padding.
    q_pad_buffer: Optional[torch.Tensor] = None
    # Set once a CUDA graph captures q_pad_buffer; it may not grow after that.
    q_pad_captured: bool = False

    # What the candidate-source layer published for the index-source layers after
    # it, in the implementation's own type; never copied from the host.
    candidate_metadata: Optional[CandidateMetadata] = None

    # Built at the runner's prefill WAR boundary when the fast path is on,
    # otherwise lazily by ``_forward_prefill_sparse``.
    sparse_prefill_cache: Optional[SparsePrefillChunkCache] = None
    # Step-scoped cache of gathered freqs_cis[positions] for decode indexers
    # under SGLANG_OPT_DSV41_INDEXER_PRESCORE_HOIST; cleared on replay/warmup reset.
    decode_gathered_freqs_cache: Optional[dict[tuple[int, int, int], torch.Tensor]] = (
        None
    )

    # Set only on the metadata built for the late layers under bounded SWA replay.
    late_layer_tail: Optional[LateLayerTail] = None
    # Captured with the late layers on a tail block (decoder SWA bounded replay
    # inside the prefill CUDA graph); replay rebuilds the tail metadata iff set.
    prefill_graph_tail: bool = False
    # Set when MLP sync padded this eager extend to a multiple of attention TP;
    # the metadata then covers only the leading real rows.
    real_num_tokens: Optional[int] = None

    @property
    def core_metadata(self) -> DSV4AttnMetadata:
        return self.core_attn_metadata

    def copy_(self, other: DSV4Metadata):
        self.core_attn_metadata.copy_(other.core_attn_metadata)
        maybe_copy_inplace(self.indexer_metadata, src=other.indexer_metadata)
        maybe_copy_inplace(self.c1_indexer_metadata, src=other.c1_indexer_metadata)
        maybe_copy_inplace(self.c2_indexer_metadata, src=other.c2_indexer_metadata)
        maybe_copy_inplace(self.c4_compress_metadata, src=other.c4_compress_metadata)
        maybe_copy_inplace(
            self.c128_compress_metadata, src=other.c128_compress_metadata
        )
        self.sparse_prefill_cache = None
        self.decode_gathered_freqs_cache = None
        self.prefill_shared_reads_snapshotted = False
        self.low_ratio_write_rows = other.low_ratio_write_rows

    def refresh_for_breakable_cuda_graph_replay_(self, static_metadata: DSV4Metadata):
        self.core_attn_metadata.refresh_for_breakable_cuda_graph_replay_(
            static_metadata.core_attn_metadata
        )
        maybe_copy_inplace(self.indexer_metadata, src=static_metadata.indexer_metadata)
        maybe_copy_inplace(
            self.low_ratio_req_indices, src=static_metadata.low_ratio_req_indices
        )
        maybe_copy_inplace(
            self.low_ratio_pos_i64, src=static_metadata.low_ratio_pos_i64
        )
        maybe_copy_inplace(
            self.low_ratio_extend_offsets,
            src=static_metadata.low_ratio_extend_offsets,
        )
        self.low_ratio_k_slots = static_metadata.low_ratio_k_slots
        self.low_ratio_index_plans = static_metadata.low_ratio_index_plans
        maybe_copy_inplace(
            self.c4_compress_metadata, src=static_metadata.c4_compress_metadata
        )
        if envs.SGLANG_OPT_USE_ONLINE_COMPRESS.get():
            # Online c128 prefill metadata may carry Python-side planner state,
            # so assign the freshly built per-replay object.
            self.c128_compress_metadata = static_metadata.c128_compress_metadata
        else:
            maybe_copy_inplace(
                self.c128_compress_metadata,
                src=static_metadata.c128_compress_metadata,
            )
        self.sparse_prefill_cache = None
        self.decode_gathered_freqs_cache = None
        self.prefill_shared_reads_snapshotted = False
        self.low_ratio_write_rows = static_metadata.low_ratio_write_rows


@dataclass
class DSV4RawVerifyMetadata:
    req_pool_indices: torch.Tensor
    seq_lens: torch.Tensor
    out_cache_loc: torch.Tensor

    extend_seq_lens: Optional[torch.Tensor] = None
    seq_lens_cpu: Optional[List[int]] = None
    c128_compress_metadata: Optional[FusedCompressMetadata] = None

    extend_start_loc: Optional[torch.Tensor] = None
    verify_lens: Optional[torch.Tensor] = None
    total_verify_tokens: int = 0
    live_num_tokens: Optional[torch.Tensor] = None

    def copy_(self, other: DSV4RawVerifyMetadata):
        self.req_pool_indices.copy_(other.req_pool_indices)
        self.seq_lens.copy_(other.seq_lens)
        self.out_cache_loc.copy_(other.out_cache_loc)

        self.extend_seq_lens = other.extend_seq_lens
        self.seq_lens_cpu = other.seq_lens_cpu
        self.c128_compress_metadata = _copy_or_replace(
            self.c128_compress_metadata, other.c128_compress_metadata
        )

        self.extend_start_loc = other.extend_start_loc
        self.verify_lens = other.verify_lens
        self.total_verify_tokens = other.total_verify_tokens
        self.live_num_tokens = _copy_or_replace(
            self.live_num_tokens, other.live_num_tokens
        )


@dataclass
class DSV4RawDecodeMetadata:
    req_pool_indices: torch.Tensor
    seq_lens: torch.Tensor
    out_cache_loc: torch.Tensor
    live_num_tokens: Optional[torch.Tensor] = None

    def copy_(self, other: DSV4RawDecodeMetadata):
        self.req_pool_indices.copy_(other.req_pool_indices)
        self.seq_lens.copy_(other.seq_lens)
        self.out_cache_loc.copy_(other.out_cache_loc)
        self.live_num_tokens = _copy_or_replace(
            self.live_num_tokens, other.live_num_tokens
        )


def _replan_topk_in_graph(metadata) -> None:
    from sglang.kernels.ops.attention.dsv4 import plan_topk_v2

    for indexer in (
        metadata.indexer_metadata,
        metadata.c1_indexer_metadata,
        metadata.c2_indexer_metadata,
    ):
        if indexer is not None and indexer.use_topk_v2:
            plan_topk_v2(indexer.compressed_seq_lens, out=indexer.topk_metadata)


class _GraphBucket(enum.Enum):
    DECODE_OR_IDLE = "decode_or_idle"
    TARGET_VERIFY = "target_verify"
    DRAFT_EXTEND = "draft_extend"

    @classmethod
    def of(cls, forward_mode: ForwardMode) -> _GraphBucket:
        if forward_mode.is_decode_or_idle():
            return cls.DECODE_OR_IDLE
        if forward_mode.is_target_verify():
            return cls.TARGET_VERIFY
        if forward_mode.is_draft_extend_v2():
            return cls.DRAFT_EXTEND
        raise NotImplementedError(f"unsupported {forward_mode=}")


class DeepseekV4AttnBackend(
    AttentionBackend, C4IndexerBackendMixin, CompressorBackendMixin
):
    pre_kv_store_hook = None
    builds_verify_metadata_early = False
    cp_tail_pull_max_bytes = 0
    tail_graph_hygiene = False
    per_req_tail_skip = False
    draft_metadata_glued = False
    use_captured_forward_metadata_for_breakable_cuda_graph: bool = True
    supports_prefill_cuda_graph_max_context_size: bool = True
    supports_ragged_verify_graph: bool = True
    folds_encoder_swa_replay: bool = True
    needs_cpu_seq_lens: bool = False
    trtllm_attn: bool = False
    mega_attn: bool = False
    sm90_prefill_tile: bool = False

    def shared_read_ends(self, fm: ForwardMode) -> SharedReadEnds:
        # Breakable-graph verify rereads shared state across segments.
        # DSPARK verify replays one full (non-breakable) graph that honors the
        # out-graph/in-graph init contract, so the base IN_REPLAY bound holds.
        if fm.is_target_verify():
            if self.model_runner.spec_algorithm.is_dspark():
                return SharedReadEnds.IN_REPLAY
            return SharedReadEnds.POST_REPLAY
        return super().shared_read_ends(fm)

    def __init__(
        self,
        model_runner: ModelRunner,
        skip_prefill: bool = False,
        speculative_step_id=0,
        topk=0,
        speculative_num_steps=0,
    ):
        super().__init__()
        self.model_runner = model_runner
        # Run at every KV store-location read; the DSpark deferred draft KV store
        # joins its forked write there (SGLANG_DSPARK_DEFER_CONTEXT_KV).
        self.pre_kv_store_hook: Optional[Callable[[], None]] = None
        self.encoder_replay = False
        self.encoder_row_floor = None
        self.device = torch.device(model_runner.device)
        self.max_context_len = model_runner.model_config.context_len
        if self.max_context_len > TOPK_V2_DETERMINISTIC_MAX_ROW:
            # sm90_decode_lmax clamps the decode top-k's replay bound to this
            # limit, which is lossless only while a ratio-1 row cannot be longer.
            # Past it the decode indexer would score a truncated context.
            logger.warning(
                "context_len %d exceeds the deterministic top-k's %d-score row "
                "limit; the SM90 decode indexer will bound rows at the limit",
                self.max_context_len,
                TOPK_V2_DETERMINISTIC_MAX_ROW,
            )
        head_dim = model_runner.model_config.head_dim
        assert (
            head_dim == 512
        ), "DSV4 MQA head_dim = qk_nope_head_dim(448) + qk_rope_head_dim(64) = 512"
        self.softmax_scale: float = head_dim**-0.5
        self.head_dim_v: int = model_runner.model_config.v_head_dim
        self.cuda_int32_kwargs = {"device": self.device, "dtype": torch.int32}
        assert model_runner.page_size is not None
        assert model_runner.req_to_token_pool is not None
        self.page_size = model_runner.page_size
        assert self.page_size == 256, "the system hardcodes page_size=256"

        self.req_to_token_pool = model_runner.req_to_token_pool
        self.token_to_kv_pool: DeepSeekV4TokenToKVPool = model_runner.token_to_kv_pool
        if is_cuda():
            from sglang.kernels.ops.attention import flash_mla_interface

            self._swa_interleaved = (
                self.token_to_kv_pool.get_swa_key_layout().is_interleaved
            )
            self._flash_mla_with_kvcache = functools.partial(
                flash_mla_interface.flash_mla_with_kvcache,
                use_legacy=not self._swa_interleaved,
            )
            self._flashmla_split_kv_min_topk = flash_mla_interface.SPLIT_KV_MIN_TOPK
        # The C4 state ring is addressed per SWA page, so a page holds whole windows.
        assert self.token_to_kv_pool.swa_page_size % SWA_WINDOW == 0
        self.hisparse_coordinator = model_runner.hisparse_coordinator
        self.req_to_token = model_runner.req_to_token_pool.req_to_token
        # Nothing is built for a compress ratio outside the pool's set.
        self.present_ratios: Tuple[int, ...] = self.token_to_kv_pool.present_ratios
        self.low_ratios: Tuple[int, ...] = tuple(
            ratio for ratio in (1, 2) if ratio in self.present_ratios
        )
        self.has_c4: bool = 4 in self.present_ratios
        self.has_c128: bool = 128 in self.present_ratios
        cfg = model_runner.model_config.hf_text_config
        self.is_dsv41: bool = getattr(cfg, "model_type", None) == "deepseek_v41"
        self.dsa_topk_backend: DSATopKBackend = DSATopKBackend.resolve(model_runner)
        low_ratio_topk_selector = TopKSelector(
            self.dsa_topk_backend, device=self.device
        )
        self.prefill_candidates, self.decode_candidates = make_candidate_indexer(
            token_to_kv_pool=self.token_to_kv_pool,
            req_to_token=self.req_to_token,
            page_size=self.page_size,
            candidate_topk_blocks=getattr(cfg, "candidate_topk_blocks", 0),
            candidate_block_size=getattr(cfg, "candidate_block_size", 0),
            selector=low_ratio_topk_selector,
        )
        self.index_topk = getattr(cfg, "index_topk", DEFAULT_INDEX_TOPK)
        self.full_topk_indexer = make_full_topk_indexer(
            token_to_kv_pool=self.token_to_kv_pool,
            req_to_token=self.req_to_token,
            index_heads=int(cfg.index_n_heads),
            index_topk=self.index_topk,
            selector=low_ratio_topk_selector,
        )
        self.max_kv_len = self.req_to_token_pool.row_width

        assert isinstance(self.token_to_kv_pool, DeepSeekV4TokenToKVPool)

        kernel = get_exec().kernel
        self.enable_deepseek_v4_fp4_indexer = kernel.enable_deepseek_v4_fp4_indexer
        self.enable_decoder_swa_bounded_replay: bool = (
            get_exec().features.enable_decoder_swa_bounded_replay
        )
        # The model switches onto this metadata in enter_late_layer_tail.
        self.tail_forward_metadata: Optional[
            Union[DSV4Metadata, SkippedLateLayerTail]
        ] = None
        self.tail_host_layout = self.token_to_kv_pool.request_window is not None
        self.prefill_async_h2d = self.token_to_kv_pool.request_window is not None
        # Set by write_tail_source_kv until exit_late_layer_tail: that layer's
        # compressor already ran over every row.
        self.tail_source_kv_layer_id: Optional[int] = None
        # CP prefill metadata copied from host lists without a host sync.
        self.cp_prefill_async_h2d = dsv41_sm90_on("cp")
        # CP-local query rows take sparse prefill over gathered SWA and compressed KV;
        # flash_mla_sparse_fwd replaces the paged decode kernel. One cold 128K request
        # on 8x H20 (TP8 + prefill CP8): 198.9 vs 216.1 + 6.7 ms of attention per rank.
        self.cp_sparse_prefill = dsv41_sm90_on("cp")
        # The sparse prefill glue on its H20 kernel grids; same bits, less time.
        self.sm90_prefill_tile = dsv41_sm90_on("cp")
        # The replicated low-ratio compressor projects this rank's rows and gathers
        # the projections, instead of gathering the hidden rows and projecting all
        # of them on every rank.
        self.cp_compressor_projects_local_rows = dsv41_sm90_on("cp")
        # CP prefill chunks no request reads past the switch skip the late layers
        # (_late_layer_tail_unread). Every DP rank must take the same branch, and
        # the routed-expert / indexer captures record every layer. PrefillAdder's
        # chunk guard (late_tail_safe_chunk_len) works in the model's window.
        features = get_exec().features
        self.skip_unread_late_layer_tail = (
            dsv41_sm90_on("cp")
            and self.enable_decoder_swa_bounded_replay
            and not model_runner.is_draft_worker
            and model_runner.sliding_window_size == SWA_WINDOW
            and get_parallel().attn_dp_size == 1
            and not features.enable_return_routed_experts
            and not features.enable_return_indexer_topk
        )
        parallel = get_parallel()
        if (
            self.is_dsv41
            and self.device.type == "cuda"
            and not skip_prefill
            and not model_runner.is_draft_worker
            and parallel.attn_cp_size > 1
        ):
            # Every worker participates, including workers with the knobs off.
            # A mismatch must fail at initialization, before shapes or graph
            # actions change the sequence of collectives in a forward.
            from sglang.srt.models.deepseek_v4_cp_prefill import _moe_symm_min_rows

            group = parallel.attn_cp_group
            self.tail_graph_hygiene = (
                self.cp_prefill_async_h2d
                and envs.SGLANG_OPT_DSV41_TAIL_GRAPH_HYGIENE.get()
            )
            self.per_req_tail_skip = (
                self.skip_unread_late_layer_tail
                and envs.SGLANG_OPT_DSV41_PER_REQ_TAIL_SKIP.get()
            )
            supports_pull = (
                self.cp_prefill_async_h2d and self.enable_decoder_swa_bounded_replay
            )
            options = (
                self.tail_graph_hygiene,
                self.per_req_tail_skip,
                supports_pull,
                _moe_symm_min_rows(parallel.attn_cp_size),
                envs.SGLANG_OPT_DSV41_BATCHED_TAIL_INDEXER.get(),
                envs.SGLANG_OPT_DSV41_SM90_INDEX_PLAN_REUSE.get(),
            )
            votes = [None] * group.world_size
            torch.distributed.all_gather_object(votes, options, group=group.cpu_group)
            if any(vote != options for vote in votes):
                raise ValueError(
                    f"DSV4.1 CP prefill options differ across ranks: {votes}"
                )
            if supports_pull:
                self.cp_tail_pull_max_bytes = resolve_cp_tail_pull_max_bytes(group)
        # The live batch of the prefill-graph replay; a tail break needs its exact rows.
        self.prefill_graph_replay_batch: Optional[ForwardBatch] = None
        # Prefill CUDA graph tail block (bounded replay inside the graph): row
        # capacity, persistent index/location buffers, held metadata per block size.
        self._bcg_tail_capacity: Optional[int] = None
        self._bcg_tail_buffers: Optional[tuple] = None
        self._bcg_tail_metadata: Dict[int, DSV4Metadata] = {}
        self._bcg_tail_num_token_non_padded: Optional[torch.Tensor] = None
        # Prefill CUDA graph source projection buffers per ratio, newest first.
        self._source_proj_bufs: Dict[int, list] = {}
        self.dsv4_prefill_backend = getattr(kernel, "dsv4_prefill_backend", "auto")
        self._cutedsl_h16_c128_combined_topk: Optional[int] = None
        if self.dsv4_prefill_backend == DSV4_CUTEDSL_H16_PREFILL_BACKEND:
            self._cutedsl_h16_c128_combined_topk = (
                _validate_dsv4_cutedsl_h16_combined_topk(
                    model_runner.model_config.context_len,
                    self.index_topk,
                )
            )
            local_heads = model_runner.model_config.get_num_attention_heads(
                get_parallel().attn_tp_size
            )
            if (
                self.is_dsv41
                or kernel.dsv4_attn_backend not in ("auto", "flashmla")
                or not get_platform().is_sm90
                or model_runner.dtype != torch.bfloat16
                or local_heads != 16
                or self.head_dim_v != 512
            ):
                raise ValueError(
                    "cutedsl_h16 requires DeepSeek-V4 (not V4.1), SM90, BF16, "
                    "FlashMLA, and 16 TP-local query heads with width 512."
                )
        if use_dsv4_q8kv8_sparse_prefill(self.dsv4_prefill_backend):
            if not get_platform().is_sm90:
                raise ValueError(
                    "DeepSeek-V4 flashmla_sparse_q8 prefill requires SM90 CUDA GPUs."
                )
            if self.head_dim_v != 512:
                raise ValueError(
                    "DeepSeek-V4 flashmla_sparse_q8 prefill requires d_v=512, "
                    f"got {self.head_dim_v}."
                )
        self._q8kv8_qpad_buf = None
        self._q8kv8_attn_sink_pad = None
        self._q8kv8_identity_scale = None
        self.topk = get_spec().speculative_eagle_topk or 0
        assert self.topk in [0, 1], "MTP Topk > 1 not supported for DeepSeek V4"
        self.mtp_enabled = self.topk > 0
        self.speculative_num_steps = speculative_num_steps
        self.speculative_num_draft_tokens: int = get_spec().speculative_num_draft_tokens
        if self.speculative_num_draft_tokens is not None:
            # Allocated eagerly: a lazy buffer first created inside inference_mode
            # would forbid the in-place updates graph capture performs outside it.
            num_reqs = self.req_to_token.shape[0]
            self.extend_seq_lens_buffer = torch.full(
                (num_reqs,),
                self.speculative_num_draft_tokens,
                **self.cuda_int32_kwargs,
            )
            self.extend_start_loc_buffer = torch.zeros(
                num_reqs, **self.cuda_int32_kwargs
            )
        self.speculative_step_id = speculative_step_id
        self.forward_metadata: Union[
            DSV4Metadata,
            DSV4RawVerifyMetadata,
            DSV4RawDecodeMetadata,
        ] = None
        self.online_c128_mtp = OnlineC128MTPController(self)
        self.sparse_prefill_kv_buffer = SparsePrefillKVBuffer(self.device)
        # Keep CP low-ratio prefixes intact across interleaved ratio/SWA layers.
        self.shared_compressed_prefill_workspaces = {
            ratio: SparsePrefillKVBuffer(self.device) for ratio in (1, 2)
        }
        spec_alg = model_runner.spec_algorithm
        self.needs_cpu_seq_lens = not spec_alg.is_dspark() and (
            not _is_cuda or self.online_c128_mtp.enabled()
        )

        self.is_dspark_draft = model_runner.is_draft_worker and spec_alg.is_dspark()
        self.is_draft_runner = model_runner.is_draft_worker
        # The legacy (block-split) FlashMLA kernels: the only SM90 ones.
        self.sm90_decode = (
            dsv41_sm90_on("decode")
            and _is_cuda
            and get_platform().is_sm90
            and not self._swa_interleaved
        )
        self._tuned_flashmla_sched = self.sm90_decode and flashmla_sched_tuned(
            self.device
        )
        self._use_q8kv8_decode = (
            envs.SGLANG_OPT_DSV41_DECODE_SPARSE_MLA_Q8KV8.get()
            and _is_cuda
            and get_platform().is_sm90
            and not self._swa_interleaved
            and not self.is_draft_runner
        )
        if self._use_q8kv8_decode:
            from sglang.kernels.ops.attention.sparse_mla_q8kv8_decode_sm90 import (
                preload_sparse_mla_q8kv8_decode,
            )

            preload_sparse_mla_q8kv8_decode(self.device)
        self._verify_mask = None
        self.cuda_graph_swa_out_cache_loc: Optional[torch.Tensor] = None
        # Once a draft runner glues this prep (glue_draft_metadata): the draft
        # block's extend lengths come from device constants, one per batch size.
        self.draft_metadata_glued = False
        self._draft_extend_lens: Dict[Tuple[int, ...], torch.Tensor] = {}
        # Set by the target verify runner that stages this metadata early: the replay
        # prep then builds the full metadata and the verify graph records none.
        self.builds_verify_metadata_early = False
        # Ids of the captured verify metadata built that way; the bucket keeps them alive.
        self._early_verify_metadata_ids: set = set()

    def _move_to_device(self, x: List[int]) -> torch.Tensor:
        pin_tensor = torch.tensor(x, dtype=torch.int32, pin_memory=True)
        return pin_tensor.to(self.device, non_blocking=True)

    def glue_target_verify_metadata(self) -> str:
        # The static target verify prep reads the runner's slots and own buffers only;
        # host lengths, online c128 MTP, trtllm, a request window and CP are unaudited.
        for bad, why in (
            (self.is_draft_runner, "a draft runner"),
            (self.needs_cpu_seq_lens, "host sequence lengths"),
            (self.trtllm_attn, "trtllm-gen attention"),
            (self.online_c128_mtp.enabled(), "online c128 MTP"),
            (read_ragged_verify_mode() is not RaggedVerifyMode.STATIC, "ragged verify"),
            (self.token_to_kv_pool.request_window is not None, "a request window"),
            (get_parallel().attn_cp_size != 1, "context parallelism"),
        ):
            if bad:
                return why
        return ""

    def glue_draft_metadata(self) -> str:
        # The draft block prep is host-free (host inputs follow from bs, CPU lengths
        # feed only asserts) except in these cases.
        for bad, why in (
            (not self.is_dspark_draft, "not the DSpark draft runner"),
            (self.needs_cpu_seq_lens, "host sequence lengths"),
            (self.trtllm_attn, "trtllm-gen attention"),
            (self.online_c128_mtp.enabled(), "online c128 MTP"),
            (self.token_to_kv_pool.request_window is not None, "a request window"),
            (get_parallel().attn_cp_size != 1, "context parallelism"),
        ):
            if bad:
                return why
        self.draft_metadata_glued = True
        return ""

    def _draft_block_extend_lens(self, lens: List[int]) -> torch.Tensor:
        """The draft block's extend lengths on the device; glued, a cached constant
        (a captured host copy would replay from a freed pinned buffer)."""
        if not self.draft_metadata_glued:
            return self._move_to_device(lens)
        key = tuple(lens)
        cached = self._draft_extend_lens.get(key)
        if cached is None:
            if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    f"draft block extend lengths {key} first seen inside the metadata "
                    "glue capture"
                )
            cached = self._draft_extend_lens[key] = self._move_to_device(lens)
        return cached

    def _resolve_verify_layout(
        self,
        forward_batch: ForwardBatch,
        bs: int,
    ) -> Optional[RaggedVerifyLayout]:
        layout = forward_batch.ragged_verify_layout
        if layout is None:
            return None
        if read_ragged_verify_mode() is not RaggedVerifyMode.COMPACT:
            return None
        if get_parallel().attn_cp_size > 1:
            raise NotImplementedError(
                "DSV4 ragged verify does not support context parallel (CP); "
                "set SGLANG_RAGGED_VERIFY_MODE off for CP runs."
            )
        if self.online_c128_mtp.enabled():
            raise NotImplementedError(
                "DSV4 ragged verify does not support online c128 MTP; "
                "set SGLANG_RAGGED_VERIFY_MODE off or disable online compress."
            )
        # Invariants are checked in RaggedVerifyLayout.__post_init__; a device-side
        # check here would D2H-sync the host-free verify prep path.
        layout = layout.padded_to_bucket(padded_bs=bs)
        return layout

    def _target_verify_graph_key(
        self,
        bs: int,
        ragged_layout: Optional[RaggedVerifyLayout],
    ) -> Tuple[int, int]:
        return compute_target_verify_graph_key(
            bs=bs,
            num_draft_tokens=self.speculative_num_draft_tokens,
            ragged_layout=ragged_layout,
        )

    def _make_target_verify_c128_metadata(
        self,
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        seq_lens_cpu: Optional[List[int]],
        extend_seq_lens: torch.Tensor,
        use_prefill_cuda_graph: bool,
        online_c128_state_slot_offset: int,
    ) -> Optional[FusedCompressMetadata]:
        if not self.has_c128 or not self.online_c128_mtp.enabled():
            return None

        assert seq_lens_cpu is not None
        num_draft_tokens = self.speculative_num_draft_tokens
        seq_lens_cpu = [int(x) + num_draft_tokens for x in seq_lens_cpu]
        extend_lens_cpu = [num_draft_tokens] * len(seq_lens_cpu)
        return create_paged_compressor_data(
            compress_ratio=128,
            is_prefill=True,
            token_to_kv_pool=self.token_to_kv_pool,
            req_to_token=self.req_to_token,
            req_pool_indices=req_pool_indices,
            seq_lens=seq_lens + self.speculative_num_draft_tokens,
            seq_lens_cpu=seq_lens_cpu,
            extend_lens=extend_seq_lens,
            extend_lens_cpu=extend_lens_cpu,
            use_prefill_cuda_graph=use_prefill_cuda_graph,
            online_state_slot_offset=online_c128_state_slot_offset,
        )

    def init_forward_metadata_indexer(
        self,
        core_attn_metadata: DSV4AttnMetadata,
        *,
        compress_ratio: int = 4,
        use_prefill_cuda_graph: bool = False,
        rows_per_request: int = 1,
    ):
        page_table = core_attn_metadata.page_table
        index_page_size = 0
        if compress_ratio == 4:
            c_seq_lens = core_attn_metadata.c4_topk_lengths_raw
        elif compress_ratio in (1, 2):
            c_seq_lens = (
                core_attn_metadata.c1_topk_lengths_clamp1
                if compress_ratio == 1
                else core_attn_metadata.c2_topk_lengths_clamp1
            )
            # The low-ratio indexer-K pool pages at 64 slots, not page_size //
            # ratio, so the kernel needs a block table at that granularity.
            index_page_size = self.token_to_kv_pool.get_index_k_page_size(
                compress_ratio
            )
            page_table = expand_index_page_table(
                page_table,
                full_page_size=self.page_size,
                compress_ratio=compress_ratio,
                index_page_size=index_page_size,
                one_launch=self.sm90_decode,
            )
        else:
            raise ValueError(f"Unsupported indexer {compress_ratio = }")
        return PagedIndexerMetadata(
            page_size=self.page_size,
            compressed_page_size=index_page_size or self.page_size // compress_ratio,
            page_table=page_table,
            compressed_seq_lens=c_seq_lens,
            use_topk_v2=self.dsa_topk_backend.should_use_topk_v2() and not _is_xpu,
            # The SM120 FP4 kernel schedules split_kv=128, while the generic
            # JIT metadata planner encodes split_kv=256.
            force_deep_gemm_metadata=(
                # The c1/c2 full top-k always calls this kernel;
                # SGLANG_FP8_PAGED_MQA_LOGITS_TORCH (on for SM120) drops its schedule.
                (self.enable_deepseek_v4_fp4_indexer or compress_ratio in (1, 2))
                and get_platform().is_sm120
            ),
            use_prefill_cuda_graph=use_prefill_cuda_graph,
            compress_ratio=compress_ratio,
            rows_per_request=rows_per_request,
            # The dsv41 low-ratio indexers call deep_gemm_fp4_paged_mqa_logits.
            deep_gemm_varlen=compress_ratio != 4 and deep_gemm_paged_varlen(),
        )

    def init_forward_metadata_decode(
        self,
        max_seq_len: int,
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        out_cache_loc: torch.Tensor,
        live_num_tokens: Optional[torch.Tensor] = None,
    ) -> Union[DSV4Metadata, DSV4RawDecodeMetadata]:
        assert (
            req_pool_indices.shape[0] == seq_lens.shape[0] == out_cache_loc.shape[0]
        ), f"{req_pool_indices.shape=} {seq_lens.shape=} {out_cache_loc.shape=}"

        return DSV4RawDecodeMetadata(
            req_pool_indices=req_pool_indices,
            seq_lens=seq_lens,
            out_cache_loc=out_cache_loc,
            live_num_tokens=live_num_tokens,
        )

    def init_forward_metadata_prefill(
        self,
        max_seq_len: int,
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        seq_lens_cpu: Optional[List[int]],
        out_cache_loc: torch.Tensor,
        num_tokens: int,
        extend_seq_lens: torch.Tensor,
        extend_seq_lens_cpu: List[int],
        extend_start_loc: Optional[torch.Tensor] = None,
        need_compress: bool = True,
        use_prefill_cuda_graph: bool = False,
        online_c128_state_slot_offset: int = 0,
        dspark_block_size: Optional[int] = None,
        forward_batch: Optional[ForwardBatch] = None,
        swa_replay_start: Optional[torch.Tensor] = None,
        cp_metadata: Optional[InterleaveContextParallelMetadata] = None,
        dspark_swa_buffers: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        real_num_tokens: Optional[int] = None,
    ) -> DSV4Metadata:
        padded_num_tokens = out_cache_loc.shape[0]
        cp_active = forward_batch is not None and is_cp_active(forward_batch)
        if cp_active:
            if cp_metadata is None:
                cp_metadata = forward_batch.attn_cp_metadata
            assert cp_metadata is not None
            padded_num_tokens = sum(cp_metadata.per_rank_actual_token)
            if (
                swa_replay_start is not None
                and swa_replay_start.shape[0] < padded_num_tokens
            ):
                swa_replay_start = torch.nn.functional.pad(
                    swa_replay_start,
                    (0, padded_num_tokens - swa_replay_start.shape[0]),
                )

        num_write_tokens = (
            out_cache_loc.shape[0] if use_prefill_cuda_graph else num_tokens
        )

        seq_lens_casual, req_pool_indices_repeated = self.expand_prefill_casually(
            num_tokens=num_tokens,
            seq_lens=seq_lens_cpu,
            extend_seq_lens=extend_seq_lens_cpu,
            req_pool_indices=req_pool_indices,
            padded_num_tokens=padded_num_tokens,
            seq_lens_tensor=seq_lens,
            extend_seq_lens_tensor=extend_seq_lens,
            extend_start_loc=extend_start_loc,
        )
        graph_window = (
            use_prefill_cuda_graph and self.token_to_kv_pool.request_window is not None
        )
        core_attn_metadata = self.make_core_attn_metadata(
            req_to_token=self.req_to_token,
            req_pool_indices_repeated=req_pool_indices_repeated,
            seq_lens_casual=seq_lens_casual,
            max_seq_len=max_seq_len,
            out_loc=out_cache_loc,
            need_compress=need_compress,
            is_prefill=True,
            dspark_block_size=dspark_block_size,
            dspark_swa_buffers=dspark_swa_buffers,
            num_tokens=num_write_tokens if cp_active else None,
            swa_replay_start=swa_replay_start,
            # Captured kernels read the window history by address, so a graph
            # keeps one group per request slot, at most one per row.
            num_groups=(
                min(self.req_to_token.shape[0], padded_num_tokens)
                if graph_window
                else len(extend_seq_lens_cpu)
            ),
            request_window_live_rows=num_tokens if graph_window else None,
        )
        if cp_active:
            core_attn_metadata.apply_cp_reindex(
                num_tokens=num_write_tokens, local_index=cp_metadata.local_index
            )
            core_attn_metadata.init_flashmla_related(is_prefill=True)
        indexer_metadata = (
            self.init_forward_metadata_indexer(
                core_attn_metadata,
                use_prefill_cuda_graph=use_prefill_cuda_graph,
            )
            if need_compress and self.has_c4
            else None
        )
        if not need_compress:
            create = _create_dummy_paged_compress_data
        else:

            def create(compress_ratio: Literal[4, 128]):
                # Online c128's planner cannot be created in prefill cuda-graph
                # mode, so it keeps the online path.
                use_graph_plan = use_prefill_cuda_graph and not (
                    compress_ratio == 128 and envs.SGLANG_OPT_USE_ONLINE_COMPRESS.get()
                )
                if use_graph_plan:
                    return create_paged_compressor_data(
                        compress_ratio=compress_ratio,
                        is_prefill=True,
                        token_to_kv_pool=self.token_to_kv_pool,
                        req_to_token=self.req_to_token,
                        req_pool_indices=req_pool_indices,
                        seq_lens=seq_lens,
                        seq_lens_cpu=None,
                        extend_lens=extend_seq_lens,
                        extend_lens_cpu=None,
                        use_prefill_cuda_graph=True,
                        num_q_tokens=out_cache_loc.shape[0],
                        online_state_slot_offset=online_c128_state_slot_offset,
                    )
                return create_paged_compressor_data(
                    compress_ratio=compress_ratio,
                    is_prefill=True,
                    token_to_kv_pool=self.token_to_kv_pool,
                    req_to_token=self.req_to_token,
                    req_pool_indices=req_pool_indices,
                    seq_lens=seq_lens,
                    seq_lens_cpu=seq_lens_cpu,
                    extend_lens=extend_seq_lens,
                    extend_lens_cpu=extend_seq_lens_cpu,
                    use_prefill_cuda_graph=use_graph_plan,
                    online_state_slot_offset=online_c128_state_slot_offset,
                )

        metadata = DSV4Metadata(
            core_attn_metadata,
            indexer_metadata,
            c4_compress_metadata=create(compress_ratio=4) if self.has_c4 else None,
            c128_compress_metadata=(
                create(compress_ratio=128) if self.has_c128 else None
            ),
            real_num_tokens=real_num_tokens,
        )
        if use_prefill_cuda_graph and self.low_ratio_prefill_graph:
            metadata.low_ratio_req_indices = req_pool_indices_repeated.to(torch.int64)
            metadata.low_ratio_pos_i64 = core_attn_metadata.positions_casual.to(
                torch.int64
            )
            # One slot per request the bucket can hold. DP padding extends
            # extend_seq_lens past the requests; those rows belong to no slot.
            num_reqs = extend_start_loc.shape[0]
            offsets = torch.zeros(
                (2, min(self.req_to_token.shape[0], padded_num_tokens)),
                dtype=torch.int32,
                device=extend_seq_lens.device,
            )
            offsets[0, :num_reqs] = extend_start_loc
            offsets[1, :num_reqs] = extend_seq_lens[:num_reqs]
            metadata.low_ratio_extend_offsets = offsets
        return metadata

    @property
    def low_ratio_prefill_graph(self) -> bool:
        """Whether ratio-1/2 sources run in the prefill graph with two-level candidates:
        the full top-k layers score at eager breaks, and the consumers score the
        published candidate blocks in the graph. Otherwise the sources are one eager
        break."""
        return bool(self.low_ratios) and isinstance(
            self.prefill_candidates, SparseTableBackend
        )

    def can_run_prefill_cuda_graph(self, forward_batch: ForwardBatch) -> bool:
        max_seq_len = self._prefill_graph_seq_limit()
        seq_lens_cpu = forward_batch.seq_lens_cpu
        if seq_lens_cpu is None or seq_lens_cpu.numel() == 0:
            return True
        if max_seq_len is not None and int(seq_lens_cpu.max().item()) > max_seq_len:
            return False
        if self.enable_decoder_swa_bounded_replay:
            extend_lens_cpu = forward_batch.extend_seq_lens_cpu
            if extend_lens_cpu is not None and not self._prefill_graph_fits_late_tail(
                extend_lens_cpu,
                late_layer_whole_extend(
                    forward_batch, dspark=self.model_runner.spec_algorithm.is_dspark()
                ),
            ):
                return False
        return True

    def late_layer_num_tokens(self, forward_batch: ForwardBatch) -> Optional[int]:
        if not self.enable_decoder_swa_bounded_replay:
            return None
        return late_layer_num_tokens(
            forward_batch, dspark=self.model_runner.spec_algorithm.is_dspark()
        )

    def vote_prefill_cuda_graph(self, batch: ScheduleBatch) -> bool:
        """`can_run_prefill_cuda_graph`'s late-layer tail check judged from the
        schedule batch, for the DP prefill-graph vote: no rank replays the graph
        while another runs the step eagerly."""
        if not self.enable_decoder_swa_bounded_replay:
            return True
        full_hidden_states = (
            get_server_return_hidden_states_mode() == CaptureHiddenMode.FULL
            or any(
                req.return_hidden_states_mode == CaptureHiddenMode.FULL
                for req in batch.reqs
            )
        ) and not self.model_runner.spec_algorithm.is_dspark()
        extend_lens = list(batch.extend_lens)
        logprob_start_lens = (
            list(batch.extend_logprob_start_lens) if batch.return_logprob else None
        )
        # Vote on the lengths fold_encoder_swa_replay hands can_run_prefill_cuda_graph.
        if self.folds_encoder_swa_replay and batch.encoder_swa_reset is not None:
            replay = folded_replay_lens(batch)
            extend_lens = [n + r for n, r in zip(extend_lens, replay)]
            if logprob_start_lens is not None:
                logprob_start_lens = [s + r for s, r in zip(logprob_start_lens, replay)]
        whole_extend = _late_layer_whole_extend(
            extend_lens=extend_lens,
            logprob_start_lens=logprob_start_lens,
            full_hidden_states=full_hidden_states,
        )
        return self._prefill_graph_fits_late_tail(extend_lens, whole_extend)

    def _prefill_graph_fits_late_tail(
        self, extend_lens: List[int], whole_extend: Optional[List[bool]]
    ) -> bool:
        tail_lens = late_layer_tail_lens(
            [int(n) for n in extend_lens], SWA_WINDOW, whole_extend
        )
        return sum(tail_lens) <= self._prefill_graph_tail_capacity()

    def _prefill_graph_tail_capacity(self) -> int:
        """Rows the late layers run over inside the prefill CUDA graph: every
        request's SWA_WINDOW tail at the request cap, so one capture fits any batch."""
        if self._bcg_tail_capacity is None:
            max_reqs = self.model_runner.server_args.max_running_requests
            if not max_reqs:
                max_reqs = int(self.model_runner.req_to_token_pool.size)
            self._bcg_tail_capacity = int(max_reqs) * SWA_WINDOW
        return self._bcg_tail_capacity

    def _prefill_graph_tail_block_rows(self, forward_batch: ForwardBatch) -> int:
        """Tail block rows for the captured shape this batch is padded to: the
        shape's token count, capped at the request-cap capacity."""
        return min(
            self._prefill_graph_tail_capacity(),
            int(forward_batch.out_cache_loc.shape[0]),
        )

    def _prefill_graph_tail_buffers(
        self, device: torch.device, pos_dtype: torch.dtype, loc_dtype: torch.dtype
    ) -> tuple:
        # (gather indices, positions, scatter indices, SWA write locations, full
        # write locations); the positions buffer keeps the batch's dtype so the
        # captured graph reads it directly, no copies. The late layers' KV stores
        # and low-ratio compressors run inside the captured segments over every
        # row of the block, so the write locations must be persistent buffers of
        # the same capacity: padding rows hold slot 0, the dummy slot that also
        # marks them as padding for the compressors (raw_out_loc == 0).
        if self._bcg_tail_buffers is None:
            cap = self._prefill_graph_tail_capacity()
            self._bcg_tail_buffers = (
                torch.zeros((cap,), dtype=torch.int64, device=device),
                torch.zeros((cap,), dtype=pos_dtype, device=device),
                torch.zeros((cap,), dtype=torch.int64, device=device),
                torch.zeros((cap,), dtype=torch.int32, device=device),
                torch.zeros((cap,), dtype=loc_dtype, device=device),
            )
        return self._bcg_tail_buffers

    def _build_late_layer_tail_metadata(
        self,
        forward_batch: ForwardBatch,
        *,
        for_prefill_graph: bool = False,
        max_seq_len_override: Optional[int] = None,
    ) -> Union[DSV4Metadata, SkippedLateLayerTail]:
        extend_lens_cpu = forward_batch.extend_seq_lens_cpu
        seq_lens_cpu = forward_batch.seq_lens_cpu
        assert extend_lens_cpu is not None and seq_lens_cpu is not None
        device = forward_batch.out_cache_loc.device
        whole_replay = self._whole_encoder_replay_tail_metadata(forward_batch)
        if whole_replay is not None:
            return whole_replay
        whole_extend = late_layer_whole_extend(
            forward_batch, dspark=self.model_runner.spec_algorithm.is_dspark()
        )
        merged_layout = getattr(forward_batch, "encoder_swa_merged_layout", None)
        skip_plan = (
            self._per_request_tail_skip(forward_batch, whole_extend=whole_extend)
            if not for_prefill_graph and merged_layout is None
            else None
        )
        if skip_plan is not None:
            rows = _skipped_requests_tail_rows(skip_plan, device=device)
        else:
            rows = self._late_layer_tail_rows(
                extend_lens_cpu=extend_lens_cpu,
                seq_lens_cpu=seq_lens_cpu.tolist(),
                device=device,
                whole_extend=whole_extend,
                merged_layout=merged_layout,
            )
        token_indices = rows.token_indices
        tail_lens_cpu = rows.tail_lens_cpu
        swa_replay_start = rows.swa_replay_start
        if not for_prefill_graph and self._late_layer_tail_unread(
            forward_batch, whole_extend=whole_extend
        ):
            return self._skipped_late_layer_tail(
                forward_batch, token_indices=token_indices, tail_lens_cpu=tail_lens_cpu
            )
        if self.encoder_row_floor is not None:
            # Folded hits: a tail row never reads below its request's replay start.
            swa_replay_start = torch.maximum(
                swa_replay_start,
                self.encoder_row_floor[token_indices].to(swa_replay_start.dtype),
            )
        contiguous_start = (
            extend_lens_cpu[0] - tail_lens_cpu[0] if len(extend_lens_cpu) == 1 else None
        )
        graph_tail = None
        if for_prefill_graph:
            # Captured segments gather/scatter through persistent buffers of a
            # fixed capacity: real rows first, padding rows gather row 0 and
            # scatter to a dummy row past the extend.
            assert not is_cp_active(forward_batch), (
                "decoder SWA bounded replay inside the prefill CUDA graph does not "
                "support prefill CP"
            )
            real_rows = int(sum(tail_lens_cpu))
            # The block is sized per captured shape: a shape of N tokens can
            # never hold more than N tail rows, so small shapes get small
            # blocks and only the shapes past the request cap use the full one.
            cap = self._prefill_graph_tail_block_rows(forward_batch)
            assert real_rows <= cap, (real_rows, cap)
            idx_buf, pos_buf, scatter_buf, swa_buf, loc_buf = (
                buf[:cap]
                for buf in self._prefill_graph_tail_buffers(
                    device,
                    forward_batch.positions.dtype,
                    forward_batch.out_cache_loc.dtype,
                )
            )
            real_idx = (
                torch.arange(contiguous_start, extend_lens_cpu[0], device=device)
                if contiguous_start is not None
                else token_indices
            )
            idx_buf[:real_rows].copy_(real_idx)
            idx_buf[real_rows:].zero_()
            scatter_buf[:real_rows].copy_(real_idx)
            scatter_buf[real_rows:].fill_(int(forward_batch.out_cache_loc.shape[0]))
            pos_buf[:real_rows].copy_(forward_batch.positions[real_idx])
            pos_buf[real_rows:].zero_()
            loc_buf[:real_rows].copy_(forward_batch.out_cache_loc[real_idx])
            loc_buf[real_rows:].zero_()
            # The window floor is combined with the block-sized causal positions.
            swa_replay_start = torch.nn.functional.pad(
                swa_replay_start, (0, cap - real_rows)
            )
            graph_tail = (real_rows, idx_buf, pos_buf, scatter_buf, swa_buf)
            contiguous_start = None
        if graph_tail is not None:
            # The block's metadata is built the way the full prefill graph builds
            # its own: live rows against a padded write-location buffer, so the
            # causal expansion, compressor plans and low-ratio indexer metadata
            # are bucket-sized and graph-safe.
            out_cache_loc = loc_buf
        else:
            out_cache_loc = _tail_rows(
                forward_batch.out_cache_loc,
                token_indices=token_indices,
                contiguous_start=contiguous_start,
            )
        tail_lens = rows.tail_lens
        cp_tail = (
            self._late_layer_tail_cp_layout(
                forward_batch,
                token_indices=token_indices,
                tail_lens=tail_lens,
                tail_lens_cpu=tail_lens_cpu,
            )
            if is_cp_active(forward_batch)
            else None
        )

        metadata = self.init_forward_metadata_prefill(
            max_seq_len=(
                max_seq_len_override
                if max_seq_len_override is not None
                else int(seq_lens_cpu.max().item())
            ),
            req_pool_indices=forward_batch.req_pool_indices,
            seq_lens=forward_batch.seq_lens.to(torch.int32),
            seq_lens_cpu=seq_lens_cpu.tolist(),
            out_cache_loc=out_cache_loc,
            num_tokens=sum(tail_lens_cpu),
            extend_seq_lens=tail_lens,
            extend_seq_lens_cpu=tail_lens_cpu,
            extend_start_loc=torch.cumsum(tail_lens, dim=0) - tail_lens,
            swa_replay_start=swa_replay_start,
            use_prefill_cuda_graph=graph_tail is not None,
            forward_batch=forward_batch if cp_tail is not None else None,
            cp_metadata=cp_tail["cp_metadata"] if cp_tail is not None else None,
        )
        swa_out_cache_loc = (
            metadata.core_attn_metadata.request_window_layout.write_loc
            if self.token_to_kv_pool.request_window is not None
            else self.token_to_kv_pool.translate_loc_from_full_to_swa(out_cache_loc).to(
                torch.int32
            )
        )
        metadata.core_attn_metadata.swa_out_cache_loc = swa_out_cache_loc
        if graph_tail is None:
            # The graph build keeps the bucket-sized request/position rows the
            # prefill-graph metadata init published; eager uses the exact rows.
            metadata.low_ratio_req_indices = torch.repeat_interleave(
                forward_batch.req_pool_indices.to(torch.int64),
                tail_lens.to(torch.int64),
                output_size=sum(tail_lens_cpu),
            )
            positions = _tail_rows(
                forward_batch.positions,
                token_indices=token_indices,
                contiguous_start=contiguous_start,
            )
            metadata.low_ratio_pos_i64 = positions.to(torch.int64)
        if graph_tail is not None:
            real_rows, idx_buf, pos_buf, scatter_buf, swa_buf = graph_tail
            # The captured KV stores take the whole block: real rows write their
            # SWA slots, padding rows the dummy slot (as the full graph's padding does).
            swa_buf.copy_(swa_out_cache_loc.to(torch.int32))
            if metadata.low_ratio_req_indices is None:
                # Low-ratio sources outside the graph path still take block-sized
                # rows here; padding rows repeat the last request at position 0.
                cap = idx_buf.shape[0]
                req = torch.repeat_interleave(
                    forward_batch.req_pool_indices.to(torch.int64),
                    tail_lens.to(torch.int64),
                )
                metadata.low_ratio_req_indices = torch.cat(
                    [req, req[-1:].expand(cap - real_rows)]
                )
                metadata.low_ratio_pos_i64 = pos_buf.to(torch.int64)
            metadata.late_layer_tail = LateLayerTail(
                token_indices=idx_buf,
                positions=pos_buf,
                extend_seq_lens=tail_lens,
                extend_seq_lens_cpu=tail_lens_cpu,
                swa_out_cache_loc=swa_buf,
                scatter_indices=scatter_buf,
                real_rows_count=real_rows,
            )
        elif cp_tail is None:
            # Without CP, tail rows index the full extend on this rank.
            metadata.late_layer_tail = LateLayerTail(
                token_indices=token_indices,
                positions=positions,
                extend_seq_lens=tail_lens,
                extend_seq_lens_cpu=tail_lens_cpu,
                swa_out_cache_loc=swa_out_cache_loc,
                contiguous_start=contiguous_start,
            )
        else:
            # With CP, select from this rank's extend and pad for collectives.
            metadata.late_layer_tail = LateLayerTail(
                token_indices=cp_tail["local_token_indices"],
                positions=cp_tail["local_positions"],
                extend_seq_lens=tail_lens,
                extend_seq_lens_cpu=tail_lens_cpu,
                swa_out_cache_loc=swa_out_cache_loc,
                pad_rows=cp_tail["pad_rows"],
                cp_metadata=cp_tail["cp_metadata"],
                local_lens_cpu=cp_tail["local_lens_cpu"],
                global_token_indices=token_indices,
                req_global=metadata.low_ratio_req_indices,
                pos_global=metadata.low_ratio_pos_i64,
            )
        metadata.low_ratio_write_rows = rows.write_rows
        # Same requests as the extend in use, so the same index-K slots; other rows,
        # so its own plans.
        if self.low_ratios and self.forward_metadata.low_ratio_k_slots is not None:
            metadata.low_ratio_k_slots = self.forward_metadata.low_ratio_k_slots
            metadata.low_ratio_index_plans = {}
        return metadata

    def _late_layer_tail_unread(
        self, forward_batch: ForwardBatch, *, whole_extend: Optional[List[bool]]
    ) -> bool:
        """No request reads this prefill CP extend's late layers: each still has at
        least a window of fill tokens after it, so a later extend of its own writes
        every late-layer row that decode or a later chunk reads (PrefillAdder keeps
        the chunk that first leaves less than a window self-contained; a radix hit
        re-prefills its last window, swa_reprefill_tail_tokens)."""
        if not self.skip_unread_late_layer_tail:
            return False
        remaining = forward_batch.extend_remaining_lens_cpu
        capture = forward_batch.capture_hidden_mode
        return bool(
            remaining
            and min(remaining) >= SWA_WINDOW
            # Prompt logprobs or captured hidden states read rows of this extend.
            and whole_extend is None
            and is_cp_active(forward_batch)
            and not forward_batch.encoder_swa_replay
            and self.encoder_row_floor is None
            # DSpark injects the tail's aux states, read only in the draft window.
            and (
                capture == CaptureHiddenMode.NULL
                or (
                    capture == CaptureHiddenMode.FULL
                    and self.model_runner.spec_algorithm.is_dspark()
                )
            )
        )

    def _per_request_tail_skip(
        self, forward_batch: ForwardBatch, *, whole_extend: Optional[List[bool]]
    ) -> Optional[TailSkipPlan]:
        """The tail of a CP extend whose non-final requests, as in
        _late_layer_tail_unread, skip their late layers while the final ones run
        theirs. Host lists only, the same on every CP rank. Narrower than the
        whole-forward skip: no captured hidden states at all, as DSpark's draft
        would read a skipped request's tail rows."""
        if not self.per_req_tail_skip:
            return None
        remaining = forward_batch.extend_remaining_lens_cpu
        if not (
            remaining
            and whole_extend is None
            and is_cp_active(forward_batch)
            and not forward_batch.encoder_swa_replay
            and self.encoder_row_floor is None
            and forward_batch.capture_hidden_mode == CaptureHiddenMode.NULL
            and not forward_batch.return_logprob
            and not getattr(forward_batch, "return_pooled_hidden_states", False)
            and not getattr(forward_batch, "return_hidden_states_before_norm", False)
            and not self.model_runner.spec_algorithm.is_dspark()
        ):
            return None
        extend = forward_batch.extend_seq_lens_cpu
        plan = plan_per_request_tail_skip(
            extend_lens=extend,
            seq_lens=_as_int_list(forward_batch.seq_lens_cpu),
            remaining_lens=remaining,
            tail_len=SWA_WINDOW,
        )
        if plan is None:
            return None
        from sglang.srt.models.deepseek_v4_cp_prefill import same_cp_tail_moe_path

        size = get_parallel().attn_cp_size
        before = _max_tail_shard(extend, [min(n, SWA_WINDOW) for n in extend], size)
        after = _max_tail_shard(extend, plan.tail_lens, size)
        # Preserve the unmodified tail's reduction implementation. Bucketing
        # also checks its own geometry change before applying any extra padding.
        return plan if same_cp_tail_moe_path(before, after, size) else None

    def _whole_encoder_replay_tail_metadata(
        self, forward_batch: ForwardBatch
    ) -> Optional[DSV4Metadata]:
        """A complete recovery window is already its own bounded tail.

        Only exact full windows with no CP padding share the core tables. Their
        request order, positions and window floors are identical; normal and
        short/ragged extends keep the general compact-tail planner.
        """
        lens = forward_batch.extend_seq_lens_cpu
        if not getattr(forward_batch, "encoder_swa_replay", False) or not lens:
            return None
        if any(n != SWA_WINDOW for n in lens):
            return None
        total = sum(lens)
        if forward_batch.out_cache_loc.numel() != total:
            return None
        cp = forward_batch.attn_cp_metadata if is_cp_active(forward_batch) else None
        if cp is not None:
            parallel = get_parallel()
            size, rank = parallel.attn_cp_size, parallel.attn_cp_rank
            if total % size or cp.total_seq_lens != total:
                return None
            if cp.per_rank_actual_token != [total // size] * size:
                return None
            positions = forward_batch.positions[rank:total:size]
            local_lens = [SWA_WINDOW // size] * len(lens)
            if SWA_WINDOW % size:
                return None
        else:
            positions = forward_batch.positions[:total]
            local_lens = None
        core = self.forward_metadata.core_attn_metadata
        if core.request_window_layout is None:
            return None
        req = torch.repeat_interleave(
            forward_batch.req_pool_indices.to(torch.int64),
            forward_batch.extend_seq_lens.to(torch.int64),
            output_size=total,
        )
        tail = LateLayerTail(
            token_indices=torch.arange(positions.numel(), device=positions.device),
            positions=positions,
            extend_seq_lens=forward_batch.extend_seq_lens,
            extend_seq_lens_cpu=lens,
            swa_out_cache_loc=core.swa_out_cache_loc,
            contiguous_start=0,
            cp_metadata=cp,
            local_lens_cpu=local_lens,
            global_token_indices=(
                torch.arange(total, device=positions.device) if cp is not None else None
            ),
            req_global=req if cp is not None else None,
            pos_global=forward_batch.positions[:total] if cp is not None else None,
        )
        return replace(
            self.forward_metadata,
            low_ratio_req_indices=req,
            low_ratio_pos_i64=forward_batch.positions[:total],
            late_layer_tail=tail,
            sparse_prefill_cache=None,
        )

    def _late_layer_tail_rows(
        self,
        *,
        extend_lens_cpu: List[int],
        seq_lens_cpu: List[int],
        device,
        whole_extend: Optional[List[bool]],
        merged_layout=None,
    ) -> _LateLayerTailRows:
        if merged_layout is not None:
            plan = merged_layout.tail_layout(whole_extend)
            host_indices = torch.tensor(plan.token_indices, dtype=torch.int64)
            host_lens = torch.tensor(plan.lengths, dtype=torch.int32)
            return _LateLayerTailRows(
                token_indices=_async_h2d_tensor(host_indices, device),
                tail_lens=_async_h2d_tensor(host_lens, device),
                tail_lens_cpu=list(plan.lengths),
                swa_replay_start=async_h2d(
                    plan.window_floors, dtype=torch.int32, device=device
                ),
                cp_token_indices=host_indices,
                cp_tail_lens=host_lens,
                write_rows=async_h2d(plan.write_rows, dtype=torch.int64, device=device),
            )
        if not self.tail_host_layout and not (whole_extend and any(whole_extend)):
            token_indices, tail_lens_cpu, swa_replay_start = late_layer_tail_layout(
                extend_lens_cpu=extend_lens_cpu,
                seq_lens_cpu=seq_lens_cpu,
                tail_len=SWA_WINDOW,
                device=device,
                whole_extend=whole_extend,
            )
            tail_lens = async_h2d(tail_lens_cpu, dtype=torch.int32, device=device)
            return _LateLayerTailRows(
                token_indices=token_indices,
                tail_lens=tail_lens,
                tail_lens_cpu=tail_lens_cpu,
                swa_replay_start=swa_replay_start,
                cp_token_indices=token_indices,
                cp_tail_lens=tail_lens,
            )
        host_indices, tail_lens_cpu, host_floor = late_layer_tail_layout(
            extend_lens_cpu=extend_lens_cpu,
            seq_lens_cpu=seq_lens_cpu,
            tail_len=SWA_WINDOW,
            device=torch.device("cpu"),
            whole_extend=whole_extend,
        )
        return _LateLayerTailRows(
            token_indices=_async_h2d_tensor(host_indices, device),
            tail_lens=async_h2d(tail_lens_cpu, dtype=torch.int32, device=device),
            tail_lens_cpu=tail_lens_cpu,
            swa_replay_start=_async_h2d_tensor(host_floor, device),
            cp_token_indices=host_indices,
            cp_tail_lens=torch.tensor(tail_lens_cpu),
        )

    def _skipped_late_layer_tail(
        self,
        forward_batch: ForwardBatch,
        *,
        token_indices: torch.Tensor,
        tail_lens_cpu: List[int],
    ) -> SkippedLateLayerTail:
        """The tail row layout of an unread CP extend (_late_layer_tail_unread)."""
        tail_lens = async_h2d(
            tail_lens_cpu, dtype=torch.int32, device=forward_batch.out_cache_loc.device
        )
        cp_tail = self._late_layer_tail_cp_layout(
            forward_batch,
            token_indices=token_indices,
            tail_lens=tail_lens,
            tail_lens_cpu=tail_lens_cpu,
        )
        device = forward_batch.out_cache_loc.device
        global_token_indices = (
            _async_h2d_tensor(token_indices, device)
            if token_indices.device.type == "cpu"
            else token_indices
        )
        return SkippedLateLayerTail(
            late_layer_tail=LateLayerTail(
                token_indices=cp_tail["local_token_indices"],
                positions=cp_tail["local_positions"],
                extend_seq_lens=tail_lens,
                extend_seq_lens_cpu=tail_lens_cpu,
                # The skipped layers write no KV; an empty location fails loudly.
                swa_out_cache_loc=forward_batch.out_cache_loc.new_empty(
                    0, dtype=torch.int32
                ),
                pad_rows=cp_tail["pad_rows"],
                cp_metadata=cp_tail["cp_metadata"],
                local_lens_cpu=cp_tail["local_lens_cpu"],
                global_token_indices=global_token_indices,
                skip_layers=True,
            )
        )

    def _late_layer_tail_cp_layout(
        self,
        forward_batch: ForwardBatch,
        *,
        token_indices: torch.Tensor,
        tail_lens: torch.Tensor,
        tail_lens_cpu: List[int],
    ) -> dict:
        cp_rank = get_parallel().attn_cp_rank
        cp_size = get_parallel().attn_cp_size
        if self.cp_prefill_async_h2d:
            # The same rows from host copies of the layout, so no step syncs.
            rows = _tail_cp_rows(
                token_indices=_host_tail_token_indices(
                    forward_batch.extend_seq_lens_cpu, tail_lens_cpu
                ),
                tail_lens=torch.tensor(tail_lens_cpu),
                batch_size=forward_batch.batch_size,
                cp_rank=cp_rank,
                cp_size=cp_size,
                extend_rows=forward_batch.positions.shape[0],
                bucket_rows=self.tail_graph_hygiene,
            )
            device = token_indices.device
            gather_index, local_metadata_rows, local_extend_rows = (
                _async_h2d_tensor(t, device)
                for t in (
                    rows.gather_index,
                    rows.local_metadata_rows,
                    rows.local_extend_rows,
                )
            )
        else:
            device = token_indices.device
            total = token_indices.shape[0]
            owner_rank = token_indices % cp_size
            counts = torch.bincount(owner_rank, minlength=cp_size).tolist()
            max_local = max(counts)
            if self.tail_graph_hygiene:
                max_local = _physical_tail_width(
                    max_local, forward_batch.positions.shape[0], cp_size
                )
            order = torch.argsort(owner_rank, stable=True)
            rank_starts = async_h2d(
                [sum(counts[:r]) for r in range(cp_size)],
                dtype=torch.int64,
                device=device,
            )
            slot = torch.empty_like(owner_rank)
            slot[order] = (
                torch.arange(total, device=device) - rank_starts[owner_rank[order]]
            )
            gather_index = owner_rank * max_local + slot

            local_tail_rows = (owner_rank == cp_rank).nonzero().squeeze(1)
            pad_rows = max_local - counts[cp_rank]
            # Give each rank distinct padding rows in the compact tail metadata.
            pad_start = total + sum(max_local - c for c in counts[:cp_rank])
            local_metadata_rows = torch.cat(
                [
                    local_tail_rows,
                    torch.arange(pad_start, pad_start + pad_rows, device=device),
                ]
            )
            tail_request_ids = torch.repeat_interleave(
                torch.arange(forward_batch.batch_size, device=device),
                tail_lens.to(torch.int64),
                output_size=total,
            )
            local_positions = torch.cat(
                [
                    forward_batch.positions[token_indices[local_tail_rows]],
                    forward_batch.positions.new_zeros(pad_rows),
                ]
            )
            cp_metadata = InterleaveContextParallelMetadata(
                per_rank_actual_token=[max_local] * cp_size,
                max_rank_len=[max_local] * cp_size,
                total_seq_lens=total,
                bs=forward_batch.batch_size,
                per_rank_logical_token=counts,
                gather_index=gather_index,
                local_index=local_metadata_rows,
                tail_pull_max_bytes=self.cp_tail_pull_max_bytes,
            )
            return dict(
                cp_metadata=cp_metadata,
                local_token_indices=(token_indices[local_tail_rows] - cp_rank)
                // cp_size,
                local_positions=local_positions,
                local_lens_cpu=torch.bincount(
                    tail_request_ids[local_tail_rows],
                    minlength=forward_batch.batch_size,
                ).tolist(),
                pad_rows=pad_rows,
            )
        local_positions = torch.cat(
            [
                forward_batch.positions[local_extend_rows],
                forward_batch.positions.new_zeros(rows.pad_rows),
            ]
        )
        cp_metadata = InterleaveContextParallelMetadata(
            per_rank_actual_token=[rows.max_local] * cp_size,
            max_rank_len=[rows.max_local] * cp_size,
            total_seq_lens=token_indices.shape[0],
            bs=forward_batch.batch_size,
            per_rank_logical_token=rows.counts,
            gather_index=gather_index,
            local_index=local_metadata_rows,
            tail_pull_max_bytes=self.cp_tail_pull_max_bytes,
        )
        return dict(
            cp_metadata=cp_metadata,
            local_token_indices=(local_extend_rows - cp_rank) // cp_size,
            local_positions=local_positions,
            local_lens_cpu=rows.local_lens_cpu,
            pad_rows=rows.pad_rows,
        )

    def skip_late_layer_tail(self) -> None:
        """The model ends the forward at the switch (LateLayerTail.skip_layers),
        after any write_tail_source_kv; no tail pass takes that source layer over."""
        assert self.tail_forward_metadata.late_layer_tail.skip_layers
        self.tail_source_kv_layer_id = None

    def write_tail_source_kv(
        self, *, layer, x, positions, forward_batch: ForwardBatch
    ) -> None:
        """Write every row's compressed KV for the source layer the tail starts at,
        before enter_late_layer_tail; the layer's own pass inside the tail then
        skips its compressor, also on a rank with no rows to write."""
        if x.shape[0] > 0:
            self.forward_low_ratio_sources(
                layer=layer,
                x=x,
                q_lora=None,
                positions=positions,
                forward_batch=forward_batch,
                run_indexer=False,
            )
        self.tail_source_kv_layer_id = layer.layer_id

    def compact_tail_index_ranges(
        self, source_positions: torch.Tensor, forward_batch: ForwardBatch
    ) -> None:
        """Reuse snapshot-owned SM90 key ranges across the eager CP tail switch."""
        full = self.forward_metadata.low_ratio_index_plans
        compact = self.tail_forward_metadata.low_ratio_index_plans
        tail = self.tail_forward_metadata.late_layer_tail
        if (
            full
            and compact is not None
            and compact is not full
            and tail.cp_metadata is not None
        ):
            from sglang.srt.layers.attention.dsv4.v41_indexer.sm90_prefill import (
                compact_index_ranges,
            )

            parallel = get_parallel()
            size = parallel.attn_cp_size
            total = sum(forward_batch.extend_seq_lens_cpu)
            real = (total + size - 1 - parallel.attn_cp_rank) // size
            compact_index_ranges(
                full, compact, self.low_ratios, source_positions[:real], tail
            )

    def enter_late_layer_tail(self, forward_batch: ForwardBatch) -> tuple:
        """Switch the late layers onto the tail; the return value goes back to
        exit_late_layer_tail."""
        tail_metadata = self.tail_forward_metadata
        assert tail_metadata is not None, "no tail metadata for this forward"
        assert (
            not tail_metadata.late_layer_tail.skip_layers
        ), "this forward skips its late layers"
        saved = (
            self.forward_metadata,
            forward_batch.attn_cp_metadata,
            get_local_dp_buffer_len(),
        )
        tail = tail_metadata.late_layer_tail
        saved = saved + (
            forward_batch.global_num_token_non_padded_cpu,
            forward_batch.global_num_token_non_padded,
            forward_batch.num_token_non_padded,
        )
        if tail.real_rows_count is not None:
            forward_batch.global_num_token_non_padded_cpu = tail.real_rows_count
            non_padded = forward_batch.global_num_token_non_padded
            if non_padded is not None:
                if self._bcg_tail_num_token_non_padded is None:
                    self._bcg_tail_num_token_non_padded = torch.empty_like(non_padded)
                bound = torch.clamp(
                    non_padded,
                    max=tail.real_rows_count,
                    out=self._bcg_tail_num_token_non_padded,
                )
                forward_batch.global_num_token_non_padded = bound
                forward_batch.num_token_non_padded = bound
        tail_core = tail_metadata.core_attn_metadata
        self.forward_metadata = tail_metadata
        if self.token_to_kv_pool.request_window is not None:
            self.token_to_kv_pool.request_window.activate(
                tail_core.request_window_layout
            )
        if tail.cp_metadata is not None:
            forward_batch.attn_cp_metadata = tail.cp_metadata
            set_local_dp_buffer_len(sum(tail.cp_metadata.per_rank_actual_token))
        return saved

    def exit_late_layer_tail(self, saved: tuple, forward_batch: ForwardBatch) -> None:
        (
            self.forward_metadata,
            forward_batch.attn_cp_metadata,
            local_dp_buffer_len,
            non_padded,
            non_padded_gpu,
            local_non_padded,
        ) = saved
        set_local_dp_buffer_len(local_dp_buffer_len)
        forward_batch.global_num_token_non_padded_cpu = non_padded
        forward_batch.global_num_token_non_padded = non_padded_gpu
        forward_batch.num_token_non_padded = local_non_padded
        self.tail_source_kv_layer_id = None
        if self.token_to_kv_pool.request_window is not None:
            self.token_to_kv_pool.request_window.activate(
                self.forward_metadata.core_attn_metadata.request_window_layout
            )

    # The prefill CUDA graph runs the tail switch as eager breaks: these two run
    # at capture and again at every replay (see deepseek_v4.bcg_enter/exit).
    def prefill_graph_enter_late_layer_tail(self, forward_batch: ForwardBatch) -> None:
        self.prefill_graph_late_layer_saved = self.enter_late_layer_tail(forward_batch)

    def prefill_graph_exit_late_layer_tail(self, forward_batch: ForwardBatch) -> None:
        saved = self.prefill_graph_late_layer_saved
        self.prefill_graph_late_layer_saved = None
        self.exit_late_layer_tail(saved, forward_batch)

    def init_forward_metadata_target_verify(
        self,
        max_seq_len: int,
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        seq_lens_cpu: Optional[torch.Tensor] = None,
        out_cache_loc: Optional[torch.Tensor] = None,
        use_prefill_cuda_graph: bool = False,
        online_c128_state_slot_offset: int = 0,
        ragged_layout: Optional[RaggedVerifyLayout] = None,
        live_num_tokens: Optional[torch.Tensor] = None,
    ) -> Union[DSV4Metadata, DSV4RawVerifyMetadata]:
        assert out_cache_loc is not None
        bs = len(seq_lens)
        if self.needs_cpu_seq_lens:
            assert seq_lens_cpu is not None
            seq_lens_cpu_list = seq_lens_cpu.tolist()
        else:
            seq_lens_cpu_list = None
        if ragged_layout is None:
            self.extend_seq_lens_buffer[:bs].fill_(self.speculative_num_draft_tokens)
            extend_seq_lens = self.extend_seq_lens_buffer[:bs]
            extend_start_loc = None
            verify_lens = None
            total_verify_tokens = self.speculative_num_draft_tokens * bs
        else:
            self.extend_seq_lens_buffer[:bs].copy_(ragged_layout.verify_lens)
            self.extend_start_loc_buffer[:bs].copy_(ragged_layout.extend_start_loc)
            extend_seq_lens = self.extend_seq_lens_buffer[:bs]
            extend_start_loc = self.extend_start_loc_buffer[:bs]
            verify_lens = self.extend_seq_lens_buffer[:bs]
            total_verify_tokens = ragged_layout.graph_num_tokens

        return DSV4RawVerifyMetadata(
            req_pool_indices=req_pool_indices,
            seq_lens=seq_lens,
            out_cache_loc=out_cache_loc,
            extend_seq_lens=extend_seq_lens,
            seq_lens_cpu=seq_lens_cpu_list,
            c128_compress_metadata=self._make_target_verify_c128_metadata(
                req_pool_indices,
                seq_lens,
                seq_lens_cpu_list,
                extend_seq_lens,
                use_prefill_cuda_graph,
                online_c128_state_slot_offset,
            ),
            extend_start_loc=extend_start_loc,
            verify_lens=verify_lens,
            total_verify_tokens=total_verify_tokens,
            live_num_tokens=live_num_tokens,
        )

    def init_forward_metadata_dspark_draft_block(
        self,
        max_seq_len: int,
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        seq_lens_cpu: Optional[torch.Tensor],
        out_cache_loc: torch.Tensor,
        block_size: int,
        dspark_swa_buffers: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> DSV4Metadata:
        lengths = compute_uniform_extend_lengths(
            seq_lens=seq_lens,
            seq_lens_cpu=(
                None
                if seq_lens_cpu is None
                else [int(x) for x in seq_lens_cpu.tolist()]
            ),
            extend_len=block_size,
        )
        extend_seq_lens = self._draft_block_extend_lens(lengths.extend_seq_lens_cpu)
        return self.init_forward_metadata_prefill(
            # DSpark draft blocks are SWA-only, like draft extend. Their full
            # context page table is unused; retain only its 2-D placeholder.
            max_seq_len=self.page_size,
            req_pool_indices=req_pool_indices,
            seq_lens=lengths.seq_lens_extended,
            seq_lens_cpu=lengths.seq_lens_cpu_extended,
            out_cache_loc=out_cache_loc,
            num_tokens=lengths.num_tokens,
            extend_seq_lens=extend_seq_lens,
            extend_seq_lens_cpu=lengths.extend_seq_lens_cpu,
            extend_start_loc=lengths.extend_start_loc,
            need_compress=False,
            use_prefill_cuda_graph=False,
            dspark_block_size=block_size,
            dspark_swa_buffers=dspark_swa_buffers,
        )

    def make_forward_metadata_from_raw_verify(
        self,
        raw_metadata: DSV4RawVerifyMetadata,
        online_c128_state_slot_offset: int = 0,
        graph_backed: bool = False,
    ) -> DSV4Metadata:
        req_pool_indices = raw_metadata.req_pool_indices
        seq_lens = raw_metadata.seq_lens
        out_cache_loc = raw_metadata.out_cache_loc

        bs, num_draft_tokens = len(seq_lens), self.speculative_num_draft_tokens
        extend_seq_lens = raw_metadata.extend_seq_lens
        assert extend_seq_lens is not None

        is_ragged = raw_metadata.verify_lens is not None
        skip_ghost = envs.SGLANG_OPT_DSV41_FLASHMLA_SKIP_GHOST_ROWS.get()
        if is_ragged:
            seq_lens = seq_lens + extend_seq_lens
            num_q_tokens = raw_metadata.total_verify_tokens
            assert num_q_tokens > 0, "ragged verify raw metadata is stale/empty"
            expand_num_tokens = (
                num_q_tokens
                if not skip_ghost or seq_lens.is_cuda
                else int(extend_seq_lens.to(torch.int64).sum().item())
            )
            seq_lens_casual, req_pool_indices_repeated = (
                self._expand_prefill_casually_vectorized(
                    num_tokens=expand_num_tokens,
                    seq_lens=seq_lens,
                    extend_seq_lens=extend_seq_lens,
                    extend_start_loc=raw_metadata.extend_start_loc,
                    req_pool_indices=req_pool_indices,
                    padded_num_tokens=out_cache_loc.shape[0],
                )
            )
            if skip_ghost and raw_metadata.live_num_tokens is not None:
                # Neutralize dead trailing tokens so num_pad == 0 leftover never
                # inherits request bs - 1's full seq_len or req_pool_index.
                row_idx = torch.arange(
                    seq_lens_casual.shape[0],
                    dtype=torch.int32,
                    device=seq_lens_casual.device,
                )
                live = raw_metadata.live_num_tokens
                is_live = (live < 0) | (row_idx < live)
                seq_lens_casual = torch.where(is_live, seq_lens_casual, 1)
                req_pool_indices_repeated = torch.where(
                    is_live, req_pool_indices_repeated, 0
                )
        else:
            seq_lens = seq_lens + self.speculative_num_draft_tokens
            num_q_tokens = num_draft_tokens * bs
            seq_lens_casual, req_pool_indices_repeated = (
                self.expand_extend_with_same_length(
                    bs=bs,
                    qo_len=num_draft_tokens,
                    seq_lens=seq_lens,
                    req_pool_indices=req_pool_indices,
                )
            )
        core_attn_metadata = self.make_core_attn_metadata(
            req_to_token=self.req_to_token,
            req_pool_indices_repeated=req_pool_indices_repeated,
            seq_lens_casual=seq_lens_casual,
            max_seq_len=self.max_kv_len,
            out_loc=out_cache_loc,
            need_compress=True,
            num_groups=bs,
        )
        core_attn_metadata.live_num_tokens = raw_metadata.live_num_tokens
        indexer_metadata = (
            self.init_forward_metadata_indexer(
                core_attn_metadata, use_prefill_cuda_graph=graph_backed
            )
            if self.has_c4
            else None
        )
        create = functools.partial(
            create_paged_compressor_data,
            is_prefill=True,
            token_to_kv_pool=self.token_to_kv_pool,
            req_to_token=self.req_to_token,
            req_pool_indices=req_pool_indices,
            seq_lens=seq_lens,
            extend_lens=extend_seq_lens,
            seq_lens_cpu=None,
            extend_lens_cpu=None,
            use_prefill_cuda_graph=True,
            num_q_tokens=num_q_tokens,
            online_state_slot_offset=online_c128_state_slot_offset,
        )
        c128_compress_metadata = raw_metadata.c128_compress_metadata
        if c128_compress_metadata is None and self.has_c128:
            c128_compress_metadata = create(compress_ratio=128)
        low = core_attn_metadata.low_ratios
        rows_per_request = 1 if is_ragged else num_draft_tokens
        return DSV4Metadata(
            core_attn_metadata,
            indexer_metadata,
            c1_indexer_metadata=(
                self.init_forward_metadata_indexer(
                    core_attn_metadata,
                    compress_ratio=1,
                    rows_per_request=rows_per_request,
                    use_prefill_cuda_graph=graph_backed,
                )
                if 1 in low
                else None
            ),
            c2_indexer_metadata=(
                self.init_forward_metadata_indexer(
                    core_attn_metadata,
                    compress_ratio=2,
                    rows_per_request=rows_per_request,
                    use_prefill_cuda_graph=graph_backed,
                )
                if 2 in low
                else None
            ),
            c4_compress_metadata=create(compress_ratio=4) if self.has_c4 else None,
            c128_compress_metadata=c128_compress_metadata,
        )

    def make_forward_metadata_from_raw_decode(
        self,
        raw_metadata: DSV4RawDecodeMetadata,
    ) -> DSV4Metadata:
        req_pool_indices = raw_metadata.req_pool_indices
        seq_lens = raw_metadata.seq_lens
        out_cache_loc = raw_metadata.out_cache_loc

        core_attn_metadata = self.make_core_attn_metadata(
            req_to_token=self.req_to_token,
            req_pool_indices_repeated=req_pool_indices,
            seq_lens_casual=seq_lens,
            max_seq_len=self.max_kv_len,
            out_loc=out_cache_loc,
            need_compress=True,
        )
        core_attn_metadata.live_num_tokens = raw_metadata.live_num_tokens
        indexer_metadata = (
            self.init_forward_metadata_indexer(core_attn_metadata)
            if self.has_c4
            else None
        )

        low = core_attn_metadata.low_ratios
        c1_indexer_metadata = (
            self.init_forward_metadata_indexer(core_attn_metadata, compress_ratio=1)
            if 1 in low
            else None
        )
        c2_indexer_metadata = (
            self.init_forward_metadata_indexer(core_attn_metadata, compress_ratio=2)
            if 2 in low
            else None
        )

        create = functools.partial(
            create_paged_compressor_data,
            is_prefill=False,
            token_to_kv_pool=self.token_to_kv_pool,
            req_to_token=self.req_to_token,
            req_pool_indices=req_pool_indices,
            seq_lens=seq_lens,
        )

        return DSV4Metadata(
            core_attn_metadata,
            indexer_metadata,
            c1_indexer_metadata=c1_indexer_metadata,
            c2_indexer_metadata=c2_indexer_metadata,
            c4_compress_metadata=create(compress_ratio=4) if self.has_c4 else None,
            c128_compress_metadata=(
                create(compress_ratio=128) if self.has_c128 else None
            ),
        )

    def init_forward_metadata_draft_extend(
        self,
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        num_tokens_per_req: int,
        out_cache_loc: Optional[torch.Tensor] = None,
    ) -> DSV4Metadata:
        batch_size = len(seq_lens)
        num_tokens = num_tokens_per_req * batch_size
        swa_out_cache_loc = self._fill_cuda_graph_swa_out_cache_loc(out_cache_loc)
        if swa_out_cache_loc is None and out_cache_loc is not None:
            # Eager-only miss (no graph state / oversized batch): translate once
            # per step instead of per layer at store time.
            if self.token_to_kv_pool.request_window is None:
                swa_out_cache_loc = (
                    self.token_to_kv_pool.translate_loc_from_full_to_swa(
                        out_cache_loc
                    ).to(torch.int32)
                )
        if out_cache_loc is None:
            out_cache_loc = seq_lens.new_zeros(num_tokens)

        seq_lens_casual, req_pool_indices_repeated = (
            self.expand_extend_with_same_length(
                bs=batch_size,
                qo_len=num_tokens_per_req,
                seq_lens=seq_lens,
                req_pool_indices=req_pool_indices,
            )
        )
        if self.trtllm_attn:
            # DP padding can expand a length-one request into nonpositive
            # per-token lens; trtllm-gen requires them to remain at least one.
            seq_lens_casual = seq_lens_casual.clamp(min=1)
        core_attn_metadata = self.make_core_attn_metadata(
            req_to_token=self.req_to_token,
            req_pool_indices_repeated=req_pool_indices_repeated,
            seq_lens_casual=seq_lens_casual,
            # Draft extend is SWA-only. Keep the required 2-D page-table
            # placeholder narrow instead of materializing the full context.
            max_seq_len=self.page_size,
            out_loc=out_cache_loc,
            need_compress=False,
            is_prefill=True,
            num_groups=batch_size,
        )
        if swa_out_cache_loc is not None:
            # Captures store_cache's cached path instead of a per-layer
            # in-graph mapping translate.
            core_attn_metadata.swa_out_cache_loc = swa_out_cache_loc
        return DSV4Metadata(
            core_attn_metadata=core_attn_metadata,
            indexer_metadata=None,
        )

    def _fill_cuda_graph_swa_out_cache_loc(
        self, out_cache_loc: Optional[torch.Tensor]
    ) -> Optional[torch.Tensor]:
        # None (buffer absent / too small) is an eager-only miss: capture and
        # replay always fit the pre-sized buffer.
        buf = self.cuda_graph_swa_out_cache_loc
        if (
            buf is None
            or out_cache_loc is None
            or out_cache_loc.shape[0] > buf.shape[0]
        ):
            return None
        n = out_cache_loc.shape[0]
        buf[n:].zero_()
        buf[:n].copy_(
            self.token_to_kv_pool.translate_loc_from_full_to_swa(out_cache_loc).to(
                torch.int32
            )
        )
        return buf[:n]

    def init_forward_metadata_in_graph(self, forward_batch: ForwardBatch) -> None:
        from sglang.srt.model_executor.runner_utils.capture_mode import (
            skip_low_ratio_indexer,
        )

        # Replay prep built this in full except the indexer top-k plans, which the graph
        # records like the in-graph upgrade (the prep's copy diverged at long context).
        if id(self.forward_metadata) in self._early_verify_metadata_ids:
            _replan_topk_in_graph(self.forward_metadata)
            return
        # Upgrade Raw->Full so compress + core_attn + indexer materialization is
        # recorded inside the cuda graph.
        if isinstance(self.forward_metadata, DSV4RawVerifyMetadata):
            self.forward_metadata = self.make_forward_metadata_from_raw_verify(
                raw_metadata=self.forward_metadata,
                online_c128_state_slot_offset=self.online_c128_mtp.state_slot_offset(),
            )
            # Decode/verify graphs have no late-layer tail; drop the one the
            # prefill graph capture or replay before this batch left behind.
            self.tail_forward_metadata = None
        elif isinstance(self.forward_metadata, DSV4RawDecodeMetadata):
            self.forward_metadata = self.make_forward_metadata_from_raw_decode(
                raw_metadata=self.forward_metadata,
            )
            self.tail_forward_metadata = None

        metadata = self.forward_metadata
        if isinstance(metadata, DSV4Metadata):
            core = metadata.core_metadata
            for ratio in core.low_ratios:
                if skip_low_ratio_indexer(ratio):
                    # Share the full-position indices across layers of this ratio.
                    raw_indices = core.sparse_raw_indices(ratio)
                    fill_all_compressed_indices(
                        core.page_table,
                        core.sparse_topk_lengths(ratio),
                        core.sparse_page_indices(ratio),
                        compress_ratio=ratio,
                        page_size=core.page_size,
                        raw_indices=raw_indices,
                    )
                    if raw_indices is not None:
                        _bump_sparse_raw_indices_version(core, ratio)

        # Recorded inside the cuda graph, so replay re-reads the live out_cache_loc
        # buffer (spec-v2 and DP padding rebind it). flash_mla needs int32 indices.
        if (
            isinstance(metadata, DSV4Metadata)
            and forward_batch.out_cache_loc is not None
        ):
            out_cache_loc = forward_batch.out_cache_loc
            if (
                forward_batch.forward_mode.is_decode_or_idle()
                and self.topk > 0
                and self.speculative_num_steps > 1
            ):
                # Multi-step draft decode shares one out_cache_loc buffer across
                # steps; mirror the eager init's per-step slice.
                out_cache_loc = per_step_draft_out_cache_loc(
                    out_cache_loc,
                    forward_batch.batch_size,
                    self.topk,
                    self.speculative_num_steps,
                )[self.speculative_step_id]
            if (
                self.token_to_kv_pool.request_window is None
                and self.token_to_kv_pool.swa_req_ring_size is None
            ):
                metadata.core_attn_metadata.swa_out_cache_loc = (
                    self.token_to_kv_pool.translate_loc_from_full_to_swa(
                        out_cache_loc
                    ).to(torch.int32)
                )

            # Refresh low-ratio source metadata from the live decode or verify inputs.
            if metadata.core_metadata.low_ratios and (
                forward_batch.forward_mode.is_decode()
                or forward_batch.forward_mode.is_target_verify()
            ):
                metadata.low_ratio_req_indices = token_req_indices(forward_batch)
                metadata.low_ratio_pos_i64 = forward_batch.positions.to(torch.int64)

            if (
                self.is_dspark_draft
                and forward_batch.forward_mode.is_target_verify()
                and self.token_to_kv_pool.request_window is None
            ):
                block_size = int(forward_batch.spec_info.draft_token_num)
                seq_lens_casual = self._dspark_seq_lens_casual(
                    seq_lens=forward_batch.seq_lens, block_size=block_size
                )
                req_pool_indices_repeated = (
                    forward_batch.req_pool_indices.repeat_interleave(block_size)
                )
                (
                    swa_page_indices,
                    swa_topk_lengths,
                ) = self.get_dspark_swa_page_indices(
                    seq_lens_casual=seq_lens_casual,
                    req_pool_indices_repeated=req_pool_indices_repeated,
                    out_loc=out_cache_loc,
                    block_size=block_size,
                )
                metadata.core_attn_metadata.swa_page_indices = swa_page_indices
                metadata.core_attn_metadata.swa_topk_lengths = swa_topk_lengths
                if self.token_to_kv_pool.swa_req_ring_size is not None:
                    metadata.core_attn_metadata.swa_out_cache_loc = (
                        self._dspark_swa_ring_out_cache_loc(
                            seq_lens_casual=seq_lens_casual,
                            req_pool_indices_repeated=req_pool_indices_repeated,
                        )
                    )
                if self.trtllm_attn:
                    metadata.core_attn_metadata.init_trtllm_sparse_buffers()

    def enable_early_verify_metadata(self) -> None:
        """Called by the target verify runner whose own predicate stages the metadata
        early, so capture and replay agree on which metadata object the graph reads."""
        self.builds_verify_metadata_early = True
        logger.info("Target verify metadata built outside the verify graph.")

    def _uses_early_verify_metadata(self, *, ragged_layout) -> bool:
        """Whether this prep builds the full verify metadata: only for an early
        variant; the others keep their in-graph upgrade."""
        if not self.builds_verify_metadata_early or ragged_layout is not None:
            return False
        from sglang.srt.model_executor.runner_utils.capture_mode import (
            get_capture_attention_variant,
            skip_low_ratio_indexer,
        )

        early = get_capture_attention_variant() in DSV41_EARLY_VERIFY_VARIANTS
        # Only the in-graph upgrade fills the all-position indices of such a variant.
        assert not (early and any(map(skip_low_ratio_indexer, self.low_ratios))), (
            "early verify metadata does not fill candidate_all indices"
        )
        return early

    def _install_early_verify_metadata(
        self, *, graph_key, raw_metadata: DSV4RawVerifyMetadata, out_cache_loc
    ) -> None:
        """Build what ``init_forward_metadata_in_graph`` records for target verify and
        copy it into the metadata the early variant's graph was captured with."""
        graph_key = (graph_key, "early")
        # Graph-backed, like the in-graph build it replaces: one indexer call per layer,
        # no free-memory row chunking (a chunked schedule would be rebound, not copied).
        metadata = self.make_forward_metadata_from_raw_verify(
            raw_metadata=raw_metadata,
            online_c128_state_slot_offset=self.online_c128_mtp.state_slot_offset(),
            graph_backed=True,
        )
        # The full build leaves the SWA write locations to the in-graph op it replaces.
        pool = self.token_to_kv_pool
        swa_out_cache_loc = (
            pool.translate_loc_from_full_to_swa(out_cache_loc).to(torch.int32)
            if pool.request_window is None and pool.swa_req_ring_size is None
            else None
        )
        self.tail_forward_metadata = None
        bucket_metadata = self.cuda_graph_metadata_of_bucket_and_bs[
            _GraphBucket.TARGET_VERIFY
        ]
        captured = bucket_metadata.get(graph_key)
        if captured is None:
            metadata.core_attn_metadata.swa_out_cache_loc = swa_out_cache_loc
            bucket_metadata[graph_key] = metadata
            self._early_verify_metadata_ids.add(id(metadata))
            self.forward_metadata = metadata
            return
        # copy_ assigns swa_out_cache_loc; the verify graphs read the captured tensor.
        captured_swa_out_cache_loc = captured.core_attn_metadata.swa_out_cache_loc
        captured.copy_(metadata)
        if captured_swa_out_cache_loc is not None:
            captured_swa_out_cache_loc.copy_(swa_out_cache_loc)
        captured.core_attn_metadata.swa_out_cache_loc = captured_swa_out_cache_loc
        self.forward_metadata = captured

    def _dspark_seq_lens_casual(
        self, *, seq_lens: torch.Tensor, block_size: int
    ) -> torch.Tensor:
        return BuildBlockSeqLensCausal.execute(
            seq_lens=seq_lens,
            block_size=block_size,
            device=self.cuda_int32_kwargs["device"],
        )

    def init_forward_metadata_out_graph(
        self,
        forward_batch: ForwardBatch,
        in_capture: bool = False,
    ) -> None:
        bucket = _GraphBucket.of(forward_batch.forward_mode)
        bs = forward_batch.batch_size
        req_pool_indices = forward_batch.req_pool_indices
        seq_lens = forward_batch.seq_lens

        if in_capture:
            # Captured graph does no real cache writes, so synthesize a dummy
            # out_cache_loc per bucket (replay supplies the real value).
            assert req_pool_indices.size(0) == bs
            assert seq_lens.size(0) == bs
            num_tokens = forward_batch.positions.numel()
            if bucket == _GraphBucket.DECODE_OR_IDLE:
                out_cache_loc = torch.zeros_like(seq_lens)
            elif bucket == _GraphBucket.TARGET_VERIFY:
                out_cache_loc = torch.zeros(num_tokens, **self.cuda_int32_kwargs)
            else:
                out_cache_loc = None
            actual_forward_mode = forward_batch.forward_mode
            seq_lens_cpu = seq_lens.cpu() if self.needs_cpu_seq_lens else None
        else:
            out_cache_loc = forward_batch.out_cache_loc
            actual_forward_mode = getattr(
                forward_batch, "actual_forward_mode", forward_batch.forward_mode
            )
            seq_lens_cpu = (
                forward_batch.seq_lens_cpu if self.needs_cpu_seq_lens else None
            )

        if actual_forward_mode == ForwardMode.IDLE:
            logger.debug(
                f"[IDLE replay] bs={bs}, "
                f"local_seq_lens_len={len(seq_lens)}, "
                f"has_graph={bs in self.cuda_graph_metadata_of_bucket_and_bs[_GraphBucket.DECODE_OR_IDLE]}"
            )
            device = seq_lens.device
            seq_lens = torch.ones(bs, dtype=seq_lens.dtype, device=device)
            if self.needs_cpu_seq_lens:
                seq_lens_cpu = torch.ones(bs, dtype=torch.int64)
            req_pool_indices = torch.zeros(
                bs, dtype=req_pool_indices.dtype, device=device
            )
            out_cache_loc = torch.zeros(bs, dtype=torch.int64, device=device)

        seq_lens = seq_lens[:bs]
        req_pool_indices = req_pool_indices[:bs]
        chosen_max_seq_len = self.max_kv_len
        if seq_lens_cpu is not None:
            seq_lens_cpu = seq_lens_cpu[:bs]
            actual_max_seq_len = seq_lens_cpu.max().item()
            assert actual_max_seq_len <= chosen_max_seq_len

        skip_ghost = envs.SGLANG_OPT_DSV41_FLASHMLA_SKIP_GHOST_ROWS.get()
        in_glue_capture = (
            not in_capture and _is_cuda and torch.cuda.is_current_stream_capturing()
        )
        raw_bs_non_idle = (
            bs
            if in_capture
            else max(0, bs - int(getattr(forward_batch, "num_padding", 0)))
        )

        def _make_live_scalar(val: int) -> torch.Tensor:
            # Pure device fill (no non-pinned CPU->CUDA copy) so CUDA/glue graph capture stays legal.
            return torch.full((), val, **self.cuda_int32_kwargs)

        graph_key = bs
        if bucket == _GraphBucket.DECODE_OR_IDLE:
            assert out_cache_loc is not None
            assert len(out_cache_loc.shape) == 1, f"{out_cache_loc.shape=}"
            self.online_c128_mtp.prepare_forward(
                actual_forward_mode,
                req_pool_indices,
                seq_lens,
            )
            out_cache_loc_padded = torch.nn.functional.pad(
                out_cache_loc,
                pad=(0, bs - len(out_cache_loc)),
                mode="constant",
                value=0,
            )
            live_num_tokens = None
            if skip_ghost:
                if in_glue_capture:
                    live_num_tokens = _make_live_scalar(-1)
                elif actual_forward_mode == ForwardMode.IDLE:
                    live_num_tokens = _make_live_scalar(0)
                else:
                    live_num_tokens = _make_live_scalar(raw_bs_non_idle)
            temp_metadata = self.init_forward_metadata_decode(
                max_seq_len=chosen_max_seq_len,
                req_pool_indices=req_pool_indices,
                seq_lens=seq_lens,
                out_cache_loc=out_cache_loc_padded,
                live_num_tokens=live_num_tokens,
            )
        elif bucket == _GraphBucket.TARGET_VERIFY and self.is_dspark_draft:
            block_size = self.speculative_num_draft_tokens - 1
            num_tokens_block = block_size * bs
            assert out_cache_loc is not None
            out_cache_loc_padded = torch.nn.functional.pad(
                out_cache_loc,
                pad=(0, num_tokens_block - len(out_cache_loc)),
                mode="constant",
                value=0,
            )
            self.online_c128_mtp.prepare_forward(
                actual_forward_mode,
                req_pool_indices,
                seq_lens,
            )
            dspark_swa_buffers = None
            captured_metadata = self.cuda_graph_metadata_of_bucket_and_bs[bucket].get(
                bs
            )
            if not in_capture and captured_metadata is not None:
                # Reuse only storage: the draft graph rebuilds both tensors from
                # live inputs before attention. copy_ onto itself is a no-op.
                core = captured_metadata.core_attn_metadata
                dspark_swa_buffers = (core.swa_page_indices, core.swa_topk_lengths)
            temp_metadata = self.init_forward_metadata_dspark_draft_block(
                max_seq_len=chosen_max_seq_len,
                req_pool_indices=req_pool_indices,
                seq_lens=seq_lens,
                seq_lens_cpu=seq_lens_cpu,
                out_cache_loc=out_cache_loc_padded,
                block_size=block_size,
                dspark_swa_buffers=dspark_swa_buffers,
            )
            if skip_ghost:
                if in_glue_capture:
                    draft_live = _make_live_scalar(-1)
                elif actual_forward_mode == ForwardMode.IDLE:
                    draft_live = _make_live_scalar(0)
                else:
                    draft_live = _make_live_scalar(raw_bs_non_idle * block_size)
                temp_metadata.core_attn_metadata.live_num_tokens = draft_live
        elif bucket == _GraphBucket.TARGET_VERIFY:
            verify_bs = _get_target_verify_bs(forward_batch)
            raw_ragged_layout = forward_batch.ragged_verify_layout
            ragged_layout = self._resolve_verify_layout(forward_batch, bs=bs)
            graph_key, num_tokens_v = self._target_verify_graph_key(
                bs=bs, ragged_layout=ragged_layout
            )
            if self.online_c128_mtp.enabled() and verify_bs == 0:
                self.online_c128_mtp.clear()
                self.forward_metadata = self.cuda_graph_metadata_of_bucket_and_bs[
                    bucket
                ][graph_key]
                return
            assert out_cache_loc is not None
            assert num_tokens_v >= len(out_cache_loc), (
                f"ragged verify token-keyed graph requires the decode cuda-graph "
                f"runner to supply out_cache_loc sized to graph_num_tokens "
                f"({num_tokens_v}), got {len(out_cache_loc)}; the decode graph "
                "runner does not yet route token-keyed ragged captures."
            )
            out_cache_loc_padded = torch.nn.functional.pad(
                out_cache_loc,
                pad=(0, num_tokens_v - len(out_cache_loc)),
                mode="constant",
                value=0,
            )
            online_c128_state_slot_offset = self.online_c128_mtp.prepare_forward(
                actual_forward_mode,
                req_pool_indices,
                seq_lens,
                verify_bs=verify_bs,
            )
            live_num_tokens = None
            if skip_ghost:
                if in_glue_capture:
                    live_num_tokens = _make_live_scalar(-1)
                elif in_capture:
                    live_num_tokens = _make_live_scalar(num_tokens_v)
                elif actual_forward_mode == ForwardMode.IDLE:
                    live_num_tokens = _make_live_scalar(0)
                elif ragged_layout is not None and raw_ragged_layout is not None:
                    # Pure device-side live token count from unpadded planner indptr.
                    live_num_tokens = raw_ragged_layout.qo_indptr_device[-1].to(
                        dtype=torch.int32
                    )
                elif getattr(forward_batch, "dp_spec_prefill_coordination_applied", False):
                    live_num_tokens = _make_live_scalar(-1)
                else:
                    live_bs = min(verify_bs, raw_bs_non_idle)
                    live_num_tokens = _make_live_scalar(
                        live_bs * self.speculative_num_draft_tokens
                    )
            temp_metadata = self.init_forward_metadata_target_verify(
                max_seq_len=chosen_max_seq_len,
                req_pool_indices=req_pool_indices,
                seq_lens=seq_lens,
                seq_lens_cpu=seq_lens_cpu,
                out_cache_loc=out_cache_loc_padded,
                use_prefill_cuda_graph=True,
                online_c128_state_slot_offset=online_c128_state_slot_offset,
                ragged_layout=ragged_layout,
                live_num_tokens=live_num_tokens,
            )
            if self._uses_early_verify_metadata(ragged_layout=ragged_layout):
                self._install_early_verify_metadata(
                    graph_key=graph_key,
                    raw_metadata=temp_metadata,
                    out_cache_loc=out_cache_loc_padded,
                )
                if in_capture:
                    self._current_capture_raw = None
                return
        elif bucket == _GraphBucket.DRAFT_EXTEND:
            self.online_c128_mtp.prepare_forward(
                actual_forward_mode,
                req_pool_indices,
                seq_lens,
            )
            num_tokens_per_req = self.draft_extend_num_tokens_per_req
            if out_cache_loc is not None:
                # Pad the real write locations to the captured token count so
                # raw_out_loc reflects the actual replay out_cache_loc.
                out_cache_loc = torch.nn.functional.pad(
                    out_cache_loc,
                    pad=(0, num_tokens_per_req * bs - len(out_cache_loc)),
                    mode="constant",
                    value=0,
                )
            temp_metadata = self.init_forward_metadata_draft_extend(
                req_pool_indices=req_pool_indices,
                seq_lens=seq_lens,
                num_tokens_per_req=num_tokens_per_req,
                out_cache_loc=out_cache_loc,
            )
        else:
            self.online_c128_mtp.clear()
            raise NotImplementedError

        self.replay_cuda_graph_metadata_from(
            bs=graph_key, temp_metadata=temp_metadata, bucket=bucket
        )

        if in_capture:
            # Preserve _current_capture_raw for on_after_cuda_graph_warmup
            metadata = self.forward_metadata
            self._current_capture_raw = (
                metadata
                if isinstance(
                    metadata,
                    (DSV4RawDecodeMetadata, DSV4RawVerifyMetadata),
                )
                else None
            )

    def init_forward_metadata(self, forward_batch: ForwardBatch) -> None:
        logical_forward_mode = _get_logical_forward_mode(forward_batch)
        if self.mtp_enabled and logical_forward_mode.is_idle():
            self.online_c128_mtp.clear()
            return

        # Prefill CP lays out its own padding (cp_metadata).
        real_num_tokens = None
        if logical_forward_mode.is_prefill() and not is_cp_active(forward_batch):
            # TBO pads the model inputs after splitting, while the child's batch
            # positions keep their unpadded extent. Attention must trim those rows too.
            num_tokens = forward_batch.tbo_padded_len
            if num_tokens is None:
                num_tokens = forward_batch.positions.shape[0]
            real_num_tokens = padded_extend_real_tokens(num_tokens, forward_batch)
        with (
            real_rows_scope(forward_batch, real_num_tokens)
            if real_num_tokens is not None
            else nullcontext()
        ):
            self.forward_metadata = self._build_forward_metadata(
                forward_batch, real_num_tokens=real_num_tokens
            )
            self.init_forward_metadata_in_graph(forward_batch)
            self.tail_forward_metadata = (
                self._build_late_layer_tail_metadata(forward_batch)
                if self.enable_decoder_swa_bounded_replay
                and forward_batch.forward_mode.is_extend_without_speculative()
                else None
            )

        self._activate_request_window()

    def _snapshot_low_ratio_k_slots(
        self, forward_batch: ForwardBatch, metadata: DSV4Metadata, *, publish_rows: bool
    ) -> None:
        # Gathered once with the metadata instead of in every indexer layer, so no
        # indexer layer reads req_to_token.
        if not (
            self.low_ratios
            and forward_batch.forward_mode.is_extend_without_speculative()
        ):
            return
        seq_lens_cpu = _as_int_list(forward_batch.seq_lens_cpu)
        k_slots = {
            ratio: prefill_k_slots(
                req_to_token=self.req_to_token,
                req_pool_indices=forward_batch.req_pool_indices,
                seq_lens_cpu=seq_lens_cpu,
                ratio=ratio,
            )
            for ratio in self.low_ratios
        }
        metadata.low_ratio_k_slots = k_slots
        metadata.low_ratio_index_plans = {}
        if publish_rows:
            # Every source layer would rebuild these rows; the tail and the
            # prefill graph publish theirs at metadata init the same way.
            num_tokens = sum(forward_batch.extend_seq_lens_cpu)
            metadata.low_ratio_req_indices = token_req_indices(
                forward_batch, num_tokens=num_tokens
            )
            metadata.low_ratio_pos_i64 = forward_batch.positions[:num_tokens].to(
                torch.int64
            )

    def _activate_request_window(self) -> None:
        if self.token_to_kv_pool.request_window is not None:
            self.token_to_kv_pool.request_window.activate(
                self.forward_metadata.core_attn_metadata.request_window_layout
            )

    def _use_sparse_prefill(
        self, forward_batch: ForwardBatch, *, num_qo_tokens: int
    ) -> bool:
        cp_active = is_cp_active(forward_batch)
        cp_interleave_ok = (
            cp_active
            and self.is_dsv41
            and get_platform().is_sm90
            and not self.mega_attn
            and isinstance(
                forward_batch.attn_cp_metadata, InterleaveContextParallelMetadata
            )
            and forward_batch.attn_cp_metadata.local_index is None
        )
        cp_sparse_prefill = (
            cp_interleave_ok and self.token_to_kv_pool.request_window is None
        )

        return (
            not self.trtllm_attn
            and forward_batch.forward_mode.is_extend_without_speculative()
            and (not cp_active or cp_sparse_prefill)
            and not get_platform().is_sm120
            and self.forward_metadata.late_layer_tail is None
            and (
                (cp_sparse_prefill and self.token_to_kv_pool.request_window is None)
                or num_qo_tokens > _LARGE_INDEXER_QUERY_THRESHOLD
                or envs.SGLANG_OPT_FLASHMLA_SPARSE_PREFILL.get()
            )
        )

    def will_use_q8kv8_sparse_prefill(
        self,
        forward_batch: ForwardBatch,
        *,
        num_qo_tokens: int,
        cos_sin_cache: Optional[torch.Tensor] = None,
    ) -> bool:
        """True iff ``_forward_attention`` is guaranteed to dispatch exclusively to
        ``_forward_prefill_sparse_q8kv8`` (consuming FP8 Q and never reading BF16 Q)."""
        if cos_sin_cache is not None:
            return False
        metadata = getattr(self, "forward_metadata", None)
        if metadata is None or not isinstance(
            getattr(metadata, "core_attn_metadata", None), DSV4AttnMetadata
        ):
            return False
        return use_dsv4_q8kv8_sparse_prefill(
            self.dsv4_prefill_backend
        ) and self._use_sparse_prefill(forward_batch, num_qo_tokens=num_qo_tokens)

    def _snapshot_prefill_shared_reads(
        self, forward_batch: ForwardBatch
    ) -> SharedReadEnds:
        # Sparse prefill otherwise reads req_to_token/full_to_swa lazily in its
        # first layer. CP shards the query layout that this global snapshot
        # assumes.
        if is_cp_active(forward_batch):
            return SharedReadEnds.UNKNOWN
        # HiSparse translates through full_to_hisparse in every layer, after any
        # snapshot.
        if self.hisparse_coordinator is not None:
            return SharedReadEnds.UNKNOWN

        metadata = self.forward_metadata
        assert isinstance(metadata, DSV4Metadata)
        num_qo_tokens = (
            metadata.real_num_tokens
            if metadata.real_num_tokens is not None
            else forward_batch.positions.shape[0]
        )
        if self._use_sparse_prefill(forward_batch, num_qo_tokens=num_qo_tokens):
            metadata.sparse_prefill_cache = self._build_sparse_prefill_chunk_cache(
                forward_batch, metadata.core_attn_metadata, num_qo_tokens=num_qo_tokens
            )
        # Dense prefill builds no cache: like every layer, it reads only what
        # metadata init snapshotted (core_attn_metadata, the request-window
        # layout, the V4.1 index-K slots).
        return SharedReadEnds.PRE_REPLAY

    def _build_sparse_prefill_chunk_cache(
        self,
        forward_batch: ForwardBatch,
        core_attn_metadata: DSV4AttnMetadata,
        *,
        num_qo_tokens: int,
    ) -> SparsePrefillChunkCache:
        self.sparse_prefill_kv_buffer.forget_head()
        seq_lens_cpu = forward_batch.seq_lens_cpu
        assert seq_lens_cpu is not None
        # Decoder tails require explicit SWA indices to exclude unwritten history.
        tail = self.forward_metadata.late_layer_tail
        extend_seq_lens = forward_batch.extend_seq_lens
        extend_seq_lens_cpu = forward_batch.extend_seq_lens_cpu
        if tail is not None:
            extend_seq_lens = tail.extend_seq_lens
            extend_seq_lens_cpu = tail.extend_seq_lens_cpu
        assert extend_seq_lens_cpu is not None
        cp_active = is_cp_active(forward_batch)
        extend_lens_list = _as_int_list(extend_seq_lens_cpu)
        query_lens_cpu = extend_lens_list
        if cp_active:
            cp_metadata = forward_batch.attn_cp_metadata
            assert isinstance(cp_metadata, InterleaveContextParallelMetadata)
            assert cp_metadata.local_index is None and tail is None
            # Query rows are rank-local, but their positions and the KV gather
            # retain global sequence coordinates, including any cached prefix.
            query_lens_cpu = interleave_rows_per_request(
                extend_lens_list,
                get_parallel().attn_cp_rank,
                get_parallel().attn_cp_size,
            )
        num_queries = sum(query_lens_cpu)
        assert num_qo_tokens >= num_queries, (
            "DSV4 sparse prefill requires enough query rows: "
            f"allocated {num_qo_tokens}, but request offsets cover {num_queries}."
        )
        # Reject undersized query buffers before accessing attention metadata.
        request_layout = core_attn_metadata.request_window_layout
        assert tail is None or request_layout is not None
        if request_layout is not None:
            request_layout = request_layout.leading_rows(num_qo_tokens)
        seq_lens_cpu_list = seq_lens_cpu.tolist()
        total_swa = sum(
            min(int(seq_len), int(extend_len) + SWA_WINDOW - 1)
            for seq_len, extend_len in zip(
                seq_lens_cpu_list, extend_seq_lens_cpu, strict=True
            )
        )
        if cp_active:
            query_lens = async_h2d(
                query_lens_cpu, dtype=torch.int32, device=extend_seq_lens.device
            )
        else:
            query_lens = extend_seq_lens.to(torch.int32)
        # padding rows are never combined
        query_pos = core_attn_metadata.seq_lens_casual[:num_qo_tokens] - 1
        if request_layout is not None:
            assert not is_cp_active(forward_batch)
            query_pos = request_layout.pos.to(torch.int32)
        if query_pos.shape[0] < num_qo_tokens:
            query_pos = _pad_tensor_to_size(query_pos, num_qo_tokens, value=0)
        return SparsePrefillChunkCache.build(
            seq_lens=forward_batch.seq_lens.to(torch.int32),
            extend_seq_lens=extend_seq_lens.to(torch.int32),
            query_lens=query_lens,
            query_pos=query_pos,
            req_pool_indices=forward_batch.req_pool_indices.to(torch.int32),
            req_to_token=self.req_to_token,
            full_to_swa=self.token_to_kv_pool.full_to_swa_index_mapping,
            swa_window_size=SWA_WINDOW,
            swa_page_size=self.token_to_kv_pool.get_swa_key_page_size(),
            num_qo_tokens=num_qo_tokens,
            max_seq_len=max(seq_lens_cpu_list),
            seq_lens_cpu=seq_lens_cpu_list,
            total_swa=total_swa,
            request_window_layout=request_layout,
            query_lens_cpu=query_lens_cpu,
            sm90_tile=self.sm90_prefill_tile,
        )

    @staticmethod
    def _compressor_out_loc(
        forward_batch: ForwardBatch, *, own_buffer: bool = False
    ) -> torch.Tensor:
        """Slot 0 for folded replay rows: their main KV, compressed groups and index
        keys are cached, so the compressors write only the new rows. A prefill graph
        refreshes the captured slots in place, so it takes its own buffer rather
        than the static out_cache_loc."""
        loc = forward_batch.out_cache_loc
        keep = forward_batch.encoder_swa_compress_rows
        if keep is None:
            return loc.clone() if own_buffer else loc
        return torch.zeros_like(loc).index_copy_(0, keep, loc[keep])

    def _build_forward_metadata(
        self,
        forward_batch: ForwardBatch,
        *,
        max_seq_len_override: Optional[int] = None,
        use_prefill_cuda_graph: bool = False,
        real_num_tokens: Optional[int] = None,
    ):
        # make_core_attn_metadata reads the fold's window state from here.
        self.encoder_replay = forward_batch.encoder_swa_replay
        self.encoder_row_floor = forward_batch.encoder_swa_row_floor
        logical_forward_mode = _get_logical_forward_mode(forward_batch)
        req_pool_indices = forward_batch.req_pool_indices
        seq_lens = forward_batch.seq_lens.to(torch.int32)
        # Prefill batches carry scheduler-maintained CPU lengths; needs_cpu_seq_lens
        # only controls whether spec overlap publishes a GPU-to-CPU mirror each step.
        seq_lens_cpu = forward_batch.seq_lens_cpu
        assert self.req_to_token_pool.req_to_token is self.req_to_token

        assert self.page_size % 128 == 0
        if max_seq_len_override is None:
            max_seq_len_override = forward_batch.max_seq_len_override
        if max_seq_len_override is not None:
            max_seq_len = max_seq_len_override
            if seq_lens_cpu is not None and len(seq_lens_cpu) > 0:
                actual_max_seq_len = int(seq_lens_cpu.max().item())
                if actual_max_seq_len > max_seq_len:
                    raise ValueError(
                        "Prefill CUDA graph max context size is smaller than the "
                        f"live context: {max_seq_len=} < {actual_max_seq_len=}"
                    )
        elif seq_lens_cpu is not None:
            max_seq_len = int(seq_lens_cpu.max().item())
        else:
            max_seq_len = self.max_kv_len
        verify_bs = _get_target_verify_bs(forward_batch)
        online_c128_state_slot_offset = self.online_c128_mtp.prepare_forward(
            logical_forward_mode,
            req_pool_indices,
            seq_lens,
            verify_bs=verify_bs,
        )

        if logical_forward_mode.is_decode_or_idle():
            # DSv4 bakes this step's KV write target (c4/c128) into metadata,
            # so slice the shared multi-step out_cache_loc now, not at forward time.
            out_cache_loc = forward_batch.out_cache_loc
            if self.topk > 0 and self.speculative_num_steps > 1:
                out_cache_loc = per_step_draft_out_cache_loc(
                    out_cache_loc,
                    forward_batch.batch_size,
                    self.topk,
                    self.speculative_num_steps,
                )[self.speculative_step_id]
            metadata = self.init_forward_metadata_decode(
                max_seq_len=max_seq_len,
                req_pool_indices=req_pool_indices,
                seq_lens=seq_lens,
                out_cache_loc=out_cache_loc,
            )
        elif self.is_dspark_draft and logical_forward_mode.is_target_verify():
            block_size = int(forward_batch.spec_info.draft_token_num)
            metadata = self.init_forward_metadata_dspark_draft_block(
                max_seq_len=max_seq_len,
                req_pool_indices=req_pool_indices,
                seq_lens=seq_lens,
                seq_lens_cpu=seq_lens_cpu,
                out_cache_loc=forward_batch.out_cache_loc,
                block_size=block_size,
            )
        elif logical_forward_mode.is_target_verify():
            raw_ragged_layout = forward_batch.ragged_verify_layout
            ragged_layout = self._resolve_verify_layout(forward_batch, bs=len(seq_lens))
            live_num_tokens = (
                raw_ragged_layout.qo_indptr_device[-1].to(dtype=torch.int32)
                if envs.SGLANG_OPT_DSV41_FLASHMLA_SKIP_GHOST_ROWS.get()
                and ragged_layout is not None
                and raw_ragged_layout is not None
                else None
            )
            metadata = self.init_forward_metadata_target_verify(
                max_seq_len=max_seq_len,
                req_pool_indices=req_pool_indices,
                seq_lens=seq_lens,
                seq_lens_cpu=seq_lens_cpu,
                out_cache_loc=forward_batch.out_cache_loc,
                online_c128_state_slot_offset=online_c128_state_slot_offset,
                ragged_layout=ragged_layout,
                live_num_tokens=live_num_tokens,
            )
        elif logical_forward_mode.is_draft_extend_v2():
            num_tokens_per_req = self.speculative_num_draft_tokens
            assert num_tokens_per_req > 0
            metadata = self.init_forward_metadata_draft_extend(
                req_pool_indices=req_pool_indices,
                seq_lens=seq_lens,
                num_tokens_per_req=num_tokens_per_req,
                out_cache_loc=forward_batch.out_cache_loc,
            )
        elif logical_forward_mode.is_prefill():
            extend_seq_lens_cpu = forward_batch.extend_seq_lens_cpu
            extend_seq_lens = forward_batch.extend_seq_lens
            assert (
                seq_lens is not None
                and seq_lens_cpu is not None
                and extend_seq_lens is not None
                and extend_seq_lens_cpu is not None
            )
            merged_layout = getattr(forward_batch, "encoder_swa_merged_layout", None)
            if merged_layout is not None and (self.has_c4 or self.has_c128):
                raise ValueError("merged encoder recovery requires ratio 1/2 sources")
            metadata = self.init_forward_metadata_prefill(
                max_seq_len=max_seq_len,
                req_pool_indices=req_pool_indices,
                seq_lens=seq_lens,
                seq_lens_cpu=seq_lens_cpu.tolist(),
                out_cache_loc=self._compressor_out_loc(
                    forward_batch, own_buffer=use_prefill_cuda_graph
                ),
                num_tokens=sum(extend_seq_lens_cpu),
                extend_seq_lens=extend_seq_lens,
                extend_seq_lens_cpu=extend_seq_lens_cpu,
                extend_start_loc=forward_batch.extend_start_loc,
                need_compress=True,
                use_prefill_cuda_graph=use_prefill_cuda_graph,
                forward_batch=forward_batch,
                real_num_tokens=real_num_tokens,
                swa_replay_start=(
                    async_h2d(
                        merged_layout.window_floors,
                        dtype=torch.int32,
                        device=forward_batch.out_cache_loc.device,
                    )
                    if merged_layout is not None
                    else None
                ),
            )
            self._snapshot_low_ratio_k_slots(
                forward_batch, metadata, publish_rows=not use_prefill_cuda_graph
            )
            if merged_layout is not None:
                metadata.low_ratio_write_rows = async_h2d(
                    merged_layout.normal_row_indices,
                    dtype=torch.int64,
                    device=forward_batch.out_cache_loc.device,
                )
        else:
            raise NotImplementedError(f"unsupported mode {forward_batch.forward_mode=}")

        return metadata

    def init_forward_metadata_for_breakable_cuda_graph_capture(
        self, forward_batch: ForwardBatch
    ):
        max_seq_len = self._prefill_graph_context_width(forward_batch)
        self.forward_metadata = self._build_forward_metadata(
            forward_batch,
            max_seq_len_override=max_seq_len,
            use_prefill_cuda_graph=True,
        )
        if self._prefill_graph_translates_swa_loc(self.forward_metadata):
            # Every layer's store reads this buffer; replay refreshes it in place.
            self.forward_metadata.core_attn_metadata.swa_out_cache_loc = (
                self.token_to_kv_pool.translate_loc_from_full_to_swa(
                    forward_batch.out_cache_loc
                ).to(torch.int32)
            )
        self._activate_request_window()
        with_tail = (
            self.enable_decoder_swa_bounded_replay
            and forward_batch.forward_mode.is_extend_without_speculative()
        )
        if self.low_ratios == (1, 2):
            self._share_bcg_low_ratio_index_buffers(self.forward_metadata.core_metadata)
        self.forward_metadata.prefill_graph_tail = with_tail
        self.tail_forward_metadata = (
            self._prefill_graph_tail_metadata(forward_batch, max_seq_len)
            if with_tail
            else None
        )
        if self.low_ratio_prefill_graph and forward_batch.forward_mode.is_extend():
            for ratio in self.low_ratios:
                self._source_projection_buffers(
                    forward_batch.out_cache_loc.shape[0], ratio
                )
        return self.forward_metadata

    def _prefill_graph_translates_swa_loc(self, metadata: DSV4Metadata) -> bool:
        return (
            metadata.core_attn_metadata.swa_out_cache_loc is None
            and self.token_to_kv_pool.request_window is None
            and self.token_to_kv_pool.swa_req_ring_size is None
        )

    def _prefill_graph_context_width(self, forward_batch: ForwardBatch) -> int:
        """One context width for the full rows' and the late-layer tail's metadata:
        the live context, unless c4/c128 compress metadata is captured at a width."""
        if not self.has_c4 and not self.has_c128:
            seq_lens_cpu = forward_batch.seq_lens_cpu
            if seq_lens_cpu is not None and len(seq_lens_cpu) > 0:
                return int(seq_lens_cpu.max().item())
        max_seq_len = forward_batch.max_seq_len_override or self.max_kv_len
        if self.low_ratios == (1, 2):
            graph_context_limit = self._prefill_graph_seq_limit()
            if graph_context_limit is not None:
                max_seq_len = min(max_seq_len, graph_context_limit)
        return max_seq_len

    def _share_bcg_low_ratio_index_buffers(self, core) -> None:
        # BCG buckets replay serially. Share only full-metadata output buffers;
        # both ratios must survive the later full-to-tail metadata transition.
        # Keep old allocations alive if capture order ever grows the capacity.
        pools = getattr(self, "_bcg_low_ratio_index_buffers", None)
        if pools is None:
            pools = self._bcg_low_ratio_index_buffers = {}
        for ratio in (1, 2):
            for kind in ("page", "raw"):
                name = f"c{ratio}_sparse_{kind}_indices"
                value = getattr(core, name)
                if value is None:
                    continue
                key = (name, value.shape[1], value.dtype, value.device)
                retained = pools.setdefault(key, [])
                if not retained or retained[0].shape[0] < value.shape[0]:
                    retained.insert(0, value)
                setattr(core, name, retained[0][: value.shape[0]])

    def _source_projection_buffers(self, num_tokens: int, ratio: int) -> dict:
        cfg = self.model_runner.model_config.hf_text_config
        heads, dim = int(cfg.index_n_heads), int(cfg.index_head_dim)
        sets = self._source_proj_bufs
        have = sets.get(ratio)
        if have is None or have[0]["q"].shape[0] < num_tokens:
            latent = self.model_runner.model_config.head_dim
            zeros = lambda *shape, dtype: torch.zeros(
                *shape, dtype=dtype, device=self.device
            )
            bufs = {
                "q": zeros(num_tokens, heads, dim, dtype=torch.bfloat16),
                "w": zeros(num_tokens, heads, dtype=torch.bfloat16),
            }
            if ratio == 1:
                bufs["kv"] = zeros(num_tokens, latent, dtype=torch.bfloat16)
            elif fused_low_ratio_compress_supported():
                # The fused compressor reads | kv | score | rows.
                bufs["kv_score"] = zeros(num_tokens, 2 * latent, dtype=torch.float32)
            else:
                bufs["kv"] = zeros(num_tokens, latent, dtype=torch.float32)
                bufs["score"] = zeros(num_tokens, latent, dtype=torch.float32)
            # Keep the previous allocations alive: captured graphs still hold them.
            sets[ratio] = [bufs] + (have or [])
        bufs = sets[ratio][0]
        return {name: buf[:num_tokens] for name, buf in bufs.items()}

    def prepare_forward_metadata_for_breakable_cuda_graph_replay(
        self,
        capture_metadata,
        forward_batch: ForwardBatch,
        *,
        static_forward_batch: Optional[ForwardBatch] = None,
    ) -> None:
        # The padded static batch still carries live seq/extend lens, so the
        # online c128 prefill plan stays batch-specific.
        metadata_batch = (
            static_forward_batch if static_forward_batch is not None else forward_batch
        )
        max_seq_len = self._prefill_graph_context_width(metadata_batch)
        static_metadata = self._build_forward_metadata(
            metadata_batch,
            max_seq_len_override=max_seq_len,
            use_prefill_cuda_graph=True,
        )
        assert isinstance(capture_metadata, DSV4Metadata)
        capture_metadata.refresh_for_breakable_cuda_graph_replay_(static_metadata)
        if self._prefill_graph_translates_swa_loc(static_metadata):
            capture_metadata.core_attn_metadata.swa_out_cache_loc.copy_(
                self.token_to_kv_pool.translate_loc_from_full_to_swa(
                    metadata_batch.out_cache_loc
                )
            )
        self.prefill_graph_replay_batch = forward_batch
        self.forward_metadata = capture_metadata
        self._activate_request_window()
        self.tail_forward_metadata = (
            self._prefill_graph_tail_metadata(metadata_batch, max_seq_len)
            if capture_metadata.prefill_graph_tail
            else None
        )

    def _prefill_graph_tail_metadata(
        self, forward_batch: ForwardBatch, max_seq_len: int
    ) -> DSV4Metadata:
        """The late layers' metadata for the prefill CUDA graph: one object per
        tail block size (shared by every captured shape of that size), refreshed
        in place like the full metadata, since the captured low-ratio
        compressors and indexers read its tensors by address."""
        fresh = self._build_late_layer_tail_metadata(
            forward_batch, for_prefill_graph=True, max_seq_len_override=max_seq_len
        )
        rows = self._prefill_graph_tail_block_rows(forward_batch)
        held = self._bcg_tail_metadata.get(rows)
        if held is None:
            self._bcg_tail_metadata[rows] = fresh
            return fresh
        held.refresh_for_breakable_cuda_graph_replay_(fresh)
        held.core_attn_metadata.swa_out_cache_loc = (
            fresh.core_attn_metadata.swa_out_cache_loc
        )
        held.late_layer_tail = fresh.late_layer_tail
        return held

    def init_cuda_graph_state(self, max_bs: int, max_num_tokens: int) -> None:
        self.cuda_graph_metadata_of_bucket_and_bs: Dict[
            _GraphBucket,
            Dict[
                int,
                Union[
                    DSV4Metadata,
                    DSV4RawDecodeMetadata,
                    DSV4RawVerifyMetadata,
                ],
            ],
        ] = {bucket: {} for bucket in _GraphBucket}
        self.draft_extend_num_tokens_per_req = (
            max_num_tokens // max_bs if max_bs > 0 else 1
        )
        if self.is_draft_runner:
            # Draft-extend SWA write-target buffer; bound as a [:num_tokens]
            # view and refilled outside the graph each step.
            self.cuda_graph_swa_out_cache_loc = torch.zeros(
                max_num_tokens, dtype=torch.int32, device=self.device
            )
        # Verify metadata never extracts the mask. No skip_prefill notion here.
        self._verify_mask = maybe_create_verify_mask(
            is_draft_runner=self.is_draft_runner,
            skip_prefill=False,
            max_bs=max_bs,
            max_kv_len=self.max_kv_len,
            num_draft_tokens=self.speculative_num_draft_tokens,
            device=self.device,
            is_read=False,
        )

    @property
    def verify_mask(self) -> Optional[VerifyMask]:
        return self._verify_mask

    def replay_cuda_graph_metadata_from(
        self,
        bs: int,
        temp_metadata: Union[
            DSV4Metadata,
            DSV4RawVerifyMetadata,
            DSV4RawDecodeMetadata,
        ],
        bucket: _GraphBucket,
    ) -> None:
        bucket_metadata = self.cuda_graph_metadata_of_bucket_and_bs[bucket]
        chosen_metadata = bucket_metadata.get(bs)
        if chosen_metadata is None:
            bucket_metadata[bs] = temp_metadata
            self.forward_metadata = temp_metadata
            return
        chosen_metadata.copy_(temp_metadata)
        self.forward_metadata = chosen_metadata

    def get_cuda_graph_seq_len_fill_value(self):
        return 1

    def on_after_cuda_graph_warmup(self):
        metadata = self.forward_metadata
        if isinstance(metadata, DSV4Metadata):
            metadata.decode_gathered_freqs_cache = None
        if isinstance(metadata, DSV4Metadata) and isinstance(
            metadata.core_attn_metadata, DSV4AttnMetadata
        ):
            core = metadata.core_attn_metadata
            core.c0_flashmla_metadata = _create_flashmla_metadata()
            if core.has_c4:
                core.c4_flashmla_metadata = _create_flashmla_metadata()
            if core.has_c128:
                core.c128_flashmla_metadata = _create_flashmla_metadata()
            if 1 in core.low_ratios:
                core.c1_flashmla_metadata = _create_flashmla_metadata()
            if 2 in core.low_ratios:
                core.c2_flashmla_metadata = _create_flashmla_metadata()

        # Warmup upgraded raw->full on the host; restore raw so capture
        # re-runs the upgrade inside the graph.
        current_raw = getattr(self, "_current_capture_raw", None)
        if current_raw is not None:
            self.forward_metadata = current_raw

    # ---- DeepSeek V4.1 ratio 1/2 compressor and indexer, torch bring-up path ----

    def forward_low_ratio_sources(
        self,
        *,
        layer,
        x,
        q_lora,
        positions,
        forward_batch: ForwardBatch,
        run_compressor: bool = True,
        run_indexer: bool = True,
        index_q: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
        cp_projected: Optional[Tuple[Optional[torch.Tensor], ...]] = None,
        row_slice: Optional[Tuple[int, int, int]] = None,
        index_streams: Optional[Tuple[torch.cuda.Stream, torch.cuda.Stream]] = None,
    ) -> None:
        """Runs on every ratio 1/2 layer before its attention. ``index_q`` holds the
        decode indexer's projected queries for the rows of
        `low_ratio_decode_index_positions`. ``cp_projected``: the compressor
        projections of every CP row in global token order, when the caller gathered
        them (see cp_low_ratio_compressor_runs). ``row_slice``, as in forward():
        this rank attends rows [start, end) of the num_rows-row decode / verify
        batch, so the index top-k is selected for its real rows only; the compressor
        writes every row's KV either way. For unsliced SM90 decode, index_streams
        holds the stream that produced x/q_lora/positions and the stream for local
        index projections. The scorer runs here."""
        if forward_batch.forward_mode.is_idle():
            return
        if forward_batch.encoder_swa_replay:
            run_compressor = False
        if layer.layer_id == self.tail_source_kv_layer_id:
            run_compressor = False
        meta = self.forward_metadata
        if dsa_use_prefill_cp(forward_batch) and forward_batch.forward_mode.is_extend():
            self._forward_low_ratio_sources_cp(
                layer=layer,
                x=x,
                q_lora=q_lora,
                positions=positions,
                forward_batch=forward_batch,
                run_compressor=run_compressor,
                run_indexer=run_indexer,
                cp_projected=cp_projected,
            )
            return
        assert cp_projected is None
        hoisted_req = getattr(meta, "low_ratio_req_indices", None)
        hoisted_pos = getattr(meta, "low_ratio_pos_i64", None)
        if hoisted_pos is None:
            req = token_req_indices(forward_batch, num_tokens=positions.shape[0])
            pos = positions
        else:
            # The hoisted rows list the live rows first. DP attention pads an eager
            # extend past them; an eager break in the late-layer tail sees fewer, and
            # there extend_seq_lens still spans the whole extend.
            n = min(hoisted_pos.shape[0], positions.shape[0])
            if n < positions.shape[0]:
                x, positions = _first_rows(x, n), positions[:n]
                if q_lora is not None:
                    q_lora = _first_rows(q_lora, n)
            req, pos = hoisted_req[:n], hoisted_pos[:n]
        if (
            forward_batch.forward_mode.is_extend()
            and self._low_ratio_in_prefill_graph()
        ):
            bufs = self._source_projection_buffers(x.shape[0], layer.compress_ratio)
            captured_index = (
                run_indexer
                and layer.indexer is not None
                and layer.indexer.uses_candidates
            )
            _bcg_low_ratio_source_projections(
                layer, x, q_lora, pos, bufs, run_compressor, captured_index
            )
            if run_compressor and layer.compressor is not None:
                if (
                    layer.compressor.use_fused_gate
                    and meta.low_ratio_write_rows is None
                ):
                    self._low_ratio_compress_fused(
                        layer,
                        x,
                        req,
                        pos,
                        projected=bufs["kv_score"],
                        extend_offsets=meta.low_ratio_extend_offsets.unbind(),
                    )
                else:
                    self._low_ratio_compress_torch(
                        layer,
                        x,
                        req,
                        pos,
                        projected=(
                            None
                            if meta.low_ratio_write_rows is not None
                            else (bufs["kv"], bufs.get("score"))
                        ),
                        write_rows=meta.low_ratio_write_rows,
                    )
            if run_indexer and layer.indexer is not None:
                if captured_index:
                    # Captured: sparse scores of the published blocks only, so
                    # nothing here depends on the context length.
                    self._low_ratio_index_topk_captured(layer, bufs["q"], bufs["w"])
                else:
                    # Eager break: dense scoring over the live context; the
                    # candidate source writes its block table for the consumers.
                    if not layer.indexer.is_candidate_source:
                        _bcg_prefill_graph_full_topk(layer, x, q_lora, pos, None)
                    else:
                        candidates = self.prefill_candidates
                        rows = x.shape[0]
                        table = candidates.prefill_graph_table(layer.layer_id, rows)
                        # A capture records the table it is given; the warmup
                        # before it allocates one.
                        assert (
                            table is not None or _current_capture_var.get() is None
                        ), "candidate table not allocated before capture"
                        _bcg_prefill_graph_full_topk(layer, x, q_lora, pos, table)
                        if table is None:  # first run: the break allocated the buffers
                            table = candidates.prefill_graph_table(layer.layer_id, rows)
                        self.forward_metadata.candidate_metadata = (
                            candidates.bind_prefill_graph_table(table)
                        )
            return
        if run_compressor and layer.compressor is not None:
            self._low_ratio_compress(layer, x, req, pos, forward_batch)
        if run_indexer and layer.indexer is not None:
            if index_streams is not None:
                assert row_slice is None
                self._low_ratio_index_topk(
                    layer,
                    x,
                    q_lora,
                    req,
                    pos,
                    forward_batch,
                    index_q=index_q,
                    index_streams=index_streams,
                )
            elif row_slice is None:
                self._low_ratio_index_topk(
                    layer, x, q_lora, req, pos, forward_batch, index_q=index_q
                )
            else:
                # DeepGEMM's decode (SM100) plans the whole batch; the others are per row.
                assert not self.full_topk_indexer.use_deep_gemm_decode
                start, end, num_rows = row_slice
                assert x.shape[0] == num_rows, f"{x.shape=} {row_slice=}"
                # Pad rows take dummy indices in forward(); a slice may be empty.
                rows = slice(min(start, num_rows), min(end, num_rows))
                self._low_ratio_index_topk(
                    layer,
                    x[rows],
                    q_lora[rows],
                    req[rows],
                    pos[rows],
                    forward_batch,
                    row_offset=rows.start,
                )

    def low_ratio_decode_index_positions(
        self, *, layer, positions: torch.Tensor, forward_batch: ForwardBatch
    ) -> Optional[torch.Tensor]:
        """The positions this decode or verify step's layer indexer scores, when it
        scores through `get_deep_gemm_decode_data` and so takes its queries projected
        ahead (`index_q` of `forward_low_ratio_sources`); None otherwise."""
        mode = forward_batch.forward_mode
        if layer.indexer is None or not (mode.is_decode() or mode.is_target_verify()):
            return None
        from sglang.srt.model_executor.runner_utils.capture_mode import (
            skip_candidate_filtering,
            skip_low_ratio_indexer,
        )

        if skip_low_ratio_indexer(layer.compress_ratio):
            return None
        uses_candidates = not skip_candidate_filtering() and (
            layer.indexer.is_candidate_source or layer.indexer.uses_candidates
        )
        if uses_candidates:
            if not isinstance(self.decode_candidates, SparseTableBackend):
                return None
        elif not self.full_topk_indexer.use_deep_gemm_decode:
            return None
        hoisted_pos = getattr(self.forward_metadata, "low_ratio_pos_i64", None)
        if hoisted_pos is None:
            return positions
        # Mirrors forward_low_ratio_sources, which keeps the first n rows.
        if hoisted_pos.shape[0] < positions.shape[0]:
            return None
        return hoisted_pos[: positions.shape[0]]

    def cp_low_ratio_compressor_runs(self, layer, forward_batch: ForwardBatch) -> bool:
        """Whether forward_low_ratio_sources runs ``layer``'s compressor on the CP
        path, over the projections of every CP row."""
        return (
            layer.compressor is not None
            and not forward_batch.forward_mode.is_idle()
            and not forward_batch.encoder_swa_replay
            and layer.layer_id != self.tail_source_kv_layer_id
            and dsa_use_prefill_cp(forward_batch)
            and forward_batch.forward_mode.is_extend()
        )

    def _cp_fused_c2_offsets(
        self, layer, forward_batch, *, total: int, tail, req, pos
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        """The int32 ``(first row, row count)`` of every request in the CP
        compressor's global row block, or None when the fused ratio-2 extend kernel
        cannot drive those rows and the torch path must run unchanged.

        The block is the whole prompt in global token order, so request ``i`` owns
        rows ``[extend_start_loc[i], + extend_seq_lens[i])`` with consecutive
        positions -- the pairing ``c2_prefill_norm_rope_store`` performs and the
        last ``ring_size`` rows it parks. Every other precondition is checked here
        so the fallback stays exact: the env gate, ratio 2, the fused
        ``| kv | score |`` weight layout, no row selection (a late-layer tail or a
        merged recovery extend compacts or re-indexes the core rows), the metadata
        dtypes and lengths the kernel's TensorMatcher requires, an fp32 no-overlap
        state ring, and eager execution (the gathers this feeds already bail out of
        a capture).
        """
        if (
            not _cp_fused_c2_on()
            or tail is not None
            or layer.compress_ratio != 2
            or layer.compressor is None
            or not layer.compressor.use_fused_gate
        ):
            return None
        meta = getattr(self, "forward_metadata", None)
        core = getattr(meta, "core_metadata", None) if meta is not None else None
        start_loc = forward_batch.extend_start_loc
        lens_cpu = _as_int_list(forward_batch.extend_seq_lens_cpu)
        capturing = (
            torch.cuda.is_initialized() and torch.cuda.is_current_stream_capturing()
        )
        assert not capturing, "CP fused C2 must stay out of CUDA graph capture"
        if not (
            core is not None
            and getattr(meta, "low_ratio_write_rows", None) is None
            and forward_batch.forward_mode.is_extend_without_speculative()
            and start_loc is not None
            and forward_batch.extend_seq_lens is not None
            and lens_cpu is not None
            # DP padding extends extend_seq_lens past extend_start_loc, whose
            # length is the request count; those rows belong to no request.
            and len(lens_cpu) == start_loc.shape[0]
            and sum(lens_cpu) == total
            and core.raw_out_loc is not None
            and core.c2_out_loc is not None
            and core.raw_out_loc.shape[0] >= total
            and core.c2_out_loc.shape[0] >= total
            and req.dtype is torch.int64
            and pos.dtype in (torch.int32, torch.int64)
            and req.shape[0] == total
            and pos.shape[0] == total
        ):
            return None
        state = self.token_to_kv_pool.get_attention_compress_states(layer.layer_id)
        ring = state.kv_score_buffer.kv_score
        head_dim = layer.compressor.norm.weight.shape[0]
        # The kernel reads the ring as [-1, 2 * head_dim] fp32; an overlap ring or
        # a narrower state dtype is a different layout.
        if ring.dtype is not torch.float32 or ring.shape[-1] != 2 * head_dim:
            return None
        return (
            start_loc.to(torch.int32),
            forward_batch.extend_seq_lens[: start_loc.shape[0]].to(torch.int32),
        )

    def _forward_low_ratio_sources_cp(
        self,
        *,
        layer,
        x,
        q_lora,
        positions,
        forward_batch,
        run_compressor,
        run_indexer,
        cp_projected=None,
    ) -> None:
        # Every rank writes the whole prompt's compressed state, scoring its own rows.
        cp_meta = forward_batch.attn_cp_metadata
        total = int(cp_meta.total_seq_lens)
        tail = self.forward_metadata.late_layer_tail
        if tail is not None:
            q_lens_cpu = tail.local_lens_cpu
            req_global, pos_global = tail.req_global, tail.pos_global
        else:
            extend_lens_cpu = _as_int_list(forward_batch.extend_seq_lens_cpu)
            # BCG gathers the capture bucket; compressed state belongs to live rows.
            total = sum(extend_lens_cpu)
            hoisted = _cp_low_ratio_rows(forward_batch, total, extend_lens_cpu)
            if hoisted is not None:
                q_lens_cpu, req_global, pos_global = hoisted
            else:
                q_lens_cpu = interleave_rows_per_request(
                    extend_lens_cpu,
                    get_parallel().attn_cp_rank,
                    get_parallel().attn_cp_size,
                )
                req_global = token_req_indices(forward_batch, num_tokens=total)
                pos_global = forward_batch.positions[:total].to(torch.int64)
        num_local = sum(q_lens_cpu)
        assert cp_projected is None or (run_compressor and layer.compressor is not None)
        run_c = run_compressor and layer.compressor is not None
        write_rows = getattr(self.forward_metadata, "low_ratio_write_rows", None)
        # The fused ratio-2 extend kernel over this global row block, behind
        # SGLANG_DSV4_CP_FUSED_C2; None keeps the torch bring-up path exactly.
        fused_offsets = (
            self._cp_fused_c2_offsets(
                layer,
                forward_batch,
                total=total,
                tail=tail,
                req=req_global,
                pos=pos_global,
            )
            if run_c
            else None
        )
        if cp_projected is not None:
            if getattr(cp_projected, "is_cp_c2_local_prepared", False):
                self._low_ratio_compress_cp_local_epilogue(
                    layer,
                    cp_projected,
                    pos_global,
                    num_rows=total,
                )
            else:
                fused = (
                    _cp_fused_kv_score(cp_projected, total)
                    if fused_offsets is not None
                    else None
                )
                if fused is not None:
                    self._low_ratio_compress_fused(
                        layer,
                        None,
                        req_global,
                        pos_global,
                        projected=fused,
                        extend_offsets=fused_offsets,
                        num_rows=total,
                    )
                else:
                    self._low_ratio_compress_torch(
                        layer,
                        None,
                        req_global,
                        pos_global,
                        projected=cp_projected,
                        write_rows=write_rows,
                    )
        elif run_c and self.cp_compressor_projects_local_rows:
            stream = torch.cuda.current_stream()
            if fused_offsets is not None:
                # One gather of the | kv | score | row the kernel reads, in place
                # of one gather per half and the torch pairing that followed.
                self._low_ratio_compress_fused(
                    layer,
                    None,
                    req_global,
                    pos_global,
                    projected=cp_materialize_global_token_order(
                        layer.compressor.project_fused(x).contiguous(),
                        forward_batch,
                        stream,
                    )[:total],
                    extend_offsets=fused_offsets,
                    num_rows=total,
                )
            else:
                projected = tuple(
                    (
                        cp_materialize_global_token_order(
                            value.contiguous(), forward_batch, stream
                        )[:total]
                        if value is not None
                        else None
                    )
                    for value in layer.compressor.project(x)
                )
                self._low_ratio_compress_torch(
                    layer,
                    None,
                    req_global,
                    pos_global,
                    projected=projected,
                    write_rows=write_rows,
                )
        elif run_c:
            x_global = cp_materialize_global_token_order(
                x.contiguous(), forward_batch, torch.cuda.current_stream()
            )[:total]
            if fused_offsets is not None:
                self._low_ratio_compress_fused(
                    layer,
                    None,
                    req_global,
                    pos_global,
                    projected=layer.compressor.project_fused(x_global),
                    extend_offsets=fused_offsets,
                    num_rows=total,
                )
            else:
                self._low_ratio_compress_torch(
                    layer, x_global, req_global, pos_global, write_rows=write_rows
                )
        if run_indexer and layer.indexer is not None:
            # A rank's local rows are not the batch's, so no req_rows to pass.
            self._low_ratio_index_topk(
                layer,
                x[:num_local],
                q_lora[:num_local],
                None,
                positions[:num_local].to(torch.int64),
                forward_batch,
                rows_per_request=q_lens_cpu,
            )

    def _low_ratio_compress(self, layer, x, req, pos, forward_batch) -> None:
        write_rows = getattr(
            getattr(self, "forward_metadata", None), "low_ratio_write_rows", None
        )
        if write_rows is not None:
            assert forward_batch.forward_mode.is_extend_without_speculative()
            self._low_ratio_compress_torch(layer, x, req, pos, write_rows=write_rows)
            return
        if forward_batch.forward_mode.is_decode():
            self._low_ratio_compress_decode(layer, x, req, pos)
        elif self._c2_verify_pools_in_batch(layer, forward_batch):
            self._low_ratio_compress_decode(
                layer,
                x,
                req,
                pos,
                in_batch_predecessor=True,
            )
        elif (
            forward_batch.forward_mode.is_target_verify()
            and not self.is_dspark_draft
            and layer.compress_ratio in (1, 2)
            and layer.compressor.use_fused_compress
            and read_ragged_verify_mode() is not RaggedVerifyMode.COMPACT
            and self.speculative_num_draft_tokens is not None
            and self.speculative_num_draft_tokens > 1
            and x.shape[0]
            == forward_batch.batch_size * self.speculative_num_draft_tokens
        ):
            # Static verify is request-major with consecutive positions.
            self._low_ratio_compress_fused(
                layer, x, req, pos, draft_len=self.speculative_num_draft_tokens
            )
        elif (
            forward_batch.forward_mode.is_target_verify()
            and not self.is_dspark_draft
            and layer.compressor.use_fused_compress
            and forward_batch.ragged_verify_layout is not None
            and read_ragged_verify_mode() is RaggedVerifyMode.COMPACT
        ):
            layout = forward_batch.ragged_verify_layout
            self._low_ratio_compress_fused(
                layer,
                x,
                req,
                pos,
                extend_offsets=(layout.qo_indptr_device[:-1], layout.verify_lens),
            )
        elif (
            layer.compressor.use_fused_compress
            and forward_batch.forward_mode.is_extend_without_speculative()
            and forward_batch.extend_start_loc is not None
        ):
            # DP padding extends extend_seq_lens but not extend_start_loc, whose
            # length is the request count; padded rows belong to no request.
            start_loc = forward_batch.extend_start_loc
            seq_lens = forward_batch.extend_seq_lens[: start_loc.shape[0]]
            self._low_ratio_compress_fused(
                layer,
                x,
                req,
                pos,
                extend_offsets=(start_loc.to(torch.int32), seq_lens.to(torch.int32)),
            )
        else:
            self._low_ratio_compress_torch(
                layer,
                x,
                req,
                pos,
                fuse_index_store=(
                    forward_batch.forward_mode.is_target_verify()
                    and layer.compressor.use_fused_compress
                ),
            )

    def _low_ratio_in_prefill_graph(self) -> bool:
        from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.context import (
            is_in_breakable_cuda_graph,
        )
        from sglang.srt.models.deepseek_v4_replay_tail import in_replay_tail_graph

        # Decoder tail graphs run the low-ratio sources as an eager break.
        return (
            self.low_ratio_prefill_graph
            and is_in_breakable_cuda_graph()
            and not in_replay_tail_graph()
        )

    def _c2_verify_pools_in_batch(self, layer, forward_batch) -> bool:
        """Target verify through the ratio-2 decode pooling, a request's rows reading
        their predecessor from the batch; the window must stay inside the ring."""
        if not (
            self.sm90_decode
            and forward_batch.forward_mode.is_target_verify()
            and layer.compress_ratio == 2
            and not layer.compressor.use_fused_compress
            and self.speculative_num_draft_tokens is not None
        ):
            return False
        state = self.token_to_kv_pool.get_attention_compress_states(layer.layer_id)
        return 0 < self.speculative_num_draft_tokens < state.ring_size

    def _low_ratio_compress_decode(
        self, layer, x, req, pos, *, in_batch_predecessor=False
    ) -> None:
        # Projection layout and fused-write support are fixed together at load time.
        if layer.compressor.use_fused_compress:
            self._low_ratio_compress_fused(layer, x, req, pos)
            return
        if layer.compress_ratio == 1:
            core = self.forward_metadata.core_metadata
            kv, _ = layer.compressor.project(x)
            slots = torch.where(
                core.c1_out_loc >= 0, core.c1_out_loc, torch.zeros_like(core.c1_out_loc)
            )
            self._low_ratio_write_group(
                layer,
                kv,
                slots,
                pos,
                fuse_index_store=(
                    x.is_cuda
                    and torch.version.cuda is not None
                    and current_arch().is_sm_at_least(10)
                ),
            )
            return
        if not (x.is_cuda and torch.version.cuda):
            self._low_ratio_compress_torch(layer, x, req, pos)
            return

        from sglang.kernels.ops.attention.dsv4.c2_decode_pool import c2_decode_pool

        core = self.forward_metadata.core_metadata
        state = self.token_to_kv_pool.get_attention_compress_states(layer.layer_id)
        kv, score = layer.compressor.project(x)
        pooled, group_pos, slots = c2_decode_pool(
            kv,
            score,
            pos,
            core.raw_out_loc,
            core.c2_out_loc,
            req,
            state.kv_score_buffer.kv,
            state.kv_score_buffer.score,
            state.kv_score_buffer.shape[0] - 1,
            ring_size=state.ring_size,
            in_batch_predecessor=in_batch_predecessor,
        )
        self._low_ratio_write_group(
            layer,
            pooled,
            slots,
            group_pos,
            fuse_index_store=current_arch().is_sm_at_least(10),
            fuse_main_store=self.sm90_decode,
        )

    def _low_ratio_compress_fused(
        self,
        layer,
        x,
        req,
        pos,
        *,
        draft_len=1,
        extend_offsets=None,
        projected=None,
        num_rows=None,
    ) -> None:
        """Decode or target-verify; an extend batch passes ``extend_offsets``, the int32
        (first row, row count) of each request. ``projected`` is the compressor's
        projection of ``x`` when the caller already has it. ``num_rows`` takes that
        prefix of the core metadata's locations, for a caller whose rows are the
        live prefix of them (prefill CP); None takes every row, as every other
        caller's rows already are."""
        from sglang.kernels.ops.attention.dsv4.fp4_indexer_rope import (
            index_k_norm_rope_pack_store,
        )
        from sglang.kernels.ops.attention.dsv4.low_ratio_compress import (
            c1_decode_norm_rope_store,
            c2_decode_norm_rope_store,
            c2_prefill_norm_rope_store,
        )

        pool = self.token_to_kv_pool
        core = self.forward_metadata.core_metadata
        compressor = layer.compressor
        layer_id = layer.layer_id
        # Contiguous complex64 freqs_cis gives a real/imag-interleaved view without copying.
        freqs_cis = torch.view_as_real(layer.freqs_cis).flatten(-2)
        kv_cache = pool.get_extra_key_buffer(layer_id)
        page_size = pool.get_extra_key_page_size(layer_id)
        # The pool's page format: V4, or the V4.1 fp8 / fp4 layouts.
        kv_layout = (
            KVLayout.UNIFORM_FP8
            if pool.uniform_fp8
            else pool.get_extra_key_layout(layer_id)
        )
        assert kv_cache is not None
        # The kernels verify one location per row, so a caller that passes a live
        # prefix of the core rows takes the same prefix of their locations.

        def live_rows(loc):
            if num_rows is None or loc is None or loc.shape[0] == num_rows:
                return loc
            return loc[:num_rows]

        raw_out_loc = live_rows(core.raw_out_loc)

        if layer.compress_ratio == 1:
            # At ratio 1, c1_out_loc equals the int64 raw_out_loc supplied by the scheduler.
            latent = c1_decode_norm_rope_store(
                compressor.wkv(x) if projected is None else projected,
                compressor.norm.weight.data,
                pos,
                raw_out_loc,
                compressor.norm.eps,
                freqs_cis,
                kv_cache,
                page_size=page_size,
                layout=kv_layout,
            )
            out_loc = live_rows(core.c1_out_loc)
        else:
            # CompressStatePool stores each request's pending pairs in a position ring.
            # KVAndScore rows use | kv | score |, addressed as req * ring_size + pos % ring_size.
            state = pool.get_attention_compress_states(layer_id)
            args = (
                compressor.project_fused(x) if projected is None else projected,
                state.kv_score_buffer.kv_score,
                compressor.norm.weight.data,
                pos,
                req,
                raw_out_loc,
                compressor.norm.eps,
                freqs_cis,
                kv_cache,
            )
            if extend_offsets is None:
                latent = c2_decode_norm_rope_store(
                    *args,
                    page_size=page_size,
                    ring_size=state.ring_size,
                    draft_len=draft_len,
                    layout=kv_layout,
                )
            else:
                latent = c2_prefill_norm_rope_store(
                    *args,
                    *extend_offsets,
                    page_size=page_size,
                    ring_size=state.ring_size,
                    layout=kv_layout,
                )
            out_loc = live_rows(core.c2_out_loc)

        indexer = layer.indexer
        if indexer is not None and indexer.owns_k:
            # out_loc is -1 for an incomplete group and 0 for padding;
            # the kernel suppresses both stores.
            assert out_loc is not None
            if pool.low_ratio_index_k_is_split(layer_id):
                # ROCm keeps the index-K payload and scales in two buffers
                from sglang.srt.layers.attention.dsv4.low_ratio_backend_hip import (
                    store_index_k_split,
                )

                return store_index_k_split(
                    pool, layer, indexer, latent, freqs_cis, pos, out_loc, layer_id
                )
            index_k_norm_rope_pack_store(
                indexer.forward_wk(latent),
                indexer.k_norm.weight.data,
                indexer.k_norm.eps,
                freqs_cis,
                pos,
                out_loc,
                pool.get_index_k_with_scale_buffer(layer_id),
                ratio=layer.compress_ratio,
            )

    def prepare_cp_c2_local_compress(
        self, layer, forward_batch, *, total: int
    ) -> Optional[
        Tuple[
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            Tuple[torch.Tensor, torch.Tensor],
            int,
            torch.Tensor,
        ]
    ]:
        """Validate all ``_cp_fused_c2_offsets`` preconditions and return the global
        metadata and state ring needed by ``start_cp_compressor_gather``'s Phase-1
        local/neighbor BF16 pair-pooling."""
        meta = getattr(self, "forward_metadata", None)
        if (
            meta is None
            or meta.late_layer_tail is not None
            or layer.compress_ratio != 2
            or layer.compressor is None
            or getattr(layer, "rope_head_dim", None) != 64
            or tuple(layer.compressor.norm.weight.shape) != (512,)
        ):
            return None
        extend_lens_cpu = _as_int_list(forward_batch.extend_seq_lens_cpu)
        if extend_lens_cpu is None or sum(extend_lens_cpu) != total:
            return None
        hoisted = _cp_low_ratio_rows(forward_batch, total, extend_lens_cpu)
        if hoisted is not None:
            _, req_global, pos_global = hoisted
        else:
            req_global = token_req_indices(forward_batch, num_tokens=total)
            pos_global = forward_batch.positions[:total].to(torch.int64)
        fused_offsets = self._cp_fused_c2_offsets(
            layer,
            forward_batch,
            total=total,
            tail=None,
            req=req_global,
            pos=pos_global,
        )
        if fused_offsets is None:
            return None
        state = self.token_to_kv_pool.get_attention_compress_states(layer.layer_id)
        raw_out_loc = meta.core_metadata.raw_out_loc[:total]
        return (
            req_global,
            pos_global,
            raw_out_loc,
            fused_offsets,
            state.ring_size,
            state.kv_score_buffer.kv_score,
        )

    def _low_ratio_compress_cp_local_epilogue(
        self,
        layer,
        cp_projected,
        pos: torch.Tensor,
        *,
        num_rows: Optional[int] = None,
    ) -> None:
        """Phase-2 epilogue for ``SGLANG_OPT_DSV41_CP_C2_LOCAL_COMPRESS``: RMSNorm,
        pre-RoPE latent, RoPE + PagedKV store over the ``G`` completed C2 groups,
        followed by the index-K ``wk`` + FP4 pack store."""
        from sglang.kernels.ops.attention.dsv4.fp4_indexer_rope import (
            index_k_norm_rope_pack_store,
        )
        from sglang.kernels.ops.attention.dsv4.low_ratio_compress import (
            c2_cp_epilogue_norm_rope_store,
        )

        pool = self.token_to_kv_pool
        core = self.forward_metadata.core_metadata
        compressor = layer.compressor
        layer_id = layer.layer_id
        freqs_cis = torch.view_as_real(layer.freqs_cis).flatten(-2)
        kv_cache = pool.get_extra_key_buffer(layer_id)
        page_size = pool.get_extra_key_page_size(layer_id)
        kv_layout = (
            KVLayout.UNIFORM_FP8
            if pool.uniform_fp8
            else pool.get_extra_key_layout(layer_id)
        )
        assert kv_cache is not None

        def live_rows(loc):
            if num_rows is None or loc is None or loc.shape[0] == num_rows:
                return loc
            return loc[:num_rows]

        raw_out_loc = live_rows(core.raw_out_loc)
        out_loc = live_rows(core.c2_out_loc)
        compact_wk = (
            os.environ.get("SGLANG_OPT_DSV41_C2_COMPACT_WK", "0").strip().lower()
            in ("1", "true", "yes", "on")
            and not pool.low_ratio_index_k_is_split(layer_id)
        )
        latent = c2_cp_epilogue_norm_rope_store(
            cp_projected.gathered_bf16,
            compressor.norm.weight.data,
            pos,
            raw_out_loc,
            cp_projected.group_rows,
            compressor.norm.eps,
            freqs_cis,
            kv_cache,
            slot_groups=cp_projected.slot_groups,
            cp_size=cp_projected.cp_size,
            page_size=page_size,
            layout=kv_layout,
            compact_output=compact_wk,
        )

        indexer = layer.indexer
        if indexer is not None and indexer.owns_k:
            assert out_loc is not None
            if pool.low_ratio_index_k_is_split(layer_id):
                from sglang.srt.layers.attention.dsv4.low_ratio_backend_hip import (
                    store_index_k_split,
                )

                return store_index_k_split(
                    pool, layer, indexer, latent, freqs_cis, pos, out_loc, layer_id
                )
            if compact_wk:
                idx = cp_projected.group_rows.to(torch.int64)
                pos_wk = pos.index_select(0, idx)
                out_loc_wk = out_loc.index_select(0, idx)
            else:
                pos_wk = pos
                out_loc_wk = out_loc
            index_k_norm_rope_pack_store(
                indexer.forward_wk(latent),
                indexer.k_norm.weight.data,
                indexer.k_norm.eps,
                freqs_cis,
                pos_wk,
                out_loc_wk,
                pool.get_index_k_with_scale_buffer(layer_id),
                ratio=layer.compress_ratio,
            )

    def _low_ratio_compress_torch(
        self,
        layer,
        x,
        req,
        pos,
        projected=None,
        *,
        fuse_index_store=False,
        write_rows=None,
    ) -> None:
        """Compress only writable rows, before touching any shared history.

        ``write_rows`` is an ordered index tensor in the same row coordinates
        as the current core metadata and projections (global rows under CP).
        A merged recovery/extend must exclude recovery rows here, not just mask
        final stores: pair-partner lookup also publishes compressor state.
        Tail callers must remap the selection when they compact the core rows.
        """
        core = self.forward_metadata.core_metadata
        num_tokens = pos.shape[0]
        if not num_tokens or (write_rows is not None and write_rows.numel() == 0):
            return
        kv, score = projected if projected is not None else layer.compressor.project(x)
        out_loc = (core.c1_out_loc if layer.compress_ratio == 1 else core.c2_out_loc)[
            :num_tokens
        ]
        raw_out_loc = (
            core.raw_out_loc[:num_tokens] if layer.compress_ratio != 1 else None
        )
        if write_rows is not None:
            # Index-based selection has a host-known output shape; unlike a
            # boolean GPU mask it needs no nonzero/readback synchronization.
            kv = kv.index_select(0, write_rows)
            score = score.index_select(0, write_rows) if score is not None else None
            req = req.index_select(0, write_rows)
            pos = pos.index_select(0, write_rows)
            out_loc = out_loc.index_select(0, write_rows)
            if raw_out_loc is not None:
                raw_out_loc = raw_out_loc.index_select(0, write_rows)
        if layer.compress_ratio == 1:
            self._low_ratio_write_group(
                layer,
                kv,
                out_loc,
                pos,
                fuse_index_store=fuse_index_store,
            )
            return

        partner_kv, partner_score = self._low_ratio_pair_partners(
            layer_id=layer.layer_id,
            kv=kv,
            score=score,
            req=req,
            pos=pos,
            pad=raw_out_loc == 0,
        )
        pooled = layer.compressor.pool_pairs(
            torch.stack([partner_kv, kv], dim=1),
            torch.stack([partner_score, score], dim=1),
        )
        group_pos = torch.where(pos % 2 == 1, pos - 1, pos)
        slots = torch.where(out_loc >= 0, out_loc, torch.zeros_like(out_loc))
        self._low_ratio_write_group(
            layer, pooled, slots, group_pos, fuse_index_store=fuse_index_store
        )

    def _low_ratio_pair_partners(
        self, *, layer_id, kv, score, req, pos, pad
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        state = self.token_to_kv_pool.get_attention_compress_states(layer_id)
        ring = state.ring_size
        num_tokens = pos.shape[0]
        if not num_tokens:
            return kv, score

        read_pos = (pos - 1).masked_fill(pad, -1)
        carried = state.get_state_by_state_loc(
            state.translate_from_req_position_to_state_loc(req, read_pos)
        )
        in_batch = torch.zeros_like(pad)
        in_batch[1:] = (
            (req[1:] == req[:-1]) & (pos[1:] == pos[:-1] + 1) & ~pad[1:] & ~pad[:-1]
        )
        partner_kv = torch.where(in_batch[:, None], torch.roll(kv, 1, 0), carried.kv)
        partner_score = torch.where(
            in_batch[:, None], torch.roll(score, 1, 0), carried.score
        )

        # All reads above precede every write, and keeping only a request's last
        # ring_size rows leaves each write a distinct live slot, even when a
        # prefill chunk is longer than the ring.
        keep = ~pad
        if num_tokens > ring:
            keep[:-ring] &= (req[:-ring] != req[ring:]) | pad[ring:]
        write_pos = pos.masked_fill(~keep, -1)
        state.set_state_by_state_loc(
            state.translate_from_req_position_to_state_loc(req, write_pos),
            KVAndScore.from_kv_score(kv=kv, score=score),
        )
        return partner_kv, partner_score

    def _low_ratio_write_group(
        self,
        layer,
        pooled,
        slots,
        group_pos,
        *,
        fuse_index_store=False,
        fuse_main_store=False,
    ) -> None:
        pool = self.token_to_kv_pool
        main_stored = (
            self._c2_epilogue_store(layer, pooled, slots, group_pos)
            if fuse_main_store
            else None
        )
        if main_stored is None:
            latent = layer.compressor.finish(pooled)
            freqs = layer.freqs_cis[group_pos]
        else:
            latent, freqs = main_stored
        # Index keys come from the pre-RoPE latent, so publish them first. Stored
        # as fp4 (per-32 ue8m0, no hadamard), matching the reference indexer.
        if layer.indexer is not None and layer.indexer.owns_k:
            if (
                fuse_index_store
                and latent.is_cuda
                and torch.version.cuda is not None
                and latent.dtype == torch.bfloat16
                and layer.indexer.index_head_dim == 128
            ):
                from sglang.kernels.ops.attention.dsv4.fp4_indexer import (
                    index_k_rope_pack,
                )

                indexer = layer.indexer
                k = indexer.k_norm(indexer.forward_wk(latent))
                index_k_rope_pack(
                    k,
                    freqs,
                    indexer.rope_head_dim,
                    cache=pool.get_index_k_with_scale_buffer(layer.layer_id),
                    loc=slots,
                )
            else:
                pool.set_index_k_fp4(
                    layer_id=layer.layer_id,
                    loc=slots,
                    cache_k=layer.indexer.index_keys(latent, freqs),
                )
        if main_stored is not None:
            return
        if pool.get_extra_key_layout(layer.layer_id).is_fp4:
            # The fp4 cache stores e2m1 codes: the kernel rotates the tail and
            # rounds once, with no fake quantization in between.
            pool.set_extra_key_buffer_fused(
                layer_id=layer.layer_id, loc=slots, cache_k=latent, freqs_cis=freqs
            )
            return
        # The fp8 FlashMLA caches requantize the FP4/E4M3 latent into their layout.
        latent = _rope_fq4(latent, freqs, layer.rope_head_dim, compressed_kv=True)
        pool.set_extra_key_buffer_fused(
            layer_id=layer.layer_id, loc=slots, cache_k=latent
        )

    def _c2_epilogue_store(
        self, layer, pooled, slots, group_pos
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        """The ratio-2 latent's RMSNorm, RoPE, fake FP4 and V4 FlashMLA store in one
        launch, bitwise the unfused write; (pre-RoPE latent, freqs), or None."""
        pool = self.token_to_kv_pool
        if (
            layer.compress_ratio != 2
            or layer.rope_head_dim != 64
            or pool.get_extra_key_layout(layer.layer_id) is not KVLayout.V4
        ):
            return None
        from sglang.kernels.ops.attention.dsv4.c2_epilogue_sm90 import (
            c2_epilogue_sm90,
            can_use_c2_epilogue,
        )

        cache = pool.get_extra_key_buffer(layer.layer_id)
        page_size = pool.get_extra_key_page_size(layer.layer_id)
        weight = layer.compressor.norm.weight
        if not can_use_c2_epilogue(
            pooled, weight, layer.freqs_cis, slots, group_pos, cache, page_size
        ):
            return None
        return c2_epilogue_sm90(
            pooled,
            weight,
            layer.compressor.norm.eps,
            layer.freqs_cis,
            slots,
            group_pos,
            cache,
            page_size,
        )

    def _low_ratio_index_topk(
        self,
        layer,
        x,
        q_lora,
        req,
        pos,
        forward_batch,
        *,
        rows_per_request=None,  # NOTE: only used in CP
        index_q=None,
        row_offset: Optional[int] = None,
        index_streams=None,
    ) -> None:
        """``row_offset``: the rows are rows [row_offset, row_offset + len) of a
        decode / verify batch, and only those rows of the top-k are written."""
        is_source = layer.indexer.is_candidate_source
        is_consumer = layer.indexer.uses_candidates
        ratio = layer.compress_ratio
        published = self.forward_metadata.candidate_metadata
        mode = forward_batch.forward_mode
        if mode.is_decode() or mode.is_target_verify():
            from sglang.srt.model_executor.runner_utils.capture_mode import (
                skip_candidate_filtering,
                skip_low_ratio_indexer,
            )

            if skip_low_ratio_indexer(ratio):
                return
            if skip_candidate_filtering():
                is_source = is_consumer = False

            inputs = self._make_low_ratio_decode_indexer_inputs(
                layer, x, q_lora, req, pos, mode, row_offset, index_q=index_q
            )
            if index_streams is not None:
                inputs = inputs.project_on_stream(*index_streams)
            if is_source:
                published = self.decode_candidates.publish_decode(inputs)
                self._publish_candidate_metadata(published)
            elif is_consumer:
                self.decode_candidates.consume_decode(inputs, published)
            else:
                self.full_topk_indexer.topk_decode(inputs)
        else:
            assert row_offset is None, "row-sliced top-k is decode / verify only"
            inputs = self._make_low_ratio_prefill_indexer_inputs(
                layer,
                x,
                q_lora,
                req,
                pos,
                forward_batch,
                rows_per_request,
                allow_row_shard=rows_per_request is None,
            )
            if is_source:
                published = self.prefill_candidates.publish_prefill(inputs)
                self._publish_candidate_metadata(published)
            elif is_consumer:
                self.prefill_candidates.consume_prefill(inputs, published)
            else:
                self.full_topk_indexer.topk_prefill(inputs)
            if inputs.out_raw_indices is not None:
                _bump_sparse_raw_indices_version(
                    self.forward_metadata.core_metadata, ratio
                )

    def _low_ratio_index_topk_captured(self, layer, projected_q, projected_w) -> None:
        ratio = layer.compress_ratio
        indexer = layer.indexer
        core = self.forward_metadata.core_metadata
        inputs = CapturedPrefillInputs(
            indexer=indexer,
            layer_id=layer.layer_id,
            q=projected_q,
            weights=projected_w,
            index_page_size=self.token_to_kv_pool.get_index_k_page_size(ratio),
            out_page_indices=core.sparse_page_indices(ratio),
            out_raw_indices=core.sparse_raw_indices(ratio),
        )
        # At any width: the consumer scores only the blocks the source published.
        self.prefill_candidates.consume_prefill_captured(
            inputs, self.forward_metadata.candidate_metadata
        )
        if inputs.out_raw_indices is not None:
            _bump_sparse_raw_indices_version(core, ratio)

    def _make_low_ratio_decode_indexer_inputs(
        self, layer, x, q_lora, req, pos, mode, row_offset=None, index_q=None
    ):
        ratio = layer.compress_ratio
        metadata = (
            self.forward_metadata.c1_indexer_metadata
            if ratio == 1
            else self.forward_metadata.c2_indexer_metadata
        )
        assert metadata is not None, f"no decode indexer metadata for {ratio = }"
        out_page_indices = self.forward_metadata.core_metadata.sparse_page_indices(
            ratio
        )
        if row_offset is not None:
            # A view: the selection lands in the batch rows it was made for.
            out_page_indices = out_page_indices[row_offset : row_offset + x.shape[0]]
            assert (
                out_page_indices.shape[0] == x.shape[0]
            ), f"{row_offset=} {x.shape[0]=} past the top-k buffer"
        gathered_freqs_cache = None
        if envs.SGLANG_OPT_DSV41_INDEXER_PRESCORE_HOIST.get():
            gathered_freqs_cache = getattr(
                self.forward_metadata, "decode_gathered_freqs_cache", None
            )
            if gathered_freqs_cache is None:
                gathered_freqs_cache = {}
                if hasattr(self.forward_metadata, "decode_gathered_freqs_cache"):
                    self.forward_metadata.decode_gathered_freqs_cache = (
                        gathered_freqs_cache
                    )
        return DecodeInputs(
            indexer=layer.indexer,
            layer_id=layer.layer_id,
            compress_ratio=ratio,
            freqs_cis=layer.freqs_cis,
            x=x,
            q_lora=q_lora,
            positions=pos,
            req_rows=req,
            paged_metadata=metadata,
            is_verify=mode.is_target_verify(),
            out_page_indices=out_page_indices,
            index_q=index_q,
            row_offset=row_offset,
            gathered_freqs_cache=gathered_freqs_cache,
        )

    def _make_low_ratio_prefill_indexer_inputs(
        self,
        layer,
        x,
        q_lora,
        req,
        pos,
        forward_batch,
        rows_per_request,
        *,
        allow_row_shard: bool = False,
    ) -> PrefillInputs:
        core = self.forward_metadata.core_metadata
        tail = self.forward_metadata.late_layer_tail
        # Only the eager caller opts in. Graph breaks also have replicated rows,
        # but must not introduce these collectives into the prefill graph path.
        row_shard = (
            self._indexer_row_shard(layer, num_rows=x.shape[0])
            if allow_row_shard
            else None
        )
        if rows_per_request is not None:
            rows_per_request_device = async_h2d(
                rows_per_request, dtype=torch.int32, device=x.device
            )
        elif tail is not None:
            rows_per_request = tail.extend_seq_lens_cpu
            rows_per_request_device = tail.extend_seq_lens
        else:
            rows_per_request = _as_int_list(forward_batch.extend_seq_lens_cpu)
            rows_per_request_device = forward_batch.extend_seq_lens
        seq_lens_cpu = _as_int_list(forward_batch.seq_lens_cpu)
        k_slots = self.forward_metadata.low_ratio_k_slots
        if k_slots is not None:
            k_slots = k_slots[layer.compress_ratio]
        else:
            # Only a non-speculative extend's metadata carries a snapshot.
            k_slots = prefill_k_slots(
                req_to_token=self.req_to_token,
                req_pool_indices=forward_batch.req_pool_indices,
                seq_lens_cpu=seq_lens_cpu,
                ratio=layer.compress_ratio,
            )
        return PrefillInputs(
            indexer=layer.indexer,
            layer_id=layer.layer_id,
            compress_ratio=layer.compress_ratio,
            freqs_cis=layer.freqs_cis,
            x=x,
            q_lora=q_lora,
            positions=pos,
            req_rows=req,
            req_pool_indices=forward_batch.req_pool_indices,
            k_slots=k_slots,
            index_plans=self.forward_metadata.low_ratio_index_plans,
            kv_page_table=core.page_table,
            seq_lens_cpu=seq_lens_cpu,
            rows_per_request=rows_per_request,
            rows_per_request_device=rows_per_request_device,
            out_raw_indices=core.sparse_raw_indices(layer.compress_ratio),
            out_page_indices=(
                core.sparse_page_indices(layer.compress_ratio)
                if self._low_ratio_prefill_reads_page_indices(forward_batch)
                else None
            ),
            row_shard=row_shard,
        )

    def _indexer_row_shard(self, layer, *, num_rows: int) -> Optional[RowShard]:
        # Every input here is the same on all attention-TP ranks, so either all
        # of them reach the all-gather or none does.
        parallel = get_parallel()
        if (
            not envs.SGLANG_OPT_DSV4_INDEXER_TP_SHARD.get()
            or parallel.attn_tp_size == 1
            or parallel.attn_cp_size != 1
            or num_rows < _INDEXER_TP_SHARD_MIN_ROWS
        ):
            return None
        return RowShard(
            group=parallel.attn_tp_group,
            rank=parallel.attn_tp_rank,
            world=parallel.attn_tp_size,
            row_align=flat_index_logits_row_alignment(layer.indexer.n_heads),
        )

    def _low_ratio_prefill_reads_page_indices(self, forward_batch: ForwardBatch):
        # The negation of the sparse-prefill gate in forward(), which reads only
        # raw_indices; num_qo_tokens=0 drops the query-count clause, so this errs
        # to True. Paged attention under active CP needs the page indices.
        return (
            self.mega_attn
            or self.tail_forward_metadata is not None
            or not self._use_sparse_prefill(forward_batch, num_qo_tokens=0)
        )

    def _publish_candidate_metadata(self, published: Optional[CandidateMetadata]):
        if published is None:
            return
        self.forward_metadata.candidate_metadata = published

    def _prefill_graph_seq_limit(self) -> Optional[int]:
        """The replayed context limit: cuda_graph_config[prefill].max_seq_len when
        the user sets it, else this backend's default."""
        max_seq_len = _prefill_graph_max_seq_len()
        if max_seq_len is not None:
            return max_seq_len
        return self.prefill_cuda_graph_default_max_seq_len

    def _prefill_graph_full_topk_break(
        self, layer, x, q_lora, pos, forward_batch, table
    ):
        """One full top-k layer at an eager break of the prefill graph, over the live
        batch at any context length: writes the sparse indices the attention break
        reads and, for the candidate source, the table the captured consumers read."""
        indexer = layer.indexer
        real = forward_batch.global_num_token_non_padded_cpu
        if real is None:
            real = x.shape[0]
        if real == 0:
            # An idle DP-attention rank replays on one fabricated request of the
            # padded token count (ForwardBatch idle materialization); nothing reads it.
            real = forward_batch.extend_num_tokens
        # The metadata in use holds the rows x has: the late-layer tail's when the
        # source is the tail's first layer, which are not the extend's leading rows.
        req = self.forward_metadata.low_ratio_req_indices[:real]
        inputs = self._make_low_ratio_prefill_indexer_inputs(
            layer,
            x[:real],
            q_lora[:real],
            req,
            pos[:real],
            forward_batch,
            None,
            allow_row_shard=False,
        )
        if not indexer.is_candidate_source:
            self.full_topk_indexer.topk_prefill(inputs)
        else:
            self.prefill_candidates.publish_prefill_graph(inputs, x.shape[0], table)
        if inputs.out_raw_indices is not None:
            _bump_sparse_raw_indices_version(
                self.forward_metadata.core_metadata, layer.compress_ratio
            )

    def get_swa_out_cache_loc(self, forward_batch: ForwardBatch) -> torch.Tensor:
        """Idle never trusts its metadata, which may be stale or unset: it writes
        the request window's idle layout, or translates the zero-padded
        out_cache_loc to the dummy slot."""
        join_in_graph_metadata_prep()
        if self.pre_kv_store_hook is not None:
            self.pre_kv_store_hook()
        out_cache_loc = forward_batch.out_cache_loc
        window = self.token_to_kv_pool.request_window
        if forward_batch.forward_mode.is_idle():
            if window is not None:
                return window.activate_idle(out_cache_loc.shape[0])
            return self.token_to_kv_pool.translate_loc_from_full_to_swa(
                out_cache_loc
            ).to(torch.int32)
        metadata = self.forward_metadata
        if window is not None:
            layout = metadata.core_attn_metadata.request_window_layout
            window.activate(layout)
            return layout.write_loc
        if isinstance(metadata, DSV4Metadata) and metadata.late_layer_tail is not None:
            # The tail's q rows are a subset of the extend, so the full
            # out_cache_loc below would be the wrong length; the tail owns its own.
            return metadata.late_layer_tail.swa_out_cache_loc
        core = getattr(self.forward_metadata, "core_attn_metadata", None)
        cached = core.swa_out_cache_loc if core is not None else None
        if cached is not None and cached.shape[0] == out_cache_loc.shape[0]:
            return cached
        return self.token_to_kv_pool.translate_loc_from_full_to_swa(out_cache_loc).to(
            torch.int32
        )

    def store_cache(
        self, layer_id: int, swa_k: torch.Tensor, forward_batch: ForwardBatch
    ) -> None:
        swa_loc = self.get_swa_out_cache_loc(forward_batch)
        self.token_to_kv_pool.set_swa_key_buffer_radix_fused(
            layer_id=layer_id,
            swa_loc=swa_loc,
            cache_k=swa_k,
        )

    def dspark_draft_rows_per_req(
        self, *, forward_batch: ForwardBatch, num_heads: int
    ) -> int:
        """Draft rows per FlashMLA row when the DSpark draft attention runs packed,
        else 0; the caller then passes q unpadded with ``pack_draft_rows=True``."""
        if not (
            self.sm90_decode
            and self.is_dspark_draft
            and not self.trtllm_attn
            and forward_batch.forward_mode.is_target_verify()
            # Only get_dspark_swa_page_indices gives the draft rows of a request one
            # window; the request-window pool lays them out per row.
            and self.token_to_kv_pool.request_window is None
        ):
            return 0
        return packed_draft_rows_per_req(
            rows_per_req=int(forward_batch.spec_info.draft_token_num),
            num_heads=num_heads,
        )

    def forward(self, q, k, v, layer, forward_batch, *args, **kwargs):
        result = self._forward_attention(q, k, v, layer, forward_batch, *args, **kwargs)
        window = self.token_to_kv_pool.request_window
        if (
            window is not None
            and not self.is_dspark_draft
            and not forward_batch.forward_mode.is_idle()
        ):
            window.commit(self.token_to_kv_pool._swa_local_layer_id(layer.layer_id))
        return result

    def _forward_attention(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        compress_ratio: Literal[0, 1, 2, 4, 128],
        save_kv_cache: bool = True,
        attn_sink: Optional[torch.Tensor] = None,
        cos_sin_cache: Optional[torch.Tensor] = None,
        pack_draft_rows: bool = False,
        row_slice: Optional[Tuple[int, int, int]] = None,
        **_,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """``row_slice=(start, end, num_rows)``: q holds only rows [start, end) of a
        num_rows-row decode / verify batch, padded past num_rows (the SM90
        head<->row all-to-all), so the per-row metadata is sliced to match."""
        if self.mtp_enabled and forward_batch.forward_mode.is_idle():
            return q.new_empty(
                (q.shape[0], q.shape[1], layer.v_head_dim),
                dtype=torch.bfloat16 if self.trtllm_attn else q.dtype,
            )

        assert k is v, "DeepseekV4 shares k and v"
        swa_k = k

        layer_id = layer.layer_id
        metadata = self.forward_metadata
        core_attn_metadata = metadata.core_attn_metadata
        token_to_kv_pool = self.token_to_kv_pool
        assert isinstance(token_to_kv_pool, DeepSeekV4TokenToKVPool)

        if isinstance(core_attn_metadata, DSV4AttnMetadata):
            if save_kv_cache:
                self.store_cache(layer_id, swa_k, forward_batch)
            swa_k_cache = token_to_kv_pool.get_swa_key_buffer_radix(layer_id)

            extra_k_cache, extra_indices, extra_topk_lengths = None, None, None
            if compress_ratio != 0:
                extra_k_cache = token_to_kv_pool.get_extra_key_buffer(layer_id)
                extra_indices = core_attn_metadata.sparse_page_indices(compress_ratio)
                extra_topk_lengths = core_attn_metadata.sparse_topk_lengths(
                    compress_ratio
                )

            swa_kv_page_size = token_to_kv_pool.get_swa_key_page_size()
            assert swa_k_cache.ndim == 2
            # The kernel detects each cache's format from the last dim of this
            # view: 584 (V4), 528 (V4.1 fp8) or 288 (V4.1 fp4, extra cache only).
            k_cache_total_dim = token_to_kv_pool.get_swa_key_bytes_per_token()
            swa_k_cache = swa_k_cache[:, : swa_kv_page_size * k_cache_total_dim].view(
                swa_k_cache.shape[0], swa_kv_page_size, 1, k_cache_total_dim
            )

            if extra_k_cache is not None:
                extra_page_size = token_to_kv_pool.get_extra_key_page_size(layer_id)
                extra_total_dim = token_to_kv_pool.get_extra_key_bytes_per_token(
                    layer_id
                )
                extra_k_cache = extra_k_cache[
                    :, : extra_page_size * extra_total_dim
                ].view(
                    extra_k_cache.shape[0],
                    extra_page_size,
                    1,
                    extra_total_dim,
                )
            swa_page_indices = core_attn_metadata.swa_page_indices
            swa_topk_lengths = core_attn_metadata.swa_topk_lengths

            def match_num_queries(x, value):
                if x is not None and row_slice is not None:
                    return _slice_query_rows(x, row_slice, value=value)
                if x is None or x.shape[0] == q.shape[0]:
                    return x
                if x.shape[0] > q.shape[0]:
                    return x[: q.shape[0]]
                return _pad_tensor_to_size(x, q.shape[0], value=value)

            skip_ghost_rows = envs.SGLANG_OPT_DSV41_FLASHMLA_SKIP_GHOST_ROWS.get()
            pad_len_val = 0 if skip_ghost_rows else 1
            swa_page_indices = match_num_queries(
                swa_page_indices, value=-1 if skip_ghost_rows else 0
            )
            swa_topk_lengths = match_num_queries(swa_topk_lengths, value=pad_len_val)
            extra_indices = match_num_queries(extra_indices, value=-1)
            extra_topk_lengths = match_num_queries(
                extra_topk_lengths, value=pad_len_val
            )

            if self.trtllm_attn:
                # The uniform-FP8 pool is readable only by trtllm-gen.
                return self._forward_trtllm(
                    q=q,
                    layer=layer,
                    compress_ratio=compress_ratio,
                    core_attn_metadata=core_attn_metadata,
                    forward_batch=forward_batch,
                    attn_sink=attn_sink,
                    swa_page_indices=swa_page_indices,
                    extra_indices=extra_indices,
                    extra_topk_lengths=extra_topk_lengths,
                )

            if q.ndim == 3:
                q = q.unsqueeze(1)
            if swa_page_indices.ndim == 2:
                swa_page_indices = swa_page_indices.unsqueeze(1)
            if extra_indices is not None and extra_indices.ndim == 2:
                extra_indices = extra_indices.unsqueeze(1)

            assert attn_sink is not None

            if pack_draft_rows:
                o, core_attn_metadata.dspark_packed_draft = forward_packed_draft(
                    flash_mla_with_kvcache=self._flash_mla_with_kvcache,
                    q=q,
                    swa_k_cache=swa_k_cache,
                    swa_page_indices=swa_page_indices,
                    swa_topk_lengths=swa_topk_lengths,
                    attn_sink=attn_sink,
                    rows_per_req=int(forward_batch.spec_info.draft_token_num),
                    cached=core_attn_metadata.dspark_packed_draft,
                    source=core_attn_metadata.swa_page_indices,
                    head_dim_v=self.head_dim_v,
                    softmax_scale=self.softmax_scale,
                    tuned_sched=self._tuned_flashmla_sched,
                )
                return o

            flashmla_metadata = core_attn_metadata.get_flashmla_metadata(compress_ratio)

            assert (
                swa_page_indices.shape[-1] % 64 == 0
            ), f"{swa_page_indices.shape=}'s last dimension is not aligned to 64"
            if extra_indices is not None:
                assert (
                    extra_indices.shape[-1] % 64 == 0
                ), f"{extra_indices.shape=}'s last dimension is not aligned to 64"

            use_mega_paged = cos_sin_cache is not None and self._mega_paged_prefill(
                forward_batch,
                num_qo_tokens=q.shape[0],
                layer_id=layer_id,
                compress_ratio=compress_ratio,
                num_heads=q.shape[-2],
            )

            if (
                self._use_sparse_prefill(forward_batch, num_qo_tokens=q.shape[0])
                and not use_mega_paged
            ):
                if (
                    cos_sin_cache is None
                    and use_dsv4_q8kv8_sparse_prefill(self.dsv4_prefill_backend)
                ):
                    return self._forward_prefill_sparse_q8kv8(
                        q=q,
                        layer_id=layer_id,
                        compress_ratio=compress_ratio,
                        forward_batch=forward_batch,
                        token_to_kv_pool=token_to_kv_pool,
                        core_attn_metadata=core_attn_metadata,
                        attn_sink=attn_sink,
                    )
                return self._forward_prefill_sparse(
                    q=q,
                    layer_id=layer_id,
                    compress_ratio=compress_ratio,
                    forward_batch=forward_batch,
                    token_to_kv_pool=token_to_kv_pool,
                    core_attn_metadata=core_attn_metadata,
                    attn_sink=attn_sink,
                    cos_sin_cache=cos_sin_cache,
                    use_cutedsl_h16=_use_dsv4_cutedsl_h16_forward(
                        self.dsv4_prefill_backend, forward_batch
                    ),
                )

            if cos_sin_cache is not None:
                return self._forward_mega_decode(
                    q=q.squeeze(1),
                    swa_k_cache=swa_k_cache,
                    swa_page_indices=swa_page_indices.squeeze(1),
                    positions=match_num_queries(core_attn_metadata.positions, value=0),
                    cos_sin_cache=cos_sin_cache,
                    attn_sink=attn_sink,
                    swa_topk_lengths=swa_topk_lengths,
                    extra_k_cache=extra_k_cache,
                    extra_indices=(
                        None if extra_indices is None else extra_indices.squeeze(1)
                    ),
                    extra_topk_lengths=extra_topk_lengths,
                )

            if (
                self.is_dsv41
                and get_platform().is_sm100
                and can_use_swapab_attention(
                    q,
                    swa_k_cache,
                    extra_k_cache,
                    layer.tp_q_head_num,
                    self.head_dim_v,
                    self.softmax_scale,
                )
                and (
                    forward_batch.forward_mode.is_decode()
                    or forward_batch.forward_mode.is_target_verify()
                    or forward_batch.forward_mode.is_draft_extend_v2()
                )
            ):
                from sglang.kernels.ops.attention.dsv4.decode_attention_sm100 import (
                    swapab_attention,
                )

                return swapab_attention(
                    q[..., : layer.tp_q_head_num, :],
                    swa_k_cache,
                    swa_page_indices,
                    swa_topk_lengths,
                    attn_sink,
                    extra_k_cache,
                    extra_indices,
                    extra_topk_lengths,
                )

            if get_platform().is_sm120:
                from sglang.kernels.ops.attention.flash_mla_sm120 import (
                    SM120_DECODE_MAX_TOKENS,
                    flash_mla_with_kvcache_sm120,
                )

                # The 64-head pad only serves the decode kernel's h_q
                # specialization; the prefill kernel takes any h_q, so drop it.
                real_heads = layer.tp_q_head_num
                if q.shape[0] > SM120_DECODE_MAX_TOKENS:
                    if q.shape[-2] > real_heads:
                        q = q[..., :real_heads, :].contiguous()
                    if attn_sink is not None and attn_sink.shape[0] > real_heads:
                        attn_sink = attn_sink[:real_heads]

                o = flash_mla_with_kvcache_sm120(
                    q=q,
                    k_cache=swa_k_cache,
                    head_dim_v=self.head_dim_v,
                    softmax_scale=self.softmax_scale,
                    indices=swa_page_indices,
                    topk_length=swa_topk_lengths,
                    attn_sink=attn_sink,
                    extra_k_cache=extra_k_cache,
                    extra_indices_in_kvcache=extra_indices,
                    extra_topk_length=extra_topk_lengths,
                )[0]
            else:
                if _is_xpu:
                    from sgl_kernel import flash_mla_with_kvcache
                else:
                    flash_mla_with_kvcache = self._flash_mla_with_kvcache

                use_q8kv8_decode = False
                if (
                    self._use_q8kv8_decode
                    and extra_k_cache is not None
                    and not forward_batch.forward_mode.is_extend_without_speculative()
                ):
                    from sglang.kernels.ops.attention.sparse_mla_q8kv8_decode_sm90 import (
                        can_use_sparse_mla_q8kv8_decode,
                    )

                    use_q8kv8_decode = can_use_sparse_mla_q8kv8_decode(
                        q=q,
                        k_cache=swa_k_cache,
                        head_dim_v=self.head_dim_v,
                        indices=swa_page_indices,
                        topk_length=swa_topk_lengths,
                        extra_k_cache=extra_k_cache,
                        extra_indices=extra_indices,
                        extra_topk_length=extra_topk_lengths,
                        attn_sink=attn_sink,
                    )

                if (
                    self._tuned_flashmla_sched or use_q8kv8_decode
                ) and not forward_batch.forward_mode.is_extend_without_speculative():
                    if skip_ghost_rows:
                        live_num_tokens = None
                        if row_slice is None:
                            if has_forward_context():
                                bound = get_forward_context().local_decode_token_bound
                                if bound is not None and bound[0] == q.shape[0]:
                                    live_num_tokens = bound[1]
                            if live_num_tokens is None:
                                live_num_tokens = core_attn_metadata.live_num_tokens
                        _fill_flashmla_sched_meta_skip_ghost(
                            flashmla_metadata,
                            q=q,
                            indices=swa_page_indices,
                            topk_length=swa_topk_lengths,
                            extra_indices=extra_indices,
                            extra_topk_length=extra_topk_lengths,
                            live_num_tokens=live_num_tokens,
                            use_q8kv8_cost=use_q8kv8_decode,
                        )
                    else:
                        fill_flashmla_sched_meta(
                            flashmla_metadata,
                            q=q,
                            indices=swa_page_indices,
                            topk_length=swa_topk_lengths,
                            extra_indices=extra_indices,
                            extra_topk_length=extra_topk_lengths,
                            use_q8kv8_cost=use_q8kv8_decode,
                        )
                elif self.is_dsv41 and (
                    not self._swa_interleaved
                    or _flashmla_v41_splits_kv(
                        swa_page_indices,
                        extra_indices,
                        self._flashmla_split_kv_min_topk,
                    )
                ):
                    _maybe_precompute_flashmla_sched_meta(
                        flashmla_metadata,
                        q=q,
                        indices=swa_page_indices,
                        topk_length=swa_topk_lengths,
                        extra_indices=extra_indices,
                        extra_topk_length=extra_topk_lengths,
                    )

                if (
                    use_q8kv8_decode
                    and flashmla_metadata is not None
                    and flashmla_metadata.tile_scheduler_metadata is not None
                ):
                    from sglang.kernels.ops.attention.sparse_mla_q8kv8_decode_sm90 import (
                        sparse_mla_q8kv8_decode_fwd,
                    )

                    o = sparse_mla_q8kv8_decode_fwd(
                        q=q,
                        k_cache=swa_k_cache,
                        head_dim_v=self.head_dim_v,
                        tile_scheduler_metadata=flashmla_metadata,
                        softmax_scale=self.softmax_scale,
                        indices=swa_page_indices,
                        topk_length=swa_topk_lengths,
                        attn_sink=attn_sink,
                        extra_k_cache=extra_k_cache,
                        extra_indices_in_kvcache=extra_indices,
                        extra_topk_length=extra_topk_lengths,
                    )
                else:
                    o = flash_mla_with_kvcache(
                        q=q,
                        k_cache=swa_k_cache,
                        head_dim_v=self.head_dim_v,
                        block_table=None,
                        cache_seqlens=None,
                        tile_scheduler_metadata=flashmla_metadata,
                        softmax_scale=self.softmax_scale,
                        is_fp8_kvcache=True,
                        indices=swa_page_indices,
                        topk_length=swa_topk_lengths,
                        attn_sink=attn_sink,
                        extra_k_cache=extra_k_cache,
                        extra_indices_in_kvcache=extra_indices,
                        extra_topk_length=extra_topk_lengths,
                    )[0]

            o = o.squeeze(1)
            return o

        raise NotImplementedError("ragged attention")

    def _forward_prefill_sparse(
        self,
        q: torch.Tensor,
        layer_id: int,
        compress_ratio: Literal[0, 1, 2, 4, 128],
        forward_batch: ForwardBatch,
        token_to_kv_pool: DeepSeekV4TokenToKVPool,
        core_attn_metadata: DSV4AttnMetadata,
        attn_sink: torch.Tensor,
        cos_sin_cache: Optional[torch.Tensor] = None,
        use_cutedsl_h16: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """Gathers each request's SWA window and c4/c128 cache into a flat bf16
        workspace that flash_mla_sparse_fwd reads through per-query rebased indices."""
        # q is (b, 1, h_q, d_qk); flash_mla_sparse_fwd takes (s_q, h_q, d_qk).
        q_flat = q.squeeze(1)

        cache = self.forward_metadata.sparse_prefill_cache
        if cache is None:
            cache = self._build_sparse_prefill_chunk_cache(
                forward_batch, core_attn_metadata, num_qo_tokens=q_flat.shape[0]
            )
            self.forward_metadata.sparse_prefill_cache = cache

        # Resolve the workspace + indices for this ratio, then dequant
        # SWA + compressed regions directly into the workspace (no torch.cat).
        compressed_slice = None
        extra_k_cache = None
        extra_page_size = None
        flat_token_ids = None
        if compress_ratio == 0:
            workspace = self.sparse_prefill_kv_buffer.get(cache.swa_token_ids.shape[0])
            combined_indices = cache.c0_combined_indices
            combined_lens = cache.c0_combined_lens
            swa_slice = workspace
        else:
            extra_page_size = token_to_kv_pool.get_extra_key_page_size(layer_id)
            extra_k_cache = token_to_kv_pool.get_extra_key_buffer(layer_id)
            flat_token_ids, combined_indices, combined_lens = cache.layer_inputs(
                compress_ratio, core_attn_metadata, extra_page_size
            )
            if use_cutedsl_h16 and compress_ratio == 128:
                combined_indices, combined_lens = cache.get_c128_combined(
                    self._cutedsl_h16_c128_combined_topk
                )
            n_compressed = flat_token_ids.shape[0]
            reuse_compressed = compress_ratio in (1, 2) and is_cp_active(forward_batch)
            if reuse_compressed:
                workspace = self.shared_compressed_prefill_workspaces[
                    compress_ratio
                ].get(n_compressed + cache.swa_token_ids.shape[0])
                compressed_slice = workspace[:n_compressed]
            else:
                workspace, compressed_filled = (
                    self.sparse_prefill_kv_buffer.get_with_head(
                        n_compressed + cache.swa_token_ids.shape[0],
                        head_source=(
                            extra_k_cache.data_ptr(),
                            flat_token_ids.data_ptr(),
                            n_compressed,
                        ),
                    )
                )
                if not compressed_filled:
                    compressed_slice = workspace[:n_compressed]
            swa_slice = workspace[n_compressed:]

        if compressed_slice is not None:
            source_key = None
            if reuse_compressed:
                source_layer = token_to_kv_pool.source_layer_of(layer_id)
                source_key = (source_layer, workspace.data_ptr())
                gather = cache.compressed[compress_ratio]
            # A source layer may have just updated its cache in place. Consumer
            # layers only reuse the compressed prefix; their top-k and SWA stay live.
            if (
                source_key is None
                or layer_id == source_key[0]
                or gather.dequantized_source != source_key
            ):
                dequantize_k_cache_paged_dsv4(
                    extra_k_cache,
                    flat_token_ids,
                    page_size=extra_page_size,
                    out=compressed_slice,
                    layout=token_to_kv_pool.get_extra_key_layout(layer_id),
                    sm90_tile=self.sm90_prefill_tile,
                )
                if source_key is not None:
                    gather.dequantized_source = source_key
        dequantize_k_cache_paged_dsv4(
            token_to_kv_pool.get_swa_key_buffer_radix(layer_id),
            cache.swa_token_ids,
            page_size=cache.swa_page_size,
            out=swa_slice,
            layout=token_to_kv_pool.get_swa_key_layout(),
            sm90_tile=self.sm90_prefill_tile,
        )
        kv = workspace

        if cos_sin_cache is not None:
            return self._forward_mega_prefill(
                q=q_flat,
                kv=kv,
                indices=combined_indices.unsqueeze(1),
                positions=core_attn_metadata.positions[: q_flat.shape[0]],
                cos_sin_cache=cos_sin_cache,
                attn_sink=attn_sink,
                topk_length=combined_lens,
            )

        if use_cutedsl_h16:
            from sglang.kernels.ops.attention.dsv4.cute_sparse_mla_h16 import (
                cute_sparse_mla_h16_fwd,
            )

            # H64-padded Q returns compact H16, so o[:, :logical_heads] stays valid.
            return cute_sparse_mla_h16_fwd(
                q=q_flat,
                kv=kv.squeeze(1),
                indices=combined_indices,
                topk_length=combined_lens,
                attn_sink=attn_sink,
                sm_scale=self.softmax_scale,
            )

        if _is_xpu:
            from sgl_kernel import flash_mla_sparse_fwd
        else:
            from sglang.kernels.ops.attention.flash_mla_interface import (
                flash_mla_sparse_fwd,
            )

        o, _, _ = flash_mla_sparse_fwd(
            q=q_flat,
            kv=kv,
            indices=combined_indices.unsqueeze(1),
            sm_scale=self.softmax_scale,
            d_v=self.head_dim_v,
            attn_sink=attn_sink,
            topk_length=combined_lens,
        )
        return o

    def _get_q8kv8_qpad_buf(
        self,
        num_tokens: int,
        padded_heads: int,
        head_dim: int,
        device: torch.device,
    ) -> torch.Tensor:
        """Return a reusable ``[num_tokens, padded_heads, head_dim]`` FP8 Q buffer."""
        qpad = getattr(self, "_q8kv8_qpad_buf", None)
        if (
            qpad is None
            or qpad.shape[0] < num_tokens
            or qpad.shape[1] != padded_heads
            or qpad.shape[2] != head_dim
            or qpad.device != device
        ):
            qpad = torch.empty(
                (num_tokens, padded_heads, head_dim),
                dtype=fp8_dtype,
                device=device,
            )
            self._q8kv8_qpad_buf = qpad
        return qpad[:num_tokens]

    def _prepare_q8kv8_q_and_sink(
        self,
        q: torch.Tensor,
        attn_sink: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        """Pad TP-local heads to the SM90 kernel's 64-head CTA granularity."""
        from sglang.kernels.ops.attention.sparse_mla_q8kv8_prefill_sm90 import (
            cast_q_fp8_for_q8kv8_prefill,
            q8kv8_padded_num_heads,
        )

        num_tokens, num_heads, head_dim = q.shape
        padded_heads = q8kv8_padded_num_heads(num_heads)

        if (
            q.dtype == fp8_dtype
            and num_heads == padded_heads
            and q.is_contiguous()
        ):
            # Born-FP8 Q path: already in the kernel's padded contiguous FP8 layout.
            q_fp8 = q
        else:
            qpad = self._get_q8kv8_qpad_buf(
                num_tokens, padded_heads, head_dim, q.device
            )
            q_fp8, _ = cast_q_fp8_for_q8kv8_prefill(
                q,
                padded_num_heads=padded_heads,
                out=qpad,
                return_scale=False,
            )

        if (
            num_heads == padded_heads
            and attn_sink.dtype == torch.float32
            and attn_sink.is_contiguous()
            and attn_sink.shape == (padded_heads,)
            and attn_sink.device == q.device
        ):
            sink_pad = attn_sink
        else:
            sink_pad = getattr(self, "_q8kv8_attn_sink_pad", None)
            if (
                sink_pad is None
                or sink_pad.shape != (padded_heads,)
                or sink_pad.device != q.device
            ):
                sink_pad = torch.zeros(
                    padded_heads, dtype=torch.float32, device=q.device
                )
                self._q8kv8_attn_sink_pad = sink_pad

            sink_pad[:num_heads].copy_(attn_sink.reshape(-1)[:num_heads])
            if padded_heads > num_heads:
                sink_pad[num_heads:].zero_()

        scale = getattr(self, "_q8kv8_identity_scale", None)
        if scale is None or scale.device != q.device:
            scale = torch.ones((), dtype=torch.float32, device=q.device)
            self._q8kv8_identity_scale = scale

        return q_fp8, sink_pad, scale, num_heads

    def _forward_prefill_sparse_q8kv8(
        self,
        q: torch.Tensor,
        layer_id: int,
        compress_ratio: Literal[0, 1, 2, 4, 128],
        forward_batch: ForwardBatch,
        token_to_kv_pool: DeepSeekV4TokenToKVPool,
        core_attn_metadata: DSV4AttnMetadata,
        attn_sink: torch.Tensor,
    ) -> torch.Tensor:
        """_forward_prefill_sparse with an FP8 workspace and the SM90 Q8KV8 kernel;
        SGLANG_DSV4_Q8KV8_PREFILL is a debug override on top of the CLI selection."""

        from sglang.kernels.ops.attention.sparse_mla_q8kv8_prefill_sm90 import (
            sparse_mla_q8kv8_prefill_fwd,
        )

        q_flat = q.squeeze(1)
        if q_flat.ndim != 3:
            raise ValueError(
                f"Q8KV8 sparse prefill expects 3D Q after squeeze, got {q_flat.shape}"
            )

        if attn_sink.numel() != q_flat.shape[1]:
            raise ValueError(
                f"attn_sink has {attn_sink.numel()} heads but Q has "
                f"{q_flat.shape[1]} local heads"
            )

        q_fp8, attn_sink_pad, identity_scale, active_heads = (
            self._prepare_q8kv8_q_and_sink(q_flat, attn_sink)
        )

        if not getattr(self, "_q8kv8_sparse_prefill_log_emitted", False):
            logger.info(
                "DSV4_Q8KV8_SPARSE_PREFILL_HIT layer_id=%s "
                "compress_ratio=%s q_shape=%s padded_heads=%s d_v=%s",
                layer_id,
                compress_ratio,
                tuple(q_flat.shape),
                q_fp8.shape[1],
                self.head_dim_v,
            )
            self._q8kv8_sparse_prefill_log_emitted = True

        cache = self.forward_metadata.sparse_prefill_cache
        if cache is None:
            cache = self._build_sparse_prefill_chunk_cache(
                forward_batch, core_attn_metadata, num_qo_tokens=q_flat.shape[0]
            )
            self.forward_metadata.sparse_prefill_cache = cache

        compressed_slice = None
        extra_k_cache = None
        extra_page_size = None
        flat_token_ids = None
        reuse_compressed = False

        n_swa = cache.swa_token_ids.shape[0]
        if compress_ratio == 0:
            swa_extra_rows = 1 if n_swa == 0 else 0
            workspace = self.sparse_prefill_kv_buffer.get(
                n_swa + swa_extra_rows,
                dtype=fp8_dtype,
            )
            combined_indices = cache.c0_combined_indices
            combined_lens = cache.c0_combined_lens
            swa_slice = workspace
        else:
            extra_page_size = token_to_kv_pool.get_extra_key_page_size(layer_id)
            extra_k_cache = token_to_kv_pool.get_extra_key_buffer(layer_id)
            flat_token_ids, combined_indices, combined_lens = cache.layer_inputs(
                compress_ratio, core_attn_metadata, extra_page_size
            )

            n_compressed = flat_token_ids.shape[0]
            swa_extra_rows = 1 if (n_compressed + n_swa) == 0 else 0
            shared_workspaces = getattr(
                self, "shared_compressed_prefill_workspaces", None
            )
            reuse_compressed = (
                compress_ratio in (1, 2)
                and is_cp_active(forward_batch)
                and shared_workspaces is not None
            )
            workspace_rows = n_compressed + n_swa + swa_extra_rows
            if reuse_compressed:
                workspace = shared_workspaces[compress_ratio].get(
                    workspace_rows,
                    dtype=fp8_dtype,
                )
            else:
                workspace = self.sparse_prefill_kv_buffer.get(
                    workspace_rows,
                    dtype=fp8_dtype,
                )
            compressed_slice = workspace[:n_compressed]
            swa_slice = workspace[n_compressed:]

        swa_layout = KVLayout.parse(token_to_kv_pool.get_swa_key_layout())
        assert swa_layout.encoding in (
            KVLayout.V4,
            KVLayout.V41,
            KVLayout.V41_FP4,
        ), f"Q8KV8 sparse prefill does not support SWA layout {swa_layout}"

        if compressed_slice is not None:
            extra_layout = KVLayout.parse(
                token_to_kv_pool.get_extra_key_layout(layer_id)
            )
            assert extra_layout.encoding in (
                KVLayout.V4,
                KVLayout.V41,
                KVLayout.V41_FP4,
            ), f"Q8KV8 sparse prefill does not support extra KV layout {extra_layout}"
            source_key = None
            if reuse_compressed:
                source_layer = token_to_kv_pool.source_layer_of(layer_id)
                source_key = (source_layer, workspace.data_ptr(), fp8_dtype)
                gather = cache.compressed[compress_ratio]
            # A source layer may have just updated its cache in place. Consumer
            # layers only reuse the compressed prefix; their top-k and SWA stay live.
            if (
                source_key is None
                or layer_id == source_key[0]
                or gather.dequantized_source != source_key
            ):
                gather_dequant_requant_fp8_paged_dsv4(
                    extra_k_cache,
                    flat_token_ids,
                    page_size=extra_page_size,
                    out=compressed_slice,
                    layout=extra_layout,
                )
                if source_key is not None:
                    gather.dequantized_source = source_key

        gather_dequant_requant_fp8_paged_dsv4(
            token_to_kv_pool.get_swa_key_buffer_radix(layer_id),
            cache.swa_token_ids,
            page_size=cache.swa_page_size,
            extra_rows=swa_extra_rows,
            out=swa_slice,
            layout=swa_layout,
        )

        # Pass raw combined_indices directly: kernel.cuh (HAVE_TOPK_LENGTH=true)
        # masks t < 0 as is_cur_token_valid=false (-inf in softmax, zero-filled
        # without gmem load), whereas remapping -1 to a valid sentinel row would
        # score zero KV rows whenever -1 holes occur inside offs < combined_lens.
        o, _, _ = sparse_mla_q8kv8_prefill_fwd(
            q=q_fp8,
            kv=workspace,
            indices=combined_indices.unsqueeze(1),
            sm_scale=self.softmax_scale,
            q_scale=identity_scale,
            kv_scale=identity_scale,
            d_v=self.head_dim_v,
            attn_sink=attn_sink_pad,
            topk_length=combined_lens,
            validate_topk_length=False,
        )

        return o[:, :active_heads]

    def expand_prefill_casually(
        self,
        num_tokens: int,
        seq_lens: Optional[List[int]],
        extend_seq_lens: List[int],
        req_pool_indices: torch.Tensor,
        padded_num_tokens: Optional[int],
        seq_lens_tensor: Optional[torch.Tensor] = None,
        extend_seq_lens_tensor: Optional[torch.Tensor] = None,
        extend_start_loc: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        assert seq_lens_tensor is not None and extend_seq_lens_tensor is not None
        result = ExpandPrefillCausally.execute(
            req_pool_indices=req_pool_indices,
            seq_lens=seq_lens_tensor,
            extend_seq_lens=extend_seq_lens_tensor,
            extend_start_loc=extend_start_loc,
            seq_lens_cpu=seq_lens,
            extend_seq_lens_cpu=extend_seq_lens,
            num_tokens=num_tokens,
            padded_num_tokens=padded_num_tokens,
        )
        return result.seq_lens_casual, result.req_pool_indices_repeated

    def _expand_prefill_casually_vectorized(
        self,
        num_tokens: int,
        seq_lens: torch.Tensor,
        extend_seq_lens: torch.Tensor,
        extend_start_loc: torch.Tensor,
        req_pool_indices: torch.Tensor,
        padded_num_tokens: Optional[int],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        result = ExpandPrefillCausally.execute(
            req_pool_indices=req_pool_indices,
            seq_lens=seq_lens,
            extend_seq_lens=extend_seq_lens,
            extend_start_loc=extend_start_loc,
            seq_lens_cpu=None,
            extend_seq_lens_cpu=None,
            num_tokens=num_tokens,
            padded_num_tokens=padded_num_tokens,
        )
        return result.seq_lens_casual, result.req_pool_indices_repeated

    def expand_extend_with_same_length(
        self,
        *,
        bs: int,
        qo_len: int,
        seq_lens: torch.Tensor,
        req_pool_indices: torch.Tensor,
    ):
        seq_lens_casual = seq_lens[:, None] + torch.arange(
            -qo_len + 1, 1, **self.cuda_int32_kwargs
        )
        seq_lens_casual = seq_lens_casual.flatten()
        idx_to_req_repeated = torch.arange(
            bs, **self.cuda_int32_kwargs
        ).repeat_interleave(qo_len)
        req_pool_indices_repeated = req_pool_indices[idx_to_req_repeated]
        return seq_lens_casual, req_pool_indices_repeated

    def make_core_attn_metadata(
        self,
        req_to_token: torch.Tensor,
        req_pool_indices_repeated: torch.Tensor,
        seq_lens_casual: torch.Tensor,
        max_seq_len: int,
        out_loc: torch.Tensor,
        need_compress: bool = True,
        is_prefill: bool = False,
        dspark_block_size: Optional[int] = None,
        num_tokens: Optional[int] = None,
        swa_replay_start: Optional[torch.Tensor] = None,
        num_groups: Optional[int] = None,
        dspark_swa_buffers: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        request_window_live_rows: Optional[int] = None,
    ) -> DSV4AttnMetadata:
        small_metadata = (
            not is_prefill
            and seq_lens_casual.is_cuda
            and 0 < seq_lens_casual.numel() <= 384
            and out_loc.numel() == seq_lens_casual.numel()
            and self.low_ratios == (1, 2)
            and set(self.present_ratios) == {1, 2}
            and get_parallel().attn_cp_size == 1
            and self.token_to_kv_pool.request_window is None
        )
        build_pages = BuildPageTablePositions.execute
        if small_metadata:
            from sglang.kernels.ops.attention.dsv4.attn_metadata_kernels import (
                build_page_table_positions_small,
            )
            from sglang.kernels.ops.attention.dsv4.metadata_kernel import (
                build_low_ratio_metadata,
            )

            build_pages = build_page_table_positions_small
        prep = build_pages(
            req_to_token=req_to_token,
            req_pool_indices_repeated=req_pool_indices_repeated,
            seq_lens_casual=seq_lens_casual,
            max_seq_len=max_seq_len,
            page_size=self.page_size,
            swa_window=SWA_WINDOW,
        )
        seq_lens_casual = prep.seq_lens_casual

        raw_positions = prep.positions_casual
        request_layout = None
        swa_out_cache_loc = None
        if self.token_to_kv_pool.request_window is not None:
            from sglang.srt.mem_cache.dsv41_request_window import window_layout

            if self.encoder_replay:
                starts = torch.ones_like(raw_positions, dtype=torch.bool)
                starts[1:] = (
                    req_pool_indices_repeated[1:] != req_pool_indices_repeated[:-1]
                )
                offset = torch.arange(
                    raw_positions.numel(), device=raw_positions.device
                )
                group_first = torch.cummax(torch.where(starts, offset, 0), dim=0).values
                swa_replay_start = raw_positions - (offset - group_first)
            elif swa_replay_start is None and self.encoder_row_floor is not None:
                # Folded replay: hits floor every row at their replay start;
                # MLP-sync padding rows follow the real ones with floor 0.
                swa_replay_start = _pad_rows(
                    self.encoder_row_floor, num_rows=raw_positions.shape[0]
                )
            live = request_window_live_rows
            request_layout = window_layout(
                req_pool_indices_repeated[:live],
                raw_positions[:live],
                zero_row=self.token_to_kv_pool.request_window.zero_row,
                capacity=self.token_to_kv_pool.request_window.capacity,
                floor=None if swa_replay_start is None else swa_replay_start[:live],
                num_groups=num_groups,
                padded_rows=None if live is None else raw_positions.numel(),
            )
            swa_page_indices = _pad_last_dim(request_layout.indices)
            swa_topk_lengths = request_layout.lengths
            swa_out_cache_loc = request_layout.write_loc
        elif dspark_block_size is not None:
            assert (
                self.is_dspark_draft
                and dspark_block_size == self.speculative_num_draft_tokens - 1
            ), (
                f"dspark_block_size={dspark_block_size} must equal gamma = "
                f"speculative_num_draft_tokens-1={self.speculative_num_draft_tokens - 1} "
                f"and is only valid on the DSpark draft backend "
                f"(is_dspark_draft={self.is_dspark_draft})."
            )
            assert swa_replay_start is None, (
                "swa_replay_start is not wired for the DSpark draft window"
            )
            if dspark_swa_buffers is None:
                swa_page_indices, swa_topk_lengths = self.get_dspark_swa_page_indices(
                    seq_lens_casual=seq_lens_casual,
                    req_pool_indices_repeated=req_pool_indices_repeated,
                    out_loc=out_loc,
                    block_size=dspark_block_size,
                )
            else:
                swa_page_indices, swa_topk_lengths = dspark_swa_buffers
            if self.token_to_kv_pool.swa_req_ring_size is not None:
                swa_out_cache_loc = self._dspark_swa_ring_out_cache_loc(
                    seq_lens_casual=seq_lens_casual,
                    req_pool_indices_repeated=req_pool_indices_repeated,
                )
        else:
            swa_page_indices = BuildCausalSwaPageIndices.execute(
                req_to_token=self.req_to_token,
                full_to_swa_mapping=self.token_to_kv_pool.full_to_swa_index_mapping,
                req_pool_indices_repeated=req_pool_indices_repeated,
                seq_lens_casual=seq_lens_casual,
                swa_window=SWA_WINDOW,
                page_index_aligned_size=PAGE_INDEX_ALIGNED_SIZE,
                swa_replay_start=swa_replay_start,
            )
            swa_topk_lengths = prep.swa_topk_lengths
            if swa_replay_start is not None:
                # Slots below the floor are -1; the valid count shrinks to match.
                floored = raw_positions - swa_replay_start.to(raw_positions.dtype) + 1
                swa_topk_lengths = torch.minimum(
                    swa_topk_lengths, floored.clamp_min(0).to(swa_topk_lengths.dtype)
                )

        page_table = prep.page_table

        core_attn_metadata = DSV4AttnMetadata(
            page_size=self.page_size,
            raw_out_loc=out_loc,
            seq_lens_casual=seq_lens_casual,
            cuda_int32_kwargs=self.cuda_int32_kwargs,
            positions_casual=raw_positions,
            page_table=page_table,
            swa_page_indices=swa_page_indices,
            swa_topk_lengths=swa_topk_lengths,
            index_topk=self.index_topk,
            present_ratios=self.present_ratios,
            low_ratios=self.low_ratios,
            request_window_layout=request_layout,
            swa_out_cache_loc=swa_out_cache_loc,
        )

        if need_compress:
            low_ratio_buffers = (
                build_low_ratio_metadata(seq_lens_casual, out_loc, self.index_topk)
                if small_metadata
                else None
            )
            core_attn_metadata.init_compression_metadata(num_tokens, low_ratio_buffers)
            core_attn_metadata.init_flashmla_related(
                is_prefill=is_prefill, low_ratio_buffers=low_ratio_buffers
            )
            if self.trtllm_attn:
                core_attn_metadata.init_trtllm_sparse_buffers()
        else:
            core_attn_metadata.c4_sparse_topk_lengths = None
            core_attn_metadata.c4_sparse_page_indices = None
            core_attn_metadata.c4_sparse_raw_indices = None
            core_attn_metadata.c0_flashmla_metadata = _create_flashmla_metadata()
            core_attn_metadata.c4_flashmla_metadata = None
            core_attn_metadata.c128_flashmla_metadata = None
            if self.trtllm_attn:
                core_attn_metadata.init_trtllm_sparse_buffers()
        return core_attn_metadata

    def get_dspark_swa_page_indices(
        self,
        *,
        seq_lens_casual: torch.Tensor,
        req_pool_indices_repeated: torch.Tensor,
        out_loc: torch.Tensor,
        block_size: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        pool = self.token_to_kv_pool
        if pool.swa_req_ring_size is not None:
            return BuildDsparkSwaRingIndices.execute(
                seq_lens_casual=seq_lens_casual,
                req_pool_indices_repeated=req_pool_indices_repeated,
                valid_from=pool.swa_valid_from,
                ring_size=pool.swa_req_ring_size,
                block_size=block_size,
                swa_window=SWA_WINDOW,
                page_index_aligned_size=PAGE_INDEX_ALIGNED_SIZE,
            )
        gather = ComputeDsparkWindowGather.execute(
            seq_lens_casual=seq_lens_casual,
            req_pool_indices_repeated=req_pool_indices_repeated,
            block_size=block_size,
            swa_window=SWA_WINDOW,
            valid_from=pool.swa_valid_from,
        )

        swa_page_indices, swa_topk_lengths = BuildDsparkSwaPageIndices.execute(
            req_to_token=self.req_to_token,
            full_to_swa_mapping=self.token_to_kv_pool.full_to_swa_index_mapping,
            req_pool_indices_per_request=gather.req_pool_indices_per_request,
            offsets=gather.offsets,
            invalid=gather.invalid,
            out_loc=out_loc[: gather.num_q],
            context_lens=gather.context_lens,
            block_size=block_size,
            swa_window=SWA_WINDOW,
            page_index_aligned_size=PAGE_INDEX_ALIGNED_SIZE,
        )
        return swa_page_indices, swa_topk_lengths

    def _dspark_swa_ring_out_cache_loc(
        self, *, seq_lens_casual: torch.Tensor, req_pool_indices_repeated: torch.Tensor
    ) -> torch.Tensor:
        """Ring rows the draft block writes: row ``i`` sits at position
        ``seq_lens_casual[i] - 1`` of its request."""
        return swa_ring_rows(
            req_pool_indices_repeated,
            seq_lens_casual.to(torch.int64) - 1,
            self.token_to_kv_pool.swa_req_ring_size,
        ).to(torch.int32)


class DeepseekV4MultiStepBackend(DeepseekV4AttnBackend):
    def __init__(
        self, model_runner: ModelRunner, topk: int, speculative_num_steps: int
    ):
        super().__init__(model_runner)
        self.model_runner = model_runner
        self.topk = topk
        self.speculative_num_steps = speculative_num_steps
        self.attn_backends: List[DeepseekV4AttnBackend] = []
        for i in range(self.speculative_num_steps):
            self.attn_backends.append(self._make_step_backend(model_runner, i))

    def _make_step_backend(
        self, model_runner: ModelRunner, step_id: int
    ) -> DeepseekV4AttnBackend:
        return DeepseekV4AttnBackend(
            model_runner,
            speculative_step_id=step_id,
            topk=self.topk,
            speculative_num_steps=self.speculative_num_steps,
        )

    def init_forward_metadata_in_graph(self, forward_batch: ForwardBatch) -> None:
        for attn_backend in self.attn_backends:
            attn_backend.init_forward_metadata_in_graph(forward_batch)

    def init_forward_metadata_out_graph(
        self,
        forward_batch: ForwardBatch,
        in_capture: bool = False,
    ):
        from types import SimpleNamespace

        inner_fb = SimpleNamespace(
            batch_size=forward_batch.batch_size,
            forward_mode=ForwardMode.DECODE,
            ragged_verify_layout=None,
            # Propagate the real runtime mode so inner backends can detect IDLE
            # and apply their idle substitution.
            actual_forward_mode=getattr(
                forward_batch, "actual_forward_mode", forward_batch.forward_mode
            ),
            input_ids=getattr(forward_batch, "input_ids", None),
            positions=getattr(forward_batch, "positions", None),
            req_pool_indices=forward_batch.req_pool_indices,
            seq_lens=forward_batch.seq_lens,
            seq_lens_sum=forward_batch.seq_lens_sum,
            seq_lens_cpu=forward_batch.seq_lens_cpu,
            encoder_lens=None,
            out_cache_loc=getattr(forward_batch, "out_cache_loc", None),
            spec_info=forward_batch.spec_info,
        )
        if in_capture:
            for i in range(self.speculative_num_steps):
                self.attn_backends[i].init_forward_metadata_out_graph(
                    inner_fb, in_capture=True
                )
        else:
            if self.speculative_num_steps == 1:
                return
            self.attn_backends[0].init_forward_metadata_out_graph(inner_fb)
            temp_metadata = self.attn_backends[0].forward_metadata
            for i in range(1, self.speculative_num_steps - 1):
                self.attn_backends[i].replay_cuda_graph_metadata_from(
                    bs=forward_batch.batch_size,
                    temp_metadata=temp_metadata,
                    bucket=_GraphBucket.DECODE_OR_IDLE,
                )

    def init_forward_metadata(self, forward_batch: ForwardBatch):
        for i in range(self.speculative_num_steps - 1):
            self.attn_backends[i].init_forward_metadata(forward_batch)

    def init_forward_metadata_for_breakable_cuda_graph_capture(
        self, forward_batch: ForwardBatch
    ):
        ret = []
        for i in range(self.speculative_num_steps - 1):
            ret.append(
                self.attn_backends[
                    i
                ].init_forward_metadata_for_breakable_cuda_graph_capture(forward_batch)
            )
        return ret

    def prepare_forward_metadata_for_breakable_cuda_graph_replay(
        self,
        capture_metadata,
        forward_batch: ForwardBatch,
        *,
        static_forward_batch: Optional[ForwardBatch] = None,
    ) -> None:
        assert len(capture_metadata) == self.speculative_num_steps - 1
        for i in range(self.speculative_num_steps - 1):
            self.attn_backends[
                i
            ].prepare_forward_metadata_for_breakable_cuda_graph_replay(
                capture_metadata[i],
                forward_batch,
                static_forward_batch=static_forward_batch,
            )

    def init_cuda_graph_state(self, max_bs: int, max_num_tokens: int):
        for i in range(self.speculative_num_steps):
            self.attn_backends[i].init_cuda_graph_state(max_bs, max_num_tokens)

    def on_after_cuda_graph_warmup(self):
        for backend in self.attn_backends:
            backend.on_after_cuda_graph_warmup()


def _pad_tensor_to_size(tensor: torch.Tensor, size: int, *, value: int = 0):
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


def _slice_query_rows(
    tensor: torch.Tensor, row_slice: Tuple[int, int, int], *, value: int
) -> torch.Tensor:
    """Rows [start, end) of per-query-row metadata for a num_rows-row batch; rows
    from num_rows on (padding) take ``value``, as in match_num_queries."""
    start, end, num_rows = row_slice
    tensor = tensor[:num_rows]
    if tensor.shape[0] < end:
        tensor = _pad_tensor_to_size(tensor, end, value=value)
    return tensor[start:end]
