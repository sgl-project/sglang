from __future__ import annotations

import functools
import logging
import os
import weakref
from dataclasses import dataclass, replace
from typing import (
    TYPE_CHECKING,
    Callable,
    Dict,
    List,
    Literal,
    Optional,
    Tuple,
    TypeAlias,
    Union,
)

import torch

from sglang.srt.configs.model_config import (
    dsa_draft_shards_under_dcp,
    dsa_layer_skips_topk,
    get_dsa_index_topk,
    is_deepseek_dsa,
    is_kimi_k31,
)
from sglang.srt.constants import GPU_MEMORY_TYPE_CUDA_GRAPH
from sglang.srt.runtime_context import (
    get_buffer,
    get_exec,
    get_parallel,
    get_platform,
    get_schedule,
    get_spec,
)

logger = logging.getLogger(__name__)
# NVFP4 prefill: build the distinct-slot compaction on the device (no nonzero() host sync per own-top-k layer).
_NVFP4_DEVICE_COMPACTION = os.environ.get("SGLANG_NVFP4_DEVICE_COMPACTION", "0") == "1"
# NVFP4 prefill: Q through the FP8 path's fused RoPE + FP8 quantize (forward_mla passes cos_sin_cache; K stays BF16).
_NVFP4_FUSED_Q_ROPE = os.environ.get("SGLANG_NVFP4_FUSED_Q_ROPE", "0") == "1"
from sglang.kernels.ops.attention.dsa.dequant_k_cache import (
    concat_cast_kv_fp8_pad,
    dequantize_k_cache_paged_dsa,
    gather_cast_kv_fp8_pad_paged,
    gather_dequant_requant_fp8_paged_dsa,
)
from sglang.kernels.ops.attention.dsa.transform_index import (
    prepare_trtllm_nope_sparse_metadata,
    transform_index_page_table_decode,
    transform_index_page_table_prefill,
)
from sglang.kernels.ops.attention.metadata import q8kv8_topk_length_from_indices
from sglang.kernels.ops.attention.mla_qk_prep import concat_and_cast_q_fp8_pad
from sglang.kernels.ops.attention.pad import seqlens_expand_triton
from sglang.kernels.ops.attention.utils import (
    concat_mla_absorb_q_general,
    mla_quantize_and_rope_for_fp8,
    mla_quantize_for_fp8_no_rope,
)
from sglang.kernels.ops.quantization.dsa_quant_k_cache import quantize_k_cache
from sglang.srt.configs.model_config import (
    get_dsa_index_kpool,
)
from sglang.srt.environ import envs
from sglang.srt.layers.attention.base_attn_backend import (
    AttentionBackend,
    SharedReadEnds,
)
from sglang.srt.layers.attention.dsa.dsa_backend_kpool import (
    DeepseekSparseAttnBackendKPoolMixin,
    _KPoolForwardInputs,
)
from sglang.srt.layers.attention.dsa.dsa_backend_mtp_precompute import (
    DeepseekSparseAttnBackendMTPPrecomputeMixin,
    PrecomputedMetadata,
    compute_cu_seqlens,
)
from sglang.srt.layers.attention.dsa.dsa_dcp import (
    DcpPageTableCache,
    dcp_trtllm_sparse_attention,
    localize_dcp_page_table,
)
from sglang.srt.layers.attention.dsa.dsa_dcp_sharded import (
    dcp_gather_request_rows,
    dcp_localize_compact,
    init_dcp_candidate_all_gather,
    init_dcp_topk_merge,
)
from sglang.srt.layers.attention.dsa.dsa_draft_metadata import (
    draft_decode_metadata_writable,
    write_draft_decode_metadata,
)
from sglang.srt.layers.attention.dsa.dsa_indexer_metadata import DSAIndexerMetadata
from sglang.srt.layers.attention.dsa.dsa_metadata_manager import (
    DSAMetadataManagementMixin,
)
from sglang.srt.layers.attention.dsa.dsa_topk_backend import (
    DSATopKBackend,
    TopkTransformMethod,
)
from sglang.srt.layers.attention.dsa.kpool_plan import (
    KPoolExtendPlan,
    KPoolWritePlan,
)
from sglang.srt.layers.attention.dsa.utils import (
    can_dsa_prefill_cp_interleave,
    compute_dsa_seqlens,
    dsa_cache_seqlens_may_be_padded,
    dsa_use_prefill_cp,
    is_dsa_enable_prefill_cp,
    pad_dsa_cache_seqlens,
    resolve_num_sms,
    resolve_paged_mqa_logits_metadata_fn,
    should_use_dsa_fused_topk,
)
from sglang.srt.layers.attention.kv_shard_hooks import (
    get_kv_shard_pool,
    prepare_kv_shard_forward,
)
from sglang.srt.layers.attention.trtllm_mla_backend import (
    grow_multi_ctas_kv_counter_buffer_if_needed,
    make_persistent_multi_ctas_kv_counter_buffer,
)
from sglang.srt.layers.attention.verify_mask import VerifyMask, maybe_create_verify_mask
from sglang.srt.layers.cp.base import get_cp_strategy
from sglang.srt.layers.cp.utils import (
    cp_live_store_rows,
    cp_local_rope_positions,
    is_cp_active,
)
from sglang.srt.layers.dcp.layout import (
    dsa_shards_index_k,
    filter_dcp_local_chunk_kv_indices,
    get_dcp_lens,
)
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.utils import (
    is_cuda,
    is_float4_e2m1fn_x2,
    is_gfx95_supported,
    is_hip,
    is_xpu,
    print_warning_once,
)
from sglang.srt.utils.torch_memory_saver_adapter import TorchMemorySaverAdapter

if TYPE_CHECKING:
    from sglang.srt.layers.radix_attention import RadixAttention
    from sglang.srt.model_executor.model_runner import ModelRunner
    from sglang.srt.speculative.spec_info import SpecInput

_IS_GFX95 = is_gfx95_supported()
# SGLANG_DSA_P_RECORDS_FUSED_Q: Q RoPE + FP8 and the record write in one K2 launch (P on records).
_P_RECORDS_FUSED_Q = (
    envs.SGLANG_DSA_P_RECORDS.get() and envs.SGLANG_DSA_P_RECORDS_FUSED_Q.get()
)
# SGLANG_DSA_P_LOGICAL_GATHER: NVFP4 prefill converts each request's whole context in logical order
# instead of compacting the picked slots, while the batch's context is <= ..._MAX_ROWS.
_P_LOGICAL_GATHER = envs.SGLANG_DSA_P_LOGICAL_GATHER.get()
_P_LOGICAL_GATHER_MAX_ROWS = envs.SGLANG_DSA_P_LOGICAL_GATHER_MAX_ROWS.get()
_P_LOG_STATE = {"engaged": False, "compaction_logs_left": 20}

# SGLANG_SPEC_META_SIDE_STREAM=1: the EAGLE worker stages the target-verify and
# draft-extend replay metadata before the draft graph; their kernels then run on a
# side stream beside it instead of between graph replays (see SideMetadataStage).
META_SIDE_STREAM = os.environ.get("SGLANG_SPEC_META_SIDE_STREAM", "0") == "1"
_meta_side_streams: dict = {}


@dataclass
class SideMetadataStage:
    """Inputs of one replay-metadata build, final on the main stream at ``event``.

    The build depends only on (seq_lens + seq_lens_offset, req_pool_indices,
    req_to_token), not on any graph output, so it may run on a side stream as soon
    as ``event`` completes. Taken by the next ``forward_mode`` metadata build of
    the backend it was staged on when rows <= bs; padded rows get the graph
    runners' padding (seq_lens fill value, req_pool slot 0)."""

    event: torch.cuda.Event
    seq_lens: torch.Tensor
    req_pool_indices: torch.Tensor
    seq_lens_offset: int
    forward_mode: ForwardMode


# Side builds so far (and how many of them padded), fallbacks by kind, and which
# fallback lines were printed (once per process each).
_side_meta_stats = {
    "builds": 0,
    "padded": 0,
    "fallbacks": {},
    "first_fallback": False,
    "late_fallback": False,
}
# A fallback after this many side builds is past warmup: logged once more as "late".
SIDE_META_LATE_AFTER = 100


def _meta_side_stream(device) -> torch.cuda.Stream:
    stream = _meta_side_streams.get(device)
    if stream is None:
        stream = torch.cuda.Stream(device=device)
        _meta_side_streams[device] = stream
    return stream


def note_side_metadata_fallback(kind: str, detail: str = "") -> None:
    """Count a fallback to the serial build by kind; log the first one, and the
    first one after SIDE_META_LATE_AFTER side builds (past warmup), once each."""
    stats = _side_meta_stats
    stats["fallbacks"][kind] = stats["fallbacks"].get(kind, 0) + 1
    late = stats["builds"] >= SIDE_META_LATE_AFTER
    key = "late_fallback" if late else "first_fallback"
    if stats[key]:
        return
    stats[key] = True
    logger.info(
        "SPEC_META_SIDE_STREAM fallback%s: %s %s(after %d side builds)",
        " late" if late else "",
        kind,
        f"{detail} " if detail else "",
        stats["builds"],
    )


def side_metadata_counters() -> str:
    stats = _side_meta_stats
    fb = ",".join(f"{k}:{v}" for k, v in sorted(stats["fallbacks"].items())) or "0"
    return f"side_builds={stats['builds']} side_padded={stats['padded']} side_fallbacks={fb}"


def prepare_kv_for_attention(
    attn_mla,
    forward_batch: ForwardBatch,
    k_nope: torch.Tensor,
    k_pe: torch.Tensor,
    *,
    defer_materialization: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Materialize KV needed before attention for the active layout."""
    if (
        defer_materialization
        or not dsa_use_prefill_cp(forward_batch)
        or not is_cp_active(forward_batch)
    ):
        return k_nope, k_pe
    strategy = get_cp_strategy()
    assert strategy is not None
    return strategy.materialize_full_mla_kv(
        forward_batch,
        attn_mla.attn_mqa,
        k_nope,
        k_pe,
    )


_is_cuda = is_cuda()
_is_hip = is_hip()
_is_xpu = is_xpu()

if _is_hip:
    from sglang.kernels.ops.attention.dsa.triton_kernel import get_valid_kv_indices
    from sglang.kernels.ops.quantization.fp8_kernel import fp8_dtype

    try:
        from aiter import (  # noqa: F401
            flash_attn_varlen_func,
            get_mla_metadata_info_v1,
            get_mla_metadata_v1,
            mha_batch_prefill_func,
            paged_attention_ragged,
        )
        from aiter.mla import mla_decode_fwd, mla_prefill_fwd  # noqa: F401
    except ImportError:
        print(
            "aiter is AMD specific kernel library. Please make sure aiter is installed on your AMD device."
        )
elif _is_xpu:
    from sgl_kernel.flash_attn import (
        flash_attn_varlen_func,
        flash_attn_with_kvcache,
    )
else:
    from sglang.kernels.ops.attention.flash_attention import (
        flash_attn_varlen_func,
        flash_attn_with_kvcache,
    )


def _to_2d_context_lens(seqlens_32: torch.Tensor, batch_size: int) -> torch.Tensor:
    # Always normalize to (N_total, 1) layout, to avoid deadlock at deep_gemm.fp8_paged_mqa_logits
    if seqlens_32.dim() == 2:
        if seqlens_32.size(1) == 1:
            return seqlens_32
        # Fall through and re-flatten if the caller already gave us a (bs, next_n)
        # view — we want (N_total, 1) regardless.
        seqlens_32 = seqlens_32.reshape(-1)
    return seqlens_32.contiguous().view(-1, 1)


def _trtllm_padded_heads(num_heads: int) -> int:
    """Pad the unsupported 65–127 MLA query-head range for trtllm-gen."""
    return 128 if 64 < num_heads < 128 else num_heads


@dataclass(frozen=True)
class _RowPlan:
    """How the query rows of a sparse DSA kernel line up with its metadata rows.

    Both mismatches follow one rule: compute on the live rows, zero the padded
    rows, and reject anything else.
    """

    live_rows: int  # rows both the query and the metadata cover
    q_pad_rows: int  # trailing query rows without metadata (DP / MLP-sync)
    meta_pad_rows: int  # trailing zero-length metadata rows without a query


def _plan_live_rows(
    q_rows: int, meta_rows: int, forward_batch: ForwardBatch
) -> _RowPlan:
    """Reconcile query rows with the rows the DSA metadata was planned on.

    q > metadata: DP / MLP-sync padding of q; the metadata covers the real rows.
    metadata > q: the zero-length rows of a CP physical shard (prefill graph
    metadata, or pad_dsa_cache_seqlens) or of the DP padded token count, whose
    query rows a prefill graph bridge has already narrowed away. Any other
    metadata surplus is a planning bug.
    """
    if q_rows >= meta_rows:
        return _RowPlan(meta_rows, q_rows - meta_rows, 0)
    from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.context import (
        is_in_breakable_cuda_graph,
    )

    if not (
        getattr(forward_batch, "attn_cp_metadata", None) is not None
        or dsa_cache_seqlens_may_be_padded(forward_batch)
        # A breakable prefill graph replays on a view without
        # global_num_tokens_cpu, but its metadata was planned on the real batch
        # (DP padded count included) and the eager bridge narrows q to the
        # live rows.
        or is_in_breakable_cuda_graph()
    ):
        raise AssertionError(
            f"DSA metadata rows ({meta_rows}) exceed q rows ({q_rows})"
        )
    return _RowPlan(q_rows, 0, meta_rows - q_rows)


def _apply_q_row_plan(
    plan: _RowPlan, q: torch.Tensor, indices: Optional[torch.Tensor]
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Fit q and its top-k rows to kernels that take one row per metadata row.

    Padded q rows are dropped; missing ones are fed as zero queries with -1
    indices, which attend to no keys.
    """
    if indices is not None and indices.shape[0] < plan.live_rows:
        raise AssertionError(
            f"DSA top-k rows ({indices.shape[0]}) do not cover the "
            f"{plan.live_rows} live rows"
        )
    if plan.q_pad_rows:
        q = q[: plan.live_rows]
        indices = indices[: plan.live_rows] if indices is not None else None
    elif plan.meta_pad_rows:
        pad = plan.meta_pad_rows
        q = torch.cat([q, q.new_zeros((pad, *q.shape[1:]))])
        if indices is not None:
            indices = torch.cat(
                [
                    indices[: plan.live_rows],
                    indices.new_full((pad, *indices.shape[1:]), -1),
                ]
            )
    return q, indices


def _restore_live_rows(output: torch.Tensor, plan: Optional[_RowPlan]) -> torch.Tensor:
    """Return the output on the caller's q rows: drop the rows computed for
    metadata padding and zero-fill the dropped q padding, which downstream MLP
    collectives still expect."""
    if plan is None:
        return output
    if plan.meta_pad_rows:
        return output[: plan.live_rows]
    if plan.q_pad_rows:
        return torch.cat(
            [output, output.new_zeros((plan.q_pad_rows, *output.shape[1:]))],
            dim=0,
        )
    return output


@dataclass(frozen=True)
class DSAFlashMLAMetadata:
    """Metadata only needed by FlashMLA"""

    flashmla_metadata: torch.Tensor
    num_splits: torch.Tensor

    def slice(self, sli):
        return DSAFlashMLAMetadata(
            flashmla_metadata=self.flashmla_metadata,
            num_splits=self.num_splits[sli],
        )

    def copy_(self, other: DSAFlashMLAMetadata):
        self.flashmla_metadata.copy_(other.flashmla_metadata)
        self.num_splits.copy_(other.num_splits)


@dataclass(frozen=True)
class DSAMetadata:
    page_size: int

    # Sequence lengths for the forward batch
    cache_seqlens_int32: torch.Tensor
    # Maximum sequence length for query
    max_seq_len_q: int
    # Maximum sequence length for key
    max_seq_len_k: int
    # Cumulative sequence lengths for query
    cu_seqlens_q: torch.Tensor
    # Cumulative sequence lengths for key
    cu_seqlens_k: torch.Tensor
    # Page table, the index of KV Cache Tables/Blocks
    # this table is always with page_size = 1.
    # None for fused-decode CUDA graphs where the wide [bs, max_ctx_len] table is
    # never read (attention uses topk_indices, indexer uses real_page_table); the
    # graph then only materializes the compact real_page_table. See
    # `dsa_drop_wide_page_table`.
    page_table_1: Optional[torch.Tensor]

    # NOTE(dark): This will property be used in:
    # 1. dense decode/prefill, we use paged flash attention, need real_page_table
    # 2. sparse decode/prefill, indexer need real_page_table to compute the score
    real_page_table: torch.Tensor

    # DSA metadata (dsa prefill are expanded)
    dsa_cache_seqlens_int32: torch.Tensor  # this seqlens is clipped to `topk`
    dsa_cu_seqlens_q: torch.Tensor  # must be arange(0, len(dsa_cu_seqlens_k))
    dsa_cu_seqlens_k: torch.Tensor  # cumsum of `dsa_cache_seqlens_int32`
    dsa_extend_seq_lens_list: List[int]
    dsa_seqlens_expanded: torch.Tensor  # expanded, unclipped `seqlens`
    dsa_max_seqlen_q: Literal[1] = 1  # always 1 for decode, variable for extend

    flashmla_metadata: Optional[DSAFlashMLAMetadata] = None
    # DeepGEMM schedule metadata for paged MQA logits (decode/target_verify/draft_extend only).
    # Precomputed once per forward batch and reused across layers.
    paged_mqa_schedule_metadata: Optional[torch.Tensor] = None
    # 2D context_lens used to build the schedule above; the indexer reuses it
    # as DG's `context_lens` arg so the broadcast doesn't rebuild per layer.
    paged_mqa_ctx_lens_2d: Optional[torch.Tensor] = None
    # Separate one-query schedule for cap8: DG's [B,8] schedule is not its ABI.
    cap8_paged_mqa_context_lens: Optional[torch.Tensor] = None
    cap8_paged_mqa_schedule_metadata: Optional[torch.Tensor] = None
    # Capture stores one length per token row; this records its request grouping.
    # Eager metadata keeps per-request lengths and leaves this unset.
    cap8_graph_query_group_size: Optional[int] = None
    # Precomputed once per forward batch and reused across layers: the
    # DeepSeek-V4 top-k v2 plan (cluster-threshold metadata) for the folded
    # decode top-k transform. None unless the SGL top-k v2 path is enabled.
    topk_v2_plan: Optional[torch.Tensor] = None
    # The sum of sequence lengths for key, prefill only
    seq_lens_sum: Optional[int] = None
    # The flattened 1D page table with shape (seq_lens_sum,), prefill only
    # this table is always with page_size = 1
    page_table_1_flattened: Optional[torch.Tensor] = None
    # The offset of topk indices in ragged kv, prefill only
    # shape: (seq_lens_sum,)
    topk_indices_offset: Optional[torch.Tensor] = None
    # DCP prefill: this rank's KV rows of page_table_1_flattened, in order
    dcp_local_kv_rows: Optional[torch.Tensor] = None

    # k_start and k_end in kv cache for each token.
    indexer_k_start_end: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
    # Pool-managed index reads take logical page IDs and translate them once.
    # Raw attention/indexer kernels instead use the scratch-addressed tables.
    indexer_logical_page_table: Optional[torch.Tensor] = None
    # seq lens for each batch.
    indexer_seq_lens_cpu: Optional[torch.Tensor] = None
    # seq lens for each batch.
    indexer_seq_lens: Optional[torch.Tensor] = None
    # batch index for each token.
    token_to_batch_idx: Optional[torch.Tensor] = None

    pooled_index_kpool: int = 1
    pooled_cache_seqlens_int32: Optional[torch.Tensor] = None
    pooled_real_page_table: Optional[torch.Tensor] = None
    pooled_paged_mqa_schedule_metadata: Optional[torch.Tensor] = None
    pooled_topk_v2_plan: Optional[torch.Tensor] = None
    kpool_extend_plan: Optional[KPoolExtendPlan] = None
    kpool_write_plan: Optional[KPoolWritePlan] = None


@torch.compile
def _compiled_cat(tensors: list[torch.Tensor], dim: int = -1) -> torch.Tensor:
    return torch.cat(tensors, dim=dim)


def _cat(tensors: list[torch.Tensor], dim: int = -1) -> torch.Tensor:
    """
    Concatenate two tensors along the last dimension.
    Use this function to concatenate q_nope and q_rope or k_nope and k_rope.
    """
    assert len(tensors) == 2

    qk_nope, qk_rope = tensors
    assert qk_nope.ndim == 3 and qk_rope.ndim == 3

    torch._dynamo.mark_dynamic(qk_nope, 0)
    torch._dynamo.mark_dynamic(qk_rope, 0)

    return _compiled_cat([qk_nope, qk_rope], dim=dim)


_DSA_IMPL_T: TypeAlias = Literal[
    "flashmla_sparse",
    "flashmla_sparse_q8",
    "flashmla_kv",
    "flashinfer_sparse_mla",
    "triton_sparse_mla",
    "fa3",
    "tilelang",
    "triton",
    "trtllm",
    "intel_xpu",
]


# Largest head count the kernel has been measured at. Above it BLOCK_H=64/128
# makes the [BLOCK_H, 512] fp32 accumulator spill or miss SM120's smem budget.
_TRITON_SPARSE_MLA_MAX_HEADS = 32


def _validate_triton_sparse_mla_backend(
    *,
    device_sm_major: int,
    num_q_heads: int,
    union: int,
    index_kpool: int,
) -> None:
    if _is_hip:
        raise ValueError(
            "triton_sparse_mla is a CUDA prefill backend; on ROCm use the "
            "existing tilelang / aiter DSA paths."
        )
    if device_sm_major < 9:
        raise ValueError(
            "triton_sparse_mla requires SM90 (Hopper) or newer; "
            f"got sm_major={device_sm_major}."
        )
    if num_q_heads > _TRITON_SPARSE_MLA_MAX_HEADS:
        raise ValueError(
            "triton_sparse_mla is validated up to "
            f"{_TRITON_SPARSE_MLA_MAX_HEADS} query heads per rank; got "
            f"num_q_heads={num_q_heads}. Raise the attention TP degree or use "
            "another DSA prefill backend."
        )
    if index_kpool > 1:
        raise ValueError(
            "triton_sparse_mla does not support index_kpool > 1 (the pooled "
            f"indexer appends tail tokens to topk_indices); got {index_kpool}. "
            "Use flashmla_sparse, which reroutes the tail."
        )
    if union not in (0, 2, 4):
        raise ValueError(f"--dsa-triton-union must be 0, 2 or 4; got {union}.")
    if union:
        # tl.arange needs a power of two and tl.dot needs M >= 16; the tuned
        # union tiles stop at 32 rows.
        rows = num_q_heads * union
        if rows < 16 or rows > 32 or rows & (rows - 1):
            raise ValueError(
                f"--dsa-triton-union {union} needs num_q_heads * union to be a "
                f"power of two in [16, 32] (the union mma tile); got "
                f"num_q_heads={num_q_heads}, i.e. {rows} rows. Use a different "
                "group size or disable union."
            )


def _resolve_dsa_triton_union(*, union: int, deterministic: bool) -> int:
    # Union makes a token's output depend on which tokens share its group and
    # on the T % G tail, which breaks the batch invariance deterministic
    # inference promises.
    if union and deterministic:
        logger.warning(
            "--dsa-triton-union %d is disabled under "
            "--enable-deterministic-inference: the union path makes a token's "
            "output depend on its batch neighbours.",
            union,
        )
        return 0
    return union


def _validate_flashmla_sparse_q8_backend(
    *,
    prefill_impl: str,
    decode_impl: str,
    kv_cache_dtype: torch.dtype,
    kv_cache_store_fp8: bool,
    qk_rope_head_dim: int,
    device_sm_major: int,
    hisparse_enabled: bool = False,
    mixed_chunk_enabled: bool = False,
) -> None:
    # flashmla_sparse_q8 casts q and KV to fp8 per call, so the KV cache may be
    # bfloat16 or fp8_e4m3.
    if prefill_impl == "flashmla_sparse_q8":
        if kv_cache_dtype not in (torch.bfloat16, torch.float8_e4m3fn):
            raise ValueError(
                "--dsa-prefill-backend flashmla_sparse_q8 computes attention in FP8 "
                "and reads a bfloat16 or fp8_e4m3 KV cache; "
                f"got kv_cache_dtype={kv_cache_dtype}."
            )
        # Not supported yet: an fp8_e4m3 pool on a NoPE model has not been validated
        # through the q8 prefix gather, and the KPool tail guard stays closed for
        # fp8 pools.
        if kv_cache_store_fp8 and qk_rope_head_dim == 0:
            raise ValueError(
                "--dsa-prefill-backend flashmla_sparse_q8 does not support an "
                "fp8_e4m3 KV cache for NoPE MLA models (qk_rope_head_dim=0) yet; use "
                "--kv-cache-dtype bfloat16."
            )
        # An fp8 dtype that is NOT stored packed leaves the pool in the raw
        # 576-dim layout, which the bf16 prefix gather cannot read; without this
        # the failure is a message-less assert on the first prefix extend.
        if kv_cache_dtype == torch.float8_e4m3fn and not kv_cache_store_fp8:
            raise ValueError(
                "--dsa-prefill-backend flashmla_sparse_q8 requires either a "
                "bfloat16 KV cache or the packed fp8_e4m3 pool; got an unpacked "
                "fp8_e4m3 pool (a trtllm backend keeps the raw layout). Use "
                "--kv-cache-dtype bfloat16."
            )
        if device_sm_major != 9:
            raise ValueError(
                "--dsa-prefill-backend flashmla_sparse_q8 is SM90-only; got compute "
                f"capability sm_{device_sm_major}x."
            )
        # A mixed batch takes the PAGED top-k transform, which belongs to the
        # bf16 kernel. forward_extend refuses it, but the flag is readable here,
        # so the refusal belongs at launch rather than on the first mixed batch
        # formed under load.
        if mixed_chunk_enabled:
            raise ValueError(
                "--dsa-prefill-backend flashmla_sparse_q8 does not support "
                "--enable-mixed-chunk: q8 prefill runs on RAGGED extend batches "
                "only."
            )
        # The q8 route hands top-k to the kernel as ragged ids and never binds the
        # page table HiSparse would translate, so the two cannot be combined.
        if hisparse_enabled:
            raise ValueError(
                "--dsa-prefill-backend flashmla_sparse_q8 is not supported together "
                "with HiSparse: the q8 path consumes top-k as ragged ids and does "
                "not carry the HiSparse page translation."
            )
    if decode_impl == "flashmla_sparse_q8":
        raise ValueError(
            "--dsa-decode-backend flashmla_sparse_q8 is not supported: "
            "flashmla_sparse_q8 is a prefill-only backend. Pair it with a decode "
            "backend that reads the KV cache dtype (flashmla_kv for fp8_e4m3; "
            "tilelang or fa3 for bfloat16)."
        )


_replay_metadata_streams: dict = {}


def _replay_metadata_side_stream() -> torch.cuda.Stream:
    """The side stream forked from the current one at this point."""
    main = torch.cuda.current_stream()
    side = _replay_metadata_streams.get(main.device)
    if side is None:
        side = _replay_metadata_streams[main.device] = torch.cuda.Stream(
            device=main.device
        )
    side.wait_stream(main)
    return side


def _run_on(side: torch.cuda.Stream, write: Callable[[], None]) -> torch.cuda.Event:
    with torch.cuda.stream(side):
        write()
    ready = torch.cuda.Event()
    ready.record(side)
    return ready


def _fork_replay_metadata(write: Callable[[], None]) -> torch.cuda.Event:
    """Run ``write`` (replay-metadata device work) on a side stream forked from the
    current one; return the event its readers wait on. Under capture this records a
    parallel branch of the graph."""
    return _run_on(_replay_metadata_side_stream(), write)


class DeepseekSparseAttnBackend(
    DSAMetadataManagementMixin,
    DeepseekSparseAttnBackendKPoolMixin,
    DeepseekSparseAttnBackendMTPPrecomputeMixin,
    AttentionBackend,
):
    # kv_indptr/qo_indptr are preallocated at (req pool + 1); an extend batch
    # can never carry more seqs than the pool.
    extend_dummy_seqs_capped_by_req_pool: bool = True
    # Decode/verify/draft graph replay rebuilds metadata from static buffers
    # (page-table width) and never reads seq_lens_cpu / seq_lens_sum; opt out of
    # the D2H sync. The eager fallback derives lengths from GPU seq_lens, and the
    # KPool indexer reads the host mirror only for extend, which always has it.
    needs_cpu_seq_lens: bool = False
    # init_cuda_graph_state sizes this for every backend, but only the TRT-LLM
    # branch of __init__ allocates one.
    _multi_ctas_kv_counter_buffer: Optional[torch.Tensor] = None
    # The qlen x qlen chain mask of SGLANG_OPT_DSA_CHAIN_VERIFY_TREE (never read:
    # sparse MLA masks the verify rows by position); None keeps the FULL_MASK build.
    _verify_mask: Optional[VerifyMask] = None
    # Event of the forked in-graph replay metadata (SGLANG_OPT_DSA_DE_META_IN_GRAPH)
    # that the forward's first metadata reader waits on.
    _replay_metadata_ready: Optional[torch.cuda.Event] = None
    # SGLANG_OPT_DSA_META_FORK_LATE: the branch forked at the graph head whose kernels
    # are enqueued at the first reader, so the graph front's nodes come first.
    _pending_metadata: Optional[tuple] = None

    def _call_flash_mla_sparse_fwd(self, **kwargs):
        from sglang.kernels.ops.attention.flash_mla_interface import (
            flash_mla_sparse_fwd,
        )

        return flash_mla_sparse_fwd(**kwargs)

    def _call_flash_mla_with_kvcache(self, **kwargs):
        from sglang.kernels.ops.attention.flash_mla_interface import (
            flash_mla_with_kvcache,
        )

        return flash_mla_with_kvcache(**kwargs)

    def _call_get_mla_metadata(self, **kwargs):
        from sglang.kernels.ops.attention.flash_mla_interface import get_mla_metadata

        return get_mla_metadata(**kwargs)

    def __init__(
        self,
        model_runner: ModelRunner,
        skip_prefill: bool = False,
        speculative_step_id=0,
        topk=0,
        speculative_num_steps=0,
        seed_dsa_topk_from_draft_extend: bool = False,
    ):
        super().__init__()
        self.forward_metadata: DSAMetadata
        self.device = model_runner.device
        assert isinstance(model_runner.page_size, int)
        self.num_splits = (
            1 if get_exec().deterministic.enable_deterministic_inference else 0
        )
        hf_config = model_runner.model_config.hf_config
        self.use_dsa = is_deepseek_dsa(hf_config)
        assert self.use_dsa, "DSA backend only supports DeepSeek DSA"
        self.dsa_kv_cache_store_fp8 = (
            model_runner.token_to_kv_pool.dsa_kv_cache_store_fp8
        )
        self.kv_scale_ue8m0 = model_runner.token_to_kv_pool.kv_scale_ue8m0
        self.dsa_index_topk = get_dsa_index_topk(hf_config)
        self.dsa_packed_extend_topk = _is_hip or is_kimi_k31(hf_config)
        self.dsa_index_kpool = get_dsa_index_kpool(hf_config)
        self.physical_page_size = model_runner.page_size // self.dsa_index_kpool
        self.dsa_shards_index_k = dsa_shards_index_k()
        if model_runner.is_draft_worker and not dsa_draft_shards_under_dcp(
            model_runner.model_config.hf_config, get_parallel().attn_dcp_size
        ):
            self.attn_dcp_size, self.attn_dcp_rank = 1, 0
        else:
            self.attn_dcp_size = get_parallel().attn_dcp_size
            self.attn_dcp_rank = get_parallel().attn_dcp_rank
        sharded_dcp_size = self.attn_dcp_size if self.dsa_shards_index_k else 1
        self.real_page_span = self.physical_page_size * sharded_dcp_size
        if self.dsa_shards_index_k and self.dsa_index_kpool > 1:
            raise ValueError("DSA index kpool does not support --dcp-size > 1.")
        self._init_kpool_metadata_fusion()
        self.max_context_len = model_runner.model_config.context_len
        self._is_draft_worker = model_runner.is_draft_worker
        self._skip_prefill = skip_prefill
        # (forward mode, bs) whose captured graph records the replay metadata.
        self._metadata_recorded_in_graph: set = set()
        self._memory_saver_adapter = TorchMemorySaverAdapter.create(
            enable=get_exec().features.enable_memory_saver
            and envs.SGLANG_MEMORY_SAVER_CUDA_GRAPH.get()
        )
        self.local_num_q_heads = (
            model_runner.model_config.num_attention_heads // get_parallel().attn_tp_size
        )
        self.num_q_heads = self.local_num_q_heads * sharded_dcp_size
        self.num_dcp_q_heads = self.local_num_q_heads * self.attn_dcp_size
        self._dcp_page_table_cache = DcpPageTableCache()
        self.kv_cache_dim = model_runner.token_to_kv_pool.kv_cache_dim
        self.qk_nope_head_dim = model_runner.model_config.qk_nope_head_dim
        self.kv_lora_rank = model_runner.model_config.kv_lora_rank
        self.qk_rope_head_dim = model_runner.model_config.qk_rope_head_dim
        from sglang.srt.mem_cache.memory_pool import (
            DSAFp8RopeRecordTokenToKVPool,
            DSATRTRowNVFP4TokenToKVPool,
        )

        self.d_nvfp4_trtrow = isinstance(
            model_runner.token_to_kv_pool, DSATRTRowNVFP4TokenToKVPool
        )
        # SGLANG_DSA_D576_INPLACE: the fused writer fills 352-byte records and PrimTS
        # reads them in place (no dedup gather, no FP8 scratch).
        self.d576_inplace = isinstance(
            model_runner.token_to_kv_pool, DSAFp8RopeRecordTokenToKVPool
        )
        if is_float4_e2m1fn_x2(model_runner.kv_cache_dtype):
            from sglang.kernels.ops.attention.dsa.nvfp4_mla_cache import (
                preload_nvfp4_mla_gather,
            )

            # The pool's kv_cache_dim is its packed row width; attention reads the
            # dequantized FP8 rows of the full MLA width.
            self.kv_cache_dim = self.kv_lora_rank + self.qk_rope_head_dim
            # Build the gather at startup: prefill runs it eagerly from the first
            # request, decode inside graph capture.
            preload_nvfp4_mla_gather(device=self.device, head_dim=self.kv_cache_dim)
        elif self.d_nvfp4_trtrow:
            # Attention reads the gathered FP8 scratch at the full MLA width.
            self.kv_cache_dim = self.kv_lora_rank + self.qk_rope_head_dim
        # FlashMLA cannot tell the 528 B/token zero-RoPE cache from V4.1 by shape.
        self.flashmla_kv_format = "V32_NO_ROPE" if self.qk_rope_head_dim == 0 else "V32"

        assert model_runner.req_to_token_pool is not None
        self.req_to_token_pool = model_runner.req_to_token_pool
        self.token_to_kv_pool = model_runner.token_to_kv_pool
        self._kv_shard_pool = get_kv_shard_pool(self.token_to_kv_pool)
        self.hisparse_coordinator = model_runner.hisparse_coordinator
        self.req_to_token = model_runner.req_to_token_pool.req_to_token

        self.use_mha: bool = False
        # Dense MHA expands prefix KV outside the DSA metadata path. Keep
        # sharded prefill on the sparse kernels with explicit scratch addresses.
        self.supports_mha_one_shot: bool = (
            self.attn_dcp_size == 1 or self.dsa_shards_index_k
        ) and self._kv_shard_pool is None
        self.dsa_prefill_impl: _DSA_IMPL_T = get_exec().kernel.dsa_prefill_backend
        self.dsa_decode_impl: _DSA_IMPL_T = get_exec().kernel.dsa_decode_backend
        if (
            not _is_hip
            and self.token_to_kv_pool.dtype == torch.float8_e4m3fn
            and not self.dsa_kv_cache_store_fp8
            and "tilelang" in (self.dsa_prefill_impl, self.dsa_decode_impl)
        ):
            # The one-shot FP8 dequantizers require scaled KV rows; TileLang
            # consumes raw FP8 KV without per-block scales.
            self.supports_mha_one_shot = False
        # Opt-in exact fast path for the Triton sparse-MLA prefill kernel.
        self.dsa_triton_union: int = _resolve_dsa_triton_union(
            union=get_exec().kernel.dsa_triton_union,
            deterministic=get_exec().deterministic.enable_deterministic_inference,
        )
        self.dsa_topk_backend: DSATopKBackend = DSATopKBackend.resolve(model_runner)
        if self.num_q_heads <= 64:
            self.flashmla_kv_num_q_heads = 64
        elif self.num_q_heads <= 128:
            self.flashmla_kv_num_q_heads = 128
        else:
            # Keep original head count if it exceeds current padded variants.
            self.flashmla_kv_num_q_heads = self.num_q_heads
        if self.local_num_q_heads <= 64:
            self.flashmla_kv_num_q_heads_prefill = 64
        elif self.local_num_q_heads <= 128:
            self.flashmla_kv_num_q_heads_prefill = 128
        else:
            self.flashmla_kv_num_q_heads_prefill = self.local_num_q_heads
        self.enable_auto_select_prefill_impl = self.dsa_prefill_impl == "flashmla_auto"
        self._sink_pad_cache: dict[tuple[int, int], torch.Tensor] = {}
        # Keep graph-captured buffers alive per stream.
        self._triton_sparse_mla_workspaces: dict[
            int, list[tuple[torch.Tensor, torch.Tensor]]
        ] = {}

        # Hoisted per-call imports of set_dsa_prefill_impl. Module-scope
        # imports would cycle through model_executor (which imports the
        # attention backends); backend init runs after those modules are
        # fully imported, so binding the function refs here is cycle-safe.
        from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.context import (
            is_in_breakable_cuda_graph,
        )
        from sglang.srt.model_executor.runner_backend_utils.tc_piecewise_cuda_graph import (
            is_in_tc_piecewise_cuda_graph,
        )
        from sglang.srt.utils import get_device_sm, is_blackwell

        self._is_in_breakable_cuda_graph = is_in_breakable_cuda_graph
        self._is_in_tc_piecewise_cuda_graph = is_in_tc_piecewise_cuda_graph
        self._get_device_sm = get_device_sm
        self._is_blackwell = is_blackwell

        self._arange_buf = torch.arange(16384, device=self.device, dtype=torch.int32)

        if _is_hip:
            max_bs = model_runner.req_to_token_pool.size

            self.kv_indptr = torch.zeros(
                (max_bs + 1,), dtype=torch.int32, device=model_runner.device
            )

            self.kv_indices = torch.zeros(
                max_bs * self.dsa_index_topk,
                dtype=torch.int32,
                device=self.device,
            )
            # Aiter mla_decode_fwd supports num_heads multiples of 16 in range [16, 128].
            # For models with fewer heads per GPU (e.g. GLM-5 64 heads / TP8 = 8), need to pad the heads to 16.
            self.need_pad_heads = self.num_q_heads < 16
            self.head_repeat_factor = (
                16 // self.num_q_heads if self.num_q_heads < 16 else 1
            )
            self.num_head_padded = self.num_q_heads * self.head_repeat_factor
            self.aiter_dsa_max_split_per_batch = 64
            self.aiter_dsa_metadata_capacity = 0
            self.aiter_dsa_metadata_max_seqlen_q = 0
            self.aiter_dsa_metadata_q_dtype = None
            self.aiter_dsa_metadata_kv_dtype = None
            self.aiter_dsa_kv_last_page_lens = None
            self.aiter_dsa_work_metadata = None
            self.aiter_dsa_identity_scale = torch.ones(
                (), dtype=torch.float32, device=self.device
            )

            if (
                self.dsa_prefill_impl == "aiter" or self.dsa_decode_impl == "aiter"
            ) and model_runner.kv_cache_dtype == fp8_dtype:
                self._ensure_aiter_dsa_decode_metadata_buffer(
                    max_seqlen_q=1,
                    batch_size=max_bs,
                    q_dtype=torch.bfloat16,
                    kv_dtype=fp8_dtype,
                )

        # Speculative decoding
        self.topk = get_spec().speculative_eagle_topk or 0
        self.speculative_num_steps = speculative_num_steps
        self.speculative_num_draft_tokens = get_spec().speculative_num_draft_tokens
        self.speculative_step_id = speculative_step_id
        self._side_meta_stage: Optional[SideMetadataStage] = None
        self.use_fused_topk = should_use_dsa_fused_topk(seed_dsa_topk_from_draft_extend)
        if envs.SGLANG_DSA_FUSE_TOPK.get() and not self.use_fused_topk:
            print_warning_once(
                "Disabling fused DSA top-k for IndexShare under PD disaggregation."
            )
        if self.dsa_shards_index_k:
            max_rows = max(model_runner.max_running_requests, 1) * (
                self.speculative_num_draft_tokens or 1
            )
            # The fused merge returns only this rank's slots; top-k capture needs all.
            if (
                get_exec().features.enable_return_indexer_topk
                or not init_dcp_topk_merge(max_rows, self.dsa_index_topk)
            ):
                init_dcp_candidate_all_gather(max_rows, self.dsa_index_topk)

        if _is_xpu:
            self.device_capability = (0, 0)
        else:
            self.device_capability = torch.cuda.get_device_capability()
        self.device_sm_major = self.device_capability[0]
        self.kv_cache_dtype = model_runner.kv_cache_dtype

        # Unsupported flashmla_sparse_q8 configs must fail at launch, not mid-forward.
        _validate_flashmla_sparse_q8_backend(
            prefill_impl=self.dsa_prefill_impl,
            decode_impl=self.dsa_decode_impl,
            kv_cache_dtype=self.kv_cache_dtype,
            kv_cache_store_fp8=self.dsa_kv_cache_store_fp8,
            qk_rope_head_dim=self.qk_rope_head_dim,
            device_sm_major=self.device_sm_major,
            hisparse_enabled=self.hisparse_coordinator is not None,
            mixed_chunk_enabled=get_schedule().enable_mixed_chunk,
        )

        if self.dsa_prefill_impl == "triton_sparse_mla":
            _validate_triton_sparse_mla_backend(
                device_sm_major=self.device_sm_major,
                num_q_heads=self.num_q_heads,
                union=self.dsa_triton_union,
                index_kpool=self.dsa_index_kpool,
            )

        # Q8KV8 per-call device-tensor caches, populated lazily on the first
        # Q8KV8 dispatch (no-ops for other backends).
        self._q8kv8_identity_scale: Optional[torch.Tensor] = None
        self._q8kv8_qpad_buf: Optional[torch.Tensor] = None
        # Grow-only -1-filled top-k pad buffer; see _pad_topk_width_buffered.
        self._q8kv8_topk_pad_buf: Optional[torch.Tensor] = None
        self._q8kv8_topk_pad_width: Optional[int] = None
        # Persistent (grow-only) fp8 KV destination for the Q8KV8 prefill
        # gather: [capacity_rows, 576].  Avoids a fresh torch.zeros
        # (alloc + full-buffer FillFunctor) per layer per call; only the
        # `topk` -1-sentinel landing-pad rows need zeroing each call, and
        # the gather kernel fuses that in.  Same single-stream reuse
        # argument as `_q8kv8_qpad_buf`.
        self._q8kv8_kv_buf: Optional[torch.Tensor] = None
        # Per-row valid-topk early-exit: rows whose topk indices end in a -1
        # pad run skip whole topk blocks in-kernel.
        self._q8kv8_topk_length_enabled: bool = True
        # Persistent (grow-only) kernel-output buffers (out/max_logits/lse).
        self._q8kv8_out_bufs: Optional[tuple] = None
        # Fused non-prefix KV prep (cast-concat k/k_rope directly into the
        # fp8 buffer; SGLANG_ENABLE_DSA_Q8KV8_KV_CAT_FUSION).
        self._q8kv8_kv_cat_fusion: bool = (
            envs.SGLANG_ENABLE_DSA_Q8KV8_KV_CAT_FUSION.get()
        )

        # Born-fp8 q handshake (SGLANG_ENABLE_DSA_Q8KV8_BORN_FP8_Q): when the
        # model's q-prep decides (via q8kv8_born_fp8_q_eligible) that this
        # batch's forward_extend is guaranteed to hit
        # _forward_flashmla_sparse_q8kv8, it writes the padded fp8 q directly
        # (fused absorbed-bmm + concat + cast) into _q8kv8_born_q_buf and
        # stashes (num_tokens, layer_id); the helper consumes the stash
        # instead of rebuilding q_fp8.  Same single-stream reuse argument as
        # _q8kv8_qpad_buf.  The bf16 q that flows through the attention API in
        # that mode is a NaN-poisoned sentinel: any code path that reads it by
        # mistake fails loudly instead of producing silently wrong output.
        self._q8kv8_born_q_buf: Optional[torch.Tensor] = None
        self._q8kv8_born_q_stash: Optional[Tuple[int, int]] = None
        self._q8kv8_born_q_sentinel: Optional[torch.Tensor] = None
        self._q8kv8_born_q_tbo = get_exec().overlap.enable_two_batch_overlap

        # Per-stream, grow-only compact FP8 outputs for the NVFP4 generation
        # gather. Every attention layer reuses the same storage in stream order;
        # keying by stream keeps TBO and CUDA Graph capture streams independent.
        self._nvfp4_generation_scratch: dict[
            int, tuple[torch.Tensor, torch.Tensor]
        ] = {}
        self._nvfp4_cuda_graph_scratch: Optional[tuple[torch.Tensor, torch.Tensor]] = (
            None
        )
        # Without two-batch overlap every forward runs on the stream the graphs
        # replay on, so eager forwards can borrow the graph scratch.
        self._nvfp4_eager_borrows_graph_scratch = (
            not get_exec().overlap.enable_two_batch_overlap
        )
        # (weakref to forward_batch, layer_id, compaction) of the last prefill
        # gather; a shared-top-k layer reuses its predecessor's compaction.
        self._nvfp4_context_compaction: Optional[tuple] = None
        # (metadata, plan) of the last SGLANG_DSA_P_LOGICAL_GATHER plan; one per forward.
        self._nvfp4_logical_plan_cache: Optional[tuple] = None
        # (metadata, copy with page_table_1 = the plan's logical table) for the fused top-k.
        self._nvfp4_logical_indexer_metadata: Optional[tuple] = None
        # metadata of the last forward whose compaction count was logged.
        self._nvfp4_compaction_logged_for: Optional[object] = None
        self._nvfp4_layer_skips_topk = (
            functools.partial(dsa_layer_skips_topk, hf_config)
            if is_float4_e2m1fn_x2(model_runner.kv_cache_dtype)
            else None
        )

        from sglang.kernels.ops.attention.flash_mla_sm120 import (
            _validate_flashinfer_sparse_mla_backend,
        )

        uses_flashinfer_sparse_mla = _validate_flashinfer_sparse_mla_backend(
            model_arch=model_runner.model_config.hf_config.architectures[0],
            device_sm_major=self.device_sm_major,
            kv_cache_dtype=self.kv_cache_dtype,
            prefill_impl=self.dsa_prefill_impl,
            decode_impl=self.dsa_decode_impl,
        )

        if uses_flashinfer_sparse_mla:
            self.workspace_buffer = get_buffer(
                "dsa_flashinfer_sparse_mla_workspace",
                lambda: torch.zeros(
                    envs.SGLANG_FLASHINFER_WORKSPACE_SIZE.get(),
                    dtype=torch.uint8,
                    device=model_runner.device,
                ),
            )
        # Allocate global workspace buffer for TRT-LLM kernels (ragged attention on SM100/B200, or trtllm decode).
        # These come from flashinfer, which is CUDA-only, so the SM major alone
        # cannot gate them: ROCm gfx1250 also reports compute capability (12, 5).
        elif _is_cuda and (
            self.device_sm_major == 10 or self.dsa_decode_impl == "trtllm"
        ):
            self.workspace_buffer = get_buffer(
                "dsa_trtllm_workspace",
                lambda: torch.empty(
                    envs.SGLANG_FLASHINFER_WORKSPACE_SIZE.get()
                    * (1 if self.dsa_shards_index_k else self.attn_dcp_size),
                    dtype=torch.uint8,
                    device=model_runner.device,
                ),
            )
            self._multi_ctas_kv_counter_buffer = (
                make_persistent_multi_ctas_kv_counter_buffer(
                    torch.device(self.device),
                    self.num_dcp_q_heads,
                    max_batch_size=model_runner.max_running_requests,
                )
            )
        else:
            self.workspace_buffer = None

    def _make_aiter_dsa_decode_metadata_buffer(
        self,
        max_seqlen_q: int,
        batch_size: int,
        q_dtype: torch.dtype,
        kv_dtype: torch.dtype,
    ):
        (
            (work_metadata_size, work_metadata_type),
            (work_indptr_size, work_indptr_type),
            (work_info_set_size, work_info_set_type),
            (reduce_indptr_size, reduce_indptr_type),
            (reduce_final_map_size, reduce_final_map_type),
            (reduce_partial_map_size, reduce_partial_map_type),
        ) = get_mla_metadata_info_v1(
            batch_size,
            max_seqlen_q,
            self.num_head_padded,
            q_dtype,
            kv_dtype,
            is_sparse=True,
            fast_mode=True,
            intra_batch_mode=False,
        )

        return (
            torch.empty(
                work_metadata_size, dtype=work_metadata_type, device=self.device
            ),
            torch.empty(work_indptr_size, dtype=work_indptr_type, device=self.device),
            torch.empty(
                work_info_set_size, dtype=work_info_set_type, device=self.device
            ),
            torch.empty(
                reduce_indptr_size, dtype=reduce_indptr_type, device=self.device
            ),
            torch.empty(
                reduce_final_map_size, dtype=reduce_final_map_type, device=self.device
            ),
            torch.empty(
                reduce_partial_map_size,
                dtype=reduce_partial_map_type,
                device=self.device,
            ),
        )

    def _ensure_aiter_dsa_decode_metadata_buffer(
        self,
        max_seqlen_q: int,
        batch_size: int,
        q_dtype: torch.dtype,
        kv_dtype: torch.dtype,
    ) -> None:
        if (
            self.aiter_dsa_work_metadata is not None
            and self.aiter_dsa_metadata_capacity >= batch_size
            and self.aiter_dsa_metadata_max_seqlen_q == max_seqlen_q
            and self.aiter_dsa_metadata_q_dtype == q_dtype
            and self.aiter_dsa_metadata_kv_dtype == kv_dtype
        ):
            return

        (
            self.aiter_dsa_work_metadata,
            self.aiter_dsa_work_indptr,
            self.aiter_dsa_work_info_set,
            self.aiter_dsa_reduce_indptr,
            self.aiter_dsa_reduce_final_map,
            self.aiter_dsa_reduce_partial_map,
        ) = self._make_aiter_dsa_decode_metadata_buffer(
            max_seqlen_q=max_seqlen_q,
            batch_size=batch_size,
            q_dtype=q_dtype,
            kv_dtype=kv_dtype,
        )
        self.aiter_dsa_kv_last_page_lens = torch.ones(
            (batch_size,), dtype=torch.int32, device=self.device
        )
        self.aiter_dsa_metadata_capacity = batch_size
        self.aiter_dsa_metadata_max_seqlen_q = max_seqlen_q
        self.aiter_dsa_metadata_q_dtype = q_dtype
        self.aiter_dsa_metadata_kv_dtype = kv_dtype

    def _prepare_aiter_dsa_decode_metadata(
        self,
        qo_indptr: torch.Tensor,
        kv_indptr: torch.Tensor,
        bs: int,
        max_seqlen_q: int,
        q_dtype: torch.dtype,
        kv_dtype: torch.dtype,
    ) -> dict:
        kv_indptr = kv_indptr[: bs + 1]
        self._ensure_aiter_dsa_decode_metadata_buffer(
            max_seqlen_q=max_seqlen_q,
            batch_size=bs,
            q_dtype=q_dtype,
            kv_dtype=kv_dtype,
        )
        self.aiter_dsa_kv_last_page_lens[:bs].fill_(1)
        kv_last_page_lens = self.aiter_dsa_kv_last_page_lens[:bs]

        get_mla_metadata_v1(
            qo_indptr,
            kv_indptr,
            kv_last_page_lens,
            self.num_head_padded,
            1,
            False,
            self.aiter_dsa_work_metadata,
            self.aiter_dsa_work_info_set,
            self.aiter_dsa_work_indptr,
            self.aiter_dsa_reduce_indptr,
            self.aiter_dsa_reduce_final_map,
            self.aiter_dsa_reduce_partial_map,
            page_size=1,
            kv_granularity=16,
            max_seqlen_qo=max_seqlen_q,
            uni_seqlen_qo=max_seqlen_q,
            fast_mode=True,
            topk=-1,
            max_split_per_batch=self.aiter_dsa_max_split_per_batch,
            intra_batch_mode=False,
            dtype_q=q_dtype,
            dtype_kv=kv_dtype,
        )

        return {
            "kv_last_page_lens": kv_last_page_lens,
            "work_meta_data": self.aiter_dsa_work_metadata,
            "work_indptr": self.aiter_dsa_work_indptr,
            "work_info_set": self.aiter_dsa_work_info_set,
            "reduce_indptr": self.aiter_dsa_reduce_indptr,
            "reduce_final_map": self.aiter_dsa_reduce_final_map,
            "reduce_partial_map": self.aiter_dsa_reduce_partial_map,
        }

    def _pad_trtllm_sparse_page_table(
        self, page_table_1: torch.Tensor
    ) -> Tuple[torch.Tensor, int]:
        sparse_mla_top_k = page_table_1.shape[1]
        padded_top_k = ((sparse_mla_top_k + 3) // 4) * 4
        if padded_top_k == sparse_mla_top_k:
            return page_table_1, sparse_mla_top_k
        padding = torch.full(
            (page_table_1.shape[0], padded_top_k - sparse_mla_top_k),
            -1,
            dtype=page_table_1.dtype,
            device=page_table_1.device,
        )
        return torch.cat([page_table_1, padding], dim=1), padded_top_k

    def _build_paged_mqa_schedule_2d_ctx_lens(
        self,
        forward_mode: ForwardMode,
        cache_seqlens_int32: torch.Tensor,
        seqlens_expanded: torch.Tensor,
        batch_size: int,
    ) -> torch.Tensor:
        # target_verify with next_n>=2 uses DG-native q=[B,next_n,H,D] which
        # needs a [B, next_n] schedule; everything else stays per-token.
        # TODO: SM90 supports DG-native next_n in {1,2} too — enable once
        # validated; for now DG-native is SM100+ only.
        next_n = self.speculative_num_draft_tokens
        # Draft extend v2 extends every request by exactly next_n tokens; the row
        # count check keeps this layout in step with the indexer's (B, next_n) gate.
        # DCP-sharded index-K keeps its per-token draft-extend lens.
        native_mode = forward_mode.is_target_verify() or (
            forward_mode.is_draft_extend_v2()
            and envs.SGLANG_OPT_DSA_DRAFT_EXTEND_NATIVE_MQA_LOGITS.get()
            and not self.dsa_shards_index_k
            and seqlens_expanded.numel() == batch_size * next_n
        )
        dg_native_verify = (
            native_mode
            and next_n
            and next_n >= 2
            and get_platform().is_sm100
            and not envs.SGLANG_FP8_PAGED_MQA_LOGITS_TORCH.get()
        )
        if forward_mode.is_target_verify() and self.dsa_shards_index_k:
            lens = _to_2d_context_lens(seqlens_expanded, batch_size)
            if dg_native_verify and lens.numel() == batch_size * next_n:
                lens = lens.view(batch_size, next_n)
            return self._dcp_local_ctx_lens(lens)
        if dg_native_verify:
            return cache_seqlens_int32.view(-1, 1).expand(-1, next_n).contiguous()
        if forward_mode.is_target_verify() or forward_mode.is_draft_extend_v2():
            return _to_2d_context_lens(seqlens_expanded, batch_size)
        return self._dcp_local_ctx_lens(
            _to_2d_context_lens(cache_seqlens_int32, batch_size)
        )

    def _dcp_local_ctx_lens(self, ctx_lens: torch.Tensor) -> torch.Tensor:
        if not self.dsa_shards_index_k:
            return ctx_lens
        return get_dcp_lens(ctx_lens, self.attn_dcp_size, self.attn_dcp_rank).to(
            ctx_lens.dtype
        )

    def _build_cap8_paged_mqa_metadata(self, context_lens):
        if (
            not envs.SGLANG_DSA_DECODE_CAP8_LOGITS.get()
            or context_lens is None
            or context_lens.dim() != 2
            or context_lens.shape[1] not in (6, 7, 8)
            or self.dsa_shards_index_k
            or self.dsa_index_kpool != 1
        ):
            return None, None
        # Build once per forward, shared by all indexer layers. Per-query
        # causal masking stays in the unchanged downstream expanded lengths.
        lengths = context_lens[:, -1].contiguous()
        schedule = resolve_paged_mqa_logits_metadata_fn()(
            lengths[:, None], 64, resolve_num_sms()
        )
        return lengths, schedule

    def _refresh_paged_mqa_schedule_metadata(
        self,
        metadata: DSAMetadata,
        seqlens_32_2d: torch.Tensor,
    ) -> None:
        new_schedule = resolve_paged_mqa_logits_metadata_fn()(
            seqlens_32_2d, 64, resolve_num_sms()
        )
        if metadata.paged_mqa_schedule_metadata is None:
            object.__setattr__(metadata, "paged_mqa_schedule_metadata", new_schedule)
        else:
            metadata.paged_mqa_schedule_metadata.copy_(new_schedule)
        if envs.SGLANG_DSA_DECODE_CAP8_LOGITS.get():
            lengths, schedule = self._build_cap8_paged_mqa_metadata(seqlens_32_2d)
            for name, value in (
                ("cap8_paged_mqa_context_lens", lengths),
                ("cap8_paged_mqa_schedule_metadata", schedule),
            ):
                if value is not None:
                    current = getattr(metadata, name)
                    if current is None:
                        object.__setattr__(metadata, name, value)
                    else:
                        current.copy_(value)

    def _build_topk_v2_plan(
        self, seqlens_expanded: torch.Tensor
    ) -> Optional[torch.Tensor]:
        # Preprocess the folded top-k v2 plan once per forward (shared across
        # layers), at metadata-build time, from the same seqlens the transform
        # receives as `lengths` (dsa_seqlens_expanded). This must cover EVERY shape
        # that dispatches to `_topk_transform_v2_paged` -- decode, MTP target-verify
        # / draft-extend, and packed PAGED extend, whose expanded row count is what
        # v2 sees -- otherwise the helper's plan-present assertion fires. None only
        # when the SGL v2 path is disabled; such metadata is never dispatched to v2.
        if not self.dsa_topk_backend.should_use_topk_v2():
            return None
        from sglang.kernels.ops.attention.dsv4.topk import plan_topk_v2

        return plan_topk_v2(seqlens_expanded)

    def _refresh_topk_v2_plan(self, metadata: DSAMetadata) -> None:
        # Refresh the plan in-place under CUDA graph replay so the captured
        # read sees fresh cluster metadata for the replay's decode seq lengths.
        # `copy_` preserves the buffer's data_ptr captured by the graph. None
        # means it was not built (fold disabled / non-decode shape), and such a
        # metadata object is never dispatched to the v2 helper, so there is
        # nothing to refresh.
        if metadata.topk_v2_plan is None:
            return
        from sglang.kernels.ops.attention.dsv4.topk import plan_topk_v2

        seqlens = metadata.dsa_seqlens_expanded
        if (
            envs.SGLANG_OPT_DSA_TOPK_PLAN_IN_PLACE.get()
            and metadata.topk_v2_plan.shape[0] == seqlens.shape[0] + 1
        ):
            # The planner writes nothing when the transform takes its small-batch
            # kernel, which reads no plan; the copy then moved uninitialized bytes.
            plan_topk_v2(seqlens, out=metadata.topk_v2_plan)
            return
        metadata.topk_v2_plan.copy_(plan_topk_v2(seqlens))

    def _get_fused_topk_page_table(self, topk_indices: torch.Tensor) -> torch.Tensor:
        if (
            self.dsa_topk_backend.is_sgl_kernel()
            or self.dsa_topk_backend.is_flashinfer()
        ):
            return topk_indices
        raise RuntimeError(
            f"Unsupported {self.dsa_topk_backend = } for SGLANG_DSA_FUSE_TOPK."
        )

    def prepare_mtp_seed_indices(
        self, topk_indices: torch.Tensor, forward_mode: ForwardMode
    ) -> torch.Tensor:
        """Export a seed in the representation consumed by the next draft decode."""
        if (
            not self.use_fused_topk
            or self.get_topk_transform_method(forward_mode)
            != TopkTransformMethod.RAGGED
        ):
            # PAGED output is already physical; unfused/PD seeds stay request-local.
            return topk_indices

        # Prefill addresses concatenated logical KV, but fused draft decode
        # consumes allocator-local physical slots. Leave prefill's input intact.
        self._join_replay_metadata()
        metadata = self.forward_metadata
        page_table = metadata.page_table_1_flattened
        if page_table is None:
            # Without a cached prefix attention does not need a flattened table.
            # Build it in the producer indexer's request order for seed export.
            page_table = torch.cat(
                [
                    metadata.page_table_1[i, :length]
                    for i, length in enumerate(metadata.indexer_seq_lens_cpu.tolist())
                ]
            )
        padding = topk_indices == -1
        # index_select rejects invalid indices. Replace only the padding sentinel
        # for the gather, then restore it; never clamp a bad positive index.
        physical_indices = page_table.index_select(
            0, topk_indices.masked_fill(padding, 0).reshape(-1).long()
        ).view_as(topk_indices)
        return physical_indices.masked_fill(padding, -1)

    def get_device_int32_arange(self, length: int) -> torch.Tensor:
        if length > len(self._arange_buf):
            next_pow_of_2 = 1 << (length - 1).bit_length()
            self._arange_buf = torch.arange(
                next_pow_of_2, device=self.device, dtype=torch.int32
            )
        return self._arange_buf[:length]

    def update_verify_buffers_to_fill_after_draft(self, *args, **kwargs):
        return None

    def _graph_page_table_width(self, metadata: DSAMetadata) -> int:
        """Column count to scan req_to_token during graph replay. Reads the wide
        page_table_1 width when present, else req_to_token's width (the wide table
        is dropped for fused decode graphs, see `dsa_drop_wide_page_table`)."""
        if metadata.page_table_1 is not None:
            return metadata.page_table_1.shape[1]
        return self.req_to_token.shape[1]

    def dcp_gather_kv_cache(
        self, kv_cache: torch.Tensor, forward_batch: ForwardBatch, metadata: DSAMetadata
    ) -> torch.Tensor:
        # DCP prefill: the batch's KV rows from all ranks, request after request
        # in position order, padded to whole pages (the ragged top-k layout)
        rows = kv_cache.view(torch.uint8).view(-1, self.kv_cache_dim)
        gathered = dcp_gather_request_rows(
            rows[metadata.dcp_local_kv_rows], forward_batch.seq_lens_cpu
        )
        pad = -gathered.shape[0] % self.physical_page_size
        if pad:
            gathered = torch.cat([gathered, gathered.new_zeros(pad, gathered.shape[1])])
        return gathered.view(kv_cache.dtype)

    def _transform_table_1_to_real(self, page_table: torch.Tensor) -> torch.Tensor:
        page_size = self.real_page_span
        if page_size == 1:
            return page_table
        max_seqlen_k = page_table.shape[1]
        strided_indices = torch.arange(
            0, max_seqlen_k, page_size, device=page_table.device, dtype=torch.int32
        )
        return page_table[:, strided_indices] // page_size

    def stage_side_metadata(self, stage: Optional[SideMetadataStage]) -> None:
        self._side_meta_stage = stage

    def _run_staged_metadata(
        self,
        stage: SideMetadataStage,
        *,
        bs: int,
        forward_mode: ForwardMode,
        spec_info: Optional[SpecInput],
        actual_forward_mode: Optional[ForwardMode],
    ) -> bool:
        """This replay's metadata from the staged inputs on the side stream; the
        main stream waits for it here, before the graph that reads it."""
        rows = stage.seq_lens.shape[0]
        kind = None
        if stage.forward_mode != forward_mode:
            kind, detail = (
                "mode",
                f"staged {stage.forward_mode.name} built {forward_mode.name}",
            )
        elif rows == 0 or rows > bs or stage.req_pool_indices.shape[0] != rows:
            kind, detail = "rows", f"{forward_mode.name} rows {rows} bs {bs}"
        elif rows < bs and self.dsa_index_kpool > 1:
            kind, detail = "padded_kpool", f"{forward_mode.name} rows {rows} bs {bs}"
        elif torch.cuda.is_current_stream_capturing():
            kind, detail = "capture", forward_mode.name
        if kind is not None:
            note_side_metadata_fallback(kind, detail)
            return False
        main = torch.cuda.current_stream()
        side = _meta_side_stream(stage.seq_lens.device)
        side.wait_event(stage.event)
        with torch.cuda.stream(side):
            seq_lens = stage.seq_lens
            req_pool_indices = stage.req_pool_indices
            if stage.seq_lens_offset:
                seq_lens = seq_lens + stage.seq_lens_offset
            if rows < bs:
                # Graph padding as the runners' replay inputs: seq_lens fill value
                # (kpool 1) and req_pool slot 0 past the live rows.
                padded = seq_lens.new_full(
                    (bs,), self.get_cuda_graph_seq_len_fill_value()
                )
                padded[:rows] = seq_lens
                seq_lens = padded
                padded = req_pool_indices.new_zeros((bs,))
                padded[:rows] = req_pool_indices
                req_pool_indices = padded
            self._apply_cuda_graph_metadata(
                bs=bs,
                req_pool_indices=req_pool_indices,
                seq_lens=seq_lens,
                seq_lens_cpu=None,
                forward_mode=forward_mode,
                spec_info=spec_info,
                actual_forward_mode=actual_forward_mode,
            )
            done = torch.cuda.Event()
            done.record(side)
        # Main-stream tensors read on the side stream stay allocated until it is done.
        stage.seq_lens.record_stream(side)
        stage.req_pool_indices.record_stream(side)
        main.wait_event(done)
        if _side_meta_stats["builds"] == 0:
            logger.info(
                "SPEC_META_SIDE_STREAM engaged (%s, bs %d)", forward_mode.name, bs
            )
        _side_meta_stats["builds"] += 1
        _side_meta_stats["padded"] += rows < bs
        return True

    def init_forward_metadata_out_graph(
        self,
        forward_batch: ForwardBatch,
        in_capture: bool = False,
    ):
        key = (forward_batch.forward_mode, forward_batch.batch_size)
        if not in_capture and key in self._metadata_recorded_in_graph:
            # The captured graph rebuilds the device metadata from its static
            # seq_lens / req_pool_indices; only the host-side state is left.
            self.set_dsa_prefill_impl(forward_batch=None)
            self.forward_metadata = self.decode_cuda_graph_metadata[key[1]]
            return
        if in_capture:
            self._metadata_recorded_in_graph.discard(key)
            self._replay_metadata_ready = None
            self._pending_metadata = None
        seq_lens_cpu = (
            forward_batch.seq_lens.cpu() if in_capture else forward_batch.seq_lens_cpu
        )
        self._apply_cuda_graph_metadata(
            bs=forward_batch.batch_size,
            req_pool_indices=forward_batch.req_pool_indices,
            seq_lens=forward_batch.seq_lens,
            seq_lens_cpu=seq_lens_cpu,
            forward_mode=forward_batch.forward_mode,
            spec_info=forward_batch.spec_info,
            out_cache_loc=getattr(forward_batch, "out_cache_loc", None),
            actual_forward_mode=getattr(forward_batch, "actual_forward_mode", None),
        )

        self.init_kernel_metadata(forward_batch)

    @property
    def requires_eager_metadata(self) -> bool:
        return (
            getattr(self.init_kernel_metadata, "__func__", None)
            is not DeepseekSparseAttnBackend.init_kernel_metadata
        )

    def init_kernel_metadata(self, forward_batch: ForwardBatch) -> None:
        """Refresh custom kernel state after eager or out-of-graph metadata setup."""
        pass

    def init_forward_metadata_in_graph(self, forward_batch: ForwardBatch) -> None:
        bs = forward_batch.batch_size
        max_bs = envs.SGLANG_OPT_SPEC_STEP_SEAMS_MAX_BS.get()
        if (
            not self._records_replay_metadata_in_graph(forward_batch.forward_mode)
            or bs not in self.decode_cuda_graph_metadata
            or 0 < max_bs < bs
        ):
            return

        def write_metadata():
            # The eager replay's device work, from the runner's static buffers.
            self._apply_cuda_graph_metadata(
                bs=bs,
                req_pool_indices=forward_batch.req_pool_indices,
                seq_lens=forward_batch.seq_lens,
                seq_lens_cpu=None,
                forward_mode=forward_batch.forward_mode,
                spec_info=forward_batch.spec_info,
                out_cache_loc=forward_batch.out_cache_loc,
            )

        if envs.SGLANG_OPT_DSA_META_FORK_LATE.get():
            # Forked here (no dependency on the front), enqueued at the first reader.
            self._pending_metadata = (_replay_metadata_side_stream(), write_metadata)
            self._replay_metadata_ready = None
        else:
            self._replay_metadata_ready = _fork_replay_metadata(write_metadata)
        if torch.cuda.is_current_stream_capturing():
            self._metadata_recorded_in_graph.add((forward_batch.forward_mode, bs))

    def _records_replay_metadata_in_graph(self, forward_mode: ForwardMode) -> bool:
        """Whether this mode's graph records its replay metadata on a branch beside the
        graph front (bounded grids: bs-only shapes): draft extend with
        SGLANG_OPT_DSA_DE_META_IN_GRAPH, target verify with
        SGLANG_OPT_DSA_TV_META_IN_GRAPH."""
        if not self.dsa_meta_bounded or self.dsa_decode_impl == "flashmla_kv":
            return False
        if forward_mode.is_draft_extend_v2():
            return envs.SGLANG_OPT_DSA_DE_META_IN_GRAPH.get()
        if forward_mode.is_target_verify():
            return envs.SGLANG_OPT_DSA_TV_META_IN_GRAPH.get()
        return False

    def shared_read_ends(self, fm: ForwardMode) -> SharedReadEnds:
        # A forked verify metadata branch may read req_to_token after the graph-head
        # marker; only a post-replay event covers it.
        if fm.is_target_verify() and self._records_replay_metadata_in_graph(fm):
            return SharedReadEnds.POST_REPLAY
        return super().shared_read_ends(fm)

    def join_forward_metadata(self) -> None:
        self._join_replay_metadata()

    def _join_replay_metadata(self) -> None:
        """Order the current stream after the forked replay metadata; every reader
        of forward_metadata calls this first."""
        pending, self._pending_metadata = self._pending_metadata, None
        if pending is not None:
            self._replay_metadata_ready = _run_on(*pending)
        ready = self._replay_metadata_ready
        if ready is not None:
            torch.cuda.current_stream().wait_event(ready)
            self._replay_metadata_ready = None

    def init_forward_metadata(self, forward_batch: ForwardBatch):
        """Init the metadata for a forward pass."""
        self._replay_metadata_ready = None
        self._pending_metadata = None
        batch_size = forward_batch.batch_size
        device = forward_batch.seq_lens.device

        if forward_batch.forward_mode.is_target_verify():
            draft_token_num = self.speculative_num_draft_tokens
        else:
            draft_token_num = 0

        cache_seqlens_int32 = (forward_batch.seq_lens + draft_token_num).to(torch.int32)
        cu_seqlens_k = compute_cu_seqlens(cache_seqlens_int32)
        if forward_batch.seq_lens_cpu is not None:
            max_seqlen_k = int(
                forward_batch.seq_lens_cpu.max().item() + draft_token_num
            )
        else:
            # needs_cpu_seq_lens=False nulls the host mirror for spec-v2 relay
            # batches; graph replay uses the static page-table width, so only this
            # eager (e.g. over-capture-bs) fallback needs a length here.
            max_seqlen_k = int(forward_batch.seq_lens.max().item()) + draft_token_num
        # [b, max_seqlen_k]
        page_table = self.req_to_token_pool.req_to_token[
            forward_batch.req_pool_indices, :max_seqlen_k
        ]

        kv_shard_extend = self._kv_shard_pool is not None and prepare_kv_shard_forward(
            self._kv_shard_pool, self.req_to_token, forward_batch
        )
        indexer_logical_page_table = None

        page_table_1_flattened = None
        topk_indices_offset = None

        # Centralized dispatch: decide all strategies for this batch
        self.set_dsa_prefill_impl(forward_batch)
        dsa_impl_for_batch = (
            self.dsa_decode_impl
            if (
                forward_batch.forward_mode.is_decode_or_idle()
                or forward_batch.forward_mode.is_target_verify()
                or forward_batch.forward_mode.is_draft_extend_v2()
            )
            else self.dsa_prefill_impl
        )
        use_flashmla_kv = (not self.use_mha) and dsa_impl_for_batch == "flashmla_kv"
        topk_transform_method = self.get_topk_transform_method(
            forward_batch.forward_mode
        )
        # Batch indices selected when cp enabled: After splitting multiple sequences,
        # a certain cp rank may not have some of these sequences.
        # We use bs_idx_cpu to mark which sequences are finally selected by the current cp rank,
        # a default value of None indicates that all sequences are selected.
        bs_idx_cpu = None
        # seq_len_cpu of selected sequences
        indexer_seq_lens_cpu = forward_batch.seq_lens_cpu
        indexer_seq_lens = forward_batch.seq_lens
        use_kpool = self.dsa_index_kpool > 1
        if use_kpool:
            assert (
                self.physical_page_size == 64
                and self.physical_page_size % self.dsa_index_kpool == 0
            ), (
                f"kpool path requires page_size == 64 and page_size % pool_size == 0; "
                f"got page_size={self.physical_page_size}, pool_size={self.dsa_index_kpool}."
            )
        kpool_inputs = _KPoolForwardInputs()

        if forward_batch.forward_mode.is_decode_or_idle():
            extend_seq_lens_cpu = [1] * batch_size
            max_seqlen_q = 1
            cu_seqlens_q = self.get_device_int32_arange(batch_size + 1)
            seqlens_expanded = cache_seqlens_int32
        elif forward_batch.forward_mode.is_target_verify():
            max_seqlen_q = 1
            cu_seqlens_q = torch.arange(
                0,
                batch_size * self.speculative_num_draft_tokens + 1,
                1,
                dtype=torch.int32,
                device=device,
            )
            extend_seq_lens_cpu = [self.speculative_num_draft_tokens] * batch_size
            forward_batch.extend_seq_lens_cpu = extend_seq_lens_cpu

            seqlens_expanded = seqlens_expand_triton(
                torch.tensor(extend_seq_lens_cpu, dtype=torch.int32, device=device),
                cache_seqlens_int32,
                self.speculative_num_draft_tokens * batch_size,
                self.speculative_num_draft_tokens,
            )
            page_table = torch.repeat_interleave(
                page_table, repeats=self.speculative_num_draft_tokens, dim=0
            )
        elif forward_batch.forward_mode.is_draft_extend_v2():
            if forward_batch.extend_prefix_lens_cpu is None:
                assert forward_batch.extend_prefix_lens is not None
                forward_batch.extend_prefix_lens_cpu = (
                    forward_batch.extend_prefix_lens.cpu().tolist()
                )
            if forward_batch.seq_lens_cpu is None:
                forward_batch.seq_lens_cpu = forward_batch.seq_lens.cpu()
                forward_batch.seq_lens_sum = int(forward_batch.seq_lens_cpu.sum())
            assert (
                forward_batch.extend_seq_lens_cpu is not None
                and forward_batch.extend_seq_lens is not None
                and forward_batch.extend_prefix_lens_cpu is not None
            ), "All of them must not be None"

            extend_seq_lens_cpu = forward_batch.extend_seq_lens_cpu
            assert forward_batch.extend_seq_lens is not None

            max_seqlen_q = 1
            cu_seqlens_q = torch.arange(
                0,
                forward_batch.extend_num_tokens + 1,
                1,
                dtype=torch.int32,
                device=device,
            )

            seqlens_expanded = seqlens_expand_triton(
                forward_batch.extend_seq_lens,
                cache_seqlens_int32,
                sum(extend_seq_lens_cpu),
                self.speculative_num_draft_tokens,
            )
            if forward_batch.forward_mode.is_draft_extend_v2():
                # DRAFT_EXTEND_V2: V2 worker pre-fills draft KV cache with ALL speculated
                # tokens upfront. All requests extend by the same fixed
                # (speculative_num_draft_tokens). Use scalar to avoid GPU sync.
                page_table = torch.repeat_interleave(
                    page_table, repeats=self.speculative_num_draft_tokens, dim=0
                )
            else:
                # DRAFT_EXTEND: the draft worker extends by (num_correct_drafts + 1)
                # per request after verification. Lengths vary per request based on
                # how many tokens were accepted.
                page_table = torch.repeat_interleave(
                    page_table, repeats=forward_batch.extend_seq_lens, dim=0
                )
        elif forward_batch.forward_mode.is_extend():
            assert (
                forward_batch.extend_seq_lens_cpu is not None
                and forward_batch.extend_seq_lens is not None
                and forward_batch.extend_prefix_lens_cpu is not None
            ), "All of them must not be None"
            extend_seq_lens_cpu = forward_batch.extend_seq_lens_cpu
            assert forward_batch.extend_seq_lens is not None
            extend_seq_lens = forward_batch.extend_seq_lens

            seqlens_expanded = torch.cat(
                [
                    torch.arange(
                        kv_len - qo_len + 1,
                        kv_len + 1,
                        dtype=torch.int32,
                        device=device,
                    )
                    for qo_len, kv_len in zip(
                        forward_batch.extend_seq_lens_cpu,
                        forward_batch.seq_lens_cpu.tolist(),
                        strict=True,
                    )
                ]
            )
            if use_kpool:
                kpool_inputs.full_real_page_table = self._transform_table_1_to_real(
                    page_table
                )
                kpool_inputs.full_seqlens_expanded = seqlens_expanded

            if can_dsa_prefill_cp_interleave(forward_batch):
                strategy = get_cp_strategy()
                seqlens_expanded = strategy.shard_local_tokens(seqlens_expanded)
                extend_seq_lens_cpu, extend_seq_lens, bs_idx_cpu, bs_idx = (
                    strategy.shard_per_request(extend_seq_lens_cpu, extend_seq_lens)
                )
                indexer_seq_lens_cpu = indexer_seq_lens_cpu[bs_idx_cpu]
                indexer_seq_lens = indexer_seq_lens[bs_idx]
                cache_seqlens_int32 = cache_seqlens_int32[bs_idx]
                cu_seqlens_k = compute_cu_seqlens(cache_seqlens_int32)
                max_seqlen_k = (
                    int(indexer_seq_lens_cpu.max().item() + draft_token_num)
                    if len(indexer_seq_lens_cpu) != 0
                    else 0
                )
                page_table = page_table[bs_idx, :max_seqlen_k]

            if kv_shard_extend:
                # Kernels read the gathered prefix/chunk scratch; the indexer
                # pool read takes logical pages and translates them itself.
                indexer_logical_page_table = self._transform_table_1_to_real(page_table)
                page_table = self._kv_shard_pool.translate_loc_to_scratch(
                    page_table
                ).to(page_table.dtype)

            if any(forward_batch.extend_prefix_lens_cpu) or bs_idx_cpu is not None:
                max_seqlen_q = (
                    max(extend_seq_lens_cpu) if len(extend_seq_lens_cpu) != 0 else 1
                )
                cu_seqlens_q = compute_cu_seqlens(extend_seq_lens.to(torch.int32))
            else:
                max_seqlen_q = max_seqlen_k
                cu_seqlens_q = cu_seqlens_k

            # Check if MHA FP8 dequantization is needed
            mha_dequantize_needed = (
                self.use_mha and self.token_to_kv_pool.dtype == torch.float8_e4m3fn
            )
            forward_batch.using_mha_one_shot_fp8_dequant = mha_dequantize_needed

            # page_table_1_flattened is only used when prefix sharing is enabled:
            has_prefix_sharing = any(forward_batch.extend_prefix_lens_cpu)
            if (
                has_prefix_sharing
                and (
                    topk_transform_method == TopkTransformMethod.RAGGED
                    or mha_dequantize_needed
                )
            ) or self.dsa_shards_index_k:
                page_table_1_flattened = torch.cat(
                    [
                        page_table[i, :kv_len]
                        for i, kv_len in enumerate(
                            indexer_seq_lens_cpu.tolist(),
                        )
                    ]
                )
                assert page_table_1_flattened.shape[0] == sum(indexer_seq_lens_cpu), (
                    f"{page_table_1_flattened.shape[0] = } must be the same as {sum(indexer_seq_lens_cpu) = }"
                )

                # Validate indices when logical tokens exceed physical capacity
                # This is likely to be triggered by PP with high kv reuse & parallelism
                kv_cache_capacity = (
                    self.token_to_kv_pool.size + self.token_to_kv_pool.page_size
                )
                if (
                    # Sharded extends index scratch rows, bounded by construction.
                    not kv_shard_extend
                    and forward_batch.seq_lens_sum > kv_cache_capacity
                    and not self.dsa_shards_index_k
                ):
                    max_idx = page_table_1_flattened.max().item()
                    assert max_idx < kv_cache_capacity, (
                        f"Invalid page table index: max={max_idx}, "
                        f"kv_cache_capacity={kv_cache_capacity}"
                    )

            if topk_transform_method == TopkTransformMethod.RAGGED:
                topk_indices_offset = torch.repeat_interleave(
                    cu_seqlens_k[:-1],
                    extend_seq_lens,
                )
        else:
            assert False, f"Unsupported {forward_batch.forward_mode = }"

        indexer_k_start_end, token_to_batch_idx = self._cal_indexer_k_start_end(
            forward_batch, bs_idx_cpu
        )
        # 1D, expanded seqlens (1D means cheap to compute, so always compute it)
        dsa_cache_seqlens_int32 = compute_dsa_seqlens(
            original_seq_lens=seqlens_expanded,
            dsa_index_topk=self.dsa_index_topk,
            index_kpool=self.dsa_index_kpool,
        )
        dsa_cache_seqlens_int32 = pad_dsa_cache_seqlens(
            forward_batch, dsa_cache_seqlens_int32
        )
        dsa_cu_seqlens_k = compute_cu_seqlens(dsa_cache_seqlens_int32)
        dsa_cu_seqlens_q = self.get_device_int32_arange(len(dsa_cu_seqlens_k))

        paged_mqa_schedule_metadata = None
        paged_mqa_ctx_lens_2d = None
        if is_cuda() and (
            forward_batch.forward_mode.is_decode_or_idle()
            or forward_batch.forward_mode.is_target_verify()
            or forward_batch.forward_mode.is_draft_extend_v2()
        ):
            paged_mqa_ctx_lens_2d = self._build_paged_mqa_schedule_2d_ctx_lens(
                forward_batch.forward_mode,
                cache_seqlens_int32,
                seqlens_expanded,
                forward_batch.batch_size,
            )
            # NOTE: block_kv arg must be 64 here — DG computes SPLIT_KV =
            # block_kv * 4 and both DG's and the indexer's compute kernels
            # require SPLIT_KV = 256; this is independent of the cache page size.
            paged_mqa_schedule_metadata = resolve_paged_mqa_logits_metadata_fn()(
                paged_mqa_ctx_lens_2d, 64, resolve_num_sms()
            )

        cap8_lengths, cap8_schedule = self._build_cap8_paged_mqa_metadata(
            paged_mqa_ctx_lens_2d
        )
        metadata = DSAMetadata(
            page_size=self.physical_page_size,
            cache_seqlens_int32=cache_seqlens_int32,
            max_seq_len_q=max_seqlen_q,
            max_seq_len_k=max_seqlen_k,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            seq_lens_sum=forward_batch.seq_lens_sum,
            page_table_1=page_table,
            page_table_1_flattened=page_table_1_flattened,
            flashmla_metadata=(
                self._compute_flashmla_metadata(
                    cache_seqlens=dsa_cache_seqlens_int32,
                    seq_len_q=1,
                    num_heads_q=(
                        self.flashmla_kv_num_q_heads_prefill
                        if forward_batch.forward_mode.is_extend_without_speculative()
                        else None
                    ),
                )
                if use_flashmla_kv and not _is_xpu
                else None
            ),
            paged_mqa_schedule_metadata=paged_mqa_schedule_metadata,
            paged_mqa_ctx_lens_2d=paged_mqa_ctx_lens_2d,
            cap8_paged_mqa_context_lens=cap8_lengths,
            cap8_paged_mqa_schedule_metadata=cap8_schedule,
            dsa_cache_seqlens_int32=dsa_cache_seqlens_int32,
            dsa_cu_seqlens_q=dsa_cu_seqlens_q,
            dsa_cu_seqlens_k=dsa_cu_seqlens_k,
            dsa_seqlens_expanded=seqlens_expanded,
            dsa_extend_seq_lens_list=extend_seq_lens_cpu,
            real_page_table=self._transform_table_1_to_real(page_table),
            dsa_max_seqlen_q=1,
            topk_indices_offset=topk_indices_offset,
            dcp_local_kv_rows=(
                filter_dcp_local_chunk_kv_indices(
                    page_table_1_flattened,
                    torch.zeros_like(indexer_seq_lens_cpu),
                    indexer_seq_lens_cpu,
                )
                // self.attn_dcp_size
                if self.dsa_shards_index_k and page_table_1_flattened is not None
                else None
            ),
            indexer_k_start_end=indexer_k_start_end,
            indexer_logical_page_table=indexer_logical_page_table,
            indexer_seq_lens_cpu=indexer_seq_lens_cpu,
            indexer_seq_lens=indexer_seq_lens,
            token_to_batch_idx=token_to_batch_idx,
            topk_v2_plan=self._build_topk_v2_plan(seqlens_expanded),
        )
        metadata = self._init_kpool_metadata(
            metadata,
            forward_batch,
            topk_transform_method=topk_transform_method,
            kpool_inputs=kpool_inputs,
        )
        self.forward_metadata = metadata
        self.init_kernel_metadata(forward_batch)

    def _cal_indexer_k_start_end(
        self,
        forward_batch: ForwardBatch,
        bs_idx: Optional[List[int]] = None,
    ):
        if not forward_batch.forward_mode.is_extend_without_speculative():
            return None, None
        if forward_batch.batch_size == 0 or (bs_idx is not None and len(bs_idx) == 0):
            empty_t = torch.empty(0, dtype=torch.int32, device=self.device)
            return (empty_t, empty_t), empty_t

        # Suppose there are two requests, with extend_seq_len = [3, 2]
        # and seq_lens = [10, 4]
        # The logits matrix looks like this, with * representing the valid logits
        # and - representing the invalid logits:
        #
        #  ********--|----
        #  *********-|----
        #  **********|----
        #  ----------|***-
        #  ----------|****
        #
        # ks = [0, 0, 0, 10, 10]
        # ke = [8, 9, 10, 13, 14]
        ks_list = []
        ke_list = []
        token_to_batch_idx = []

        q_offset = 0
        k_offset = 0

        assert (
            forward_batch.seq_lens_cpu is not None
            and forward_batch.extend_seq_lens_cpu is not None
        )
        for i in range(forward_batch.batch_size):
            seq_len = forward_batch.seq_lens_cpu[i].item()
            assert isinstance(seq_len, int)
            extend_seq_len = forward_batch.extend_seq_lens_cpu[i]
            ks = torch.full(
                (extend_seq_len,), k_offset, dtype=torch.int32, device=self.device
            )
            kv_len = seq_len
            if forward_batch.forward_mode.is_target_verify():
                kv_len += self.speculative_num_draft_tokens
            seq_lens_expanded = torch.arange(
                kv_len - extend_seq_len + 1,
                kv_len + 1,
                dtype=torch.int32,
                device=self.device,
            )
            ke = ks + seq_lens_expanded
            ks_list.append(ks)
            ke_list.append(ke)

            # bi: The index within the selected batch bs_idx. Entries that were not selected are ignored.
            bi = bs_idx.index(i) if (bs_idx is not None and i in bs_idx) else i
            tb = torch.full(
                (extend_seq_len,), bi, dtype=torch.int32, device=self.device
            )
            token_to_batch_idx.append(tb)

            if bs_idx is None or i in bs_idx:  # skip batch not included in bs_idx
                q_offset += extend_seq_len
                k_offset += seq_len

        ks = torch.cat(ks_list, dim=0)
        ke = torch.cat(ke_list, dim=0)
        token_to_batch_idx = torch.cat(token_to_batch_idx, dim=0)
        if bs_idx is not None:
            assert can_dsa_prefill_cp_interleave(forward_batch)
            split_per_token = get_cp_strategy().shard_local_tokens
            ks = split_per_token(ks)
            ke = split_per_token(ke)
            token_to_batch_idx = split_per_token(token_to_batch_idx)
        return (ks, ke), token_to_batch_idx

    def init_cuda_graph_state(
        self,
        max_bs: int,
        max_num_tokens: int,
        *,
        nvfp4_graph_scratch: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
    ):
        """Initialize CUDA graph state for the attention backend.

        Args:
            max_bs (int): Maximum batch size to support in CUDA graphs
            nvfp4_graph_scratch: NVFP4 gather scratch of a backend that replays
                strictly before or after this one in the same graph.

        This creates fixed-size tensors that will be reused during CUDA graph replay
        to avoid memory allocations.
        """
        if is_float4_e2m1fn_x2(self.kv_cache_dtype):
            self._nvfp4_cuda_graph_scratch = (
                nvfp4_graph_scratch
                if nvfp4_graph_scratch is not None
                else self._alloc_nvfp4_graph_scratch(max_num_tokens)
            )
        if self.d_nvfp4_trtrow and not self.d576_inplace:
            from sglang.srt.mem_cache import dsa_trtrow_d

            dsa_trtrow_d.reserve_graph_buffers(
                self.device,
                max_num_tokens,
                self.dsa_index_topk,
                self.physical_page_size,
            )
        # Whether we can skip the wide [max_num_tokens, max_ctx_len] page_size=1
        # page table in the decode CUDA graph. It is dead weight there only when the
        # decode top-k routes to the fused v2 kernel: attention reads topk_indices
        # and the indexer reads the compact real_page_table, so nothing reads the
        # page_size=1 table. This MUST match the exact condition under which
        # `DSATopKBackend.topk_transform` dispatches decode PAGED to
        # `_topk_transform_v2_paged` -- otherwise the legacy transform would read a
        # dropped (None) table. Hence: SGL top-k backend AND fused top-k AND v2
        # enabled AND index_topk in the kernel's supported range, on CUDA with
        # page_size>1. Excludes HIP (its indexer reads page_table_1), hisparse
        # (needs page_size=1 loc translation), and spec decoding (MTP precompute
        # fast-path + target-verify/draft-extend still consume the wide table).
        # Computed once from stable config; the graph is captured once per process.
        self._ep32_drop_wide_pt_eagle = (
            os.environ.get("SGLANG_EP32_DROP_WIDE_PT_EAGLE", "0") == "1"
        )
        self.dsa_drop_wide_page_table = (
            is_cuda()
            and not _is_hip
            and self.physical_page_size > 1
            and self.hisparse_coordinator is None
            and (not self.speculative_num_draft_tokens or self._ep32_drop_wide_pt_eagle)
            # kpool's PAGED fused-topk mapping still reads page_table_1.
            and self.dsa_index_kpool <= 1
            and self.use_fused_topk
            and self.dsa_topk_backend.should_use_topk_v2()
            and self.dsa_index_topk is not None
            and 0 < self.dsa_index_topk <= 2048
        )
        if self._ep32_drop_wide_pt_eagle and self.speculative_num_draft_tokens:
            logger.info(
                "EP32_DROP_WIDE_PT_EAGLE enabled: dsa_drop_wide_page_table=%s "
                "(page_size=%d, use_fused_topk=%s, topk=%s)",
                self.dsa_drop_wide_page_table,
                self.physical_page_size,
                self.use_fused_topk,
                self.dsa_index_topk,
            )

        max_ctx_len = self.req_to_token.shape[1]
        # rewritten in full before every replay; the init-once metadata below would resume zeroed
        with self._memory_saver_adapter.region(tag=GPU_MEMORY_TYPE_CUDA_GRAPH):
            page_table = (
                None
                if self.dsa_drop_wide_page_table
                else torch.zeros(
                    max_num_tokens,
                    max_ctx_len,
                    dtype=torch.int32,
                    device=self.device,
                )
            )
            flashmla_metadata = (
                self._compute_flashmla_metadata(
                    cache_seqlens=torch.ones(
                        max_num_tokens, dtype=torch.int32, device=self.device
                    ),
                    seq_len_q=1,
                )
                if self.dsa_decode_impl == "flashmla_kv"
                else None
            )
        self.decode_cuda_graph_metadata: Dict = {
            "cache_seqlens": torch.ones(
                max_num_tokens, dtype=torch.int32, device=self.device
            ),
            "cu_seqlens_q": torch.arange(
                0, max_bs + 1, dtype=torch.int32, device=self.device
            ),
            "cu_seqlens_k": torch.zeros(
                max_bs + 1, dtype=torch.int32, device=self.device
            ),
            # fake page_table for sparse_prefill
            # Match req_to_token's width exactly. It is over-allocated beyond
            # context_len because spec decoding lets seq_len transiently overshoot.
            # When dropping the wide table (fused decode), allocate only the compact
            # page_size=64 real table; else allocate the wide page_size=1 table and
            # derive real from it per batch size.
            "real_page_table": (
                torch.zeros(
                    max_num_tokens,
                    (max_ctx_len + self.real_page_span - 1) // self.real_page_span,
                    dtype=torch.int32,
                    device=self.device,
                )
                if self.dsa_drop_wide_page_table
                else None
            ),
            "page_table": page_table,
            "flashmla_metadata": flashmla_metadata,
        }

        # Sized by query rows, not requests: target verify captures
        # speculative_num_draft_tokens rows per request.
        self._ensure_multi_ctas_kv_counter_capacity(max(max_bs, max_num_tokens))
        if envs.SGLANG_OPT_DSA_CHAIN_VERIFY_TREE.get():
            self._verify_mask = maybe_create_verify_mask(
                is_draft_runner=self._is_draft_worker,
                skip_prefill=self._skip_prefill,
                max_bs=max_bs,
                max_context_len=self.max_context_len,
                num_draft_tokens=self.speculative_num_draft_tokens,
                device=self.device,
                is_read=False,
            )
            self._warm_chain_verify_tree(max_bs)

    def _warm_chain_verify_tree(self, max_bs: int) -> None:
        """Load the chain-tree kernel of every graph batch size before serving (a PD
        decode role runs no warm-up requests; a module first loaded mid-serving stalls
        a rank while its peers spin). Dtypes as the verify passes them."""
        from sglang.kernels.ops.speculative.eagle import build_chain_tree
        from sglang.srt.model_executor.runner.replay_prep_warmup import warm_replay_prep

        steps = get_spec().speculative_num_steps or 0
        if (
            self._verify_mask is None
            or self.topk != 1
            or steps + 1 != (self.speculative_num_draft_tokens or 0)
        ):
            return
        for bs in range(1, max_bs + 1):
            ones = torch.ones((bs,), dtype=torch.int64, device=self.device)
            warm_replay_prep(
                "chain verify tree",
                bs,
                lambda: build_chain_tree(
                    ones,
                    torch.zeros((bs, steps), dtype=torch.int64, device=self.device),
                    ones,
                    self._verify_mask.buffer,
                    req_pool_indices=torch.zeros_like(ones),
                    req_to_token=self.req_to_token,
                ),
            )

    @property
    def verify_mask(self) -> Optional[VerifyMask]:
        return self._verify_mask

    def _multi_ctas_kv_counter_for(self, num_query_rows: int) -> Optional[torch.Tensor]:
        # A prefill batch wider than TRTLLM_MLA_MAX_BATCH_SIZE takes a temporary;
        # rebinding would free the allocation the decode graphs captured.
        counter = grow_multi_ctas_kv_counter_buffer_if_needed(
            buffer=self._multi_ctas_kv_counter_buffer,
            device=torch.device(self.device),
            num_q_heads=self.num_dcp_q_heads,
            batch_size=num_query_rows,
        )
        # Capacity is set before capture, so a grow here is a broken invariant.
        assert (
            counter is self._multi_ctas_kv_counter_buffer
            or not torch.cuda.is_current_stream_capturing()
        ), "multi_ctas_kv_counter_buffer grew during CUDA graph capture"
        return counter

    def _ensure_multi_ctas_kv_counter_capacity(self, num_query_rows: int) -> None:
        if self._multi_ctas_kv_counter_buffer is None:
            return
        # Must run before any capture: a later rebind frees what a graph replays.
        self._multi_ctas_kv_counter_buffer = (
            grow_multi_ctas_kv_counter_buffer_if_needed(
                buffer=self._multi_ctas_kv_counter_buffer,
                device=torch.device(self.device),
                num_q_heads=self.num_dcp_q_heads,
                batch_size=num_query_rows,
            )
        )

    def _build_forward_metadata_cuda_graph(
        self,
        bs: int,
        num_tokens: int,
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        seq_lens_cpu: Optional[torch.Tensor],
        forward_mode: ForwardMode,
        spec_info: Optional[SpecInput],
        out_cache_loc: Optional[torch.Tensor] = None,
        actual_forward_mode: Optional[ForwardMode] = None,
    ):
        """Create and store DSAMetadata for a new batch size during CUDA graph capture."""
        self.set_dsa_prefill_impl(forward_batch=None)

        if forward_mode.is_decode_or_idle():
            # Normal Decode
            # Get sequence information
            cache_seqlens_int32 = seq_lens.to(torch.int32)
            cu_seqlens_k = compute_cu_seqlens(cache_seqlens_int32)

            # Use max context length for seq_len_k
            real_rows = bs
            if self.dsa_drop_wide_page_table:
                page_table_1 = None
                max_seqlen_k = self.req_to_token.shape[1]
            else:
                page_table_1 = self.decode_cuda_graph_metadata["page_table"][:bs, :]
                max_seqlen_k = page_table_1.shape[1]
            max_seqlen_q = 1

            # Precompute page table
            # Precompute cumulative sequence lengths

            # NOTE(dark): this is always arange, since we are decoding
            cu_seqlens_q = self.decode_cuda_graph_metadata["cu_seqlens_q"][: bs + 1]
            dsa_cache_seqlens_int32 = compute_dsa_seqlens(
                cache_seqlens_int32,
                dsa_index_topk=self.dsa_index_topk,
                index_kpool=self.dsa_index_kpool,
            )

            seqlens_expanded = cache_seqlens_int32
            dsa_extend_seq_lens_list = [1] * bs
            if self.dsa_decode_impl == "flashmla_kv":
                flashmla_metadata = self.decode_cuda_graph_metadata[
                    "flashmla_metadata"
                ].slice(slice(0, bs + 1))
                flashmla_metadata.copy_(
                    self._compute_flashmla_metadata(
                        cache_seqlens=dsa_cache_seqlens_int32,
                        seq_len_q=1,
                    )
                )
            else:
                flashmla_metadata = None
        elif forward_mode.is_target_verify() or forward_mode.is_draft_extend_v2():
            cache_seqlens_int32 = (seq_lens + self.speculative_num_draft_tokens).to(
                torch.int32
            )
            cu_seqlens_k = compute_cu_seqlens(cache_seqlens_int32)
            max_seqlen_q = 1
            real_rows = bs * self.speculative_num_draft_tokens
            if self.dsa_drop_wide_page_table:
                page_table_1 = None
                max_seqlen_k = self.req_to_token.shape[1]
            else:
                page_table_1 = self.decode_cuda_graph_metadata["page_table"][
                    :real_rows, :
                ]
                max_seqlen_k = page_table_1.shape[1]

            cu_seqlens_q = torch.arange(
                0,
                bs * self.speculative_num_draft_tokens + 1,
                1,
                dtype=torch.int32,
                device=self.device,
            )

            extend_seq_lens_cpu = [self.speculative_num_draft_tokens] * bs

            seqlens_int32_cpu = [
                self.speculative_num_draft_tokens + kv_len
                for kv_len in seq_lens.tolist()
            ]
            seqlens_expanded = torch.cat(
                [
                    torch.arange(
                        kv_len - qo_len + 1,
                        kv_len + 1,
                        dtype=torch.int32,
                        device=self.device,
                    )
                    for qo_len, kv_len in zip(
                        extend_seq_lens_cpu,
                        seqlens_int32_cpu,
                        strict=True,
                    )
                ]
            )
            dsa_cache_seqlens_int32 = compute_dsa_seqlens(
                seqlens_expanded,
                dsa_index_topk=self.dsa_index_topk,
                index_kpool=self.dsa_index_kpool,
            )
            dsa_extend_seq_lens_list = [1] * bs * self.speculative_num_draft_tokens

            if self.dsa_decode_impl == "flashmla_kv":
                flashmla_metadata = self.decode_cuda_graph_metadata[
                    "flashmla_metadata"
                ].slice(slice(0, bs * self.speculative_num_draft_tokens + 1))

                flashmla_metadata.copy_(
                    self._compute_flashmla_metadata(
                        cache_seqlens=dsa_cache_seqlens_int32,
                        seq_len_q=1,
                    )
                )
            else:
                flashmla_metadata = None

        dsa_cu_seqlens_k = compute_cu_seqlens(dsa_cache_seqlens_int32)
        dsa_cu_seqlens_q = self.get_device_int32_arange(len(dsa_cu_seqlens_k))
        if self.dsa_drop_wide_page_table:
            # Compact page_size=64 static buffer; filled per-replay by the fused
            # metadata kernel straight from req_to_token (no wide table needed).
            real_page_table = self.decode_cuda_graph_metadata["real_page_table"][
                :real_rows, :
            ]
        else:
            real_page_table = self._transform_table_1_to_real(page_table_1)

        paged_mqa_schedule_metadata = None
        paged_mqa_ctx_lens_2d = None
        if is_cuda() and (
            forward_mode.is_decode_or_idle()
            or forward_mode.is_target_verify()
            or forward_mode.is_draft_extend_v2()
        ):
            paged_mqa_ctx_lens_2d = self._build_paged_mqa_schedule_2d_ctx_lens(
                forward_mode, cache_seqlens_int32, seqlens_expanded, bs
            )
            paged_mqa_schedule_metadata = resolve_paged_mqa_logits_metadata_fn()(
                paged_mqa_ctx_lens_2d, 64, resolve_num_sms()
            )

        cap8_lengths, cap8_schedule = self._build_cap8_paged_mqa_metadata(
            paged_mqa_ctx_lens_2d
        )
        metadata = DSAMetadata(
            page_size=self.physical_page_size,
            cache_seqlens_int32=cache_seqlens_int32,
            max_seq_len_q=max_seqlen_q,
            max_seq_len_k=max_seqlen_k,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            page_table_1=page_table_1,
            flashmla_metadata=flashmla_metadata,
            paged_mqa_schedule_metadata=paged_mqa_schedule_metadata,
            paged_mqa_ctx_lens_2d=paged_mqa_ctx_lens_2d,
            cap8_paged_mqa_context_lens=cap8_lengths,
            cap8_paged_mqa_schedule_metadata=cap8_schedule,
            dsa_cache_seqlens_int32=dsa_cache_seqlens_int32,
            dsa_cu_seqlens_q=dsa_cu_seqlens_q,
            dsa_cu_seqlens_k=dsa_cu_seqlens_k,
            dsa_seqlens_expanded=seqlens_expanded,
            real_page_table=real_page_table,
            dsa_extend_seq_lens_list=dsa_extend_seq_lens_list,
            cap8_graph_query_group_size=(
                self.speculative_num_draft_tokens
                if forward_mode.is_target_verify() or forward_mode.is_draft_extend_v2()
                else None
            ),
            topk_v2_plan=self._build_topk_v2_plan(seqlens_expanded),
        )
        metadata = self._init_kpool_metadata_capture(metadata, bs, forward_mode)
        self.decode_cuda_graph_metadata[bs] = metadata
        self.forward_metadata = metadata

    def _apply_cuda_graph_metadata(
        self,
        bs: int,
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        seq_lens_cpu: torch.Tensor,
        forward_mode: ForwardMode,
        spec_info: Optional[SpecInput],
        out_cache_loc: Optional[torch.Tensor] = None,
        actual_forward_mode: Optional[ForwardMode] = None,
    ):
        """Shared capture+replay body for the cuda-graph init path.

        Public entry: :py:meth:`init_forward_metadata_out_graph`. Spec runners
        also call this directly via _apply_cuda_graph_metadata when they
        need to pass out_cache_loc / actual_forward_mode explicitly.
        """
        if bs not in self.decode_cuda_graph_metadata:
            self._build_forward_metadata_cuda_graph(
                bs,
                None,
                req_pool_indices,
                seq_lens,
                seq_lens_cpu,
                forward_mode,
                spec_info,
                out_cache_loc,
                actual_forward_mode,
            )
            return

        stage = self._side_meta_stage
        if stage is not None:
            self._side_meta_stage = None
            if self._run_staged_metadata(
                stage,
                bs=bs,
                forward_mode=forward_mode,
                spec_info=spec_info,
                actual_forward_mode=actual_forward_mode,
            ):
                return

        metadata: DSAMetadata = self.decode_cuda_graph_metadata[bs]

        self.set_dsa_prefill_impl(forward_batch=None)

        seq_lens = seq_lens[:bs]
        req_pool_indices = req_pool_indices[:bs]

        # Normal Decode
        used_fused_metadata_generation = False
        target_verify_ctx_lens_written = False

        if forward_mode.is_decode_or_idle():
            # Normal Decode
            max_len = self._graph_page_table_width(metadata)

            if (
                (is_cuda() or _is_hip) and self.dsa_index_kpool <= 1
            ) or self.experimental_kpool_metadata_fusion:
                self._fused_decode_metadata(
                    seq_lens=seq_lens,
                    req_pool_indices=req_pool_indices,
                    req_to_token=self.req_to_token,
                    cache_seqlens=metadata.cache_seqlens_int32,
                    cu_seqlens_k=metadata.cu_seqlens_k,
                    page_table_1=metadata.page_table_1,
                    dsa_cache_seqlens=metadata.dsa_cache_seqlens_int32,
                    dsa_cu_seqlens_k=metadata.dsa_cu_seqlens_k,
                    real_page_table=metadata.real_page_table,
                    bs=bs,
                    max_len=max_len,
                    dsa_index_topk=self.dsa_index_topk,
                    physical_page_size=self.real_page_span,
                )
                cache_seqlens = metadata.cache_seqlens_int32
                dsa_cache_seqlens = metadata.dsa_cache_seqlens_int32
                seqlens_expanded = cache_seqlens
                page_indices = None
                used_fused_metadata_generation = True

            if not used_fused_metadata_generation:
                cache_seqlens = seq_lens.to(torch.int32)
                metadata.cache_seqlens_int32.copy_(cache_seqlens)
                metadata.cu_seqlens_k[1:].copy_(
                    torch.cumsum(cache_seqlens, dim=0, dtype=torch.int32)
                )
                page_indices = self.req_to_token[req_pool_indices, :max_len]
                metadata.page_table_1[:, :max_len].copy_(page_indices)
                dsa_cache_seqlens = compute_dsa_seqlens(
                    cache_seqlens,
                    dsa_index_topk=self.dsa_index_topk,
                    index_kpool=self.dsa_index_kpool,
                )
                metadata.dsa_cache_seqlens_int32.copy_(dsa_cache_seqlens)
                seqlens_expanded = cache_seqlens
        elif forward_mode.is_target_verify():
            max_seqlen_k = self._graph_page_table_width(metadata)

            if (
                (is_cuda() or _is_hip) and self.dsa_index_kpool <= 1
            ) or self.experimental_kpool_metadata_fusion:
                paged_mqa_ctx_lens_2d = None
                if (
                    self.speculative_num_draft_tokens >= 2
                    and get_platform().is_sm100
                    and not self.dsa_shards_index_k
                    and metadata.paged_mqa_ctx_lens_2d is not None
                    and metadata.paged_mqa_ctx_lens_2d.dim() == 2
                    and metadata.paged_mqa_ctx_lens_2d.size(0) == bs
                    and metadata.paged_mqa_ctx_lens_2d.size(1)
                    == self.speculative_num_draft_tokens
                ):
                    paged_mqa_ctx_lens_2d = metadata.paged_mqa_ctx_lens_2d

                self._fused_verify_metadata(
                    seq_lens=seq_lens,
                    req_pool_indices=req_pool_indices,
                    req_to_token=self.req_to_token,
                    cache_seqlens=metadata.cache_seqlens_int32,
                    cu_seqlens_k=metadata.cu_seqlens_k,
                    page_table_1=metadata.page_table_1,
                    seqlens_expanded=metadata.dsa_seqlens_expanded,
                    dsa_cache_seqlens=metadata.dsa_cache_seqlens_int32,
                    dsa_cu_seqlens_k=metadata.dsa_cu_seqlens_k,
                    real_page_table=metadata.real_page_table,
                    bs=bs,
                    max_seqlen_k=max_seqlen_k,
                    dsa_index_topk=self.dsa_index_topk,
                    physical_page_size=self.real_page_span,
                    next_n=self.speculative_num_draft_tokens,
                    paged_mqa_ctx_lens_2d=paged_mqa_ctx_lens_2d,
                )
                target_verify_ctx_lens_written = paged_mqa_ctx_lens_2d is not None
                cache_seqlens = metadata.cache_seqlens_int32
                seqlens_expanded = metadata.dsa_seqlens_expanded[
                    : self.speculative_num_draft_tokens * bs
                ]
                dsa_cache_seqlens = metadata.dsa_cache_seqlens_int32[
                    : self.speculative_num_draft_tokens * bs
                ]
                page_indices = None
                used_fused_metadata_generation = True

            if not used_fused_metadata_generation:
                cache_seqlens = (seq_lens + self.speculative_num_draft_tokens).to(
                    torch.int32
                )
                metadata.cache_seqlens_int32.copy_(cache_seqlens)
                metadata.cu_seqlens_k[1:].copy_(
                    torch.cumsum(cache_seqlens, dim=0, dtype=torch.int32)
                )
                page_indices = self.req_to_token[req_pool_indices, :max_seqlen_k]
                page_indices = torch.repeat_interleave(
                    page_indices, repeats=self.speculative_num_draft_tokens, dim=0
                )
                metadata.page_table_1[:, :max_seqlen_k].copy_(page_indices)

                # Fill the constant per-req qo lengths on-device; torch.tensor(list,
                # device=cuda) does a pageable H2D copy that blocks the host.
                extend_seq_lens = torch.full(
                    (bs,),
                    self.speculative_num_draft_tokens,
                    dtype=torch.int32,
                    device=self.device,
                )
                seqlens_expanded = seqlens_expand_triton(
                    extend_seq_lens,
                    cache_seqlens,
                    self.speculative_num_draft_tokens * bs,
                    self.speculative_num_draft_tokens,
                )
                metadata.dsa_seqlens_expanded.copy_(seqlens_expanded)
                dsa_cache_seqlens = compute_dsa_seqlens(
                    seqlens_expanded,
                    self.dsa_index_topk,
                    index_kpool=self.dsa_index_kpool,
                )
                metadata.dsa_cache_seqlens_int32.copy_(dsa_cache_seqlens)
        elif forward_mode.is_draft_extend_v2():
            # V2 draft-extend processes the full padded tree width
            # (speculative_num_draft_tokens) per req -- a static shape, like
            # target-verify -- so graph replay stays host-sync-free. seq_lens
            # already includes the draft KV written by prepare_for_draft_extend;
            # the per-req accept length is handled downstream by output
            # selection, not by reshaping the page table here.
            max_seqlen_k = self._graph_page_table_width(metadata)
            total_extend_len = self.speculative_num_draft_tokens * bs
            use_fused_metadata = (
                (is_cuda() or _is_hip) and self.dsa_index_kpool <= 1
            ) or self.experimental_kpool_metadata_fusion

            # See target-verify note: fill on-device to avoid the blocking
            # pageable H2D from torch.tensor(list, device=cuda). The bounded
            # kernel takes the static length (max_extend_len) as a scalar.
            extend_seq_lens = (
                None
                if use_fused_metadata and self.dsa_meta_bounded
                else torch.full(
                    (bs,),
                    self.speculative_num_draft_tokens,
                    dtype=torch.int32,
                    device=self.device,
                )
            )

            if use_fused_metadata:
                self._fused_draft_extend_metadata(
                    seq_lens=seq_lens,
                    extend_seq_lens=extend_seq_lens,
                    req_pool_indices=req_pool_indices,
                    req_to_token=self.req_to_token,
                    cache_seqlens=metadata.cache_seqlens_int32,
                    cu_seqlens_k=metadata.cu_seqlens_k,
                    page_table_1=metadata.page_table_1,
                    seqlens_expanded=metadata.dsa_seqlens_expanded,
                    dsa_cache_seqlens=metadata.dsa_cache_seqlens_int32,
                    dsa_cu_seqlens_k=metadata.dsa_cu_seqlens_k,
                    real_page_table=metadata.real_page_table,
                    bs=bs,
                    total_len=total_extend_len,
                    max_seqlen_k=max_seqlen_k,
                    dsa_index_topk=self.dsa_index_topk,
                    physical_page_size=self.real_page_span,
                    max_extend_len=self.speculative_num_draft_tokens,
                    max_total_len=bs * self.speculative_num_draft_tokens,
                    static_extend_len=True,
                )
                cache_seqlens = metadata.cache_seqlens_int32
                seqlens_expanded = metadata.dsa_seqlens_expanded[:total_extend_len]
                dsa_cache_seqlens = metadata.dsa_cache_seqlens_int32[:total_extend_len]
                page_indices = None
                used_fused_metadata_generation = True

            if not used_fused_metadata_generation:
                cache_seqlens = seq_lens.to(torch.int32)
                metadata.cache_seqlens_int32.copy_(cache_seqlens)
                metadata.cu_seqlens_k[1:].copy_(
                    torch.cumsum(cache_seqlens, dim=0, dtype=torch.int32)
                )

                page_indices = self.req_to_token[req_pool_indices, :max_seqlen_k]
                page_indices = torch.repeat_interleave(
                    page_indices, repeats=self.speculative_num_draft_tokens, dim=0
                )
                metadata.page_table_1[:, :max_seqlen_k].copy_(page_indices)

                seqlens_expanded = seqlens_expand_triton(
                    extend_seq_lens,
                    cache_seqlens,
                    total_extend_len,
                    self.speculative_num_draft_tokens,
                )
                metadata.dsa_seqlens_expanded[: seqlens_expanded.shape[0]].copy_(
                    seqlens_expanded
                )
                dsa_cache_seqlens = compute_dsa_seqlens(
                    seqlens_expanded,
                    self.dsa_index_topk,
                    index_kpool=self.dsa_index_kpool,
                )
                metadata.dsa_cache_seqlens_int32.copy_(dsa_cache_seqlens)

        # Update DeepGEMM paged MQA schedule metadata outside the captured graph.
        if is_cuda() and (
            forward_mode.is_decode_or_idle()
            or forward_mode.is_target_verify()
            or forward_mode.is_draft_extend_v2()
        ):
            if forward_mode.is_draft_extend_v2():
                schedule_seqlens_expanded = metadata.dsa_seqlens_expanded
            else:
                schedule_seqlens_expanded = seqlens_expanded
            if target_verify_ctx_lens_written:
                seqlens_32_2d = metadata.paged_mqa_ctx_lens_2d
            else:
                seqlens_32_2d = self._build_paged_mqa_schedule_2d_ctx_lens(
                    forward_mode,
                    metadata.cache_seqlens_int32,
                    schedule_seqlens_expanded,
                    bs,
                )
            self._refresh_paged_mqa_schedule_metadata(metadata, seqlens_32_2d)
            self._refresh_topk_v2_plan(metadata)
            # `copy_` preserves the buffer's data_ptr that the captured graph captured.
            if not target_verify_ctx_lens_written:
                if metadata.paged_mqa_ctx_lens_2d is None:
                    object.__setattr__(metadata, "paged_mqa_ctx_lens_2d", seqlens_32_2d)
                else:
                    metadata.paged_mqa_ctx_lens_2d.copy_(seqlens_32_2d)
        seqlens_expanded_size = seqlens_expanded.shape[0]
        assert (
            metadata.dsa_cache_seqlens_int32 is not None
            and metadata.dsa_cu_seqlens_k is not None
            and self.dsa_index_topk is not None
        )

        if not used_fused_metadata_generation:
            metadata.dsa_cu_seqlens_k[1 : 1 + seqlens_expanded_size].copy_(
                torch.cumsum(dsa_cache_seqlens, dim=0, dtype=torch.int32)
            )
        # NOTE(dark): (dsa-) cu_seqlens_q is always arange, no need to copy

        assert self.physical_page_size == metadata.page_size
        if self.physical_page_size > 1:
            if not used_fused_metadata_generation:
                real_table = self._transform_table_1_to_real(page_indices)
                new_rows = real_table.shape[0]
                new_cols = real_table.shape[1]
                metadata.real_page_table[:new_rows, :new_cols].copy_(real_table)
        else:
            assert metadata.real_page_table is metadata.page_table_1

        effective_n_per_batch = None
        if forward_mode.is_draft_extend_v2() and spec_info is not None:
            effective_n_per_batch = getattr(spec_info, "num_accept_tokens", None)
            if effective_n_per_batch is not None:
                effective_n_per_batch = effective_n_per_batch[:bs]
        self._update_kpool_metadata_replay(
            metadata,
            seq_lens,
            req_pool_indices,
            forward_mode,
            effective_n_per_batch=effective_n_per_batch,
        )

        if self.dsa_decode_impl == "flashmla_kv":
            flashmla_metadata = metadata.flashmla_metadata.slice(
                slice(0, seqlens_expanded_size + 1)
            )
            flashmla_metadata.copy_(
                self._compute_flashmla_metadata(
                    cache_seqlens=dsa_cache_seqlens,
                    seq_len_q=1,
                )
            )

        self.forward_metadata = metadata

    def init_forward_metadata_replay_cuda_graph_from_precomputed(
        self,
        bs: int,
        precomputed: PrecomputedMetadata,
        forward_mode: ForwardMode,
    ):
        """Fast path: copy precomputed metadata to this backend's metadata.

        This function only performs copy operations, no computation.

        Args:
            bs: Batch size
            precomputed: Precomputed metadata to copy from
            forward_mode: Forward mode
        """
        self.set_dsa_prefill_impl(forward_batch=None)

        metadata = self.decode_cuda_graph_metadata[bs]

        self._copy_base_replay_buffers(bs, metadata, precomputed, forward_mode)

        # Refresh the schedule because stale shape decomposition can deadlock
        # DeepGEMM paged MQA.
        if is_cuda():
            if forward_mode.is_decode_or_idle():
                seqlens_32_2d = self._dcp_local_ctx_lens(
                    _to_2d_context_lens(metadata.cache_seqlens_int32, bs)
                )
            else:
                seqlens_32_2d = self._build_paged_mqa_schedule_2d_ctx_lens(
                    forward_mode,
                    metadata.cache_seqlens_int32,
                    metadata.dsa_seqlens_expanded,
                    bs,
                )
            self._refresh_paged_mqa_schedule_metadata(metadata, seqlens_32_2d)
            self._refresh_topk_v2_plan(metadata)
            if metadata.paged_mqa_ctx_lens_2d is None:
                object.__setattr__(metadata, "paged_mqa_ctx_lens_2d", seqlens_32_2d)
            else:
                metadata.paged_mqa_ctx_lens_2d.copy_(seqlens_32_2d)

        self._update_kpool_metadata_from_precomputed(
            metadata, precomputed, forward_mode
        )

        self.forward_metadata = metadata

    def forward_extend(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        save_kv_cache=True,
        # For multi-head latent attention
        q_rope: Optional[torch.Tensor] = None,
        k_rope: Optional[torch.Tensor] = None,
        topk_indices: Optional[torch.Tensor] = None,
        cos_sin_cache: Optional[torch.Tensor] = None,
        is_neox: Optional[bool] = False,
        llama_4_scaling: Optional[torch.Tensor] = None,
        attn_sink: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:

        causal = not layer.is_cross_attention
        self._join_replay_metadata()
        metadata = self.forward_metadata
        assert causal, "DSA is causal only"

        dsa_impl = (
            self.dsa_decode_impl
            if (
                forward_batch.forward_mode.is_target_verify()
                or forward_batch.forward_mode.is_draft_extend_v2()
            )
            else self.dsa_prefill_impl
        )
        if attn_sink is not None and dsa_impl != "flashmla_sparse":
            raise RuntimeError(
                f"Learnable attention sinks require flashmla_sparse, got {dsa_impl}"
            )

        phase = (
            "decode"
            if (
                forward_batch.forward_mode.is_target_verify()
                or forward_batch.forward_mode.is_draft_extend_v2()
            )
            else "prefill"
        )
        if self.d576_inplace and phase == "prefill":
            raise NotImplementedError(
                "SGLANG_DSA_D576_INPLACE supports only decode, target verify and "
                f"draft extend v2, got {forward_batch.forward_mode}"
            )
        dsa_impl = self._resolve_kpool_tail_backend(topk_indices, dsa_impl)
        self._check_kpool_tail_backend(topk_indices, dsa_impl, phase)

        if dsa_impl == "trtllm" and not self.use_mha:
            return self._forward_trtllm(
                q,
                k,
                v,
                layer,
                forward_batch,
                metadata.dsa_cache_seqlens_int32,
                save_kv_cache,
                q_rope,
                k_rope,
                topk_indices,
                cos_sin_cache,
                is_neox,
                llama_4_scaling,
                is_prefill=True,
            )

        if k is not None:
            assert v is not None
            if save_kv_cache:
                cache_loc = (
                    forward_batch.out_cache_loc
                    if not layer.is_cross_attention
                    else forward_batch.encoder_out_cache_loc
                )
                self.kv_layers.layer(layer.layer_id).store_mla(
                    layer,
                    cache_loc,
                    k,
                    k_rope,
                )

        # Use MHA kernel if in MHA_ONE_SHOT mode
        if self.use_mha:
            assert k is not None and v is not None
            assert q_rope is None, "MHA_ONE_SHOT path should not pass q_rope"
            assert layer.tp_k_head_num == layer.tp_q_head_num > 1, (
                "MHA_ONE_SHOT requires dense multi-head config"
            )
            return self._forward_standard_mha(
                q=q,
                k=k,
                v=v,
                layer=layer,
                forward_batch=forward_batch,
                metadata=metadata,
            )

        # Do absorbed multi-latent attention (MLA path)
        kv_cache = self.kv_layers.read(layer.layer_id).key()
        if (
            self.dsa_shards_index_k
            and not forward_batch.forward_mode.is_target_verify()
        ):
            kv_cache = self.dcp_gather_kv_cache(kv_cache, forward_batch, metadata)

        if q_rope is not None:
            q_nope = q.view(-1, layer.tp_q_head_num, layer.v_head_dim)
            q_rope = q_rope.view(
                q_nope.shape[0],
                layer.tp_q_head_num,
                layer.head_dim - layer.v_head_dim,
            )
            q_all = None
        else:
            q_all = q.contiguous().view(-1, layer.tp_q_head_num, layer.head_dim)
            q_nope = q_all[:, :, : layer.v_head_dim]
            q_rope = q_all[:, :, layer.v_head_dim :]

        shared_topk_indices = topk_indices
        # NOTE(dark): here, we use page size = 1
        topk_transform_method = self.get_topk_transform_method(
            forward_batch.forward_mode
        )
        # q8 is only wired on the RAGGED route; PAGED would run the bf16 kernel.
        if (
            dsa_impl == "flashmla_sparse_q8"
            and topk_indices is not None
            and topk_transform_method != TopkTransformMethod.RAGGED
        ):
            raise NotImplementedError(
                "--dsa-prefill-backend flashmla_sparse_q8 supports EXTEND prefill "
                f"batches only; got forward_mode={forward_batch.forward_mode.name} "
                "(DLLM_EXTEND under --dllm-algorithm; --enable-mixed-chunk is "
                "rejected at launch)."
            )

        if self.use_fused_topk:
            if topk_indices is not None:
                topk_indices = self._pad_topk_indices(topk_indices, q_nope.shape[0])

            page_table_1 = self._get_fused_topk_page_table(topk_indices)
        else:
            if topk_transform_method == TopkTransformMethod.RAGGED:
                if topk_indices is not None:
                    topk_indices = self._pad_topk_indices(topk_indices, q_nope.shape[0])
                topk_indices_offset = metadata.topk_indices_offset
                assert topk_indices_offset is not None
                mask = topk_indices != -1
                topk_indices_offset = (
                    topk_indices_offset.unsqueeze(1)
                    if topk_indices_offset.ndim == 1
                    else topk_indices_offset
                )
                topk_indices = torch.where(
                    mask, topk_indices + topk_indices_offset, topk_indices
                )
            elif topk_transform_method == TopkTransformMethod.PAGED:
                assert metadata.dsa_extend_seq_lens_list is not None
                page_table_1 = transform_index_page_table_prefill(
                    page_table=metadata.page_table_1,
                    topk_indices=topk_indices,
                    extend_lens_cpu=metadata.dsa_extend_seq_lens_list,
                    page_size=1,
                    output_num_tokens=q_nope.shape[0],
                    page_table_is_expanded=(
                        forward_batch.forward_mode.is_target_verify()
                        or forward_batch.forward_mode.is_draft_extend_v2()
                    ),
                    cu_seqlens_q=metadata.cu_seqlens_q,
                )

        # todo hisparse: to cover more backends
        if self.hisparse_coordinator is not None:
            if forward_batch.forward_mode.is_target_verify():
                num_reqs = forward_batch.req_pool_indices.shape[0]
                num_steps = self.speculative_num_draft_tokens
                assert topk_indices is not None
                grouped_topk_indices = topk_indices.view(num_reqs, num_steps, -1)
                assert metadata.dsa_seqlens_expanded is not None
                page_table_1 = self.hisparse_coordinator.swap_in_selected_pages(
                    forward_batch.req_pool_indices,
                    metadata.dsa_seqlens_expanded,
                    grouped_topk_indices,
                    layer.layer_id,
                ).view(num_reqs * num_steps, -1)
            else:
                # flash_mla_sparse_fwd / tilelang require int32 page indices.
                page_table_1 = self.token_to_kv_pool.translate_loc_to_hisparse_device(
                    page_table_1
                ).to(torch.int32)

        if dsa_impl == "tilelang":
            if q_rope is not None:
                # Cat-skip, as in forward_decode: q_rope=None means the caller
                # already handed us the concatenated form and q_all is a
                # zero-copy view of it. `not _is_hip` keeps CUDA byte-identical.
                if q_all is None or not _is_hip:
                    q_all = concat_mla_absorb_q_general(q_nope, q_rope)
            return self._forward_tilelang(
                q_all=q_all,
                kv_cache=kv_cache,
                page_table_1=page_table_1,
                sm_scale=layer.scaling,
                v_head_dim=layer.v_head_dim,
            )
        elif dsa_impl == "triton":
            if _is_hip and self.attn_dcp_size > 1 and not self.dsa_shards_index_k:
                assert topk_transform_method == TopkTransformMethod.PAGED
                return self._forward_triton_dcp(
                    q_nope=q_nope,
                    q_rope=q_rope,
                    kv_cache=kv_cache,
                    v_head_dim=layer.v_head_dim,
                    page_table_1=page_table_1,
                    sm_scale=layer.scaling,
                    layer=layer,
                    topk_indices=shared_topk_indices,
                )
            from sglang.kernels.ops.attention.dsa.triton_sparse_mla import (
                triton_sparse_mla_fwd,
            )

            return triton_sparse_mla_fwd(
                q_nope=q_nope,
                q_rope=q_rope,
                kv=kv_cache,
                indices=page_table_1.unsqueeze(1),
                sm_scale=layer.scaling,
                d_v=layer.v_head_dim,
                topk_length=None,
                max_topk_length=(
                    min(metadata.max_seq_len_k, page_table_1.shape[-1])
                    if self.dsa_index_kpool <= 1
                    else None
                ),
            ).squeeze(0)
        elif dsa_impl in (
            "flashmla_sparse",
            "flashmla_sparse_q8",
            "triton_sparse_mla",
        ):
            if topk_transform_method == TopkTransformMethod.RAGGED:
                _has_prefix = any(forward_batch.extend_prefix_lens_cpu)
                page_table_1 = topk_indices

                # flashmla_sparse_q8: FP8 compute on SM90 over a bf16 or fp8_e4m3 KV
                # cache. The helper fuses the q concat with the bf16->fp8 cast; prefix
                # batches hand over the paged cache as-is, others pass fresh bf16 KV.
                if dsa_impl == "flashmla_sparse_q8":
                    if _has_prefix:
                        page_table_1_flattened = (
                            self.forward_metadata.page_table_1_flattened
                        )
                        assert page_table_1_flattened is not None
                        return self._forward_flashmla_sparse_q8kv8(
                            q_nope=q_nope,
                            q_rope=q_rope,
                            kv_bf16=None,
                            paged_kv_cache=kv_cache,
                            page_table_1_flattened=page_table_1_flattened,
                            page_table_1=page_table_1,
                            sm_scale=layer.scaling,
                            v_head_dim=layer.v_head_dim,
                            layer_id=layer.layer_id,
                        )
                    if self._q8kv8_kv_cat_fusion:
                        # Fused path: no bf16 concat materialization — k and
                        # k_rope are cast-concatenated straight into the fp8
                        # buffer inside the helper.
                        return self._forward_flashmla_sparse_q8kv8(
                            q_nope=q_nope,
                            q_rope=q_rope,
                            kv_bf16=None,
                            kv_k=k,
                            kv_k_rope=k_rope,
                            paged_kv_cache=None,
                            page_table_1_flattened=None,
                            page_table_1=page_table_1,
                            sm_scale=layer.scaling,
                            v_head_dim=layer.v_head_dim,
                            layer_id=layer.layer_id,
                        )
                    kv_cache = _cat([k, k_rope], dim=-1)
                    return self._forward_flashmla_sparse_q8kv8(
                        q_nope=q_nope,
                        q_rope=q_rope,
                        kv_bf16=kv_cache,
                        paged_kv_cache=None,
                        page_table_1_flattened=None,
                        page_table_1=page_table_1,
                        sm_scale=layer.scaling,
                        v_head_dim=layer.v_head_dim,
                        layer_id=layer.layer_id,
                    )

                # bf16 path: `flashmla_sparse` and `triton_sparse_mla` take the
                # same inputs (concatenated q, dequantized bf16 KV, top-k list
                # as the slot table) and differ only in the kernel they call.
                if _has_prefix:
                    page_table_1_flattened = (
                        self.forward_metadata.page_table_1_flattened
                    )
                    assert page_table_1_flattened is not None
                    kv_cache = dequantize_k_cache_paged_dsa(
                        kv_cache, page_table_1_flattened
                    )
                else:
                    kv_cache = _cat([k, k_rope], dim=-1)

            if q_rope is not None:
                q_all = concat_mla_absorb_q_general(q_nope, q_rope)
            if dsa_impl == "triton_sparse_mla":
                return self._forward_triton_sparse_mla(
                    q_all=q_all,
                    kv_cache=kv_cache,
                    page_table_1=page_table_1,
                    sm_scale=layer.scaling,
                    v_head_dim=layer.v_head_dim,
                    topk_length=metadata.dsa_cache_seqlens_int32,
                )
            return self._forward_flashmla_sparse(
                q_all=q_all,
                kv_cache=kv_cache,
                page_table_1=page_table_1,
                sm_scale=layer.scaling,
                v_head_dim=layer.v_head_dim,
                topk_length=metadata.dsa_cache_seqlens_int32,
                attn_sink=attn_sink,
            )
        elif dsa_impl == "flashinfer_sparse_mla":
            if q_rope is not None:
                q_all = concat_mla_absorb_q_general(q_nope, q_rope)
            if topk_transform_method == TopkTransformMethod.RAGGED:
                page_table_1 = topk_indices
            return self._forward_flashinfer_sparse_mla(
                q_all=q_all,
                kv_cache=kv_cache,
                page_table_1=page_table_1,
                seq_lens=metadata.dsa_cache_seqlens_int32,
                sm_scale=layer.scaling,
                skip_softmax_threshold_scale_factor=envs.SGLANG_SKIP_SOFTMAX_PREFILL_THRESHOLD_SCALE_FACTOR.get(),
            )
        elif dsa_impl == "flashmla_kv":
            if q_rope is not None:
                q_all = concat_mla_absorb_q_general(q_nope, q_rope)
            return self._forward_flashmla_kv(
                q_all=q_all,
                kv_cache=kv_cache,
                sm_scale=layer.scaling,
                v_head_dim=layer.v_head_dim,
                # TODO optimize args
                layer=layer,
                metadata=metadata,
                page_table_1=page_table_1,
                forward_batch=forward_batch,
                dcp_partial=self.dsa_shards_index_k
                and forward_batch.forward_mode.is_target_verify(),
            )
        elif dsa_impl == "fa3":
            return self._forward_fa3(
                q_rope=q_rope,
                kv_cache=kv_cache,
                v_head_dim=layer.v_head_dim,
                q_nope=q_nope,
                page_table=page_table_1,
                cache_seqlens=metadata.dsa_cache_seqlens_int32,
                cu_seqlens_q=metadata.dsa_cu_seqlens_q,
                cu_seqlens_k=metadata.dsa_cu_seqlens_k,
                max_seqlen_q=metadata.dsa_max_seqlen_q,
                sm_scale=layer.scaling,
                logit_cap=layer.logit_cap,
                page_size=1,
            )
        elif dsa_impl == "aiter":
            if q_rope is not None:
                q_all = torch.cat([q_nope, q_rope], dim=-1)
            return self._forward_aiter_extend(
                q_all=q_all,
                kv_cache=kv_cache,
                page_table_1=page_table_1,
                layer=layer,
            )
        elif dsa_impl == "intel_xpu":
            if self.hisparse_coordinator is not None:
                if q_all is None:
                    q_all = concat_mla_absorb_q_general(q_nope, q_rope)
                return self._forward_intel_xpu_sparse_prefill(
                    q_all=q_all,
                    kv_cache=kv_cache,
                    page_table_1=page_table_1,
                    sm_scale=layer.scaling,
                    v_head_dim=layer.v_head_dim,
                    topk_length=metadata.dsa_cache_seqlens_int32,
                )
            return self._forward_intel_xpu_dense_prefill(
                q_nope=q_nope,
                q_rope=q_rope,
                kv_cache=kv_cache,
                v_head_dim=layer.v_head_dim,
                sm_scale=layer.scaling,
                metadata=metadata,
            )
        else:
            raise ValueError(
                f"Unsupported {dsa_impl = } for forward_extend. Consider using an other attention backend."
            )

    def forward_decode(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        save_kv_cache=True,
        # For multi-head latent attention
        q_rope: Optional[torch.Tensor] = None,
        k_rope: Optional[torch.Tensor] = None,
        topk_indices: Optional[torch.Tensor] = None,
        cos_sin_cache: Optional[torch.Tensor] = None,
        is_neox: Optional[bool] = False,
        llama_4_scaling: Optional[torch.Tensor] = None,
        attn_sink: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:

        causal = not layer.is_cross_attention
        metadata = self.forward_metadata
        assert causal, "DSA is causal only"

        dsa_impl = self._resolve_kpool_tail_backend(topk_indices, self.dsa_decode_impl)
        self._check_kpool_tail_backend(topk_indices, dsa_impl, "decode")

        if attn_sink is not None and dsa_impl != "flashmla_sparse":
            raise RuntimeError(
                f"Learnable attention sinks require flashmla_sparse, got {dsa_impl}"
            )

        if dsa_impl == "trtllm":
            return self._forward_trtllm(
                q,
                k,
                v,
                layer,
                forward_batch,
                metadata.cache_seqlens_int32,
                save_kv_cache,
                q_rope,
                k_rope,
                topk_indices,
                cos_sin_cache,
                is_neox,
                llama_4_scaling,
            )

        if k is not None:
            assert v is not None
            if save_kv_cache:
                cache_loc = (
                    forward_batch.out_cache_loc
                    if not layer.is_cross_attention
                    else forward_batch.encoder_out_cache_loc
                )
                self.kv_layers.layer(layer.layer_id).store_mla(
                    layer,
                    cache_loc,
                    k,
                    k_rope,
                )

        # Do absorbed multi-latent attention
        kv_cache = self.kv_layers.read(layer.layer_id).key()
        if q_rope is not None:
            q_nope = q.view(-1, layer.tp_q_head_num, layer.v_head_dim)
            q_rope = q_rope.view(
                q_nope.shape[0],
                layer.tp_q_head_num,
                layer.head_dim - layer.v_head_dim,
            )
            # Caller passed split q_nope / q_rope; we'll need to concat below if
            # the chosen impl wants q_all.
            q_all = None
        else:
            # Caller passed already-concatenated q (q_all = q). Reuse it directly
            # via a zero-copy view; the impl-specific blocks below will skip the
            # otherwise redundant concat_mla_absorb_q_general call.
            q_all = q.contiguous().view(-1, layer.tp_q_head_num, layer.head_dim)
            q_nope = q_all[:, :, : layer.v_head_dim]
            q_rope = q_all[:, :, layer.v_head_dim :]

        shared_topk_indices = topk_indices
        # Align topk_indices with q dimensions
        if topk_indices is not None:
            topk_indices = self._pad_topk_indices(topk_indices, q_nope.shape[0])

        if self.hisparse_coordinator is not None:
            page_table_1 = self.hisparse_coordinator.swap_in_selected_pages(
                forward_batch.req_pool_indices,
                forward_batch.seq_lens,
                topk_indices,
                layer.layer_id,
            )
        elif self.use_fused_topk:
            page_table_1 = self._get_fused_topk_page_table(topk_indices)
        else:
            page_table_1 = transform_index_page_table_decode(
                page_table=metadata.page_table_1,
                topk_indices=topk_indices,
                page_size=1,
            )

        if dsa_impl == "flashmla_sparse":
            if q_rope is not None:
                q_all = concat_mla_absorb_q_general(q_nope, q_rope)
            return self._forward_flashmla_sparse(
                q_all=q_all,
                kv_cache=kv_cache,
                page_table_1=page_table_1,
                sm_scale=layer.scaling,
                v_head_dim=layer.v_head_dim,
                topk_length=metadata.dsa_cache_seqlens_int32,
                attn_sink=attn_sink,
            )
        elif dsa_impl == "flashinfer_sparse_mla":
            if q_all is None:
                q_all = concat_mla_absorb_q_general(q_nope, q_rope)
            return self._forward_flashinfer_sparse_mla(
                q_all=q_all,
                kv_cache=kv_cache,
                page_table_1=page_table_1,
                seq_lens=metadata.dsa_cache_seqlens_int32,
                sm_scale=layer.scaling,
                skip_softmax_threshold_scale_factor=envs.SGLANG_SKIP_SOFTMAX_DECODE_THRESHOLD_SCALE_FACTOR.get(),
            )
        elif dsa_impl == "flashmla_kv":
            if q_rope is not None:
                q_all = concat_mla_absorb_q_general(q_nope, q_rope)
            return self._forward_flashmla_kv(
                q_all=q_all,
                kv_cache=kv_cache,
                sm_scale=layer.scaling,
                v_head_dim=layer.v_head_dim,
                # TODO optimize args
                layer=layer,
                metadata=metadata,
                page_table_1=page_table_1,
                forward_batch=forward_batch,
                dcp_partial=self.dsa_shards_index_k,
            )
        elif dsa_impl == "tilelang":
            # Cat-skip (HIP-only): when caller passes q_rope=None on HIP, q_all
            # has already been set to a zero-copy view of q in the else branch
            # above and we can reuse it directly. The `not _is_hip` clause keeps
            # CUDA / MUSA paths byte-identical to pre-patch by always re-cat.
            if q_all is None or not _is_hip:
                q_all = concat_mla_absorb_q_general(q_nope, q_rope)
            return self._forward_tilelang(
                q_all=q_all,
                kv_cache=kv_cache,
                page_table_1=page_table_1,
                sm_scale=layer.scaling,
                v_head_dim=layer.v_head_dim,
            )
        elif dsa_impl == "triton":
            # CUDA keeps upstream's dispatch: #43735 wires DCP to the trtllm
            # backends, and this localized path has only been run on ROCm.
            if _is_hip and self.attn_dcp_size > 1 and not self.dsa_shards_index_k:
                return self._forward_triton_dcp(
                    q_nope=q_nope,
                    q_rope=q_rope,
                    kv_cache=kv_cache,
                    v_head_dim=layer.v_head_dim,
                    page_table_1=page_table_1,
                    sm_scale=layer.scaling,
                    layer=layer,
                    topk_indices=shared_topk_indices,
                )
            return self._forward_triton_decode(
                q_nope=q_nope,
                q_rope=q_rope,
                kv_cache=kv_cache,
                v_head_dim=layer.v_head_dim,
                page_table_1=page_table_1,
                sm_scale=layer.scaling,
            )
        elif dsa_impl == "fa3":
            return self._forward_fa3(
                q_rope=q_rope,
                kv_cache=kv_cache,
                v_head_dim=layer.v_head_dim,
                q_nope=q_nope,
                page_table=page_table_1,
                cache_seqlens=metadata.dsa_cache_seqlens_int32,
                cu_seqlens_q=metadata.dsa_cu_seqlens_q,
                cu_seqlens_k=metadata.dsa_cu_seqlens_k,
                max_seqlen_q=metadata.dsa_max_seqlen_q,
                sm_scale=layer.scaling,
                logit_cap=layer.logit_cap,
                page_size=1,
            )
        elif dsa_impl == "aiter":
            if q_all is None or not _is_hip:
                q_all = torch.cat([q_nope, q_rope], dim=-1)
            return self._forward_aiter(
                q_all=q_all,
                kv_cache=kv_cache,
                page_table_1=page_table_1,
                layer=layer,
                metadata=metadata,
                bs=forward_batch.batch_size,
            )
        elif self.dsa_decode_impl == "intel_xpu":
            return self._forward_intel_xpu_sparse_decode(
                q_nope=q_nope,
                q_rope=q_rope,
                kv_cache=kv_cache,
                page_table_1=page_table_1,
                sm_scale=layer.scaling,
                v_head_dim=layer.v_head_dim,
            )

        else:
            assert False, f"Unsupported {dsa_impl = }"

    def _forward_fa3(
        self,
        q_rope: torch.Tensor,
        kv_cache: torch.Tensor,
        v_head_dim: int,
        q_nope: torch.Tensor,
        page_table: torch.Tensor,
        cache_seqlens: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
        cu_seqlens_k: torch.Tensor,
        max_seqlen_q: int,
        sm_scale: float,
        logit_cap: float,
        page_size: int,
    ) -> torch.Tensor:
        # Sparse DSA represents each query token as a one-token FA3 sequence.
        # MoE synchronization can pad length metadata, while the prefill graph
        # attention bridge narrows Q and the page table to real query tokens.
        # Remove only trailing metadata padding to match that narrowed layout.
        if max_seqlen_q == 1 and q_nope.ndim == 3:
            num_queries = q_nope.shape[0]
            if cache_seqlens.shape[0] > num_queries:
                if (
                    page_table.shape[0] != num_queries
                    or cu_seqlens_q.shape[0] != cache_seqlens.shape[0] + 1
                    or cu_seqlens_k.shape[0] != cache_seqlens.shape[0] + 1
                ):
                    raise ValueError(
                        "Inconsistent padded DSA FA3 metadata: "
                        f"q={tuple(q_nope.shape)}, page_table={tuple(page_table.shape)}, "
                        f"cache_seqlens={tuple(cache_seqlens.shape)}, "
                        f"cu_q={tuple(cu_seqlens_q.shape)}, "
                        f"cu_k={tuple(cu_seqlens_k.shape)}"
                    )
                cache_seqlens = cache_seqlens[:num_queries]
                cu_seqlens_q = cu_seqlens_q[: num_queries + 1]
                cu_seqlens_k = cu_seqlens_k[: num_queries + 1]
        k_rope_cache = kv_cache[:, :, v_head_dim:]
        c_kv_cache = kv_cache[:, :, :v_head_dim]
        qk_rope_dim = k_rope_cache.shape[-1]
        num_blocks = kv_cache.shape[0] // page_size
        only_qv = qk_rope_dim == 0
        if only_qv:
            k_rope_cache = None
        else:
            k_rope_cache = k_rope_cache.view(num_blocks, page_size, 1, qk_rope_dim)
        c_kv_cache = c_kv_cache.view(num_blocks, page_size, 1, v_head_dim)
        if self.dsa_index_kpool > 1:
            page_table = page_table.clamp(min=0)
        o = flash_attn_with_kvcache(
            q=None if only_qv else q_rope,
            k_cache=k_rope_cache,
            v_cache=c_kv_cache,
            qv=q_nope,
            only_qv=only_qv,
            page_table=page_table,
            cache_seqlens=cache_seqlens,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k_new=cu_seqlens_k,
            max_seqlen_q=max_seqlen_q,
            softmax_scale=sm_scale,
            causal=True,
            softcap=logit_cap,
            return_softmax_lse=False,
            num_splits=self.num_splits,
        )
        return o  # type: ignore

    def _forward_flashmla_sparse(
        self,
        q_all: torch.Tensor,
        kv_cache: torch.Tensor,
        v_head_dim: int,
        page_table_1: torch.Tensor,
        sm_scale: float,
        topk_length: Optional[torch.Tensor] = None,
        attn_sink: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # FlashMLA sparse kernel requires num_heads to be a multiple of 64 (Hopper) or 128 (Blackwell)
        # When using TP, num_heads might be smaller (e.g., 256//8=32)
        num_tokens, num_heads, head_dim = q_all.shape

        # Determine required padding based on GPU architecture (use cached value)
        required_padding = 128 if self.device_sm_major >= 10 else 64

        need_padding = num_heads % required_padding != 0

        if need_padding:
            assert required_padding % num_heads == 0, (
                f"num_heads {num_heads} cannot be padded to {required_padding}. "
                f"TP size may be too large for this model."
            )

            # Pad q to required size
            q_padded = q_all.new_zeros((num_tokens, required_padding, head_dim))
            q_padded[:, :num_heads, :] = q_all
            q_input = q_padded
        else:
            q_input = q_all

        sink_input = attn_sink
        if need_padding and attn_sink is not None:
            key = (attn_sink.data_ptr(), required_padding)
            sink_input = self._sink_pad_cache.get(key)
            if sink_input is None:
                sink_input = attn_sink.new_zeros(required_padding)
                self._sink_pad_cache[key] = sink_input
            sink_input[:num_heads].copy_(attn_sink)

        # indices shape must be (s_q, h_kv=1, topk), keep h_kv=1 unchanged
        indices_input = page_table_1.unsqueeze(1)

        # topk_length is the per-row count of valid indices
        # (`dsa_cache_seqlens_int32` = seqlens clipped to `index_topk`). Rows
        # whose context is shorter than `index_topk` have their indices
        # tail-padded with -1; passing the valid length lets the kernel skip
        # the padded tail instead of scanning the full topk width. The output
        # is unchanged: the kernel masks -1 indices either way.
        if topk_length is not None and topk_length.shape[0] != num_tokens:
            # Metadata rows are expected to match q rows (the DP/CP padding
            # helpers keep them aligned); fall back to full-width compute if
            # they ever diverge.
            topk_length = None

        o, _, _ = self._call_flash_mla_sparse_fwd(
            q=q_input,
            kv=kv_cache,
            indices=indices_input,
            sm_scale=sm_scale,
            d_v=v_head_dim,
            attn_sink=sink_input,
            topk_length=topk_length,
        )

        # Trim output back to original num_heads if we padded
        if need_padding:
            o = o[:, :num_heads, :]

        return o

    def q8kv8_born_fp8_q_eligible(
        self, forward_batch: ForwardBatch, num_heads: int
    ) -> bool:
        """True iff this batch's forward_extend is guaranteed to consume q via
        ``_forward_flashmla_sparse_q8kv8`` (born-fp8 q handshake precondition).

        Must stay in lockstep with the forward_extend dispatch: a True here
        while dispatch takes any other branch would leak the NaN sentinel into
        a real attention kernel (loud NaNs, not silent corruption, but still a
        failed forward).
        """
        if self.dsa_prefill_impl != "flashmla_sparse_q8":
            return False
        # RAGGED routing requires exactly EXTEND (excludes decode/idle, MIXED,
        # target-verify and draft-extend, which use dsa_decode_impl anyway).
        if forward_batch.forward_mode != ForwardMode.EXTEND:
            return False
        # Per-batch dense fallback (il <= threshold) reads bf16 q directly.
        if self.use_mha:
            return False
        if self.hisparse_coordinator is not None:
            return False
        # TBO interleaves two micro-batches through one backend instance; the
        # single-slot stash handshake is not safe there.
        if self._q8kv8_born_q_tbo:
            return False
        if is_dsa_enable_prefill_cp():
            return False
        if (
            self.get_topk_transform_method(forward_batch.forward_mode)
            != TopkTransformMethod.RAGGED
        ):
            return False
        # Mirror the helper's head-padding compatibility check.
        if num_heads % 64 != 0 and 64 % num_heads != 0:
            return False
        return True

    def q8kv8_acquire_born_q_buffer(
        self, num_tokens: int, num_heads: int, head_dim: int, device: torch.device
    ) -> torch.Tensor:
        """Padded fp8 q destination for the born-fp8 kernel (grow-only).

        Pad rows [num_heads:pad_heads] are zeroed at allocation and never
        written afterwards (the fused kernel only writes the active heads),
        matching the _q8kv8_qpad_buf invariant the SM90 kernel relies on.
        """
        pad = 64
        padded_heads = num_heads if num_heads % pad == 0 else pad
        buf = self._q8kv8_born_q_buf
        if (
            buf is None
            or buf.shape[0] < num_tokens
            or buf.shape[1] != padded_heads
            or buf.shape[2] != head_dim
        ):
            buf = torch.zeros(
                (num_tokens, padded_heads, head_dim),
                dtype=torch.float8_e4m3fn,
                device=device,
            )
            self._q8kv8_born_q_buf = buf
        return buf[:num_tokens]

    def q8kv8_stash_born_q(self, num_tokens: int, layer_id: int) -> None:
        if self._q8kv8_born_q_stash is not None:
            raise RuntimeError(
                "q8kv8 born-fp8 q stash was never consumed (previous stash "
                f"{self._q8kv8_born_q_stash}, new ({num_tokens}, {layer_id})): "
                "the eligibility predicate fired but forward_extend dispatched "
                "away from _forward_flashmla_sparse_q8kv8."
            )
        self._q8kv8_born_q_stash = (num_tokens, layer_id)

    def q8kv8_born_q_sentinel(
        self, num_tokens: int, num_heads: int, v_head_dim: int, device: torch.device
    ) -> torch.Tensor:
        """NaN-poisoned bf16 stand-in for q_nope_out in born-fp8 mode.

        Only its shape/dtype/device are ever legitimately used downstream; a
        NaN payload turns any accidental read into loud NaN output.
        """
        numel = num_tokens * num_heads * v_head_dim
        buf = self._q8kv8_born_q_sentinel
        if buf is None or buf.numel() < numel:
            buf = torch.full(
                (numel,), float("nan"), dtype=torch.bfloat16, device=device
            )
            self._q8kv8_born_q_sentinel = buf
        return buf[:numel].view(num_tokens, num_heads, v_head_dim)

    def _pad_topk_width_buffered(
        self, topk_indices: torch.Tensor, *, multiple: int
    ) -> torch.Tensor:
        """Widen top-k to a multiple of ``multiple``, padding with -1.

        The destination is a persistent grow-only buffer rather than a fresh
        ``torch.cat``: only the real columns change between calls, while a cat
        reallocates and rewrites the whole ``[num_tokens, padded_width]`` int32
        tensor on every DSA layer call (~71 MB at an 8192-token chunk).  The pad
        columns are filled with -1 once at allocation and never written again,
        which is exactly what the SM90 kernel's -1 clamp reads.  Eager-mode DSA
        runs layers sequentially on one stream, so single-buffer reuse is safe
        here for the same reason it is for _q8kv8_qpad_buf.
        """
        assert topk_indices.dim() == 2
        width = topk_indices.shape[-1]
        pad = (-width) % multiple
        if pad == 0:
            return topk_indices
        rows = topk_indices.shape[0]
        buf = self._q8kv8_topk_pad_buf
        # A different REAL top-k width needs a fresh buffer even when it pads to
        # the same total: the tail is -1-filled only at allocation, so a buffer
        # built for a wider call still carries real ids in the columns this call
        # must read as padding. Comparing width + pad misses that, because 2051
        # and 2100 both pad to 2176.
        if (
            buf is None
            or buf.shape[0] < rows
            or buf.shape[-1] != width + pad
            or self._q8kv8_topk_pad_width != width
        ):
            buf = topk_indices.new_full((rows, width + pad), -1)
            self._q8kv8_topk_pad_buf = buf
            self._q8kv8_topk_pad_width = width
        out = buf[:rows]
        out[:, :width].copy_(topk_indices)
        return out

    def _forward_flashmla_sparse_q8kv8(
        self,
        q_nope: torch.Tensor,
        q_rope: torch.Tensor,
        kv_bf16: Optional[torch.Tensor],
        v_head_dim: int,
        page_table_1: torch.Tensor,
        sm_scale: float,
        paged_kv_cache: Optional[torch.Tensor] = None,
        page_table_1_flattened: Optional[torch.Tensor] = None,
        layer_id: Optional[int] = None,
        kv_k: Optional[torch.Tensor] = None,
        kv_k_rope: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Native FP8 (q8 x kv8) sparse-prefill attention (SM90 JIT kernel).

        Same contract as ``_forward_flashmla_sparse`` but executed through the
        FP8 ``sparse_mla_q8kv8_prefill_fwd`` kernel.  Identity per-tensor
        scales (scalar 1.0) are used, matching the pre-existing fp8-pool path,
        which dequantizes by the group scale and re-casts at identity scale
        over the same range; no dynamic rescaling is applied.  The Triton cast
        saturates at the fp8_e4m3 maximum (+-448) rather than producing NaN.
        The kernel runs via its fixed full-topk entry (``attn_sink`` /
        ``topk_length`` left None), keeping control flow identical across DP
        ranks; -1 topk sentinels are clamped to distinct zero pad rows inside
        the kernel.

        KV paths:
          * non-prefix extend: ``kv_bf16`` (the gathered bf16 KV) is cast into
            a zero-padded fp8 buffer.
          * prefix extend on an fp8 pool (656 B/token: nope_fp8 + per-group
            scales + rope_bf16): ``gather_dequant_requant_fp8_paged_dsa`` gathers,
            dequantizes per group and requantizes to per-tensor fp8 in one
            fused Triton kernel.
          * prefix extend on a bf16 pool: ``gather_cast_kv_fp8_pad_paged``
            gathers the rows and store-casts them to fp8.
        The top-k width is -1 padded to a multiple of 128 before the pad band
        is sized (kpool rows are index_topk + index_kpool - 1 wide).
        """
        from sglang.kernels.ops.attention.sparse_mla_q8kv8_prefill_sm90 import (
            sparse_mla_q8kv8_prefill_fwd,
        )

        num_tokens, num_heads, d_nope = q_nope.shape
        head_dim = d_nope + q_rope.shape[-1]
        dev = q_nope.device

        # The SM90 kernel requires num_heads % 64 == 0; smaller head counts
        # (high-TP splits) are zero-padded up to 64.
        required_padding = 64
        need_padding = num_heads % required_padding != 0

        # Born-fp8 fast path (SGLANG_ENABLE_DSA_Q8KV8_BORN_FP8_Q): the model's
        # q-prep already wrote the padded fp8 q (fused absorbed-bmm + concat +
        # cast); consume the stash instead of rebuilding it.  q_nope here is
        # the NaN sentinel (shape-only); q_rope's bf16 content is valid but
        # unused.
        born = self._q8kv8_born_q_stash
        if born is not None:
            self._q8kv8_born_q_stash = None
            born_tokens, born_layer_id = born
            if born_tokens != num_tokens or (
                layer_id is not None and born_layer_id != layer_id
            ):
                raise RuntimeError(
                    "q8kv8 born-fp8 q stash mismatch: stashed "
                    f"(num_tokens={born_tokens}, layer_id={born_layer_id}) but "
                    f"consuming (num_tokens={num_tokens}, layer_id={layer_id})."
                )
            q_fp8 = self._q8kv8_born_q_buf[:num_tokens]
            expected_heads = required_padding if need_padding else num_heads
            if q_fp8.shape[1] != expected_heads or q_fp8.shape[2] != head_dim:
                raise RuntimeError(
                    "q8kv8 born-fp8 q buffer shape mismatch: got "
                    f"{tuple(q_fp8.shape)}, expected (*, {expected_heads}, "
                    f"{head_dim})."
                )
        # Build the fp8 q.  concat_and_cast_q_fp8_pad fuses the nope/rope
        # concat with the bf16->fp8 cast in one Triton kernel (bit-exact vs
        # concat + .to(fp8)); it requires power-of-two head/dim counts (a
        # tl.arange constraint), so non-power-of-two head counts fall back to
        # the generic concat + cast.
        elif need_padding:
            if required_padding % num_heads != 0:
                raise ValueError(
                    f"num_heads={num_heads} cannot be padded to {required_padding}; "
                    "this TP size is incompatible with flashmla_sparse_q8."
                )
            # Cached zero-padded fp8 q buffer: the pad rows [num_heads:64] are
            # zero on first alloc and only ever read by the kernel; the active
            # slice is overwritten each forward.  Eager-mode DSA runs layers
            # sequentially on one stream, so single-buffer reuse is safe.
            # Grown on demand.
            buf = self._q8kv8_qpad_buf
            if buf is None or buf.shape[0] < num_tokens:
                buf = torch.zeros(
                    (num_tokens, required_padding, head_dim),
                    dtype=torch.float8_e4m3fn,
                    device=dev,
                )
                self._q8kv8_qpad_buf = buf
            q_fp8 = buf[:num_tokens]
            # head counts that divide 64 are powers of two, so the fused
            # concat-cast is always applicable here.
            concat_and_cast_q_fp8_pad(q_fp8, q_nope, q_rope, num_heads)
        elif (num_heads & (num_heads - 1)) == 0:
            q_fp8 = q_nope.new_empty(
                (num_tokens, num_heads, head_dim), dtype=torch.float8_e4m3fn
            )
            concat_and_cast_q_fp8_pad(q_fp8, q_nope, q_rope, num_heads)
        else:
            # Generic fallback for non-power-of-two head counts.
            q_fp8 = concat_mla_absorb_q_general(q_nope, q_rope).to(torch.float8_e4m3fn)

        # Identity per-tensor scale, cached: creating it per call is a
        # host->device copy that synchronizes the stream.
        identity_scale = self._q8kv8_identity_scale
        if identity_scale is None:
            identity_scale = torch.tensor([1.0], dtype=torch.float32, device=dev)
            self._q8kv8_identity_scale = identity_scale

        # KV: append `topk` trailing zero rows so the kernel's -1-sentinel
        # clamp can map every padded topk slot to a DISTINCT zero row.
        # Mapping many slots onto one shared row would serialize the kernel's
        # KV gather; distinct zero rows are value-identical (zero KV
        # contributes nothing to the softmax-weighted sum) at full speed.
        #
        # The destination is a persistent grow-only buffer instead of a fresh
        # torch.zeros: rows [0, num_kv_tokens) are fully overwritten every
        # call (gather kernel / cast-copy), so only the pad rows
        # [num_kv_tokens, num_kv_tokens + topk) - exactly the rows the SM90
        # kernel's -1 clamp (pad_base + slot) can read - need zeroing, and
        # they need it EVERY call because a previous, larger call may have
        # left real KV data there.  The gather kernel fuses the pad-row
        # zeroing; the bf16 path zeroes the tail explicitly.
        # The kernel walks top-k in pairs of 64-wide blocks (topk % 128 == 0).
        page_table_1 = self._pad_topk_width_buffered(page_table_1, multiple=128)
        topk = page_table_1.shape[-1]
        if paged_kv_cache is not None:
            num_kv_tokens = page_table_1_flattened.shape[0]
        elif kv_k is not None:
            num_kv_tokens = kv_k.shape[0]
        else:
            num_kv_tokens = kv_bf16.shape[0]
        total_kv_rows = num_kv_tokens + topk
        kv_buf = self._q8kv8_kv_buf
        if kv_buf is None or kv_buf.shape[0] < total_kv_rows:
            kv_buf = torch.empty(
                (total_kv_rows, head_dim),
                dtype=torch.float8_e4m3fn,
                device=dev,
            )
            self._q8kv8_kv_buf = kv_buf
        if paged_kv_cache is not None and self.dsa_kv_cache_store_fp8:
            kv_padded = gather_dequant_requant_fp8_paged_dsa(
                paged_kv_cache,
                page_table_1_flattened,
                extra_rows=topk,
                out=kv_buf[:total_kv_rows],
            ).view(-1, 1, head_dim)
        elif paged_kv_cache is not None:
            kv_padded = gather_cast_kv_fp8_pad_paged(
                out=kv_buf[:total_kv_rows],
                kv_cache=paged_kv_cache,
                page_table_1_flattened=page_table_1_flattened,
                nope_dim=self.kv_lora_rank,
            ).view(-1, 1, head_dim)
        elif kv_k is not None:
            # Fused non-prefix KV prep (SGLANG_ENABLE_DSA_Q8KV8_KV_CAT_FUSION):
            # cast-concat k/k_rope straight into the fp8 buffer + zero the pad
            # band in ONE kernel — the bf16 _cat materialization, the copy_
            # cast and the zero_ tail all disappear.  Same store-cast as the
            # gather kernel (bit-identical bytes).
            kv_padded = concat_cast_kv_fp8_pad(
                kv_buf[:total_kv_rows], kv_k, kv_k_rope, num_kv_tokens
            ).view(-1, 1, head_dim)
        else:
            kv_padded = kv_buf[:total_kv_rows]
            # bf16 -> fp8 cast copy, same op as the previous fresh-buffer
            # path (bit-identical bytes).
            kv_padded[:num_kv_tokens].copy_(kv_bf16.view(num_kv_tokens, head_dim))
            kv_padded[num_kv_tokens:].zero_()
            kv_padded = kv_padded.view(-1, 1, head_dim)

        # Per-row valid-topk count = last non-pad position + 1.  Bit-exact
        # vs topk_length=None: the skipped tail blocks contain only -1 pads
        # (masked to zero contribution today), and -1 entries inside the
        # consumed range still take the kernel's clamp+mask path.  The
        # backscan's cost is proportional to the trailing pad run, so rows
        # with a full topk (all rows at long context) pay ~one block read.
        topk_length = None
        if self._q8kv8_topk_length_enabled:
            topk_length = q8kv8_topk_length_from_indices(page_table_1)

        # Persistent kernel-output buffers (out / max_logits / lse): the
        # wrapper otherwise torch.empty's all three per layer-call.  The
        # kernel fully overwrites the active [:s_q] rows and everything runs
        # on one stream, so reuse is safe — same argument as _q8kv8_qpad_buf.
        s_q, pad_heads = q_fp8.shape[0], q_fp8.shape[1]
        out_bufs = self._q8kv8_out_bufs
        if (
            out_bufs is None
            or out_bufs[0].shape[0] < s_q
            or out_bufs[0].shape[1] != pad_heads
        ):
            out_bufs = (
                torch.empty(
                    s_q, pad_heads, v_head_dim, dtype=torch.bfloat16, device=dev
                ),
                torch.empty(s_q, pad_heads, dtype=torch.float32, device=dev),
                torch.empty(s_q, pad_heads, dtype=torch.float32, device=dev),
            )
            self._q8kv8_out_bufs = out_bufs

        o, _, _ = sparse_mla_q8kv8_prefill_fwd(
            q=q_fp8,
            kv=kv_padded,
            indices=page_table_1.unsqueeze(1),
            sm_scale=sm_scale,
            q_scale=identity_scale,
            kv_scale=identity_scale,
            d_v=v_head_dim,
            attn_sink=None,
            topk_length=topk_length,
            out=out_bufs[0][:s_q],
            max_logits=out_bufs[1][:s_q],
            lse=out_bufs[2][:s_q],
        )

        # Trim the output back to the original head count if we padded.
        if need_padding:
            o = o[:, :num_heads, :]
        return o

    def _forward_triton_sparse_mla(
        self,
        q_all: torch.Tensor,
        kv_cache: torch.Tensor,
        v_head_dim: int,
        page_table_1: torch.Tensor,
        sm_scale: float,
        topk_length: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        from sglang.kernels.ops.attention.dsa.triton_sparse_mla_prefill import (
            sparse_mla_prefill,
        )

        # Only the stream's own capture state gates union: the breakable prefill
        # graph runs attention eagerly between its segments while
        # get_is_capture_mode() stays set for the whole replay. Under real capture
        # the per-token path runs instead (same result); union is untested there.
        capturing = torch.cuda.is_current_stream_capturing()
        union = 0 if capturing else self.dsa_triton_union

        # Same contract as `_forward_flashmla_sparse`: metadata rows are expected
        # to match q rows; fall back to full-width compute if they ever diverge.
        if topk_length is not None and topk_length.shape[0] != q_all.shape[0]:
            topk_length = None

        return sparse_mla_prefill(
            q_all,
            kv_cache,
            page_table_1,
            sm_scale,
            v_head_dim,
            topk_length=topk_length,
            union=union,
        )

    def _forward_flashinfer_sparse_mla(
        self,
        q_all: torch.Tensor,
        kv_cache: torch.Tensor,
        page_table_1: torch.Tensor,
        seq_lens: torch.Tensor,
        sm_scale: float,
        skip_softmax_threshold_scale_factor: float | None,
    ) -> torch.Tensor:
        from sglang.kernels.ops.attention.flash_mla_sm120 import (
            flashinfer_sparse_mla_forward,
        )

        assert self.workspace_buffer is not None
        return flashinfer_sparse_mla_forward(
            q=q_all,
            kv_cache=kv_cache,
            indices=page_table_1,
            seq_lens=seq_lens,
            workspace_buffer=self.workspace_buffer,
            page_size=self.physical_page_size,
            kv_cache_dim=self.kv_cache_dim,
            qk_nope_head_dim=self.qk_nope_head_dim,
            kv_lora_rank=self.kv_lora_rank,
            qk_rope_head_dim=self.qk_rope_head_dim,
            sm_scale=sm_scale,
            skip_softmax_threshold_scale_factor=skip_softmax_threshold_scale_factor,
        )

    def _forward_flashmla_kv(
        self,
        q_all: torch.Tensor,
        kv_cache: torch.Tensor,
        v_head_dim: int,
        sm_scale: float,
        layer,
        metadata: DSAMetadata,
        page_table_1,
        forward_batch: ForwardBatch,
        dcp_partial: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        # dcp_partial: DCP decode, q gathered from the group attends over this
        # rank's KV shard; returns (o, lse) for the merge instead of o.
        cache_seqlens = metadata.dsa_cache_seqlens_int32
        assert metadata.flashmla_metadata is not None

        # TODO the 2nd dim is seq_len_q, need to be >1 when MTP
        q_all = q_all.view(-1, 1, layer.tp_q_head_num, layer.head_dim)
        num_q_heads = q_all.shape[2]
        target_q_heads = (
            self.flashmla_kv_num_q_heads_prefill
            if self.dsa_shards_index_k and not dcp_partial
            else self.flashmla_kv_num_q_heads
        )
        if target_q_heads != num_q_heads:
            # Pad q heads to match FlashMLA decode supported head-count variants.
            q_input = q_all.new_zeros(
                q_all.shape[0], q_all.shape[1], target_q_heads, q_all.shape[3]
            )
            q_input[:, :, :num_q_heads, :] = q_all
        else:
            q_input = q_all

        kv_cache = kv_cache.view(-1, self.physical_page_size, 1, self.kv_cache_dim)
        assert self.physical_page_size == 64, "only page size 64 is supported"

        if not self.dsa_kv_cache_store_fp8:
            # inefficiently quantize the whole cache
            kv_cache = quantize_k_cache(kv_cache, scale_ue8m0=self.kv_scale_ue8m0)

        topk_length = None
        tile_scheduler_metadata = metadata.flashmla_metadata.flashmla_metadata
        num_splits = metadata.flashmla_metadata.num_splits
        if dcp_partial:
            page_table_1, topk_length = dcp_localize_compact(page_table_1)
            if get_platform().is_sm90:
                # SM90 needs static top-k; -1 padding masks nonlocal keys.
                topk_length = None
            num_splits = None
        indices = page_table_1.unsqueeze(1)
        assert (
            indices.shape[-1] == self.dsa_index_topk
        )  # requirement of FlashMLA decode kernel
        if dcp_partial:
            tile_scheduler_metadata = self._call_get_mla_metadata()[0]

        plan = None
        if not dcp_partial:
            plan = _plan_live_rows(
                q_input.shape[0], cache_seqlens.shape[0], forward_batch
            )
            q_input, indices = _apply_q_row_plan(plan, q_input, indices)

        o, lse = self._call_flash_mla_with_kvcache(
            q=q_input,
            k_cache=kv_cache,
            cache_seqlens=cache_seqlens,
            head_dim_v=v_head_dim,
            tile_scheduler_metadata=tile_scheduler_metadata,
            num_splits=num_splits,
            topk_length=topk_length,
            softmax_scale=sm_scale,
            indices=indices,
            # doc says it is not used, but if pass in None then error
            block_table=torch.empty(
                (q_input.shape[0], 0), dtype=torch.int32, device=q_all.device
            ),
            is_fp8_kvcache=True,
            kv_format=self.flashmla_kv_format,
        )
        if target_q_heads != num_q_heads:
            o = o[:, :, :num_q_heads, :]
        if not dcp_partial:
            return _restore_live_rows(o, plan)

        # Partial result for the DCP merge: [T, H, D] and its natural-log LSE
        # [T, H], both views into the padded kernel output. A row with no local
        # key gets an LSE of +inf, which the DCP combine kernels treat as -inf.
        o = o.view(-1, num_q_heads, v_head_dim)
        lse = lse.view(-1, lse.shape[1])[:, :num_q_heads]
        return o, lse

    def _forward_standard_mha(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        metadata: DSAMetadata,
    ) -> torch.Tensor:
        """Standard MHA using FlashAttention varlen for MHA_ONE_SHOT mode."""
        q = q.view(-1, layer.tp_q_head_num, layer.head_dim)
        k = k.view(-1, layer.tp_k_head_num, layer.head_dim)
        v = v.view(-1, layer.tp_v_head_num, layer.v_head_dim)

        # MHA_ONE_SHOT: k/v include all tokens (prefix + current)
        cu_seqlens_q = metadata.cu_seqlens_q
        cu_seqlens_k = metadata.cu_seqlens_k
        max_seqlen_k = metadata.max_seq_len_k
        causal = True

        # Verify batch sizes match (length of cu_seqlens should be batch_size + 1)
        assert len(cu_seqlens_q) == len(cu_seqlens_k), (
            f"batch_size mismatch: cu_seqlens_q has {len(cu_seqlens_q) - 1} requests, "
            f"cu_seqlens_k has {len(cu_seqlens_k) - 1} requests"
        )

        # Use TRTLLm ragged attention for SM100 (Blackwell/B200) to avoid FA4 accuracy issues.
        # ROCm devices fall through to the aiter flash_attn_varlen_func path below:
        # flashinfer is CUDA-only and gfx1250 also reports a major of 12 here.
        if _is_cuda and self.device_sm_major >= 10:
            import flashinfer

            seq_lens = metadata.cache_seqlens_int32
            return flashinfer.prefill.trtllm_ragged_attention_deepseek(
                query=q,
                key=k,
                value=v,
                workspace_buffer=self.workspace_buffer,
                seq_lens=seq_lens,
                max_q_len=metadata.max_seq_len_q,
                max_kv_len=max_seqlen_k,
                bmm1_scale=layer.scaling,
                bmm2_scale=1.0,
                o_sf_scale=1.0,
                batch_size=forward_batch.batch_size,
                window_left=-1,
                cum_seq_lens_q=cu_seqlens_q,
                cum_seq_lens_kv=cu_seqlens_k,
                enable_pdl=False,
                is_causal=causal,
                return_lse=False,
                skip_softmax_threshold_scale_factor=envs.SGLANG_SKIP_SOFTMAX_PREFILL_THRESHOLD_SCALE_FACTOR.get(),
            )

        # Use FA3 for SM90 (Hopper/H200)
        return flash_attn_varlen_func(
            q=q,
            k=k,
            v=v,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            max_seqlen_q=metadata.max_seq_len_q,
            max_seqlen_k=max_seqlen_k,
            softmax_scale=layer.scaling,
            causal=causal,
        )

    def _forward_tilelang(
        self,
        q_all: torch.Tensor,
        kv_cache: torch.Tensor,
        v_head_dim: int,
        page_table_1: torch.Tensor,
        sm_scale: float,
    ) -> torch.Tensor:
        from sglang.kernels.ops.attention.dsa.tilelang_kernel import tilelang_sparse_fwd

        # KPool appends up to index_kpool - 1 live tail tokens to the fixed
        # index_topk columns. TileLang processes indices in 64-column blocks,
        # so mask-pad the tail-extended table to the next complete block.
        padding = (-page_table_1.shape[-1]) % 64
        if padding:
            page_table_1 = torch.cat(
                (
                    page_table_1,
                    page_table_1.new_full((*page_table_1.shape[:-1], padding), -1),
                ),
                dim=-1,
            )

        # The kernel adds a singleton batch axis; attention padding expects
        # the token axis first, as in q_all.
        return tilelang_sparse_fwd(
            q=q_all,
            kv=kv_cache,
            indices=page_table_1.unsqueeze(1),
            sm_scale=sm_scale,
            d_v=v_head_dim,
        ).squeeze(0)

    def _forward_triton_decode(
        self,
        q_nope: torch.Tensor,
        q_rope: torch.Tensor,
        kv_cache: torch.Tensor,
        v_head_dim: int,
        page_table_1: torch.Tensor,
        sm_scale: float,
    ) -> torch.Tensor:
        from sglang.kernels.ops.attention.dsa.triton_sparse_mla_decode import (
            triton_sparse_mla_decode_splitk,
        )

        stream_id = int(torch.cuda.current_stream(q_nope.device).cuda_stream)
        workspace = self._triton_sparse_mla_workspaces.setdefault(stream_id, [])
        return triton_sparse_mla_decode_splitk(
            q_nope=q_nope,
            q_rope=q_rope,
            kv=kv_cache,
            indices=page_table_1.unsqueeze(1),
            sm_scale=sm_scale,
            d_v=v_head_dim,
            workspace=workspace,
        ).squeeze(0)

    def _forward_triton_dcp(
        self,
        q_nope: torch.Tensor,
        q_rope: torch.Tensor,
        kv_cache: torch.Tensor,
        v_head_dim: int,
        page_table_1: torch.Tensor,
        sm_scale: float,
        layer: RadixAttention,
        topk_indices: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Attend the owned slots of the global top-k; one query row per token."""
        from sglang.kernels.ops.attention.dsa.triton_sparse_mla_decode import (
            triton_sparse_mla_decode_splitk,
        )

        rows, heads = q_nope.shape[0], q_nope.shape[1]
        if rows == 0:
            return (
                q_nope.new_empty((rows, heads, v_head_dim), dtype=torch.bfloat16),
                q_nope.new_empty((rows, heads), dtype=torch.float32),
            )
        local_page_table, owned_counts = localize_dcp_page_table(
            self._dcp_page_table_cache,
            metadata=self.forward_metadata,
            layer_id=layer.layer_id,
            topk_indices=topk_indices,
            page_table=page_table_1[:rows].contiguous(),
            dcp_size=self.attn_dcp_size,
            dcp_rank=self.attn_dcp_rank,
        )
        stream_id = int(torch.cuda.current_stream(q_nope.device).cuda_stream)
        workspace = self._triton_sparse_mla_workspaces.setdefault(stream_id, [])
        out, lse = triton_sparse_mla_decode_splitk(
            q_nope=q_nope,
            q_rope=q_rope,
            kv=kv_cache,
            indices=local_page_table.unsqueeze(1),
            sm_scale=sm_scale,
            d_v=v_head_dim,
            workspace=workspace,
            return_lse=True,
            lengths=owned_counts,
        )
        return out.view(rows, heads, v_head_dim), lse

    def _forward_intel_xpu_sparse_decode(
        self,
        q_nope: torch.Tensor,
        q_rope: torch.Tensor,
        kv_cache: torch.Tensor,
        page_table_1: torch.Tensor,
        sm_scale: float,
        v_head_dim: int,
    ) -> torch.Tensor:
        """Sparse decode for XPU using flash_mla_decode with gathered KV.

        Gathers the sparse KV tokens selected by the indexer into a contiguous
        buffer organized as virtual pages, then runs flash_mla_decode on it.
        """
        from sgl_kernel import flash_mla_decode, flash_mla_get_workspace_size

        B = q_nope.shape[0]
        TOPK = page_table_1.shape[1]
        D_ckv = kv_cache.shape[-1]
        GATHER_PAGE_SIZE = 16
        assert TOPK % GATHER_PAGE_SIZE == 0, (
            f"TOPK {TOPK} must be a multiple of GATHER_PAGE_SIZE {GATHER_PAGE_SIZE}"
        )
        NUM_PAGES = TOPK // GATHER_PAGE_SIZE

        # Count valid tokens per batch (non -1 entries)
        valid_counts = (page_table_1 >= 0).sum(dim=1).to(torch.int32)

        # Gather KV tokens: replace -1 with 0 for safe indexing, zero-fill after
        safe_indices = page_table_1.clamp(min=0)
        # kv_cache is [total_tokens, D_ckv], index with flat indices
        gathered_kv = kv_cache[safe_indices.view(-1)].view(B, TOPK, D_ckv)
        # Zero out invalid entries
        invalid_mask = page_table_1 < 0  # [B, TOPK]
        gathered_kv[invalid_mask] = 0

        # Reshape to pages: [B * NUM_PAGES, GATHER_PAGE_SIZE, D_ckv]
        gathered_kv_paged = gathered_kv.view(B * NUM_PAGES, GATHER_PAGE_SIZE, D_ckv)

        # Identity page table: batch i → pages [i*NUM_PAGES, ..., (i+1)*NUM_PAGES-1]
        identity_page_table = torch.arange(
            B * NUM_PAGES, device=q_nope.device, dtype=torch.int32
        ).view(B, NUM_PAGES)

        # Workspace
        ws_size = flash_mla_get_workspace_size(
            TOPK, B, q_nope.shape[1], GATHER_PAGE_SIZE
        )
        if self.workspace_buffer is None:
            self.workspace_buffer = torch.empty(
                ws_size, device=q_nope.device, dtype=torch.uint8
            )
        elif self.workspace_buffer.numel() < ws_size:
            self.workspace_buffer.resize_(ws_size)

        o = flash_mla_decode(
            q_nope,
            q_rope,
            gathered_kv_paged,
            valid_counts,
            identity_page_table,
            self.workspace_buffer,
            sm_scale,
        )
        return o

    def _forward_intel_xpu_dense_prefill(
        self,
        q_nope: torch.Tensor,
        q_rope: torch.Tensor,
        kv_cache: torch.Tensor,
        v_head_dim: int,
        sm_scale: float,
        metadata: DSAMetadata,
    ) -> torch.Tensor:
        """Dense prefill for XPU using flash_mla_prefill.

        Runs full causal MLA attention over all KV positions (no sparse top-K
        selection).  This is the XPU equivalent of the CUDA flashmla_kv /
        flashmla_sparse prefill paths.
        """
        from sgl_kernel import flash_mla_prefill, flash_mla_prefill_get_workspace_size

        D_ckv = kv_cache.shape[-1]
        # kv_cache: (N_tokens, 1, D_ckv) from MLATokenToKVPool → (N_pages, page_size, D_ckv)
        kv_paged = kv_cache.view(-1, self.physical_page_size, D_ckv)

        block_table = metadata.real_page_table  # (B, max_pages), page-indexed int32
        seq_lens_k = metadata.cache_seqlens_int32  # (B,) total KV lengths
        cu_seqlens_q = metadata.cu_seqlens_q  # (B+1,) cumulative Q lengths
        max_seqlen_q = metadata.max_seq_len_q

        max_seq_len_k = int(seq_lens_k.max().item())
        ws_size = flash_mla_prefill_get_workspace_size(
            max_seq_len_k, seq_lens_k.shape[0]
        )
        if self.workspace_buffer is None:
            self.workspace_buffer = torch.empty(
                ws_size, device=q_nope.device, dtype=torch.uint8
            )
        elif self.workspace_buffer.numel() < ws_size:
            self.workspace_buffer.resize_(ws_size)

        return flash_mla_prefill(
            q_nope,
            q_rope,
            kv_paged,
            cu_seqlens_q,
            seq_lens_k,
            max_seqlen_q,
            block_table,
            self.workspace_buffer,
            sm_scale,
            causal=True,
            num_kv_splits=1,
        )

    def _forward_intel_xpu_sparse_prefill(
        self,
        q_all: torch.Tensor,
        kv_cache: torch.Tensor,
        page_table_1: torch.Tensor,
        sm_scale: float,
        v_head_dim: int,
        topk_length: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Sparse prefill for XPU over HiSparse-translated slots.

        HiSparse holds only the swapped-in top-k rows in the device buffer, so
        the dense path's page-indexed block table cannot address them: it is
        built from logical locations and diverges from the device slots as soon
        as a request takes a logical-only page. This consumes the translated
        top-k slot list instead, which is what the swap-in actually filled.
        """
        from sgl_kernel.attention import flash_mla_sparse_fwd

        if topk_length is not None and topk_length.shape[0] != q_all.shape[0]:
            # Padding helpers normally keep metadata rows aligned with q rows;
            # fall back to full-width compute if they ever diverge.
            topk_length = None

        o, _, _ = flash_mla_sparse_fwd(
            q=q_all,
            kv=kv_cache,
            indices=page_table_1.unsqueeze(1),
            sm_scale=sm_scale,
            d_v=v_head_dim,
            topk_length=topk_length,
        )
        return o

    def _forward_aiter(
        self,
        q_all: torch.Tensor,
        kv_cache: torch.Tensor,
        page_table_1: torch.Tensor,
        layer: RadixAttention,
        metadata: DSAMetadata,
        bs: int,
    ) -> torch.Tensor:
        q = q_all.reshape(-1, layer.tp_q_head_num * layer.head_dim)
        o_dtype = torch.bfloat16 if q.dtype == fp8_dtype else q.dtype

        if layer.head_dim != layer.v_head_dim:
            o = q.new_empty(
                (q.shape[0], layer.tp_q_head_num * layer.v_head_dim), dtype=o_dtype
            )
        else:
            o = torch.empty_like(q, dtype=o_dtype)

        if self.need_pad_heads:
            q_kernel = q.view(
                -1, layer.tp_q_head_num, layer.head_dim
            ).repeat_interleave(self.head_repeat_factor, dim=1)
            o_kernel = q.new_empty(
                (
                    q.shape[0],
                    layer.tp_q_head_num * self.head_repeat_factor,
                    layer.v_head_dim,
                ),
                dtype=o_dtype,
            )
        else:
            q_kernel = q.view(-1, layer.tp_q_head_num, layer.head_dim)
            o_kernel = o.view(-1, layer.tp_q_head_num, layer.v_head_dim)

        q_scale = None
        kv_scale = None
        aiter_persistent_kwargs = {}
        if kv_cache.dtype == fp8_dtype:
            q_scale = self.aiter_dsa_identity_scale
            kv_scale = (
                layer.k_scale.reshape(())
                if isinstance(layer.k_scale, torch.Tensor)
                else self.aiter_dsa_identity_scale
            )

        kv_indptr = self.kv_indptr

        non_minus1_mask = page_table_1 != -1
        non_minus1_counts = non_minus1_mask.sum(dim=1)
        kv_indptr[1 : bs + 1] = torch.cumsum(non_minus1_counts, dim=0)

        kv_indices = self.kv_indices
        get_valid_kv_indices(page_table_1, kv_indptr, kv_indices, bs)

        kv_last_page_lens = metadata.cu_seqlens_q
        if kv_cache.dtype == fp8_dtype:
            aiter_persistent_kwargs = self._prepare_aiter_dsa_decode_metadata(
                metadata.cu_seqlens_q,
                kv_indptr,
                bs,
                metadata.max_seq_len_q,
                q_kernel.dtype,
                kv_cache.dtype,
            )
            kv_last_page_lens = aiter_persistent_kwargs.pop("kv_last_page_lens")

        mla_decode_fwd(
            q_kernel,
            kv_cache.view(-1, 1, 1, layer.head_dim),
            o_kernel,
            metadata.cu_seqlens_q,
            kv_indptr,
            kv_indices,
            kv_last_page_lens,
            metadata.max_seq_len_q,
            sm_scale=layer.scaling,
            logit_cap=layer.logit_cap,
            q_scale=q_scale,
            kv_scale=kv_scale,
            **aiter_persistent_kwargs,
        )

        if self.need_pad_heads:
            o = o_kernel[:, :: self.head_repeat_factor, :]

        return o

    def _forward_aiter_extend(
        self,
        q_all: torch.Tensor,
        kv_cache: torch.Tensor,
        page_table_1: torch.Tensor,
        layer: RadixAttention,
    ) -> torch.Tensor:
        num_tokens = q_all.shape[0]
        q = q_all.reshape(-1, layer.tp_q_head_num * layer.head_dim)
        o_dtype = torch.bfloat16 if q.dtype == fp8_dtype else q.dtype

        if layer.head_dim != layer.v_head_dim:
            o = q.new_empty(
                (num_tokens, layer.tp_q_head_num * layer.v_head_dim), dtype=o_dtype
            )
        else:
            o = torch.empty_like(q, dtype=o_dtype)

        if self.need_pad_heads:
            q_kernel = q.view(
                -1, layer.tp_q_head_num, layer.head_dim
            ).repeat_interleave(self.head_repeat_factor, dim=1)
            o_kernel = q.new_empty(
                (
                    num_tokens,
                    layer.tp_q_head_num * self.head_repeat_factor,
                    layer.v_head_dim,
                ),
                dtype=o_dtype,
            )
        else:
            q_kernel = q.view(-1, layer.tp_q_head_num, layer.head_dim)
            o_kernel = o.view(-1, layer.tp_q_head_num, layer.v_head_dim)

        q_scale = None
        kv_scale = None
        aiter_persistent_kwargs = {}
        if kv_cache.dtype == fp8_dtype:
            q_scale = self.aiter_dsa_identity_scale
            kv_scale = (
                layer.k_scale.reshape(())
                if isinstance(layer.k_scale, torch.Tensor)
                else self.aiter_dsa_identity_scale
            )

        non_minus1_mask = page_table_1 != -1
        non_minus1_counts = non_minus1_mask.sum(dim=1)

        kv_indptr = torch.zeros(num_tokens + 1, dtype=torch.int32, device=self.device)
        kv_indptr[1:] = torch.cumsum(non_minus1_counts, dim=0)

        # Allocate kv_indices with upper-bound size (num_tokens * topk)
        topk = page_table_1.shape[1]
        kv_indices = torch.zeros(
            num_tokens * topk, dtype=torch.int32, device=self.device
        )

        # Use get_valid_kv_indices kernel to extract valid indices
        get_valid_kv_indices(page_table_1, kv_indptr, kv_indices, num_tokens)

        # Build cu_seqlens_q for extend: each token is treated as seq_len_q=1
        cu_seqlens_q = torch.arange(
            0, num_tokens + 1, dtype=torch.int32, device=self.device
        )
        kv_last_page_lens = cu_seqlens_q
        if kv_cache.dtype == fp8_dtype:
            aiter_persistent_kwargs = self._prepare_aiter_dsa_decode_metadata(
                cu_seqlens_q,
                kv_indptr,
                num_tokens,
                1,
                q_kernel.dtype,
                kv_cache.dtype,
            )
            kv_last_page_lens = aiter_persistent_kwargs.pop("kv_last_page_lens")

        # TODO support more forward_mode
        mla_decode_fwd(
            q_kernel,
            kv_cache.view(-1, 1, 1, layer.head_dim),
            o_kernel,
            cu_seqlens_q,
            kv_indptr,
            kv_indices,
            kv_last_page_lens,
            1,  # max_seq_len_q = 1 for per-token attention
            sm_scale=layer.scaling,
            logit_cap=layer.logit_cap,
            q_scale=q_scale,
            kv_scale=kv_scale,
            **aiter_persistent_kwargs,
        )

        if self.need_pad_heads:
            o = o_kernel[:, :: self.head_repeat_factor, :]

        return o

    def _alloc_nvfp4_graph_scratch(
        self, max_num_tokens: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        from sglang.kernels.ops.attention.dsa.nvfp4_mla_cache import (
            preload_nvfp4_mla_gather,
        )

        # Compile before capture: neither the SGLang JIT nor a cold Triton
        # fallback may run while a CUDA graph is being recorded.
        preload_nvfp4_mla_gather(device=self.device, head_dim=self.kv_cache_dim)
        num_pairs = max_num_tokens * self.dsa_index_topk
        padded_pairs = (
            (num_pairs + self.physical_page_size - 1) // self.physical_page_size
        ) * self.physical_page_size
        current = self._nvfp4_cuda_graph_scratch
        # Graphs captured earlier keep pointers into the current scratch.
        if current is not None and current[0].shape[0] >= padded_pairs:
            return current
        return (
            torch.empty(
                (padded_pairs, 1, self.kv_cache_dim),
                dtype=torch.float8_e4m3fn,
                device=self.device,
            ),
            torch.empty(padded_pairs, dtype=torch.int32, device=self.device),
        )

    def _nvfp4_logical_plan(
        self, forward_batch: ForwardBatch, metadata
    ) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
        """The forward's SGLANG_DSA_P_LOGICAL_GATHER plan (logical page table, row slots), or None.

        None (the compaction runs) unless the knob is on, the batch is a plain
        extend with one page-table row per request and no DCP / prefill CP /
        kpool / NoPE-only rows, and its context (sum of seq_lens) is at most
        SGLANG_DSA_P_LOGICAL_GATHER_MAX_ROWS.
        """
        if not _P_LOGICAL_GATHER:
            return None
        cached = self._nvfp4_logical_plan_cache
        if cached is not None and cached[0] is metadata:
            return cached[1]
        plan = None
        seq_lens_cpu = forward_batch.seq_lens_cpu
        page_table = metadata.page_table_1
        if (
            forward_batch.forward_mode in (ForwardMode.EXTEND, ForwardMode.MIXED)
            and seq_lens_cpu is not None
            and seq_lens_cpu.numel() > 0
            and page_table is not None
            and page_table.shape[0] == seq_lens_cpu.numel()
            and page_table.shape[1] >= int(seq_lens_cpu.max())
            and self.attn_dcp_size == 1
            and not dsa_use_prefill_cp(forward_batch)
            and self.qk_rope_head_dim > 0
            and self.dsa_index_kpool <= 1
        ):
            from sglang.kernels.ops.attention.dsa.nvfp4_mla_cache import (
                logical_context_plan,
            )

            rows = int(seq_lens_cpu.sum())
            if 0 < rows <= _P_LOGICAL_GATHER_MAX_ROWS:
                plan = logical_context_plan(page_table, forward_batch.seq_lens, rows)
                if not _P_LOG_STATE["engaged"]:
                    _P_LOG_STATE["engaged"] = True
                    logger.info(
                        "DSA_P_LOGICAL_GATHER engaged rows=%d max_rows=%d fused_topk=%d",
                        rows,
                        _P_LOGICAL_GATHER_MAX_ROWS,
                        int(self.use_fused_topk),
                    )
        self._nvfp4_logical_plan_cache = (metadata, plan)
        return plan

    def _nvfp4_prefill_logical_plan(
        self, forward_batch: ForwardBatch, metadata
    ) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
        """The logical plan when this forward's top-k reaches the NVFP4 context gather as plan rows.

        Unfused top-k: the attention transform takes the plan's logical table.
        Fused top-k: the indexer's PAGED transform reads page_table_1 (see
        get_indexer_metadata), so the plan engages only where that holds: TRTLLM
        prefill, SGL / FlashInfer top-k, no packed extend, no hisparse, and not
        one query row per request (that shape goes to the v2 kernel, which reads
        real_page_table). The indexer and attention ask the same question per
        forward, so they agree.
        """
        if (
            not _P_LOGICAL_GATHER
            or forward_batch.forward_mode not in (ForwardMode.EXTEND, ForwardMode.MIXED)
            or not is_float4_e2m1fn_x2(self.kv_cache_dtype)
        ):
            return None
        if self.use_fused_topk:
            extend_lens = metadata.dsa_extend_seq_lens_list
            if not (
                self.dsa_prefill_impl == "trtllm"
                and not self.use_mha
                and self.hisparse_coordinator is None
                and not self.dsa_packed_extend_topk
                and (
                    self.dsa_topk_backend.is_sgl_kernel()
                    or self.dsa_topk_backend.is_flashinfer()
                )
                and self.get_topk_transform_method(forward_batch.forward_mode)
                == TopkTransformMethod.PAGED
                and extend_lens
                and sum(extend_lens) != len(extend_lens)
            ):
                return None
        return self._nvfp4_logical_plan(forward_batch, metadata)

    def _nvfp4_context_gather(
        self,
        forward_batch: ForwardBatch,
        layer_id: int,
        page_table_1: torch.Tensor,
        nvfp4_cache: torch.Tensor,
        global_scale: torch.Tensor,
        logical_plan: Optional[tuple[torch.Tensor, torch.Tensor]],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Prefill NVFP4 gather into FP8 scratch: (paged scratch, per-pick scratch rows).

        With a logical plan, ``page_table_1`` already holds scratch rows and the
        scratch is every context row (same converter, so picked rows are
        byte-identical); otherwise the picked slots are compacted first.
        """
        from sglang.kernels.ops.attention.dsa.nvfp4_mla_cache import (
            compact_selected_slots,
            compact_selected_slots_device,
            device_compaction_available,
            gather_dequant_nvfp4_mla_cache,
        )

        if logical_plan is not None:
            self._nvfp4_context_compaction = None
            return gather_dequant_nvfp4_mla_cache(
                nvfp4_cache,
                page_table_1,
                global_scale,
                head_dim=self.kv_cache_dim,
                page_size=self.physical_page_size,
                compaction=(logical_plan[1], page_table_1),
            )
        compaction = self._nvfp4_reusable_compaction(
            forward_batch=forward_batch,
            layer_id=layer_id,
            page_table_1=page_table_1,
        )
        if compaction is None:
            capacity = (
                self._nvfp4_context_capacity(
                    forward_batch, page_table_1, nvfp4_cache.shape[0]
                )
                if _NVFP4_DEVICE_COMPACTION
                and device_compaction_available(self.kv_cache_dim)
                else None
            )
            compaction = (
                compact_selected_slots(page_table_1, num_slots=nvfp4_cache.shape[0])
                if capacity is None
                else compact_selected_slots_device(
                    page_table_1,
                    num_slots=nvfp4_cache.shape[0],
                    capacity=capacity,
                )
            )
        self._log_nvfp4_compaction(forward_batch, compaction)
        self._nvfp4_context_compaction = (
            weakref.ref(forward_batch),
            layer_id,
            compaction,
        )
        return gather_dequant_nvfp4_mla_cache(
            nvfp4_cache,
            page_table_1,
            global_scale,
            head_dim=self.kv_cache_dim,
            page_size=self.physical_page_size,
            compaction=compaction,
            seq_lens_cpu=forward_batch.seq_lens_cpu,
        )

    def _log_nvfp4_compaction(self, forward_batch: ForwardBatch, compaction) -> None:
        """Record union/ctx of the first compaction of each of the first 20 forwards (one sync each)."""
        metadata = self.forward_metadata
        if (
            _P_LOG_STATE["compaction_logs_left"] <= 0
            or self._nvfp4_compaction_logged_for is metadata
            or forward_batch.seq_lens_cpu is None
        ):
            return
        self._nvfp4_compaction_logged_for = metadata
        _P_LOG_STATE["compaction_logs_left"] -= 1
        union = (
            int(compaction[2].item()) if len(compaction) == 3 else compaction[0].numel()
        )
        ctx = int(forward_batch.seq_lens_cpu.sum())
        logger.info(
            "DSA_P_COMPACTION union=%d ctx=%d union/ctx=%.3f picks=%d",
            union,
            ctx,
            union / max(ctx, 1),
            compaction[1].numel(),
        )

    def _nvfp4_reusable_compaction(
        self, *, forward_batch: ForwardBatch, layer_id: int, page_table_1: torch.Tensor
    ) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
        """The previous layer's prefill compaction, if this layer shares its top-k.

        A shared-top-k layer gets the same index tensor, so its page table and
        compaction are identical; reusing it skips the dedup and its host sync.
        """
        cached = self._nvfp4_context_compaction
        if (
            cached is None
            or cached[0]() is not forward_batch
            or cached[1] != layer_id - 1
            or not self._nvfp4_layer_skips_topk(layer_id)
            or cached[2][1].shape != page_table_1.shape
        ):
            return None
        return cached[2]

    def _nvfp4_context_capacity(
        self, forward_batch: ForwardBatch, page_table_1: torch.Tensor, num_slots: int
    ) -> Optional[int]:
        """Host-known bound on the distinct slots of a prefill batch, or None.

        Each query selects only its own request's tokens, so the distinct slots
        are at most the batch's context + new tokens (seq_lens), plus slot 0,
        which padding marks; never more than the pool or the index count.
        """
        seq_lens = forward_batch.seq_lens_cpu
        if seq_lens is None or self.attn_dcp_size > 1:
            return None
        return min(num_slots, int(seq_lens.sum()) + 1, page_table_1.numel() + 1)

    def _acquire_nvfp4_generation_scratch(
        self, num_rows: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return stable, grow-only FP8 and index scratch for this CUDA stream."""
        padded_rows = (
            (num_rows + self.physical_page_size - 1) // self.physical_page_size
        ) * self.physical_page_size
        if torch.cuda.is_current_stream_capturing():
            buffers = self._nvfp4_cuda_graph_scratch
            if buffers is None or buffers[0].shape[0] < padded_rows:
                capacity = 0 if buffers is None else buffers[0].shape[0]
                raise RuntimeError(
                    "NVFP4 DSA CUDA Graph scratch is undersized: "
                    f"required={padded_rows}, capacity={capacity}."
                )
            return buffers[0][:padded_rows], buffers[1][:num_rows]

        buffers = self._nvfp4_cuda_graph_scratch
        if (
            self._nvfp4_eager_borrows_graph_scratch
            and buffers is not None
            and buffers[0].shape[0] >= padded_rows
        ):
            return buffers[0][:padded_rows], buffers[1][:num_rows]

        stream_key = torch.cuda.current_stream().cuda_stream
        buffers = self._nvfp4_generation_scratch.get(stream_key)
        if buffers is None or buffers[0].shape[0] < padded_rows:
            fp8_scratch = torch.empty(
                (padded_rows, 1, self.kv_cache_dim),
                dtype=torch.float8_e4m3fn,
                device=self.device,
            )
            index_scratch = torch.empty(
                padded_rows, dtype=torch.int32, device=self.device
            )
            buffers = (fp8_scratch, index_scratch)
            self._nvfp4_generation_scratch[stream_key] = buffers
        return buffers[0][:padded_rows], buffers[1][:num_rows]

    def _forward_trtllm(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        seq_lens: torch.Tensor,
        save_kv_cache=True,
        # For multi-head latent attention
        q_rope: Optional[torch.Tensor] = None,
        k_rope: Optional[torch.Tensor] = None,
        topk_indices: Optional[torch.Tensor] = None,
        cos_sin_cache: Optional[torch.Tensor] = None,
        is_neox: Optional[bool] = False,
        llama_4_scaling: Optional[torch.Tensor] = None,
        is_prefill: bool = False,
    ) -> torch.Tensor:
        """Forward using TRT-LLM sparse MLA kernel."""
        cp_store_cache_loc = None
        import flashinfer.decode

        metadata = self.forward_metadata

        is_nvfp4_cache = is_float4_e2m1fn_x2(self.kv_cache_dtype)
        kv_written = False

        # The BF16 no-RoPE path passes a zero-width q_rope tensor.
        merge_query = q_rope is not None and self.qk_rope_head_dim > 0
        if self.d_nvfp4_trtrow:
            # q_rope is None when the verify q-prep side stream already wrote Q and K.
            if q_rope is not None:
                q = self._d_nvfp4_rope_quant_write(
                    q,
                    q_rope,
                    k,
                    k_rope,
                    layer,
                    forward_batch,
                    cos_sin_cache,
                    save_kv_cache,
                )
            merge_query = False
        elif self.kv_cache_dtype == torch.float8_e4m3fn:
            # For FP8 path, we quantize the query and rope parts and merge them into a single tensor
            # Note: rope application in deepseek_v2.py:forward_absorb_prepare is skipped for FP8 decode path of this trtllm_mla backend
            assert k_rope is not None, "For FP8 path k_rope should not be None."
            if q_rope is None:
                # CP overlap prepares fused RoPE/FP8 Q/K before the indexer.
                # Q is already merged and KV already replicated.
                assert cos_sin_cache is None
                assert q.dtype == k.dtype == k_rope.dtype == torch.float8_e4m3fn
                assert q.shape[-1] == self.kv_lora_rank + self.qk_rope_head_dim
            elif cos_sin_cache is None:
                q, k, k_rope = mla_quantize_for_fp8_no_rope(
                    q,
                    q_rope,
                    k.squeeze(1),
                    k_rope.squeeze(1),
                    self.kv_lora_rank,
                    self.qk_rope_head_dim,
                )
            else:
                rope_positions = forward_batch.positions
                in_prefill_cp = dsa_use_prefill_cp(forward_batch)
                if in_prefill_cp:
                    rope_positions = cp_local_rope_positions(
                        forward_batch, rope_positions, k
                    )
                    # Interleave BCG narrows q to the live local rows but hands
                    # k and k_rope over with the CP-aligned physical shard; the
                    # fused rope/quantize kernel needs one nnz, and the live
                    # rows are a prefix of the shard.
                    n_q = q.shape[0]
                    assert k.shape[0] >= n_q, (
                        "DSA prefill CP: local K shard has fewer rows than Q "
                        f"(k={k.shape[0]}, q={n_q}); live rows must be a prefix "
                        "of the CP-aligned shard"
                    )
                    if k.shape[0] > n_q:
                        k = k[:n_q]
                        k_rope = k_rope[:n_q]
                        rope_positions = rope_positions[:n_q]
                    assert rope_positions.shape[0] == k.shape[0], (
                        "DSA prefill CP: rope positions do not match the K rows "
                        f"after narrowing (positions={rope_positions.shape[0]}, "
                        f"k={k.shape[0]})"
                    )

                q, k, k_rope = mla_quantize_and_rope_for_fp8(
                    q,
                    q_rope,
                    k.squeeze(1),
                    k_rope.squeeze(1),
                    rope_positions,
                    cos_sin_cache,
                    is_neox,
                    self.kv_lora_rank,
                    self.qk_rope_head_dim,
                )
                if save_kv_cache and in_prefill_cp:
                    k, k_rope = get_cp_strategy().all_gather_dsa_trtllm_fp8_kv(
                        forward_batch, k, k_rope
                    )
                    # Store exactly the live global rows: BCG replay hands over
                    # a bucket-sized static out_cache_loc whose tail is padding.
                    n_store = cp_live_store_rows(
                        forward_batch, k.shape[0], "fp8 MLA KV"
                    )
                    k = k[:n_store]
                    k_rope = k_rope[:n_store]
                    cp_store_cache_loc = forward_batch.out_cache_loc[:n_store]
            merge_query = False
        elif is_nvfp4_cache:
            # The basic NVFP4 path lets forward_absorb_prepare apply RoPE in
            # BF16.  Keep the persistent KV in BF16 until the pool quantizes it,
            # while converting only Q to the FP8 format TRTLLM-GEN consumes.
            assert q_rope is not None and k_rope is not None
            if cos_sin_cache is None:
                q = concat_mla_absorb_q_general(q, q_rope).to(torch.float8_e4m3fn)
            elif _P_RECORDS_FUSED_Q:
                # SGLANG_DSA_P_RECORDS_FUSED_Q=1: q_rope and k_rope arrive un-RoPE'd; one K2 launch writes
                # the RoPE'd FP8 Q and the layer's 352 B records (no global scale; latent scale is in the weights).
                assert (
                    save_kv_cache
                    and not is_neox
                    and llama_4_scaling is None
                    and not layer.is_cross_attention
                    and not dsa_use_prefill_cp(forward_batch)
                ), "SGLANG_DSA_P_RECORDS_FUSED_Q: GPT-J RoPE, saved KV, no prefill CP"
                q = self._p_records_fused_q_write(
                    q, q_rope, k, k_rope, layer, forward_batch, cos_sin_cache
                )
                kv_written = True
            else:
                # SGLANG_NVFP4_FUSED_Q_ROPE=1: forward_absorb_prepare RoPE'd only k_rope (BF16, for the
                # pool writer); Q takes the FP8 path's fused RoPE + quantize. Its FP8 K outputs are unused.
                assert _NVFP4_FUSED_Q_ROPE and not dsa_use_prefill_cp(forward_batch), (
                    "NVFP4 DSA expects RoPE before the backend unless SGLANG_NVFP4_FUSED_Q_ROPE=1 (no prefill CP)."
                )
                q, _, _ = mla_quantize_and_rope_for_fp8(
                    q,
                    q_rope,
                    k.squeeze(1),
                    k_rope.squeeze(1),
                    forward_batch.positions,
                    cos_sin_cache,
                    is_neox,
                    self.kv_lora_rank,
                    self.qk_rope_head_dim,
                )
            merge_query = False

        # Save the new main-attention cache row.  The NVFP4 pool packs K here;
        # the FP8 pool simply scatters the already-quantized tensors.
        if save_kv_cache and not kv_written and not self.d_nvfp4_trtrow:
            assert k is not None and k_rope is not None, (
                "For populating trtllm_mla kv cache, both k_nope and k_rope should be not None."
            )
            cache_loc = (
                forward_batch.out_cache_loc
                if not layer.is_cross_attention
                else forward_batch.encoder_out_cache_loc
            )
            if cp_store_cache_loc is not None:
                cache_loc = cp_store_cache_loc
            self.kv_layers.layer(layer.layer_id).store_mla(layer, cache_loc, k, k_rope)

        if not is_nvfp4_cache and not self.d_nvfp4_trtrow:
            k_cache = self.kv_layers.read(layer.layer_id).key()
            kv_cache = k_cache.view(
                -1, self.physical_page_size, self.kv_cache_dim
            ).unsqueeze(1)

        if merge_query:
            q_nope = q.view(-1, layer.tp_q_head_num, layer.v_head_dim)
            q_rope_reshaped = q_rope.view(
                -1, layer.tp_q_head_num, layer.head_dim - layer.v_head_dim
            )
            q_all = concat_mla_absorb_q_general(q_nope, q_rope_reshaped)
        else:
            q_all = q.view(-1, layer.tp_q_head_num, layer.head_dim)

        shared_topk_indices = topk_indices

        # Eager DP attention can pad q beyond metadata that was deliberately
        # planned on the real draft batch. Pad top-k to the physical q shape,
        # then run decode attention only on metadata-backed rows. The output is
        # restored below before downstream MLP/EP collectives.
        if (self.use_fused_topk or not is_prefill) and topk_indices is not None:
            topk_indices = self._pad_topk_indices(topk_indices, q.shape[0])

        # Plan against the rows the kernel reads: prefill passes the per-token
        # dsa_cache_seqlens_int32, while cache_seqlens_int32 has one row per
        # request.
        seq_lens = metadata.cache_seqlens_int32 if seq_lens is None else seq_lens
        row_plan = _plan_live_rows(q_all.shape[0], seq_lens.shape[0], forward_batch)
        if row_plan.q_pad_rows:
            if is_prefill:
                raise AssertionError(
                    f"DSA prefill q rows ({q_all.shape[0]}) exceed metadata rows "
                    f"({row_plan.live_rows})"
                )
            # Eager decode under DP: run on the metadata-backed rows; the
            # output is zero-filled back to the physical batch below.
            q_all, topk_indices = _apply_q_row_plan(row_plan, q_all, topk_indices)

        logical_plan = (
            self._nvfp4_prefill_logical_plan(forward_batch, metadata)
            if is_prefill and is_nvfp4_cache
            else None
        )
        if self.d_nvfp4_trtrow and not self.d576_inplace:
            kv_cache, page_table_1 = self._d_nvfp4_dedup_gather(
                layer, forward_batch, topk_indices, shared_topk_indices
            )
        elif self.use_fused_topk:
            # With a logical plan the indexer's fused transform read the plan's
            # logical table, so these are already scratch rows.
            page_table_1 = self._get_fused_topk_page_table(topk_indices)
        elif is_prefill:
            # With a logical plan the transform's page table is request offset +
            # position, so its output is already the compact (scratch row) index.
            page_table_1 = transform_index_page_table_prefill(
                page_table=(
                    metadata.page_table_1 if logical_plan is None else logical_plan[0]
                ),
                topk_indices=topk_indices,
                extend_lens_cpu=metadata.dsa_extend_seq_lens_list,
                page_size=1,
                output_num_tokens=q.shape[0],
                page_table_is_expanded=(
                    forward_batch.forward_mode.is_target_verify()
                    or forward_batch.forward_mode.is_draft_extend_v2()
                ),
                cu_seqlens_q=metadata.cu_seqlens_q,
            )
        else:
            page_table_1 = transform_index_page_table_decode(
                page_table=metadata.page_table_1,
                topk_indices=topk_indices,
                page_size=1,
            )
        page_table_1, sparse_mla_top_k = self._pad_trtllm_sparse_page_table(
            page_table_1
        )
        if self.attn_dcp_size > 1 and not self.dsa_shards_index_k:
            page_table_1, seq_lens = localize_dcp_page_table(
                self._dcp_page_table_cache,
                metadata=metadata,
                layer_id=layer.layer_id,
                topk_indices=shared_topk_indices,
                page_table=page_table_1,
                dcp_size=self.attn_dcp_size,
                dcp_rank=self.attn_dcp_rank,
            )
        sparse_mla_top_k_lens = None
        if self.qk_rope_head_dim == 0:
            sparse_mla_top_k_lens = prepare_trtllm_nope_sparse_metadata(page_table_1)

        q_scale = 1.0
        # NVFP4 gather applies the cache's global dequantization scale before
        # casting to compact FP8, so no additional K descale belongs in BMM1.
        k_scale = (
            1.0
            if is_nvfp4_cache
            else (
                layer.k_scale_float
                if getattr(layer, "k_scale_float", None) is not None
                else 1.0
            )
        )
        bmm1_scale = q_scale * k_scale * layer.scaling

        if self.d576_inplace:
            from sglang.srt.mem_cache import dsa_trtrow_d

            # page_table_1: global token-level slot rows (page size 1), -1 holes.
            rows, heads, head_dim = q_all.shape
            # Invalid picks are already -1 holes (picks_to_slots_fused), so the planned constant lengths suffice.
            wrapper, lengths = dsa_trtrow_d.primts_plan(
                q_all.device, rows, heads, page_table_1.shape[1], self.qk_rope_head_dim
            )
            records, _ = self.token_to_kv_pool.get_nvfp4_mla_buffers(layer.layer_id)
            out = q_all.new_empty(
                (rows, 1, heads, self.kv_lora_rank), dtype=torch.bfloat16
            )
            wrapper.run(
                q_all.view(rows, 1, heads, head_dim),
                records.view(-1, 1, dsa_trtrow_d.FP8ROPE_RECORD_BYTES),
                page_table_1,
                lengths,
                softmax_scale=bmm1_scale,
                output_scale=1.0,
                out=out,
                validate=False,
            )
            if dsa_trtrow_d.check_active("read"):
                dsa_trtrow_d.check_read(
                    q_all,
                    records,
                    page_table_1,
                    lengths,
                    bmm1_scale,
                    out,
                    layer.layer_id,
                    forward_batch.forward_mode.name,
                )
            if heads != layer.tp_q_head_num:
                out = out[..., : layer.tp_q_head_num, :].contiguous()
            return _restore_live_rows(out, row_plan)

        batch_size, num_heads, head_dim = q_all.shape

        multi_ctas_kv_counter_buffer = self._multi_ctas_kv_counter_for(batch_size)

        kernel_heads = _trtllm_padded_heads(num_heads)
        if kernel_heads != num_heads:
            padded_q = q_all.new_zeros((batch_size, kernel_heads, head_dim))
            padded_q[:, :num_heads].copy_(q_all)
            q_all = padded_q
        q = q_all.view(batch_size, 1, kernel_heads, head_dim)
        if is_nvfp4_cache:
            from sglang.kernels.ops.attention.dsa.nvfp4_mla_cache import (
                gather_dequant_nvfp4_mla_cache_generation,
            )

            nvfp4_cache, global_scale = self.token_to_kv_pool.get_nvfp4_mla_buffers(
                layer.layer_id
            )
            use_context_gather = is_prefill and not (
                forward_batch.forward_mode.is_target_verify()
                or forward_batch.forward_mode.is_draft_extend_v2()
            )
            if use_context_gather:
                kv, page_table_1 = self._nvfp4_context_gather(
                    forward_batch,
                    layer.layer_id,
                    page_table_1,
                    nvfp4_cache,
                    global_scale,
                    logical_plan,
                )
            else:
                output_scratch, index_scratch = self._acquire_nvfp4_generation_scratch(
                    page_table_1.numel()
                )
                kv, page_table_1 = gather_dequant_nvfp4_mla_cache_generation(
                    nvfp4_cache,
                    page_table_1,
                    global_scale,
                    head_dim=self.kv_cache_dim,
                    page_size=self.physical_page_size,
                    output=output_scratch,
                    compact_indices=index_scratch,
                    seq_lens_cpu=forward_batch.seq_lens_cpu,
                )
        else:
            kv = kv_cache.view(-1, 1, self.physical_page_size, self.kv_cache_dim)
        block_tables = page_table_1.unsqueeze(1)
        if row_plan.meta_pad_rows:
            # CP graph metadata includes the physical shard's padding; its
            # eager attention bridge can narrow Q to the live local rows.
            seq_lens = seq_lens[: row_plan.live_rows]

        attention_kwargs = dict(
            kv_cache=kv,
            workspace_buffer=self.workspace_buffer,
            qk_nope_head_dim=self.qk_nope_head_dim,
            kv_lora_rank=self.kv_lora_rank,
            qk_rope_head_dim=self.qk_rope_head_dim,
            max_seq_len=metadata.max_seq_len_k,
            sparse_mla_top_k=sparse_mla_top_k,
            bmm1_scale=bmm1_scale,
            backend="trtllm-gen",
            skip_softmax_threshold_scale_factor=envs.SGLANG_SKIP_SOFTMAX_DECODE_THRESHOLD_SCALE_FACTOR.get(),
            sparse_mla_top_k_lens=sparse_mla_top_k_lens,
            multi_ctas_kv_counter_buffer=multi_ctas_kv_counter_buffer,
        )

        if self.attn_dcp_size > 1 and not self.dsa_shards_index_k:
            out, lse = dcp_trtllm_sparse_attention(
                query=q,
                block_tables=block_tables,
                seq_lens=seq_lens,
                cu_seqlens_q=self.get_device_int32_arange(batch_size + 1),
                **attention_kwargs,
            )
            # Q may already contain head padding from the fused FP8 builder.
            # Restore the layer's logical head count for both Q preparation paths.
            output_heads = layer.tp_q_head_num
            if kernel_heads != output_heads:
                out = out[..., :output_heads, :].contiguous()
                lse = lse[:, :output_heads].contiguous()
            if row_plan.q_pad_rows:
                lse = torch.cat(
                    [
                        lse,
                        lse.new_full((row_plan.q_pad_rows, output_heads), -torch.inf),
                    ]
                )
            return _restore_live_rows(out, row_plan), lse

        out = flashinfer.decode.trtllm_batch_decode_with_kv_cache_mla(
            query=q,
            block_tables=block_tables,
            seq_lens=seq_lens,
            **attention_kwargs,
        )
        if kernel_heads != layer.tp_q_head_num:
            out = out[..., : layer.tp_q_head_num, :].contiguous()
        return _restore_live_rows(out, row_plan)

    def _p_records_fused_q_write(
        self,
        q: torch.Tensor,
        q_rope: torch.Tensor,
        k: torch.Tensor,
        k_rope: torch.Tensor,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        cos_sin_cache: torch.Tensor,
    ) -> torch.Tensor:
        """RoPE'd FP8 Q [T, H, 576]; the same launch writes K into the layer's records, at the
        ids and layer that store_mla would use."""
        q_nope = q.view(-1, layer.tp_q_head_num, layer.v_head_dim)
        q_pe = q_rope.view(-1, layer.tp_q_head_num, layer.head_dim - layer.v_head_dim)
        q_out = q_pe.new_empty(
            (q_pe.shape[0], q_pe.shape[1], self.kv_cache_dim), dtype=torch.float8_e4m3fn
        )
        kv_layer = self.kv_layers.layer(layer.layer_id)
        cache_loc = forward_batch.out_cache_loc
        if kv_layer.plain:
            kv_layer.view.set_mla_kv_buffer_fused_q(
                layer,
                cache_loc,
                q_nope,
                q_pe,
                k,
                k_rope,
                cos_sin_cache,
                forward_batch.positions,
                q_out,
            )
        else:
            kv_layer.view.set_mla_kv_buffer_fused_q(
                layer,
                kv_layer._write_loc(layer, cache_loc),
                q_nope,
                q_pe,
                k,
                k_rope,
                cos_sin_cache,
                forward_batch.positions,
                q_out,
                layer_id_override=kv_layer.view_layer_id,
            )
        return q_out

    def _d_nvfp4_rope_quant_write(
        self,
        q: torch.Tensor,
        q_rope: torch.Tensor,
        k: torch.Tensor,
        k_rope: torch.Tensor,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        cos_sin_cache: torch.Tensor,
        save_kv_cache: bool,
    ) -> torch.Tensor:
        """RoPE'd FP8 Q [T, H, 576]; the same launch writes K into the layer's TRT rows."""
        from sglang.kernels.ops.attention.dsa.nvfp4_trtrow_d import rope_quantize_write
        from sglang.srt.mem_cache import dsa_trtrow_d

        # The writer replaces mla_quantize_and_rope_for_fp8 + set_mla_kv_buffer.
        assert save_kv_cache and cos_sin_cache is not None
        dsa_trtrow_d.note_capture(forward_batch.forward_mode, "writer")
        kv_rows, _ = self.token_to_kv_pool.get_nvfp4_mla_buffers(layer.layer_id)
        q_out = q_rope.new_empty(
            (q_rope.shape[0], q_rope.shape[1], self.kv_cache_dim),
            dtype=torch.float8_e4m3fn,
        )
        if self.d576_inplace:
            from sglang.kernels.ops.attention.dsa.nvfp4_fp8rope_fused2_d import (
                rope_quantize_write_record,
            )

            # Same launch shape; K goes into the layer's 352-byte records (no global scale).
            if dsa_trtrow_d.check_active("read"):
                dsa_trtrow_d.stash_q(q, q_rope, forward_batch.positions, cos_sin_cache)
            check = dsa_trtrow_d.check_active("write")
            debug_pe = (
                torch.empty((k.shape[0], 32), dtype=torch.int32, device=k.device)
                if check
                else None
            )
            rope_quantize_write_record(
                q,
                q_rope,
                k,
                k_rope,
                cos_sin_cache,
                forward_batch.positions,
                forward_batch.out_cache_loc,
                q_out,
                kv_rows,
                self.token_to_kv_pool.kv_global_quant_scale,
                debug_pe=debug_pe,
            )
            if check:
                dsa_trtrow_d.check_write(
                    kv_rows,
                    forward_batch.out_cache_loc,
                    k,
                    debug_pe.view(torch.bfloat16).view(k.shape[0], 64),
                    layer.layer_id,
                    forward_batch.forward_mode.name,
                )
            return q_out
        rope_quantize_write(
            q,
            q_rope,
            k,
            k_rope,
            cos_sin_cache,
            forward_batch.positions,
            forward_batch.out_cache_loc,
            q_out,
            kv_rows,
            self.token_to_kv_pool.kv_global_quant_scale,
        )
        return q_out

    def _d_nvfp4_dedup_gather(
        self,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        topk_indices: torch.Tensor,
        share_key: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """FP8 rows of each request's unique top-k picks as a paged KV cache, and the
        picks remapped to those rows (the sparse block table)."""
        from sglang.kernels.ops.attention.dsa.nvfp4_trtrow_d import dedup_gather
        from sglang.srt.mem_cache import dsa_trtrow_d

        if self.d576_inplace:
            dsa_trtrow_d.refuse_d576("the dedup gather")
        kv_rows, global_scale = self.token_to_kv_pool.get_nvfp4_mla_buffers(
            layer.layer_id
        )
        scratch, ulist, remap, counters, stats = dsa_trtrow_d.buffers(
            self.device,
            topk_indices.shape[0],
            self.dsa_index_topk,
            self.physical_page_size,
        )
        dsa_trtrow_d.note_capture(forward_batch.forward_mode, "dedup")
        local_layer = layer.layer_id - self.token_to_kv_pool.start_layer
        if local_layer == 0:
            # Every forward starts both counters at zero; the layers then alternate them.
            counters.zero_()
            self._d_nvfp4_union = None
            counts = self.__dict__.get("_d_nvfp4_group_counts")
            if counts:  # the previous captured forward's unions / reused layers (boot proof of the reuse)
                for (fmode, rows), (unions, reused) in counts.items():
                    logger.info(
                        "D_NVFP4_UNION_GROUPS mode=%s rows=%d unions=%d reused=%d verify=%d",
                        fmode,
                        rows,
                        unions,
                        reused,
                        int(dsa_trtrow_d.GROUP_VERIFY),
                    )
                counts.clear()
        # Per-row KV lengths: a verify row never reads past its own causal position.
        seq_lens = self.forward_metadata.dsa_seqlens_expanded
        rows_per_req = (
            1
            if forward_batch.forward_mode.is_decode_or_idle()
            else self.speculative_num_draft_tokens
        )
        mode, parity = 0, local_layer & 1
        if dsa_trtrow_d.UNION_PER_GROUP and rows_per_req > 1:
            # Layers of one shared-indexer group get the same top-k object: the union (picks, seq lens,
            # req_to_token, W) is the same, so only its first layer builds it. Unions alternate parity.
            last = getattr(self, "_d_nvfp4_union", None)
            if (
                last is not None
                and share_key is not None
                and last[0] is share_key
                and last[1] == topk_indices.shape
            ):
                mode, parity = 1, last[2]
            else:
                parity = 0 if last is None else 1 - last[2]
                self._d_nvfp4_union = (share_key, topk_indices.shape, parity)
            if torch.cuda.is_current_stream_capturing():
                key = (forward_batch.forward_mode.name.lower(), topk_indices.shape[0])
                n = self.__dict__.setdefault("_d_nvfp4_group_counts", {}).setdefault(
                    key, [0, 0]
                )
                n[mode] += 1
        if mode == 1 and dsa_trtrow_d.GROUP_VERIFY:
            s_ulist, s_remap, s_counters, vstats = dsa_trtrow_d.shadow(
                self.device,
                topk_indices.shape[0],
                self.dsa_index_topk,
                self.physical_page_size,
            )
            s_counters.zero_()
            dedup_gather(
                kv_rows,
                topk_indices,
                seq_lens,
                self.req_to_token,
                forward_batch.req_pool_indices,
                s_ulist,
                s_remap,
                s_counters,
                scratch,
                global_scale,
                rows_per_req,
                self.req_to_token.shape[1],
                0,
                mode=2,
            )
            valid = remap >= 0
            slot = torch.where(valid, ulist[remap.clamp(min=0).long()], -1)
            s_slot = torch.where(s_remap >= 0, s_ulist[s_remap.clamp(min=0).long()], -1)
            vstats[0] += 1
            vstats[1] += valid.sum()
            vstats[2] += (slot != s_slot).sum()
        dedup_gather(
            kv_rows,
            topk_indices,
            seq_lens,
            self.req_to_token,
            forward_batch.req_pool_indices,
            ulist,
            remap,
            counters,
            scratch,
            global_scale,
            rows_per_req,
            self.req_to_token.shape[1],
            parity,
            stats=stats if mode == 0 else None,
            mode=mode,
        )
        return (
            scratch.view(-1, self.physical_page_size, self.kv_cache_dim).unsqueeze(1),
            remap,
        )

    def _pad_topk_indices(
        self, topk_indices: torch.Tensor, num_tokens: int
    ) -> torch.Tensor:
        current_tokens = topk_indices.shape[0]
        if current_tokens == num_tokens:
            return topk_indices

        assert current_tokens <= num_tokens, (
            f"topk_indices rows ({current_tokens}) > num_tokens ({num_tokens}); "
            "this indicates a mismatch between indexer output and q layout."
        )

        pad_size = num_tokens - current_tokens
        padding = torch.full(
            (pad_size, topk_indices.shape[1]),
            -1,
            dtype=topk_indices.dtype,
            device=topk_indices.device,
        )
        return torch.cat([topk_indices, padding], dim=0)

    def get_cuda_graph_seq_len_fill_value(self):
        """Get the fill value for sequence length in CUDA graph."""
        return 1

    def set_dsa_prefill_impl(self, forward_batch: Optional[ForwardBatch] = None):
        """
        Decide all attention prefill dispatch strategies for this batch.
        """
        # Hoisted in __init__ (import cost is per-call otherwise).
        is_in_breakable_cuda_graph = self._is_in_breakable_cuda_graph
        is_in_tc_piecewise_cuda_graph = self._is_in_tc_piecewise_cuda_graph
        get_device_sm = self._get_device_sm
        is_blackwell = self._is_blackwell

        # Decide MHA vs MLA
        if is_in_tc_piecewise_cuda_graph() or is_in_breakable_cuda_graph():
            # Can't branch on seq_lens_cpu in graph replay, force MHA off to
            # guarantee correctness.
            self.use_mha = False
        elif (
            forward_batch and forward_batch.forward_mode.is_extend_without_speculative()
        ):
            # Check if sequence meets criteria for MHA_ONE_SHOT
            assert forward_batch.seq_lens_cpu is not None
            max_kv_len = forward_batch.seq_lens_cpu.max().item()
            sum_seq_lens = sum(forward_batch.seq_lens_cpu)
            device_sm = get_device_sm()

            # Requirements: H200/B200/MI355X, short sequences, supported dtype, fits in chunk
            self.use_mha = (
                self.supports_mha_one_shot
                and (
                    device_sm == 90
                    or (device_sm >= 100 and device_sm < 110)
                    or _IS_GFX95
                )  # SM90/SM100 (NVIDIA) or gfx95x (MI355X)
                and max_kv_len
                <= envs.SGLANG_DSA_PREFILL_DENSE_ATTN_KV_LEN_THRESHOLD.get()  # Short enough for MHA
                and self.token_to_kv_pool.dtype in [torch.bfloat16, torch.float8_e4m3fn]
                and sum_seq_lens
                <= forward_batch.get_max_chunk_capacity()  # Fits in chunk
                and (not is_dsa_enable_prefill_cp())  # CP not enabled
                and (self.hisparse_coordinator is None)
            )
        else:
            self.use_mha = False  # Decode/verify always use MLA

        # Set MLA implementation only if not using MHA
        if not self.use_mha and self.enable_auto_select_prefill_impl:
            if self.dsa_kv_cache_store_fp8:
                if (
                    is_blackwell()
                    and forward_batch is not None
                    and forward_batch.forward_mode == ForwardMode.EXTEND
                ):
                    total_kv_tokens = forward_batch.seq_lens_sum
                    total_q_tokens = forward_batch.extend_num_tokens
                    # Heuristic based on benchmarking flashmla_kv vs flashmla_sparse + dequantize_k_cache_paged_dsa
                    if total_kv_tokens < total_q_tokens * 512:
                        self.dsa_prefill_impl = "flashmla_sparse"
                        return
                self.dsa_prefill_impl = "flashmla_kv"
            else:
                # bf16 kv cache
                self.dsa_prefill_impl = "flashmla_sparse"

    def get_topk_transform_method(
        self, forward_mode: Optional[ForwardMode] = None
    ) -> TopkTransformMethod:
        """
        SGLANG_DSA_FUSE_TOPK controls whether to fuse the topk transform into the topk kernel.
        This method is used to select the topk transform method which can be fused or unfused.
        """
        if (
            # disable for MTP
            (
                self.dsa_kv_cache_store_fp8
                or self.dsa_prefill_impl == "flashmla_sparse_q8"
            )
            # flashmla_sparse_q8 always gathers KV into a contiguous fp8 buffer;
            # it is RAGGED whatever the pool dtype, since its dispatch lives there.
            # triton_sparse_mla is listed for an fp8 pool: its dispatch also
            # dequantizes inside the RAGGED branch and its kernel is bf16-only.
            and self.dsa_prefill_impl
            in ("flashmla_sparse", "flashmla_sparse_q8", "triton_sparse_mla")
            and forward_mode == ForwardMode.EXTEND
        ):
            topk_transform_method = TopkTransformMethod.RAGGED
        elif self.dsa_shards_index_k and forward_mode == ForwardMode.EXTEND:
            topk_transform_method = TopkTransformMethod.RAGGED
        else:
            topk_transform_method = TopkTransformMethod.PAGED
        return topk_transform_method

    def get_indexer_metadata(
        self, layer_id: int, forward_batch: ForwardBatch
    ) -> DSAIndexerMetadata:
        self._join_replay_metadata()
        force_unfused = not self.use_fused_topk or (
            self.hisparse_coordinator is not None
            and (
                forward_batch.forward_mode.is_decode_or_idle()
                or forward_batch.forward_mode.is_target_verify()
            )
        )
        attn_metadata = self.forward_metadata
        if _P_LOGICAL_GATHER and not force_unfused:
            attn_metadata = self._nvfp4_fused_indexer_metadata(
                forward_batch, attn_metadata
            )
        return DSAIndexerMetadata(
            attn_metadata=attn_metadata,
            topk_transform_method=self.get_topk_transform_method(
                forward_batch.forward_mode
            ),
            topk_backend=self.dsa_topk_backend,
            paged_mqa_schedule_metadata=self.forward_metadata.paged_mqa_schedule_metadata,
            paged_mqa_ctx_lens_2d=self.forward_metadata.paged_mqa_ctx_lens_2d,
            force_unfused_topk=force_unfused,
            packed_extend_topk=self.dsa_packed_extend_topk,
            dcp_size=1 if self.dsa_shards_index_k else self.attn_dcp_size,
        )

    def _nvfp4_fused_indexer_metadata(self, forward_batch: ForwardBatch, metadata):
        """SGLANG_DSA_P_LOGICAL_GATHER, fused top-k: the metadata whose page_table_1 is the
        plan's logical table (fused transform output = scratch rows), else ``metadata``."""
        cached = self._nvfp4_logical_indexer_metadata
        if cached is not None and cached[0] is metadata:
            return cached[1]
        plan = self._nvfp4_prefill_logical_plan(forward_batch, metadata)
        out = metadata if plan is None else replace(metadata, page_table_1=plan[0])
        self._nvfp4_logical_indexer_metadata = (metadata, out)
        return out

    def _compute_flashmla_metadata(
        self,
        cache_seqlens: torch.Tensor,
        seq_len_q: int,
        num_heads_q: Optional[int] = None,
    ):
        if num_heads_q is None:
            num_heads_q = self.flashmla_kv_num_q_heads

        flashmla_metadata, num_splits = self._call_get_mla_metadata(
            cache_seqlens=cache_seqlens,
            # TODO doc says `num_q_tokens_per_q_seq * num_heads_q // num_heads_k`
            #      but the name looks like need seq_len_q?
            num_q_tokens_per_head_k=seq_len_q * num_heads_q // 1,
            num_heads_k=1,
            num_heads_q=num_heads_q,
            is_fp8_kvcache=True,
            topk=self.dsa_index_topk,
        )

        return DSAFlashMLAMetadata(
            flashmla_metadata=flashmla_metadata,
            num_splits=num_splits,
        )


class DeepseekSparseAttnMultiStepBackend:
    _draft_decode_logged = False  # one log line per process
    # Per-step draft decode replays from precomputed GPU metadata; opt out so
    # decide_needs_cpu_seq_lens' OR over the backends stays False.
    needs_cpu_seq_lens: bool = False

    def __init__(
        self,
        model_runner: ModelRunner,
        topk: int,
        speculative_num_steps: int,
        seed_dsa_topk_from_draft_extend: bool = False,
    ):
        self.topk = topk
        self.speculative_num_steps = speculative_num_steps
        self._sink_pad_cache: dict[tuple[int, int], torch.Tensor] = {}
        self.attn_backends = []
        for i in range(self.speculative_num_steps - 1):
            self.attn_backends.append(
                DeepseekSparseAttnBackend(
                    model_runner,
                    speculative_step_id=i,
                    topk=self.topk,
                    speculative_num_steps=self.speculative_num_steps,
                    seed_dsa_topk_from_draft_extend=seed_dsa_topk_from_draft_extend,
                )
            )
        self.draft_schedule_refresh_steps = self._draft_schedule_refresh_steps(
            seed_dsa_topk_from_draft_extend
        )
        # bs -> draft_decode_metadata_writable; reset when that bs is captured.
        self._draft_decode_writable: dict[int, bool] = {}

    def _draft_schedule_refresh_steps(
        self, seed_dsa_topk_from_draft_extend: bool
    ) -> range:
        # Steps that reuse the draft-extend indexer top-k never run the indexer,
        # so their DeepGEMM paged-MQA schedule is never read.
        if seed_dsa_topk_from_draft_extend:
            return range(0)
        # The precompute replay refreshes every step but the 3-way-copy ones.
        first = 3 if self.speculative_num_steps > 3 else 0
        return range(first, len(self.attn_backends))

    def init_forward_metadata(self, forward_batch: ForwardBatch):
        for i in range(self.speculative_num_steps - 1):
            self.attn_backends[i].init_forward_metadata(forward_batch)

    def init_cuda_graph_state(self, max_bs: int, max_num_tokens: int):
        # The draft steps replay in order within one graph, so they share one
        # NVFP4 gather scratch.
        nvfp4_graph_scratch = None
        for i in range(self.speculative_num_steps - 1):
            backend = self.attn_backends[i]
            backend.init_cuda_graph_state(
                max_bs, max_num_tokens, nvfp4_graph_scratch=nvfp4_graph_scratch
            )
            nvfp4_graph_scratch = backend._nvfp4_cuda_graph_scratch

    def init_forward_metadata_out_graph(
        self,
        forward_batch: ForwardBatch,
        in_capture: bool = False,
    ):
        from sglang.srt.model_executor.forward_batch_info import build_inner_fb_view

        inner_fb = None
        if in_capture or any(
            backend.requires_eager_metadata for backend in self.attn_backends
        ):
            inner_fb = build_inner_fb_view(
                forward_batch,
                bs=forward_batch.batch_size,
                forward_mode=ForwardMode.DECODE,
            )
        if in_capture:
            for i in range(self.speculative_num_steps - 1):
                self.attn_backends[i].init_forward_metadata_out_graph(
                    inner_fb, in_capture=True
                )
            self._draft_decode_writable.pop(forward_batch.batch_size, None)
            return

        self._init_forward_metadata_replay(forward_batch)
        if inner_fb is not None:
            for backend in self.attn_backends:
                if backend.requires_eager_metadata:
                    backend.init_kernel_metadata(inner_fb)

    def _init_forward_metadata_replay(self, forward_batch: ForwardBatch) -> None:
        bs = forward_batch.batch_size
        writable = self._draft_decode_writable.get(bs)
        if writable is None:
            writable = draft_decode_metadata_writable(self.attn_backends, bs)
            self._draft_decode_writable[bs] = writable
            if not type(self)._draft_decode_logged:
                type(self)._draft_decode_logged = True
                logger.info(
                    "DSA draft-decode replay metadata: %s (first decision at bs %d, "
                    "%d step backends)",
                    "one bounded launch" if writable else "precompute + copies",
                    bs,
                    len(self.attn_backends),
                )
        if writable:
            write_draft_decode_metadata(
                backends=self.attn_backends,
                seq_lens=forward_batch.seq_lens,
                req_pool_indices=forward_batch.req_pool_indices,
                bs=bs,
                schedule_refresh_steps=self.draft_schedule_refresh_steps,
            )
            return

        # Precompute metadata once (shared across all backends)
        precomputed = self.attn_backends[0]._precompute_replay_metadata(
            bs=bs,
            req_pool_indices=forward_batch.req_pool_indices,
            seq_lens=forward_batch.seq_lens,
            seq_lens_cpu=forward_batch.seq_lens_cpu,
            forward_mode=ForwardMode.DECODE,
        )

        if self.attn_backends[0].experimental_kpool_metadata_fusion:
            first = self.attn_backends[0]
            first.init_forward_metadata_replay_cuda_graph_from_precomputed(
                bs=bs, precomputed=precomputed, forward_mode=ForwardMode.DECODE
            )
            for backend in self.attn_backends[1 : self.speculative_num_steps - 1]:
                backend._copy_replay_metadata_from_sibling(
                    src_backend=first,
                    bs=bs,
                    precomputed=precomputed,
                    forward_mode=ForwardMode.DECODE,
                )
            return

        # Use multi-backend fused copy when we have 3 or more backends
        # This is 3x faster than calling the single-backend copy 3 times
        if (
            self.speculative_num_steps > 3
            and not self.attn_backends[0].dsa_drop_wide_page_table
        ):
            try:
                from sglang.kernels.ops.attention.dsa.fused_metadata_copy import (
                    fused_metadata_copy_multi_cuda,
                )

                metadata0 = self.attn_backends[0].decode_cuda_graph_metadata[bs]
                metadata1 = self.attn_backends[1].decode_cuda_graph_metadata[bs]
                metadata2 = self.attn_backends[2].decode_cuda_graph_metadata[bs]

                # Set dsa_prefill_impl for first 3 backends (required by the method)
                for i in range(3):
                    self.attn_backends[i].set_dsa_prefill_impl(forward_batch=None)

                # Prepare FlashMLA tensors if needed
                flashmla_num_splits_src = None
                flashmla_metadata_src = None
                flashmla_num_splits_dst0 = None
                flashmla_num_splits_dst1 = None
                flashmla_num_splits_dst2 = None
                flashmla_metadata_dst0 = None
                flashmla_metadata_dst1 = None
                flashmla_metadata_dst2 = None

                if precomputed.flashmla_metadata is not None:
                    flashmla_num_splits_src = precomputed.flashmla_metadata.num_splits
                    flashmla_metadata_src = (
                        precomputed.flashmla_metadata.flashmla_metadata
                    )
                    flashmla_num_splits_dst0 = metadata0.flashmla_metadata.num_splits
                    flashmla_num_splits_dst1 = metadata1.flashmla_metadata.num_splits
                    flashmla_num_splits_dst2 = metadata2.flashmla_metadata.num_splits
                    flashmla_metadata_dst0 = (
                        metadata0.flashmla_metadata.flashmla_metadata
                    )
                    flashmla_metadata_dst1 = (
                        metadata1.flashmla_metadata.flashmla_metadata
                    )
                    flashmla_metadata_dst2 = (
                        metadata2.flashmla_metadata.flashmla_metadata
                    )

                # Call the multi-backend fused kernel for first 3 backends
                fused_metadata_copy_multi_cuda(
                    # Source tensors
                    precomputed.cache_seqlens,
                    precomputed.cu_seqlens_k,
                    precomputed.page_indices,
                    precomputed.dsa_cache_seqlens,
                    precomputed.dsa_cu_seqlens_k,
                    precomputed.real_page_table,
                    flashmla_num_splits_src,
                    flashmla_metadata_src,
                    # Destination tensors for backend 0
                    metadata0.cache_seqlens_int32,
                    metadata0.cu_seqlens_k,
                    metadata0.page_table_1,
                    metadata0.dsa_cache_seqlens_int32,
                    metadata0.dsa_cu_seqlens_k,
                    (
                        metadata0.real_page_table
                        if precomputed.real_page_table is not None
                        else None
                    ),
                    flashmla_num_splits_dst0,
                    flashmla_metadata_dst0,
                    # Destination tensors for backend 1
                    metadata1.cache_seqlens_int32,
                    metadata1.cu_seqlens_k,
                    metadata1.page_table_1,
                    metadata1.dsa_cache_seqlens_int32,
                    metadata1.dsa_cu_seqlens_k,
                    (
                        metadata1.real_page_table
                        if precomputed.real_page_table is not None
                        else None
                    ),
                    flashmla_num_splits_dst1,
                    flashmla_metadata_dst1,
                    # Destination tensors for backend 2
                    metadata2.cache_seqlens_int32,
                    metadata2.cu_seqlens_k,
                    metadata2.page_table_1,
                    metadata2.dsa_cache_seqlens_int32,
                    metadata2.dsa_cu_seqlens_k,
                    (
                        metadata2.real_page_table
                        if precomputed.real_page_table is not None
                        else None
                    ),
                    flashmla_num_splits_dst2,
                    flashmla_metadata_dst2,
                    # Parameters
                    bs,
                    precomputed.max_len,
                    precomputed.seqlens_expanded_size,
                )

                for backend, metadata in zip(
                    self.attn_backends[:3],
                    (metadata0, metadata1, metadata2),
                    strict=True,
                ):
                    backend._update_kpool_metadata_from_precomputed(
                        metadata, precomputed, ForwardMode.DECODE
                    )
                    backend.forward_metadata = metadata

                # Copy remaining backends one by one (if > 3 backends)
                for i in range(3, self.speculative_num_steps - 1):
                    self.attn_backends[
                        i
                    ].init_forward_metadata_replay_cuda_graph_from_precomputed(
                        bs=bs,
                        precomputed=precomputed,
                        forward_mode=ForwardMode.DECODE,
                    )
            except (ImportError, Exception) as e:
                # Fallback to loop if multi-backend kernel not available or fails
                if isinstance(e, ImportError):
                    print(
                        "Warning: Multi-backend fused metadata copy kernel not available, falling back to loop."
                    )
                else:
                    print(
                        f"Warning: Multi-backend fused metadata copy kernel failed with error: {e}, falling back to loop."
                    )
                for i in range(self.speculative_num_steps - 1):
                    self.attn_backends[
                        i
                    ].init_forward_metadata_replay_cuda_graph_from_precomputed(
                        bs=bs,
                        precomputed=precomputed,
                        forward_mode=ForwardMode.DECODE,
                    )
        else:
            # Copy to each backend and refresh its derived metadata independently.
            for i in range(self.speculative_num_steps - 1):
                self.attn_backends[
                    i
                ].init_forward_metadata_replay_cuda_graph_from_precomputed(
                    bs=bs,
                    precomputed=precomputed,
                    forward_mode=ForwardMode.DECODE,
                )

    def init_forward_metadata_in_graph(self, forward_batch: ForwardBatch) -> None:
        for i in range(self.speculative_num_steps - 1):
            self.attn_backends[i].init_forward_metadata_in_graph(forward_batch)
