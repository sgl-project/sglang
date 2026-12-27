from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import (
    TYPE_CHECKING,
    Any,
    Dict,
    List,
    Literal,
    Optional,
    Tuple,
    TypeAlias,
    Union,
)

import torch

from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
from sglang.srt.configs.model_config import (
    dsa_draft_shards_under_dcp,
    dsa_shared_kv_providers,
    dsa_supports_dense_attention,
    get_dsa_index_topk,
    is_deepseek_dsa,
    is_kimi_k31,
    is_q8_raw_fp8_nope_layout,
    uses_dsa_fp8_cast_on_write,
)
from sglang.srt.constants import GPU_MEMORY_TYPE_CUDA_GRAPH
from sglang.srt.runtime_context import (
    get_buffer,
    get_exec,
    get_parallel,
    get_platform,
    get_schedule,
    get_spec,
    max_prefill_buffer_tokens,
    max_speculative_num_draft_tokens,
)

logger = logging.getLogger(__name__)
from sglang.kernels.ops._cuda_arch_guard import SM100_SM103_CAPABILITIES
from sglang.kernels.ops.attention.dsa.dequant_k_cache import (
    concat_cast_kv_fp8_pad,
    gather_cast_kv_fp8_pad_paged,
    gather_dequant_requant_fp8_paged_dsa,
)
from sglang.kernels.ops.attention.dsa.metadata import gather_physical_token_table
from sglang.kernels.ops.attention.dsa.shard_q_layout import swap_leading_dims
from sglang.kernels.ops.attention.dsa.transform_index import (
    prepare_trtllm_nope_sparse_metadata,
    transform_index_page_table_decode,
    transform_index_page_table_prefill,
)
from sglang.kernels.ops.attention.glm_loop_sparse_decode import SparseDecodeWorkspace
from sglang.kernels.ops.attention.metadata import q8kv8_topk_length_from_indices
from sglang.kernels.ops.attention.mla_qk_prep import (
    concat_and_cast_q_fp8_heads,
    concat_and_cast_q_fp8_pad,
)
from sglang.kernels.ops.attention.pad import seqlens_expand_triton
from sglang.kernels.ops.attention.utils import (
    concat_mla_absorb_q_general,
    mla_quantize_and_rope_for_fp8,
    mla_quantize_for_fp8_no_rope,
)
from sglang.kernels.ops.quantization.dsa_quant_k_cache import quantize_k_cache
from sglang.srt.configs.glm_loop import is_glm_loop_config, resolve_glm_loop_layout
from sglang.srt.configs.model_config import (
    get_dsa_index_kpool,
)
from sglang.srt.environ import envs
from sglang.srt.layers.attention.base_attn_backend import AttentionBackend
from sglang.srt.layers.attention.dsa import dsa_loop
from sglang.srt.layers.attention.dsa.dsa_backend_fused_qpad import (
    DeepseekSparseAttnBackendFusedQPadMixin,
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
    dcp_gathered_page_table,
    dcp_gathered_prefill_crossover,
    dcp_trtllm_sparse_attention,
    dcp_use_gathered_prefill,
    fold_attention_sink,
    localize_dcp_page_table,
)
from sglang.srt.layers.attention.dsa.dsa_dcp_sharded import (
    dcp_gather_request_rows,
    init_dcp_candidate_all_gather,
    init_dcp_fused_topk,
    init_dcp_topk_merge,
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
from sglang.srt.layers.attention.dsa.prims_ts import (
    PrimsTSSparseMLA,
    check_prims_ts_sparse_mla_support,
)
from sglang.srt.layers.attention.dsa.sparse_rows import SparseRowCache, sparse_row_cache
from sglang.srt.layers.attention.dsa.utils import (
    can_dsa_prefill_cp_interleave,
    compute_dsa_seqlens,
    dsa_cache_seqlens_may_be_padded,
    dsa_use_prefill_cp,
    is_dsa_enable_prefill_cp,
    pad_dsa_cache_seqlens,
    resolve_num_sms,
    resolve_paged_mqa_logits_metadata_fn,
    shard_q_row_bounds,
    should_use_dsa_fused_topk,
)
from sglang.srt.layers.attention.kv_shard_hooks import (
    get_kv_shard_pool,
    prepare_kv_shard_forward,
)
from sglang.srt.layers.attention.trtllm_mla_backend import (
    grow_multi_ctas_kv_counter_buffer_if_needed,
    make_persistent_multi_ctas_kv_counter_buffer,
    trtllm_padded_heads,
)
from sglang.srt.layers.attention.verify_mask import VerifyMask, maybe_create_verify_mask
from sglang.srt.layers.communication.shard_q_exchange import get_shard_q_exchange
from sglang.srt.layers.cp.base import get_cp_strategy
from sglang.srt.layers.cp.utils import (
    cp_live_store_rows,
    cp_local_rope_positions,
    is_cp_active,
)
from sglang.srt.layers.dcp import is_dsa_dcp_gathered_prefill
from sglang.srt.layers.dcp.layout import (
    dsa_shards_index_k,
    filter_dcp_local_chunk_kv_indices,
    get_dcp_lens,
)
from sglang.srt.layers.dcp.prefill_route import DcpOwnedRoute
from sglang.srt.layers.logits_processor import get_in_autotune_dummy_run
from sglang.srt.mem_cache.kv.alloc.id_space import IdSpaceKind
from sglang.srt.mem_cache.memory_pool import KVWriteLoc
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

_IS_GFX95 = is_gfx95_supported()
if _IS_GFX95:
    from sglang.srt.layers.attention.dsa import dsa_backend_hip

if TYPE_CHECKING:
    from flash_mla.flash_mla_interface import FlashMLASchedMeta

    from sglang.srt.layers.radix_attention import RadixAttention
    from sglang.srt.model_executor.model_runner import ModelRunner
    from sglang.srt.speculative.spec_info import SpecInput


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
        # A layer that reads another layer's cache has no KV of its own to gather.
        or not attn_mla.save_kv_cache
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


def flashmla_sparse_query_heads(num_heads: int, sm_major: int) -> int:
    """The query head count FlashMLA's sparse kernels run ``num_heads`` local heads at.

    The 128-head kernel is taken only when the local heads exceed 64: the
    64-head one does half the work, and the two round differently.
    """
    return 128 if sm_major >= 10 and num_heads > 64 else 64


def _check_loop_padded_query(
    q: torch.Tensor,
    q_rope: Optional[torch.Tensor],
    layer: RadixAttention,
    dsa_impl: str,
    attn_sink: Optional[torch.Tensor],
) -> bool:
    """Whether an MLA call's ``q`` is a GLM LoopLM query assembled in a
    head-padded buffer.

    Such a query is ``[rows, padded heads, head_dim]`` with the layer's heads
    leading (``dsa_loop.PaddedQueryBuffer``) and arrives without ``q_rope``.
    """
    if not layer.loop_padded_query or q_rope is not None:
        return False
    if dsa_impl != "flashmla_sparse" or attn_sink is not None:
        raise RuntimeError(
            "a head-padded GLM LoopLM query is read by flashmla_sparse without "
            f"an attention sink; layer {layer.layer_id} runs {dsa_impl!r}"
            f"{' with a sink' if attn_sink is not None else ''}"
        )
    if q.dim() != 3 or q.shape[1] < layer.tp_q_head_num or q.shape[2] != layer.head_dim:
        raise RuntimeError(
            f"GLM LoopLM padded query of layer {layer.layer_id} has shape "
            f"{tuple(q.shape)}, expected [rows, >= {layer.tp_q_head_num} heads, "
            f"{layer.head_dim}]"
        )
    return True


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


_EAGER_PAGE_TABLE_SYNC_THRESHOLD_BYTES = 128 << 20


def _eager_max_seqlen_k(
    forward_batch,
    draft_token_num: int,
    static_width: int,
    *,
    allow_device_sync: bool = False,
) -> int:
    if forward_batch.seq_lens.numel() == 0:
        return min(static_width, 1 + draft_token_num)
    if forward_batch.seq_lens_cpu is not None:
        return min(
            static_width,
            max(1, int(forward_batch.seq_lens_cpu.max().item()) + draft_token_num),
        )
    if allow_device_sync and not (
        forward_batch.seq_lens.is_cuda and torch.cuda.is_current_stream_capturing()
    ):
        return min(
            static_width,
            max(1, int(forward_batch.seq_lens.max().item()) + draft_token_num),
        )
    # Use the static width to avoid rank-divergent D2H syncs.
    # Top-k masks unused columns by cache_seqlens.
    return static_width


def _to_2d_context_lens(seqlens_32: torch.Tensor) -> torch.Tensor:
    # Always normalize to (N_total, 1) layout, to avoid deadlock at deep_gemm.fp8_paged_mqa_logits
    if seqlens_32.dim() == 2:
        if seqlens_32.size(1) == 1:
            return seqlens_32
        # Fall through and re-flatten if the caller already gave us a (bs, next_n)
        # view — we want (N_total, 1) regardless.
        seqlens_32 = seqlens_32.reshape(-1)
    return seqlens_32.contiguous().view(-1, 1)


def _trtllm_sparse_mla_in_row_chunks(
    *,
    query: torch.Tensor,
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    attention_kwargs: dict,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """trtllm-gen sparse MLA in calls of at most ``SPARSE_MLA_MAX_ROWS_PER_LAUNCH``
    rows; one launch past the grid limit fails without raising."""
    import flashinfer.decode

    from sglang.srt.layers.attention.dsa.dsa_dcp import SPARSE_MLA_MAX_ROWS_PER_LAUNCH

    rows, _, heads, _ = query.shape
    step = SPARSE_MLA_MAX_ROWS_PER_LAUNCH
    if rows <= step:
        return flashinfer.decode.trtllm_batch_decode_with_kv_cache_mla(
            query=query,
            block_tables=block_tables,
            seq_lens=seq_lens,
            out=out,
            **attention_kwargs,
        )
    kwargs = dict(attention_kwargs, enable_pdl=False)
    top_k_lens = kwargs.pop("sparse_mla_top_k_lens", None)
    if out is None:
        out = query.new_empty(
            (rows, 1, heads, attention_kwargs["kv_lora_rank"]), dtype=torch.bfloat16
        )
    for start in range(0, rows, step):
        end = min(start + step, rows)
        flashinfer.decode.trtllm_batch_decode_with_kv_cache_mla(
            query=query[start:end],
            block_tables=block_tables[start:end],
            seq_lens=seq_lens[start:end],
            sparse_mla_top_k_lens=(
                None if top_k_lens is None else top_k_lens[start:end]
            ),
            out=out[start:end],
            **kwargs,
        )
    return out


def _supports_dsa_mha_one_shot(device_sm: int) -> bool:
    """Whether the device has a dense prefill kernel for DSA MHA_ONE_SHOT."""
    if _IS_GFX95:
        return True
    if not _is_cuda:
        return False
    return device_sm == 90 or 100 <= device_sm < 110 or device_sm == 120


def _dsa_mha_one_shot_runtime_options_supported(
    *,
    device_sm: int,
    return_indexer_topk: bool,
    skip_softmax_prefill_threshold_scale_factor: Optional[float],
) -> bool:
    """Whether dense prefill preserves the requested sparse-path semantics."""
    if device_sm != 120:
        return True

    # Dense MHA does not run the indexer, so it cannot populate the capture
    # buffer used by --enable-return-indexer-topk. It also does not consume the
    # sparse FlashInfer skip-softmax threshold scale factor. Keep those SM120
    # batches on the existing sparse path instead.
    return (
        not return_indexer_topk and skip_softmax_prefill_threshold_scale_factor is None
    )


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


def _in_place_attn_out(
    attn_output: Optional[torch.Tensor], *, rows: int, heads: int, head_dim: int
) -> Optional[torch.Tensor]:
    """The caller's attention output buffer as the kernel's [rows, heads, head_dim] bf16 output, or None
    when it does not match exactly (then the kernel allocates and the caller copies)."""
    if (
        attn_output is None
        or attn_output.dtype != torch.bfloat16
        or not attn_output.is_contiguous()
        or attn_output.numel() != rows * heads * head_dim
    ):
        return None
    return attn_output.view(rows, heads, head_dim)


def _adjacent_absorbed_q(
    q_nope: torch.Tensor, q_rope: torch.Tensor
) -> Optional[torch.Tensor]:
    if q_nope.dim() != 3 or q_rope.dim() != 3 or q_nope.dtype != q_rope.dtype:
        return None
    num_tokens, num_heads, nope_dim = q_nope.shape
    if tuple(q_rope.shape[:2]) != (num_tokens, num_heads):
        return None
    head_dim = nope_dim + q_rope.shape[2]
    strides = (num_heads * head_dim, head_dim, 1)
    if q_nope.stride() != strides or q_rope.stride() != strides:
        return None
    if q_rope.data_ptr() != q_nope.data_ptr() + nope_dim * q_nope.element_size():
        return None
    return q_nope.as_strided((num_tokens, num_heads, head_dim), strides)


def _flashmla_kv_padded_heads(num_heads: int) -> int:
    """Use native head counts when the installed SM100 kernel supports them."""
    if _is_cuda and get_platform().is_sm100 and 1 <= num_heads <= 128:
        from sglang.kernels.ops.attention import flash_mla_interface

        if flash_mla_interface.supports_native_heads():
            return num_heads
    if num_heads <= 64:
        return 64
    if num_heads <= 128:
        return 128
    # Keep original head count if it exceeds current padded variants.
    return num_heads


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
    # None for fused-decode CUDA graphs where the wide [bs, max_kv_len] table is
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
    # Precomputed once per forward batch and reused across layers: the
    # DeepSeek-V4 top-k v2 plan (cluster-threshold metadata) for the folded
    # decode top-k transform. None unless the SGL top-k v2 path is enabled.
    topk_v2_plan: Optional[torch.Tensor] = None
    # HiSparse HiCache backend index pages can outlive their original attention KV pages.
    indexer_page_table: Optional[torch.Tensor] = None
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
    # DCP decode: [rows] valid local KV slots of each top-k row, written in
    # place by the indexer; layers that reuse the top-k reuse it too
    dcp_topk_length: Optional[torch.Tensor] = None
    # ROCm DCP prefill: this batch attends the all-gathered prefix in
    # attn_dcp_metadata.dcp_kv_buffer; resolved once in init_forward_metadata.
    dcp_gathered_prefill: bool = False
    # Prefill ShardQ row bounds shared with the indexer (host list and device
    # int32), or None when the batch stays replicated across the group.
    shard_q_bounds: Optional[List[int]] = None
    shard_q_bounds_gpu: Optional[torch.Tensor] = None
    # Image embeddings consume mm_inputs before attention can try the even split.
    skip_trtllm_shard_q: bool = False

    # k_start and k_end in kv cache for each token.
    indexer_k_start_end: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
    # k_start on the host for the FP4 indexer; None otherwise or under the prefill CP split.
    indexer_k_start_cpu: Optional[torch.Tensor] = None
    # Pool-managed index reads take logical page IDs and translate them once.
    # Raw attention/indexer kernels instead use the scratch-addressed tables.
    indexer_logical_page_table: Optional[torch.Tensor] = None
    # seq lens for each batch.
    indexer_seq_lens_cpu: Optional[torch.Tensor] = None
    # seq lens for each batch.
    indexer_seq_lens: Optional[torch.Tensor] = None
    # batch index for each token.
    token_to_batch_idx: Optional[torch.Tensor] = None
    # Prefill CP (interleave): the rows are this rank's token shard.
    prefill_cp_sharded: bool = False

    pooled_index_kpool: int = 1
    pooled_cache_seqlens_int32: Optional[torch.Tensor] = None
    pooled_real_page_table: Optional[torch.Tensor] = None
    pooled_paged_mqa_schedule_metadata: Optional[torch.Tensor] = None
    pooled_topk_v2_plan: Optional[torch.Tensor] = None
    kpool_extend_plan: Optional[KPoolExtendPlan] = None
    kpool_write_plan: Optional[KPoolWritePlan] = None
    # Under a captured graph, views of the backend's own buffer, refilled
    # before every replay.
    window_locs: Optional[Dict[str, torch.Tensor]] = None
    # Source out_cache_loc tensor for in-graph static-SWA window translation
    # (valid only inside the active CUDA graph capture that produced it).
    window_locs_src: Optional[torch.Tensor] = None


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
    "prims_ts",
    "intel_xpu",
]


def uses_raw_fp8_dsa_kv_layout(backend: Optional[str]) -> bool:
    # The raw FP8 MLA cache layout: 576 B/token, no fp8_ds_mla tile scales.
    return backend in ("trtllm", "prims_ts")


# A full-KV prims_ts prefill below this many rows keeps every row on every rank:
# the q / output all-to-alls cost more than the replicated top-k reads.
# Measured break-even on SM107 DCP8, 12 heads per rank, top-k 2048.
_PRIMS_TS_SHARD_Q_MIN_ROWS = 2048
_TRTLLM_SHARD_Q_MIN_ROWS = 512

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


def _supports_mha_one_shot(
    *,
    hf_config,
    attn_dcp_size: int,
    shards_index_k: bool,
    kv_shard_pool,
    deterministic: bool,
) -> bool:
    # The dense one-shot prefill is chosen per batch (by its longest KV and its
    # size), so under deterministic inference a request's attention kernel would
    # follow its batchmates; every prefill stays on the sparse path instead.
    if deterministic:
        return False
    # Dense MHA expands prefix KV outside the DSA metadata path. Keep
    # sharded prefill on the sparse kernels with explicit scratch addresses.
    return (
        dsa_supports_dense_attention(hf_config)
        and (attn_dcp_size == 1 or shards_index_k)
        and kv_shard_pool is None
    )


def _padded_sparse_top_k(top_k: int) -> int:
    """The top-k width the raw-FP8 sparse MLA kernels read: a multiple of 4."""
    return (top_k + 3) // 4 * 4


def _prims_ts_prefill_max_rows(max_context_len: int) -> int:
    """Query rows of the largest prefill batch, including PP dynamic-chunk growth."""
    chunked_limit = max_prefill_buffer_tokens()
    if chunked_limit > 0:
        return chunked_limit
    return max(max_context_len, get_schedule().max_prefill_tokens or 0)


def _prims_ts_decode_max_rows(max_running_requests: int) -> int:
    """Query rows of the largest decode or target-verify batch: one per draft token."""
    cg_config = get_exec().graph.cuda_graph_config
    graph_max_bs = (cg_config.decode.max_bs if cg_config is not None else 0) or 0
    requests = max(max_running_requests, graph_max_bs, 1)
    return requests * (max_speculative_num_draft_tokens() or 1)


def _validate_prims_ts_dcp(*, dcp_size: int, shards_index_k: bool) -> None:
    # Prims-TS partials carry a natural-log LSE, but the DCP combine merges DSA
    # partials base e only under sharded index-K (is_mla_dcp_lse_base_on_e).
    if dcp_size > 1 and not shards_index_k:
        raise ValueError(
            "--dsa-*-backend prims_ts supports --dcp-size > 1 only with sharded "
            "index-K DCP (Kimi-K3.1); this model keeps index-K replicated, whose "
            "DCP combine merges base-2 LSE partials. Use trtllm, or --dcp-size 1."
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


def _draft_decode_len(
    *, speculative_step_id: int, speculative_num_steps: int, topk: int
) -> int:
    # Draft step i writes its KV at req_to_token[seq_lens + i] and attends it plus
    # the i earlier draft keys; a length cannot express topk > 1 branches.
    if speculative_num_steps > 0 and topk <= 1:
        return speculative_step_id + 1
    return 0


def _small_heads_prefill_enabled(
    device_sm_major,
    kv_cache_dtype,
    num_heads,
    kv_lora_rank,
    qk_rope_head_dim,
    prefill_impl,
) -> bool:
    return (
        device_sm_major == 10
        and kv_cache_dtype == torch.bfloat16
        and 0 < num_heads <= 32
        and kv_lora_rank == 512
        and kv_lora_rank + qk_rope_head_dim in (512, 576)
        and prefill_impl in ("flashmla_sparse", "flashmla_auto")
    )


def _validate_flashmla_sparse_q8_backend(
    *,
    prefill_impl: str,
    decode_impl: str,
    kv_cache_dtype: torch.dtype,
    kv_cache_store_fp8: bool,
    qk_rope_head_dim: int,
    device_sm_major: int,
    kv_lora_rank: int,
    hisparse_enabled: bool = False,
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
        # Raw fp8 is supported only for the NoPE layout shared with TileLang.
        # Keep other unpacked layouts (e.g. TRTLLM's 576-dim rows) rejected.
        if (
            kv_cache_dtype == torch.float8_e4m3fn
            and not kv_cache_store_fp8
            and not is_q8_raw_fp8_nope_layout(
                prefill_backend=prefill_impl,
                decode_backend=decode_impl,
                kv_lora_rank=kv_lora_rank,
                qk_rope_head_dim=qk_rope_head_dim,
            )
        ):
            raise ValueError(
                "--dsa-prefill-backend flashmla_sparse_q8 requires either a "
                "bfloat16 KV cache, a packed fp8_e4m3 pool, or raw 512-dim NoPE "
                "fp8 KV with TileLang decode; got an unsupported unpacked pool. "
                "Use --kv-cache-dtype bfloat16."
            )
        if device_sm_major != 9:
            raise ValueError(
                "--dsa-prefill-backend flashmla_sparse_q8 is SM90-only; got compute "
                f"capability sm_{device_sm_major}x."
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


# The DSA implementations that read the unified pool's latent rows: FlashMLA
# through the buffers' strides, trtllm-gen by row id (`SparseRowCache`).
_PAGED_DECODE_IMPLS = ("flashmla_kv", "trtllm")
_PAGED_PREFILL_IMPLS = (
    "flashmla_kv",
    "flashmla_sparse",
    "flashmla_sparse_q8",
    "triton_sparse_mla",
    "flashmla_auto",
    "trtllm",
)


def _validate_unified_pool_backend(
    *,
    translates_ids: bool,
    prefill_impl: str,
    decode_impl: str,
    index_kpool: int,
    dcp_size: int,
    speculative_algorithm: Optional[str],
    return_indexer_topk: bool,
    hisparse_enabled: bool,
    shares_topk_across_iterations: bool,
) -> None:
    """Refuse what this backend does not serve from the unified memory pool,
    where ``req_to_token`` holds virtual ids (``translates_ids``) and a layer's
    latent rows are strided by the whole token entry.
    """
    if not translates_ids:
        return
    if "prims_ts" in (prefill_impl, decode_impl):
        raise ValueError(
            "--enable-unified-memory does not support the prims_ts DSA backend: "
            "it reads latent rows as one flat run, while the unified pool "
            "strides a layer's rows by the whole token entry. Use trtllm."
        )
    if decode_impl not in _PAGED_DECODE_IMPLS:
        raise ValueError(
            "--enable-unified-memory supports --dsa-decode-backend "
            f"{' / '.join(_PAGED_DECODE_IMPLS)}; got {decode_impl!r}."
        )
    if prefill_impl not in _PAGED_PREFILL_IMPLS:
        raise ValueError(
            "--enable-unified-memory supports --dsa-prefill-backend "
            f"{' / '.join(_PAGED_PREFILL_IMPLS)}; got {prefill_impl!r}."
        )
    if index_kpool > 1:
        raise ValueError(
            "--enable-unified-memory does not support pooled indexer keys "
            f"(index_kpool={index_kpool}) with DSA attention yet."
        )
    if dcp_size > 1:
        raise ValueError(
            "--enable-unified-memory does not support DSA attention with decode "
            "context parallelism yet: the sharded indexer and its top-k read "
            "rank-local slots, not the unified pool's physical ids."
        )
    if hisparse_enabled:
        raise ValueError(
            "--enable-unified-memory does not support --enable-hisparse with "
            "DSA attention."
        )
    if return_indexer_topk:
        raise ValueError(
            "--enable-unified-memory does not support --enable-return-indexer-"
            "topk with DSA attention: the top-k it would return names physical "
            "slots of the unified pool, which move between iterations."
        )
    if speculative_algorithm is not None and shares_topk_across_iterations:
        raise ValueError(
            "--enable-unified-memory does not support speculative decoding on a "
            "model that shares the indexer top-k across MTP iterations "
            "(index_share_for_mtp_iteration): its seeds name physical slots, "
            "which the unified pool moves between iterations. Got "
            f"--speculative-algorithm={speculative_algorithm!r}."
        )


class DeepseekSparseAttnBackend(
    DSAMetadataManagementMixin,
    DeepseekSparseAttnBackendFusedQPadMixin,
    DeepseekSparseAttnBackendKPoolMixin,
    DeepseekSparseAttnBackendMTPPrecomputeMixin,
    AttentionBackend,
):
    # kv_indptr/qo_indptr are preallocated at (req pool + 1); an extend batch
    # can never carry more seqs than the pool.
    extend_dummy_seqs_capped_by_req_pool: bool = True
    # Only the gfx950 FP4 prefill logits read the host copy of the indexer ks
    dsa_fp4_index_k: bool = False
    _prims_ts_prefill_shard_q: bool = False
    _trtllm_prefill_shard_q: bool = False
    # Decode/verify/draft graph replay rebuilds metadata from static buffers
    # (page-table width) and never reads seq_lens_cpu / seq_lens_sum; opt out of
    # the D2H sync. The eager fallback derives lengths from GPU seq_lens, and the
    # KPool indexer reads the host mirror only for extend, which always has it.
    needs_cpu_seq_lens: bool = False
    # init_cuda_graph_state sizes this for every backend, but only the TRT-LLM
    # branch of __init__ allocates one.
    _multi_ctas_kv_counter_buffer: Optional[torch.Tensor] = None
    draft_decode_len: int = 0
    dsa_kv_cache_store_fp4: bool = False
    loop_fused_fp4_decode: Optional[bool] = False
    _uses_paged_mqa_indexer: bool = True

    def _call_flash_mla_sparse_fwd_small_heads(self, *args):
        from sglang.kernels.ops.attention.flash_mla_interface import (
            flash_mla_sparse_fwd_small_heads,
        )

        return flash_mla_sparse_fwd_small_heads(*args)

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
        is_multistep_draft: bool = False,
    ):
        super().__init__()
        self._is_draft_worker = model_runner.is_draft_worker
        self._skip_prefill = skip_prefill
        self._verify_mask: Optional[VerifyMask] = None
        self._is_multistep_draft = is_multistep_draft
        self.forward_metadata: DSAMetadata
        self.device = model_runner.device
        assert isinstance(model_runner.page_size, int)
        self.num_splits = (
            1 if get_exec().deterministic.enable_deterministic_inference else 0
        )
        hf_config = model_runner.model_config.hf_config
        self.use_dsa = is_deepseek_dsa(hf_config)
        assert self.use_dsa, "DSA backend only supports DeepSeek DSA"
        self.has_shared_kv_consumers = bool(dsa_shared_kv_providers(hf_config))
        self.dsa_kv_cache_store_fp8 = (
            model_runner.token_to_kv_pool.dsa_kv_cache_store_fp8
        )
        self.dsa_kv_cache_store_fp4 = (
            is_float4_e2m1fn_x2(model_runner.kv_cache_dtype)
            and model_runner.token_to_kv_pool.dsa_kv_cache_store_fp4
        )
        self.kv_scale_ue8m0 = model_runner.token_to_kv_pool.kv_scale_ue8m0
        self.dsa_index_topk = get_dsa_index_topk(hf_config)
        kimi_k31 = is_kimi_k31(hf_config)
        # The pool casts bf16 K rows to fp8 as it stores them (kv_fp8_cast_on_write).
        self.kv_fp8_cast_on_write = bool(
            getattr(model_runner.token_to_kv_pool, "fp8_cast_on_write", False)
        )
        self.plans_padded_extend_rows = kimi_k31
        self.dsa_fp4_index_k = get_exec().kernel.enable_dsa_fp4_indexer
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
        self.attn_dp_size = get_parallel().attn_dp_size
        sharded_dcp_size = self.attn_dcp_size if self.dsa_shards_index_k else 1
        self.real_page_span = self.physical_page_size * sharded_dcp_size
        if self.dsa_shards_index_k and self.dsa_index_kpool > 1:
            raise ValueError("DSA index kpool does not support --dcp-size > 1.")
        self._init_kpool_metadata_fusion()
        self._memory_saver_adapter = TorchMemorySaverAdapter.create(
            enable=get_exec().features.enable_memory_saver
            and envs.SGLANG_MEMORY_SAVER_CUDA_GRAPH.get()
        )
        self.local_num_q_heads = (
            model_runner.model_config.num_attention_heads // get_parallel().attn_tp_size
        )
        self.num_q_heads = self.local_num_q_heads * sharded_dcp_size
        self.num_dcp_q_heads = trtllm_padded_heads(
            self.local_num_q_heads * self.attn_dcp_size
        )
        self._dcp_page_table_cache = DcpPageTableCache()
        self.kv_cache_dim = model_runner.token_to_kv_pool.kv_cache_dim
        self.qk_nope_head_dim = model_runner.model_config.qk_nope_head_dim
        self.kv_lora_rank = model_runner.model_config.kv_lora_rank
        self.qk_rope_head_dim = model_runner.model_config.qk_rope_head_dim
        # FlashMLA cannot tell the 528 B/token zero-RoPE cache from V4.1 by shape.
        self.flashmla_kv_format = "V32_NO_ROPE" if self.qk_rope_head_dim == 0 else "V32"

        assert model_runner.req_to_token_pool is not None
        self.req_to_token_pool = model_runner.req_to_token_pool
        self.token_to_kv_pool = model_runner.token_to_kv_pool
        self._kv_shard_pool = get_kv_shard_pool(self.token_to_kv_pool)
        self.hisparse_coordinator = model_runner.hisparse_coordinator
        # HiSparse under GLM LoopLM: the cycle-0 slots a later cycle reads, and
        # the device-buffer slots each swapped in this forward.
        self._hisparse_loop_prefix_layers = (
            frozenset(
                cycle0_slot
                for _, cycle0_slot in resolve_glm_loop_layout(hf_config).alias_pairs
            )
            if self.hisparse_coordinator is not None and is_glm_loop_config(hf_config)
            else frozenset()
        )
        self._hisparse_loop_prefix_slots: Dict[int, torch.Tensor] = {}
        self.req_to_token = model_runner.req_to_token_pool.req_to_token
        # Zero never gathers; init_dcp_prefill_crossover prices the route once
        # the model runner knows which owned route the model takes.
        self.dcp_gathered_prefill_crossover = 0.0
        self.max_kv_len = self.req_to_token_pool.row_width
        # Translates the ids `req_to_token` holds into the physical ids the
        # page tables carry (`_read_v2p`); identity on a static pool.
        self.runner_ids = model_runner.runner_ids
        self._sparse_row_caches: dict = {}
        self.cuda_graph_window_out_cache_loc: Optional[torch.Tensor] = None

        self.use_mha: bool = False
        self.supports_mha_one_shot: bool = _supports_mha_one_shot(
            hf_config=hf_config,
            attn_dcp_size=self.attn_dcp_size,
            shards_index_k=self.dsa_shards_index_k,
            kv_shard_pool=self._kv_shard_pool,
            deterministic=get_exec().deterministic.enable_deterministic_inference,
        )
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
        self.flashmla_prefill_token_packing = False
        if (
            get_exec().kernel.enable_flashmla_prefill_token_packing
            and _is_cuda
            and get_platform().is_sm100
            # DCP prefill packs after dcp_gather_kv_cache restores request-ordered
            # FP8 rows; its combination with prefill CP is unvalidated.
            and (not self.dsa_shards_index_k or not is_dsa_enable_prefill_cp())
            and self.dsa_index_kpool == 1
            and self.dsa_kv_cache_store_fp8
            and self.flashmla_kv_format == "V32"
            and self.physical_page_size == 64
            and 1 <= self.local_num_q_heads <= 32
            and self.hisparse_coordinator is None
            and not get_exec().deterministic.enable_deterministic_inference
        ):
            from sglang.kernels.ops.attention.dsa.flashmla_token_pack import (
                flashmla_token_pack_available,
            )

            self.flashmla_prefill_token_packing = flashmla_token_pack_available()
        # Opt-in exact fast path for the Triton sparse-MLA prefill kernel.
        self.dsa_triton_union: int = _resolve_dsa_triton_union(
            union=get_exec().kernel.dsa_triton_union,
            deterministic=get_exec().deterministic.enable_deterministic_inference,
        )
        self.dsa_topk_backend: DSATopKBackend = DSATopKBackend.resolve(model_runner)
        from sglang.srt.layers.attention.dsa.dsa_indexer import Indexer
        from sglang.srt.layers.attention.dsa.dsa_indexer_kpool import IndexerKPool

        model = getattr(model_runner, "model", None)
        self._uses_paged_mqa_indexer: bool = (
            model is None
            or not callable(getattr(model, "modules", None))
            or any(isinstance(m, (Indexer, IndexerKPool)) for m in model.modules())
        )
        self.flashmla_kv_num_q_heads = _flashmla_kv_padded_heads(self.num_q_heads)
        self._trtllm_fused_q = (
            _is_cuda
            and uses_dsa_fp8_cast_on_write(hf_config)
            and (
                uses_raw_fp8_dsa_kv_layout(self.dsa_prefill_impl)
                or uses_raw_fp8_dsa_kv_layout(self.dsa_decode_impl)
            )
            and self.kv_lora_rank == 512
            and self.qk_rope_head_dim == 64
        )
        self._trtllm_q_pad_eager: dict[int, torch.Tensor] = {}
        # prims_ts: the trtllm route with Prims-TS as the kernel
        self._prims_ts: Optional[PrimsTSSparseMLA] = None
        if "prims_ts" in (self.dsa_prefill_impl, self.dsa_decode_impl):
            if model_runner.kv_cache_dtype != torch.float8_e4m3fn:
                raise ValueError(
                    "--dsa-*-backend prims_ts needs --kv-cache-dtype fp8_e4m3."
                )
            _validate_prims_ts_dcp(
                dcp_size=get_parallel().attn_dcp_size,
                shards_index_k=self.dsa_shards_index_k,
            )
            check_prims_ts_sparse_mla_support(
                device=torch.device(self.device),
                num_heads=self.num_q_heads,
                kv_lora_rank=self.kv_lora_rank,
                qk_rope_head_dim=self.qk_rope_head_dim,
            )
            self._prims_ts = PrimsTSSparseMLA(torch.device(self.device))
            # Compile before serving, not on first use. Prefill attends with
            # this rank's heads; decode, target verify and draft extend with
            # the DCP-gathered heads.
            prepare_max_rows: dict[int, int] = {}
            for impl, heads, max_rows in (
                (
                    self.dsa_prefill_impl,
                    self.local_num_q_heads,
                    _prims_ts_prefill_max_rows(model_runner.model_config.context_len),
                ),
                (
                    self.dsa_decode_impl,
                    self.num_q_heads,
                    _prims_ts_decode_max_rows(model_runner.max_running_requests),
                ),
            ):
                if impl == "prims_ts":
                    prepare_max_rows[heads] = max(
                        max_rows, prepare_max_rows.get(heads, 0)
                    )
            for heads, max_rows in prepare_max_rows.items():
                self._prims_ts.prepare(
                    heads=heads,
                    max_rows=max_rows,
                    width=_padded_sparse_top_k(self.dsa_index_topk),
                )
        # ShardQ splits a full-KV prefill by rows over the ranks that hold the
        # other heads of the same rows: the DCP group, which gathers the KV
        # first, or without DCP the attention-TP group (MLA KV is replicated).
        self._shard_q_world = (
            self.attn_dcp_size
            if self.attn_dcp_size > 1
            else get_parallel().attn_tp_size
        )
        self._prims_ts_prefill_shard_q = (
            self._prims_ts is not None
            and self.dsa_prefill_impl == "prims_ts"
            and self._shard_q_world > 1
            and not is_dsa_enable_prefill_cp()
        )
        # Each rank reads top-k KV once for its rows across all heads.
        self._trtllm_prefill_shard_q = (
            _is_cuda
            and self.dsa_prefill_impl == "trtllm"
            and self.attn_dcp_size == 1
            and self._shard_q_world > 1
            and self.local_num_q_heads <= 32
            and self.local_num_q_heads * self._shard_q_world <= 128
            and not is_dsa_enable_prefill_cp()
        )
        self._shard_q_multi_ctas_kv_counter_buffer: Optional[torch.Tensor] = None
        self._shard_q_even_bounds: dict[int, torch.Tensor] = {}
        if self._prims_ts_prefill_shard_q:
            self._prims_ts.prepare(
                heads=self.local_num_q_heads * self._shard_q_world,
                max_rows=_prims_ts_prefill_max_rows(
                    model_runner.model_config.context_len
                ),
                width=_padded_sparse_top_k(self.dsa_index_topk),
            )
        self._trtllm_q_pad_graph: Optional[torch.Tensor] = None
        self.flashmla_kv_num_q_heads_prefill = _flashmla_kv_padded_heads(
            self.local_num_q_heads
        )
        self.enable_auto_select_prefill_impl = self.dsa_prefill_impl == "flashmla_auto"
        # The padded q buffer is shared across layers, hence no two-batch overlap below.
        self._flashmla_kv_q_pad_graph: Optional[torch.Tensor] = None
        # eager buffers by padded head count (DCP prefill and decode differ)
        self._flashmla_kv_q_pad_eager: dict[int, torch.Tensor] = {}
        self._flashmla_kv_pad_q_in_place = (
            _is_cuda
            and kimi_k31
            and self.flashmla_kv_num_q_heads != self.num_q_heads
            and self.kv_lora_rank == 512
            and self.qk_rope_head_dim == 64
            and not get_exec().overlap.enable_two_batch_overlap
        )
        self._init_sparse_q_pad_buffers(model)
        self._asm_one_scale: Optional[torch.Tensor] = None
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

        # GLM LoopLM: the causal window offsets of a later-cycle slot, built
        # once so decode CUDA graph capture and replay read the same buffer.
        self._loop_window_offsets: Dict[Tuple[int, bool], torch.Tensor] = {}
        # GLM LoopLM split-K decode partials, at their largest size before any
        # CUDA graph captures their address (dsa_loop.forward_split_decode).
        self.loop_split_decode_workspace = SparseDecodeWorkspace()
        self.loop_packed_fp8_decode_workspace = SparseDecodeWorkspace()
        self.loop_fused_fp8_decode = envs.SGLANG_ENABLE_GLM_LOOP_FUSED_FP8_DECODE.get()
        self.loop_fused_h64_decode = envs.SGLANG_ENABLE_GLM_LOOP_FUSED_H64_DECODE.get()
        if is_glm_loop_config(hf_config):
            if self._prims_ts is not None:
                self._prims_ts.pad_single_bank = True
            self.loop_split_decode_workspace.reserve(
                entries=dsa_loop.split_decode_workspace_entries(self.num_q_heads),
                d_v=self.kv_lora_rank,
                device=self.device,
            )
            packed_entries = dsa_loop.packed_fp8_workspace_entries(self.num_q_heads)
            if packed_entries > 0:
                self.loop_packed_fp8_decode_workspace.reserve(
                    entries=packed_entries,
                    d_v=self.kv_lora_rank,
                    device=self.device,
                )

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
        self.draft_decode_len = _draft_decode_len(
            speculative_step_id=speculative_step_id,
            speculative_num_steps=speculative_num_steps,
            topk=self.topk,
        )
        self.use_fused_topk = should_use_dsa_fused_topk(seed_dsa_topk_from_draft_extend)
        if envs.SGLANG_DSA_FUSE_TOPK.get() and not self.use_fused_topk:
            print_warning_once(
                "Disabling fused DSA top-k for IndexShare under PD disaggregation."
            )
        if self.dsa_shards_index_k:
            max_rows = max(model_runner.max_running_requests, 1) * (
                self.speculative_num_draft_tokens or 1
            )
            # the indexer returns only this rank's local KV slots, which top-k capture can't use
            assert not get_exec().features.enable_return_indexer_topk
            if not init_dcp_topk_merge(max_rows, self.dsa_index_topk):
                init_dcp_candidate_all_gather(max_rows, self.dsa_index_topk)
            # gfx950's DCP top-k takes the fused top-k's place
            if envs.SGLANG_ENABLE_DSA_DCP_FUSED_TOPK.get() or _IS_GFX95:
                init_dcp_fused_topk(
                    max_rows,
                    self.dsa_index_topk,
                    self.physical_page_size,
                    self.max_kv_len,
                )

        if _is_xpu:
            self.device_capability = (0, 0)
        else:
            self.device_capability = torch.cuda.get_device_capability()
        self.device_sm_major = self.device_capability[0]
        self.device_is_cuda = _is_cuda
        if (
            self.dsa_kv_cache_store_fp4
            and _is_cuda
            and self.device_capability in SM100_SM103_CAPABILITIES
        ):
            self.loop_fused_fp4_decode = (
                envs.SGLANG_ENABLE_GLM_LOOP_FUSED_FP4_DECODE.get()
            )
        self.flashmla_sparse_head_padding = self._flashmla_sparse_head_padding(
            device_sm_major=self.device_sm_major,
            head_dim=self.kv_lora_rank + self.qk_rope_head_dim,
            num_heads=self.num_q_heads,
            has_shared_kv_consumers=self.has_shared_kv_consumers,
        )
        self.kv_cache_dtype = model_runner.kv_cache_dtype
        self.sparse_prefill_small_heads = _small_heads_prefill_enabled(
            self.device_sm_major,
            self.kv_cache_dtype,
            self.num_q_heads,
            self.kv_lora_rank,
            self.qk_rope_head_dim,
            self.dsa_prefill_impl,
        )
        # Unsupported flashmla_sparse_q8 configs must fail at launch, not mid-forward.
        _validate_flashmla_sparse_q8_backend(
            prefill_impl=self.dsa_prefill_impl,
            decode_impl=self.dsa_decode_impl,
            kv_cache_dtype=self.kv_cache_dtype,
            kv_cache_store_fp8=self.dsa_kv_cache_store_fp8,
            qk_rope_head_dim=self.qk_rope_head_dim,
            device_sm_major=self.device_sm_major,
            kv_lora_rank=self.kv_lora_rank,
            hisparse_enabled=self.hisparse_coordinator is not None,
        )
        _validate_unified_pool_backend(
            translates_ids=self.runner_ids is not None
            and self.runner_ids.is_translating,
            prefill_impl=self.dsa_prefill_impl,
            decode_impl=self.dsa_decode_impl,
            index_kpool=self.dsa_index_kpool,
            dcp_size=get_parallel().attn_dcp_size,
            speculative_algorithm=get_spec().speculative_algorithm,
            return_indexer_topk=get_exec().features.enable_return_indexer_topk,
            hisparse_enabled=self.hisparse_coordinator is not None,
            shares_topk_across_iterations=bool(
                getattr(hf_config, "index_share_for_mtp_iteration", False)
            ),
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

        from sglang.kernels.ops.attention.flash_mla_sm120 import (
            _validate_flashinfer_sparse_mla_backend,
        )

        uses_flashinfer_sparse_mla = _validate_flashinfer_sparse_mla_backend(
            model_arch=model_runner.model_config.hf_config.architectures[0],
            device_sm_major=self.device_sm_major,
            kv_cache_dtype=self.kv_cache_dtype,
            prefill_impl=self.dsa_prefill_impl,
            decode_impl=self.dsa_decode_impl,
            index_kpool=self.dsa_index_kpool,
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

    def _hisparse_device_slots(
        self,
        *,
        layer: RadixAttention,
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        topk_indices: torch.Tensor,
    ) -> torch.Tensor:
        """The device-buffer slots of the Top-K ``layer`` attends.

        A later GLM LoopLM cycle reads its paired cycle-0 slot's buffer at the
        Top-K that slot swapped in earlier this forward, so it takes those slots
        instead of swapping in again.
        """
        if layer.loop_prefix_layer_id is not None:
            return self._hisparse_loop_prefix_slots[layer.loop_prefix_layer_id]
        slots = self.hisparse_coordinator.swap_in_selected_pages(
            req_pool_indices, seq_lens, topk_indices, layer.layer_id
        )
        if layer.layer_id in self._hisparse_loop_prefix_layers:
            # The coordinator rewrites its output buffer at the next swap-in.
            self._hisparse_loop_prefix_slots[layer.layer_id] = slots.clone()
        return slots

    def _pad_trtllm_sparse_page_table(
        self, page_table_1: torch.Tensor
    ) -> Tuple[torch.Tensor, int]:
        sparse_mla_top_k = page_table_1.shape[1]
        padded_top_k = _padded_sparse_top_k(sparse_mla_top_k)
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
        dg_native_verify = (
            forward_mode.is_target_verify()
            and next_n
            and next_n >= 2
            and get_platform().is_sm100
            and not envs.SGLANG_FP8_PAGED_MQA_LOGITS_TORCH.get()
        )
        if forward_mode.is_target_verify() and self.dsa_shards_index_k:
            lens = _to_2d_context_lens(seqlens_expanded)
            if dg_native_verify and lens.numel() == batch_size * next_n:
                lens = lens.view(batch_size, next_n)
            return self._dcp_local_ctx_lens(lens)
        if dg_native_verify:
            return cache_seqlens_int32.view(-1, 1).expand(-1, next_n).contiguous()
        if forward_mode.is_target_verify() or forward_mode.is_draft_extend_v2():
            return _to_2d_context_lens(seqlens_expanded)
        return self._dcp_local_ctx_lens(_to_2d_context_lens(cache_seqlens_int32))

    def _dcp_local_ctx_lens(self, ctx_lens: torch.Tensor) -> torch.Tensor:
        if not self.dsa_shards_index_k:
            return ctx_lens
        return get_dcp_lens(ctx_lens, self.attn_dcp_size, self.attn_dcp_rank).to(
            ctx_lens.dtype
        )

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

    def _dcp_topk_length_buffer(
        self, forward_mode: ForwardMode, seqlens_expanded: torch.Tensor
    ) -> Optional[torch.Tensor]:
        # the sharded indexer writes each query row's local top-k count here
        if not (
            self.dsa_shards_index_k
            and (forward_mode.is_decode_or_idle() or forward_mode.is_target_verify())
        ):
            return None
        return seqlens_expanded.new_empty(seqlens_expanded.shape[0])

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
        if (
            not self._uses_paged_mqa_indexer
            or not self.dsa_topk_backend.should_use_topk_v2()
        ):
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

        metadata.topk_v2_plan.copy_(plan_topk_v2(metadata.dsa_seqlens_expanded))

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

    def loop_window_offsets(
        self, window: int, *, leading_in_range: bool
    ) -> torch.Tensor:
        key = (window, leading_in_range)
        offsets = self._loop_window_offsets.get(key)
        if offsets is None:
            offsets = dsa_loop.window_offsets(
                window, self.device, leading_in_range=leading_in_range
            )
            self._loop_window_offsets[key] = offsets
        return offsets

    def update_verify_buffers_to_fill_after_draft(self, *args, **kwargs):
        return None

    def _with_draft_chain(self, seq_lens: torch.Tensor) -> torch.Tensor:
        # A chain draft step attends to the prefix plus its own earlier drafts.
        if self.draft_decode_len:
            return seq_lens + self.draft_decode_len
        return seq_lens

    def _graph_page_table_width(self, metadata: DSAMetadata) -> int:
        """Column count to scan req_to_token during graph replay. Reads the wide
        page_table_1 width when present, else max_kv_len (the wide table
        is dropped for fused decode graphs, see `dsa_drop_wide_page_table`)."""
        if metadata.page_table_1 is not None:
            return metadata.page_table_1.shape[1]
        return self.max_kv_len

    def dcp_gather_kv_cache(
        self, kv_cache: torch.Tensor, forward_batch: ForwardBatch, metadata: DSAMetadata
    ) -> torch.Tensor:
        # DCP prefill: the batch's KV rows from all ranks, request after request
        # in position order, padded to whole pages (the ragged top-k layout)
        if _IS_GFX95:
            return dsa_backend_hip.dcp_gather_kv_cache(
                self, kv_cache, forward_batch, metadata
            )
        rows = kv_cache.view(torch.uint8).view(-1, self.kv_cache_dim)
        gathered = dcp_gather_request_rows(
            rows[metadata.dcp_local_kv_rows], forward_batch.seq_lens_cpu
        )
        pad = -gathered.shape[0] % self.physical_page_size
        if pad:
            gathered = torch.cat([gathered, gathered.new_zeros(pad, gathered.shape[1])])
        return gathered.view(kv_cache.dtype)

    def sparse_rows(
        self, kv_cache: torch.Tensor, *, memoize: bool = True
    ) -> SparseRowCache:
        """``kv_cache`` as trtllm-gen's sparse MLA addresses it: by row id from
        the base pointer, so a unified pool's entry stride rides in the index
        rather than in the tensor.

        ``memoize`` holds the result against the pool's stable per-layer views;
        pass False for a tensor built per forward, whose pointer would grow the
        table without ever being hit again.
        """
        return sparse_row_cache(
            kv_cache,
            page_size=self.physical_page_size,
            cached=self._sparse_row_caches if memoize else None,
        )

    def _init_window_write_buffer(self, max_num_tokens: int) -> None:
        """A capture-stable home for the window sub-pool's write ids.

        A later-cycle slot's KV goes to its own sub-pool, whose ids the
        iteration's plan produces fresh each forward; a captured store would
        otherwise keep writing the slots the capture saw.
        """
        self.cuda_graph_window_out_cache_loc = None
        if self.runner_ids is None or not self.runner_ids.window_sub_pools:
            return
        with self._memory_saver_adapter.region(tag=GPU_MEMORY_TYPE_CUDA_GRAPH):
            self.cuda_graph_window_out_cache_loc = torch.zeros(
                max_num_tokens, dtype=torch.int64, device=self.device
            )

    def _has_static_swa_window_pool(self) -> bool:
        if getattr(self, "_is_multistep_draft", False):
            return False
        if self.runner_ids is not None and self.runner_ids.window_sub_pools:
            return False
        pool = getattr(self, "token_to_kv_pool", None)
        return (
            pool is not None
            and hasattr(pool, "WINDOW_SUB_POOL")
            and getattr(pool, "full_to_swa_index_mapping", None) is not None
        )

    def _set_window_write_locs(self, forward_batch: ForwardBatch, in_capture: bool):
        """Point the graph's metadata at this replay's window write ids, held
        in the capture's own buffer."""
        metadata = self.forward_metadata
        if metadata is None:
            return
        object.__setattr__(
            metadata,
            "window_locs",
            dsa_loop.window_write_ids(
                self.runner_ids,
                forward_batch,
                buffer=self.cuda_graph_window_out_cache_loc,
                in_capture=in_capture,
            ),
        )
        object.__setattr__(metadata, "window_locs_src", None)

    def init_forward_metadata_in_graph(self, forward_batch: ForwardBatch) -> None:
        """Translate static-pool full->SWA write locs once per captured graph.

        Running inside the captured CUDA graph (before layer 0) ensures every
        replay reads the live ``out_cache_loc`` buffer on GPU while eliminating
        redundant per-SWA-layer ``full_to_swa_index_mapping[loc]`` gathers.
        """
        if not self._has_static_swa_window_pool():
            return
        if not torch.cuda.is_current_stream_capturing():
            return
        if dsa_loop._is_in_piecewise_or_breakable_cuda_graph():
            return
        metadata = getattr(self, "forward_metadata", None)
        ids = getattr(forward_batch, "out_cache_loc", None)
        if metadata is None or ids is None or ids.ndim != 1:
            return
        pool = self.token_to_kv_pool
        swa_loc = pool.translate_loc_from_full_to_swa(ids)
        object.__setattr__(metadata, "window_locs", {pool.WINDOW_SUB_POOL: swa_loc})
        object.__setattr__(metadata, "window_locs_src", ids)

    def _read_v2p(self) -> Optional[torch.Tensor]:
        """The full sub-pool's live virtual->physical page table when the ids
        `req_to_token` holds are virtual (the unified pool), else None. Every
        page table this backend builds goes through it once, so the indexer,
        the top-k transforms and attention all read physical ids."""
        runner_ids = self.runner_ids
        if runner_ids is None or not runner_ids.reads_are_translated:
            return None
        assert runner_ids.page_size == self.real_page_span, (
            f"the page table maps {runner_ids.page_size}-token pages; DSA reads "
            f"{self.real_page_span}-token pages"
        )
        return runner_ids.space(IdSpaceKind.FULL).read_mapping()

    def _v2p_kwargs(self) -> dict:
        """`_read_v2p` for the fused metadata builders, which take none on a
        static pool."""
        v2p = self._read_v2p()
        return {} if v2p is None else {"v2p": v2p}

    def _gather_token_table(
        self, req_to_token: torch.Tensor, req_pool_indices: torch.Tensor, width: int
    ) -> torch.Tensor:
        """``req_to_token[req_pool_indices, :width]``, as the physical ids the
        pool's per-layer buffers are indexed by (unmapped ids read the sink):
        one gather either way, translating as it gathers on the unified pool."""
        v2p = self._read_v2p()
        if v2p is None:
            return req_to_token[req_pool_indices, :width]
        return gather_physical_token_table(
            req_to_token, req_pool_indices, width, v2p, self.runner_ids.page_size
        )

    def _can_drop_wide_page_table(self) -> bool:
        return (
            is_cuda()
            and not _is_hip
            and self.physical_page_size > 1
            # kpool's PAGED fused-topk mapping still reads page_table_1.
            and self.dsa_index_kpool <= 1
            and self.use_fused_topk
            and self.dsa_topk_backend.should_use_topk_v2()
            and self.dsa_index_topk is not None
            and 0 < self.dsa_index_topk <= 2048
        )

    def _gather_real_page_table(
        self, req_to_token: torch.Tensor, req_pool_indices: torch.Tensor, width: int
    ) -> torch.Tensor:
        page_size = self.real_page_span
        if page_size == 1:
            return self._gather_token_table(req_to_token, req_pool_indices, width)
        width = min(int(width), req_to_token.shape[1])
        strided = req_to_token[:, :width:page_size][req_pool_indices]
        v2p = self._read_v2p()
        if v2p is not None:
            from sglang.kernels.ops.memory.virtual_slot import translate_token_ids

            strided = translate_token_ids(
                loc=strided.contiguous(), v2p=v2p, page_size=self.runner_ids.page_size
            ).to(torch.int32)
        return strided // page_size

    def _transform_table_1_to_real(self, page_table: torch.Tensor) -> torch.Tensor:
        page_size = self.real_page_span
        if page_size == 1:
            return page_table
        max_seqlen_k = page_table.shape[1]
        strided_indices = torch.arange(
            0, max_seqlen_k, page_size, device=page_table.device, dtype=torch.int32
        )
        return page_table[:, strided_indices] // page_size

    def init_forward_metadata_out_graph(
        self,
        forward_batch: ForwardBatch,
        in_capture: bool = False,
    ):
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
        self._set_window_write_locs(forward_batch, in_capture)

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

    def init_forward_metadata(self, forward_batch: ForwardBatch):
        """Init the metadata for a forward pass."""
        batch_size = forward_batch.batch_size
        device = forward_batch.seq_lens.device

        if forward_batch.forward_mode.is_target_verify():
            draft_token_num = self.speculative_num_draft_tokens
        elif forward_batch.forward_mode.is_decode_or_idle():
            draft_token_num = self.draft_decode_len
        else:
            draft_token_num = 0

        cache_seqlens_int32 = (forward_batch.seq_lens + draft_token_num).to(torch.int32)
        cu_seqlens_k = compute_cu_seqlens(cache_seqlens_int32)
        reads_translated = (
            self.runner_ids is not None and self.runner_ids.reads_are_translated
        )

        kv_shard_extend = self._kv_shard_pool is not None and prepare_kv_shard_forward(
            self._kv_shard_pool, self.req_to_token, forward_batch
        )
        indexer_logical_page_table = None

        page_table_1_flattened = None
        topk_indices_offset = None

        # Centralized dispatch: decide all strategies for this batch
        self.set_dsa_prefill_impl(forward_batch)
        is_decode_like = (
            forward_batch.forward_mode.is_decode_or_idle()
            or forward_batch.forward_mode.is_target_verify()
            or forward_batch.forward_mode.is_draft_extend_v2()
        )
        dsa_impl_for_batch = (
            self.dsa_decode_impl if is_decode_like else self.dsa_prefill_impl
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

        drop_wide = (
            is_decode_like
            and not kv_shard_extend
            and not use_kpool
            and topk_transform_method == TopkTransformMethod.PAGED
            and DeepseekSparseAttnBackend._can_drop_wide_page_table(self)
        )
        repeats = (
            self.speculative_num_draft_tokens
            if (
                forward_batch.forward_mode.is_target_verify()
                or forward_batch.forward_mode.is_draft_extend_v2()
            )
            else 1
        )
        static_table_bytes = repeats * batch_size * self.max_kv_len * 4
        allow_device_sync = (
            is_decode_like
            and static_table_bytes > _EAGER_PAGE_TABLE_SYNC_THRESHOLD_BYTES
            and (getattr(self, "attn_dp_size", 1) == 1 or not drop_wide)
        )
        max_seqlen_k = _eager_max_seqlen_k(
            forward_batch,
            draft_token_num,
            self.max_kv_len,
            allow_device_sync=allow_device_sync,
        )
        if drop_wide:
            page_table = None
            real_page_table = self._gather_real_page_table(
                self.req_to_token_pool.req_to_token,
                forward_batch.req_pool_indices,
                max_seqlen_k,
            )
        else:
            page_table = self._gather_token_table(
                self.req_to_token_pool.req_to_token,
                forward_batch.req_pool_indices,
                max_seqlen_k,
            )
            real_page_table = None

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
            if drop_wide:
                real_page_table = torch.repeat_interleave(
                    real_page_table, repeats=self.speculative_num_draft_tokens, dim=0
                )
            else:
                page_table = torch.repeat_interleave(
                    page_table, repeats=self.speculative_num_draft_tokens, dim=0
                )
        elif forward_batch.forward_mode.is_draft_extend_v2():
            # Avoid unused host mirrors and their rank-divergent D2H syncs.
            # prepare_for_draft_extend already supplies extend_seq_lens_cpu.
            assert (
                forward_batch.extend_seq_lens_cpu is not None
                and forward_batch.extend_seq_lens is not None
            ), "extend_seq_lens{,_cpu} must not be None for DRAFT_EXTEND_V2"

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
            # DRAFT_EXTEND_V2: V2 worker pre-fills draft KV cache with ALL speculated
            # tokens upfront. All requests extend by the same fixed
            # (speculative_num_draft_tokens). Use scalar to avoid GPU sync.
            if drop_wide:
                real_page_table = torch.repeat_interleave(
                    real_page_table, repeats=self.speculative_num_draft_tokens, dim=0
                )
            else:
                page_table = torch.repeat_interleave(
                    page_table, repeats=self.speculative_num_draft_tokens, dim=0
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

            # page_table_1_flattened is needed for prefix sharing and SM90 interleave CP:
            has_prefix_sharing = any(forward_batch.extend_prefix_lens_cpu)
            sm90_cp_interleave = self._is_sm90_cp_interleave(forward_batch)
            # A first FP4 chunk must read rounded rows as well.
            gather_fp4 = (
                self.dsa_kv_cache_store_fp4
                and topk_transform_method == TopkTransformMethod.RAGGED
            )
            if (
                (
                    (has_prefix_sharing or sm90_cp_interleave)
                    and (
                        topk_transform_method == TopkTransformMethod.RAGGED
                        or mha_dequantize_needed
                    )
                )
                or gather_fp4
                or self.dsa_shards_index_k
            ):
                if len(indexer_seq_lens_cpu) == 0:
                    page_table_1_flattened = page_table.new_empty((0,))
                else:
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
                    # Translated ids come out of the sub-pool's own page table,
                    # which names only pages it holds (or the sink).
                    and not reads_translated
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
                    output_size=int(sum(extend_seq_lens_cpu)),
                )
        else:
            assert False, f"Unsupported {forward_batch.forward_mode = }"

        indexer_k_start_end, token_to_batch_idx, indexer_k_start_cpu = (
            self._cal_indexer_k_start_end(forward_batch, bs_idx_cpu)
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
        if (
            is_cuda()
            and self._uses_paged_mqa_indexer
            and (
                forward_batch.forward_mode.is_decode_or_idle()
                or forward_batch.forward_mode.is_target_verify()
                or forward_batch.forward_mode.is_draft_extend_v2()
            )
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
        elif _IS_GFX95:
            paged_mqa_ctx_lens_2d = dsa_backend_hip.sharded_index_k_ctx_lens(
                self,
                forward_batch.forward_mode,
                cache_seqlens_int32,
                seqlens_expanded,
                forward_batch.batch_size,
            )

        # Re-plan only over this backend's own plan: another planner's metadata
        # (prepare_context_parallel_metadata_for_dcp) is not ours to replace.
        dcp_gathered_prefill = False
        if (
            _is_hip
            # The only mode the gathered route plans; a decode or draft batch
            # never reaches for the DCP width.
            and forward_batch.forward_mode.is_extend_without_speculative()
            and self.attn_dcp_size > 1
            # A sharded index-K gathers its own KV and breaks the
            # replicated-index assumption this route is planned against.
            and not self.dsa_shards_index_k
            and (
                forward_batch.attn_dcp_metadata is None
                or is_dsa_dcp_gathered_prefill(forward_batch.attn_dcp_metadata)
            )
        ):
            forward_batch.attn_dcp_metadata = self._plan_dcp_gathered_prefill(
                forward_batch, page_table.shape[1]
            )
            dcp_gathered_prefill = forward_batch.attn_dcp_metadata is not None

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
            dsa_cache_seqlens_int32=dsa_cache_seqlens_int32,
            dsa_cu_seqlens_q=dsa_cu_seqlens_q,
            dsa_cu_seqlens_k=dsa_cu_seqlens_k,
            dsa_seqlens_expanded=seqlens_expanded,
            dsa_extend_seq_lens_list=extend_seq_lens_cpu,
            **self._prefill_shard_q_bounds(forward_batch, extend_seq_lens_cpu),
            real_page_table=(
                real_page_table
                if drop_wide
                else self._transform_table_1_to_real(page_table)
            ),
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
            indexer_k_start_cpu=indexer_k_start_cpu,
            indexer_logical_page_table=indexer_logical_page_table,
            indexer_seq_lens_cpu=indexer_seq_lens_cpu,
            indexer_seq_lens=indexer_seq_lens,
            token_to_batch_idx=token_to_batch_idx,
            prefill_cp_sharded=bs_idx_cpu is not None,
            topk_v2_plan=self._build_topk_v2_plan(seqlens_expanded),
            dcp_topk_length=self._dcp_topk_length_buffer(
                forward_batch.forward_mode, seqlens_expanded
            ),
            dcp_gathered_prefill=dcp_gathered_prefill,
            window_locs=dsa_loop.window_write_ids(self.runner_ids, forward_batch),
        )
        metadata = self._init_kpool_metadata(
            metadata,
            forward_batch,
            topk_transform_method=topk_transform_method,
            kpool_inputs=kpool_inputs,
        )
        self.forward_metadata = metadata
        self.init_kernel_metadata(forward_batch)

    def init_dcp_prefill_crossover(
        self, *, route: DcpOwnedRoute, partial_dtype: torch.dtype
    ) -> None:
        """Price the gathered DCP prefill against the owned route the model
        takes; ``partial_dtype`` is the dtype its a2a carries the partials in."""
        # Only ROCm plans the gathered route, and without DCP there is no
        # owned route to weigh it against.
        if not _is_hip or self.attn_dcp_size == 1:
            return
        self.dcp_gathered_prefill_crossover = dcp_gathered_prefill_crossover(
            v_head_dim=route.v_head_dim,
            kv_lora_rank=self.kv_lora_rank,
            qk_rope_head_dim=self.qk_rope_head_dim,
            partial_dtype=partial_dtype,
            kv_dtype=self.token_to_kv_pool.dtype,
            project_before_merge=route.project_before_merge,
            q_all_gather=route.q_all_gather,
            ag_rs_merge=route.ag_rs_merge,
            dcp_size=self.attn_dcp_size,
        )
        logger.info(
            "dsa dcp gathered prefill: crossover %.3f prefix tokens per "
            "extend token and gathered head (project_before_merge=%s, "
            "q_all_gather=%s, ag_rs_merge=%s)",
            self.dcp_gathered_prefill_crossover,
            route.project_before_merge,
            route.q_all_gather,
            route.ag_rs_merge,
        )

    def _plan_dcp_gathered_prefill(
        self, forward_batch: ForwardBatch, page_table_width: int
    ):
        """Gathered-prefix DCP prefill plan, or None to attend owned slots."""
        if not (
            _is_hip
            and self.dsa_prefill_impl == "triton"
            and not self.use_mha
            and forward_batch.forward_mode.is_extend_without_speculative()
            and not self._is_in_tc_piecewise_cuda_graph()
            and not self._is_in_breakable_cuda_graph()
            and forward_batch.extend_prefix_lens is not None
            and dcp_use_gathered_prefill(
                forward_batch.extend_prefix_lens_cpu,
                forward_batch.extend_num_tokens,
                self.num_dcp_q_heads,
                self.dcp_gathered_prefill_crossover,
                self.attn_dcp_size,
            )
        ):
            return None
        from sglang.kernels.ops.attention.kv_indices import (
            create_chunked_prefix_cache_kv_indices,
        )
        from sglang.srt.layers.dcp.planner import (
            prepare_decode_context_parallel_metadata,
        )

        dcp_meta = prepare_decode_context_parallel_metadata(
            seq_lens=forward_batch.seq_lens,
            extend_prefix_lens=forward_batch.extend_prefix_lens,
            extend_prefix_lens_cpu=forward_batch.extend_prefix_lens_cpu,
            extend_seq_lens=forward_batch.extend_seq_lens,
            req_pool_indices=forward_batch.req_pool_indices,
            req_to_token=self.req_to_token,
            seq_lens_sum=forward_batch.seq_lens_sum,
            kv_buffer_shape=self.token_to_kv_pool.get_kv_buffer_shape()[0],
            kv_cache_dtype=self.token_to_kv_pool.dtype,
            kv_cache_device=forward_batch.seq_lens.device,
            create_chunked_prefix_cache_kv_indices_fn=create_chunked_prefix_cache_kv_indices,
        )
        dcp_meta.dsa_page_table_1 = dcp_gathered_page_table(
            dcp_meta.dcp_kv_indptr,
            dcp_meta.dcp_kv_indices,
            forward_batch.seq_lens,
            page_table_width,
        )
        dcp_meta.dsa_gathered_prefill = True
        return dcp_meta

    def _cal_indexer_k_start_end(
        self,
        forward_batch: ForwardBatch,
        bs_idx: Optional[List[int]] = None,
    ):
        if not forward_batch.forward_mode.is_extend_without_speculative():
            return None, None, None
        if forward_batch.batch_size == 0 or (bs_idx is not None and len(bs_idx) == 0):
            empty_t = torch.empty(0, dtype=torch.int32, device=self.device)
            return (empty_t, empty_t), empty_t, None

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
        # The prefill CP split shards only the device ks
        ks_cpu_list = [] if self.dsa_fp4_index_k and bs_idx is None else None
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
            if ks_cpu_list is not None:
                ks_cpu_list.append(
                    torch.full((extend_seq_len,), k_offset, dtype=torch.int32)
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
        ks_cpu = None if ks_cpu_list is None else torch.cat(ks_cpu_list)
        ke = torch.cat(ke_list, dim=0)
        token_to_batch_idx = torch.cat(token_to_batch_idx, dim=0)
        if bs_idx is not None:
            assert can_dsa_prefill_cp_interleave(forward_batch)
            split_per_token = get_cp_strategy().shard_local_tokens
            ks = split_per_token(ks)
            ke = split_per_token(ke)
            token_to_batch_idx = split_per_token(token_to_batch_idx)
        return (ks, ke), token_to_batch_idx, ks_cpu

    def init_cuda_graph_state(self, max_bs: int, max_num_tokens: int):
        """Initialize CUDA graph state for the attention backend.

        Args:
            max_bs (int): Maximum batch size to support in CUDA graphs

        This creates fixed-size tensors that will be reused during CUDA graph replay
        to avoid memory allocations.
        """
        # Whether we can skip the wide [max_num_tokens, max_kv_len] page_size=1
        # page table in the decode CUDA graph. It is dead weight whenever decode,
        # target-verify, and draft-extend top-k route to either `_topk_transform_v2_paged`
        # (reading `real_page_table`) or HiSparse's unfused swap-in (reading
        # `req_to_host_pool`), and MTP precompute/replay copies only the compact
        # `real_page_table`. Excludes HIP (its indexer reads page_table_1) and
        # kpool (its PAGED fused-topk mapping still reads page_table_1).
        # Computed once from stable config; the graph is captured once per process.
        self.dsa_drop_wide_page_table = self._can_drop_wide_page_table()

        # rewritten in full before every replay; the init-once metadata below would resume zeroed
        with self._memory_saver_adapter.region(tag=GPU_MEMORY_TYPE_CUDA_GRAPH):
            if self._trtllm_fused_q and self.dsa_decode_impl == "trtllm":
                trtllm_num_q_heads = trtllm_padded_heads(self.num_q_heads)
                if trtllm_num_q_heads != self.num_q_heads:
                    self._trtllm_q_pad_graph = torch.zeros(
                        (
                            max_num_tokens,
                            trtllm_num_q_heads,
                            self.kv_lora_rank + self.qk_rope_head_dim,
                        ),
                        dtype=torch.float8_e4m3fn,
                        device=self.device,
                    )
            if self._flashmla_kv_pad_q_in_place:
                self._flashmla_kv_q_pad_graph = torch.zeros(
                    (
                        max_num_tokens,
                        self.flashmla_kv_num_q_heads,
                        self.kv_lora_rank + self.qk_rope_head_dim,
                    ),
                    dtype=torch.bfloat16,
                    device=self.device,
                )
            self._init_sparse_q_pad_graph(max_num_tokens)
            page_table = (
                None
                if self.dsa_drop_wide_page_table
                else torch.zeros(
                    max_num_tokens,
                    self.max_kv_len,
                    dtype=torch.int32,
                    device=self.device,
                )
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
                    (self.max_kv_len + self.real_page_span - 1) // self.real_page_span,
                    dtype=torch.int32,
                    device=self.device,
                )
                if self.dsa_drop_wide_page_table
                else None
            ),
            "page_table": page_table,
        }

        self._init_window_write_buffer(max_num_tokens)

        # Sized by query rows, not requests: target verify captures
        # speculative_num_draft_tokens rows per request.
        self._ensure_multi_ctas_kv_counter_capacity(max(max_bs, max_num_tokens))

        self._verify_mask = self._unread_verify_mask(max_bs)

    def _unread_verify_mask(self, max_bs: int) -> Optional[VerifyMask]:
        # DSA target verify is causal per request and never reads custom_mask;
        # expose an unread QLEN_ONLY verify_mask for topk == 1 chains so
        # build_eagle_verify_input takes single-kernel build_chain_tree instead
        # of FULL_MASK + build_tree_kernel_efficient.
        if self.topk != 1:
            return None
        return maybe_create_verify_mask(
            is_draft_runner=self._is_draft_worker,
            skip_prefill=self._skip_prefill,
            max_bs=max_bs,
            max_kv_len=self.max_kv_len,
            num_draft_tokens=self.speculative_num_draft_tokens,
            device=self.device,
            is_read=False,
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
        seq_lens: torch.Tensor,
        forward_mode: ForwardMode,
    ):
        """Create and store DSAMetadata for a new batch size during CUDA graph capture."""
        self.set_dsa_prefill_impl(forward_batch=None)

        if forward_mode.is_decode_or_idle():
            # Normal Decode
            # Get sequence information
            seq_lens = self._with_draft_chain(seq_lens)
            cache_seqlens_int32 = seq_lens.to(torch.int32)
            cu_seqlens_k = compute_cu_seqlens(cache_seqlens_int32)

            # Use max context length for seq_len_k
            real_rows = bs
            if self.dsa_drop_wide_page_table:
                page_table_1 = None
                max_seqlen_k = self.max_kv_len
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
        elif forward_mode.is_target_verify() or forward_mode.is_draft_extend_v2():
            cache_seqlens_int32 = (seq_lens + self.speculative_num_draft_tokens).to(
                torch.int32
            )
            cu_seqlens_k = compute_cu_seqlens(cache_seqlens_int32)
            max_seqlen_q = 1
            real_rows = bs * self.speculative_num_draft_tokens
            if self.dsa_drop_wide_page_table:
                page_table_1 = None
                max_seqlen_k = self.max_kv_len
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

        # Native-head FlashMLA changes its partition count with the query-row
        # count. Each graph therefore owns its schedule, which replay updates
        # in place without changing the captured shape or address.
        flashmla_metadata = (
            self._compute_flashmla_metadata(
                cache_seqlens=dsa_cache_seqlens_int32, seq_len_q=1
            )
            if self.dsa_decode_impl == "flashmla_kv"
            else None
        )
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
        if (
            is_cuda()
            and self._uses_paged_mqa_indexer
            and (
                forward_mode.is_decode_or_idle()
                or forward_mode.is_target_verify()
                or forward_mode.is_draft_extend_v2()
            )
        ):
            paged_mqa_ctx_lens_2d = self._build_paged_mqa_schedule_2d_ctx_lens(
                forward_mode, cache_seqlens_int32, seqlens_expanded, bs
            )
            paged_mqa_schedule_metadata = resolve_paged_mqa_logits_metadata_fn()(
                paged_mqa_ctx_lens_2d, 64, resolve_num_sms()
            )
        elif _IS_GFX95:
            paged_mqa_ctx_lens_2d = dsa_backend_hip.sharded_index_k_ctx_lens(
                self, forward_mode, cache_seqlens_int32, seqlens_expanded, bs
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
            dsa_cache_seqlens_int32=dsa_cache_seqlens_int32,
            dsa_cu_seqlens_q=dsa_cu_seqlens_q,
            dsa_cu_seqlens_k=dsa_cu_seqlens_k,
            dsa_seqlens_expanded=seqlens_expanded,
            real_page_table=real_page_table,
            dsa_extend_seq_lens_list=dsa_extend_seq_lens_list,
            topk_v2_plan=self._build_topk_v2_plan(seqlens_expanded),
            dcp_topk_length=self._dcp_topk_length_buffer(
                forward_mode, seqlens_expanded
            ),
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
            self._build_forward_metadata_cuda_graph(bs, seq_lens, forward_mode)
            return

        metadata: DSAMetadata = self.decode_cuda_graph_metadata[bs]

        self.set_dsa_prefill_impl(forward_batch=None)
        # Page tables carry physical ids; the builders translate as they fill.
        v2p_kwargs = self._v2p_kwargs()

        seq_lens = seq_lens[:bs]
        req_pool_indices = req_pool_indices[:bs]

        # Normal Decode
        used_fused_metadata_generation = False
        target_verify_ctx_lens_written = False

        if forward_mode.is_decode_or_idle():
            # Normal Decode
            max_len = self._graph_page_table_width(metadata)
            seq_lens = self._with_draft_chain(seq_lens)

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
                    **v2p_kwargs,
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
                page_indices = self._gather_token_table(
                    self.req_to_token, req_pool_indices, max_len
                )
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
                    **v2p_kwargs,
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
                page_indices = self._gather_token_table(
                    self.req_to_token, req_pool_indices, max_seqlen_k
                )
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

            # See target-verify note: fill on-device to avoid the blocking
            # pageable H2D from torch.tensor(list, device=cuda).
            extend_seq_lens = torch.full(
                (bs,),
                self.speculative_num_draft_tokens,
                dtype=torch.int32,
                device=self.device,
            )

            if (
                (is_cuda() or _is_hip) and self.dsa_index_kpool <= 1
            ) or self.experimental_kpool_metadata_fusion:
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
                    **v2p_kwargs,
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

                page_indices = self._gather_token_table(
                    self.req_to_token, req_pool_indices, max_seqlen_k
                )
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
        if (
            is_cuda()
            and self._uses_paged_mqa_indexer
            and (
                forward_mode.is_decode_or_idle()
                or forward_mode.is_target_verify()
                or forward_mode.is_draft_extend_v2()
            )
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
                elif not (
                    metadata.paged_mqa_ctx_lens_2d.data_ptr()
                    == seqlens_32_2d.data_ptr()
                    and metadata.paged_mqa_ctx_lens_2d.shape == seqlens_32_2d.shape
                    and metadata.paged_mqa_ctx_lens_2d.stride()
                    == seqlens_32_2d.stride()
                    and metadata.paged_mqa_ctx_lens_2d.dtype == seqlens_32_2d.dtype
                ):
                    metadata.paged_mqa_ctx_lens_2d.copy_(seqlens_32_2d)
        elif _IS_GFX95:
            lens = dsa_backend_hip.sharded_index_k_ctx_lens(
                self, forward_mode, metadata.cache_seqlens_int32, seqlens_expanded, bs
            )
            if lens is not None:
                metadata.paged_mqa_ctx_lens_2d.copy_(lens)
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
        if is_cuda() and self._uses_paged_mqa_indexer:
            if forward_mode.is_decode_or_idle():
                seqlens_32_2d = self._dcp_local_ctx_lens(
                    _to_2d_context_lens(metadata.cache_seqlens_int32)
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
            elif not (
                metadata.paged_mqa_ctx_lens_2d.data_ptr() == seqlens_32_2d.data_ptr()
                and metadata.paged_mqa_ctx_lens_2d.shape == seqlens_32_2d.shape
                and metadata.paged_mqa_ctx_lens_2d.stride() == seqlens_32_2d.stride()
                and metadata.paged_mqa_ctx_lens_2d.dtype == seqlens_32_2d.dtype
            ):
                metadata.paged_mqa_ctx_lens_2d.copy_(seqlens_32_2d)
        elif _IS_GFX95:
            lens = dsa_backend_hip.sharded_index_k_ctx_lens(
                self,
                forward_mode,
                metadata.cache_seqlens_int32,
                metadata.dsa_seqlens_expanded,
                bs,
            )
            if lens is not None:
                metadata.paged_mqa_ctx_lens_2d.copy_(lens)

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
        asm_q8: bool = False,
        loop_mrope=None,
    ) -> torch.Tensor:
        causal = not layer.is_cross_attention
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
        if attn_sink is not None and dsa_impl not in ("flashmla_sparse", "trtllm"):
            raise RuntimeError(
                "Learnable attention sinks require flashmla_sparse or trtllm, "
                f"got {dsa_impl}"
            )

        phase = (
            "decode"
            if (
                forward_batch.forward_mode.is_target_verify()
                or forward_batch.forward_mode.is_draft_extend_v2()
            )
            else "prefill"
        )
        dsa_impl = self._resolve_kpool_tail_backend(topk_indices, dsa_impl)
        self._check_kpool_tail_backend(topk_indices, dsa_impl, phase)
        # The MHA one-shot below also takes q without q_rope; only an MLA call
        # can carry an assembled query.
        query_assembled = (
            not self.use_mha or layer.loop_force_mla
        ) and _check_loop_padded_query(q, q_rope, layer, dsa_impl, attn_sink)

        # A loop slot forced onto MLA inside an MHA one-shot batch still reads
        # the sparse kernel its backend selects.
        if uses_raw_fp8_dsa_kv_layout(dsa_impl) and (
            not self.use_mha or layer.loop_force_mla
        ):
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
                attn_sink=attn_sink,
                use_prims_ts=dsa_impl == "prims_ts",
                loop_mrope=loop_mrope,
            )
        q_rope, k_rope = dsa_loop.rotate_deferred_mrope(loop_mrope, q_rope, k_rope)

        if k is not None:
            assert v is not None
            if save_kv_cache:
                self.kv_layers.layer(layer.layer_id).store_mla(
                    layer,
                    dsa_loop.kv_write_loc(
                        self,
                        layer=layer,
                        loc=KVWriteLoc.for_layer(forward_batch, layer),
                    ),
                    k,
                    k_rope,
                )

        # Use MHA kernel if in MHA_ONE_SHOT mode
        if self.use_mha and not layer.loop_force_mla:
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
        dcp_gathered = metadata.dcp_gathered_prefill
        if dcp_gathered:
            # The caller all-gathered the prefix and appended this extend's KV.
            kv_cache = forward_batch.attn_dcp_metadata.dcp_kv_buffer
        if (
            self.dsa_shards_index_k
            and not forward_batch.forward_mode.is_target_verify()
        ):
            kv_cache = self.dcp_gather_kv_cache(kv_cache, forward_batch, metadata)

        if query_assembled:
            q_all = q
            q_nope = q_all[:, : layer.tp_q_head_num, : layer.v_head_dim]
            q_rope = q_all[:, : layer.tp_q_head_num, layer.v_head_dim :]
        elif q_rope is not None:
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
                "--dsa-prefill-backend flashmla_sparse_q8 supports EXTEND and MIXED "
                f"prefill batches only; got forward_mode={forward_batch.forward_mode.name} "
                "(DLLM_EXTEND under --dllm-algorithm)."
            )

        if self.use_fused_topk and not dcp_gathered:
            if topk_indices is not None:
                topk_indices = self._pad_topk_indices(topk_indices, q_nope.shape[0])

            page_table_1 = self._get_fused_topk_page_table(topk_indices)
        else:
            if topk_transform_method == TopkTransformMethod.RAGGED:
                if topk_indices is not None:
                    topk_indices = self._pad_topk_indices(topk_indices, q_nope.shape[0])
                topk_indices_offset = metadata.topk_indices_offset
                assert topk_indices_offset is not None
                if topk_indices_offset.shape[0] < topk_indices.shape[0]:
                    topk_indices_offset = torch.nn.functional.pad(
                        topk_indices_offset,
                        (0, topk_indices.shape[0] - topk_indices_offset.shape[0]),
                    )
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
                    page_table=(
                        forward_batch.attn_dcp_metadata.dsa_page_table_1
                        if dcp_gathered
                        else metadata.page_table_1
                    ),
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
                page_table_1 = self._hisparse_device_slots(
                    layer=layer,
                    req_pool_indices=forward_batch.req_pool_indices,
                    seq_lens=metadata.dsa_seqlens_expanded,
                    topk_indices=grouped_topk_indices,
                ).view(num_reqs * num_steps, -1)
            else:
                # flash_mla_sparse_fwd / tilelang require int32 page indices.
                # The coordinator's device pool is the HiSparse one also when
                # it is the full sub-pool of a composite pool.
                page_table_1 = self.hisparse_coordinator.mem_pool_device.translate_loc_to_hisparse_device(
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
            if (
                _is_hip
                and self.attn_dcp_size > 1
                and not self.dsa_shards_index_k
                and not dcp_gathered
            ):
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
                    asm_q8=asm_q8,
                )
            # the dcp_partial of _forward_flashmla_kv on gfx950's sharded index-K
            if (
                _IS_GFX95
                and self.dsa_shards_index_k
                and forward_batch.forward_mode.is_target_verify()
            ):
                return dsa_backend_hip.forward_triton_dcp_partial(
                    self, q_nope, q_rope, kv_cache, page_table_1, layer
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
                # A shared-KV consumer's provider has already written the current rows.
                _has_prefix = any(forward_batch.extend_prefix_lens_cpu) or (
                    not save_kv_cache and self.has_shared_kv_consumers
                )
                page_table_1 = topk_indices
                page_table_1_flattened = self.forward_metadata.page_table_1_flattened
                if (
                    not save_kv_cache
                    and self.has_shared_kv_consumers
                    and page_table_1_flattened is None
                ):
                    metadata = self.forward_metadata
                    page_table_1_flattened = torch.cat(
                        [
                            metadata.page_table_1[i, :length]
                            for i, length in enumerate(
                                metadata.indexer_seq_lens_cpu.tolist()
                            )
                        ]
                    )

                # flashmla_sparse_q8: FP8 compute on SM90 over a bf16 or fp8_e4m3 KV
                # cache. The helper fuses the q concat with the bf16->fp8 cast; prefix
                # batches hand over the paged cache as-is, others pass fresh bf16 KV.
                if dsa_impl == "flashmla_sparse_q8":
                    if _has_prefix:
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
                if layer.loop_prefix_layer_id is not None:
                    # A later cycle dequantizes both of its banks itself.
                    pass
                elif (
                    _has_prefix
                    or self._is_sm90_cp_interleave(forward_batch)
                    or self.dsa_kv_cache_store_fp4
                ):
                    assert page_table_1_flattened is not None
                    kv_cache = dsa_loop.gather_packed_kv(
                        kv_cache, page_table_1_flattened
                    )
                else:
                    kv_cache = _cat([k, k_rope], dim=-1)

            ragged = topk_transform_method == TopkTransformMethod.RAGGED
            if q_all is None and (
                layer.loop_split_decode or layer.loop_prefix_layer_id is not None
            ):
                q_all = concat_mla_absorb_q_general(q_nope, q_rope)
            if (
                dsa_impl == "flashmla_sparse"
                and not ragged
                and layer.loop_split_decode
                and dsa_loop.split_decode_applies(
                    self,
                    layer=layer,
                    forward_batch=forward_batch,
                    q_all=q_all,
                    kv_cache=kv_cache,
                    attn_sink=attn_sink,
                    prefix_slots=page_table_1,
                )
            ):
                return dsa_loop.forward_split_decode(
                    self,
                    layer=layer,
                    forward_batch=forward_batch,
                    q=q_all,
                    prefix_slots=page_table_1,
                    sm_scale=layer.scaling,
                )
            if layer.loop_prefix_layer_id is not None:
                dsa_loop.check_dual_bank_supported(
                    layer=layer,
                    dsa_impl=dsa_impl,
                    fused_topk_is_ragged=ragged,
                    packed_kv=dsa_loop.is_packed_kv(self, kv_cache),
                )
                return dsa_loop.forward_dual_bank(
                    self,
                    layer=layer,
                    forward_batch=forward_batch,
                    q_all=q_all,
                    prefix_slots=page_table_1,
                    sm_scale=layer.scaling,
                    v_head_dim=layer.v_head_dim,
                    ragged=ragged,
                )
            if not ragged and dsa_loop.is_packed_kv(self, kv_cache):
                kv_cache, page_table_1 = dsa_loop.dequant_selected(
                    kv_cache, page_table_1
                )
            if dsa_impl == "triton_sparse_mla":
                if q_all is None:
                    q_all = concat_mla_absorb_q_general(q_nope, q_rope)
                return self._forward_triton_sparse_mla(
                    q_all=q_all,
                    kv_cache=kv_cache,
                    page_table_1=page_table_1,
                    sm_scale=layer.scaling,
                    v_head_dim=layer.v_head_dim,
                    topk_length=metadata.dsa_cache_seqlens_int32,
                )
            out = self._forward_flashmla_sparse(
                q_all=q_all,
                kv_cache=kv_cache,
                page_table_1=page_table_1,
                sm_scale=layer.scaling,
                v_head_dim=layer.v_head_dim,
                topk_length=metadata.dsa_cache_seqlens_int32,
                attn_sink=attn_sink,
                allow_small_heads=True,
                active_heads=(
                    8
                    if query_assembled
                    and q_all.shape[1] == 64
                    and layer.tp_q_head_num == 8
                    and self.device_capability == (10, 7)
                    else None
                ),
                q_parts=(q_nope, q_rope) if q_all is None else None,
                layer_id=layer.layer_id,
            )
            return out[:, : layer.tp_q_head_num] if query_assembled else out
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
            if (
                self.flashmla_prefill_token_packing
                and forward_batch.forward_mode.is_extend_without_speculative()
                and layer.v_head_dim == 512
            ):
                from sglang.kernels.ops.attention.dsa.flashmla_token_pack import (
                    flashmla_kv_token_packed,
                )

                packed_out = flashmla_kv_token_packed(
                    q_nope if q_rope is not None else q_all,
                    q_rope,
                    kv_cache.view(-1, self.physical_page_size, 1, self.kv_cache_dim),
                    page_table_1,
                    layer.scaling,
                )
                if packed_out is not None:
                    return packed_out
            if q_rope is not None:
                q_all = self._flashmla_kv_q(q_nope, q_rope)
            loop_out = self._forward_loop_flashmla_kv(
                layer=layer,
                forward_batch=forward_batch,
                q_all=q_all,
                page_table_1=page_table_1,
                fused_topk_is_ragged=(
                    topk_transform_method == TopkTransformMethod.RAGGED
                ),
            )
            if loop_out is not None:
                return loop_out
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
        asm_q8: bool = False,
        loop_mrope=None,
    ) -> torch.Tensor:
        causal = not layer.is_cross_attention
        metadata = self.forward_metadata
        assert causal, "DSA is causal only"

        dsa_impl = self._resolve_kpool_tail_backend(topk_indices, self.dsa_decode_impl)
        self._check_kpool_tail_backend(topk_indices, dsa_impl, "decode")

        if attn_sink is not None and dsa_impl not in ("flashmla_sparse", "trtllm"):
            raise RuntimeError(
                "Learnable attention sinks require flashmla_sparse or trtllm, "
                f"got {dsa_impl}"
            )

        if layer.loop_prefix_layer_id is not None:
            # Decode never takes the RAGGED transform (see
            # get_topk_transform_method), so the Top-K is in physical slots.
            dsa_loop.check_dual_bank_supported(
                layer=layer, dsa_impl=dsa_impl, fused_topk_is_ragged=False
            )
        query_assembled = _check_loop_padded_query(
            q, q_rope, layer, dsa_impl, attn_sink
        )

        if uses_raw_fp8_dsa_kv_layout(dsa_impl):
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
                attn_sink=attn_sink,
                use_prims_ts=dsa_impl == "prims_ts",
                loop_mrope=loop_mrope,
            )
        q_rope, k_rope = dsa_loop.rotate_deferred_mrope(loop_mrope, q_rope, k_rope)

        if k is not None:
            assert v is not None
            if save_kv_cache:
                self.kv_layers.layer(layer.layer_id).store_mla(
                    layer,
                    dsa_loop.kv_write_loc(
                        self,
                        layer=layer,
                        loc=KVWriteLoc.for_layer(forward_batch, layer),
                    ),
                    k,
                    k_rope,
                )

        # Do absorbed multi-latent attention
        kv_cache = self.kv_layers.read(layer.layer_id).key()
        if query_assembled:
            q_all = q
            q_nope = q_all[:, : layer.tp_q_head_num, : layer.v_head_dim]
            q_rope = q_all[:, : layer.tp_q_head_num, layer.v_head_dim :]
        elif q_rope is not None:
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
            page_table_1 = self._hisparse_device_slots(
                layer=layer,
                req_pool_indices=forward_batch.req_pool_indices,
                seq_lens=forward_batch.seq_lens,
                topk_indices=topk_indices,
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
            if self._use_triton_sink_decode(q_nope, kv_cache, page_table_1, attn_sink):
                return self._forward_triton_sink_decode(
                    q_nope=q_nope,
                    q_rope=q_rope,
                    kv_cache=kv_cache,
                    page_table_1=page_table_1,
                    sm_scale=layer.scaling,
                    v_head_dim=layer.v_head_dim,
                    topk_length=metadata.dsa_cache_seqlens_int32,
                    attn_sink=attn_sink,
                )
            if q_all is None and (
                layer.loop_split_decode or layer.loop_prefix_layer_id is not None
            ):
                q_all = concat_mla_absorb_q_general(q_nope, q_rope)
            if layer.loop_split_decode and dsa_loop.split_decode_applies(
                self,
                layer=layer,
                forward_batch=forward_batch,
                q_all=q_all,
                kv_cache=kv_cache,
                attn_sink=attn_sink,
                prefix_slots=page_table_1,
            ):
                return dsa_loop.forward_split_decode(
                    self,
                    layer=layer,
                    forward_batch=forward_batch,
                    q=q_all,
                    prefix_slots=page_table_1,
                    sm_scale=layer.scaling,
                )
            if layer.loop_prefix_layer_id is not None:
                return dsa_loop.forward_dual_bank(
                    self,
                    layer=layer,
                    forward_batch=forward_batch,
                    q_all=q_all,
                    prefix_slots=page_table_1,
                    sm_scale=layer.scaling,
                    v_head_dim=layer.v_head_dim,
                )
            if dsa_loop.is_packed_kv(self, kv_cache):
                kv_cache, page_table_1 = dsa_loop.dequant_selected(
                    kv_cache, page_table_1
                )
            out = self._forward_flashmla_sparse(
                q_all=q_all,
                kv_cache=kv_cache,
                page_table_1=page_table_1,
                sm_scale=layer.scaling,
                v_head_dim=layer.v_head_dim,
                topk_length=metadata.dsa_cache_seqlens_int32,
                attn_sink=attn_sink,
                allow_small_heads=True,
                q_parts=(q_nope, q_rope) if q_all is None else None,
                layer_id=layer.layer_id,
            )
            return out[:, : layer.tp_q_head_num] if query_assembled else out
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
                q_all = self._flashmla_kv_q(q_nope, q_rope)
            loop_out = self._forward_loop_flashmla_kv(
                layer=layer,
                forward_batch=forward_batch,
                q_all=q_all,
                page_table_1=page_table_1,
                fused_topk_is_ragged=False,
            )
            if loop_out is not None:
                return loop_out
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
                    asm_q8=asm_q8,
                )
            if _IS_GFX95 and self.dsa_shards_index_k:
                return dsa_backend_hip.forward_triton_dcp_partial(
                    self, q_nope, q_rope, kv_cache, page_table_1, layer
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

    @staticmethod
    def _flashmla_sparse_head_padding(
        device_sm_major: int,
        head_dim: int,
        num_heads: int,
        has_shared_kv_consumers: bool = False,
    ) -> int:
        # head64 on SM100 is validated only for shared-KV models at d_qk=576.
        if (
            has_shared_kv_consumers
            and device_sm_major == 10
            and head_dim == 576
            and num_heads <= 64
        ):
            return 64
        return 128 if device_sm_major >= 10 else 64

    def _forward_flashmla_sparse(
        self,
        q_all: torch.Tensor,
        kv_cache: torch.Tensor,
        v_head_dim: int,
        page_table_1: torch.Tensor,
        sm_scale: float,
        topk_length: Optional[torch.Tensor] = None,
        attn_sink: Optional[torch.Tensor] = None,
        return_lse: bool = False,
        allow_small_heads: bool = False,
        active_heads: Optional[int] = None,
        q_parts: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        layer_id: Optional[int] = None,
    ):
        """`q_parts` (q_nope, q_rope) replaces `q_all`: the concatenation is then
        written straight into the head-padded query when padding is needed."""
        stash = self._fused_mla_q_stash
        self._fused_mla_q_stash = None
        # FlashMLA requires a supported query-head tile; TP can leave fewer heads.
        if q_parts is not None:
            num_tokens, num_heads = q_parts[0].shape[:2]
            head_dim = q_parts[0].shape[-1] + q_parts[1].shape[-1]
            q_dtype = q_parts[0].dtype
        else:
            num_tokens, num_heads, head_dim = q_all.shape
            q_dtype = q_all.dtype
        # LoopLM can construct Q64 in place for eight active TP-local heads.
        if active_heads is None:
            active_heads = num_heads
        # The compact kernel returns no LSE, which a dual-bank merge needs.
        use_small_heads = (
            allow_small_heads
            and not return_lse
            and self.sparse_prefill_small_heads
            and 0 < active_heads <= 32
            and head_dim in (512, 576)
            and kv_cache.dtype == torch.bfloat16
            and q_dtype == torch.bfloat16
            and v_head_dim == 512
            and page_table_1.shape[-1] >= 128
            and page_table_1.shape[-1] % 64 == 0
        )

        # Compact calls use Q64; native calls retain their existing padding.
        required_padding = (
            64
            if use_small_heads
            else flashmla_sparse_query_heads(num_heads, self.device_sm_major)
        )

        need_padding = num_heads % required_padding != 0
        target_heads = required_padding if need_padding else num_heads

        if (
            stash is not None
            and layer_id is not None
            and stash[:4] == (num_tokens, num_heads, target_heads, layer_id)
        ):
            q_input = stash[4]
        elif need_padding:
            assert use_small_heads or required_padding % num_heads == 0, (
                f"num_heads {num_heads} cannot be padded to {required_padding}. "
                f"TP size may be too large for this model."
            )

            device = (q_parts[0] if q_parts is not None else q_all).device
            q_padded = self._acquire_sparse_q_pad_buffer(
                num_tokens,
                num_heads,
                required_padding,
                head_dim,
                q_dtype,
                device,
            )
            if q_parts is not None:
                concat_mla_absorb_q_general(*q_parts, out=q_padded[:, :num_heads, :])
            else:
                q_padded[:, :num_heads, :] = q_all
            q_input = q_padded
        else:
            if q_parts is not None:
                q_all = concat_mla_absorb_q_general(*q_parts)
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
        if (
            topk_length is not None
            and self.dsa_index_topk is not None
            and page_table_1.shape[-1] < self.dsa_index_topk
        ):
            # A narrower selection (e.g. a sliding window) holds at most its
            # width of valid indices; don't scan past it.
            topk_length = topk_length.clamp(max=page_table_1.shape[-1])

        if use_small_heads:
            o, _, _ = self._call_flash_mla_sparse_fwd_small_heads(
                q_input,
                kv_cache,
                indices_input,
                sm_scale,
                8 if active_heads <= 8 else 32,
                sink_input,
                topk_length,
            )
        else:
            o, _, lse = self._call_flash_mla_sparse_fwd(
                q=q_input,
                kv=kv_cache,
                indices=indices_input,
                sm_scale=sm_scale,
                d_v=v_head_dim,
                attn_sink=sink_input,
                topk_length=topk_length,
            )

        # Trim output back to original num_heads if we padded. The LSE is
        # [num_tokens, num_heads] and is trimmed with it; both slices are made
        # contiguous because merge_state requires contiguous inputs.
        if need_padding:
            o = o[:, :num_heads, :].contiguous()
            if return_lse:
                lse = lse[:, :num_heads].contiguous()

        if return_lse:
            return o, lse
        return o

    def loop_padded_query_heads(
        self, forward_batch: ForwardBatch, layer: RadixAttention
    ) -> Optional[int]:
        """The head count of the zero-padded query this forward's sparse kernel
        reads for ``layer``, or None when it runs a kernel that takes the
        layer's own heads.

        A GLM LoopLM slot that gets a count assembles its query in a
        ``dsa_loop.PaddedQueryBuffer``; forward_decode / forward_extend then
        read it as is (``_check_loop_padded_query``).
        """
        mode = forward_batch.forward_mode
        decode_phase = (
            mode.is_decode() or mode.is_target_verify() or mode.is_draft_extend_v2()
        )
        dsa_impl = self.dsa_decode_impl if decode_phase else self.dsa_prefill_impl
        split = self.loop_padded_query_is_split(forward_batch)
        if dsa_impl != "flashmla_sparse" and not split:
            return None
        if split and not dsa_loop.trtllm_query_in_place(self, layer):
            return None
        if self.dsa_index_kpool > 1 or self.hisparse_coordinator is not None:
            return None
        if self.attn_dcp_size > 1 or (self.use_mha and not layer.loop_force_mla):
            return None
        if split:
            return layer.tp_q_head_num
        return flashmla_sparse_query_heads(layer.tp_q_head_num, self.device_sm_major)

    def loop_padded_query_is_split(self, forward_batch: ForwardBatch) -> bool:
        """Whether this forward hands a padded GLM LoopLM query over as its latent
        and RoPE views (the trtllm decode route) rather than whole."""
        mode = forward_batch.forward_mode
        decode_phase = (
            mode.is_decode() or mode.is_target_verify() or mode.is_draft_extend_v2()
        )
        return decode_phase and self.dsa_decode_impl == "trtllm"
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
        # Born-fp8 q is EXTEND-only. MIXED routes RAGGED as well but stays on
        # the bf16-q hand-off (the helper casts); decode/idle, target-verify and
        # draft-extend use dsa_decode_impl.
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
          * prefix extend on a bf16 or raw NoPE fp8 pool:
            ``gather_cast_kv_fp8_pad_paged`` gathers only the referenced rows,
            store-casting bf16 or copying raw fp8 without scale conversion.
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

    def _forward_loop_flashmla_kv(
        self,
        *,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        q_all: torch.Tensor,
        page_table_1: torch.Tensor,
        fused_topk_is_ragged: bool,
    ) -> Optional[torch.Tensor]:
        """A GLM LoopLM decode-phase slot on flashmla_kv, or None for any other
        call. A later cycle that this does not serve would read one bank only,
        so it raises instead of falling through."""
        if dsa_loop.flashmla_kv_decode_applies(
            self, layer=layer, forward_batch=forward_batch
        ):
            if layer.loop_prefix_layer_id is not None:
                dsa_loop.check_dual_bank_supported(
                    layer=layer,
                    dsa_impl="flashmla_kv",
                    fused_topk_is_ragged=fused_topk_is_ragged,
                )
            return dsa_loop.forward_flashmla_kv_decode(
                self,
                layer=layer,
                forward_batch=forward_batch,
                q_all=q_all,
                prefix_slots=page_table_1,
                sm_scale=layer.scaling,
                query_heads=_flashmla_kv_padded_heads(layer.tp_q_head_num),
            )
        if layer.loop_prefix_layer_id is not None:
            raise NotImplementedError(
                "GLM LoopLM later cycles run on flashmla_kv in the decode phase "
                "over tile-scaled fp8 rows; layer "
                f"{layer.layer_id} got {forward_batch.forward_mode.name} with "
                f"dsa_kv_cache_store_fp8={self.dsa_kv_cache_store_fp8}"
            )
        return None

    def _flashmla_kv_q(
        self, q_nope: torch.Tensor, q_rope: torch.Tensor
    ) -> torch.Tensor:
        num_tokens, num_heads, _ = q_nope.shape
        target = _flashmla_kv_padded_heads(num_heads)
        if target == num_heads:
            q_all = _adjacent_absorbed_q(q_nope, q_rope)
            if q_all is not None:
                return q_all
        if not (
            self._flashmla_kv_pad_q_in_place
            and target != num_heads
            and q_nope.dtype == torch.bfloat16
        ):
            return concat_mla_absorb_q_general(q_nope, q_rope)
        out = self._zero_padded_q(
            self._flashmla_kv_q_pad_graph,
            self._flashmla_kv_q_pad_eager,
            (num_tokens, target, self.kv_lora_rank + self.qk_rope_head_dim),
            q_nope.dtype,
            q_nope.device,
        )
        concat_mla_absorb_q_general(q_nope, q_rope, out=out[:, :num_heads])
        return out

    @staticmethod
    def _zero_padded_q(
        graph_buf: Optional[torch.Tensor],
        eager_bufs: dict[int, torch.Tensor],
        shape: Tuple[int, int, int],
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        # Pad heads are zeroed at allocation and never written. Rows beyond the graph
        # buffer use a growing per-head-count eager buffer, which no capture bakes in.
        rows, target, _ = shape
        buf = graph_buf
        if buf is None or buf.shape[0] < rows or buf.shape[1] != target:
            if torch.cuda.is_current_stream_capturing():
                return torch.zeros(shape, dtype=dtype, device=device)
            buf = eager_bufs.get(target)
            if buf is None or buf.shape[0] < rows:
                buf = torch.zeros(shape, dtype=dtype, device=device)
                eager_bufs[target] = buf
        return buf[:rows]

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
        num_q_heads = layer.tp_q_head_num
        target_q_heads = _flashmla_kv_padded_heads(num_q_heads)
        # q from _flashmla_kv_q may already carry the padded heads
        prepadded = q_all.dim() == 3 and q_all.shape[1] == target_q_heads
        q_all = q_all.view(
            -1, 1, target_q_heads if prepadded else num_q_heads, layer.head_dim
        )
        if prepadded:
            q_input = q_all
        elif target_q_heads != num_q_heads:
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
            # the indexer's local slots and their counts
            topk_length = metadata.dcp_topk_length
            pad = page_table_1.shape[0] - topk_length.shape[0]
            if pad > 0:  # padded rows (DP / attention-TP padding) select nothing
                topk_length = torch.nn.functional.pad(topk_length, (0, pad))
            if get_platform().is_sm90:
                # SM90 needs static top-k; -1 padding masks nonlocal keys.
                topk_length = None
            num_splits = None
        indices = page_table_1.unsqueeze(1)
        assert (
            indices.shape[-1] == self.dsa_index_topk
        )  # requirement of FlashMLA decode kernel
        if dcp_partial:
            tile_scheduler_metadata = self._dcp_flashmla_sched_meta(
                q_input, indices, topk_length
            )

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

    def _dcp_flashmla_sched_meta(
        self,
        q: torch.Tensor,
        indices: torch.Tensor,
        topk_length: Optional[torch.Tensor],
    ) -> FlashMLASchedMeta:
        # Depends on topk_length, so it is built per call; left empty where the
        # scheduler kernel does not apply, and FlashMLA then schedules itself.
        from sglang.srt.layers.attention.deepseek_v4_backend import (
            _maybe_precompute_flashmla_sched_meta,
        )

        sched_meta = self._call_get_mla_metadata()[0]
        _maybe_precompute_flashmla_sched_meta(
            sched_meta,
            q=q,
            indices=indices,
            topk_length=topk_length,
            extra_indices=None,
            extra_topk_length=None,
            schedule="windowed",
        )
        return sched_meta

    def _zero_padded_extend_rows(
        self, out: torch.Tensor, forward_batch: ForwardBatch
    ) -> torch.Tensor:
        """Zero planned extend rows that are outside the attention metadata."""
        real = forward_batch.global_num_token_non_padded_cpu
        if (
            self.plans_padded_extend_rows
            and real is not None
            and 0 < real < out.shape[0]
        ):
            out[real:].zero_()
        return out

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

        # SM120 has an architecture-owned FA4 kernel for ragged BF16 attention,
        # including DSA's asymmetric QK192/V128 shape. The FlashInfer TRT-LLM
        # runner below only supports the SM100 family and rejects SM120.
        if _is_cuda and self.device_sm_major == 12:
            from sglang.kernels.ops.attention.flash_attention_v4_sm120 import (
                flash_attn_varlen_func as flash_attn_varlen_func_sm120,
            )

            out = flash_attn_varlen_func_sm120(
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
            return self._zero_padded_extend_rows(out, forward_batch)

        # Use TRTLLM ragged attention for SM100 (Blackwell/B200) to avoid FA4 accuracy issues.
        # ROCm devices fall through to the aiter flash_attn_varlen_func path below:
        # flashinfer is CUDA-only and gfx1250 also reports a major of 12 here.
        if _is_cuda and self.device_sm_major >= 10:
            import flashinfer

            seq_lens = metadata.cache_seqlens_int32
            out = flashinfer.prefill.trtllm_ragged_attention_deepseek(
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
            return self._zero_padded_extend_rows(out, forward_batch)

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

    # Decode rows x selection width up to which the Triton split-K kernel beats
    # FlashMLA's head-padded sparse kernel for sink models with few local heads
    # (B300: 4 heads x 2048 at bs 32 is 20.4 vs 32.3 us; 8 x 512 at bs 64 is
    # 13.7 vs 16.9 us; 4 x 2048 at bs 64 is 42.1 vs 40.5 us).
    _TRITON_SINK_DECODE_MAX_WORK = 64 * 1024

    def _use_triton_sink_decode(self, q_nope, kv_cache, page_table_1, attn_sink):
        return (
            attn_sink is not None
            and _is_cuda
            and q_nope.shape[1] <= 16
            and q_nope.dtype == torch.bfloat16
            and kv_cache.dtype == torch.bfloat16
            and q_nope.shape[0] * page_table_1.shape[-1]
            <= self._TRITON_SINK_DECODE_MAX_WORK
        )

    def _forward_triton_sink_decode(
        self,
        q_nope: torch.Tensor,
        q_rope: torch.Tensor,
        kv_cache: torch.Tensor,
        page_table_1: torch.Tensor,
        sm_scale: float,
        v_head_dim: int,
        topk_length: Optional[torch.Tensor],
        attn_sink: torch.Tensor,
    ) -> torch.Tensor:
        from sglang.kernels.ops.attention.dsa.triton_sparse_mla_decode import (
            triton_sparse_mla_decode_splitk,
        )

        rows, width = page_table_1.shape
        if topk_length is not None and topk_length.shape[0] == rows:
            lengths = topk_length
            if width < self.dsa_index_topk:
                lengths = lengths.clamp(max=width)
        else:
            lengths = None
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
            lengths=lengths,
            attn_sink=attn_sink,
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
        asm_q8: bool = False,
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
        if asm_q8:
            from sglang.kernels.ops.attention.dsa.asm_sparse_mla_dcp import (
                asm_sparse_mla_dcp,
            )
            from sglang.srt.layers.attention.dsa.dsa_dcp import dcp_owned_csr

            # Only the q-replicate absorb writes [q_nope | q_rope] as one fp8
            # row; the gathered fp8 Q is [q_pe | q_nope] and stays on Triton.
            q8 = q_nope.as_strided(
                (rows, heads, q_nope.shape[2] + q_rope.shape[2]),
                (q_nope.stride(0), q_nope.stride(1), 1),
            )
            indptr, indices = dcp_owned_csr(self._dcp_page_table_cache)
            if self._asm_one_scale is None:
                self._asm_one_scale = torch.ones(
                    1, dtype=torch.float32, device=q_nope.device
                )
            return asm_sparse_mla_dcp(
                q8,
                kv_cache,
                indptr,
                indices,
                sm_scale,
                v_head_dim,
                self._asm_one_scale,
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
        attn_sink: Optional[torch.Tensor] = None,
        use_prims_ts: bool = False,
        loop_mrope=None,
    ) -> torch.Tensor:
        """Forward using TRT-LLM sparse MLA kernel, or Prims-TS with use_prims_ts.

        ``loop_mrope`` = ``(rotary_emb, positions)`` when forward_mla left q_rope and
        k_rope unrotated (``dsa_loop.fused_h64_prep_applies``)."""
        cp_store_cache_loc = None

        metadata = self.forward_metadata

        k_scale = (
            layer.k_scale_float
            if getattr(layer, "k_scale_float", None) is not None
            else 1.0
        )
        # The fused 64-head decode reads the fp8 query built below for trtllm-gen.
        fused_h64 = dsa_loop.fused_h64_decode_applies(
            self,
            layer=layer,
            forward_batch=forward_batch,
            rows=q.shape[0],
            k_scale=k_scale,
        )
        prep = None
        if loop_mrope is not None:
            if fused_h64 and save_kv_cache:
                prep = dsa_loop.FusedH64Prep.try_create(
                    self,
                    layer=layer,
                    forward_batch=forward_batch,
                    q_nope=q,
                    q_pe=q_rope,
                    k_nope=k.squeeze(1),
                    k_pe=k_rope.squeeze(1),
                    loop_mrope=loop_mrope,
                )
            if prep is None:
                q_rope, k_rope = dsa_loop.rotate_deferred_mrope(
                    loop_mrope, q_rope, k_rope
                )
        # The split-K decode reads the bf16 query, taken before the fp8 cast below.
        # GLM LoopLM's MLA slots pass [rows, heads, 512] with q_rope apart; any other
        # layout (a flattened q, a merged CP query, the zero-width NoPE q_rope) fails
        # the shape test in the predicate and stays on trtllm-gen.
        split_query = (
            (q, q_rope)
            if not fused_h64
            and dsa_loop.trtllm_split_decode_applies(
                self,
                layer=layer,
                forward_batch=forward_batch,
                q_nope=q,
                q_rope=q_rope,
                cos_sin_cache=cos_sin_cache,
                k_scale=k_scale,
            )
            else None
        )

        # The BF16 no-RoPE path passes a zero-width q_rope tensor.
        merge_query = q_rope is not None and self.qk_rope_head_dim > 0
        sharded_dcp = self.dsa_shards_index_k
        dcp_partial = sharded_dcp and (
            not is_prefill or forward_batch.forward_mode.is_target_verify()
        )
        replicated_dcp = self.attn_dcp_size > 1 and not sharded_dcp
        if (dcp_partial or replicated_dcp) and get_in_autotune_dummy_run():
            # Discarded warmup: nested FlashInfer tuning overflows the DCP slab.
            return (
                torch.zeros(
                    (q.shape[0], layer.tp_q_head_num, layer.v_head_dim),
                    dtype=torch.bfloat16,
                    device=q.device,
                ),
                torch.zeros(
                    (q.shape[0], layer.tp_q_head_num),
                    dtype=torch.float32,
                    device=q.device,
                ),
            )
        q_prebuilt = (
            self._trtllm_fused_q
            and self.kv_cache_dtype == torch.float8_e4m3fn
            and cos_sin_cache is None
            and q_rope is not None
            and q.dtype == torch.bfloat16
            and q_rope.dtype == torch.bfloat16
        )
        # The split-K decode reads the bf16 query (split_query), so no fp8 copy of it is
        # needed; a pool that casts on write takes K in bf16 too.
        skip_fp8_cast = (
            split_query is not None
            and prep is None
            and not q_prebuilt
            and self.kv_fp8_cast_on_write
            and q_rope is not None
            and cos_sin_cache is None
        )
        if prep is not None:
            q, merge_query = prep.q, False
        elif skip_fp8_cast:
            if k is not None:
                k, k_rope = k.squeeze(1), k_rope.squeeze(1)
            merge_query = False
        elif q_prebuilt:
            # The pool casts k on write, the same values as casting it here.
            q_all = self._trtllm_q_fp8(
                q,
                q_rope,
                layer.tp_q_head_num,
                pad_heads=not use_prims_ts,
                zero_q_rope=layer.is_nope_layer,
            )
            if k is not None:
                k, k_rope = k.squeeze(1), k_rope.squeeze(1)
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
                    pack_kv=save_kv_cache and in_prefill_cp,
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

            # Save KV cache if requested
        if save_kv_cache and prep is None:
            assert k is not None and k_rope is not None, (
                "For populating trtllm_mla kv cache, both k_nope and k_rope should be not None."
            )
            if cp_store_cache_loc is None and dsa_use_prefill_cp(forward_batch):
                # NoPE layers skip the fused RoPE branch above; slice off any
                # Interleave BCG padding rows before storing MLA KV.
                n_store = cp_live_store_rows(forward_batch, k.shape[0], "MLA KV")
                k = k[:n_store]
                k_rope = k_rope[:n_store]
                cp_store_cache_loc = forward_batch.out_cache_loc[:n_store]
            write_loc = KVWriteLoc.for_layer(forward_batch, layer)
            if cp_store_cache_loc is not None:
                # cp_store_cache_loc is a prefix of out_cache_loc, so it keeps
                # the batch's physical mark.
                write_loc = KVWriteLoc(
                    cp_store_cache_loc,
                    physical=forward_batch.out_cache_loc_is_physical,
                )
            self.kv_layers.layer(layer.layer_id).store_mla(
                layer,
                dsa_loop.kv_write_loc(self, layer=layer, loc=write_loc),
                k,
                k_rope,
            )

        k_cache = self.kv_layers.read(layer.layer_id).key()
        # A DCP gather builds fresh rows per forward; only the pool's own
        # per-layer view is stable enough to memoize.
        k_cache_is_pool_view = True
        if sharded_dcp and not dcp_partial:
            k_cache = self.dcp_gather_kv_cache(k_cache, forward_batch, metadata)
            k_cache_is_pool_view = False

        if q_prebuilt:
            pass
        elif skip_fp8_cast:
            # Only the row count of q_all is used before the split-K decode returns.
            q_all = q
        elif merge_query:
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

        if self.use_fused_topk:
            page_table_1 = self._get_fused_topk_page_table(topk_indices)
        elif is_prefill:
            page_table_1 = transform_index_page_table_prefill(
                page_table=metadata.page_table_1,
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
        if split_query is not None:
            num_rows = q_all.shape[0]
            q_nope, q_pe = split_query
            out = dsa_loop.forward_split_decode(
                self,
                layer=layer,
                forward_batch=forward_batch,
                q=q_nope[:num_rows],
                q_rope=q_pe[:num_rows],
                prefix_slots=page_table_1,
                sm_scale=layer.scaling,
            )
            return _restore_live_rows(
                out.view(num_rows, 1, layer.tp_q_head_num, -1),
                row_plan,
            )
        if dcp_partial:
            # The sharded indexer already returns this rank's compacted slots and
            # their counts; remapping them as global slots selects the wrong KV.
            seq_lens = metadata.dcp_topk_length[: page_table_1.shape[0]]
            pad = page_table_1.shape[0] - seq_lens.shape[0]
            if pad > 0:  # padded rows (DP / attention-TP padding) select nothing
                seq_lens = torch.nn.functional.pad(seq_lens, (0, pad))
        elif replicated_dcp:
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
        bmm1_scale = q_scale * k_scale * layer.scaling

        batch_size, num_heads, head_dim = q_all.shape

        if use_prims_ts:
            if k_scale != 1.0:
                # The raw FP8 store casts K/V unscaled (quant_scale_kv=1.0), and
                # trtllm-gen applies the scale to the logits only.
                raise ValueError(
                    "--dsa-*-backend prims_ts does not support a checkpoint KV "
                    f"scale (k_scale={k_scale}); the raw FP8 MLA cache is stored "
                    "unscaled."
                )
            prims_attn_output = None
            if (
                is_prefill
                and not (replicated_dcp or dcp_partial)
                and not row_plan.q_pad_rows
                and num_heads == layer.tp_q_head_num
            ):
                candidate = getattr(forward_batch, "_attn_output", None)
                if (
                    candidate is not None
                    and candidate.dtype == torch.bfloat16
                    and candidate.is_contiguous()
                    and candidate.numel() == batch_size * num_heads * self.kv_lora_rank
                ):
                    prims_attn_output = candidate.view(
                        batch_size, num_heads, self.kv_lora_rank
                    )
            if layer.loop_prefix_layer_id is not None:
                out = dsa_loop.forward_dual_bank_prims_ts(
                    self,
                    layer=layer,
                    forward_batch=forward_batch,
                    query=q_all,
                    prefix_slots=page_table_1,
                    prefix_lens=seq_lens,
                    sm_scale=layer.scaling,
                    out=prims_attn_output,
                )
                return _restore_live_rows(out, row_plan)
            return self._forward_prims_ts(
                q_all=q_all,
                # Prims-TS reads the rows as one flat run; a unified pool is
                # refused at boot.
                kv_cache=k_cache.view(
                    -1, self.physical_page_size, self.kv_cache_dim
                ).unsqueeze(1),
                page_table_1=page_table_1,
                seq_lens=seq_lens,
                metadata=metadata,
                layer=layer,
                k_scale=k_scale,
                is_prefill=is_prefill,
                partial=replicated_dcp or dcp_partial,
                clamp_lengths=not dcp_partial,
                row_plan=row_plan,
                out=prims_attn_output,
                shard_q=is_prefill
                and forward_batch.forward_mode.is_extend_without_speculative()
                and not is_cp_active(forward_batch)
                and not torch.cuda.is_current_stream_capturing(),
            )

        if (
            self._trtllm_prefill_shard_q
            and is_prefill
            and not metadata.skip_trtllm_shard_q
            and not replicated_dcp
            and not dcp_partial
            and forward_batch.forward_mode.is_extend_without_speculative()
            and not is_cp_active(forward_batch)
            and not torch.cuda.is_current_stream_capturing()
            and num_heads == layer.tp_q_head_num
        ):
            live = (
                metadata.shard_q_bounds[-1]
                if metadata.shard_q_bounds is not None
                else min(metadata.dsa_seqlens_expanded.shape[0], batch_size)
            )
            if (
                live >= _TRTLLM_SHARD_Q_MIN_ROWS
                and get_shard_q_exchange(self._shard_q_group()[0]) is not None
            ):
                shard_out = self._forward_trtllm_shard_q(
                    q_all=q_all,
                    kv_cache=kv_cache,
                    page_table_1=page_table_1,
                    seq_lens=seq_lens,
                    sparse_mla_top_k=sparse_mla_top_k,
                    sparse_mla_top_k_lens=sparse_mla_top_k_lens,
                    bmm1_scale=bmm1_scale,
                    metadata=metadata,
                    live=live,
                )
                return _restore_live_rows(shard_out, row_plan)

        multi_ctas_kv_counter_buffer = self._multi_ctas_kv_counter_for(batch_size)

        kernel_heads = trtllm_padded_heads(num_heads)
        if kernel_heads != num_heads:
            padded_q = q_all.new_zeros((batch_size, kernel_heads, head_dim))
            padded_q[:, :num_heads].copy_(q_all)
            q_all = padded_q
        q = q_all.view(batch_size, 1, kernel_heads, head_dim)
        row_cache = self.sparse_rows(k_cache, memoize=k_cache_is_pool_view)
        kv = row_cache.paged
        if row_plan.meta_pad_rows:
            # CP graph metadata includes the physical shard's padding; its
            # eager attention bridge can narrow Q to the live local rows.
            seq_lens = seq_lens[: row_plan.live_rows]

        if fused_h64 and q.dtype == torch.float8_e4m3fn:
            out = dsa_loop.forward_fused_h64_decode(
                self,
                layer=layer,
                forward_batch=forward_batch,
                query=q,
                kv_cache=k_cache,
                prefix_slots=page_table_1,
                sm_scale=bmm1_scale,
                prep=prep,
            )
            return _restore_live_rows(out, row_plan)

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

        attn_output = None
        if (
            is_prefill
            and not (replicated_dcp or dcp_partial)
            and kernel_heads == layer.tp_q_head_num
            and (layer.loop_prefix_layer_id is None or self.device_sm_major >= 10)
        ):
            attn_output = _in_place_attn_out(
                forward_batch._attn_output,
                rows=batch_size,
                heads=kernel_heads,
                head_dim=self.kv_lora_rank,
            )
            if attn_output is not None:
                attn_output = attn_output.view(
                    batch_size, 1, kernel_heads, self.kv_lora_rank
                )

        if layer.loop_prefix_layer_id is not None:
            out = dsa_loop.forward_dual_bank_trtllm(
                self,
                layer=layer,
                forward_batch=forward_batch,
                query=q,
                prefix_slots=page_table_1,
                prefix_lens=seq_lens,
                attention_kwargs=attention_kwargs,
                out=attn_output,
            )
            return _restore_live_rows(out, row_plan)

        # Only the single-bank calls below read this layer's cache at the
        # top-k; the dual bank scales each bank's slots by its own sub-pool.
        block_tables = row_cache.row_ids(page_table_1).unsqueeze(1)

        if (
            (self.attn_dcp_size > 1 and not self.dsa_shards_index_k)
            or dcp_partial
            or attn_sink is not None
        ):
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
                if dcp_partial:
                    out = out.view(batch_size, kernel_heads, -1)[:, :output_heads]
                    lse = lse[:, :output_heads]
                else:
                    out = out[..., :output_heads, :].contiguous()
                    lse = lse[:, :output_heads].contiguous()
            if attn_sink is not None:
                # q carries the DCP group's heads in rank order; each rank folds
                # only its own heads' sinks, so every sink is counted once.
                assert num_heads == attn_sink.numel() * self.attn_dcp_size
                fold_attention_sink(
                    out.view(batch_size, num_heads, -1),
                    lse,
                    attn_sink,
                    head_offset=self.attn_dcp_rank * attn_sink.numel(),
                )
            if self.attn_dcp_size == 1:
                return _restore_live_rows(out, row_plan)
            if row_plan.q_pad_rows:
                lse = torch.cat(
                    [
                        lse,
                        lse.new_full((row_plan.q_pad_rows, output_heads), -torch.inf),
                    ]
                )
            return _restore_live_rows(out, row_plan), lse

        out = _trtllm_sparse_mla_in_row_chunks(
            query=q,
            block_tables=block_tables,
            seq_lens=seq_lens,
            attention_kwargs=attention_kwargs,
            out=attn_output,
        )
        if kernel_heads != layer.tp_q_head_num:
            out = out[..., : layer.tp_q_head_num, :].contiguous()
        return _restore_live_rows(out, row_plan)

    def _forward_prims_ts(
        self,
        *,
        q_all: torch.Tensor,
        kv_cache: torch.Tensor,
        page_table_1: torch.Tensor,
        seq_lens: Optional[torch.Tensor],
        metadata: DSAMetadata,
        layer: RadixAttention,
        k_scale: float,
        is_prefill: bool,
        partial: bool,
        clamp_lengths: bool,
        row_plan: _RowPlan,
        out: Optional[torch.Tensor] = None,
        shard_q: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        assert self._prims_ts is not None
        rows = q_all.shape[0]
        assert q_all.shape[1] == layer.tp_q_head_num
        lengths = metadata.cache_seqlens_int32 if seq_lens is None else seq_lens
        if is_prefill:
            lengths = lengths[:rows]
        if clamp_lengths:
            # Decode passes the full KV length; only the first top-k width
            # slots of a row hold its selected keys.
            lengths = torch.clamp(lengths, max=page_table_1.shape[1])
        shard_q = shard_q and not partial and self._prims_ts_prefill_shard_q
        live = 0
        if shard_q:
            live = (
                metadata.shard_q_bounds[-1]
                if metadata.shard_q_bounds is not None
                else min(metadata.dsa_seqlens_expanded.shape[0], rows)
            )
        if (
            live >= _PRIMS_TS_SHARD_Q_MIN_ROWS
            # Without DCP only the peer-push exchange pays; over NCCL all-to-all
            # the row split is slower than the replicated prefill.
            and (
                self.attn_dcp_size > 1
                or get_shard_q_exchange(self._shard_q_group()[0]) is not None
            )
        ):
            return self._forward_prims_ts_shard_q(
                q_all=q_all,
                kv_cache=kv_cache,
                indices=page_table_1,
                lengths=lengths,
                layer=layer,
                k_scale=k_scale,
                metadata=metadata,
                live=live,
            )
        out, lse = self._prims_ts.forward(
            q=q_all,
            kv_cache=kv_cache,
            indices=page_table_1,
            lengths=lengths,
            sm_scale=layer.scaling,
            kv_scale=k_scale,
            out=out,
        )
        out = _restore_live_rows(out, row_plan)
        if not partial:
            return out
        if row_plan.q_pad_rows:
            lse = torch.cat(
                [lse, lse.new_full((row_plan.q_pad_rows, lse.shape[1]), -torch.inf)]
            )
        return out, lse

    def _shard_q_group(self) -> tuple[Any, int]:
        """The head-sharded group ShardQ splits rows over, and this rank in it."""
        if self.attn_dcp_size > 1:
            return get_parallel().dcp_group.device_group, self.attn_dcp_rank
        return get_parallel().attn_tp_group.device_group, get_parallel().attn_tp_rank

    def _prefill_shard_q_bounds(
        self, forward_batch: ForwardBatch, extend_lens: List[int]
    ) -> dict:
        """DSAMetadata's ShardQ bounds for an eager prefill: KV-balanced rows
        the indexer scores locally, so its top-k is never gathered. Small and
        image prefills also skip the per-layer TRT-LLM split checks."""
        shard_q_min_rows = (
            _TRTLLM_SHARD_Q_MIN_ROWS
            if self._trtllm_prefill_shard_q
            else _PRIMS_TS_SHARD_Q_MIN_ROWS
        )
        if (
            not (self._prims_ts_prefill_shard_q or self._trtllm_prefill_shard_q)
            or forward_batch.global_num_token_non_padded_cpu == 0
            or self.use_mha
            or not forward_batch.forward_mode.is_extend_without_speculative()
        ):
            return {}
        total_rows = sum(extend_lens)
        if total_rows < shard_q_min_rows:
            return {"skip_trtllm_shard_q": True}
        if self._trtllm_prefill_shard_q and (
            forward_batch.mm_input_embeds is not None
            or forward_batch.contains_image_inputs()
        ):
            return {"skip_trtllm_shard_q": True}
        if (
            is_cp_active(forward_batch)
            or forward_batch.seq_lens_cpu is None
            or envs.SGLANG_DSA_TOPK_BROADCAST.get()
            or torch.cuda.is_current_stream_capturing()
            # The MTP seed export reads each request's last row on every rank.
            or getattr(forward_batch.spec_info, "dsa_seed_topk_capture", None)
            is not None
        ):
            return {}
        group, rank = self._shard_q_group()
        # The indexer reads the bounds by attention-TP rank and then skips its
        # top-k gather, so every attention-TP rank must take them or none.
        if (
            self._shard_q_world != get_parallel().attn_tp_size
            or rank != get_parallel().attn_tp_rank
            or get_shard_q_exchange(group) is None
        ):
            return {}
        bounds = shard_q_row_bounds(
            forward_batch.seq_lens_cpu,
            extend_lens,
            total_rows,
            self._shard_q_world,
            self.dsa_index_topk,
            try_even=self._trtllm_prefill_shard_q,
        )
        if bounds is None:
            return {}
        return {
            "shard_q_bounds": bounds,
            "shard_q_bounds_gpu": torch.tensor(
                bounds, dtype=torch.int32, device=self.device
            ),
        }

    def _exchange_shard_q(self, q_all, metadata, exchange, rank):
        rows = q_all.shape[0]
        world = self._shard_q_world
        if metadata.shard_q_bounds is not None:
            bounds, bounds_gpu = metadata.shard_q_bounds, metadata.shard_q_bounds_gpu
            assert bounds[-1] == rows, (bounds[-1], rows)
        else:
            per = -(-rows // world)
            bounds = [min(r * per, rows) for r in range(world + 1)]
            bounds_gpu = self._shard_q_even_bounds.get(rows)
            if bounds_gpu is None:
                bounds_gpu = torch.tensor(bounds, dtype=torch.int32, device=self.device)
                self._shard_q_even_bounds[rows] = bounds_gpu
        lo, hi = bounds[rank], bounds[rank + 1]
        q_rows = exchange.exchange_q(
            q_all,
            bounds_gpu,
            max_count=max(b - a for a, b in zip(bounds, bounds[1:])),
            count=hi - lo,
        )
        return q_rows, lo, hi

    def _forward_trtllm_shard_q(
        self,
        *,
        q_all: torch.Tensor,
        kv_cache: torch.Tensor,
        page_table_1: torch.Tensor,
        seq_lens: torch.Tensor,
        sparse_mla_top_k: int,
        sparse_mla_top_k_lens: Optional[torch.Tensor],
        bmm1_scale: float,
        metadata: DSAMetadata,
        live: int,
    ) -> torch.Tensor:
        world = self._shard_q_world
        group, rank = self._shard_q_group()
        rows, local_heads, head_dim = q_all.shape
        assert live <= rows, (live, rows)
        exchange = get_shard_q_exchange(group)
        assert exchange is not None

        q_rows, lo, hi = self._exchange_shard_q(q_all[:live], metadata, exchange, rank)
        count = hi - lo
        all_heads = local_heads * world
        if count > 0:
            kernel_heads = trtllm_padded_heads(all_heads)
            if kernel_heads != all_heads:
                padded_q = q_rows.new_empty((count, kernel_heads, head_dim))
                padded_q[:, all_heads:].zero_()
                padded_q[:, :all_heads].copy_(q_rows)
                q_rows = padded_q
            q_in = q_rows.view(count, 1, kernel_heads, head_dim)
            if self._shard_q_multi_ctas_kv_counter_buffer is None:
                self._shard_q_multi_ctas_kv_counter_buffer = (
                    make_persistent_multi_ctas_kv_counter_buffer(
                        torch.device(self.device), kernel_heads, count
                    )
                )
            counter = grow_multi_ctas_kv_counter_buffer_if_needed(
                buffer=self._shard_q_multi_ctas_kv_counter_buffer,
                device=torch.device(self.device),
                num_q_heads=kernel_heads,
                batch_size=count,
            )
            self._shard_q_multi_ctas_kv_counter_buffer = counter
            import flashinfer

            kv = kv_cache.view(-1, 1, self.physical_page_size, self.kv_cache_dim)
            out_local = flashinfer.decode.trtllm_batch_decode_with_kv_cache_mla(
                query=q_in,
                block_tables=page_table_1[lo:hi].unsqueeze(1),
                seq_lens=seq_lens[lo:hi],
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
                sparse_mla_top_k_lens=(
                    None
                    if sparse_mla_top_k_lens is None
                    else sparse_mla_top_k_lens[lo:hi]
                ),
                multi_ctas_kv_counter_buffer=counter,
            )
            out_local = out_local.view(count, kernel_heads, self.kv_lora_rank)
            if kernel_heads != all_heads:
                out_local = out_local[:, :all_heads].contiguous()
        else:
            out_local = torch.empty(
                (0, all_heads, self.kv_lora_rank),
                dtype=torch.bfloat16,
                device=q_all.device,
            )
        out = exchange.exchange_out(out_local, row0=lo, rows=live)
        if live < rows:
            out = torch.cat([out, out.new_zeros((rows - live, *out.shape[1:]))])
        return out

    def _forward_prims_ts_shard_q(
        self,
        *,
        q_all: torch.Tensor,
        kv_cache: torch.Tensor,
        indices: torch.Tensor,
        lengths: torch.Tensor,
        layer: RadixAttention,
        k_scale: float,
        metadata: DSAMetadata,
        live: int,
    ) -> torch.Tensor:
        """Full-KV prefill split by rows instead of heads: rank r of the
        head-sharded group attends its row block with all world*H heads. The
        kernel is bound by reading each row's top-k KV, which every rank
        otherwise reads in full. q_all [rows, H, 576] E4M3 with this rank's
        heads; returns [rows, H, 512]. Only the first ``live`` rows are split;
        DP / MLP-sync padding rows after them come back as zeros."""
        group, rank = self._shard_q_group()
        rows = q_all.shape[0]
        assert live <= rows, (live, rows)
        out = self._forward_prims_ts_shard_q_live(
            q_all[:live],
            kv_cache,
            indices[:live],
            lengths[:live],
            layer,
            k_scale,
            metadata,
            group,
            rank,
        )
        if live < rows:
            out = torch.cat([out, out.new_zeros((rows - live, *out.shape[1:]))])
        return out

    def _forward_prims_ts_shard_q_live(
        self,
        q_all,
        kv_cache,
        indices,
        lengths,
        layer,
        k_scale,
        metadata,
        group,
        rank,
    ) -> torch.Tensor:
        rows = q_all.shape[0]
        exchange = get_shard_q_exchange(group)
        if exchange is None:
            return self._forward_prims_ts_shard_q_nccl(
                q_all, indices, lengths, kv_cache, layer, k_scale, group, rank
            )
        q_rows, lo, hi = self._exchange_shard_q(q_all, metadata, exchange, rank)
        out, _ = self._prims_ts.forward(
            q=q_rows,
            kv_cache=kv_cache,
            indices=indices[lo:hi],
            lengths=lengths[lo:hi],
            sm_scale=layer.scaling,
            kv_scale=k_scale,
        )
        return exchange.exchange_out(out, row0=lo, rows=rows)

    def _forward_prims_ts_shard_q_nccl(
        self, q_all, indices, lengths, kv_cache, layer, k_scale, group, rank
    ) -> torch.Tensor:
        """ShardQ without symmetric memory: even row blocks by all-to-all."""
        world = self._shard_q_world
        rows = q_all.shape[0]
        per = -(-rows // world)
        q_rows = self._shard_q_scatter_nccl(q_all, group, world, per)
        start, stop = min(rank * per, rows), min((rank + 1) * per, rows)
        idx, lens = indices[start:stop], lengths[start:stop]
        if stop - start < per:
            # Padding rows select no keys: zero output, never read back.
            idx = torch.cat(
                [idx, idx.new_full((per - (stop - start), idx.shape[1]), -1)]
            )
            lens = torch.cat([lens, lens.new_zeros(per - (stop - start))])
        out, _ = self._prims_ts.forward(
            q=q_rows,
            kv_cache=kv_cache,
            indices=idx,
            lengths=lens,
            sm_scale=layer.scaling,
            kv_scale=k_scale,
        )
        return self._shard_q_gather_nccl(out, group, world, rows)

    @staticmethod
    def _shard_q_scatter_nccl(
        q_all: torch.Tensor, group, world: int, per: int
    ) -> torch.Tensor:
        """[rows, H, D] head-sharded q -> [per, world * H, D] row block, by
        all-to-all and a re-layout (no symmetric memory)."""
        rows, heads, head_dim = q_all.shape
        q_send = q_all.contiguous()
        if per * world != rows:
            q_send = torch.cat(
                [q_send, q_send.new_zeros(per * world - rows, heads, head_dim)]
            )
        # Row block s goes to rank s; block r of the result holds rank r's heads.
        q_recv = torch.empty_like(q_send)
        torch.distributed.all_to_all_single(
            q_recv.view(torch.uint8), q_send.view(torch.uint8), group=group
        )
        return swap_leading_dims(
            q_recv.view(world, per, heads, head_dim),
            q_recv.new_empty((per, world, heads, head_dim)),
        ).view(per, world * heads, head_dim)

    @staticmethod
    def _shard_q_gather_nccl(
        out: torch.Tensor, group, world: int, rows: int
    ) -> torch.Tensor:
        """[per, world * H, Dv] row block -> this rank's heads of every row."""
        per, all_heads, v_dim = out.shape
        heads = all_heads // world
        out_send = swap_leading_dims(
            out.view(per, world, heads, v_dim),
            out.new_empty((world, per, heads, v_dim)),
        )
        out_recv = torch.empty_like(out_send)
        torch.distributed.all_to_all_single(out_recv, out_send, group=group)
        return out_recv.view(per * world, heads, v_dim)[:rows]

    def _trtllm_q_fp8(
        self,
        q_nope: torch.Tensor,
        q_rope: torch.Tensor,
        num_heads: int,
        pad_heads: bool = True,
        zero_q_rope: bool = False,
    ) -> torch.Tensor:
        q_nope = q_nope.view(-1, num_heads, self.kv_lora_rank)
        q_rope = (
            None if zero_q_rope else q_rope.view(-1, num_heads, self.qk_rope_head_dim)
        )
        rows = q_nope.shape[0]
        # Prims-TS runs any head count natively; trtllm-gen needs the padding.
        target = trtllm_padded_heads(num_heads) if pad_heads else num_heads
        shape = (rows, target, self.kv_lora_rank + self.qk_rope_head_dim)
        if target == num_heads:
            out = torch.empty(shape, dtype=torch.float8_e4m3fn, device=q_nope.device)
        else:
            out = self._zero_padded_q(
                self._trtllm_q_pad_graph,
                self._trtllm_q_pad_eager,
                shape,
                torch.float8_e4m3fn,
                q_nope.device,
            )
        return concat_and_cast_q_fp8_heads(out, q_nope, q_rope)

    def _is_sm90_cp_interleave(self, forward_batch: ForwardBatch) -> bool:
        return (
            get_platform().is_cuda
            and self.device_capability == (9, 0)
            and can_dsa_prefill_cp_interleave(forward_batch)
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
        if (
            is_in_tc_piecewise_cuda_graph()
            or is_in_breakable_cuda_graph()
            or is_batch_invariant_mode_enabled()
        ):
            # Can't branch on batch-wide seq_lens_cpu in graph replay or
            # batch-invariant mode: disable dense MHA so short prompts never
            # switch between dense MHA and sparse MLA across batches.
            self.use_mha = False
        elif (
            forward_batch and forward_batch.forward_mode.is_extend_without_speculative()
        ):
            # Check if sequence meets criteria for MHA_ONE_SHOT
            assert forward_batch.seq_lens_cpu is not None
            batch_max_kv_len = forward_batch.seq_lens_cpu.max().item()
            sum_seq_lens = sum(forward_batch.seq_lens_cpu)
            device_sm = get_device_sm()

            # Requirements: a supported dense-attention device, short sequences,
            # supported dtype, and enough chunk capacity.
            self.use_mha = (
                self.supports_mha_one_shot
                and _supports_dsa_mha_one_shot(device_sm)
                and _dsa_mha_one_shot_runtime_options_supported(
                    device_sm=device_sm,
                    return_indexer_topk=get_exec().features.enable_return_indexer_topk,
                    skip_softmax_prefill_threshold_scale_factor=(
                        envs.SGLANG_SKIP_SOFTMAX_PREFILL_THRESHOLD_SCALE_FACTOR.get()
                    ),
                )
                and batch_max_kv_len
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
            if is_batch_invariant_mode_enabled():
                self.dsa_prefill_impl = "flashmla_sparse"
            elif self.dsa_kv_cache_store_fp8:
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
                or self.dsa_kv_cache_store_fp4
            )
            # flashmla_sparse_q8 always gathers KV into a contiguous fp8 buffer;
            # it is RAGGED whatever the pool dtype, since its dispatch lives there.
            # triton_sparse_mla is listed for an fp8 pool: its dispatch also
            # dequantizes inside the RAGGED branch and its kernel is bf16-only.
            and self.dsa_prefill_impl
            in ("flashmla_sparse", "flashmla_sparse_q8", "triton_sparse_mla")
            # MIXED matches EXTEND: the prefill graph runner builds metadata from
            # MIXED but replays EXTEND graphs.
            and forward_mode in (ForwardMode.EXTEND, ForwardMode.MIXED)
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
        force_unfused = (
            not self.use_fused_topk
            or (
                self.hisparse_coordinator is not None
                and (
                    forward_batch.forward_mode.is_decode_or_idle()
                    or forward_batch.forward_mode.is_target_verify()
                )
            )
            # The gathered prefix is addressed by position, not by slot.
            or self.forward_metadata.dcp_gathered_prefill
        )
        return DSAIndexerMetadata(
            indexer_page_table=self.forward_metadata.indexer_page_table,
            attn_metadata=self.forward_metadata,
            topk_transform_method=self.get_topk_transform_method(
                forward_batch.forward_mode
            ),
            topk_backend=self.dsa_topk_backend,
            paged_mqa_schedule_metadata=self.forward_metadata.paged_mqa_schedule_metadata,
            paged_mqa_ctx_lens_2d=self.forward_metadata.paged_mqa_ctx_lens_2d,
            force_unfused_topk=force_unfused,
            dcp_size=1 if self.dsa_shards_index_k else self.attn_dcp_size,
        )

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

        if is_batch_invariant_mode_enabled() and num_splits is not None:
            # Pin 1 split per request so FlashMLA decode does not vary its
            # split-KV reduction tree with batch size.
            bs = cache_seqlens.shape[0]
            num_sm_parts = flashmla_metadata.shape[0]
            num_blocks = (
                self.dsa_index_topk + self.physical_page_size - 1
            ) // self.physical_page_size
            cols = flashmla_metadata.shape[1]
            rows = [
                [bs, bs - 1, 0, num_blocks] + [0] * (cols - 4)
                for _ in range(num_sm_parts)
            ]
            active = min(bs, num_sm_parts)
            for p in range(active):
                rows[p][0] = p * bs // active
                rows[p][1] = (p + 1) * bs // active - 1
            flashmla_metadata = torch.tensor(
                rows, dtype=flashmla_metadata.dtype, device=flashmla_metadata.device
            ).reshape(num_sm_parts, cols)
            num_splits = torch.arange(
                bs + 1, dtype=num_splits.dtype, device=num_splits.device
            )

        return DSAFlashMLAMetadata(
            flashmla_metadata=flashmla_metadata,
            num_splits=num_splits,
        )


class DeepseekSparseAttnMultiStepBackend:
    # Per-step draft decode replays from precomputed GPU metadata; opt out so
    # decide_needs_cpu_seq_lens' OR over the backends stays False.
    needs_cpu_seq_lens: bool = False
    # The runner's RunnerIds, as its per-step backends carry it.
    runner_ids = None
    # The step backends alias one graph metadata object per batch size
    # (_decide_shared_step_metadata); stays False for subclasses that bypass __init__.
    _shares_step_metadata: bool = False

    def __init__(
        self,
        model_runner: ModelRunner,
        topk: int,
        speculative_num_steps: int,
        seed_dsa_topk_from_draft_extend: bool = False,
    ):
        self.runner_ids = model_runner.runner_ids
        self.topk = topk
        self.speculative_num_steps = speculative_num_steps
        self.attn_backends = []
        for i in range(self.speculative_num_steps - 1):
            self.attn_backends.append(
                DeepseekSparseAttnBackend(
                    model_runner,
                    speculative_step_id=i,
                    topk=self.topk,
                    speculative_num_steps=self.speculative_num_steps,
                    seed_dsa_topk_from_draft_extend=seed_dsa_topk_from_draft_extend,
                    is_multistep_draft=True,
                )
            )
        self._shares_step_metadata = self._decide_shared_step_metadata()

    def _decide_shared_step_metadata(self) -> bool:
        # Outside a chain draft, replay fills every step from one precomputed object.
        # KPool fusion and custom kernel metadata keep their per-step paths.
        first = self.attn_backends[0]
        return (
            len(self.attn_backends) >= 2
            and not first.draft_decode_len
            and not first.experimental_kpool_metadata_fusion
            and not any(
                backend.requires_eager_metadata for backend in self.attn_backends
            )
        )

    def _share_step_metadata(self, bs: int) -> None:
        first = self.attn_backends[0]
        metadata = first.decode_cuda_graph_metadata[bs]
        for backend in self.attn_backends[1:]:
            backend.set_dsa_prefill_impl(forward_batch=None)
            backend.decode_cuda_graph_metadata[bs] = metadata
            backend.forward_metadata = metadata

    def init_forward_metadata(self, forward_batch: ForwardBatch):
        for i in range(self.speculative_num_steps - 1):
            self.attn_backends[i].init_forward_metadata(forward_batch)

    def init_cuda_graph_state(self, max_bs: int, max_num_tokens: int):
        for i in range(self.speculative_num_steps - 1):
            self.attn_backends[i].init_cuda_graph_state(max_bs, max_num_tokens)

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
            if self._shares_step_metadata:
                self.attn_backends[0].init_forward_metadata_out_graph(
                    inner_fb, in_capture=True
                )
                self._share_step_metadata(forward_batch.batch_size)
                return
            for i in range(self.speculative_num_steps - 1):
                self.attn_backends[i].init_forward_metadata_out_graph(
                    inner_fb, in_capture=True
                )
            return

        self._init_forward_metadata_replay(forward_batch)
        if inner_fb is not None:
            for backend in self.attn_backends:
                if backend.requires_eager_metadata:
                    backend.init_kernel_metadata(inner_fb)

    @property
    def requires_eager_metadata(self) -> bool:
        return any(backend.requires_eager_metadata for backend in self.attn_backends)

    def _init_forward_metadata_replay(self, forward_batch: ForwardBatch) -> None:
        bs = forward_batch.batch_size
        # Chain steps have different KV lengths and cannot share replay metadata:
        # write each step's fused replay metadata directly into its captured
        # metadata buffers instead of precomputing temporary tensors and copying.
        if self.attn_backends[0].draft_decode_len:
            for backend in self.attn_backends:
                backend._apply_cuda_graph_metadata(
                    bs=bs,
                    req_pool_indices=forward_batch.req_pool_indices,
                    seq_lens=forward_batch.seq_lens,
                    forward_mode=ForwardMode.DECODE,
                    spec_info=None,
                )
            return

        # Precompute metadata once (shared across all backends)
        precomputed = self.attn_backends[0]._precompute_replay_metadata(
            bs=bs,
            req_pool_indices=forward_batch.req_pool_indices,
            seq_lens=forward_batch.seq_lens,
            forward_mode=ForwardMode.DECODE,
        )

        if self._shares_step_metadata:
            first = self.attn_backends[0]
            first.init_forward_metadata_replay_cuda_graph_from_precomputed(
                bs=bs, precomputed=precomputed, forward_mode=ForwardMode.DECODE
            )
            self._share_step_metadata(bs)
            return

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
        if self.speculative_num_steps > 3:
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
