from __future__ import annotations

import contextlib
import functools
import inspect
import logging
from enum import Enum
from typing import TYPE_CHECKING, Any, Dict, List, NamedTuple, Optional, Tuple, Union

import torch
from einops import rearrange
from torch import nn

from sglang.kernels.arch import current_arch
from sglang.kernels.fused_op import BaseFusedOp
from sglang.kernels.ops.attention.dsa.flashindexer_select_heads import (
    flashindexer_select_heads_fused,
    flashindexer_select_heads_unsupported_reason,
)
from sglang.kernels.ops.attention.dsa.fp8_fused_writer_hip import (
    aiter_fused_fp8_qk_write,
    aiter_fused_fp8_writer_available,
    fused_fp8_writer_geometry_supported,
    prepare_aiter_rope_caches,
)
from sglang.kernels.ops.attention.dsa.head_gate import indexer_q_quant_head_gate
from sglang.kernels.ops.attention.dsa.litetopk_prefill import (
    fp8_indexer_exact_topk,
    fp8_indexer_topk,
    halops_fp8_indexer_topk,
    is_fp8_indexer_supported,
)
from sglang.kernels.ops.attention.dsa.litetopk_prefill.fp8_indexer import (
    FP8_INDEXER_CAP,
)
from sglang.kernels.ops.attention.ssmax import ssmax_scale_head_gates
from sglang.kernels.ops.attention.topk_page_table import topk_page_table_transform_
from sglang.kernels.ops.kvcache.dsa_fused_store_index_cache import (
    can_use_dsa_fused_store,
    fused_store_index_k_cache,
)
from sglang.kernels.ops.quantization.fp8_kernel import fp8_dtype, is_fp8_fnuz
from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
from sglang.srt.compilation.compilation_config import register_split_op
from sglang.srt.configs.model_config import is_mistral_large_4
from sglang.srt.environ import envs
from sglang.srt.layers.attention.dsa.dsa_dcp import (
    dcp_all_gather_rows_,
    dcp_split_rows,
)
from sglang.srt.layers.attention.dsa.dsa_dcp_sharded import (
    dcp_gather_request_rows,
    dcp_local_topk,
)
from sglang.srt.layers.attention.dsa.dsa_indexer_metadata import (
    BaseIndexerMetadata,
    DSAIndexerMetadata,
)
from sglang.srt.layers.attention.dsa.dsa_npu_indexer import DSANPUIndexerMixin
from sglang.srt.layers.attention.dsa.dsa_prefill_cuda_graph import (
    GRAPH_WEIGHTS_PROJ_LORA_ERROR,
    _is_in_piecewise_or_breakable_cuda_graph,
    bcg_dsa_indexer_prefill_split,
    pcg_dsa_indexer_prefill_split,
)
from sglang.srt.layers.attention.dsa.dsa_topk_backend import (
    DSATopKBackend,
    TopkTransformMethod,
)
from sglang.srt.layers.attention.dsa.halops_prefill_topk import (
    halops_prefill_topk_pays_off,
    warmup_halops_prefill_topk,
)
from sglang.srt.layers.attention.dsa.paged_mqa_logits_backend import (
    DSAPagedMQALogitsBackend,
)
from sglang.srt.layers.attention.dsa.utils import (
    aiter_can_use_preshuffle_paged_mqa,
    can_dsa_prefill_cp_interleave,
    fp8_mqa_logits_bf16,
    fp8_mqa_logits_mx,
    gfx950_fused_indexer_runtime_ok,
    gfx950_model_shape_supported,
    hadamard_preserved,
    is_dsa_enable_prefill_cp,
    is_graph_dsa_split_op_surface,
    kv_balanced_row_bounds,
    resolve_fp8_mqa_logits_fn,
    resolve_fp8_paged_mqa_logits_fn,
    resolve_num_sms,
    resolve_paged_mqa_logits_metadata_fn,
    use_bf16_indexer_logits,
    use_mx_indexer_logits,
)
from sglang.srt.layers.attention.graph_variants import DSA_DENSE
from sglang.srt.layers.attention.mqa_logits_utils import (
    MQA_LOGITS_BF16_BYTES_PER_ELEM,
    MQA_LOGITS_BYTES_PER_ELEM,
    MQA_LOGITS_CAPTURE_MAX_BYTES,
    MQA_LOGITS_SCRATCH_MAX_BYTES,
    mqa_logits_aligned_rows_per_chunk,
    mqa_logits_alloc_bytes,
    mqa_logits_budget_bytes,
    mqa_logits_paged_chunk_units,
    mqa_logits_scratch_pool_ctx,
    mqa_logits_should_chunk,
    mqa_logits_static_budget_bytes,
)
from sglang.srt.layers.layernorm import LayerNorm, RMSNorm
from sglang.srt.layers.utils.common import add_prefix
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.context import (
    is_in_breakable_cuda_graph,
)
from sglang.srt.model_executor.runner_backend_utils.tc_piecewise_cuda_graph import (
    is_in_tc_piecewise_cuda_graph,
)
from sglang.srt.runtime_context import (
    get_device,
    get_exec,
    get_parallel,
    get_platform,
)
from sglang.srt.state_capturer.indexer_topk import (
    maybe_capture_indexer_topk,
)
from sglang.srt.utils import (
    ceil_align,
    is_cuda,
    is_gfx95_supported,
    is_gfx1250_supported,
    is_hip,
    is_mlu,
    is_npu,
    is_xpu,
    print_info_once,
)
from sglang.srt.utils.aiter import use_aiter, use_aiter_gfx95, use_aiter_gfx942
from sglang.srt.utils.custom_op import register_custom_op

logger = logging.getLogger(__name__)
_FUSED_FP8_WRITER_LOGGED = False

_is_cuda = is_cuda()
_is_hip = is_hip()

FLASHINDEXER_TOPK_HEADS = 8


class SampledPrefillTopk(Enum):
    """The sampled-threshold kernel a layer's ragged prefill top-k runs (SGLANG_OPT_USE_PREFILL_LITE_TOPK)."""

    LITE_TOPK = "lite_topk"
    HALOPS = "halops"


# Every per-call decline in _gfx950_fused_decode falls through to the standard
# path, which is silent by construction. Without a trace, a config that turns
# the feature off -- rows past the row cap is the easy one to hit -- looks
# identical to one where it is on, and an A/B measures two identical arms.
_FUSED_DECLINE_LOGGED: set = set()


def _decline_fused(reason: str) -> None:
    """Log the first occurrence of each distinct decline reason, then stay quiet."""
    if reason not in _FUSED_DECLINE_LOGGED:
        _FUSED_DECLINE_LOGGED.add(reason)
        logger.info("gfx950 fused DSA indexer declined this call: %s", reason)


_is_npu = is_npu()
_is_xpu = is_xpu()
_is_mlu = is_mlu()

if not _is_npu:
    from sglang.kernels.ops.attention.dsa import (
        aiter_paged_mqa_logits,
        cutedsl_paged_mqa_logits,
        deepgemm_paged_mqa_logits_native,
        deepgemm_paged_mqa_logits_split,
    )
else:
    aiter_paged_mqa_logits = None
    cutedsl_paged_mqa_logits = None
    deepgemm_paged_mqa_logits_native = None
    deepgemm_paged_mqa_logits_split = None

if _is_cuda:
    from sglang.kernels.ops.attention.dsa import pick_dsl_expand
    from sglang.kernels.ops.gemm.tiny_gemm import can_use_tiny_gemm, tiny_gemm_bf16
else:
    pick_dsl_expand = None

_use_aiter = use_aiter()
_is_fp8_fnuz = is_fp8_fnuz()
_is_gfx95_supported = is_gfx95_supported()
_use_aiter_gfx95 = use_aiter_gfx95()
_use_aiter_gfx942 = use_aiter_gfx942()
_is_gfx1250_supported = is_gfx1250_supported()
# Whether the aiter preshuffle paged-MQA path (page_size=64 + Preshuffle=True +
# KVBlockSize=64) can be used. Falls back to the legacy page_size=1 / KVBlockSize=1
# path when the gluon kernel is unavailable (Triton<3.5 and no AOT bundle).
_use_aiter_preshuffle = aiter_can_use_preshuffle_paged_mqa()
if _use_aiter and not _use_aiter_preshuffle:
    logger.warning(
        "ROCm DSA indexer: aiter preshuffle paged-MQA path is unavailable "
        "(needs Triton>=3.5.0 or AITER_ENABLE_AOT_GLUON_PA_MQA_LOGITS=1); "
        "falling back to legacy page_size=1 / KVBlockSize=1 path."
    )
# (N, K) of the merged wk_weights_proj on Blackwell (GLM-5: 128 + 32 heads, 6144).
_WK_WEIGHTS_TINY_GEMM_SHAPES = ((160, 6144),)
_WK_WEIGHTS_TINY_GEMM_MAX_M = 256


def _wk_weights_tiny_gemm_max_m(n: int, k: int) -> int:
    """Rows up to which the merged wk_weights_proj takes tiny_gemm; -1 for never."""
    if (
        not _is_cuda
        or (n, k) not in _WK_WEIGHTS_TINY_GEMM_SHAPES
        or not current_arch().is_sm_at_least(9)
    ):
        return -1
    return _WK_WEIGHTS_TINY_GEMM_MAX_M if can_use_tiny_gemm(n, k) else -1


if _is_xpu:
    from sgl_kernel import fp8_mqa_logits as sgl_fp8_mqa_logits
    from sgl_kernel import fp8_paged_mqa_logits as sgl_fp8_paged_mqa_logits

if _use_aiter:
    from aiter.ops.cache import indexer_k_quant_and_cache
if _is_gfx95_supported:
    from sglang.kernels.ops.attention.dsa_head_gate_scale import dsa_head_gate_scale

if _is_gfx95_supported or _use_aiter_gfx942:
    from sglang.srt.layers.attention.dsa import dsa_indexer_hip

from sglang.srt.layers import deep_gemm_wrapper
from sglang.srt.layers.attention.kv_shard_hooks import get_kv_shard_pool
from sglang.srt.layers.cp.base import get_cp_strategy
from sglang.srt.layers.cp.utils import cp_live_store_rows, is_cp_active
from sglang.srt.layers.dcp.layout import dsa_shards_index_k, get_dcp_lens
from sglang.srt.layers.linear import ReplicatedLinear
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.rotary_embedding import get_rope_wrapper
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_context import (
    get_attn_backend,
    get_token_to_kv_pool,
)
from sglang.srt.model_executor.runner import get_is_capture_mode
from sglang.srt.model_executor.runner_utils import capture_mode as _capture_mode_mod

if TYPE_CHECKING:
    from sglang.kernels.ops.kvcache.mla_buffer import Fp8DsMlaRows
    from sglang.srt.hardware_backend.mlu.attention.dsa_backend import (
        MLUDSAIndexerMetadata,
    )
    from sglang.srt.mem_cache.memory_pool import DSATokenToKVPool


def _is_real_capture_mode() -> bool:
    """True only during real graph capture, not BCG eager replay breaks."""
    return _capture_mode_mod.is_capture_mode or (
        (_is_cuda or _is_hip)
        and torch.cuda.is_available()
        and torch.cuda.is_current_stream_capturing()
    )


DUAL_STREAM_TOKEN_THRESHOLD = 1024 if _is_cuda else 0
# decode rows up to which the merged [wk | weights_proj] GEMM uses tiny_gemm
# (cuBLAS beyond: same at 32 rows, faster at 48+ on B300)
_MERGED_K_GATE_MAX_M = 16


class _IndexerTpSplit(NamedTuple):
    group: Any  # attn-TP GroupCoordinator
    row_lo: int
    row_hi: int
    rows_per_rank: List[int]
    gather: bool = True  # False: rows stay local (backend ShardQ)


if _is_cuda or _is_hip:
    # Plain-torch graph helpers: usable wherever the split-op surface is.
    from sglang.srt.layers.attention.dsa.head_gate import (
        logits_head_gate_graph,
        scale_head_gate_graph,
    )

if _is_cuda:
    from sglang.kernels.ops.attention.dsa.indexer_k import (
        fused_k_indexer_norm_rope,
        fused_k_indexer_norm_rope_store,
        fused_k_indexer_norm_store,
    )
    from sglang.kernels.ops.attention.dsa.indexer_q import (
        fused_q_indexer_rope_first_quant,
    )

    @register_custom_op(mutates_args=["topk_indices"])
    @register_split_op()
    def broadcast_indexer_topk_from_rank0_(topk_indices: torch.Tensor) -> None:
        _broadcast_indexer_topk_from_rank0_impl(topk_indices)


if _is_mlu:
    import torch_mlu_ops


def _broadcast_indexer_topk_from_rank0_impl(topk_indices: torch.Tensor) -> None:
    group = get_parallel().attn_tp_group
    if group.world_size == 1:
        return

    # PyNCCL is faster under capture; the process-group broadcast also captures correctly.
    pynccl_comm = group.get_available_pynccl_comm()
    if (
        topk_indices.device.type == "cuda"
        and torch.cuda.is_current_stream_capturing()
        and pynccl_comm is not None
    ):
        with pynccl_comm.change_state(enable=True):
            pynccl_comm.broadcast(topk_indices, src=0)
    else:
        group.broadcast(topk_indices, src=0)


def _broadcast_indexer_topk_from_rank0(
    topk_indices: Optional[torch.Tensor],
) -> Optional[torch.Tensor]:
    # Sync only the finalized indexer output. Internal topk_transform calls can
    # be chunked differently across ranks, which would make collectives diverge.
    if topk_indices is None or not envs.SGLANG_DSA_TOPK_BROADCAST.get():
        return topk_indices

    if is_in_tc_piecewise_cuda_graph():
        broadcast_indexer_topk_from_rank0_(topk_indices)
    else:
        _broadcast_indexer_topk_from_rank0_impl(topk_indices)
    return topk_indices


def _skips_eager_idle(forward_batch: ForwardBatch) -> bool:
    """Whether the indexer returns all-invalid rows without running: an eager
    IDLE forward (a DP-attention rank padded with no requests) has no valid
    page-table rows or lengths to score. On ROCm the paged top-k v2 kernel
    faulted on them in the idle NextN draft forward under DP2 x DCP2."""
    return (
        (_is_cuda or _is_hip)
        and forward_batch.forward_mode.is_idle()
        and not get_is_capture_mode()
    )


def _make_eager_idle_topk_result(
    x: torch.Tensor, index_topk: int, return_indices: bool
) -> Optional[torch.Tensor]:
    if not return_indices:
        return None
    return torch.full(
        (x.shape[0], index_topk),
        -1,
        dtype=torch.int32,
        device=x.device,
    )


def _index_k_write_targets(pool, layer_id: int, loc: torch.Tensor):
    """(index-K buffer, token slots, selected token rows or None) to write."""
    shard_pool = get_kv_shard_pool(pool)
    if shard_pool is None:
        return ((pool.get_index_k_with_scale_buffer(layer_id=layer_id), loc, None),)
    return shard_pool.index_key_cache.write_targets(layer_id, loc)


# TODO(kpham-sgl): shard index-K under DCP by default (dsa_shards_index_k() always on) and remove this switch.
def _index_k_dcp() -> Tuple[int, int]:
    if not dsa_shards_index_k():
        return 1, 0
    parallel = get_parallel()
    return parallel.attn_dcp_size, parallel.attn_dcp_rank


def rotate_activation(x: torch.Tensor) -> torch.Tensor:
    if _is_hip:
        from fast_hadamard_transform import hadamard_transform
    elif _is_xpu:
        from sgl_kernel import hadamard_transform
    elif _is_mlu:
        pool = get_token_to_kv_pool()
        full_pool = getattr(pool, "full_kv_pool", pool)
        return x @ full_pool.indexer_hadamard_matrix
    else:
        from sglang.kernels.ops.quantization.hadamard import hadamard_transform

    hidden_size = x.size(-1)
    assert (hidden_size & (hidden_size - 1)) == 0, (
        "Hidden size must be a power of 2 for Hadamard transform."
    )
    return hadamard_transform(x, scale=hidden_size**-0.5)


def _record_stream(stream: torch.cuda.Stream, *tensors: Optional[torch.Tensor]) -> None:
    # Pin cross-stream tensors whose Python ref can drop before the consuming
    # stream finishes, preventing caching-allocator aliasing across streams.
    for tensor in tensors:
        if tensor is not None and tensor.is_cuda:
            tensor.record_stream(stream)


@functools.lru_cache(maxsize=8)
def _fused_k_supports_pow2_scale(fn) -> bool:
    if fn is None:
        return False
    return "pow2_scale" in inspect.signature(fn).parameters


class Indexer(DSANPUIndexerMixin, BaseFusedOp):
    _MQA_LOGITS_BYTES_PER_ELEM = MQA_LOGITS_BYTES_PER_ELEM
    # Index-K bytes per token: 128 FP8 values and one FP32 scale.
    _HEAD_DIM_WITH_SF = 132
    # The index-K format, as HALOps names it.
    _INDEX_K_DTYPE = "fp8"
    # ROCm (AITER) parts, set by dsa_indexer_hip.init_indexer_hip
    _hist_topk = None
    fp4_index_k = False
    rocm_nope_prologue = None
    # gfx950 prefill top-k without the logits matrix (filter_topk_usable)
    _filter_topk = False
    # One measured budget per device for the process lifetime.
    _mqa_logits_budget_bytes: Dict[int, int] = {}

    def _use_mx_indexer_logits(self) -> bool:
        fn = globals().get("fused_k_indexer_norm_rope_store")
        return (
            not self.skip_rope
            and self.scale_fmt == "ue8m0"
            and _fused_k_supports_pow2_scale(fn)
            and use_mx_indexer_logits()
        )

    def __init__(
        self,
        hidden_size: int,
        index_n_heads: int,
        index_head_dim: int,
        rope_head_dim: int,
        index_topk: int,
        q_lora_rank: int,
        max_position_embeddings: int,
        rope_theta: float,
        layer_id: int,
        scale_fmt: Optional[str],
        block_size: int = 128,
        rope_scaling: Optional[Dict[str, Any]] = None,
        is_neox_style: bool = True,
        prefix: str = "",
        quant_config: Optional[QuantizationConfig] = None,
        alt_stream: Optional[torch.cuda.Stream] = None,
        config=None,
        enable_flashindexer: bool = False,
    ):
        super().__init__()
        index_rope_dim = getattr(config, "index_rope_dim", None)
        if index_rope_dim is not None:
            rope_head_dim = index_rope_dim
        indexer_nope_flags = getattr(config, "indexer_nope_layer_flags", None)
        # Off SM100, Mistral Large 4 swaps an identity rope into these layers instead.
        if (
            indexer_nope_flags is not None
            and indexer_nope_flags[layer_id]
            and get_platform().is_sm100
        ):
            rope_head_dim = 0
            # Unrounded FP32 Q scale, matching the NoPE fused K store kernel.
            scale_fmt = None
        self.skip_rope = rope_head_dim == 0
        self.apply_hadamard = getattr(config, "index_apply_hadamard", True)
        self.bf16_head_gate = getattr(config, "index_bf16_head_gate", False)
        k_norm_eps = getattr(config, "index_k_norm_eps", None)
        self.hidden_size = hidden_size
        self.n_heads = index_n_heads
        self.head_dim = index_head_dim
        self.rope_head_dim = rope_head_dim
        self.index_topk = index_topk
        self.q_lora_rank = q_lora_rank
        self.layer_id = layer_id
        self.is_neox_style = is_neox_style
        self.block_size = block_size
        self.scale_fmt = scale_fmt
        # MRoPE has one position per T/H/W axis instead of one per token; the
        # fused kernels read it from a per-token table (_fused_rope_args).
        uses_mrope = bool(rope_scaling and "mrope_section" in rope_scaling)
        self.fused_indexer_hadamard = self.apply_hadamard and (
            is_neox_style or uses_mrope
        )
        self.use_dsa_indexer_fusion = self._can_use_dsa_indexer_fusion(
            config, is_neox_style
        )
        index_k_uses_rmsnorm = (
            config is not None
            and getattr(config, "index_k_norm_type", "layer") == "rms"
        )
        self.use_aiter_fused_fp8_writer = (
            _is_hip
            and _use_aiter
            and not self.skip_rope
            and not index_k_uses_rmsnorm
            and not uses_mrope
            and fused_fp8_writer_geometry_supported(
                self.head_dim, self.rope_head_dim, self.block_size
            )
            and aiter_fused_fp8_writer_available()
        )
        self.alt_stream = alt_stream
        self.dsa_enable_prefill_cp = is_dsa_enable_prefill_cp()
        if _is_cuda:
            self.sm_count = resolve_num_sms()
            self.half_device_sm_count = ceil_align(self.sm_count // 2, 8)
            pp_size = get_parallel().pp_size
            self.logits_with_pp_recv = (
                pp_size > 1 and not get_parallel().pp_group.is_last_rank
            )
        else:
            self.logits_with_pp_recv = False

        self.wq_b = ReplicatedLinear(
            self.q_lora_rank,
            self.n_heads * self.head_dim,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("wq_b", prefix),
        )

        if self.use_dsa_indexer_fusion:
            self._init_wk_weights_proj(prefix)
        else:
            self.wk = ReplicatedLinear(
                self.hidden_size,
                self.head_dim,
                bias=False,
                quant_config=(
                    None
                    if getattr(config, "index_wk_unquantized", False)
                    else quant_config
                ),
                prefix=add_prefix("wk", prefix),
            )
            self.weights_proj = ReplicatedLinear(
                self.hidden_size,
                self.n_heads,
                bias=False,
                params_dtype=(
                    torch.float32
                    if _is_npu
                    and config is not None
                    and config.architectures[0]
                    in ("LongcatFlashForCausalLM", "LongcatFlashForCausalLMNextN")
                    else torch.bfloat16
                ),
                prefix=add_prefix("weights_proj", prefix),
            )
        k_norm_eps_kwargs = {} if k_norm_eps is None else {"eps": k_norm_eps}
        if index_k_uses_rmsnorm:
            self.k_norm = RMSNorm(self.head_dim, **k_norm_eps_kwargs)
        else:
            k_norm_cls = LayerNorm
            if _is_gfx95_supported and getattr(config, "index_k_norm_fp32", False):
                # Kimi-K3.1's fp32 index k_norm runs in one launch on gfx950
                k_norm_cls = dsa_indexer_hip.Fp32LayerNormHip
            self.k_norm = k_norm_cls(
                self.head_dim,
                dtype=(
                    torch.float32
                    if self.use_aiter_fused_fp8_writer
                    or getattr(config, "index_k_norm_fp32", False)
                    else (torch.bfloat16 if _use_aiter or _is_mlu else torch.float32)
                ),
                **k_norm_eps_kwargs,
            )
        self.rotary_emb = (
            None
            if self.skip_rope
            else get_rope_wrapper(
                rope_head_dim,
                rotary_dim=rope_head_dim,
                max_position=max_position_embeddings,
                base=rope_theta,  # type: ignore
                rope_scaling=rope_scaling,
                is_neox_style=is_neox_style,
                device=get_device().device,
            )
        )
        if self.use_aiter_fused_fp8_writer and not (
            hasattr(self.rotary_emb, "cos_cache")
            and hasattr(self.rotary_emb, "sin_cache")
        ):
            self.use_aiter_fused_fp8_writer = False
            self.k_norm = LayerNorm(self.head_dim, dtype=torch.bfloat16)
        if self.use_aiter_fused_fp8_writer:
            self._fused_fp8_rope_cache_key = None
            self._fused_fp8_cos_cache = None
            self._fused_fp8_sin_cache = None
        self.softmax_scale = self.head_dim**-0.5
        self.ssmax_scaling_s: Optional[nn.Parameter] = None
        self.ssmax_scaling_b: Optional[nn.Parameter] = None
        self.q_input_norm: Optional[nn.Module] = None
        self._q_input_norm_fp8_fusable: Optional[bool] = None
        if config is not None and getattr(config, "indexer_ssmax_scaling", False):
            if not self.use_dsa_indexer_fusion:
                raise NotImplementedError(
                    "Indexer SSMax scaling is only implemented for the fused CUDA "
                    "DSA indexer (unset SGLANG_DISABLE_DSA_INDEXER_FUSION)."
                )
            self.ssmax_scaling_s = nn.Parameter(
                torch.empty(self.n_heads, dtype=torch.float32), requires_grad=False
            )
            self.ssmax_scaling_b = nn.Parameter(
                torch.empty(self.n_heads, dtype=torch.float32), requires_grad=False
            )
        # FlashIndexer's head-selection gate; _init_flashindexer_gate() builds both.
        self.linear_gate: Optional[nn.Linear] = None
        self.flashindexer_bias: Optional[nn.Parameter] = None
        # [wk | weights_proj] rows for the merged GEMM
        self._wk_gate_weight: Optional[torch.Tensor] = None
        self.num_init_tokens = self.num_local_tokens = 0
        # Prefill extends with at least this many rows split the indexer (logits and
        # top-k) across the attention-TP ranks; None never splits.
        self.tp_split_min_rows: Optional[int] = None
        if config is not None:
            self.num_init_tokens = getattr(config, "index_init_tokens", 0)
            self.num_local_tokens = getattr(config, "index_local_tokens", 0)
        if enable_flashindexer:
            self._init_flashindexer_gate()
        self.sampled_prefill_topk = self._choose_sampled_prefill_topk(config)
        self.use_exact_fused_indexer_topk = self._choose_exact_fused_indexer_topk()
        if dsa_shards_index_k() and (self.num_init_tokens or self.num_local_tokens):
            raise ValueError(
                "DSA with --dcp-size > 1 does not support index_init_tokens / "
                "index_local_tokens."
            )

        self.paged_mqa_logits_backend = DSAPagedMQALogitsBackend.resolve(
            get_exec().kernel.dsa_paged_mqa_logits_backend
        )

        # gfx950 fused decode indexer. All three conditions below must hold; the
        # runtime half is dsa/utils.gfx950_fused_indexer_runtime_ok.
        gfx950_shape_ok = gfx950_model_shape_supported(
            head_dim=self.head_dim,
            rope_head_dim=self.rope_head_dim,
            n_heads=self.n_heads,
            index_topk=self.index_topk,
            q_lora_rank=self.q_lora_rank,
            hidden_size=self.hidden_size,
            quant_block=self.block_size,
            scale_fmt=self.scale_fmt,
            is_neox_style=is_neox_style,
            k_norm=self.k_norm,
            num_init_tokens=self.num_init_tokens,
            num_local_tokens=self.num_local_tokens,
        )
        # Node 2 takes bf16 head weights, so weights_proj must be bf16. wq_b and
        # wk must be both bf16 (merged into the fused GEMV) or both block-FP8
        # (their own GEMMs run); Gfx950FusedIndexer._constants and run() handle
        # no mix of the two. Resolve every module defensively:
        # use_dsa_indexer_fusion builds wk_weights_proj and leaves wk/weights_proj
        # undefined, and a quantised checkpoint may name its parameter something
        # other than `weight`, so neither the modules nor their `.weight` can be
        # assumed to exist.
        wk_w = getattr(getattr(self, "wk", None), "weight", None)
        wp_w = getattr(getattr(self, "weights_proj", None), "weight", None)
        wq_b_w = getattr(getattr(self, "wq_b", None), "weight", None)
        gfx950_weights_ok = (
            wk_w is not None
            and wp_w is not None
            and wq_b_w is not None
            and wp_w.dtype == torch.bfloat16
            and wk_w.dtype == wq_b_w.dtype
            and wk_w.dtype in (torch.bfloat16, fp8_dtype)
        )
        if gfx950_shape_ok and not gfx950_weights_ok:
            logger.info(
                "gfx950 fused DSA indexer disabled: needs bf16 weights_proj and "
                "wk/wq_b both bf16 or both fp8, got wk=%s weights_proj=%s wq_b=%s",
                getattr(wk_w, "dtype", None),
                getattr(wp_w, "dtype", None),
                getattr(wq_b_w, "dtype", None),
            )
        # Order matters: gfx950_fused_indexer_runtime_ok() ends by JIT-building
        # four HIP extensions, so it goes last. Evaluated first it would compile
        # them on every gfx950 server -- minutes, serialised across TP ranks on
        # torch's build lock -- for models the shape gate then rejects anyway.
        self.use_gfx950_fused_indexer = (
            not self.use_dsa_indexer_fusion
            # MRoPE reaches the fused qk kernel as per-token cos/sin rows
            # (_gfx950_fused_decode), exact for any T / H / W positions.
            and (
                not uses_mrope
                or hasattr(self.rotary_emb, "cos_sin_rows_and_indices")
            )
            and gfx950_shape_ok
            and gfx950_weights_ok
            and gfx950_fused_indexer_runtime_ok()
        )
        self._gfx950_fused = None
        if (
            # Only when asked for by name: unset, this path is a default.
            get_exec().kernel.enable_dsa_fused_indexer is True
            and not self.use_gfx950_fused_indexer
        ):
            logger.info(
                "gfx950 fused DSA indexer not used on this layer: "
                "dsa_indexer_fusion=%s shape_supported=%s weights_supported=%s",
                self.use_dsa_indexer_fusion,
                gfx950_shape_ok,
                gfx950_weights_ok,
            )
        if self.use_gfx950_fused_indexer:
            # The fused kernels write Hadamard-rotated index-K, and prefill must
            # write the same format; the AITER fused FP8 writer skips the rotation.
            self.use_aiter_fused_fp8_writer = False
            self.k_norm = LayerNorm(self.head_dim, dtype=torch.bfloat16)
            # Off rather than fatal: without the fused path both phases share a format.
            self.use_gfx950_fused_indexer = hadamard_preserved(self)
        if self.use_gfx950_fused_indexer:
            from sglang.srt.layers.attention.dsa.gfx950_fused_indexer import (
                Gfx950FusedIndexer,
                prealloc_workspace,
            )

            self._gfx950_fused = Gfx950FusedIndexer(self)
            self._derived_weight_cache_error = (
                "Online weight updates are not supported while the gfx950 fused "
                "DSA indexer is enabled: it keeps one-time copies of k_norm (and "
                "of [wk ; weights_proj] on bf16 checkpoints). Restart with "
                "--no-enable-dsa-fused-indexer to allow online updates."
            )

            # Take the workspace here, while weights load, so calculate_pool_sizes still
            # sees the real free memory. Deferring it left the pools sized against memory
            # that was about to be taken.
            _PAGE_SLACK = 4  # pages of headroom over the derived width
            max_positions = getattr(config, "max_position_embeddings", 0) or 0
            from sglang.srt.mem_cache.allocation_sizing import (
                get_req_to_token_row_width,
            )

            if max_positions:
                req_to_token_row_width = get_req_to_token_row_width(max_positions)
                prealloc_workspace(
                    device=torch.device("cuda", torch.cuda.current_device()),
                    max_cols=(-(-req_to_token_row_width // 64) + _PAGE_SLACK) * 64,
                    fp8_dtype=fp8_dtype,
                )

        # ROCm folds wk and weights_proj into one wk_weights_proj GEMM feeding the
        # AITER fused writer, which drops the Hadamard (indexer scores are
        # invariant to it). The gfx950 fused indexer reads wk and weights_proj
        # separately and needs the Hadamard kept, so merge them only once that
        # gate has declined this layer, which leaves the writer on.
        if (
            _is_hip
            and not envs.SGLANG_DISABLE_DSA_INDEXER_FUSION.get()
            and not is_neox_style
            and self.use_aiter_fused_fp8_writer
        ):
            self.use_dsa_indexer_fusion = True
            del self.wk, self.weights_proj
            self._init_wk_weights_proj(prefix)

        if _use_aiter_gfx95:
            dsa_indexer_hip.init_indexer_hip(self, config)

        # After the gfx950 fused indexer's gate, which may turn the writer off.
        global _FUSED_FP8_WRITER_LOGGED
        if self.use_aiter_fused_fp8_writer and not _FUSED_FP8_WRITER_LOGGED:
            logger.info("Enabled AITER fused FP8 DSA indexer writer")
            _FUSED_FP8_WRITER_LOGGED = True

    def _choose_sampled_prefill_topk(
        self, config: Optional[Any] = None
    ) -> Optional[SampledPrefillTopk]:
        """None keeps dense logits + top-k."""
        if envs.SGLANG_OPT_USE_PREFILL_LITE_TOPK.is_set():
            use_prefill_lite_topk = envs.SGLANG_OPT_USE_PREFILL_LITE_TOPK.get()
        else:
            # FlashInfer and torch top-k keep their determinism and tie-break settings.
            use_prefill_lite_topk = (
                config is not None
                and is_mistral_large_4(config)
                and DSATopKBackend(get_exec().kernel.dsa_topk_backend).is_sgl_kernel()
            )
        if not (
            use_prefill_lite_topk
            and envs.SGLANG_DSA_FUSE_TOPK.get()
            and self.num_init_tokens == 0
            and self.num_local_tokens == 0
        ):
            return None
        num_heads = (
            self.n_heads if self.linear_gate is None else FLASHINDEXER_TOPK_HEADS
        )
        if (
            self._INDEX_K_DTYPE == "fp8"
            and is_fp8_indexer_supported()
            and num_heads in (32, 64)
            and self.index_topk in (512, 1024, 2048)
        ):
            return SampledPrefillTopk.LITE_TOPK
        if _is_cuda and warmup_halops_prefill_topk(
            qkv_dtype=self._INDEX_K_DTYPE,
            num_heads=num_heads,
            head_dim=self.head_dim,
            topk=self.index_topk,
            num_sms=self.sm_count,
        ):
            return SampledPrefillTopk.HALOPS
        return None

    def _choose_exact_fused_indexer_topk(self) -> bool:
        """Exact fused FP8 indexer top-k only supports 32 or 64 active query heads."""
        num_heads = (
            self.n_heads if self.linear_gate is None else FLASHINDEXER_TOPK_HEADS
        )
        return (
            envs.SGLANG_OPT_USE_EXACT_FUSED_INDEXER_TOPK.get()
            and envs.SGLANG_DSA_FUSE_TOPK.get()
            and self._INDEX_K_DTYPE == "fp8"
            and not self.fp4_index_k
            and is_fp8_indexer_supported()
            and num_heads in (32, 64)
            and self.index_topk in (512, 1024, 2048)
            and self.num_init_tokens == 0
            and self.num_local_tokens == 0
        )

    def _should_use_exact_fused_indexer_topk(
        self,
        *,
        num_heads: int,
        max_seq_len: int,
        mx_logits: bool,
        metadata: BaseIndexerMetadata,
    ) -> bool:
        return (
            self.use_exact_fused_indexer_topk
            and not self.fp4_index_k
            and num_heads in (32, 64)
            and not use_bf16_indexer_logits()
            and max_seq_len >= (393216 if mx_logits else 196608)
            and isinstance(metadata, DSAIndexerMetadata)
            and not metadata.force_unfused_topk
            and not _is_real_capture_mode()
        )

    def _init_flashindexer_gate(self) -> None:
        """The checkpoint supplies linear_gate.weight and flashindexer_bias."""
        reason = flashindexer_select_heads_unsupported_reason(
            self.n_heads, self.hidden_size, FLASHINDEXER_TOPK_HEADS
        )
        if reason is not None:
            raise ValueError(f"FlashIndexer {reason}.")
        self.linear_gate = nn.Linear(
            self.hidden_size, self.n_heads, bias=False, dtype=torch.bfloat16
        )
        self.flashindexer_bias = nn.Parameter(
            torch.zeros(self.n_heads, dtype=torch.float32), requires_grad=False
        )

    def _can_use_dsa_indexer_fusion(self, config, is_neox_style: bool) -> bool:
        allow_per_layer_nope = (
            get_platform().is_sm100
            and not is_neox_style
            and getattr(config, "indexer_nope_layer_flags", None) is not None
        )
        return (
            _is_cuda
            and not envs.SGLANG_DISABLE_DSA_INDEXER_FUSION.get()
            and (not is_neox_style or getattr(config, "index_fused_neox_rope", False))
            and (not self.skip_rope or allow_per_layer_nope)
        )

    def _init_wk_weights_proj(self, prefix: str) -> None:
        self.wk_weights_proj = ReplicatedLinear(
            self.hidden_size,
            self.head_dim + self.n_heads,
            bias=False,
            params_dtype=torch.bfloat16,
            prefix=add_prefix("wk_weights_proj", prefix),
        )
        self.wk_weights_tiny_gemm_max_m = _wk_weights_tiny_gemm_max_m(
            self.head_dim + self.n_heads, self.hidden_size
        )

    @contextlib.contextmanager
    def _with_real_sm_count(self):
        # When pipeline parallelism is enabled, each PP rank initiates a recv operation after the _pp_launch_batch
        # request to receive the PP proxy tensor or output from the previous stage, occupying one SM resource.
        # Model execution runs in parallel with the recv operation, so the SMs available to the indexer must be reduced
        # by 1. Currently, the last rank starts the send result + recv request only after waiting for execution results.
        if self.logits_with_pp_recv:
            pp_recv_sm_count = 1
            with deep_gemm_wrapper.configure_deep_gemm_num_sms(
                self.sm_count - pp_recv_sm_count
            ):
                yield
        else:
            yield

    @property
    def _indexer_cos_sin_cache(self) -> torch.Tensor:
        return self.rotary_emb.cos_sin_cache

    def _supports_fused_rope(self, positions: torch.Tensor) -> bool:
        return (
            self.skip_rope
            or positions.ndim == 1
            or hasattr(self.rotary_emb, "cos_sin_rows_and_indices")
        )

    def _fused_rope_args(
        self, positions: torch.Tensor
    ) -> Tuple[Optional[torch.Tensor], torch.Tensor]:
        """``(cos_sin_cache, positions)`` for the fused kernels, which take one
        position per token. MRoPE ``[3, tokens]`` positions become ``arange(tokens)``
        into a ``[tokens, rope_dim]`` table; graph split-op aliases do not share
        the backing position buffer's version counter."""
        if self.skip_rope:
            return None, positions
        if positions.ndim == 1:
            return self._indexer_cos_sin_cache, positions
        key = None
        if (
            not positions.is_inference()
            and not _is_in_piecewise_or_breakable_cuda_graph()
        ):
            capturing = positions.is_cuda and torch.cuda.is_current_stream_capturing()
            key = (id(self.rotary_emb), positions._version, capturing)
            cached = getattr(positions, "_dsa_indexer_rope_rows", None)
            if cached is not None and cached[0] == key:
                return cached[1], cached[2]
        rows, pos_indices = self.rotary_emb.cos_sin_rows_and_indices(positions)
        if key is not None:
            positions._dsa_indexer_rope_rows = (key, rows, pos_indices)
        return rows, pos_indices

    def prepare_merged_k_gate(self) -> None:
        # Post-load, before graph capture: the bf16-head-gate decode reads x once
        # through [wk | weights_proj], whose weights become views of it.
        if self.rocm_nope_prologue is not None:
            self.rocm_nope_prologue.merge_k_gate(self)
            return
        if not (
            _is_cuda
            and self.bf16_head_gate
            and self.skip_rope
            and not self.use_dsa_indexer_fusion
            and self.wk.weight.dtype == torch.bfloat16
            and self.weights_proj.weight.dtype == torch.bfloat16
        ):
            return
        from sglang.kernels.ops.gemm.tiny_gemm import can_use_tiny_gemm

        n, k = self.head_dim + self.n_heads, self.wk.weight.shape[1]
        if not can_use_tiny_gemm(n, k):
            return
        merged = torch.cat([self.wk.weight.data, self.weights_proj.weight.data])
        self.wk.weight.data = merged[: self.head_dim]
        self.weights_proj.weight.data = merged[self.head_dim :]
        self._wk_gate_weight = merged

    def _project_head_gates(
        self, x: Union[torch.Tensor, Tuple[torch.Tensor, ...]]
    ) -> torch.Tensor:
        # aiter (ROCm gfx95): extract the passthrough bf16 tensor from the
        # 3-tuple (fp8, scale, bf16) produced by fused_rms_fp8_group_quant,
        # avoiding an expensive FP8-to-bf16 dequantization.
        if _use_aiter and _is_gfx95_supported and isinstance(x, tuple) and len(x) == 3:
            x = x[2]
        if _is_cuda:
            if self.bf16_head_gate:
                return torch.mm(x, self.weights_proj.weight.t())
            return torch.mm(x, self.weights_proj.weight.t(), out_dtype=torch.float32)

        weights, _ = self.weights_proj(x)
        if _is_hip:
            # Return bf16; multiplying with q_scale promotes back to fp32.
            return weights
        return weights.float()

    def _project_and_scale_head_gates(
        self, x: Union[torch.Tensor, Tuple[torch.Tensor, ...]]
    ):
        if _is_mlu:
            # Keep BF16 indexer head-gate preparation eager and scale in FP32.
            return self._project_head_gates(x) * self.n_heads**-0.5
        if self.bf16_head_gate:
            return self._bf16_head_gate(x)
        if is_batch_invariant_mode_enabled():
            # Eager: avoid torch.compile lowering aten::mm.dtype past the
            # batch-invariant dispatcher back to batch-variant cuBLAS.
            return self._project_head_gates(x) * (self.n_heads**-0.5)
        return self._project_and_scale_head_gates_fp32(x)

    def _get_logits_head_gate(
        self, x: Union[torch.Tensor, Tuple[torch.Tensor, ...]], q_scale: torch.Tensor
    ):
        if self.bf16_head_gate:
            return self._apply_q_scale_and_softmax_scale(
                self._bf16_head_gate(x), q_scale
            )
        if is_batch_invariant_mode_enabled():
            # Eager: avoid torch.compile lowering aten::mm.dtype past the
            # batch-invariant dispatcher back to batch-variant cuBLAS.
            weights = self._project_head_gates(x) * (self.n_heads**-0.5)
            return weights.unsqueeze(-1) * q_scale * self.softmax_scale
        if _is_gfx95_supported:
            return self._get_logits_head_gate_fp32_hip(x, q_scale)
        return self._get_logits_head_gate_fp32(x, q_scale)

    def _get_logits_head_gate_fp32_hip(
        self, x: Union[torch.Tensor, Tuple[torch.Tensor, ...]], q_scale: torch.Tensor
    ):
        # Eager, three same-dtype elementwise kernels. The compiled variant guards
        # on the layer instance and falls back to eager past the recompile limit,
        # where the bf16 x fp32 broadcast takes the slow cast-on-load kernel
        # (~22 us a layer on gfx950). Scaling in fp32 matches the CUDA rounding.
        gate = self._project_head_gates(x)
        if _is_gfx95_supported:
            out = dsa_head_gate_scale(
                gate, q_scale, self.n_heads**-0.5 * self.softmax_scale
            )
            if out is not None:
                return out
        weights = gate.float().unsqueeze(-1)
        return (weights * q_scale).mul_(self.n_heads**-0.5 * self.softmax_scale)

    def _bf16_head_gate(self, x: torch.Tensor) -> torch.Tensor:
        # Eager: torch.compile may drop the intermediate bf16 rounding.
        weights = self._project_head_gates(x)
        assert weights.dtype == torch.bfloat16
        return (weights * self.n_heads**-0.5).float()

    @torch.compile(dynamic=True)
    def _project_and_scale_head_gates_fp32(
        self, x: Union[torch.Tensor, Tuple[torch.Tensor, ...]]
    ):
        weights = self._project_head_gates(x)
        weights = weights * self.n_heads**-0.5
        return weights

    @torch.compile(dynamic=True)
    def _get_logits_head_gate_fp32(
        self, x: Union[torch.Tensor, Tuple[torch.Tensor, ...]], q_scale: torch.Tensor
    ):
        weights = self._project_head_gates(x)
        weights = weights * self.n_heads**-0.5
        weights = weights.unsqueeze(-1) * q_scale * self.softmax_scale
        return weights

    @torch.compile(dynamic=True)
    def _apply_q_scale_and_softmax_scale(
        self, weights: torch.Tensor, q_scale: torch.Tensor
    ):
        return weights.unsqueeze(-1) * q_scale * self.softmax_scale

    @torch.compile(dynamic=True)
    def _scale_head_gates(self, weights_raw: torch.Tensor, q_scale: torch.Tensor):
        weights = weights_raw * self.n_heads**-0.5
        return weights.unsqueeze(-1) * q_scale * self.softmax_scale

    def _wk_weights_gemm(self, x: torch.Tensor) -> torch.Tensor:
        # tiny_gemm picks SIMT or MMA by row count, so batch-invariant mode (enabled
        # after load) keeps the projection's own GEMM.
        if (
            0 < x.shape[0] <= self.wk_weights_tiny_gemm_max_m
            and not is_batch_invariant_mode_enabled()
        ):
            return tiny_gemm_bf16(x, self.wk_weights_proj.weight)
        return self.wk_weights_proj(x)[0]

    def _apply_ssmax_to_head_gates(
        self,
        weights_raw: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        *,
        inplace: bool = False,
    ) -> torch.Tensor:
        # SSMax scales each query head by log(pos + 1) * s + b. The factor must be
        # positive (checked at load): relu(c * q.k) = c * relu(q.k) moves it onto the gate.
        if self.ssmax_scaling_s is None:
            return weights_raw
        log1p_pos = forward_batch.get_ssmax_log1p_positions(positions)
        if (
            weights_raw.is_cuda
            and weights_raw.stride(-1) == 1
            and not torch.compiler.is_compiling()
        ):
            return ssmax_scale_head_gates(
                weights_raw,
                log1p_pos,
                self.ssmax_scaling_s,
                self.ssmax_scaling_b,
                inplace=inplace,
            )
        factor = log1p_pos.unsqueeze(-1) * self.ssmax_scaling_s + self.ssmax_scaling_b
        return (weights_raw.to(torch.float32) * factor).to(weights_raw.dtype)

    def _norm_q_lora(self, q_lora: torch.Tensor) -> torch.Tensor:
        return q_lora if self.q_input_norm is None else self.q_input_norm(q_lora)

    def _is_q_input_norm_fp8_fusable(self) -> bool:
        if self._q_input_norm_fp8_fusable is not None:
            return self._q_input_norm_fp8_fusable
        fusable = False
        if (
            self.q_input_norm is not None
            and _is_cuda
            and deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0
        ):
            from functools import partial

            from sglang.srt.layers.layernorm import LayerNorm
            from sglang.srt.layers.quantization.fp8 import Fp8LinearMethod
            from sglang.srt.layers.quantization.fp8_utils import (
                _deepgemm_block_fp8_supported,
                deepgemm_w8a8_block_fp8_linear_with_fallback,
            )

            method = self.wq_b.quant_method
            if (
                isinstance(self.q_input_norm, LayerNorm)
                and type(method) is Fp8LinearMethod
                and method.weight_block_size == [128, 128]
                and method.quant_config.activation_scheme == "dynamic"
                and not (
                    method.use_marlin or method.use_mxfp8 or method.block_fp8_as_mxfp8
                )
                and self.wq_b.bias is None
                and self.wq_b.weight_scale_inv is not None
            ):
                backend = method.w8a8_block_fp8_linear
                if isinstance(backend, partial):
                    backend = backend.func
                fusable = (
                    backend is deepgemm_w8a8_block_fp8_linear_with_fallback
                    and _deepgemm_block_fp8_supported(
                        self.wq_b.weight.shape, method.weight_block_size, torch.bfloat16
                    )
                )
        self._q_input_norm_fp8_fusable = fusable
        return fusable

    def _can_fuse_q_input_norm_fp8(self, q_lora: torch.Tensor) -> bool:
        return (
            self._is_q_input_norm_fp8_fusable()
            and q_lora.ndim == 2
            and q_lora.dtype == torch.bfloat16
            and q_lora.is_cuda
            and q_lora.shape[1] % 128 == 0
            and not torch.compiler.is_compiling()
        )

    def _project_q(
        self, q_lora: torch.Tensor, *, num_tokens: Optional[int] = None
    ) -> torch.Tensor:
        # num_tokens slices before the input norm when there is one, else after wq_b.
        if num_tokens is not None and self.q_input_norm is not None:
            return self._project_q(q_lora[:num_tokens])
        if self._can_fuse_q_input_norm_fp8(q_lora):
            from sglang.kernels.ops.quantization.layernorm_fp8_quant import (
                fused_layernorm_fp8_quant_ue8m0,
            )
            from sglang.srt.layers.quantization.fp8_utils import (
                deepgemm_w8a8_block_fp8_linear_with_fallback,
            )

            norm = self.q_input_norm
            q_fp8, x_scale = fused_layernorm_fp8_quant_ue8m0(
                q_lora,
                norm.weight if norm.elementwise_affine else None,
                norm.bias if norm.use_bias else None,
                norm.variance_epsilon,
            )
            return deepgemm_w8a8_block_fp8_linear_with_fallback(
                q_fp8,
                self.wq_b.weight,
                [128, 128],
                self.wq_b.weight_scale_inv,
                input_scale=x_scale,
            )
        q = self.wq_b(self._norm_q_lora(q_lora))[0]
        return q if num_tokens is None else q[:num_tokens]

    def _fused_k_weights(
        self, x: Union[torch.Tensor, Tuple[torch.Tensor, ...]]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # [key | head gate] output of a merged wk / weights_proj GEMM
        if self.use_dsa_indexer_fusion:
            # wk_weights_proj is a bf16 GEMM: take the bf16 passthrough of aiter's
            # (fp8, scale, bf16) activation tuple.
            if isinstance(x, tuple) and len(x) == 3:
                x = x[2]
            kw = self._wk_weights_gemm(x)
        else:
            from sglang.kernels.ops.gemm.tiny_gemm import tiny_gemm_bf16

            if (
                not is_batch_invariant_mode_enabled()
                and x.shape[0] <= _MERGED_K_GATE_MAX_M
            ):
                kw = tiny_gemm_bf16(x, self._wk_gate_weight)
            else:
                kw = torch.mm(x, self._wk_gate_weight.t())
        return kw.split([self.head_dim, self.n_heads], dim=-1)

    def _aiter_fused_fp8_active(self, forward_batch: ForwardBatch) -> bool:
        if not self.use_aiter_fused_fp8_writer:
            return False
        if is_cp_active(forward_batch) or forward_batch.attn_cp_metadata is not None:
            return False
        # Layer-split needs a no-write fused mode for non-owners; fall back.
        return not hasattr(get_token_to_kv_pool(), "_is_layer_owned")

    def _aiter_fused_fp8_rope_caches(
        self, device: torch.device, dtype: torch.dtype
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        key = (str(device), dtype)
        if self._fused_fp8_rope_cache_key != key:
            self._fused_fp8_cos_cache, self._fused_fp8_sin_cache = (
                prepare_aiter_rope_caches(
                    self.rotary_emb.cos_cache,
                    self.rotary_emb.sin_cache,
                    device=device,
                    dtype=dtype,
                )
            )
            self._fused_fp8_rope_cache_key = key
        return self._fused_fp8_cos_cache, self._fused_fp8_sin_cache

    def _aiter_fused_fp8_prepare_and_store(
        self,
        x: Union[torch.Tensor, Tuple[torch.Tensor, ...]],
        q_lora: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        layer_id: int,
        *,
        num_tokens: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        query, _ = self.wq_b(q_lora)
        query = query.view(-1, self.n_heads, self.head_dim)
        if self.use_dsa_indexer_fusion:
            key, weights_raw = self._fused_k_weights(x)
        else:
            key, _ = self.wk(x)
            weights_raw = self._project_head_gates(x)

        out_cache_loc = forward_batch.out_cache_loc
        if num_tokens is not None:
            query = query[:num_tokens]
            key = key[:num_tokens]
            weights_raw = weights_raw[:num_tokens]
            positions = positions[:num_tokens]
            out_cache_loc = out_cache_loc[:num_tokens]
        if out_cache_loc.dtype != torch.int64:
            out_cache_loc = out_cache_loc.to(torch.int64)
        if not out_cache_loc.is_contiguous():
            out_cache_loc = out_cache_loc.contiguous()

        pool = get_token_to_kv_pool()
        if hasattr(pool, "invalidate_index_buffer_for_layer"):
            pool.invalidate_index_buffer_for_layer(layer_id)
        kv_cache = (
            pool.get_index_k_with_scale_buffer(layer_id=layer_id)
            .view(-1, pool.index_page_size, self.head_dim + 4)
            .view(fp8_dtype)
        )

        q_fp8 = torch.empty_like(query, dtype=fp8_dtype)
        weights = torch.empty_like(weights_raw, dtype=torch.float32)
        cos_cache, sin_cache = self._aiter_fused_fp8_rope_caches(
            query.device, query.dtype
        )
        aiter_fused_fp8_qk_write(
            query,
            q_fp8,
            weights_raw,
            weights,
            key,
            kv_cache,
            out_cache_loc,
            self.k_norm.weight,
            self.k_norm.bias,
            positions,
            cos_cache,
            sin_cache,
            self.k_norm.variance_epsilon,
            self.block_size,
            self.scale_fmt,
            self.softmax_scale * self.n_heads**-0.5,
            preshuffle=_use_aiter_preshuffle,
            is_neox=self.is_neox_style,
            # Padded graph rows still need Q/gate; only K write is skipped.
            compute_all_q_rope=True,
        )
        return q_fp8, weights.unsqueeze(-1)

    def _maybe_rotate(self, x: torch.Tensor) -> torch.Tensor:
        # Match the fused writers decode reads back: V3.2's omit Hadamard,
        # NeoX keeps it.
        if (
            self.use_aiter_fused_fp8_writer
            or not self.apply_hadamard
            or (self.use_dsa_indexer_fusion and not self.fused_indexer_hadamard)
        ):
            return x
        return rotate_activation(x)

    def _gfx950_fused_decode(
        self,
        x,
        q_lora: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        layer_id: int,
        metadata: Optional[BaseIndexerMetadata],
        in_graph: bool,
    ) -> Optional[torch.Tensor]:
        """Per-call half of the gate plus the four launches. Returns the (rows,
        index_topk) physical-slot tensor, or None to mean this call is not served
        here -- forward_cuda then continues into the standard path unchanged."""
        from sglang.srt.layers.attention.dsa.gfx950_fused_indexer import (
            CACHE_TOK_STRIDE,
            MAX_ROWS,
            PAGE_SIZE,
        )
        from sglang.srt.mem_cache.dsa_cache_layer_split import (
            LayerSplitDSATokenToKVPool,
        )

        if metadata is None or in_graph:
            return None
        # draft-extend-v2 rows are an extend chunk, not one query per row.
        if not (
            forward_batch.forward_mode.is_decode_or_idle()
            or forward_batch.forward_mode.is_target_verify()
        ):
            return None
        # These kernels emit physical page_size=1 slots, which is what the caller
        # wants only while the fused top-k transform is in play. When the topk is
        # forced unfused -- SGLANG_DSA_FUSE_TOPK=0, hisparse on decode, or a PD
        # seed without local-slot remap -- the attention backend transforms the
        # indexer's output itself and therefore expects logical positions, so
        # handing it slots would index the page table with slot ids and corrupt
        # the gather with no error anywhere.
        if metadata.force_unfused_topk:
            _decline_fused("the top-k transform is forced unfused")
            return None
        # CP gathers K outside the kernel, which this path writes itself.
        if forward_batch.attn_cp_metadata is not None:
            _decline_fused("context parallelism gathers K outside the kernel")
            return None
        # bf16 hidden states, or the (fp8, scale, bf16) tuple of the gfx95 fused
        # RMSNorm + quant; run() hands each GEMM the form it takes.
        x_bf16 = x[2] if isinstance(x, tuple) and len(x) == 3 else x
        if not isinstance(x_bf16, torch.Tensor) or x_bf16.dtype != torch.bfloat16:
            _decline_fused("hidden states carry no bf16 copy")
            return None
        # LoRA owns base+delta; the weights this path consumes are base only --
        # wk/weights_proj pre-merged into one bf16 tensor and wq_b taken straight
        # from the module. All three are LoRA-targetable (lora/utils.py maps
        # indexer.wq_b alongside indexer.wk and indexer.weights_proj), so an
        # adapter on any of them has to fall through to the standard path.
        if any(
            getattr(getattr(self, name, None), "set_lora", False)
            for name in ("weights_proj", "wk", "wq_b")
        ):
            _decline_fused("a LoRA adapter owns wk / weights_proj / wq_b")
            return None

        pool = get_token_to_kv_pool()
        if pool.index_page_size != PAGE_SIZE:
            _decline_fused(f"pool page_size is {pool.index_page_size}, not {PAGE_SIZE}")
            return None
        # DSA cache layer split: the standard path stores index-K per layer, and the
        # fused path addresses the same buffer directly.
        if isinstance(pool, LayerSplitDSATokenToKVPool):
            # Ordering, not ownership, is what rules this out. The read buffer is
            # materialised before state.run() writes this step's K, and for a
            # split pool materialising it *is* the owner broadcast (invalidate()
            # clears remote_layer_id, so get_broadcastable_buffer copies straight
            # away). The current token would therefore be missing from the very
            # logits that rank it. The standard path stores first and reads
            # after; matching that here means splitting run() in two, so decline
            # instead -- this combination is untested for this path anyway.
            _decline_fused("the DSA cache layer-split pool needs store-then-read")
            return None

        rows = x_bf16.shape[0]
        if not (1 <= rows <= MAX_ROWS):
            _decline_fused(f"row count is outside [1, {MAX_ROWS}]")
            return None
        # Per-token lengths; decode aliases this to the per-request tensor.
        seqlens = metadata.get_seqlens_expanded()
        page_table_64 = metadata.get_page_table_64()
        if seqlens.shape[0] != rows:
            return None
        if page_table_64 is None or page_table_64.shape[0] == 0:
            return None
        if not page_table_64.is_contiguous() or page_table_64.dtype != torch.int32:
            return None
        rope_rows = None
        if positions.ndim == 2:
            # MRoPE: one fp32 [cos | sin] row per token from its T / H / W
            # positions, indexed by arange(tokens) (built once per forward).
            rope_rows, positions = self._fused_rope_args(positions)
            if rope_rows is None or rope_rows.shape[-1] != 2 * (
                self.rope_head_dim // 2
            ):
                return None
        out_cache_loc = forward_batch.out_cache_loc
        if (
            out_cache_loc.dtype != torch.int64
            or positions.dtype != torch.int64
            or out_cache_loc.shape[0] < rows
            or positions.shape[0] < rows
            or not out_cache_loc.is_contiguous()
            or not positions.is_contiguous()
        ):
            return None

        state = self._gfx950_fused
        if not state.ensure_workspace(
            device=x_bf16.device,
            max_cols=page_table_64.shape[1] * PAGE_SIZE,
            fp8_dtype=fp8_dtype,
        ):
            return None

        # Draft rows share their request's table; broadcast into the
        # preallocated buffer, since no allocation is legal under capture.
        n_pt, blocks = page_table_64.shape
        if n_pt < rows:
            if rows % n_pt or rows * blocks > state.workspace.page_table.numel():
                return None
            dst = state.workspace.page_table[: rows * blocks].view(rows, blocks)
            dst.view(n_pt, rows // n_pt, blocks).copy_(page_table_64.unsqueeze(1))
            page_table_64 = dst
        else:
            page_table_64 = page_table_64[:rows]

        if hasattr(pool, "invalidate_index_buffer_for_layer"):
            pool.invalidate_index_buffer_for_layer(layer_id)
        # The owned/read buffer split the standard path uses.
        kv_write = pool.get_index_k_with_scale_buffer(layer_id=layer_id).view(fp8_dtype)
        kv_read = self._get_index_k_read_buffer(pool, layer_id).view(fp8_dtype)
        return state.run(
            x=x,
            q_lora=q_lora,
            positions=positions[:rows],
            out_cache_loc=out_cache_loc[:rows],
            kv_cache=kv_write.view(-1, PAGE_SIZE, CACHE_TOK_STRIDE),
            kv_cache_read=kv_read,
            seqlens_int32=seqlens,
            row_ends_int32=seqlens,
            page_table_64=page_table_64,
            rows=rows,
            rope_rows=rope_rows,
        )

    def _should_skip_logits_computation(self, forward_batch: ForwardBatch) -> bool:
        # topk_transform selects every valid page slot when kv_len <= index_topk;
        # logits are unnecessary in that case.
        fb = forward_batch

        # Prefill/extend.
        if fb.forward_mode.is_extend_without_speculative():
            if fb.seq_lens_cpu is None or fb.seq_lens_cpu.numel() == 0:
                return False
            return int(fb.seq_lens_cpu.max().item()) <= self.index_topk

        # Decode/idle.
        if fb.forward_mode.is_decode_or_idle():
            if dsa_shards_index_k():
                # the sharded indexer's global top-k handles short rows itself
                return False
            if get_is_capture_mode():
                # Graph replay freezes this branch; use the capture variant,
                # not capture-time sequence lengths.
                from sglang.srt.model_executor.runner_utils.capture_mode import (
                    get_capture_attention_variant,
                )

                # No variant means the full indexer path for any context length.
                return get_capture_attention_variant() == DSA_DENSE
            # Eager k-only decode skip is validated on ROCm only.
            if not _is_hip:
                return False
            if fb.seq_lens_cpu is not None and fb.seq_lens_cpu.numel() > 0:
                batch_max_kv_len = int(fb.seq_lens_cpu.max().item())
            elif fb.seq_lens is not None and fb.seq_lens.numel() > 0:
                batch_max_kv_len = int(fb.seq_lens.max().item())
            else:
                return False
            return batch_max_kv_len <= self.index_topk

        return False

    def _get_q_k_bf16(
        self,
        q_lora: torch.Tensor,
        x: torch.Tensor,
        positions: torch.Tensor,
        enable_dual_stream: bool,
        forward_batch: ForwardBatch,
    ):
        # fused_rms_fp8_group_quant with output_unquantized_inp1=True produces a
        # (fp8, scale, bf16) 3-tuple; extract the bf16 for the unquantized wk layer.
        if isinstance(x, tuple):
            if len(x) >= 3:
                x = x[2]
            else:
                raise ValueError(
                    f"_get_q_k_bf16 received a {len(x)}-tuple; expected a plain tensor "
                    "or a 3-tuple (fp8, scale, bf16) from fused_rms_fp8_group_quant."
                )
        weights_raw = None
        if enable_dual_stream:
            current_stream = torch.cuda.current_stream()
            self.alt_stream.wait_stream(current_stream)

            with deep_gemm_wrapper.configure_deep_gemm_num_sms(
                self.half_device_sm_count
            ):
                query = self._project_q(q_lora)
                query = rearrange(query, "l (h d) -> l h d", d=self.head_dim)
                q_rope, _ = torch.split(
                    query,
                    [self.rope_head_dim, self.head_dim - self.rope_head_dim],
                    dim=-1,
                )
            with torch.cuda.stream(self.alt_stream):
                if self.use_dsa_indexer_fusion:
                    key, weights_raw = self._fused_k_weights(x)
                else:
                    key, _ = self.wk(x)
                key = self.k_norm(key)

                k_rope, _ = torch.split(
                    key,
                    [self.rope_head_dim, self.head_dim - self.rope_head_dim],
                    dim=-1,
                )

            _record_stream(current_stream, key, weights_raw)
            current_stream.wait_stream(self.alt_stream)
        else:
            query = self._project_q(q_lora)
            query = rearrange(query, "l (h d) -> l h d", d=self.head_dim)
            q_rope, _ = torch.split(
                query, [self.rope_head_dim, self.head_dim - self.rope_head_dim], dim=-1
            )
            if self.use_dsa_indexer_fusion:
                key, weights_raw = self._fused_k_weights(x)
            else:
                key, _ = self.wk(x)
            key = self.k_norm(key)
            k_rope, _ = torch.split(
                key, [self.rope_head_dim, self.head_dim - self.rope_head_dim], dim=-1
            )

        if not self.skip_rope:
            q_rope, k_rope = self.rotary_emb(positions, q_rope, k_rope)

            self._update_rope_guarded(query[..., : self.rope_head_dim], q_rope)
            self._update_rope_guarded(key[..., : self.rope_head_dim], k_rope)
        if weights_raw is not None:
            weights_raw = self._apply_ssmax_to_head_gates(
                weights_raw, positions, forward_batch
            )

        if enable_dual_stream:
            current_stream = torch.cuda.current_stream()
            self.alt_stream.wait_stream(current_stream)
            query = self._maybe_rotate(query)

            with torch.cuda.stream(self.alt_stream):
                key = self._maybe_rotate(key)
            _record_stream(current_stream, key)
            current_stream.wait_stream(self.alt_stream)
        elif self.alt_stream is not None and is_cp_active(forward_batch):
            key = self._maybe_rotate(key)
            current_stream = torch.cuda.current_stream()
            self.alt_stream.wait_stream(current_stream)
            _record_stream(self.alt_stream, key)
            query = self._maybe_rotate(query)

            # Gather the full key on alt_stream so the CP all-gather overlaps
            # with the query rotate above on the current stream.
            with torch.cuda.stream(self.alt_stream):
                key = get_cp_strategy().materialize_full_indexer_k_cache(
                    key, forward_batch
                )
            _record_stream(current_stream, key)
            current_stream.wait_stream(self.alt_stream)
            return query, key, weights_raw
        else:
            query = self._maybe_rotate(query)
            key = self._maybe_rotate(key)

        # allgather+rerrange
        if is_cp_active(forward_batch):
            key = get_cp_strategy().materialize_full_indexer_k_cache(key, forward_batch)
        return query, key, weights_raw

    def _get_k_bf16(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
    ):
        # fused_rms_fp8_group_quant with output_unquantized_inp1=True produces a
        # (fp8, scale, bf16) 3-tuple; extract the bf16 for the unquantized wk layer.
        if isinstance(x, tuple):
            if len(x) >= 3:
                x = x[2]
            else:
                raise ValueError(
                    f"_get_k_bf16 received a {len(x)}-tuple; expected a plain tensor "
                    "or a 3-tuple (fp8, scale, bf16) from fused_rms_fp8_group_quant."
                )
        if self.use_dsa_indexer_fusion:
            key, _ = self._fused_k_weights(x)
        else:
            key, _ = self.wk(x)
        key = self.k_norm(key)
        if not self.skip_rope:
            k_rope, _ = torch.split(
                key, [self.rope_head_dim, self.head_dim - self.rope_head_dim], dim=-1
            )

            # Rotary may update both inputs in place, so the K-only path must
            # not alias its dummy query with the key.
            if _is_cuda or _is_hip or _is_xpu or _is_mlu:
                dummy_q_rope = torch.empty_like(k_rope)
            else:
                dummy_q_rope = k_rope
            _, k_rope = self.rotary_emb(positions, dummy_q_rope, k_rope)
            self._update_rope_guarded(key[..., : self.rope_head_dim], k_rope)
        key = self._maybe_rotate(key)

        return key

    def _fused_k_prepare_and_store(
        self,
        key_raw: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        layer_id: int,
        act_quant,
        out_cache_loc: Optional[torch.Tensor] = None,
        *,
        cos_sin_cache: Optional[torch.Tensor],
    ) -> None:
        if out_cache_loc is None:
            out_cache_loc = forward_batch.out_cache_loc
        if self.skip_rope and not self.use_dsa_indexer_fusion:
            self._store_index_k_cache(
                forward_batch=forward_batch,
                layer_id=layer_id,
                key=self.k_norm(key_raw),
                act_quant=act_quant,
                out_cache_loc=out_cache_loc,
            )
            return
        pool = get_token_to_kv_pool()
        page_size = pool.index_page_size
        if hasattr(pool, "invalidate_index_buffer_for_layer"):
            pool.invalidate_index_buffer_for_layer(layer_id)
        if hasattr(pool, "_is_layer_owned") and not pool._is_layer_owned(layer_id):
            return
        if self.skip_rope:
            if (
                _is_cuda
                and not self.fp4_index_k
                and out_cache_loc is not None
                and not dsa_shards_index_k()
                and can_use_dsa_fused_store(
                    key_raw.dtype, out_cache_loc.dtype, page_size
                )
            ):
                for buf, loc, rows in _index_k_write_targets(
                    pool, layer_id, out_cache_loc
                ):
                    fused_k_indexer_norm_store(
                        key_raw if rows is None else key_raw.index_select(0, rows),
                        buf,
                        loc,
                        self.k_norm.weight,
                        self.k_norm.bias,
                        self.k_norm.variance_epsilon,
                        page_size,
                        hadamard=self.apply_hadamard and self.fused_indexer_hadamard,
                    )
                return
            self._store_index_k_cache(
                forward_batch=forward_batch,
                layer_id=layer_id,
                key=self.k_norm(key_raw),
                act_quant=act_quant,
                out_cache_loc=out_cache_loc,
            )
            return
        if (
            not _is_fp8_fnuz
            and out_cache_loc is not None
            and not dsa_shards_index_k()
            and can_use_dsa_fused_store(torch.bfloat16, out_cache_loc.dtype, page_size)
        ):
            pow2_kwargs = (
                {"pow2_scale": Indexer._use_mx_indexer_logits(self)}
                if _fused_k_supports_pow2_scale(fused_k_indexer_norm_rope_store)
                else {}
            )
            for buf, loc, rows in _index_k_write_targets(pool, layer_id, out_cache_loc):
                fused_k_indexer_norm_rope_store(
                    key_raw if rows is None else key_raw.index_select(0, rows),
                    buf,
                    loc,
                    self.k_norm.weight,
                    self.k_norm.bias,
                    self.k_norm.variance_epsilon,
                    cos_sin_cache,
                    positions if rows is None else positions.index_select(0, rows),
                    page_size,
                    hadamard=self.fused_indexer_hadamard,
                    neox_style=self.is_neox_style,
                    **pow2_kwargs,
                )
            return

        # Fallback: separate K kernel + store kernel.
        key = fused_k_indexer_norm_rope(
            key_raw,
            self.k_norm.weight,
            self.k_norm.bias,
            self.k_norm.variance_epsilon,
            cos_sin_cache,
            positions,
            hadamard=self.fused_indexer_hadamard,
            neox_style=self.is_neox_style,
        )
        self._store_index_k_cache(
            forward_batch=forward_batch,
            layer_id=layer_id,
            key=key,
            act_quant=act_quant,
            out_cache_loc=out_cache_loc,
        )

    def _quantize_query(
        self, query: torch.Tensor, act_quant
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return act_quant(query, self.block_size, self.scale_fmt)

    def _fused_q_prepare_and_store(
        self,
        x: torch.Tensor,
        q_lora: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        layer_id: int,
        act_quant,
        *,
        num_tokens: Optional[int] = None,
        enable_dual_stream: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # num_tokens (graph split-op contract) slices q/k/positions/out_cache_loc
        # to the unpadded count; the returned q_fp8/weights are sliced to match.
        cos_sin_cache, positions = self._fused_rope_args(positions)
        out_cache_loc = forward_batch.out_cache_loc
        if num_tokens is not None:
            positions = positions[:num_tokens]
            out_cache_loc = out_cache_loc[:num_tokens]

        fuse_ssmax_in_q = (
            self.skip_rope and self.ssmax_scaling_s is not None and not self.fp4_index_k
        )
        if self.alt_stream is None or not enable_dual_stream:
            key, weights_raw = self._fused_k_weights(x)
            if num_tokens is not None:
                key = key[:num_tokens]
                weights_raw = weights_raw[:num_tokens]
            if not fuse_ssmax_in_q:
                weights_raw = self._apply_ssmax_to_head_gates(
                    weights_raw, positions, forward_batch, inplace=True
                )
            self._fused_k_prepare_and_store(
                key,
                positions,
                forward_batch,
                layer_id,
                act_quant,
                out_cache_loc=out_cache_loc,
                cos_sin_cache=cos_sin_cache,
            )
            q = self._project_q(q_lora, num_tokens=num_tokens).view(
                -1, self.n_heads, self.head_dim
            )
            return self._fused_q_quant(
                q, weights_raw, positions, forward_batch, cos_sin_cache=cos_sin_cache
            )

        # Two overlap stages: wq_b GEMM (current) || wk_weights_proj GEMM (alt),
        # then fused Q kernel (current) || fused K kernel + cache store (alt).
        # Keeping q on current_stream avoids pinning the large q buffer in CUDA
        # graph pools via record_stream; only the small merged K/gate storage
        # crosses to current_stream via weights_raw.
        current_stream = torch.cuda.current_stream()
        self.alt_stream.wait_stream(current_stream)

        q = self._project_q(q_lora, num_tokens=num_tokens).view(
            -1, self.n_heads, self.head_dim
        )

        # Issued after the main GEMM so the join stays on the main lane at graph replay.
        with torch.cuda.stream(self.alt_stream):
            key, weights_raw = self._fused_k_weights(x)
            if num_tokens is not None:
                key = key[:num_tokens]
                weights_raw = weights_raw[:num_tokens]
        _record_stream(current_stream, weights_raw)

        current_stream.wait_stream(self.alt_stream)
        if not fuse_ssmax_in_q:
            weights_raw = self._apply_ssmax_to_head_gates(
                weights_raw, positions, forward_batch, inplace=True
            )
            if self.ssmax_scaling_s is not None:
                self.alt_stream.wait_stream(current_stream)
        q_fp8, weights = self._fused_q_quant(
            q, weights_raw, positions, forward_batch, cos_sin_cache=cos_sin_cache
        )
        with torch.cuda.stream(self.alt_stream):
            self._fused_k_prepare_and_store(
                key,
                positions,
                forward_batch,
                layer_id,
                act_quant,
                out_cache_loc=out_cache_loc,
                cos_sin_cache=cos_sin_cache,
            )

        current_stream.wait_stream(self.alt_stream)
        return q_fp8, weights

    def _fused_q_quant(
        self,
        q: torch.Tensor,
        weights_raw: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        *,
        cos_sin_cache: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.skip_rope:
            ssmax_log1p_pos = (
                None
                if self.ssmax_scaling_s is None
                else forward_batch.get_ssmax_log1p_positions(positions)
            )
            return indexer_q_quant_head_gate(
                q.contiguous(),
                weights_raw,
                self.softmax_scale,
                self.scale_fmt,
                bf16_head_gate=self.bf16_head_gate,
                ssmax_log1p_pos=ssmax_log1p_pos,
                ssmax_s=self.ssmax_scaling_s,
                ssmax_b=self.ssmax_scaling_b,
            )
        return fused_q_indexer_rope_first_quant(
            q.contiguous(),
            weights_raw,
            self.softmax_scale * self.n_heads**-0.5,
            cos_sin_cache,
            positions,
            hadamard=self.fused_indexer_hadamard,
            neox_style=self.is_neox_style,
        )

    @staticmethod
    def _update_rope_guarded(dst: torch.Tensor, src: torch.Tensor) -> None:
        # On AMD with in-place RoPE kernels, self-aliasing can occur;
        # skip write-back when src/dst tensors point to a single memory.
        # data_ptr() is not comparable inside torch.compile, so skip the guard there.
        if not torch.compiler.is_compiling() and src.data_ptr() == dst.data_ptr():
            return
        dst.copy_(src)

    @staticmethod
    def _get_index_k_read_buffer(pool, layer_id: int) -> torch.Tensor:
        # Read path: prefer the owner-broadcast scratch buffer under DSA cache
        # layer split; fall back to the owned buffer for plain pools. Stores go
        # through get_index_k_with_scale_buffer() (owned buffer) instead.
        if hasattr(pool, "get_broadcastable_index_k_with_scale_buffer"):
            return pool.get_broadcastable_index_k_with_scale_buffer(layer_id)
        return pool.get_index_k_with_scale_buffer(layer_id=layer_id)

    @staticmethod
    def _pad_heads_for_deep_gemm(q_fp8, weights):
        """Pad q and weights to 32 heads when num_heads < 32,
        so that block_q = 128/num_heads doesn't exceed seq_len_alignment(4).
        SM100 runs FlashIndexer's 8 selected heads natively, so they stay unpadded."""
        num_heads = q_fp8.shape[1]
        if num_heads >= 32 or (
            num_heads == FLASHINDEXER_TOPK_HEADS and get_platform().is_sm100
        ):
            return q_fp8, weights, num_heads
        target_heads = 32
        q_fp8 = torch.nn.functional.pad(q_fp8, (0, 0, 0, target_heads - num_heads))
        weights = torch.nn.functional.pad(weights, (0, target_heads - num_heads))
        return q_fp8, weights, num_heads

    def _paged_mqa_logits(
        self,
        q_fp8: torch.Tensor,
        kv_cache_fp8: torch.Tensor,
        weights: torch.Tensor,
        context_lens: torch.Tensor,
        block_table: torch.Tensor,
        schedule_metadata: torch.Tensor,
        max_len: int,
        clean_logits: bool = False,
    ) -> torch.Tensor:
        return resolve_fp8_paged_mqa_logits_fn()(
            q_fp8,
            kv_cache_fp8,
            weights,
            context_lens,
            block_table,
            schedule_metadata,
            max_len,
            clean_logits=clean_logits,
        )

    def _mqa_logits(
        self,
        q_fp8: torch.Tensor,
        kv_fp8: Tuple[torch.Tensor, Optional[torch.Tensor]],
        weights: torch.Tensor,
        ks: torch.Tensor,
        ke: torch.Tensor,
        *,
        alloc_ctx=None,
    ) -> torch.Tensor:
        q_padded, w_padded, _ = self._pad_heads_for_deep_gemm(q_fp8, weights)
        if Indexer._use_mx_indexer_logits(self):
            return fp8_mqa_logits_mx(
                q_padded, kv_fp8, w_padded, ks, ke, alloc_ctx=alloc_ctx
            )
        if use_bf16_indexer_logits():
            return fp8_mqa_logits_bf16(
                q_padded, kv_fp8, w_padded, ks, ke, alloc_ctx=alloc_ctx
            )
        fn = resolve_fp8_mqa_logits_fn()
        use_ctx = alloc_ctx is not None and fn.__name__ != "_fp8_mqa_logits_torch"
        with alloc_ctx if use_ctx else contextlib.nullcontext():
            return fn(
                q_padded,
                kv_fp8,
                w_padded,
                ks,
                ke,
                clean_logits=False,
            )

    def _mask_init_and_local_tokens(
        self,
        logits: torch.Tensor,
        lengths: torch.Tensor,
        row_starts: Optional[torch.Tensor] = None,
    ):
        if self.num_init_tokens == 0 and self.num_local_tokens == 0:
            return logits
        if row_starts is None:
            row_starts = lengths.new_zeros(lengths.shape[0])
        num_init_tokens = self.num_init_tokens
        num_local_tokens = self.num_local_tokens
        if num_init_tokens > 0:
            init_idxs = (
                torch.arange(
                    num_init_tokens, dtype=lengths.dtype, device=lengths.device
                )[None, :]
                + row_starts[:, None]
            )
            init_idxs.clamp_max_(logits.shape[-1] - 1)
            logits.scatter_(dim=1, index=init_idxs, value=float("inf"))
        if num_local_tokens > 0:
            local_idxs = (
                lengths[:, None]
                - 1
                + row_starts[:, None]
                - torch.arange(
                    num_local_tokens, dtype=lengths.dtype, device=lengths.device
                )[None, :]
            )
            local_idxs.clamp_min_(0)
            logits.scatter_(dim=1, index=local_idxs, value=float("inf"))
        return logits

    def _get_topk_paged(
        self,
        forward_batch: ForwardBatch,
        layer_id: int,
        q_fp8: torch.Tensor,
        weights: torch.Tensor,
        metadata: BaseIndexerMetadata,
    ) -> torch.Tensor:
        if TYPE_CHECKING:
            assert isinstance(get_token_to_kv_pool(), DSATokenToKVPool)
        if self.fp4_index_k:
            return dsa_indexer_hip.fp4_topk_paged(
                self, forward_batch, layer_id, q_fp8, weights, metadata
            )

        page_size = get_token_to_kv_pool().index_page_size
        # NOTE(dark): blocksize = 64 is hardcoded in deep_gemm
        if _is_hip:
            if _use_aiter_preshuffle:
                assert page_size % 16 == 0, (
                    f"HIP preshuffle requires page_size to be a multiple of 16, got {page_size}"
                )
            else:
                assert page_size == 1, (
                    f"HIP legacy DSA path requires page_size == 1, got {page_size}"
                )
        elif _is_xpu:
            assert page_size in (
                64,
                128,
            ), f"XPU DSA only supports page_size 64 or 128, got {page_size}"
        elif _is_mlu:
            assert page_size in (1, 16, 32, 64, 128)
        else:
            assert page_size == 64, "only support page size 64"
        # NOTE(dark): this support extend/decode/decode+graph
        if _is_hip and not _use_aiter_preshuffle:
            block_tables = metadata.get_page_table_1()
        else:
            block_tables = metadata.get_page_table_64()

        max_seq_len = block_tables.shape[1] * page_size
        assert len(weights.shape) == 3
        weights = weights.squeeze(2)
        if _is_mlu and q_fp8.shape[0] == 0:
            return torch.empty(
                (0, self.index_topk), dtype=torch.int32, device=q_fp8.device
            )

        kv_cache_fp8 = self._get_index_k_read_buffer(get_token_to_kv_pool(), layer_id)

        blocksize = page_size
        if (
            forward_batch.forward_mode.is_target_verify()
            or forward_batch.forward_mode.is_draft_extend_v2()
        ):
            seqlens_32 = metadata.get_seqlens_expanded()
        else:
            seqlens_32 = metadata.get_seqlens_int32()
        # Reuse pre-computed schedule metadata if available (from init_forward_metadata),
        # otherwise fall back to computing it here.
        schedule_metadata = getattr(metadata, "paged_mqa_schedule_metadata", None)
        assert len(q_fp8.shape) == 3
        # attn_tp_size > 1 or MAX_LEN padding mode can leave padding in the
        # hidden states; q_offset is the real (unpadded) q length.
        q_offset = sum(metadata.get_dsa_extend_len_cpu())
        if _is_mlu and q_offset == 0:
            return torch.full(
                (q_fp8.shape[0], self.index_topk),
                -1,
                dtype=torch.int32,
                device=q_fp8.device,
            )

        B = metadata.get_seqlens_int32().shape[0]
        next_n = q_offset // B if B > 0 else 0
        dcp_size, _ = _index_k_dcp()
        assert (
            dcp_size == 1
            or forward_batch.forward_mode.is_decode_or_idle()
            or forward_batch.forward_mode.is_target_verify()
        ), "DSA DCP runs the paged top-k in decode and target verify only"
        use_cute_dsl = (
            self.paged_mqa_logits_backend.is_cutedsl()
            and not forward_batch.forward_mode.is_draft_extend_v2()
            and dcp_size == 1
        )
        dsl_expand_factor, dsl_atom = 1, 1
        if (
            use_cute_dsl
            and forward_batch.forward_mode.is_target_verify()
            and next_n >= 2
        ):
            assert pick_dsl_expand is not None, "CuTe DSL paged MQA is CUDA-only."
            dsl_expand_factor, dsl_atom = pick_dsl_expand(
                next_n,
                batch_size=B,
                max_ctx=max_seq_len,
                num_sms=self.sm_count,
                kernel_atoms=(1, 2, 3, 4),
                num_heads=self.n_heads,
            )
        ctx_2d = getattr(metadata, "paged_mqa_ctx_lens_2d", None)
        use_dg_native = (
            not use_cute_dsl
            and _is_cuda
            and forward_batch.forward_mode.is_target_verify()
            and next_n >= 2
            and ctx_2d is not None
            and ctx_2d.shape == (B, next_n)
        )

        if use_dg_native:
            seqlens_32_2d = ctx_2d
        elif ctx_2d is not None:
            if ctx_2d.size(1) == 1:
                seqlens_32_2d = ctx_2d
            else:
                seqlens_32_2d = ctx_2d.reshape(-1).contiguous().view(-1, 1)
        elif seqlens_32.dim() == 2:
            if seqlens_32.size(1) == 1:
                seqlens_32_2d = seqlens_32.contiguous()
            else:
                seqlens_32_2d = seqlens_32.reshape(-1).contiguous().view(-1, 1)
        else:
            seqlens_32_2d = seqlens_32.contiguous().view(-1, 1)

        assert len(kv_cache_fp8.shape) == 2
        block_kv = page_size
        num_heads_kv = 1
        head_dim_with_sf = self._HEAD_DIM_WITH_SF
        if _is_mlu:
            # TMO reads BF16 pages through its byte-packed cache interface.
            head_dim_with_sf = self.head_dim * kv_cache_fp8.element_size()
            kv_cache_fp8 = kv_cache_fp8.view(torch.uint8)
        kv_cache_fp8 = kv_cache_fp8.view(
            kv_cache_fp8.shape[0], block_kv, num_heads_kv, head_dim_with_sf
        )

        if self._hist_topk is not None and dcp_size == 1:
            topk_result = dsa_indexer_hip.hist_topk_paged(
                self, self._hist_topk, forward_batch, layer_id, q_fp8, weights,
                seqlens_32, metadata,
            )  # fmt: skip
            if topk_result is not None:
                return topk_result

        if q_offset == 0:
            return torch.full(
                (q_fp8.shape[0], self.index_topk),
                -1,
                dtype=torch.int32,
                device=q_fp8.device,
            )

        if self._dcp_split_paged_rows(forward_batch, metadata, q_fp8.shape[0]):
            return self._get_topk_paged_dcp_split(
                q_fp8, kv_cache_fp8, weights, metadata, max_seq_len, block_kv
            )

        if _is_mlu:
            chunk_schedules = metadata.get_paged_mqa_schedule_chunks(
                row_count=q_offset,
                page_size=page_size,
                head_num=self.n_heads,
                q_dtype=q_fp8.dtype,
                get_budget_bytes=self._get_mqa_logits_budget_bytes,
            )
            if chunk_schedules is not None:
                # Select immediately per chunk to bound temporary logits memory.
                topk_chunks = []
                for start, end, schedule in chunk_schedules:
                    logits = torch_mlu_ops.indexer_paged_mqa_logits(
                        q=q_fp8[start:end, None].contiguous(),
                        kv_cache=kv_cache_fp8,
                        weights=weights[start:end].contiguous(),
                        context_lens=seqlens_32_2d[start:end],
                        block_table=block_tables[start:end],
                        schedule_meta=schedule,
                        max_context_len=max_seq_len,
                        logits_dtype=torch.float32,
                        q_scale=None,
                    )
                    scores = logits.contiguous().view(end - start, -1)
                    self._mask_init_and_local_tokens(
                        logits=scores, lengths=seqlens_32[start:end]
                    )
                    topk_chunks.append(
                        metadata.topk_transform(
                            logits=scores,
                            topk=self.index_topk,
                            query_row_start=start,
                            ke_offset=seqlens_32[start:end],
                        )
                    )
                    del scores, logits
                topk_result = torch.cat(topk_chunks, dim=0)
                if q_offset < q_fp8.shape[0]:
                    topk_result = torch.nn.functional.pad(
                        topk_result, (0, 0, 0, q_fp8.shape[0] - q_offset), value=-1
                    )
                return topk_result

        # verify_shares_index_k's 64-key pages imply AITER's preshuffled layout
        use_hip_verify_shared = (
            _use_aiter_gfx95
            and dsa_indexer_hip.verify_shares_index_k(
                forward_batch,
                q_fp8,
                block_tables,
                page_size,
                q_offset,
                B,
                next_n,
                dcp_size,
            )
        )
        is_target_verify = forward_batch.forward_mode.is_target_verify()
        use_aiter_paged = self.paged_mqa_logits_backend.is_aiter()
        uses_deepgemm = (
            not use_hip_verify_shared
            and not use_aiter_paged
            and not _is_mlu
            and not _is_xpu
            and not use_cute_dsl
        )
        request_grouped = use_dg_native or (
            use_cute_dsl and is_target_verify and next_n >= 2
        )
        unit_rows = next_n if request_grouped else 1
        num_units = B if request_grouped else q_offset

        # SM100 DeepGEMM paged MQA requires batch_size <= num_sms; chunk larger
        # batches. Exception: with DCP-sharded index K, the unchunked call is
        # bitwise equal up to 1024 reqs x next_n 8 (DeepGEMM 0.2.3 on GB300).
        dcp_sm100_unchunked = (
            dcp_size > 1
            and unit_rows <= 8
            and num_units <= 1024
            and get_platform().is_sm100
        )
        max_units_backend = (
            self.sm_count
            if (uses_deepgemm and _is_cuda and not dcp_sm100_unchunked)
            else None
        )
        device_index = q_fp8.device.index if q_fp8.device.index is not None else 0

        def _paged_budget_bytes() -> int:
            in_capture = (
                torch.cuda.is_current_stream_capturing()
                if _is_gfx95_supported
                else (
                    get_is_capture_mode()
                    or (
                        _is_cuda
                        and torch.cuda.is_available()
                        and torch.cuda.is_current_stream_capturing()
                    )
                )
            )
            # DCP ranks must choose identical chunk sizes to keep collectives aligned.
            if dcp_size > 1 or in_capture:
                budget = mqa_logits_static_budget_bytes(device_index=device_index)
                if in_capture:
                    budget = min(budget, MQA_LOGITS_CAPTURE_MAX_BYTES)
                return budget
            return self._get_mqa_logits_budget_bytes(device_index)

        chunk_units = (
            None
            if (use_hip_verify_shared or _is_mlu)
            else mqa_logits_paged_chunk_units(
                num_units=num_units,
                unit_rows=unit_rows,
                max_seq_len=max_seq_len,
                get_budget_bytes=_paged_budget_bytes,
                rocm=_is_hip,
                max_units_per_call=max_units_backend,
            )
        )

        def _compute_paged_logits_chunk(
            unit_start: int,
            unit_end: int,
            is_chunked: bool,
        ) -> torch.Tensor:
            row_start = unit_start * unit_rows
            row_end = unit_end * unit_rows
            chunk_rows = row_end - row_start
            chunk_units_count = unit_end - unit_start
            chunk_q = q_fp8[row_start:row_end]
            chunk_w = weights[row_start:row_end]
            chunk_bt = block_tables[row_start:row_end] if is_chunked else block_tables

            if use_hip_verify_shared:
                return dsa_indexer_hip.verify_paged_mqa_logits(
                    forward_batch, layer_id, q_fp8, kv_cache_fp8, weights, seqlens_32_2d,
                    block_tables, max_seq_len, q_offset, B, next_n, block_kv,
                )  # fmt: skip
            if use_aiter_paged:
                # under DCP (gfx950), block_tables cover only this rank's index-K shard
                row_lens = (
                    seqlens_32_2d.view(-1)[row_start:row_end]
                    if dcp_size > 1
                    else seqlens_32[row_start:row_end]
                )
                schedule_kwargs = {}
                # gfx950: balance the grid over each row's real length, not a fixed split
                if _use_aiter_preshuffle and _is_gfx95_supported and not is_chunked:
                    schedule_kwargs["persistent_schedule"] = (
                        dsa_indexer_hip.paged_logits_persistent_schedule(
                            forward_batch, layer_id, row_lens, max_seq_len
                        )
                    )
                return aiter_paged_mqa_logits(
                    chunk_q,
                    kv_cache_fp8,
                    chunk_w,
                    row_lens,
                    chunk_bt,
                    max_seq_len,
                    preshuffle=_use_aiter_preshuffle,
                    kv_block_size=block_kv,
                    **schedule_kwargs,
                )
            if _is_mlu:
                return (
                    torch_mlu_ops.indexer_paged_mqa_logits(
                        q=q_fp8[:q_offset, None].contiguous(),
                        kv_cache=kv_cache_fp8,
                        weights=weights[:q_offset].contiguous(),
                        context_lens=seqlens_32_2d[:q_offset],
                        block_table=block_tables[:q_offset],
                        schedule_meta=metadata.paged_mqa_schedule_metadata,
                        max_context_len=max_seq_len,
                        logits_dtype=torch.float32,
                        q_scale=None,
                    )
                    .contiguous()
                    .view(q_offset, -1)
                )
            if _is_xpu:
                chunk_ctx = seqlens_32_2d[row_start:row_end]
                return sgl_fp8_paged_mqa_logits(
                    chunk_q,
                    kv_cache_fp8,
                    chunk_w,
                    chunk_ctx,
                    chunk_bt,
                    None,
                    max_seq_len,
                    clean_logits=False,
                )
            if use_cute_dsl:
                chunk_ctx_1d = metadata.get_seqlens_int32()[unit_start:unit_end]
                chunk_expand_factor, chunk_atom = dsl_expand_factor, dsl_atom
                if is_chunked and is_target_verify and next_n >= 2:
                    chunk_expand_factor, chunk_atom = pick_dsl_expand(
                        next_n,
                        batch_size=chunk_units_count,
                        max_ctx=max_seq_len,
                        num_sms=self.sm_count,
                        kernel_atoms=(1, 2, 3, 4),
                        num_heads=self.n_heads,
                    )
                chunk_sched = schedule_metadata
                if (is_chunked or chunk_sched is None) and not (
                    is_target_verify and next_n >= 2
                ):
                    chunk_sched = resolve_paged_mqa_logits_metadata_fn()(
                        chunk_ctx_1d.unsqueeze(-1), blocksize, self.sm_count
                    )
                return cutedsl_paged_mqa_logits(
                    chunk_q,
                    kv_cache_fp8,
                    chunk_w,
                    chunk_ctx_1d,
                    chunk_bt,
                    chunk_sched,
                    max_seq_len,
                    q_offset=chunk_rows,
                    B=chunk_units_count,
                    next_n=next_n if request_grouped else 1,
                    is_target_verify=is_target_verify,
                    dsl_expand_factor=chunk_expand_factor,
                    dsl_atom=chunk_atom,
                    blocksize=blocksize,
                    sm_count=self.sm_count,
                    get_paged_mqa_logits_metadata_fn=resolve_paged_mqa_logits_metadata_fn(),
                )
            if use_dg_native:
                chunk_ctx_2d = seqlens_32_2d[unit_start:unit_end]
                chunk_sched = (
                    resolve_paged_mqa_logits_metadata_fn()(
                        chunk_ctx_2d, blocksize, self.sm_count
                    )
                    if (is_chunked or schedule_metadata is None)
                    else schedule_metadata
                )
                return deepgemm_paged_mqa_logits_native(
                    self._paged_mqa_logits,
                    chunk_q,
                    kv_cache_fp8,
                    chunk_w,
                    chunk_ctx_2d,
                    chunk_bt,
                    chunk_sched,
                    max_seq_len,
                    q_offset=chunk_rows,
                    B=chunk_units_count,
                    next_n=next_n,
                )
            chunk_ctx_2d = seqlens_32_2d[row_start:row_end]
            chunk_sched = (
                resolve_paged_mqa_logits_metadata_fn()(
                    chunk_ctx_2d, blocksize, self.sm_count
                )
                if (_is_cuda and (is_chunked or schedule_metadata is None))
                else schedule_metadata
            )
            return deepgemm_paged_mqa_logits_split(
                self._paged_mqa_logits,
                chunk_q,
                kv_cache_fp8,
                chunk_w,
                chunk_ctx_2d,
                chunk_bt,
                chunk_sched,
                max_seq_len,
                q_offset=chunk_rows,
            )

        def _select_paged_topk_chunk(
            logits_chunk: torch.Tensor,
            row_start: int,
            row_end: int,
            is_chunked: bool,
        ) -> torch.Tensor:
            if dcp_size > 1:
                # attention reads local KV slots and their counts
                local_lens = seqlens_32_2d.view(-1)[row_start:row_end]
                global_lens = seqlens_32.view(-1)[row_start:row_end]
                chunk_bt = (
                    block_tables[row_start:row_end] if is_chunked else block_tables
                )
                if is_chunked and metadata.attn_metadata.topk_v2_plan is not None:
                    from sglang.kernels.ops.attention.dsv4.topk import plan_topk_v2

                    chunk_plan = plan_topk_v2(global_lens)
                else:
                    chunk_plan = metadata.attn_metadata.topk_v2_plan
                return dcp_local_topk(
                    logits_chunk[: row_end - row_start],
                    local_lens,
                    global_lens,
                    chunk_bt,
                    self.index_topk,
                    page_size,
                    chunk_plan,
                    metadata.attn_metadata.dcp_topk_length[row_start:row_end],
                )
            # NOTE(dark): logits should be cleaned in topk_transform
            lengths_chunk = seqlens_32[row_start:row_end] if is_chunked else seqlens_32
            self._mask_init_and_local_tokens(logits_chunk, lengths_chunk)
            if is_chunked:
                return metadata.topk_transform(
                    logits_chunk,
                    self.index_topk,
                    ke_offset=lengths_chunk,
                    row_slice=slice(row_start, row_end),
                )
            return metadata.topk_transform(logits_chunk, self.index_topk)

        if chunk_units is None:
            logits = _compute_paged_logits_chunk(0, num_units, is_chunked=False)
            topk_result = _select_paged_topk_chunk(
                logits, 0, q_offset, is_chunked=False
            )
            del logits
            # Restore possible padding exist in the hidden states.
            if q_offset < q_fp8.shape[0]:
                pad_len = q_fp8.shape[0] - q_offset
                padding = torch.full(
                    (pad_len, topk_result.shape[1]),
                    -1,
                    dtype=topk_result.dtype,
                    device=topk_result.device,
                )
                topk_result = torch.cat([topk_result, padding], dim=0)
            return topk_result

        topk_result = (
            torch.empty(
                (q_offset, self.index_topk), dtype=torch.int32, device=q_fp8.device
            )
            if q_offset == q_fp8.shape[0]
            else torch.full(
                (q_fp8.shape[0], self.index_topk),
                -1,
                dtype=torch.int32,
                device=q_fp8.device,
            )
        )
        for unit_start in range(0, num_units, chunk_units):
            unit_end = min(unit_start + chunk_units, num_units)
            row_start = unit_start * unit_rows
            row_end = unit_end * unit_rows
            logits_chunk = _compute_paged_logits_chunk(
                unit_start, unit_end, is_chunked=True
            )
            topk_result[row_start:row_end] = _select_paged_topk_chunk(
                logits_chunk, row_start, row_end, is_chunked=True
            )
            del logits_chunk
        return topk_result

    def _dcp_split_paged_rows(
        self, forward_batch: ForwardBatch, metadata: BaseIndexerMetadata, rows: int
    ) -> bool:
        """Whether paged (decode / verify) rows can be scored 1/W per DCP rank.

        Every rank holds the whole index K, so without the split each one
        scores every row against every key. The fused paged top-k reads the
        page table row by row, which is what lets a row slice through it.
        """
        if not (
            _is_hip
            and getattr(metadata, "dcp_size", 1) > 1
            and self.paged_mqa_logits_backend.is_aiter()
        ):
            return False
        mode = forward_batch.forward_mode
        if not (mode.is_decode() or mode.is_target_verify()):
            return False
        from sglang.srt.layers.attention.dsa.dsa_topk_backend import (
            TopkTransformMethod,
        )

        return (
            envs.SGLANG_DSA_FUSE_TOPK.get()
            and not metadata.force_unfused_topk
            and metadata.topk_backend.should_use_topk_v2()
            and metadata.topk_transform_method == TopkTransformMethod.PAGED
            and 0 < self.index_topk <= 2048
            and metadata.attn_metadata.real_page_table.shape[0] == rows
            and metadata.get_seqlens_expanded().shape[0] == rows
        )

    def _get_topk_paged_dcp_split(
        self,
        q_fp8: torch.Tensor,
        kv_cache_fp8: torch.Tensor,
        weights: torch.Tensor,
        metadata: BaseIndexerMetadata,
        max_seq_len: int,
        block_kv: int,
    ) -> torch.Tensor:
        from sglang.kernels.ops.attention.dsv4.topk import topk_transform_packed_v2

        attn_metadata = metadata.attn_metadata
        rows = q_fp8.shape[0]
        per, slot, lo, hi = dcp_split_rows(rows)
        topk = torch.empty(
            (per * get_parallel().dcp_group.world_size, self.index_topk),
            dtype=torch.int32,
            device=q_fp8.device,
        )
        # Fewer rows than ranks leaves the tail ranks with an empty stride, and
        # the paged MQA logits kernel sizes its split-KV by the row count.
        if hi > lo:
            lengths = metadata.get_seqlens_expanded()[lo:hi]
            logits = aiter_paged_mqa_logits(
                q_fp8[lo:hi],
                kv_cache_fp8,
                weights[lo:hi],
                lengths,
                attn_metadata.real_page_table[lo:hi],
                max_seq_len,
                preshuffle=_use_aiter_preshuffle,
                kv_block_size=block_kv,
            )
            self._mask_init_and_local_tokens(logits, lengths)
            # Packed top-k with a row -> page-table-row map: the slice's rows
            # keep their own page-table rows, and no full-batch plan is read.
            row_ids = torch.arange(lo, hi, dtype=torch.int32, device=q_fp8.device)
            topk_transform_packed_v2(
                logits,
                lengths,
                attn_metadata.real_page_table,
                topk[slot : slot + hi - lo],
                attn_metadata.page_size,
                row_starts=torch.zeros_like(row_ids),
                row_to_batch=row_ids,
            )
        dcp_all_gather_rows_(topk, per, slot)
        return topk[:rows]

    def _get_mqa_logits_budget_bytes(self, device_index: int) -> int:
        cached_budget = self._mqa_logits_budget_bytes.get(device_index)
        if cached_budget is not None:
            return cached_budget

        # Graph capture cannot sync the host; use the static guard and do not
        # cache it, so the first eager prefill still measures the real budget.
        # Breakable-graph replay keeps get_is_capture_mode() on while eager
        # breaks run outside stream capture, so gate on real capture only.
        if _is_real_capture_mode():
            return mqa_logits_static_budget_bytes(device_index=device_index)

        budget_bytes = mqa_logits_budget_bytes(
            device_index=device_index, allow_sync=True
        )
        self._mqa_logits_budget_bytes[device_index] = budget_bytes
        return budget_bytes

    def _get_topk_ragged(
        self,
        forward_batch: ForwardBatch,
        layer_id: int,
        q_fp8: torch.Tensor,
        weights: torch.Tensor,
        metadata: BaseIndexerMetadata,
        topk_result: Optional[torch.Tensor] = None,
        x: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if TYPE_CHECKING:
            assert isinstance(get_token_to_kv_pool(), DSATokenToKVPool)

        assert forward_batch.forward_mode.is_extend_without_speculative()

        page_size = get_token_to_kv_pool().index_page_size
        if _is_hip:
            if _use_aiter_preshuffle:
                assert page_size % 16 == 0, (
                    f"HIP preshuffle requires page_size to be a multiple of 16, got {page_size}"
                )
            else:
                assert page_size == 1, (
                    f"HIP legacy DSA path requires page_size == 1, got {page_size}"
                )
        else:
            if _is_xpu:
                assert page_size in (
                    64,
                    128,
                ), f"XPU DSA requires page_size 64 or 128, got {page_size}"
            elif _is_mlu:
                assert page_size in (1, 16, 32, 64, 128)
            else:
                assert page_size == 64, "only support page size 64"

        assert len(weights.shape) == 3
        assert (
            forward_batch.seq_lens_cpu is not None
            and forward_batch.extend_seq_lens_cpu is not None
        )
        weights = weights.squeeze(-1)

        if _is_hip and not _use_aiter_preshuffle:
            block_tables = metadata.get_page_table_1()
        else:
            block_tables = metadata.get_logical_page_table()

        assert (
            forward_batch.seq_lens_cpu is not None
            and forward_batch.extend_seq_lens_cpu is not None
        )

        batch_size = len(block_tables)
        token_nums, _, _ = q_fp8.shape
        device = q_fp8.device
        device_index = device.index
        assert device_index is not None, "q_fp8 must be on an indexed CUDA device"

        if topk_result is None:
            topk_result = torch.full(
                (token_nums, self.index_topk), -1, device=device, dtype=torch.int32
            )
        if batch_size == 0:
            return topk_result

        ks, ke = metadata.get_indexer_kvcache_range()
        ks_cpu = metadata.get_indexer_kvcache_start_cpu()

        indexer_seq_lens_cpu = metadata.get_indexer_seq_len_cpu()
        if not _is_mlu:
            seq_len_sum = torch.sum(indexer_seq_lens_cpu).item()
            max_seq_len = torch.max(indexer_seq_lens_cpu).item()
        if self.fp4_index_k:
            # MXFP4 keys of every DCP rank, staged into pages, in kv_fp8's place
            kv_fp8 = dsa_indexer_hip.fp4_dcp_gather_index_k(
                layer_id, metadata, block_tables, indexer_seq_lens_cpu
            )
        elif dsa_shards_index_k():
            k_fp8, k_scale = self._dcp_gather_index_k(
                layer_id, metadata, block_tables, indexer_seq_lens_cpu
            )
        elif _is_mlu:
            k_fp8 = metadata.gather_index_k(
                pool=get_token_to_kv_pool(), layer_id=layer_id
            )
            k_scale = None
        else:
            k_fp8, k_scale = get_token_to_kv_pool().get_index_k_scale_buffer(
                layer_id,
                metadata.get_indexer_seq_len(),
                block_tables,
                seq_len_sum,
                max_seq_len,
            )
        seq_lens_expanded = metadata.get_seqlens_expanded()
        q_offset = ks.shape[0]
        if _is_mlu and q_offset == 0:
            return topk_result

        if _is_mlu:
            kv_fp8 = (k_fp8, k_scale)
        elif not self.fp4_index_k:
            if _is_fp8_fnuz:
                k_fp8 = k_fp8.view(torch.float8_e4m3fnuz)
            else:
                k_fp8 = k_fp8.view(torch.float8_e4m3fn)

            k_scale = k_scale.view(torch.float32).squeeze(-1)
            kv_fp8 = (k_fp8, k_scale)
        mx_logits = (
            self._INDEX_K_DTYPE == "fp8"
            and not self.fp4_index_k
            and Indexer._use_mx_indexer_logits(self)
        )
        bf16_logits = use_bf16_indexer_logits() or mx_logits
        # MX logits are compressed: row i's column j is key ks[i] + j, so masks and top-k take zero row starts
        logits_ks = torch.zeros_like(ks) if mx_logits else ks

        # Check if we need to chunk to avoid OOM
        token_to_batch_idx = metadata.get_token_to_batch_idx()
        k_offset = kv_fp8.num_keys if self.fp4_index_k else k_fp8.shape[0]
        if self.linear_gate is not None:
            # Once, before K-axis chunking.
            q_fp8, weights = self._select_flashindexer_heads(q_fp8, weights, x)
        if (
            self.sampled_prefill_topk is not None
            and isinstance(metadata, DSAIndexerMetadata)
            and not metadata.force_unfused_topk
        ):
            row_lo, row_hi = 0, q_offset
            shard_q_bounds = metadata.attn_metadata.shard_q_bounds
            if shard_q_bounds is not None:
                # ShardQ attends only this rank's rows; the other rows are never read.
                rank = get_parallel().attn_tp_rank
                row_lo, row_hi = shard_q_bounds[rank], shard_q_bounds[rank + 1]
            if self._sampled_prefill_topk_pays_off(
                forward_batch,
                metadata,
                num_heads=q_fp8.shape[1],
                max_seq_len=max_seq_len,
                num_rows=q_offset,
                row_lo=row_lo,
                row_hi=row_hi,
                num_kv_rows=k_offset,
            ):
                self._run_sampled_prefill_topk(
                    q_fp8[row_lo:row_hi],
                    weights[row_lo:row_hi],
                    kv_fp8,
                    ks[row_lo:row_hi],
                    ke[row_lo:row_hi],
                    metadata,
                    topk_result[row_lo:row_hi],
                    row_lo=row_lo,
                )
                return topk_result
        if getattr(
            self, "use_exact_fused_indexer_topk", False
        ) and self._should_use_exact_fused_indexer_topk(
            num_heads=q_fp8.shape[1],
            max_seq_len=max_seq_len,
            mx_logits=mx_logits,
            metadata=metadata,
        ):
            self._prefill_exact_fused_topk(
                q_fp8[:q_offset],
                weights[:q_offset],
                k_fp8,
                k_scale,
                ks,
                ke,
                metadata,
                topk_result[:q_offset],
            )
            return topk_result
        # Every DCP rank holds the whole index K: score 1/W of the rows each, then
        # all-gather the top-k.
        split = _is_hip and getattr(metadata, "dcp_size", 1) > 1
        topk_dst = topk_result
        tp_split = None
        if split:
            row_per, row_slot, row_lo, row_hi = dcp_split_rows(q_offset)
            # Gather in place unless the strides would spill past the real rows.
            if (
                row_per * metadata.dcp_size != q_offset
                or not topk_result.is_contiguous()
            ):
                topk_dst = topk_result.new_empty(
                    (row_per * metadata.dcp_size, topk_result.shape[1])
                )
        else:
            tp_split = self._indexer_tp_split(
                forward_batch=forward_batch,
                q_offset=q_offset,
                shard_q_bounds=getattr(
                    getattr(metadata, "attn_metadata", None), "shard_q_bounds", None
                ),
            )
            if tp_split is None:
                row_lo, row_hi = 0, q_offset
            else:
                row_lo, row_hi = tp_split.row_lo, tp_split.row_hi
        elem_bytes = (
            MQA_LOGITS_BF16_BYTES_PER_ELEM if bf16_logits else MQA_LOGITS_BYTES_PER_ELEM
        )
        # Unfused or legacy sgl-kernel top-k casts bf16 logits to fp32 (score.float()),
        # keeping both bf16 and fp32 live at once; bound chunking by the 4B fp32 copy.
        bf16_topk_casts_fp32 = (
            bf16_logits
            and metadata.topk_backend.is_sgl_kernel()
            and (
                metadata.force_unfused_topk
                or not envs.SGLANG_DSA_FUSE_TOPK.get()
                or not metadata.topk_backend.should_use_topk_v2()
            )
        )
        budget_elem_bytes = (
            elem_bytes + MQA_LOGITS_BYTES_PER_ELEM
            if bf16_topk_casts_fp32
            else elem_bytes
        )
        budget_scale = 2 if (bf16_logits and not bf16_topk_casts_fp32) else 1
        use_cuda_scratch = _is_cuda and not _is_hip and not _is_xpu
        scratch_cap_bytes = 0

        def _get_effective_budget_bytes() -> int:
            nonlocal scratch_cap_bytes
            budget = self._get_mqa_logits_budget_bytes(device_index)
            if use_cuda_scratch:
                scratch_cap_bytes = min(budget, MQA_LOGITS_SCRATCH_MAX_BYTES)
                return scratch_cap_bytes * budget_scale
            return budget * budget_scale

        need_chunk, logits_budget_bytes = mqa_logits_should_chunk(
            num_rows=row_hi - row_lo,
            num_cols=k_offset,
            get_budget_bytes=_get_effective_budget_bytes,
            rocm=_is_hip,
        )
        if use_cuda_scratch and scratch_cap_bytes > 0 and not need_chunk:
            total_alloc = mqa_logits_alloc_bytes(
                num_rows=row_hi - row_lo,
                num_cols=k_offset,
                elem_bytes=budget_elem_bytes,
            )
            if total_alloc > scratch_cap_bytes:
                need_chunk = True

        if not need_chunk and not split and tp_split is None:
            assert q_fp8[:q_offset].shape[0] != 0
            alloc_ctx = None
            if use_cuda_scratch and scratch_cap_bytes > 0:
                alloc_ctx = mqa_logits_scratch_pool_ctx(
                    device_index,
                    alloc_bytes=mqa_logits_alloc_bytes(
                        num_rows=q_offset,
                        num_cols=k_offset,
                        elem_bytes=elem_bytes,
                    ),
                    cap_bytes=scratch_cap_bytes,
                    is_capture_mode=get_is_capture_mode(),
                )
            with self._with_real_sm_count():
                if _is_gfx95_supported:
                    logits = dsa_indexer_hip.ragged_mqa_logits(
                        self, q_fp8[:q_offset], weights[:q_offset], kv_fp8, ks, ke,
                        ks_cpu=ks_cpu,
                    )  # fmt: skip
                elif _is_hip:
                    from aiter.ops.triton.fp8_mqa_logits import fp8_mqa_logits

                    kv, scale = kv_fp8
                    # Match the CUDA deep_gemm path (clean_logits=False): the topk
                    # transform masks invalid positions via ks/ke/lengths, so the
                    # -inf pre-fill of the [tokens x seq_len_kv] logits buffer is
                    # redundant and grows quadratically with context length.
                    logits = fp8_mqa_logits(
                        q_fp8[:q_offset],
                        kv,
                        scale,
                        weights[:q_offset],
                        ks,
                        ke,
                        clean_logits=False,
                    )
                elif _is_mlu:
                    logits = torch_mlu_ops.indexer_mqa_logits(
                        q=q_fp8[:q_offset].contiguous(),
                        kv=k_fp8,
                        weights=weights[:q_offset].contiguous(),
                        cu_seq_len_k_start=ks,
                        cu_seq_len_k_end=ke,
                        max_seqlen_k=0,
                        logits_dtype=torch.float32,
                        q_scale=None,
                        kv_scale=k_scale,
                    )
                elif _is_xpu:
                    logits = sgl_fp8_mqa_logits(
                        q_fp8[:q_offset],
                        kv_fp8,
                        weights[:q_offset],
                        ks,
                        ke,
                        clean_logits=False,
                    )
                else:
                    logits = self._mqa_logits(
                        q_fp8[:q_offset],
                        kv_fp8,
                        weights[:q_offset],
                        ks,
                        ke,
                        alloc_ctx=alloc_ctx,
                    )
            assert logits.shape[0] == len(seq_lens_expanded)
            assert logits.shape[1] == k_offset

            self._mask_init_and_local_tokens(logits, seq_lens_expanded, logits_ks)
            raw_topk_result = metadata.topk_transform(
                logits, self.index_topk, ks=logits_ks
            )
            del logits
            topk_result[:q_offset] = raw_topk_result
            return topk_result

        max_rows = max(1, row_hi - row_lo)
        if need_chunk:
            if use_cuda_scratch and scratch_cap_bytes > 0:
                max_rows = mqa_logits_aligned_rows_per_chunk(
                    num_rows=row_hi - row_lo,
                    num_cols=k_offset,
                    budget_bytes=scratch_cap_bytes,
                    elem_bytes=budget_elem_bytes,
                    sm_count=self.sm_count,
                )
            else:
                bytes_per_row = k_offset * self._MQA_LOGITS_BYTES_PER_ELEM
                max_rows = max(1, int(logits_budget_bytes // max(bytes_per_row, 1)))
                max_rows = min(max_rows, q_offset)

        global_topk_offset = metadata.attn_metadata.topk_indices_offset
        cu_seqlens_q_full = None
        if global_topk_offset is None and not _is_mlu:
            cu_seqlens_q_full = torch.ones(q_offset, dtype=torch.int32, device=device)

        assert seq_lens_expanded.shape[0] == q_offset, (
            f"seq_lens_expanded length mismatch: {seq_lens_expanded.shape[0]} != {q_offset}"
        )
        if global_topk_offset is not None:
            assert global_topk_offset.shape[0] >= q_offset, (
                f"topk_indices_offset too short: {global_topk_offset.shape[0]} < {q_offset}"
            )

        dst, dst_base = topk_dst, 0
        if tp_split is not None and tp_split.gather:
            if _use_aiter_gfx95:
                gather_buf, dst = dsa_indexer_hip.tp_split_topk_rows(
                    tp_split, row_hi - row_lo, self.index_topk, device
                )
            elif _use_aiter_gfx942:
                # as gfx950's, with the buffer held to a byte bound
                gather_buf, dst = dsa_indexer_hip.tp_split_topk_rows(
                    tp_split,
                    row_hi - row_lo,
                    self.index_topk,
                    device,
                    out=topk_result[:q_offset],
                    max_bytes=dsa_indexer_hip.TP_SPLIT_GATHER_MAX_BYTES,
                )
            else:
                dst = torch.empty(
                    (row_hi - row_lo, self.index_topk), device=device, dtype=torch.int32
                )
            dst_base = row_lo

        filter_topk = (
            _is_gfx95_supported
            and global_topk_offset is not None
            and dst.is_contiguous()
            and dsa_indexer_hip.filter_topk_usable(
                self, metadata, forward_batch, row_hi - row_lo, k_offset
            )
        )
        if filter_topk and need_chunk:
            max_rows = dsa_indexer_hip.filter_topk_max_rows(
                int(logits_budget_bytes), kv_fp8[0].shape[0], row_hi - row_lo
            )
        start = row_lo
        while start < row_hi:
            end = min(start + max_rows, row_hi)

            if filter_topk:
                dsa_indexer_hip.filter_topk(
                    self, q_fp8[start:end], weights[start:end], kv_fp8,
                    ks[start:end], ke[start:end], global_topk_offset[start:end],
                    dst[start - dst_base : end - dst_base],
                )  # fmt: skip
                start = end
                continue

            with self._with_real_sm_count():
                if _is_gfx95_supported:
                    logits_chunk = dsa_indexer_hip.ragged_mqa_logits(
                        self, q_fp8[start:end], weights[start:end], kv_fp8,
                        ks[start:end], ke[start:end], metadata,
                        ks_cpu=None if ks_cpu is None else ks_cpu[start:end],
                    )  # fmt: skip
                elif _is_hip:
                    from aiter.ops.triton.fp8_mqa_logits import fp8_mqa_logits

                    kv, scale = kv_fp8
                    # clean_logits=False: topk transform handles masking (see above)
                    logits_chunk = fp8_mqa_logits(
                        q_fp8[start:end],
                        kv,
                        scale,
                        weights[start:end],
                        ks[start:end],
                        ke[start:end],
                        clean_logits=False,
                    )
                elif _is_mlu:
                    logits_chunk = torch_mlu_ops.indexer_mqa_logits(
                        q=q_fp8[start:end].contiguous(),
                        kv=k_fp8,
                        weights=weights[start:end].contiguous(),
                        cu_seq_len_k_start=ks[start:end],
                        cu_seq_len_k_end=ke[start:end],
                        max_seqlen_k=0,
                        logits_dtype=torch.float32,
                        q_scale=None,
                        kv_scale=k_scale,
                    )
                elif _is_xpu:
                    logits_chunk = sgl_fp8_mqa_logits(
                        q_fp8[start:end],
                        kv_fp8,
                        weights[start:end],
                        ks[start:end],
                        ke[start:end],
                        clean_logits=False,
                    )
                else:
                    alloc_ctx = None
                    if use_cuda_scratch and scratch_cap_bytes > 0:
                        alloc_ctx = mqa_logits_scratch_pool_ctx(
                            device_index,
                            alloc_bytes=mqa_logits_alloc_bytes(
                                num_rows=end - start,
                                num_cols=k_offset,
                                elem_bytes=elem_bytes,
                            ),
                            cap_bytes=scratch_cap_bytes,
                            is_capture_mode=get_is_capture_mode(),
                        )
                    logits_chunk = self._mqa_logits(
                        q_fp8[start:end],
                        kv_fp8,
                        weights[start:end],
                        ks[start:end],
                        ke[start:end],
                        alloc_ctx=alloc_ctx,
                    )

            lengths_chunk = seq_lens_expanded[start:end]
            self._mask_init_and_local_tokens(
                logits_chunk, lengths_chunk, logits_ks[start:end]
            )

            if _is_mlu:
                dst[start:end] = metadata.topk_transform(
                    logits_chunk,
                    self.index_topk,
                    ks=ks[start:end],
                    query_row_start=start,
                )
                del logits_chunk
                start = end
                continue

            # RAGGED: use global offset; PAGED: construct local cu_seqlens_q per chunk
            if global_topk_offset is not None:
                # RAGGED path
                topk_offset_chunk = global_topk_offset[start:end]
                cu_seqlens_q_chunk = None
                batch_idx_chunk = None
            else:
                # PAGED path: treat each token as a length-1 sequence
                topk_offset_chunk = None
                cu_seqlens_q_chunk = cu_seqlens_q_full[start:end]
                batch_idx_chunk = token_to_batch_idx[start:end]

            raw_topk_chunk = metadata.topk_transform(
                logits_chunk,
                self.index_topk,
                ks=logits_ks[start:end],
                cu_seqlens_q=cu_seqlens_q_chunk,
                ke_offset=lengths_chunk,
                batch_idx_list=batch_idx_chunk,
                topk_indices_offset_override=topk_offset_chunk,
            )
            dst[start - dst_base : end - dst_base] = raw_topk_chunk
            del logits_chunk
            start = end

        if split:
            dcp_all_gather_rows_(topk_dst, row_per, row_slot)
            if topk_dst is not topk_result:
                topk_result[:q_offset] = topk_dst[:q_offset]
        if (
            tp_split is not None
            and tp_split.gather
            and (_use_aiter_gfx95 or _use_aiter_gfx942)
        ):
            dsa_indexer_hip.tp_split_gather_topk(
                tp_split, gather_buf, topk_result[:q_offset]
            )
        elif tp_split is not None and tp_split.gather:
            # Rank order == row order, so the gather rebuilds rows [0, q_offset).
            tp_split.group.all_gatherv(
                dst, sizes=tp_split.rows_per_rank, output=topk_result[:q_offset]
            )
        return topk_result

    def _select_flashindexer_heads(
        self, q: torch.Tensor, weights: torch.Tensor, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # q may be sliced to the unpadded token count; keep weights and x aligned.
        tokens = q.shape[0]
        return flashindexer_select_heads_fused(
            q,
            weights[:tokens],
            self.linear_gate.weight,
            self.flashindexer_bias,
            x[:tokens],
            FLASHINDEXER_TOPK_HEADS,
        )

    def _sampled_prefill_topk_pays_off(
        self,
        forward_batch: ForwardBatch,
        metadata: DSAIndexerMetadata,
        *,
        num_heads: int,
        max_seq_len: int,
        num_rows: int,
        row_lo: int,
        row_hi: int,
        num_kv_rows: int,
    ) -> bool:
        if self.sampled_prefill_topk is SampledPrefillTopk.LITE_TOPK:
            # Short contexts keep the dense path: the sampled filter keeps most keys there and loses to
            # DeepGEMM logits + top-k. Measured on B200 / B300: ~8 x topk keys at 64 heads, 16 x at 32.
            return max_seq_len >= (8 if num_heads >= 64 else 16) * self.index_topk
        seq_lens_cpu = metadata.get_indexer_seq_len_cpu()
        extend_lens_cpu = metadata.get_dsa_extend_len_cpu()
        cp_size, cp_rank = 1, 0
        if self.dsa_enable_prefill_cp:
            # The work estimate follows the interleaved CP split only.
            if not can_dsa_prefill_cp_interleave(forward_batch):
                return False
            seq_lens_cpu = forward_batch.seq_lens_cpu
            extend_lens_cpu = forward_batch.extend_seq_lens_cpu
            cp_size, cp_rank = get_parallel().attn_cp_size, get_parallel().attn_cp_rank
        return halops_prefill_topk_pays_off(
            qkv_dtype=self._INDEX_K_DTYPE,
            num_heads=num_heads,
            topk=self.index_topk,
            num_rows=num_rows,
            row_lo=row_lo,
            row_hi=row_hi,
            num_kv_rows=num_kv_rows,
            seq_lens_cpu=seq_lens_cpu,
            extend_lens_cpu=extend_lens_cpu,
            cp_size=cp_size,
            cp_rank=cp_rank,
        )

    def _run_sampled_prefill_topk(
        self,
        q: torch.Tensor,
        weights: torch.Tensor,
        kv: Tuple[torch.Tensor, torch.Tensor],
        ks: torch.Tensor,
        ke: torch.Tensor,
        metadata: DSAIndexerMetadata,
        out: torch.Tensor,
        row_lo: int,
    ) -> None:
        # The indexer always scores the ragged (gathered) index K, so rows of one request share KV tiles;
        # only the emitted indices differ: RAGGED adds the KV offsets, PAGED maps through the page table.
        # topk_indices_offset is set exactly for RAGGED.
        offsets = metadata.attn_metadata.topk_indices_offset
        row_hi = row_lo + out.shape[0]
        out_offsets = None if offsets is None else offsets[row_lo:row_hi]
        if self.sampled_prefill_topk is SampledPrefillTopk.LITE_TOPK:
            num_rows = out.shape[0]
            step = self._lite_topk_rows_per_chunk(
                num_rows=num_rows, device_index=q.device.index
            )
            for lo in range(0, num_rows, step):
                hi = lo + step
                fp8_indexer_topk(
                    q[lo:hi],
                    weights[lo:hi],
                    *kv,
                    ks[lo:hi],
                    ke[lo:hi],
                    self.index_topk,
                    out_offsets=None if out_offsets is None else out_offsets[lo:hi],
                    out=out[lo:hi],
                )
        else:
            self._halops_prefill_topk(
                q, weights, kv, ks, ke, out_offsets=out_offsets, out=out
            )
        if metadata.topk_transform_method == TopkTransformMethod.PAGED:
            # Through the compact page table (as topk v2 PAGED does): no page_size=1 table needed.
            topk_page_table_transform_(
                out,
                metadata.get_page_table_64(),
                metadata.get_token_to_batch_idx()[row_lo:row_hi],
                metadata.attn_metadata.page_size,
            )

    def _lite_topk_rows_per_chunk(self, *, num_rows: int, device_index: int) -> int:
        # A row's candidate slab (fp32 scores, int32 indices) is as large as 2 x cap fp32 logits.
        row_cols = 2 * FP8_INDEXER_CAP
        need_chunk, budget_bytes = mqa_logits_should_chunk(
            num_rows=num_rows,
            num_cols=row_cols,
            get_budget_bytes=lambda: self._get_mqa_logits_budget_bytes(device_index),
            rocm=False,
        )
        if not need_chunk:
            return max(num_rows, 1)
        return max(1, budget_bytes // (row_cols * MQA_LOGITS_BYTES_PER_ELEM))

    def _halops_prefill_topk(
        self,
        q: torch.Tensor,
        weights: torch.Tensor,
        kv: Tuple[torch.Tensor, torch.Tensor],
        ks: torch.Tensor,
        ke: torch.Tensor,
        *,
        out_offsets: Optional[torch.Tensor],
        out: torch.Tensor,
    ) -> None:
        halops_fp8_indexer_topk(
            q,
            weights,
            *kv,
            ks,
            ke,
            self.index_topk,
            num_sms=self.sm_count,
            out_offsets=out_offsets,
            out=out,
        )

    _EXACT_FUSED_MAX_Q_CHUNK = 8192

    def _prefill_exact_fused_topk(
        self,
        q_fp8: torch.Tensor,
        weights: torch.Tensor,
        k_fp8: torch.Tensor,
        k_scale: torch.Tensor,
        ks: torch.Tensor,
        ke: torch.Tensor,
        metadata: DSAIndexerMetadata,
        out: torch.Tensor,
    ) -> None:
        num_rows = out.shape[0]
        if num_rows == 0:
            return
        offsets = metadata.attn_metadata.topk_indices_offset
        if num_rows <= self._EXACT_FUSED_MAX_Q_CHUNK:
            fp8_indexer_exact_topk(
                q_fp8,
                weights,
                k_fp8,
                k_scale,
                ks,
                ke,
                self.index_topk,
                out_offsets=None if offsets is None else offsets[:num_rows],
                out=out,
            )
        else:
            for start in range(0, num_rows, self._EXACT_FUSED_MAX_Q_CHUNK):
                end = min(start + self._EXACT_FUSED_MAX_Q_CHUNK, num_rows)
                fp8_indexer_exact_topk(
                    q_fp8[start:end],
                    weights[start:end],
                    k_fp8,
                    k_scale,
                    ks[start:end],
                    ke[start:end],
                    self.index_topk,
                    out_offsets=None if offsets is None else offsets[start:end],
                    out=out[start:end],
                )
        if metadata.topk_transform_method == TopkTransformMethod.PAGED:
            topk_page_table_transform_(
                out,
                metadata.get_page_table_64(),
                metadata.get_token_to_batch_idx()[:num_rows],
                metadata.attn_metadata.page_size,
            )

    @staticmethod
    def _dcp_gather_index_k(
        layer_id: int,
        metadata: BaseIndexerMetadata,
        block_tables: torch.Tensor,
        seq_lens_cpu: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        parallel = get_parallel()
        dcp_size, dcp_rank = parallel.attn_dcp_size, parallel.attn_dcp_rank
        local_lens_cpu = get_dcp_lens(seq_lens_cpu, dcp_size, dcp_rank)
        k_fp8, k_scale = get_token_to_kv_pool().get_index_k_scale_buffer(
            layer_id,
            get_dcp_lens(metadata.get_indexer_seq_len(), dcp_size, dcp_rank),
            block_tables,
            int(local_lens_cpu.sum()),
            max(int(local_lens_cpu.max()), 1),
        )
        rows = k_fp8.shape[0]
        k_bytes = k_fp8.view(torch.uint8).view(rows, -1)
        s_bytes = k_scale.view(torch.uint8).view(rows, -1)
        gathered = dcp_gather_request_rows(
            torch.cat([k_bytes, s_bytes], dim=-1), seq_lens_cpu
        )
        k_fp8, k_scale = gathered.split([k_bytes.shape[1], s_bytes.shape[1]], dim=-1)
        return k_fp8.contiguous(), k_scale.contiguous()

    def _indexer_tp_split(
        self,
        forward_batch: ForwardBatch,
        q_offset: int,
        shard_q_bounds: Optional[List[int]] = None,
    ) -> Optional[_IndexerTpSplit]:
        # Every input is identical across the group, so all ranks take the same
        # branch and the all-gather cannot diverge.
        if self.dsa_enable_prefill_cp or is_cp_active(forward_batch):
            return None
        if shard_q_bounds is not None:
            # The backend's ShardQ attends this rank's rows only: score the same
            # rows and keep the top-k local, with no gather.
            group = get_parallel().attn_tp_group
            rank = group.rank_in_group
            sizes = [hi - lo for lo, hi in zip(shard_q_bounds, shard_q_bounds[1:])]
            return _IndexerTpSplit(
                group, shard_q_bounds[rank], shard_q_bounds[rank + 1], sizes, False
            )
        if (
            not (_is_cuda or _is_gfx95_supported or _use_aiter_gfx942)
            or self.tp_split_min_rows is None
        ):
            return None
        # Breakable-graph replay keeps get_is_capture_mode() on while eager breaks run.
        if _is_real_capture_mode():
            return None
        group = get_parallel().attn_tp_group
        tp = group.world_size
        min_rows = max(tp, self.tp_split_min_rows)
        if (
            tp <= 1
            or q_offset < min_rows
            # the top-k gather is all_gatherv, which runs on PyNCCL only; aiter's
            # (dsa_indexer_hip.tp_split_gather_topk) does not need it
            or (
                not (_use_aiter_gfx95 or _use_aiter_gfx942)
                and (group.pynccl_comm is None or not group.pynccl_comm.available)
            )
        ):
            return None
        bounds = kv_balanced_row_bounds(
            forward_batch.seq_lens_cpu,
            forward_batch.extend_seq_lens_cpu,
            q_offset,
            tp,
        )
        rank = group.rank_in_group
        print_info_once(
            "DSA indexer: prefill logits/top-k rows split across attn-TP "
            f"(tp={tp}) for extends of at least {min_rows} rows"
        )
        sizes = [hi - lo for lo, hi in zip(bounds[:-1], bounds[1:])]
        return _IndexerTpSplit(group, bounds[rank], bounds[rank + 1], sizes)

    def _forward_cuda_k_only(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        layer_id: int,
        act_quant,
        metadata: BaseIndexerMetadata,
        return_indices: bool = True,
        *,
        num_tokens: Optional[int] = None,
        topk_result: Optional[torch.Tensor] = None,
    ) -> Optional[torch.Tensor]:
        # Shared by the eager path and the graph DSA split-op dispatch. The two
        # keyword args carry the graph contract and default to the eager behavior:
        #   - num_tokens: slice key/out_cache_loc to the unpadded count (the graph
        #     runs at a static padded shape). None => full (eager) shape.
        #   - topk_result: pre-allocated padded buffer to fill in place (a downstream
        #     captured graph reads it at a fixed address). None => return a fresh,
        #     naturally-sized tensor.
        assert (
            forward_batch.forward_mode.is_extend_without_speculative()
            or forward_batch.forward_mode.is_decode_or_idle()
        )

        # Fast path: only compute and store k cache, skip all q and weights ops.
        # num_tokens (graph contract) slices to the unpadded count.
        out_cache_loc = None
        if num_tokens is not None:
            assert num_tokens <= forward_batch.out_cache_loc.shape[0]
            out_cache_loc = forward_batch.out_cache_loc[:num_tokens]
        elif not forward_batch.out_cache_loc.is_contiguous():
            forward_batch.out_cache_loc = forward_batch.out_cache_loc.contiguous()

        cp_active = self.dsa_enable_prefill_cp and is_cp_active(forward_batch)
        # Write the same K representation the decode path reads back: the CUDA
        # fused writer when fusion is on, else the unfused path. ROCm has no
        # k-only fused kernel, so it takes the branch below, where _maybe_rotate
        # skips the Hadamard to match the AITER fused writer.
        if (
            _is_cuda
            and self.use_dsa_indexer_fusion
            and not cp_active
            and self._supports_fused_rope(positions)
        ):
            key_raw, _ = self._fused_k_weights(x)
            cos_sin_cache, positions = self._fused_rope_args(positions)
            if num_tokens is not None:
                assert num_tokens <= key_raw.shape[0]
                key_raw = key_raw[:num_tokens]
                positions = positions[:num_tokens]
            self._fused_k_prepare_and_store(
                key_raw,
                positions,
                forward_batch,
                layer_id,
                act_quant,
                out_cache_loc=out_cache_loc,
                cos_sin_cache=cos_sin_cache,
            )
        else:
            key = self._get_k_bf16(x, positions)
            # Match the full Q/K path: restore global K before the cache write.
            if cp_active:
                key = get_cp_strategy().materialize_full_indexer_k_cache(
                    key, forward_batch
                )
            if num_tokens is not None:
                assert num_tokens <= key.shape[0]
                key = key[:num_tokens]
            self._store_index_k_cache(
                forward_batch=forward_batch,
                layer_id=layer_id,
                key=key,
                act_quant=act_quant,
                out_cache_loc=out_cache_loc,
            )

        # MHA doesn't need topk_indices
        if not return_indices:
            return None

        # MLA: every row fits index_topk, so every key is selected.
        raw_topk_result = metadata.trivial_topk(self.index_topk)
        if topk_result is not None:
            # PCG/BCG: fill the valid prefix of the padded static buffer and
            # leave padded rows at the -1 sentinel.
            topk_result[: raw_topk_result.shape[0]] = raw_topk_result
            return None
        return raw_topk_result

    def _store_index_k_cache(
        self,
        forward_batch: ForwardBatch,
        layer_id: int,
        key: torch.Tensor,
        *,
        act_quant=None,  # fallback only
        out_cache_loc: Optional[torch.Tensor] = None,
    ) -> None:
        """
        Store DSA indexer K cache for current step.

        Preferred: fused_store_index_k_cache(key, cache, out_cache_loc, page_size)
        Fallback : act_quant(key) + token_to_kv_pool.set_index_k_scale_buffer(...)

        out_cache_loc will default to forward_batch.out_cache_loc if not provided.
        """

        if out_cache_loc is None:
            out_cache_loc = forward_batch.out_cache_loc
            if is_cp_active(forward_batch):
                n = cp_live_store_rows(forward_batch, key.shape[0], "indexer K")
                key = key[:n]
                out_cache_loc = out_cache_loc[:n]

        pool = get_token_to_kv_pool()
        if hasattr(pool, "invalidate_index_buffer_for_layer"):
            pool.invalidate_index_buffer_for_layer(layer_id)
        if hasattr(pool, "_is_layer_owned") and not pool._is_layer_owned(layer_id):
            return
        self._write_index_k_cache(
            forward_batch, pool, layer_id, key, act_quant, out_cache_loc
        )

    def _write_index_k_cache(
        self,
        forward_batch: ForwardBatch,
        pool: DSATokenToKVPool,
        layer_id: int,
        key: torch.Tensor,
        act_quant,
        out_cache_loc: torch.Tensor,
    ) -> None:
        if _is_mlu:
            pool.set_index_k_scale_buffer(
                layer_id=layer_id,
                loc=out_cache_loc,
                index_k=key,
                index_k_scale=None,
            )
            return

        dcp_size, dcp_rank = _index_k_dcp()
        mx_logits = Indexer._use_mx_indexer_logits(self)
        assert not (mx_logits and dcp_size > 1), (
            "MX indexer logits do not support DCP index-K writes"
        )
        if (
            _is_cuda
            and (not _is_fp8_fnuz)
            # fused_store_index_k_cache's fp32 scales are not powers of two
            and not mx_logits
            and can_use_dsa_fused_store(
                key.dtype,
                out_cache_loc.dtype,
                pool.index_page_size,
            )
        ):
            # NOTE: wrapper already normalizes shape/contiguity and asserts dtypes.
            if dcp_size > 1:
                buf = pool.get_index_k_with_scale_buffer(layer_id=layer_id)
                fused_store_index_k_cache(
                    key,
                    buf,
                    out_cache_loc,
                    pool.index_page_size,
                    dcp_size=dcp_size,
                    dcp_rank=dcp_rank,
                )
            else:
                for buf, loc, rows in _index_k_write_targets(
                    pool, layer_id, out_cache_loc
                ):
                    fused_store_index_k_cache(
                        key if rows is None else key.index_select(0, rows),
                        buf,
                        loc,
                        pool.index_page_size,
                    )
            return

        assert dcp_size == 1 or _use_aiter_gfx95, (
            "DSA index-K writes under DCP need the CUDA fused store"
        )

        # Fast path: AITER fused quant + cache store
        # When _use_aiter_preshuffle is True we use the new MFMA 16x16 preshuffle
        # layout (page_size>=16). Otherwise we fall back to the legacy row-major
        # layout with page_size=1; the same kv_cache.view works for both cases
        # because page_size is 1 there.
        if _use_aiter:
            if self.fp4_index_k:
                dsa_indexer_hip.store_fp4_index_k(
                    forward_batch, pool, layer_id, key, dcp_size, dcp_rank
                )
                return
            page_size = pool.index_page_size
            buf = pool.get_index_k_with_scale_buffer(layer_id=layer_id)
            kv_cache = buf.view(-1, page_size, 132).view(fp8_dtype)
            out_loc = out_cache_loc
            if dcp_size > 1:
                out_loc = dsa_indexer_hip.dcp_local_store_loc(
                    forward_batch, layer_id, out_loc, dcp_size, dcp_rank
                )
            if not out_loc.is_contiguous():
                out_loc = out_loc.contiguous()
            indexer_k_quant_and_cache(
                key,
                kv_cache,
                out_loc,
                self.block_size,
                self.scale_fmt,
                preshuffle=_use_aiter_preshuffle,
            )
            return

        # Fallback: original path
        assert act_quant is not None
        k_fp8, k_scale = act_quant(
            key, self.block_size, "ue8m0" if mx_logits else self.scale_fmt
        )

        if not out_cache_loc.is_contiguous():
            out_cache_loc = out_cache_loc.contiguous()

        pool.set_index_k_scale_buffer(
            layer_id=layer_id,
            loc=out_cache_loc,
            index_k=k_fp8,
            index_k_scale=k_scale,
        )

    def forward_k_only(
        self,
        *,
        x: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        layer_id: int,
    ) -> None:
        """Write the indexer K cache for the batch's tokens without a top-k."""
        # Only CUDA runs the KV-only draft pass (EagleDraftWorker), where
        # forward_cuda quantizes with the Triton kernel.
        from sglang.kernels.ops.quantization.act_quant_triton import act_quant

        metadata = get_attn_backend().get_indexer_metadata(layer_id, forward_batch)
        if metadata is None:
            return
        self._forward_cuda_k_only(
            x,
            positions,
            forward_batch,
            layer_id,
            act_quant,
            metadata,
            return_indices=False,
        )

    def forward_native(self, *args, **kwargs):
        # The indexer has no pure-torch reference path; it only runs on
        # platforms with a dedicated forward below.
        raise NotImplementedError("Indexer has no native (pure-torch) path")

    def forward_xpu(
        self,
        x: torch.Tensor,
        q_lora: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        layer_id: int,
        return_indices: bool = True,
    ) -> Optional[torch.Tensor]:
        return self.forward_cuda(
            x, q_lora, positions, forward_batch, layer_id, return_indices
        )

    @property
    def topk_output_width(self):
        return self.index_topk

    def forward_cuda(
        self,
        x: torch.Tensor,
        q_lora: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        layer_id: int,
        return_indices: bool = True,
        use_cuda_graph: bool = True,
        # Stored only by the ROCm NoPE prologue's fused FP4 front.
        mla_rows: Optional[Fp8DsMlaRows] = None,
    ) -> Optional[torch.Tensor]:
        # A padded eager IDLE rank has no real requests and therefore no valid
        # DSA page-table rows to index. Return invalid rows with the physical DP
        # shape so later MLP/EP collectives still agree across ranks.
        x_meta = x[0] if isinstance(x, tuple) else x
        if _skips_eager_idle(forward_batch):
            topk_result = _make_eager_idle_topk_result(
                x_meta, self.index_topk, return_indices
            )
            topk_result = _broadcast_indexer_topk_from_rank0(topk_result)
            return maybe_capture_indexer_topk(layer_id, topk_result)

        if _is_hip and not _is_gfx1250_supported:
            from sglang.kernels.ops.quantization.act_quant_tilelang import act_quant
        elif not _is_npu:
            from sglang.kernels.ops.quantization.act_quant_triton import act_quant

        if TYPE_CHECKING:
            assert isinstance(get_token_to_kv_pool(), DSATokenToKVPool)

        in_piecewise_or_breakable_cuda_graph = (
            use_cuda_graph and _is_in_piecewise_or_breakable_cuda_graph()
        )

        # In piecewise/breakable CUDA graph mode, metadata is fetched inside
        # custom ops via get_tc_piecewise_forward_context() to prevent Dynamo
        # from guarding on forward_metadata identity, which changes each replay
        # when init_forward_metadata creates a new ForwardMetadata object.
        if not in_piecewise_or_breakable_cuda_graph:
            metadata = get_attn_backend().get_indexer_metadata(layer_id, forward_batch)
            if metadata is None:
                return None
        else:
            metadata = None

        enable_dual_stream = (
            self.alt_stream is not None
            and get_is_capture_mode()
            and q_lora.shape[0] > 0
            and q_lora.shape[0] <= DUAL_STREAM_TOKEN_THRESHOLD
        )

        # Determine if should skip topk based on sequence length
        # We can only skip the logits computation if cuda graph is not involved
        skip_logits_computation = False
        if not in_piecewise_or_breakable_cuda_graph:
            skip_logits_computation = self._should_skip_logits_computation(
                forward_batch
            )

        # Optimization: fast path when skipping topk computation
        if skip_logits_computation:
            topk_result = self._forward_cuda_k_only(
                x,
                positions,
                forward_batch,
                layer_id,
                act_quant,
                metadata,
                return_indices,
            )
            topk_result = _broadcast_indexer_topk_from_rank0(topk_result)
            return maybe_capture_indexer_topk(layer_id, topk_result)

        # gfx950 fused decode indexer (4 kernels). Returns None -- and touches
        # nothing -- whenever any part of its gate is false, so the standard path
        # below is reached completely unchanged.
        if self.use_gfx950_fused_indexer:
            fused_topk = self._gfx950_fused_decode(
                x,
                q_lora,
                positions,
                forward_batch,
                layer_id,
                metadata,
                in_piecewise_or_breakable_cuda_graph,
            )
            if fused_topk is not None:
                fused_topk = _broadcast_indexer_topk_from_rank0(
                    fused_topk if return_indices else None
                )
                return maybe_capture_indexer_topk(layer_id, fused_topk)

        # When weights_proj is LoRA-wrapped, use an eager module call so the
        # wrapper owns base+delta and no LoRA kernel runs under torch.compile.
        # Fusion folds weights_proj into wk_weights_proj, so weights_proj is
        # absent then; short-circuit before touching it.
        weights_proj_lora = not self.use_dsa_indexer_fusion and getattr(
            self.weights_proj, "set_lora", False
        )

        if (
            self._aiter_fused_fp8_active(forward_batch)
            and not in_piecewise_or_breakable_cuda_graph
            and not weights_proj_lora
        ):
            q_fp8, weights = self._aiter_fused_fp8_prepare_and_store(
                x, q_lora, positions, forward_batch, layer_id
            )
        elif (
            _is_cuda
            and self.use_dsa_indexer_fusion
            and not in_piecewise_or_breakable_cuda_graph
            and forward_batch.attn_cp_metadata is None
            and self._supports_fused_rope(positions)
        ) or (
            self._wk_gate_weight is not None
            and (
                forward_batch.forward_mode.is_decode_or_idle()
                or forward_batch.forward_mode.is_target_verify()
            )
            and not in_piecewise_or_breakable_cuda_graph
            and not weights_proj_lora
            and isinstance(x, torch.Tensor)
            and not is_cp_active(forward_batch)
        ):
            q_fp8, weights = self._fused_q_prepare_and_store(
                x, q_lora, positions, forward_batch, layer_id, act_quant
            )
        elif self.rocm_nope_prologue is not None and self.rocm_nope_prologue.applies(
            x, forward_batch, in_piecewise_or_breakable_cuda_graph, weights_proj_lora
        ):
            q_fp8, weights = self.rocm_nope_prologue.forward(
                self, x, q_lora, forward_batch, layer_id, act_quant, mla_rows=mla_rows
            )
        elif is_graph_dsa_split_op_surface(forward_batch):
            # Prefill under PCG/BCG (including CP) runs the whole indexer as one eager,
            # fusion-aware split op instead of capturing it piecemeal.
            if weights_proj_lora:
                raise RuntimeError(GRAPH_WEIGHTS_PROJ_LORA_ERROR)
            if return_indices:
                topk_result = torch.full(
                    (x_meta.shape[0], self.index_topk),
                    -1,
                    device=x_meta.device,
                    dtype=torch.int32,
                )
            else:
                topk_result = torch.empty(
                    (0, self.index_topk), device=x_meta.device, dtype=torch.int32
                )
            graph_dispatch_fn = (
                bcg_dsa_indexer_prefill_split
                if is_in_breakable_cuda_graph()
                else pcg_dsa_indexer_prefill_split
            )
            # ROCm aiter fused RMSNorm+quant hands over (x, x_s[, x_bf16]).
            x_parts = x if isinstance(x, tuple) else (x,)
            graph_dispatch_fn(
                layer_id=layer_id,
                x=x_parts[0],
                q_lora=q_lora,
                positions=positions,
                topk_result=topk_result,
                x_s=x_parts[1] if len(x_parts) > 1 else None,
                x_bf16=x_parts[2] if len(x_parts) > 2 else None,
            )
            result = _broadcast_indexer_topk_from_rank0(
                topk_result if return_indices else None
            )
            return maybe_capture_indexer_topk(layer_id, result)

        elif (
            self.fp4_index_k
            and forward_batch.forward_mode.is_extend_without_speculative()
        ):
            q_fp8, weights = dsa_indexer_hip.fp4_prefill(
                self,
                x,
                q_lora,
                positions,
                enable_dual_stream,
                forward_batch,
                layer_id,
                act_quant,
            )
        elif enable_dual_stream and forward_batch.forward_mode.is_decode_or_idle():
            current_stream = torch.cuda.current_stream()
            self.alt_stream.wait_stream(current_stream)
            if not self.use_dsa_indexer_fusion:
                if weights_proj_lora:
                    weights = self.weights_proj(x)[0].float() * self.n_heads**-0.5
                else:
                    weights = self._project_and_scale_head_gates(x)
            query, key, weights_raw = self._get_q_k_bf16(
                q_lora, x, positions, enable_dual_stream, forward_batch=forward_batch
            )
            q_fp8, q_scale = self._quantize_query(query, act_quant)
            with torch.cuda.stream(self.alt_stream):
                self._store_index_k_cache(
                    forward_batch=forward_batch,
                    layer_id=layer_id,
                    key=key,
                    act_quant=act_quant,
                )
            current_stream.wait_stream(self.alt_stream)
            if self.use_dsa_indexer_fusion:
                weights = self._scale_head_gates(weights_raw, q_scale)
            else:
                weights = self._apply_q_scale_and_softmax_scale(weights, q_scale)
        else:
            query, key, weights_raw = self._get_q_k_bf16(
                q_lora,
                x,
                positions,
                enable_dual_stream,
                forward_batch=forward_batch,
            )

            if enable_dual_stream:
                current_stream = torch.cuda.current_stream()
                self.alt_stream.wait_stream(current_stream)

                q_fp8, q_scale = self._quantize_query(query, act_quant)
                with torch.cuda.stream(self.alt_stream):
                    self._store_index_k_cache(
                        forward_batch=forward_batch,
                        layer_id=layer_id,
                        key=key,
                        act_quant=act_quant,
                    )
                current_stream.wait_stream(self.alt_stream)
            elif not in_piecewise_or_breakable_cuda_graph:
                q_fp8, q_scale = self._quantize_query(query, act_quant)
                self._store_index_k_cache(
                    forward_batch=forward_batch,
                    layer_id=layer_id,
                    key=key,
                    act_quant=act_quant,
                )
            else:
                # Graph paths not handled by the full DSA indexer split op
                # still need q_fp8 for paged topk and q_scale for
                # logits_head_gate_graph. K-cache storage is handled by the
                # full graph split path when prefill requires it.
                q_fp8, q_scale = self._quantize_query(query, act_quant)

            # aiter (ROCm gfx95): the 3-tuple (fp8, scale, bf16) from
            # fused_rms_fp8_group_quant is passed directly to _get_logits_head_gate,
            # which extracts the bf16 tensor via _project_head_gates,
            # completely skipping the FP8 dequantization path below.
            if (
                _use_aiter
                and _is_gfx95_supported
                and isinstance(x, tuple)
                and len(x) == 3
            ):
                x_for_gate = x
            elif isinstance(x, tuple):
                assert len(x) in (
                    2,
                    3,
                ), "For tuple input, only (x, x_s) or (x, x_s, y) formats are accepted"
                x_q, x_s = x[0], x[1]
                if (
                    x_s is not None
                    and x_q.dim() == 2
                    and x_s.dim() == 2
                    and x_q.shape[0] == x_s.shape[0]
                ):
                    m, n = x_q.shape
                    ng = x_s.shape[1]
                    if ng > 0 and n % ng == 0:
                        group = n // ng
                        x_for_gate = (
                            x_q.to(torch.float32)
                            .view(m, ng, group)
                            .mul_(x_s.to(torch.float32).unsqueeze(-1))
                            .view(m, n)
                            .to(torch.bfloat16)
                        )
                    else:
                        x_for_gate = x_q.to(torch.bfloat16)
                else:
                    x_for_gate = x_q.to(torch.bfloat16)
            else:
                x_for_gate = x

            if in_piecewise_or_breakable_cuda_graph:
                if self.use_dsa_indexer_fusion:
                    weights = (
                        scale_head_gate_graph(
                            weights_raw,
                            self.n_heads**-0.5,
                            self.softmax_scale,
                            q_scale,
                        )
                        if _is_cuda
                        else self._scale_head_gates(weights_raw, q_scale)
                    )
                else:
                    if weights_proj_lora:
                        raise RuntimeError(GRAPH_WEIGHTS_PROJ_LORA_ERROR)
                    weights = logits_head_gate_graph(
                        x_for_gate,
                        self.weights_proj.weight,
                        self.n_heads**-0.5,
                        self.softmax_scale,
                        q_scale,
                    )
            elif self.use_dsa_indexer_fusion:
                weights = self._scale_head_gates(weights_raw, q_scale)
            elif weights_proj_lora:
                weights = self.weights_proj(x_for_gate)[0].float() * self.n_heads**-0.5
                weights = self._apply_q_scale_and_softmax_scale(weights, q_scale)
            else:
                weights = self._get_logits_head_gate(x_for_gate, q_scale)

        if _is_cuda or _is_hip or _is_xpu:
            # In piecewise/breakable CUDA graph, any access to seq_lens_cpu
            # creates a Dynamo shape guard. These graph modes never have empty
            # batches.
            if not in_piecewise_or_breakable_cuda_graph:
                if forward_batch.seq_lens.numel() == 0:
                    # this seems b/c max-pad, no worries?
                    # if x.shape[0] != 0:
                    #     print(
                    #         "HACK: seq_lens empty but x not empty, hackily return all-invalid topk_result"
                    #     )
                    topk_result = torch.full(
                        (x_meta.shape[0], self.index_topk),
                        -1,
                        dtype=torch.int,
                        device=x_meta.device,
                    )
                    topk_result = _broadcast_indexer_topk_from_rank0(topk_result)
                    return maybe_capture_indexer_topk(layer_id, topk_result)

            if (
                forward_batch.forward_mode.is_decode_or_idle()
                or forward_batch.forward_mode.is_target_verify()
                or forward_batch.forward_mode.is_draft_extend_v2()
            ):
                topk_result = self._get_topk_paged(
                    forward_batch, layer_id, q_fp8, weights, metadata
                )
            else:
                # In-graph (PCG/BCG) non-CP prefill is handled earlier by the
                # graph DSA split-op dispatch, so only the eager path reaches
                # here.
                assert not in_piecewise_or_breakable_cuda_graph, (
                    "Internal error: in-graph DSA prefill must go through the "
                    "graph DSA split-op dispatch"
                )
                topk_result = self._get_topk_ragged(
                    forward_batch,
                    layer_id,
                    q_fp8,
                    weights,
                    metadata,
                    x=x,
                )
        else:
            raise NotImplementedError("DSA indexer only supports CUDA, HIP, and NPU")
        topk_result = _broadcast_indexer_topk_from_rank0(topk_result)
        return maybe_capture_indexer_topk(layer_id, topk_result)

    def forward_mlu(
        self,
        x: torch.Tensor,
        q_lora: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        layer_id: int,
        return_indices: bool = True,
    ) -> Optional[torch.Tensor]:
        """Dispatch MLU Indexer execution and broadcast the completed top-k."""

        if is_graph_dsa_split_op_surface(forward_batch):
            topk_result = torch.empty(
                (x.shape[0], self.index_topk)
                if return_indices
                else (0, self.index_topk),
                dtype=torch.int32,
                device=x.device,
            )
            bcg_dsa_indexer_prefill_split(
                layer_id=layer_id,
                x=x,
                q_lora=q_lora,
                positions=positions,
                topk_result=topk_result,
            )
            return _broadcast_indexer_topk_from_rank0(
                topk_result if return_indices else None
            )

        if forward_batch.forward_mode.is_idle() or x.numel() == 0:
            # DP-attention idle ranks can still carry dummy token rows. Skip the
            # indexer before touching metadata, TMO, or their dummy cache slots.
            if return_indices:
                return torch.empty(
                    (0, self.index_topk), dtype=torch.int32, device=q_lora.device
                )
            return None

        metadata = get_attn_backend().get_indexer_metadata(
            layer_id=layer_id, forward_batch=forward_batch
        )
        if metadata is None:
            return None
        topk_result = self._forward_mlu_indexer(
            x=x,
            q_lora=q_lora,
            positions=positions,
            forward_batch=forward_batch,
            layer_id=layer_id,
            metadata=metadata,
            return_indices=return_indices,
        )
        return _broadcast_indexer_topk_from_rank0(topk_result)

    def _forward_mlu_indexer(
        self,
        *,
        x: torch.Tensor,
        q_lora: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        layer_id: int,
        metadata: MLUDSAIndexerMetadata,
        return_indices: bool,
        topk_result: Optional[torch.Tensor] = None,
    ) -> Optional[torch.Tensor]:
        """Store index keys and select slots for eager execution and BCG replay.

        BCG supplies a fixed output buffer. The caller handles padding and broadcast.
        """
        is_prefill = forward_batch.forward_mode.is_extend_without_speculative()
        meta = metadata.attn_metadata
        active_token_count = meta.query_len_sum if is_prefill else q_lora.shape[0]
        if meta.indexer_positions is None:
            meta.indexer_positions = (
                positions[:active_token_count].to(torch.int32).contiguous()
            )
        positions = meta.indexer_positions
        x = x[:active_token_count]
        q_lora = q_lora[:active_token_count]
        skip_logits = is_prefill and meta.max_seq_len_kv <= self.index_topk
        if not return_indices or skip_logits:
            key = self._get_k_bf16(x=x, positions=positions)
        else:
            query, key, _ = self._get_q_k_bf16(
                q_lora=q_lora,
                x=x,
                positions=positions,
                enable_dual_stream=False,
                forward_batch=forward_batch,
            )

        self._store_index_k_cache(
            forward_batch=forward_batch,
            layer_id=layer_id,
            key=key,
            out_cache_loc=meta.get_slot_mapping(
                forward_batch.out_cache_loc, active_token_count
            ),
        )
        if not return_indices:
            return None

        if skip_logits:
            selected = meta.k_only_slots
            if selected is None or selected.shape[1] != self.index_topk:
                dummy_logits = torch.zeros(
                    (active_token_count, self.index_topk),
                    dtype=torch.float32,
                    device=q_lora.device,
                )
                selected = metadata.topk_transform(
                    logits=dummy_logits, topk=self.index_topk
                )
                meta.k_only_slots = selected
            if topk_result is None:
                return selected
            topk_result[:active_token_count].copy_(selected)
            return topk_result

        metadata.prepare_scored_context_lens(layer_id=layer_id, topk=self.index_topk)
        weights = self._project_and_scale_head_gates(x) * self.softmax_scale
        weights = weights.contiguous().unsqueeze(-1)
        if is_prefill:
            groups = metadata.prepare_ragged_groups(
                pool=get_token_to_kv_pool(),
                get_budget_bytes=self._get_mqa_logits_budget_bytes,
                prefix_lens_cpu=forward_batch.extend_prefix_lens_cpu,
            )
            if topk_result is None:
                topk_result = torch.empty(
                    (active_token_count, self.index_topk),
                    dtype=torch.int32,
                    device=query.device,
                )
            if groups:
                for rows, group in groups:
                    self._get_topk_ragged(
                        forward_batch=forward_batch,
                        layer_id=layer_id,
                        q_fp8=query[rows],
                        weights=weights[rows],
                        metadata=group,
                        topk_result=topk_result[rows],
                    )
                return topk_result
            return self._get_topk_ragged(
                forward_batch=forward_batch,
                layer_id=layer_id,
                q_fp8=query,
                weights=weights,
                metadata=metadata,
                topk_result=topk_result,
            )
        return self._get_topk_paged(
            forward_batch=forward_batch,
            layer_id=layer_id,
            q_fp8=query,
            weights=weights,
            metadata=metadata,
        )
