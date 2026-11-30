from __future__ import annotations

import contextlib
import logging
from typing import TYPE_CHECKING, Any, Dict, List, NamedTuple, Optional, Tuple, Union

import torch
from einops import rearrange

from sglang.kernels.fused_op import BaseFusedOp
from sglang.kernels.ops.attention.dsa.fp8_fused_writer_hip import (
    aiter_fused_fp8_qk_write,
    aiter_fused_fp8_writer_available,
    fused_fp8_writer_geometry_supported,
    prepare_aiter_rope_caches,
)
from sglang.kernels.ops.attention.dsa.head_gate import indexer_q_quant_head_gate
from sglang.kernels.ops.attention.dsa.litetopk_prefill import (
    fp8_indexer_topk,
    is_fp8_indexer_supported,
)
from sglang.kernels.ops.attention.topk_page_table import topk_page_table_transform_
from sglang.kernels.ops.kvcache import dsa_index_k_cache as index_buf_accessor
from sglang.kernels.ops.kvcache.dsa_fused_store_index_cache import (
    can_use_dsa_fused_store,
    can_use_nsa_fused_store_mxfp4,
    fused_store_index_k_cache,
    fused_store_index_k_mxfp4_cache,
)
from sglang.kernels.ops.quantization.fp8_kernel import fp8_dtype, is_fp8_fnuz
from sglang.kernels.ops.quantization.int8_kernel import per_token_quant_int8
from sglang.srt.compilation.compilation_config import register_split_op
from sglang.srt.environ import envs
from sglang.srt.layers.attention.dsa.dsa_dcp import (
    dcp_all_gather_rows_,
    dcp_split_rows,
)
from sglang.srt.layers.attention.dsa.dsa_dcp_sharded import (
    dcp_all_visible,
    dcp_gather_request_rows,
    dcp_local_topk,
    dcp_localize_compact,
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
from sglang.srt.layers.attention.dsa.dsa_topk_backend import TopkTransformMethod
from sglang.srt.layers.attention.dsa.paged_mqa_logits_backend import (
    DSAPagedMQALogitsBackend,
)
from sglang.srt.layers.attention.dsa.utils import (
    aiter_can_use_preshuffle_paged_mqa,
    fp8_mqa_logits_bf16,
    gfx950_fused_indexer_runtime_ok,
    gfx950_model_shape_supported,
    hadamard_preserved,
    is_dsa_enable_prefill_cp,
    is_graph_dsa_split_op_surface,
    resolve_fp8_mqa_logits_fn,
    resolve_fp8_paged_mqa_logits_fn,
    resolve_num_sms,
    resolve_paged_mqa_logits_metadata_fn,
    use_bf16_indexer_logits,
)
from sglang.srt.layers.attention.graph_variants import DSA_DENSE
from sglang.srt.layers.attention.kv_shard_hooks import get_kv_shard_pool
from sglang.srt.layers.attention.mqa_logits_utils import (
    MQA_LOGITS_BYTES_PER_ELEM,
    MQA_LOGITS_MAX_BYTES_ROCM,
    MQA_LOGITS_STATIC_SKIP_ELEMS,
    MQA_LOGITS_TOTAL_MEM_FRACTION,
    SailPagedMQAMetadata,
    mqa_logits_budget_bytes,
    mqa_logits_free_mem_fraction,
    mqa_logits_row_bytes,
    mqa_logits_should_chunk,
    mqa_logits_static_budget_bytes,
    sail_mqa_logits,
    sail_paged_mqa_logits,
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
    get_bool_env_var,
    get_device_sm,
    is_cuda,
    is_gfx95_supported,
    is_gfx1250_supported,
    is_hip,
    is_npu,
    is_sail,
    is_xpu,
    print_info_once,
)
from sglang.srt.utils.custom_op import register_custom_op

logger = logging.getLogger(__name__)
_FUSED_FP8_WRITER_LOGGED = False

# Cached env flag: enable NaN check on logits before topk_transform.
_enable_logits_nan_check = envs.SGLANG_BF16_TOPK_DEBUG.get()
_is_cuda = is_cuda()
_is_hip = is_hip()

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

# Module-level fusion default (per-instance ``use_dsa_indexer_fusion`` additionally
# consults ``is_neox_style``). Used by the LoRA manager to reject indexer adapters
# while Q/K fusion is active, because fusion folds their target modules away.
_use_dsa_indexer_fusion = _is_cuda and not envs.SGLANG_DISABLE_DSA_INDEXER_FUSION.get()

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
else:
    pick_dsl_expand = None

_use_aiter = get_bool_env_var("SGLANG_USE_AITER") and _is_hip
_is_fp8_fnuz = is_fp8_fnuz()
_is_gfx95_supported = is_gfx95_supported()
_use_aiter_gfx95 = _use_aiter and _is_gfx95_supported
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
if _is_cuda:
    try:
        import deep_gemm
    except ImportError as e:
        deep_gemm = e

if _is_xpu:
    from sgl_kernel import fp8_mqa_logits as sgl_fp8_mqa_logits
    from sgl_kernel import fp8_paged_mqa_logits as sgl_fp8_paged_mqa_logits

if _use_aiter:
    from aiter.ops.cache import indexer_k_quant_and_cache
if _is_gfx95_supported:
    from sglang.srt.layers.attention.dsa import dsa_indexer_hip

from sglang.srt.layers import deep_gemm_wrapper
from sglang.srt.layers.attention.kv_shard_hooks import get_kv_shard_pool
from sglang.srt.layers.cp.base import get_cp_strategy
from sglang.srt.layers.cp.utils import is_cp_active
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

if TYPE_CHECKING:
    from sglang.srt.mem_cache.memory_pool import DSATokenToKVPool


DUAL_STREAM_TOKEN_THRESHOLD = 1024 if _is_cuda else 0
# decode rows up to which the merged [wk | weights_proj] GEMM uses tiny_gemm
# (cuBLAS beyond: same at 32 rows, faster at 48+ on B300)
_MERGED_K_GATE_MAX_M = 16


class _IndexerTpSplit(NamedTuple):
    group: Any  # attn-TP GroupCoordinator
    row_lo: int
    row_hi: int
    rows_per_rank: List[int]


if _is_cuda or _is_hip:
    # Plain-torch graph helpers: usable wherever the split-op surface is.
    from sglang.srt.layers.attention.dsa.head_gate import (
        logits_head_gate_graph,
        scale_head_gate_graph,
        scale_head_gate_no_q_scale_graph,
    )


def _check_logits_nan_in_valid_range(
    logits: torch.Tensor,
    ks: torch.Tensor,
    ke: torch.Tensor,
    row_offset: int = 0,
) -> None:
    """Fail fast if *logits* contains NaN within valid range [ks, ke)."""
    col_idx = torch.arange(logits.shape[1], device=logits.device)
    valid_mask = (col_idx.unsqueeze(0) >= ks.unsqueeze(1)) & (
        col_idx.unsqueeze(0) < ke.unsqueeze(1)
    )
    if (torch.isnan(logits) & valid_mask).any().item():
        nan_in_valid = (torch.isnan(logits) & valid_mask).sum().item()
        total_valid = valid_mask.sum().item()
        nan_rows = torch.where((torch.isnan(logits) & valid_mask).any(dim=1))[0]
        if nan_rows.numel() > 0:
            r = nan_rows[0].item()
            ks_v, ke_v = ks[r].item(), ke[r].item()
            raise RuntimeError(
                f"NaN detected in valid range of logits! "
                f"shape={logits.shape}, dtype={logits.dtype}, "
                f"NaN in valid={nan_in_valid}/{total_valid}, "
                f"first NaN row={row_offset + r}, valid range [{ks_v},{ke_v}). "
                f"Likely upstream mqa_logits kernel bug."
            )
        raise RuntimeError(
            f"NaN detected in valid range of logits! "
            f"shape={logits.shape}, dtype={logits.dtype}, "
            f"NaN in valid={nan_in_valid}/{total_valid}. "
            f"Likely upstream mqa_logits kernel bug."
        )


if _is_cuda:
    from sglang.kernels.ops.attention.dsa.indexer_k import (
        can_use_k_indexer_norm_rope_store_mxfp4,
        fused_k_indexer_norm_rope,
        fused_k_indexer_norm_rope_store,
        fused_k_indexer_norm_rope_store_mxfp4,
    )
    from sglang.kernels.ops.attention.dsa.indexer_q import (
        fused_q_indexer_rope_first_fp4_quant,
        fused_q_indexer_rope_first_int8_quant,
        fused_q_indexer_rope_first_quant,
    )

    # In-graph (PCG/BCG) head gate for the NON-prefill path

    def _logits_head_gate_pcg_fake_impl(
        x: torch.Tensor,
        weight: torch.Tensor,
        n_heads_inv_sqrt: float,
        softmax_scale: float,
        q_scale: torch.Tensor,
    ) -> torch.Tensor:
        return torch.empty(
            (x.shape[0], weight.shape[0], q_scale.shape[-1]),
            dtype=torch.float32,
            device=x.device,
        )

    @register_custom_op(fake_impl=_logits_head_gate_pcg_fake_impl)
    def logits_head_gate_no_q_scale_pcg(
        x: torch.Tensor,
        weight: torch.Tensor,
        n_heads_inv_sqrt: float,
        softmax_scale: float,
    ) -> torch.Tensor:
        out = torch.mm(x, weight.t(), out_dtype=torch.float32)
        weights = out * n_heads_inv_sqrt
        weights = weights.unsqueeze(-1) * softmax_scale
        return weights

    @register_custom_op(mutates_args=["topk_indices"])
    @register_split_op()
    def broadcast_indexer_topk_from_rank0_(topk_indices: torch.Tensor) -> None:
        _broadcast_indexer_topk_from_rank0_impl(topk_indices)


def is_dsa_prefill_cp_in_seq_split() -> bool:
    """Check if DSA prefill is in context-parallel sequence split mode.

    TODO: This is a stub for PPU CP support. Implement when CP is fully ported.
    """
    return False


def _broadcast_indexer_topk_from_rank0_impl(topk_indices: torch.Tensor) -> None:
    group = get_parallel().attn_tp_group
    if group.world_size == 1:
        return

    # PyNCCL is the faster path under capture, but it is not a precondition:
    # a split attn-TP group is built without one (parallel_state.py), and the
    # process-group broadcast captures and replays correctly.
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
    else:
        from sglang.kernels.ops.quantization.hadamard import hadamard_transform

    hidden_size = x.size(-1)
    assert (hidden_size & (hidden_size - 1)) == 0, (
        "Hidden size must be a power of 2 for Hadamard transform."
    )
    return hadamard_transform(x, scale=hidden_size**-0.5)


class Indexer(DSANPUIndexerMixin, BaseFusedOp):
    _MQA_LOGITS_BYTES_PER_ELEM = MQA_LOGITS_BYTES_PER_ELEM
    _MQA_LOGITS_STATIC_SKIP_ELEMS = MQA_LOGITS_STATIC_SKIP_ELEMS
    _MQA_LOGITS_TOTAL_MEM_FRACTION = MQA_LOGITS_TOTAL_MEM_FRACTION
    _MQA_LOGITS_MAX_BYTES_ROCM = MQA_LOGITS_MAX_BYTES_ROCM
    # Index-K bytes per token: 128 FP8 values and one FP32 scale.
    _HEAD_DIM_WITH_SF = 132
    # ROCm (AITER) parts, set by dsa_indexer_hip.init_indexer_hip
    _hist_topk = None
    fp4_index_k = False
    rocm_nope_prologue = None
    # One measured budget per device for the process lifetime.
    _mqa_logits_budget_bytes: Dict[int, int] = {}

    @staticmethod
    def _mqa_logits_free_mem_fraction() -> float:
        return mqa_logits_free_mem_fraction()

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
    ):
        super().__init__()
        index_rope_dim = getattr(config, "index_rope_dim", None)
        if index_rope_dim is not None:
            rope_head_dim = index_rope_dim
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
        self.fused_indexer_hadamard = is_neox_style
        # BF16 is retained for PPU accuracy/debugging; older PPU revisions use
        # INT8 while newer revisions default to FP8 unless MXFP4 is selected.
        self.bf16_indexer = envs.SGLANG_SAIL_BF16_INDEXER.get() and is_sail()
        if self.bf16_indexer and not hasattr(deep_gemm, "bf16_mqa_logits"):
            raise ValueError(
                "Installed PPU DeepGEMM has no BF16 weighted indexer; unset SGLANG_SAIL_BF16_INDEXER"
            )
        self.use_fp8 = 0
        self.use_int8 = 0
        if not self.bf16_indexer:
            if is_sail() and get_device_sm() < 89:
                self.use_int8 = 1
            else:
                self.use_fp8 = 1

        from sglang.kernels.ops.attention.dsa.triton_kernel import (
            MXFP_BLOCK_SIZE,
            is_fp4_indexer_cache_enabled,
        )

        self.use_fp4 = is_sail() and is_fp4_indexer_cache_enabled()
        if self.use_fp4:
            # FP4 is mutually exclusive with BF16/INT8/FP8 because it owns the
            # K-cache layout and Q-side quantization path.
            assert not self.bf16_indexer, (
                "FP4 indexer cache is incompatible with bf16_indexer"
            )
            assert not self.use_int8, (
                "FP4 indexer cache is incompatible with int8 indexer"
            )
            self.use_fp8 = 0
            assert (
                self.head_dim == 128 and self.head_dim % MXFP_BLOCK_SIZE.value == 0
            ), (
                f"index_head_dim={self.head_dim} must be divisible by MXFP4 block {MXFP_BLOCK_SIZE.value}"
            )

        self.use_dsa_indexer_fusion = self._can_use_dsa_indexer_fusion(
            config, is_neox_style
        )
        index_k_uses_rmsnorm = (
            config is not None
            and getattr(config, "index_k_norm_type", "layer") == "rms"
        )
        aiter_fused_fp8_requested = (
            _is_hip
            and _use_aiter
            and not envs.SGLANG_DISABLE_AITER_FUSED_FP8_DSA_INDEXER.get()
        )
        self.use_aiter_fused_fp8_writer = (
            aiter_fused_fp8_requested
            and not self.skip_rope
            and not index_k_uses_rmsnorm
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
            self.wk_weights_proj = ReplicatedLinear(
                self.hidden_size,
                self.head_dim + self.n_heads,
                bias=False,
                params_dtype=torch.bfloat16,
                prefix=add_prefix("wk_weights_proj", prefix),
            )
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
                    else (torch.bfloat16 if _use_aiter else torch.float32)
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
        if (
            aiter_fused_fp8_requested
            and not self.use_aiter_fused_fp8_writer
            and envs.SGLANG_DISABLE_AITER_FUSED_FP8_DSA_INDEXER.is_set()
        ):
            logger.warning(
                "SGLANG_DISABLE_AITER_FUSED_FP8_DSA_INDEXER=0 but unsupported; "
                "using the legacy ROCm indexer writer"
            )
        elif self.use_aiter_fused_fp8_writer:
            self._fused_fp8_rope_cache_key = None
            self._fused_fp8_cos_cache = None
            self._fused_fp8_sin_cache = None
        self.softmax_scale = self.head_dim**-0.5
        # [wk | weights_proj] rows for the merged GEMM
        self._wk_gate_weight: Optional[torch.Tensor] = None
        self.num_init_tokens = self.num_local_tokens = 0
        # Prefill extends with at least this many rows split the indexer (logits and
        # top-k) across the attention-TP ranks; None never splits.
        self.tp_split_min_rows: Optional[int] = None
        if config is not None:
            self.num_init_tokens = getattr(config, "index_init_tokens", 0)
            self.num_local_tokens = getattr(config, "index_local_tokens", 0)
        # Prefill top-k from the sampled-threshold fp8 indexer (kernels/ops/attention/dsa/litetopk_prefill): 32 or 64
        # index heads, a supported top-k and no forced init / local tokens.
        self.use_prefill_lite_topk = (
            envs.SGLANG_OPT_USE_PREFILL_LITE_TOPK.get()
            and envs.SGLANG_DSA_FUSE_TOPK.get()
            and is_fp8_indexer_supported()
            and self.n_heads in (32, 64)
            and self.index_topk in (512, 1024, 2048)
            and self.num_init_tokens == 0
            and self.num_local_tokens == 0
        )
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
            max_ctx = getattr(config, "max_position_embeddings", 0) or 0
            from sglang.srt.mem_cache.allocation_sizing import (
                get_req_to_token_headroom,
            )

            headroom = get_req_to_token_headroom()
            if max_ctx:
                pages = -(-(max_ctx + headroom) // 64) + _PAGE_SLACK
                max_ctx = pages * 64
            if max_ctx:
                prealloc_workspace(
                    device=torch.device("cuda", torch.cuda.current_device()),
                    max_cols=max_ctx,
                    fp8_dtype=fp8_dtype,
                )

        if _use_aiter_gfx95:
            dsa_indexer_hip.init_indexer_hip(self, config)

        # After the gfx950 fused indexer's gate, which may turn the writer off.
        global _FUSED_FP8_WRITER_LOGGED
        if self.use_aiter_fused_fp8_writer and not _FUSED_FP8_WRITER_LOGGED:
            logger.info("Enabled AITER fused FP8 DSA indexer writer")
            _FUSED_FP8_WRITER_LOGGED = True

    def _can_use_dsa_indexer_fusion(self, config, is_neox_style: bool) -> bool:
        if is_sail() and not self.use_fp8:
            return (
                _is_cuda
                and (self.use_fp4 or self.use_int8)
                and self.head_dim == 128
                and self.rope_head_dim == 64
                and not is_neox_style
                and not self.fused_indexer_hadamard
                and not self.skip_rope
                and not envs.SGLANG_DISABLE_DSA_INDEXER_FUSION.get()
            )
        return (
            _is_cuda
            and not envs.SGLANG_DISABLE_DSA_INDEXER_FUSION.get()
            and (not is_neox_style or getattr(config, "index_fused_neox_rope", False))
            and not self.skip_rope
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
        if self.bf16_head_gate:
            return self._bf16_head_gate(x)
        return self._project_and_scale_head_gates_fp32(x)

    def _get_logits_head_gate(
        self, x: Union[torch.Tensor, Tuple[torch.Tensor, ...]], q_scale: torch.Tensor
    ):
        if self.bf16_head_gate:
            return self._apply_q_scale_and_softmax_scale(
                self._bf16_head_gate(x), q_scale
            )
        return self._get_logits_head_gate_fp32(x, q_scale)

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
    def _get_logits_head_gate_no_q_scale(
        self, x: Union[torch.Tensor, Tuple[torch.Tensor, ...]]
    ):
        # FP4 indexer path: per-block Q scales travel alongside Q values, so
        # there is no per-token scalar to fold into the head-gate weights.
        # Both paged and ragged PPU MXFP4 MQA consume BF16 weights.
        weights = self._project_and_scale_head_gates(x)
        weights = weights.unsqueeze(-1) * self.softmax_scale
        return weights.to(torch.bfloat16)

    @torch.compile(dynamic=True)
    def _apply_q_scale_and_softmax_scale(
        self, weights: torch.Tensor, q_scale: torch.Tensor
    ):
        return weights.unsqueeze(-1) * q_scale * self.softmax_scale

    @torch.compile(dynamic=True)
    def _scale_head_gates(self, weights_raw: torch.Tensor, q_scale: torch.Tensor):
        weights = weights_raw * self.n_heads**-0.5
        weights = weights.unsqueeze(-1) * q_scale * self.softmax_scale
        # bf16_indexer passes q_scale=1 (python scalar), so the result stays
        # bf16; DeepGEMM mqa_logits requires fp32 weights. The quant paths
        # already promote to fp32 via the fp32 q_scale tensor.
        return weights.to(torch.float32)

    @torch.compile(dynamic=True)
    def _scale_head_gates_no_q_scale(self, weights_raw: torch.Tensor):
        weights = weights_raw * self.n_heads**-0.5
        return (weights.unsqueeze(-1) * self.softmax_scale).to(torch.float32)

    def _fused_k_weights(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # [key | head gate] output of a merged wk / weights_proj GEMM
        if self.use_dsa_indexer_fusion:
            kw = self.wk_weights_proj(x)[0]
        else:
            from sglang.kernels.ops.gemm.tiny_gemm import tiny_gemm_bf16

            if x.shape[0] <= _MERGED_K_GATE_MAX_M:
                kw = tiny_gemm_bf16(x, self._wk_gate_weight)
            else:
                kw = torch.mm(x, self._wk_gate_weight.t())
        key, weights_raw = kw.split([self.head_dim, self.n_heads], dim=-1)
        if is_sail():
            return key.contiguous(), weights_raw.contiguous()
        return key, weights_raw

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
        )

    def _should_skip_logits_computation(self, forward_batch: ForwardBatch) -> bool:
        if self.bf16_indexer:
            return False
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
            # Eager k-only decode skip is validated on ROCm and PPU.
            if not (_is_hip or is_sail()):
                return False
            if fb.seq_lens_cpu is not None and fb.seq_lens_cpu.numel() > 0:
                max_kv_len = int(fb.seq_lens_cpu.max().item())
            elif fb.seq_lens is not None and fb.seq_lens.numel() > 0:
                max_kv_len = int(fb.seq_lens.max().item())
            else:
                return False
            return max_kv_len <= self.index_topk

        return False

    def _get_mqa_logits_dispatch(
        self,
        q,
        kv: Tuple[torch.Tensor, ...],
        weights: torch.Tensor,
        cu_seq_len_k_start: torch.Tensor,
        cu_seq_len_k_end: torch.Tensor,
        clean_logits: bool = True,
        force_unfused_topk: bool = False,
        max_seqlen_k: int = 0,
    ):
        if (
            is_sail()
            and not self.bf16_indexer
            and not (self.use_fp8 and envs.SGLANG_FP8_PAGED_MQA_LOGITS_TORCH.get())
        ):
            if self.use_int8:
                kv = (kv[0].view(torch.int8), kv[1])
                weights = weights.to(
                    torch.float32
                    if force_unfused_topk
                    or not envs.SGLANG_DSA_USE_DSV4_BF16_TOPK.get()
                    else torch.bfloat16
                )
            elif self.use_fp8:
                kv = (kv[0].view(torch.float8_e4m3fn), kv[1])
            return sail_mqa_logits(
                q,
                kv,
                weights,
                cu_seq_len_k_start,
                cu_seq_len_k_end,
                max_seqlen_k=max_seqlen_k if self.use_fp4 else 0,
            )
        if self.use_fp4:
            # FP4 path: q = (q_packed_uint8, q_sf_int32), kv = (k_packed_uint8, k_sf_int32_byte).
            # DeepGEMM expects q/k packed values as int8 (kPackedFP4) and
            # ue8m0 scale bytes reinterpreted as int32 (4 ue8m0 → 1 int32).
            assert isinstance(q, tuple) and len(q) == 2
            assert isinstance(kv, tuple) and len(kv) == 2
            q_packed, q_sf = q
            k_packed, k_sf = kv
            q_packed_int8 = q_packed.contiguous().view(torch.int8)
            k_packed_int8 = k_packed.contiguous().view(torch.int8)
            logits = deep_gemm.fp8_fp4_mqa_logits(
                (q_packed_int8, q_sf),
                (k_packed_int8, k_sf),
                weights.to(torch.bfloat16),
                cu_seq_len_k_start,
                cu_seq_len_k_end,
                max_seqlen_k=k_packed.shape[0],
            )
            from sglang.kernels.ops.attention.dsa.ppu_logits import (
                restore_ragged_logits,
            )

            # Native MXFP4 emits compressed rows; the target top-k uses global columns.
            return restore_ragged_logits(
                logits,
                cu_seq_len_k_start,
                cu_seq_len_k_end,
                k_packed.shape[0],
                torch.float32
                if force_unfused_topk or not envs.SGLANG_DSA_USE_DSV4_BF16_TOPK.get()
                else torch.bfloat16,
            )

        assert isinstance(q, torch.Tensor)
        if not self.bf16_indexer:
            assert (
                isinstance(kv, tuple)
                and len(kv) == 2
                and all(isinstance(kvi, torch.Tensor) for kvi in kv)
            )

        if self.bf16_indexer:
            kv_cache = kv[0].view(torch.bfloat16)
            # bf16 backend always emits fp32 logits (no logits_dtype param), safe for both topk paths.
            return deep_gemm.bf16_mqa_logits(
                q,
                kv_cache,
                weights,
                cu_seq_len_k_start,
                cu_seq_len_k_end,
                clean_logits=clean_logits,
            )
        elif self.use_fp8:
            kv_cache = (kv[0].view(torch.float8_e4m3fn), kv[1])
            return resolve_fp8_mqa_logits_fn()(
                q,
                kv_cache,
                weights,
                cu_seq_len_k_start,
                cu_seq_len_k_end,
                clean_logits=clean_logits,
            )
        elif self.use_int8:
            kv_cache = (kv[0].view(torch.int8), kv[1])
            logits_dtype = (
                torch.float32
                if force_unfused_topk or not envs.SGLANG_DSA_USE_DSV4_BF16_TOPK.get()
                else torch.bfloat16
            )
            # Legacy INT8 selects its output dtype from the gate tensor.
            return deep_gemm.int8_mqa_logits(
                q,
                kv_cache,
                weights.to(logits_dtype),
                cu_seq_len_k_start,
                cu_seq_len_k_end,
                clean_logits=clean_logits,
            )
        raise NotImplementedError

    def _sail_paged_mqa_metadata_extra(self):
        # Packed MXFP4 bytes are stored as uint8 but the native ABI identifies
        # this format as int8; dimensions remain logical, not packed.
        dtype = (
            torch.int8
            if self.use_fp4 or self.use_int8
            else torch.bfloat16
            if self.bf16_indexer
            else torch.float8_e4m3fn
        )
        return (1, self.n_heads, self.head_dim, dtype)

    def _get_paged_mqa_logits_dispatch(
        self,
        q,
        kv_cache: torch.Tensor,
        weights: torch.Tensor,
        context_lens: torch.Tensor,
        block_table: torch.Tensor,
        schedule_meta: Optional[torch.Tensor | SailPagedMQAMetadata],
        max_context_len: int,
        clean_logits: bool = True,
        indices: Optional[torch.Tensor] = None,
    ):
        if (
            is_sail()
            and not self.bf16_indexer
            and not (self.use_fp8 and envs.SGLANG_FP8_PAGED_MQA_LOGITS_TORCH.get())
        ):
            return sail_paged_mqa_logits(
                q,
                kv_cache,
                weights,
                context_lens,
                block_table,
                schedule_meta,
                max_context_len,
                indices=indices,
            )
        if self.use_fp4:
            # FP4 paged path: q = (q_packed_4d_uint8, q_sf_3d_int32). kv_cache is the
            # FP4 4-D byte view (num_pages, block_kv, 1, fp4_with_sf_bytes=68);
            # DeepGEMM does its own per-segment view internally. q_packed must be
            # int8 (kPackedFP4).
            assert isinstance(q, tuple) and len(q) == 2
            q_packed, q_sf = q
            q_packed_int8 = q_packed.contiguous().view(torch.int8)
            logits = deep_gemm.fp8_fp4_paged_mqa_logits(
                (q_packed_int8, q_sf),
                kv_cache,
                weights.to(torch.bfloat16),
                context_lens,
                block_table,
                schedule_meta,
                max_context_len,
                indices=torch.arange(
                    context_lens.shape[0], device=context_lens.device, dtype=torch.int32
                ),
            )
            return (
                logits if envs.SGLANG_DSA_USE_DSV4_BF16_TOPK.get() else logits.float()
            )

        if self.bf16_indexer:
            return deep_gemm.bf16_paged_mqa_logits(
                q,
                kv_cache,
                weights,
                context_lens,
                block_table,
                schedule_meta,
                max_context_len,
                clean_logits=clean_logits,
            )
        elif self.use_fp8:
            return resolve_fp8_paged_mqa_logits_fn()(
                q,
                kv_cache,
                weights,
                context_lens,
                block_table,
                schedule_meta,
                max_context_len,
                clean_logits=clean_logits,
            )
        elif self.use_int8:
            return deep_gemm.int8_paged_mqa_logits(
                q,
                kv_cache,
                weights,
                context_lens,
                block_table,
                schedule_meta,
                max_context_len,
                clean_logits=clean_logits,
                # Decode path must NOT emit bf16 logits to avoid entering the prefill-only DSV4 BF16 topk kernel.
            )
        raise NotImplementedError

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
                query, _ = self.wq_b(q_lora)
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

            current_stream.wait_stream(self.alt_stream)
        else:
            query, _ = self.wq_b(q_lora)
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

        if enable_dual_stream:
            current_stream = torch.cuda.current_stream()
            self.alt_stream.wait_stream(current_stream)
            query = self._maybe_rotate(query)

            with torch.cuda.stream(self.alt_stream):
                key = self._maybe_rotate(key)
            current_stream.wait_stream(self.alt_stream)
        elif self.alt_stream is not None and is_cp_active(forward_batch):
            key = self._maybe_rotate(key)
            current_stream = torch.cuda.current_stream()
            self.alt_stream.wait_stream(current_stream)
            query = self._maybe_rotate(query)

            # Gather the full key on alt_stream so the CP all-gather overlaps
            # with the query rotate above on the current stream.
            with torch.cuda.stream(self.alt_stream):
                key = get_cp_strategy().materialize_full_indexer_k_cache(
                    key, forward_batch
                )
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
        *,
        rotate: bool = True,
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
        # Non-fusion path only; self.wk does not exist when fusion is on.
        key, _ = self.wk(x)
        key = self.k_norm(key)
        if not self.skip_rope:
            k_rope, _ = torch.split(
                key, [self.rope_head_dim, self.head_dim - self.rope_head_dim], dim=-1
            )

            # Rotary may update both inputs in place, so the K-only path must
            # not alias its dummy query with the key.
            if _is_cuda or _is_hip or _is_xpu:
                dummy_q_rope = torch.empty_like(k_rope)
            else:
                dummy_q_rope = k_rope
            _, k_rope = self.rotary_emb(positions, dummy_q_rope, k_rope)
            self._update_rope_guarded(key[..., : self.rope_head_dim], k_rope)
        if rotate and self.apply_hadamard:
            key = rotate_activation(key)

        return key

    def _fused_k_prepare_and_store(
        self,
        key_raw: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        layer_id: int,
        act_quant,
        out_cache_loc: Optional[torch.Tensor] = None,
    ) -> None:
        if out_cache_loc is None:
            out_cache_loc = forward_batch.out_cache_loc
        if self.skip_rope:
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
        if (
            self.use_fp4
            and not self.fused_indexer_hadamard
            and not self.is_neox_style
            and not dsa_shards_index_k()
            and not _is_fp8_fnuz
            and out_cache_loc is not None
            and can_use_k_indexer_norm_rope_store_mxfp4(
                torch.bfloat16, out_cache_loc.dtype, page_size
            )
        ):
            for buf, loc, rows in _index_k_write_targets(pool, layer_id, out_cache_loc):
                fused_k_indexer_norm_rope_store_mxfp4(
                    key_raw if rows is None else key_raw.index_select(0, rows),
                    buf,
                    loc,
                    self.k_norm.weight,
                    self.k_norm.bias,
                    self.k_norm.variance_epsilon,
                    self._indexer_cos_sin_cache,
                    positions if rows is None else positions.index_select(0, rows),
                    page_size,
                )
            return

        if (
            not self.use_fp4
            and not self.use_int8
            and not self.bf16_indexer
            and not _is_fp8_fnuz
            and out_cache_loc is not None
            and not dsa_shards_index_k()
            and can_use_dsa_fused_store(torch.bfloat16, out_cache_loc.dtype, page_size)
        ):
            for buf, loc, rows in _index_k_write_targets(pool, layer_id, out_cache_loc):
                fused_k_indexer_norm_rope_store(
                    key_raw if rows is None else key_raw.index_select(0, rows),
                    buf,
                    loc,
                    self.k_norm.weight,
                    self.k_norm.bias,
                    self.k_norm.variance_epsilon,
                    self._indexer_cos_sin_cache,
                    positions if rows is None else positions.index_select(0, rows),
                    page_size,
                    hadamard=self.fused_indexer_hadamard,
                    neox_style=self.is_neox_style,
                )
            return

        # Fallback: compute normalized/rotated K as bf16, then use the
        # format-specific cache store below. For MXFP4, _store_index_k_cache
        # performs the FP4 block quantization and writes the 68-byte/token layout.
        key = fused_k_indexer_norm_rope(
            key_raw,
            self.k_norm.weight,
            self.k_norm.bias,
            self.k_norm.variance_epsilon,
            self._indexer_cos_sin_cache,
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

    def _fused_q_quantize_with_head_gate(self, q, weights_raw, scale, positions):
        if self.use_fp4:
            quantize = fused_q_indexer_rope_first_fp4_quant
        elif self.use_int8:
            quantize = fused_q_indexer_rope_first_int8_quant
        else:
            return self._fused_q_quant(q, weights_raw, positions)
        return quantize(
            q.contiguous(), weights_raw, scale, self._indexer_cos_sin_cache, positions
        )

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
    ) -> Tuple[Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]], torch.Tensor]:
        # num_tokens (graph split-op contract) slices q/k/positions/out_cache_loc
        # to the unpadded count; the returned q/weights are sliced to match.
        q_scale_gate = self.softmax_scale * self.n_heads**-0.5
        out_cache_loc = forward_batch.out_cache_loc
        if num_tokens is not None:
            positions = positions[:num_tokens]
            out_cache_loc = out_cache_loc[:num_tokens]

        if self.alt_stream is None or not enable_dual_stream:
            key, weights_raw = self._fused_k_weights(x)
            if num_tokens is not None:
                key = key[:num_tokens]
                weights_raw = weights_raw[:num_tokens]
            self._fused_k_prepare_and_store(
                key,
                positions,
                forward_batch,
                layer_id,
                act_quant,
                out_cache_loc=out_cache_loc,
            )
            q = self.wq_b(q_lora)[0].view(-1, self.n_heads, self.head_dim)
            if num_tokens is not None:
                q = q[:num_tokens]
            return self._fused_q_quantize_with_head_gate(
                q, weights_raw, q_scale_gate, positions
            )

        # Two overlap stages: wq_b GEMM (alt) || wk_weights_proj GEMM (current),
        # then fused Q kernel (current) || fused K kernel + cache store (alt).
        # wait_stream calls are ordered by issue position so each side waits only
        # on the GEMMs it consumes, not on the other side's fused kernel.
        current_stream = torch.cuda.current_stream()
        self.alt_stream.wait_stream(current_stream)

        key, weights_raw = self._fused_k_weights(x)
        if num_tokens is not None:
            key = key[:num_tokens]
            weights_raw = weights_raw[:num_tokens]

        # Issued after the main GEMM so the join stays on the main lane at graph replay.
        with torch.cuda.stream(self.alt_stream):
            q = self.wq_b(q_lora)[0].view(-1, self.n_heads, self.head_dim)
            if num_tokens is not None:
                q = q[:num_tokens]

        current_stream.wait_stream(self.alt_stream)
        self.alt_stream.wait_stream(current_stream)
        q_quant, weights = self._fused_q_quantize_with_head_gate(
            q, weights_raw, q_scale_gate, positions
        )
        with torch.cuda.stream(self.alt_stream):
            self._fused_k_prepare_and_store(
                key,
                positions,
                forward_batch,
                layer_id,
                act_quant,
                out_cache_loc=out_cache_loc,
            )

        current_stream.wait_stream(self.alt_stream)
        return q_quant, weights

    def _fused_q_quant(
        self, q: torch.Tensor, weights_raw: torch.Tensor, positions: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.skip_rope:
            return indexer_q_quant_head_gate(
                q.contiguous(), weights_raw, self.softmax_scale, self.scale_fmt
            )
        return fused_q_indexer_rope_first_quant(
            q.contiguous(),
            weights_raw,
            self.softmax_scale * self.n_heads**-0.5,
            self._indexer_cos_sin_cache,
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

        Supports both tensor (FP8/INT8/BF16) and tuple (MXFP4) q_fp8.
        For MXFP4, q_fp8 is (q_packed, q_sf) and both components are padded
        along the head dimension.
        """
        if isinstance(q_fp8, tuple):
            q_packed, q_sf = q_fp8
            num_heads = q_packed.shape[1]
            if num_heads >= 32:
                return q_fp8, weights, num_heads
            target_heads = 32
            pad_spec = (0, 0, 0, target_heads - num_heads)
            q_padded = torch.nn.functional.pad(q_packed, pad_spec)
            q_sf_padded = torch.nn.functional.pad(q_sf, (0, target_heads - num_heads))
            weights = torch.nn.functional.pad(weights, (0, target_heads - num_heads))
            return (q_padded, q_sf_padded), weights, num_heads
        num_heads = q_fp8.shape[1]
        if num_heads >= 32:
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
        kv_fp8: Tuple[torch.Tensor, torch.Tensor],
        weights: torch.Tensor,
        ks: torch.Tensor,
        ke: torch.Tensor,
        *,
        force_unfused_topk: bool = False,
        max_seqlen_k: int = 0,
    ) -> torch.Tensor:
        q_padded, w_padded, _ = self._pad_heads_for_deep_gemm(q_fp8, weights)
        if is_sail():
            return self._get_mqa_logits_dispatch(
                q_padded,
                kv_fp8,
                w_padded,
                ks,
                ke,
                clean_logits=False,
                force_unfused_topk=force_unfused_topk,
                max_seqlen_k=max_seqlen_k,
            )
        if use_bf16_indexer_logits():
            return fp8_mqa_logits_bf16(q_padded, kv_fp8, w_padded, ks, ke)
        return resolve_fp8_mqa_logits_fn()(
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
        q_fp8: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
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
        else:
            assert page_size == 64, "only support page size 64"
        # NOTE(dark): this support extend/decode/decode+graph
        if _is_hip and not _use_aiter_preshuffle:
            block_tables = metadata.get_page_table_1()
        else:
            block_tables = metadata.get_page_table_64()

        max_seq_len = block_tables.shape[1] * page_size
        kv_cache_fp8 = self._get_index_k_read_buffer(get_token_to_kv_pool(), layer_id)

        # FP4 path packs Q as (q_packed_uint8, q_sf_int32). For shape/dim probes
        # we use q_packed which mirrors the FP8 tensor's leading 3-D shape.
        if self.use_fp4:
            assert isinstance(q_fp8, tuple) and len(q_fp8) == 2
            q_probe = q_fp8[0]
        else:
            q_probe = q_fp8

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

        assert len(q_probe.shape) == 3
        # attn_tp_size > 1 or MAX_LEN padding mode can leave padding in the
        # hidden states; q_offset is the real (unpadded) q length.
        q_offset = sum(metadata.get_dsa_extend_len_cpu())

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
            and not is_sail()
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
        if _is_cuda and not is_sail():
            if schedule_metadata is None:
                metadata_extra = self._sail_paged_mqa_metadata_extra()
                schedule_metadata = resolve_paged_mqa_logits_metadata_fn()(
                    seqlens_32_2d,
                    blocksize,
                    self.sm_count,
                    **(
                        dict(
                            metadata_extra=metadata_extra,
                            **(
                                dict(
                                    indices=torch.arange(
                                        seqlens_32_2d.shape[0],
                                        device=seqlens_32_2d.device,
                                        dtype=torch.int32,
                                    )
                                )
                                if self.use_fp4
                                else {}
                            ),
                        )
                        if is_sail()
                        and not envs.SGLANG_FP8_PAGED_MQA_LOGITS_TORCH.get()
                        else {}
                    ),
                )

        assert len(kv_cache_fp8.shape) == 2
        block_kv = page_size
        num_heads_kv = 1
        # Per-token K bytes in the cache buffer:
        #   bf16 indexer: 128 bytes (element-count layout, no scale)
        #   FP8 indexer : 128 + 4 = 132 bytes (head_dim FP8 + fp32 scale)
        #   FP4 indexer : 64  + 4 = 68  bytes (head_dim/2 packed E2M1 + 4 ue8m0)
        if self.use_fp4:
            head_dim_with_sf = self.head_dim // 2 + 4
        elif self.bf16_indexer:
            head_dim_with_sf = self.head_dim
        else:
            head_dim_with_sf = self.head_dim + 4
        if not is_sail():
            head_dim_with_sf = self._HEAD_DIM_WITH_SF
        kv_cache_fp8 = kv_cache_fp8.view(
            kv_cache_fp8.shape[0], block_kv, num_heads_kv, head_dim_with_sf
        )
        assert len(weights.shape) == 3
        weights = weights.squeeze(2)

        if self._hist_topk is not None and dcp_size == 1:
            topk_result = dsa_indexer_hip.hist_topk_paged(
                self, self._hist_topk, forward_batch, layer_id, q_fp8, weights,
                seqlens_32, metadata,
            )  # fmt: skip
            if topk_result is not None:
                return topk_result

        # SM100 DeepGEMM paged MQA requires batch_size <= num_sms; chunk larger batches.
        # Exception: with DCP-sharded index K, the unchunked call is bitwise equal to
        # the chunked path up to 1024 reqs x next_n 8 (DeepGEMM 0.2.3 on GB300).
        def _chunked_fp8_paged_mqa_logits(
            q: torch.Tensor,
            kv_cache: torch.Tensor,
            w: torch.Tensor,
            context_lens: torch.Tensor,
            block_table: torch.Tensor,
            mqa_schedule_metadata: torch.Tensor,
            max_len: int,
            clean_logits: bool = False,
        ) -> torch.Tensor:
            batch_size, chunk_next_n = q.shape[:2]
            if batch_size == 0:
                return torch.empty((0, max_len), dtype=torch.float32, device=q.device)
            if batch_size <= self.sm_count or (
                envs.SGLANG_DSA_FULL_BATCH_MQA.get()
                and dcp_size > 1
                and chunk_next_n <= 8
                and batch_size <= 1024
                and get_platform().is_sm100
            ):
                return self._paged_mqa_logits(
                    q,
                    kv_cache,
                    w,
                    context_lens,
                    block_table,
                    mqa_schedule_metadata,
                    max_len,
                    clean_logits=clean_logits,
                )
            logits_chunks = []
            for start in range(0, batch_size, self.sm_count):
                end = min(start + self.sm_count, batch_size)
                chunk_context_lens = context_lens[start:end]
                chunk_schedule_metadata = resolve_paged_mqa_logits_metadata_fn()(
                    chunk_context_lens, blocksize, self.sm_count
                )
                logits_chunks.append(
                    self._paged_mqa_logits(
                        q[start:end],
                        kv_cache,
                        w[start * chunk_next_n : end * chunk_next_n],
                        chunk_context_lens,
                        block_table[start:end],
                        chunk_schedule_metadata,
                        max_len,
                        clean_logits=clean_logits,
                    )
                )
            return torch.cat(logits_chunks, dim=0)

        # verify_shares_index_k's 64-key pages imply AITER's preshuffled layout
        if _use_aiter_gfx95 and dsa_indexer_hip.verify_shares_index_k(
            forward_batch, q_fp8, block_tables, page_size, q_offset, B, next_n, dcp_size
        ):
            logits = dsa_indexer_hip.verify_paged_mqa_logits(
                forward_batch, layer_id, q_fp8, kv_cache_fp8, weights, seqlens_32_2d,
                block_tables, max_seq_len, q_offset, B, next_n, block_kv,
            )  # fmt: skip
        elif self.paged_mqa_logits_backend.is_aiter():
            if q_offset == 0:
                # Aiter's SplitKV scheduling divides by the query count.
                # An empty rank needs only invalid top-k indices, no kernels.
                return torch.full(
                    (q_fp8.shape[0], self.index_topk),
                    -1,
                    dtype=torch.int32,
                    device=q_fp8.device,
                )
            # under DCP (gfx950), block_tables cover only this rank's index-K shard
            row_lens = seqlens_32_2d.view(-1) if dcp_size > 1 else seqlens_32
            schedule_kwargs = {}
            # gfx950: balance the grid over each row's real length, not a fixed split
            if _use_aiter_preshuffle and _is_gfx95_supported:
                schedule_kwargs["persistent_schedule"] = (
                    dsa_indexer_hip.paged_logits_persistent_schedule(
                        forward_batch, layer_id, row_lens, max_seq_len
                    )
                )
            # DP-attention can pad q/weights beyond the real metadata rows.
            # Aiter has no q_offset argument, so trim its inputs explicitly;
            # top-k padding is restored below for the downstream consumer.
            logits = aiter_paged_mqa_logits(
                q_fp8[:q_offset],
                kv_cache_fp8,
                weights[:q_offset],
                row_lens,
                block_tables,
                max_seq_len,
                preshuffle=_use_aiter_preshuffle,
                kv_block_size=block_kv,
                **schedule_kwargs,
            )
        elif _is_xpu:
            logits = sgl_fp8_paged_mqa_logits(
                q_fp8[:q_offset],
                kv_cache_fp8,
                weights[:q_offset],
                seqlens_32_2d,
                block_tables,
                None,
                max_seq_len,
                clean_logits=False,
            )
        elif is_sail() and not self.bf16_indexer:
            row_q = (
                (q_fp8[0][:q_offset], q_fp8[1][:q_offset])
                if self.use_fp4
                else q_fp8[:q_offset]
            )
            row_q, row_weights, _ = self._pad_heads_for_deep_gemm(
                row_q, weights[:q_offset]
            )
            q_for_call = (
                (row_q[0].unsqueeze(1), row_q[1].unsqueeze(1))
                if self.use_fp4
                else row_q.unsqueeze(1)
            )
            request_indices = None
            if self.use_fp4:
                # Use metadata row owners for eager/ragged; expand fixed MTP graphs by N.
                request_indices = metadata.get_token_to_batch_idx()
                if request_indices is None:
                    request_indices = torch.arange(
                        q_offset, dtype=torch.int32, device=q_probe.device
                    )
                    request_indices = request_indices // max(next_n, 1)
                else:
                    request_indices = request_indices[:q_offset].to(torch.int32)
            logits = self._get_paged_mqa_logits_dispatch(
                q_for_call,
                kv_cache_fp8,
                row_weights,
                seqlens_32_2d[:q_offset],
                block_tables[:q_offset],
                schedule_metadata if self.use_fp4 else None,
                max_seq_len,
                clean_logits=False,
                indices=request_indices,
            )
        elif use_cute_dsl:
            logits = cutedsl_paged_mqa_logits(
                q_fp8,
                kv_cache_fp8,
                weights,
                metadata.get_seqlens_int32(),
                block_tables,
                schedule_metadata,
                max_seq_len,
                q_offset=q_offset,
                B=B,
                next_n=next_n,
                is_target_verify=forward_batch.forward_mode.is_target_verify(),
                dsl_expand_factor=dsl_expand_factor,
                dsl_atom=dsl_atom,
                blocksize=blocksize,
                sm_count=self.sm_count,
                get_paged_mqa_logits_metadata_fn=resolve_paged_mqa_logits_metadata_fn(),
            )
        elif use_dg_native:
            if self.use_fp4:
                q_packed, q_sf = q_fp8
                q_for_call = (
                    q_packed[:q_offset].view(
                        B, next_n, q_packed.shape[1], q_packed.shape[2]
                    ),
                    q_sf[:q_offset].view(B, next_n, q_sf.shape[1], q_sf.shape[2]),
                )
                logits = self._get_paged_mqa_logits_dispatch(
                    q_for_call,
                    kv_cache_fp8,
                    weights[:q_offset],
                    seqlens_32_2d,
                    block_tables[::next_n],
                    schedule_metadata,
                    max_seq_len,
                    clean_logits=False,
                )
            else:
                logits = deepgemm_paged_mqa_logits_native(
                    (
                        self._get_paged_mqa_logits_dispatch
                        if is_sail()
                        else _chunked_fp8_paged_mqa_logits
                    ),
                    q_fp8,
                    kv_cache_fp8,
                    weights,
                    seqlens_32_2d,
                    block_tables,
                    schedule_metadata,
                    max_seq_len,
                    q_offset=q_offset,
                    B=B,
                    next_n=next_n,
                )
        else:
            if self.use_fp4:
                q_packed, q_sf = q_fp8
                q_for_call = (
                    q_packed[:q_offset].unsqueeze(1),
                    q_sf[:q_offset].unsqueeze(1),
                )
                logits = self._get_paged_mqa_logits_dispatch(
                    q_for_call,
                    kv_cache_fp8,
                    weights[:q_offset],
                    seqlens_32_2d,
                    block_tables,
                    schedule_metadata,
                    max_seq_len,
                    clean_logits=False,
                )
            else:
                logits = deepgemm_paged_mqa_logits_split(
                    (
                        self._get_paged_mqa_logits_dispatch
                        if is_sail()
                        else _chunked_fp8_paged_mqa_logits
                    ),
                    q_fp8,
                    kv_cache_fp8,
                    weights,
                    seqlens_32_2d,
                    block_tables,
                    schedule_metadata,
                    max_seq_len,
                    q_offset=q_offset,
                )

        if dcp_size > 1:
            # attention reads local KV slots and their counts
            topk_result = dcp_local_topk(
                logits[:q_offset],
                seqlens_32_2d.view(-1)[:q_offset],
                seqlens_32.view(-1)[:q_offset],
                block_tables,
                self.index_topk,
                page_size,
                metadata.attn_metadata.topk_v2_plan,
                metadata.attn_metadata.dcp_topk_length,
            )
        else:
            # NOTE(dark): logits should be cleaned in topk_transform
            self._mask_init_and_local_tokens(logits, seqlens_32)
            topk_result = metadata.topk_transform(logits, self.index_topk)
        # Restore possible padding exist in the hidden states.
        q_total_rows = q_fp8[0].shape[0] if self.use_fp4 else q_fp8.shape[0]
        if q_offset < q_total_rows:
            pad_len = q_total_rows - q_offset
            padding = torch.full(
                (pad_len, topk_result.shape[1]),
                -1,
                dtype=topk_result.dtype,
                device=topk_result.device,
            )
            topk_result = torch.cat([topk_result, padding], dim=0)
        return topk_result

    def _get_mqa_logits_budget_bytes(self, device_index: int) -> int:
        cached_budget = self._mqa_logits_budget_bytes.get(device_index)
        if cached_budget is not None:
            return cached_budget

        # Graph capture cannot sync the host; use the static guard and do not
        # cache it, so the first eager prefill still measures the real budget.
        # gfx950 breakable-graph replay keeps the capture mode on while this runs eagerly.
        if (
            torch.cuda.is_current_stream_capturing()
            if _is_gfx95_supported
            else get_is_capture_mode()
        ):
            return mqa_logits_static_budget_bytes(device_index=device_index)

        budget_bytes = mqa_logits_budget_bytes(
            device_index=device_index, allow_sync=True
        )
        self._mqa_logits_budget_bytes[device_index] = budget_bytes
        return budget_bytes

    def _get_topk_ragged(
        self,
        enable_dual_stream: bool,
        forward_batch: ForwardBatch,
        layer_id: int,
        q_fp8: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
        weights: torch.Tensor,
        metadata: BaseIndexerMetadata,
        topk_result: Optional[torch.Tensor] = None,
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
        # FP4 packs Q into (q_packed, q_sf). Both share the leading
        # (token_nums, num_heads, ...) layout; q_packed is the byte-level view.
        if self.use_fp4:
            assert isinstance(q_fp8, tuple) and len(q_fp8) == 2
            q_probe = q_fp8[0]
        else:
            q_probe = q_fp8
        token_nums, _, _ = q_probe.shape
        device = q_probe.device
        device_index = device.index
        assert device_index is not None, "q_fp8 must be on an indexed CUDA device"

        if topk_result is None:
            topk_result = torch.full(
                (token_nums, self.index_topk), -1, device=device, dtype=torch.int32
            )
        if batch_size == 0:
            return topk_result

        ks, ke = metadata.get_indexer_kvcache_range()

        indexer_seq_lens_cpu = metadata.get_indexer_seq_len_cpu()
        seq_len_sum = torch.sum(indexer_seq_lens_cpu).item()
        max_seq_len = torch.max(indexer_seq_lens_cpu).item()
        if self.fp4_index_k:
            # MXFP4 keys of every DCP rank, staged into pages, in kv_fp8's place
            kv_fp8 = dsa_indexer_hip.fp4_dcp_gather_index_k(
                layer_id, metadata, block_tables, indexer_seq_lens_cpu
            )

        elif self.bf16_indexer:
            pool = get_token_to_kv_pool()
            read_buf = self._get_index_k_read_buffer(pool, layer_id)
            if dsa_shards_index_k():
                parallel = get_parallel()
                local_lens_cpu = get_dcp_lens(
                    indexer_seq_lens_cpu, parallel.attn_dcp_size, parallel.attn_dcp_rank
                )
                assert len(local_lens_cpu) == batch_size
                local_k_list = [
                    index_buf_accessor.GetK.execute(
                        pool, read_buf, int(local_lens_cpu[i].item()), block_tables[i]
                    )
                    for i in range(batch_size)
                ]
                local_k = (
                    torch.cat(local_k_list, dim=0)
                    if local_k_list
                    else torch.empty(
                        (0, pool.packed_bytes_per_token),
                        dtype=read_buf.dtype,
                        device=read_buf.device,
                    )
                )
                gathered_k = dcp_gather_request_rows(
                    local_k.view(torch.uint8), indexer_seq_lens_cpu
                )
                k_fp8_list = [gathered_k.contiguous().view(read_buf.dtype)]
            else:
                k_fp8_list = []
                assert len(indexer_seq_lens_cpu) == batch_size
                for i in range(batch_size):
                    seq_len = indexer_seq_lens_cpu[i].item()
                    assert isinstance(seq_len, int)
                    k_fp8 = index_buf_accessor.GetK.execute(
                        pool, read_buf, seq_len, block_tables[i]
                    )
                    k_fp8_list.append(k_fp8)
        elif dsa_shards_index_k():
            k_fp8, k_scale = self._dcp_gather_index_k(
                layer_id, metadata, block_tables, indexer_seq_lens_cpu
            )
        else:
            k_fp8, k_scale = get_token_to_kv_pool().get_index_k_scale_buffer(
                layer_id,
                metadata.get_indexer_seq_len(),
                block_tables,
                seq_len_sum,
                max_seq_len,
            )
        if not self.fp4_index_k:
            if self.use_fp4:
                k_fp8 = k_fp8.contiguous().view(torch.int8)
                k_scale = k_scale.contiguous().view(torch.int32).squeeze(-1)
                kv_fp8 = (k_fp8, k_scale)
            elif self.bf16_indexer:
                k_fp8 = torch.cat(k_fp8_list, dim=0).view(torch.float8_e4m3fn)
                kv_fp8 = (k_fp8, 0)
            else:
                k_fp8 = k_fp8.view(
                    torch.float8_e4m3fnuz if _is_fp8_fnuz else torch.float8_e4m3fn
                )
                k_scale = k_scale.view(torch.float32).squeeze(-1)
                kv_fp8 = (k_fp8, k_scale)
        # Request BF16 computation only when the consumer has the fused PAGED
        # kernel. RAGGED/unfused and other backends retain FP32 computation.
        require_fp32_topk = is_sail() and (
            metadata.topk_transform_method != TopkTransformMethod.PAGED
            or not metadata.topk_backend.is_sgl_kernel()
            or not envs.SGLANG_DSA_FUSE_TOPK.get()
            or self.index_topk not in (512, 2048)
        )
        bf16_logits = not is_sail() and use_bf16_indexer_logits()

        # Check if we need to chunk to avoid OOM
        seq_lens_expanded = metadata.get_seqlens_expanded()
        token_to_batch_idx = metadata.get_token_to_batch_idx()
        q_offset = ks.shape[0]
        k_offset = kv_fp8.num_keys if self.fp4_index_k else k_fp8.shape[0]
        # Short contexts keep the dense path: with fewer than ~8 x topk keys the sampled filter keeps most keys
        # and loses to DeepGEMM logits + top-k (measured on B200 / B300).
        if (
            self.use_prefill_lite_topk
            and max_seq_len >= 8 * self.index_topk
            and isinstance(metadata, DSAIndexerMetadata)
            and not metadata.force_unfused_topk
        ):
            self._prefill_lite_topk(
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
        compressed_logits = is_sail() and self.use_fp4
        logits_width = int(max_seq_len) if compressed_logits else k_offset
        score_ks = torch.zeros_like(ks) if compressed_logits else ks
        score_ke = ke - ks if compressed_logits else ke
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
                forward_batch=forward_batch, q_offset=q_offset
            )
            if tp_split is None:
                row_lo, row_hi = 0, q_offset
            else:
                row_lo, row_hi = tp_split.row_lo, tp_split.row_hi
        need_chunk, logits_budget_bytes = mqa_logits_should_chunk(
            num_rows=row_hi - row_lo,
            num_cols=mqa_logits_row_bytes(logits_width) // 4
            if is_sail()
            else logits_width,
            get_budget_bytes=lambda: (
                self._get_mqa_logits_budget_bytes(device_index)
                * (2 if bf16_logits else 1)
                // (2 if self.use_fp4 and not is_sail() else 1)
            ),
            rocm=_is_hip,
        )

        def _slice_q(start: int, end: int):
            if self.use_fp4:
                q_packed, q_sf = q_fp8
                return (q_packed[start:end], q_sf[start:end])
            return q_fp8[start:end]

        if not need_chunk and not split and tp_split is None:
            q_first = _slice_q(0, q_offset)
            q_first_rows = q_first[0].shape[0] if self.use_fp4 else q_first.shape[0]
            assert q_first_rows != 0
            with self._with_real_sm_count():
                if _is_gfx95_supported:
                    logits = dsa_indexer_hip.ragged_mqa_logits(
                        self, q_fp8[:q_offset], weights[:q_offset], kv_fp8, ks, ke
                    )
                elif _is_hip:
                    from aiter.ops.triton.fp8_mqa_logits import fp8_mqa_logits

                    kv, scale = kv_fp8
                    # Match the CUDA deep_gemm path (clean_logits=False): the topk
                    # transform masks invalid positions via ks/ke/lengths, so the
                    # -inf pre-fill of the [tokens x seq_len_kv] logits buffer is
                    # redundant and grows quadratically with context length.
                    logits = fp8_mqa_logits(
                        q_first,
                        kv,
                        scale,
                        weights[:q_offset],
                        ks,
                        ke,
                        clean_logits=False,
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
                        q_first,
                        kv_fp8,
                        weights[:q_offset],
                        ks,
                        ke,
                        force_unfused_topk=(
                            require_fp32_topk
                            or getattr(metadata, "force_unfused_topk", False)
                        ),
                        max_seqlen_k=int(max_seq_len),
                    )
            assert logits.shape[0] == len(seq_lens_expanded)
            assert logits.shape[1] == logits_width

            self._mask_init_and_local_tokens(logits, seq_lens_expanded, score_ks)

            # [NaN-GUARD] Gated by SGLANG_BF16_TOPK_DEBUG (default off).
            if (
                _enable_logits_nan_check
                and not torch.cuda.is_current_stream_capturing()
            ):
                _check_logits_nan_in_valid_range(logits, score_ks, score_ke)
            raw_topk_result = metadata.topk_transform(
                logits,
                self.index_topk,
                ks=score_ks,
                ke_offset=ke - ks if compressed_logits else None,
            )
            topk_result[:q_offset] = raw_topk_result
            return topk_result

        max_rows = max(1, row_hi - row_lo)
        if need_chunk:
            bytes_per_row = (
                mqa_logits_row_bytes(logits_width)
                if is_sail()
                else logits_width * self._MQA_LOGITS_BYTES_PER_ELEM
            )
            max_rows = max(1, int(logits_budget_bytes // max(bytes_per_row, 1)))
            max_rows = min(max_rows, q_offset)

        global_topk_offset = metadata.attn_metadata.topk_indices_offset
        cu_seqlens_q_full = None
        if global_topk_offset is None:
            cu_seqlens_q_full = torch.ones(q_offset, dtype=torch.int32, device=device)

        assert seq_lens_expanded.shape[0] == q_offset, (
            f"seq_lens_expanded length mismatch: {seq_lens_expanded.shape[0]} != {q_offset}"
        )
        if global_topk_offset is not None:
            assert global_topk_offset.shape[0] >= q_offset, (
                f"topk_indices_offset too short: {global_topk_offset.shape[0]} < {q_offset}"
            )

        dst, dst_base = topk_dst, 0
        if tp_split is not None:
            if _use_aiter_gfx95:
                gather_buf, dst = dsa_indexer_hip.tp_split_topk_rows(
                    tp_split, row_hi - row_lo, self.index_topk, device
                )
            else:
                dst = torch.empty(
                    (row_hi - row_lo, self.index_topk), device=device, dtype=torch.int32
                )
            dst_base = row_lo

        start = row_lo
        while start < row_hi:
            end = min(start + max_rows, row_hi)
            q_chunk = _slice_q(start, end)

            with self._with_real_sm_count():
                if _is_gfx95_supported:
                    logits_chunk = dsa_indexer_hip.ragged_mqa_logits(
                        self, q_fp8[start:end], weights[start:end], kv_fp8,
                        ks[start:end], ke[start:end], metadata,
                    )  # fmt: skip
                elif _is_hip:
                    from aiter.ops.triton.fp8_mqa_logits import fp8_mqa_logits

                    kv, scale = kv_fp8
                    # clean_logits=False: topk transform handles masking (see above)
                    logits_chunk = fp8_mqa_logits(
                        q_chunk,
                        kv,
                        scale,
                        weights[start:end],
                        ks[start:end],
                        ke[start:end],
                        clean_logits=False,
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
                    logits_chunk = self._mqa_logits(
                        q_chunk,
                        kv_fp8,
                        weights[start:end],
                        ks[start:end],
                        ke[start:end],
                        force_unfused_topk=(
                            require_fp32_topk
                            or getattr(metadata, "force_unfused_topk", False)
                        ),
                        max_seqlen_k=int(max_seq_len),
                    )

            lengths_chunk = seq_lens_expanded[start:end]
            self._mask_init_and_local_tokens(
                logits_chunk, lengths_chunk, score_ks[start:end]
            )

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

            # [NaN-GUARD] Gated by SGLANG_BF16_TOPK_DEBUG (default off).
            if (
                _enable_logits_nan_check
                and not torch.cuda.is_current_stream_capturing()
            ):
                _check_logits_nan_in_valid_range(
                    logits_chunk,
                    score_ks[start:end],
                    score_ke[start:end],
                    row_offset=start,
                )

            raw_topk_chunk = metadata.topk_transform(
                logits_chunk,
                self.index_topk,
                ks=score_ks[start:end],
                cu_seqlens_q=cu_seqlens_q_chunk,
                ke_offset=(ke - ks)[start:end] if compressed_logits else lengths_chunk,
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
        if tp_split is not None and _use_aiter_gfx95:
            dsa_indexer_hip.tp_split_gather_topk(
                tp_split, gather_buf, topk_result[:q_offset]
            )
        elif tp_split is not None:
            # Rank order == row order, so the gather rebuilds rows [0, q_offset).
            tp_split.group.all_gatherv(
                dst, sizes=tp_split.rows_per_rank, output=topk_result[:q_offset]
            )
        return topk_result

    def _prefill_lite_topk(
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
        # The indexer always scores the ragged (gathered) index K, so rows of one request share KV tiles;
        # only the emitted indices differ: RAGGED adds the KV offsets, PAGED maps through the page table.
        # topk_indices_offset is set exactly for RAGGED.
        offsets = metadata.attn_metadata.topk_indices_offset
        fp8_indexer_topk(
            q_fp8,
            weights,
            k_fp8,
            k_scale,
            ks,
            ke,
            self.index_topk,
            out_offsets=None if offsets is None else offsets[: out.shape[0]],
            out=out,
        )
        if metadata.topk_transform_method == TopkTransformMethod.PAGED:
            # Through the compact page table (as topk v2 PAGED does): no page_size=1 table needed.
            topk_page_table_transform_(
                out,
                metadata.get_page_table_64(),
                metadata.get_token_to_batch_idx()[: out.shape[0]],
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
        k_bytes = k_fp8.view(torch.uint8).flatten(1)
        s_bytes = k_scale.view(torch.uint8).flatten(1)
        gathered = dcp_gather_request_rows(
            torch.cat([k_bytes, s_bytes], dim=-1), seq_lens_cpu
        )
        k_fp8, k_scale = gathered.split([k_bytes.shape[1], s_bytes.shape[1]], dim=-1)
        return k_fp8.contiguous(), k_scale.contiguous()

    def _indexer_tp_split(
        self, forward_batch: ForwardBatch, q_offset: int
    ) -> Optional[_IndexerTpSplit]:
        # Every input is identical across the group, so all ranks take the same
        # branch and the all-gather cannot diverge.
        if not (_is_cuda or _is_gfx95_supported) or self.tp_split_min_rows is None:
            return None
        if self.dsa_enable_prefill_cp or is_cp_active(forward_batch):
            return None
        # gfx950 breakable-graph replay keeps the capture mode on while this runs eagerly.
        if (get_is_capture_mode() and not _is_gfx95_supported) or (
            torch.cuda.is_current_stream_capturing()
        ):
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
                not _use_aiter_gfx95
                and (group.pynccl_comm is None or not group.pynccl_comm.available)
            )
        ):
            return None
        bounds = self._indexer_tp_split_bounds(
            seq_lens_cpu=forward_batch.seq_lens_cpu,
            extend_lens=forward_batch.extend_seq_lens_cpu,
            q_offset=q_offset,
            tp=tp,
        )
        rank = group.rank_in_group
        print_info_once(
            "DSA indexer: prefill logits/top-k rows split across attn-TP "
            f"(tp={tp}) for extends of at least {min_rows} rows"
        )
        sizes = [hi - lo for lo, hi in zip(bounds[:-1], bounds[1:])]
        return _IndexerTpSplit(group, bounds[rank], bounds[rank + 1], sizes)

    @staticmethod
    def _indexer_tp_split_bounds(
        seq_lens_cpu: torch.Tensor, extend_lens: List[int], q_offset: int, tp: int
    ) -> List[int]:
        # Contiguous row bounds 0 = b_0 < ... < b_tp = q_offset, balanced by each
        # row's KV length (what logits and top-k cost scales with); host-only math.
        seq = seq_lens_cpu.to(torch.int64)
        if (
            len(extend_lens) == seq.numel()
            and sum(extend_lens) == q_offset
            and min(extend_lens) >= 0
        ):
            ext = torch.tensor(extend_lens, dtype=torch.int64)
            row_req_start = torch.repeat_interleave(torch.cumsum(ext, 0) - ext, ext)
            row_pos = torch.arange(q_offset, dtype=torch.int64) - row_req_start
            row_kv = torch.repeat_interleave(seq - ext, ext) + row_pos + 1
            cum = torch.cumsum(row_kv.clamp_(min=1), 0)
            targets = cum[-1] * torch.arange(1, tp, dtype=torch.int64) // tp
            cuts = torch.searchsorted(cum, targets, right=True).tolist()
        else:
            cuts = [q_offset * r // tp for r in range(1, tp)]
        bounds = [0]
        for r, cut in enumerate(cuts, start=1):
            bounds.append(min(max(cut, bounds[-1] + 1), q_offset - (tp - r)))
        bounds.append(q_offset)
        return bounds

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
        x_meta = x[0] if isinstance(x, tuple) else x

        # Fast path: only compute and store k cache, skip all q and weights ops.
        # num_tokens (graph contract) slices to the unpadded count.
        out_cache_loc = None
        if num_tokens is not None:
            assert num_tokens <= forward_batch.out_cache_loc.shape[0]
            out_cache_loc = forward_batch.out_cache_loc[:num_tokens]
        elif not forward_batch.out_cache_loc.is_contiguous():
            forward_batch.out_cache_loc = forward_batch.out_cache_loc.contiguous()

        # Keep K in the same no-Hadamard space as the fused Q/K writer.
        if self._aiter_fused_fp8_active(forward_batch):
            key = self._get_k_bf16(x, positions, rotate=False)
            if num_tokens is not None:
                key = key[:num_tokens]
            self._store_index_k_cache(
                forward_batch=forward_batch,
                layer_id=layer_id,
                key=key,
                act_quant=act_quant,
                out_cache_loc=out_cache_loc,
            )
        elif self.use_dsa_indexer_fusion:
            key_raw, _ = self._fused_k_weights(x)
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
            )
        else:
            key = self._get_k_bf16(x, positions)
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

        # MLA: use dummy logits with topk kernel's fast path to generate indices
        # When length <= 2048, naive_topk_cuda directly generates [0,1,...,length-1,-1,...]
        seq_lens_expanded = metadata.get_seqlens_expanded()
        if dsa_shards_index_k() and forward_batch.forward_mode.is_decode_or_idle():
            slots = dcp_all_visible(
                seq_lens_expanded,
                metadata.get_page_table_64(),
                self.index_topk,
                get_token_to_kv_pool().page_size,
            )
            out_len = metadata.attn_metadata.dcp_topk_length
            assert out_len is not None
            raw_topk_result, _ = dcp_localize_compact(slots, out_len[: slots.shape[0]])
        else:
            # TODO(dark): replace the stupid transform with 1 kernel launch here
            dummy_logits = torch.zeros(
                seq_lens_expanded.shape[0],
                self.index_topk,
                dtype=torch.float32,
                device=x_meta.device,
            )
            raw_topk_result = metadata.topk_transform(dummy_logits, self.index_topk)
        if topk_result is not None:
            # PCG/BCG: fill the valid prefix of the padded static buffer and
            # leave padded rows at the -1 sentinel.
            topk_result[: raw_topk_result.shape[0]] = raw_topk_result
            return None
        return raw_topk_result

    def _get_topk_ragged_with_cp(
        self,
        forward_batch: ForwardBatch,
        layer_id: int,
        q_fp8: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
        weights: torch.Tensor,
        metadata: BaseIndexerMetadata,
        kv_len: int,
        actual_seq_q: int,
        cp_index: List[Tuple[int, int, int]] = None,
    ) -> torch.Tensor:
        assert not _is_in_piecewise_or_breakable_cuda_graph(), (
            "DSA context parallel (_get_topk_ragged_with_cp) not supported under "
            "piecewise/breakable CUDA graph"
        )
        if TYPE_CHECKING:
            assert isinstance(get_token_to_kv_pool(), DSATokenToKVPool)

        page_size = get_token_to_kv_pool().page_size
        assert page_size == 64, "only support page size 64"
        assert len(weights.shape) == 3
        weights = weights.squeeze(-1)
        k_fp8_list = []
        k_scale_list = []
        ks_list = []
        ke_offset_list = []
        offset = 0
        actual_seq_q_list = []
        batch_idx_list = []

        block_tables = metadata.get_page_table_64()

        assert (
            forward_batch.seq_lens_cpu is not None
            and forward_batch.extend_seq_lens_cpu is not None
        )
        if cp_index is not None:
            # TODO Multi-batch support has accuracy issues
            for batch_idx, start_seq_position, end_seq_position in cp_index:
                pre_chunk_offset = (
                    forward_batch.seq_lens_cpu[batch_idx].item()
                    - forward_batch.extend_seq_lens_cpu[batch_idx]
                )
                start_seq_position += pre_chunk_offset
                end_seq_position += pre_chunk_offset
                if offset == 0 and batch_idx != 0:
                    offset += forward_batch.extend_seq_lens_cpu[batch_idx - 1]
                k_fp8 = index_buf_accessor.GetK.execute(
                    get_token_to_kv_pool(),
                    self._get_index_k_read_buffer(get_token_to_kv_pool(), layer_id),
                    end_seq_position,
                    block_tables[batch_idx],
                )
                if not self.bf16_indexer:
                    k_scale = index_buf_accessor.GetS.execute(
                        get_token_to_kv_pool(),
                        self._get_index_k_read_buffer(get_token_to_kv_pool(), layer_id),
                        end_seq_position,
                        block_tables[batch_idx],
                    )

                extend_seq_len = end_seq_position - start_seq_position
                ks = torch.full(
                    (extend_seq_len,), offset, dtype=torch.int32, device="cuda"
                )
                k_fp8_list.append(k_fp8)
                if not self.bf16_indexer:
                    k_scale_list.append(k_scale)
                ks_list.append(ks)
                ke_offset = torch.arange(
                    start_seq_position + 1,
                    end_seq_position + 1,
                    dtype=torch.int32,
                    device="cuda",
                )
                ke_offset_list.append(ke_offset)
                actual_seq_q = torch.tensor(
                    [extend_seq_len], dtype=torch.int32, device="cuda"
                )
                actual_seq_q_list.append(actual_seq_q)
                batch_idx_list.append(batch_idx)

            if self.use_fp4:
                # FP4: K = packed E2M1 uint8; scale = 4 ue8m0 bytes per token -> int32
                k_packed = torch.cat(k_fp8_list, dim=0)
                k_sf_bytes = torch.cat(k_scale_list, dim=0)
                k_sf_int32 = k_sf_bytes.contiguous().view(torch.int32).squeeze(-1)
                kv_fp8 = (k_packed, k_sf_int32)
            else:
                k_fp8 = torch.cat(k_fp8_list, dim=0).view(torch.float8_e4m3fn)
                if self.bf16_indexer:
                    kv_fp8 = (k_fp8, 0)
                else:
                    k_scale = (
                        torch.cat(k_scale_list, dim=0).view(torch.float32).squeeze(-1)
                    )
                    kv_fp8 = (k_fp8, k_scale)
            ks = torch.cat(ks_list, dim=0)
            ke_offset = torch.cat(ke_offset_list, dim=0)
            ke = ks + ke_offset
            actual_seq_q = torch.cat(actual_seq_q_list, dim=0)
            with self._with_real_sm_count():
                q_padded, w_padded, _ = self._pad_heads_for_deep_gemm(q_fp8, weights)
                logits = self._get_mqa_logits_dispatch(
                    q_padded,
                    kv_fp8,
                    w_padded,
                    ks,
                    ke,
                    clean_logits=False,
                    force_unfused_topk=getattr(metadata, "force_unfused_topk", False),
                    max_seqlen_k=int(
                        max(forward_batch.seq_lens_cpu.tolist(), default=1)
                    ),
                )
            topk_result = metadata.topk_transform(
                logits,
                self.index_topk,
                ks=torch.zeros_like(ks) if is_sail() and self.use_fp4 else ks,
                cu_seqlens_q=actual_seq_q,
                ke_offset=ke_offset,
                batch_idx_list=batch_idx_list,
            )
        else:
            kv_len = (
                forward_batch.seq_lens_cpu[0].item()
                - forward_batch.extend_seq_lens_cpu[0]
                + kv_len
            )
            k_fp8 = index_buf_accessor.GetK.execute(
                get_token_to_kv_pool(),
                self._get_index_k_read_buffer(get_token_to_kv_pool(), layer_id),
                kv_len,
                block_tables[0],
            )
            if not self.bf16_indexer:
                k_scale = index_buf_accessor.GetS.execute(
                    get_token_to_kv_pool(),
                    self._get_index_k_read_buffer(get_token_to_kv_pool(), layer_id),
                    kv_len,
                    block_tables[0],
                )

            if self.use_fp4:
                k_sf_bytes = k_scale
                k_sf_int32 = k_sf_bytes.contiguous().view(torch.int32).squeeze(-1)
                kv_fp8 = (k_fp8, k_sf_int32)
            else:
                k_fp8 = k_fp8.view(torch.float8_e4m3fn)
                if self.bf16_indexer:
                    kv_fp8 = (k_fp8, 0)
                else:
                    k_scale = k_scale.view(torch.float32).squeeze(-1)
                    kv_fp8 = (k_fp8, k_scale)
            ks = torch.full((actual_seq_q,), offset, dtype=torch.int32, device="cuda")
            ke_offset = torch.arange(
                (kv_len - actual_seq_q) + 1,
                kv_len + 1,
                dtype=torch.int32,
                device="cuda",
            )
            ke = ks + ke_offset

            with self._with_real_sm_count():
                q_padded, w_padded, _ = self._pad_heads_for_deep_gemm(q_fp8, weights)
                logits = self._get_mqa_logits_dispatch(
                    q_padded,
                    kv_fp8,
                    w_padded,
                    ks,
                    ke,
                    clean_logits=False,
                    force_unfused_topk=getattr(metadata, "force_unfused_topk", False),
                    max_seqlen_k=int(
                        max(forward_batch.seq_lens_cpu.tolist(), default=1)
                    ),
                )
            actual_seq_q = torch.tensor([actual_seq_q], dtype=torch.int32).to(
                device="cuda", non_blocking=True
            )
            topk_result = metadata.topk_transform(
                logits,
                self.index_topk,
                ks=torch.zeros_like(ks) if is_sail() and self.use_fp4 else ks,
                cu_seqlens_q=actual_seq_q,
                ke_offset=ke_offset,
            )

        return topk_result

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
        dcp_size, dcp_rank = _index_k_dcp()
        if self.bf16_indexer or self.use_int8:
            index_k, index_k_scale = (
                (key.reshape(-1, key.shape[-1]).contiguous(), None)
                if self.bf16_indexer
                else per_token_quant_int8(key)
            )
            dcp_kwargs = (
                {"dcp_size": dcp_size, "dcp_rank": dcp_rank} if dcp_size > 1 else {}
            )
            pool.set_index_k_scale_buffer(
                layer_id=layer_id,
                loc=out_cache_loc.contiguous(),
                index_k=index_k,
                index_k_scale=index_k_scale,
                **dcp_kwargs,
            )
            return
        if self.use_fp4:
            assert _is_cuda and not _is_fp8_fnuz
            assert can_use_nsa_fused_store_mxfp4(
                key.dtype, out_cache_loc.dtype, pool.index_page_size
            ), "MXFP4 fused store JIT failed to load"
            if dcp_size > 1:
                buf = pool.get_index_k_with_scale_buffer(layer_id=layer_id)
                fused_store_index_k_mxfp4_cache(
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
                    fused_store_index_k_mxfp4_cache(
                        key if rows is None else key.index_select(0, rows),
                        buf,
                        loc,
                        pool.index_page_size,
                    )
            return

        if (
            _is_cuda
            and (not _is_fp8_fnuz)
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
            out_loc = forward_batch.out_cache_loc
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
        k_fp8, k_scale = act_quant(key, self.block_size, self.scale_fmt)

        if not out_cache_loc.is_contiguous():
            out_cache_loc = out_cache_loc.contiguous()

        pool.set_index_k_scale_buffer(
            layer_id=layer_id,
            loc=out_cache_loc,
            index_k=k_fp8,
            index_k_scale=k_scale,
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
    ) -> Optional[torch.Tensor]:
        # A padded eager IDLE rank has no real requests and therefore no valid
        # DSA page-table rows to index. Return invalid rows with the physical DP
        # shape so later MLP/EP collectives still agree across ranks.
        x_meta = x[0] if isinstance(x, tuple) else x
        if (
            _is_cuda
            and forward_batch.forward_mode.is_idle()
            and not get_is_capture_mode()
        ):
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
        forward_mode = forward_batch.forward_mode
        use_paged_topk = (
            forward_mode.is_decode_or_idle()
            or forward_mode.is_target_verify()
            or forward_mode.is_draft_extend_v2()
        )

        # Determine if should skip topk based on sequence length
        # We can only skip the logits computation if cuda graph is not involved
        skip_logits_computation = False
        if not in_piecewise_or_breakable_cuda_graph:
            skip_logits_computation = self._should_skip_logits_computation(
                forward_batch
            )

        # Optimization: fast path when skipping topk computation
        if skip_logits_computation and (not self.dsa_enable_prefill_cp):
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
            self.use_dsa_indexer_fusion
            and not self.bf16_indexer
            and not in_piecewise_or_breakable_cuda_graph
            and forward_batch.attn_cp_metadata is None
        ) or (
            # The merged NoPE shortcut uses an FP8-only Q/head-gate kernel.
            self._wk_gate_weight is not None
            and self.use_fp8
            and not self.bf16_indexer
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
                self, x, q_lora, forward_batch, layer_id, act_quant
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
        elif (
            self.use_fp8
            and enable_dual_stream
            and forward_batch.forward_mode.is_decode_or_idle()
        ):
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

            if self.use_fp4:
                # MXFP4 path: Q goes through downcast_to_mxfp4_indexer producing
                # (packed_uint8, ue8m0_scale_int32). Per-block Q scales travel
                # alongside Q values, so there is no per-token scalar `q_scale`
                # to fold into the head-gate weights (handled below via
                # `_get_logits_head_gate_no_q_scale`). K-side store is the
                # fused MXFP4 kernel inside `_store_index_k_cache`.
                # TODO: explore dual-stream MXFP4 quant fusion later (mirrors
                # the dpsk-v4 TODO).
                from sglang.kernels.ops.attention.dsa.triton_kernel import (
                    downcast_to_mxfp4_indexer,
                )

                q_packed, q_sf = downcast_to_mxfp4_indexer(query, -1)
                q_fp8 = (q_packed, q_sf)
                q_scale = None
                k_fp8, k_scale = None, None
                store_on_alt_stream = enable_dual_stream and use_paged_topk
                main_stream = torch.cuda.current_stream()
                store_stream = self.alt_stream if store_on_alt_stream else None
                with torch.cuda.stream(store_stream):
                    self._store_index_k_cache(
                        forward_batch=forward_batch,
                        layer_id=layer_id,
                        key=key,
                        act_quant=act_quant,
                    )
                if store_on_alt_stream:
                    # Wait for the K cache write before MQA reads it on the main stream.
                    main_stream.wait_stream(self.alt_stream)

            elif self.bf16_indexer:
                q_fp8, q_scale = query, 1
                k_fp8, k_scale = key, None
            elif self.use_int8:
                q_fp8, q_scale = per_token_quant_int8(query)
                k_fp8, k_scale = per_token_quant_int8(key)
            elif self.use_fp8 and enable_dual_stream:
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
                if self.use_fp4:
                    # FP4 path: per-block Q scales travel with Q values, so the
                    # head-gate weights skip the q_scale factor entirely.
                    if self.use_dsa_indexer_fusion:
                        weights = scale_head_gate_no_q_scale_graph(
                            weights_raw,
                            self.n_heads**-0.5,
                            self.softmax_scale,
                        )
                    else:
                        weights = logits_head_gate_no_q_scale_pcg(
                            x_for_gate,
                            self.weights_proj.weight,
                            self.n_heads**-0.5,
                            self.softmax_scale,
                        )
                elif self.use_dsa_indexer_fusion:
                    weights = scale_head_gate_graph(
                        weights_raw,
                        self.n_heads**-0.5,
                        self.softmax_scale,
                        q_scale,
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
            elif self.use_fp4:
                # FP4 path: per-block Q scales travel with Q values, so the
                # head-gate weights skip the q_scale factor entirely.
                if self.use_dsa_indexer_fusion:
                    weights = self._scale_head_gates_no_q_scale(weights_raw)
                else:
                    weights = self._get_logits_head_gate_no_q_scale(x_for_gate)
            elif self.use_dsa_indexer_fusion:
                weights = self._scale_head_gates(weights_raw, q_scale)
            elif weights_proj_lora:
                weights = self.weights_proj(x_for_gate)[0].float() * self.n_heads**-0.5
                weights = self._apply_q_scale_and_softmax_scale(weights, q_scale)
            else:
                weights = self._get_logits_head_gate(x_for_gate, q_scale)

            #! <Note>[phh]:In PR#19148 of the sglang community, a new fusion Kernel has been
            # added to perform quantization and storage Index_k together .
            # However, for BF16_INDEXER, set_index_k_scale_buffer is still required
            if self.bf16_indexer or self.use_int8:
                # k_fp8: (seq_len, head_dim) fp8_e4m3fn
                # k_buffer: (num_total_tokens + page_size, head_dim) fp8_e4m3fn
                # k_scale: (seq_len, head_dim // block_size = 1) fp8_e4m3fn
                # k_scale_cache: (num_total_tokens + page_size, head_dim // block_size = 1) fp8_e4m3fn
                if not forward_batch.out_cache_loc.is_contiguous():
                    forward_batch.out_cache_loc = (
                        forward_batch.out_cache_loc.contiguous()
                    )
                dcp_size, dcp_rank = _index_k_dcp()
                dcp_kwargs = (
                    {"dcp_size": dcp_size, "dcp_rank": dcp_rank} if dcp_size > 1 else {}
                )
                get_token_to_kv_pool().set_index_k_scale_buffer(
                    layer_id=layer_id,
                    loc=forward_batch.out_cache_loc,
                    index_k=k_fp8,
                    index_k_scale=k_scale,
                    **dcp_kwargs,
                )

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

            if use_paged_topk:
                topk_result = self._get_topk_paged(
                    forward_batch, layer_id, q_fp8, weights, metadata
                )
            else:
                if (
                    forward_batch.attn_cp_metadata is not None
                    and is_dsa_prefill_cp_in_seq_split()
                ):
                    kv_len_prev = forward_batch.attn_cp_metadata.kv_len_prev_list[0]
                    kv_len_next = forward_batch.attn_cp_metadata.kv_len_next_list[0]
                    actual_seq_q_prev = (
                        forward_batch.attn_cp_metadata.actual_seq_q_prev_list[0]
                    )
                    actual_seq_q_next = (
                        forward_batch.attn_cp_metadata.actual_seq_q_next_list[0]
                    )

                    # TODO support mutil-batch
                    # cp_batch_seq_index_prev = forward_batch.attn_cp_metadata["cp_batch_seq_index_prev"]
                    # cp_batch_seq_index_next = forward_batch.attn_cp_metadata["cp_batch_seq_index_next"]
                    # TODO prev, next, combined into a single call
                    if self.use_fp4:
                        # FP4: q_fp8 is (q_packed, q_sf) tuple; split both components
                        q_packed, q_sf = q_fp8
                        q_packed_prev, q_packed_next = torch.split(
                            q_packed, (q_packed.shape[0] + 1) // 2, dim=0
                        )
                        q_sf_prev, q_sf_next = torch.split(
                            q_sf, (q_sf.shape[0] + 1) // 2, dim=0
                        )
                        q_fp8_prev = (q_packed_prev, q_sf_prev)
                        q_fp8_next = (q_packed_next, q_sf_next)
                    else:
                        q_fp8_prev, q_fp8_next = torch.split(
                            q_fp8, (q_fp8.shape[0] + 1) // 2, dim=0
                        )
                    weights_prev, weights_next = torch.split(
                        weights, (weights.shape[0] + 1) // 2, dim=0
                    )
                    topk_result_prev = self._get_topk_ragged_with_cp(
                        forward_batch,
                        layer_id,
                        q_fp8_prev,
                        weights_prev,
                        metadata,
                        kv_len_prev,
                        actual_seq_q_prev,
                    )

                    topk_result_next = self._get_topk_ragged_with_cp(
                        forward_batch,
                        layer_id,
                        q_fp8_next,
                        weights_next,
                        metadata,
                        kv_len_next,
                        actual_seq_q_next,
                    )
                    topk_result = torch.cat([topk_result_prev, topk_result_next], dim=0)
                    topk_result = _broadcast_indexer_topk_from_rank0(topk_result)
                    return maybe_capture_indexer_topk(layer_id, topk_result)
                else:
                    # In-graph (PCG/BCG) non-CP prefill is handled earlier by the
                    # graph DSA split-op dispatch, so only the eager path reaches
                    # here.
                    assert not in_piecewise_or_breakable_cuda_graph, (
                        "Internal error: in-graph DSA prefill must go through the "
                        "graph DSA split-op dispatch"
                    )
                    topk_result = self._get_topk_ragged(
                        enable_dual_stream,
                        forward_batch,
                        layer_id,
                        q_fp8,
                        weights,
                        metadata,
                    )
        else:
            raise NotImplementedError("DSA indexer only supports CUDA, HIP, and NPU")
        topk_result = _broadcast_indexer_topk_from_rank0(topk_result)
        return maybe_capture_indexer_topk(layer_id, topk_result)
