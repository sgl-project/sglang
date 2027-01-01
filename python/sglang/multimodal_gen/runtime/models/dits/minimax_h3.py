# SPDX-License-Identifier: Apache-2.0
"""MiniMax H3 packed-token DiT.

Native SGLang implementation of the MiniMax H3 audio-video DiT. The forward
contract accepts packed inference keyword arguments and returns packed logits.
"""

from __future__ import annotations

import hashlib
import itertools
import math
import os
from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator
from contextlib import nullcontext
from typing import Any

import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.tensor import DTensor

from sglang.kernels.ops.activation.activation import (
    silu_and_mul_with_activation_rounding,
    silu_and_mul_with_activation_rounding_,
)
from sglang.kernels.ops.activation.swiglu_mxfp8_swizzled import (
    can_use_silu_mul_mxfp8,
    silu_mul_mxfp8,
)
from sglang.kernels.ops.activation.swiglu_nvfp4 import try_silu_mul_nvfp4
from sglang.kernels.ops.diffusion import (
    FUSED_LINEAR_SWIGLU,
    MINIMAX_H3_NORM_MODULATE,
    BitExactFusionGate,
    aten_head_rmsnorm,
    can_use_aten_head_rmsnorm,
    can_use_aten_head_rmsnorm_rope,
    can_use_fused_inplace_qknorm_rope,
    can_use_indexed_gate_rmsnorm_scale_shift,
    can_use_linear_swiglu,
    can_use_rmsnorm_indexed_scale_shift,
    fused_inplace_qknorm_rope,
    fused_linear_swiglu,
    fused_qknorm_rope_out_of_place,
    fused_qknorm_rope_out_of_place_qkv,
    indexed_gate_bf16,
    indexed_gate_bf16_,
    indexed_gate_fp32,
    indexed_gate_fp32_,
    indexed_gate_rmsnorm_scale_shift_,
    indexed_scale_shift_bf16_,
    indexed_scale_shift_fp32_,
    indexed_scale_shift_mxfp8_,
    rmsnorm_indexed_scale_shift,
    tensors_equal,
)
from sglang.kernels.ops.diffusion.common.partial_sum import PartialSum
from sglang.kernels.ops.layernorm.norm import (
    can_use_fused_inplace_qknorm,
    fused_inplace_qknorm,
)
from sglang.kernels.ops.diffusion.rope.qknorm_rope_jit import (
    fused_qknorm_rope_pack_sdma_qkv,
)
from sglang.kernels.ops.quantization.mxfp8_swizzled_triton import (
    can_use_mxfp8_swizzled,
)
from sglang.multimodal_gen import envs
from sglang.multimodal_gen.configs.models.dits.minimax_h3 import (
    MINIMAX_H3_ADALN_MODALITY_NUM,
    MINIMAX_H3_PACKED_SEQUENCE_ALIGNMENT,
    MiniMaxH3DiTArchConfig,
    MiniMaxH3DiTConfig,
)
from sglang.multimodal_gen.configs.models.fsdp import is_block
from sglang.multimodal_gen.runtime.cache.conditioning import conditioning_weights_epoch
from sglang.multimodal_gen.runtime.cache.spectrum import (
    SpectrumMixin,
    blend_h3_spectrum_prediction,
    local_target_hidden,
    target_audio_video_span,
)
from sglang.multimodal_gen.runtime.distributed import (
    get_tp_world_size,
    tensor_model_parallel_all_gather,
)
from sglang.multimodal_gen.runtime.distributed.device_communicators.tp_peer_partial import (
    defers_reduce,
    row_parallel_deferred,
)
from sglang.multimodal_gen.runtime.distributed.parallel_state import (
    get_ring_ctx,
    get_ulysses_ctx,
)
from sglang.multimodal_gen.runtime.layers.activation import SiluAndMul
from sglang.multimodal_gen.runtime.layers.attention.backends.attention_backend import (
    AttentionRequirements,
    trailing_padding_used_len,
)
from sglang.multimodal_gen.runtime.layers.attention.backends.sdpa import (
    DynamicCudnnSDPAImpl,
)
from sglang.multimodal_gen.runtime.layers.attention.layer import (
    get_pipeline_routing_decision,
    reconcile_transient_verification_mismatch,
    supports_pipelined_attention,
)
from sglang.multimodal_gen.runtime.layers.attention.parallel.usp import (
    _ring_attention_varlen,
    _usp_all_gather,
    _usp_exchange_prepacked_qkv,
    _usp_input_all_to_all_packed_qkv,
    _usp_output_all_to_all,
    ulysses_head_group_pipelined_attention,
    ulysses_head_group_pipelined_prepacked_attention,
    uncached_a2a_staging,
)
from sglang.multimodal_gen.runtime.layers.attention.selector import (
    ComponentAttentionBackendNotAppliedError,
    claim_deferred_component_attn_backend,
    get_attn_backend,
    get_component_attn_backend_context,
    get_component_forced_attn_backend,
    get_global_forced_attn_backend,
)
from sglang.multimodal_gen.runtime.layers.layernorm import RMSNorm
from sglang.multimodal_gen.runtime.layers.linear import (
    ColumnParallelLinear,
    LinearBase,
    LinearMethodBase,
    MergedColumnParallelLinear,
    RowParallelLinear,
    UnquantizedLinearMethod,
)
from sglang.multimodal_gen.runtime.layers.quantization.configs.base_config import (
    QuantizationConfig,
)
from sglang.multimodal_gen.runtime.layers.quantization.mixed_precision import (
    quant_sub_configs,
)
from sglang.multimodal_gen.runtime.layers.rotary_embedding import (
    RotaryEmbedding,
)
from sglang.multimodal_gen.runtime.loader.utils import get_param_names_mapping
from sglang.multimodal_gen.runtime.managers.forward_context import (
    get_forward_context,
    get_forward_context_or_none,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise.mixin import (
    LayerwiseOffloadableModuleMixin,
    is_layerwise_offloaded_module,
)
from sglang.multimodal_gen.runtime.models.dits.base import BaseDiT
from sglang.multimodal_gen.runtime.models.dits.minimax_h3_adaln_cache import (
    MINIMAX_H3_ADALN_MAX_PLAN_WIDTH,
    MiniMaxH3AdalnCache,
)
from sglang.multimodal_gen.runtime.models.dits.minimax_h3_adaln_cache import (
    _plan_key as _adaln_plan_key,
)
from sglang.multimodal_gen.runtime.models.dits.minimax_h3_adaln_cache import (
    any_active_parallel_rank_flag,
    native_adaln_weight_files,
    validate_native_adaln_weights,
)
from sglang.multimodal_gen.runtime.models.dits.minimax_h3_npu import (
    can_use_mindiesd_indexed_gate_rms_norm_scale_shift,
    can_use_npu_triton_split_qkv_norm_rope_pack,
    get_mindiesd_modulate_op,
    npu_triton_split_qkv_norm_rope_pack,
    try_mindiesd_indexed_gate_rms_norm_scale_shift,
    try_mindiesd_rms_norm_indexed_scale_shift,
)
from sglang.multimodal_gen.runtime.models.dits.minimax_h3_vdn_attention import (
    MiniMaxH3VDNHybridAttention,
)
from sglang.multimodal_gen.runtime.models.parameter import BlockQuantScaleParameter
from sglang.multimodal_gen.runtime.platforms import (
    AttentionBackendEnum,
    current_platform,
)
from sglang.multimodal_gen.runtime.platforms.aiter import USE_AITER_GFX95
from sglang.multimodal_gen.runtime.server_args import get_global_server_args
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    eager_on_graph,
    is_in_breakable_cuda_graph,
)

logger = init_logger(__name__)

_ARCH_DEFAULTS = MiniMaxH3DiTArchConfig()

_NON_LORA_DELTA_SUFFIXES = (".diff", ".diff_b", ".set_weight")


def _reject_non_lora_delta_tensors(adapter: dict[str, torch.Tensor]) -> None:
    offending = sorted(key for key in adapter if key.endswith(_NON_LORA_DELTA_SUFFIXES))
    if offending:
        raise ValueError(
            f"LoRA adapter carries {len(offending)} non-LoRA tensors "
            f"(.diff/.diff_b/.set_weight, e.g. {offending[0]}) that no MiniMax-H3 "
            "LoRA mapping rule applies; serve a checkpoint with them merged instead."
        )


# DO NOT CHANGE, MILES-D IS USING: miles_diffusion keeps a clone in
# miles/backends/fsdp_utils/models/diffusers/h3/weight_bridge.py; change both together.
# TODO(rockdu): load weights and update weights in one format so the clone can go.
def _diffusers_h3_checkpoint(
    iterator: Iterable[tuple[str, torch.Tensor]],
) -> Iterator[tuple[str, torch.Tensor]]:
    """Map Diffusers H3 names/layout to the fused native checkpoint layout."""
    mapping = get_param_names_mapping(_ARCH_DEFAULTS.param_names_mapping)
    pending: dict[str, dict[int, torch.Tensor]] = defaultdict(dict)
    has_rope_inv_freq = False

    for source_name, tensor in iterator:
        target_name, merge_index, merge_count = mapping(source_name)
        has_rope_inv_freq |= target_name == "rope.inv_freq"

        # Diffusers SwiGLU stores [value, gate]; the native fused MLP consumes
        # [gate, value]. Packed GPTQ tensors carry output channels on dim 1.
        if ".ff.net.0.proj." in source_name:
            output_dim = (
                1 if source_name.endswith((".qweight", ".qzeros", ".scales")) else 0
            )
            value, gate = tensor.chunk(2, dim=output_dim)
            tensor = torch.cat((gate, value), dim=output_dim)

        if merge_index is None:
            yield target_name, tensor
            continue

        assert merge_count is not None
        pending[target_name][merge_index] = tensor
        if len(pending[target_name]) != merge_count:
            continue

        merge_dim = 1 if target_name.endswith((".qweight", ".qzeros", ".scales")) else 0
        yield (
            target_name,
            torch.cat(
                [pending[target_name][index] for index in range(merge_count)],
                dim=merge_dim,
            ),
        )
        del pending[target_name]

    if pending:
        incomplete = ", ".join(sorted(pending))
        raise ValueError(f"Incomplete Diffusers H3 fused parameters: {incomplete}")
    if not has_rope_inv_freq:
        # Diffusers computes the rope frequencies from rope_theta instead of
        # storing them: base^-(arange(0, 2n, 2) / 2n) with base 10000.
        inv_freq_len = _ARCH_DEFAULTS.rope_inv_freq_len
        exponents = torch.arange(0, 2 * inv_freq_len, 2, dtype=torch.float64)
        yield (
            "rope.inv_freq",
            (10000.0 ** (-exponents / (2 * inv_freq_len))).to(_FP32_DTYPE),
        )


def _dwd_varlen_attention_available() -> bool:
    """The DWD pixel head runs torch's varlen flash attention (CUDA, not ROCm)."""
    if not current_platform.is_cuda() or torch.version.hip is not None:
        return False
    try:
        from torch.nn.attention.varlen import varlen_attn  # noqa: F401
    except ImportError:
        return False
    return True


_BF16_DTYPE = torch.bfloat16
_FP32_DTYPE = torch.float32
_MPS_MLP_TOKEN_CHUNK_SIZE = 128
# keep MPS activation chunks below the allocator high-watermark; CUDA keeps
# its fused full-sequence projection
_MPS_QKV_PROJECTION_TOKEN_CHUNK_SIZE = 128
_MPS_ATTENTION_QUERY_TOKEN_CHUNK_SIZE = 128

_MPS_EMBED_WEIGHT_PREFIXES = (
    "condition_proj",
    "video_patch_proj",
    "audio_patch_proj",
    "time_embedder",
    "token_refiner.final_norm",
)

_MINIMAX_H3_FP32_PARAM_NAMES_IN_MODEL_ORDER = (
    "video_patch_proj.weight",
    "video_patch_proj.bias",
    "audio_patch_proj.weight",
    "audio_patch_proj.bias",
    "time_embedder.proj_in.weight",
    "time_embedder.proj_in.bias",
    "time_embedder.proj_out.weight",
    "time_embedder.proj_out.bias",
    "final_layer.video_out.weight",
    "final_layer.video_out.bias",
    "final_layer.audio_out.weight",
    "final_layer.audio_out.bias",
)
MINIMAX_H3_FP32_PARAM_NAMES = frozenset(_MINIMAX_H3_FP32_PARAM_NAMES_IN_MODEL_ORDER)
# The modules an audio-free checkpoint (``audio_enabled: false``) omits.
_MINIMAX_H3_AUDIO_MODULES = ("audio_patch_proj", "final_layer.audio_out")
MINIMAX_H3_FP32_BUFFER_NAMES = frozenset({"rope.inv_freq"})


def _required_kwarg(kwargs: dict[str, Any], key: str) -> Any:
    if key not in kwargs or kwargs[key] is None:
        raise ValueError(f"MiniMaxH3DiTModel.forward requires kwarg {key!r}")
    return kwargs[key]


# The exhaustive keyword contract of MiniMaxH3DiTModel.forward. Anything not
# listed here is rejected with a TypeError before any tensor work starts.
_FORWARD_SUPPORTED_KWARGS = frozenset(
    {
        "x",
        "audio_x",
        "img_position_ids",
        "rope_cache",
        "unique_timesteps",
        "adaln_cache_slot",
        "adaln_timestep_bits",
        "inverse_indices",
        "update_mask",
        "update_audio_mask",
        "token_tags",
        "block_token_tags",
        "block_combined_indices",
        "block_combined_runs",
        "subblock_sparse_query_block_mask",
        "skip_mask_out_condition",
        "prompt_embeds",
        "refined_prompt_embeds_length",
        "img_pos_info",
        "audio_pos_info",
        "text_pos_info",
        "img_pos_for_infer_output_info",
        "local_embedding_layout",
        "local_logits_layout",
        "packed_seq_params",
        "refiner_packed_seq_params",
        # pi-H3 DWD: also return the generated video rows' pixel-head features
        "return_dwd_features",
    }
)


def _reorder_grouped_qkv_to_qkv(
    weight: torch.Tensor,
    *,
    num_query_groups: int,
    heads_per_group: int,
    head_dim: int,
) -> torch.Tensor:
    per_group = (heads_per_group + 2) * head_dim
    expected_out = num_query_groups * per_group
    if weight.shape[0] != expected_out:
        raise ValueError(
            "qkv weight has incompatible output dim for grouped checkpoint layout: "
            f"got {tuple(weight.shape)}, expected first dim {expected_out}."
        )

    rest_shape = weight.shape[1:]
    grouped = weight.reshape(num_query_groups, per_group, *rest_shape)
    q, k, v = torch.split(
        grouped,
        [heads_per_group * head_dim, head_dim, head_dim],
        dim=1,
    )
    return torch.cat(
        [
            q.reshape(num_query_groups * heads_per_group * head_dim, *rest_shape),
            k.reshape(num_query_groups * head_dim, *rest_shape),
            v.reshape(num_query_groups * head_dim, *rest_shape),
        ],
        dim=0,
    )


def _install_qkv_row_reorder(
    param: torch.Tensor,
    reorder: Callable[[torch.Tensor], torch.Tensor],
    qkv_rows: int,
) -> None:
    """Reorder a per-output-row qkv parameter the same way its rows are reordered.

    Applied to quantization metadata rather than the weight itself. Anything whose
    leading dim is not the checkpoint's qkv row count is passed through: per-tensor
    scales are scalars, and a swizzled block-scale layout is not row-indexed.
    """

    def _maybe_reorder(loaded_weight: torch.Tensor) -> torch.Tensor:
        if loaded_weight.dim() >= 2 and loaded_weight.shape[0] == qkv_rows:
            return reorder(loaded_weight)
        return loaded_weight

    base_loader = (
        param._weight_loader
        if hasattr(param, "_weight_loader")
        else param.weight_loader
    )

    def _weight_loader(p: torch.Tensor, loaded_weight: torch.Tensor) -> None:
        base_loader(p, _maybe_reorder(loaded_weight))

    if hasattr(param, "_weight_loader"):
        param._weight_loader = _weight_loader
    else:
        param.weight_loader = _weight_loader
    param.rank_local_weight_transform = _maybe_reorder


def _qkv_scale_block_rows(qkv_proj: nn.Module, head_dim: int) -> int:
    """Weight rows covered by one row of the qkv projection's scale.

    Per-channel and NVFP4 scales hold one row per weight row and report 1. A
    block-FP8 scale holds one row per weight_block_size[0] weight rows, so the
    qkv row permutation has to count its rows in blocks instead. Only whole
    scale rows can move, so a block spanning two heads' q/k/v rows cannot be
    repaired by a permutation and is rejected rather than silently mis-scaled.
    """
    quant_config = getattr(
        getattr(qkv_proj, "quant_method", None), "quant_config", None
    )
    block_size = getattr(quant_config, "weight_block_size", None)
    if not block_size:
        return 1
    block_rows = block_size[0]
    if head_dim % block_rows:
        raise ValueError(
            "block-quantized qkv needs a block size that divides the head dim: "
            f"head_dim={head_dim}, weight_block_size={block_size}."
        )
    return block_rows


def _copy_grouped_qkv_tp_shard(
    param: torch.Tensor,
    loaded_weight: torch.Tensor,
    *,
    num_query_groups: int,
    head_dim: int,
    tp_rank: int,
    tp_size: int,
) -> bool:
    """Copy a dense MHA checkpoint directly into its TP-local Q/K/V rows."""
    if (
        tp_size <= 0
        or not 0 <= tp_rank < tp_size
        or num_query_groups % tp_size
        or getattr(param, "output_dim", None) != 0
        or getattr(param, "is_sharded_weight", False)
        or getattr(param, "packed_dim", None) is not None
        or param.dtype != loaded_weight.dtype
        or param.dtype not in (_BF16_DTYPE, torch.float8_e4m3fn)
        or not param.is_contiguous()
        or not loaded_weight.is_contiguous()
    ):
        return False

    expected_rows = num_query_groups * 3 * head_dim
    local_groups = num_query_groups // tp_size
    rest_shape = loaded_weight.shape[1:]
    if loaded_weight.shape[0] != expected_rows or tuple(param.shape) != (
        3 * local_groups * head_dim,
        *rest_shape,
    ):
        return False

    grouped = loaded_weight.view(num_query_groups, 3, head_dim, *rest_shape)
    grouped = grouped.narrow(0, tp_rank * local_groups, local_groups)
    target = param.data.view(3, local_groups, head_dim, *rest_shape)
    for index in range(3):
        target[index].copy_(grouped[:, index])
    return True


def _norm(
    size: int, *, eps: float, dtype: torch.dtype = _BF16_DTYPE
) -> nn.RMSNorm | RMSNorm:
    if current_platform.is_npu():
        return RMSNorm(size, eps=eps).to(dtype=dtype)
    return nn.RMSNorm(size, eps=eps, dtype=dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = torch.chunk(x, 2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def _modulate_rmsnorm_scale_shift(
    x: torch.Tensor,
    norm: nn.RMSNorm | RMSNorm,
    shift: torch.Tensor,
    scale: torch.Tensor,
    indices: torch.Tensor,
    *,
    dtype: torch.dtype,
    fused: bool = False,
    runs: tuple[tuple[int, int, int], ...] | None = None,
) -> torch.Tensor:
    """RMSNorm + indexed AdaLN.

    The reference chain rounds after the norm and after every modulation op.
    ``fused`` (quality lossless / high) runs one fp32 pass with one rounding,
    which moves the denoising trajectory at rounding level.
    """
    if fused and x.dtype == dtype == _BF16_DTYPE and norm.weight is not None:
        if x.device.type == "npu" and not torch.is_grad_enabled():
            out = try_mindiesd_rms_norm_indexed_scale_shift(
                x,
                norm.weight,
                shift,
                scale,
                indices,
                float(norm.variance_epsilon),
            )
            if out is not None:
                return out
        elif can_use_rmsnorm_indexed_scale_shift(x, norm.weight, shift, scale, indices):
            return rmsnorm_indexed_scale_shift(
                x, norm.weight, shift, scale, indices, norm.eps
            )
    return _modulate_scale_shift(norm(x), shift, scale, indices, dtype=dtype, runs=runs)


def _accepts_nvfp4_swiglu(linear: nn.Module) -> bool:
    if not isinstance(linear, RowParallelLinear) or isinstance(
        linear.quant_method, UnquantizedLinearMethod
    ):
        return False
    from sglang.multimodal_gen.runtime.layers.quantization.nvfp4_online import (
        NVFP4PerTokenLinearMethod,
    )

    # The fused producer implements FlashInfer's standard fast-math recipe.
    return (
        isinstance(linear.quant_method, NVFP4PerTokenLinearMethod)
        and linear.nvfp4_online_quantized
        and os.environ.get("FLASHINFER_DISABLE_FP4_QUANT_FAST_MATH") != "1"
        and os.environ.get("FLASHINFER_NVFP4_4OVER6") != "1"
    )


def _accepts_mxfp8_input(linear: nn.Module) -> bool:
    return (
        isinstance(linear, LinearBase)
        and linear.quant_method is not None
        and isinstance(linear.quant_method, LinearMethodBase)
        and linear.quant_method.accepts_mxfp8_input(linear)
    )


def _modulate_scale_shift(
    x: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    indices: torch.Tensor,
    *,
    dtype: torch.dtype,
    runs: tuple[tuple[int, int, int], ...] | None = None,
) -> torch.Tensor:
    """Apply indexed affine modulation, reusing disposable BF16 norm output."""
    # Apply per-index affine modulation: x * (1 + scale[idx]) + shift[idx].
    if (
        x.is_cuda
        and x.dtype == _BF16_DTYPE
        and dtype == _BF16_DTYPE
        and shift.dtype == scale.dtype
        and x.is_contiguous()
        and shift.stride(-1) == scale.stride(-1) == 1
    ):
        # Serialized INT8 checkpoints keep the AdaLN tables in FP32.
        if shift.dtype == _BF16_DTYPE:
            return indexed_scale_shift_bf16_(x, shift, scale, indices)
        if shift.dtype == _FP32_DTYPE:
            return indexed_scale_shift_fp32_(x, shift, scale, indices)
    if (
        x.device.type == "npu"
        and x.dtype == dtype == _BF16_DTYPE
        and scale.dtype == shift.dtype == _BF16_DTYPE
        and not torch.is_grad_enabled()
    ):
        # Add 1.0 on the tiny [M*3, H] AdaLN table instead of the full sequence,
        # and update the disposable norm output in place via contiguous slice
        # broadcast when available (avoiding full-sequence index_select copies).
        scale_p1 = 1.0 + scale
        if runs is not None and not is_in_breakable_cuda_graph():
            if len(runs) == 1:
                idx = runs[0][2]
                return x.mul_(scale_p1[idx]).add_(shift[idx])
            for start, stop, idx in runs:
                x[start:stop].mul_(scale_p1[idx]).add_(shift[idx])
            return x
        return x.mul_(scale_p1.index_select(0, indices)).add_(
            shift.index_select(0, indices)
        )
    return (
        x * (1.0 + scale.index_select(0, indices)) + shift.index_select(0, indices)
    ).to(dtype)


def _inplace_apply_indexed_gate_npu(
    other: torch.Tensor,
    gate: torch.Tensor,
    indices: torch.Tensor,
    *,
    runs: tuple[tuple[int, int, int], ...] | None = None,
) -> None:
    if runs is not None and not is_in_breakable_cuda_graph():
        if len(runs) == 1:
            other.mul_(gate[runs[0][2]])
            return
        for start, stop, idx in runs:
            other[start:stop].mul_(gate[idx])
        return
    other.mul_(gate.index_select(0, indices))


def _modulate_gate(
    x: torch.Tensor,
    gate: torch.Tensor,
    other: torch.Tensor | PartialSum,
    indices: torch.Tensor,
    *,
    dtype: torch.dtype,
    allow_inplace: bool = True,
    runs: tuple[tuple[int, int, int], ...] | None = None,
) -> torch.Tensor:
    """Apply an indexed gated residual, optionally reusing the input buffer.
    ``other`` may be a two-rank row-parallel ``PartialSum``: the BF16 gate
    kernels add it as they read; the other paths take it reduced."""
    # Apply the per-index gated residual: x + gate[idx] * other.
    rows = other.mine if isinstance(other, PartialSum) else other
    kernel = (
        x.is_cuda
        and x.dtype == _BF16_DTYPE
        and dtype == _BF16_DTYPE
        and rows.dtype == _BF16_DTYPE
        and x.is_contiguous()
        and rows.is_contiguous()
        and gate.stride(-1) == 1
    )
    if kernel and gate.dtype == _BF16_DTYPE:
        if allow_inplace:
            return indexed_gate_bf16_(x, gate, other, indices)
        return indexed_gate_bf16(x, gate, other, indices)
    if isinstance(other, PartialSum):
        other = other.reduce()
    if kernel and gate.dtype == _FP32_DTYPE:
        if allow_inplace:
            return indexed_gate_fp32_(x, gate, other, indices)
        return indexed_gate_fp32(x, gate, other, indices)
    if (
        x.device.type == "npu"
        and x.dtype == other.dtype == gate.dtype == dtype == _BF16_DTYPE
        and not torch.is_grad_enabled()
    ):
        _inplace_apply_indexed_gate_npu(other, gate, indices, runs=runs)
        return x.add_(other) if allow_inplace else other.add_(x)
    return (x + gate.index_select(0, indices) * other).to(dtype)


def _silu_mul(hidden: torch.Tensor, *, reuse_input: bool) -> torch.Tensor:
    if (
        hidden.is_cuda
        and hidden.dtype == _BF16_DTYPE
        and hidden.is_contiguous()
        and hidden.shape[-1] % 16 == 0
    ):
        if reuse_input:
            return silu_and_mul_with_activation_rounding_(hidden)
        # Quantized fc2 needs contiguous rows, so keep the fused result out of
        # the packed fc1 buffer while preserving the eager BF16 SiLU rounding.
        return silu_and_mul_with_activation_rounding(hidden)
    gate, up = hidden.chunk(2, dim=-1)
    return nn.functional.silu(gate) * up


# ROCm: replays aten's rms_norm reduction, so the first call checks it against eager
_ATEN_HEAD_RMSNORM = BitExactFusionGate("MiniMax-H3 ROCm QK RMSNorm")


def _apply_qk_norm(
    q: torch.Tensor,
    k: torch.Tensor,
    q_norm: nn.RMSNorm | RMSNorm,
    k_norm: nn.RMSNorm | RMSNorm,
    head_dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    if current_platform.is_npu():
        return q_norm(q), k_norm(k)
    if (
        q.is_cuda
        and q.dtype == _BF16_DTYPE
        and q.dtype == k.dtype == q_norm.weight.dtype == k_norm.weight.dtype
        and q.stride(-1) == k.stride(-1) == 1
        and q.stride(-2) == k.stride(-2) == head_dim
        and q_norm.eps == k_norm.eps
        and not torch.compiler.is_compiling()
        and can_use_fused_inplace_qknorm(head_dim, q.dtype)
    ):
        fused_inplace_qknorm(
            q,
            k,
            q_norm.weight,
            k_norm.weight,
            eps=q_norm.eps,
            head_dim=head_dim,
        )
        return q, k
    if (
        q_norm.eps is not None
        and k_norm.eps is not None
        and not torch.compiler.is_compiling()
        and can_use_aten_head_rmsnorm(q, q_norm.weight)
        and can_use_aten_head_rmsnorm(k, k_norm.weight)
    ):
        return _ATEN_HEAD_RMSNORM.run(
            lambda: (
                aten_head_rmsnorm(q, q_norm.weight, q_norm.eps),
                aten_head_rmsnorm(k, k_norm.weight, k_norm.eps),
            ),
            lambda: (q_norm(q), k_norm(k)),
            equal=tensors_equal,
            logger=logger,
        )
    return q_norm(q), k_norm(k)


class MiniMaxH3Rope(nn.Module):
    """3D rope over (t, h, w); rotates 96 of 128 head dims (rotary_percent 0.75).

    Frequency layout concatenates temporal, height, and width embeddings twice,
    with 16 frequencies per axis (inv_freq = base^-(arange(0,32,2)/32)).
    """

    def __init__(self, inv_freq_len: int) -> None:
        super().__init__()
        self.register_buffer(
            "inv_freq",
            torch.empty(inv_freq_len, dtype=_FP32_DTYPE),
            persistent=True,
        )

    def forward(self, img_position_ids: torch.Tensor) -> torch.Tensor:
        """img_position_ids: [1, S, 3] (t, h, w) -> freqs [S, rot_dim=96]."""
        if img_position_ids.dim() != 3 or img_position_ids.shape[0] != 1:
            raise ValueError(
                "img_position_ids must be [1, S, 3], got "
                f"{list(img_position_ids.shape)}"
            )
        pos = img_position_ids[0].to(_FP32_DTYPE)  # [S, 3]
        per_axis = pos.unsqueeze(-1) * self.inv_freq.view(1, 1, -1)  # [S, 3, 16]
        t_f, h_f, w_f = per_axis.unbind(dim=1)  # each [S, 16]
        half = torch.cat((t_f, h_f, w_f), dim=-1)  # [S, 48]
        return torch.cat((half, half), dim=-1)  # [S, 96]


def _rope_cos_sin_cache(freqs: torch.Tensor, *, dtype: torch.dtype) -> torch.Tensor:
    """Build the activation-dtype cos|sin cache for fused Q/K RoPE."""
    half = freqs.shape[-1] // 2
    return (
        torch.cat(
            (torch.cos(freqs[:, :half]), torch.sin(freqs[:, :half])),
            dim=-1,
        )
        .to(dtype=dtype, copy=False)
        .contiguous()
    )


def _apply_rope_cos_sin(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Rotate the first cached RoPE dims; pass the remaining head dims through."""
    rot_dim = cos.shape[-1]
    x_rot, x_pass = x[..., :rot_dim], x[..., rot_dim:]
    x_rot = (x_rot * cos) + (_rotate_half(x_rot) * sin)
    return torch.cat((x_rot, x_pass), dim=-1)


def _apply_rope_qk(
    q: torch.Tensor,
    k: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    *,
    rotary_emb: RotaryEmbedding,
) -> tuple[torch.Tensor, torch.Tensor]:
    if not q.is_cuda:
        half = cos_sin_cache.shape[-1] // 2
        cos, sin = cos_sin_cache.split(half, dim=-1)
        # forward_npu sends 3D q/k to forward_native; npu_rotary_mul needs BSND.
        q, k = rotary_emb(query=q.unsqueeze(0), key=k.unsqueeze(0), cos=cos, sin=sin)
        return q.squeeze(0), k.squeeze(0)

    from sgl_kernel import rotary_embedding as apply_sgl_kernel_rotary_embedding

    apply_sgl_kernel_rotary_embedding(
        positions,
        q.view(q.shape[0], -1),
        k.view(k.shape[0], -1),
        q.shape[-1],
        cos_sin_cache,
        True,
    )
    return q, k


# ROCm: also replays the bf16 rotary_embedding kernel in the norm's pass
_ATEN_HEAD_RMSNORM_ROPE = BitExactFusionGate("MiniMax-H3 ROCm QK RMSNorm + RoPE")


def _apply_qk_norm_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    q_norm: nn.RMSNorm | RMSNorm,
    k_norm: nn.RMSNorm | RMSNorm,
    head_dim: int,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    rotary_emb: RotaryEmbedding,
) -> tuple[torch.Tensor, torch.Tensor]:
    def unfused():
        normed_q, normed_k = _apply_qk_norm(q, k, q_norm, k_norm, head_dim)
        return _apply_rope_qk(
            normed_q, normed_k, cos_sin_cache, positions, rotary_emb=rotary_emb
        )

    if (
        not current_platform.is_npu()
        and q_norm.eps is not None
        and k_norm.eps is not None
        and not torch.compiler.is_compiling()
        and can_use_aten_head_rmsnorm(q, q_norm.weight)
        and can_use_aten_head_rmsnorm(k, k_norm.weight)
        and can_use_aten_head_rmsnorm_rope(q, cos_sin_cache, positions)
    ):
        return _ATEN_HEAD_RMSNORM_ROPE.run(
            lambda: (
                aten_head_rmsnorm(
                    q, q_norm.weight, q_norm.eps, cos_sin_cache, positions
                ),
                aten_head_rmsnorm(
                    k, k_norm.weight, k_norm.eps, cos_sin_cache, positions
                ),
            ),
            unfused,
            equal=tensors_equal,
            logger=logger,
        )
    return unfused()


def _apply_rope(
    x: torch.Tensor,
    cos_sin_cache: torch.Tensor,
) -> torch.Tensor:
    """Apply the eager (non-CUDA) H3 RoPE path to one Q or K tensor."""
    half = cos_sin_cache.shape[-1] // 2
    cos_half, sin_half = cos_sin_cache.split(half, dim=-1)
    cos = torch.cat((cos_half, cos_half), dim=-1).unsqueeze(1)
    sin = torch.cat((sin_half, sin_half), dim=-1).unsqueeze(1)
    return _apply_rope_cos_sin(x, cos, sin)


_TENSOR_SIGNATURE_CHUNK_BYTES = 4 * 1024 * 1024


def _tensor_value_signature(tensor: torch.Tensor | None) -> tuple | None:
    """Exact bit-level digest of a tensor for scoping AdaLN invalidation."""
    if tensor is None:
        return None
    if isinstance(tensor, DTensor):
        tensor = tensor.to_local()
    shape = tuple(tensor.shape)
    dtype = tensor.dtype
    if tensor.device.type == "meta":
        return (shape, dtype, "meta")
    flat = tensor.detach().contiguous().reshape(-1)
    if flat.numel() == 0:
        return (shape, dtype, b"")
    raw = flat.view(torch.uint8)
    h = hashlib.blake2b(digest_size=16)
    # Hash every raw byte in bounded chunks so no two distinct weights or LoRA
    # factors can collide while keeping host scratch capped at 4 MiB.
    for start in range(0, raw.numel(), _TENSOR_SIGNATURE_CHUNK_BYTES):
        chunk = raw[start : start + _TENSOR_SIGNATURE_CHUNK_BYTES].cpu()
        h.update(memoryview(chunk.numpy()))
    return (shape, dtype, h.digest())


def _time_embedder_signature(module: nn.Module | None) -> tuple | None:
    """Snapshot base weights and active LoRA state of ``time_embedder``.

    Attention-only LoRA switches bump the global conditioning epoch without
    touching ``time_embedder``; comparing this signature keeps both AdaLN
    cache tiers warm across those switches while invalidating on any
    ``time_embedder`` weight mutation or LoRA apply/change/remove.
    """
    if module is None:
        return None
    from sglang.multimodal_gen.runtime.layers.lora.linear import BaseLayerWithLoRA

    params = tuple(
        (
            name.replace(".base_layer.", "."),
            _tensor_value_signature(param),
        )
        for name, param in module.named_parameters()
        if not name.endswith((".lora_A", ".lora_B", ".lora_output_offset"))
    )
    lora_entries = []
    for name, submod in module.named_modules():
        if not isinstance(submod, BaseLayerWithLoRA) or submod.disable_lora:
            continue
        lora_list = submod._active_lora_list()
        if (
            not submod.merged
            and len(lora_list) == 1
            and submod.lora_A is not None
            and submod.lora_B is not None
        ):
            # Mirror BaseLayerWithLoRA._add_lora_delta: single-adapter
            # attributes are authoritative when updated directly.
            lora_list = [
                (
                    submod.lora_A,
                    submod.lora_B,
                    submod.lora_path,
                    submod.strength,
                    submod.lora_rank,
                    submod.lora_alpha,
                    submod.lora_output_offset,
                )
            ]
        active = []
        for lora_a, lora_b, lora_path, strength, rank, alpha, offset in lora_list:
            effective_offset = offset if submod.has_lora_output_offset else None
            # When merged, only an unmerged output offset still adds to
            # forward; the merged base weight change is captured in ``params``.
            if submod.merged and effective_offset is None:
                continue
            active.append(
                (
                    lora_path,
                    float(strength),
                    rank,
                    alpha,
                    None if submod.merged else _tensor_value_signature(lora_a),
                    None if submod.merged else _tensor_value_signature(lora_b),
                    _tensor_value_signature(effective_offset),
                )
            )
        if active:
            lora_entries.append((name, tuple(active)))
    return (params, tuple(lora_entries))


class MiniMaxH3TimeEmbedder(nn.Module):
    def __init__(
        self,
        arch: MiniMaxH3DiTArchConfig,
        *,
        prefix: str,
    ) -> None:
        super().__init__()
        self.frequency_embedding_size = arch.timestep_input_dim
        self.proj_in = ColumnParallelLinear(
            arch.timestep_input_dim,
            arch.time_embed_hidden_size,
            bias=True,
            gather_output=False,
            params_dtype=_FP32_DTYPE,
            quant_config=None,
            prefix=f"{prefix}.proj_in",
        )
        self.proj_out = RowParallelLinear(
            arch.time_embed_hidden_size,
            arch.time_embed_dim,
            bias=True,
            input_is_parallel=True,
            params_dtype=_FP32_DTYPE,
            quant_config=None,
            prefix=f"{prefix}.proj_out",
        )
        self.register_buffer("_frequency_cache", None, persistent=False)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """t: [M] -> [M, time_embed_dim] fp32.

        The sinusoidal embedding stays fp32 throughout and concatenates cosine
        values before sine values.
        """
        half = self.frequency_embedding_size // 2
        freqs = self._frequency_cache
        if freqs is None or freqs.device != t.device:
            # Construct this on the execution device once so the values keep
            # the established CUDA numerics without repeating arange/exp on
            # every denoise step.
            freqs = torch.exp(
                -math.log(10000.0)
                * torch.arange(half, dtype=_FP32_DTYPE, device=t.device)
                / half
            )
            self._frequency_cache = freqs
        args = t.to(_FP32_DTYPE)[:, None] * freqs[None]
        t_freq = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        hidden, _ = self.proj_in(t_freq)
        hidden = nn.functional.silu(hidden)
        out, _ = self.proj_out(hidden)
        return out


def _minimax_h3_bind_attention_backend(
    attention: MiniMaxH3Attention, dtype: torch.dtype
) -> None:
    if attention._attention_impl is None:
        attention._set_attention_backend(
            get_attn_backend(
                attention.head_dim,
                dtype,
                selected_attention_backend=attention._selected_attention_backend,
                attention_requirements=AttentionRequirements(packed_varlen=True),
            )
        )


def _minimax_h3_pad_only_tail(
    impl, cu_seqlens_host: tuple[int, ...] | None, max_seqlen: int
) -> bool:
    """Whether the packing ends in alignment rows (cu_seqlens ``[0, used,
    total]``) that the pipelined group attention leaves zero."""
    return (
        isinstance(impl, DynamicCudnnSDPAImpl)
        and cu_seqlens_host is not None
        and len(cu_seqlens_host) == 3
        and cu_seqlens_host[:2] == (0, max_seqlen)
        and cu_seqlens_host[2] > max_seqlen
    )


def _minimax_h3_sequential_attention(
    attention: MiniMaxH3Attention,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    cu_seqlens: torch.Tensor,
    cu_seqlens_host: tuple[int, ...] | None,
    max_seqlen: int,
    sparse_query_block_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """The exchange-attend-exchange the pipelined attention replaces."""
    impl = attention._attention_impl
    attention_kwargs = {}
    if attention._attention_backend_enum is AttentionBackendEnum.SUBBLOCK_SPARSE_ATTN:
        attention_kwargs["first_segment_sparse_query_block_mask"] = (
            sparse_query_block_mask
        )
    # once per shape: leave no staging behind that later calls never use
    with uncached_a2a_staging():
        q, k, v = _usp_input_all_to_all_packed_qkv(q, k, v)
        out = impl.forward_varlen(
            q,
            k,
            v,
            cu_seqlens=cu_seqlens,
            max_seqlen=max_seqlen,
            cu_seqlens_host=cu_seqlens_host,
            **attention_kwargs,
        )
        out = _usp_output_all_to_all(out[None], head_dim=2)[0]
    if _minimax_h3_pad_only_tail(impl, cu_seqlens_host, max_seqlen):
        # nothing reads the alignment rows, and the pipeline leaves them zero
        _, rank = get_ulysses_ctx()
        out[max(max_seqlen - rank * out.shape[0], 0) :].zero_()
    return out


def _minimax_h3_pipelined_attention(
    attention: MiniMaxH3Attention,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    cu_seqlens: torch.Tensor,
    cu_seqlens_host: tuple[int, ...] | None,
    max_seqlen: int,
    sequential,
    fill=None,
    sparse_query_block_mask: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Attention with the Ulysses exchange pipelined over head groups.

    Returns None (caller keeps the sequential exchange) unless head-group
    pipelining is enabled and a backend that runs a head group exactly
    as it runs those heads in the full call would serve it. ``sequential()``
    returns what the sequential exchange gives for this call; the first call
    of each shape checks the pipeline against it.
    """
    groups = envs.SGLANG_DIFFUSION_ULYSSES_PIPELINE_GROUPS
    if (
        envs.SGLANG_DIFFUSION_FLASHINFER_ULYSSES
        or groups in (0, 1)
        or torch.compiler.is_compiling()
    ):
        return None
    backend = attention._attention_backend_enum
    if not supports_pipelined_attention(backend, attention._attention_impl, q.device):
        return None
    impl = attention._attention_impl
    skip_softmax = getattr(impl, "_request_skip_softmax_threshold", None)
    if skip_softmax is not None and skip_softmax()[0]:
        return None
    attention_kwargs = {}
    if backend is AttentionBackendEnum.SUBBLOCK_SPARSE_ATTN:
        attention_kwargs["first_segment_sparse_query_block_mask"] = (
            sparse_query_block_mask
        )
    from sglang.multimodal_gen.runtime.distributed.device_communicators import (
        ipc_a2a_multi,
    )

    route: str | None = None
    h_local = 0
    h_kv_local = 0
    if hasattr(impl, "pipeline_routing_decision"):
        world, _ = get_ulysses_ctx()
        if world > 0 and q.shape[1] % world == 0 and k.shape[1] % world == 0:
            h_local = q.shape[1] // world
            h_kv_local = k.shape[1] // world
            eff_batch = 1
            if cu_seqlens_host is not None and len(cu_seqlens_host) > 1:
                lengths = {
                    stop - start for start, stop in itertools.pairwise(cu_seqlens_host)
                }
                if len(lengths) == 1 and 0 not in lengths:
                    eff_batch = len(cu_seqlens_host) - 1
            route = get_pipeline_routing_decision(
                impl,
                batch=eff_batch,
                sq=max_seqlen,
                skv=max_seqlen,
                num_heads=h_local,
                num_kv_heads=h_kv_local,
                head_dim=q.shape[2],
                value_head_dim=v.shape[2],
                dtype=q.dtype,
                device=q.device,
            )

    attend = _minimax_h3_group_attend(
        impl,
        cu_seqlens=cu_seqlens,
        cu_seqlens_host=cu_seqlens_host,
        max_seqlen=max_seqlen,
        routing_heads=(
            (h_local, h_kv_local) if route == "flashinfer_cute_dsl" else None
        ),
        **attention_kwargs,
    )
    signature: tuple[Any, ...] = (
        type(impl).__name__,
        fill is not None,
        _minimax_h3_pad_only_tail(impl, cu_seqlens_host, max_seqlen),
    )
    if route is not None:
        signature = (*signature, route)

    track_fallback = sequential is not None and route == "flashinfer_cute_dsl"
    ipc_state = ipc_a2a_multi.IPC_A2A_MULTI if track_fallback else None
    prev_mismatched = frozenset(ipc_state.mismatched) if ipc_state is not None else None
    if track_fallback:
        from sglang.multimodal_gen.runtime.layers.attention.backends.flashinfer_cute_dsl import (
            track_transient_fallback,
        )

        fallback_ctx = track_transient_fallback()
    else:
        fallback_ctx = nullcontext()
    with fallback_ctx as fallback_flag:
        out = ipc_a2a_multi.ulysses_pipelined_attention(
            q,
            k,
            v,
            attend,
            groups,
            fill=fill,
            sequential=sequential,
            signature=signature,
        )
    if ipc_state is not None and prev_mismatched is not None:
        newly_mismatched = ipc_state.mismatched - prev_mismatched
        if newly_mismatched:
            reconcile_transient_verification_mismatch(
                ipc_state,
                newly_mismatched,
                had_transient_fallback=bool(fallback_flag and fallback_flag[0]),
            )
    return out


def _minimax_h3_group_attend(
    impl,
    *,
    cu_seqlens: torch.Tensor,
    cu_seqlens_host: tuple[int, ...] | None,
    max_seqlen: int,
    routing_heads: tuple[int, int] | None = None,
    **attention_kwargs,
):
    """One head group's attention over the gathered packed sequence.

    Trailing alignment rows (cu_seqlens ``[0, used, total]``) only reach their
    own rows, so they stay zero; the real rows run cuDNN SDPA varlen's own
    per-segment call, written straight into the output when the backend can.
    """
    used = max_seqlen
    pad_only_tail = _minimax_h3_pad_only_tail(impl, cu_seqlens_host, max_seqlen)
    missing_sparse_mask = (
        "first_segment_sparse_query_block_mask" in attention_kwargs
        and attention_kwargs["first_segment_sparse_query_block_mask"] is None
    )

    def attend(q_group, k_group, v_group):
        if routing_heads is not None:
            from sglang.multimodal_gen.runtime.layers.attention.backends.flashinfer_cute_dsl import (
                pipeline_head_group_routing,
            )

            routing_ctx = pipeline_head_group_routing(*routing_heads)
        else:
            routing_ctx = nullcontext()
        with routing_ctx:
            if (
                missing_sparse_mask
                and cu_seqlens_host is not None
                and impl._sparse_ready(q_group, k_group)
                and any(
                    stop - start >= impl.schedule.min_seq_len
                    for start, stop in itertools.pairwise(cu_seqlens_host)
                )
            ):
                raise ValueError(
                    "MiniMax H3 requires subblock_sparse_query_block_mask "
                    "when SubBlock sparse attention is active"
                )
            if not pad_only_tail:
                return impl.forward_varlen(
                    q_group,
                    k_group,
                    v_group,
                    cu_seqlens=cu_seqlens,
                    max_seqlen=max_seqlen,
                    cu_seqlens_host=cu_seqlens_host,
                    **attention_kwargs,
                )
            out = torch.empty_like(q_group)
            real = [t[:used].unsqueeze(0) for t in (q_group, k_group, v_group)]
            dst = out[:used].unsqueeze(0)
            if not impl.forward_into(*real, dst, None):
                dst.copy_(impl.forward(*real, None))
            out[used:].zero_()
            return out

    return attend


# aiter's varlen kernel gives a head group the same bytes as those heads inside
# the full call (checked at H3's shapes on MI355X)
_COLLECTIVE_PIPELINED_ATTENTION_BACKENDS = (AttentionBackendEnum.AITER,)
# Minimum global sequence length for NPU Ulysses 2-group collective
# pipelining (below this threshold the extra attention launch outweighs overlap).
_NPU_ULYSSES_PIPELINE_MIN_SEQ_LEN = 8192
# packed kernels that return the softmax LSE the ring merge needs
_RING_ATTENTION_BACKENDS = (AttentionBackendEnum.FA, AttentionBackendEnum.AITER)


def _minimax_h3_collective_pipelined_attention(
    attention: MiniMaxH3Attention,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    cu_seqlens: torch.Tensor,
    cu_seqlens_host: tuple[int, ...] | None,
    max_seqlen: int,
) -> torch.Tensor | None:
    """Dense attention with the collective Ulysses exchange pipelined over head
    groups, for backends the copy-engine pipeline does not serve.

    Returns None (caller keeps the sequential exchange) unless pipelining is
    enabled. Auto picks two groups: every further group adds a partial
    attention wave (MI355X, 14 heads per rank: two groups save 1.5 ms per
    layer, seven cost 2.8 ms).
    """
    groups = envs.SGLANG_DIFFUSION_ULYSSES_PIPELINE_GROUPS
    if groups < 0:
        groups = 2
    world_size, _ = get_ulysses_ctx()
    backend_supported = (
        attention._attention_backend_enum in _COLLECTIVE_PIPELINED_ATTENTION_BACKENDS
    )
    if (
        envs.SGLANG_DIFFUSION_FLASHINFER_ULYSSES
        or groups in (0, 1)
        or not backend_supported
        or q.shape[1] % (world_size * groups)
        or torch.compiler.is_compiling()
        or (not current_platform.is_npu() and torch.cuda.is_current_stream_capturing())
    ):
        return None
    impl = attention._attention_impl

    def attend(q_group, k_group, v_group):
        return impl.forward_varlen(
            q_group,
            k_group,
            v_group,
            cu_seqlens=cu_seqlens,
            max_seqlen=max_seqlen,
            cu_seqlens_host=cu_seqlens_host,
        )

    return ulysses_head_group_pipelined_attention(q, k, v, attend, groups)


def _supports_device_varlen_graph(impl) -> bool:
    from sglang.multimodal_gen.runtime.layers.attention.backends import flash_attn
    from sglang.multimodal_gen.runtime.layers.attention.backends.skip_softmax import (
        get_request_skip_softmax_params,
    )

    # Native FA consumes device offsets and a static sequence-length bound.
    # Skip-softmax needs host planning. FA3's packed-padding specialization
    # also slices and zeroes the tail using a host length; keep its eager break.
    return (
        isinstance(impl, flash_attn.FlashAttentionImpl)
        and get_request_skip_softmax_params() is None
        and (
            flash_attn.fa_ver == 4
            or (flash_attn.fa_ver == 3 and not impl.packed_trailing_padding)
        )
    )


def _live_attention_bounds() -> tuple[tuple[int, ...], int]:
    from sglang.multimodal_gen.runtime.breakable_cuda_graph.model_padders.minimax_h3 import (
        live_packed_prompt,
    )

    branch = live_packed_prompt.get()
    if branch is None:
        raise RuntimeError("H3 packed attention requires a live request branch")
    bounds = branch.bounds
    return bounds, max(bounds[1], bounds[-1] - bounds[1])


def _minimax_h3_qknorm_rope_pipelined_attention(
    attention: MiniMaxH3Attention,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    rope_cache: tuple[torch.Tensor, torch.Tensor],
    *,
    cu_seqlens: torch.Tensor,
    cu_seqlens_host: tuple[int, ...] | None,
    max_seqlen: int,
    sparse_query_block_mask: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """The pipelined attention with QK-norm + RoPE writing into the exchange.

    q/k are the raw projections. Each destination block gets its heads'
    normalized q and k written in place, so the in-place norm and the pack
    become one pass, and v moves on the copy engine. Same kernel arithmetic,
    so the result is bit-identical. Returns None, having written nothing,
    when the call cannot pipeline.
    """
    # under graph capture the forward keeps the in-place norm, and the pipeline
    # runs from the attention core's eager break point instead
    if (
        envs.SGLANG_DIFFUSION_FLASHINFER_ULYSSES
        or envs.SGLANG_DIFFUSION_ULYSSES_PIPELINE_GROUPS in (0, 1)
        or torch.cuda.is_current_stream_capturing()
    ):
        return None
    if cu_seqlens_host == ():
        cu_seqlens_host, max_seqlen = _live_attention_bounds()
        cu_seqlens = cu_seqlens[: len(cu_seqlens_host)]
    _minimax_h3_bind_attention_backend(attention, q.dtype)
    cos_sin_cache, positions = rope_cache
    head_dim = attention.head_dim
    q_weight, k_weight = attention.q_norm.weight, attention.k_norm.weight
    pipeline_kwargs = dict(
        cu_seqlens=cu_seqlens,
        cu_seqlens_host=cu_seqlens_host,
        max_seqlen=max_seqlen,
        sparse_query_block_mask=sparse_query_block_mask,
    )

    def sequential():
        # the caller's fallback: the in-place norm, then the sequential exchange
        q_normed, k_normed = q.clone(), k.clone()
        fused_inplace_qknorm_rope(
            q_normed,
            k_normed,
            q_weight,
            k_weight,
            cos_sin_cache,
            positions,
            is_neox=True,
            eps=attention.q_norm.eps,
            head_dim=head_dim,
            rope_dim=cos_sin_cache.shape[-1],
            round_norm_before_rope=True,
        )
        return _minimax_h3_sequential_attention(
            attention, q_normed, k_normed, v, **pipeline_kwargs
        )

    def fill(
        head_start: int, head_count: int, q_dst: torch.Tensor, k_dst: torch.Tensor
    ) -> None:
        heads = slice(head_start, head_start + head_count)
        fused_qknorm_rope_out_of_place(
            q[:, heads],
            k[:, heads],
            q_dst,
            k_dst,
            q_weight,
            k_weight,
            cos_sin_cache,
            positions,
            is_neox=True,
            eps=attention.q_norm.eps,
            head_dim=head_dim,
            rope_dim=cos_sin_cache.shape[-1],
            round_norm_before_rope=True,
        )

    return _minimax_h3_pipelined_attention(
        attention, q, k, v, **pipeline_kwargs, sequential=sequential, fill=fill
    )


def _minimax_h3_attention_core_impl(
    attention: MiniMaxH3Attention,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    cu_seqlens: torch.Tensor,
    cu_seqlens_host: tuple[int, ...] | None,
    max_seqlen: int,
    ulysses_active: bool,
    subblock_sparse_query_block_mask: torch.Tensor | None = None,
    ring_active: bool = False,
    gate_compress: torch.Tensor | None = None,
) -> torch.Tensor:
    """Dynamic varlen attention and Ulysses/Ring collectives.

    This is the narrow BCG break point: projections, normalization, RoPE,
    residuals, and MLPs remain captured while the dynamic packed attention
    kernel and sequence-parallel collectives execute eagerly.
    """

    if cu_seqlens_host == ():
        cu_seqlens_host, max_seqlen = _live_attention_bounds()
        cu_seqlens = cu_seqlens[: len(cu_seqlens_host)]

    _minimax_h3_bind_attention_backend(attention, q.dtype)

    if (
        ulysses_active
        and not ring_active
        and gate_compress is None
        and attention._attention_backend_enum
        is AttentionBackendEnum.SUBBLOCK_SPARSE_ATTN
        and attention._attention_impl.schedule.quantize_before_a2a
    ):
        from sglang.multimodal_gen.runtime.layers.attention.backends.subblock_sparse.prepared_sage_attention import (
            prepared_subblock_sage_attention_forward,
        )

        out = prepared_subblock_sage_attention_forward(
            q,
            k,
            v,
            impl=attention._attention_impl,
            cu_seqlens_host=cu_seqlens_host,
            max_seqlen=max_seqlen,
            ulysses_active=ulysses_active,
            ring_active=ring_active,
            query_block_mask=subblock_sparse_query_block_mask,
        )
        if out is not None:
            return out

    if (
        ulysses_active
        and not ring_active
        and gate_compress is None
        and attention._attention_backend_enum is AttentionBackendEnum.SAGE_ATTN
        and getattr(attention._attention_impl, "quantize_before_a2a", False)
    ):
        from sglang.multimodal_gen.runtime.layers.attention.backends.prepared_sage_attn import (
            prepared_dense_sage_attention_forward,
        )

        out = prepared_dense_sage_attention_forward(
            q,
            k,
            v,
            impl=attention._attention_impl,
            cu_seqlens_host=cu_seqlens_host,
            max_seqlen=max_seqlen,
            ulysses_active=ulysses_active,
            ring_active=ring_active,
        )
        if out is not None:
            return out

    if ulysses_active and not ring_active and gate_compress is None:
        pipeline_kwargs = dict(
            cu_seqlens=cu_seqlens,
            cu_seqlens_host=cu_seqlens_host,
            max_seqlen=max_seqlen,
        )
        out = _minimax_h3_pipelined_attention(
            attention,
            q,
            k,
            v,
            **pipeline_kwargs,
            sequential=lambda: _minimax_h3_sequential_attention(
                attention,
                q,
                k,
                v,
                **pipeline_kwargs,
                sparse_query_block_mask=subblock_sparse_query_block_mask,
            ),
            sparse_query_block_mask=subblock_sparse_query_block_mask,
        )
        if out is None:
            out = _minimax_h3_collective_pipelined_attention(
                attention, q, k, v, **pipeline_kwargs
            )
        if out is not None:
            return out

    if ulysses_active:
        q, k, v = _usp_input_all_to_all_packed_qkv(q, k, v)

    if attention._attention_backend_enum is AttentionBackendEnum.VIDEO_SPARSE_ATTN_H3:
        from sglang.multimodal_gen.runtime.layers.attention.backends.h3.video_sparse import (
            vsa_h3_fold_gate,
        )

        attn_metadata = (
            get_forward_context().attn_metadata
            if attention.prefix.startswith("blocks.")
            else None
        )
        # the gate stays on this rank's row shard; fold it after the output all-to-all
        fold_after_exchange = ulysses_active and gate_compress is not None
        attn_result = attention._attention_impl.forward_varlen(
            q,
            k,
            v,
            cu_seqlens=cu_seqlens,
            max_seqlen=max_seqlen,
            cu_seqlens_host=cu_seqlens_host,
            attn_metadata=attn_metadata,
            gate_compress=None if fold_after_exchange else gate_compress,
            return_compress=fold_after_exchange,
        )
        if fold_after_exchange:
            out, out_compress = attn_result
        else:
            out = attn_result
        if ulysses_active:
            out = _usp_output_all_to_all(out[None], head_dim=2)[0]
        if fold_after_exchange:
            from sglang.multimodal_gen.runtime.layers.attention.backends.h3.video_sparse import (
                vsa_h3_fold_gate,
            )

            _, ulysses_rank = get_ulysses_ctx()
            vsa_h3_fold_gate(
                out,
                gate_compress,
                _usp_all_gather(out_compress),
                attn_metadata,
                row_start=ulysses_rank * out.shape[0],
            )
        return out

    if ring_active:
        ring_ws, _ = get_ring_ctx()
        if attention._attention_backend_enum not in _RING_ATTENTION_BACKENDS:
            raise NotImplementedError(
                "MiniMax H3 ring parallelism requires the FlashAttention or "
                "aiter backend (their packed kernels return the softmax LSE)."
            )
        # max_seqlen is cu_seqlens[1] (`used`) by construction -- the real,
        # non-padding row count ring needs, already a host int here.
        out = _ring_attention_varlen(
            q,
            k,
            v,
            attn_impl=attention._attention_impl,
            real_seq_len=cu_seqlens_host[1]
            if cu_seqlens_host is not None
            else max_seqlen,
            ring_ws=ring_ws,
        )
    else:
        if (
            attention._attention_backend_enum
            is AttentionBackendEnum.SUBBLOCK_SPARSE_ATTN
        ):
            impl = attention._attention_impl
            sparse_will_run = (
                cu_seqlens_host is not None
                and impl._sparse_ready(q, k)
                and any(
                    stop - start >= impl.schedule.min_seq_len
                    for start, stop in itertools.pairwise(cu_seqlens_host)
                )
            )
            if sparse_will_run and subblock_sparse_query_block_mask is None:
                raise ValueError(
                    "MiniMax H3 requires subblock_sparse_query_block_mask "
                    "when SubBlock sparse attention is active"
                )
            out = attention._attention_impl.forward_varlen(
                q,
                k,
                v,
                cu_seqlens=cu_seqlens,
                max_seqlen=max_seqlen,
                cu_seqlens_host=cu_seqlens_host,
                first_segment_sparse_query_block_mask=(
                    subblock_sparse_query_block_mask
                ),
            )
        else:
            extra_kwargs = {}
            if (
                current_platform.is_npu()
                and attention._attention_backend_enum is AttentionBackendEnum.FA
                and not attention.prefix.startswith("blocks.")
            ):
                from sglang.multimodal_gen.runtime.layers.attention.backends.ascend_fa import (
                    AscendFAMetadata,
                )

                context = get_forward_context_or_none()
                metadata = context.attn_metadata if context is not None else None
                if (
                    isinstance(metadata, AscendFAMetadata)
                    and metadata.precision is not None
                ):
                    # Keep the refiner native when the DiT selects SD precision.
                    extra_kwargs["attn_metadata"] = AscendFAMetadata(precision="bf16")
            out = attention._attention_impl.forward_varlen(
                q,
                k,
                v,
                cu_seqlens=cu_seqlens,
                max_seqlen=max_seqlen,
                cu_seqlens_host=cu_seqlens_host,
                **extra_kwargs,
            )
    if ulysses_active:
        out = _usp_output_all_to_all(out[None], head_dim=2)[0]
    return out


_minimax_h3_attention_core_bcg = eager_on_graph(
    _minimax_h3_attention_core_impl,
    output_factory=lambda attention, q, k, v, **kwargs: q.new_empty(q.shape),
)


class MiniMaxH3Attention(nn.Module):
    def __init__(
        self,
        arch: MiniMaxH3DiTArchConfig,
        quant_config: QuantizationConfig | None,
        *,
        prefix: str,
        bcg_breakpoint: bool = True,
        cube_sparse_capable: bool = True,
    ) -> None:
        super().__init__()
        self.bcg_breakpoint = bcg_breakpoint
        MINIMAX_H3_NORM_MODULATE.mark(self)
        self.tp_size = get_tp_world_size()
        if arch.num_attention_heads % self.tp_size:
            raise ValueError(
                "MiniMax H3 attention heads must be divisible by TP size: "
                f"{arch.num_attention_heads} % {self.tp_size} != 0"
            )
        self.total_num_heads = arch.num_attention_heads
        self.num_heads = self.total_num_heads // self.tp_size
        self.head_dim = arch.attention_head_dim
        self.inner_dim = self.total_num_heads * self.head_dim
        self.local_inner_dim = self.num_heads * self.head_dim
        self.softmax_scale = self.head_dim**-0.5
        self.prefix = prefix
        self._quant_config = quant_config
        self._attention_impl = None
        self._attention_backend_enum: AttentionBackendEnum | None = None
        # attention initializes on the first real QKV tensors, after the
        # component-loading context has ended; retain the transformer-scoped
        # selection so a component override is not silently lost at runtime
        self._selected_attention_backend = get_component_forced_attn_backend()
        self._rocm_fused_mha_weights: dict[tuple[int, tuple[int, ...]], dict[str, Any]] = {}
        # Cube metadata describes only the packed multimodal sequence. The
        # text-only token refiner must preserve the exact dense FA baseline.
        self._cube_sparse_capable = cube_sparse_capable
        # The checkpoint stores one fused qkv tensor. Each logical Q/K/V
        # matrix must be sharded independently; a plain ColumnParallelLinear
        # would instead slice across the concatenated tensor and is incorrect
        # for TP > 1.
        self.qkv_proj = MergedColumnParallelLinear(
            arch.hidden_size,
            [self.inner_dim] * 3,
            bias=False,
            gather_output=False,
            params_dtype=_BF16_DTYPE,
            quant_config=quant_config,
            prefix=f"{prefix}.qkv_proj",
        )
        # explicit layout overrides checkpoint metadata and quantization inference
        if arch.checkpoint_qkv_layout is not None:
            checkpoint_qkv_is_native = arch.checkpoint_qkv_layout == "native"
        else:
            checkpoint_qkv_is_native = quant_config is not None and (
                quant_config.get_name() == "gguf"
                or quant_config.checkpoint_uses_native_qkv_layout
            )
            checkpoint_qkv_is_native = (
                checkpoint_qkv_is_native
                or arch.checkpoint_uses_diffusers_layout
                or not arch.qkv_checkpoint_grouped
            )
        if not checkpoint_qkv_is_native:
            self._install_qkv_weight_loader(arch)
        self.q_norm = _norm(arch.attention_head_dim, eps=arch.qk_norm_eps)
        self.k_norm = _norm(arch.attention_head_dim, eps=arch.qk_norm_eps)
        # cache width covers cos/sin for temporal, height, and width frequencies
        rope_dim = 6 * arch.rope_inv_freq_len
        # Not apply_qk_norm_rope: Q/K are [tokens, heads, head_dim] and the norms
        # are torch nn.RMSNorm, so the fused kernel is called directly.
        self._use_fused_qknorm_rope = (
            current_platform.is_cuda() or current_platform.is_rocm()
        ) and can_use_fused_inplace_qknorm_rope(
            arch.attention_head_dim,
            rope_dim,
            True,
            _BF16_DTYPE,
            cache_dtype=_BF16_DTYPE,
            round_norm_before_rope=True,
        )
        self.out_proj = RowParallelLinear(
            self.inner_dim,
            arch.hidden_size,
            bias=False,
            input_is_parallel=True,
            params_dtype=_BF16_DTYPE,
            quant_config=quant_config,
            prefix=f"{prefix}.out_proj",
        )
        # VSA compression gate; bf16 and unquantized (zero gate == pure sparse),
        # unless a serialized checkpoint quantized it (FastVideo's Comfy INT8 file).
        self.to_gate_compress: ColumnParallelLinear | None = None
        if arch.has_gate_compress and prefix.startswith("blocks."):
            gate_prefix = f"{prefix}.to_gate_compress"
            markers = getattr(quant_config, "layer_markers", None) or {}
            self.to_gate_compress = ColumnParallelLinear(
                arch.hidden_size,
                self.inner_dim,
                bias=False,
                gather_output=False,
                params_dtype=_BF16_DTYPE,
                quant_config=quant_config if gate_prefix in markers else None,
                prefix=gate_prefix,
            )
        # VDN-H3: None for the dense model and for the token refiner
        self.hybrid = MiniMaxH3VDNHybridAttention.build(
            arch, quant_config, prefix=prefix, local_heads=self.num_heads
        )

        self.rotary_emb = RotaryEmbedding(
            head_size=self.head_dim,
            rotary_dim=rope_dim,
            is_neox_style=True,
            use_precomputed_cache=False,
        )

    def _set_attention_backend(self, backend) -> None:
        if (
            backend.get_enum() is AttentionBackendEnum.CUBE_SPARSE_ATTN
            and not self._cube_sparse_capable
        ) or (
            backend.get_enum() is AttentionBackendEnum.ASCEND_SPARSE_ATTN
            and "token_refiner" in self.prefix.split(".")
        ):
            # The text-only refiner has its own packed sequence and stays on
            # dense FA; Ascend sparse attention applies to multimodal DiT blocks.
            backend = get_attn_backend(
                self.head_dim,
                _BF16_DTYPE,
                selected_attention_backend=AttentionBackendEnum.FA,
            )
        impl_cls = backend.get_impl_cls()
        extra_impl_args = {}
        if backend.get_enum() is AttentionBackendEnum.SAGE_ATTN:
            from sglang.multimodal_gen.runtime.server_args import get_global_server_args

            config = get_global_server_args().attention_backend_config or {}
            extra_impl_args["quantize_before_a2a"] = config.get(
                "quantize_before_a2a", False
            )
            extra_impl_args["prepared_backend"] = config.get("prepared_backend", "nccl")
        self._attention_impl = impl_cls(
            num_heads=self.num_heads,
            head_size=self.head_dim,
            causal=False,
            softmax_scale=self.softmax_scale,
            num_kv_heads=self.num_heads,
            prefix=self.prefix,
            packed_trailing_padding=True,
            quant_config=self._quant_config,
            **extra_impl_args,
        )
        # Ring only supports _RING_ATTENTION_BACKENDS; keep the resolved enum
        # alongside the impl instance instead of a second get_attn_backend()
        # call at the ring gate.
        self._attention_backend_enum = backend.get_enum()

    def _install_qkv_weight_loader(self, arch: MiniMaxH3DiTArchConfig) -> None:
        weight = self.qkv_proj.weight
        # h3 checkpoints interleave each attention head's Q, K, and V rows
        # this parameter needs reordering before the native QKV projection
        weight.checkpoint_mapping_unsafe = True
        base_loader = weight.weight_loader

        def _make_row_reorder(
            head_dim: int,
        ) -> Callable[[torch.Tensor], torch.Tensor]:
            def _reorder(loaded_weight: torch.Tensor) -> torch.Tensor:
                return _reorder_grouped_qkv_to_qkv(
                    loaded_weight,
                    num_query_groups=arch.num_attention_heads,
                    heads_per_group=1,
                    head_dim=head_dim,
                )

            return _reorder

        _reorder_checkpoint_weight = _make_row_reorder(arch.attention_head_dim)

        def _weight_loader(param: torch.Tensor, loaded_weight: torch.Tensor) -> None:
            # The grouped checkpoint layout is
            # [num_query_groups, q_per_group + k + v] before splitting.
            # MiniMax H3 uses MHA, so checkpoint rows are per-head [q, k, v],
            # while SGLang stores [q_all, k_all, v_all].
            if _copy_grouped_qkv_tp_shard(
                param,
                loaded_weight,
                num_query_groups=arch.num_attention_heads,
                head_dim=arch.attention_head_dim,
                tp_rank=self.qkv_proj.tp_rank,
                tp_size=self.tp_size,
            ):
                return
            base_loader(param, _reorder_checkpoint_weight(loaded_weight))

        if hasattr(weight, "_weight_loader"):
            weight._weight_loader = _weight_loader
        else:
            weight.weight_loader = _weight_loader
        # rank-local FSDP must reorder grouped QKV before selecting each shard
        weight.rank_local_weight_transform = _reorder_checkpoint_weight

        if isinstance(self.qkv_proj.quant_method, UnquantizedLinearMethod):
            # Heads are contiguous in the grouped checkpoint. Read only this
            # TP rank's heads, then pack its local Q/K/V on CPU before H2D.
            # This differs from FSDP, which slices the globally reordered tensor.
            def _reorder_tp_slice(local_weight: torch.Tensor) -> torch.Tensor:
                return _reorder_grouped_qkv_to_qkv(
                    local_weight,
                    num_query_groups=arch.num_attention_heads // self.tp_size,
                    heads_per_group=1,
                    head_dim=arch.attention_head_dim,
                )

            weight.rank_local_tp_shard_dim = 0
            weight.rank_local_tp_weight_transform = _reorder_tp_slice

        # A quantized checkpoint stores metadata indexed by output row next to the
        # rows themselves (NVFP4 block scales, fp8 per-channel scales). Those rows
        # are permuted above, so the per-row metadata has to be permuted the same
        # way. Row count is the gate: a swizzled scale layout is not row-indexed,
        # and per-tensor scales are scalars, so both are passed through untouched.
        # A block-FP8 scale is row-indexed too, but in blocks rather than rows:
        # it carries one row per block of weight rows, so both its permutation
        # and the row count gating it are scaled down by the block height.
        qkv_rows = 3 * arch.num_attention_heads * arch.attention_head_dim
        block_rows = _qkv_scale_block_rows(self.qkv_proj, arch.attention_head_dim)
        for name, param in self.qkv_proj.named_parameters(recurse=False):
            if name == "weight":
                continue
            rows_per_scale_row = (
                block_rows if isinstance(param, BlockQuantScaleParameter) else 1
            )
            _install_qkv_row_reorder(
                param,
                _make_row_reorder(arch.attention_head_dim // rows_per_scale_row),
                qkv_rows // rows_per_scale_row,
            )

    def _forward_mps_streamed_attention(
        self,
        x: torch.Tensor,
        *,
        rope_cache: tuple[torch.Tensor, torch.Tensor] | None,
        cu_seqlens: torch.Tensor,
        cu_seqlens_host: tuple[int, ...] | None,
    ) -> torch.Tensor:
        """Run MPS attention without materializing the full QKV activation.

        H3's fused QKV output alone is roughly 1.45 GiB at 768px.  MPS shares
        unified memory with the host, so retaining it alongside the packed
        residual and SDPA workspace can evict the OS.  Build normalized K/V
        once, then project Q a small chunk at a time and immediately consume it
        through attention and the output projection.  The formula, weights,
        and complete K/V context are unchanged; this is intentionally limited
        to single-device MPS where Ulysses collectives are not active.
        """
        total = x.shape[0]
        key = torch.empty(
            (total, self.num_heads, self.head_dim), dtype=x.dtype, device=x.device
        )
        value = torch.empty_like(key)
        cos_sin_cache = None if rope_cache is None else rope_cache[0]

        # Do not retain Q while producing the K/V cache.  Dropping the chunk
        # before the next transfer keeps only two full-width attention tensors.
        for start in range(0, total, _MPS_QKV_PROJECTION_TOKEN_CHUNK_SIZE):
            stop = min(start + _MPS_QKV_PROJECTION_TOKEN_CHUNK_SIZE, total)
            qkv, _ = self.qkv_proj(x[start:stop])
            q_chunk, k_chunk, v_chunk = qkv.split(self.local_inner_dim, dim=-1)
            del q_chunk
            k_chunk = self.k_norm(k_chunk.view(-1, self.num_heads, self.head_dim))
            if cos_sin_cache is not None:
                k_chunk = _apply_rope(k_chunk, cos_sin_cache[start:stop])
            key[start:stop].copy_(k_chunk)
            value[start:stop].copy_(v_chunk.view(-1, self.num_heads, self.head_dim))
            del qkv, k_chunk, v_chunk
            torch.mps.synchronize()
            torch.mps.empty_cache()

        if self._attention_impl is None:
            self._set_attention_backend(
                get_attn_backend(
                    self.head_dim,
                    x.dtype,
                    attention_requirements=AttentionRequirements(packed_varlen=True),
                )
            )
        bounds = (
            cu_seqlens_host
            if cu_seqlens_host is not None
            else tuple(int(item) for item in cu_seqlens.tolist())
        )
        out = torch.empty_like(x)
        for sequence_start, sequence_stop in itertools.pairwise(bounds):
            if sequence_start == sequence_stop:
                continue
            keys = key[sequence_start:sequence_stop].unsqueeze(0)
            values = value[sequence_start:sequence_stop].unsqueeze(0)
            for start in range(
                sequence_start,
                sequence_stop,
                _MPS_QKV_PROJECTION_TOKEN_CHUNK_SIZE,
            ):
                stop = min(start + _MPS_QKV_PROJECTION_TOKEN_CHUNK_SIZE, sequence_stop)
                qkv, _ = self.qkv_proj(x[start:stop])
                q_chunk, k_chunk, v_chunk = qkv.split(self.local_inner_dim, dim=-1)
                del k_chunk, v_chunk
                for query_start in range(
                    start, stop, _MPS_ATTENTION_QUERY_TOKEN_CHUNK_SIZE
                ):
                    query_stop = min(
                        query_start + _MPS_ATTENTION_QUERY_TOKEN_CHUNK_SIZE, stop
                    )
                    q = self.q_norm(
                        q_chunk[query_start - start : query_stop - start].view(
                            -1, self.num_heads, self.head_dim
                        )
                    )
                    if cos_sin_cache is not None:
                        q = _apply_rope(q, cos_sin_cache[query_start:query_stop])
                    attention_out = self._attention_impl.forward(
                        q.unsqueeze(0), keys, values, None
                    )[0]
                    projected, _ = self.out_proj(
                        attention_out.reshape(
                            query_stop - query_start, self.local_inner_dim
                        )
                    )
                    out[query_start:query_stop].copy_(projected)
                    del q, attention_out, projected
                del qkv, q_chunk
                torch.mps.synchronize()
                torch.mps.empty_cache()

        del key, value
        torch.mps.empty_cache()
        return out

    def _forward_npu_triton_ulysses_attention(
        self,
        qkv: torch.Tensor,
        *,
        rope_cache: tuple[torch.Tensor, torch.Tensor] | None,
        cu_seqlens: torch.Tensor,
        cu_seqlens_host: tuple[int, ...] | None,
        max_seqlen: int,
        ulysses_active: bool,
        ring_active: bool,
        project_out: bool = True,
    ) -> torch.Tensor | None:
        """Fused NPU Triton QKV-norm-RoPE-pack + Ulysses attention path."""
        if not (
            current_platform.is_npu()
            and ulysses_active
            and not ring_active
            and rope_cache is not None
            and self.hybrid is None
            and self.to_gate_compress is None
            and not torch.is_grad_enabled()
            and not torch.compiler.is_compiling()
            and not is_in_breakable_cuda_graph()
            and MINIMAX_H3_NORM_MODULATE.is_enabled(self)
        ):
            return None
        cos_sin_cache, positions = rope_cache
        if not can_use_npu_triton_split_qkv_norm_rope_pack(
            qkv,
            self.q_norm.weight,
            self.k_norm.weight,
            cos_sin_cache,
            positions,
            head_dim=self.head_dim,
        ):
            return None
        _minimax_h3_bind_attention_backend(self, qkv.dtype)
        q_eps = getattr(
            self.q_norm, "variance_epsilon", getattr(self.q_norm, "eps", None)
        )
        k_eps = getattr(
            self.k_norm, "variance_epsilon", getattr(self.k_norm, "eps", None)
        )
        world_size, _ = get_ulysses_ctx()
        if not (
            self._attention_backend_enum
            in (AttentionBackendEnum.LASER_ATTN, AttentionBackendEnum.FA)
            and q_eps is not None
            and q_eps == k_eps
            and self.num_heads % world_size == 0
        ):
            return None

        total = qkv.shape[0]
        pipe_groups = envs.SGLANG_DIFFUSION_ULYSSES_PIPELINE_GROUPS
        if pipe_groups < 0:
            pipe_groups = 2
        groups = (
            pipe_groups
            if (
                pipe_groups > 1
                and total * world_size >= _NPU_ULYSSES_PIPELINE_MIN_SEQ_LEN
                and self.num_heads % (world_size * pipe_groups) == 0
            )
            else 1
        )
        packed = npu_triton_split_qkv_norm_rope_pack(
            qkv,
            self.q_norm.weight,
            self.k_norm.weight,
            cos_sin_cache,
            positions,
            num_heads=self.num_heads,
            head_dim=self.head_dim,
            rope_dim=cos_sin_cache.shape[-1],
            world_size=world_size,
            groups=groups,
            eps=float(q_eps),
        )
        impl = self._attention_impl
        if groups > 1:

            def _attend_group(q_g, k_g, v_g):
                return impl.forward_varlen(
                    q_g,
                    k_g,
                    v_g,
                    cu_seqlens=cu_seqlens,
                    max_seqlen=max_seqlen,
                    cu_seqlens_host=cu_seqlens_host,
                )

            out = ulysses_head_group_pipelined_prepacked_attention(
                packed,
                _attend_group,
            )
        else:
            q_g, k_g, v_g = _usp_exchange_prepacked_qkv(packed[0])
            out = impl.forward_varlen(
                q_g,
                k_g,
                v_g,
                cu_seqlens=cu_seqlens,
                max_seqlen=max_seqlen,
                cu_seqlens_host=cu_seqlens_host,
            )
            out = _usp_output_all_to_all(out[None], head_dim=2)[0]
        out = out.reshape(total, self.num_heads * self.head_dim)
        if not project_out:
            return out
        out, _ = self.out_proj(out)
        return out

    @staticmethod
    def _aiter_asm_preshuffled_mm(
        x: torch.Tensor, weight: torch.Tensor
    ) -> torch.Tensor:
        import aiter

        x_2d = x.reshape(-1, x.shape[-1])
        if x_2d.stride(-1) != 1:
            x_2d = x_2d.contiguous()
        out = x_2d.new_empty(x_2d.shape[0], weight.shape[0])
        aiter.gemm_a16w16_asm(
            x_2d,
            weight,
            out,
            bias=None,
            kernelName="_ZN5aiter36bf16gemm_bf16_tn_256x256_bpreshuffleE",
            bpreshuffle=True,
        )
        return out.view(*x.shape[:-1], weight.shape[0])

    def prepare_rocm_fused_mha_weights(
        self, world: int, group_sizes: tuple[int, ...]
    ) -> dict[str, Any] | None:
        """Split qkv_proj rows into (g0, rest) and out_proj cols into (first, last)
        for zero-exposed-SDMA QKV+SDMA+OUT overlap on gfx950 (BF16 and Online FP8)."""
        key = (world, group_sizes)
        cached = self._rocm_fused_mha_weights.get(key)
        if cached is not None:
            return cached
        if (
            not current_platform.is_rocm()
            or self.tp_size != 1
            or self.hybrid is not None
            or self.to_gate_compress is not None
            or type(self.qkv_proj) is not MergedColumnParallelLinear
            or type(self.out_proj) is not RowParallelLinear
            or getattr(self.qkv_proj, "bias", None) is not None
            or getattr(self.out_proj, "bias", None) is not None
            or len(group_sizes) < 2
            or self.num_heads % world != 0
        ):
            return None

        hl = self.num_heads // world
        if sum(group_sizes) != hl:
            return None
        g0 = group_sizes[0]
        h_rest = hl - g0
        h_last = group_sizes[-1]
        h_first = hl - h_last
        D = self.head_dim

        qkv_w = self.qkv_proj.weight
        out_w = self.out_proj.weight

        # Case 1: Unquantized BF16
        if (
            isinstance(self.qkv_proj.quant_method, UnquantizedLinearMethod)
            and isinstance(self.out_proj.quant_method, UnquantizedLinearMethod)
            and qkv_w.dtype == _BF16_DTYPE
            and out_w.dtype == _BF16_DTYPE
            and not getattr(qkv_w, "aiter_preshuffled", False)
            and not getattr(out_w, "aiter_preshuffled", False)
        ):
            K_in = qkv_w.shape[1]
            N_out = out_w.shape[0]
            qkv_5d = qkv_w.data.view(3, world, hl, D, K_in)
            w_g0 = qkv_5d[:, :, :g0, :, :].reshape(3 * world * g0 * D, K_in).contiguous()
            w_rest = (
                qkv_5d[:, :, g0:, :, :]
                .reshape(3 * world * h_rest * D, K_in)
                .contiguous()
            )
            out_4d = out_w.data.view(N_out, world, hl, D)
            w_of = (
                out_4d[:, :, :h_first, :]
                .reshape(N_out, world * h_first * D)
                .contiguous()
            )
            w_ol = (
                out_4d[:, :, h_first:, :]
                .reshape(N_out, world * h_last * D)
                .contiguous()
            )

            use_asm_g0 = False
            use_asm_rest = False
            try:
                from aiter.ops.shuffle import shuffle_weight

                if USE_AITER_GFX95 and K_in % 64 == 0:
                    if w_g0.shape[0] % 256 == 0:
                        w_g0 = shuffle_weight(w_g0, layout=(16, 16))
                        use_asm_g0 = True
                    if w_rest.shape[0] % 256 == 0:
                        w_rest = shuffle_weight(w_rest, layout=(16, 16))
                        use_asm_rest = True
            except Exception:
                pass

            entry = {
                "kind": "bf16",
                "g0": g0,
                "h_rest": h_rest,
                "h_first": h_first,
                "h_last": h_last,
                "w_g0": w_g0,
                "w_rest": w_rest,
                "use_asm_g0": use_asm_g0,
                "use_asm_rest": use_asm_rest,
                "w_of": w_of,
                "w_ol_t": w_ol.t(),
            }
            self._rocm_fused_mha_weights[key] = entry
            return entry

        # Case 2: Online FP8 (gfx950 per-token x per-channel rowwise scaled_mm)
        if (
            getattr(self.qkv_proj.quant_method, "use_gfx950_ptpc_fp8", False)
            and getattr(self.out_proj.quant_method, "use_gfx950_ptpc_fp8", False)
            and qkv_w.dtype == torch.float8_e4m3fn
            and out_w.dtype == torch.float8_e4m3fn
            and getattr(self.qkv_proj, "weight_scale", None) is not None
            and getattr(self.out_proj, "weight_scale", None) is not None
        ):
            K_in = qkv_w.shape[0]
            N_out = out_w.shape[1]
            qkv_nk = qkv_w.data.t().contiguous().view(3, world, hl, D, K_in)
            qkv_s = self.qkv_proj.weight_scale.data.view(3, world, hl, D)
            w_g0 = (
                qkv_nk[:, :, :g0, :, :]
                .reshape(3 * world * g0 * D, K_in)
                .contiguous()
                .t()
            )
            s_g0 = qkv_s[:, :, :g0, :].reshape(1, 3 * world * g0 * D).contiguous()
            w_rest = (
                qkv_nk[:, :, g0:, :, :]
                .reshape(3 * world * h_rest * D, K_in)
                .contiguous()
                .t()
            )
            s_rest = qkv_s[:, :, g0:, :].reshape(1, 3 * world * h_rest * D).contiguous()

            out_nk = out_w.data.t().contiguous().view(N_out, world, hl, D)
            out_s = self.out_proj.weight_scale.data.reshape(1, N_out).contiguous()
            w_of = (
                out_nk[:, :, :h_first, :]
                .reshape(N_out, world * h_first * D)
                .contiguous()
                .t()
            )
            w_ol = (
                out_nk[:, :, h_first:, :]
                .reshape(N_out, world * h_last * D)
                .contiguous()
                .t()
            )
            entry = {
                "kind": "fp8",
                "g0": g0,
                "h_rest": h_rest,
                "h_first": h_first,
                "h_last": h_last,
                "w_g0": w_g0,
                "s_g0": s_g0,
                "w_rest": w_rest,
                "s_rest": s_rest,
                "w_of": w_of,
                "w_ol": w_ol,
                "s_out": out_s,
            }
            self._rocm_fused_mha_weights[key] = entry
            return entry
        return None

    def _forward_rocm_fused_mha_sdma(
        self,
        x: torch.Tensor,
        *,
        rope_cache: tuple[torch.Tensor, torch.Tensor] | None,
        cu_seqlens: torch.Tensor,
        cu_seqlens_host: tuple[int, ...] | None,
        max_seqlen: int,
        subblock_sparse_query_block_mask: torch.Tensor | None,
        ulysses_active: bool,
        ring_active: bool,
        x_prequant: tuple[torch.Tensor, torch.Tensor] | None,
        project_out: bool,
    ) -> torch.Tensor | None:
        if (
            not current_platform.is_rocm()
            or not ulysses_active
            or ring_active
            or not project_out
            or rope_cache is None
            or not self._use_fused_qknorm_rope
            or self.hybrid is not None
            or self.to_gate_compress is not None
            or self.tp_size != 1
            or torch.is_grad_enabled()
            or torch.compiler.is_compiling()
            or is_in_breakable_cuda_graph()
            or envs.SGLANG_DIFFUSION_FLASHINFER_ULYSSES
            or envs.SGLANG_DIFFUSION_ULYSSES_PIPELINE_GROUPS in (0, 1)
            or getattr(self, "_rocm_fused_mha_unsupported", False)
        ):
            return None

        from sglang.multimodal_gen.runtime.distributed.device_communicators.sdma_a2a import (
            SDMA_A2A,
            sdma_a2a_ready,
        )
        from sglang.multimodal_gen.runtime.distributed.parallel_state import (
            get_sp_group,
        )

        ulysses_group = get_sp_group().ulysses_group
        if not sdma_a2a_ready(ulysses_group, opt_in=True):
            return None

        if cu_seqlens_host == ():
            cu_seqlens_host, max_seqlen = _live_attention_bounds()
            cu_seqlens = cu_seqlens[: len(cu_seqlens_host)]

        world, rank = get_ulysses_ctx()
        out_dtype = torch.bfloat16 if x.element_size() == 1 else x.dtype
        _minimax_h3_bind_attention_backend(self, out_dtype)
        if self._attention_backend_enum is not AttentionBackendEnum.AITER:
            return None
        impl = self._attention_impl
        if getattr(impl, "sinks", None) is not None:
            return None

        total = x.shape[0]
        plan = SDMA_A2A.resolve_fused_mha_plan(
            s_local=total,
            num_heads=self.num_heads,
            head_dim=self.head_dim,
            groups=envs.SGLANG_DIFFUSION_ULYSSES_PIPELINE_GROUPS,
        )
        if plan is None or plan.groups < 2:
            return None
        group_sizes = plan.part_group_sizes(0)
        entry = self._rocm_fused_mha_weights.get((world, group_sizes))
        if entry is None:
            entry = self.prepare_rocm_fused_mha_weights(world, group_sizes)
        if entry is None:
            self._rocm_fused_mha_unsupported = True
            return None

        cos_sin_cache, positions = rope_cache
        D = self.head_dim
        rope_dim = cos_sin_cache.shape[-1]
        q_weight, k_weight = self.q_norm.weight, self.k_norm.weight
        eps = self.q_norm.eps
        kind = entry["kind"]
        g0 = entry["g0"]
        h_rest = entry["h_rest"]
        rest_qkv: list[torch.Tensor] = []

        if kind == "fp8":
            import aiter

            if x_prequant is not None:
                qx, sx = x_prequant[0], x_prequant[1]
            else:
                x2d = x if x.is_contiguous() else x.contiguous()
                qx, sx = aiter.per_token_quant_hip(x2d, quant_dtype=torch.float8_e4m3fn)
            x_in_bf16 = None
        else:
            qx = sx = None
            x_in_bf16 = x if x.is_contiguous() else x.contiguous()

        def produce_g0(qs0, ks0, vs0, own_q0, own_k0, own_v0):
            if kind == "fp8":
                qkv0 = torch._scaled_mm(
                    qx,
                    entry["w_g0"],
                    scale_a=sx,
                    scale_b=entry["s_g0"],
                    out_dtype=out_dtype,
                )
            elif entry["use_asm_g0"]:
                qkv0 = self._aiter_asm_preshuffled_mm(x_in_bf16, entry["w_g0"])
            else:
                qkv0 = torch.nn.functional.linear(x_in_bf16, entry["w_g0"])
            w_g0_dim = world * g0 * D
            q0, k0, v0 = qkv0.split(w_g0_dim, dim=-1)
            q0 = q0.view(total, world * g0, D)
            k0 = k0.view(total, world * g0, D)
            v0 = v0.view(total, world * g0, D)
            fused_qknorm_rope_pack_sdma_qkv(
                q0,
                k0,
                v0,
                qs0,
                ks0,
                vs0,
                own_q0,
                own_k0,
                own_v0,
                q_weight,
                k_weight,
                cos_sin_cache,
                positions,
                world_size=world,
                rank=rank,
                head_offset=0,
                group_heads=g0,
                local_heads=g0,
                is_neox=True,
                eps=eps,
                head_dim=D,
                rope_dim=rope_dim,
                round_norm_before_rope=True,
            )

        def produce_rest():
            if kind == "fp8":
                qkvr = torch._scaled_mm(
                    qx,
                    entry["w_rest"],
                    scale_a=sx,
                    scale_b=entry["s_rest"],
                    out_dtype=out_dtype,
                )
            elif entry["use_asm_rest"]:
                qkvr = self._aiter_asm_preshuffled_mm(x_in_bf16, entry["w_rest"])
            else:
                qkvr = torch.nn.functional.linear(x_in_bf16, entry["w_rest"])
            w_rest_dim = world * h_rest * D
            qr, kr, vr = qkvr.split(w_rest_dim, dim=-1)
            rest_qkv.clear()
            rest_qkv.extend(
                (
                    qr.view(total, world * h_rest, D),
                    kr.view(total, world * h_rest, D),
                    vr.view(total, world * h_rest, D),
                )
            )

        def fill_rest_group(g, h0_in_rest, gh, qs, ks, vs, own_q, own_k, own_v):
            qr, kr, vr = rest_qkv
            fused_qknorm_rope_pack_sdma_qkv(
                qr,
                kr,
                vr,
                qs,
                ks,
                vs,
                own_q,
                own_k,
                own_v,
                q_weight,
                k_weight,
                cos_sin_cache,
                positions,
                world_size=world,
                rank=rank,
                head_offset=h0_in_rest,
                group_heads=gh,
                local_heads=h_rest,
                is_neox=True,
                eps=eps,
                head_dim=D,
                rope_dim=rope_dim,
                round_norm_before_rope=True,
            )

        def attend(q_g, k_g, v_g):
            return impl.forward_varlen(
                q_g,
                k_g,
                v_g,
                cu_seqlens=cu_seqlens,
                max_seqlen=max_seqlen,
                cu_seqlens_host=cu_seqlens_host,
            )

        def project_first(buf_first):
            if kind == "fp8":
                import aiter

                qf, sf = aiter.per_token_quant_hip(
                    buf_first, quant_dtype=torch.float8_e4m3fn
                )
                return torch._scaled_mm(
                    qf,
                    entry["w_of"],
                    scale_a=sf,
                    scale_b=entry["s_out"],
                    out_dtype=out_dtype,
                )
            return torch.nn.functional.linear(buf_first, entry["w_of"])

        def project_last_add(buf_last, out):
            if kind == "fp8":
                import aiter

                ql, sl = aiter.per_token_quant_hip(
                    buf_last, quant_dtype=torch.float8_e4m3fn
                )
                part = torch._scaled_mm(
                    ql,
                    entry["w_ol"],
                    scale_a=sl,
                    scale_b=entry["s_out"],
                    out_dtype=out_dtype,
                )
                out.add_(part)
                return out
            return torch.addmm(out, buf_last, entry["w_ol_t"], beta=1.0, alpha=1.0)

        def sequential_attn():
            if kind == "fp8":
                qkv0_r = torch._scaled_mm(
                    qx,
                    entry["w_g0"],
                    scale_a=sx,
                    scale_b=entry["s_g0"],
                    out_dtype=out_dtype,
                )
                qkvr_r = torch._scaled_mm(
                    qx,
                    entry["w_rest"],
                    scale_a=sx,
                    scale_b=entry["s_rest"],
                    out_dtype=out_dtype,
                )
                q0_r, k0_r, v0_r = [
                    t.view(total, world, g0, D)
                    for t in qkv0_r.split(world * g0 * D, dim=-1)
                ]
                qr_r, kr_r, vr_r = [
                    t.view(total, world, h_rest, D)
                    for t in qkvr_r.split(world * h_rest * D, dim=-1)
                ]
                q_r = (
                    torch.cat((q0_r, qr_r), dim=2)
                    .reshape(total, self.num_heads, D)
                    .contiguous()
                )
                k_r = (
                    torch.cat((k0_r, kr_r), dim=2)
                    .reshape(total, self.num_heads, D)
                    .contiguous()
                )
                v_r = (
                    torch.cat((v0_r, vr_r), dim=2)
                    .reshape(total, self.num_heads, D)
                    .contiguous()
                )
            else:
                qkv_ref, _ = self.qkv_proj(x if x_prequant is None else x_prequant)
                q_r, k_r, v_r = qkv_ref.split(self.local_inner_dim, dim=-1)
                q_r = q_r.view(total, self.num_heads, D).clone()
                k_r = k_r.view(total, self.num_heads, D).clone()
                v_r = v_r.view(total, self.num_heads, D)
            fused_inplace_qknorm_rope(
                q_r,
                k_r,
                q_weight,
                k_weight,
                cos_sin_cache,
                positions,
                is_neox=True,
                eps=eps,
                head_dim=D,
                rope_dim=rope_dim,
                round_norm_before_rope=True,
            )
            return _minimax_h3_sequential_attention(
                self,
                q_r,
                k_r,
                v_r,
                cu_seqlens=cu_seqlens,
                cu_seqlens_host=cu_seqlens_host,
                max_seqlen=max_seqlen,
                sparse_query_block_mask=subblock_sparse_query_block_mask,
            )

        return SDMA_A2A.fused_mha_attention(
            s_local=total,
            num_heads=self.num_heads,
            head_dim=D,
            dtype=out_dtype,
            device=x.device,
            groups=envs.SGLANG_DIFFUSION_ULYSSES_PIPELINE_GROUPS,
            produce_g0=produce_g0,
            produce_rest=produce_rest,
            fill_rest_group=fill_rest_group,
            attend=attend,
            project_first=project_first,
            project_last_add=project_last_add,
            sequential_attn=sequential_attn,
            signature=(type(impl).__name__, kind, group_sizes),
        )

    def forward(
        self,
        x: torch.Tensor,
        *,
        rope_cache: tuple[torch.Tensor, torch.Tensor] | None,
        cu_seqlens: torch.Tensor,
        cu_seqlens_host: tuple[int, ...] | None = None,
        max_seqlen: int,
        subblock_sparse_query_block_mask: torch.Tensor | None = None,
        ulysses_active: bool = False,
        ring_active: bool = False,
        x_prequant: tuple[torch.Tensor, torch.Tensor] | None = None,
        project_out: bool = True,
    ) -> torch.Tensor:
        """x: [T, hidden] packed thd rows -> [T, hidden].

        ``x_prequant``: ``x`` already quantized for ``qkv_proj`` as ``(fp8, scales)``.
        ``project_out=False`` returns the attention rows before ``out_proj``
        (dense attention only).

        Operation order: fused qkv projection -> per-head q/k RMSNorm -> RoPE
        on q/k -> variable-length non-causal flash attention -> output projection.

        With Ulysses sequence parallelism, x holds this rank's row shard;
        qkv/norm/RoPE run locally, an all-to-all trades sequence for heads.
        Each rank attends the full sequence with heads/world_size local heads,
        so cu_seqlens retains global packed-document semantics. The inverse
        all-to-all restores the row shard before the output projection.
        """
        if x.device.type == "mps" and not ulysses_active:
            return self._forward_mps_streamed_attention(
                x,
                rope_cache=rope_cache,
                cu_seqlens=cu_seqlens,
                cu_seqlens_host=cu_seqlens_host,
            )

        fused_mha_out = self._forward_rocm_fused_mha_sdma(
            x,
            rope_cache=rope_cache,
            cu_seqlens=cu_seqlens,
            cu_seqlens_host=cu_seqlens_host,
            max_seqlen=max_seqlen,
            subblock_sparse_query_block_mask=subblock_sparse_query_block_mask,
            ulysses_active=ulysses_active,
            ring_active=ring_active,
            x_prequant=x_prequant,
            project_out=project_out,
        )
        if fused_mha_out is not None:
            return fused_mha_out

        total = x.shape[0]
        qkv, _ = self.qkv_proj(x if x_prequant is None else x_prequant)
        npu_out = self._forward_npu_triton_ulysses_attention(
            qkv,
            rope_cache=rope_cache,
            cu_seqlens=cu_seqlens,
            cu_seqlens_host=cu_seqlens_host,
            max_seqlen=max_seqlen,
            ulysses_active=ulysses_active,
            ring_active=ring_active,
            project_out=project_out,
        )
        if npu_out is not None:
            return npu_out
        q, k, v = qkv.split(self.local_inner_dim, dim=-1)
        q = q.view(total, self.num_heads, self.head_dim)
        k = k.view(total, self.num_heads, self.head_dim)
        v = v.view(total, self.num_heads, self.head_dim)
        if (
            self.hybrid is not None
            and self._attention_backend_enum
            is AttentionBackendEnum.HYBRID_WINDOW_ATTN_H3
        ):
            return self.hybrid(
                self,
                x,
                q,
                k,
                v,
                rope_cache=rope_cache,
                cu_seqlens=cu_seqlens,
                cu_seqlens_host=cu_seqlens_host,
                max_seqlen=max_seqlen,
                ulysses_active=ulysses_active,
                ring_active=ring_active,
            )
        # The fused qk-norm/RoPE, pipelined Ulysses exchange and attention kernels
        # are untraceable, and the traceable fallback is slower than eager, so a
        # compiled DiT runs this section eager and compiles around it.
        attend = self._attend_eager if torch.compiler.is_compiling() else self._attend
        out = attend(
            x,
            q,
            k,
            v,
            rope_cache=rope_cache,
            cu_seqlens=cu_seqlens,
            cu_seqlens_host=cu_seqlens_host,
            max_seqlen=max_seqlen,
            subblock_sparse_query_block_mask=subblock_sparse_query_block_mask,
            ulysses_active=ulysses_active,
            ring_active=ring_active,
        )
        if not project_out:
            return out
        out, _ = self.out_proj(out)
        return out

    def _attend(
        self,
        x: torch.Tensor,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        rope_cache: tuple[torch.Tensor, torch.Tensor] | None,
        cu_seqlens: torch.Tensor,
        cu_seqlens_host: tuple[int, ...] | None,
        max_seqlen: int,
        subblock_sparse_query_block_mask: torch.Tensor | None,
        ulysses_active: bool,
        ring_active: bool,
    ) -> torch.Tensor:
        """q/k/v [T, heads, head_dim] -> attention output [T, heads * head_dim]."""
        total = x.shape[0]
        if rope_cache is None:
            q, k = _apply_qk_norm(
                q,
                k,
                self.q_norm,
                self.k_norm,
                self.head_dim,
            )
        else:
            cos_sin_cache, positions = rope_cache
            if self._use_fused_qknorm_rope:
                if ulysses_active and not ring_active:
                    out = _minimax_h3_qknorm_rope_pipelined_attention(
                        self,
                        q,
                        k,
                        v,
                        rope_cache,
                        cu_seqlens=cu_seqlens,
                        cu_seqlens_host=cu_seqlens_host,
                        max_seqlen=max_seqlen,
                        sparse_query_block_mask=subblock_sparse_query_block_mask,
                    )
                    if out is not None:
                        return out.reshape(total, self.num_heads * self.head_dim)
                if (
                    not ulysses_active
                    and not ring_active
                    and not q.is_contiguous()
                    and not torch.compiler.is_compiling()
                    and not (self.bcg_breakpoint and is_in_breakable_cuda_graph())
                ):
                    _minimax_h3_bind_attention_backend(self, q.dtype)
                    impl = self._attention_impl
                    if (
                        self._attention_backend_enum
                        in (
                            AttentionBackendEnum.DYNAMIC_CUDNN_SDPA,
                            AttentionBackendEnum.FLASHINFER_CUTE_DSL,
                        )
                        and getattr(impl, "prefers_dense_qkv", None) is not None
                    ):
                        bounds = (
                            tuple(cu_seqlens_host)
                            if cu_seqlens_host is not None and len(cu_seqlens_host) > 0
                            else None
                        )
                        used = (
                            trailing_padding_used_len(
                                total_tokens=total,
                                max_seqlen=max_seqlen,
                                bounds=bounds,
                            )
                            if bounds is not None
                            and getattr(impl, "packed_trailing_padding", False)
                            else None
                        )
                        live = used if used is not None else total
                        q_in = q[:live]
                        k_in = k[:live]
                        v_in = v[:live]
                        if impl.prefers_dense_qkv(q_in, k_in, v_in):
                            # Single-launch out-of-place QK-norm + RoPE + dense V copy
                            # over live rows eliminates strided Q/K write-back and the
                            # 3 separate dense copies required by CuTe-DSL FMHA.
                            qkv_dense = torch.empty(
                                (3, live, self.num_heads, self.head_dim),
                                dtype=q.dtype,
                                device=q.device,
                            )
                            q_dense, k_dense, v_dense = qkv_dense.unbind(0)
                            fused_qknorm_rope_out_of_place_qkv(
                                q_in,
                                k_in,
                                v_in,
                                q_dense,
                                k_dense,
                                v_dense,
                                self.q_norm.weight,
                                self.k_norm.weight,
                                cos_sin_cache,
                                positions[:live],
                                is_neox=True,
                                eps=self.q_norm.eps,
                                head_dim=self.head_dim,
                                rope_dim=cos_sin_cache.shape[-1],
                                round_norm_before_rope=True,
                            )
                            if used is not None:
                                out = q.new_empty(total, self.num_heads, self.head_dim)
                                out[used:].zero_()
                                dst = out[:used].unsqueeze(0)
                                q_4d = q_dense.unsqueeze(0)
                                k_4d = k_dense.unsqueeze(0)
                                v_4d = v_dense.unsqueeze(0)
                                if not impl.forward_into(q_4d, k_4d, v_4d, dst, None):
                                    dst.copy_(impl.forward(q_4d, k_4d, v_4d, None))
                                return out.reshape(
                                    total, self.num_heads * self.head_dim
                                )
                            q, k, v = q_dense, k_dense, v_dense
                            fused_done = True
                        else:
                            fused_done = False
                    else:
                        fused_done = False
                else:
                    fused_done = False
                if not fused_done:
                    fused_inplace_qknorm_rope(
                        q,
                        k,
                        self.q_norm.weight,
                        self.k_norm.weight,
                        cos_sin_cache,
                        positions,
                        is_neox=True,
                        eps=self.q_norm.eps,
                        head_dim=self.head_dim,
                        rope_dim=cos_sin_cache.shape[-1],
                        round_norm_before_rope=True,
                    )
            else:
                q, k = _apply_qk_norm_rope(
                    q,
                    k,
                    self.q_norm,
                    self.k_norm,
                    self.head_dim,
                    cos_sin_cache,
                    positions,
                    self.rotary_emb,
                )

        gate_compress = None
        if (
            self._attention_backend_enum is AttentionBackendEnum.VIDEO_SPARSE_ATTN_H3
            and self.to_gate_compress is not None
        ):
            gate_flat, _ = self.to_gate_compress(x)
            gate_compress = gate_flat.view(total, self.num_heads, self.head_dim)

        core_kwargs = dict(
            cu_seqlens=cu_seqlens,
            cu_seqlens_host=cu_seqlens_host,
            max_seqlen=max_seqlen,
            subblock_sparse_query_block_mask=subblock_sparse_query_block_mask,
            ulysses_active=ulysses_active,
            ring_active=ring_active,
            gate_compress=gate_compress,
        )
        if self.bcg_breakpoint and is_in_breakable_cuda_graph():
            from sglang.multimodal_gen.runtime.breakable_cuda_graph.model_padders.minimax_h3 import (
                live_packed_prompt,
            )

            branch = live_packed_prompt.get()
            if cu_seqlens_host == () and branch is not None and branch.capture_varlen:
                # The normal two capture-stream warmups initialize the same backend and workspace.
                out = self._attention_impl.forward_padded_single_sequence(
                    q, k, v, cu_seqlens=cu_seqlens, max_seqlen=max_seqlen
                )
            else:
                out = _minimax_h3_attention_core_bcg(self, q, k, v, **core_kwargs)
        else:
            out = _minimax_h3_attention_core_impl(self, q, k, v, **core_kwargs)
        return out.reshape(total, self.num_heads * self.head_dim)

    _attend_eager = torch.compiler.disable(_attend)


class MiniMaxH3MLP(nn.Module):
    def __init__(
        self,
        arch: MiniMaxH3DiTArchConfig,
        quant_config: QuantizationConfig | None,
        *,
        prefix: str,
    ) -> None:
        super().__init__()
        # As with qkv, gate and up are two independently sharded logical
        # matrices even though the checkpoint stores them fused.
        self.fc1 = MergedColumnParallelLinear(
            arch.hidden_size,
            [arch.ffn_hidden_size] * 2,
            bias=False,
            gather_output=False,
            params_dtype=_BF16_DTYPE,
            quant_config=quant_config,
            prefix=f"{prefix}.fc1",
        )
        # Chunk the fused fc1 output as [gate, up], then compute
        # silu(gate) * up.
        self.fc2 = RowParallelLinear(
            arch.ffn_hidden_size,
            arch.hidden_size,
            bias=False,
            input_is_parallel=True,
            params_dtype=_BF16_DTYPE,
            quant_config=quant_config,
            prefix=f"{prefix}.fc2",
        )
        self.reuse_fc1_activation = quant_config is None or (
            quant_config.get_name() == "gguf"
        )
        self._npu_swiglu = SiluAndMul() if current_platform.is_npu() else None
        FUSED_LINEAR_SWIGLU.mark(self, "fc1")

    def _fused_fc1_swiglu(self, x: torch.Tensor) -> torch.Tensor | None:
        if (
            not isinstance(x, tuple)
            and not _accepts_mxfp8_input(self.fc2)
            and FUSED_LINEAR_SWIGLU.is_enabled(self)
            and can_use_linear_swiglu(self.fc1, x)
        ):
            from sglang.multimodal_gen.runtime.layers.lora.linear import (
                BaseLayerWithLoRA,
            )

            base = (
                self.fc1.base_layer
                if isinstance(self.fc1, BaseLayerWithLoRA)
                else self.fc1
            )
            return fused_linear_swiglu(x, base.weight)
        return None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not isinstance(x, tuple) and x.device.type == "mps":
            out = torch.empty_like(x)
            for start in range(0, x.shape[0], _MPS_MLP_TOKEN_CHUNK_SIZE):
                stop = min(start + _MPS_MLP_TOKEN_CHUNK_SIZE, x.shape[0])
                hidden, _ = self.fc1(x[start:stop])
                hidden = _silu_mul(hidden, reuse_input=self.reuse_fc1_activation)
                chunk, _ = self.fc2(hidden)
                out[start:stop].copy_(chunk)
                del hidden, chunk
                torch.mps.synchronize()
                torch.mps.empty_cache()
            return out
        if (activated := self._fused_fc1_swiglu(x)) is not None:
            out, _ = self.fc2(activated)
            return out
        hidden, _ = self.fc1(x)
        if _accepts_mxfp8_input(self.fc2) and can_use_silu_mul_mxfp8(hidden):
            out, _ = self.fc2(silu_mul_mxfp8(hidden))
            return out
        if _accepts_nvfp4_swiglu(self.fc2):
            quantized = try_silu_mul_nvfp4(
                hidden, self.fc2.input_global_scale_inv, self.fc2.weight_scale_2
            )
            if quantized is not None:
                out, _ = self.fc2(quantized)
                return out
        out, _ = self.fc2(self._activate(hidden))
        return out

    def fc2_input(self, x: torch.Tensor) -> torch.Tensor:
        """fc2's input for ``x``: fc1 and SwiGLU, unquantized layers only."""
        if (activated := self._fused_fc1_swiglu(x)) is not None:
            return activated
        hidden, _ = self.fc1(x)
        return self._activate(hidden)

    def _activate(self, hidden: torch.Tensor) -> torch.Tensor:
        if (
            self._npu_swiglu is not None
            and hidden.device.type == "npu"
            and hidden.dtype in (torch.float16, torch.bfloat16)
        ):
            return self._npu_swiglu(hidden)
        return _silu_mul(hidden, reuse_input=self.reuse_fc1_activation)


class MiniMaxH3AdalnProj(nn.Module):
    """SiLU + zero-init linear over unique condition embeddings.

    Per block, three modalities each produce six H-wide vectors:
    [M, t_dim] -> [M, 3*6H] -> view(M*3, 6H) -> chunk(6).
    The final layer uses one modality and produces two H-wide vectors:
    [M, t_dim] -> [M, 2H] -> chunk(2).
    """

    def __init__(
        self,
        arch: MiniMaxH3DiTArchConfig,
        out_features: int,
        quant_config: QuantizationConfig | None,
        *,
        prefix: str,
        expand_ratio: int,
        modality_num: int,
    ) -> None:
        super().__init__()
        if out_features != expand_ratio * arch.hidden_size * modality_num:
            raise ValueError(
                "adaln out_features mismatch: "
                f"{out_features} != {expand_ratio}*{arch.hidden_size}*{modality_num}"
            )
        self.expand_ratio = expand_ratio
        self.modality_num = modality_num
        self.hidden_size = arch.hidden_size
        # Curve checkpoints store both the sampled curve and their reduced
        # AdaLN projections in FP32. Preserve that precision island to match
        # the published pruned implementation; these outputs intentionally do
        # not enter the BF16-only fused modulation kernels.
        params_dtype = _FP32_DTYPE if arch.adaln_curve_grid is not None else _BF16_DTYPE
        self.linear = ColumnParallelLinear(
            arch.time_embed_dim,
            out_features,
            bias=True,
            gather_output=False,
            params_dtype=params_dtype,
            # an online quantization config must not touch that FP32 island
            quant_config=None if arch.adaln_curve_grid is not None else quant_config,
            prefix=f"{prefix}.linear",
        )

    def project_local(self, adaln_input: torch.Tensor) -> torch.Tensor:
        x, _ = self.linear(adaln_input)
        return x

    def split_output(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        m = x.shape[0]
        x = x.view(m * self.modality_num, self.expand_ratio * self.hidden_size)
        return tuple(x.chunk(self.expand_ratio, dim=-1))

    def forward(self, adaln_input: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Project the post-SiLU embedding in its checkpoint-defined dtype."""
        x = self.project_local(adaln_input)
        if get_tp_world_size() > 1:
            x = tensor_model_parallel_all_gather(x)
        return self.split_output(x)


class MiniMaxH3TokenRefinerBlock(nn.Module):
    """Standard pre-norm transformer block without AdaLN or RoPE."""

    def __init__(
        self,
        arch: MiniMaxH3DiTArchConfig,
        quant_config: QuantizationConfig | None,
        *,
        prefix: str,
    ) -> None:
        super().__init__()
        self.norm1 = _norm(arch.hidden_size, eps=arch.norm_eps)
        self.norm2 = _norm(arch.hidden_size, eps=arch.norm_eps)
        # The whole dynamic text-refiner/scatter phase is one BCG break point;
        # do not nest per-attention graph breaks inside it.
        self.attn = MiniMaxH3Attention(
            arch,
            quant_config,
            prefix=f"{prefix}.attn",
            bcg_breakpoint=False,
            cube_sparse_capable=False,
        )
        self.mlp = MiniMaxH3MLP(arch, quant_config, prefix=f"{prefix}.mlp")

    def forward(
        self,
        x: torch.Tensor,
        *,
        cu_seqlens: torch.Tensor,
        cu_seqlens_host: tuple[int, ...] | None = None,
        max_seqlen: int,
    ) -> torch.Tensor:
        x = x + self.attn(
            self.norm1(x),
            rope_cache=None,
            cu_seqlens=cu_seqlens,
            cu_seqlens_host=cu_seqlens_host,
            max_seqlen=max_seqlen,
        )
        x = x + self.mlp(self.norm2(x))
        return x


class MiniMaxH3TokenRefiner(nn.Module):
    def __init__(
        self,
        arch: MiniMaxH3DiTArchConfig,
        quant_config: QuantizationConfig | None,
        *,
        prefix: str,
    ) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(
            [
                MiniMaxH3TokenRefinerBlock(
                    arch,
                    quant_config,
                    prefix=f"{prefix}.blocks.{index}",
                )
                for index in range(arch.token_refiner_num_layers)
            ]
        )
        self.final_norm = _norm(arch.hidden_size, eps=arch.final_norm_eps)

    def forward(
        self,
        x: torch.Tensor,
        *,
        cu_seqlens: torch.Tensor,
        cu_seqlens_host: tuple[int, ...] | None = None,
        max_seqlen: int,
    ) -> torch.Tensor:
        for block in self.blocks:
            x = block(
                x,
                cu_seqlens=cu_seqlens,
                cu_seqlens_host=cu_seqlens_host,
                max_seqlen=max_seqlen,
            )
        return self.final_norm(x)


class MiniMaxH3DiTBlock(nn.Module):
    def __init__(
        self,
        arch: MiniMaxH3DiTArchConfig,
        quant_config: QuantizationConfig | None,
        *,
        prefix: str,
        use_adaln_cache: bool = False,
        layer_index: int = 0,
    ) -> None:
        super().__init__()
        self.layer_index = layer_index
        self.norm1 = _norm(arch.hidden_size, eps=arch.norm_eps)
        self.norm2 = _norm(arch.hidden_size, eps=arch.norm_eps)
        MINIMAX_H3_NORM_MODULATE.mark(self)
        self.attn = MiniMaxH3Attention(
            arch,
            quant_config,
            prefix=f"{prefix}.attn",
        )
        self.mlp = MiniMaxH3MLP(arch, quant_config, prefix=f"{prefix}.mlp")
        self.adaln_proj = (
            None
            if use_adaln_cache
            else MiniMaxH3AdalnProj(
                arch,
                arch.adaln_out_features,
                quant_config,
                prefix=f"{prefix}.adaln_proj",
                expand_ratio=6,
                modality_num=MINIMAX_H3_ADALN_MODALITY_NUM,
            )
        )
        self.preserve_input_for_cache_dit = False

    def forward(
        self,
        x: torch.Tensor,
        *,
        adaln_input: torch.Tensor,
        combined_indices: torch.Tensor,
        rope_cache: tuple[torch.Tensor, torch.Tensor],
        cu_seqlens: torch.Tensor,
        cu_seqlens_host: tuple[int, ...] | None = None,
        max_seqlen: int,
        subblock_sparse_query_block_mask: torch.Tensor | None = None,
        ulysses_active: bool = False,
        ring_active: bool = False,
        adaln_params: tuple[torch.Tensor, ...] | None = None,
        block_adaln_params: tuple[tuple[torch.Tensor, ...], ...] | None = None,
        combined_runs: tuple[tuple[int, int, int], ...] | None = None,
        pre_msa_hidden: torch.Tensor | None = None,
        next_norm1: RMSNorm | nn.RMSNorm | None = None,
        next_msa_adaln: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """x: [T, H]; adaln_input: [M, t_dim]; combined_indices: [T]
        (= inverse_indices * modality_num + token_tags.clamp(min=0)).

        Each block computes AdaLN parameters once, then applies
        norm1 -> scale/shift -> attention -> gated residual, followed by
        norm2 -> scale/shift -> MLP -> gated residual.
        """
        if adaln_params is None and block_adaln_params is not None:
            # Cache-DiT forwards the same kwargs to every wrapped block.
            # Select by the original layer index, not the outer stack index.
            adaln_params = block_adaln_params[self.layer_index]
        if adaln_params is None:
            if self.adaln_proj is None:
                raise ValueError("MiniMax H3 AdaLN cache parameters are required")
            adaln_params = self.adaln_proj(adaln_input)
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = adaln_params
        # Cache-DiT retains the inputs to its Fn and Mn block ranges. Only the
        # first gated residual writes to that tensor; the second one operates on
        # a block-local buffer.
        residual = x
        h_prequant = None
        if _accepts_mxfp8_input(self.attn.qkv_proj):
            h = self.norm1(x)
            if can_use_mxfp8_swizzled(h):
                # the bf16 modulated rows stay in h for the VDN branch projections
                h, h_fp8, h_scales = indexed_scale_shift_mxfp8_(
                    h, shift_msa, scale_msa, combined_indices, keep_bf16=True
                )
                h_prequant = (h_fp8, h_scales)
            else:
                h = _modulate_scale_shift(
                    h,
                    shift_msa,
                    scale_msa,
                    combined_indices,
                    dtype=_BF16_DTYPE,
                    runs=combined_runs,
                )
        elif pre_msa_hidden is not None:
            h = pre_msa_hidden
        else:
            h = _modulate_rmsnorm_scale_shift(
                x,
                self.norm1,
                shift_msa,
                scale_msa,
                combined_indices,
                dtype=_BF16_DTYPE,
                fused=MINIMAX_H3_NORM_MODULATE.is_enabled(self),
                runs=combined_runs,
            )
        peer = self._takes_peer_partials(x)
        h = self.attn(
            h,
            x_prequant=h_prequant,
            rope_cache=rope_cache,
            cu_seqlens=cu_seqlens,
            cu_seqlens_host=cu_seqlens_host,
            max_seqlen=max_seqlen,
            subblock_sparse_query_block_mask=subblock_sparse_query_block_mask,
            ulysses_active=ulysses_active,
            ring_active=ring_active,
            project_out=not peer,
        )
        if peer:
            # two-rank TP: the gate kernels add both ranks' out_proj partial
            # sums as they load them instead of reading an all-reduced tensor
            h = row_parallel_deferred(self.attn.out_proj, h, residual)
        if self._fuses_gate_norm2(
            residual, gate_msa, h, shift_mlp, scale_mlp, combined_indices
        ):
            # the gated residual and norm2 in one pass, at the same roundings
            h = indexed_gate_rmsnorm_scale_shift_(
                residual,
                gate_msa,
                h,
                self.norm2.weight,
                shift_mlp,
                scale_mlp,
                combined_indices,
                self.norm2.eps,
            )
            if (
                current_platform.is_rocm()
                and not peer
                and next_norm1 is not None
                and next_msa_adaln is not None
                and next_norm1.weight is not None
                and getattr(next_norm1, "eps", None) is not None
            ):
                mlp_out = self.mlp(h)
                if can_use_indexed_gate_rmsnorm_scale_shift(
                    residual,
                    gate_mlp,
                    mlp_out,
                    next_norm1.weight,
                    next_msa_adaln[0],
                    next_msa_adaln[1],
                    combined_indices,
                ):
                    next_h = indexed_gate_rmsnorm_scale_shift_(
                        residual,
                        gate_mlp,
                        mlp_out,
                        next_norm1.weight,
                        next_msa_adaln[0],
                        next_msa_adaln[1],
                        combined_indices,
                        next_norm1.eps,
                    )
                    return residual, next_h
                return _modulate_gate(
                    residual, gate_mlp, mlp_out, combined_indices, dtype=_BF16_DTYPE
                )
            return self._mlp_gated_residual(
                residual, gate_mlp, h, combined_indices, peer
            )
        if not isinstance(h, PartialSum) and self._uses_npu_fused_gate_norm2(
            residual, gate_msa, h, shift_mlp, scale_mlp, combined_indices
        ):
            # Delegate gated residual + RMSNorm + indexed modulation to MindIE-SD
            # (defaults to norm_in_fp32=False, norm_out_fp32=True, matching CUDA
            # #50391). When unavailable or unsupported on the active SoC, fall
            # through to the unfused BF16 path below rather than CANN add_rms_norm.
            fused_gate_norm2 = try_mindiesd_indexed_gate_rms_norm_scale_shift(
                residual,
                gate_msa,
                h,
                self.norm2.weight,
                shift_mlp,
                scale_mlp,
                combined_indices,
                float(self.norm2.variance_epsilon),
            )
            if fused_gate_norm2 is not None:
                residual, h = fused_gate_norm2
                mlp_out = self.mlp(h)
                if (
                    next_norm1 is not None
                    and next_msa_adaln is not None
                    and next_norm1.weight is not None
                    and can_use_mindiesd_indexed_gate_rms_norm_scale_shift(
                        residual,
                        gate_mlp,
                        mlp_out,
                        next_norm1.weight,
                        next_msa_adaln[0],
                        next_msa_adaln[1],
                        combined_indices,
                    )
                ):
                    fused_next = try_mindiesd_indexed_gate_rms_norm_scale_shift(
                        residual,
                        gate_mlp,
                        mlp_out,
                        next_norm1.weight,
                        next_msa_adaln[0],
                        next_msa_adaln[1],
                        combined_indices,
                        float(next_norm1.variance_epsilon),
                    )
                    if fused_next is not None:
                        return fused_next
                gate_run_kwargs = (
                    {"runs": combined_runs} if combined_runs is not None else {}
                )
                return _modulate_gate(
                    residual,
                    gate_mlp,
                    mlp_out,
                    combined_indices,
                    dtype=_BF16_DTYPE,
                    **gate_run_kwargs,
                )
        gate_run_kwargs = {"runs": combined_runs} if combined_runs is not None else {}
        x = _modulate_gate(
            residual,
            gate_msa,
            h,
            combined_indices,
            dtype=_BF16_DTYPE,
            allow_inplace=not self.preserve_input_for_cache_dit,
            **gate_run_kwargs,
        )

        residual = x
        if _accepts_mxfp8_input(self.mlp.fc1):
            h = self.norm2(x)
            if can_use_mxfp8_swizzled(h):
                _, h_fp8, h_scales = indexed_scale_shift_mxfp8_(
                    h, shift_mlp, scale_mlp, combined_indices, keep_bf16=False
                )
                h = self.mlp((h_fp8, h_scales))
            else:
                h = _modulate_scale_shift(
                    h,
                    shift_mlp,
                    scale_mlp,
                    combined_indices,
                    dtype=_BF16_DTYPE,
                    runs=combined_runs,
                )
                h = self.mlp(h)
        else:
            h = _modulate_rmsnorm_scale_shift(
                x,
                self.norm2,
                shift_mlp,
                scale_mlp,
                combined_indices,
                dtype=_BF16_DTYPE,
                fused=MINIMAX_H3_NORM_MODULATE.is_enabled(self),
                runs=combined_runs,
            )
            # `residual` is block-local here (see above), so this stays
            # in-place even while Cache-DiT is attached.
            return self._mlp_gated_residual(
                residual, gate_mlp, h, combined_indices, peer, **gate_run_kwargs
            )
        return _modulate_gate(
            residual,
            gate_mlp,
            h,
            combined_indices,
            dtype=_BF16_DTYPE,
            **gate_run_kwargs,
        )

    def _takes_peer_partials(self, x: torch.Tensor) -> bool:
        """Whether out_proj and fc2 may hand their two-rank TP partial sums to
        the gate kernels (``row_parallel_deferred`` makes the per-call
        decision)."""
        return (
            x.is_cuda
            and x.dtype == _BF16_DTYPE
            and self.attn.hybrid is None
            and defers_reduce(self.attn.out_proj)
            and defers_reduce(self.mlp.fc2)
        )

    def _mlp_gated_residual(
        self,
        residual: torch.Tensor,
        gate: torch.Tensor,
        h: torch.Tensor,
        indices: torch.Tensor,
        peer: bool,
        *,
        runs: tuple[tuple[int, int, int], ...] | None = None,
    ) -> torch.Tensor:
        """``residual`` updated in place with ``gate[indices] * mlp(h)``."""
        if peer:
            out = row_parallel_deferred(self.mlp.fc2, self.mlp.fc2_input(h), residual)
        else:
            out = self.mlp(h)
        gate_run_kwargs = {"runs": runs} if runs is not None else {}
        return _modulate_gate(
            residual, gate, out, indices, dtype=_BF16_DTYPE, **gate_run_kwargs
        )

    def _fuses_gate_norm2(
        self,
        x: torch.Tensor,
        gate: torch.Tensor,
        other: torch.Tensor | PartialSum,
        shift: torch.Tensor,
        scale: torch.Tensor,
        indices: torch.Tensor,
    ) -> bool:
        """Whether the attention's gated residual (in place) and the fused
        norm2 modulation run as one kernel."""
        # The fused kernel is CUDA-only; NPU's RMSNorm also exposes eps as
        # variance_epsilon, so reading self.norm2.eps would fail there.
        return (
            not current_platform.is_npu()
            and not self.preserve_input_for_cache_dit
            and not _accepts_mxfp8_input(self.mlp.fc1)
            and MINIMAX_H3_NORM_MODULATE.is_enabled(self)
            and self.norm2.weight is not None
            and self.norm2.eps is not None
            and can_use_indexed_gate_rmsnorm_scale_shift(
                x, gate, other, self.norm2.weight, shift, scale, indices
            )
        )

    def _uses_npu_fused_gate_norm2(
        self,
        residual: torch.Tensor,
        gate: torch.Tensor,
        branch: torch.Tensor,
        shift: torch.Tensor,
        scale: torch.Tensor,
        indices: torch.Tensor,
    ) -> bool:
        """Whether attention's gated residual + norm2 runs via MindIE-SD."""
        return (
            residual.device.type == "npu"
            and not torch.is_grad_enabled()
            and not self.preserve_input_for_cache_dit
            and not _accepts_mxfp8_input(self.mlp.fc1)
            and MINIMAX_H3_NORM_MODULATE.is_enabled(self)
            and self.norm2.weight is not None
            and can_use_mindiesd_indexed_gate_rms_norm_scale_shift(
                residual, gate, branch, self.norm2.weight, shift, scale, indices
            )
        )


def _fp32_param_names_in_model_order(arch: MiniMaxH3DiTArchConfig) -> list[str]:
    """The fp32 parameters in model order; audio-free checkpoints omit audio ones."""
    return [
        name
        for name in _MINIMAX_H3_FP32_PARAM_NAMES_IN_MODEL_ORDER
        if arch.audio_enabled or name.rsplit(".", 1)[0] not in _MINIMAX_H3_AUDIO_MODULES
    ]


class MiniMaxH3FinalLayer(nn.Module):
    def __init__(
        self,
        arch: MiniMaxH3DiTArchConfig,
        quant_config: QuantizationConfig | None,
        *,
        prefix: str,
        use_adaln_cache: bool = False,
    ) -> None:
        super().__init__()
        video_patch_dim = (
            arch.latents_dim
            * arch.patch_size[0]
            * arch.patch_size[1]
            * arch.patch_size[2]
        )
        self.norm = _norm(arch.hidden_size, eps=arch.final_norm_eps)
        self.adaln_proj = (
            None
            if use_adaln_cache
            else MiniMaxH3AdalnProj(
                arch,
                arch.final_adaln_out_features,
                quant_config,
                prefix=f"{prefix}.adaln_proj",
                expand_ratio=2,
                modality_num=1,
            )
        )
        self.video_out = ColumnParallelLinear(
            arch.hidden_size,
            video_patch_dim,
            bias=True,
            gather_output=False,
            params_dtype=_FP32_DTYPE,
            quant_config=None,
            prefix=f"{prefix}.video_out",
        )
        # An audio-free checkpoint has no audio head; `_project` returns
        # zero-width audio rows.
        self.audio_out = (
            ColumnParallelLinear(
                arch.hidden_size,
                arch.audio_latents_dim,
                bias=True,
                gather_output=False,
                params_dtype=_FP32_DTYPE,
                quant_config=None,
                prefix=f"{prefix}.audio_out",
            )
            if arch.audio_enabled
            else None
        )
        # Parallel Decoding Distillation heads, one per denoise step, loaded by
        # `load_pdd_fused_heads`. None on every ordinary run.
        self._pdd_heads: dict[str, torch.Tensor] | None = None
        # (name, device, dtype) -> that head's stacked (weight, bias), uploaded once
        self._pdd_device_heads: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}

    def load_pdd_fused_heads(self, path: str) -> None:
        """Swap the output heads for a per-step stack (PDD).

        PDD replicates the final linear layer once per time interval and lets one
        backbone evaluation advance a whole block of them; the per-block heads
        fuse into one because H3's euler-eta0 step is linear in the predicted
        velocity. `tools/fuse_minimax_h3_pdd_heads.py` does that fusion offline,
        leaving one head per denoise step. An audio-free model takes only
        ``video_out.{weight,bias}``.
        """
        from safetensors import safe_open

        with safe_open(path, "pt") as f:
            heads = {k: f.get_tensor(k) for k in f.keys()}
        names = ("video_out",) if self.audio_out is None else ("video_out", "audio_out")
        expected = {
            f"{name}.{suffix}" for name in names for suffix in ("weight", "bias")
        }
        if set(heads) != expected:
            raise ValueError(
                f"MiniMax-H3 PDD heads must hold exactly {sorted(expected)}, "
                f"got {sorted(heads)}"
            )
        steps = heads["video_out.weight"].shape[0]
        for name in names:
            projection = getattr(self, name)
            for suffix, shape in (
                ("weight", (steps, projection.output_size, projection.input_size)),
                ("bias", (steps, projection.output_size)),
            ):
                key = f"{name}.{suffix}"
                if steps == 0 or heads[key].shape != shape:
                    raise ValueError(f"MiniMax-H3 PDD {key} must have shape {shape}")
                width = projection.output_size_per_partition
                heads[key] = heads[key].narrow(1, projection.tp_rank * width, width)
        self._pdd_heads = heads
        self._pdd_device_heads = {}
        logger.info("MiniMax-H3 PDD: %d fused output heads loaded from %s", steps, path)

    def _new_pdd_output(self, h: torch.Tensor, name: str) -> torch.Tensor:
        out_features = self._pdd_heads[f"{name}.weight"].shape[1]
        return h.new_empty((*h.shape[:-1], out_features))

    # The PDD head follows the live denoising step in forward context.
    @eager_on_graph(output_factory=_new_pdd_output, pass_output=True)
    def _pdd_project(
        self, h: torch.Tensor, name: str, out: torch.Tensor | None = None
    ) -> torch.Tensor:
        heads = self._pdd_heads
        step = int(get_forward_context().current_timestep)
        stack = heads[f"{name}.weight"]
        if not 0 <= step < stack.shape[0]:
            raise ValueError(
                f"MiniMax-H3 PDD has {stack.shape[0]} fused heads but the loop is at "
                f"step {step}; run with --num-inference-steps {stack.shape[0]} "
                "(num_inference_steps counts denoise transitions)."
            )
        key = (name, h.device, h.dtype)
        if key not in self._pdd_device_heads:
            self._pdd_device_heads[key] = (
                stack.to(device=h.device, dtype=h.dtype),
                heads[f"{name}.bias"].to(device=h.device, dtype=h.dtype),
            )
        weight, bias = self._pdd_device_heads[key]
        result = torch.nn.functional.linear(h, weight[step], bias[step])
        if out is None:
            return result
        out.copy_(result)
        return out

    def _project(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self._pdd_heads is not None:
            video = self._pdd_project(h, "video_out")
        else:
            video, _ = self.video_out(h)
        if self.audio_out is None:
            return video, h.new_empty((h.shape[0], 0))
        if self._pdd_heads is not None:
            return video, self._pdd_project(h, "audio_out")
        audio, _ = self.audio_out(h)
        return video, audio

    def forward(
        self,
        x: torch.Tensor,
        *,
        adaln_input: torch.Tensor,
        inverse_indices: torch.Tensor,
        adaln_params: tuple[torch.Tensor, ...] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Project all rows into TP-local video/audio output shards.

        Apply single-modality shift/scale AdaLN to the final normalized
        activations, cast to fp32, then apply both output heads to all rows.
        The model gathers output columns only after selecting live media rows,
        preserving the GEMM shape while reducing collective payload.
        """
        if adaln_params is None:
            if self.adaln_proj is None:
                raise ValueError("MiniMax H3 AdaLN cache parameters are required")
            adaln_params = self.adaln_proj(adaln_input)
        shift, scale = adaln_params
        if x.device.type == "mps":
            video = audio = None
            for start in range(0, x.shape[0], _MPS_MLP_TOKEN_CHUNK_SIZE):
                stop = min(start + _MPS_MLP_TOKEN_CHUNK_SIZE, x.shape[0])
                h = _modulate_rmsnorm_scale_shift(
                    x[start:stop],
                    self.norm,
                    shift,
                    scale,
                    inverse_indices[start:stop],
                    dtype=_BF16_DTYPE,
                ).to(_FP32_DTYPE)
                video_chunk, audio_chunk = self._project(h)
                if video is None:
                    video = torch.empty(
                        (x.shape[0], video_chunk.shape[-1]),
                        dtype=video_chunk.dtype,
                        device=x.device,
                    )
                    audio = torch.empty(
                        (x.shape[0], audio_chunk.shape[-1]),
                        dtype=audio_chunk.dtype,
                        device=x.device,
                    )
                video[start:stop].copy_(video_chunk)
                audio[start:stop].copy_(audio_chunk)
                del h, video_chunk, audio_chunk
                torch.mps.synchronize()
                torch.mps.empty_cache()
            assert video is not None and audio is not None
            return video, audio
        h = _modulate_rmsnorm_scale_shift(
            x, self.norm, shift, scale, inverse_indices, dtype=_BF16_DTYPE
        )
        # Preserve full precision through both final output projections.
        h = h.to(_FP32_DTYPE)
        return self._project(h)


def _reject_adaln_lora(names: list[str]) -> None:
    """Reject LoRA names touching adaln_proj; callers gate on cache mode.

    Cache modes prune the adaln_proj modules, so these deltas have nothing to
    attach to: they would be dropped without a trace while the rebuild keeps
    reading base weights from the checkpoint.
    """
    adaln_names = sorted(name for name in names if "adaln_proj" in name)
    if not adaln_names:
        return
    raise ValueError(
        "MiniMax H3 AdaLN cache modes (--minimax-h3-adaln-online / "
        "--minimax-h3-adaln-cache-path) cannot apply LoRA deltas on "
        f"adaln_proj ({len(adaln_names)} name(s), e.g. {adaln_names[0]!r}); "
        "serve this adapter with resident AdaLN weights"
    )


def _sp_gather_modality_logits(
    local_logits: torch.Tensor,
    pos: torch.Tensor,
    plan: dict | None,
    *,
    sp_group,
    sp_ws: int,
    sp_rank: int,
    seq_len: int,
) -> torch.Tensor:
    """Gather only the valid rows of one modality across SP ranks, restoring
    exact ``pos`` order with bitwise parity to full-sequence all_gather +
    index_select."""
    width = local_logits.shape[-1]
    device = local_logits.device
    if plan is None:
        # Fallback for direct callers that did not precompute a host layout.
        gathered = sp_group.all_gather(local_logits, dim=0)
        return gathered.index_select(0, pos.to(device))

    total = plan["total"]
    if total == 0:
        return local_logits.new_empty((0, width))

    single_owner = plan["single_owner"]
    if single_owner is not None:
        if sp_rank == single_owner:
            sl = plan["my_local_slice"]
            if sl is not None:
                out = local_logits[sl[0] : sl[1]].contiguous()
            else:
                out = local_logits.index_select(0, plan["my_local_idx"]).contiguous()
        else:
            out = torch.empty((total, width), dtype=local_logits.dtype, device=device)
        dist.broadcast(
            out, src=sp_group.ranks[single_owner], group=sp_group.device_group
        )
        if not plan["is_identity_order"]:
            restored = torch.empty_like(out)
            restored.index_copy_(0, plan["out_order"], out)
            return restored
        return out

    if not plan.get("pack_before_gather", True):
        gathered = sp_group.all_gather(local_logits, dim=0)
        g_slice = plan["global_slice"]
        if g_slice is not None:
            return gathered[g_slice[0] : g_slice[1]]
        return gathered.index_select(0, pos.to(device))

    # Pack only valid rows on this rank into a uniform padded send buffer,
    # all-gather across SP ranks, then strip padding and restore exact order.
    max_rows = plan["max_rows"]
    my_count = plan["my_count"]
    sl = plan["my_local_slice"]
    if my_count == max_rows and sl is not None:
        send_buf = local_logits[sl[0] : sl[1]].contiguous()
    elif my_count == max_rows:
        send_buf = local_logits.index_select(0, plan["my_local_idx"])
    else:
        send_buf = torch.empty(
            (max_rows, width), dtype=local_logits.dtype, device=device
        )
        if my_count:
            if sl is not None:
                send_buf[:my_count].copy_(local_logits[sl[0] : sl[1]])
            else:
                send_buf[:my_count].copy_(
                    local_logits.index_select(0, plan["my_local_idx"])
                )
    recv_buf = torch.empty(
        (sp_ws * max_rows, width), dtype=local_logits.dtype, device=device
    )
    dist.all_gather_into_tensor(recv_buf, send_buf, group=sp_group.device_group)
    counts = plan["per_rank_counts"]
    parts = [
        recv_buf[r * max_rows : r * max_rows + cnt]
        for r, cnt in enumerate(counts)
        if cnt
    ]
    packed_out = parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)
    if not plan["is_identity_order"]:
        restored = torch.empty_like(packed_out)
        restored.index_copy_(0, plan["out_order"], packed_out)
        return restored
    return packed_out


class MiniMaxH3DiTModel(SpectrumMixin, BaseDiT, LayerwiseOffloadableModuleMixin):
    _aliases = (
        "MiniMaxH3Transformer3DModel",
        "MiniMaxH3PrunedTransformer3DModel",
    )
    _fsdp_shard_conditions = (is_block,)
    # refine_prompt_embeds drives a forward pass outside __call__.
    _fsdp_forward_methods = ("refine_prompt_embeds",)
    # parameters mix fp32 (patch projections, timestep embedder, and output
    # heads) with bf16 blocks; FSDP must gather in each parameter's own dtype
    _fsdp_mixed_dtype_params = True
    mps_stream_non_layer_weights = True
    _compile_conditions = (is_block,)
    param_names_mapping = _ARCH_DEFAULTS.param_names_mapping
    reverse_param_names_mapping = _ARCH_DEFAULTS.reverse_param_names_mapping
    lora_param_names_mapping = _ARCH_DEFAULTS.lora_param_names_mapping

    def prepare_lora_adapter(
        self, adapter: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        """Project released-checkpoint AdaLN LoRAs onto pruned coordinates."""
        _reject_non_lora_delta_tensors(adapter)
        if self._adaln_precomputed:
            _reject_adaln_lora(list(adapter))
        full_width = self.arch.adaln_affine_input_dim
        if full_width is None:
            return adapter

        suffix = ".adaln_proj.linear.lora_A"
        a_keys = sorted(key for key in adapter if key.endswith(suffix))
        if not a_keys:
            return adapter
        widths = {int(adapter[key].shape[-1]) for key in a_keys}
        if widths == {self.arch.time_embed_dim}:
            return adapter
        if widths != {full_width}:
            raise ValueError(
                "MiniMax H3 pruned AdaLN LoRA inputs must be uniformly "
                f"{self.arch.time_embed_dim} or {full_width} wide, got "
                f"{sorted(widths)}."
            )

        basis = self.adaln_basis
        mean = self.adaln_mean
        assert basis is not None and mean is not None
        if isinstance(basis, DTensor):
            basis = basis.full_tensor()
            mean = mean.full_tensor()
        if torch.count_nonzero(basis).item() == 0:
            raise ValueError(
                "MiniMax H3 pruned LoRA projection requires adaln_basis and "
                "adaln_mean from the component checkpoint."
            )

        projected = dict(adapter)
        work_device = adapter[a_keys[0]].device
        work_basis = basis.to(device=work_device, dtype=torch.float64)
        work_mean = mean.to(device=work_device, dtype=torch.float64)
        for a_key in a_keys:
            b_key = a_key[: -len("lora_A")] + "lora_B"
            if b_key not in adapter:
                raise ValueError(f"MiniMax H3 AdaLN LoRA is missing {b_key!r}.")
            a = adapter[a_key]
            b = adapter[b_key]
            a64 = a.to(torch.float64)
            b64 = b.to(device=work_device, dtype=torch.float64)
            # Keep the adapter dtype: the folded linear runs the LoRA delta with
            # the raw activation dtype and rejects a float32 operand.
            projected[a_key] = (a64 @ work_basis.T).to(a.dtype)
            projected[a_key[: -len("lora_A")] + "lora_output_offset"] = (
                b64 @ (a64 @ work_mean)
            ).to(b.dtype)

        logger.info(
            "Projected %d MiniMax H3 AdaLN LoRA modules from width %d to %d",
            len(a_keys),
            full_width,
            self.arch.time_embed_dim,
        )
        return projected

    def prepare_adaln_plans(
        self, step_timesteps: list[torch.Tensor]
    ) -> torch.Tensor | None:
        """Fill the AdaLN cache for this request before denoising starts.

        Returns the per-step slab slots as a device tensor (None without a
        cache); forward consumes one scalar view per step so it never has to
        match timesteps on device. A prebuilt sidecar only resolves slots; the
        rebuild path needs the model's own timestep embedding so a filled plan
        is bit-identical to what resident adaln_proj weights would have
        produced.
        """
        cache = self.adaln_cache
        if cache is None:
            return None
        if cache.weight_files is not None:
            # Runtime LoRAs or weight mutations advance the global conditioning
            # epoch. Only drop both AdaLN tiers when time_embedder's effective
            # weights or active LoRA state actually changed so alternating
            # attention-only request LoRAs keep GPU and host tiers warm.
            epoch = conditioning_weights_epoch()
            last_epoch = self.__dict__.get("_adaln_conditioning_epoch")
            if last_epoch is None or last_epoch != epoch:
                sig = _time_embedder_signature(getattr(self, "time_embedder", None))
                last_sig = self.__dict__.get("_adaln_time_embedder_sig")
                if last_epoch is not None:
                    local_changed = sig is None or last_sig is None or sig != last_sig
                    if any_active_parallel_rank_flag(local_changed):
                        cache.invalidate()
                self.__dict__["_adaln_conditioning_epoch"] = epoch
                self.__dict__["_adaln_time_embedder_sig"] = sig
        # Keying costs one D2H sync per plan; compute the keys once and share
        # them between build and resolve.
        keys = [_adaln_plan_key(timesteps) for timesteps in step_timesteps]
        if cache.weight_files is not None:

            def embed(timesteps: torch.Tensor) -> torch.Tensor:
                out = nn.functional.silu(self.time_embedder(timesteps))
                # 'match' replicates forward's bf16 cast bit-exactly; 'fp32'
                # keeps the embedding in fp32 for the one-time projection.
                if cache.precision == "match":
                    out = out.to(_BF16_DTYPE)
                return out

            cache.build(step_timesteps, embed=embed, keys=keys)
        return cache.resolve_slots(step_timesteps, keys=keys)

    def validate_lora_layers(self, layer_names: list[str]) -> None:
        if self._adaln_precomputed:
            _reject_adaln_lora(layer_names)

    def _resolve_validated_adaln_weight_files(
        self, cache: MiniMaxH3AdalnCache, *, weights_path: str | None
    ) -> list[str]:
        """Validate ``weights_path`` and return the selected rebuild shards."""
        if cache.weight_files is None:
            raise ValueError(
                "MiniMax H3 was started with a prebuilt AdaLN sidecar "
                "(--minimax-h3-adaln-cache-path), which is built offline from "
                "the startup checkpoint and cannot be regenerated online; "
                "rebuild the sidecar against the new weights and restart, or "
                "serve with --minimax-h3-adaln-online"
            )
        if weights_path is None:
            raise ValueError(
                "MiniMax H3 --minimax-h3-adaln-online rebuilds AdaLN outputs "
                "by streaming adaln_proj from a checkpoint directory, and a "
                "tensor weight update carries no such directory (its "
                "adaln_proj tensors have no resident modules to land in); "
                "use update_weights_from_disk instead"
            )
        files = native_adaln_weight_files(weights_path)
        if not files:
            # The rebuild streams native tensor names; a Diffusers-layout or
            # quantized export would defer a KeyError to the next request.
            raise ValueError(
                "MiniMax H3 --minimax-h3-adaln-online cannot retarget its "
                f"AdaLN rebuild at {weights_path!r} (no native adaln_proj "
                "safetensors there), and rebuilding from the original "
                "checkpoint would serve stale conditioning"
            )
        adaln_err = validate_native_adaln_weights(
            files,
            num_layers=cache.num_layers,
            hidden_size=cache.hidden_size,
            time_embed_dim=cache.time_embed_dim,
        )
        if adaln_err is not None:
            raise ValueError(
                "MiniMax H3 --minimax-h3-adaln-online cannot retarget its "
                f"AdaLN rebuild at {weights_path!r} ({adaln_err}), and "
                "rebuilding from the original checkpoint would serve stale "
                "conditioning"
            )
        return files

    def validate_weight_update_source(self, *, weights_path: str | None) -> None:
        """Reject a weight update the AdaLN cache cannot follow.

        Runs before any weight is written: cached AdaLN outputs are derived
        from adaln_proj, so an update this cache cannot follow would pair new
        transformer weights with the previous checkpoint's conditioning.
        """
        cache = self.adaln_cache
        if cache is None:
            return
        self._resolve_validated_adaln_weight_files(cache, weights_path=weights_path)

    def refresh_weight_derived_caches(self, *, weights_path: str | None) -> None:
        """Drop cached AdaLN plans after a weight swap; retarget the rebuild.

        Cached plans are weight-derived values; keeping them after an update
        silently serves the previous checkpoint's conditioning.
        """
        cache = self.adaln_cache
        if cache is None:
            return
        # validate_weight_update_source ran before the weights were written and
        # rejected every source this cannot follow; anything else is a broken
        # call order rather than a deployment the cache can degrade through.
        cache.weight_files = self._resolve_validated_adaln_weight_files(
            cache, weights_path=weights_path
        )
        cache.invalidate()
        self.__dict__["_adaln_conditioning_epoch"] = conditioning_weights_epoch()
        self.__dict__["_adaln_time_embedder_sig"] = _time_embedder_signature(
            getattr(self, "time_embedder", None)
        )

    def _adaln_memo_params(
        self, adaln_input: torch.Tensor, timestep_bits: tuple[int, ...] | None
    ) -> tuple[tuple[torch.Tensor, ...], ...] | None:
        """Per-block AdaLN parameters memoized by the step's exact timesteps.

        A block's AdaLN projection depends only on the step's unique timesteps
        (the time embedding feeds a fixed weight), and a few-step release
        reuses the same timestep schedule for every request. Each block's
        projection is a weight-bandwidth-bound GEMV (2688 x 96768 BF16 =
        520 MB read per block per step), so serving it from a small memo keyed
        by the timesteps' bit patterns removes it after the first request with
        the same schedule. The memo holds exactly what the same projection
        computed for the same input, so outputs are bit-identical.
        The memo is dropped when an AdaLN weight is rebound and whenever the
        conditioning weights epoch advances: weight updates and LoRA merges
        write in place, and an unmerged LoRA changes the projection without
        touching its weight.
        """
        max_entries = 32
        if (
            timestep_bits is None
            or self.adaln_cache is not None
            or get_tp_world_size() > 1
            or torch.compiler.is_compiling()
            # CUDA only: torch.cuda's capture query is a stub on other builds
            or adaln_input.device.type != "cuda"
            or torch.cuda.is_current_stream_capturing()
            or envs.SGLANG_CACHE_DIT_ENABLED
            or hasattr(self, "_sglang_cache_dit_adapter")
            or is_layerwise_offloaded_module(self)
            or not all(type(block) is MiniMaxH3DiTBlock for block in self.blocks)
            or any(block.adaln_proj is None for block in self.blocks)
        ):
            return None
        weights = [block.adaln_proj.linear.weight for block in self.blocks]
        version = (
            conditioning_weights_epoch(),
            # inference tensors track no version counter
            *(
                (w.data_ptr(), None if w.is_inference() else w._version)
                for w in weights
            ),
        )
        memo = self.__dict__.get("_adaln_memo")
        if memo is None or memo[0] != version:
            memo = (version, {})
            self.__dict__["_adaln_memo"] = memo
        entries = memo[1]
        key = (
            timestep_bits,
            tuple(adaln_input.shape),
            adaln_input.dtype,
            adaln_input.device,
        )
        outputs = entries.pop(key, None)
        if outputs is None:
            outputs = [
                block.adaln_proj.project_local(adaln_input) for block in self.blocks
            ]
            while len(entries) >= max_entries:
                entries.pop(next(iter(entries)))
        entries[key] = outputs
        return tuple(
            block.adaln_proj.split_output(output)
            for block, output in zip(self.blocks, outputs)
        )

    def _can_batch_block_adaln(self) -> bool:
        return (
            self.adaln_cache is None
            and get_tp_world_size() > 1
            and not torch.compiler.is_compiling()
            and not envs.SGLANG_CACHE_DIT_ENABLED
            and not hasattr(self, "_sglang_cache_dit_adapter")
            and not is_layerwise_offloaded_module(self)
            and all(type(block) is MiniMaxH3DiTBlock for block in self.blocks)
        )

    def _validate_tp_config(
        self, *, arch: MiniMaxH3DiTArchConfig, tp_size: int
    ) -> None:
        if tp_size <= 0:
            raise ValueError("TP size must be positive.")
        if arch.num_attention_heads <= 0:
            raise ValueError("num_attention_heads must be positive.")
        if arch.hidden_size <= 0:
            raise ValueError("hidden_size must be positive.")
        if arch.attention_head_dim <= 0:
            raise ValueError("attention_head_dim must be positive.")
        if arch.ffn_hidden_size <= 0:
            raise ValueError("ffn_hidden_size must be positive.")
        for name, value in (
            ("num_attention_heads", arch.num_attention_heads),
            ("hidden_size", arch.hidden_size),
            ("ffn_hidden_size", arch.ffn_hidden_size),
            ("time_embed_hidden_size", arch.time_embed_hidden_size),
            ("adaln_out_features", arch.adaln_out_features),
            ("final_adaln_out_features", arch.final_adaln_out_features),
            ("video_patch_output_dim", arch.latents_dim * math.prod(arch.patch_size)),
            *(
                (("audio_patch_output_dim", arch.audio_latents_dim),)
                if arch.audio_enabled
                else ()
            ),
        ):
            if value % tp_size:
                raise ValueError(
                    f"MiniMax H3 {name}={value} must be divisible by TP size {tp_size}."
                )

    @staticmethod
    def _validate_sequence_parallel_config(
        *,
        arch: MiniMaxH3DiTArchConfig,
        tp_size: int,
        ulysses_size: int,
        ring_size: int,
    ) -> None:
        if ulysses_size <= 0:
            raise ValueError("MiniMax H3 Ulysses size must be positive.")
        if ring_size <= 0:
            raise ValueError("MiniMax H3 ring size must be positive.")
        local_heads = arch.num_attention_heads // tp_size
        if local_heads % ulysses_size:
            raise ValueError(
                f"MiniMax H3 TP-local heads {local_heads} must be divisible by "
                f"Ulysses size {ulysses_size} (total heads="
                f"{arch.num_attention_heads}, TP={tp_size})."
            )
        # ring never shards heads (only rows), so it has no head-divisibility
        # constraint; the packed sequence alignment constant must still
        # divide the *combined* sequence-parallel size, since ring adds an
        # outer row split on top of Ulysses's inner one (see forward()).
        sp_size = ulysses_size * ring_size
        if MINIMAX_H3_PACKED_SEQUENCE_ALIGNMENT % sp_size:
            raise ValueError(
                "MiniMax H3 packed sequence alignment "
                f"{MINIMAX_H3_PACKED_SEQUENCE_ALIGNMENT} must be divisible by "
                f"the combined sequence-parallel size {sp_size} "
                f"(ulysses={ulysses_size} x ring={ring_size}). Choose degrees "
                "whose product divides both the TP-local attention heads and "
                "the packed sequence alignment."
            )

    def __init__(
        self,
        config: MiniMaxH3DiTConfig,
        hf_config: dict[str, Any],
        quant_config: QuantizationConfig | None = None,
        adaln_cache_path: str | None = None,
        adaln_cache_model_variant: str | None = None,
        adaln_weight_files: list[str] | None = None,
        adaln_plan_width: int = MINIMAX_H3_ADALN_MAX_PLAN_WIDTH,
        adaln_max_plans: int = 64,
        adaln_host_cache_bytes: int = 0,
        adaln_precision: str = "match",
    ) -> None:
        super().__init__(config=config, hf_config=hf_config)
        arch = self.config
        if (
            (adaln_cache_path is not None or adaln_weight_files is not None)
            and quant_config is not None
            and not (
                adaln_cache_path is None
                and all(
                    config.get_name() in ("fp8", "mxfp8")
                    and not getattr(config, "is_checkpoint_fp8_serialized", True)
                    for config in quant_sub_configs(quant_config)
                )
            )
        ):
            raise ValueError(
                "MiniMax H3 AdaLN cache requires unquantized weights or online "
                "FP8 with AdaLN rebuilt from native checkpoint weights"
            )
        if arch.adaln_curve_grid is not None and (
            adaln_cache_path is not None or adaln_weight_files is not None
        ):
            raise ValueError(
                "MiniMax H3 pruned curve checkpoints cannot use a separate AdaLN cache"
            )
        self._adaln_precomputed = (
            adaln_cache_path is not None or adaln_weight_files is not None
        )
        self.arch = arch
        if arch.checkpoint_uses_diffusers_layout:
            self.preprocess_loaded_state_dict = _diffusers_h3_checkpoint
        self.hidden_size = arch.hidden_size
        self.num_attention_heads = arch.num_attention_heads
        self.num_channels_latents = arch.latents_dim
        tp_size = get_tp_world_size()
        ulysses_size, _ = get_ulysses_ctx()
        self._validate_tp_config(arch=arch, tp_size=tp_size)
        self._validate_sequence_parallel_config(
            arch=arch,
            tp_size=tp_size,
            ulysses_size=ulysses_size,
            ring_size=get_ring_ctx()[0],
        )

        self.video_patch_proj = ColumnParallelLinear(
            arch.latents_dim
            * arch.patch_size[0]
            * arch.patch_size[1]
            * arch.patch_size[2],
            arch.hidden_size,
            bias=True,
            gather_output=True,
            params_dtype=_FP32_DTYPE,
            quant_config=None,
            prefix="video_patch_proj",
        )
        self.audio_patch_proj = (
            ColumnParallelLinear(
                arch.audio_latents_dim,
                arch.hidden_size,
                bias=True,
                gather_output=True,
                params_dtype=_FP32_DTYPE,
                quant_config=None,
                prefix="audio_patch_proj",
            )
            if arch.audio_enabled
            else None
        )
        self.condition_proj = ColumnParallelLinear(
            arch.text_dim,
            arch.hidden_size,
            bias=True,
            gather_output=True,
            params_dtype=_BF16_DTYPE,
            quant_config=quant_config,
            prefix="condition_proj",
        )
        if arch.adaln_curve_grid is None:
            self.time_embedder = MiniMaxH3TimeEmbedder(
                arch,
                prefix="time_embedder",
            )
            self.register_parameter("adaln_t_table", None)
        else:
            self.time_embedder = None
            self.adaln_t_table = nn.Parameter(
                torch.empty(
                    arch.adaln_curve_grid,
                    arch.time_embed_dim,
                    dtype=_FP32_DTYPE,
                ),
                requires_grad=False,
            )
        if arch.adaln_affine_input_dim is None:
            self.register_parameter("adaln_basis", None)
            self.register_parameter("adaln_mean", None)
        else:
            self.register_parameter(
                "adaln_basis",
                nn.Parameter(
                    torch.empty(
                        arch.time_embed_dim,
                        arch.adaln_affine_input_dim,
                        dtype=_FP32_DTYPE,
                    ),
                    requires_grad=False,
                ),
            )
            self.register_parameter(
                "adaln_mean",
                nn.Parameter(
                    torch.empty(arch.adaln_affine_input_dim, dtype=_FP32_DTYPE),
                    requires_grad=False,
                ),
            )
        self.rope = MiniMaxH3Rope(arch.rope_inv_freq_len)
        self.token_refiner = MiniMaxH3TokenRefiner(
            arch,
            quant_config,
            prefix="token_refiner",
        )
        self.blocks = nn.ModuleList(
            [
                MiniMaxH3DiTBlock(
                    arch,
                    quant_config,
                    prefix=f"blocks.{index}",
                    use_adaln_cache=self._adaln_precomputed,
                    layer_index=index,
                )
                for index in range(arch.num_layers)
            ]
        )
        # Offload the 50-layer DiT stack before token_refiner. Each
        # LayerwiseOffloadManager ends with model.to(device) for leftovers;
        # putting the 2-layer refiner first would copy the full INT8 DiT onto
        # a 24GB card and OOM.
        self.layer_names = ["blocks", "token_refiner.blocks"]
        self.final_layer = MiniMaxH3FinalLayer(
            arch,
            quant_config,
            prefix="final_layer",
            use_adaln_cache=self._adaln_precomputed,
        )
        pdd_heads = envs.SGLANG_DIFFUSION_MINIMAX_H3_PDD_HEADS
        if pdd_heads:
            self.final_layer.load_pdd_fused_heads(pdd_heads)
        self.dwd_norm_out = None
        self.dwd_pixel_refiner = None
        if arch.dwd_head_config is not None:
            self._init_dwd_head(arch)
        self.adaln_cache = (
            MiniMaxH3AdalnCache(
                arch,
                path=adaln_cache_path,
                model_variant=adaln_cache_model_variant,
                weight_files=adaln_weight_files,
                max_plans=adaln_max_plans,
                max_plan_width=adaln_plan_width,
                host_cache_bytes=adaln_host_cache_bytes,
                precision=adaln_precision,
            )
            if self._adaln_precomputed
            else None
        )
        # Component overrides disappear when the loader context exits. Preserve
        # only that selection; process-wide overrides are resolved at first use.
        self._component_attention_backend_override = (
            claim_deferred_component_attn_backend()
        )
        component_context = get_component_attn_backend_context()
        self._required_component_attention_backend = (
            component_context.backend
            if component_context is not None
            and component_context.require_backend_selection
            else None
        )
        self._resolved_attention_backend: AttentionBackendEnum | None = None
        self._mark_missing_params_required()
        self._init_spectrum_state()
        self._h3_spectrum_last_audio: torch.Tensor | None = None
        self._h3_spectrum_last_video: torch.Tensor | None = None

    def set_cache_dit_input_preservation(self, enabled: bool) -> None:
        """Stop the blocks from overwriting the input Cache-DiT holds by reference.

        Cache-DiT snapshots the block-stack input to measure its residuals, so a
        block that rewrites its own input in place makes that residual read as
        zero. Only the first gated residual of a block writes the block input;
        the second one operates on a buffer this block just allocated, so it is
        left on the in-place fused path either way.

        The caller owns the lifecycle. It has to be on before Cache-DiT mounts,
        because mounting replaces `blocks` with a wrapper and the real blocks
        stop being reachable by iterating it.
        """
        for block in self.blocks:
            block.preserve_input_for_cache_dit = enabled

    def _h3_spectrum_requested(self, *, sp_ws: int) -> bool:
        """True when this forward should use Spectrum. Off path stays bit-exact."""
        try:
            forward_batch = get_forward_context().forward_batch
        except AssertionError:
            return False
        if forward_batch is None or not forward_batch.enable_spectrum:
            return False
        if sp_ws > 1:
            raise ValueError(
                "MiniMax-H3 Spectrum requires sequence-parallel size 1 so "
                "target audio/video rows stay on one rank. Disable "
                "--enable-spectrum or run without SP / Ulysses / ring."
            )
        return True

    def _h3_spectrum_record_targets(
        self,
        hidden: torch.Tensor,
        audio_pos: torch.Tensor,
        infer_out_pos: torch.Tensor,
        row_start: int,
        row_stop: int,
    ) -> None:
        audio_start, audio_stop, video_stop = target_audio_video_span(
            audio_pos, infer_out_pos
        )
        sliced = local_target_hidden(
            hidden, audio_start, video_stop, row_start, row_stop
        )
        if sliced is None:
            return
        local, _, _ = sliced
        n_audio = audio_stop - audio_start
        cpu_local = local.detach().to(device="cpu", dtype=local.dtype)
        self._h3_spectrum_last_audio = cpu_local[:n_audio].contiguous()
        self._h3_spectrum_last_video = cpu_local[n_audio:].contiguous()
        self.spectrum_record_features(cpu_local)

    def _h3_spectrum_predict_targets(
        self,
        hidden: torch.Tensor,
        audio_pos: torch.Tensor,
        infer_out_pos: torch.Tensor,
        row_start: int,
        row_stop: int,
    ) -> torch.Tensor:
        audio_start, audio_stop, video_stop = target_audio_video_span(
            audio_pos, infer_out_pos
        )
        sliced = local_target_hidden(
            hidden, audio_start, video_stop, row_start, row_stop
        )
        if sliced is None:
            return hidden
        local, local_start, local_stop = sliced
        predicted = self.spectrum_predict_features(
            local.detach().to(device="cpu", dtype=local.dtype)
        )
        predicted = blend_h3_spectrum_prediction(
            predicted,
            n_audio=audio_stop - audio_start,
            last_audio=self._h3_spectrum_last_audio,
            last_video=self._h3_spectrum_last_video,
        )
        hidden[local_start:local_stop].copy_(
            predicted.to(device=hidden.device, dtype=hidden.dtype)
        )
        return hidden

    def _resolve_attention_backend_once(self) -> None:
        if self._resolved_attention_backend is not None:
            return
        selected_backend = (
            get_global_forced_attn_backend()
            or self._component_attention_backend_override
        )
        if selected_backend is None:
            selected_backend = next(
                (
                    module._selected_attention_backend
                    for module in self.modules()
                    if isinstance(module, MiniMaxH3Attention)
                    and module._selected_attention_backend is not None
                ),
                None,
            )
        backend = get_attn_backend(
            self.arch.attention_head_dim,
            _BF16_DTYPE,
            selected_attention_backend=selected_backend,
            attention_requirements=AttentionRequirements(packed_varlen=True),
        )
        required_backend = self._required_component_attention_backend
        if required_backend is not None and backend.get_enum() != required_backend:
            raise ComponentAttentionBackendNotAppliedError(
                f"MiniMax H3 deferred attention requires {required_backend.name.lower()}, "
                f"but selected {backend.get_enum().name.lower()}"
            )
        for module in self.modules():
            if isinstance(module, MiniMaxH3Attention):
                module._set_attention_backend(backend)
        self._resolved_attention_backend = backend.get_enum()

    def _init_dwd_head(self, arch: MiniMaxH3DiTArchConfig) -> None:
        """The pi-H3 decoder-free pixel head (minimax_h3_dwd.py)."""
        from sglang.multimodal_gen.runtime.models.dits.minimax_h3_dwd import (
            MiniMaxH3DWDNormOut,
            MiniMaxH3DWDPixelRefiner,
        )

        config = arch.dwd_head_config
        refiner = config.get("pixel_refiner") or {}
        if (
            config.get("linear_head", True)
            or refiner.get("type") != "SolH3DWDHead"
            or arch.adaln_curve_grid is None
        ):
            raise ValueError(
                "MiniMax H3 serves only the Sol pixel refiner DWD head without a "
                "linear head on a pruned (AdaLN curve) DiT, got "
                f"dwd_head_config={config!r}"
            )
        if not _dwd_varlen_attention_available():
            raise ValueError(
                "the MiniMax H3 DWD pixel head needs PyTorch's CUDA varlen "
                "attention (torch.nn.attention.varlen), which this platform lacks; "
                "serve a VAE-output variant (e.g. --model-variant 4step-vae) instead"
            )
        # Under TP and SP every rank holds the whole (0.6B) head and decodes
        # the frames from the gathered features.
        self.dwd_norm_out = MiniMaxH3DWDNormOut(
            arch.hidden_size, arch.time_embed_dim, arch.final_norm_eps
        )
        self.dwd_pixel_refiner = MiniMaxH3DWDPixelRefiner(
            arch.hidden_size,
            src_patch_size=tuple(config["pixel_patch_size"]),
            first_frame_period=int(config["first_frame_period"]),
            num_layers=int(refiner.get("num_layers", 8)),
        )

    def decode_dwd_pixels(
        self, features: torch.Tensor, token_grid: tuple[int, int, int]
    ) -> torch.Tensor:
        """ImageNet-normalized frames (1, 3, F, H, W) from the last step's features."""
        if self.dwd_pixel_refiner is None:
            raise ValueError("this MiniMax H3 checkpoint has no DWD pixel head")
        return self.dwd_pixel_refiner(features.unsqueeze(0), token_grid)

    def _mark_missing_params_required(self) -> None:
        for _, param in self.named_parameters():
            # A quant method's create_weights() declares its own policy for scales
            # it can synthesize (weight-only NVFP4 has no input_scale and marks it
            # "ones"); claiming only undeclared params keeps that intact.
            if getattr(param, "missing_param_init", None) is None:
                param.missing_param_init = "error"

    def post_load_weights(self) -> None:
        fp32_param_names = _fp32_param_names_in_model_order(self.arch)
        if self.adaln_t_table is not None:
            fp32_param_names = [
                name
                for name in fp32_param_names
                if not name.startswith("time_embedder.")
            ]
            fp32_param_names.append("adaln_t_table")
            if self.adaln_basis is not None:
                fp32_param_names.extend(("adaln_basis", "adaln_mean"))
        for name in fp32_param_names:
            param = self.get_parameter(name)
            if param.dtype != _FP32_DTYPE:
                raise ValueError(
                    f"{name} must stay fp32 after load, got {param.dtype}."
                )
        if self.adaln_t_table is not None:
            for name, param in self.named_parameters():
                if ".adaln_proj.linear." in name and param.dtype != _FP32_DTYPE:
                    raise ValueError(
                        f"{name} must stay fp32 with curve AdaLN, got {param.dtype}."
                    )
        # assign=True loading may re-register this persistent buffer as a parameter
        rope_inv_freq = self.rope.inv_freq
        if rope_inv_freq.dtype != _FP32_DTYPE:
            raise ValueError(
                f"rope.inv_freq must stay fp32 after load, got {rope_inv_freq.dtype}."
            )
        if self.adaln_cache is not None:
            self.adaln_cache.load(self.video_patch_proj.weight.device)
        if (
            USE_AITER_GFX95
            and not get_global_server_args().has_layerwise_offload_components()
        ):
            sp_ws = max(1, get_global_server_args().sp_degree or 1)
            _fused_groups = {8: (4, 3), 4: (7, 7), 2: (7, 7, 7, 7)}.get(sp_ws)
            if _fused_groups is not None:
                for block in self.blocks:
                    if isinstance(block, MiniMaxH3DiTBlock):
                        block.attn.prepare_rocm_fused_mha_weights(sp_ws, _fused_groups)

    def _time_embedding(self, timesteps: torch.Tensor) -> torch.Tensor:
        if self.adaln_t_table is None:
            assert self.time_embedder is not None
            return self.time_embedder(timesteps)

        grid = self.adaln_t_table.shape[0]
        position = timesteps.to(_FP32_DTYPE).clamp(0, 1) * (grid - 1)
        lower = position.floor().clamp(max=grid - 2).to(torch.long)
        fraction = (position - lower).unsqueeze(-1)
        lower_value = self.adaln_t_table.index_select(0, lower)
        upper_value = self.adaln_t_table.index_select(0, lower + 1)
        return torch.lerp(lower_value, upper_value, fraction)

    @staticmethod
    def _pos_ids(pos_info: Any, key: str) -> torch.Tensor:
        if isinstance(pos_info, dict):
            ids = pos_info.get("position_ids")
        else:
            ids = getattr(pos_info, "position_ids", None)
        if ids is None:
            raise ValueError(f"{key}.position_ids is required")
        return ids.view(-1).to(torch.long)

    @staticmethod
    def _psp_field(psp: Any, key: str, field: str) -> Any:
        if isinstance(psp, dict):
            value = psp.get(field)
        else:
            value = getattr(psp, field, None)
        if value is None:
            raise ValueError(f"{key}.{field} is required")
        return value

    @staticmethod
    def _psp_optional_field(psp: Any, field: str) -> Any:
        if isinstance(psp, dict):
            return psp.get(field)
        return getattr(psp, field, None)

    def refine_prompt_embeds(
        self,
        prompt_embeds: torch.Tensor,
        refiner_cu_seqlens: torch.Tensor,
        *,
        device: torch.device,
        text_len: int | None = None,
    ) -> torch.Tensor:
        """Project and refine request-static text conditioning once."""
        self.materialize_mps_non_layer_weights(
            "condition_proj", "token_refiner.final_norm"
        )
        if text_len is None:
            # Compatibility for direct padded calls that only provide device boundaries.
            text_len = int(refiner_cu_seqlens[1])
            refiner_cu_seqlens = torch.cat(
                (refiner_cu_seqlens[:2], refiner_cu_seqlens[1:2])
            )
        if not 0 < text_len <= prompt_embeds.shape[0]:
            raise ValueError(
                f"invalid live prompt length {text_len} for {prompt_embeds.shape[0]} rows"
            )
        text_rows = prompt_embeds[:text_len].to(device=device, dtype=_BF16_DTYPE)
        text_embed, _ = self.condition_proj(text_rows)
        refined = self.token_refiner(
            text_embed,
            cu_seqlens=refiner_cu_seqlens,
            cu_seqlens_host=(0, text_len, text_len),
            max_seqlen=text_len,
        )
        self.release_mps_non_layer_weights("condition_proj", "token_refiner.final_norm")
        return refined

    def supports_graph_device_varlen(self) -> bool:
        # The embedding and PDD head remain eager breaks. Only independent
        # self-attention can be folded into the intervening graph segment.
        if hasattr(self, "_resolve_attention_backend_once"):
            self._resolve_attention_backend_once()
        for block in self.blocks:
            attn = block.attn
            if (
                not isinstance(attn, MiniMaxH3Attention)
                or attn.to_gate_compress is not None
            ):
                return False
            _minimax_h3_bind_attention_backend(attn, _BF16_DTYPE)
            if not _supports_device_varlen_graph(attn._attention_impl):
                return False
        return True

    def build_rope_cache(
        self,
        img_position_ids: torch.Tensor,
        *,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Build request-static RoPE inputs for this rank's row shard.

        Same 2D row split as forward(): ring first (outer, contiguous
        ring_chunk_len slice), Ulysses second (inner slice within that
        chunk) -- see forward()'s row_start derivation for the identity
        this must stay in sync with.
        """
        self.materialize_mps_non_layer_weights("rope")
        if img_position_ids.dim() != 3 or img_position_ids.shape[0] != 1:
            raise ValueError(
                "img_position_ids must be [1, S, 3], got "
                f"{list(img_position_ids.shape)}"
            )
        seq_len = int(img_position_ids.shape[1])
        ulysses_ws, ulysses_rank = get_ulysses_ctx()
        ring_ws, ring_rank = get_ring_ctx()
        sp_ws = ulysses_ws * ring_ws
        if seq_len % sp_ws:
            raise ValueError(
                f"packed seq_len {seq_len} not divisible by the combined "
                f"sequence-parallel world size {sp_ws} "
                f"(ulysses={ulysses_ws} x ring={ring_ws})"
            )
        local_seq_len = seq_len // sp_ws
        ring_chunk_len = local_seq_len * ulysses_ws
        row_start = ring_rank * ring_chunk_len + ulysses_rank * local_seq_len
        rope_freqs = self.rope(
            img_position_ids[:, row_start : row_start + local_seq_len]
        ).to(device)
        result = (
            _rope_cos_sin_cache(rope_freqs, dtype=_BF16_DTYPE),
            torch.arange(
                local_seq_len,
                device=device,
                dtype=torch.long,
            ),
        )
        self.release_mps_non_layer_weights("rope")
        return result

    def _new_embedding_outputs(
        self, *, unique_timesteps, row_start, row_stop, device, **kwargs
    ):
        return (
            torch.empty(
                (row_stop - row_start, self.hidden_size),
                device=device,
                dtype=_BF16_DTYPE,
            ),
            torch.empty(
                (unique_timesteps.numel(), self.arch.time_embed_dim),
                device=device,
                dtype=_FP32_DTYPE,
            ),
        )

    @eager_on_graph(output_factory=_new_embedding_outputs, pass_output=True)
    def _embed(
        self,
        *,
        x: torch.Tensor,
        audio_x: torch.Tensor,
        text_embeddings_selected: torch.Tensor,
        unique_timesteps: torch.Tensor,
        img_pos: torch.Tensor,
        audio_pos: torch.Tensor,
        text_pos: torch.Tensor,
        refiner_cu_seqlens: torch.Tensor,
        refiner_max_seqlen: int,
        use_live_text_len: bool = False,
        refiner_text_len: int | None = None,
        row_start: int,
        row_stop: int,
        device: torch.device,
        refined_prompt_embeds_length: int | torch.Tensor | None = None,
        local_embedding_layout: dict[str, torch.Tensor | int] | None = None,
        out: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Build embeddings for one contiguous block-stack row shard.

        Returns embeddings [S_local, H] bf16 and t_emb [M, t_dim] fp32.
        During BCG capture/replay, embeddings are filled directly in the pool.
        """
        # The embedding break keeps the live GEMM extent even when the graph's
        # prompt and position buffers are padded to a request bucket.
        if use_live_text_len:
            from sglang.multimodal_gen.runtime.breakable_cuda_graph.model_padders.minimax_h3 import (
                live_packed_prompt,
            )

            branch = live_packed_prompt.get()
            if branch is None:
                raise RuntimeError("H3 packed replay requires the live request branch")
            text_len = branch.text_len
        elif refined_prompt_embeds_length is not None:
            text_len = int(refined_prompt_embeds_length)
        elif refiner_text_len is not None:
            text_len = refiner_text_len
        else:
            # Direct callers that have neither refined rows nor host bounds.
            text_len = int(refiner_cu_seqlens[1])
        if text_len <= 0 or text_len > int(text_embeddings_selected.shape[0]):
            raise ValueError(
                "refiner cu_seqlens live text length must be in "
                f"[1, {int(text_embeddings_selected.shape[0])}], got {text_len}"
            )
        text_pos = text_pos[:text_len]
        if refined_prompt_embeds_length is not None:
            text_embed = text_embeddings_selected[:text_len].to(
                device=device, dtype=_BF16_DTYPE
            )
            if int(text_embed.shape[-1]) != self.hidden_size:
                raise ValueError(
                    "refined prompt embeddings must have hidden width "
                    f"{self.hidden_size}, got {int(text_embed.shape[-1])}"
                )
        else:
            if not use_live_text_len:
                refiner_cu_seqlens = torch.cat(
                    (refiner_cu_seqlens[:2], refiner_cu_seqlens[1:2])
                )
            text_embed = self.refine_prompt_embeds(
                text_embeddings_selected,
                refiner_cu_seqlens,
                device=device,
                text_len=text_len,
            )

        local_seq_len = row_stop - row_start
        embeddings = (
            torch.empty(
                (local_seq_len, self.hidden_size), device=device, dtype=_BF16_DTYPE
            )
            if out is None
            else out[0]
        )
        trusted_layout = local_embedding_layout is not None
        if trusted_layout:
            used_len = text_len + int(img_pos.numel()) + int(audio_pos.numel())
            local_live_rows = min(max(used_len - row_start, 0), local_seq_len)
            if local_live_rows < local_seq_len:
                embeddings[local_live_rows:].zero_()
        else:
            # Direct model callers do not provide the serving-time partition
            # contract. Preserve their historical zero-fill/add semantics for
            # sparse or overlapping row maps.
            embeddings.zero_()

        if local_embedding_layout is None:
            text_source_ids = torch.nonzero(
                (text_pos >= row_start) & (text_pos < row_stop),
                as_tuple=False,
            ).view(-1)
            text_row_ids = text_pos.index_select(0, text_source_ids) - row_start
            img_global_ids = img_pos.index_select(
                0,
                torch.nonzero(
                    (img_pos >= row_start) & (img_pos < row_stop),
                    as_tuple=False,
                ).view(-1),
            )
            img_row_ids = img_global_ids - row_start
            audio_global_ids = audio_pos.index_select(
                0,
                torch.nonzero(
                    (audio_pos >= row_start) & (audio_pos < row_stop),
                    as_tuple=False,
                ).view(-1),
            )
            audio_row_ids = audio_global_ids - row_start
        else:
            text_source_start = int(local_embedding_layout["text_source_start"])
            text_source_stop = int(local_embedding_layout["text_source_stop"])
            img_global_ids = local_embedding_layout["img_global_ids"]
            img_row_ids = local_embedding_layout["img_row_ids"]
            audio_global_ids = local_embedding_layout["audio_global_ids"]
            audio_row_ids = local_embedding_layout["audio_row_ids"]

        write_rows = embeddings.index_copy_ if trusted_layout else embeddings.index_add_
        if trusted_layout:
            text_rows = text_source_stop - text_source_start
            if text_rows:
                embeddings[:text_rows].copy_(
                    text_embed[text_source_start:text_source_stop]
                )
        elif text_row_ids.numel():
            write_rows(
                0,
                text_row_ids,
                text_embed.index_select(0, text_source_ids).to(_BF16_DTYPE),
            )

        # latent embedders stay fp32; only rows owned by this SP rank are
        # projected, then cast during scattering into the bf16 sequence
        if img_row_ids.numel():
            x_rows = (
                x.view(-1, x.shape[-1]).index_select(0, img_global_ids).to(_FP32_DTYPE)
            )
            video_embed, _ = self.video_patch_proj(x_rows)
            write_rows(
                0,
                img_row_ids,
                video_embed.to(_BF16_DTYPE),
            )

        if audio_row_ids.numel():
            audio_rows = (
                audio_x.view(-1, audio_x.shape[-1])
                .index_select(0, audio_global_ids)
                .to(_FP32_DTYPE)
            )
            audio_embed, _ = self.audio_patch_proj(audio_rows)
            write_rows(
                0,
                audio_row_ids,
                audio_embed.to(_BF16_DTYPE),
            )

        return embeddings, self._time_embedding(unique_timesteps)

    def forward(self, **kwargs: Any) -> tuple[torch.Tensor, torch.Tensor]:
        """Packed inference forward.

        Keyword names follow the checkpoint's serving contract.
        Returns `(video_logits, audio_logits)` from rows selected by
        `img_pos_for_infer_output_info` and `audio_pos_info`, with condition
        rows zeroed by update masks.
        """
        # Strict keyword contract: refuse any kwarg forward does not consume.
        unexpected = sorted(set(kwargs) - _FORWARD_SUPPORTED_KWARGS)
        if unexpected:
            raise TypeError(
                "MiniMaxH3DiTModel.forward received unexpected kwargs: "
                f"{unexpected}; supported kwargs: "
                f"{sorted(_FORWARD_SUPPORTED_KWARGS)}"
            )

        x = _required_kwarg(kwargs, "x")
        audio_x = _required_kwarg(kwargs, "audio_x")
        img_position_ids = _required_kwarg(kwargs, "img_position_ids")
        unique_timesteps = _required_kwarg(kwargs, "unique_timesteps")
        inverse_indices = (
            _required_kwarg(kwargs, "inverse_indices").view(-1).to(torch.long)
        )
        update_mask = _required_kwarg(kwargs, "update_mask")
        subblock_sparse_query_block_mask = kwargs.get(
            "subblock_sparse_query_block_mask"
        )
        block_token_tags = kwargs.get("block_token_tags")
        token_tags = kwargs.get("token_tags")
        if block_token_tags is None:
            token_tags = _required_kwarg(kwargs, "token_tags").view(-1).to(torch.long)
        else:
            block_token_tags = block_token_tags.view(-1).to(torch.long)
            token_tags = None
        skip_mask_out_condition = bool(kwargs.get("skip_mask_out_condition", False))

        text_selected = _required_kwarg(kwargs, "prompt_embeds")

        img_pos = self._pos_ids(_required_kwarg(kwargs, "img_pos_info"), "img_pos_info")
        audio_pos = self._pos_ids(
            _required_kwarg(kwargs, "audio_pos_info"), "audio_pos_info"
        )
        if not self.arch.audio_enabled and audio_pos.numel():
            raise ValueError(
                "this MiniMax H3 checkpoint is audio-free (audio_enabled: false) "
                f"but the request packs {audio_pos.numel()} audio rows"
            )
        text_pos = self._pos_ids(
            _required_kwarg(kwargs, "text_pos_info"),
            "text_pos_info",
        )
        infer_out_pos = self._pos_ids(
            _required_kwarg(kwargs, "img_pos_for_infer_output_info"),
            "img_pos_for_infer_output_info",
        )

        psp = _required_kwarg(kwargs, "packed_seq_params")
        cu_seqlens = self._psp_field(psp, "packed_seq_params", "cu_seqlens_q").to(
            torch.int32
        )
        raw_cu_seqlens_host = self._psp_optional_field(psp, "cu_seqlens_q_host")
        if self._psp_optional_field(psp, "bcg_live_bounds"):
            cu_seqlens_host = ()
        else:
            cu_seqlens_host = tuple(
                int(value)
                for value in (
                    cu_seqlens.tolist()
                    if raw_cu_seqlens_host is None
                    else raw_cu_seqlens_host
                )
            )
        # max_seqlen_q is set to cu_seqlens[1] (`used`, the real/non-padding
        # row count) by construction -- already a plain host int here, so
        # ring can reuse it as real_seq_len below with no new device sync.
        max_seqlen = int(self._psp_field(psp, "packed_seq_params", "max_seqlen_q"))
        refiner_psp = _required_kwarg(kwargs, "refiner_packed_seq_params")
        refiner_cu = self._psp_field(
            refiner_psp, "refiner_packed_seq_params", "cu_seqlens_q"
        ).to(torch.int32)
        refiner_bounds = self._psp_optional_field(refiner_psp, "cu_seqlens_q_host")
        refiner_max = int(
            self._psp_field(refiner_psp, "refiner_packed_seq_params", "max_seqlen_q")
        )

        if x.dim() != 3 or x.shape[0] != 1:
            raise ValueError(f"x must be [1, S, C], got {list(x.shape)}")
        seq_len = int(x.shape[1])
        if token_tags is not None and token_tags.shape[0] != seq_len:
            raise ValueError(
                "token_tags must cover the full packed sequence "
                f"({seq_len}), got {token_tags.shape[0]}."
            )
        if inverse_indices.shape[0] != seq_len:
            raise ValueError(
                f"inverse_indices must be [{seq_len}], got {list(inverse_indices.shape)}"
            )
        device = x.device
        if subblock_sparse_query_block_mask is not None and not isinstance(
            subblock_sparse_query_block_mask, torch.Tensor
        ):
            raise ValueError("subblock_sparse_query_block_mask must be a tensor")
        self._resolve_attention_backend_once()

        # Row split is 2D: ring first (an outer, contiguous ring_chunk_len
        # slice of the packed sequence), Ulysses second (an inner slice
        # within this rank's ring chunk). Only Ulysses shards heads inside
        # attention -- ring instead ring-rotates each rank's local KV chunk
        # and online-softmax merges partial outputs (see
        # _minimax_h3_attention_core_impl), so it has no head constraint.
        ulysses_ws, ulysses_rank = get_ulysses_ctx()
        ring_ws, ring_rank = get_ring_ctx()
        sp_ws = ulysses_ws * ring_ws
        local_seq_len = seq_len
        if sp_ws > 1:
            if seq_len % sp_ws:
                raise ValueError(
                    f"packed seq_len {seq_len} not divisible by the combined "
                    f"sequence-parallel world size {sp_ws} "
                    f"(ulysses={ulysses_ws} x ring={ring_ws})"
                )
            local_heads = self.num_attention_heads // get_tp_world_size()
            if local_heads % ulysses_ws:
                raise ValueError(
                    f"TP-local heads {local_heads} not divisible by Ulysses "
                    f"world size {ulysses_ws} (total heads="
                    f"{self.num_attention_heads}, TP={get_tp_world_size()})"
                )
            local_seq_len = seq_len // sp_ws
        ring_chunk_len = local_seq_len * ulysses_ws
        row_start = ring_rank * ring_chunk_len + ulysses_rank * local_seq_len
        row_stop = row_start + local_seq_len

        # RoPE and latent projections are row-local before Ulysses exchanges
        # sequence for heads inside attention. Serving normally prepares the
        # request-static cache once; direct model callers use this fallback.
        rope_cache = kwargs.get("rope_cache")
        if rope_cache is None:
            self.materialize_mps_non_layer_weights("rope")
            rope_freqs = self.rope(img_position_ids[:, row_start:row_stop]).to(device)
            rope_cache = (
                _rope_cos_sin_cache(rope_freqs, dtype=_BF16_DTYPE),
                torch.arange(
                    local_seq_len,
                    device=device,
                    dtype=torch.long,
                ),
            )
            self.release_mps_non_layer_weights("rope")
        embed_weight_prefixes = _MPS_EMBED_WEIGHT_PREFIXES
        if not self.arch.audio_enabled:
            embed_weight_prefixes = tuple(
                p for p in embed_weight_prefixes if p != "audio_patch_proj"
            )
        self.materialize_mps_non_layer_weights(*embed_weight_prefixes)
        img_pos = img_pos.to(device)
        audio_pos = audio_pos.to(device)
        text_pos = text_pos.to(device)

        decoder_input, t_emb = self._embed(
            x=x,
            audio_x=audio_x,
            text_embeddings_selected=text_selected,
            unique_timesteps=unique_timesteps.view(-1).to(device),
            img_pos=img_pos,
            audio_pos=audio_pos,
            text_pos=text_pos,
            refiner_cu_seqlens=refiner_cu.to(device),
            refiner_max_seqlen=refiner_max,
            use_live_text_len=bool(self._psp_optional_field(psp, "bcg_live_bounds")),
            refiner_text_len=refiner_bounds[1] if refiner_bounds is not None else None,
            row_start=row_start,
            row_stop=row_stop,
            device=device,
            refined_prompt_embeds_length=kwargs.get("refined_prompt_embeds_length"),
            local_embedding_layout=kwargs.get("local_embedding_layout"),
        )
        self.release_mps_non_layer_weights(*embed_weight_prefixes)
        # request-step AdaLN input shared by all blocks
        adaln_input = (
            t_emb
            if self.adaln_t_table is not None
            else nn.functional.silu(t_emb).to(_BF16_DTYPE)
        )
        inverse_indices = inverse_indices.to(device)
        block_inverse = inverse_indices[row_start:row_stop]
        if block_token_tags is None:
            assert token_tags is not None
            token_tags = token_tags.to(device)
            block_token_tags = token_tags[row_start:row_stop].clamp(min=0)
        else:
            block_token_tags = block_token_tags.to(device)
            if block_token_tags.shape[0] != local_seq_len:
                raise ValueError(
                    "block_token_tags must cover the rank-local packed sequence "
                    f"({local_seq_len}), got {block_token_tags.shape[0]}."
                )
        block_combined = kwargs.get("block_combined_indices")
        block_combined_runs = kwargs.get("block_combined_runs")
        if block_combined is None:
            block_combined = torch.add(
                block_token_tags,
                block_inverse,
                alpha=MINIMAX_H3_ADALN_MODALITY_NUM,
            )
            block_combined_runs = None

        hidden = decoder_input
        cu_seqlens = cu_seqlens.to(device)
        spectrum_on = self._h3_spectrum_requested(sp_ws=sp_ws)
        run_transformer_blocks = self.begin_spectrum_step() if spectrum_on else True
        if spectrum_on:
            try:
                timestep = get_forward_context().current_timestep
            except AssertionError:
                timestep = None
            if timestep == 0:
                self._h3_spectrum_last_audio = None
                self._h3_spectrum_last_video = None
        block_adaln_params = None
        adaln_cache_plan_index = None
        # Skip-step forecasts still run embed + final_layer. Do not touch
        # per-block AdaLN or the 50-layer stack — that is what lets Spectrum
        # coexist with DiT layerwise offload.
        if run_transformer_blocks:
            if self.adaln_cache is not None:
                # prepare_adaln_plans resolved the slot on the host; the device
                # lookup remains for callers that drive forward() directly.
                adaln_cache_plan_index = kwargs.get("adaln_cache_slot")
                if adaln_cache_plan_index is None:
                    adaln_cache_plan_index = self.adaln_cache.lookup(
                        unique_timesteps.view(-1).to(device)
                    )
                block_adaln_params = self.adaln_cache.block_all(
                    cache_plan_index=adaln_cache_plan_index,
                    num_timesteps=adaln_input.shape[0],
                )
            elif (
                memo := self._adaln_memo_params(
                    adaln_input, kwargs.get("adaln_timestep_bits")
                )
            ) is not None:
                block_adaln_params = memo
            elif self._can_batch_block_adaln():
                local_adaln = torch.stack(
                    [
                        block.adaln_proj.project_local(adaln_input)
                        for block in self.blocks
                    ]
                )
                gathered_adaln = tensor_model_parallel_all_gather(local_adaln)
                block_adaln_params = tuple(
                    block.adaln_proj.split_output(output)
                    for block, output in zip(self.blocks, gathered_adaln)
                )
            # With sequence parallelism, shard rows across the group for the
            # block stack. Attention trades sequence for heads internally
            # (Ulysses) and/or ring-rotates KV across ring ranks; everything
            # else, including the final layer, is row-local. Only the narrow
            # video/audio logits are gathered after the final layer.
            fuse_cross_block_norm1 = (
                not torch.is_grad_enabled()
                and not spectrum_on
                and not is_layerwise_offloaded_module(self)
                and (
                    (
                        current_platform.is_npu()
                        and get_mindiesd_modulate_op(
                            "indexed_gate_rms_norm_scale_shift"
                        )
                        is not None
                    )
                    or (
                        current_platform.is_rocm()
                        and hidden.is_cuda
                        and block_adaln_params is not None
                        and len(self.blocks) > 1
                        and MINIMAX_H3_NORM_MODULATE.is_enabled(self.blocks[0])
                        and not self.blocks[0]._takes_peer_partials(hidden)
                    )
                )
                and len(self.blocks) > 1
                and all(
                    isinstance(b, MiniMaxH3DiTBlock)
                    and not b.preserve_input_for_cache_dit
                    for b in self.blocks
                )
            )
            pre_msa_hidden: torch.Tensor | None = None
            num_blocks = len(self.blocks)
            for block_idx, block in enumerate(self.blocks):
                next_block = (
                    self.blocks[block_idx + 1]
                    if fuse_cross_block_norm1 and block_idx + 1 < num_blocks
                    else None
                )
                has_next = next_block is not None and not _accepts_mxfp8_input(
                    next_block.attn.qkv_proj
                )
                next_norm1 = next_block.norm1 if has_next else None
                next_msa_adaln = (
                    (
                        block_adaln_params[next_block.layer_index][0],
                        block_adaln_params[next_block.layer_index][1],
                    )
                    if has_next and block_adaln_params is not None
                    else None
                )
                block_out = block(
                    hidden,
                    adaln_input=adaln_input,
                    combined_indices=block_combined,
                    rope_cache=rope_cache,
                    cu_seqlens=cu_seqlens,
                    cu_seqlens_host=cu_seqlens_host,
                    max_seqlen=max_seqlen,
                    subblock_sparse_query_block_mask=subblock_sparse_query_block_mask,
                    ulysses_active=ulysses_ws > 1,
                    ring_active=ring_ws > 1,
                    block_adaln_params=block_adaln_params,
                    combined_runs=block_combined_runs,
                    pre_msa_hidden=pre_msa_hidden,
                    next_norm1=next_norm1,
                    next_msa_adaln=next_msa_adaln,
                )
                if isinstance(block_out, tuple):
                    hidden, pre_msa_hidden = block_out
                else:
                    hidden = block_out
                    pre_msa_hidden = None
            if spectrum_on:
                self._h3_spectrum_record_targets(
                    hidden, audio_pos, infer_out_pos, row_start, row_stop
                )
        elif spectrum_on:
            hidden = self._h3_spectrum_predict_targets(
                hidden, audio_pos, infer_out_pos, row_start, row_stop
            )
        if self.adaln_cache is not None and adaln_cache_plan_index is None:
            adaln_cache_plan_index = kwargs.get("adaln_cache_slot")
            if adaln_cache_plan_index is None:
                adaln_cache_plan_index = self.adaln_cache.lookup(
                    unique_timesteps.view(-1).to(device)
                )
        self.materialize_mps_non_layer_weights("final_layer")
        video_logits, audio_logits = self.final_layer(
            hidden,
            adaln_input=adaln_input,
            inverse_indices=block_inverse,
            adaln_params=(
                None
                if adaln_cache_plan_index is None
                else self.adaln_cache.final(
                    adaln_cache_plan_index,
                    adaln_input.shape[0],
                )
            ),
        )
        self.release_mps_non_layer_weights("final_layer")
        dwd_features = None
        if kwargs.get("return_dwd_features"):
            if self.dwd_norm_out is None:
                raise ValueError("this MiniMax H3 checkpoint has no DWD pixel head")
            # full-width rows under TP; sequence-parallel ranks gather their
            # row shards like the logits below
            dwd_features = self.dwd_norm_out(hidden, adaln_input, block_inverse)
            if sp_ws > 1:
                from sglang.multimodal_gen.runtime.distributed.parallel_state import (
                    get_sp_group,
                )

                dwd_features = get_sp_group().all_gather(dwd_features, dim=0)
            dwd_features = dwd_features.index_select(0, infer_out_pos.to(device))
            if not skip_mask_out_condition:
                # condition rows have no frames to predict
                live = update_mask.view(-1).to(device).bool()
                dwd_features = dwd_features[live]
        # Preserve the full-row output GEMM (and therefore its numerical
        # contract), but transmit only live modality rows across SP ranks and
        # defer TP column gathers until after dead text/padding rows are gone.
        if sp_ws > 1:
            from sglang.multimodal_gen.runtime.distributed.parallel_state import (
                get_sp_group,
            )

            sp_group = get_sp_group()
            sp_rank = ring_rank * ulysses_ws + ulysses_rank
            logits_layout = kwargs.get("local_logits_layout")
            if (
                logits_layout is not None
                and logits_layout.get("seq_len") == seq_len
                and logits_layout.get("world_size") == sp_ws
                and logits_layout.get("rank") == sp_rank
            ):
                video_plan = logits_layout["video"]
                audio_plan = logits_layout["audio"]
            else:
                from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.denoise_loop import (
                    _build_local_logits_layout,
                )

                if (
                    not torch.compiler.is_compiling()
                    and not torch.cuda.is_current_stream_capturing()
                ):
                    built = _build_local_logits_layout(
                        seq_len=seq_len,
                        infer_out_pos=infer_out_pos.detach().cpu(),
                        audio_pos=audio_pos.detach().cpu(),
                        world_size=sp_ws,
                        rank=sp_rank,
                        device=device,
                    )
                    video_plan = built["video"] if built is not None else None
                    audio_plan = built["audio"] if built is not None else None
                else:
                    video_plan = audio_plan = None

            video_logits = _sp_gather_modality_logits(
                video_logits,
                infer_out_pos,
                video_plan,
                sp_group=sp_group,
                sp_ws=sp_ws,
                sp_rank=sp_rank,
                seq_len=seq_len,
            )
            if self.arch.audio_enabled:
                audio_logits = _sp_gather_modality_logits(
                    audio_logits,
                    audio_pos,
                    audio_plan,
                    sp_group=sp_group,
                    sp_ws=sp_ws,
                    sp_rank=sp_rank,
                    seq_len=seq_len,
                )
            else:
                audio_logits = video_logits.new_empty((0, self.arch.audio_latents_dim))
        else:
            video_logits = video_logits.index_select(0, infer_out_pos.to(device))
            if self.arch.audio_enabled:
                audio_logits = audio_logits.index_select(0, audio_pos.to(device))
            else:
                # No audio rows (checked above) and no audio head.
                audio_logits = video_logits.new_empty((0, self.arch.audio_latents_dim))
        if get_tp_world_size() > 1:
            video_logits = tensor_model_parallel_all_gather(video_logits)
            if self.arch.audio_enabled:
                audio_logits = tensor_model_parallel_all_gather(audio_logits)
        if not skip_mask_out_condition:
            update_mask = update_mask.view(-1).to(device)
            if update_mask.shape[0] != video_logits.shape[0]:
                raise ValueError(
                    "update_mask length mismatch: "
                    f"{update_mask.shape[0]} != {video_logits.shape[0]}"
                )
            video_logits = video_logits * update_mask.unsqueeze(-1)
            # Audio has no condition rows in the supported tasks, so its
            # derived update mask is all ones. Honor an explicit mask when
            # provided.
            update_audio_mask = kwargs.get("update_audio_mask")
            if update_audio_mask is not None:
                audio_logits = audio_logits * update_audio_mask.view(-1).unsqueeze(-1)
        if dwd_features is not None:
            return video_logits, audio_logits, dwd_features
        return video_logits, audio_logits


EntryClass = MiniMaxH3DiTModel

__all__ = [
    "MINIMAX_H3_FP32_BUFFER_NAMES",
    "MINIMAX_H3_FP32_PARAM_NAMES",
    "MiniMaxH3DiTModel",
    "_qkv_scale_block_rows",
    "_reorder_grouped_qkv_to_qkv",
]
