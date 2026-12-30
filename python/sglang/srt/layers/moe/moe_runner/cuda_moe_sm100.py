"""SM100-family (SM100 / SM103) CUDA JIT MoE runner helpers.

Self-contained dispatch for SGLang's native Blackwell CUDA MoE kernels (starting
with MXFP4 interleaved decode + prefill; extensible to NVFP4 / MXFP8), with zero
FlashInfer dependency.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.ops.moe import mxfp4_decode_moe, mxfp4_prefill_moe
from sglang.kernels.ops.moe.moe_finalize_fuse_shared import moe_finalize_fuse_shared
from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.srt.utils.log_utils import print_info_once

if TYPE_CHECKING:
    from sglang.srt.layers.moe.moe_runner.flashinfer_trtllm import (
        FlashInferTrtllmDeferredFinalizeOutput,
    )


def _cuda_mxfp4_decode_moe_mismatch(
    layer: torch.nn.Module,
    activation: str,
    intermediate_size: int,
    hidden_size: int,
    with_bias: bool,
    precision: str,
) -> Optional[str]:
    """The first requirement of the CUDA MXFP4 decode MoE kernels that the layer
    misses, or None. `activation` is the one the caller's flashinfer call applies."""
    cfg = layer.moe_runner_config
    if activation == "situ":
        # beta = gemm1_alpha, linear_beta = gemm1_clamp_limit (flashinfer's SiTU)
        if (
            cfg.activation != "situ"
            or cfg.gemm1_alpha is None
            or cfg.gemm1_clamp_limit is None
        ):
            return (
                f"activation {cfg.activation}, SiTU constants "
                f"({cfg.gemm1_alpha}, {cfg.gemm1_clamp_limit})"
            )
    elif (
        cfg.activation != "silu"
        or cfg.swiglu_limit is None
        or cfg.gemm1_alpha is not None
        or cfg.gemm1_beta is not None
    ):
        return f"activation {cfg.activation}, swiglu_limit {cfg.swiglu_limit}"
    if with_bias:
        return "expert bias"
    if precision != "default":
        return f"{precision} activations, not MXFP8"
    if not mxfp4_decode_moe.is_supported_shape(
        layer.num_local_experts, cfg.top_k, hidden_size, intermediate_size
    ):
        return "shape not supported"
    arch = current_arch()
    if not (arch.is_sm(10, 0) or arch.is_sm(10, 3)):
        return "not SM100 / SM103"
    return None


def cuda_mxfp4_decode_moe_supported(
    layer: torch.nn.Module,
    activation: str,
    intermediate_size: int,
    hidden_size: int,
    with_bias: bool,
    precision: str,
) -> bool:
    """Whether this layer runs the CUDA MXFP4 decode MoE kernels
    (SGLANG_USE_CUDA_MXFP4_DECODE_MOE); decided once, after the flashinfer_mxfp4
    weights are prepared."""
    if not envs.SGLANG_USE_CUDA_MXFP4_DECODE_MOE.get():
        return False
    mismatch = _cuda_mxfp4_decode_moe_mismatch(
        layer, activation, intermediate_size, hidden_size, with_bias, precision
    )
    if mismatch is not None:
        print_info_once(f"SGLANG_USE_CUDA_MXFP4_DECODE_MOE: not used ({mismatch})")
    return mismatch is None


def _cuda_mxfp4_prefill_moe_mismatch(
    layer: torch.nn.Module,
    activation: str,
    intermediate_size: int,
    hidden_size: int,
    with_bias: bool,
    precision: str,
) -> Optional[str]:
    """The first requirement of the CUDA MXFP4 prefill MoE kernels that the layer
    misses, or None. Covers TP/EP sharded experts, TP=1/EP=1, and DWDP."""
    cfg = layer.moe_runner_config
    if activation == "situ":
        if (
            cfg.activation != "situ"
            or cfg.gemm1_alpha is None
            or cfg.gemm1_clamp_limit is None
        ):
            return (
                f"activation {cfg.activation}, SiTU constants "
                f"({cfg.gemm1_alpha}, {cfg.gemm1_clamp_limit})"
            )
    elif (
        cfg.activation != "silu"
        or cfg.swiglu_limit is None
        or cfg.gemm1_alpha is not None
        or cfg.gemm1_beta is not None
    ):
        return f"activation {cfg.activation}, swiglu_limit {cfg.swiglu_limit}"
    if with_bias:
        return "expert bias"
    if precision != "default":
        return f"{precision} activations, not MXFP8"
    is_dwdp = (
        get_context().is_config_namespace_published("parallel")
        and get_parallel().dwdp_size > 1
    )
    effective_experts = layer.num_experts if is_dwdp else layer.num_local_experts
    if not mxfp4_prefill_moe.is_supported_shape(
        effective_experts, cfg.top_k, hidden_size, intermediate_size
    ):
        return (
            f"shape ({effective_experts}, {cfg.top_k}, {hidden_size}, "
            f"{intermediate_size}) not supported"
        )
    arch = current_arch()
    if not (arch.is_sm(10, 0) or arch.is_sm(10, 3)):
        return "not SM100 / SM103"
    return None


def cuda_mxfp4_prefill_moe_supported(
    layer: torch.nn.Module,
    activation: str,
    intermediate_size: int,
    hidden_size: int,
    with_bias: bool,
    precision: str,
) -> bool:
    """Whether this layer runs the self-contained CUDA MXFP4 MoE path
    (SGLANG_USE_CUDA_MXFP4_PREFILL_MOE): mxfp4_decode_moe for <= 512 tokens
    (when local experts >= 32) and mxfp4_prefill_moe for all other supported
    shapes up to 65536 tokens, with no FlashInfer dependency."""
    if not envs.SGLANG_USE_CUDA_MXFP4_PREFILL_MOE.get():
        return False
    mismatch = _cuda_mxfp4_prefill_moe_mismatch(
        layer, activation, intermediate_size, hidden_size, with_bias, precision
    )
    if mismatch is not None:
        print_info_once(f"SGLANG_USE_CUDA_MXFP4_PREFILL_MOE: not used ({mismatch})")
    return mismatch is None


def run_cuda_mxfp4_moe(
    x_quant: torch.Tensor,
    x_scale: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: Optional[torch.Tensor],
    w13: torch.Tensor,
    w13_scale: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
    *,
    activation: str,
    activation_constants: tuple[float, ...],
    expert_offset: int,
    out: Optional[torch.Tensor],
) -> Optional[FlashInferTrtllmDeferredFinalizeOutput]:
    """The flashinfer trtllm MXFP4 MoE contract on the CUDA JIT kernels (zero
    FlashInfer dependency). Dispatches ``0`` tokens directly, ``1..512`` tokens
    to ``mxfp4_decode_moe`` when ``mxfp4_decode_moe.is_supported_shape`` holds
    (``>= 32`` local experts), and all other supported shapes (``1..65536``
    tokens) to ``mxfp4_prefill_moe``.
    With ``topk_weights`` None, ``topk_ids`` is ``(id << 16) | bf16(weight)``.
    With ``out``, finalizes into it and returns None; else returns the deferred output."""
    num_tokens = x_quant.shape[0]
    top_k = topk_ids.shape[1]
    if num_tokens == 0:
        if out is not None:
            return None
        from sglang.srt.layers.moe.moe_runner.flashinfer_trtllm import (
            FlashInferTrtllmDeferredFinalizeOutput,
        )

        weights_dtype = torch.bfloat16 if topk_weights is None else topk_weights.dtype
        return FlashInferTrtllmDeferredFinalizeOutput(
            gemm2_out=x_quant.new_empty((0, x_quant.shape[1]), dtype=torch.bfloat16),
            expert_weights=x_quant.new_empty((0, top_k), dtype=weights_dtype),
            expanded_idx_to_permuted_idx=x_quant.new_empty((0,), dtype=torch.int32),
            top_k=top_k,
        )
    packed = topk_weights is None
    use_decode = (
        num_tokens <= mxfp4_decode_moe.MAX_TOKENS
        and mxfp4_decode_moe.is_supported_shape(
            w13.shape[0], top_k, x_quant.shape[1], w13.shape[1] // 2
        )
    )
    op = (
        mxfp4_decode_moe.mxfp4_decode_moe
        if use_decode
        else mxfp4_prefill_moe.mxfp4_prefill_moe
    )
    gemm2_out, expanded_idx, packed_weights = op(
        x_quant,
        # the linear [T, H / 32] E8M0 bytes, whatever dtype the quant produced them in
        x_scale.view(torch.uint8).view(num_tokens, -1),
        topk_ids,
        w13,
        w13_scale,
        w2,
        w2_scale,
        activation=activation,
        activation_constants=activation_constants,
        expert_offset=expert_offset,
        packed=packed,
    )
    weights = packed_weights if packed else topk_weights
    if out is not None:
        moe_finalize_fuse_shared(
            gemm2_out, expanded_idx, weights, None, top_k, enable_pdl=True, out=out
        )
        return None
    from sglang.srt.layers.moe.moe_runner.flashinfer_trtllm import (
        FlashInferTrtllmDeferredFinalizeOutput,
    )

    return FlashInferTrtllmDeferredFinalizeOutput(
        gemm2_out=gemm2_out,
        expert_weights=weights,
        expanded_idx_to_permuted_idx=expanded_idx,
        top_k=top_k,
    )
