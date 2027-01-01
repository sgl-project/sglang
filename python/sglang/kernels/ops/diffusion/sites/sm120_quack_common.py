# SPDX-License-Identifier: Apache-2.0
"""Shared request-scoped mount and guard helpers for SM120 CuTe-DSL diffusion sites.

Lives under ``sites/`` so lazy ``multimodal_gen`` layer inspection stays
confined to the site-policy package.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from sglang.kernels.ops.diffusion.gemm.sm120_quack_common import (
    has_forward_hooks,
    is_sm120_cuda,
    load_sm120_bias_gelu_residual_epilogues,
    load_sm120_gemm_configs,
    sm120_gemm_config,
)
from sglang.kernels.ops.diffusion.sites.quality_gate import (
    LinearQualityGatedFusion,
    QualityGatedFusion,
    is_unquantized_linear,
)

__all__ = [
    "LinearQualityGatedFusion",
    "QualityGatedFusion",
    "base_linear_weight",
    "has_forward_hooks",
    "is_biased_bf16_linear_eligible",
    "is_capture_warmed",
    "is_sm120_cuda",
    "is_tp_safe_linear",
    "is_unquantized_linear",
    "load_sm120_bias_gelu_residual_epilogues",
    "load_sm120_gemm_configs",
    "sm120_gemm_config",
    "unwrap_lora_linear",
]


def unwrap_lora_linear(linear: Any) -> tuple[Any, bool]:
    """Return ``(base_layer, lora_active)`` for a plain linear or LoRA wrapper."""
    from sglang.multimodal_gen.runtime.layers.lora.linear import BaseLayerWithLoRA

    if isinstance(linear, BaseLayerWithLoRA):
        return linear.base_layer, linear.lora_active
    return linear, bool(
        getattr(linear, "lora_active", False) or getattr(linear, "lora_adapters", None)
    )


def base_linear_weight(linear: Any) -> torch.Tensor:
    """Return the underlying weight tensor for a plain linear or LoRA wrapper."""
    base, _ = unwrap_lora_linear(linear)
    return base.weight


def is_tp_safe_linear(base: Any, *, allow_tp_reduce: bool = False) -> bool:
    """Return False when direct weight bypass would skip a multi-rank TP collect/reduce."""
    tp_size = getattr(base, "tp_size", 1)
    if tp_size <= 1:
        return True
    if getattr(base, "gather_output", False):
        return False
    if (
        not allow_tp_reduce
        and getattr(base, "input_is_parallel", False)
        and getattr(base, "reduce_results", True)
    ):
        return False
    return True


def is_capture_warmed(warmed: set[Any], key: Any) -> bool:
    """Reject unwarmed kernel keys during active CUDA stream capture."""
    return not (torch.cuda.is_current_stream_capturing() and key not in warmed)


def is_biased_bf16_linear_eligible(
    linear: Any,
    x: torch.Tensor,
    *,
    backend_ready: bool,
) -> bool:
    """Verify ``linear`` carries plain unquantized BF16 weight+bias with no LoRA/hooks/TP."""
    if (
        torch.compiler.is_compiling()
        or torch.is_grad_enabled()
        or x.requires_grad
        or not x.is_cuda
        or torch.version.hip is not None
        or x.dtype != torch.bfloat16
        or not is_sm120_cuda()
        or not backend_ready
    ):
        return False
    if not isinstance(linear, nn.Module):
        return False
    base, lora_active = unwrap_lora_linear(linear)
    if lora_active:
        return False
    if (
        linear.training
        or base.training
        or getattr(linear, "_compiled_call_impl", None) is not None
        or getattr(base, "_compiled_call_impl", None) is not None
    ):
        return False
    if has_forward_hooks(linear, include_global=True) or (
        base is not linear and has_forward_hooks(base, include_global=True)
    ):
        return False
    if getattr(base, "tp_size", 1) != 1:
        return False
    if not is_unquantized_linear(base):
        return False
    weight = getattr(base, "weight", None)
    bias = getattr(base, "bias", None)
    if (
        not isinstance(weight, torch.Tensor)
        or weight.ndim != 2
        or weight.dtype != torch.bfloat16
        or weight.device != x.device
        or not weight.is_contiguous()
        or weight.requires_grad
    ):
        return False
    if (
        not isinstance(bias, torch.Tensor)
        or bias.ndim != 1
        or bias.shape[0] != weight.shape[0]
        or bias.dtype != torch.bfloat16
        or bias.device != x.device
        or not bias.is_contiguous()
        or bias.requires_grad
    ):
        return False
    if x.ndim < 2 or x.shape[-1] != weight.shape[1]:
        return False
    try:
        x2d = x.reshape(-1, x.shape[-1])
    except RuntimeError:
        return False
    return x2d.is_contiguous()
