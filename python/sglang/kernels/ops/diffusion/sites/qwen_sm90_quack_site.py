# SPDX-License-Identifier: Apache-2.0
"""Hopper SM90 persistent WGMMA CuTe-DSL GEMM+GELU fast path for Qwen-Image.

Accelerates BF16 Qwen-Image DiT on Hopper SM90 (H100/H200) with zero extra VRAM
and zero weight mutation via:
1. ``qwen_sm90_quack_linear_gelu``: fuses ``img_mlp.net[0]`` (``Linear + bias
   + tanh-GELU``) into a Hopper SM90 ping-pong persistent WGMMA CuTe-DSL kernel
   (``128x192``, ``pingpong=True``, ``cluster=(2, 1)``, dynamic persistent),
   outperforming ``cublasLt`` ``_addmm_activation`` by ``1.065x`` on both
   ``1024^2`` and ``1328^2`` under real 60-layer cold-L2 conditions.
2. Paired with cross-block deferred gated residual + ``LayerNormScaleShift``
   fusion and last-block dead text-stream pruning in ``qwen_image.py``.

Gated cleanly under ``quality="lossless"`` / ``"high"`` via
``QWEN_SM90_QUACK_FUSIONS`` (unmounted for ``quality="exact"`` -> 100% SHA256
bit-exact).
"""

from __future__ import annotations

import functools
from typing import Any

import torch
import torch.nn as nn

from sglang.kernels.ops.diffusion.common.platform import platform_key
from sglang.kernels.ops.diffusion.sites.quality_gate import QualityGatedFusion
from sglang.srt.utils.custom_op import register_custom_op

# Track (device_index, kind, has_bias) keys whose CuTe-DSL kernel has already
# compiled eagerly so JIT compilation never fires during active CUDA graph
# capture.
_WARMED_KEYS: set[tuple[int, str, bool]] = set()


def _is_sm90_cuda() -> bool:
    if (
        platform_key() != "cuda"
        or torch.version.hip is not None
        or not torch.cuda.is_available()
    ):
        return False
    return torch.cuda.get_device_capability() == (9, 0)


@functools.lru_cache(maxsize=1)
def _load_quack_sm90():
    """Return ``(gemm_act, gelu_config)`` or ``None``."""
    try:
        from quack.gemm_config import GemmConfig
        from quack.gemm_interface import gemm_act
    except Exception:
        return None
    gelu_config = GemmConfig(
        tile_m=128,
        tile_n=192,
        pingpong=True,
        is_dynamic_persistent=True,
        cluster_m=2,
        cluster_n=1,
        swap_ab=False,
        max_swizzle_size=8,
        device_capacity=9,
    )
    return gemm_act, gelu_config


def _qwen_sm90_quack_linear_gelu_fake(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor
) -> torch.Tensor:
    return x.new_empty((*x.shape[:-1], weight.shape[0]))


@register_custom_op(
    op_name="diffusion_qwen_sm90_quack_linear_gelu",
    mutates_args=[],
    fake_impl=_qwen_sm90_quack_linear_gelu_fake,
)
def qwen_sm90_quack_linear_gelu(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor
) -> torch.Tensor:
    """BF16 ``gelu_tanh(x @ weight.T + bias)`` via Hopper SM90 persistent WGMMA."""
    loaded = _load_quack_sm90()
    assert loaded is not None, "quack SM90 gemm_act unavailable"
    gemm_act, gelu_config = loaded
    m = x.numel() // x.shape[-1]
    k = x.shape[-1]
    n = weight.shape[0]
    x_2d = x.reshape(m, k)
    _, out = gemm_act(
        x_2d,
        weight.t(),
        bias=bias,
        activation="gelu_tanh_approx",
        store_preact=False,
        tuned=False,
        config=gelu_config,
    )
    _WARMED_KEYS.add((x.device.index, "gelu", True))
    return out.view(*x.shape[:-1], n)


def _is_unquantized_linear(linear: Any) -> bool:
    if getattr(linear, "quant_config", None) is not None:
        return False
    quant_method = getattr(linear, "quant_method", None)
    if quant_method is None:
        return True
    from sglang.multimodal_gen.runtime.layers.linear import UnquantizedLinearMethod

    return isinstance(quant_method, UnquantizedLinearMethod)


def _linear_runtime_ok(
    linear: Any,
    x: torch.Tensor,
    *,
    require_bias: bool,
) -> tuple[torch.Tensor, torch.Tensor | None] | None:
    from sglang.multimodal_gen.runtime.layers.lora.linear import BaseLayerWithLoRA

    if getattr(linear, "_forward_hooks", None) or getattr(
        linear, "_forward_pre_hooks", None
    ):
        return None
    if isinstance(linear, BaseLayerWithLoRA):
        if linear.lora_active:
            return None
        linear = linear.base_layer
    if not (
        _is_sm90_cuda()
        and _load_quack_sm90() is not None
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and x.ndim >= 2
        and x.is_contiguous()
        and not (torch.is_grad_enabled() and x.requires_grad)
        and not torch.compiler.is_compiling()
    ):
        return None
    if not _is_unquantized_linear(linear):
        return None
    if getattr(linear, "skip_bias_add", False):
        return None
    if getattr(linear, "tp_size", 1) > 1:
        return None
    weight = getattr(linear, "weight", None)
    if (
        weight is None
        or not weight.is_cuda
        or weight.ndim != 2
        or weight.dtype != torch.bfloat16
        or not weight.is_contiguous()
        or weight.shape[1] != x.shape[-1]
    ):
        return None
    bias = getattr(linear, "bias", None)
    if require_bias and bias is None:
        return None
    if bias is not None and (
        not bias.is_cuda
        or bias.ndim != 1
        or bias.dtype != torch.bfloat16
        or not bias.is_contiguous()
        or bias.shape[0] != weight.shape[0]
    ):
        return None
    return weight, bias


def can_use_qwen_sm90_quack_linear_gelu(linear: Any, x: torch.Tensor) -> bool:
    wb = _linear_runtime_ok(linear, x, require_bias=True)
    if wb is None:
        return False
    weight, _ = wb
    m = x.numel() // x.shape[-1]
    k = x.shape[-1]
    n = weight.shape[0]
    if m < 2048 or k < 3072 or k % 64 != 0 or n < 12288 or n % 128 != 0:
        return False
    key = (x.device.index, "gelu", True)
    if torch.cuda.is_current_stream_capturing() and key not in _WARMED_KEYS:
        return False
    return True


def unwrap_qwen_sm90_linear_params(
    linear: Any,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Return ``(weight, bias)`` from a plain or LoRA-wrapped linear."""
    from sglang.multimodal_gen.runtime.layers.lora.linear import BaseLayerWithLoRA

    if isinstance(linear, BaseLayerWithLoRA):
        linear = linear.base_layer
    return linear.weight, getattr(linear, "bias", None)


def _site_reject_reason(_site: nn.Module) -> str | None:
    if not _is_sm90_cuda():
        return "requires Hopper SM90 CUDA GPU"
    if _load_quack_sm90() is None:
        return "quack-kernels unavailable"
    return None


QWEN_SM90_QUACK_FUSIONS = QualityGatedFusion(
    name="Qwen-Image SM90 QuACK WGMMA and cross-block resnorm fusions",
    marker_attr="_sgl_qwen_sm90_quack_site",
    enabled_attr="_sgl_qwen_sm90_quack_enabled",
    reject_reason=_site_reject_reason,
)

__all__ = [
    "QWEN_SM90_QUACK_FUSIONS",
    "can_use_qwen_sm90_quack_linear_gelu",
    "qwen_sm90_quack_linear_gelu",
    "unwrap_qwen_sm90_linear_params",
]
