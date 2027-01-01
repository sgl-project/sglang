# SPDX-License-Identifier: Apache-2.0
"""Hopper SM90 persistent and cooperative WGMMA CuTe-DSL GEMM fast paths for LTX-2.

Accelerates BF16 LTX-2 video DiT projections on Hopper SM90 (H100/H200) with
zero extra VRAM and zero weight mutation via pinned ``quack`` CuTe-DSL SM90
WGMMA schedules:
1. ``ltx2_sm90_quack_linear_gelu``: fuses ``LTX2FeedForward.proj_in``
   (``Linear + bias + tanh-GELU``, ``4096 -> 16384``) using Hopper SM90
   ping-pong dynamic persistent WGMMA (``128x192``, ``cluster=(2, 1)``),
   outperforming ``cublasLt`` ``_addmm_activation`` by ``1.059x-1.068x``
   COLD-L2 across ``768x512`` and ``1280x768``.
2. ``ltx2_sm90_quack_linear_down``: accelerates ``LTX2FeedForward.proj_out``
   (``16384 -> 4096``) using Hopper SM90 cooperative WGMMA (``256x208``
   ``swap_ab=True`` for ``M >= 20480``; ``256x192`` for ``8192 <= M < 20480``),
   outperforming ``cuBLAS`` by ``1.016x`` (``768x512``) to ``1.071x``
   (``1280x768``).
3. ``ltx2_sm90_quack_linear_proj`` & ``ltx2_sm90_quack_packed_qkv``: accelerate
   large video attention projections (``4096 -> 4096`` at ``M >= 20480``,
   ``1.065x`` via ``256x192`` cooperative WGMMA, and packed ``4096 -> 12288``
   self-attention QKV) while keeping small audio/cross-attention GEMMs on
   ``cuBLAS``.

Gated cleanly under ``quality="lossless"`` / ``"high"`` via
``LTX2_SM90_QUACK_FUSIONS`` (unmounted for ``quality="exact"`` -> 100% SHA256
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
    """Return ``(gemm_act, gemm_fn, configs_dict)`` or ``None``."""
    try:
        from quack.gemm_config import GemmConfig
        from quack.gemm_interface import gemm_act, gemm_tuned
    except Exception:
        return None
    configs = {
        "gelu": GemmConfig(
            tile_m=128,
            tile_n=192,
            pingpong=True,
            is_dynamic_persistent=True,
            cluster_m=2,
            cluster_n=1,
            swap_ab=False,
            max_swizzle_size=8,
            device_capacity=9,
        ),
        "down_large": GemmConfig(
            tile_m=256,
            tile_n=208,
            pingpong=False,
            is_dynamic_persistent=False,
            cluster_m=2,
            cluster_n=1,
            swap_ab=True,
            max_swizzle_size=8,
            device_capacity=9,
        ),
        "down_med": GemmConfig(
            tile_m=256,
            tile_n=192,
            pingpong=False,
            is_dynamic_persistent=False,
            cluster_m=1,
            cluster_n=2,
            swap_ab=False,
            max_swizzle_size=8,
            device_capacity=9,
        ),
        "proj_large": GemmConfig(
            tile_m=256,
            tile_n=192,
            pingpong=False,
            is_dynamic_persistent=False,
            cluster_m=1,
            cluster_n=2,
            swap_ab=False,
            max_swizzle_size=8,
            device_capacity=9,
        ),
        "qkv_large": GemmConfig(
            tile_m=128,
            tile_n=208,
            pingpong=True,
            is_dynamic_persistent=False,
            cluster_m=2,
            cluster_n=1,
            swap_ab=True,
            max_swizzle_size=8,
            device_capacity=9,
        ),
        "qkv_med": GemmConfig(
            tile_m=256,
            tile_n=208,
            pingpong=False,
            is_dynamic_persistent=False,
            cluster_m=1,
            cluster_n=2,
            swap_ab=False,
            max_swizzle_size=8,
            device_capacity=9,
        ),
    }
    return gemm_act, gemm_tuned.fn, configs


def _ltx2_sm90_quack_linear_gelu_fake(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor
) -> torch.Tensor:
    return x.new_empty((*x.shape[:-1], weight.shape[0]))


@register_custom_op(
    op_name="diffusion_ltx2_sm90_quack_linear_gelu",
    mutates_args=[],
    fake_impl=_ltx2_sm90_quack_linear_gelu_fake,
)
def ltx2_sm90_quack_linear_gelu(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor
) -> torch.Tensor:
    """BF16 ``gelu_tanh(x @ weight.T + bias)`` via Hopper SM90 persistent WGMMA."""
    loaded = _load_quack_sm90()
    assert loaded is not None, "quack SM90 gemm_act unavailable"
    gemm_act, _, configs = loaded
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
        config=configs["gelu"],
    )
    _WARMED_KEYS.add((x.device.index, "gelu", True))
    return out.view(*x.shape[:-1], n)


def _ltx2_sm90_quack_gemm_fake(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None, kind: str
) -> torch.Tensor:
    return x.new_empty((*x.shape[:-1], weight.shape[0]))


@register_custom_op(
    op_name="diffusion_ltx2_sm90_quack_gemm",
    mutates_args=[],
    fake_impl=_ltx2_sm90_quack_gemm_fake,
)
def ltx2_sm90_quack_gemm(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    kind: str,
) -> torch.Tensor:
    """BF16 ``x @ weight.T [+ bias]`` via pinned Hopper SM90 WGMMA config."""
    loaded = _load_quack_sm90()
    assert loaded is not None, "quack SM90 gemm unavailable"
    _, gemm_fn, configs = loaded
    cfg = configs[kind]
    m = x.numel() // x.shape[-1]
    k = x.shape[-1]
    n = weight.shape[0]
    x_2d = x.reshape(m, k)
    out = x.new_empty((m, n))
    gemm_fn(x_2d, weight.t(), out, C=None, bias=bias, config=cfg)
    _WARMED_KEYS.add((x.device.index, kind, bias is not None))
    return out.view(*x.shape[:-1], n)


def _is_unquantized_linear(linear: Any) -> bool:
    if getattr(linear, "quant_config", None) is not None:
        return False
    quant_method = getattr(linear, "quant_method", None)
    if quant_method is None:
        return True
    from sglang.multimodal_gen.runtime.layers.linear import UnquantizedLinearMethod

    return isinstance(quant_method, UnquantizedLinearMethod)


def _tensor_runtime_ok(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    *,
    require_bias: bool,
) -> bool:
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
        return False
    if (
        weight is None
        or not weight.is_cuda
        or weight.ndim != 2
        or weight.dtype != torch.bfloat16
        or not weight.is_contiguous()
        or weight.shape[1] != x.shape[-1]
    ):
        return False
    if require_bias and bias is None:
        return False
    if bias is not None and (
        not bias.is_cuda
        or bias.ndim != 1
        or bias.dtype != torch.bfloat16
        or not bias.is_contiguous()
        or bias.shape[0] != weight.shape[0]
    ):
        return False
    return True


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
    if not _is_unquantized_linear(linear):
        return None
    if getattr(linear, "skip_bias_add", False):
        return None
    if getattr(linear, "tp_size", 1) > 1:
        return None
    weight = getattr(linear, "weight", None)
    bias = getattr(linear, "bias", None)
    if not _tensor_runtime_ok(x, weight, bias, require_bias=require_bias):
        return None
    return weight, bias


def _capture_warmed(x: torch.Tensor, kind: str, has_bias: bool) -> bool:
    if not torch.cuda.is_current_stream_capturing():
        return True
    return (x.device.index, kind, has_bias) in _WARMED_KEYS


def can_use_ltx2_sm90_quack_linear_gelu(linear: Any, x: torch.Tensor) -> bool:
    wb = _linear_runtime_ok(linear, x, require_bias=True)
    if wb is None:
        return False
    weight, _ = wb
    m = x.numel() // x.shape[-1]
    k = x.shape[-1]
    n = weight.shape[0]
    if m < 4096 or k < 3072 or k % 64 != 0 or n < 12288 or n % 128 != 0:
        return False
    return _capture_warmed(x, "gelu", True)


def select_ltx2_sm90_quack_down_kind(linear: Any, x: torch.Tensor) -> str | None:
    wb = _linear_runtime_ok(linear, x, require_bias=False)
    if wb is None:
        return None
    weight, bias = wb
    m = x.numel() // x.shape[-1]
    k = x.shape[-1]
    n = weight.shape[0]
    if k < 8192 or k % 128 != 0 or n < 2048 or n % 128 != 0 or m % 256 != 0:
        return None
    if m >= 20480:
        kind = "down_large"
    elif m >= 8192:
        kind = "down_med"
    else:
        return None
    if not _capture_warmed(x, kind, bias is not None):
        return None
    return kind


def select_ltx2_sm90_quack_proj_kind(linear: Any, x: torch.Tensor) -> str | None:
    wb = _linear_runtime_ok(linear, x, require_bias=False)
    if wb is None:
        return None
    weight, bias = wb
    m = x.numel() // x.shape[-1]
    k = x.shape[-1]
    n = weight.shape[0]
    # 256x192 cooperative WGMMA beats cuBLAS on large video projections
    # (M >= 20480, e.g. 1280x768 CFG=2 M=30720 -> 1.065x); smaller M stays on cuBLAS.
    if (
        m < 20480
        or m % 256 != 0
        or k < 2048
        or k % 128 != 0
        or n < 3072
        or n % 128 != 0
    ):
        return None
    kind = "proj_large"
    if not _capture_warmed(x, kind, bias is not None):
        return None
    return kind


def select_ltx2_sm90_quack_packed_qkv_kind(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None
) -> str | None:
    if not _tensor_runtime_ok(x, weight, bias, require_bias=False):
        return None
    m = x.numel() // x.shape[-1]
    k = x.shape[-1]
    n = weight.shape[0]
    if m % 256 != 0 or k < 3072 or k % 128 != 0 or n < 9216 or n % 128 != 0:
        return None
    if m >= 20480:
        kind = "qkv_large"
    elif m >= 8192:
        kind = "qkv_med"
    else:
        return None
    if not _capture_warmed(x, kind, bias is not None):
        return None
    return kind


def unwrap_ltx2_sm90_linear_params(
    linear: Any,
) -> tuple[torch.Tensor, torch.Tensor | None]:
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


LTX2_SM90_QUACK_FUSIONS = QualityGatedFusion(
    name="LTX-2 SM90 QuACK WGMMA video DiT GEMM and GELU fusions",
    marker_attr="_sgl_ltx2_sm90_quack_site",
    enabled_attr="_sgl_ltx2_sm90_quack_enabled",
    reject_reason=_site_reject_reason,
)

__all__ = [
    "LTX2_SM90_QUACK_FUSIONS",
    "can_use_ltx2_sm90_quack_linear_gelu",
    "ltx2_sm90_quack_gemm",
    "ltx2_sm90_quack_linear_gelu",
    "select_ltx2_sm90_quack_down_kind",
    "select_ltx2_sm90_quack_packed_qkv_kind",
    "select_ltx2_sm90_quack_proj_kind",
    "unwrap_ltx2_sm90_linear_params",
]
