# SPDX-License-Identifier: Apache-2.0
"""Hopper SM90 CuTe-DSL persistent WGMMA fusions for FLUX.2 BF16 DiT blocks.

Covers two complementary FLUX.2 BF16 sites on NVIDIA Hopper (SM90) under
``quality="lossless"`` / ``"high"`` via ``QualityGatedFusion`` (unmounted and
100% bit-exact untouched under ``quality="exact"``):

1. Single-stream ``Flux2ParallelSelfAttention`` split projection + SwiGLU +
   zero-copy ``addmm`` output accumulation:
   - Splits ``to_qkv_mlp_proj.weight`` into contiguous zero-copy views
     ``w_qkv = w[:3*D]`` and ``w_mlp = w[3*D:]``.
   - Runs persistent SM90 WGMMA ``quack.gemm_gated(..., activation="swiglu",
     store_preact=False, concat_layout=("B",))`` on ``w_mlp``, computing
     ``F.silu(gate) * up`` directly on the FP32 WGMMA accumulator before a
     single BF16 round and eliminating the full ``[B, S, 2*M_mlp]`` pre-act
     intermediate and standalone SwiGLU launch.
   - Accumulates ``to_out`` via zero-copy strided weight views
     ``F.linear(attn_out, w_out[:, :D], bias)`` followed by in-place
     ``torch.addmm(out, mlp_post, w_out[:, D:].t(), beta=1.0, alpha=1.0, out=out)``,
     eliminating the ``[B, S, D + M_mlp]`` packed input buffer and copy kernel
     while keeping ``attn_out`` contiguous for FlashAttention-3.
2. Double-stream ``Flux2FeedForward`` fused BF16 ``linear_in + SwiGLU`` via
   shape-adaptive persistent SM90 WGMMA schedules (``128x128`` pingpong for
   medium ``1024 <= M < 8192``, ``128x192`` pingpong for small/large ``M``).
"""

from __future__ import annotations

import functools
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from sglang.kernels.arch import current_arch
from sglang.kernels.ops.diffusion.common.platform import platform_key
from sglang.kernels.ops.diffusion.sites.quality_gate import QualityGatedFusion
from sglang.srt.utils.custom_op import register_custom_op

_MIN_M = 256
_MIN_K = 1024
_MIN_MLP_N2 = 2048

# Tracks (device_index, schedule_key) that have already run eagerly so cold
# CuTe-DSL JIT compilation never happens inside an active CUDA graph capture.
_WARMED_KEYS: set[tuple[int, str]] = set()


@functools.lru_cache(maxsize=1)
def _load_quack_sm90():
    """Return ``(gemm_gated, configs_dict)`` or ``None`` if unavailable."""
    try:
        from quack.gemm_config import GemmConfig
        from quack.gemm_interface import gemm_gated
    except Exception:
        return None
    configs = {
        "128x192_pp_c2x1_s8": GemmConfig(
            tile_m=128,
            tile_n=192,
            pingpong=True,
            is_dynamic_persistent=True,
            cluster_m=2,
            cluster_n=1,
            max_swizzle_size=8,
            device_capacity=9,
        ),
        "128x128_pp_c1x1_s8": GemmConfig(
            tile_m=128,
            tile_n=128,
            pingpong=True,
            is_dynamic_persistent=True,
            cluster_m=1,
            cluster_n=1,
            max_swizzle_size=8,
            device_capacity=9,
        ),
    }
    return gemm_gated, configs


def _select_ffn_schedule_key(m: int, n2: int) -> str:
    if 1024 <= m < 8192 and n2 <= 18432:
        return "128x128_pp_c1x1_s8"
    return "128x192_pp_c2x1_s8"


def _select_single_stream_schedule_key(m: int, n2: int) -> str:
    return "128x192_pp_c2x1_s8"


def _warm_key(x: torch.Tensor, schedule_key: str) -> tuple[int, str]:
    dev_idx = 0 if x.device.index is None else int(x.device.index)
    return (dev_idx, schedule_key)


def _flux2_sm90_single_stream_in_fake(
    x: torch.Tensor, weight_in: torch.Tensor, qkv_dim: int
) -> tuple[torch.Tensor, torch.Tensor]:
    mlp_out_dim = (weight_in.shape[0] - qkv_dim) // 2
    return (
        x.new_empty((*x.shape[:-1], qkv_dim)),
        x.new_empty((*x.shape[:-1], mlp_out_dim)),
    )


@register_custom_op(
    op_name="diffusion_flux2_sm90_single_stream_in",
    mutates_args=[],
    fake_impl=_flux2_sm90_single_stream_in_fake,
)
def flux2_sm90_single_stream_in(
    x: torch.Tensor, weight_in: torch.Tensor, qkv_dim: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute ``(qkv, SwiGLU(x @ w_mlp.T))`` for FLUX.2 single-stream on SM90."""
    loaded = _load_quack_sm90()
    if loaded is None:
        raise RuntimeError("quack SM90 FLUX.2 single-stream backend is unavailable")
    gemm_gated, configs = loaded
    x2d = x.reshape(-1, x.shape[-1])
    w_qkv = weight_in[:qkv_dim]
    w_mlp = weight_in[qkv_dim:]
    schedule_key = _select_single_stream_schedule_key(x2d.shape[0], w_mlp.shape[0])
    qkv = F.linear(x2d, w_qkv)
    _, mlp_post = gemm_gated(
        x2d,
        w_mlp.t(),
        activation="swiglu",
        store_preact=False,
        concat_layout=("B",),
        tuned=False,
        config=configs[schedule_key],
    )
    if not torch.cuda.is_current_stream_capturing():
        _WARMED_KEYS.add(_warm_key(x, schedule_key))
    return (
        qkv.view(*x.shape[:-1], qkv_dim),
        mlp_post.view(*x.shape[:-1], w_mlp.shape[0] // 2),
    )


def _flux2_sm90_ffn_swiglu_fake(
    x: torch.Tensor, weight_in: torch.Tensor
) -> torch.Tensor:
    return x.new_empty((*x.shape[:-1], weight_in.shape[0] // 2))


@register_custom_op(
    op_name="diffusion_flux2_sm90_ffn_swiglu",
    mutates_args=[],
    fake_impl=_flux2_sm90_ffn_swiglu_fake,
)
def flux2_sm90_ffn_swiglu(x: torch.Tensor, weight_in: torch.Tensor) -> torch.Tensor:
    """Compute ``SwiGLU(x @ weight_in.T)`` for FLUX.2 double-stream FFN on SM90."""
    loaded = _load_quack_sm90()
    if loaded is None:
        raise RuntimeError("quack SM90 FLUX.2 FFN backend is unavailable")
    gemm_gated, configs = loaded
    x2d = x.reshape(-1, x.shape[-1])
    schedule_key = _select_ffn_schedule_key(x2d.shape[0], weight_in.shape[0])
    _, postact = gemm_gated(
        x2d,
        weight_in.t(),
        activation="swiglu",
        store_preact=False,
        concat_layout=("B",),
        tuned=False,
        config=configs[schedule_key],
    )
    if not torch.cuda.is_current_stream_capturing():
        _WARMED_KEYS.add(_warm_key(x, schedule_key))
    return postact.view(*x.shape[:-1], weight_in.shape[0] // 2)


def flux2_sm90_single_stream_out(
    attn_out: torch.Tensor,
    mlp_post: torch.Tensor,
    weight_out: torch.Tensor,
    bias_out: torch.Tensor | None,
    attn_dim: int,
) -> torch.Tensor:
    """Accumulate ``attn_out @ W_a.T + mlp_post @ W_m.T (+ bias)`` without cat."""
    a2d = attn_out.reshape(-1, attn_dim)
    m2d = mlp_post.reshape(-1, mlp_post.shape[-1])
    out = F.linear(a2d, weight_out[:, :attn_dim], bias_out)
    torch.addmm(out, m2d, weight_out[:, attn_dim:].t(), beta=1.0, alpha=1.0, out=out)
    return out.view(*attn_out.shape[:-1], weight_out.shape[0])


def unwrap_flux2_sm90_linear(linear: Any) -> tuple[Any, bool]:
    """Return ``(base_layer, has_active_unmerged_lora)``."""
    from sglang.multimodal_gen.runtime.layers.lora.linear import BaseLayerWithLoRA

    if isinstance(linear, BaseLayerWithLoRA):
        return linear.base_layer, bool(linear.lora_active)
    return linear, False


def _has_hooks(module: Any) -> bool:
    return bool(
        getattr(module, "_forward_hooks", None)
        or getattr(module, "_forward_pre_hooks", None)
    )


def _is_unquantized(linear: Any) -> bool:
    if getattr(linear, "quant_config", None) is not None:
        return False
    quant_method = getattr(linear, "quant_method", None)
    if quant_method is None:
        return True
    from sglang.multimodal_gen.runtime.layers.linear import UnquantizedLinearMethod

    return isinstance(quant_method, UnquantizedLinearMethod)


def _is_sm90_cuda() -> bool:
    return platform_key() == "cuda" and current_arch().is_sm(9, 0)


def _static_reject_linear(linear: Any, *, allow_bias: bool = False) -> str | None:
    if not _is_sm90_cuda():
        return "not Hopper SM90 CUDA"
    if _load_quack_sm90() is None:
        return "quack SM90 unavailable"
    base, _ = unwrap_flux2_sm90_linear(linear)
    if not _is_unquantized(base):
        return "quantized linear"
    if getattr(base, "tp_size", 1) != 1:
        return "tp_size != 1"
    if getattr(base, "gather_output", False):
        return "gather_output enabled"
    if not allow_bias and getattr(base, "bias", None) is not None:
        return "bias present"
    weight = getattr(base, "weight", None)
    if weight is None:
        return "missing weight"
    if weight.dtype != torch.bfloat16:
        return f"unsupported weight dtype {weight.dtype}"
    if not getattr(weight, "_sglang_layerwise_offloaded", False):
        if weight.dim() != 2 or not weight.is_contiguous():
            return "non-contiguous or non-2D weight"
        n, k = weight.shape
        if n == 0 or (n & 15) != 0 or (k & 15) != 0:
            return f"unaligned weight shape ({n}, {k})"
    return None


def _can_use_linear_dynamic(linear: Any) -> tuple[Any | None, bool]:
    if _has_hooks(linear):
        return None, False
    base, active_lora = unwrap_flux2_sm90_linear(linear)
    if active_lora or _has_hooks(base):
        return None, False
    return base, True


def can_use_flux2_sm90_single_stream(
    to_qkv_mlp_proj: Any,
    to_out: Any,
    x: torch.Tensor,
    qkv_dim: int,
    attn_dim: int,
) -> bool:
    if not _is_sm90_cuda() or _load_quack_sm90() is None:
        return False
    if (
        not x.is_cuda
        or x.dtype != torch.bfloat16
        or not x.is_contiguous()
        or x.dim() < 2
    ):
        return False
    base_in, ok_in = _can_use_linear_dynamic(to_qkv_mlp_proj)
    base_out, ok_out = _can_use_linear_dynamic(to_out)
    if not (ok_in and ok_out) or base_in is None or base_out is None:
        return False
    if _static_reject_linear(base_in, allow_bias=False) is not None:
        return False
    if _static_reject_linear(base_out, allow_bias=True) is not None:
        return False

    w_in = base_in.weight
    w_out = base_out.weight
    if not (w_in.is_cuda and w_out.is_cuda and w_in.device == w_out.device == x.device):
        return False

    m = x.numel() // x.shape[-1]
    k = x.shape[-1]
    mlp_n2 = w_in.shape[0] - qkv_dim
    if (
        m < _MIN_M
        or k < _MIN_K
        or mlp_n2 < _MIN_MLP_N2
        or qkv_dim <= 0
        or attn_dim <= 0
        or k != w_in.shape[1]
        or (k & 15) != 0
        or (qkv_dim & 15) != 0
        or (mlp_n2 & 31) != 0
        or w_out.shape[1] != attn_dim + mlp_n2 // 2
    ):
        return False
    schedule_key = _select_single_stream_schedule_key(m, mlp_n2)
    if (
        torch.cuda.is_current_stream_capturing()
        and _warm_key(x, schedule_key) not in _WARMED_KEYS
    ):
        return False
    return True


def can_use_flux2_sm90_ffn_swiglu(linear_in: Any, x: torch.Tensor) -> bool:
    if not _is_sm90_cuda() or _load_quack_sm90() is None:
        return False
    if (
        not x.is_cuda
        or x.dtype != torch.bfloat16
        or not x.is_contiguous()
        or x.dim() < 2
    ):
        return False
    base_in, ok_in = _can_use_linear_dynamic(linear_in)
    if not ok_in or base_in is None:
        return False
    if _static_reject_linear(base_in, allow_bias=False) is not None:
        return False
    w_in = base_in.weight
    if not (w_in.is_cuda and w_in.device == x.device):
        return False
    m = x.numel() // x.shape[-1]
    k = x.shape[-1]
    n2 = w_in.shape[0]
    if (
        m < _MIN_M
        or k < _MIN_K
        or n2 < _MIN_MLP_N2
        or k != w_in.shape[1]
        or (k & 15) != 0
        or (n2 & 31) != 0
    ):
        return False
    schedule_key = _select_ffn_schedule_key(m, n2)
    if (
        torch.cuda.is_current_stream_capturing()
        and _warm_key(x, schedule_key) not in _WARMED_KEYS
    ):
        return False
    return True


def _site_reject_reason(site: nn.Module) -> str | None:
    attrs = FLUX2_SM90_HOPPER.metadata(site)
    if not isinstance(attrs, tuple):
        attrs = (attrs,)
    for i, attr in enumerate(attrs):
        linear = getattr(site, attr, None)
        if linear is None:
            return f"missing {attr}"
        allow_bias = len(attrs) == 2 and i == 1
        reason = _static_reject_linear(linear, allow_bias=allow_bias)
        if reason is not None:
            return reason
    return None


class _Flux2Sm90HopperFusion(QualityGatedFusion):
    def mark(self, module: nn.Module, metadata: Any = True) -> None:
        if platform_key() in ("npu", "musa"):
            return
        super().mark(module, metadata)


FLUX2_SM90_HOPPER = _Flux2Sm90HopperFusion(
    name="flux2 sm90 hopper",
    marker_attr="_sgl_flux2_sm90_hopper_attrs",
    enabled_attr="_sgl_flux2_sm90_hopper_enabled",
    reject_reason=_site_reject_reason,
)

__all__ = [
    "FLUX2_SM90_HOPPER",
    "can_use_flux2_sm90_ffn_swiglu",
    "can_use_flux2_sm90_single_stream",
    "flux2_sm90_ffn_swiglu",
    "flux2_sm90_single_stream_in",
    "flux2_sm90_single_stream_out",
    "unwrap_flux2_sm90_linear",
]
