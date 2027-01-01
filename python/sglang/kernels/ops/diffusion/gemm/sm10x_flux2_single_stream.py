# SPDX-License-Identifier: Apache-2.0
"""SM100/SM103 split-projection + 2-CTA CuTe-DSL SwiGLU fast path for FLUX.2 single-stream blocks."""

from __future__ import annotations

import logging
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)

# Empirically verified on B200 (SM100) across S in {512..16896}: splitting
# to_qkv_mlp_proj into F.linear(qkv) + 2-CTA quack.gemm_gated(mlp, swiglu) and
# accumulating to_out via F.linear(attn) + torch.addmm(mlp, beta=1.0) wins from
# S >= 512 (-3.4% at 512, -10.4% at 4608, -9.1% at 16896), avoids materializing
# the full [M, 3*D + 2*M_mlp] and [M, D + M_mlp] intermediates, and gives
# strictly lower FP64-oracle RMS error than unfused BF16.
_MIN_M = 512
_MIN_K = 1024
_MIN_MLP_DIM = 1024

_QUACK_LOADED: bool = False
_QUACK_GEMM_GATED: Any = None
_QUACK_CONFIG: Any = None
_ARCH_OK_CACHE: dict[int, bool] = {}
_WARMED_KEYS: set[tuple[int, torch.dtype]] = set()


def _is_sm10x_cuda_device(device_index: int) -> bool:
    cached = _ARCH_OK_CACHE.get(device_index)
    if cached is not None:
        return cached
    if torch.version.hip is not None or not torch.cuda.is_available():
        _ARCH_OK_CACHE[device_index] = False
        return False
    try:
        cap = torch.cuda.get_device_capability(device_index)
    except (AssertionError, RuntimeError):
        _ARCH_OK_CACHE[device_index] = False
        return False
    ok = cap in ((10, 0), (10, 3))
    _ARCH_OK_CACHE[device_index] = ok
    return ok


def _load_quack_swiglu() -> tuple[Any, Any] | None:
    global _QUACK_LOADED, _QUACK_GEMM_GATED, _QUACK_CONFIG
    if _QUACK_LOADED:
        if _QUACK_GEMM_GATED is None or _QUACK_CONFIG is None:
            return None
        return _QUACK_GEMM_GATED, _QUACK_CONFIG
    _QUACK_LOADED = True
    try:
        from quack.gemm_config import GemmConfig
        from quack.gemm_interface import gemm_gated

        _QUACK_GEMM_GATED = gemm_gated
        _QUACK_CONFIG = GemmConfig(
            tile_m=256,
            tile_n=256,
            cluster_m=2,
            cluster_n=1,
            is_dynamic_persistent=True,
            max_swizzle_size=8,
            device_capacity=10,
        )
    except Exception:
        _QUACK_GEMM_GATED = None
        _QUACK_CONFIG = None
        return None
    return _QUACK_GEMM_GATED, _QUACK_CONFIG


def _is_transient_oom(exc: BaseException) -> bool:
    if isinstance(exc, torch.OutOfMemoryError):
        return True
    msg = str(exc).lower()
    return "out of memory" in msg or "cuda error: out of memory" in msg


def _has_no_hooks_or_override(module: nn.Module) -> bool:
    return (
        isinstance(module, nn.Module)
        and "forward" not in vars(module)
        and not module._forward_hooks
        and not module._forward_pre_hooks
        and not module._backward_hooks
        and not module._backward_pre_hooks
        and not nn.modules.module._global_forward_hooks
        and not nn.modules.module._global_forward_pre_hooks
    )


def _is_plain_unquantized_linear(linear: nn.Module) -> bool:
    if not _has_no_hooks_or_override(linear):
        return False
    if getattr(linear, "_sgl_sm10x_single_stream_failed", False):
        return False
    if getattr(linear, "bias", None) is not None:
        return False
    if getattr(linear, "quant_config", None) is not None:
        return False
    quant_method = getattr(linear, "quant_method", None)
    if (
        quant_method is not None
        and type(quant_method).__name__ != "UnquantizedLinearMethod"
    ):
        return False
    if (
        getattr(linear, "lora_A", None) is not None
        or getattr(linear, "lora_B", None) is not None
        or getattr(linear, "active_adapters", None)
        or getattr(linear, "base_layer", None) is not None
    ):
        return False
    return True


def can_use_sm10x_flux2_single_stream(
    to_qkv_mlp_proj: nn.Module,
    to_out: nn.Module,
    mlp_act_fn: nn.Module,
    x: torch.Tensor,
    *,
    attn_dim: int,
    mlp_dim: int,
    min_m: int = _MIN_M,
) -> bool:
    """Return True when the SM100/SM103 split single-stream fast path is safe."""
    if (
        torch.is_grad_enabled()
        or torch.compiler.is_compiling()
        or not isinstance(x, torch.Tensor)
        or not x.is_cuda
        or x.dtype != torch.bfloat16
        or x.ndim != 3
        or not x.is_contiguous()
        or x.data_ptr() % 16 != 0
        or x.numel() == 0
    ):
        return False
    dev_idx = 0 if x.device.index is None else int(x.device.index)
    if not _is_sm10x_cuda_device(dev_idx):
        return False
    if not (
        _is_plain_unquantized_linear(to_qkv_mlp_proj)
        and _is_plain_unquantized_linear(to_out)
        and _has_no_hooks_or_override(mlp_act_fn)
    ):
        return False
    if getattr(to_qkv_mlp_proj, "gather_output", False):
        return False
    if not getattr(to_out, "input_is_parallel", False):
        return False
    if getattr(to_out, "tp_size", 1) != 1 and getattr(to_out, "reduce_results", True):
        return False

    w_in = getattr(to_qkv_mlp_proj, "weight", None)
    w_out = getattr(to_out, "weight", None)
    if not (
        isinstance(w_in, torch.Tensor)
        and isinstance(w_out, torch.Tensor)
        and w_in.is_cuda
        and w_out.is_cuda
        and w_in.device == x.device
        and w_out.device == x.device
        and w_in.dtype == torch.bfloat16
        and w_out.dtype == torch.bfloat16
        and w_in.ndim == 2
        and w_out.ndim == 2
        and w_in.is_contiguous()
        and w_out.is_contiguous()
        and w_in.data_ptr() % 16 == 0
        and w_out.data_ptr() % 16 == 0
    ):
        return False

    in_dim = x.shape[-1]
    qkv_dim = 3 * attn_dim
    m = x.shape[0] * x.shape[1]
    out_dim = w_out.shape[0]
    if (
        m < min_m
        or in_dim < _MIN_K
        or mlp_dim < _MIN_MLP_DIM
        or attn_dim < 128
        or in_dim % 16 != 0
        or attn_dim % 16 != 0
        or mlp_dim % 16 != 0
        or out_dim % 16 != 0
        or w_in.shape != (qkv_dim + 2 * mlp_dim, in_dim)
        or w_out.shape != (out_dim, attn_dim + mlp_dim)
    ):
        return False
    if _load_quack_swiglu() is None:
        return False
    warm_key = (dev_idx, x.dtype)
    if warm_key not in _WARMED_KEYS and torch.cuda.is_current_stream_capturing():
        return False
    return True


def try_sm10x_flux2_single_stream_in(
    to_qkv_mlp_proj: nn.Module,
    to_out: nn.Module,
    mlp_act_fn: nn.Module,
    x: torch.Tensor,
    *,
    attn_dim: int,
    mlp_dim: int,
    min_m: int = _MIN_M,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Compute ``(qkv, mlp_post)`` without materializing ``[B, S, 3*D + 2*M_mlp]``.

    Returns ``(qkv [B, S, 3*attn_dim], mlp_post [B*S, mlp_dim])`` or ``None`` to
    fall back to the standard packed projection path.
    """
    if not can_use_sm10x_flux2_single_stream(
        to_qkv_mlp_proj,
        to_out,
        mlp_act_fn,
        x,
        attn_dim=attn_dim,
        mlp_dim=mlp_dim,
        min_m=min_m,
    ):
        return None
    loaded = _load_quack_swiglu()
    if loaded is None:
        return None
    gemm_gated, config = loaded
    w_in = to_qkv_mlp_proj.weight
    qkv_dim = 3 * attn_dim
    w_qkv = w_in[:qkv_dim]
    w_mlp = w_in[qkv_dim:]
    x2d = x.reshape(-1, x.shape[-1])
    dev_idx = 0 if x.device.index is None else int(x.device.index)
    try:
        _, mlp_post = gemm_gated(
            x2d,
            w_mlp.t(),
            activation="swiglu",
            store_preact=False,
            concat_layout=("B",),
            tuned=False,
            config=config,
        )
    except RuntimeError as exc:
        if not _is_transient_oom(exc):
            to_qkv_mlp_proj._sgl_sm10x_single_stream_failed = True
            logger.warning(
                "Disabling SM10x FLUX.2 single-stream split SwiGLU on %s after error: %s",
                type(to_qkv_mlp_proj).__name__,
                exc,
            )
        return None
    _WARMED_KEYS.add((dev_idx, x.dtype))
    qkv = F.linear(x, w_qkv)
    return qkv, mlp_post


def sm10x_flux2_single_stream_out(
    to_out: nn.Module,
    attn_out: torch.Tensor,
    mlp_post: torch.Tensor,
    *,
    attn_dim: int,
) -> torch.Tensor:
    """Accumulate ``attn_out @ W_attn^T + mlp_post @ W_mlp^T`` via zero-copy weight slices."""
    w_out = to_out.weight
    out = F.linear(attn_out.reshape(-1, attn_dim), w_out[:, :attn_dim])
    torch.addmm(out, mlp_post, w_out[:, attn_dim:].t(), beta=1.0, alpha=1.0, out=out)
    return out.view(*attn_out.shape[:-1], w_out.shape[0])


__all__ = [
    "can_use_sm10x_flux2_single_stream",
    "sm10x_flux2_single_stream_out",
    "try_sm10x_flux2_single_stream_in",
]
