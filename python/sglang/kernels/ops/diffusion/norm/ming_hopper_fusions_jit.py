# SPDX-License-Identifier: Apache-2.0
"""Hopper SM90 bit-exact JIT CUDA kernels for Ming-Image DiT."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_MING_HIDDEN = 3840
_MING_HEAD_DIM = 128
_ALIGNMENT = 8


def _is_sm90() -> bool:
    return current_arch().is_sm_at_least(9)


def _aligned(tensor: torch.Tensor, alignment: int = _ALIGNMENT) -> bool:
    return tensor.data_ptr() % alignment == 0


def can_use_ming_qkv_qknorm_rope(
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos_sin_cache: Optional[torch.Tensor],
    positions: Optional[torch.Tensor],
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
) -> bool:
    if not (
        _is_sm90()
        and not torch.compiler.is_compiling()
        and head_dim == _MING_HEAD_DIM
        and num_heads == num_kv_heads
        and num_heads > 0
        and cos_sin_cache is not None
        and qkv.is_cuda
        and qkv.dtype == torch.bfloat16
        and qkv.ndim == 3
        and qkv.is_contiguous()
        and qkv.shape[-1] == 3 * num_heads * head_dim
        and qkv.numel() > 0
        and _aligned(qkv, 16)
        and q_weight.is_cuda
        and q_weight.dtype == torch.bfloat16
        and q_weight.shape == (head_dim,)
        and q_weight.is_contiguous()
        and _aligned(q_weight)
        and k_weight.is_cuda
        and k_weight.dtype == torch.bfloat16
        and k_weight.shape == (head_dim,)
        and k_weight.is_contiguous()
        and _aligned(k_weight)
        and cos_sin_cache.is_cuda
        and cos_sin_cache.dtype == torch.float32
        and cos_sin_cache.ndim == 2
        and cos_sin_cache.shape[-1] == head_dim
        and cos_sin_cache.is_contiguous()
        and _aligned(cos_sin_cache)
    ):
        return False
    if positions is not None:
        return (
            positions.is_cuda
            and positions.dtype == torch.int64
            and positions.ndim == 1
            and positions.shape[0] == qkv.shape[0] * qkv.shape[1]
            and positions.is_contiguous()
        )
    return cos_sin_cache.shape[0] >= qkv.shape[1]


def can_use_ming_adaln_prep(adaln_out: torch.Tensor) -> bool:
    return (
        _is_sm90()
        and not torch.compiler.is_compiling()
        and adaln_out.is_cuda
        and adaln_out.dtype == torch.bfloat16
        and adaln_out.ndim == 2
        and adaln_out.shape[-1] == 4 * _MING_HIDDEN
        and adaln_out.is_contiguous()
        and adaln_out.numel() > 0
        and _aligned(adaln_out)
    )


def can_use_ming_rmsnorm_scale(
    x: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
) -> bool:
    return (
        _is_sm90()
        and not torch.compiler.is_compiling()
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and x.ndim == 3
        and x.shape[-1] == _MING_HIDDEN
        and x.numel() > 0
        and x.is_contiguous()
        and _aligned(x)
        and weight.is_cuda
        and weight.dtype == torch.bfloat16
        and weight.shape == (_MING_HIDDEN,)
        and weight.is_contiguous()
        and _aligned(weight)
        and scale.is_cuda
        and scale.dtype == torch.bfloat16
        and scale.ndim == 3
        and scale.shape == (x.shape[0], 1, _MING_HIDDEN)
        and scale.stride(-1) == 1
        and _aligned(scale)
        and (x.shape[0] == 1 or scale.stride(0) % 4 == 0)
    )


def can_use_ming_transition(
    update: torch.Tensor,
    residual: torch.Tensor,
    w1: torch.Tensor,
    gate: torch.Tensor,
    w2: Optional[torch.Tensor] = None,
    scale: Optional[torch.Tensor] = None,
) -> bool:
    if not (
        can_use_ming_rmsnorm_scale(update, w1, gate)
        and residual.is_cuda
        and residual.dtype == torch.bfloat16
        and residual.shape == update.shape
        and residual.is_contiguous()
        and _aligned(residual)
    ):
        return False
    if w2 is not None or scale is not None:
        if w2 is None or scale is None:
            return False
        return can_use_ming_rmsnorm_scale(residual, w2, scale)
    return True


@cache_once
def _module() -> Module:
    return load_jit(
        f"ming_hopper_kernels_{_MING_HIDDEN}",
        cuda_files=["diffusion/ming_hopper_kernels.cuh"],
        cuda_wrappers=[
            ("qkv_no_pos", "ming_hopper::QkvQkNormRopeOp::run_no_pos"),
            ("qkv_with_pos", "ming_hopper::QkvQkNormRopeOp::run_with_pos"),
            ("adaln_prep", f"ming_hopper::AdaLNPrepOp<{_MING_HIDDEN}>::run"),
            ("rmsnorm_scale", f"ming_hopper::RmsNormScaleOp<{_MING_HIDDEN}>::run"),
            (
                "transition_fused",
                f"ming_hopper::TransitionOp<{_MING_HIDDEN}>::run_fused",
            ),
            (
                "transition_res_only",
                f"ming_hopper::TransitionOp<{_MING_HIDDEN}>::run_residual_only",
            ),
        ],
    )


def ming_qkv_qknorm_rope(
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: Optional[torch.Tensor],
    num_heads: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    batch, seq, _ = qkv.shape
    q_out = torch.empty(
        (batch, seq, num_heads, _MING_HEAD_DIM), device=qkv.device, dtype=qkv.dtype
    )
    k_out = torch.empty(
        (batch, seq, num_heads, _MING_HEAD_DIM), device=qkv.device, dtype=qkv.dtype
    )
    v_out = torch.empty(
        (batch, seq, num_heads, _MING_HEAD_DIM), device=qkv.device, dtype=qkv.dtype
    )
    mod = _module()
    if positions is None:
        mod.qkv_no_pos(
            q_out, k_out, v_out, qkv, q_weight, k_weight, cos_sin_cache, float(eps)
        )
    else:
        mod.qkv_with_pos(
            q_out,
            k_out,
            v_out,
            qkv,
            q_weight,
            k_weight,
            cos_sin_cache,
            positions,
            float(eps),
        )
    return q_out, k_out, v_out


def ming_adaln_prep(
    adaln_out: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    prepped = torch.empty_like(adaln_out)
    _module().adaln_prep(prepped, adaln_out)
    return prepped.unsqueeze(1).chunk(4, dim=2)


def ming_rmsnorm_scale(
    x: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    out = torch.empty_like(x)
    _module().rmsnorm_scale(out, x, weight, scale, float(eps))
    return out


def ming_rmsnorm_res_norm_scale(
    update: torch.Tensor,
    residual: torch.Tensor,
    w1: torch.Tensor,
    gate: torch.Tensor,
    w2: torch.Tensor,
    scale: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    residual_out = torch.empty_like(residual)
    normed_out = torch.empty_like(residual)
    _module().transition_fused(
        residual_out,
        normed_out,
        update,
        residual,
        w1,
        gate,
        w2,
        scale,
        float(eps),
    )
    return residual_out, normed_out


def ming_rmsnorm_res(
    update: torch.Tensor,
    residual: torch.Tensor,
    w1: torch.Tensor,
    gate: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    residual_out = torch.empty_like(residual)
    _module().transition_res_only(residual_out, update, residual, w1, gate, float(eps))
    return residual_out
