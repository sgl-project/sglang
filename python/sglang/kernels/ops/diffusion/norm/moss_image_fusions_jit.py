# SPDX-License-Identifier: Apache-2.0
"""Bit-exact CUDA JIT fusions for MOSSImage (D=3072 gated resnorm + head_dim=128 QK-RoPE)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.kernels.ops.diffusion.common.platform import is_cuda

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_HIDDEN = 3072
_HEAD_DIM = 128
_ALIGN = 16


def _aligned_2d(
    tensor: torch.Tensor, batch: int, hidden: int, device: torch.device
) -> bool:
    return (
        isinstance(tensor, torch.Tensor)
        and tensor.is_cuda
        and tensor.device == device
        and tensor.dtype == torch.bfloat16
        and tensor.shape == (batch, hidden)
        and tensor.stride(-1) == 1
        and tensor.data_ptr() % _ALIGN == 0
        and (batch == 1 or (tensor.stride(0) * 2) % _ALIGN == 0)
    )


def can_defer_moss_gated_residual(
    residual: torch.Tensor,
    update: torch.Tensor,
    gate: torch.Tensor,
) -> bool:
    return (
        is_cuda()
        and not torch.compiler.is_compiling()
        and isinstance(residual, torch.Tensor)
        and isinstance(update, torch.Tensor)
        and residual.is_cuda
        and residual.dtype == torch.bfloat16
        and residual.ndim == 3
        and residual.shape[-1] == _HIDDEN
        and residual.numel() > 0
        and residual.is_contiguous()
        and residual.data_ptr() % _ALIGN == 0
        and update.dtype == residual.dtype
        and update.device == residual.device
        and update.shape == residual.shape
        and update.is_contiguous()
        and update.data_ptr() % _ALIGN == 0
        and _aligned_2d(gate, residual.shape[0], _HIDDEN, residual.device)
    )


def can_use_moss_gated_resnorm(
    residual: torch.Tensor,
    update: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
) -> bool:
    return (
        can_defer_moss_gated_residual(residual, update, gate)
        and isinstance(weight, torch.Tensor)
        and weight.is_cuda
        and weight.device == residual.device
        and weight.dtype == torch.bfloat16
        and weight.shape == (_HIDDEN,)
        and weight.is_contiguous()
        and weight.data_ptr() % _ALIGN == 0
        and _aligned_2d(scale, residual.shape[0], _HIDDEN, residual.device)
        and _aligned_2d(shift, residual.shape[0], _HIDDEN, residual.device)
    )


def can_use_moss_norm_modulate(
    x: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
) -> bool:
    return (
        is_cuda()
        and not torch.compiler.is_compiling()
        and isinstance(x, torch.Tensor)
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and x.ndim == 3
        and x.shape[-1] == _HIDDEN
        and x.numel() > 0
        and x.is_contiguous()
        and x.data_ptr() % _ALIGN == 0
        and isinstance(weight, torch.Tensor)
        and weight.is_cuda
        and weight.device == x.device
        and weight.dtype == torch.bfloat16
        and weight.shape == (_HIDDEN,)
        and weight.is_contiguous()
        and weight.data_ptr() % _ALIGN == 0
        and _aligned_2d(scale, x.shape[0], _HIDDEN, x.device)
        and _aligned_2d(shift, x.shape[0], _HIDDEN, x.device)
    )


def can_use_moss_qk_rmsnorm_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> bool:
    if not (
        is_cuda()
        and not torch.compiler.is_compiling()
        and q.is_cuda
        and k.is_cuda
        and q.device
        == k.device
        == q_weight.device
        == k_weight.device
        == cos.device
        == sin.device
        and q.dtype
        == k.dtype
        == q_weight.dtype
        == k_weight.dtype
        == cos.dtype
        == sin.dtype
        == torch.bfloat16
        and q.ndim == 4
        and k.ndim == 4
        and q.shape == k.shape
        and q.shape[-1] == _HEAD_DIM
        and q.numel() > 0
        and q_weight.shape == (_HEAD_DIM,)
        and k_weight.shape == (_HEAD_DIM,)
        and q_weight.is_contiguous()
        and k_weight.is_contiguous()
        and q_weight.data_ptr() % _ALIGN == 0
        and k_weight.data_ptr() % _ALIGN == 0
        and cos.shape == sin.shape == (q.shape[0] * q.shape[1], _HEAD_DIM)
        and cos.is_contiguous()
        and sin.is_contiguous()
        and cos.data_ptr() % _ALIGN == 0
        and sin.data_ptr() % _ALIGN == 0
    ):
        return False
    for tensor in (q, k):
        if not (
            tensor.stride(-1) == 1
            and tensor.stride(-2) == _HEAD_DIM
            and tensor.stride(1) >= tensor.shape[2] * _HEAD_DIM
            and tensor.data_ptr() % _ALIGN == 0
            and (tensor.stride(1) * 2) % _ALIGN == 0
            and (tensor.shape[0] == 1 or (tensor.stride(0) * 2) % _ALIGN == 0)
        ):
            return False
    return True


@cache_once
def _module() -> Module:
    return load_jit(
        "moss_image_fusions_3072",
        cuda_files=["diffusion/moss_image_fusions.cuh"],
        cuda_wrappers=[
            (
                "run_gated_resnorm",
                f"moss_image_fusions::ResnormKernel<{_HIDDEN}>::run_gated_resnorm",
            ),
            (
                "run_norm_modulate",
                f"moss_image_fusions::ResnormKernel<{_HIDDEN}>::run_norm_modulate",
            ),
            (
                "run_qk_rmsnorm_rope",
                "moss_image_fusions::QKRopeKernel::run_qk_rmsnorm_rope",
            ),
        ],
    )


def moss_gated_resnorm_modulate_raw(
    residual: torch.Tensor,
    update: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    output = torch.empty_like(residual)
    residual_out = torch.empty_like(residual)
    _module().run_gated_resnorm(
        output,
        residual_out,
        residual,
        update,
        gate,
        weight,
        scale,
        shift,
        float(eps),
    )
    return output, residual_out


def moss_norm_modulate_raw(
    x: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    output = torch.empty_like(x)
    _module().run_norm_modulate(output, x, weight, scale, shift, float(eps))
    return output


def moss_qk_rmsnorm_rope_raw(
    q: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    q_out = torch.empty_like(q, memory_format=torch.contiguous_format)
    k_out = torch.empty_like(k, memory_format=torch.contiguous_format)
    _module().run_qk_rmsnorm_rope(
        q_out, k_out, q, k, q_weight, k_weight, cos, sin, float(eps)
    )
    return q_out, k_out


__all__ = [
    "can_defer_moss_gated_residual",
    "can_use_moss_gated_resnorm",
    "can_use_moss_norm_modulate",
    "can_use_moss_qk_rmsnorm_rope",
    "moss_gated_resnorm_modulate_raw",
    "moss_norm_modulate_raw",
    "moss_qk_rmsnorm_rope_raw",
]
