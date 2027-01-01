# SPDX-License-Identifier: Apache-2.0
"""Bit-exact CUDA JIT fusions for Ideogram-4 / 4.6 DiT transformer blocks."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.srt.utils.custom_op import register_custom_op

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_HEAD_DIM = 256
_HIDDEN_DIM = 4608
_ALIGN_BYTES = 8


def _is_aligned_bf16_cuda(t: torch.Tensor, device: torch.device) -> bool:
    return (
        t.is_cuda
        and t.device == device
        and t.dtype is torch.bfloat16
        and t.is_contiguous()
        and (t.data_ptr() % _ALIGN_BYTES == 0)
    )


@cache_once
def _ideogram_fusions_module() -> Module:
    return load_jit(
        "ideogram_fusions_bf16",
        cuda_files=["diffusion/ideogram_fusions.cuh"],
        cuda_wrappers=[
            (
                "qkv_qknorm_rope",
                f"ideogram_fusions::QKVQKNormRoPEKernel<{_HEAD_DIM}>::run",
            ),
            (
                "rmsnorm_scale",
                f"ideogram_fusions::RMSNormScaleKernel<{_HIDDEN_DIM}>::run",
            ),
            (
                "rmsnorm_tanh_residual",
                f"ideogram_fusions::RMSNormTanhResidualKernel<{_HIDDEN_DIM}>::run",
            ),
            (
                "rmsnorm_tanh_residual_rmsnorm_scale",
                f"ideogram_fusions::RMSNormTanhResidualRMSNormScaleKernel<{_HIDDEN_DIM}>::run",
            ),
        ],
    )


def can_use_ideogram_qkv_qknorm_rope(
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> bool:
    if (
        torch.version.hip is not None
        or not qkv.is_cuda
        or qkv.dtype is not torch.bfloat16
        or qkv.ndim != 5
        or qkv.shape[2] != 3
        or qkv.shape[4] != _HEAD_DIM
        or qkv.numel() == 0
        or not qkv.is_contiguous()
        or qkv.data_ptr() % _ALIGN_BYTES != 0
    ):
        return False
    bs, seq_len = qkv.shape[0], qkv.shape[1]
    device = qkv.device
    if not (
        _is_aligned_bf16_cuda(q_weight, device)
        and q_weight.shape == (_HEAD_DIM,)
        and _is_aligned_bf16_cuda(k_weight, device)
        and k_weight.shape == (_HEAD_DIM,)
    ):
        return False
    valid_trig_shapes = ((bs, seq_len, 1, _HEAD_DIM), (bs * seq_len, _HEAD_DIM))
    return (
        _is_aligned_bf16_cuda(cos, device)
        and cos.shape in valid_trig_shapes
        and _is_aligned_bf16_cuda(sin, device)
        and sin.shape == cos.shape
    )


def _fake_qkv_qknorm_rope(
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float = 1e-5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    bs, seq_len, _, num_heads, head_dim = qkv.shape
    out_shape = (bs, seq_len, num_heads, head_dim)
    return (
        qkv.new_empty(out_shape),
        qkv.new_empty(out_shape),
        qkv.new_empty(out_shape),
    )


@register_custom_op(
    op_name="ideogram_qkv_qknorm_rope_bitexact",
    mutates_args=[],
    fake_impl=_fake_qkv_qknorm_rope,
)
def ideogram_qkv_qknorm_rope_bitexact(
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float = 1e-5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    bs, seq_len, _, num_heads, head_dim = qkv.shape
    num_tokens = bs * seq_len
    q_out = torch.empty(
        (bs, seq_len, num_heads, head_dim), dtype=qkv.dtype, device=qkv.device
    )
    k_out = torch.empty_like(q_out)
    v_out = torch.empty_like(q_out)
    _ideogram_fusions_module().qkv_qknorm_rope(
        q_out.view(num_tokens, num_heads, head_dim),
        k_out.view(num_tokens, num_heads, head_dim),
        v_out.view(num_tokens, num_heads, head_dim),
        qkv.view(num_tokens, 3, num_heads, head_dim),
        q_weight,
        k_weight,
        cos.view(num_tokens, head_dim),
        sin.view(num_tokens, head_dim),
        float(eps),
    )
    return q_out, k_out, v_out


def _normalize_cond_2d(
    cond: torch.Tensor, batch: int, device: torch.device
) -> torch.Tensor | None:
    if cond.ndim == 3 and cond.shape == (batch, 1, _HIDDEN_DIM):
        cond_2d = cond.view(batch, _HIDDEN_DIM)
    elif cond.ndim == 2 and cond.shape == (batch, _HIDDEN_DIM):
        cond_2d = cond
    else:
        return None
    if not _is_aligned_bf16_cuda(cond_2d, device):
        return None
    return cond_2d


def can_use_ideogram_rmsnorm_scale(
    x: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
) -> bool:
    if (
        torch.version.hip is not None
        or not x.is_cuda
        or x.dtype is not torch.bfloat16
        or x.ndim != 3
        or x.shape[-1] != _HIDDEN_DIM
        or x.numel() == 0
        or not x.is_contiguous()
        or x.data_ptr() % _ALIGN_BYTES != 0
    ):
        return False
    device = x.device
    return (
        _is_aligned_bf16_cuda(weight, device)
        and weight.shape == (_HIDDEN_DIM,)
        and _normalize_cond_2d(scale, x.shape[0], device) is not None
    )


def _fake_rmsnorm_scale(
    x: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    eps: float = 1e-5,
) -> torch.Tensor:
    return torch.empty_like(x)


@register_custom_op(
    op_name="ideogram_rmsnorm_scale_bitexact",
    mutates_args=[],
    fake_impl=_fake_rmsnorm_scale,
)
def ideogram_rmsnorm_scale_bitexact(
    x: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    eps: float = 1e-5,
) -> torch.Tensor:
    out = torch.empty_like(x)
    scale_2d = scale.view(x.shape[0], _HIDDEN_DIM)
    _ideogram_fusions_module().rmsnorm_scale(out, x, weight, scale_2d, float(eps))
    return out


def can_use_ideogram_rmsnorm_tanh_residual(
    x: torch.Tensor,
    gate: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
) -> bool:
    if not can_use_ideogram_rmsnorm_scale(x, weight, gate):
        return False
    return _is_aligned_bf16_cuda(residual, x.device) and residual.shape == x.shape


def _fake_rmsnorm_tanh_residual(
    x: torch.Tensor,
    gate: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-5,
) -> torch.Tensor:
    return torch.empty_like(x)


@register_custom_op(
    op_name="ideogram_rmsnorm_tanh_residual_bitexact",
    mutates_args=[],
    fake_impl=_fake_rmsnorm_tanh_residual,
)
def ideogram_rmsnorm_tanh_residual_bitexact(
    x: torch.Tensor,
    gate: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-5,
) -> torch.Tensor:
    out = torch.empty_like(x)
    gate_2d = gate.view(x.shape[0], _HIDDEN_DIM)
    _ideogram_fusions_module().rmsnorm_tanh_residual(
        out, x, gate_2d, residual, weight, float(eps)
    )
    return out


def can_use_ideogram_rmsnorm_tanh_residual_rmsnorm_scale(
    x: torch.Tensor,
    gate: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    next_weight: torch.Tensor,
    next_scale: torch.Tensor,
) -> bool:
    if not can_use_ideogram_rmsnorm_tanh_residual(x, gate, residual, weight):
        return False
    device = x.device
    return (
        _is_aligned_bf16_cuda(next_weight, device)
        and next_weight.shape == (_HIDDEN_DIM,)
        and _normalize_cond_2d(next_scale, x.shape[0], device) is not None
    )


def _fake_rmsnorm_tanh_residual_rmsnorm_scale(
    x: torch.Tensor,
    gate: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    next_weight: torch.Tensor,
    next_scale: torch.Tensor,
    eps: float = 1e-5,
    next_eps: float = 1e-5,
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.empty_like(x), torch.empty_like(x)


@register_custom_op(
    op_name="ideogram_rmsnorm_tanh_residual_rmsnorm_scale_bitexact",
    mutates_args=[],
    fake_impl=_fake_rmsnorm_tanh_residual_rmsnorm_scale,
)
def ideogram_rmsnorm_tanh_residual_rmsnorm_scale_bitexact(
    x: torch.Tensor,
    gate: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    next_weight: torch.Tensor,
    next_scale: torch.Tensor,
    eps: float = 1e-5,
    next_eps: float = 1e-5,
) -> tuple[torch.Tensor, torch.Tensor]:
    x_out = torch.empty_like(x)
    next_out = torch.empty_like(x)
    gate_2d = gate.view(x.shape[0], _HIDDEN_DIM)
    next_scale_2d = next_scale.view(x.shape[0], _HIDDEN_DIM)
    _ideogram_fusions_module().rmsnorm_tanh_residual_rmsnorm_scale(
        x_out,
        next_out,
        x,
        gate_2d,
        residual,
        weight,
        next_weight,
        next_scale_2d,
        float(eps),
        float(next_eps),
    )
    return x_out, next_out
