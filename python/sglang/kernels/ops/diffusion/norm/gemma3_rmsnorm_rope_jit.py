# SPDX-License-Identifier: Apache-2.0
"""Bit-exact zero-smem warp-shuffle CUDA kernels for Gemma3 text encoders."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_MIN_WARP_REDUCE_ROWS = 16
_ALIGN_BYTES = 8


def _is_nvidia_cuda_bf16(tensor: torch.Tensor) -> bool:
    return (
        isinstance(tensor, torch.Tensor)
        and tensor.is_cuda
        and torch.version.hip is None
        and tensor.dtype == torch.bfloat16
        and tensor.is_contiguous()
        and tensor.numel() > 0
        and (tensor.data_ptr() % _ALIGN_BYTES) == 0
    )


def can_use_gemma3_rmsnorm_bitexact(x: torch.Tensor, weight: torch.Tensor) -> bool:
    if (
        torch.is_grad_enabled()
        or torch.compiler.is_compiling()
        or not _is_nvidia_cuda_bf16(x)
        or not _is_nvidia_cuda_bf16(weight)
        or weight.device != x.device
        or weight.dim() != 1
    ):
        return False
    dim = x.shape[-1]
    rows = x.numel() // dim
    return (
        weight.shape == (dim,)
        and dim > 0
        and dim % 128 == 0
        and rows >= _MIN_WARP_REDUCE_ROWS
    )


def can_use_gemma3_post_norm_add_pre_norm_bitexact(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_weight: torch.Tensor,
    pre_weight: torch.Tensor,
) -> bool:
    return (
        can_use_gemma3_rmsnorm_bitexact(x, post_weight)
        and _is_nvidia_cuda_bf16(residual)
        and _is_nvidia_cuda_bf16(pre_weight)
        and residual.device == x.device
        and pre_weight.device == x.device
        and residual.shape == x.shape
        and pre_weight.shape == post_weight.shape
    )


def can_use_gemma3_qk_rmsnorm_rope_256_bitexact(
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    num_q_heads: int,
    num_kv_heads: int,
) -> bool:
    if (
        torch.is_grad_enabled()
        or torch.compiler.is_compiling()
        or qkv.dim() != 3
        or not _is_nvidia_cuda_bf16(qkv)
        or not _is_nvidia_cuda_bf16(q_weight)
        or not _is_nvidia_cuda_bf16(k_weight)
        or not _is_nvidia_cuda_bf16(cos)
        or not _is_nvidia_cuda_bf16(sin)
    ):
        return False
    bsz, seq_len, qkv_dim = qkv.shape
    tokens = bsz * seq_len
    if (
        q_weight.device != qkv.device
        or k_weight.device != qkv.device
        or cos.device != qkv.device
        or sin.device != qkv.device
        or q_weight.shape != (256,)
        or k_weight.shape != (256,)
        or qkv_dim != (num_q_heads + 2 * num_kv_heads) * 256
        or tokens * num_kv_heads < _MIN_WARP_REDUCE_ROWS
    ):
        return False
    return (
        cos.shape == sin.shape
        and cos.dim() == 4
        and cos.shape[0] in (1, bsz)
        and cos.shape[1] == seq_len
        and cos.shape[2] == 1
        and cos.shape[3] == 256
    )


@cache_once
def _module() -> Module:
    return load_jit(
        "gemma3_rmsnorm_rope",
        cuda_files=["diffusion/gemma3_rmsnorm_rope.cuh"],
        cuda_wrappers=[
            ("run_rmsnorm", "gemma3_rmsnorm_rope::Kernel::run_rmsnorm"),
            (
                "run_post_norm_add_pre_norm",
                "gemma3_rmsnorm_rope::Kernel::run_post_norm_add_pre_norm",
            ),
            (
                "run_qk_rmsnorm_rope_256",
                "gemma3_rmsnorm_rope::Kernel::run_qk_rmsnorm_rope_256",
            ),
        ],
    )


def gemma3_rmsnorm_bitexact(
    x: torch.Tensor, weight: torch.Tensor, eps: float
) -> torch.Tensor:
    out = torch.empty_like(x)
    dim = x.shape[-1]
    _module().run_rmsnorm(x.reshape(-1, dim), weight, out.reshape(-1, dim), float(eps))
    return out


def gemma3_post_norm_add_pre_norm_bitexact(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_weight: torch.Tensor,
    pre_weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    res_out = torch.empty_like(x)
    norm_out = torch.empty_like(x)
    dim = x.shape[-1]
    _module().run_post_norm_add_pre_norm(
        x.reshape(-1, dim),
        residual.reshape(-1, dim),
        post_weight,
        pre_weight,
        res_out.reshape(-1, dim),
        norm_out.reshape(-1, dim),
        float(eps),
    )
    return res_out, norm_out


def gemma3_qk_rmsnorm_rope_256_bitexact(
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    num_q_heads: int,
    num_kv_heads: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    bsz, seq_len, qkv_dim = qkv.shape
    tokens = bsz * seq_len
    q_out = torch.empty(
        (bsz, seq_len, num_q_heads, 256), device=qkv.device, dtype=qkv.dtype
    )
    k_out = torch.empty(
        (bsz, seq_len, num_kv_heads, 256), device=qkv.device, dtype=qkv.dtype
    )
    _module().run_qk_rmsnorm_rope_256(
        qkv.reshape(tokens, qkv_dim),
        q_weight,
        k_weight,
        cos.reshape(cos.shape[0], seq_len, 256),
        sin.reshape(sin.shape[0], seq_len, 256),
        q_out.reshape(tokens, num_q_heads, 256),
        k_out.reshape(tokens, num_kv_heads, 256),
        seq_len,
        num_q_heads,
        num_kv_heads,
        float(eps),
    )
    return q_out, k_out


__all__ = [
    "can_use_gemma3_post_norm_add_pre_norm_bitexact",
    "can_use_gemma3_qk_rmsnorm_rope_256_bitexact",
    "can_use_gemma3_rmsnorm_bitexact",
    "gemma3_post_norm_add_pre_norm_bitexact",
    "gemma3_qk_rmsnorm_rope_256_bitexact",
    "gemma3_rmsnorm_bitexact",
]
