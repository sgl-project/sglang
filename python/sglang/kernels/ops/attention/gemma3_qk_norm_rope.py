# Copyright 2026 SGLang Team
# Licensed under the Apache License, Version 2.0.
"""Fused strided Q/K Gemma3RMSNorm + precomputed (cos, sin) NeoX RoPE (Triton).

Consumes strided Q/K slices directly from ``qkv.split(...)`` together with
per-token ``(cos, sin)`` ``[T, head_dim]`` embeddings from
``Gemma3RotaryEmbedding``, preserving ``Gemma3RMSNorm``'s intermediate cast to
the activation dtype before applying full-head NeoX rotation in FP32.
"""

from __future__ import annotations

from typing import Tuple

import torch
import triton
import triton.language as tl

from sglang.kernels.arch import current_arch

_SUPPORTED_ACT_DTYPES = (torch.bfloat16, torch.float16)
_SUPPORTED_PARAM_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_GEMMA3_ROPE_MAX_HEAD_DIM = 512


@torch.compiler.assume_constant_result
def _arch_supports_gemma3_qk_norm_rope() -> bool:
    arch = current_arch()
    return arch.is_sm_at_least(8) or arch.hip is not None


@triton.jit
def _gemma3_qk_norm_rope_kernel(
    q_ptr,
    k_ptr,
    q_out_ptr,
    k_out_ptr,
    q_weight_ptr,
    k_weight_ptr,
    cos_ptr,
    sin_ptr,
    stride_qt,
    stride_kt,
    stride_cost,
    stride_sint,
    eps,
    NUM_Q_HEADS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HALF_DIM: tl.constexpr,
    HALF_BLOCK: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    head_idx = tl.program_id(1)
    out_dtype = q_out_ptr.dtype.element_ty

    d = tl.arange(0, HALF_BLOCK)
    mask = d < HALF_DIM

    if head_idx < NUM_Q_HEADS:
        local_head = head_idx
        in_base = q_ptr + token * stride_qt + local_head * HEAD_DIM
        out_base = q_out_ptr + (token * NUM_Q_HEADS + local_head) * HEAD_DIM
        w_ptr = q_weight_ptr
    else:
        local_head = head_idx - NUM_Q_HEADS
        in_base = k_ptr + token * stride_kt + local_head * HEAD_DIM
        out_base = k_out_ptr + (token * NUM_KV_HEADS + local_head) * HEAD_DIM
        w_ptr = k_weight_ptr

    x1 = tl.load(in_base + d, mask=mask, other=0.0).to(tl.float32)
    x2 = tl.load(in_base + HALF_DIM + d, mask=mask, other=0.0).to(tl.float32)
    w1 = tl.load(w_ptr + d, mask=mask, other=0.0).to(tl.float32)
    w2 = tl.load(w_ptr + HALF_DIM + d, mask=mask, other=0.0).to(tl.float32)

    var = tl.sum(x1 * x1 + x2 * x2, axis=0) / HEAD_DIM
    inv_rms = tl.rsqrt(var + eps)

    # Gemma3RMSNorm rounds (norm(x.float()) * (1 + weight.float())) to x.dtype
    # before apply_rotary_pos_emb upcasts back to float32.
    n1 = (x1 * inv_rms * (1.0 + w1)).to(out_dtype).to(tl.float32)
    n2 = (x2 * inv_rms * (1.0 + w2)).to(out_dtype).to(tl.float32)

    cos_base = cos_ptr + token * stride_cost
    sin_base = sin_ptr + token * stride_sint
    c1 = tl.load(cos_base + d, mask=mask, other=0.0).to(tl.float32)
    c2 = tl.load(cos_base + HALF_DIM + d, mask=mask, other=0.0).to(tl.float32)
    s1 = tl.load(sin_base + d, mask=mask, other=0.0).to(tl.float32)
    s2 = tl.load(sin_base + HALF_DIM + d, mask=mask, other=0.0).to(tl.float32)

    o1 = (n1 * c1 + (-n2) * s1).to(out_dtype)
    o2 = (n2 * c2 + n1 * s2).to(out_dtype)

    tl.store(out_base + d, o1, mask=mask)
    tl.store(out_base + HALF_DIM + d, o2, mask=mask)


def can_use_fused_gemma3_qk_norm_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    head_dim: int,
) -> bool:
    """Whether device, dtype, width, and inner strides support the fused kernel."""
    if not (q.is_cuda and _arch_supports_gemma3_qk_norm_rope()):
        return False
    if not (0 < head_dim <= _GEMMA3_ROPE_MAX_HEAD_DIM and head_dim % 2 == 0):
        return False
    if not (cos.shape[-1] == head_dim and sin.shape[-1] == head_dim):
        return False
    if not (
        q.dtype in _SUPPORTED_ACT_DTYPES
        and k.dtype == q.dtype
        and q_weight.dtype in _SUPPORTED_PARAM_DTYPES
        and k_weight.dtype in _SUPPORTED_PARAM_DTYPES
        and cos.dtype in _SUPPORTED_PARAM_DTYPES
        and sin.dtype in _SUPPORTED_PARAM_DTYPES
    ):
        return False
    return (
        q.stride(-1) == 1
        and k.stride(-1) == 1
        and q_weight.stride(-1) == 1
        and k_weight.stride(-1) == 1
        and cos.stride(-1) == 1
        and sin.stride(-1) == 1
    )


def fused_gemma3_qk_norm_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Normalize strided 2D Q/K slices per head and apply full-head NeoX RoPE.

    Returns contiguous ``(q_out, k_out)`` with shapes
    ``[T, num_q_heads, head_dim]`` and ``[T, num_kv_heads, head_dim]``.
    """
    if not (
        q.ndim == 2
        and k.ndim == 2
        and q_weight.ndim == 1
        and k_weight.ndim == 1
        and cos.ndim == 2
        and sin.ndim == 2
    ):
        raise ValueError(
            "Expected 2D q/k/cos/sin and 1D q_weight/k_weight in "
            "fused_gemma3_qk_norm_rope"
        )
    if not (
        q.device
        == k.device
        == q_weight.device
        == k_weight.device
        == cos.device
        == sin.device
    ):
        raise ValueError(
            "All operands of fused_gemma3_qk_norm_rope must reside on one device"
        )
    if not can_use_fused_gemma3_qk_norm_rope(
        q, k, q_weight, k_weight, cos, sin, head_dim
    ):
        raise ValueError(
            "Unsupported device, architecture, dtype, head_dim, or inner stride "
            "for fused_gemma3_qk_norm_rope"
        )
    if not (num_q_heads > 0 and num_kv_heads > 0):
        raise ValueError(
            f"Expected positive head counts, got num_q_heads={num_q_heads}, "
            f"num_kv_heads={num_kv_heads}"
        )
    num_tokens = q.shape[0]
    if not (
        q.shape == (num_tokens, num_q_heads * head_dim)
        and k.shape == (num_tokens, num_kv_heads * head_dim)
        and q_weight.shape == (head_dim,)
        and k_weight.shape == (head_dim,)
        and cos.shape == (num_tokens, head_dim)
        and sin.shape == (num_tokens, head_dim)
    ):
        raise ValueError(
            f"Incompatible shapes for fused_gemma3_qk_norm_rope: "
            f"q={tuple(q.shape)}, k={tuple(k.shape)}, "
            f"q_weight={tuple(q_weight.shape)}, k_weight={tuple(k_weight.shape)}, "
            f"cos={tuple(cos.shape)}, sin={tuple(sin.shape)}, "
            f"num_q_heads={num_q_heads}, num_kv_heads={num_kv_heads}, "
            f"head_dim={head_dim}"
        )

    q_out = torch.empty(
        (num_tokens, num_q_heads, head_dim), dtype=q.dtype, device=q.device
    )
    k_out = torch.empty(
        (num_tokens, num_kv_heads, head_dim), dtype=k.dtype, device=k.device
    )
    if num_tokens == 0:
        return q_out, k_out

    half_dim = head_dim // 2
    half_block = triton.next_power_of_2(half_dim)
    num_warps = 1 if half_block <= 128 else 2

    _gemma3_qk_norm_rope_kernel[(num_tokens, num_q_heads + num_kv_heads)](
        q,
        k,
        q_out,
        k_out,
        q_weight,
        k_weight,
        cos,
        sin,
        q.stride(0),
        k.stride(0),
        cos.stride(0),
        sin.stride(0),
        eps,
        NUM_Q_HEADS=num_q_heads,
        NUM_KV_HEADS=num_kv_heads,
        HEAD_DIM=head_dim,
        HALF_DIM=half_dim,
        HALF_BLOCK=half_block,
        num_warps=num_warps,
        enable_fp_fusion=False,
    )
    return q_out, k_out
