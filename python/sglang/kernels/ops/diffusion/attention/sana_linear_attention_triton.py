# SPDX-License-Identifier: Apache-2.0
"""Fused Triton linear attention for SANA (ReLU-kernel O(N*D^2) attention).

Reads packed QKV ``[B, S, 3 * H * D]`` directly without intermediate split,
transpose, ReLU, or reduction allocations, computing ``KV = ReLU(K)^T @ V``
and ``K_sum = sum(ReLU(K))`` in FP32 and writing contiguous ``[B, S, H * D]``.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from sglang.kernels.arch import current_arch

_SUPPORTED_HEAD_DIMS = (16, 32, 64)
_WARMED_KEYS: set[tuple[int, int, int, torch.dtype]] = set()


@triton.jit
def _sana_linear_attn_1pass_kernel(
    qkv_ptr,
    out_ptr,
    S,
    stride_b,
    stride_s,
    stride_ob,
    stride_os,
    H: tl.constexpr,
    D: tl.constexpr,
    BLOCK_S: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // H
    h = pid % H
    offs_d = tl.arange(0, D)

    acc_kv = tl.zeros((D, D), dtype=tl.float32)
    acc_ks = tl.zeros((D,), dtype=tl.float32)

    base_q = qkv_ptr + b * stride_b + h * D
    base_k = qkv_ptr + b * stride_b + (H + h) * D
    base_v = qkv_ptr + b * stride_b + (2 * H + h) * D
    base_o = out_ptr + b * stride_ob + h * D

    for s0 in range(0, S, BLOCK_S):
        offs_s = s0 + tl.arange(0, BLOCK_S)
        mask_s = offs_s < S
        k = tl.load(
            base_k + offs_s[:, None] * stride_s + offs_d[None, :],
            mask=mask_s[:, None],
            other=0.0,
        )
        v = tl.load(
            base_v + offs_s[:, None] * stride_s + offs_d[None, :],
            mask=mask_s[:, None],
            other=0.0,
        )
        k_relu = tl.maximum(k, 0.0)
        acc_kv += tl.dot(tl.trans(k_relu), v, out_dtype=tl.float32)
        acc_ks += tl.sum(k_relu.to(tl.float32), axis=0)

    kv_cast = acc_kv.to(qkv_ptr.dtype.element_ty)
    for s0 in range(0, S, BLOCK_S):
        offs_s = s0 + tl.arange(0, BLOCK_S)
        mask_s = offs_s < S
        q = tl.load(
            base_q + offs_s[:, None] * stride_s + offs_d[None, :],
            mask=mask_s[:, None],
            other=0.0,
        )
        q_relu = tl.maximum(q, 0.0)
        num = tl.dot(q_relu, kv_cast, out_dtype=tl.float32)
        den = tl.sum(q_relu.to(tl.float32) * acc_ks[None, :], axis=1, keep_dims=True)
        den = tl.maximum(den, 1e-6)
        out = (num / den).to(out_ptr.dtype.element_ty)
        tl.store(
            base_o + offs_s[:, None] * stride_os + offs_d[None, :],
            out,
            mask=mask_s[:, None],
        )


@triton.jit
def _sana_linear_attn_kv_kernel(
    qkv_ptr,
    kv_ptr,
    ksum_ptr,
    S,
    stride_b,
    stride_s,
    H: tl.constexpr,
    D: tl.constexpr,
    BLOCK_S: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // H
    h = pid % H
    offs_d = tl.arange(0, D)

    acc_kv = tl.zeros((D, D), dtype=tl.float32)
    acc_ks = tl.zeros((D,), dtype=tl.float32)

    base_k = qkv_ptr + b * stride_b + (H + h) * D
    base_v = qkv_ptr + b * stride_b + (2 * H + h) * D

    for s0 in range(0, S, BLOCK_S):
        offs_s = s0 + tl.arange(0, BLOCK_S)
        mask_s = offs_s < S
        k = tl.load(
            base_k + offs_s[:, None] * stride_s + offs_d[None, :],
            mask=mask_s[:, None],
            other=0.0,
        )
        v = tl.load(
            base_v + offs_s[:, None] * stride_s + offs_d[None, :],
            mask=mask_s[:, None],
            other=0.0,
        )
        k_relu = tl.maximum(k, 0.0)
        acc_kv += tl.dot(tl.trans(k_relu), v, out_dtype=tl.float32)
        acc_ks += tl.sum(k_relu.to(tl.float32), axis=0)

    kv_off = pid * D * D + offs_d[:, None] * D + offs_d[None, :]
    tl.store(kv_ptr + kv_off, acc_kv.to(kv_ptr.dtype.element_ty))
    tl.store(ksum_ptr + pid * D + offs_d, acc_ks)


@triton.jit
def _sana_linear_attn_out_kernel(
    qkv_ptr,
    kv_ptr,
    ksum_ptr,
    out_ptr,
    S,
    stride_b,
    stride_s,
    stride_ob,
    stride_os,
    H: tl.constexpr,
    D: tl.constexpr,
    BLOCK_S: tl.constexpr,
):
    pid_s = tl.program_id(0)
    pid_bh = tl.program_id(1)
    b = pid_bh // H
    h = pid_bh % H
    offs_d = tl.arange(0, D)
    offs_s = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)
    mask_s = offs_s < S

    kv = tl.load(kv_ptr + pid_bh * D * D + offs_d[:, None] * D + offs_d[None, :])
    ks = tl.load(ksum_ptr + pid_bh * D + offs_d)

    base_q = qkv_ptr + b * stride_b + h * D
    q = tl.load(
        base_q + offs_s[:, None] * stride_s + offs_d[None, :],
        mask=mask_s[:, None],
        other=0.0,
    )
    q_relu = tl.maximum(q, 0.0)
    num = tl.dot(q_relu, kv, out_dtype=tl.float32)
    den = tl.sum(q_relu.to(tl.float32) * ks[None, :], axis=1, keep_dims=True)
    den = tl.maximum(den, 1e-6)
    out = (num / den).to(out_ptr.dtype.element_ty)

    base_o = out_ptr + b * stride_ob + h * D
    tl.store(
        base_o + offs_s[:, None] * stride_os + offs_d[None, :],
        out,
        mask=mask_s[:, None],
    )


def can_use_sana_linear_attention_triton(
    qkv: torch.Tensor,
    num_heads: int,
    head_dim: int,
) -> bool:
    if (
        not qkv.is_cuda
        or torch.version.hip is not None
        or not current_arch().is_sm(9, 0)
        or qkv.ndim != 3
        or qkv.dtype not in (torch.bfloat16, torch.float16)
        or qkv.stride(-1) != 1
        or head_dim not in _SUPPORTED_HEAD_DIMS
        or qkv.shape[2] != 3 * num_heads * head_dim
        or qkv.shape[0] <= 0
        or qkv.shape[1] <= 0
    ):
        return False
    mode = 1 if qkv.shape[1] <= 2048 else 2
    key = (mode, num_heads, head_dim, qkv.dtype)
    if torch.cuda.is_current_stream_capturing() and key not in _WARMED_KEYS:
        return False
    return True


def sana_linear_attention_packed_qkv(
    qkv: torch.Tensor,
    num_heads: int,
    head_dim: int,
) -> torch.Tensor:
    B, S, _ = qkv.shape
    inner_dim = num_heads * head_dim
    out = torch.empty((B, S, inner_dim), device=qkv.device, dtype=qkv.dtype)
    if S <= 2048:
        key = (1, num_heads, head_dim, qkv.dtype)
        _sana_linear_attn_1pass_kernel[(B * num_heads,)](
            qkv,
            out,
            S,
            qkv.stride(0),
            qkv.stride(1),
            out.stride(0),
            out.stride(1),
            H=num_heads,
            D=head_dim,
            BLOCK_S=128,
            num_warps=4,
        )
        _WARMED_KEYS.add(key)
    else:
        key = (2, num_heads, head_dim, qkv.dtype)
        kv = torch.empty(
            (B * num_heads, head_dim, head_dim), device=qkv.device, dtype=qkv.dtype
        )
        ks = torch.empty(
            (B * num_heads, head_dim), device=qkv.device, dtype=torch.float32
        )
        _sana_linear_attn_kv_kernel[(B * num_heads,)](
            qkv,
            kv,
            ks,
            S,
            qkv.stride(0),
            qkv.stride(1),
            H=num_heads,
            D=head_dim,
            BLOCK_S=128,
            num_warps=4,
        )
        _sana_linear_attn_out_kernel[(triton.cdiv(S, 128), B * num_heads)](
            qkv,
            kv,
            ks,
            out,
            S,
            qkv.stride(0),
            qkv.stride(1),
            out.stride(0),
            out.stride(1),
            H=num_heads,
            D=head_dim,
            BLOCK_S=128,
            num_warps=4,
        )
        _WARMED_KEYS.add(key)
    return out


__all__ = [
    "can_use_sana_linear_attention_triton",
    "sana_linear_attention_packed_qkv",
]
