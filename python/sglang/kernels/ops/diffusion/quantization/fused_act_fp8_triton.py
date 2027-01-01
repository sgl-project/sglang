# SPDX-License-Identifier: Apache-2.0
"""Fused activation + dynamic per-token FP8 quantization kernels for AMD gfx950.

Eliminates intermediate BF16 HBM round-trips and standalone per_token_quant_hip
launches before Online FP8 GEMMs on MiniMax-H3 (SwiGLU -> fc2) and Wan2.2
(GELU-tanh -> ff2).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_FP8_MAX = tl.constexpr(448.0)


@triton.jit
def _swiglu_per_token_fp8_kernel(
    x_ptr,
    q_ptr,
    scale_ptr,
    stride_xm,
    stride_qm,
    N: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Fused silu(gate) * up + dynamic per-token E4M3FN FP8 quantization.

    Input ``x`` has shape ``[M, 2 * N]`` with ``gate = x[:, :N]``, ``up = x[:, N:]``.
    Outputs ``q`` ``[M, N]`` float8_e4m3fn and ``scale`` ``[M, 1]`` float32.
    """
    row = tl.program_id(0).to(tl.int64)
    x_row = x_ptr + row * stride_xm
    q_row = q_ptr + row * stride_qm

    # Pass 1: compute SwiGLU and track row absmax (single pass when N <= BLOCK_N)
    if BLOCK_N >= N:
        offs = tl.arange(0, BLOCK_N)
        mask = offs < N
        gate = tl.load(x_row + offs, mask=mask, other=0.0).to(tl.float32)
        up = tl.load(x_row + N + offs, mask=mask, other=0.0).to(tl.float32)
        val = (gate * tl.sigmoid(gate)) * up
        amax = tl.max(tl.abs(val), axis=0)
        scale = tl.maximum(amax / _FP8_MAX, 1e-12)
        inv_scale = 1.0 / scale
        qval = tl.clamp(val * inv_scale, -_FP8_MAX, _FP8_MAX).to(tl.float8e4nv)
        tl.store(q_row + offs, qval, mask=mask)
        tl.store(scale_ptr + row, scale)
    else:
        amax = 0.0
        for start in range(0, N, BLOCK_N):
            offs = start + tl.arange(0, BLOCK_N)
            mask = offs < N
            gate = tl.load(x_row + offs, mask=mask, other=0.0).to(tl.float32)
            up = tl.load(x_row + N + offs, mask=mask, other=0.0).to(tl.float32)
            val = (gate * tl.sigmoid(gate)) * up
            amax = tl.maximum(amax, tl.max(tl.abs(val), axis=0))
        scale = tl.maximum(amax / _FP8_MAX, 1e-12)
        inv_scale = 1.0 / scale
        tl.store(scale_ptr + row, scale)
        for start in range(0, N, BLOCK_N):
            offs = start + tl.arange(0, BLOCK_N)
            mask = offs < N
            gate = tl.load(x_row + offs, mask=mask, other=0.0).to(tl.float32)
            up = tl.load(x_row + N + offs, mask=mask, other=0.0).to(tl.float32)
            val = (gate * tl.sigmoid(gate)) * up
            qval = tl.clamp(val * inv_scale, -_FP8_MAX, _FP8_MAX).to(tl.float8e4nv)
            tl.store(q_row + offs, qval, mask=mask)


@triton.jit
def _gelu_tanh_per_token_fp8_kernel(
    x_ptr,
    bias_ptr,
    q_ptr,
    scale_ptr,
    stride_xm,
    stride_qm,
    N: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    """Fused optional bias + approximate GELU (tanh) + dynamic per-token FP8 quant.

    Input ``x`` has shape ``[M, N]``; when ``HAS_BIAS`` is True, adds 1D ``bias`` ``[N]``
    in FP32 registers before GELU so bias-free FlyDSL 8-wave GEMMs pay zero epilogue cost.
    Outputs ``q`` ``[M, N]`` float8_e4m3fn and ``scale`` ``[M, 1]`` float32.
    """
    row = tl.program_id(0).to(tl.int64)
    x_row = x_ptr + row * stride_xm
    q_row = q_ptr + row * stride_qm
    k0 = 0.7978845608028654  # sqrt(2 / pi)
    k1 = 0.044715

    if BLOCK_N >= N:
        offs = tl.arange(0, BLOCK_N)
        mask = offs < N
        v = tl.load(x_row + offs, mask=mask, other=0.0).to(tl.float32)
        if HAS_BIAS:
            v = v + tl.load(bias_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        inner = k0 * (v + k1 * v * v * v)
        # tanh(x) = 2 * sigmoid(2x) - 1
        t = 2.0 * tl.sigmoid(2.0 * inner) - 1.0
        val = 0.5 * v * (1.0 + t)
        amax = tl.max(tl.abs(val), axis=0)
        scale = tl.maximum(amax / _FP8_MAX, 1e-12)
        inv_scale = 1.0 / scale
        qval = tl.clamp(val * inv_scale, -_FP8_MAX, _FP8_MAX).to(tl.float8e4nv)
        tl.store(q_row + offs, qval, mask=mask)
        tl.store(scale_ptr + row, scale)
    else:
        amax = 0.0
        for start in range(0, N, BLOCK_N):
            offs = start + tl.arange(0, BLOCK_N)
            mask = offs < N
            v = tl.load(x_row + offs, mask=mask, other=0.0).to(tl.float32)
            if HAS_BIAS:
                v = v + tl.load(bias_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            inner = k0 * (v + k1 * v * v * v)
            t = 2.0 * tl.sigmoid(2.0 * inner) - 1.0
            val = 0.5 * v * (1.0 + t)
            amax = tl.maximum(amax, tl.max(tl.abs(val), axis=0))
        scale = tl.maximum(amax / _FP8_MAX, 1e-12)
        inv_scale = 1.0 / scale
        tl.store(scale_ptr + row, scale)
        for start in range(0, N, BLOCK_N):
            offs = start + tl.arange(0, BLOCK_N)
            mask = offs < N
            v = tl.load(x_row + offs, mask=mask, other=0.0).to(tl.float32)
            if HAS_BIAS:
                v = v + tl.load(bias_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            inner = k0 * (v + k1 * v * v * v)
            t = 2.0 * tl.sigmoid(2.0 * inner) - 1.0
            val = 0.5 * v * (1.0 + t)
            qval = tl.clamp(val * inv_scale, -_FP8_MAX, _FP8_MAX).to(tl.float8e4nv)
            tl.store(q_row + offs, qval, mask=mask)


def silu_mul_per_token_fp8(hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.dtype]:
    """Fused SwiGLU + dynamic per-token FP8 quant for MiniMax-H3 fc1 -> fc2."""
    orig_shape = hidden.shape
    orig_dtype = hidden.dtype
    x2d = hidden.reshape(-1, orig_shape[-1])
    if not x2d.is_contiguous():
        x2d = x2d.contiguous()
    M, N2 = x2d.shape
    N = N2 // 2
    q = torch.empty((M, N), dtype=torch.float8_e4m3fn, device=x2d.device)
    scale = torch.empty((M, 1), dtype=torch.float32, device=x2d.device)
    # Single-pass when N <= 16384 (MiniMax-H3 N=14336 fits in 16384 with num_warps=8!)
    block_n = min(triton.next_power_of_2(N), 16384)
    num_warps = 8 if block_n >= 4096 else 4
    _swiglu_per_token_fp8_kernel[(M,)](
        x2d,
        q,
        scale,
        x2d.stride(0),
        q.stride(0),
        N=N,
        BLOCK_N=block_n,
        num_warps=num_warps,
    )
    return q.view(*orig_shape[:-1], N), scale, orig_dtype


def gelu_tanh_per_token_fp8(
    hidden: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.dtype]:
    """Fused optional bias + approximate GELU (tanh) + dynamic per-token FP8 quant."""
    orig_shape = hidden.shape
    orig_dtype = hidden.dtype
    x2d = hidden.reshape(-1, orig_shape[-1])
    if not x2d.is_contiguous():
        x2d = x2d.contiguous()
    M, N = x2d.shape
    q = torch.empty((M, N), dtype=torch.float8_e4m3fn, device=x2d.device)
    scale = torch.empty((M, 1), dtype=torch.float32, device=x2d.device)
    has_bias = bias is not None
    b_in = bias.contiguous() if has_bias else x2d
    # Wan2.2 N=13824 fits in single-pass BLOCK_N=16384 with num_warps=8!
    block_n = min(triton.next_power_of_2(N), 16384)
    num_warps = 8 if block_n >= 4096 else 4
    _gelu_tanh_per_token_fp8_kernel[(M,)](
        x2d,
        b_in,
        q,
        scale,
        x2d.stride(0),
        q.stride(0),
        N=N,
        BLOCK_N=block_n,
        HAS_BIAS=has_bias,
        num_warps=num_warps,
    )
    return q.view(*orig_shape[:-1], N), scale, orig_dtype
