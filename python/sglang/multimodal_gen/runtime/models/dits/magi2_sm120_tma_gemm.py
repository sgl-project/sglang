# SPDX-License-Identifier: Apache-2.0
"""SM120 persistent Triton TMA BF16 GEMM (+ in-register SwiGLU7).

Opt-in via ``SGLANG_MAGI2_SM120_TMA_GEMM=1`` (default off).
Sustains high BF16 tensor-core throughput on SM120 Blackwell
and eliminates the ``[T, 2*I]`` HBM intermediate on gated SwiGLU7 Dense MLP projections.
"""

from __future__ import annotations

import os
from typing import Optional

import torch
import triton
import triton.language as tl

ENV_ENABLE_SM120_TMA_GEMM = "SGLANG_MAGI2_SM120_TMA_GEMM"
SWIGLU7_LIMIT = 7.0
SWIGLU7_ALPHA = 1.702

_TMA_ALLOCATOR_INSTALLED = False


def is_sm120_tma_gemm_enabled() -> bool:
    return os.environ.get(ENV_ENABLE_SM120_TMA_GEMM, "0").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def _ensure_triton_allocator() -> None:
    global _TMA_ALLOCATOR_INSTALLED
    if _TMA_ALLOCATOR_INSTALLED:
        return

    def _alloc(size: int, alignment: int, stream: Optional[int]):
        return torch.empty(size, device="cuda", dtype=torch.int8)

    triton.set_allocator(_alloc)
    _TMA_ALLOCATOR_INSTALLED = True


@triton.jit
def _tile_coords(tile, mtiles, ntiles: tl.constexpr, GROUP: tl.constexpr):
    group_tiles = GROUP * ntiles
    group = tile // group_tiles
    first = group * GROUP
    height = tl.minimum(mtiles - first, GROUP)
    rem = tile - group * group_tiles
    return first + rem % height, rem // height


@triton.jit
def _persistent_bf16_gemm_kernel(
    x_ptr,
    w_ptr,
    y_ptr,
    rows,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GROUP: tl.constexpr,
    STRIDE: tl.constexpr,
):
    X = tl.make_tensor_descriptor(
        x_ptr, shape=[rows, K], strides=[K, 1], block_shape=[BM, BK]
    )
    W = tl.make_tensor_descriptor(
        w_ptr, shape=[N, K], strides=[K, 1], block_shape=[BN, BK]
    )
    mtiles = tl.cdiv(rows, BM)
    ntiles: tl.constexpr = N // BN
    for tile in range(tl.program_id(0), mtiles * ntiles, STRIDE):
        tm, tn = _tile_coords(tile, mtiles, ntiles, GROUP)
        z = tl.zeros((BM, BN), dtype=tl.float32)
        for i in range(K // BK):
            a = X.load([tm * BM, i * BK])
            b = W.load([tn * BN, i * BK])
            z = tl.dot(a, tl.trans(b), z)
        rr = tm * BM + tl.arange(0, BM)
        cc = tn * BN + tl.arange(0, BN)
        off = rr.to(tl.int64)[:, None] * N + cc[None, :]
        tl.store(
            y_ptr + off, z.to(tl.bfloat16), (rr < rows)[:, None], cache_modifier=".cs"
        )


@triton.jit
def _persistent_bf16_swiglu7_gemm_kernel(
    x_ptr,
    w_ptr,
    y_ptr,
    rows,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GROUP: tl.constexpr,
    STRIDE: tl.constexpr,
    LIMIT: tl.constexpr,
    ALPHA: tl.constexpr,
):
    """Persistent TMA BF16 GEMM + in-register interleaved SwiGLU7 (zero [T, 2*I] HBM)."""
    X = tl.make_tensor_descriptor(
        x_ptr, shape=[rows, K], strides=[K, 1], block_shape=[BM, BK]
    )
    W = tl.make_tensor_descriptor(
        w_ptr, shape=[N, K], strides=[K, 1], block_shape=[BN, BK]
    )
    mtiles = tl.cdiv(rows, BM)
    ntiles: tl.constexpr = N // BN
    half_n: tl.constexpr = N // 2
    half_bn: tl.constexpr = BN // 2
    for tile in range(tl.program_id(0), mtiles * ntiles, STRIDE):
        tm, tn = _tile_coords(tile, mtiles, ntiles, GROUP)
        z = tl.zeros((BM, BN), dtype=tl.float32)
        for i in range(K // BK):
            a = X.load([tm * BM, i * BK])
            b = W.load([tn * BN, i * BK])
            z = tl.dot(a, tl.trans(b), z)
        z2 = tl.reshape(z, (BM, half_bn, 2))
        gate, up = tl.split(z2)
        gate = tl.minimum(gate, LIMIT)
        up = tl.maximum(tl.minimum(up, LIMIT), -LIMIT)
        act = gate * tl.sigmoid(ALPHA * gate) * (up + 1.0)
        rr = tm * BM + tl.arange(0, BM)
        cc = tn * half_bn + tl.arange(0, half_bn)
        off = rr.to(tl.int64)[:, None] * half_n + cc[None, :]
        tl.store(
            y_ptr + off, act.to(tl.bfloat16), (rr < rows)[:, None], cache_modifier=".cs"
        )


def persistent_bf16_linear(
    x: torch.Tensor, w: torch.Tensor, bias: Optional[torch.Tensor] = None
) -> torch.Tensor:
    """SM120 persistent TMA BF16 GEMM (x @ w.T + bias) with automatic fallback to F.linear."""
    if (
        not x.is_cuda
        or not w.is_cuda
        or w.device != x.device
        or x.ndim != 2
        or w.ndim != 2
        or x.dtype != torch.bfloat16
        or w.dtype != torch.bfloat16
        or torch.cuda.get_device_capability(x.device) != (12, 0)
    ):
        return torch.nn.functional.linear(x, w, bias)
    rows, K = x.shape
    N, wK = w.shape
    if wK != K or K <= 0 or N <= 0 or K % 64 != 0 or N % 256 != 0 or rows < 2048:
        return torch.nn.functional.linear(x, w, bias)
    x_c = x.contiguous()
    w_c = w.contiguous()
    if (x_c.data_ptr() & 15) != 0 or (w_c.data_ptr() & 15) != 0:
        return torch.nn.functional.linear(x, w, bias)
    _ensure_triton_allocator()
    sms = torch.cuda.get_device_properties(x.device).multi_processor_count
    out = torch.empty((rows, N), dtype=torch.bfloat16, device=x.device)
    _persistent_bf16_gemm_kernel[(sms,)](
        x_c,
        w_c,
        out,
        rows,
        N,
        K,
        BM=128,
        BN=256,
        BK=64,
        GROUP=8,
        STRIDE=sms,
        num_warps=8,
        num_stages=3,
    )
    if bias is not None:
        out.add_(bias)
    return out


def persistent_bf16_swiglu7_linear(
    x: torch.Tensor, w: torch.Tensor, bias: Optional[torch.Tensor] = None
) -> torch.Tensor:
    """SM120 persistent TMA BF16 GEMM + in-register interleaved SwiGLU7 (zero [M, 2*I] HBM write)."""
    if (
        bias is not None
        or not x.is_cuda
        or x.ndim != 2
        or w.ndim != 2
        or x.dtype != torch.bfloat16
        or w.dtype != torch.bfloat16
        or torch.cuda.get_device_capability(x.device) != (12, 0)
    ):
        z = torch.nn.functional.linear(x, w, bias).float()
        g = z[..., 0::2].clamp(max=SWIGLU7_LIMIT)
        u = z[..., 1::2].clamp(-SWIGLU7_LIMIT, SWIGLU7_LIMIT)
        return (g * torch.sigmoid(SWIGLU7_ALPHA * g) * (u + 1.0)).to(x.dtype)
    rows, K = x.shape
    N, wK = w.shape
    if wK != K or K <= 0 or N <= 0 or K % 64 != 0 or N % 256 != 0 or rows < 2048:
        z = torch.nn.functional.linear(x, w).float()
        g = z[..., 0::2].clamp(max=SWIGLU7_LIMIT)
        u = z[..., 1::2].clamp(-SWIGLU7_LIMIT, SWIGLU7_LIMIT)
        return (g * torch.sigmoid(SWIGLU7_ALPHA * g) * (u + 1.0)).to(x.dtype)
    x_c = x.contiguous()
    w_c = w.contiguous()
    if (x_c.data_ptr() & 15) != 0 or (w_c.data_ptr() & 15) != 0:
        z = torch.nn.functional.linear(x, w).float()
        g = z[..., 0::2].clamp(max=SWIGLU7_LIMIT)
        u = z[..., 1::2].clamp(-SWIGLU7_LIMIT, SWIGLU7_LIMIT)
        return (g * torch.sigmoid(SWIGLU7_ALPHA * g) * (u + 1.0)).to(x.dtype)
    _ensure_triton_allocator()
    sms = torch.cuda.get_device_properties(x.device).multi_processor_count
    out = torch.empty((rows, N // 2), dtype=torch.bfloat16, device=x.device)
    _persistent_bf16_swiglu7_gemm_kernel[(sms,)](
        x_c,
        w_c,
        out,
        rows,
        N,
        K,
        BM=128,
        BN=256,
        BK=64,
        GROUP=8,
        STRIDE=sms,
        ALPHA=SWIGLU7_ALPHA,
        LIMIT=SWIGLU7_LIMIT,
        num_warps=8,
        num_stages=3,
    )
    return out
