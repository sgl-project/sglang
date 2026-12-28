# SPDX-License-Identifier: Apache-2.0
"""Fused small-M indexer head gate: ``(x.float() @ W.T) * scale`` in one launch.

The DSA indexer's ``_project_and_scale_head_gates`` is ``weights_proj(x.float()) * n_heads**-0.5``
with an FP32 ``weights_proj`` ([n_heads, hidden], 32 x 4096 for GLM-5.3-Flash). Under
``torch.compile`` + CUDA graphs at decode/verify sizes (M <= 16 rows) it runs as four kernels:
a BF16->FP32 copy of x, a cuBLAS SIMT sgemm with split-K 43, its splitKreduce and an FP32
multiply (~14 us on GB300 for 0.5 MB of weights). This kernel does the same math in one launch:
every product ``float(x[t, k]) * W[h, k]`` is an exact FP32 FMA (no TF32, as the SIMT sgemm),
summed in FP32, then multiplied by the FP32 scale. Only the FP32 summation order differs from
cuBLAS (accumulation-order class; not bit-exact).

Enabled by ``SGLANG_OPT_INDEXER_HEAD_GATE_FUSED=1`` (default off) for M <= 16.
"""

from __future__ import annotations

import os

import torch
import triton
import triton.language as tl

ENV = "SGLANG_OPT_INDEXER_HEAD_GATE_FUSED"
MAX_M = 16


def enabled() -> bool:
    return os.environ.get(ENV, "0").strip() not in ("", "0")


@triton.jit
def _head_gate_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    M,
    K,
    stride_xm,
    stride_wn,
    stride_om,
    scale,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    HEADS_PER_PROG: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_m = tl.arange(0, BLOCK_M)
    mask_m = offs_m < M
    for hh in tl.static_range(HEADS_PER_PROG):
        h = pid * HEADS_PER_PROG + hh
        acc = tl.zeros((BLOCK_M, BLOCK_K), dtype=tl.float32)
        for k0 in range(0, K, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K)
            mask_k = offs_k < K
            w = tl.load(w_ptr + h * stride_wn + offs_k, mask=mask_k, other=0.0)
            x = tl.load(
                x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :],
                mask=mask_m[:, None] & mask_k[None, :],
                other=0.0,
            ).to(tl.float32)
            acc += x * w[None, :].to(tl.float32)
        s = tl.sum(acc, axis=1)
        tl.store(out_ptr + offs_m * stride_om + h, s * scale, mask=mask_m)


# SGLANG_OPT_INDEXER_HEAD_GATE_UNROLL=1: the same kernel with K a constexpr and the K loop fully unrolled, so
# every weight / activation load of a program is issued up front instead of one dependent load per
# iteration (the rolled loop is load-latency bound: ~6.5 us for 32 programs x 8 iterations). The
# arithmetic (acc += x * w in the same k0 order, then tl.sum) is unchanged: bit-exact with the rolled kernel.
H26_UNROLL = os.environ.get("SGLANG_OPT_INDEXER_HEAD_GATE_UNROLL", "0").strip() not in ("", "0")


@triton.jit
def _head_gate_kernel_unrolled(
    x_ptr,
    w_ptr,
    out_ptr,
    M,
    stride_xm,
    stride_wn,
    stride_om,
    scale,
    K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    h = tl.program_id(0)
    offs_m = tl.arange(0, BLOCK_M)
    mask_m = offs_m < M
    acc = tl.zeros((BLOCK_M, BLOCK_K), dtype=tl.float32)
    for k0 in tl.static_range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        mask_k = offs_k < K
        w = tl.load(w_ptr + h * stride_wn + offs_k, mask=mask_k, other=0.0)
        x = tl.load(
            x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :],
            mask=mask_m[:, None] & mask_k[None, :],
            other=0.0,
        ).to(tl.float32)
        acc += x * w[None, :].to(tl.float32)
    s = tl.sum(acc, axis=1)
    tl.store(out_ptr + offs_m * stride_om + h, s * scale, mask=mask_m)


def fused_head_gate(x: torch.Tensor, weight: torch.Tensor, scale: float) -> torch.Tensor:
    """``(x.float() @ weight.float().T) * scale`` for x [M, K] (BF16/FP32), weight [N, K] FP32."""
    assert x.dim() == 2 and weight.dim() == 2 and x.shape[1] == weight.shape[1]
    m, k = x.shape
    n = weight.shape[0]
    x = x if x.stride(1) == 1 else x.contiguous()
    w = weight if weight.stride(1) == 1 else weight.contiguous()
    out = torch.empty((m, n), dtype=torch.float32, device=x.device)
    if m == 0:
        return out
    block_m = max(1, triton.next_power_of_2(m))
    hpp = 1
    if H26_UNROLL and k <= 8192:
        _head_gate_kernel_unrolled[(n,)](
            x,
            w,
            out,
            m,
            x.stride(0),
            w.stride(0),
            out.stride(0),
            float(scale),
            K=k,
            BLOCK_M=block_m,
            BLOCK_K=512 if block_m <= 8 else 256,
            num_warps=4,
        )
        return out
    _head_gate_kernel[(n // hpp,)](
        x,
        w,
        out,
        m,
        k,
        x.stride(0),
        w.stride(0),
        out.stride(0),
        float(scale),
        BLOCK_M=block_m,
        BLOCK_K=512 if block_m <= 8 else 256,
        HEADS_PER_PROG=hpp,
        num_warps=4,
    )
    return out
