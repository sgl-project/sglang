"""M<=3 bf16 GEMV for Inkling decode projections on gfx1151.

One weight tile serves all input rows. The split-K partials are reduced by a
separate kernel so CUDA graph replay never resets atomic counters.
"""

import torch
import triton
import triton.language as tl

from sglang.srt.utils import use_gfx115_kernels

_BLOCK_N = 64
_BLOCK_K = 256
_ALLOWED_SHAPES = {(8600, 2304), (2304, 3072)}


def applies(x: torch.Tensor, weight: torch.Tensor, max_m: int = 3) -> bool:
    shape = tuple(weight.shape)
    return (
        use_gfx115_kernels()
        and x.dim() == 2
        and 1 <= x.shape[0] <= max_m
        and x.dtype == torch.bfloat16
        and x.is_contiguous()
        and weight.dtype == torch.bfloat16
        and shape in _ALLOWED_SHAPES
        and weight.stride(1) == 1
    )


@triton.jit
def _gemv_split_k_kernel(
    x_ptr,
    w_ptr,
    part_ptr,
    out_ptr,
    stride_wn,
    n,
    N: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SPLIT_K: tl.constexpr,
    MASK_N: tl.constexpr,
    M: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    if MASK_N:
        w = tl.load(
            w_ptr + offs_n[:, None] * stride_wn + offs_k[None, :],
            mask=offs_n[:, None] < n,
            other=0.0,
        )
    else:
        w = tl.load(w_ptr + offs_n[:, None] * stride_wn + offs_k[None, :])
    for m in tl.static_range(M):
        x = tl.load(x_ptr + m * tl.num_programs(1) * BLOCK_K + offs_k)
        acc = tl.sum(w.to(tl.float32) * x[None, :].to(tl.float32), axis=1)
        tl.store(
            part_ptr + (m * SPLIT_K + pid_k) * N + offs_n,
            acc,
            mask=offs_n < n,
        )


@triton.jit
def _reduce_kernel(
    part_ptr,
    out_ptr,
    n,
    N: tl.constexpr,
    SPLIT_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
    M: tl.constexpr,
):
    pid_n = tl.program_id(0)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    for m in tl.static_range(M):
        total = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for s in tl.static_range(SPLIT_K):
            total += tl.load(
                part_ptr + (m * SPLIT_K + s) * N + offs_n,
                mask=offs_n < n,
                other=0.0,
                cache_modifier=".cg",
            )
        tl.store(out_ptr + m * n + offs_n, total.to(tl.bfloat16), mask=offs_n < n)


def gemv(x: torch.Tensor, weight: torch.Tensor, bias=None) -> torch.Tensor:
    assert bias is None, "prototype handles the bias-free Inkling projections"
    n, k = weight.shape
    split_k = k // _BLOCK_K
    grid_n = triton.cdiv(n, _BLOCK_N)
    m = x.shape[0]
    partial = torch.empty((m * split_k, n), dtype=torch.float32, device=x.device)
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    _gemv_split_k_kernel[(grid_n, split_k)](
        x,
        weight,
        partial,
        out,
        weight.stride(0),
        n,
        N=n,
        BLOCK_N=_BLOCK_N,
        BLOCK_K=_BLOCK_K,
        SPLIT_K=split_k,
        MASK_N=n % _BLOCK_N != 0,
        M=m,
        num_warps=8,
    )
    _reduce_kernel[(grid_n,)](
        partial,
        out,
        n,
        N=n,
        SPLIT_K=split_k,
        BLOCK_N=_BLOCK_N,
        M=m,
        num_warps=8,
    )
    return out
