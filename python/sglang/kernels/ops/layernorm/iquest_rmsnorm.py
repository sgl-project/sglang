"""Fused FP32-variance RMSNorm Triton kernel for IQuest-Q1.

Matches eager ``(weight * (x.float() * rsqrt(mean(x.float() ** 2) + eps))).to(x.dtype)``
in a single launch, including non-contiguous 2D/3D QKV head slices and mixed
FP32-input / BF16-weight calls from the MTP draft head.
"""

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


@triton.jit(do_not_specialize=["n_rows", "stride_t", "stride_h"])
def _iquest_rmsnorm_kernel(
    x,
    w,
    y,
    n_rows,
    stride_t,
    stride_h,
    H: tl.constexpr,
    N: tl.constexpr,
    EPS: tl.constexpr,
    INV_N: tl.constexpr,
    R: tl.constexpr,
    BW: tl.constexpr,
    LOG_BW: tl.constexpr,
    K: tl.constexpr,
    CH: tl.constexpr,
):
    rows = tl.program_id(0).to(tl.int64) * R + tl.arange(0, R)
    live = rows < n_rows
    base = (rows // H) * stride_t + (rows % H) * stride_h

    # Match PyTorch CUDA Reduce.cuh summation order: each of BW lanes accumulates
    # 4-element vectors strided by BW into 4 lane accumulators, combines them as
    # ((a0 + a1) + a2) + a3, then folds across lanes in halving tree order.
    # Indexing lanes by bit-reversed position turns the halving fold into
    # adjacent-pair reductions with tl.split.
    j = tl.arange(0, BW * 4)
    p = j // 4
    t = (p & 1) << (LOG_BW - 1)
    for b in tl.static_range(1, LOG_BW):
        t += ((p >> b) & 1) << (LOG_BW - 1 - b)
    first = t * 4 + j % 4

    acc = tl.zeros([R, BW * 4], tl.float32)
    for k in tl.static_range(K):
        e = first + k * BW * 4
        v = tl.load(
            x + base[:, None] + e[None, :],
            live[:, None] & (e[None, :] < N),
            0.0,
        ).to(tl.float32)
        acc += v * v

    even, odd = tl.split(acc.reshape(R, BW * 2, 2))
    a0, a2 = tl.split(even.reshape(R, BW, 2))
    a1, a3 = tl.split(odd.reshape(R, BW, 2))
    s = ((a0 + a1) + a2) + a3
    for level in tl.static_range(LOG_BW):
        lo, hi = tl.split(s.reshape(R, BW >> (level + 1), 2))
        s = lo + hi

    r = libdevice.rsqrt(s * INV_N + EPS)
    d = tl.arange(0, CH)
    for c in tl.static_range(N // CH):
        col = d + c * CH
        col_mask = live[:, None] & (col[None, :] < N)
        xv = tl.load(x + base[:, None] + col[None, :], col_mask, 0.0).to(tl.float32)
        wv = tl.load(w + col, col < N, 0.0).to(tl.float32)
        tl.store(
            y + rows[:, None] * N + col[None, :],
            wv[None, :] * (xv * r),
            col_mask,
        )


def can_use_iquest_rmsnorm(x: torch.Tensor, weight: torch.Tensor) -> bool:
    """Return whether ``iquest_rmsnorm`` supports the given input and weight."""
    if not (
        x.is_cuda
        and weight.device == x.device
        and x.dtype in _SUPPORTED_DTYPES
        and weight.dtype in _SUPPORTED_DTYPES
        and weight.ndim == 1
        and weight.is_contiguous()
    ):
        return False
    n = weight.shape[0]
    if x.ndim == 0 or x.shape[-1] != n or n == 0 or n % 128 != 0:
        return False
    if x.is_contiguous():
        return True
    if x.ndim == 2 and x.stride(1) == 1:
        return True
    if x.ndim == 3 and x.stride(2) == 1:
        return True
    return False


def iquest_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Compute FP32-variance RMSNorm in one Triton launch.

    Supports contiguous tensors of any rank >= 1, strided 2D tensors with unit
    last stride, and strided 3D ``[T, H, D]`` head views (such as Q/K slices of
    packed QKV) with unit last stride.
    """
    assert can_use_iquest_rmsnorm(x, weight), (
        f"Unsupported inputs for iquest_rmsnorm: x=({tuple(x.shape)}, "
        f"stride={x.stride()}, dtype={x.dtype}, device={x.device}), "
        f"weight=({tuple(weight.shape)}, dtype={weight.dtype}, device={weight.device})"
    )
    y = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    if x.numel() == 0:
        return y

    n = weight.shape[0]
    if x.is_contiguous():
        rows, heads, stride_t, stride_h = x.numel() // n, 1, n, 0
    elif x.ndim == 2:
        rows, heads, stride_t, stride_h = x.shape[0], 1, x.stride(0), 0
    else:
        rows = x.shape[0] * x.shape[1]
        heads = x.shape[1]
        stride_t = x.stride(0)
        stride_h = x.stride(1)

    # Match PyTorch ReduceConfig::set_block_dimension for FP32 vec4 reduction.
    width = min(
        1 << (min(n // 4, 512).bit_length() - 1),
        512 // min(1 << (rows.bit_length() - 1), 16),
    )
    block_rows = 1 if n >= 1024 else 4
    _iquest_rmsnorm_kernel[(triton.cdiv(rows, block_rows),)](
        x,
        weight,
        y,
        rows,
        stride_t,
        stride_h,
        H=heads,
        N=n,
        EPS=eps,
        INV_N=1.0 / n,
        R=block_rows,
        BW=width,
        LOG_BW=width.bit_length() - 1,
        K=triton.cdiv(n // 4, width),
        CH=min(n & -n, 1024),
        num_warps=4,
        # Disable FMA fusion so intermediate products round identically to eager PyTorch.
        enable_fp_fusion=False,
    )
    return y
