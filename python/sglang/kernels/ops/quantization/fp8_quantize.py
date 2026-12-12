# Copyright (c) 2026 LightSeek Foundation
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

from __future__ import annotations

import math
from typing import Optional

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.quantization.fp8_utils import fp8_dtype_to_triton


@triton.jit
def _fp8_quantize_kernel(
    x_ptr,
    out_ptr,
    scale_inv,
    M,
    N,
    num_n_tiles,
    x_row_stride,
    out_row_stride,
    FP8_DTYPE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    pid_m = pid // num_n_tiles
    pid_n = pid % num_n_tiles
    m_idx = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = m_idx < M
    n_idx = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = n_idx < N
    mask = m_mask[:, None] & n_mask[None, :]

    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()

    x_off = m_idx[:, None] * x_row_stride + n_idx[None, :]
    x = tl.load(x_ptr + x_off, mask=mask, other=0.0)

    x_fp8 = (x.to(tl.float32) * scale_inv).to(FP8_DTYPE)
    x_fp8_bytes = x_fp8.to(tl.uint8, bitcast=True)

    out_off = m_idx[:, None] * out_row_stride + n_idx[None, :]
    tl.store(out_ptr + out_off, x_fp8_bytes, mask=mask)

    if ENABLE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


def _flatten_to_2d(x: torch.Tensor):
    """Flatten leading dims onto the row stride; returns (M, N, row_stride).

    Accepts contiguous tensors and last-dim slice views (e.g.
    ``kv[..., qk_nope:]``) where leading dims still pack onto a uniform row
    stride.
    """
    if x.ndim == 0:
        raise ValueError("fp8_quantize requires at least a 1D tensor")
    assert x.stride(-1) == 1, f"expected stride-1 inner dim, got stride={x.stride(-1)}"
    N = x.shape[-1]
    M = math.prod(x.shape[:-1])
    if M == 0 or N == 0:
        return M, N, N
    non_singleton = [
        (d, x.shape[d], x.stride(d)) for d in range(x.ndim - 1) if x.shape[d] > 1
    ]
    if not non_singleton:
        return 1, N, N
    row_stride = non_singleton[-1][2]
    for idx in range(len(non_singleton) - 1):
        d, _, stride = non_singleton[idx]
        next_d, next_size, next_stride = non_singleton[idx + 1]
        expected = next_size * next_stride
        if stride != expected:
            raise ValueError(
                f"cannot flatten dim {d}: stride={stride} but expected "
                f"shape[{next_d}]*stride[{next_d}]={expected}. "
                f"Tensor shape={tuple(x.shape)}, stride={tuple(x.stride())}."
            )
    return M, N, row_stride


def _rows_overlap_in_memory(
    x_start: int,
    x_row_stride_bytes: int,
    x_row_bytes: int,
    out_start: int,
    out_row_stride_bytes: int,
    out_row_bytes: int,
    M: int,
) -> bool:
    """Return True iff any accessed row of x overlaps any accessed row of out."""
    x_end = x_start + (M - 1) * x_row_stride_bytes + x_row_bytes
    out_end = out_start + (M - 1) * out_row_stride_bytes + out_row_bytes
    if x_end <= out_start or out_end <= x_start:
        return False
    if M == 1:
        return True
    # Closed-form O(1) check when both views share a positive row byte stride
    # (e.g. interleaved columns in the same backing buffer) or when x is broadcast.
    if x_row_stride_bytes == out_row_stride_bytes or x_row_stride_bytes == 0:
        stride = out_row_stride_bytes
        delta = x_start - out_start
        lo = delta - out_row_bytes
        hi = delta + x_row_bytes
        k_min = (lo // stride) + 1
        k_max = (hi - 1) // stride
        k_lo = 0 if x_row_stride_bytes == 0 else -(M - 1)
        return max(k_min, k_lo) <= min(k_max, M - 1)
    # General case for distinct positive strides when bounding intervals intersect.
    i = 0
    j = 0
    while i < M and j < M:
        x_lo = x_start + i * x_row_stride_bytes
        out_lo = out_start + j * out_row_stride_bytes
        if x_lo + x_row_bytes <= out_lo:
            i += (out_lo - (x_lo + x_row_bytes)) // x_row_stride_bytes + 1
        elif out_lo + out_row_bytes <= x_lo:
            j += (x_lo - (out_lo + out_row_bytes)) // out_row_stride_bytes + 1
        else:
            return True
    return False


def fp8_quantize(
    x: torch.Tensor,
    scale_inv: float = 1.0,
    out: Optional[torch.Tensor] = None,
    fp8_dtype: torch.dtype = torch.float8_e4m3fn,
    enable_pdl: bool = False,
) -> torch.Tensor:
    """Cast a BF16/FP16 tensor to FP8 with an optional per-tensor scale.

    Computes ``out = saturate((x * scale_inv) -> fp8)`` element-wise. When
    ``scale_inv == 1.0`` the multiply is dropped at compile time (pure cast).

    Args:
        x: BF16 or FP16 tensor. Must have stride(-1) == 1; leading dims must
           pack uniformly onto the row stride (true for contiguous tensors and
           for last-dim slice views like ``kv[..., qk_nope:]``).
        scale_inv: scalar multiplier applied before the cast (i.e. ``1/scale``).
        out: optional pre-allocated FP8 output. Same shape as ``x``.
        fp8_dtype: ``torch.float8_e4m3fn`` (default) or ``torch.float8_e5m2``.
        enable_pdl: opt into Programmatic Dependent Launch (Hopper+).

    Returns:
        FP8 tensor with the same shape as ``x``.
    """
    assert x.dtype in (
        torch.bfloat16,
        torch.float16,
    ), f"fp8_quantize input must be bf16/fp16, got {x.dtype}"
    assert fp8_dtype in (torch.float8_e4m3fn, torch.float8_e5m2)

    M, N, x_row_stride = _flatten_to_2d(x)

    if out is None:
        out = torch.empty(x.shape, dtype=fp8_dtype, device=x.device)
    else:
        assert (
            out.shape == x.shape and out.dtype == fp8_dtype and out.device == x.device
        )
    out_M, _, out_row_stride = _flatten_to_2d(out)
    assert out_M == M
    if M > 1 and N > 0 and out_row_stride < N:
        raise ValueError(
            f"output tensor rows overlap: row_stride={out_row_stride} < N={N}"
        )

    if M == 0 or N == 0:
        return out

    if _rows_overlap_in_memory(
        x.data_ptr(),
        x_row_stride * x.element_size(),
        N * x.element_size(),
        out.data_ptr(),
        out_row_stride * out.element_size(),
        N * out.element_size(),
        M,
    ):
        raise ValueError("input and output tensors must not overlap in memory")

    fp8_dtype_const = fp8_dtype_to_triton(fp8_dtype)

    block_n = min(triton.next_power_of_2(N), 1024)
    if M <= 2048:
        block_m = 4
    elif M <= 16384:
        block_m = 16
    else:
        block_m = 32
    block_m = min(block_m, max(1, 16384 // block_n))
    num_warps = 4
    num_stages = 2

    # Flatten the 2D tile grid into grid.x so very wide tensors never exceed
    # CUDA's 65,535 grid.y limit, and pass num_n_tiles from host to avoid
    # signed int32 cdiv overflow inside the kernel.
    num_n_tiles = triton.cdiv(N, block_n)
    grid = (triton.cdiv(M, block_m) * num_n_tiles,)

    # launch_pdl is NVIDIA-only; the HIP backend rejects unknown kwargs.
    extra_kwargs = {"launch_pdl": True} if enable_pdl else {}

    _fp8_quantize_kernel[grid](
        x,
        out.view(torch.uint8),
        scale_inv,
        M,
        N,
        num_n_tiles,
        x_row_stride,
        out_row_stride,
        FP8_DTYPE=fp8_dtype_const,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        ENABLE_PDL=enable_pdl,
        num_warps=num_warps,
        num_stages=num_stages,
        **extra_kwargs,
    )
    return out
