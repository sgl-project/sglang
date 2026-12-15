# SPDX-License-Identifier: Apache-2.0
"""Single-pass Triton dequantization for row-scaled E4M3 FP8 linear weights.

Replaces the two-pass eager sequence ``weight.to(dtype) * weight_scale.to(dtype).unsqueeze(1)``
with one global read of the FP8 weight and one write of the dequantized matrix.
Each element converts to ``dtype`` before multiplying by the ``dtype``-cast row
scale, matching the eager expression bit-for-bit across ``bfloat16``, ``float16``,
and ``float32``.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_SUPPORTED_DTYPES = {
    torch.bfloat16: 0,
    torch.float16: 1,
    torch.float32: 2,
}


@triton.jit
def _dequant_rowwise_fp8_weight_kernel(
    weight_ptr,
    scale_ptr,
    out_ptr,
    n_rows,
    n_cols,
    stride_w_row,
    stride_out_row,
    OUT_DTYPE: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0)
    col_blk = tl.program_id(1)
    offs = col_blk * BLOCK_K + tl.arange(0, BLOCK_K)
    mask = offs < n_cols
    w_raw = tl.load(
        weight_ptr + row.to(tl.int64) * stride_w_row + offs, mask=mask, other=0.0
    )
    s_raw = tl.load(scale_ptr + row)
    if OUT_DTYPE == 0:
        w = w_raw.to(tl.bfloat16)
        s = s_raw.to(tl.bfloat16)
        out = (w * s).to(tl.bfloat16)
    elif OUT_DTYPE == 1:
        w = w_raw.to(tl.float16)
        s = s_raw.to(tl.float16)
        out = (w * s).to(tl.float16)
    else:
        w = w_raw.to(tl.float32)
        s = s_raw.to(tl.float32)
        out = w * s
    tl.store(
        out_ptr + row.to(tl.int64) * stride_out_row + offs,
        out,
        mask=mask,
    )


def can_use_dequant_rowwise_fp8_weight(
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    dtype: torch.dtype,
) -> bool:
    return (
        weight.is_cuda
        and weight_scale.is_cuda
        and weight.dtype is torch.float8_e4m3fn
        and dtype in _SUPPORTED_DTYPES
        and weight.ndim == 2
        and weight_scale.ndim == 1
        and weight_scale.shape[0] == weight.shape[0]
        and weight.stride(1) == 1
        and weight_scale.is_contiguous()
        and not torch.compiler.is_compiling()
    )


def dequant_rowwise_fp8_weight(
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Dequantize a 2-D row-scaled ``float8_e4m3fn`` weight matrix in one pass."""
    if not can_use_dequant_rowwise_fp8_weight(weight, weight_scale, dtype):
        return weight.to(dtype) * weight_scale.to(dtype).unsqueeze(1)
    n_rows, n_cols = weight.shape
    out = torch.empty((n_rows, n_cols), dtype=dtype, device=weight.device)
    if n_rows == 0 or n_cols == 0:
        return out
    block_k = 1024 if n_cols >= 1024 else triton.next_power_of_2(max(n_cols, 16))
    grid = (n_rows, triton.cdiv(n_cols, block_k))
    with torch.get_device_module().device(weight.device):
        _dequant_rowwise_fp8_weight_kernel[grid](
            weight,
            weight_scale,
            out,
            n_rows,
            n_cols,
            weight.stride(0),
            out.stride(0),
            OUT_DTYPE=_SUPPORTED_DTYPES[dtype],
            BLOCK_K=block_k,
            num_warps=4,
        )
    return out


__all__ = [
    "can_use_dequant_rowwise_fp8_weight",
    "dequant_rowwise_fp8_weight",
]
