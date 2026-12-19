from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _grouped_gemma_rmsnorm_kernel(
    x,
    weight,
    out,
    rows,
    stride_x,
    stride_out,
    group_size: tl.constexpr,
    eps: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row_offsets = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    group = tl.program_id(1)
    cols = tl.arange(0, BLOCK_N)
    mask_c = cols < group_size
    offsets = group * group_size + cols
    values = tl.load(
        x + row_offsets[:, None] * stride_x + offsets[None, :],
        mask=(row_offsets[:, None] < rows) & mask_c[None, :],
        other=0.0,
    ).to(tl.float32)
    scale = tl.load(weight + offsets, mask=mask_c, other=0.0).to(tl.float32)
    variance = tl.sum(values * values, axis=1) * (1.0 / group_size)
    rstd = tl.rsqrt(variance + eps)
    tl.store(
        out + row_offsets[:, None] * stride_out + offsets[None, :],
        values * rstd[:, None] * (scale + 1.0)[None, :],
        mask=(row_offsets[:, None] < rows) & mask_c[None, :],
    )


def grouped_gemma_rmsnorm_triton(
    x: torch.Tensor,
    weight: torch.Tensor,
    group_size: int,
    eps: float,
    out: torch.Tensor,
) -> None:
    rows, hidden_size = x.shape
    if group_size <= 0 or hidden_size % group_size != 0:
        raise ValueError("hidden_size must be divisible by group_size")
    if x.dtype not in (torch.bfloat16, torch.float16):
        raise RuntimeError(f"Unsupported dtype {x.dtype}")
    if weight.shape != (hidden_size,) or weight.device != x.device:
        raise ValueError("weight must be a vector matching input.shape[-1]")
    if out.shape != x.shape or out.dtype != x.dtype or out.device != x.device:
        raise ValueError("out must match input shape, dtype and device")
    if x.stride(1) != 1 or out.stride(1) != 1 or not weight.is_contiguous():
        raise ValueError("grouped RMSNorm requires contiguous columns")
    if not rows:
        return

    block_m = 2
    block_n = triton.next_power_of_2(group_size)
    grid = (triton.cdiv(rows, block_m), hidden_size // group_size)
    _grouped_gemma_rmsnorm_kernel[grid](
        x,
        weight,
        out,
        rows,
        x.stride(0),
        out.stride(0),
        group_size=group_size,
        eps=eps,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        num_warps=16,
    )
