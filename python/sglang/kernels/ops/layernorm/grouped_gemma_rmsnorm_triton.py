from __future__ import annotations

from typing import Optional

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
        out + row_offsets[:, None] * stride_x + offsets[None, :],
        values * rstd[:, None] * (scale + 1.0)[None, :],
        mask=(row_offsets[:, None] < rows) & mask_c[None, :],
    )


def grouped_gemma_rmsnorm_triton(
    input: torch.Tensor,
    weight: torch.Tensor,
    group_size: int,
    eps: float = 1e-6,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    hidden_size = input.size(-1)
    if group_size <= 0 or hidden_size % group_size != 0:
        raise ValueError("hidden_size must be divisible by group_size")
    if input.dtype not in (torch.bfloat16, torch.float16):
        raise RuntimeError(f"Unsupported dtype {input.dtype}")
    if weight.shape != (hidden_size,) or weight.device != input.device:
        raise ValueError("weight must be a vector matching input.shape[-1]")

    x = input.reshape(-1, hidden_size)
    if out is None:
        y = torch.empty_like(x)
    else:
        if out.shape != input.shape or out.dtype != input.dtype:
            raise ValueError("out must match input shape and dtype")
        y = out.reshape(-1, hidden_size)
    if x.numel() == 0:
        return out if out is not None else y.reshape(input.shape)

    block_m = 2
    block_n = triton.next_power_of_2(group_size)
    grid = (triton.cdiv(x.shape[0], block_m), hidden_size // group_size)
    _grouped_gemma_rmsnorm_kernel[grid](
        x,
        weight,
        y,
        x.shape[0],
        x.stride(0),
        group_size=group_size,
        eps=eps,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        num_warps=16,
    )
    return y.reshape(input.shape)
