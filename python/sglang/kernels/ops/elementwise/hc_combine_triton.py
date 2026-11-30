from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _combine_kernel(
    block_output,
    residual,
    gate,
    out,
    HC: tl.constexpr,
    HS: tl.constexpr,
    HIDDEN: tl.constexpr,
    BLOCK: tl.constexpr,
):
    heads = tl.arange(0, HC)
    tiles = tl.cdiv(HS, BLOCK)
    task = tl.program_id(0)
    row = (task // tiles).to(tl.int64)
    cols = (task % tiles) * BLOCK + tl.arange(0, BLOCK)
    logits = tl.load(gate + row * HC + heads).to(tl.float32)
    gates = 2.0 * tl.sigmoid(logits * (1.0 / HC))
    block = tl.load(
        block_output + row * HS + cols,
        mask=cols < HS,
        other=0.0,
    ).to(tl.float32)
    offsets = row * HIDDEN + heads[:, None] * HS + cols[None, :]
    mask = cols[None, :] < HS
    residual_values = tl.load(residual + offsets, mask=mask, other=0.0).to(tl.float32)
    combined = residual_values + block[None, :] * gates[:, None]
    tl.store(out + offsets, combined, mask=mask)


def hc_combine_triton(
    block_output: torch.Tensor,
    residual: torch.Tensor,
    normed_residual: torch.Tensor,
    inject_weight: torch.Tensor,
    hc_count: int,
    hidden_size: int,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if block_output.shape[-1] != hidden_size:
        raise ValueError("block_output.shape[-1] must equal hidden_size")
    if residual.shape[-1] != hc_count * hidden_size:
        raise ValueError("residual.shape[-1] must equal hc_count * hidden_size")
    if normed_residual.shape != residual.shape:
        raise ValueError("normed_residual must have the same shape as residual")
    y = block_output.reshape(-1, hidden_size)
    r = residual.reshape(-1, hc_count * hidden_size)
    n = normed_residual.reshape(-1, hc_count * hidden_size)
    if y.shape[0] != r.shape[0]:
        raise ValueError("block_output and residual must have matching rows")
    if out is None:
        combined = torch.empty_like(r)
    else:
        if out.shape != residual.shape or out.dtype != residual.dtype:
            raise ValueError("out must match residual shape and dtype")
        combined = out.reshape(-1, hc_count * hidden_size)
    if r.shape[0] == 0:
        return out if out is not None else combined.reshape(residual.shape)

    gates = F.linear(n.float(), inject_weight.float())
    _combine_kernel[(r.shape[0] * triton.cdiv(hidden_size, 512),)](
        y,
        r,
        gates,
        combined,
        HC=hc_count,
        HS=hidden_size,
        HIDDEN=hc_count * hidden_size,
        BLOCK=512,
        num_warps=4,
    )
    return combined.reshape(residual.shape)
