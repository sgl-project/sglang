from __future__ import annotations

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
    offsets = (row * HC + heads[:, None]) * HS + cols[None, :]
    mask = cols[None, :] < HS
    residual_values = tl.load(residual + offsets, mask=mask, other=0.0).to(tl.float32)
    combined = residual_values + block[None, :] * gates[:, None]
    tl.store(out + offsets, combined, mask=mask)


def hc_combine_triton(
    block_output: torch.Tensor,
    residual: torch.Tensor,
    normed_residual: torch.Tensor,
    inject_weight: torch.Tensor,
    out: torch.Tensor,
    hc_count: int,
) -> None:
    rows, hidden_size = block_output.shape
    if hc_count <= 0 or hc_count & (hc_count - 1):
        raise ValueError("HC combine requires a power-of-two hc_count")
    if (
        residual.shape != (rows, hc_count * hidden_size)
        or normed_residual.shape != residual.shape
    ):
        raise ValueError("incompatible HC combine input shapes")
    if inject_weight.shape != (hc_count, residual.shape[1]):
        raise ValueError("incompatible HC combine weight shape")
    if out.shape != residual.shape or out.dtype != residual.dtype:
        raise ValueError("out must match residual shape and dtype")
    for tensor in (block_output, residual, normed_residual, inject_weight, out):
        if tensor.device != residual.device or not tensor.is_contiguous():
            raise ValueError("HC combine requires contiguous tensors on one device")
    if not rows:
        return
    gates = F.linear(normed_residual, inject_weight)
    _combine_kernel[(rows * triton.cdiv(hidden_size, 512),)](
        block_output,
        residual,
        gates,
        out,
        HC=hc_count,
        HS=hidden_size,
        BLOCK=512,
        num_warps=2,
    )
