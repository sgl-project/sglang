from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _scaled_silu_kernel(values, scale, numel, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < numel
    value = tl.load(values + offsets, mask=mask, other=0.0).to(tl.float32) * scale
    tl.store(values + offsets, value * tl.sigmoid(value), mask=mask)


@triton.jit
def _mix_kernel(
    x,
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
    offsets = (row * HC + heads[:, None]) * HS + cols[None, :]
    mask = cols[None, :] < HS
    values = tl.load(x + offsets, mask=mask, other=0.0).to(tl.float32)
    gates = tl.load(gate + offsets, mask=mask, other=0.0).to(tl.float32)
    mixed = tl.sum(values * tl.sigmoid(gates), axis=0) * (1.0 / HC)
    tl.store(out + row * HS + cols, mixed, mask=cols < HS)


def hc_mix_triton(
    hyper_input_normed: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    hc_count: int,
    hidden_size: int,
) -> torch.Tensor:
    rows, hidden = hyper_input_normed.shape
    if hc_count <= 0 or hc_count & (hc_count - 1):
        raise ValueError("the MUSA HC mix kernel requires a power-of-two hc_count")
    if hidden != hc_count * hidden_size or not hyper_input_normed.is_contiguous():
        raise ValueError(
            "expected contiguous HC mix input with hc_count * hidden_size columns"
        )
    lowrank = w_down.shape[0]
    if w_down.shape != (lowrank, hidden) or w_up.shape != (hidden, lowrank):
        raise ValueError("HC mix weights have incompatible shapes")
    out = hyper_input_normed.new_empty((rows, hidden_size))
    if rows == 0:
        return out

    scaled = F.linear(hyper_input_normed, w_down)
    _scaled_silu_kernel[(triton.cdiv(scaled.numel(), 1024),)](
        scaled, 1.0 / hc_count, scaled.numel(), BLOCK=1024, num_warps=8
    )
    gates = F.linear(scaled, w_up)
    _mix_kernel[(rows * triton.cdiv(hidden_size, 512),)](
        hyper_input_normed,
        gates,
        out,
        HC=hc_count,
        HS=hidden_size,
        BLOCK=512,
        num_warps=2,
    )
    return out
