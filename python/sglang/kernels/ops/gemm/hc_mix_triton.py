from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _sigmoid_mul_kernel(
    values,
    gate,
    out,
    numel,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < numel
    value = tl.load(values + offsets, mask=mask, other=0.0).to(tl.float32)
    gate_value = tl.load(gate + offsets, mask=mask, other=0.0).to(tl.float32)
    tl.store(out + offsets, value * tl.sigmoid(gate_value), mask=mask)


@triton.jit
def _mix_kernel(
    x,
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
    offsets = row * HIDDEN + heads[:, None] * HS + cols[None, :]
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
    if hidden != hc_count * hidden_size:
        raise ValueError("hidden dimension must equal hc_count * hidden_size")
    lowrank = w_down.shape[0]
    if w_down.shape != (lowrank, hidden) or w_up.shape != (hidden, lowrank):
        raise ValueError("HC mix weights have incompatible shapes")
    out = torch.empty(
        (rows, hidden_size),
        dtype=hyper_input_normed.dtype,
        device=hyper_input_normed.device,
    )
    if rows == 0:
        return out

    scaled = F.linear(
        hyper_input_normed.float(),
        w_down.float(),
    ) * (1.0 / hc_count)
    gated = torch.empty_like(scaled)
    _sigmoid_mul_kernel[(triton.cdiv(scaled.numel(), 256),)](
        scaled,
        scaled,
        gated,
        numel=scaled.numel(),
        BLOCK=256,
        num_warps=4,
    )
    gates = F.linear(gated, w_up.float())
    _mix_kernel[(rows * triton.cdiv(hidden_size, 1024),)](
        hyper_input_normed,
        gates,
        out,
        HC=hc_count,
        HS=hidden_size,
        HIDDEN=hidden,
        BLOCK=1024,
        num_warps=4,
    )
    return out
