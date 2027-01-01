# SPDX-License-Identifier: Apache-2.0
"""Lossless 12-bit storage for MAGI-2 BF16 expert weights.

The exponents of one expert's weights span few values, so each weight keeps its
sign and mantissa (8 bits) plus a 4-bit distance below the expert's largest
exponent. Distances above 14 (about 0.03% of the weights) are listed separately
with their original bits. Unpacking restores every bit and reads less memory
than copying the BF16 weights would.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_BLOCK = 2048


@triton.jit
def _unpack_kernel(low, high, top, out, SIZE: tl.constexpr, BLOCK: tl.constexpr):
    expert = tl.program_id(1).to(tl.int64)
    start = expert * SIZE + tl.program_id(0) * BLOCK
    i = tl.arange(0, BLOCK)
    x = tl.load(low + start + i).to(tl.int32)
    pair = tl.load(high + start // 2 + tl.arange(0, BLOCK // 2)).to(tl.int32)
    below = tl.reshape(tl.join(pair & 15, (pair >> 4) & 15), (BLOCK,))
    exponent = tl.load(top + expert) - below
    bits = ((x & 128) << 8) | (exponent << 7) | (x & 127)
    tl.store(out + start + i, bits.to(tl.int16))


@triton.jit
def _restore_kernel(index, value, out, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = i < n
    dest = tl.load(index + i, mask=mask, other=0)
    tl.store(out + dest, tl.load(value + i, mask=mask, other=0), mask=mask)


def magi2_pack_bf16(weight: torch.Tensor):
    """Pack ``[experts, rows, columns]`` into ``(low, high, top, index, value)``."""
    size = weight[0].numel()
    if weight.dtype != torch.bfloat16 or size % _BLOCK or weight.numel() > 2**31:
        raise ValueError("Expected BF16 experts of whole blocks and int32 offsets")
    parts = []
    # The int32 temporaries take several times the packed size.
    for start in range(0, len(weight), 32):
        x = weight[start : start + 32].contiguous().view(torch.int16).flatten(1).int()
        exponent = (x >> 7) & 255
        top = exponent.amax(1, keepdim=True)
        below = (top - exponent).clamp_(max=15).flatten()
        index = (below == 15).nonzero().flatten()
        parts.append(
            (
                (((x >> 8) & 128) | (x & 127)).to(torch.uint8).flatten(),
                (below[::2] | (below[1::2] << 4)).to(torch.uint8),
                top.flatten(),
                (index + start * size).int(),
                x.flatten()[index].short(),
            )
        )
    return tuple(torch.cat(p) for p in zip(*parts))


def magi2_unpack_bf16(
    low, high, top, index, value, shape, *, out: torch.Tensor | None = None
) -> torch.Tensor:
    """The original BF16 weights, bit for bit."""
    size = low.numel() // top.numel()
    if out is None:
        out = torch.empty(shape, dtype=torch.bfloat16, device=low.device)
    else:
        if (
            tuple(out.shape) != tuple(shape)
            or out.dtype != torch.bfloat16
            or out.device != low.device
            or not out.is_contiguous()
        ):
            raise ValueError(
                f"Expected contiguous BF16 out tensor of shape {tuple(shape)} on {low.device}"
            )
    bits = out.view(torch.int16)
    _unpack_kernel[(size // _BLOCK, top.numel())](
        low, high, top, bits, SIZE=size, BLOCK=_BLOCK, num_warps=4
    )
    if index.numel():
        _restore_kernel[(triton.cdiv(index.numel(), 256),)](
            index, value, bits, index.numel(), BLOCK=256
        )
    return out


__all__ = ["magi2_pack_bf16", "magi2_unpack_bf16"]
