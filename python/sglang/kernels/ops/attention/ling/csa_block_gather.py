"""Reassemble interleaved query rows and recover logical CSA token IDs in one pass."""

import torch
import triton
import triton.language as tl


@triton.jit
def _expand_kernel(
    BLOCKS,
    VISIBLE,
    OUT,
    local_rows,
    vis_stride,
    SIZE: tl.constexpr,
    BUDGET: tl.constexpr,
    R: tl.constexpr,
    WIDTH: tl.constexpr,
    TILE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * TILE + tl.arange(0, TILE)
    src_row = (row % SIZE) * local_rows + row // SIZE
    length = tl.load(VISIBLE + row * vis_stride)
    complete = length // R
    selected_tokens = tl.minimum(complete, BUDGET) * R
    b = tl.load(
        BLOCKS + src_row * BUDGET + col // R, mask=col < selected_tokens, other=-1
    )
    # A partial group follows all selected complete groups, even when the last
    # selected group is not the last causal one. Padded query rows have length 0.
    tail = col - selected_tokens
    token = tl.where(
        col < selected_tokens,
        tl.where(b >= 0, b * R + col % R, -1),
        tl.where(tail < length % R, complete * R + tail, -1),
    )
    tl.store(OUT + row * WIDTH + col, token, mask=col < WIDTH)


def expand_rank_major_blocks(gathered, visible, size, ratio, width):
    rows = visible.numel()
    local_rows = triton.cdiv(rows, size)
    if (
        gathered.ndim != 2
        or gathered.shape[0] != size * local_rows
        or not gathered.is_contiguous()
        or gathered.dtype != torch.int32
        or visible.ndim != 1
        or visible.device != gathered.device
        or width < gathered.shape[1] * ratio + ratio - 1
    ):
        raise ValueError("invalid Ling CSA compact gather layout")
    out = torch.empty((rows, width), device=gathered.device, dtype=torch.int32)
    if rows:
        tile = 512
        _expand_kernel[(rows, triton.cdiv(width, tile))](
            gathered,
            visible,
            out,
            local_rows,
            visible.stride(0),
            SIZE=size,
            BUDGET=gathered.shape[1],
            R=ratio,
            WIDTH=width,
            TILE=tile,
        )
    return out
