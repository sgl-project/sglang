"""Coalesced row copies between interleaved CP rank and sequence order."""

import math
from typing import Sequence

import torch
import triton
import triton.language as tl


# Row counts stay runtime arguments: they change with every batch, and specializing on
# them would compile and load another kernel for each distinct token count.
@triton.jit(do_not_specialize=["input_rows", "output_rows", "rank_rows"])
def _interleave_rows_kernel(
    X,
    Y,
    input_rows,
    output_rows,
    rank_rows,
    WIDTH: tl.constexpr,
    CP_SIZE: tl.constexpr,
    TO_RANK_MAJOR: tl.constexpr,
    BLOCK: tl.constexpr,
    BLOCK_SIZE: tl.constexpr = 1,
    ROWS_PER_PROG: tl.constexpr = 1,
):
    # 64-bit offsets: rows x width overflows int32 at long contexts.
    row_base = tl.program_id(0).to(tl.int64) * ROWS_PER_PROG
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    if TO_RANK_MAJOR:
        rank = row_base // rank_rows
        local = row_base % rank_rows
        if BLOCK_SIZE == 1:
            source_base = local * CP_SIZE + rank
        else:
            source_base = (
                (local // BLOCK_SIZE) * (CP_SIZE * BLOCK_SIZE)
                + rank * BLOCK_SIZE
                + (local % BLOCK_SIZE)
            )
    else:
        if BLOCK_SIZE == 1:
            source_base = row_base % CP_SIZE * rank_rows + row_base // CP_SIZE
        else:
            rank = (row_base // BLOCK_SIZE) % CP_SIZE
            local = (row_base // (CP_SIZE * BLOCK_SIZE)) * BLOCK_SIZE + (
                row_base % BLOCK_SIZE
            )
            source_base = rank * rank_rows + local

    if ROWS_PER_PROG == 1:
        value = tl.load(
            X + source_base * WIDTH + col,
            (col < WIDTH) & (source_base < input_rows),
            other=0,
        )
        tl.store(Y + row_base * WIDTH + col, value, col < WIDTH)
    else:
        row_offsets = tl.arange(0, ROWS_PER_PROG).to(tl.int64)[:, None]
        rows = row_base + row_offsets
        sources = source_base + row_offsets
        cols = col[None, :]
        row_valid = rows < output_rows
        value = tl.load(
            X + sources * WIDTH + cols,
            row_valid & (cols < WIDTH) & (sources < input_rows),
            other=0,
        )
        tl.store(Y + rows * WIDTH + cols, value, row_valid & (cols < WIDTH))


@triton.jit(
    do_not_specialize=["input_rows", "output_rows", "rank_rows", "stride_x_row"]
)
def _interleave_rows_split3_kernel(
    X,
    Y0,
    Y1,
    Y2,
    input_rows,
    output_rows,
    rank_rows,
    stride_x_row,
    W0: tl.constexpr,
    W1: tl.constexpr,
    W2: tl.constexpr,
    BLOCK0: tl.constexpr,
    BLOCK1: tl.constexpr,
    BLOCK2: tl.constexpr,
    CP_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr = 1,
    ROWS_PER_PROG: tl.constexpr = 1,
):
    """Restore sequence order from rank-major rows and split into 3 contiguous outputs."""
    row_base = tl.program_id(0).to(tl.int64) * ROWS_PER_PROG
    if BLOCK_SIZE == 1:
        source_base = row_base % CP_SIZE * rank_rows + row_base // CP_SIZE
    else:
        rank = (row_base // BLOCK_SIZE) % CP_SIZE
        local = (row_base // (CP_SIZE * BLOCK_SIZE)) * BLOCK_SIZE + (
            row_base % BLOCK_SIZE
        )
        source_base = rank * rank_rows + local

    if ROWS_PER_PROG == 1:
        row_valid = row_base < output_rows
        src_valid = row_valid & (source_base < input_rows)
        src_row_off = source_base * stride_x_row

        dst_row_off0 = row_base * W0
        for start in tl.static_range(0, W0, BLOCK0):
            col = start + tl.arange(0, BLOCK0)
            val = tl.load(X + src_row_off + col, src_valid & (col < W0), other=0)
            tl.store(Y0 + dst_row_off0 + col, val, row_valid & (col < W0))

        dst_row_off1 = row_base * W1
        for start in tl.static_range(0, W1, BLOCK1):
            col = start + tl.arange(0, BLOCK1)
            val = tl.load(X + src_row_off + W0 + col, src_valid & (col < W1), other=0)
            tl.store(Y1 + dst_row_off1 + col, val, row_valid & (col < W1))

        dst_row_off2 = row_base * W2
        for start in tl.static_range(0, W2, BLOCK2):
            col = start + tl.arange(0, BLOCK2)
            val = tl.load(
                X + src_row_off + W0 + W1 + col, src_valid & (col < W2), other=0
            )
            tl.store(Y2 + dst_row_off2 + col, val, row_valid & (col < W2))
    else:
        row_offsets = tl.arange(0, ROWS_PER_PROG).to(tl.int64)[:, None]
        rows = row_base + row_offsets
        sources = source_base + row_offsets
        row_valid = rows < output_rows
        src_valid = row_valid & (sources < input_rows)
        src_row_off = sources * stride_x_row

        dst_row_off0 = rows * W0
        for start in tl.static_range(0, W0, BLOCK0):
            col = (start + tl.arange(0, BLOCK0))[None, :]
            val = tl.load(X + src_row_off + col, src_valid & (col < W0), other=0)
            tl.store(Y0 + dst_row_off0 + col, val, row_valid & (col < W0))

        dst_row_off1 = rows * W1
        for start in tl.static_range(0, W1, BLOCK1):
            col = (start + tl.arange(0, BLOCK1))[None, :]
            val = tl.load(X + src_row_off + W0 + col, src_valid & (col < W1), other=0)
            tl.store(Y1 + dst_row_off1 + col, val, row_valid & (col < W1))

        dst_row_off2 = rows * W2
        for start in tl.static_range(0, W2, BLOCK2):
            col = (start + tl.arange(0, BLOCK2))[None, :]
            val = tl.load(
                X + src_row_off + W0 + W1 + col, src_valid & (col < W2), other=0
            )
            tl.store(Y2 + dst_row_off2 + col, val, row_valid & (col < W2))


def interleave_rows(
    x: torch.Tensor,
    cp_size: int,
    output_rows: int,
    *,
    to_rank_major: bool = False,
    block_size: int = 1,
) -> torch.Tensor:
    """Reorder contiguous rows; zero-pad sequence-to-rank copies when needed.

    Rank-major input/output consists of equally sized, contiguous rank blocks.
    When ``block_size > 1``, consecutive ``block_size``-row stripes are assigned
    round-robin across ranks instead of single rows. ``output_rows`` trims rank
    padding when restoring sequence order. This is a local copy and performs no
    communication.
    """
    assert x.device.type != "cpu" and x.is_contiguous() and x.ndim >= 2
    assert cp_size > 0 and output_rows >= 0 and block_size >= 1
    rank_total = output_rows if to_rank_major else x.shape[0]
    sequence_total = x.shape[0] if to_rank_major else output_rows
    assert rank_total % cp_size == 0 and sequence_total <= rank_total
    out = x.new_empty((output_rows, *x.shape[1:]))
    width = math.prod(x.shape[1:])
    if output_rows and width:
        rank_rows = rank_total // cp_size
        # Within a block_size stripe, consecutive rows map to consecutive source
        # rows; batching 4 rows per program amortizes rank/local integer math.
        rows_per_prog = (
            4
            if (
                block_size > 1
                and width <= 4096
                and block_size % 4 == 0
                and (not to_rank_major or rank_rows % 4 == 0)
            )
            else 1
        )
        block = min(triton.next_power_of_2(width), 8192)
        _interleave_rows_kernel[
            (triton.cdiv(output_rows, rows_per_prog), triton.cdiv(width, block))
        ](
            x,
            out,
            x.shape[0],
            output_rows,
            rank_rows,
            width,
            cp_size,
            to_rank_major,
            block,
            BLOCK_SIZE=block_size,
            ROWS_PER_PROG=rows_per_prog,
            num_warps=8 if block >= 2048 else 4,
        )
    return out


def interleave_rows_split(
    x: torch.Tensor,
    cp_size: int,
    output_rows: int,
    widths: Sequence[int],
    *,
    block_size: int = 1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Restore sequence order from rank-major rows and split into 3 contiguous tensors."""
    assert x.ndim == 2 and x.stride(1) == 1
    assert len(widths) == 3
    w0, w1, w2 = (int(w) for w in widths)
    assert w0 >= 0 and w1 >= 0 and w2 >= 0
    total_width = w0 + w1 + w2
    assert x.shape[1] == total_width
    assert cp_size > 0 and output_rows >= 0 and block_size >= 1
    assert x.shape[0] % cp_size == 0 and output_rows <= x.shape[0]

    rank_rows = x.shape[0] // cp_size
    if x.device.type == "cpu":
        if block_size == 1:
            seq = (
                x.reshape(cp_size, rank_rows, total_width)
                .transpose(0, 1)
                .flatten(0, 1)[:output_rows]
            )
        elif rank_rows % block_size == 0:
            seq = (
                x.reshape(cp_size, rank_rows // block_size, block_size, total_width)
                .transpose(0, 1)
                .flatten(0, 2)[:output_rows]
            )
        else:
            flat_indices = torch.arange(output_rows, device=x.device)
            rank_idx = (flat_indices // block_size) % cp_size
            local_idx = (flat_indices // (cp_size * block_size)) * block_size + (
                flat_indices % block_size
            )
            seq = x.index_select(0, rank_idx * rank_rows + local_idx)
        return tuple(t.contiguous() for t in torch.split(seq, (w0, w1, w2), dim=-1))

    out0 = x.new_empty((output_rows, w0))
    out1 = x.new_empty((output_rows, w1))
    out2 = x.new_empty((output_rows, w2))
    if output_rows and total_width:
        rows_per_prog = (
            4 if (block_size > 1 and total_width <= 4096 and block_size % 4 == 0) else 1
        )
        block0 = min(triton.next_power_of_2(max(1, w0)), 2048)
        block1 = min(triton.next_power_of_2(max(1, w1)), 2048)
        block2 = min(triton.next_power_of_2(max(1, w2)), 2048)
        max_block = max(block0, block1, block2)
        _interleave_rows_split3_kernel[(triton.cdiv(output_rows, rows_per_prog),)](
            x,
            out0,
            out1,
            out2,
            x.shape[0],
            output_rows,
            rank_rows,
            x.stride(0),
            w0,
            w1,
            w2,
            block0,
            block1,
            block2,
            cp_size,
            BLOCK_SIZE=block_size,
            ROWS_PER_PROG=rows_per_prog,
            num_warps=8 if max_block >= 2048 else 4,
        )
    return out0, out1, out2
