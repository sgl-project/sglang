"""Coalesced row copies between interleaved CP rank and sequence order."""

import math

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
