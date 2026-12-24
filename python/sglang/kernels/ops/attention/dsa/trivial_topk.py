"""Top-k for rows that fit the budget (every row length <= topk): no scores are read.

Row ``r`` selects every key ``i < min(lengths[r], topk)`` and pads the rest with ``-1``.
The selected position is written as one of
  * ``i`` (no ``offsets`` / ``page_table``),
  * ``i + offsets[r]`` (ragged KV),
  * ``page_table[b, i // page_size] * page_size + i % page_size`` with
    ``b = row_batch[r]`` (``b = r`` without ``row_batch``).

It is what a top-k transform returns on such rows, for callers that skip the score
computation (the DSA indexer's short-sequence path). Triton, any GPU Triton runs on.
"""

from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl

_MODE_RAW = 0
_MODE_OFFSET = 1
_MODE_PAGED = 2


@triton.jit
def _trivial_topk_kernel(
    out_ptr,
    out_stride,
    lengths_ptr,
    offsets_ptr,
    page_table_ptr,
    page_table_stride,
    row_batch_ptr,
    topk,
    page_size,
    MODE: tl.constexpr,
    HAS_ROW_BATCH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    num_valid = tl.minimum(tl.load(lengths_ptr + row), topk)
    valid = col < num_valid
    if MODE == 1:
        value = col + tl.load(offsets_ptr + row)
    elif MODE == 2:
        if HAS_ROW_BATCH:
            batch = tl.load(row_batch_ptr + row).to(tl.int64)
        else:
            batch = row.to(tl.int64)
        page = tl.load(
            page_table_ptr + batch * page_table_stride + col // page_size,
            mask=valid,
            other=0,
        )
        value = page * page_size + col % page_size
    else:
        value = col
    tl.store(
        out_ptr + row.to(tl.int64) * out_stride + col,
        tl.where(valid, value, -1),
        mask=col < topk,
    )


def trivial_topk_transform(
    lengths: torch.Tensor,
    topk: int,
    *,
    offsets: Optional[torch.Tensor] = None,
    page_table: Optional[torch.Tensor] = None,
    row_batch: Optional[torch.Tensor] = None,
    page_size: int = 1,
) -> torch.Tensor:
    """``lengths`` int32 ``[rows]`` (entries <= topk; longer rows are cut at ``topk``,
    negative ones are empty). ``offsets`` int32 ``[rows]``, or ``page_table`` int32
    ``[batch, pages]`` with unit column stride and optional ``row_batch`` int32
    ``[rows]``; not both. All 1D inputs must be contiguous.
    Returns int32 ``[rows, topk]``."""
    assert offsets is None or page_table is None, "offsets and page_table are exclusive"
    assert row_batch is None or page_table is not None, "row_batch needs page_table"
    assert lengths.is_contiguous(), "lengths must be contiguous"
    assert offsets is None or offsets.is_contiguous(), "offsets must be contiguous"
    assert row_batch is None or row_batch.is_contiguous(), (
        "row_batch must be contiguous"
    )
    rows = lengths.shape[0]
    out = torch.empty((rows, topk), dtype=torch.int32, device=lengths.device)
    if rows == 0:
        return out
    mode = _MODE_RAW
    if offsets is not None:
        mode = _MODE_OFFSET
        assert offsets.shape == (rows,) and offsets.dtype == torch.int32
    if page_table is not None:
        mode = _MODE_PAGED
        assert page_table.dtype == torch.int32 and page_table.stride(1) == 1
        if row_batch is None:
            assert page_table.shape[0] >= rows
        else:
            assert row_batch.shape == (rows,) and row_batch.dtype == torch.int32
    assert lengths.dtype == torch.int32
    block = min(triton.next_power_of_2(topk), 1024)
    _trivial_topk_kernel[(rows, triton.cdiv(topk, block))](
        out,
        out.stride(0),
        lengths,
        offsets,
        page_table,
        page_table.stride(0) if page_table is not None else 0,
        row_batch,
        topk,
        page_size,
        MODE=mode,
        HAS_ROW_BATCH=row_batch is not None,
        BLOCK=block,
        num_warps=4,
    )
    return out
