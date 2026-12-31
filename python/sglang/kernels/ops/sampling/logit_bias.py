"""Sparse logit_bias entries, one launch each: gather a batch's entries from the
per-slot store, and add them to the logits in place."""

from typing import Tuple

import torch
import triton
import triton.language as tl

_BLOCK_SIZE = 256


# The entry count changes every step: specializing on it would recompile mid-serving.
@triton.jit(do_not_specialize=["num_entries"])
def _add_logit_bias_kernel(
    logits_ptr,
    rows_ptr,
    token_ids_ptr,
    values_ptr,
    num_entries,
    rows_per_request,
    row_stride,
    col_stride,
    BLOCK_SIZE: tl.constexpr,
):
    entries = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = entries < num_entries
    rows = tl.load(rows_ptr + entries, mask=mask, other=0).to(tl.int64)
    cols = tl.load(token_ids_ptr + entries, mask=mask, other=0).to(tl.int64)
    values = tl.load(values_ptr + entries, mask=mask, other=0.0)
    for k in range(rows_per_request):
        ptrs = (
            logits_ptr + (rows * rows_per_request + k) * row_stride + cols * col_stride
        )
        x = tl.load(ptrs, mask=mask)
        x = x.to(tl.float32) + values
        tl.store(ptrs, x.to(logits_ptr.dtype.element_ty), mask=mask)


def add_logit_bias(
    logits: torch.Tensor,
    rows: torch.Tensor,
    token_ids: torch.Tensor,
    values: torch.Tensor,
    rows_per_request: int,
) -> None:
    """For each entry i and k < rows_per_request, add fp32 ``values[i]`` to
    ``logits[rows[i] * rows_per_request + k, token_ids[i]]`` in place, rounding the
    fp32 sum once to the logits dtype.

    CUDA or ROCm; 2D fp32, bf16, or fp16 logits of any strides; contiguous 1D ``rows``,
    ``token_ids`` (integer), and ``values``. Indices are not bounds-checked. The
    entries of one row must have distinct token ids: duplicates race.
    """
    num_entries = rows.numel()
    if num_entries == 0:
        return
    _add_logit_bias_kernel[(triton.cdiv(num_entries, _BLOCK_SIZE),)](
        logits,
        rows,
        token_ids,
        values,
        num_entries,
        rows_per_request,
        logits.stride(0),
        logits.stride(1),
        BLOCK_SIZE=_BLOCK_SIZE,
    )


# The buffer's width changes on a compaction, and the offsets' and counts' alignment
# with the batch size: specializing on them would recompile mid-serving.
@triton.jit(do_not_specialize=["entries_stride", "offsets_ptr", "counts_ptr"])
def _gather_logit_bias_kernel(
    entries_ptr,
    entries_stride,
    offsets_ptr,
    counts_ptr,
    rows_ptr,
    token_ids_ptr,
    value_bits_ptr,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    # The row's first output position: the entry count of the rows before it.
    start = tl.zeros((), dtype=tl.int32)
    for i in range(0, row, BLOCK_SIZE):
        before = i + tl.arange(0, BLOCK_SIZE)
        start += tl.sum(tl.load(counts_ptr + before, mask=before < row, other=0))
    offset = tl.load(offsets_ptr + row)
    count = tl.load(counts_ptr + row)
    for i in range(0, count, BLOCK_SIZE):
        j = i + tl.arange(0, BLOCK_SIZE)
        mask = j < count
        token_ids = tl.load(entries_ptr + offset + j, mask=mask)
        value_bits = tl.load(entries_ptr + entries_stride + offset + j, mask=mask)
        out = start + j
        tl.store(rows_ptr + out, tl.zeros_like(j).to(tl.int64) + row, mask=mask)
        tl.store(token_ids_ptr + out, token_ids.to(tl.int64), mask=mask)
        tl.store(value_bits_ptr + out, value_bits, mask=mask)


def gather_logit_bias(
    entries: torch.Tensor,
    offsets: torch.Tensor,
    counts: torch.Tensor,
    num_entries: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Batch row r's entries are the ``counts[r]`` columns of ``entries`` from
    ``offsets[r]``. Returns every row's entries in row order as ``(rows,
    token_ids, values)``: int64 batch row, int64 token id, fp32 value.

    CUDA or ROCm; ``entries`` [2, capacity] int32 (token ids, then fp32 value bits)
    with contiguous rows; contiguous 1D int32 ``offsets`` and ``counts``;
    ``num_entries`` must equal ``counts.sum()``. Indices are not bounds-checked.
    """
    device = entries.device
    rows = torch.empty(num_entries, dtype=torch.int64, device=device)
    token_ids = torch.empty(num_entries, dtype=torch.int64, device=device)
    values = torch.empty(num_entries, dtype=torch.float32, device=device)
    if num_entries:
        _gather_logit_bias_kernel[(counts.numel(),)](
            entries,
            entries.stride(0),
            offsets,
            counts,
            rows,
            token_ids,
            values.view(torch.int32),
            BLOCK_SIZE=_BLOCK_SIZE,
        )
    return rows, token_ids, values


@triton.jit(do_not_specialize=["entries_stride", "offsets_ptr", "counts_ptr"])
def _apply_logit_bias_from_store_kernel(
    logits_ptr,
    entries_ptr,
    entries_stride,
    offsets_ptr,
    counts_ptr,
    rows_per_request,
    row_stride,
    col_stride,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    count = tl.load(counts_ptr + row)
    if count == 0:
        return
    offset = tl.load(offsets_ptr + row).to(tl.int64)
    for i in range(0, count, BLOCK_SIZE):
        j = i + tl.arange(0, BLOCK_SIZE)
        mask = j < count
        cols = tl.load(entries_ptr + offset + j, mask=mask, other=0).to(tl.int64)
        values = tl.load(
            entries_ptr + entries_stride + offset + j, mask=mask, other=0
        ).to(tl.float32, bitcast=True)
        for k in range(rows_per_request):
            ptrs = (
                logits_ptr
                + (row * rows_per_request + k) * row_stride
                + cols * col_stride
            )
            x = tl.load(ptrs, mask=mask)
            x = x.to(tl.float32) + values
            tl.store(ptrs, x.to(logits_ptr.dtype.element_ty), mask=mask)


def apply_logit_bias_from_store(
    logits: torch.Tensor,
    entries: torch.Tensor,
    offsets: torch.Tensor,
    counts: torch.Tensor,
    rows_per_request: int,
) -> None:
    """Apply each batch row's logit_bias entries directly from the flat store."""
    batch_size = counts.numel()
    if batch_size == 0 or entries.shape[1] == 0:
        return
    _apply_logit_bias_from_store_kernel[(batch_size,)](
        logits,
        entries,
        entries.stride(0),
        offsets,
        counts,
        rows_per_request,
        logits.stride(0),
        logits.stride(1),
        BLOCK_SIZE=_BLOCK_SIZE,
    )
