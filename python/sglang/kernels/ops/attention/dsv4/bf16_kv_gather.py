"""Row gathers for the BF16 DeepSeek-V4 main KV (``--kv-cache-dtype bfloat16``).

A BF16 SWA / c4 / c128 pool buffer is ``[num_pages, page_size * head_dim]``
bf16 with unpadded rows, so token slot ``loc`` is row ``loc`` of
``buffer.view(-1, head_dim)``. Ids outside ``[0, num_rows)`` gather a zero row.
All kernels read lengths and ids on the device only and use a fixed launch grid
independent of ``max_context_len``, so they capture cleanly in a CUDA graph
without launching O(max_context_len) empty CTAs at 1M context.
"""

from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl

# K row width of the DeepSeek-V4 main attention (nope + rope head dim).
HEAD_DIM = 512
# The four block sizes below are heuristics, not swept.
# Rows of 1 KiB copied per program / per entry chunk (16 KiB).
_ROWS_PER_PROGRAM = 16
_DECODE_ENTRIES_PER_PROGRAM = 16
# int32 ids per load: 512 B scanned, 2 KiB of output ids written.
_SCAN_BLOCK = 128
_OUT_IDX_BLOCK = 512
# Swept over 128-1024 on H200 (cold L2, 1-64 queries, 8k-1M context): most of
# the gain is in by 512. From 512 queries up each query is one CTA, so one long
# query among short ones is packed serially.
_TARGET_DECODE_CTAS = 512


def _as_bf16_rows(cache: torch.Tensor) -> torch.Tensor:
    assert cache.dtype == torch.bfloat16 and cache.is_contiguous()
    return cache.view(-1, HEAD_DIM)


@triton.jit
def _gather_bf16_rows_kernel(
    rows_ptr,
    ids_ptr,
    out_ptr,
    out_stride,
    num_ids,
    num_rows,
    ROWS_PER_PROGRAM: tl.constexpr,
    DIM: tl.constexpr,
):
    out_rows = tl.program_id(0) * ROWS_PER_PROGRAM + tl.arange(0, ROWS_PER_PROGRAM)
    in_range = out_rows < num_ids
    ids = tl.load(ids_ptr + out_rows, mask=in_range, other=-1).to(tl.int64)
    valid = (ids >= 0) & (ids < num_rows)
    dims = tl.arange(0, DIM)
    vals = tl.load(
        rows_ptr + ids[:, None] * DIM + dims[None, :], mask=valid[:, None], other=0.0
    )
    tl.store(
        out_ptr + out_rows.to(tl.int64)[:, None] * out_stride + dims[None, :],
        vals,
        mask=in_range[:, None],
    )


def gather_bf16_kv_rows(
    *, cache: torch.Tensor, ids: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """``out[i, 0] = rows[ids[i]]`` for a BF16 pool buffer; invalid ids give zeros."""
    rows = _as_bf16_rows(cache)
    num_ids = ids.shape[0]
    assert ids.dtype in (torch.int32, torch.int64) and ids.is_contiguous()
    assert out.shape == (num_ids, 1, HEAD_DIM) and out.dtype == torch.bfloat16
    assert out.stride(-1) == 1
    if num_ids == 0:
        return out
    _gather_bf16_rows_kernel[(triton.cdiv(num_ids, _ROWS_PER_PROGRAM),)](
        rows,
        ids,
        out,
        out.stride(0),
        num_ids,
        rows.shape[0],
        ROWS_PER_PROGRAM=_ROWS_PER_PROGRAM,
        DIM=HEAD_DIM,
    )
    return out


@triton.jit
def _count_valid_ids(idx_row_ptr, limit, num_rows, SCAN_BLOCK: tl.constexpr):
    scan_offsets = tl.arange(0, SCAN_BLOCK)
    count = tl.zeros((), dtype=tl.int32)
    for scan_start in range(0, limit, SCAN_BLOCK):
        entries = scan_start + scan_offsets
        in_range = entries < limit
        ids = tl.load(idx_row_ptr + entries, mask=in_range, other=-1)
        valid = in_range & (ids >= 0) & (ids < num_rows)
        count += tl.sum(valid.to(tl.int32), axis=0)
    return count


# Copies the valid rows of one entry chunk to consecutive workspace rows from
# dest_row, and returns how many it copied.
@triton.jit
def _pack_valid_rows(
    rows_ptr,
    idx_row_ptr,
    first_entry,
    limit,
    num_rows,
    workspace_ptr,
    dest_row,
    ENTRY_BLOCK: tl.constexpr,
    DIM: tl.constexpr,
):
    entries = first_entry + tl.arange(0, ENTRY_BLOCK)
    in_range = entries < limit
    ids = tl.load(idx_row_ptr + entries, mask=in_range, other=-1)
    valid = in_range & (ids >= 0) & (ids < num_rows)
    valid_i32 = valid.to(tl.int32)
    dims = tl.arange(0, DIM)
    dest_rows = dest_row + tl.cumsum(valid_i32, axis=0) - valid_i32
    vals = tl.load(
        rows_ptr + ids.to(tl.int64)[:, None] * DIM + dims[None, :],
        mask=valid[:, None],
        other=0.0,
    )
    tl.store(
        workspace_ptr + dest_rows.to(tl.int64)[:, None] * DIM + dims[None, :],
        vals,
        mask=valid[:, None],
    )
    return tl.sum(valid_i32, axis=0)


@triton.jit(do_not_specialize=["num_splits"])
def _gather_bf16_decode_kernel(
    swa_rows_ptr,
    swa_idx_ptr,
    swa_idx_stride,
    swa_len_ptr,
    num_swa_rows,
    extra_rows_ptr,
    extra_idx_ptr,
    extra_idx_stride,
    extra_len_ptr,
    num_extra_rows,
    workspace_ptr,
    out_idx_ptr,
    out_len_ptr,
    num_splits,
    SWA_WIDTH: tl.constexpr,
    EXTRA_WIDTH: tl.constexpr,
    OUT_WIDTH: tl.constexpr,
    ENTRY_BLOCK: tl.constexpr,
    SCAN_BLOCK: tl.constexpr,
    OUT_IDX_BLOCK: tl.constexpr,
    DIM: tl.constexpr,
):
    query = tl.program_id(0).to(tl.int64)
    split = tl.program_id(1)
    swa_len = tl.load(swa_len_ptr + query)
    extra_len = tl.load(extra_len_ptr + query)
    eff_swa = tl.minimum(tl.maximum(swa_len, 0), SWA_WIDTH)
    eff_extra = tl.minimum(tl.maximum(extra_len, 0), EXTRA_WIDTH)

    # Entry chunks of one query: the SWA chunks, then the compressed ones.
    n_swa_chunks = tl.cdiv(eff_swa, ENTRY_BLOCK)
    n_extra_chunks = tl.cdiv(eff_extra, ENTRY_BLOCK)
    total_chunks = n_swa_chunks + n_extra_chunks

    chunks_per_split = tl.cdiv(total_chunks, num_splits)
    start_chunk = split * chunks_per_split
    end_chunk = tl.minimum(start_chunk + chunks_per_split, total_chunks)

    if split > 0 and start_chunk >= total_chunks:
        return

    swa_idx_row = swa_idx_ptr + query * swa_idx_stride
    extra_idx_row = extra_idx_ptr + query * extra_idx_stride
    base = query * OUT_WIDTH

    # Split 0 scans every entry and so counts the query's valid rows; a later
    # split scans only the entries before its first chunk, which gives the
    # workspace row its own output starts at.
    swa_scan_limit = eff_swa
    extra_scan_limit = eff_extra
    if split > 0:
        swa_scan_limit = tl.minimum(start_chunk * ENTRY_BLOCK, eff_swa)
        extra_scan_limit = tl.minimum(
            tl.maximum(start_chunk - n_swa_chunks, 0) * ENTRY_BLOCK, eff_extra
        )
    num_scanned_valid = _count_valid_ids(
        swa_idx_row, swa_scan_limit, num_swa_rows, SCAN_BLOCK
    ) + _count_valid_ids(extra_idx_row, extra_scan_limit, num_extra_rows, SCAN_BLOCK)

    num_packed = tl.zeros((), dtype=tl.int32)
    if split > 0:
        num_packed = num_scanned_valid

    for chunk in range(start_chunk, end_chunk):
        if chunk < n_swa_chunks:
            num_packed += _pack_valid_rows(
                swa_rows_ptr,
                swa_idx_row,
                chunk * ENTRY_BLOCK,
                eff_swa,
                num_swa_rows,
                workspace_ptr,
                base + num_packed,
                ENTRY_BLOCK,
                DIM,
            )
        else:
            num_packed += _pack_valid_rows(
                extra_rows_ptr,
                extra_idx_row,
                (chunk - n_swa_chunks) * ENTRY_BLOCK,
                eff_extra,
                num_extra_rows,
                workspace_ptr,
                base + num_packed,
                ENTRY_BLOCK,
                DIM,
            )

    if split == 0:
        total_valid = num_scanned_valid
        eff_out_len = tl.maximum(total_valid, 1)
        out_offsets = tl.arange(0, OUT_IDX_BLOCK)
        for out_start in range(0, OUT_WIDTH, OUT_IDX_BLOCK):
            out_cols = out_start + out_offsets
            out_ids = tl.where(out_cols < eff_out_len, base + out_cols, -1)
            tl.store(
                out_idx_ptr + base + out_cols,
                out_ids.to(tl.int32),
                mask=out_cols < OUT_WIDTH,
            )
        tl.store(out_len_ptr + query, eff_out_len)
        if total_valid == 0:
            tl.store(
                workspace_ptr + base * DIM + tl.arange(0, DIM),
                tl.zeros([DIM], dtype=workspace_ptr.dtype.element_ty),
            )


def gather_bf16_decode_workspace(
    *,
    swa_cache: torch.Tensor,
    swa_indices: torch.Tensor,
    swa_lengths: torch.Tensor,
    extra_cache: Optional[torch.Tensor],
    extra_indices: Optional[torch.Tensor],
    extra_lengths: Optional[torch.Tensor],
    workspace: torch.Tensor,
    out_indices: torch.Tensor,
    out_lengths: torch.Tensor,
) -> None:
    """Pack each query's valid SWA and compressed rows for ``flash_mla_sparse_fwd``.

    Query ``i`` owns workspace rows ``[i * W, (i + 1) * W)`` with
    ``W = out_indices.shape[1]``: its valid rows are packed from the front in
    entry order, ``out_indices[i]`` holds their workspace row ids followed by
    -1, and ``out_lengths[i]`` their count (1, over one zero row, if none).
    Workspace rows past the count are left unwritten.
    """
    num_queries, swa_width = swa_indices.shape
    if extra_indices is None:
        # A zero-width compressed source: the kernel then reads none of these.
        extra_cache, extra_lengths = swa_cache, swa_lengths
        extra_indices = swa_indices[:, :0]
    extra_width = extra_indices.shape[1]
    out_width = out_indices.shape[1]
    assert swa_indices.dtype == extra_indices.dtype == torch.int32
    assert swa_lengths.dtype == extra_lengths.dtype == torch.int32
    assert swa_indices.stride(1) == 1 and extra_indices.stride(1) == 1
    assert swa_lengths.shape == extra_lengths.shape == (num_queries,)
    assert out_width >= swa_width + extra_width
    assert out_indices.shape == (num_queries, out_width) and out_indices.is_contiguous()
    assert out_lengths.shape == (num_queries,) and out_lengths.dtype == torch.int32
    assert workspace.shape == (num_queries * out_width, 1, HEAD_DIM)
    assert workspace.dtype == torch.bfloat16 and workspace.is_contiguous()
    if num_queries == 0:
        return

    swa_rows = _as_bf16_rows(swa_cache)
    extra_rows = _as_bf16_rows(extra_cache)
    max_chunks = max(
        1, triton.cdiv(swa_width + extra_width, _DECODE_ENTRIES_PER_PROGRAM)
    )
    num_splits = min(max_chunks, triton.cdiv(_TARGET_DECODE_CTAS, num_queries))
    _gather_bf16_decode_kernel[(num_queries, num_splits)](
        swa_rows,
        swa_indices,
        swa_indices.stride(0),
        swa_lengths,
        swa_rows.shape[0],
        extra_rows,
        extra_indices,
        # A zero-width extra_indices may report stride 0; the kernel reads none
        # of its entries, and the clamp keeps the stride argument nonzero.
        max(extra_indices.stride(0), 1),
        extra_lengths,
        extra_rows.shape[0],
        workspace,
        out_indices,
        out_lengths,
        num_splits,
        SWA_WIDTH=swa_width,
        EXTRA_WIDTH=extra_width,
        OUT_WIDTH=out_width,
        ENTRY_BLOCK=_DECODE_ENTRIES_PER_PROGRAM,
        SCAN_BLOCK=_SCAN_BLOCK,
        OUT_IDX_BLOCK=_OUT_IDX_BLOCK,
        DIM=HEAD_DIM,
        num_warps=4,
    )
