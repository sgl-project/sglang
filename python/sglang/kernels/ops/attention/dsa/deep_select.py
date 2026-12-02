from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl

MAX_TOPK = 4096


@triton.jit
def _pack_ragged_scores(
    scores,
    lengths,
    row_starts,
    packed,
    SCORE_ROW_STRIDE: tl.constexpr,
    SCORE_COL_STRIDE: tl.constexpr,
    PACKED_ROW_STRIDE: tl.constexpr,
    HAS_STARTS: tl.constexpr,
    TOPK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    length = tl.load(lengths + row)
    # Indices-only DeepSelect does not read scores for rows shorter than topk.
    if length > TOPK:
        start = tl.load(row_starts + row) if HAS_STARTS else 0
        cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        values = tl.load(
            scores + row * SCORE_ROW_STRIDE + (start + cols) * SCORE_COL_STRIDE,
            mask=cols < length,
            other=0,
        )
        tl.store(packed + row * PACKED_ROW_STRIDE + cols, values, mask=cols < length)


def topk_transform_ragged(
    scores: torch.Tensor,
    lengths: torch.Tensor,
    topk: int,
    out_offsets: torch.Tensor,
    row_starts: Optional[torch.Tensor] = None,
    *,
    max_seq_len: Optional[int] = None,
) -> torch.Tensor:
    """PPU DeepSelect over row windows, returning rebased int32 indices and -1 padding.

    The wheel supports end lengths but not begin offsets. Pack nontrivial
    windows into BF16 storage when needed; short rows need only their indices.
    With the wheel, BF16 scores stay BF16; without it the shared facade uses
    its exact FP32 fallback. The source scores are unchanged.
    ``max_seq_len`` is an optional host-known upper bound on per-row lengths,
    allowing packed storage to omit the other requests' columns.
    """
    from sglang.kernels.ops.attention import deep_select

    rows, cols = scores.shape
    if rows == 0:
        return scores.new_empty((0, topk), dtype=torch.int32)

    lengths = lengths.contiguous()
    out_offsets = out_offsets.contiguous()
    alignment = deep_select.get_input_stride_alignment_bytes()
    needs_pack = (
        (row_starts is not None and cols > topk)
        or scores.stride(1) != 1
        or scores.stride(0) * scores.element_size() % alignment != 0
        or scores.data_ptr() % alignment != 0
    )
    if needs_pack:
        packed_cols = cols if max_seq_len is None else min(cols, max_seq_len)
        aligned_cols = triton.cdiv(packed_cols, alignment // scores.element_size()) * (
            alignment // scores.element_size()
        )
        packed = scores.new_empty((rows, aligned_cols))
        if packed_cols > topk:
            starts = row_starts.contiguous() if row_starts is not None else None
            block = 4096 if max_seq_len is not None and packed_cols >= 4096 else 1024
            _pack_ragged_scores[(rows, triton.cdiv(packed_cols, block))](
                scores,
                lengths,
                starts,
                packed,
                scores.stride(0),
                scores.stride(1),
                packed.stride(0),
                starts is not None,
                topk,
                block,
            )
        scores = packed[:, :packed_cols]

    _, indices = deep_select.topk(
        scores,
        topk,
        end=lengths,
        indices_type=torch.int32,
        output_idx_offset=out_offsets,
        idx_oob_fill_value=-1,
        return_value=False,
    )
    return indices.contiguous()


@triton.jit(do_not_specialize=["TABLE_WIDTH", "REQ_COUNT"])
def _gather_slots_from_requests(
    cols,
    page_table,
    req_idx,
    out,
    K: tl.constexpr,
    TABLE_WIDTH,
    REQ_COUNT,
    IDX_ROW_STRIDE: tl.constexpr,
    TABLE_ROW_STRIDE: tl.constexpr,
    OUT_ROW_STRIDE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """slot[row, i] = page_table[req_idx[row], cols[row, i]], -1 padded.

    One launch turns the wheel's logical columns into physical page_size=1
    slots. Only K entries per row are read, so the per-query expansion of the
    whole page table that the dsv4 path materializes is never built. Owners
    past REQ_COUNT are masked: a short cu_seqlens tail must not turn into an
    out-of-range table read."""
    row = tl.program_id(0)
    c = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = c < K
    col = tl.load(cols + row * IDX_ROW_STRIDE + c, mask=mask, other=-1)
    req = tl.load(req_idx + row)
    valid = mask & (col >= 0) & (col < TABLE_WIDTH) & (req >= 0) & (req < REQ_COUNT)
    req = tl.where(valid, req, 0)
    slot = tl.load(
        page_table + req * TABLE_ROW_STRIDE + col, mask=valid, other=-1
    )
    tl.store(out + row * OUT_ROW_STRIDE + c, tl.where(valid, slot, -1), mask=mask)


def topk_transform_paged_slots(
    scores: torch.Tensor,
    lengths: torch.Tensor,
    topk: int,
    page_table: torch.Tensor,
    req_idx: torch.Tensor,
    out: Optional[torch.Tensor] = None,
) -> Optional[torch.Tensor]:
    """PAGED decode top-k: wheel selection plus one page-table gather.

    ``page_table`` is the page_size=1 per-request table ``[requests, width]``;
    ``req_idx[row]`` names the request that owns row ``row``. The selected
    columns are gathered straight through the table, so the per-query
    ``index_select`` expansion of ``[rows, width]`` the dsv4 path performs is
    never materialized.

    Returns physical slots ``[rows, topk]`` int32 with ``-1`` padding, the same
    contract as the dsv4 fused path. Returns None when the wheel cannot serve
    the layout, leaving the caller on its existing kernel.
    """
    try:
        import deep_select
    except ImportError:
        return None

    if scores.dim() != 2 or scores.dtype != torch.bfloat16:
        return None
    rows, cols = scores.shape
    if rows == 0:
        return scores.new_empty((0, topk), dtype=torch.int32)
    if not 0 < topk <= MAX_TOPK:
        return None
    if lengths.shape[0] != rows or req_idx.shape[0] != rows:
        return None
    if page_table.dim() != 2 or page_table.dtype != torch.int32:
        return None

    alignment = deep_select.get_stride_requirement()[0]
    if (
        scores.stride(1) != 1
        or scores.stride(0) * scores.element_size() % alignment
        or scores.data_ptr() % 16
    ):
        return None

    lengths = lengths.to(torch.int32).contiguous().clamp(max=cols)
    req_idx = req_idx.to(torch.int32).contiguous()
    page_table = page_table.contiguous()
    if out is None:
        out = scores.new_empty((rows, topk), dtype=torch.int32)

    _, columns = deep_select.topk(
        scores,
        topk,
        sorted=False,
        end=lengths,
        indices_type=torch.int32,
        sorted_index=False,
        output_idx=None,
        output_idx_offset=None,
        idx_oob_fill_value=-1,
        # Never let a stray NaN abort the device context inside the server.
        abort_when_nan_found=False,
        return_value=False,
    )
    _gather_slots_from_requests[(rows, triton.cdiv(topk, 1024))](
        columns,
        page_table,
        req_idx,
        out,
        topk,
        page_table.shape[1],
        page_table.shape[0],
        columns.stride(0),
        page_table.stride(0),
        out.stride(0),
        1024,
    )
    return out
