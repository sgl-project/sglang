from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl

from sglang.kernels.jit.utils import cache_once, load_jit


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
    # Indices-only DeepSelect generates indices for short rows without reading uninitialized scores.
    if length > TOPK:
        start = tl.load(row_starts + row) if HAS_STARTS else 0
        cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        values = tl.load(
            scores + row * SCORE_ROW_STRIDE + (start + cols) * SCORE_COL_STRIDE,
            mask=cols < length,
            other=0,
        )
        tl.store(packed + row * PACKED_ROW_STRIDE + cols, values, mask=cols < length)


def topk_transform_ragged_bf16(
    scores: torch.Tensor,
    lengths: torch.Tensor,
    topk: int,
    out_offsets: torch.Tensor,
    row_starts: Optional[torch.Tensor] = None,
    *,
    max_seq_len: Optional[int] = None,
) -> torch.Tensor:
    """SAIL DeepSelect BF16 row-window TopK with rebased int32 indices and -1 padding.

    The wheel supports end but not begin; pack windows to meet its stride
    requirements when needed, preserving BF16 and the source scores.
    max_seq_len must be a caller-known upper bound on each row's length.
    Community DeepSelect JIT does not support SAIL SM80/SM89; this entry point
    is for the vendor wheel only.
    """
    import deep_select

    if scores.dtype != torch.bfloat16:
        raise ValueError("SAIL ragged DeepSelect requires BF16 scores")
    rows, cols = scores.shape
    if rows == 0:
        return scores.new_empty((0, topk), dtype=torch.int32)

    lengths = lengths.contiguous()
    out_offsets = out_offsets.contiguous()
    alignment = deep_select.get_stride_requirement()[0]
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


@cache_once
def _prefill_bf16_module(topk: int):
    if not 0 < topk <= 2048:
        raise ValueError(f"SAIL BF16 top-k requires 0 < topk <= 2048, got {topk}")
    return load_jit(
        "sail_dsa_topk_prefill_bf16",
        str(topk),
        cuda_files=["sail/dsa_topk_prefill_bf16.cuh"],
        cuda_wrappers=[("transform", "TopKPrefillBF16Kernel::transform")],
        extra_cuda_cflags=[f"-DSGL_TOPK={topk}"],
    )


def topk_prefill_bf16(
    scores: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    page_table: torch.Tensor,
    out: torch.Tensor,
    page_size: int,
    out_raw_indices: Optional[torch.Tensor] = None,
) -> None:
    """BF16 top-k over each row's [start, end) window, with a page transform.

    Supports SAIL SM80+, unit inner strides, 0 < k <= 2048, and arbitrary
    window alignment. Selected indices are window-local, unordered, and padded
    with -1. Rows up to 32K use registers; longer rows use streaming cp.async.
    Equal scores use index tie-breaking within the threshold bin. NaNs are not
    supported. This is the ordinary DSA consumer, not a V4 indexer entry point.
    """
    _prefill_bf16_module(out.shape[1]).transform(
        scores, row_starts, row_ends, page_table, out, page_size, out_raw_indices
    )
