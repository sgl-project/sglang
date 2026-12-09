"""Paged logits of the BF16 DeepSeek-V4 C4 indexer.

With ``--enable-bf16-indexer`` an index-K pool buffer is
``[num_pages, page_rows * 128]`` bf16 with unpadded rows, so key ``j`` of query
row ``t`` is row
``page_table[t, j // page_rows] * page_rows + j % page_rows`` of
``buffer.view(-1, 128)``. Lengths and page ids are read on the device only and
the launch grid depends only on tensor shapes, so the kernel can be captured in
a CUDA graph without launching O(max_context_len) empty CTAs at 1M context.
"""

from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl

# Head dim of the DeepSeek-V4 C4 indexer.
_INDEX_HEAD_DIM = 128
# Keys per tile; one c4 page at the DSV4 page size (256 / 4 rows), so a tile
# reads one contiguous page.
_BLOCK_N = 64
# tl.dot needs at least 16 rows.
_MIN_BLOCK_H = 16
# Swept over 128-2048 on H200 (cold L2, 1-64 rows, 8k-1M context): the knee, flat
# above it. From 512 rows up each row is one CTA, so one 1M-key row among short
# ones takes 6.4 ms there.
_TARGET_CTAS = 512


@triton.jit(
    do_not_specialize=[
        "page_table_stride",
        "num_splits",
        "num_logical_pages",
        "num_pages",
    ]
)
def _bf16_indexer_logits_kernel(
    q_ptr,
    k_ptr,
    weights_ptr,
    seq_lens_ptr,
    page_table_ptr,
    out_ptr,
    q_stride,
    weights_stride,
    page_table_stride,
    out_stride,
    num_splits,
    num_logical_pages,
    num_pages,
    skip_seq_len_le,
    NUM_HEADS: tl.constexpr,
    BLOCK_H: tl.constexpr,
    PAGE_ROWS: tl.constexpr,
    BLOCK_N: tl.constexpr,
    DIM: tl.constexpr,
):
    row = tl.program_id(0)
    split = tl.program_id(1)
    seq_len = tl.load(seq_lens_ptr + row)
    if seq_len <= skip_seq_len_le:
        return
    max_keys = num_logical_pages * PAGE_ROWS
    eff_seq_len = tl.minimum(seq_len, max_keys)
    active_tiles = tl.cdiv(eff_seq_len, BLOCK_N)
    if split >= active_tiles:
        return

    row64 = row.to(tl.int64)
    heads = tl.arange(0, BLOCK_H)
    dims = tl.arange(0, DIM)
    # Load q and weights ONCE per (row, split) CTA and reuse across all K tiles.
    q = tl.load(
        q_ptr + row64 * q_stride + heads[:, None] * DIM + dims[None, :],
        mask=heads[:, None] < NUM_HEADS,
        other=0.0,
    )
    weights = tl.load(
        weights_ptr + row64 * weights_stride + heads,
        mask=heads < NUM_HEADS,
        other=0.0,
    )

    offs_n = tl.arange(0, BLOCK_N)
    for tile in range(split, active_tiles, num_splits):
        keys = tile * BLOCK_N + offs_n
        logical_pages = keys // PAGE_ROWS
        valid = (keys < seq_len) & (logical_pages < num_logical_pages)
        pages = tl.load(
            page_table_ptr + row64 * page_table_stride + logical_pages,
            mask=valid,
            other=-1,
        ).to(tl.int64)
        valid = valid & (pages >= 0) & (pages < num_pages)
        k_rows = pages * PAGE_ROWS + (keys % PAGE_ROWS)
        k = tl.load(
            k_ptr + k_rows[None, :] * DIM + dims[:, None],
            mask=valid[None, :],
            other=0.0,
        )
        dots = tl.dot(q, k, out_dtype=tl.float32)
        scores = tl.sum(tl.maximum(dots, 0.0) * weights[:, None], axis=0)
        tl.store(
            out_ptr + row64 * out_stride + keys,
            scores,
            mask=keys < max_keys,
        )


def bf16_indexer_logits(
    *,
    q: torch.Tensor,
    k_cache: torch.Tensor,
    weights: torch.Tensor,
    seq_lens: torch.Tensor,
    page_table: torch.Tensor,
    page_rows: int,
    skip_seq_len_le: Optional[int] = None,
) -> torch.Tensor:
    """FP32 ``[T, P * page_rows]`` indexer scores for the top-k transforms.

    Row ``t`` is defined for keys below ``seq_lens[t]`` only: the rest of its
    last 64-key tile is 0, and later tiles, like every key of a row with
    ``seq_lens[t] <= skip_seq_len_le``, are left unwritten.
    """
    num_rows, num_heads, dim = q.shape
    assert dim == _INDEX_HEAD_DIM and q.dtype == torch.bfloat16
    assert q.stride(2) == 1 and q.stride(1) == _INDEX_HEAD_DIM
    assert k_cache.dtype == torch.bfloat16 and k_cache.is_contiguous()
    assert k_cache.dim() == 2 and k_cache.shape[1] == page_rows * _INDEX_HEAD_DIM
    assert weights.shape == (num_rows, num_heads) and weights.dtype == torch.float32
    assert weights.stride(1) == 1
    assert seq_lens.shape == (num_rows,) and seq_lens.dtype == torch.int32
    assert seq_lens.is_contiguous()
    assert page_table.dim() == 2 and page_table.shape[0] == num_rows
    assert page_table.dtype == torch.int32 and page_table.stride(1) == 1
    assert page_rows > 0
    num_logical_pages = page_table.shape[1]
    row_width = num_logical_pages * page_rows
    out = torch.empty((num_rows, row_width), dtype=torch.float32, device=q.device)
    num_tiles = triton.cdiv(row_width, _BLOCK_N)
    if num_rows == 0 or num_tiles == 0:
        return out
    # Fixed grid independent of max_context_len: enough splits to saturate SMs
    # on small decode batches, 1 split per row on large prefill batches.
    num_splits = min(num_tiles, triton.cdiv(_TARGET_CTAS, num_rows))
    _bf16_indexer_logits_kernel[(num_rows, num_splits)](
        q,
        k_cache,
        weights,
        seq_lens,
        page_table,
        out,
        q.stride(0),
        weights.stride(0),
        page_table.stride(0),
        out.stride(0),
        num_splits,
        num_logical_pages,
        k_cache.shape[0],
        -1 if skip_seq_len_le is None else skip_seq_len_le,
        NUM_HEADS=num_heads,
        BLOCK_H=max(_MIN_BLOCK_H, triton.next_power_of_2(num_heads)),
        PAGE_ROWS=page_rows,
        BLOCK_N=_BLOCK_N,
        DIM=_INDEX_HEAD_DIM,
        num_warps=4,
    )
    return out
