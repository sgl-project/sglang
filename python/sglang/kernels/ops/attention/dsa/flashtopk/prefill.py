# SPDX-License-Identifier: Apache-2.0
"""FlashTopK prefill indexer top-k adapters for DSA (`Indexer`) and KPool DSA (`IndexerKPool`).

Wraps the external ``flashtopk`` package (https://github.com/Tencent-Hunyuan/FlashTopK,
Apache-2.0) for SM90 (Hopper) and SM100 (Blackwell) GPUs:

- ``flashtopk_fp8_indexer_topk``: drop-in prefill top-k for ``Indexer`` (32 heads x 128),
  matching the output contract of ``litetopk_prefill.fp8_indexer_topk`` (``j - ks[r] +
  out_offsets[r]``, ``-1`` padded).
- ``flashtopk_kpool_indexer_topk``: prefill pooled-key top-k for ``IndexerKPool`` (32 heads x
  128), delegating pool-to-token expansion and tail appending to
  ``kpool_fp8_index.expand_pooled_groups_to_topk``.

Each call instantiates a transient ``flashtopk.Selector`` (compiled CuTe DSL and Triton
kernels are cached inside ``flashtopk``), so all workspace buffers come from PyTorch's
caching allocator and are freed on return without shrinking the static KV cache pool.
"""

from __future__ import annotations

import functools
from typing import Optional

import torch
import triton
import triton.language as tl

from sglang.srt.layers.attention.dsa.kpool_fp8_index import (
    expand_pooled_groups_to_topk,
)

# FlashTopK operand contract: [rows, 32, 128] FP8 queries and [keys, 128] FP8 keys.
FLASHTOPK_HEADS = 32
FLASHTOPK_HEAD_DIM = 128
FLASHTOPK_MAX_TOPK = 4096

# Upper bound on rows processed per internal slice; per-GPU _chunk_size() picks
# 2 full waves of 16-row pruning tiles (4 waves of 8-row scan/refine tiles),
# keeping peak transient workspace below ~750 MiB even at 1M keys.
_MAX_SLICE_ROWS = 8192

# Tile width for the lightweight post-selection offset epilogue.
_EPILOGUE_BLOCK_C = 512


@functools.cache
def _import_flashtopk():
    """Import ``flashtopk`` lazily on first use."""
    import flashtopk

    return flashtopk


def _device_index(device: Optional[torch.device | str]) -> int:
    if device is None:
        return torch.cuda.current_device()
    dev = torch.device(device)
    if dev.index is None:
        return torch.cuda.current_device()
    return dev.index


@functools.cache
def _chunk_size(device_index: int) -> int:
    """Rows per slice on ``cuda:device_index``: two full waves of 16-row pruning tiles
    (four waves of 8-row scan/refine tiles), keeping 100% wave efficiency while bounding
    peak transient per-call workspace."""
    sms = torch.cuda.get_device_properties(device_index).multi_processor_count
    return min(_MAX_SLICE_ROWS, max(1024, 32 * sms))


def _make_selector(device_index: int, topk: int, dtype: torch.dtype):
    """Instantiate a transient ``flashtopk.Selector`` (no persistent GPU workspace)."""
    ftk = _import_flashtopk()
    return ftk.Selector(
        topk=topk,
        dtype=dtype,
        device=torch.device("cuda", device_index),
        chunk_size=_chunk_size(device_index),
        return_scores=False,
    )


# Converts absolute key indices from Selector.run into per-row offset indices;
# removable once upstream Selector.run accepts per-row out_offsets directly.
@triton.jit
def _apply_index_offset_kernel(
    indices_ptr,
    ks_ptr,
    offsets_ptr,
    indices_stride_0,
    n_cols,
    HAS_OFFSETS: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    row = tl.program_id(0)
    col_block = tl.program_id(1)
    cols = col_block * BLOCK_C + tl.arange(0, BLOCK_C)
    mask = cols < n_cols

    ptr = indices_ptr + row.to(tl.int64) * indices_stride_0 + cols
    val = tl.load(ptr, mask=mask, other=-1)
    ks = tl.load(ks_ptr + row).to(tl.int32)
    delta = -ks
    if HAS_OFFSETS:
        delta = tl.load(offsets_ptr + row).to(tl.int32) - ks
    out_val = tl.where(val >= 0, val + delta, -1)
    tl.store(ptr, out_val, mask=mask)


def _apply_index_offset_inplace(
    indices: torch.Tensor,
    ks: torch.Tensor,
    out_offsets: Optional[torch.Tensor],
) -> None:
    """Convert absolute FlashTopK key indices ``j`` in place to
    ``j - ks[r] + (out_offsets[r] if given else 0)``, preserving ``-1``."""
    rows, n_cols = indices.shape
    if rows == 0 or n_cols == 0:
        return
    ks_i32 = ks.to(torch.int32).contiguous()
    if out_offsets is not None:
        if out_offsets.ndim == 2:
            out_offsets = out_offsets.squeeze(1)
        offsets_i32 = out_offsets.to(torch.int32).contiguous()
        has_offsets = True
    else:
        offsets_i32 = ks_i32
        has_offsets = False

    grid = (rows, triton.cdiv(n_cols, _EPILOGUE_BLOCK_C))
    _apply_index_offset_kernel[grid](
        indices,
        ks_i32,
        offsets_i32,
        indices.stride(0),
        n_cols,
        HAS_OFFSETS=has_offsets,
        BLOCK_C=_EPILOGUE_BLOCK_C,
    )


def flashtopk_fp8_indexer_topk(
    q_fp8: torch.Tensor,
    weights: torch.Tensor,
    kv_fp8: torch.Tensor,
    kv_scale: torch.Tensor,
    ks: torch.Tensor,
    ke: torch.Tensor,
    topk: int,
    *,
    out_offsets: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Exact FP8 prefill indexer top-k using FlashTopK (deterministic selected set).

    Matches :func:`sglang.kernels.ops.attention.dsa.litetopk_prefill.fp8_indexer_topk`:
    ``out[r]`` holds ``j - ks[r] + out_offsets[r]`` (or ``j - ks[r]`` when
    ``out_offsets is None``) for the ``topk`` highest-scoring keys ``j`` in
    ``[ks[r], ke[r])`` (unordered), ``-1`` padded past ``min(topk, ke[r] - ks[r])``.
    """
    rows = q_fp8.shape[0]
    if out is None:
        out = torch.empty((rows, topk), dtype=torch.int32, device=q_fp8.device)
    if rows == 0:
        return out
    if kv_fp8.shape[0] == 0:
        out.fill_(-1)
        return out

    # Upstream indexer producers decide weights/scale dtypes; Selector.run requires FP32.
    if weights.dtype != torch.float32:
        weights = weights.float()
    if kv_scale.dtype != torch.float32:
        kv_scale = kv_scale.float()

    dev_idx = _device_index(q_fp8.device)
    selector = _make_selector(dev_idx, topk, q_fp8.dtype)
    out_buf = out if out.is_contiguous() else torch.empty_like(out)
    selector.run(
        q_fp8,
        kv_fp8,
        weights,
        ks,
        ke,
        kv_scale,
        out=out_buf,
    )
    del selector
    _apply_index_offset_inplace(out_buf, ks, out_offsets)
    if out_buf is not out:
        out.copy_(out_buf)
    return out


def flashtopk_kpool_indexer_topk(
    q_fp8: torch.Tensor,
    weights: torch.Tensor,
    kv_fp8: torch.Tensor,
    kv_scale: torch.Tensor,
    starts: torch.Tensor,
    ends: torch.Tensor,
    pool_lens: torch.Tensor,
    *,
    kpool: int,
    topk: int,
    seq_lens: Optional[torch.Tensor] = None,
    page_table: Optional[torch.Tensor] = None,
    page_table_row_index: Optional[torch.Tensor] = None,
    topk_offsets: Optional[torch.Tensor] = None,
    out_rows: Optional[int] = None,
) -> torch.Tensor:
    """Exact FP8 KPool prefill top-k using FlashTopK (deterministic selected set).

    Matches :func:`sglang.srt.layers.attention.dsa.kpool_fp8_index.topk_from_pooled_history_logits`
    after scoring ``q_fp8`` against the pooled ``(kv_fp8, kv_scale)`` keys over ``[starts, ends)``.
    """
    assert topk % kpool == 0
    assert pool_lens.ndim == 1
    rows = pool_lens.shape[0]
    assert q_fp8.shape[0] == rows
    assert weights.shape[0] == rows
    assert starts.ndim == 1 and starts.shape[0] == rows
    assert ends.ndim == 1 and ends.shape[0] == rows

    group_topk = topk // kpool
    if rows == 0 or kv_fp8.shape[0] == 0:
        group_ids = torch.full(
            (rows, group_topk), -1, dtype=torch.int32, device=q_fp8.device
        )
    else:
        # Upstream indexer producers decide weights/scale dtypes; Selector.run requires FP32.
        if weights.dtype != torch.float32:
            weights = weights.float()
        if kv_scale.dtype != torch.float32:
            kv_scale = kv_scale.float()
        dev_idx = _device_index(q_fp8.device)
        selector = _make_selector(dev_idx, group_topk, q_fp8.dtype)
        group_ids = torch.empty(
            (rows, group_topk), dtype=torch.int32, device=q_fp8.device
        )
        selector.run(
            q_fp8,
            kv_fp8,
            weights,
            starts,
            ends,
            kv_scale,
            out=group_ids,
        )
        del selector

    return expand_pooled_groups_to_topk(
        group_ids=group_ids,
        pool_lens=pool_lens,
        kpool=kpool,
        topk=topk,
        starts=starts,
        seq_lens=seq_lens,
        page_table=page_table,
        page_table_row_index=page_table_row_index,
        topk_offsets=topk_offsets,
        out_rows=out_rows,
    )
