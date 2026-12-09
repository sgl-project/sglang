"""Peer-memory pushes for the DSA prefill shard-Q exchange.

Every rank writes straight into its peers' symmetric buffers in the layout the
receiver reads, so the exchange needs no all-to-all and no re-layout copy.
Rank ``s`` owns rows ``[bounds[s], bounds[s + 1])`` of the batch:
``push_rows_to_peers`` sends each owner its rows of a local head-sharded
``[rows, W]`` tensor at column ``dst_col``; ``push_cols_to_peers`` sends column
block ``j`` of this rank's ``[count, world * W]`` rows back to rank ``j`` at row
``row0``. Widths are in 4-byte words. ``multicast_rows`` and
``push_words_to_peers`` scatter this rank's rows to given rows of every rank's
buffer (the DCP prefill KV and index-K gathers).
"""

import torch
import triton
import triton.language as tl

from sglang.srt.distributed.device_communicators.triton_symm_mem_ag import (
    _local_ld_128,
    _multimem_st_128,
)

_BLOCK = 1024


@triton.jit
def _push_rows_kernel(
    src,
    peer_ptrs,
    bounds,
    width,
    dst_stride,
    dst_col,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0).to(tl.int64)
    peer = tl.program_id(1)
    col = tl.program_id(2) * BLOCK + tl.arange(0, BLOCK)
    lo = tl.load(bounds + peer).to(tl.int64)
    hi = tl.load(bounds + peer + 1).to(tl.int64)
    row = lo + i
    mask = (row < hi) & (col < width)
    dst = tl.load(peer_ptrs + peer).to(tl.pointer_type(tl.int32))
    vals = tl.load(src + row * width + col, mask=mask)
    tl.store(dst + i * dst_stride + dst_col + col, vals, mask=mask)


@triton.jit
def _push_cols_kernel(
    src,
    peer_ptrs,
    row0,
    width,
    world,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    i = (pid // world).to(tl.int64)
    peer = pid % world
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = col < width
    dst = tl.load(peer_ptrs + peer).to(tl.pointer_type(tl.int32))
    vals = tl.load(src + i * world * width + peer * width + col, mask=mask)
    tl.store(dst + (row0 + i) * width + col, vals, mask=mask)


@triton.jit
def _multicast_rows_kernel(
    src,
    src_rows,
    dst_rows,
    multicast_ptr,
    total,
    ROW_VECS: tl.constexpr,
    HAS_SRC_ROWS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    idx = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = idx < total
    k = idx // ROW_VECS
    v = idx % ROW_VECS
    if HAS_SRC_ROWS:
        src_row = tl.load(src_rows + k, mask=mask, other=0).to(tl.int64)
    else:
        src_row = k
    dst_row = tl.load(dst_rows + k, mask=mask, other=0).to(tl.int64)
    x, y, z, w = _local_ld_128(src + (src_row * ROW_VECS + v) * 4, mask)
    dst = multicast_ptr.to(tl.int64).to(tl.pointer_type(tl.int32))
    _multimem_st_128(dst + (dst_row * ROW_VECS + v) * 4, x, y, z, w, mask)


@triton.jit
def _push_words_kernel(src, dst_rows, peer_ptrs, n, dst_off, BLOCK: tl.constexpr):
    k = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    peer = tl.program_id(1)
    mask = k < n
    dst = tl.load(peer_ptrs + peer).to(tl.pointer_type(tl.int32)) + dst_off
    row = tl.load(dst_rows + k, mask=mask, other=0)
    tl.store(dst + row, tl.load(src + k, mask=mask), mask=mask)


def _words(x: torch.Tensor) -> torch.Tensor:
    assert x.is_contiguous() and (x.numel() * x.element_size()) % 4 == 0
    return x.view(torch.uint8).view(torch.int32)


def push_rows_to_peers(
    src: torch.Tensor,
    peer_ptrs: torch.Tensor,
    bounds: torch.Tensor,
    *,
    max_count: int,
    dst_stride_bytes: int,
    dst_col_bytes: int,
) -> None:
    """Rank ``s`` gets ``src[bounds[s]:bounds[s + 1]]`` (``[rows, ...]``,
    contiguous) at rows ``[0, count)`` of its buffer, ``dst_col_bytes`` into
    each row of ``dst_stride_bytes``. ``peer_ptrs`` int64 and ``bounds`` int32
    are device tensors of ``world`` and ``world + 1`` entries."""
    if max_count == 0 or src.shape[0] == 0:
        return
    row_bytes = src[0].numel() * src.element_size()
    assert row_bytes % 4 == 0 and dst_stride_bytes % 4 == 0 and dst_col_bytes % 4 == 0
    width = row_bytes // 4
    world = peer_ptrs.shape[0]
    grid = (max_count, world, triton.cdiv(width, _BLOCK))
    _push_rows_kernel[grid](
        _words(src),
        peer_ptrs,
        bounds,
        width,
        dst_stride_bytes // 4,
        dst_col_bytes // 4,
        BLOCK=_BLOCK,
    )


def push_cols_to_peers(
    src: torch.Tensor, peer_ptrs: torch.Tensor, *, row0: int
) -> None:
    """Rank ``j`` gets column block ``j`` of ``src`` (``[count, world, ...]``,
    contiguous) at rows ``[row0, row0 + count)`` of its buffer."""
    count, world = src.shape[0], src.shape[1]
    if count == 0:
        return
    col_bytes = src[0, 0].numel() * src.element_size()
    assert col_bytes % 4 == 0
    width = col_bytes // 4
    grid = (count * world, triton.cdiv(width, _BLOCK))
    _push_cols_kernel[grid](_words(src), peer_ptrs, row0, width, world, BLOCK=_BLOCK)


def multicast_rows(
    src: torch.Tensor,
    dst_rows: torch.Tensor,
    multicast_ptr: int,
    *,
    src_rows: torch.Tensor | None = None,
) -> None:
    """Row ``src_rows[k]`` (or ``k``) of ``src`` (``[N, W]`` contiguous, ``W``
    a multiple of 16 bytes) to row ``dst_rows[k]`` of every rank's buffer,
    through its multicast address."""
    n = dst_rows.shape[0]
    if n == 0:
        return
    row_bytes = src[0].numel() * src.element_size()
    assert row_bytes % 16 == 0 and src.data_ptr() % 16 == 0, (row_bytes, src.data_ptr())
    assert src_rows is None or src_rows.shape[0] == n, (src_rows.shape, n)
    total = n * (row_bytes // 16)
    _multicast_rows_kernel[(triton.cdiv(total, _BLOCK),)](
        _words(src),
        src_rows if src_rows is not None else dst_rows,
        dst_rows,
        multicast_ptr,
        total,
        ROW_VECS=row_bytes // 16,
        HAS_SRC_ROWS=src_rows is not None,
        BLOCK=_BLOCK,
    )


def push_words_to_peers(
    src: torch.Tensor, dst_rows: torch.Tensor, peer_ptrs: torch.Tensor, *, dst_off: int
) -> None:
    """Word ``src[k]`` (4 bytes) to word ``dst_off + dst_rows[k]`` of every
    rank's buffer."""
    n = dst_rows.shape[0]
    if n == 0:
        return
    assert src.shape[0] == n, (src.shape, n)
    grid = (triton.cdiv(n, _BLOCK), peer_ptrs.shape[0])
    _push_words_kernel[grid](_words(src), dst_rows, peer_ptrs, n, dst_off, BLOCK=_BLOCK)
