"""Copy disjoint physical page envelopes without a gathered KV temporary, and
scatter staged rows into a band's entries past its sink."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def page_blocks(page_words, BLOCK: tl.constexpr):
    """Blocks of ``BLOCK`` words in a page. Triton passes a page under 2**31
    words as int32, so ``cdiv``, which adds ``BLOCK - 1`` first, would wrap
    negative for a page within ``BLOCK`` words of 2**31; count without the
    addition."""
    return page_words // BLOCK + (page_words % BLOCK != 0)


# Callers pass page-id slices at any element offset (compaction launches a long
# move in chunks); each program loads only one scalar id, so specializing on
# their alignment would only compile more variants, and those mid-serving.
@triton.jit(do_not_specialize_on_alignment=["src_pages", "dst_pages"])
def _copy_pages_kernel(
    dst_buf,
    src_buf,
    src_pages,
    dst_pages,
    page_words,
    SRC_STRIDE: tl.constexpr,
    DST_STRIDE: tl.constexpr,
    BLOCK: tl.constexpr,
    STAGED: tl.constexpr,
):
    pair = tl.program_id(0)
    dst = tl.load(dst_pages + pair * DST_STRIDE).to(tl.int64)
    if STAGED:
        # Pair i copies staged page i; a pair to the sink (page 0) copies nothing.
        src = pair.to(tl.int64)
        keep = dst > 0
    else:
        src = tl.load(src_pages + pair * SRC_STRIDE).to(tl.int64)
        # A pair naming one page for both ends (a padded `sink -> sink` pair of a
        # fixed-shape move) copies nothing.
        keep = src != dst
    if keep:
        # Grid Y is capped (`page_grid`); each program strides over the blocks.
        for blk in range(
            tl.program_id(1), page_blocks(page_words, BLOCK), tl.num_programs(1)
        ):
            offsets = blk * BLOCK + tl.arange(0, BLOCK)
            mask = offsets < page_words
            values = tl.load(src_buf + src * page_words + offsets, mask=mask)
            tl.store(dst_buf + dst * page_words + offsets, values, mask=mask)


_BLOCK = 2048
# CUDA caps grid Y at 65535 blocks; a large page (a request entry holding many
# layers' verify scratch) strides over its blocks instead.
_MAX_GRID_Y = 65535


def page_grid(count: int, page_words: int, block: int) -> tuple[int, int]:
    """``(count, blocks)`` launch grid for per-page kernels, grid Y capped."""
    return count, min(triton.cdiv(page_words, block), _MAX_GRID_Y)


def _words(buf: torch.Tensor, page_bytes: int):
    # Actual MHA/MLA pages are 8-byte aligned. Keep unaligned layouts valid.
    wide = page_bytes % 8 == 0 and buf.storage_offset() % 8 == 0
    return buf.view(torch.int64 if wide else torch.uint8), wide


def copy_pages(
    raw: torch.Tensor,
    dst_pages: torch.Tensor,
    src_pages: torch.Tensor,
    num_pages: int,
    page_bytes: int,
) -> None:
    """Copy src -> dst on the current stream; dst and src sets must be disjoint,
    but for pairs naming one page for both, which copy nothing.

    The allocator supplies unique destinations in free space. Overlapping float
    shifts are already split into ordered singleton calls by the allocator.
    Reinterpreting the buffer is a view; the GPU copy has no KV-sized scratch.
    """
    count = dst_pages.numel()
    assert count == src_pages.numel()
    if count == 0:
        return
    assert raw.dtype == torch.uint8 and raw.is_contiguous()
    if not raw.is_cuda:
        env = raw[: num_pages * page_bytes].view(num_pages, page_bytes)
        env[dst_pages] = env[src_pages]
        return
    words, wide = _words(raw[: num_pages * page_bytes], page_bytes)
    page_words = page_bytes // (8 if wide else 1)
    _copy_pages_kernel[page_grid(count, page_words, _BLOCK)](
        words,
        words,
        src_pages,
        dst_pages,
        page_words,
        SRC_STRIDE=src_pages.stride(0),
        DST_STRIDE=dst_pages.stride(0),
        BLOCK=_BLOCK,
        STAGED=False,
    )


def scatter_rows(dst: torch.Tensor, rows: torch.Tensor, src: torch.Tensor) -> None:
    """``dst[rows[i]] = src[i]`` for every ``rows[i] > 0``, on the current
    stream; row 0, the padding sink, is never written. ``dst`` and ``src`` are
    contiguous ``uint8`` rows of one width on one CUDA device, ``rows`` a
    contiguous 1-D id tensor there."""
    count = rows.numel()
    assert src.shape[0] == count and dst.shape[1:] == src.shape[1:]
    if count == 0:
        return
    assert dst.dtype == src.dtype == torch.uint8
    assert dst.is_contiguous() and src.is_contiguous() and rows.is_contiguous()
    row_bytes = src[0].numel()
    wide = row_bytes % 8 == 0 and all(t.storage_offset() % 8 == 0 for t in (dst, src))
    word = torch.int64 if wide else torch.uint8
    row_words = row_bytes // (8 if wide else 1)
    _copy_pages_kernel[page_grid(count, row_words, _BLOCK)](
        dst.view(-1).view(word),
        src.view(-1).view(word),
        rows,
        rows,
        row_words,
        SRC_STRIDE=1,
        DST_STRIDE=1,
        BLOCK=_BLOCK,
        STAGED=True,
    )
