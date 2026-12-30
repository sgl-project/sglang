from typing import List, Tuple

import numpy as np
import torch
import triton
import triton.language as tl

# Cap on the scratch of one reorder launch pair.
_SCRATCH_BYTES = 256 << 20


@triton.jit
def _gather_rows_kernel(
    ptr_table,
    unit_buf,
    unit_page,
    scratch,
    page_words,
    ROWS: tl.constexpr,
    GROUPS: tl.constexpr,
    CHUNK_WORDS: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
):
    # A landed page is [group, row, chunk]; write it to scratch as [row, group, chunk].
    unit = tl.program_id(0)
    row0 = tl.program_id(1) * BLOCK_ROWS
    base = tl.load(ptr_table + tl.load(unit_buf + unit)).to(scratch.dtype)
    page = tl.load(unit_page + unit).to(tl.int64)
    src = base + page * page_words
    dst = scratch + unit.to(tl.int64) * page_words
    r = row0 + tl.arange(0, BLOCK_ROWS)[:, None, None]
    g = tl.arange(0, GROUPS)[None, :, None]
    c = tl.arange(0, CHUNK_WORDS)[None, None, :]
    x = tl.load(src + g * (ROWS * CHUNK_WORDS) + r * CHUNK_WORDS + c)
    tl.store(dst + r * (GROUPS * CHUNK_WORDS) + g * CHUNK_WORDS + c, x)


@triton.jit
def _copy_back_kernel(
    ptr_table,
    unit_buf,
    unit_page,
    scratch,
    page_words,
    BLOCK: tl.constexpr,
):
    unit = tl.program_id(0)
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    base = tl.load(ptr_table + tl.load(unit_buf + unit)).to(scratch.dtype)
    page = tl.load(unit_page + unit).to(tl.int64)
    x = tl.load(scratch + unit.to(tl.int64) * page_words + offs)
    tl.store(base + page * page_words + offs, x)


def page_group_chunk_words(item_len: int, page_size: int, groups: int) -> int:
    """Validate the transpose geometry before the prefill submits writes."""
    words = item_len // 4
    chunk_words = words // (page_size * groups)
    if (
        not chunk_words
        or words * 4 != item_len
        or chunk_words * page_size * groups != words
        or chunk_words & (chunk_words - 1)
        or groups & (groups - 1)
        or page_size & (page_size - 1)
    ):
        raise RuntimeError(
            f"Cannot reorder {item_len}-byte pages of {page_size} rows into {groups} "
            "head groups on the device"
        )
    return chunk_words


def reorder_page_head_groups(
    entries: List[Tuple[int, np.ndarray]],
    item_len: int,
    page_size: int,
    groups: int,
    device: torch.device,
) -> None:
    """Transpose [group, token, chunk] pages to token-major in place.

    Each entry pairs a device buffer address with the pages to rewrite.
    Page size, groups and per-group widths in int32 words must be powers of two.
    """
    if not entries:
        return
    chunk_words = page_group_chunk_words(item_len, page_size, groups)
    words = item_len // 4
    block_rows = max(1, min(page_size, 4096 // (groups * chunk_words)))
    block = min(words, 4096)
    ptr_table = torch.tensor([p for p, _ in entries], dtype=torch.int64, device=device)
    bufs = np.concatenate(
        [np.full(len(pages), i, dtype=np.int64) for i, (_, pages) in enumerate(entries)]
    )
    pages = np.concatenate([pages for _, pages in entries])
    step = max(1, _SCRATCH_BYTES // item_len)
    scratch = torch.empty(
        min(step, len(pages)) * words, dtype=torch.int32, device=device
    )
    for start in range(0, len(pages), step):
        unit_buf = torch.from_numpy(bufs[start : start + step]).to(
            device, non_blocking=True
        )
        unit_page = torch.from_numpy(pages[start : start + step]).to(
            device, non_blocking=True
        )
        n = unit_buf.numel()
        _gather_rows_kernel[(n, page_size // block_rows)](
            ptr_table,
            unit_buf,
            unit_page,
            scratch,
            words,
            ROWS=page_size,
            GROUPS=groups,
            CHUNK_WORDS=chunk_words,
            BLOCK_ROWS=block_rows,
        )
        _copy_back_kernel[(n, words // block)](
            ptr_table, unit_buf, unit_page, scratch, words, BLOCK=block
        )
