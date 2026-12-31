"""In-place DSA top-k page-table transforms for MLU."""

from functools import cache

import torch
import triton
import triton.language as tl


@triton.jit
def _topk_page_table_transform_kernel(
    indices,
    page_table,
    row_batch,
    num_rows,
    indices_stride,
    table_stride,
    TOPK: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    MASK_PADDING: tl.constexpr,
    WIDE_INDICES: tl.constexpr,
    WIDE_TABLE: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    tiles_k = tl.cdiv(TOPK, BLOCK_K)
    tasks = tl.cdiv(num_rows, BLOCK_ROWS) * tiles_k
    for task in range(tl.program_id(0), tasks, tl.num_programs(0)):
        rows = (task // tiles_k) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
        cols = (task % tiles_k) * BLOCK_K + tl.arange(0, BLOCK_K)
        active = (rows[:, None] < num_rows) & (cols[None, :] < TOPK)
        # A large prefill can span >2 GiB of indices with a small page table.
        index_rows = rows.to(tl.int64) if WIDE_INDICES else rows
        ptrs = indices + index_rows[:, None] * indices_stride + cols[None, :]
        pos = tl.load(ptrs, mask=active, other=0)
        if row_batch is not None:
            req = tl.load(row_batch + rows, mask=rows < num_rows, other=0)
        else:
            req = rows
        req = req.to(tl.int64) if WIDE_TABLE else req.to(tl.int32)
        valid = active
        if MASK_PADDING:
            valid = active & (pos >= 0)
            pos = tl.maximum(pos, 0)
        page = tl.load(
            page_table + req[:, None] * table_stride + pos // PAGE_SIZE,
            mask=valid,
            other=0,
            cache_modifier=".ca",
        )
        slots = page * PAGE_SIZE + pos % PAGE_SIZE
        if MASK_PADDING:
            slots = tl.where(valid, slots, -1)
        tl.store(ptrs, slots, mask=active)


@cache
def _device_info(device_index: int) -> tuple[int, int]:
    props = torch.mlu.get_device_properties(device_index)
    return props.multi_processor_count, props.isa_version


def topk_page_table_transform_(
    indices: torch.Tensor,
    page_table: torch.Tensor,
    row_batch: torch.Tensor | None,
    page_size: int,
    *,
    mask_padding: bool = True,
) -> torch.Tensor:
    """Replace int32 TMO positions in place with physical slots, preserving -1.

    Each prefill row uses a contiguous row_batch to select its request. Decode
    passes the matching page-table slice directly. Both matrices have unit
    column stride. Only disable masking when every position is valid.
    """
    num_rows, topk = indices.shape
    if not indices.numel():
        return indices
    cores, isa = _device_info(indices.device.index)
    if num_rows <= 4:
        br, bk = 1, 512 if isa >= 600 else 256
    elif num_rows <= 16:
        br, bk = 1, 1024
    elif num_rows <= 32:
        br, bk = 1, 2048
    else:
        br, bk = (4, 2048) if isa >= 600 else (8, 1024)
    tasks = triton.cdiv(num_rows, br) * triton.cdiv(topk, bk)
    index_bytes = num_rows * indices.stride(0) * indices.element_size()
    table_bytes = page_table.shape[0] * page_table.stride(0) * page_table.element_size()
    _topk_page_table_transform_kernel[(min(tasks, cores),)](
        indices,
        page_table,
        row_batch,
        num_rows,
        indices.stride(0),
        page_table.stride(0),
        TOPK=topk,
        PAGE_SIZE=page_size,
        MASK_PADDING=mask_padding,
        WIDE_INDICES=index_bytes >= 2**31,
        WIDE_TABLE=table_bytes >= 2**31,
        BLOCK_ROWS=br,
        BLOCK_K=bk,
        num_warps=1,
        num_stages=3 if row_batch is not None and num_rows >= 1024 else 1,
    )
    return indices


@triton.jit
def _dsa_page_delta(
    pages,
    old_pages,
    shift,
    count,
    BLOCK_K: tl.constexpr,
    BLOCK_PAGES: tl.constexpr,
    TABLE_SIZE: tl.constexpr,
):
    """Look up the change in page base for each seed slot in one request."""
    idx = tl.arange(0, BLOCK_PAGES)
    first = tl.min(tl.where(idx < count, old_pages, 0x7FFFFFFF), axis=0)
    if tl.max(old_pages, axis=0) - first < TABLE_SIZE:
        # Old pages are unique within a request. Send masked lanes to the
        # unused half of the table so they cannot overwrite a valid entry.
        keys = tl.where(idx < count, old_pages - first, TABLE_SIZE + idx)
        lut = tl.scatter(tl.full((2 * TABLE_SIZE,), 0, tl.int32), shift, keys, 0)
        pos = pages - first
        hit = (pages >= first) & (pos < TABLE_SIZE)
        delta = tl.gather(lut, tl.where(hit, pos, TABLE_SIZE), 0)
    else:
        # For fragmented pages, limit the comparison matrix to 16K elements
        # and reduce once after scanning all pages. Masked shifts are zero.
        SCAN: tl.constexpr = 16384 // BLOCK_K
        partial = tl.full((SCAN, BLOCK_K), 0, tl.int32)
        for part in range(tl.cdiv(count, SCAN)):
            offsets = part * SCAN + tl.arange(0, SCAN)
            keys = tl.gather(old_pages, offsets, 0)
            changes = tl.gather(shift, offsets, 0)
            match = keys[:, None] == pages[None, :]
            partial += tl.where(match, changes[:, None], 0)
        delta = tl.sum(partial, axis=0)
    return delta


@triton.jit
def _remap_dsa_seed_kernel(
    seed,
    req_to_token,
    old_slots,
    rows,
    num_rows,
    seed_stride,
    column_stride,
    table_stride,
    old_stride,
    num_pages,
    TOPK: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    PAGE_SHIFT: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_PAGES: tl.constexpr,
    TABLE_SIZE: tl.constexpr,
):
    tiles = tl.cdiv(TOPK, BLOCK_K)
    for task in range(tl.program_id(0), num_rows * tiles, tl.num_programs(0)):
        if rows is None:
            seed_row = 0
            table = req_to_token
            start = 0
            length = num_pages
        else:
            row = rows + (task // tiles) * 5
            seed_row = tl.load(row)
            req = tl.load(row + 1)
            first = tl.load(row + 2)
            start = tl.load(row + 3)
            length = tl.load(row + 4)
            table = req_to_token + req.to(tl.int64) * table_stride + first * PAGE_SIZE
        cols = (task % tiles) * BLOCK_K + tl.arange(0, BLOCK_K)
        ptrs = seed + seed_row * seed_stride + cols * column_stride
        slots = tl.load(ptrs, mask=cols < TOPK, other=-1)
        pages = slots >> PAGE_SHIFT
        delta = tl.full((BLOCK_K,), 0, tl.int32)
        for block in range(tl.cdiv(length, BLOCK_PAGES)):
            offsets = block * BLOCK_PAGES + tl.arange(0, BLOCK_PAGES)
            valid = offsets < length
            old = tl.load(old_slots + start + offsets * old_stride, mask=valid, other=0)
            old_pages = old.to(tl.int32) >> PAGE_SHIFT
            base = tl.load(table + offsets * PAGE_SIZE, mask=valid, other=0)
            shift = base - old_pages * PAGE_SIZE
            count = tl.minimum(length - block * BLOCK_PAGES, BLOCK_PAGES)
            delta += _dsa_page_delta(
                pages, old_pages, shift, count, BLOCK_K, BLOCK_PAGES, TABLE_SIZE
            )
        tl.store(ptrs, slots + delta, mask=cols < TOPK)


def remap_dsa_seed_(
    seed: torch.Tensor,
    req_to_token: torch.Tensor,
    old_slots: torch.Tensor,
    page_size: int,
    *,
    rows: torch.Tensor | None = None,
    old_stride: int = 1,
) -> None:
    """Refresh physical IndexShare slots in place after radix insertion.

    Each row holds the seed row, request row, first logical page, start in
    old_slots and page count. For one request, pass the corresponding views
    directly, with one old slot per page and no row metadata. MLU DSA
    uses power-of-two page sizes.
    """
    num_rows = 1 if rows is None else rows.shape[0]
    topk = seed.shape[1]
    if not num_rows or not topk:
        return
    num_pages = 0
    if rows is None:
        num_pages = old_slots.numel()
        old_stride = old_slots.stride(0)
    # Spread small batches over the available cores, keeping the comparison
    # tile within the on-chip memory budget for fragmented allocations.
    cores, _ = _device_info(seed.device.index)
    per_core = triton.cdiv(num_rows * topk, cores)
    bk = min(2048, max(64, triton.next_power_of_2(per_core)))
    tasks = num_rows * triton.cdiv(topk, bk)
    _remap_dsa_seed_kernel[(min(tasks, cores),)](
        seed,
        req_to_token,
        old_slots,
        rows,
        num_rows,
        seed.stride(0),
        seed.stride(1),
        req_to_token.stride(0),
        old_stride,
        num_pages,
        TOPK=topk,
        PAGE_SIZE=page_size,
        PAGE_SHIFT=page_size.bit_length() - 1,
        BLOCK_K=bk,
        BLOCK_PAGES=2048,
        TABLE_SIZE=4096,
        num_warps=1,
        num_stages=1,
    )
