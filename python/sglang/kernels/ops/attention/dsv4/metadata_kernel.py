from typing import NamedTuple, Optional, Tuple

import torch
import triton
import triton.language as tl


@triton.jit
def _fill_all_compressed_indices_kernel(
    page_table,
    seq_lens,
    page_indices,
    raw_indices,
    PAGE_STRIDE: tl.constexpr,
    TOPK: tl.constexpr,
    RATIO: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    positions = tl.arange(0, BLOCK)
    length = tl.load(seq_lens + row)
    valid = (positions < length) & (positions < TOPK)
    slots_per_page = PAGE_SIZE // RATIO
    pages = tl.load(
        page_table + row * PAGE_STRIDE + positions // slots_per_page,
        mask=valid,
        other=0,
    )
    slots = pages * slots_per_page + positions % slots_per_page
    tl.store(
        page_indices + row * TOPK + positions,
        tl.where(valid, slots, -1),
        positions < TOPK,
    )
    if raw_indices is not None:
        tl.store(
            raw_indices + row * TOPK + positions,
            tl.where(valid, positions, -1),
            positions < TOPK,
        )


def fill_all_compressed_indices(
    page_table: torch.Tensor,
    compressed_seq_lens: torch.Tensor,
    page_indices: torch.Tensor,
    *,
    compress_ratio: int,
    page_size: int,
    raw_indices: Optional[torch.Tensor] = None,
) -> None:
    """Fill all reachable slots; the caller guarantees compressed length <= top-k."""
    topk = page_indices.shape[1]
    _fill_all_compressed_indices_kernel[(compressed_seq_lens.numel(),)](
        page_table,
        compressed_seq_lens,
        page_indices,
        raw_indices,
        page_table.stride(0),
        topk,
        compress_ratio,
        page_size,
        triton.next_power_of_2(topk),
    )


@triton.jit(do_not_specialize=["bs", "num_write_tokens", "c128_cur_max_seq_len"])
def _init_compressed_attn_metadata_kernel(
    seq_lens_ptr,
    raw_out_loc_ptr,
    page_table_ptr,
    c4_out_loc_ptr,
    c4_seq_lens_raw_ptr,
    c4_seq_lens_clamp1_ptr,
    c4_sparse_topk_lengths_ptr,
    c4_sparse_page_indices_ptr,
    c128_out_loc_ptr,
    c128_seq_lens_raw_ptr,
    c128_seq_lens_clamp1_ptr,
    c128_page_indices_ptr,
    bs,
    num_write_tokens,
    max_pages,
    c128_cur_max_seq_len,
    c128_page_size: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    COMPUTE_PAGE_INDICES: tl.constexpr,
    WRITE_C128_RAW: tl.constexpr,
    C4_SPARSE_TOPK: tl.constexpr,
    C4_SPARSE_PADDED: tl.constexpr,
    C4_BLOCK_SIZE: tl.constexpr,
):
    batch_id = tl.program_id(0)
    if batch_id >= bs:
        return

    seq_len = tl.load(seq_lens_ptr + batch_id)
    is_write_token = batch_id < num_write_tokens
    raw_out_loc = tl.load(raw_out_loc_ptr + batch_id, mask=is_write_token, other=0)

    c4_should_compress = (seq_len % 4) == 0
    c4_out_loc = tl.where(c4_should_compress, raw_out_loc // 4, 0)
    c4_seq_lens_raw = seq_len // 4
    c4_seq_lens_clamp1 = tl.maximum(c4_seq_lens_raw, 1)

    tl.store(c4_out_loc_ptr + batch_id, c4_out_loc, mask=is_write_token)
    tl.store(c4_seq_lens_raw_ptr + batch_id, c4_seq_lens_raw)
    tl.store(c4_seq_lens_clamp1_ptr + batch_id, c4_seq_lens_clamp1)
    if C4_SPARSE_TOPK > 0:
        tl.store(
            c4_sparse_topk_lengths_ptr + batch_id,
            tl.minimum(c4_seq_lens_clamp1, C4_SPARSE_TOPK),
        )
        c4_base = batch_id * C4_SPARSE_PADDED
        for block_start in tl.range(0, C4_SPARSE_PADDED, C4_BLOCK_SIZE):
            c4_offs = block_start + tl.arange(0, C4_BLOCK_SIZE)
            tl.store(
                c4_sparse_page_indices_ptr + c4_base + c4_offs,
                -1,
                mask=c4_offs < C4_SPARSE_PADDED,
            )

    c128_should_compress = (seq_len % 128) == 0
    c128_out_loc = tl.where(c128_should_compress, raw_out_loc // 128, 0)
    c128_seq_lens_raw = seq_len // 128
    c128_seq_lens_clamp1 = tl.maximum(c128_seq_lens_raw, 1)

    tl.store(c128_out_loc_ptr + batch_id, c128_out_loc, mask=is_write_token)
    if WRITE_C128_RAW:
        tl.store(c128_seq_lens_raw_ptr + batch_id, c128_seq_lens_raw)
    tl.store(c128_seq_lens_clamp1_ptr + batch_id, c128_seq_lens_clamp1)

    if COMPUTE_PAGE_INDICES:
        page_indices_base = batch_id * c128_cur_max_seq_len
        for block_start in tl.range(0, c128_cur_max_seq_len, BLOCK_SIZE):
            offsets = block_start + tl.arange(0, BLOCK_SIZE)
            mask = offsets < c128_cur_max_seq_len

            page_idx = offsets // c128_page_size
            offset_in_page = offsets % c128_page_size

            page_mask = mask & (page_idx < max_pages)
            page_table_vals = tl.load(
                page_table_ptr + batch_id * max_pages + page_idx,
                mask=page_mask,
                other=0,
            )

            c_page_indices_vals = page_table_vals * c128_page_size + offset_in_page

            valid_mask = offsets < c128_seq_lens_raw
            c_page_indices_vals = tl.where(valid_mask, c_page_indices_vals, -1)

            tl.store(
                c128_page_indices_ptr + page_indices_base + offsets,
                c_page_indices_vals,
                mask=mask,
            )


def _init_compressed_attn_metadata_triton(
    seq_lens: torch.Tensor,
    raw_out_loc: torch.Tensor,
    page_table: Optional[torch.Tensor] = None,
    page_size: int = 0,
    compute_page_indices: bool = True,
    write_c128_seq_lens_raw: bool = False,
    c4_sparse_topk: int = 0,
) -> Tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    Optional[torch.Tensor],
    torch.Tensor,
    Optional[torch.Tensor],
    Optional[torch.Tensor],
    Optional[torch.Tensor],
]:
    bs = seq_lens.shape[0]
    # CP may add padding rows to the attention metadata, but those rows have
    # no cache-write locations. Keep the write buffers unpadded and mask those
    # rows in the kernel.
    num_write_tokens = raw_out_loc.shape[0]
    assert num_write_tokens <= bs, (
        f"raw_out_loc has {num_write_tokens} rows, expected at most {bs} metadata rows"
    )
    device = seq_lens.device

    c4_out_loc = torch.empty(num_write_tokens, dtype=torch.int64, device=device)
    c4_seq_lens_raw = torch.empty(bs, dtype=torch.int32, device=device)
    c4_seq_lens_clamp1 = torch.empty(bs, dtype=torch.int32, device=device)

    if c4_sparse_topk > 0:
        c4_sparse_padded = triton.cdiv(c4_sparse_topk, 64) * 64
        c4_sparse_topk_lengths = torch.empty(bs, dtype=torch.int32, device=device)
        c4_sparse_page_indices = torch.empty(
            bs, c4_sparse_padded, dtype=torch.int32, device=device
        )
        c4_block_size = min(triton.next_power_of_2(c4_sparse_padded), 512)
    else:
        c4_sparse_padded = 0
        c4_sparse_topk_lengths = None
        c4_sparse_page_indices = None
        c4_block_size = 64

    c128_out_loc = torch.empty(num_write_tokens, dtype=torch.int64, device=device)
    c128_seq_lens_raw = (
        torch.empty(bs, dtype=torch.int32, device=device)
        if write_c128_seq_lens_raw
        else None
    )
    c128_seq_lens_clamp1 = torch.empty(bs, dtype=torch.int32, device=device)

    if compute_page_indices:
        assert page_table is not None, (
            "page_table required when compute_page_indices=True"
        )
        assert page_size >= 128 and page_size % 128 == 0, (
            "page_size must be a multiple of 128 when compute_page_indices=True"
        )
        max_pages = page_table.shape[1]
        c128_page_size = page_size // 128
        c128_cur_max_seq_len = c128_page_size * max_pages
        c128_page_indices = torch.empty(
            bs, c128_cur_max_seq_len, dtype=torch.int32, device=device
        )
        BLOCK_SIZE = triton.next_power_of_2(max(c128_page_size, 64))
    else:
        max_pages = 0
        c128_page_size = 1
        c128_cur_max_seq_len = 0
        c128_page_indices = None
        BLOCK_SIZE = 64
        if page_table is None:
            page_table = torch.empty(0, dtype=torch.int32, device=device)

    grid = (bs,)
    _init_compressed_attn_metadata_kernel[grid](
        seq_lens,
        raw_out_loc,
        page_table,
        c4_out_loc,
        c4_seq_lens_raw,
        c4_seq_lens_clamp1,
        c4_sparse_topk_lengths
        if c4_sparse_topk_lengths is not None
        else c4_seq_lens_raw,
        c4_sparse_page_indices
        if c4_sparse_page_indices is not None
        else c4_seq_lens_raw,
        c128_out_loc,
        c128_seq_lens_raw if c128_seq_lens_raw is not None else c4_seq_lens_raw,
        c128_seq_lens_clamp1,
        c128_page_indices if c128_page_indices is not None else c4_seq_lens_raw,
        bs,
        num_write_tokens,
        max_pages,
        c128_cur_max_seq_len,
        c128_page_size,
        BLOCK_SIZE,
        compute_page_indices,
        write_c128_seq_lens_raw,
        c4_sparse_topk,
        c4_sparse_padded,
        c4_block_size,
    )

    return (
        c4_out_loc,
        c4_seq_lens_raw,
        c4_seq_lens_clamp1,
        c128_out_loc,
        c128_seq_lens_raw,
        c128_seq_lens_clamp1,
        c128_page_indices,
        c4_sparse_topk_lengths,
        c4_sparse_page_indices,
    )


def init_compression_metadata(
    seq_lens: torch.Tensor,
    raw_out_loc: torch.Tensor,
    page_table: Optional[torch.Tensor] = None,
    page_size: int = 0,
    compute_page_indices: bool = True,
    write_c128_seq_lens_raw: bool = False,
    c4_sparse_topk: int = 0,
) -> Tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    Optional[torch.Tensor],
    torch.Tensor,
    Optional[torch.Tensor],
    Optional[torch.Tensor],
    Optional[torch.Tensor],
]:
    return _init_compressed_attn_metadata_triton(
        seq_lens,
        raw_out_loc,
        page_table,
        page_size,
        compute_page_indices,
        write_c128_seq_lens_raw,
        c4_sparse_topk,
    )


@triton.jit
def _low_ratio_metadata(
    LENS,
    LOC,
    OUT1,
    LEN1,
    SPARSE1,
    PAGE1,
    OUT2,
    LEN2,
    SPARSE2,
    PAGE2,
    TOPK: tl.constexpr,
    PADDED: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    length = tl.load(LENS + row).to(tl.int32)
    loc = tl.load(LOC + row).to(tl.int64)
    len1, len2 = tl.maximum(length, 1), tl.maximum(length >> 1, 1)
    tl.store(OUT1 + row, loc)
    tl.store(OUT2 + row, tl.where((length & 1) == 0, loc >> 1, -1))
    tl.store(LEN1 + row, len1)
    tl.store(LEN2 + row, len2)
    tl.store(SPARSE1 + row, tl.minimum(len1, TOPK))
    tl.store(SPARSE2 + row, tl.minimum(len2, TOPK))
    cols = tl.arange(0, BLOCK)
    tl.store(PAGE1 + row * PADDED + cols, -1, cols < PADDED)
    tl.store(PAGE2 + row * PADDED + cols, -1, cols < PADDED)


class LowRatioMetadata(NamedTuple):
    """Per-request slots and lengths of the ratio-1 and ratio-2 compressed caches."""

    c1_out_loc: torch.Tensor
    c1_seq_lens: torch.Tensor
    c1_sparse_lens: torch.Tensor
    c1_page_indices: torch.Tensor
    c2_out_loc: torch.Tensor
    c2_seq_lens: torch.Tensor
    c2_sparse_lens: torch.Tensor
    c2_page_indices: torch.Tensor


def build_low_ratio_metadata(seq_lens, out_loc, topk) -> LowRatioMetadata:
    assert seq_lens.numel() == out_loc.numel()
    rows = seq_lens.numel()
    kw = dict(device=seq_lens.device, dtype=torch.int32)
    padded = triton.cdiv(topk, 64) * 64
    outputs = []
    for _ in range(2):
        outputs.extend(
            [
                torch.empty(rows, device=out_loc.device, dtype=torch.int64),
                torch.empty(rows, **kw),
                torch.empty(rows, **kw),
                torch.empty((rows, padded), **kw),
            ]
        )
    _low_ratio_metadata[(rows,)](
        seq_lens, out_loc, *outputs, topk, padded, triton.next_power_of_2(padded)
    )
    return LowRatioMetadata(*outputs)
