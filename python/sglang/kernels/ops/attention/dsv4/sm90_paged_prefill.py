"""Build candidate score columns and packed FP8 K pages for Hopper paged prefill."""

import torch
import triton
import triton.language as tl


@triton.jit
def _expand_candidate_columns(
    blocks,
    ordinals,
    limits,
    positions,
    columns,
    nblocks: tl.constexpr,
    block_size: tl.constexpr,
    page_size: tl.constexpr,
    tile: tl.constexpr,
):
    row = tl.program_id(0)
    token = tl.program_id(1) * tile + tl.arange(0, tile)
    width = nblocks * block_size
    source = row * nblocks + token // block_size
    block = tl.load(blocks + source, token < width, other=-1)
    ordinal = tl.load(ordinals + source, token < width, other=0)
    position = block * block_size + token % block_size
    limit = tl.load(limits + row)
    position = tl.where((position >= 0) & (position < limit), position, 0)
    column = tl.maximum(ordinal, 0) * page_size + position % page_size
    dest = row * width + token
    tl.store(positions + dest, position, token < width)
    tl.store(columns + dest, column.to(tl.int64), token < width)


@triton.jit
def _count_candidate_positions(
    blocks,
    limits,
    lens,
    nblocks: tl.constexpr,
    block_size: tl.constexpr,
    tile: tl.constexpr,
):
    row = tl.program_id(0)
    ids = tl.arange(0, tile)
    block = tl.load(blocks + row * nblocks + ids, ids < nblocks, other=-1)
    limit = tl.load(limits + row)
    valid = tl.minimum(tl.maximum(limit - block * block_size, 0), block_size)
    tl.store(lens + row, tl.sum(tl.where(block >= 0, valid, 0)))


def prepare_candidate_columns(blocks, ordinals, limits, block_size, page_size):
    rows, nblocks = blocks.shape
    assert (
        blocks.is_contiguous() and ordinals.is_contiguous() and limits.is_contiguous()
    )
    width = nblocks * block_size
    positions = torch.empty((rows, width), device=blocks.device, dtype=blocks.dtype)
    columns = torch.empty_like(positions, dtype=torch.int64)
    lens = torch.empty_like(limits, dtype=torch.int32)
    _expand_candidate_columns[(rows, triton.cdiv(width, 512))](
        blocks,
        ordinals,
        limits,
        positions,
        columns,
        nblocks,
        block_size,
        page_size,
        512,
    )
    _count_candidate_positions[(rows,)](
        blocks, limits, lens, nblocks, block_size, triton.next_power_of_2(nblocks)
    )
    return positions, lens, columns


@triton.jit
def _widen_pages(
    payload,
    scales,
    table,
    keys_out,
    scales_out,
    nrows,
    page_size: tl.constexpr,
    tile_rows: tl.constexpr,
    max_shift: tl.constexpr,
):
    row = tl.program_id(0) * tile_rows + tl.arange(0, tile_rows)
    byte = tl.arange(0, 64)
    valid = row < nrows
    packed = tl.load(scales + row, valid, 0).to(tl.uint32)
    e0 = (packed & 255).to(tl.int32)
    e1 = ((packed >> 8) & 255).to(tl.int32)
    e2 = ((packed >> 16) & 255).to(tl.int32)
    e3 = (packed >> 24).to(tl.int32)
    largest = tl.maximum(tl.maximum(e0, e1), tl.maximum(e2, e3))
    exponent = ((packed[:, None] >> (8 * (byte[None, :] // 16))) & 255).to(tl.int32)
    shift = tl.minimum(largest[:, None] - exponent, max_shift)
    code = tl.load(
        payload + row[:, None].to(tl.int64) * 64 + byte[None, :], valid[:, None], 0
    )
    pair = tl.load(table + shift * 256 + code.to(tl.uint8).to(tl.int32))
    page, slot = (row // page_size).to(tl.int64), row % page_size
    # Each page stores all key bytes, followed by one FP32 scale per slot.
    key_pair = page * (page_size * 66) + slot * 64
    tl.store(keys_out + key_pair[:, None] + byte[None, :], pair, valid[:, None])
    # IEEE-754 bit pattern for 2**(largest - 133), including subnormals.
    normal = (largest - 6) << 23
    subnormal = 1 << (tl.minimum(largest, 6) + 16)
    bits = tl.where(largest >= 7, normal, subnormal)
    scale_index = page * (page_size * 33) + page_size * 32 + slot
    tl.store(scales_out + scale_index, bits, valid)


def widen_fp4_into_pages(payload, scales, page_size):
    from sglang.kernels.ops.quantization.fp4_to_fp8 import _fp4_byte_to_fp8_pair

    table = _fp4_byte_to_fp8_pair(payload.device)
    nrows = payload.shape[0]
    assert nrows % page_size == 0 and payload.shape == (nrows, 64)
    assert payload.is_contiguous() and scales.is_contiguous()
    cache = torch.empty(
        (nrows // page_size, page_size, 1, 132),
        dtype=torch.uint8,
        device=payload.device,
    )
    _widen_pages[(triton.cdiv(nrows, 16),)](
        payload,
        scales,
        table,
        cache.view(torch.int16),
        cache.view(torch.int32),
        nrows,
        page_size,
        16,
        table.numel() // 256 - 1,
    )
    return cache
