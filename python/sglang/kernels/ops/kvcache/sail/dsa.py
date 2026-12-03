from __future__ import annotations

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.quantization.sail.dsa import _mxfp4_quant


def quantize_store_mxfp4(keys, cache, loc, *, page_size, dcp_size=1, dcp_rank=0):
    """Fuse MXFP4 quantization with index-K storage, preserving the source amax floor."""
    keys = keys.contiguous().view(-1, 128)
    if keys.shape[0]:
        _mxfp4_quant[(triton.cdiv(keys.shape[0], 8),)](
            keys,
            cache,
            None,
            loc.contiguous(),
            keys.shape[0],
            True,
            8,
            page_size,
            cache.stride(0),
            dcp_size,
            dcp_rank,
        )


@triton.jit
def _store_rows(
    keys,
    scales,
    cache,
    loc,
    N: tl.constexpr,
    KEY_BYTES: tl.constexpr,
    SCALE_BYTES: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    CACHE_STRIDE: tl.constexpr,
    DCP_SIZE: tl.constexpr,
    DCP_RANK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    slot = tl.load(loc + row).to(tl.int64)
    owned = (slot >= 0) & (slot % DCP_SIZE == DCP_RANK)
    slot //= DCP_SIZE
    page, offset = slot // PAGE_SIZE, slot % PAGE_SIZE
    columns = tl.arange(0, BLOCK)
    key = tl.load(keys + row.to(tl.int64) * KEY_BYTES + columns, columns < KEY_BYTES, 0)
    tl.store(
        cache + page * CACHE_STRIDE + offset * KEY_BYTES + columns,
        key,
        owned & (columns < KEY_BYTES),
    )
    if SCALE_BYTES:
        scale = tl.load(
            scales + row.to(tl.int64) * SCALE_BYTES + columns, columns < SCALE_BYTES, 0
        )
        tl.store(
            cache
            + page * CACHE_STRIDE
            + PAGE_SIZE * KEY_BYTES
            + offset * SCALE_BYTES
            + columns,
            scale,
            owned & (columns < SCALE_BYTES),
        )


def store_index_rows(keys, scales, cache, loc, *, page_size, dcp_size=1, dcp_rank=0):
    """Store SAIL index-K: BF16 has no scales; INT8/MXFP4 use a separate scale region."""
    assert 0 <= dcp_rank < dcp_size
    if keys.shape[0] == 0:
        return
    keys = keys.contiguous().view(torch.uint8).flatten(1)
    scale_bytes = (
        0
        if scales is None
        else scales[0].numel() * scales.element_size()
        if scales.shape[0]
        else 4
    )
    scales = (
        keys
        if scales is None
        else scales.contiguous().view(torch.uint8).view(keys.shape[0], scale_bytes)
    )
    cache = cache.view(torch.uint8)
    assert cache.shape[1] == page_size * (keys.shape[1] + scale_bytes)
    if keys.shape[0]:
        _store_rows[(keys.shape[0],)](
            keys,
            scales,
            cache,
            loc.contiguous(),
            keys.shape[0],
            keys.shape[1],
            scale_bytes,
            page_size,
            cache.stride(0),
            dcp_size,
            dcp_rank,
            triton.next_power_of_2(keys.shape[1]),
        )


@triton.jit
def _gather_rows(
    cache,
    slots,
    keys,
    scales,
    N: tl.constexpr,
    KEY_BYTES: tl.constexpr,
    SCALE_BYTES: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    CACHE_STRIDE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    slot = tl.load(slots + row).to(tl.int64)
    page, offset = slot // PAGE_SIZE, slot % PAGE_SIZE
    columns = tl.arange(0, BLOCK)
    key = tl.load(
        cache + page * CACHE_STRIDE + offset * KEY_BYTES + columns,
        columns < KEY_BYTES,
        0,
    )
    tl.store(keys + row.to(tl.int64) * KEY_BYTES + columns, key, columns < KEY_BYTES)
    if SCALE_BYTES:
        scale = tl.load(
            cache
            + page * CACHE_STRIDE
            + PAGE_SIZE * KEY_BYTES
            + offset * SCALE_BYTES
            + columns,
            columns < SCALE_BYTES,
            0,
        )
        tl.store(
            scales + row.to(tl.int64) * SCALE_BYTES + columns,
            scale,
            columns < SCALE_BYTES,
        )


def gather_index_rows(cache, slots, *, page_size, key_bytes, scale_bytes):
    """Gather index-K by physical token slot, using int64 for all address calculations."""
    cache = cache.view(torch.uint8)
    slots = slots.contiguous()
    keys = torch.empty(
        (slots.numel(), key_bytes), dtype=torch.uint8, device=cache.device
    )
    scales = torch.empty(
        (slots.numel(), scale_bytes), dtype=torch.uint8, device=cache.device
    )
    if slots.numel():
        _gather_rows[(slots.numel(),)](
            cache,
            slots,
            keys,
            scales,
            slots.numel(),
            key_bytes,
            scale_bytes,
            page_size,
            cache.stride(0),
            triton.next_power_of_2(key_bytes),
        )
    return keys, scales
