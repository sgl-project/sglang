from __future__ import annotations

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.attention.dsv4.fp4_indexer import INDEX_K_SLOT_BYTES
from sglang.kernels.ops.quantization.fp4_indexer_quant import (
    quantize_fp4_indexer_row,
    quantize_fp4_indexer_tensor,
)

# quantize_fp4_indexer_tensor batches rows per CTA from this many tokens.
_FUSED_STORE_MAX_TOKENS = 4096


@triton.jit
def _quantize_store_fp4_index_k_cache_kernel(
    x,
    cache,
    loc,
    page_size: tl.constexpr,
    cache_stride: tl.constexpr,
    dcp_size: tl.constexpr,
    dcp_rank: tl.constexpr,
    RNE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    token_id = tl.program_id(0)
    offsets = tl.arange(0, BLOCK)
    row = x + token_id * (2 * BLOCK)
    values = tl.load(row + tl.arange(0, 2 * BLOCK)).to(tl.float32)
    v0 = tl.load(row + offsets * 2).to(tl.float32)
    v1 = tl.load(row + offsets * 2 + 1).to(tl.float32)
    k, sf = quantize_fp4_indexer_row(
        values, v0, v1, BLOCK_N=2 * BLOCK, GROUP_N=32, RNE=RNE
    )

    # int64: a strided page offset can exceed int32 range.
    cache_loc = tl.load(loc + token_id).to(tl.int64)
    # DCP: loc holds widened slots; this rank stores slot // dcp_size of the slots it owns.
    owned = (cache_loc >= 0) & (cache_loc % dcp_size == dcp_rank)
    cache_loc = cache_loc // dcp_size
    page = cache_loc // page_size
    page_offset = cache_loc - page * page_size
    tl.store(
        cache + page * cache_stride + page_offset * BLOCK + offsets,
        k,
        mask=owned & (offsets >= 0),
    )
    sf_offsets = tl.arange(0, 4)
    tl.store(
        cache + page * cache_stride + page_size * BLOCK + page_offset * 4 + sf_offsets,
        (sf >> (sf_offsets * 8)) & 0xFF,
        mask=owned & (sf_offsets >= 0),
    )


@triton.jit
def _store_fp4_index_k_cache_kernel(
    k_fp4,
    k_sf,
    cache,
    loc,
    page_size: tl.constexpr,
    cache_stride: tl.constexpr,
    dcp_size: tl.constexpr,
    dcp_rank: tl.constexpr,
    BLOCK: tl.constexpr,
):
    token_id = tl.program_id(0)
    offsets = tl.arange(0, BLOCK)
    # int64: a strided page offset can exceed int32 range.
    cache_loc = tl.load(loc + token_id).to(tl.int64)
    # DCP: loc holds widened slots; this rank stores slot // dcp_size of the slots it owns.
    owned = (cache_loc >= 0) & (cache_loc % dcp_size == dcp_rank)
    cache_loc = cache_loc // dcp_size
    page = cache_loc // page_size
    page_offset = cache_loc - page * page_size

    k = tl.load(k_fp4 + token_id * BLOCK + offsets)
    tl.store(
        cache + page * cache_stride + page_offset * BLOCK + offsets,
        k,
        mask=owned & (offsets >= 0),
    )

    sf = tl.load(k_sf + token_id)
    sf_offsets = tl.arange(0, 4)
    sf_bytes = (sf >> (sf_offsets * 8)) & 0xFF
    tl.store(
        cache + page * cache_stride + page_size * BLOCK + page_offset * 4 + sf_offsets,
        sf_bytes,
        mask=owned & (sf_offsets >= 0),
    )


def store_fp4_index_k_cache(
    input: torch.Tensor,
    cache: torch.Tensor,
    loc: torch.Tensor,
    *,
    page_size: int,
    rne: bool = False,
    dcp_size: int = 1,
    dcp_rank: int = 0,
) -> None:
    assert input.shape[-1] == 128
    assert 0 <= dcp_rank < dcp_size, f"{dcp_rank=} {dcp_size=}"
    input = input.contiguous()
    n_tokens = input.numel() // input.shape[-1]
    assert cache.shape[1] == page_size * INDEX_K_SLOT_BYTES
    # Pages may be slices of larger per-page entries; the kernel follows stride(0).
    assert cache.stride(1) == 1, f"{cache.stride()=}"

    if n_tokens == 0:
        return
    if n_tokens < _FUSED_STORE_MAX_TOKENS:
        _quantize_store_fp4_index_k_cache_kernel[(n_tokens,)](
            input,
            cache,
            loc,
            page_size,
            cache.stride(0),
            dcp_size,
            dcp_rank,
            RNE=rne,
            BLOCK=64,
        )
        return
    k_fp4, k_sf = quantize_fp4_indexer_tensor(input, rne=rne)
    assert k_fp4.shape == (n_tokens, 64)
    assert k_sf.shape == (n_tokens,)
    _store_fp4_index_k_cache_kernel[(n_tokens,)](
        k_fp4.view(torch.uint8),
        k_sf,
        cache,
        loc,
        page_size,
        cache.stride(0),
        dcp_size,
        dcp_rank,
        BLOCK=64,
    )


@triton.jit
def _gather_fp4_index_k_kernel(
    cache,
    cache_stride,
    slots,
    payload,
    scales,
    n,
    page_size: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
):
    # int32 view of a page: page_size * 16 payload words, then page_size scale words.
    rows = tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    valid = rows < n
    slot = tl.load(slots + rows, valid, 0).to(tl.int64)
    page = slot // page_size
    offset = slot - page * page_size
    page_base = cache + page * cache_stride
    words = tl.arange(0, 16)
    payload_words = tl.load(
        page_base[:, None] + offset[:, None] * 16 + words[None, :], valid[:, None]
    )
    tl.store(
        payload + rows[:, None].to(tl.int64) * 16 + words[None, :],
        payload_words,
        valid[:, None],
    )
    tl.store(scales + rows, tl.load(page_base + page_size * 16 + offset, valid), valid)


def gather_fp4_index_k(
    cache: torch.Tensor, slots: torch.Tensor, *, page_size: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Packed fp4 rows at ``slots`` of the index-K ``cache`` (``[pages, page_size *
    68]`` uint8, ``store_fp4_index_k_cache``'s layout): (payload int8 ``[n, 64]``,
    ue8m0 scales packed int32 ``[n]``), the layout ``quantize_fp4_indexer_tensor``
    returns."""
    assert cache.shape[1] == page_size * INDEX_K_SLOT_BYTES and cache.stride(1) == 1
    # The kernel addresses slots as `slots + rows`, so a strided view would be read
    # as if its elements were packed.
    assert slots.is_contiguous()
    words = cache.view(torch.int32)
    n = slots.shape[0]
    payload = torch.empty((n, 16), device=cache.device, dtype=torch.int32)
    scales = torch.empty((n,), device=cache.device, dtype=torch.int32)
    if n > 0:
        block_rows = 64
        _gather_fp4_index_k_kernel[(triton.cdiv(n, block_rows),)](
            words,
            words.stride(0),
            slots,
            payload,
            scales,
            n,
            page_size,
            BLOCK_ROWS=block_rows,
            num_warps=4,
        )
    return payload.view(torch.int8), scales


@triton.jit
def _e2m1_nibble_to_fp32(code):
    sign = (code & 8).to(tl.uint32) << 28
    mag = code & 7
    e = mag >> 1
    m = mag & 1
    mag_bits = tl.where(
        mag == 0,
        0,
        tl.where(
            mag == 1,
            0x3F000000,
            ((126 + e).to(tl.uint32) << 23) | (m.to(tl.uint32) << 22),
        ),
    )
    return (sign | mag_bits).to(tl.float32, bitcast=True)


@triton.jit
def _dequant_fp4_index_k_kernel(
    cache_ptr,
    cache_stride,
    slots_ptr,
    out_ptr,
    n,
    page_size: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    IS_HIP: tl.constexpr,
):
    rows = tl.program_id(0).to(tl.int64) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS).to(
        tl.int64
    )
    valid = rows < n
    slot = tl.load(slots_ptr + rows, mask=valid, other=0).to(tl.int64)
    page = slot // page_size
    off = slot - page * page_size
    page_base = cache_ptr + page * cache_stride

    boffs = tl.arange(0, 64)
    packed = tl.load(
        page_base[:, None] + off[:, None] * 64 + boffs[None, :],
        mask=valid[:, None],
        other=0,
    ).to(tl.uint32)
    scale_u8 = tl.load(
        page_base[:, None] + page_size * 64 + off[:, None] * 4 + (boffs // 16)[None, :],
        mask=valid[:, None],
        other=0,
    ).to(tl.uint32)

    is_zero_exp = scale_u8 == 0
    scale = tl.where(is_zero_exp, 0x00800000, scale_u8 << 23).to(
        tl.float32, bitcast=True
    )
    lo = _e2m1_nibble_to_fp32(packed & 0xF)
    hi = _e2m1_nibble_to_fp32((packed >> 4) & 0xF)
    lo_bf16 = (tl.where(is_zero_exp, lo * 0.5, lo) * scale).to(tl.bfloat16)
    hi_bf16 = (tl.where(is_zero_exp, hi * 0.5, hi) * scale).to(tl.bfloat16)
    out = tl.interleave(lo_bf16, hi_bf16)
    if IS_HIP:
        bits = out.to(tl.uint16, bitcast=True)
        out = (
            tl.where((bits & 0x7FFF) > 0x7F80, 0x7FC0, bits)
            .to(tl.uint16)
            .to(tl.bfloat16, bitcast=True)
        )
    out_cols = tl.arange(0, 128)
    tl.store(
        out_ptr + rows[:, None] * 128 + out_cols[None, :],
        out,
        mask=valid[:, None],
    )


def dequant_fp4_index_k(
    cache: torch.Tensor, slots: torch.Tensor, *, page_size: int
) -> torch.Tensor:
    """Dequantize packed fp4 index-K rows at ``slots`` into bf16 ``[n, 128]``."""
    assert cache.shape[1] == page_size * INDEX_K_SLOT_BYTES and cache.stride(1) == 1
    slots = slots.contiguous()
    n = slots.shape[0]
    out = torch.empty((n, 128), device=cache.device, dtype=torch.bfloat16)
    if n > 0:
        cache_u8 = cache.view(torch.uint8)
        block_rows = 32
        _dequant_fp4_index_k_kernel[(triton.cdiv(n, block_rows),)](
            cache_u8,
            cache_u8.stride(0),
            slots,
            out,
            n,
            page_size,
            BLOCK_ROWS=block_rows,
            IS_HIP=torch.version.hip is not None,
            num_warps=4,
        )
    return out
