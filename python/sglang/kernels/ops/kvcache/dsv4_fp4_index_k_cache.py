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
def _gather_dequant_fp4_index_k_kernel(
    cache,
    cache_stride,
    slots,
    slots_stride,
    out,
    n,
    page_size: tl.constexpr,
    HAS_SLOTS: tl.constexpr,
    WORD_LOAD: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
):
    rows = tl.program_id(0).to(tl.int64) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS).to(
        tl.int64
    )
    valid = rows < n
    if HAS_SLOTS:
        slot = tl.load(
            slots + rows * slots_stride,
            mask=valid,
            other=0,
        ).to(tl.int64)
    else:
        slot = rows

    page = slot // page_size
    offset = slot - page * page_size
    page_base = cache + page * cache_stride.to(tl.int64)
    w = tl.arange(0, 16)

    if WORD_LOAD:
        pay_w = tl.load(
            page_base[:, None] + offset[:, None] * 16 + w[None, :],
            mask=valid[:, None],
            other=0,
        ).to(tl.uint32, bitcast=True)
        sf_w = tl.load(
            page_base + page_size * 16 + offset,
            mask=valid,
            other=0,
        ).to(tl.uint32, bitcast=True)
    else:
        pay_byte_base = page_base[:, None] + offset[:, None] * 64 + w[None, :] * 4
        b0 = tl.load(pay_byte_base + 0, mask=valid[:, None], other=0).to(tl.uint32)
        b1 = tl.load(pay_byte_base + 1, mask=valid[:, None], other=0).to(tl.uint32)
        b2 = tl.load(pay_byte_base + 2, mask=valid[:, None], other=0).to(tl.uint32)
        b3 = tl.load(pay_byte_base + 3, mask=valid[:, None], other=0).to(tl.uint32)
        pay_w = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)

        sf_byte_base = page_base + page_size * 64 + offset * 4
        sb0 = tl.load(sf_byte_base + 0, mask=valid, other=0).to(tl.uint32)
        sb1 = tl.load(sf_byte_base + 1, mask=valid, other=0).to(tl.uint32)
        sb2 = tl.load(sf_byte_base + 2, mask=valid, other=0).to(tl.uint32)
        sb3 = tl.load(sf_byte_base + 3, mask=valid, other=0).to(tl.uint32)
        sf_w = sb0 | (sb1 << 8) | (sb2 << 16) | (sb3 << 24)

    sf_shift = ((w // 4) * 8).to(tl.uint32)
    exp = ((sf_w[:, None] >> sf_shift[None, :]) & 0xFF).to(tl.uint32)
    subnorm_scale = tl.full([], 0x00400000, tl.uint32)
    scale_bits = tl.where(exp == 0, subnorm_scale, (exp << 23).to(tl.uint32))
    scale = scale_bits.to(tl.float32, bitcast=True)

    nib_shift = (tl.arange(0, 8) * 4).to(tl.uint32)
    code = ((pay_w[:, :, None] >> nib_shift[None, None, :]) & 0xF).to(tl.uint32)
    mag = (code & 7).to(tl.uint32)
    sign = ((code & 8) << 28).to(tl.uint32)
    half_bits = tl.full([], 0x3F000000, tl.uint32)
    zero_bits = tl.full([], 0, tl.uint32)
    mag_bits = tl.where(
        mag == 0,
        zero_bits,
        tl.where(
            mag == 1,
            half_bits,
            (half_bits + (mag << 22)).to(tl.uint32),
        ),
    )
    val = (sign | mag_bits).to(tl.float32, bitcast=True)

    out_vals = (val * scale[:, :, None]).to(tl.bfloat16)
    out_2d = tl.reshape(out_vals, (BLOCK_ROWS, 128))
    cols = tl.arange(0, 128).to(tl.int64)
    tl.store(out + rows[:, None] * 128 + cols[None, :], out_2d, mask=valid[:, None])


def gather_dequant_fp4_index_k(
    cache: torch.Tensor,
    slots: torch.Tensor | None,
    *,
    page_size: int,
    pool_size: int | None = None,
) -> torch.Tensor:
    """Gather and dequantize FP4 index-K cache entries to ``bfloat16`` ``[n, 128]``."""
    assert cache.is_cuda, f"expected CUDA cache tensor, got {cache.device}"
    assert cache.ndim == 2 and cache.dtype == torch.uint8, (
        f"expected 2D uint8 cache, got shape={cache.shape} dtype={cache.dtype}"
    )
    assert cache.shape[1] == page_size * INDEX_K_SLOT_BYTES and cache.stride(1) == 1, (
        f"unexpected cache layout shape={cache.shape} stride={cache.stride()} "
        f"for page_size={page_size}"
    )

    if slots is None:
        assert pool_size is not None, "pool_size is required when slots is None"
        n = int(pool_size)
        has_slots = False
        slots_arg = cache
        slots_stride = 0
    else:
        assert slots.ndim == 1, f"expected 1D slots tensor, got shape={slots.shape}"
        assert slots.device == cache.device, (
            f"device mismatch: slots={slots.device} cache={cache.device}"
        )
        assert slots.dtype in (
            torch.int32,
            torch.int64,
        ), f"unsupported slots dtype={slots.dtype}"
        n = int(slots.shape[0])
        has_slots = True
        slots_arg = slots
        slots_stride = int(slots.stride(0))

    out = torch.empty((n, 128), dtype=torch.bfloat16, device=cache.device)
    if n == 0:
        return out

    word_load = (
        cache.data_ptr() % 4 == 0
        and cache.storage_offset() % 4 == 0
        and cache.stride(0) % 4 == 0
    )
    if word_load:
        cache_arg = cache.view(torch.int32)
        cache_stride = int(cache_arg.stride(0))
    else:
        cache_arg = cache
        cache_stride = int(cache.stride(0))

    block_rows = 32
    _gather_dequant_fp4_index_k_kernel[(triton.cdiv(n, block_rows),)](
        cache_arg,
        cache_stride,
        slots_arg,
        slots_stride,
        out,
        n,
        page_size=page_size,
        HAS_SLOTS=has_slots,
        WORD_LOAD=word_load,
        BLOCK_ROWS=block_rows,
        num_warps=4,
    )
    return out
