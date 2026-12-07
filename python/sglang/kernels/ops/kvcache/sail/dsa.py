from __future__ import annotations

from typing import Optional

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


_DEQUANT_FAST_TOKENS_PER_PROG = 4


def dequantize_k_cache_paged_dsa_dispatch(
    quant_k_cache: torch.Tensor,
    page_table_1_flattened: torch.Tensor,
    group_size: int = 128,
):
    """Serving entry: opt-in vectorized variant via SGLANG_DSA_DEQUANT_PAGED_FAST."""
    from sglang.kernels.ops.attention.dsa.dequant_k_cache import (
        dequantize_k_cache_paged_dsa,
    )
    from sglang.srt.environ import envs

    # The fast entry needs packed, contiguous rows; paged buffers with gaps
    # between pages (non-contiguous) stay on the legacy route even when the
    # opt-in switch is on, so enabling it can never regress such callers.
    if envs.SGLANG_DSA_DEQUANT_PAGED_FAST.get() and quant_k_cache.is_contiguous():
        return dequantize_k_cache_paged_fast_dsa(
            quant_k_cache, page_table_1_flattened, group_size
        )
    return dequantize_k_cache_paged_dsa(
        quant_k_cache, page_table_1_flattened, group_size
    )


def dequantize_k_cache_paged_fast_dsa(
    quant_k_cache: torch.Tensor,
    page_table_1_flattened: torch.Tensor,
    group_size: int = 128,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """BF16-output variant of ``dequantize_k_cache_paged_dsa`` (vectorized).

    Same math as the legacy kernel (fp8 -> f32 * group scale -> bf16; rope is a
    bf16 copy), but one program handles TOKENS_PER_PROG whole rows so each
    thread moves 16 contiguous bytes per access instead of 1.
    Opt-in: the serving dispatcher (dequantize_k_cache_paged_dsa_dispatch)
    selects this entry when SGLANG_DSA_DEQUANT_PAGED_FAST is set, otherwise the
    legacy kernel. Requires a packed fp8_e4m3 cache with contiguous rows;
    callers must not route non-packed paged buffers (gaps between pages)
    through this entry.
    """
    dim_quant = quant_k_cache.shape[-1]
    assert quant_k_cache.dtype == torch.float8_e4m3fn
    assert group_size == 128, "fast dequant assumes 128-wide NoPE groups"
    from sglang.kernels.ops.attention.dsa.dequant_k_cache import _infer_dsa_dims

    dim_nope, dim_rope = _infer_dsa_dims(dim_quant)
    quant_k_cache = quant_k_cache.view((-1, dim_quant))
    num_tokens = page_table_1_flattened.shape[0]
    num_tiles = dim_nope // group_size
    out_dim = dim_nope + dim_rope
    if out is None:
        output = torch.empty(
            (num_tokens, 1, out_dim), dtype=torch.bfloat16, device=quant_k_cache.device
        )
    else:
        assert out.dtype == torch.bfloat16 and out.is_contiguous()
        assert out.device == quant_k_cache.device
        output = out.view(num_tokens, 1, out_dim)

    input_nope_q = quant_k_cache[:, :dim_nope]
    input_nope_s = quant_k_cache[:, dim_nope : dim_nope + num_tiles * 4].view(
        torch.float32
    )
    input_rope = quant_k_cache[:, dim_nope + num_tiles * 4 :].view(torch.bfloat16)

    grid = (triton.cdiv(num_tokens, _DEQUANT_FAST_TOKENS_PER_PROG),)
    _dequantize_k_cache_paged_fast_kernel[grid](
        output.view(-1, out_dim),
        input_nope_q,
        input_nope_s,
        input_rope,
        page_table_1_flattened,
        num_tokens,
        output.view(-1, out_dim).stride(0),
        input_nope_q.stride(0),
        input_nope_s.stride(0),
        input_rope.stride(0),
        NUM_NOPE_BLOCKS=num_tiles,
        NUM_NOPE_BLOCKS_P2=triton.next_power_of_2(num_tiles),
        GROUP_SIZE=group_size,
        DIM_NOPE=dim_nope,
        DIM_ROPE=dim_rope,
        TOKENS_PER_PROG=_DEQUANT_FAST_TOKENS_PER_PROG,
        num_warps=4,
    )
    return output


@triton.jit
def _dequantize_k_cache_paged_fast_kernel(
    output_ptr,
    input_nope_q_ptr,
    input_nope_s_ptr,
    input_rope_ptr,
    page_table_1_ptr,
    num_tokens: int,
    output_stride_0: int,
    input_nope_q_stride_0: int,
    input_nope_s_stride_0: int,
    input_rope_stride_0: int,
    NUM_NOPE_BLOCKS: tl.constexpr,
    NUM_NOPE_BLOCKS_P2: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    DIM_NOPE: tl.constexpr,
    DIM_ROPE: tl.constexpr,
    TOKENS_PER_PROG: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_t = pid * TOKENS_PER_PROG + tl.arange(0, TOKENS_PER_PROG)
    in_range = offs_t < num_tokens
    paged = tl.load(page_table_1_ptr + offs_t, mask=in_range, other=0).to(tl.int64)
    offs_t64 = offs_t.to(tl.int64)

    # tl.arange needs a power-of-two extent: iterate the padded group axis and
    # mask off the lanes beyond the real tile count.
    offs_g = tl.arange(0, NUM_NOPE_BLOCKS_P2)
    g_mask = offs_g < NUM_NOPE_BLOCKS
    offs_i = tl.arange(0, GROUP_SIZE)

    ptr_q = (
        input_nope_q_ptr
        + paged[:, None, None] * input_nope_q_stride_0
        + offs_g[None, :, None] * GROUP_SIZE
        + offs_i[None, None, :]
    )
    q_mask = in_range[:, None, None] & g_mask[None, :, None]
    y_q = tl.load(ptr_q, mask=q_mask, other=0.0).to(tl.float32)
    ptr_s = input_nope_s_ptr + paged[:, None] * input_nope_s_stride_0 + offs_g[None, :]
    y_s = tl.load(ptr_s, mask=in_range[:, None] & g_mask[None, :], other=0.0)
    y = (y_q * y_s[:, :, None]).to(tl.bfloat16)
    dst_q = (
        output_ptr
        + offs_t64[:, None, None] * output_stride_0
        + offs_g[None, :, None] * GROUP_SIZE
        + offs_i[None, None, :]
    )
    tl.store(dst_q, y, mask=q_mask)

    if DIM_ROPE > 0:
        offs_r = tl.arange(0, DIM_ROPE)
        src_r = input_rope_ptr + paged[:, None] * input_rope_stride_0 + offs_r[None, :]
        data = tl.load(src_r, mask=in_range[:, None], other=0.0)
        dst_r = (
            output_ptr
            + offs_t64[:, None] * output_stride_0
            + DIM_NOPE
            + offs_r[None, :]
        )
        tl.store(dst_r, data, mask=in_range[:, None])
