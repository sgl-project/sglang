"""Quantize bf16 K/V rows to MXFP8 and scatter them into the paged KV cache."""

import torch
import triton
import triton.language as tl


@triton.jit
def _mxfp8_quant_store_qkv_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    loc_ptr,
    q8_ptr,
    sfq_ptr,
    kc_ptr,
    vc_ptr,
    sfk_ptr,
    sfv_ptr,
    sqt,
    sqh,
    skt,
    skh,
    svt,
    svh,
    cache_stride: tl.constexpr,
    sf_stride: tl.constexpr,
    INTERLEAVED: tl.constexpr,
    NQ: tl.constexpr,
    NKV: tl.constexpr,
    D: tl.constexpr,
    PAGE: tl.constexpr,
    BLOCK_SF: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    r = tl.program_id(1).to(tl.int64)
    myloc = tl.load(loc_ptr + t).to(tl.int64)
    # Slot 0 is the reserved CUDA-graph padding sink and negative slots are
    # unallocated sentinels; skip writes to them.
    if (r >= NQ) & (myloc <= 0):
        return
    SF: tl.constexpr = D // 32
    blk = tl.arange(0, BLOCK_SF)
    off2 = blk[:, None] * 32 + tl.arange(0, 32)[None, :]

    if r < NQ:
        src = q_ptr + t * sqt + r * sqh
    elif r < NQ + NKV:
        src = k_ptr + t * skt + (r - NQ) * skh
    else:
        src = v_ptr + t * svt + (r - NQ - NKV) * svh

    if BLOCK_SF == SF:
        x = tl.load(src + off2).to(tl.float32)
    else:
        sf_mask = blk < SF
        x = tl.load(src + off2, mask=sf_mask[:, None], other=0.0).to(tl.float32)
    amax = tl.maximum(tl.max(tl.abs(x), axis=1), 1e-30)
    scale_biased = tl.ceil(tl.log2(amax / 448.0)) + 127.0
    scale_biased = tl.minimum(tl.maximum(scale_biased, 0.0), 254.0)
    descale = tl.exp2(scale_biased - 127.0)
    xq = tl.clamp(x / descale[:, None], -448.0, 448.0).to(q8_ptr.dtype.element_ty)
    sf = scale_biased.to(tl.uint8)

    if r < NQ:
        if BLOCK_SF == SF:
            tl.store(q8_ptr + (t * NQ + r) * D + off2, xq)
            tl.store(sfq_ptr + (t * NQ + r) * SF + blk, sf)
        else:
            tl.store(q8_ptr + (t * NQ + r) * D + off2, xq, mask=sf_mask[:, None])
            tl.store(sfq_ptr + (t * NQ + r) * SF + blk, sf, mask=sf_mask)
    else:
        if r < NQ + NKV:
            h = r - NQ
            cache = kc_ptr
            sfb = sfk_ptr
        else:
            h = r - NQ - NKV
            cache = vc_ptr
            sfb = sfv_ptr
        if BLOCK_SF == SF:
            tl.store(cache + myloc * cache_stride + h * D + off2, xq)
        else:
            tl.store(
                cache + myloc * cache_stride + h * D + off2, xq, mask=sf_mask[:, None]
            )
        if INTERLEAVED:
            # BlockScaledBasicChunk byte layout (see mxfp8_interleave_sf.py):
            # a page block is (NKV, 32, PAGE//32, SF) bytes.
            po = myloc % PAGE
            base = (
                ((myloc // PAGE) * NKV + h) * (32 * (PAGE // 32) * SF)
                + (po % 32) * ((PAGE // 32) * SF)
                + (po // 32) * SF
            )
        else:
            base = myloc * sf_stride + h * SF
        if BLOCK_SF == SF:
            tl.store(sfb + base + blk, sf)
        else:
            tl.store(sfb + base + blk, sf, mask=sf_mask)


def quant_store_kv_mxfp8(
    k: torch.Tensor,
    v: torch.Tensor,
    loc: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    sfk: torch.Tensor,
    sfv: torch.Tensor,
    page_size: int = 128,
) -> None:
    """One kernel quantizes bf16 K/V rows, scatters the fp8 payload into the paged
    cache at `loc`, and writes interleaved or token-major UE8M0 scale rows."""
    T, NKV, D = k.shape
    interleaved = sfk.ndim == 5
    assert D % 32 == 0 and (not interleaved or page_size % 32 == 0)
    if T == 0 or NKV == 0 or D == 0:
        return
    assert k.stride(2) == 1 and v.stride(2) == 1
    assert k_cache.stride(0) == v_cache.stride(0) and sfk.stride(0) == sfv.stride(0)
    assert k_cache.stride(1) == v_cache.stride(1) == D
    assert k_cache.stride(2) == v_cache.stride(2) == 1
    _mxfp8_quant_store_qkv_kernel[(T, 2 * NKV)](
        k,  # unused q_ptr (same elem dtype)
        k,
        v,
        loc,
        k_cache,  # unused q8_ptr, supplies the fp8 store dtype
        sfk.view(torch.uint8),  # unused sfq_ptr (uint8, matches the dead store)
        k_cache,
        v_cache,
        sfk.view(torch.uint8),
        sfv.view(torch.uint8),
        0,
        0,
        k.stride(0),
        k.stride(1),
        v.stride(0),
        v.stride(1),
        cache_stride=k_cache.stride(0),
        sf_stride=sfk.stride(0),
        INTERLEAVED=interleaved,
        NQ=0,
        NKV=NKV,
        D=D,
        PAGE=page_size,
        BLOCK_SF=triton.next_power_of_2(D // 32),
    )
