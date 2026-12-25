"""Triton store of K rows into a V4.1 fp8 paged FlashMLA cache.

Serves the interleaved ``V41_NEW`` cache on XPU, the arrangement the XPU sparse
MLA reads; sgl-kernel-xpu's ``fused_store_cache_flashmla`` writes the block-split
``V41`` only. Bytes match ``quantize_k_cache_v41``: per 32 values one ue8m0 scale
``2 ** ceil(log2(max(amax, 1e-4) / 448))`` and the e4m3 codes of ``x / scale``.

Two inputs:

* already normed and rotated rows (the SWA ``store_cache`` path), stored as is;
* with ``freqs``, the un-rotated compressed-KV latent: the kernel applies what
  ``_rope_fq4(latent, freqs, 64, compressed_kv=True)`` does (RoPE of the 64-dim
  tail rounded to bf16, then the FP4 round-trip of ``fake_quant_compressed_kv``:
  e2m1 with one e4m3 scale per 16 values, rounded to bf16) before the MXFP8
  store, in the same launch. The cache then holds the reference model's FP4
  compressed-KV value, as the CUDA fused kernels store for fp8 layouts.
"""

from typing import Optional, Union

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout

_HEAD_DIM = 512
_TILE = 32
_NUM_TILES = _HEAD_DIM // _TILE
_ROPE_DIM = 64


@triton.jit
def _round_half_even(v):
    """Round non-negative fp32 to the nearest integer, ties to even (torch.round)."""
    r = tl.floor(v + 0.5)
    tie_to_odd = ((r - v) == 0.5) & ((r - 2.0 * tl.floor(r * 0.5)) == 1.0)
    return tl.where(tie_to_odd, r - 1.0, r)


@triton.jit
def _round_to_bf16(v):
    """fp32 -> bf16 -> fp32 with round-to-nearest-even on the bits (finite v), like
    ``v.to(torch.bfloat16).float()``, independent of how the backend lowers casts."""
    bits = v.to(tl.int32, bitcast=True)
    bits = (bits + (((bits >> 16) & 1) + 0x7FFF)) & -65536
    return bits.to(tl.float32, bitcast=True)


@triton.jit
def _round_to_e4m3(v):
    """fp32 v in [2**-9, 448] rounded to the nearest e4m3fn value, ties to even,
    like ``v.to(torch.float8_e4m3fn)``. Done on the exponent bits so it does not
    depend on how the backend lowers fp8 casts: 3 mantissa bits for normals
    (>= 2**-6), a fixed 2**-9 step for subnormals."""
    exp = ((v.to(tl.int32, bitcast=True) >> 23) & 0xFF) - 127
    step_exp = tl.maximum(exp, -6) - 3
    step = ((step_exp + 127) << 23).to(tl.float32, bitcast=True)
    return _round_half_even(v / step) * step


@triton.jit
def _rope_fake_quant_fp4(x, freqs_ptr, ROPE_DIM: tl.constexpr):
    """_rope_fq4(x, freqs, ROPE_DIM, compressed_kv=True) for one bf16 row given as
    fp32 [512]; freqs_ptr points at that row's interleaved (re, im) fp32 pairs."""
    HALF: tl.constexpr = 512 // 2
    NOPE_PAIRS: tl.constexpr = (512 - ROPE_DIM) // 2
    even, odd = tl.split(tl.reshape(x, (HALF, 2)))
    pair = tl.arange(0, HALF) - NOPE_PAIRS
    is_rope = pair >= 0
    j = tl.maximum(pair, 0)
    c = tl.load(freqs_ptr + 2 * j, mask=is_rope, other=1.0)
    s = tl.load(freqs_ptr + 2 * j + 1, mask=is_rope, other=0.0)
    # rope_tail: complex multiply in fp32, rounded to bf16; NoPE pairs untouched.
    re = _round_to_bf16(even * c - odd * s)
    im = _round_to_bf16(even * s + odd * c)
    even = tl.where(is_rope, re, even)
    odd = tl.where(is_rope, im, odd)
    y = tl.reshape(tl.interleave(even, odd), (32, 16))

    # fake_quant_compressed_kv: scale = e4m3(clamp(amax / 6, 2**-9, 448)).
    amax = tl.max(tl.abs(y), axis=1)
    scale = tl.minimum(tl.maximum(amax * (1.0 / 6.0), 2.0**-9), 448.0)
    scale = _round_to_e4m3(scale)
    scaled = tl.div_rn(y, scale[:, None])
    scaled = tl.minimum(tl.maximum(scaled, -6.0), 6.0)
    # round_fp4: e2m1 grid steps 0.5 / 1 / 2 below 2 / 4 / 6, ties to even.
    mag = tl.abs(scaled)
    step = tl.where(mag < 2.0, 0.5, tl.where(mag < 4.0, 1.0, 2.0))
    q = _round_half_even(tl.div_rn(mag, step)) * step
    # torch.sign: -1 for any negative value, even a subnormal the division may
    # flush to zero, but 0 for -0.0. Read it off the bits.
    y_bits = y.to(tl.int32, bitcast=True)
    q = tl.where((y_bits < 0) & ((y_bits & 0x7FFFFFFF) != 0), -q, q)
    deq = _round_to_bf16(q * scale[:, None])
    return tl.reshape(deq, (512,))


@triton.jit
def _store_cache_v41_kernel(
    input_ptr,
    cache_fp8_ptr,
    cache_u8_ptr,
    indices_ptr,
    freqs_ptr,
    input_row_stride,
    freqs_row_stride,
    num_pages,
    PAGE_SIZE: tl.constexpr,
    BYTES_PER_PAGE: tl.constexpr,
    DATA_STRIDE: tl.constexpr,
    SCALE_BASE: tl.constexpr,
    SCALE_STRIDE: tl.constexpr,
    NUM_TILES: tl.constexpr,
    TILE: tl.constexpr,
    ROPE_FQ4: tl.constexpr,
    ROPE_DIM: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    # Per-layer caches exceed 2 GiB: keep byte offsets in int64.
    loc = tl.load(indices_ptr + token).to(tl.int64)
    page = loc // PAGE_SIZE
    slot = loc % PAGE_SIZE
    # Negative slots and slots past the cache are skipped.
    valid = (loc >= 0) & (page < num_pages)
    if not valid:
        return

    tiles = tl.arange(0, NUM_TILES)
    cols = tiles[:, None] * TILE + tl.arange(0, TILE)[None, :]
    if ROPE_FQ4:
        row = tl.load(
            input_ptr + token * input_row_stride + tl.arange(0, NUM_TILES * TILE)
        ).to(tl.float32)
        row = _rope_fake_quant_fp4(row, freqs_ptr + token * freqs_row_stride, ROPE_DIM)
        x = tl.reshape(row, (NUM_TILES, TILE))
    else:
        x = tl.load(input_ptr + token * input_row_stride + cols).to(tl.float32)
    amax = tl.max(tl.abs(x), axis=1)
    # 2 ** ceil(log2(s)) from the fp32 bits, exact like the torch reference;
    # the 1e-4 floor applies to amax, so s >= 1e-4 / 448 is a normal float.
    bits = tl.div_rn(tl.maximum(amax, 1e-4), 448.0).to(tl.int32, bitcast=True)
    exponent = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).to(tl.int32)
    scale = (exponent << 23).to(tl.float32, bitcast=True)
    codes = (x / scale[:, None]).to(cache_fp8_ptr.dtype.element_ty)

    page_base = page * BYTES_PER_PAGE
    tl.store(cache_fp8_ptr + page_base + slot * DATA_STRIDE + cols, codes)
    tl.store(
        cache_u8_ptr + page_base + SCALE_BASE + slot * SCALE_STRIDE + tiles,
        exponent.to(tl.uint8),
    )


def store_cache_v41_triton(
    input: torch.Tensor,
    cache: torch.Tensor,
    indices: torch.Tensor,
    *,
    page_size: int,
    layout: Union[KVLayout, str],
    freqs: Optional[torch.Tensor] = None,
) -> None:
    """Quantize ``input`` ``[num_tokens, 512]`` (bf16 / fp16 / fp32, last dim
    contiguous) into the ``V41`` / ``V41_NEW`` paged ``cache``
    ``[num_pages, page_bytes]`` (1-byte dtype) at ``indices``; negative indices are
    skipped.

    ``freqs``: ``[num_tokens, 32]`` complex or ``[num_tokens, 64]`` fp32 (re / im
    interleaved), one row per input row. When given, ``input`` is the un-rotated
    bf16 compressed-KV latent and the kernel applies RoPE + the FP4 fake
    quantization of ``_rope_fq4(..., compressed_kv=True)`` before storing.
    """
    layout = KVLayout.parse(layout)
    assert layout.encoding is KVLayout.V41, f"{layout} is not a V4.1 fp8 layout"
    assert input.dim() == 2 and input.shape[1] == _HEAD_DIM, input.shape
    assert input.stride(1) == 1, "input rows must be contiguous"
    assert indices.dim() == 1 and indices.shape[0] == input.shape[0]
    cache_u8 = cache.view(torch.uint8)
    assert cache_u8.dim() == 2 and cache_u8.stride(1) == 1
    assert cache_u8.stride(0) == layout.page_bytes(page_size), (
        f"page stride {cache_u8.stride(0)} != {layout.page_bytes(page_size)} "
        f"for {layout} at page_size {page_size}"
    )
    num_tokens = input.shape[0]
    if num_tokens == 0:
        return
    rope_fq4 = freqs is not None
    if rope_fq4:
        # The FP4 round-trip reproduces the bf16 reference; rounding points differ
        # for other input dtypes.
        assert input.dtype == torch.bfloat16, input.dtype
        if freqs.is_complex():
            freqs = torch.view_as_real(freqs)
        freqs = freqs.reshape(freqs.shape[0], -1)
        assert freqs.shape == (num_tokens, _ROPE_DIM), freqs.shape
        assert freqs.dtype == torch.float32 and freqs.stride(1) == 1
    data_stride, scale_base, scale_stride = layout.row_addressing(page_size)
    _store_cache_v41_kernel[(num_tokens,)](
        input,
        cache_u8.view(torch.float8_e4m3fn),
        cache_u8,
        indices,
        freqs if rope_fq4 else input,  # unused without ROPE_FQ4
        input.stride(0),
        freqs.stride(0) if rope_fq4 else 0,
        cache_u8.shape[0],
        PAGE_SIZE=page_size,
        BYTES_PER_PAGE=cache_u8.stride(0),
        DATA_STRIDE=data_stride,
        SCALE_BASE=scale_base,
        SCALE_STRIDE=scale_stride,
        NUM_TILES=_NUM_TILES,
        TILE=_TILE,
        ROPE_FQ4=rope_fq4,
        ROPE_DIM=_ROPE_DIM,
    )
