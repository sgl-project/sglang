from typing import Optional, Union

import torch
import triton
import triton.language as tl

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import is_hip_runtime
from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
from sglang.kernels.ops.quantization.fp8_kernel import is_fp8_fnuz
from sglang.kernels.ops.quantization.fp8_utils import ue8m0_to_fp32 as _ue8m0_to_fp32
from sglang.srt.utils import is_gfx95_supported

fp8_dtype = torch.float8_e4m3fnuz if is_fp8_fnuz() else torch.float8_e4m3fn

# v4 KV cache layout (see kvcache.dsv4_main_kv_store._set_k_and_s_triton_kernel):
#   per-token: 448 fp8 nope + 64 bf16 rope (= 576 contiguous bytes) +
#              7 ue8m0 scales padded to 8 bytes.
#   per-page:  [token 0..P-1 nope+rope (P*576 bytes)] [token 0..P-1 scale (P*8 bytes)]
#              padded up to a multiple of 576.
DIM_NOPE = 448
DIM_ROPE = 64
TILE_SIZE = 64  # one nope scale tile = 64 fp8 values
NUM_SCALE_TILES = DIM_NOPE // TILE_SIZE  # 7
NOPE_ROPE_BYTES = DIM_NOPE + DIM_ROPE * 2  # 576
PADDED_SCALE_PER_TOKEN = NUM_SCALE_TILES + 1  # 8


def dequantize_k_cache_paged_dsv4(
    quant_k_cache: torch.Tensor,
    page_table_1_flattened: torch.Tensor,
    page_size: int,
    out: Optional[torch.Tensor] = None,
    layout: Union[KVLayout, str] = KVLayout.V4,
    sm90_tile: bool = False,
) -> torch.Tensor:
    """Dequantize the DeepSeek v4 paged KV cache for a list of token IDs.

    Args:
        quant_k_cache: (num_pages, bytes_per_page_padded) uint8.
        page_table_1_flattened: (num_tokens,) int — token IDs into the cache.
        page_size: number of tokens per page.
        out: optional (num_tokens, 1, DIM_NOPE + DIM_ROPE) bf16 destination.
            May be a slice of a larger workspace; the kernel uses out.stride(0)
            so contiguous-along-dim-0 slices work.
        layout: the cache's :class:`KVLayout`.
        sm90_tile: take the H20 grid of the V4 layout; the same bits.

    Returns:
        (num_tokens, 1, DIM_NOPE + DIM_ROPE) bfloat16.
    """
    layout = KVLayout.parse(layout)
    if layout is not KVLayout.V4:
        return dequantize_k_cache_paged_v41(
            quant_k_cache, page_table_1_flattened, page_size, out=out, layout=layout
        )
    assert quant_k_cache.is_contiguous()
    assert page_table_1_flattened.dtype in (torch.int32, torch.int64)
    page_table_1_flattened = page_table_1_flattened.contiguous()

    # The buffer's dtype is whatever the pool exposes (often bf16); the
    # underlying storage is uint8. Reinterpret to byte-space first.
    quant_k_cache_u8 = quant_k_cache.view(torch.uint8)
    num_tokens = page_table_1_flattened.shape[0]
    bytes_per_page = quant_k_cache_u8.shape[-1]
    s_offset_bytes = page_size * NOPE_ROPE_BYTES

    # Three typed views over the same underlying bytes.
    buf_fp8 = quant_k_cache_u8.view(fp8_dtype).reshape(-1)
    buf_bf16 = quant_k_cache_u8.view(torch.bfloat16).reshape(-1)
    buf_uint8 = quant_k_cache_u8.reshape(-1)

    if out is None:
        out = torch.empty(
            (num_tokens, 1, DIM_NOPE + DIM_ROPE),
            dtype=torch.bfloat16,
            device=quant_k_cache.device,
        )
    else:
        assert out.shape == (num_tokens, 1, DIM_NOPE + DIM_ROPE)
        assert out.dtype == torch.bfloat16

    # Measured on H20-3e (229K tokens: 8 x 2 warps 108 us, 16 x 4 114 us).
    tokens_per_prog, options = (8, {"num_warps": 2}) if sm90_tile else (4, {})
    _dequantize_k_cache_paged_kernel[(triton.cdiv(num_tokens, tokens_per_prog),)](
        out,
        buf_fp8,
        buf_bf16,
        buf_uint8,
        page_table_1_flattened,
        out.stride(0),
        num_tokens,
        BYTES_PER_PAGE=bytes_per_page,
        PAGE_SIZE=page_size,
        DIM_NOPE=DIM_NOPE,
        DIM_ROPE=DIM_ROPE,
        TILE_SIZE=TILE_SIZE,
        NUM_SCALE_TILES=NUM_SCALE_TILES,
        NOPE_ROPE_BYTES=NOPE_ROPE_BYTES,
        PADDED_SCALE_PER_TOKEN=PADDED_SCALE_PER_TOKEN,
        S_OFFSET_BYTES=s_offset_bytes,
        TOKENS_PER_PROG=tokens_per_prog,
        **options,
    )
    return out


def dequantize_k_cache_paged_v41(
    quant_k_cache: torch.Tensor,
    page_table_1_flattened: torch.Tensor,
    page_size: int,
    out: Optional[torch.Tensor] = None,
    layout: KVLayout = KVLayout.V41,
) -> torch.Tensor:
    """Dequantize a V4.1 paged cache (fp8 ``V41`` / ``V41_NEW`` or fp4 ``V41_FP4`` / ``V41_FP4_NEW``) for a list
    of token IDs into ``(num_tokens, 1, 512)`` bf16.

    Bit-exact with the pure-torch dequantizer of these formats.
    """
    layout = KVLayout.parse(layout)
    assert layout.encoding in (KVLayout.V41, KVLayout.V41_FP4), layout
    if is_hip_runtime():
        supported = is_gfx95_supported()
    else:
        supported = current_arch().is_sm_at_least(9)
    if not supported:
        raise RuntimeError(
            "DeepSeek V4.1 KV cache dequantization requires CUDA SM90 or newer, or gfx950"
        )
    assert quant_k_cache.is_contiguous()
    assert page_table_1_flattened.dtype in (torch.int32, torch.int64)
    page_table_1_flattened = page_table_1_flattened.contiguous()

    quant_k_cache_u8 = quant_k_cache.view(torch.uint8)
    num_tokens = page_table_1_flattened.shape[0]
    bytes_per_page = quant_k_cache_u8.shape[-1]
    assert bytes_per_page >= page_size * layout.bytes_per_token, (
        f"{bytes_per_page=} cannot hold {page_size} tokens of {layout}"
    )
    buf_fp8 = quant_k_cache_u8.view(fp8_dtype).reshape(-1)
    buf_uint8 = quant_k_cache_u8.reshape(-1)

    if out is None:
        out = torch.empty(
            (num_tokens, 1, DIM_NOPE + DIM_ROPE),
            dtype=torch.bfloat16,
            device=quant_k_cache.device,
        )
    else:
        assert out.shape == (num_tokens, 1, DIM_NOPE + DIM_ROPE)
        assert out.dtype == torch.bfloat16
    if num_tokens == 0:
        return out

    kernel = (
        _dequantize_k_cache_paged_v41_fp8_kernel
        if layout.encoding is KVLayout.V41
        else _dequantize_k_cache_paged_v41_fp4_kernel
    )
    data_stride, scale_base, scale_stride = layout.row_addressing(page_size)
    tokens_per_program = 8
    kernel[(triton.cdiv(num_tokens, tokens_per_program),)](
        out,
        buf_fp8,
        buf_uint8,
        page_table_1_flattened,
        num_tokens,
        out.stride(0),
        BYTES_PER_PAGE=bytes_per_page,
        PAGE_SIZE=page_size,
        DATA_BYTES=layout.data_bytes,
        SCALE_BYTES=layout.scale_bytes,
        TILE_SIZE=layout.tile_size,
        DATA_STRIDE=data_stride,
        SCALE_BASE=scale_base,
        SCALE_STRIDE=scale_stride,
        IS_HIP=is_hip_runtime(),
        TOKENS_PER_PROGRAM=tokens_per_program,
        num_warps=2,
    )
    return out


def gather_dequant_requant_fp8_paged_v41(
    quant_k_cache: torch.Tensor,
    page_table_1_flattened: torch.Tensor,
    page_size: int,
    extra_rows: int = 0,
    out: Optional[torch.Tensor] = None,
    layout: Union[KVLayout, str] = KVLayout.V41,
) -> torch.Tensor:
    """Gather and dequantize a V4.1 paged cache (``V41`` / ``V41_NEW`` fp8 or
    ``V41_FP4`` / ``V41_FP4_NEW`` fp4) directly into a flat FP8 workspace.

    Finite dequantized values outside the FP8 E4M3 finite range are clamped to
    ``[-fp8_max, fp8_max]`` so finite outliers never become FP8 NaN/Inf.
    ``extra_rows`` appends zero rows as a masked-index landing pad.
    """
    layout = KVLayout.parse(layout)
    assert layout.encoding in (KVLayout.V41, KVLayout.V41_FP4), layout
    if is_hip_runtime():
        supported = is_gfx95_supported()
    else:
        supported = current_arch().is_sm_at_least(9)
    if not supported:
        raise RuntimeError(
            "DeepSeek V4.1 KV cache FP8 gather requires CUDA SM90 or newer, or gfx950"
        )
    assert quant_k_cache.is_contiguous()
    assert page_table_1_flattened.dtype in (torch.int32, torch.int64)
    assert extra_rows >= 0
    # The fp8 / fp4 kernels read the page ids as a flat pointer, so a strided
    # 1-D view (a column of a page table) would be gathered at wrong offsets.
    page_table_1_flattened = page_table_1_flattened.contiguous()

    quant_k_cache_u8 = quant_k_cache.view(torch.uint8)
    num_tokens = page_table_1_flattened.shape[0]
    total_rows = num_tokens + extra_rows
    bytes_per_page = quant_k_cache_u8.shape[-1]
    assert bytes_per_page >= page_size * layout.bytes_per_token, (
        f"{bytes_per_page=} cannot hold {page_size} tokens of {layout}"
    )
    buf_fp8 = quant_k_cache_u8.view(fp8_dtype).reshape(-1)
    buf_uint8 = quant_k_cache_u8.reshape(-1)

    if out is None:
        out = torch.empty(
            (total_rows, 1, DIM_NOPE + DIM_ROPE),
            dtype=fp8_dtype,
            device=quant_k_cache.device,
        )
        if extra_rows:
            out[num_tokens:].zero_()
    else:
        assert out.shape == (total_rows, 1, DIM_NOPE + DIM_ROPE)
        assert out.dtype == fp8_dtype
        assert out.stride(-1) == 1
        if extra_rows:
            out[num_tokens:].zero_()

    if num_tokens == 0:
        return out

    kernel = (
        _dequantize_k_cache_paged_v41_fp8_kernel
        if layout.encoding is KVLayout.V41
        else _dequantize_k_cache_paged_v41_fp4_kernel
    )
    data_stride, scale_base, scale_stride = layout.row_addressing(page_size)
    tokens_per_program = 8
    fp8_max = float(torch.finfo(fp8_dtype).max)
    kernel[(triton.cdiv(num_tokens, tokens_per_program),)](
        out,
        buf_fp8,
        buf_uint8,
        page_table_1_flattened,
        num_tokens,
        out.stride(0),
        BYTES_PER_PAGE=bytes_per_page,
        PAGE_SIZE=page_size,
        DATA_BYTES=layout.data_bytes,
        SCALE_BYTES=layout.scale_bytes,
        TILE_SIZE=layout.tile_size,
        DATA_STRIDE=data_stride,
        SCALE_BASE=scale_base,
        SCALE_STRIDE=scale_stride,
        IS_HIP=is_hip_runtime(),
        TOKENS_PER_PROGRAM=tokens_per_program,
        OUTPUT_FP8=True,
        FP8_MAX=fp8_max,
        num_warps=2,
    )
    return out


def gather_dequant_requant_fp8_paged_dsv4(
    quant_k_cache: torch.Tensor,
    page_table_1_flattened: torch.Tensor,
    page_size: int,
    extra_rows: int = 0,
    out: Optional[torch.Tensor] = None,
    layout: Union[KVLayout, str] = KVLayout.V4,
) -> torch.Tensor:
    """Gather DeepSeek-V4/V4.1 paged KV cache into a flat FP8 workspace.

    This is the Q8KV8 sparse-prefill adapter for the DeepSeek-V4/V4.1 packed
    layouts. For ``KVLayout.V4`` it dequantizes the 448-dim nope region with
    UE8M0 per-64 scales and casts the 64-dim BF16 rope tail to FP8 using an
    8-tokens/program vectorized kernel; for V4.1 layouts (``V41`` /
    ``V41_NEW`` / ``V41_FP4`` / ``V41_FP4_NEW``) it dispatches to the
    8-tokens/program V4.1 FP8-output kernels.

    Finite dequantized values outside ``[-fp8_max, fp8_max]`` saturate cleanly
    instead of producing FP8 NaN/Inf, genuine NaNs are preserved, and negative
    (``-1``) page-table entries write zero rows without out-of-bounds loads.
    ``extra_rows`` appends zero rows for kernels that map masked sparse indices
    to a valid zero landing pad.
    """
    layout = KVLayout.parse(layout)
    if layout is not KVLayout.V4:
        return gather_dequant_requant_fp8_paged_v41(
            quant_k_cache,
            page_table_1_flattened,
            page_size,
            extra_rows=extra_rows,
            out=out,
            layout=layout,
        )
    assert quant_k_cache.is_contiguous()
    assert page_table_1_flattened.dtype in (torch.int32, torch.int64)
    page_table_1_flattened = page_table_1_flattened.contiguous()
    assert extra_rows >= 0

    quant_k_cache_u8 = quant_k_cache.view(torch.uint8)
    num_tokens = page_table_1_flattened.shape[0]
    total_rows = num_tokens + extra_rows
    bytes_per_page = quant_k_cache_u8.shape[-1]
    assert bytes_per_page >= page_size * layout.bytes_per_token, (
        f"{bytes_per_page=} cannot hold {page_size} tokens of {layout}"
    )
    s_offset_bytes = page_size * NOPE_ROPE_BYTES

    buf_fp8 = quant_k_cache_u8.view(fp8_dtype).reshape(-1)
    buf_bf16 = quant_k_cache_u8.view(torch.bfloat16).reshape(-1)
    buf_uint8 = quant_k_cache_u8.reshape(-1)

    if out is None:
        out = torch.empty(
            (total_rows, 1, DIM_NOPE + DIM_ROPE),
            dtype=fp8_dtype,
            device=quant_k_cache.device,
        )
        if extra_rows:
            out[num_tokens:].zero_()
    else:
        assert out.shape == (total_rows, 1, DIM_NOPE + DIM_ROPE)
        assert out.dtype == fp8_dtype
        assert out.stride(-1) == 1
        if extra_rows:
            out[num_tokens:].zero_()

    if num_tokens == 0:
        return out

    tokens_per_prog = 8
    fp8_max = float(torch.finfo(fp8_dtype).max)
    _gather_dequant_requant_fp8_paged_kernel[
        (triton.cdiv(num_tokens, tokens_per_prog),)
    ](
        out,
        buf_fp8,
        buf_bf16,
        buf_uint8,
        page_table_1_flattened,
        out.stride(0),
        num_tokens,
        BYTES_PER_PAGE=bytes_per_page,
        PAGE_SIZE=page_size,
        DIM_NOPE=DIM_NOPE,
        DIM_ROPE=DIM_ROPE,
        TILE_SIZE=TILE_SIZE,
        NUM_SCALE_TILES=NUM_SCALE_TILES,
        NOPE_ROPE_BYTES=NOPE_ROPE_BYTES,
        PADDED_SCALE_PER_TOKEN=PADDED_SCALE_PER_TOKEN,
        S_OFFSET_BYTES=s_offset_bytes,
        TOKENS_PER_PROG=tokens_per_prog,
        FP8_MAX=fp8_max,
        num_warps=2,
    )
    return out


@triton.jit
def _dequantize_k_cache_paged_kernel(
    output_ptr,
    buf_fp8_ptr,
    buf_bf16_ptr,
    buf_uint8_ptr,
    page_table_ptr,
    output_stride_0,
    num_tokens,
    BYTES_PER_PAGE: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    DIM_NOPE: tl.constexpr,
    DIM_ROPE: tl.constexpr,
    TILE_SIZE: tl.constexpr,
    NUM_SCALE_TILES: tl.constexpr,
    NOPE_ROPE_BYTES: tl.constexpr,
    PADDED_SCALE_PER_TOKEN: tl.constexpr,
    S_OFFSET_BYTES: tl.constexpr,
    TOKENS_PER_PROG: tl.constexpr,
):
    # TOKENS_PER_PROG tokens per program: one [T, NUM_SCALE_TILES, TILE_SIZE]
    # fp8 load, one [T, NUM_SCALE_TILES] scale load, one [T, DIM_ROPE] bf16
    # load. The one-token-per-program shape issued 64-element loads and left
    # the pass at ~12% of HBM peak; the dequant itself is elementwise, so the
    # grid shape does not change any output bit.
    token_ids = tl.program_id(0).to(tl.int64) * TOKENS_PER_PROG + tl.arange(
        0, TOKENS_PER_PROG
    ).to(tl.int64)
    tmask = token_ids < num_tokens
    loc = tl.load(page_table_ptr + token_ids, mask=tmask, other=0).to(tl.int64)
    page_idx = loc // PAGE_SIZE
    in_page = loc % PAGE_SIZE
    page_byte_base = page_idx * BYTES_PER_PAGE
    token_data_base = page_byte_base + in_page * NOPE_ROPE_BYTES
    token_scale_base = (
        page_byte_base + S_OFFSET_BYTES + in_page * PADDED_SCALE_PER_TOKEN
    )
    out_row_base = token_ids * output_stride_0

    # tl.arange needs a power of two; iterate the 8-padded scale row and mask
    # the pad tile off (NUM_SCALE_TILES == 7).
    tiles = tl.arange(0, PADDED_SCALE_PER_TOKEN)
    inner = tl.arange(0, TILE_SIZE)
    tile_mask = tmask[:, None, None] & (tiles < NUM_SCALE_TILES)[None, :, None]
    fp8_off = (
        token_data_base[:, None, None]
        + tiles[None, :, None] * TILE_SIZE
        + inner[None, None, :]
    )
    fp8_vals = tl.load(buf_fp8_ptr + fp8_off, mask=tile_mask, other=0.0).to(tl.float32)
    scale_u8 = tl.load(
        buf_uint8_ptr + token_scale_base[:, None] + tiles[None, :],
        mask=tmask[:, None],
        other=0,
    ).to(tl.int32)
    scale_pow2 = tl.exp2((scale_u8 - 127).to(tl.float32))
    out_off = (
        out_row_base[:, None, None]
        + tiles[None, :, None] * TILE_SIZE
        + inner[None, None, :]
    )
    tl.store(
        output_ptr + out_off,
        (fp8_vals * scale_pow2[:, :, None]).to(output_ptr.dtype.element_ty),
        mask=tile_mask,
    )

    rope_offs = tl.arange(0, DIM_ROPE)
    bf16_off = (token_data_base[:, None] + DIM_NOPE) // 2 + rope_offs[None, :]
    rope_data = tl.load(buf_bf16_ptr + bf16_off, mask=tmask[:, None], other=0.0)
    tl.store(
        output_ptr + out_row_base[:, None] + DIM_NOPE + rope_offs[None, :],
        rope_data,
        mask=tmask[:, None],
    )


@triton.jit
def _e2m1_code_to_fp32(code):
    # The 4-bit e2m1 code: bit 3 is the sign, bits 0-2 index into
    # [0, 0.5, 1, 1.5, 2, 3, 4, 6].
    m = code & 7
    e = m >> 1
    f = (m & 1).to(tl.float32)
    mag = tl.where(e == 0, 0.5 * f, tl.exp2((e - 1).to(tl.float32)) * (1.0 + 0.5 * f))
    # Set the sign bit directly: a negated zero must stay -0.0 (code 0x8).
    sign = (code & 8).to(tl.int32) << 28
    return (mag.to(tl.int32, bitcast=True) | sign).to(tl.float32, bitcast=True)


@triton.jit
def _v41_dequant_to_bf16(value, IS_HIP: tl.constexpr):
    result = value.to(tl.bfloat16)
    if IS_HIP:
        # HIP conversion can produce negative NaNs; match the torch format
        # reference's canonical positive BF16 NaN without changing finite bits.
        bits = result.to(tl.uint16, bitcast=True)
        bits = tl.where((bits & 0x7FFF) > 0x7F80, 0x7FC0, bits).to(tl.uint16)
        result = bits.to(tl.bfloat16, bitcast=True)
    return result


@triton.jit
def _clamp_finite_for_fp8(value, FP8_MAX: tl.constexpr):
    # Clamp finite values (and +-inf) to [-FP8_MAX, FP8_MAX] so finite
    # outliers saturate cleanly to +-FP8_MAX instead of becoming FP8 E4M3 NaN,
    # while preserving genuine NaNs (value != value).
    clamped = tl.minimum(tl.maximum(value, -FP8_MAX), FP8_MAX)
    return tl.where(value == value, clamped, value)


@triton.jit
def _dequantize_k_cache_paged_v41_fp8_kernel(
    output_ptr,
    buf_fp8_ptr,
    buf_uint8_ptr,
    page_table_ptr,
    num_tokens,
    output_stride_0,
    BYTES_PER_PAGE: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    DATA_BYTES: tl.constexpr,
    SCALE_BYTES: tl.constexpr,
    TILE_SIZE: tl.constexpr,
    DATA_STRIDE: tl.constexpr,
    SCALE_BASE: tl.constexpr,
    SCALE_STRIDE: tl.constexpr,
    IS_HIP: tl.constexpr,
    TOKENS_PER_PROGRAM: tl.constexpr,
    OUTPUT_FP8: tl.constexpr = False,
    FP8_MAX: tl.constexpr = 448.0,
):
    # V41: 512 e4m3 values per token, then 16 ue8m0 scales (one per 32 values).
    tl.static_assert(DATA_BYTES == 512 and SCALE_BYTES == 16 and TILE_SIZE == 32)
    token_id = tl.program_id(0).to(tl.int64) * TOKENS_PER_PROGRAM + tl.arange(
        0, TOKENS_PER_PROGRAM
    ).to(tl.int64)
    token_mask = token_id < num_tokens
    raw_loc = tl.load(page_table_ptr + token_id, mask=token_mask, other=-1).to(tl.int64)
    valid = token_mask & (raw_loc >= 0)
    loc = tl.where(valid, raw_loc, 0)
    page_idx = loc // PAGE_SIZE
    in_page = loc % PAGE_SIZE
    page_byte_base = page_idx * BYTES_PER_PAGE
    token_data_base = page_byte_base + in_page * DATA_STRIDE
    token_scale_base = page_byte_base + SCALE_BASE + in_page * SCALE_STRIDE

    offs = tl.arange(0, DATA_BYTES)
    load_mask = valid[:, None]
    store_mask = token_mask[:, None]
    vals = tl.load(
        buf_fp8_ptr + token_data_base[:, None] + offs[None, :],
        mask=load_mask,
        other=0.0,
    ).to(tl.float32)
    scale_u8 = tl.load(
        buf_uint8_ptr + token_scale_base[:, None] + (offs // TILE_SIZE)[None, :],
        mask=load_mask,
        other=0,
    )
    out = vals * _ue8m0_to_fp32(scale_u8)
    out_ptrs = output_ptr + token_id[:, None] * output_stride_0 + offs[None, :]
    if OUTPUT_FP8:
        tl.store(
            out_ptrs,
            _clamp_finite_for_fp8(out, FP8_MAX).to(output_ptr.dtype.element_ty),
            mask=store_mask,
        )
    else:
        tl.store(
            out_ptrs,
            _v41_dequant_to_bf16(out, IS_HIP),
            mask=store_mask,
        )


@triton.jit
def _dequantize_k_cache_paged_v41_fp4_kernel(
    output_ptr,
    buf_fp8_ptr,
    buf_uint8_ptr,
    page_table_ptr,
    num_tokens,
    output_stride_0,
    BYTES_PER_PAGE: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    DATA_BYTES: tl.constexpr,
    SCALE_BYTES: tl.constexpr,
    TILE_SIZE: tl.constexpr,
    DATA_STRIDE: tl.constexpr,
    SCALE_BASE: tl.constexpr,
    SCALE_STRIDE: tl.constexpr,
    IS_HIP: tl.constexpr,
    TOKENS_PER_PROGRAM: tl.constexpr,
    OUTPUT_FP8: tl.constexpr = False,
    FP8_MAX: tl.constexpr = 448.0,
):
    # V41_FP4: 512 e2m1 codes packed two per byte (even index in the low nibble),
    # then 32 e4m3 scales (one per 16 values).
    tl.static_assert(DATA_BYTES == 256 and SCALE_BYTES == 32 and TILE_SIZE == 16)
    token_id = tl.program_id(0).to(tl.int64) * TOKENS_PER_PROGRAM + tl.arange(
        0, TOKENS_PER_PROGRAM
    ).to(tl.int64)
    token_mask = token_id < num_tokens
    raw_loc = tl.load(page_table_ptr + token_id, mask=token_mask, other=-1).to(tl.int64)
    valid = token_mask & (raw_loc >= 0)
    loc = tl.where(valid, raw_loc, 0)
    page_idx = loc // PAGE_SIZE
    in_page = loc % PAGE_SIZE
    page_byte_base = page_idx * BYTES_PER_PAGE
    token_data_base = page_byte_base + in_page * DATA_STRIDE
    token_scale_base = page_byte_base + SCALE_BASE + in_page * SCALE_STRIDE

    boffs = tl.arange(0, DATA_BYTES)
    load_mask = valid[:, None]
    store_mask = token_mask[:, None]
    packed = tl.load(
        buf_uint8_ptr + token_data_base[:, None] + boffs[None, :],
        mask=load_mask,
        other=0,
    )
    # Byte j holds elements 2j (low nibble) and 2j + 1, both in tile (2j) // 16.
    scale_off = token_scale_base[:, None] + ((2 * boffs) // TILE_SIZE)[None, :]
    scale = tl.load(buf_fp8_ptr + scale_off, mask=load_mask, other=0.0).to(tl.float32)
    cols = tl.arange(0, 2 * DATA_BYTES)
    out_ptrs = output_ptr + token_id[:, None] * output_stride_0 + cols[None, :]
    if OUTPUT_FP8:
        lo_u8 = (
            _clamp_finite_for_fp8(_e2m1_code_to_fp32(packed & 0xF) * scale, FP8_MAX)
            .to(output_ptr.dtype.element_ty)
            .to(tl.uint8, bitcast=True)
        )
        hi_u8 = (
            _clamp_finite_for_fp8(_e2m1_code_to_fp32(packed >> 4) * scale, FP8_MAX)
            .to(output_ptr.dtype.element_ty)
            .to(tl.uint8, bitcast=True)
        )
        tl.store(
            out_ptrs,
            tl.interleave(lo_u8, hi_u8).to(output_ptr.dtype.element_ty, bitcast=True),
            mask=store_mask,
        )
    else:
        lo = _v41_dequant_to_bf16(_e2m1_code_to_fp32(packed & 0xF) * scale, IS_HIP)
        hi = _v41_dequant_to_bf16(_e2m1_code_to_fp32(packed >> 4) * scale, IS_HIP)
        tl.store(
            out_ptrs,
            tl.interleave(lo, hi),
            mask=store_mask,
        )


@triton.jit
def _gather_dequant_requant_fp8_paged_kernel(
    output_ptr,
    buf_fp8_ptr,
    buf_bf16_ptr,
    buf_uint8_ptr,
    page_table_ptr,
    output_stride_0,
    num_tokens,
    BYTES_PER_PAGE: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    DIM_NOPE: tl.constexpr,
    DIM_ROPE: tl.constexpr,
    TILE_SIZE: tl.constexpr,
    NUM_SCALE_TILES: tl.constexpr,
    NOPE_ROPE_BYTES: tl.constexpr,
    PADDED_SCALE_PER_TOKEN: tl.constexpr,
    S_OFFSET_BYTES: tl.constexpr,
    TOKENS_PER_PROG: tl.constexpr,
    FP8_MAX: tl.constexpr = 448.0,
):
    # TOKENS_PER_PROG tokens per program (matching _dequantize_k_cache_paged_kernel):
    # one [T, NUM_SCALE_TILES, TILE_SIZE] fp8 load (masking pad tile 7), one
    # [T, PADDED_SCALE_PER_TOKEN] scale load, and one [T, DIM_ROPE] bf16 rope load.
    # Clamps finite values to [-FP8_MAX, FP8_MAX] so finite outliers saturate
    # cleanly instead of turning into FP8 NaN, preserves genuine NaNs, and writes
    # zero rows for negative (-1) page-table entries without out-of-bounds loads.
    token_ids = tl.program_id(0).to(tl.int64) * TOKENS_PER_PROG + tl.arange(
        0, TOKENS_PER_PROG
    ).to(tl.int64)
    tmask = token_ids < num_tokens
    raw_loc = tl.load(page_table_ptr + token_ids, mask=tmask, other=-1).to(tl.int64)
    valid = tmask & (raw_loc >= 0)
    loc = tl.where(valid, raw_loc, 0)
    page_idx = loc // PAGE_SIZE
    in_page = loc % PAGE_SIZE
    page_byte_base = page_idx * BYTES_PER_PAGE
    token_data_base = page_byte_base + in_page * NOPE_ROPE_BYTES
    token_scale_base = (
        page_byte_base + S_OFFSET_BYTES + in_page * PADDED_SCALE_PER_TOKEN
    )
    out_row_base = token_ids * output_stride_0

    # tl.arange needs a power of two; iterate the 8-padded scale row and mask
    # the pad tile off (NUM_SCALE_TILES == 7).
    tiles = tl.arange(0, PADDED_SCALE_PER_TOKEN)
    inner = tl.arange(0, TILE_SIZE)
    tile_in_range = (tiles < NUM_SCALE_TILES)[None, :, None]
    load_tile_mask = valid[:, None, None] & tile_in_range
    store_tile_mask = tmask[:, None, None] & tile_in_range

    fp8_off = (
        token_data_base[:, None, None]
        + tiles[None, :, None] * TILE_SIZE
        + inner[None, None, :]
    )
    fp8_vals = tl.load(buf_fp8_ptr + fp8_off, mask=load_tile_mask, other=0.0).to(
        tl.float32
    )
    scale_u8 = tl.load(
        buf_uint8_ptr + token_scale_base[:, None] + tiles[None, :],
        mask=valid[:, None],
        other=0,
    ).to(tl.int32)
    scale_pow2 = tl.where(
        scale_u8 == 255, float("nan"), tl.exp2((scale_u8 - 127).to(tl.float32))
    )
    out_off = (
        out_row_base[:, None, None]
        + tiles[None, :, None] * TILE_SIZE
        + inner[None, None, :]
    )
    tl.store(
        output_ptr + out_off,
        _clamp_finite_for_fp8(fp8_vals * scale_pow2[:, :, None], FP8_MAX).to(
            output_ptr.dtype.element_ty
        ),
        mask=store_tile_mask,
    )

    rope_offs = tl.arange(0, DIM_ROPE)
    bf16_off = (token_data_base[:, None] + DIM_NOPE) // 2 + rope_offs[None, :]
    rope_data = tl.load(buf_bf16_ptr + bf16_off, mask=valid[:, None], other=0.0).to(
        tl.float32
    )
    tl.store(
        output_ptr + out_row_base[:, None] + DIM_NOPE + rope_offs[None, :],
        _clamp_finite_for_fp8(rope_data, FP8_MAX).to(output_ptr.dtype.element_ty),
        mask=tmask[:, None],
    )
