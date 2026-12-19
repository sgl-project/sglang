from __future__ import annotations

from dataclasses import dataclass

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.quantization.fp8_kernel import is_fp8_fnuz

fp8_dtype = torch.float8_e4m3fnuz if is_fp8_fnuz() else torch.float8_e4m3fn


@dataclass
class NopeFp8RopeBf16Pack:
    k_nope_fp8: torch.Tensor
    k_rope_bf16: torch.Tensor
    scale_k_nope_ue8m0: torch.Tensor

    def __post_init__(self):
        assert self.k_nope_fp8.shape[-1] == 448
        assert self.k_rope_bf16.shape[-1] == 64
        assert self.scale_k_nope_ue8m0.shape[-1] == 7


class SetKAndS:
    @classmethod
    def execute(cls, pool, buf, loc, nope_fp8_rope_bf16_pack: NopeFp8RopeBf16Pack):
        cls.triton(pool, buf, loc, nope_fp8_rope_bf16_pack)

    @classmethod
    def triton(cls, pool, buf, loc, nope_fp8_rope_bf16_pack: NopeFp8RopeBf16Pack):
        _set_k_and_s_triton(buf, loc, nope_fp8_rope_bf16_pack, pool.page_size)


def _set_k_and_s_triton(
    buf: torch.Tensor,
    loc: torch.Tensor,
    nope_fp8_rope_bf16_pack: NopeFp8RopeBf16Pack,
    page_size: int,
):
    if page_size <= 0:
        raise ValueError(f"page_size must be positive, got {page_size}")
    assert buf.ndim == 2, f"buf must be 2D [num_pages, bytes_per_page], got {buf.shape}"
    assert loc.ndim == 1, f"loc must be 1D [num_tokens], got {loc.shape}"
    num_pages, buf_numel_per_page = buf.shape
    (num_tokens_to_write,) = loc.shape

    k_nope, k_rope, scale_k_nope = (
        nope_fp8_rope_bf16_pack.k_nope_fp8,
        nope_fp8_rope_bf16_pack.k_rope_bf16,
        nope_fp8_rope_bf16_pack.scale_k_nope_ue8m0,
    )

    assert k_nope.ndim == 2 and k_rope.ndim == 2 and scale_k_nope.ndim == 2
    num_tokens_to_write_nope, nope_dim = k_nope.shape
    num_tokens_to_write_rope, rope_dim = k_rope.shape
    num_tokens_to_write_scale, scale_dim = scale_k_nope.shape

    assert (
        num_tokens_to_write
        == num_tokens_to_write_nope
        == num_tokens_to_write_rope
        == num_tokens_to_write_scale
    )

    assert buf.dtype == torch.uint8
    assert loc.dtype in [torch.int64, torch.int32], f"{loc.dtype=}"

    assert k_nope.dtype == fp8_dtype
    assert k_rope.dtype == torch.bfloat16
    assert scale_k_nope.dtype == torch.uint8, f"{scale_k_nope.dtype=}"

    assert buf.is_contiguous()
    assert k_nope.stride(-1) == 1, (
        f"k_nope last dim must be contiguous, got {k_nope.stride()}"
    )
    assert k_rope.stride(-1) == 1, (
        f"k_rope last dim must be contiguous, got {k_rope.stride()}"
    )
    assert scale_k_nope.stride(-1) == 1, (
        f"scale_k_nope last dim must be contiguous, got {scale_k_nope.stride()}"
    )

    nope_rope_bytes = nope_dim + rope_dim * 2
    s_offset_nbytes_in_page = page_size * nope_rope_bytes
    padded_scale_elems_per_token = scale_dim + 1
    min_page_bytes = s_offset_nbytes_in_page + page_size * padded_scale_elems_per_token
    if buf_numel_per_page % 2 != 0:
        raise ValueError(
            f"buf page byte stride must be even for bf16 rope view, got {buf_numel_per_page}"
        )
    if buf_numel_per_page < min_page_bytes:
        raise ValueError(
            f"buf page byte stride {buf_numel_per_page} is smaller than required "
            f"{min_page_bytes} for page_size={page_size}"
        )

    if num_tokens_to_write == 0:
        return

    buf_fp8 = buf.view(fp8_dtype)
    buf_bf16 = buf.view(torch.bfloat16)
    buf_uint8 = buf.view(torch.uint8)

    _set_k_and_s_triton_kernel[(num_tokens_to_write,)](
        buf_fp8,
        buf_bf16,
        buf_uint8,
        loc,
        k_nope,
        k_rope,
        scale_k_nope,
        loc.stride(0),
        k_nope.stride(0),
        k_rope.stride(0),
        scale_k_nope.stride(0),
        PAGE_SIZE=page_size,
        BUF_NUMEL_PER_PAGE=buf_numel_per_page,
        NUM_NOPE_ELEMS_PER_TOKEN=nope_dim,
        NUM_ROPE_ELEMS_PER_TOKEN=rope_dim,
        NUM_SCALE_ELEMS_PER_TOKEN=scale_dim,
        NUM_NOPE_ROPE_BYTES_PER_TOKEN=nope_rope_bytes,
        PADDED_SCALE_ELEMS_PER_TOKEN=padded_scale_elems_per_token,
        S_OFFSET_NBYTES_IN_PAGE=s_offset_nbytes_in_page,
        BLOCK_NOPE=512,
        BLOCK_ROPE=64,
        BLOCK_SCALE=8,
    )


@triton.jit
def _set_k_and_s_triton_kernel(
    buf_fp8_ptr,
    buf_bf16_ptr,
    buf_uint8_ptr,
    loc_ptr,
    k_nope_ptr,
    k_rope_ptr,
    scale_k_nope_ptr,
    loc_ptr_stride_0,
    k_nope_ptr_stride_0,
    k_rope_ptr_stride_0,
    scale_k_nope_ptr_stride_0,
    PAGE_SIZE: tl.constexpr,
    BUF_NUMEL_PER_PAGE: tl.constexpr,
    NUM_NOPE_ELEMS_PER_TOKEN: tl.constexpr,
    NUM_ROPE_ELEMS_PER_TOKEN: tl.constexpr,
    NUM_NOPE_ROPE_BYTES_PER_TOKEN: tl.constexpr,
    NUM_SCALE_ELEMS_PER_TOKEN: tl.constexpr,
    PADDED_SCALE_ELEMS_PER_TOKEN: tl.constexpr,
    S_OFFSET_NBYTES_IN_PAGE: tl.constexpr,
    BLOCK_NOPE: tl.constexpr,
    BLOCK_ROPE: tl.constexpr,
    BLOCK_SCALE: tl.constexpr,
):
    token_id = tl.program_id(0).to(tl.int64)
    loc = tl.load(loc_ptr + token_id * loc_ptr_stride_0).to(tl.int64)
    if loc < 0:
        return

    nope_range = tl.arange(0, BLOCK_NOPE).to(tl.int64)
    nope_mask = nope_range < NUM_NOPE_ELEMS_PER_TOKEN
    in_k_nope_offsets = token_id * k_nope_ptr_stride_0 + nope_range
    k_nope = tl.load(k_nope_ptr + in_k_nope_offsets, mask=nope_mask, other=0.0)

    rope_range = tl.arange(0, BLOCK_ROPE).to(tl.int64)
    rope_mask = rope_range < NUM_ROPE_ELEMS_PER_TOKEN
    in_k_rope_offsets = token_id * k_rope_ptr_stride_0 + rope_range
    k_rope = tl.load(k_rope_ptr + in_k_rope_offsets, mask=rope_mask, other=0.0)

    scale_range = tl.arange(0, BLOCK_SCALE).to(tl.int64)
    scale_mask = scale_range < NUM_SCALE_ELEMS_PER_TOKEN
    in_scale_k_offsets = token_id * scale_k_nope_ptr_stride_0 + scale_range
    k_scale = tl.load(scale_k_nope_ptr + in_scale_k_offsets, mask=scale_mask, other=0)

    loc_page_index = loc // PAGE_SIZE
    loc_token_offset_in_page = loc % PAGE_SIZE

    out_k_nope_offsets = (
        loc_page_index * BUF_NUMEL_PER_PAGE
        + loc_token_offset_in_page * NUM_NOPE_ROPE_BYTES_PER_TOKEN
        + nope_range
    )

    out_k_rope_offsets = (
        loc_page_index * (BUF_NUMEL_PER_PAGE // 2)
        + loc_token_offset_in_page * (NUM_NOPE_ROPE_BYTES_PER_TOKEN // 2)
        + (NUM_NOPE_ELEMS_PER_TOKEN // 2)
        + rope_range
    )

    out_s_offsets = (
        loc_page_index * BUF_NUMEL_PER_PAGE
        + S_OFFSET_NBYTES_IN_PAGE
        + loc_token_offset_in_page * PADDED_SCALE_ELEMS_PER_TOKEN
        + scale_range
    )

    tl.store(buf_fp8_ptr + out_k_nope_offsets, k_nope, mask=nope_mask)
    tl.store(buf_bf16_ptr + out_k_rope_offsets, k_rope, mask=rope_mask)
    tl.store(buf_uint8_ptr + out_s_offsets, k_scale, mask=scale_mask)
