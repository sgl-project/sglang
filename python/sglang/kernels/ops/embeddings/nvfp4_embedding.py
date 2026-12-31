"""Fused Triton NVFP4 (E2M1 + FP8 E4M3 block scale + FP32 global scale) embedding lookup."""

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.quantization.fp8_bytes import (
    e4m3_from_byte,
    fp8_loads_from_bytes,
)


@triton.jit
def _decode_fp4_e2m1(code):
    """Decode 4-bit E2M1 code (sign<<3 | exp<<1 | mant) to exact FP32 value."""
    sign = (code >> 3) & 1
    exp = (code >> 1) & 3
    mant = (code & 1).to(tl.float32)
    # Normal (exp in {1, 2, 3}): (1.0 + 0.5 * mant) * 2^(exp - 1)
    # Subnormal / zero (exp == 0): 0.5 * mant -> {0.0, 0.5}
    exp_pow2 = ((exp.to(tl.int32) + 126) << 23).to(tl.float32, bitcast=True)
    mag = tl.where(exp == 0, 0.5 * mant, (1.0 + 0.5 * mant) * exp_pow2)
    return tl.where(sign != 0, -mag, mag)


@triton.jit
def _nvfp4_embedding_lookup_kernel(
    weight_ptr,
    scale_ptr,
    scale_2_ptr,
    ids_ptr,
    out_ptr,
    half_dim: tl.constexpr,
    weight_stride0,
    scale_stride0,
    out_stride0,
    tp_vocab_start,
    tp_vocab_end,
    HALF_GROUP_SIZE: tl.constexpr,
    BLOCK_HALF: tl.constexpr,
    CHECK_BOUNDS: tl.constexpr,
    RAW_PTRS: tl.constexpr,
    FP8_FROM_BYTES: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col_block = tl.program_id(1)
    half_offsets = col_block * BLOCK_HALF + tl.arange(0, BLOCK_HALF)
    half_mask = half_offsets < half_dim

    token_id = tl.load(ids_ptr + row).to(tl.int64)
    if CHECK_BOUNDS:
        in_range = (token_id >= tp_vocab_start) & (token_id < tp_vocab_end)
        local_idx = tl.where(in_range, token_id - tp_vocab_start, 0)
        load_mask = half_mask & in_range
    else:
        local_idx = token_id
        load_mask = half_mask

    if RAW_PTRS:
        w_ptr = weight_ptr.to(tl.int64).to(tl.pointer_type(tl.uint8))
        if FP8_FROM_BYTES:
            s_ptr = scale_ptr.to(tl.int64).to(tl.pointer_type(tl.uint8))
        else:
            s_ptr = scale_ptr.to(tl.int64).to(tl.pointer_type(tl.float8e4nv))
    else:
        w_ptr = weight_ptr
        s_ptr = scale_ptr

    packed = tl.load(
        w_ptr + local_idx * weight_stride0 + half_offsets,
        mask=load_mask,
        other=0,
    ).to(tl.uint8)

    scale_offsets = half_offsets // HALF_GROUP_SIZE
    if FP8_FROM_BYTES:
        block_scale = e4m3_from_byte(
            tl.load(
                s_ptr + local_idx * scale_stride0 + scale_offsets,
                mask=load_mask,
                other=0,
            )
        )
    else:
        block_scale = tl.load(
            s_ptr + local_idx * scale_stride0 + scale_offsets,
            mask=load_mask,
            other=0.0,
        ).to(tl.float32)

    global_scale = tl.load(scale_2_ptr).to(tl.float32)
    eff_scale = block_scale * global_scale

    lo_val = _decode_fp4_e2m1(packed & 0x0F) * eff_scale
    hi_val = _decode_fp4_e2m1((packed >> 4) & 0x0F) * eff_scale

    out_vals = tl.interleave(lo_val, hi_val)
    if CHECK_BOUNDS:
        out_vals = tl.where(in_range, out_vals, 0.0)
    out_vals = out_vals.to(out_ptr.dtype.element_ty)

    out_offsets = col_block * (2 * BLOCK_HALF) + tl.arange(0, 2 * BLOCK_HALF)
    out_mask = out_offsets < (2 * half_dim)
    tl.store(
        out_ptr + row * out_stride0 + out_offsets,
        out_vals,
        mask=out_mask,
    )


def _select_block_half_and_warps(half_dim: int) -> tuple[int, int]:
    block_half = min(512, triton.next_power_of_2(half_dim))
    if block_half <= 64:
        num_warps = 2
    elif block_half <= 256:
        num_warps = 4
    else:
        num_warps = 8
    return block_half, num_warps


def nvfp4_embedding_lookup(
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    weight_scale_2: torch.Tensor,
    input_ids: torch.Tensor,
    *,
    group_size: int = 16,
    output_dtype: torch.dtype = torch.bfloat16,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fused NVFP4 embedding gather + dequantization.

    Parameters
    ----------
    weight : [vocab, hidden // 2] uint8 (even col in low nibble, odd col in high nibble)
    weight_scale : [vocab, hidden // group_size] float8_e4m3fn
    weight_scale_2 : scalar/[1] float32 global scale
    input_ids : arbitrary-shape int32/int64 token ids on CUDA
    group_size : even group size dividing hidden (typically 16)
    output_dtype : output floating dtype (e.g. bfloat16, float16, float32)
    out : optional preallocated contiguous output tensor of shape (*input_ids.shape, hidden).
    """
    half_dim = weight.shape[1]
    hidden_dim = half_dim * 2
    expected_shape = (*input_ids.shape, hidden_dim)
    if out is None:
        out = torch.empty(expected_shape, dtype=output_dtype, device=input_ids.device)
    elif tuple(out.shape) != expected_shape:
        raise ValueError(
            f"out shape {tuple(out.shape)} does not match expected {expected_shape}"
        )

    flat_ids = input_ids.reshape(-1)
    n_rows = flat_ids.numel()
    if n_rows == 0:
        return out

    if not flat_ids.is_contiguous():
        flat_ids = flat_ids.contiguous()
    flat_out = out.view(n_rows, hidden_dim)
    if flat_out.stride(1) != 1:
        raise ValueError("out must be contiguous along the last dimension")

    from_bytes = fp8_loads_from_bytes()
    scale_arg = weight_scale.view(torch.uint8) if from_bytes else weight_scale
    block_half, num_warps = _select_block_half_and_warps(half_dim)
    grid = (n_rows, triton.cdiv(half_dim, block_half))
    _nvfp4_embedding_lookup_kernel[grid](
        weight,
        scale_arg,
        weight_scale_2,
        flat_ids,
        flat_out,
        half_dim=half_dim,
        weight_stride0=weight.stride(0),
        scale_stride0=scale_arg.stride(0),
        out_stride0=flat_out.stride(0),
        tp_vocab_start=0,
        tp_vocab_end=0,
        HALF_GROUP_SIZE=group_size // 2,
        BLOCK_HALF=block_half,
        CHECK_BOUNDS=False,
        RAW_PTRS=False,
        FP8_FROM_BYTES=from_bytes,
        num_warps=num_warps,
    )
    return out


def nvfp4_embedding_gather_pinned(
    weight_ptr: int,
    weight_scale_ptr: int,
    weight_scale_2: torch.Tensor,
    ids: torch.Tensor,
    out: torch.Tensor,
    *,
    embedding_dim: int,
    tp_vocab_start: int,
    tp_vocab_end: int,
    group_size: int = 16,
) -> torch.Tensor:
    """Gather packed NVFP4 rows from a host/UVA table into out, zeroing out-of-shard ids."""
    flat_ids = ids.reshape(-1)
    n_rows = flat_ids.numel()
    if n_rows == 0:
        return out
    if not flat_ids.is_contiguous():
        flat_ids = flat_ids.contiguous()

    half_dim = embedding_dim // 2
    scale_dim = embedding_dim // group_size
    flat_out = out.view(n_rows, embedding_dim)
    if flat_out.stride(1) != 1:
        raise ValueError("out must be contiguous along the last dimension")

    block_half, num_warps = _select_block_half_and_warps(half_dim)
    grid = (n_rows, triton.cdiv(half_dim, block_half))
    _nvfp4_embedding_lookup_kernel[grid](
        weight_ptr,
        weight_scale_ptr,
        weight_scale_2,
        flat_ids,
        flat_out,
        half_dim=half_dim,
        weight_stride0=half_dim,
        scale_stride0=scale_dim,
        out_stride0=flat_out.stride(0),
        tp_vocab_start=tp_vocab_start,
        tp_vocab_end=tp_vocab_end,
        HALF_GROUP_SIZE=group_size // 2,
        BLOCK_HALF=block_half,
        CHECK_BOUNDS=True,
        RAW_PTRS=True,
        FP8_FROM_BYTES=fp8_loads_from_bytes(),
        num_warps=num_warps,
    )
    return out
