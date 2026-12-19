# SPDX-License-Identifier: Apache-2.0
"""Common NVFP4 checkpoint layout and block-16 primitives for Triton encoders/decoders."""

import triton
import triton.language as tl


@triton.jit
def _quantize_nvfp4_block16(
    vals_vk,
    global_scale,
    BV: tl.constexpr,
):
    """Quantize a [BV, 16] FP32 tile (16 contiguous K values per V row) into
    packed uint8 E2M1 nibbles [BV, 8] and E4M3 FP8 block scales [BV] (uint8)."""
    # Match PyTorch FP32 division before rounding to BF16 at block boundaries.
    norm = tl.div_rn(vals_vk, global_scale).to(tl.bfloat16).to(tl.float32)
    block_amax = tl.max(tl.abs(norm), axis=1)
    block_scale_fp8 = tl.minimum(block_amax / 6.0, 448.0).to(tl.float8e4nv)
    block_scale_f32 = block_scale_fp8.to(tl.float32)
    inv_scale = tl.where(block_scale_f32 > 0.0, 1.0 / block_scale_f32, 0.0)
    q_in = norm * inv_scale[:, None]

    sign = tl.where(q_in < 0.0, 8, 0).to(tl.uint8)
    ax = tl.abs(q_in)
    # Exact IEEE-754 round-to-nearest-even thresholds for FP4 E2M1 levels
    # {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}.
    mag = (
        (ax > 0.25).to(tl.uint8)
        + (ax >= 0.75).to(tl.uint8)
        + (ax > 1.25).to(tl.uint8)
        + (ax >= 1.75).to(tl.uint8)
        + (ax > 2.5).to(tl.uint8)
        + (ax >= 3.5).to(tl.uint8)
        + (ax > 5.0).to(tl.uint8)
    )
    nib = sign | mag
    nib_even, nib_odd = tl.split(tl.reshape(nib, (BV, 8, 2)))
    packed_bytes = nib_even | (nib_odd << 4)
    scale_u8 = block_scale_fp8.to(tl.uint8, bitcast=True)
    return packed_bytes, scale_u8


@triton.jit
def _store_global_scale_bytes(dst_ptr, global_scale):
    gs_u32 = global_scale.to(tl.uint32, bitcast=True)
    tl.store(dst_ptr + 0, (gs_u32 & 0xFF).to(tl.uint8))
    tl.store(dst_ptr + 1, ((gs_u32 >> 8) & 0xFF).to(tl.uint8))
    tl.store(dst_ptr + 2, ((gs_u32 >> 16) & 0xFF).to(tl.uint8))
    tl.store(dst_ptr + 3, ((gs_u32 >> 24) & 0xFF).to(tl.uint8))


@triton.jit
def store_nvfp4_tile(
    base,
    values,
    global_scale,
    v,
    vt,
    kt,
    head,
    BV: tl.constexpr,
    DV: tl.constexpr,
    DK: tl.constexpr,
    DATA_BYTES: tl.constexpr,
    SCALE_BYTES: tl.constexpr,
):
    """Write one V tile and 16 K values per row into a packed checkpoint."""
    packed_bytes, scale_u8 = _quantize_nvfp4_block16(values, global_scale, BV)
    pair_offs = tl.arange(0, 8)
    data_ptr = base + (head * DV + v[:, None]) * (DK // 2) + kt * 8 + pair_offs[None, :]
    tl.store(data_ptr, packed_bytes, mask=v[:, None] < DV)

    scale_ptr = base + DATA_BYTES + (head * DV + v) * (DK // 16) + kt
    tl.store(scale_ptr, scale_u8, mask=v < DV)

    if (vt == 0) & (kt == 0) & (head == 0):
        _store_global_scale_bytes(base + DATA_BYTES + SCALE_BYTES, global_scale)


@triton.jit
def decode_nvfp4_e2m1(n):
    """Bit-exact FP4 E2M1 nibble [0..15] -> FP32 without SFU exp2."""
    nu = n.to(tl.uint32)
    mag = nu & 7
    exp = mag >> 1
    mant = mag & 1
    norm_bits = ((exp + 126) << 23) | (mant << 22)
    mag_bits = tl.where(mag == 0, 0, tl.where(mag == 1, 0x3F000000, norm_bits))
    sign_bits = tl.where(mag != 0, (nu & 8) << 28, 0)
    return (sign_bits | mag_bits).to(tl.float32, bitcast=True)


@triton.jit
def store_nvfp4_full_k_tile(
    base,
    values,
    global_scale,
    v,
    vt,
    head,
    BV: tl.constexpr,
    DV: tl.constexpr,
    DK: tl.constexpr,
    DATA_BYTES: tl.constexpr,
    SCALE_BYTES: tl.constexpr,
):
    """Quantize a [BV, DK] FP32 tile (DK power-of-2, divisible by 16) and write
    coalesced data [BV, DK // 2] and E4M3 scales [BV, DK // 16]."""
    NUM_BLOCKS: tl.constexpr = DK // 16
    vals_3d = tl.reshape(values, (BV, NUM_BLOCKS, 16))
    norm = tl.div_rn(vals_3d, global_scale).to(tl.bfloat16).to(tl.float32)
    block_amax = tl.max(tl.abs(norm), axis=2)
    block_scale_fp8 = tl.minimum(block_amax / 6.0, 448.0).to(tl.float8e4nv)
    block_scale_f32 = block_scale_fp8.to(tl.float32)
    inv_scale = tl.where(block_scale_f32 > 0.0, 1.0 / block_scale_f32, 0.0)
    q_in = norm * inv_scale[:, :, None]

    sign = tl.where(q_in < 0.0, 8, 0).to(tl.uint8)
    ax = tl.abs(q_in)
    mag = (
        (ax > 0.25).to(tl.uint8)
        + (ax >= 0.75).to(tl.uint8)
        + (ax > 1.25).to(tl.uint8)
        + (ax >= 1.75).to(tl.uint8)
        + (ax > 2.5).to(tl.uint8)
        + (ax >= 3.5).to(tl.uint8)
        + (ax > 5.0).to(tl.uint8)
    )
    nib = sign | mag
    nib_even, nib_odd = tl.split(tl.reshape(nib, (BV, DK // 2, 2)))
    packed_bytes = nib_even | (nib_odd << 4)
    scale_u8 = block_scale_fp8.to(tl.uint8, bitcast=True)

    pair_offs = tl.arange(0, DK // 2)
    data_ptr = base + (head * DV + v[:, None]) * (DK // 2) + pair_offs[None, :]
    tl.store(data_ptr, packed_bytes, mask=v[:, None] < DV)

    scale_offs = tl.arange(0, NUM_BLOCKS)
    scale_ptr = (
        base + DATA_BYTES + (head * DV + v[:, None]) * NUM_BLOCKS + scale_offs[None, :]
    )
    tl.store(scale_ptr, scale_u8, mask=v[:, None] < DV)

    if (vt == 0) & (head == 0):
        _store_global_scale_bytes(base + DATA_BYTES + SCALE_BYTES, global_scale)
