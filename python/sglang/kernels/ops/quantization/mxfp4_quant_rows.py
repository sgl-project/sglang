"""MXFP4 activation quant (per-32 E8M0, "even" scaling) with the row count as a runtime argument.

Body copied from AITER's _dynamic_mxfp4_quant_kernel_asm_layout (aiter/utility/fp4_utils.py); there M and scaleM_pad
are tl.constexpr, so under AgentX every new prefill size compiled a fresh variant (486 compiles in one 600 s C16
run). Only those two parameters change here.
"""

import torch
import triton
import triton.language as tl
from aiter.ops.triton._triton_kernels.quant.quant import _mxfp4_quant_op


@triton.jit(do_not_specialize=["M", "scaleM_pad"])
def _mxfp4_quant_rows(
    x_ptr,
    x_fp4_ptr,
    bs_ptr,
    stride_x_m,
    stride_x_n,
    stride_x_fp4_m,
    stride_x_fp4_n,
    stride_bs_m,
    stride_bs_n,
    M,
    N: tl.constexpr,
    scaleN: tl.constexpr,
    scaleM_pad,
    scaleN_pad: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    MXFP4_QUANT_BLOCK_SIZE: tl.constexpr,
    SCALING_MODE: tl.constexpr,
    SHUFFLE: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    stride_x_m = tl.cast(stride_x_m, tl.int64)
    stride_x_n = tl.cast(stride_x_n, tl.int64)
    stride_x_fp4_m = tl.cast(stride_x_fp4_m, tl.int64)
    stride_x_fp4_n = tl.cast(stride_x_fp4_n, tl.int64)

    x_offs_m = pid_m * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    x_offs_n = pid_n * MXFP4_QUANT_BLOCK_SIZE + tl.arange(0, MXFP4_QUANT_BLOCK_SIZE)
    x_offs = x_offs_m[:, None] * stride_x_m + x_offs_n[None, :] * stride_x_n
    x_mask = (x_offs_m < M)[:, None] & (x_offs_n < N)[None, :]
    x = tl.load(x_ptr + x_offs, mask=x_mask).to(tl.float32)

    # Calculate scale
    amax = tl.max(tl.abs(x), axis=1, keep_dims=True)
    amax = amax.to(tl.int32, bitcast=True)
    amax = (amax + 0x200000).to(tl.uint32, bitcast=True) & 0xFF800000
    amax = amax.to(tl.float32, bitcast=True)
    scale_e8m0_unbiased = tl.log2(amax).floor() - 2
    scale_e8m0_unbiased = tl.clamp(scale_e8m0_unbiased, min=-127, max=127)
    quant_scale = tl.exp2(-scale_e8m0_unbiased)

    # Compute quantized x
    qx = x * quant_scale

    # blockscale_e8m0
    bs_e8m0 = scale_e8m0_unbiased.to(tl.uint8) + 127

    # Convert quantized fp32 tensor to uint32 before converting to mxfp4 format
    # Note: MXFP4  S:1-bit, E:2-bit, M:1-bit
    #   Zeros: S000 -> +/-0
    #   Denormal Numbers: S001 -> +/- 0.5
    #   Normal Numbers:
    #           S010 -> +/- 1.0
    #           S011 -> +/- 1.5
    #           S100 -> +/- 2.0
    #           S101 -> +/- 3.0
    #           S110 -> +/- 4.0
    #           S111 -> +/- 6.0
    # FP4 format constants
    EXP_BIAS_FP32: tl.constexpr = 127
    EXP_BIAS_FP4: tl.constexpr = 1
    EBITS_F32: tl.constexpr = 8
    EBITS_FP4: tl.constexpr = 2
    MBITS_F32: tl.constexpr = 23
    MBITS_FP4: tl.constexpr = 1

    max_normal: tl.constexpr = 6
    min_normal: tl.constexpr = 1

    qx = qx.to(tl.uint32, bitcast=True)

    # Extract sign
    s = qx & 0x80000000
    # Set everything to positive, will add sign back at the end
    qx = qx ^ s

    qx_fp32 = qx.to(tl.float32, bitcast=True)
    saturate_mask = qx_fp32 >= max_normal
    denormal_mask = (not saturate_mask) & (qx_fp32 < min_normal)
    normal_mask = not (saturate_mask | denormal_mask)

    # Denormal numbers
    denorm_exp: tl.constexpr = (
        (EXP_BIAS_FP32 - EXP_BIAS_FP4) + (MBITS_F32 - MBITS_FP4) + 1
    )
    denorm_mask_int: tl.constexpr = denorm_exp << MBITS_F32
    denorm_mask_float: tl.constexpr = tl.cast(denorm_mask_int, tl.float32, bitcast=True)

    denormal_x = qx_fp32 + denorm_mask_float
    denormal_x = denormal_x.to(tl.uint32, bitcast=True)
    denormal_x -= denorm_mask_int
    denormal_x = denormal_x.to(tl.uint8)

    # Normal numbers
    normal_x = qx
    # resulting mantissa is odd
    mant_odd = (normal_x >> (MBITS_F32 - MBITS_FP4)) & 1
    # update exponent, rounding bias part 1
    val_to_add = ((EXP_BIAS_FP4 - EXP_BIAS_FP32) << MBITS_F32) + (1 << 21) - 1
    normal_x += val_to_add
    # rounding bias part 2
    normal_x += mant_odd
    # take the bits!
    normal_x = normal_x >> (MBITS_F32 - MBITS_FP4)
    normal_x = normal_x.to(tl.uint8)

    # Merge results
    e2m1_value = tl.full(qx.type.get_block_shapes(), 0x7, dtype=tl.uint8)
    e2m1_value = tl.where(normal_mask, normal_x, e2m1_value)
    e2m1_value = tl.where(denormal_mask, denormal_x, e2m1_value)

    # add sign back
    sign_lp = s >> (MBITS_F32 + EBITS_F32 - MBITS_FP4 - EBITS_FP4)
    sign_lp = sign_lp.to(tl.uint8)
    e2m1_value = e2m1_value | sign_lp

    e2m1_value = tl.reshape(e2m1_value, [BLOCK_SIZE, MXFP4_QUANT_BLOCK_SIZE // 2, 2])
    evens, odds = tl.split(e2m1_value)
    out_tensor = evens | (odds << 4)

    out_offs_m = pid_m * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    out_offs_n = pid_n * MXFP4_QUANT_BLOCK_SIZE // 2 + tl.arange(
        0, MXFP4_QUANT_BLOCK_SIZE // 2
    )
    out_offs = (
        out_offs_m[:, None] * stride_x_fp4_m + out_offs_n[None, :] * stride_x_fp4_n
    )
    out_mask = (out_offs_m < M)[:, None] & (out_offs_n < (N // 2))[None, :]
    tl.store(x_fp4_ptr + out_offs, out_tensor, mask=out_mask)

    bs_offs_m = pid_m * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    bs_offs_n = pid_n + tl.arange(0, 1)

    if SHUFFLE:
        bs_offs_0 = bs_offs_m[:, None] // 32
        bs_offs_1 = bs_offs_m[:, None] % 32
        bs_offs_2 = bs_offs_1 % 16
        bs_offs_1 = bs_offs_1 // 16
        bs_offs_3 = bs_offs_n[None, :] // 8
        bs_offs_4 = bs_offs_n[None, :] % 8
        bs_offs_5 = bs_offs_4 % 4
        bs_offs_4 = bs_offs_4 // 4
        bs_offs = (
            bs_offs_1
            + bs_offs_4 * 2
            + bs_offs_2 * 2 * 2
            + bs_offs_5 * 2 * 2 * 16
            + bs_offs_3 * 2 * 2 * 16 * 4
            + bs_offs_0 * 2 * 16 * scaleN_pad
        )
        bs_mask1 = (bs_offs_m < M)[:, None] & (bs_offs_n < scaleN)[None, :]
        bs_mask2 = (bs_offs_m < scaleM_pad)[:, None] & (bs_offs_n < scaleN_pad)[None, :]
        bs_e8m0 = tl.where(bs_mask1, bs_e8m0, 0)
        tl.store(bs_ptr + bs_offs, bs_e8m0, mask=bs_mask2)
    else:
        bs_offs = bs_offs_m[:, None] * stride_bs_m + bs_offs_n[None, :] * stride_bs_n
        bs_mask = (bs_offs_m < M)[:, None] & (bs_offs_n < N)[None, :]
        tl.store(bs_ptr + bs_offs, bs_e8m0, mask=bs_mask)


@triton.jit(do_not_specialize=["M"])
def _mxfp4_quant_rows_wide(
    x_ptr,
    x_fp4_ptr,
    bs_ptr,
    M,
    N: tl.constexpr,
    BLOCK_M: tl.constexpr,
    QB: tl.constexpr,
):
    # BLOCK_M rows x QB MX blocks of a contiguous [M, N] input: 32 * QB contiguous columns per row.
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    mask = rows[:, None] < M
    rows = rows.to(tl.int64)
    cols = tl.program_id(1) * (32 * QB) + tl.arange(0, 32 * QB)
    x = tl.load(x_ptr + rows[:, None] * N + cols[None, :], mask=mask).to(tl.float32)
    x_fp4, bs_e8m0 = _mxfp4_quant_op(x, 32 * QB, BLOCK_M, 32)
    fp4_cols = tl.program_id(1) * (16 * QB) + tl.arange(0, 16 * QB)
    tl.store(x_fp4_ptr + rows[:, None] * (N // 2) + fp4_cols[None, :], x_fp4, mask=mask)
    bs_cols = tl.program_id(1) * QB + tl.arange(0, QB)
    tl.store(bs_ptr + rows[:, None] * (N // 32) + bs_cols[None, :], bs_e8m0, mask=mask)


# 16 rows x 16 MX blocks per program. MI355X, [rows, 4096] read from HBM: 2048 rows 8.8 -> 7.8 us,
# 4096 rows 14.6 -> 13.4 us, 16384 rows 63.5 -> 41.9 us; no gain at 4096 rows and below when cached.
WIDE_BLOCK_M, WIDE_QB = 16, 16


def mxfp4_quant_rows(x: torch.Tensor):
    """[M, N] bf16 -> (fp4x2 [M, N/2], e8m0 [M, N/32]), identical to aiter dynamic_mxfp4_quant(x) unshuffled."""
    from aiter import dtypes

    m, n = x.shape
    assert (n // 2) % 2 == 0 and n % 32 == 0
    x_fp4 = torch.empty((m, n // 2), dtype=torch.uint8, device=x.device)
    scale_n = n // 32
    bs = torch.empty((m, scale_n), dtype=torch.uint8, device=x.device)
    # Both kernels are bitwise aiter's; the row-block one takes strided inputs and widths not a multiple of 512.
    if m and x.is_contiguous() and n % (32 * WIDE_QB) == 0:
        _mxfp4_quant_rows_wide[(triton.cdiv(m, WIDE_BLOCK_M), n // (32 * WIDE_QB))](
            x, x_fp4, bs, m, N=n, BLOCK_M=WIDE_BLOCK_M, QB=WIDE_QB, num_warps=4
        )
    elif m:
        _mxfp4_quant_rows[(triton.cdiv(m, 128), scale_n)](
            x,
            x_fp4,
            bs,
            *x.stride(),
            *x_fp4.stride(),
            *bs.stride(),
            M=m,
            N=n,
            scaleN=scale_n,
            scaleM_pad=m,
            scaleN_pad=scale_n,
            BLOCK_SIZE=128,
            MXFP4_QUANT_BLOCK_SIZE=32,
            SCALING_MODE=0,
            SHUFFLE=False,
        )
    return x_fp4.view(dtypes.fp4x2), bs.view(dtypes.fp8_e8m0)
