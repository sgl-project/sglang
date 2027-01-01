# SPDX-License-Identifier: Apache-2.0
# Adapted from Vidu S3 (transformer/triton_ops/w4a8.py).
"""W4A8 inference with rowwise activation quantization and an integer dot product.

Weights are sign-magnitude G16 values in planar K128 storage. Each output
channel has one FP32 scale; each input channel has one FP32 inverse smoothing
factor. There is no TP layout or checkpoint conversion in this operator.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor
from triton.language.extra.cuda import libdevice
from triton.language.target_info import cuda_capability_geq

_TRITON_38 = tl.constexpr(triton.__version__.startswith("3.8."))


def unpack_w4a8_weight(
    weight: Tensor,
    group_scale: Tensor,
    *,
    dtype: torch.dtype = torch.int8,
) -> Tensor:
    """Unpack planar K128/G16 sign-magnitude weights to contiguous [..., N, PADDED_K]."""
    orig_shape = weight.shape
    padded_k = orig_shape[-1] * 2
    p = weight.reshape(-1, padded_k // 128, 64).to(torch.int32)
    low = p & 15
    high = (p >> 4) & 15
    nibbles = torch.cat((low, high), dim=-1).reshape(*orig_shape[:-1], padded_k)
    scales = group_scale.to(torch.int32).repeat_interleave(16, dim=-1)
    mag = (nibbles & 7) * scales
    unpacked = torch.where((nibbles & 8) != 0, -mag, mag).to(torch.int8)
    if dtype != torch.int8:
        return unpacked.to(dtype).contiguous()
    return unpacked.contiguous()


@triton.jit
def quantize_rows(
    X,
    INV_SMOOTH,
    QUANTIZED,
    ROW_SCALE,
    K: tl.constexpr,
    PADDED_K: tl.constexpr,
    BLOCK: tl.constexpr,
    OUT_BF16: tl.constexpr = False,
    GELU: tl.constexpr = False,
):
    row = tl.program_id(0)
    columns = tl.arange(0, BLOCK)
    values = tl.load(X + row.to(tl.int64) * K + columns, columns < K, other=0).to(
        tl.float32
    )
    if GELU:
        # Preserve the BF16 rounding between ATen GELU and input smoothing.
        activated = 0.5 * values * (1.0 + libdevice.erf(values * 0.7071067811865476))
        values = activated.to(X.dtype.element_ty).to(tl.float32)
    inverse = tl.load(INV_SMOOTH + columns, columns < K, other=0)
    values = values * inverse
    # Match FP32 scalar division in PyTorch CUDA, followed by round-to-even.
    scale = tl.maximum(tl.max(tl.abs(values), axis=0), 1.0e-8) * (1.0 / 127.0)
    quantized = libdevice.nearbyint(tl.div_rn(values, scale))
    quantized_i8 = tl.minimum(tl.maximum(quantized, -127.0), 127.0).to(tl.int8)
    if OUT_BF16:
        tl.store(
            QUANTIZED + row.to(tl.int64) * PADDED_K + columns,
            quantized_i8.to(tl.bfloat16),
            columns < PADDED_K,
        )
    else:
        tl.store(
            QUANTIZED + row.to(tl.int64) * PADDED_K + columns,
            quantized_i8,
            columns < PADDED_K,
        )
    tl.store(ROW_SCALE + row, scale)


# 2**17 products of (-128) * (-128) would reach the signed INT32 limit.
INT32_DOT_K_LIMIT = 1 << 17


@triton.jit
def expand_w4a8(nibble, scale, SINGLE_K_TILE: tl.constexpr):
    magnitude = (nibble & 7) * scale
    if SINGLE_K_TILE:
        # A single K tile can make Triton move the sign predicate through
        # shared memory. Use a byte-representable sign for that layout.
        return (magnitude * (1 - 2 * (nibble >> 3))).to(tl.int8)
    return tl.where((nibble & 8) != 0, -magnitude, magnitude).to(tl.int8)


@triton.jit
def load_w4a8_tile(
    WEIGHT,
    GROUP_SCALE,
    columns,
    k,
    N: tl.constexpr,
    PADDED_K: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Load and expand one [K, N] weight tile."""
    # On SM120, Triton 3.8 lowers the [K, N] unpacking to scalar shared-memory
    # traffic before the MMA; unpack in storage order and transpose instead.
    STORAGE_ORDER: tl.constexpr = (
        _TRITON_38 and cuda_capability_geq(12, 0) and not cuda_capability_geq(12, 1)
    )
    if STORAGE_ORDER:
        n, k = columns[:, None], k[None, :]
    else:
        n, k = columns[None, :], k[:, None]
    # One byte contains columns j and j+64 of a K128 block.
    byte_offset = (k // 128) * 64 + k % 64
    packed = tl.load(
        WEIGHT + n.to(tl.int64) * (PADDED_K // 2) + byte_offset, n < N, other=0
    ).to(tl.int32)
    nibble = (packed >> (((k % 128) // 64) * 4)) & 15
    scale = tl.load(
        GROUP_SCALE + n.to(tl.int64) * (PADDED_K // 16) + k // 16, n < N, other=0
    ).to(tl.int32)
    b = expand_w4a8(nibble, scale, PADDED_K == BLOCK_K)
    if STORAGE_ORDER:
        return b.T
    else:
        return b


@triton.jit
def add_w4a8_tile(a, b, accumulator, EXACT_BF16_DOT: tl.constexpr):
    if EXACT_BF16_DOT:
        # BF16 represents each signed byte, and FP32 represents every K128
        # partial sum (at most 2**21 in magnitude). Add each tile in INT32
        # because the full projection can exceed the exact FP32 integer range.
        tl.static_assert(a.shape[1] == 128)
        partial = tl.dot(a.to(tl.bfloat16), b.to(tl.bfloat16), out_dtype=tl.float32)
        return accumulator + partial.to(tl.int32)
    else:
        return tl.dot(a, b, accumulator, out_dtype=tl.int32)


@triton.jit
def packed_matmul(
    QUANTIZED,
    ROW_SCALE,
    WEIGHT,
    GROUP_SCALE,
    CHANNEL_SCALE,
    OUTPUT,
    M,
    N: tl.constexpr,
    PADDED_K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    EXACT_BF16_DOT: tl.constexpr = False,
):
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    columns = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    lanes = tl.arange(0, BLOCK_K)
    accumulator = tl.full((BLOCK_M, BLOCK_N), 0, tl.int32)

    for start in range(0, PADDED_K, BLOCK_K):
        k = start + lanes
        a = tl.load(
            QUANTIZED + rows[:, None].to(tl.int64) * PADDED_K + k[None, :],
            rows[:, None] < M,
            other=0,
        )
        b = load_w4a8_tile(WEIGHT, GROUP_SCALE, columns, k, N, PADDED_K, BLOCK_K)
        accumulator = add_w4a8_tile(a, b, accumulator, EXACT_BF16_DOT)

    row_scale = tl.load(ROW_SCALE + rows, rows < M, other=0)
    channel_scale = tl.load(CHANNEL_SCALE + columns, columns < N, other=0)
    output = (accumulator.to(tl.float32) * row_scale[:, None]) * channel_scale[None, :]
    tl.store(
        OUTPUT + rows[:, None].to(tl.int64) * N + columns[None, :],
        output,
        (rows[:, None] < M) & (columns[None, :] < N),
    )


@triton.jit(do_not_specialize=["M"])
def unpacked_matmul_sm103_tma(
    a_desc,
    ROW_SCALE,
    b_desc,
    CHANNEL_SCALE,
    OUT_ptr,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    STAGES: tl.constexpr,
    CAST_IN_REG: tl.constexpr,
):
    """Bit-exact unpacked W4A8 GEMM via TMA + BF16 Tensor Cores on SM103."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    row0 = pid_m * BM
    col0 = pid_n * BN
    rows = row0.to(tl.int64) + tl.arange(0, BM)
    cols = col0.to(tl.int64) + tl.arange(0, BN)

    # Both operands hold signed bytes. 1024 * 128**2 == 2**24, so every
    # partial sum in a K1024 chunk is exact in FP32, even with cancellation.
    tl.static_assert(1024 % BK == 0)
    CHUNK_K: tl.constexpr = 1024 if BM == 128 else BK
    partial = tl.zeros((BM, BN), dtype=tl.float32)
    total_i32 = tl.zeros((BM, BN), dtype=tl.int32)
    for k0 in tl.range(0, K, BK, num_stages=STAGES, warp_specialize=True):
        a = a_desc.load([row0, k0])
        b = b_desc.load([col0, k0])
        if CAST_IN_REG:
            a = a.to(tl.bfloat16)
            b = b.to(tl.bfloat16)
        partial = tl.dot(a, b.T, partial, out_dtype=tl.float32)
        if CHUNK_K == BK or (k0 + BK) % CHUNK_K == 0:
            total_i32 += partial.to(tl.int32)
            partial = tl.zeros((BM, BN), dtype=tl.float32)
    if K % CHUNK_K:
        total_i32 += partial.to(tl.int32)

    rs = tl.load(ROW_SCALE + rows, rows < M, other=0.0)
    cs = tl.load(CHANNEL_SCALE + cols, cols < N, other=0.0)
    out = (total_i32.to(tl.float32) * rs[:, None]) * cs[None, :]
    tl.store(
        OUT_ptr + rows[:, None] * N + cols[None, :],
        out,
        (rows[:, None] < M) & (cols[None, :] < N),
    )


@triton.jit(do_not_specialize=["M"])
def dequant_int32_epilogue(
    ACC,
    ROW_SCALE,
    CHANNEL_SCALE,
    OUT,
    M,
    N: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    rows = tl.program_id(0).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.program_id(1).to(tl.int64) * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (rows[:, None] < M) & (cols[None, :] < N)
    acc = tl.load(ACC + rows[:, None] * N + cols[None, :], mask, other=0).to(tl.float32)
    rs = tl.load(ROW_SCALE + rows, rows < M, other=0.0)
    cs = tl.load(CHANNEL_SCALE + cols, cols < N, other=0.0)
    out = (acc * rs[:, None]) * cs[None, :]
    tl.store(OUT + rows[:, None] * N + cols[None, :], out, mask)


def w4a8_quantize_rows(
    flat: Tensor,
    inv_smooth: Tensor,
    *,
    out_bf16: bool = False,
    gelu: bool = False,
) -> tuple[Tensor, Tensor]:
    """Quantize contiguous [M, K] on the current CUDA device to INT8/BF16 [M, Kp] and FP32 [M]."""
    m, k = flat.shape
    padded_k = inv_smooth.shape[0]
    q_dtype = torch.bfloat16 if out_bf16 else torch.int8
    quantized = torch.empty((m, padded_k), device=flat.device, dtype=q_dtype)
    row_scale = torch.empty((m,), device=flat.device, dtype=torch.float32)
    if m:
        block = triton.next_power_of_2(padded_k)
        quantize_rows[(m,)](
            flat,
            inv_smooth,
            quantized,
            row_scale,
            k,
            padded_k,
            block,
            out_bf16,
            gelu,
            num_warps=32 if gelu else (8 if block >= 8192 else 4),
            enable_fp_fusion=False,
        )
    return quantized, row_scale


def packed_matmul_into(
    quantized: Tensor,
    row_scale: Tensor,
    weight: Tensor,
    group_scale: Tensor,
    channel_scale: Tensor,
    output: Tensor,
    *,
    unpacked_weight: Tensor | None = None,
) -> None:
    m, n = output.shape
    padded_k = quantized.shape[1]
    cap = torch.cuda.get_device_capability(quantized.device)

    if unpacked_weight is not None and torch.version.hip is None:
        if (
            cap != (10, 3)
            and unpacked_weight.dtype == torch.int8
            and quantized.dtype == torch.int8
            and m > 16
            and n % 8 == 0
            and padded_k % 8 == 0
        ):
            # Native cuBLASLt INT8 Tensor Core GEMM (bit-exact INT32 accumulation).
            acc = torch._int_mm(quantized, unpacked_weight.T)
            dequant_int32_epilogue[(triton.cdiv(m, 32), triton.cdiv(n, 128))](
                acc,
                row_scale,
                channel_scale,
                output,
                m,
                n,
                32,
                128,
                num_warps=4,
                enable_fp_fusion=False,
            )
            return

        if (
            cap == (10, 3)
            and not torch.compiler.is_compiling()
            and padded_k % 128 == 0
            and padded_k < INT32_DOT_K_LIMIT
            and max(m, n, padded_k) < (1 << 31)
            and unpacked_weight.dtype in (torch.bfloat16, torch.int8)
            and unpacked_weight.data_ptr() % 16 == 0
        ):
            from triton.tools.tensor_descriptor import TensorDescriptor

            cast_in_reg = unpacked_weight.dtype == torch.int8
            a_t = (
                quantized.to(torch.bfloat16)
                if (not cast_in_reg and quantized.dtype != torch.bfloat16)
                else quantized
            )
            if a_t.data_ptr() % 16 == 0:
                bm, bn = (128, 128) if (m >= 128 and n >= 128) else (64, 64)
                nw = 8 if bm == 128 else 4
                ns = 4 if cast_in_reg else 3
                a_desc = TensorDescriptor.from_tensor(a_t, [bm, 128])
                b_desc = TensorDescriptor.from_tensor(unpacked_weight, [bn, 128])
                unpacked_matmul_sm103_tma[(triton.cdiv(m, bm), triton.cdiv(n, bn))](
                    a_desc,
                    row_scale,
                    b_desc,
                    channel_scale,
                    output,
                    m,
                    n,
                    padded_k,
                    bm,
                    bn,
                    128,
                    ns,
                    cast_in_reg,
                    num_warps=nw,
                    enable_fp_fusion=False,
                )
                return

    q_i8 = quantized.to(torch.int8) if quantized.dtype != torch.int8 else quantized
    block_m, block_n, stages = 16, 64, 3
    exact_bf16_dot = False
    if m >= 128 and n >= 1024 and cap in ((9, 0), (10, 3)):
        # Reuse each unpacked K128 weight tile across more video tokens. On H200
        # the 16x64 fallback is about 30x slower at video shapes; INT32 dots and
        # the epilogue are unchanged, so outputs are bit-identical.
        block_m, block_n, stages = 64, 128, 2
        exact_bf16_dot = cap == (10, 3) and padded_k < INT32_DOT_K_LIMIT
    packed_matmul[(triton.cdiv(m, block_m), triton.cdiv(n, block_n))](
        q_i8,
        row_scale,
        weight,
        group_scale,
        channel_scale,
        output,
        m,
        n,
        padded_k,
        block_m,
        block_n,
        128,
        EXACT_BF16_DOT=exact_bf16_dot,
        num_warps=4,
        num_stages=stages,
        enable_fp_fusion=False,
    )


def w4a8_linear(
    x: Tensor,
    weight: Tensor,
    group_scale: Tensor,
    channel_scale: Tensor,
    inv_smooth: Tensor,
    *,
    unpacked_weight: Tensor | None = None,
    gelu: bool = False,
) -> Tensor:
    """Apply the inverse-smoothed W4A8 projection with rowwise A8 quantization.

    The floating output has x's dtype and leading dimensions. Weight padding
    is part of the stored format; activation padding is zeroed by the kernel.
    """
    if not x.is_cuda or x.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("W4A8 requires CUDA FP16, BF16 or FP32 activations")
    if x.ndim < 1 or x.shape[-1] < 1 or weight.ndim != 2 or weight.shape[0] < 1:
        raise ValueError(
            "W4A8 requires a nonempty input dimension and a two-dimensional weight"
        )
    k, n = x.shape[-1], weight.shape[0]
    padded_k = triton.cdiv(k, 128) * 128
    if (
        weight.shape != (n, padded_k // 2)
        or group_scale.shape != (n, padded_k // 16)
        or channel_scale.shape != (n,)
        or inv_smooth.shape != (padded_k,)
    ):
        raise ValueError(
            "W4A8 weight/scale shapes do not match the planar K128/G16 format"
        )
    for tensor, dtype in (
        (weight, torch.uint8),
        (group_scale, torch.uint8),
        (channel_scale, torch.float32),
        (inv_smooth, torch.float32),
    ):
        if (
            tensor.device != x.device
            or tensor.dtype != dtype
            or not tensor.is_contiguous()
        ):
            raise ValueError(
                "W4A8 weights and scales must have their declared dtype, be contiguous and share x's device"
            )
    if unpacked_weight is not None and (
        unpacked_weight.shape != (n, padded_k)
        or unpacked_weight.device != x.device
        or unpacked_weight.dtype not in (torch.int8, torch.bfloat16)
        or not unpacked_weight.is_contiguous()
    ):
        raise ValueError(
            "Unpacked W4A8 weight must be contiguous [N, padded_K] INT8 or BF16 on x's device"
        )

    # Only the wide Pro video FC2 amortizes a 32-warp GELU reduction.
    if gelu and not (
        k == 24576
        and x.numel() >= 128 * k
        and x.dtype == torch.bfloat16
        and torch.version.hip is None
        and torch.cuda.get_device_capability(x.device) == (10, 3)
    ):
        x = torch.nn.functional.gelu(x)
        gelu = False
    flat = x.reshape(-1, k).contiguous()
    m = flat.shape[0]
    output = torch.empty((m, n), device=x.device, dtype=x.dtype)
    if m:
        out_bf16 = (
            unpacked_weight is not None
            and unpacked_weight.dtype == torch.bfloat16
            and torch.cuda.get_device_capability(x.device) == (10, 3)
        )
        with torch.cuda.device(x.device):
            quantized, row_scale = w4a8_quantize_rows(
                flat, inv_smooth, out_bf16=out_bf16, gelu=gelu
            )
            packed_matmul_into(
                quantized,
                row_scale,
                weight,
                group_scale,
                channel_scale,
                output,
                unpacked_weight=unpacked_weight,
            )
    return output.reshape(*x.shape[:-1], n)
