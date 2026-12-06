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


@triton.jit
def quantize_rows(
    X,
    INV_SMOOTH,
    QUANTIZED,
    ROW_SCALE,
    K: tl.constexpr,
    PADDED_K: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    columns = tl.arange(0, BLOCK)
    values = tl.load(X + row.to(tl.int64) * K + columns, columns < K, other=0).to(
        tl.float32
    )
    inverse = tl.load(INV_SMOOTH + columns, columns < K, other=0)
    values = values * inverse
    # Match FP32 scalar division in PyTorch CUDA, followed by round-to-even.
    scale = tl.maximum(tl.max(tl.abs(values), axis=0), 1.0e-8) * (1.0 / 127.0)
    quantized = libdevice.nearbyint(tl.div_rn(values, scale))
    quantized = tl.minimum(tl.maximum(quantized, -127.0), 127.0).to(tl.int8)
    tl.store(
        QUANTIZED + row.to(tl.int64) * PADDED_K + columns, quantized, columns < PADDED_K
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
    M: tl.constexpr,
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
        # One byte contains columns j and j+64 of a K128 block.
        byte_offset = (k // 128) * 64 + k % 64
        packed = tl.load(
            WEIGHT
            + columns[None, :].to(tl.int64) * (PADDED_K // 2)
            + byte_offset[:, None],
            columns[None, :] < N,
            other=0,
        ).to(tl.int32)
        nibble = (packed >> (((k % 128) // 64) * 4)[:, None]) & 15
        scale = tl.load(
            GROUP_SCALE
            + columns[None, :].to(tl.int64) * (PADDED_K // 16)
            + (k // 16)[:, None],
            columns[None, :] < N,
            other=0,
        ).to(tl.int32)
        b = expand_w4a8(nibble, scale, PADDED_K == BLOCK_K)
        accumulator = add_w4a8_tile(a, b, accumulator, EXACT_BF16_DOT)

    row_scale = tl.load(ROW_SCALE + rows, rows < M, other=0)
    channel_scale = tl.load(CHANNEL_SCALE + columns, columns < N, other=0)
    output = (accumulator.to(tl.float32) * row_scale[:, None]) * channel_scale[None, :]
    tl.store(
        OUTPUT + rows[:, None].to(tl.int64) * N + columns[None, :],
        output,
        (rows[:, None] < M) & (columns[None, :] < N),
    )


def w4a8_quantize_rows(flat: Tensor, inv_smooth: Tensor) -> tuple[Tensor, Tensor]:
    """Quantize contiguous [M, K] on the current CUDA device to INT8 [M, Kp] and FP32 [M]."""
    m, k = flat.shape
    padded_k = inv_smooth.shape[0]
    quantized = torch.empty((m, padded_k), device=flat.device, dtype=torch.int8)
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
            num_warps=8 if block >= 8192 else 4,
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
) -> None:
    m, n = output.shape
    block_m, block_n, stages = 16, 64, 3
    exact_bf16_dot = False
    if (
        m >= 128
        and n >= 1024
        and torch.cuda.get_device_capability(quantized.device) in ((9, 0), (10, 3))
    ):
        # Reuse each unpacked K128 weight tile across more video tokens. On H200
        # the 16x64 fallback is about 30x slower at video shapes; INT32 dots and
        # the epilogue are unchanged, so outputs are bit-identical.
        block_m, block_n, stages = 64, 128, 2
        exact_bf16_dot = (
            torch.cuda.get_device_capability(quantized.device) == (10, 3)
            and quantized.shape[1] < INT32_DOT_K_LIMIT
        )
    packed_matmul[(triton.cdiv(m, block_m), triton.cdiv(n, block_n))](
        quantized,
        row_scale,
        weight,
        group_scale,
        channel_scale,
        output,
        m,
        n,
        quantized.shape[1],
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

    flat = x.reshape(-1, k).contiguous()
    m = flat.shape[0]
    output = torch.empty((m, n), device=x.device, dtype=x.dtype)
    if m:
        with torch.cuda.device(x.device):
            quantized, row_scale = w4a8_quantize_rows(flat, inv_smooth)
            packed_matmul_into(
                quantized, row_scale, weight, group_scale, channel_scale, output
            )
    return output.reshape(*x.shape[:-1], n)
