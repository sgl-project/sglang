# SPDX-License-Identifier: Apache-2.0
# Adapted from Vidu S3 (transformer/triton_ops/w4a8.py).
"""W4A8 inference: rowwise activation quantization and an INT8 tensor-core GEMM.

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
        magnitude = (nibble & 7) * scale
        b = tl.where((nibble & 8) != 0, -magnitude, magnitude).to(tl.int8)
        accumulator = tl.dot(a, b, accumulator, out_dtype=tl.int32)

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
    if (
        m >= 128
        and n >= 1024
        and torch.cuda.get_device_capability(quantized.device) == (10, 3)
    ):
        # Reuse each unpacked K128 weight tile across more video tokens on B300.
        block_m, block_n, stages = 64, 128, 2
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
