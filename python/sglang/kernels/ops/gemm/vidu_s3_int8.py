# SPDX-License-Identifier: Apache-2.0
# Adapted from Vidu S3 (transformer/triton_ops/int8.py).
"""Groupwise W8A8 linear projection with exact integer dots and FP32 accumulation."""

import torch
import triton
import triton.language as tl
from torch import Tensor
from triton.language.extra.cuda import libdevice


@triton.jit
def maximum_with_nan(left, right):
    return tl.maximum(left, right, propagate_nan=tl.PropagateNan.ALL)


@triton.jit
def quantize_groups(
    X,
    QUANTIZED,
    SCALES,
    M: tl.constexpr,
    K: tl.constexpr,
    GROUPS: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    rows = tl.program_id(0).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)
    group = tl.program_id(1).to(tl.int64)
    lanes = tl.arange(0, BLOCK_K)
    columns = group * GROUP_SIZE + lanes
    valid = (rows[:, None] < M) & (lanes[None, :] < GROUP_SIZE)
    offsets = rows[:, None] * K + columns[None, :]
    values = tl.load(X + offsets, valid, other=0).to(tl.float32)
    amax = tl.reduce(tl.abs(values), axis=1, combine_fn=maximum_with_nan)
    scale = tl.maximum(amax, 1.0e-6, propagate_nan=tl.PropagateNan.ALL) * (1.0 / 127.0)
    quantized = libdevice.nearbyint(tl.div_rn(values, scale[:, None]))
    quantized = tl.minimum(tl.maximum(quantized, -127.0), 127.0).to(tl.int8)
    tl.store(QUANTIZED + offsets, quantized, valid)
    tl.store(SCALES + rows * GROUPS + group, scale, rows < M)


@triton.jit
def grouped_matmul(
    QUANTIZED,
    ACT_SCALES,
    WEIGHT,
    WEIGHT_SCALES,
    OUTPUT,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    GROUPS: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    EXACT_BF16_DOT: tl.constexpr = False,
    USE_TMA: tl.constexpr = False,
):
    rows = tl.program_id(0).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)
    columns = tl.program_id(1).to(tl.int64) * BLOCK_N + tl.arange(0, BLOCK_N)
    lanes = tl.arange(0, BLOCK_K)
    accumulator = tl.full((BLOCK_M, BLOCK_N), 0.0, tl.float32)
    for group in range(GROUPS):
        k = group * GROUP_SIZE + lanes
        if USE_TMA:
            a = QUANTIZED.load([tl.program_id(0) * BLOCK_M, group * GROUP_SIZE])
            b = tl.trans(WEIGHT.load([tl.program_id(1) * BLOCK_N, group * GROUP_SIZE]))
        else:
            a = tl.load(
                QUANTIZED + rows[:, None] * K + k[None, :],
                (rows[:, None] < M) & (lanes[None, :] < GROUP_SIZE),
                other=0,
            )
            b = tl.load(
                WEIGHT + columns[None, :] * K + k[:, None],
                (columns[None, :] < N) & (lanes[:, None] < GROUP_SIZE),
                other=0,
            )
        if EXACT_BF16_DOT:
            # BF16 represents every INT8 exactly. Every integer partial sum has
            # magnitude <= 128 * 128**2 (2**21), so it fits exactly in FP32.
            tl.static_assert(GROUP_SIZE == 64 or GROUP_SIZE == 128)
            dot = tl.dot(a.to(tl.bfloat16), b.to(tl.bfloat16), out_dtype=tl.float32)
        else:
            dot = tl.dot(a, b, out_dtype=tl.int32)
        act_scale = tl.load(ACT_SCALES + rows * GROUPS + group, rows < M, other=0)
        weight_scale = tl.load(
            WEIGHT_SCALES + columns * GROUPS + group, columns < N, other=0
        )
        # Each K group has its own scale. Match addcmul(dot, a_scale * w_scale)
        # in the original group order, rather than scaling one full-K dot.
        scale = act_scale[:, None] * weight_scale[None, :]
        accumulator = tl.fma(dot.to(tl.float32), scale, accumulator)
    tl.store(
        OUTPUT + rows[:, None] * N + columns[None, :],
        accumulator,
        (rows[:, None] < M) & (columns[None, :] < N),
    )


def quantize_rows(flat: Tensor, group_size: int) -> tuple[Tensor, Tensor]:
    m, k = flat.shape
    groups = k // group_size
    quantized = torch.empty((m, k), device=flat.device, dtype=torch.int8)
    scales = torch.empty((m, groups), device=flat.device, dtype=torch.float32)
    if m:
        block_k = max(32, triton.next_power_of_2(group_size))
        quantize_groups[(triton.cdiv(m, 16), groups)](
            flat,
            quantized,
            scales,
            m,
            k,
            groups,
            group_size,
            16,
            block_k,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return quantized, scales


def weight_layout(
    weight: Tensor, weight_scale: Tensor, width: int, device: torch.device
) -> tuple[int, int]:
    if weight.ndim != 2 or weight_scale.ndim != 2:
        raise ValueError("INT8 weights and scales must be two-dimensional")
    n, k = weight.shape
    groups = weight_scale.shape[1]
    if min(n, k, groups) < 1 or weight_scale.shape[0] != n or k % groups or width != k:
        raise ValueError(
            "INT8 weight/scale shapes must match the input and divide K into whole groups"
        )
    for tensor, dtype in ((weight, torch.int8), (weight_scale, torch.float32)):
        if (
            tensor.device != device
            or tensor.dtype != dtype
            or not tensor.is_contiguous()
        ):
            raise ValueError(
                "INT8 weights/scales must have their declared dtype, be contiguous and share x's device"
            )
    return n, groups


def int8_matmul(quantized, scales, weight, weight_scale, output):
    m, k = quantized.shape
    n, groups = weight_scale.shape
    group_size = k // groups
    block_k = max(32, triton.next_power_of_2(group_size))
    block_m, block_n, warps = 16, 64, 4
    stages = 2
    exact_bf16_dot = False
    use_tma = False
    if min(m, n) >= 128 and block_k <= 128:
        if (
            m >= 512
            and group_size in (64, 128)
            and torch.cuda.get_device_capability(quantized.device) == (10, 3)
        ):
            # B300 video projections benefit from more independent output tiles.
            # Each tile still accumulates the same scaled K groups in order.
            block_m, block_n = 64, 64
            if n >= 1024 and k >= 1024:
                # SM103 supports tcgen05 for BF16. Convert the loaded tile
                # in registers and keep the checkpoint and activation buffers INT8.
                exact_bf16_dot = True
                block_n, stages = 128, 3
                # The tensor map requires 16-byte aligned bases and strides.
                # K is a multiple of the 64- or 128-byte quantization group.
                if (
                    not torch.compiler.is_compiling()
                    and quantized.data_ptr() % 16 == 0
                    and weight.data_ptr() % 16 == 0
                    and max(m, n, k) < (1 << 31)
                ):
                    from triton.tools.tensor_descriptor import TensorDescriptor

                    use_tma = True
                    quantized = TensorDescriptor.from_tensor(
                        quantized, [block_m, group_size]
                    )
                    weight = TensorDescriptor.from_tensor(weight, [block_n, group_size])
                    stages = 4 if group_size == 128 else 3
        else:
            block_m, block_n, warps = (
                (128, 128, 8) if m * n >= (1 << 24) else (64, 128, 4)
            )
    grouped_matmul[(triton.cdiv(m, block_m), triton.cdiv(n, block_n))](
        quantized,
        scales,
        weight,
        weight_scale,
        output,
        m,
        n,
        k,
        groups,
        group_size,
        block_m,
        block_n,
        block_k,
        EXACT_BF16_DOT=exact_bf16_dot,
        USE_TMA=use_tma,
        num_warps=warps,
        num_stages=stages,
        enable_fp_fusion=False,
    )


def int8_linear(x: Tensor, weight: Tensor, weight_scale: Tensor) -> Tensor:
    """Apply [N,K] INT8 weights with FP32 [N,K/G] scales; keep x's dtype and leading shape."""
    if not x.is_cuda or x.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("INT8 linear requires CUDA FP16, BF16 or FP32 activations")
    if x.ndim < 1:
        raise ValueError("INT8 weights and scales must be two-dimensional")
    k = x.shape[-1]
    n, groups = weight_layout(weight, weight_scale, k, x.device)
    flat = x.reshape(-1, k).contiguous()
    m = flat.shape[0]
    output = torch.empty((m, n), device=x.device, dtype=x.dtype)
    if m:
        with torch.cuda.device(x.device):
            quantized, scales = quantize_rows(flat, k // groups)
            int8_matmul(quantized, scales, weight, weight_scale, output)
    return output.reshape(*x.shape[:-1], n)
