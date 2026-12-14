# SPDX-License-Identifier: Apache-2.0
# Adapted from Vidu S3 (transformer/triton_ops/moe.py).
"""Device-side expert dispatch and grouped W4A8 GEMM."""

from typing import NamedTuple

import torch
import triton
import triton.language as tl
from torch import Tensor
from triton.language.extra.cuda import libdevice

from sglang.kernels.ops.gemm.vidu_s3_w4a8 import (
    INT32_DOT_K_LIMIT,
    add_w4a8_tile,
    load_w4a8_tile,
)


class ExpertRouting(NamedTuple):
    token_indices: Tensor
    expert_indices: Tensor
    reverse_indices: Tensor  # [tokens, top_k] -> dispatched row.
    row_offsets: Tensor
    tile_offsets: Tensor  # [experts + 1], exclusive prefix of row tiles.


def expert_tile_rows(rows: int, experts: int, *, sm103: bool = False) -> int:
    if rows >= (16 if sm103 else 48) * experts:
        return 64
    return 32 if rows >= 16 * experts else 16


@triton.jit
def expert_bucket(raw_id, num_experts: tl.constexpr):
    # Compare before narrowing: dispatch also accepts int64 top-k indices.
    active = (raw_id >= 0) & (raw_id < num_experts)
    return tl.where(active, raw_id, 0).to(tl.int32), active


@triton.jit(do_not_specialize=["ROUTES"])
def count_routes(INDICES, COUNTS, ROUTES, EXPERTS: tl.constexpr, BLOCK: tl.constexpr):
    route = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    expert, _ = expert_bucket(
        tl.load(INDICES + route, route < ROUTES, other=0), EXPERTS
    )
    tl.atomic_add(COUNTS + expert, 1, route < ROUTES, sem="relaxed")


@triton.jit
def prefix_routes(
    COUNTS,
    ROW_OFFSETS,
    TILE_OFFSETS,
    CURSORS,
    EXPERTS: tl.constexpr,
    BLOCK: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    expert = tl.arange(0, BLOCK)
    counts = tl.load(COUNTS + expert, expert < EXPERTS, other=0)
    rows = tl.cumsum(counts, axis=0)
    tiles = tl.cumsum((counts + BLOCK_M - 1) // BLOCK_M, axis=0)
    tl.store(ROW_OFFSETS, 0)
    tl.store(TILE_OFFSETS, 0)
    tl.store(ROW_OFFSETS + expert + 1, rows, expert < EXPERTS)
    tl.store(TILE_OFFSETS + expert + 1, tiles, expert < EXPERTS)
    tl.store(CURSORS + expert, rows - counts, expert < EXPERTS)


@triton.jit(do_not_specialize=["ROUTES"])
def scatter_routes(
    INDICES,
    CURSORS,
    TOKEN_INDICES,
    EXPERT_INDICES,
    REVERSE_INDICES,
    ROUTES,
    TOP_K: tl.constexpr,
    EXPERTS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    route = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    valid = route < ROUTES
    expert, active = expert_bucket(tl.load(INDICES + route, valid, other=0), EXPERTS)
    destination = tl.atomic_add(CURSORS + expert, 1, valid, sem="relaxed")
    tl.store(TOKEN_INDICES + destination, route // TOP_K, valid)
    tl.store(EXPERT_INDICES + destination, expert, valid)
    tl.store(REVERSE_INDICES + route, tl.where(active, destination, -1), valid)


def dispatch(indices: Tensor, num_experts: int) -> ExpertRouting:
    """Group CUDA int32/int64 top-k IDs into a fixed-size expert-major buffer.

    IDs outside [0, num_experts) occupy padding rows in expert 0. Their reverse
    indices are -1, so shuffle_weighted_sum skips these slots, including when
    all routes for a token are inactive.
    """
    if (
        indices.ndim != 2
        or not indices.is_cuda
        or indices.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError(
            "dispatch requires a CUDA int32 or int64 [tokens, top_k] tensor"
        )
    if num_experts <= 0:
        raise ValueError("num_experts must be positive")
    if indices.numel() > torch.iinfo(torch.int32).max:
        raise ValueError("dispatch offsets must fit in int32")
    indices = indices.contiguous()
    tokens, top_k = indices.shape
    routes = tokens * top_k
    counts = torch.zeros(num_experts, device=indices.device, dtype=torch.int32)
    cursors = torch.empty_like(counts)
    row_offsets = torch.empty(num_experts + 1, device=indices.device, dtype=torch.int32)
    tile_offsets = torch.empty_like(row_offsets)
    token_indices = torch.empty(routes, device=indices.device, dtype=torch.int32)
    expert_indices = torch.empty_like(token_indices)
    reverse_indices = torch.empty(
        (tokens, top_k), device=indices.device, dtype=torch.int32
    )
    with torch.cuda.device(indices.device):
        if routes:
            count_routes[(triton.cdiv(routes, 256),)](
                indices, counts, routes, num_experts, 256
            )
        prefix_routes[(1,)](
            counts,
            row_offsets,
            tile_offsets,
            cursors,
            num_experts,
            triton.next_power_of_2(num_experts),
            expert_tile_rows(
                routes,
                num_experts,
                sm103=torch.cuda.get_device_capability(indices.device) == (10, 3),
            ),
        )
        if routes:
            scatter_routes[(triton.cdiv(routes, 256),)](
                indices,
                cursors,
                token_indices,
                expert_indices,
                reverse_indices,
                routes,
                top_k,
                num_experts,
                256,
            )
    return ExpertRouting(
        token_indices, expert_indices, reverse_indices, row_offsets, tile_offsets
    )


@triton.jit
def quantize_expert_rows(
    X,
    TOKEN_INDICES,
    EXPERT_INDICES,
    INV_SMOOTH,
    QUANTIZED,
    ROW_SCALE,
    K: tl.constexpr,
    PADDED_K: tl.constexpr,
    GATHER: tl.constexpr,
    BLOCK: tl.constexpr,
    TP2_EXPERTS: tl.constexpr = 0,
):
    row = tl.program_id(0)
    expert = tl.load(EXPERT_INDICES + row)
    if TP2_EXPERTS:
        # FC2 input is already routed. Quantize each half independently and
        # keep the two halves adjacent for a single TMA activation descriptor.
        tl.static_assert(not GATHER)
        part = tl.program_id(1)
        expert += part * TP2_EXPERTS
        row = row * 2 + part
    source = tl.load(TOKEN_INDICES + row) if GATHER else row
    columns = tl.arange(0, BLOCK)
    values = tl.load(X + source.to(tl.int64) * K + columns, columns < K, other=0).to(
        tl.float32
    )
    inverse = tl.load(
        INV_SMOOTH + expert.to(tl.int64) * PADDED_K + columns, columns < K, other=0
    )
    values = values * inverse
    scale = tl.maximum(tl.max(tl.abs(values), axis=0), 1.0e-8) * (1.0 / 127.0)
    quantized = libdevice.nearbyint(tl.div_rn(values, scale))
    quantized = tl.minimum(tl.maximum(quantized, -127.0), 127.0).to(tl.int8)
    tl.store(
        QUANTIZED + row.to(tl.int64) * PADDED_K + columns, quantized, columns < PADDED_K
    )
    tl.store(ROW_SCALE + row, scale)


@triton.jit
def _expert_tile(
    tile,
    ROW_OFFSETS,
    TILE_OFFSETS,
    EXPERTS: tl.constexpr,
    SEARCH_STEPS: tl.constexpr,
    BM: tl.constexpr,
):
    # Upper bound handles empty experts whose adjacent offsets are equal.
    lower = 0
    upper = EXPERTS
    for _ in tl.static_range(SEARCH_STEPS):
        middle = (lower + upper) // 2
        go_right = tl.load(TILE_OFFSETS + middle) <= tile
        lower = tl.where(go_right, middle, lower)
        upper = tl.where(go_right, upper, middle)
    expert = lower
    first_tile = tl.load(TILE_OFFSETS + expert)
    first_row = tl.load(ROW_OFFSETS + expert)
    last_row = tl.load(ROW_OFFSETS + expert + 1)
    row0 = first_row + (tile - first_tile) * BM
    return expert, row0, last_row


@triton.jit
def grouped_matmul(
    QUANTIZED,
    ROW_SCALE,
    WEIGHT,
    GROUP_SCALE,
    CHANNEL_SCALE,
    OUTPUT,
    ROW_OFFSETS,
    TILE_OFFSETS,
    EXPERTS: tl.constexpr,
    N: tl.constexpr,
    PADDED_K: tl.constexpr,
    SEARCH_STEPS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    EXACT_BF16_DOT: tl.constexpr = False,
):
    tile = tl.program_id(1 if BLOCK_M == 64 else 0)
    if tile < tl.load(TILE_OFFSETS + EXPERTS):
        expert, row0, last_row = _expert_tile(
            tile, ROW_OFFSETS, TILE_OFFSETS, EXPERTS, SEARCH_STEPS, BLOCK_M
        )
        expert = expert.to(tl.int64)
        rows = row0 + tl.arange(0, BLOCK_M)
        columns = tl.program_id(0 if BLOCK_M == 64 else 1) * BLOCK_N + tl.arange(
            0, BLOCK_N
        )
        lanes = tl.arange(0, BLOCK_K)
        accumulator = tl.full((BLOCK_M, BLOCK_N), 0, tl.int32)
        for start in range(0, PADDED_K, BLOCK_K):
            k = start + lanes
            a = tl.load(
                QUANTIZED + rows[:, None].to(tl.int64) * PADDED_K + k[None, :],
                rows[:, None] < last_row,
                other=0,
            )
            b = load_w4a8_tile(
                WEIGHT + expert * N * (PADDED_K // 2),
                GROUP_SCALE + expert * N * (PADDED_K // 16),
                columns,
                k,
                N,
                PADDED_K,
                BLOCK_K,
            )
            accumulator = add_w4a8_tile(a, b, accumulator, EXACT_BF16_DOT)
        row_scale = tl.load(ROW_SCALE + rows, rows < last_row, other=0)
        channel_scale = tl.load(
            CHANNEL_SCALE + expert * N + columns, columns < N, other=0
        )
        result = (accumulator.to(tl.float32) * row_scale[:, None]) * channel_scale[
            None, :
        ]
        tl.store(
            OUTPUT + rows[:, None].to(tl.int64) * N + columns[None, :],
            result,
            (rows[:, None] < last_row) & (columns[None, :] < N),
        )


@triton.jit
def grouped_matmul_unpacked_tma(
    a_desc,
    ROW_SCALE,
    b_desc,
    CHANNEL_SCALE,
    OUT_ptr,
    ROW_OFFSETS,
    TILE_OFFSETS,
    EXPERTS: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    SEARCH_STEPS: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    IS_INT8_DOT: tl.constexpr,
    CAST_IN_REG: tl.constexpr,
):
    """Bit-exact unpacked grouped W4A8 GEMM via TMA (INT8 on SM90/SM100, BF16-TC on SM103)."""
    tile = tl.program_id(1)
    if tile >= tl.load(TILE_OFFSETS + EXPERTS):
        return
    col0 = tl.program_id(0) * BN

    expert, row0, last_row = _expert_tile(
        tile, ROW_OFFSETS, TILE_OFFSETS, EXPERTS, SEARCH_STEPS, BM
    )
    if row0 >= last_row:
        return

    rows = row0.to(tl.int64) + tl.arange(0, BM)
    cols = col0.to(tl.int64) + tl.arange(0, BN)
    rmask = rows < last_row
    cmask = cols < N
    b_row0 = expert * N + col0

    if IS_INT8_DOT:
        acc_i32 = tl.zeros((BM, BN), dtype=tl.int32)
        for k0 in tl.range(0, K, BK):
            a = a_desc.load([row0, k0])
            b = b_desc.load([b_row0, k0])
            acc_i32 = tl.dot(a, b.T, acc_i32, out_dtype=tl.int32)
        acc_f32 = acc_i32.to(tl.float32)
    else:
        if K <= 512:
            acc_f32 = tl.zeros((BM, BN), dtype=tl.float32)
            for k0 in tl.range(0, K, BK):
                a = a_desc.load([row0, k0])
                b = b_desc.load([b_row0, k0])
                if CAST_IN_REG:
                    a = a.to(tl.bfloat16)
                    b = b.to(tl.bfloat16)
                acc_f32 = tl.dot(a, b.T, acc_f32, out_dtype=tl.float32)
        else:
            acc_i32 = tl.zeros((BM, BN), dtype=tl.int32)
            for k0 in tl.range(0, K, BK):
                a = a_desc.load([row0, k0])
                b = b_desc.load([b_row0, k0])
                if CAST_IN_REG:
                    a = a.to(tl.bfloat16)
                    b = b.to(tl.bfloat16)
                dot = tl.dot(a, b.T, out_dtype=tl.float32)
                acc_i32 += dot.to(tl.int32)
            acc_f32 = acc_i32.to(tl.float32)

    rs = tl.load(ROW_SCALE + rows, rmask, other=0.0)
    cs = tl.load(CHANNEL_SCALE + expert.to(tl.int64) * N + cols, cmask, other=0.0)
    out = (acc_f32 * rs[:, None]) * cs[None, :]
    tl.store(
        OUT_ptr + rows[:, None] * N + cols[None, :],
        out,
        rmask[:, None] & cmask[None, :],
    )


@triton.jit
def _grouped_fc2_tp2_sm90(
    a_desc,
    ROW_SCALE,
    WEIGHT,
    GROUP_SCALE,
    CHANNEL_SCALE,
    OUTPUT,
    ROW_OFFSETS,
    TILE_OFFSETS,
    EXPERTS: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    SEARCH_STEPS: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    """Fuse two row-parallel W4A8 products without materializing either partial."""
    tile = tl.program_id(1)
    if tile >= tl.load(TILE_OFFSETS + EXPERTS):
        return
    expert, row0, last_row = _expert_tile(
        tile, ROW_OFFSETS, TILE_OFFSETS, EXPERTS, SEARCH_STEPS, BM
    )
    rows = row0.to(tl.int64) + tl.arange(0, BM)
    columns = tl.program_id(0) * BN + tl.arange(0, BN)
    result = tl.zeros((BM, BN), tl.float32)
    for part in tl.static_range(2):
        base = (part * EXPERTS + expert) * N
        acc = tl.zeros((BM, BN), tl.int32)
        for start in tl.range(0, K, BK):
            a = a_desc.load([row0, part * K + start])
            b = load_w4a8_tile(
                WEIGHT + base * (K // 2),
                GROUP_SCALE + base * (K // 16),
                columns,
                start + tl.arange(0, BK),
                N,
                K,
                BK,
            )
            acc = add_w4a8_tile(a, b, acc, False)
        rs = tl.load(ROW_SCALE + rows * 2 + part, rows < last_row, other=0.0)
        cs = tl.load(CHANNEL_SCALE + base + columns)
        partial = (acc.to(tl.float32) * rs[:, None]) * cs[None, :]
        # Match the BF16 store of each export rank before the FP32 sum.
        result += partial.to(tl.bfloat16).to(tl.float32)
    tl.store(
        OUTPUT + rows[:, None] * N + columns[None, :], result, rows[:, None] < last_row
    )


def try_grouped_fc2_tp2_sm90(
    x: Tensor,
    weight: Tensor,
    group_scale: Tensor,
    channel_scale: Tensor,
    inv_smooth: Tensor,
    routing: ExpertRouting,
) -> Tensor | None:
    """Vidu Pro FC2 on Hopper. Return None to use the per-slice implementation."""
    experts, n, k = 256, 4096, 512
    if (
        not x.is_cuda
        or torch.version.hip is not None
        or x.dtype != torch.bfloat16
        or x.ndim != 2
        or x.shape[1] != 2 * k
        or not x.is_contiguous()
        or not x.shape[0]
        or torch.compiler.is_compiling()
        or torch.cuda.get_device_capability(x.device) != (9, 0)
        or routing.reverse_indices.ndim != 2
        or routing.reverse_indices.numel() != x.shape[0]
    ):
        return None
    rows = x.shape[0]
    tokens, top_k = routing.reverse_indices.shape
    for tensor, shape, dtype in (
        (weight, (2, experts, n, k // 2), torch.uint8),
        (group_scale, (2, experts, n, k // 16), torch.uint8),
        (channel_scale, (2, experts, n), torch.float32),
        (inv_smooth, (2, experts, k), torch.float32),
        (routing.token_indices, (rows,), torch.int32),
        (routing.expert_indices, (rows,), torch.int32),
        (routing.reverse_indices, (tokens, top_k), torch.int32),
        (routing.row_offsets, (experts + 1,), torch.int32),
        (routing.tile_offsets, (experts + 1,), torch.int32),
    ):
        if (
            tensor.shape != shape
            or tensor.dtype != dtype
            or tensor.device != x.device
            or not tensor.is_contiguous()
        ):
            return None

    from triton.tools.tensor_descriptor import TensorDescriptor

    bm = expert_tile_rows(rows, experts)
    bn = bk = 128
    row_tiles = min(rows, triton.cdiv(rows, bm) + experts - 1)
    with torch.cuda.device(x.device):
        quantized, scales = quantize_grouped_rows(
            x, inv_smooth, routing, k, gather=False, tp2_experts=experts
        )
        output = x.new_empty((rows, n))
        a_desc = TensorDescriptor.from_tensor(quantized, [bm, bk])
        _grouped_fc2_tp2_sm90[(n // bn, row_tiles)](
            a_desc,
            scales,
            weight,
            group_scale,
            channel_scale,
            output,
            routing.row_offsets,
            routing.tile_offsets,
            experts,
            n,
            k,
            experts.bit_length(),
            bm,
            bn,
            bk,
            num_stages=2,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return output


def quantize_grouped_rows(
    x: Tensor,
    inv_smooth: Tensor,
    routing: ExpertRouting,
    padded_k: int,
    gather: bool,
    *,
    tp2_experts: int = 0,
) -> tuple[Tensor, Tensor]:
    rows = routing.token_indices.numel()
    slices = 2 if tp2_experts else 1
    quantized = torch.empty(
        (rows, slices * padded_k), device=x.device, dtype=torch.int8
    )
    row_scale = torch.empty(rows * slices, device=x.device, dtype=torch.float32)
    block = triton.next_power_of_2(padded_k)
    quantize_expert_rows[(rows, slices)](
        x,
        routing.token_indices,
        routing.expert_indices,
        inv_smooth,
        quantized,
        row_scale,
        x.shape[-1] // slices,
        padded_k,
        gather,
        block,
        TP2_EXPERTS=tp2_experts,
        num_warps=8 if block >= 8192 else 4,
        enable_fp_fusion=False,
    )
    return quantized, row_scale


def grouped_w4a8_linear(
    x: Tensor,
    weight: Tensor,
    group_scale: Tensor,
    channel_scale: Tensor,
    inv_smooth: Tensor,
    routing: ExpertRouting,
    *,
    gather: bool = False,
    unpacked_weight: Tensor | None = None,
) -> Tensor:
    """Apply contiguous K128/G16 expert weights with routing returned by dispatch."""
    if (
        x.ndim != 2
        or not x.is_cuda
        or x.dtype not in (torch.float16, torch.bfloat16, torch.float32)
    ):
        raise ValueError(
            "Grouped W4A8 requires a CUDA floating-point activation matrix"
        )
    if weight.ndim != 3 or min(weight.shape) < 1 or x.shape[1] < 1:
        raise ValueError(
            "Grouped W4A8 requires nonempty [experts, N, packed K] weights"
        )
    experts, n, _ = weight.shape
    padded_k = triton.cdiv(x.shape[1], 128) * 128
    if routing.reverse_indices.ndim != 2:
        raise ValueError(
            "Grouped W4A8 routing requires [tokens, top_k] reverse indices"
        )
    tokens, top_k = routing.reverse_indices.shape
    rows = tokens * top_k
    if x.shape[0] != (tokens if gather else rows):
        raise ValueError("Grouped W4A8 activation rows do not match routing")
    for name, tensor, shape, dtype in (
        ("weight", weight, (experts, n, padded_k // 2), torch.uint8),
        ("group_scale", group_scale, (experts, n, padded_k // 16), torch.uint8),
        ("channel_scale", channel_scale, (experts, n), torch.float32),
        ("inv_smooth", inv_smooth, (experts, padded_k), torch.float32),
        ("token_indices", routing.token_indices, (rows,), torch.int32),
        ("expert_indices", routing.expert_indices, (rows,), torch.int32),
        ("reverse_indices", routing.reverse_indices, (tokens, top_k), torch.int32),
        ("row_offsets", routing.row_offsets, (experts + 1,), torch.int32),
        ("tile_offsets", routing.tile_offsets, (experts + 1,), torch.int32),
    ):
        if (
            tensor.shape != shape
            or tensor.dtype != dtype
            or tensor.device != x.device
            or not tensor.is_contiguous()
        ):
            raise ValueError(
                f"Grouped W4A8 {name} must be contiguous, with shape {shape}, dtype {dtype} and device {x.device}"
            )
    if unpacked_weight is not None and (
        unpacked_weight.shape != (experts, n, padded_k)
        or unpacked_weight.device != x.device
        or unpacked_weight.dtype not in (torch.int8, torch.bfloat16)
        or not unpacked_weight.is_contiguous()
    ):
        raise ValueError(
            "Unpacked grouped W4A8 weight must be contiguous [experts, N, padded_K] INT8 or BF16 on x's device"
        )
    x = x.contiguous()
    output = torch.empty((rows, n), device=x.device, dtype=x.dtype)
    if rows:
        cap = torch.cuda.get_device_capability(x.device)
        sm103 = cap == (10, 3)
        block_m = expert_tile_rows(rows, experts, sm103=sm103)
        row_tiles = min(rows, triton.cdiv(rows, block_m) + experts - 1)
        with torch.cuda.device(x.device):
            quantized, row_scale = quantize_grouped_rows(
                x, inv_smooth, routing, padded_k, gather
            )
            if (
                unpacked_weight is not None
                and torch.version.hip is None
                and not torch.compiler.is_compiling()
                and cap >= (9, 0)
                and padded_k % 128 == 0
                and padded_k < INT32_DOT_K_LIMIT
                and max(rows, experts * n, padded_k) < (1 << 31)
                and quantized.data_ptr() % 16 == 0
                and unpacked_weight.data_ptr() % 16 == 0
                and (unpacked_weight.dtype == torch.int8 or sm103)
            ):
                from triton.tools.tensor_descriptor import TensorDescriptor

                is_int8_dot = not sm103
                cast_in_reg = sm103 and unpacked_weight.dtype == torch.int8
                a_t = (
                    quantized.to(torch.bfloat16)
                    if (sm103 and not cast_in_reg)
                    else quantized
                )
                if a_t.data_ptr() % 16 == 0:
                    if sm103:
                        bn = 128 if (n >= 1024 or block_m <= 32) else 64
                        ns = 4 if (block_m == 64 and bn == 128) else 3
                    else:
                        bn = 128 if n >= 128 else 64
                        ns = 3
                    a_desc = TensorDescriptor.from_tensor(a_t, [block_m, 128])
                    b_desc = TensorDescriptor.from_tensor(
                        unpacked_weight.view(experts * n, padded_k), [bn, 128]
                    )
                    col_tiles = triton.cdiv(n, bn)
                    grouped_matmul_unpacked_tma[(col_tiles, row_tiles)](
                        a_desc,
                        row_scale,
                        b_desc,
                        channel_scale,
                        output,
                        routing.row_offsets,
                        routing.tile_offsets,
                        experts,
                        n,
                        padded_k,
                        experts.bit_length(),
                        block_m,
                        bn,
                        128,
                        is_int8_dot,
                        cast_in_reg,
                        num_warps=4,
                        num_stages=ns,
                        enable_fp_fusion=False,
                    )
                    return output

            exact_bf16_dot = (
                sm103
                and block_m == 64
                and n >= 512
                and 512 <= padded_k < INT32_DOT_K_LIMIT
            )
            block_n = 128 if exact_bf16_dot else 64
            stages = 3
            if cap == (9, 0):
                # H200: wider expert output tiles reuse each quantized row block;
                # INT32 dots and the epilogue are unchanged (bit-identical output).
                block_n, stages = 128, (2 if padded_k >= 4096 else 3)
            col_tiles = triton.cdiv(n, block_n)
            grid = (col_tiles, row_tiles) if block_m == 64 else (row_tiles, col_tiles)
            grouped_matmul[grid](
                quantized,
                row_scale,
                weight,
                group_scale,
                channel_scale,
                output,
                routing.row_offsets,
                routing.tile_offsets,
                experts,
                n,
                padded_k,
                experts.bit_length(),
                block_m,
                block_n,
                128,
                EXACT_BF16_DOT=exact_bf16_dot,
                num_warps=4,
                num_stages=stages,
                enable_fp_fusion=False,
            )
    return output
