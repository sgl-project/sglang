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
    expand_w4a8,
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


@triton.jit
def count_routes(
    INDICES, COUNTS, ROUTES: tl.constexpr, EXPERTS: tl.constexpr, BLOCK: tl.constexpr
):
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


@triton.jit
def scatter_routes(
    INDICES,
    CURSORS,
    TOKEN_INDICES,
    EXPERT_INDICES,
    REVERSE_INDICES,
    ROUTES: tl.constexpr,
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
):
    row = tl.program_id(0)
    source = tl.load(TOKEN_INDICES + row) if GATHER else row
    expert = tl.load(EXPERT_INDICES + row)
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
        # Upper bound handles empty experts whose adjacent offsets are equal.
        lower = 0
        upper = EXPERTS
        for _ in tl.static_range(SEARCH_STEPS):
            middle = (lower + upper) // 2
            go_right = tl.load(TILE_OFFSETS + middle) <= tile
            lower = tl.where(go_right, middle, lower)
            upper = tl.where(go_right, upper, middle)
        expert = lower.to(tl.int64)
        local_tile = tile - tl.load(TILE_OFFSETS + expert)
        first_row = tl.load(ROW_OFFSETS + expert)
        last_row = tl.load(ROW_OFFSETS + expert + 1)
        rows = first_row + local_tile * BLOCK_M + tl.arange(0, BLOCK_M)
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
            byte = (k // 128) * 64 + k % 64
            packed = tl.load(
                WEIGHT
                + (expert * N + columns[None, :]) * (PADDED_K // 2)
                + byte[:, None],
                columns[None, :] < N,
                other=0,
            ).to(tl.int32)
            nibble = (packed >> (((k % 128) // 64) * 4)[:, None]) & 15
            scale = tl.load(
                GROUP_SCALE
                + (expert * N + columns[None, :]) * (PADDED_K // 16)
                + (k // 16)[:, None],
                columns[None, :] < N,
                other=0,
            ).to(tl.int32)
            b = expand_w4a8(nibble, scale, PADDED_K == BLOCK_K)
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


def quantize_grouped_rows(
    x: Tensor,
    inv_smooth: Tensor,
    routing: ExpertRouting,
    padded_k: int,
    gather: bool,
) -> tuple[Tensor, Tensor]:
    rows = routing.token_indices.numel()
    quantized = torch.empty((rows, padded_k), device=x.device, dtype=torch.int8)
    row_scale = torch.empty(rows, device=x.device, dtype=torch.float32)
    block = triton.next_power_of_2(padded_k)
    quantize_expert_rows[(rows,)](
        x,
        routing.token_indices,
        routing.expert_indices,
        inv_smooth,
        quantized,
        row_scale,
        x.shape[-1],
        padded_k,
        gather,
        block,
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
    x = x.contiguous()
    output = torch.empty((rows, n), device=x.device, dtype=x.dtype)
    if rows:
        sm103 = torch.cuda.get_device_capability(x.device) == (10, 3)
        block_m = expert_tile_rows(rows, experts, sm103=sm103)
        exact_bf16_dot = (
            sm103 and block_m == 64 and n >= 512 and 512 <= padded_k < INT32_DOT_K_LIMIT
        )
        block_n = 128 if exact_bf16_dot else 64
        row_tiles = min(rows, triton.cdiv(rows, block_m) + experts - 1)
        stages = 3
        if torch.cuda.get_device_capability(x.device) == (9, 0):
            # H200: wider expert output tiles reuse each quantized row block;
            # INT32 dots and the epilogue are unchanged (bit-identical output).
            block_n, stages = 128, (2 if padded_k >= 4096 else 3)
        col_tiles = triton.cdiv(n, block_n)
        grid = (col_tiles, row_tiles) if block_m == 64 else (row_tiles, col_tiles)
        with torch.cuda.device(x.device):
            quantized, row_scale = quantize_grouped_rows(
                x, inv_smooth, routing, padded_k, gather
            )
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
