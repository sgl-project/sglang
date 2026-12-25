# SPDX-License-Identifier: Apache-2.0

import torch
import triton
import triton.language as tl

_BF16_ONE: tl.constexpr = tl.constexpr(0x3F80)


@triton.jit
def _token_routes_kernel(
    topk_ids_ptr,
    topk_ids_stride_t,
    packed_ids_ptr,
    num_local_experts,
    sentinel_expert,
    TOP_K: tl.constexpr,
    TOP_K_PAD: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    k = tl.arange(0, TOP_K_PAD)
    mask = k < TOP_K
    ids = tl.load(topk_ids_ptr + token * topk_ids_stride_t + k, mask=mask, other=-1)
    ids = ids.to(tl.int32)
    expert = tl.where((ids >= 0) & (ids < num_local_experts), ids, sentinel_expert + k)
    tl.store(packed_ids_ptr + token * TOP_K + k, (expert << 16) | _BF16_ONE, mask=mask)


def prims_ts_token_routes(
    topk_ids: torch.Tensor,
    *,
    num_local_experts: int,
    sentinel_expert: int,
) -> torch.Tensor:
    num_tokens, top_k = topk_ids.shape
    if topk_ids.stride(1) != 1:
        raise ValueError(
            f"expected topk_ids with stride(1) == 1, "
            f"got shape {tuple(topk_ids.shape)} stride {topk_ids.stride()}"
        )
    if sentinel_expert < num_local_experts:
        raise ValueError(
            f"sentinel_expert ({sentinel_expert}) must be >= num_local_experts "
            f"({num_local_experts})"
        )
    packed_ids = torch.empty(
        (num_tokens, top_k), dtype=torch.int32, device=topk_ids.device
    )
    if num_tokens == 0:
        return packed_ids
    _token_routes_kernel[(num_tokens,)](
        topk_ids,
        topk_ids.stride(0),
        packed_ids,
        num_local_experts,
        sentinel_expert,
        TOP_K=top_k,
        TOP_K_PAD=triton.next_power_of_2(top_k),
        num_warps=1,
    )
    return packed_ids


@triton.jit
def _expert_rmsnorm_permuted_routes_kernel(
    rows_ptr,
    rows_stride,
    route_rows_ptr,
    route_experts_ptr,
    route_weights_ptr,
    norm_scales_ptr,
    output_ptr,
    output_stride,
    eps,
    num_local_experts,
    HIDDEN: tl.constexpr,
    BLOCK_H: tl.constexpr,
    TOP_K: tl.constexpr,
):
    slot = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_H)
    col_mask = cols < HIDDEN
    accumulator = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for k in tl.static_range(TOP_K):
        route = slot * TOP_K + k
        row = tl.load(route_rows_ptr + route).to(tl.int64)
        expert = tl.load(route_experts_ptr + route).to(tl.int64)
        if (row >= 0) & (expert >= 0) & (expert < num_local_experts):
            x = tl.load(rows_ptr + row * rows_stride + cols, mask=col_mask, other=0.0)
            x = x.to(tl.float32)
            rstd = tl.rsqrt(tl.sum(x * x, axis=0) / HIDDEN + eps)
            scale = tl.load(
                norm_scales_ptr + expert * HIDDEN + cols, mask=col_mask, other=0.0
            )
            normalized = (x * rstd * scale).to(tl.bfloat16).to(tl.float32)
            accumulator += normalized * tl.load(route_weights_ptr + route).to(
                tl.float32
            )
    tl.store(
        output_ptr + slot * output_stride + cols,
        accumulator.to(output_ptr.dtype.element_ty),
        mask=col_mask,
    )


def expert_rmsnorm_permuted_routes(
    rows: torch.Tensor,
    route_rows: torch.Tensor,
    route_experts: torch.Tensor,
    route_weights: torch.Tensor,
    norm_scales: torch.Tensor,
    eps: float,
    *,
    top_k: int,
    num_out_rows: int,
) -> torch.Tensor:
    num_routes = route_rows.numel()
    num_slots = num_routes // top_k
    hidden = rows.shape[1]
    if num_routes != num_slots * top_k:
        raise ValueError(
            f"route_rows length ({num_routes}) must be divisible by top_k ({top_k})"
        )
    if route_experts.numel() != num_routes or route_weights.numel() != num_routes:
        raise ValueError(
            f"expected {num_routes} route experts and weights, "
            f"got {route_experts.numel()} and {route_weights.numel()}"
        )
    if not (
        route_rows.is_contiguous()
        and route_experts.is_contiguous()
        and route_weights.is_contiguous()
    ):
        raise ValueError(
            "route_rows, route_experts, and route_weights must be contiguous"
        )
    if rows.stride(1) != 1:
        raise ValueError(f"expected rows.stride(1) == 1, got {rows.stride()}")
    if norm_scales.shape[1] != hidden or not norm_scales.is_contiguous():
        raise ValueError(
            f"expected contiguous norm_scales with hidden={hidden}, "
            f"got shape {tuple(norm_scales.shape)} "
            f"contiguous={norm_scales.is_contiguous()}"
        )
    output = torch.empty((num_out_rows, hidden), dtype=rows.dtype, device=rows.device)
    if num_slots == 0:
        return output
    block_h = triton.next_power_of_2(hidden)
    _expert_rmsnorm_permuted_routes_kernel[(num_slots,)](
        rows,
        rows.stride(0),
        route_rows,
        route_experts,
        route_weights,
        norm_scales,
        output,
        output.stride(0),
        eps,
        norm_scales.shape[0],
        HIDDEN=hidden,
        BLOCK_H=block_h,
        TOP_K=top_k,
        num_warps=16 if block_h >= 4096 else 8,
    )
    return output
