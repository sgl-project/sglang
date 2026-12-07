# SPDX-License-Identifier: Apache-2.0
from typing import Optional

import torch
import triton
import triton.language as tl


@triton.jit
def _pack_shared_routed_kernel(
    output_ptr,
    shared_ptr,
    routed_ptr,
    shared_stride_m,
    shared_stride_h,
    routed_stride_m,
    routed_stride_h,
    num_tokens,
    first_token,
    num_routed,
    hidden_size: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    rows, cols = offsets // hidden_size, offsets % hidden_size
    valid = rows < num_tokens
    shared = tl.load(
        shared_ptr + rows * shared_stride_m + cols * shared_stride_h,
        mask=valid,
        other=0,
    )
    local_rows = rows - first_token
    routed = tl.load(
        routed_ptr + local_rows * routed_stride_m + cols * routed_stride_h,
        mask=valid & (local_rows >= 0) & (local_rows < num_routed),
        other=0,
    )
    tl.store(output_ptr + offsets, shared, mask=valid)
    tl.store(output_ptr + num_tokens * hidden_size + offsets, routed, mask=valid)


def pack_shared_routed(
    output: torch.Tensor,
    shared: torch.Tensor,
    routed: torch.Tensor,
    first_token: int,
) -> None:
    """Pack shared rows and a disjoint routed slice into two contiguous regions.

    The output must not alias either input; all other routed rows become zero.
    Inputs may be strided, and stores cast to the output dtype.
    """
    num_tokens, hidden_size = shared.shape
    if output.shape != (2 * num_tokens, hidden_size) or not output.is_contiguous():
        raise ValueError("output must be contiguous with twice the shared rows")
    if routed.ndim != 2 or routed.shape[1] != hidden_size or first_token < 0:
        raise ValueError("routed must have the shared width and a nonnegative offset")
    if not num_tokens:
        return
    _pack_shared_routed_kernel[(triton.cdiv(shared.numel(), 1024),)](
        output,
        shared,
        routed,
        *shared.stride(),
        *routed.stride(),
        num_tokens,
        first_token,
        routed.shape[0],
        hidden_size,
        BLOCK=1024,
    )


# Batches of more tokens than this take each route's RMS from a launch of their
# own (`_route_rstd_kernel`, the same sum), not from every column program.
ROUTE_RSTD_TOKENS = 64


@triton.jit
def _route_rstd_kernel(
    sumsq_ptr,
    local_expert_ids_ptr,
    rstd_ptr,
    eps,
    hidden_size: tl.constexpr,
    num_groups: tl.constexpr,
    num_local_experts: tl.constexpr,
    BLOCK_G: tl.constexpr,
):
    # Program r: route r's reciprocal RMS from its row's sums of squares, as
    # `_expert_rmsnorm_route_sum_kernel` sums them.
    route = tl.program_id(0).to(tl.int64)
    groups = tl.arange(0, BLOCK_G)
    local_expert = tl.load(local_expert_ids_ptr + route)
    is_local = (local_expert >= 0) & (local_expert < num_local_experts)
    sumsq = tl.load(
        sumsq_ptr + route * num_groups + groups,
        mask=(groups < num_groups) & is_local,
        other=0.0,
    )
    tl.store(rstd_ptr + route, tl.rsqrt(tl.sum(sumsq, axis=0) / hidden_size + eps))


@triton.jit
def _expert_rmsnorm_route_sum_kernel(
    routes_ptr,
    sumsq_ptr,
    rstd_ptr,
    local_expert_ids_ptr,
    route_weights_ptr,
    norm_scales_ptr,
    output_ptr,
    output_stride_m,
    eps,
    hidden_size: tl.constexpr,
    num_groups: tl.constexpr,
    top_k: tl.constexpr,
    num_local_experts: tl.constexpr,
    BLOCK_G: tl.constexpr,
    CHUNK: tl.constexpr,
    ROUTE_RSTD: tl.constexpr,
):
    # Program (token, chunk) writes CHUNK columns of the token's sum; every
    # chunk's program takes each route's RMS from the row's sums of squares,
    # or with ROUTE_RSTD from `_route_rstd_kernel`'s.
    token = tl.program_id(0).to(tl.int64)
    groups = tl.arange(0, BLOCK_G)
    cols = tl.program_id(1) * CHUNK + tl.arange(0, CHUNK)
    col_mask = cols < hidden_size
    accumulator = tl.zeros((CHUNK,), dtype=tl.float32)
    # Unrolled, so the loads of every route of the token are issued up front.
    for slot in tl.static_range(top_k):
        route = token * top_k + slot
        local_expert = tl.load(local_expert_ids_ptr + route)
        is_local = (local_expert >= 0) & (local_expert < num_local_experts)
        if ROUTE_RSTD:
            rstd = tl.load(rstd_ptr + route)
        else:
            sumsq = tl.load(
                sumsq_ptr + route * num_groups + groups,
                mask=(groups < num_groups) & is_local,
                other=0.0,
            )
            rstd = tl.rsqrt(tl.sum(sumsq, axis=0) / hidden_size + eps)
        mask = col_mask & is_local
        x = tl.load(routes_ptr + route * hidden_size + cols, mask=mask, other=0.0).to(
            tl.float32
        )
        scale = tl.load(
            norm_scales_ptr + local_expert * hidden_size + cols, mask=mask, other=0.0
        ).to(tl.float32)
        normalized = tl.where(is_local, x * rstd * scale, 0.0)
        # Each normalized route row is rounded to the routes' dtype before its
        # fp32 weighting, as torch.rms_norm of the bf16 row returns it.
        normalized = normalized.to(routes_ptr.dtype.element_ty).to(tl.float32)
        accumulator += normalized * tl.load(route_weights_ptr + route).to(tl.float32)
    # The sum is rounded to the routes' dtype, then stored in the output's.
    total = accumulator.to(routes_ptr.dtype.element_ty)
    tl.store(output_ptr + token * output_stride_m + cols, total, mask=col_mask)


def expert_rmsnorm_route_sum(
    routes: torch.Tensor,
    sumsq: torch.Tensor,
    local_expert_ids: torch.Tensor,
    route_weights: torch.Tensor,
    norm_scales: torch.Tensor,
    eps: float,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Each route's expert output RMS-normalized with its expert's scale and
    rounded to its dtype, then the routes of a token weighted and summed in fp32
    in slot order and rounded to the routes' dtype, in one launch of a program
    per token and 1024 columns (past ``ROUTE_RSTD_TOKENS`` tokens, after a
    launch of a program per route for its RMS: the same bits).

    routes [tokens, top_k, hidden]; sumsq [tokens, top_k, groups] fp32, each
    route row's sums of squares over consecutive column groups, summed here in
    a fixed order (a route's norm depends on its own row only);
    local_expert_ids [tokens, top_k] int32, -1 for a route to another rank's
    expert (it adds zero, whatever its rows hold). The sums go to ``out``
    ([tokens, hidden] with unit column stride, any float dtype: the rounded sum
    is stored exactly in fp32), else to a new tensor of the routes' dtype.
    """
    num_tokens, top_k, hidden_size = routes.shape
    num_groups = sumsq.shape[-1]
    if sumsq.shape != (num_tokens, top_k, num_groups) or sumsq.dtype != torch.float32:
        raise ValueError("sumsq must be fp32 [tokens, top_k, groups]")
    if local_expert_ids.shape != (num_tokens, top_k) or route_weights.shape != (
        num_tokens,
        top_k,
    ):
        raise ValueError("local_expert_ids and route_weights must be [tokens, top_k]")
    if norm_scales.ndim != 2 or norm_scales.shape[1] != hidden_size:
        raise ValueError("norm_scales must be [local experts, hidden]")
    if out is None:
        out = routes.new_empty((num_tokens, hidden_size))
    if out.shape != (num_tokens, hidden_size) or out.stride(1) != 1:
        raise ValueError("out must be [tokens, hidden] with unit column stride")
    assert routes.is_contiguous() and sumsq.is_contiguous()
    if num_tokens == 0:
        return out
    chunk = min(triton.next_power_of_2(hidden_size), 1024)
    local_expert_ids = local_expert_ids.contiguous()
    route_rstd = num_tokens > ROUTE_RSTD_TOKENS
    rstd = sumsq
    if route_rstd:
        rstd = sumsq.new_empty((num_tokens * top_k,))
        _route_rstd_kernel[(num_tokens * top_k,)](
            sumsq,
            local_expert_ids,
            rstd,
            eps,
            hidden_size=hidden_size,
            num_groups=num_groups,
            num_local_experts=norm_scales.shape[0],
            BLOCK_G=triton.next_power_of_2(num_groups),
            num_warps=4,
        )
    _expert_rmsnorm_route_sum_kernel[(num_tokens, triton.cdiv(hidden_size, chunk))](
        routes,
        sumsq,
        rstd,
        local_expert_ids,
        route_weights.contiguous(),
        norm_scales.contiguous(),
        out,
        out.stride(0),
        eps,
        hidden_size=hidden_size,
        num_groups=num_groups,
        top_k=top_k,
        num_local_experts=norm_scales.shape[0],
        BLOCK_G=triton.next_power_of_2(num_groups),
        CHUNK=chunk,
        ROUTE_RSTD=route_rstd,
        num_warps=4,
    )
    return out
