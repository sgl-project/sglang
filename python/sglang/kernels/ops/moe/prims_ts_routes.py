# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
"""Token rows to FlashInfer Prims-TS routed-MoE inputs (all-reduce EP), and the
per-expert RMSNorm finalization of its expert-grouped (permuted) output rows.

Coverage: FP8 (E4M3) activations with UE8M0 group scales packed four per int32
(the layout sglang_per_token_group_quant_fp8 writes for MXFP8 activations; any
strides), CUDA. Prims-TS takes linear [rows, hidden / 32] uint8 scales and
packed precomputed routes ``(expert << 16) | bf16(weight)``.
"""

import torch
import triton
import triton.language as tl

# bf16 1.0 (0x3F80) is the weight of every packed route: Prims-TS weights routes
# only in its own finalize, which these callers skip (do_finalize=False).
_BF16_ONE: tl.constexpr = tl.constexpr(0x3F80)


@triton.jit
def _unpack_ue8m0_row(
    scale_ptr,
    scale_stride_k,
    out_ptr,
    NUM_WORDS: tl.constexpr,
    WORDS_PAD: tl.constexpr,
):
    # Byte b of packed word j is scale group 4j + b (little endian, as DeepGEMM packs).
    j = tl.arange(0, WORDS_PAD)
    mask = j < NUM_WORDS
    words = tl.load(scale_ptr + j * scale_stride_k, mask=mask, other=0)
    for b in tl.static_range(4):
        tl.store(
            out_ptr + 4 * j + b, ((words >> (8 * b)) & 0xFF).to(tl.uint8), mask=mask
        )


@triton.jit
def _token_routes_kernel(
    scale_ptr,
    scale_stride_t,
    scale_stride_k,
    topk_ids_ptr,
    topk_ids_stride_t,
    scale_out_ptr,
    packed_ids_ptr,
    num_local_experts,
    sentinel_expert,
    NUM_WORDS: tl.constexpr,
    WORDS_PAD: tl.constexpr,
    TOP_K: tl.constexpr,
    TOP_K_PAD: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    _unpack_ue8m0_row(
        scale_ptr + token * scale_stride_t,
        scale_stride_k,
        scale_out_ptr + token * (4 * NUM_WORDS),
        NUM_WORDS,
        WORDS_PAD,
    )
    k = tl.arange(0, TOP_K_PAD)
    mask = k < TOP_K
    ids = tl.load(topk_ids_ptr + token * topk_ids_stride_t + k, mask=mask, other=-1)
    ids = ids.to(tl.int32)
    # Distinct non-local ids keep each token's routes distinct.
    expert = tl.where((ids >= 0) & (ids < num_local_experts), ids, sentinel_expert + k)
    tl.store(packed_ids_ptr + token * TOP_K + k, (expert << 16) | _BF16_ONE, mask=mask)


def prims_ts_token_routes(
    hidden_states_scale: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    num_local_experts: int,
    sentinel_expert: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Token rows -> (linear uint8 scales [T, 4 * W], packed routes [T, K] int32).

    hidden_states_scale [T, W] int32 packs four UE8M0 group scales per word.
    topk_ids [T, K] holds receiver-local expert ids, -1 for another rank's;
    those become ``sentinel_expert + k``, which must not be a local expert.
    """
    num_tokens, num_words = hidden_states_scale.shape
    top_k = topk_ids.shape[1]
    assert hidden_states_scale.dtype == torch.int32
    assert topk_ids.shape[0] == num_tokens and topk_ids.stride(1) == 1
    assert sentinel_expert >= num_local_experts
    device = hidden_states_scale.device
    scale_u8 = torch.empty(
        (num_tokens, 4 * num_words), dtype=torch.uint8, device=device
    )
    packed_ids = torch.empty((num_tokens, top_k), dtype=torch.int32, device=device)
    if num_tokens == 0:
        return scale_u8, packed_ids
    _token_routes_kernel[(num_tokens,)](
        hidden_states_scale,
        hidden_states_scale.stride(0),
        hidden_states_scale.stride(1),
        topk_ids,
        topk_ids.stride(0),
        scale_u8,
        packed_ids,
        num_local_experts,
        sentinel_expert,
        NUM_WORDS=num_words,
        WORDS_PAD=triton.next_power_of_2(num_words),
        TOP_K=top_k,
        TOP_K_PAD=triton.next_power_of_2(top_k),
        num_warps=1,
    )
    return scale_u8, packed_ids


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
            # Round the normalized route to bf16 before the fp32 router weighting,
            # as the TOKEN_TOPK and EXPANDED finalizers do.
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
    """RMS-normalize each route's expert row with its expert's scale, round it
    to bf16, weight it in fp32 and sum a slot's ``top_k`` routes.

    rows [P, H] bf16 in any route order; route_rows / route_experts /
    route_weights [S * top_k] give each route's row (< 0: none), local expert
    (outside [0, E): none) and weight. Slot s writes output row s; a slot with
    no route writes zeros. Returns [num_out_rows, H] in rows' dtype.
    """
    num_routes = route_rows.numel()
    num_slots = num_routes // top_k
    hidden = rows.shape[1]
    assert num_routes == num_slots * top_k
    assert route_experts.numel() == num_routes and route_weights.numel() == num_routes
    assert route_rows.is_contiguous() and route_experts.is_contiguous()
    assert route_weights.is_contiguous() and rows.stride(1) == 1
    assert norm_scales.shape[1] == hidden and norm_scales.is_contiguous()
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
