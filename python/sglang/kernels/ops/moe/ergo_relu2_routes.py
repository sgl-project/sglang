# SPDX-License-Identifier: Apache-2.0
"""Per-route ReLU² MXFP4 expert rows on AMD gfx950 through AITER's CK-Tile MoE stages.

Ergo's experts are non-gated ReLU² MLPs, and each expert's output is RMS-normalized with its own scale
*before* the routes are weighted and summed. The normalization is nonlinear, so the GEMM2 epilogue cannot
perform the top-k sum: every route needs its own unweighted row.

AITER's stage 2 always sums the routes of a token. Running it on the stage-1 activations re-sorted as top-1
rows (weight 1) makes the "sum" a copy, which yields one row per route.

The two-stage scheme is adapted from vLLM's ``rocm_aiter_relu2_mxfp4_routes``
(vllm/models/ergo/amd/ops/moe.py, Apache-2.0, Copyright contributors to the vLLM project).
"""

import torch

_FP4 = getattr(torch, "float4_e2m1fn_x2", None)
_E8M0 = getattr(torch, "float8_e8m0fnu", None)


def relu2_routes_block_m(num_routes: int) -> int:
    # Fastest CK-Tile block_m at Ergo's per-rank shapes on gfx950 (32 of 256 experts,
    # hidden 8192, intermediate 4096); block_m 128 is not supported.
    return 16 if num_routes < 2048 else 32 if num_routes < 8192 else 64


def _as(t: torch.Tensor, dtype) -> torch.Tensor:
    return t if dtype is None or t.dtype == dtype else t.view(dtype)


def relu2_mxfp4_routes(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    w1_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    topk_ids: torch.Tensor,
    expert_mask: torch.Tensor | None,
) -> torch.Tensor:
    """One unweighted GEMM2 row per route: ``[num_tokens, top_k, hidden]``.

    Args:
        hidden_states: ``[T, hidden]`` bf16.
        w1: gate-only up projection ``[E_local, intermediate, hidden / 2]``, MXFP4, preshuffled with
            ``shuffle_weight_a16w4(..., gate_up=False)``.
        w2: down projection ``[E_local, hidden, intermediate / 2]``, same preshuffle.
        w1_scale, w2_scale: E8M0 block scales preshuffled with ``shuffle_scale_a16w4(..., gate_up=False)``.
        topk_ids: ``[T, top_k]`` *global* expert ids.
        expert_mask: ``[num_experts]`` 0/1 mask of the experts this rank owns, or None when every expert is local.

    Rows of routes to experts on other ranks are left zero.
    """
    from aiter import ActivationType
    from aiter.fused_moe import (
        cktile_moe_stage1,
        cktile_moe_stage2,
        get_inter_dim,
        moe_sorting,
    )

    assert hidden_states.dtype == torch.bfloat16 and hidden_states.is_contiguous()
    w1, w2 = _as(w1, _FP4), _as(w2, _FP4)
    w1_scale, w2_scale = _as(w1_scale, _E8M0), _as(w2_scale, _E8M0)

    num_tokens, top_k = topk_ids.shape
    _, hidden_size, inter_dim = get_inter_dim(w1.shape, w2.shape)
    num_experts = w1.shape[0] if expert_mask is None else expert_mask.numel()
    block_m = relu2_routes_block_m(num_tokens * top_k)
    topk_ids = topk_ids.to(torch.int32)
    ones = torch.ones(
        num_tokens, top_k, dtype=torch.float32, device=hidden_states.device
    )

    # Stage 1 on the unexpanded input with the top-k sort: [T, top_k, intermediate] activations.
    sorted_ids, _, sorted_expert_ids, num_valid_ids, _ = moe_sorting(
        topk_ids,
        ones,
        num_experts,
        hidden_size,
        hidden_states.dtype,
        block_size=block_m,
        expert_mask=expert_mask,
        accumulate=False,
    )
    # Zeroed, not empty: stage 1 sorts by expert and assumes a token's top-k experts are distinct. A row
    # whose routes repeat an expert (CUDA-graph padding rows are routed to expert 0 eight times) gets only one
    # of its slots written, and stage 2 would read the other slots from stale graph-pool memory, which can hold
    # NaN. Zero rows give zero routes, and they carry weight 0.
    act = torch.zeros(
        num_tokens,
        top_k,
        inter_dim,
        dtype=hidden_states.dtype,
        device=hidden_states.device,
    )
    cktile_moe_stage1(
        hidden_states,
        w1,
        w2,
        sorted_ids,
        sorted_expert_ids,
        num_valid_ids,
        act,
        top_k,
        block_m,
        None,
        w1_scale,
        activation=ActivationType.Relu2,
        dtype=hidden_states.dtype,
    )
    # Stage 2 on the routes as top-1 rows. This second sort also zeroes `routes`, which stage 2 accumulates into.
    sorted_ids, sorted_weights, sorted_expert_ids, num_valid_ids, routes = moe_sorting(
        topk_ids.view(-1, 1),
        ones.view(-1, 1),
        num_experts,
        hidden_size,
        hidden_states.dtype,
        block_size=block_m,
        expert_mask=expert_mask,
    )
    cktile_moe_stage2(
        act.view(num_tokens * top_k, 1, inter_dim),
        w1,
        w2,
        sorted_ids,
        sorted_expert_ids,
        num_valid_ids,
        routes,
        1,
        w2_scale,
        None,
        block_m,
        activation=ActivationType.Relu2,
        sorted_weights=sorted_weights,
    )
    return routes.view(num_tokens, top_k, hidden_size)
