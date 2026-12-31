# SPDX-License-Identifier: Apache-2.0
"""Ascend routed BF16 experts with a caller-supplied gated activation."""

from collections.abc import Callable

import torch


def npu_grouped_experts(
    tokens: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    *,
    activate: Callable[[torch.Tensor], torch.Tensor],
) -> torch.Tensor:
    """Apply rank-local experts and reduce top-k routes in FP32."""
    # Take fresh (expert, K, N) views because offload can swap the storage.
    w13_t = w13.bfloat16().transpose(1, 2)
    w2_t = w2.bfloat16().transpose(1, 2)
    result = torch.empty_like(tokens)
    experts = w13_t.shape[0]
    # Bound the top-k expansion even for long video sequences.
    for start in range(0, tokens.shape[0], 4096):
        rows = slice(start, start + 4096)
        indices = ids[rows].int().contiguous()
        expanded, inverse, groups, _ = torch.ops.npu.npu_moe_init_routing_v2(
            tokens[rows].bfloat16().contiguous(),
            indices,
            expert_num=experts,
            active_num=indices.numel(),
            active_expert_range=[0, experts],
            expert_tokens_num_type=0,
            expert_tokens_num_flag=True,
            drop_pad_mode=0,
            row_idx_type=0,
            quant_mode=-1,
        )
        gate_up = _gmm(expanded, w13_t, groups)
        activated = activate(gate_up)
        del gate_up, expanded
        down = _gmm(activated, w2_t, groups)
        result[rows] = npu_combine_routes(down, inverse, weights[rows])
    return result


def _gmm(x, weight, groups):
    return torch.ops.npu.npu_grouped_matmul(
        [x], [weight], group_list=groups, split_item=2, group_type=0, group_list_type=0
    )[0]


def npu_combine_routes(
    down: torch.Tensor, inverse: torch.Tensor, probs: torch.Tensor
) -> torch.Tensor:
    """row_idx_type=0 maps original routes to rows in the GMM result."""
    ordered = down.index_select(0, inverse.reshape(-1).long())
    ordered = ordered.view(*probs.shape, down.size(-1))
    return (ordered.float() * probs.float().unsqueeze(-1)).sum(1).to(down.dtype)
