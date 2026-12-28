# SPDX-License-Identifier: Apache-2.0
"""Round-robin expert simulation for MoE benchmarks on MLU."""

import torch
import triton
import triton.language as tl
from triton.runtime import fast_libentry


def is_supported(
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    num_token_non_padded: torch.Tensor | None,
    to_physical_map: torch.Tensor | None,
) -> bool:
    return (
        num_token_non_padded is None
        and to_physical_map is None
        and topk_ids.numel() > 0
        and topk_ids.is_contiguous()
        and topk_weights.is_contiguous()
    )


@fast_libentry()
@triton.jit(do_not_specialize=["num_slots", "deal_offset"])
def _round_robin_kernel(
    ids,
    weights,
    num_slots,
    num_ranks,
    experts_per_rank,
    deal_offset,
    weight,
    BLOCK: tl.constexpr,
):
    slots = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    deal = slots + deal_offset
    rank = deal % num_ranks
    expert = (deal // num_ranks) % experts_per_rank
    mask = slots < num_slots
    tl.store(ids + slots, rank * experts_per_rank + expert, mask=mask)
    tl.store(weights + slots, weight, mask=mask)


def simulate_round_robin_routing(
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    num_ranks: int,
    experts_per_rank: int,
    deal_offset: int,
    weight: float,
) -> None:
    """Fill contiguous [tokens, k] logical expert IDs and weights in place."""
    num_slots = topk_ids.numel()
    block = 2048
    _round_robin_kernel[(triton.cdiv(num_slots, block),)](
        topk_ids,
        topk_weights,
        num_slots,
        num_ranks,
        experts_per_rank,
        deal_offset,
        weight,
        BLOCK=block,
        num_warps=4,
        num_stages=1,
    )
