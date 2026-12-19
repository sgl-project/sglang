"""Expert-major routing for the triton_kernels grouped MoE GEMMs, in one Triton kernel.

Given top-k expert ids per token, the grouped GEMMs need the flat slots
(token * top_k + j) ordered by expert, the token row of each sorted slot, the
routing weights in that order and the slot count per expert. One program sorts
key = expert * BLOCK + slot, so slots stay in order within an expert, and
-1 ids (experts on other EP ranks) take bucket num_experts and sort last.
"""

import torch
import triton
import triton.language as tl

# One program sorts every slot; past this the torch argsort path is used.
MAX_SLOTS = 4096


@triton.jit
def _w4a16_expert_routing_kernel(
    ids_ptr,
    weights_ptr,
    combine_ptr,
    gather_ptr,
    gammas_ptr,
    counts_ptr,
    num_slots,
    NUM_EXPERTS: tl.constexpr,
    TOP_K: tl.constexpr,
    BLOCK: tl.constexpr,
    NUM_BINS: tl.constexpr,
):
    offs = tl.arange(0, BLOCK)
    in_range = offs < num_slots
    ids = tl.load(ids_ptr + offs, mask=in_range, other=-1).to(tl.int32)
    expert = tl.where(ids >= 0, ids, NUM_EXPERTS)
    # Padding past num_slots sorts after the other-rank bucket and is never stored.
    expert = tl.where(in_range, expert, NUM_EXPERTS + 1)
    combine = tl.sort(expert * BLOCK + offs, dim=0) % BLOCK
    tl.store(combine_ptr + offs, combine, mask=in_range)
    tl.store(gather_ptr + offs, combine // TOP_K, mask=in_range)
    weights = tl.load(weights_ptr + combine, mask=in_range, other=0.0)
    tl.store(gammas_ptr + offs, weights.to(tl.float32), mask=in_range)
    counts = tl.histogram(expert, NUM_BINS)
    bins = tl.arange(0, NUM_BINS)
    tl.store(counts_ptr + bins, counts.to(tl.int32), mask=bins <= NUM_EXPERTS)


def can_use_w4a16_expert_routing(topk_ids: torch.Tensor) -> bool:
    return topk_ids.numel() <= MAX_SLOTS


def w4a16_expert_routing(
    topk_ids: torch.Tensor, topk_weights: torch.Tensor, num_experts: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Returns (combine, gather, gammas, counts) for [num_tokens, top_k] routing.

    combine: int32 flat slots sorted by expert (stable), other-rank slots last.
    gather: int32 token row of each sorted slot (combine // top_k).
    gammas: float32 routing weights in sorted order.
    counts: int32 slots per expert, [num_experts + 1]; the last is other ranks'.
    Same results as the stable argsort / scatter_add version in torch.
    """
    num_slots = topk_ids.numel()
    assert num_slots <= MAX_SLOTS, num_slots
    device = topk_ids.device
    combine = torch.empty(num_slots, dtype=torch.int32, device=device)
    gather = torch.empty(num_slots, dtype=torch.int32, device=device)
    gammas = torch.empty(num_slots, dtype=torch.float32, device=device)
    counts = torch.empty(num_experts + 1, dtype=torch.int32, device=device)
    block = max(triton.next_power_of_2(num_slots), 16)
    _w4a16_expert_routing_kernel[(1,)](
        topk_ids.reshape(-1),
        topk_weights.reshape(-1),
        combine,
        gather,
        gammas,
        counts,
        num_slots,
        NUM_EXPERTS=num_experts,
        TOP_K=topk_ids.shape[-1],
        BLOCK=block,
        NUM_BINS=triton.next_power_of_2(num_experts + 2),
        num_warps=4 if block <= 1024 else 8,
    )
    return combine, gather, gammas, counts
