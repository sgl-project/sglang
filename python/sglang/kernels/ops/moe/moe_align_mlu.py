# SPDX-License-Identifier: Apache-2.0
"""PyTorch route alignment for the MLU Triton MoE runner."""

import torch


def moe_align_block_size_mlu(
    topk_ids: torch.Tensor,
    block_size: int,
    num_experts: int,
    ignore_invalid_expert: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Group routes into padded blocks, retaining expert -1 unless ignored.

    Follows the PyTorch alignment pattern in
    ``srt/rocm_muse_spark/muse_moe_triton.py``.
    """
    num_routes = topk_ids.numel()
    device = topk_ids.device
    num_buckets = num_experts + 1
    if num_routes == 0:
        return (
            torch.empty(0, dtype=torch.int32, device=device),
            torch.empty(0, dtype=torch.int32, device=device),
            torch.zeros(1, dtype=torch.int32, device=device),
        )

    if num_routes < num_buckets:
        capacity = num_routes * block_size
    else:
        capacity = num_routes + num_buckets * (block_size - 1)
    capacity = (capacity + 3) // 4 * 4

    # Bucket zero keeps nonlocal routes in blocks whose expert ID is -1.
    bucket = topk_ids.reshape(-1).to(torch.int32) + 1
    min_bucket = 1 if ignore_invalid_expert else 0
    bucket.masked_fill_((bucket < min_bucket) | (bucket >= num_buckets), num_buckets)
    sorted_bucket, order = torch.sort(bucket, stable=True)
    compact_starts = torch.searchsorted(
        sorted_bucket,
        torch.arange(num_buckets + 1, device=device, dtype=torch.int32),
        out_int32=True,
    )
    counts = compact_starts[1:] - compact_starts[:-1]
    padded_counts = (counts + block_size - 1) // block_size * block_size
    padded_ends = torch.cumsum(padded_counts, dim=0)
    padded_starts = padded_ends - padded_counts
    num_tokens_post_pad = padded_ends[-1:].to(torch.int32)

    padded_starts = torch.cat((padded_starts, padded_starts.new_full((1,), capacity)))
    offsets = padded_starts - compact_starts
    destination = torch.arange(num_routes, device=device)
    destination.add_(offsets[sorted_bucket])
    destination.clamp_max_(capacity)

    # Discarded routes share one extra slot outside the returned route table.
    sorted_ids = torch.full(
        (capacity + 1,), num_routes, dtype=torch.int32, device=device
    )
    sorted_ids.scatter_(0, destination, order.to(torch.int32))
    block_starts = torch.arange(0, capacity, block_size, device=device)
    expert_ids = torch.searchsorted(
        padded_ends, block_starts, right=True, out_int32=True
    )
    expert_ids.sub_(1)
    expert_ids.masked_fill_(block_starts >= padded_ends[-1], -1)
    return sorted_ids[:capacity], expert_ids, num_tokens_post_pad
