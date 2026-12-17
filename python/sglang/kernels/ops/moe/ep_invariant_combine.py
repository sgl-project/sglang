"""Combine weighted routes in a fixed binary tree over global expert IDs."""

import torch
import torch.distributed as dist
import triton
import triton.language as tl


@triton.jit
def _local_tree(
    Rows,
    Ids,
    Out,
    first_expert,
    H: tl.constexpr,
    K: tl.constexpr,
    WIDTH: tl.constexpr,
    DEPTH: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    token = tl.program_id(0)
    col = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    slot = tl.arange(0, BLOCK_K)
    ids = tl.load(Ids + token * K + slot, slot < K, other=-1).to(tl.int32)
    local = ids - first_expert
    # Encode the original slot in the low bits so the rows need no permutation.
    end = WIDTH * BLOCK_K
    keys = tl.where((local >= 0) & (local < WIDTH), local * BLOCK_K + slot, end)
    zero = tl.full((BLOCK_H,), 0.0, tl.float32)
    pending = ()
    for d in tl.static_range(DEPTH):
        pending += (zero,)
    root = zero
    key = tl.min(keys, axis=0)
    while key < end:
        offset = (token.to(tl.int64) * K + key % BLOCK_K) * H + col
        value = tl.load(Rows + offset, col < H, other=0.0).to(tl.float32)
        keys = tl.where(keys == key, end, keys)
        following = tl.min(keys, axis=0)
        # Visit only selected experts, in ascending order. The highest differing
        # bit marks the level where this left subtree must wait for its sibling.
        # Lower levels close now, higher ones retain their pending left child.
        diff = (key ^ following) // BLOCK_K
        updated = ()
        for d in tl.static_range(DEPTH):
            state = diff >> d
            updated += (
                tl.where(state == 1, value, tl.where(state > 1, zero, pending[d])),
            )
            value = pending[d] + value
        pending = updated
        # The end sentinel closes every level on the last iteration.
        root = value
        key = following
    tl.store(Out + token.to(tl.int64) * H + col, root, col < H)


def ep_invariant_combine(
    rows: torch.Tensor,
    global_ids: torch.Tensor,
    num_experts: int,
    group: dist.ProcessGroup,
) -> torch.Tensor:
    """Reduce [tokens, top_k, hidden] weighted BF16 rows on replicated tokens.

    Expert shards must be equal, contiguous and in rank order. Nonlocal slots
    may be uninitialized. Only the root of the global tree rounds to BF16.
    """
    tokens, top_k, hidden = rows.shape
    assert rows.dtype == torch.bfloat16 and rows.is_contiguous()
    assert global_ids.shape == (tokens, top_k) and global_ids.is_contiguous()
    world = group.size()
    width = num_experts // world
    assert width > 0 and num_experts % world == 0 and hidden % world == 0
    assert not (num_experts & (num_experts - 1))
    if not tokens:
        return rows.new_empty((0, hidden))
    partial = rows.new_empty(
        (tokens, hidden), dtype=torch.float32 if world > 1 else rows.dtype
    )
    block_h = 256
    _local_tree[(tokens, triton.cdiv(hidden, block_h))](
        rows,
        global_ids,
        partial,
        group.rank() * width,
        hidden,
        top_k,
        width,
        width.bit_length() - 1,
        triton.next_power_of_2(top_k),
        block_h,
    )
    if world == 1:
        return partial

    # Each rank finishes the tree for a disjoint slice of the flattened
    # output. The exchange keeps sources in rank order even for T < EP.
    received = torch.empty_like(partial)
    dist.all_to_all_single(received.view(-1), partial.view(-1), group=group)
    roots = received.view(world, -1)
    while roots.shape[0] > 1:
        roots = roots[0::2] + roots[1::2]
    output = rows.new_empty((tokens, hidden))
    dist.all_gather_into_tensor(output.view(-1), roots[0].bfloat16(), group=group)
    return output
