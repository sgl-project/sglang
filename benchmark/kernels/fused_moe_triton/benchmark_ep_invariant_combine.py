"""Check MoE combine across EP sizes and benchmark its communication phase.

Run on one node, e.g. torchrun --standalone --nproc-per-node=4 <this file>.
The same preweighted BF16 routes are used at every EP size. Routing, expert
GEMMs and building the local partials are outside the timed region.
"""

import argparse
import os
from statistics import median

import torch
import torch.distributed as dist


def pairwise(rows):
    """Reduce adjacent siblings in expert order. Keep internal nodes in FP32."""
    while len(rows) > 1:
        rows = rows[0::2] + rows[1::2]
    return rows[0]


def local_roots(rows, ids, experts, rank, world):
    # A deliberately simple dense oracle, chunked to bound scratch memory.
    # A serving kernel would walk only the nonempty paths of the tree.
    tokens, _, hidden = rows.shape
    width = experts // world
    start = rank * width
    result = torch.empty((tokens, hidden), dtype=torch.float32, device=rows.device)
    for offset in range(0, tokens, 64):
        batch = rows[offset : offset + 64]
        indices = ids[offset : offset + 64, :, None].expand_as(batch)
        leaves = result.new_zeros(len(batch), experts, hidden)
        leaves.scatter_(1, indices, batch.float())
        subtree = leaves[:, start : start + width]
        result[offset : offset + len(batch)] = pairwise(subtree.transpose(0, 1))
    return result


def tree_exchange(partial, world):
    # Each rank finishes the tree for 1/world of the output elements.
    # all_to_all_single places received slices in source-rank order.
    recv = torch.empty_like(partial)
    dist.all_to_all_single(recv, partial)
    root = pairwise(recv.view(world, -1)).bfloat16()
    out = torch.empty_like(partial, dtype=torch.bfloat16)
    dist.all_gather_into_tensor(out.view(-1), root)
    return out


def time_us(fn, warmup, repeats, prepare=None):
    for _ in range(warmup):
        if prepare is not None:
            prepare()
        fn()
    torch.cuda.synchronize()
    dist.barrier()
    events = [
        (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
        for _ in range(repeats)
    ]
    for start, end in events:
        if prepare is not None:
            prepare()
        start.record()
        fn()
        end.record()
    torch.cuda.synchronize()
    times = torch.tensor([a.elapsed_time(b) * 1000 for a, b in events], device="cuda")
    dist.all_reduce(times, op=dist.ReduceOp.MAX)
    return median(times.tolist())


def run(args, tokens):
    rank, world = dist.get_rank(), dist.get_world_size()
    gen = torch.Generator(device="cuda").manual_seed(1234 + tokens)
    ids = (
        torch.rand(tokens, args.experts, generator=gen, device="cuda")
        .topk(args.topk)
        .indices
    )
    rows = torch.randn(
        tokens,
        args.topk,
        args.hidden,
        generator=gen,
        device="cuda",
        dtype=torch.bfloat16,
    )
    # Exercise cancellation and empty subtrees even in a tiny run.
    ids[0] = torch.arange(args.topk, device="cuda").flip(0)
    rows[0, :2] = torch.tensor([2**20, -(2**20)], device="cuda")[:, None]
    if args.topk >= 4:
        # Interleave four quadrants. Reducing in route order gives 2,
        # while the expert-ordered tree gives 0.
        step = args.experts // 4
        chosen = [0, 2 * step, step, 3 * step]
        remaining = [i for i in range(args.experts) if i not in chosen]
        ids[0] = torch.tensor((chosen + remaining)[: args.topk], device="cuda")
        rows[0].zero_()
        rows[0, :4] = torch.tensor([2**30, -(2**30), 1, 1], device="cuda")[:, None]
    reference = local_roots(rows, ids, args.experts, 0, 1).bfloat16()
    partial = local_roots(rows, ids, args.experts, rank, world)
    slots = rows.masked_fill((ids // (args.experts // world) != rank).unsqueeze(-1), 0)

    buf = slots.clone()

    def exchange_slots():
        # Each slot has a single writer. The result is still uncombined.
        dist.all_reduce(buf)
        return buf

    def exchange_tree():
        return tree_exchange(partial, world)

    torch.testing.assert_close(exchange_slots(), rows, atol=0, rtol=0)
    result = exchange_tree()
    torch.testing.assert_close(
        result.view(torch.int16), reference.view(torch.int16), atol=0, rtol=0
    )
    # Negative control: rounding the local subtree before communication
    # can change the result even with deterministic routing and GEMMs.
    rounded = partial.bfloat16()
    dist.all_reduce(rounded)
    mismatches = (rounded.view(torch.int16) != reference.view(torch.int16)).sum().item()
    slots_us = time_us(
        exchange_slots, args.warmup, args.repeats, lambda: buf.copy_(slots)
    )
    tree_us = time_us(exchange_tree, args.warmup, args.repeats)
    if rank == 0:
        print(
            f"EP={world} tokens={tokens} hidden={args.hidden} topk={args.topk} "
            f"tree_mismatches=0 rounded_mismatches={mismatches}/{result.numel()} "
            f"slots_us={slots_us:.1f} tree_us={tree_us:.1f}"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=int, nargs="+", default=[1, 64, 8192])
    parser.add_argument("--hidden", type=int, default=2048)
    parser.add_argument("--experts", type=int, default=128)
    parser.add_argument("--topk", type=int, default=8)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=50)
    args = parser.parse_args()
    world = int(os.environ["WORLD_SIZE"])
    if any(n < 1 or n & (n - 1) for n in (args.experts, world)) or world > args.experts:
        parser.error("experts and EP size must be powers of two with EP <= experts")
    if args.hidden <= 0 or args.hidden % world or min(args.tokens) < 1:
        parser.error("use positive sizes with hidden divisible by EP")
    if not 2 <= args.topk <= args.experts or args.repeats < 1 or args.warmup < 0:
        parser.error(
            "require 2 <= topk <= experts, positive repeats and nonnegative warmup"
        )
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl")
    try:
        for tokens in args.tokens:
            run(args, tokens)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
