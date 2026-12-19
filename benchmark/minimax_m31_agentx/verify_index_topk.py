"""Check exact NVFP4 page selection and time captured kernels on four gfx950 ranks.

Run with torchrun --standalone --nproc-per-node=4. Inputs use a shared
replicated page table and four verify rows per request. Timings cover the
local path below the CP threshold, otherwise the CP partial score and IPC
exchange with already gathered queries. The query gather is unchanged.
"""

import os
import statistics
from datetime import timedelta
from types import SimpleNamespace

import torch
import torch.distributed as dist
from sglang.kernels.ops.attention.minimax_sparse.common.nvfp4 import Nvfp4Cache
from sglang.kernels.ops.attention.minimax_sparse.decode.verify_topk_gfx950 import (
    CpExchange,
    can_fuse_verify_topk,
    cp_verify_exchange,
    fused_verify_topk_idx,
)
from sglang.srt.environ import envs
from sglang.srt.layers.attention.minimax_sparse_ops.indexer_cp import CP_MIN_VERIFY_REQS

BLOCK, KT, DRAFT, WORLD = 128, 16, 4, 4
SCALE = BLOCK**-0.5
FLAG = envs.SGLANG_MINIMAX_M3_AMD_WAVE_TOPK
MERGE = envs.SGLANG_MINIMAX_M3_AMD_WAVE_TOPK_MERGE


def inputs(bs, device):
    # All ranks generate the same replicated pages, queries and lengths.
    gen = torch.Generator(device=device).manual_seed(bs + 409)
    prefix = [32768 + (i * 113741 % 163840) for i in range(bs)]
    max_pages = (max(prefix) + DRAFT + BLOCK - 1) // BLOCK
    n = bs * max_pages
    pages = torch.randperm(n, generator=gen, device=device).view(bs, max_pages) + 1
    table = (
        (pages[:, :, None] * BLOCK + torch.arange(BLOCK, device=device))
        .flatten(1)
        .int()
    )
    # Same page stride and component offsets as MiniMaxM3Nvfp4IndexKPool.
    slab = torch.randint(
        256, (n + 1, BLOCK * 72), device=device, dtype=torch.uint8, generator=gen
    )
    scales = slab[:, BLOCK * 64 :].view(n + 1, BLOCK, 8)
    scales.random_(32, 64, generator=gen)  # finite, positive E4M3 scale bytes
    cache = Nvfp4Cache(
        payload=slab[:, : BLOCK * 64].view(n + 1, BLOCK, 64), scales=scales
    )
    q = torch.randn(
        WORLD, bs * DRAFT, BLOCK, device=device, generator=gen, dtype=torch.bfloat16
    )
    slots = torch.arange(bs, device=device).repeat_interleave(DRAFT)
    lens = torch.tensor(
        [p + j + 1 for p in prefix for j in range(DRAFT)], device=device
    )
    return q, cache, table, slots, lens


def probe(bs, group, exchange, device):
    rank = group.rank_in_group
    cp = bs >= CP_MIN_VERIFY_REQS
    q, cache, table, slots, lens = inputs(bs, device)
    local_q = q[rank, :, None, :]
    assert can_fuse_verify_topk(local_q, cache, DRAFT, KT, 1, BLOCK, BLOCK)

    def run(partitioned):
        common = dict(
            k_cache=cache,
            req_to_token=table,
            seq_lens=lens,
            max_seqlen=table.shape[1],
            slot_ids=slots,
            num_draft=DRAFT,
            block_size=BLOCK,
            topk=KT,
            init_blocks=0,
            local_blocks=1,
            sm_scale=SCALE,
        )
        if partitioned:
            return cp_verify_exchange(q_heads=q, exchange=exchange, **common)
        return fused_verify_topk_idx(q=local_q, k_scale=1.0, **common)

    def reference():
        with FLAG.override(False):
            return run(False)

    def check(out, ref):
        mismatches = (out != ref).sum().cpu()
        dist.all_reduce(mismatches)
        assert mismatches.item() == 0, f"bs={bs}, differing ids={mismatches.item()}"

    graphs = []
    ref = reference()
    for wave, merge in ((False, False), (True, False), (True, True)):
        with FLAG.override(wave), MERGE.override(merge):
            assert FLAG.get() == wave and MERGE.get() == merge
            check(run(cp), ref)
            graph = torch.cuda.CUDAGraph()
            torch.cuda.synchronize()
            dist.barrier()
            with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                out = run(cp)
            graphs.append((graph, out))

    # Both captured graphs must respond to dynamic lengths and tied scores.
    saved_q, saved_lens = q.clone(), lens.clone()
    for tied in (True, False):
        if tied:
            q.zero_()
            lens[:8] = torch.tensor([0, 1, 2, 3, 2046, 2047, 2048, 2049], device=device)
        else:
            q.copy_(saved_q)
            lens.copy_(saved_lens)
        ref = reference()
        for graph, out in graphs:
            graph.replay()
            check(out, ref)

    elapsed = [[], [], []]
    start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    # Rotate ABC/CBA through all positions. Count the slowest rank per sample.
    order = (0, 1, 2, 2, 1, 0, 1, 2, 0, 0, 2, 1, 2, 0, 1, 1, 0, 2)
    for arm in order * 2:
        graph = graphs[arm][0]
        for _ in range(5):
            graph.replay()
        torch.cuda.synchronize()
        dist.barrier()
        start.record()
        for _ in range(64):
            graph.replay()
        stop.record()
        stop.synchronize()
        sample = torch.tensor([start.elapsed_time(stop) * 1000 / 64])
        dist.all_reduce(sample, op=dist.ReduceOp.MAX)
        elapsed[arm].append(sample.item())
    if rank == 0:
        a, b, c = map(statistics.median, elapsed)
        print(
            f"bs={bs} cp={cp} parity=pass median_us={a:.3f}/{b:.3f}/{c:.3f} "
            f"wave/base={b/a:.4f} merge/base={c/a:.4f} merge/wave={c/b:.4f} "
            f"base_us={[round(x, 3) for x in elapsed[0]]} "
            f"wave_us={[round(x, 3) for x in elapsed[1]]} "
            f"merge_us={[round(x, 3) for x in elapsed[2]]}",
            flush=True,
        )


def main():
    rank = int(os.environ["LOCAL_RANK"])
    assert int(os.environ["WORLD_SIZE"]) == WORLD
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    assert torch.cuda.get_device_properties(device).gcnArchName.split(":")[0] == "gfx950"
    dist.init_process_group("gloo", timeout=timedelta(minutes=5))
    try:
        group = SimpleNamespace(
            rank_in_group=rank, cpu_group=dist.group.WORLD, world_size=WORLD
        )
        exchange = CpExchange(group, device)
        with torch.cuda.stream(torch.cuda.Stream(device=device)):
            for bs in (8, 11, 12, 40, 48, 52):
                probe(bs, group, exchange, device)
        torch.cuda.synchronize()
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
