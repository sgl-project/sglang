"""Times the MSA-v1 decode indexer with and without context parallelism (2 GPUs).

Run: torchrun --nproc-per-node 2 test/manual/kernels/attention/bench_msa_v1_indexer_decode_cp.py
"""

import os
import sys

import torch
import torch.distributed as dist

sys.path.insert(
    0,
    os.path.join(
        os.path.dirname(__file__), "../../../registered/kernels/ops/attention"
    ),
)
from test_msa_v1_indexer_decode_cp import (  # noqa: E402
    PAGE,
    _dist,
    _inputs,
    _local_q,
    _refresh,
    _run_both,
    _run_cp,
    _setup,
)


def _bench(
    batch=32, query_length=8, context=150_000, max_pages=8192, layers=8, iters=20
):
    rank, group = _dist()
    stock, with_cp = plans = _setup(
        group=group, batch=batch, query_length=query_length, max_pages=max_pages
    )
    pages_per_req = (context + query_length + PAGE - 1) // PAGE
    # One cache per layer so consecutive layers read cold index K.
    caches = []
    for layer in range(layers):
        q, packed_k, k_scale, page_table, lens = _inputs(
            batch=batch,
            query_length=query_length,
            seq_lens=[context + query_length] * batch,
            max_pages=pages_per_req,
            tie_pages=0,
            seed=layer,
        )
        caches.append((packed_k, k_scale))
    full_table = torch.zeros(batch, max_pages, dtype=torch.int32, device="cuda")
    full_table[:, :pages_per_req] = page_table
    _refresh(plans, full_table, lens)
    q_local = _local_q(q, rank, stock)
    one = torch.ones((), device="cuda")
    cp_out = torch.empty_like(stock.result).permute(1, 0, 2).contiguous()

    def stock_step():
        for packed_k, k_scale in caches:
            stock.run(q_local, packed_k, k_scale, one)

    def cp_step():
        for packed_k, k_scale in caches:
            _run_cp(with_cp, q_local, packed_k, k_scale, cp_out)

    results = {}
    for name, fn in (("stock", stock_step), ("cp", cp_step)):
        fn()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            fn()
        times = []
        for _ in range(iters):
            dist.barrier()
            torch.cuda.synchronize()
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            graph.replay()
            end.record()
            end.synchronize()
            times.append(start.elapsed_time(end) * 1000 / layers)
        times.sort()
        results[name] = times[len(times) // 2]
    ref, out = _run_both(*plans, rank, q, *caches[-1])
    same = torch.equal(ref, out)
    print(
        f"[rank{rank}] bs{batch} x {context} ctx x q{query_length}: stock {results['stock']:.1f} us/layer, "
        f"cp {results['cp']:.1f} us/layer, identical={same}",
        flush=True,
    )


if __name__ == "__main__":
    _bench()
    dist.destroy_process_group()
