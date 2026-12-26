"""Compare CPU metadata gather/broadcast with growing-block recursive doubling.

Local: OMP_NUM_THREADS=1 GLOO_SOCKET_IFNAME=lo python benchmark/bench_cpu_metadata.py
Multi-node: torchrun [rendezvous arguments] benchmark/bench_cpu_metadata.py
No model or accelerator work is performed.
"""

import argparse
import importlib.util
import json
import os
import random
import statistics
import tempfile
import time
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

_spec = importlib.util.spec_from_file_location(
    "cpu_metadata",
    Path(__file__).resolve().parents[1]
    / "python/sglang/srt/distributed/cpu_metadata.py",
)
_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_module)
recursive_doubling_rows = _module.try_recursive_doubling_rows


def baseline(output, row, group):
    """Existing exchange_sync_rows CPU protocol for matching buffers."""
    if group.size() <= 2:
        dist.all_gather_into_tensor(output, row, group=group)
        return
    root = dist.get_global_rank(group, 0)
    if group.rank() == 0:
        dist.gather(
            row,
            gather_list=list(output.view(group.size(), -1).unbind(0)),
            dst=root,
            group=group,
        )
    else:
        dist.gather(row, dst=root, group=group)
    dist.broadcast(output, src=root, group=group)


def candidate(output, row, group):
    if not recursive_doubling_rows(output, row, group):
        baseline(output, row, group)


def worker(rank, size, store, args):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method="env://" if store is None else "file://" + store,
        rank=rank,
        world_size=size,
        timeout=timedelta(seconds=120),
    )
    try:
        group = dist.group.WORLD
        summaries = []
        raw = []
        for width in args.row_widths:
            local = torch.arange(width, dtype=torch.int64) + 1000 * rank
            output = torch.empty(size * width, dtype=local.dtype)
            expected = torch.cat(
                [torch.arange(width, dtype=local.dtype) + 1000 * r for r in range(size)]
            )
            methods = [
                ("gather_broadcast", baseline),
                ("recursive_doubling", candidate),
            ]
            times = {k: [] for k, _ in methods}
            for i in range(args.warmup + args.iterations):
                order = list(methods)
                random.Random(args.seed + i).shuffle(order)
                for name, fn in order:
                    dist.barrier()
                    output.fill_(-987654)
                    start = time.perf_counter_ns()
                    fn(output, local, group)
                    elapsed = (time.perf_counter_ns() - start) / 1000
                    torch.testing.assert_close(output, expected, rtol=0, atol=0)
                    if i >= args.warmup:
                        times[name].append(elapsed)
            records = [None] * size if rank == 0 else None
            dist.gather_object(times, records, dst=0)
            if rank == 0:
                stats = {}
                for name, _ in methods:
                    vals = sorted(
                        max(r[name][i] for r in records) for i in range(args.iterations)
                    )
                    stats[name] = {
                        "n": len(vals),
                        "p50_us": statistics.median(vals),
                        "p95_us": vals[int(0.95 * (len(vals) - 1))],
                    }
                summaries.append(
                    {
                        "ranks": size,
                        "row_bytes": width * 8,
                        "output_bytes": size * width * 8,
                        "fast_path": size > 2
                        and size & (size - 1) == 0
                        and size * width * 8 <= 4096,
                        "results": stats,
                    }
                )
                raw.append({"row_width": width, "rank_times_us": records})
        if rank == 0:
            print("BENCH_RESULT " + json.dumps(summaries), flush=True)
            if args.output_dir:
                args.output_dir.mkdir(parents=True, exist_ok=True)
                (args.output_dir / f"world-{size}.json").write_text(
                    json.dumps(
                        {
                            "torch": torch.__version__,
                            "warmup": args.warmup,
                            "iterations": args.iterations,
                            "seed": args.seed,
                            "summary": summaries,
                            "raw": raw,
                        },
                        indent=2,
                    )
                )
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--world-sizes", nargs="+", type=int, default=[2, 4, 8])
    parser.add_argument("--row-widths", nargs="+", type=int, default=[7, 16, 64])
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if args.warmup < 0 or args.iterations < 1 or min(args.row_widths) < 1:
        parser.error("Require nonnegative warmup and positive iterations/row widths")
    if "RANK" in os.environ:
        worker(int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"]), None, args)
    else:
        for size in args.world_sizes:
            if size < 1:
                parser.error("World sizes must be positive")
            with tempfile.TemporaryDirectory() as tmp:
                mp.start_processes(
                    worker,
                    args=(size, tmp + "/store", args),
                    nprocs=size,
                    start_method="fork",
                    join=True,
                )
