"""Inkling2's global-layer split-KV decode on gfx950: the Triton partials against
each HIP entry point, and the entry point the launch rule picks, per call.

Shape: Inkling-2-Small per rank at TP8 (6 query heads, 1 KV head, head dim 128, bias
extent 1,024) on the global layers' launch (GLOBAL_* settings, plan_splits). Each
request's key count is uniform in a range (``2k``, ``mixed``, ``128k``), or ``long``:
one request of 652,000 keys among ``mixed`` ones. Each timed call reads its own K/V
slots, ``--rotate-mb`` of them in all (the MI355X Infinity Cache holds 256 MB), so the
keys come from HBM as they do between layers.

Times are CUDA-graph replays divided by the calls in them, partials and combine
together. ``rule`` is the entry point partials_kernel picks; ``x`` is the Triton time
over that entry point's. ``peak`` is the K and V bytes read per call over the time, in
percent of ``--hbm-tbps``.
"""

from __future__ import annotations

import argparse
import functools
import itertools
import random

import torch

from sglang.kernels.ops.attention.inkling2_decode_split_gfx950 import (
    KERNELS,
    partials_kernel,
    supports,
)
from sglang.kernels.ops.attention.inkling2_decode_split_hip import (
    GLOBAL_BLOCK_N,
    GLOBAL_NUM_STAGES,
    GLOBAL_WAVES_PER_EU,
    plan_splits,
    split_decode_attention,
)
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(
    est_time=300,
    stage="base-a-jit-kernel-benchmark",
    runner_config="amd",
    disabled="manual microbenchmark",
)

HEADS, KV_HEADS, HEAD_DIM, EXTENT = 6, 1, 128, 1024
RANGES = {"2k": (1640, 2560), "mixed": (820, 9216), "128k": (102400, 129024)}
LONG_REQUEST_KEYS = 652_000
MAX_ROTATIONS = 1024
# arm: the entry point, None for the Triton partials
ARMS = {"triton": None, **{name.rsplit("_", 1)[1]: name for name in KERNELS}}


def _graph_time_us(fn, launches: int, iters: int) -> float:
    fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn()
    for _ in range(3):
        graph.replay()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        graph.replay()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) * 1e3 / iters / launches


def _key_counts(workload: str, bs: int, rng: random.Random) -> list[int]:
    low, high = RANGES["mixed" if workload == "long" else workload]
    lens = [rng.randint(low, high) for _ in range(bs)]
    if workload == "long":
        lens[0] = LONG_REQUEST_KEYS
    return lens


def _peak_share(step_bytes: int, us: float, hbm_tbps: float) -> float:
    return 100 * step_bytes / (us * 1e-6) / (hbm_tbps * 1e12)


def bench(workload: str, bs: int, args: argparse.Namespace, rng: random.Random):
    dev = "cuda"
    lens = _key_counts(workload, bs, rng)
    total = sum(lens)
    step_bytes = total * KV_HEADS * HEAD_DIM * 2 * 2  # K and V, bf16
    rotations = min(MAX_ROTATIONS, -(-args.rotate_mb * 2**20 // step_bytes))
    k_buf = torch.randn(
        rotations * total, KV_HEADS, HEAD_DIM, device=dev, dtype=torch.bfloat16
    )
    v_buf = torch.randn_like(k_buf)
    kv_indptr = torch.tensor(
        [0, *itertools.accumulate(lens)], device=dev, dtype=torch.int32
    )
    # one scattered slot list per rotation, each over its own slice of the pool
    kv_indices = [
        torch.randperm(total, device=dev) + i * total for i in range(rotations)
    ]
    q = torch.randn(bs, HEADS, HEAD_DIM, device=dev, dtype=torch.bfloat16) * 2
    bias = torch.randn(bs, HEADS, EXTENT, device=dev, dtype=torch.bfloat16)
    gate = torch.randn(bs, HEADS * HEAD_DIM, device=dev, dtype=torch.bfloat16)
    sinks = torch.randn(bs, HEADS, device=dev, dtype=torch.bfloat16)
    o = torch.empty_like(q)
    num_cus = torch.cuda.get_device_properties(0).multi_processor_count
    num_splits = plan_splits(
        is_window=False,
        batch=bs,
        kv_heads=KV_HEADS,
        extent=EXTENT,
        num_cus=num_cus,
    )
    rule = partials_kernel(num_programs=num_splits * KV_HEADS * bs, num_cus=num_cus)
    # the HIP arms must run HIP, not fall back to Triton
    assert supports(q, k_buf, v_buf, kv_indptr, kv_indices[0], bias)

    def run(hip_partials):
        for indices in kv_indices:
            split_decode_attention(
                q=q,
                k_buf=k_buf,
                v_buf=v_buf,
                o=o,
                kv_indptr=kv_indptr,
                kv_indices=indices,
                rel_bias=bias,
                gate=gate,
                sinks=sinks,
                sm_scale=HEAD_DIM**-0.5,
                num_splits=num_splits,
                num_stages=GLOBAL_NUM_STAGES,
                block_n=GLOBAL_BLOCK_N,
                waves_per_eu=GLOBAL_WAVES_PER_EU,
                hip_partials=hip_partials,
            )

    us = {
        arm: _graph_time_us(functools.partial(run, name), rotations, args.iters)
        for arm, name in ARMS.items()
    }
    return us, rule.rsplit("_", 1)[1], num_splits, step_bytes


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batches", default="1,2,3,4,8,12,16,32,64,128")
    parser.add_argument("--workloads", default="2k,mixed,128k,long")
    parser.add_argument("--rotate-mb", type=int, default=1024)
    parser.add_argument("--iters", type=int, default=5)
    parser.add_argument("--hbm-tbps", type=float, default=8.0)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    rng = random.Random(args.seed)
    print(f"hbm_tbps={args.hbm_tbps} rotate_mb={args.rotate_mb} iters={args.iters}")
    cols = ["workload", "bs", "splits", "KV MB", *ARMS, "rule", "x"]
    cols += ["triton peak %", "rule peak %"]
    print("| " + " | ".join(cols) + " |")
    print("|---" * len(cols) + "|")
    for workload in args.workloads.split(","):
        for bs in map(int, args.batches.split(",")):
            us, rule, splits, step_bytes = bench(workload, bs, args, rng)
            cells = " | ".join(f"{us[arm]:.1f}" for arm in ARMS)
            share = functools.partial(_peak_share, step_bytes, hbm_tbps=args.hbm_tbps)
            print(
                f"| {workload} | {bs} | {splits} | {step_bytes / 2**20:.0f} | "
                f"{cells} | {rule} | {us['triton'] / us[rule]:.3f} | "
                f"{share(us['triton']):.0f} | {share(us[rule]):.0f} |",
                flush=True,
            )
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
