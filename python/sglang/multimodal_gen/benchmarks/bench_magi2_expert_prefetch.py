# SPDX-License-Identifier: Apache-2.0
"""Synthetic benchmark for MAGI-2 ExpertPrefetch.

Exercises ExpertPrefetch.run()/acquire_experts() with fake CPU-backed expert
tensors (no 480B model, no SSD). Measures transfer bytes, upload count,
upload wall time, acquire wait time, and peak VRAM across N denoising steps.
"""
from __future__ import annotations

import argparse
import time

import torch
from sglang.multimodal_gen.runtime.models.dits.magi2_moe import (
    ExpertPrefetch,
    acquire_experts,
)


class FakeExpert:
    """Mimics a CPU-backed quantized expert with a .host tuple of tensors."""

    def __init__(self, tensors):
        self.host = tuple(tensors)


def make_experts(num_experts, head_dim, intermediate, dtype=torch.bfloat16):
    experts = []
    for _ in range(num_experts):
        w13 = torch.randn(num_experts, 2 * intermediate, head_dim, dtype=dtype)
        w2 = torch.randn(num_experts, head_dim, intermediate, dtype=dtype)
        w13 = w13.pin_memory()
        w2 = w2.pin_memory()
        experts.append(FakeExpert((w13, w2)))
    return experts


def run_step(prefetch, device):
    with prefetch.run(device):
        for expert in prefetch.experts:
            packed, submit, take_head = acquire_experts(expert)
            if take_head is not None:
                for h in range(prefetch.heads):
                    slot = take_head(h)
                    t = slot[0] if isinstance(slot, tuple) else slot
                    _ = t.sum()
            elif packed is not None:
                if submit is not None:
                    submit(packed)
                t = packed[0] if isinstance(packed, tuple) else packed
                _ = t.sum()
        torch.cuda.synchronize(device)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-experts", type=int, default=4)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--head-dim", type=int, default=512)
    parser.add_argument("--intermediate", type=int, default=2048)
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--budget", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda:0")
    torch.cuda.reset_peak_memory_stats(device)

    experts = make_experts(args.num_experts, args.head_dim, args.intermediate)
    prefetch = ExpertPrefetch(
        experts,
        expert_files=None,
        heads=max(1, args.num_heads),
        resident_budget_bytes=args.budget,
    )

    # Warmup.
    run_step(prefetch, device)
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)

    t0 = time.perf_counter()
    for step in range(args.steps):
        run_step(prefetch, device)
    total_time = time.perf_counter() - t0
    peak_vram = torch.cuda.max_memory_allocated(device)

    print("=== ExpertPrefetch Synthetic Benchmark ===")
    print("experts=%d heads=%d head_dim=%d intermediate=%d steps=%d budget=%d" % (
        args.num_experts, args.num_heads, args.head_dim, args.intermediate,
        args.steps, args.budget))
    print("total_time=%.3fs  per_step=%.3fs" % (total_time, total_time / args.steps))
    print("peak_vram=%.3f GiB" % (peak_vram / (1024 ** 3)))
    if prefetch._metrics_enabled:
        m = prefetch._metrics
        print("metrics: steps=%d considered=%d uploaded=%d resident_skip=%d "
              "bytes=%d upload_wall=%.3fs acquire_wait=%.3fs" % (
                  m["steps"], m["units_considered"], m["units_uploaded"],
                  m["units_resident_skip"], m["bytes_uploaded"],
                  m["upload_wall_s"], m["acquire_wait_s"]))


if __name__ == "__main__":
    main()
