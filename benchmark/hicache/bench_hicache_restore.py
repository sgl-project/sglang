"""Compare eager HiCache H2D restore latency and device kernel counts.

Run on an idle GPU with CPU and memory bound to its NUMA node. Each case
validates every device KV byte before measuring the real L2 submission path.
"""

from __future__ import annotations

import argparse
import gc
import json
import statistics
import time
from collections import Counter
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
from unittest.mock import patch

import torch
from torch.profiler import ProfilerActivity, profile

from sglang.srt.mem_cache.l2_transfer import L2Transfer, L2TransferEngine
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
from sglang.srt.mem_cache.pool_host.mha import MHATokenToKVPoolHost


@dataclass(frozen=True)
class RestoreProfile:
    """Per-rank MHA geometry, without model weights."""

    name: str
    num_layers: int
    head_num: int
    layout: str
    page_size: int
    head_dim: int = 128


PROFILES = (
    RestoreProfile("36_layers_8_heads_page_first", 36, 8, "page_first", 64),
    RestoreProfile("36_layers_4_heads_layer_first", 36, 4, "layer_first", 1),
    RestoreProfile("80_layers_1_head_page_first", 80, 1, "page_first", 64),
)
CONTROL = RestoreProfile("1_layer_8_heads_page_first", 1, 8, "page_first", 64)


def _indices(capacity, tokens, page_size, generator):
    pages = torch.randperm(capacity // page_size, generator=generator)
    return (
        (pages[: tokens // page_size, None] * page_size + torch.arange(page_size))
        .flatten()
        .cuda()
    )


def _verify(submit, buffers, indices, expected):
    for buf in buffers:
        buf.fill_(-7)
    submit().finish_event.synchronize()
    for buf, saved in zip(buffers, expected):
        want = torch.full_like(buf, -7)
        want[indices] = saved
        if not torch.equal(buf.view(torch.uint8), want.view(torch.uint8)):
            raise AssertionError("Restore changed KV bytes or untouched slots")


def _latency(submit, warmup, iters):
    for _ in range(warmup):
        submit().finish_event.synchronize()
    cpu_us, gpu_us = [], []
    for _ in range(iters):
        torch.cuda.synchronize()
        start = time.perf_counter()
        completion = submit()
        cpu_us.append((time.perf_counter() - start) * 1e6)
        completion.finish_event.synchronize()
        if not completion.timing_enabled:
            raise RuntimeError("CUDA timing events are required")
        gpu_us.append(
            completion.start_event.elapsed_time(completion.finish_event) * 1000
        )
    return {"cpu_submit_us": cpu_us, "gpu_completion_us": gpu_us}


def _op_counts(submit, warmup, iters):
    for _ in range(warmup):
        submit().finish_event.synchronize()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for _ in range(iters):
            submit().finish_event.synchronize()
    # Device events include DMA operations, which are not kernel launches.
    kernels = Counter(
        event.name
        for event in prof.events()
        if event.device_type == torch.autograd.DeviceType.CUDA
        and not event.name.startswith(("Memcpy", "Memset"))
    )
    hicache_count = sum(n for name, n in kernels.items() if "hicache" in name.lower())
    return {
        "hicache_kernels_per_restore": hicache_count / iters,
        "total_kernels_per_restore": sum(kernels.values()) / iters,
        "kernel_counts": dict(kernels),
    }


def _run_profile(config, args):
    capacity = (
        (max(args.tokens) * 2 + config.page_size - 1) // config.page_size
    ) * config.page_size
    pool = MHATokenToKVPool(
        size=capacity,
        page_size=config.page_size,
        dtype=torch.bfloat16,
        head_num=config.head_num,
        head_dim=config.head_dim,
        layer_num=config.num_layers,
        device="cuda",
        enable_memory_saver=False,
    )
    host = MHATokenToKVPoolHost(
        buffer_info=pool.get_device_pool_infos()[0].buffer_info,
        device_capacity_tokens=capacity,
        start_layer=pool.start_layer,
        end_layer=pool.end_layer,
        host_to_device_ratio=1.0,
        host_size=0,
        host_token_capacity=capacity,
        page_size=config.page_size,
        layout=config.layout,
        pin_memory=True,
        device="cpu",
        allocator_type="default",
        write_back_staging=pool.hicache_write_back_staging,
    )
    engine = L2TransferEngine("kernel")
    buffers = (*pool.k_buffer, *pool.v_buffer)
    generator = torch.Generator().manual_seed(42)
    eligible = host.can_load_to_device_all_layer("kernel")
    print(
        f"layers={config.num_layers}, kv_heads={config.head_num}, "
        f"layout={config.layout}, page_size={config.page_size}: "
        f"all-layer eligible={eligible}",
        flush=True,
    )
    if not eligible:
        print(
            "The after path retains per-layer dispatch (pool/backend/TMA guard).",
            flush=True,
        )
    rows = []
    try:
        for tokens in args.tokens[:1] if args.op_counts else args.tokens:
            host_indices = _indices(capacity, tokens, config.page_size, generator)
            device_indices = _indices(capacity, tokens, config.page_size, generator)
            for buf in buffers:
                buf.normal_()
            expected = [buf[device_indices].clone() for buf in buffers]
            transfer = L2Transfer(host, pool, host_indices, device_indices)
            backup = transfer._replace(
                host_indices=host_indices.cpu()
                if host.can_use_write_back_jit
                else host_indices
            )
            engine.submit_device_to_host([backup]).finish_event.synchronize()

            def submit():
                return engine.submit_host_to_device(
                    [transfer], transfer_layer_id_max=config.num_layers
                )

            row = {
                "profile": asdict(config),
                "tokens": tokens,
                "all_layer_eligible": eligible,
                "bytes": tokens
                * config.num_layers
                * config.head_num
                * config.head_dim
                * 2
                * 2,
                "warmup": args.warmup,
                "iters": args.iters,
            }

            def _disable_all_layer(_io_backend: str) -> bool:
                return False

            for variant in ("before", "after"):
                context = (
                    patch.object(
                        host, "can_load_to_device_all_layer", new=_disable_all_layer
                    )
                    if variant == "before"
                    else nullcontext()
                )
                with context:
                    _verify(submit, buffers, device_indices, expected)
                    measure = _op_counts if args.op_counts else _latency
                    row[variant] = measure(submit, args.warmup, args.iters)
                    row[variant]["byte_exact"] = True
            if args.op_counts:
                assert row["before"]["hicache_kernels_per_restore"] == config.num_layers
                assert row["after"]["hicache_kernels_per_restore"] == (
                    1 if eligible else config.num_layers
                )
            rows.append(row)
            del expected
    finally:
        torch.cuda.synchronize()
        host.destroy()
    return rows


def _print_tables(rows, args):
    if args.op_counts:
        print(
            "\n| Layers | KV Heads | Layout | Page Size | Tokens | "
            "HiCache Kernels Before | HiCache Kernels After | "
            "Total Device Kernels Before | Total Device Kernels After |"
        )
        print("| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |")
        for row in rows:
            cfg = row["profile"]
            b, a = row["before"], row["after"]
            print(
                f"| {cfg['num_layers']} | {cfg['head_num']} | `{cfg['layout']}` | "
                f"{cfg['page_size']} | {row['tokens']} | "
                f"{b['hicache_kernels_per_restore']:g} | "
                f"{a['hicache_kernels_per_restore']:g} | "
                f"{b['total_kernels_per_restore']:g} | "
                f"{a['total_kernels_per_restore']:g} |"
            )
        return
    statistic = statistics.median if args.stat == "median" else min
    for metric, title in (
        ("cpu_submit_us", "CPU submit"),
        ("gpu_completion_us", "GPU completion"),
    ):
        print(f"\n{title} ({args.stat}, microseconds)\n")
        print(
            "| Layers | KV Heads | Layout | Page Size | Tokens | "
            "Before (us) | After (us) | Saved (%) |"
        )
        print("| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |")
        for row in rows:
            cfg = row["profile"]
            before, after = (statistic(row[v][metric]) for v in ("before", "after"))
            print(
                f"| {cfg['num_layers']} | {cfg['head_num']} | `{cfg['layout']}` | "
                f"{cfg['page_size']} | {row['tokens']} | "
                f"{before:.2f} | {after:.2f} | {(before - after) / before * 100:.2f}% |"
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tokens",
        type=int,
        nargs="+",
        default=[64, 256, 1024, 4096, 8192],
        help="Token counts, divisible by each profile's page size",
    )
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--stat", choices=("median", "min"), default="median")
    parser.add_argument(
        "--include-control", action="store_true", help="Include a one-layer control"
    )
    parser.add_argument(
        "--op-counts",
        action="store_true",
        help="Profile CUDA kernel counts at the first token count",
    )
    parser.add_argument(
        "--json-out", type=Path, help="Write raw timings or kernel counts to this file"
    )
    args = parser.parse_args()
    configs = (*PROFILES, CONTROL) if args.include_control else PROFILES
    if (
        args.warmup < 0
        or args.iters <= 0
        or any(t <= 0 or t % c.page_size for t in args.tokens for c in configs)
    ):
        parser.error(
            "Use positive, page-aligned token counts, positive iters, and nonnegative warmup"
        )
    torch.manual_seed(42)
    rows = []
    for config in configs:
        rows.extend(_run_profile(config, args))
        gc.collect()
        torch.cuda.empty_cache()
    _print_tables(rows, args)
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps(
                {
                    "gpu": torch.cuda.get_device_name(),
                    "torch": torch.__version__,
                    "cuda": torch.version.cuda,
                    "stat": args.stat,
                    "rows": rows,
                },
                indent=2,
            )
            + "\n"
        )


if __name__ == "__main__":
    main()
