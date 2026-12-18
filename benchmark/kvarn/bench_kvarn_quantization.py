# SPDX-License-Identifier: Apache-2.0
"""Measure layer-local KVarN page commits, excluding attention and rotation.

python benchmark/kvarn/bench_kvarn_quantization.py --group-size 64 128 --v-bits 2 4

Prefill completes N pages of one request. Decode completes one page per
request for N requests. GB/s counts packed payload and scale bytes written
across all layers. It excludes reads and is not a DRAM bandwidth estimate.
"""

import argparse
import itertools
import json

import torch
import triton

from sglang.kernels.ops.attention.kvarn import commit_pages
from sglang.srt.mem_cache.kvarn_pool import KVarNLayout, KVarNPool


def measure(args, g, blocks, dim, bits, mode):
    decode = mode == "decode"
    shuffle = args.shuffle
    layers, h = args.layers, args.kv_heads
    bs = blocks if decode else 1
    rows = bs if decode else blocks * g
    cfg = KVarNLayout(layers, h, h, dim, bs, rows, bits, group=g)
    pool = KVarNPool(
        2 * g * blocks,
        g,
        torch.float16,
        layers,
        "cuda",
        layout=cfg,
        head_num=h,
        head_dim=dim,
    )
    x, y = torch.randn(2, layers * rows, h, dim, device="cuda", dtype=torch.float16)
    bufs = pool.keys + pool.values
    for t in bufs:
        t.zero_()
    for tail in (pool.keys[-1], pool.values[-1]):
        tail.normal_()
    req = torch.arange(1, bs + 1, dtype=torch.int32, device="cuda")
    pages = (
        torch.randperm(2 * blocks, device="cuda")[:blocks]
        if shuffle
        else torch.arange(blocks, device="cuda")
    ) + 1
    seq = torch.full_like(req, 2 * g if decode else rows + g)
    loc = (
        pages * g + g - 1
        if decode
        else (pages[:, None] * g + torch.arange(g, device="cuda")).flatten()
    )
    starts = None if decode else torch.zeros_like(seq)
    ext = None if decode else seq - g
    plan = [
        (
            x[i * rows : (i + 1) * rows],
            y[i * rows : (i + 1) * rows],
            tuple(t[i] for t in pool.keys),
            tuple(t[i] for t in pool.values),
            req,
            seq,
            starts,
            ext,
            loc,
            rows,
            pool.sink_directory[i],
        )
        for i in range(layers)
    ]

    def launch():
        for inputs in plan:
            commit_pages(*inputs)

    ms = triton.testing.do_bench(
        launch, warmup=args.warmup, rep=args.rep, return_mode="median"
    )
    return {
        "mode": mode,
        "group_size": g,
        "pages": blocks,
        "head_dim": dim,
        "v_bits": bits,
        "layers": layers,
        "kv_heads": h,
        "shuffle": shuffle,
        "median_us": ms * 1000,
        "packed_write_GB_s": cfg.page_bytes * blocks / (ms * 1e6),
    }


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--group-size", type=int, nargs="+", choices=[64, 128], default=[64, 128]
    )
    parser.add_argument("--pages", type=int, nargs="+", default=[1, 4, 16])
    parser.add_argument(
        "--head-dim", type=int, nargs="+", choices=[64, 128, 256], default=[128]
    )
    parser.add_argument("--v-bits", type=int, nargs="+", choices=[2, 4], default=[4])
    parser.add_argument(
        "--mode",
        nargs="+",
        choices=["prefill", "decode"],
        default=["prefill", "decode"],
    )
    parser.add_argument("--layers", type=int, default=1)
    parser.add_argument("--kv-heads", type=int, default=2)
    parser.add_argument(
        "--shuffle", action="store_true", help="Use noncontiguous physical pages"
    )
    parser.add_argument("--warmup", type=int, default=25, help="Warmup duration in ms")
    parser.add_argument(
        "--rep", type=int, default=100, help="Measurement duration in ms"
    )
    args = parser.parse_args()
    if min(*args.pages, args.layers, args.kv_heads, args.rep) < 1 or args.warmup < 0:
        parser.error(
            "Page counts, layer counts, head counts and rep must be positive, warmup nonnegative"
        )
    torch.manual_seed(137)
    for case in itertools.product(
        args.group_size, args.pages, args.head_dim, args.v_bits, args.mode
    ):
        print(json.dumps(measure(args, *case)), flush=True)


if __name__ == "__main__":
    main()
