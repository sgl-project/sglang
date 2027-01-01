"""Compare the two gfx950 sparse MLA prefill schedules on synthetic top-2048 indices."""

import argparse
import random
from functools import partial
from statistics import median

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils.compile.parallel import parallel_compile
from sglang.kernels.ops.attention.dsa.sparse_mla_prefill_gfx950 import _jit_module


def _indices(tokens, pool, pattern, gen):
    rows = torch.arange(tokens, device="cuda", dtype=torch.int32)[:, None]
    lanes = torch.arange(2048, device="cuda", dtype=torch.int32)[None, :]
    if pattern == "mixed":
        # Groups of 32 queries share 3/4 of their keys; the rest are recent.
        prefix = pool - tokens - 2048
        shared = torch.stack(
            [
                torch.randperm(prefix, device="cuda", generator=gen)[:1536].int()
                for _ in range((tokens + 31) // 32)
            ]
        )
        idx = torch.cat((shared[rows[:, 0] // 32], prefix + rows + lanes[:, 1536:]), 1)
        idx = idx[:, torch.randperm(2048, device="cuda", generator=gen)]
        pages = torch.randperm(pool // 64, device="cuda", generator=gen).int()
        idx = pages[idx // 64] * 64 + idx % 64
    else:
        # An odd stride over a power-of-two pool gives distinct keys per query.
        rand = partial(torch.randint, device="cuda", dtype=torch.int32, generator=gen)
        stride = 2 * rand(pool // 2, (tokens, 1)) + 1
        idx = (rand(pool, (tokens, 1)) + stride * lanes) & (pool - 1)
    idx[0] = -1
    idx[1, 1:] = -1
    idx[2::19, 3::13] = -1
    idx[3::19, 1024:] = -1
    return idx.contiguous()


def _inputs(tokens, pool, pattern, seed):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    randn = partial(torch.randn, device="cuda", generator=gen)
    qn = randn(12, tokens, 512, dtype=torch.bfloat16).transpose(0, 1)
    qr = randn(12, tokens, 64, dtype=torch.bfloat16).transpose(0, 1)
    kv = torch.empty(pool, 656, device="cuda", dtype=torch.uint8)
    kv[:, :512] = (
        randn(pool, 512, dtype=torch.bfloat16).to(torch.float8_e4m3fn).view(torch.uint8)
    )
    kv[:, 512:528] = (randn(pool, 4).abs() * 0.5 + 0.5).view(torch.uint8)
    kv[:, 528:] = randn(pool, 64, dtype=torch.bfloat16).view(torch.uint8)
    idx = _indices(tokens, pool, pattern, gen)
    out = torch.empty(tokens, 12, 512, device="cuda", dtype=torch.bfloat16)
    lse = torch.empty(tokens, 12, device="cuda", dtype=torch.float32)
    return qn, qr, kv, idx, out, lse


def _benchmark(runs, args, flush, rounds, seed):
    out, lse = args[-2:]
    baseline, candidate = runs
    baseline(*args, 1 / 24)
    ref_out, ref_lse = out.clone(), lse.clone()
    out.fill_(float("nan"))
    lse.fill_(float("nan"))
    candidate(*args, 1 / 24)
    assert torch.equal(out.view(torch.int16), ref_out.view(torch.int16))
    assert torch.equal(lse.view(torch.int32), ref_lse.view(torch.int32))

    timed_args = (*args[:-1], None, 1 / 24)
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    rng = random.Random(seed)
    for mode in ("hot", "cold"):
        samples = [[], []]
        for _ in range(rounds):
            for arm in rng.sample(range(2), 2):
                run = runs[arm]
                if mode == "cold":
                    flush.add_(1)  # 512 MiB eviction sweep, outside the timed interval
                    launches = 1
                else:
                    run(*timed_args)  # same inputs primed; not a cold-cache timing
                    launches = 2
                start.record()
                for _ in range(launches):
                    run(*timed_args)
                end.record()
                end.synchronize()
                samples[arm].append(start.elapsed_time(end) * 1000 / launches)
        a, b = map(median, samples)
        print(f"{out.size(0):6} {mode:4} {a:9.1f} {b:9.1f} {100 * (b / a - 1):+7.2f}%")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tokens", type=int, nargs="+", default=[1024, 4096, 8192, 16384]
    )
    parser.add_argument("--pool-rows", type=int, default=1048576)
    parser.add_argument("--pattern", choices=("mixed", "scattered"), default="mixed")
    parser.add_argument("--rounds", type=int, default=13)
    parser.add_argument("--seed", type=int, default=731)
    args = parser.parse_args()
    pool = args.pool_rows
    if min(args.tokens) < 1024 or args.rounds < 1:
        parser.error(
            "single-tile dispatch needs at least 1024 tokens; use at least one round"
        )
    if pool % 64 or pool <= max(args.tokens) + 4096 or pool * 656 > 2**31 - 1:
        parser.error(
            "KV pool must be page-aligned, fit 31-bit offsets, and leave room for the prefix"
        )
    if args.pattern == "scattered" and pool & (pool - 1):
        parser.error("scattered indices need a power-of-two pool")
    hip = current_arch().hip
    if hip is None or hip.gcn_arch != "gfx950":
        parser.error("this benchmark requires gfx950")

    modules = parallel_compile(partial(_jit_module, flag) for flag in (False, True))
    runs = [m.run for m in modules]
    flush = torch.zeros(512 * 1024**2 // 4, dtype=torch.int32, device="cuda")
    print("tokens mode   base_us single_us latency_delta")
    for tokens in args.tokens:
        seed = args.seed + tokens
        inputs = _inputs(tokens, pool, args.pattern, seed)
        _benchmark(runs, inputs, flush, args.rounds, seed)


if __name__ == "__main__":
    main()
