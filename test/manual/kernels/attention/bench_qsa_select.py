"""QSA prefill block selection on gfx95: scoring and topk_v2 against the fused kernel.

Every arm calls ``QSAIndexer.select_prefill_tokens`` on the same inputs. The "main" arm
keeps the fused path off: it scores into fp32 logits, chunked as the indexer chunks them,
and selects with topk_v2. The "fused" arm takes the fused path at every row count (by
default it serves selections of at least ``_FUSED_TOPK_MIN_ROWS`` rows). "main_repeat" is
the main arm again, an A/A control. Each input is one request of Gaussian, rms-normed Q
and K at the serving geometry (4 index heads, head_dim 128, compress ratio 4).

Timing is one call of the whole function (all row chunks: one layer): a 512 MB write
before every timed call (cold L2), CUDA events around the call, the arms interleaved with
the starting arm rotating every rep. The profiler names the kernels of one call per arm;
each arm must launch its own selection kernel and not the other's, else the script exits 1.

  python bench_qsa_select.py [--reps 31] [--cases served,no_prefix] [--out result.json]
"""

import argparse
import json
import statistics
import sys
import time
from types import SimpleNamespace

import torch

from sglang.srt.layers.attention.qsa import qsa_indexer
from sglang.srt.layers.attention.qsa.mqa import HAS_TILELANG
from sglang.srt.layers.attention.qsa.qsa_indexer import QSAIndexer
from sglang.srt.utils import is_gfx95_supported

HEAD_DIM = 128
NUM_Q_HEADS = 4
RATIO = 4
BLOCK_TOPK = 512
TOKEN_TOPK = 2048
FLUSH_BYTES = 512 << 20

# name -> (new query rows, cached prefix tokens) of the one request
CASES = {
    "served": (16384, 83968),
    "no_prefix": (16384, 0),
    "chunk4096_on_96256": (4096, 96256),
    "chunk8192_on_92160": (8192, 92160),
    "odd_width": (16384, 83973),  # 25,089 compressed keys: not a multiple of 4
}
# arm -> the kernel (a name fragment) one call must launch, and the one it must not
FUSED = "qsa_prefill_fused_topk"
TOPK_V2 = "topk_ragged_kernel"
EXPECTED_KERNELS = {
    "main": (TOPK_V2, FUSED),
    "main_repeat": (TOPK_V2, FUSED),
    "fused": (FUSED, TOPK_V2),
}
ARMS = list(EXPECTED_KERNELS)

_flush_buffer = None


def flush_l2():
    global _flush_buffer
    if _flush_buffer is None:
        _flush_buffer = torch.empty(
            FLUSH_BYTES // 4, dtype=torch.float32, device="cuda"
        )
    _flush_buffer.fill_(1.0)


def rms_normed(x, generator):
    weight = 1.0 + 0.1 * torch.randn(x.shape[-1], generator=generator, device=x.device)
    return (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * weight).bfloat16()


def make_case(rows, prefix, seed=11):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    seq_len = prefix + rows
    keys = seq_len // RATIO
    positions = torch.arange(prefix, seq_len, device="cuda")
    return SimpleNamespace(
        q=rms_normed(
            torch.randn(rows, NUM_Q_HEADS, HEAD_DIM, generator=gen, device="cuda"), gen
        ),
        k=rms_normed(torch.randn(keys, 1, HEAD_DIM, generator=gen, device="cuda"), gen),
        starts=torch.zeros(rows, dtype=torch.int32, device="cuda"),
        ends=torch.clamp((positions + 1) // RATIO, max=keys).int(),
        positions=positions,
        seq_lens=torch.full((rows,), seq_len, dtype=torch.int32, device="cuda"),
        max_row_keys=keys,
    )


def use_arm(arm):
    qsa_indexer._FUSED_TOPK_MIN_ROWS = 0 if arm == "fused" else 1 << 62


def select(case):
    indexer = SimpleNamespace(
        token_topk=TOKEN_TOPK, compress_ratio=RATIO, block_topk=BLOCK_TOPK
    )
    return QSAIndexer.select_prefill_tokens(
        indexer,
        case.q,
        case.k,
        case.starts,
        case.ends,
        case.positions,
        case.seq_lens,
        max_row_keys=case.max_row_keys,
    )


def time_arms(case, reps, warmup=3):
    """Per arm: GPU time of select(case) in us (rep order) and the host time to issue it."""
    for _ in range(warmup):
        for arm in ARMS:
            use_arm(arm)
            flush_l2()
            select(case)
    torch.cuda.synchronize()
    events = {arm: [] for arm in ARMS}
    host = {arm: [] for arm in ARMS}
    for rep in range(reps):
        shift = rep % len(ARMS)
        for arm in ARMS[shift:] + ARMS[:shift]:
            use_arm(arm)
            flush_l2()
            start, end = (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            t0 = time.perf_counter()
            start.record()
            select(case)
            end.record()
            host[arm].append((time.perf_counter() - t0) * 1e6)
            events[arm].append((start, end))
    torch.cuda.synchronize()
    us = {arm: [s.elapsed_time(e) * 1000.0 for s, e in events[arm]] for arm in ARMS}
    return us, host


def kernel_names(case):
    """The device kernels one select(case) launches, by name, with their counts."""
    torch.cuda.synchronize()
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CUDA]
    ) as prof:
        select(case)
        torch.cuda.synchronize()
    names = {}
    for event in prof.events():
        if event.device_type == torch.autograd.DeviceType.CUDA:
            names[event.name] = names.get(event.name, 0) + 1
    return names


def check_kernels(arm, names):
    must, must_not = EXPECTED_KERNELS[arm]
    return any(must in n for n in names) and not any(must_not in n for n in names)


def summarize(samples):
    ordered = sorted(samples)
    n = len(ordered)
    return {
        "median": statistics.median(ordered),
        "p10": ordered[n // 10],
        "p90": ordered[(9 * n) // 10],
    }


def paired_ratio(numerator, denominator):
    return summarize([a / b for a, b in zip(numerator, denominator, strict=True)])


def differing_rows(case):
    """Rows whose selected token sets differ between the main and the fused arm: at a tie
    at the k-th score, or where the division by sqrt(head_dim), which only the main arm
    does, rounded two scores there to one value."""
    use_arm("main")
    a = select(case).sort(dim=1).values
    use_arm("fused")
    b = select(case).sort(dim=1).values
    return int((a != b).any(dim=1).sum())


def run_case(name, reps):
    rows, prefix = CASES[name]
    case = make_case(rows, prefix)
    us, host = time_arms(case, reps)
    kernels = {}
    for arm in ARMS:
        use_arm(arm)
        kernels[arm] = kernel_names(case)
    return {
        "rows": rows,
        "prefix": prefix,
        "max_row_keys": case.max_row_keys,
        "layer_us": {arm: summarize(us[arm]) for arm in ARMS},
        "host_us_median": {arm: statistics.median(host[arm]) for arm in ARMS},
        "fused_over_main": paired_ratio(us["fused"], us["main"]),
        "aa_repeat_over_main": paired_ratio(us["main_repeat"], us["main"]),
        "rows_with_different_token_sets": differing_rows(case),
        "kernels": kernels,
        "kernels_ok": {arm: check_kernels(arm, kernels[arm]) for arm in ARMS},
    }


def print_case(name, result):
    print(
        f"{name}: {result['rows']} rows on a {result['prefix']} prefix, "
        f"{result['max_row_keys']} keys"
    )
    for arm in ARMS:
        s = result["layer_us"][arm]
        print(
            f"  {arm:11s} {s['median']:9.1f} us  (p10-p90 {s['p10']:.1f}-{s['p90']:.1f})"
        )
    for label, key in (
        ("fused / main", "fused_over_main"),
        ("main / main (A/A)", "aa_repeat_over_main"),
    ):
        r = result[key]
        print(
            f"  {label:19s} {r['median']:.4f}  (p10-p90 {r['p10']:.4f}-{r['p90']:.4f})"
        )
    print(
        "  rows with different token sets (main, fused): "
        f"{result['rows_with_different_token_sets']}"
    )
    for arm, ok in result["kernels_ok"].items():
        print(f"  kernels {arm}: {'ok' if ok else sorted(result['kernels'][arm])}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--reps", type=int, default=31)
    parser.add_argument("--cases", default=",".join(CASES))
    parser.add_argument("--out", default=None, help="write the results as JSON")
    args = parser.parse_args()
    if not (is_gfx95_supported() and HAS_TILELANG):
        sys.exit("needs a gfx95 GPU and TileLang")

    results = {}
    for name in args.cases.split(","):
        results[name] = run_case(name, args.reps)
        print_case(name, results[name])
    if args.out:
        with open(args.out, "w") as f:
            json.dump(results, f, indent=1, sort_keys=True)
    failed = [
        f"{case}/{arm}"
        for case, result in results.items()
        for arm, ok in result["kernels_ok"].items()
        if not ok
    ]
    if failed:
        sys.exit(f"wrong selection kernels: {failed}")


if __name__ == "__main__":
    main()
