"""Sorted top-k on Strix Halo: SGLang adapter vs raw 3-stage vs DeepSeek-V4 AOT.

This is the SGLang-context benchmark for the B=1 long-row sorted top-k
shape (L <= 200000, k <= 1024, value-sorted output).  It compares:

  * torch.topk
  * fast_topk_amdgpu.topk(sorted=True)              (SGLang adapter, auto path)
  * jit_kernel.topk_indexer.fast_topk_v3            (raw 3-stage radix)
  * sgl_kernel.deepseek_v4_topk_transform_512       (DSV4 AOT, position-sorted)
  * jit_kernel.topk_indexer.fast_topk_v3(sorted=True)  (native small-k raw)

Every value-sorted provider is checked against torch.topk for set overlap
(>= 99.9%), descending order, and exact raw values.  DSV4 is checked for set
overlap only because its ``sort_output`` orders token positions, not values.

Timing is reported two ways because CUDA-event timing on this WSL/ROCm box is
not trustworthy on its own: a long event burst (200 launches per event pair,
median of 7) and wall-clock around one launch + synchronize (median of 100).
``--cold`` rotates four score buffers (3.2 MB) so the row no longer fits in the
2 MB L2; the default warm mode matches the usual server case where the logits
were just produced.

Usage:
  PYTHONPATH=python python python/sglang/kernels/aot/benchmark/bench_strix_halo_sorted_topk.py
  PYTHONPATH=python python .../bench_strix_halo_sorted_topk.py --cold --dist logits
"""
from __future__ import annotations

import argparse
import os
import statistics
import sys
import time
from pathlib import Path

import torch

_REPO_ROOT = Path(__file__).resolve().parents[5]
if str(_REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "python"))
sys.path.insert(
    0,
    os.environ.get(
        "FLASH_FLOAT_JIT_ROOT",
        os.path.expanduser("~/workspace/Github/flash-float-jit-kernels"),
    ),
)

from jit_kernel.topk_indexer import (  # noqa: E402
    _jit_fast_topk_v3_module,
    can_use_small_k_fb,
    fast_topk_v3,
)
from sglang.kernels.ops import fast_topk_amdgpu  # noqa: E402

try:
    from sgl_kernel import deepseek_v4_topk_transform_512  # noqa: E402
except Exception:  # pragma: no cover - optional dependency
    deepseek_v4_topk_transform_512 = None

PAGE_SIZE = 64


def make_scores(bs, seq_len, dist, device="cuda"):
    g = torch.Generator(device=device).manual_seed(7)
    if dist == "gaussian":
        return torch.randn(bs, seq_len, device=device, generator=g)
    if dist == "logits":  # raw logits, mean 4 / std 8
        return torch.randn(bs, seq_len, device=device, generator=g) * 8.0 + 4.0
    raise ValueError(dist)


def event_burst_ms(fn, iters=200, bursts=7, warmup=20):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    vals = []
    for _ in range(bursts):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iters):
            fn()
        end.record()
        torch.cuda.synchronize()
        vals.append(start.elapsed_time(end) / iters)
    return statistics.median(vals)


def wall_ms(fn, iters=100, warmup=10):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    vals = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        vals.append((time.perf_counter() - t0) * 1e3)
    return statistics.median(vals)


def set_overlap(out, ref):
    return min(
        torch.isin(out[b], ref[b]).float().mean().item() for b in range(out.size(0))
    )


class Providers:
    def __init__(self, score, seq_len, k, dist):
        self.score = score
        self.lengths = torch.full(
            (1,), seq_len, dtype=torch.int32, device=score.device
        )
        self.k = k
        self.k_pad = 512 if k <= 512 else 1024
        self.dist = dist
        self.ref_v, self.ref_i = score.topk(k, dim=1)
        self.ref_pad_v, self.ref_pad_i = score.topk(self.k_pad, dim=1)

        self.out3 = torch.empty((1, self.k_pad), dtype=torch.int32, device="cuda")
        self.out1 = torch.empty((1, self.k_pad), dtype=torch.int32, device="cuda")
        self.val1 = torch.empty((1, self.k_pad), dtype=torch.float32, device="cuda")

        # 3-stage expects the adapter's normalized int(x) key domain.
        hi = score.max(dim=-1, keepdim=True).values
        self.norm = (score - hi + 255.0).clamp_(0.0, 255.0)

        num_pages = (seq_len + PAGE_SIZE - 1) // PAGE_SIZE
        g = torch.Generator(device="cuda").manual_seed(11)
        self.page_table = torch.randperm(
            4 * num_pages, device="cuda", generator=g
        )[:num_pages].int().unsqueeze(0)
        self.page_indices = torch.empty((1, k), dtype=torch.int32, device="cuda")
        self.raw_indices = torch.empty((1, k), dtype=torch.int32, device="cuda")

    def small_k_fb(self):
        fast_topk_v3(
            self.score,
            self.lengths,
            self.k_pad,
            out=self.out1,
            sorted=True,
            values=self.val1,
        )

    def three_stage_raw(self):
        fast_topk_v3(
            self.norm,
            self.lengths,
            self.k_pad,
            out=self.out3,
            sorted=False,
            small_k_fb=False,
        )

    def adapter(self):
        # Auto: native small-k for B=1/width<=200k/k<=1024; explicit
        # 3-stage + torch.sort compatibility fallback otherwise.
        return fast_topk_amdgpu.topk(
            self.score,
            self.k,
            sorted=True,
            indices_type=torch.int64,
            return_value=True,
        )

    def dsv4(self):
        deepseek_v4_topk_transform_512(
            self.score,
            self.lengths,
            self.page_table,
            self.page_indices,
            PAGE_SIZE,
            self.raw_indices,
            False,
        )


def verify(provider, label, out_i, out_v=None):
    if out_i is None:
        return True, "n/a"
    ov = set_overlap(out_i[:, : provider.k], provider.ref_i)
    neg = int((out_i[:, : provider.k] < 0).sum())
    sorted_ok = True
    vals_ok = True
    if out_v is not None:
        sorted_ok = bool(torch.all(out_v[:, 1:] <= out_v[:, :-1]))
        vals_ok = torch.equal(out_v[:, : provider.k], provider.ref_v)
    ok = ov >= 0.999 and neg == 0 and sorted_ok and vals_ok
    return ok, f"ov={ov:.4f} neg={neg} sorted={sorted_ok} vals={vals_ok}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--lens", default="65536,131072,184832,200000")
    ap.add_argument("--ks", default="100,512,1024")
    ap.add_argument("--dist", default="gaussian,logits")
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--bursts", type=int, default=7)
    ap.add_argument("--cold", action="store_true")
    ap.add_argument("--wall", action=argparse.BooleanOptionalAction, default=True,
                    help="also report wall-clock (launch + synchronize) latency")
    args = ap.parse_args()

    lens = [int(x) for x in args.lens.split(",") if x]
    ks = [int(x) for x in args.ks.split(",") if x]
    dists = [x for x in args.dist.split(",") if x]

    _jit_fast_topk_v3_module()
    print(
        f"[bench] torch {torch.__version__} hip={torch.version.hip} "
        f"device={torch.cuda.get_device_name(0)} "
        f"small_k_fb=auto "
        f"cold={args.cold}"
    )

    header = (
        f"{'dist':<9} {'L':>7} {'k':>5} "
        f"{'torch':>8} {'3st_raw':>8} {'adapter':>8} "
        f"{'raw_skfb':>9} {'dsv4':>7} | {'best':>8} {'skfb/dsv4':>10} "
        f"{'wall_skfb':>10} {'wall_adapter':>13} {'wall_dsv4':>9}"
    )
    print("\n" + "=" * len(header))
    print("Per-call GPU time (ms, event burst median); 'best' excludes torch")
    print(header)
    print("-" * len(header))

    failures = 0
    for dist in dists:
        for L in lens:
            for k in ks:
                if L < k:
                    continue
                score = make_scores(1, L, dist)
                buffers = [score]
                if args.cold:
                    buffers += [make_scores(1, L, dist) for _ in range(3)]
                providers = [Providers(buf, L, k, dist) for buf in buffers]
                p = providers[0]
                if not can_use_small_k_fb(score, p.k_pad):
                    continue

                def rotate(fn_of_provider):
                    state = {"i": 0}

                    def run():
                        q = providers[state["i"] % len(providers)]
                        state["i"] += 1
                        return fn_of_provider(q)

                    return run

                # correctness
                p.small_k_fb()
                torch.cuda.synchronize()
                ok1, d1 = verify(p, "raw_fb", p.out1, p.val1)
                ov, oi = p.adapter()
                torch.cuda.synchronize()
                ok2, d2 = verify(p, "adapter", oi, ov)
                p.three_stage_raw()
                torch.cuda.synchronize()
                ov3s = set_overlap(p.out3, p.ref_pad_i)
                ok4 = ov3s >= 0.999 and int((p.out3 < 0).sum()) == 0
                d4 = f"ov={ov3s:.4f}"
                ok5, d5 = True, "n/a"
                if deepseek_v4_topk_transform_512 is not None:
                    p.dsv4()
                    torch.cuda.synchronize()
                    ok5, d5 = verify(p, "dsv4", p.raw_indices)
                failures += (not ok1) + (not ok2) + (not ok4) + (not ok5)
                if not (ok1 and ok2 and ok4 and ok5):
                    print(
                        f"CORRECTNESS FAIL {dist} L={L} k={k}: "
                        f"raw_skfb[{d1}] adapter[{d2}] "
                        f"3stage[{d4}] dsv4[{d5}]"
                    )

                if args.cold:
                    f_torch = rotate(lambda q: q.score.topk(k, dim=1))
                    f_3st = rotate(lambda q: q.three_stage_raw())
                    f_ad = rotate(lambda q: q.adapter())
                    f_1 = rotate(lambda q: q.small_k_fb())
                    f_d = (
                        rotate(lambda q: q.dsv4())
                        if deepseek_v4_topk_transform_512 is not None
                        else None
                    )
                else:
                    f_torch = lambda: score.topk(k, dim=1)
                    f_3st = p.three_stage_raw
                    f_ad = p.adapter
                    f_1 = p.small_k_fb
                    f_d = p.dsv4 if deepseek_v4_topk_transform_512 is not None else None

                t_torch = event_burst_ms(f_torch, args.iters, args.bursts)
                t_3st = event_burst_ms(f_3st, args.iters, args.bursts)
                t_ad = event_burst_ms(f_ad, args.iters, args.bursts)
                t_1 = event_burst_ms(f_1, args.iters, args.bursts)
                t_d = (
                    event_burst_ms(f_d, args.iters, args.bursts)
                    if f_d is not None
                    else float("nan")
                )
                cands = [t_3st, t_ad, t_1]
                if f_d is not None:
                    cands.append(t_d)
                best = min(cands)
                t_w1 = wall_ms(f_1) if args.wall else float("nan")
                t_wa = wall_ms(f_ad) if args.wall else float("nan")
                t_wd = wall_ms(f_d) if (args.wall and f_d is not None) else float("nan")
                print(
                    f"{dist:<9} {L:>7} {k:>5} {t_torch:>8.4f} {t_3st:>8.4f} "
                    f"{t_ad:>8.4f} {t_1:>8.4f} {t_d:>7.4f} | "
                    f"{best:>8.4f} {t_d / t_1:>9.2f}x {t_w1:>9.4f} "
                    f"{t_wa:>10.4f} {t_wd:>9.4f}"
                )

    print("=" * len(header))
    if failures:
        print(f"FAILURES: {failures}")
        return 1
    print("All correctness checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
