"""Tile sweep and A/B for the Muse Spark ROCm Triton MoE experts (MXFP4 W4A16).

Runs the real ``muse_moe_triton`` call (alignment, stage 1 w13 + fused SiLU, stage 2 w2,
per-expert RMSNorm finalize) on random MXFP4 weights with top-k routing over all experts, of
which one EP rank's experts are local, and times it as one HIP graph replay per call.

Exactness: every candidate is compared with the config the current table picks (``--baseline``)
and with an fp32 reference (dequantized weights, bf16 rounding where the kernel stores bf16).
A candidate is accepted only if both hold:
  * elementwise |out - base| <= RTOL * |base| + ATOL_RMS * rms(base), RTOL = ATOL_RMS = 2**-6
    (two bf16 ulps; only the summation order of the fp32 accumulation may differ), and
  * rel_l2(out, ref) <= 1.10 * rel_l2(base, ref) + 1e-4 (no worse than today vs fp32).

  # sweep, writes the JSON that SGLANG_ROCM_MUSE_MOE_CONFIG reads
  python tuning_muse_moe_triton.py tune --out muse_moe_gfx942.json [--candidates cfgs.json]
  # A/B of two tables ("gfx950" / "gfx942" built-ins or JSON paths)
  python tuning_muse_moe_triton.py ab --a gfx950 --b gfx942 --results ab.json

Defaults are Muse Spark Open at TP8 / EP8: 256 experts, 32 local, top-8, hidden = intermediate
= 4096.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import time

import torch

from sglang.srt.environ import envs
from sglang.srt.rocm_muse_spark import muse_moe_triton as mmt

M_LIST = (1, 2, 4, 8, 16, 32, 48, 64, 128, 256, 1024, 4096, 8192)
RTOL = 2.0**-6
ATOL_RMS = 2.0**-6
REF_SLACK = 1.10
REF_EPS = 1e-4


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("mode", choices=("tune", "ab"))
    p.add_argument("--m-list", default=",".join(map(str, M_LIST)))
    p.add_argument("--num-experts", type=int, default=256)
    p.add_argument("--ep-size", type=int, default=8)
    p.add_argument("--ep-rank", type=int, default=0)
    p.add_argument("--topk", type=int, default=8)
    p.add_argument("--hidden", type=int, default=4096)
    p.add_argument("--inter", type=int, default=4096)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--iters", type=int, default=30)
    p.add_argument(
        "--baseline",
        default="gfx950",
        help="table the candidates are checked and timed against (tune mode)",
    )
    p.add_argument(
        "--candidates",
        help="JSON list of configs (BLOCK_M/N/K, num_warps, num_stages[, waves_per_eu]);"
        " default: the built-in grid",
    )
    p.add_argument("--group-m-list", default="4,8", help="GROUP_M above 64 rows")
    p.add_argument("--split-k-list", default="1,2,4,8")
    p.add_argument(
        "--split-k-max-rows",
        type=int,
        default=64,
        help="sweep SPLIT_K only up to this many routed rows (M * topk)",
    )
    p.add_argument("--out", help="tune: output JSON table")
    p.add_argument(
        "--results", help="per-candidate / per-M results (JSON lines or JSON)"
    )
    p.add_argument("--a", default="gfx950", help="ab: table A")
    p.add_argument("--b", default="gfx942", help="ab: table B")
    return p.parse_args()


# ----------------------------------------------------------------------------- problem
class Problem:
    def __init__(self, args, device):
        g = torch.Generator(device="cpu").manual_seed(args.seed)
        self.args = args
        self.E = args.num_experts // args.ep_size
        self.local_start = args.ep_rank * self.E
        H, I, E = args.hidden, args.inter, self.E

        def mx(n, k):
            q = torch.randint(0, 256, (E, n, k // 2), dtype=torch.uint8, generator=g)
            s = torch.randint(118, 123, (E, n, k // 32), dtype=torch.uint8, generator=g)
            return q.to(device), s.to(device)

        self.w13, self.w13_s = mx(2 * I, H)
        self.w2, self.w2_s = mx(H, I)
        self.norm_w = torch.ones(H, dtype=torch.bfloat16, device=device)
        # expert popularity skew, fixed across M
        self.bias = 0.5 * torch.randn(args.num_experts, generator=g)
        self.g = g
        self.device = device

    def inputs(self, M):
        a = self.args
        x = torch.randn(M, a.hidden, generator=self.g).to(torch.bfloat16)
        logits = torch.randn(M, a.num_experts, generator=self.g) + self.bias
        top, ids = torch.topk(logits, a.topk, dim=-1)
        scores = torch.softmax(top, dim=-1)
        d = self.device
        return x.to(d), scores.to(d), ids.to(torch.int32).to(d)

    def run(self, x, scores, ids, cfg):
        return mmt.muse_moe_triton(
            x,
            scores,
            ids,
            self.w13,
            self.w2,
            self.local_start,
            self.norm_w,
            eps=1e-6,
            cfg=cfg,
            has_norm=True,
            w13_scale=self.w13_s,
            w2_scale=self.w2_s,
        )

    @torch.no_grad()
    def reference(self, x, scores, ids):
        """fp32 math on dequantized weights; bf16 where the kernel stores bf16 (inter, y)."""
        M, topk = ids.shape
        I = self.args.inter
        out = torch.zeros(M, self.args.hidden, dtype=torch.float32, device=x.device)
        flat = ids.reshape(-1).long() - self.local_start
        for e in range(self.E):
            slots = (flat == e).nonzero().squeeze(1)
            if slots.numel() == 0:
                continue
            tok = slots // topk
            w13 = mmt.dequant_mxfp4(self.w13[e], self.w13_s[e])
            w2 = mmt.dequant_mxfp4(self.w2[e], self.w2_s[e])
            h = x[tok].float() @ w13.t()
            inter = (torch.nn.functional.silu(h[:, :I]) * h[:, I:]).bfloat16().float()
            y = (inter @ w2.t()).bfloat16().float()
            inv = torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + 1e-6)
            out.index_add_(0, tok, scores.reshape(-1)[slots, None] * inv * y)
        return out.bfloat16().float()


def bench(fn, warmup, iters):
    fn()
    torch.cuda.synchronize()
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        fn()
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = fn()
    for _ in range(warmup):
        graph.replay()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        graph.replay()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) * 1000.0 / iters, out.clone()


def compare(out, base, ref):
    o, b = out.float(), base.float()
    d = (o - b).abs()
    rms = b.pow(2).mean().sqrt().item()
    ok_elem = bool((d <= RTOL * b.abs() + ATOL_RMS * rms).all())
    rel = lambda t: ((t - ref).norm() / ref.norm().clamp_min(1e-30)).item()  # noqa: E731
    return dict(
        bitwise_equal_frac=(o == b).float().mean().item(),
        max_abs_diff=d.max().item(),
        max_abs_diff_over_rms=d.max().item() / max(rms, 1e-30),
        rel_l2_vs_ref=rel(o),
        base_rel_l2_vs_ref=rel(b),
        elementwise_ok=ok_elem,
    )


def accepted(cmp):
    return cmp["elementwise_ok"] and (
        cmp["rel_l2_vs_ref"] <= REF_SLACK * cmp["base_rel_l2_vs_ref"] + REF_EPS
    )


def table_cfg(table, M, topk, E):
    with envs.SGLANG_ROCM_MUSE_MOE_CONFIG.override(table):
        return dict(mmt._pick_config(M, topk, E, True))


# --------------------------------------------------------------------------- candidates
def default_grid():
    return [
        dict(
            BLOCK_M=bm,
            BLOCK_N=bn,
            BLOCK_K=bk,
            num_warps=nw,
            num_stages=2,
            waves_per_eu=wpe,
        )
        for bm, bn, bk, nw, wpe in itertools.product(
            (16, 32, 64, 128, 256), (64, 128, 256), (64, 128, 256), (4, 8), (0, 2)
        )
        if bm * bn <= 128 * 256
    ]


def candidates_for(M, args, base_list):
    rows = M * args.topk
    per_expert = max(1, -(-rows // args.num_experts))
    bm_cap = max(16, 2 * (1 << (per_expert - 1).bit_length()))
    groups = [1] if rows <= 64 else [int(v) for v in args.group_m_list.split(",")]
    splits = (
        [int(v) for v in args.split_k_list.split(",")]
        if rows <= args.split_k_max_rows
        else [1]
    )
    H, I = args.hidden, args.inter
    seen = set()
    for c in base_list:
        if c["BLOCK_M"] > bm_cap:
            continue
        if H % c["BLOCK_K"] or I % c["BLOCK_K"] or H % c["BLOCK_N"] or I % c["BLOCK_N"]:
            continue
        for gm, sk in itertools.product(groups, splits):
            if sk > 1 and (H % (sk * c["BLOCK_K"]) or I % (sk * c["BLOCK_K"])):
                continue
            cfg = dict(c, GROUP_M=gm)
            if not cfg.get("waves_per_eu"):
                cfg.pop("waves_per_eu", None)
            if sk > 1 or rows <= args.split_k_max_rows:
                cfg["SPLIT_K"] = sk
            key = json.dumps(cfg, sort_keys=True)
            if key not in seen:
                seen.add(key)
                yield cfg


def build_table(winners, topk):
    """[(M, cfg)] sorted by M -> JSON bucket list (max_rows = M * topk, last null), merging
    neighbours with the same config."""
    out = []
    for M, cfg in sorted(winners, key=lambda w: w[0]):
        if out and {k: v for k, v in out[-1].items() if k != "max_rows"} == cfg:
            out[-1]["max_rows"] = M * topk
        else:
            out.append(dict(max_rows=M * topk, **cfg))
    out[-1]["max_rows"] = None
    mmt._parse_buckets(out, "generated table")
    return out


# ------------------------------------------------------------------------------- modes
def tune(args, prob, m_list):
    base_list = json.load(open(args.candidates)) if args.candidates else default_grid()
    res_f = open(args.results, "w") if args.results else None
    winners, summary = [], []
    for M in m_list:
        x, s, ids = prob.inputs(M)
        ref = prob.reference(x, s, ids)
        base_cfg = table_cfg(args.baseline, M, args.topk, prob.E)
        base_us, base_out = bench(
            lambda: prob.run(x, s, ids, base_cfg), args.warmup, args.iters
        )
        best = (base_us, base_cfg)
        n_ok = n_bad = n_err = 0
        for cfg in candidates_for(M, args, base_list):
            rec = dict(M=M, cfg=cfg)
            try:
                us, out = bench(
                    lambda: prob.run(x, s, ids, cfg), args.warmup, args.iters
                )
                rec.update(us=us, **compare(out, base_out, ref))
                rec["accepted"] = accepted(rec)
            except Exception as e:  # compile / launch / OOM: record and move on
                rec.update(error=f"{type(e).__name__}: {str(e)[:200]}", accepted=False)
                n_err += 1
                torch.cuda.synchronize()
            if rec.get("accepted"):
                n_ok += 1
                if rec["us"] < best[0]:
                    best = (rec["us"], cfg)
            elif "error" not in rec:
                n_bad += 1
            if res_f:
                res_f.write(json.dumps(rec) + "\n")
                res_f.flush()
        winners.append((M, best[1]))
        summary.append(
            dict(
                M=M,
                baseline_us=round(base_us, 2),
                best_us=round(best[0], 2),
                cfg=best[1],
            )
        )
        print(
            f"M={M:5d} base {base_us:9.1f} us  best {best[0]:9.1f} us  "
            f"x{base_us / best[0]:.3f}  accepted={n_ok} rejected={n_bad} errors={n_err}  {best[1]}",
            flush=True,
        )
    table = dict(
        _metadata=dict(
            arch=torch.cuda.get_device_properties(0).gcnArchName.split(":")[0],
            triton=__import__("triton").__version__,
            date=time.strftime("%Y-%m-%d"),
            shapes=dict(
                num_experts=args.num_experts,
                local_experts=prob.E,
                topk=args.topk,
                hidden=args.hidden,
                inter=args.inter,
            ),
            baseline=args.baseline,
            fp4_mode=mmt.FP4_MODE,
            tolerance=dict(rtol=RTOL, atol_rms=ATOL_RMS, ref_slack=REF_SLACK),
            per_m=summary,
        ),
        mxfp4=build_table(winners, args.topk),
    )
    if args.out:
        with open(args.out, "w") as f:
            json.dump(table, f, indent=1)
            f.write("\n")
        print(f"wrote {args.out}")


def ab(args, prob, m_list):
    rows = []
    for M in m_list:
        x, s, ids = prob.inputs(M)
        ref = prob.reference(x, s, ids)
        ca = table_cfg(args.a, M, args.topk, prob.E)
        cb = table_cfg(args.b, M, args.topk, prob.E)
        ua, oa = bench(lambda: prob.run(x, s, ids, ca), args.warmup, args.iters)
        ub, ob = bench(lambda: prob.run(x, s, ids, cb), args.warmup, args.iters)
        cmp = compare(ob, oa, ref)
        rec = dict(M=M, a_us=ua, b_us=ub, speedup=ua / ub, a_cfg=ca, b_cfg=cb, **cmp)
        rec["accepted"] = accepted(cmp)
        rows.append(rec)
        print(
            f"M={M:5d} A {ua:9.1f} us  B {ub:9.1f} us  x{ua / ub:.3f}  "
            f"maxdiff/rms={cmp['max_abs_diff_over_rms']:.2e} relL2 A={cmp['base_rel_l2_vs_ref']:.2e} "
            f"B={cmp['rel_l2_vs_ref']:.2e}  {'OK' if rec['accepted'] else 'FAIL'}",
            flush=True,
        )
    if args.results:
        with open(args.results, "w") as f:
            json.dump(dict(a=args.a, b=args.b, rows=rows), f, indent=1)
            f.write("\n")
    if not all(r["accepted"] for r in rows):
        raise SystemExit("exactness check failed for some M")


def main():
    args = parse_args()
    assert args.num_experts % args.ep_size == 0
    if mmt.FP4_MODE != "dot_scaled":
        print(f"note: MUSE_MOE_FP4_MODE={mmt.FP4_MODE}")
    torch.manual_seed(args.seed)
    prob = Problem(args, torch.device("cuda", torch.cuda.current_device()))
    m_list = [int(v) for v in args.m_list.split(",")]
    if os.environ.get("SGLANG_ROCM_MUSE_MOE_CONFIG"):
        print(
            "note: SGLANG_ROCM_MUSE_MOE_CONFIG is ignored here; tables come from --baseline / --a / --b"
        )
    (tune if args.mode == "tune" else ab)(args, prob, m_list)


if __name__ == "__main__":
    main()
