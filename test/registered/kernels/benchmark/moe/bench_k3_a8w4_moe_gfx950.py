"""Kimi-K3's gfx950 A8W4 routed experts (``k3_a8w4_moe``) at prefill sizes.

One call is what a K3.1 MoE layer runs at TP8: AITER's sort, gate/up, down and the reduce,
on the MXFP8 input the row-sharded front hands over (``a_mx``). Shapes are K3.1's TP8
shard: 896 experts, top-16, hidden 3584, expert width 384.

* ``--mode eager``: one call per timed sample, L2 flushed before each.
* ``--mode graph``: the calls replayed from a captured graph, as the breakable prefill
  graphs run them, L2 flushed before each replay.
* ``--routing zipf``: experts drawn by Gumbel top-k over a zipf(0.2) popularity, so some
  experts hold several 64-row blocks and most hold a partly padded one.
* ``--real-tokens N``: rows from N on repeat one routing row, as the padding of a graph
  bucket does.

A call reads 1.8 GB of expert weights, far more than L2, so no input rotation is needed.
``out_sha`` is the SHA-256 of the output bytes after the last timed call or replay, for
comparing two builds on the same inputs.
"""

from __future__ import annotations

import argparse
import hashlib
import json

import torch

from sglang.kernels.jit.benchmark import marker
from sglang.test.ci.ci_register import register_amd_ci
from sglang.utils import is_in_ci

register_amd_ci(est_time=120, stage="base-a-jit-kernel-benchmark", runner_config="amd")

E, TOPK, K, I, N = 896, 16, 3584, 384, 3584
BETA, LBETA = 4.0, 25.0


def _routing(num_tokens: int, real_tokens: int, kind: str, g: torch.Generator):
    # fp64 scores: fp32 draws tie often enough for top-k to order two experts differently between runs
    rand = dict(device="cuda", generator=g, dtype=torch.float64)
    scores = torch.rand(num_tokens, E, **rand)
    if kind == "zipf":
        popularity = torch.arange(1, E + 1, device="cuda").double().pow(-0.2)
        popularity = popularity[torch.randperm(E, device="cuda", generator=g)]
        scores = popularity.log()[None, :] - (-scores.log()).log()
    ids = scores.topk(TOPK, dim=1).indices
    wt = torch.rand(num_tokens, TOPK, device="cuda", generator=g)
    if real_tokens < num_tokens:
        ids[real_tokens:] = ids[real_tokens - 1]
        wt[real_tokens:] = wt[real_tokens - 1]
    wt = wt / wt.sum(1, keepdim=True)
    return ids.to(torch.int32).contiguous(), wt.contiguous()


def _sha(t: torch.Tensor) -> str:
    return hashlib.sha256(t.view(torch.int16).cpu().numpy().tobytes()).hexdigest()[:16]


def main() -> None:
    from sglang.kernels.ops.moe.k3_a8w4_gfx950 import k3_a8w4_moe, quant_mxfp8

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--tokens",
        type=int,
        nargs="+",
        default=[2048, 3072, 4096, 8192, 16384, 32768],
    )
    parser.add_argument("--mode", choices=("eager", "graph"), default="eager")
    parser.add_argument("--routing", choices=("uniform", "zipf"), default="zipf")
    parser.add_argument("--real-tokens", type=int, default=None)
    parser.add_argument("--iters", type=int, default=200)
    parser.add_argument("--bf16-input", action="store_true")
    parser.add_argument("--json", type=str, default=None)
    args = parser.parse_args()

    g = torch.Generator(device="cuda").manual_seed(2)
    u8 = dict(dtype=torch.uint8, device="cuda", generator=g)
    w13 = torch.randint(0, 256, (E, 2 * I, K // 2), **u8)
    w13s = torch.randint(118, 124, (E * 2 * I, K // 32), **u8)
    w2 = torch.randint(0, 256, (E, N, I // 2), **u8)
    w2s = torch.randint(118, 124, (E * N, (I // 32 + 7) // 8 * 8), **u8)

    rows = []
    for num_tokens in args.tokens:
        real = min(args.real_tokens or num_tokens, num_tokens)
        x = torch.randn(num_tokens, K, device="cuda", generator=g).to(torch.bfloat16)
        if real < num_tokens:
            x[real:] = 0
        ids, wt = _routing(num_tokens, real, args.routing, g)
        blocks = (torch.bincount(ids.flatten().long(), minlength=E) + 63) // 64
        a_mx = None if args.bf16_input else quant_mxfp8(x)
        out = torch.empty(num_tokens, N, dtype=torch.bfloat16, device="cuda")

        def fn():
            k3_a8w4_moe(
                x,
                ids,
                wt,
                w13,
                w13s,
                w2,
                w2s,
                beta=BETA,
                linear_beta=LBETA,
                out=out,
                a_mx=a_mx,
            )

        result = marker.do_bench(
            fn,
            use_cuda_graph=args.mode == "graph",
            replay_iters=args.iters,
            metrics=(0.5, "avg", 0.0),
            disable_log_bandwidth=True,
            estimated_time_ms=None,
        )
        torch.cuda.synchronize()
        sha = _sha(out[:real])  # what the last timed call or replay left in out
        p50, avg, best = (t * 1e6 for t in result.times)
        row = dict(
            tokens=num_tokens,
            real_tokens=real,
            mode=args.mode,
            routing=args.routing,
            p50_us=round(p50, 1),
            avg_us=round(avg, 1),
            min_us=round(best, 1),
            out_sha=sha,
            blocks_64=int(blocks.sum()),
            experts_multi_block=int((blocks > 1).sum()),
        )
        rows.append(row)
        print(" ".join(f"{k}={v}" for k, v in row.items()), flush=True)

    if args.json:
        with open(args.json, "w") as f:
            json.dump(rows, f)


if __name__ == "__main__":
    if is_in_ci():
        print("Skipping bench_k3_a8w4_moe_gfx950.py in CI")
        raise SystemExit(0)
    main()
