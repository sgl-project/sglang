"""Benchmark the gfx950 split-K reduce plus W_UV absorb of Kimi-K3.1 decode / verify rows.

Run it once per tree, with PYTHONPATH pointing at that tree. --baseline times what a
tree without the merged launch serves: _sparse_mla_reduce_kernel, then mla_v_absorb,
then for a gated layer the o_proj wrapper's kimi_k3_mla_output_gate. --unmerged times
the pair this tree keeps past the merged launch's row limit: the reduce, then
mla_v_absorb with the gate inside. Without either the script times
mla_reduce_v_absorb, gate included. --past-limit adds 16, 24 and 32 rows, which the
attention dispatch leaves to the unmerged pair. One JSON line per
case (TP8: 12 heads padded to 16, K=512, N=128), over the split plans the Triton
sparse MLA makes for them: 32 splits, all live, at 1..8 rows, and 16 splits, all live,
at 9..15 rows (16 rows take the HIP split plan, which serves no value projection).
--synthetic adds 8-split plans no TP8 verify batch reaches, the only ones that take
the multi-token kernel.

    PYTHONPATH=python python test/manual/kernels/benchmark/attention/bench_dsa_reduce_v_absorb.py
"""

import argparse
import json
import statistics
import sys

import torch

CALLS = 50
REPLAYS = 7
FLUSH_BYTES = 512 << 20


def graph_us(build, call, cold):
    sets = [build() for _ in range(CALLS if cold else 1)]
    flush = torch.empty(FLUSH_BYTES, dtype=torch.uint8, device="cuda") if cold else None

    def body():
        for i in range(CALLS):
            call(sets[i % len(sets)])

    body()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        body()
    graph.replay()
    torch.cuda.synchronize()
    times = []
    for _ in range(REPLAYS):
        if cold:
            flush.zero_()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        graph.replay()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end) * 1000.0 / CALLS)
    return statistics.median(times)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--baseline", action="store_true")
    mode.add_argument("--unmerged", action="store_true")
    parser.add_argument("--past-limit", action="store_true")
    parser.add_argument("--synthetic", action="store_true")
    args = parser.parse_args()

    from sglang.kernels.ops.attention.dsa import mla_v_absorb as absorb
    from sglang.kernels.ops.attention.dsa.triton_sparse_mla import (
        _next_pow2,
        _sparse_mla_reduce_kernel,
    )
    from sglang.kernels.ops.elementwise import mla_output_gate

    heads, h_padded, k_dim, v_dim = 12, 16, 512, 128
    plans = [(32, 32, [1, 2, 8]), (16, 16, [9, 12, 15])]
    if args.past_limit:
        plans = [(s, a, r + [16, 24, 32]) for s, a, r in plans]
        if not (args.baseline or args.unmerged):
            absorb.REDUCE_MAX_TOKENS = 32
    if args.synthetic:
        plans += [(8, 5, [1, 12, 15]), (8, 8, [1, 12, 15])]

    def unmerged(case, gated, active):
        rows, splits = case["lse"].shape[:2]
        latent = torch.empty(rows, heads, k_dim, device="cuda", dtype=torch.bfloat16)
        _sparse_mla_reduce_kernel[(rows, heads, k_dim // 64)](
            case["lse"],
            case["acc"],
            latent,
            H=heads,
            D_V=k_dim,
            KV_SPLITS=splits,
            ACTIVE_SPLITS=active,
            ACTIVE_SPLITS_POW2=_next_pow2(active),
            D_CHUNK=64,
            BLOCK_K=64,
            num_warps=4,
        )
        if gated and args.unmerged:
            absorb.mla_v_absorb(latent, case["w"], case["out"], case["gate"])
            return
        absorb.mla_v_absorb(latent, case["w"], case["out"])
        if gated:
            x = case["out"].view(rows, heads * v_dim)
            assert mla_output_gate.covered(x, case["gate"])
            mla_output_gate.kimi_k3_mla_output_gate(x, case["gate"])

    def merged(case, gated, active):
        absorb.mla_reduce_v_absorb(
            case["lse"],
            case["acc"],
            active,
            case["w"],
            case["out"],
            case["gate"] if gated else None,
        )

    variant = "main" if args.baseline else "unmerged" if args.unmerged else "merged"
    run = merged if variant == "merged" else unmerged
    for splits, active, row_cases in plans:
        for rows in row_cases:

            def build():
                return {
                    "lse": torch.randn(rows, splits, h_padded, device="cuda") * 4,
                    "acc": torch.randn(
                        rows, splits, h_padded, k_dim, device="cuda"
                    ).bfloat16(),
                    "w": torch.randn(heads, v_dim, k_dim, device="cuda")
                    .bfloat16()
                    .transpose(1, 2),
                    "gate": torch.randn(
                        rows, heads * v_dim, device="cuda", dtype=torch.bfloat16
                    ),
                    "out": torch.empty(
                        rows, heads, v_dim, device="cuda", dtype=torch.bfloat16
                    ),
                }

            for gated in (False, True):
                result = {
                    "bench": "reduce_v_absorb",
                    "variant": variant,
                    "splits": splits,
                    "active": active,
                    "rows": rows,
                    "gated": gated,
                }
                for label, cold in (("hot_us", False), ("cold_us", True)):
                    result[label] = round(
                        graph_us(build, lambda c: run(c, gated, active), cold), 3
                    )
                print(json.dumps(result), flush=True)


if __name__ == "__main__":
    sys.exit(main())
