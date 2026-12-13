"""Benchmark the gfx950 split-K reduce plus W_UV absorb of Kimi-K3.1 decode / verify rows.

Run it with PYTHONPATH pointing at the tree under test; it times what that tree has:
the unmerged pair (_sparse_mla_reduce_kernel, then mla_v_absorb) on every tree, and the
one-launch mla_reduce_v_absorb where it exists. The gated cases add the output gate: the
unmerged pair applies it as a separate sigmoid multiply on a tree whose mla_v_absorb takes
no gate, and inside the absorb launch on a tree whose mla_v_absorb does. One JSON line per
case (TP8: 12 heads padded to 16, 32 splits of which 30 are live, K=512, N=128).

    PYTHONPATH=python python test/registered/kernels/benchmark/attention/bench_dsa_reduce_v_absorb.py
"""

import inspect
import json
import statistics
import sys

import torch

from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=60, stage="base-a-jit-kernel-benchmark", runner_config="amd")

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
    from sglang.kernels.ops.attention.dsa import mla_v_absorb as absorb
    from sglang.kernels.ops.attention.dsa.triton_sparse_mla import (
        _next_pow2,
        _sparse_mla_reduce_kernel,
    )

    merged = hasattr(absorb, "mla_reduce_v_absorb")
    max_rows = getattr(absorb, "REDUCE_MAX_TOKENS", 16)
    absorb_takes_gate = "gate" in inspect.signature(absorb.mla_v_absorb).parameters
    heads, h_padded, splits, active, k_dim, v_dim = 12, 16, 32, 30, 512, 128

    def unmerged(case, gated):
        latent = torch.empty(
            case["lse"].shape[0], heads, k_dim, device="cuda", dtype=torch.bfloat16
        )
        _sparse_mla_reduce_kernel[(latent.shape[0], heads, k_dim // 64)](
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
        if gated and absorb_takes_gate:
            absorb.mla_v_absorb(latent, case["w"], case["out"], case["gate"])
        else:
            absorb.mla_v_absorb(latent, case["w"], case["out"])
            if gated:
                case["out"].mul_(torch.sigmoid(case["gate"]).view_as(case["out"]))

    def fused(case, gated):
        absorb.mla_reduce_v_absorb(
            case["lse"],
            case["acc"],
            active,
            case["w"],
            case["out"],
            case["gate"] if gated else None,
        )

    w = torch.randn(heads, v_dim, k_dim, device="cuda").bfloat16().transpose(1, 2)
    for rows in (1, 2, 8, 12, max_rows):

        def build():
            return {
                "lse": torch.randn(rows, splits, h_padded, device="cuda") * 4,
                "acc": torch.randn(
                    rows, splits, h_padded, k_dim, device="cuda"
                ).bfloat16(),
                "w": w,
                "gate": torch.randn(
                    rows, heads * v_dim, device="cuda", dtype=torch.bfloat16
                ),
                "out": torch.empty(
                    rows, heads, v_dim, device="cuda", dtype=torch.bfloat16
                ),
            }

        for gated in (False, True):
            variants = [("unmerged", unmerged)] + (
                [("merged", fused)] if merged else []
            )
            for name, run in variants:
                result = {
                    "bench": "reduce_v_absorb",
                    "rows": rows,
                    "gated": gated,
                    "variant": name,
                }
                for label, cold in (("hot_us", False), ("cold_us", True)):
                    result[label] = round(
                        graph_us(build, lambda c: run(c, gated), cold), 3
                    )
                print(json.dumps(result), flush=True)


if __name__ == "__main__":
    sys.exit(main())
