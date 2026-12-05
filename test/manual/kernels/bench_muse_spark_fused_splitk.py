"""A/B of the Muse Spark fused split-K projections on gfx950: the two-launch path vs the fused kernel with the Triton
main loop vs the fused kernel with the TLX main loop (SGLANG_USE_TLX_SPLITK_LOOP), at decode / verify widths.

Each call is timed in a HIP graph of 20 x 8 calls that rotate over 8 weight copies, so the weight stream (37.7 MB
QKV, 75.5 MB router / pooler) comes from HBM rather than the 256 MB MALL, as in a full model.

    python test/manual/kernels/bench_muse_spark_fused_splitk.py [--rows 1,4,8,16,24,32]
"""

import argparse

import torch

from sglang.kernels.ops.attention.qk_norm_rope_cache import qkv_proj_qk_norm_rope_cache
from sglang.kernels.ops.attention.qkv_proj_qk_norm_rope_cache_fused import (
    qkv_proj_qk_norm_rope_cache_fused,
)
from sglang.kernels.ops.gemm.splitk_tile import tlx_available
from sglang.kernels.ops.moe.joint_router_pooler_topk_fused import (
    joint_router_pooler_topk_fused,
)
from sglang.kernels.ops.moe.router_pooler_topk import joint_router_pooler_topk
from sglang.srt.environ import envs

_K = 8192
_COPIES = 8


def _graph_us(fns, iters=20):
    """Best of 5 replays: mean us per call of a graph of ``iters`` rounds over ``fns``."""
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for fn in fns:
            fn()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(iters):
            for fn in fns:
                fn()
    graph.replay()
    torch.cuda.synchronize()
    best = float("inf")
    for _ in range(5):
        start, end = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        start.record()
        graph.replay()
        end.record()
        torch.cuda.synchronize()
        best = min(best, start.elapsed_time(end) * 1e3 / (iters * len(fns)))
    return best


def _qkv_calls(m, hq=16, hk=2):
    n = (2 * hq + 2 * hk) * 64
    x = torch.randn(m, _K, device="cuda", dtype=torch.bfloat16)
    weights = [
        (torch.randn(n, _K, device="cuda") * 0.02).to(torch.bfloat16)
        for _ in range(_COPIES)
    ]
    positions = torch.randint(0, 4096, (m,), device="cuda")
    cos_sin = torch.randn(8192, 64, device="cuda")
    cache_k = torch.zeros(4096, hk, 64, device="cuda", dtype=torch.float8_e4m3fn)
    cache_v = torch.zeros_like(cache_k)
    locations = torch.randperm(4096, device="cuda")[:m]
    k_scale, v_scale = (
        torch.tensor([0.5], device="cuda"),
        torch.tensor([0.25], device="cuda"),
    )

    def calls(fn, **kwargs):
        return [
            lambda w=w: fn(
                x,
                w,
                positions,
                cos_sin,
                cache_k,
                cache_v,
                locations,
                None,
                1e-6,
                0.125,
                k_scale,
                v_scale,
                num_heads=hq,
                num_kv_heads=hk,
                **kwargs,
            )
            for w in weights
        ]

    return {
        "two-launch": calls(qkv_proj_qk_norm_rope_cache),
        "fused triton": calls(qkv_proj_qk_norm_rope_cache_fused, use_tlx=False),
        "fused tlx": calls(qkv_proj_qk_norm_rope_cache_fused, use_tlx=True),
    }


def _joint_calls(m):
    x = torch.randn(m, _K, device="cuda", dtype=torch.bfloat16)
    weights = [
        (torch.randn(4608, _K, device="cuda") * 0.02).to(torch.bfloat16)
        for _ in range(_COPIES)
    ]
    bias = torch.randn(256, device="cuda")
    norm = torch.randn(4096, device="cuda").to(torch.bfloat16)

    def calls(fn, **kwargs):
        return [
            lambda w=w: fn(x, w, bias, norm, 1.0, 2.5, 1e-6, **kwargs) for w in weights
        ]

    return {
        "two-launch": calls(joint_router_pooler_topk),
        "fused triton": calls(joint_router_pooler_topk_fused, use_tlx=False),
        "fused tlx": calls(joint_router_pooler_topk_fused, use_tlx=True),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", default="1,4,8,16,24,32")
    args = parser.parse_args()
    variants = ["two-launch", "fused triton"] + (
        ["fused tlx"] if tlx_available() else []
    )
    print(
        f"{'site':6} {'rows':>4} "
        + " ".join(f"{v:>13}" for v in variants)
        + f" {'tlx/triton':>10}"
    )
    for m in map(int, args.rows.split(",")):
        for site, make in (("qkv", _qkv_calls), ("joint", _joint_calls)):
            if site == "joint" and m not in (
                8,
                16,
            ):  # the rows the joint split-K branch serves
                continue
            calls = make(m)
            times = {}
            for variant in variants:
                with envs.SGLANG_ENABLE_ROCM_MUSE_FUSED_SPLITK.override(
                    variant != "two-launch"
                ):
                    times[variant] = _graph_us(calls[variant])
            ratio = (
                times["fused tlx"] / times["fused triton"]
                if "fused tlx" in times
                else float("nan")
            )
            print(
                f"{site:6} {m:4d} "
                + " ".join(f"{times[v]:11.2f}us" for v in variants)
                + f" {ratio:10.3f}"
            )


if __name__ == "__main__":
    main()
