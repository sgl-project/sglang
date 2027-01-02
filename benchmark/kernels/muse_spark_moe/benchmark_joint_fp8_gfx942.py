"""Paired warm CUDA-graph latency of BF16 and native FNUZ joint projections.

Uses synthetic seeded tensors, precomputed FP8 copies and no model/server.
These operator timings do not measure serving throughput or accuracy.
"""

import argparse
import json
import statistics

import torch
import triton.testing

from sglang.kernels.ops.gemm.fp8w_small_m_gemm import quantize_rows
from sglang.kernels.ops.moe import router_pooler_topk as rp
from sglang.srt.environ import envs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, nargs="+", default=[48, 64, 96, 128])
    parser.add_argument("--seed", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--rep-ms", type=int, default=100)
    args = parser.parse_args()
    if not torch.cuda.is_available() or rp.current_arch().hip is None:
        raise RuntimeError("requires a ROCm GPU")
    if rp.current_arch().hip.gcn_arch != "gfx942":
        raise RuntimeError("this comparison targets gfx942")
    gen = torch.Generator(device="cuda").manual_seed(args.seed)
    router = torch.randn(8192, 256, device="cuda", generator=gen) * 0.02
    pooler = (torch.randn(4096, 8192, device="cuda", generator=gen) * 0.02).to(
        torch.bfloat16
    )
    packed = rp.pack_joint_router_pooler_weight(router, pooler)
    fp8 = rp.quantize_joint_pooler(packed)
    bias = torch.zeros(256, device="cuda")
    norm = torch.ones(4096, device="cuda", dtype=torch.bfloat16)
    with envs.SGLANG_ROCM_GFX942_JOINT_FP8.override(True):
        rp._fp8_joint_runs_here.cache_clear()
        for m in args.rows:
            x = torch.randn(m, 8192, device="cuda", generator=gen).to(torch.bfloat16)
            xq, xs = quantize_rows(x)
            if not rp.joint_router_pooler_applies(x, packed):
                raise ValueError(f"no BF16 joint baseline for M={m}")
            if not rp.joint_router_pooler_fp8_applies(xq, packed, fp8):
                raise ValueError(f"no FNUZ joint launch for M={m}")

            def bf16():
                return rp.joint_router_pooler_topk(
                    x, packed, bias, norm, 0.5, 1.0, 1e-6
                )

            def fnuz():
                return rp.joint_router_pooler_topk_fp8(
                    xq, xs, x, packed, fp8, bias, norm, 0.5, 1.0, 1e-6
                )

            bf16()
            fnuz()
            before, after = [], []
            for repeat in range(args.repeats):
                arms = ((bf16, before), (fnuz, after))
                if repeat % 2:
                    arms = arms[::-1]
                for call, samples in arms:
                    samples.append(
                        1000 * triton.testing.do_bench_cudagraph(call, rep=args.rep_ms)
                    )
            b, a = statistics.median(before), statistics.median(after)
            print(
                json.dumps(
                    {
                        "m": m,
                        "seed": args.seed,
                        "repeats": args.repeats,
                        "bf16_us": b,
                        "fnuz_us": a,
                        "latency_reduction_pct": 100 * (b - a) / b,
                        "bf16_samples_us": before,
                        "fnuz_samples_us": after,
                    }
                ),
                flush=True,
            )
        rp._fp8_joint_runs_here.cache_clear()


if __name__ == "__main__":
    main()
