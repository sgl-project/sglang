# Weight rotation as described in https://github.com/sgl-project/sglang/pull/59216.
"""Benchmark for the gfx942 small-M FP8 block-scale linear with the activation quant
fused in (`fused`), against the pair it stands in for (`pair`): aiter's 1x128
activation quant + the CK bpreshuffle GEMM. Both are `aiter_w8a8_block_fp8_linear`,
with the kernel on and off.

Shapes are the kernel's own (GLM-5.3 at TP8, MiniMax-M3.1-Flash at TP4 and TP8); M is the
rows of a decode step. Every timed call reads its own copy of the weight, 1 GiB of copies
a pass, so the weight comes from HBM as it does between decode steps. MI300X keeps
256 MB of Infinity Cache behind the 4 MB L2 that `marker.do_bench` rotates past, and
out of that cache the pair runs a tenth faster than it serves.

Run on gfx942 (MI300X) with AITER:
    python test/registered/kernels/benchmark/gemm/bench_smallm_fp8_blockscale_gfx942.py
"""

import torch

from sglang.kernels.jit.benchmark import marker
from sglang.kernels.jit.benchmark.utils import create_random
from sglang.kernels.ops.gemm.smallm_fp8_blockscale_gfx942 import (
    SHAPES,
    try_smallm_fp8_bs_linear,
)
from sglang.srt.environ import envs
from sglang.srt.layers.quantization import fp8_utils
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=20, stage="base-a-jit-kernel-benchmark", runner_config="amd")

# weight copies one timed pass reads: four times the Infinity Cache
ROTATE_BYTES = 1 << 30


def _linear(x: torch.Tensor, wq: torch.Tensor, ws: torch.Tensor) -> torch.Tensor:
    return fp8_utils.aiter_w8a8_block_fp8_linear(
        x, wq, [128, 128], ws, bpreshuffled=True
    )


def _bench(x: torch.Tensor, wq: torch.Tensor, ws: torch.Tensor) -> marker.BenchResult:
    """Time a call in a graph that runs the linear once on every weight copy."""
    copies = [(wq.clone(), ws.clone()) for _ in range(ROTATE_BYTES // wq.nbytes + 1)]
    _linear(x, wq, ws)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for copy in copies:
            _linear(x, *copy)
    graph.replay()
    tic = torch.cuda.Event(enable_timing=True)
    toc = torch.cuda.Event(enable_timing=True)
    samples = []
    for _ in range(20):
        tic.record()
        graph.replay()
        toc.record()
        torch.cuda.synchronize()
        samples.append(tic.elapsed_time(toc) / 1e3 / len(copies))
    samples.sort()
    times = [samples[len(samples) // 2], sum(samples) / len(samples)]
    return marker.BenchResult((0.5, "avg"), times, None, samples=tuple(samples))


@marker.parametrize("m", [1, 4, 8, 16], [4, 16])
@marker.parametrize("n,k", list(SHAPES), [(2624, 6144), (6144, 2048)])
@marker.benchmark("provider", ["pair", "fused"], gate=["fused"])
def benchmark(m, n, k, provider):
    from aiter.ops.shuffle import shuffle_weight

    x = create_random(m, k, dtype=torch.bfloat16)
    w = create_random(n, k, dtype=torch.float32).to(torch.float8_e4m3fnuz)
    wq = shuffle_weight(w, (16, 16))
    ws = torch.rand((n + 127) // 128, k // 128, device="cuda") * 1e-2 + 1e-3
    if provider == "fused" and try_smallm_fp8_bs_linear(x, wq, ws) is None:
        marker.skip("the kernel does not cover this call or failed to build")
    with envs.SGLANG_ROCM_SMALLM_FP8_BS.override(provider == "fused"):
        return _bench(x, wq, ws)


if __name__ == "__main__":
    if not fp8_utils._use_aiter_gfx942:
        print("The fused kernel requires gfx942 (MI300X) with AITER. Skipping.")
    else:
        benchmark.run()
