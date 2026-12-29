"""Benchmark for the gfx950 MXFP8 linear at decode rows: `fused` is the row-scale GEMV
that quantizes the activations in registers, `pair` the two launches it stands in for
(the per-token MXFP8 quantizer, then the `tl.dot_scaled` GEMM). Both are
`dot_scaled_mxfp8_blockscaled_linear`; `pair` hands it activations that are already
quantized, the way a fused upstream op does.

Shapes are GLM-5.4's MXFP8 linears: one TP8 rank first, then an unsplit form that DP
attention runs. M is the rows of a decode step. Every timed call reads its own copy of
the weight, 1 GiB of copies a pass, so the weight comes from HBM as it does between
decode steps. `marker.do_bench` rotates copies by the L2 size the device reports, and
under that rotation the pair measures faster on MI355X than it does this way.

Run on gfx950 (MI350X / MI355X):
    python test/registered/kernels/benchmark/gemm/bench_mxfp8_rowscale_gfx95.py
"""

import torch

from sglang.kernels.jit.benchmark import marker
from sglang.kernels.jit.benchmark.utils import create_random
from sglang.kernels.ops.gemm import mxfp8_amd_gfx95 as mxfp8_linear
from sglang.kernels.ops.quantization.mxfp8_amd_gfx95 import mxfp8_e4m3_quantize
from sglang.srt.utils import is_gfx95_supported, is_hip
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=20, stage="base-a-jit-kernel-benchmark", runner_config="amd")

# (N, K)
SHAPES = [
    (2624, 6144),
    (2048, 2048),
    (6144, 2048),
    (4096, 2048),
    (128, 6144),
    (3072, 6144),
    (6144, 1536),
    (512, 6144),
    (6144, 256),
    (16384, 2048),
]
CI_SHAPES = [(2624, 6144), (6144, 2048)]
# weight copies one timed pass reads, as in bench_smallm_fp8_blockscale_gfx942.py
ROTATE_BYTES = 1 << 30


def _fused(x, w, ws):
    return mxfp8_linear.dot_scaled_mxfp8_blockscaled_linear(x, w, ws)


def _pair(x, w, ws):
    xq, xs = mxfp8_e4m3_quantize(x)
    return mxfp8_linear.dot_scaled_mxfp8_blockscaled_linear(
        xq, w, ws, input_scale=xs, output_dtype=torch.bfloat16
    )


FN_MAP = {"pair": _pair, "fused": _fused}


def _bench(
    fn, x: torch.Tensor, w: torch.Tensor, ws: torch.Tensor
) -> marker.BenchResult:
    """Time a call in a graph that runs the linear once on every weight copy."""
    copies = [(w.clone(), ws.clone()) for _ in range(ROTATE_BYTES // w.nbytes + 1)]
    fn(x, w, ws)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for copy in copies:
            fn(x, *copy)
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


@marker.parametrize("m", [1, 2, 4, 8, 16, 32, 64], [1, 16])
@marker.parametrize("n,k", SHAPES, CI_SHAPES)
@marker.benchmark("provider", ["pair", "fused"], gate=["fused"])
def benchmark(m, n, k, provider):
    x = create_random(m, k, dtype=torch.bfloat16)
    w = create_random(n, k, dtype=torch.float32).to(torch.float8_e4m3fn)
    # one UE8M0 exponent byte per row and 32 K, as in an MXFP8 checkpoint
    ws = torch.randint(118, 124, (n, k // 32), dtype=torch.uint8, device=x.device)
    if provider == "fused" and not mxfp8_linear._decode_gemv_supported(x, w, ws):
        marker.skip(f"the one-launch kernel does not cover M={m}, N={n}, K={k}")
    return _bench(FN_MAP[provider], x, w, ws)


if __name__ == "__main__":
    if not (is_hip() and is_gfx95_supported()):
        print("The MXFP8 row-scale GEMV requires gfx950 (MI350X / MI355X). Skipping.")
    else:
        benchmark.run()
