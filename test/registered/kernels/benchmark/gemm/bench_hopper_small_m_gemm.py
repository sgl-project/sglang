"""Hopper small-M bf16 GEMM against cuBLAS with cold weights.

The weight bytes over the HBM bandwidth bound every row, 33.6 MB for [2048, 8192].
"""

import torch
import torch.nn.functional as F

from sglang.kernels.jit.benchmark import marker
from sglang.kernels.jit.benchmark.utils import create_random
from sglang.kernels.ops.gemm import hopper_small_m_gemm as ops
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(
    est_time=30, stage="base-b-kernel-benchmark", runner_config="1-gpu-large"
)

SHAPES = [
    (10240, 2048, False),
    (16384, 2048, True),
    (2048, 8192, False),
    (2048, 4096, False),
]


def _torch(x, w, gated):
    y = F.linear(x, w)
    if not gated:
        return y
    gate, up = y.chunk(2, dim=-1)
    return F.silu(gate) * up


def _jit(x, w, gated):
    if gated:
        return ops.hopper_small_m_swiglu_gemm(x, w)
    return ops.hopper_small_m_gemm(x, w)


@marker.parametrize("shape", SHAPES, SHAPES[2:3])
@marker.parametrize("rows", [1, 16, 50, 64], [50])
@marker.benchmark("provider", ["jit", "torch"], gate=["jit"])
def benchmark(shape, rows, provider):
    n, k, gated = shape
    if torch.cuda.get_device_capability()[0] != 9:
        marker.skip("requires an SM90 GPU")
    fn = {"jit": _jit, "torch": _torch}[provider]
    # The weight copies of consecutive calls exceed L2.
    return marker.do_bench(
        fn,
        input_args=(create_random(rows, k), create_random(n, k), gated),
        graph_clone_args=[1],
    )


if __name__ == "__main__":
    benchmark.run()
