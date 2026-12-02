"""Muse Spark's decode-sized dense projections on SM90 with 132 SMs: the opt-in
tile kernels (``decode_projection.decode_dense``) against the route they stand in
front of (``bf16_gemm_dispatch``), per weight shape and row count.

Shapes are (out_features, in_features) of the five projections one TP 8 rank
holds: QKV + gate (2304, 8192), attention output (8192, 1024), pre-expert
(4096, 8192), post-expert (8192, 4096) and one rank's post-expert slice
(1024, 4096). Random BF16 operands; both providers return the same bits for
every entry the kernels' start-up validation kept.
"""

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.benchmark import marker
from sglang.kernels.jit.benchmark.utils import create_random
from sglang.kernels.ops.gemm import decode_projection
from sglang.srt.layers.quantization.unquant import bf16_gemm_dispatch
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(
    est_time=60, stage="base-b-kernel-benchmark", runner_config="1-gpu-large"
)

SHAPES = [(2304, 8192), (8192, 1024), (4096, 8192), (8192, 4096), (1024, 4096)]


def _dispatch(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    return bf16_gemm_dispatch(x, w, None)


def _kernel(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    out = decode_projection.decode_dense(x, w, None)
    if out is None:
        marker.skip("this entry is not validated on this device")
    return out


FN_MAP = {"dispatch": _dispatch, "kernel": _kernel}


@marker.parametrize("m", [1, 2, 8, 16, 32, 64, 128, 256], [1, 32, 256])
@marker.parametrize("n,k", SHAPES, [(4096, 8192), (8192, 4096)])
@marker.benchmark("provider", ["dispatch", "kernel"], gate=["kernel"])
def benchmark(m, n, k, provider):
    x = create_random(m, k, dtype=torch.bfloat16)
    w = create_random(n, k, dtype=torch.bfloat16)
    return marker.do_bench(FN_MAP[provider], input_args=(x, w))


if __name__ == "__main__":
    device = torch.cuda.current_device() if torch.cuda.is_available() else -1
    if (
        device < 0
        or not current_arch().is_sm(9, 0)
        or not decode_projection.decode_projection_supported(device)
    ):
        print(
            "The decode projection kernels require an SM90 GPU with 132 SMs. Skipping."
        )
    else:
        # the server sets this for the model before it is built
        torch.set_float32_matmul_precision("high")
        decode_projection.prebuild_decode_projection()
        benchmark.run()
