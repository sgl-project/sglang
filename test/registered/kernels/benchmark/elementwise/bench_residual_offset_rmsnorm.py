# SPDX-License-Identifier: Apache-2.0
import torch

from sglang.kernels.jit.benchmark import marker
from sglang.kernels.ops.elementwise.residual_offset_rmsnorm import (
    residual_offset_rmsnorm,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(
    est_time=15, stage="base-b-kernel-benchmark", runner_config="1-gpu-large"
)


def _torch_impl(residual, delta, weight, eps):
    residual += delta
    inv = torch.rsqrt(residual.square().mean(-1, keepdim=True) + eps)
    return (residual * inv * (1 + weight)).to(torch.bfloat16)


@marker.parametrize("rows", [1, 64, 1024, 4096], ci_vals=[1, 4096])
@marker.benchmark("impl", ["jit", "torch"], gate=["jit"])
def benchmark(rows: int, impl: str):
    residual = torch.randn(rows, 2560, device="cuda")
    delta = torch.randn(rows, 2560, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(2560, device="cuda")
    fn = residual_offset_rmsnorm if impl == "jit" else _torch_impl
    return marker.do_bench(fn, input_args=(residual, delta, weight, 1e-6))


if __name__ == "__main__":
    with torch.inference_mode():
        benchmark.run()
