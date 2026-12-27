"""FP32 residual update plus affine LayerNorm to BF16.

The bound is memory: 12 bytes per element without counting weights (fp32 read and
write, bf16 read and write), so 1024 x 3600 needs 10 us at the 4.4 TB/s an H200 streams.
"""

import torch
import torch.nn.functional as F

from sglang.kernels.jit.benchmark import marker
from sglang.kernels.ops.layernorm.residual_layernorm import residual_layernorm
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(
    est_time=20, stage="base-b-kernel-benchmark", runner_config="1-gpu-large"
)


def torch_impl(residual, delta, weight, bias, eps):
    residual.add_(delta.float())
    return F.layer_norm(residual, weight.shape, weight, bias, eps).bfloat16()


FN_MAP = {"jit": residual_layernorm, "torch": torch_impl}


@marker.parametrize("rows", [216, 648, 1200, 3600, 5184], [648, 3600])
@marker.benchmark("impl", ["jit", "torch"], gate=["jit"])
def benchmark(rows: int, impl: str):
    width = 1024
    residual = torch.randn(rows, width, device="cuda")
    delta = torch.randn(rows, width, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(width, device="cuda")
    bias = torch.randn(width, device="cuda")
    # Every tensor is cloned per call, so residual, delta, and weights are cold.
    return marker.do_bench(
        FN_MAP[impl], input_args=(residual, delta, weight, bias, 1e-6)
    )


if __name__ == "__main__":
    benchmark.run()
