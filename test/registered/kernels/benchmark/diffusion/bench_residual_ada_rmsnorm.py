"""Gated residual update plus modulated RMS norm, 50 rows of 2048.

The launch and two dependent memory accesses bound it: the operands are 1.1 MB and stream in 0.3 us.
"""

import torch

from sglang.kernels.jit.benchmark import marker
from sglang.kernels.ops.diffusion import residual_ada_rmsnorm
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(
    est_time=10, stage="base-b-kernel-benchmark", runner_config="1-gpu-large"
)


def _eager(hidden, gain, shift, eps, branch, gate):
    hidden.add_(branch.float() * gate)
    inv = torch.rsqrt(hidden.pow(2).mean(-1, keepdim=True) + eps)
    return (hidden * inv * gain + shift).bfloat16()


@marker.benchmark("provider", ["jit", "torch"], gate=["jit"])
def benchmark(provider):
    rows, width = 50, 2048
    gain, shift, gate = torch.rand(3, width, device="cuda")
    fn = {"jit": residual_ada_rmsnorm, "torch": _eager}[provider]
    branch = torch.randn(rows, width, device="cuda").bfloat16()
    hidden = torch.randn(rows, width, device="cuda")
    # The hidden state is L2-hot in serving because the previous launches wrote it. The modulation is cold.
    return marker.do_bench(
        fn,
        input_args=(hidden, gain, shift, 1e-6, branch, gate),
        graph_clone_args=[1, 2, 5],
    )


if __name__ == "__main__":
    benchmark.run()
