# SPDX-License-Identifier: Apache-2.0
import torch
import torch.nn.functional as F

from sglang.kernels.jit.benchmark import marker
from sglang.kernels.ops.gemm.bf16_stream_gemv import (
    GemvEpilogue,
    bf16_stream_gemv,
    bf16_stream_gemv_residual_norm,
    bf16_stream_gemv_supported,
    residual_rmsnorm_stream_gemv,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(
    est_time=60, stage="base-b-kernel-benchmark", runner_config="1-gpu-large"
)

EPS = 1e-6


def _swiglu_input(residual, delta, norm, w):
    h = residual + delta
    x = h * (h.square().mean(-1, keepdim=True) + EPS).rsqrt() * (1 + norm)
    gate, up = F.linear(x.to(w.dtype), w).chunk(2, dim=-1)
    return h, F.silu(gate) * up


def _residual_norm(x, w, residual, norm):
    h = residual + F.linear(x, w)
    return h * (h.square().mean(-1, keepdim=True) + EPS).rsqrt() * (1 + norm)


# The floor is weight bytes over DRAM bandwidth: 47 MB for 2560x9216 is 10.7 us at 4.4 TB/s.
@marker.parametrize(
    "form,n,k",
    [
        ("plain", 2560, 9216),
        ("plain", 2560, 2304),
        ("residual_swiglu", 18432, 2560),
        ("residual_swiglu", 4608, 2560),
        ("residual_norm", 2560, 9216),
        ("residual_norm", 2560, 4096),
    ],
    ci_vals=[("plain", 2560, 2304), ("residual_swiglu", 4608, 2560)],
)
@marker.benchmark("impl", ["jit", "torch"], gate=["jit"])
def benchmark(form: str, n: int, k: int, impl: str):
    if not bf16_stream_gemv_supported(k):
        return marker.skip("the kernel targets SM90")
    fused = impl == "jit"
    w = torch.randn(n, k, device="cuda", dtype=torch.bfloat16)
    x = torch.randn(1, k, device="cuda", dtype=torch.bfloat16)
    if form == "plain":
        return marker.do_bench(
            bf16_stream_gemv if fused else F.linear, input_args=(x, w)
        )
    if form == "residual_norm":
        residual, norm = torch.randn(1, n, device="cuda"), torch.randn(n, device="cuda")
        return marker.do_bench(
            bf16_stream_gemv_residual_norm if fused else _residual_norm,
            input_args=(x, w, residual, norm),
        )
    residual = torch.randn(1, k, device="cuda")
    norm = torch.randn(k, device="cuda")

    def run(residual, delta, norm, w):
        return residual_rmsnorm_stream_gemv(
            residual, delta, norm, EPS, w, epilogue=GemvEpilogue.SWIGLU
        )

    return marker.do_bench(
        run if fused else _swiglu_input, input_args=(residual, x, norm, w)
    )


if __name__ == "__main__":
    with torch.inference_mode():
        benchmark.run()
