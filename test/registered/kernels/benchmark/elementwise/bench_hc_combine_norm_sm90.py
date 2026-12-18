import torch

from sglang.kernels.jit.benchmark import marker
from sglang.kernels.ops.elementwise.hc_combine import hc_combine, hc_combine_norm_sm90
from sglang.kernels.ops.layernorm.grouped_gemma_rmsnorm import grouped_gemma_rmsnorm
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(
    est_time=15, stage="base-b-kernel-benchmark", runner_config="1-gpu-large"
)


def _separate(block, residual, normed, inject_weight, norm_weight, eps):
    combined = hc_combine(block, residual, normed, inject_weight, 4, 2048)
    return combined, grouped_gemma_rmsnorm(combined, norm_weight, 2048, eps)


@marker.parametrize("rows", [1, 2, 4, 8], [1, 8])
@marker.benchmark("impl", ["separate", "fused"], gate=["fused"])
def benchmark(rows: int, impl: str):
    if (
        torch.version.cuda is None
        or not torch.cuda.is_available()
        or torch.cuda.get_device_capability() != (9, 0)
    ):
        marker.skip("the fused kernel requires SM90")
    opts = dict(device="cuda", dtype=torch.bfloat16)
    block = torch.randn(rows, 2048, **opts)
    residual = torch.randn(rows, 8192, **opts)
    normed = torch.randn_like(residual)
    inject_weight = torch.randn(4, 8192, **opts) * 0.02
    norm_weight = torch.randn(8192, **opts)
    return marker.do_bench(
        hc_combine_norm_sm90 if impl == "fused" else _separate,
        input_args=(block, residual, normed, inject_weight, norm_weight, 1e-6),
        disable_log_bandwidth=True,
    )


if __name__ == "__main__":
    benchmark.run()
