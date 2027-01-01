# SPDX-License-Identifier: Apache-2.0
import torch

from sglang.kernels.jit.benchmark import marker
from sglang.kernels.ops.diffusion.activation.magi2_swiglu7_jit import try_magi2_swiglu7
from sglang.kernels.ops.diffusion.norm.magi2_residual_rmsnorm_jit import (
    try_magi2_residual_rmsnorm,
)
from sglang.kernels.ops.diffusion.rope.magi2_qk_norm_rope_jit import (
    try_magi2_qk_norm_rope,
)
from sglang.multimodal_gen.runtime.models.dits.magi2_layers import (
    Magi2ModalityRMSNorm,
    apply_partial_rope,
    swiglu7_interleaved,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(
    est_time=45, stage="base-b-kernel-benchmark", runner_config="1-gpu-large"
)


def _residual_rmsnorm(rows, fused):
    x, delta = [
        torch.randn(rows, 4096, device="cuda", dtype=torch.bfloat16) for _ in range(2)
    ]
    norm = Magi2ModalityRMSNorm(4096, num_modality=3).cuda()
    ids = torch.arange(rows, device=x.device) % 3

    def run(x, delta):
        if fused:
            return try_magi2_residual_rmsnorm(x, delta, norm.weight, ids, norm.eps)
        residual = x + delta
        return residual, norm(residual, ids)

    return marker.do_bench(run, input_args=(x, delta))


def _qk_norm_rope(rows, fused):
    qkv = torch.randn(rows, 6144, device="cuda", dtype=torch.bfloat16)
    theta = torch.randn(rows, 48, device=qkv.device)
    rope = torch.cat((theta.sin(), theta.cos()), dim=-1)
    q_norm, k_norm = [
        Magi2ModalityRMSNorm(128, num_modality=3).cuda() for _ in range(2)
    ]
    ids = torch.arange(rows, device=qkv.device) % 3

    def run(qkv, rope):
        if fused:
            return try_magi2_qk_norm_rope(
                qkv, rope, q_norm.weight, k_norm.weight, ids, q_norm.eps, k_norm.eps
            )
        q, k, _ = qkv.split((4096, 1024, 1024), dim=-1)
        sin, cos = rope.chunk(2, dim=-1)
        q = apply_partial_rope(q_norm(q.view(rows, 32, 128), ids), cos, sin)
        k = apply_partial_rope(k_norm(k.view(rows, 8, 128), ids), cos, sin)
        return q, k

    return marker.do_bench(run, input_args=(qkv, rope))


@marker.parametrize("operator", ["swiglu7", "residual_rmsnorm", "qk_norm_rope"])
@marker.parametrize("rows", [4097, 16385], ci_vals=[4097])
@marker.benchmark("impl", ["eager", "jit"], unit="ms")
def benchmark(operator: str, rows: int, impl: str):
    from sglang.kernels.ops.diffusion.common.magi2_cuda import REFINER_CUDA_CAPS

    if (
        torch.version.cuda is None
        or torch.version.hip is not None
        or not torch.cuda.is_available()
        or torch.cuda.get_device_capability() not in REFINER_CUDA_CAPS
    ):
        return marker.skip(
            "MAGI-2 BF16 refiner fusions require Hopper or Blackwell (SM90+)"
        )

    fused = impl == "jit"
    if operator == "swiglu7":
        x = torch.randn(rows, 21840, device="cuda", dtype=torch.bfloat16)
        fn = try_magi2_swiglu7 if fused else swiglu7_interleaved
        return marker.do_bench(fn, input_args=(x,))
    if operator == "residual_rmsnorm":
        return _residual_rmsnorm(rows, fused)
    return _qk_norm_rope(rows, fused)


if __name__ == "__main__":
    with torch.inference_mode():
        torch.manual_seed(42)
        benchmark.run()
