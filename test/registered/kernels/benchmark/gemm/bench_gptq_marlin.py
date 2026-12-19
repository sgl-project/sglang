"""Dense W4A16 (AWQ uint4, group 128) Marlin GEMM at decode batch sizes, on public layer shapes."""

import torch
from sgl_kernel.scalar_type import scalar_types

from sglang.kernels.jit.benchmark import marker
from sglang.kernels.ops.gemm.gptq_marlin import gptq_marlin_gemm
from sglang.srt.layers.quantization.marlin_utils import (
    marlin_make_workspace,
    should_use_atomic_add_reduce,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_marlin_utils import awq_marlin_quantize

register_cuda_ci(
    est_time=30, stage="base-b-kernel-benchmark", runner_config="1-gpu-large"
)

# (N, K) of qkv_proj, o_proj, gate_up_proj and down_proj at TP1
SHAPES = {
    "llama3-8b": [(6144, 4096), (4096, 4096), (28672, 4096), (4096, 14336)],
    "qwen3-32b": [(10240, 5120), (5120, 8192), (51200, 5120), (5120, 25600)],
}
NK_FULL = [nk for shapes in SHAPES.values() for nk in shapes]
NK_CI = [(4096, 4096), (28672, 4096)]


def _marlin(a, q, s, zp, workspace):
    m, k = a.shape
    n = s.shape[1]
    atomic = should_use_atomic_add_reduce(m, n, k, a.device, a.dtype)
    return gptq_marlin_gemm(
        a=a,
        c=None,
        b_q_weight=q,
        b_scales=s,
        global_scale=None,
        b_zeros=zp,
        g_idx=None,
        perm=None,
        workspace=workspace,
        b_q_type=scalar_types.uint4,
        size_m=m,
        size_n=n,
        size_k=k,
        use_atomic_add=atomic,
        use_fp32_reduce=True,
    )


@marker.parametrize("n,k", NK_FULL, NK_CI)
@marker.parametrize("m", [1, 16, 32, 48, 64, 128], [16, 64])
@marker.benchmark("impl", ["marlin"])
def benchmark(n: int, k: int, m: int, impl: str):
    w = torch.randn((k, n), dtype=torch.float16, device="cuda") * 0.02
    _, q, s, zp = awq_marlin_quantize(w, scalar_types.uint4, 128)
    a = torch.randn((m, k), dtype=torch.float16, device="cuda")
    workspace = marlin_make_workspace(a.device)
    return marker.do_bench(
        _marlin,
        input_args=(a, q, s, zp, workspace),
        # the workspace holds the split-K locks, which every call resets
        graph_clone_args=(0, 1, 2, 3),
        memory_args=(a, q, s, zp),
    )


if __name__ == "__main__":
    benchmark.run()
