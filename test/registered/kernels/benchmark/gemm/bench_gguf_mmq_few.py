"""Compare Q4_K MMQ-Few with the existing MMVQ and MMQ paths for N=4096."""

import torch
from gguf import GGMLQuantizationType as Q

from sglang.kernels.jit.benchmark import marker
from sglang.kernels.ops.gemm.gguf_mmq_few import can_use_gguf_mmq_few, gguf_mmq_few
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels.gguf import packed_weight

register_cuda_ci(
    est_time=20, stage="base-b-kernel-benchmark", runner_config="1-gpu-small"
)


@marker.parametrize("rows", [4, 8, 16, 24], [4, 8])
@marker.parametrize(
    "dtype", [torch.float16, torch.bfloat16, torch.float32], [torch.bfloat16]
)
@marker.benchmark("provider", ["mmq_few", "stock"], gate=[])
def benchmark(rows, dtype, provider):
    from sgl_kernel.quantization import ggml_mul_mat_a8, ggml_mul_mat_vec_a8

    x = torch.randn(rows, 4096, device="cuda", dtype=dtype)
    w = torch.from_numpy(packed_weight(Q.Q4_K, 4096, 4096, 42)).cuda()
    if not can_use_gguf_mmq_few(x, w, Q.Q4_K):
        marker.skip("MMQ-Few unavailable for this configuration")
    if provider == "mmq_few":
        return marker.do_bench(gguf_mmq_few, input_args=(x, w, Q.Q4_K))
    op = ggml_mul_mat_vec_a8 if rows <= 6 else ggml_mul_mat_a8
    return marker.do_bench(op, input_args=(w, x, Q.Q4_K, w.shape[0]))


if __name__ == "__main__":
    benchmark.run()
