# SPDX-License-Identifier: Apache-2.0
import torch
import torch.nn.functional as F

from sglang.kernels.jit.benchmark import marker
from sglang.kernels.ops.attention.gqa_gated_decode import gqa_gated_decode
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(
    est_time=30, stage="base-b-kernel-benchmark", runner_config="1-gpu-large"
)


# The floor is the cached rows: 4 key heads times 4096 rows of 1 KB is 3.8 us at the 4.4 TB/s an H200 streams.
@marker.parametrize("heads,kv", [(16, 4), (4, 1)], ci_vals=[(16, 4)])
@marker.parametrize("length", [512, 2048, 4095], ci_vals=[2048])
@marker.benchmark("impl", ["jit", "sdpa"], gate=["jit"])
def benchmark(heads: int, kv: int, length: int, impl: str):
    k, v = (
        torch.randn(1, kv, 4096, 256, device="cuda", dtype=torch.bfloat16)
        for _ in range(2)
    )
    if impl == "sdpa":
        q = torch.randn(1, heads, 1, 256, device="cuda", dtype=torch.bfloat16)

        def sdpa(q, k, v):
            return F.scaled_dot_product_attention(
                q, k[:, :, :length], v[:, :, :length], enable_gqa=True
            )

        return marker.do_bench(sdpa, input_args=(q, k, v))
    proj = torch.randn(1, 512 * (heads + kv), device="cuda", dtype=torch.bfloat16)
    norm = torch.randn(256, device="cuda")
    cos, sin = torch.randn(2, 1, 32, device="cuda").unbind(0)
    slot = torch.tensor([length], device="cuda")

    def run(proj, k, v):
        return gqa_gated_decode(proj, norm, norm, cos, sin, k, v, slot, 1e-6)

    return marker.do_bench(run, input_args=(proj, k, v))


if __name__ == "__main__":
    with torch.inference_mode():
        benchmark.run()
