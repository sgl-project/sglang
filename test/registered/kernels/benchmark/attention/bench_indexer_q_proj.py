"""Cold-L2 latency of the GLM-5 DSA indexer q path at decode / verify sizes: the separate ops
(wq_b GEMM, head-gate projection, Hadamard, FP8 quant + gate product) vs indexer_q_proj.

Shapes: GLM-5.3 indexer (32 heads x 128, q_lora 1536, hidden 4096); M = verify rows.
"""

import torch
import torch.nn.functional as F

from sglang.kernels.jit.benchmark import marker
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(
    est_time=30, stage="base-b-kernel-benchmark", runner_config="1-gpu-b200"
)

H, D, K, HIDDEN = 32, 128, 1536, 4096


def separate(q, x, wq_b, wg):
    from sglang.kernels.ops.attention.dsa.head_gate import indexer_q_quant_head_gate
    from sglang.kernels.ops.quantization.hadamard import hadamard_transform

    query = F.linear(q, wq_b).view(-1, H, D)
    gate = F.linear(x.float(), wg) * H**-0.5
    query = hadamard_transform(query, scale=D**-0.5)
    return indexer_q_quant_head_gate(
        query.contiguous(),
        gate,
        D**-0.5,
        "ue8m0",
        bf16_head_gate=False,
        gate_scale=1.0,
    )


def fused(q, x, wq_b, wg):
    from sglang.kernels.ops.attention.dsa.indexer_q_proj import indexer_q_proj

    return indexer_q_proj(q, x, wq_b, wg, D**-0.5, "ue8m0")


def measure(m, provider):
    q = torch.randn(m, K, device="cuda").bfloat16()
    x = torch.randn(m, HIDDEN, device="cuda").bfloat16()
    wq_b = (torch.randn(H * D, K, device="cuda") * 0.02).bfloat16()
    wg = torch.randn(H, HIDDEN, device="cuda") * 0.02
    fn = fused if provider == "fused" else separate
    # The 12.6 MB wq_b and 0.5 MB weights_proj rotate with the inputs (one layer's weights
    # per call, as in serving).
    return marker.do_bench(
        fn,
        input_args=(q, x, wq_b, wg),
        graph_clone_args="all",
        disable_log_bandwidth=True,
    )


@marker.parametrize("m", [1, 2, 6, 12, 16], [1, 6])
@marker.benchmark("provider", ["separate", "fused"])
def benchmark(m, provider):
    return measure(m, provider)


if __name__ == "__main__":
    benchmark.run()
