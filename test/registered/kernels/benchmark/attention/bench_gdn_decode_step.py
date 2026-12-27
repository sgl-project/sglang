# SPDX-License-Identifier: Apache-2.0
import torch

from sglang.kernels.jit.benchmark import marker
from sglang.kernels.ops.attention.fla.fused_recurrent import (
    fused_recurrent_gated_delta_rule_packed_decode,
)
from sglang.kernels.ops.attention.gdn_decode_step import gdn_decode_step
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(
    est_time=20, stage="base-b-kernel-benchmark", runner_config="1-gpu-large"
)


# The state is read and written once: 4.2 MB at 32 heads is 1.0 us at the 4.4 TB/s an H200 streams.
@marker.parametrize("hk,hv", [(16, 32), (8, 16), (4, 8)], ci_vals=[(16, 32)])
@marker.benchmark("impl", ["jit", "triton"], gate=["jit"])
def benchmark(hk: int, hv: int, impl: str):
    proj = torch.randn(1, 256 * (hk + hv) + 2 * hv, device="cuda").bfloat16()
    a_log, dt_bias = (torch.randn(hv, device="cuda") for _ in range(2))
    norm = torch.randn(128, device="cuda")
    state = torch.randn(1, hv, 128, 128, device="cuda")
    if impl == "jit":
        return marker.do_bench(
            gdn_decode_step, input_args=(proj, a_log, dt_bias, norm, state, hk)
        )
    index = torch.zeros(1, dtype=torch.long, device="cuda")
    out = torch.empty(1, 1, hv, 128, device="cuda", dtype=torch.bfloat16)
    qkv, _, b, a = proj.split([(2 * hk + hv) * 128, hv * 128, hv, hv], dim=-1)

    def run(qkv, a, b, a_log, dt_bias, state, out):
        fused_recurrent_gated_delta_rule_packed_decode(
            qkv, a, b, a_log, dt_bias, 128**-0.5, state, out, index, True
        )

    return marker.do_bench(
        run,
        input_args=(qkv.clone(), a.clone(), b.clone(), a_log, dt_bias, state, out),
        memory_output=None,
    )


if __name__ == "__main__":
    with torch.inference_mode():
        benchmark.run()
