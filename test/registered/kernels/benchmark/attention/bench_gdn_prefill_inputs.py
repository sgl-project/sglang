"""gdn_prefill_inputs against the unfused conv, SiLU, L2 norm, and gate chain."""

from functools import partial

import torch
import torch.nn.functional as F

from sglang.kernels.jit.benchmark import marker
from sglang.kernels.ops.attention.fla.l2norm import l2norm_fwd
from sglang.kernels.ops.attention.gdn_prefill_inputs import gdn_prefill_inputs
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(
    est_time=30, stage="base-b-kernel-benchmark", runner_config="1-gpu-small"
)

NUM_K, NUM_V, HEAD_DIM = 16, 32, 128
CHANNELS = (2 * NUM_K + NUM_V) * HEAD_DIM
GATES = CHANNELS + NUM_V * HEAD_DIM


def _unfused(proj, conv_weight, a_log, dt_bias, length, tail):
    rows = proj.shape[0]
    conv = F.conv1d(
        proj[:, :CHANNELS].float().T.unsqueeze(0),
        conv_weight.unsqueeze(1),
        padding=3,
        groups=CHANNELS,
    )[0, :, :rows].T
    q, k, v = (
        x.reshape(1, rows, -1, HEAD_DIM)
        for x in F.silu(conv)
        .bfloat16()
        .split([NUM_K * HEAD_DIM, NUM_K * HEAD_DIM, NUM_V * HEAD_DIM], dim=-1)
    )
    b, a = proj[:, GATES : GATES + NUM_V], proj[:, GATES + NUM_V :]
    decay = -a_log.exp() * F.softplus(a.float() + dt_bias)
    q, k = (l2norm_fwd(x.contiguous()) for x in (q, k))
    return q, k, v, decay.exp(), b.float().sigmoid()


FN_MAP = {
    "jit": partial(gdn_prefill_inputs, num_k_heads=NUM_K, num_v_heads=NUM_V),
    "unfused": _unfused,
}


@marker.parametrize("rows", [128, 1024, 2560, 4096], ci_vals=[1024])
@marker.benchmark("impl", ["jit", "unfused"], gate=["jit"])
def benchmark(rows: int, impl: str):
    proj = torch.randn(rows, GATES + 2 * NUM_V, device="cuda").bfloat16()
    conv_weight = torch.randn(CHANNELS, 4, device="cuda")
    a_log, dt_bias = (torch.randn(NUM_V, device="cuda") for _ in range(2))
    length = torch.tensor([rows], dtype=torch.int32, device="cuda")
    tail = torch.zeros(CHANNELS, 3, device="cuda", dtype=torch.bfloat16)
    return marker.do_bench(
        FN_MAP[impl], input_args=(proj, conv_weight, a_log, dt_bias, length, tail)
    )


if __name__ == "__main__":
    benchmark.run()
