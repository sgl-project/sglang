# SPDX-License-Identifier: Apache-2.0
"""SM90 routed experts, including input quantization and the final top-k sum.

Rotate experts between graph nodes. The entire weight tensor exceeds L2 but
the subset used by one decode call can be as small as 12 MiB.
"""

from itertools import cycle

import torch

from sglang.kernels.jit.benchmark import marker
from sglang.srt.environ import envs
from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
from sglang.srt.layers.moe.moe_runner.triton import (
    TritonMoeQuantInfo,
    fused_experts_none_to_triton,
)
from sglang.srt.layers.moe.token_dispatcher.standard import StandardDispatchOutput
from sglang.srt.layers.moe.topk import StandardTopKOutput
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(
    est_time=35, stage="base-b-kernel-benchmark", runner_config="1-gpu-large"
)


@marker.parametrize(
    "h,i,k,e",
    [
        (2048, 512, 8, 256),
        (2048, 256, 8, 256),
        (4096, 128, 10, 512),
        (7168, 256, 9, 256),
    ],
    [(2048, 512, 8, 256)],
)
@marker.parametrize("tokens", [1, 2, 4, 8, 16], [1, 8])
@marker.parametrize("shared", [False, True], [False])
@marker.benchmark("provider", ["triton", "opt_in"])
def benchmark(h: int, i: int, k: int, e: int, tokens: int, shared: bool, provider: str):
    if torch.cuda.get_device_capability() != (9, 0):
        marker.skip("SM90 required")
    rng = torch.Generator(device="cuda").manual_seed(42)

    def rand(*shape):
        return torch.randn(*shape, device="cuda", generator=rng, dtype=torch.bfloat16)

    def matrix(n, d):
        w = rand(e, n, d).mul_(64).clamp_(-448, 448).to(torch.float8_e4m3fn)
        scale = torch.full((e, n // 128, d // 128), 1 / (64 * d**0.5), device="cuda")
        return w, scale

    w13, s13 = matrix(2 * i, h)
    w2, s2 = matrix(h, i)
    info = TritonMoeQuantInfo(
        w13_weight=w13,
        w2_weight=w2,
        w13_scale=s13,
        w2_scale=s2,
        use_fp8_w8a8=True,
        block_shape=[128, 128],
    )
    cfg = MoeRunnerConfig(num_experts=e, num_local_experts=e, top_k=k, inplace=False)

    # Exercise both extremes of expert reuse within a call. Advance through
    # a fixed permutation to rotate the active weight blocks between calls.
    permutation = torch.randperm(e, generator=rng, device="cuda", dtype=torch.int32)
    rows = 1 if shared else tokens
    indices = torch.arange(100 * rows * k, device="cuda") % e
    ids = permutation[indices].view(100, rows, k).expand(-1, tokens, -1).contiguous()
    x = rand(100, tokens, h)
    weights = rand(100, tokens, k).float().softmax(-1)
    dispatches = cycle(
        StandardDispatchOutput(a, None, StandardTopKOutput(w, routes, None))
        for a, w, routes in zip(x, weights, ids)
    )

    def run():
        return fused_experts_none_to_triton(next(dispatches), info, cfg).hidden_states

    with (
        get_context().override_server_args(model_path="dummy"),
        get_parallel().override(tp_group=None),
        envs.SGLANG_OPT_HOPPER_BLOCK_FP8_MOE.override(provider == "opt_in"),
    ):
        return marker.do_bench(run, disable_log_bandwidth=True)


if __name__ == "__main__":
    benchmark.run()
