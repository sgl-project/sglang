# SPDX-License-Identifier: Apache-2.0
"""Cold-L2 benchmark for Pi0.5 fused AdaRMSNorm + gated_residual kernels."""

from __future__ import annotations

import collections
import math

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.benchmark import marker
from sglang.kernels.ops.diffusion import (
    fused_adarms_norm_modulate,
    fused_gated_residual_adarms_norm,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(
    est_time=15, stage="base-b-kernel-benchmark", runner_config="1-gpu-small"
)


def _rotate_outputs(fn, out_bytes: int):
    keep = collections.deque(
        maxlen=min(100, math.ceil(5 * current_arch().l2_cache_bytes / out_bytes) + 1)
    )

    def run(*args):
        out = fn(*args)
        keep.append(out)
        return out

    return run


def _eager_adarms(
    x: torch.Tensor,
    modulation: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    dtype = x.dtype
    variance = torch.mean(torch.square(x.float()), dim=-1, keepdim=True)
    normed = x * torch.rsqrt(variance + eps)
    scale, shift, gate = modulation.chunk(3, dim=-1)
    normed = normed * (1.0 + scale.float()) + shift.float()
    return normed.to(dtype), gate.to(dtype)


def _eager_bridged(
    residual: torch.Tensor,
    update: torch.Tensor,
    prev_gate: torch.Tensor,
    modulation: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    res_out = residual + update * prev_gate
    normed, gate = _eager_adarms(res_out, modulation, eps=eps)
    return res_out, normed, gate


# Pi0.5 Action Expert (gemma_300m: width=1024, action_horizon=50; gemma_2b: width=2048).
# Production bf16 runs keep AdaRMS dense modulation in fp32 (keep_fp32).
@marker.parametrize(
    "case",
    [
        "standalone_b1_s50_d1024",
        "bridged_b1_s50_d1024",
        "standalone_b4_s50_d1024",
        "bridged_b4_s50_d1024",
        "bridged_b8_s50_d1024",
        "bridged_b1_s50_d2048",
    ],
    ["standalone_b1_s50_d1024", "bridged_b1_s50_d1024", "bridged_b4_s50_d1024"],
)
@marker.benchmark("provider", ["eager", "fused"], gate=["fused"])
def benchmark(case: str, provider: str):
    kind, b_s, s_s, d_s = case.split("_")
    batch = int(b_s[1:])
    seq = int(s_s[1:])
    width = int(d_s[1:])
    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(20261207)

    mod = torch.randn(
        batch, 1, 3 * width, device=device, dtype=torch.float32, generator=gen
    )
    if kind == "standalone":
        x = torch.randn(
            batch, seq, width, device=device, dtype=torch.bfloat16, generator=gen
        )
        fn = _eager_adarms if provider == "eager" else fused_adarms_norm_modulate
        out_bytes = (x.numel() + batch * width) * x.element_size()
        return marker.do_bench(_rotate_outputs(fn, out_bytes), input_args=(x, mod))

    residual = torch.randn(
        batch, seq, width, device=device, dtype=torch.bfloat16, generator=gen
    )
    update = torch.randn(
        batch, seq, width, device=device, dtype=torch.bfloat16, generator=gen
    )
    prev_gate = torch.randn(
        batch, 1, width, device=device, dtype=torch.bfloat16, generator=gen
    )
    fn = _eager_bridged if provider == "eager" else fused_gated_residual_adarms_norm
    out_bytes = (2 * residual.numel() + batch * width) * residual.element_size()
    return marker.do_bench(
        _rotate_outputs(fn, out_bytes),
        input_args=(residual, update, prev_gate, mod),
    )


if __name__ == "__main__":
    benchmark.run()
