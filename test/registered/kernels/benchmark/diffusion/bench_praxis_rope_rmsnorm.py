"""Cold-L2 benchmark for Praxis-1 fused RoPE + RMSNorm + head-transpose."""

import collections
import math

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.benchmark import marker
from sglang.kernels.ops.diffusion import (
    praxis_qk_rope_rmsnorm,
    praxis_rope_rmsnorm,
)
from sglang.multimodal_gen.runtime.models.dits.praxis_layers import Fp32RMSNorm
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels.praxis import (
    aten_rms_norm,
    eager_expert_qk,
    eager_gated_qk,
    praxis_rope_table,
)

register_cuda_ci(
    est_time=15, stage="base-b-kernel-benchmark", runner_config="1-gpu-small"
)

_EXPERT_HEADS = 16


def _rotate_outputs(fn, out_bytes: int):
    # marker rotates inputs only, so every captured call would rewrite one L2-resident
    # output; keeping recent outputs alive spreads the writes over 5x L2 (marker's margin).
    keep = collections.deque(
        maxlen=min(100, math.ceil(5 * current_arch().l2_cache_bytes / out_bytes) + 1)
    )

    def run(*args):
        out = fn(*args)
        keep.append(out)
        return out

    return run


# Praxis-1 DROID token counts with a 20-token prompt: the encoder sees 1298 tokens on
# a session's first call and 3482 later, the decoder 8740, the action expert 30 queries.
@marker.parametrize(
    "case",
    [
        "qk_1298",
        "qk_3482",
        "qk_8740",
        "expert_q_30",
        "expert_kv_1298",
        "expert_kv_3482",
    ],
    ["qk_3482", "expert_kv_3482"],
)
@marker.benchmark("provider", ["eager", "fused"], gate=["fused"])
def benchmark(case: str, provider: str):
    kind, tokens_s = case.rsplit("_", 1)
    tokens = int(tokens_s)
    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(20261206)

    if kind == "qk":
        q = torch.randn(
            1, tokens, 24 * 128, device=device, dtype=torch.bfloat16, generator=gen
        )
        k = torch.randn(
            1, tokens, 8 * 128, device=device, dtype=torch.bfloat16, generator=gen
        )
        rope = praxis_rope_table(1, tokens, 128, device)
        q_norm, k_norm = (
            Fp32RMSNorm(128)
            .to(device=device, dtype=torch.bfloat16)
            .requires_grad_(False)
            for _ in range(2)
        )
        if provider == "eager":
            fn = lambda q, k, rope: eager_gated_qk(q, k, rope, q_norm, k_norm)
        else:
            fn = lambda q, k, rope: praxis_qk_rope_rmsnorm(
                q, k, rope, q_norm.weight, k_norm.weight
            )
        out_bytes = (q.numel() + k.numel()) * q.element_size()
        with aten_rms_norm():
            return marker.do_bench(
                _rotate_outputs(fn, out_bytes), input_args=(q, k, rope)
            )

    width = _EXPERT_HEADS * 64
    if kind == "expert_q":
        x = torch.randn(
            1, tokens, width, device=device, dtype=torch.bfloat16, generator=gen
        )
    else:
        # The K half of to_kv(...).chunk(2, dim=-1), read in place through its strides.
        kv = torch.randn(
            1, tokens, 2 * width, device=device, dtype=torch.bfloat16, generator=gen
        )
        x, _ = kv.chunk(2, dim=-1)
    rope = praxis_rope_table(1, tokens, 64, device)
    if provider == "eager":
        fn = lambda x, rope: eager_expert_qk(x, rope, _EXPERT_HEADS)
    else:
        fn = praxis_rope_rmsnorm
    out_bytes = x.numel() * x.element_size()
    return marker.do_bench(_rotate_outputs(fn, out_bytes), input_args=(x, rope))


if __name__ == "__main__":
    benchmark.run()
