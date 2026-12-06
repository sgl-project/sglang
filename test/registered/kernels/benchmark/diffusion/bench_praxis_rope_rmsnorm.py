"""Cold-L2 benchmark for Praxis-1 fused RoPE + RMSNorm + head-transpose."""

import torch

from sglang.kernels.jit.benchmark import marker
from sglang.kernels.ops.diffusion import (
    praxis_qk_rope_rmsnorm,
    praxis_rope_rmsnorm,
)
from sglang.multimodal_gen.runtime.models.dits.praxis_layers import (
    Fp32RMSNorm,
    RotaryEmbedding,
    apply_rope,
    rms_norm,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(
    est_time=15, stage="base-b-kernel-benchmark", runner_config="1-gpu-small"
)


def _rope_table(b: int, s: int, head_dim: int, device: torch.device) -> torch.Tensor:
    rope = RotaryEmbedding(
        dim=head_dim,
        effective_dim=min(64, head_dim),
        base=26_000_000,
        table_size=1_000_000,
    )
    positions = torch.arange(s, device=device, dtype=torch.int64)[None].expand(b, -1)
    return rope(positions)


def _eager_gated_qk(q, k, rope, q_norm, k_norm):
    b, s, _ = q.shape
    qh = q.reshape(b, s, -1, 128).permute(0, 2, 1, 3)
    kh = k.reshape(b, s, -1, 128).permute(0, 2, 1, 3)
    return q_norm(apply_rope(qh, rope)), k_norm(apply_rope(kh, rope))


def _eager_expert_qk(x, rope, heads):
    b, s, _ = x.shape
    xh = x.view(b, s, heads, 64).transpose(1, 2)
    return rms_norm(apply_rope(xh, rope))


@marker.parametrize(
    "case",
    ["qk_1024", "qk_2048", "qk_4096", "expert_33", "expert_1024", "expert_2048"],
    ["qk_1024", "expert_1024"],
)
@marker.benchmark("provider", ["eager", "fused"], gate=["fused"])
def benchmark(case: str, provider: str):
    op, tokens_s = case.split("_")
    tokens = int(tokens_s)
    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(20261206)

    if op == "qk":
        hq, hkv = 24, 8
        q = torch.randn(
            1, tokens, hq * 128, device=device, dtype=torch.bfloat16, generator=gen
        )
        k = torch.randn(
            1, tokens, hkv * 128, device=device, dtype=torch.bfloat16, generator=gen
        )
        rope = _rope_table(1, tokens, 128, device)
        q_norm = (
            Fp32RMSNorm(128)
            .to(device=device, dtype=torch.bfloat16)
            .requires_grad_(False)
        )
        k_norm = (
            Fp32RMSNorm(128)
            .to(device=device, dtype=torch.bfloat16)
            .requires_grad_(False)
        )
        if provider == "eager":
            fn = lambda q, k, rope: _eager_gated_qk(q, k, rope, q_norm, k_norm)
        else:
            fn = lambda q, k, rope: praxis_qk_rope_rmsnorm(
                q, k, rope, q_norm.weight, k_norm.weight
            )
        return marker.do_bench(fn, input_args=(q, k, rope))

    heads = 16
    kv = torch.randn(
        1, tokens, 2 * heads * 64, device=device, dtype=torch.bfloat16, generator=gen
    )
    k_strided, _ = kv.chunk(2, dim=-1)
    rope = _rope_table(1, tokens, 64, device)
    if provider == "eager":
        fn = lambda x, rope: _eager_expert_qk(x, rope, heads)
    else:
        fn = praxis_rope_rmsnorm
    return marker.do_bench(fn, input_args=(k_strided, rope))


if __name__ == "__main__":
    benchmark.run()
