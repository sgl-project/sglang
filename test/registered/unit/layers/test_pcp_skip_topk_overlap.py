"""Tests for zero-math-error split MRoPE used by skip-topk early CP KV gather."""

from __future__ import annotations

import sys

import pytest
import torch

from sglang.srt.layers.rotary_embedding.mrope import MRotaryEmbedding
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=120, stage="base-b-kernel-unit", runner_config="1-gpu-small")

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


@pytest.mark.parametrize("num_tokens", [1, 64, 4096])
@pytest.mark.parametrize("num_heads", [8, 64])
def test_mrope_forward_single_triton_bit_exact(num_tokens, num_heads):
    """Rotating k_pe and q_pe separately via forward_single_triton is bit-exact vs joint."""
    head_dim = 64
    mrope = MRotaryEmbedding(
        head_size=head_dim,
        rotary_dim=head_dim,
        max_position_embeddings=8192,
        base=8000000.0,
        is_neox_style=False,
        dtype=torch.bfloat16,
        mrope_section=[8, 12, 12],
        mrope_interleaved_glm=True,
    ).to("cuda")
    g = torch.Generator(device="cuda").manual_seed(500 + num_tokens + num_heads)
    q_pe = torch.randn(num_tokens, num_heads, head_dim, device="cuda", generator=g).to(
        torch.bfloat16
    )
    k_pe = torch.randn(num_tokens, 1, head_dim, device="cuda", generator=g).to(
        torch.bfloat16
    )
    positions = torch.randint(0, 8192, (3, num_tokens), device="cuda", generator=g)

    q_ref, k_ref = mrope.forward_triton(positions, q_pe.clone(), k_pe.clone())
    k_only = mrope.forward_single_triton(positions, k_pe)
    q_only = mrope.forward_single_triton(positions, q_pe)
    assert torch.equal(k_only, k_ref)
    assert torch.equal(q_only, q_ref)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
