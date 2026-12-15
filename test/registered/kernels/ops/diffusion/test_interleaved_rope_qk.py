# SPDX-License-Identifier: Apache-2.0
"""apply_interleaved_rope_qk (Wan's XPU self-attention RoPE) must match
apply_rotary_embedding on q and k bit for bit. Needs a CUDA or XPU device."""

import sys

import pytest
import torch

from sglang.kernels.ops.diffusion import (
    apply_interleaved_rope_qk,
    apply_rotary_embedding,
    can_use_interleaved_rope_qk,
)
from sglang.test.ci.ci_register import register_cuda_ci, register_xpu_ci

register_cuda_ci(est_time=15, stage="base-b-kernel-unit", runner_config="1-gpu-small")
# backend-specific: Wan's XPU self-attention takes this kernel in place of
# apply_rotary_embedding, so its bit-exactness is checked on XPU too.
register_xpu_ci(est_time=15, suite="extra-test-1-gpu-xpu")


def _device() -> str | None:
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return "xpu"
    return None


DEVICE = _device()
pytestmark = pytest.mark.skipif(DEVICE is None, reason="needs a CUDA or XPU device")


@pytest.mark.parametrize(
    "batch,tokens,heads,head_dim",
    [(1, 1000, 40, 128), (2, 333, 12, 64), (1, 7, 5, 128)],
)
def test_matches_apply_rotary_embedding(batch, tokens, heads, head_dim):
    torch.manual_seed(0)
    q = torch.randn(batch, tokens, heads, head_dim, device=DEVICE, dtype=torch.bfloat16)
    k = torch.randn_like(q)
    angles = torch.rand(tokens, head_dim // 2, device=DEVICE) * 100.0
    cos, sin = angles.cos(), angles.sin()

    q_out, k_out = apply_interleaved_rope_qk(q, k, cos, sin)

    assert torch.equal(q_out, apply_rotary_embedding(q, cos, sin))
    assert torch.equal(k_out, apply_rotary_embedding(k, cos, sin))


def test_unsupported_inputs_fall_back():
    """Shapes the kernel cannot take must report False, so callers keep the
    per-tensor apply_rotary_embedding path instead of asserting."""
    q = torch.empty(1, 16, 4, 96, device=DEVICE, dtype=torch.bfloat16)
    cos = torch.empty(16, 48, device=DEVICE)
    assert not can_use_interleaved_rope_qk(q, q, cos, cos)  # head_size 96
    q = torch.empty(1, 16, 4, 128, device=DEVICE, dtype=torch.bfloat16)
    full = torch.empty(16, 128, device=DEVICE)
    assert not can_use_interleaved_rope_qk(q, q, full, full)  # full-width table
    half = torch.empty(16, 64, device=DEVICE)
    assert not can_use_interleaved_rope_qk(q, q.float(), half, half)  # dtypes differ
    assert not can_use_interleaved_rope_qk(q, q, half.cpu(), half)  # cos on host
    assert not can_use_interleaved_rope_qk(q.cpu(), q.cpu(), half.cpu(), half.cpu())
    for low_rank in (
        torch.empty((), device=DEVICE),
        torch.empty(16, 128, device=DEVICE),
    ):
        assert not can_use_interleaved_rope_qk(low_rank, low_rank, half, half)
    assert not can_use_interleaved_rope_qk(q, q, half[:8], half[:8])  # rows != tokens
    heads_major = torch.empty(1, 4, 16, 128, device=DEVICE).bfloat16().transpose(1, 2)
    assert not can_use_interleaved_rope_qk(heads_major, heads_major, half, half)
    no_heads = torch.empty(1, 16, 0, 128, device=DEVICE, dtype=torch.bfloat16)
    assert not can_use_interleaved_rope_qk(no_heads, no_heads, half, half)
    assert can_use_interleaved_rope_qk(q, q, half, half)


def test_strided_token_rows():
    """q and k as column slices of one fused [tokens, 3 * hidden] projection."""
    tokens, heads, head_dim = 257, 8, 128
    hidden = heads * head_dim
    qkv = torch.randn(1, tokens, 3 * hidden, device=DEVICE, dtype=torch.bfloat16)
    q = qkv[..., :hidden].unflatten(-1, (heads, head_dim))
    k = qkv[..., hidden : 2 * hidden].unflatten(-1, (heads, head_dim))
    angles = torch.rand(tokens, head_dim // 2, device=DEVICE) * 100.0
    cos, sin = angles.cos(), angles.sin()

    q_out, k_out = apply_interleaved_rope_qk(q, k, cos, sin)

    assert torch.equal(q_out, apply_rotary_embedding(q.contiguous(), cos, sin))
    assert torch.equal(k_out, apply_rotary_embedding(k.contiguous(), cos, sin))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
