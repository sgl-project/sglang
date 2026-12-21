# SPDX-License-Identifier: Apache-2.0
"""rmsnorm_interleaved_rope_qk on ROCm must match the unfused path it replaces in
Wan's self-attention there, aiter's rms_norm on q and k then rope_cached_2c_fwd_inplace
(GPT-J), up to rare one-ulp flips of the normalized value from the sum-of-squares order.
Needs a ROCm device with aiter."""

import sys

import pytest
import torch

from sglang.kernels.ops.diffusion import (
    can_use_rmsnorm_interleaved_rope_qk,
    rmsnorm_interleaved_rope_qk,
)
from sglang.multimodal_gen.test.quality_tier_admission import (
    assert_error_no_worse_than_reference,
    assert_special_values_match,
)
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=15, stage="base-a-jit-kernel-unit", runner_config="amd")

DEVICE = "cuda"
pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is None,
    reason="compares against aiter's ROCm rms_norm and RoPE",
)

EPS = 1e-6


def _aiter_ops():
    try:
        from aiter import rms_norm
        from aiter.ops.rope import rope_cached_2c_fwd_inplace
    except ImportError:
        pytest.skip("needs aiter")
    return rms_norm, rope_cached_2c_fwd_inplace


def _unfused(q, k, wq, wk, cos, sin, heads, head_dim):
    """Wan's ROCm path: RMSNorm.forward_aiter on q and k, then the in-place GPT-J RoPE."""
    rms_norm, rope_cached_2c_fwd_inplace = _aiter_ops()
    hidden = heads * head_dim
    q_n, k_n = (
        rms_norm(x.reshape(-1, hidden).contiguous(), w.to(x.dtype), EPS)
        for x, w in ((q, wq), (k, wk))
    )
    tokens = q_n.shape[0]
    q_sbhd = q_n.view(tokens, 1, heads, head_dim)
    k_sbhd = k_n.view(tokens, 1, heads, head_dim)
    rows = cos.shape[0]
    cos_sbhd = cos.repeat(tokens // rows, 1).view(tokens, 1, 1, -1)
    sin_sbhd = sin.repeat(tokens // rows, 1).view(tokens, 1, 1, -1)
    rope_cached_2c_fwd_inplace(q_sbhd, k_sbhd, cos_sbhd, sin_sbhd, 1, True, False)
    shape = (*q.shape[:-1], heads, head_dim)
    return q_sbhd.view(shape), k_sbhd.view(shape)


def _inputs(batch, tokens, heads, head_dim, seed):
    generator = torch.Generator(device=DEVICE).manual_seed(seed)
    hidden = heads * head_dim

    def randn(*shape):
        return torch.randn(*shape, device=DEVICE, generator=generator)

    q = (randn(batch, tokens, hidden) * 3).to(torch.bfloat16)
    k = (randn(batch, tokens, hidden) * 3).to(torch.bfloat16)
    wq = (1 + 0.3 * randn(hidden)).to(torch.bfloat16)
    wk = (1 + 0.3 * randn(hidden)).to(torch.bfloat16)
    angles = torch.rand(tokens, head_dim // 2, device=DEVICE, generator=generator)
    return q, k, wq, wk, (angles * 100).cos(), (angles * 100).sin()


def _assert_matches(out, ref, max_flip_fraction=1e-4):
    # One-ulp flips of the normalized value only; everything else is exact.
    assert (out != ref).float().mean().item() < max_flip_fraction
    torch.testing.assert_close(out.float(), ref.float(), atol=0.07, rtol=0.02)


@pytest.mark.parametrize(
    "batch,tokens,heads,head_dim",
    [(1, 1000, 40, 128), (2, 333, 12, 64), (1, 7, 5, 128)],
)
def test_matches_aiter_rmsnorm_then_rope(batch, tokens, heads, head_dim):
    q, k, wq, wk, cos, sin = _inputs(batch, tokens, heads, head_dim, seed=0)

    q_out, k_out = rmsnorm_interleaved_rope_qk(q, k, wq, wk, EPS, cos, sin, head_dim)

    q_ref, k_ref = _unfused(q, k, wq, wk, cos, sin, heads, head_dim)
    assert q_out.shape == q_ref.shape == (batch, tokens, heads, head_dim)
    _assert_matches(q_out, q_ref)
    _assert_matches(k_out, k_ref)


def _rmsnorm_rope_fp64(x, weight, cos, sin, heads, head_dim):
    xd = x.double()
    y = xd * torch.rsqrt(xd.pow(2).mean(-1, keepdim=True) + EPS) * weight.double()
    y = y.unflatten(-1, (heads, head_dim))
    y1, y2 = y[..., 0::2], y[..., 1::2]
    c, s = cos.double()[:, None, :], sin.double()[:, None, :]
    return torch.stack((y1 * c - y2 * s, y1 * s + y2 * c), dim=-1).flatten(-2)


def test_lossless_tier_admission():
    """Scored against fp64 norm + RoPE, the fused kernel is no worse than aiter's
    unfused path, unbiased, and keeps its NaN / Inf behavior."""
    tokens, heads, head_dim = 2048, 40, 128
    q, k, wq, wk, cos, sin = _inputs(1, tokens, heads, head_dim, seed=1)
    q, k = q[0], k[0]
    q[:, ::97] *= 8
    k[:, ::97] *= 8

    def unfused(q, k):
        return torch.cat(_unfused(q, k, wq, wk, cos, sin, heads, head_dim))

    def fused(q, k):
        return torch.cat(
            rmsnorm_interleaved_rope_qk(q, k, wq, wk, EPS, cos, sin, head_dim)
        )

    reference = torch.cat(
        [
            _rmsnorm_rope_fp64(x, w, cos, sin, heads, head_dim)
            for x, w in ((q, wq), (k, wk))
        ]
    )
    assert_error_no_worse_than_reference(
        reference_fp64=reference,
        baseline=unfused(q, k),
        candidate=fused(q, k),
        label="rmsnorm_interleaved_rope_qk",
    )

    nan_q, inf_k = q.clone(), k.clone()
    nan_q[3, 5] = float("nan")
    inf_k[7, 11] = float("inf")
    assert_special_values_match(
        baseline=unfused,
        candidate=fused,
        cases={"nan": (nan_q, k), "inf": (q, inf_k)},
        label="rmsnorm_interleaved_rope_qk",
    )


def test_strided_token_rows_of_fused_qkv():
    """q and k as column slices of one fused [tokens, 3 * hidden] projection, as
    Wan's packed QKV GEMM produces them."""
    tokens, heads, head_dim = 257, 40, 128
    hidden = heads * head_dim
    q, _, wq, wk, cos, sin = _inputs(1, tokens, heads, head_dim, seed=2)
    qkv = torch.randn(1, tokens, 3 * hidden, device=DEVICE, dtype=torch.bfloat16)
    q, k = qkv[..., :hidden], qkv[..., hidden : 2 * hidden]
    assert can_use_rmsnorm_interleaved_rope_qk(q, k, wq, wk, cos, sin, head_dim)

    q_out, k_out = rmsnorm_interleaved_rope_qk(q, k, wq, wk, EPS, cos, sin, head_dim)

    q_ref, k_ref = _unfused(q, k, wq, wk, cos, sin, heads, head_dim)
    _assert_matches(q_out, q_ref)
    _assert_matches(k_out, k_ref)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
