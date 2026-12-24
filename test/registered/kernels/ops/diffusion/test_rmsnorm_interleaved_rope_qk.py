# SPDX-License-Identifier: Apache-2.0
"""rmsnorm_interleaved_rope_qk (Wan's XPU q/k RMSNorm across heads fused with the
interleaved RoPE) must match the unfused path it replaces on XPU, sgl-kernel-xpu's
rmsnorm then apply_interleaved_rope_qk, and an fp32 RMSNorm rounded to bf16 then
apply_rotary_embedding, up to rare one-ulp flips from the sum-of-squares order.
Needs an XPU device."""

import sys

import pytest
import torch

from sglang.kernels.ops.diffusion import (
    apply_interleaved_rope_qk,
    apply_rotary_embedding,
    can_use_rmsnorm_interleaved_rope_qk,
    rmsnorm_interleaved_rope_qk,
)
from sglang.multimodal_gen.test.quality_tier_admission import (
    assert_error_no_worse_than_reference,
    assert_special_values_match,
)
from sglang.test.ci.ci_register import register_xpu_ci

register_xpu_ci(est_time=15, suite="extra-test-1-gpu-xpu")

DEVICE = "xpu"
pytestmark = pytest.mark.skipif(
    not (hasattr(torch, "xpu") and torch.xpu.is_available()),
    reason="needs an XPU device",
)

EPS = 1e-6


def _sgl_kernel_rmsnorm():
    try:
        from sgl_kernel import rmsnorm
    except ImportError:
        return None
    return rmsnorm


def _reference(x, weight, cos, sin, heads, head_dim):
    xf = x.float()
    y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + EPS) * weight.float()
    y = y.to(x.dtype).unflatten(-1, (heads, head_dim))
    return apply_rotary_embedding(y, cos, sin)


def _assert_matches(out, ref, max_flip_fraction=1e-3):
    # One-ulp flips of the normalized value only; everything else is exact.
    assert (out != ref).float().mean().item() < max_flip_fraction
    torch.testing.assert_close(out.float(), ref.float(), atol=0.07, rtol=0.02)


@pytest.mark.parametrize("weight_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize(
    "batch,tokens,heads,head_dim",
    [(1, 1000, 40, 128), (2, 333, 12, 64), (1, 7, 5, 128)],
)
def test_matches_rmsnorm_then_rope(batch, tokens, heads, head_dim, weight_dtype):
    torch.manual_seed(0)
    hidden = heads * head_dim
    q = (torch.randn(batch, tokens, hidden, device=DEVICE) * 3).to(torch.bfloat16)
    k = (torch.randn_like(q, dtype=torch.float32) * 3).to(torch.bfloat16)
    wq = (1 + 0.3 * torch.randn(hidden, device=DEVICE)).to(weight_dtype)
    wk = (1 + 0.3 * torch.randn(hidden, device=DEVICE)).to(weight_dtype)
    angles = torch.rand(tokens, head_dim // 2, device=DEVICE) * 100.0
    cos, sin = angles.cos(), angles.sin()

    q_out, k_out = rmsnorm_interleaved_rope_qk(q, k, wq, wk, EPS, cos, sin, head_dim)

    assert q_out.shape == (batch, tokens, heads, head_dim)
    _assert_matches(q_out, _reference(q, wq, cos, sin, heads, head_dim))
    _assert_matches(k_out, _reference(k, wk, cos, sin, heads, head_dim))


@pytest.mark.parametrize(
    "batch,tokens,heads,head_dim",
    [(1, 1000, 40, 128), (2, 333, 12, 64), (1, 7, 5, 128)],
)
def test_matches_sgl_kernel_rmsnorm_then_interleaved_rope(
    batch, tokens, heads, head_dim
):
    """The unfused XPU path of Wan's self-attention: RMSNorm.forward_xpu
    (sgl-kernel-xpu rmsnorm over [tokens, hidden]) on q and k, then
    apply_interleaved_rope_qk, with Wan's bf16 norm weights."""
    rmsnorm = _sgl_kernel_rmsnorm()
    if rmsnorm is None:
        pytest.skip("needs sgl-kernel-xpu's rmsnorm")
    torch.manual_seed(1)
    hidden = heads * head_dim
    q = (torch.randn(batch, tokens, hidden, device=DEVICE) * 3).to(torch.bfloat16)
    k = (torch.randn_like(q, dtype=torch.float32) * 3).to(torch.bfloat16)
    wq = (1 + 0.3 * torch.randn(hidden, device=DEVICE)).to(torch.bfloat16)
    wk = (1 + 0.3 * torch.randn(hidden, device=DEVICE)).to(torch.bfloat16)
    angles = torch.rand(tokens, head_dim // 2, device=DEVICE) * 100.0
    cos, sin = angles.cos(), angles.sin()

    q_out, k_out = rmsnorm_interleaved_rope_qk(q, k, wq, wk, EPS, cos, sin, head_dim)

    q_ref, k_ref = (
        rmsnorm(x.reshape(-1, hidden), w, EPS).view(batch, tokens, heads, head_dim)
        for x, w in ((q, wq), (k, wk))
    )
    q_ref, k_ref = apply_interleaved_rope_qk(q_ref, k_ref, cos, sin)
    # measured on Intel XPU: ~6e-6 of the elements differ, by one bf16 ulp
    _assert_matches(q_out, q_ref, max_flip_fraction=1e-4)
    _assert_matches(k_out, k_ref, max_flip_fraction=1e-4)


def _dit_rows(tokens, hidden, seed):
    """BF16 rows with the outlier channels a DiT block carries."""
    generator = torch.Generator(device=DEVICE).manual_seed(seed)
    x = torch.randn(tokens, hidden, device=DEVICE, generator=generator) * 3
    x[:, ::97] *= 8.0
    return x.to(torch.bfloat16)


def _rmsnorm_rope_fp64(x, weight, cos, sin, heads, head_dim):
    xd = x.double()
    y = xd * torch.rsqrt(xd.pow(2).mean(-1, keepdim=True) + EPS) * weight.double()
    y = y.unflatten(-1, (heads, head_dim))
    y1, y2 = y[..., 0::2], y[..., 1::2]
    c, s = cos.double()[:, None, :], sin.double()[:, None, :]
    return torch.stack((y1 * c - y2 * s, y1 * s + y2 * c), dim=-1).flatten(-2)


def test_lossless_tier_admission():
    """Scored against fp64 norm + RoPE, the fused kernel is no worse than the
    unfused XPU path, unbiased, and keeps its NaN / Inf behavior."""
    rmsnorm = _sgl_kernel_rmsnorm()
    if rmsnorm is None:
        pytest.skip("needs sgl-kernel-xpu's rmsnorm")
    tokens, heads, head_dim = 2048, 40, 128
    hidden = heads * head_dim
    q, k = _dit_rows(tokens, hidden, 0), _dit_rows(tokens, hidden, 1)
    wq = (1 + 0.3 * torch.randn(hidden, device=DEVICE)).to(torch.bfloat16)
    wk = (1 + 0.3 * torch.randn(hidden, device=DEVICE)).to(torch.bfloat16)
    angles = torch.rand(tokens, head_dim // 2, device=DEVICE) * 100.0
    cos, sin = angles.cos(), angles.sin()

    def unfused(q, k):
        q, k = (
            rmsnorm(x.reshape(-1, hidden), w, EPS).view(-1, heads, head_dim)
            for x, w in ((q, wq), (k, wk))
        )
        return torch.cat(apply_interleaved_rope_qk(q, k, cos, sin))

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


def test_rmsnorm_rope_strided_token_rows():
    """q and k as column slices of one fused [tokens, 3 * hidden] projection."""
    tokens, heads, head_dim = 257, 8, 128
    hidden = heads * head_dim
    qkv = torch.randn(1, tokens, 3 * hidden, device=DEVICE, dtype=torch.bfloat16)
    q, k = qkv[..., :hidden], qkv[..., hidden : 2 * hidden]
    w = torch.ones(hidden, device=DEVICE, dtype=torch.bfloat16)
    angles = torch.rand(tokens, head_dim // 2, device=DEVICE) * 100.0
    cos, sin = angles.cos(), angles.sin()

    q_out, k_out = rmsnorm_interleaved_rope_qk(q, k, w, w, EPS, cos, sin, head_dim)

    _assert_matches(q_out, _reference(q, w, cos, sin, heads, head_dim))
    _assert_matches(k_out, _reference(k, w, cos, sin, heads, head_dim))


def test_rmsnorm_rope_unsupported_inputs_fall_back():
    """Inputs the kernel cannot take must report False, so callers keep the
    separate RMSNorm + RoPE path instead of asserting."""
    q = torch.empty(1, 16, 512, device=DEVICE, dtype=torch.bfloat16)
    w = torch.empty(512, device=DEVICE, dtype=torch.bfloat16)
    half = torch.empty(16, 64, device=DEVICE)
    assert can_use_rmsnorm_interleaved_rope_qk(q, q, w, w, half, half, 128)
    assert not can_use_rmsnorm_interleaved_rope_qk(q, q, w, w, half, half, 96)
    assert not can_use_rmsnorm_interleaved_rope_qk(q, q.float(), w, w, half, half, 128)
    assert not can_use_rmsnorm_interleaved_rope_qk(q, q, w[:256], w, half, half, 128)
    assert not can_use_rmsnorm_interleaved_rope_qk(q, q, w, w.float(), half, half, 128)
    full = torch.empty(16, 128, device=DEVICE)
    assert not can_use_rmsnorm_interleaved_rope_qk(q, q, w, w, full, full, 128)
    assert not can_use_rmsnorm_interleaved_rope_qk(q, q, w, w, half[:8], half[:8], 128)
    assert not can_use_rmsnorm_interleaved_rope_qk(q, q, w, w, half.cpu(), half, 128)
    assert not can_use_rmsnorm_interleaved_rope_qk(
        q.cpu(), q.cpu(), w.cpu(), w.cpu(), half.cpu(), half.cpu(), 128
    )
    scalar = torch.empty((), device=DEVICE, dtype=torch.bfloat16)
    assert not can_use_rmsnorm_interleaved_rope_qk(
        scalar, scalar, w, w, half, half, 128
    )
    empty = torch.empty(1, 16, 0, device=DEVICE, dtype=torch.bfloat16)
    no_w = torch.empty(0, device=DEVICE, dtype=torch.bfloat16)
    assert not can_use_rmsnorm_interleaved_rope_qk(
        empty, empty, no_w, no_w, half, half, 128
    )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
