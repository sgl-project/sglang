"""Triton standard and Gemma RMSNorm kernels on ROCm match eager ``forward_native``
(the HIP path without aiter or vllm)."""

import sys

import pytest
import torch

from sglang.srt.utils import is_hip
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=15, stage="base-a-jit-kernel-unit", runner_config="amd")

rocm = pytest.mark.skipif(
    not (torch.cuda.is_available() and is_hip()), reason="needs a ROCm GPU"
)


@rocm
@pytest.mark.parametrize("m", [1, 8, 300])
def test_gemma_fused_add_rmsnorm_matches_eager(m):
    from sglang.kernels.ops.layernorm.minimax_m3_rmsnorm import (
        gemma_fused_add_rmsnorm,
        gemma_rmsnorm,
    )

    torch.manual_seed(0)
    x = torch.randn(m, 5120, device="cuda", dtype=torch.bfloat16)
    r = torch.randn(m, 5120, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(5120, device="cuda", dtype=torch.bfloat16) * 0.1

    def eager(v):
        y = v.float()
        y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + 1e-6)
        return (y * (1.0 + w.float())).to(torch.bfloat16)

    out, res = gemma_fused_add_rmsnorm(x, r, w, 1e-6, round_sum=True)
    assert torch.equal(res, x + r)
    assert (out.float() - eager(x + r).float()).abs().max().item() <= 2**-6
    assert (
        gemma_rmsnorm(x, w, 1e-6).float() - eager(x).float()
    ).abs().max().item() <= 2**-6


@rocm
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("m", [0, 1, 8, 300])
def test_rmsnorm_and_fused_add_rmsnorm_match_eager(m, dtype):
    from sglang.kernels.ops.layernorm.minimax_m3_rmsnorm import (
        fused_add_rmsnorm,
        rmsnorm,
    )

    torch.manual_seed(0)
    tol = 2**-6 if dtype == torch.bfloat16 else 2**-9
    w = torch.randn(5120, device="cuda", dtype=dtype) * 0.1 + 1.0

    def eager_norm(v_fp32):
        y = v_fp32 * torch.rsqrt(v_fp32.pow(2).mean(-1, keepdim=True) + 1e-6)
        return (y * w.float()).to(dtype)

    x = torch.randn(m, 5120, device="cuda", dtype=dtype)
    r = torch.randn(m, 5120, device="cuda", dtype=dtype)

    out, res = fused_add_rmsnorm(x, r, w, 1e-6)
    s_fp32 = x.float() + r.float()
    assert out.shape == x.shape and res.shape == x.shape
    assert torch.equal(res, s_fp32.to(dtype))
    if m > 0:
        assert (out.float() - eager_norm(s_fp32).float()).abs().max().item() <= tol
        assert (
            rmsnorm(x, w, 1e-6).float() - eager_norm(x.float()).float()
        ).abs().max().item() <= tol

    # Strided 2D view (e.g. split QKV projection slice) and 3D per-head view.
    base = torch.randn(m, 5120 * 2, device="cuda", dtype=dtype)
    xs = base[:, ::2]
    assert not xs.is_contiguous() if m > 0 else True
    out_s = rmsnorm(xs, w, 1e-6)
    assert out_s.shape == xs.shape
    if m > 0:
        assert (
            out_s.float() - eager_norm(xs.float()).float()
        ).abs().max().item() <= tol

    w_head = torch.randn(128, device="cuda", dtype=dtype) * 0.1 + 1.0
    x3 = torch.randn(m, 16, 128, device="cuda", dtype=dtype)
    out3 = rmsnorm(x3, w_head, 1e-6)
    assert out3.shape == x3.shape
    if m > 0:
        y3 = x3.float()
        ref3 = (
            y3 * torch.rsqrt(y3.pow(2).mean(-1, keepdim=True) + 1e-6) * w_head.float()
        ).to(dtype)
        assert (out3.float() - ref3.float()).abs().max().item() <= tol


@rocm
def test_rmsnorm_forward_hip_without_vllm(monkeypatch):
    import sglang.srt.layers.layernorm as layernorm_mod
    from sglang.srt.layers.layernorm import RMSNorm

    monkeypatch.setattr(layernorm_mod, "_has_vllm_rms_norm", False)
    calls = {"rmsnorm": 0, "fused_add_rmsnorm": 0}
    orig_rmsnorm = layernorm_mod.rocm_triton_rmsnorm
    orig_fused = layernorm_mod.rocm_triton_fused_add_rmsnorm

    def spy_rmsnorm(*args, **kwargs):
        calls["rmsnorm"] += 1
        return orig_rmsnorm(*args, **kwargs)

    def spy_fused(*args, **kwargs):
        calls["fused_add_rmsnorm"] += 1
        return orig_fused(*args, **kwargs)

    monkeypatch.setattr(layernorm_mod, "rocm_triton_rmsnorm", spy_rmsnorm)
    monkeypatch.setattr(layernorm_mod, "rocm_triton_fused_add_rmsnorm", spy_fused)

    torch.manual_seed(0)
    norm = RMSNorm(1024, eps=1e-6).cuda().to(torch.bfloat16)
    x = torch.randn(17, 1024, device="cuda", dtype=torch.bfloat16)
    r = torch.randn(17, 1024, device="cuda", dtype=torch.bfloat16)
    add = torch.randn(17, 1024, device="cuda", dtype=torch.bfloat16)

    out = norm.forward_hip(x)
    ref = norm.forward_native(x)
    assert calls["rmsnorm"] == 1
    assert (out.float() - ref.float()).abs().max().item() <= 2**-6

    out_add, res_add = norm.forward_hip(x, residual=r, post_residual_addition=add)
    ref_add, ref_res = norm.forward_native(x, residual=r, post_residual_addition=add)
    assert calls["fused_add_rmsnorm"] == 1
    assert torch.equal(res_add, x + (r + add))
    torch.testing.assert_close(res_add, ref_res, rtol=2**-6, atol=2**-6)
    assert (out_add.float() - ref_add.float()).abs().max().item() <= 2**-6

    # Special RMSNorm modes must preserve forward_native behavior rather than
    # silently ignoring mode flags.
    norm_fp32_res = (
        RMSNorm(1024, eps=1e-6, fp32_residual=True).cuda().to(torch.bfloat16)
    )
    _, res_fp32 = norm_fp32_res.forward_hip(x, residual=r)
    assert res_fp32.dtype == torch.float32
    assert calls["fused_add_rmsnorm"] == 1

    norm_cast = (
        RMSNorm(1024, eps=1e-6, cast_x_before_out_mul=True).cuda().to(torch.bfloat16)
    )
    out_cast = norm_cast.forward_hip(x)
    assert torch.equal(out_cast, norm_cast.forward_native(x))
    assert calls["rmsnorm"] == 1


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
