"""Triton residual add + RMSNorm (the ROCm replacement for aiter's rmsnorm2d_fwd_with_add): the residual output is the
input-dtype rounding of the sum, and the norm uses the unrounded FP32 sum with one rounding of the product, so it
matches an FP32 reference built that way to the output dtype's rounding (and not one built on the rounded sum)."""

import pytest
import torch

from sglang.kernels.ops.layernorm.add_rmsnorm_triton import (
    add_rmsnorm_triton,
    rmsnorm_triton,
)
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci

register_cuda_ci(est_time=10, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_amd_ci(est_time=10, suite="base-b-test-1-gpu-small-amd-mi35x")

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU")


@pytest.mark.parametrize("rows", [0, 1, 24, 777])
@pytest.mark.parametrize("hidden", [4096, 8192, 5120])
def test_rounding_points(rows, hidden):
    eps = 1e-6
    g = torch.Generator(device="cuda").manual_seed(rows + hidden)
    x = torch.randn(rows, hidden, device="cuda", generator=g).bfloat16() * 2
    r = torch.randn(rows, hidden, device="cuda", generator=g).bfloat16() * 5
    w = (1 + 0.1 * torch.randn(hidden, device="cuda", generator=g)).bfloat16()
    out, res_out = torch.empty_like(x), torch.empty_like(x)
    add_rmsnorm_triton(out, x, r, res_out, w, eps)
    if rows == 0:
        return
    s = x.float() + r.float()
    assert torch.equal(res_out, s.bfloat16())
    ref = (
        s * torch.rsqrt(s.pow(2).mean(-1, keepdim=True) + eps) * w.float()
    ).bfloat16()
    # Only the sum-of-squares order differs from the reference: at most one BF16 ulp, on a few elements.
    diff = (out.float() - ref.float()).abs()
    assert (diff <= ref.float().abs() * 2**-7 + 1e-6).all()
    assert (out == ref).float().mean().item() > 0.999


@pytest.mark.parametrize("rows", [0, 1, 24, 777])
@pytest.mark.parametrize("hidden", [4096, 8192, 5120])
def test_no_residual(rows, hidden):
    # Without a residual the norm runs on the input itself (aiter rmsnorm2d_fwd's contract).
    eps = 1e-6
    g = torch.Generator(device="cuda").manual_seed(rows * 3 + hidden)
    x = torch.randn(rows, hidden, device="cuda", generator=g).bfloat16() * 3
    w = (1 + 0.1 * torch.randn(hidden, device="cuda", generator=g)).bfloat16()
    out = torch.empty_like(x)
    rmsnorm_triton(out, x, w, eps)
    if rows == 0:
        return
    s = x.float()
    ref = (
        s * torch.rsqrt(s.pow(2).mean(-1, keepdim=True) + eps) * w.float()
    ).bfloat16()
    diff = (out.float() - ref.float()).abs()
    assert (diff <= ref.float().abs() * 2**-7 + 1e-6).all()
    assert (out == ref).float().mean().item() > 0.999
