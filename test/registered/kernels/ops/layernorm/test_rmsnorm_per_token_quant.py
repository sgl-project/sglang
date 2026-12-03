import sys

import pytest
import torch

from sglang.kernels.ops.layernorm.rmsnorm_per_token_quant import rmsnorm_per_token_quant
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=20, stage="base-b-kernel-unit", runner_config="1-gpu-small")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.cuda is None,
    reason="rmsnorm_per_token_quant requires CUDA",
)

FP8 = torch.float8_e4m3fn


def _reference(x, residual, weight, eps):
    h = x.float() if residual is None else x.float() + residual.float()
    y = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + eps) * weight.float()
    scale = y.abs().amax(-1, keepdim=True) / torch.finfo(FP8).max
    inv = torch.where(scale == 0, 0.0, 1.0 / scale)
    q = (y * inv).clamp(torch.finfo(FP8).min, torch.finfo(FP8).max).to(FP8)
    return q, scale, h.to(x.dtype)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("hidden_size", [896, 7168, 16384])
@pytest.mark.parametrize("num_tokens", [1, 257])
@pytest.mark.parametrize("has_residual", [True, False])
def test_rmsnorm_per_token_quant_matches_reference(
    dtype, hidden_size, num_tokens, has_residual
):
    torch.manual_seed(0)
    eps = 1e-6
    x = torch.randn(num_tokens, hidden_size, device="cuda", dtype=dtype)
    residual = torch.randn_like(x) if has_residual else None
    weight = (torch.rand(hidden_size, device="cuda") + 0.5).to(dtype)
    x[0] = 0
    if has_residual:
        residual[0] = 0

    q_ref, s_ref, h_ref = _reference(x, residual, weight, eps)
    q, s = rmsnorm_per_token_quant(x, weight, eps, residual)

    torch.testing.assert_close(s, s_ref, rtol=1e-5, atol=0)
    if has_residual:
        torch.testing.assert_close(residual, h_ref, rtol=0, atol=0)
    codes, codes_ref = q.view(torch.uint8), q_ref.view(torch.uint8)
    # Reduction order may move a value across an FP8 rounding boundary.
    assert ((codes & 0x80) == (codes_ref & 0x80))[q_ref.float() != 0].all()
    assert ((codes & 0x7F).int() - (codes_ref & 0x7F).int()).abs().max() <= 1
    assert (codes == codes_ref).float().mean() > 0.99
    assert s[0].item() == 0 and q[0].float().abs().max().item() == 0


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
