"""Check the two gate layouts accepted by GDN's RMSNorm."""

import sys

import pytest
import torch

from sglang.kernels.ops.attention.fla.layernorm_gated import RMSNorm
from sglang.srt.utils import is_npu
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=10, suite="extra-b-test-1-npu-a3")


@pytest.mark.skipif(not is_npu(), reason="NPU is required")
@pytest.mark.parametrize(
    "norm_before_gate",
    [
        pytest.param(True, id="verify-flat-gate"),
        pytest.param(False, id="per-head-gate-first"),
    ],
)
@torch.no_grad()
def test_qwen38_gdn_sigmoid_gate(norm_before_gate):
    # 32 requests x 4 verify tokens, with 6 local value heads per token.
    gen = torch.Generator().manual_seed(7)
    x = torch.randn(128 * 6, 128, generator=gen).bfloat16()
    z = torch.randn(128, 6, 128, generator=gen).bfloat16()
    if norm_before_gate:
        z = z.reshape_as(x)
    norm = RMSNorm(
        128,
        activation="sigmoid",
        norm_before_gate=norm_before_gate,
        dtype=x.dtype,
        device="npu",
    )
    norm.weight.copy_(torch.linspace(0.5, 1.5, 128))
    gate = z.float().sigmoid().reshape_as(x)
    values = x.float() if norm_before_gate else x.float() * gate
    expected = values * torch.rsqrt(values.square().mean(-1, keepdim=True) + norm.eps)
    expected *= norm.weight.cpu().float()
    if norm_before_gate:
        expected = expected * gate
    actual = norm(x.npu(), z.npu())
    torch.testing.assert_close(
        actual.cpu(), expected.bfloat16(), atol=0.016, rtol=0.016
    )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
