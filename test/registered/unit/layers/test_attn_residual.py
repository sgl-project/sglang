"""Unit and regression tests for Triton Attention Residual (_mix_fused).

Regression for #56468: _mix_fused allocated scores with fixed width _MAX_ROWS=16
and launched _score_kernel with grid (T, nvb + 1), causing an out-of-bounds
global write and silent row truncation in _combine_kernel whenever nvb >= 16.
"""

import unittest
from types import SimpleNamespace

import torch

from sglang.srt.layers.attn_residual import _mix_fused, aggregate_stream, get_cw
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-small")


def _reference_mix_fp64(
    prefix: torch.Tensor,
    bank: torch.Tensor,
    nvb: int,
    cw: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    rows = torch.cat([bank[:, :nvb, :], prefix.unsqueeze(1)], dim=1).double()
    rrms = torch.rsqrt(rows.square().mean(dim=-1) + eps)
    scores = (rows * cw.double()).sum(dim=-1) * rrms
    probs = torch.softmax(scores, dim=-1)
    return (probs.unsqueeze(-1) * rows).sum(dim=1)


class TestAttnResidualMixFused(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        if not torch.cuda.is_available():
            raise unittest.SkipTest("CUDA is not available")

    def test_mix_fused_matches_reference_across_nvb_boundaries(self):
        """Cover nvb below, at, and above the legacy _MAX_ROWS=16 boundary."""
        T, H = 8, 1024
        eps = 1e-6
        g = torch.Generator(device="cuda").manual_seed(123)
        proj = SimpleNamespace(
            weight=(torch.randn((1, H), generator=g, device="cuda") * (H**-0.5)).bfloat16()
        )
        norm = SimpleNamespace(
            weight=(1 + 0.1 * torch.randn(H, generator=g, device="cuda")).bfloat16(),
            variance_epsilon=eps,
        )
        cw = get_cw(proj, norm)

        for nvb in (1, 8, 15, 16, 17, 24, 31, 32, 48):
            with self.subTest(nvb=nvb):
                prefix = torch.randn((T, H), generator=g, device="cuda").bfloat16()
                bank = torch.randn((T, nvb + 2, H), generator=g, device="cuda").bfloat16()

                out = _mix_fused(prefix, bank, nvb, proj, norm)
                ref = _reference_mix_fp64(prefix, bank, nvb, cw, eps)

                self.assertEqual(out.shape, (T, H))
                self.assertEqual(out.dtype, torch.bfloat16)
                self.assertTrue(torch.isfinite(out).all())
                torch.testing.assert_close(out.double(), ref, rtol=2e-2, atol=2e-2)

    def test_aggregate_stream_large_nvb_and_wide_hidden(self):
        """Exercise aggregate_stream with Kimi-K3 hidden size H=7168 and nvb>=16."""
        T, H, nvb = 16, 7168, 20
        eps = 1e-6
        g = torch.Generator(device="cuda").manual_seed(7)
        proj = SimpleNamespace(
            weight=(torch.randn((1, H), generator=g, device="cuda") * (H**-0.5)).bfloat16()
        )
        norm = SimpleNamespace(
            weight=(1 + 0.1 * torch.randn(H, generator=g, device="cuda")).bfloat16(),
            variance_epsilon=eps,
        )
        prefix = torch.randn((T, H), generator=g, device="cuda").bfloat16()
        bank = torch.randn((T, nvb, H), generator=g, device="cuda").bfloat16()

        out = aggregate_stream(prefix, bank, nvb, proj, norm)
        ref = _reference_mix_fp64(prefix, bank, nvb, get_cw(proj, norm), eps)
        torch.testing.assert_close(out.double(), ref, rtol=2e-2, atol=2e-2)


if __name__ == "__main__":
    unittest.main()
