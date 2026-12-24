"""HIP hc_combine_norm vs combine + per-branch Gemma RMSNorm."""

import unittest

import torch
import torch.nn.functional as F

from sglang.kernels.ops.elementwise.hc_triton import (
    hc_combine_norm,
    hc_combine_norm_supported,
)
from sglang.srt.utils import is_hip
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=20, stage="base-a-jit-kernel-unit", runner_config="amd")

HC, HS, EPS = 4, 2048, 1e-6


def _torch_combine_norm(
    block_output, residual, normed_residual, inject_weight, norm_weight, eps, hc, hs
):
    # Match _hc_combine_norm_kernel: BF16-store the mix, then Gemma-RMSNorm that value.
    gates = (
        2 * torch.sigmoid(F.linear(normed_residual.float(), inject_weight.float()) / hc)
    ).view(-1, hc, 1)
    r = residual.float().view(-1, hc, hs)
    mixed = (r + gates * block_output.float().unsqueeze(1)).to(residual.dtype)
    x = mixed.float()
    inv_rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
    nw = norm_weight.float().view(1, hc, hs)
    normalized = (x * inv_rms * (1.0 + nw)).to(residual.dtype)
    return mixed.flatten(1), normalized.flatten(1)


@unittest.skipUnless(is_hip() and torch.cuda.is_available(), "ROCm-only kernel")
class TestHcCombineNormHip(CustomTestCase):
    def test_combine_norm_matches_torch(self):
        torch.manual_seed(3)
        device = torch.device("cuda")
        for rows in (1, 8, 32):
            with self.subTest(rows=rows):
                block = torch.randn(rows, HS, dtype=torch.bfloat16, device=device)
                residual = torch.randn(
                    rows, HC * HS, dtype=torch.bfloat16, device=device
                )
                normed = torch.randn_like(residual)
                inject = (torch.randn(HC, HC * HS, device=device) * 0.02).to(
                    torch.bfloat16
                )
                weight = (torch.randn(HC * HS, device=device) * 0.02).to(torch.bfloat16)
                self.assertTrue(hc_combine_norm_supported(block, residual, normed, HS))
                got_c, got_n = hc_combine_norm(
                    block, residual, normed, inject, weight, EPS, HC, HS
                )
                ref_c, ref_n = _torch_combine_norm(
                    block, residual, normed, inject, weight, EPS, HC, HS
                )
                torch.testing.assert_close(
                    got_c.float(), ref_c.float(), rtol=2e-2, atol=2e-2
                )
                torch.testing.assert_close(
                    got_n.float(), ref_n.float(), rtol=2e-2, atol=2e-2
                )


if __name__ == "__main__":
    unittest.main()
