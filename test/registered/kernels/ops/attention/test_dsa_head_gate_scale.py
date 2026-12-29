"""dsa_head_gate_scale must equal the eager ROCm
head gate ``gate.float().unsqueeze(-1) * q_scale`` then ``mul_(c)`` bit for bit."""

import unittest

import torch

from sglang.kernels.ops.attention.dsa_head_gate_scale import dsa_head_gate_scale
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

# only the ROCm DSA indexer calls this kernel
register_amd_ci(est_time=10, suite="base-b-test-1-gpu-small-amd")


class TestDsaHeadGateScale(CustomTestCase):
    def test_bit_exact(self):
        torch.manual_seed(0)
        c = 32**-0.5 * 128**-0.5
        for m in (1, 4, 7, 64, 1000):
            for h in (32, 64):
                full = torch.randn(m, h + 128, device="cuda", dtype=torch.bfloat16)
                for gate in (full[:, :h].contiguous(), full[:, 128:]):
                    q_scale = torch.rand(m, h, 1, device="cuda") * 0.02
                    ref = (gate.float().unsqueeze(-1) * q_scale).mul_(c)
                    out = dsa_head_gate_scale(gate, q_scale, c)
                    self.assertEqual(out.shape, ref.shape)
                    torch.testing.assert_close(out, ref, rtol=0, atol=0)

    def test_uncovered_falls_back(self):
        gate = torch.randn(4, 32, device="cuda", dtype=torch.bfloat16)
        self.assertIsNone(
            dsa_head_gate_scale(gate, torch.rand(4, 32, device="cuda"), 1.0)
        )


if __name__ == "__main__":
    unittest.main()
