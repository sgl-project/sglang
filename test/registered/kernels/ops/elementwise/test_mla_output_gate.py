import unittest

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.ops.elementwise.mla_output_gate import kimi_k3_mla_output_gate
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=10, stage="base-b-kernel-unit", runner_config="4-gpu-b200")


class TestMlaOutputGate(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        arch = current_arch()
        if not (arch.is_sm_at_least(8) or arch.hip is not None):
            raise unittest.SkipTest("Requires CUDA SM80+ or ROCm/HIP")

    def test_mla_output_gate(self):
        generator = torch.Generator(device="cuda").manual_seed(1)
        for shape in ((5, 12, 128), (1, 4)):
            with self.subTest(shape=shape):
                x = torch.randn(
                    shape, generator=generator, device="cuda", dtype=torch.bfloat16
                )
                gate = torch.randn(
                    shape, generator=generator, device="cuda", dtype=torch.bfloat16
                )
                expected = x * torch.sigmoid(gate).to(torch.bfloat16)
                actual = kimi_k3_mla_output_gate(x, gate)
                self.assertEqual(actual.shape, expected.shape)
                self.assertTrue(torch.equal(actual, expected))


if __name__ == "__main__":
    unittest.main()
