import unittest

import torch

from sglang.kernels.ops.elementwise.mla_output_gate import (
    covered,
    kimi_k3_mla_output_gate,
)
from sglang.srt.utils import get_device_sm, is_hip
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=5, suite="base-b-test-1-gpu-small-amd-mi35x")
register_cuda_ci(est_time=10, stage="base-b-kernel-unit", runner_config="4-gpu-b200")


class TestMlaOutputGate(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        if not torch.cuda.is_available():
            raise unittest.SkipTest("CUDA is not available")
        if not is_hip() and get_device_sm() < 100:
            raise unittest.SkipTest("Kimi K3 compute kernels require SM100a+")

    def test_stage1_gate_view(self):
        gen = torch.Generator(device="cuda").manual_seed(2)
        for rows, pitch in ((12, 3808), (36, 3824), (60, 3808), (96, 3808)):
            buf = torch.randn(
                (rows + 1, pitch), generator=gen, device="cuda", dtype=torch.bfloat16
            )
            gate = buf[:rows, 2112:3648]
            x = torch.randn(gate.shape, device="cuda", dtype=gate.dtype, generator=gen)
            self.assertTrue(covered(x, gate))
            ref = kimi_k3_mla_output_gate(x, gate.contiguous())
            self.assertTrue(torch.equal(kimi_k3_mla_output_gate(x, gate), ref))
            self.assertFalse(covered(x, buf[:rows, 2113:3649]))
            self.assertFalse(covered(x, buf[:rows, :3072:2]))

    def test_mla_output_gate(self):
        generator = torch.Generator(device="cuda").manual_seed(1)
        shape = (5, 12, 128)
        x = torch.randn(shape, generator=generator, device="cuda", dtype=torch.bfloat16)
        gate = torch.randn(
            shape, generator=generator, device="cuda", dtype=torch.bfloat16
        )

        self.assertTrue(covered(x, gate))
        expected = x * torch.sigmoid(gate).to(torch.bfloat16)
        self.assertTrue(torch.equal(kimi_k3_mla_output_gate(x, gate), expected))


if __name__ == "__main__":
    unittest.main()
