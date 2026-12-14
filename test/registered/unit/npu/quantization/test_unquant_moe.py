"""DeepSeek V4 BF16 routed experts on Ascend."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=1, suite="extra-a-test-npu")

import sglang.srt.layers.quantization  # noqa: F401
from sglang.srt.hardware_backend.npu.quantization.moe_methods import NPUUnquantMoEMethod
from sglang.srt.layers.moe.moe_runner import ascend
from sglang.srt.layers.moe.utils import MoeA2ABackend
from sglang.test.test_utils import CustomTestCase


class TestUnquantMoE(CustomTestCase):
    def test_clipped_swiglu(self):
        layer = SimpleNamespace(
            w13_kernel=NPUUnquantMoEMethod(), w2_kernel=NPUUnquantMoEMethod()
        )
        x = torch.tensor([[12, -12, 1, 2, 15, -16]], dtype=torch.bfloat16)
        for limit in (10.0, 2.0):
            # A smaller limit distinguishes clipping before vs. after SiLU in BF16.
            expected = torch.nn.functional.silu(
                torch.tensor([[limit, -12, 1]])
            ) * torch.tensor([[2, limit, -limit]])
            config = ascend.MoeRunnerConfig(layer=layer, swiglu_limit=limit)
            for backend in (MoeA2ABackend.NONE, MoeA2ABackend.ASCEND_OPS):
                with (
                    self.subTest(limit=limit, backend=backend),
                    patch.object(ascend, "get_moe_a2a_backend", return_value=backend),
                ):
                    runner = ascend.AscendRunnerCore(config)
                    out, scale = runner.activation._apply_activation(x)
                    self.assertIsNone(scale)
                    torch.testing.assert_close(out, expected.bfloat16(), rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
