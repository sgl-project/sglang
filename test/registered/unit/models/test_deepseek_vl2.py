"""Unit tests for srt/models/deepseek_vl2.py."""

import unittest

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.configs.deepseekvl2 import DeepseekVL2MlpProjectorConfig
from sglang.srt.models.deepseek_vl2 import DeepseekVL2MlpProjector

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestDeepseekVL2MlpProjector(CustomTestCase):
    def test_identity_projector_forward_returns_input(self):
        """An identity projector must initialize self.layers and pass inputs through unchanged."""
        config = DeepseekVL2MlpProjectorConfig(
            projector_type="identity",
            input_dim=16,
            n_embed=16,
        )
        projector = DeepseekVL2MlpProjector(config)
        x = torch.randn(2, 4, 16)

        out = projector(x)

        torch.testing.assert_close(out, x)
        self.assertEqual(list(projector.parameters()), [])

    def test_unknown_projector_type_raises_value_error(self):
        config = DeepseekVL2MlpProjectorConfig(
            projector_type="unknown_type",
            input_dim=16,
            n_embed=16,
        )
        with self.assertRaisesRegex(ValueError, "Unknown projector type"):
            DeepseekVL2MlpProjector(config)


if __name__ == "__main__":
    unittest.main()
