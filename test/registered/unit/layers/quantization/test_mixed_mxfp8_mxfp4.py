"""Mixed MXFP8 dense and MXFP4 routed experts on Hopper."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.quantization import fp8
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestMixedMXFP8MXFP4(CustomTestCase):
    def test_hopper_tp4_tail(self):
        for ling in (True, False):
            with self.subTest(ling=ling):
                self._check_hopper_tp4_tail(ling)

    def _check_hopper_tp4_tail(self, ling):
        config = fp8.Fp8Config(
            is_checkpoint_fp8_serialized=True, use_mxfp8=True, is_fp4_experts=True
        )
        config.is_ling_mxfp4 = ling
        config.convert_mxfp8_to_block_fp8 = True
        with patch.object(fp8, "dispatch_w8a8_block_fp8_linear"):
            method = fp8.Fp8LinearMethod(config)
        layer = torch.nn.Module()
        layer.weight = torch.ones(128, 320).to(torch.float8_e4m3fn)
        layer.weight_scale_inv = torch.full((128, 10), 127, dtype=torch.uint8)
        with (
            patch.object(fp8, "_is_cuda", True),
            patch.object(
                fp8, "get_platform", return_value=SimpleNamespace(is_sm90=True)
            ),
        ):
            method.process_weights_after_loading_block_quant(layer)
        if not ling:
            self.assertEqual(tuple(layer.weight.shape), (128, 320))
            self.assertFalse(hasattr(layer, "_mxfp8_input_padding"))
            return
        self.assertEqual(tuple(layer.weight.shape), (128, 384))
        self.assertEqual(tuple(layer.weight_scale_inv.shape), (1, 3))
        self.assertFalse(layer.weight[:, 320:].float().any())


if __name__ == "__main__":
    unittest.main()
