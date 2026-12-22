"""ModelOpt FP8 checkpoints store e4m3fn; the FP8 format of gfx942 is e4m3fnuz."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch.nn.parameter import Parameter

from sglang.srt.configs import model_config as model_config_module
from sglang.srt.configs.model_config import ModelConfig
from sglang.srt.layers.quantization import modelopt_quant
from sglang.srt.layers.quantization import utils as quant_utils
from sglang.test.test_utils import CustomTestCase

FN, FNUZ = torch.float8_e4m3fn, torch.float8_e4m3fnuz


def _fnuz_quant(x, scale):
    return (x.float() / scale).clamp(-224, 224).to(FNUZ), scale


def _all_codes(rows: int) -> torch.Tensor:
    """Every finite e4m3fn code, including -0.0, in each row."""
    codes = torch.arange(256, dtype=torch.uint8)
    codes = torch.where(codes & 0x7F == 0x7F, 0, codes).to(torch.uint8)
    return codes.view(FN).repeat(rows, 1).clone()


class TestModelOptFp8Fnuz(CustomTestCase):
    def setUp(self):
        for module, name, value in (
            (modelopt_quant, "is_fp8_fnuz", lambda: True),
            (modelopt_quant, "scaled_fp8_quant", _fnuz_quant),
            (quant_utils, "scaled_fp8_quant", _fnuz_quant),
        ):
            self.enterContext(patch.object(module, name, value))

    def _assert_same_values(self, weight, scale, expected, max_scale):
        self.assertEqual(weight.dtype, FNUZ)
        # Shards with a smaller scale are requantized: one step of rounding.
        error = (weight.float() * scale - expected).abs()
        bound = expected.abs() / 16 + max_scale * 2**-9
        self.assertTrue(torch.all(error <= bound), f"{error.max()=}")

    def test_linear_keeps_checkpoint_values(self):
        weight = _all_codes(4)
        scales = torch.tensor([0.5, 0.25])
        expected = weight.float() * scales.repeat_interleave(2)[:, None]
        layer = torch.nn.Module()
        layer.weight = Parameter(weight, requires_grad=False)
        layer.weight_scale = Parameter(scales, requires_grad=False)
        layer.input_scale = Parameter(torch.tensor([0.1, 0.1]), requires_grad=False)
        layer.logical_widths = [2, 2]

        method = modelopt_quant.ModelOptFp8LinearMethod.__new__(
            modelopt_quant.ModelOptFp8LinearMethod
        )
        method.cutlass_fp8_supported = False
        method.enable_flashinfer_bmm = False
        method.use_sm120_fp8 = False
        method.use_marlin = False
        method.process_weights_after_loading(layer)

        self._assert_same_values(layer.weight.t(), layer.weight_scale, expected, 0.5)
        torch.testing.assert_close(layer.input_scale.data, torch.tensor(0.2))

    def test_moe_keeps_checkpoint_values(self):
        w13, w2 = _all_codes(32)[None], _all_codes(32)[None]
        w13_scales = torch.tensor([[0.5, 0.25]])
        expected_w13 = w13.float() * w13_scales[0].repeat_interleave(16)[:, None]
        expected_w2 = w2.float() * 0.75
        layer = torch.nn.Module()
        for name, value in (
            ("w13_weight", w13),
            ("w2_weight", w2),
            ("w13_weight_scale", w13_scales),
            ("w2_weight_scale", torch.tensor([0.75])),
            ("w13_input_scale", torch.tensor([0.1])),
            ("w2_input_scale", torch.tensor([0.3])),
        ):
            setattr(layer, name, Parameter(value, requires_grad=False))
        layer.moe_runner_config = SimpleNamespace(is_gated=True)

        method = modelopt_quant.ModelOptFp8MoEMethod.__new__(
            modelopt_quant.ModelOptFp8MoEMethod
        )
        method._moe_runner_backend = modelopt_quant.MoeRunnerBackend.TRITON
        method.process_weights_after_loading(layer)

        self._assert_same_values(
            layer.w13_weight[0], layer.w13_weight_scale[0], expected_w13, 0.5
        )
        self._assert_same_values(
            layer.w2_weight[0], layer.w2_weight_scale[0], expected_w2, 0.75
        )
        torch.testing.assert_close(layer.w13_input_scale.data, torch.tensor(0.2))
        torch.testing.assert_close(layer.w2_input_scale.data, torch.tensor(0.6))


class TestModelOptFp8RocmSupport(CustomTestCase):
    def _verify(self, gfx942: bool):
        config = ModelConfig.__new__(ModelConfig)
        config.quantization = "modelopt_fp8"
        config.is_draft_model = False
        config.is_draft_quantization_explicit = False
        config._parse_quant_hf_config = lambda: {
            "quant_method": "modelopt_fp8",
            "quant_algo": "FP8",
        }
        config._find_quant_modelslim_config = lambda: None
        with (
            patch.object(model_config_module, "is_hip", lambda: True),
            patch.object(model_config_module, "is_gfx95_supported", lambda: False),
            patch.object(model_config_module, "is_gfx942_supported", lambda: gfx942),
        ):
            config._verify_quantization()

    def test_accepted_on_gfx942(self):
        self._verify(gfx942=True)

    def test_rejected_on_other_gfx(self):
        with self.assertRaisesRegex(ValueError, "not supported in ROCm"):
            self._verify(gfx942=False)


if __name__ == "__main__":
    unittest.main()
