"""Unit tests for sglang.srt.layers.quantization.npu_mxfp4 and npu_mxfp4_w4a4."""

import unittest
from unittest.mock import patch

import torch

from sglang.srt.layers.linear import LinearBase
from sglang.srt.layers.quantization import npu_mxfp4, npu_mxfp4_w4a4
from sglang.srt.layers.quantization.npu_mxfp4 import Mxfp4W4A8Config
from sglang.srt.layers.quantization.npu_mxfp4_w4a4 import Mxfp4W4A4Config
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=9, suite="extra-a-test-npu")


class _DummyLinear(LinearBase):
    def __init__(self, input_size: int):
        torch.nn.Module.__init__(self)
        self.input_size = input_size


class TestMxfp4Configs(CustomTestCase):
    _CONFIG_CASES = (
        (Mxfp4W4A8Config, "mxfp_w4a8", npu_mxfp4),
        (Mxfp4W4A4Config, "mxfp4", npu_mxfp4_w4a4),
    )

    def test_metadata_and_defaults(self):
        for cfg_cls, expected_name, _ in self._CONFIG_CASES:
            with self.subTest(config=expected_name):
                self.assertEqual(cfg_cls.get_name(), expected_name)
                self.assertEqual(
                    cfg_cls.get_supported_act_dtypes(), [torch.bfloat16, torch.half]
                )
                self.assertEqual(cfg_cls.get_min_capability(), 0)
                self.assertEqual(cfg_cls.get_config_filenames(), [])
                cfg = cfg_cls()
                self.assertEqual(cfg.ignored_layers, [])
                self.assertEqual(cfg.packed_modules_mapping, {})
                self.assertEqual(cfg.get_scaled_act_names(), [])

    def test_w4a4_is_not_static_cfg(self):
        self.assertFalse(Mxfp4W4A4Config().is_static_cfg())

    def test_from_config_normalizes_ignored_layers(self):
        cfg = Mxfp4W4A8Config.from_config(
            {
                "ignored_layers": ["model.layers.0", "lm_head"],
                "packed_modules_mapping": {"qkv": "q"},
            }
        )
        self.assertEqual(
            cfg.ignored_layers,
            ["layers.0", "model.layers.0", "lm_head", "model.lm_head"],
        )
        self.assertEqual(cfg.packed_modules_mapping, {"qkv": "q"})

    def test_from_config_modules_to_not_convert_and_empty(self):
        cfg = Mxfp4W4A4Config.from_config(
            {"modules_to_not_convert": ["model.mlp"], "packed_modules_mapping": {}}
        )
        self.assertEqual(cfg.ignored_layers, ["mlp", "model.mlp"])

        for cfg_cls, name, _ in self._CONFIG_CASES:
            with self.subTest(config=name):
                empty = cfg_cls.from_config({})
                self.assertEqual(empty.ignored_layers, [])
                self.assertEqual(empty.packed_modules_mapping, {})

    def test_get_quant_method_linear_branches(self):
        for cfg_cls, name, mod in self._CONFIG_CASES:
            with self.subTest(config=name):
                self.assertIsNone(cfg_cls().get_quant_method(object(), "x"))

                skipped_cfg = cfg_cls.from_config({"ignored_layers": ["model.proj"]})
                self.assertIsInstance(
                    skipped_cfg.get_quant_method(_DummyLinear(64), "model.proj"),
                    UnquantizedLinearMethod,
                )

                self.assertIsInstance(
                    cfg_cls().get_quant_method(_DummyLinear(48), "proj"),
                    UnquantizedLinearMethod,
                )

                with patch.object(mod, "is_npu", return_value=False):
                    with self.assertRaises(NotImplementedError):
                        cfg_cls().get_quant_method(_DummyLinear(64), "proj")


if __name__ == "__main__":
    unittest.main()
