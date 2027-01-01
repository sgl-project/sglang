import unittest
from unittest import mock

from sglang.srt.layers.linear import LinearBase
from sglang.srt.layers.quantization.auto_round import AutoRoundConfig
from sglang.srt.layers.quantization.awq import (
    AWQConfig,
    AWQLinearMethod,
    AWQXPUConfig,
)
from sglang.srt.layers.quantization.awq.schemes import AWQXPULinearScheme
from sglang.srt.layers.quantization.gptq import (
    GPTQLinearMethod,
    GPTQXPUConfig,
    GPTQXPULinearScheme,
)
from sglang.srt.utils import is_xpu
from sglang.test.ci.ci_register import register_xpu_ci
from sglang.test.test_utils import CustomTestCase

register_xpu_ci(est_time=5, suite="extra-test-1-gpu-xpu")

PREFIX = "model.layers.0.self_attn.qkv_proj"
GPTQ = "auto_round:auto_gptq"
AWQ = "auto_round:auto_awq"


def _config(packing_format, **overrides):
    config = {
        "bits": 4,
        "group_size": 128,
        "sym": True,
        "packing_format": packing_format,
        "block_name_to_quantize": "model.layers",
    }
    config.update(overrides)
    return AutoRoundConfig.from_config(config)


def _linear_layer():
    layer = mock.MagicMock(spec=LinearBase)
    layer.scheme = None
    return layer


@unittest.skipIf(not is_xpu(), "AutoRound XPU dispatch requires an Intel XPU")
class TestAutoRoundXPUDenseDispatch(CustomTestCase):
    def test_gptq_dense_uses_xpu_kernel(self):
        layer = _linear_layer()
        method = _config(GPTQ).get_quant_method(layer, PREFIX)
        self.assertIsInstance(method, GPTQLinearMethod)
        self.assertIsInstance(method.quant_config, GPTQXPUConfig)
        self.assertIsInstance(
            method.quant_config.get_linear_scheme(layer), GPTQXPULinearScheme
        )

    def test_awq_dense_uses_xpu_kernel(self):
        layer = _linear_layer()
        method = _config(AWQ).get_quant_method(layer, PREFIX)
        self.assertIsInstance(method, AWQLinearMethod)
        self.assertIsInstance(method.quant_config, AWQXPUConfig)
        self.assertIsInstance(layer.scheme, AWQXPULinearScheme)

    def test_gptq_unsupported_dense_layers_are_rejected(self):
        for overrides in (
            {"extra_config": {PREFIX: {"bits": 8}}},
            {"group_size": -1},
        ):
            with self.subTest(overrides=overrides):
                with self.assertRaisesRegex(NotImplementedError, "XPU supports"):
                    _config(GPTQ, **overrides).get_quant_method(_linear_layer(), PREFIX)

    def test_awq_unsupported_group_size_keeps_generic_path(self):
        method = _config(AWQ, group_size=-1).get_quant_method(_linear_layer(), PREFIX)
        self.assertIs(type(method.quant_config), AWQConfig)


if __name__ == "__main__":
    unittest.main()
