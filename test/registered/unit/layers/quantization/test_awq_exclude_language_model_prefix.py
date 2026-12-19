"""Unit tests for AWQ exclusion matching with the ``model.language_model.`` prefix.

Some checkpoints (e.g. GLM-5.3-Flash) keep the HuggingFace wrapper prefix
``model.language_model.`` in their quantization ``modules_to_not_convert``
metadata, while SGLang remaps the module tree to ``model.*``. The AWQ skip
logic must normalize both sides, otherwise bf16-excluded layers are wrongly
quantized and their weights never load (the layer then computes zeros).
"""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import unittest

from sglang.srt.layers.quantization.awq.awq import is_layer_skipped_awq
from sglang.test.test_utils import CustomTestCase


class _FakeQuantConfig:
    packed_modules_mapping = {"gate_up_proj": ["gate_proj", "up_proj"]}


class TestAwqLanguageModelPrefix(CustomTestCase):
    def test_dense_mlp_gate_up_is_skipped(self):
        # Checkpoint metadata uses the wrapped prefix, SGLang module uses model.*.
        modules_to_not_convert = [
            "model.language_model.layers.0.mlp.gate_proj",
            "model.language_model.layers.0.mlp.up_proj",
            "model.language_model.layers.0.mlp.down_proj",
        ]
        self.assertTrue(
            is_layer_skipped_awq(
                "model.layers.0.mlp.gate_up_proj",
                modules_to_not_convert=modules_to_not_convert,
                quant_config=_FakeQuantConfig(),
            ),
            "dense MLP gate_up_proj must be excluded from AWQ quantization",
        )

    def test_unrelated_layer_is_not_skipped(self):
        modules_to_not_convert = [
            "model.language_model.layers.0.mlp.gate_proj",
            "model.language_model.layers.0.mlp.up_proj",
        ]
        self.assertFalse(
            is_layer_skipped_awq(
                "model.layers.5.mlp.experts",
                modules_to_not_convert=modules_to_not_convert,
                quant_config=_FakeQuantConfig(),
            ),
        )


if __name__ == "__main__":
    unittest.main()