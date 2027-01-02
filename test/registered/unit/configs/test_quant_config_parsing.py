import tempfile
import unittest

import torch
from transformers import LlamaConfig

from sglang.srt.configs.model_config import ModelConfig
from sglang.srt.layers.linear import LinearBase
from sglang.srt.layers.quantization.gptq.gptq import CPUGPTQConfig, GPTQLinearMethod
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from sglang.srt.layers.vocab_parallel_embedding import ParallelLMHead
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")
register_cpu_ci(est_time=8, suite="extra-test-cpu-intel")


class TestDraftQuantInheritance(CustomTestCase):
    def test_unquantized_draft_drops_only_inherited_quantization(self):
        """The target's method is copied onto a draft that sets none, and loading
        an unquantized draft with it fails."""
        for is_draft, explicit, ora_precision, expected in (
            (True, False, None, None),
            (True, True, None, "awq"),
            (False, False, None, "awq"),
            # Ora tags FP8 weights without a quantization config.
            (True, False, "fp8", "fp8"),
        ):
            with (
                self.subTest(draft=is_draft, explicit=explicit, ora=ora_precision),
                tempfile.TemporaryDirectory() as path,
            ):
                LlamaConfig(
                    architectures=["LlamaForCausalLM"], ora_precision=ora_precision
                ).save_pretrained(path)
                config = ModelConfig(
                    path,
                    quantization="awq",
                    is_draft_model=is_draft,
                    is_draft_quantization_explicit=explicit,
                )
                self.assertEqual(config.quantization, expected)


class TestCPUGPTQDynamicConfig(CustomTestCase):
    def test_per_layer_symmetry_override(self):
        """CPU GPTQ must honor layer symmetry without changing other layers."""
        for global_sym, layer_sym in ((True, False), (False, True)):
            with self.subTest(global_sym=global_sym, layer_sym=layer_sym):
                config = CPUGPTQConfig.from_config(
                    {
                        "bits": 4,
                        "group_size": 128,
                        "desc_act": False,
                        "sym": global_sym,
                        "dynamic": {r"+:.*\.gate_proj$": {"sym": layer_sym}},
                    }
                )
                for projection, expected_sym in (
                    ("gate_proj", layer_sym),
                    ("up_proj", global_sym),
                ):
                    with self.subTest(projection=projection):
                        layer = LinearBase(
                            input_size=128,
                            output_size=32,
                            quant_config=config,
                            prefix=f"model.layers.0.mlp.{projection}",
                        )
                        self.assertIsInstance(layer.quant_method, GPTQLinearMethod)
                        self.assertEqual(
                            layer.quant_method.quant_config.is_sym, expected_sym
                        )
                self.assertEqual(config.is_sym, global_sym)

    def test_parallel_lm_head_is_not_selected(self):
        """CPU GPTQ must not assign a LinearBase-only method to ParallelLMHead."""
        layer = ParallelLMHead.__new__(ParallelLMHead)
        torch.nn.Module.__init__(layer)
        for lm_head_quantized in (False, True):
            with self.subTest(lm_head_quantized=lm_head_quantized):
                config = CPUGPTQConfig.from_config(
                    {
                        "bits": 4,
                        "group_size": 128,
                        "desc_act": False,
                        "lm_head": lm_head_quantized,
                    }
                )
                self.assertIsNone(config.get_quant_method(layer, prefix="lm_head"))

    def test_regular_linear_selects_gptq(self):
        config = CPUGPTQConfig.from_config(
            {
                "bits": 4,
                "group_size": 128,
                "desc_act": False,
                "lm_head": True,
                "dynamic": {"-:.*attn.*": {}},
            }
        )
        layer = LinearBase(
            input_size=128,
            output_size=32,
            quant_config=config,
            prefix="model.layers.0.mlp.gate_proj",
        )
        self.assertIsInstance(layer.quant_method, GPTQLinearMethod)

    def test_excluded_tp3_attention_projection(self):
        """Excluded attention projections must not require INT4 block alignment."""
        config = CPUGPTQConfig.from_config(
            {
                "bits": 4,
                "group_size": 128,
                "desc_act": False,
                "sym": True,
                "dynamic": {"-:.*attn.*": {}},
            }
        )
        self.assertTrue(config.is_sym)
        layer = LinearBase(
            input_size=2048,
            output_size=72,
            params_dtype=torch.bfloat16,
            quant_config=config,
            prefix="model.layers.0.linear_attn.in_proj_ba",
        )
        self.assertIsInstance(layer.quant_method, UnquantizedLinearMethod)
        layer.quant_method.create_weights(
            layer=layer,
            input_size_per_partition=2048,
            output_partition_sizes=[12, 12],
            input_size=2048,
            output_size=72,
            params_dtype=torch.bfloat16,
        )
        self.assertEqual(layer.weight.shape, (24, 2048))
        self.assertNotIn("qweight", layer._parameters)


if __name__ == "__main__":
    unittest.main()
