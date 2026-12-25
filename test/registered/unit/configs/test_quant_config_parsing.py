import unittest
from unittest.mock import MagicMock

import torch

from sglang.srt.configs.model_config import ModelConfig
from sglang.srt.layers.linear import LinearBase
from sglang.srt.layers.quantization.gptq.gptq import CPUGPTQConfig, GPTQLinearMethod
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from sglang.srt.layers.vocab_parallel_embedding import ParallelLMHead
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")
register_cpu_ci(est_time=8, suite="extra-test-cpu-intel")


class TestQuantLogString(CustomTestCase):
    def test_qwen_fp8_config(self):
        # Example from Qwen/Qwen3-4B-Thinking-2507-FP8
        quant_config = {
            "activation_scheme": "dynamic",
            "modules_to_not_convert": ["lm_head"],
            "fmt": "e4m3",
            "quant_method": "fp8",
            "weight_block_size": [128, 128],
        }

        # Create a raw instance
        model_config = ModelConfig.__new__(ModelConfig)
        model_config._parse_quant_hf_config = MagicMock(return_value=quant_config)

        expected = "quant=fp8, fmt=e4m3"
        result = model_config.get_quantization_config_log_str()
        print(f"\n[Test Qwen FP8] Result: {result}")
        self.assertEqual(result, expected)

    def test_llama_gptq_int4_config(self):
        # Example from hugging-quants/Meta-Llama-3.1-8B-Instruct-GPTQ-INT4
        quant_config = {"bits": 4, "quant_method": "gptq", "group_size": 128}
        model_config = ModelConfig.__new__(ModelConfig)
        model_config._parse_quant_hf_config = MagicMock(return_value=quant_config)

        expected = "quant=gptq, bits=4"
        result = model_config.get_quantization_config_log_str()
        print(f"\n[Test Llama GPTQ] Result: {result}")
        self.assertEqual(result, expected)

    def test_awq_config(self):
        quant_config = {
            "quant_method": "awq",
            "bits": 4,
            "group_size": 128,
        }
        model_config = ModelConfig.__new__(ModelConfig)
        model_config._parse_quant_hf_config = MagicMock(return_value=quant_config)

        expected = "quant=awq, bits=4"
        result = model_config.get_quantization_config_log_str()
        print(f"\n[Test AWQ] Result: {result}")
        self.assertEqual(result, expected)

    def test_modelopt_nvfp4(self):
        quant_config = {"quant_method": "modelopt_fp4", "quant_algo": "NVFP4"}
        model_config = ModelConfig.__new__(ModelConfig)
        model_config._parse_quant_hf_config = MagicMock(return_value=quant_config)

        expected = "quant=modelopt_fp4, quant_algo=NVFP4"
        result = model_config.get_quantization_config_log_str()
        print(f"\n[Test ModelOpt] Result: {result}")
        self.assertEqual(result, expected)

    def test_no_quant_config(self):
        model_config = ModelConfig.__new__(ModelConfig)
        model_config._parse_quant_hf_config = MagicMock(return_value=None)

        result = model_config.get_quantization_config_log_str()
        print(f"\n[Test No Quant] Result: {result}")
        self.assertIsNone(result)


class TestDraftQuantInheritance(CustomTestCase):
    # When draft quantization is unset, server_args copies the target's onto the
    # draft. An unquantized draft checkpoint has no matching quant config, so the
    # inherited value must be cleared (SGLang analog of vLLM #25883).
    def _model_config(self, *, is_draft_model, quantization):
        model_config = ModelConfig.__new__(ModelConfig)
        model_config.is_draft_model = is_draft_model
        model_config.is_draft_quantization_explicit = False
        model_config.quantization = quantization
        model_config._parse_quant_hf_config = MagicMock(return_value=None)
        model_config._find_quant_modelslim_config = MagicMock(return_value=None)
        return model_config

    def test_draft_without_config_drops_inherited_quant(self):
        model_config = self._model_config(is_draft_model=True, quantization="awq")
        model_config._verify_quantization()
        self.assertIsNone(model_config.quantization)

    def test_non_draft_keeps_quant(self):
        model_config = self._model_config(is_draft_model=False, quantization="fp8")
        model_config._verify_quantization()
        self.assertEqual(model_config.quantization, "fp8")

    def test_explicit_draft_quantization_is_preserved(self):
        for quantization in ("fp8", "nvfp4_online"):
            with self.subTest(quantization=quantization):
                model_config = self._model_config(
                    is_draft_model=True, quantization=quantization
                )
                model_config.is_draft_quantization_explicit = True
                model_config._verify_quantization()
                self.assertEqual(model_config.quantization, quantization)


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
