"""Unit tests for unknown `.bias` warnings in Qwen3.5 weight loading."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.models.qwen3_5 import (
    Qwen3_5ForCausalLM,
    Qwen3_5ForConditionalGeneration,
    _is_gptq_extra_bias,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _DummyWeight(list):
    """Minimal tensor stand-in without requiring heavy runtime state."""


class _DummyModel:
    is_unused_checkpoint_weight = staticmethod(
        Qwen3_5ForCausalLM.is_unused_checkpoint_weight
    )

    def __init__(self, quant_config=None):
        self.config = SimpleNamespace(
            tie_word_embeddings=False,
            num_hidden_layers=1,
        )
        self.pp_group = SimpleNamespace(is_first_rank=True, is_last_rank=True)
        self.quant_config = quant_config
        self.pooler = None
        self.visual = object()

    def named_parameters(self, remove_duplicate=False):
        return []


class TestQwen35UnknownBiasWarning(CustomTestCase):
    def test_non_gptq_warns_once_on_unknown_bias(self):
        for cls in (Qwen3_5ForCausalLM, Qwen3_5ForConditionalGeneration):
            for bias_name in (
                "model.layers.0.self_attn.o_proj.bias",
                "model.layers.0.self_attn.q_proj.bias",
                "model.visual.blocks.0.attn.qkv.bias",
            ):
                if cls is Qwen3_5ForCausalLM and "visual" in bias_name:
                    continue
                with self.subTest(cls=cls.__name__, bias_name=bias_name):
                    model = _DummyModel(quant_config=None)
                    with patch("sglang.srt.models.qwen3_5.logger") as mock_logger:
                        loaded = cls.load_weights(model, [(bias_name, _DummyWeight())])
                    self.assertEqual(loaded, set())
                    mock_logger.warning.assert_called_once()
                    self.assertIn(
                        "not found in params_dict",
                        mock_logger.warning.call_args.args[0],
                    )

    def test_gptq_skips_text_bias_but_warns_on_visual_bias(self):
        for quant_name in ("gptq", "gptq_marlin"):
            quant_config = SimpleNamespace(get_name=lambda n=quant_name: n)
            with self.subTest(quant_name=quant_name):
                causal_model = _DummyModel(quant_config=quant_config)
                with patch("sglang.srt.models.qwen3_5.logger") as mock_logger:
                    loaded = Qwen3_5ForCausalLM.load_weights(
                        causal_model,
                        [
                            ("model.layers.0.self_attn.q_proj.bias", _DummyWeight()),
                            ("model.layers.0.self_attn.o_proj.bias", _DummyWeight()),
                        ],
                    )
                self.assertEqual(loaded, set())
                mock_logger.warning.assert_not_called()

                vl_model = _DummyModel(quant_config=quant_config)
                with patch("sglang.srt.models.qwen3_5.logger") as mock_logger:
                    loaded = Qwen3_5ForConditionalGeneration.load_weights(
                        vl_model,
                        [
                            ("model.layers.0.self_attn.o_proj.bias", _DummyWeight()),
                            ("model.visual.blocks.0.attn.qkv.bias", _DummyWeight()),
                        ],
                    )
                self.assertEqual(loaded, set())
                mock_logger.warning.assert_called_once()
                self.assertIn(
                    "visual.blocks.0.attn.qkv_proj.bias",
                    mock_logger.warning.call_args.args[0],
                )

    def test_is_gptq_extra_bias_helper(self):
        self.assertFalse(_is_gptq_extra_bias(None, "model.layers.0.o_proj.bias"))
        self.assertFalse(
            _is_gptq_extra_bias(
                SimpleNamespace(get_name=lambda: "fp8"),
                "model.layers.0.o_proj.bias",
            )
        )
        self.assertTrue(
            _is_gptq_extra_bias(
                SimpleNamespace(
                    get_name=lambda: "moe_wna16", linear_quant_method="gptq"
                ),
                "model.layers.0.o_proj.bias",
            )
        )
        self.assertFalse(
            _is_gptq_extra_bias(
                SimpleNamespace(
                    get_name=lambda: "moe_wna16", linear_quant_method="awq"
                ),
                "model.layers.0.o_proj.bias",
            )
        )
        self.assertTrue(
            _is_gptq_extra_bias(
                SimpleNamespace(
                    get_name=lambda: "auto-round",
                    packing_format="auto_round:auto_gptq",
                ),
                "model.layers.0.o_proj.bias",
            )
        )


if __name__ == "__main__":
    unittest.main()
