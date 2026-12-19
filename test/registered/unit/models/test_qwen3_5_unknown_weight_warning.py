import unittest
from types import SimpleNamespace

import torch
from sglang.srt.layers.quantization.gptq.gptq import GPTQMarlinConfig
from sglang.srt.models.qwen3_5 import (
    Qwen3_5ForCausalLM,
    Qwen3_5ForConditionalGeneration,
    Qwen3_5MoeForCausalLM,
    Qwen3_5MoeForConditionalGeneration,
    _is_visual_param,
    _should_ignore_missing_extra_param,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _make_gptq_marlin_config():
    return GPTQMarlinConfig(
        weight_bits=4,
        group_size=128,
        desc_act=False,
        is_sym=True,
        lm_head_quantized=False,
        dynamic={},
        full_config={},
    )


def _make_quant_config(name="modelopt_fp4", **attrs):
    return SimpleNamespace(get_name=lambda: name, **attrs)


def _make_dummy_model(quant_config=None, with_visual=False, private_quant_config=False):
    class _DummyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = torch.nn.Module()
            self.model.embed_tokens = torch.nn.Linear(4, 4, bias=False)
            self.model.layers = torch.nn.ModuleList()
            self.model.start_layer = 0
            self.model.end_layer = 0
            if with_visual:
                self.visual = torch.nn.Module()
                self.visual.merger = torch.nn.Module()
                self.visual.merger.linear_fc2 = torch.nn.Linear(4, 4, bias=True)
                with torch.no_grad():
                    self.visual.merger.linear_fc2.bias.zero_()

            self.config = SimpleNamespace(
                num_experts=0,
                tie_word_embeddings=False,
                encoder_only=False,
            )
            if private_quant_config:
                self._quant_config = quant_config
            else:
                self.quant_config = quant_config
            self.pp_group = SimpleNamespace(is_last_rank=False)
            self.enable_shared_expert_fusion = False
            self.num_fused_shared_experts = 0
            self.pooler = None

    return _DummyModel()


class TestQwen35UnknownBiasWarning(unittest.TestCase):
    def test_vl_unquantized_warns_on_unknown_and_copies_known_vision_bias(self):
        model = _make_dummy_model(quant_config=None, with_visual=True)
        expected_bias = torch.tensor([1.0, 2.0, 3.0, 4.0])
        weights = [
            ("model.visual.merger.linear_fc2.bias", expected_bias),
            ("model.visual.merger.linear_fc2_renamed.weight", torch.zeros(4, 4)),
            ("model.visual.merger.linear_fc2_renamed.bias", torch.zeros(4)),
        ]

        with self.assertLogs("sglang.srt.models.qwen3_5", level="WARNING") as cm:
            loaded = Qwen3_5ForConditionalGeneration.load_weights(model, weights)

        messages = "\n".join(cm.output)
        self.assertIn(
            "Parameter visual.merger.linear_fc2_renamed.weight not found in params_dict",
            messages,
        )
        self.assertIn(
            "Parameter visual.merger.linear_fc2_renamed.bias not found in params_dict",
            messages,
        )
        self.assertEqual(loaded, {"visual.merger.linear_fc2.bias"})
        self.assertTrue(
            torch.equal(model.visual.merger.linear_fc2.bias.data, expected_bias)
        )

    def test_vl_gptq_warns_on_unknown_vision_bias_but_skips_extra_text_bias(self):
        model = _make_dummy_model(
            quant_config=_make_gptq_marlin_config(), with_visual=True
        )
        weights = [
            ("model.visual.merger.linear_fc2_renamed.bias", torch.zeros(4)),
            ("model.layers.0.mlp.down_proj.bias", torch.zeros(4)),
            ("model.layers.0.visual_adapter.bias", torch.zeros(4)),
        ]

        with self.assertLogs("sglang.srt.models.qwen3_5", level="WARNING") as cm:
            loaded = Qwen3_5ForConditionalGeneration.load_weights(model, weights)

        messages = "\n".join(cm.output)
        self.assertIn(
            "Parameter visual.merger.linear_fc2_renamed.bias not found in params_dict",
            messages,
        )
        self.assertNotIn("down_proj.bias", messages)
        self.assertNotIn("visual_adapter.bias", messages)
        self.assertEqual(loaded, set())

    def test_vl_non_gptq_quant_warns_on_unknown_text_and_vision_bias(self):
        model = _make_dummy_model(
            quant_config=_make_quant_config("fp8"), with_visual=True
        )
        weights = [
            ("model.visual.merger.linear_fc2_renamed.bias", torch.zeros(4)),
            ("model.layers.0.mlp.down_proj_renamed.bias", torch.zeros(4)),
        ]

        with self.assertLogs("sglang.srt.models.qwen3_5", level="WARNING") as cm:
            loaded = Qwen3_5ForConditionalGeneration.load_weights(model, weights)

        messages = "\n".join(cm.output)
        self.assertIn(
            "Parameter visual.merger.linear_fc2_renamed.bias not found in params_dict",
            messages,
        )
        self.assertIn(
            "Parameter model.layers.0.mlp.down_proj_renamed.bias not found in params_dict",
            messages,
        )
        self.assertEqual(loaded, set())

    def test_moe_vl_unquantized_warns_and_copies_known_vision_bias(self):
        model = _make_dummy_model(quant_config=None, with_visual=True)
        expected_bias = torch.tensor([5.0, 6.0, 7.0, 8.0])
        weights = [
            ("visual.merger.linear_fc2.bias", expected_bias),
            ("model.visual.merger.linear_fc2_renamed.weight", torch.zeros(4, 4)),
            ("model.visual.merger.linear_fc2_renamed.bias", torch.zeros(4)),
        ]

        with self.assertLogs("sglang.srt.models.qwen3_5", level="WARNING") as cm:
            loaded = Qwen3_5MoeForConditionalGeneration.load_weights(model, weights)

        messages = "\n".join(cm.output)
        self.assertIn(
            "Parameter visual.merger.linear_fc2_renamed.weight not found in params_dict",
            messages,
        )
        self.assertIn(
            "Parameter visual.merger.linear_fc2_renamed.bias not found in params_dict",
            messages,
        )
        self.assertEqual(loaded, {"visual.merger.linear_fc2.bias"})
        self.assertTrue(
            torch.equal(model.visual.merger.linear_fc2.bias.data, expected_bias)
        )

    def test_moe_vl_quant_handles_gptq_bias_and_modelopt_scales(self):
        gptq_model = _make_dummy_model(
            quant_config=_make_gptq_marlin_config(), with_visual=True
        )
        with self.assertLogs("sglang.srt.models.qwen3_5", level="WARNING") as cm:
            loaded = Qwen3_5MoeForConditionalGeneration.load_weights(
                gptq_model,
                [
                    ("model.visual.merger.linear_fc2_renamed.bias", torch.zeros(4)),
                    ("model.layers.0.mlp.down_proj.bias", torch.zeros(4)),
                    ("model.layers.0.mlp.down_proj.weight_scale", torch.ones(1)),
                ],
            )
        messages = "\n".join(cm.output)
        self.assertIn(
            "Parameter visual.merger.linear_fc2_renamed.bias not found in params_dict",
            messages,
        )
        self.assertIn(
            "Parameter model.layers.0.mlp.down_proj.weight_scale not found in params_dict",
            messages,
        )
        self.assertNotIn("down_proj.bias", messages)
        self.assertEqual(loaded, set())

        modelopt_model = _make_dummy_model(
            quant_config=_make_quant_config("modelopt_fp4"), with_visual=True
        )
        with self.assertLogs("sglang.srt.models.qwen3_5", level="WARNING") as cm:
            loaded = Qwen3_5MoeForConditionalGeneration.load_weights(
                modelopt_model,
                [
                    ("model.visual.merger.linear_fc2_renamed.bias", torch.zeros(4)),
                    ("model.layers.0.mlp.down_proj_renamed.bias", torch.zeros(4)),
                    ("model.layers.0.attn.k_scale", torch.ones(1)),
                ],
            )
        messages = "\n".join(cm.output)
        self.assertIn(
            "Parameter visual.merger.linear_fc2_renamed.bias not found in params_dict",
            messages,
        )
        self.assertIn(
            "Parameter model.layers.0.mlp.down_proj_renamed.bias not found in params_dict",
            messages,
        )
        self.assertNotIn("attn.k_scale", messages)
        self.assertEqual(loaded, set())

    def test_quant_config_format_specificity_and_visual_namespace(self):
        self.assertTrue(_is_visual_param("visual.blocks.0.attn.qkv.bias"))
        self.assertTrue(_is_visual_param("model.visual.blocks.0.attn.qkv.bias"))
        self.assertFalse(_is_visual_param("model.layers.0.visual_adapter.bias"))

        moe_gptq = _make_quant_config("moe_wna16", linear_quant_method="gptq")
        moe_awq = _make_quant_config("moe_wna16", linear_quant_method="awq")
        ar_gptq = _make_quant_config(
            "auto-round", packing_format="auto_round:auto_gptq"
        )
        ar_awq = _make_quant_config("auto-round", packing_format="auto_round:auto_awq")
        fp8 = _make_quant_config("fp8")

        self.assertTrue(
            _should_ignore_missing_extra_param(
                "model.layers.0.mlp.down_proj.bias", moe_gptq, (".bias",)
            )
        )
        self.assertFalse(
            _should_ignore_missing_extra_param(
                "model.layers.0.mlp.down_proj.bias", moe_awq, (".bias",)
            )
        )
        self.assertTrue(
            _should_ignore_missing_extra_param(
                "model.layers.0.mlp.down_proj.bias", ar_gptq, (".bias",)
            )
        )
        self.assertFalse(
            _should_ignore_missing_extra_param(
                "model.layers.0.mlp.down_proj.bias", ar_awq, (".bias",)
            )
        )
        self.assertFalse(
            _should_ignore_missing_extra_param(
                "model.layers.0.attn.k_scale", fp8, (".k_scale",)
            )
        )

    def test_causal_lm_dense_and_moe_warn_on_unknown_bias_when_unquantized(self):
        for model_cls in (Qwen3_5ForCausalLM, Qwen3_5MoeForCausalLM):
            with self.subTest(model_cls=model_cls.__name__):
                unquant = _make_dummy_model(
                    quant_config=None, private_quant_config=True
                )
                self.assertFalse(hasattr(unquant, "quant_config"))
                with self.assertLogs(
                    "sglang.srt.models.qwen3_5", level="WARNING"
                ) as cm:
                    loaded = model_cls.load_weights(
                        unquant,
                        [
                            ("model.embed_tokens.weight", torch.ones(4, 4)),
                            (
                                "model.layers.0.mlp.down_proj_renamed.weight",
                                torch.zeros(4, 4),
                            ),
                            (
                                "model.layers.0.mlp.down_proj_renamed.bias",
                                torch.zeros(4),
                            ),
                            (
                                "model.layers.0.visual_adapter.bias",
                                torch.zeros(4),
                            ),
                        ],
                    )
                messages = "\n".join(cm.output)
                self.assertIn(
                    "Parameter model.layers.0.mlp.down_proj_renamed.weight not found in params_dict",
                    messages,
                )
                self.assertIn(
                    "Parameter model.layers.0.mlp.down_proj_renamed.bias not found in params_dict",
                    messages,
                )
                self.assertIn(
                    "Parameter model.layers.0.visual_adapter.bias not found in params_dict",
                    messages,
                )
                self.assertEqual(loaded, {"model.embed_tokens.weight"})

                gptq = _make_dummy_model(
                    quant_config=_make_gptq_marlin_config(),
                    private_quant_config=True,
                )
                self.assertFalse(hasattr(gptq, "quant_config"))
                with self.assertNoLogs("sglang.srt.models.qwen3_5", level="WARNING"):
                    loaded = model_cls.load_weights(
                        gptq,
                        [("model.layers.0.mlp.down_proj.bias", torch.zeros(4))],
                    )
                self.assertEqual(loaded, set())


if __name__ == "__main__":
    unittest.main()
