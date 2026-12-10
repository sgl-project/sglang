import unittest
from types import SimpleNamespace

import torch
from torch import nn

from sglang.srt.configs.step5 import Step5Config
from sglang.srt.models.step5 import Step5ForCausalLM
from sglang.srt.models.step5_mtp import Step5MTP
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _step5_with_norm_and_head() -> Step5ForCausalLM:
    model = Step5ForCausalLM.__new__(Step5ForCausalLM)
    nn.Module.__init__(model)
    model.config = SimpleNamespace(num_hidden_layers=1, moe_num_experts=1)
    model.model = nn.Module()
    model.model.norm = nn.Module()
    model.model.norm.weight = nn.Parameter(torch.zeros(4), requires_grad=False)
    model.lm_head = nn.Module()
    model.lm_head.weight = nn.Parameter(torch.zeros(2, 4), requires_grad=False)
    model._checkpoint_loaded = False
    return model


def _step5_with_fused_qkv() -> tuple[Step5ForCausalLM, list[str]]:
    model = Step5ForCausalLM.__new__(Step5ForCausalLM)
    nn.Module.__init__(model)
    model.config = SimpleNamespace(num_hidden_layers=1, moe_num_experts=1)
    qkv = nn.Parameter(torch.zeros(3, 4), requires_grad=False)
    shards = []
    qkv.weight_loader = lambda param, weight, shard: shards.append(shard)
    model.model = nn.Module()
    model.model.layers = nn.ModuleList([nn.Module()])
    model.model.layers[0].self_attn = nn.Module()
    model.model.layers[0].self_attn.qkv_proj = nn.Module()
    model.model.layers[0].self_attn.qkv_proj.weight = qkv
    model._checkpoint_loaded = False
    return model, shards


class TestStep5LoadWeights(CustomTestCase):
    def test_cold_load_missing_a_weight_raises(self):
        model = _step5_with_norm_and_head()
        with self.assertRaisesRegex(ValueError, "lm_head.weight"):
            model.load_weights([("model.norm.weight", torch.ones(4))])

    def test_cold_load_missing_one_fused_shard_raises(self):
        model, _ = _step5_with_fused_qkv()
        prefix = "model.layers.0.self_attn"
        with self.assertRaisesRegex(ValueError, r"qkv_proj.weight \['k'\]"):
            model.load_weights(
                [
                    (f"{prefix}.q_proj.weight", torch.ones(1, 4)),
                    (f"{prefix}.v_proj.weight", torch.ones(1, 4)),
                ]
            )

    def test_cold_load_of_a_stored_fused_projection_passes(self):
        model, shards = _step5_with_fused_qkv()
        model.model.layers[0].self_attn.qkv_proj.weight.weight_loader = (
            lambda param, weight, shard=None: shards.append(shard)
        )
        model.load_weights(
            [("model.layers.0.self_attn.qkv_proj.weight", torch.ones(3, 4))]
        )
        self.assertEqual(shards, [None])

    def test_updates_after_a_full_load_may_send_a_subset(self):
        model = _step5_with_norm_and_head()
        model.load_weights(
            [("model.norm.weight", torch.ones(4)), ("lm_head.weight", torch.ones(2, 4))]
        )
        model.load_weights([("model.norm.weight", torch.full((4,), 2.0))])
        self.assertTrue(torch.equal(model.model.norm.weight, torch.full((4,), 2.0)))

    def test_updates_after_a_dummy_load_may_send_a_subset(self):
        model = _step5_with_norm_and_head()
        model.post_load_weights()
        model.load_weights([("model.norm.weight", torch.ones(4))])
        self.assertTrue(torch.equal(model.model.norm.weight, torch.ones(4)))


def _step5_mtp_with_fused_qkv() -> Step5MTP:
    model = Step5MTP.__new__(Step5MTP)
    nn.Module.__init__(model)
    model.layer_id = 93
    qkv = nn.Parameter(torch.zeros(3, 4), requires_grad=False)
    qkv.weight_loader = lambda param, weight, shard: None
    model.decoder = nn.Module()
    model.decoder.self_attn = nn.Module()
    model.decoder.self_attn.qkv_proj = nn.Module()
    model.decoder.self_attn.qkv_proj.weight = qkv
    model._checkpoint_loaded = False
    return model


class TestStep5MTPWeightNames(CustomTestCase):
    def test_cold_load_missing_one_fused_shard_raises(self):
        model = _step5_mtp_with_fused_qkv()
        prefix = "model.layers.93.self_attn"
        with self.assertRaisesRegex(ValueError, r"qkv_proj.weight \['k'\]"):
            model.load_weights(
                [
                    (f"{prefix}.q_proj.weight", torch.ones(1, 4)),
                    (f"{prefix}.v_proj.weight", torch.ones(1, 4)),
                ]
            )

    def test_checkpoint_names_of_an_mtp_layer(self):
        model = Step5MTP.__new__(Step5MTP)
        model.layer_id = 93
        expected = {
            "enorm.weight": ("enorm.weight", None),
            "hnorm.weight": ("hnorm.weight", None),
            "eh_proj.weight": ("eh_proj.weight", None),
            "transformer.shared_head.norm.weight": ("norm.weight", None),
            "transformer.shared_head.output.weight": ("lm_head.weight", None),
            "input_layernorm.weight": ("decoder.input_layernorm.weight", None),
            "post_attention_layernorm.weight": (
                "decoder.post_attention_layernorm.weight",
                None,
            ),
            "self_attn.q_proj.weight": ("decoder.self_attn.qkv_proj.weight", "q"),
            "self_attn.k_proj.weight": ("decoder.self_attn.qkv_proj.weight", "k"),
            "self_attn.v_proj.weight": ("decoder.self_attn.qkv_proj.weight", "v"),
            "self_attn.o_proj.weight": ("decoder.self_attn.o_proj.weight", None),
            "self_attn.g_proj.weight": ("decoder.self_attn.g_proj.weight", None),
            "self_attn.q_norm.weight": ("decoder.self_attn.q_norm.weight", None),
            "self_attn.k_norm.weight": ("decoder.self_attn.k_norm.weight", None),
            "mlp.gate_proj.weight": ("decoder.mlp.gate_up_proj.weight", 0),
            "mlp.up_proj.weight": ("decoder.mlp.gate_up_proj.weight", 1),
            "mlp.down_proj.weight": ("decoder.mlp.down_proj.weight", None),
        }
        for local, target in expected.items():
            with self.subTest(local=local):
                self.assertEqual(model._target_name(f"model.layers.93.{local}"), target)
        self.assertIsNone(model._target_name("model.layers.92.enorm.weight"))
        self.assertIsNone(model._target_name("model.embed_tokens.weight"))


class TestStep5MTPConfig(CustomTestCase):
    def test_sliding_window_mtp_depths_are_local(self):
        config = Step5Config(
            num_hidden_layers=2,
            layer_types=["full_attention", "sliding_attention"]
            + ["sliding_attention", "full_attention", "sliding_attention"],
            num_nextn_predict_layers=3,
        )
        self.assertEqual(config.mtp_local_layer_ids, [0, 2])
        self.assertEqual(Step5Config(num_hidden_layers=2).mtp_local_layer_ids, [])

    def test_target_only_layer_types_still_load(self):
        config = Step5Config(
            num_hidden_layers=2,
            layer_types=["full_attention", "sliding_attention"],
            num_nextn_predict_layers=3,
        )
        self.assertEqual(config.mtp_local_layer_ids, [])
        config.layer_types = config.layer_types + ["sliding_attention"] * 3
        self.assertEqual(config.mtp_local_layer_ids, [0, 1, 2])


if __name__ == "__main__":
    unittest.main()
