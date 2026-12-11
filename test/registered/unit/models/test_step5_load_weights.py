import unittest
from types import SimpleNamespace

import torch
from torch import nn

from sglang.srt.models.step5 import Step5ForCausalLM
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


if __name__ == "__main__":
    unittest.main()
