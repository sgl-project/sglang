"""Qwen3-MoE loads routed experts stacked the way transformers v5 holds them."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import unittest
from types import SimpleNamespace

import torch

from sglang.srt.models.qwen3_moe import Qwen3MoeForCausalLM
from sglang.test.test_utils import CustomTestCase

NUM_EXPERTS, INTERMEDIATE, HIDDEN = 4, 3, 5


def _load_experts(weights):
    loaded = {}

    def record(param, weight, name, shard_id, expert_id):
        loaded[shard_id, expert_id] = weight.clone()

    experts = torch.nn.Module()
    experts.w13_weight = torch.nn.Parameter(
        torch.zeros(NUM_EXPERTS, 2 * INTERMEDIATE, HIDDEN), requires_grad=False
    )
    experts.w2_weight = torch.nn.Parameter(
        torch.zeros(NUM_EXPERTS, HIDDEN, INTERMEDIATE), requires_grad=False
    )
    experts.w13_weight.weight_loader = experts.w2_weight.weight_loader = record

    model = Qwen3MoeForCausalLM.__new__(Qwen3MoeForCausalLM)
    torch.nn.Module.__init__(model)
    model.model = torch.nn.Module()
    model.model.layers = torch.nn.ModuleList([torch.nn.Module()])
    model.model.start_layer, model.model.end_layer = 0, 1
    model.model.layers[0].mlp = torch.nn.Module()
    model.model.layers[0].mlp.experts = experts
    model.config = SimpleNamespace(num_experts=NUM_EXPERTS)
    model.load_weights(weights)
    return loaded


class TestQwen3MoeFusedExpertLoader(CustomTestCase):
    def test_stacked_and_per_expert_names_load_the_same_weights(self):
        """transformers v5 stacks experts as gate_up_proj [E, 2I, H] (gate rows
        first) and down_proj [E, H, I]; both must load like per-expert names."""
        gate_up = torch.randn(NUM_EXPERTS, 2 * INTERMEDIATE, HIDDEN)
        down = torch.randn(NUM_EXPERTS, HIDDEN, INTERMEDIATE)
        prefix = "model.layers.0.mlp.experts"

        stacked = _load_experts(
            [(f"{prefix}.gate_up_proj", gate_up), (f"{prefix}.down_proj", down)]
        )
        per_expert = _load_experts(
            [
                (f"{prefix}.{e}.{proj}.weight", weight)
                for e in range(NUM_EXPERTS)
                for proj, weight in zip(
                    ("gate_proj", "up_proj", "down_proj"),
                    (*gate_up[e].chunk(2, dim=0), down[e]),
                )
            ]
        )

        self.assertEqual(len(per_expert), 3 * NUM_EXPERTS)
        self.assertEqual(stacked.keys(), per_expert.keys())
        for key in per_expert:
            self.assertTrue(torch.equal(stacked[key], per_expert[key]), key)


if __name__ == "__main__":
    unittest.main()
