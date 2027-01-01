"""Unit tests for granitemoe_load_split_experts.

Compressed-tensors checkpoints (llmcompressor) store MoE experts one tensor per
expert per projection -- `experts.<id>.{gate,up,down}_proj.{weight,weight_scale}`
-- while the unquantized HF checkpoint packs them into `input_linear` /
`output_linear`. Only the packed layout was recognised, so every split expert
tensor fell through to a `logger.warning(...not found in params_dict)` and was
silently dropped: the server started normally and then emitted garbage
("capital capital capital..." instead of " Paris.").
"""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=8, suite="base-a-test-cpu")

import unittest
from types import SimpleNamespace

import torch
from torch import nn

from sglang.srt.layers.moe.fused_moe_triton import FusedMoE
from sglang.srt.model_loader.auto_loader import WeightsMapper
from sglang.srt.models.granitemoe import (
    granitemoe_load_packed_experts,
    granitemoe_load_split_experts,
)
from sglang.srt.models.transformers import TransformersMoEForCausalLM
from sglang.test.test_utils import CustomTestCase

NUM_EXPERTS = 4
PREFIX = "model.layers.0.block_sparse_moe"


class _RecordingParam:
    """Deliberately rejects `return_success`: no loader in the tree accepts
    it, so a caller passing it raises TypeError here."""

    def __init__(self, calls):
        self._calls = calls

    def weight_loader(self, param, loaded_weight, name, shard_id, expert_id):
        self._calls.append(
            {
                "name": name,
                "shard_id": shard_id,
                "expert_id": expert_id,
                "value": loaded_weight,
            }
        )


def _mapping(num_experts=NUM_EXPERTS):
    return FusedMoE.make_expert_params_mapping(
        ckpt_gate_proj_name="gate_proj",
        ckpt_down_proj_name="down_proj",
        ckpt_up_proj_name="up_proj",
        num_experts=num_experts,
    )


def _run(weights, params_dict=None, calls=None):
    """Drive the loader, returning (passed_through, calls)."""
    calls = [] if calls is None else calls
    if params_dict is None:
        params_dict = _AutoParams(calls)
    passed_through = list(
        granitemoe_load_split_experts(
            weights,
            expert_params_mapping=_mapping(),
            params_dict=params_dict,
        )
    )
    return passed_through, calls


class _AutoParams(dict):
    """params_dict that materialises a recording param for any requested name."""

    def __init__(self, calls):
        super().__init__()
        self._calls = calls

    def __getitem__(self, key):
        if key not in self:
            super().__setitem__(key, _RecordingParam(self._calls))
        return super().__getitem__(key)


class TestGraniteMoeLoadSplitExperts(CustomTestCase):
    def test_split_experts_are_loaded_not_passed_through(self):
        """The bug: these tensors reached the generic path and were dropped."""
        weights = [
            (f"{PREFIX}.experts.3.gate_proj.weight", torch.zeros(2)),
            (f"{PREFIX}.experts.3.up_proj.weight", torch.zeros(2)),
            (f"{PREFIX}.experts.1.down_proj.weight", torch.zeros(2)),
        ]
        passed_through, calls = _run(weights)

        self.assertEqual(passed_through, [], "split experts must not fall through")
        self.assertEqual(len(calls), 3)
        self.assertEqual(
            [(c["name"], c["shard_id"], c["expert_id"]) for c in calls],
            [
                (f"{PREFIX}.experts.w13_weight", "w1", 3),
                (f"{PREFIX}.experts.w13_weight", "w3", 3),
                (f"{PREFIX}.experts.w2_weight", "w2", 1),
            ],
        )

    def test_scale_keeps_its_suffix(self):
        """FusedMoE's loader dispatches on substrings of the name it is handed,
        so a scale must arrive as `*_weight_scale`. Handing it `*_weight` would
        load the scale as if it were the weight."""
        weights = [
            (f"{PREFIX}.experts.0.gate_proj.weight_scale", torch.zeros(1)),
            (f"{PREFIX}.experts.0.down_proj.weight_scale", torch.zeros(1)),
        ]
        _, calls = _run(weights)

        self.assertEqual(
            [c["name"] for c in calls],
            [
                f"{PREFIX}.experts.w13_weight_scale",
                f"{PREFIX}.experts.w2_weight_scale",
            ],
        )

    def test_every_expert_and_projection_is_loaded(self):
        """A missing (expert, projection) pair is the silent-drop bug: nothing
        matches and those weights never reach the layer."""
        weights = [
            (f"{PREFIX}.experts.{e}.{proj}.{suffix}", torch.zeros(1))
            for e in range(NUM_EXPERTS)
            for proj in ("gate_proj", "up_proj", "down_proj")
            for suffix in ("weight", "weight_scale")
        ]
        passed_through, calls = _run(weights)

        self.assertEqual(passed_through, [])
        self.assertEqual(len(calls), len(weights))
        self.assertEqual(
            {(c["expert_id"], c["shard_id"]) for c in calls},
            {(e, s) for e in range(NUM_EXPERTS) for s in ("w1", "w2", "w3")},
        )

    def test_non_expert_tensors_pass_through_untouched(self):
        weights = [
            ("model.layers.0.self_attn.q_proj.weight", torch.zeros(1)),
            ("model.layers.0.self_attn.q_proj.weight_scale", torch.zeros(1)),
            (f"{PREFIX}.router.layer.weight", torch.zeros(1)),
            ("model.layers.0.input_layernorm.weight", torch.zeros(1)),
            ("lm_head.weight", torch.zeros(1)),
        ]
        passed_through, calls = _run(weights)

        self.assertEqual([n for n, _ in passed_through], [n for n, _ in weights])
        self.assertEqual(calls, [])

    def test_unrecognised_expert_tensor_raises(self):
        """The original failure was silent. An expert tensor that matches no
        mapping must now fail the load instead of producing a garbage model."""
        weights = [(f"{PREFIX}.experts.0.mystery_proj.weight", torch.zeros(1))]
        with self.assertRaises(ValueError) as ctx:
            _run(weights)
        self.assertIn("unmatched MoE expert tensor", str(ctx.exception))


class TestGraniteMoeLoadPackedExperts(CustomTestCase):
    """The unquantized HF checkpoint packs every expert into one tensor per
    projection. A loader that is not FusedMoE's own, as the recording one
    here, gets it one expert per call."""

    def test_packed_experts_reach_the_loader_shard_by_shard(self):
        gate_up = torch.arange(NUM_EXPERTS * 6 * 2.0).view(NUM_EXPERTS, 6, 2)
        down = torch.arange(NUM_EXPERTS * 2 * 3.0).view(NUM_EXPERTS, 2, 3)
        calls = []
        passed_through = list(
            granitemoe_load_packed_experts(
                [
                    (f"{PREFIX}.experts.gate_up_proj", gate_up),
                    (f"{PREFIX}.gate.weight", torch.zeros(1)),
                    (f"{PREFIX}.experts.down_proj", down),
                ],
                params_dict=_AutoParams(calls),
            )
        )

        self.assertEqual([n for n, _ in passed_through], [f"{PREFIX}.gate.weight"])
        expected = [
            (f"{PREFIX}.experts.{param}", shard_id, expert_id, stack[expert_id])
            for param, shard_id, stack in (
                ("w13_weight", "w1", gate_up[:, :3]),
                ("w13_weight", "w3", gate_up[:, 3:]),
                ("w2_weight", "w2", down),
            )
            for expert_id in range(NUM_EXPERTS)
        ]
        self.assertEqual(
            [(c["name"], c["shard_id"], c["expert_id"]) for c in calls],
            [e[:3] for e in expected],
        )
        for call, (_, _, _, value) in zip(calls, expected):
            self.assertTrue(torch.equal(call["value"], value))


class TestTransformersGraniteMoeLoading(CustomTestCase):
    def test_legacy_packed_checkpoint(self):
        """The original checkpoint must load its packed experts and router."""
        model = TransformersMoEForCausalLM.__new__(TransformersMoEForCausalLM)
        nn.Module.__init__(model)
        model.text_config = SimpleNamespace(model_type="granitemoeshared")
        model.weight_mapper = WeightsMapper()
        model.skip_prefixes = []
        model.skip_substrs = []
        model.ignore_unexpected_prefixes = []
        model.ignore_unexpected_suffixes = []

        expert_weights = {}
        experts = nn.Module()
        experts.load_weights = expert_weights.update
        router = nn.Linear(2, 2, bias=False)
        block = nn.ModuleDict({"router": router, "experts": experts})
        model.model = nn.ModuleDict(
            {"layers": nn.ModuleList([nn.ModuleDict({"block_sparse_moe": block})])}
        )

        gate_up = torch.arange(16, dtype=torch.float32).reshape(2, 4, 2)
        down = torch.arange(8, dtype=torch.float32).reshape(2, 2, 2)
        routing = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
        model.load_weights(
            [
                (f"{PREFIX}.input_linear.weight", gate_up),
                (f"{PREFIX}.output_linear.weight", down),
                (f"{PREFIX}.router.layer.weight", routing),
            ]
        )

        torch.testing.assert_close(router.weight, routing)
        torch.testing.assert_close(
            expert_weights,
            {
                "0.w1.weight": gate_up[0, :2],
                "0.w2.weight": down[0],
                "0.w3.weight": gate_up[0, 2:],
                "1.w1.weight": gate_up[1, :2],
                "1.w2.weight": down[1],
                "1.w3.weight": gate_up[1, 2:],
            },
        )


if __name__ == "__main__":
    unittest.main()
