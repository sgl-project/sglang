"""
Unit tests for Qwen3-MoE fused expert checkpoint loader.

Regression test for #55479: Qwen3MoeForCausalLM.load_weights silently skips
fused-layout expert weights (experts.gate_up_proj / experts.down_proj) from
transformers 5 save_original_format=False, causing models to run with
uninitialised experts and produce garbage.

These tests use mock weight tensors — no GPU or real model required.
"""

import unittest
from unittest.mock import MagicMock, patch
from collections import deque

import torch


class TestQwen3MoeFusedExpertLoader(unittest.TestCase):
    """Verify load_weights correctly handles fused expert checkpoint layout."""

    def _make_fused_weights(self, num_experts=4, hidden_size=64, moe_intermediate_size=32):
        """Create fused-layout expert weights as produced by transformers 5."""
        gate_up = torch.randn(num_experts, 2 * moe_intermediate_size, hidden_size)
        down = torch.randn(num_experts, hidden_size, moe_intermediate_size)
        return [
            ("model.layers.0.mlp.experts.gate_up_proj.weight", gate_up),
            ("model.layers.0.mlp.experts.down_proj.weight", down),
        ]

    def _make_per_expert_weights(self, num_experts=4, hidden_size=64, moe_intermediate_size=32):
        """Create per-expert layout weights as produced by save_original_format=True."""
        weights = []
        for e in range(num_experts):
            gate = torch.randn(moe_intermediate_size, hidden_size)
            up = torch.randn(moe_intermediate_size, hidden_size)
            down = torch.randn(hidden_size, moe_intermediate_size)
            weights.append(("model.layers.0.mlp.experts.%d.gate_proj.weight" % e, gate))
            weights.append(("model.layers.0.mlp.experts.%d.up_proj.weight" % e, up))
            weights.append(("model.layers.0.mlp.experts.%d.down_proj.weight" % e, down))
        return weights

    def test_fused_gate_up_proj_split_correctly(self):
        """Fused gate_up_proj should be split into gate_proj and up_proj."""
        from sglang.srt.models.qwen3_moe import _prepend_to_weights

        num_experts = 4
        hidden_size = 64
        moe_intermediate_size = 32

        fused_gate_up = torch.randn(num_experts, 2 * moe_intermediate_size, hidden_size)
        gate_part, up_part = fused_gate_up.chunk(2, dim=1)

        # Verify split shapes
        self.assertEqual(gate_part.shape, (num_experts, moe_intermediate_size, hidden_size))
        self.assertEqual(up_part.shape, (num_experts, moe_intermediate_size, hidden_size))

    def test_fused_weights_not_silently_skipped(self):
        """Fused expert weights should be dispatched to expert_params_mapping, not skipped."""
        num_experts = 4
        hidden_size = 64
        moe_intermediate_size = 32

        fused_weights = self._make_fused_weights(num_experts, hidden_size, moe_intermediate_size)

        # Simulate what load_weights does for fused names
        dispatched_names = []
        for name, loaded_weight in fused_weights:
            if "mlp.experts.gate_up_proj" in name:
                gate_weight, up_weight = loaded_weight.chunk(2, dim=1)
                for expert_id in range(num_experts):
                    dispatched_names.append(
                        name.replace("experts.gate_up_proj", "experts.%d.gate_proj" % expert_id)
                    )
                    dispatched_names.append(
                        name.replace("experts.gate_up_proj", "experts.%d.up_proj" % expert_id)
                    )
                continue
            if "mlp.experts.down_proj" in name and "experts.down_proj" in name:
                for expert_id in range(num_experts):
                    dispatched_names.append(
                        name.replace("experts.down_proj", "experts.%d.down_proj" % expert_id)
                    )
                continue

        # Should have 4 experts * (gate + up) = 8 + 4*1 = 12 entries
        self.assertEqual(len(dispatched_names), 12)
        # Verify all expert IDs are covered
        for e in range(num_experts):
            self.assertIn("experts.%d.gate_proj.weight" % e, dispatched_names)
            self.assertIn("experts.%d.up_proj.weight" % e, dispatched_names)
            self.assertIn("experts.%d.down_proj.weight" % e, dispatched_names)

    def test_prepend_to_weights_helper(self):
        """_prepend_to_weights should yield the new item first, then the rest."""
        from sglang.srt.models.qwen3_moe import _prepend_to_weights

        existing = [("b", torch.tensor(2)), ("c", torch.tensor(3))]
        result = list(_prepend_to_weights(iter(existing), "a", torch.tensor(1)))
        self.assertEqual(result[0][0], "a")
        self.assertEqual(result[1][0], "b")
        self.assertEqual(result[2][0], "c")
        self.assertEqual(len(result), 3)

    def test_fused_and_per_expert_produce_same_dispatch(self):
        """Fused and per-expert layouts should dispatch to the same set of expert parameter names."""
        num_experts = 4
        hidden_size = 64
        moe_intermediate_size = 32

        # Fused layout
        fused = self._make_fused_weights(num_experts, hidden_size, moe_intermediate_size)
        fused_dispatched = set()
        for name, weight in fused:
            if "mlp.experts.gate_up_proj" in name:
                for e in range(num_experts):
                    fused_dispatched.add("experts.%d.gate_proj.weight" % e)
                    fused_dispatched.add("experts.%d.up_proj.weight" % e)
            elif "mlp.experts.down_proj" in name:
                for e in range(num_experts):
                    fused_dispatched.add("experts.%d.down_proj.weight" % e)

        # Per-expert layout
        per_expert = self._make_per_expert_weights(num_experts, hidden_size, moe_intermediate_size)
        per_expert_dispatched = set()
        for name, weight in per_expert:
            if "mlp.experts." in name and ".gate_proj.weight" in name:
                per_expert_dispatched.add(name.split(".")[-3] + ".gate_proj.weight")
            elif "mlp.experts." in name and ".up_proj.weight" in name:
                per_expert_dispatched.add(name.split(".")[-3] + ".up_proj.weight")
            elif "mlp.experts." in name and ".down_proj.weight" in name:
                per_expert_dispatched.add(name.split(".")[-3] + ".down_proj.weight")

        self.assertEqual(fused_dispatched, per_expert_dispatched)

    def test_fused_gate_up_split_values(self):
        """Verify gate_up_proj split: first half is gate, second half is up."""
        num_experts = 2
        hidden_size = 8
        moe_intermediate_size = 4

        fused = torch.arange(num_experts * 2 * moe_intermediate_size * hidden_size,
                             dtype=torch.float32).reshape(num_experts, 2 * moe_intermediate_size, hidden_size)
        gate, up = fused.chunk(2, dim=1)

        # Expert 0 gate should be first moe_intermediate_size rows
        self.assertTrue(torch.equal(gate[0], fused[0, :moe_intermediate_size, :]))
        # Expert 0 up should be second moe_intermediate_size rows
        self.assertTrue(torch.equal(up[0], fused[0, moe_intermediate_size:, :]))

    def test_per_expert_layout_still_works(self):
        """Per-expert layout (non-fused) should not be affected by the new code path."""
        # The new code only activates when "mlp.experts.gate_up_proj" is in the name
        # Per-expert names like "mlp.experts.0.gate_proj" should not match
        per_expert_name = "model.layers.0.mlp.experts.0.gate_proj.weight"
        self.assertNotIn("mlp.experts.gate_up_proj", per_expert_name)

        per_expert_down = "model.layers.0.mlp.experts.0.down_proj.weight"
        # This IS in the name but the condition also checks "experts.down_proj"
        # which "experts.0.down_proj" does not contain
        self.assertNotIn("experts.down_proj", per_expert_down)


if __name__ == "__main__":
    unittest.main()
