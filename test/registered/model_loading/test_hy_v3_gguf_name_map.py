"""CPU-only checks for the HYV3 (Hy-MT3) GGUF tensor name map."""

import unittest

from types import SimpleNamespace

from sglang.srt.model_loader.gguf_name_maps import build_hy_v3_name_map
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _config(**kwargs):
    values = dict(
        num_hidden_layers=3,
        first_k_dense_replace=1,
        num_shared_experts=1,
    )
    values.update(kwargs)
    return SimpleNamespace(**values)


class TestHyV3GGUFNameMap(CustomTestCase):
    def test_global_and_per_layer_tensors_are_mapped(self):
        name_map = build_hy_v3_name_map(_config())
        self.assertEqual(name_map["token_embd.weight"], "model.embed_tokens.weight")
        self.assertEqual(name_map["output_norm.weight"], "model.norm.weight")
        self.assertEqual(name_map["output.weight"], "lm_head.weight")
        self.assertEqual(
            name_map["blk.2.attn_q.weight"],
            "model.layers.2.self_attn.q_proj.weight",
        )
        self.assertEqual(
            name_map["blk.2.attn_q_norm.weight"],
            "model.layers.2.self_attn.q_norm.weight",
        )

    def test_dense_and_sparse_mlp_tensors_differ_by_layer(self):
        name_map = build_hy_v3_name_map(_config())
        self.assertEqual(
            name_map["blk.0.ffn_gate.weight"], "model.layers.0.mlp.gate_proj.weight"
        )
        self.assertNotIn("blk.0.ffn_gate_inp.weight", name_map)
        self.assertEqual(
            name_map["blk.1.ffn_gate_inp.weight"], "model.layers.1.mlp.gate.weight"
        )
        self.assertEqual(
            name_map["blk.1.exp_probs_b"], "model.layers.1.mlp.expert_bias"
        )
        self.assertEqual(
            name_map["blk.1.ffn_gate_shexp.weight"],
            "model.layers.1.mlp.shared_mlp.gate_proj.weight",
        )

    def test_packed_expert_tensors_are_deliberately_absent(self):
        name_map = build_hy_v3_name_map(_config())
        for name in name_map:
            self.assertNotIn("_exps", name)

    def test_no_shared_expert_tensors_without_shared_experts(self):
        name_map = build_hy_v3_name_map(_config(num_shared_experts=0))
        self.assertFalse(any("_shexp" in name for name in name_map))
        self.assertIn("blk.1.ffn_gate_inp.weight", name_map)

    def test_all_sparse_model_has_no_dense_mlp(self):
        name_map = build_hy_v3_name_map(_config(first_k_dense_replace=0))
        self.assertNotIn("blk.0.ffn_gate.weight", name_map)
        self.assertIn("blk.0.ffn_gate_inp.weight", name_map)

    def test_map_targets_are_unique_and_complete_for_a_48_layer_config(self):
        config = _config(num_hidden_layers=48, first_k_dense_replace=1)
        name_map = build_hy_v3_name_map(config)
        targets = list(name_map.values())
        self.assertEqual(len(targets), len(set(targets)))
        # 3 global + 48 * 8 attention/norm + 1 * 3 dense + 47 * (2 + 3) MoE.
        self.assertEqual(len(name_map), 625)


if __name__ == "__main__":
    unittest.main()
