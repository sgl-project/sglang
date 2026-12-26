"""Checkpoint layout before TP sharding and MXFP8 scale validation."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.configs.bailing_hybrid import BailingHybridConfig
from sglang.srt.model_loader.ling_csa_weights import LingCSAWeightCoverage
from sglang.srt.models import bailing_moe_v3
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


class TestLingCSAWeights(CustomTestCase):
    prefix = "model.layers.3.attention."
    config = BailingHybridConfig(
        hidden_size=8,
        q_lora_rank=4,
        index_compress_ratio=4,
        index_topk=2048,
        index_n_heads=2,
        num_experts=0,
        num_attention_heads=2,
        qk_nope_head_dim=2,
        v_head_dim=3,
        kv_lora_rank=4,
    )

    def test_split_mla_projections_interleave_by_head(self):
        target = torch.nn.Parameter(torch.zeros(10, 4), requires_grad=False)
        params = {self.prefix + "kv_b_proj.weight": target}
        model = SimpleNamespace(
            config=self.config,
            num_fused_shared_experts=0,
            quant_config=None,
            model=SimpleNamespace(start_layer=0, end_layer=4, layer_group_size=4),
            named_parameters=params.items,
            modules=lambda: iter(()),
            post_load_weights=Mock(),
        )
        k = torch.arange(16, dtype=torch.bfloat16).view(2, 2, 4)
        v = torch.arange(24, dtype=torch.bfloat16).view(2, 4, 3) + 20
        split = [(self.prefix + "w_vc", v), (self.prefix + "w_kc", k)]
        with (
            patch.object(bailing_moe_v3, "is_pp_missing_parameter", return_value=False),
            patch.object(bailing_moe_v3, "is_linear_layer", return_value=False),
        ):
            bailing_moe_v3.BailingMoeV3ForCausalLM.load_weights(model, split)
        expected = torch.cat([k[0], v[0].T, k[1], v[1].T]).float()
        torch.testing.assert_close(target, expected)

    def test_mxfp8_scale_contract(self):
        prefix = self.prefix + "indexer."
        name = prefix + "wq_b.weight_scale_inv"
        params = {
            prefix + "wq_b.weight": torch.empty(256, 4, dtype=torch.float8_e4m3fn),
            prefix + "wk.weight": torch.empty(128, 8, dtype=torch.float8_e4m3fn),
            prefix + "weights_proj.weight": torch.empty(2, 8, dtype=torch.bfloat16),
            prefix + "k_norm.weight": torch.ones(128),
            name: torch.ones(2, 1, dtype=torch.uint8),
        }
        check = LingCSAWeightCoverage(self.config, params, quantization="mxfp8")
        self.assertTrue(check.validate(name, params[name]))
        with self.assertRaisesRegex(ValueError, "exact shape"):
            check.validate(name, params[name].T)
        with self.assertRaisesRegex(ValueError, "checkpoint dtype"):
            check.validate(name, params[name].float())


if __name__ == "__main__":
    unittest.main()
