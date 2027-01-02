"""Unit tests for Kimi-K3 MoE residual tail-add fusion under prefill CP with EP all-to-all."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.layer_boundary.residual.add_norm import REPLACE_AT_EXIT
from sglang.srt.models import kimi_k3
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _make_k3_config(*, attn_res_block_size=8, first_k_dense_replace=1):
    return SimpleNamespace(
        is_moe=True,
        attn_res_block_size=attn_res_block_size,
        first_k_dense_replace=first_k_dense_replace,
        num_experts=384,
        moe_layer_freq=1,
        num_hidden_layers=93,
        hidden_size=7168,
        moe_hidden_size=2048,
        is_kda_layer=lambda idx: (idx % 4) != 3,
    )


class TestKimiK3CPMoEAdd3Fusion(CustomTestCase):
    def test_latent_moe_writes_stream_enabled_under_cp_with_ep_a2a(self):
        cfg = _make_k3_config()
        with (
            patch.object(kimi_k3, "_uses_latent_moe", return_value=True),
            patch.object(kimi_k3, "is_dp_attention_enabled", return_value=False),
            patch.object(
                kimi_k3,
                "get_parallel",
                return_value=SimpleNamespace(attn_cp_size=2),
            ),
        ):
            # With EP all-to-all: dense layer 0 is False; MoE layers 1..92 are True.
            with patch.object(kimi_k3, "_uses_ep_a2a", return_value=True):
                self.assertFalse(kimi_k3._latent_moe_writes_stream(cfg, 0))
                for layer_idx in (1, 2, 45, 92):
                    self.assertTrue(kimi_k3._latent_moe_writes_stream(cfg, layer_idx))

            # Without EP all-to-all (CP gathers MoE inputs): must remain False.
            with patch.object(kimi_k3, "_uses_ep_a2a", return_value=False):
                self.assertFalse(kimi_k3._latent_moe_writes_stream(cfg, 1))

    def test_latent_moe_writes_stream_preserves_cp1_behavior(self):
        cfg = _make_k3_config()
        with (
            patch.object(kimi_k3, "_uses_latent_moe", return_value=True),
            patch.object(kimi_k3, "is_dp_attention_enabled", return_value=False),
            patch.object(kimi_k3, "_uses_ep_a2a", return_value=False),
            patch.object(
                kimi_k3,
                "get_parallel",
                return_value=SimpleNamespace(attn_cp_size=1),
            ),
        ):
            self.assertFalse(kimi_k3._latent_moe_writes_stream(cfg, 0))
            self.assertTrue(kimi_k3._latent_moe_writes_stream(cfg, 1))

    def test_stage_facts_declares_replace_at_exit_iff_ep_a2a_under_cp(self):
        cfg = _make_k3_config()
        parallel = SimpleNamespace(
            attn_cp_size=2,
            attn_tp_size=1,
            tp_size=2,
            pp_size=4,
            enable_cp_tp_group_sharing=True,
            cp_strategy="interleave",
        )
        with (
            patch.object(kimi_k3, "_uses_latent_moe", return_value=True),
            patch.object(kimi_k3, "is_dp_attention_enabled", return_value=False),
            patch.object(kimi_k3, "_carries_bank_slices", return_value=False),
            patch.object(kimi_k3, "_shards_moe_rows", return_value=False),
            patch.object(kimi_k3, "get_parallel", return_value=parallel),
            patch.object(kimi_k3, "linear_attn_parallel_group", return_value="tp"),
        ):
            with patch.object(kimi_k3, "_uses_ep_a2a", return_value=True):
                _, ffn_ep = kimi_k3._stage_facts(cfg, 1, sp_collective=False)
                self.assertIs(ffn_ep.update, REPLACE_AT_EXIT)

            with patch.object(kimi_k3, "_uses_ep_a2a", return_value=False):
                _, ffn_no_ep = kimi_k3._stage_facts(cfg, 1, sp_collective=False)
                self.assertIsNot(ffn_no_ep.update, REPLACE_AT_EXIT)

    def test_add3_matches_two_step_residual_add(self):
        torch.manual_seed(0)
        for dtype in (torch.float32, torch.bfloat16):
            routed = torch.randn(32, 128, dtype=dtype)
            shared = torch.randn(32, 128, dtype=dtype)
            prefix = torch.randn(32, 128, dtype=dtype)
            fused = kimi_k3._add3(routed, shared, prefix)
            ref = (routed + shared) + prefix
            self.assertEqual(fused.dtype, dtype)
            tol = 0.0 if dtype == torch.float32 else 2e-2
            self.assertLessEqual(float((fused - ref).abs().max().item()), tol)


if __name__ == "__main__":
    unittest.main()
