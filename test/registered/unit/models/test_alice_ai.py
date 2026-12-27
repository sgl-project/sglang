"""AliceAI target and bundled NEXTN head with a small synthetic checkpoint."""

import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from sglang.srt.configs.alice_ai import AliceAIConfig
from sglang.srt.configs.hybrid_arch import hybrid_kda_config
from sglang.srt.configs.linear_attn_model_registry import get_linear_attn_config
from sglang.srt.configs.model_config import ModelConfig
from sglang.srt.layers.attn_residual import get_cw
from sglang.srt.models import alice_ai, alice_ai_mtp
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


def _config(layers=1):
    return AliceAIConfig(
        hidden_size=128,
        vocab_size=256,
        num_hidden_layers=layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_key_head_dim=64,
        linear_value_head_dim=64,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=128,
        shared_expert_intermediate_size=128,
        mtp_num_hidden_layers=1,
        block_attn_res_block_size=2,
    )


def _checkpoint():
    # The target has a KDA layer. The draft has one full-attention layer.
    weights = {
        "model.embed_tokens.weight": torch.randn(256, 128),
        "lm_head.weight": torch.randn(256, 128),
        "model.attnres_final.res_proj.weight": torch.ones(1, 128),
        "model.attnres_final.res_norm_weight": torch.ones(128),
        "model.layers.0.mlp_res_proj.weight": torch.randn(1, 128),
        "model.layers.0.mlp_res_norm_weight": torch.ones(128),
        "mtp.fc.weight": torch.randn(128, 256),
        "mtp.pre_fc_norm_embedding.weight": torch.ones(128),
        "mtp.pre_fc_norm_hidden.weight": torch.ones(128),
    }
    for prefix in ("model", "mtp"):
        weights[f"{prefix}.norm.weight"] = torch.randn(128)
        layer = f"{prefix}.layers.0"
        weights[f"{layer}.input_layernorm.weight"] = torch.ones(128)
        weights[f"{layer}.post_attention_layernorm.weight"] = torch.ones(128)
        mlp = f"{layer}.mlp"
        weights[f"{mlp}.gate.weight"] = torch.randn(4, 128)
        weights[f"{mlp}.gate.e_score_correction_bias"] = torch.randn(4)
        weights[f"{mlp}.shared_expert_gate.weight"] = torch.randn(1, 128)
        for proj in ("gate", "up", "down"):
            weights[f"{mlp}.shared_expert.{proj}_proj.weight"] = torch.randn(128, 128)
        weights[f"{mlp}.experts.gate_up_proj"] = torch.randn(4, 256, 128)
        weights[f"{mlp}.experts.down_proj"] = torch.randn(4, 128, 128)

    kda = "model.layers.0.linear_attn"
    attn = "mtp.layers.0.self_attn"
    for proj in "qkv":
        weights[f"{kda}.{proj}_conv1d.weight"] = torch.randn(128, 1, 4)
        weights[f"{kda}.{proj}_proj.weight"] = torch.randn(128, 128)
        weights[f"{attn}.{proj}_proj.weight"] = torch.randn(
            256 if proj == "q" else 64, 128
        )
    for proj in "fg":
        weights[f"{kda}.{proj}_a_proj.weight"] = torch.randn(64, 128)
        weights[f"{kda}.{proj}_b_proj.weight"] = torch.randn(128, 64)
    weights[f"{kda}.a_log_bias"] = torch.randn(2)
    weights[f"{kda}.dt_bias"] = torch.randn(128)
    weights[f"{kda}.b_proj.weight"] = torch.randn(2, 128)
    weights[f"{kda}.o_norm.weight"] = torch.ones(64)
    weights[f"{kda}.o_proj.weight"] = torch.randn(128, 128)
    weights[f"{attn}.o_proj.weight"] = torch.randn(128, 128)
    weights[f"{attn}.q_norm.weight"] = torch.ones(32)
    weights[f"{attn}.k_norm.weight"] = torch.ones(32)
    return weights


class TestAliceAI(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.enterContext(torch.no_grad())
        self.enterContext(get_context().override_server_args(device="cpu"))
        self.enterContext(
            get_parallel().override(
                tp_rank=0,
                attn_tp_rank=0,
                moe_ep_rank=0,
                moe_tp_rank=0,
                tp_group=SimpleNamespace(rank_in_group=0, world_size=1, cpu_group=None),
            )
        )
        self.enterContext(
            patch.object(alice_ai, "get_rope", return_value=nn.Identity())
        )

    def test_nextn_keeps_kda_on_target_only(self):
        config = AliceAIConfig(
            architectures=["AliceAIForCausalLM"], mtp_num_hidden_layers=1
        )
        with tempfile.TemporaryDirectory() as path:
            config.save_pretrained(path)
            target = ModelConfig(path, trust_remote_code=False)
            draft = ModelConfig(
                path,
                trust_remote_code=False,
                is_draft_model=True,
                speculative_algorithm="EAGLE",
            )

        self.assertIs(hybrid_kda_config(target), target.hf_config)
        with get_context().override_server_args(tp_size=4):
            cache = target.hf_config.mamba2_cache_params
        self.assertEqual(len(cache.layers), 36)
        self.assertEqual(cache.shape.temporal, (8, 128, 128))
        self.assertEqual(cache.shape.conv, [(3, 3072)])
        self.assertEqual(draft.hf_config.architectures, ["AliceAIForCausalLMMTP"])
        self.assertEqual(draft.hf_config.layer_types, ["full_attention"])
        self.assertIsNone(get_linear_attn_config(draft.hf_config))

    def test_target_and_draft_load_their_own_weights(self):
        target = alice_ai.AliceAIForCausalLM(_config())
        draft = alice_ai_mtp.AliceAIForCausalLMMTP(target.config)
        weights = _checkpoint()
        target.load_weights(weights.items())
        draft.load_weights(weights.items())
        kda = target.model.layers[0].linear_attn
        prefix = "model.layers.0.linear_attn"
        conv = torch.cat([weights[f"{prefix}.{p}_conv1d.weight"] for p in "qkv"])
        torch.testing.assert_close(kda.qkv_conv1d.weight, conv)
        order = ("q", "k", "v", "b", "f_a", "g_a")
        fused = torch.cat([weights[f"{prefix}.{p}_proj.weight"] for p in order])
        torch.testing.assert_close(kda.fused_qkvbfg_a_proj.weight, fused)

        attn = draft.model.layers[0].self_attn
        prefix = "mtp.layers.0.self_attn"
        qkv = torch.cat([weights[f"{prefix}.{p}_proj.weight"] for p in "qkv"])
        torch.testing.assert_close(attn.qkv_proj.weight, qkv)
        for model, prefix in ((target, "model"), (draft, "mtp")):
            experts = model.model.layers[0].mlp.experts
            key = f"{prefix}.layers.0.mlp.experts"
            torch.testing.assert_close(
                experts.w13_weight, weights[f"{key}.gate_up_proj"]
            )
            torch.testing.assert_close(experts.w2_weight, weights[f"{key}.down_proj"])

        draft.set_embed_and_head(*target.get_embed_and_head())
        self.assertIs(draft.model.embed_tokens.weight, target.model.embed_tokens.weight)
        self.assertIs(draft.lm_head.weight, target.lm_head.weight)

    def test_incomplete_fused_weights_are_rejected(self):
        weights = _checkpoint()
        target = alice_ai.AliceAIForCausalLM(_config())
        draft = alice_ai_mtp.AliceAIForCausalLMMTP(target.config)
        del weights["mtp.layers.0.self_attn.k_proj.weight"]
        with self.assertRaisesRegex(ValueError, "missing weights.*qkv_proj"):
            draft.load_weights(weights.items())
        name = "model.layers.0.mlp.experts.gate_up_proj"
        weights[name] = weights[name][:, :128]
        with self.assertRaisesRegex(ValueError, "Invalid AliceAI packed expert"):
            target.load_weights(weights.items())

    def test_reload_updates_captured_attnres_scores_in_place(self):
        model = alice_ai.AliceAIForCausalLM(_config())
        weights = _checkpoint()
        model.load_weights(weights.items())
        final = model.model.attnres_final
        captured = get_cw(final.res_proj, final.res_norm)
        weights["model.attnres_final.res_proj.weight"].fill_(-2)
        weights["model.attnres_final.res_norm_weight"].fill_(3)
        model.load_weights(weights.items())
        torch.testing.assert_close(captured, torch.full((128,), -6.0))

    def test_attnres_groups_completed_block_and_partial_tail(self):
        model = alice_ai.AliceAIForCausalLM(_config(layers=3)).model
        # With opposite signs for the two tokens, the positive projection
        # selects the completed block (+4) for one and the tail (+2) for the other.
        x = torch.zeros(2, 128)
        for layer, value in zip(model.layers, (1, 1, -1), strict=True):
            output = torch.tensor([[1.0], [-1.0]]).expand_as(x) * value
            for module in (layer.linear_attn, layer.mlp):
                self.enterContext(patch.object(module, "forward", return_value=output))
            layer.mlp_res_proj.weight.zero_()
            if layer.layer_idx:
                layer.attn_res_proj.weight.zero_()
        model.attnres_final.res_proj.weight.fill_(1)
        model.norm = nn.Identity()
        batch = SimpleNamespace(forward_mode=SimpleNamespace(is_idle=lambda: False))
        result = model(None, torch.arange(2), batch, x)
        torch.testing.assert_close(result, torch.tensor([[4.0], [2.0]]).expand_as(x))


if __name__ == "__main__":
    unittest.main()
