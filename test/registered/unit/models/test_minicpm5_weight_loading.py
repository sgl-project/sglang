# SPDX-License-Identifier: Apache-2.0
"""The weight layout of MiniCPM5 loads what ``load_weights`` does."""

import tempfile
import unittest
from types import SimpleNamespace

import torch
from transformers import PretrainedConfig

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.models.minicpm5 import MiniCPM5ForCausalLM  # noqa: E402
from sglang.test.weight_layout_utils import (  # noqa: E402
    WeightLayoutTestCase,
    one_rank,
    random_checkpoint,
)

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

CONFIG = dict(
    architectures=["MiniCPM5ForCausalLM"],
    hidden_size=32,
    intermediate_size=64,
    num_hidden_layers=2,
    num_attention_heads=2,
    num_key_value_heads=1,
    vocab_size=64,
    head_dim=16,
    max_position_embeddings=128,
    n_routed_experts=2,
    n_shared_experts=1,
    first_k_dense_replace=1,
    rope_theta=10000.0,
    rope_scaling=None,
    use_gated_attention=True,
    attention_bias=True,
    rms_norm_eps=1e-6,
    tie_word_embeddings=False,
    hidden_act="silu",
    num_experts_per_tok=1,
    routed_scaling_factor=1.0,
    moe_intermediate_size=32,
    norm_topk_prob=True,
    n_group=1,
    topk_group=1,
)


def _mlp(size):
    return {
        "gate_proj.weight": (size, 32),
        "up_proj.weight": (size, 32),
        "down_proj.weight": (32, size),
    }


# Q has its gate in the same tensor. Layer 0 is dense.
COMMON = {
    "model.embed_tokens.weight": (64, 32),
    "model.layers.{0-1}.input_layernorm.weight": (32,),
    "model.layers.{0-1}.post_attention_layernorm.weight": (32,),
    "model.layers.{0-1}.self_attn.q_proj": {"weight": (64, 32), "bias": (64,)},
    "model.layers.{0-1}.self_attn.k_proj": {"weight": (16, 32), "bias": (16,)},
    "model.layers.{0-1}.self_attn.v_proj": {"weight": (16, 32), "bias": (16,)},
    "model.layers.{0-1}.self_attn.o_proj.weight": (32, 32),
    "model.layers.{0-1}.self_attn.rotary_emb.inv_freq": (8,),
    "model.layers.0.mlp": _mlp(64),
    "model.norm.weight": (32,),
    "lm_head.weight": (64, 32),
}
MOE = {
    "model.layers.1.mlp.gate.weight": (2, 32),
    "model.layers.1.mlp.gate.e_score_correction_bias": (2,),
    "model.layers.1.mlp.experts.{0-1}": _mlp(32),
    "model.layers.1.mlp.shared_experts": _mlp(32),
}


def _model_config(path, experts=2):
    return SimpleNamespace(
        model_path=path,
        revision=None,
        quantization=None,
        dtype=torch.float32,
        hf_config=PretrainedConfig(**{**CONFIG, "n_routed_experts": experts}),
    )


class TestMiniCPM5WeightLoading(WeightLayoutTestCase):
    def test_same_weights(self):
        dense = {"model.layers.1.mlp": _mlp(64)}
        for experts, layer, fused in (
            (2, MOE, False),
            (2, MOE, True),
            (None, dense, False),
        ):
            with (
                self.subTest(experts=experts, fused_shared=fused),
                tempfile.TemporaryDirectory() as path,
                one_rank(fused_shared=fused),
            ):
                checkpoint = random_checkpoint({**COMMON, **layer}, torch.float32)
                self.assert_same_weights(
                    MiniCPM5ForCausalLM, _model_config(path, experts), checkpoint
                )

    def test_refuses_a_bias_that_the_loader_would_cut(self):
        checkpoint = random_checkpoint({**COMMON, **MOE}, torch.float32)
        checkpoint["model.layers.0.self_attn.q_proj.bias"] = torch.zeros(65)
        with tempfile.TemporaryDirectory() as path, one_rank():
            self.assert_refused(
                MiniCPM5ForCausalLM,
                _model_config(path),
                checkpoint,
                r"qkv_proj.bias: \(65,\) is not \(64,\)",
            )


if __name__ == "__main__":
    unittest.main()
