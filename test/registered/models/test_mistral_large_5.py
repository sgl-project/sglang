# Copyright 2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
"""Unit tests for Mistral Large 5 / NemoChonk support on Nemotron Shortcut."""

from __future__ import annotations

import copy
import unittest

import torch

from sglang.srt.configs.nemotron_shortcut import (
    check_supported_text_config,
    parse_hybrid_layer_pattern_to_shortcut,
)
from sglang.srt.hf_transformers.mistral_utils import adapt_config_dict
from sglang.srt.models.nemotron_shortcut import (
    MistralLarge5ForConditionalGeneration,
    map_ml5_weight_to_nemotron_shortcut,
    route_score_space,
)

_NEMOCHONK_NANO_PATTERN = (
    "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"
)

_SAMPLE_PARAMS_JSON = {
    "dim": 3072,
    "n_layers": 72,
    "head_dim": 256,
    "hidden_dim": 12288,
    "n_heads": 16,
    "n_kv_heads": 1,
    "rope_theta": 10000.0,
    "norm_eps": 1e-5,
    "vocab_size": 262144,
    "tied_embeddings": False,
    "max_position_embeddings": 1048576,
    "nope": "nope",
    "dsa": {
        "topk": 2048,
        "n_heads": 4,
        "head_dim": 128,
        "rope_head_dim": 0,
        "match_nope": True,
        "norm_eps": 1e-6,
        "fp8_indexer": True,
        "fp8_kv_cache": True,
    },
    "moe": {
        "num_experts": 512,
        "num_experts_per_tok": 10,
        "routed_scale": 3.16,
        "expert_hidden_dim": 4096,
        "num_shared_experts": 1,
        "expert_latent_dim": 768,
        "expert_latent_rms_norm": True,
        "shortcut_moe_pos1": True,
        "experts_fake_quant": "mxfp4",
        "renorm_strategy": "NORMALIZED_SIGMOID",
        "use_load_balancing_bias": True,
        "router_bias_space": "score",
    },
    "vision_encoder": {
        "image_token_id": 10,
        "intermediate_size": 6144,
        "num_hidden_layers": 30,
        "num_attention_heads": 16,
        "spatial_merge_size": 2,
        "hidden_size": 2048,
        "image_size": 1540,
        "patch_size": 14,
    },
    "hybrid_layer_pattern": _NEMOCHONK_NANO_PATTERN,
    "layer_naming_convention": "megatron",
    "ffn_type": "squared_relu",
    "squared_relu_tanh_clamp_scale": 16.0,
    "gdp": {
        "n_qk_heads": 24,
        "n_v_heads": 24,
        "qk_head_dim": 128,
        "v_head_dim": 64,
        "conv_kernel_size": 4,
        "output_gate": "mamba2",
        "decay": {"activation": "softplus", "lower_bound": None},
        "num_householder": 3,
    },
    "residual": {
        "wide_residual": {
            "num_residuals": 3,
            "retention": {"init": 0.999, "max_forget": 0.1},
        }
    },
    "quantization": {
        "qscheme_act": "BLOCK",
        "qformat_weight": "fp8_e4m3",
        "qdynamic_act": True,
        "qscheme_weight": "BLOCK",
        "use_ue8m0_for_qscales": True,
        "block_size_out": 1,
        "block_size_in": 32,
        "quantize_indexer_q_projection": True,
    },
    "converted": {"PackMxfp4RoutedExperts": True},
}


class TestMistralLarge5(unittest.TestCase):
    def test_parse_hybrid_layer_pattern(self):
        layer_types, sub_to_ns = parse_hybrid_layer_pattern_to_shortcut(
            _NEMOCHONK_NANO_PATTERN
        )
        self.assertEqual(len(sub_to_ns), 72)
        self.assertEqual(len(layer_types), 44)
        self.assertEqual(layer_types.count("shortcut_moe_gdp"), 20)
        self.assertEqual(layer_types.count("shortcut_moe_attn"), 8)
        self.assertEqual(layer_types.count("linear_attention"), 12)
        self.assertEqual(layer_types.count("mlp"), 4)

    def test_adapt_config_dict_nemochonk(self):
        _, cfg = adapt_config_dict(
            copy.deepcopy(_SAMPLE_PARAMS_JSON),
            model="NemoChonk-Nano-95B-A7B-Preview",
        )
        self.assertEqual(cfg.architectures, ["MistralLarge5ForConditionalGeneration"])
        tc = cfg.get_text_config()
        check_supported_text_config(tc)
        self.assertEqual(tc.num_hidden_layers, 44)
        self.assertEqual(tc.moe_router_bias_space, "score")
        self.assertEqual(tc.indexer_type, "dsa")
        self.assertEqual(tc.index_topk, 2048)
        self.assertIsNone(tc.gdp_g_clamp_value)
        self.assertTrue(cfg.quantization_config["packed_mxfp4_routed_experts"])

    def test_route_score_space_parity(self):
        torch.manual_seed(42)
        logits = torch.randn(8, 512)
        bias = torch.randn(512) * 0.2
        w, ids = route_score_space(
            hidden_states=torch.empty(8, 1),
            gating_output=logits,
            topk=10,
            renormalize=True,
            bias=bias,
        )
        scores = logits.float().sigmoid()
        ref_ids = torch.topk(scores + bias, k=10, dim=-1, sorted=False)[1].to(
            torch.int32
        )
        ref_w = scores.gather(1, ref_ids.long())
        ref_w = ref_w / (ref_w.sum(dim=-1, keepdim=True) + 1e-20)
        self.assertTrue(
            torch.equal(ids.sort(dim=-1).values, ref_ids.sort(dim=-1).values)
        )
        self.assertLess(
            (w.sort(dim=-1).values - ref_w.sort(dim=-1).values).abs().max().item(), 1e-6
        )

    def test_bf16_to_mxfp8_conversion(self):
        torch.manual_seed(7)
        w = torch.randn(64, 128, dtype=torch.bfloat16)
        # Power-of-two scales (exact UE8M0)
        s = torch.full((64, 4), 0.25, dtype=torch.float32)
        qw, e8m0 = MistralLarge5ForConditionalGeneration._quantize_bf16_to_mxfp8(w, s)
        self.assertEqual(qw.dtype, torch.float8_e4m3fn)
        self.assertEqual(e8m0.dtype, torch.uint8)
        self.assertEqual(e8m0.shape, (64, 4))
        # 0.25 = 2^-2 -> biased exponent 125
        self.assertTrue(torch.all(e8m0 == 125))

    def test_weight_name_mapping_all_branches(self):
        layer_types, sub_to_ns = parse_hybrid_layer_pattern_to_shortcut(
            _NEMOCHONK_NANO_PATTERN
        )
        cases = {
            "tok_embeddings.weight": "model.language_model.embed_tokens.weight",
            "norm.weight": "model.language_model.norm.weight",
            "output.weight": "lm_head.weight",
            "wide_residual_readout.read_logit": "model.language_model.residual_readout.logit",
            "layers.0.attention.wo_gate.weight": "model.language_model.layers.0.mixer.__gdp_in_proj.attention.wo_gate.weight",
            "layers.1.ffn.ffn.w1.qscale_weight": "model.language_model.layers.1.mlp.up_proj.weight_scale_inv",
            "layers.5.experts.12.w1.weight": "model.language_model.layers.5.moe.experts.12.up_proj.weight",
            "layers.5.router_biases": "model.language_model.layers.5.moe.gate.e_score_correction_bias",
            "layers.5.attention.indexer.wq_b.qscale_weight": "model.language_model.layers.5.self_attn.indexer.wq_b.weight_scale_inv",
            "mtp_layers.0.gate.weight": None,
        }
        for raw, expected in cases.items():
            self.assertEqual(
                map_ml5_weight_to_nemotron_shortcut(raw, sub_to_ns, layer_types),
                expected,
            )

    def test_modelopt_mixed_precision_mxfp8_mxfp4(self):
        from sglang.srt.layers.quantization.modelopt_quant import (
            ModelOptMixedPrecisionConfig,
        )

        _, cfg = adapt_config_dict(
            copy.deepcopy(_SAMPLE_PARAMS_JSON),
            model="NemoChonk-Nano-95B-A7B-Preview",
        )
        self.assertEqual(cfg.quantization_config["quant_method"], "modelopt_mixed")
        qcfg = ModelOptMixedPrecisionConfig.from_config(cfg.quantization_config)
        self.assertEqual(
            qcfg._resolve_quant_algo("model.language_model.layers.5.moe.experts"),
            "MXFP4",
        )
        self.assertEqual(
            qcfg._resolve_quant_algo("model.language_model.layers.1.mlp.up_proj"),
            "MXFP8",
        )
        self.assertTrue(
            qcfg.is_layer_excluded("model.language_model.layers.0.mixer.in_proj")
        )
        self.assertTrue(
            qcfg.is_layer_excluded("model.language_model.layers.5.moe.fc1_latent_proj")
        )
        self.assertFalse(
            qcfg.is_layer_excluded(
                "model.language_model.layers.5.self_attn.indexer.wq_b"
            )
        )


if __name__ == "__main__":
    unittest.main()
