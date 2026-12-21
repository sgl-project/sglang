# Copyright 2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
"""Unit tests for Mistral Large 5 / NemoChonk support on Nemotron Shortcut."""

from __future__ import annotations

import copy
import types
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
        self.assertEqual(tc.moe_shared_expert_intermediate_size, 4096)
        self.assertEqual(cfg.image_token_id, 10)
        self.assertEqual(cfg.spatial_merge_size, 2)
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

    def test_mm_processor_registration(self):
        from sglang.srt.multimodal.processors.nemotron_shortcut import (
            NemotronShortcutMMProcessor,
        )

        self.assertIn(
            MistralLarge5ForConditionalGeneration,
            NemotronShortcutMMProcessor.models,
        )

    def test_mxfp4_non_gated_moe_method_dispatch_and_apply(self):
        from types import SimpleNamespace

        from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
        from sglang.srt.layers.quantization.modelopt_quant import (
            ModelOptMixedPrecisionConfig,
            Mxfp4NonGatedMoEMethod,
        )
        from sglang.srt.models.nemotron_shortcut import clamped_relu2

        _, cfg = adapt_config_dict(
            copy.deepcopy(_SAMPLE_PARAMS_JSON),
            model="NemoChonk-Nano-95B-A7B-Preview",
        )
        qcfg = ModelOptMixedPrecisionConfig.from_config(cfg.quantization_config)

        # Lightweight FusedMoE instance without distributed init
        layer = object.__new__(FusedMoE)
        torch.nn.Module.__init__(layer)
        layer.moe_runner_config = SimpleNamespace(
            is_gated=False,
            gemm1_clamp_limit=16.0,
            routed_scaling_factor=2.0,
        )
        layer.should_fuse_routed_scaling_factor_in_topk = False

        method = qcfg.get_quant_method(
            layer, "model.language_model.layers.5.moe.experts"
        )
        self.assertIsInstance(method, Mxfp4NonGatedMoEMethod)
        method.create_weights(
            layer=layer,
            num_experts=2,
            hidden_size=32,
            intermediate_size_per_partition=32,
            params_dtype=torch.bfloat16,
        )
        self.assertEqual(layer.w13_weight.shape, (2, 32, 16))
        self.assertEqual(layer.w13_weight_scale_inv.shape, (2, 32, 1))
        self.assertEqual(layer.w2_weight.shape, (2, 32, 16))
        self.assertEqual(layer.w2_weight_scale_inv.shape, (2, 32, 1))
        self.assertEqual(
            getattr(layer.w13_weight_scale_inv, "quant_method", None), "block"
        )
        self.assertEqual(
            getattr(layer.w2_weight_scale_inv, "quant_method", None), "block"
        )

        # Fill packed FP4 weights with nibble 0x22 -> (1.0, 1.0), scale 127 -> 2^0 = 1.0
        with torch.no_grad():
            layer.w13_weight.fill_(0x22)
            layer.w13_weight_scale_inv.fill_(127)
            layer.w2_weight.fill_(0x11)  # (0.5, 0.5)
            layer.w2_weight_scale_inv.fill_(127)

        x = torch.full((2, 32), 0.25, dtype=torch.bfloat16)
        topk_output = SimpleNamespace(
            topk_weights=torch.tensor([[0.6], [0.4]], dtype=torch.float32),
            topk_ids=torch.tensor([[0], [1]], dtype=torch.int32),
        )
        dispatch_output = SimpleNamespace(hidden_states=x, topk_output=topk_output)
        out = method.apply(layer, dispatch_output).hidden_states

        # Independent FP32 reference:
        # w13 = ones(32, 32), w2 = 0.5 * ones(32, 32), x = 0.25 -> h_raw = 8.0
        h_raw = torch.full((2, 32), 8.0, dtype=torch.bfloat16)
        h_act = clamped_relu2(h_raw, 16.0).float()
        y_ref = h_act @ torch.full((32, 32), 0.5, dtype=torch.float32)
        ref = (y_ref * topk_output.topk_weights * 2.0).to(torch.bfloat16)
        self.assertLess((out.float() - ref.float()).abs().max().item(), 1e-2)

    def test_gdp_torch_fallback_prefill_matches_decode(self):
        from types import SimpleNamespace

        from sglang.srt.layers.attention.linear.gdp_backend import (
            gdp_decode_torch,
            gdp_gates,
            gdp_prefill_torch,
        )

        torch.manual_seed(123)
        seq_len, n_hh, n_heads, hk, hv = 5, 3, 4, 8, 8
        q = torch.randn(seq_len, n_heads, hk, dtype=torch.bfloat16)
        k = torch.randn(seq_len, n_hh, n_heads, hk, dtype=torch.bfloat16)
        v = torch.randn(seq_len, n_hh, n_heads, hv, dtype=torch.bfloat16)
        a = torch.randn(seq_len, n_heads, dtype=torch.float32)
        b = torch.randn(seq_len, n_hh, n_heads, dtype=torch.float32)
        layer = SimpleNamespace(
            A_log=torch.zeros(n_heads, dtype=torch.float32),
            dt_bias=torch.zeros(n_heads, dtype=torch.float32),
        )

        alpha, beta = gdp_gates(
            A_log=layer.A_log,
            dt_bias=layer.dt_bias,
            a=a,
            b=b,
            num_householder=n_hh,
        )

        state_prefill = torch.zeros((2, n_heads, hv, hk), dtype=torch.float32)
        out_prefill = gdp_prefill_torch(
            query=q,
            key=k,
            value=v,
            alpha=alpha,
            beta=beta,
            ssm_states=state_prefill,
            cache_indices=torch.tensor([1], dtype=torch.int32),
            query_start_loc=torch.tensor([0, seq_len], dtype=torch.int32),
        )

        state_decode = torch.zeros((2, n_heads, hv, hk), dtype=torch.float32)
        outs = []
        for t in range(seq_len):
            o_t = gdp_decode_torch(
                layer=layer,
                query=q[t : t + 1],
                key=k[t : t + 1],
                value=v[t : t + 1],
                a=a[t : t + 1],
                b=b[t : t + 1],
                ssm_states=state_decode,
                cache_indices=torch.tensor([1], dtype=torch.int32),
            )
            outs.append(o_t)
        out_decode = torch.cat(outs, dim=0)

        self.assertLess(
            (out_prefill.float() - out_decode.float()).abs().max().item(), 1e-4
        )
        self.assertLess((state_prefill - state_decode).abs().max().item(), 1e-4)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_gdp_decode_triton_matches_torch_and_cuda_graph(self):
        from sglang.srt.layers.attention.linear.gdp_backend import (
            gdp_decode_torch,
            gdp_decode_triton,
        )

        torch.manual_seed(0)
        device = "cuda:0"
        n_heads, n_hh, hk, hv = 8, 4, 64, 64
        layer = types.SimpleNamespace(
            A_log=torch.randn(n_heads, device=device, dtype=torch.float32) * 0.2,
            dt_bias=torch.randn(n_heads, device=device, dtype=torch.float32) * 0.1,
        )
        q = torch.randn(2, n_heads, hk, device=device, dtype=torch.bfloat16) * 0.3
        k = torch.randn(2, n_hh, n_heads, hk, device=device, dtype=torch.bfloat16) * 0.3
        v = torch.randn(2, n_hh, n_heads, hv, device=device, dtype=torch.bfloat16) * 0.3
        a = torch.randn(2, n_heads, device=device, dtype=torch.bfloat16) * 0.3
        b = torch.randn(2, n_hh * n_heads, device=device, dtype=torch.bfloat16) * 0.3
        cache_idx = torch.tensor([1, 3], device=device, dtype=torch.int32)

        state_ref = (
            torch.randn(4, n_heads, hv, hk, device=device, dtype=torch.float32) * 0.2
        )
        state_tri = state_ref.clone()
        out_ref = gdp_decode_torch(
            layer=layer,
            query=q,
            key=k,
            value=v,
            a=a,
            b=b,
            ssm_states=state_ref,
            cache_indices=cache_idx,
        )
        out_tri = gdp_decode_triton(
            layer=layer,
            query=q,
            key=k,
            value=v,
            a=a,
            b=b,
            ssm_states=state_tri,
            cache_indices=cache_idx,
        )
        self.assertLess((out_tri.float() - out_ref.float()).abs().max().item(), 1e-2)
        self.assertLess((state_tri - state_ref).abs().max().item(), 1e-4)

        # Verify CUDA graph capture/replay succeeds without host syncs.
        state_g = state_ref.clone()
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out_g = gdp_decode_triton(
                layer=layer,
                query=q,
                key=k,
                value=v,
                a=a,
                b=b,
                ssm_states=state_g,
                cache_indices=cache_idx,
            )
        g.replay()
        torch.cuda.synchronize()
        self.assertEqual(out_g.shape, out_ref.shape)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_mxfp4_non_gated_triton_matches_dequant_and_mask(self):
        from sglang.srt.layers.quantization.modelopt_quant import Mxfp4NonGatedMoEMethod

        torch.manual_seed(7)
        device = "cuda:0"
        E, H, N, top_k = 8, 128, 64, 4
        w1_q = torch.randint(0, 256, (E, N, H // 2), dtype=torch.uint8, device=device)
        w1_s = torch.randint(
            120, 124, (E, N, H // 32), dtype=torch.uint8, device=device
        )
        w2_q = torch.randint(0, 256, (E, H, N // 2), dtype=torch.uint8, device=device)
        w2_s = torch.randint(
            120, 124, (E, H, N // 32), dtype=torch.uint8, device=device
        )
        x = torch.randn(2, H, dtype=torch.bfloat16, device=device) * 0.2
        topk_ids = torch.tensor(
            [[0, -1, 3, 5], [2, -1, -1, -1]], dtype=torch.int32, device=device
        )
        topk_weights = torch.softmax(
            torch.randn(2, top_k, device=device), dim=-1
        ).float()

        method = Mxfp4NonGatedMoEMethod.__new__(Mxfp4NonGatedMoEMethod)
        method._lut_cache = {}
        layer = types.SimpleNamespace(
            w13_weight=w1_q,
            w13_weight_scale_inv=w1_s,
            w2_weight=w2_q,
            w2_weight_scale_inv=w2_s,
            gemm1_clamp_limit=16.0,
            should_fuse_routed_scaling_factor_in_topk=False,
            moe_runner_config=types.SimpleNamespace(
                activation="relu2",
                gemm1_clamp_limit=16.0,
                routed_scaling_factor=3.16,
            ),
        )
        # Reference via exact _dequant_mxfp4 + soft-clamp + squared ReLU
        ref = torch.zeros(2, H, dtype=torch.float32, device=device)
        for m in range(2):
            for k_i in range(top_k):
                eid = int(topk_ids[m, k_i])
                if eid < 0:
                    continue
                ew1 = method._dequant_mxfp4(w1_q[eid], w1_s[eid], torch.float32)
                ew2 = method._dequant_mxfp4(w2_q[eid], w2_s[eid], torch.float32)
                h = torch.matmul(x[m : m + 1].float(), ew1.t())
                h = (
                    (torch.relu(16.0 * torch.tanh(h / 16.0)) ** 2)
                    .to(torch.bfloat16)
                    .float()
                )
                y = torch.matmul(h, ew2.t())
                ref[m] += y.squeeze(0) * float(topk_weights[m, k_i]) * 3.16

        dispatch = types.SimpleNamespace(
            hidden_states=x,
            topk_output=types.SimpleNamespace(
                topk_ids=topk_ids, topk_weights=topk_weights
            ),
        )
        out = method.apply(layer, dispatch).hidden_states
        self.assertLess(
            (out.float() - ref.to(torch.bfloat16).float()).abs().max().item(), 5e-2
        )

        # All-masked (-1) row must return exact zero.
        neg_ids = torch.full((2, top_k), -1, dtype=torch.int32, device=device)
        out_zero = method.apply(
            layer,
            types.SimpleNamespace(
                hidden_states=x,
                topk_output=types.SimpleNamespace(
                    topk_ids=neg_ids, topk_weights=topk_weights
                ),
            ),
        ).hidden_states
        self.assertEqual(out_zero.abs().max().item(), 0.0)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_mxfp8_decode_gemv_matches_fp32_dequant_and_cuda_graph(self):
        from sglang.srt.layers.quantization.fp8 import _mxfp8_decode_gemv

        torch.manual_seed(11)
        device = "cuda:0"
        for M, K, N, has_bias in [(1, 3072, 4096, False), (4, 768, 3072, True)]:
            w = (torch.randn(N, K, device=device) * 0.5).to(torch.float8_e4m3fn)
            s_u8 = torch.randint(
                122, 127, (N, K // 32), dtype=torch.uint8, device=device
            )
            bias = (
                torch.randn(N, dtype=torch.bfloat16, device=device) * 0.1
                if has_bias
                else None
            )
            x = torch.randn(M, K, dtype=torch.bfloat16, device=device) * 0.2

            out = _mxfp8_decode_gemv(x, w, s_u8, bias)
            w_f = w.float().view(N, K // 32, 32)
            sc = (s_u8.to(torch.int32) << 23).view(torch.float32).unsqueeze(-1)
            ref = torch.matmul(x.float(), (w_f * sc).view(N, K).t())
            if bias is not None:
                ref = ref + bias.float()
            self.assertLess(
                (out.float() - ref.to(torch.bfloat16).float()).abs().max().item(), 1e-2
            )

        # Verify CUDA graph capture/replay succeeds without host syncs.
        w = (torch.randn(128, 256, device=device) * 0.5).to(torch.float8_e4m3fn)
        s_u8 = torch.randint(
            122, 127, (128, 256 // 32), dtype=torch.uint8, device=device
        )
        x = torch.randn(1, 256, dtype=torch.bfloat16, device=device) * 0.2
        _ = _mxfp8_decode_gemv(x, w, s_u8, None)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out_g = _mxfp8_decode_gemv(x, w, s_u8, None)
        g.replay()
        torch.cuda.synchronize()
        self.assertEqual(out_g.shape, (1, 128))

    def test_get_model_config_for_expert_location(self):
        cfg = types.SimpleNamespace(
            text_config=types.SimpleNamespace(
                num_hidden_layers=44,
                n_routed_experts=512,
                n_group=1,
            )
        )
        loc = (
            MistralLarge5ForConditionalGeneration.get_model_config_for_expert_location(
                cfg
            )
        )
        self.assertEqual(loc.num_layers, 44)
        self.assertEqual(loc.num_logical_experts, 512)
        self.assertEqual(loc.num_groups, 1)


if __name__ == "__main__":
    unittest.main()
