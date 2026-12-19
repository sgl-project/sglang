"""Unit tests for test-time TopK norm calibration ("Watch Your Norms", Eq. 4)."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from sglang.srt.configs.model_config import ModelConfig
from sglang.srt.configs.shared_experts import SharedExpertsConfig
from sglang.srt.layers.moe.topk import (
    TopK,
    TopKConfig,
    TopKOutputFormat,
    _apply_topk_norm_calibration,
    _can_bypass_trtllm_routing,
)
from sglang.srt.layers.moe.utils import (
    MoeRunnerBackend,
    RoutingMethodType,
    initialize_moe_config,
)
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=15, stage="base-b", runner_config="1-gpu-small")


def _reference_eq4_weights(
    router_logits: torch.Tensor,
    r: int,
    k_train: int,
) -> torch.Tensor:
    """Reference Eq. 4 weights: p_i / sum_{j in top-k_train} p_j."""
    probs = torch.softmax(router_logits.float(), dim=-1)
    top_r = probs.topk(r, dim=-1, sorted=True).values
    top_train = probs.topk(k_train, dim=-1, sorted=True).values
    return top_r / top_train.sum(dim=-1, keepdim=True).clamp_min(1e-8)


class TestTopKNormCalibrationConfig(CustomTestCase):
    """Config, ServerArgs, ModelConfig, and backend-binding tests (CPU-capable)."""

    def _write_config(self, cfg: dict) -> str:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        (Path(tmp.name) / "config.json").write_text(json.dumps(cfg))
        return tmp.name

    def test_server_args_cli_flags_and_validation(self):
        import argparse

        parser = argparse.ArgumentParser()
        ServerArgs.add_cli_args(parser)
        parsed = parser.parse_args(
            [
                "--model-path",
                "dummy",
                "--moe-topk-norm-calibration",
                "token_alpha",
                "--moe-k-train",
                "8",
            ]
        )
        args = ServerArgs.from_cli_args(parsed)
        args.resolve_once()
        self.assertEqual(args.moe_topk_norm_calibration, "token_alpha")
        self.assertEqual(args.moe_k_train, 8)

        default_args = ServerArgs(model_path="dummy")
        default_args.resolve_once()
        self.assertEqual(default_args.moe_topk_norm_calibration, "none")
        self.assertIsNone(default_args.moe_k_train)

        bad_k = ServerArgs(model_path="dummy", moe_k_train=0)
        with self.assertRaises(ValueError):
            bad_k.resolve_once()

        bad_mode = ServerArgs(
            model_path="dummy", moe_topk_norm_calibration="invalid_mode"
        )
        with self.assertRaises(ValueError):
            bad_mode.resolve_once()

    def test_model_config_captures_original_num_experts_per_tok(self):
        # 1. Top-level num_experts_per_tok overridden by --json-model-override-args
        top_cfg = {
            "architectures": ["Qwen3MoeForCausalLM"],
            "model_type": "qwen3_moe",
            "hidden_size": 128,
            "intermediate_size": 256,
            "moe_intermediate_size": 64,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "num_hidden_layers": 2,
            "num_experts": 32,
            "num_experts_per_tok": 8,
            "vocab_size": 1024,
        }
        top_dir = self._write_config(top_cfg)
        mc_top = ModelConfig(
            model_path=top_dir,
            trust_remote_code=False,
            model_override_args='{"num_experts_per_tok": 4}',
        )
        self.assertEqual(mc_top.original_num_experts_per_tok, 8)
        self.assertEqual(mc_top.hf_text_config.num_experts_per_tok, 4)
        self.assertEqual(mc_top.k_train, 8)

        # Explicit moe_k_train overrides auto-captured original_num_experts_per_tok
        mc_explicit = ModelConfig(
            model_path=top_dir,
            trust_remote_code=False,
            model_override_args='{"num_experts_per_tok": 4}',
            moe_k_train=12,
        )
        self.assertEqual(mc_explicit.original_num_experts_per_tok, 8)
        self.assertEqual(mc_explicit.k_train, 12)

        # 2. Nested text_config (e.g. VLM / Qwen4) overridden via json_model_override_args
        vlm_cfg = {
            "architectures": ["Qwen4MoeForConditionalGeneration"],
            "model_type": "qwen4_moe",
            "text_config": {
                "model_type": "qwen4_moe_text",
                "hidden_size": 2048,
                "moe_intermediate_size": 512,
                "shared_expert_intermediate_size": 512,
                "num_attention_heads": 16,
                "num_key_value_heads": 2,
                "num_hidden_layers": 4,
                "num_experts": 256,
                "num_experts_per_tok": 8,
                "vocab_size": 248320,
                "layer_types": [
                    "linear_attention",
                    "linear_attention",
                    "linear_attention",
                    "full_attention",
                ],
                "full_attention_interval": 4,
                "head_dim": 256,
                "hc_count": 4,
                "hc_lowrank": 256,
                "ple_embed_dim": 2048,
                "ple_layer_ids": [2],
                "rope_parameters": {
                    "mrope_interleaved": True,
                    "mrope_section": [11, 11, 10],
                    "partial_rotary_factor": 0.25,
                    "rope_theta": 10000000,
                    "rope_type": "default",
                },
            },
            "vision_config": {
                "depth": 27,
                "hidden_size": 1152,
                "model_type": "qwen4_moe_vision",
                "num_heads": 16,
                "out_hidden_size": 2048,
            },
        }
        vlm_dir = self._write_config(vlm_cfg)
        mc_vlm = ModelConfig(
            model_path=vlm_dir,
            trust_remote_code=False,
            model_override_args='{"text_config": {"num_experts_per_tok": 16}}',
        )
        self.assertEqual(mc_vlm.original_num_experts_per_tok, 8)
        self.assertEqual(mc_vlm.hf_text_config.num_experts_per_tok, 16)
        self.assertEqual(mc_vlm.k_train, 8)

    def test_bind_runner_backend_forces_standard_over_bypassed(self):
        cfg = get_context().override_server_args()
        cfg.install()
        self.addCleanup(cfg.restore)
        initialize_moe_config()

        # Active calibration: must force STANDARD and disallow TRTLLM bypass
        topk_active = TopK(
            top_k=4,
            layer_id=0,
            is_draft=False,
            norm_calibration="token_alpha",
            k_train=8,
        )
        self.assertFalse(
            _can_bypass_trtllm_routing(
                TopKConfig(
                    top_k=4,
                    routed_top_k=4,
                    routing_method_type=RoutingMethodType.Renormalize,
                    norm_calibration="token_alpha",
                    k_train=8,
                )
            )
        )
        topk_active.bind_runner_backend(
            MoeRunnerBackend.FLASHINFER_TRTLLM,
            routing_method_type=RoutingMethodType.Renormalize,
        )
        self.assertEqual(
            topk_active.topk_config.output_format, TopKOutputFormat.STANDARD
        )

        # Also forced STANDARD for FLASHINFER_MXFP4
        topk_mxfp4 = TopK(
            top_k=16,
            layer_id=0,
            is_draft=False,
            norm_calibration="token_alpha",
            k_train=8,
        )
        topk_mxfp4.bind_runner_backend(
            MoeRunnerBackend.FLASHINFER_MXFP4,
            routing_method_type=RoutingMethodType.Renormalize,
        )
        self.assertEqual(
            topk_mxfp4.topk_config.output_format, TopKOutputFormat.STANDARD
        )

        # Inactive (r == k_train or none): TRTLLM bypass remains allowed
        topk_noop = TopK(
            top_k=8,
            layer_id=0,
            is_draft=False,
            norm_calibration="token_alpha",
            k_train=8,
        )
        topk_noop.bind_runner_backend(
            MoeRunnerBackend.FLASHINFER_TRTLLM,
            routing_method_type=RoutingMethodType.Renormalize,
        )
        self.assertEqual(topk_noop.topk_config.output_format, TopKOutputFormat.BYPASSED)

    def test_topk_reads_defaults_from_server_args_and_model_config(self):
        cfg_dict = {
            "architectures": ["Qwen3MoeForCausalLM"],
            "model_type": "qwen3_moe",
            "hidden_size": 128,
            "intermediate_size": 256,
            "moe_intermediate_size": 64,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "num_hidden_layers": 2,
            "num_experts": 32,
            "num_experts_per_tok": 8,
            "vocab_size": 1024,
        }
        model_dir = self._write_config(cfg_dict)
        mc = ModelConfig(
            model_path=model_dir,
            trust_remote_code=False,
            model_override_args='{"num_experts_per_tok": 4}',
        )

        scope = get_context().override_server_args(
            model_path=model_dir,
            moe_topk_norm_calibration="token_alpha",
            moe_k_train=None,
        )
        scope.install()
        self.addCleanup(scope.restore)
        initialize_moe_config()
        get_context()._server_args._model_config = mc

        topk_auto = TopK(top_k=4, layer_id=0, is_draft=False)
        self.assertEqual(topk_auto.topk_config.norm_calibration, "token_alpha")
        self.assertEqual(topk_auto.topk_config.k_train, 8)
        self.assertEqual(topk_auto.topk_config.routed_top_k, 4)

        # Explicit --moe-k-train overrides auto-captured original_num_experts_per_tok
        scope2 = get_context().override_server_args(
            model_path=model_dir,
            moe_topk_norm_calibration="token_alpha",
            moe_k_train=12,
        )
        scope2.install()
        self.addCleanup(scope2.restore)
        initialize_moe_config()
        get_context()._server_args._model_config = mc

        topk_override = TopK(top_k=4, layer_id=0, is_draft=False)
        self.assertEqual(topk_override.topk_config.norm_calibration, "token_alpha")
        self.assertEqual(topk_override.topk_config.k_train, 12)


@unittest.skipUnless(torch.cuda.is_available(), "needs a CUDA GPU")
class TestTopKNormCalibrationCUDA(CustomTestCase):
    """H800 / CUDA numerical, shared-expert, guard, and CUDA-graph tests."""

    def setUp(self):
        super().setUp()
        cfg = get_context().override_server_args()
        cfg.install()
        self.addCleanup(cfg.restore)
        initialize_moe_config()
        parallel = get_parallel().override(
            attn_dp_size=1,
            attn_cp_size=1,
            attn_tp_size=1,
            attn_tp_rank=0,
            moe_ep_size=1,
            moe_ep_rank=0,
            tp_group=None,
        )
        parallel.__enter__()
        self.addCleanup(parallel.__exit__, None, None, None)

    def _make_inputs(self, B: int, E: int = 256, dtype=torch.bfloat16):
        torch.manual_seed(42)
        hidden = torch.randn(B, 128, device="cuda", dtype=dtype)
        logits = torch.randn(B, E, device="cuda", dtype=dtype) * 2.0
        return hidden, logits

    def test_default_none_is_bit_identical(self):
        hidden, logits = self._make_inputs(16, E=256)
        stock_default = TopK(
            top_k=4, layer_id=0, is_draft=False, output_format=TopKOutputFormat.STANDARD
        )
        stock_none = TopK(
            top_k=4,
            layer_id=0,
            is_draft=False,
            output_format=TopKOutputFormat.STANDARD,
            norm_calibration="none",
            k_train=8,
        )
        out_def_cuda = stock_default.forward_cuda(hidden, logits)
        out_none_cuda = stock_none.forward_cuda(hidden, logits)
        self.assertTrue(
            torch.equal(out_def_cuda.topk_weights, out_none_cuda.topk_weights)
        )
        self.assertTrue(torch.equal(out_def_cuda.topk_ids, out_none_cuda.topk_ids))

        out_def_nat = stock_default.forward_native(hidden, logits)
        out_none_nat = stock_none.forward_native(hidden, logits)
        self.assertTrue(
            torch.equal(out_def_nat.topk_weights, out_none_nat.topk_weights)
        )
        self.assertTrue(torch.equal(out_def_nat.topk_ids, out_none_nat.topk_ids))

    def test_r_equals_k_train_is_noop(self):
        hidden, logits = self._make_inputs(16, E=256)
        stock = TopK(
            top_k=8,
            layer_id=0,
            is_draft=False,
            output_format=TopKOutputFormat.STANDARD,
            norm_calibration="none",
        )
        cal = TopK(
            top_k=8,
            layer_id=0,
            is_draft=False,
            output_format=TopKOutputFormat.STANDARD,
            norm_calibration="token_alpha",
            k_train=8,
        )
        out_s = stock.forward_cuda(hidden, logits)
        out_c = cal.forward_cuda(hidden, logits)
        self.assertTrue(torch.equal(out_s.topk_weights, out_c.topk_weights))
        self.assertTrue(torch.equal(out_s.topk_ids, out_c.topk_ids))

    def test_r4_less_than_k8_and_shared_expert_columns_preserved(self):
        hidden, logits = self._make_inputs(16, E=256)
        ref_w = _reference_eq4_weights(logits, r=4, k_train=8)

        # 1. Standard TopK (forward_cuda + forward_native)
        cal = TopK(
            top_k=4,
            layer_id=0,
            is_draft=False,
            output_format=TopKOutputFormat.STANDARD,
            norm_calibration="token_alpha",
            k_train=8,
        )
        out_cuda = cal.forward_cuda(hidden, logits)
        out_nat = cal.forward_native(hidden, logits)
        for out in (out_cuda, out_nat):
            w_sorted = out.topk_weights.sort(dim=-1, descending=True).values
            self.assertTrue(torch.allclose(w_sorted, ref_w, atol=1e-3, rtol=1e-3))
            self.assertTrue(
                torch.allclose(
                    out.topk_weights.sum(dim=-1),
                    ref_w.sum(dim=-1),
                    atol=1e-4,
                    rtol=1e-4,
                )
            )
            self.assertTrue((out.topk_weights.sum(dim=-1) <= 1.0 + 1e-5).all())

        # 2. Direct helper with appended shared-expert columns [:, 4:]
        stock = TopK(
            top_k=4,
            layer_id=0,
            is_draft=False,
            output_format=TopKOutputFormat.STANDARD,
        )
        uncal_w = stock.forward_cuda(hidden, logits).topk_weights
        shared_cols = torch.full((16, 2), 0.75, device="cuda", dtype=uncal_w.dtype)
        combined = torch.cat([uncal_w, shared_cols], dim=-1)
        _apply_topk_norm_calibration(logits, combined, r=4, k_train=8)
        self.assertTrue(
            torch.allclose(combined[:, :4], out_cuda.topk_weights, atol=1e-5)
        )
        self.assertTrue(torch.equal(combined[:, 4:], shared_cols))

        # 3. TopK with SharedExpertsConfig (per-rank shared slot appended by router)
        shared_cfg = SharedExpertsConfig(num_fused_shared_experts=1)
        with patch(
            "sglang.srt.layers.moe.topk.has_per_rank_fused_shared_slots",
            return_value=True,
        ):
            cal_shared = TopK(
                top_k=4,
                layer_id=0,
                is_draft=False,
                output_format=TopKOutputFormat.STANDARD,
                shared_experts=shared_cfg,
                routed_scaling_factor=2.0,
                apply_routed_scaling_factor_on_output=False,
                norm_calibration="token_alpha",
                k_train=8,
            )
            self.assertEqual(cal_shared.topk_config.routed_top_k, 4)
            self.assertEqual(cal_shared.topk_config.top_k, 5)
            out_shared = cal_shared.forward_cuda(hidden, logits)
            self.assertEqual(out_shared.topk_weights.shape, (16, 5))
            self.assertTrue(
                torch.allclose(
                    out_shared.topk_weights[:, :4].sum(dim=-1),
                    ref_w.sum(dim=-1),
                    atol=1e-4,
                    rtol=1e-4,
                )
            )
            self.assertTrue(
                torch.allclose(
                    out_shared.topk_weights[:, 4],
                    torch.full(
                        (16,), 0.5, device="cuda", dtype=out_shared.topk_weights.dtype
                    ),
                )
            )

    def test_r16_greater_than_k8(self):
        hidden, logits = self._make_inputs(16, E=256)
        ref_w = _reference_eq4_weights(logits, r=16, k_train=8)
        cal = TopK(
            top_k=16,
            layer_id=0,
            is_draft=False,
            output_format=TopKOutputFormat.STANDARD,
            norm_calibration="token_alpha",
            k_train=8,
        )
        out_cuda = cal.forward_cuda(hidden, logits)
        out_nat = cal.forward_native(hidden, logits)
        for out in (out_cuda, out_nat):
            w_sorted = out.topk_weights.sort(dim=-1, descending=True).values
            self.assertTrue(torch.allclose(w_sorted, ref_w, atol=1e-3, rtol=1e-3))
            self.assertTrue(
                torch.allclose(
                    out.topk_weights.sum(dim=-1),
                    ref_w.sum(dim=-1),
                    atol=1e-4,
                    rtol=1e-4,
                )
            )
            self.assertTrue((out.topk_weights.sum(dim=-1) >= 1.0 - 1e-5).all())

    def test_cuda_graph_capture_and_replay_matches_eager(self):
        for r in (4, 16):
            with self.subTest(r=r):
                B, E = 8, 256
                cal = TopK(
                    top_k=r,
                    layer_id=0,
                    is_draft=False,
                    output_format=TopKOutputFormat.STANDARD,
                    norm_calibration="token_alpha",
                    k_train=8,
                )
                static_hidden = torch.randn(B, 128, device="cuda", dtype=torch.bfloat16)
                static_logits = torch.randn(B, E, device="cuda", dtype=torch.bfloat16)

                # Warmup before capture
                for _ in range(3):
                    _ = cal.forward_cuda(static_hidden, static_logits)
                torch.cuda.synchronize()

                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    graph_out = cal.forward_cuda(static_hidden, static_logits)
                torch.cuda.synchronize()

                # Replay with fresh logits copied into static input buffers
                torch.manual_seed(999 + r)
                new_hidden = torch.randn(B, 128, device="cuda", dtype=torch.bfloat16)
                new_logits = (
                    torch.randn(B, E, device="cuda", dtype=torch.bfloat16) * 2.5
                )
                static_hidden.copy_(new_hidden)
                static_logits.copy_(new_logits)
                graph.replay()
                torch.cuda.synchronize()

                eager_out = cal.forward_cuda(new_hidden, new_logits)
                self.assertTrue(
                    torch.allclose(
                        graph_out.topk_weights,
                        eager_out.topk_weights,
                        atol=1e-5,
                        rtol=1e-5,
                    )
                )
                self.assertTrue(torch.equal(graph_out.topk_ids, eager_out.topk_ids))

    def test_applicability_guards(self):
        hidden, logits = self._make_inputs(8, E=128)
        # 1. is_draft=True skips calibration
        draft_stock = TopK(
            top_k=4,
            layer_id=0,
            is_draft=True,
            output_format=TopKOutputFormat.STANDARD,
        )
        draft_cal = TopK(
            top_k=4,
            layer_id=0,
            is_draft=True,
            output_format=TopKOutputFormat.STANDARD,
            norm_calibration="token_alpha",
            k_train=8,
        )
        self.assertTrue(
            torch.equal(
                draft_stock.forward_cuda(hidden, logits).topk_weights,
                draft_cal.forward_cuda(hidden, logits).topk_weights,
            )
        )

        # 2. scoring_func="sigmoid" skips calibration
        sig_bias = torch.zeros(128, device="cuda", dtype=torch.float32)
        sig_stock = TopK(
            top_k=4,
            layer_id=0,
            is_draft=False,
            scoring_func="sigmoid",
            correction_bias=sig_bias,
            output_format=TopKOutputFormat.STANDARD,
        )
        sig_cal = TopK(
            top_k=4,
            layer_id=0,
            is_draft=False,
            scoring_func="sigmoid",
            correction_bias=sig_bias,
            output_format=TopKOutputFormat.STANDARD,
            norm_calibration="token_alpha",
            k_train=8,
        )
        self.assertTrue(
            torch.equal(
                sig_stock.forward_cuda(hidden, logits).topk_weights,
                sig_cal.forward_cuda(hidden, logits).topk_weights,
            )
        )

        # 3. renormalize=False skips calibration
        noren_stock = TopK(
            top_k=4,
            layer_id=0,
            is_draft=False,
            renormalize=False,
            output_format=TopKOutputFormat.STANDARD,
        )
        noren_cal = TopK(
            top_k=4,
            layer_id=0,
            is_draft=False,
            renormalize=False,
            output_format=TopKOutputFormat.STANDARD,
            norm_calibration="token_alpha",
            k_train=8,
        )
        self.assertTrue(
            torch.equal(
                noren_stock.forward_cuda(hidden, logits).topk_weights,
                noren_cal.forward_cuda(hidden, logits).topk_weights,
            )
        )

        # 4. use_grouped_topk=True skips calibration
        grp_stock = TopK(
            top_k=4,
            layer_id=0,
            is_draft=False,
            use_grouped_topk=True,
            num_expert_group=8,
            topk_group=4,
            output_format=TopKOutputFormat.STANDARD,
        )
        grp_cal = TopK(
            top_k=4,
            layer_id=0,
            is_draft=False,
            use_grouped_topk=True,
            num_expert_group=8,
            topk_group=4,
            output_format=TopKOutputFormat.STANDARD,
            norm_calibration="token_alpha",
            k_train=8,
        )
        self.assertTrue(
            torch.equal(
                grp_stock.forward_cuda(hidden, logits).topk_weights,
                grp_cal.forward_cuda(hidden, logits).topk_weights,
            )
        )

        # 5. k_train > num_experts skips calibration
        oob_stock = TopK(
            top_k=4,
            layer_id=0,
            is_draft=False,
            output_format=TopKOutputFormat.STANDARD,
        )
        oob_cal = TopK(
            top_k=4,
            layer_id=0,
            is_draft=False,
            output_format=TopKOutputFormat.STANDARD,
            norm_calibration="token_alpha",
            k_train=256,
        )
        self.assertTrue(
            torch.equal(
                oob_stock.forward_cuda(hidden, logits).topk_weights,
                oob_cal.forward_cuda(hidden, logits).topk_weights,
            )
        )


if __name__ == "__main__":
    unittest.main()
