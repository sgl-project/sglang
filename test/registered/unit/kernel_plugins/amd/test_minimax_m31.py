# SPDX-License-Identifier: Apache-2.0
"""MiniMax-M3.1 TP4 must select the same layouts before and after resolution."""

import unittest
from unittest.mock import patch

from transformers import PretrainedConfig

from sglang.srt.arg_groups.cuda_graph_hook import parse_cuda_graph_config
from sglang.srt.arg_groups.model_override_base import resolved_view, resolving_view
from sglang.srt.arg_groups.overrides import declare_resolution
from sglang.srt.configs.minimax_vl import MiniMaxM3VLConfig
from sglang.srt.environ import envs
from sglang.srt.kernel_plugins.amd.minimax_m31 import (
    _compatible,
    _environment_compatible,
    _kernels_ready,
    tp4_enabled,
)
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, stage="base-a", runner_config="cpu")


def _args(**changes):
    values = dict(
        model_path="amd/MiniMax-M3.1-Flash-Quark-MXFP4",
        tp_size=4,
        speculative_algorithm="DSPARK",
        speculative_dspark_block_size=7,
        speculative_use_block_verification=True,
        cuda_graph_backend_prefill="breakable",
        fp8_gemm_runner_backend="aiter",
    )
    return ServerArgs(**(values | changes))


def _checkpoint(**changes):
    text = dict(
        hidden_size=6144,
        num_hidden_layers=60,
        num_attention_heads=64,
        num_key_value_heads=4,
        head_dim=128,
        vocab_size=200064,
        num_local_experts=128,
        num_experts_per_tok=4,
        hidden_act="swigluoai",
    )
    return MiniMaxM3VLConfig.from_dict(
        dict(
            architectures=["MiniMaxM3SparseForConditionalGeneration"],
            text_config=text | changes,
            quantization_config={
                "quant_method": "quark",
                "layer_quant_config": {
                    "language_model.model.layers.0.self_attn.q_proj": {
                        "weight": {
                            "dtype": "fp8_e4m3",
                            "block_size": [1, 32],
                            "scale_type": "float8_e8m0fnu",
                        }
                    }
                },
            },
        )
    )


class TestMiniMaxM31TP4(CustomTestCase):
    def test_m31_resolution(self):
        args, hf = _args(), _checkpoint()
        self.assertTrue(_compatible(resolving_view(args), hf, "quark"))
        parse_cuda_graph_config(args)
        declare_resolution(
            args,
            "minimax_m3",
            quantization="quark",
            page_size=128,
            attention_backend="triton",
            moe_runner_backend="aiter",
            kv_cache_dtype="fp8_e4m3",
            speculative_draft_kv_cache_dtype="fp8_e4m3",
            speculative_draft_attention_backend="triton",
            speculative_num_draft_tokens=8,
        )
        cfg = resolved_view(args)
        self.assertTrue(_compatible(cfg, hf, cfg.quantization))
        declare_resolution(
            args, "incompatible", speculative_draft_kv_cache_dtype="bf16"
        )
        self.assertFalse(_compatible(resolved_view(args), hf, "quark"))

    def test_unsupported_layouts(self):
        hf = _checkpoint()
        for field, value in (
            ("tp_size", 8),
            ("pp_size", 2),
            ("attn_dp_size", 2),
            ("ep_size", 4),
            ("disaggregation_mode", "prefill"),
            ("enable_lora", True),
            ("chunked_prefill_size", 65536),
            ("chunked_prefill_size", -1),
            ("max_prefill_tokens", 65536),
            ("enable_dynamic_chunking", True),
            ("enable_amd_monokernel", True),
            ("speculative_dspark_block_size", 8),
            ("speculative_num_draft_tokens", 7),
            ("speculative_use_block_verification", False),
            ("speculative_draft_kv_cache_dtype", "bf16"),
            ("kv_cache_dtype", "bf16"),
            ("page_size", 64),
            ("decode_attention_backend", "aiter"),
            ("cuda_graph_max_bs_prefill", 8192),
        ):
            with self.subTest(field=field):
                self.assertFalse(_compatible(_args(**{field: value}), hf, "quark"))

    def test_missing_operation_preserves_original_backend(self):
        from sglang.kernels.plugin_kernels.amd import operators

        def resolve(name):
            return "plugin is incomplete" if name.endswith(".mxfp4_moe") else self.fail

        with patch.object(operators, "_resolve", side_effect=resolve):
            with self.assertLogs(level="WARNING") as log:
                self.assertFalse(_kernels_ready())
            self.assertIn("mxfp4_moe: plugin is incomplete", log.output[-1])

    def test_optional_fusions_keep_the_packed_target(self):
        from sglang.kernels.plugin_kernels.amd import minimax_m31, operators

        minimax_m31.draft_prefix.cache_clear()
        self.addCleanup(minimax_m31.draft_prefix.cache_clear)
        for name, prepare in (
            ("draft_verify", minimax_m31.draft_prefix),
            ("sample_rows", lambda: minimax_m31.optional("sample_rows", "cuda")),
        ):
            with self.subTest(name=name):

                def resolve(op):
                    return "unavailable" if op == f"minimax_m31.{name}" else self.fail

                with patch.object(operators, "_resolve", side_effect=resolve):
                    self.assertTrue(_kernels_ready())
                    with self.assertLogs(operators.logger, "WARNING") as log:
                        self.assertIsNone(prepare())
                    self.assertIn(f"{name} declined: unavailable", log.output[-1])

    def test_checkpoint_contract(self):
        args, hf = _args(), _checkpoint()
        self.assertFalse(_compatible(args, _checkpoint(head_dim=64), "quark"))
        self.assertFalse(_compatible(args, hf, "minimax_m3_nvfp4"))
        if isinstance(hf.text_config, dict):
            hf.text_config = PretrainedConfig(**hf.text_config)
        self.assertTrue(_compatible(args, hf, "quark"))
        hf.quantization_config["layer_quant_config"] = {}
        self.assertFalse(_compatible(args, hf, "quark"))

    def test_disabled_routes(self):
        with envs.SGLANG_ENABLE_AMD_MONO_RUNTIME_M31_OPTIMIZATION.override(False):
            self.assertFalse(
                tp4_enabled(_args(), hf_config=_checkpoint(), quantization="quark")
            )
        with envs.SGLANG_USE_AITER.override(True):
            for var, setting in (
                (envs.SGLANG_PLUGINS, "other"),
                (envs.SGLANG_MINIMAX_M3_AMD_KV_FORMAT, "fp8"),
                (envs.SGLANG_ENABLE_MINIMAX_M3_AMD_QUICK_REDUCE_INT4, True),
            ):
                with self.subTest(var=var.name), var.override(setting):
                    self.assertFalse(_environment_compatible())


if __name__ == "__main__":
    unittest.main()
