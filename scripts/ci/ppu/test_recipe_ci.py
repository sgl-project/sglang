# SPDX-License-Identifier: Apache-2.0

import argparse
import contextlib
import copy
import io
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import yaml
from ppu_recipe import (
    ALLOWED_PRESET_SLOTS,
    DEFAULT_AUTHORING_DOC,
    DEFAULT_MATRIX_DOC,
    DEFAULT_POLICY_ROOT,
    REPO_ROOT,
    SGLANG_SENSITIVE_DEST_NAMES,
    ValidationError,
    _format_flags_and_env,
    _is_credential_flag,
    _is_mla_model,
    _load_yaml,
    _md_code,
    _redact_error_text,
    _scan_text,
    _validate_flag_list,
    golden_path_for,
    iter_recipe_catalog_entries,
)
from ppu_recipe import main as ppu_recipe_main
from ppu_recipe import (
    render_ci_matrix_markdown,
    render_resolved_diff_markdown,
    resolve_launched_gpu_ids,
    resolve_recipe,
    scan_stray_serving_recipes,
    substitute_validation_placeholders,
    validate_flags_with_parser,
    validate_paths,
    validate_policy_structure,
    validate_serving_recipe_structure,
    verify_secret_flag_registry_parity,
)
from recipe_bundle import sha256, wheel_inventory
from recipe_cluster_config import BACKEND_SHA, CONFIG_NAME, load_settings
from recipe_cluster_diagnostics import diagnostic_codes, recent_failures
from recipe_publish import publish, validate
from recipe_report import legacy_result
from recipe_report import main as report_recipe
from recipe_retention import retain
from recipe_runner import (
    cached_model_path,
    metrics_zero,
    probes,
    read_eval_reviews,
    run,
)
from recipe_select import cluster_width, select


def fast_result():
    return {
        "schema": "ppu-sanity/v1",
        "model": "glm-5.3",
        "tier": "fast_sanity",
        "source_sha": "a" * 40,
        "recipe_tree_sha256": "0" * 64,
        "config_digest": "c" * 64,
        "outcome": "pass",
        "runtime_image": "@sha256:" + "d" * 64,
        "route": "native-build + sglang-release-runtime",
        "parser_checked": True,
        "sse_verified": True,
        "private_retention": True,
        "queue_s": 2,
        "cold_start_s": 3.0,
        "layer_override": None,
    }


class RecipeContractTest(unittest.TestCase):
    def test_fast_probe_accepts_reasoning_only_completion_with_complete_sse(self):
        sampling = {"temperature": 1.0, "top_p": 1.0, "top_k": -1}
        settings = {"prompt": "Compute 6 * 7.", "max_tokens": 16, **sampling}
        answer = {
            "message": {"content": None, "reasoning_content": "reasoning text"},
            "finish_reason": "length",
        }
        stream = io.BytesIO(
            b'data: {"choices":[{"delta":{"reasoning_content":"R"},"finish_reason":null}]}\n\n'
            b'data: {"choices":[{"delta":{},"finish_reason":"length"}]}\n\n'
            b"data: [DONE]\n\n"
        )
        stream.headers = Mock()
        stream.headers.get_content_type.return_value = "text/event-stream"
        with tempfile.TemporaryDirectory() as temp:
            results = Path(temp) / "results"
            results.mkdir()
            with patch("recipe_runner.RESULTS", results):
                response = io.BytesIO(json.dumps({"choices": [answer]}).encode())
                with patch(
                    "recipe_runner.request", side_effect=(response, stream)
                ) as request:
                    probes(settings, fast=True)
                for call in request.call_args_list:
                    payload = json.loads(call.args[1])
                    self.assertEqual({key: payload[key] for key in sampling}, sampling)
                self.assertEqual(
                    json.loads((results / "chat-probe-response.json").read_text()),
                    answer,
                )
                for fast, choice in (
                    (True, dict(answer, finish_reason=None)),
                    (True, dict(answer, message={"content": " "})),
                    (False, answer),
                ):
                    with self.subTest(fast=fast, choice=choice):
                        response = io.BytesIO(
                            json.dumps({"choices": [choice]}).encode()
                        )
                        with patch("recipe_runner.request", return_value=response):
                            with self.assertRaisesRegex(
                                ValueError, "non-streaming response"
                            ):
                                probes(settings, fast=fast)

    def test_default_fast_selects_all_models(self):
        self.assertEqual(
            select("fast_sanity", ""),
            {
                "include": [
                    {"model": "deepseek-v4-flash-tp8", "ppu_count": 8},
                    {"model": "deepseek-v4-flash", "ppu_count": 8},
                    {"model": "deepseek-v4-pro", "ppu_count": 8},
                    {"model": "deepseek-v4.1-flash-1017", "ppu_count": 8},
                    {"model": "deepseek-v4.1-flash", "ppu_count": 8},
                    {"model": "glm-5.3-flash", "ppu_count": 2},
                    {"model": "glm-5.3-tp4", "ppu_count": 4},
                    {"model": "glm-5.3", "ppu_count": 8},
                    {
                        "model": "kimi-k2.6-810e-w4a8",
                        "ppu_count": 8,
                        "board": "OAM-810E",
                    },
                    {"model": "kimi-k2.6", "ppu_count": 8},
                    {"model": "minimax-m3-fp8", "ppu_count": 8},
                    {"model": "minimax-m3.1-flash", "ppu_count": 8},
                    {"model": "minimax-m3", "ppu_count": 8},
                    {
                        "model": "qwen3.8-27b-810e-bf16",
                        "ppu_count": 1,
                        "board": "OAM-810E",
                    },
                    {"model": "qwen3.8-27b", "ppu_count": 2},
                    {"model": "qwen3.8-flash-next-tp4", "ppu_count": 4},
                    {"model": "qwen3.8-flash-next", "ppu_count": 8},
                ]
            },
        )

    def test_nightly_exact_filter(self):
        self.assertEqual(
            select("model_sanity", "glm-5.3"),
            {"include": [{"model": "glm-5.3", "ppu_count": 8}]},
        )
        self.assertEqual(
            select("model_sanity", "deepseek-v4-flash-tp8"),
            {"include": [{"model": "deepseek-v4-flash-tp8", "ppu_count": 8}]},
        )
        with self.assertRaises(ValueError):
            select("model_sanity", "glm")
        with self.assertRaises(ValueError):
            select("model_sanity", "glm-5.3,glm-5.3")
        with self.assertRaises(ValueError):
            select("model_sanity", "qwen3.8-27b")

    def test_plan_rejects_width_mismatch_and_multiple_nodes(self):
        policy = DEFAULT_POLICY_ROOT / "models/qwen3.8-27b.yaml"
        for topology in (
            {"kind": "single_node", "nodes": 1, "devices_per_node": 8},
            {"kind": "multi_node_ep", "nodes": 2, "devices_per_node": 2},
        ):
            with (
                self.subTest(topology=topology),
                patch(
                    "recipe_select._load_yaml",
                    side_effect=[_load_yaml(policy), {"ppu": {"topology": topology}}],
                ),
            ):
                with self.assertRaisesRegex(ValueError, "unsupported cluster topology"):
                    cluster_width(policy, "fast_sanity")

    def test_glm_tp4_preserves_the_pinned_model_identity(self):
        recipes = REPO_ROOT / "test/ppu/recipes/zai-org"
        tp8 = resolve_recipe(recipes / "GLM-5.3.yaml")
        tp4 = resolve_recipe(recipes / "GLM-5.3-TP4.yaml")
        self.assertEqual(tp4["model_id"], tp8["model_id"])
        self.assertEqual(tp4["hf_model_id"], tp8["hf_model_id"])
        self.assertEqual(tp4["server_env"], tp8["server_env"])
        self.assertEqual((tp4["ppu_count"], tp8["ppu_count"]), (4, 8))

    def test_deepseek_v41_fast_uses_pure_tp8(self):
        model = "deepseek-v4.1-flash"
        policy = DEFAULT_POLICY_ROOT / f"models/{model}.yaml"
        recipe = REPO_ROOT / _load_yaml(policy)["recipe"]
        resolved = resolve_recipe(recipe, policy_path=policy, tier="fast_sanity")
        flags = resolved["flags"]
        self.assertEqual(resolved["ppu_count"], 8)
        self.assertEqual(flags[flags.index("--tp-size") + 1], "8")
        self.assertIsNone(resolved["layer_override"])
        for flag in (
            "--attn-dp-size",
            "--dp-size",
            "--enable-dp-lm-head",
            "--moe-a2a-backend",
            "--deepep-mode",
        ):
            self.assertNotIn(flag, flags)
        with self.assertRaises(ValueError):
            select("model_sanity", model)

    def test_deepseek_v41_1017_uses_engram_snapshot_for_both_tiers(self):
        policy_path = DEFAULT_POLICY_ROOT / "models/deepseek-v4.1-flash-1017.yaml"
        policy = _load_yaml(policy_path)
        recipe = REPO_ROOT / policy["recipe"]
        fast = resolve_recipe(recipe, policy_path=policy_path, tier="fast_sanity")
        nightly = resolve_recipe(recipe, policy_path=policy_path, tier="model_sanity")
        legacy = resolve_recipe(recipe.with_name("DeepSeek-V4.1-Flash.yaml"))
        for config in (fast, nightly):
            self.assertEqual(config["ppu_count"], 8)
            self.assertIsNone(config["layer_override"])
            self.assertNotIn(
                "SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE", config["server_env"]
            )
            self.assertNotEqual(config["hf_model_id"], legacy["hf_model_id"])
            engram_idx = config["flags"].index("--engram-config")
            self.assertEqual(config["flags"][engram_idx + 1], '{"lookup":"all_reduce"}')
            legacy_idx = legacy["flags"].index("--engram-config")
            self.assertEqual(
                config["flags"][engram_idx + 1], legacy["flags"][legacy_idx + 1]
            )
        self.assertTrue(fast["dummy_weights"])
        self.assertFalse(nightly["dummy_weights"])
        golden_path = (
            REPO_ROOT
            / "test/ppu/golden"
            / f"accuracy_{nightly['golden_model_key']}_890p.json"
        )
        golden = json.loads(golden_path.read_text())
        stage = next(
            stage
            for stage in policy["tiers"]["model_sanity"]["stages"]
            if stage["kind"] == "evalscope"
        )
        self.assertEqual(fast["hf_model_id"], golden["checkpoint"])
        self.assertEqual(nightly["hf_model_id"], golden["checkpoint"])
        self.assertEqual(stage["generation"], golden["generation"])
        self.assertEqual(golden["dataset"]["num_expected"], 1319)
        self.assertEqual(golden["score_num"], 1281)

    def test_minimax_fp8_selects_the_fp8_checkpoint(self):
        model = "minimax-m3-fp8"
        policy_path = DEFAULT_POLICY_ROOT / f"models/{model}.yaml"
        recipe = REPO_ROOT / _load_yaml(policy_path)["recipe"]
        config = resolve_recipe(recipe, policy_path=policy_path, tier="fast_sanity")
        self.assertEqual(
            config["hf_model_id"],
            "T-HEAD/MiniMax-M3-Quant-W-FP8-PerChannel-A-FP8-PerToken",
        )
        self.assertEqual(config["ppu_count"], 8)
        self.assertTrue(config["dummy_weights"])
        self.assertIsNone(config["layer_override"])

    def test_minimax_nightly_uses_published_quantized_reference(self):
        self.assert_nightly_reference("minimax-m3", width=8, correct=1284)
        self.assert_nightly_reference("minimax-m3-fp8", width=8, correct=1284)

    def test_deepseek_pro_can_run_full_gsm8k_against_published_reference(self):
        self.assert_nightly_reference("deepseek-v4-pro", width=8, correct=1285)

    def test_kimi_nightly_uses_published_tp8_reference(self):
        self.assert_nightly_reference("kimi-k2.6", width=8, correct=1291)

    def test_glm_flash_nightly_uses_tp2_and_full_gsm8k_reference(self):
        self.assert_nightly_reference("glm-5.3-flash", width=2, correct=1279)

    def test_glm_nightly_has_separate_tp4_reference(self):
        self.assert_nightly_reference("glm-5.3-tp4", width=4, correct=1282)

    def test_fast_sanity_policy_rejects_an_unknown_cache_value(self):
        policy = _load_yaml(DEFAULT_POLICY_ROOT / "models/qwen3.8-flash-next.yaml")
        policy["tiers"]["fast_sanity"]["cache"] = "auto"
        with self.assertRaisesRegex(ValidationError, r"fast_sanity\.cache"):
            validate_policy_structure(policy, context="test")

    def test_qwen_flash_next_fast_uses_the_eight_device_deepep_profile(self):
        policy = DEFAULT_POLICY_ROOT / "models/qwen3.8-flash-next.yaml"
        recipe = REPO_ROOT / _load_yaml(policy)["recipe"]
        resolved = resolve_recipe(recipe, policy_path=policy, tier="fast_sanity")
        self.assertEqual(resolved["ppu_count"], 8)
        self.assertIsNone(resolved["layer_override"])
        flags = resolved["flags"]
        for name, value in (
            ("--tp-size", "8"),
            ("--attn-dp-size", "8"),
            ("--attention-backend", "fa3"),
            ("--moe-a2a-backend", "deepep"),
            ("--speculative-algorithm", "NEXTN"),
            ("--speculative-num-draft-tokens", "3"),
            ("--dist-timeout", "3600"),
            ("--watchdog-timeout", "3600"),
            ("--load-format", "dummy"),
        ):
            self.assertEqual(flags[flags.index(name) + 1], value)
        self.assertEqual(
            resolved["server_env"],
            {
                "NCCL_CUMEM_ENABLE": "1",
                "SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK": "512",
                "SGLANG_SAIL_DEEPEP_RECV_HOOK": "0",
            },
        )
        self.assertIn("--disable-radix-cache", flags)
        self.assertIn("--ple-offload-embedding", flags)
        self.assertNotIn("--dp-size", flags)
        self.assertNotIn("--page-size", flags)
        self.assertNotIn("--mamba-radix-cache-strategy", flags)

    def test_qwen_flash_next_dp8_nightly_keeps_nextn_and_enables_paged_cache(self):
        model = "qwen3.8-flash-next"
        self.assertEqual(
            select("model_sanity", model),
            {"include": [{"model": model, "ppu_count": 8}]},
        )
        policy = DEFAULT_POLICY_ROOT / f"models/{model}.yaml"
        config = resolve_recipe(
            REPO_ROOT / _load_yaml(policy)["recipe"],
            policy_path=policy,
            tier="model_sanity",
        )
        self.assertEqual(config["golden_model_key"], "qwen3.8-flash-next-dp8-ep")
        self.assertFalse(config["dummy_weights"])
        flags = config["flags"]
        for name, value in (
            ("--tp-size", "8"),
            ("--attn-dp-size", "8"),
            ("--moe-a2a-backend", "deepep"),
            ("--attention-backend", "fa3"),
            ("--linear-attn-prefill-backend", "triton"),
            ("--linear-attn-decode-backend", "triton"),
            ("--linear-attn-verify-backend", "triton"),
            ("--speculative-algorithm", "NEXTN"),
            ("--speculative-num-steps", "2"),
            ("--speculative-eagle-topk", "1"),
            ("--speculative-num-draft-tokens", "3"),
            ("--speculative-draft-model-quantization", "unquant"),
            ("--dist-timeout", "3600"),
            ("--watchdog-timeout", "3600"),
            ("--page-size", "64"),
            ("--mamba-radix-cache-strategy", "extra_buffer"),
        ):
            self.assertEqual(flags[flags.index(name) + 1], value)
        self.assertEqual(
            config["server_env"],
            {
                "NCCL_CUMEM_ENABLE": "1",
                "SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK": "512",
                "SGLANG_SAIL_DEEPEP_RECV_HOOK": "0",
            },
        )
        self.assertIn("--enable-dp-lm-head", flags)
        for name in (
            "--disable-radix-cache",
            "--load-format",
            "--disable-overlap-schedule",
        ):
            self.assertNotIn(name, flags)
        stages = _load_yaml(policy)["tiers"]["model_sanity"]["stages"]
        stage = next(stage for stage in stages if stage["kind"] == "evalscope")
        self.assertIsNone(stage["limit"])
        self.assertEqual(stage["seed"], 42)
        self.assertEqual(stage["eval_batch_size"], 128)
        golden_path = (
            REPO_ROOT
            / f"test/ppu/golden/accuracy_{config['golden_model_key']}_890p.json"
        )
        golden = json.loads(golden_path.read_text())
        self.assertEqual(golden["model"], config["golden_model_key"])
        self.assertEqual(golden["checkpoint"], config["hf_model_id"])
        self.assertEqual(golden["serving"]["ppu_count"], config["ppu_count"])
        self.assertEqual(golden["serving"]["data_parallel_size"], 8)
        self.assertTrue(golden["serving"]["enable_expert_parallel"])
        self.assertEqual(golden["generation"], stage["generation"])
        self.assertEqual(golden["dataset"]["dataset_id"], stage["dataset"])
        self.assertEqual(golden["dataset"]["num_expected"], 1319)
        self.assertEqual(golden["score_num"], 1287)
        self.assertEqual(golden["score"], 0.9757)

    def test_qwen_flash_next_tp4_uses_pure_tensor_parallelism(self):
        model = "qwen3.8-flash-next-tp4"
        self.assertEqual(
            select("fast_sanity", model),
            {"include": [{"model": model, "ppu_count": 4}]},
        )
        policy = DEFAULT_POLICY_ROOT / f"models/{model}.yaml"
        recipe = REPO_ROOT / _load_yaml(policy)["recipe"]
        config = resolve_recipe(recipe, policy_path=policy, tier="fast_sanity")
        dp8 = resolve_recipe(recipe.with_name("Qwen3.8-Flash-Next.yaml"))
        self.assertEqual(config["hf_model_id"], dp8["hf_model_id"])
        self.assertEqual(config["resolved_tokenizer"], dp8["resolved_tokenizer"])
        self.assertIsNone(config["layer_override"])
        flags = config["flags"]
        for name, value in (
            ("--tp-size", "4"),
            ("--context-length", "16384"),
            ("--attention-backend", "triton"),
            ("--speculative-algorithm", "NEXTN"),
            ("--load-format", "dummy"),
        ):
            self.assertEqual(flags[flags.index(name) + 1], value)
        for name in (
            "--dp-size",
            "--attn-dp-size",
            "--enable-dp-lm-head",
            "--moe-a2a-backend",
            "--moe-dense-tp-size",
        ):
            self.assertNotIn(name, flags)
        self.assertIn("--disable-radix-cache", flags)

    def test_qwen_flash_next_tp4_nightly_uses_real_weights_and_paged_mamba_cache(self):
        model = "qwen3.8-flash-next-tp4"
        self.assert_nightly_reference(model, width=4, correct=1285)
        policy = DEFAULT_POLICY_ROOT / f"models/{model}.yaml"
        recipe = REPO_ROOT / _load_yaml(policy)["recipe"]
        config = resolve_recipe(recipe, policy_path=policy, tier="model_sanity")
        flags = config["flags"]
        self.assertEqual(flags[flags.index("--attention-backend") + 1], "triton")
        self.assertEqual(flags[flags.index("--page-size") + 1], "64")
        self.assertEqual(
            flags[flags.index("--mamba-radix-cache-strategy") + 1], "extra_buffer"
        )
        for flag in (
            "--disable-radix-cache",
            "--speculative-algorithm",
            "--load-format",
        ):
            self.assertNotIn(flag, flags)

    def assert_nightly_reference(self, model, *, width, correct):
        self.assertEqual(
            select("model_sanity", model),
            {"include": [{"model": model, "ppu_count": width}]},
        )
        policy_path = DEFAULT_POLICY_ROOT / f"models/{model}.yaml"
        policy = _load_yaml(policy_path)
        config = resolve_recipe(
            REPO_ROOT / policy["recipe"], policy_path=policy_path, tier="model_sanity"
        )
        reference_path = (
            REPO_ROOT
            / "test/ppu/golden"
            / f"accuracy_{config['golden_model_key']}_890p.json"
        )
        reference = json.loads(reference_path.read_text())
        stage = next(
            stage
            for stage in policy["tiers"]["model_sanity"]["stages"]
            if stage["kind"] == "evalscope"
        )
        self.assertEqual(config["hf_model_id"], reference["checkpoint"])
        self.assertEqual(config["ppu_count"], reference["serving"]["ppu_count"])
        self.assertEqual(stage["dataset"], reference["dataset"]["dataset_id"])
        self.assertEqual(stage["generation"], reference["generation"])
        self.assertEqual(reference["tolerance"], {"mode": "band", "abs": 0.02})
        self.assertEqual(reference["dataset"]["num_expected"], 1319)
        self.assertEqual(reference["score_num"], correct)
        self.assertIsNone(stage["limit"])
        self.assertFalse(config["dummy_weights"])

    def test_policy_switches(self):
        policy = DEFAULT_POLICY_ROOT / "models/glm-5.3.yaml"
        recipe = REPO_ROOT / _load_yaml(policy)["recipe"]
        resolved = resolve_recipe(recipe, policy_path=policy, tier="fast_sanity")
        self.assertEqual(
            resolved["argv"][:5], ["python3", "-I", "-B", "-m", "sglang.launch_server"]
        )
        self.assertIsNone(resolved["layer_override"])
        self.assertNotIn("--json-model-override-args", resolved["flags"])
        self.assertIn("dummy", resolved["flags"])
        self.assertNotIn("--disable-radix-cache", resolved["flags"])
        explicit_override = resolve_recipe(
            recipe, policy_path=policy, tier="fast_sanity", layer_override=2
        )
        self.assertIn('{"num_hidden_layers":2}', explicit_override["flags"])
        self.assertNotEqual(
            explicit_override["config_digest"], resolved["config_digest"]
        )
        perf = resolve_recipe(recipe, cache="disabled")
        self.assertIn("--disable-radix-cache", perf["flags"])
        self.assertNotIn("--load-format", perf["flags"])

    def test_fast_runs_each_model_directly_with_full_layers(self):
        @contextlib.contextmanager
        def ready(config, label, timings, timeout):
            timings["cold_start_s"] = 3.0
            yield

        for model, ready_timeout, width in (
            ("glm-5.3", 1350, 8),
            ("glm-5.3-tp4", 1350, 4),
            ("glm-5.3-flash", 1000, 2),
            ("deepseek-v4-flash", 1000, 8),
            ("deepseek-v4-flash-tp8", 1000, 8),
            ("deepseek-v4-pro", 1000, 8),
            ("deepseek-v4.1-flash", 1350, 8),
            ("deepseek-v4.1-flash-1017", 1350, 8),
            ("kimi-k2.6", 1000, 8),
            ("minimax-m3", 1000, 8),
            ("minimax-m3-fp8", 1000, 8),
            ("qwen3.8-27b", 1000, 2),
            ("qwen3.8-flash-next", 1350, 8),
            ("qwen3.8-flash-next-tp4", 1350, 4),
        ):
            with (
                self.subTest(model=model),
                tempfile.TemporaryDirectory() as temp,
                patch.dict(
                    os.environ,
                    {
                        "PPU_RECIPE_CONTAINER_MODEL": temp,
                        "RECIPE_PPU_COUNT": str(width),
                    },
                ),
                patch("recipe_runner.RESULTS", Path(temp) / "results"),
                patch("recipe_runner.server", side_effect=ready) as server,
                patch("recipe_runner.probes") as probes,
            ):
                result = run(
                    DEFAULT_POLICY_ROOT / f"models/{model}.yaml", "fast_sanity", 0
                )
                self.assertEqual(server.call_count, 1)
                config, label, _, timeout = server.call_args.args
                self.assertEqual((label, timeout), ("fast_full", ready_timeout))
                self.assertEqual(config["ppu_count"], width)
                self.assertIn("dummy", config["flags"])
                self.assertNotIn("--json-model-override-args", config["flags"])
                probes.assert_called_once()
                self.assertIsNone(result["layer_override"])
                self.assertNotIn("fallback_reason", result)

    def test_model_sanity_startup_budget_accounts_for_slow_weight_loads(self):
        for model, width, expected_timeout, board in (
            ("glm-5.3-flash", 2, 6600, "ZW-M890P"),
            ("minimax-m3", 8, 6600, "ZW-M890P"),
            ("minimax-m3-fp8", 8, 6600, "ZW-M890P"),
            ("deepseek-v4-pro", 8, 6000, "ZW-M890P"),
            ("deepseek-v4-flash", 8, 6000, "ZW-M890P"),
            ("deepseek-v4-flash-tp8", 8, 6000, "ZW-M890P"),
            ("deepseek-v4-flash-810e-w8a8", 8, 6000, "OAM-810E"),
            ("kimi-k2.6", 8, 6000, "ZW-M890P"),
            ("glm-5.3", 8, 6600, "ZW-M890P"),
            ("glm-5.3-tp4", 4, 6600, "ZW-M890P"),
            ("qwen3.8-flash-next", 8, 5100, "ZW-M890P"),
            ("qwen3.8-flash-next-tp4", 4, 5100, "ZW-M890P"),
            ("qwen3.8-27b-810e-bf16", 1, 2400, "OAM-810E"),
        ):
            env = {
                "PPU_CI_BOARD": board,
                "RECIPE_PPU_COUNT": str(width),
            }
            if board == "OAM-810E":
                # Non-default 810E variants resolve weights through PPU_CI_HF_CACHE_ROOT.
                use_cache_ref = True
            else:
                use_cache_ref = False
            with (
                self.subTest(model=model),
                tempfile.TemporaryDirectory() as temp,
            ):
                run_env = dict(env)
                if use_cache_ref:
                    run_env["PPU_CI_HF_CACHE_ROOT"] = temp
                else:
                    run_env["PPU_RECIPE_CONTAINER_MODEL"] = temp
                with (
                    patch.dict(os.environ, run_env, clear=False),
                    patch("recipe_runner.RESULTS", Path(temp) / "results"),
                    patch(
                        "recipe_runner.cached_model_path",
                        return_value=(temp, "a" * 40),
                    ) as mock_cache,
                    patch(
                        "recipe_runner.server",
                        side_effect=RuntimeError("stop at launch"),
                    ) as launch,
                ):
                    with self.assertRaisesRegex(RuntimeError, "stop at launch"):
                        run(
                            DEFAULT_POLICY_ROOT / f"models/{model}.yaml",
                            "model_sanity",
                            0,
                        )
                    if use_cache_ref:
                        mock_cache.assert_called_once()
                    else:
                        mock_cache.assert_not_called()
                    config, tier, _, timeout = launch.call_args.args
                    self.assertEqual(
                        (tier, timeout), ("model_sanity", expected_timeout)
                    )
                    self.assertNotIn("dummy", config["flags"])

    def test_worker_rejects_recipe_with_wrong_allocation(self):
        with (
            tempfile.TemporaryDirectory() as temp,
            patch.dict(
                os.environ,
                {"PPU_RECIPE_CONTAINER_MODEL": "unused", "RECIPE_PPU_COUNT": "8"},
            ),
            patch("recipe_runner.RESULTS", Path(temp) / "results"),
            patch("recipe_runner.server") as server,
        ):
            with self.assertRaisesRegex(
                ValueError, "incorrect recipe identity or device width"
            ):
                run(DEFAULT_POLICY_ROOT / "models/qwen3.8-27b.yaml", "fast_sanity", 0)
            server.assert_not_called()

    def test_cached_model_requires_the_exact_snapshot_offline(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            checkpoint = root / "checkpoint"
            checkpoint.mkdir()
            snapshot = root / ("a" * 40)
            snapshot.symlink_to(checkpoint, target_is_directory=True)
            for name in ("config.json", "tokenizer.json"):
                (checkpoint / name).write_text("{}")
            (checkpoint / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {"weight": "weight.safetensors"}})
            )
            shard = checkpoint / "weight.safetensors"
            shard.write_bytes(b"fixture")
            repo_id = "example/quantized-model"
            revision = "a" * 40
            download = Mock(return_value=str(snapshot))
            with (
                patch.dict(os.environ, {"HF_HUB_CACHE": str(root)}),
                patch.dict(
                    sys.modules,
                    {"huggingface_hub": SimpleNamespace(snapshot_download=download)},
                ),
            ):
                with self.assertRaisesRegex(ValueError, "pinned model snapshot"):
                    cached_model_path(repo_id, "main")
                download.assert_not_called()
                self.assertEqual(
                    cached_model_path(repo_id, revision),
                    (str(checkpoint.resolve()), revision),
                )
                download.assert_called_once_with(
                    repo_id=repo_id,
                    revision=revision,
                    cache_dir=root,
                    local_files_only=True,
                )
                shard.unlink()
                with self.assertRaisesRegex(ValueError, "missing shards"):
                    cached_model_path(repo_id, revision)

    def test_kimi_snapshot_accepts_only_complete_tiktoken_metadata(self):
        repo_id = "T-HEAD/Kimi-K2.6-MXFP4-FP8"
        revision = "d" * 40
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            snapshot = root / revision
            snapshot.mkdir()
            config = snapshot / "config.json"
            config.write_text(json.dumps({"model_type": "kimi_k25"}))
            for name in (
                "tokenizer_config.json",
                "tokenization_kimi.py",
                "tool_declaration_ts.py",
            ):
                (snapshot / name).write_text("fixture")
            (snapshot / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {"weight": "weight.safetensors"}})
            )
            (snapshot / "weight.safetensors").write_bytes(b"fixture")
            download = Mock(return_value=str(snapshot))
            with (
                patch.dict(os.environ, {"HF_HUB_CACHE": str(root)}),
                patch.dict(
                    sys.modules,
                    {"huggingface_hub": SimpleNamespace(snapshot_download=download)},
                ),
            ):
                with self.assertRaisesRegex(ValueError, "lacks tokenizer metadata"):
                    cached_model_path(repo_id, revision)
                (snapshot / "tiktoken.model").write_bytes(b"fixture")
                self.assertEqual(
                    cached_model_path(repo_id, revision),
                    (str(snapshot.resolve()), revision),
                )
                config.write_text(json.dumps({"model_type": "qwen3"}))
                with self.assertRaisesRegex(ValueError, "lacks tokenizer metadata"):
                    cached_model_path(repo_id, revision)

    def test_new_model_ref_is_resolved_to_a_concrete_revision(self):
        repo_id = "example/quantized-model"
        revision = "b" * 40
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            repo = root / "models--example--quantized-model"
            ref = repo / "refs/main"
            ref.parent.mkdir(parents=True)
            ref.write_text(revision)
            snapshot = repo / "snapshots" / revision
            snapshot.mkdir(parents=True)
            for name in ("config.json", "tokenizer.json"):
                (snapshot / name).write_text("{}")
            (snapshot / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {"weight": "weight.safetensors"}})
            )
            (snapshot / "weight.safetensors").write_bytes(b"fixture")
            download = Mock(return_value=str(snapshot))
            with (
                patch.dict(os.environ, {"HF_HUB_CACHE": str(root)}),
                patch.dict(
                    sys.modules,
                    {
                        "huggingface_hub": SimpleNamespace(snapshot_download=download),
                        "huggingface_hub.file_download": SimpleNamespace(
                            repo_folder_name=Mock(return_value=repo.name)
                        ),
                        "huggingface_hub.utils": SimpleNamespace(
                            validate_repo_id=Mock()
                        ),
                    },
                ),
            ):
                self.assertEqual(
                    cached_model_path(repo_id, None),
                    (str(snapshot.resolve()), revision),
                )
                download.assert_called_once_with(
                    repo_id=repo_id,
                    revision=revision,
                    cache_dir=root,
                    local_files_only=True,
                )
                ref.write_text("not-a-revision")
                with self.assertRaisesRegex(ValueError, "pinned model snapshot"):
                    cached_model_path(repo_id, None)
                self.assertEqual(download.call_count, 1)

    def test_deepseek_attention_parallelism_uses_eight_devices(self):
        policy = DEFAULT_POLICY_ROOT / "models/deepseek-v4-flash.yaml"
        recipe = REPO_ROOT / _load_yaml(policy)["recipe"]
        for tier in ("fast_sanity", "model_sanity"):
            with self.subTest(tier=tier):
                resolved = resolve_recipe(recipe, policy_path=policy, tier=tier)
                self.assertEqual(resolved["ppu_count"], 8)
                flags = resolved["flags"]
                for name, value in (
                    ("--attn-dp-size", "8"),
                    ("--moe-a2a-backend", "deepep"),
                    ("--deepep-mode", "auto"),
                    ("--moe-dense-tp-size", "1"),
                    ("--dist-timeout", "3600"),
                    ("--watchdog-timeout", "3600"),
                ):
                    self.assertEqual(flags[flags.index(name) + 1], value)
                self.assertEqual(
                    resolved["server_env"],
                    {
                        "DG_USE_MOE_DYNAMIC_TILE": "1",
                        "HGGC_EMBEDDED_COPY_THRESHOLD": "0x10000",
                        "NCCL_CUMEM_ENABLE": "1",
                        "SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK": "512",
                        "SGLANG_SAIL_DEEPEP_RECV_HOOK": "0",
                    },
                )
                page_size = int(flags[flags.index("--page-size") + 1])
                chunk_size = int(flags[flags.index("--chunked-prefill-size") + 1])
                self.assertEqual(chunk_size % (8 * page_size), 0)

    def test_deepseek_tp8_uses_same_checkpoint_and_paged_short_prefill(self):
        policy = DEFAULT_POLICY_ROOT / "models/deepseek-v4-flash-tp8.yaml"
        recipe = REPO_ROOT / _load_yaml(policy)["recipe"]
        default_policy = DEFAULT_POLICY_ROOT / "models/deepseek-v4-flash.yaml"
        for tier in ("fast_sanity", "model_sanity"):
            with self.subTest(tier=tier):
                resolved = resolve_recipe(recipe, policy_path=policy, tier=tier)
                default = resolve_recipe(recipe, policy_path=default_policy, tier=tier)
                self.assertEqual(resolved["preset"], "tp8")
                self.assertEqual(resolved["ppu_count"], 8)
                self.assertEqual(resolved["hf_model_id"], default["hf_model_id"])
                self.assertNotEqual(resolved["config_digest"], default["config_digest"])
                sparse_prefill = "SGLANG_OPT_FLASHMLA_SPARSE_PREFILL"
                self.assertEqual(
                    resolved["server_env"],
                    {
                        "DG_USE_MOE_DYNAMIC_TILE": "1",
                        "HGGC_EMBEDDED_COPY_THRESHOLD": "0x10000",
                        sparse_prefill: "0",
                    },
                )
                self.assertNotIn(sparse_prefill, default["server_env"])
                flags = resolved["flags"]
                self.assertEqual(flags[flags.index("--tp-size") + 1], "8")
                for flag in (
                    "--attn-dp-size",
                    "--enable-dp-lm-head",
                    "--moe-a2a-backend",
                    "--deepep-mode",
                    "--moe-dense-tp-size",
                    "--dist-timeout",
                    "--watchdog-timeout",
                ):
                    self.assertNotIn(flag, flags)

    def test_required_parser_fails_if_runtime_unavailable(self):
        with patch("ppu_recipe._build_sglang_serve_parser", side_effect=ImportError):
            with self.assertRaises(ValidationError):
                validate_paths(
                    [REPO_ROOT / "test/ppu/recipes/zai-org/GLM-5.3.yaml"],
                    sglang_parser_mode="required",
                )

    def test_resolve_recipe_reports_enabled_features(self):
        dsv4_recipe = REPO_ROOT / "test/ppu/recipes/deepseek-ai/DeepSeek-V4-Flash.yaml"
        dsv4_policy = DEFAULT_POLICY_ROOT / "models/deepseek-v4-flash.yaml"
        dsv4_tp8_policy = DEFAULT_POLICY_ROOT / "models/deepseek-v4-flash-tp8.yaml"
        glm_recipe = REPO_ROOT / "test/ppu/recipes/zai-org/GLM-5.3.yaml"
        glm_policy = DEFAULT_POLICY_ROOT / "models/glm-5.3.yaml"

        self.assertEqual(
            resolve_recipe(dsv4_recipe, policy_path=dsv4_policy, tier="fast_sanity")[
                "enabled_features"
            ],
            ["deepep"],
        )
        self.assertEqual(
            resolve_recipe(
                dsv4_recipe, policy_path=dsv4_tp8_policy, tier="model_sanity"
            )["enabled_features"],
            [],
        )
        self.assertEqual(
            resolve_recipe(glm_recipe, policy_path=glm_policy, tier="fast_sanity")[
                "enabled_features"
            ],
            [],
        )

    def test_checked_in_recipe_matrix_doc_is_up_to_date(self):
        expected = render_ci_matrix_markdown()
        self.assertTrue(DEFAULT_MATRIX_DOC.is_file())
        actual = DEFAULT_MATRIX_DOC.read_text(encoding="utf-8")
        self.assertEqual(
            actual,
            expected,
            "test/ppu/README.md is out of date; regenerate with: "
            "python3 -B scripts/ci/ppu/ppu_recipe.py render-matrix --output test/ppu/README.md",
        )
        self.assertEqual(_scan_text(actual, context="test/ppu/README.md"), [])
        self.assertIn("## PR CI (`fast_sanity`)", actual)
        self.assertIn("## Nightly CI (`model_sanity`)", actual)
        self.assertIn("`default` (none)", actual)
        self.assertIn("`deepep`", actual)

        fast_section, nightly_section = actual.split(
            "## Nightly CI (`model_sanity`)", 1
        )
        for entry in select("fast_sanity", "")["include"]:
            self.assertIn(f"[`{entry['model']}`]", fast_section)
        for entry in select("model_sanity", "")["include"]:
            self.assertIn(f"[`{entry['model']}`]", nightly_section)

    def test_render_matrix_uses_enforced_accuracy_band(self):
        glm_policy = DEFAULT_POLICY_ROOT / "models/glm-5.3.yaml"

        def load_policy_with_different_band(path):
            doc = _load_yaml(path)
            if path == glm_policy:
                doc["accuracy_gate"]["golden_band_abs"] = 0.03
            return doc

        with patch(
            "ppu_recipe._load_yaml", side_effect=load_policy_with_different_band
        ):
            actual = render_ci_matrix_markdown()

        self.assertEqual(actual, DEFAULT_MATRIX_DOC.read_text(encoding="utf-8"))

    def test_render_matrix_cli_check_passes_and_detects_drift(self):
        self.assertEqual(ppu_recipe_main(["render-matrix", "--check"]), 0)

        with tempfile.TemporaryDirectory() as root:
            tmp_dir = Path(root)
            missing = tmp_dir / "missing.md"
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr):
                self.assertEqual(
                    ppu_recipe_main(
                        ["render-matrix", "--output", str(missing), "--check"]
                    ),
                    1,
                )
            self.assertIn("matrix doc missing", stderr.getvalue())

            target = tmp_dir / "README.md"
            target.write_text("# stale\n", encoding="utf-8")
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr):
                self.assertEqual(
                    ppu_recipe_main(
                        ["render-matrix", "--output", str(target), "--check"]
                    ),
                    1,
                )
            self.assertIn("matrix doc out of date", stderr.getvalue())

            self.assertEqual(
                ppu_recipe_main(["render-matrix", "--output", str(target)]), 0
            )
            self.assertEqual(
                ppu_recipe_main(["render-matrix", "--output", str(target), "--check"]),
                0,
            )
            self.assertEqual(
                target.read_text(encoding="utf-8"), render_ci_matrix_markdown()
            )

    def test_bundle_rejects_modified_wheel_and_source(self):
        with tempfile.TemporaryDirectory() as root:
            directory = Path(root)
            source = "a" * 40
            files = (
                "source-sha.txt",
                "sglang-0.5-py3-none-any.whl",
                "sglang_kernel-0.1-cp312-cp312-linux_x86_64.whl",
            )
            for name in files:
                (directory / name).write_bytes(b"fixture")
            (directory / files[0]).write_text(source + "\n")
            (directory / "SHA256SUMS").write_text(
                "".join(f"{sha256(directory / name)}  {name}\n" for name in files)
            )
            wheel_inventory(directory, source)
            with self.assertRaises(ValueError):
                wheel_inventory(directory, "b" * 40)
            (directory / files[1]).write_bytes(b"changed")
            with self.assertRaises(ValueError):
                wheel_inventory(directory, source)


class RunEvidenceTest(unittest.TestCase):
    def test_metrics_require_present_and_zero_for_all_series(self):
        names = ("sglang:num_running_reqs", "sglang:num_queue_reqs")
        first, second = names
        idle = f'{first}{{rank="0"}} 0.0\n{first}{{rank="1"}} 0.0\n{second} 0\n'
        self.assertTrue(metrics_zero(idle, names))
        self.assertFalse(metrics_zero(f"{first} 0.0", names))
        self.assertFalse(metrics_zero(idle + f'{first}{{rank="2"}} 1.0', names))
        self.assertFalse(
            metrics_zero(idle.replace(f"{second} 0", f"{second} NaN"), names)
        )

    def test_eval_rows_count_score_and_uniqueness(self):
        with tempfile.TemporaryDirectory() as root:
            summary = Path(root) / "reviews/model/gsm8k_main.jsonl"
            summary.parent.mkdir(parents=True)
            rows = [
                {
                    "sample_score": {
                        "sample_id": number,
                        "score": {"status": "success", "value": int(number < 1278)},
                    }
                }
                for number in range(1319)
            ]
            summary.write_text("".join(json.dumps(row) + "\n" for row in rows))
            self.assertEqual(read_eval_reviews(Path(root), 1319, 0.9689, 1319)[1], 1278)
            with self.assertRaises(ValueError):
                read_eval_reviews(Path(root), 1319, 0.96, 1319)
            rows[-1] = rows[0]
            summary.write_text("".join(json.dumps(row) + "\n" for row in rows))
            with self.assertRaisesRegex(ValueError, "duplicate"):
                read_eval_reviews(Path(root), 1319, 0.9689, 1319)

    def test_report_publishes_failure_when_worker_outputs_are_unreadable(self):
        with tempfile.TemporaryDirectory() as temp:
            destination = Path(temp) / "public.json"
            for outcome in ("failure", "success"):
                with (
                    self.subTest(outcome=outcome),
                    patch.dict(
                        os.environ,
                        {
                            "PPU_CI_ARTIFACT_DIR": temp,
                            "RECIPE_OUTCOME": outcome,
                            "TIER": "fast_sanity",
                            "MODEL_KEY": "glm-5.3",
                            "PPU_CI_SOURCE_SHA": "a" * 40,
                        },
                    ),
                    patch.object(sys, "argv", ["recipe_report", str(destination)]),
                    patch("recipe_report.retain", side_effect=PermissionError),
                    patch.object(Path, "is_file", side_effect=PermissionError),
                ):
                    self.assertEqual(report_recipe(), 1)
                    result = json.loads(destination.read_text())
                    self.assertEqual(result["outcome"], "fail")
                    self.assertEqual(result["failure_phase"], "private_retention")
                    self.assertFalse(result["private_retention"])
                validate(result)

    def test_fast_evidence_accepts_direct_full_and_previous_fallback(self):
        result = fast_result()
        validate(result)
        validate({**result, "fallback_reason": "server_exit"})
        validate({**result, "layer_override": 2})
        with self.assertRaisesRegex(ValueError, "retained a layer override"):
            validate({**result, "layer_override": 2, "fallback_reason": "server_exit"})

    def test_pass_requires_complete_nightly_evidence(self):
        result = fast_result()
        result["tier"] = "model_sanity"
        result.pop("layer_override")
        result.update(
            eval_s=16,
            bench_s=1,
            gsm8k_count=1319,
            gsm8k_correct=1278,
            gsm8k_score=0.9689,
            golden_score=0.9689,
            accuracy_within_band=True,
            baseline_established=True,
            kv_gauge_zero_verified=True,
            c1_passed=True,
            c16_passed=True,
            cache_mode="sanity_throughput_guard",
        )
        validate(result)
        for key in ("baseline_established", "kv_gauge_zero_verified", "c16_passed"):
            with self.subTest(key=key):
                with self.assertRaises(ValueError):
                    validate({**result, key: False})

    def test_public_positive_control(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            artifact = root / "artifact.json"
            summary = root / "summary"
            console = io.StringIO()
            publish(fast_result(), artifact, summary, console)
            self.assertEqual(json.loads(console.getvalue()), fast_result())
            self.assertEqual(artifact.read_text(), console.getvalue())
            self.assertIn(console.getvalue(), summary.read_text())

    def test_three_channels_fail_closed_on_injected_path_and_ip(self):
        simulated = (
            "/" + "nas" + "_aisw/example-secret " + ".".join(("10", "1", "2", "3"))
        )
        for key in (
            "diagnostic",
            "failure_phase",
            "runtime_image",
            "model",
            "source_sha",
        ):
            with self.subTest(key=key), tempfile.TemporaryDirectory() as root:
                root = Path(root)
                candidate, artifact, summary = (
                    root / name
                    for name in ("candidate.json", "artifact.json", "summary")
                )
                candidate.write_text(
                    json.dumps({**fast_result(), "outcome": "fail", key: simulated})
                )
                process = subprocess.run(
                    [
                        sys.executable,
                        "-B",
                        str(REPO_ROOT / "scripts/ci/ppu/recipe_publish.py"),
                        str(candidate),
                        str(artifact),
                        str(summary),
                    ],
                    capture_output=True,
                    text=True,
                    env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
                )
                self.assertEqual(process.returncode, 1)
                self.assertEqual(process.stdout, "")
                for secret in simulated.split():
                    self.assertNotIn(secret, process.stderr)
                self.assertFalse(artifact.exists())
                self.assertFalse(summary.exists())

    def test_single_device_evidence_excludes_private_diagnostics(self):
        injected = (
            "/" + "nas" + "_aisw/example-secret " + ".".join(("10", "1", "2", "3"))
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            metrics = root / "suite-metrics.jsonl"
            metrics.write_text(
                json.dumps(
                    {
                        "kind": "file",
                        "test_file": "test_basic_sanity_dflash.py",
                        "status": "fail",
                        "duration": 230.2,
                        "error": injected,
                    }
                )
                + "\n"
            )
            result = legacy_result(
                {
                    "PPU_CI_SOURCE_SHA": "a" * 40,
                    "PPU_CI_BOARD": "ZW-M890P",
                    "PPU_LEGACY_RETAINED": "true",
                    "RECIPE_OUTCOME": "failure",
                },
                root,
            )
            self.assertEqual(
                result["cases"],
                {
                    "dflash": {"status": "fail", "duration_s": 230.2},
                    "eagle3": {"status": "not_run", "duration_s": None},
                },
            )
            with self.assertRaises(ValueError):
                validate({**result, "outcome": "pass"})
            console = io.StringIO()
            artifact, summary = root / "artifact.json", root / "summary"
            publish(result, artifact, summary, console)
            self.assertEqual(artifact.read_text(), console.getvalue())
            self.assertIn(console.getvalue(), summary.read_text())
            for output in (
                artifact.read_text(),
                summary.read_text(),
                console.getvalue(),
            ):
                for secret in injected.split():
                    self.assertNotIn(secret, output)
            with self.assertRaises(ValueError):
                publish(
                    {**result, "board": injected},
                    root / "rejected.json",
                    summary,
                    console,
                )
            self.assertFalse((root / "rejected.json").exists())
            self.assertEqual(artifact.read_text(), console.getvalue())


class ClusterConfigBootstrapTest(unittest.TestCase):
    def test_active_runs_keep_their_pinned_private_config(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            key = "PPU_CI_GLM53_MODEL_PATH"
            old_settings = {key: "/old-fixture"}
            new_settings = {key: "/new-fixture"}
            original = root / "config.json"
            original.write_text(json.dumps({"settings": old_settings}))
            original.chmod(0o600)
            old_digest = sha256(original)

            staged = root / "staged.json"
            staged.write_text(json.dumps({"settings": new_settings}))
            staged.chmod(0o600)
            new_digest = sha256(staged)
            versioned = staged.rename(root / f"config.{new_digest}.json")

            self.assertEqual(load_settings(root, old_digest), old_settings)
            self.assertEqual(load_settings(root, new_digest), new_settings)
            versioned.write_text(original.read_text())
            with self.assertRaisesRegex(ValueError, "configuration digest mismatch"):
                load_settings(root, new_digest)
            self.assertEqual(load_settings(root, old_digest), old_settings)

    def test_prior_cluster_diagnostics_produce_fixed_codes(self):
        value = "ImagePullBackOff Permission denied " + "/" + "nas" + "_aisw/example"
        self.assertEqual(diagnostic_codes(value), ["image_pull", "permission_denied"])

    def test_pinned_config_bootstrap_takes_precedence_over_inherited_root(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            scripts = root / "scripts/ci/ppu"
            scripts.mkdir(parents=True)
            launcher = scripts / "run_recipe_cluster.sh"
            launcher.write_bytes(
                (REPO_ROOT / "scripts/ci/ppu/run_recipe_cluster.sh").read_bytes()
            )
            launcher.chmod(0o755)
            (scripts / "recipe_cluster_config.py").write_text("raise SystemExit(29)\n")
            process = subprocess.run(
                ["bash", str(launcher)],
                cwd=root,
                env={
                    **os.environ,
                    "PATH": os.pathsep.join(
                        (str(Path(sys.executable).parent), os.environ["PATH"])
                    ),
                    "GITHUB_OUTPUT": str(root / "output"),
                    "TIER": "fast_sanity",
                    "PPU_CI_PRIVATE_RESULTS_ROOT": str(root / "inherited"),
                    "PPU_CI_K8S_CONFIG_SHA256": "a" * 64,
                    "PPU_CI_K8S_LOADED_CONFIG_SHA256": "",
                },
                capture_output=True,
                timeout=10,
            )
            self.assertEqual(process.returncode, 29)

    def test_cluster_config_resolves_retention_root_and_decouples_scratch(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            workspace = root / "workspace"
            runner_temp = root / "runner-temp"
            staging_mount = root / "stage-mount"
            tools = root / "bin"
            backend = workspace / ".ppu-infra/cluster-run"
            scripts = workspace / "scripts/ci/ppu"
            config_dir = staging_mount / CONFIG_NAME
            retained = config_dir / "output/retained"
            env_archive = root / "env-archive"
            cfg_archive = root / "cfg-archive"
            for folder in (
                workspace,
                runner_temp,
                backend,
                tools,
                config_dir,
                retained,
                env_archive,
                cfg_archive,
            ):
                folder.mkdir(parents=True, exist_ok=True)
            config_dir.chmod(0o700)
            retained.chmod(0o700)
            env_archive.chmod(0o755)
            cfg_archive.chmod(0o755)
            shutil.copytree(REPO_ROOT / "scripts/ci/ppu", scripts)
            shutil.copytree(DEFAULT_POLICY_ROOT, workspace / "test/ppu/policy")
            (backend / "action.yml").write_text(
                f'STAGE_TARBALL="{staging_mount}/${{GITHUB_RUN_ID}}-bundle.tar.gz"\n',
                encoding="utf-8",
            )
            (tools / "git").write_text(
                f"#!/bin/bash\necho {BACKEND_SHA}\n", encoding="utf-8"
            )
            (tools / "git").chmod(0o700)
            captured_path = root / "captured-env.json"
            (scripts / "run_recipe_cluster.sh").write_text(
                "#!/usr/bin/env bash\n"
                f"{sys.executable} -c 'import json, os, sys; "
                'open(sys.argv[1], "w").write(json.dumps({k: os.environ.get(k) for k in '
                '("PPU_CI_K8S_HOST_SCRATCH_ROOT", "PPU_CI_PRIVATE_RESULTS_ROOT", '
                '"PPU_CI_K8S_PRIVATE_WORKER_ROOT", "PPU_CI_K8S_LOADED_CONFIG_SHA256")}))\' '
                f'"{captured_path}"\n',
                encoding="utf-8",
            )
            (scripts / "run_recipe_cluster.sh").chmod(0o700)

            def write_config(settings):
                cfg = config_dir / "config.json"
                cfg.write_text(json.dumps({"settings": settings}), encoding="utf-8")
                cfg.chmod(0o600)
                return sha256(cfg)

            base_env = {
                **os.environ,
                "PATH": os.pathsep.join(
                    (
                        str(tools),
                        str(Path(sys.executable).parent),
                        os.environ["PATH"],
                    )
                ),
                "GITHUB_WORKSPACE": str(workspace),
                "RUNNER_TEMP": str(runner_temp),
                "GITHUB_RUN_ID": "777",
            }
            base_env.pop("PPU_CI_PRIVATE_RESULTS_ROOT", None)

            # 1. External env overrides config.json and keeps scratch on output/retained.
            digest_with_cfg = write_config(
                {
                    "PPU_CI_K8S_PRIVATE_WORKER_ROOT": "/worker/retained",
                    "PPU_CI_PRIVATE_RESULTS_ROOT": str(cfg_archive),
                }
            )
            env_case = {
                **base_env,
                "PPU_CI_K8S_CONFIG_SHA256": digest_with_cfg,
                "PPU_CI_PRIVATE_RESULTS_ROOT": str(env_archive),
            }
            check_env = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(scripts / "recipe_cluster_config.py"),
                    "--check",
                ],
                cwd=workspace,
                env=env_case,
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertEqual(
                check_env.returncode, 0, check_env.stdout + check_env.stderr
            )
            self.assertIn(
                "PPU cluster private configuration verified", check_env.stdout
            )
            status_line = [
                json.loads(line)["private_retention_check"]
                for line in check_env.stdout.splitlines()
                if line.startswith("{")
            ][0]
            self.assertEqual(
                status_line,
                {
                    "external_retention_root": True,
                    "retention_root_valid": True,
                    "retention_source": "env",
                    "retention_writable": True,
                },
            )
            for secret in (str(env_archive), str(cfg_archive), str(staging_mount)):
                self.assertNotIn(secret, check_env.stdout + check_env.stderr)
            probe_dir = env_archive / "sglang/logs/sglang-for-sail"
            self.assertTrue(probe_dir.is_dir())
            self.assertEqual(list(probe_dir.glob(".probe-*")), [])

            exec_env = subprocess.run(
                [sys.executable, "-B", str(scripts / "recipe_cluster_config.py")],
                cwd=workspace,
                env=env_case,
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertEqual(exec_env.returncode, 0, exec_env.stdout + exec_env.stderr)
            captured = json.loads(captured_path.read_text(encoding="utf-8"))
            self.assertEqual(captured["PPU_CI_K8S_HOST_SCRATCH_ROOT"], str(retained))
            self.assertEqual(captured["PPU_CI_PRIVATE_RESULTS_ROOT"], str(env_archive))
            self.assertEqual(
                captured["PPU_CI_K8S_PRIVATE_WORKER_ROOT"], "/worker/retained"
            )

            # 2. Config value is used when env is unset or empty.
            cfg_case = {
                **base_env,
                "PPU_CI_K8S_CONFIG_SHA256": digest_with_cfg,
                "PPU_CI_PRIVATE_RESULTS_ROOT": "",
            }
            check_cfg = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(scripts / "recipe_cluster_config.py"),
                    "--check",
                ],
                cwd=workspace,
                env=cfg_case,
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertEqual(
                check_cfg.returncode, 0, check_cfg.stdout + check_cfg.stderr
            )
            cfg_status = [
                json.loads(line)["private_retention_check"]
                for line in check_cfg.stdout.splitlines()
                if line.startswith("{")
            ][0]
            self.assertEqual(cfg_status["retention_source"], "config")
            self.assertTrue(cfg_status["external_retention_root"])
            self.assertNotIn(str(cfg_archive), check_cfg.stdout + check_cfg.stderr)

            exec_cfg = subprocess.run(
                [sys.executable, "-B", str(scripts / "recipe_cluster_config.py")],
                cwd=workspace,
                env=cfg_case,
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertEqual(exec_cfg.returncode, 0, exec_cfg.stdout + exec_cfg.stderr)
            captured = json.loads(captured_path.read_text(encoding="utf-8"))
            self.assertEqual(captured["PPU_CI_K8S_HOST_SCRATCH_ROOT"], str(retained))
            self.assertEqual(captured["PPU_CI_PRIVATE_RESULTS_ROOT"], str(cfg_archive))

            # 3. Fallback to output/retained when neither env nor config sets it.
            digest_fallback = write_config(
                {"PPU_CI_K8S_PRIVATE_WORKER_ROOT": "/worker/retained"}
            )
            fallback_case = {
                **base_env,
                "PPU_CI_K8S_CONFIG_SHA256": digest_fallback,
            }
            check_fallback = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(scripts / "recipe_cluster_config.py"),
                    "--check",
                ],
                cwd=workspace,
                env=fallback_case,
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertEqual(
                check_fallback.returncode,
                0,
                check_fallback.stdout + check_fallback.stderr,
            )
            fb_status = [
                json.loads(line)["private_retention_check"]
                for line in check_fallback.stdout.splitlines()
                if line.startswith("{")
            ][0]
            self.assertEqual(
                fb_status,
                {
                    "external_retention_root": False,
                    "retention_root_valid": True,
                    "retention_source": "fallback",
                    "retention_writable": True,
                },
            )
            self.assertNotIn(
                str(retained), check_fallback.stdout + check_fallback.stderr
            )

            exec_fallback = subprocess.run(
                [sys.executable, "-B", str(scripts / "recipe_cluster_config.py")],
                cwd=workspace,
                env=fallback_case,
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertEqual(
                exec_fallback.returncode, 0, exec_fallback.stdout + exec_fallback.stderr
            )
            captured = json.loads(captured_path.read_text(encoding="utf-8"))
            self.assertEqual(captured["PPU_CI_K8S_HOST_SCRATCH_ROOT"], str(retained))
            self.assertEqual(captured["PPU_CI_PRIVATE_RESULTS_ROOT"], str(retained))

            # 4. Invalid external roots fail closed without leaking paths.
            bad_symlink = root / "bad-link"
            bad_symlink.symlink_to(env_archive)
            bad_mode = root / "bad-mode"
            bad_mode.mkdir()
            bad_mode.chmod(0o777)
            bad_ephemeral = runner_temp / "nested"
            bad_ephemeral.mkdir(mode=0o700)
            for bad_root in (bad_symlink, bad_mode, bad_ephemeral):
                with self.subTest(bad_root=bad_root.name):
                    bad_proc = subprocess.run(
                        [
                            sys.executable,
                            "-B",
                            str(scripts / "recipe_cluster_config.py"),
                            "--check",
                        ],
                        cwd=workspace,
                        env={
                            **fallback_case,
                            "PPU_CI_PRIVATE_RESULTS_ROOT": str(bad_root),
                        },
                        capture_output=True,
                        text=True,
                        timeout=10,
                    )
                    self.assertEqual(bad_proc.returncode, 2)
                    self.assertNotIn(str(bad_root), bad_proc.stdout + bad_proc.stderr)
                    self.assertNotIn(str(root), bad_proc.stdout + bad_proc.stderr)
                    bad_status = [
                        json.loads(line)["private_retention_check"]
                        for line in bad_proc.stdout.splitlines()
                        if line.startswith("{")
                    ][0]
                    self.assertTrue(bad_status["external_retention_root"])
                    self.assertFalse(bad_status["retention_root_valid"])
                    self.assertFalse(bad_status["retention_writable"])

            # 5. Normal Recipe exec path fails fast on unwritable external archive,
            #    while legacy tier bypasses archive probing.
            ro_archive = root / "ro-archive"
            ro_base = ro_archive / "sglang/logs/sglang-for-sail"
            ro_base.mkdir(parents=True)
            ro_archive.chmod(0o755)
            (ro_archive / "sglang").chmod(0o755)
            (ro_archive / "sglang/logs").chmod(0o755)
            ro_base.chmod(0o500)
            try:
                for tier in ("fast_sanity", "model_sanity"):
                    with self.subTest(fail_fast_tier=tier):
                        if captured_path.exists():
                            captured_path.unlink()
                        blocked = subprocess.run(
                            [
                                sys.executable,
                                "-B",
                                str(scripts / "recipe_cluster_config.py"),
                            ],
                            cwd=workspace,
                            env={
                                **fallback_case,
                                "TIER": tier,
                                "PPU_CI_PRIVATE_RESULTS_ROOT": str(ro_archive),
                            },
                            capture_output=True,
                            text=True,
                            timeout=10,
                        )
                        self.assertEqual(blocked.returncode, 2)
                        self.assertFalse(captured_path.exists())
                        self.assertNotIn(
                            str(ro_archive), blocked.stdout + blocked.stderr
                        )
                        blocked_status = [
                            json.loads(line)["private_retention_check"]
                            for line in blocked.stdout.splitlines()
                            if line.startswith("{")
                        ][0]
                        self.assertTrue(blocked_status["external_retention_root"])
                        self.assertFalse(blocked_status["retention_writable"])

                if captured_path.exists():
                    captured_path.unlink()
                legacy_exec = subprocess.run(
                    [sys.executable, "-B", str(scripts / "recipe_cluster_config.py")],
                    cwd=workspace,
                    env={
                        **fallback_case,
                        "TIER": "legacy",
                        "PPU_CI_PRIVATE_RESULTS_ROOT": str(ro_archive),
                    },
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
                self.assertEqual(
                    legacy_exec.returncode, 0, legacy_exec.stdout + legacy_exec.stderr
                )
                self.assertTrue(captured_path.exists())
            finally:
                ro_base.chmod(0o700)

            # 6. Pre-migration diagnostics under retained/sglang-for-sail remain
            #    visible via --check when switching to a fresh external archive root.
            fresh_archive = root / "fresh-archive"
            fresh_archive.mkdir(mode=0o755)
            fresh_archive.chmod(0o755)
            (fresh_archive / "sglang/logs/sglang-for-sail/99999-1/results").mkdir(
                parents=True
            )
            old_run = retained / "sglang-for-sail/770-1/fast_sanity/qwen3.8-27b"
            old_run.mkdir(parents=True)
            (old_run / "index.json").write_text("{}", encoding="utf-8")
            (old_run / "launcher.log").write_text(
                "ImagePullBackOff failed to pull image\n", encoding="utf-8"
            )
            migrated_check = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(scripts / "recipe_cluster_config.py"),
                    "--check",
                ],
                cwd=workspace,
                env={
                    **fallback_case,
                    "PPU_CI_PRIVATE_RESULTS_ROOT": str(fresh_archive),
                },
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertEqual(
                migrated_check.returncode,
                0,
                migrated_check.stdout + migrated_check.stderr,
            )
            diag_lines = [
                json.loads(line)["prior_cluster_diagnostics"]
                for line in migrated_check.stdout.splitlines()
                if line.startswith('{"prior_cluster_diagnostics"')
            ]
            self.assertEqual(
                diag_lines,
                [
                    [
                        {
                            "codes": ["image_pull"],
                            "model": "qwen3.8-27b",
                            "run_id": 770,
                            "tier": "fast_sanity",
                        }
                    ]
                ],
            )
            self.assertNotIn(
                str(fresh_archive), migrated_check.stdout + migrated_check.stderr
            )
            self.assertNotIn(
                str(retained), migrated_check.stdout + migrated_check.stderr
            )

    def test_same_parent_run_retains_both_source_versions(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            archive = root / "archive"
            archive.mkdir(mode=0o700)
            source = root / "scratch"
            (source / "results").mkdir(parents=True)
            (source / "results/summary.json").write_text('{"outcome": "pass"}')
            (source / "launcher.log").write_text("ok\n")
            (source / "provenance.json").write_text(
                json.dumps(
                    {
                        "runtime_image": fast_result()["runtime_image"],
                        "recipe_tree_sha256": "c" * 64,
                    }
                )
            )
            env = {
                "TIER": "model_sanity",
                "MODEL_KEY": "glm-5.3-flash",
                "GITHUB_RUN_ID": "12345",
                "GITHUB_RUN_ATTEMPT": "1",
                "PPU_CI_PRIVATE_RESULTS_ROOT": str(archive),
                "RUNNER_TEMP": str(root / "runner-temp"),
                "GITHUB_WORKSPACE": str(root / "workspace"),
                "PPU_CI_ARTIFACT_DIR": str(source),
                "RECIPE_OUTCOME": "success",
            }
            for attempt, use_report in (("1", False), ("2", True)):
                run = archive / "sglang/logs/sglang-for-sail" / f"12345-{attempt}"
                env["GITHUB_RUN_ATTEMPT"] = attempt
                for checkout_sha in ("a" * 40, "b" * 40):
                    env["PPU_CI_SOURCE_SHA"] = checkout_sha
                    with self.subTest(attempt=attempt, sha=checkout_sha):
                        if use_report:
                            report = root / f"report-{checkout_sha[:12]}.json"
                            with (
                                patch.dict(os.environ, env),
                                patch.object(
                                    sys, "argv", ["recipe_report", str(report)]
                                ),
                            ):
                                self.assertEqual(report_recipe(), 0)
                            result = json.loads(report.read_text())
                            self.assertEqual(result["outcome"], "pass")
                            self.assertIs(result["private_retention"], True)
                            self.assertEqual(result["source_sha"], checkout_sha)
                        else:
                            retain(env)
                        scope = run / checkout_sha[:12]
                        tier = scope / env["TIER"]
                        dest = tier / env["MODEL_KEY"]
                        index_path = dest / "index.json"
                        self.assertEqual(
                            json.loads(index_path.read_text()),
                            {
                                "checkout_sha": checkout_sha,
                                "run_id": env["GITHUB_RUN_ID"],
                                "attempt": attempt,
                                "tier": env["TIER"],
                                "model_key": env["MODEL_KEY"],
                                "files": {
                                    name: sha256(dest / name)
                                    for name in (
                                        "launcher.log",
                                        "summary.json",
                                        "provenance.json",
                                    )
                                },
                            },
                        )
                        for directory in (run, scope, tier, dest):
                            self.assertEqual(
                                stat.S_IMODE(directory.lstat().st_mode), 0o700
                            )
                        self.assertEqual(
                            stat.S_IMODE(index_path.lstat().st_mode), 0o600
                        )
                        with self.assertRaisesRegex(
                            FileExistsError, "retention destination already exists"
                        ):
                            retain(env)

    def test_recent_failures_combines_source_scopes_and_legacy_layout(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            run = root / "sglang/logs/sglang-for-sail/12345-2"
            for scope, log in (
                ("a" * 12, "ImagePullBackOff"),
                ("b" * 12, "ImagePullBackOff\nInsufficient cpu"),
                ("", "permission denied"),
            ):
                model = run / scope / "model_sanity/glm-5.3-flash"
                model.mkdir(parents=True)
                (model / "index.json").write_text("{}")
                (model / "launcher.log").write_text(log)

            self.assertEqual(
                recent_failures(root, 12346),
                [
                    {
                        "run_id": 12345,
                        "tier": "model_sanity",
                        "model": "glm-5.3-flash",
                        "codes": ["capacity_cpu", "image_pull", "permission_denied"],
                    }
                ],
            )

    def test_retain_accepts_0755_prefix_dirs_and_rejects_bad_run_dir_or_symlink(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            archive = root / "archive"
            workspace = root / "workspace"
            runner_temp = root / "runner-temp"
            source_dir = root / "scratch"
            for folder in (archive, workspace, runner_temp, source_dir / "results"):
                folder.mkdir(parents=True, exist_ok=True)
            archive.chmod(0o755)
            (archive / "sglang").mkdir(mode=0o755)
            (archive / "sglang").chmod(0o755)
            (archive / "sglang/logs").mkdir(mode=0o755)
            (archive / "sglang/logs").chmod(0o755)
            (source_dir / "launcher.log").write_text("ok\n", encoding="utf-8")
            (source_dir / "results/summary.json").write_text("{}", encoding="utf-8")
            (source_dir / "provenance.json").write_text("{}", encoding="utf-8")

            env = {
                "PPU_CI_SOURCE_SHA": "a" * 40,
                "TIER": "fast_sanity",
                "MODEL_KEY": "qwen3.8-27b",
                "GITHUB_RUN_ID": "12345",
                "GITHUB_RUN_ATTEMPT": "2",
                "PPU_CI_PRIVATE_RESULTS_ROOT": str(archive),
                "RUNNER_TEMP": str(runner_temp),
                "GITHUB_WORKSPACE": str(workspace),
                "PPU_CI_ARTIFACT_DIR": str(source_dir),
                "RECIPE_OUTCOME": "success",
            }
            retain(env)

            dest = (
                archive
                / "sglang/logs/sglang-for-sail/12345-2/aaaaaaaaaaaa/fast_sanity/qwen3.8-27b"
            )
            self.assertTrue((dest / "index.json").is_file())
            self.assertTrue((dest / "launcher.log").is_file())
            self.assertEqual(
                stat.S_IMODE((archive / "sglang/logs").lstat().st_mode), 0o755
            )
            self.assertEqual(
                stat.S_IMODE(
                    (archive / "sglang/logs/sglang-for-sail/12345-2").lstat().st_mode
                ),
                0o700,
            )
            self.assertEqual(
                stat.S_IMODE(
                    (
                        archive
                        / "sglang/logs/sglang-for-sail/12345-2/aaaaaaaaaaaa/fast_sanity"
                    )
                    .lstat()
                    .st_mode
                ),
                0o700,
            )

            # Single-run directory must remain strict 0o700.
            bad_run = archive / "sglang/logs/sglang-for-sail/12346-1"
            bad_run.mkdir(mode=0o755)
            bad_run.chmod(0o755)
            with self.assertRaisesRegex(
                ValueError, "unexpected retention directory type or mode"
            ):
                retain({**env, "GITHUB_RUN_ID": "12346", "GITHUB_RUN_ATTEMPT": "1"})

            bad_scope = archive / "sglang/logs/sglang-for-sail/12345-2" / ("b" * 12)
            bad_scope.mkdir(mode=0o755)
            bad_scope.chmod(0o755)
            bad_scope_env = {**env, "PPU_CI_SOURCE_SHA": "b" * 40}
            with self.assertRaisesRegex(
                ValueError, "unexpected retention directory type or mode"
            ):
                retain(bad_scope_env)
            bad_scope.rmdir()
            bad_scope.symlink_to(bad_scope.with_name("a" * 12))
            with self.assertRaisesRegex(
                ValueError, "unexpected retention directory type or mode"
            ):
                retain(bad_scope_env)

            # Symlink prefix component must be rejected.
            sym_archive = root / "sym-archive"
            sym_archive.mkdir(mode=0o755)
            sym_archive.chmod(0o755)
            (sym_archive / "sglang").symlink_to(archive / "sglang")
            with self.assertRaisesRegex(
                ValueError, "unexpected retention directory type or mode"
            ):
                retain({**env, "PPU_CI_PRIVATE_RESULTS_ROOT": str(sym_archive)})

            # Effective archive base overlapping workspace must be rejected, and
            # missing RUNNER_TEMP must raise ValueError instead of KeyError.
            overlap_ws = archive / "sglang"
            with self.assertRaisesRegex(ValueError, "must not be job-local"):
                retain({**env, "GITHUB_WORKSPACE": str(overlap_ws)})
            missing_temp_env = {k: v for k, v in env.items() if k != "RUNNER_TEMP"}
            with self.assertRaisesRegex(ValueError, "missing runner workspace path"):
                retain(missing_temp_env)


@unittest.skipUnless(
    all(shutil.which(tool) for tool in ("jq", "sha256sum")),
    "runner tools are required",
)
class ClusterTransportTest(unittest.TestCase):
    def test_scheduler_streams_stay_private(self):
        injected = "/" + "nas" + "_aisw/fixture " + ".".join(("10", "4", "5", "6"))
        for model, width, tampered in (
            ("glm-5.3", 8, False),
            ("glm-5.3-tp4", 4, False),
            ("deepseek-v4-flash", 8, False),
            ("deepseek-v4-flash-tp8", 8, False),
            ("deepseek-v4.1-flash", 8, False),
            ("qwen3.8-27b", 2, False),
            ("qwen3.8-flash-next-tp4", 4, False),
            ("glm-5.3", 8, True),
        ):
            with (
                self.subTest(model=model, tampered=tampered),
                tempfile.TemporaryDirectory() as temp,
            ):
                result = dict(fast_result(), model=model)
                root = Path(temp)
                workspace = root / "checkout"
                staging = root / "staging"
                retained = root / "retained"
                tools = root / "bin"
                backend = workspace / ".ppu-infra/cluster-run/scripts"
                payloads = workspace / "wheels"
                for folder in (staging, retained, tools, backend, payloads):
                    folder.mkdir(parents=True)
                scripts = workspace / "scripts/ci/ppu"
                shutil.copytree(REPO_ROOT / "scripts/ci/ppu", scripts)
                shutil.copytree(DEFAULT_POLICY_ROOT, workspace / "test/ppu/policy")
                (scripts / "recipe_bundle.py").write_text("# Verified separately\n")
                (payloads / "recipe-manifest.json").write_text(
                    json.dumps({"recipe_tree_sha256": result["recipe_tree_sha256"]})
                )
                summary = {
                    "outcome": "pass",
                    "parser_checked": True,
                    "sse_verified": True,
                    "cold_start_s": 3.0,
                    "queue_s": 0,
                    "layer_override": None,
                    "config_digest": result["config_digest"],
                }
                if tampered:
                    summary["diagnostic"] = injected
                (workspace / "fixture.json").write_text(json.dumps(summary))
                (tools / "git").write_text(
                    '#!/bin/bash\ncase "$1" in -C) echo 96e25147971f5d2a04d828f8ad508cae38a4fa8a;; '
                    f"*) echo {result['source_sha']};; esac\n"
                )
                kube_content = json.dumps(
                    {
                        "status": {
                            "containerStatuses": [
                                {
                                    "name": "worker",
                                    "imageID": "docker-pullable://registry.internal/team/sglang"
                                    + result["runtime_image"],
                                }
                            ]
                        }
                    }
                )
                (tools / "kubectl").write_text(
                    f"#!/bin/bash\nif [[ \"$*\" == *'get pod '* ]]; then echo '{kube_content}'; fi\n"
                )
                (tools / "timeout").write_text('#!/bin/bash\nshift\nexec "$@"\n')
                for tool in tools.iterdir():
                    tool.chmod(0o700)
                (backend / "submit.sh").write_text(
                    f'test "$INPUT_NNODES/$INPUT_NPROC_PER_NODE/$INPUT_NODE_SELECTOR" = "0/{width}/board-type=ZW-M890P" || exit 1\n'
                    'test -f "$SOURCE_STAGE_DIR" || exit 1\n'
                    'jq -e --arg cache "$PPU_CI_HF_CACHE_ROOT" --arg model "$MODEL_KEY" '
                    '--arg width "$INPUT_NPROC_PER_NODE" --arg revision "$EXPECTED_REVISION" '
                    "'.PPU_CI_HF_CACHE_ROOT == $cache and .MODEL_KEY == $model and "
                    '.RECIPE_PPU_COUNT == $width and (.PPU_CI_HF_MODEL_REVISION // "") == $revision\' '
                    '<<< "$USER_ENV_JSON" >/dev/null || exit 1\n'
                    'printf "%s\\n" "$INJECTED_FIXTURE"\n'
                    'printf "job_status=scheduled\\nstart_time=1\\ndeadline=2\\nqueue_duration_seconds=7\\n" >> "$GITHUB_OUTPUT"\n'
                )
                (backend / "monitor.sh").write_text(
                    'printf "%s\\n" "$INJECTED_FIXTURE" >> "$GITHUB_STEP_SUMMARY"\n'
                    'mkdir -p "$PPU_CI_WORKER_ARTIFACT_DIR/results"\n'
                    'cp fixture.json "$PPU_CI_WORKER_ARTIFACT_DIR/results/summary.json"\n'
                    'echo job_status=succeeded >> "$GITHUB_OUTPUT"\n'
                )
                (backend / "cleanup.sh").write_text(
                    'printf "%s\\n" "$INJECTED_FIXTURE"\n'
                    'unlink "$SOURCE_STAGE_DIR"\n'
                    'rmdir "$(dirname "$SOURCE_STAGE_DIR")"\n'
                )
                export_env = {
                    **os.environ,
                    "PATH": os.pathsep.join(
                        (
                            str(tools),
                            str(Path(sys.executable).parent),
                            os.environ["PATH"],
                        )
                    ),
                    "TIER": "fast_sanity",
                    "MODEL_KEY": model,
                    "RECIPE_PPU_COUNT": str(width),
                    "GITHUB_OUTPUT": str(root / "gha-output"),
                    "PPU_PUBLIC_SUMMARY": str(root / "gha-summary"),
                    "GITHUB_WORKSPACE": str(workspace),
                    "RUNNER_TEMP": str(root / "runner-temp"),
                    "GITHUB_RUN_ID": "12",
                    "GITHUB_RUN_ATTEMPT": "1",
                    "PPU_CI_K8S_CONFIG_SHA256": "",
                    "PPU_CI_K8S_LOADED_CONFIG_SHA256": "",
                    "PPU_CI_PRIVATE_RESULTS_ROOT": str(retained),
                    "PPU_CI_K8S_PRIVATE_WORKER_ROOT": str(retained),
                    "PPU_CI_K8S_STAGE_ROOT": str(staging),
                    "PPU_CI_SOURCE_SHA": result["source_sha"],
                    "PPU_CI_JIT_ROOT": str(root / "jit"),
                    "PPU_CI_HF_CACHE_ROOT": str(root / "cache"),
                    "PPU_CI_GLM53_MODEL_REVISION": "c" * 40,
                    "PPU_CI_DSV4_FLASH_MODEL_REVISION": "d" * 40,
                    "EXPECTED_REVISION": {
                        "glm-5.3": "c" * 40,
                        "glm-5.3-tp4": "c" * 40,
                        "deepseek-v4-flash": "d" * 40,
                        "deepseek-v4-flash-tp8": "d" * 40,
                    }.get(model, ""),
                    "PPU_CI_K8S_RUNTIME_DIGEST": "registry.internal/team/sglang"
                    + result["runtime_image"],
                    "INJECTED_FIXTURE": injected,
                }
                process = subprocess.run(
                    ["bash", str(scripts / "run_recipe_cluster.sh")],
                    cwd=workspace,
                    env=export_env,
                    capture_output=True,
                    text=True,
                    timeout=20,
                )
                artifact = workspace / "ppu-public/recipe.json"
                job_summary = root / "gha-summary"
                self.assertEqual(
                    process.returncode, int(tampered), process.stdout + process.stderr
                )
                self.assertNotIn(injected, process.stdout + process.stderr)
                self.assertEqual(list(staging.iterdir()), [])
                if tampered:
                    self.assertFalse(artifact.exists())
                    self.assertFalse(job_summary.exists())
                    self.assertFalse((root / "gha-output").exists())
                else:
                    public_record = json.loads(artifact.read_text())
                    self.assertEqual(public_record, {**result, "queue_s": 7})
                    self.assertIn(artifact.read_text(), job_summary.read_text())
                    self.assertIn(artifact.read_text(), process.stdout)
                    self.assertFalse((root / "gha-output").exists())
                    self.assertNotIn(
                        injected, artifact.read_text() + job_summary.read_text()
                    )
                    self.assertNotIn(
                        "registry.internal",
                        artifact.read_text()
                        + job_summary.read_text()
                        + process.stdout
                        + process.stderr,
                    )
                (original_log,) = retained.glob("cluster.*/launcher.log")
                self.assertIn(injected, original_log.read_text())
                if not tampered:
                    archived_index = (
                        retained
                        / "sglang/logs/sglang-for-sail/12-1/aaaaaaaaaaaa/fast_sanity"
                        / model
                        / "index.json"
                    )
                    self.assertTrue(archived_index.is_file())

    def test_cluster_transport_separates_scratch_from_external_archive_root(self):
        with tempfile.TemporaryDirectory() as temp:
            result = dict(fast_result(), model="qwen3.8-27b")
            root = Path(temp).resolve()
            workspace = root / "checkout"
            staging = root / "staging"
            scratch = root / "scratch"
            archive = root / "external-archive"
            tools = root / "bin"
            backend = workspace / ".ppu-infra/cluster-run/scripts"
            payloads = workspace / "wheels"
            for folder in (staging, scratch, archive, tools, backend, payloads):
                folder.mkdir(parents=True)
            scratch.chmod(0o700)
            archive.chmod(0o755)
            (archive / "sglang").mkdir(mode=0o755)
            (archive / "sglang").chmod(0o755)
            (archive / "sglang/logs").mkdir(mode=0o755)
            (archive / "sglang/logs").chmod(0o755)
            scripts = workspace / "scripts/ci/ppu"
            shutil.copytree(REPO_ROOT / "scripts/ci/ppu", scripts)
            shutil.copytree(DEFAULT_POLICY_ROOT, workspace / "test/ppu/policy")
            (scripts / "recipe_bundle.py").write_text("# Verified separately\n")
            (payloads / "recipe-manifest.json").write_text(
                json.dumps({"recipe_tree_sha256": result["recipe_tree_sha256"]})
            )
            summary = {
                "outcome": "pass",
                "parser_checked": True,
                "sse_verified": True,
                "cold_start_s": 3.0,
                "queue_s": 0,
                "layer_override": None,
                "config_digest": result["config_digest"],
            }
            (workspace / "fixture.json").write_text(json.dumps(summary))
            (tools / "git").write_text(
                f'#!/bin/bash\ncase "$1" in -C) echo {BACKEND_SHA};; '
                f"*) echo {result['source_sha']};; esac\n"
            )
            kube_content = json.dumps(
                {
                    "status": {
                        "containerStatuses": [
                            {
                                "name": "worker",
                                "imageID": "docker-pullable://registry.internal/team/sglang"
                                + result["runtime_image"],
                            }
                        ]
                    }
                }
            )
            (tools / "kubectl").write_text(
                f"#!/bin/bash\nif [[ \"$*\" == *'get pod '* ]]; then echo '{kube_content}'; fi\n"
            )
            (tools / "timeout").write_text('#!/bin/bash\nshift\nexec "$@"\n')
            for tool in tools.iterdir():
                tool.chmod(0o700)
            (backend / "submit.sh").write_text(
                'printf "job_status=scheduled\\nstart_time=1\\ndeadline=2\\nqueue_duration_seconds=3\\n" >> "$GITHUB_OUTPUT"\n'
            )
            (backend / "monitor.sh").write_text(
                'mkdir -p "$PPU_CI_WORKER_ARTIFACT_DIR/results"\n'
                'cp fixture.json "$PPU_CI_WORKER_ARTIFACT_DIR/results/summary.json"\n'
                'echo job_status=succeeded >> "$GITHUB_OUTPUT"\n'
            )
            (backend / "cleanup.sh").write_text(
                'unlink "$SOURCE_STAGE_DIR"\nrmdir "$(dirname "$SOURCE_STAGE_DIR")"\n'
            )
            export_env = {
                **os.environ,
                "PATH": os.pathsep.join(
                    (
                        str(tools),
                        str(Path(sys.executable).parent),
                        os.environ["PATH"],
                    )
                ),
                "TIER": "fast_sanity",
                "MODEL_KEY": "qwen3.8-27b",
                "RECIPE_PPU_COUNT": "2",
                "GITHUB_OUTPUT": str(root / "gha-output"),
                "PPU_PUBLIC_SUMMARY": str(root / "gha-summary"),
                "GITHUB_WORKSPACE": str(workspace),
                "RUNNER_TEMP": str(root / "runner-temp"),
                "GITHUB_RUN_ID": "42",
                "GITHUB_RUN_ATTEMPT": "1",
                "PPU_CI_K8S_CONFIG_SHA256": "",
                "PPU_CI_K8S_LOADED_CONFIG_SHA256": "",
                "PPU_CI_K8S_HOST_SCRATCH_ROOT": str(scratch),
                "PPU_CI_K8S_PRIVATE_WORKER_ROOT": str(scratch),
                "PPU_CI_PRIVATE_RESULTS_ROOT": str(archive),
                "PPU_CI_K8S_STAGE_ROOT": str(staging),
                "PPU_CI_SOURCE_SHA": result["source_sha"],
                "PPU_CI_JIT_ROOT": str(root / "jit"),
                "PPU_CI_HF_CACHE_ROOT": str(root / "cache"),
                "PPU_CI_K8S_RUNTIME_DIGEST": "registry.internal/team/sglang"
                + result["runtime_image"],
            }
            process = subprocess.run(
                ["bash", str(scripts / "run_recipe_cluster.sh")],
                cwd=workspace,
                env=export_env,
                capture_output=True,
                text=True,
                timeout=20,
            )
            self.assertEqual(process.returncode, 0, process.stdout + process.stderr)
            self.assertEqual(len(list(scratch.glob("cluster.*/launcher.log"))), 1)
            self.assertEqual(list(archive.glob("cluster.*")), [])
            archived_dir = (
                archive
                / "sglang/logs/sglang-for-sail/42-1/aaaaaaaaaaaa/fast_sanity/qwen3.8-27b"
            )
            self.assertTrue((archived_dir / "index.json").is_file())
            self.assertTrue((archived_dir / "launcher.log").is_file())
            public_text = (
                (workspace / "ppu-public/recipe.json").read_text()
                + (root / "gha-summary").read_text()
                + process.stdout
                + process.stderr
            )
            self.assertNotIn(str(archive), public_text)
            self.assertNotIn(str(scratch), public_text)

    def test_cluster_diagnostics_classifies_server_logs_and_startup_phases(self):
        import recipe_cluster_diagnostics
        import recipe_diagnostics
        import recipe_runner

        self.assertEqual(recipe_runner.bench_module_name(), "sglang.benchmark.serving")
        for phase in ("server_exit", "readiness_timeout"):
            self.assertIn(phase, recipe_diagnostics.PHASES)
        with tempfile.TemporaryDirectory() as raw_root:
            root = Path(raw_root)
            fast_dir = (
                root
                / "sglang/logs/sglang-for-sail/45014946019-1/fast_sanity/qwen3.8-27b"
            )
            fast_dir.mkdir(parents=True)
            (fast_dir / "index.json").write_text("{}")
            (fast_dir / "sglang_serve_fast_full.log").write_text(
                "ModuleNotFoundError: No module named 'blake3'\n"
            )
            nightly_dir = (
                root / "sglang/logs/sglang-for-sail/45055310116-1/model_sanity/glm-5.3"
            )
            nightly_dir.mkdir(parents=True)
            (nightly_dir / "index.json").write_text("{}")
            (nightly_dir / "bench-warmup-1.log").write_text(
                "/usr/bin/python3: No module named sglang.bench_serving\n"
            )
            (nightly_dir / "sglang_serve_model_sanity.log").write_text(
                "server_args={'moe_a2a_backend': 'deepep', 'watchdog_timeout': 3600.0}\n"
                "ModuleNotFoundError: No module named 'triton_kernels'\n"
            )
            records = recipe_cluster_diagnostics.recent_failures(root, 45055310117)
            self.assertEqual(
                records,
                [
                    {
                        "run_id": 45055310116,
                        "tier": "model_sanity",
                        "model": "glm-5.3",
                        "codes": ["missing_triton_kernels", "python_import"],
                    }
                ],
            )

        with tempfile.TemporaryDirectory() as legacy_root:
            root = Path(legacy_root)
            (root / "sglang/logs/sglang-for-sail").mkdir(parents=True)
            legacy_dir = root / "sglang-for-sail/45014946019-1/fast_sanity/qwen3.8-27b"
            legacy_dir.mkdir(parents=True)
            (legacy_dir / "index.json").write_text("{}")
            (legacy_dir / "launcher.log").write_text(
                "ImagePullBackOff failed to pull image\n"
            )
            records = recipe_cluster_diagnostics.recent_failures(root, 45055310117)
            self.assertEqual(
                records,
                [
                    {
                        "run_id": 45014946019,
                        "tier": "fast_sanity",
                        "model": "qwen3.8-27b",
                        "codes": ["image_pull"],
                    }
                ],
            )

        for layout in ("sglang/logs/sglang-for-sail", "sglang-for-sail"):
            for link_level in ("tier", "model", "index", "log"):
                with (
                    self.subTest(layout=layout, link_level=link_level),
                    tempfile.TemporaryDirectory() as outer_tmp,
                ):
                    outer = Path(outer_tmp)
                    root = outer / "archive"
                    outside = outer / "outside"
                    outside_model = outside / "qwen3.8-27b"
                    outside_model.mkdir(parents=True)
                    (outside_model / "index.json").write_text("{}")
                    (outside_model / "launcher.log").write_text(
                        "ImagePullBackOff failed to pull image\n"
                    )
                    run_dir = root / layout / "775-1"
                    if link_level == "tier":
                        run_dir.mkdir(parents=True)
                        (run_dir / "fast_sanity").symlink_to(outside)
                    elif link_level == "model":
                        (run_dir / "fast_sanity").mkdir(parents=True)
                        (run_dir / "fast_sanity/qwen3.8-27b").symlink_to(outside_model)
                    elif link_level == "index":
                        model_dir = run_dir / "fast_sanity/qwen3.8-27b"
                        model_dir.mkdir(parents=True)
                        (model_dir / "index.json").symlink_to(
                            outside_model / "index.json"
                        )
                        (model_dir / "launcher.log").write_text(
                            "ImagePullBackOff failed to pull image\n"
                        )
                    else:
                        model_dir = run_dir / "fast_sanity/qwen3.8-27b"
                        model_dir.mkdir(parents=True)
                        (model_dir / "index.json").write_text("{}")
                        (model_dir / "launcher.log").symlink_to(
                            outside_model / "launcher.log"
                        )
                    self.assertEqual(
                        recipe_cluster_diagnostics.recent_failures(root, 776), []
                    )

        for layout in ("sglang/logs/sglang-for-sail", "sglang-for-sail"):
            for non_regular in ("dir", "fifo"):
                if non_regular == "fifo" and not hasattr(os, "mkfifo"):
                    continue
                with (
                    self.subTest(layout=layout, non_regular=non_regular),
                    tempfile.TemporaryDirectory() as outer_tmp,
                ):
                    root = Path(outer_tmp) / "archive"
                    model_dir = root / layout / "775-1/fast_sanity/qwen3.8-27b"
                    model_dir.mkdir(parents=True)
                    (model_dir / "index.json").write_text("{}")
                    log_path = model_dir / "launcher.log"
                    if non_regular == "dir":
                        log_path.mkdir()
                    else:
                        os.mkfifo(log_path)
                    self.assertEqual(
                        recipe_cluster_diagnostics.recent_failures(root, 776), []
                    )

        # Transient OSError while listing a candidate parent falls back cleanly.
        with tempfile.TemporaryDirectory() as outer_tmp:
            outer = Path(outer_tmp)
            primary = outer / "external"
            fallback = outer / "retained"
            blocked_parent = primary / "sglang/logs/sglang-for-sail"
            blocked_parent.mkdir(parents=True)
            legacy_dir = fallback / "sglang-for-sail/774-1/fast_sanity/qwen3.8-27b"
            legacy_dir.mkdir(parents=True)
            (legacy_dir / "index.json").write_text("{}")
            (legacy_dir / "launcher.log").write_text("ImagePullBackOff failed\n")
            real_iterdir = Path.iterdir

            def flaky_iterdir(self_path):
                if self_path == blocked_parent:
                    raise PermissionError("transient nfs error")
                return real_iterdir(self_path)

            with patch.object(
                Path, "iterdir", autospec=True, side_effect=flaky_iterdir
            ):
                records = recipe_cluster_diagnostics.recent_failures(
                    primary, 776, fallback_root=fallback
                )
            self.assertEqual(
                records,
                [
                    {
                        "run_id": 774,
                        "tier": "fast_sanity",
                        "model": "qwen3.8-27b",
                        "codes": ["image_pull"],
                    }
                ],
            )


class RuntimeImageAndPrebuiltModeTest(unittest.TestCase):
    def test_rejects_illegal_tags_digests_and_cross_repo_injection(self):
        import recipe_image

        env = {
            "PPU_CI_K8S_RUNTIME_DIGEST": "registry.internal/team/sglang@sha256:"
            + "a" * 64,
            "PPU_CI_RECIPE_ALLOWED_IMAGE_REPOS": "registry.internal/team/",
        }
        for bad_tag in (
            "evil.example/sglang:nightly",
            "team/sglang:nightly",
            "nightly@sha256:" + "a" * 64,
            "../escape",
            "-flag",
            ".hidden",
            "has space",
            "t" * 129,
        ):
            with self.subTest(bad_tag=bad_tag):
                with self.assertRaises(ValueError):
                    recipe_image.resolve_target(env, image_tag=bad_tag)
        for bad_digest in (
            "sha256:short",
            "sha256:" + "A" * 64,
            "evil.example/sglang@sha256:" + "a" * 64,
        ):
            with self.subTest(bad_digest=bad_digest):
                with self.assertRaises(ValueError):
                    recipe_image.resolve_target(env, image_digest=bad_digest)
        with self.assertRaises(ValueError):
            recipe_image.resolve_target(
                {**env, "PPU_CI_RECIPE_IMAGE_REPO": "evil.example/sglang"},
                image_tag="nightly-20261122",
            )
        with self.assertRaises(ValueError):
            recipe_image.verify_pullable_image_id(
                "docker-pullable://evil.example/sglang@sha256:" + "b" * 64,
                env,
                expected_repo="registry.internal/team/sglang",
            )
        with self.assertRaises(ValueError):
            recipe_image.verify_pullable_image_id(
                "docker-pullable://registry.internal/team/sglang@sha256:" + "b" * 64,
                env,
                expected_repo="registry.internal/team/sglang",
                expected_digest="sha256:" + "c" * 64,
            )

    def test_resolves_tag_and_digest_and_verifies_docker_pull(self):
        import recipe_image

        digest = "sha256:" + "e" * 64
        image_id = "sha256:" + "f" * 64
        env = {
            "PPU_CI_K8S_RUNTIME_DIGEST": "registry.internal/team/sglang@sha256:"
            + "a" * 64,
            "PPU_CI_RECIPE_IMAGE_REPO": "registry.internal/team/sglang-nightly",
            "PPU_CI_RECIPE_ALLOWED_IMAGE_REPOS": "registry.internal/team/",
        }
        tag_res = recipe_image.resolve_target(env, image_tag="nightly-20261122")
        self.assertEqual(
            tag_res["pull_ref"],
            "registry.internal/team/sglang-nightly:nightly-20261122",
        )
        self.assertEqual(
            tag_res["expected_repo"], "registry.internal/team/sglang-nightly"
        )
        self.assertEqual(tag_res["expected_digest"], "")
        self.assertEqual(len(tag_res["image_key"]), 64)

        dig_res = recipe_image.resolve_target(
            env, image_tag="nightly-20261122", image_digest=digest
        )
        self.assertEqual(
            dig_res["pull_ref"],
            f"registry.internal/team/sglang-nightly@{digest}",
        )
        self.assertEqual(dig_res["expected_digest"], digest)

        pub = recipe_image.verify_pullable_image_id(
            f"docker-pullable://registry.internal/team/sglang-nightly@{digest}",
            env,
            expected_repo="registry.internal/team/sglang-nightly",
            expected_digest=digest,
        )
        self.assertEqual(pub, f"@{digest}")
        self.assertNotIn("registry.internal", pub)

        with tempfile.TemporaryDirectory() as raw_root:
            root = Path(raw_root)
            bin_dir = root / "bin"
            bin_dir.mkdir()
            calls_log = root / "docker-calls.log"
            docker = bin_dir / "docker"
            docker.write_text(
                f"""#!/bin/bash
echo "$*" >> "{calls_log}"
if [[ "$1" == "pull" ]]; then
  echo "Digest: {digest}"
  exit 0
fi
if [[ "$1" == "image" && "$2" == "inspect" ]]; then
  if [[ "$*" == *"{{.Id}}"* ]]; then
    echo "{image_id}"
    exit 0
  fi
  if [[ "$*" == *"RepoDigests"* ]]; then
    echo "registry.internal/team/sglang-nightly@{digest}"
    exit 0
  fi
fi
exit 1
""",
                encoding="utf-8",
            )
            docker.chmod(0o755)
            old_path = os.environ["PATH"]
            try:
                os.environ["PATH"] = f"{bin_dir}:{old_path}"
                pulled = recipe_image.docker_pull_and_verify(
                    env,
                    root / "pull.log",
                    image_tag="nightly-20261122",
                    image_digest=digest,
                )
            finally:
                os.environ["PATH"] = old_path
            self.assertEqual(pulled["image_id"], image_id)
            self.assertEqual(pulled["public_digest"], f"@{digest}")
            self.assertIn(
                f"pull registry.internal/team/sglang-nightly@{digest}",
                calls_log.read_text(),
            )

    def test_prebuilt_image_evidence_requires_redacted_digest_and_sglang_version(self):
        base = {
            **fast_result(),
            "route": "prebuilt-image",
            "runtime_versions": {
                "sglang": "0.5.23+sail",
                "sgl_kernel": "0.3.1",
                "torch": "2.13.0",
            },
        }
        validate(base)
        with self.assertRaises(ValueError):
            validate(
                {
                    **base,
                    "runtime_image": "private.internal/team/sglang@sha256:" + "d" * 64,
                }
            )
        without_versions = {k: v for k, v in base.items() if k != "runtime_versions"}
        with self.assertRaises(ValueError):
            validate(without_versions)
        with self.assertRaises(ValueError):
            validate({**base, "runtime_versions": {"torch": "2.13.0"}})
        with self.assertRaises(ValueError):
            validate({**base, "runtime_versions": {"sglang": "/private/path"}})
        # PEP 440 local suffixes containing domains or IPv4 addresses must fail closed.
        for bad_ver in (
            "0.5.23+registry.internal",
            "0.5.23+10.1.2.3",
            "0.5.23+corp.example.com",
        ):
            with self.subTest(bad_ver=bad_ver):
                with self.assertRaises(ValueError):
                    validate({**base, "runtime_versions": {"sglang": bad_ver}})

    def test_recipe_image_does_not_fallback_to_legacy_runtime_image(self):
        import recipe_image

        legacy_only = {
            "PPU_CI_RUNTIME_IMAGE": "registry.internal/legacy/single-card:v1",
        }
        with self.assertRaises(ValueError):
            recipe_image.resolve_target(legacy_only)
        with self.assertRaises(ValueError):
            recipe_image.resolve_target(legacy_only, image_tag="nightly-20261122")

    def test_docker_pull_handles_multiple_repo_digests(self):
        import recipe_image

        older_digest = "sha256:" + "3" * 64
        pulled_digest = "sha256:" + "2" * 64
        image_id = "sha256:" + "f" * 64
        env = {
            "PPU_CI_K8S_RUNTIME_DIGEST": "registry.internal/team/sglang@sha256:"
            + "a" * 64,
            "PPU_CI_RECIPE_ALLOWED_IMAGE_REPOS": "registry.internal/team/",
        }
        with tempfile.TemporaryDirectory() as raw_root:
            root = Path(raw_root)
            bin_dir = root / "bin"
            bin_dir.mkdir()
            docker = bin_dir / "docker"
            docker.write_text(
                f"""#!/bin/bash
if [[ "$1" == "pull" ]]; then
  if [[ "${{OMIT_PULL_DIGEST:-0}}" != "1" ]]; then
    echo "Digest: {pulled_digest}"
  fi
  exit 0
fi
if [[ "$1" == "image" && "$2" == "inspect" ]]; then
  if [[ "$*" == *"{{.Id}}"* ]]; then
    echo "{image_id}"
    exit 0
  fi
  if [[ "$*" == *"RepoDigests"* ]]; then
    printf '%s\\n%s\\n' \\
      "registry.internal/team/sglang@{older_digest}" \\
      "registry.internal/team/sglang@{pulled_digest}"
    exit 0
  fi
fi
exit 1
""",
                encoding="utf-8",
            )
            docker.chmod(0o755)
            old_path = os.environ["PATH"]
            try:
                os.environ["PATH"] = f"{bin_dir}:{old_path}"
                # Tag override must pick freshly pulled digest, not stale first entry.
                pulled_tag = recipe_image.docker_pull_and_verify(
                    env, root / "pull-tag.log", image_tag="nightly-20261122"
                )
                self.assertEqual(pulled_tag["public_digest"], f"@{pulled_digest}")
                # Explicit digest matching second RepoDigests entry must succeed.
                pulled_pin = recipe_image.docker_pull_and_verify(
                    env,
                    root / "pull-pin.log",
                    image_tag="nightly-20261122",
                    image_digest=pulled_digest,
                )
                self.assertEqual(pulled_pin["public_digest"], f"@{pulled_digest}")
                # Ambiguous multi-RepoDigests without pull Digest line must fail closed.
                os.environ["OMIT_PULL_DIGEST"] = "1"
                with self.assertRaises(ValueError):
                    recipe_image.docker_pull_and_verify(
                        env, root / "pull-ambig.log", image_tag="nightly-20261122"
                    )
            finally:
                os.environ.pop("OMIT_PULL_DIGEST", None)
                os.environ["PATH"] = old_path

    def test_checkout_digest_rejects_mutated_or_untracked_recipe_files(self):
        with tempfile.TemporaryDirectory() as raw_root:
            repo = Path(raw_root) / "repo"
            repo.mkdir()
            policy = repo / "test/ppu/policy/models/demo.yaml"
            policy.parent.mkdir(parents=True)
            policy.write_text("max_tokens: 16\n", encoding="utf-8")
            git_env = {
                **os.environ,
                "GIT_AUTHOR_NAME": "Test",
                "GIT_AUTHOR_EMAIL": "test@example.com",
                "GIT_COMMITTER_NAME": "Test",
                "GIT_COMMITTER_EMAIL": "test@example.com",
            }
            subprocess.run(["git", "init", "-q"], cwd=repo, env=git_env, check=True)
            subprocess.run(["git", "add", "."], cwd=repo, env=git_env, check=True)
            subprocess.run(
                ["git", "commit", "-q", "-m", "init"], cwd=repo, env=git_env, check=True
            )
            sha = subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=repo, text=True
            ).strip()
            bundle = REPO_ROOT / "scripts/ci/ppu/recipe_bundle.py"

            # Clean checkout matches committed git blobs.
            clean = subprocess.run(
                [sys.executable, "-B", str(bundle), "checkout-digest", sha],
                cwd=repo,
                capture_output=True,
                text=True,
            )
            self.assertEqual(clean.returncode, 0, clean.stderr)
            self.assertEqual(len(clean.stdout.strip()), 64)

            # Mutating a tracked policy file on disk must fail closed.
            policy.write_text("max_tokens: 32\n", encoding="utf-8")
            mutated = subprocess.run(
                [sys.executable, "-B", str(bundle), "checkout-digest", sha],
                cwd=repo,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(mutated.returncode, 0)

            # Restoring tracked file but adding an untracked file under test/ppu/ must fail closed.
            policy.write_text("max_tokens: 16\n", encoding="utf-8")
            (repo / "test/ppu/extra.yaml").write_text("x: 1\n", encoding="utf-8")
            untracked = subprocess.run(
                [sys.executable, "-B", str(bundle), "checkout-digest", sha],
                cwd=repo,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(untracked.returncode, 0)

    @unittest.skipUnless(
        all(shutil.which(tool) for tool in ("jq", "sha256sum")),
        "runner tools are required",
    )
    def test_cluster_transport_prebuilt_image_mode_skips_wheels_and_exports_fingerprint(
        self,
    ):
        digest = "sha256:" + "e" * 64
        tree_sha = "1" * 64
        source_sha = "a" * 40
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            workspace = root / "checkout"
            staging = root / "staging"
            retained = root / "retained"
            tools = root / "bin"
            backend = workspace / ".ppu-infra/cluster-run/scripts"
            for folder in (staging, retained, tools, backend):
                folder.mkdir(parents=True)
            scripts = workspace / "scripts/ci/ppu"
            shutil.copytree(REPO_ROOT / "scripts/ci/ppu", scripts)
            shutil.copytree(DEFAULT_POLICY_ROOT, workspace / "test/ppu/policy")
            (scripts / "recipe_bundle.py").write_text(
                f"import sys\nif sys.argv[1] == 'checkout-digest': print('{tree_sha}')\n"
            )
            summary = {
                "outcome": "pass",
                "parser_checked": True,
                "sse_verified": True,
                "cold_start_s": 3.0,
                "queue_s": 0,
                "layer_override": None,
                "config_digest": "c" * 64,
            }
            (workspace / "fixture.json").write_text(json.dumps(summary))
            (workspace / "versions.json").write_text(
                json.dumps({"sglang": "0.5.23+sail", "torch": "2.13.0"})
            )
            (tools / "git").write_text(
                '#!/bin/bash\ncase "$1" in -C) echo 96e25147971f5d2a04d828f8ad508cae38a4fa8a;; '
                f"*) echo {source_sha};; esac\n"
            )
            kube_content = json.dumps(
                {
                    "status": {
                        "containerStatuses": [
                            {
                                "name": "worker",
                                "imageID": f"docker-pullable://registry.internal/team/sglang@{digest}",
                            }
                        ]
                    }
                }
            )
            (tools / "kubectl").write_text(
                f"#!/bin/bash\nif [[ \"$*\" == *'get pod '* ]]; then echo '{kube_content}'; fi\n"
            )
            (tools / "timeout").write_text('#!/bin/bash\nshift\nexec "$@"\n')
            for tool in tools.iterdir():
                tool.chmod(0o700)
            (backend / "submit.sh").write_text(
                f'test "$INPUT_IMAGE" = "registry.internal/team/sglang@{digest}" || exit 1\n'
                'jq -e \'.PPU_CI_SKIP_WHEEL_INSTALL == "true" and .PPU_CI_RECIPE_TREE_SHA256 == "'
                + tree_sha
                + '"\' <<< "$USER_ENV_JSON" >/dev/null || exit 1\n'
                'printf "job_status=scheduled\\nstart_time=1\\ndeadline=2\\nqueue_duration_seconds=5\\n" >> "$GITHUB_OUTPUT"\n'
            )
            (backend / "monitor.sh").write_text(
                'mkdir -p "$PPU_CI_WORKER_ARTIFACT_DIR/results"\n'
                'cp fixture.json "$PPU_CI_WORKER_ARTIFACT_DIR/results/summary.json"\n'
                'cp versions.json "$PPU_CI_WORKER_ARTIFACT_DIR/runtime-versions.json"\n'
                'echo job_status=succeeded >> "$GITHUB_OUTPUT"\n'
            )
            (backend / "cleanup.sh").write_text(
                'unlink "$SOURCE_STAGE_DIR"\nrmdir "$(dirname "$SOURCE_STAGE_DIR")"\n'
            )
            export_env = {
                **os.environ,
                "PATH": os.pathsep.join(
                    (
                        str(tools),
                        str(Path(sys.executable).parent),
                        os.environ["PATH"],
                    )
                ),
                "TIER": "fast_sanity",
                "MODEL_KEY": "qwen3.8-27b",
                "RECIPE_PPU_COUNT": "2",
                "GITHUB_OUTPUT": str(root / "gha-output"),
                "PPU_PUBLIC_SUMMARY": str(root / "gha-summary"),
                "GITHUB_WORKSPACE": str(workspace),
                "RUNNER_TEMP": str(root / "runner-temp"),
                "GITHUB_RUN_ID": "99",
                "GITHUB_RUN_ATTEMPT": "1",
                "PPU_CI_K8S_CONFIG_SHA256": "",
                "PPU_CI_K8S_LOADED_CONFIG_SHA256": "",
                "PPU_CI_PRIVATE_RESULTS_ROOT": str(retained),
                "PPU_CI_K8S_PRIVATE_WORKER_ROOT": str(retained),
                "PPU_CI_K8S_STAGE_ROOT": str(staging),
                "PPU_CI_SOURCE_SHA": source_sha,
                "PPU_CI_JIT_ROOT": str(root / "jit"),
                "PPU_CI_HF_CACHE_ROOT": str(root / "cache"),
                "PPU_CI_K8S_RUNTIME_DIGEST": "registry.internal/team/sglang@sha256:"
                + "a" * 64,
                "PPU_CI_RUNTIME_IMAGE_TAG": "nightly-20261122",
                "PPU_CI_RUNTIME_IMAGE_DIGEST": digest,
                "PPU_CI_SKIP_WHEEL_INSTALL": "true",
            }
            process = subprocess.run(
                ["bash", str(scripts / "run_recipe_cluster.sh")],
                cwd=workspace,
                env=export_env,
                capture_output=True,
                text=True,
                timeout=20,
            )
            self.assertEqual(process.returncode, 0, process.stdout + process.stderr)
            public_record = json.loads(
                (workspace / "ppu-public/recipe.json").read_text()
            )
            self.assertEqual(public_record["route"], "prebuilt-image")
            self.assertEqual(public_record["runtime_image"], f"@{digest}")
            self.assertEqual(
                public_record["runtime_versions"],
                {"sglang": "0.5.23+sail", "torch": "2.13.0"},
            )
            self.assertNotIn(
                "registry.internal",
                (workspace / "ppu-public/recipe.json").read_text()
                + (root / "gha-summary").read_text()
                + process.stdout
                + process.stderr,
            )

    def test_nightly_workflow_has_no_plaintext_runtime_image_and_exposes_safe_inputs(
        self,
    ):
        import yaml

        path = REPO_ROOT / ".github/workflows/nightly-test-ppu.yml"
        raw = path.read_text(encoding="utf-8")
        self.assertNotIn("docker_" + "test/sglang", raw)
        self.assertNotIn("runtime_image:", raw)
        workflow = yaml.load(raw, Loader=yaml.BaseLoader)
        dispatch_inputs = workflow["on"]["workflow_dispatch"]["inputs"]
        for key in (
            "target_ref",
            "model_filter",
            "image_tag",
            "image_digest",
            "skip_wheel_build",
            "hardware_filter",
        ):
            self.assertIn(key, dispatch_inputs)
            default = str(dispatch_inputs[key].get("default", ""))
            self.assertNotIn(":", default)
            self.assertNotIn("docker_", default)
        call_inputs = workflow["on"]["workflow_call"]["inputs"]
        for key in (
            "ref",
            "target_ref",
            "model_filter",
            "image_tag",
            "image_digest",
            "skip_wheel_build",
            "hardware_filter",
        ):
            self.assertIn(key, call_inputs)
            default = str(call_inputs[key].get("default", ""))
            self.assertNotIn(":", default)
            self.assertNotIn("docker_", default)
        expected_secrets = (
            "PPU_CI_K8S_RUNTIME_DIGEST",
            "PPU_CI_RECIPE_IMAGE_REPO",
            "PPU_CI_RECIPE_ALLOWED_IMAGE_REPOS",
        )
        call_secrets = workflow["on"]["workflow_call"]["secrets"]
        recipe_env = workflow["jobs"]["recipe-sanity"]["env"]
        recipe_810e_env = workflow["jobs"]["recipe-sanity-810e"]["env"]
        pr_workflow = yaml.load(
            (REPO_ROOT / ".github/workflows/pr-test-ppu.yml").read_text(
                encoding="utf-8"
            ),
            Loader=yaml.BaseLoader,
        )
        pr_fast_secrets = pr_workflow["jobs"]["ppu-fast-sanity"]["secrets"]
        for secret_key in expected_secrets:
            self.assertEqual(
                str(call_secrets[secret_key].get("required", "")).lower(), "false"
            )
            expected_expr = f"${{{{ secrets.{secret_key} }}}}"
            self.assertEqual(recipe_env[secret_key], expected_expr)
            self.assertEqual(recipe_810e_env[secret_key], expected_expr)
            self.assertEqual(pr_fast_secrets[secret_key], expected_expr)

    def test_nightly_model_sanity_throttles_concurrency(self):
        import yaml

        workflow = yaml.load(
            (REPO_ROOT / ".github/workflows/nightly-test-ppu.yml").read_text(
                encoding="utf-8"
            ),
            Loader=yaml.BaseLoader,
        )
        strategy = workflow["jobs"]["recipe-sanity"]["strategy"]
        self.assertEqual(
            strategy["max-parallel"],
            "${{ inputs.tier == 'fast_sanity' && 8 || 4 }}",
        )
        self.assertEqual(
            workflow["jobs"]["recipe-sanity"]["timeout-minutes"],
            "${{ inputs.tier == 'fast_sanity' && 135 || 360 }}",
        )
        strategy_810e = workflow["jobs"]["recipe-sanity-810e"]["strategy"]
        self.assertEqual(
            strategy_810e["max-parallel"],
            "${{ inputs.tier == 'fast_sanity' && 4 || 2 }}",
        )
        self.assertEqual(
            workflow["jobs"]["recipe-sanity-810e"]["timeout-minutes"],
            "${{ inputs.tier == 'fast_sanity' && 135 || 360 }}",
        )
        self.assertEqual(
            workflow["jobs"]["recipe-sanity-multinode"]["timeout-minutes"],
            "${{ inputs.tier == 'fast_sanity' && 195 || 360 }}",
        )
        conc_group = workflow["concurrency"]["group"]
        self.assertIn("sglang-ppu-nightly-m890", conc_group)
        self.assertIn("sglang-ppu-nightly-810e", conc_group)
        self.assertIn("sglang-ppu-nightly-invalid-", conc_group)
        self.assertNotIn(
            "recipe-sanity-810e", workflow["jobs"]["recipe-sanity-multinode"]["needs"]
        )

    def test_fast_sanity_decouples_queue_timeout_from_exec_deadline(self):
        import hashlib

        result = dict(fast_result(), model="glm-5.3")
        for label, extra_env, fin_epoch, expected_rc, exp_queue_min, exp_deadline in (
            ("single_fast", {}, 5401, 0, "90", "5401"),
            ("single_fast_overrun_1801s", {}, 5402, 1, "90", "5401"),
            (
                "multi_fast",
                {
                    "RECIPE_NNODES": "2",
                    "PPU_CI_ALLOW_MULTINODE_HOST_ACCESS": "true",
                },
                7201,
                0,
                "120",
                "7201",
            ),
            (
                "model_sanity",
                {"TIER": "model_sanity"},
                5401,
                0,
                "330",
                "19803",
            ),
            (
                "bad_queue_timeout",
                {"PPU_CI_FAST_SANITY_QUEUE_TIMEOUT_MINUTES": "0"},
                5401,
                1,
                None,
                None,
            ),
            (
                "bad_exec_timeout",
                {"PPU_CI_FAST_SANITY_EXEC_TIMEOUT_MINUTES": "abc"},
                5401,
                1,
                None,
                None,
            ),
        ):
            with self.subTest(case=label), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                workspace = root / "checkout"
                staging = root / "staging"
                retained = root / "retained"
                tools = root / "bin"
                backend = workspace / ".ppu-infra/cluster-run/scripts"
                payloads = workspace / "wheels"
                eval_wheels = workspace / "evalscope-wheels"
                for folder in (
                    staging,
                    retained,
                    tools,
                    backend,
                    payloads,
                    eval_wheels,
                ):
                    folder.mkdir(parents=True)
                scripts = workspace / "scripts/ci/ppu"
                shutil.copytree(REPO_ROOT / "scripts/ci/ppu", scripts)
                shutil.copytree(DEFAULT_POLICY_ROOT, workspace / "test/ppu/policy")
                shutil.copytree(
                    REPO_ROOT / "test/ppu/recipes", workspace / "test/ppu/recipes"
                )
                shutil.copytree(
                    REPO_ROOT / "test/ppu/golden", workspace / "test/ppu/golden"
                )
                (scripts / "recipe_bundle.py").write_text("# stub\n")
                (payloads / "recipe-manifest.json").write_text(
                    json.dumps({"recipe_tree_sha256": result["recipe_tree_sha256"]})
                )
                (eval_wheels / "dummy.whl").write_text("wheel\n")
                whl_sum = hashlib.sha256(b"wheel\n").hexdigest()
                (eval_wheels / "SHA256SUMS").write_text(f"{whl_sum}  dummy.whl\n")
                tier = extra_env.get("TIER", "fast_sanity")
                nnodes = int(extra_env.get("RECIPE_NNODES", "1"))
                summary = {
                    "outcome": "pass",
                    "parser_checked": True,
                    "sse_verified": True,
                    "cold_start_s": 3.0,
                    "queue_s": 0,
                    "layer_override": None,
                    "config_digest": result["config_digest"],
                }
                if tier == "model_sanity":
                    summary.pop("layer_override", None)
                    summary.update(
                        {
                            "eval_s": 16,
                            "bench_s": 1,
                            "gsm8k_count": 1319,
                            "gsm8k_correct": 1278,
                            "gsm8k_score": 0.9689,
                            "golden_score": 0.9689,
                            "accuracy_within_band": True,
                            "baseline_established": True,
                            "kv_gauge_zero_verified": True,
                            "c1_passed": True,
                            "c16_passed": True,
                            "cache_mode": "sanity_throughput_guard",
                        }
                    )
                (workspace / "fixture.json").write_text(json.dumps(summary))
                (tools / "git").write_text(
                    '#!/bin/bash\ncase "$1" in -C) echo 96e25147971f5d2a04d828f8ad508cae38a4fa8a;; '
                    f"*) echo {result['source_sha']};; esac\n"
                )
                pod_proto = {
                    "status": {
                        "conditions": [
                            {
                                "type": "PodScheduled",
                                "status": "True",
                                "lastTransitionTime": "1970-01-01T01:00:01Z",
                            }
                        ],
                        "containerStatuses": [
                            {
                                "name": "worker",
                                "imageID": "docker-pullable://registry.internal/team/sglang"
                                + result["runtime_image"],
                            }
                        ],
                    }
                }
                (root / "pod.json").write_text(json.dumps(pod_proto))
                (tools / "kubectl").write_text(
                    f"""#!/bin/bash
if [[ "$*" == *" -o name"* ]]; then
  exit 0
fi
if [[ "$*" == *"get pods"* && "$*" == *"-o json"* ]]; then
  job_label=$(printf '%s\\n' "$@" | sed -n 's/^ppu-job=//p' | head -n1)
  {sys.executable} -c '
import copy, json, sys
proto = json.load(open(sys.argv[1]))
job = sys.argv[2]
nnodes = int(sys.argv[3])
items = []
for i in range(nnodes):
    p = copy.deepcopy(proto)
    p["metadata"] = {{"name": f"{{job}}-worker-{{i}}"}}
    p["status"]["conditions"][0]["lastTransitionTime"] = (
        "1970-01-01T01:00:01Z" if i == 0 else "1970-01-01T01:00:05Z"
    )
    items.append(p)
print(json.dumps({{"items": items}}))
' "{root / "pod.json"}" "$job_label" "{nnodes}"
  exit 0
fi
if [[ "$*" == *"get pod "* && "$*" == *"-o json"* ]]; then
  cat "{root / "pod.json"}"
  exit 0
fi
"""
                )
                (tools / "timeout").write_text('#!/bin/bash\nshift\nexec "$@"\n')
                (tools / "date").write_text(
                    '#!/bin/bash\nif [[ "${1:-}" == "+%s" ]]; then echo 3630; else /bin/date "$@"; fi\n'
                )
                for tool in tools.iterdir():
                    tool.chmod(0o700)
                captured = root / "captured.json"
                (backend / "submit.sh").write_text(
                    f'printf "%s" "$INPUT_TIMEOUT_MINUTES" > "{root / "submit_timeout"}"\n'
                    'printf "job_status=scheduled\\nstart_time=3\\ndeadline=19803\\nqueue_duration_seconds=0\\n" >> "$GITHUB_OUTPUT"\n'
                )
                (backend / "monitor.sh").write_text(
                    f'{sys.executable} -c \'import json, os, sys; open(sys.argv[1], "w").write(json.dumps({{"start": os.environ["JOB_START_TIME"], "deadline": os.environ["JOB_DEADLINE"]}}))\' "{captured}"\n'
                    'printf "queue_duration_seconds=3598\\n" >> "$GITHUB_OUTPUT"\n'
                    f"if (( {fin_epoch} > JOB_DEADLINE )); then\n"
                    '  echo job_status=timeout >> "$GITHUB_OUTPUT"\n'
                    "  exit 0\n"
                    "fi\n"
                    'mkdir -p "$PPU_CI_WORKER_ARTIFACT_DIR/results"\n'
                    'cp fixture.json "$PPU_CI_WORKER_ARTIFACT_DIR/results/summary.json"\n'
                    'echo job_status=succeeded >> "$GITHUB_OUTPUT"\n'
                )
                if nnodes > 1:
                    (backend / "monitor.sh").write_text(
                        (backend / "monitor.sh").read_text()
                        + 'mkdir -p "$PPU_CI_WORKER_ARTIFACT_DIR/ranks/barrier" "$PPU_CI_WORKER_ARTIFACT_DIR/ranks/rank-1/results"\n'
                        + 'printf \'{"status":"ok","exit_code":0}\\n\' > "$PPU_CI_WORKER_ARTIFACT_DIR/ranks/barrier/rank0.done"\n'
                        + 'printf "0\\n" > "$PPU_CI_WORKER_ARTIFACT_DIR/ranks/rank-0.status"\n'
                        + 'printf "0\\n" > "$PPU_CI_WORKER_ARTIFACT_DIR/ranks/rank-1.status"\n'
                        + 'printf \'{"rank":1,"exit_code":0}\\n\' > "$PPU_CI_WORKER_ARTIFACT_DIR/ranks/barrier/exit-rank-1.json"\n'
                    )
                (backend / "cleanup.sh").write_text(
                    'unlink "$SOURCE_STAGE_DIR"\nrmdir "$(dirname "$SOURCE_STAGE_DIR")"\n'
                )
                proc = subprocess.run(
                    ["bash", str(scripts / "run_recipe_cluster.sh")],
                    cwd=workspace,
                    env={
                        **os.environ,
                        "PATH": os.pathsep.join(
                            (
                                str(tools),
                                str(Path(sys.executable).parent),
                                os.environ["PATH"],
                            )
                        ),
                        "TIER": "fast_sanity",
                        "MODEL_KEY": "glm-5.3",
                        "RECIPE_PPU_COUNT": "8",
                        "GITHUB_OUTPUT": str(root / "gha-output"),
                        "PPU_PUBLIC_SUMMARY": str(root / "gha-summary"),
                        "GITHUB_WORKSPACE": str(workspace),
                        "RUNNER_TEMP": str(root / "runner-temp"),
                        "GITHUB_RUN_ID": "12",
                        "GITHUB_RUN_ATTEMPT": "1",
                        "PPU_CI_K8S_CONFIG_SHA256": "",
                        "PPU_CI_K8S_LOADED_CONFIG_SHA256": "",
                        "PPU_CI_PRIVATE_RESULTS_ROOT": str(retained),
                        "PPU_CI_K8S_PRIVATE_WORKER_ROOT": str(retained),
                        "PPU_CI_K8S_STAGE_ROOT": str(staging),
                        "PPU_CI_SOURCE_SHA": result["source_sha"],
                        "PPU_CI_JIT_ROOT": str(root / "jit"),
                        "PPU_CI_HF_CACHE_ROOT": str(root / "cache"),
                        "PPU_CI_GLM53_MODEL_REVISION": "c" * 40,
                        "PPU_CI_K8S_RUNTIME_DIGEST": "registry.internal/team/sglang"
                        + result["runtime_image"],
                        "PPU_CI_GSM8K_PATH": "/datasets/gsm8k",
                        **extra_env,
                    },
                    capture_output=True,
                    text=True,
                    timeout=20,
                )
                if exp_queue_min is None:
                    self.assertEqual(proc.returncode, expected_rc)
                    self.assertFalse((root / "submit_timeout").exists())
                else:
                    self.assertEqual(
                        proc.returncode, expected_rc, proc.stdout + proc.stderr
                    )
                    self.assertEqual(
                        (root / "submit_timeout").read_text(), exp_queue_min
                    )
                    mon = json.loads(captured.read_text())
                    self.assertEqual(mon, {"start": "3", "deadline": exp_deadline})
                    pub = json.loads((workspace / "ppu-public/recipe.json").read_text())
                    if expected_rc == 0:
                        self.assertEqual(pub["outcome"], "pass")
                        self.assertEqual(pub["queue_s"], 3598)
                    else:
                        self.assertEqual(pub["outcome"], "fail")

    def test_ppu_workflows_declare_minimal_secrets_and_fork_checkout_policy(self):
        import yaml

        expected_secrets = {
            "PPU_CI_K8S_RUNTIME_DIGEST",
            "PPU_CI_RECIPE_IMAGE_REPO",
            "PPU_CI_RECIPE_ALLOWED_IMAGE_REPOS",
        }
        pr_wf = yaml.load(
            (REPO_ROOT / ".github/workflows/pr-test-ppu.yml").read_text(
                encoding="utf-8"
            ),
            Loader=yaml.BaseLoader,
        )
        call_secrets = pr_wf["on"]["workflow_call"]["secrets"]
        self.assertEqual(set(call_secrets.keys()), expected_secrets)
        for key, cfg in call_secrets.items():
            self.assertEqual(str(cfg.get("required", "")).lower(), "false", key)
            self.assertFalse(key.startswith("PPU_CI_NOTIFY_"))

        expected_counts = {"pr-test-ppu.yml": 3, "nightly-test-ppu.yml": 5}
        for filename, expected_candidate_count in expected_counts.items():
            wf = yaml.load(
                (REPO_ROOT / ".github/workflows" / filename).read_text(
                    encoding="utf-8"
                ),
                Loader=yaml.BaseLoader,
            )
            candidate_count = 0
            for job_id, job in wf["jobs"].items():
                for step in job.get("steps", []):
                    if not str(step.get("uses", "")).startswith("actions/checkout"):
                        continue
                    with_cfg = step.get("with") or {}
                    repo_expr = str(with_cfg.get("repository", ""))
                    if "github.event.pull_request.head.repo.full_name" in repo_expr:
                        candidate_count += 1
                        self.assertEqual(
                            str(with_cfg.get("persist-credentials", "")).lower(),
                            "false",
                            f"{filename}:{job_id}",
                        )
                        self.assertEqual(
                            with_cfg.get("allow-unsafe-pr-checkout"),
                            "${{ github.event_name == 'pull_request_target' }}",
                            f"{filename}:{job_id}",
                        )
                    else:
                        self.assertNotIn(
                            "allow-unsafe-pr-checkout",
                            with_cfg,
                            f"{filename}:{job_id}",
                        )
            self.assertEqual(candidate_count, expected_candidate_count, filename)


def _sample_sglang_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="sglang", allow_abbrev=False)
    for flag in (
        "--model-path",
        "--tokenizer-path",
        "--served-model-name",
        "--host",
        "--port",
        "--tp-size",
        "--tensor-parallel-size",
        "--dp-size",
        "--data-parallel-size",
        "--pp-size",
        "--pipeline-parallel-size",
        "--ep-size",
        "--expert-parallel-size",
        "--ep",
        "--attn-dp-size",
        "--attention-data-parallel-size",
        "--attn-cp-size",
        "--attention-context-parallel-size",
        "--moe-dense-tp-size",
        "--page-size",
        "--mem-fraction-static",
        "--chunked-prefill-size",
        "--max-prefill-tokens",
        "--max-running-requests",
        "--context-length",
        "--cuda-graph-max-bs-decode",
        "--dtype",
        "--kv-cache-dtype",
        "--attention-backend",
        "--prefill-attention-backend",
        "--decode-attention-backend",
        "--dsa-prefill-backend",
        "--dsa-decode-backend",
        "--dsv4-prefill-backend",
        "--moe-a2a-backend",
        "--deepep-mode",
        "--moe-runner-backend",
        "--tool-call-parser",
        "--reasoning-parser",
        "--speculative-algorithm",
        "--speculative-num-steps",
        "--speculative-eagle-topk",
        "--speculative-num-draft-tokens",
        "--speculative-draft-model-quantization",
        "--linear-attn-prefill-backend",
        "--linear-attn-decode-backend",
        "--linear-attn-verify-backend",
        "--mamba-ssm-dtype",
        "--mamba-radix-cache-strategy",
        "--nnodes",
        "--node-rank",
        "--dist-init-addr",
        "--nccl-init-addr",
        "--dist-timeout",
        "--watchdog-timeout",
        "--disaggregation-mode",
        "--disaggregation-transfer-backend",
        "--disaggregation-ib-device",
        "--disaggregation-bootstrap-port",
        "--disaggregation-decode-allocation-policy",
        "--disaggregation-decode-host-receive-threshold",
        "--base-gpu-id",
        "--gpu-id-step",
        "--moe-dp-size",
        "--moe-data-parallel-size",
        "--dcp-size",
        "--decode-context-parallel-size",
        "--shared-experts-tp-size",
        "--decoupled-spec-role",
        "--scheduler-recv-interval",
        "--hicache-write-policy",
        "--hicache-storage-backend",
        "--api-key",
        "--admin-api-key",
        "--ssl-keyfile",
        "--ssl-certfile",
        "--ssl-ca-certs",
        "--ssl-keyfile-password",
        "--load-format",
        "--json-model-override-args",
        "--engram-config",
        "--cp-strategy",
        "--schedule-policy",
        "--load-balance-method",
        "--quantization",
        "--speculative-attention-mode",
        "--num-continuous-decode-steps",
        "--cuda-graph-backend-prefill",
        "--fp8-gemm-backend",
        "--soft-watchdog-timeout",
        "--speculative-dspark-block-size",
        "--stream-interval",
        "--decode-log-interval",
        "--log-level",
        "--tokenizer-worker-num",
        "--linear-attn-backend",
        "--pp-async-batch-depth",
        "--max-total-tokens",
        "--weight-loader-prefetch-num-threads",
    ):
        parser.add_argument(flag)
    for bflag in (
        "--trust-remote-code",
        "--no-trust-remote-code",
        "--disable-custom-all-reduce",
        "--disable-shared-experts-fusion",
        "--disable-prefill-cuda-graph",
        "--disable-overlap-schedule",
        "--disable-radix-cache",
        "--enable-metrics",
        "--enable-dp-lm-head",
        "--ple-offload-embedding",
        "--enable-prefill-cp",
        "--enable-deepseek-v4-fp4-indexer",
        "--enable-kv-cache-sharding",
        "--enable-overlap-schedule",
        "--enable-multi-layer-eagle",
        "--min-free-slots-delay",
        "--enable-pd-role-switch",
        "--enable-pdmux",
        "--enable-hisparse",
        "--disaggregation-decode-enable-radix-cache",
        "--enable-hierarchical-cache",
        "--enforce-disable-flashinfer-allreduce-fusion",
        "--speculative-use-block-verification",
        "--weight-loader-prefetch-checkpoints",
        "--enable-linear-replayssm-spec",
    ):
        parser.add_argument(bflag, action="store_true")
    return parser


class PresetCatalogContractTest(unittest.TestCase):
    def test_authoring_guide_and_catalog_render_stay_in_sync(self):
        self.assertTrue(DEFAULT_AUTHORING_DOC.is_file())
        authoring = DEFAULT_AUTHORING_DOC.read_text(encoding="utf-8")
        self.assertEqual(_scan_text(authoring, context="test/ppu/AUTHORING.md"), [])
        for required_token in (
            "[README.md](README.md)",
            "`zhenwu_m890`",
            "`zhenwu_810e`",
            "`prefill`",
            "`decode`",
            "`decode_ep`",
            "`pd_prefill` + `pd_decode`",
            "`{master_addr}`",
            "`{master_port}`",
            "`{node_rank}`",
            "`{kv_ip}`",
            "`{kv_port}`",
            "`{ib_devices}`",
            "`SGLANG_HOST_IP`",
        ):
            self.assertIn(required_token, authoring)

        matrix = render_ci_matrix_markdown()
        self.assertIn("[AUTHORING.md](AUTHORING.md)", matrix)
        self.assertIn(
            "## Registered Serving Presets (Benchmark & Disagg Catalog)", matrix
        )
        _, catalog_section = matrix.split(
            "## Registered Serving Presets (Benchmark & Disagg Catalog)", 1
        )
        self.assertIn("`Qwen3.8-27B.yaml`", catalog_section)
        self.assertIn("`zhenwu_810e` / 1 / `single_node`", catalog_section)
        self.assertIn("`fp8` (`fp8`)", catalog_section)
        self.assertIn("`bf16_810e` (`bf16`)", catalog_section)
        self.assertIn("`multi_node_ep` (4x8)", catalog_section)
        self.assertIn("`pd_disagg` (prefill)", catalog_section)
        self.assertIn("`pd_disagg` (decode)", catalog_section)
        self.assertIn("| — (baseline) |", catalog_section)
        self.assertNotIn("`default` (baseline)", catalog_section)
        self.assertNotIn("| `fast_sanity` |", catalog_section)
        self.assertNotIn("| `model_sanity` |", catalog_section)
        self.assertEqual(ppu_recipe_main(["render-matrix", "--check"]), 0)

    def test_rejects_ci_tier_names_as_preset_slots(self):
        self.assertTrue(
            {"fast_sanity", "model_sanity"}.isdisjoint(ALLOWED_PRESET_SLOTS)
        )
        base = _load_yaml(REPO_ROOT / "test/ppu/recipes/Qwen/Qwen3.8-27B.yaml")
        for bad_slot in ("fast_sanity", "model_sanity"):
            doc = copy.deepcopy(base)
            doc["presets"] = {bad_slot: {"args": ["--mem-fraction-static", "0.85"]}}
            with self.assertRaisesRegex(
                ValidationError, rf"unknown preset slot '{bad_slot}'"
            ):
                validate_serving_recipe_structure(doc, context="bad_preset_slot")

    def test_resolved_diff_reads_legacy_base_preset_slots_while_rejecting_head(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base_dir = root / "base"
            head_dir = root / "head"
            shutil.copytree(REPO_ROOT / "test/ppu", base_dir / "test/ppu")
            shutil.copytree(REPO_ROOT / "test/ppu", head_dir / "test/ppu")

            base_rec_path = base_dir / "test/ppu/recipes/MiniMaxAI/MiniMax-M3.yaml"
            base_rec = _load_yaml(base_rec_path)
            w8a8_args = list(base_rec["variants"]["w8a8_810e"]["extra_args"])
            self.assertEqual(w8a8_args[-2:], ["--mem-fraction-static", "0.9"])
            base_rec["variants"]["w8a8_810e"]["extra_args"] = w8a8_args[:-2]
            dp_ep_preset = copy.deepcopy(base_rec["presets"]["dp_ep_low_latency"])
            base_rec["presets"] = {
                "fast_sanity": {
                    "hardware": "zhenwu_810e",
                    "variants": ["w8a8_810e"],
                    "args": ["--mem-fraction-static", "0.9"],
                },
                "model_sanity": dp_ep_preset,
            }
            base_rec_path.write_text(
                yaml.safe_dump(base_rec, sort_keys=False), encoding="utf-8"
            )

            base_pol_path = (
                base_dir / "test/ppu/policy/models/minimax-m3-810e-w8a8.yaml"
            )
            base_pol = _load_yaml(base_pol_path)
            base_pol["tiers"]["fast_sanity"]["preset"] = "fast_sanity"
            for stage in base_pol["tiers"]["model_sanity"]["stages"]:
                stage["preset"] = "model_sanity"
            base_pol_path.write_text(
                yaml.safe_dump(base_pol, sort_keys=False), encoding="utf-8"
            )

            diff_md = render_resolved_diff_markdown(
                base_root=base_dir,
                head_root=head_dir,
                only_when_changed=True,
            )
            self.assertNotIn("<unresolved:", diff_md)
            self.assertNotIn("`invalid`", diff_md)
            self.assertNotIn(
                "MiniMax-M3.yaml (default, zhenwu_m890, baseline)", diff_md
            )
            self.assertNotIn("policy:minimax-m3-810e-w8a8", diff_md)
            self.assertIn(
                "MiniMax-M3.yaml (w8a8_810e, zhenwu_810e, fast_sanity)", diff_md
            )
            self.assertIn(
                "MiniMax-M3.yaml (w8a8_810e, zhenwu_810e, model_sanity)", diff_md
            )
            self.assertIn(
                "MiniMax-M3.yaml (w8a8_810e, zhenwu_810e, dp_ep_low_latency)", diff_md
            )

            bad_head = root / "bad_head"
            shutil.copytree(base_dir / "test/ppu", bad_head / "test/ppu")
            with self.assertRaisesRegex(
                ValidationError, r"unknown preset slot '(fast_sanity|model_sanity)'"
            ):
                render_resolved_diff_markdown(
                    base_root=base_dir,
                    head_root=bad_head,
                    only_when_changed=False,
                )

    def test_glm53_reference_exemplar_expands_all_variants_and_four_scenarios(self):
        glm_path = REPO_ROOT / "test/ppu/recipes/zai-org/GLM-5.3.yaml"
        entries = iter_recipe_catalog_entries(glm_path)
        self.assertEqual(
            [(e["variant"], e["preset"], e["hardware"]) for e in entries],
            [
                ("default", None, "zhenwu_m890"),
                ("default", "prefill", "zhenwu_m890"),
                ("default", "decode", "zhenwu_m890"),
                ("default", "decode_ep", "zhenwu_m890"),
                ("default", "pd_prefill", "zhenwu_m890"),
                ("default", "pd_decode", "zhenwu_m890"),
                ("fp8", None, "zhenwu_m890"),
                ("fp8", "prefill", "zhenwu_m890"),
                ("fp8", "decode", "zhenwu_m890"),
                ("fp8", "decode_ep", "zhenwu_m890"),
                ("fp8", "pd_prefill", "zhenwu_m890"),
                ("fp8", "pd_decode", "zhenwu_m890"),
                ("bf16_810e", None, "zhenwu_810e"),
                ("w8a8_810e", None, "zhenwu_810e"),
            ],
        )
        report = validate_paths(
            [glm_path],
            sglang_parser_mode="required",
            parser=_sample_sglang_parser(),
        )
        self.assertTrue(report["parser_checked"])
        self.assertEqual(report["checked_combinations"], 14)

        fp8 = resolve_recipe(glm_path, variant="fp8", preset="decode")
        self.assertEqual(fp8["hardware"], "zhenwu_m890")
        self.assertEqual(fp8["ppu_count"], 8)
        self.assertEqual(
            fp8["hf_model_id"],
            "zai-org/GLM-5.3",
        )
        self.assertEqual(fp8["golden_model_key"], "glm_5_3_fp8")
        self.assertEqual(fp8["served_name"], "glm-5.3-fp8")
        self.assertEqual(
            fp8["enabled_features"], ["tool_calling", "reasoning", "spec_decoding"]
        )

        bf16_810e = resolve_recipe(glm_path, variant="bf16_810e")
        self.assertEqual(bf16_810e["hardware"], "zhenwu_810e")
        self.assertEqual(bf16_810e["ppu_count"], 32)
        self.assertEqual(
            bf16_810e["topology"],
            {"kind": "multi_node_ep", "nodes": 2, "devices_per_node": 16},
        )
        self.assertEqual(
            bf16_810e["hf_model_id"],
            "zai-org/GLM-5.3-BF16",
        )
        self.assertEqual(bf16_810e["golden_model_key"], "glm_5_3_bf16_810e")
        mem_frac = float(
            bf16_810e["flags"][bf16_810e["flags"].index("--mem-fraction-static") + 1]
        )
        self.assertEqual(mem_frac, 0.90)
        # Published GLM-5.3-BF16 checkpoint totals 1,506,664,539,392 bytes (~1.51 TB);
        # 2x16 810E cards leave >=472 GB (64 GiB/card) to >=1,462 GB (96 GiB/card) for KV cache.
        glm53_bf16_total_bytes = 1_506_664_539_392
        static_budget_64gib = bf16_810e["ppu_count"] * 64 * (1024**3) * mem_frac
        self.assertGreater(static_budget_64gib - glm53_bf16_total_bytes, 400 * (10**9))
        self.assertNotIn("--speculative-algorithm", bf16_810e["flags"])

        # Missing or empty variants on sglang recipes must fail closed.
        glm_doc = _load_yaml(glm_path)
        for bad_variants in ({}, None):
            bad = copy.deepcopy(glm_doc)
            bad["presets"] = {}
            if bad_variants is None:
                bad.pop("variants", None)
            else:
                bad["variants"] = bad_variants
            with self.assertRaisesRegex(
                ValidationError, "variants must be a non-empty mapping"
            ):
                validate_serving_recipe_structure(bad, context="bad_variants")

    def test_hardware_precision_binding_and_portable_bf16(self):
        qwen_path = REPO_ROOT / "test/ppu/recipes/Qwen/Qwen3.8-27B.yaml"
        qwen_doc = _load_yaml(qwen_path)
        qwen_entries = iter_recipe_catalog_entries(qwen_path, qwen_doc)
        self.assertEqual(
            [(e["variant"], e["preset"], e["hardware"]) for e in qwen_entries],
            [
                ("default", None, "zhenwu_m890"),
                ("bf16_810e", None, "zhenwu_810e"),
            ],
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shutil.copytree(REPO_ROOT / "test/ppu", root / "test/ppu")
            (root / "test/ppu/policy/models/qwen3.8-27b-810e-bf16.yaml").unlink(
                missing_ok=True
            )
            small_bf16 = copy.deepcopy(qwen_doc)
            small_bf16["variants"] = {"default": {"precision": "bf16"}}
            small_bf16["model"]["base_args"] = list(
                qwen_doc["variants"]["default"]["extra_args"]
            )
            small_bf16["hardware_overrides"] = {
                "zhenwu_810e": {"extra_args": ["--max-running-requests", "64"]}
            }
            small_bf16["presets"] = {
                "prefill": {
                    "hardware": "zhenwu_m890",
                    "args": ["--chunked-prefill-size", "8192"],
                },
                "decode": {
                    "hardware": "zhenwu_810e",
                    "args": ["--chunked-prefill-size", "2048"],
                },
            }
            rec_path = root / "test/ppu/recipes/Qwen/Qwen3.8-27B.yaml"
            rec_path.write_text(yaml.safe_dump(small_bf16, sort_keys=False))

            with (
                patch("ppu_recipe.REPO_ROOT", root),
                patch("recipe_select.REPO_ROOT", root),
            ):
                report = validate_paths(
                    [rec_path],
                    sglang_parser_mode="required",
                    parser=_sample_sglang_parser(),
                )
                self.assertEqual(report["checked_combinations"], 4)
                decode_810e = resolve_recipe(rec_path, preset="decode")
                self.assertEqual(decode_810e["hardware"], "zhenwu_810e")
                self.assertIn("--max-running-requests", decode_810e["flags"])

                pol_810e = _load_yaml(root / "test/ppu/policy/models/qwen3.8-27b.yaml")
                pol_810e["hardware"] = "zhenwu_810e"
                pol_810e["tiers"]["fast_sanity"]["preset"] = "decode"
                pol_810e["tiers"]["fast_sanity"]["pr_default"] = False
                (root / "test/ppu/policy/models/qwen3.8-27b-810e.yaml").write_text(
                    yaml.safe_dump(pol_810e, sort_keys=False)
                )
                validate_policy_structure(pol_810e, context="pol_810e", base_dir=root)
                selected = {
                    m["model"]
                    for m in select("fast_sanity", "", hardware="zhenwu_m890")[
                        "include"
                    ]
                }
                self.assertIn("qwen3.8-27b", selected)
                self.assertNotIn("qwen3.8-27b-810e", selected)
                with self.assertRaisesRegex(
                    ValueError, "targets hardware 'zhenwu_810e'"
                ):
                    select("fast_sanity", "qwen3.8-27b-810e", hardware="zhenwu_m890")

            # Cross-binding M890 with int8 or 810E with mxfp4/fp8 must fail closed.
            for hw, bad_prec in (
                ("zhenwu_m890", "w8a8_int8"),
                ("zhenwu_810e", "mxfp4"),
                ("zhenwu_810e", "fp8"),
            ):
                bad_var = copy.deepcopy(qwen_doc)
                bad_var["variants"]["default"] = {
                    "precision": bad_prec,
                    "hardware": hw,
                }
                with self.assertRaisesRegex(ValidationError, "only allows bf16 or"):
                    validate_serving_recipe_structure(bad_var, context="cross_bind")

            # Explicitly pinned BF16 variant rejects conflicting preset/policy hardware.
            pinned_m890 = copy.deepcopy(small_bf16)
            pinned_m890["variants"]["default"]["hardware"] = "zhenwu_m890"
            with self.assertRaisesRegex(
                ValidationError, "matches no compatible variant"
            ):
                validate_serving_recipe_structure(pinned_m890, context="orphan_810e")

    def test_policy_model_id_spoofing_variant_selection_and_shared_stage_presets(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shutil.copytree(REPO_ROOT / "test/ppu", root / "test/ppu")
            with (
                patch("ppu_recipe.REPO_ROOT", root),
                patch("recipe_select.REPO_ROOT", root),
            ):
                spoof = _load_yaml(root / "test/ppu/policy/models/qwen3.8-27b.yaml")
                spoof["model_id"] = "zai-org/GLM-5.3"
                spoof_path = root / "test/ppu/policy/models/spoof-qwen.yaml"
                spoof_path.write_text(yaml.safe_dump(spoof, sort_keys=False))
                with self.assertRaisesRegex(
                    ValidationError, "policy model_id 'zai-org/GLM-5.3' does not match"
                ):
                    validate_policy_structure(spoof, context="spoof", base_dir=root)
                with self.assertRaisesRegex(
                    ValidationError, "policy model_id 'zai-org/GLM-5.3' does not match"
                ):
                    select("fast_sanity", "")
                spoof_path.unlink()

                # Positive control: policy selecting fp8 variant on GLM-5.3.yaml.
                fp8_pol = _load_yaml(root / "test/ppu/policy/models/glm-5.3.yaml")
                fp8_pol["variant"] = "fp8"
                fp8_pol["tiers"] = {"fast_sanity": fp8_pol["tiers"]["fast_sanity"]}
                fp8_pol_path = root / "test/ppu/policy/models/glm-5.3-fp8.yaml"
                fp8_pol_path.write_text(yaml.safe_dump(fp8_pol, sort_keys=False))
                validate_policy_structure(fp8_pol, context="fp8_pol", base_dir=root)
                fp8_res = resolve_recipe(
                    root / "test/ppu/recipes/zai-org/GLM-5.3.yaml",
                    policy_path=fp8_pol_path,
                    tier="fast_sanity",
                )
                self.assertEqual(fp8_res["model_id"], "zai-org/GLM-5.3")
                self.assertEqual(
                    fp8_res["hf_model_id"],
                    "zai-org/GLM-5.3",
                )

                # Shared-server model_sanity stages must agree on preset.
                bad_ms = _load_yaml(
                    root / "test/ppu/policy/models/deepseek-v4-flash-tp8.yaml"
                )
                bad_ms["tiers"]["model_sanity"]["stages"][1].pop("preset", None)
                with self.assertRaisesRegex(
                    ValidationError, "all shared-server stages must agree on preset"
                ):
                    validate_policy_structure(bad_ms, context="bad_ms", base_dir=root)

    def test_recipe_boundary_and_redaction_counterexamples(self):
        base = _load_yaml(REPO_ROOT / "test/ppu/recipes/Qwen/Qwen3.8-27B.yaml")

        for bad_args, pattern in (
            (["--disable-radix-cache"], "framework runner owns --disable-radix-cache"),
            (["--enable-metrics"], "framework runner owns --enable-metrics"),
            (["--load-format", "dummy"], "framework runner owns --load-format"),
            (
                ["--model-path", "Qwen/Qwen3.8-27B"],
                "framework runner owns --model-path",
            ),
            (["--tp_size", "2"], "canonical hyphenated spelling"),
            (["--enable-dp-attention"], "deprecated flag --enable-dp-attention"),
            (["--mem-fraction-static", "0"], "--mem-fraction-static must be in"),
            (["--mem-fraction-static", "1.2"], "--mem-fraction-static must be in"),
            (["--mem-fraction-static", "nan"], "--mem-fraction-static must be in"),
            (
                ["--json-model-override-args", '{"num_hidden_layers": 2}'],
                "layer override must come from the test policy",
            ),
            (
                ["--disaggregation-ib-device", "mlx5_" + "bond_0"],
                "matched nic_device",
            ),
        ):
            with self.subTest(bad_args=bad_args):
                doc = copy.deepcopy(base)
                doc["model"]["base_args"] = [*doc["model"]["base_args"], *bad_args]
                with self.assertRaisesRegex(ValidationError, pattern):
                    validate_serving_recipe_structure(doc, context="bad_flag")

        for bad_env, pattern in (
            ({"SGLANG_USE_MODELSCOPE": "1"}, "must not be set in recipe"),
            ({"SGLANG_WARMUP_TIMEOUT": "3600"}, "must not be set in recipe"),
            ({"DG_USE_MOE_DYNAMIC_TILE": "1"}, "must be listed in ppu.external_env"),
            ({"SGLANG_MODEL_DIR": "/" + "cpfs/models/demo"}, "matched local_path"),
        ):
            with self.subTest(bad_env=bad_env):
                doc = copy.deepcopy(base)
                doc["model"]["base_env"] = bad_env
                with self.assertRaisesRegex(ValidationError, pattern):
                    validate_serving_recipe_structure(doc, context="bad_env")

    def test_sglang_multinode_ep_and_parallelism_invariants(self):
        glm_path = REPO_ROOT / "test/ppu/recipes/zai-org/GLM-5.3.yaml"
        glm_doc = _load_yaml(glm_path)

        test_ip_a = ".".join(("198", "51", "100", "10"))
        ep_res = resolve_recipe(glm_path, preset="decode_ep")
        self.assertEqual(ep_res["ppu_count"], 32)
        sub_flags, _ = substitute_validation_placeholders(
            ep_res["flags"],
            ep_res["server_env"],
            values={"master_addr": test_ip_a, "master_port": 29600, "node_rank": 3},
        )
        self.assertEqual(
            sub_flags[sub_flags.index("--dist-init-addr") + 1], f"{test_ip_a}:29600"
        )
        self.assertEqual(sub_flags[sub_flags.index("--node-rank") + 1], "3")
        validate_flags_with_parser(
            _sample_sglang_parser(), sub_flags, context="decode_ep_nondefault"
        )

        ipv6_doc = copy.deepcopy(glm_doc)
        ep_args = ipv6_doc["presets"]["decode_ep"]["args"]
        ep_args[ep_args.index("--dist-init-addr") + 1] = "[{master_addr}]:{master_port}"
        validate_serving_recipe_structure(ipv6_doc, context="ipv6_dist_init")

        # Counterexample 1: single_node smuggling multi-node or disagg flags.
        for bad_single_args, pat in (
            (["--nnodes", "4", "--node-rank", "0"], "must not set multi-node flag"),
            (["--disaggregation-mode", "prefill"], "must not set disaggregation flag"),
            (["--kv-transfer-config", "{}"], "must not set disaggregation flag"),
        ):
            bad = copy.deepcopy(glm_doc)
            bad["presets"]["decode"]["args"] = bad_single_args
            with self.assertRaisesRegex(ValidationError, pat):
                validate_serving_recipe_structure(bad, context="bad_single")

        # Counterexample 2: omitting --tp-size 32 on 4x8 decode_ep yields tp=8 != 32.
        no_tp32 = copy.deepcopy(glm_doc)
        no_tp32["presets"]["decode_ep"].pop("tp", None)
        with self.assertRaisesRegex(ValidationError, "must be divisible|must match"):
            validate_serving_recipe_structure(no_tp32, context="no_tp32")

        # Counterexample 3: multi_node_ep without expert parallelism fails closed.
        no_ep = copy.deepcopy(glm_doc)
        ep_a = no_ep["presets"]["decode_ep"]["args"]
        idx_a2a = ep_a.index("--moe-a2a-backend")
        ep_a[idx_a2a + 1] = "none"
        with self.assertRaisesRegex(
            ValidationError, "requires effective expert parallelism"
        ):
            validate_serving_recipe_structure(no_ep, context="no_ep")

        # Counterexample 4: malformed --dist-init-addr (bare host, scheme, path).
        for bad_addr in (
            "{master_addr}",
            "http://{master_addr}:{master_port}",
            "{master_addr}:{master_port}/init",
        ):
            bad = copy.deepcopy(glm_doc)
            args = bad["presets"]["decode_ep"]["args"]
            args[args.index("--dist-init-addr") + 1] = bad_addr
            with self.assertRaisesRegex(
                ValidationError, "missing required placeholder|--dist-init-addr"
            ):
                validate_serving_recipe_structure(bad, context="bad_dist_addr")

        # Counterexample 5: dp_size > 1 with attn_dp_size > 1 or multi-node.
        bad_dp = copy.deepcopy(glm_doc)
        bad_dp["presets"]["decode"]["args"] = [
            "--dp-size",
            "2",
            "--attn-dp-size",
            "2",
        ]
        bad_dp["presets"]["decode"]["topology"]["devices_per_node"] = 16
        with self.assertRaisesRegex(
            ValidationError, "--dp-size .* and --attn-dp-size .* cannot both"
        ):
            validate_serving_recipe_structure(bad_dp, context="bad_dp_attn_dp")

    def test_sglang_mooncake_pd_disagg_and_pr397_1p1d_shape(self):
        glm_path = REPO_ROOT / "test/ppu/recipes/zai-org/GLM-5.3.yaml"
        glm_doc = _load_yaml(glm_path)

        # 1. Non-default Mooncake endpoint substitution on GLM-5.3 pd_prefill / pd_decode.
        kv_ip_a = ".".join(("198", "51", "100", "10"))
        kv_ip_b = ".".join(("198", "51", "100", "20"))
        prefill = resolve_recipe(glm_path, preset="pd_prefill")
        p_flags, p_env = substitute_validation_placeholders(
            prefill["flags"],
            prefill["server_env"],
            values={
                "kv_ip": kv_ip_a,
                "kv_port": 18998,
                "ib_devices": "rdma0,rdma1,rdma2,rdma3",
            },
        )
        self.assertEqual(p_env["SGLANG_HOST_IP"], kv_ip_a)
        self.assertEqual(p_flags[p_flags.index("--disaggregation-mode") + 1], "prefill")
        self.assertEqual(
            p_flags[p_flags.index("--disaggregation-ib-device") + 1],
            "rdma0,rdma1,rdma2,rdma3",
        )
        self.assertEqual(
            int(p_flags[p_flags.index("--disaggregation-bootstrap-port") + 1]), 18998
        )

        decode = resolve_recipe(glm_path, preset="pd_decode")
        d_flags, d_env = substitute_validation_placeholders(
            decode["flags"],
            decode["server_env"],
            values={"kv_ip": kv_ip_b, "ib_devices": "rdma4,rdma5"},
        )
        self.assertEqual(d_env["SGLANG_HOST_IP"], kv_ip_b)
        self.assertEqual(d_flags[d_flags.index("--disaggregation-mode") + 1], "decode")
        self.assertNotIn("--disaggregation-bootstrap-port", d_flags)

        # 2. Positive control for PR #397 migration shape: DeepSeek-V4.1-Flash 4P + 4D 1P1D.
        dsv41_doc = _load_yaml(
            REPO_ROOT / "test/ppu/recipes/deepseek-ai/DeepSeek-V4.1-Flash.yaml"
        )
        dsv41_1p1d = copy.deepcopy(dsv41_doc)
        dsv41_1p1d["variants"] = {"default": dsv41_1p1d["variants"]["default"]}
        dsv41_1p1d["presets"] = {
            "pd_prefill": {
                "hardware": "zhenwu_m890",
                "topology": {
                    "kind": "pd_disagg",
                    "nodes": 1,
                    "devices_per_node": 4,
                    "role": "prefill",
                },
                "tp": 4,
                "args": [
                    "--enable-prefill-cp",
                    "--cp-strategy",
                    "interleave",
                    "--attn-cp-size",
                    "4",
                    "--moe-a2a-backend",
                    "megamoe",
                    "--moe-dense-tp-size",
                    "1",
                    "--disaggregation-mode",
                    "prefill",
                    "--disaggregation-transfer-backend",
                    "mooncake",
                    "--disaggregation-ib-device",
                    "{ib_devices}",
                    "--disaggregation-bootstrap-port",
                    "{kv_port}",
                    "--json-model-override-args",
                    '{"vision_n_layers":0}',
                ],
                "env": {
                    "MC_NUM_QP_PER_EP": "4",
                    "MOONCAKE_PROTOCOL": "rdma",
                    "SGLANG_HOST_IP": "{kv_ip}",
                },
            },
            "pd_decode": {
                "hardware": "zhenwu_m890",
                "topology": {
                    "kind": "pd_disagg",
                    "nodes": 1,
                    "devices_per_node": 4,
                    "role": "decode",
                },
                "tp": 4,
                "args": [
                    "--attn-dp-size",
                    "4",
                    "--enable-dp-lm-head",
                    "--moe-a2a-backend",
                    "megamoe",
                    "--moe-dense-tp-size",
                    "1",
                    "--disaggregation-mode",
                    "decode",
                    "--disaggregation-transfer-backend",
                    "mooncake",
                    "--disaggregation-ib-device",
                    "{ib_devices}",
                    "--json-model-override-args",
                    '{"vision_n_layers":0}',
                ],
                "env": {
                    "MC_NUM_QP_PER_EP": "4",
                    "MOONCAKE_PROTOCOL": "rdma",
                    "SGLANG_HOST_IP": "{kv_ip}",
                },
            },
        }
        with tempfile.TemporaryDirectory() as tmp:
            rec_file = Path(tmp) / "DeepSeek-V4.1-Flash-1P1D.yaml"
            rec_file.write_text(yaml.safe_dump(dsv41_1p1d, sort_keys=False))
            rep = validate_paths(
                [rec_file],
                sglang_parser_mode="required",
                parser=_sample_sglang_parser(),
            )
            self.assertEqual(rep["checked_combinations"], 3)
            self.assertEqual(
                resolve_recipe(rec_file, preset="pd_prefill")["ppu_count"], 4
            )
            self.assertEqual(
                resolve_recipe(rec_file, preset="pd_decode")["ppu_count"], 4
            )

        # 3. PD counterexamples: unpaired slot, vLLM dead wiring, decode bootstrap port, role mismatch.
        unpaired = copy.deepcopy(glm_doc)
        unpaired["presets"].pop("pd_decode")
        with self.assertRaisesRegex(ValidationError, "must be declared as a pair"):
            validate_serving_recipe_structure(unpaired, context="unpaired")

        vllm_env = copy.deepcopy(glm_doc)
        vllm_env["presets"]["pd_decode"]["env"]["VLLM_HOST_IP"] = "{kv_ip}"
        with self.assertRaisesRegex(ValidationError, "does not read VLLM_HOST_IP"):
            validate_serving_recipe_structure(vllm_env, context="vllm_env")

        decode_port = copy.deepcopy(glm_doc)
        decode_port["presets"]["pd_decode"]["args"].extend(
            ["--disaggregation-bootstrap-port", "{kv_port}"]
        )
        with self.assertRaisesRegex(
            ValidationError, "pd_decode must not set --disaggregation-bootstrap-port"
        ):
            validate_serving_recipe_structure(decode_port, context="decode_port")

        wrong_role = copy.deepcopy(glm_doc)
        d_args = wrong_role["presets"]["pd_decode"]["args"]
        d_args[d_args.index("--disaggregation-mode") + 1] = "prefill"
        with self.assertRaisesRegex(
            ValidationError, "requires --disaggregation-mode='decode'"
        ):
            validate_serving_recipe_structure(wrong_role, context="wrong_role")

    def test_single_node_selector_skips_multinode_pd_810e_and_oversized_policies(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shutil.copytree(REPO_ROOT / "test/ppu", root / "test/ppu")
            base_pol = _load_yaml(root / "test/ppu/policy/models/glm-5.3.yaml")
            base_pol["tiers"] = {"fast_sanity": base_pol["tiers"]["fast_sanity"]}

            # Add 16-card M890 preset, TP1 M890 preset, and 810E w8a8_int8 variant for selector testing.
            glm_rec_path = root / "test/ppu/recipes/zai-org/GLM-5.3.yaml"
            glm_doc = _load_yaml(glm_rec_path)
            glm_doc["variants"]["w8a8_int8"] = {
                "precision": "w8a8_int8",
                "hardware": "zhenwu_810e",
                "topology": {
                    "kind": "single_node",
                    "nodes": 1,
                    "devices_per_node": 16,
                },
                "assets": {
                    "model": "glm-5.3-w8a8-int8",
                    "tokenizer": "glm-5.3-w8a8-int8",
                },
                "hf_model_id": "T-HEAD/GLM-5.3-W8A8-INT8",
                "golden_model_key": "glm_5_3_w8a8_int8",
                "served_name": "glm-5.3-w8a8-int8",
                "extra_args": ["--tp-size", "16"],
            }
            glm_doc["presets"]["tp8"] = {
                "hardware": "zhenwu_m890",
                "topology": {"kind": "single_node", "nodes": 1, "devices_per_node": 16},
                "tp": 16,
            }
            glm_doc["presets"]["eval_longctx"] = {
                "hardware": "zhenwu_m890",
                "topology": {"kind": "single_node", "nodes": 1, "devices_per_node": 1},
                "tp": 1,
            }
            glm_rec_path.write_text(yaml.safe_dump(glm_doc, sort_keys=False))

            extra_policies = {
                "glm-5.3-decode-ep": {"preset": "decode_ep"},
                "glm-5.3-pd-prefill": {"preset": "pd_prefill"},
                "glm-5.3-810e": {
                    "hardware": "zhenwu_810e",
                    "variant": "w8a8_int8",
                    "preset": None,
                },
                "glm-5.3-tp16": {"preset": "tp8"},
                "glm-5.3-tp1": {"preset": "eval_longctx"},
            }
            for slug, overrides in extra_policies.items():
                pol = copy.deepcopy(base_pol)
                if "hardware" in overrides:
                    pol["hardware"] = overrides["hardware"]
                if "variant" in overrides:
                    pol["variant"] = overrides["variant"]
                if overrides.get("hardware") == "zhenwu_810e":
                    pol["tiers"]["fast_sanity"]["pr_default"] = False
                if overrides["preset"] is None:
                    pol["tiers"]["fast_sanity"].pop("preset", None)
                else:
                    pol["tiers"]["fast_sanity"]["preset"] = overrides["preset"]
                (root / f"test/ppu/policy/models/{slug}.yaml").write_text(
                    yaml.safe_dump(pol, sort_keys=False)
                )

            with (
                patch("ppu_recipe.REPO_ROOT", root),
                patch("recipe_select.REPO_ROOT", root),
            ):
                auto_selected = select("fast_sanity", "", hardware="zhenwu_m890")[
                    "include"
                ]
                self.assertEqual(len(auto_selected), 15)
                auto_keys = {item["model"] for item in auto_selected}
                for slug in extra_policies:
                    self.assertNotIn(slug, auto_keys)

                with self.assertRaisesRegex(
                    ValueError, "requires topology 'multi_node_ep'"
                ):
                    select("fast_sanity", "glm-5.3-decode-ep", hardware="zhenwu_m890")
                with self.assertRaisesRegex(
                    ValueError, "requires topology 'pd_disagg'"
                ):
                    select("fast_sanity", "glm-5.3-pd-prefill", hardware="zhenwu_m890")
                with self.assertRaisesRegex(
                    ValueError, "targets hardware 'zhenwu_810e'"
                ):
                    select("fast_sanity", "glm-5.3-810e", hardware="zhenwu_m890")
                with self.assertRaisesRegex(
                    ValueError, "requires 16 devices, exceeding single-node"
                ):
                    select("fast_sanity", "glm-5.3-tp16", hardware="zhenwu_m890")
                with self.assertRaisesRegex(
                    ValueError, "unsupported cluster topology for policy glm-5.3-tp1"
                ):
                    select("fast_sanity", "glm-5.3-tp1", hardware="zhenwu_m890")
                with self.assertRaisesRegex(
                    ValueError, "unsupported cluster topology for policy glm-5.3-tp1"
                ):
                    cluster_width(
                        root / "test/ppu/policy/models/glm-5.3-tp1.yaml",
                        "fast_sanity",
                        max_devices=8,
                    )

                admitted = select("fast_sanity", "glm-5.3-tp16", max_devices=16)[
                    "include"
                ]
                self.assertEqual(admitted, [{"model": "glm-5.3-tp16", "ppu_count": 16}])

    def test_runner_binds_effective_variant_checkpoint_assets_and_revision(self):
        rev_mxfp4 = "a" * 40
        rev_fp8 = "b" * 40
        base_glm = _load_yaml(REPO_ROOT / "test/ppu/recipes/zai-org/GLM-5.3.yaml")
        mxfp4_id = base_glm["ppu"]["hf_model_id"]
        fp8_id = base_glm["variants"]["fp8"]["hf_model_id"]
        mxfp4_asset = base_glm["ppu"]["assets"]["model"]
        fp8_asset = base_glm["variants"]["fp8"]["assets"]["model"]
        fp8_golden = base_glm["variants"]["fp8"]["golden_model_key"]

        def _make_snapshot(cache_root: Path, repo_id: str, revision: str) -> Path:
            folder = f"models--{repo_id.replace('/', '--')}"
            repo_dir = cache_root / folder
            (repo_dir / "refs").mkdir(parents=True, exist_ok=True)
            (repo_dir / "refs/main").write_text(revision)
            snap = repo_dir / "snapshots" / revision
            snap.mkdir(parents=True, exist_ok=True)
            for name in ("config.json", "tokenizer.json"):
                (snap / name).write_text("{}")
            (snap / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {"w": "weight.safetensors"}})
            )
            (snap / "weight.safetensors").write_bytes(b"fixture")
            return snap.resolve()

        for inherit_assets in (False, True):
            with (
                self.subTest(inherit_assets=inherit_assets),
                tempfile.TemporaryDirectory() as tmp,
            ):
                root = Path(tmp)
                shutil.copytree(REPO_ROOT / "test/ppu", root / "test/ppu")
                cache_root = root / "hf_cache"
                snap_mxfp4 = _make_snapshot(cache_root, mxfp4_id, rev_mxfp4)
                snap_fp8 = _make_snapshot(cache_root, fp8_id, rev_fp8)
                snapshots = {
                    (mxfp4_id, rev_mxfp4): str(snap_mxfp4),
                    (fp8_id, rev_fp8): str(snap_fp8),
                }

                glm_rec_path = root / "test/ppu/recipes/zai-org/GLM-5.3.yaml"
                if inherit_assets:
                    glm_doc = _load_yaml(glm_rec_path)
                    glm_doc["variants"]["fp8"].pop("assets", None)
                    glm_doc["variants"]["fp8"]["allow_shared_fields"] = ["assets"]
                    glm_rec_path.write_text(yaml.safe_dump(glm_doc, sort_keys=False))

                pol = _load_yaml(root / "test/ppu/policy/models/glm-5.3.yaml")
                pol["variant"] = "fp8"
                pol["tiers"] = {"fast_sanity": pol["tiers"]["fast_sanity"]}
                pol_path = root / "test/ppu/policy/models/glm-5.3-fp8.yaml"
                pol_path.write_text(yaml.safe_dump(pol, sort_keys=False))

                results_dir = root / "artifacts/results"
                results_dir.mkdir(parents=True)
                captured_configs = []

                @contextlib.contextmanager
                def fake_server(config, label, result_dict, timeout):
                    captured_configs.append((config, label, timeout))
                    result_dict["cold_start_s"] = 0.5
                    yield

                def fake_download(*, repo_id, revision, cache_dir, local_files_only):
                    self.assertTrue(local_files_only)
                    self.assertEqual(Path(cache_dir), cache_root)
                    return snapshots[(repo_id, revision)]

                fake_hf_modules = {
                    "huggingface_hub": SimpleNamespace(snapshot_download=fake_download),
                    "huggingface_hub.file_download": SimpleNamespace(
                        repo_folder_name=lambda *, repo_id, repo_type: (
                            f"models--{repo_id.replace('/', '--')}"
                        )
                    ),
                    "huggingface_hub.utils": SimpleNamespace(
                        validate_repo_id=lambda repo_id: None
                    ),
                }
                clean_env = {
                    k: v
                    for k, v in os.environ.items()
                    if k
                    not in {
                        "PPU_CI_HF_MODEL_REVISION",
                        "PPU_RECIPE_CONTAINER_MODEL",
                    }
                }
                clean_env.update(
                    {
                        "PPU_CI_HF_CACHE_ROOT": str(cache_root),
                        "HF_HUB_CACHE": str(cache_root),
                        "RECIPE_PPU_COUNT": "8",
                    }
                )
                with (
                    patch.dict(os.environ, clean_env, clear=True),
                    patch.dict(sys.modules, fake_hf_modules),
                    patch("ppu_recipe.REPO_ROOT", root),
                    patch("recipe_select.REPO_ROOT", root),
                    patch("recipe_runner.REPO_ROOT", root),
                    patch("recipe_runner.RESULTS", results_dir),
                    patch("recipe_runner.phase"),
                    patch("recipe_runner.server", side_effect=fake_server),
                    patch("recipe_runner.probes") as mock_probes,
                ):
                    admitted = select("fast_sanity", "glm-5.3-fp8")["include"]
                    self.assertEqual(
                        admitted, [{"model": "glm-5.3-fp8", "ppu_count": 8}]
                    )
                    summary = run(pol_path, "fast_sanity", 1.0)
                    mock_probes.assert_called_once()
                    self.assertEqual(len(captured_configs), 1)
                    cfg, _, _ = captured_configs[0]
                    self.assertEqual(cfg["variant"], "fp8")
                    self.assertEqual(cfg["hf_model_id"], fp8_id)
                    self.assertEqual(cfg["golden_model_key"], fp8_golden)
                    self.assertEqual(cfg["resolved_model"], str(snap_fp8))
                    self.assertEqual(cfg["resolved_tokenizer"], str(snap_fp8))
                    self.assertNotEqual(cfg["resolved_model"], str(snap_mxfp4))
                    argv = cfg["argv"]
                    self.assertEqual(
                        argv[argv.index("--model-path") + 1], str(snap_fp8)
                    )
                    self.assertEqual(
                        argv[argv.index("--tokenizer-path") + 1], str(snap_fp8)
                    )
                    assets_written = json.loads(
                        (results_dir.parent / "assets.json").read_text()
                    )
                    expected_asset_key = mxfp4_asset if inherit_assets else fp8_asset
                    self.assertEqual(
                        assets_written, {expected_asset_key: str(snap_fp8)}
                    )
                    expected_fp8_digest = resolve_recipe(
                        glm_rec_path,
                        policy_path=pol_path,
                        tier="fast_sanity",
                        assets_map_path=results_dir.parent / "assets.json",
                        served_model_name="recipe-model",
                        cache_revision=rev_fp8,
                    )["config_digest"]
                    wrong_mxfp4_digest = resolve_recipe(
                        glm_rec_path,
                        policy_path=pol_path,
                        tier="fast_sanity",
                        assets_map_path=results_dir.parent / "assets.json",
                        served_model_name="recipe-model",
                        cache_revision=rev_mxfp4,
                    )["config_digest"]
                    self.assertEqual(summary["config_digest"], expected_fp8_digest)
                    self.assertNotEqual(summary["config_digest"], wrong_mxfp4_digest)

                    # Legacy single-host PPU_RECIPE_CONTAINER_MODEL mount rejects variant overrides.
                    with patch.dict(
                        os.environ,
                        {
                            "PPU_RECIPE_CONTAINER_MODEL": str(snap_mxfp4),
                            "RECIPE_PPU_COUNT": "8",
                        },
                        clear=True,
                    ):
                        with self.assertRaisesRegex(
                            ValueError,
                            "container model mount only supports the default recipe checkpoint",
                        ):
                            run(pol_path, "fast_sanity", 1.0)

    def test_exact_topology_placeholder_identity_and_per_gpu_ib_map(self):
        glm_doc = _load_yaml(REPO_ROOT / "test/ppu/recipes/zai-org/GLM-5.3.yaml")

        # 1. --node-rank "{node_rank}0" or prefixed rank must fail closed.
        for bad_rank in ("{node_rank}0", "0{node_rank}", "rank-{node_rank}"):
            bad = copy.deepcopy(glm_doc)
            args = bad["presets"]["decode_ep"]["args"]
            args[args.index("--node-rank") + 1] = bad_rank
            with self.assertRaisesRegex(
                ValidationError,
                "numeric topology placeholder|--node-rank to be exact",
            ):
                validate_serving_recipe_structure(bad, context="bad_rank")

        # 2. Multi-node rank substitution preserves exact identity for all ranks 0..3.
        ep_resolved = resolve_recipe(
            REPO_ROOT / "test/ppu/recipes/zai-org/GLM-5.3.yaml", preset="decode_ep"
        )
        for expected_rank in range(4):
            sub_flags, _ = substitute_validation_placeholders(
                ep_resolved["flags"],
                ep_resolved["server_env"],
                values={"node_rank": expected_rank},
            )
            self.assertEqual(
                sub_flags[sub_flags.index("--node-rank") + 1], str(expected_rank)
            )

        # 3. --dist-init-addr digit concatenation or prefix must fail; IPv6 bracket form passes.
        for bad_addr in (
            "{master_addr}:{master_port}0",
            "prefix-{master_addr}:{master_port}",
        ):
            bad = copy.deepcopy(glm_doc)
            args = bad["presets"]["decode_ep"]["args"]
            args[args.index("--dist-init-addr") + 1] = bad_addr
            with self.assertRaisesRegex(
                ValidationError,
                "numeric topology placeholder|--dist-init-addr to be exact",
            ):
                validate_serving_recipe_structure(bad, context="bad_dist")

        ipv6_ok = copy.deepcopy(glm_doc)
        ep_args = ipv6_ok["presets"]["decode_ep"]["args"]
        ep_args[ep_args.index("--dist-init-addr") + 1] = "[{master_addr}]:{master_port}"
        validate_serving_recipe_structure(ipv6_ok, context="ipv6_dist")

        # 4. PD placeholder exactness: SGLANG_HOST_IP, bootstrap port, and IB device map.
        bad_ip = copy.deepcopy(glm_doc)
        bad_ip["presets"]["pd_prefill"]["env"]["SGLANG_HOST_IP"] = "host-{kv_ip}"
        with self.assertRaisesRegex(
            ValidationError, "SGLANG_HOST_IP to be exact '\\{kv_ip\\}'"
        ):
            validate_serving_recipe_structure(bad_ip, context="bad_kv_ip")

        bad_port = copy.deepcopy(glm_doc)
        p_args = bad_port["presets"]["pd_prefill"]["args"]
        p_args[p_args.index("--disaggregation-bootstrap-port") + 1] = "{kv_port}0"
        with self.assertRaisesRegex(
            ValidationError,
            "numeric topology placeholder|--disaggregation-bootstrap-port to be exact",
        ):
            validate_serving_recipe_structure(bad_port, context="bad_kv_port")

        for bad_ib in (
            "nic_{ib_devices}",
            '{"0":"rdma0","1":"{ib_devices}"}',
            '{"0":"{ib_devices}","1":"{ib_devices}"}',
            '{"gpu0":"{ib_devices}"}',
        ):
            bad_ib_doc = copy.deepcopy(glm_doc)
            ib_args = bad_ib_doc["presets"]["pd_prefill"]["args"]
            ib_args[ib_args.index("--disaggregation-ib-device") + 1] = bad_ib
            with self.assertRaisesRegex(
                ValidationError,
                "--disaggregation-ib-device|missing required placeholder",
            ):
                validate_serving_recipe_structure(bad_ib_doc, context="bad_ib")

        per_gpu_ib = copy.deepcopy(glm_doc)
        ib_args = per_gpu_ib["presets"]["pd_prefill"]["args"]
        ib_args[ib_args.index("--disaggregation-ib-device") + 1] = json.dumps(
            {str(gpu_id): "{ib_devices}" for gpu_id in range(8)},
            separators=(",", ":"),
        )
        validate_serving_recipe_structure(per_gpu_ib, context="per_gpu_ib")

    def test_cluster_revision_pin_applies_only_to_default_mxfp4_variant(self):
        from recipe_cluster_config import PINNED_MODEL_REVISION_SPECS

        rev_mxfp4 = "c" * 40
        rev_fp8 = "b" * 40
        base_glm = _load_yaml(REPO_ROOT / "test/ppu/recipes/zai-org/GLM-5.3.yaml")
        base_dsv4 = _load_yaml(
            REPO_ROOT / "test/ppu/recipes/deepseek-ai/DeepSeek-V4-Flash.yaml"
        )
        mxfp4_id = base_glm["ppu"]["hf_model_id"]
        fp8_id = base_glm["variants"]["fp8"]["hf_model_id"]
        self.assertEqual(
            PINNED_MODEL_REVISION_SPECS["glm-5.3"],
            ("PPU_CI_GLM53_MODEL_REVISION", mxfp4_id),
        )
        self.assertEqual(
            PINNED_MODEL_REVISION_SPECS["deepseek-v4-flash"],
            ("PPU_CI_DSV4_FLASH_MODEL_REVISION", base_dsv4["ppu"]["hf_model_id"]),
        )

        if not all(shutil.which(tool) for tool in ("jq", "sha256sum")):
            return

        # End-to-end launcher (stdlib-only python3 without PyYAML) -> USER_ENV_JSON -> worker run()
        # across all YAML representations (quoted key, flow JSON recipe, dual-level HF ID replacement,
        # plus default MXFP4 positive control).
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            workspace = root / "checkout"
            staging = root / "staging"
            retained = root / "retained"
            tools = root / "bin"
            cache_root = root / "cache"
            backend = workspace / ".ppu-infra/cluster-run/scripts"
            payloads = workspace / "wheels"
            for folder in (staging, retained, tools, cache_root, backend, payloads):
                folder.mkdir(parents=True)
            retained.chmod(0o700)
            scripts = workspace / "scripts/ci/ppu"
            shutil.copytree(REPO_ROOT / "scripts/ci/ppu", scripts)
            shutil.copytree(REPO_ROOT / "test/ppu", workspace / "test/ppu")

            for repo_id, rev in ((mxfp4_id, rev_mxfp4), (fp8_id, rev_fp8)):
                repo_dir = cache_root / f"models--{repo_id.replace('/', '--')}"
                (repo_dir / "refs").mkdir(parents=True, exist_ok=True)
                (repo_dir / "refs/main").write_text(rev)
                snap = repo_dir / "snapshots" / rev
                snap.mkdir(parents=True, exist_ok=True)
                for name in ("config.json", "tokenizer.json"):
                    (snap / name).write_text("{}")
                (snap / "model.safetensors.index.json").write_text(
                    json.dumps({"weight_map": {"w": "weight.safetensors"}})
                )
                (snap / "weight.safetensors").write_bytes(b"fixture")

            expected_mxfp4_snap = str(
                (
                    cache_root
                    / f"models--{mxfp4_id.replace('/', '--')}"
                    / "snapshots"
                    / rev_mxfp4
                ).resolve()
            )
            expected_fp8_snap = str(
                (
                    cache_root
                    / f"models--{fp8_id.replace('/', '--')}"
                    / "snapshots"
                    / rev_fp8
                ).resolve()
            )

            result_fixture = dict(fast_result(), model="glm-5.3")
            (scripts / "recipe_bundle.py").write_text("# Verified separately\n")
            (payloads / "recipe-manifest.json").write_text(
                json.dumps({"recipe_tree_sha256": result_fixture["recipe_tree_sha256"]})
            )
            (workspace / "fixture.json").write_text(
                json.dumps(
                    {
                        "outcome": "pass",
                        "parser_checked": True,
                        "sse_verified": True,
                        "cold_start_s": 3.0,
                        "queue_s": 0,
                        "layer_override": None,
                        "config_digest": result_fixture["config_digest"],
                    }
                )
            )
            (tools / "git").write_text(
                f'#!/bin/bash\ncase "$1" in -C) echo {BACKEND_SHA};; '
                f"*) echo {result_fixture['source_sha']};; esac\n"
            )
            # Wrap python3 with -S to prove run_recipe_cluster.sh requires zero third-party site-packages.
            (tools / "python3").write_text(
                f'#!/bin/bash\nexec "{sys.executable}" -S "$@"\n'
            )
            kube_content = json.dumps(
                {
                    "status": {
                        "containerStatuses": [
                            {
                                "name": "worker",
                                "imageID": "docker-pullable://registry.internal/team/sglang"
                                + result_fixture["runtime_image"],
                            }
                        ]
                    }
                }
            )
            (tools / "kubectl").write_text(
                f"#!/bin/bash\nif [[ \"$*\" == *'get pod '* ]]; then echo '{kube_content}'; fi\n"
            )
            (tools / "timeout").write_text('#!/bin/bash\nshift\nexec "$@"\n')
            for tool in tools.iterdir():
                tool.chmod(0o700)
            captured_env_file = root / "captured-user-env.json"
            (backend / "submit.sh").write_text(
                f'printf "%s" "$USER_ENV_JSON" > "{captured_env_file}"\n'
                'printf "job_status=scheduled\\nstart_time=1\\ndeadline=2\\nqueue_duration_seconds=4\\n" >> "$GITHUB_OUTPUT"\n'
            )
            (backend / "monitor.sh").write_text(
                'mkdir -p "$PPU_CI_WORKER_ARTIFACT_DIR/results"\n'
                'cp fixture.json "$PPU_CI_WORKER_ARTIFACT_DIR/results/summary.json"\n'
                'echo job_status=succeeded >> "$GITHUB_OUTPUT"\n'
            )
            (backend / "cleanup.sh").write_text(
                'unlink "$SOURCE_STAGE_DIR"\nrmdir "$(dirname "$SOURCE_STAGE_DIR")"\n'
            )
            export_env = {
                **os.environ,
                "PATH": os.pathsep.join((str(tools), os.environ["PATH"])),
                "TIER": "fast_sanity",
                "MODEL_KEY": "glm-5.3",
                "RECIPE_PPU_COUNT": "8",
                "GITHUB_OUTPUT": str(root / "gha-output"),
                "PPU_PUBLIC_SUMMARY": str(root / "gha-summary"),
                "GITHUB_WORKSPACE": str(workspace),
                "RUNNER_TEMP": str(root / "runner-temp"),
                "GITHUB_RUN_ID": "88",
                "GITHUB_RUN_ATTEMPT": "1",
                "PPU_CI_K8S_CONFIG_SHA256": "",
                "PPU_CI_K8S_LOADED_CONFIG_SHA256": "",
                "PPU_CI_PRIVATE_RESULTS_ROOT": str(retained),
                "PPU_CI_K8S_PRIVATE_WORKER_ROOT": str(retained),
                "PPU_CI_K8S_STAGE_ROOT": str(staging),
                "PPU_CI_SOURCE_SHA": result_fixture["source_sha"],
                "PPU_CI_JIT_ROOT": str(root / "jit"),
                "PPU_CI_HF_CACHE_ROOT": str(cache_root),
                "PPU_CI_GLM53_MODEL_REVISION": rev_mxfp4,
                "PPU_CI_K8S_RUNTIME_DIGEST": "registry.internal/team/sglang"
                + result_fixture["runtime_image"],
            }

            proc = subprocess.run(
                ["bash", str(scripts / "run_recipe_cluster.sh")],
                cwd=workspace,
                env=export_env,
                capture_output=True,
                text=True,
                timeout=20,
            )
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            user_env = json.loads(captured_env_file.read_text())
            self.assertEqual(user_env["PPU_CI_HF_MODEL_REVISION"], rev_mxfp4)
            self.assertEqual(user_env["PPU_CI_HF_MODEL_REVISION_REPO"], mxfp4_id)

            fake_hf = {
                "huggingface_hub": SimpleNamespace(
                    snapshot_download=lambda *, repo_id, revision, cache_dir, local_files_only: (
                        str(
                            (
                                Path(cache_dir)
                                / f"models--{repo_id.replace('/', '--')}"
                                / "snapshots"
                                / revision
                            ).resolve(strict=True)
                        )
                    )
                ),
                "huggingface_hub.file_download": SimpleNamespace(
                    repo_folder_name=lambda *, repo_id, repo_type: (
                        f"models--{repo_id.replace('/', '--')}"
                    )
                ),
                "huggingface_hub.utils": SimpleNamespace(
                    validate_repo_id=lambda repo_id: None
                ),
            }

            pol_path = workspace / "test/ppu/policy/models/glm-5.3.yaml"
            rec_path = workspace / "test/ppu/recipes/zai-org/GLM-5.3.yaml"
            orig_pol = _load_yaml(pol_path)
            orig_pol["tiers"] = {"fast_sanity": orig_pol["tiers"]["fast_sanity"]}
            orig_rec = _load_yaml(rec_path)

            def _run_worker(case_name: str):
                worker_results = root / f"worker-{case_name}/results"
                worker_results.mkdir(parents=True, exist_ok=True)
                captured_cfgs = []

                @contextlib.contextmanager
                def fake_server(config, label, result_dict, timeout):
                    captured_cfgs.append(config)
                    result_dict["cold_start_s"] = 0.25
                    yield

                worker_env = {**user_env, "HF_HUB_CACHE": str(cache_root)}
                with (
                    patch.dict(os.environ, worker_env, clear=True),
                    patch.dict(sys.modules, fake_hf),
                    patch("ppu_recipe.REPO_ROOT", workspace),
                    patch("recipe_runner.REPO_ROOT", workspace),
                    patch("recipe_runner.RESULTS", worker_results),
                    patch("recipe_runner.phase"),
                    patch("recipe_runner.server", side_effect=fake_server),
                    patch("recipe_runner.probes"),
                ):
                    summary = run(pol_path, "fast_sanity", 0.0)
                self.assertEqual(summary["outcome"], "pass")
                self.assertEqual(len(captured_cfgs), 1)
                return captured_cfgs[0], summary

            # Case 0: Default MXFP4 policy keeps pinned MXFP4 snapshot.
            pol_path.write_text(yaml.safe_dump(orig_pol, sort_keys=False))
            rec_path.write_text(yaml.safe_dump(orig_rec, sort_keys=False))
            cfg0, _ = _run_worker("default")
            self.assertEqual(cfg0["hf_model_id"], mxfp4_id)
            self.assertEqual(cfg0["resolved_model"], expected_mxfp4_snap)

            # Case 1: Quoted "variant": fp8 key in block YAML.
            pol_path.write_text(
                '"variant": fp8\n' + yaml.safe_dump(orig_pol, sort_keys=False)
            )
            cfg1, _ = _run_worker("quoted_key")
            self.assertEqual(cfg1["hf_model_id"], fp8_id)
            self.assertEqual(cfg1["resolved_model"], expected_fp8_snap)

            # Case 2: Full JSON/flow recipe overriding variants.default.hf_model_id.
            pol_path.write_text(yaml.safe_dump(orig_pol, sort_keys=False))
            flow_rec = copy.deepcopy(orig_rec)
            flow_rec["variants"]["default"]["hf_model_id"] = fp8_id
            flow_rec["variants"]["fp8"]["allow_shared_fields"] = ["hf_model_id"]
            rec_path.write_text(json.dumps(flow_rec))
            cfg2, _ = _run_worker("json_recipe")
            self.assertEqual(cfg2["hf_model_id"], fp8_id)
            self.assertEqual(cfg2["resolved_model"], expected_fp8_snap)

            # Case 3: Both ppu.hf_model_id and variants.default.hf_model_id replaced with FP8.
            dual_rec = copy.deepcopy(orig_rec)
            dual_rec["ppu"]["hf_model_id"] = fp8_id
            dual_rec["variants"]["default"]["hf_model_id"] = fp8_id
            dual_rec["variants"]["fp8"]["allow_shared_fields"] = ["hf_model_id"]
            rec_path.write_text(yaml.safe_dump(dual_rec, sort_keys=False))
            cfg3, _ = _run_worker("dual_hf_id")
            self.assertEqual(cfg3["hf_model_id"], fp8_id)
            self.assertEqual(cfg3["resolved_model"], expected_fp8_snap)

    def test_review_regressions_canonical_topology_pd_pairs_rank_ranges_and_digests(
        self,
    ):
        glm_path = REPO_ROOT / "test/ppu/recipes/zai-org/GLM-5.3.yaml"
        glm_doc = _load_yaml(glm_path)

        # 1. Canonical preset -> topology mapping (decode_ep must not inherit single_node).
        bad_decode_ep = copy.deepcopy(glm_doc)
        bad_decode_ep["presets"]["decode_ep"] = {"hardware": "zhenwu_m890", "tp": 8}
        with self.assertRaisesRegex(
            ValidationError, "preset 'decode_ep' requires topology.kind='multi_node_ep'"
        ):
            validate_serving_recipe_structure(bad_decode_ep, context="bad_decode_ep")

        for single_slot in ("prefill", "decode"):
            bad_single_slot = copy.deepcopy(glm_doc)
            bad_single_slot["presets"][single_slot] = copy.deepcopy(
                glm_doc["presets"]["decode_ep"]
            )
            with self.assertRaisesRegex(ValidationError, "single_node"):
                validate_serving_recipe_structure(
                    bad_single_slot, context=f"bad_{single_slot}"
                )

        # 2. Paired PD disagg: disjoint variants, wire mismatches, and fake prefill backend.
        disjoint_pd = copy.deepcopy(glm_doc)
        disjoint_pd["presets"]["pd_prefill"]["variants"] = ["default"]
        disjoint_pd["presets"]["pd_decode"]["variants"] = ["fp8"]
        with self.assertRaisesRegex(
            ValidationError,
            "pd_prefill and pd_decode must resolve to identical \\(variant, hardware\\) targets",
        ):
            validate_serving_recipe_structure(disjoint_pd, context="disjoint_pd")

        # DSA model normalization: omitted, 64, and 128 all normalize to 64 * index_kpool on SAIL.
        dsa_omitted_page = copy.deepcopy(glm_doc)
        dsa_omitted_page["presets"]["pd_decode"]["remove_args"] = ["--page-size"]
        validate_serving_recipe_structure(dsa_omitted_page, context="dsa_omitted_page")

        dsa_128_page = copy.deepcopy(glm_doc)
        dsa_128_page["presets"]["pd_decode"]["args"] = [
            *dsa_128_page["presets"]["pd_decode"]["args"],
            "--page-size",
            "128",
        ]
        validate_serving_recipe_structure(dsa_128_page, context="dsa_128_page")

        bad_dsa_kpool = copy.deepcopy(glm_doc)
        bad_dsa_kpool["presets"]["pd_decode"]["json_args"] = {
            "--json-model-override-args": {"index_kpool": 2}
        }
        with self.assertRaisesRegex(ValidationError, "--page-size mismatch"):
            validate_serving_recipe_structure(bad_dsa_kpool, context="bad_dsa_kpool")

        # Non-DSA models still reject raw or omitted page-size mismatches.
        dsv41_doc = _load_yaml(
            REPO_ROOT / "test/ppu/recipes/deepseek-ai/DeepSeek-V4.1-Flash.yaml"
        )
        non_dsa_pd = copy.deepcopy(dsv41_doc)
        non_dsa_pd["presets"] = {
            "pd_prefill": copy.deepcopy(glm_doc["presets"]["pd_prefill"]),
            "pd_decode": copy.deepcopy(glm_doc["presets"]["pd_decode"]),
        }
        non_dsa_pd["presets"]["pd_prefill"]["select"] = {"features": {}}
        non_dsa_pd["presets"]["pd_decode"]["select"] = {"features": {}}
        bad_non_dsa_page = copy.deepcopy(non_dsa_pd)
        bad_non_dsa_page["presets"]["pd_decode"]["args"] = [
            *bad_non_dsa_page["presets"]["pd_decode"]["args"],
            "--page-size",
            "128",
        ]
        with self.assertRaisesRegex(ValidationError, "--page-size mismatch"):
            validate_serving_recipe_structure(
                bad_non_dsa_page, context="bad_non_dsa_page"
            )
        omitted_non_dsa_page = copy.deepcopy(non_dsa_pd)
        omitted_non_dsa_page["presets"]["pd_decode"]["remove_args"] = ["--page-size"]
        with self.assertRaisesRegex(ValidationError, "--page-size mismatch"):
            validate_serving_recipe_structure(
                omitted_non_dsa_page, context="omitted_non_dsa_page"
            )

        bad_kv_dtype = copy.deepcopy(glm_doc)
        bad_kv_dtype["presets"]["pd_decode"]["args"] = [
            *bad_kv_dtype["presets"]["pd_decode"]["args"],
            "--kv-cache-dtype",
            "fp8_e5m2",
        ]
        with self.assertRaisesRegex(ValidationError, "--kv-cache-dtype mismatch"):
            validate_serving_recipe_structure(bad_kv_dtype, context="bad_pd_kv_dtype")

        bad_backend = copy.deepcopy(glm_doc)
        d_args = bad_backend["presets"]["pd_decode"]["args"]
        d_args[d_args.index("--disaggregation-transfer-backend") + 1] = "nixl"
        with self.assertRaisesRegex(
            ValidationError, "must use the same --disaggregation-transfer-backend"
        ):
            validate_serving_recipe_structure(bad_backend, context="bad_pd_backend")

        fake_prefill = copy.deepcopy(glm_doc)
        for role in ("pd_prefill", "pd_decode"):
            r_args = fake_prefill["presets"][role]["args"]
            r_args[r_args.index("--disaggregation-transfer-backend") + 1] = "fake"
        with self.assertRaisesRegex(
            ValidationError, "pd_prefill does not support .* 'fake'"
        ):
            validate_serving_recipe_structure(fake_prefill, context="fake_prefill")

        # 3. Multi-node per-node TP/PP rank range validation (3x8 TP12xPP2 rejected; TP8xPP3 passes).
        bad_tp12_pp2 = copy.deepcopy(glm_doc)
        bad_tp12_pp2["presets"]["decode_ep"] = {
            "hardware": "zhenwu_m890",
            "topology": {"kind": "multi_node_ep", "nodes": 3, "devices_per_node": 8},
            "tp": 12,
            "args": [
                "--pp-size",
                "2",
                "--ep-size",
                "12",
                "--nnodes",
                "3",
                "--node-rank",
                "{node_rank}",
                "--dist-init-addr",
                "{master_addr}:{master_port}",
            ],
        }
        with self.assertRaisesRegex(
            ValidationError, "assigns 12 workers per node|rank assignment incompatible"
        ):
            validate_serving_recipe_structure(bad_tp12_pp2, context="bad_tp12_pp2")

        ok_tp8_pp3 = copy.deepcopy(bad_tp12_pp2)
        ok_tp8_pp3["presets"]["decode_ep"]["tp"] = 8
        ok_tp8_pp3["presets"]["decode_ep"]["args"] = [
            "--pp-size",
            "3",
            "--ep-size",
            "8",
            "--nnodes",
            "3",
            "--node-rank",
            "{node_rank}",
            "--dist-init-addr",
            "{master_addr}:{master_port}",
        ]
        validate_serving_recipe_structure(ok_tp8_pp3, context="ok_tp8_pp3")

        # 4. layer_override: 'auto' rejected in policy and resolve_recipe.
        bad_auto_pol = _load_yaml(DEFAULT_POLICY_ROOT / "models/glm-5.3.yaml")
        bad_auto_pol["tiers"]["fast_sanity"]["layer_override"] = "auto"
        with self.assertRaisesRegex(
            ValidationError, "invalid fast sanity weight or layer policy"
        ):
            validate_policy_structure(bad_auto_pol, context="bad_auto_pol")
        with self.assertRaisesRegex(
            ValidationError, "layer_override must be a positive int or None"
        ):
            resolve_recipe(glm_path, layer_override="auto")

        # 5. config_digest tracks variant assets and distinct resolved tokenizer paths.
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            rec_a = copy.deepcopy(glm_doc)
            rec_b = copy.deepcopy(glm_doc)
            rec_b["variants"]["fp8"]["assets"]["tokenizer"] = "glm-5.3-custom-tok"
            rec_a_path = tmp_dir / "rec_a.yaml"
            rec_b_path = tmp_dir / "rec_b.yaml"
            rec_a_path.write_text(yaml.safe_dump(rec_a, sort_keys=False))
            rec_b_path.write_text(yaml.safe_dump(rec_b, sort_keys=False))
            assets_map = tmp_dir / "assets.yaml"
            assets_map.write_text(
                yaml.safe_dump(
                    {
                        "glm-5.3-fp8": "/models/glm-fp8",
                        "glm-5.3-custom-tok": "/models/glm-tok",
                    }
                )
            )
            res_a = resolve_recipe(
                rec_a_path, variant="fp8", assets_map_path=assets_map
            )
            res_b = resolve_recipe(
                rec_b_path, variant="fp8", assets_map_path=assets_map
            )
            self.assertNotEqual(
                res_a["resolved_tokenizer"], res_b["resolved_tokenizer"]
            )
            self.assertNotEqual(res_a["config_digest"], res_b["config_digest"])

        # 6. substitute_validation_placeholders wraps malformed JSON as ValidationError.
        with self.assertRaisesRegex(ValidationError, "invalid JSON"):
            substitute_validation_placeholders(
                ["--json-model-override-args", "{not-json"], {}
            )

    def test_audit_regressions_gpu_placement_pd_geometry_pp_spec_moe_dp_and_credentials(
        self,
    ):
        glm_path = REPO_ROOT / "test/ppu/recipes/zai-org/GLM-5.3.yaml"
        glm_doc = _load_yaml(glm_path)

        # 1. Co-located 4P+4D GPU placement: GPUs 4..7 IB map passes; 0..3 IB map fails;
        #    offset single-node TP8 (--base-gpu-id 1) fails validation and Fast Sanity admission.
        colocated_4p4d = copy.deepcopy(glm_doc)
        colocated_4p4d["presets"]["pd_prefill"]["topology"]["devices_per_node"] = 4
        colocated_4p4d["presets"]["pd_prefill"]["tp"] = 4
        colocated_4p4d["presets"]["pd_prefill"]["args"][
            colocated_4p4d["presets"]["pd_prefill"]["args"].index(
                "--disaggregation-ib-device"
            )
            + 1
        ] = json.dumps({str(i): "{ib_devices}" for i in range(0, 4)})
        colocated_4p4d["presets"]["pd_decode"]["topology"]["devices_per_node"] = 4
        colocated_4p4d["presets"]["pd_decode"]["tp"] = 4
        d_args = colocated_4p4d["presets"]["pd_decode"]["args"]
        d_args[d_args.index("--attn-dp-size") + 1] = "4"
        d_args[d_args.index("--disaggregation-ib-device") + 1] = json.dumps(
            {str(i): "{ib_devices}" for i in range(4, 8)}
        )
        d_args.extend(["--base-gpu-id", "4"])
        validate_serving_recipe_structure(colocated_4p4d, context="colocated_4p4d_ok")

        bad_colocated_ib = copy.deepcopy(colocated_4p4d)
        bad_d_args = bad_colocated_ib["presets"]["pd_decode"]["args"]
        bad_d_args[bad_d_args.index("--disaggregation-ib-device") + 1] = json.dumps(
            {str(i): "{ib_devices}" for i in range(0, 4)}
        )
        with self.assertRaisesRegex(
            ValidationError, "must cover launched local GPUs \\[4, 5, 6, 7\\]"
        ):
            validate_serving_recipe_structure(
                bad_colocated_ib, context="bad_colocated_ib"
            )

        bad_offset_tp8 = copy.deepcopy(glm_doc)
        bad_offset_tp8["presets"]["decode"]["args"] = ["--base-gpu-id", "1"]
        with self.assertRaisesRegex(
            ValidationError,
            "launched local GPU IDs .* exceed topology.devices_per_node",
        ):
            validate_serving_recipe_structure(bad_offset_tp8, context="bad_offset_tp8")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shutil.copytree(REPO_ROOT / "test/ppu", root / "test/ppu")
            rec_file = root / "test/ppu/recipes/zai-org/GLM-5.3.yaml"
            pol_file = root / "test/ppu/policy/models/glm-5.3.yaml"
            rec_doc = _load_yaml(rec_file)
            rec_doc["presets"]["decode"]["args"] = ["--base-gpu-id", "1"]
            rec_file.write_text(yaml.safe_dump(rec_doc, sort_keys=False))
            pol_doc = _load_yaml(pol_file)
            pol_doc["tiers"]["fast_sanity"]["preset"] = "decode"
            pol_file.write_text(yaml.safe_dump(pol_doc, sort_keys=False))
            with (
                patch("ppu_recipe.REPO_ROOT", root),
                patch("recipe_select.REPO_ROOT", root),
            ):
                with self.assertRaisesRegex(
                    ValidationError,
                    "launched local GPU IDs .* exceed topology.devices_per_node",
                ):
                    select("fast_sanity", "glm-5.3")

        # 2. PD decode allocation policy parity & prefill_complete role eligibility.
        mismatch_alloc = copy.deepcopy(glm_doc)
        mismatch_alloc["presets"]["pd_decode"]["args"].extend(
            ["--disaggregation-decode-allocation-policy", "prefill_complete"]
        )
        with self.assertRaisesRegex(
            ValidationError, "--disaggregation-decode-allocation-policy mismatch"
        ):
            validate_serving_recipe_structure(mismatch_alloc, context="mismatch_alloc")

        bad_prefill_complete = copy.deepcopy(mismatch_alloc)
        bad_prefill_complete["presets"]["pd_prefill"]["args"].extend(
            ["--disaggregation-decode-allocation-policy", "prefill_complete"]
        )
        with self.assertRaisesRegex(
            ValidationError, "requires --tp-size \\(8\\) == effective attention DP"
        ):
            validate_serving_recipe_structure(
                bad_prefill_complete, context="bad_prefill_complete"
            )

        ok_prefill_complete = copy.deepcopy(bad_prefill_complete)
        ok_prefill_complete["presets"]["pd_prefill"]["args"].extend(
            [
                "--attn-dp-size",
                "8",
                "--enable-dp-lm-head",
                "--moe-a2a-backend",
                "deepep",
                "--deepep-mode",
                "auto",
                "--moe-dense-tp-size",
                "1",
            ]
        )
        validate_serving_recipe_structure(
            ok_prefill_complete, context="ok_prefill_complete"
        )

        # 3. PD peer parallel geometry: PP1/PP2, Decode CP2, and KV sharding TP8 vs TP1.
        bad_pd_pp = copy.deepcopy(glm_doc)
        bad_pd_pp["presets"]["pd_decode"]["select"]["features"]["spec_decoding"] = False
        bad_pd_pp["presets"]["pd_decode"]["topology"] = {
            "kind": "pd_disagg",
            "nodes": 2,
            "devices_per_node": 8,
            "role": "decode",
        }
        bad_pd_pp["presets"]["pd_decode"]["args"].extend(
            [
                "--pp-size",
                "2",
                "--nnodes",
                "2",
                "--node-rank",
                "{node_rank}",
                "--dist-init-addr",
                "{master_addr}:{master_port}",
            ]
        )
        with self.assertRaisesRegex(ValidationError, "--pp-size incompatible"):
            validate_serving_recipe_structure(bad_pd_pp, context="bad_pd_pp")

        ok_pd_pp = copy.deepcopy(glm_doc)
        ok_pd_pp["presets"]["pd_prefill"]["topology"] = {
            "kind": "pd_disagg",
            "nodes": 2,
            "devices_per_node": 8,
            "role": "prefill",
        }
        ok_pd_pp["presets"]["pd_prefill"]["args"].extend(
            [
                "--pp-size",
                "2",
                "--nnodes",
                "2",
                "--node-rank",
                "{node_rank}",
                "--dist-init-addr",
                "{master_addr}:{master_port}",
            ]
        )
        validate_serving_recipe_structure(ok_pd_pp, context="ok_pd_pp")

        bad_decode_cp = copy.deepcopy(glm_doc)
        dec_cp_args = bad_decode_cp["presets"]["pd_decode"]["args"]
        dec_cp_args[dec_cp_args.index("--attn-dp-size") + 1] = "4"
        dec_cp_args.extend(["--attn-cp-size", "2"])
        with self.assertRaisesRegex(
            ValidationError, "pd_decode requires effective --attn-cp-size 1"
        ):
            validate_serving_recipe_structure(bad_decode_cp, context="bad_decode_cp")

        ok_prefill_cp = copy.deepcopy(glm_doc)
        ok_prefill_cp["presets"]["pd_prefill"]["args"].extend(["--attn-cp-size", "2"])
        validate_serving_recipe_structure(ok_prefill_cp, context="ok_prefill_cp")

        bad_kv_shard = copy.deepcopy(glm_doc)
        bad_kv_shard["presets"]["pd_prefill"]["args"].append(
            "--enable-kv-cache-sharding"
        )
        with self.assertRaisesRegex(
            ValidationError,
            "--enable-kv-cache-sharding without prefill CP requires matching attention TP sizes",
        ):
            validate_serving_recipe_structure(bad_kv_shard, context="bad_kv_shard")

        ok_kv_shard = copy.deepcopy(bad_kv_shard)
        ok_kv_shard["presets"]["pd_decode"]["args"] = [
            "--disaggregation-mode",
            "decode",
            "--disaggregation-transfer-backend",
            "mooncake",
            "--disaggregation-ib-device",
            "{ib_devices}",
        ]
        validate_serving_recipe_structure(ok_kv_shard, context="ok_kv_shard")

        # 4. Multi-node EP option combinations: TP16xPP2 + NEXTN and TP32 + EP32xMoE-DP2.
        bad_pp_spec = copy.deepcopy(glm_doc)
        bad_pp_spec["presets"]["decode_ep"]["tp"] = 16
        bad_pp_spec["presets"]["decode_ep"]["args"] = [
            "--pp-size",
            "2",
            "--attn-dp-size",
            "16",
            "--enable-dp-lm-head",
            "--moe-a2a-backend",
            "deepep",
            "--deepep-mode",
            "low_latency",
            "--moe-dense-tp-size",
            "1",
            "--nnodes",
            "4",
            "--node-rank",
            "{node_rank}",
            "--dist-init-addr",
            "{master_addr}:{master_port}",
        ]
        with self.assertRaisesRegex(
            ValidationError,
            "--pp-size > 1 .* with --speculative-algorithm 'NEXTN' requires --disaggregation-mode prefill",
        ):
            validate_serving_recipe_structure(bad_pp_spec, context="bad_pp_spec")

        ok_pp_nospec = copy.deepcopy(bad_pp_spec)
        ok_pp_nospec["presets"]["decode_ep"]["select"]["features"]["spec_decoding"] = (
            False
        )
        validate_serving_recipe_structure(ok_pp_nospec, context="ok_pp_nospec")

        bad_moe_dp = copy.deepcopy(glm_doc)
        bad_moe_dp["presets"]["decode_ep"]["args"] = [
            "--attn-dp-size",
            "16",
            "--attn-cp-size",
            "2",
            "--moe-dp-size",
            "2",
            "--ep-size",
            "32",
            "--enable-dp-lm-head",
            "--moe-a2a-backend",
            "deepep",
            "--deepep-mode",
            "low_latency",
            "--nnodes",
            "4",
            "--node-rank",
            "{node_rank}",
            "--dist-init-addr",
            "{master_addr}:{master_port}",
        ]
        with self.assertRaisesRegex(
            ValidationError,
            "--ep-size \\* --moe-dp-size \\(32 \\* 2\\) must not exceed",
        ):
            validate_serving_recipe_structure(bad_moe_dp, context="bad_moe_dp")

        ok_moe_dp = copy.deepcopy(bad_moe_dp)
        ok_ep_args = ok_moe_dp["presets"]["decode_ep"]["args"]
        ok_ep_args[ok_ep_args.index("--ep-size") + 1] = "16"
        validate_serving_recipe_structure(ok_moe_dp, context="ok_moe_dp")

        # 5. Credential-bearing CLI flags (including HiCache & external-linker storage configs and
        #    all runtime argparse abbreviations) blocked consistently across validation & catalog render.
        sentinel = "AUDIT_SYNTHETIC_DO_NOT_USE"
        json_sentinel = json.dumps({"endpoint_credential": sentinel})
        sensitive_flag_cases = (
            ["--api-key", sentinel],
            [f"--api-key={sentinel}"],
            ["--ap", sentinel],
            [f"--ap={sentinel}"],
            ["--api", sentinel],
            ["--api-ke", sentinel],
            [f"--api-ke={sentinel}"],
            ["--admin-api-key", sentinel],
            [f"--admin-api-key={sentinel}"],
            ["--ad", sentinel],
            [f"--ad={sentinel}"],
            ["--adm", sentinel],
            ["--ssl-keyfile", sentinel],
            ["--ssl-certfile", sentinel],
            ["--ssl-ce", sentinel],
            ["--ssl-ca-certs", sentinel],
            ["--ssl-ca", sentinel],
            ["--ssl-keyfile-password", sentinel],
            [f"--ssl-keyfile-={sentinel}"],
            ["--hicache-storage-backend-extra-config", json_sentinel],
            [f"--hicache-storage-backend-extra-config={json_sentinel}"],
            ["--hicache-storage-backend-", json_sentinel],
            [f"--hicache-storage-backend-e={json_sentinel}"],
            ["--hicache-storage-extra-config", json_sentinel],
            ["--unified-cache-external-linker-config", json_sentinel],
            [f"--unified-cache-external-linker-config={json_sentinel}"],
            ["--unified-cache-external-linker-c", json_sentinel],
            [f"--unified-cache-external-linker-c={json_sentinel}"],
            ["--external-linker-config", json_sentinel],
            ["--watermark-config", json_sentinel],
            [f"--wate={json_sentinel}"],
            ["--decrypted-config-file", sentinel],
            ["--decrypted-c", sentinel],
            ["--decrypted-draft-config-file", sentinel],
            ["--decrypted-d", sentinel],
            ["--router-token", sentinel],
            ["--hf-token", sentinel],
            ["--auth-token", sentinel],
            ["--bearer-token", sentinel],
            ["--token", sentinel],
        )
        for cred_flag in sensitive_flag_cases:
            bad_cred = copy.deepcopy(glm_doc)
            bad_cred["variants"]["fp8"]["extra_args"].extend(cred_flag)
            with self.assertRaisesRegex(
                ValidationError, "credential/secret CLI flag .* is forbidden"
            ) as ctx:
                validate_serving_recipe_structure(bad_cred, context="bad_cred")
            self.assertNotIn(sentinel, str(ctx.exception))
            with self.assertRaisesRegex(
                ValidationError, "credential/secret CLI flag .* is forbidden"
            ) as render_ctx:
                _format_flags_and_env(list(cred_flag), {})
            self.assertNotIn(sentinel, str(render_ctx.exception))

        # Positive controls for legitimate non-sensitive ServerArgs options.
        benign_flags = [
            "--bucket-time-to-first-token",
            "0.1",
            "--kt-max-deferred-experts-per-token",
            "4",
            "--max-prefill-tokens",
            "8192",
            "--speculative-num-draft-tokens",
            "4",
            "--hicache-storage-backend",
            "mooncake",
            "--unified-cache-external-linker-backend",
            "mooncake",
            "--watchdog-timeout",
            "300",
        ]
        for tok in benign_flags:
            if tok.startswith("--"):
                self.assertFalse(_is_credential_flag(tok), tok)
        _validate_flag_list(benign_flags, context="benign_flags_ok")
        rendered_benign = _format_flags_and_env(benign_flags, {})
        self.assertIn("--bucket-time-to-first-token 0.1", rendered_benign)
        self.assertIn("--hicache-storage-backend mooncake", rendered_benign)
        self.assertIn(
            "--unified-cache-external-linker-backend mooncake", rendered_benign
        )

        # Real ServerArgs registry parity & drift detection (plus synthetic drift negative probes).
        drift_probe_parser = argparse.ArgumentParser(prog="sglang", allow_abbrev=True)
        drift_probe_parser.add_argument("--api-key", dest="api_key")
        drift_probe_parser.add_argument("--new-secret-opt", dest="new_secret_opt")
        with self.assertRaisesRegex(ValidationError, "secret field drift"):
            verify_secret_flag_registry_parity(
                drift_probe_parser,
                secret_field_names=frozenset({"api_key", "new_secret_opt"}),
            )
        untracked_storage_parser = argparse.ArgumentParser(
            prog="sglang", allow_abbrev=True
        )
        untracked_storage_parser.add_argument("--api-key", dest="api_key")
        untracked_storage_parser.add_argument(
            "--hicache-storage-auth-token", dest="hicache_storage_auth_token"
        )
        with self.assertRaisesRegex(ValidationError, "sensitive option drift"):
            verify_secret_flag_registry_parity(
                untracked_storage_parser,
                secret_field_names=frozenset({"api_key"}),
            )
        try:
            import sglang.srt.server_args as real_sa
        except ImportError:
            real_sa = None
        if real_sa is not None:
            parity_report = verify_secret_flag_registry_parity()
            self.assertTrue(
                set(real_sa.SERVER_ARGS_SECRET_FIELD_NAMES).issubset(
                    SGLANG_SENSITIVE_DEST_NAMES
                )
            )
            self.assertGreater(parity_report["checked_long_options"], 500)
            self.assertGreater(parity_report["checked_unambiguous_prefixes"], 40)

        for env_key in ("SGLANG_ADMIN_API_KEY", "MC_TOKEN", "SGLANG_TOKEN"):
            bad_cred_env = copy.deepcopy(glm_doc)
            bad_cred_env["variants"]["fp8"]["extra_env"][env_key] = sentinel
            with self.assertRaisesRegex(
                ValidationError, "credential/secret env .* is forbidden"
            ) as env_ctx:
                validate_serving_recipe_structure(bad_cred_env, context="bad_cred_env")
            self.assertNotIn(sentinel, str(env_ctx.exception))

        for end_to_end_flag in (
            ["--ap", sentinel],
            [f"--hicache-storage-backend-e={json_sentinel}"],
            [f"--unified-cache-external-linker-c={json_sentinel}"],
        ):
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                shutil.copytree(REPO_ROOT / "test/ppu", root / "test/ppu")
                rec_file = root / "test/ppu/recipes/zai-org/GLM-5.3.yaml"
                rec_doc = _load_yaml(rec_file)
                rec_doc["variants"]["fp8"]["extra_args"].extend(end_to_end_flag)
                rec_file.write_text(yaml.safe_dump(rec_doc, sort_keys=False))
                with (
                    patch("ppu_recipe.REPO_ROOT", root),
                    patch("recipe_select.REPO_ROOT", root),
                ):
                    with self.assertRaisesRegex(
                        ValidationError, "credential/secret CLI flag .* is forbidden"
                    ) as val_ctx:
                        validate_paths([rec_file], sglang_parser_mode="skip")
                    self.assertNotIn(sentinel, str(val_ctx.exception))
                    with self.assertRaisesRegex(
                        ValidationError, "credential/secret CLI flag .* is forbidden"
                    ) as mat_ctx:
                        render_ci_matrix_markdown()
                    self.assertNotIn(sentinel, str(mat_ctx.exception))

        # 6. Consumer-edge closures: MoE-DP long alias, EAGLE3/PP_SPEC=on, PD DCP checkpoint KV arch,
        #    and single-node PP GPU selection across selector + worker.
        bad_moe_dp_long = copy.deepcopy(bad_moe_dp)
        long_args = bad_moe_dp_long["presets"]["decode_ep"]["args"]
        long_args[long_args.index("--moe-dp-size")] = "--moe-data-parallel-size"
        with self.assertRaisesRegex(
            ValidationError,
            "--ep-size \\* --moe-dp-size \\(32 \\* 2\\) must not exceed",
        ):
            validate_serving_recipe_structure(
                bad_moe_dp_long, context="bad_moe_dp_long"
            )
        ok_moe_dp_long = copy.deepcopy(bad_moe_dp_long)
        ok_long_args = ok_moe_dp_long["presets"]["decode_ep"]["args"]
        ok_long_args[ok_long_args.index("--ep-size") + 1] = "16"
        validate_serving_recipe_structure(ok_moe_dp_long, context="ok_moe_dp_long")

        bad_eagle3_pp = copy.deepcopy(ok_pp_nospec)
        bad_eagle3_pp["presets"]["decode_ep"]["args"].extend(
            ["--speculative-algorithm", "EAGLE3"]
        )
        with self.assertRaisesRegex(
            ValidationError, "does not support --speculative-algorithm 'EAGLE3'"
        ):
            validate_serving_recipe_structure(bad_eagle3_pp, context="bad_eagle3_pp")

        bad_pp_spec_on = copy.deepcopy(bad_pp_spec)
        bad_pp_spec_on["presets"]["decode_ep"]["args"][
            bad_pp_spec_on["presets"]["decode_ep"]["args"].index("--attn-dp-size") + 1
        ] = "1"
        bad_pp_spec_on["presets"]["decode_ep"]["args"].remove("--enable-dp-lm-head")
        bad_pp_spec_on["presets"]["decode_ep"]["env"]["SGLANG_ENABLE_PP_SPEC"] = "on"
        with self.assertRaisesRegex(
            ValidationError, "SGLANG_ENABLE_PP_SPEC must be a valid SGLang boolean"
        ):
            validate_serving_recipe_structure(bad_pp_spec_on, context="bad_pp_spec_on")
        ok_pp_spec_one = copy.deepcopy(bad_pp_spec_on)
        ok_pp_spec_one["presets"]["decode_ep"]["env"]["SGLANG_ENABLE_PP_SPEC"] = "1"
        validate_serving_recipe_structure(ok_pp_spec_one, context="ok_pp_spec_one")

        # 6a. PD Decode DCP architecture classification strictly from bound variant checkpoint.
        dsv41_doc = _load_yaml(
            REPO_ROOT / "test/ppu/recipes/deepseek-ai/DeepSeek-V4.1-Flash.yaml"
        )
        dsv_dcp = copy.deepcopy(dsv41_doc)
        dsv_dcp["presets"] = {
            "pd_prefill": copy.deepcopy(glm_doc["presets"]["pd_prefill"]),
            "pd_decode": copy.deepcopy(glm_doc["presets"]["pd_decode"]),
        }
        dsv_dcp["presets"]["pd_prefill"]["select"] = {"features": {}}
        dsv_dcp["presets"]["pd_decode"]["select"] = {"features": {}}
        dsv_dcp["presets"]["pd_decode"]["args"] = [
            "--disaggregation-mode",
            "decode",
            "--disaggregation-transfer-backend",
            "mooncake",
            "--disaggregation-ib-device",
            "{ib_devices}",
        ]
        bad_dcp_2_to_1 = copy.deepcopy(dsv_dcp)
        bad_dcp_2_to_1["presets"]["pd_prefill"]["args"].extend(["--dcp-size", "2"])
        with self.assertRaisesRegex(
            ValidationError, "unsupported PD DCP topology \\(2 -> 1\\)"
        ):
            validate_serving_recipe_structure(bad_dcp_2_to_1, context="bad_dcp_2_to_1")

        ok_dcp_1_to_2 = copy.deepcopy(dsv_dcp)
        ok_dcp_1_to_2["presets"]["pd_decode"]["args"].extend(["--dcp-size", "2"])
        validate_serving_recipe_structure(ok_dcp_1_to_2, context="ok_dcp_1_to_2")

        ok_dcp_2_to_2 = copy.deepcopy(bad_dcp_2_to_1)
        ok_dcp_2_to_2["presets"]["pd_decode"]["args"].extend(["--dcp-size", "2"])
        validate_serving_recipe_structure(ok_dcp_2_to_2, context="ok_dcp_2_to_2")

        # Same Qwen/Qwen3.8-27B checkpoint under BOTH original logical name AND logical MLA alias
        # (even with --attention-backend flashmla): DCP2 rejected, DCP1 accepted.
        qwen_doc = _load_yaml(REPO_ROOT / "test/ppu/recipes/Qwen/Qwen3.8-27B.yaml")
        self.assertFalse(
            _is_mla_model(
                "moonshotai/Kimi-K2.6",
                "Qwen/Qwen3.8-27B",
                [("--attention-backend", "flashmla", False)],
            )
        )
        for logical_model_id in (
            "Qwen/Qwen3.8-27B",
            "moonshotai/Kimi-K2.6",
            "deepseek-ai/DeepSeek-V4.1-Flash",
        ):
            qwen_pd_base = copy.deepcopy(qwen_doc)
            qwen_pd_base["model"]["model_id"] = logical_model_id
            qwen_pd_base["variants"]["default"]["hardware"] = "zhenwu_m890"
            qwen_pd_base["presets"] = {
                "pd_prefill": {
                    "hardware": "zhenwu_m890",
                    "topology": {
                        "kind": "pd_disagg",
                        "nodes": 1,
                        "devices_per_node": 2,
                        "role": "prefill",
                    },
                    "tp": 2,
                    "args": [
                        "--attention-backend",
                        "flashmla",
                        "--disaggregation-mode",
                        "prefill",
                        "--disaggregation-transfer-backend",
                        "mooncake",
                        "--disaggregation-ib-device",
                        "{ib_devices}",
                        "--disaggregation-bootstrap-port",
                        "{kv_port}",
                    ],
                    "env": {
                        "MOONCAKE_PROTOCOL": "rdma",
                        "SGLANG_HOST_IP": "{kv_ip}",
                    },
                },
                "pd_decode": {
                    "hardware": "zhenwu_m890",
                    "topology": {
                        "kind": "pd_disagg",
                        "nodes": 1,
                        "devices_per_node": 2,
                        "role": "decode",
                    },
                    "tp": 2,
                    "args": [
                        "--attention-backend",
                        "flashmla",
                        "--dcp-size",
                        "1",
                        "--disaggregation-mode",
                        "decode",
                        "--disaggregation-transfer-backend",
                        "mooncake",
                        "--disaggregation-ib-device",
                        "{ib_devices}",
                    ],
                    "env": {
                        "MOONCAKE_PROTOCOL": "rdma",
                        "SGLANG_HOST_IP": "{kv_ip}",
                    },
                },
            }
            validate_serving_recipe_structure(
                qwen_pd_base, context=f"qwen_dcp1_ok:{logical_model_id}"
            )
            qwen_pd_dcp2 = copy.deepcopy(qwen_pd_base)
            d_list = qwen_pd_dcp2["presets"]["pd_decode"]["args"]
            d_list[d_list.index("--dcp-size") + 1] = "2"
            with self.assertRaisesRegex(
                ValidationError,
                "checkpoint 'Qwen/Qwen3.8-27B' uses non-MLA KV architecture; "
                "pd_decode --dcp-size > 1 \\(2\\) requires an MLA or hybrid-MLA checkpoint",
            ):
                validate_serving_recipe_structure(
                    qwen_pd_dcp2, context=f"qwen_dcp2_bad:{logical_model_id}"
                )

        # Effective variant hf_model_id overrides ppu.hf_model_id and decides DCP2 admission.
        variant_override_qwen = copy.deepcopy(qwen_pd_base)
        variant_override_qwen["model"]["model_id"] = "moonshotai/Kimi-K2.6"
        variant_override_qwen["ppu"]["hf_model_id"] = "T-HEAD/Kimi-K2.6-MXFP4-FP8"
        variant_override_qwen["variants"]["default"]["hf_model_id"] = "Qwen/Qwen3.8-27B"
        validate_serving_recipe_structure(
            variant_override_qwen, context="variant_override_qwen_dcp1_ok"
        )
        variant_override_qwen_dcp2 = copy.deepcopy(variant_override_qwen)
        vo_args = variant_override_qwen_dcp2["presets"]["pd_decode"]["args"]
        vo_args[vo_args.index("--dcp-size") + 1] = "2"
        with self.assertRaisesRegex(
            ValidationError,
            "checkpoint 'Qwen/Qwen3.8-27B' uses non-MLA KV architecture",
        ):
            validate_serving_recipe_structure(
                variant_override_qwen_dcp2, context="variant_override_qwen_dcp2_bad"
            )

        # Insufficient KV architecture evidence: unverified bound checkpoint OR missing hf_model_id binding.
        unknown_ckpt_dcp1 = copy.deepcopy(qwen_pd_base)
        unknown_ckpt_dcp1["model"]["model_id"] = "deepseek-ai/DeepSeek-V4.1-Flash"
        unknown_ckpt_dcp1["ppu"]["hf_model_id"] = "acme/Unverified-Custom-70B"
        validate_serving_recipe_structure(
            unknown_ckpt_dcp1, context="unknown_ckpt_dcp1_ok"
        )
        unknown_ckpt_dcp2 = copy.deepcopy(unknown_ckpt_dcp1)
        uk_args = unknown_ckpt_dcp2["presets"]["pd_decode"]["args"]
        uk_args[uk_args.index("--dcp-size") + 1] = "2"
        with self.assertRaisesRegex(
            ValidationError,
            "insufficient KV architecture evidence for checkpoint 'acme/Unverified-Custom-70B'",
        ):
            validate_serving_recipe_structure(
                unknown_ckpt_dcp2, context="unknown_ckpt_dcp2_bad"
            )

        unbound_ckpt_dcp1 = copy.deepcopy(qwen_pd_base)
        unbound_ckpt_dcp1["model"]["model_id"] = "deepseek-ai/DeepSeek-V4.1-Flash"
        unbound_ckpt_dcp1["ppu"].pop("hf_model_id", None)
        unbound_ckpt_dcp1["variants"]["default"].pop("hf_model_id", None)
        validate_serving_recipe_structure(
            unbound_ckpt_dcp1, context="unbound_ckpt_dcp1_ok"
        )
        unbound_ckpt_dcp2 = copy.deepcopy(unbound_ckpt_dcp1)
        ub_args = unbound_ckpt_dcp2["presets"]["pd_decode"]["args"]
        ub_args[ub_args.index("--dcp-size") + 1] = "2"
        with self.assertRaisesRegex(
            ValidationError,
            "insufficient KV architecture evidence .* binds no explicit hf_model_id checkpoint",
        ):
            validate_serving_recipe_structure(
                unbound_ckpt_dcp2, context="unbound_ckpt_dcp2_bad"
            )

        # Direct resolve_recipe with --assets-map + local MLA config.json must NOT bypass
        # missing or unverified hf_model_id binding across all DCP flag spellings and roles.
        with tempfile.TemporaryDirectory() as tmp_dcp:
            dcp_root = Path(tmp_dcp)
            local_mla_dir = dcp_root / "mounted_dsv41"
            local_mla_dir.mkdir()
            (local_mla_dir / "config.json").write_text(
                json.dumps({"architectures": ["DeepseekV4ForCausalLM"]}),
                encoding="utf-8",
            )
            local_qwen_dir = dcp_root / "mounted_qwen"
            local_qwen_dir.mkdir()
            (local_qwen_dir / "config.json").write_text(
                json.dumps({"architectures": ["Qwen3ForCausalLM"]}),
                encoding="utf-8",
            )
            asset_key = dsv_dcp["ppu"]["assets"]["model"]
            tok_key = dsv_dcp["ppu"]["assets"]["tokenizer"]
            mla_assets_file = dcp_root / "assets_mla.yaml"
            mla_assets_file.write_text(
                yaml.safe_dump(
                    {asset_key: str(local_mla_dir), tok_key: str(local_mla_dir)}
                ),
                encoding="utf-8",
            )
            qwen_assets_file = dcp_root / "assets_qwen.yaml"
            qwen_assets_file.write_text(
                yaml.safe_dump(
                    {asset_key: str(local_qwen_dir), tok_key: str(local_qwen_dir)}
                ),
                encoding="utf-8",
            )

            bound_dsv_file = dcp_root / "bound_dsv.yaml"
            bound_dsv_file.write_text(
                yaml.safe_dump(ok_dcp_1_to_2, sort_keys=False), encoding="utf-8"
            )
            # Positive control: bound MLA hf_model_id + local MLA config.json passes both roles.
            for role_preset in ("pd_decode", "pd_prefill"):
                res_ok = resolve_recipe(
                    bound_dsv_file,
                    preset=role_preset,
                    assets_map_path=mla_assets_file,
                )
                self.assertEqual(res_ok["resolved_model"], str(local_mla_dir))

            # Contradictory local non-MLA config.json fails closed even with MLA hf_model_id.
            with self.assertRaisesRegex(
                ValidationError, "uses non-MLA KV architecture"
            ):
                resolve_recipe(
                    bound_dsv_file,
                    preset="pd_decode",
                    assets_map_path=qwen_assets_file,
                )

            # Unbound hf_model_id + local MLA config.json rejected across all DCP2 spellings & roles.
            for dcp_tokens in (
                ["--dcp-size", "2"],
                ["--dcp-size=2"],
                ["--decode-context-parallel-size=2"],
            ):
                unbound_dsv = copy.deepcopy(dsv_dcp)
                unbound_dsv["ppu"].pop("hf_model_id", None)
                unbound_dsv["variants"] = {
                    "default": unbound_dsv["variants"]["default"]
                }
                for v_cfg in unbound_dsv["variants"].values():
                    v_cfg.pop("hf_model_id", None)
                unbound_dsv["presets"]["pd_decode"]["args"].extend(dcp_tokens)
                unbound_dsv_file = dcp_root / "unbound_dsv.yaml"
                unbound_dsv_file.write_text(
                    yaml.safe_dump(unbound_dsv, sort_keys=False), encoding="utf-8"
                )
                for role_preset in ("pd_decode", "pd_prefill"):
                    with self.assertRaisesRegex(
                        ValidationError,
                        "insufficient KV architecture evidence .* binds no explicit hf_model_id checkpoint",
                    ):
                        resolve_recipe(
                            unbound_dsv_file,
                            preset=role_preset,
                            assets_map_path=mla_assets_file,
                        )

            # Unverified bound hf_model_id + local MLA config.json also rejected.
            unverified_dsv = copy.deepcopy(ok_dcp_1_to_2)
            unverified_dsv["ppu"]["hf_model_id"] = "acme/Unverified-Custom-70B"
            unverified_dsv_file = dcp_root / "unverified_dsv.yaml"
            unverified_dsv_file.write_text(
                yaml.safe_dump(unverified_dsv, sort_keys=False), encoding="utf-8"
            )
            with self.assertRaisesRegex(
                ValidationError,
                "insufficient KV architecture evidence for checkpoint 'acme/Unverified-Custom-70B'",
            ):
                resolve_recipe(
                    unverified_dsv_file,
                    preset="pd_decode",
                    assets_map_path=mla_assets_file,
                )

        # 6b. Single-node PP GPU selection: TP1xPP2 with gpu-id-step=2 -> GPUs [0, 1] admitted
        #     across auto-select, explicit select, cluster_width, and recipe_runner.run;
        #     step=1 positive control and out-of-bounds/duplicate/strided/width/PD/multi-node rejections.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shutil.copytree(REPO_ROOT / "test/ppu", root / "test/ppu")
            results_dir = root / "artifacts/results"
            results_dir.mkdir(parents=True)
            model_mount = root / "mounted-model"
            model_mount.mkdir(parents=True)

            qwen_rec_file = root / "test/ppu/recipes/Qwen/Qwen3.8-27B.yaml"
            qwen_pol_file = root / "test/ppu/policy/models/qwen3.8-27b.yaml"
            orig_qwen_rec = _load_yaml(qwen_rec_file)

            @contextlib.contextmanager
            def _fake_server(_cfg, _stage, res, _timeout):
                res["cold_start_s"] = 1.0
                yield

            for step_val in ("2", "1"):
                pp_rec = copy.deepcopy(orig_qwen_rec)
                pp_rec["ppu"]["topology"] = {
                    "kind": "single_node",
                    "nodes": 1,
                    "devices_per_node": 2,
                }
                pp_rec["variants"]["default"]["hardware"] = "zhenwu_m890"
                pp_rec["variants"]["default"]["extra_args"] = [
                    "--tp-size",
                    "1",
                    "--pp-size",
                    "2",
                    "--gpu-id-step",
                    step_val,
                    "--disable-overlap-schedule",
                ]
                pp_rec["model"]["base_args"] = []
                qwen_rec_file.write_text(yaml.safe_dump(pp_rec, sort_keys=False))

                with (
                    patch.dict(
                        os.environ,
                        {
                            "RECIPE_PPU_COUNT": "2",
                            "PPU_RECIPE_CONTAINER_MODEL": str(model_mount),
                        },
                        clear=False,
                    ),
                    patch("ppu_recipe.REPO_ROOT", root),
                    patch("recipe_select.REPO_ROOT", root),
                    patch("recipe_runner.REPO_ROOT", root),
                    patch("recipe_runner.RESULTS", results_dir),
                    patch("recipe_runner.server", side_effect=_fake_server) as mock_srv,
                    patch("recipe_runner.probes") as mock_probes,
                ):
                    resolved_pp = resolve_recipe(
                        qwen_rec_file, policy_path=qwen_pol_file, tier="fast_sanity"
                    )
                    self.assertEqual(resolved_pp["tp_size"], 1)
                    self.assertEqual(resolved_pp["pp_size"], 2)
                    self.assertEqual(resolved_pp["dp_size"], 1)
                    self.assertEqual(resolved_pp["launched_gpu_ids"], [0, 1])
                    try:
                        from sglang.srt.weight_cache.protocol import (
                            compute_local_gpu_id,
                        )
                    except ImportError:
                        compute_local_gpu_id = None
                    if compute_local_gpu_id is not None:
                        runtime_gpus = [
                            compute_local_gpu_id(
                                pp_rank=pp_r,
                                tp_rank=0,
                                pp_size_per_node=2,
                                tp_size_per_node=1,
                                base_gpu_id=0,
                                gpu_id_step=int(step_val),
                            )
                            for pp_r in range(2)
                        ]
                        self.assertEqual(resolved_pp["launched_gpu_ids"], runtime_gpus)
                    self.assertEqual(
                        resolve_launched_gpu_ids(resolved_pp, context="qwen3.8-27b"),
                        [0, 1],
                    )
                    self.assertEqual(cluster_width(qwen_pol_file, "fast_sanity"), 2)
                    self.assertEqual(
                        select("fast_sanity", "qwen3.8-27b"),
                        {"include": [{"model": "qwen3.8-27b", "ppu_count": 2}]},
                    )
                    self.assertIn(
                        {"model": "qwen3.8-27b", "ppu_count": 2},
                        select("fast_sanity", "")["include"],
                    )
                    run_out = run(qwen_pol_file, "fast_sanity", 0.0)
                    self.assertEqual(run_out["outcome"], "pass")
                    mock_srv.assert_called_once()
                    mock_probes.assert_called_once()

                    # Device-width mismatch rejected in single-node worker.
                    with patch.dict(os.environ, {"RECIPE_PPU_COUNT": "4"}, clear=False):
                        with self.assertRaisesRegex(
                            ValueError, "incorrect recipe identity or device width"
                        ):
                            run(qwen_pol_file, "fast_sanity", 0.0)

            # Duplicate GPU slots (TP2 x PP2 with gpu-id-step=2 -> [0, 2, 2, 4]) rejected.
            dup_pp_rec = copy.deepcopy(orig_qwen_rec)
            dup_pp_rec["ppu"]["topology"] = {
                "kind": "single_node",
                "nodes": 1,
                "devices_per_node": 8,
            }
            dup_pp_rec["variants"]["default"]["hardware"] = "zhenwu_m890"
            dup_pp_rec["model"]["base_args"] = [
                "--tp-size",
                "2",
                "--pp-size",
                "2",
                "--gpu-id-step",
                "2",
                "--disable-overlap-schedule",
            ]
            with self.assertRaisesRegex(ValidationError, "duplicate local GPU IDs"):
                validate_serving_recipe_structure(dup_pp_rec, context="dup_pp_rec")

            # Strided TP2 x PP1 with gpu-id-step=2 on 4-device node -> [0, 2]:
            # skipped by auto-select, rejected by explicit select, cluster_width, and worker.
            strided_tp_rec = copy.deepcopy(orig_qwen_rec)
            strided_tp_rec["ppu"]["topology"] = {
                "kind": "single_node",
                "nodes": 1,
                "devices_per_node": 4,
            }
            strided_tp_rec["variants"]["default"]["hardware"] = "zhenwu_m890"
            strided_tp_rec["model"]["base_args"] = [
                "--tp-size",
                "2",
                "--gpu-id-step",
                "2",
            ]
            qwen_rec_file.write_text(yaml.safe_dump(strided_tp_rec, sort_keys=False))
            with (
                patch.dict(
                    os.environ,
                    {
                        "RECIPE_PPU_COUNT": "2",
                        "PPU_RECIPE_CONTAINER_MODEL": str(model_mount),
                    },
                    clear=False,
                ),
                patch("ppu_recipe.REPO_ROOT", root),
                patch("recipe_select.REPO_ROOT", root),
                patch("recipe_runner.REPO_ROOT", root),
                patch("recipe_runner.RESULTS", results_dir),
            ):
                auto_models = [
                    item["model"] for item in select("fast_sanity", "")["include"]
                ]
                self.assertNotIn("qwen3.8-27b", auto_models)
                with self.assertRaisesRegex(ValueError, "unsupported cluster topology"):
                    select("fast_sanity", "qwen3.8-27b")
                with self.assertRaisesRegex(
                    ValueError, "incorrect recipe identity or device width"
                ):
                    run(qwen_pol_file, "fast_sanity", 0.0)

            # Restore Qwen recipe and verify PD & multi-node policies rejected in single-node worker.
            qwen_rec_file.write_text(yaml.safe_dump(orig_qwen_rec, sort_keys=False))
            glm_rec_file = root / "test/ppu/recipes/zai-org/GLM-5.3.yaml"
            rec_doc = _load_yaml(glm_rec_file)
            rec_doc["presets"]["decode_ep"]["topology"] = {
                "kind": "multi_node_ep",
                "nodes": 2,
                "devices_per_node": 4,
            }
            rec_doc["presets"]["decode_ep"]["tp"] = 8
            ep_a = rec_doc["presets"]["decode_ep"]["args"]
            ep_a[ep_a.index("--attn-dp-size") + 1] = "8"
            ep_a[ep_a.index("--nnodes") + 1] = "2"
            glm_rec_file.write_text(yaml.safe_dump(rec_doc, sort_keys=False))
            pol_file = root / "test/ppu/policy/models/glm-5.3.yaml"
            for bad_preset in ("pd_decode", "decode_ep"):
                pol_doc = _load_yaml(pol_file)
                pol_doc["tiers"] = {"fast_sanity": pol_doc["tiers"]["fast_sanity"]}
                pol_doc["tiers"]["fast_sanity"]["preset"] = bad_preset
                pol_file.write_text(yaml.safe_dump(pol_doc, sort_keys=False))
                with (
                    patch.dict(os.environ, {"RECIPE_PPU_COUNT": "8"}, clear=False),
                    patch("ppu_recipe.REPO_ROOT", root),
                    patch("recipe_runner.REPO_ROOT", root),
                    patch("recipe_runner.RESULTS", results_dir),
                    patch("recipe_runner.cached_model_path") as mock_cache,
                    patch("recipe_runner.server") as mock_srv,
                ):
                    with self.assertRaisesRegex(
                        ValueError, "unsupported single-node worker topology"
                    ):
                        run(pol_file, "fast_sanity", 0.0)
                    mock_cache.assert_not_called()
                    mock_srv.assert_not_called()

    def test_multivariant_isolation_guard_and_allow_shared_fields(self):
        glm_doc = _load_yaml(REPO_ROOT / "test/ppu/recipes/zai-org/GLM-5.3.yaml")
        validate_serving_recipe_structure(glm_doc, context="glm_control")

        # 1. Silent inheritance (omitting any isolated field on a non-default variant) fails closed.
        for missing_field in (
            "assets",
            "hf_model_id",
            "golden_model_key",
            "served_name",
        ):
            bad = copy.deepcopy(glm_doc)
            bad["variants"]["fp8"].pop(missing_field)
            with self.assertRaisesRegex(
                ValidationError,
                rf"requires explicit '{missing_field}' on non-default variant 'fp8'",
            ):
                validate_serving_recipe_structure(bad, context="missing_field")

        # 2. Explicit duplication of default/top-level values without allow_shared_fields fails closed.
        dup_assets = copy.deepcopy(glm_doc)
        dup_assets["variants"]["fp8"]["assets"] = copy.deepcopy(
            glm_doc["ppu"]["assets"]
        )
        with self.assertRaisesRegex(ValidationError, r"assets\.model.*duplicates"):
            validate_serving_recipe_structure(dup_assets, context="dup_assets")

        for field, dup_val in (
            ("hf_model_id", glm_doc["ppu"]["hf_model_id"]),
            ("golden_model_key", glm_doc["ppu"]["golden_model_key"]),
            ("served_name", glm_doc["ppu"]["served_name"]),
        ):
            dup = copy.deepcopy(glm_doc)
            dup["variants"]["fp8"][field] = dup_val
            with self.assertRaisesRegex(
                ValidationError, rf"{field}.*duplicates default/top-level"
            ):
                validate_serving_recipe_structure(dup, context=f"dup_{field}")

        # 3. Colliding values between two non-default variants fail closed.
        sibling_dup = copy.deepcopy(glm_doc)
        sibling_dup["variants"]["bf16_810e"]["served_name"] = sibling_dup["variants"][
            "fp8"
        ]["served_name"]
        with self.assertRaisesRegex(
            ValidationError,
            r"served_name.*duplicates variant '(?:fp8|bf16_810e)'",
        ):
            validate_serving_recipe_structure(sibling_dup, context="sibling_dup")

        # 4. Unsupported or duplicate allow_shared_fields fail closed.
        bad_exempt = copy.deepcopy(glm_doc)
        bad_exempt["variants"]["fp8"]["allow_shared_fields"] = ["precision"]
        with self.assertRaisesRegex(
            ValidationError, "allow_shared_fields has unsupported field"
        ):
            validate_serving_recipe_structure(bad_exempt, context="bad_exempt")

        dup_exempt = copy.deepcopy(glm_doc)
        dup_exempt["variants"]["fp8"]["allow_shared_fields"] = [
            "served_name",
            "served_name",
        ]
        with self.assertRaisesRegex(
            ValidationError, "allow_shared_fields must not contain duplicates"
        ):
            validate_serving_recipe_structure(dup_exempt, context="dup_exempt")

        # 5. Positive control: explicit allow_shared_fields permits intentional sharing only for listed fields.
        shared_ok = copy.deepcopy(glm_doc)
        shared_ok["variants"]["fp8"].pop("served_name")
        shared_ok["variants"]["fp8"]["allow_shared_fields"] = ["served_name"]
        validate_serving_recipe_structure(shared_ok, context="shared_ok")

        shared_ok["variants"]["fp8"].pop("hf_model_id")
        with self.assertRaisesRegex(ValidationError, "requires explicit 'hf_model_id'"):
            validate_serving_recipe_structure(shared_ok, context="partial_exempt")

        # 6. Fallback identity equivalence & exempted-sibling collision fail closed.
        fallback_dup = copy.deepcopy(glm_doc)
        for blk in (fallback_dup["ppu"], fallback_dup["variants"]["default"]):
            blk.pop("golden_model_key", None)
            blk.pop("served_name", None)
            blk.pop("hf_model_id", None)
        fallback_dup["variants"]["fp8"]["served_name"] = fallback_dup["ppu"]["assets"][
            "model"
        ]
        with self.assertRaisesRegex(
            ValidationError, r"served_name.*duplicates default/top-level value"
        ):
            validate_serving_recipe_structure(
                fallback_dup, context="fallback_dup_served_name"
            )

        fallback_hf = copy.deepcopy(glm_doc)
        for blk in (fallback_hf["ppu"], fallback_hf["variants"]["default"]):
            blk.pop("hf_model_id", None)
        with self.assertRaisesRegex(
            ValidationError, r"hf_model_id.*duplicates default/top-level value"
        ):
            validate_serving_recipe_structure(fallback_hf, context="fallback_dup_hf")

        exempt_collision = copy.deepcopy(glm_doc)
        exempt_collision["variants"]["fp8"]["allow_shared_fields"] = [
            "served_name",
            "assets",
        ]
        exempt_collision["variants"]["bf16_810e"]["served_name"] = exempt_collision[
            "variants"
        ]["fp8"]["served_name"]
        with self.assertRaisesRegex(
            ValidationError, r"bf16_810e\.served_name.*duplicates variant 'fp8'"
        ):
            validate_serving_recipe_structure(
                exempt_collision, context="exempt_collision"
            )

    def test_multivariant_assets_map_runtime_collision_isolation(self):
        glm_doc = _load_yaml(REPO_ROOT / "test/ppu/recipes/zai-org/GLM-5.3.yaml")
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            rec_path = tmp_dir / "GLM-5.3.yaml"
            rec_path.write_text(yaml.safe_dump(glm_doc, sort_keys=False))

            # 1. Colliding assets_map fails closed across resolve entrypoints (including trailing slash/dot).
            colliding_map = tmp_dir / "colliding_assets.yaml"
            colliding_map.write_text(
                yaml.safe_dump(
                    {
                        "models": {
                            "glm-5.3-mxfp4": "/models/glm-5.3-mxfp4",
                            "glm-5.3-fp8": "/models/glm-5.3-fp8",
                            "glm-5.3-bf16": "/models/./glm-5.3-fp8/",
                        }
                    },
                    sort_keys=False,
                )
            )
            for vname in ("default", "fp8", "bf16_810e"):
                with self.assertRaisesRegex(
                    ValidationError, r"assets_map resolves model asset.*colliding with"
                ):
                    resolve_recipe(
                        rec_path, variant=vname, assets_map_path=colliding_map
                    )

            # Symlink aliases on disk also collide.
            real_fp8 = tmp_dir / "real_fp8"
            real_fp8.mkdir()
            sym_bf16 = tmp_dir / "sym_bf16"
            sym_bf16.symlink_to(real_fp8)
            sym_map = tmp_dir / "symlink_assets.yaml"
            sym_map.write_text(
                yaml.safe_dump(
                    {
                        "glm-5.3-mxfp4": "/models/glm-5.3-mxfp4",
                        "glm-5.3-fp8": str(real_fp8),
                        "glm-5.3-bf16": str(sym_bf16),
                    },
                    sort_keys=False,
                )
            )
            with self.assertRaisesRegex(
                ValidationError, r"assets_map resolves model asset.*colliding with"
            ):
                resolve_recipe(rec_path, variant="bf16_810e", assets_map_path=sym_map)

            # 2. Distinct paths pass as positive control.
            distinct_map = tmp_dir / "distinct_assets.yaml"
            distinct_map.write_text(
                yaml.safe_dump(
                    {
                        "glm-5.3-mxfp4": "/models/glm-5.3-mxfp4",
                        "glm-5.3-fp8": "/models/glm-5.3-fp8",
                        "glm-5.3-bf16": "/models/glm-5.3-bf16",
                    },
                    sort_keys=False,
                )
            )
            res_bf16 = resolve_recipe(
                rec_path, variant="bf16_810e", assets_map_path=distinct_map
            )
            self.assertEqual(
                res_bf16["argv"][res_bf16["argv"].index("--model-path") + 1],
                "/models/glm-5.3-bf16",
            )

            # 3. Exempted variant may share checkpoint via assets_map, while unexempted sibling colliding with it fails.
            exempt_rec = copy.deepcopy(glm_doc)
            exempt_rec["variants"]["fp8"]["allow_shared_fields"] = ["assets"]
            exempt_path = tmp_dir / "GLM-5.3-exempt.yaml"
            exempt_path.write_text(yaml.safe_dump(exempt_rec, sort_keys=False))

            shared_ok_map = tmp_dir / "shared_ok.yaml"
            shared_ok_map.write_text(
                yaml.safe_dump(
                    {
                        "glm-5.3-mxfp4": "/models/shared",
                        "glm-5.3-fp8": "/models/shared/",
                        "glm-5.3-bf16": "/models/bf16",
                    },
                    sort_keys=False,
                )
            )
            res_shared = resolve_recipe(
                exempt_path, variant="fp8", assets_map_path=shared_ok_map
            )
            self.assertEqual(
                res_shared["argv"][res_shared["argv"].index("--model-path") + 1],
                "/models/shared/",
            )

            shared_collide_map = tmp_dir / "shared_collide.yaml"
            shared_collide_map.write_text(
                yaml.safe_dump(
                    {
                        "glm-5.3-mxfp4": "/models/mxfp4",
                        "glm-5.3-fp8": "/models/shared",
                        "glm-5.3-bf16": "/models/shared/",
                    },
                    sort_keys=False,
                )
            )
            with self.assertRaisesRegex(
                ValidationError,
                r"bf16_810e: assets_map resolves.*colliding with variant 'fp8'",
            ):
                resolve_recipe(
                    exempt_path, variant="bf16_810e", assets_map_path=shared_collide_map
                )

    def test_stray_serving_recipe_scan_blocks_wild_copies_and_allows_repo(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shutil.copytree(REPO_ROOT / "test/ppu", root / "test/ppu")
            (root / "configs").mkdir()
            (root / "configs/other.yaml").write_text(
                "schema_version: custom/v1\nfoo: bar\n", encoding="utf-8"
            )
            valid_recipe = (root / "test/ppu/recipes/Qwen/Qwen3.8-27B.yaml").read_text(
                encoding="utf-8"
            )
            escaped_recipe = valid_recipe.replace(
                "schema_version: ppu-serving/v1",
                'schema_version: "ppu-serving\\u002fv1"',
                1,
            )
            quoted_unescaped = valid_recipe.replace(
                "schema_version: ppu-serving/v1",
                '"schema_version": ppu-serving/v1',
                1,
            )
            quoted_escaped = valid_recipe.replace(
                "schema_version: ppu-serving/v1",
                '"schema_version": "ppu-serving\\u002fv1"',
                1,
            )
            flow_escaped = json.dumps(
                yaml.safe_load(valid_recipe), ensure_ascii=True
            ).replace('"ppu-serving/v1"', '"ppu-serving\\u002fv1"', 1)

            with patch("ppu_recipe.REPO_ROOT", root):
                self.assertEqual(scan_stray_serving_recipes(root), [])
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(
                        ppu_recipe_main(
                            ["validate", "--all", "--sglang-parser", "skip"]
                        ),
                        0,
                    )

                stray = root / "test/ppu/candidate_case/light_perf/Qwen3.8-27B.yaml"
                stray.parent.mkdir(parents=True)
                stray.write_text(valid_recipe, encoding="utf-8")
                err_all = io.StringIO()
                with contextlib.redirect_stderr(err_all):
                    rc_all = ppu_recipe_main(
                        ["validate", "--all", "--sglang-parser", "skip"]
                    )
                self.assertEqual(rc_all, 1)
                self.assertIn("stray 'ppu-serving/v1'", err_all.getvalue())
                with self.assertRaisesRegex(ValidationError, "must reside under"):
                    validate_paths([stray], sglang_parser_mode="skip")
                stray.unlink()

                for rel, body in (
                    ("configs/multi.yml", "---\nfoo: 1\n---\n" + valid_recipe),
                    ("test/ppu/recipes/Qwen/Stray.yml", valid_recipe),
                    ("test/ppu/recipes/Qwen/.hidden.yaml", escaped_recipe),
                    (
                        "configs/tag_unescaped.yml",
                        "---\nref: !Ref CommonSetting\n---\n" + quoted_unescaped,
                    ),
                    (
                        "configs/tag_escaped.yaml",
                        "---\nref: !Ref CommonSetting\n---\n" + quoted_escaped,
                    ),
                    (
                        "configs/jinja_broken.yml",
                        "---\nfoo: {{ broken }\n---\n" + quoted_escaped,
                    ),
                    (
                        "configs/jinja_broken_inline_flow.yml",
                        "---\nfoo: {{ broken }\n--- " + flow_escaped + "\n",
                    ),
                ):
                    target = root / rel
                    target.write_text(body, encoding="utf-8")
                    with self.assertRaisesRegex(ValidationError, re.escape(rel)):
                        scan_stray_serving_recipes(root)
                    for cli_args in (
                        ["validate", "--sglang-parser", "skip"],
                        ["validate", "--all", "--sglang-parser", "skip"],
                    ):
                        err_cli = io.StringIO()
                        with contextlib.redirect_stderr(err_cli):
                            rc_cli = ppu_recipe_main(cli_args)
                        self.assertEqual(rc_cli, 1)
                        self.assertIn(rel, err_cli.getvalue())
                    target.unlink()

                benign_tag = root / "configs/tag_benign.yaml"
                benign_tag.write_text(
                    '---\nref: !Ref CommonSetting\n---\n"schema_version": custom/v1\n',
                    encoding="utf-8",
                )
                self.assertEqual(scan_stray_serving_recipes(root), [])
                benign_tag.unlink()

    def test_resolved_command_diff_and_pr_template(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base_dir = root / "base"
            head_dir = root / "head"
            shutil.copytree(REPO_ROOT / "test/ppu", base_dir / "test/ppu")
            shutil.copytree(REPO_ROOT / "test/ppu", head_dir / "test/ppu")

            self.assertEqual(
                render_resolved_diff_markdown(
                    base_root=base_dir,
                    head_root=head_dir,
                    only_when_changed=True,
                    include_signoff_hint=True,
                ),
                "",
            )

            qwen_head = head_dir / "test/ppu/recipes/Qwen/Qwen3.8-27B.yaml"
            qwen_doc = _load_yaml(qwen_head)
            qwen_doc["ppu"]["topology"]["devices_per_node"] = 4
            qwen_doc["ppu"]["external_env"] = ["SGLANG_NSA_DUAL_STREAM"]
            qwen_doc["variants"]["default"]["extra_args"] = [
                "--tp-size",
                "4",
                "--dtype",
                "bfloat16",
                "--context-length",
                "16384",
                "--disable-custom-all-reduce",
                "--trust-remote-code",
            ]
            qwen_doc["model"]["base_env"] = {"SGLANG_NSA_DUAL_STREAM": "1"}
            qwen_head.write_text(yaml.safe_dump(qwen_doc, sort_keys=False))

            qwen_pol_head = head_dir / "test/ppu/policy/models/qwen3.8-27b.yaml"
            qwen_pol_doc = _load_yaml(qwen_pol_head)
            glm_pol_doc = _load_yaml(head_dir / "test/ppu/policy/models/glm-5.3.yaml")
            qwen_pol_doc["accuracy_gate"] = copy.deepcopy(glm_pol_doc["accuracy_gate"])
            qwen_pol_doc["tiers"]["model_sanity"] = copy.deepcopy(
                glm_pol_doc["tiers"]["model_sanity"]
            )
            qwen_pol_head.write_text(yaml.safe_dump(qwen_pol_doc, sort_keys=False))

            diff_md = render_resolved_diff_markdown(
                base_root=base_dir,
                head_root=head_dir,
                only_when_changed=True,
                include_signoff_hint=True,
            )
            self.assertIn("## Resolved Command Diff (base -> head)", diff_md)
            self.assertIn("test/ppu/recipes/Qwen/Qwen3.8-27B.yaml", diff_md)
            self.assertIn("--tp-size 2", diff_md)
            self.assertIn("--tp-size 4", diff_md)
            self.assertIn("+ SGLANG_NSA_DUAL_STREAM=1", diff_md)
            self.assertIn("`—` -> `model_sanity`", diff_md)
            self.assertIn("### Model Recipe Sign-off Checklist", diff_md)

            meta_head = root / "meta_head"
            shutil.copytree(REPO_ROOT / "test/ppu", meta_head / "test/ppu")
            glm_meta = meta_head / "test/ppu/recipes/zai-org/GLM-5.3.yaml"
            glm_doc = _load_yaml(glm_meta)
            glm_doc["notes"] = (glm_doc.get("notes", "") + " Updated note.").strip()
            glm_meta.write_text(yaml.safe_dump(glm_doc, sort_keys=False))
            meta_md = render_resolved_diff_markdown(
                base_root=base_dir,
                head_root=meta_head,
                only_when_changed=True,
            )
            self.assertIn("_No resolved argv, env, or tier changes", meta_md)

            git_repo = root / "git_repo"
            shutil.copytree(REPO_ROOT / "test/ppu", git_repo / "test/ppu")
            subprocess.run(["git", "init", "-q"], cwd=git_repo, check=True)
            subprocess.run(
                ["git", "config", "user.name", "Test"], cwd=git_repo, check=True
            )
            subprocess.run(
                ["git", "config", "user.email", "test@example.com"],
                cwd=git_repo,
                check=True,
            )
            subprocess.run(["git", "add", "."], cwd=git_repo, check=True)
            subprocess.run(
                ["git", "commit", "-q", "--no-verify", "-m", "base"],
                cwd=git_repo,
                check=True,
            )
            base_sha = subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=git_repo, text=True
            ).strip()
            shutil.copy2(qwen_head, git_repo / "test/ppu/recipes/Qwen/Qwen3.8-27B.yaml")
            cli_md = render_resolved_diff_markdown(
                base_ref=base_sha,
                repo_root=git_repo,
                only_when_changed=True,
            )
            self.assertIn("--tp-size 4", cli_md)

            out_buf = io.StringIO()
            with contextlib.redirect_stdout(out_buf):
                rc = ppu_recipe_main(
                    [
                        "diff",
                        "--base-root",
                        str(base_dir),
                        "--head-root",
                        str(head_dir),
                        "--only-when-changed",
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertIn("Resolved Command Diff", out_buf.getvalue())

            tpl = (REPO_ROOT / ".github/pull_request_template.md").read_text(
                encoding="utf-8"
            )
            for required in (
                "Model Recipe Sign-off",
                "Resolved Command Diff",
                "HTTP 200",
                "replaces_legacy_cases",
            ):
                self.assertIn(required, tpl)

            self.assertEqual(_md_code("a``b"), "``` a``b ```")

            leak_base = root / "leak_base"
            shutil.copytree(REPO_ROOT / "test/ppu", leak_base / "test/ppu")
            qwen_leak = leak_base / "test/ppu/recipes/Qwen/10.24.3.8.yaml"
            qwen_leak.write_text(
                (leak_base / "test/ppu/recipes/Qwen/Qwen3.8-27B.yaml").read_text(
                    encoding="utf-8"
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValidationError, "ipv4_literal") as ctx:
                render_resolved_diff_markdown(
                    base_root=leak_base,
                    head_root=base_dir,
                    only_when_changed=True,
                )
            self.assertNotIn("10.24.3.8", str(ctx.exception))

            fake_cred = "ghp_REVIEW_ONLY_12345678"
            cred_rec = _load_yaml(REPO_ROOT / "test/ppu/recipes/zai-org/GLM-5.3.yaml")
            cred_rec["ppu"]["served_name"] = fake_cred
            cred_rec["variants"]["default"]["served_name"] = fake_cred
            cred_rec["variants"]["fp8"]["served_name"] = fake_cred
            with self.assertRaisesRegex(ValidationError, "redacted") as cred_ctx:
                validate_serving_recipe_structure(cred_rec, context="cred_leak")
            self.assertNotIn(fake_cred, str(cred_ctx.exception))

            cred_cli = root / "cred_cli"
            shutil.copytree(REPO_ROOT / "test/ppu", cred_cli / "test/ppu")
            cred_rec_path = cred_cli / "test/ppu/recipes/zai-org/GLM-5.3.yaml"
            cred_rec_path.write_text(yaml.safe_dump(cred_rec, sort_keys=False))
            proc = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts/ci/ppu/ppu_recipe.py"),
                    "validate",
                    str(cred_rec_path),
                    "--sglang-parser",
                    "skip",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 1)
            self.assertNotIn(fake_cred, proc.stdout)
            self.assertNotIn(fake_cred, proc.stderr)

            # Single-quoted Unicode escapes and block scalars in valid non-serving YAML
            # must not trigger OverflowError or false-positive stray detection.
            with tempfile.TemporaryDirectory() as stray_tmp:
                stray_root = Path(stray_tmp).resolve()
                (stray_root / "test/ppu/recipes/Qwen").mkdir(parents=True)
                (stray_root / "test/ppu/recipes/Qwen/Qwen3.8-27B.yaml").write_text(
                    (REPO_ROOT / "test/ppu/recipes/Qwen/Qwen3.8-27B.yaml").read_text(
                        encoding="utf-8"
                    ),
                    encoding="utf-8",
                )
                (stray_root / "docs").mkdir()
                (stray_root / "docs/safe_literal.yaml").write_text(
                    "custom: '\\UFFFFFFFF'\nliteral: 'ppu-serving\\u002fv1'\nnotes: |\n  schema_version: ppu-serving/v1\n",
                    encoding="utf-8",
                )
                (stray_root / "docs/single_quote_schema.yaml").write_text(
                    "schema_version: 'ppu-serving\\u002fv1'\n",
                    encoding="utf-8",
                )
                self.assertEqual(scan_stray_serving_recipes(stray_root), [])

            # Long github_pat_ suffixes and sibling variant names with credentials must
            # be completely redacted (zero leaked suffix), and plaintext auth flags/tokens
            # must be rejected before diff/validation output.
            long_pat = "github_pat_" + ("11ABCDEF_" * 9 + "XYZ9")
            sib_rec = _load_yaml(REPO_ROOT / "test/ppu/recipes/zai-org/GLM-5.3.yaml")
            sib_rec["variants"][long_pat] = copy.deepcopy(sib_rec["variants"]["fp8"])
            sib_rec["variants"][long_pat]["served_name"] = sib_rec["variants"]["fp8"][
                "served_name"
            ]
            with self.assertRaises(ValidationError) as sib_ctx:
                validate_serving_recipe_structure(sib_rec, context="sib_cred")
            self.assertNotIn("11ABCDEF", str(sib_ctx.exception))
            self.assertNotIn(long_pat, _redact_error_text(str(sib_ctx.exception)))

            sk_token = "sk-proj-REVIEW_ONLY_12345678901234567890"
            for flag_pair in (["--api-key", sk_token], [f"--api-key={sk_token}"]):
                auth_rec = _load_yaml(
                    REPO_ROOT / "test/ppu/recipes/Qwen/Qwen3.8-27B.yaml"
                )
                auth_rec["model"]["base_args"] = [
                    *auth_rec["model"]["base_args"],
                    *flag_pair,
                ]
                with self.assertRaisesRegex(
                    ValidationError, "credential/secret CLI flag|auth credential"
                ):
                    validate_serving_recipe_structure(auth_rec, context="auth_flag")

            # Even if a historical base snapshot contains an auth flag/key, diff must
            # either reject via the redaction gate or emit a sanitized <unresolved> row,
            # never leaking the credential or env secret. Direct diff redaction gate also
            # blocks plaintext --api-key / sk- / Bearer strings.
            auth_base = root / "auth_base"
            shutil.copytree(REPO_ROOT / "test/ppu", auth_base / "test/ppu")
            qwen_auth = auth_base / "test/ppu/recipes/Qwen/Qwen3.8-27B.yaml"
            auth_doc = _load_yaml(qwen_auth)
            auth_doc["model"]["base_args"].extend(["--api-key", sk_token])
            qwen_auth.write_text(
                yaml.safe_dump(auth_doc, sort_keys=False), encoding="utf-8"
            )
            diff_out = render_resolved_diff_markdown(
                base_root=auth_base,
                head_root=base_dir,
                only_when_changed=True,
            )
            self.assertIn("<unresolved:", diff_out)
            self.assertNotIn(sk_token, diff_out)
            with self.assertRaisesRegex(
                ValidationError, "credential/secret CLI flag|auth credential"
            ) as head_auth_ctx:
                render_resolved_diff_markdown(
                    base_root=base_dir,
                    head_root=auth_base,
                    only_when_changed=True,
                )
            self.assertNotIn(sk_token, _redact_error_text(str(head_auth_ctx.exception)))
            self.assertTrue(_scan_text(f"+ --api-key {sk_token}", context="diff_line"))
            self.assertTrue(
                _scan_text("Bearer secret_token_12345678", context="diff_line")
            )

            # Cover all SGLang SERVER_ARGS_SECRET_FIELD_NAMES, WATERMARK_SECRET_FIELD_NAMES,
            # argparse unambiguous prefixes, env vars, and generic auth suffixes without
            # false-positives on non-secret server/tokenizer/cache flags.
            admin_cred = "R2_REVIEW_ONLY_ADMIN_CREDENTIAL_123456789"
            for secret_flags in (
                ["--admin-api-key", admin_cred],
                [f"--admin-api-key={admin_cred}"],
                ["--admin-api", admin_cred],
                ["--ssl-keyfile-password", admin_cred],
                ["--hicache-storage-backend-extra-config", f'{{"ak":"{admin_cred}"}}'],
                ["--unified-cache-external-linker-config", f'{{"sk":"{admin_cred}"}}'],
                ["--watermark-key", admin_cred],
                ["--watermark-key-b", admin_cred],
                ["--watermark-config", f'{{"key":"{admin_cred}"}}'],
                ["--watermark-c", admin_cred],
                [f"--watermark-c={admin_cred}"],
                ["--watermark", admin_cred],
                [f"--watermark={admin_cred}"],
                ["--service-token", admin_cred],
                [f"--service-token={admin_cred}"],
            ):
                sec_rec = _load_yaml(
                    REPO_ROOT / "test/ppu/recipes/Qwen/Qwen3.8-27B.yaml"
                )
                sec_rec["model"]["base_args"] = [
                    *sec_rec["model"]["base_args"],
                    *secret_flags,
                ]
                with self.assertRaisesRegex(
                    ValidationError, "credential/secret CLI flag|auth credential"
                ):
                    validate_serving_recipe_structure(
                        sec_rec, context="sgl_secret_flag"
                    )
                joined = " ".join(secret_flags)
                self.assertTrue(_scan_text(joined, context="secret_scan"), secret_flags)
                self.assertNotIn(admin_cred, _redact_error_text(joined))

            env_rec = _load_yaml(REPO_ROOT / "test/ppu/recipes/Qwen/Qwen3.8-27B.yaml")
            env_rec["model"]["base_env"] = {"SGLANG_ADMIN_API_KEY": admin_cred}
            with self.assertRaisesRegex(
                ValidationError, "credential/secret env|credential env var"
            ) as e_ctx:
                validate_serving_recipe_structure(env_rec, context="sgl_secret_env")
            self.assertNotIn(admin_cred, str(e_ctx.exception))
            self.assertNotIn(
                admin_cred, _redact_error_text(f"SGLANG_ADMIN_API_KEY={admin_cred}")
            )

            admin_base = root / "admin_base"
            shutil.copytree(REPO_ROOT / "test/ppu", admin_base / "test/ppu")
            qwen_admin = admin_base / "test/ppu/recipes/Qwen/Qwen3.8-27B.yaml"
            admin_doc = _load_yaml(qwen_admin)
            admin_doc["model"]["base_args"].extend(["--admin-api-key", admin_cred])
            qwen_admin.write_text(
                yaml.safe_dump(admin_doc, sort_keys=False), encoding="utf-8"
            )
            admin_diff_out = render_resolved_diff_markdown(
                base_root=admin_base,
                head_root=base_dir,
                only_when_changed=True,
            )
            self.assertIn("<unresolved:", admin_diff_out)
            self.assertNotIn(admin_cred, admin_diff_out)
            with self.assertRaisesRegex(
                ValidationError, "credential/secret CLI flag|auth credential"
            ) as head_admin_ctx:
                render_resolved_diff_markdown(
                    base_root=base_dir,
                    head_root=admin_base,
                    only_when_changed=True,
                )
            self.assertNotIn(
                admin_cred, _redact_error_text(str(head_admin_ctx.exception))
            )

            # Unclosed-quote YAML parse errors containing SGLANG_ADMIN_API_KEY must be
            # scrubbed cleanly across both Python API (_load_yaml) and validate CLI stderr,
            # and historical SGLANG_TOKEN / MC_ACCESS_TOKEN in base snapshots must not leak.
            bad_yaml_path = admin_base / "test/ppu/recipes/Qwen/BrokenSecret.yaml"
            bad_yaml_path.write_text(
                f'model:\n  base_env:\n    SGLANG_ADMIN_API_KEY: "{admin_cred}\n',
                encoding="utf-8",
            )
            with self.assertRaises(ValidationError) as yaml_err_ctx:
                _load_yaml(bad_yaml_path)
            self.assertNotIn(admin_cred, str(yaml_err_ctx.exception))
            broken_cli = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts/ci/ppu/ppu_recipe.py"),
                    "validate",
                    str(bad_yaml_path),
                    "--sglang-parser",
                    "skip",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(broken_cli.returncode, 1)
            self.assertNotIn(admin_cred, broken_cli.stdout + broken_cli.stderr)

            token_base = root / "token_base"
            shutil.copytree(REPO_ROOT / "test/ppu", token_base / "test/ppu")
            qwen_tok = token_base / "test/ppu/recipes/Qwen/Qwen3.8-27B.yaml"
            tok_doc = _load_yaml(qwen_tok)
            tok_doc["model"]["base_env"] = {"SGLANG_TOKEN": admin_cred}
            qwen_tok.write_text(
                yaml.safe_dump(tok_doc, sort_keys=False), encoding="utf-8"
            )
            with self.assertRaisesRegex(
                ValidationError, "redaction gate blocked diff output"
            ) as tok_diff_ctx:
                render_resolved_diff_markdown(
                    base_root=token_base,
                    head_root=base_dir,
                    only_when_changed=True,
                )
            self.assertNotIn(admin_cred, str(tok_diff_ctx.exception))
            with self.assertRaisesRegex(
                ValidationError, "credential/secret env|credential env var"
            ) as head_tok_ctx:
                render_resolved_diff_markdown(
                    base_root=base_dir,
                    head_root=token_base,
                    only_when_changed=True,
                )
            self.assertNotIn(
                admin_cred, _redact_error_text(str(head_tok_ctx.exception))
            )
            self.assertTrue(
                _scan_text(f"- SGLANG_TOKEN={admin_cred}", context="diff_line")
            )

            # Non-secret server/cache/watermark/tokenizer flags must not be misclassified.
            for safe_flags in (
                ["--hicache-storage-backend", "mooncake"],
                ["--unified-cache-external-linker-backend", "local"],
                ["--watermark-context-window", "4"],
                ["--watermark-mixing-probability", "0.5"],
                ["--watermark-max-probability", "0.9"],
                ["--watermark-default-enabled"],
                ["--watermark-enforce-all"],
                ["--bucket-time-to-first-token", "1.0"],
                ["--kt-max-deferred-experts-per-token", "2"],
                ["--speculative-num-draft-tokens", "3"],
            ):
                safe_rec = _load_yaml(
                    REPO_ROOT / "test/ppu/recipes/Qwen/Qwen3.8-27B.yaml"
                )
                safe_rec["model"]["base_args"] = [
                    *safe_rec["model"]["base_args"],
                    *safe_flags,
                ]
                validate_serving_recipe_structure(safe_rec, context="safe_non_secret")
                self.assertEqual(
                    _scan_text(" ".join(safe_flags), context="safe_scan"), []
                )

    def test_runner_allows_variant_with_shared_tokenizer_asset(self):
        rev_mxfp4 = "a" * 40
        rev_fp8 = "b" * 40
        base_glm = _load_yaml(REPO_ROOT / "test/ppu/recipes/zai-org/GLM-5.3.yaml")
        mxfp4_id = base_glm["ppu"]["hf_model_id"]
        fp8_id = base_glm["variants"]["fp8"]["hf_model_id"]
        mxfp4_asset = base_glm["ppu"]["assets"]["model"]
        fp8_asset = base_glm["variants"]["fp8"]["assets"]["model"]
        self.assertNotEqual(mxfp4_asset, fp8_asset)

        def _make_snapshot(cache_root: Path, repo_id: str, revision: str) -> Path:
            folder = f"models--{repo_id.replace('/', '--')}"
            repo_dir = cache_root / folder
            (repo_dir / "refs").mkdir(parents=True, exist_ok=True)
            (repo_dir / "refs/main").write_text(revision)
            snap = repo_dir / "snapshots" / revision
            snap.mkdir(parents=True, exist_ok=True)
            for name in ("config.json", "tokenizer.json"):
                (snap / name).write_text("{}")
            (snap / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {"w": "weight.safetensors"}})
            )
            (snap / "weight.safetensors").write_bytes(b"fixture")
            return snap.resolve()

        for shared_tokenizer in (True, False):
            with (
                self.subTest(shared_tokenizer=shared_tokenizer),
                tempfile.TemporaryDirectory() as tmp,
            ):
                root = Path(tmp)
                shutil.copytree(REPO_ROOT / "test/ppu", root / "test/ppu")
                cache_root = root / "hf_cache"
                snap_mxfp4 = _make_snapshot(cache_root, mxfp4_id, rev_mxfp4)
                snap_fp8 = _make_snapshot(cache_root, fp8_id, rev_fp8)
                snapshots = {
                    (mxfp4_id, rev_mxfp4): str(snap_mxfp4),
                    (fp8_id, rev_fp8): str(snap_fp8),
                }

                glm_rec_path = root / "test/ppu/recipes/zai-org/GLM-5.3.yaml"
                if shared_tokenizer:
                    glm_doc = _load_yaml(glm_rec_path)
                    glm_doc["variants"]["fp8"]["assets"]["tokenizer"] = mxfp4_asset
                    glm_rec_path.write_text(yaml.safe_dump(glm_doc, sort_keys=False))
                    validate_serving_recipe_structure(
                        glm_doc, context="glm_shared_tokenizer"
                    )

                pol = _load_yaml(root / "test/ppu/policy/models/glm-5.3.yaml")
                pol["variant"] = "fp8"
                pol["tiers"] = {"fast_sanity": pol["tiers"]["fast_sanity"]}
                pol_path = root / "test/ppu/policy/models/glm-5.3-fp8.yaml"
                pol_path.write_text(yaml.safe_dump(pol, sort_keys=False))

                results_dir = root / "artifacts/results"
                results_dir.mkdir(parents=True)
                captured_configs = []

                @contextlib.contextmanager
                def fake_server(config, label, result_dict, timeout):
                    captured_configs.append((config, label, timeout))
                    result_dict["cold_start_s"] = 0.5
                    yield

                def fake_download(*, repo_id, revision, cache_dir, local_files_only):
                    self.assertTrue(local_files_only)
                    self.assertEqual(Path(cache_dir), cache_root)
                    return snapshots[(repo_id, revision)]

                fake_hf_modules = {
                    "huggingface_hub": SimpleNamespace(snapshot_download=fake_download),
                    "huggingface_hub.file_download": SimpleNamespace(
                        repo_folder_name=lambda *, repo_id, repo_type: (
                            f"models--{repo_id.replace('/', '--')}"
                        )
                    ),
                    "huggingface_hub.utils": SimpleNamespace(
                        validate_repo_id=lambda repo_id: None
                    ),
                }
                clean_env = {
                    k: v
                    for k, v in os.environ.items()
                    if k
                    not in {
                        "PPU_CI_HF_MODEL_REVISION",
                        "PPU_RECIPE_CONTAINER_MODEL",
                    }
                }
                clean_env.update(
                    {
                        "PPU_CI_HF_CACHE_ROOT": str(cache_root),
                        "HF_HUB_CACHE": str(cache_root),
                        "RECIPE_PPU_COUNT": "8",
                    }
                )
                with (
                    patch.dict(os.environ, clean_env, clear=True),
                    patch.dict(sys.modules, fake_hf_modules),
                    patch("ppu_recipe.REPO_ROOT", root),
                    patch("recipe_select.REPO_ROOT", root),
                    patch("recipe_runner.REPO_ROOT", root),
                    patch("recipe_runner.RESULTS", results_dir),
                    patch("recipe_runner.phase"),
                    patch("recipe_runner.server", side_effect=fake_server),
                    patch("recipe_runner.probes") as mock_probes,
                ):
                    run(pol_path, "fast_sanity", 1.0)
                    mock_probes.assert_called_once()
                    self.assertEqual(len(captured_configs), 1)
                    cfg, _, _ = captured_configs[0]
                    self.assertEqual(cfg["resolved_model"], str(snap_fp8))
                    self.assertEqual(cfg["resolved_tokenizer"], str(snap_fp8))
                    assets_written = json.loads(
                        (results_dir.parent / "assets.json").read_text()
                    )
                    self.assertEqual(assets_written, {fp8_asset: str(snap_fp8)})

                    if shared_tokenizer:
                        explicit_tok_map = root / "artifacts/explicit-tok-assets.json"
                        explicit_tok_map.write_text(
                            json.dumps(
                                {fp8_asset: str(snap_fp8), mxfp4_asset: str(snap_mxfp4)}
                            )
                        )
                        explicit_cfg = resolve_recipe(
                            glm_rec_path,
                            policy_path=pol_path,
                            tier="fast_sanity",
                            assets_map_path=explicit_tok_map,
                            served_model_name="recipe-model",
                        )
                        self.assertEqual(explicit_cfg["resolved_model"], str(snap_fp8))
                        self.assertEqual(
                            explicit_cfg["resolved_tokenizer"], str(snap_mxfp4)
                        )

                        colliding_map = root / "artifacts/colliding-assets.json"
                        colliding_map.write_text(
                            json.dumps(
                                {fp8_asset: str(snap_fp8), mxfp4_asset: str(snap_fp8)}
                            )
                        )
                        with self.assertRaisesRegex(
                            ValidationError,
                            "colliding with default/top-level checkpoint",
                        ):
                            resolve_recipe(
                                glm_rec_path,
                                policy_path=pol_path,
                                tier="fast_sanity",
                                assets_map_path=colliding_map,
                                served_model_name="recipe-model",
                            )

    def test_oam_810e_anti_contention_and_changed_files_expansion(self):
        default_fast = select("fast_sanity", "")["include"]
        core_810e = [item for item in default_fast if item.get("board") == "OAM-810E"]
        self.assertEqual(
            core_810e,
            [
                {
                    "model": "kimi-k2.6-810e-w4a8",
                    "ppu_count": 8,
                    "board": "OAM-810E",
                },
                {
                    "model": "qwen3.8-27b-810e-bf16",
                    "ppu_count": 1,
                    "board": "OAM-810E",
                },
            ],
        )

        # Touching a recipe expands its on-change 810E policy.
        by_recipe = select(
            "fast_sanity",
            "",
            changed_files=["test/ppu/recipes/zai-org/GLM-5.3-Flash.yaml"],
        )["include"]
        self.assertIn(
            {"model": "glm-5.3-flash-810e-w8a8", "ppu_count": 16, "board": "OAM-810E"},
            by_recipe,
        )

        # Touching a policy or golden expands the corresponding 810E policy.
        by_policy = select(
            "fast_sanity",
            "",
            changed_files=["test/ppu/policy/models/minimax-m3-810e-w8a8.yaml"],
        )["include"]
        self.assertIn(
            {"model": "minimax-m3-810e-w8a8", "ppu_count": 16, "board": "OAM-810E"},
            by_policy,
        )
        by_golden = select(
            "fast_sanity",
            "",
            changed_files=[
                "test/ppu/golden/accuracy_qwen3.8_flash_next_bf16_810e.json"
            ],
        )["include"]
        self.assertIn(
            {
                "model": "qwen3.8-flash-next-810e-bf16",
                "ppu_count": 4,
                "board": "OAM-810E",
            },
            by_golden,
        )

        # Explicit model_filter or include_all_810e=True exposes all 7 fast_sanity 810E policies.
        all_fast_810e = [
            item
            for item in select("fast_sanity", "", include_all_810e=True)["include"]
            if item.get("board") == "OAM-810E"
        ]
        self.assertEqual(len(all_fast_810e), 7)
        self.assertEqual(
            select("fast_sanity", "deepseek-v4.1-flash-810e-w8a8"),
            {
                "include": [
                    {
                        "model": "deepseek-v4.1-flash-810e-w8a8",
                        "ppu_count": 16,
                        "board": "OAM-810E",
                    }
                ]
            },
        )

        # Nightly/model_sanity runs all 21 policies (13 M890 + 8 810E).
        all_nightly = select("model_sanity", "")["include"]
        self.assertEqual(len(all_nightly), 21)
        self.assertEqual(
            sum(1 for item in all_nightly if item.get("board") == "OAM-810E"), 8
        )
        self.assertEqual(sum(1 for item in all_nightly if "board" not in item), 13)

        with self.assertRaisesRegex(ValueError, "missing golden_model_key"):
            golden_path_for({"hardware": "zhenwu_810e"})

        # validate_paths rejects >3 pr_default:true 810E policies and non-bool pr_default.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shutil.copytree(REPO_ROOT / "test/ppu", root / "test/ppu")
            fourth = root / "test/ppu/policy/models/minimax-m3-810e-w8a8.yaml"
            fourth_doc = _load_yaml(fourth)
            fourth_doc["tiers"]["fast_sanity"]["pr_default"] = True
            fourth.write_text(yaml.safe_dump(fourth_doc, sort_keys=False))
            extra = root / "test/ppu/policy/models/glm-5.3-flash-810e-w8a8.yaml"
            extra_doc = _load_yaml(extra)
            extra_doc["tiers"]["fast_sanity"]["pr_default"] = True
            extra.write_text(yaml.safe_dump(extra_doc, sort_keys=False))
            with (
                patch("ppu_recipe.REPO_ROOT", root),
                patch("recipe_select.REPO_ROOT", root),
            ):
                with self.assertRaisesRegex(
                    ValidationError,
                    r"at most 3 single-node zhenwu_810e fast_sanity policies",
                ):
                    validate_paths(
                        sorted((root / "test/ppu/policy").rglob("*.yaml")),
                        sglang_parser_mode="skip",
                    )

            bad_bool = copy.deepcopy(fourth_doc)
            bad_bool["tiers"]["fast_sanity"]["pr_default"] = "yes"
            with self.assertRaisesRegex(
                ValidationError, r"tiers\.fast_sanity\.pr_default must be a bool"
            ):
                validate_policy_structure(bad_bool, context="bad_pr_default")

    def test_oam_810e_baseline_collection_publish_and_workflow_contract(self):
        base = fast_result()
        base.pop("layer_override")
        base.update(
            {
                "model": "qwen3.8-27b-810e-bf16",
                "tier": "model_sanity",
                "route": "prebuilt-image",
                "runtime_versions": {"sglang": "0.5.23", "torch": "2.13.0"},
                "board": "OAM-810E",
                "eval_s": 60,
                "bench_s": 15,
                "gsm8k_count": 1319,
                "gsm8k_correct": 1200,
                "gsm8k_score": round(1200 / 1319, 4),
                "baseline_established": False,
                "kv_gauge_zero_verified": True,
                "c1_passed": True,
                "c16_passed": True,
                "cache_mode": "sanity_throughput_guard",
            }
        )
        validate(base)

        # Reject claiming golden comparison or baseline_established=True while checked-in golden is absent.
        with self.assertRaisesRegex(ValueError, "claim a golden comparison"):
            validate({**base, "golden_score": 0.91})
        with self.assertRaisesRegex(ValueError, "claim a golden comparison"):
            validate(
                {
                    **base,
                    "baseline_established": True,
                    "golden_score": round(1200 / 1319, 4),
                    "accuracy_within_band": True,
                }
            )
        with self.assertRaisesRegex(ValueError, "claim a golden comparison"):
            validate({**base, "baseline_established": True})

        # Reject baseline_established: False or spoofed golden_score on ZW-M890P with checked-in golden.
        with self.assertRaisesRegex(ValueError, "unexpected Recipe board"):
            validate(
                {
                    **base,
                    "model": "glm-5.3",
                    "board": "ZW-M890P",
                }
            )
        m890_record = {k: v for k, v in base.items() if k != "board"}
        m890_record["model"] = "glm-5.3"
        with self.assertRaisesRegex(ValueError, "passing result lacks evidence"):
            validate(m890_record)
        with self.assertRaisesRegex(ValueError, "did not meet golden gate"):
            validate(
                {
                    **m890_record,
                    "golden_score": 0.9689,
                    "accuracy_within_band": True,
                }
            )
        # Passing M890 with exact checked-in golden passes; spoofed golden_score fails.
        m890_pass = {
            **m890_record,
            "gsm8k_correct": 1278,
            "gsm8k_score": 0.9689,
            "golden_score": 0.9689,
            "accuracy_within_band": True,
            "baseline_established": True,
        }
        validate(m890_pass)
        with self.assertRaisesRegex(ValueError, "did not meet golden gate"):
            validate({**m890_pass, "golden_score": 0.95})

        # Verify _policy_contract matches resolve_recipe across all registered policies and handles quoted YAML keys.
        import recipe_publish as rp_mod
        from recipe_publish import _policy_contract

        for pol_path in sorted((REPO_ROOT / "test/ppu/policy/models").glob("*.yaml")):
            pol_doc = _load_yaml(pol_path)
            resolved = resolve_recipe(
                REPO_ROOT / pol_doc["recipe"],
                policy_path=pol_path,
                tier=next(iter(pol_doc["tiers"])),
            )
            contract = _policy_contract(pol_path)
            exp_board = (
                "OAM-810E" if resolved["hardware"] == "zhenwu_810e" else "ZW-M890P"
            )
            self.assertEqual(contract["expected_board"], exp_board, pol_path.name)
            self.assertEqual(
                contract["golden_model_key"],
                resolved.get("golden_model_key"),
                pol_path.name,
            )
            if contract["golden_model_key"]:
                g_rel, g_chip = golden_path_for(resolved)
                g_file = REPO_ROOT / g_rel
                self.assertEqual(contract["chip"], g_chip, pol_path.name)
                if g_file.is_file():
                    self.assertEqual(
                        contract["expected_golden_score"],
                        float(json.loads(g_file.read_text())["score"]),
                        pol_path.name,
                    )
                else:
                    self.assertIsNone(contract["expected_golden_score"], pol_path.name)

        with tempfile.TemporaryDirectory() as tmp:
            qroot = Path(tmp)
            qpol_dir = qroot / "test/ppu/policy/models"
            qrec_dir = qroot / "test/ppu/recipes/Qwen"
            qpol_dir.mkdir(parents=True)
            qrec_dir.mkdir(parents=True)
            qpol_path = qpol_dir / "quoted.yaml"
            qrec_path = qrec_dir / "Quoted.yaml"
            qrec_path.write_text(
                "ppu:\n  'golden_model_key': 'qwen3.8_27b_bf16'\nvariants:\n  bf16_810e:\n    precision: bf16\n"
            )
            qpol_path.write_text(
                '\'hardware\': "zhenwu_810e"\nrecipe: test/ppu/recipes/Qwen/Quoted.yaml\nvariant: "bf16_810e"\n'
            )
            with patch.object(rp_mod, "MODEL_POLICY_ROOT", qpol_dir):
                qcontract = rp_mod._policy_contract(qpol_path)
            self.assertEqual(qcontract["expected_board"], "OAM-810E")
            self.assertEqual(qcontract["golden_model_key"], "qwen3.8_27b_bf16")

        # P1-1 direct launcher & runner board mismatch rejections.
        script = str(REPO_ROOT / "scripts/ci/ppu/recipe_publish.py")
        for args, ok in (
            (["--check-board", "deepseek-v4-flash-810e-w8a8", "OAM-810E"], True),
            (["--check-board", "deepseek-v4-flash-810e-w8a8", "ZW-M890P"], False),
            (["--check-board", "glm-5.3", "OAM-810E"], False),
        ):
            proc = subprocess.run([sys.executable, "-B", script, *args], check=False)
            self.assertEqual(proc.returncode == 0, ok, args)

        with patch.dict(
            os.environ,
            {"RECIPE_PPU_COUNT": "8", "PPU_CI_BOARD": "ZW-M890P"},
            clear=False,
        ):
            with self.assertRaisesRegex(
                ValueError, "incorrect recipe board for policy hardware"
            ):
                run(
                    REPO_ROOT
                    / "test/ppu/policy/models/deepseek-v4-flash-810e-w8a8.yaml",
                    "model_sanity",
                    0,
                )

        cluster_sh = (REPO_ROOT / "scripts/ci/ppu/run_recipe_cluster.sh").read_text(
            encoding="utf-8"
        )
        self.assertIn('--check-board "$MODEL_KEY" "$PPU_CI_BOARD"', cluster_sh)
        self.assertIn('"PPU_CI_BOARD"', cluster_sh)

        # Verify nightly workflow wires --changed-files-file and PPU_CI_BOARD.
        workflow_text = (
            REPO_ROOT / ".github/workflows/nightly-test-ppu.yml"
        ).read_text(encoding="utf-8")
        self.assertIn("--changed-files-file", workflow_text)
        self.assertIn("PPU_CI_BOARD: ${{ matrix.board || 'ZW-M890P' }}", workflow_text)

    def test_810e_dsv4_nightly_only_and_qwen_probe_isolation(self):
        dsv4_recipe = REPO_ROOT / "test/ppu/recipes/deepseek-ai/DeepSeek-V4-Flash.yaml"
        dsv4_810e_pol = DEFAULT_POLICY_ROOT / "models/deepseek-v4-flash-810e-w8a8.yaml"
        dsv4_890p_pol = DEFAULT_POLICY_ROOT / "models/deepseek-v4-flash.yaml"
        qwen_810e_pol = DEFAULT_POLICY_ROOT / "models/qwen3.8-27b-810e-bf16.yaml"

        dsv4_810e_doc = _load_yaml(dsv4_810e_pol)
        self.assertEqual(sorted(dsv4_810e_doc["tiers"]), ["model_sanity"])
        self.assertNotIn("fast_sanity", dsv4_810e_doc["tiers"])

        all_fast_keys = [
            item["model"]
            for item in select("fast_sanity", "", include_all_810e=True)["include"]
        ]
        self.assertNotIn("deepseek-v4-flash-810e-w8a8", all_fast_keys)
        changed_fast_keys = [
            item["model"]
            for item in select(
                "fast_sanity",
                "",
                changed_files=[
                    "test/ppu/recipes/deepseek-ai/DeepSeek-V4-Flash.yaml",
                    "test/ppu/policy/models/deepseek-v4-flash-810e-w8a8.yaml",
                ],
            )["include"]
        ]
        self.assertNotIn("deepseek-v4-flash-810e-w8a8", changed_fast_keys)
        self.assertIn("deepseek-v4-flash", changed_fast_keys)
        nightly_keys = [item["model"] for item in select("model_sanity", "")["include"]]
        self.assertIn("deepseek-v4-flash-810e-w8a8", nightly_keys)

        nightly_810e = resolve_recipe(
            dsv4_recipe, policy_path=dsv4_810e_pol, tier="model_sanity"
        )
        fast_890p = resolve_recipe(
            dsv4_recipe, policy_path=dsv4_890p_pol, tier="fast_sanity"
        )
        self.assertNotIn("SGLANG_JIT_DEEPGEMM_PRECOMPILE", nightly_810e["server_env"])
        self.assertNotIn("SGLANG_JIT_DEEPGEMM_PRECOMPILE", fast_890p["server_env"])

        qwen_doc = _load_yaml(qwen_810e_pol)
        self.assertEqual(
            qwen_doc["tiers"]["fast_sanity"]["probe"],
            {
                "prompt": "Compute 6 * 7 and reply with the integer only.",
                "max_tokens": 16,
                "temperature": 1.0,
                "top_p": 1.0,
                "top_k": -1,
                "seed": 42,
            },
        )

    def test_oam_810e_whole_node_caps_memory_at_1600gi(self):
        with tempfile.TemporaryDirectory() as temp:
            result = dict(fast_result(), model="glm-5.3")
            root = Path(temp)
            workspace = root / "checkout"
            staging = root / "staging"
            retained = root / "retained"
            tools = root / "bin"
            backend = workspace / ".ppu-infra/cluster-run/scripts"
            payloads = workspace / "wheels"
            for folder in (staging, retained, tools, backend, payloads):
                folder.mkdir(parents=True)
            scripts = workspace / "scripts/ci/ppu"
            shutil.copytree(REPO_ROOT / "scripts/ci/ppu", scripts)
            shutil.copytree(DEFAULT_POLICY_ROOT, workspace / "test/ppu/policy")
            (scripts / "recipe_bundle.py").write_text("# Verified separately\n")
            (payloads / "recipe-manifest.json").write_text(
                json.dumps({"recipe_tree_sha256": result["recipe_tree_sha256"]})
            )
            summary = {
                "outcome": "pass",
                "parser_checked": True,
                "sse_verified": True,
                "cold_start_s": 3.0,
                "queue_s": 0,
                "layer_override": None,
                "config_digest": result["config_digest"],
            }
            (workspace / "fixture.json").write_text(json.dumps(summary))
            (tools / "git").write_text(
                '#!/bin/bash\ncase "$1" in -C) echo 96e25147971f5d2a04d828f8ad508cae38a4fa8a;; '
                f"*) echo {result['source_sha']};; esac\n"
            )
            kube_content = json.dumps(
                {
                    "status": {
                        "containerStatuses": [
                            {
                                "name": "worker",
                                "imageID": "docker-pullable://registry.internal/team/sglang"
                                + result["runtime_image"],
                            }
                        ]
                    }
                }
            )
            (tools / "kubectl").write_text(
                f"#!/bin/bash\nif [[ \"$*\" == *'get pod '* ]]; then echo '{kube_content}'; fi\n"
            )
            (tools / "timeout").write_text('#!/bin/bash\nshift\nexec "$@"\n')
            for tool in tools.iterdir():
                tool.chmod(0o700)
            captured_opts = root / "captured-container-options.txt"
            (backend / "submit.sh").write_text(
                f'printf "%s" "$CONTAINER_OPTIONS" > "{captured_opts}"\n'
                'printf "job_status=scheduled\\nstart_time=1\\ndeadline=2\\nqueue_duration_seconds=3\\n" >> "$GITHUB_OUTPUT"\n'
            )
            (backend / "monitor.sh").write_text(
                'mkdir -p "$PPU_CI_WORKER_ARTIFACT_DIR/results"\n'
                'cp fixture.json "$PPU_CI_WORKER_ARTIFACT_DIR/results/summary.json"\n'
                'echo job_status=succeeded >> "$GITHUB_OUTPUT"\n'
            )
            (backend / "cleanup.sh").write_text(
                'unlink "$SOURCE_STAGE_DIR"\necho job_status=succeeded >> "$GITHUB_OUTPUT"\n'
            )
            cases = [
                (
                    "glm-5.3-flash-810e-w8a8",
                    "OAM-810E",
                    "16",
                    'shm_size: "128Gi"\nmemory: "1600Gi"',
                ),
                ("kimi-k2.6-810e-w4a8", "OAM-810E", "8", 'shm_size: "128Gi"'),
                ("glm-5.3", "ZW-M890P", "8", 'shm_size: "128Gi"'),
            ]
            for idx, (model_key, board, ppu_count, expected_opts) in enumerate(
                cases, 1
            ):
                with self.subTest(model=model_key, board=board, ppu_count=ppu_count):
                    (workspace / "ppu-public/recipe.json").unlink(missing_ok=True)
                    captured_opts.unlink(missing_ok=True)
                    export_env = {
                        "PATH": os.pathsep.join(
                            (
                                str(tools),
                                str(Path(sys.executable).parent),
                                os.environ["PATH"],
                            )
                        ),
                        "TIER": "fast_sanity",
                        "MODEL_KEY": model_key,
                        "PPU_CI_BOARD": board,
                        "RECIPE_PPU_COUNT": ppu_count,
                        "PPU_PUBLIC_SUMMARY": str(root / "gha-summary"),
                        "GITHUB_WORKSPACE": str(workspace),
                        "RUNNER_TEMP": str(root / "runner-temp"),
                        "GITHUB_RUN_ID": str(200 + idx),
                        "GITHUB_RUN_ATTEMPT": "1",
                        "PPU_CI_K8S_CONFIG_SHA256": "",
                        "PPU_CI_K8S_LOADED_CONFIG_SHA256": "",
                        "PPU_CI_PRIVATE_RESULTS_ROOT": str(retained),
                        "PPU_CI_K8S_PRIVATE_WORKER_ROOT": str(retained),
                        "PPU_CI_K8S_STAGE_ROOT": str(staging),
                        "PPU_CI_SOURCE_SHA": result["source_sha"],
                        "PPU_CI_JIT_ROOT": str(root / "jit"),
                        "PPU_CI_HF_CACHE_ROOT": str(root / "cache"),
                        "PPU_CI_GLM53_MODEL_REVISION": "c" * 40,
                        "PPU_CI_DSV4_FLASH_MODEL_REVISION": "d" * 40,
                        "PPU_CI_K8S_RUNTIME_DIGEST": "registry.internal/team/sglang"
                        + result["runtime_image"],
                    }
                    process = subprocess.run(
                        ["bash", str(scripts / "run_recipe_cluster.sh")],
                        cwd=workspace,
                        env=export_env,
                        capture_output=True,
                        text=True,
                        timeout=20,
                    )
                    self.assertEqual(
                        process.returncode, 0, process.stdout + process.stderr
                    )
                    self.assertEqual(
                        captured_opts.read_text(encoding="utf-8"), expected_opts
                    )

    def test_cluster_keepalive_emits_safe_heartbeat_and_cleans_up_sleep(self):
        import signal
        import time

        real_sleep = shutil.which("sleep")
        self.assertIsNotNone(real_sleep)
        injected = "/" + "nas" + "_aisw/fixture " + ".".join(("10", "4", "5", "6"))
        with tempfile.TemporaryDirectory() as temp:
            result = dict(fast_result(), model="glm-5.3")
            root = Path(temp)
            workspace = root / "checkout"
            staging = root / "staging"
            retained = root / "retained"
            tools = root / "bin"
            backend = workspace / ".ppu-infra/cluster-run/scripts"
            payloads = workspace / "wheels"
            for folder in (staging, retained, tools, backend, payloads):
                folder.mkdir(parents=True)
            scripts = workspace / "scripts/ci/ppu"
            shutil.copytree(REPO_ROOT / "scripts/ci/ppu", scripts)
            shutil.copytree(DEFAULT_POLICY_ROOT, workspace / "test/ppu/policy")
            (scripts / "recipe_bundle.py").write_text("# Verified separately\n")
            (payloads / "recipe-manifest.json").write_text(
                json.dumps({"recipe_tree_sha256": result["recipe_tree_sha256"]})
            )
            summary = {
                "outcome": "pass",
                "parser_checked": True,
                "sse_verified": True,
                "cold_start_s": 3.0,
                "queue_s": 0,
                "layer_override": None,
                "config_digest": result["config_digest"],
            }
            (workspace / "fixture.json").write_text(json.dumps(summary))
            (tools / "git").write_text(
                '#!/bin/bash\ncase "$1" in -C) echo 96e25147971f5d2a04d828f8ad508cae38a4fa8a;; '
                f"*) echo {result['source_sha']};; esac\n"
            )
            kube_content = json.dumps(
                {
                    "status": {
                        "containerStatuses": [
                            {
                                "name": "worker",
                                "imageID": "docker-pullable://registry.internal/team/sglang"
                                + result["runtime_image"],
                            }
                        ]
                    }
                }
            )
            (tools / "kubectl").write_text(
                f"#!/bin/bash\nif [[ \"$*\" == *'get pod '* ]]; then echo '{kube_content}'; fi\n"
            )
            (tools / "timeout").write_text('#!/bin/bash\nshift\nexec "$@"\n')
            for tool in tools.iterdir():
                tool.chmod(0o700)
            (backend / "submit.sh").write_text(
                f'"{real_sleep}" 1.8\n'
                'printf "%s\\n" "$INJECTED_FIXTURE"\n'
                'printf "job_status=scheduled\\nstart_time=1\\ndeadline=2\\nqueue_duration_seconds=3\\n" >> "$GITHUB_OUTPUT"\n'
            )
            (backend / "monitor.sh").write_text(
                'mkdir -p "$PPU_CI_WORKER_ARTIFACT_DIR/results"\n'
                'cp fixture.json "$PPU_CI_WORKER_ARTIFACT_DIR/results/summary.json"\n'
                'echo job_status=succeeded >> "$GITHUB_OUTPUT"\n'
            )
            (backend / "cleanup.sh").write_text(
                'unlink "$SOURCE_STAGE_DIR"\necho job_status=succeeded >> "$GITHUB_OUTPUT"\n'
            )
            export_env = {
                "PATH": os.pathsep.join(
                    (
                        str(tools),
                        str(Path(sys.executable).parent),
                        os.environ["PATH"],
                    )
                ),
                "TIER": "fast_sanity",
                "MODEL_KEY": "glm-5.3",
                "RECIPE_PPU_COUNT": "8",
                "PPU_PUBLIC_SUMMARY": str(root / "gha-summary"),
                "GITHUB_WORKSPACE": str(workspace),
                "RUNNER_TEMP": str(root / "runner-temp"),
                "GITHUB_RUN_ID": "99",
                "GITHUB_RUN_ATTEMPT": "1",
                "PPU_CI_K8S_CONFIG_SHA256": "",
                "PPU_CI_K8S_LOADED_CONFIG_SHA256": "",
                "PPU_CI_PRIVATE_RESULTS_ROOT": str(retained),
                "PPU_CI_K8S_PRIVATE_WORKER_ROOT": str(retained),
                "PPU_CI_K8S_STAGE_ROOT": str(staging),
                "PPU_CI_SOURCE_SHA": result["source_sha"],
                "PPU_CI_JIT_ROOT": str(root / "jit"),
                "PPU_CI_HF_CACHE_ROOT": str(root / "cache"),
                "PPU_CI_GLM53_MODEL_REVISION": "c" * 40,
                "PPU_CI_DSV4_FLASH_MODEL_REVISION": "d" * 40,
                "PPU_CI_K8S_RUNTIME_DIGEST": "registry.internal/team/sglang"
                + result["runtime_image"],
                "PPU_CI_KEEPALIVE_INTERVAL_SECONDS": "1",
                "INJECTED_FIXTURE": injected,
            }
            process = subprocess.run(
                ["bash", str(scripts / "run_recipe_cluster.sh")],
                cwd=workspace,
                env=export_env,
                capture_output=True,
                text=True,
                timeout=20,
            )
            self.assertEqual(process.returncode, 0, process.stdout + process.stderr)
            self.assertIn(
                "[ppu-ci] keepalive phase=cluster_submit elapsed_s=1", process.stdout
            )
            combined_public = process.stdout + process.stderr
            self.assertNotIn(injected, combined_public)
            self.assertNotIn("registry.internal", combined_public)
            self.assertNotIn(str(retained), combined_public)

            # Immediate fd-3 & keepalive PID cleanup proof on a 60s interval:
            # if stop_keepalive failed to kill the single keepalive process,
            # subprocess.run(..., capture_output=True) would hang until timeout=5.
            (workspace / "ppu-public/recipe.json").unlink(missing_ok=True)
            (backend / "submit.sh").write_text(
                'printf "job_status=scheduled\\nstart_time=1\\ndeadline=2\\nqueue_duration_seconds=3\\n" >> "$GITHUB_OUTPUT"\n'
            )
            export_env["GITHUB_RUN_ID"] = "100"
            export_env["PPU_CI_KEEPALIVE_INTERVAL_SECONDS"] = "60"
            started_fast = time.monotonic()
            fast_proc = subprocess.run(
                ["bash", str(scripts / "run_recipe_cluster.sh")],
                cwd=workspace,
                env=export_env,
                capture_output=True,
                text=True,
                timeout=5,
            )
            self.assertEqual(
                fast_proc.returncode, 0, fast_proc.stdout + fast_proc.stderr
            )
            self.assertLess(time.monotonic() - started_fast, 4.0)

            # Cancel (SIGTERM) while submit.sh traps TERM for 1.6s: finish() must
            # stop keepalive before waiting for child so no extra ticks fire.
            term_flag = root / "term-submit.ready"
            (backend / "submit.sh").write_text(
                f"trap '{real_sleep} 1.6; exit 0' TERM\n"
                f'touch "{term_flag}"\n'
                f'"{real_sleep}" 10 &\n'
                "wait $!\n"
            )
            export_env["GITHUB_RUN_ID"] = "101"
            export_env["PPU_CI_KEEPALIVE_INTERVAL_SECONDS"] = "1"
            (workspace / "ppu-public/recipe.json").unlink(missing_ok=True)
            proc = subprocess.Popen(
                ["bash", str(scripts / "run_recipe_cluster.sh")],
                cwd=workspace,
                env=export_env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            deadline = time.monotonic() + 10.0
            while not term_flag.exists() and time.monotonic() < deadline:
                time.sleep(0.05)
            self.assertTrue(term_flag.exists())
            time.sleep(0.2)
            proc.send_signal(signal.SIGTERM)
            stdout_term, stderr_term = proc.communicate(timeout=15)
            self.assertNotIn(
                "[ppu-ci] keepalive phase=cluster_submit",
                stdout_term + stderr_term,
            )

    def test_evidence_gate_fails_closed_when_cluster_exits_zero_without_passing_evidence(
        self,
    ):
        import yaml

        nightly_wf = yaml.load(
            (REPO_ROOT / ".github/workflows/nightly-test-ppu.yml").read_text(
                encoding="utf-8"
            ),
            Loader=yaml.BaseLoader,
        )
        recipe_job = nightly_wf["jobs"]["recipe-sanity"]
        self.assertIn(
            "steps.evidence.outputs.approved == 'true'", recipe_job["outputs"]["result"]
        )
        nightly_step = next(
            step for step in recipe_job["steps"] if step.get("id") == "evidence"
        )
        pr_wf = yaml.load(
            (REPO_ROOT / ".github/workflows/pr-test-ppu.yml").read_text(
                encoding="utf-8"
            ),
            Loader=yaml.BaseLoader,
        )
        legacy_step = next(
            step
            for step in pr_wf["jobs"]["ppu-legacy-sanity"]["steps"]
            if step.get("id") == "evidence"
        )

        pass_recipe = dict(fast_result(), model="glm-5.3")
        fail_recipe = {
            **pass_recipe,
            "outcome": "fail",
            "failure_phase": "cluster_submit",
        }
        pass_legacy = {
            "schema": "ppu-legacy-sanity/v1",
            "source_sha": "a" * 40,
            "board": "ZW-M890P",
            "outcome": "pass",
            "private_retention": True,
            "cases": {
                "dflash": {"status": "pass", "duration_s": 1.0},
                "eagle3": {"status": "pass", "duration_s": 2.0},
            },
        }
        fail_legacy = {
            **pass_legacy,
            "outcome": "fail",
            "cases": {
                "dflash": {"status": "fail", "duration_s": 1.0},
                "eagle3": {"status": "not_run", "duration_s": None},
            },
        }
        legacy_publisher_stub = (
            "import argparse, sys\n"
            "p = argparse.ArgumentParser()\n"
            "p.add_argument('source')\n"
            "p.add_argument('--verify-only', action='store_true')\n"
            "p.parse_args()\n"
            "sys.exit(0)\n"
        )

        # Direct CLI --cluster-outcome must fail closed if MODEL_KEY or TIER is missing.
        with tempfile.TemporaryDirectory() as cli_tmp:
            cli_ev = Path(cli_tmp) / "recipe.json"
            cli_ev.write_text(json.dumps(pass_recipe), encoding="utf-8")
            for omitted_key in ("MODEL_KEY", "TIER"):
                cli_env = {
                    "PATH": os.environ["PATH"],
                    "PPU_CI_SOURCE_SHA": pass_recipe["source_sha"],
                    "MODEL_KEY": "glm-5.3",
                    "TIER": "fast_sanity",
                }
                del cli_env[omitted_key]
                cli_proc = subprocess.run(
                    [
                        sys.executable,
                        "-B",
                        str(REPO_ROOT / "scripts/ci/ppu/recipe_publish.py"),
                        "--verify-only",
                        str(cli_ev),
                        "--cluster-outcome",
                        "success",
                    ],
                    env=cli_env,
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
                self.assertEqual(cli_proc.returncode, 1, omitted_key)

        cases = (
            (
                "nightly_missing_on_success",
                nightly_step["run"],
                "ppu-public/recipe.json",
                None,
                "success",
                "glm-5.3",
                False,
                1,
                False,
            ),
            (
                "nightly_fail_on_success",
                nightly_step["run"],
                "ppu-public/recipe.json",
                fail_recipe,
                "success",
                "glm-5.3",
                False,
                1,
                False,
            ),
            (
                "nightly_wrong_model_on_success",
                nightly_step["run"],
                "ppu-public/recipe.json",
                pass_recipe,
                "success",
                "kimi-k2.6",
                False,
                1,
                False,
            ),
            (
                "nightly_pass_on_success",
                nightly_step["run"],
                "ppu-public/recipe.json",
                pass_recipe,
                "success",
                "glm-5.3",
                False,
                0,
                True,
            ),
            (
                "nightly_fail_on_failure",
                nightly_step["run"],
                "ppu-public/recipe.json",
                fail_recipe,
                "failure",
                "glm-5.3",
                False,
                0,
                True,
            ),
            (
                "nightly_missing_on_failure",
                nightly_step["run"],
                "ppu-public/recipe.json",
                None,
                "failure",
                "glm-5.3",
                False,
                0,
                False,
            ),
            (
                "nightly_old_candidate_pass",
                nightly_step["run"],
                "ppu-public/recipe.json",
                pass_recipe,
                "success",
                "glm-5.3",
                True,
                0,
                True,
            ),
            (
                "nightly_old_candidate_fail_upload",
                nightly_step["run"],
                "ppu-public/recipe.json",
                fail_recipe,
                "failure",
                "glm-5.3",
                True,
                0,
                True,
            ),
            (
                "legacy_missing_on_success",
                legacy_step["run"],
                "ppu-public/legacy.json",
                None,
                "success",
                "glm-5.3",
                False,
                1,
                False,
            ),
            (
                "legacy_fail_on_success",
                legacy_step["run"],
                "ppu-public/legacy.json",
                fail_legacy,
                "success",
                "glm-5.3",
                False,
                1,
                False,
            ),
            (
                "legacy_pass_on_success",
                legacy_step["run"],
                "ppu-public/legacy.json",
                pass_legacy,
                "success",
                "glm-5.3",
                False,
                0,
                True,
            ),
            (
                "legacy_fail_on_failure",
                legacy_step["run"],
                "ppu-public/legacy.json",
                fail_legacy,
                "failure",
                "glm-5.3",
                False,
                0,
                True,
            ),
            (
                "legacy_missing_on_failure",
                legacy_step["run"],
                "ppu-public/legacy.json",
                None,
                "failure",
                "glm-5.3",
                False,
                0,
                False,
            ),
            (
                "legacy_old_candidate_pass",
                legacy_step["run"],
                "ppu-public/legacy.json",
                pass_legacy,
                "success",
                "glm-5.3",
                True,
                0,
                True,
            ),
            (
                "legacy_old_candidate_fail_upload",
                legacy_step["run"],
                "ppu-public/legacy.json",
                fail_legacy,
                "failure",
                "glm-5.3",
                True,
                0,
                True,
            ),
        )
        for (
            label,
            script_body,
            rel_path,
            payload,
            cluster_outcome,
            model_key,
            use_old_stub,
            expect_rc,
            expect_approved,
        ) in cases:
            with self.subTest(case=label), tempfile.TemporaryDirectory() as temp:
                ws = Path(temp)
                shutil.copytree(REPO_ROOT / "test/ppu/policy", ws / "test/ppu/policy")
                for scripts_dir in (
                    ws / "scripts/ci/ppu",
                    ws / ".ppu-trusted-ci/scripts/ci/ppu",
                ):
                    scripts_dir.mkdir(parents=True)
                    for mod in ("recipe_publish.py", "recipe_diagnostics.py"):
                        (scripts_dir / mod).write_text(
                            (REPO_ROOT / "scripts/ci/ppu" / mod).read_text(
                                encoding="utf-8"
                            ),
                            encoding="utf-8",
                        )
                    if use_old_stub:
                        (scripts_dir / "recipe_publish.py").write_text(
                            legacy_publisher_stub, encoding="utf-8"
                        )
                if payload is not None:
                    ev = ws / rel_path
                    ev.parent.mkdir(parents=True, exist_ok=True)
                    ev.write_text(json.dumps(payload), encoding="utf-8")
                gh_out = ws / "gh-output"
                gh_out.write_text("", encoding="utf-8")
                proc_env = {
                    "PATH": os.pathsep.join(
                        (str(Path(sys.executable).parent), os.environ["PATH"])
                    ),
                    "CLUSTER_OUTCOME": cluster_outcome,
                    "PPU_CI_SOURCE_SHA": "a" * 40,
                    "PPU_CI_BOARD": "ZW-M890P",
                    "MODEL_KEY": model_key,
                    "TIER": "fast_sanity",
                    "GITHUB_OUTPUT": str(gh_out),
                    "GITHUB_WORKSPACE": str(ws),
                }
                if label in ("nightly_fail_on_success", "legacy_fail_on_success"):
                    proc_env["PYTHONOPTIMIZE"] = "1"
                proc = subprocess.run(
                    ["bash", "-eo", "pipefail", "-c", script_body],
                    cwd=ws,
                    env=proc_env,
                    capture_output=True,
                    text=True,
                    timeout=15,
                )
                self.assertEqual(proc.returncode, expect_rc, proc.stdout + proc.stderr)
                out_text = gh_out.read_text(encoding="utf-8")
                if expect_approved:
                    self.assertIn("approved=true", out_text)
                else:
                    self.assertNotIn("approved=true", out_text)


class MultiNodeRecipeTest(unittest.TestCase):
    def test_qwen38_24t_mxfp4_recipe_resolves_tp8_pp2_and_is_isolated_from_default_fast(
        self,
    ):
        from recipe_select import cluster_topology

        model = "qwen3.8-2.4t-mxfp4"
        policy = DEFAULT_POLICY_ROOT / f"models/{model}.yaml"
        recipe = REPO_ROOT / _load_yaml(policy)["recipe"]
        resolved = resolve_recipe(recipe, policy_path=policy, tier="fast_sanity")
        self.assertEqual(resolved["model_id"], "Qwen/Qwen3.8-2.4T-A95B")
        self.assertEqual(
            resolved["hf_model_id"],
            "T-HEAD/Qwen3.8-2.4T-A95B-FP8-mxfp4-fp8-030",
        )
        self.assertEqual(resolved["nodes"], 2)
        self.assertEqual(resolved["devices_per_node"], 8)
        self.assertEqual(resolved["ppu_count"], 16)
        self.assertEqual(cluster_topology(policy, "fast_sanity"), (2, 8))
        self.assertTrue(resolved["dummy_weights"])
        self.assertIsNone(resolved["layer_override"])
        flags = resolved["flags"]
        for name, value in (
            ("--tp-size", "8"),
            ("--pp-size", "2"),
            ("--attention-backend", "fa3"),
            ("--mem-fraction-static", "0.8"),
            ("--linear-attn-prefill-backend", "triton"),
            ("--linear-attn-decode-backend", "triton"),
            ("--mamba-ssm-dtype", "bfloat16"),
            ("--reasoning-parser", "qwen3-thinking"),
            ("--dist-timeout", "14400"),
            ("--watchdog-timeout", "7200"),
            ("--load-format", "dummy"),
        ):
            self.assertEqual(flags[flags.index(name) + 1], value)
        self.assertIn("--disable-radix-cache", flags)
        self.assertIn("--trust-remote-code", flags)

        model_resolved = resolve_recipe(recipe, policy_path=policy, tier="model_sanity")
        mflags = model_resolved["flags"]
        self.assertEqual(mflags[mflags.index("--page-size") + 1], "64")
        self.assertEqual(
            mflags[mflags.index("--mamba-radix-cache-strategy") + 1], "extra_buffer"
        )

        # Capacity isolation: absent from default fast_sanity, selectable explicitly.
        default_fast = select("fast_sanity", "")
        self.assertNotIn(model, [item["model"] for item in default_fast["include"]])
        self.assertEqual(
            select("fast_sanity", "", topology="multi_node"), {"include": []}
        )
        self.assertEqual(
            select("fast_sanity", model, topology="single_node"), {"include": []}
        )
        self.assertEqual(
            select("fast_sanity", model, topology="multi_node"),
            {"include": [{"model": model, "ppu_count": 8, "nnodes": 2}]},
        )
        # Model sanity capacity isolation: excluded from single_node slot, selected in multi_node slot.
        self.assertNotIn(
            model,
            [
                item["model"]
                for item in select("model_sanity", "", topology="single_node")[
                    "include"
                ]
            ],
        )
        self.assertEqual(
            select("model_sanity", model, topology="multi_node"),
            {"include": [{"model": model, "ppu_count": 8, "nnodes": 2}]},
        )
        model_resolved = resolve_recipe(recipe, policy_path=policy, tier="model_sanity")
        self.assertFalse(model_resolved["dummy_weights"])
        self.assertEqual(model_resolved["ppu_count"], 16)
        self.assertEqual(
            model_resolved["flags"][model_resolved["flags"].index("--page-size") + 1],
            "64",
        )
        self.assertEqual(
            model_resolved["flags"][
                model_resolved["flags"].index("--mamba-radix-cache-strategy") + 1
            ],
            "extra_buffer",
        )

        # Multi-node runner-owned flags must be rejected in public recipe YAML.
        bad_recipe = _load_yaml(recipe)
        bad_recipe["model"]["base_args"] = [
            *bad_recipe["model"]["base_args"],
            "--nnodes",
            "2",
        ]
        from ppu_recipe import validate_serving_recipe_structure

        with self.assertRaisesRegex(ValidationError, "framework runner owns"):
            validate_serving_recipe_structure(bad_recipe, context="bad")

    def test_multinode_rendezvous_publishes_joins_and_aborts_on_peer_failure(self):
        script = REPO_ROOT / "scripts/ci/ppu/recipe_multinode_rendezvous.sh"
        with tempfile.TemporaryDirectory() as raw_root:
            ranks = Path(raw_root) / "ranks"
            rank0 = subprocess.run(
                ["bash", str(script), str(ranks)],
                env={
                    **os.environ,
                    "PPU_CI_NODE_RANK": "0",
                    "SGLANG_HOST_IP": "198.51.100.10",
                    "MASTER_PORT": "29511",
                },
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertEqual(rank0.returncode, 0, rank0.stderr)
            self.assertEqual(rank0.stdout.strip(), "198.51.100.10:29511")

            rank1 = subprocess.run(
                ["bash", str(script), str(ranks)],
                env={
                    **os.environ,
                    "PPU_CI_NODE_RANK": "1",
                    "RECIPE_RENDEZVOUS_TIMEOUT_S": "5",
                    "RECIPE_RENDEZVOUS_POLL_S": "1",
                },
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertEqual(rank1.returncode, 0, rank1.stderr)
            self.assertEqual(rank1.stdout.strip(), "198.51.100.10:29511")

            # Peer abort barrier short-circuits waiting workers immediately.
            ranks_abort = Path(raw_root) / "ranks-abort"
            barrier = ranks_abort / "barrier"
            barrier.mkdir(parents=True)
            (barrier / "rank0.done").write_text('{"status":"error"}\n')
            aborted = subprocess.run(
                ["bash", str(script), str(ranks_abort)],
                env={
                    **os.environ,
                    "PPU_CI_NODE_RANK": "1",
                    "RECIPE_RENDEZVOUS_TIMEOUT_S": "30",
                    "RECIPE_RENDEZVOUS_POLL_S": "1",
                },
                capture_output=True,
                text=True,
                timeout=5,
            )
            self.assertNotEqual(aborted.returncode, 0)
            self.assertIn("aborted", aborted.stderr)

    def test_multinode_gid_index_picks_highest_routable_and_rejects_mismatch(self):
        script = REPO_ROOT / "scripts/ci/ppu/recipe_multinode_gid_index.sh"
        with tempfile.TemporaryDirectory() as raw_root:
            sysfs = Path(raw_root) / "infiniband"
            for dev in ("roce0", "roce1"):
                gids = sysfs / dev / "ports/1/gids"
                gids.mkdir(parents=True)
                (gids / "0").write_text("fe80:0000:0000:0000:0211:22ff:fe33:4455\n")
                (gids / "1").write_text("0000:0000:0000:0000:0000:0000:0000:0000\n")
                (gids / "2").write_text("fd03:45c2:0001:0001:0000:0000:0000:0001\n")
                (gids / "3").write_text("fd03:45c2:0001:0001:0000:0000:0000:0001\n")
                (gids / "4").write_text("fe80:45c2:0001:0001:0000:0000:0000:0001\n")
                (gids / "10").write_text("0000:0000:0000:0000:0000:0000:0000:0000\n")
            ok = subprocess.run(
                ["bash", str(script)],
                env={**os.environ, "RECIPE_GID_SYSFS_ROOT": str(sysfs)},
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertEqual(ok.returncode, 0, ok.stderr)
            self.assertEqual(ok.stdout.strip(), "3")

            # An extra routable entry on one device still resolves the highest common index.
            (sysfs / "roce1/ports/1/gids/11").write_text(
                "fd03:45c2:0001:0001:0000:0000:0000:0002\n"
            )
            common = subprocess.run(
                ["bash", str(script)],
                env={**os.environ, "RECIPE_GID_SYSFS_ROOT": str(sysfs)},
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertEqual(common.returncode, 0, common.stderr)
            self.assertEqual(common.stdout.strip(), "3")

            # Truly disjoint devices (no common routable index) must fail closed.
            (sysfs / "roce1/ports/1/gids/2").unlink()
            (sysfs / "roce1/ports/1/gids/3").unlink()
            mismatch = subprocess.run(
                ["bash", str(script)],
                env={**os.environ, "RECIPE_GID_SYSFS_ROOT": str(sysfs)},
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertNotEqual(mismatch.returncode, 0)

            # Inactive (DOWN) ports, non-bond NICs, link-local-only bonds, and IPv4-mapped
            # management bonds must not block active global-IPv6 RoCE fabric bonds.
            sysfs_bond = Path(raw_root) / "infiniband-bond"
            for dev, state, idx, addr in (
                (
                    "mlx5_bond_1",
                    "4: ACTIVE",
                    "3",
                    "fd03:45c2:0001:0001:0000:0000:0000:0001",
                ),
                (
                    "mlx5_bond_2",
                    "4: ACTIVE",
                    "3",
                    "fd03:45c2:0001:0001:0000:0000:0000:0002",
                ),
                (
                    "mlx5_bond_0",
                    "4: ACTIVE",
                    "1",
                    "0000:0000:0000:0000:0000:ffff:0b00:0001",
                ),
                (
                    "mlx5_bond_ll",
                    "4: ACTIVE",
                    "0",
                    "fe80:0000:0000:0000:0211:22ff:fe33:4455",
                ),
                (
                    "mlx5_bond_down",
                    "1: DOWN",
                    "1",
                    "fd03:45c2:0001:0001:0000:0000:0000:0009",
                ),
                ("mlx5_0", "4: ACTIVE", "1", "fd03:45c2:0001:0001:0000:0000:0000:0008"),
            ):
                gids = sysfs_bond / dev / "ports/1/gids"
                types = sysfs_bond / dev / "ports/1/gid_attrs/types"
                gids.mkdir(parents=True)
                types.mkdir(parents=True)
                (sysfs_bond / dev / "ports/1/state").write_text(state + "\n")
                (gids / idx).write_text(addr + "\n")
                (types / idx).write_text("RoCE v2\n")
            bond_ok = subprocess.run(
                ["bash", str(script)],
                env={**os.environ, "RECIPE_GID_SYSFS_ROOT": str(sysfs_bond)},
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertEqual(bond_ok.returncode, 0, bond_ok.stderr)
            self.assertEqual(bond_ok.stdout.strip(), "3")

            # Non-ULA global IPv6 management bond must not block ULA fabric bonds,
            # and a single shifted rail among >=3 fabric bonds falls back to strict majority.
            sysfs_ula = Path(raw_root) / "infiniband-ula"
            for dev, idx, addr in (
                ("mlx5_bond_0", "5", "2408:4001:0001:0001:0000:0000:0000:0001"),
                ("mlx5_bond_1", "3", "fd03:45c2:0001:0001:0000:0000:0000:0001"),
                ("mlx5_bond_2", "3", "fd03:45c2:0001:0001:0000:0000:0000:0002"),
                ("mlx5_bond_3", "5", "fd03:45c2:0001:0001:0000:0000:0000:0003"),
            ):
                gids = sysfs_ula / dev / "ports/1/gids"
                types = sysfs_ula / dev / "ports/1/gid_attrs/types"
                gids.mkdir(parents=True)
                types.mkdir(parents=True)
                (sysfs_ula / dev / "ports/1/state").write_text("4: ACTIVE\n")
                (gids / idx).write_text(addr + "\n")
                (types / idx).write_text("RoCE v2\n")
            ula_ok = subprocess.run(
                ["bash", str(script)],
                env={**os.environ, "RECIPE_GID_SYSFS_ROOT": str(sysfs_ula)},
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertEqual(ula_ok.returncode, 0, ula_ok.stderr)
            self.assertEqual(ula_ok.stdout.strip(), "3")

            # Link-local-only table must fail closed.
            sysfs_ll = Path(raw_root) / "infiniband-ll"
            gids = sysfs_ll / "roce0/ports/1/gids"
            gids.mkdir(parents=True)
            (gids / "0").write_text("fe80:0000:0000:0000:0211:22ff:fe33:4455\n")
            ll_res = subprocess.run(
                ["bash", str(script)],
                env={**os.environ, "RECIPE_GID_SYSFS_ROOT": str(sysfs_ll)},
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertNotEqual(ll_res.returncode, 0)

            # Mixed gid_attrs/types table: index 3 is RoCE v2 and index 4 is IB/RoCE v1;
            # must select index 3 (RoCE v2) rather than higher-indexed RoCE v1.
            sysfs_typed = Path(raw_root) / "infiniband-typed"
            for dev in ("roce0", "roce1"):
                gids = sysfs_typed / dev / "ports/1/gids"
                types = sysfs_typed / dev / "ports/1/gid_attrs/types"
                gids.mkdir(parents=True)
                types.mkdir(parents=True)
                (gids / "2").write_text("fd03:45c2:0001:0001:0000:0000:0000:0001\n")
                (types / "2").write_text("IB/RoCE v1\n")
                (gids / "3").write_text("fd03:45c2:0001:0001:0000:0000:0000:0001\n")
                (types / "3").write_text("RoCE v2\n")
                (gids / "4").write_text("fd03:45c2:0001:0001:0000:0000:0000:0002\n")
                (types / "4").write_text("IB/RoCE v1\n")
            typed_ok = subprocess.run(
                ["bash", str(script)],
                env={**os.environ, "RECIPE_GID_SYSFS_ROOT": str(sysfs_typed)},
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertEqual(typed_ok.returncode, 0, typed_ok.stderr)
            self.assertEqual(typed_ok.stdout.strip(), "3")

            # Typed table with only RoCE v1 must fail closed.
            for dev in ("roce0", "roce1"):
                (sysfs_typed / dev / "ports/1/gid_attrs/types/3").write_text(
                    "IB/RoCE v1\n"
                )
            v1_only = subprocess.run(
                ["bash", str(script)],
                env={**os.environ, "RECIPE_GID_SYSFS_ROOT": str(sysfs_typed)},
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertNotEqual(v1_only.returncode, 0)

    def test_verify_pod_statuses_requires_matching_digests_across_workers(self):
        import recipe_image

        digest_a = "sha256:" + "a" * 64
        digest_b = "sha256:" + "b" * 64
        env = {
            "PPU_CI_K8S_RUNTIME_DIGEST": f"registry.internal/team/sglang@{digest_a}",
            "PPU_CI_RECIPE_ALLOWED_IMAGE_REPOS": "registry.internal/team/",
        }
        with tempfile.TemporaryDirectory() as raw_root:
            root = Path(raw_root)
            pod0 = root / "pod-status-worker-0.json"
            pod1 = root / "pod-status-worker-1.json"
            for pod, digest in ((pod0, digest_a), (pod1, digest_a)):
                pod.write_text(
                    json.dumps(
                        {
                            "status": {
                                "containerStatuses": [
                                    {
                                        "name": "worker",
                                        "imageID": f"docker-pullable://registry.internal/team/sglang@{digest}",
                                    }
                                ]
                            }
                        }
                    )
                )
            self.assertEqual(
                recipe_image.verify_pod_statuses(
                    [pod0, pod1],
                    env,
                    expected_repo="registry.internal/team/sglang",
                ),
                f"@{digest_a}",
            )
            pod1.write_text(
                json.dumps(
                    {
                        "status": {
                            "containerStatuses": [
                                {
                                    "name": "worker",
                                    "imageID": f"docker-pullable://registry.internal/team/sglang@{digest_b}",
                                }
                            ]
                        }
                    }
                )
            )
            with self.assertRaisesRegex(ValueError, "inconsistent runtime image"):
                recipe_image.verify_pod_statuses(
                    [pod0, pod1],
                    env,
                    expected_repo="registry.internal/team/sglang",
                )

    def test_multinode_runner_bidirectional_exit_barrier(self):
        import recipe_runner

        with tempfile.TemporaryDirectory() as raw_root:
            root = Path(raw_root)
            ranks_dir = root / "ranks"
            barrier_dir = ranks_dir / "barrier"
            barrier_dir.mkdir(parents=True)
            worker_results = ranks_dir / "rank-1/results"
            worker_results.mkdir(parents=True)

            # Case 1: Rank 0 writes rank0.done -> worker stops process and exits 0.
            sleep_cfg = {
                "argv": [sys.executable, "-c", "import time; time.sleep(60)"],
                "server_env": {},
            }

            def _finish_soon():
                import time

                time.sleep(0.3)
                recipe_runner._barrier_write(
                    barrier_dir, "rank0.done", {"status": "ok"}
                )

            import threading

            t = threading.Thread(target=_finish_soon, daemon=True)
            t.start()
            with patch.object(recipe_runner, "RESULTS", worker_results):
                out = recipe_runner.run_worker_node(
                    sleep_cfg,
                    "fast_full",
                    nnodes=2,
                    node_rank=1,
                    dist_init_addr="198.51.100.10:29500",
                    barrier_dir=barrier_dir,
                    poll_s=0.1,
                )
            t.join(timeout=5)
            self.assertEqual(out["outcome"], "pass")
            exit_rec = json.loads((barrier_dir / "exit-rank-1.json").read_text())
            self.assertEqual(exit_rec["exit_code"], 0)
            self.assertEqual(exit_rec["reason"], "rank0_done")

            # Case 2: Worker crashes before rank0.done -> writes fail-rank-1.json,
            # and rank 0's server() immediately aborts with StartupError("worker_exit").
            barrier2 = root / "ranks2/barrier"
            barrier2.mkdir(parents=True)
            worker_results2 = root / "ranks2/rank-1/results"
            worker_results2.mkdir(parents=True)
            crash_cfg = {
                "argv": [sys.executable, "-c", "raise SystemExit(7)"],
                "server_env": {},
            }
            with patch.object(recipe_runner, "RESULTS", worker_results2):
                with self.assertRaisesRegex(recipe_runner.StartupError, "server_exit"):
                    recipe_runner.run_worker_node(
                        crash_cfg,
                        "fast_full",
                        nnodes=2,
                        node_rank=1,
                        dist_init_addr="198.51.100.10:29500",
                        barrier_dir=barrier2,
                        poll_s=0.05,
                    )
            self.assertTrue((barrier2 / "fail-rank-1.json").is_file())

            rank0_results = root / "ranks2/rank0/results"
            rank0_results.mkdir(parents=True)
            timings = {}
            with patch.object(recipe_runner, "RESULTS", rank0_results):
                with self.assertRaisesRegex(recipe_runner.StartupError, "worker_exit"):
                    with recipe_runner.server(
                        sleep_cfg,
                        "fast_full",
                        timings,
                        30,
                        nnodes=2,
                        node_rank=0,
                        dist_init_addr="198.51.100.10:29500",
                        barrier_dir=barrier2,
                        signal_done_on_exit=True,
                    ):
                        pass
            self.assertTrue((barrier2 / "rank0.done").is_file())
            done_rec = json.loads((barrier2 / "rank0.done").read_text())
            self.assertEqual(done_rec["status"], "error")

            # Case 3: Worker exits 7 BEFORE rank0.done appears, then rank0.done
            # arrives in the same poll window -> must preserve exit_code 7 and
            # never rewrite the crash into exit 0.
            barrier3 = root / "ranks3/barrier"
            barrier3.mkdir(parents=True)
            worker_results3 = root / "ranks3/rank-1/results"
            worker_results3.mkdir(parents=True)
            recipe_runner._barrier_write(barrier3, "rank0.done", {"status": "ok"})
            fast_crash_cfg = {
                "argv": [sys.executable, "-c", "raise SystemExit(7)"],
                "server_env": {},
            }
            # Allow the subprocess to exit before the first poll by sleeping
            # inside a wrapper that runs the worker with a tiny initial race.
            orig_popen = recipe_runner.subprocess.Popen

            def _popen_then_wait(*args, **kwargs):
                proc = orig_popen(*args, **kwargs)
                proc.wait(timeout=5)
                return proc

            with (
                patch.object(recipe_runner, "RESULTS", worker_results3),
                patch.object(
                    recipe_runner.subprocess, "Popen", side_effect=_popen_then_wait
                ),
            ):
                with self.assertRaisesRegex(recipe_runner.StartupError, "server_exit"):
                    recipe_runner.run_worker_node(
                        fast_crash_cfg,
                        "fast_full",
                        nnodes=2,
                        node_rank=1,
                        dist_init_addr="198.51.100.10:29500",
                        barrier_dir=barrier3,
                        poll_s=0.05,
                    )
            fail_rec = json.loads((barrier3 / "fail-rank-1.json").read_text())
            exit_rec3 = json.loads((barrier3 / "exit-rank-1.json").read_text())
            self.assertEqual(fail_rec["exit_code"], 7)
            self.assertEqual(exit_rec3["exit_code"], 7)
            with (
                patch.object(recipe_runner, "RESULTS", rank0_results),
                self.assertRaisesRegex(RuntimeError, "multi-node worker exited"),
            ):
                recipe_runner._wait_workers_exit(barrier3, 2, timeout=2.0, poll_s=0.05)

            # Case 4: Exact mid-window race: first poll() returns None, then worker
            # exits 7 AND rank0.done appears before _stop_process_group() runs ->
            # must still preserve exit_code 7 and fail rank 0 wait.
            barrier4 = root / "ranks4/barrier"
            barrier4.mkdir(parents=True)
            worker_results4 = root / "ranks4/rank-1/results"
            worker_results4.mkdir(parents=True)
            proc_holder = {}

            def _capture_popen(*args, **kwargs):
                proc = orig_popen(*args, **kwargs)
                proc_holder["proc"] = proc
                return proc

            def _race_barrier_names(bdir):
                # Simulate the exact window between poll()==None and barrier read:
                # wait for subprocess to exit with code 7, then publish rank0.done.
                proc_holder["proc"].wait(timeout=5)
                recipe_runner._barrier_write(barrier4, "rank0.done", {"status": "ok"})
                return {"rank0.done"}

            delayed_crash_cfg = {
                "argv": [
                    sys.executable,
                    "-c",
                    "import time; time.sleep(0.15); raise SystemExit(7)",
                ],
                "server_env": {},
            }
            with (
                patch.object(recipe_runner, "RESULTS", worker_results4),
                patch.object(
                    recipe_runner.subprocess, "Popen", side_effect=_capture_popen
                ),
                patch.object(
                    recipe_runner, "_barrier_names", side_effect=_race_barrier_names
                ),
            ):
                with self.assertRaisesRegex(recipe_runner.StartupError, "server_exit"):
                    recipe_runner.run_worker_node(
                        delayed_crash_cfg,
                        "fast_full",
                        nnodes=2,
                        node_rank=1,
                        dist_init_addr="198.51.100.10:29500",
                        barrier_dir=barrier4,
                        poll_s=0.05,
                    )
            fail_rec4 = json.loads((barrier4 / "fail-rank-1.json").read_text())
            exit_rec4 = json.loads((barrier4 / "exit-rank-1.json").read_text())
            self.assertEqual(fail_rec4["exit_code"], 7)
            self.assertEqual(exit_rec4["exit_code"], 7)
            with (
                patch.object(recipe_runner, "RESULTS", rank0_results),
                self.assertRaisesRegex(RuntimeError, "multi-node worker exited"),
            ):
                recipe_runner._wait_workers_exit(barrier4, 2, timeout=2.0, poll_s=0.05)

    @unittest.skipUnless(
        all(shutil.which(tool) for tool in ("jq", "sha256sum")),
        "runner tools are required",
    )
    def test_multinode_cluster_transport_sets_gang_mode_verifies_all_workers_and_cleanup(
        self,
    ):
        digest_ok = "sha256:" + "d" * 64
        digest_bad = "sha256:" + "e" * 64
        source_sha = "a" * 40
        for scenario in (
            "ok",
            "host_access_denied",
            "digest_mismatch",
            "cleanup_leftover",
        ):
            with self.subTest(scenario=scenario), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                workspace = root / "checkout"
                staging = root / "staging"
                retained = root / "retained"
                tools = root / "bin"
                backend = workspace / ".ppu-infra/cluster-run/scripts"
                for folder in (staging, retained, tools, backend):
                    folder.mkdir(parents=True)
                scripts = workspace / "scripts/ci/ppu"
                shutil.copytree(REPO_ROOT / "scripts/ci/ppu", scripts)
                shutil.copytree(DEFAULT_POLICY_ROOT, workspace / "test/ppu/policy")
                payloads = workspace / "wheels"
                payloads.mkdir()
                (scripts / "recipe_bundle.py").write_text("# verified separately\n")
                (payloads / "recipe-manifest.json").write_text(
                    json.dumps({"recipe_tree_sha256": "0" * 64})
                )
                summary = {
                    "outcome": "pass",
                    "parser_checked": True,
                    "sse_verified": True,
                    "cold_start_s": 12.5,
                    "queue_s": 0,
                    "layer_override": None,
                    "config_digest": "c" * 64,
                }
                (workspace / "fixture.json").write_text(json.dumps(summary))
                (tools / "git").write_text(
                    '#!/bin/bash\ncase "$1" in -C) echo 96e25147971f5d2a04d828f8ad508cae38a4fa8a;; '
                    f"*) echo {source_sha};; esac\n"
                )
                pod0_json = json.dumps(
                    {
                        "status": {
                            "containerStatuses": [
                                {
                                    "name": "worker",
                                    "imageID": f"docker-pullable://registry.internal/team/sglang@{digest_ok}",
                                }
                            ]
                        }
                    }
                )
                pod1_digest = digest_bad if scenario == "digest_mismatch" else digest_ok
                pod1_json = json.dumps(
                    {
                        "status": {
                            "containerStatuses": [
                                {
                                    "name": "worker",
                                    "imageID": f"docker-pullable://registry.internal/team/sglang@{pod1_digest}",
                                }
                            ]
                        }
                    }
                )
                leftover_line = (
                    'if [[ "$*" == *"get pods "* ]]; then echo "pod/stray-worker-1"; exit 0; fi\n'
                    if scenario == "cleanup_leftover"
                    else ""
                )
                (tools / "kubectl").write_text(
                    "#!/bin/bash\n"
                    f"{leftover_line}"
                    f"if [[ \"$*\" == *'worker-0'* ]]; then echo '{pod0_json}'; exit 0; fi\n"
                    f"if [[ \"$*\" == *'worker-1'* ]]; then echo '{pod1_json}'; exit 0; fi\n"
                )
                (tools / "timeout").write_text('#!/bin/bash\nshift\nexec "$@"\n')
                for tool in tools.iterdir():
                    tool.chmod(0o700)
                (backend / "submit.sh").write_text(
                    'test "$INPUT_NNODES/$INPUT_NPROC_PER_NODE/$INPUT_NODE_SELECTOR" = "2/8/board-type=ZW-M890P" || exit 1\n'
                    'grep -q "privileged: true" <<< "$CONTAINER_OPTIONS" || exit 1\n'
                    'grep -q "host_ipc: true" <<< "$CONTAINER_OPTIONS" || exit 1\n'
                    'grep -q "host_network: true" <<< "$CONTAINER_OPTIONS" || exit 1\n'
                    'jq -e \'.RECIPE_NNODES == "2" and .RECIPE_PPU_COUNT == "8"\' <<< "$USER_ENV_JSON" >/dev/null || exit 1\n'
                    # Match real cluster-run submit.sh: initializes queue_duration_seconds=0
                    # and leaves final gang queue_duration_seconds to monitor.sh/report-job.sh.
                    'printf "job_status=scheduled\\nstart_time=1\\ndeadline=2\\nqueue_duration_seconds=0\\n" >> "$GITHUB_OUTPUT"\n'
                )
                (backend / "monitor.sh").write_text(
                    'mkdir -p "$PPU_CI_WORKER_ARTIFACT_DIR/results" "$PPU_CI_WORKER_ARTIFACT_DIR/ranks/rank-1"\n'
                    'cp fixture.json "$PPU_CI_WORKER_ARTIFACT_DIR/results/summary.json"\n'
                    'echo "worker1 ok" > "$PPU_CI_WORKER_ARTIFACT_DIR/ranks/rank-1/runtime.log"\n'
                    'printf "queue_duration_seconds=120\\njob_status=succeeded\\n" >> "$GITHUB_OUTPUT"\n'
                )
                (backend / "cleanup.sh").write_text(
                    'unlink "$SOURCE_STAGE_DIR"\nrmdir "$(dirname "$SOURCE_STAGE_DIR")"\n'
                )
                env = {
                    **os.environ,
                    "PATH": os.pathsep.join(
                        (
                            str(tools),
                            str(Path(sys.executable).parent),
                            os.environ["PATH"],
                        )
                    ),
                    "TIER": "fast_sanity",
                    "MODEL_KEY": "qwen3.8-2.4t-mxfp4",
                    "RECIPE_PPU_COUNT": "8",
                    "RECIPE_NNODES": "2",
                    "PPU_CI_ALLOW_MULTINODE_HOST_ACCESS": (
                        "false" if scenario == "host_access_denied" else "true"
                    ),
                    "GITHUB_OUTPUT": str(root / "gha-output"),
                    "PPU_PUBLIC_SUMMARY": str(root / "gha-summary"),
                    "GITHUB_WORKSPACE": str(workspace),
                    "RUNNER_TEMP": str(root / "runner-temp"),
                    "GITHUB_RUN_ID": "77",
                    "GITHUB_RUN_ATTEMPT": "1",
                    "PPU_CI_K8S_CONFIG_SHA256": "",
                    "PPU_CI_K8S_LOADED_CONFIG_SHA256": "",
                    "PPU_CI_PRIVATE_RESULTS_ROOT": str(retained),
                    "PPU_CI_K8S_PRIVATE_WORKER_ROOT": str(retained),
                    "PPU_CI_K8S_STAGE_ROOT": str(staging),
                    "PPU_CI_SOURCE_SHA": source_sha,
                    "PPU_CI_JIT_ROOT": str(root / "jit"),
                    "PPU_CI_HF_CACHE_ROOT": str(root / "cache"),
                    "PPU_CI_K8S_RUNTIME_DIGEST": f"registry.internal/team/sglang@{digest_ok}",
                }
                proc = subprocess.run(
                    ["bash", str(scripts / "run_recipe_cluster.sh")],
                    cwd=workspace,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=20,
                )
                pub = json.loads((workspace / "ppu-public/recipe.json").read_text())
                if scenario == "ok":
                    self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
                    self.assertEqual(pub["outcome"], "pass")
                    self.assertEqual(pub["runtime_image"], f"@{digest_ok}")
                    self.assertEqual(pub["queue_s"], 120)
                    retained_dir = (
                        retained
                        / "sglang/logs/sglang-for-sail/77-1"
                        / source_sha[:12]
                        / "fast_sanity/qwen3.8-2.4t-mxfp4"
                    )
                    self.assertTrue(
                        (retained_dir / "ranks/rank-1/runtime.log").is_file()
                    )
                elif scenario == "host_access_denied":
                    self.assertNotEqual(proc.returncode, 0)
                    self.assertEqual(pub["outcome"], "fail")
                    self.assertEqual(pub["failure_phase"], "runner_preflight")
                elif scenario == "digest_mismatch":
                    self.assertNotEqual(proc.returncode, 0)
                    self.assertEqual(pub["outcome"], "fail")
                    self.assertEqual(pub["failure_phase"], "image_resolution")
                else:
                    self.assertNotEqual(proc.returncode, 0)
                    self.assertEqual(pub["outcome"], "fail")
                    self.assertEqual(pub["failure_phase"], "cleanup")

    def test_nightly_workflow_declares_serial_multinode_slot_and_finish_gate(self):
        import yaml

        workflow = yaml.load(
            (REPO_ROOT / ".github/workflows/nightly-test-ppu.yml").read_text(
                encoding="utf-8"
            ),
            Loader=yaml.BaseLoader,
        )
        gate_multi = workflow["jobs"]["pr-gate-multinode"]
        self.assertEqual(gate_multi["uses"], "./.github/workflows/ppu-approval.yml")
        self.assertEqual(gate_multi["with"]["label"], "run-ci-ppu-multinode")
        single = workflow["jobs"]["recipe-sanity"]
        single_810e = workflow["jobs"]["recipe-sanity-810e"]
        self.assertEqual(single["env"]["RECIPE_NNODES"], "1")
        self.assertEqual(single["env"]["PPU_CI_ALLOW_MULTINODE_HOST_ACCESS"], "false")
        self.assertEqual(single_810e["env"]["RECIPE_NNODES"], "1")
        self.assertEqual(
            single_810e["env"]["PPU_CI_ALLOW_MULTINODE_HOST_ACCESS"], "false"
        )
        plan_job = workflow["jobs"]["plan"]
        self.assertIn("pr-gate-multinode", plan_job["needs"])
        plan_run = next(s["run"] for s in plan_job["steps"] if s.get("id") == "plan")
        self.assertNotIn("--topology", plan_run)
        self.assertIn("run-ci-ppu-multinode", plan_run)
        self.assertIn("prior_single_run", plan_run)
        for job_obj in (
            single,
            single_810e,
            workflow["jobs"]["recipe-sanity-multinode"],
        ):
            trusted_checkout = next(
                s
                for s in job_obj["steps"]
                if s.get("with", {}).get("path") == ".ppu-trusted-ci"
            )
            self.assertEqual(
                trusted_checkout["with"]["repository"], "${{ job.workflow_repository }}"
            )
            self.assertEqual(trusted_checkout["with"]["ref"], "${{ job.workflow_sha }}")
            cluster_run = next(
                s["run"] for s in job_obj["steps"] if s.get("id") == "cluster"
            )
            self.assertIn(
                ".ppu-trusted-ci/scripts/ci/ppu/run_recipe_cluster.sh", cluster_run
            )
            cleanup_run = next(
                s["run"]
                for s in job_obj["steps"]
                if "cleanup_recipe_cluster.sh" in s.get("run", "")
            )
            self.assertIn(
                ".ppu-trusted-ci/scripts/ci/ppu/cleanup_recipe_cluster.sh", cleanup_run
            )
        multi = workflow["jobs"]["recipe-sanity-multinode"]
        self.assertEqual(multi["runs-on"], "k8s-runner-group-cpu-thead")
        self.assertEqual(str(multi["strategy"]["max-parallel"]), "1")
        self.assertIn("pr-gate-multinode", multi["needs"])
        self.assertIn("always() && !cancelled()", multi["if"])
        self.assertIn("needs.pr-gate-multinode.outputs.approved == 'true'", multi["if"])
        self.assertIn("needs.recipe-sanity.result != 'cancelled'", multi["if"])
        self.assertNotIn("needs.recipe-sanity.result == 'success'", multi["if"])
        self.assertEqual(multi["env"]["RECIPE_NNODES"], "${{ matrix.nnodes || 2 }}")
        self.assertEqual(
            multi["env"]["RECIPE_PPU_COUNT"], "${{ matrix.ppu_count || 8 }}"
        )
        self.assertEqual(multi["env"]["PPU_CI_ALLOW_MULTINODE_HOST_ACCESS"], "true")
        for secret_key in (
            "PPU_CI_K8S_RUNTIME_DIGEST",
            "PPU_CI_RECIPE_IMAGE_REPO",
            "PPU_CI_RECIPE_ALLOWED_IMAGE_REPOS",
        ):
            self.assertEqual(
                multi["env"][secret_key], f"${{{{ secrets.{secret_key} }}}}"
            )
        self.assertIn("recipe-sanity-finish", workflow["jobs"])
        self.assertIn(
            "jobs.recipe-sanity-finish.outputs.result",
            workflow["on"]["workflow_call"]["outputs"]["sanity-result"]["value"],
        )

    def test_multinode_pod_exports_roce_overrides_and_diagnostics_classify_nccl_causes(
        self,
    ):
        pod_script = (REPO_ROOT / "scripts/ci/ppu/run_recipe_pod.sh").read_text(
            encoding="utf-8"
        )
        for expected in (
            'export MASTER_ADDR="${PPU_CI_DIST_INIT_ADDR%:*}"',
            'export MASTER_PORT="${PPU_CI_DIST_INIT_ADDR##*:}"',
            'export NCCL_SOCKET_IFNAME="=${GLOO_SOCKET_IFNAME}"',
            'export PCCL_SOCKET_IFNAME="=${GLOO_SOCKET_IFNAME}"',
            'export NCCL_IB_HCA="$effective_hcas"',
            'export PCCL_IB_HCA="$effective_hcas"',
            'export PCCL_IB_GID_INDEX="$NCCL_IB_GID_INDEX"',
            "export PCCL_MNNVL_ENABLE=0",
            "export NCCL_MNNVL_ENABLE=0",
            "export PCCL_CUMEM_ENABLE=0",
            "export NCCL_CUMEM_ENABLE=0",
            "export PCCL_NET_GDR_LEVEL=LOC",
            "export NCCL_NET_GDR_LEVEL=LOC",
            "export PCCL_DEBUG=WARN",
            "export NCCL_DEBUG=WARN",
        ):
            self.assertIn(expected, pod_script)
        self.assertEqual(
            diagnostic_codes(
                "multinode: rank=0/2 dist_init_addr=10.0.0.1:29500 gid=3 iface=bond0\n"
                "DistBackendError: ncclCommInitRank unhandled system error cuMem"
            ),
            [
                "nccl_error",
                "nccl_comm_init",
                "nccl_system_error",
                "nccl_cumem",
                "gid_idx_3",
            ],
        )

    def test_failsafe_cleanup_verifies_zero_leftover_resources_after_cancel(self):
        script = REPO_ROOT / "scripts/ci/ppu/cleanup_recipe_cluster.sh"
        with tempfile.TemporaryDirectory() as raw_root:
            root = Path(raw_root)
            runner_temp = root / "runner-temp"
            runner_temp.mkdir()
            ws = root / "ws"
            infra = ws / ".ppu-infra/cluster-run/scripts"
            infra.mkdir(parents=True)
            fake_bin = root / "bin"
            fake_bin.mkdir()
            stage_file = root / "stage/source.tar.gz"
            stage_file.parent.mkdir()
            stage_file.write_text("tarball", encoding="utf-8")

            # Case 1a: neither state file nor verified marker -> fail-closed missing_state.
            missing = subprocess.run(
                ["bash", str(script)],
                env={
                    **os.environ,
                    "RUNNER_TEMP": str(runner_temp),
                    "GITHUB_WORKSPACE": str(ws),
                },
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertNotEqual(missing.returncode, 0)
            missing_payload = json.loads(missing.stdout.splitlines()[0])
            self.assertFalse(missing_payload["cleanup_verified"])
            self.assertEqual(missing_payload["source"], "missing_state")

            # Case 1b: no state file, but orchestrator wrote verified marker -> pass.
            marker = runner_temp / "ppu-cleanup-verified.json"
            marker.write_text(
                '{"cleanup_verified": true, "schema": "ppu-cleanup/v1", "source": "orchestrator_trap"}\n',
                encoding="utf-8",
            )
            noop = subprocess.run(
                ["bash", str(script)],
                env={
                    **os.environ,
                    "RUNNER_TEMP": str(runner_temp),
                    "GITHUB_WORKSPACE": str(ws),
                },
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertEqual(noop.returncode, 0, noop.stderr)
            self.assertTrue(json.loads(noop.stdout)["cleanup_verified"])
            self.assertEqual(json.loads(noop.stdout)["source"], "orchestrator_trap")
            marker.unlink()

            # Case 2: state file present (orchestrator killed mid-cancel) -> failsafe cleans up.
            (infra / "cleanup.sh").write_text(
                '#!/usr/bin/env bash\nrm -f -- "$SOURCE_STAGE_DIR"\nexit 0\n',
                encoding="utf-8",
            )
            (infra / "cleanup.sh").chmod(0o755)
            kubectl = fake_bin / "kubectl"
            kubectl.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
            kubectl.chmod(0o755)
            state = runner_temp / "ppu-cleanup-state.json"
            state.write_text(
                json.dumps(
                    {
                        "job_name": "sglang-recipe-deadbeef01234567",
                        "namespace": "ppu-sched",
                        "nnodes": 2,
                        "source_stage_dir": str(stage_file),
                    }
                ),
                encoding="utf-8",
            )
            cleaned = subprocess.run(
                ["bash", str(script)],
                env={
                    **os.environ,
                    "PATH": f"{fake_bin}:{os.environ['PATH']}",
                    "RUNNER_TEMP": str(runner_temp),
                    "GITHUB_WORKSPACE": str(ws),
                },
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertEqual(cleaned.returncode, 0, cleaned.stderr)
            payload = json.loads(cleaned.stdout)
            self.assertTrue(payload["cleanup_verified"])
            self.assertEqual(payload["source"], "always_failsafe")
            self.assertEqual(payload["leftover_pods"], 0)
            self.assertEqual(payload["leftover_services"], 0)
            self.assertEqual(payload["leftover_podgroups"], 0)
            self.assertEqual(payload["leftover_staging"], 0)
            self.assertFalse(state.exists())

            # Case 3: leftover pod remains -> failsafe exits non-zero and preserves state file.
            kubectl.write_text(
                '#!/usr/bin/env bash\nif [[ "$*" == *"get pods"* ]]; then echo "pod/stray-worker-0"; fi\nexit 0\n',
                encoding="utf-8",
            )
            state.write_text(
                json.dumps(
                    {
                        "job_name": "sglang-recipe-deadbeef01234567",
                        "namespace": "ppu-sched",
                        "nnodes": 2,
                        "source_stage_dir": str(stage_file),
                    }
                ),
                encoding="utf-8",
            )
            leaked = subprocess.run(
                ["bash", str(script)],
                env={
                    **os.environ,
                    "PATH": f"{fake_bin}:{os.environ['PATH']}",
                    "RUNNER_TEMP": str(runner_temp),
                    "GITHUB_WORKSPACE": str(ws),
                },
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertNotEqual(leaked.returncode, 0)
            payload_leaked = json.loads(leaked.stdout.splitlines()[0])
            self.assertFalse(payload_leaked["cleanup_verified"])
            self.assertEqual(payload_leaked["leftover_pods"], 1)
            self.assertTrue(state.exists())

    def test_pp_stage_shard_selection_and_synchronized_warm(self):
        import concurrent.futures
        from unittest import mock

        import recipe_runner

        with tempfile.TemporaryDirectory() as raw_root:
            root = Path(raw_root)
            snap = root / "snapshot"
            snap.mkdir()
            (snap / "config.json").write_text(
                json.dumps({"num_hidden_layers": 92}), encoding="utf-8"
            )
            weight_map = {
                "model.embed_tokens.weight": "shard-0.safetensors",
                "model.layers.0.mlp.weight": "shard-0.safetensors",
                "model.layers.45.mlp.weight": "shard-1.safetensors",
                "model.layers.46.mlp.weight": "shard-2.safetensors",
                "model.layers.91.mlp.weight": "shard-3.safetensors",
                "model.norm.weight": "shard-3.safetensors",
                "lm_head.weight": "shard-3.safetensors",
                "mtp.layers.0.weight": "shard-mtp.safetensors",
            }
            for fname in set(weight_map.values()):
                (snap / fname).write_bytes(b"x" * 1024)
            (snap / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": weight_map}), encoding="utf-8"
            )

            r0_shards, r0_layers, total = recipe_runner.select_pp_stage_shards(
                snap, pp_size=2, pp_rank=0
            )
            r1_shards, r1_layers, _ = recipe_runner.select_pp_stage_shards(
                snap, pp_size=2, pp_rank=1
            )
            self.assertEqual(total, 5)
            self.assertEqual(r0_layers, (0, 46))
            self.assertEqual(r1_layers, (46, 92))
            self.assertEqual(
                [p.name for p in r0_shards],
                ["shard-0.safetensors", "shard-1.safetensors"],
            )
            self.assertEqual(
                [p.name for p in r1_shards],
                ["shard-2.safetensors", "shard-3.safetensors"],
            )

            # Two ranks warm disjoint halves and synchronize via barrier_dir.
            barrier = root / "barrier"
            results_dir = root / "art/results"
            results_dir.mkdir(parents=True)
            flags = ["--tp-size", "8", "--pp-size", "2"]
            with mock.patch.object(recipe_runner, "RESULTS", results_dir):
                with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                    f0 = pool.submit(
                        recipe_runner.warm_pp_stage_shards,
                        snap,
                        flags=flags,
                        nnodes=2,
                        node_rank=0,
                        barrier_dir=barrier,
                        max_workers=2,
                        poll_s=0.05,
                    )
                    f1 = pool.submit(
                        recipe_runner.warm_pp_stage_shards,
                        snap,
                        flags=flags,
                        nnodes=2,
                        node_rank=1,
                        barrier_dir=barrier,
                        max_workers=2,
                        poll_s=0.05,
                    )
                    t0 = f0.result(timeout=10)
                    t1 = f1.result(timeout=10)
            self.assertGreater(t0, 0.0)
            self.assertGreater(t1, 0.0)
            self.assertTrue((barrier / "warm-rank-0.json").is_file())
            self.assertTrue((barrier / "warm-rank-1.json").is_file())
            self.assertIn(
                "pp_warm_done", (results_dir / "page-cache-warm.log").read_text()
            )

    def test_probes_respects_always_thinking_override_and_chat_template_kwargs(self):
        from unittest import mock

        import recipe_runner

        captured = []

        class FakeHeaders:
            def __init__(self, ctype):
                self._ctype = ctype

            def get_content_type(self):
                return self._ctype

        class FakeResp:
            def __init__(self, body, ctype):
                self._lines = body
                self.headers = FakeHeaders(ctype)

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self):
                return b"".join(self._lines)

            def __iter__(self):
                return iter(self._lines)

        def fake_request(path, data=None, timeout=15):
            payload = json.loads(data.decode())
            captured.append(payload)
            if payload.get("stream"):
                return FakeResp(
                    [
                        b'data: {"choices":[{"delta":{"content":"42"},"finish_reason":"stop"}]}\n',
                        b"data: [DONE]\n",
                    ],
                    "text/event-stream",
                )
            return FakeResp(
                [
                    json.dumps(
                        {
                            "choices": [
                                {
                                    "message": {
                                        "content": "42",
                                        "reasoning_content": "6 * 7 = 42",
                                    },
                                    "finish_reason": "stop",
                                }
                            ]
                        }
                    ).encode()
                ],
                "application/json",
            )

        with tempfile.TemporaryDirectory() as raw_root:
            results_dir = Path(raw_root) / "art/results"
            results_dir.mkdir(parents=True)
            with (
                mock.patch.object(recipe_runner, "RESULTS", results_dir),
                mock.patch.object(recipe_runner, "request", side_effect=fake_request),
            ):
                recipe_runner.probes(
                    {
                        "prompt": "Compute 6 * 7",
                        "expected_substring": "42",
                        "max_tokens": 1024,
                        "thinking": None,
                        "chat_template_kwargs": {"reasoning_effort": "low"},
                    },
                    fast=False,
                )
                recipe_runner.probes(
                    {
                        "prompt": "Compute 6 * 7",
                        "expected_substring": "42",
                        "max_tokens": 128,
                    },
                    fast=False,
                )
        self.assertNotIn("thinking", captured[0])
        self.assertEqual(
            captured[0]["chat_template_kwargs"], {"reasoning_effort": "low"}
        )
        self.assertEqual(captured[2]["thinking"], {"type": "disabled"})

    def test_qwen38_24t_mxfp4_golden_baseline_matches_policy_contract(self):
        model = "qwen3.8-2.4t-mxfp4"
        policy_path = DEFAULT_POLICY_ROOT / f"models/{model}.yaml"
        policy = _load_yaml(policy_path)
        config = resolve_recipe(
            REPO_ROOT / policy["recipe"], policy_path=policy_path, tier="model_sanity"
        )
        golden_path = (
            REPO_ROOT
            / "test/ppu/golden"
            / f"accuracy_{config['golden_model_key']}_890p.json"
        )
        golden = json.loads(golden_path.read_text())
        stage = next(
            s
            for s in policy["tiers"]["model_sanity"]["stages"]
            if s["kind"] == "evalscope"
        )
        self.assertEqual(golden["schema_version"], 2)
        self.assertEqual(golden["benchmark"], "gsm8k")
        self.assertEqual(golden["chip"], "890p")
        self.assertEqual(golden["model"], config["golden_model_key"])
        self.assertEqual(golden["checkpoint"], config["hf_model_id"])
        self.assertEqual(golden["serving"]["ppu_count"], 16)
        self.assertEqual(golden["serving"]["nnodes"], 2)
        self.assertEqual(golden["generation"], stage["generation"])
        self.assertEqual(golden["dataset"]["dataset_id"], stage["dataset"])
        self.assertEqual(golden["dataset"]["num_expected"], 1319)
        self.assertEqual(golden["tolerance"], {"mode": "band", "abs": 0.02})
        self.assertEqual(golden["score"], 0.9757)
        self.assertEqual(golden["score_num"], 1287)

    def test_orchestrator_aborts_before_submit_on_cleanup_state_write_failure(self):
        script = (REPO_ROOT / "scripts/ci/ppu/run_recipe_cluster.sh").read_text(
            encoding="utf-8"
        )
        # Durable cleanup_state write must happen BEFORE tar and MUST NOT use
        # a single `&&` chain that suppresses left-hand write failures.
        self.assertLess(
            script.index('> "${cleanup_state}.tmp"'),
            script.index('tar -czf "$SOURCE_STAGE_DIR"'),
        )
        self.assertNotIn('> "${cleanup_state}.tmp" &&', script)

        with tempfile.TemporaryDirectory() as raw_root:
            root = Path(raw_root)
            workspace = root / "ws"
            scripts_dir = workspace / "scripts/ci/ppu"
            scripts_dir.mkdir(parents=True)
            for name in (
                "run_recipe_cluster.sh",
                "recipe_image.py",
                "recipe_bundle.py",
                "recipe_report.py",
                "recipe_publish.py",
                "recipe_retention.py",
                "recipe_diagnostics.py",
                "ppu_recipe.py",
            ):
                src = REPO_ROOT / "scripts/ci/ppu" / name
                dst = scripts_dir / name
                dst.write_bytes(src.read_bytes())
                if src.stat().st_mode & 0o111:
                    dst.chmod(0o755)
            (workspace / "test/ppu/policy/models").mkdir(parents=True)
            (workspace / "test/ppu/policy/models/qwen3.8-2.4t-mxfp4.yaml").write_text(
                (
                    REPO_ROOT / "test/ppu/policy/models/qwen3.8-2.4t-mxfp4.yaml"
                ).read_text(encoding="utf-8"),
                encoding="utf-8",
            )
            subprocess.run(["git", "init", "-q"], cwd=workspace, check=True)
            subprocess.run(
                ["git", "config", "user.email", "ci@example.com"],
                cwd=workspace,
                check=True,
            )
            subprocess.run(
                ["git", "config", "user.name", "CI"], cwd=workspace, check=True
            )
            subprocess.run(["git", "add", "."], cwd=workspace, check=True)
            subprocess.run(
                ["git", "commit", "-q", "-m", "init"], cwd=workspace, check=True
            )
            source_sha = subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=workspace, text=True
            ).strip()

            infra = workspace / ".ppu-infra/cluster-run/scripts"
            infra.mkdir(parents=True)
            submit_marker = root / "submit-called"
            (infra / "submit.sh").write_text(
                f'#!/usr/bin/env bash\ntouch "{submit_marker}"\nexit 0\n',
                encoding="utf-8",
            )
            (infra / "submit.sh").chmod(0o755)
            (infra / "cleanup.sh").write_text("#!/usr/bin/env bash\nexit 0\n")
            (infra / "cleanup.sh").chmod(0o755)
            fake_bin = root / "bin"
            fake_bin.mkdir()
            (fake_bin / "kubectl").write_text("#!/usr/bin/env bash\nexit 0\n")
            (fake_bin / "kubectl").chmod(0o755)
            (fake_bin / "git").write_text(
                "#!/usr/bin/env bash\n"
                'if [[ "$1" == "-C" && "$3" == "rev-parse" ]]; then echo 96e25147971f5d2a04d828f8ad508cae38a4fa8a; exit 0; fi\n'
                'exec /usr/bin/git "$@"\n'
            )
            (fake_bin / "git").chmod(0o755)

            retained = root / "retained"
            retained.mkdir(mode=0o700)
            staging = root / "staging"
            staging.mkdir(mode=0o700)
            ro_temp = root / "ro-temp"
            ro_temp.mkdir(mode=0o500)
            digest_ok = "sha256:" + "a" * 64
            try:
                proc = subprocess.run(
                    ["bash", str(scripts_dir / "run_recipe_cluster.sh")],
                    cwd=workspace,
                    env={
                        **os.environ,
                        "PATH": f"{fake_bin}:{os.environ['PATH']}",
                        "TIER": "fast_sanity",
                        "MODEL_KEY": "qwen3.8-2.4t-mxfp4",
                        "RECIPE_PPU_COUNT": "8",
                        "RECIPE_NNODES": "2",
                        "PPU_CI_ALLOW_MULTINODE_HOST_ACCESS": "true",
                        "PPU_CI_SKIP_WHEEL_INSTALL": "true",
                        "PPU_CI_RUNTIME_IMAGE_DIGEST": digest_ok,
                        "PPU_CI_K8S_RUNTIME_DIGEST": f"registry.internal/team/sglang@{digest_ok}",
                        "PPU_CI_RECIPE_IMAGE_REPO": "registry.internal/team/sglang",
                        "PPU_CI_RECIPE_ALLOWED_IMAGE_REPOS": "registry.internal/team/",
                        "PPU_PUBLIC_SUMMARY": str(root / "summary.md"),
                        "GITHUB_WORKSPACE": str(workspace),
                        "RUNNER_TEMP": str(ro_temp),
                        "GITHUB_RUN_ID": "99",
                        "GITHUB_RUN_ATTEMPT": "1",
                        "PPU_CI_K8S_CONFIG_SHA256": "",
                        "PPU_CI_K8S_LOADED_CONFIG_SHA256": "",
                        "PPU_CI_PRIVATE_RESULTS_ROOT": str(retained),
                        "PPU_CI_K8S_PRIVATE_WORKER_ROOT": str(retained),
                        "PPU_CI_K8S_STAGE_ROOT": str(staging),
                        "PPU_CI_SOURCE_SHA": source_sha,
                        "PPU_CI_JIT_ROOT": str(root / "jit"),
                        "PPU_CI_HF_CACHE_ROOT": str(root / "cache"),
                    },
                    capture_output=True,
                    text=True,
                    timeout=20,
                )
            finally:
                ro_temp.chmod(0o700)
            self.assertNotEqual(proc.returncode, 0)
            self.assertFalse(submit_marker.exists())
            self.assertEqual(list(staging.glob("**/source.tar.gz")), [])

    def test_retain_rejects_intermediate_rank_symlinks_and_archives_warmup_logs(self):
        import recipe_retention

        with tempfile.TemporaryDirectory() as raw_root:
            root = Path(raw_root)
            outside = root / "outside"
            outside.mkdir()
            secret = outside / "runtime.log"
            secret.write_text("SECRET_OUTSIDE_JOB\n", encoding="utf-8")

            src = root / "scratch"
            (src / "results").mkdir(parents=True)
            (src / "launcher.log").write_text("launcher\n", encoding="utf-8")
            (src / "provenance.json").write_text("{}\n", encoding="utf-8")
            (src / "results/summary.json").write_text(
                json.dumps({"outcome": "pass"}), encoding="utf-8"
            )
            (src / "results/page-cache-warm.log").write_text(
                "pp_warm_done rank=0/2 shards=106/213\n", encoding="utf-8"
            )
            # Legitimate rank-1 warm log + symlinked rank-2 directory pointing outside.
            (src / "ranks/rank-1/results").mkdir(parents=True)
            (src / "ranks/rank-1/results/page-cache-warm.log").write_text(
                "pp_warm_done rank=1/2 shards=107/213\n", encoding="utf-8"
            )
            (src / "ranks/rank-2").symlink_to(outside)

            archive_root = root / "archive"
            archive_root.mkdir(mode=0o700)
            sha = "a" * 40
            recipe_retention.retain(
                {
                    "PPU_CI_SOURCE_SHA": sha,
                    "TIER": "model_sanity",
                    "MODEL_KEY": "qwen3.8-2.4t-mxfp4",
                    "GITHUB_RUN_ID": "88",
                    "GITHUB_RUN_ATTEMPT": "1",
                    "PPU_CI_PRIVATE_RESULTS_ROOT": str(archive_root),
                    "PPU_CI_ARTIFACT_DIR": str(src),
                    "RUNNER_TEMP": str(root / "runner-temp"),
                    "GITHUB_WORKSPACE": str(root / "workspace"),
                    "RECIPE_OUTCOME": "success",
                }
            )
            dest = (
                archive_root
                / "sglang/logs/sglang-for-sail/88-1"
                / sha[:12]
                / "model_sanity/qwen3.8-2.4t-mxfp4"
            )
            index = json.loads((dest / "index.json").read_text(encoding="utf-8"))
            self.assertIn("page-cache-warm.log", index["files"])
            self.assertIn("ranks/rank-1/results/page-cache-warm.log", index["files"])
            self.assertNotIn("ranks/rank-2/runtime.log", index["files"])
            self.assertFalse((dest / "ranks/rank-2/runtime.log").exists())

    def test_gang_snapshot_resolution_locks_single_revision_across_ranks(self):
        import concurrent.futures
        from unittest import mock

        import recipe_runner

        rev_a = "a" * 40
        rev_b = "b" * 40
        with tempfile.TemporaryDirectory() as raw_root:
            root = Path(raw_root)
            barrier = root / "barrier"
            state = {"current": rev_a}

            def fake_cached(repo_id, revision):
                resolved = state["current"] if revision is None else revision
                return f"/cache/snapshots/{resolved}", resolved

            with mock.patch.object(
                recipe_runner, "cached_model_path", side_effect=fake_cached
            ):
                p0, r0 = recipe_runner._resolve_gang_snapshot(
                    "T-HEAD/Qwen3.8-2.4T-A95B-FP8-mxfp4-fp8-030",
                    None,
                    nnodes=2,
                    node_rank=0,
                    barrier_dir=barrier,
                    poll_s=0.02,
                )
                # Mutate refs/main between rank 0 and rank 1 resolution.
                state["current"] = rev_b
                with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                    p1, r1 = pool.submit(
                        recipe_runner._resolve_gang_snapshot,
                        "T-HEAD/Qwen3.8-2.4T-A95B-FP8-mxfp4-fp8-030",
                        None,
                        nnodes=2,
                        node_rank=1,
                        barrier_dir=barrier,
                        poll_s=0.02,
                    ).result(timeout=5)
            self.assertEqual((p0, r0), (p1, r1))
            self.assertEqual(r1, rev_a)

    def test_stop_process_group_reaps_surviving_children_after_leader_sigkill(self):
        import signal
        import time

        import recipe_runner

        with tempfile.TemporaryDirectory() as raw_root:
            pid_file = Path(raw_root) / "child.pid"
            # Leader spawns a child in the same process group and waits.
            proc = subprocess.Popen(
                [
                    sys.executable,
                    "-c",
                    (
                        "import os, subprocess, sys, time; "
                        f"c = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); "
                        f"open({str(pid_file)!r}, 'w').write(str(c.pid)); "
                        "time.sleep(60)"
                    ),
                ],
                start_new_session=True,
            )
            deadline = time.monotonic() + 5.0
            while not pid_file.exists() or not pid_file.read_text().strip():
                if time.monotonic() > deadline:
                    proc.kill()
                    self.fail("child pid file not created")
                time.sleep(0.05)
            child_pid = int(pid_file.read_text().strip())
            # Kill ONLY the group leader, leaving its child alive in the group.
            os.kill(proc.pid, signal.SIGKILL)
            proc.wait(timeout=5)
            os.kill(child_pid, 0)  # Child is still alive before cleanup.

            sent, rc = recipe_runner._stop_process_group(proc)
            self.assertFalse(sent)
            self.assertEqual(rc, -signal.SIGKILL)
            # Child must be dead after _stop_process_group.
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline:
                try:
                    os.kill(child_pid, 0)
                except ProcessLookupError:
                    break
                time.sleep(0.05)
            else:
                os.kill(child_pid, signal.SIGKILL)
                self.fail("child process survived after _stop_process_group")

    def test_pp_layer_indices_match_sglang_runtime_remainder_and_partition_override(
        self,
    ):
        import recipe_runner

        # 5 layers across PP2 -> runtime puts remainder on later stages: [0, 2) and [2, 5).
        self.assertEqual(
            recipe_runner._pp_layer_indices(5, pp_size=2, pp_rank=0), (0, 2)
        )
        self.assertEqual(
            recipe_runner._pp_layer_indices(5, pp_size=2, pp_rank=1), (2, 5)
        )
        # Custom SGLANG_PP_LAYER_PARTITION override is honored.
        env = {"SGLANG_PP_LAYER_PARTITION": "1,4"}
        self.assertEqual(
            recipe_runner._pp_layer_indices(5, pp_size=2, pp_rank=0, server_env=env),
            (0, 1),
        )
        self.assertEqual(
            recipe_runner._pp_layer_indices(5, pp_size=2, pp_rank=1, server_env=env),
            (1, 5),
        )

    def test_recent_failures_ignores_healthy_multinode_run_and_surfaces_prior_oom(self):
        with tempfile.TemporaryDirectory() as raw_root:
            root = Path(raw_root)
            base = root / "sglang/logs/sglang-for-sail"
            # Run 100: failed with OOM.
            r100 = base / "100-1" / ("a" * 12) / "model_sanity/qwen3.8-2.4t-mxfp4"
            r100.mkdir(parents=True)
            (r100 / "index.json").write_text("{}")
            (r100 / "runtime.log").write_text("CUDA out of memory\n", encoding="utf-8")
            # Run 101: later healthy run with outcome=pass and rank-1.status=0.
            r101 = base / "101-1" / ("b" * 12) / "model_sanity/qwen3.8-2.4t-mxfp4"
            (r101 / "ranks").mkdir(parents=True)
            (r101 / "index.json").write_text("{}")
            (r101 / "summary.json").write_text(
                json.dumps({"outcome": "pass"}), encoding="utf-8"
            )
            (r101 / "ranks/rank-1.status").write_text("0\n", encoding="utf-8")

            records = recent_failures(root, 102, model_filter="qwen3.8-2.4t-mxfp4")
            self.assertEqual(
                records,
                [
                    {
                        "run_id": 100,
                        "tier": "model_sanity",
                        "model": "qwen3.8-2.4t-mxfp4",
                        "codes": ["cuda_oom", "worker_oom"],
                    }
                ],
            )

    def test_recent_failures_reports_cleanup_failed_run_even_when_worker_summary_passed(
        self,
    ):
        import recipe_retention

        with tempfile.TemporaryDirectory() as raw_root:
            root = Path(raw_root)
            archive_root = root / "archive"
            archive_root.mkdir(mode=0o700)
            base = archive_root / "sglang/logs/sglang-for-sail"
            # Run 100: older OOM.
            r100 = base / "100-1" / ("a" * 12) / "model_sanity/qwen3.8-2.4t-mxfp4"
            r100.mkdir(parents=True)
            (r100 / "index.json").write_text(
                json.dumps({"job_outcome": "fail"}), encoding="utf-8"
            )
            (r100 / "runtime.log").write_text("CUDA out of memory\n", encoding="utf-8")

            # Run 102: worker summary passed, but later cluster cleanup failed
            # (RECIPE_OUTCOME=failure) so index.json records job_outcome=fail.
            src = root / "scratch-102"
            (src / "results").mkdir(parents=True)
            (src / "launcher.log").write_text(
                "Command failed during cleanup\n", encoding="utf-8"
            )
            (src / "recipe-phase.txt").write_text("cleanup\n", encoding="utf-8")
            (src / "results/summary.json").write_text(
                json.dumps({"outcome": "pass"}), encoding="utf-8"
            )
            recipe_retention.retain(
                {
                    "PPU_CI_SOURCE_SHA": "c" * 40,
                    "TIER": "model_sanity",
                    "MODEL_KEY": "qwen3.8-2.4t-mxfp4",
                    "GITHUB_RUN_ID": "102",
                    "GITHUB_RUN_ATTEMPT": "1",
                    "PPU_CI_PRIVATE_RESULTS_ROOT": str(archive_root),
                    "PPU_CI_ARTIFACT_DIR": str(src),
                    "RUNNER_TEMP": str(root / "runner-temp"),
                    "GITHUB_WORKSPACE": str(root / "workspace"),
                    "RECIPE_OUTCOME": "failure",
                }
            )
            records = recent_failures(
                archive_root, 103, model_filter="qwen3.8-2.4t-mxfp4"
            )
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0]["run_id"], 102)
            self.assertIn("worker_exit", records[0]["codes"])

    def test_failsafe_cleanup_cleans_empty_stage_dir_and_is_idempotent_on_retry(self):
        script = REPO_ROOT / "scripts/ci/ppu/cleanup_recipe_cluster.sh"
        with tempfile.TemporaryDirectory() as raw_root:
            root = Path(raw_root)
            runner_temp = root / "runner-temp"
            runner_temp.mkdir()
            ws = root / "ws"
            infra = ws / ".ppu-infra/cluster-run/scripts"
            infra.mkdir(parents=True)
            fake_bin = root / "bin"
            fake_bin.mkdir()
            (infra / "cleanup.sh").write_text("#!/usr/bin/env bash\nexit 0\n")
            (infra / "cleanup.sh").chmod(0o755)
            (fake_bin / "kubectl").write_text("#!/usr/bin/env bash\nexit 0\n")
            (fake_bin / "kubectl").chmod(0o755)

            job_name = "sglang-recipe-deadbeef01234567"
            empty_stage_dir = root / f"{job_name}.abcdef12"
            empty_stage_dir.mkdir()
            state = runner_temp / "ppu-cleanup-state.json"
            state.write_text(
                json.dumps(
                    {
                        "job_name": job_name,
                        "namespace": "ppu-sched",
                        "nnodes": 2,
                        "source_stage_dir": str(empty_stage_dir / "source.tar.gz"),
                    }
                ),
                encoding="utf-8",
            )
            env = {
                **os.environ,
                "PATH": f"{fake_bin}:{os.environ['PATH']}",
                "RUNNER_TEMP": str(runner_temp),
                "GITHUB_WORKSPACE": str(ws),
            }
            first = subprocess.run(
                ["bash", str(script)],
                env=env,
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertEqual(first.returncode, 0, first.stdout + first.stderr)
            self.assertTrue(json.loads(first.stdout)["cleanup_verified"])
            self.assertFalse(empty_stage_dir.exists())
            self.assertFalse(state.exists())

            # Immediate retry must succeed via the persisted verified marker.
            second = subprocess.run(
                ["bash", str(script)],
                env=env,
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertEqual(second.returncode, 0, second.stdout + second.stderr)
            self.assertTrue(json.loads(second.stdout)["cleanup_verified"])

    def test_select_explicit_filter_ignores_unrelated_unsupported_topology(self):
        from unittest import mock

        import recipe_select

        with tempfile.TemporaryDirectory() as raw_root:
            policy_root = Path(raw_root) / "policy"
            models_dir = policy_root / "models"
            models_dir.mkdir(parents=True)
            glm_policy = DEFAULT_POLICY_ROOT / "models/glm-5.3.yaml"
            (models_dir / "glm-5.3.yaml").write_text(
                glm_policy.read_text(encoding="utf-8"), encoding="utf-8"
            )
            (models_dir / "disagg-demo.yaml").write_text(
                glm_policy.read_text(encoding="utf-8"), encoding="utf-8"
            )
            orig_topo = recipe_select.cluster_topology

            def fake_topo(path, tier):
                if path.stem == "disagg-demo":
                    raise ValueError(
                        "unsupported cluster topology for policy disagg-demo"
                    )
                return orig_topo(path, tier)

            with (
                mock.patch.object(recipe_select, "DEFAULT_POLICY_ROOT", policy_root),
                mock.patch.object(recipe_select, "validate_paths"),
                mock.patch.object(
                    recipe_select, "cluster_topology", side_effect=fake_topo
                ),
            ):
                selected = recipe_select.select("model_sanity", "glm-5.3")
                self.assertEqual(
                    selected, {"include": [{"model": "glm-5.3", "ppu_count": 8}]}
                )
                with self.assertRaises(ValueError):
                    recipe_select.select("model_sanity", "disagg-demo")

    def test_run_worker_node_reaps_child_on_early_exit_and_propagates_rank0_error(self):
        import signal
        import time
        from unittest import mock

        import recipe_runner

        # 1) Leader SIGKILLed early -> run_worker_node must still reap child.
        with tempfile.TemporaryDirectory() as raw_root:
            root = Path(raw_root)
            results_dir = root / "art/results"
            results_dir.mkdir(parents=True)
            barrier = root / "barrier"
            barrier.mkdir()
            pid_file = root / "child.pid"
            launcher_cmd = [
                sys.executable,
                "-c",
                (
                    "import os, signal, subprocess, sys, time; "
                    "c = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); "
                    f"open({str(pid_file)!r}, 'w').write(str(c.pid)); "
                    "os.kill(os.getpid(), signal.SIGKILL)"
                ),
            ]
            with mock.patch.object(recipe_runner, "RESULTS", results_dir):
                with self.assertRaises(recipe_runner.StartupError):
                    recipe_runner.run_worker_node(
                        {"argv": launcher_cmd, "server_env": {}},
                        "fast_full",
                        nnodes=2,
                        node_rank=1,
                        dist_init_addr="127.0.0.1:29500",
                        barrier_dir=barrier,
                        poll_s=0.05,
                    )
            child_pid = int(pid_file.read_text().strip())
            exit_doc = json.loads((barrier / "exit-rank-1.json").read_text())
            self.assertEqual(exit_doc["exit_code"], -signal.SIGKILL)
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline:
                try:
                    os.kill(child_pid, 0)
                except ProcessLookupError:
                    break
                time.sleep(0.05)
            else:
                os.kill(child_pid, signal.SIGKILL)
                self.fail("rank-1 child survived run_worker_node early exit")

        # 2) rank0.done with status=error -> live rank-1 returns fail (not pass).
        with tempfile.TemporaryDirectory() as raw_root:
            root = Path(raw_root)
            results_dir = root / "art/results"
            results_dir.mkdir(parents=True)
            barrier = root / "barrier"
            barrier.mkdir()
            (barrier / "rank0.done").write_text(
                json.dumps({"status": "error"}), encoding="utf-8"
            )
            with mock.patch.object(recipe_runner, "RESULTS", results_dir):
                outcome = recipe_runner.run_worker_node(
                    {
                        "argv": [sys.executable, "-c", "import time; time.sleep(60)"],
                        "server_env": {},
                    },
                    "fast_full",
                    nnodes=2,
                    node_rank=1,
                    dist_init_addr="127.0.0.1:29500",
                    barrier_dir=barrier,
                    poll_s=0.05,
                )
            self.assertEqual(outcome["outcome"], "fail")
            exit_doc = json.loads((barrier / "exit-rank-1.json").read_text())
            self.assertEqual(exit_doc["exit_code"], 1)
            self.assertEqual(exit_doc["reason"], "rank0_error")

    def test_server_tears_down_local_process_when_rank0_barrier_write_fails(self):
        import errno
        import time
        from unittest import mock

        import recipe_runner

        spawned = {}
        real_popen = subprocess.Popen

        def tracking_popen(*args, **kwargs):
            proc = real_popen(*args, **kwargs)
            spawned["proc"] = proc
            return proc

        with tempfile.TemporaryDirectory() as raw_root:
            root = Path(raw_root)
            results_dir = root / "art/results"
            results_dir.mkdir(parents=True)
            barrier = root / "barrier"
            barrier.mkdir()

            class FakeResp:
                status = 200

                def __enter__(self):
                    return self

                def __exit__(self, *args):
                    return False

            with (
                mock.patch.object(recipe_runner, "RESULTS", results_dir),
                mock.patch.object(recipe_runner, "request", return_value=FakeResp()),
                mock.patch.object(
                    recipe_runner.subprocess, "Popen", side_effect=tracking_popen
                ),
                mock.patch.object(
                    recipe_runner,
                    "_barrier_write",
                    side_effect=OSError(errno.ENOSPC, "No space left on device"),
                ),
            ):
                with self.assertRaises(OSError):
                    with recipe_runner.server(
                        {
                            "argv": [
                                sys.executable,
                                "-c",
                                "import time; time.sleep(60)",
                            ],
                            "server_env": {},
                        },
                        "fast_full",
                        {},
                        10,
                        nnodes=2,
                        node_rank=0,
                        dist_init_addr="127.0.0.1:29500",
                        barrier_dir=barrier,
                        signal_done_on_exit=True,
                    ):
                        pass
            proc = spawned["proc"]
            deadline = time.monotonic() + 3.0
            while proc.poll() is None and time.monotonic() < deadline:
                time.sleep(0.05)
            self.assertIsNotNone(proc.poll())

    def test_failure_reason_attributes_failed_peer_rank_over_rank0_startup(self):
        import recipe_diagnostics

        with tempfile.TemporaryDirectory() as raw_root:
            src = Path(raw_root)
            (src / "worker-phase.txt").write_text("server_startup\n", encoding="utf-8")
            (src / "ranks/barrier").mkdir(parents=True)
            (src / "ranks/rank-1").mkdir(parents=True)
            (src / "ranks/rank-1.status").write_text("1\n", encoding="utf-8")
            (src / "ranks/barrier/fail-rank-1.json").write_text(
                json.dumps({"rank": 1, "exit_code": 1}), encoding="utf-8"
            )
            (src / "ranks/rank-1/worker-phase.txt").write_text(
                "multinode_network\n", encoding="utf-8"
            )
            self.assertEqual(
                recipe_diagnostics.failure_reason(src), "multinode_network"
            )
            # Cleanup precedence remains highest.
            (src / "recipe-phase.txt").write_text("cleanup\n", encoding="utf-8")
            self.assertEqual(recipe_diagnostics.failure_reason(src), "cleanup")

    def test_gid_selector_emits_matched_hca_list_when_majority_excludes_outlier(self):
        script = REPO_ROOT / "scripts/ci/ppu/recipe_multinode_gid_index.sh"
        with tempfile.TemporaryDirectory() as raw_root:
            root = Path(raw_root)
            sysfs = root / "infiniband"
            for name, slot in (
                ("mlx5_bond_0", 3),
                ("mlx5_bond_1", 3),
                ("mlx5_bond_2", 5),
            ):
                gids = sysfs / name / "ports/1/gids"
                types = sysfs / name / "ports/1/gid_attrs/types"
                gids.mkdir(parents=True)
                types.mkdir(parents=True)
                (sysfs / name / "ports/1/state").write_text("4: ACTIVE\n")
                (gids / str(slot)).write_text(
                    "fd03:0000:0000:0000:0000:0000:0000:0001\n"
                )
                (types / str(slot)).write_text("RoCE v2\n")
            hca_out = root / "hca.txt"
            proc = subprocess.run(
                ["bash", str(script), "--hca-list-file", str(hca_out)],
                env={**os.environ, "RECIPE_GID_SYSFS_ROOT": str(sysfs)},
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual(proc.stdout.strip(), "3")
            self.assertEqual(hca_out.read_text().strip(), "=mlx5_bond_0,mlx5_bond_1")

            # Verify run_recipe_pod.sh HCA list intersection against NCCL global
            # prefix & per-entry port semantics.
            pod_text = (REPO_ROOT / "scripts/ci/ppu/run_recipe_pod.sh").read_text(
                encoding="utf-8"
            )
            hca_block = pod_text[
                pod_text.index('if [[ -s "$hca_list_file"') : pod_text.index(
                    "    GLOO_SOCKET_IFNAME="
                )
            ]

            def nccl_accepted(value: str) -> list[str]:
                invert = value.startswith("^")
                value = value.removeprefix("^")
                exact = value.startswith("=")
                value = value.removeprefix("=")
                tokens = [entry.partition(":") for entry in value.split(",") if entry]

                def selected(dev_name: str, port_num: int) -> bool:
                    return any(
                        (dev_name == dev if exact else dev_name.startswith(dev))
                        and (not suffix or int(suffix) == port_num)
                        for dev, _, suffix in tokens
                    )

                return [
                    f"{dev_name}:{port_num}"
                    for dev_name in ("mlx5_bond_0", "mlx5_bond_1", "mlx5_bond_2")
                    for port_num in (1, 2)
                    if selected(dev_name, port_num) != invert
                ]

            for existing, expected_export, expected_matches in (
                (
                    "",
                    "=mlx5_bond_0,mlx5_bond_1",
                    [
                        "mlx5_bond_0:1",
                        "mlx5_bond_0:2",
                        "mlx5_bond_1:1",
                        "mlx5_bond_1:2",
                    ],
                ),
                ("=mlx5_bond_0:1", "=mlx5_bond_0:1", ["mlx5_bond_0:1"]),
                (
                    "mlx5_bond_:1",
                    "=mlx5_bond_0:1,mlx5_bond_1:1",
                    ["mlx5_bond_0:1", "mlx5_bond_1:1"],
                ),
                (
                    "^mlx5_bond_1",
                    "=mlx5_bond_0",
                    ["mlx5_bond_0:1", "mlx5_bond_0:2"],
                ),
            ):
                res = subprocess.run(
                    [
                        "bash",
                        "-c",
                        hca_block + '\nprintf "%s" "$NCCL_IB_HCA"',
                    ],
                    env={
                        **os.environ,
                        "hca_list_file": str(hca_out),
                        "RECIPE_GID_SYSFS_ROOT": str(sysfs),
                        "NCCL_IB_HCA": existing,
                        "PCCL_IB_HCA": "",
                    },
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
                self.assertEqual(res.returncode, 0, res.stderr)
                self.assertEqual(res.stdout, expected_export)
                self.assertEqual(nccl_accepted(res.stdout), expected_matches)

    def test_trusted_cluster_entrypoints_and_isolated_python_helpers(self):
        import re

        import recipe_image
        import yaml

        pr_wf = yaml.load(
            (REPO_ROOT / ".github/workflows/pr-test-ppu.yml").read_text(
                encoding="utf-8"
            ),
            Loader=yaml.BaseLoader,
        )
        nightly_wf = yaml.load(
            (REPO_ROOT / ".github/workflows/nightly-test-ppu.yml").read_text(
                encoding="utf-8"
            ),
            Loader=yaml.BaseLoader,
        )
        # Ordinary PR cluster preflight must check out the trusted workflow SHA, never candidate SHA.
        pr_cfg = pr_wf["jobs"]["ppu-cluster-config"]
        self.assertEqual(
            pr_cfg["steps"][0]["with"]["repository"], "${{ job.workflow_repository }}"
        )
        self.assertEqual(pr_cfg["steps"][0]["with"]["ref"], "${{ job.workflow_sha }}")
        self.assertIn("python3 -I -B", pr_cfg["steps"][-1]["run"])

        pr_legacy = pr_wf["jobs"]["ppu-legacy-sanity"]
        self.assertEqual(
            pr_legacy["env"]["PPU_CI_ALLOW_MULTINODE_HOST_ACCESS"], "false"
        )
        legacy_trusted = next(
            s
            for s in pr_legacy["steps"]
            if s.get("with", {}).get("path") == ".ppu-trusted-ci"
        )
        self.assertEqual(
            legacy_trusted["with"]["repository"], "${{ job.workflow_repository }}"
        )
        self.assertEqual(legacy_trusted["with"]["ref"], "${{ job.workflow_sha }}")
        self.assertIn(
            ".ppu-trusted-ci/scripts/ci/ppu/run_recipe_cluster.sh",
            next(s["run"] for s in pr_legacy["steps"] if s.get("id") == "cluster"),
        )
        self.assertIn(
            "python3 -I -B",
            nightly_wf["jobs"]["cluster-preflight"]["steps"][-1]["run"],
        )

        # Every python3 invocation in host-side shell scripts must run isolated (-I -B).
        for script_name in ("run_recipe_cluster.sh", "cleanup_recipe_cluster.sh"):
            text = (REPO_ROOT / "scripts/ci/ppu" / script_name).read_text(
                encoding="utf-8"
            )
            self.assertEqual(re.findall(r"\bpython3\s+(?!-I\s+-B\b)", text), [])

        # Host-side Python helpers must not import poisoned modules from candidate CWD.
        with tempfile.TemporaryDirectory() as raw_root:
            poison_cwd = Path(raw_root)
            (poison_cwd / "sitecustomize.py").write_text(
                "raise RuntimeError('poisoned sitecustomize')\n", encoding="utf-8"
            )
            (poison_cwd / "recipe_diagnostics.py").write_text(
                "raise RuntimeError('poisoned sibling')\n", encoding="utf-8"
            )
            for helper in ("recipe_publish.py", "recipe_image.py", "recipe_bundle.py"):
                proc = subprocess.run(
                    [
                        sys.executable,
                        "-I",
                        "-B",
                        str(REPO_ROOT / "scripts/ci/ppu" / helper),
                        "--help",
                    ],
                    cwd=poison_cwd,
                    env={**os.environ, "PYTHONPATH": str(poison_cwd)},
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
                self.assertEqual(proc.returncode, 0, proc.stderr)

            # Ordinary worker pod verification rejects host namespaces and privileged mode.
            digest = "sha256:" + "a" * 64
            env = {
                "PPU_CI_K8S_RUNTIME_DIGEST": f"registry.internal/team/sglang@{digest}",
                "PPU_CI_RECIPE_ALLOWED_IMAGE_REPOS": "registry.internal/team/",
                "PPU_CI_ALLOW_MULTINODE_HOST_ACCESS": "false",
            }
            pod_file = poison_cwd / "pod.json"
            base_status = {
                "containerStatuses": [
                    {
                        "name": "worker",
                        "imageID": f"docker-pullable://registry.internal/team/sglang@{digest}",
                    }
                ]
            }
            pod_file.write_text(
                json.dumps(
                    {
                        "spec": {
                            "hostNetwork": False,
                            "containers": [
                                {
                                    "name": "worker",
                                    "securityContext": {"privileged": False},
                                }
                            ],
                        },
                        "status": base_status,
                    }
                ),
                encoding="utf-8",
            )
            self.assertEqual(
                recipe_image.verify_pod_status(pod_file, env), f"@{digest}"
            )
            for bad_spec in (
                {"hostNetwork": True},
                {"hostIPC": True},
                {
                    "containers": [
                        {"name": "worker", "securityContext": {"privileged": True}}
                    ]
                },
            ):
                pod_file.write_text(
                    json.dumps({"spec": bad_spec, "status": base_status}),
                    encoding="utf-8",
                )
                with self.assertRaisesRegex(ValueError, "ordinary worker pod"):
                    recipe_image.verify_pod_status(pod_file, env)
                self.assertEqual(
                    recipe_image.verify_pod_status(
                        pod_file,
                        {**env, "PPU_CI_ALLOW_MULTINODE_HOST_ACCESS": "true"},
                    ),
                    f"@{digest}",
                )

    @unittest.skipUnless(shutil.which("jq"), "jq is required")
    def test_plan_incremental_multinode_label_dedupes_only_when_single_node_scheduled(
        self,
    ):
        import yaml

        wf = yaml.load(
            (REPO_ROOT / ".github/workflows/nightly-test-ppu.yml").read_text(
                encoding="utf-8"
            ),
            Loader=yaml.BaseLoader,
        )
        plan_step = next(
            s["run"] for s in wf["jobs"]["plan"]["steps"] if s.get("id") == "plan"
        )
        sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True
        ).strip()

        with tempfile.TemporaryDirectory() as raw_root:
            root = Path(raw_root)
            fake_bin = root / "bin"
            fake_bin.mkdir()
            runs_json = root / "runs.json"
            jobs_json = root / "jobs.json"
            # Mock gh CLI enforcing real gh 2.92.0 positional-arg check (`--jq --arg` fails).
            (fake_bin / "gh").write_text(
                "#!/usr/bin/env bash\n"
                "set -euo pipefail\n"
                'if [[ "${1:-}" != "api" ]]; then exit 2; fi\n'
                "shift\n"
                "endpoint=''\n"
                "slurp=0\n"
                "while (( $# > 0 )); do\n"
                '  case "$1" in\n'
                "    --paginate) shift ;;\n"
                "    --slurp) slurp=1; shift ;;\n"
                "    --jq) shift 2 ;;\n"
                "    --*) echo 'unknown or unsupported flag' >&2; exit 1 ;;\n"
                '    *) if [[ -n "$endpoint" ]]; then echo "accepts 1 arg(s), received extra" >&2; exit 1; fi; endpoint="$1"; shift ;;\n'
                "  esac\n"
                "done\n"
                'if [[ "$endpoint" == *"/workflows/nightly-test-ppu.yml/runs"* ]]; then cat "'
                + str(runs_json)
                + '"; exit 0; fi\n'
                'if [[ "$endpoint" == *"/actions/runs/100/jobs"* ]]; then\n'
                '  if (( slurp == 1 )); then printf "[%s]\\n" "$(cat "'
                + str(jobs_json)
                + '")"; else cat "'
                + str(jobs_json)
                + '"; fi\n'
                "  exit 0\n"
                "fi\n"
                "echo '{}' \n",
                encoding="utf-8",
            )
            (fake_bin / "gh").chmod(0o755)

            def run_plan(label: str, multinode_approved: bool) -> list[int]:
                out = root / f"out-{label}-{multinode_approved}"
                out.write_text("", encoding="utf-8")
                env = {
                    **os.environ,
                    "PATH": f"{fake_bin}:{os.pathsep.join((str(Path(sys.executable).parent), os.environ['PATH']))}",
                    "TIER": "model_sanity",
                    "INPUT_REF": "",
                    "INPUT_TARGET_REF": "",
                    "MODEL_FILTER": "",
                    "IMAGE_TAG": "",
                    "IMAGE_DIGEST": "",
                    "APPROVED_SHA": sha,
                    "PR_HEAD": sha,
                    "EVENT_NAME": "pull_request_target",
                    "EVENT_ACTION": "labeled",
                    "TRIGGER_LABEL": label,
                    "MULTINODE_APPROVED": str(multinode_approved).lower(),
                    "MULTINODE_APPROVED_SHA": sha if multinode_approved else "",
                    "SKIP_BUILD": "true",
                    "WHEEL_RUN": "",
                    "WHEEL_ID": "111",
                    "GITHUB_RUN_ID": "123",
                    "GITHUB_SHA": sha,
                    "GITHUB_REPOSITORY": "t-head/sglang-for-sail",
                    "GITHUB_OUTPUT": str(out),
                }
                proc = subprocess.run(
                    ["bash", "-c", plan_step],
                    cwd=REPO_ROOT,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=20,
                )
                self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
                parsed = dict(
                    line.split("=", 1) for line in out.read_text().splitlines()
                )
                return [
                    len(json.loads(parsed[k])["include"])
                    for k in ("models", "models_810e", "multinode_models")
                ]

            # 1) Nightly label schedules 12 M890P + 8 OAM-810E single-node + 0 multi-node.
            runs_json.write_text('{"workflow_runs":[]}\n', encoding="utf-8")
            jobs_json.write_text('{"jobs":[]}\n', encoding="utf-8")
            self.assertEqual(run_plan("run-ci-ppu-nightly", False), [12, 8, 0])

            # 2) Prior non-cancelled run whose single-node jobs were skipped must NOT suppress single-node.
            runs_json.write_text(
                json.dumps({"workflow_runs": [{"id": 100, "conclusion": "success"}]}),
                encoding="utf-8",
            )
            jobs_json.write_text(
                json.dumps(
                    {
                        "jobs": [
                            {"name": "Model Sanity (glm-5.3)", "conclusion": "skipped"}
                        ]
                    }
                ),
                encoding="utf-8",
            )
            self.assertEqual(run_plan("run-ci-ppu-multinode", True), [12, 8, 1])

            # 3) Prior run with active/completed single-node jobs suppresses duplicate single-node jobs.
            jobs_json.write_text(
                json.dumps(
                    {
                        "jobs": [
                            {"name": "Model Sanity (glm-5.3)", "conclusion": None},
                            {
                                "name": "Model Sanity (qwen3.8-2.4t-mxfp4, 2x8)",
                                "conclusion": "skipped",
                            },
                        ]
                    }
                ),
                encoding="utf-8",
            )
            self.assertEqual(run_plan("run-ci-ppu-multinode", True), [0, 0, 1])

            # 4) Overlapping earlier in-progress run (id 100 < 123) that passed pr-gate or plan
            #    before named single-node matrix jobs materialize also suppresses duplicate single-node jobs.
            runs_json.write_text(
                json.dumps(
                    {
                        "workflow_runs": [
                            {"id": 100, "status": "in_progress", "conclusion": None}
                        ]
                    }
                ),
                encoding="utf-8",
            )
            for inflight_jobs in (
                [
                    {
                        "name": "pr-gate / approval",
                        "status": "completed",
                        "conclusion": "success",
                    },
                    {"name": "plan", "status": "in_progress", "conclusion": None},
                ],
                [
                    {"name": "plan", "status": "completed", "conclusion": "success"},
                    {"name": "ppu-build", "status": "in_progress", "conclusion": None},
                    {
                        "name": "evalscope-wheels",
                        "status": "in_progress",
                        "conclusion": None,
                    },
                ],
            ):
                jobs_json.write_text(
                    json.dumps({"jobs": inflight_jobs}), encoding="utf-8"
                )
                self.assertEqual(run_plan("run-ci-ppu-multinode", True), [0, 0, 1])

            # 5) Prior run that only has gang job (no single-node ownership) must NOT suppress single-node.
            jobs_json.write_text(
                json.dumps(
                    {
                        "jobs": [
                            {
                                "name": "Model Sanity (qwen3.8-2.4t-mxfp4, 2x8)",
                                "status": "in_progress",
                                "conclusion": None,
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            self.assertEqual(run_plan("run-ci-ppu-multinode", True), [12, 8, 1])

    def test_recent_failures_ignores_passing_image_resolution_archive_and_catches_real_failures(
        self,
    ):
        with tempfile.TemporaryDirectory() as raw_root:
            root = Path(raw_root)
            store = root / "store"
            store.mkdir(mode=0o700)
            model = "glm-5.3"
            for run_id, worker, overall, phase, msg, has_prov in (
                (100, "fail", "failure", "cluster_worker", "CUDA out of memory", True),
                (101, "pass", "success", "cluster_worker", "normal", True),
                (102, "pass", "success", "image_resolution", "normal", True),
                (103, "pass", "failure", "cleanup", "Permission denied", True),
            ):
                src = root / f"src-{run_id}"
                (src / "results").mkdir(parents=True)
                (src / "ranks").mkdir(parents=True)
                (src / "launcher.log").write_text(msg + "\n", encoding="utf-8")
                (src / "recipe-phase.txt").write_text(phase + "\n", encoding="utf-8")
                (src / "results/summary.json").write_text(
                    json.dumps({"outcome": worker}), encoding="utf-8"
                )
                (src / "ranks/rank-1.status").write_text("0\n", encoding="utf-8")
                if has_prov:
                    (src / "provenance.json").write_text(
                        json.dumps(
                            {
                                "runtime_image": fast_result()["runtime_image"],
                                "recipe_tree_sha256": "a" * 64,
                            }
                        ),
                        encoding="utf-8",
                    )
                pub = root / f"pub-{run_id}.json"
                env = {
                    "PPU_CI_SOURCE_SHA": "a" * 40,
                    "TIER": "model_sanity",
                    "MODEL_KEY": model,
                    "GITHUB_RUN_ID": str(run_id),
                    "GITHUB_RUN_ATTEMPT": "1",
                    "PPU_CI_PRIVATE_RESULTS_ROOT": str(store),
                    "PPU_CI_ARTIFACT_DIR": str(src),
                    "RUNNER_TEMP": str(root / "tmp"),
                    "GITHUB_WORKSPACE": str(root / "ws"),
                    "RECIPE_OUTCOME": overall,
                }
                with (
                    patch.dict(os.environ, env),
                    patch.object(sys, "argv", ["recipe_report", str(pub)]),
                ):
                    report_recipe()
                records = recent_failures(store, run_id + 1, model_filter=model)
                if run_id in (100, 101, 102):
                    # Passing run 102 at phase=image_resolution must NOT shadow run 100's OOM.
                    self.assertEqual(len(records), 1)
                    self.assertEqual(records[0]["run_id"], 100)
                    self.assertIn("cuda_oom", records[0]["codes"])
                else:
                    self.assertEqual(len(records), 1)
                    self.assertEqual(records[0]["run_id"], 103)
                    self.assertIn("permission_denied", records[0]["codes"])

    def test_failure_reason_preserves_rank0_initiating_failure_over_propagated_peer_exit(
        self,
    ):
        import recipe_diagnostics
        import recipe_runner

        pod_text = (REPO_ROOT / "scripts/ci/ppu/run_recipe_pod.sh").read_text(
            encoding="utf-8"
        )
        fallback = pod_text[
            pod_text.index("write_barrier_fallback()") : pod_text.index(
                "# The runtime image"
            )
        ]

        with tempfile.TemporaryDirectory() as raw_root:
            root = Path(raw_root)
            barrier = root / "ranks/barrier"
            rank1 = root / "ranks/rank-1"
            barrier.mkdir(parents=True)
            (rank1 / "results").mkdir(parents=True)
            (root / "recipe-phase.txt").write_text("cluster_worker\n", encoding="utf-8")
            # Rank 0 fails first at eval_environment and its pod trap records rank0.done=error.
            (root / "worker-phase.txt").write_text(
                "eval_environment\n", encoding="utf-8"
            )
            r0 = subprocess.run(
                ["bash", "-c", fallback + '\nwrite_barrier_fallback "1"'],
                env={
                    **os.environ,
                    "node_rank": "0",
                    "barrier_dir": str(barrier),
                    "ranks_dir": str(barrier.parent),
                },
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertEqual(r0.returncode, 0, r0.stderr)

            # Rank 1 waiting for snapshot at model_cache_check observes rank 0's error and exits 1.
            with patch.object(recipe_runner, "RESULTS", rank1 / "results"):
                recipe_runner.phase("model_cache_check")
                with self.assertRaisesRegex(
                    RuntimeError, "rank 0 failed before publishing model snapshot"
                ):
                    recipe_runner._resolve_gang_snapshot(
                        "fixture/model",
                        None,
                        nnodes=2,
                        node_rank=1,
                        barrier_dir=barrier,
                        timeout_s=1,
                    )
            r1 = subprocess.run(
                ["bash", "-c", fallback + '\nwrite_barrier_fallback "1"'],
                env={
                    **os.environ,
                    "node_rank": "1",
                    "barrier_dir": str(barrier),
                    "ranks_dir": str(barrier.parent),
                },
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertEqual(r1.returncode, 0, r1.stderr)
            self.assertFalse((barrier / "fail-rank-1.json").exists())
            self.assertEqual(
                recipe_diagnostics.failure_reason(root), "eval_environment"
            )

            # Reverse ordering: Rank 1 fails FIRST at multinode_network while Rank 0
            # is still progressing through eval_environment -> must attribute multinode_network
            # both before Rank 0 stops and after Rank 0 receives SIGTERM (143).
            rev_root = Path(raw_root) / "peer-first"
            rev_barrier = rev_root / "ranks/barrier"
            (rev_root / "ranks/rank-1").mkdir(parents=True)
            rev_barrier.mkdir(parents=True)
            (rev_root / "recipe-phase.txt").write_text(
                "cluster_worker\n", encoding="utf-8"
            )
            (rev_root / "worker-phase.txt").write_text(
                "eval_environment\n", encoding="utf-8"
            )
            (rev_root / "ranks/rank-1/worker-phase.txt").write_text(
                "multinode_network\n", encoding="utf-8"
            )
            r1_first = subprocess.run(
                ["bash", "-c", fallback + '\nwrite_barrier_fallback "1"'],
                env={
                    **os.environ,
                    "node_rank": "1",
                    "barrier_dir": str(rev_barrier),
                    "ranks_dir": str(rev_barrier.parent),
                },
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertEqual(r1_first.returncode, 0, r1_first.stderr)
            self.assertTrue((rev_barrier / "fail-rank-1.json").is_file())
            self.assertEqual(
                recipe_diagnostics.failure_reason(rev_root), "multinode_network"
            )
            r0_term = subprocess.run(
                ["bash", "-c", fallback + '\nwrite_barrier_fallback "143"'],
                env={
                    **os.environ,
                    "node_rank": "0",
                    "barrier_dir": str(rev_barrier),
                    "ranks_dir": str(rev_barrier.parent),
                },
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertEqual(r0_term.returncode, 0, r0_term.stderr)
            self.assertEqual(
                recipe_diagnostics.failure_reason(rev_root), "multinode_network"
            )

    def test_gid_selector_and_pod_filter_enforce_per_port_gid_eligibility(self):
        script = REPO_ROOT / "scripts/ci/ppu/recipe_multinode_gid_index.sh"
        pod_text = (REPO_ROOT / "scripts/ci/ppu/run_recipe_pod.sh").read_text(
            encoding="utf-8"
        )
        hca_block = pod_text[
            pod_text.index('if [[ -s "$hca_list_file"') : pod_text.index(
                "    GLOO_SOCKET_IFNAME="
            )
        ]
        with tempfile.TemporaryDirectory() as raw_root:
            root = Path(raw_root)
            sysfs = root / "sysfs"
            for dev, port, slot in ((0, 1, 3), (0, 2, 5), (1, 1, 3), (2, 1, 5)):
                pdir = sysfs / f"mlx5_bond_{dev}/ports/{port}"
                (pdir / "gids").mkdir(parents=True)
                (pdir / "gid_attrs/types").mkdir(parents=True)
                (pdir / "state").write_text("4: ACTIVE\n", encoding="utf-8")
                (pdir / f"gids/{slot}").write_text(
                    "fd03:0000:0000:0000:0000:0000:0000:0001\n", encoding="utf-8"
                )
                (pdir / f"gid_attrs/types/{slot}").write_text(
                    "RoCE v2\n", encoding="utf-8"
                )
            hca_out = root / "rails.txt"
            det = subprocess.run(
                ["bash", str(script), "--hca-list-file", str(hca_out)],
                env={**os.environ, "RECIPE_GID_SYSFS_ROOT": str(sysfs)},
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertEqual(det.returncode, 0, det.stderr)
            self.assertEqual(det.stdout.strip(), "3")
            self.assertEqual(hca_out.read_text().strip(), "=mlx5_bond_0:1,mlx5_bond_1")

            def eval_filter(existing: str) -> subprocess.CompletedProcess:
                return subprocess.run(
                    [
                        "bash",
                        "-c",
                        "set -e\n" + hca_block + '\nprintf "%s" "$NCCL_IB_HCA"',
                    ],
                    env={
                        **os.environ,
                        "RECIPE_GID_SYSFS_ROOT": str(sysfs),
                        "NCCL_IB_GID_INDEX": "3",
                        "hca_list_file": str(hca_out),
                        "NCCL_IB_HCA": existing,
                        "PCCL_IB_HCA": "",
                    },
                    capture_output=True,
                    text=True,
                    timeout=10,
                )

            no_ov = eval_filter("")
            self.assertEqual(no_ov.returncode, 0, no_ov.stderr)
            self.assertEqual(no_ov.stdout, "=mlx5_bond_0:1,mlx5_bond_1")

            p1 = eval_filter("=mlx5_bond_0:1")
            self.assertEqual(p1.returncode, 0, p1.stderr)
            self.assertEqual(p1.stdout, "=mlx5_bond_0:1")

            # Port 2 only exposes GID 5, not the selected GID 3 -> must fail closed!
            p2 = eval_filter("=mlx5_bond_0:2")
            self.assertNotEqual(p2.returncode, 0)

            # Excluding port 1 must NOT activate ineligible port 2 on mlx5_bond_0.
            neg_p1 = eval_filter("^=mlx5_bond_0:1")
            self.assertEqual(neg_p1.returncode, 0, neg_p1.stderr)
            self.assertEqual(neg_p1.stdout, "=mlx5_bond_1")

    @unittest.skipUnless(
        all(shutil.which(tool) for tool in ("jq", "sha256sum")),
        "runner tools are required",
    )
    def test_cleanup_state_persisted_before_stage_dir_and_retained_on_marker_write_failure(
        self,
    ):
        import signal
        import time

        cluster = (REPO_ROOT / "scripts/ci/ppu/run_recipe_cluster.sh").read_text(
            encoding="utf-8"
        )
        failsafe = REPO_ROOT / "scripts/ci/ppu/cleanup_recipe_cluster.sh"
        # State rename MUST precede staging directory allocation.
        self.assertLess(
            cluster.index('mv -- "${cleanup_state}.tmp" "$cleanup_state"'),
            cluster.index('mkdir -m 0700 -- "$stage_dir"'),
        )

        with tempfile.TemporaryDirectory() as raw_root:
            root = Path(raw_root)
            stages = root / "stage"
            runtemp = root / "runner"
            bins = root / "bin"
            infra = root / ".ppu-infra/cluster-run/scripts"
            for folder in (stages, runtemp, bins, infra):
                folder.mkdir(parents=True)
            (infra / "cleanup.sh").write_text("#!/usr/bin/env bash\nexit 0\n")
            (infra / "cleanup.sh").chmod(0o700)
            (bins / "kubectl").write_text("#!/usr/bin/env bash\nexit 0\n")
            (bins / "kubectl").chmod(0o700)

            state = runtemp / "ppu-cleanup-state.json"
            marker = runtemp / "ppu-cleanup-verified.json"
            probe = root / "entered"
            env = {
                **os.environ,
                "PATH": f"{bins}:{os.environ['PATH']}",
                "raw": str(root / "scratch"),
                "stage_root": str(stages),
                "cleanup_state": str(state),
                "cleanup_verified_marker": str(marker),
                "infra": str(infra),
                "INPUT_NAMESPACE": "ppu-sched",
                "INPUT_NNODES": "2",
                "RUNNER_TEMP": str(runtemp),
                "GITHUB_WORKSPACE": str(root),
                "PROBE": str(probe),
            }

            # 1) Hard kill while jq is building state -> zero staging directories allocated.
            stage_snippet = cluster[
                cluster.index("job_hash=$(printf") : cluster.index("tar -czf")
            ]
            (bins / "jq").write_text(
                '#!/usr/bin/env bash\ntouch "$PROBE"\nexec sleep 12\n'
            )
            (bins / "jq").chmod(0o700)
            proc = subprocess.Popen(
                ["bash", "-c", "set -euo pipefail\n" + stage_snippet],
                env=env,
                start_new_session=True,
            )
            try:
                for _ in range(200):
                    if probe.exists():
                        break
                    time.sleep(0.01)
                self.assertTrue(probe.exists())
            finally:
                if proc.poll() is None:
                    os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
            self.assertEqual(list(stages.iterdir()), [])
            (bins / "jq").unlink()
            Path(str(state) + ".tmp").unlink(missing_ok=True)

            # 2) Run full pre-tar allocation, then interrupt before tar -> failsafe cleans empty stage_dir.
            alloc = subprocess.run(
                ["bash", "-c", "set -euo pipefail\n" + stage_snippet],
                env=env,
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertEqual(alloc.returncode, 0, alloc.stderr)
            self.assertEqual(len(list(stages.iterdir())), 1)
            self.assertTrue(state.is_file())
            clean1 = subprocess.run(
                ["bash", str(failsafe)],
                env=env,
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertEqual(clean1.returncode, 0, clean1.stdout + clean1.stderr)
            self.assertTrue(json.loads(clean1.stdout)["cleanup_verified"])
            self.assertEqual(list(stages.iterdir()), [])
            marker.unlink()

            # 3) Simulated marker rename failure in finish() retains cleanup_state and sets rc=1.
            state.write_text(
                json.dumps(
                    {
                        "job_name": "sglang-recipe-deadbeef01234567",
                        "namespace": "ppu-sched",
                        "nnodes": 2,
                        "source_stage_dir": str(
                            stages
                            / "sglang-recipe-deadbeef01234567.01234567/source.tar.gz"
                        ),
                    }
                ),
                encoding="utf-8",
            )
            verify_fn = cluster[
                cluster.index("write_cleanup_verified_marker()") : cluster.index(
                    "cleanup_staging_fallback()"
                )
            ]
            success_part = cluster[
                cluster.index("        if (( cleanup_ok == 0 ))") : cluster.index(
                    "    else\n        if ! write_cleanup_verified_marker no_cluster_resources"
                )
            ]
            (bins / "mv").write_text("#!/usr/bin/env bash\nexit 1\n")
            (bins / "mv").chmod(0o700)
            trap_res = subprocess.run(
                [
                    "bash",
                    "-c",
                    "set +e\n"
                    + verify_fn
                    + "\nverify_cluster_cleanup() { return 0; }\nphase() { :; }\ncleanup_ok=0\nrc=0\n"
                    + success_part
                    + '\nprintf "%s" "$rc"',
                ],
                env=env,
                capture_output=True,
                text=True,
                timeout=10,
            )
            (bins / "mv").unlink()
            self.assertEqual(trap_res.returncode, 0, trap_res.stderr)
            self.assertEqual(trap_res.stdout, "1")
            self.assertTrue(state.is_file())
            self.assertFalse(marker.exists())

            # Subsequent failsafe recovers cleanly from the retained state.
            clean2 = subprocess.run(
                ["bash", str(failsafe)],
                env=env,
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertEqual(clean2.returncode, 0, clean2.stdout + clean2.stderr)
            self.assertTrue(json.loads(clean2.stdout)["cleanup_verified"])
            self.assertFalse(state.exists())
            self.assertTrue(marker.is_file())

    def test_ppu_ci_shell_scripts_pass_bash_syntax_check(self):
        scripts = sorted((REPO_ROOT / "scripts/ci/ppu").glob("*.sh"))
        self.assertIn("run_recipe_pod.sh", [script.name for script in scripts])
        for script in scripts:
            res = subprocess.run(
                ["bash", "-n", str(script)],
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertEqual(
                res.returncode,
                0,
                f"{script.name}: {res.stdout}{res.stderr}",
            )

        pod_text = (REPO_ROOT / "scripts/ci/ppu/run_recipe_pod.sh").read_text(
            encoding="utf-8"
        )
        self.assertIn(
            "if (( nnodes > 1 )); then\n"
            '    [[ "${RECIPE_PPU_COUNT:?}" == 8 ]]\n'
            "    printf '%s\\n' multinode_network > \"$PPU_CI_ARTIFACT_DIR/worker-phase.txt\"",
            pod_text,
        )

    @unittest.skipUnless(shutil.which("jq"), "jq is required")
    def test_hardware_filter_selector_plan_and_finish_isolation(self):
        import yaml

        # 1) recipe_select CLI --hardware positive & negative contracts
        def run_select(*extra_args: str) -> dict:
            proc = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(REPO_ROOT / "scripts/ci/ppu/recipe_select.py"),
                    *extra_args,
                ],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                timeout=20,
            )
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            return json.loads(proc.stdout)

        all_items = run_select("model_sanity")["include"]
        m890_items = run_select("model_sanity", "--hardware", "zhenwu_m890")["include"]
        e810_items = run_select("model_sanity", "--hardware", "zhenwu_810e")["include"]
        self.assertEqual(
            run_select("model_sanity", "--hardware", "all")["include"], all_items
        )
        self.assertTrue(m890_items)
        self.assertTrue(e810_items)
        self.assertTrue(all(item.get("board") != "OAM-810E" for item in m890_items))
        self.assertTrue(all(item.get("board") == "OAM-810E" for item in e810_items))
        self.assertIn("qwen3.8-2.4t-mxfp4", [item["model"] for item in m890_items])
        self.assertEqual(len(m890_items) + len(e810_items), len(all_items))
        self.assertEqual(
            run_select(
                "model_sanity",
                "--model-filter",
                "qwen3.8-2.4t-mxfp4",
                "--hardware",
                "zhenwu_m890",
            )["include"],
            [{"model": "qwen3.8-2.4t-mxfp4", "ppu_count": 8, "nnodes": 2}],
        )
        with self.assertRaisesRegex(ValueError, "unsupported hardware filter"):
            select("model_sanity", "", hardware="invalid")
        with self.assertRaisesRegex(ValueError, "targets hardware 'zhenwu_m890'"):
            select("model_sanity", "qwen3.8-2.4t-mxfp4", hardware="zhenwu_810e")

        # 2) Workflow plan step: invalid hardware_filter fails closed, valid filters split matrices,
        #    and blank hardware_filter omits --hardware for un-rebased PR compatibility.
        wf = yaml.load(
            (REPO_ROOT / ".github/workflows/nightly-test-ppu.yml").read_text(
                encoding="utf-8"
            ),
            Loader=yaml.BaseLoader,
        )
        plan_step = next(
            s["run"] for s in wf["jobs"]["plan"]["steps"] if s.get("id") == "plan"
        )
        finish_step = next(
            s["run"]
            for s in wf["jobs"]["recipe-sanity-finish"]["steps"]
            if s.get("id") == "summary"
        )
        sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True
        ).strip()

        def exec_plan(
            hw_filter: str,
            *,
            event_name: str = "workflow_dispatch",
            tier: str = "model_sanity",
            model_filter: str = "",
            pr_head: str = "",
            wheel_id: str = "",
            workflow_ref: str = "t-head/sglang-for-sail/.github/workflows/nightly-test-ppu.yml@refs/heads/test",
        ) -> tuple[subprocess.CompletedProcess, dict]:
            with tempfile.TemporaryDirectory() as raw_root:
                out = Path(raw_root) / "out"
                out.write_text("", encoding="utf-8")
                env = {
                    **os.environ,
                    "PATH": os.pathsep.join(
                        (str(Path(sys.executable).parent), os.environ["PATH"])
                    ),
                    "TIER": tier,
                    "INPUT_REF": "",
                    "INPUT_TARGET_REF": "",
                    "MODEL_FILTER": model_filter,
                    "HARDWARE_FILTER": hw_filter,
                    "IMAGE_TAG": "v1.0.0-test",
                    "IMAGE_DIGEST": "",
                    "APPROVED_SHA": sha,
                    "PR_HEAD": pr_head,
                    "PR_NUMBER": "",
                    "EVENT_NAME": event_name,
                    "WORKFLOW_REF": workflow_ref,
                    "EVENT_ACTION": "",
                    "TRIGGER_LABEL": "",
                    "MULTINODE_APPROVED": "true",
                    "MULTINODE_APPROVED_SHA": sha,
                    "SKIP_BUILD": "true",
                    "WHEEL_RUN": "",
                    "WHEEL_ID": wheel_id,
                    "GITHUB_RUN_ID": "123",
                    "GITHUB_SHA": sha,
                    "GITHUB_REPOSITORY": "t-head/sglang-for-sail",
                    "GITHUB_OUTPUT": str(out),
                }
                proc = subprocess.run(
                    ["bash", "-c", plan_step],
                    cwd=REPO_ROOT,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=20,
                )
                parsed = (
                    dict(line.split("=", 1) for line in out.read_text().splitlines())
                    if out.read_text().strip()
                    else {}
                )
                return proc, parsed

        bad_proc, _ = exec_plan("810e")
        self.assertNotEqual(bad_proc.returncode, 0)
        self.assertIn("require hardware_filter", bad_proc.stderr)

        # Nightly dispatches reject "all" and invalid pools; blank defaults to zhenwu_m890.
        nightly_refs = (
            "t-head/sglang-for-sail/.github/workflows/nightly-test-ppu.yml@refs/heads/test",
            "t-head/sglang-for-sail/.github/workflows/nightly-dispatch-ppu.yml@refs/heads/sail_ci_cd",
        )
        for bad_hw in ("all", "810e"):
            for ev in ("workflow_dispatch", "schedule"):
                for mf in ("", " , ", "deepseek-v4-flash-810e-w8a8"):
                    for wref in nightly_refs:
                        with self.subTest(bad_hw=bad_hw, ev=ev, mf=mf, wref=wref):
                            bad_nightly, _ = exec_plan(
                                bad_hw,
                                event_name=ev,
                                model_filter=mf,
                                workflow_ref=wref,
                            )
                            self.assertNotEqual(bad_nightly.returncode, 0)
                            self.assertIn("require hardware_filter", bad_nightly.stderr)

        e810_proc, e810_out = exec_plan("zhenwu_810e")
        self.assertEqual(e810_proc.returncode, 0, e810_proc.stdout + e810_proc.stderr)
        self.assertEqual(e810_out["hardware"], "zhenwu_810e")
        self.assertEqual(e810_out["has_single_node"], "false")
        self.assertEqual(e810_out["has_810e"], "true")
        self.assertEqual(e810_out["has_multi_node"], "false")
        self.assertEqual(json.loads(e810_out["models"])["include"], [])
        self.assertEqual(
            json.loads(e810_out["models_810e"])["include"],
            json.loads(e810_out["all_models"])["include"],
        )

        m890_proc, m890_out = exec_plan("zhenwu_m890")
        self.assertEqual(m890_proc.returncode, 0, m890_proc.stdout + m890_proc.stderr)
        self.assertEqual(m890_out["hardware"], "zhenwu_m890")
        self.assertEqual(m890_out["has_single_node"], "true")
        self.assertEqual(m890_out["has_810e"], "false")
        self.assertEqual(m890_out["has_multi_node"], "true")
        self.assertEqual(json.loads(m890_out["models_810e"])["include"], [])

        # Blank hardware_filter on Nightly defaults to zhenwu_m890 (matches concurrency group)
        # and rejects an 810E-only model_filter rather than crossing pools.
        for ev in ("workflow_dispatch", "schedule"):
            for wref in nightly_refs:
                with self.subTest(ev=ev, wref=wref):
                    blank_proc, blank_out = exec_plan(
                        "", event_name=ev, workflow_ref=wref
                    )
                    self.assertEqual(
                        blank_proc.returncode,
                        0,
                        blank_proc.stdout + blank_proc.stderr,
                    )
                    self.assertEqual(blank_out["hardware"], "zhenwu_m890")
                    self.assertEqual(blank_out["has_810e"], "false")
                    self.assertEqual(blank_out["all_models"], m890_out["all_models"])
        cross_pool_proc, _ = exec_plan(
            "",
            event_name="workflow_dispatch",
            model_filter="deepseek-v4-flash-810e-w8a8",
        )
        self.assertNotEqual(cross_pool_proc.returncode, 0)

        # pr-test-ppu.yml workflow_dispatch and PR runs (with numeric wheel_id) keep both pools.
        pr_disp_proc, pr_disp_out = exec_plan(
            "",
            event_name="workflow_dispatch",
            workflow_ref="t-head/sglang-for-sail/.github/workflows/pr-test-ppu.yml@refs/heads/test",
        )
        self.assertEqual(
            pr_disp_proc.returncode, 0, pr_disp_proc.stdout + pr_disp_proc.stderr
        )
        self.assertEqual(pr_disp_out["hardware"], "")
        self.assertEqual(pr_disp_out["has_single_node"], "true")
        self.assertEqual(pr_disp_out["has_810e"], "true")

        pr_proc, pr_out = exec_plan(
            "", event_name="pull_request_target", pr_head=sha, wheel_id="111"
        )
        self.assertEqual(pr_proc.returncode, 0, pr_proc.stdout + pr_proc.stderr)
        self.assertEqual(pr_out["artifact"], "111")
        self.assertEqual(pr_out["skip_wheel_install"], "false")
        self.assertEqual(pr_out["hardware"], "")
        self.assertEqual(pr_out["has_single_node"], "true")
        self.assertEqual(pr_out["has_810e"], "true")
        self.assertEqual(pr_out["has_multi_node"], "true")
        m890_models = {
            m["model"] for m in json.loads(m890_out["all_models"])["include"]
        }
        e810_models = {
            m["model"] for m in json.loads(e810_out["all_models"])["include"]
        }
        self.assertTrue(m890_models)
        self.assertTrue(e810_models)
        self.assertTrue(m890_models.isdisjoint(e810_models))

        # Legacy un-rebased PR compat: blank hardware_filter must NOT pass --hardware.
        with tempfile.TemporaryDirectory() as raw_root:
            ws = Path(raw_root) / "ws"
            (ws / "scripts/ci/ppu").mkdir(parents=True)
            (ws / "scripts/ci/ppu/recipe_image.py").write_text(
                (REPO_ROOT / "scripts/ci/ppu/recipe_image.py").read_text(
                    encoding="utf-8"
                ),
                encoding="utf-8",
            )
            (ws / "scripts/ci/ppu/recipe_select.py").write_text(
                "import sys\n"
                "assert '--hardware' not in sys.argv, f'unexpected --hardware: {sys.argv}'\n"
                'print(\'{"include":[{"model":"glm-5.3","ppu_count":8}]}\')\n',
                encoding="utf-8",
            )
            subprocess.run(["git", "init", "-q"], cwd=ws, check=True)
            subprocess.run(
                ["git", "config", "user.email", "ci@example.com"], cwd=ws, check=True
            )
            subprocess.run(["git", "config", "user.name", "CI"], cwd=ws, check=True)
            subprocess.run(["git", "add", "."], cwd=ws, check=True)
            subprocess.run(
                ["git", "commit", "--no-gpg-sign", "-q", "-m", "stub"],
                cwd=ws,
                check=True,
            )
            stub_sha = subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=ws, text=True
            ).strip()
            out = Path(raw_root) / "out"
            out.write_text("", encoding="utf-8")
            proc = subprocess.run(
                ["bash", "-c", plan_step],
                cwd=ws,
                env={
                    **os.environ,
                    "PATH": os.pathsep.join(
                        (str(Path(sys.executable).parent), os.environ["PATH"])
                    ),
                    "TIER": "fast_sanity",
                    "INPUT_REF": "",
                    "INPUT_TARGET_REF": "",
                    "MODEL_FILTER": "",
                    "HARDWARE_FILTER": "",
                    "IMAGE_TAG": "",
                    "IMAGE_DIGEST": "",
                    "APPROVED_SHA": stub_sha,
                    "PR_HEAD": "",
                    "PR_NUMBER": "",
                    "EVENT_NAME": "workflow_dispatch",
                    "EVENT_ACTION": "",
                    "TRIGGER_LABEL": "",
                    "MULTINODE_APPROVED": "false",
                    "MULTINODE_APPROVED_SHA": "",
                    "SKIP_BUILD": "true",
                    "WHEEL_RUN": "",
                    "WHEEL_ID": "111",
                    "GITHUB_RUN_ID": "123",
                    "GITHUB_SHA": stub_sha,
                    "GITHUB_REPOSITORY": "t-head/sglang-for-sail",
                    "GITHUB_OUTPUT": str(out),
                },
                capture_output=True,
                text=True,
                timeout=15,
            )
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)

        # 3) recipe-sanity-finish truth table across M890P, 810E, and multi-node lanes
        for s_res, e_res, m_res, h_s, h_e, h_m, exp in (
            ("success", "skipped", "skipped", "true", "false", "false", "success"),
            ("skipped", "success", "skipped", "false", "true", "false", "success"),
            ("success", "success", "success", "true", "true", "true", "success"),
            ("success", "failure", "skipped", "true", "true", "false", "failure"),
            ("success", "cancelled", "skipped", "true", "true", "false", "cancelled"),
            ("skipped", "skipped", "skipped", "false", "false", "false", "failure"),
        ):
            with (
                self.subTest(s=s_res, e=e_res, m=m_res),
                tempfile.TemporaryDirectory() as raw_root,
            ):
                out = Path(raw_root) / "out"
                out.write_text("", encoding="utf-8")
                proc = subprocess.run(
                    ["bash", "-c", finish_step],
                    env={
                        **os.environ,
                        "SINGLE_RESULT": s_res,
                        "E810_RESULT": e_res,
                        "MULTI_RESULT": m_res,
                        "HAS_SINGLE": h_s,
                        "HAS_810E": h_e,
                        "HAS_MULTI": h_m,
                        "GITHUB_OUTPUT": str(out),
                    },
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
                self.assertEqual(proc.returncode, 0 if exp == "success" else 1)
                self.assertIn(f"result={exp}", out.read_text(encoding="utf-8"))

    def test_recipe_container_uses_local_hf_home_and_cleans_up(self):
        container_script = REPO_ROOT / "scripts/ci/ppu/recipe_container.sh"
        for should_fail in (False, True):
            with (
                self.subTest(should_fail=should_fail),
                tempfile.TemporaryDirectory() as raw_root,
            ):
                root = Path(raw_root)
                source = root / "source"
                scripts = source / "scripts/ci/ppu"
                scripts.mkdir(parents=True)
                shutil.copy2(container_script, scripts / "recipe_container.sh")
                (scripts / "check_dependencies.py").write_text(
                    "import pathlib, sys\n"
                    "if sys.argv[1] == 'snapshot':\n"
                    "    pathlib.Path(sys.argv[2]).write_text('{}', encoding='utf-8')\n",
                    encoding="utf-8",
                )
                (scripts / "ppu_recipe.py").write_text(
                    "import json, os, pathlib, sys\n"
                    "hf_home = pathlib.Path(os.environ['HF_HOME'])\n"
                    "hf_home.mkdir(parents=True, exist_ok=True)\n"
                    "(hf_home / 'marker.txt').write_text('ok', encoding='utf-8')\n"
                    "record = {\n"
                    "    'HF_HOME': os.environ.get('HF_HOME'),\n"
                    "    'HF_MODULES_CACHE': os.environ.get('HF_MODULES_CACHE'),\n"
                    "    'HF_HUB_CACHE': os.environ.get('HF_HUB_CACHE'),\n"
                    "    'HUGGINGFACE_HUB_CACHE': os.environ.get('HUGGINGFACE_HUB_CACHE'),\n"
                    "}\n"
                    "pathlib.Path(os.environ['PPU_CI_ARTIFACT_DIR'], 'hf-env.json').write_text(\n"
                    "    json.dumps(record), encoding='utf-8'\n"
                    ")\n"
                    "if os.environ.get('TEST_FAIL_VALIDATE') == '1':\n"
                    "    raise SystemExit(7)\n",
                    encoding="utf-8",
                )
                artifacts = root / "artifacts"
                artifacts.mkdir()
                jit = root / "jit"
                jit.mkdir()
                tmpdir = root / "local-tmp"
                tmpdir.mkdir()
                hf_cache_root = root / "shared-hf-cache"
                (hf_cache_root / "hub").mkdir(parents=True)
                env = {
                    **os.environ,
                    "PATH": os.pathsep.join(
                        (str(Path(sys.executable).parent), os.environ["PATH"])
                    ),
                    "TMPDIR": str(tmpdir),
                    "PPU_CI_ARTIFACT_DIR": str(artifacts),
                    "PPU_CI_RECIPE_SOURCE_DIR": str(source),
                    "PPU_CI_RECIPE_JIT_DIR": str(jit),
                    "PPU_CI_HF_CACHE_ROOT": str(hf_cache_root),
                    "PPU_CI_SKIP_WHEEL_INSTALL": "true",
                    "TEST_FAIL_VALIDATE": "1" if should_fail else "0",
                }
                proc = subprocess.run(
                    ["bash", str(scripts / "recipe_container.sh"), "validate"],
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=15,
                )
                self.assertEqual(
                    proc.returncode,
                    7 if should_fail else 0,
                    proc.stdout + proc.stderr,
                )
                recorded = json.loads(
                    (artifacts / "hf-env.json").read_text(encoding="utf-8")
                )
                hf_home = Path(recorded["HF_HOME"])
                self.assertEqual(hf_home.parent.resolve(), tmpdir.resolve())
                self.assertEqual(
                    Path(recorded["HF_MODULES_CACHE"]), hf_home / "modules"
                )
                self.assertEqual(recorded["HF_HUB_CACHE"], str(hf_cache_root / "hub"))
                self.assertEqual(
                    recorded["HUGGINGFACE_HUB_CACHE"], str(hf_cache_root / "hub")
                )
                self.assertFalse((artifacts / "hf-cache").exists())
                self.assertFalse(hf_home.exists())


if __name__ == "__main__":
    unittest.main()
