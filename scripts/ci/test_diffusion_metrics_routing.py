"""Routing, smoke-step, and containerized retry checks for diffusion CI."""

import ast
import importlib.util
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

import yaml

ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = ROOT / ".github" / "workflows"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


path_routing = _load(
    "path_routing", ROOT / "python" / "sglang" / "test" / "ci" / "path_routing.py"
)


def _workflow(name):
    return yaml.safe_load((WORKFLOWS / name).read_text(encoding="utf-8"))


def _call_outputs(workflow):
    # YAML 1.1 reads the `on:` key as True.
    return workflow[True]["workflow_call"]["outputs"]


def _strip_gha_wrapper(text):
    stripped = text.strip()
    if stripped.startswith("${{") and stripped.endswith("}}"):
        return stripped[3:-2].strip()
    return stripped


_TOKEN_RE = re.compile(
    r"\s*(?:(&&|\|\||==|!=|[!()])|'([^']*)'|(\d+)|([A-Za-z_][A-Za-z0-9_.\-]*\([^()]*\)(?:\.[A-Za-z_][A-Za-z0-9_.\-]*)?|[A-Za-z_][A-Za-z0-9_.\-]*))"
)


def _eval_gha_expr(expr, env):
    """Evaluate the subset of GitHub Actions expressions used in workflow gates.

    Matches Actions truthiness where non-empty strings (including `'false'`) are
    truthy and `&&` / `||` return the deciding operand value.
    """
    src = _strip_gha_wrapper(expr)
    tokens = []
    pos = 0
    while pos < len(src):
        if src[pos].isspace():
            pos += 1
            continue
        match = _TOKEN_RE.match(src, pos)
        if not match:
            raise ValueError(f"Unsupported GHA token at {pos}: {src[pos:]!r}")
        op, quoted, number, ident = match.groups()
        if op is not None:
            tokens.append(("OP", op))
        elif quoted is not None:
            tokens.append(("STR", quoted))
        elif number is not None:
            tokens.append(("INT", int(number)))
        else:
            tokens.append(("ID", ident))
        pos = match.end()

    index = 0

    def peek():
        return tokens[index] if index < len(tokens) else (None, None)

    def truthy(val):
        return bool(val)

    def parse_or():
        left = parse_and()
        while peek() == ("OP", "||"):
            nonlocal index
            index += 1
            right = parse_and()
            left = left if truthy(left) else right
        return left

    def parse_and():
        left = parse_eq()
        while peek() == ("OP", "&&"):
            nonlocal index
            index += 1
            right = parse_eq()
            left = right if truthy(left) else left
        return left

    def parse_eq():
        left = parse_unary()
        while peek()[0] == "OP" and peek()[1] in ("==", "!="):
            nonlocal index
            op = tokens[index][1]
            index += 1
            right = parse_unary()
            left = (left == right) if op == "==" else (left != right)
        return left

    def parse_unary():
        nonlocal index
        if peek() == ("OP", "!"):
            index += 1
            return not truthy(parse_unary())
        if peek() == ("OP", "("):
            index += 1
            val = parse_or()
            if peek() != ("OP", ")"):
                raise ValueError(f"Missing ')' in {src!r}")
            index += 1
            return val
        kind, value = peek()
        index += 1
        if kind in ("STR", "INT"):
            return value
        if kind == "ID":
            if value == "true":
                return True
            if value == "false":
                return False
            if value in env:
                return env[value]
            raise KeyError(f"Unbound GHA expression symbol {value!r} in {src!r}")
        raise ValueError(f"Unexpected token {(kind, value)!r} in {src!r}")

    result = parse_or()
    if index != len(tokens):
        raise ValueError(f"Trailing tokens in {src!r}: {tokens[index:]}")
    return result


def _gha_output_str(val):
    if isinstance(val, bool):
        return "true" if val else "false"
    return "" if val is None else str(val)


def _write_executable(path: Path, body: str) -> None:
    path.write_text(body, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)


class TestDiffusionMetricsRouting(unittest.TestCase):
    def _simulate_detect(
        self,
        changed_files,
        *,
        event_name="pull_request_target",
        base_ref="main",
        git_ref="",
        run_all_tests=False,
        pr_api_payload=None,
        gh_exit_code=0,
    ):
        detect_wf = _workflow("_pr-test-detect-changes.yml")
        job = detect_wf["jobs"]["detect"]
        filters = path_routing.load_filters()
        scope_step = next(s for s in job["steps"] if s.get("id") == "scope")

        run_all = "true" if (event_name == "schedule" or run_all_tests) else "false"
        env = {
            "github.event_name": event_name,
            "github.base_ref": base_ref,
            "inputs.git_ref": git_ref,
            "steps.run-mode.outputs.run_all_tests": run_all,
        }
        if run_all == "true":
            for name in filters:
                env[f"steps.filter.outputs.{name}"] = ""
                env[f"steps.filter.outputs.{name}_count"] = ""
        else:
            for name, globs in filters.items():
                match = path_routing.matcher(globs)
                count = sum(1 for p in changed_files if match(p))
                env[f"steps.filter.outputs.{name}"] = "true" if count > 0 else "false"
                env[f"steps.filter.outputs.{name}_count"] = str(count)

        scope_outputs = {
            "diffusion_srt_only": "",
            "diffusion_srt_smoke": "",
            "diffusion_kernel_only": "",
        }
        scope_ran = bool(_eval_gha_expr(scope_step["if"], env))
        if scope_ran:
            if not shutil.which("jq"):
                raise unittest.SkipTest(
                    "jq is required to run the scope verification step"
                )
            with tempfile.TemporaryDirectory() as tmp:
                tmp_path = Path(tmp)
                gh_bin = tmp_path / "bin" / "gh"
                gh_bin.parent.mkdir()
                payload_path = tmp_path / "pr.json"
                payload = (
                    pr_api_payload
                    if pr_api_payload is not None
                    else {
                        "base": {"sha": "base-sha"},
                        "head": {"sha": "head-sha"},
                        "changed_files": len(changed_files),
                    }
                )
                payload_path.write_text(json.dumps(payload), encoding="utf-8")
                _write_executable(
                    gh_bin,
                    f"#!/bin/sh\n"
                    f"if [ {gh_exit_code} -ne 0 ]; then exit {gh_exit_code}; fi\n"
                    f"cat {str(payload_path)!r}\n",
                )
                out_file = tmp_path / "github_output"
                out_file.touch()
                step_env = dict(
                    os.environ,
                    PATH=f"{gh_bin.parent}:{os.environ['PATH']}",
                    GITHUB_OUTPUT=str(out_file),
                    GITHUB_REPOSITORY="sgl-project/sglang",
                    SRT_SCOPED=env["steps.filter.outputs.diffusion_srt_scoped"],
                    SMOKE_LLADA=env["steps.filter.outputs.diffusion_metrics"],
                    SMOKE_QWEN_EDIT=env[
                        "steps.filter.outputs.diffusion_smoke_qwen_edit"
                    ],
                    SMOKE_LINGBOT=env["steps.filter.outputs.diffusion_smoke_lingbot"],
                    SMOKE_CLIP=env["steps.filter.outputs.diffusion_smoke_clip"],
                    SMOKE_SIGLIP=env["steps.filter.outputs.diffusion_smoke_siglip"],
                    SMOKE_WAN_ANIMATE=env[
                        "steps.filter.outputs.diffusion_smoke_wan_animate"
                    ],
                    GH_TOKEN="unused",
                    PR_NUMBER="58855",
                    BASE_SHA="base-sha",
                    HEAD_SHA="head-sha",
                )
                subprocess.run(
                    ["bash", "-e", "-c", scope_step["run"]],
                    env=step_env,
                    check=True,
                )
                for line in out_file.read_text(encoding="utf-8").splitlines():
                    if "=" in line:
                        key, val = line.split("=", 1)
                        scope_outputs[key] = val

        for key, val in scope_outputs.items():
            env[f"steps.scope.outputs.{key}"] = val

        outputs = {
            name: _gha_output_str(_eval_gha_expr(expr, env))
            for name, expr in job["outputs"].items()
        }
        return scope_ran, outputs

    def test_metrics_only_pr_replaces_server_matrix(self):
        for paths in (
            ["python/sglang/srt/observability/metrics_collector.py"],
            [
                "python/sglang/srt/observability/metrics_collector.py",
                "python/sglang/srt/observability/req_time_stats.py",
                "python/sglang/srt/managers/scheduler.py",
            ],
            [
                "python/sglang/srt/observability/utils.py",
                "test/registered/unit/diffusion/test_tiny_autoencoder.py",
            ],
        ):
            with self.subTest(paths=paths):
                scope_ran, out = self._simulate_detect(paths)
                self.assertTrue(scope_ran)
                self.assertEqual(out["diffusion_srt_only"], "true")
                self.assertEqual(out["diffusion_srt_smoke"], "llada_image_bf16_t2i")
                self.assertEqual(out["diffusion_kernel_only"], "")
                self.assertEqual(out["multimodal_gen"], "true")
                self.assertEqual(out["multimodal_gen_gpu"], "true")
                self.assertEqual(out["multimodal_gen_server"], "false")
                self.assertEqual(out["diffusion_sm103"], "false")

    def test_shared_media_and_srt_model_prs_scope_to_targeted_smoke(self):
        cases = (
            (
                "shared_media_budget",
                [
                    "python/sglang/srt/multimodal/media_budget.py",
                    "python/sglang/srt/managers/tokenizer_manager.py",
                ],
                "qwen_image_edit_ti2i",
                "false",
            ),
            (
                "shared_media_mm_kernel",
                ["python/sglang/kernels/ops/mm/process/resize.py"],
                "qwen_image_edit_ti2i",
                "false",
            ),
            (
                "shared_media_future_media_input",
                ["python/sglang/media_input/image.py"],
                "qwen_image_edit_ti2i",
                "false",
            ),
            (
                "qwen2_5_vl",
                ["python/sglang/srt/models/qwen2_5_vl.py"],
                "qwen_image_edit_ti2i",
                "false",
            ),
            (
                "vision_utils_keeps_sm103",
                ["python/sglang/srt/layers/attention/vision_utils.py"],
                "qwen_image_edit_ti2i",
                "true",
            ),
            (
                "qwen3_vl_and_media_processing",
                [
                    "python/sglang/srt/models/qwen3_vl.py",
                    "python/sglang/srt/multimodal/qwen_vl_media_processing.py",
                ],
                "lingbot_video_moe_ti2v",
                "false",
            ),
            (
                "srt_models_utils_covers_both_qwen_vl",
                ["python/sglang/srt/models/utils.py"],
                "qwen_image_edit_ti2i lingbot_video_moe_ti2v",
                "false",
            ),
            (
                "clip",
                ["python/sglang/srt/models/clip.py"],
                "fast_hunyuan_video wan2_2_animate_2_14b_ref2v",
                "false",
            ),
            (
                "siglip",
                ["python/sglang/srt/models/siglip.py"],
                "pi05_action_http",
                "false",
            ),
            (
                "wan_animate_audio_and_merge_state",
                [
                    "python/sglang/srt/multimodal/audio_from_video.py",
                    "python/sglang/srt/layers/attention/merge_state.py",
                ],
                "wan2_2_animate_2_14b_ref2v",
                "false",
            ),
            (
                "hunyuan_image3_unit_only",
                [
                    "python/sglang/srt/models/hunyuan.py",
                    "python/sglang/srt/models/siglip2.py",
                ],
                "",
                "false",
            ),
            (
                "combined_metrics_media_qwen3vl",
                [
                    "python/sglang/srt/observability/metrics_collector.py",
                    "python/sglang/srt/multimodal/media_io.py",
                    "python/sglang/srt/models/qwen3_vl.py",
                    "python/sglang/srt/managers/scheduler.py",
                ],
                "llada_image_bf16_t2i qwen_image_edit_ti2i lingbot_video_moe_ti2v",
                "false",
            ),
        )
        for label, paths, expected_smoke, expected_sm103 in cases:
            with self.subTest(case=label):
                scope_ran, out = self._simulate_detect(paths)
                self.assertTrue(scope_ran)
                self.assertEqual(out["diffusion_srt_only"], "true")
                self.assertEqual(out["diffusion_srt_smoke"], expected_smoke)
                self.assertEqual(out["multimodal_gen"], "true")
                self.assertEqual(out["multimodal_gen_gpu"], "true")
                self.assertEqual(out["multimodal_gen_server"], "false")
                self.assertEqual(out["diffusion_sm103"], expected_sm103)

    def test_every_shared_media_and_srt_model_file_is_mapped_in_srt_scoped(self):
        filters = path_routing.load_filters()
        is_scoped = path_routing.matcher(filters["diffusion_srt_scoped"])
        all_paths = list(path_routing.module_paths().values()) + [
            "python/sglang/media_input/image.py"
        ]
        for group in ("diffusion_metrics", "shared_media", "diffusion_srt_models"):
            in_group = path_routing.matcher(filters[group])
            matched = [p for p in all_paths if in_group(p)]
            self.assertTrue(matched, f"no files matched {group}")
            unmapped = [p for p in matched if not is_scoped(p)]
            self.assertEqual(
                unmapped,
                [],
                f"{group} files missing from diffusion_srt_scoped: {unmapped}",
            )

    def test_mixed_or_renamed_changes_keep_server_matrix(self):
        for label, paths, expected_sm103 in (
            (
                "metrics_plus_diffusion_code",
                [
                    "python/sglang/srt/observability/metrics_collector.py",
                    "python/sglang/multimodal_gen/envs.py",
                ],
                "true",
            ),
            (
                "shared_media_plus_diffusion_runtime",
                [
                    "python/sglang/srt/multimodal/media_budget.py",
                    "python/sglang/multimodal_gen/runtime/utils/vision.py",
                ],
                "true",
            ),
            (
                "srt_model_plus_breakable_cuda_graph",
                [
                    "python/sglang/srt/models/qwen3_vl.py",
                    "python/sglang/srt/model_executor/runner_backend_utils/breakable_cuda_graph/context.py",
                ],
                "true",
            ),
            (
                "metrics_plus_tracing",
                [
                    "python/sglang/srt/observability/metrics_collector.py",
                    "python/sglang/srt/observability/trace.py",
                ],
                "false",
            ),
            (
                "rename_adds_non_metrics_observability_file",
                [
                    "python/sglang/srt/observability/metrics_collector.py",
                    "python/sglang/srt/observability/renamed_metrics.py",
                ],
                "false",
            ),
        ):
            with self.subTest(case=label):
                scope_ran, out = self._simulate_detect(paths)
                self.assertFalse(scope_ran)
                self.assertEqual(out["diffusion_srt_only"], "")
                self.assertEqual(out["diffusion_srt_smoke"], "")
                self.assertEqual(out["multimodal_gen_gpu"], "true")
                self.assertEqual(out["multimodal_gen_server"], "true")
                self.assertEqual(out["diffusion_sm103"], expected_sm103)

    def test_failed_revision_verification_falls_back_to_server_matrix(self):
        metrics_only = ["python/sglang/srt/observability/metrics_collector.py"]
        bad_cases = (
            (
                "stale_head_sha",
                {
                    "base": {"sha": "base-sha"},
                    "head": {"sha": "other-head"},
                    "changed_files": 1,
                },
                0,
            ),
            (
                "stale_base_sha",
                {
                    "base": {"sha": "other-base"},
                    "head": {"sha": "head-sha"},
                    "changed_files": 1,
                },
                0,
            ),
            (
                "zero_changed_files",
                {
                    "base": {"sha": "base-sha"},
                    "head": {"sha": "head-sha"},
                    "changed_files": 0,
                },
                0,
            ),
            (
                "api_cap_reached",
                {
                    "base": {"sha": "base-sha"},
                    "head": {"sha": "head-sha"},
                    "changed_files": 3000,
                },
                0,
            ),
            ("gh_api_error", {}, 1),
        )
        for label, payload, exit_code in bad_cases:
            with self.subTest(case=label):
                scope_ran, out = self._simulate_detect(
                    metrics_only, pr_api_payload=payload, gh_exit_code=exit_code
                )
                self.assertTrue(scope_ran)
                self.assertEqual(out["diffusion_srt_only"], "")
                self.assertEqual(out["diffusion_srt_smoke"], "")
                self.assertEqual(out["multimodal_gen_gpu"], "true")
                self.assertEqual(out["multimodal_gen_server"], "true")

    def test_non_main_or_scheduled_runs_keep_server_matrix(self):
        metrics_only = ["python/sglang/srt/observability/metrics_collector.py"]
        for label, kwargs in (
            ("non_main_base", {"base_ref": "release/v0.5"}),
            ("explicit_git_ref", {"git_ref": "refs/heads/test"}),
            ("schedule", {"event_name": "schedule"}),
            ("run_all_tests", {"run_all_tests": True}),
        ):
            with self.subTest(case=label):
                scope_ran, out = self._simulate_detect(metrics_only, **kwargs)
                self.assertFalse(scope_ran)
                self.assertEqual(out["diffusion_srt_only"], "")
                self.assertEqual(out["diffusion_srt_smoke"], "")
                self.assertEqual(out["multimodal_gen_server"], "true")

    def test_diffusion_kernel_only_scope_still_works(self):
        scope_ran, out = self._simulate_detect(
            ["test/registered/kernels/ops/diffusion/test_rope.py"]
        )
        self.assertTrue(scope_ran)
        self.assertEqual(out["diffusion_kernel_only"], "true")
        self.assertEqual(out["diffusion_srt_only"], "")
        self.assertEqual(out["diffusion_srt_smoke"], "")
        self.assertEqual(out["main_package"], "false")
        self.assertEqual(out["multimodal_gen_server"], "false")
        self.assertEqual(out["diffusion_sm103"], "true")

    def test_reusable_workflow_outputs_and_caller_wiring(self):
        detect = _workflow("_pr-test-detect-changes.yml")
        check = _workflow("_pr-test-check-changes.yml")
        for key in ("multimodal_gen_gpu", "diffusion_srt_only", "diffusion_srt_smoke"):
            self.assertIn(key, _call_outputs(detect))
            self.assertIn(key, detect["jobs"]["detect"]["outputs"])
            self.assertIn(key, _call_outputs(check))
            self.assertIn(key, check["jobs"]["run"]["outputs"])

        pr_test = _workflow("pr-test.yml")["jobs"]
        mm_caller = pr_test["call-multimodal-gen-tests"]
        self.assertIn("outputs.multimodal_gen_gpu == 'true'", mm_caller["if"])
        self.assertIn(
            "outputs.diffusion_srt_smoke",
            mm_caller["with"]["diffusion_srt_smoke"],
        )
        self.assertIn("diffusion-test-cpu", pr_test["pr-test-finish"]["needs"])

        mm_wf = _workflow("pr-test-multimodal-gen.yml")
        self.assertIn("diffusion_srt_smoke", mm_wf[True]["workflow_call"]["inputs"])
        for job_name in (
            "compute-diffusion-partitions",
            "multimodal-gen-test-1-gpu",
            "multimodal-gen-test-1-5090",
            "multimodal-gen-test-2-gpu",
            "multimodal-gen-test-4-gpu-b200",
            "diffusion-coverage-check",
        ):
            self.assertIn(
                "inputs.multimodal_gen_server == 'true'",
                mm_wf["jobs"][job_name]["if"],
            )


class TestDiffusionSmokeAndRetryWiring(unittest.TestCase):
    def test_partitioned_diffusion_suite_honors_caller_policy(self):
        pr_jobs = _workflow("pr-test.yml")["jobs"]
        caller = pr_jobs["call-multimodal-gen-tests"]["with"]["continue_on_error"]
        steps = _workflow("_diffusion-pr-test-stage.yml")["jobs"]["run"]["steps"]
        suite_step = next(step for step in steps if step.get("id") == "suite")
        policy = suite_step["env"]["DIFFUSION_CONTINUE_ON_ERROR"]

        for mode, inherited, label, expected in (
            ("normal PR", "false", None, "false"),
            ("scheduled or forced full run", "true", None, "true"),
            ("bypass-fail-fast", "false", "bypass-fail-fast", "true"),
            ("highest-priority", "false", "highest-priority", "true"),
        ):
            with self.subTest(mode=mode):
                inputs = {
                    "needs.check-changes.outputs.continue_on_error": inherited,
                    "contains(github.event.pull_request.labels.*.name, 'bypass-fail-fast')": label
                    == "bypass-fail-fast",
                    "contains(github.event.pull_request.labels.*.name, 'highest-priority')": label
                    == "highest-priority",
                }
                self.assertEqual(
                    _eval_gha_expr(
                        policy,
                        {
                            "inputs.partition_plan": '{"partition_count":2}',
                            "fromJson(inputs.caller_inputs).continue_on_error": _eval_gha_expr(
                                caller, inputs
                            ),
                        },
                    ),
                    expected,
                )

    def test_srt_smoke_probe_uses_runner_prefetch_and_independent_execution(self):
        mm_jobs = _workflow("pr-test-multimodal-gen.yml")["jobs"]
        unit_with = mm_jobs["multimodal-gen-unit-test"]["with"]
        self.assertNotIn("pytest", unit_with["pre_suite_commands"])
        self.assertEqual(unit_with["smoke_cases"], "${{ inputs.diffusion_srt_smoke }}")

        # Prefetch policy must pin the exact LLaDA-Image revision used by gpu_cases.py.
        tree = ast.parse(
            (ROOT / "python/sglang/multimodal_gen/test/server/gpu_cases.py").read_text(
                encoding="utf-8"
            )
        )
        llada_repo = None
        llada_rev = None
        for node in tree.body:
            if (
                isinstance(node, ast.Assign)
                and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id == "_LLADA_IMAGE_SERVER_ARGS"
                and isinstance(node.value, ast.Call)
            ):
                for kw in node.value.keywords:
                    if kw.arg == "model_path":
                        llada_repo = ast.literal_eval(kw.value)
                    elif kw.arg == "extras":
                        extras = ast.literal_eval(kw.value)
                        llada_rev = extras[extras.index("--revision") + 1]
        self.assertEqual(llada_repo, "inclusionAI/LLaDA-Image")
        self.assertTrue(llada_rev)
        policy = json.loads(
            (ROOT / "scripts/ci/utils/prefetch_policy.json").read_text(encoding="utf-8")
        )["repos"]
        self.assertEqual(policy[llada_repo]["revisions"], [llada_rev])

        stage = _workflow("_diffusion-pr-test-stage.yml")
        steps = stage["jobs"]["run"]["steps"]
        prefetch_step = next(s for s in steps if s.get("id") == "prefetch_scripts")
        self.assertNotIn("if", prefetch_step)
        trusted_health = next(
            s
            for s in steps
            if s.get("uses") == "./.ci-prefetch/.github/actions/check-pr-test-health"
        )
        trusted_maint = next(
            s
            for s in steps
            if s.get("uses") == "./.ci-prefetch/.github/actions/check-maintenance"
        )
        download_step = next(
            s for s in steps if s.get("name") == "Prefetch Hugging Face models"
        )
        self.assertLess(steps.index(trusted_health), steps.index(download_step))
        self.assertLess(steps.index(trusted_maint), steps.index(download_step))
        self.assertTrue(
            _eval_gha_expr(
                download_step["if"],
                {
                    "inputs.partition_plan": "",
                    "inputs.prefetch_suite_models": False,
                    "inputs.smoke_cases": "qwen_image_edit_ti2i",
                    "steps.prefetch_scripts.outcome": "success",
                },
            )
        )
        self.assertFalse(
            _eval_gha_expr(
                download_step["if"],
                {
                    "inputs.partition_plan": "",
                    "inputs.prefetch_suite_models": False,
                    "inputs.smoke_cases": "",
                    "steps.prefetch_scripts.outcome": "success",
                },
            )
        )

        # Every smoke case emitted by _pr-test-detect-changes.yml must exist in
        # ONE_GPU_CASES and map to the exact HF repo ID scanned from gpu_cases.py.
        detect_scope = next(
            s
            for s in _workflow("_pr-test-detect-changes.yml")["jobs"]["detect"]["steps"]
            if s.get("id") == "scope"
        )
        emitted_cases = re.findall(r'smoke\+=\("([^"]+)"\)', detect_scope["run"])
        self.assertTrue(emitted_cases)
        diffusion_dir = str(ROOT / "scripts/ci/utils/diffusion")
        if diffusion_dir not in sys.path:
            sys.path.insert(0, diffusion_dir)
        from compute_diffusion_partitions import item_repo_ids
        from diffusion_case_parser import (
            RUN_SUITE_REL_PATH,
            parse_testcase_configs,
            resolve_case_config_path,
        )

        case_cfg = resolve_case_config_path(ROOT, ROOT / RUN_SUITE_REL_PATH)
        one_gpu_cases = set(parse_testcase_configs(case_cfg)["ONE_GPU_CASES"])
        scanned_repos = item_repo_ids(ROOT, case_cfg, set())

        resolve_step = next(s for s in steps if s.get("id") == "smoke_models")
        self.assertIn(
            "steps.smoke_models.outputs.repo_ids", download_step["with"]["repo-ids"]
        )
        with tempfile.TemporaryDirectory() as tmp:
            out_file = Path(tmp) / "github_output"
            out_file.touch()
            subprocess.run(
                ["bash", "-e", "-c", resolve_step["run"]],
                env=dict(
                    os.environ,
                    GITHUB_OUTPUT=str(out_file),
                    SMOKE_CASES=" ".join(emitted_cases),
                ),
                check=True,
            )
            resolved_repos = (
                out_file.read_text(encoding="utf-8")
                .strip()
                .removeprefix("repo_ids=")
                .split()
            )
            self.assertEqual(len(resolved_repos), len(emitted_cases))
            for case_id, repo_id in zip(emitted_cases, resolved_repos, strict=True):
                self.assertIn(case_id, one_gpu_cases)
                self.assertIn(repo_id, scanned_repos[case_id])

            # Unknown smoke case IDs must fail fast before prefetch.
            bad = subprocess.run(
                ["bash", "-e", "-c", resolve_step["run"]],
                env=dict(
                    os.environ,
                    GITHUB_OUTPUT=str(out_file),
                    SMOKE_CASES="not_a_real_case",
                ),
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(bad.returncode, 0)

        # SRT smoke probe runs independently whether the unit suite passed or failed,
        # and stays skipped on install/pre-suite failure or cancellation.
        smoke_step = next(s for s in steps if s.get("name") == "Check SRT smoke cases")
        self.assertNotIn("continue-on-error", smoke_step)
        self.assertIn("SGLANG_DIFFUSION_ARTIFACT_DIR", smoke_step["env"])
        for label, env, expected in (
            (
                "suite_passed_runs_probe",
                {
                    "cancelled()": False,
                    "inputs.smoke_cases": "qwen_image_edit_ti2i",
                    "steps.suite.outcome": "success",
                },
                True,
            ),
            (
                "suite_failed_still_runs_probe",
                {
                    "cancelled()": False,
                    "inputs.smoke_cases": "llada_image_bf16_t2i qwen_image_edit_ti2i",
                    "steps.suite.outcome": "failure",
                },
                True,
            ),
            (
                "install_failed_skips_probe",
                {
                    "cancelled()": False,
                    "inputs.smoke_cases": "llada_image_bf16_t2i",
                    "steps.suite.outcome": "skipped",
                },
                False,
            ),
            (
                "empty_skips_probe",
                {
                    "cancelled()": False,
                    "inputs.smoke_cases": "",
                    "steps.suite.outcome": "success",
                },
                False,
            ),
            (
                "cancelled_skips_probe",
                {
                    "cancelled()": True,
                    "inputs.smoke_cases": "llada_image_bf16_t2i",
                    "steps.suite.outcome": "failure",
                },
                False,
            ),
        ):
            with self.subTest(case=label):
                self.assertEqual(bool(_eval_gha_expr(smoke_step["if"], env)), expected)

        # Execute the real Check SRT smoke cases step with a stub pytest_runner.
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            runner_dir = tmp_path / "python/sglang/multimodal_gen/test/runner"
            runner_dir.mkdir(parents=True)
            for pkg in (
                tmp_path / "python/sglang",
                tmp_path / "python/sglang/multimodal_gen",
                tmp_path / "python/sglang/multimodal_gen/test",
                runner_dir,
            ):
                (pkg / "__init__.py").write_text("", encoding="utf-8")
            record = tmp_path / "called.json"
            (runner_dir / "pytest_runner.py").write_text(
                "import json, os\n"
                "def run_pytest(files, junit_xml_path=None):\n"
                f"    with open({str(record)!r}, 'w') as f:\n"
                "        json.dump({'files': list(files), 'xml': junit_xml_path}, f)\n"
                "    passed = os.environ.get('STUB_PASSED', '').split()\n"
                "    results = {case: 'pass' for case in passed}\n"
                "    return int(os.environ.get('STUB_EXIT', '0')), list(results), results\n",
                encoding="utf-8",
            )
            runner_temp = tmp_path / "runner_temp"
            runner_temp.mkdir()
            base_env = dict(os.environ, RUNNER_TEMP=str(runner_temp))
            base_env.pop("PYTHONPATH", None)
            work_dir = tmp_path / smoke_step["working-directory"]
            smoke_cases = "llada_image_bf16_t2i qwen_image_edit_ti2i"
            subprocess.run(
                ["bash", "-e", "-c", smoke_step["run"]],
                cwd=work_dir,
                env=dict(base_env, SMOKE_CASES=smoke_cases, STUB_PASSED=smoke_cases),
                check=True,
            )
            called = json.loads(record.read_text(encoding="utf-8"))
            self.assertEqual(
                called["files"],
                [
                    "sglang/multimodal_gen/test/server/test_server_1_gpu.py"
                    "::TestDiffusionServerOneGpu::test_diffusion_generation"
                    "[llada_image_bf16_t2i]",
                    "sglang/multimodal_gen/test/server/test_server_1_gpu.py"
                    "::TestDiffusionServerOneGpu::test_diffusion_generation"
                    "[qwen_image_edit_ti2i]",
                ],
            )
            self.assertEqual(called["xml"], str(runner_temp / "junit_srt_smoke.xml"))
            # Deselected / missing case must still fail even when pytest exits 0.
            deselected = subprocess.run(
                ["bash", "-e", "-c", smoke_step["run"]],
                cwd=work_dir,
                env=dict(
                    base_env,
                    SMOKE_CASES=smoke_cases,
                    STUB_PASSED="llada_image_bf16_t2i",
                    STUB_EXIT="0",
                ),
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(deselected.returncode, 0)

    def test_amd_diffusion_docker_exec_steps_share_retry_dir(self):
        amd_jobs = _workflow("pr-test-amd.yml")["jobs"]
        checked_steps = 0
        for job_name in (
            "multimodal-gen-test-1-gpu-amd",
            "multimodal-gen-test-2-gpu-amd",
        ):
            for step in amd_jobs[job_name]["steps"]:
                run_cmd = step.get("run", "")
                if "multimodal_gen/test/run_suite.py" in run_cmd:
                    checked_steps += 1
                    self.assertIn(
                        "-e DIFFUSION_RETRY_DIR=/tmp",
                        run_cmd,
                        f"{job_name} / {step.get('name')} must share DIFFUSION_RETRY_DIR",
                    )
        # 1-GPU server + 1-GPU unit + 2-GPU server.
        self.assertEqual(checked_steps, 3)

    def test_early_failure_observers_are_independent_per_boundary(self):
        pr_test = _workflow("pr-test.yml")
        jobs = pr_test["jobs"]
        expected = {
            "cancel-on-base-a-failure": ["wait-for-base-a"],
            "cancel-on-base-a-cpu-failure": ["base-a-test-cpu"],
            "cancel-on-base-b-failure": ["wait-for-base-b"],
            "cancel-on-diffusion-cpu-failure": ["diffusion-test-cpu"],
        }
        actual_observers = {
            name: job for name, job in jobs.items() if name.startswith("cancel-on-")
        }
        self.assertEqual(set(actual_observers), set(expected))
        finish_needs = set(jobs["pr-test-finish"]["needs"])
        for name, expected_needs in expected.items():
            job = actual_observers[name]
            with self.subTest(observer=name):
                self.assertEqual(job["needs"], expected_needs)
                self.assertIn(
                    f"needs.{expected_needs[0]}.result == 'failure'", job["if"]
                )
                self.assertNotIn("base-b-test", job["needs"])
                self.assertNotIn(name, finish_needs)
                self.assertEqual(job["permissions"]["actions"], "write")
                checkout = next(
                    s for s in job["steps"] if s.get("uses") == "actions/checkout@v4"
                )
                self.assertEqual(checkout["with"]["ref"], "${{ github.sha }}")
                self.assertNotIn("allow-unsafe-pr-checkout", checkout["with"])
        self.assertEqual(pr_test["permissions"]["actions"], "read")

    def test_diffusion_h100_max_parallel_honors_max_concurrency_and_schedule(self):
        check = _workflow("_pr-test-check-changes.yml")
        self.assertIn("max_concurrency", _call_outputs(check))
        self.assertIn("max_concurrency", check["jobs"]["run"]["outputs"])

        pr_test_jobs = _workflow("pr-test.yml")["jobs"]
        self.assertEqual(
            pr_test_jobs["call-multimodal-gen-tests"]["with"]["max_concurrency"],
            "${{ needs.check-changes.outputs.max_concurrency == 'true' }}",
        )

        mm_wf = _workflow("pr-test-multimodal-gen.yml")
        self.assertIn("max_concurrency", mm_wf[True]["workflow_call"]["inputs"])
        expr = mm_wf["jobs"]["multimodal-gen-test-1-gpu"]["with"]["max_parallel"]
        for label, env, expected in (
            (
                "ordinary_pr",
                {
                    "inputs.max_concurrency": False,
                    "fromJson(needs.compute-diffusion-partitions.outputs.plan-1gpu).partition_count": 4,
                    "github.event_name": "pull_request_target",
                    "inputs.test_parallel_dispatch": "false",
                },
                2,
            ),
            (
                "max_concurrency_or_highest_priority_pr",
                {
                    "inputs.max_concurrency": True,
                    "fromJson(needs.compute-diffusion-partitions.outputs.plan-1gpu).partition_count": 4,
                    "github.event_name": "pull_request_target",
                    "inputs.test_parallel_dispatch": "false",
                },
                4,
            ),
            (
                "scheduled_run",
                {
                    "inputs.max_concurrency": False,
                    "fromJson(needs.compute-diffusion-partitions.outputs.plan-1gpu).partition_count": 4,
                    "github.event_name": "schedule",
                    "inputs.test_parallel_dispatch": "false",
                },
                1,
            ),
            (
                "scheduled_parallel_dispatch",
                {
                    "inputs.max_concurrency": False,
                    "fromJson(needs.compute-diffusion-partitions.outputs.plan-1gpu).partition_count": 4,
                    "github.event_name": "schedule",
                    "inputs.test_parallel_dispatch": "true",
                },
                2,
            ),
        ):
            with self.subTest(case=label):
                self.assertEqual(_eval_gha_expr(expr, env), expected)


if __name__ == "__main__":
    unittest.main()
