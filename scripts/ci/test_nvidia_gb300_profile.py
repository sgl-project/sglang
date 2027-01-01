"""CPU checks for native GB300 admission, routing and failure reporting.

These orchestration checks run before SGLang is installed, so they deliberately
use the standard-library harness instead of importing its GPU test utilities.
"""

import copy
import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/ci"))
from nvidia_gb300_profile import SUITE, load_profile, validate

HEAD = "a" * 40


def valid_environment():
    return {
        "GITHUB_REPOSITORY": "sgl-project/sglang",
        "GITHUB_EVENT_NAME": "workflow_dispatch",
        "EXPECTED_HEAD": HEAD,
        "LOGICAL_RUNNER": "4-gpu-gb300",
        "SUITE_NAME": SUITE,
        "SCHEDULED": "false",
        "SKIP_PREBUILT_RUST_EXT": "false",
        "EXTRA_PYTEST_PATH": "",
        "WARMUP_DEEP_GEMM_MODELS": "",
        "WARMUP_SERVER_MODELS": "",
        "RUST_ARTIFACT": "rust-ext-aarch64",
        "ROUTER_ARTIFACT": "sgl-router-aarch64",
        "CALLER_INPUTS": json.dumps({"enable_nvidia_gb300": True}),
        "CHECK_CHANGES": json.dumps(
            {
                "main_package": "true",
                "sgl_kernel": "false",
                "continue_on_error": "false",
            }
        ),
        "PARTITIONS": json.dumps(
            {
                SUITE: {"size": 2, "arr": [0, 1], "max_parallel": 2},
                "base-b-test-1-gpu-small": {"size": 1, "arr": [0], "max_parallel": 1},
            }
        ),
    }


class TestNativeProfilePolicy(unittest.TestCase):
    def test_opted_in_branch_dispatch_keeps_full_plan_and_failfast_policy(self):
        for continue_on_error in ("false", "true"):
            with self.subTest(continue_on_error=continue_on_error):
                env = valid_environment()
                changes = json.loads(env["CHECK_CHANGES"])
                changes["continue_on_error"] = continue_on_error
                env["CHECK_CHANGES"] = json.dumps(changes)
                output = validate(env, HEAD)
                self.assertEqual(output["runs_on"], "nvoss-sg-l-gb300-4-a")
                self.assertEqual(output["max_parallel"], "1")
                self.assertEqual(
                    json.loads(output["container"])["options"], "--user 1001"
                )

    def test_pilot_requires_explicit_boolean_opt_in_on_each_manual_run(self):
        for caller in ({}, {"run_all_tests": True}):
            with (
                self.subTest(caller=caller),
                self.assertRaisesRegex(ValueError, "opt-in"),
            ):
                validate(
                    dict(valid_environment(), CALLER_INPUTS=json.dumps(caller)), HEAD
                )
        for value in (False, None, "true", "false", 1):
            with (
                self.subTest(value=value),
                self.assertRaisesRegex(ValueError, "opt-in"),
            ):
                validate(
                    dict(
                        valid_environment(),
                        CALLER_INPUTS=json.dumps({"enable_nvidia_gb300": value}),
                    ),
                    HEAD,
                )
        for event in (
            "pull_request_target",
            "pull_request",
            "workflow_call",
        ):
            with (
                self.subTest(event=event),
                self.assertRaisesRegex(ValueError, "dispatch"),
            ):
                validate(dict(valid_environment(), GITHUB_EVENT_NAME=event), HEAD)

    def test_scheduled_run_is_admitted_only_on_main(self):
        scheduled = dict(
            valid_environment(),
            GITHUB_EVENT_NAME="schedule",
            GITHUB_REF="refs/heads/main",
        )
        self.assertEqual(validate(scheduled, HEAD)["runs_on"], "nvoss-sg-l-gb300-4-a")
        for ref in ("refs/heads/feature", "refs/tags/v1", None):
            with (
                self.subTest(ref=ref),
                self.assertRaisesRegex(ValueError, "must test main"),
            ):
                env = dict(scheduled, GITHUB_REF=ref)
                if ref is None:
                    del env["GITHUB_REF"]
                validate(env, HEAD)
        with self.assertRaisesRegex(ValueError, "opt-in"):
            validate(dict(scheduled, CALLER_INPUTS="{}"), HEAD)

    def test_schedule_workflow_opts_in_without_secrets_or_pr_gating(self):
        workflow = yaml.load(
            (ROOT / ".github/workflows/nv-oss-ci-hub-gb300.yml").read_text(),
            Loader=yaml.BaseLoader,
        )
        self.assertEqual(set(workflow["on"]), {"schedule", "workflow_dispatch"})
        lane = workflow["jobs"]["nv-oss-ci-hub-gb300"]
        self.assertEqual(lane["uses"], "./.github/workflows/_pr-test-stage.yml")
        self.assertNotIn("secrets", lane)
        self.assertEqual(lane["with"]["self_name"], SUITE)
        self.assertEqual(lane["with"]["nvidia_gb300"], "true")
        self.assertIs(
            json.loads(lane["with"]["caller_inputs"])["enable_nvidia_gb300"], True
        )
        self.assertTrue(lane["name"].startswith("NV OSS CI Hub"))
        self.assertTrue(workflow["name"].startswith("NV OSS CI Hub"))
        self.assertIn("non-blocking", workflow["name"])

    def test_rejects_stale_source_and_unsupported_execution_context(self):
        for field, value in {
            "EXPECTED_HEAD": "main",
            "GITHUB_REPOSITORY": "someone/sglang",
            "GITHUB_EVENT_NAME": "pull_request",
            "LOGICAL_RUNNER": "2-gpu-gb300",
            "SUITE_NAME": "nightly-test-4-gpu-gb300",
            "SCHEDULED": "true",
            "SKIP_PREBUILT_RUST_EXT": "true",
            "RUST_ARTIFACT": "rust-ext-x86_64",
            "ROUTER_ARTIFACT": "",
            "EXTRA_PYTEST_PATH": "test/manual",
            "WARMUP_DEEP_GEMM_MODELS": "Qwen/Qwen3-8B:4",
            "WARMUP_SERVER_MODELS": "Qwen/Qwen3-8B:4",
        }.items():
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate(dict(valid_environment(), **{field: value}), HEAD)
        with self.assertRaisesRegex(ValueError, "admitted source"):
            validate(valid_environment(), "b" * 40)
        with self.assertRaises(ValueError):
            validate(dict(valid_environment(), GITHUB_EVENT_NAME="workflow_call"), HEAD)

    def test_caller_cannot_substitute_source_or_select_another_runner(self):
        for caller in (
            {"git_ref": "main"},
            {"git_ref": "b" * 40},
            {"git_ref": HEAD},
            {"runner_filter": "4-gpu-b200"},
        ):
            with self.subTest(caller=caller), self.assertRaises(ValueError):
                validate(
                    dict(
                        valid_environment(),
                        CALLER_INPUTS=json.dumps(
                            {"enable_nvidia_gb300": True, **caller}
                        ),
                    ),
                    HEAD,
                )
        for caller in (
            {"git_ref": ""},
            {"runner_filter": "all"},
            {"run_all_tests": True},
        ):
            with self.subTest(caller=caller):
                validate(
                    dict(
                        valid_environment(),
                        CALLER_INPUTS=json.dumps(
                            {"enable_nvidia_gb300": True, **caller}
                        ),
                    ),
                    HEAD,
                )
        with self.assertRaisesRegex(ValueError, "did not select CUDA"):
            validate(dict(valid_environment(), CHECK_CHANGES="{}"), HEAD)

    def test_rejects_bad_json_and_incomplete_partition_coverage(self):
        for field in ("CALLER_INPUTS", "CHECK_CHANGES", "PARTITIONS"):
            for value in ("null", "[]", "{broken"):
                with (
                    self.subTest(field=field, value=value),
                    self.assertRaises(ValueError),
                ):
                    validate(dict(valid_environment(), **{field: value}), HEAD)
        for plan in (
            None,
            {"size": 2, "arr": [0], "max_parallel": 1},
            {"size": 2, "arr": [0, 0], "max_parallel": 1},
            {"size": 2, "arr": [1, 0], "max_parallel": 1},
            {"size": 2, "arr": [False, True], "max_parallel": 1},
            {"size": True, "arr": [0], "max_parallel": 1},
            {"size": 0, "arr": [], "max_parallel": 1},
            {"size": 2, "arr": [0, 1], "max_parallel": 0},
            {"size": 2, "arr": [0, 1], "max_parallel": 3},
            {"size": 2, "arr": [0, 1], "max_parallel": True},
        ):
            with self.subTest(plan=plan), self.assertRaises(ValueError):
                validate(
                    dict(valid_environment(), PARTITIONS=json.dumps({SUITE: plan})),
                    HEAD,
                )
        with self.assertRaisesRegex(ValueError, "Missing GB300"):
            validate(dict(valid_environment(), PARTITIONS="{}"), HEAD)

    def test_profile_cannot_drop_image_pin_or_rootless_execution(self):
        for field, value in {
            "suite": "nightly-test-4-gpu-gb300",
            "image": "lmsysorg/sglang-ci:latest",
            "uid": 0,
            "max_parallel": 12,
            "runs_on": "pool\ncontainer=override",
        }.items():
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate(
                    valid_environment(), HEAD, dict(load_profile(), **{field: value})
                )

    def test_profile_resolution_does_not_change_default_runner_map(self):
        result = subprocess.check_output(
            [
                sys.executable,
                str(ROOT / "scripts/ci/runner_configs.py"),
                "--map",
                "b200-build",
            ],
            text=True,
            cwd=ROOT,
        )
        mapping = json.loads(result.strip().split("=", 1)[1])
        self.assertEqual(mapping["4-gpu-gb300"], "4-gpu-gb300")
        self.assertEqual(mapping["2-gpu-gb300"], "2-gpu-gb300")
        self.assertEqual(mapping["4-gpu-b200"], "b200-build")
        self.assertNotIn("nvidia-gb300", mapping)


class TestNativeWorkflowContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.caller = yaml.load(
            (ROOT / ".github/workflows/pr-test.yml").read_text(), Loader=yaml.BaseLoader
        )
        cls.stage = yaml.load(
            (ROOT / ".github/workflows/_pr-test-stage.yml").read_text(),
            Loader=yaml.BaseLoader,
        )

    def test_live_admission_recheck_rejects_stale_or_withdrawn_prs(self):
        steps = self.stage["jobs"]["nvidia-checks"]["steps"]
        script = next(
            step["with"]["script"]
            for step in steps
            if step.get("uses") == "actions/github-script@v8"
        )
        context = {
            "repo": {"owner": "sgl-project", "repo": "sglang"},
            "eventName": "pull_request_target",
            "payload": {"pull_request": {"number": 123, "head": {"sha": HEAD}}},
        }
        current = {
            "state": "open",
            "draft": False,
            "head": {"sha": HEAD},
            "base": {"ref": "main", "repo": {"full_name": "sgl-project/sglang"}},
            "labels": [{"name": "run-ci"}],
        }
        cases = [
            {"name": "admitted head", "context": context, "pr": current, "pass": True}
        ]
        for name, field, value in (
            ("stale head", "head", {"sha": "b" * 40}),
            ("draft restored", "draft", True),
            ("closed PR", "state", "closed"),
            ("label removed", "labels", []),
            (
                "base changed",
                "base",
                {"ref": "release", "repo": {"full_name": "sgl-project/sglang"}},
            ),
        ):
            cases.append(
                {
                    "name": name,
                    "context": context,
                    "pr": dict(current, **{field: value}),
                    "pass": False,
                }
            )
        for event, expected in (
            ("workflow_dispatch", True),
            ("schedule", True),
            ("pull_request", False),
        ):
            cases.append(
                {
                    "name": event,
                    "context": dict(context, eventName=event),
                    "pr": current,
                    "pass": expected,
                }
            )
        foreign = copy.deepcopy(context)
        foreign["repo"]["owner"] = "someone"
        cases.append(
            {
                "name": "foreign repository",
                "context": foreign,
                "pr": current,
                "pass": False,
            }
        )
        missing = copy.deepcopy(context)
        missing["payload"] = {}
        cases.append(
            {
                "name": "missing PR payload",
                "context": missing,
                "pr": current,
                "pass": False,
            }
        )
        # Execute the actual workflow body. Mock only the external GitHub API;
        # copying its predicate here would fail to catch admission regressions.
        harness = """
const fs = require('fs');
const input = JSON.parse(fs.readFileSync(0, 'utf8'));
const AsyncFunction = Object.getPrototypeOf(async function(){}).constructor;
(async () => {
  const result = [];
  for (const test of input.cases) {
    let calls = 0;
    const github = {rest: {pulls: {get: async () => {calls++; return {data: test.pr};}}}};
    try {
      await new AsyncFunction('context', 'github', input.script)(test.context, github);
      result.push({name: test.name, pass: true, calls});
    } catch (error) {
      result.push({name: test.name, pass: false, calls, error: error.message});
    }
  }
  process.stdout.write(JSON.stringify(result));
})().catch(error => {console.error(error); process.exit(1);});
"""
        output = subprocess.check_output(
            ["node", "-e", harness],
            input=json.dumps({"script": script, "cases": cases}),
            text=True,
        )
        results = json.loads(output)
        self.assertEqual(len(results), len(cases))
        for case, actual in zip(cases, results):
            with self.subTest(case=case["name"]):
                self.assertEqual(actual["pass"], case["pass"], actual)
        self.assertEqual(results[0]["calls"], 1)
        for event in ("workflow_dispatch", "schedule"):
            self.assertEqual(
                next(item for item in results if item["name"] == event)["calls"], 0
            )

    def test_additive_lane_requires_opt_in_native_gate_and_stage_dependencies(self):
        jobs = self.caller["jobs"]
        lane = jobs["base-c-test-nvidia-gb300"]
        opt_in = self.caller["on"]["workflow_dispatch"]["inputs"]["enable_nvidia_gb300"]
        self.assertEqual(opt_in["type"], "boolean")
        self.assertEqual(opt_in["default"], "false")
        self.assertNotIn(
            "enable_nvidia_gb300", self.caller["on"]["workflow_call"]["inputs"]
        )
        self.assertNotIn("vars.ENABLE_NVIDIA_GB300_CI", lane["if"])
        self.assertIn("github.repository == 'sgl-project/sglang'", lane["if"])
        # The pilot is manual-only. In particular, PRs and reusable release
        # callers must skip it before admission. Keep guards as AND conditions.
        condition = " ".join(lane["if"].split())
        for guard in (
            "github.event_name == 'workflow_dispatch'",
            "inputs.enable_nvidia_gb300 == true",
            "!inputs.git_ref",
        ):
            with self.subTest(guard=guard):
                self.assertIn(f"&& {guard} &&", condition)
        self.assertIn("needs.call-gate.outputs.opted-in != 'false'", lane["if"])
        self.assertIn("!failure() && !cancelled()", lane["if"])
        self.assertNotIn("secrets", lane)
        self.assertNotIn("continue-on-error", lane)
        self.assertEqual(jobs["call-gate"]["with"]["approval-mode"], "commit")
        for dependency in (
            "call-gate",
            "check-changes",
            "wait-for-base-a",
            "wait-for-base-b",
            "rust-ext-build-aarch64",
            "sgl-router-build-aarch64",
        ):
            self.assertIn(dependency, lane["needs"])
        self.assertEqual(lane["with"]["self_name"], SUITE)
        self.assertEqual(
            lane["with"]["partitions"], "${{ needs.check-changes.outputs.partitions }}"
        )
        self.assertEqual(lane["with"]["caller_inputs"], "${{ toJson(inputs) }}")
        self.assertEqual(lane["with"]["nvidia_gb300"], "true")
        # The upstream shared stage also supports filtered VLM lanes. The
        # NVIDIA pilot must keep the native suite fallback and every file.
        for field in ("gate", "suites", "test_group"):
            self.assertNotIn(field, lane["with"])
            self.assertEqual(
                self.stage["on"]["workflow_call"]["inputs"][field]["default"], ""
            )
        # Shared health checks use this exact caller name to isolate the pilot.
        self.assertEqual(lane["name"], "NVIDIA base-c-test-4-gpu-gb300")

    def test_pilot_has_a_separate_concurrency_group_from_ordinary_manual_runs(self):
        original = "pr-test-${{ github.event_name }}-${{ github.event.pull_request.number || github.ref_name || 'default' }}-${{ inputs.git_ref || 'all' }}"
        suffix = "${{ github.event_name == 'workflow_dispatch' && inputs.enable_nvidia_gb300 == true && '-nvidia-gb300-pilot' || '' }}"
        # Preserve every existing run group; only opted-in dispatches get a suffix.
        self.assertEqual(self.caller["concurrency"]["group"], original + suffix)

    def test_existing_host_lane_and_default_stage_remain_available(self):
        host = self.caller["jobs"]["base-c-test-aarch64"]
        self.assertNotIn("nvidia_gb300", host["with"])
        rows = host["strategy"]["matrix"]["include"]
        self.assertEqual(
            next(row for row in rows if row["runner_config"] == "4-gpu-gb300"),
            {
                "runner_config": "4-gpu-gb300",
                "run_timeout": "30",
                "timeout_per_file": "1800",
            },
        )
        self.assertEqual(
            self.stage["on"]["workflow_call"]["inputs"]["nvidia_gb300"]["default"],
            "false",
        )
        run = self.stage["jobs"]["run"]
        self.assertIn(
            "!inputs.nvidia_gb300 && needs.nvidia-checks.result == 'skipped'", run["if"]
        )
        self.assertIn(
            "fromJson(fromJson(inputs.check_changes).runs_on_map)[inputs.runner_config]",
            run["runs-on"],
        )
        self.assertIn("|| ''", run["container"])

    def test_skipped_nvidia_install_handles_absent_container_on_host_runners(self):
        # The runner evaluates step env before checking the step's if condition.
        steps = self.stage["jobs"]["run"]["steps"]
        install = next(step for step in steps if step.get("id") == "nvidia-install")
        self.assertEqual(
            install["env"]["SGLANG_CI_CONTAINER_IMAGE"],
            "${{ inputs.nvidia_gb300 && fromJson(needs.nvidia-checks.outputs.container || '{}').image || '' }}",
        )

    def test_pilot_is_nonblocking_but_required_jobs_and_test_errors_stay_visible(self):
        finish = self.caller["jobs"]["pr-test-finish"]
        pilot = "base-c-test-nvidia-gb300"
        self.assertNotIn(pilot, finish["needs"])
        for name, job in self.caller["jobs"].items():
            with self.subTest(job=name):
                self.assertNotIn(pilot, job.get("needs", []))
        self.assertEqual(finish["if"], "always()")
        checker = next(
            step
            for step in finish["steps"]
            if step.get("name") == "Check all dependent job statuses"
        )
        self.assertIn('.result == "failure" or .result == "cancelled"', checker["run"])
        self.assertIn("exit 1", checker["run"])
        run = self.stage["jobs"]["run"]
        test_step = next(
            step for step in run["steps"] if step.get("name") == "Run test"
        )
        self.assertNotIn("continue-on-error", test_step)
        self.assertIn(
            'run_suite.py --hw cuda --suite "$SUITES" "${only_files[@]}"',
            test_step["run"],
        )
        self.assertEqual(
            test_step["env"]["SUITES"],
            "${{ fromJson(inputs.partitions)[inputs.self_name].suites || inputs.self_name }}",
        )
        self.assertEqual(test_step["env"]["TEST_GROUP"], "${{ inputs.test_group }}")
        self.assertIn("--auto-partition-id", test_step["run"])
        self.assertIn("--auto-partition-size", test_step["run"])
        self.assertIn("$CONTINUE_ON_ERROR_FLAG", test_step["run"])

        # Execute the actual finish script with the dependency projection it
        # receives. A failed or unfinished pilot must not affect required jobs;
        # required host failures/cancellations must still fail the finish check.
        for host_result, succeeds in (
            ("success", True),
            ("skipped", True),
            ("failure", False),
            ("cancelled", False),
        ):
            for pilot_result in (
                "success",
                "failure",
                "cancelled",
                "skipped",
                "in_progress",
            ):
                with self.subTest(host_result=host_result, pilot_result=pilot_result):
                    results = {name: {"result": "success"} for name in finish["needs"]}
                    results["base-c-test-aarch64"] = {"result": host_result}
                    results[pilot] = {"result": pilot_result}
                    finished = subprocess.run(
                        ["bash", "-eo", "pipefail", "-c", checker["run"]],
                        env={
                            **os.environ,
                            "NEEDS_JSON": json.dumps(
                                {name: results[name] for name in finish["needs"]}
                            ),
                        },
                        text=True,
                        capture_output=True,
                    )
                    self.assertEqual(
                        finished.returncode == 0,
                        succeeds,
                        finished.stdout + finished.stderr,
                    )
                    self.assertNotIn(pilot, finished.stdout)

    def test_each_nvidia_shard_checks_health_before_artifacts_and_install(self):
        self.assertEqual(
            self.stage["env"]["NVIDIA_GB300_PILOT"],
            "${{ inputs.nvidia_gb300 && 'true' || 'false' }}",
        )
        # The CPU check alone cannot see failures occurring after it completed.
        steps = self.stage["jobs"]["run"]["steps"]
        health = next(
            step
            for step in steps
            if step.get("name") == "Check PR test health (NVIDIA)"
        )
        self.assertEqual(health["if"], "inputs.nvidia_gb300")
        self.assertEqual(health["uses"], "actions/github-script@v8")
        self.assertNotIn("continue-on-error", health)
        self.assertEqual(
            health["env"]["SKIP_PR_TEST_HEALTH_CHECK"],
            "${{ env.SKIP_PR_TEST_HEALTH_CHECK }}",
        )
        for name in (
            "Download native ARM64 Rust extensions",
            "Download native ARM64 sgl-router",
            "Install rootless NVIDIA dependencies",
            "Run test",
        ):
            later = next(step for step in steps if step.get("name") == name)
            self.assertLess(steps.index(health), steps.index(later))
        # Host runners run trusted health checks from .ci-prefetch before HF prefetch,
        # with a fallback to the repo-local action only if .ci-prefetch checkout failed.
        trusted_host = next(
            step
            for step in steps
            if step.get("uses") == "./.ci-prefetch/.github/actions/check-pr-test-health"
        )
        prefetch = next(
            step for step in steps if step.get("name") == "Prefetch Hugging Face models"
        )
        self.assertIn("!inputs.nvidia_gb300", trusted_host["if"])
        self.assertLess(steps.index(trusted_host), steps.index(prefetch))
        host_fallback = next(
            step
            for step in steps
            if step.get("uses") == "./.github/actions/check-pr-test-health"
        )
        self.assertIn("!inputs.nvidia_gb300", host_fallback["if"])

    def test_gpu_job_retains_artifact_identity_and_private_cache_cleanup(self):
        steps = self.stage["jobs"]["run"]["steps"]
        named = {step["name"]: step for step in steps if "name" in step}
        for step in steps:
            if step.get("uses", "").startswith("./"):
                self.assertIn("!inputs.nvidia_gb300", step["if"])
        for name in (
            "Download native ARM64 Rust extensions",
            "Download native ARM64 sgl-router",
        ):
            step = named[name]
            self.assertNotIn("continue-on-error", step)
            self.assertNotIn("run-id", step["with"])
        self.assertIn(
            "!inputs.nvidia_gb300", named["Prefetch Hugging Face models"]["if"]
        )
        before = named["Verify NVIDIA native suite environment"]
        self.assertIn("rootless_runtime_contract.py before-suite", before["run"])
        after = named["Observe NVIDIA model cache after the native suite"]
        self.assertIn("always()", after["if"])
        self.assertIn("rootless_runtime_contract.py cache-provenance", after["run"])
        cleanup = named["Cleanup NVIDIA private state"]
        self.assertIn("always()", cleanup["if"])
        self.assertIn("ci_cleanup_rootless.sh", cleanup["run"])
        self.assertLess(steps.index(before), steps.index(named["Run test"]))
        self.assertLess(steps.index(named["Run test"]), steps.index(after))
        self.assertLess(steps.index(after), steps.index(cleanup))


if __name__ == "__main__":
    unittest.main()
