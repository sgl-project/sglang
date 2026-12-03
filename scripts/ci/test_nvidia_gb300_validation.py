"""Admission, source identity and complete-coverage contracts for the GB300 caller."""

import json
import subprocess
import sys
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/ci"))
from nvidia_gb300_validation import SUITE, validate

HEAD = "a" * 40
CALLER_PATH = ROOT / ".github/workflows/test-nvidia-gb300-native.yml"
STAGE_PATH = ROOT / ".github/workflows/_pr-test-stage.yml"


def valid_environment():
    return {
        "GITHUB_REPOSITORY": "sgl-project/sglang",
        "GITHUB_EVENT_NAME": "pull_request",
        "GITHUB_BASE_REF": "main",
        "EXPECTED_HEAD": HEAD,
        "LOGICAL_RUNNER": "4-gpu-gb300",
        "SUITE_NAME": SUITE,
        "SCHEDULED": "false",
        "SKIP_PREBUILT_RUST_EXT": "false",
        "EXTRA_PYTEST_PATH": "",
        "WARMUP_DEEP_GEMM_MODELS": "",
        "WARMUP_SERVER_MODELS": "",
        "RUN_TIMEOUT_MINUTES": "150",
        "TIMEOUT_PER_FILE": "7200",
        "JOB_TIMEOUT_MINUTES": "240",
        "RUST_ARTIFACT": "rust-ext-aarch64",
        "ROUTER_ARTIFACT": "sgl-router-aarch64",
        "CALLER_INPUTS": json.dumps(
            {"git_ref": HEAD, "run_all_tests": True, "runner_filter": "4-gpu-gb300"}
        ),
        "CHECK_CHANGES": json.dumps(
            {"main_package": "true", "sgl_kernel": "", "continue_on_error": "true"}
        ),
        "PARTITIONS": json.dumps(
            {SUITE: {"size": 2, "arr": [0, 1], "max_parallel": 2}}
        ),
    }


class TestValidationPolicy(unittest.TestCase):
    def test_rejects_unapproved_source_or_route(self):
        for name, value in {
            "GITHUB_REPOSITORY": "someone/sglang",
            "GITHUB_EVENT_NAME": "pull_request_target",
            "GITHUB_BASE_REF": "release",
            "EXPECTED_HEAD": "main",
            "LOGICAL_RUNNER": "8-gpu-b300",
            "SUITE_NAME": "nightly-test-4-gpu-gb300",
            "RUST_ARTIFACT": "rust-ext-x86_64",
            "ROUTER_ARTIFACT": "",
            "SCHEDULED": "true",
            "SKIP_PREBUILT_RUST_EXT": "true",
            "EXTRA_PYTEST_PATH": "test/manual",
            "WARMUP_DEEP_GEMM_MODELS": "Qwen/Qwen3-8B:4",
            "WARMUP_SERVER_MODELS": "Qwen/Qwen3-8B:4",
            "RUN_TIMEOUT_MINUTES": "30",
            "TIMEOUT_PER_FILE": "3600",
            "JOB_TIMEOUT_MINUTES": "360",
        }.items():
            with self.subTest(name=name):
                env = valid_environment()
                env[name] = value
                with self.assertRaises(ValueError):
                    validate(env, HEAD)
        with self.assertRaises(ValueError):
            validate(valid_environment(), "b" * 40)

    def test_rejects_caller_overrides_and_incomplete_execution(self):
        env = valid_environment()
        caller = json.loads(env["CALLER_INPUTS"])
        for change in (
            {"git_ref": "main"},
            {"run_all_tests": "true"},
            {"run_all_tests": False},
            {"runner_filter": "all"},
            {"skip_pr_test_health_check": True},
        ):
            with self.subTest(change=change):
                bad = dict(env, CALLER_INPUTS=json.dumps(dict(caller, **change)))
                with self.assertRaises(ValueError):
                    validate(bad, HEAD)
        for change in (
            {"main_package": "false"},
            {"sgl_kernel": "true"},
            {"continue_on_error": "false"},
        ):
            with self.subTest(change=change):
                changes = dict(json.loads(env["CHECK_CHANGES"]), **change)
                with self.assertRaises(ValueError):
                    validate(dict(env, CHECK_CHANGES=json.dumps(changes)), HEAD)
        for field in ("CALLER_INPUTS", "CHECK_CHANGES", "PARTITIONS"):
            for bad in ("[]", "null", "{broken"):
                with self.subTest(field=field, bad=bad), self.assertRaises(ValueError):
                    validate(dict(env, **{field: bad}), HEAD)

    def test_rejects_missing_duplicate_or_noninteger_partitions(self):
        for plan in (
            {"size": 2, "arr": [0], "max_parallel": 1},
            {"size": 2, "arr": [0, 0], "max_parallel": 1},
            {"size": 2, "arr": [1, 0], "max_parallel": 1},
            {"size": 2, "arr": [False, True], "max_parallel": 1},
            {"size": True, "arr": [0], "max_parallel": 1},
            {"size": 0, "arr": [], "max_parallel": 1},
            {"size": 2, "arr": [0, 1], "max_parallel": 0},
            {"size": 2, "arr": [0, 1], "max_parallel": 3},
            {"size": 2, "arr": [0, 1], "max_parallel": True},
            None,
        ):
            with self.subTest(plan=plan), self.assertRaises(ValueError):
                validate(
                    dict(valid_environment(), PARTITIONS=json.dumps({SUITE: plan})),
                    HEAD,
                )

    def test_actual_native_planner_output_is_accepted(self):
        # The native planner always emits base-a sanity metadata. Only the
        # explicitly declared GB300 stage dispatches GPU execution in this caller.
        result = subprocess.check_output(
            [
                sys.executable,
                str(ROOT / "scripts/ci/utils/compute_partitions.py"),
                "--pr-test-yml",
                str(CALLER_PATH),
                "--output-format",
                "json",
                "--full-parallel",
                "true",
            ],
            cwd=ROOT,
            text=True,
        )
        output = validate(dict(valid_environment(), PARTITIONS=result), HEAD)
        container = json.loads(output["container"])
        self.assertEqual(container["options"], "--user 1001")
        self.assertEqual(output["runs_on"], "nvoss-sg-l-gb300-4-a")
        self.assertTrue(container["image"].startswith("lmsysorg/sglang-ci@sha256:"))
        partitions = json.loads(result)
        partitions["nightly-test-4-gpu-gb300"] = partitions[SUITE]
        with self.assertRaises(ValueError):
            validate(dict(valid_environment(), PARTITIONS=json.dumps(partitions)), HEAD)


class TestValidationWorkflow(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # BaseLoader preserves the YAML 1.2 Actions key `on` as a string.
        cls.caller = yaml.load(CALLER_PATH.read_text(), Loader=yaml.BaseLoader)
        cls.stage = yaml.load(STAGE_PATH.read_text(), Loader=yaml.BaseLoader)

    def test_all_execution_depends_on_trusted_commit_approval(self):
        caller = self.caller
        self.assertEqual(set(caller["on"]), {"pull_request"})
        self.assertNotIn("labeled", caller["on"]["pull_request"]["types"])
        self.assertTrue(
            all(value == "read" for value in caller["permissions"].values())
        )
        jobs = caller["jobs"]
        self.assertEqual(
            jobs["call-gate"]["uses"],
            "sgl-project/sglang/.github/workflows/pr-gate.yml@ac972ab7b6f85c367d7f7d4a385846d1100d6ccc",
        )
        self.assertEqual(jobs["call-gate"]["with"]["approval-mode"], "commit")
        for name, job in jobs.items():
            self.assertNotIn("secrets", job)
            if name == "call-gate":
                continue
            with self.subTest(job=name):
                self.assertIn("call-gate", job["needs"])
                self.assertEqual(
                    job["if"], "needs.call-gate.outputs.opted-in == 'true'"
                )
                if "git_ref" in job["with"]:
                    self.assertEqual(
                        job["with"]["git_ref"],
                        "${{ github.event.pull_request.head.sha }}",
                    )
        native = [
            job
            for job in jobs.values()
            if job["uses"] == "./.github/workflows/_pr-test-stage.yml"
        ]
        self.assertEqual(len(native), 1)
        self.assertEqual(native[0]["with"]["self_name"], SUITE)
        self.assertIn(
            "github.event.pull_request.head.sha", native[0]["with"]["caller_inputs"]
        )
        self.assertEqual(
            jobs["check-changes"]["with"]["pr_test_yml"],
            ".github/workflows/test-nvidia-gb300-native.yml",
        )
        self.assertEqual(jobs["check-changes"]["with"]["run_all_tests"], "true")
        self.assertEqual(
            jobs["check-changes"]["with"]["force_continue_on_error"], "true"
        )

    def test_non_nvidia_callers_keep_host_execution(self):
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
        self.assertIn("inputs.nvidia_gb300 && 1 ||", run["strategy"]["max-parallel"])
        steps = {s.get("name"): s for s in run["steps"] if "name" in s}
        self.assertEqual(
            steps["Install dependencies"]["if"], "${{ !inputs.nvidia_gb300 }}"
        )
        self.assertEqual(
            steps["Cleanup venv"]["if"], "${{ always() && !inputs.nvidia_gb300 }}"
        )

    def test_gpu_pod_avoids_local_actions_and_shared_cache_prefetch(self):
        run = self.stage["jobs"]["run"]
        for step in run["steps"]:
            if step.get("uses", "").startswith("./"):
                with self.subTest(step=step["uses"]):
                    self.assertIn("!inputs.nvidia_gb300", step["if"])
        steps = {s.get("name"): s for s in run["steps"] if "name" in s}
        self.assertIn(
            "!inputs.nvidia_gb300", steps["Check out the prefetch scripts"]["if"]
        )
        for name in (
            "Download native ARM64 Rust extensions",
            "Download native ARM64 sgl-router",
        ):
            step = steps[name]
            self.assertEqual(step["uses"], "actions/download-artifact@v4")
            self.assertNotIn("run-id", step["with"])
            self.assertNotIn("continue-on-error", step)
        native = steps["Run test"]
        self.assertEqual(native["shell"], "bash")
        self.assertIn('source "$SGLANG_CI_ROOTLESS_WORK_ROOT/env.sh"', native["run"])
        self.assertIn("--auto-partition-size", native["run"])
        self.assertIn("--auto-partition-id", native["run"])
        self.assertIn("$CONTINUE_ON_ERROR_FLAG", native["run"])
        self.assertNotIn("continue-on-error", native)
        before = steps["Verify NVIDIA native suite environment"]
        after = steps["Observe NVIDIA model cache after the native suite"]
        self.assertIn("rootless_runtime_contract.py before-suite", before["run"])
        self.assertIn("rootless_runtime_contract.py cache-provenance", after["run"])
        self.assertIn("always()", after["if"])
        self.assertIn("steps.nvidia-install.outcome == 'success'", after["if"])
        names = [step.get("name") for step in run["steps"]]
        self.assertLess(names.index(before["name"]), names.index("Run test"))
        self.assertLess(names.index("Run test"), names.index(after["name"]))
        self.assertLess(
            names.index(after["name"]), names.index("Upload NVIDIA validation evidence")
        )
        self.assertEqual(
            steps["Cleanup NVIDIA private state"]["if"],
            "${{ always() && inputs.nvidia_gb300 }}",
        )


if __name__ == "__main__":
    unittest.main()
