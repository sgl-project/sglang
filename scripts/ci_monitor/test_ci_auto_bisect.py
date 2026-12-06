"""Unit tests for ci_auto_bisect log parsing (no GitHub or Claude API calls).

python -m unittest discover -s scripts/ci_monitor -p 'test_ci_auto_bisect.py'
"""

import os
import sys
import types
import unittest
import unittest.mock

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
for _mod in ("anthropic", "requests"):
    try:
        __import__(_mod)
    except ImportError:
        sys.modules[_mod] = types.ModuleType(_mod)

import ci_auto_bisect as bisect  # noqa: E402

# Excerpt of XPU diffusion job 135735999144: 7 pytest attempts, 2 cases fail all.
FIXTURE = os.path.join(HERE, "fixtures", "xpu_diffusion_pytest_job.txt")
NODE = "test_server_1_gpu.py::TestDiffusionServerOneGpu::test_diffusion_generation[{}]"


def _read_fixture() -> str:
    with open(FIXTURE, encoding="utf-8") as f:
        return f.read()


class TestPytestSummary(unittest.TestCase):
    def test_xpu_diffusion_log_keeps_node_ids(self):
        summary = bisect.parse_test_summary(_read_fixture())
        self.assertEqual(
            [t["test_id"] for t in summary["failed_tests"]],
            [
                NODE.format("flux_2_klein_image_t2i"),
                NODE.format("flux_2_klein_base_image_t2i"),
            ],
        )
        self.assertEqual(
            {t["test_file"] for t in summary["failed_tests"]}, {"test_server_1_gpu.py"}
        )
        # Counts come from the final attempt, not attempt 1 (2 failed, 2 passed)
        self.assertEqual((summary["passed"], summary["total"]), (0, 2))

    def test_item_recovered_on_retry_is_not_reported(self):
        logs = "\n".join(
            [
                "Starting pytest attempt 1/7: initial pass for 2 assigned item(s)",
                "=========================== short test summary info ============================",
                "FAILED sglang/multimodal_gen/test/server/test_a.py::test_x[flaky]",
                "FAILED sglang/multimodal_gen/test/server/test_a.py::test_x[broken] - AssertionError: boom",
                "======= 2 failed, 3 passed in 10.00s =======",
                "Starting pytest attempt 2/7: retry failed items for 2 assigned item(s)",
                "=========================== short test summary info ============================",
                "FAILED sglang/multimodal_gen/test/server/test_a.py::test_x[broken] - AssertionError: boom",
                "======= 1 failed, 1 passed in 5.00s =======",
                "================================ Pytest Tail Summary ================================",
                "Starting pytest attempt 1/7: initial pass for 1 assigned item(s)",
                "======= 1 passed in 2.00s =======",
                "================================ Pytest Tail Summary ================================",
                "Starting pytest attempt 1/7: initial pass for 1 assigned item(s)",
                "=========================== short test summary info ============================",
                "ERROR sglang/multimodal_gen/test/unit/test_b.py::test_y",
                "======= 1 error in 1.00s =======",
                "================================ Pytest Tail Summary ================================",
            ]
        )
        summary = bisect.parse_test_summary(logs)
        self.assertEqual(
            [t["test_id"] for t in summary["failed_tests"]],
            ["test_a.py::test_x[broken]", "test_b.py::test_y"],
        )
        self.assertEqual((summary["passed"], summary["total"]), (2, 4))

    def test_unittest_summary_unchanged(self):
        logs = "\n".join(
            [
                "Test Summary: 3/4 passed",
                "✗ FAILED:",
                "  registered/core/test_foo.py (exit code 1)",
                "=" * 20,
            ]
        )
        summary = bisect.parse_test_summary(logs)
        self.assertEqual((summary["passed"], summary["total"]), (3, 4))
        self.assertEqual(summary["failed_tests"][0]["test_file"], "test_foo.py")
        self.assertNotIn("test_id", summary["failed_tests"][0])


class TestPytestErrorSignature(unittest.TestCase):
    def test_error_excerpt_is_per_case(self):
        logs = _read_fixture()
        base = bisect.extract_error_signature(
            logs, "test_server_1_gpu.py", NODE.format("flux_2_klein_base_image_t2i")
        )
        self.assertTrue(
            base.startswith(
                "_ TestDiffusionServerOneGpu.test_diffusion_generation[flux_2_klein_base_image_t2i] _"
            )
        )
        self.assertIn("AssertionError: Validation failed", base)
        self.assertNotIn("[flux_2_klein_image_t2i]", base)


class TestFailureTargetLabel(unittest.TestCase):
    def test_label_prefers_node_id(self):
        kwargs = dict(
            job_name="multimodal-gen-test-1-gpu-xpu",
            test_file="test_server_1_gpu.py",
            hardware="Intel XPU",
            current_streak=2,
            first_failure_sha="",
            last_failure_sha="",
            first_failure_date="",
            last_failure_date="",
            first_failure_job_url="",
            last_failure_job_url="",
            first_failure_job_id=None,
            last_failure_job_id=None,
        )
        self.assertEqual(
            bisect.FailureTarget(**kwargs).test_label, "test_server_1_gpu.py"
        )
        node = NODE.format("flux_2_klein_image_t2i")
        self.assertEqual(bisect.FailureTarget(test_id=node, **kwargs).test_label, node)


def _target(**overrides):
    kwargs = dict(
        job_name="extra-test-1-gpu-xpu",
        test_file="<job-level>",
        hardware="Intel XPU",
        current_streak=1,
        first_failure_sha="",
        last_failure_sha="",
        first_failure_date="",
        last_failure_date="",
        first_failure_job_url="",
        last_failure_job_url="",
        first_failure_job_id=None,
        last_failure_job_id=None,
    )
    kwargs.update(overrides)
    return bisect.FailureTarget(**kwargs)


# Excerpt of XPU job 145588562253 (run 47492585929): uv resolve hung, no test ran.
INSTALL_TIMEOUT_LOG = """\
2026-12-05T08:48:23.6793385Z Resolved 174 packages in 32m 30s
2026-12-05T08:53:23.6404560Z ##[error]The action 'Install Dependency' has timed out after 60 minutes.
"""


class TestInfraClassification(unittest.TestCase):
    def test_install_timeout_is_infra(self):
        target = _target(failed_steps=["Install Dependency"])
        cls, reason = bisect.classify_infra_failure(target, INSTALL_TIMEOUT_LOG)
        self.assertEqual(cls, "infra")
        self.assertIn("Install Dependency", reason)
        self.assertIn("60 minutes", reason)

    def test_failed_test_step_goes_to_claude(self):
        target = _target(failed_steps=["Run tests"])
        self.assertIsNone(bisect.classify_infra_failure(target, ""))

    def test_parsed_test_failure_is_never_infra(self):
        target = _target(test_file="test_x.py", failed_steps=["Install Dependency"])
        self.assertIsNone(bisect.classify_infra_failure(target, INSTALL_TIMEOUT_LOG))

    def test_runner_lost_is_hardware(self):
        log = "##[error]The runner has received a shutdown signal."
        cls, _ = bisect.classify_infra_failure(_target(), log)
        self.assertEqual(cls, "hardware_issue")


class TestAggregatorJobs(unittest.TestCase):
    def test_finish_jobs_are_skipped(self):
        for name in ("finish", "call-pr-test-extra / pr-test-extra-finish"):
            self.assertTrue(bisect._is_aggregator_job(name), name)
        for name in ("extra-test-1-gpu-xpu", "multimodal-gen-test-1-gpu-xpu"):
            self.assertFalse(bisect._is_aggregator_job(name), name)


class TestErrorIdentifiers(unittest.TestCase):
    def test_identifiers_for_pickaxe(self):
        # XPU job 144974043674: the culprit commit (#51922) adds is_lora_marlin.
        err = (
            "AttributeError: 'types.SimpleNamespace' object has no attribute "
            "'is_lora_marlin'\nImportError: cannot import name 'fused_topk' from x\n"
            "TypeError: f() got an unexpected keyword argument 'track_state'"
        )
        self.assertEqual(
            bisect.extract_error_identifiers(err),
            ["is_lora_marlin", "fused_topk", "track_state"],
        )

    def test_short_identifiers_are_ignored(self):
        self.assertEqual(bisect.extract_error_identifiers("has no attribute 'x'"), [])


class TestGitRange(unittest.TestCase):
    def test_git_runs_from_repo_root(self):
        result = bisect._git(["rev-parse", "--show-toplevel"])
        if result.returncode != 0:
            self.skipTest("not a git checkout")
        self.assertEqual(
            os.path.realpath(result.stdout.strip()), os.path.realpath(bisect.REPO_ROOT)
        )

    def test_range_starts_at_last_pass(self):
        with unittest.mock.patch.object(bisect, "resolve_sha", lambda sha: sha):
            self.assertEqual(bisect._range_specs("b", "c", "a"), ["a..c"])
            self.assertEqual(bisect._range_specs("b", "c"), ["b~1..c", "b..c"])


if __name__ == "__main__":
    unittest.main()
