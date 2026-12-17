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

    def test_install_error_without_timeout_goes_to_claude(self):
        # A broken pin in pyproject_xpu.toml fails the same step, but is the PR's fault
        log = "error: No solution found when resolving dependencies:\n##[error]Process completed with exit code 1."
        target = _target(failed_steps=["Install Dependency"])
        self.assertIsNone(bisect.classify_infra_failure(target, log))

    def test_install_network_error_is_infra(self):
        log = "error: Failed to fetch: `https://x/simple/torch/`\n  Caused by: Connection reset by peer"
        cls, reason = bisect.classify_infra_failure(
            _target(failed_steps=["Install Dependency"]), log
        )
        self.assertEqual(cls, "infra")
        self.assertIn("Connection reset by peer", reason)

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


class TestPickaxeCulprit(unittest.TestCase):
    # XPU job 154328679878: only 67f95eeeb5 (#56577) adds register_kernel, but
    # Claude named the newest commit in range, 0353a669 (#53199).
    PICKAXE = {
        "register_kernel": [
            "67f95eeeb5 [Perf] [NVIDIA] mhc: Add SM103a TMA HC-mix and Sinkhorn "
            "decode kernel (#56577)"
        ]
    }

    def _parsed(self, **overrides):
        parsed = {
            "classification": "code_regression",
            "confidence": "medium",
            "suspected_commit": "0353a669",
            "suspected_pr": 53199,
            "evidence_summary": "NameError at import.",
        }
        parsed.update(overrides)
        return parsed

    def test_unique_pickaxe_commit_overrides_claude(self):
        out = bisect.apply_pickaxe_culprit(self._parsed(), self.PICKAXE)
        self.assertEqual(out["suspected_commit"], "67f95eeeb5")
        self.assertEqual(out["suspected_pr"], 56577)
        self.assertEqual(out["confidence"], "high")
        self.assertIn("Claude suspected 0353a669", out["evidence_summary"])
        self.assertNotIn("0353a669", out["recommended_fix"])
        self.assertIn("67f95eeeb5 (#56577)", out["recommended_fix"])

    def test_agreeing_verdict_is_kept(self):
        out = bisect.apply_pickaxe_culprit(
            self._parsed(suspected_commit="67f95ee", suspected_pr=56577), self.PICKAXE
        )
        self.assertEqual(out["suspected_commit"], "67f95ee")
        self.assertEqual(out["evidence_summary"], "NameError at import.")
        self.assertEqual(out["confidence"], "high")

    def test_ambiguous_pickaxe_leaves_claude_verdict(self):
        pickaxe = {"x_name": ["aaaa111 one (#1)", "bbbb222 two (#2)"]}
        parsed = self._parsed()
        self.assertEqual(bisect.apply_pickaxe_culprit(parsed, pickaxe), parsed)

    def test_non_regression_verdict_is_kept(self):
        parsed = self._parsed(classification="flaky_test", suspected_commit=None)
        self.assertEqual(bisect.apply_pickaxe_culprit(parsed, self.PICKAXE), parsed)

    def test_pickaxe_range_ends_at_first_failure(self):
        with (
            unittest.mock.patch.object(bisect, "resolve_sha", side_effect=lambda s: s),
            unittest.mock.patch.object(bisect, "_git") as git,
        ):
            git.return_value = unittest.mock.Mock(returncode=0, stdout="")
            bisect.get_pickaxe_commits("first", "last", ["some_name"], "pass")
            bisect.get_pickaxe_commits("first", "last", ["some_name"])
        specs = [c.args[0][-1] for c in git.call_args_list]
        self.assertEqual(specs, ["pass..first", "first~1..first"])

    def test_same_commit_under_two_identifiers_is_unique(self):
        line = "cccc333 change (#3)"
        self.assertEqual(
            bisect.pickaxe_culprit({"name_a": [line], "name_b": [line]}),
            ("cccc333", 3),
        )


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

    def test_pickaxe_falls_back_to_next_range_spec(self):
        calls = []

        def fake_git(args, timeout=30):
            calls.append(args)
            if args[-1] == "b~1..b":
                return unittest.mock.Mock(returncode=128, stdout="")
            return unittest.mock.Mock(returncode=0, stdout="deadbeef fix\n")

        with (
            unittest.mock.patch.object(bisect, "resolve_sha", lambda sha: sha),
            unittest.mock.patch.object(bisect, "_git", side_effect=fake_git),
        ):
            hits = bisect.get_pickaxe_commits("b", "c", ["is_lora_marlin"])

        self.assertEqual(hits, {"is_lora_marlin": ["deadbeef fix"]})
        self.assertEqual([c[-1] for c in calls], ["b~1..b", "b..b"])


LORA_ERR = (
    "2026-12-04T11:12:01.1Z Traceback (most recent call last):\n"
    '2026-12-04T11:12:01.2Z   File "/sglang-checkout/python/x.py", line {line}\n'
    "2026-12-04T11:12:01.3Z AttributeError: 'types.SimpleNamespace' object has no "
    "attribute 'is_lora_marlin' at 0x{addr}\n"
)


class TestVerdictMemory(unittest.TestCase):
    def test_fingerprint_ignores_run_noise(self):
        a = bisect.error_fingerprint(LORA_ERR.format(line=120, addr="7f3a"))
        b = bisect.error_fingerprint(LORA_ERR.format(line=133, addr="55c1"))
        self.assertTrue(a)
        self.assertEqual(a, b)

    def test_new_error_gets_new_key(self):
        target = _target(test_file="test_xpu_fp8_online_moe.py")
        same = bisect.failure_key(target, LORA_ERR.format(line=1, addr="1"))
        other = bisect.failure_key(
            target, "TypeError: f() got an unexpected keyword argument 'track_state'"
        )
        self.assertNotEqual(same, other)
        self.assertTrue(
            same.startswith("extra-test-1-gpu-xpu|test_xpu_fp8_online_moe.py|")
        )

    def test_fingerprint_keeps_failing_unittest_method(self):
        err = "FAIL: test_{} (test_foo.TestFoo.test_{})\nTraceback:\nAssertionError"
        a = bisect.error_fingerprint(err.format("a", "a"))
        b = bisect.error_fingerprint(err.format("b", "b"))
        self.assertTrue(a)
        self.assertNotEqual(a, b)

    def test_fingerprint_keeps_failing_frame(self):
        err = 'Traceback:\n  File "/x/test_foo.py", line 9, in test_{}\nAssertionError'
        self.assertNotEqual(
            bisect.error_fingerprint(err.format("a")),
            bisect.error_fingerprint(err.format("b")),
        )

    def test_bare_assertion_is_not_fingerprinted(self):
        self.assertEqual(bisect.error_fingerprint("Traceback:\nAssertionError"), "")

    def test_record_from_before_visible_pass_is_not_reused(self):
        record = {"first_failure_sha": "old0fail"}
        new_streak = _target(last_pass_sha="pass0000", first_failure_sha="new0fail")
        self.assertFalse(bisect.same_streak(record, new_streak))
        same = _target(last_pass_sha="pass0000", first_failure_sha="old0fail")
        self.assertTrue(bisect.same_streak(record, same))
        # Pass left the window: nothing to check against
        self.assertTrue(bisect.same_streak(record, _target(first_failure_sha="x")))

    def test_memory_comes_from_same_workflow(self):
        outputs = [
            {"workflow_file": "pr-test.yml", "memory": {"nv": {}}},
            {"results": []},  # artifact from before this change
            {"workflow_file": "pr-test-xpu.yml", "memory": {"xpu": {}}},
        ]
        self.assertEqual(bisect.select_memory(outputs, "pr-test-xpu.yml"), {"xpu": {}})
        self.assertEqual(bisect.select_memory(outputs, "pr-test.yml"), {"nv": {}})
        self.assertEqual(bisect.select_memory(outputs[1:2], "pr-test.yml"), {})

    def test_only_confident_culprits_are_reused(self):
        base = {"classification": "code_regression", "suspected_commit": "cb1e1023d7"}
        self.assertTrue(bisect.is_reusable({**base, "confidence": "high"}))
        self.assertFalse(bisect.is_reusable({**base, "confidence": "low"}))
        self.assertFalse(
            bisect.is_reusable({**base, "confidence": "high", "suspected_commit": None})
        )
        self.assertFalse(
            bisect.is_reusable(
                {**base, "confidence": "high", "classification": "flaky_test"}
            )
        )

    def test_carried_record_keeps_original_range(self):
        target = _target(
            last_pass_sha="", first_failure_sha="later", first_failure_date="d2"
        )
        result = bisect.BisectionResult(
            target=target,
            classification="code_regression",
            confidence="high",
            suspected_commit="cb1e1023d7",
        )
        prev = {
            "last_pass_sha": "abc123",
            "first_failure_sha": "def456",
            "first_seen": "d1",
        }
        record = bisect.memory_record(result, prev)
        self.assertEqual(
            (
                record["last_pass_sha"],
                record["first_failure_sha"],
                record["first_seen"],
            ),
            ("abc123", "def456", "d1"),
        )

    def _run(self, targets, memory_loader):
        patches = [
            unittest.mock.patch.object(bisect, "load_bisect_skill", lambda: ""),
            unittest.mock.patch.object(
                bisect, "analyze_scheduled_failures", lambda *a: (targets, {})
            ),
            unittest.mock.patch.object(bisect, "load_previous_memory", memory_loader),
            unittest.mock.patch.object(
                bisect,
                "gather_bisection_context",
                lambda t, *a: bisect.BisectionContext(target=t),
            ),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        return bisect.run_bisection_analysis("t", "k", max_failures=1, dry_run=True)

    def test_failure_past_limit_keeps_its_record(self):
        first = _target(test_file="test_a.py")
        second = _target(test_file="test_b.py", first_failure_sha="f1")
        key = "extra-test-1-gpu-xpu|test_b.py|abc"
        output = self._run(
            [first, second], lambda *a: {key: {"first_failure_sha": "f1"}}
        )
        self.assertEqual(len(output["results"]), 1)
        self.assertIn(key, output["memory"])

    def test_job_level_failure_does_not_keep_stale_record_across_pass(self):
        job_fail = _target(last_pass_sha="pass0000", first_failure_sha="new0fail")
        key = "extra-test-1-gpu-xpu|test_b.py|abc"
        output = self._run(
            [job_fail], lambda *a: {key: {"first_failure_sha": "old0fail"}}
        )
        self.assertNotIn(key, output["memory"])

    def test_job_level_failure_past_limit_keeps_same_streak_record(self):
        first = _target(test_file="test_a.py")
        second = _target(
            job_name="other-job", last_pass_sha="pass0000", first_failure_sha="f1"
        )
        key = "other-job|test_b.py|abc"
        output = self._run(
            [first, second], lambda *a: {key: {"first_failure_sha": "f1"}}
        )
        self.assertEqual(len(output["results"]), 1)
        self.assertIn(key, output["memory"])

    def test_memory_lookup_failure_is_not_fatal(self):
        def boom(*a):
            raise RuntimeError("timed out listing artifacts")

        output = self._run([_target(test_file="test_a.py")], boom)
        self.assertEqual(len(output["results"]), 1)

    def test_xpu_looks_back_further(self):
        self.assertGreater(
            bisect.SCHEDULED_RUN_LIMITS["pr-test-xpu.yml"], bisect.SCHEDULED_RUN_LIMIT
        )


if __name__ == "__main__":
    unittest.main()
