import importlib.util
import json
import os
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml

from sglang.test.ci.ci_register import (
    HWBackend,
    collect_tests,
    filter_tests,
    load_live_est,
    register_cpu_ci,
    registered_test_files,
)
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

REPO_ROOT = Path(__file__).resolve().parents[4]


def load_script(*, name, path):
    spec = importlib.util.spec_from_file_location(name=name, location=REPO_ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


MODEL = load_script(
    name="amd_partition_model", path="scripts/ci/amd/build_partition_model.py"
)
AMD_SUITES = load_script(name="amd_suites", path="scripts/ci/amd_suites.py")
RUNNER = MODEL.runner_name("mi300")


def timing_log(*lines):
    return "\n".join(
        [
            "2026-11-13T07:46:20Z ========== TIMINGS BEGIN ==========",
            *lines,
            "2026-11-13T07:46:21Z ========== TIMINGS END ==========",
        ]
    )


def timing_line(*, filename, elapsed, passed=True):
    return "2026-11-13T07:46:20Z " + json.dumps(
        {"file": filename, "passed": passed, "elapsed": elapsed}
    )


class TestAmdPartitionModel(CustomTestCase):
    def test_checked_in_models_key_a_suite_an_amd_job_runs(self):
        # run_suite.py silently falls back to est_time when the key does not match.
        models = sorted(MODEL.MODEL_DIR.glob("partition-model-*-*.json"))
        self.assertTrue(models)
        workflow = yaml.safe_load(
            (REPO_ROOT / ".github/workflows/pr-test-amd.yml").read_text()
        )
        steps = workflow["jobs"][MODEL.SUITE]["steps"]
        command = next(step["run"] for step in steps if step.get("name") == "Run test")
        self.assertIn(f"run_suite.py --hw amd --suite {MODEL.SUITE} ", command)
        self.assertIn(
            "--partition-model-file /sglang-checkout/scripts/ci/amd/partition-model-"
            "${{ inputs.runner_arch || 'mi300' }}-${{ matrix.rocm_version }}.json",
            command,
        )
        self.assertIn(MODEL.SUITE, AMD_SUITES.load_suites())
        for path in models:
            with self.subTest(model=path.name):
                model = json.loads(path.read_text())
                self.assertEqual(list(model["est"]), [MODEL.SUITE])
                # The workflow picks the file by runner_arch and rocm_version, so the name must match the metadata.
                rocm_version = model["metadata"]["rocm_version"]
                runner_arch = path.stem.removeprefix("partition-model-").removesuffix(
                    f"-{rocm_version}"
                )
                self.assertEqual(
                    path.name, f"partition-model-{runner_arch}-{rocm_version}.json"
                )
                self.assertEqual(
                    model["metadata"]["runner"], MODEL.runner_name(runner_arch)
                )
                # A key naming an existing file by another path falls back to est_time;
                # keys of deleted tests are harmless.
                live_est = load_live_est(
                    partition_model_file=str(path),
                    suites=[MODEL.SUITE],
                    repo_root=str(REPO_ROOT),
                )
                self.assertIsNotNone(live_est)
                registered = set(registered_test_files(str(REPO_ROOT)))
                self.assertFalse(
                    {f for f in live_est if os.path.isfile(f)} - registered
                )
                suite_tests, _ = filter_tests(
                    collect_tests(
                        sorted(live_est.keys() & registered), sanity_check=False
                    ),
                    HWBackend.AMD,
                    [MODEL.SUITE],
                )
                self.assertTrue(suite_tests)
                self.assertEqual(len(live_est), len(model["est"][MODEL.SUITE]))

    def test_timings_ignore_failed_tests_and_unrelated_output(self):
        """Only passed records inside a closed TIMINGS block count; an abandoned or cut-off block contributes nothing."""
        root = "/sglang-checkout/test/registered/"
        log = "\n".join(
            [
                "not a metric",
                timing_line(filename=root + "outside.py", elapsed=999),
                "2026-11-13T07:46:22Z ========== TIMINGS BEGIN ==========",
                timing_line(filename=root + "unterminated.py", elapsed=99),
                timing_line(filename=root + "unterminated_bad.py", elapsed=-1),
                timing_log(
                    timing_line(filename=root + "failed.py", elapsed=12, passed=False),
                    timing_line(filename=root + "example.py", elapsed=8),
                ),
                "2026-11-13T07:46:23Z ========== TIMINGS BEGIN ==========",
                timing_line(filename=root + "cut_off_at_eof.py", elapsed=7),
                timing_line(filename="/tmp/cut_off_bad.py", elapsed=7),
            ]
        )
        self.assertEqual(
            MODEL.parse_test_timings(log), {"test/registered/example.py": 8}
        )

    def test_keys_use_the_canonical_path_run_suite_looks_up(self):
        """Equivalent spellings of a test path produce the one key run_suite.py looks up."""
        log = timing_log(
            timing_line(
                filename="/sglang-checkout/test/registered/./core//example.py",
                elapsed=3,
            )
        )
        self.assertEqual(
            MODEL.parse_test_timings(log), {"test/registered/core/example.py": 3}
        )

    def test_invalid_values_and_paths_cannot_poison_estimates(self):
        filename = "/sglang-checkout/test/registered/example.py"
        # A record that mentions a delimiter is still a record, not the end of the block.
        for elapsed in [True, "30", -1, float("nan"), "TIMINGS END"]:
            with self.subTest(elapsed=elapsed), self.assertRaises(ValueError):
                MODEL.parse_test_timings(
                    timing_log(timing_line(filename=filename, elapsed=elapsed))
                )
        for filename in [
            "/tmp/test.py",
            "test/registered/../../secret.py",
            "test/registered/.",
        ]:
            with self.subTest(filename=filename), self.assertRaises(ValueError):
                MODEL.parse_test_timings(
                    timing_log(timing_line(filename=filename, elapsed=4))
                )

    def test_median_model_is_suite_scoped_and_preserves_sparse_samples(self):
        result = MODEL.build_model(
            traces=[
                {"test/registered/a.py": 10, "test/registered/b.py": 8},
                {"test/registered/a.py": 12},
                {"test/registered/a.py": 100},
            ],
            source_runs=[1, 2, 3],
            runner_arch="mi300",
            rocm_version="rocm10",
        )
        self.assertEqual(
            result["est"],
            {MODEL.SUITE: {"test/registered/a.py": 12, "test/registered/b.py": 8}},
        )
        self.assertEqual(
            result["metadata"]["samples"],
            {"test/registered/a.py": 3, "test/registered/b.py": 1},
        )
        self.assertEqual(result["metadata"]["source_runs"], [1, 2, 3])
        for traces, runs in [([], []), ([{}], [1]), ([{"a": 1}], [])]:
            with self.subTest(traces=traces), self.assertRaises(ValueError):
                MODEL.build_model(
                    traces=traces,
                    source_runs=runs,
                    runner_arch="mi300",
                    rocm_version="rocm10",
                )
        with self.assertRaises(ValueError):
            MODEL.build_model(
                traces=[{"test/registered/a.py": 1}] * 2,
                source_runs=[1, 1],
                runner_arch="mi300",
                rocm_version="rocm10",
            )

    def test_incomplete_or_failed_shards_are_rejected(self):
        for jobs in [
            [],
            [
                {
                    "id": 1,
                    "name": f"{MODEL.SUITE} (rocm10, {RUNNER}, 0)",
                    "conclusion": "failure",
                }
            ],
        ]:
            with (
                self.subTest(jobs=jobs),
                patch.object(MODEL, "github_api", return_value={"jobs": jobs}),
            ):
                with self.assertRaises(ValueError):
                    MODEL.collect_run_timings(
                        run_id=1,
                        runner_arch="mi300",
                        rocm_version="rocm10",
                        expected_shards=1,
                    )

    def test_other_rocm_versions_and_runners_do_not_mix_into_the_model(self):
        jobs = [
            {
                "id": 1,
                "name": f"{MODEL.SUITE} (rocm10, {RUNNER}, 0)",
                "conclusion": "success",
            },
            {
                "id": 2,
                "name": f"{MODEL.SUITE} (rocm720, {RUNNER}, 0)",
                "conclusion": "success",
            },
            {
                "id": 3,
                "name": f"{MODEL.SUITE} (rocm10, linux-mi325-1gpu-sglang, 0)",
                "conclusion": "success",
            },
        ]
        responses = [
            {"jobs": jobs},
            timing_log(timing_line(filename="test/registered/example.py", elapsed=42)),
        ]
        with patch.object(MODEL, "github_api", side_effect=responses):
            result = MODEL.collect_run_timings(
                run_id=1, runner_arch="mi300", rocm_version="rocm10", expected_shards=1
            )
        self.assertEqual(result, {"test/registered/example.py": 42})

    def test_runs_from_before_the_suite_rename_are_collected(self):
        jobs = [
            {
                "id": 1,
                "name": f"stage-b-test-1-gpu-small-amd (rocm10, {RUNNER}, 0)",
                "conclusion": "success",
            }
        ]
        responses = [
            {"jobs": jobs},
            timing_log(timing_line(filename="test/registered/example.py", elapsed=42)),
        ]
        with patch.object(MODEL, "github_api", side_effect=responses):
            result = MODEL.collect_run_timings(
                run_id=1, runner_arch="mi300", rocm_version="rocm10", expected_shards=1
            )
        self.assertEqual(result, {"test/registered/example.py": 42})

    def test_duplicate_files_across_shards_are_rejected(self):
        jobs = [
            {
                "id": part,
                "name": f"{MODEL.SUITE} (rocm10, {RUNNER}, {part})",
                "conclusion": "success",
            }
            for part in range(2)
        ]
        record = timing_log(
            timing_line(filename="test/registered/example.py", elapsed=4)
        )
        with patch.object(
            MODEL, "github_api", side_effect=[{"jobs": jobs}, record, record]
        ):
            with self.assertRaises(ValueError):
                MODEL.collect_run_timings(
                    run_id=1,
                    runner_arch="mi300",
                    rocm_version="rocm10",
                    expected_shards=2,
                )


if __name__ == "__main__":
    unittest.main()
