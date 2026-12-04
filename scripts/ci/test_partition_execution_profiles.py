"""Execution profiles must not silently enlarge an existing suite's shards.

The planner runs on a bare CPU runner before installing SGLang. Keep these
orchestration tests independent of torch and the server test harness.
"""

import copy
import sys
import tempfile
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/ci/utils"))
from compute_partitions import (
    collect_tests,
    compute_partitions,
    discover_files,
    load_run_timeouts,
)

STAGE = "./.github/workflows/_pr-test-stage.yml"
SUITE = "base-c-test-4-gpu-gb300"


def load_workflow_timeouts(workflow):
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "workflow.yml"
        path.write_text(yaml.safe_dump(workflow, sort_keys=False))
        return load_run_timeouts(str(path))


def stage_job(timeout):
    return {
        "uses": STAGE,
        "with": {"self_name": SUITE, "run_timeout_minutes": str(timeout)},
    }


class TestPartitionExecutionProfiles(unittest.TestCase):
    def test_duplicate_execution_order_cannot_enlarge_shards(self):
        # Last-wins parsing makes the 30-minute host consume 150-minute shards
        # when the NVIDIA job is appended, even with its activation switch off.
        host = {
            "uses": STAGE,
            "strategy": {
                "matrix": {
                    "include": [{"runner_config": "4-gpu-gb300", "run_timeout": "30"}]
                }
            },
            "with": {
                "self_name": "base-c-test-${{ matrix.runner_config }}",
                "run_timeout_minutes": "${{ matrix.run_timeout }}",
            },
        }
        nvidia = dict(stage_job(150), **{"if": "false"})
        for jobs in (
            {"host": host, "nvidia": nvidia},
            {"nvidia": nvidia, "host": host},
        ):
            with self.subTest(order=list(jobs)):
                self.assertEqual(load_workflow_timeouts({"jobs": jobs}), {SUITE: 30})

    def test_unique_suites_keep_their_independent_budgets(self):
        other_suite = "base-c-test-4-gpu-h100"
        workflow = {
            "jobs": {
                "gb300": stage_job(30),
                "h100": {
                    "uses": STAGE,
                    "with": {
                        "self_name": other_suite,
                        "run_timeout_minutes": "45",
                    },
                },
            }
        }
        self.assertEqual(load_workflow_timeouts(workflow), {SUITE: 30, other_suite: 45})

    def test_nonpositive_budget_fails_before_planning(self):
        for timeout in (0, -1):
            with (
                self.subTest(timeout=timeout),
                self.assertRaisesRegex(
                    ValueError, "run_timeout_minutes must be positive"
                ),
            ):
                load_workflow_timeouts({"jobs": {"invalid": stage_job(timeout)}})

    def test_native_partition_plan_is_unchanged_by_additive_execution(self):
        native = yaml.safe_load((ROOT / ".github/workflows/pr-test.yml").read_text())
        original = copy.deepcopy(native)
        original["jobs"].pop("base-c-test-nvidia-gb300", None)
        additive = copy.deepcopy(original)
        additive["jobs"]["base-c-test-nvidia-gb300"] = native["jobs"].get(
            "base-c-test-nvidia-gb300", stage_job(150)
        )
        old_budgets = load_workflow_timeouts(original)
        new_budgets = load_workflow_timeouts(additive)
        self.assertEqual(old_budgets[SUITE], 30)
        self.assertEqual(new_budgets, old_budgets)
        tests = collect_tests(discover_files(str(ROOT)), sanity_check=False)
        self.assertTrue(any(test.effective_suite == SUITE for test in tests))
        for full_parallel in (False, True):
            with self.subTest(full_parallel=full_parallel):
                old_plan = compute_partitions(
                    tests, str(ROOT), old_budgets, full_parallel=full_parallel
                )
                new_plan = compute_partitions(
                    tests, str(ROOT), new_budgets, full_parallel=full_parallel
                )
                self.assertEqual(new_plan, old_plan)


if __name__ == "__main__":
    unittest.main()
