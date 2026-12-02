"""Unit tests for query_job_status.py.

Pure-logic tests (no GitHub API), run by the AMD CI Job Monitor workflow
before it fetches the snapshot:

    python -m unittest discover -s scripts/ci/utils -p 'test_query_job_status.py'
"""

import os
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import query_job_status as qjs  # noqa: E402

SGLANG = "sgl-project/sglang"
MONO = "sgl-project/sgl-amd-mono"
MONO_PR_WORKFLOW = f"{MONO}:pr-test-amd.yml"


def _run(run_id, conclusion="success"):
    return {
        "id": run_id,
        "status": "completed",
        "conclusion": conclusion,
        "created_at": "2026-12-01T00:00:00Z",
        "head_branch": "main",
        "pull_requests": [],
    }


def _api_job(name, labels):
    return {
        "name": name,
        "status": "completed",
        "conclusion": "success",
        "created_at": "2026-12-01T00:00:00Z",
        "started_at": "2026-12-01T00:01:00Z",
        "completed_at": "2026-12-01T00:10:00Z",
        "runner_name": "runner-1",
        "labels": labels,
        "html_url": "",
    }


class TestSplitWorkflow(unittest.TestCase):
    def test_plain_file_uses_default_repo(self):
        self.assertEqual(
            qjs.split_workflow(SGLANG, "pr-test-amd.yml"),
            (SGLANG, "pr-test-amd.yml"),
        )

    def test_repo_prefix_overrides_default_repo(self):
        self.assertEqual(
            qjs.split_workflow(SGLANG, MONO_PR_WORKFLOW),
            (MONO, "pr-test-amd.yml"),
        )


class TestRunnerLabel(unittest.TestCase):
    def test_self_hosted_is_not_the_pool_label(self):
        job = {"labels": ["self-hosted", "sgl-amd-mono-mi355x"]}
        self.assertEqual(qjs._get_runner_label(job), "sgl-amd-mono-mi355x")

    def test_generic_labels_are_skipped_in_any_position(self):
        job = {"labels": ["self-hosted", "Linux", "X64", "sgl-amd-mono-mi355x"]}
        self.assertEqual(qjs._get_runner_label(job), "sgl-amd-mono-mi355x")

    def test_only_self_hosted_is_unknown(self):
        self.assertEqual(qjs._get_runner_label({"labels": ["self-hosted"]}), "unknown")

    def test_linux_mi_label_still_wins(self):
        job = {"labels": ["self-hosted", "X64", "linux-mi300-1gpu-sglang"]}
        self.assertEqual(qjs._get_runner_label(job), "linux-mi300-1gpu-sglang")


class TestCrossRepoSnapshot(unittest.TestCase):
    def _fetch(self):
        # Both repos have a pr-test-amd.yml, and run ids are only unique per repo.
        runs_by_repo = {
            SGLANG: [_run(1), _run(2, conclusion="action_required")],
            MONO: [_run(1)],
        }
        jobs_by_repo = {
            SGLANG: [_api_job("base-a-test", ["linux-mi300-1gpu-sglang"])],
            MONO: [_api_job("common", ["self-hosted", "sgl-amd-mono-mi355x"])],
        }
        with patch.object(
            qjs,
            "get_workflow_runs",
            side_effect=lambda repo, workflow, hours: runs_by_repo[repo],
        ), patch.object(
            qjs,
            "get_jobs_for_run",
            side_effect=lambda repo, run_id: jobs_by_repo[repo],
        ) as get_jobs:
            snapshot = qjs.fetch_all_jobs_snapshot(
                SGLANG, ["pr-test-amd.yml", MONO_PR_WORKFLOW], hours=24
            )
        return snapshot, get_jobs

    def test_jobs_are_read_from_each_workflow_repo(self):
        snapshot, _ = self._fetch()
        self.assertEqual(
            sorted((j["repo"], j["workflow"], j["job_name"]) for j in snapshot["jobs"]),
            [
                (MONO, MONO_PR_WORKFLOW, "common"),
                (SGLANG, "pr-test-amd.yml", "base-a-test"),
            ],
        )

    def test_run_awaiting_approval_costs_no_jobs_call(self):
        snapshot, get_jobs = self._fetch()
        self.assertEqual(
            sorted(call.args for call in get_jobs.call_args_list),
            [(MONO, 1), (SGLANG, 1)],
        )
        self.assertEqual(snapshot["fetch_metadata"]["total_runs_seen"], 3)
        self.assertEqual(snapshot["fetch_metadata"]["skipped_runs"], [])

    def test_failed_jobs_fetch_records_the_run_repo(self):
        def fail_for_mono(repo, run_id):
            if repo == MONO:
                raise Exception("gh api failed: HTTP 502")
            return []

        with patch.object(
            qjs,
            "get_workflow_runs",
            side_effect=lambda repo, workflow, hours: [_run(7)],
        ), patch.object(qjs, "get_jobs_for_run", side_effect=fail_for_mono):
            snapshot = qjs.fetch_all_jobs_snapshot(
                SGLANG, ["pr-test-amd.yml", MONO_PR_WORKFLOW], hours=24
            )
        lines = []
        qjs.append_fetch_metadata_notice(lines, snapshot["fetch_metadata"])
        self.assertIn(f"Missing run IDs: `{MONO}@7`.", "\n".join(lines))

    def test_per_job_report_ignores_same_named_workflow_in_other_repo(self):
        snapshot, _ = self._fetch()
        jobs = qjs.filter_jobs(snapshot["jobs"], "common", "pr-test-amd.yml")
        self.assertEqual(jobs, [])

    def test_fallback_link_points_at_the_job_repo(self):
        snapshot, _ = self._fetch()
        processed = qjs.process_results(snapshot["jobs"], SGLANG)["processed_jobs"]
        self.assertEqual(
            {p["repo"]: p["url"] for p in processed},
            {
                SGLANG: f"https://github.com/{SGLANG}/actions/runs/1",
                MONO: f"https://github.com/{MONO}/actions/runs/1",
            },
        )


if __name__ == "__main__":
    unittest.main()
