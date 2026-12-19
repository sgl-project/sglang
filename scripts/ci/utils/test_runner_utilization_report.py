"""Unit tests for runner_utilization_report.classify_job.

Pure-logic tests (no GitHub API, stdlib only) so they run in the
runner-utilization workflow without installing dependencies:

    python -m unittest discover -s scripts/ci/utils -p 'test_runner_utilization_report.py'

Regression guard for the queue-time underestimation bug: jobs still
waiting in the runner queue (or still running) used to be dropped because
the old code required a runner_name and a completed_at, so multi-hour
8-gpu waits never showed up in max/avg queue time.
"""

import io
import os
import subprocess
import sys
import unittest
from contextlib import redirect_stdout
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import runner_utilization_report as rur  # noqa: E402

NOW = datetime(2026, 5, 27, 21, 50, 56, tzinfo=timezone.utc)
CREATED = NOW - timedelta(hours=4)  # entered the queue 4h ago


def _job(**kw):
    base = {
        "name": "base-c-test-8-gpu-h200 / base-c-test-8-gpu-h200 (3)",
        "status": "completed",
        "conclusion": "success",
        "runner_name": "h200-wk03",
        "labels": ["self-hosted", "X64", "8-gpu-h200"],
        "created_at": CREATED.isoformat().replace("+00:00", "Z"),
        "started_at": None,
        "completed_at": None,
        "html_url": "https://github.com/o/r/actions/runs/1/job/2",
    }
    base.update(kw)
    return base


def _iso(dt):
    return dt.isoformat().replace("+00:00", "Z")


class TestGitHubRequestBudget(unittest.TestCase):
    def test_success_uses_finite_request_timeout(self):
        result = subprocess.CompletedProcess([], 0, stdout='{"jobs": []}')
        with patch.object(rur.subprocess, "run", return_value=result) as run:
            self.assertEqual(
                rur.run_gh_command(["repos/o/r/actions/runs"]), {"jobs": []}
            )
        self.assertGreater(run.call_args.kwargs["timeout"], 0)
        self.assertLessEqual(run.call_args.kwargs["timeout"], 30)

    def test_permanent_error_is_not_retried(self):
        result = subprocess.CompletedProcess([], 1, stderr="gh: Not Found (HTTP 404)")
        with (
            patch.object(rur.subprocess, "run", return_value=result) as run,
            patch.object(rur.time, "sleep") as sleep,
            self.assertRaisesRegex(RuntimeError, "after 1 attempts.*404"),
        ):
            rur.run_gh_command(["repos/o/r/actions/runs"])
        self.assertEqual(run.call_count, 1)
        sleep.assert_not_called()

    def test_transient_error_recovers_and_logs_endpoint(self):
        results = [
            subprocess.CompletedProcess([], 1, stderr="gh: Server Error (HTTP 502)"),
            subprocess.CompletedProcess([], 0, stdout='{"jobs": [1]}'),
        ]
        output = io.StringIO()
        with (
            patch.object(rur.subprocess, "run", side_effect=results) as run,
            patch.object(rur.time, "sleep") as sleep,
            redirect_stdout(output),
        ):
            self.assertEqual(
                rur.run_gh_command(["repos/o/r/actions/runs"]), {"jobs": [1]}
            )
        self.assertEqual(run.call_count, 2)
        sleep.assert_called_once()
        self.assertIn(
            "Retrying repos/o/r/actions/runs after attempt 1", output.getvalue()
        )
        self.assertIn("HTTP 502", output.getvalue())

    def test_final_failed_attempt_does_not_sleep(self):
        result = subprocess.CompletedProcess(
            [], 1, stderr="gh: Server Error (HTTP 502)"
        )
        with (
            patch.object(rur.subprocess, "run", return_value=result),
            patch.object(rur.time, "sleep") as sleep,
            self.assertRaisesRegex(RuntimeError, "after 1 attempts"),
        ):
            rur.run_gh_command(["repos/o/r/actions/runs"], max_retries=1)
        sleep.assert_not_called()

    def test_hung_requests_share_a_finite_retry_budget(self):
        clock = [0.0]
        timeouts = []

        def hung_request(args, **kwargs):
            timeout = kwargs["timeout"]
            timeouts.append(timeout)
            clock[0] += timeout
            raise subprocess.TimeoutExpired(args, timeout)

        def sleep(seconds):
            clock[0] += seconds

        with (
            patch.object(rur.time, "monotonic", side_effect=lambda: clock[0]),
            patch.object(rur.time, "sleep", side_effect=sleep),
            patch.object(rur.random, "uniform", return_value=0),
            patch.object(rur.subprocess, "run", side_effect=hung_request),
            redirect_stdout(io.StringIO()),
            self.assertRaisesRegex(RuntimeError, "after 4 attempts.*request timeout"),
        ):
            rur.run_gh_command(["repos/o/r/actions/runs"])
        self.assertEqual(timeouts, [30, 30, 30, 23])
        self.assertEqual(clock[0], 120)

    def test_backoff_cannot_extend_retry_budget(self):
        clock = [0.0]
        waits = []

        def fail_request(args, **kwargs):
            return subprocess.CompletedProcess(
                args, 1, stderr="gh: rate limit exceeded"
            )

        def sleep(seconds):
            waits.append(seconds)
            clock[0] += seconds

        with (
            patch.object(rur.time, "monotonic", side_effect=lambda: clock[0]),
            patch.object(rur.time, "sleep", side_effect=sleep),
            patch.object(rur.random, "uniform", return_value=0),
            patch.object(rur.subprocess, "run", side_effect=fail_request) as run,
            redirect_stdout(io.StringIO()),
            self.assertRaisesRegex(RuntimeError, "after 7 attempts.*rate limit"),
        ):
            rur.run_gh_command(["repos/o/r/actions/runs"])
        self.assertEqual(run.call_count, 7)
        self.assertEqual(waits, [1, 2, 4, 8, 16, 32, 57])
        self.assertEqual(clock[0], 120)


class TestHostedOnlyWorkflows(unittest.TestCase):
    def test_collection_skips_metadata_paths_but_keeps_gpu_title_collisions(self):
        runs = [
            {
                "id": 1,
                "path": ".github/workflows/pr-check-comment.yml",
                "name": "PR Check Comment",
                "event": "workflow_run",
            },
            {
                "id": 2,
                "path": ".github/workflows/pr-title.yml",
                "name": "PR Title",
                "event": "pull_request_target",
            },
            {
                "id": 3,
                "path": ".github/workflows/pr-test.yml",
                "name": "PR #42 - Fix PR Title and PR Check Comment",
                "event": "pull_request",
            },
            {
                "id": 4,
                "path": ".github/workflows/new-gpu-test.yml",
                "name": "PR Title",
                "event": "workflow_dispatch",
            },
            {"id": 5, "name": "PR Check Comment", "event": "workflow_dispatch"},
        ]
        with (
            patch.object(rur, "get_workflow_runs", return_value=(runs, False)),
            patch.object(rur, "get_runners", return_value=[]),
            patch.object(rur, "get_jobs_for_run", return_value=[]) as fetch,
            redirect_stdout(io.StringIO()),
        ):
            rur.calculate_utilization("o/r")
        self.assertCountEqual(
            [call.args[1] for call in fetch.call_args_list], [3, 4, 5]
        )


class TestClassifyJob(unittest.TestCase):
    def test_queued_job_counts_ongoing_wait(self):
        """The core bug: a still-queued job reports started_at == created_at
        (placeholder) and no completed_at. Its wait must be now - created_at,
        not 0, and it must not be dropped."""
        job = _job(
            status="queued",
            runner_name="",
            started_at=_iso(CREATED),  # GitHub placeholder == created_at
            completed_at=None,
        )
        info = rur.classify_job(job, NOW)
        self.assertIsNotNone(info)
        self.assertAlmostEqual(info["queue_time"], 4 * 3600, delta=1)
        self.assertIsNone(info["start"])  # no runner occupied yet
        self.assertEqual(info["labels"], ["8-gpu-h200"])  # generic labels dropped

    def test_in_progress_job_counts_final_wait(self):
        """A running job's wait is final (started - created); old code dropped
        it for lacking completed_at."""
        started = CREATED + timedelta(hours=3)
        job = _job(status="in_progress", started_at=_iso(started), completed_at=None)
        info = rur.classify_job(job, NOW)
        self.assertIsNotNone(info)
        self.assertAlmostEqual(info["queue_time"], 3 * 3600, delta=1)
        self.assertEqual(info["start"], started)
        self.assertEqual(info["end"], NOW)  # still occupying the runner

    def test_completed_job_unchanged(self):
        started = CREATED + timedelta(minutes=30)
        completed = CREATED + timedelta(minutes=90)
        job = _job(started_at=_iso(started), completed_at=_iso(completed))
        info = rur.classify_job(job, NOW)
        self.assertAlmostEqual(info["queue_time"], 30 * 60, delta=1)
        self.assertAlmostEqual(info["duration"], 60 * 60, delta=1)
        self.assertEqual(info["end"], completed)

    def test_skipped_job_dropped(self):
        """Skipped / cancelled-before-start jobs never waited for a runner."""
        job = _job(status="completed", runner_name="", started_at=None)
        self.assertIsNone(rur.classify_job(job, NOW))

    def test_queued_without_created_dropped(self):
        job = _job(status="queued", runner_name="", created_at=None, started_at=None)
        self.assertIsNone(rur.classify_job(job, NOW))


class TestConcurrencyHandlesQueuedJobs(unittest.TestCase):
    def test_queued_job_does_not_crash_and_counts_in_peak_queue(self):
        window_start = NOW - timedelta(hours=24)
        queued = rur.classify_job(
            _job(status="queued", runner_name="", started_at=_iso(CREATED)), NOW
        )
        ran = rur.classify_job(
            _job(
                started_at=_iso(CREATED + timedelta(hours=1)),
                completed_at=_iso(CREATED + timedelta(hours=2)),
            ),
            NOW,
        )
        conc = rur.calculate_concurrency_metrics(
            [queued, ran], window_start, NOW, num_runners=2
        )
        # Both jobs were waiting at CREATED before either started -> peak 2.
        self.assertEqual(conc["peak_queue"], 2)


class TestStatusAndFormatting(unittest.TestCase):
    def test_status_mapping_and_url(self):
        for conclusion, expected in (
            ("success", "pass"),
            ("failure", "fail"),
            ("timed_out", "fail"),
            ("cancelled", "cancel"),
        ):
            info = rur.classify_job(
                _job(
                    conclusion=conclusion,
                    started_at=_iso(CREATED + timedelta(minutes=5)),
                    completed_at=_iso(CREATED + timedelta(minutes=10)),
                ),
                NOW,
            )
            self.assertEqual(info["status"], expected)
            self.assertEqual(
                info["html_url"], "https://github.com/o/r/actions/runs/1/job/2"
            )

        self.assertEqual(
            rur.classify_job(
                _job(status="queued", runner_name="", started_at=_iso(CREATED)), NOW
            )["status"],
            "queued",
        )
        self.assertEqual(
            rur.classify_job(
                _job(
                    status="in_progress", started_at=_iso(CREATED + timedelta(hours=1))
                ),
                NOW,
            )["status"],
            "running",
        )

    def test_format_status_counts(self):
        self.assertEqual(rur.format_status_counts({}), "—")
        cell = rur.format_status_counts({"pass": 5, "queued": 2, "fail": 0})
        self.assertIn("✅5", cell)
        self.assertIn("⏳2", cell)
        self.assertNotIn("❌", cell)  # zero counts omitted

    def test_format_report_has_links_and_status(self):
        results = [
            {
                "label": "8-gpu-h200",
                "num_runners": 4,
                "effective_runners": 4,
                "num_jobs": 2,
                "total_active_hours": 1.0,
                "utilization_pct": 50.0,
                "avg_queue_min": 100.0,
                "max_queue_min": 264.0,
                "peak_concurrent": 1,
                "avg_concurrent": 0.5,
                "saturation_hours": 0.0,
                "saturation_pct": 0.0,
                "peak_queue": 2,
                "status_counts": {"pass": 1, "queued": 1},
            }
        ]
        url = "https://github.com/sgl-project/sglang/actions/runs/1/job/2"
        waits = [
            {
                "queue_time": 264 * 60,
                "status": "queued",
                "labels": ["8-gpu-h200"],
                "job_name": "base-c-test-8-gpu-h200 (3)",
                "html_url": url,
            }
        ]
        report = rur.format_report(results, 24, 0.0, longest_waits=waits)
        self.assertIn("| Status |", report)  # new main-table column
        self.assertIn("Longest Queue Waits", report)
        self.assertIn(f"]({url})", report)  # clickable job link
        self.assertIn("264m", report)
        self.assertIn("⏳", report)


class TestGetWorkflowRuns(unittest.TestCase):
    """Regression guard for the run-listing truncation bugs.

    Two distinct failure modes are covered:
    - the original silent 50-page cap (5000 runs) on an UNfiltered listing
      while ~18k runs fire per busy 24h — fixed by server-side `created`
      filtering, with honest truncation reporting when a budget is hit;
    - the GitHub API's 1000-result cap on any `created`-FILTERED listing
      (page 11 comes back empty despite a larger total_count) — fixed by
      walking the range's upper bound down past each cap.
    """

    def _fake_gh_api(self, all_runs):
        """Emulate the runs-listing API over `all_runs` (newest-first),
        including the 1000-result-per-filtered-query cap."""
        calls = []

        def fake(args):
            path = args[0]
            calls.append(path)
            page = int(path.split("&page=")[1].split("&")[0])
            created = path.split("&created=")[1]
            if created.startswith(">="):
                lo, hi = created[2:], None
            else:
                lo, hi = created.split("..")
            matching = [
                r
                for r in all_runs
                if r["created_at"] >= lo and (hi is None or r["created_at"] <= hi)
            ]
            offset = (page - 1) * 100
            # The API serves at most 1000 results per filtered query even
            # though total_count reports the full match count.
            page_runs = matching[offset : offset + 100] if offset < 1000 else []
            return {"total_count": len(matching), "workflow_runs": page_runs}

        return fake, calls

    def _make_runs(self, n):
        """n runs, newest-first, one per minute."""
        return [
            {
                "id": i,
                "created_at": _iso(NOW - timedelta(minutes=i + 1)),
            }
            for i in range(n)
        ]

    def _run(self, all_runs, **kw):
        fake, calls = self._fake_gh_api(all_runs)
        orig = rur.run_gh_command
        rur.run_gh_command = fake
        try:
            result = rur.get_workflow_runs("o/r", since=NOW - timedelta(hours=24), **kw)
        finally:
            rur.run_gh_command = orig
        return result, calls

    def test_uses_created_filter_and_stops_when_exhausted(self):
        (runs, truncated), calls = self._run(self._make_runs(130))
        self.assertEqual(len(runs), 130)
        self.assertFalse(truncated)
        self.assertEqual(len(calls), 2)
        self.assertIn("created=>=", calls[0])

    def test_walks_past_the_1000_result_cap(self):
        # 1327 runs in-window (the exact live-validation failure): a single
        # filtered query serves only the newest 1000; the cursor walkdown
        # must fetch the remaining 327 via a narrowed created range.
        (runs, truncated), calls = self._run(self._make_runs(1327))
        self.assertEqual(len(runs), 1327)
        self.assertEqual(len({r["id"] for r in runs}), 1327)  # deduped
        self.assertFalse(truncated)
        # Second sweep queries a bounded range, not the open-ended filter.
        self.assertTrue(any(".." in c.split("&created=")[1] for c in calls))

    def test_reports_truncation_at_request_budget(self):
        (runs, truncated), _ = self._run(self._make_runs(1000), max_pages=3)
        self.assertEqual(len(runs), 300)
        self.assertTrue(truncated)


class TestPreWindowJobFiltering(unittest.TestCase):
    """Lookback runs bring in jobs that finished before the window started.

    Those jobs must be droppable by comparing their latest activity
    (busy end or queue end) against window_start — kept only when they
    touch the window. This mirrors the inline filter in
    calculate_utilization.
    """

    def _latest_activity(self, info):
        return max(t for t in (info["end"], info["queue_end"]) if t is not None)

    def test_finished_pre_window_job_is_droppable(self):
        window_start = NOW - timedelta(hours=24)
        info = rur.classify_job(
            _job(
                created_at=_iso(NOW - timedelta(hours=30)),
                started_at=_iso(NOW - timedelta(hours=29)),
                completed_at=_iso(NOW - timedelta(hours=26)),
            ),
            NOW,
        )
        self.assertLess(self._latest_activity(info), window_start)

    def test_job_spanning_window_start_is_kept(self):
        window_start = NOW - timedelta(hours=24)
        info = rur.classify_job(
            _job(
                created_at=_iso(NOW - timedelta(hours=30)),
                started_at=_iso(NOW - timedelta(hours=26)),
                completed_at=_iso(NOW - timedelta(hours=20)),
            ),
            NOW,
        )
        self.assertGreaterEqual(self._latest_activity(info), window_start)

    def test_still_queued_pre_window_job_is_kept(self):
        # queue_end anchors to `now` for still-queued jobs, so an old run's
        # still-waiting job always touches the window.
        window_start = NOW - timedelta(hours=24)
        info = rur.classify_job(
            _job(
                status="queued",
                runner_name="",
                created_at=_iso(NOW - timedelta(hours=30)),
                started_at=_iso(NOW - timedelta(hours=30)),
                completed_at=None,
            ),
            NOW,
        )
        self.assertGreaterEqual(self._latest_activity(info), window_start)


class TestCarriedOverFingerprint(unittest.TestCase):
    """Re-run attempts duplicate the completed jobs they did NOT re-run as
    new records (new id, identical name/runner/timestamps). Verified live:
    a 2-attempt run listed the same successful job twice under different
    ids, double-counting its busy time and pass count."""

    def _record(self, **kw):
        base = _job(
            started_at=_iso(CREATED + timedelta(minutes=5)),
            completed_at=_iso(CREATED + timedelta(minutes=25)),
        )
        base.update({"run_id": 42, "id": 1})
        base.update(kw)
        return base

    def test_carried_over_copy_same_fingerprint(self):
        a = self._record(id=100, run_attempt=1)
        b = self._record(id=200, run_attempt=2)  # copy with a new job id
        self.assertIsNotNone(rur.carried_over_fingerprint(a))
        self.assertEqual(
            rur.carried_over_fingerprint(a), rur.carried_over_fingerprint(b)
        )

    def test_genuine_retry_differs(self):
        # An actually re-run job has its own execution timestamps.
        a = self._record(id=100, run_attempt=1)
        b = self._record(
            id=200,
            run_attempt=2,
            started_at=_iso(CREATED + timedelta(hours=2)),
            completed_at=_iso(CREATED + timedelta(hours=2, minutes=20)),
        )
        self.assertNotEqual(
            rur.carried_over_fingerprint(a), rur.carried_over_fingerprint(b)
        )

    def test_non_completed_jobs_not_fingerprinted(self):
        queued = self._record(status="queued", runner_name="", completed_at=None)
        self.assertIsNone(rur.carried_over_fingerprint(queued))


class TestUnionSeconds(unittest.TestCase):
    """Per-host busy time must be the union of job intervals, not the sum.

    A named runner executes one job at a time; overlapping records (e.g.
    an orphaned job stuck in_progress while the host serves new jobs) are
    API artifacts. Summing them reported saturated hosts at ~110%
    utilization.
    """

    def _iv(self, s_min, e_min):
        return (NOW + timedelta(minutes=s_min), NOW + timedelta(minutes=e_min))

    def test_disjoint_intervals_sum(self):
        got = rur.union_seconds([self._iv(0, 10), self._iv(20, 30)])
        self.assertAlmostEqual(got, 20 * 60)

    def test_overlap_counted_once(self):
        # 0..60 ghost overlapping three real 15-min jobs -> union is 60min,
        # not 105min.
        got = rur.union_seconds(
            [self._iv(0, 60), self._iv(0, 15), self._iv(20, 35), self._iv(40, 55)]
        )
        self.assertAlmostEqual(got, 60 * 60)

    def test_unsorted_input_and_touching_edges(self):
        got = rur.union_seconds([self._iv(10, 20), self._iv(0, 10)])
        self.assertAlmostEqual(got, 20 * 60)

    def test_empty(self):
        self.assertEqual(rur.union_seconds([]), 0.0)


class TestCoverageWarning(unittest.TestCase):
    def test_banner_when_coverage_below_requested(self):
        report = rur.format_report([], 24, 0.0, coverage_hours=9.3)
        self.assertIn("Coverage warning", report)
        self.assertIn("9.3h", report)

    def test_no_banner_at_full_coverage(self):
        report = rur.format_report([], 24, 0.0, coverage_hours=24)
        self.assertNotIn("Coverage warning", report)
        report = rur.format_report([], 24, 0.0)  # default: full coverage
        self.assertNotIn("Coverage warning", report)


class TestQuotaReserve(unittest.TestCase):
    """The scan leaves part of the shared installation quota to CI jobs."""

    RESET = 10_000  # epoch seconds the fake quota resets at

    def _guard(self, quotas, max_wait=900, check_every=1):
        guard = rur.QuotaReserve(0.4, max_wait, check_every=check_every)
        clock = [self.RESET - 600.0]  # 10 minutes before the reset
        sleeps = []

        def sleep(seconds):
            sleeps.append(seconds)
            clock[0] += seconds

        self.enterContext(patch.object(rur, "read_core_quota", side_effect=quotas))
        self.enterContext(patch.object(rur.time, "time", side_effect=lambda: clock[0]))
        self.enterContext(patch.object(rur.time, "sleep", side_effect=sleep))
        self.enterContext(redirect_stdout(io.StringIO()))
        return guard, sleeps

    def test_quota_above_reserve_is_only_read_every_n_requests(self):
        guard, sleeps = self._guard([(15000, 9000, self.RESET)] * 3, check_every=50)
        for _ in range(101):
            guard.before_request()
        self.assertEqual(rur.read_core_quota.call_count, 3)  # requests 1, 51, 101
        self.assertEqual(sleeps, [])

    def test_low_quota_pauses_until_reset_then_continues(self):
        guard, sleeps = self._guard(
            [(15000, 5000, self.RESET), (15000, 15000, self.RESET + 3600)]
        )
        guard.before_request()
        self.assertEqual(sleeps, [605.0])
        self.assertFalse(guard.stopped)
        self.assertEqual(guard.wait_budget, 900 - 605.0)

    def test_reset_past_wait_budget_stops_the_scan(self):
        guard, sleeps = self._guard([(15000, 5000, self.RESET)], max_wait=300)
        with self.assertRaises(rur.QuotaReserveReached):
            guard.before_request()
        # Later requests fail without reading the quota again.
        with self.assertRaises(rur.QuotaReserveReached):
            guard.before_request()
        self.assertEqual(rur.read_core_quota.call_count, 1)
        self.assertEqual(sleeps, [])

    def test_unreadable_quota_does_not_block_the_scan(self):
        guard, sleeps = self._guard([None])
        guard.before_request()
        self.assertEqual(sleeps, [])
        self.assertFalse(guard.stopped)

    def test_stopped_scan_makes_no_api_request(self):
        guard, _ = self._guard([(15000, 5000, self.RESET)], max_wait=0)
        with (
            patch.object(rur, "_quota_reserve", guard),
            patch.object(rur.subprocess, "run") as run,
            self.assertRaises(rur.QuotaReserveReached),
        ):
            rur.run_gh_command(["repos/o/r/actions/runs/1/jobs"])
        run.assert_not_called()

    def test_retry_attempt_is_checked_against_the_reserve(self):
        guard, _ = self._guard(
            [(15000, 9000, self.RESET), (15000, 5000, self.RESET)], max_wait=0
        )
        result = subprocess.CompletedProcess([], 1, stderr="gh: (HTTP 503)")
        with (
            patch.object(rur, "_quota_reserve", guard),
            patch.object(rur.subprocess, "run", return_value=result) as run,
            patch.object(rur.random, "uniform", return_value=0),
            self.assertRaises(rur.QuotaReserveReached),
        ):
            rur.run_gh_command(["repos/o/r/actions/runs/1/jobs"])
        self.assertEqual(run.call_count, 1)

    def test_quota_pause_does_not_use_up_the_retry_budget(self):
        guard, sleeps = self._guard(
            [(15000, 5000, self.RESET), (15000, 15000, self.RESET + 3600)]
        )
        monotonic = [0.0]

        def sleep(seconds):
            sleeps.append(seconds)
            monotonic[0] += seconds

        ok = subprocess.CompletedProcess([], 0, stdout='{"jobs": []}')
        with (
            patch.object(rur, "_quota_reserve", guard),
            patch.object(rur.time, "monotonic", side_effect=lambda: monotonic[0]),
            patch.object(rur.time, "sleep", side_effect=sleep),
            patch.object(rur.subprocess, "run", return_value=ok) as run,
        ):
            rur.run_gh_command(["repos/o/r/actions/runs/1/jobs"])
        self.assertEqual(sleeps, [605.0])  # longer than the 120s retry budget
        self.assertEqual(run.call_args.kwargs["timeout"], 30)

    def test_stop_on_first_request_reports_a_quota_warning(self):
        # Quota already below the reserve when the scan starts, with the
        # reset past the wait budget: nothing is fetched, and the report
        # must say why instead of showing a clean, empty table.
        output = io.StringIO()
        with (
            patch.object(
                rur,
                "read_core_quota",
                return_value=(15000, 5000, rur.time.time() + 3000),
            ),
            patch.object(rur.subprocess, "run") as run,
            patch.object(rur, "_quota_reserve", None),
            patch.dict(os.environ, {"GITHUB_STEP_SUMMARY": ""}),
            patch.object(
                sys,
                "argv",
                ["rur", "--repo", "o/r", "--quota-max-wait-minutes", "15"],
            ),
            redirect_stdout(output),
        ):
            rur.main()
        run.assert_not_called()
        self.assertIn("Quota warning", output.getvalue())

    def test_no_quota_warning_when_the_scan_was_not_stopped(self):
        report = rur.format_report([], 24, 0.0)
        self.assertNotIn("Quota warning", report)

    def test_run_listing_keeps_newest_runs_when_stopped(self):
        page = {
            "total_count": 500,
            "workflow_runs": [
                {"id": i, "created_at": _iso(NOW - timedelta(minutes=i + 1))}
                for i in range(100)
            ],
        }
        with (
            patch.object(
                rur,
                "run_gh_command",
                side_effect=[page, rur.QuotaReserveReached("stop")],
            ),
            redirect_stdout(io.StringIO()),
        ):
            runs, truncated = rur.get_workflow_runs(
                "o/r", since=NOW - timedelta(hours=24)
            )
        self.assertEqual(len(runs), 100)
        self.assertTrue(truncated)


if __name__ == "__main__":
    unittest.main()
