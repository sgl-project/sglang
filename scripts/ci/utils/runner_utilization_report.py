#!/usr/bin/env python3
"""
Runner Utilization Report

Analyzes GitHub Actions job data to calculate runner utilization metrics.
Reports idle time, active time, and utilization percentage per runner label.
"""

import argparse
import json
import os
import random
import subprocess
import threading
import time
from bisect import bisect_left
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone

# Labels to skip when grouping runners (GitHub default labels)
DEFAULT_LABELS_TO_IGNORE = {"self-hosted", "Linux", "X64", "ARM64"}
GITHUB_HOSTED_LABELS = {"ubuntu-latest", "ubuntu-22.04", "ubuntu-24.04"}

# Human-facing job outcome buckets, in display order, with emoji.
STATUS_ORDER = ("pass", "fail", "cancel", "running", "queued")
STATUS_EMOJI = {
    "pass": "✅",
    "fail": "❌",
    "cancel": "🚫",
    "running": "🔄",
    "queued": "⏳",
}


class QuotaReserveReached(RuntimeError):
    """The scan stopped early to leave the shared API quota to CI."""


def read_core_quota():
    """Return (limit, remaining, reset_epoch) for the core REST quota.

    The rate_limit endpoint does not count against the quota. Returns None
    if it can't be read, so a failed read never blocks the report.
    """
    try:
        result = subprocess.run(
            ["gh", "api", "rate_limit"], capture_output=True, text=True, timeout=30
        )
        if result.returncode != 0:
            return None
        core = json.loads(result.stdout)["resources"]["core"]
        return int(core["limit"]), int(core["remaining"]), int(core["reset"])
    except Exception:
        return None


class QuotaReserve:
    """Keep the scan from spending the API quota that CI jobs depend on.

    The workflow's GITHUB_TOKEN draws on the same installation quota as the
    GitHub API calls in CI jobs (e.g. check-pr-test-health). A full scan
    makes thousands of per-run job requests in a few minutes, and on busy
    days that has exhausted the quota and failed CI jobs across the repo.

    Every `check_every` requests, read the quota. When it is below
    `reserve_fraction` of the limit, pause until it resets if the wait fits
    in what is left of `max_wait_seconds`; otherwise stop, so the rest of
    the scan's requests fail fast and the report carries its usual
    completeness warning.
    """

    def __init__(
        self,
        reserve_fraction: float,
        max_wait_seconds: float,
        check_every: int = 50,
    ):
        self.reserve_fraction = reserve_fraction
        self.wait_budget = max_wait_seconds
        self.check_every = check_every
        self.requests = 0
        self.stopped = False
        self.lock = threading.Lock()

    def before_request(self):
        # Holding the lock while sleeping pauses every worker thread.
        with self.lock:
            if self.stopped:
                raise QuotaReserveReached("scan stopped to leave the API quota to CI")
            self.requests += 1
            if (self.requests - 1) % self.check_every:
                return
            while True:
                quota = read_core_quota()
                if quota is None:
                    return
                limit, remaining, reset = quota
                reserve = int(limit * self.reserve_fraction)
                if remaining >= reserve:
                    return
                wait = max(0.0, reset - time.time()) + 5
                if wait > self.wait_budget:
                    self.stopped = True
                    print(
                        f"WARNING: API quota at {remaining}/{limit} is below the "
                        f"{reserve} kept for CI and resets in {wait / 60:.0f} min, "
                        f"past the remaining wait budget. Stopping the scan early.",
                        flush=True,
                    )
                    raise QuotaReserveReached(
                        "scan stopped to leave the API quota to CI"
                    )
                print(
                    f"API quota at {remaining}/{limit} is below the {reserve} "
                    f"kept for CI. Pausing {wait:.0f}s until it resets.",
                    flush=True,
                )
                self.wait_budget -= wait
                time.sleep(wait)


# Set by main(); None (the default, and in unit tests) disables the check.
_quota_reserve = None


def format_status_counts(counts: dict) -> str:
    """Compact per-label outcome summary, e.g. '✅120 ❌3 🔄2 ⏳4'."""
    parts = [f"{STATUS_EMOJI[s]}{counts[s]}" for s in STATUS_ORDER if counts.get(s)]
    return " ".join(parts) if parts else "—"


def run_gh_command(args: list[str], max_retries: int = 10) -> dict:
    """Run gh CLI command and return JSON result.

    Retries on transient failures (5xx, secondary rate limits, network
    blips) with exponential backoff. The previous fail-fast behavior
    combined with `except Exception: return None` in the threadpool
    callers caused entire workflow runs to be silently dropped from
    the utilization numerator whenever GH API hiccuped, severely
    undercounting busy time on busy days.
    """
    # A stalled gh process must not occupy a worker until the workflow's
    # 55-minute timeout. Bound both each request and the whole retry loop.
    deadline = time.monotonic() + 120
    last_err = "retry budget exhausted"
    attempts = 0
    for attempt in range(max_retries):
        if _quota_reserve is not None:
            # Retries spend quota too, so every attempt is checked. Time
            # spent paused for the quota to reset is not request time, so
            # it doesn't use up this call's retry budget.
            paused_from = time.monotonic()
            _quota_reserve.before_request()
            deadline += time.monotonic() - paused_from
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        attempts += 1
        request_timeout = min(30, remaining)
        try:
            result = subprocess.run(
                ["gh", "api"] + args,
                capture_output=True,
                text=True,
                timeout=request_timeout,
            )
        except subprocess.TimeoutExpired:
            last_err = f"request timeout after {request_timeout:.1f}s"
        else:
            if result.returncode == 0:
                return json.loads(result.stdout)
            last_err = result.stderr or "(no stderr)"
        # Detect retryable conditions: HTTP 5xx, secondary rate limit, abuse
        # detection, network resets. 4xx other than 429 are non-retryable.
        retryable = any(
            s in last_err
            for s in (
                "rate limit",
                "abuse",
                "Internal Server Error",
                "502",
                "503",
                "504",
                "Bad Gateway",
                "Gateway Time-out",
                "connection reset",
                "Connection reset",
                "EOF",
                "timeout",
            )
        )
        if not retryable or attempts >= max_retries:
            break
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        # Exponential backoff with jitter, capped at 60s.
        delay = min(60, (2**attempt) + random.uniform(0, 1), remaining)
        print(
            f"Retrying {args[0]} after attempt {attempts}: "
            f"{last_err.strip()[:200]} (waiting {delay:.1f}s)",
            flush=True,
        )
        time.sleep(delay)
    raise RuntimeError(f"gh api failed after {attempts} attempts: {last_err[:300]}")


def get_workflow_runs(
    repo: str, since: datetime, max_pages: int = 400
) -> tuple[list[dict], bool]:
    """Get workflow runs created after `since`.

    Returns (runs, truncated). `truncated` is True when the safety cap cut
    the listing short, i.e. the OLDEST part of the window is missing (runs
    come back newest-first).

    The `created` filter is applied server-side so pagination ends exactly
    when the window is exhausted. The previous implementation listed ALL
    runs newest-first and stopped at a hard 50-page cap (5000 runs); on
    busy days the repo creates ~15-18k runs per 24h, so the cap silently
    dropped the oldest ~2/3 of the window while the utilization denominator
    still assumed full 24h coverage. Worse, under queue backlog job
    execution lags run creation by hours, so the surviving newest slice
    held mostly still-queued jobs — saturated pools (hosts busy 24h/24h)
    reported ~4% utilization.

    GitHub API gotcha: a `created`-filtered listing serves at most 1000
    results per query (search-style cap; page 11 comes back empty even
    though total_count is larger). We therefore walk a cursor: whenever a
    range holds more than 1000 runs, re-query with the range's upper bound
    moved down to the oldest created_at fetched so far, deduping the
    boundary overlap by run id, until the range is exhausted.
    """
    since_str = since.strftime("%Y-%m-%dT%H:%M:%SZ")

    runs = []
    seen_ids = set()
    upper_str = None  # walking upper bound (inclusive), None = now
    pages_used = 0
    truncated = False
    stopped_for_quota = False
    while True:
        created_q = f"{since_str}..{upper_str}" if upper_str else f">={since_str}"
        chunk = []
        chunk_total = None
        page = 1
        while True:
            try:
                data = run_gh_command(
                    [
                        f"repos/{repo}/actions/runs"
                        f"?per_page=100&page={page}&created={created_q}",
                    ]
                )
            except QuotaReserveReached:
                # Keep the newest part of the window that was listed.
                stopped_for_quota = True
                break
            pages_used += 1
            if chunk_total is None:
                chunk_total = data.get("total_count", 0)
            page_runs = data.get("workflow_runs", [])
            chunk.extend(page_runs)
            # Stop at a short page (range exhausted), the 1000-result cap
            # (10 full pages — page 11 would be empty), or the global
            # request budget.
            if len(page_runs) < 100 or page >= 10 or pages_used >= max_pages:
                break
            page += 1

        new_runs = []
        for r in chunk:
            rid = r.get("id")
            if rid in seen_ids:
                continue
            seen_ids.add(rid)
            new_runs.append(r)
        runs.extend(new_runs)

        if stopped_for_quota:
            truncated = True
            break
        if chunk_total is not None and len(chunk) >= chunk_total:
            break  # saw everything matching this range -> reached `since`
        if pages_used >= max_pages:
            truncated = True
            break
        # More results exist below the 1000-result cap: move the upper
        # bound down to the oldest run fetched in this chunk and re-query.
        chunk_created = [
            parse_time(r.get("created_at")) for r in chunk if r.get("created_at")
        ]
        if not new_runs or not chunk_created:
            truncated = True  # cursor can't advance; avoid looping forever
            break
        new_upper = min(chunk_created).strftime("%Y-%m-%dT%H:%M:%SZ")
        if new_upper == upper_str:
            truncated = True
            break
        upper_str = new_upper

    if truncated:
        print(
            f"WARNING: run listing truncated at {len(runs)} runs "
            f"(request budget {max_pages} pages exhausted, cursor "
            f"stalled, or API quota reserve reached). The oldest part of "
            f"the window is missing."
        )
    return runs, truncated


def get_jobs_for_run(repo: str, run_id: int) -> list[dict]:
    """Get all jobs for a workflow run, including all retry attempts.

    `filter=all` is required so that re-run attempts of the same job
    appear separately. Each attempt consumed host time on the runner
    pool, so for utilization we want them all summed in. The default
    (`filter=latest`) only returns the most recent attempt and silently
    hides time spent on prior retries.
    """
    jobs = []
    page = 1
    while True:
        data = run_gh_command(
            [
                f"repos/{repo}/actions/runs/{run_id}/jobs"
                f"?per_page=100&page={page}&filter=all",
            ]
        )
        jobs.extend(data.get("jobs", []))
        if len(data.get("jobs", [])) < 100:
            break
        page += 1
        if page > 20:  # Safety limit (2000 jobs per run)
            break
    return jobs


def get_runners(repo: str, online_only: bool = True) -> list[dict]:
    """Get all self-hosted runners with pagination. Returns empty if no permission."""
    try:
        all_runners = []
        page = 1
        while True:
            data = run_gh_command(
                [f"repos/{repo}/actions/runners?per_page=100&page={page}"]
            )
            runners = data.get("runners", [])
            all_runners.extend(runners)
            if len(runners) < 100:
                break
            page += 1
            if page > 10:  # Safety limit
                break
        if online_only:
            all_runners = [r for r in all_runners if r.get("status") == "online"]
        return all_runners
    except Exception as e:
        print(f"Warning: Cannot access runners API (need admin): {e}")
        return []


def parse_time(time_str: str) -> datetime:
    """Parse ISO timestamp to datetime."""
    if not time_str:
        return None
    return datetime.fromisoformat(time_str.replace("Z", "+00:00"))


def carried_over_fingerprint(job: dict):
    """Identity of one physical job execution, for deduping re-run carryover.

    When a run is re-run, the completed jobs that were NOT re-run reappear
    in the new attempt as new job records (new id, identical
    name/runner/timestamps), and `filter=all` returns every attempt's
    records. Two completed records agreeing on run, name, runner, and both
    timestamps are one execution — a real runner cannot run two identical
    jobs at the same instant. Returns None for non-completed jobs (their
    records are attempt-specific, and e.g. still-queued jobs lack the
    timestamps that make the fingerprint discriminating).
    """
    if job.get("status") != "completed":
        return None
    return (
        job.get("run_id"),
        job.get("name"),
        job.get("runner_name"),
        job.get("started_at"),
        job.get("completed_at"),
    )


def union_seconds(intervals: list[tuple]) -> float:
    """Total length in seconds of the union of (start, end) intervals."""
    busy = 0.0
    cur_start = cur_end = None
    for start, end in sorted(intervals):
        if cur_end is None or start > cur_end:
            if cur_end is not None:
                busy += (cur_end - cur_start).total_seconds()
            cur_start, cur_end = start, end
        else:
            cur_end = max(cur_end, end)
    if cur_end is not None:
        busy += (cur_end - cur_start).total_seconds()
    return busy


def classify_job(job: dict, now: datetime):
    """Derive the queue-wait and busy interval for a single job.

    Returns a job_info dict, or None when the job neither waited for nor
    occupied a runner (skipped / cancelled-before-start / missing data).

    The queue wait runs from when the job entered the runner queue
    (`created_at`) until a runner picked it up (`started_at`) — or until
    `now` if it is still waiting.

    GitHub API gotcha this exists to handle: a still-queued job reports
    status="queued", runner_name="" and `started_at` set to a PLACEHOLDER
    equal to `created_at` (not null). The previous code required both a
    runner_name and a `completed_at`, so every in-flight wait — the
    multi-hour 8-gpu jobs still sitting in the queue, i.e. the worst cases —
    was dropped, undercounting max/avg queue time. We therefore measure a
    queued job's wait against `now` rather than its bogus `started_at`, and
    don't require completion.
    """
    status = job.get("status")
    runner_name = job.get("runner_name") or ""
    created_at = parse_time(job.get("created_at"))
    started_at = parse_time(job.get("started_at"))
    completed_at = parse_time(job.get("completed_at"))

    if status == "queued":
        # Still waiting for a runner; ignore the placeholder started_at.
        queue_end, start, end = now, None, None
    elif status == "in_progress" and started_at is not None:
        # Running now: the wait is final and it still occupies the runner.
        queue_end, start, end = started_at, started_at, now
    elif (
        status == "completed"
        and started_at is not None
        and completed_at is not None
        and runner_name
    ):
        queue_end, start, end = started_at, started_at, completed_at
    else:
        # Skipped, cancelled before start, or missing timestamps: never
        # waited for or occupied a runner.
        return None

    if created_at is None:
        return None

    queue_time = max(0.0, (queue_end - created_at).total_seconds())
    duration = (end - start).total_seconds() if start is not None else 0.0
    labels = [
        label
        for label in job.get("labels", [])
        if label not in DEFAULT_LABELS_TO_IGNORE | GITHUB_HOSTED_LABELS
    ]

    # Human-facing outcome bucket used by the report's status breakdown.
    if status == "queued":
        outcome = "queued"
    elif status == "in_progress":
        outcome = "running"
    else:  # completed and actually ran
        outcome = {"success": "pass", "cancelled": "cancel"}.get(
            job.get("conclusion"), "fail"
        )

    return {
        "start": start,
        "end": end,
        "created_at": created_at,
        "queue_end": queue_end,
        "duration": duration,
        "queue_time": queue_time,
        "job_name": job.get("name", ""),
        "runner_name": runner_name,
        "labels": labels,
        "status": outcome,
        "html_url": job.get("html_url", ""),
    }


def calculate_concurrency_metrics(
    jobs: list,
    window_start: datetime,
    window_end: datetime,
    num_runners: int,
) -> dict:
    """Sweep-line algorithm: peak/avg concurrent, saturation time, peak queue."""
    if not jobs:
        return {
            "peak_concurrent": 0,
            "avg_concurrent": 0.0,
            "saturation_seconds": 0,
            "saturation_pct": 0.0,
            "peak_queue": 0,
        }
    window_seconds = (window_end - window_start).total_seconds()
    if window_seconds <= 0:
        return {
            "peak_concurrent": 0,
            "avg_concurrent": 0.0,
            "saturation_seconds": 0,
            "saturation_pct": 0.0,
            "peak_queue": 0,
        }
    running_events = []
    for job in jobs:
        start, end = job["start"], job["end"]
        # Still-queued jobs have no running interval yet (start/end are None).
        if start is None or end is None:
            continue
        if end < window_start or start > window_end:
            continue
        running_events.append((max(start, window_start), 1))
        running_events.append((min(end, window_end), -1))
    queue_events = []
    for job in jobs:
        created_at = job.get("created_at")
        # The wait ends when a runner picks the job up, or `now` if it is
        # still queued (queue_end was set to now upstream). Counting the
        # still-open waits is what makes peak_queue reflect the real backlog.
        queue_end = job.get("queue_end") or job["start"]
        if created_at and queue_end and created_at < queue_end:
            if queue_end < window_start or created_at > window_end:
                continue
            queue_events.append((max(created_at, window_start), 1))
            queue_events.append((min(queue_end, window_end), -1))
    running_events.sort(key=lambda e: (e[0], e[1] == 1))
    current_running = 0
    peak_running = 0
    prev_time = window_start
    total_running_seconds = 0.0
    saturation_seconds = 0.0
    for event_time, delta in running_events:
        td = (event_time - prev_time).total_seconds()
        if td > 0:
            total_running_seconds += current_running * td
            if current_running >= num_runners:
                saturation_seconds += td
        current_running += delta
        peak_running = max(peak_running, current_running)
        prev_time = event_time
    if prev_time < window_end:
        td = (window_end - prev_time).total_seconds()
        total_running_seconds += current_running * td
        if current_running >= num_runners:
            saturation_seconds += td
    queue_events.sort(key=lambda e: (e[0], e[1] == 1))
    current_queued = 0
    peak_queue = 0
    for _, delta in queue_events:
        current_queued += delta
        peak_queue = max(peak_queue, current_queued)
    avg_concurrent = total_running_seconds / window_seconds if window_seconds > 0 else 0
    return {
        "peak_concurrent": peak_running,
        "avg_concurrent": avg_concurrent,
        "saturation_seconds": saturation_seconds,
        "saturation_pct": (
            (saturation_seconds / window_seconds * 100) if window_seconds > 0 else 0
        ),
        "peak_queue": peak_queue,
    }


_NON_GPU_WORKFLOW_HINTS = (
    "lint",
    "deploy",
    "release",
    "publish",
    "docs",
    "doc",
    "mintlify",
    "runner utilization",  # this very script
    "tag-and-rerun",
    "auto",  # auto-merge etc.
    "label",
    "stale",
    "dependabot",
    "codeql",
    # Pure API-bookkeeping workflows that fire on every PR event. "PR
    # States" alone is ~25% of all runs on a busy day; none of these ever
    # dispatch to a self-hosted runner.
    "pr states",
    "slash command",
    "cancel",  # cancel-unfinished-pr-tests, cancel-pr-workflows-on-close
    "model inventory",
)

# These high-volume metadata workflows only run on ubuntu-latest, and not every
# run ends within the short-run gate below. Match paths, not PR-controlled run
# titles: a GPU test can mention either workflow name.
_HOSTED_ONLY_WORKFLOW_PATHS = {
    ".github/workflows/pr-check-comment.yml",
    ".github/workflows/pr-title.yml",
}


def percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[int(round((len(ordered) - 1) * p))]


def queue_timeline(
    jobs: list[dict],
    window_start: datetime,
    window_end: datetime,
    bucket_minutes: int = 60,
) -> list[dict]:
    """Per-bucket queue backlog and wait p90, for the Lark timeline card.

    `backlog` is the sweep-line counter calculate_concurrency_metrics reduces
    to a single peak, kept per bucket; `p90_wait_min` covers only the jobs
    picked up inside the bucket, so a bucket can show a deep backlog and no
    p90 at all.
    """
    # Buckets start on the hour so the x-axis labels mean what they say. The
    # partly-covered hour window_start lands in is dropped rather than reported
    # short; on a 24h window it would also repeat the last bucket's label.
    bucket = timedelta(minutes=bucket_minutes)
    origin = window_start.replace(minute=0, second=0, microsecond=0)
    if origin < window_start:
        origin += bucket
    starts = []
    t = origin
    while t < window_end:
        starts.append(t)
        t += bucket
    if not starts:
        return []
    peaks = [0] * len(starts)

    def bucket_index(when: datetime) -> int:
        """Bucket `when` falls in. Callers drop anything before origin."""
        offset = (when - origin).total_seconds() // (bucket_minutes * 60)
        return min(len(starts) - 1, int(offset))

    events = []
    for job in jobs:
        created_at, queue_end = job.get("created_at"), job.get("queue_end")
        if not created_at or not queue_end or created_at >= queue_end:
            continue
        if queue_end < window_start or created_at > window_end:
            continue
        events.append((max(created_at, window_start), 1))
        events.append((min(queue_end, window_end), -1))
    # Level between two events applies to every bucket the gap spans, so a
    # backlog that persists without any event still shows in later buckets.
    events.sort(key=lambda e: (e[0], e[1] == 1))
    current, prev_time = 0, window_start
    for event_time, delta in events + [(window_end, 0)]:
        if current > 0 and event_time > prev_time and event_time >= origin:
            first = bucket_index(max(prev_time, origin))
            for i in range(first, bisect_left(starts, event_time)):
                peaks[i] = max(peaks[i], current)
        current += delta
        prev_time = event_time

    waits: list[list[float]] = [[] for _ in starts]
    for job in jobs:
        start = job.get("start")
        if start is None or start < origin or start > window_end:
            continue
        waits[bucket_index(start)].append(job["queue_time"])
    return [
        {
            "start": starts[i].strftime("%Y-%m-%dT%H:%M:%SZ"),
            "backlog": peaks[i],
            "started": len(waits[i]),
            "p90_wait_min": (percentile(waits[i], 0.9) or 0.0) / 60,
        }
        for i in range(len(starts))
    ]


def _likely_no_gpu_jobs(workflow_name: str, workflow_path: str = "") -> bool:
    """Heuristic: skip per-run job-fetch for workflows that don't dispatch
    to self-hosted GPU runners. The GH API rate limit is the bottleneck on
    busy 24h windows where ~18k workflow runs fire — but only a fraction
    of those (pr-test, nightly-test, pr-test-*kernel, etc.) actually run
    on GPU runners. Skipping the bookkeeping/docs/lint/release runs cuts
    the API call budget roughly in half.
    """
    if workflow_path in _HOSTED_ONLY_WORKFLOW_PATHS:
        return True
    if not workflow_name:
        return False
    n = workflow_name.lower()
    return any(h in n for h in _NON_GPU_WORKFLOW_HINTS)


def calculate_utilization(
    repo: str,
    hours: float = 24,
    runner_filter: str = None,
    lookback_hours: float = None,
    job_name_filter: str = None,
):
    """Calculate runner utilization metrics.

    `lookback_hours` extends the run *listing* (not the analysis window)
    back before the window start. Under queue backlog, jobs execute hours
    after their run is created, so the busy time observed inside the window
    largely belongs to runs created before it — measured at ~33h of
    in-window busy time from pre-window runs on one saturated 4-host pool.
    Busy intervals are clamped to the window, so the lookback only restores
    missing numerator; it never inflates it.
    """
    fetch_start = datetime.now(timezone.utc)
    if lookback_hours is None:
        lookback_hours = min(12.0, hours / 2)
    window_start_precheck = fetch_start - timedelta(hours=hours)
    since = fetch_start - timedelta(hours=hours + lookback_hours)

    print(
        f"Fetching workflow runs from last {hours}h "
        f"(+{lookback_hours:.1f}h lookback for long-queued jobs)..."
    )
    all_runs, truncated = get_workflow_runs(repo, since)

    runs = []
    skipped_non_gpu = 0
    skipped_lookback = 0
    for r in all_runs:
        # Skipped/unapproved runs, and first attempts of any event that finished
        # within a minute (gate jobs on ubuntu-latest), never touch a
        # self-hosted runner. Dispatched and scheduled runs (e.g. rerun-test)
        # go straight to a GPU runner, so they are always fetched.
        if (
            _likely_no_gpu_jobs(r.get("name", ""), r.get("path", ""))
            or r.get("conclusion") in ("skipped", "action_required")
            or (
                r.get("event") not in ("workflow_dispatch", "schedule")
                and r.get("status") == "completed"
                and r.get("run_attempt") == 1
                and parse_time(r["updated_at"]) - parse_time(r["run_started_at"])
                < timedelta(minutes=1)
            )
        ):
            skipped_non_gpu += 1
            continue
        created_at = parse_time(r.get("created_at"))
        if created_at and created_at < window_start_precheck:
            # Lookback region: only runs that were still active at the
            # window start can contribute in-window busy time. A completed
            # run whose last update predates the window finished before it
            # — skip the (expensive) per-run job fetch. In-flight runs are
            # always kept: their updated_at can be stale while a job is
            # still running.
            updated_at = parse_time(r.get("updated_at"))
            if (
                r.get("status") == "completed"
                and updated_at
                and updated_at < window_start_precheck
            ):
                skipped_lookback += 1
                continue
        runs.append(r)
    print(
        f"Found {len(all_runs)} workflow runs "
        f"({skipped_non_gpu} skipped as non-GPU: docs/lint/release/etc.; "
        f"{skipped_lookback} lookback runs skipped as finished pre-window)"
    )

    # If the run listing was truncated (newest-first), the oldest part of
    # the window has no data. Shrink the analysis window to what the data
    # actually covers so busy time isn't divided by capacity-hours we never
    # observed — that's exactly the bug that made saturated pools report
    # single-digit utilization.
    coverage_hours = hours
    if truncated and all_runs:
        oldest_created = min(
            parse_time(r["created_at"]) for r in all_runs if r.get("created_at")
        )
        coverage_hours = min(
            hours,
            (datetime.now(timezone.utc) - oldest_created).total_seconds() / 3600,
        )
        print(
            f"Shrinking analysis window: {coverage_hours:.1f}h covered of "
            f"{hours}h requested."
        )

    # Try to get online runners from API
    print("Fetching online runners...")
    runners = get_runners(repo, online_only=True)

    # Build label -> set of online runner names from API
    api_label_runners = defaultdict(set)
    if runners:
        for runner in runners:
            for label in runner.get("labels", []):
                label_name = label.get("name", "")
                if label_name not in DEFAULT_LABELS_TO_IGNORE:
                    api_label_runners[label_name].add(runner["name"])
        print(f"Got {len(runners)} online runners from API")
    else:
        print("No runner API access, will use observed runners from job data")

    # Track runners seen in jobs (for labels not in API or when API unavailable)
    job_label_runners = defaultdict(set)
    label_jobs = defaultdict(list)  # label -> list of job_info
    # Per-host accumulation: each physical machine appears once regardless of
    # how many overlapping labels it advertises. This is what we use for the
    # "Per Host Utilization" section (the source-of-truth view).
    host_jobs = defaultdict(list)  # runner_name -> list of job_info
    host_labels = defaultdict(set)  # runner_name -> set of labels it ran jobs under

    # Fetch jobs for all runs in parallel. Cap concurrency lower than the
    # GH API secondary rate-limit threshold to avoid bursts that silently
    # drop runs even with retries.
    total_runs = len(runs)
    print(f"Fetching jobs for {total_runs} runs in parallel...")

    def fetch_jobs_for_run(run):
        """Fetch jobs for a single run.

        Returns (run_id, jobs, error_msg). `error_msg` is None on success.
        We surface failures rather than silently dropping the run so the
        caller can report how many runs' jobs are missing — silently
        dropping previously caused 4-gpu-b200 (and every other label) to
        report wildly different numbers depending on transient API hiccups.
        """
        try:
            return (run["id"], get_jobs_for_run(repo, run["id"]), None)
        except Exception as e:
            return (run["id"], None, str(e)[:200])

    all_jobs = []
    failed_runs = []
    # Concurrency=4 with longer retry budget keeps us well below the GH
    # API secondary rate-limit threshold (~10 req/s). On a 24h window
    # with ~1500 GPU-relevant runs (post-filter), this completes in ~5
    # min and almost never hits the rate limit.
    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = [executor.submit(fetch_jobs_for_run, run) for run in runs]
        completed = 0
        for future in as_completed(futures):
            completed += 1
            if completed % 100 == 0:
                print(
                    f"Fetched jobs for {completed}/{total_runs} runs "
                    f"({len(failed_runs)} failed so far)..."
                )
            run_id, jobs, err = future.result()
            if err:
                failed_runs.append((run_id, err))
            elif jobs:
                all_jobs.extend(jobs)

    if job_name_filter:
        import re as _re_jnf

        _jnf = _re_jnf.compile(job_name_filter, _re_jnf.IGNORECASE)
        n_before = len(all_jobs)
        all_jobs = [j for j in all_jobs if _jnf.search(j.get("name") or "")]
        print(
            f"Job-name filter {job_name_filter!r}: kept "
            f"{len(all_jobs)}/{n_before} jobs — utilization below reads as "
            f"the share of each pool consumed by the matching jobs."
        )

    print(f"Processing {len(all_jobs)} jobs...")
    if failed_runs:
        print(
            f"WARNING: {len(failed_runs)}/{total_runs} runs failed to fetch "
            f"after retries. Utilization will be undercounted. "
            f"First few errors:"
        )
        for rid, err in failed_runs[:5]:
            print(f"  run {rid}: {err}")
    fetch_failure_pct = len(failed_runs) / total_runs * 100 if total_runs > 0 else 0

    # `now` anchors the wait of jobs that are still queued or running. It is
    # captured once so every in-flight job is measured against a single
    # reference (matches window_end below to within processing time).
    now = datetime.now(timezone.utc)
    window_seconds = coverage_hours * 3600
    window_end = now
    window_start = window_end - timedelta(hours=coverage_hours)

    all_job_infos = []  # one entry per job (deduped across labels) for detail views
    seen_fingerprints = set()
    for job in all_jobs:
        # Re-run attempts carry over the completed jobs they did NOT re-run
        # as brand-new job records: a different job id but identical
        # name/runner/timestamps. `filter=all` returns every attempt, so on
        # rerun-heavy days each carried-over job was double-counted —
        # inflating busy time to ~110% on saturated hosts and padding the
        # pass counts. Job ids differ, so dedup by execution fingerprint.
        fp = carried_over_fingerprint(job)
        if fp is not None:
            if fp in seen_fingerprints:
                continue
            seen_fingerprints.add(fp)
        job_info = classify_job(job, now)
        if job_info is None:
            continue
        # Lookback runs bring in jobs that finished before the window even
        # started. They can't contribute clamped busy time and would only
        # pollute job counts / queue stats — drop them. A job is entirely
        # pre-window when both its busy interval and its queue wait ended
        # before window_start.
        latest_activity = max(
            t for t in (job_info["end"], job_info["queue_end"]) if t is not None
        )
        if latest_activity < window_start:
            continue
        all_job_infos.append(job_info)
        runner_name = job_info["runner_name"]

        # Per-host busy time only applies to jobs that actually occupied a
        # runner (ran or still running); a still-queued job has no host yet.
        if job_info["start"] is not None and runner_name:
            host_jobs[runner_name].append(job_info)

        for label in job_info["labels"]:
            if runner_name:
                job_label_runners[label].add(runner_name)
                host_labels[runner_name].add(label)
            label_jobs[label].append(job_info)

    # Merge API runners and job-observed runners
    # Prefer API count (online runners) when available
    # Include labels seen only on still-queued jobs (no online runner, no
    # completed job under them yet) so a fully-backed-up pool still reports.
    all_labels = (
        set(api_label_runners.keys())
        | set(job_label_runners.keys())
        | set(label_jobs.keys())
    )

    # Filter labels if specified
    if runner_filter:
        all_labels = {lbl for lbl in all_labels if runner_filter in lbl}

    print(f"Tracking {len(all_labels)} runner labels: {sorted(all_labels)}")

    # Per-host window-clamped busy time (each physical machine counted once).
    # This is the source of truth for how loaded each host actually is.
    # Busy time is the length of the UNION of the host's job intervals, not
    # their sum: a named runner executes one job at a time, so overlapping
    # records (e.g. an orphaned job stuck reporting in_progress while the
    # host serves new jobs) are API artifacts. Summing them pushed saturated
    # hosts to ~110% utilization; the union caps every host at 100%.
    host_busy_seconds = {}
    for host, jobs in host_jobs.items():
        intervals = []
        for j in jobs:
            cs = max(j["start"], window_start)
            ce = min(j["end"], window_end)
            if ce > cs:
                intervals.append((cs, ce))
        host_busy_seconds[host] = union_seconds(intervals)

    results = []
    for label in sorted(all_labels):
        # Hosts to attribute to this label = union of currently-online
        # runners advertising the label PLUS hosts that actually ran a
        # job under it during the window. The union catches hosts that
        # went offline mid-window (their busy time is still real
        # capacity consumed) and hosts that came online late.
        hosts = api_label_runners.get(label, set()) | job_label_runners.get(
            label, set()
        )
        num_runners = len(hosts) if hosts else 1

        # Pool busy time: sum of busy time across the hosts that could
        # serve this label, regardless of which sibling label actually
        # dispatched the job. This is the right denominator/numerator for
        # asking "how saturated is the underlying hardware that this
        # label depends on?" — sibling labels (e.g. `4-gpu-b200` and
        # `4-gpu-b200-low-disk`) compete for the same physical machines,
        # so their busy time should not be double-counted into separate
        # capacity buckets.
        active_seconds = sum(host_busy_seconds.get(h, 0.0) for h in hosts)
        capacity_seconds = num_runners * window_seconds
        utilization = (
            (active_seconds / capacity_seconds * 100) if capacity_seconds > 0 else 0
        )

        # Job count + queue stats stay label-specific (only jobs that
        # were dispatched under THIS label).
        jobs = label_jobs.get(label, [])
        queue_times = [j["queue_time"] for j in jobs if j["queue_time"] > 0]
        avg_queue = sum(queue_times) / len(queue_times) if queue_times else 0
        max_queue = max(queue_times) if queue_times else 0
        # Outcome breakdown for this label (pass/fail/cancel/running/queued).
        status_counts = dict(Counter(j["status"] for j in jobs))

        # Concurrency / saturation / queue-depth metrics. Use observed
        # peak as effective capacity if it's lower than the API count
        # (e.g. for autoscaling pools where most listeners sit idle).
        conc_initial = calculate_concurrency_metrics(
            jobs, window_start, window_end, num_runners
        )
        effective_runners = (
            min(num_runners, conc_initial["peak_concurrent"]) or num_runners
        )
        if effective_runners < num_runners and effective_runners > 0:
            conc = calculate_concurrency_metrics(
                jobs, window_start, window_end, effective_runners
            )
        else:
            conc = conc_initial

        results.append(
            {
                "label": label,
                "num_runners": num_runners,
                "effective_runners": effective_runners,
                "num_jobs": len(jobs),
                "total_active_hours": active_seconds / 3600,
                "utilization_pct": utilization,
                "avg_queue_min": avg_queue / 60,
                "max_queue_min": max_queue / 60,
                "peak_concurrent": conc_initial["peak_concurrent"],
                "avg_concurrent": conc["avg_concurrent"],
                "saturation_hours": conc["saturation_seconds"] / 3600,
                "saturation_pct": conc["saturation_pct"],
                "peak_queue": conc["peak_queue"],
                "status_counts": status_counts,
                "queue_timeline": queue_timeline(jobs, window_start, window_end),
            }
        )

    # Per-job detail (deduped across labels), longest waits first, for the
    # links + status section of the report.
    longest_waits = sorted(all_job_infos, key=lambda j: j["queue_time"], reverse=True)
    return results, fetch_failure_pct, longest_waits, coverage_hours


def format_report(
    results: list[dict],
    hours: float,
    fetch_failure_pct: float = 0.0,
    longest_waits: list = None,
    top_n: int = 20,
    coverage_hours: float = None,
    stopped_for_quota: bool = False,
) -> str:
    """One compact summary table — original schema, fixed columns.

    Active (hrs) and Utilization now reflect the actual host pool's
    busy time (sum across all jobs on the hosts that advertise this
    label, regardless of which sibling label dispatched them). This
    makes the column meaningful for shared host pools — e.g.
    `4-gpu-b200` and `4-gpu-b200-low-disk` both consume the same
    physical hosts, so their utilization now reflects real hardware
    saturation instead of being divided across labels.
    """
    if coverage_hours is None:
        coverage_hours = hours
    lines = [
        "# Runner Utilization Report",
        "",
        f"**Time window:** Last {coverage_hours:.1f} hours · "
        f"**Generated:** {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
        "",
    ]
    if stopped_for_quota:
        # Covers the case the other warnings miss: a stop before any run
        # was listed leaves an empty table with full coverage and no
        # failed fetches.
        lines.append(
            "⚠️ **Quota warning**: the scan stopped early to leave the "
            "shared GitHub API quota to CI jobs. The numbers below cover "
            "only what was fetched before then, which may be nothing."
        )
        lines.append("")
    if coverage_hours < hours - 0.05:
        lines.append(
            f"⚠️ **Coverage warning**: the run listing hit the API safety "
            f"cap, so only the most recent {coverage_hours:.1f}h of the "
            f"requested {hours:.0f}h window is covered. All metrics below "
            f"are computed over the covered {coverage_hours:.1f}h."
        )
        lines.append("")
    if fetch_failure_pct > 1.0:
        lines.append(
            f"⚠️ **Data completeness warning**: {fetch_failure_pct:.0f}% of "
            f"GPU-relevant workflow runs failed to fetch jobs after retries "
            f"(GH API rate limit). Active hours and utilization below are "
            f"under-counted by approximately this fraction."
        )
        lines.append("")
    lines.extend(
        [
            "| Label | Runners | Jobs | Active (hrs) | Utilization | Avg Queue | Max Queue | Status |",
            "|-------|---------|------|--------------|-------------|-----------|-----------|--------|",
        ]
    )
    for r in results:
        bar = "█" * int(r["utilization_pct"] / 10) + "░" * (
            10 - int(r["utilization_pct"] / 10)
        )
        lines.append(
            f"| {r['label']} | {r['num_runners']} | {r['num_jobs']} | "
            f"{r['total_active_hours']:.1f} | "
            f"{r['utilization_pct']:.1f}% {bar} | "
            f"{r['avg_queue_min']:.1f}m | {r['max_queue_min']:.1f}m | "
            f"{format_status_counts(r.get('status_counts', {}))} |"
        )

    # Longest queue waits — links to the actual jobs, with live status, so the
    # worst waits (including jobs still queued/running right now) are one click
    # away. This is the detail behind the Max Queue column.
    waits = [j for j in (longest_waits or []) if j.get("queue_time", 0) > 0][:top_n]
    if waits:
        lines.extend(
            [
                "",
                f"## Longest Queue Waits (top {len(waits)})",
                "",
                "| Wait | Status | Label | Job |",
                "|------|--------|-------|-----|",
            ]
        )
        for j in waits:
            status = j.get("status", "")
            emoji = STATUS_EMOJI.get(status, "")
            label = ", ".join(j.get("labels", [])) or "—"
            name = j.get("job_name", "job")
            url = j.get("html_url", "")
            job_cell = f"[{name}]({url})" if url else name
            lines.append(
                f"| {j['queue_time'] / 60:.0f}m | {emoji} {status} | "
                f"{label} | {job_cell} |"
            )

    # Concurrency Analysis section
    lines.extend(
        [
            "",
            "## Concurrency Analysis",
            "",
            "| Label | Runners (API/Effective) | Peak Concurrent | Avg Concurrent | Saturation Time | Peak Queue |",
            "|-------|-------------------------|-----------------|----------------|-----------------|------------|",
        ]
    )
    for r in results:
        effective = r["effective_runners"]
        avg_pct = (r["avg_concurrent"] / effective * 100) if effective > 0 else 0
        runner_str = (
            f"{r['num_runners']}/{effective}"
            if effective != r["num_runners"]
            else str(r["num_runners"])
        )
        lines.append(
            f"| {r['label']} | {runner_str} | "
            f"{r['peak_concurrent']} | "
            f"{r['avg_concurrent']:.1f} ({avg_pct:.0f}%) | "
            f"{r['saturation_hours']:.1f}h ({r['saturation_pct']:.0f}%) | "
            f"{r['peak_queue']} jobs |"
        )

    # Recommendations
    lines.extend(["", "## Recommendations", ""])
    has_recs = False
    for r in results:
        label = r["label"]
        sat_pct = r["saturation_pct"]
        peak_q = r["peak_queue"]
        effective = r["effective_runners"]
        avg_pct = (r["avg_concurrent"] / effective * 100) if effective > 0 else 0
        if sat_pct > 50 or peak_q > 5:
            lines.append(
                f"⚠️ **{label}**: High saturation ({sat_pct:.0f}%) "
                f"with queue buildup ({peak_q} jobs). Consider adding runners."
            )
            has_recs = True
        elif sat_pct > 20 or peak_q > 0:
            lines.append(
                f"📊 **{label}**: Moderate saturation ({sat_pct:.0f}%), "
                f"peak queue {peak_q} jobs. Monitor for trends."
            )
            has_recs = True
        elif avg_pct < 30 and r["num_jobs"] > 0:
            lines.append(
                f"💡 **{label}**: Low average utilization ({avg_pct:.0f}%). "
                f"Runner pool may be oversized."
            )
            has_recs = True
        else:
            lines.append(f"✓ **{label}**: Healthy utilization with minimal queueing.")
    if not has_recs and results:
        lines.append("All runner pools have healthy utilization.")

    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Generate runner utilization report")
    parser.add_argument("--repo", default="sgl-project/sglang", help="GitHub repo")
    parser.add_argument(
        "--hours", type=float, default=24, help="Time window in hours (fractional ok)"
    )
    parser.add_argument(
        "--lookback-hours",
        type=float,
        default=None,
        help=(
            "How far before the window to list runs whose long-queued jobs "
            "may still execute inside it (default: min(12, hours/2))"
        ),
    )
    parser.add_argument(
        "--filter", type=str, help="Filter runner labels (e.g., '5090', 'h200')"
    )
    parser.add_argument(
        "--job-name-filter",
        type=str,
        help=(
            "Regex; only jobs whose NAME matches are counted (e.g. "
            "'multimodal|diffusion'). Utilization then reads as the share "
            "of each pool consumed by the matching jobs."
        ),
    )
    parser.add_argument("--output", type=str, help="Output file (default: stdout)")
    parser.add_argument(
        "--queue-series-out",
        type=str,
        help="Write the per-label hourly queue series as JSON (for the Lark card)",
    )
    parser.add_argument(
        "--quota-reserve",
        type=float,
        default=0.4,
        help=(
            "Share of the API quota to leave for CI jobs, which use the same "
            "installation token. The scan pauses or stops below it (0 disables)"
        ),
    )
    parser.add_argument(
        "--quota-max-wait-minutes",
        type=float,
        default=120,
        help=(
            "Total time the scan may pause for the quota to reset. The quota "
            "resets hourly, so the default covers two full resets"
        ),
    )
    args = parser.parse_args()

    global _quota_reserve
    if args.quota_reserve > 0:
        _quota_reserve = QuotaReserve(
            args.quota_reserve, args.quota_max_wait_minutes * 60
        )

    results, fetch_failure_pct, longest_waits, coverage_hours = calculate_utilization(
        args.repo,
        args.hours,
        args.filter,
        lookback_hours=args.lookback_hours,
        job_name_filter=args.job_name_filter,
    )
    title_suffix = (
        f" — jobs matching {args.job_name_filter!r} only"
        if args.job_name_filter
        else ""
    )
    report = format_report(
        results,
        args.hours,
        fetch_failure_pct,
        longest_waits=longest_waits,
        coverage_hours=coverage_hours,
        stopped_for_quota=_quota_reserve is not None and _quota_reserve.stopped,
    )
    if args.job_name_filter:
        report = report.replace(
            "# Runner Utilization Report",
            "# Runner Utilization Report" + title_suffix,
            1,
        )

    if args.queue_series_out:
        # Every bucket carries its own start, so the window needs no separate
        # field -- and cannot drift from the one calculate_utilization used.
        series = {
            "bucket_minutes": 60,
            "labels": {r["label"]: r["queue_timeline"] for r in results},
        }
        with open(args.queue_series_out, "w") as f:
            json.dump(series, f)
        print(f"Queue series written to {args.queue_series_out}")

    if args.output:
        with open(args.output, "w") as f:
            f.write(report)
        print(f"Report written to {args.output}")
    else:
        print(report)

    # Also write to GITHUB_STEP_SUMMARY if available
    summary_file = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary_file:
        with open(summary_file, "a") as f:
            f.write(report)


if __name__ == "__main__":
    main()
