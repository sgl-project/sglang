#!/usr/bin/env python3
"""
SGLang CI Auto Bisect

Fetches recent scheduled runs of one workflow (default: Nvidia PR Test),
identifies consistently failing tests, and calls Claude to classify each as
regression/flaky/hardware/environment.

Self-contained: does its own lightweight GitHub API analysis instead of running
the full ci_failures_analysis.py, keeping API usage to ~30-40 calls.

Usage:
    python ci_auto_bisect.py \
        --github-token $GITHUB_TOKEN \
        --anthropic-api-key $ANTHROPIC_API_KEY \
        --output bisect_results.json \
        --max-failures 10 \
        [--workflow-file pr-test-xpu.yml --hardware "Intel XPU"]
"""

import argparse
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import time
import zipfile
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import anthropic
import requests

REPO = "sgl-project/sglang"
GITHUB_API = "https://api.github.com"

# Claude model to use
CLAUDE_MODEL = "claude-sonnet-4-6"

# Path to the bisect skill definition (relative to repo root)
BISECT_SKILL_PATH = ".claude/skills/sglang-bisect-ci-regression/SKILL.md"

# Jobs to exclude from analysis (administrative/setup, not actual tests)
EXCLUDED_JOBS = [
    "check-changes",
    "pr-test-finish",
    "call-gate",
    "pr-gate",
    "check-all-jobs",
]

# Number of recent scheduled runs to analyze
SCHEDULED_RUN_LIMIT = 6
# XPU runs every 3h, so 6 runs is only 18h; 16 runs keeps ~2 days of history
SCHEDULED_RUN_LIMITS = {"pr-test-xpu.yml": 16}

# Verdict memory: earlier bisect runs' results artifacts are read back, so a failure
# that keeps failing with the same error keeps its first verdict after its last pass
# leaves the window.
BISECT_WORKFLOW_FILE = "ci-auto-bisect.yml"
BISECT_ARTIFACT_FILE = "bisect_results.json"
MEMORY_LOOKBACK_RUNS = 10

# git resolves pathspecs against the cwd and the workflow runs this script from
# scripts/ci_monitor, so every git call runs from the repo root.
REPO_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
)

# A failure in a job step matching this, with no test step failing, is infrastructure
# (dependency install, container, checkout), not a code regression.
_INFRA_STEP_RE = re.compile(
    r"install|set ?up|checkout|pull|docker|container|cache|download|login|clean",
    re.IGNORECASE,
)
_RUNNER_LOST_RE = re.compile(
    r"The runner has received a shutdown signal|lost communication with the server"
    r"|No space left on device"
)
_STEP_TIMEOUT_RE = re.compile(r"The action '([^']+)' has timed out after (\d+) minutes")
# Network/registry errors; a plain install error can be a broken dependency in the PR
_NETWORK_ERROR_RE = re.compile(
    r"Could not resolve host|Temporary failure in name resolution|Connection reset by peer"
    r"|Connection timed out|Read timed out|TLS handshake timeout|toomanyrequests"
    r"|HTTP (?:status )?(?:429|50[234])|50[234] (?:Bad Gateway|Service Unavailable|Gateway Time-?out)",
    re.IGNORECASE,
)

# Identifiers named in a Python error; `git log -S` finds the commit that changed them.
_ERROR_IDENT_RES = [
    re.compile(r"has no attribute '(\w+)'"),
    re.compile(r"cannot import name '(\w+)'"),
    re.compile(r"unexpected keyword argument '(\w+)'"),
    re.compile(r"required (?:positional|keyword-only) arguments?: '(\w+)'"),
    re.compile(r"name '(\w+)' is not defined"),
    re.compile(r"No module named '([\w.]+)'"),
]

# Default scheduled workflow and the hardware label passed to Claude
DEFAULT_WORKFLOW_FILE = "pr-test.yml"
DEFAULT_HARDWARE = "Nvidia"

# Compiled regex for stripping ANSI escape codes from CI logs
_ANSI_ESCAPE_RE = re.compile(r"\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])")

# GitHub job-log line prefix, e.g. "2026-11-19T17:41:00.2402142Z "
_LOG_TIMESTAMP_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T[\d:.]+Z ", re.MULTILINE)
# Diffusion pytest_runner retries a pytest session up to 7 times, then prints this tail
_PYTEST_ATTEMPT_RE = re.compile(r"^Starting pytest attempt \d+/\d+", re.MULTILINE)
_PYTEST_TAIL_MARKER = "Pytest Tail Summary"
_PYTEST_SUMMARY_HEADER_RE = re.compile(r"^=+ short test summary info =+$")
_PYTEST_RESULT_RE = re.compile(r"^(?:FAILED|ERROR) (\S+?\.py(?:::.+?)?)(?: - .*)?$")
_PYTEST_STATS_RE = re.compile(r"^=+ (.*\bin [\d.]+s\b.*?) =+$")


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass
class FailureTarget:
    """A single test failure that needs bisection analysis."""

    job_name: str
    test_file: str
    hardware: str
    current_streak: int
    first_failure_sha: str
    last_failure_sha: str
    first_failure_date: str
    last_failure_date: str
    first_failure_job_url: str
    last_failure_job_url: str
    first_failure_job_id: Optional[int]
    last_failure_job_id: Optional[int]
    recent_run_statuses: List[str] = field(default_factory=list)
    test_streak: int = 0
    test_total_failures: int = 0
    # pytest node ID ("file.py::Class::test[param]"); empty for file-level failures
    test_id: str = ""
    # Newest passing run before the streak; the regression landed after it
    last_pass_sha: str = ""
    # Steps that failed in the most recent failing job
    failed_steps: List[str] = field(default_factory=list)

    @property
    def test_label(self) -> str:
        return self.test_id or self.test_file


@dataclass
class BisectionContext:
    """All gathered context for a single bisection."""

    target: FailureTarget
    commits_between: List[str] = field(default_factory=list)
    error_signature: str = ""
    runner_correlation: Dict = field(default_factory=dict)
    candidate_commits: List[str] = field(default_factory=list)
    # identifier from the error -> commits in range that added or removed it
    pickaxe_commits: Dict[str, List[str]] = field(default_factory=dict)


@dataclass
class BisectionResult:
    """Claude's analysis result for a single failure."""

    target: FailureTarget
    classification: str = "unknown"
    confidence: str = "low"
    suspected_commit: Optional[str] = None
    suspected_pr: Optional[int] = None
    evidence_summary: str = ""
    recommended_fix: str = ""
    raw_response: str = ""
    tokens_used: int = 0
    # Set when the verdict came from an earlier bisect run with the same error
    reused_from: str = ""


# ---------------------------------------------------------------------------
# Focused GitHub API analysis (scheduled runs of one workflow)
# ---------------------------------------------------------------------------


def _gh_headers(token: str) -> Dict[str, str]:
    return {
        "Authorization": f"token {token}",
        "Accept": "application/vnd.github.v3+json",
    }


def _gh_get(url: str, token: str, params: Optional[dict] = None) -> Optional[dict]:
    """Make a GitHub API GET request. Raises on auth/permission errors."""
    try:
        resp = requests.get(url, headers=_gh_headers(token), params=params, timeout=30)
        if resp.status_code in (401, 403):
            raise RuntimeError(
                f"GitHub API auth/permission error ({resp.status_code}) "
                f"for {url}: {resp.text[:200]}"
            )
        resp.raise_for_status()
        return resp.json()
    except requests.RequestException as e:
        print(f"  ERROR: GitHub API request failed for {url}: {e}")
        raise


def _gh_get_all_pages(
    url: str, token: str, params: Optional[dict] = None
) -> List[dict]:
    """Fetch all pages for a paginated GitHub API endpoint. Raises on auth errors."""
    all_items = []
    current_params = dict(params or {})
    current_url: Optional[str] = url

    while current_url:
        resp = requests.get(
            current_url,
            headers=_gh_headers(token),
            params=current_params,
            timeout=30,
        )
        if resp.status_code in (401, 403):
            raise RuntimeError(
                f"GitHub API auth/permission error ({resp.status_code}): "
                f"{resp.text[:200]}"
            )
        resp.raise_for_status()
        data = resp.json()
        items = data.get("jobs", data.get("workflow_runs", []))
        all_items.extend(items)

        # Follow pagination
        link = resp.headers.get("Link", "")
        next_url = None
        for part in link.split(", "):
            if 'rel="next"' in part:
                next_url = part.split(";")[0].strip("<>")
                break
        current_url = next_url
        current_params = {}  # params are in the URL for subsequent pages

    return all_items


def fetch_scheduled_runs(
    token: str, workflow_file: str = DEFAULT_WORKFLOW_FILE
) -> List[dict]:
    """Fetch recent scheduled runs of workflow_file on main. ~1 API call."""
    limit = SCHEDULED_RUN_LIMITS.get(workflow_file, SCHEDULED_RUN_LIMIT)
    print(f"Fetching {limit} recent scheduled {workflow_file} runs...")
    url = f"{GITHUB_API}/repos/{REPO}/actions/workflows/{workflow_file}/runs"
    data = _gh_get(url, token, {"event": "schedule", "per_page": limit})
    if not data:
        return []
    runs = data.get("workflow_runs", [])
    print(f"  Found {len(runs)} runs")
    return runs


def fetch_jobs_for_run(run_id: int, token: str) -> List[dict]:
    """Fetch all jobs for a workflow run, handling pagination. ~1-2 API calls."""
    url = f"{GITHUB_API}/repos/{REPO}/actions/runs/{run_id}/jobs"
    return _gh_get_all_pages(url, token, {"per_page": 100})


def fetch_job_logs(job_id: int, token: str, max_chars: int = 2000000) -> str:
    """Fetch logs for a specific job. 1 API call. Returns empty string on failure."""
    if not job_id:
        return ""
    try:
        url = f"{GITHUB_API}/repos/{REPO}/actions/jobs/{job_id}/logs"
        resp = requests.get(
            url, headers=_gh_headers(token), timeout=60, allow_redirects=True
        )
        if resp.status_code == 200:
            text = resp.text
            return text[-max_chars:] if len(text) > max_chars else text
        print(f"  Warning: Log fetch for job {job_id} returned HTTP {resp.status_code}")
    except requests.RequestException as e:
        print(f"  Warning: Failed to fetch logs for job {job_id}: {e}")
    return ""


def parse_test_summary(logs: str) -> Optional[Dict]:
    """Parse the test summary block from job logs.

    Returns dict with passed/total counts and list of failed tests,
    or None if no summary found.
    """
    # Strip ANSI escape codes
    logs = _ANSI_ESCAPE_RE.sub("", logs)

    summary_match = re.search(r"Test Summary:\s*(\d+)/(\d+)\s*passed", logs)
    if not summary_match:
        pytest_summary = parse_pytest_summary(logs)
        if pytest_summary and pytest_summary["failed_tests"]:
            return pytest_summary
        # Try to find the last running test (timeout scenario)
        last_test = _find_last_running_test(logs)
        if last_test:
            return {"passed": 0, "total": 0, "failed_tests": [last_test]}
        return None

    try:
        passed = int(summary_match.group(1))
        total = int(summary_match.group(2))
    except (ValueError, TypeError):
        return None

    failed_tests = []
    failed_section_match = re.search(
        r".?\s*FAILED:\s*\n(.*?)(?:={10,}|$)", logs, re.DOTALL
    )
    if failed_section_match:
        for match in re.finditer(r"(\S+\.py)", failed_section_match.group(1)):
            full_path = match.group(1)
            test_file = full_path.split("/")[-1] if "/" in full_path else full_path
            failed_tests.append({"test_file": test_file, "full_path": full_path})

    return {"passed": passed, "total": total, "failed_tests": failed_tests}


def _final_pytest_blocks(logs: str) -> List[List[str]]:
    """Return the lines after each final pytest "short test summary info" header.

    With diffusion retry markers, only the last block of each session's final
    attempt counts; without them, every block is its own session's result.
    """
    starts = [m.start() for m in _PYTEST_ATTEMPT_RE.finditer(logs)]
    if starts:
        bounds = starts + [len(logs)]
        attempts = [logs[a:b] for a, b in zip(bounds, bounds[1:])]
        attempts = [
            text
            for i, text in enumerate(attempts)
            if _PYTEST_TAIL_MARKER in text or i == len(attempts) - 1
        ]
    else:
        attempts = [logs]

    blocks = []
    for text in attempts:
        lines = text.splitlines()
        headers = [i for i, l in enumerate(lines) if _PYTEST_SUMMARY_HEADER_RE.match(l)]
        if starts:
            # A passing final attempt has no header; keep it for the stats line
            headers = headers[-1:] or [-1]
        blocks.extend(lines[h + 1 :] for h in headers)
    return blocks


def parse_pytest_summary(logs: str) -> Optional[Dict]:
    """Parse final pytest failure summaries, keeping node IDs.

    Items that passed on a diffusion retry are not reported.
    Returns None if the log has no pytest failure summary.
    """
    logs = _LOG_TIMESTAMP_RE.sub("", _ANSI_ESCAPE_RE.sub("", logs))
    blocks = _final_pytest_blocks(logs)
    if not blocks:
        return None

    passed = total = 0
    failed_tests: List[Dict] = []
    seen = set()
    for block in blocks:
        for line in block:
            stats = _PYTEST_STATS_RE.match(line)
            if stats:
                for n, kind in re.findall(
                    r"(\d+) (passed|failed|errors?)", stats.group(1)
                ):
                    total += int(n)
                    passed += int(n) if kind == "passed" else 0
                break
            result = _PYTEST_RESULT_RE.match(line)
            if not result:
                continue
            full_path, _, rest = result.group(1).partition("::")
            test_file = full_path.rsplit("/", 1)[-1]
            test_id = f"{test_file}::{rest}" if rest else ""
            if (full_path, test_id) not in seen:
                seen.add((full_path, test_id))
                failed_tests.append(
                    {"test_file": test_file, "full_path": full_path, "test_id": test_id}
                )

    return {"passed": passed, "total": total, "failed_tests": failed_tests}


def _find_last_running_test(logs: str) -> Optional[Dict]:
    """Find the last test running before logs cut off (timeout scenarios)."""
    lines = logs.split("\n")
    test_patterns = [r"(\S+\.py)::", r"python3?\s+(\S+\.py)"]

    # Find last "server_args:" and look above it for test file
    server_args_idx = None
    for i in range(len(lines) - 1, -1, -1):
        if "server_args:" in lines[i].lower() or "server_args =" in lines[i]:
            server_args_idx = i
            break

    if server_args_idx is not None:
        for j in range(1, 11):
            line_idx = server_args_idx - j
            if line_idx >= 0:
                for pattern in test_patterns:
                    match = re.search(pattern, lines[line_idx])
                    if match:
                        full_path = match.group(1)
                        test_file = (
                            full_path.split("/")[-1] if "/" in full_path else full_path
                        )
                        if test_file.endswith(".py"):
                            return {"test_file": test_file, "full_path": full_path}
    return None


def analyze_scheduled_failures(
    token: str,
    min_streak: int = 1,
    max_failures: Optional[int] = 10,
    workflow_file: str = DEFAULT_WORKFLOW_FILE,
    hardware: str = DEFAULT_HARDWARE,
) -> Tuple[List[FailureTarget], Dict[int, str]]:
    """
    Fetch scheduled runs, analyze job/test failure streaks, return targets.

    Returns (targets, logs_cache) where logs_cache maps job_id -> log text,
    so callers can reuse fetched logs without re-fetching.

    API calls: 1 (list runs) + ~12 (jobs per run) + ~5-10 (logs for broken jobs)
    = ~20-25 total.
    """
    logs_cache: Dict[int, str] = {}

    runs = fetch_scheduled_runs(token, workflow_file)
    if not runs:
        print("No scheduled runs found")
        return [], logs_cache

    # Sort oldest-first for streak tracking
    sorted_runs = sorted(runs, key=lambda r: r.get("created_at", ""))

    # Track per-job streaks
    job_streak: Dict[str, int] = {}
    job_first_fail: Dict[str, dict] = {}
    job_last_fail: Dict[str, dict] = {}
    job_recent: Dict[str, List[str]] = {}
    job_last_pass: Dict[str, str] = {}

    print(f"\nAnalyzing {len(sorted_runs)} runs for job failure streaks...")
    api_calls = 1  # The initial list-runs call

    for run in sorted_runs:
        try:
            run_id: int = run["id"]
        except (KeyError, TypeError):
            print(f"  Warning: Skipping malformed run entry: {run}")
            continue

        head_sha = run.get("head_sha", "")[:8]
        created_at = run.get("created_at", "")
        run_url = f"https://github.com/{REPO}/actions/runs/{run_id}"

        jobs = fetch_jobs_for_run(run_id, token)
        api_calls += 1
        time.sleep(0.05)

        for job in jobs:
            name = job.get("name", "")
            if any(name.startswith(ex) for ex in EXCLUDED_JOBS) or _is_aggregator_job(
                name
            ):
                continue

            conclusion = job.get("conclusion")
            job_id = job.get("id")
            job_url = job.get("html_url", run_url)

            if name not in job_streak:
                job_streak[name] = 0
                job_recent[name] = []

            if conclusion == "failure":
                job_streak[name] += 1
                if job_streak[name] == 1:
                    job_first_fail[name] = {
                        "head_sha": head_sha,
                        "created_at": created_at,
                        "job_url": job_url,
                        "job_id": job_id,
                        "last_pass_sha": job_last_pass.get(name, ""),
                    }
                job_last_fail[name] = {
                    "head_sha": head_sha,
                    "created_at": created_at,
                    "job_url": job_url,
                    "job_id": job_id,
                    "failed_steps": [
                        s.get("name", "")
                        for s in job.get("steps") or []
                        if s.get("conclusion") == "failure"
                    ],
                }
                job_recent[name].append("❌")
            elif conclusion == "success":
                job_streak[name] = 0
                job_last_pass[name] = head_sha
                job_first_fail.pop(name, None)
                job_last_fail.pop(name, None)
                job_recent[name].append("✅")
            else:
                job_recent[name].append("⚪")

    # Find jobs with streak >= min_streak
    broken_jobs = {
        name: {
            "streak": streak,
            "first_fail": job_first_fail.get(name, {}),
            "last_fail": job_last_fail.get(name, {}),
            "recent": job_recent.get(name, [])[-10:],
        }
        for name, streak in job_streak.items()
        if streak >= min_streak
    }

    print(f"Found {len(broken_jobs)} jobs with streak >= {min_streak}")
    if not broken_jobs:
        print(f"Total GitHub API calls: {api_calls}")
        return [], logs_cache

    # For broken jobs, fetch logs and parse test-level failures
    # Only fetch logs for the MOST RECENT failure of each broken job
    print("\nFetching logs for broken jobs to identify failing tests...")
    targets = []

    for job_name, data in broken_jobs.items():
        last_fail = data["last_fail"]
        last_job_id = last_fail.get("job_id")

        test_failures = []
        if last_job_id:
            logs = fetch_job_logs(last_job_id, token)
            api_calls += 1
            if logs:
                logs_cache[last_job_id] = logs
                summary = parse_test_summary(logs)
                if summary and summary.get("failed_tests"):
                    test_failures = summary["failed_tests"]

        first_fail = data["first_fail"]

        def _make_target(test_file: str, test_id: str = "") -> FailureTarget:
            return FailureTarget(
                job_name=job_name,
                test_file=test_file,
                test_id=test_id,
                hardware=hardware,
                current_streak=data["streak"],
                first_failure_sha=first_fail.get("head_sha", ""),
                last_failure_sha=last_fail.get("head_sha", ""),
                first_failure_date=first_fail.get("created_at", ""),
                last_failure_date=last_fail.get("created_at", ""),
                first_failure_job_url=first_fail.get("job_url", ""),
                last_failure_job_url=last_fail.get("job_url", ""),
                first_failure_job_id=first_fail.get("job_id"),
                last_failure_job_id=last_fail.get("job_id"),
                recent_run_statuses=data["recent"],
                test_streak=data["streak"],
                test_total_failures=data["streak"],
                last_pass_sha=first_fail.get("last_pass_sha", ""),
                failed_steps=last_fail.get("failed_steps", []),
            )

        if test_failures:
            for tf in test_failures:
                targets.append(_make_target(tf["test_file"], tf.get("test_id", "")))
        else:
            targets.append(_make_target("<job-level>"))

        time.sleep(0.1)

    print(f"Total GitHub API calls: {api_calls}")

    # Deduplicate: same test across partitions -> keep highest streak
    # For job-level targets, include job_name to avoid collapsing distinct failures
    seen: Dict[str, FailureTarget] = {}
    for t in targets:
        if t.test_file == "<job-level>":
            key = f"<job-level>:{t.job_name}"
        else:
            key = t.test_label
        if key not in seen or t.current_streak > seen[key].current_streak:
            seen[key] = t
    targets = list(seen.values())

    # Prioritize by streak, descending
    targets.sort(
        key=lambda t: t.current_streak * 10 + t.test_total_failures, reverse=True
    )

    return targets[:max_failures], logs_cache


# ---------------------------------------------------------------------------
# Git helpers
# ---------------------------------------------------------------------------


def _git(args: List[str], timeout: int = 30) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, timeout=timeout
    )


def _range_specs(first_sha: str, last_sha: str, last_pass_sha: str = "") -> List[str]:
    """Revision ranges to try, best first.

    The regression landed after the last passing run, so last_pass..last_failure is
    the real range. Without a pass in the window, fall back to first_failure~1.
    """
    full_last = resolve_sha(last_sha)
    if last_pass_sha:
        return [f"{resolve_sha(last_pass_sha)}..{full_last}"]
    full_first = resolve_sha(first_sha)
    return [f"{full_first}~1..{full_last}", f"{full_first}..{full_last}"]


def _is_aggregator_job(name: str) -> bool:
    """finish / pr-test-extra-finish only mirror the real jobs' results."""
    return name.rsplit(" / ", 1)[-1].endswith("finish")


def resolve_sha(short_sha: str) -> str:
    """Resolve a short SHA to a full SHA using git rev-parse."""
    if not short_sha:
        return ""
    try:
        result = _git(["rev-parse", short_sha], timeout=10)
        if result.returncode == 0:
            return result.stdout.strip()
    except (subprocess.TimeoutExpired, FileNotFoundError):
        pass
    return short_sha


def get_commits_between(
    first_sha: str, last_sha: str, last_pass_sha: str = ""
) -> List[str]:
    """Get the commits that can contain the regression (see _range_specs)."""
    if not first_sha or not last_sha:
        return []

    try:
        for spec in _range_specs(first_sha, last_sha, last_pass_sha):
            result = _git(["log", "--oneline", spec])
            if result.returncode != 0:
                print(f"    Note: git log {spec} failed, trying the next range")
                continue
            lines = [l for l in result.stdout.strip().split("\n") if l]
            if len(lines) > 50:
                return (
                    lines[:25]
                    + [f"... ({len(lines) - 50} commits omitted) ..."]
                    + lines[-25:]
                )
            return lines
    except (subprocess.TimeoutExpired, FileNotFoundError):
        pass
    return []


def get_candidate_commits(
    first_sha: str, last_sha: str, test_file: str, last_pass_sha: str = ""
) -> List[str]:
    """Get commits that touch files related to the failing test."""
    if not first_sha or not last_sha or test_file == "<job-level>":
        return []

    related_paths = _infer_related_paths(test_file)
    if not related_paths:
        return []

    try:
        for spec in _range_specs(first_sha, last_sha, last_pass_sha):
            result = _git(["log", "--oneline", spec, "--"] + related_paths)
            if result.returncode == 0:
                lines = [l for l in result.stdout.strip().split("\n") if l]
                return lines[:15]
    except (subprocess.TimeoutExpired, FileNotFoundError):
        pass
    return []


def extract_error_identifiers(error_signature: str, limit: int = 3) -> List[str]:
    """Identifiers the error names, e.g. 'x' in "has no attribute 'x'"."""
    found: List[str] = []
    for pattern in _ERROR_IDENT_RES:
        for ident in pattern.findall(error_signature or ""):
            if len(ident) >= 4 and ident not in found:
                found.append(ident)
    return found[:limit]


def get_pickaxe_commits(
    first_sha: str, last_sha: str, identifiers: List[str], last_pass_sha: str = ""
) -> Dict[str, List[str]]:
    """Commits up to the first failure that add or remove each identifier (git log -S)."""
    if not first_sha or not last_sha or not identifiers:
        return {}
    # Ends at first_sha: a commit that landed after the first failure cannot have caused it.
    specs = _range_specs(first_sha, first_sha, last_pass_sha)
    hits: Dict[str, List[str]] = {}
    for ident in identifiers:
        for spec in specs:
            try:
                result = _git(["log", "--oneline", f"-S{ident}", spec], timeout=120)
            except subprocess.TimeoutExpired:
                break
            if result.returncode != 0:
                continue
            lines = [line for line in result.stdout.strip().split("\n") if line]
            if lines:
                hits[ident] = lines[:5]
            break
    return hits


def pickaxe_culprit(
    pickaxe: Dict[str, List[str]],
) -> Optional[Tuple[str, Optional[int]]]:
    """(sha, pr) when exactly one commit in range adds or removes the error's identifiers."""
    lines = {line.split()[0]: line for hits in pickaxe.values() for line in hits}
    if len(lines) != 1:
        return None
    sha, line = next(iter(lines.items()))
    pr = re.search(r"\(#(\d+)\)\s*$", line)
    return sha, int(pr.group(1)) if pr else None


def apply_pickaxe_culprit(parsed: dict, pickaxe: Dict[str, List[str]]) -> dict:
    """Pin a code regression on the unique pickaxe commit; Claude may only prefer it."""
    culprit = pickaxe_culprit(pickaxe)
    if not culprit or parsed.get("classification") != "code_regression":
        return parsed
    sha, pr = culprit
    claimed = str(parsed.get("suspected_commit") or "")
    if claimed and (sha.startswith(claimed) or claimed.startswith(sha)):
        return {**parsed, "confidence": "high"}
    idents = ", ".join(pickaxe)
    note = f"Only {sha} adds or removes {idents} in range"
    if claimed:
        note += f" (Claude suspected {claimed})"
    ref = f"{sha} (#{pr})" if pr else sha
    return {
        **parsed,
        "suspected_commit": sha,
        "suspected_pr": pr,
        "confidence": "high",
        "evidence_summary": f"{note}. {parsed.get('evidence_summary', '')}".strip(),
        "recommended_fix": f"Fix or revert {ref}, the only commit in range that adds or removes {idents}.",
    }


def classify_infra_failure(
    target: "FailureTarget", logs: str
) -> Optional[Tuple[str, str]]:
    """(classification, reason) when a job failed before any test could fail.

    Only for job-level targets: when tests ran, the parser yields test targets.
    """
    if target.test_file != "<job-level>":
        return None
    logs = _ANSI_ESCAPE_RE.sub("", logs or "")
    if _RUNNER_LOST_RE.search(logs):
        return "hardware_issue", "The runner was lost or out of disk during the job."
    steps = target.failed_steps
    if steps and not any("test" in step.lower() for step in steps):
        infra_steps = [step for step in steps if _INFRA_STEP_RE.search(step)]
        timeouts = {
            m.group(1): m.group(2)
            for m in _STEP_TIMEOUT_RE.finditer(logs)
            if m.group(1) in infra_steps
        }
        network = _NETWORK_ERROR_RE.search(logs)
        if timeouts:
            step, minutes = next(iter(timeouts.items()))
            reason = f"Non-test step '{step}' timed out after {minutes} minutes"
        elif infra_steps and network:
            reason = f"Non-test step '{infra_steps[0]}' hit '{network.group(0)}'"
        else:
            # e.g. a broken dependency pin: let Claude read the error
            return None
        return "infra", reason + "; no test ran, so no commit is implicated."
    return None


def _infer_related_paths(test_file: str) -> List[str]:
    """Heuristically infer source paths related to a test file."""
    paths = ["test/"]

    core = test_file
    if core.startswith("test_"):
        core = core[5:]
    if core.endswith(".py"):
        core = core[:-3]

    path_hints = {
        "lora": ["python/sglang/srt/lora/"],
        "moe": ["python/sglang/srt/layers/moe/"],
        "tp": ["python/sglang/srt/distributed/"],
        "dp": ["python/sglang/srt/distributed/"],
        "endpoint": ["python/sglang/srt/entrypoints/"],
        "openai": ["python/sglang/srt/entrypoints/openai/"],
        "anthropic": ["python/sglang/srt/entrypoints/anthropic/"],
        "server": ["python/sglang/srt/entrypoints/"],
        "engine": ["python/sglang/srt/"],
        "sampling": ["python/sglang/srt/sampling/"],
        "tokenizer": ["python/sglang/srt/managers/tokenizer_manager.py"],
        "schedule": ["python/sglang/srt/managers/schedule_batch.py"],
        "radix": ["python/sglang/srt/mem_cache/"],
        "cuda_graph": ["python/sglang/srt/layers/cuda_graph_runner.py"],
        "attention": ["python/sglang/srt/layers/attention/"],
        "quantiz": ["python/sglang/srt/layers/quantization/"],
        "specul": ["python/sglang/srt/speculative/"],
        "vision": ["python/sglang/srt/models/"],
        "embed": ["python/sglang/srt/layers/"],
        "kernel": ["python/sglang/kernels/aot/", "python/sglang/srt/layers/"],
        "bench": ["benchmark/"],
        "constrained": ["python/sglang/srt/constrained/"],
    }

    for hint, hint_paths in path_hints.items():
        if hint in core:
            paths.extend(hint_paths)

    if len(paths) == 1:
        paths.append("python/sglang/srt/")

    return paths


# ---------------------------------------------------------------------------
# Error extraction
# ---------------------------------------------------------------------------


def _extract_pytest_failure(logs: str, test_id: str) -> str:
    """Return the last pytest FAILURES section for test_id, or ""."""
    # Header is "___ Class.test[param] ___" for node "file.py::Class::test[param]"
    name = ".".join(test_id.split("::")[1:])
    header_re = re.compile(r"^_+ " + re.escape(name) + r" _+$")
    lines = _LOG_TIMESTAMP_RE.sub("", logs).split("\n")
    starts = [i for i, l in enumerate(lines) if header_re.match(l)]
    if not starts:
        return ""
    header, body = lines[starts[-1]], []
    for line in lines[starts[-1] + 1 : starts[-1] + 300]:
        # Stop at the next case, the next pytest section, or captured output
        if re.match(r"^(?:_+ .+ _+|=+ .* =+|-+ Captured .* -+)$", line):
            break
        body.append(line)
    # Keep the tail: the last chained exception carries the actual assertion
    text = "\n".join(body)
    if len(header) + len(text) > 2000:
        text = "...\n" + text[-(1990 - len(header)) :]
    return f"{header}\n{text}"


def extract_error_signature(logs: str, test_file: str, test_id: str = "") -> str:
    """Extract error-relevant lines from job logs.

    When a specific test_file is given, tries to find the error context
    closest to where that test ran (not just the last error in the log).
    """
    if not logs:
        return ""

    logs = _ANSI_ESCAPE_RE.sub("", logs)
    if "::" in test_id:
        excerpt = _extract_pytest_failure(logs, test_id)
        if excerpt:
            return excerpt

    lines = logs.split("\n")

    # If we have a specific test file, try to find the error near its FAILED marker
    test_stem = ""
    if test_file and test_file != "<job-level>":
        test_stem = re.escape(test_file.replace(".py", ""))

        # Strategy: find the "FAILED: .../test_name.py" line and look backwards
        # for the traceback/error that caused it. CI logs have this pattern:
        #   <traceback>
        #   FAILED (errors=N)
        #   ...
        #   FAILED: /path/to/test_name.py returned exit code 1
        failed_marker = None
        for i, line in enumerate(lines):
            if re.search(r"FAILED:.*" + test_stem, line):
                failed_marker = i
                break

        if failed_marker:
            # Look backwards from the FAILED marker for the traceback
            # CI logs can have ~150 lines between the error and the FAILED marker
            # (metrics, report writing, rate limit messages, etc.)
            search_start = max(0, failed_marker - 200)
            region = lines[search_start : failed_marker + 5]

            # Find the last Traceback or error in this region
            error_indices = []
            for j, line in enumerate(region):
                if re.search(
                    r"Traceback|AssertionError|Exception:|FAILED \(errors",
                    line,
                ):
                    error_indices.append(j)

            if error_indices:
                last_err = error_indices[-1]
                ctx_start = max(0, last_err - 5)
                ctx_end = min(len(region), last_err + 20)
                excerpt = "\n".join(region[ctx_start:ctx_end])
                return excerpt[:2000]

    # Fallback: find the last error/traceback anywhere in the log
    error_patterns = [
        r"AssertionError",
        r"FAIL(?:ED)?:",
        r"Error:",
        r"Exception:",
        r"Traceback",
        r"raise ",
    ]
    if test_stem:
        error_patterns.append(test_stem)

    combined_pattern = "|".join(error_patterns)

    match_indices = []
    for i, line in enumerate(lines):
        if re.search(combined_pattern, line, re.IGNORECASE):
            match_indices.append(i)

    if not match_indices:
        return "\n".join(lines[-50:])[:2000]

    last_match = match_indices[-1]
    start = max(0, last_match - 10)
    end = min(len(lines), last_match + 40)
    excerpt = "\n".join(lines[start:end])

    summary_match = re.search(r"Test Summary:.{0,2000}?(?:={10,}|$)", logs, re.DOTALL)
    if summary_match:
        excerpt += "\n\n--- Test Summary ---\n" + summary_match.group(0)[:500]

    return excerpt[:2000]


# ---------------------------------------------------------------------------
# Context gathering
# ---------------------------------------------------------------------------


def gather_bisection_context(
    target: FailureTarget,
    github_token: str,
    logs_cache: Optional[Dict[int, str]] = None,
) -> BisectionContext:
    """Gather all context needed for bisection analysis.

    Args:
        logs_cache: Pre-fetched logs from analyze_scheduled_failures to avoid
            re-fetching the same job logs.
    """
    print(f"  Gathering context for {target.test_label} in {target.job_name}...")

    commits = get_commits_between(
        target.first_failure_sha, target.last_failure_sha, target.last_pass_sha
    )
    print(f"    Found {len(commits)} commits in range")

    candidates = get_candidate_commits(
        target.first_failure_sha,
        target.last_failure_sha,
        target.test_file,
        target.last_pass_sha,
    )
    print(f"    Found {len(candidates)} candidate commits")

    # Fetch error logs from the most recent failure (reuse cache if available)
    error_sig = ""
    if target.last_failure_job_id:
        cached = (logs_cache or {}).get(target.last_failure_job_id)
        if cached:
            print(f"    Using cached logs for job {target.last_failure_job_id}")
            logs = cached
        else:
            print(f"    Fetching logs for job {target.last_failure_job_id}...")
            logs = fetch_job_logs(target.last_failure_job_id, github_token)
        if logs:
            error_sig = extract_error_signature(logs, target.test_file, target.test_id)
            print(f"    Extracted {len(error_sig)} chars of error context")
        else:
            print("    Warning: No logs retrieved")

    pickaxe = get_pickaxe_commits(
        target.first_failure_sha,
        target.last_failure_sha,
        extract_error_identifiers(error_sig),
        target.last_pass_sha,
    )
    for ident, hits in pickaxe.items():
        print(f"    git log -S{ident}: {len(hits)} commit(s)")

    return BisectionContext(
        target=target,
        commits_between=commits,
        error_signature=error_sig,
        candidate_commits=candidates,
        pickaxe_commits=pickaxe,
    )


# ---------------------------------------------------------------------------
# Skill loading
# ---------------------------------------------------------------------------


class SkillLoadError(Exception):
    """Raised when the bisect skill SKILL.md cannot be loaded or parsed."""


# Required sections to extract from SKILL.md. If any are missing after a
# rename or restructuring, the script raises SkillLoadError instead of
# silently falling back.
_REQUIRED_SKILL_SECTIONS = {
    "Key Patterns to Recognize": r"## Key Patterns to Recognize\n(.*?)(?=\n## |\Z)",
    "Important Notes": r"## Important Notes\n(.*?)(?=\n## |\Z)",
    "Root Cause Classification": r"### Root Cause Classification\n(.*?)(?=\n### |\Z)",
}


def load_bisect_skill() -> str:
    """Load the bisect skill SKILL.md and extract analysis methodology sections.

    Reads the skill definition from the repo and extracts the sections that
    are useful as Claude prompt context: Key Patterns, Important Notes, and
    Root Cause Classification. This keeps the automated workflow in sync with
    any updates to the skill definition.

    Raises:
        SkillLoadError: If SKILL.md is not found or required sections are missing.
    """
    # Try repo-relative path first, then look in common locations
    candidates = [
        BISECT_SKILL_PATH,
        os.path.join(os.path.dirname(__file__), "..", "..", BISECT_SKILL_PATH),
    ]

    content = ""
    for path in candidates:
        try:
            with open(path) as f:
                content = f.read()
            break
        except FileNotFoundError:
            continue

    if not content:
        raise SkillLoadError(
            f"Could not find {BISECT_SKILL_PATH}. Searched: {candidates}"
        )

    # Extract the required analysis sections
    sections = []
    missing = []

    for section_name, pattern in _REQUIRED_SKILL_SECTIONS.items():
        match = re.search(pattern, content, re.DOTALL)
        if match:
            sections.append(f"## {section_name}\n{match.group(1).strip()}")
        else:
            missing.append(section_name)

    if missing:
        raise SkillLoadError(
            f"SKILL.md is missing required sections: {missing}. "
            f"Was SKILL.md restructured? Update _REQUIRED_SKILL_SECTIONS in "
            f"ci_auto_bisect.py to match the new section names."
        )

    return "\n\n".join(sections)


# ---------------------------------------------------------------------------
# Verdict memory
# ---------------------------------------------------------------------------

_EXCEPTION_LINE_RE = re.compile(r"\b\w*(?:Error|Exception|Exit|Interrupt)\b:?.*")
# unittest "FAIL: test_x (mod.Class.test_x)" and the innermost traceback frame
_UNITTEST_CASE_RE = re.compile(r"^(?:FAIL|ERROR): (\w+ \([\w.]+\))", re.MULTILINE)
_FRAME_RE = re.compile(r'File "(?:[^"]*/)?([^"/]+)", line \d+, in (\w+)')
_NOISE_RES = [
    (re.compile(r"0x[0-9a-fA-F]+"), "0x"),
    (re.compile(r"/tmp/\S+"), "/tmp/"),
    (re.compile(r"\d+(?:\.\d+)?"), "N"),
]


def error_fingerprint(error_signature: str) -> str:
    """Stable hash of an error: its exception lines with numbers, addresses and
    temp paths masked, so the same failure on a later run hashes the same."""
    text = _LOG_TIMESTAMP_RE.sub("", _ANSI_ESCAPE_RE.sub("", error_signature or ""))
    lines = [m.group(0).strip() for m in _EXCEPTION_LINE_RE.finditer(text)]
    if not lines:
        lines = [l.strip() for l in text.splitlines() if l.strip()][-5:]
    where = _UNITTEST_CASE_RE.findall(text)[-1:] or [
        ":".join(f) for f in _FRAME_RE.findall(text)[-1:]
    ]
    # A bare "AssertionError" with no test or frame matches any failure in the file
    if not where and all(re.fullmatch(r"\w+:?", l) for l in lines):
        return ""
    core = "\n".join(where + lines[-3:])
    for pattern, repl in _NOISE_RES:
        core = pattern.sub(repl, core)
    return hashlib.sha1(core.encode()).hexdigest()[:12] if core else ""


def failure_key(target: "FailureTarget", error_signature: str) -> str:
    fp = error_fingerprint(error_signature)
    return f"{target.job_name}|{target.test_label}|{fp}" if fp else ""


def is_reusable(record: dict) -> bool:
    """Only a confident regression with a culprit is carried forward."""
    return (
        record.get("classification") == "code_regression"
        and bool(record.get("suspected_commit"))
        and record.get("confidence") in ("high", "medium")
    )


def same_streak(record: dict, target: "FailureTarget") -> bool:
    """False if the job passed after the record's streak started.

    With the last pass visible, the current streak's first failure is known exactly,
    so a record from an earlier streak has a different first_failure_sha.
    """
    if not target.last_pass_sha:
        return True
    return record.get("first_failure_sha") == target.first_failure_sha


def select_memory(outputs: List[dict], workflow_file: str) -> Dict[str, dict]:
    """Memory from the newest earlier output for the same scheduled workflow."""
    for output in outputs:
        if output.get("workflow_file") == workflow_file:
            return dict(output.get("memory") or {})
    return {}


def load_previous_memory(token: str, workflow_file: str) -> Dict[str, dict]:
    """Read back earlier bisect runs' artifacts (newest first). ~2 API calls per run."""
    url = f"{GITHUB_API}/repos/{REPO}/actions/workflows/{BISECT_WORKFLOW_FILE}/runs"
    data = _gh_get(url, token, {"status": "success", "per_page": MEMORY_LOOKBACK_RUNS})
    outputs: List[dict] = []
    for run in (data or {}).get("workflow_runs", []):
        if str(run.get("id")) == os.environ.get("GITHUB_RUN_ID"):
            continue
        arts = _gh_get(
            f"{GITHUB_API}/repos/{REPO}/actions/runs/{run['id']}/artifacts", token
        )
        for art in (arts or {}).get("artifacts", []):
            if art.get("expired") or not art.get("name", "").startswith(
                "ci-auto-bisect"
            ):
                continue
            try:
                resp = requests.get(
                    art["archive_download_url"], headers=_gh_headers(token), timeout=60
                )
                if resp.status_code != 200:
                    continue
                with zipfile.ZipFile(io.BytesIO(resp.content)) as z:
                    outputs.append(json.loads(z.read(BISECT_ARTIFACT_FILE)))
            except (
                requests.RequestException,
                KeyError,
                ValueError,
                zipfile.BadZipFile,
            ):
                continue
        memory = select_memory(outputs, workflow_file)
        if memory or any(o.get("workflow_file") == workflow_file for o in outputs):
            print(f"Loaded {len(memory)} remembered verdict(s) from run {run['id']}")
            return memory
    print("No earlier verdicts found for this workflow")
    return {}


def memory_record(result: "BisectionResult", previous: Optional[dict] = None) -> dict:
    t = result.target
    record = {
        "classification": result.classification,
        "confidence": result.confidence,
        "suspected_commit": result.suspected_commit,
        "suspected_pr": result.suspected_pr,
        "evidence_summary": result.evidence_summary,
        "recommended_fix": result.recommended_fix,
        "last_pass_sha": t.last_pass_sha,
        "first_failure_sha": t.first_failure_sha,
        "first_seen": t.first_failure_date,
    }
    if previous:
        # Keep the original range and date: they came from when the pass was visible
        for k in ("last_pass_sha", "first_failure_sha", "first_seen"):
            record[k] = previous.get(k) or record[k]
    return record


# ---------------------------------------------------------------------------
# Claude API integration
# ---------------------------------------------------------------------------


def build_prompt(context: BisectionContext, skill_content: str = "") -> str:
    """Build a structured prompt for Claude to analyze a CI failure.

    Args:
        skill_content: Extracted sections from SKILL.md to use as analysis
            methodology.
    """
    t = context.target

    statuses_str = " ".join(t.recent_run_statuses) if t.recent_run_statuses else "N/A"
    commits_str = (
        "\n".join(context.commits_between)
        if context.commits_between
        else "No commits found in range (SHAs may be identical or unresolvable)"
    )
    candidates_str = (
        "\n".join(context.candidate_commits)
        if context.candidate_commits
        else "No commits found touching related files"
    )

    runner_str = "No runner-specific data available"
    if context.runner_correlation:
        runner_lines = []
        for runner_instance, data in context.runner_correlation.items():
            runner_lines.append(
                f"  - {runner_instance} / {data['runner_name']} "
                f"({data['runner_labels']}): {data['count']} failures"
            )
        runner_str = "\n".join(runner_lines)

    error_str = context.error_signature or "No error logs available"
    pickaxe_str = (
        "\n".join(
            f"{ident}: " + "; ".join(hits)
            for ident, hits in context.pickaxe_commits.items()
        )
        if context.pickaxe_commits
        else "No identifier from the error was added or removed in range"
    )
    range_start = t.last_pass_sha if t.last_pass_sha else f"{t.first_failure_sha}~1"

    methodology = f"""## Analysis Methodology (from bisect skill definition)

{skill_content}

## Additional Classification Guidance
Classify as exactly ONE of: code_regression, flaky_test, hardware_issue, environment_change.
- If recent run pattern shows alternating pass/fail -> likely flaky
- If recent run pattern shows solid block of failures -> likely regression or environment
- If commit range is empty (same SHA) -> the failure predates this range, check if flaky
- If candidate commits are empty but failures are consistent -> environment change or hardware
- A commit under "git log -S" changed the exact identifier named in the error: prefer it as
  suspected_commit unless the error or the commit message contradicts it"""

    return f"""You are an expert CI regression analyst for the SGLang project (a high-performance LLM serving framework).

## Task
Analyze this CI test failure and classify its root cause. Be precise and evidence-based.

## Failure Details
- **Test**: {t.test_label}
- **Job**: {t.job_name}
- **Hardware**: {t.hardware}
- **Job consecutive failures**: {t.current_streak}
- **Test consecutive failures**: {t.test_streak}
- **First failure**: {t.first_failure_date} (SHA: {t.first_failure_sha})
  URL: {t.first_failure_job_url}
- **Last failure**: {t.last_failure_date} (SHA: {t.last_failure_sha})
  URL: {t.last_failure_job_url}
- **Recent run pattern** (oldest to newest): {statuses_str}
- **Last pass before the streak**: {t.last_pass_sha or "none in the analyzed window"}

## Error Signature (from most recent failure)
```
{error_str}
```

## All Commits in Range ({range_start}..{t.last_failure_sha})
```
{commits_str}
```

## Commits Touching Related Files
```
{candidates_str}
```

## Commits Adding or Removing Identifiers From the Error (git log -S)
```
{pickaxe_str}
```

## Runner Correlation
{runner_str}

Note: PR numbers appear in squash-merged commit messages as (#1234). Extract the PR number from the suspected commit message if possible.

{methodology}

## Required Output
Respond with ONLY a JSON object (no markdown fencing, no extra text):
{{"classification": "code_regression|flaky_test|hardware_issue|environment_change", "confidence": "high|medium|low", "suspected_commit": "short SHA or null", "suspected_pr": PR_NUMBER_or_null, "evidence_summary": "2-3 sentence explanation of your reasoning", "recommended_fix": "1-2 sentence actionable recommendation"}}"""


def call_claude_api(
    prompt: str,
    api_key: str,
    max_retries: int = 3,
) -> Tuple[str, int]:
    """Call Claude API with retry logic. Returns (response_text, total_tokens)."""
    client = anthropic.Anthropic(api_key=api_key)

    for attempt in range(max_retries):
        try:
            message = client.messages.create(
                model=CLAUDE_MODEL,
                max_tokens=16000,
                thinking={"type": "adaptive"},
                messages=[{"role": "user", "content": prompt}],
            )
            if not message.content:
                print("    Warning: Claude returned empty content")
                return "", 0
            # With extended thinking, content has thinking + text blocks
            response_text = ""
            for block in message.content:
                if block.type == "text":
                    response_text = block.text
                    break
            tokens_used = message.usage.input_tokens + message.usage.output_tokens
            return response_text, tokens_used
        except anthropic.AuthenticationError as e:
            # Auth errors will never self-resolve -- fail fast
            raise RuntimeError(f"Anthropic API authentication failed: {e}") from e
        except anthropic.RateLimitError:
            if attempt < max_retries - 1:
                wait = 2 ** (attempt + 1)
                print(f"    Rate limited, waiting {wait}s...")
                time.sleep(wait)
            else:
                print(f"    Rate limited after {max_retries} retries, giving up")
                return "", 0
        except anthropic.APIError as e:
            if attempt < max_retries - 1:
                wait = 2 ** (attempt + 1)
                print(f"    API error: {e}, retrying in {wait}s...")
                time.sleep(wait)
            else:
                print(f"    API error after {max_retries} retries: {e}")
                return "", 0

    return "", 0


def parse_claude_response(response_text: str) -> dict:
    """Parse Claude's JSON response."""
    if not response_text:
        return {
            "classification": "unknown",
            "confidence": "low",
            "suspected_commit": None,
            "suspected_pr": None,
            "evidence_summary": "Failed to get analysis from Claude API",
            "recommended_fix": "Manual investigation required",
        }

    # First try: the entire response is JSON
    try:
        return json.loads(response_text.strip())
    except json.JSONDecodeError:
        pass

    # Second try: find JSON block (possibly with nested braces)
    json_match = re.search(r"\{.*\}", response_text, re.DOTALL)
    if json_match:
        try:
            return json.loads(json_match.group(0))
        except json.JSONDecodeError:
            pass

    return {
        "classification": "unknown",
        "confidence": "low",
        "suspected_commit": None,
        "suspected_pr": None,
        "evidence_summary": f"Could not parse Claude response: {response_text[:200]}",
        "recommended_fix": "Manual investigation required",
    }


# ---------------------------------------------------------------------------
# GitHub Actions summary
# ---------------------------------------------------------------------------


def generate_github_summary(results: List[BisectionResult]) -> None:
    """Write markdown summary to $GITHUB_STEP_SUMMARY."""
    summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
    if not summary_path:
        print("Not running in GitHub Actions, skipping step summary")
        return

    by_class: Dict[str, List[BisectionResult]] = {}
    for r in results:
        by_class.setdefault(r.classification, []).append(r)

    class_order = [
        ("code_regression", "🔴"),
        ("hardware_issue", "🟠"),
        ("environment_change", "🟡"),
        ("infra", "🟣"),
        ("flaky_test", "🔵"),
        ("unknown", "⚪"),
    ]

    lines = ["# CI Auto Bisect Results\n"]

    lines.append("## Summary\n")
    for cls, emoji in class_order:
        count = len(by_class.get(cls, []))
        if count > 0:
            lines.append(f"- {emoji} **{cls.replace('_', ' ').title()}**: {count}")
    lines.append("")

    if not results:
        lines.append("No failures requiring bisection analysis.\n")
    else:
        lines.append("## Details\n")
        lines.append(
            "| Classification | Test | Job | Confidence "
            "| Suspected Cause | Recommendation |"
        )
        lines.append("|---|---|---|---|---|---|")

        for cls, emoji in class_order:
            for r in by_class.get(cls, []):
                suspected = ""
                if r.suspected_commit:
                    suspected = f"`{r.suspected_commit}`"
                if r.suspected_pr:
                    suspected += f" (PR #{r.suspected_pr})"
                suspected = suspected or "N/A"

                test_display = r.target.test_label
                if len(test_display) > 30:
                    test_display = "..." + test_display[-27:]

                job_display = r.target.job_name
                if len(job_display) > 30:
                    job_display = "..." + job_display[-27:]

                lines.append(
                    f"| {emoji} {cls} | `{test_display}` | `{job_display}` | "
                    f"{r.confidence} | {suspected} | {r.recommended_fix[:80]} |"
                )

    total_tokens = sum(r.tokens_used for r in results)
    lines.append(
        f"\n---\n*Analyzed {len(results)} failures using {total_tokens} tokens*"
    )

    with open(summary_path, "a") as f:
        f.write("\n".join(lines))


# ---------------------------------------------------------------------------
# Main orchestration
# ---------------------------------------------------------------------------

VALID_CLASSIFICATIONS = {
    "code_regression",
    "flaky_test",
    "hardware_issue",
    "environment_change",
    "infra",
}


def run_bisection_analysis(
    github_token: str,
    api_key: str,
    max_failures: int = 10,
    min_streak: int = 1,
    output_file: Optional[str] = None,
    dry_run: bool = False,
    workflow_file: str = DEFAULT_WORKFLOW_FILE,
    hardware: str = DEFAULT_HARDWARE,
) -> dict:
    """Main orchestration: fetch failures, gather context, call Claude, report."""
    print("=" * 80)
    print("SGLang CI Auto Bisect")
    print("=" * 80)

    # Load bisect skill methodology for prompt construction
    # Raises SkillLoadError if SKILL.md is missing or sections were renamed
    skill_content = load_bisect_skill()
    print(f"Loaded bisect skill ({len(skill_content)} chars)")

    # Fetch and analyze failures directly (no external report file needed)
    # Uncapped, so memory for failures past the limit is still kept
    all_targets, logs_cache = analyze_scheduled_failures(
        github_token, min_streak, None, workflow_file, hardware
    )
    targets = all_targets[:max_failures]
    print(f"\n{len(targets)} failure targets to analyze")

    if not targets:
        print("No failures requiring bisection analysis.")
        output = {
            "analysis_timestamp": datetime.now().isoformat(),
            "total_failures_analyzed": 0,
            "total_tokens_used": 0,
            "results": [],
            "workflow_file": workflow_file,
            "memory": {},
            "summary": {
                "code_regressions": 0,
                "flaky_tests": 0,
                "hardware_issues": 0,
                "environment_changes": 0,
                "infra": 0,
                "unknown": 0,
            },
        }
        if output_file:
            with open(output_file, "w") as f:
                json.dump(output, f, indent=2)
        generate_github_summary([])
        return output

    for i, t in enumerate(targets, 1):
        print(f"  [{i}] {t.test_label} in {t.job_name} (streak: {t.current_streak})")

    try:
        previous_memory = load_previous_memory(github_token, workflow_file)
    except (requests.RequestException, RuntimeError) as e:
        print(f"Warning: could not load earlier verdicts, continuing without: {e}")
        previous_memory = {}
    memory: Dict[str, dict] = {}

    # Process each target
    results: List[BisectionResult] = []
    total_tokens = 0

    for i, target in enumerate(targets, 1):
        print(f"\n{'─' * 60}")
        print(f"[{i}/{len(targets)}] Analyzing: {target.test_label}")
        print(f"  Job: {target.job_name}")
        print(f"  Streak: {target.current_streak} (test-level: {target.test_streak})")
        print(f"  SHA range: {target.first_failure_sha}..{target.last_failure_sha}")

        infra = classify_infra_failure(
            target, logs_cache.get(target.last_failure_job_id, "")
        )
        if infra:
            result = BisectionResult(
                target=target,
                classification=infra[0],
                confidence="high",
                evidence_summary=infra[1],
                recommended_fix="Rerun the job; fix the runner or mirror if it recurs.",
            )
            results.append(result)
            print(f"  Classification: {result.classification} (no Claude call)")
            print(f"  Evidence: {result.evidence_summary}")
            continue

        context = gather_bisection_context(target, github_token, logs_cache)
        key = failure_key(target, context.error_signature)
        remembered = previous_memory.get(key) if key else None
        if remembered and is_reusable(remembered) and same_streak(remembered, target):
            result = BisectionResult(
                target=target,
                classification=remembered["classification"],
                confidence=remembered["confidence"],
                suspected_commit=remembered.get("suspected_commit"),
                suspected_pr=remembered.get("suspected_pr"),
                evidence_summary=(
                    f"Same error since {remembered.get('first_seen') or 'an earlier run'}"
                    f" (range from last pass {remembered.get('last_pass_sha') or 'n/a'})."
                    f" {remembered.get('evidence_summary', '')}"
                ),
                recommended_fix=remembered.get("recommended_fix", ""),
                reused_from=remembered.get("first_seen", ""),
            )
            results.append(result)
            memory[key] = memory_record(result, remembered)
            print(
                f"  Reused earlier verdict: {result.classification}, "
                f"suspect {result.suspected_commit} (no Claude call)"
            )
            continue

        if dry_run:
            prompt = build_prompt(context, skill_content)
            print("  [DRY RUN] Skipping Claude API call")
            print(f"  Prompt length: {len(prompt)} chars")
            result = BisectionResult(
                target=target,
                classification="dry_run",
                confidence="n/a",
                evidence_summary="Dry run - no API call made",
                recommended_fix="N/A",
            )
            results.append(result)
            continue

        prompt = build_prompt(context, skill_content)
        print(f"  Calling Claude ({CLAUDE_MODEL})...")
        response_text, tokens = call_claude_api(prompt, api_key)
        total_tokens += tokens
        print(f"  Tokens used: {tokens}")

        parsed = apply_pickaxe_culprit(
            parse_claude_response(response_text), context.pickaxe_commits
        )
        classification = parsed.get("classification", "unknown")
        if classification not in VALID_CLASSIFICATIONS:
            classification = "unknown"

        result = BisectionResult(
            target=target,
            classification=classification,
            confidence=parsed.get("confidence", "low"),
            suspected_commit=parsed.get("suspected_commit"),
            suspected_pr=parsed.get("suspected_pr"),
            evidence_summary=parsed.get("evidence_summary", ""),
            recommended_fix=parsed.get("recommended_fix", ""),
            raw_response=response_text,
            tokens_used=tokens,
        )
        results.append(result)
        if key and is_reusable(memory_record(result)):
            memory[key] = memory_record(result)

        print(f"  Classification: {result.classification} ({result.confidence})")
        if result.suspected_commit:
            print(f"  Suspected commit: {result.suspected_commit}")
        print(f"  Evidence: {result.evidence_summary[:100]}...")

        if i < len(targets):
            time.sleep(1)

    # A job that failed before its tests ran (e.g. infra) says nothing about its
    # earlier test failures: keep their records for the next run if on the same streak.
    # Likewise for failures past --max-failures, which were not analyzed this run.
    untested_jobs = {t.job_name: t for t in all_targets if t.test_file == "<job-level>"}
    unanalyzed = {(t.job_name, t.test_label): t for t in all_targets[len(targets) :]}
    for key, record in previous_memory.items():
        job, _, rest = key.partition("|")
        untested = untested_jobs.get(job)
        skipped = unanalyzed.get((job, rest.rpartition("|")[0]))
        if key not in memory and (
            (untested and same_streak(record, untested))
            or (skipped and same_streak(record, skipped))
        ):
            memory[key] = record

    # Aggregate
    summary = {
        "code_regressions": sum(
            1 for r in results if r.classification == "code_regression"
        ),
        "flaky_tests": sum(1 for r in results if r.classification == "flaky_test"),
        "hardware_issues": sum(
            1 for r in results if r.classification == "hardware_issue"
        ),
        "environment_changes": sum(
            1 for r in results if r.classification == "environment_change"
        ),
        "infra": sum(1 for r in results if r.classification == "infra"),
        "unknown": sum(1 for r in results if r.classification == "unknown"),
    }

    output = {
        "analysis_timestamp": datetime.now().isoformat(),
        "total_failures_analyzed": len(results),
        "total_tokens_used": total_tokens,
        "results": [
            {
                "target": asdict(r.target),
                "classification": r.classification,
                "confidence": r.confidence,
                "suspected_commit": r.suspected_commit,
                "suspected_pr": r.suspected_pr,
                "evidence_summary": r.evidence_summary,
                "recommended_fix": r.recommended_fix,
                "tokens_used": r.tokens_used,
                "reused_from": r.reused_from,
            }
            for r in results
        ],
        "summary": summary,
        # Read back by the next run; failures that stopped failing drop out
        "workflow_file": workflow_file,
        "memory": memory,
    }

    if output_file:
        with open(output_file, "w") as f:
            json.dump(output, f, indent=2, ensure_ascii=False)
        print(f"\nResults saved to {output_file}")

    generate_github_summary(results)

    print(f"\n{'=' * 80}")
    print("BISECTION SUMMARY")
    print(f"{'=' * 80}")
    print(f"Total failures analyzed: {len(results)}")
    print(f"Total tokens used: {total_tokens}")
    for cls, count in summary.items():
        if count > 0:
            print(f"  {cls}: {count}")

    return output


def main():
    parser = argparse.ArgumentParser(description="SGLang CI Auto Bisect")
    parser.add_argument(
        "--github-token",
        required=True,
        help="GitHub token for API access",
    )
    parser.add_argument(
        "--anthropic-api-key",
        required=True,
        help="Anthropic API key for Claude",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Output JSON file path",
    )
    parser.add_argument(
        "--max-failures",
        type=int,
        default=10,
        help="Maximum number of failures to analyze (default: 10)",
    )
    parser.add_argument(
        "--min-streak",
        type=int,
        default=1,
        help="Minimum consecutive failure streak to trigger bisection (default: 1)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Skip Claude API calls, only gather context",
    )
    parser.add_argument(
        "--workflow-file",
        default=DEFAULT_WORKFLOW_FILE,
        help=f"Workflow file whose scheduled runs are analyzed (default: {DEFAULT_WORKFLOW_FILE})",
    )
    parser.add_argument(
        "--hardware",
        default=DEFAULT_HARDWARE,
        help=f"Hardware name given to Claude (default: {DEFAULT_HARDWARE})",
    )
    args = parser.parse_args()

    try:
        run_bisection_analysis(
            github_token=args.github_token,
            api_key=args.anthropic_api_key,
            max_failures=args.max_failures,
            min_streak=args.min_streak,
            output_file=args.output,
            dry_run=args.dry_run,
            workflow_file=args.workflow_file,
            hardware=args.hardware,
        )
    except Exception as e:
        print(f"Error during bisection analysis: {e}")
        import traceback

        traceback.print_exc()

        # Write an error result file so downstream consumers can report
        # the failure instead of silently skipping
        if args.output:
            error_output = {
                "analysis_timestamp": datetime.now().isoformat(),
                "total_failures_analyzed": 0,
                "total_tokens_used": 0,
                "error": str(e),
                "results": [],
                "summary": {
                    "code_regressions": 0,
                    "flaky_tests": 0,
                    "hardware_issues": 0,
                    "environment_changes": 0,
                    "unknown": 0,
                },
            }
            try:
                with open(args.output, "w") as f:
                    json.dump(error_output, f, indent=2)
                print(f"Error report saved to {args.output}")
            except OSError:
                pass

        sys.exit(1)


if __name__ == "__main__":
    main()
