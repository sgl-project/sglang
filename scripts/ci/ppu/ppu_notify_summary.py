# SPDX-License-Identifier: Apache-2.0
"""Send one signed Markdown notification for a public CI report.

Nightly uses --nightly ARTIFACT_DIR. Other trusted workflows can pass --report
FILE with {"elapsed_s": 600, "results": [{"model": "example", "status": "pass"}]}.
Failure rows have status "fail" and may include phase, score, golden_score and
first_failing_sha. The report and artifacts must contain only public evidence.
"""

import argparse
import base64
import hashlib
import hmac
import json
import os
import re
import stat
import subprocess
import sys
import time
from datetime import datetime
from http.client import HTTPException
from pathlib import Path
from typing import NamedTuple
from urllib.error import HTTPError
from urllib.parse import parse_qsl, urlencode, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener
from zoneinfo import ZoneInfo

URL = "PPU_CI_NOTIFY_WEBHOOK_URL"
SECRET = "PPU_CI_NOTIFY_SIGNING_SECRET"
ROSTER = "PPU_CI_NOTIFY_ROSTER_JSON"
TARGETS = "PPU_CI_NOTIFY_TARGETS_JSON"
TARGETS_LIMIT = 64 * 1024
HARDWARE_LABELS = {"zhenwu_m890": "M890P", "zhenwu_810e": "810E"}
MODEL = re.compile(r"[a-z0-9][a-z0-9_.-]{0,79}")
REPOSITORY = re.compile(r"[a-zA-Z0-9_.-]+/[a-zA-Z0-9_.-]+")
REF = re.compile(r"[a-zA-Z0-9_./-]{1,128}")
VERSION = re.compile(r"(?:main|v[0-9]+(?:\.[0-9]+){1,2}(?:-[a-z0-9._-]+)?)")
SHA = re.compile(r"[0-9a-f]{40}")
PHASES = (
    "approval",
    "selection",
    "build",
    "startup",
    "gsm8k_score vs golden",
    "micro_e2e",
    "cleanup",
    "private_retention",
    "model_cache_check",
    "runtime_setup",
    "matrix",
    "missing evidence",
    "unknown",
)
WEEKDAYS = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")
SHANGHAI = ZoneInfo("Asia/Shanghai")


def warn(message):
    print(f"::warning::{message}", file=sys.stderr)


def json_file(path, limit=64 * 1024):
    if path.parent.is_symlink():
        raise ValueError("Invalid evidence directory")
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as source:
        if not stat.S_ISREG(os.fstat(source.fileno()).st_mode):
            raise ValueError("Invalid evidence file")
        raw = source.read(limit + 1)
    if len(raw) > limit:
        raise ValueError("Evidence file too large")
    value = json.loads(raw)
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object")
    return value


def score(value):
    return value if type(value) in (int, float) and 0 <= value <= 1 else None


class NotificationTarget(NamedTuple):
    webhook_url: str
    signing_secret: str


def validate_webhook_url(url):
    if not isinstance(url, str) or not url:
        raise ValueError("Expected an HTTPS webhook URL")
    parts = urlsplit(url)
    try:
        port = parts.port
    except ValueError:
        raise ValueError("Expected an HTTPS webhook URL") from None
    host_port = parts.netloc.rsplit("]", 1)[-1]
    if (
        parts.scheme != "https"
        or not parts.hostname
        or parts.username is not None
        or parts.password is not None
        or parts.fragment
        or any(character.isspace() for character in url)
        or (port is not None and port < 1)
        or (":" in host_port and port is None)
    ):
        raise ValueError("Expected an HTTPS webhook URL")
    return url


def _validate_target(entry):
    if not isinstance(entry, dict):
        raise ValueError("Invalid notification target")
    if not set(entry).issubset({"webhook_url", "signing_secret"}):
        raise ValueError("Unknown notification target field")
    webhook_url = validate_webhook_url(entry.get("webhook_url"))
    signing_secret = entry.get("signing_secret", "")
    if not isinstance(signing_secret, str):
        raise ValueError("Invalid notification signing secret")
    return NotificationTarget(webhook_url, signing_secret)


def _load_json_unique_keys(raw):
    def reject_duplicate_keys(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("Duplicate JSON key")
            result[key] = value
        return result

    return json.loads(raw, object_pairs_hook=reject_duplicate_keys)


def parse_targets(raw):
    if not isinstance(raw, str) or len(raw.encode("utf-8")) > TARGETS_LIMIT:
        raise ValueError("Invalid notification targets configuration")
    try:
        config = _load_json_unique_keys(raw)
    except ValueError:
        raise ValueError("Invalid notification targets configuration") from None
    if not isinstance(config, dict):
        raise ValueError("Expected a JSON object")
    if not set(config).issubset({"default", "routes"}):
        raise ValueError("Unknown notification targets field")
    default_target = (
        _validate_target(config["default"]) if "default" in config else None
    )
    routes = {}
    if "routes" in config:
        raw_routes = config["routes"]
        if not isinstance(raw_routes, dict):
            raise ValueError("Invalid notification routes mapping")
        for key, value in raw_routes.items():
            if not isinstance(key, str) or len(key) > 64 or not VERSION.fullmatch(key):
                raise ValueError("Invalid notification route version")
            routes[key] = _validate_target(value)
    if default_target is None and not routes:
        raise ValueError("Empty notification targets")
    return default_target, routes


def resolve_target(version="", environ=None):
    env = os.environ if environ is None else environ
    raw_targets = env.get(TARGETS, "")
    fallback_url = env.get(URL, "").strip()
    fallback_secret = env.get(SECRET, "")
    if raw_targets:
        default_target, routes = parse_targets(raw_targets)
        if version and version in routes:
            return routes[version]
        if default_target is not None:
            return default_target
        if fallback_url:
            return NotificationTarget(fallback_url, fallback_secret)
        return None
    if fallback_url:
        return NotificationTarget(fallback_url, fallback_secret)
    return None


def _extract_version(raw, *, allow_bare_version=True):
    if not isinstance(raw, str):
        return ""
    candidate = raw.strip()
    if not candidate:
        return ""
    if candidate.startswith("refs/heads/"):
        branch = candidate[len("refs/heads/") :]
        if branch == "main":
            return "main"
        for prefix in ("releases/", "release/", "yuhe/"):
            if branch.startswith(prefix):
                version = branch[len(prefix) :]
                if (
                    version != "main"
                    and len(version) <= 64
                    and VERSION.fullmatch(version)
                ):
                    return version
        return ""
    if candidate == "main":
        return "main"
    for prefix in ("releases/", "release/", "yuhe/"):
        if candidate.startswith(prefix):
            version = candidate[len(prefix) :]
            if version != "main" and len(version) <= 64 and VERSION.fullmatch(version):
                return version
            return ""
    if allow_bare_version and len(candidate) <= 64 and VERSION.fullmatch(candidate):
        return candidate
    return ""


def normalize_version(explicit_version="", notify_ref="", fallback_version=""):
    if explicit_version not in (None, ""):
        if not isinstance(explicit_version, str):
            return ""
        if explicit_version.strip():
            return _extract_version(explicit_version, allow_bare_version=True)
    return _extract_version(notify_ref, allow_bare_version=False) or _extract_version(
        fallback_version, allow_bare_version=True
    )


def signed_url(url, secret, timestamp_ms):
    validate_webhook_url(url)
    parts = urlsplit(url)
    if not secret:
        return url
    timestamp = str(timestamp_ms)
    digest = hmac.digest(
        secret.encode(), f"{timestamp}\n{secret}".encode(), hashlib.sha256
    )
    query = [
        (key, val)
        for key, val in parse_qsl(parts.query, keep_blank_values=True)
        if key not in {"timestamp", "sign"}
    ]
    query.extend(
        (("timestamp", timestamp), ("sign", base64.b64encode(digest).decode()))
    )
    return parts._replace(query=urlencode(query)).geturl()


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def deliver(url, secret, payload):
    try:
        request = Request(
            signed_url(url, secret, time.time_ns() // 1_000_000),
            data=json.dumps(payload, ensure_ascii=False).encode(),
            headers={"Content-Type": "application/json; charset=utf-8"},
            method="POST",
        )
        with build_opener(NoRedirect()).open(request, timeout=8) as response:
            body = response.read(16_385)
        if len(body) > 16_384:
            raise ValueError("Response too large")
        if body.strip():
            result = json.loads(body)
            if not isinstance(result, dict) or result.get("errcode", 0) != 0:
                warn("Markdown webhook rejected the notification.")
                return False
    except HTTPError as error:
        warn(f"Markdown webhook returned HTTP {error.code}.")
        return False
    except (OSError, HTTPException, ValueError, RecursionError):
        # Exception details may include credentials or a server response.
        warn("Markdown webhook delivery failed.")
        return False
    return True


def recipients(raw, failed_models, weekday):
    if not raw:
        return [], []
    try:
        roster = json.loads(raw)
        if not isinstance(roster, dict):
            raise ValueError
        days = roster.get("weekdays", {})
        owners = roster.get("models", {})
        if not isinstance(days, dict) or not isinstance(owners, dict):
            raise ValueError
        mobiles, users = {}, {}
        for entry in [days.get(weekday, [])] + [
            owners.get(model, []) for model in failed_models
        ]:
            if not isinstance(entry, list):
                raise ValueError
            for target in entry:
                if not isinstance(target, dict):
                    raise ValueError
                mobile, user = target.get("mobile"), target.get("user_id")
                if isinstance(mobile, str) and re.fullmatch(r"\+?[0-9]{7,15}", mobile):
                    mobiles[mobile] = None
                elif isinstance(user, str) and re.fullmatch(
                    r"[A-Za-z0-9_.-]{1,64}", user
                ):
                    users[user] = None
                else:
                    raise ValueError
        return list(mobiles), list(users)
    except (ValueError, RecursionError):
        warn("Invalid notification roster. Sending without mentions.")
        return [], []


def public_context():
    repo = os.environ.get("GITHUB_REPOSITORY", "")
    ref = os.environ.get("NOTIFY_REF", os.environ.get("GITHUB_REF_NAME", ""))
    event = os.environ.get("GITHUB_EVENT_NAME", "")
    run_id = os.environ.get("GITHUB_RUN_ID", "")
    if not REPOSITORY.fullmatch(repo) or not re.fullmatch(r"[0-9]+", run_id):
        raise ValueError("Missing public GitHub run identity")
    ref = ref if REF.fullmatch(ref) else "unknown"
    event = event if re.fullmatch(r"[a-z_]{1,32}", event) else "unknown"
    return repo, ref, event, run_id


def job_duration(started_at, completed_at):
    try:
        started = datetime.fromisoformat(started_at.replace("Z", "+00:00"))
        completed = datetime.fromisoformat(completed_at.replace("Z", "+00:00"))
        if (
            started.tzinfo is not None
            and completed.tzinfo is not None
            and completed >= started
        ):
            return int((completed - started).total_seconds())
    except (AttributeError, ValueError, OverflowError):
        pass
    return None


class JobExecution(NamedTuple):
    conclusion: str | None
    attempt: int
    job_id: int | None
    elapsed_s: int | None


def run_jobs(expected):
    """Resolve each expected job to the attempt that actually executed it."""
    repo, _, _, run_id = public_context()
    jobs, elapsed = {}, None
    try:
        attempt = int(os.environ["GITHUB_RUN_ATTEMPT"])
        if attempt < 1:
            raise ValueError
        route = f"repos/{repo}/actions/runs/{run_id}/attempts"

        def api(endpoint, *options):
            output = subprocess.check_output(
                ["gh", "api", "--hostname", "github.com", endpoint, *options],
                env={
                    key: value
                    for key, value in os.environ.items()
                    if key not in (URL, SECRET, ROSTER, TARGETS)
                },
                stderr=subprocess.DEVNULL,
                timeout=20,
            )
            return json.loads(output)

        info = api(f"{route}/{attempt}")
        started = datetime.fromisoformat(info["run_started_at"].replace("Z", "+00:00"))
        elapsed = max(0, int(time.time() - started.timestamp()))
        if not expected:
            return jobs, elapsed

        executions = {}
        for number in range(1, attempt + 1):
            pages = api(f"{route}/{number}/jobs?per_page=100", "--paginate", "--slurp")
            seen = set()
            for page in pages:
                for job in page["jobs"]:
                    name = job["name"]
                    if name not in expected:
                        continue
                    if name in seen:
                        raise ValueError("Ambiguous job name")
                    seen.add(name)
                    # Partial reruns can copy prior jobs with new IDs and attempt
                    # numbers. Their original execution timestamps are retained.
                    timestamps = job["started_at"], job["completed_at"]
                    if executions.get(name) == timestamps:
                        continue
                    executions[name] = timestamps
                    jobs[name] = JobExecution(
                        job["conclusion"],
                        number,
                        job.get("id"),
                        job_duration(*timestamps),
                    )
    except (OSError, KeyError, TypeError, ValueError, subprocess.SubprocessError):
        # A later snapshot could contain a failure that supersedes an old pass.
        jobs.clear()
        warn("GitHub job metadata is incomplete.")
    return jobs, elapsed


def model_result(model, job, read_evidence):
    """Only a successful job with matching public evidence counts as a pass."""
    result = {
        "model": model,
        "status": "fail",
        "phase": "missing evidence",
        "score": None,
        "golden_score": None,
        "job_id": job.job_id if job else None,
        "job_elapsed_s": job.elapsed_s if job else None,
    }
    if job and job.conclusion in ("success", "failure", "timed_out"):
        try:
            status, phase, actual, golden = read_evidence(job.attempt)
        except (OSError, KeyError, TypeError, ValueError, RecursionError):
            return result
        result.update(score=score(actual), golden_score=score(golden))
        if job.conclusion == "success" and status == "pass":
            result["status"] = "pass"
        else:
            result["phase"] = phase if status == "fail" else "unknown"
    return result


def compact_duration(elapsed):
    if type(elapsed) is not int or elapsed < 0:
        return "—"
    hours, remainder = divmod(elapsed, 3600)
    minutes, seconds = divmod(remainder, 60)
    if hours:
        return f"{hours}h {minutes:02d}m"
    return f"{minutes}m" if minutes else f"{seconds}s"


def passing_rows(passes):
    model_width = max(len("Model"), max(len(row["model"]) for row in passes))
    score_width = len("100.00% (100.00%)")
    table = [
        "```text",
        f"{'Model':<{model_width}}  {'GSM8K (Golden)':<{score_width}}  Time",
    ]
    for row in passes:
        actual, golden = score(row.get("score")), score(row.get("golden_score"))
        reference = f"{golden:.2%}" if golden is not None else "—"
        accuracy = f"{actual:.2%} ({reference})" if actual is not None else "—"
        duration = compact_duration(row.get("job_elapsed_s"))
        table.append(
            f"{row['model']:<{model_width}}  {accuracy:<{score_width}}  {duration}"
        )
    return "\n".join([*table, "```"])


def make_payload(report, roster, weekday, *, version=None, hardware=None):
    repo, _, _, run_id = public_context()
    raw_version = os.environ.get("NOTIFY_VERSION", "") if version is None else version
    resolved_version = (
        raw_version
        if isinstance(raw_version, str)
        and len(raw_version) <= 64
        and VERSION.fullmatch(raw_version)
        else ""
    )
    raw_hw = os.environ.get("NOTIFY_HARDWARE", "") if hardware is None else hardware
    hw_label = (
        HARDWARE_LABELS.get(raw_hw.strip(), "") if isinstance(raw_hw, str) else ""
    )
    if resolved_version and hw_label:
        label = f"[sglang | {resolved_version} | {hw_label}]"
    elif resolved_version:
        label = f"[sglang | {resolved_version}]"
    elif hw_label:
        label = f"[{repo} | {hw_label}]"
    else:
        label = f"[{repo}]"
    rows = report["results"]
    if not isinstance(rows, list) or not rows:
        raise ValueError("Expected one or more result rows")
    failures, passes = [], []
    for row in rows:
        if (
            not isinstance(row, dict)
            or not isinstance(row.get("model"), str)
            or not MODEL.fullmatch(row["model"])
            or row.get("status") not in ("pass", "fail")
        ):
            raise ValueError("Invalid result row")
        (failures if row["status"] == "fail" else passes).append(row)

    title = f"{label} PPU Nightly 晨报"
    elapsed = report.get("elapsed_s")
    duration = "未知"
    if type(elapsed) is int and elapsed >= 0:
        hours, remainder = divmod(elapsed, 3600)
        minutes, seconds = divmod(remainder, 60)
        duration = f"{hours}h {minutes:02d}m {seconds:02d}s"
    link = f"https://github.com/{repo}/actions/runs/{run_id}"
    text = [
        f"### {title}",
        f"通过 **{len(passes)}/{len(rows)}** · 失败 **{len(failures)}** · "
        f"总耗时 {duration} · [整轮 Run]({link})",
    ]
    if failures:
        text.append(f"#### 🔴 失败用例 ({len(failures)})")
    failures_text = []
    for row in failures:
        phase = row.get("phase", "unknown")
        phase = phase if phase in PHASES else "unknown"
        details = [phase]
        actual, golden = score(row.get("score")), score(row.get("golden_score"))
        if actual is not None:
            reference = f"{golden:.2%}" if golden is not None else "—"
            details.append(f"GSM8K {actual:.2%} vs {reference}")
        sha = row.get("first_failing_sha")
        if isinstance(sha, str) and SHA.fullmatch(sha):
            details.append(f"first_failing_sha `{sha}`")
        details.append(f"耗时 {compact_duration(row.get('job_elapsed_s'))}")
        job_id = row.get("job_id")
        if type(job_id) is int and job_id > 0:
            details.append(f"[直达 Job]({link}/job/{job_id})")
        else:
            details.append(f"[整轮 Run]({link})")
        failures_text.append(f"- `{row['model']}` · {' · '.join(details)}")
    if failures_text:
        text.append("\n".join(failures_text))
    if passes:
        text += [f"#### 🟢 通过用例 ({len(passes)})", passing_rows(passes)]
    mobiles, users = (
        recipients(roster, [row["model"] for row in failures], weekday)
        if failures
        else ([], [])
    )
    payload = {"msgtype": "markdown", "markdown": {"title": title}}
    if mobiles or users:
        text += [
            " ".join(f"@{target}" for target in mobiles + users),
            "请被 @ 同学于 10:30 前群内回复初判归因（机器环境 / 框架算子回归 / 权重配置）",
        ]
        payload["at"] = {"atMobiles": mobiles, "atUserIds": users, "isAtAll": False}
    payload["markdown"]["text"] = "\n\n".join(text)
    return payload


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--nightly", type=Path, metavar="ARTIFACT_DIR")
    mode.add_argument("--report", type=Path, metavar="FILE")
    mode.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--version", default=None, metavar="VERSION")
    args = parser.parse_args(argv)
    if args.version is not None:
        version = normalize_version(args.version, "")
        if not version:
            warn("Invalid notification version.")
            return int(args.smoke_test)
    else:
        env_version = os.environ.get("NOTIFY_VERSION") or os.environ.get(
            "NOTIFY_NIGHTLY_VERSION", ""
        )
        version = normalize_version("", os.environ.get("NOTIFY_REF", ""), env_version)
    try:
        target = resolve_target(version)
    except (ValueError, RecursionError):
        warn("Invalid notification targets configuration.")
        return int(args.smoke_test)
    if target is None:
        if args.smoke_test:
            warn("Markdown webhook URL is not configured.")
            return 1
        return 0
    try:
        if args.smoke_test:
            prefix = f"[sglang | {version}] " if version else ""
            payload = {
                "msgtype": "markdown",
                "markdown": {
                    "title": f"{prefix}PPU CI",
                    "text": f"### {prefix}PPU CI webhook connectivity test",
                },
            }
        else:
            if args.nightly is not None:
                from ppu_notify_nightly import collect

                report = collect(args.nightly)
            else:
                report = json_file(args.report)
            weekday = WEEKDAYS[datetime.now(SHANGHAI).weekday()]
            payload = make_payload(
                report, os.environ.get(ROSTER, ""), weekday, version=version
            )
    except (OSError, KeyError, TypeError, ValueError, RecursionError):
        warn("Could not assemble the public CI notification.")
        return 0
    delivered = deliver(target.webhook_url, target.signing_secret, payload)
    if args.smoke_test and delivered:
        print("Markdown webhook accepted the connectivity test.")
    return int(args.smoke_test and not delivered)


if __name__ == "__main__":
    # Keep the module's identity stable when the Nightly collector imports it.
    sys.modules.setdefault("ppu_notify_summary", sys.modules[__name__])
    raise SystemExit(main())
