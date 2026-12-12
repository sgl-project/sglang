#!/usr/bin/env python3
"""
Write re-runs' results back into their /run-ci reply comments.

/run-ci, /run-extra-ci and /run-full-ci re-run opt-in tier workflows and reply
with one line per run. The slash-command handler ends the line of each
label-gated tier's run with an hourglass and a marker naming the run attempt
the line waits for, `<!--run-ci-reply:<run id>:<attempt>-->`.

run-ci-reply.yml runs this when such a run completes. It does not only finish
the run that triggered it: it finishes every waiting line on the PR whose
attempt has completed, reading each attempt's own result, and marks the line
`:done`. So two commands waiting on one attempt both get the result, and a
late event for an older attempt never fills a newer attempt's line.

The handler also dispatches run-ci-reply.yml for the PR right after posting a
reply, since a run can complete after the handler read its status but before
the reply exists, when that run's writer has already looked for it.

run-ci-reply.yml lets one writer run at a time per PR branch, dispatched
writers included. GitHub keeps
only the newest pending writer, and dropping the others loses nothing, since
the newest one finishes every line the dropped ones would have.
"""

import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

API = "https://api.github.com"
# The handler posts its reply after the re-run calls, so a run the gate skips
# can finish first.
FIND_DELAYS_SEC = [0, 10, 20, 30]
# Retries for a GitHub API read that fails with anything but 404.
READ_DELAYS_SEC = [0, 5, 15]
REPLY_AUTHOR = "github-actions[bot]"
WAITING_ICON = "⏳"
WAITING = re.compile(r"<!--run-ci-reply:(\d+):(\d+)-->")
# The pr-gate.yml step that runs only when the gate skipped the tests.
GATE_SKIP_STEP = "Skip tests"

RESULTS = {
    "success": "✅ success",
    "failure": "❌ failure",
    "cancelled": "🚫 cancelled",
    "timed_out": "⏰ timed out",
}


def marker(run_id, attempt):
    return f"<!--run-ci-reply:{run_id}:{attempt}-->"


def done_marker(run_id, attempt):
    return f"<!--run-ci-reply:{run_id}:{attempt}:done-->"


def result_text(conclusion, skipped_at_gate):
    if skipped_at_gate:
        return "⊘ skipped by the CI gate"
    return RESULTS.get(conclusion, f"❔ {conclusion}")


def waiting_attempts(body):
    """The (run id, attempt) pairs body has lines waiting for."""
    return {(int(r), int(a)) for r, a in WAITING.findall(body or "")}


def update_body(body, results):
    """
    body with each waiting line whose attempt is in results finished, or None
    if none is. results maps (run id, attempt) to the text to write.
    """
    lines, changed = [], False
    for line in body.splitlines(keepends=True):
        for key, text in results.items():
            if marker(*key) in line:
                line = line.replace(WAITING_ICON, text, 1).replace(
                    marker(*key), done_marker(*key)
                )
                changed = True
        lines.append(line)
    return "".join(lines) if changed else None


def skipped_at_gate(jobs):
    return any(
        step.get("name") == GATE_SKIP_STEP and step.get("conclusion") == "success"
        for job in jobs
        for step in job.get("steps") or []
    )


def _gh(method, path, token, body=None):
    req = urllib.request.Request(
        path if path.startswith("http") else f"{API}{path}",
        data=json.dumps(body).encode() if body is not None else None,
        method=method,
        headers={
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        },
    )
    with urllib.request.urlopen(req, timeout=15) as resp:
        return json.loads(resp.read() or b"null")


def _paginate(path, token, key=None):
    sep = "&" if "?" in path else "?"
    page = 1
    while True:
        data = _gh("GET", f"{path}{sep}per_page=100&page={page}", token)
        items = data[key] if key else data
        yield from items
        if len(items) < 100:
            return
        page += 1


def _pr_numbers(repo, token, head_owner, head_branch, known=()):
    """The open PRs whose head is head_owner:head_branch, plus known."""
    prs = set(known)
    # No SHA check: the PR may have moved on since the run started, and its
    # reply still waits for the run.
    if head_owner and head_branch:
        head = urllib.parse.quote(f"{head_owner}:{head_branch}")
        prs.update(
            pr["number"]
            for pr in _gh("GET", f"/repos/{repo}/pulls?state=open&head={head}", token)
        )
    return sorted(prs)


def _waiting_replies(repo, prs, token):
    """The handler's replies on prs that still have a line waiting."""
    return [
        comment
        for pr in prs
        for comment in _paginate(f"/repos/{repo}/issues/{pr}/comments", token)
        if comment["user"]["login"] == REPLY_AUTHOR
        and waiting_attempts(comment["body"])
    ]


def _read(path, token):
    """GET path, retrying failures other than 404, which is raised at once."""
    for delay in READ_DELAYS_SEC:
        time.sleep(delay)
        try:
            return _gh("GET", path, token)
        except urllib.error.HTTPError as e:
            if e.code == 404:
                raise
            error = e
        except urllib.error.URLError as e:
            error = e
    raise error


def _attempt_result(repo, run_id, attempt, token):
    """The result text of a completed run attempt, or None while it runs."""
    path = f"/repos/{repo}/actions/runs/{run_id}/attempts/{attempt}"
    try:
        run = _read(path, token)
    except urllib.error.HTTPError as e:
        if e.code != 404:
            raise
        # The handler predicts a re-run's attempt number, which can 404 until
        # the re-run shows up; only a deleted run never completes.
        if _run_exists(repo, run_id, token):
            return None
        return "❔ run not found"
    if run["status"] != "completed":
        return None
    jobs = _paginate(f"{path}/jobs", token, key="jobs")
    return result_text(
        conclusion=run["conclusion"], skipped_at_gate=skipped_at_gate(list(jobs))
    )


def _run_exists(repo, run_id, token):
    try:
        _read(f"/repos/{repo}/actions/runs/{run_id}", token)
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return False
        raise
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, help="owner/repo")
    args = ap.parse_args()
    token = os.environ["GITHUB_TOKEN"]
    with open(os.environ["GITHUB_EVENT_PATH"], encoding="utf-8") as f:
        event = json.load(f)

    if os.environ["GITHUB_EVENT_NAME"] == "workflow_dispatch":
        inputs = event["inputs"]
        # Other PRs from the same head share the concurrency group, so this
        # writer may have replaced one of theirs.
        prs = _pr_numbers(
            repo=args.repo,
            token=token,
            head_owner=inputs["head_repo"].split("/")[0],
            head_branch=inputs["head_branch"],
            known=[int(inputs["pr"])],
        )
        replies = _waiting_replies(repo=args.repo, prs=prs, token=token)
    else:
        prs, replies = _replies_for_run(
            run=event["workflow_run"], repo=args.repo, token=token
        )
    if not replies:
        print(f"No reply on {prs} has a line waiting; nothing to update.")
        return 0
    unread = _finish_replies(repo=args.repo, replies=replies, token=token)
    for (run_id, attempt), error in sorted(unread.items()):
        print(f"::error::Could not read run {run_id} attempt {attempt}: {error}")
    return 1 if unread else 0


def _replies_for_run(run, repo, token):
    """
    The PRs of a completed run and their waiting replies, after waiting for
    the reply that holds the run's own line.
    """
    trigger = (run["id"], run["run_attempt"])
    head_repo = run.get("head_repository") or {}
    # pull_requests is empty for fork PRs, hence the lookup by head.
    prs = _pr_numbers(
        repo=repo,
        token=token,
        head_owner=(head_repo.get("owner") or {}).get("login"),
        head_branch=run.get("head_branch"),
        known=[pr["number"] for pr in run.get("pull_requests") or []],
    )
    replies = []
    if not prs:
        return prs, replies
    for delay in FIND_DELAYS_SEC:
        time.sleep(delay)
        replies = _waiting_replies(repo=repo, prs=prs, token=token)
        if any(trigger in waiting_attempts(c["body"]) for c in replies):
            break
    return prs, replies


def _finish_replies(repo, replies, token):
    """
    Finish each waiting line in replies whose attempt has completed, and
    return the attempts that could not be read, which stay waiting. replies
    are issue comments as the REST API returns them: url, html_url and body.
    """
    results, unread = {}, {}
    for key in set().union(*(waiting_attempts(c["body"]) for c in replies)):
        try:
            text = _attempt_result(repo, *key, token)
        except urllib.error.URLError as e:
            unread[key] = e
            continue
        if text is not None:
            results[key] = text
    for comment in replies:
        body = update_body(body=comment["body"], results=results)
        if body is not None:
            _gh("PATCH", comment["url"], token, body={"body": body})
            print(f"Updated {comment['html_url']}")
    for (run_id, attempt), text in sorted(results.items()):
        print(f"Run {run_id} attempt {attempt}: {text}")
    return unread


if __name__ == "__main__":
    sys.exit(main())
