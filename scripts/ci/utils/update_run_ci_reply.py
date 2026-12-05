#!/usr/bin/env python3
"""
Write a re-run's result back into its /run-ci reply comment.

/run-ci, /run-extra-ci and /run-full-ci re-run opt-in tier workflows and reply
with one line per run. The slash-command handler ends the line of each
label-gated tier's run with an hourglass and a marker naming the run,
`<!--run-ci-reply:<run id>-->`.

run-ci-reply.yml runs this when such a run completes: it finds the PR and the
handler's reply that carries the run's marker, swaps the hourglass for the
result, and marks the line `:done` so a later attempt leaves it alone.

Two runs can finish at once and edit the same reply. Each writer changes only
its own line, so after the PATCH it reads the reply back and tries again if
another writer's edit replaced its own.
"""

import argparse
import json
import os
import sys
import time
import urllib.parse
import urllib.request

API = "https://api.github.com"
# The handler posts its reply after the re-run calls, so a run the gate skips
# can finish first.
FIND_DELAYS_SEC = [0, 10, 20, 30]
WRITE_ATTEMPTS = 3
REPLY_AUTHOR = "github-actions[bot]"
WAITING_ICON = "⏳"
# The pr-gate.yml step that runs only when the gate skipped the tests.
GATE_SKIP_STEP = "Skip tests"

RESULTS = {
    "success": "✅ success",
    "failure": "❌ failure",
    "cancelled": "🚫 cancelled",
    "timed_out": "⏰ timed out",
}


def marker(run_id):
    return f"<!--run-ci-reply:{run_id}-->"


def done_marker(run_id):
    return f"<!--run-ci-reply:{run_id}:done-->"


def result_text(conclusion, skipped_at_gate):
    if skipped_at_gate:
        return "⊘ skipped by the CI gate"
    return RESULTS.get(conclusion, f"❔ {conclusion}")


def update_body(body, run_id, text):
    """body with the run's waiting line finished, or None if it has none."""
    waiting = marker(run_id)
    if waiting not in body:
        return None
    lines = []
    for line in body.splitlines(keepends=True):
        if waiting in line:
            line = line.replace(WAITING_ICON, text, 1).replace(
                waiting, done_marker(run_id)
            )
        lines.append(line)
    return "".join(lines)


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


def _pr_number(run, repo, token):
    """The open PR a workflow_run belongs to, or None."""
    if run.get("pull_requests"):
        return run["pull_requests"][0]["number"]
    # pull_requests is empty for fork PRs; look the PR up by its head.
    head_repo, branch = run.get("head_repository"), run.get("head_branch")
    if not head_repo or not branch:
        return None
    head = urllib.parse.quote(f"{head_repo['owner']['login']}:{branch}")
    prs = _gh("GET", f"/repos/{repo}/pulls?state=open&head={head}", token)
    match = next((p for p in prs if p["head"]["sha"] == run["head_sha"]), None)
    return match["number"] if match else None


def _find_reply(repo, pr, run_id, token):
    for delay in FIND_DELAYS_SEC:
        time.sleep(delay)
        for comment in _paginate(f"/repos/{repo}/issues/{pr}/comments", token):
            if comment["user"]["login"] == REPLY_AUTHOR and marker(run_id) in (
                comment["body"] or ""
            ):
                return comment
    return None


def _run_result(run, repo, token):
    jobs = _paginate(
        f"/repos/{repo}/actions/runs/{run['id']}/attempts/{run['run_attempt']}/jobs",
        token,
        key="jobs",
    )
    return result_text(
        conclusion=run["conclusion"], skipped_at_gate=skipped_at_gate(list(jobs))
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, help="owner/repo")
    args = ap.parse_args()
    token = os.environ["GITHUB_TOKEN"]
    with open(os.environ["GITHUB_EVENT_PATH"], encoding="utf-8") as f:
        run = json.load(f)["workflow_run"]
    run_id = run["id"]

    pr = _pr_number(run=run, repo=args.repo, token=token)
    if pr is None:
        print(f"Run {run_id} belongs to no open PR; nothing to update.")
        return 0
    text = _run_result(run=run, repo=args.repo, token=token)

    for _ in range(WRITE_ATTEMPTS):
        comment = _find_reply(repo=args.repo, pr=pr, run_id=run_id, token=token)
        if comment is None:
            print(f"No reply on #{pr} waits for run {run_id}; nothing to update.")
            return 0
        body = update_body(body=comment["body"], run_id=run_id, text=text)
        _gh("PATCH", comment["url"], token, body={"body": body})
        if done_marker(run_id) in _gh("GET", comment["url"], token)["body"]:
            print(f"Run {run_id}: {text} in {comment['html_url']}")
            return 0
        print("Another run edited the reply at the same time; trying again.")
    print(f"WARNING: could not write run {run_id}'s result in {WRITE_ATTEMPTS} tries.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
