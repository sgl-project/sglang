#!/usr/bin/env python3
"""Replace pending opt-in CI results in the bot's original command replies."""

import json
import os
import re
from functools import cache

from github import Auth, Github, GithubException, UnknownObjectException
from requests import RequestException
from run_ci_approval import skipped_at_gate

WAITING = re.compile(r"⏳ <!--run-ci-reply:(\d+):(\d+)-->")
RESULTS = {
    "success": "✅ success",
    "failure": "❌ failure",
    "cancelled": "🚫 cancelled",
    "timed_out": "⏰ timed out",
}


def pending(run_id, attempt):
    return f"⏳ <!--run-ci-reply:{run_id}:{attempt}-->"


def attempt_result(repo, run_id, attempt):
    try:
        run = repo.get_workflow_run(run_id)
    except UnknownObjectException:
        return "❔ run not found"

    # A newly requested attempt can be invisible even though the run exists.
    try:
        run = run.get_attempt(attempt)
    except UnknownObjectException:
        return None
    if run.status != "completed":
        return None
    if skipped_at_gate(run):
        return "⊘ skipped by the CI gate"
    return RESULTS.get(run.conclusion, f"❔ {run.conclusion}")


def comments_for_run(repo, run):
    prs = {pr["number"] for pr in run.get("pull_requests") or []}
    # Fork runs can have no PRs in the payload. A later push may have moved
    # the branch, so identify the reply by its marker, not the current SHA.
    if not prs and run.get("head_repository") and run.get("head_branch"):
        head = f"{run['head_repository']['owner']['login']}:{run['head_branch']}"
        prs.update(pr.number for pr in repo.get_pulls(state="open", head=head))
    for number in prs:
        yield from repo.get_issue(number).get_comments()


def update_replies(repo, comments, only=None):
    errors = []

    @cache
    def result(run_id, attempt):
        key = (int(run_id), int(attempt))
        if only is not None and key != only:
            return None
        try:
            return attempt_result(repo, *key)
        except (GithubException, RequestException) as error:
            # Keep the marker and finish the other tiers before failing the job.
            errors.append(error)
            print(f"Could not read run {run_id} attempt {attempt}: {error}")
            return None

    for comment in comments:
        if not comment.body or comment.user.login != "github-actions[bot]":
            continue
        body = WAITING.sub(lambda m: result(*m.groups()) or m[0], comment.body)
        if body != comment.body:
            comment.edit(body)
    if errors:
        raise errors[0]


def write_back(repo, event, reply_id):
    if "workflow_run" in event:
        run = event["workflow_run"]
        key = (run["id"], run["run_attempt"])
        update_replies(repo, comments_for_run(repo, run), only=key)
    else:
        # Check once after posting, in case completion beat the comment.
        issue = repo.get_issue(event["issue"]["number"])
        update_replies(repo, [issue.get_comment(int(reply_id))])


if __name__ == "__main__":
    with open(os.environ["GITHUB_EVENT_PATH"], encoding="utf-8") as f:
        event = json.load(f)
    with Github(auth=Auth.Token(os.environ["GITHUB_TOKEN"]), per_page=100) as gh:
        repo = gh.get_repo(os.environ["GITHUB_REPOSITORY"])
        write_back(repo, event, os.environ.get("REPLY_ID"))
