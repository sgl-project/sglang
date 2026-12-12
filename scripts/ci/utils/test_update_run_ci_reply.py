"""Offline tests for writing re-runs' results into their /run-ci replies."""

import io
import json
import os
import sys
import tempfile
import unittest
import urllib.error
from contextlib import redirect_stdout
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import update_run_ci_reply as reply  # noqa: E402

REPLY = (
    "🚀 [`PR Test (MLU)`](https://x/runs/11) re-run: ⏳ <!--run-ci-reply:11:2-->\n"
    "🚀 [`PR Test (PPU)`](https://x/runs/22) re-run: ⏳ <!--run-ci-reply:22:2-->\n"
)


class FakeGitHub:
    """The comment, PR and run-attempt endpoints the writer calls."""

    def __init__(
        self,
        bodies,
        attempts,
        author=reply.REPLY_AUTHOR,
        jobs=(),
        prs=(),
        deleted_runs=(),
    ):
        self.comments = [
            {
                "url": f"https://api.github.com/repos/o/r/issues/comments/{i}",
                "html_url": f"https://github.com/o/r/pull/5#issuecomment-{i}",
                "user": {"login": author},
                "body": body,
            }
            for i, body in enumerate(bodies)
        ]
        # (run id, attempt) -> (status, conclusion), an HTTP error code, or a
        # list of those served one per read.
        self.attempts = attempts
        self.deleted_runs = set(deleted_runs)
        self.jobs = list(jobs)
        self.prs = list(prs)
        self.patches = 0

    def gh(self, method, path, token, body=None):
        if method == "PATCH":
            self.patches += 1
            comment = next(c for c in self.comments if c["url"] == path)
            comment["body"] = body["body"]
            return comment
        if "/pulls?" in path:
            return [{"number": n} for n in self.prs]
        run_path = path.split("/runs/")[1]
        if "/attempts/" not in run_path:
            if int(run_path) in self.deleted_runs:
                raise urllib.error.HTTPError(path, 404, "error", None, None)
            return {"id": int(run_path)}
        run_id, attempt = run_path.split("/attempts/")
        state = self.attempts[(int(run_id), int(attempt))]
        if isinstance(state, list):
            state = state.pop(0) if len(state) > 1 else state[0]
        if isinstance(state, int):
            raise urllib.error.HTTPError(path, state, "error", None, None)
        status, conclusion = state
        return {"status": status, "conclusion": conclusion}

    def paginate(self, path, token, key=None):
        return self.jobs if key == "jobs" else self.comments


def run_main(fake, run=None, dispatch_pr=None):
    if dispatch_pr is None:
        event_name, event = "workflow_run", {"workflow_run": run}
    else:
        inputs = {
            "pr": str(dispatch_pr),
            "head_repo": "fork-owner/sglang",
            "head_branch": "feature",
        }
        event_name, event = "workflow_dispatch", {"inputs": inputs}
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump(event, f)
    env = {
        "GITHUB_TOKEN": "t",
        "GITHUB_EVENT_PATH": f.name,
        "GITHUB_EVENT_NAME": event_name,
    }
    with (
        patch.dict(os.environ, env),
        patch.object(sys, "argv", ["update_run_ci_reply.py", "--repo", "o/r"]),
        patch.object(reply, "_gh", fake.gh),
        patch.object(reply, "_paginate", fake.paginate),
        patch.object(reply, "FIND_DELAYS_SEC", [0]),
        patch.object(reply, "READ_DELAYS_SEC", [0, 0, 0]),
        redirect_stdout(io.StringIO()),
    ):
        code = reply.main()
    os.unlink(f.name)
    return code


def mlu_run(attempt=2, pull_requests=({"number": 5},)):
    return {
        "id": 11,
        "run_attempt": attempt,
        "pull_requests": list(pull_requests),
        "head_repository": {"owner": {"login": "fork-owner"}},
        "head_branch": "feature",
    }


class TestUpdateRunCiReply(unittest.TestCase):
    def test_update_body_finishes_only_the_given_attempts(self):
        body = reply.update_body(body=REPLY, results={(11, 2): "✅ success"})
        self.assertEqual(
            body.splitlines()[0],
            "🚀 [`PR Test (MLU)`](https://x/runs/11) re-run: ✅ success "
            "<!--run-ci-reply:11:2:done-->",
        )
        self.assertEqual(body.splitlines()[1], REPLY.splitlines()[1])
        self.assertEqual(reply.waiting_attempts(body), {(22, 2)})
        self.assertIsNone(reply.update_body(body=body, results={(11, 2): "❌"}))

    def test_result_text(self):
        self.assertEqual(reply.result_text("failure", False), "❌ failure")
        self.assertEqual(
            reply.result_text("action_required", False), "❔ action_required"
        )
        self.assertEqual(reply.result_text("success", True), "⊘ skipped by the CI gate")

    def test_skipped_at_gate_reads_the_gate_step(self):
        gate = {"steps": [{"name": "Skip tests", "conclusion": "success"}]}
        ran = {"steps": [{"name": "Skip tests", "conclusion": "skipped"}]}
        self.assertTrue(reply.skipped_at_gate([ran, gate]))
        self.assertFalse(reply.skipped_at_gate([ran, {"steps": None}]))

    def test_main_finishes_every_completed_line(self):
        # PPU finished first; whichever writer runs later fills both lines, so
        # a writer that overwrote another's edit cannot leave it waiting.
        fake = FakeGitHub(
            [REPLY],
            {(11, 2): ("completed", "failure"), (22, 2): ("completed", "success")},
        )
        self.assertEqual(run_main(fake, mlu_run()), 0)
        body = fake.comments[0]["body"]
        self.assertIn("re-run: ❌ failure <!--run-ci-reply:11:2:done-->", body)
        self.assertIn("re-run: ✅ success <!--run-ci-reply:22:2:done-->", body)

    def test_main_leaves_a_running_attempt_waiting(self):
        fake = FakeGitHub(
            [REPLY],
            {(11, 2): ("completed", "success"), (22, 2): ("in_progress", None)},
        )
        run_main(fake, mlu_run())
        self.assertEqual(reply.waiting_attempts(fake.comments[0]["body"]), {(22, 2)})

    def test_main_finishes_every_reply_waiting_on_the_attempt(self):
        in_flight = (
            "🚀 [`PR Test (MLU)`](https://x/runs/11) is already in_progress for "
            "this commit, so it was not re-run: ⏳ <!--run-ci-reply:11:2-->\n"
        )
        fake = FakeGitHub(
            [REPLY, in_flight],
            {(11, 2): ("completed", "success"), (22, 2): ("in_progress", None)},
        )
        run_main(fake, mlu_run())
        for comment in fake.comments:
            self.assertIn("<!--run-ci-reply:11:2:done-->", comment["body"])

    def test_main_does_not_fill_a_newer_attempt_with_an_older_result(self):
        newer = REPLY.replace(":11:2-->", ":11:3-->")
        fake = FakeGitHub(
            [newer], {(11, 3): ("in_progress", None), (22, 2): ("in_progress", None)}
        )
        run_main(fake, mlu_run(attempt=2))
        self.assertEqual(fake.patches, 0)

    def test_main_finds_a_fork_pr_by_its_branch(self):
        # pull_requests is empty for forks, and the PR head may have moved on.
        fake = FakeGitHub(
            [REPLY],
            {(11, 2): ("completed", "success"), (22, 2): ("in_progress", None)},
            prs=[5],
        )
        run_main(fake, mlu_run(pull_requests=()))
        self.assertIn("<!--run-ci-reply:11:2:done-->", fake.comments[0]["body"])

    def test_a_deleted_run_does_not_block_the_other_lines(self):
        fake = FakeGitHub(
            [REPLY],
            {(11, 2): ("completed", "success"), (22, 2): 404},
            deleted_runs=[22],
        )
        run_main(fake, mlu_run())
        body = fake.comments[0]["body"]
        self.assertIn("✅ success <!--run-ci-reply:11:2:done-->", body)
        self.assertIn("❔ run not found <!--run-ci-reply:22:2:done-->", body)

    def test_a_predicted_attempt_not_yet_visible_stays_waiting(self):
        # The run exists, but the re-run's attempt does not show up yet.
        fake = FakeGitHub([REPLY], {(11, 2): ("completed", "success"), (22, 2): 404})
        self.assertEqual(run_main(fake, mlu_run()), 0)
        self.assertEqual(reply.waiting_attempts(fake.comments[0]["body"]), {(22, 2)})

    def test_a_transient_read_error_is_retried(self):
        fake = FakeGitHub(
            [REPLY],
            {
                (11, 2): ("completed", "success"),
                (22, 2): [502, ("completed", "failure")],
            },
        )
        self.assertEqual(run_main(fake, mlu_run()), 0)
        self.assertIn(
            "❌ failure <!--run-ci-reply:22:2:done-->", fake.comments[0]["body"]
        )

    def test_an_unreadable_run_stays_waiting_and_fails_the_job(self):
        fake = FakeGitHub([REPLY], {(11, 2): ("completed", "success"), (22, 2): 502})
        self.assertEqual(run_main(fake, mlu_run()), 1)
        body = fake.comments[0]["body"]
        self.assertIn("✅ success <!--run-ci-reply:11:2:done-->", body)
        self.assertEqual(reply.waiting_attempts(body), {(22, 2)})

    def test_a_dispatch_finishes_the_completed_lines_on_its_pr(self):
        # The handler dispatches this after posting, for runs that completed
        # before the reply existed.
        fake = FakeGitHub(
            [REPLY],
            {(11, 2): ("completed", "success"), (22, 2): ("in_progress", None)},
        )
        self.assertEqual(run_main(fake, dispatch_pr=5), 0)
        self.assertEqual(reply.waiting_attempts(fake.comments[0]["body"]), {(22, 2)})
        self.assertIn("<!--run-ci-reply:11:2:done-->", fake.comments[0]["body"])

    def test_a_dispatch_also_covers_other_prs_from_the_same_head(self):
        # It shares the concurrency group with their writers and may replace one.
        fake = FakeGitHub(
            [REPLY],
            {(11, 2): ("completed", "success"), (22, 2): ("in_progress", None)},
            prs=[5, 6],
        )
        paths = []
        paginate = fake.paginate
        fake.paginate = lambda path, token, key=None: (
            paths.append(path) or paginate(path, token, key)
        )
        run_main(fake, dispatch_pr=5)
        self.assertIn("/repos/o/r/issues/6/comments", paths)

    def test_main_ignores_a_reply_someone_else_wrote(self):
        fake = FakeGitHub([REPLY], {}, author="someone")
        self.assertEqual(run_main(fake, mlu_run()), 0)
        self.assertEqual(fake.patches, 0)


if __name__ == "__main__":
    unittest.main()
