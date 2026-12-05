"""Offline tests for writing a re-run's result into its /run-ci reply."""

import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import update_run_ci_reply as reply  # noqa: E402

REPLY = (
    "🚀 [`PR Test (MLU)`](https://x/runs/11) re-run: ⏳ <!--run-ci-reply:11-->\n"
    "🚀 [`PR Test (PPU)`](https://x/runs/22) re-run: ⏳ <!--run-ci-reply:22-->\n"
)


class FakeGitHub:
    """The comment and run endpoints the writer calls, over one reply."""

    def __init__(self, body, author=reply.REPLY_AUTHOR, jobs=()):
        self.comment = {
            "url": "https://api.github.com/repos/o/r/issues/comments/7",
            "html_url": "https://github.com/o/r/pull/5#issuecomment-7",
            "user": {"login": author},
            "body": body,
        }
        self.jobs = list(jobs)
        self.patches = 0

    def gh(self, method, path, token, body=None):
        if method == "PATCH":
            self.patches += 1
            self.comment["body"] = body["body"]
        return self.comment

    def paginate(self, path, token, key=None):
        return self.jobs if key == "jobs" else [self.comment]


def run_main(fake, run):
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump({"workflow_run": run}, f)
    env = {"GITHUB_TOKEN": "t", "GITHUB_EVENT_PATH": f.name}
    with (
        patch.dict(os.environ, env),
        patch.object(sys, "argv", ["update_run_ci_reply.py", "--repo", "o/r"]),
        patch.object(reply, "_gh", fake.gh),
        patch.object(reply, "_paginate", fake.paginate),
        patch.object(reply, "FIND_DELAYS_SEC", [0]),
        redirect_stdout(io.StringIO()),
    ):
        code = reply.main()
    os.unlink(f.name)
    return code


def mlu_run(conclusion="success"):
    return {
        "id": 11,
        "run_attempt": 2,
        "conclusion": conclusion,
        "pull_requests": [{"number": 5}],
        "head_sha": "abc",
    }


class TestUpdateRunCiReply(unittest.TestCase):
    def test_update_body_finishes_only_its_own_line(self):
        body = reply.update_body(body=REPLY, run_id=11, text="✅ success")
        self.assertEqual(
            body.splitlines()[0],
            "🚀 [`PR Test (MLU)`](https://x/runs/11) re-run: ✅ success "
            "<!--run-ci-reply:11:done-->",
        )
        self.assertEqual(body.splitlines()[1], REPLY.splitlines()[1])
        self.assertIsNone(reply.update_body(body=body, run_id=11, text="❌ failure"))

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

    def test_main_writes_the_result(self):
        fake = FakeGitHub(REPLY)
        self.assertEqual(run_main(fake, mlu_run("failure")), 0)
        self.assertIn(
            "re-run: ❌ failure <!--run-ci-reply:11:done-->", fake.comment["body"]
        )
        self.assertIn("<!--run-ci-reply:22-->", fake.comment["body"])

    def test_main_ignores_a_reply_someone_else_wrote(self):
        fake = FakeGitHub(REPLY, author="someone")
        self.assertEqual(run_main(fake, mlu_run()), 0)
        self.assertEqual(fake.patches, 0)

    def test_main_leaves_a_finished_line_alone(self):
        fake = FakeGitHub(reply.update_body(body=REPLY, run_id=11, text="✅ success"))
        self.assertEqual(run_main(fake, mlu_run("failure")), 0)
        self.assertEqual(fake.patches, 0)


if __name__ == "__main__":
    unittest.main()
