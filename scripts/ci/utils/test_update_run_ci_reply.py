"""Offline tests for writing opt-in tier results into slash-command replies."""

import unittest
from unittest.mock import Mock

import slash_command_handler as handler
import update_run_ci_reply as reply
from github import GithubException, UnknownObjectException

MLU = reply.pending(11, 2)
PPU = reply.pending(22, 2)


def comment(body, author="github-actions[bot]"):
    return Mock(body=body, user=Mock(login=author))


def completed(conclusion="success", jobs=()):
    attempt = Mock(status="completed", conclusion=conclusion)
    attempt.jobs.return_value = jobs
    run = Mock()
    run.get_attempt.return_value = attempt
    return run


class TestRunCiReply(unittest.TestCase):
    def setUp(self):
        self.repo = Mock()
        self.issue = self.repo.get_issue.return_value
        self.run = {"id": 11, "run_attempt": 2, "pull_requests": [{"number": 5}]}

    def test_handler_marks_only_accepted_or_running_opt_in_reruns(self):
        for status, attempt, accepted, required, expected in [
            ("completed", 1, True, True, MLU),
            ("completed", 1, False, True, None),
            ("in_progress", 2, True, True, MLU),
            ("queued", 1, True, True, None),
            ("completed", 1, True, False, None),
        ]:
            with self.subTest(status=status, attempt=attempt, required=required):
                run = Mock(id=11, path="mlu", status=status, run_attempt=attempt)
                run.conclusion = "success"
                run.rerun.return_value = accepted
                self.repo.get_workflow_runs.return_value = [run]
                acted, message = handler._rerun_tier_workflows(
                    self.repo, Mock(), ["mlu"], {"mlu"} if required else set()
                )
                self.assertEqual(acted, accepted)
                marker = reply.WAITING.search(message)
                self.assertEqual(marker and marker[0], expected)

    def test_completion_updates_every_matching_bot_reply_once(self):
        first, second = comment(f"{MLU} {PPU}"), comment(f"already running: {MLU}")
        other = comment(reply.pending(11, 3))
        user = comment(MLU, "someone")
        self.issue.get_comments.return_value = [first, second, other, user]
        run = completed()
        self.repo.get_workflow_run.return_value = run
        reply.write_back(self.repo, {"workflow_run": self.run}, None)
        first.edit.assert_called_once_with(f"✅ success {PPU}")
        second.edit.assert_called_once_with("already running: ✅ success")
        other.edit.assert_not_called()
        user.edit.assert_not_called()
        run.get_attempt.assert_called_once_with(2)

    def test_fork_lookup_survives_a_push(self):
        self.run.update(
            pull_requests=[],
            head_repository={"owner": {"login": "fork"}},
            head_branch="feature",
        )
        self.repo.get_pulls.return_value = [Mock(number=5)]
        self.repo.get_workflow_run.return_value = completed("failure")
        waiting = comment(MLU)
        self.issue.get_comments.return_value = [waiting]
        reply.write_back(self.repo, {"workflow_run": self.run}, None)
        self.repo.get_pulls.assert_called_once_with(state="open", head="fork:feature")
        self.repo.get_issue.assert_called_once_with(5)
        waiting.edit.assert_called_once_with("❌ failure")

    def test_early_completion_then_second_tier_finishes(self):
        waiting = comment(f"MLU {MLU}\nPPU {PPU}")
        self.issue.get_comment.return_value = waiting
        running = Mock()
        running.get_attempt.return_value.status = "in_progress"
        self.repo.get_workflow_run.side_effect = [
            completed(),
            running,
            completed("cancelled"),
        ]
        reply.write_back(self.repo, {"issue": {"number": 5}}, "42")
        self.issue.get_comment.assert_called_once_with(42)
        self.issue.get_comments.assert_not_called()
        waiting.edit.assert_called_once_with(f"MLU ✅ success\nPPU {PPU}")
        waiting.body = waiting.edit.call_args.args[0]
        self.issue.get_comments.return_value = [waiting]
        self.run["id"] = 22
        reply.write_back(self.repo, {"workflow_run": self.run}, None)
        waiting.edit.assert_called_with("MLU ✅ success\nPPU 🚫 cancelled")
        waiting.body = waiting.edit.call_args.args[0]
        reply.write_back(self.repo, {"workflow_run": self.run}, None)
        self.assertEqual(waiting.edit.call_count, 2)

    def test_gate_skip_is_not_a_pass(self):
        gate = Mock(conclusion="success")
        gate.name = "Skip tests"
        self.repo.get_workflow_run.return_value = completed(jobs=[Mock(steps=[gate])])
        self.assertEqual(
            reply.attempt_result(self.repo, 11, 2), "⊘ skipped by the CI gate"
        )

    def test_missing_attempt_waits_but_deleted_run_does_not(self):
        missing = UnknownObjectException(404, {}, {})
        run = Mock()
        run.get_attempt.side_effect = missing
        self.repo.get_workflow_run.side_effect = [run, missing]
        waiting = comment(f"{MLU} {PPU}")
        reply.update_replies(self.repo, [waiting])
        waiting.edit.assert_called_once_with(f"{MLU} ❔ run not found")

    def test_read_failure_does_not_block_other_results(self):
        self.repo.get_workflow_run.side_effect = [
            GithubException(502, {}, {}),
            completed(),
        ]
        waiting = comment(f"{MLU} {PPU}")
        with self.assertRaises(GithubException):
            reply.update_replies(self.repo, [waiting])
        waiting.edit.assert_called_once_with(f"{MLU} ✅ success")
