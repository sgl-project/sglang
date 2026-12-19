"""Unit tests for the checkpoint-engine update script's torchrun launcher."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import contextlib
import io
import sys
import unittest
from unittest.mock import MagicMock, patch

from sglang.srt.checkpoint_engine import update
from sglang.test.test_utils import CustomTestCase


class TestRunWithTorchrun(CustomTestCase):
    def _launch(self, argv):
        stderr = io.StringIO()
        with (
            patch.object(sys, "argv", ["update.py", *argv]),
            patch.object(
                update.subprocess, "run", return_value=MagicMock(returncode=0)
            ) as run,
            contextlib.redirect_stderr(stderr),
            self.assertRaises(SystemExit),
        ):
            update.run_with_torchrun()
        return stderr.getvalue(), run.call_args.args[0]

    def test_running_line_redacts_the_admin_key(self):
        """The `Running:` line must not carry the --admin-api-key value in any spelling."""
        for argv in (
            ["--admin-api-key", "sk-test-placeholder"],
            ["--admin-api-key=sk-test-placeholder"],
            ["--admin-api", "sk-test-placeholder"],
        ):
            with self.subTest(argv=argv):
                stderr, cmd = self._launch(["--inference-parallel-size", "2", *argv])
                self.assertIn("Running: torchrun --nproc-per-node=2", stderr)
                self.assertIn(argv[0].partition("=")[0], stderr)
                self.assertNotIn("sk-test-placeholder", stderr)
                # Only the printed line is redacted; torchrun gets the key.
                self.assertEqual(cmd[-len(argv) :], argv)

    def test_running_line_redacts_a_pasted_watermark_config(self):
        """The line is printed before argv is parsed, so a pasted --watermark-config key must not echo."""
        for argv in (
            ["--watermark-config", '{"key": "wm-test-placeholder"}'],
            ['--watermark-config={"key": "wm-test-placeholder"}'],
        ):
            with self.subTest(argv=argv):
                stderr, cmd = self._launch(argv)
                self.assertIn("--watermark-config", stderr)
                self.assertNotIn("wm-test-placeholder", stderr)
                self.assertEqual(cmd[-len(argv) :], argv)


if __name__ == "__main__":
    unittest.main()
