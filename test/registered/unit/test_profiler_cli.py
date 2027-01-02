"""Regression test for the `python -m sglang.profiler` entry point."""

import runpy
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestProfilerEntryPoint(CustomTestCase):
    def test_default_activities_are_selected_by_server(self):
        """The default CLI request must let a CPU server choose CPU profiling."""
        for flags, expected in (
            ([], None),
            (["--no-gpu"], ["CPU"]),
            (["--gpu"], ["CPU", "GPU"]),
            (["--rocprof"], ["CPU", "GPU", "ROCPROF"]),
        ):
            with (
                self.subTest(flags=flags),
                tempfile.TemporaryDirectory() as output,
                patch.object(
                    sys, "argv", ["sglang.profiler", "--output-dir", output, *flags]
                ),
                patch("requests.get", return_value=Mock(json=lambda: {})),
                patch("requests.post") as post,
            ):
                runpy.run_module("sglang.profiler", run_name="__main__")
                payload = post.call_args.kwargs["json"]
                if expected is None:
                    self.assertNotIn("activities", payload)
                else:
                    self.assertEqual(payload["activities"], expected)

    def test_parser_takes_no_deprecated_argparse_parameters(self):
        """The parser must build without the BooleanOptionalAction parameters that
        argparse deprecated in Python 3.12 and rejects in 3.14."""
        result = subprocess.run(
            [
                sys.executable,
                "-W",
                "error::DeprecationWarning:argparse",
                "-m",
                "sglang.profiler",
                "--help",
            ],
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--profile-by-stage", result.stdout)
        self.assertIn("--rocprof", result.stdout)


if __name__ == "__main__":
    unittest.main()
