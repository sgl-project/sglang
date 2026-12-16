import runpy
import shlex
import sys
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestFdfoBenchmark(CustomTestCase):
    def preview(self, *args):
        script = (
            Path(__file__).resolve().parents[4] / "benchmark/dllm/bench_fdfo_overlap.py"
        )
        output = StringIO()
        with patch.object(sys, "argv", [str(script), *args]), redirect_stdout(output):
            runpy.run_path(str(script), run_name="__main__")
        return [shlex.split(line) for line in output.getvalue().splitlines()]

    def test_default_pair(self):
        off, _, on, _ = self.preview("--pairs", "1", "--port", "65534")
        self.assertIn("--disable-overlap-schedule", off)
        self.assertNotIn("--disable-overlap-schedule", on)
        self.assertEqual(off[off.index("--port") + 1], "65534")
        self.assertEqual(on[on.index("--port") + 1], "65535")
        for cmd in (off, on):
            self.assertEqual(cmd[cmd.index("--dllm-algorithm") + 1], "JointThreshold")
            config = Path(cmd[cmd.index("--dllm-algorithm-config") + 1])
            self.assertIn("vectorized_decoding: true", config.read_text())

    def test_one_server_without_joint_threshold_defaults(self):
        server, client = self.preview(
            "--dllm-algorithm", "LowConfidence", "--overlap", "on", "--port", "65535"
        )
        self.assertIn("LowConfidence", server)
        self.assertNotIn("--dllm-algorithm-config", server)
        self.assertNotIn("--disable-overlap-schedule", server)
        self.assertIn("http://127.0.0.1:65535", client)

    def test_custom_config_without_overlap(self):
        with TemporaryDirectory() as tmp:
            config = Path(tmp) / "low confidence.yaml"
            config.write_text("threshold: 0.95\n")
            server, _ = self.preview(
                "--overlap",
                "off",
                "--dllm-algorithm",
                "LowConfidence",
                "--dllm-algorithm-config",
                str(config),
            )
            self.assertIn("--disable-overlap-schedule", server)
            self.assertIn("LowConfidence", server)
            self.assertEqual(
                server[server.index("--dllm-algorithm-config") + 1], str(config)
            )


if __name__ == "__main__":
    unittest.main()
