"""KV-canary startup refusal on Intel XPU.

The static KV-canary compatibility gate intentionally refuses non-CUDA devices
including ``--device xpu`` because XPU has no supported canary kernel.
"""

from __future__ import annotations

import subprocess
import sys
import unittest

from sglang.test.ci.ci_register import register_xpu_ci
from sglang.test.test_utils import DEFAULT_SMALL_MODEL_NAME_FOR_TEST, CustomTestCase

register_xpu_ci(est_time=600, suite="extra-scheduled-test-1-gpu-xpu")


class TestXPUCanaryRefusal(CustomTestCase):
    """Enabling --kv-canary on --device xpu must fail fast at startup."""

    def test_xpu_server_launch_refuses_kv_canary_at_startup(self) -> None:
        cmd = [
            sys.executable,
            "-m",
            "sglang.launch_server",
            "--model-path",
            DEFAULT_SMALL_MODEL_NAME_FOR_TEST,
            "--device",
            "xpu",
            "--kv-canary",
            "log",
            "--disable-decode-cuda-graph",
            "--disable-prefill-cuda-graph",
            "--port",
            "0",
        ]
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=180,
            check=False,
        )
        output = proc.stdout + proc.stderr
        self.assertNotEqual(proc.returncode, 0, output)
        self.assertIn("xpu has no supported canary kernel", output)


if __name__ == "__main__":
    unittest.main()
