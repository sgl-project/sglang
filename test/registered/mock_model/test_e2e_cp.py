from __future__ import annotations

import os
import subprocess
import sys
import unittest

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.mock_model.utils import (
    MOCK_MODEL_PATH,
    mock_model_server_args,
    mock_model_server_env,
)
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=46, stage="extra-a", runner_config="2-gpu-large")


class TestE2EContextParallel(CustomTestCase):
    def test_cp_prefill_refuses_kv_canary_at_startup(self) -> None:
        # Prefill context parallelism partitions attention rows across CP ranks
        # and is intentionally refused by the static KV-canary startup gate.
        cmd = [
            sys.executable,
            "-m",
            "sglang.launch_server",
            "--model-path",
            MOCK_MODEL_PATH,
            "--port",
            "0",
            *mock_model_server_args(
                "--tp",
                "2",
                "--attn-cp-size",
                "2",
                "--enable-prefill-cp",
                "--cp-strategy",
                "zigzag",
                "--attention-backend",
                "fa3",
                "--kv-canary-real-data",
                "all",
                "--mem-fraction-static",
                "0.2",
                "--max-total-tokens",
                "4096",
                "--max-running-requests",
                "8",
                "--context-length",
                "256",
                "--cuda-graph-max-bs-decode",
                "4",
            ),
        ]
        proc = subprocess.run(
            cmd,
            env={**os.environ, **mock_model_server_env()},
            capture_output=True,
            text=True,
            timeout=180,
            check=False,
        )
        output = proc.stdout + proc.stderr
        self.assertNotEqual(proc.returncode, 0, output)
        self.assertIn(
            "prefill context parallelism partitions the attention rows", output
        )


if __name__ == "__main__":
    unittest.main()
