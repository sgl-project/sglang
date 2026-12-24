"""MORI EPv2 dispatch/combine on its AsyncLL kernels across eight GPUs.

Launches the round trip in test/manual/dsv4/test_mori_epv2_dispatcher.py, whose
workers check that every row comes back from its experts with the right value, for
both AsyncLL transports, with one batch and with two overlapped micro-batches.
"""

import os
import subprocess
import unittest
from pathlib import Path

from sglang.srt.utils import kill_process_tree
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=80, suite="base-c-test-large-8-gpu-amd-mi35x")

WORKER = (
    Path(__file__).resolve().parents[2] / "manual/dsv4/test_mori_epv2_dispatcher.py"
)
TIMEOUT = 300


class TestMoriEpv2AsyncLL(CustomTestCase):
    def _round_trip(self, **env):
        proc = subprocess.Popen(
            ["torchrun", "--standalone", "--nproc_per_node=8", str(WORKER)],
            env={**os.environ, "MODE": "low_latency", **env},
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        try:
            output, _ = proc.communicate(timeout=TIMEOUT)
        finally:
            # A hung rank would keep its VRAM and fail the next test in the suite.
            kill_process_tree(proc.pid)
        self.assertEqual(proc.returncode, 0, output[-8000:])
        self.assertIn('"async_ll": true' if "TBO" in env else "async_ll=True", output)

    def test_low_latency_round_trip(self):
        for sdma in ("0", "1"):
            for case in (
                {"FP4": "1", "GRAPH_REPLAYS": "2"},
                {"TBO": "1", "TEST_CUDA_GRAPH": "1"},
            ):
                with self.subTest(sdma=sdma, **case):
                    self._round_trip(MORI_ENABLE_SDMA=sdma, **case)


if __name__ == "__main__":
    unittest.main()
