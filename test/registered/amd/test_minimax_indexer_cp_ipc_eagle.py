"""EAGLE IPC candidate exchange on four ranks, including row-count changes and counter wrap."""

import functools
import unittest

import torch

from sglang.srt.utils import is_gfx95_supported, is_hip
from sglang.srt.utils.network import get_open_port
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.minimax_indexer_cp_ipc import _run_exchange, _spawn
from sglang.test.test_utils import CustomTestCase

# backend-specific: the exchange is gfx950 HIP IPC; the suite's MI35x box supplies 4 GPUs
register_amd_ci(est_time=60, suite="extra-b-test-large-8-gpu-amd-mi35x")

CASES = ((64, 4, False, 2, 1), (17, 4, True, 0, 1))


@unittest.skipUnless(
    is_hip() and is_gfx95_supported(),
    "MiniMax indexer CP is gfx950-only",
)
class TestMiniMaxIndexerCPExchange(CustomTestCase):
    def test_exchange_matches_the_native_selector_on_four_ranks(self):
        if torch.cuda.device_count() < 4:
            self.skipTest("needs 4 GPUs")
        procs = _spawn(functools.partial(_run_exchange, cases=CASES), get_open_port())
        for proc in procs:
            proc.join(timeout=600)
        hung = [proc for proc in procs if proc.is_alive()]
        for proc in hung:
            proc.kill()
        self.assertFalse(hung, "an exchange rank hung")
        self.assertEqual([proc.exitcode for proc in procs], [0] * 4)


if __name__ == "__main__":
    unittest.main()
