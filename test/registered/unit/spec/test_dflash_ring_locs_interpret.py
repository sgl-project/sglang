"""The DFLASH draft KV ring kernels on CPU, through the Triton interpreter: a
paged ring's ``block_locs`` and the fused draft-block prepare must keep writing
what the torch ring formula and the unfused prepare do."""

import os
import subprocess
import sys
import unittest

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

_KERNEL_TEST = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "..",
    "..",
    "kernels",
    "ops",
    "speculative",
    "test_dflash_ring_locs.py",
)


class TestDFlashRingLocsInterpret(CustomTestCase):
    def test_kernel_tests_pass_under_the_interpreter(self):
        # The interpreter is chosen when the kernels are decorated, so it needs its own process.
        run = subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                "-q",
                "-p",
                "no:cacheprovider",
                _KERNEL_TEST,
            ],
            env={**os.environ, "TRITON_INTERPRET": "1"},
            capture_output=True,
            text=True,
        )
        self.assertEqual(run.returncode, 0, run.stdout[-3000:] + run.stderr[-3000:])


if __name__ == "__main__":
    unittest.main()
