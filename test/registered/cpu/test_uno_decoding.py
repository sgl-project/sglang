"""UNO speculative decoding on Intel Xeon CPUs (intel_amx attention)."""

import os
import sys
import unittest

# Put the `test/` root on sys.path so `registered.<...>` resolves regardless of
# cwd: CI runs each file as `python3 <full_path>` and only the file's own dir is
# on the path.
_TEST_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _TEST_ROOT not in sys.path:
    sys.path.insert(0, _TEST_ROOT)

# Imported as a module: importing its Test* names would collect them here too.
from registered.spec.uno import test_uno as _uno_base

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=300, suite="nightly-test-cpu-intel")


class TestUnoIntelAMX(_uno_base._UnoDecodingMixin, CustomTestCase):
    platform_args = (
        "--attention-backend",
        "intel_amx",
        "--max-total-tokens",
        "65536",
    )
    # AMX bf16 results depend on how many rows share a forward, so AR's one-row decode
    # and UNO's F-row verify can break a near-tie differently; same bound as on XPU.
    near_tie_logprob_gap = 0.5


if __name__ == "__main__":
    unittest.main()
