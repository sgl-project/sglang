"""Single-test Mooncake EP CI probe for draft validation."""

import sys
from pathlib import Path

from sglang.test.ci.ci_register import register_cuda_ci

TEST_ROOT = Path(__file__).resolve().parents[2]
if str(TEST_ROOT) not in sys.path:
    sys.path.insert(0, str(TEST_ROOT))

from registered.ep.test_mooncake_ep_small import TestTP as _TestTP

register_cuda_ci(est_time=660, stage="extra-b", runner_config="4-gpu-h100")


class TestMooncakeEPTP(_TestTP):
    """Expose exactly one Mooncake EP test for targeted /rerun-test runs."""

    __unittest_skip__ = False
    __unittest_skip_why__ = ""


if __name__ == "__main__":
    import unittest

    unittest.main()
