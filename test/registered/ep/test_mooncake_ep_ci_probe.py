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
    # Keep Mooncake on the Elastic EP control path while using the previously
    # validated DeepEP A2A path.  The PR #5063 Mooncake wheel still attempts
    # an nvcc-backed A2A JIT compile on the CI image (exit_code=127).
    extra_args = ["--moe-a2a-backend", "deepep"]


# unittest discovers imported TestCase classes as well as local subclasses.
# Keep the base implementation available for inheritance but hide it from
# this one-test probe so CI launches exactly one server/test class.
del _TestTP


if __name__ == "__main__":
    import unittest

    unittest.main()
