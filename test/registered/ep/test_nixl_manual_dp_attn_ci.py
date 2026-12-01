"""Temporary CI wrapper for the original manual NIXL DP-attention test."""

import sys
from pathlib import Path

from sglang.test.ci.ci_register import register_cuda_ci

TEST_ROOT = Path(__file__).resolve().parents[2]
if str(TEST_ROOT) not in sys.path:
    sys.path.insert(0, str(TEST_ROOT))

from manual.ep.test_nixl_ep import TestNixlEPDPAttn as _TestNixlEPDPAttn  # noqa: E402

register_cuda_ci(est_time=420, stage="extra-b", runner_config="8-gpu-h200")


class TestNixlManualDPAttn(_TestNixlEPDPAttn):
    """Expose the unchanged manual NIXL DP-attention test as one case."""


del _TestNixlEPDPAttn

