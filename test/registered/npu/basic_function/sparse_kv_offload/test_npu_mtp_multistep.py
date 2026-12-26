"""PR smoke checks for multi-step chain-MTP progression."""

from __future__ import annotations

import sys

import pytest
import torch

pytest.importorskip("torch_npu")

from sglang.test.ascend.sparse_kv_offload import mtp_multistep_cases as cases
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=30, suite="extra-b-test-1-npu-a3")
pytestmark = pytest.mark.skipif(not torch.npu.is_available(), reason="NPU required")


def test_mtp_multistep_partial_and_reject_progression():
    cases.run_mtp_multistep((4, 1, 2, 1), graph=False)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
