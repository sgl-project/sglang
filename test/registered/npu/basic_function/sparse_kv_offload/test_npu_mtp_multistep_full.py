"""Nightly multi-step chain-MTP eager/graph progression matrix."""

from __future__ import annotations

import sys

import pytest
import torch

pytest.importorskip("torch_npu")

from sglang.test.ascend.sparse_kv_offload import mtp_multistep_cases as cases
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=180, suite="nightly-test-1-npu-a3", nightly=True)
register_npu_ci(est_time=180, suite="extra-b-test-1-npu-a3", nightly=True)
pytestmark = pytest.mark.skipif(not torch.npu.is_available(), reason="NPU required")


@pytest.mark.parametrize("graph", [False, True])
def test_mtp_multistep_accept_reject_sequence(graph):
    cases.run_mtp_multistep((4, 1, 2, 3, 1, 1, 4, 2, 3, 1), graph=graph)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
