"""Nightly LIM TopK adapter checks over dense/sparse threshold boundaries."""

from __future__ import annotations

import sys

import pytest
import torch

pytest.importorskip("torch_npu")

from sglang.test.ascend.sparse_kv_offload import lim_topk_cases as cases
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=120, suite="nightly-test-1-npu-a3", nightly=True)
register_npu_ci(est_time=120, suite="extra-b-test-1-npu-a3", nightly=True)
pytestmark = pytest.mark.skipif(not torch.npu.is_available(), reason="NPU required")


@pytest.mark.parametrize(
    "length,capacity",
    [
        (2047, 2048),
        (2048, 2048),
        (2049, 2048),
        (8191, 8192),
        (8192, 8192),
        (8193, 8192),
    ],
)
def test_adapter_lim_topk_full_thresholds(length, capacity):
    cases.run_adapter_lim_topk_threshold(length, capacity)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
