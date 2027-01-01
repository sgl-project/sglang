"""PR smoke checks for C10 dense/sparse threshold round-trip."""

from __future__ import annotations

import sys

import pytest
import torch

pytest.importorskip("torch_npu")

from sglang.test.ascend.sparse_kv_offload import threshold_roundtrip_cases as cases
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=20, suite="extra-b-test-1-npu-a3")
pytestmark = pytest.mark.skipif(not torch.npu.is_available(), reason="NPU required")


def test_dense_sparse_threshold_roundtrip_and_reset():
    cases.run_threshold_roundtrip()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
