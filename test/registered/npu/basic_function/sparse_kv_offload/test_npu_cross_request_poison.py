"""Cross-request resident-row reuse and stale-KV poison checks."""

from __future__ import annotations

import sys

import pytest
import torch

pytest.importorskip("torch_npu")

from sglang.test.ascend.sparse_kv_offload import cross_request_cases as cases
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=20, suite="extra-b-test-1-npu-a3")
pytestmark = pytest.mark.skipif(not torch.npu.is_available(), reason="NPU required")


def test_cross_request_resident_row_reuse_has_no_stale_kv():
    cases.test_cross_request_resident_row_reuse_has_no_stale_kv()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
