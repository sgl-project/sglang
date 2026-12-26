"""PR smoke suite for LIMDecodeAdapter metadata reuse and commit lifecycle."""

from __future__ import annotations

import sys

import pytest
import torch

pytest.importorskip("torch_npu")

from sglang.test.ascend.sparse_kv_offload import lim_adapter_cases as cases
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=25, suite="extra-b-test-1-npu-a3")
pytestmark = pytest.mark.skipif(not torch.npu.is_available(), reason="NPU required")


def test_metadata_reuse_and_commit_only_after_owners():
    cases.test_metadata_reuse_and_commit_only_after_owners()


def test_padded_rows_use_sentinel_request_and_resident_slots():
    cases.test_padded_rows_use_sentinel_request_and_resident_slots()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
