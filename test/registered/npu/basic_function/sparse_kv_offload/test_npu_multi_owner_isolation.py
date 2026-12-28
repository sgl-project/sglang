"""PR smoke checks for C09 multi-owner LIM isolation and commit timing."""

from __future__ import annotations

import sys

import pytest
import torch

pytest.importorskip("torch_npu")

from sglang.test.ascend.sparse_kv_offload import owner_isolation_cases as cases
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=30, suite="extra-b-test-1-npu-a3")
pytestmark = pytest.mark.skipif(not torch.npu.is_available(), reason="NPU required")


def test_multi_owner_topk_isolation_and_commit_timing():
    cases.run_multi_owner_topk_isolation()


def test_multi_owner_metadata_rebuilds_for_different_batch():
    cases.run_owner_metadata_interleaved_batches()


def test_multi_owner_warm_slotmap_isolation_and_swap():
    cases.run_multi_owner_warm_slotmap_isolation()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
