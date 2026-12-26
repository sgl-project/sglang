"""PR smoke suite for chain-MTP sparse-KV lifecycle on Ascend NPU."""

from __future__ import annotations

import sys

import pytest
import torch

pytest.importorskip("torch_npu")

from sglang.test.ascend.sparse_kv_offload.mtp_cases import (  # noqa: F401
    _run_manager_lifecycle,
    _single_rank_attention_group,
)
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=75, suite="extra-b-test-1-npu-a3")
pytestmark = pytest.mark.skipif(not torch.npu.is_available(), reason="NPU required")


@pytest.mark.parametrize("graph", [False, True])
def test_real_manager_mtp_owner_share_lifecycle_smoke(graph):
    _run_manager_lifecycle(graph, 4, 4, 12288)


@pytest.mark.parametrize("graph", [False, True])
def test_real_manager_mtp_compact_pd_lifecycle(graph):
    _run_manager_lifecycle(graph, 4, 2, 4096, compact_pd=True)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
