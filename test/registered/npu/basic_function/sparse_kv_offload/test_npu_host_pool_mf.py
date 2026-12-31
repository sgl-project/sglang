"""PR smoke suite for BF16 MemFabric HostKVPool copies on Ascend NPU."""

from __future__ import annotations

import sys

import pytest
import torch

pytest.importorskip("torch_npu")

from sglang.test.ascend.sparse_kv_offload import host_pool_cases as cases
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=15, suite="extra-b-test-1-npu-a3")
pytestmark = pytest.mark.skipif(not torch.npu.is_available(), reason="NPU required")


def test_host_kv_pool_bf16_copy_graph_and_alignment():
    cases.test_host_kv_pool_bf16_copy_graph_and_alignment()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
