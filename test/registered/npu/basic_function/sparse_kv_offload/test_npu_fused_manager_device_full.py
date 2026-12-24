"""Nightly full width/capacity matrix for the real fused sparse-KV manager."""

from __future__ import annotations

import sys

import pytest
import torch

pytest.importorskip("torch_npu")

from sglang.test.ascend.sparse_kv_offload import manager_cases as cases
from sglang.test.ascend.sparse_kv_offload.manager_cases import (  # noqa: F401
    _bounded_cpu_oracle,
    _single_rank_attention_group,
)
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=480, suite="nightly-test-1-npu-a3", nightly=True)
register_npu_ci(est_time=480, suite="extra-b-test-1-npu-a3", nightly=True)
pytestmark = pytest.mark.skipif(not torch.npu.is_available(), reason="NPU required")


@pytest.mark.parametrize(
    "width,capacity",
    [
        (1, 8192),
        (2, 8192),
        (3, 8192),
        (4, 8192),
        (5, 12288),
        (8, 16384),
        (14, 28672),
    ],
)
@pytest.mark.parametrize("graph", [False, True])
def test_short_sparse_graph_lifecycle(width, capacity, graph, record_property):
    cases.test_short_sparse_graph_lifecycle(
        width, capacity, graph, record_property
    )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
