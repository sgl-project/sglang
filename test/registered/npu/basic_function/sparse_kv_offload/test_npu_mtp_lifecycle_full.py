"""Nightly full chain-MTP owner-share and compact-PD lifecycle matrix."""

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

register_npu_ci(est_time=400, suite="nightly-test-1-npu-a3", nightly=True)
register_npu_ci(est_time=400, suite="extra-b-test-1-npu-a3", nightly=True)
pytestmark = pytest.mark.skipif(not torch.npu.is_available(), reason="NPU required")


@pytest.mark.parametrize("graph", [False, True])
@pytest.mark.parametrize("heads", [4, 8])
@pytest.mark.parametrize(
    "query_width,capacity",
    [
        (2, 4096),
        (3, 6144),
        (4, 11392),
        (4, 12288),
        (4, 16384),
        (4, 16768),
        (5, 12288),
        (8, 16384),
        (14, 28672),
    ],
)
def test_real_manager_mtp_owner_share_lifecycle(graph, heads, query_width, capacity):
    _run_manager_lifecycle(graph, heads, query_width, capacity)


@pytest.mark.parametrize("graph", [False, True])
def test_real_manager_mtp_compact_pd_lifecycle(graph):
    _run_manager_lifecycle(graph, 4, 2, 4096, compact_pd=True)


@pytest.mark.parametrize("graph", [False, True])
def test_real_manager_mtp_multiple_owners(graph):
    _run_manager_lifecycle(graph, 4, 4, 12288, num_layers=4)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
