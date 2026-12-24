"""PR smoke suite for NPU sparse KV row metadata and fused prefill plans."""

from __future__ import annotations

import sys

import pytest
import torch

pytest.importorskip("torch_npu")

from sglang.test.ascend.sparse_kv_offload import row_metadata_cases as cases
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=25, suite="extra-b-test-1-npu-a3")
pytestmark = pytest.mark.skipif(not torch.npu.is_available(), reason="NPU required")


def test_copy_rows_metadata_parity_and_graph_replay():
    cases.test_copy_rows_metadata_parity_and_graph_replay(
        sizes=(1, 31, 64, 129, 1024), graph_sizes=(31, 129)
    )


@pytest.mark.parametrize(
    "req,lens",
    [
        ([1, 2], [4, 4]),
        ([1, 2], [3, 4]),
        ([1, -1, 2, 0], [3, 2, 4, 1]),
        ([1, 2], [0, 4]),
    ],
)
def test_prefill_plan_host_mapping(req, lens):
    cases.test_prefill_plan_host_mapping(req, lens)


def test_make_fused_prefill_plan_current_mapping_and_graph():
    cases.test_make_fused_prefill_plan_current_mapping_and_graph()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
