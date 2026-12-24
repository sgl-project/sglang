"""PR smoke matrix for ``fused_prepare_lim_metadata`` graph replay."""

from __future__ import annotations

import sys

import pytest
import torch

pytest.importorskip("torch_npu")

from sglang.test.ascend.sparse_kv_offload import lim_metadata_cases as cases
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=20, suite="extra-b-test-1-npu-a3")
pytestmark = pytest.mark.skipif(not torch.npu.is_available(), reason="NPU required")


@pytest.mark.parametrize(
    "active_rows,capacity,slot_dtype,length_dtype,src_cols,dst_cols,query_width",
    [
        (16, 16384, torch.int32, torch.int32, 500, 513, 1),
        (16, 16384, torch.int64, torch.int64, 513, 513, 4),
        (9, 8192, torch.int32, torch.int32, 32, 512, 1),
        (9, 8192, torch.int64, torch.int64, 500, 513, 4),
    ],
)
def test_npu_graph_replay_matches_torch_reference(
    active_rows,
    capacity,
    slot_dtype,
    length_dtype,
    src_cols,
    dst_cols,
    query_width,
):
    cases.test_npu_graph_replay_matches_torch_reference(
        active_rows,
        capacity,
        slot_dtype,
        length_dtype,
        src_cols,
        dst_cols,
        query_width,
    )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
