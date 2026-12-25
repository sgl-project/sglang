"""Nightly full row-metadata and large-context prefill-plan matrix."""

from __future__ import annotations

import sys

import pytest
import torch

pytest.importorskip("torch_npu")

from sglang.test.ascend.sparse_kv_offload import row_metadata_cases as cases
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=20, suite="nightly-test-1-npu-a3", nightly=True)
register_npu_ci(est_time=20, suite="extra-b-test-1-npu-a3", nightly=True)
pytestmark = pytest.mark.skipif(not torch.npu.is_available(), reason="NPU required")


def test_copy_rows_metadata_parity_and_graph_replay():
    cases.test_copy_rows_metadata_parity_and_graph_replay()


@pytest.mark.parametrize(
    "batch_size,length,width",
    [(1, 64000, 1024), (1, 63999, 1024), (16, 64000, 4)],
)
def test_prefill_plan_large_context(batch_size, length, width):
    cases.test_prefill_plan_large_context(batch_size, length, width)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
