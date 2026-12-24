"""PR smoke matrix for ``prepare_copy_sfa_metadata`` graph replay."""

from __future__ import annotations

import sys

import pytest
import torch

pytest.importorskip("torch_npu")

from sglang.test.ascend.sparse_kv_offload import copy_sfa_metadata_cases as cases
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=10, suite="extra-b-test-1-npu-a3")
pytestmark = pytest.mark.skipif(not torch.npu.is_available(), reason="NPU required")


@pytest.mark.parametrize("width", [1, 4])
def test_fused_copy_sfa_metadata_width_and_graph(width):
    cases.test_fused_copy_sfa_metadata_width_and_graph(width)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
