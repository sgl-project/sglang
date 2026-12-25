"""Nightly full width matrix for ``prepare_copy_sfa_metadata``."""

from __future__ import annotations

import sys

import pytest
import torch

pytest.importorskip("torch_npu")

from sglang.test.ascend.sparse_kv_offload import copy_sfa_metadata_cases as cases
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=15, suite="nightly-test-1-npu-a3", nightly=True)
register_npu_ci(est_time=15, suite="extra-b-test-1-npu-a3", nightly=True)
pytestmark = pytest.mark.skipif(not torch.npu.is_available(), reason="NPU required")


@pytest.mark.parametrize("width", [1, 2, 3, 4, 5, 8, 14])
def test_fused_copy_sfa_metadata_width_and_graph(width):
    cases.test_fused_copy_sfa_metadata_width_and_graph(width)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
