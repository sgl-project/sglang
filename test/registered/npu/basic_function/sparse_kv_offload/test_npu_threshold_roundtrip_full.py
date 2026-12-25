"""Nightly C10 threshold transition with NPUGraph replay."""

from __future__ import annotations

import sys

import pytest
import torch

pytest.importorskip("torch_npu")

from sglang.test.ascend.sparse_kv_offload import threshold_roundtrip_cases as cases
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=30, suite="nightly-test-1-npu-a3", nightly=True)
register_npu_ci(est_time=30, suite="extra-b-test-1-npu-a3", nightly=True)
pytestmark = pytest.mark.skipif(not torch.npu.is_available(), reason="NPU required")


def test_dense_sparse_threshold_graph_replay():
    cases.run_threshold_graph_replay()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
