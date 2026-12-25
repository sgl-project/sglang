"""Nightly 50-round resident row release/admit reuse stress."""

from __future__ import annotations

import sys

import pytest
import torch

pytest.importorskip("torch_npu")

from sglang.test.ascend.sparse_kv_offload import resident_cases
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=25, suite="nightly-test-1-npu-a3", nightly=True)
register_npu_ci(est_time=25, suite="extra-b-test-1-npu-a3", nightly=True)
pytestmark = pytest.mark.skipif(not torch.npu.is_available(), reason="NPU required")


def test_release_admit_reuse_stress():
    resident_cases.run_release_admit_reuse_stress()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
