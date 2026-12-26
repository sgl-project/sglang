"""PR smoke checks for C11 continuous business lifecycle."""

from __future__ import annotations

import sys

import pytest
import torch

pytest.importorskip("torch_npu")

from sglang.test.ascend.sparse_kv_offload import business_lifecycle_cases as cases
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=90, suite="extra-b-test-1-npu-a3")
pytestmark = pytest.mark.skipif(not torch.npu.is_available(), reason="NPU required")


def test_business_lifecycle_normal_mode():
    cases.run_business_lifecycle_normal()


def test_business_lifecycle_compact_pd():
    cases.run_business_lifecycle_compact_pd()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
