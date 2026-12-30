"""PR smoke checks for C12 BF16 CopySFA Manager hit/miss/refresh integration."""

from __future__ import annotations

import sys

import pytest
import torch

pytest.importorskip("torch_npu")

from sglang.test.ascend.sparse_kv_offload import copy_sfa_manager_cases as cases
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=20, suite="extra-b-test-1-npu-a3")
pytestmark = pytest.mark.skipif(not torch.npu.is_available(), reason="NPU required")


def test_bf16_copy_sfa_decode_hit_miss_refresh():
    cases.run_copy_sfa_manager_case(query_width=1)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
