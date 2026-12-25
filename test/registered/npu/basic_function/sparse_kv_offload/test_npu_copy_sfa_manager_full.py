"""Nightly C12 BF16 CopySFA Manager MTP refresh-tail hit/miss matrix."""

from __future__ import annotations

import sys

import pytest
import torch

pytest.importorskip("torch_npu")

from sglang.test.ascend.sparse_kv_offload import copy_sfa_manager_cases as cases
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=30, suite="nightly-test-1-npu-a3", nightly=True)
register_npu_ci(est_time=30, suite="extra-b-test-1-npu-a3", nightly=True)
pytestmark = pytest.mark.skipif(not torch.npu.is_available(), reason="NPU required")


@pytest.mark.parametrize("query_width", [4])
def test_bf16_copy_sfa_mtp_refresh_tail(query_width):
    cases.run_copy_sfa_manager_case(query_width=query_width)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
