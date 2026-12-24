"""Nightly workspace-boundary and FP8 prefill-plan checks."""

from __future__ import annotations

import sys

import pytest
import torch

pytest.importorskip("torch_npu")

from sglang.test.ascend.sparse_kv_offload import prefill_plan_cases as cases
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=20, suite="nightly-test-1-npu-a3", nightly=True)
register_npu_ci(est_time=20, suite="extra-b-test-1-npu-a3", nightly=True)
pytestmark = pytest.mark.skipif(not torch.npu.is_available(), reason="NPU required")


def test_prepare_forward_kv_plan_capacity_boundaries():
    cases.test_prepare_forward_kv_plan_capacity_boundaries()


def test_fp8_prefill_plan_page_table_and_valid_mask():
    cases.test_fp8_prefill_plan_page_table_and_valid_mask()


def test_fp8_prefill_plan_empty_batch():
    cases.test_fp8_prefill_plan_empty_batch()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
