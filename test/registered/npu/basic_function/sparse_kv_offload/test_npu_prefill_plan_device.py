"""PR smoke suite for fused prefill plan mapping and KV gather/overlay."""

from __future__ import annotations

import sys

import pytest
import torch

pytest.importorskip("torch_npu")

from sglang.test.ascend.sparse_kv_offload import prefill_plan_cases as cases
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=30, suite="extra-b-test-1-npu-a3")
pytestmark = pytest.mark.skipif(not torch.npu.is_available(), reason="NPU required")


def test_fused_prefill_plan_matches_host_and_current_mapping_oracle():
    cases.test_fused_prefill_plan_matches_host_and_current_mapping_oracle()


def test_prefill_get_forward_kv_uses_host_and_current_overlay():
    cases.test_prefill_get_forward_kv_uses_host_and_current_overlay()


def test_prefill_get_forward_kv_workspace_matches_fallback_after_host_publication():
    cases.test_prefill_get_forward_kv_workspace_matches_fallback_after_host_publication()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
