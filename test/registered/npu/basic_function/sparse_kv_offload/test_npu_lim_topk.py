"""PR smoke checks for LIM TopK through the real SGLang adapter."""

from __future__ import annotations

import sys

import pytest
import torch

pytest.importorskip("torch_npu")

from sglang.test.ascend.sparse_kv_offload import lim_topk_cases as cases
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=60, suite="extra-b-test-1-npu-a3")
pytestmark = pytest.mark.skipif(not torch.npu.is_available(), reason="NPU required")


@pytest.mark.parametrize(
    "length,capacity",
    [
        (2048, 4096),
        (2049, 4096),
        (4095, 4096),
        (4096, 4096),
        (4097, 4096),
    ],
)
def test_adapter_lim_topk_thresholds(length, capacity):
    cases.run_adapter_lim_topk_threshold(length, capacity)


def test_adapter_lim_topk_compact_pd_non_identity_mapping():
    cases.run_adapter_lim_topk_compact_pd()


def test_adapter_lim_topk_mtp_partial_reject_reselect():
    cases.run_adapter_lim_topk_mtp_partial_reject()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
