"""Nightly FP8 packed-buffer HostKVPool MemFabric checks on Ascend NPU."""

from __future__ import annotations

import sys

import pytest
import torch

pytest.importorskip("torch_npu")

from sglang.test.ascend.sparse_kv_offload import host_pool_cases as cases
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=20, suite="nightly-test-1-npu-a3", nightly=True)
register_npu_ci(est_time=20, suite="extra-b-test-1-npu-a3", nightly=True)
register_npu_ci(est_time=20, suite="nightly-acc-test-4-npu-a5", nightly=True)
pytestmark = pytest.mark.skipif(not torch.npu.is_available(), reason="NPU required")


def test_host_kv_pool_fp8_packed_copy_and_alignment():
    cases.test_host_kv_pool_fp8_packed_copy_and_alignment()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
