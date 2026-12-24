"""NPU-native CopySFA validation contract check."""

from __future__ import annotations

import sys

import pytest
import torch

pytest.importorskip("torch_npu")

from sglang.kernels.ops.attention import npu_copy_sfa as adapter
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=10, suite="extra-b-test-1-npu-a3")
pytestmark = pytest.mark.skipif(not torch.npu.is_available(), reason="NPU required")


def _inputs():
    query = torch.zeros(4, 4, 512, dtype=torch.bfloat16)
    rope = torch.zeros(4, 4, 64, dtype=query.dtype)
    metadata = [torch.empty(0, dtype=torch.int32) for _ in range(11)]
    metadata[3] = torch.zeros(4, 2048, dtype=torch.int32)
    metadata[4] = torch.zeros_like(metadata[3])
    return [
        query,
        rope,
        torch.empty(0),
        torch.empty(0),
        *metadata,
        123,
        torch.empty_like(query),
        0.1,
    ]


def test_native_suffix_contract_requires_full_visible():
    operator = adapter.load_copy_sfa_operator()
    assert callable(operator)
    args = [
        value.npu() if isinstance(value, torch.Tensor) else value
        for value in _inputs()
    ]
    resident = {
        name: None
        for name in (
            "current",
            "positions",
            "valid",
            "request_slots",
            "req_to_token",
            "resident_end",
            "host_token_capacity",
            "dram_rope_dev_ptr",
        )
    }
    resident["host_token_capacity"] = 0
    resident["dram_rope_dev_ptr"] = 0
    with pytest.raises(
        RuntimeError, match="resident_refresh_tail requires full_visible"
    ):
        adapter.fused_scatter_copy_sparse_flash_attention(
            *args,
            operator=operator,
            full_visible=False,
            resident_refresh_tail=True,
            **resident,
        )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
