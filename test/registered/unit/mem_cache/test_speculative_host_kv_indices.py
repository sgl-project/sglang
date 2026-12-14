# SPDX-License-Identifier: Apache-2.0
import sys

import pytest
import torch

from sglang.srt.mem_cache import allocation
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, stage="base-a", runner_config="cpu")


def test_speculative_cache_indices_on_host_with_a_device_platform(monkeypatch):
    monkeypatch.setattr(allocation, "_is_cpu", False)
    monkeypatch.setattr(allocation, "attention_backends", lambda: ("triton", "triton"))
    table = torch.full((4, 5), -1, dtype=torch.int64)
    rows = torch.tensor([3, 2, 0], dtype=torch.int32)
    allocation.assign_req_to_token_pool_func(
        rows,
        table,
        torch.tensor([1, 1, 2]),
        torch.tensor([3, 1, 3]),
        torch.tensor([10, 11, 12]),
        batch_size=3,
    )
    assert table.tolist() == [
        [-1, -1, 12, -1, -1],
        [-1] * 5,
        [-1] * 5,
        [-1, 10, 11, -1, -1],
    ]
    result = allocation.get_last_loc(table, rows, torch.tensor([3, 0, 3]))
    assert result.tolist() == [11, -1, 12]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
