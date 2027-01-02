"""window_unpartition_add must stay bit-identical to unpartition + residual add,
for both BHWC and BCHW-permuted shortcut layouts."""

import sys

import pytest
import torch

from sglang.kernels.ops.elementwise.window_unpartition_add import (
    window_unpartition_add,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels.sam import make_windows, window_unpartition_add_reference

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-small")


@pytest.mark.parametrize("batch,height,width", [(1, 40, 40), (8, 40, 40), (2, 64, 64)])
def test_window_unpartition_add_bit_identity(batch: int, height: int, width: int):
    torch.manual_seed(20260923)
    attention = torch.randn(
        batch, height, width, 768, device="cuda", dtype=torch.bfloat16
    )
    shortcut = torch.randn_like(attention)
    layouts = [shortcut]
    layouts.append(
        torch.randn(
            batch, 768, height, width, device="cuda", dtype=torch.bfloat16
        ).permute(0, 2, 3, 1)
    )
    windows = make_windows(attention, 14)
    for shortcut_layout in layouts:
        expected = window_unpartition_add_reference(windows, shortcut_layout, 14)
        actual = window_unpartition_add(windows, shortcut_layout, 14)
        assert actual.stride() == shortcut_layout.stride()
        assert torch.equal(actual, expected)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
