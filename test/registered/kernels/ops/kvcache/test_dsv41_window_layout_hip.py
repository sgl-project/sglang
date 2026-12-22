import sys

import pytest
import torch

from sglang.kernels.ops.kvcache.dsv41_window_layout_hip import direct_window_layout_hip
from sglang.srt.mem_cache.dsv41_request_window import _direct_window_layout_torch
from sglang.srt.utils import is_gfx95_supported
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=15, stage="base-b", runner_config="1-gpu-small-amd-mi35x")

pytestmark = pytest.mark.skipif(
    not is_gfx95_supported(), reason="DSV4.1 request-window layout on ROCm"
)


def _check(req, pos, capacity, window, floor=None) -> None:
    got = direct_window_layout_hip(
        req, pos, capacity=capacity, window=window, floor=floor
    )
    want = _direct_window_layout_torch(
        req, pos, capacity=capacity, window=window, floor=floor
    )
    for g, w in zip(got, want):
        assert g.dtype == w.dtype and g.shape == w.shape
        torch.testing.assert_close(g, w, rtol=0, atol=0)


@pytest.mark.parametrize("rows", [1, 8, 108, 512])
@pytest.mark.parametrize("window", [64, 128])
@pytest.mark.parametrize("with_floor", [False, True])
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_matches_torch(rows, window, with_floor, dtype) -> None:
    capacity = 256
    req = torch.randint(0, 64, (rows,), dtype=dtype, device="cuda")
    pos = torch.randint(0, 5000, (rows,), dtype=dtype, device="cuda")
    # positions below the window, and one at the ring wrap
    pos[: min(rows, 3)] = torch.tensor([0, 3, capacity], dtype=dtype)[: min(rows, 3)]
    floor = None
    if with_floor:
        floor = (pos - torch.randint(0, window, (rows,), device="cuda")).clamp_min(0)
    _check(req, pos, capacity, window, floor)


def test_padding_row_at_minus_one() -> None:
    req = torch.tensor([0, 3, 0], dtype=torch.int64, device="cuda")
    pos = torch.tensor([7, 300, -1], dtype=torch.int64, device="cuda")
    _check(req, pos, capacity=256, window=128)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
