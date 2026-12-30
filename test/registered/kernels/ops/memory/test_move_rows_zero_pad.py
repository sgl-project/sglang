"""move_rows_zero_pad against the launches it replaces: fill_(0), then memcpy_triton,
with the residual added to the source first."""

import sys

import pytest
import torch

from sglang.kernels.ops.memory.memcpy_triton import memcpy_triton, move_rows_zero_pad
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=15, stage="base-a-jit-kernel-unit", runner_config="amd")

DEVICE = "cuda"
HIDDEN = 7168
# Elements on each side of the destination that catch a write outside it.
GUARD = 8192 * 2
SENTINEL = 7.0


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize(
    "global_rows,local_rows,start,live",
    [
        (128, 32, 0, 32),
        (128, 32, 96, 32),
        (128, 32, 64, 17),  # a graph batch padded past its live rows
        (128, 32, 40, 0),  # no live rows
        (40, 10, 13, 7),
        (4, 1, 3, 1),
        (4096, 1250, 2251, 1195),  # prefill sized
    ],
)
@pytest.mark.parametrize("move", ["gather", "gather_add", "scatter"])
def test_matches_fill_then_copy(dtype, global_rows, local_rows, start, live, move):
    scatter = move == "scatter"
    dst_rows, src_rows = (
        (local_rows, global_rows) if scatter else (global_rows, local_rows)
    )
    generator = torch.Generator(device=DEVICE).manual_seed(0)

    def random_rows():
        rows = torch.randn((src_rows, HIDDEN), device=DEVICE, generator=generator)
        return rows.to(dtype)

    src = random_rows()
    addend = random_rows() if move == "gather_add" else None
    offset = torch.tensor(start, device=DEVICE)
    size = torch.tensor(live, device=DEVICE)

    want = torch.zeros((dst_rows, HIDDEN), dtype=dtype, device=DEVICE)
    want_src = src if addend is None else src + addend
    memcpy_triton(want, want_src, 0, offset, size, scatter)

    pool = torch.full(
        (dst_rows * HIDDEN + 2 * GUARD,), SENTINEL, dtype=dtype, device=DEVICE
    )
    dst = pool[GUARD:-GUARD].view(dst_rows, HIDDEN)
    src_before = src.clone()
    move_rows_zero_pad(dst, src, offset, size, scatter, addend)

    assert torch.equal(dst, want)
    assert torch.equal(src, src_before)
    assert (pool[:GUARD] == SENTINEL).all() and (pool[-GUARD:] == SENTINEL).all()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
