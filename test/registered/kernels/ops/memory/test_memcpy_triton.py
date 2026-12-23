"""memcpy_triton with zero_tail must copy the rows counted by the GPU size tensor
and zero the rest of dst, including when a captured graph replays with a new size."""

import sys

import pytest
import torch

from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci

register_cuda_ci(est_time=10, stage="base-b-kernel-unit", runner_config="1-gpu-small")
# backend-specific: Triton HIP codegen and HIP graph replay with a changing size.
register_amd_ci(est_time=10, stage="base-a-jit-kernel-unit", runner_config="amd")

_DEVICE = "cuda"
_DST_ROWS = 32
_SRC_ROWS = 64
_OFFSET = 16

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires a GPU")


def _source(hidden: int, dtype: torch.dtype) -> torch.Tensor:
    return torch.randint(1, 100, (_SRC_ROWS, hidden), device=_DEVICE).to(dtype)


def _expected(src: torch.Tensor, rows: int) -> torch.Tensor:
    expected = src.new_zeros((_DST_ROWS, src.shape[1]))
    expected[:rows] = src[_OFFSET : _OFFSET + rows]
    return expected


@pytest.mark.parametrize("rows", [0, 1, 17, _DST_ROWS])
@pytest.mark.parametrize("hidden", [3, 1000, 12288])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32, torch.int64])
def test_zero_tail_overwrites_stale_rows(rows, hidden, dtype):
    from sglang.kernels.ops.memory.memcpy_triton import memcpy_triton

    src = _source(hidden, dtype)
    backing = torch.full((_DST_ROWS + 1, hidden), 77, device=_DEVICE, dtype=dtype)
    dst = backing[:_DST_ROWS]
    offset = torch.tensor(_OFFSET, device=_DEVICE)
    size = torch.tensor(rows, device=_DEVICE)
    memcpy_triton(dst, src, 0, offset, size, True, zero_tail=True)
    assert torch.equal(dst, _expected(src, rows))
    assert torch.all(backing[_DST_ROWS] == 77)


def test_zero_tail_follows_size_across_graph_replays():
    from sglang.kernels.ops.memory.memcpy_triton import memcpy_triton

    src = _source(1000, torch.bfloat16)
    dst = torch.empty((_DST_ROWS, 1000), device=_DEVICE, dtype=torch.bfloat16)
    offset = torch.tensor(_OFFSET, device=_DEVICE)
    size = torch.tensor(_DST_ROWS, device=_DEVICE)
    memcpy_triton(dst, src, 0, offset, size, True, zero_tail=True)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        memcpy_triton(dst, src, 0, offset, size, True, zero_tail=True)
    for rows in (8, 0, _DST_ROWS, 1, 16):
        dst.fill_(77)
        size.fill_(rows)
        graph.replay()
        assert torch.equal(dst, _expected(src, rows))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
