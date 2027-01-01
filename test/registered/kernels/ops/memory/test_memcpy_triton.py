"""memcpy_triton with zero_rest must copy the rows counted by the GPU size tensor, plus
an optional addend, and zero the rest of dst in both directions, also when a captured
graph replays with new offsets and sizes."""

import sys

import pytest
import torch

from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci

register_cuda_ci(est_time=10, stage="base-b-kernel-unit", runner_config="1-gpu-small")
# backend-specific: Triton HIP codegen and HIP graph replay with a changing size.
register_amd_ci(est_time=10, stage="base-a-jit-kernel-unit", runner_config="amd")

_DEVICE = "cuda"
_LOCAL_ROWS = 32
_GLOBAL_ROWS = 64

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires a GPU")


@pytest.fixture(params=[True, False], ids=["fused", "fill_then_copy"])
def zero_rest_path(request, monkeypatch):
    """Run both paths on every GPU, whichever one the hardware gate selects."""
    _select_path(monkeypatch, fused=request.param)


def _select_path(monkeypatch, fused: bool):
    monkeypatch.setattr(
        "sglang.kernels.ops.memory.memcpy_triton._USE_FUSED_ZERO_REST", fused
    )


def _buffers(offset_src: bool, hidden: int, dtype: torch.dtype):
    """(dst backing with one guard row, dst, src); offset_src is the scatter direction."""
    dst_rows, src_rows = (
        (_LOCAL_ROWS, _GLOBAL_ROWS) if offset_src else (_GLOBAL_ROWS, _LOCAL_ROWS)
    )
    src = torch.randint(1, 100, (src_rows, hidden), device=_DEVICE).to(dtype)
    backing = torch.full((dst_rows + 1, hidden), 77, device=_DEVICE, dtype=dtype)
    return backing, backing[:dst_rows], src


def _expected(dst, src, offset: int, rows: int, offset_src: bool) -> torch.Tensor:
    expected = torch.zeros_like(dst)
    if offset_src:
        expected[:rows] = src[offset : offset + rows]
    else:
        expected[offset : offset + rows] = src[:rows]
    return expected


@pytest.mark.parametrize("offset_src", [True, False], ids=["scatter", "gather"])
@pytest.mark.parametrize("offset", [0, 5, _GLOBAL_ROWS - _LOCAL_ROWS])
@pytest.mark.parametrize("rows", [0, 1, 17, _LOCAL_ROWS])
@pytest.mark.parametrize("hidden", [3, 1000, 12288])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32, torch.int64])
def test_zero_rest_overwrites_stale_rows(
    zero_rest_path, dtype, hidden, rows, offset, offset_src
):
    from sglang.kernels.ops.memory.memcpy_triton import memcpy_triton

    backing, dst, src = _buffers(offset_src, hidden, dtype)
    offset_gpu = torch.tensor(offset, device=_DEVICE)
    rows_gpu = torch.tensor(rows, device=_DEVICE)
    memcpy_triton(dst, src, 0, offset_gpu, rows_gpu, offset_src, zero_rest=True)
    assert torch.equal(dst, _expected(dst, src, offset, rows, offset_src))
    assert torch.all(backing[-1] == 77)


@pytest.mark.parametrize("offset_src", [True, False], ids=["scatter", "gather"])
@pytest.mark.parametrize("hidden", [1, 1000])
def test_zero_rest_stops_at_the_end_of_src(monkeypatch, hidden, offset_src):
    """A count larger than the rows src holds must give zeros, not the memory after src."""
    from sglang.kernels.ops.memory.memcpy_triton import memcpy_triton

    _select_path(monkeypatch, fused=True)
    held, count, offset = 9000, 18000, 100
    backing = torch.full((2 * count, hidden), 55, device=_DEVICE, dtype=torch.int32)
    src = backing[:held]
    src.copy_(torch.randint(1, 50, src.shape, device=_DEVICE))
    dst = torch.full((count + offset, hidden), 77, device=_DEVICE, dtype=torch.int32)
    offset_gpu = torch.tensor(offset, device=_DEVICE)
    count_gpu = torch.tensor(count, device=_DEVICE)
    memcpy_triton(dst, src, 0, offset_gpu, count_gpu, offset_src, zero_rest=True)
    copied = held - offset if offset_src else held
    assert torch.equal(dst, _expected(dst, src, offset, copied, offset_src))


@pytest.mark.parametrize("offset_src", [True, False], ids=["scatter", "gather"])
@pytest.mark.parametrize("rows", [0, 17, _LOCAL_ROWS])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_addend_matches_a_separate_add(zero_rest_path, dtype, rows, offset_src):
    """The rows copied must equal torch's src + addend bit for bit, src unchanged."""
    from sglang.kernels.ops.memory.memcpy_triton import memcpy_triton

    offset = 5
    backing, dst, src = _buffers(offset_src, 7168, dtype)
    # Random fractions, so that the sums need rounding.
    src.normal_()
    addend = torch.randn_like(src)
    src_before = src.clone()
    offset_gpu = torch.tensor(offset, device=_DEVICE)
    rows_gpu = torch.tensor(rows, device=_DEVICE)
    memcpy_triton(
        dst, src, 0, offset_gpu, rows_gpu, offset_src, zero_rest=True, addend=addend
    )
    assert torch.equal(dst, _expected(dst, src + addend, offset, rows, offset_src))
    assert torch.equal(src, src_before)
    assert torch.all(backing[-1] == 77)


@pytest.mark.parametrize("offset_src", [True, False], ids=["scatter", "gather"])
def test_zero_rest_follows_counts_across_graph_replays(zero_rest_path, offset_src):
    from sglang.kernels.ops.memory.memcpy_triton import memcpy_triton

    _, dst, src = _buffers(offset_src, 1000, torch.bfloat16)
    offset_gpu = torch.tensor(0, device=_DEVICE)
    rows_gpu = torch.tensor(_LOCAL_ROWS, device=_DEVICE)

    def run():
        memcpy_triton(dst, src, 0, offset_gpu, rows_gpu, offset_src, zero_rest=True)

    run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    for offset, rows in ((16, 8), (64, 0), (32, _LOCAL_ROWS), (3, 1), (0, 16)):
        dst.fill_(77)
        offset_gpu.fill_(offset)
        rows_gpu.fill_(rows)
        graph.replay()
        assert torch.equal(dst, _expected(dst, src, offset, rows, offset_src))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
