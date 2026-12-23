"""CUDA unit tests for packed_mean_pool and Pooler MEAN pooling."""

from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest
import torch

from sglang.kernels.ops.embeddings.mean_pool import packed_mean_pool
from sglang.srt.layers.pooler import PoolingType, pool_hidden_states
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=10, stage="base-b", runner_config="1-gpu-large")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="CUDA required",
)


def _reference_mean_pool_fp64(
    hidden_states: torch.Tensor, seq_lens: list[int]
) -> torch.Tensor:
    rows = []
    offset = 0
    for length in seq_lens:
        if length == 0:
            rows.append(
                torch.zeros(
                    hidden_states.shape[1],
                    dtype=torch.float64,
                    device=hidden_states.device,
                )
            )
        else:
            rows.append(
                hidden_states[offset : offset + length].to(torch.float64).mean(dim=0)
            )
        offset += length
    return torch.stack(rows, dim=0).to(hidden_states.dtype)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize(
    "seq_lens, hidden_size",
    [
        ([8192, 8], 2048),
        ([1, 7, 33, 64, 129], 1536),
        ([16] * 32, 3072),
        ([0, 12, 0, 5], 1024),
        ([513], 64),
    ],
)
def test_packed_mean_pool_matches_fp64_reference(dtype, seq_lens, hidden_size):
    torch.manual_seed(0)
    total_tokens = sum(seq_lens)
    # Non-zero mean exposes catastrophic cancellation in batch-wide cumsum.
    hidden = (
        torch.randn((total_tokens, hidden_size), device="cuda", dtype=torch.float32)
        + 3.0
    ).to(dtype)
    lens_t = torch.tensor(seq_lens, device="cuda", dtype=torch.int64)
    fb = SimpleNamespace(extend_seq_lens=lens_t)

    got = pool_hidden_states(PoolingType.MEAN, hidden, fb)
    ref = _reference_mean_pool_fp64(hidden, seq_lens)

    assert got.dtype == dtype
    assert got.shape == (len(seq_lens), hidden_size)
    tol = (
        1e-5 if dtype == torch.float32 else (2e-2 if dtype == torch.bfloat16 else 5e-3)
    )
    torch.testing.assert_close(got.float(), ref.float(), atol=tol, rtol=tol)


def test_packed_mean_pool_strided_and_padded_input():
    torch.manual_seed(1)
    base = torch.randn((400, 1024), device="cuda", dtype=torch.bfloat16)
    strided = base[::2, ::2]  # non-contiguous in both dims
    seq_lens = [150, 30]  # leaves trailing 20 padded rows unread
    lens_t = torch.tensor(seq_lens, device="cuda", dtype=torch.int32)

    got = packed_mean_pool(strided, lens_t)
    ref = _reference_mean_pool_fp64(strided, seq_lens)
    torch.testing.assert_close(got.float(), ref.float(), atol=2e-2, rtol=2e-2)


def test_packed_mean_pool_autograd_fallback():
    torch.manual_seed(2)
    hidden = torch.randn(
        (24, 64), device="cuda", dtype=torch.float32, requires_grad=True
    )
    lens_t = torch.tensor([16, 8], device="cuda", dtype=torch.int64)
    fb = SimpleNamespace(extend_seq_lens=lens_t)

    out = pool_hidden_states(PoolingType.MEAN, hidden, fb)
    out.sum().backward()
    assert hidden.grad is not None
    assert torch.isfinite(hidden.grad).all()


def test_packed_mean_pool_temporary_memory_bounded():
    """Issue #53331 repro: 8200 x 2048 fp32 must not allocate O(N*H) 64 MiB cumsum."""
    torch.manual_seed(3)
    hidden = torch.randn((8200, 2048), device="cuda", dtype=torch.float32) + 2.0
    lens_t = torch.tensor([8192, 8], device="cuda", dtype=torch.int64)
    fb = SimpleNamespace(extend_seq_lens=lens_t)

    # Warm up Triton compilation before measuring peak allocation delta.
    _ = pool_hidden_states(PoolingType.MEAN, hidden, fb)
    torch.cuda.synchronize()

    base_mem = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    out = pool_hidden_states(PoolingType.MEAN, hidden, fb)
    torch.cuda.synchronize()
    peak_delta = torch.cuda.max_memory_allocated() - base_mem

    assert out.shape == (2, 2048)
    # Previous cumsum path allocated >64 MiB; segmented reduction stays well under 2 MiB.
    assert peak_delta < 2 * 1024 * 1024, f"peak_delta={peak_delta} bytes"


def test_packed_mean_pool_cuda_graph_replay_with_changing_lengths():
    torch.manual_seed(4)
    hidden = torch.randn((8200, 2048), device="cuda", dtype=torch.bfloat16) + 2.5
    lens_buf = torch.tensor([8192, 8], device="cuda", dtype=torch.int64)
    fb = SimpleNamespace(extend_seq_lens=lens_buf)

    # Warmup on a dedicated stream before graph capture.
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        _ = pool_hidden_states(PoolingType.MEAN, hidden, fb)
    torch.cuda.current_stream().wait_stream(s)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out_buf = pool_hidden_states(PoolingType.MEAN, hidden, fb)

    for new_lens in ([8192, 8], [8, 8192], [1024, 512], [0, 16]):
        lens_buf.copy_(torch.tensor(new_lens, device="cuda", dtype=torch.int64))
        graph.replay()
        torch.cuda.synchronize()
        ref = _reference_mean_pool_fp64(hidden, new_lens)
        torch.testing.assert_close(out_buf.float(), ref.float(), atol=2e-2, rtol=2e-2)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
