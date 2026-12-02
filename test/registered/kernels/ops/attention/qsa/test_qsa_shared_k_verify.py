"""QSA shared-K numerical, dtype and graph-replay parity."""

from unittest.mock import patch

import pytest
import torch

from sglang.srt.layers.attention.qsa.mqa import tilelang_qsa_mqa_decode
from sglang.srt.utils.device import is_sail
from sglang.test.ci.ci_register import register_ppu_ci

# backend-specific: PPU SM89 shared-K TileLang dispatch does not run in NVIDIA CI.
register_ppu_ci(est_time=35, suite="extra-test-1-gpu-ppu")
cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")


def _inputs(width, page_size=16, padded=True):
    torch.manual_seed(100 + width)
    requests, max_pages = 3, (4096 + page_size - 1) // page_size
    rows = requests * width
    q = torch.randn(rows, 4, 128, device="cuda", dtype=torch.bfloat16)
    if padded:
        q = torch.cat([q, q.new_zeros(rows, 12, 128)], dim=1)
    cache = torch.randn(max_pages * 2, page_size, 1, 128, device="cuda", dtype=q.dtype)
    # Every request uses different physical pages. A tile crossing its boundary
    # would return finite but wrong scores, even when the causal lengths match.
    tables = torch.stack(
        [
            torch.randperm(max_pages * 2, device="cuda")[:max_pages]
            for _ in range(requests)
        ]
    )
    table = tables.repeat_interleave(width, 0).int()
    lens = torch.cat(
        [torch.arange(width, device="cuda") + start for start in [510, 1021, 2045]]
    ).int()
    return q, cache, table, lens, 4096


def _compare(args, width, min_scored_len=0):
    a = tilelang_qsa_mqa_decode(*args, min_scored_len=min_scored_len)
    from sglang.srt.layers.attention.qsa import mqa

    with patch.object(
        mqa,
        "_tilelang_qsa_mqa_verify_kernel_ppu",
        wraps=mqa._tilelang_qsa_mqa_verify_kernel_ppu,
    ) as shared:
        b = tilelang_qsa_mqa_decode(
            *args, min_scored_len=min_scored_len, verify_query_group_size=width
        )
    assert shared.call_count == int(is_sail() and width in (3, 4))
    lens = args[3]
    valid = (torch.arange(args[4], device="cuda")[None, :] < lens[:, None]) & (
        lens[:, None] > min_scored_len
    )
    torch.testing.assert_close(a[valid], b[valid], rtol=0, atol=0)
    if not min_scored_len:
        assert torch.isneginf(b[~valid]).all()
    return b


@cuda
@pytest.mark.parametrize("width", [3, 4])
@pytest.mark.parametrize("padded", [False, True])
def test_supported_width_does_not_mix_requests(width, padded):
    args = _inputs(width, padded=padded)
    _compare(args, width)
    _compare(args, width, min_scored_len=512)


@cuda
@pytest.mark.parametrize("width", [3, 4])
@pytest.mark.parametrize("page_size", [8, 32, 64])
def test_shared_verify_page_layouts(width, page_size):
    _compare(_inputs(width, page_size=page_size), width)


@cuda
@pytest.mark.parametrize("width", [3, 4])
def test_partial_trailing_request_is_bounded(width):
    q, cache, table, lens, capacity = _inputs(width)
    for remove in {1, width - 1}:
        args = q[:-remove], cache, table[:-remove], lens[:-remove], capacity
        _compare(args, width)
        _compare(args, width, min_scored_len=512)


@cuda
@pytest.mark.parametrize("width", [3, 4])
def test_graph_replay_after_query_and_length_changes(width):
    args = _inputs(width)
    _compare(args, width)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = tilelang_qsa_mqa_decode(*args, verify_query_group_size=width)
    for start in [0, 511, 1024, 2048]:
        args[0].normal_()
        args[0][:, 4:] = 0
        args[3].copy_(
            torch.arange(args[3].numel(), device="cuda", dtype=torch.int32) % width
            + start
        )
        graph.replay()
        expected = tilelang_qsa_mqa_decode(*args)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@cuda
@pytest.mark.parametrize("width", [1, 2, 5, 6, 8, 13])
def test_other_widths_never_launch_shared_kernel(width):
    with patch(
        "sglang.srt.layers.attention.qsa.mqa._tilelang_qsa_mqa_verify_kernel_ppu",
        side_effect=AssertionError("unsupported width launched shared-K kernel"),
    ):
        _compare(_inputs(width), width)


@cuda
@pytest.mark.parametrize("page_size", [8, 16, 32, 64])
@pytest.mark.parametrize("padded", [False, True])
def test_qsa_shared_k_matches_per_query(page_size, padded):
    from sglang.srt.layers.attention.qsa.mqa import tilelang_qsa_mqa_decode

    torch.manual_seed(41)
    groups, pages = 4, 32
    q = torch.randn(groups * 3, 4, 128, device="cuda", dtype=torch.bfloat16)
    if padded:
        q = torch.cat([q, q.new_zeros(groups * 3, 12, 128)], dim=1)
    cache = torch.randn(pages, page_size, 1, 128, device="cuda", dtype=q.dtype)
    table = torch.stack([torch.randperm(pages, device="cuda") for _ in range(groups)])
    table = table.repeat_interleave(3, 0).int()
    # Unequal causal lengths, page boundaries and an empty request.
    lengths = torch.tensor(
        [0, 0, 0, 63, 64, 65, 127, 128, 129, 241, 242, 243],
        device="cuda",
        dtype=torch.int32,
    )
    width = max(4096, pages * page_size)
    a = tilelang_qsa_mqa_decode(q, cache, table, lengths, width)
    b = tilelang_qsa_mqa_decode(
        q, cache, table, lengths, width, verify_query_group_size=3
    )
    valid = torch.arange(width, device="cuda")[None, :] < lengths[:, None]
    torch.testing.assert_close(a[valid], b[valid], rtol=0, atol=0)
    assert torch.isneginf(b[~valid]).all()


@cuda
def test_shared_k_retains_bounded_topk_short_row_contract():
    from sglang.srt.layers.attention.qsa.mqa import tilelang_qsa_mqa_decode

    q = torch.randn(9, 16, 128, device="cuda", dtype=torch.bfloat16)
    q[:, 4:] = 0
    cache = torch.randn(256, 16, 1, 128, device="cuda", dtype=q.dtype)
    table = torch.arange(256, dtype=torch.int32, device="cuda").repeat(9, 1)
    lens = torch.tensor(
        [511, 512, 513, 1024, 1025, 1026, 0, 1, 2], device="cuda", dtype=torch.int32
    )
    args = (q, cache, table, lens, 4096)
    a = tilelang_qsa_mqa_decode(*args, min_scored_len=512)
    b = tilelang_qsa_mqa_decode(*args, min_scored_len=512, verify_query_group_size=3)
    # TopK ignores the entire score row when length <= k, and never reads
    # beyond the causal length. Compare precisely the region it may consume.
    valid = (lens[:, None] > 512) & (
        torch.arange(4096, device="cuda")[None, :] < lens[:, None]
    )
    torch.testing.assert_close(a[valid], b[valid], rtol=0, atol=0)


@cuda
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
@pytest.mark.parametrize("width", [3, 4])
def test_shared_verify_preserves_cache_dtype_conversion(dtype, width):
    """The ordinary scorer accepts FP16/FP32 caches by converting to BF16."""
    q, cache, table, lens, capacity = _inputs(width)
    _compare((q, cache.to(dtype), table, lens, capacity), width)


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))
