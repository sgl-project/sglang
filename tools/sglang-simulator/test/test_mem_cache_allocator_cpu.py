import pytest
import torch
from sglang_simulator.simulation.sglang.mem_cache_allocator import (
    _alloc_extend_cpu,
    _fill_extend_indices_cpu,
    alloc_extend_cpu,
)

from sglang.srt.mem_cache.allocator.paged import alloc_extend_naive


class _FakePagedAllocator:
    def __init__(
        self,
        free_pages: torch.Tensor,
        page_size: int,
        need_sort: bool = False,
        extra_sorted_pages: torch.Tensor = None,
    ):
        self.free_pages = free_pages.clone()
        self.page_size = page_size
        self.device = "cpu"
        self.need_sort = need_sort
        self._extra_sorted_pages = extra_sorted_pages
        self.merge_called = False

    def merge_and_sort_free(self):
        self.merge_called = True
        if self._extra_sorted_pages is not None:
            self.free_pages = (
                torch.cat([self.free_pages, self._extra_sorted_pages]).sort().values
            )
        self.need_sort = False


@pytest.mark.parametrize("page_size", [1, 16, 64])
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_fill_extend_indices_matches_naive_across_edge_cases(page_size, dtype):
    # Mix of prefix=0, mid-page, page-aligned, tail-only (0 new pages),
    # multi-full-page + partial end page, and zero-extend rows.
    cases = [
        ([0], [page_size * 3], [0]),
        ([0], [page_size * 3 + max(1, page_size // 3)], [0]),
        ([0], [1], [0]),
        ([page_size], [page_size * 4], [100 * page_size + page_size - 1]),
        (
            [max(0, page_size - 2), 0, page_size, max(0, page_size // 2)],
            [
                max(0, page_size - 2) + min(1, page_size),
                page_size * 5 + max(0, page_size - 3),
                page_size,
                page_size * 3 + max(0, page_size // 4),
            ],
            [50 * page_size + max(0, page_size - 3), 0, 77 * page_size, 12 * page_size],
        ),
        ([0, 0], [0, 0], [0, 0]),
    ]
    if page_size > 2:
        # Tail-only batch with an empty free_pages pool (0 new pages required).
        cases.append(([1, page_size + 2], [page_size, page_size + 3], [10, 20]))

    for prefix_list, seq_list, last_list in cases:
        prefix = torch.tensor(prefix_list, dtype=torch.int64)
        seq = torch.tensor(seq_list, dtype=torch.int64)
        last = torch.tensor(last_list, dtype=torch.int64)
        ext_total = int((seq - prefix).sum().item())
        need_pages = int(
            ((seq + page_size - 1) // page_size - (prefix + page_size - 1) // page_size)
            .sum()
            .item()
        )
        # Non-contiguous free page IDs to catch stride or indexing bugs.
        if need_pages == 0:
            free = torch.empty((0,), dtype=dtype)
        else:
            free = (torch.arange(need_pages + 7, dtype=dtype) * 3 + 5).flip(0)

        out_naive = torch.full((ext_total,), -1, dtype=dtype)
        out_fast = torch.full((ext_total,), -1, dtype=dtype)
        alloc_extend_naive(prefix, seq, last, free, out_naive, page_size, "cpu")
        _fill_extend_indices_cpu(
            prefix_lens=prefix,
            seq_lens=seq,
            last_loc=last,
            free_pages=free,
            out_indices=out_fast,
            page_size=page_size,
        )
        assert torch.equal(out_fast, out_naive), (
            f"Mismatch for page_size={page_size}, dtype={dtype}, "
            f"prefix={prefix_list}, seq={seq_list}"
        )

        out_compat = torch.full((ext_total,), -1, dtype=dtype)
        alloc_extend_cpu(prefix, seq, last, free, out_compat, page_size=page_size)
        assert torch.equal(out_compat, out_naive)


def test_alloc_extend_cpu_free_pages_oom_and_need_sort():
    page_size = 64
    prefix = torch.tensor([0, 10], dtype=torch.int64)
    seq = torch.tensor([192, 200], dtype=torch.int64)
    last = torch.tensor([0, 99], dtype=torch.int64)
    ext_total = int((seq - prefix).sum().item())

    small_free = torch.tensor([10, 20, 30], dtype=torch.int32)
    alloc_oom = _FakePagedAllocator(small_free, page_size=page_size, need_sort=False)
    res = _alloc_extend_cpu(alloc_oom, prefix, prefix, seq, seq, last, ext_total)
    assert res is None
    assert torch.equal(alloc_oom.free_pages, small_free)

    extra = torch.tensor([5, 15, 25, 35], dtype=torch.int32)
    alloc_sort = _FakePagedAllocator(
        small_free, page_size=page_size, need_sort=True, extra_sorted_pages=extra
    )
    out = _alloc_extend_cpu(alloc_sort, prefix, prefix, seq, seq, last, ext_total)
    assert out is not None
    assert alloc_sort.merge_called is True
    assert alloc_sort.need_sort is False
    assert torch.equal(alloc_sort.free_pages, torch.tensor([35], dtype=torch.int32))

    expected = torch.empty((ext_total,), dtype=torch.int32)
    sorted_pool = torch.cat([small_free, extra]).sort().values
    alloc_extend_naive(prefix, seq, last, sorted_pool, expected, page_size, "cpu")
    assert torch.equal(out, expected)


def test_fill_extend_indices_short_free_pool_raises():
    page_size = 64
    prefix = torch.tensor([0], dtype=torch.int64)
    seq = torch.tensor([page_size * 3], dtype=torch.int64)
    last = torch.tensor([0], dtype=torch.int64)
    free = torch.tensor([1, 2], dtype=torch.int32)
    out = torch.empty((page_size * 3,), dtype=torch.int32)

    with pytest.raises(AssertionError, match="insufficient free_pages"):
        _fill_extend_indices_cpu(
            prefix_lens=prefix,
            seq_lens=seq,
            last_loc=last,
            free_pages=free,
            out_indices=out,
            page_size=page_size,
        )


def test_fill_extend_indices_long_context_prealloc():
    page_size = 64
    seq_len = 163_840
    prefix = torch.tensor([0], dtype=torch.int64)
    seq = torch.tensor([seq_len], dtype=torch.int64)
    last = torch.tensor([0], dtype=torch.int64)
    free = (torch.arange(3_000, dtype=torch.int32) * 2 + 1).flip(0)

    out_naive = torch.empty((seq_len,), dtype=torch.int32)
    out_fast = torch.empty((seq_len,), dtype=torch.int32)

    alloc_extend_naive(prefix, seq, last, free, out_naive, page_size, "cpu")
    _fill_extend_indices_cpu(
        prefix_lens=prefix,
        seq_lens=seq,
        last_loc=last,
        free_pages=free,
        out_indices=out_fast,
        page_size=page_size,
    )
    assert torch.equal(out_fast, out_naive)
