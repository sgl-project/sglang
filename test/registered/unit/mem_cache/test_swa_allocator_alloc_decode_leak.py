"""Regression: SWA paged alloc_decode must gate both pools before popping full pages.

Old code popped full-attention pages, then found SWA exhausted and returned None
without returning the full pages: every retry leaked num_new_pages * page_size
full-attention slots until the full pool deadlocked.
"""

import unittest
from types import SimpleNamespace

import torch

from sglang.srt.mem_cache.allocator.swa import SWATokenToKVPoolAllocator
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")
PAGE_SIZE = 16


class _FakePagedAllocator:
    """Minimal paged allocator: pops new pages or returns None."""

    def __init__(self, num_free_pages, base_index):
        self.free_pages = torch.arange(num_free_pages, dtype=torch.int64)
        self.base_index = base_index
        self.alloc_decode_calls = 0

    def available_size(self):
        return len(self.free_pages) * PAGE_SIZE

    def merge_and_sort_free(self):
        pass

    def alloc_decode(self, seq_lens, seq_lens_cpu, last_loc):
        self.alloc_decode_calls += 1
        num_new_pages = int((seq_lens_cpu % PAGE_SIZE == 1).int().sum())
        if num_new_pages > len(self.free_pages):
            return None
        self.free_pages = self.free_pages[num_new_pages:]
        return torch.full((len(seq_lens),), self.base_index, dtype=torch.int64)


def _make_allocator(full_free_pages, swa_free_pages):
    full = _FakePagedAllocator(full_free_pages, 7 * PAGE_SIZE + 15)
    swa = _FakePagedAllocator(swa_free_pages, 3 * PAGE_SIZE + 15)
    mapping = torch.zeros(64 * PAGE_SIZE, dtype=torch.int64)
    allocator = SimpleNamespace(
        page_size=PAGE_SIZE,
        device="cpu",
        _swa_req_ring=False,
        full_attn_allocator=full,
        swa_attn_allocator=swa,
        full_to_swa_index_mapping=mapping,
        translate_loc_from_full_to_swa=lambda loc: mapping[loc],
    )
    return allocator, full, swa, mapping


def _alloc_decode(allocator, seq_len):
    seq_lens = torch.tensor([seq_len], dtype=torch.int64)
    last_loc = torch.tensor([seq_len - 2], dtype=torch.int64)
    return SWATokenToKVPoolAllocator.alloc_decode(
        allocator, seq_lens, seq_lens, last_loc, req_to_token_write=None
    )


class TestSWAAllocDecodeLeak(CustomTestCase):
    def test_swa_exhausted_returns_none_without_leaking_full_pages(self):
        allocator, full, swa, _ = _make_allocator(full_free_pages=64, swa_free_pages=0)
        before = full.available_size()
        # seq_len 17 is the first slot of a new page: one page per pool.
        for _ in range(10):
            self.assertIsNone(_alloc_decode(allocator, 17))
            self.assertEqual(full.available_size(), before)
        self.assertEqual((full.alloc_decode_calls, swa.alloc_decode_calls), (0, 0))

    def test_normal_decode_pops_both_pools_and_maps(self):
        allocator, full, swa, mapping = _make_allocator(8, 8)
        indices = _alloc_decode(allocator, 17)
        self.assertEqual(indices.tolist(), [7 * PAGE_SIZE + 15])
        self.assertEqual(mapping[indices].tolist(), [3 * PAGE_SIZE + 15])
        self.assertEqual(full.available_size(), 7 * PAGE_SIZE)
        self.assertEqual(swa.available_size(), 7 * PAGE_SIZE)

    def test_empty_batch_returns_empty_int64_tensor(self):
        allocator, full, swa, _ = _make_allocator(8, 0)
        empty = torch.empty((0,), dtype=torch.int64)
        out = SWATokenToKVPoolAllocator.alloc_decode(
            allocator, empty, empty, None, req_to_token_write=None
        )
        self.assertEqual((out.dtype, out.numel()), (torch.int64, 0))
        self.assertEqual((full.alloc_decode_calls, swa.alloc_decode_calls), (0, 0))


if __name__ == "__main__":
    unittest.main()
