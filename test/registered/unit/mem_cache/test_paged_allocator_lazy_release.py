"""need_sort (PD) allocators stage released pages, merge only under allocation
pressure, and take decode steps from the tail of the free list."""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import torch

from sglang.srt.mem_cache import allocation
from sglang.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator
from sglang.srt.mem_cache.allocator.token import TokenToKVPoolAllocator
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.mem_cache.static_kv_storage import StaticKVStorage
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

PAGE_SIZE = 2
NUM_PAGES = 16


def _make_allocator(*, need_sort: bool) -> PagedTokenToKVPoolAllocator:
    return PagedTokenToKVPoolAllocator(
        size=NUM_PAGES * PAGE_SIZE,
        page_size=PAGE_SIZE,
        dtype=torch.float16,
        device="cpu",
        kvcache=None,
        need_sort=need_sort,
    )


def _page_ids(indices: torch.Tensor) -> torch.Tensor:
    return indices[::PAGE_SIZE] // PAGE_SIZE


def _alloc_decode_page(allocator, *, seq_len: int, last_loc: int) -> int:
    # CPU tensors: the Triton allocation kernel needs a GPU.
    allocator.use_triton_kernels = False
    seq_lens = torch.tensor([seq_len])
    out = allocator.alloc_decode(seq_lens, seq_lens, torch.tensor([last_loc]))
    return int(out[0]) // PAGE_SIZE


class TestPagedAllocatorLazyRelease(CustomTestCase):
    def test_release_stages_until_free_pages_run_dry(self):
        allocator = _make_allocator(need_sort=True)
        allocated = allocator.alloc(24)
        free_pages_before = allocator.free_pages

        with patch.object(torch, "cat", wraps=torch.cat) as cat_mock:
            allocator.free(allocated[:2])
            allocator.free(allocated[4:6])
            self.assertIs(allocator.free_pages, free_pages_before)
            self.assertEqual(allocator.num_staged_pages, 2)
            self.assertEqual(allocator.available_size(), 12)
            cat_mock.assert_not_called()

            # free_pages still covers this: no merge.
            primary = allocator.alloc(8)
            self.assertTrue(torch.equal(_page_ids(primary), torch.arange(13, 17)))
            cat_mock.assert_not_called()

            # Pressure: one merge, staged pages come back sorted.
            reused = allocator.alloc(4)
            self.assertTrue(torch.equal(_page_ids(reused), torch.tensor([1, 3])))
            self.assertEqual(cat_mock.call_count, 1)

        self.assertEqual(allocator.num_staged_pages, 0)
        self.assertEqual(allocator.staged_pages, [])

    def test_decode_page_does_not_split_a_later_prompt_range(self):
        """A PD decode server writes transfers into prompt ranges; a running
        request's decode page must not sit inside one allocated after a merge."""
        allocator = _make_allocator(need_sort=True)
        running = allocator.alloc(4)
        first = allocator.alloc(4)
        self.assertEqual(
            _alloc_decode_page(allocator, seq_len=5, last_loc=int(running[-1])),
            NUM_PAGES,
        )
        second = allocator.alloc(4)
        allocator.free(first)
        allocator.free(second)
        allocator.alloc(len(allocator.free_pages) * PAGE_SIZE)

        prompt = allocator.alloc(8)
        self.assertEqual(_page_ids(prompt).tolist(), [3, 4, 5, 6])

    def test_decode_page_comes_from_the_head_without_need_sort(self):
        allocator = _make_allocator(need_sort=False)
        running = allocator.alloc(4)
        self.assertEqual(
            _alloc_decode_page(allocator, seq_len=5, last_loc=int(running[-1])), 3
        )

    def test_decode_step_inside_a_page_keeps_the_free_list(self):
        """Most decode steps need no new page; such a step must take none."""
        allocator = _make_allocator(need_sort=True)
        running = allocator.alloc(PAGE_SIZE)
        self.assertEqual(
            _alloc_decode_page(allocator, seq_len=2, last_loc=int(running[0])), 1
        )
        self.assertEqual(allocator.free_pages.tolist(), list(range(2, NUM_PAGES + 1)))

    def test_clear_drops_staged_pages(self):
        allocator = _make_allocator(need_sort=True)
        allocator.free(allocator.alloc(4))

        allocator.clear()
        self.assertEqual(allocator.available_size(), allocator.size)
        self.assertEqual(allocator.staged_pages, [])

    def test_reuse_guard_waits_only_when_staged_pages_are_needed(self):
        allocator = _make_allocator(need_sort=True)
        allocated = allocator.alloc(24)
        event = Mock()
        allocator.set_reuse_guard_event(event)
        allocator.free(allocated[:2])
        # Fresh pages are safe to hand to an asynchronous PD transfer.
        allocator.alloc(8)
        event.synchronize.assert_not_called()

        reused = allocator.alloc(2)
        self.assertTrue(torch.equal(_page_ids(reused), torch.tensor([1])))
        event.synchronize.assert_called_once_with()
        allocator.merge_and_sort_free()
        event.synchronize.assert_called_once_with()


class TestReceiveRangesStayContiguous(CustomTestCase):
    def test_page_size_one_receive_takes_the_head_and_decode_the_tail(self):
        """A received range must not interleave with decode slots taken between
        receives, or a later receive straddles them."""
        allocator = TokenToKVPoolAllocator(
            16, torch.float16, "cpu", None, need_sort=True
        )
        storage = StaticKVStorage(None, allocator)
        received = storage.take_tokens(4, make_room=lambda _: None, receive=True)
        decoded = storage.take_tokens(2, make_room=lambda _: None, decode=True)
        self.assertEqual(received.tolist(), [1, 2, 3, 4])
        self.assertEqual(decoded.tolist(), [15, 16])
        later = storage.take_tokens(10, make_room=lambda _: None, receive=True)
        self.assertEqual(later.tolist(), list(range(5, 15)))

    def test_page_size_one_decode_and_spec_decode_take_the_tail(self):
        """Decode steps reach the allocator through `alloc_for_decode` and
        `alloc_for_spec_decode`; either one back at the head splits receives."""
        allocator = TokenToKVPoolAllocator(
            16, torch.float16, "cpu", None, need_sort=True
        )
        table = ReqToTokenPool(
            size=2, row_width=8, device="cpu", enable_memory_saver=False
        )
        tree_cache = SimpleNamespace(
            req_to_token_pool=table,
            token_to_kv_pool_allocator=allocator,
            page_size=1,
            supports_prefix_sharing=lambda: False,
        )
        rows = torch.tensor([1])
        seq_lens = torch.tensor([4])
        req = SimpleNamespace(kv=MagicMock())
        batch = SimpleNamespace(
            reqs=[req],
            device="cpu",
            tree_cache=tree_cache,
            req_to_token_pool=table,
            req_pool_indices=rows,
            req_pool_indices_cpu=rows,
            seq_lens=seq_lens,
            seq_lens_cpu=seq_lens,
            model_config=SimpleNamespace(is_encoder_decoder=False),
            maybe_evict_swa=lambda: None,
        )
        self.assertEqual(allocation.alloc_for_decode(batch, 1).tolist(), [16])

        # The row write needs Triton on a GPU build: read the slots it is handed.
        with patch.object(allocation, "assign_req_to_token_pool_func") as write:
            allocation.alloc_for_spec_decode(
                tree_cache,
                table,
                reqs=[req],
                req_pool_indices=rows,
                cur_kv_lens=seq_lens + 1,
                cur_kv_lens_cpu=seq_lens + 1,
                nxt_kv_lens=seq_lens + 3,
                nxt_kv_lens_cpu=seq_lens + 3,
                num_needed_tokens=2,
            )
        self.assertEqual(write.call_args.args[4].tolist(), [14, 15])

    def test_page_size_one_decode_reuses_released_slots(self):
        """Released slots wait unmerged under need_sort; a decode step that
        needs them must get them, as a head allocation does."""
        allocator = TokenToKVPoolAllocator(
            4, torch.float16, "cpu", None, need_sort=True
        )
        storage = StaticKVStorage(None, allocator)
        held = storage.take_tokens(4, make_room=lambda _: None, receive=True)
        storage.free_tokens(held[:2])
        self.assertEqual(
            storage.take_tokens(2, make_room=lambda _: None, decode=True).tolist(),
            [1, 2],
        )

    def test_page_size_one_prefill_extends_a_cached_prefix_in_one_range(self):
        """A PD prefill server sends a cached prefix one descriptor per
        contiguous slot range; the slots of successive turns must stay adjacent."""
        allocator = TokenToKVPoolAllocator(
            16, torch.float16, "cpu", None, need_sort=True
        )
        storage = StaticKVStorage(None, allocator)
        first_turn = storage.take_tokens(4, make_room=lambda _: None)
        second_turn = storage.take_tokens(4, make_room=lambda _: None)
        self.assertEqual(
            torch.cat((first_turn, second_turn)).tolist(), list(range(1, 9))
        )

    def test_page_size_one_without_need_sort_takes_the_head(self):
        allocator = TokenToKVPoolAllocator(
            16, torch.float16, "cpu", None, need_sort=False
        )
        storage = StaticKVStorage(None, allocator)
        storage.take_tokens(4, make_room=lambda _: None, receive=True)
        self.assertEqual(
            storage.take_tokens(2, make_room=lambda _: None, decode=True).tolist(),
            [5, 6],
        )


if __name__ == "__main__":
    unittest.main()
