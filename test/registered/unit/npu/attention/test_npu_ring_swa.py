"""Per-request prompt+ring KV regions for --uocr-ring-swa."""

import unittest
from types import SimpleNamespace

import torch

from sglang.srt.hardware_backend.npu.ring_swa import (
    RingRegionAllocator,
    attn_len,
    extend_locs,
    ring_write_slots,
    validate_ring_swa_config,
)
from sglang.srt.mem_cache.allocator.swa import PureSWATokenToKVPoolAllocator
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

PAGE = 128
WINDOW = 128


class TestRingRegionAllocator(CustomTestCase):
    def _allocator(self, pages: int = 64) -> RingRegionAllocator:
        return RingRegionAllocator(page_size=PAGE, window=WINDOW, total_pages=pages)

    def test_region_is_sized_by_the_prompt_not_the_context(self):
        """The ring holds the only generated KV, so R + window is the need."""
        regions = self._allocator()
        self.assertEqual(regions.pages_for(1000), 9)  # ceil(1128 / 128)
        self.assertEqual(regions.pages_for(1517), 13)  # ceil(1645 / 128)
        self.assertEqual(regions.pages_for(0), 1)  # window only

    def test_runs_are_page_aligned_and_packed(self):
        """First fit: the second run starts right after the first one."""
        regions = self._allocator()
        first = regions.alloc(1000)  # 9 pages
        second = regions.alloc(1000)
        self.assertEqual(first, PAGE)
        self.assertEqual(second, 10 * PAGE)
        self.assertEqual(regions.available_tokens(), (64 - 1 - 18) * PAGE)

    def test_page_zero_is_reserved_for_padded_rows(self):
        """Page 0 is the write target of padded decode rows, never a region."""
        regions = self._allocator()
        base = regions.alloc(0)  # window only, 1 page
        self.assertEqual(base, PAGE)
        self.assertEqual(regions.free, [(2, 64)])
        self.assertEqual(regions.available_tokens(), 62 * PAGE)

    def test_freed_run_is_merged_and_reusable(self):
        """Release returns the pages to the interval list and merges neighbours."""
        regions = self._allocator()
        first = regions.alloc(2000)  # 17 pages
        second = regions.alloc(2000)
        regions.free_run(first)
        regions.free_run(second)
        self.assertEqual(regions.free, [(1, 64)])
        self.assertEqual(regions.available_tokens(), 63 * PAGE)
        self.assertEqual(regions.alloc(5000), PAGE)  # 41 pages, fits again

    def test_out_of_regions_reports_none(self):
        """A request that cannot fit gets None; the caller raises prefill OOM."""
        regions = self._allocator(pages=8)
        self.assertIsNotNone(regions.alloc(500))  # 5 pages
        self.assertIsNone(regions.alloc(500))  # only 3 pages left

    def test_releasing_the_same_run_twice_is_a_no_op(self):
        """A double release must not hand the same pages out twice."""
        regions = self._allocator()
        base = regions.alloc(1000)
        regions.free_run(base)
        regions.free_run(base)
        self.assertEqual(regions.available_tokens(), 63 * PAGE)
        self.assertEqual(regions.free, [(1, 64)])

    def test_requires_a_page_besides_the_reserved_zero_page(self):
        """Without page 0 reserved, padded rows could overwrite a real run."""
        with self.assertRaises(ValueError):
            self._allocator(pages=1)

    def test_requires_page_size_greater_than_one(self):
        with self.assertRaises(ValueError):
            RingRegionAllocator(page_size=1, window=WINDOW, total_pages=64)

    def test_free_tokens_releases_each_run_by_its_base_only(self):
        """Only a run base token releases the whole run."""
        regions = self._allocator()
        first = regions.alloc(1000)  # 9 pages
        second = regions.alloc(1000)
        # Inner/ring slots are not base tokens and must leave the runs alive.
        regions.free_tokens(
            torch.tensor([first + 1, first + 3 * PAGE, second + PAGE + 17])
        )
        self.assertEqual(regions.available_tokens(), (64 - 1 - 18) * PAGE)
        regions.free_tokens(torch.tensor([first, second]))
        self.assertEqual(regions.available_tokens(), 63 * PAGE)
        self.assertEqual(regions.free, [(1, 64)])

    def test_reset_returns_the_whole_ring_to_free(self):
        regions = self._allocator(pages=8)
        regions.alloc(500)
        regions.reset()
        self.assertEqual(regions.free, [(1, 8)])
        self.assertEqual(regions.runs, {})
        self.assertEqual(regions.base_by_row, {})
        self.assertEqual(regions.available_tokens(), 7 * PAGE)

    def test_contiguous_fit_accounts_for_pending_allocations(self):
        regions = self._allocator(pages=8)  # seven usable pages
        self.assertTrue(regions.can_fit_pages(5, pending_pages=(2,)))
        self.assertFalse(regions.can_fit_pages(5, pending_pages=(2, 1)))
        self.assertFalse(regions.can_fit_pages(8))

    def test_clear_restores_ring_regions(self):
        regions = self._allocator(pages=8)
        allocator = _RingClearAllocator(regions)
        self.assertIsNotNone(regions.alloc(500))
        allocator.clear()
        self.assertEqual(regions.available_tokens(), 7 * PAGE)
        self.assertEqual(regions.free, [(1, 8)])


class _RingClearAllocator(PureSWATokenToKVPoolAllocator):
    def __init__(self, regions):
        self._uocr_ring_regions = regions
        self.swa_attn_allocator = SimpleNamespace(clear=lambda: None)
        self.free_group = None


class TestRingSWAConfigValidation(CustomTestCase):
    def _kwargs(self, **overrides):
        kwargs = dict(
            model_type="unlimited-ocr",
            window=128,
            is_v2=False,
            disable_radix_cache=True,
            enable_mixed_chunk=False,
            page_size=128,
        )
        kwargs.update(overrides)
        return kwargs

    def test_accepts_v1_ascend_configuration(self):
        validate_ring_swa_config(**self._kwargs())

    def test_rejects_v2_checkpoint(self):
        with self.assertRaisesRegex(ValueError, "v1"):
            validate_ring_swa_config(**self._kwargs(is_v2=True))

    def test_rejects_mixed_chunk(self):
        with self.assertRaisesRegex(ValueError, "mixed-chunk"):
            validate_ring_swa_config(**self._kwargs(enable_mixed_chunk=True))

    def test_rejects_radix_cache_and_page_size_one(self):
        with self.assertRaisesRegex(ValueError, "disable-radix-cache"):
            validate_ring_swa_config(**self._kwargs(disable_radix_cache=False))
        with self.assertRaisesRegex(ValueError, "page size"):
            validate_ring_swa_config(**self._kwargs(page_size=1))

    def test_rejects_non_positive_window(self):
        for window in (0, -1):
            with self.subTest(window=window):
                with self.assertRaisesRegex(ValueError, "sliding window"):
                    validate_ring_swa_config(**self._kwargs(window=window))


class TestRingSlots(CustomTestCase):
    def test_extend_locs_stay_linear_inside_each_region(self):
        """Prefill writes base + position for every request in the batch."""
        locs = extend_locs(
            bases=torch.tensor([0, 4 * PAGE]),
            prefix_lens=torch.tensor([0, 5]),
            seq_lens=torch.tensor([3, 7]),
            device="cpu",
        )
        self.assertEqual(locs.tolist(), [0, 1, 2, 4 * PAGE + 5, 4 * PAGE + 6])

    def test_write_slots_wrap_in_place_after_the_window(self):
        """Token t lands on base + R + (t mod W); nothing is ever moved."""
        region_base = 2 * PAGE
        positions = region_base + torch.arange(10, 20)  # t = 0..9, prompt of 10
        slots = ring_write_slots(
            cache_loc=positions,
            region_base=torch.tensor(region_base),
            prompt_lens=torch.tensor([10]),
            window=4,
        )
        self.assertEqual(
            slots.tolist(),
            [
                region_base + 10,
                region_base + 11,
                region_base + 12,
                region_base + 13,
                region_base + 10,
                region_base + 11,
                region_base + 12,
                region_base + 13,
                region_base + 10,
                region_base + 11,
            ],
        )

    def test_write_slots_accept_an_already_wrapped_slot(self):
        """Ring mapping is idempotent, so out_cache_loc can already be a slot."""
        region_base = 2 * PAGE
        wrapped = ring_write_slots(
            cache_loc=torch.tensor([region_base + 20]),
            region_base=torch.tensor([region_base]),
            prompt_lens=torch.tensor([10]),
            window=4,
        )
        self.assertEqual(
            ring_write_slots(
                cache_loc=wrapped,
                region_base=torch.tensor([region_base]),
                prompt_lens=torch.tensor([10]),
                window=4,
            ).tolist(),
            wrapped.tolist(),
        )

    def test_attn_len_saturates_at_prompt_plus_window(self):
        """Attention never reads past one window of generated tokens."""
        got = attn_len(
            prompt_lens=torch.tensor([10, 10]),
            seq_lens=torch.tensor([12, 500]),
            window=4,
        )
        self.assertEqual(got.tolist(), [12, 14])


if __name__ == "__main__":
    unittest.main()
