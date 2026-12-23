"""trtllm-gen's sparse MLA addresses the KV cache by row id from the base
pointer, so a unified pool's entry stride must ride in the sparse index rather
than in the tensor; these cases pin that translation."""

import unittest

import torch

from sglang.srt.layers.attention.dsa.sparse_rows import SparseRowCache, sparse_row_cache
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _arena(num_slots: int, layers: int, row: int) -> torch.Tensor:
    """A unified arena band: one entry per slot holding every layer's row."""
    return torch.arange(num_slots * layers * row, dtype=torch.float32).view(
        num_slots, layers, row
    )


def _kernel_rows(cache: SparseRowCache, band: torch.Tensor) -> torch.Tensor:
    """The cache as trtllm-gen reads it: rows of ``kv_cache_dim`` from the base
    pointer, past the declared page extent as well."""
    offset = cache.paged.storage_offset()
    dim = cache.kv_cache_dim
    stored = band.untyped_storage().size() // band.element_size()
    return torch.as_strided(band, ((stored - offset) // dim, dim), (dim, 1), offset)


class TestSparseRows(CustomTestCase):
    def test_static_pool_slots_pass_through(self):
        cache = SparseRowCache(torch.randn(64, 1, 576), page_size=1)
        self.assertEqual(cache.rows_per_slot, 1)
        slots = torch.tensor([[0, 5, -1, 63]], dtype=torch.int32)
        self.assertIs(cache.row_ids(slots), slots)

    def test_entry_stride_rides_in_the_index(self):
        arena = _arena(num_slots=16, layers=5, row=8)
        for layer in range(5):
            view = arena[:, layer]
            cache = SparseRowCache(view, page_size=1)
            self.assertEqual(cache.rows_per_slot, 5)
            rows = cache.row_ids(torch.tensor([[0, 3, -1, 15]]))
            self.assertTrue(torch.equal(rows, torch.tensor([[0, 15, -1, 75]])))
            flat = _kernel_rows(cache, view)
            for slot in (0, 3, 15):
                row = int(cache.row_ids(torch.tensor(slot)))
                self.assertTrue(torch.equal(flat[row], view[slot]))

    def test_a_multi_token_page_keeps_its_rows(self):
        arena = _arena(num_slots=32, layers=2, row=8)
        view = arena[:, 1]
        cache = SparseRowCache(view, page_size=4)
        self.assertEqual(cache.paged.shape[2], 4)
        flat = _kernel_rows(cache, view)
        for slot in (0, 7, 31):
            row = int(cache.row_ids(torch.tensor(slot)))
            self.assertTrue(torch.equal(flat[row], view[slot]))

    def test_the_last_slot_stays_inside_the_band(self):
        arena = _arena(num_slots=4, layers=3, row=8)
        view = arena[:, 2]
        cache = SparseRowCache(view, page_size=1)
        flat = _kernel_rows(cache, view)
        last = int(cache.row_ids(torch.tensor(3)))
        self.assertGreater(flat.shape[0], last)
        self.assertTrue(torch.equal(flat[last], view[3]))

    def test_a_slot_stride_that_splits_a_row_is_refused(self):
        split = torch.empty(16, 13).as_strided((4, 8), (13, 1))
        with self.assertRaisesRegex(AssertionError, "whole number"):
            SparseRowCache(split, page_size=1)

    def test_each_layer_memoizes_its_own_form(self):
        arena = _arena(num_slots=8, layers=2, row=8)
        cached = {}
        first = sparse_row_cache(arena[:, 0], page_size=1, cached=cached)
        self.assertIs(sparse_row_cache(arena[:, 0], page_size=1, cached=cached), first)
        other = sparse_row_cache(arena[:, 1], page_size=1, cached=cached)
        self.assertIsNot(other, first)

    def test_paged_composite_layout_maps_slots_to_rows_and_rows_2d(self):
        """A 4D layer-major composite view ``[pages, page_size, 1, row]`` maps
        slot ``s`` to ``(s // page_size) * rows_per_page + s % page_size``,
        preserves negative sentinels and int32 dtype, and matches ``rows_2d``."""
        num_pages, buf_page_size, row, rows_per_page = 6, 4, 8, 13
        raw = torch.arange(num_pages * rows_per_page * row, dtype=torch.float32)
        for layer in range(3):
            offset = layer * buf_page_size * row
            view = torch.as_strided(
                raw,
                size=(num_pages, buf_page_size, 1, row),
                stride=(rows_per_page * row, row, row, 1),
                storage_offset=offset,
            )
            cache = SparseRowCache(view, page_size=buf_page_size)
            self.assertEqual(cache.buf_page_size, buf_page_size)
            self.assertEqual(cache.rows_per_page, rows_per_page)
            slots = torch.tensor([[-1, 0, 3, 4, 5, 23]], dtype=torch.int32)
            mapped = cache.row_ids(slots)
            self.assertEqual(mapped.dtype, torch.int32)
            self.assertEqual(
                mapped.tolist(),
                [[-1, 0, 3, rows_per_page, rows_per_page + 1, 5 * rows_per_page + 3]],
            )
            flat = _kernel_rows(cache, view)
            for slot in (0, 3, 4, 5, 19, 23):
                r = int(cache.row_ids(torch.tensor(slot, dtype=torch.int32)))
                expected = view[slot // buf_page_size, slot % buf_page_size, 0]
                self.assertTrue(torch.equal(flat[r], expected))
                self.assertTrue(torch.equal(cache.rows_2d[r], expected))

    def test_paged_packed_layout_passes_through(self):
        """A 4D buffer with no inter-page gap keeps identity slot ids."""
        buf = torch.randn(4, 4, 1, 8)
        cache = SparseRowCache(buf, page_size=4)
        slots = torch.tensor([[0, 5, -1, 15]], dtype=torch.int32)
        self.assertIs(cache.row_ids(slots), slots)
        self.assertEqual(cache.rows_2d.shape, (16, 8))

    def test_paged_unaligned_page_stride_is_refused(self):
        raw = torch.empty(1000)
        bad = torch.as_strided(raw, (4, 2, 1, 8), (21, 8, 8, 1))
        with self.assertRaisesRegex(AssertionError, "whole number"):
            SparseRowCache(bad, page_size=2)

    def test_paged_page_size_one_maps_strided_pages(self):
        raw = torch.arange(100, dtype=torch.float32)
        view = torch.as_strided(raw, (4, 1, 1, 8), (24, 8, 8, 1))
        cache = SparseRowCache(view, page_size=1)
        slots = torch.tensor([-1, 0, 1, 2, 3], dtype=torch.int32)
        mapped = cache.row_ids(slots)
        self.assertEqual(mapped.tolist(), [-1, 0, 3, 6, 9])
        for slot in range(4):
            self.assertTrue(
                torch.equal(cache.rows_2d[mapped[slot + 1]], view[slot, 0, 0])
            )


if __name__ == "__main__":
    unittest.main()
