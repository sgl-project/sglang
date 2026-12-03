"""PinnableHostCache: rows that outlive the KV slots that wrote them."""

import unittest

import torch

from sglang.srt.state_capturer.base import (
    BaseHostCache,
    PinnableHostCache,
    TopkCaptureOutput,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

NUM_SLOTS = 16
NUM_LAYERS = 2
TOPK = 3


def _rows(generator: torch.Generator, n: int) -> torch.Tensor:
    return torch.randint(
        0, 100, (n, NUM_LAYERS, TOPK), dtype=torch.int32, generator=generator
    )


class TestPinnableHostCache(CustomTestCase):
    def setUp(self):
        self.generator = torch.Generator().manual_seed(0)

    def _cache(self, num_spare_rows: int) -> PinnableHostCache:
        cache = PinnableHostCache(
            num_tokens=NUM_SLOTS,
            num_spare_rows=num_spare_rows,
            num_layers=NUM_LAYERS,
            topk_size=TOPK,
            name="test",
            device="cpu",
        )
        # A GPU host registers the buffer's pages until destroy().
        self.addCleanup(cache.destroy)
        return cache

    def test_unpinned_writes_match_a_plain_host_cache(self):
        plain = BaseHostCache(
            num_tokens=NUM_SLOTS,
            num_layers=NUM_LAYERS,
            topk_size=TOPK,
            name="plain",
            device="cpu",
        )
        self.addCleanup(plain.destroy)
        cache = self._cache(num_spare_rows=4)
        for _ in range(20):
            slots = torch.randperm(NUM_SLOTS, generator=self.generator)[:5]
            rows = _rows(self.generator, 5)
            plain.write(slots, rows)
            cache.write(slots, rows)
        self.assertTrue(torch.equal(cache.buffer[:NUM_SLOTS], plain.buffer))
        all_slots = torch.arange(NUM_SLOTS)
        self.assertTrue(torch.equal(cache.read(all_slots), plain.read(all_slots)))
        self.assertEqual(cache._num_free_rows, 4)

    def test_write_to_a_pinned_slot_keeps_the_pinned_row(self):
        cache = self._cache(num_spare_rows=4)
        slots = torch.tensor([3, 7])
        first = _rows(self.generator, 2)
        cache.write(slots, first)
        row_ids = cache.pin(slots)

        second = _rows(self.generator, 2)
        cache.write(slots, second)

        self.assertTrue(torch.equal(cache.buffer[row_ids], first))
        self.assertTrue(torch.equal(cache.read(slots), second))
        self.assertEqual(cache._num_free_rows, 2)

    def test_a_row_stays_until_every_pin_is_undone(self):
        cache = self._cache(num_spare_rows=4)
        slots = torch.tensor([5])
        first = _rows(self.generator, 1)
        cache.write(slots, first)
        pin_a = cache.pin(slots)
        pin_b = cache.pin(slots)
        self.assertEqual(cache.num_pinned_rows, 1)
        cache.write(slots, _rows(self.generator, 1))

        cache.unpin(pin_a)
        self.assertTrue(torch.equal(cache.buffer[pin_b], first))
        self.assertEqual(cache._num_free_rows, 3)

        cache.unpin(pin_b)
        self.assertEqual(cache.num_pinned_rows, 0)
        self.assertEqual(cache._num_free_rows, 4)

    def test_unpinning_a_row_its_slot_still_points_at_frees_no_spare_row(self):
        cache = self._cache(num_spare_rows=4)
        slots = torch.tensor([1, 2])
        cache.unpin(cache.pin(slots))
        self.assertEqual(cache.num_pinned_rows, 0)
        self.assertEqual(cache._num_free_rows, 4)
        rows = _rows(self.generator, 2)
        cache.write(slots, rows)
        self.assertTrue(torch.equal(cache.buffer[slots], rows))

    def test_pin_beyond_the_spare_rows_pins_nothing(self):
        cache = self._cache(num_spare_rows=2)
        held = cache.pin(torch.tensor([0, 1]))
        self.assertIsNotNone(held)

        self.assertIsNone(cache.pin(torch.tensor([1, 2])))
        self.assertEqual(cache.num_pinned_rows, 2)
        self.assertEqual(int(cache._pins.sum()), 2)
        # Pinning already pinned rows again needs no further spare row.
        self.assertIsNotNone(cache.pin(torch.tensor([0, 1])))

    def test_random_operations_keep_pinned_rows_and_the_row_accounting(self):
        cache = self._cache(num_spare_rows=NUM_SLOTS)
        pins = []  # (row_ids, the rows they held when pinned)
        for _ in range(300):
            op = int(torch.randint(0, 3, (1,), generator=self.generator))
            count = int(torch.randint(1, 6, (1,), generator=self.generator))
            slots = torch.randperm(NUM_SLOTS, generator=self.generator)[:count]
            if op == 0:
                cache.write(slots, _rows(self.generator, count))
            elif op == 1:
                row_ids = cache.pin(slots)
                if row_ids is not None:
                    pins.append((row_ids, cache.buffer[row_ids].clone()))
            elif pins:
                index = int(torch.randint(0, len(pins), (1,), generator=self.generator))
                cache.unpin(pins.pop(index)[0])

            for row_ids, expected in pins:
                self.assertTrue(torch.equal(cache.buffer[row_ids], expected))
            # Every slot points at its own row, and no pinned row was handed to another.
            self.assertEqual(cache._row_of_slot.unique().numel(), NUM_SLOTS)
            self.assertFalse(bool(cache._orphaned[cache._row_of_slot].any()))
            self.assertEqual(cache.num_pinned_rows, int((cache._pins > 0).sum()))
            self.assertEqual(
                cache._num_free_rows, NUM_SLOTS - int(cache._orphaned.sum())
            )
            self.assertTrue(bool((cache._pins[cache._orphaned] > 0).all()))

        for row_ids, _ in pins:
            cache.unpin(row_ids)
        self.assertEqual(cache.num_pinned_rows, 0)
        self.assertEqual(cache._num_free_rows, NUM_SLOTS)
        self.assertEqual(
            cache._free_rows.unique().numel() + cache._row_of_slot.unique().numel(),
            2 * NUM_SLOTS,
        )

    def test_stored_rows_stay_under_their_ids_until_unpinned(self):
        cache = self._cache(num_spare_rows=4)
        rows = _rows(self.generator, 3)
        row_ids = cache.store(rows)
        self.assertEqual(cache.num_pinned_rows, 3)
        cache.write(torch.arange(NUM_SLOTS), _rows(self.generator, NUM_SLOTS))
        self.assertTrue(torch.equal(cache.buffer[row_ids], rows))

        self.assertIsNone(cache.store(_rows(self.generator, 2)))
        cache.unpin(row_ids)
        self.assertEqual(cache.num_pinned_rows, 0)
        self.assertEqual(cache._num_free_rows, 4)

    def test_capture_output_writes_through_the_cache(self):
        cache = self._cache(num_spare_rows=4)
        slots = torch.tensor([4, 9])
        first = _rows(self.generator, 2)
        TopkCaptureOutput(out_cache_loc=slots, topk=first, host_cache=cache).finalize()
        row_ids = cache.pin(slots)

        second = _rows(self.generator, 2)
        TopkCaptureOutput(out_cache_loc=slots, topk=second, host_cache=cache).finalize()

        self.assertTrue(torch.equal(cache.buffer[row_ids], first))
        self.assertTrue(torch.equal(cache.read(slots), second))


if __name__ == "__main__":
    unittest.main()
