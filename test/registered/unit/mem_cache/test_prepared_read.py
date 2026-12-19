"""Physical address ownership, coverage and bounds across memory modes."""

import unittest
from types import SimpleNamespace

import torch

from sglang.kernels.ops.kvcache.physical_ids import (
    COMPLETE,
    AddressError,
    AddressSource,
    DraftProjection,
    PhysicalRows,
    PreparedRead,
    ReadBinding,
    SlotBounds,
)
from sglang.srt.mem_cache.kv.alloc.prepared_read import address_source
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.kernels.physical_ids import check_reference, resolve_slot
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestPreparedRead(CustomTestCase):
    def test_interior_and_cropped_origin(self):
        # A correct page leader cannot certify an altered middle token.
        table = torch.tensor([[0] * 8, [40, 41, 42, 43, 80, 81, 82, 83]])
        src = AddressSource(SlotBounds(128))
        ids = torch.tensor([[20, 0, 0], [11, 0, 0]], dtype=torch.int32)
        rows = PhysicalRows(ids[:, :1], page_size=4, origin=torch.tensor([4, 0]))
        self.assertEqual(rows.flat().data_ptr(), ids.data_ptr())
        self.assertEqual(rows.flat().tolist(), [20, 0, 0, 11])
        self.assertEqual(check_reference(src, rows, table, 1, 0, 5, 8), COMPLETE)
        table[1, 6] = 85
        self.assertEqual(
            check_reference(src, rows, table, 1, 0, 5, 8),
            6 << 8 | AddressError.PROJECTION,
        )

    def test_lane_status_and_error_precedence(self):
        src = AddressSource.for_static(32, 4)
        table = torch.tensor([[0] * 4, [4, 5, 6, 7]])
        rows = PhysicalRows(torch.tensor([[1]]), page_size=4)
        for request, lane, start, end, expected in (
            (0, 0, 0, 0, COMPLETE),  # graph padding
            (0, 1, 0, 5, COMPLETE),
            (2, 0, 0, 5, AddressError.REQUEST),
            (1, 0, 0, 5, AddressError.SHAPE),
            (1, 1, 0, 1, AddressError.SHAPE),
            (1, 1, 1, 1, COMPLETE),
        ):
            with self.subTest(request=request, lane=lane, start=start, end=end):
                self.assertEqual(
                    check_reference(src, rows, table, request, lane, start, end),
                    expected,
                )
        for origin in (-4, 1, 8):
            bad = PhysicalRows(rows.ids, page_size=4, origin=torch.tensor([origin]))
            for end in (0, 1):
                with self.subTest(origin=origin, end=end):
                    self.assertEqual(
                        check_reference(src, bad, table, 1, 0, 0, end),
                        AddressError.SHAPE,
                    )

    def test_invalid_map_extent_and_conflicting_origins(self):
        ids = torch.arange(8)
        with self.assertRaisesRegex(ValueError, "positive map_length"):
            AddressSource(SlotBounds(8), mapping=ids)
        with self.assertRaisesRegex(ValueError, "positive map_length"):
            AddressSource.for_static(8, 1, swa_map=ids[:1])
        empty = AddressSource.for_slots(8, ids[:0])
        self.assertEqual(empty.resolve(ids[:2]).tolist(), [-2, -2])
        with self.assertRaisesRegex(ValueError, "origin"):
            ReadBinding.packed(
                ids, torch.tensor([0, 8]), origin=torch.tensor([0]), window_origin=True
            )

    def test_resolve_matches_scalar_oracle(self):
        rng = torch.Generator().manual_seed(17)
        raw = torch.randint(-32, 192, (512,), generator=rng)
        raw[:12] = torch.tensor([-1, 0, 1, 3, 4, 7, 8, 31, 32, 126, 127, 128])
        tokens = torch.randint(-8, 144, (129,), generator=rng)
        tokens[4:8] = torch.tensor([0, 3, 4, 127])
        tokens[-1] = 9
        pages = torch.tensor([0, -1, 1, 0, 31, 32, 2**62, 7, 9])
        for source in (
            AddressSource.for_slots(128),
            AddressSource.for_static(128, 4),
            AddressSource.for_slots(128, tokens),
            AddressSource.for_static(128, 4, swa_map=tokens),
            AddressSource.for_slots(128, pages, 4),
            AddressSource.for_allocator_map(SlotBounds(128, first=4), pages, 4),
        ):
            with self.subTest(unit=source.map_unit, length=source.map_length):
                expected = [resolve_slot(source, x) for x in raw.tolist()]
                self.assertEqual(
                    source.resolve(raw, missing=-99).tolist(),
                    [-99 if x is None else x for x in expected],
                )

    def test_unit_map_and_reserved_prefix(self):
        # The sink can span several physical pages. Its last page is
        # still below the first usable slot.
        b = SlotBounds(100, first=16)
        mapping = torch.tensor([3, 1, 3, 5, 2**62, 20])
        space = SimpleNamespace(
            read_mapping=lambda: mapping,
            table=mapping,
            read_v2p=mapping,
        )
        src = address_source(space, AddressSource(b), 4)
        self.assertEqual(
            [resolve_slot(src, x) for x in (-1, 3, 7, 9, 14, 16, 20)],
            [None, None, None, None, 22, None, None],
        )
        with self.assertRaises(ValueError):
            address_source(space, AddressSource.for_slots(100, mapping), 4)
        space.read_v2p = None
        with self.assertRaises(ValueError):
            address_source(space, AddressSource(b), 4)

    def test_token_map_and_csr(self):
        # No page promise. Two disjoint virtual rows map to consecutive slots.
        b = SlotBounds(128)
        src = AddressSource(b, torch.tensor([0, 43, 41, 40, 42]), 1, 5)
        table = torch.tensor([[0] * 4, [3, 2, 4, 1]])
        rows = PhysicalRows(
            torch.tensor([41, 42, 43]), torch.tensor([0, 3]), origin=torch.tensor([1])
        )
        self.assertEqual(check_reference(src, rows, table, 1, 0, 1, 4), COMPLETE)
        self.assertEqual(
            check_reference(src, rows, table, 1, 0, 0, 4), AddressError.COVERAGE
        )
        rows.indptr[1] = 4
        self.assertEqual(
            check_reference(src, rows, table, 1, 0, 1, 4), AddressError.SHAPE
        )

    def test_static_bounds_follow_allocator_and_survive_binding(self):
        space = SimpleNamespace(table=None, read_mapping=lambda: None, write=None)
        for page in (1, 64):
            limit = 3 * page
            ids = torch.tensor([-1, 0, page - 1, page, limit - 1, limit])
            mapping = torch.arange(limit + 1)
            # Raw label rows have no allocator page. Row 1 remains usable
            # even when the static pool below reserves the first 64 slots.
            self.assertEqual(
                AddressSource.for_slots(limit).resolve(torch.tensor([0, 1])).tolist(),
                [-2, 1],
            )
            # Make both the reserved interval and sentinel point at valid slots.
            mapping[:page] = page
            mapping[-1] = page + 1
            for table in (None, mapping):
                source = AddressSource.for_static(limit, page, swa_map=table)
                for src in (source, address_source(space, source, page)):
                    self.assertEqual(
                        src.resolve(ids).tolist(), [-2, -2, -2, page, limit - 1, -2]
                    )
                    self.assertEqual(src.map_length, 0 if table is None else limit)
            self.assertEqual(
                AddressSource.for_slots(limit, mapping).resolve(ids[-1:]).item(),
                page + 1,
            )
            mapping[-1] = -1
            mapping[page] = 0
            src = AddressSource.for_static(limit, page, swa_map=mapping)
            self.assertEqual(
                src.resolve(ids, evicted=0).tolist(), [-2, -2, -2, 0, limit - 1, -2]
            )
            self.assertEqual(mapping[-1].item(), -1)

    def test_replaced_rows_stay_alive_for_their_reader(self):
        ids = torch.tensor([[10], [20]])
        old = PreparedRead(
            PhysicalRows(ids, page_size=4),
            SlotBounds(128),
            torch.empty(2, 8, dtype=torch.int64),
        )
        self.assertEqual(old.rows.flat().data_ptr(), ids.data_ptr())
        ids = ids.flip(0)
        self.assertEqual(ids[:, 0].tolist(), [20, 10])
        self.assertEqual(old.rows.flat().tolist(), [10, 20])

    def test_refill_changes_contents_at_the_same_address(self):
        src = AddressSource.for_static(128, 4)
        table = torch.tensor([[0] * 4, [40, 41, 42, 43]])
        ids = torch.tensor([[10]])
        rows = PhysicalRows(ids, page_size=4)
        status = torch.zeros((1, 8), dtype=torch.int64)
        read = PreparedRead(rows, src.bounds, status)

        def validate():
            return check_reference(src, read.rows, table, 1, 0, 0, 4)

        status[0, 3] = validate()
        self.assertEqual(status[0, 3].item(), COMPLETE)
        ids.fill_(11)
        # The previous result still says COMPLETE. A new use must revalidate.
        self.assertEqual(read.rows.flat().tolist(), [11])
        self.assertEqual(read.lanes[0, 3].item(), COMPLETE)
        self.assertEqual(validate(), AddressError.PROJECTION)

    def test_draft_selection_keeps_its_producer(self):
        rows = PhysicalRows(torch.tensor([[8, 9, 10, 11]]))
        read = PreparedRead(rows, SlotBounds(32), torch.zeros(1, 8, dtype=torch.int64))
        draft = DraftProjection(read, sink=1, recent=2, step=0)
        binding = ReadBinding.packed(
            torch.tensor([8, 10, 11]), torch.tensor([0, 3]), draft=draft
        )
        self.assertIs(binding.draft.producer, read)
        self.assertEqual(binding.rows.ids.tolist(), [8, 10, 11])
        with self.assertRaisesRegex(ValueError, "packed"):
            ReadBinding(rows, draft=draft)
        with self.assertRaisesRegex(ValueError, "producer"):
            DraftProjection(None, sink=1, recent=2, step=0)
        with self.assertRaisesRegex(ValueError, "selection"):
            DraftProjection(read, sink=1, recent=0, step=0)


if __name__ == "__main__":
    unittest.main()
