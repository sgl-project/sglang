"""Physical row boundaries for direct, slot-mapped and page-mapped labels."""

import unittest

import torch

from sglang.kernels.ops.kv_canary.consts import UNBOUND_ROW
from sglang.kernels.ops.kv_canary.label_rows import LABEL_BYTES
from sglang.kernels.ops.kv_canary.plan.rows import resolve_rows
from sglang.srt.kv_canary.storage.api import CanaryBand, PoolKind
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


class TestBandRows(CustomTestCase):
    def test_resolve_rows(self):
        missing = UNBOUND_ROW
        # With four tokens per page this entry would wrap to page 1 in int64.
        overflow = (1 << 62) + 1
        cases = [
            ("direct", None, 1, [-1, 0, 1, 9, 10], [missing, missing, 1, 9, missing]),
            ("empty", [], 1, [0, 1], [missing, missing]),
            (
                "window",
                [0, 8, 0, -1, 10, 3],
                1,
                [-1, 1, 2, 3, 4, 5, 6],
                [missing, 8, missing, missing, missing, 3, missing],
            ),
            # The last destination page has rows 8 and 9 only. A sink page
            # must stay unbound even for a nonzero offset within that page.
            (
                "pages",
                [0, 2, 1, overflow],
                4,
                [3, 4, 5, 6, 8, 11, 13, 16],
                [missing, 8, 9, missing, 4, 7, missing, missing],
            ),
        ]
        for name, table, unit, ids, expected in cases:
            with self.subTest(mapping=name):
                mapping = (
                    None if table is None else torch.tensor(table, dtype=torch.int64)
                )
                rows = resolve_rows(
                    torch.tensor(ids, dtype=torch.int32),
                    id_table=mapping,
                    id_table_unit=unit,
                    num_label_rows=10,
                )
                torch.testing.assert_close(
                    rows, torch.tensor(expected, dtype=torch.int64)
                )

    def test_reserved_page_and_window_eviction(self):
        # A raw full id in the padding page must stay invalid even if its
        # entry points to an otherwise usable slot. Slot 6 has been evicted;
        # the trailing -1 sentinel remains in place for direct indexing and
        # still resolves as unbound through resolve_rows.
        table = torch.tensor([4, 5, 6, 7, 4, 3, 0, 7, -1])
        for window in (False, True):
            band = CanaryBand(
                kind=PoolKind.SWA if window else PoolKind.FULL,
                labels=torch.empty(8, LABEL_BYTES, dtype=torch.uint8),
                real_kv_sources=(),
                first_slot=4,
                swa_index_lut=table if window else None,
                kv_token_id_vs_position_offset=0,
            )
            actual = band.resolve_rows(torch.tensor([-1, 0, 3, 4, 5, 6, 7, 8]))
            self.assertEqual(
                actual.tolist(),
                [-2, -2, -2, 4, -2, -2, 7, -2]
                if window
                else [-2, -2, -2, 4, 5, 6, 7, -2],
            )
            if window:
                self.assertEqual(int(band.swa_index_lut[-1].item()), -1)


if __name__ == "__main__":
    unittest.main()
