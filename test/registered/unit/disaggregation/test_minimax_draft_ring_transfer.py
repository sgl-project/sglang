"""CPU-only checks for PP4's last-stage DSpark handoff to both TP4 replicas."""

import importlib.util
import unittest
from pathlib import Path

_source = Path(__file__).resolve().parents[4] / (
    "python/sglang/srt/disaggregation/common/minimax_draft_ring.py"
)
_spec = importlib.util.spec_from_file_location("minimax_draft_ring", _source)
ring = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ring)


def _rows(slot):
    start = 128 + slot * 4224
    return list(range(start, start + 4224))


def _layout():
    return dict(
        src_heads=16,
        dst_rank=0,
        dst_tp=4,
        src_item_lens=[2048] * 10,
        dst_item_lens=[512] * 10,
        dst_ptrs=[0x10000 + i * 0x1000000 for i in range(10)],
    )


class TestMiniMaxRingTransfer(unittest.TestCase):
    def test_slot_translation_survives_wrap(self):
        src = ring.ring_pages(_rows(7))
        dst = ring.ring_pages(_rows(91))
        self.assertEqual(list(src), list(range(232, 265)))
        self.assertEqual(list(dst), list(range(3004, 3037)))
        self.assertEqual(ring.ring_pages(_rows(0))[0], 1)
        # Independent request-slot IDs preserve a position's physical offset.
        for pos in [0, 127, 128, 4095, 4096, 4223, 4224, 1048575]:
            src_page = src[(pos // 128) % 33]
            dst_page = dst[(pos // 128) % 33]
            self.assertEqual(dst_page - src_page, (91 - 7) * 33)

    def test_swapped_rows_and_overrun_fail_closed(self):
        rows = _rows(1)
        swapped = rows.copy()
        swapped[42], swapped[43] = swapped[43], swapped[42]
        for bad in (swapped, rows[:-1], rows + [0], list(range(4224)), rows[128:] + rows[:128]):
            with self.assertRaises(ValueError):
                ring.ring_pages(bad)

    def test_decode_replica_ranks_are_local(self):
        for replica in range(2):
            all_heads = []
            for rank in range(4):
                layout = _layout()
                layout["dst_rank"] = 4 * replica + rank
                start, count = ring.ring_head_slice(**layout)
                self.assertEqual((start, count), (4 * rank, 4))
                all_heads.extend(range(start, start + count))
            self.assertEqual(all_heads, list(range(16)))

    def test_mismatched_registration_rejected_before_copy(self):
        for key, value in [
            ("dst_tp", 2),
            ("src_heads", 15),
            ("dst_rank", -1),
            ("src_item_lens", [2048] * 9),
            ("dst_item_lens", [512] * 9 + [256]),
            ("dst_ptrs", [4096] * 9 + [0]),
        ]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                ring.ring_head_slice(**{**_layout(), key: value})


if __name__ == "__main__":
    unittest.main()
