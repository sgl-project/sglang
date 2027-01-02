import unittest

from sglang.srt.layers.attention.minimax_sparse_ops import msa_work_list as wl
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

CTAS = 152  # SMs of a B300
QUERY_LEN = 8
KV_HEADS = 4


def _works(work_list, query_len=QUERY_LEN, kv_heads=KV_HEADS):
    """(cta, item) of every work of a list, in CTA order."""
    out = []
    for cta, packed in enumerate(work_list.work_range):
        for work in range(packed & 0xFFFFFFFF, packed >> 32):
            info = work_list.work_info[work]
            query, head, request = info >> 32, (info >> 16) & 0xFFFF, info & 0xFFFF
            out.append((cta, (request * query_len + query) * kv_heads + head))
    return out


class TestMiniMaxMsaWorkList(CustomTestCase):
    def test_every_item_is_listed_once_and_whole(self):
        for ctas in (1, 7, 132, CTAS, 160):
            for requests in (1, 3, 12, 17, 18, 19, 23, 48):
                work_list = wl.build_work_list(requests, QUERY_LEN, KV_HEADS, ctas)
                num_items = requests * QUERY_LEN * KV_HEADS
                self.assertEqual(work_list.num_items, num_items)
                self.assertEqual(len(work_list.work_range), ctas)
                # The work ranges tile the work arrays in CTA order.
                position = 0
                for packed in work_list.work_range:
                    self.assertEqual(packed & 0xFFFFFFFF, position)
                    position = packed >> 32
                self.assertEqual(position, num_items)
                works = _works(work_list)
                self.assertEqual(sorted(i for _, i in works), list(range(num_items)))
                for cta, item in works:
                    self.assertEqual(item % ctas, cta)
                self.assertEqual(work_list.kv_begin, [0] * num_items)
                self.assertEqual(work_list.kv_end, [wl.TILES_PER_ITEM] * num_items)
                # One segment per item: stored directly, never merged.
                self.assertEqual(work_list.split_idx, [0] * num_items)
                self.assertEqual(work_list.split_count, [1] * num_items)
                per_cta = [(p >> 32) - (p & 0xFFFFFFFF) for p in work_list.work_range]
                self.assertLessEqual(max(per_cta) - min(per_cta), 1)

    def test_work_info_layout(self):
        """(query << 32) | (head << 16) | request, items ordered request, query, head."""
        work_list = wl.build_work_list(3, 2, 4, 5)
        seen = {}
        for cta, item in _works(work_list, 2, 4):
            seen[item] = cta
        self.assertEqual(len(seen), 24)
        first = work_list.work_info[0]
        self.assertEqual(first, 0)
        # Item 23 is request 2, query 1, head 3; it is CTA 3's last work.
        end = (work_list.work_range[3] >> 32) - 1
        self.assertEqual(work_list.work_info[end], (1 << 32) | (3 << 16) | 2)

    def test_only_direct_grid_plans_are_replaced(self):
        def select(requests):
            return wl.select_work_list(requests, QUERY_LEN, KV_HEADS, CTAS)

        # 16 requests: 512 items = 3 waves + 56, which the package cuts in two.
        self.assertEqual(wl.package_launch(512, CTAS), "stream_k")
        self.assertIsNone(select(16))
        self.assertIsNone(select(20))
        # 17 and 18 requests leave 88 and 120 items; 19 are exactly four waves.
        for requests in (12, 13, 14, 17, 18, 19, 22, 23):
            self.assertEqual(wl.package_launch(requests * 32, CTAS), "direct")
            self.assertEqual(select(requests).num_items, requests * 32)
        # Under one wave the package's plan stays, direct (3, 4) or cut (1, 2).
        self.assertEqual(wl.package_launch(96, CTAS), "direct")
        for requests in (1, 2, 3, 4):
            self.assertIsNone(select(requests))
        self.assertIsNotNone(select(8))

    def test_rejects_empty_dimensions(self):
        with self.assertRaises(ValueError):
            wl.build_work_list(0, QUERY_LEN, KV_HEADS, CTAS)


if __name__ == "__main__":
    unittest.main()
