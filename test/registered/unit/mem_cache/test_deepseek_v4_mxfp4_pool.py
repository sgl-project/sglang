"""Row368 allocation contracts and the page rows HiCache mirrors."""

import unittest

import torch

from sglang.srt.mem_cache.deepseek_v4_mxfp4_pool import (
    DeepSeekV41MXFP4KVPool,
    DSV41MXFP4PoolConfig,
    DSV41MXFP4RowPool,
)
from sglang.srt.mem_cache.hybrid_cache.hybrid_pool_assembler import (
    _dsv4_region_page_aligned_only,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestDSV41MXFP4Pool(CustomTestCase):
    def test_global_dummy_page_and_row_views_share_the_same_bytes(self):
        """Smaller physical pages must cover the entire logical dummy page."""
        pool = DSV41MXFP4RowPool(
            DSV41MXFP4PoolConfig(size=13, page_size=8, global_page_size=32),
            owner_layers=[2, 8],
            device="cpu",
        )
        # Highest allocator slot is 44, so six 8-row pages are required.
        self.assertEqual(pool.num_rows, 48)
        self.assertEqual(pool.allocation_bytes, 2 * 48 * 368)
        pages = pool.page_buffer(2)
        view = pool.views(2)
        pages[5, 4, 0] = 0xA7
        self.assertEqual(view.nope.payload[44, 0].item(), 0xA7)
        view.nope.scales[44, 13] = 127
        self.assertEqual(pages[5, 4, 237].item(), 127)
        view.rope[44, 0] = -0.0
        self.assertTrue(
            torch.equal(pages[5, 4, 240:242], torch.tensor([0, 128], dtype=torch.uint8))
        )
        self.assertTrue(
            torch.equal(pages[5, 4, 238:240], torch.zeros(2, dtype=torch.uint8))
        )
        self.assertEqual(view.rope.data_ptr() % 16, 0)
        self.assertEqual(pool.views(8).raw.count_nonzero().item(), 0)

    def test_hicache_page_rows_carry_payload_scales_and_rope_together(self):
        """A host page row is the device page's 368-byte rows, copied whole."""
        pool = DSV41MXFP4RowPool(
            DSV41MXFP4PoolConfig(size=16, page_size=8, global_page_size=8),
            owner_layers=[0],
            device="cpu",
        )
        page_rows = pool.page_buffer(0).view(pool.num_pages, 8 * 368)
        view = pool.views(0)
        view.nope.payload[9, 3] = 0x5C
        view.nope.scales[9, 2] = 130
        view.rope[9, 1] = 1.5
        host = page_rows[1].clone()
        page_rows[1].zero_()
        page_rows[2].copy_(host)
        self.assertEqual(view.nope.payload[17, 3].item(), 0x5C)
        self.assertEqual(view.nope.scales[17, 2].item(), 130)
        self.assertEqual(view.rope[17, 1].item(), 1.5)
        # Token-granular host copies hardcode the FP8 row split: whole pages only.
        native = object.__new__(DeepSeekV41MXFP4KVPool)
        native.kv_buffer = [page_rows]
        native.page_size = 8
        info = native.paged_buffer_info()
        self.assertEqual(info.page_bytes, 8 * 368)
        self.assertTrue(_dsv4_region_page_aligned_only(info))

    def test_owner_layers_must_be_distinct(self):
        config = DSV41MXFP4PoolConfig(8, 4, 8)
        for owners in ([], [1, 1], [-1]):
            with self.subTest(owners=owners), self.assertRaises(ValueError):
                DSV41MXFP4RowPool(config, owner_layers=owners, device="cpu")
        with self.assertRaises(ValueError):
            DSV41MXFP4PoolConfig(8, 3, 8)


if __name__ == "__main__":
    unittest.main()
