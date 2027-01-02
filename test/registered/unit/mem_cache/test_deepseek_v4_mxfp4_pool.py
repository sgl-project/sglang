"""Row368 allocation contracts of the native MXFP4 pool."""

import unittest

import torch

from sglang.srt.mem_cache.deepseek_v4_mxfp4_pool import (
    DSV41MXFP4PoolConfig,
    DSV41MXFP4RowPool,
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

    def test_owner_layers_must_be_distinct(self):
        config = DSV41MXFP4PoolConfig(8, 4, 8)
        for owners in ([], [1, 1], [-1]):
            with self.subTest(owners=owners), self.assertRaises(ValueError):
                DSV41MXFP4RowPool(config, owner_layers=owners, device="cpu")
        with self.assertRaises(ValueError):
            DSV41MXFP4PoolConfig(8, 3, 8)


if __name__ == "__main__":
    unittest.main()
