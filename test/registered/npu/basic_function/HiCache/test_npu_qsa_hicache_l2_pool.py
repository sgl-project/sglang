"""Round-trip compressed QSA pages through Ascend HiCache."""

import unittest

import torch

from sglang.srt.mem_cache.device_pool_info import IndexKeyBufferInfo, IndexKeyLayout
from sglang.srt.mem_cache.pool_host.qsa import QSAIndexerPoolHost
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=10, suite="extra-b-test-1-npu-a3")


class TestQSAIndexerPoolHost(unittest.TestCase):
    def test_compressed_page_round_trip(self):
        for layout in ("page_first_direct", "page_first", "layer_first"):
            with self.subTest(layout=layout):
                self._round_trip(layout)

    def _round_trip(self, layout):
        page_size, ratio = 64, 4
        rows = page_size // ratio
        original = torch.randn(2, 4, rows, 1, 128, dtype=torch.bfloat16)
        keys = original.to("npu")
        info = IndexKeyBufferInfo(
            page_size=page_size,
            buffers=tuple(keys.flatten(1, 2).unbind()),
            compress_ratio=ratio,
            key_layout=IndexKeyLayout.KEY_ROWS,
        )
        pool = QSAIndexerPoolHost(info, num_host_pages=4, layout=layout)
        self.addCleanup(pool.destroy)

        def slots(*pages):
            return torch.cat(
                [torch.arange(page_size) + p * page_size for p in pages]
            ).to("npu")

        # Full-KV slots address compressed pages. Reverse the destination order
        # and leave holes so a contiguous copy cannot pass the test.
        host = slots(2, 0)
        pool.backup_from_device_all_layer(None, host, slots(3, 1), "kernel_ascend")
        torch.npu.synchronize()
        for host_page, src_page in ((2, 3), (0, 1)):
            self.assertTrue(
                torch.equal(
                    pool.get_data_page(host_page * page_size),
                    original[:, src_page].contiguous().view(torch.uint8).flatten(),
                )
            )
        keys.zero_()
        load = pool.make_host_to_device_layer_loader()
        dest = slots(1, 3)
        for layer in range(len(keys)):
            load(None, host, dest, layer, "kernel_ascend")
        expected = torch.zeros_like(original)
        expected[:, 1] = original[:, 3]
        expected[:, 3] = original[:, 1]
        self.assertTrue(torch.equal(keys.cpu(), expected))

        with self.assertRaisesRegex(ValueError, "page-aligned"):
            pool.backup_from_device_all_layer(
                None, host[:rows], dest[:rows], "kernel_ascend"
            )


if __name__ == "__main__":
    unittest.main()
