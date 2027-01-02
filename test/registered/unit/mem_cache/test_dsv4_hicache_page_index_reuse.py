from __future__ import annotations

import unittest

import torch

from sglang.srt.mem_cache.l2_transfer import L2Transfer, L2TransferEngine
from sglang.srt.mem_cache.memory_pool_host import DeepSeekV4PagedHostPool
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=20, stage="base-b", runner_config="1-gpu-small")


class _CountingDeepSeekV4PagedHostPool(DeepSeekV4PagedHostPool):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.to_page_calls = 0

    def _to_page_indices(self, indices: torch.Tensor) -> torch.Tensor:
        self.to_page_calls += 1
        return super()._to_page_indices(indices)


_PAGE_SIZE = 64


def _page_tokens(pages):
    offsets = torch.arange(_PAGE_SIZE)
    return (torch.tensor(pages)[:, None] * _PAGE_SIZE + offsets).flatten()


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class TestDSV4HiCachePageIndexReuse(CustomTestCase):
    def _make_pool(self, num_layers=6, layout="page_first_direct"):
        num_pages, item_bytes = 16, 4096
        buffers = [
            torch.zeros((num_pages, item_bytes), dtype=torch.uint8, device="cuda")
            for _ in range(num_layers)
        ]
        pool = _CountingDeepSeekV4PagedHostPool(
            pool_name="test_dsv4_pool",
            device_buffers=buffers,
            item_bytes=item_bytes,
            num_host_pages=num_pages,
            slot_page_size=_PAGE_SIZE,
            layout=layout,
            allocator_type="pinned",
            page_aligned_only=True,
        )
        self.addCleanup(pool.destroy)
        for layer in range(num_layers):
            for page in range(num_pages):
                dst = (
                    pool.kv_buffer[layer][page]
                    if layout == "layer_first"
                    else pool.kv_buffer[page, layer]
                )
                dst.fill_(layer * num_pages + page + 1)
        return pool, buffers

    def _assert_pages(self, buffers, pairs):
        for layer, buf in enumerate(buffers):
            for host, device in pairs:
                expected = layer * buf.size(0) + host + 1
                self.assertTrue((buf[device] == expected).all(), (layer, host, device))

    def test_direct_reuses_page_indices_and_copies_exact_bytes(self):
        for layout in ("page_first_direct", "layer_first"):
            with self.subTest(layout=layout):
                pool, buffers = self._make_pool(num_layers=8, layout=layout)
                pairs = [(3, 5), (1, 0), (7, 12)]
                host, device = zip(*pairs)
                transfer = L2Transfer(
                    pool, None, _page_tokens(host), _page_tokens(device)
                )
                L2TransferEngine("direct").submit_host_to_device(
                    [transfer], transfer_layer_id_max=len(buffers)
                )
                torch.cuda.synchronize()
                # Convert each index tensor once, independent of the layer count.
                self.assertEqual(pool.to_page_calls, 2)
                self._assert_pages(buffers, pairs)

    def test_transfers_and_remapped_device_pages(self):
        pool_a, dev_a = self._make_pool()
        pool_b, dev_b = self._make_pool()
        engine = L2TransferEngine("direct")
        transfers = [
            L2Transfer(pool_a, None, _page_tokens([0, 2]), _page_tokens([4, 6])),
            L2Transfer(pool_a, None, _page_tokens([1, 5]), _page_tokens([8, 9])),
            L2Transfer(pool_b, None, _page_tokens([3]), _page_tokens([10])),
        ]
        engine.submit_host_to_device(transfers, transfer_layer_id_max=len(dev_a))
        torch.cuda.synchronize()
        self.assertEqual(pool_a.to_page_calls, 4)
        self.assertEqual(pool_b.to_page_calls, 2)
        self._assert_pages(dev_a, [(0, 4), (2, 6), (1, 8), (5, 9)])
        self._assert_pages(dev_b, [(3, 10)])

        # Reuse one transfer but change the virtual-to-physical mapping.
        offset = 0
        transfer = L2Transfer(
            pool_a,
            None,
            _page_tokens([6]),
            _page_tokens([0]),
            device_translate=lambda idx: idx + offset,
        )
        for page in (0, 2):
            offset = page * _PAGE_SIZE
            engine.submit_host_to_device([transfer], transfer_layer_id_max=len(dev_a))
            torch.cuda.synchronize()
            self._assert_pages(dev_a, [(6, page)])
        self.assertEqual(pool_a.to_page_calls, 8)

    def test_unaligned_indices_are_rejected(self):
        pool, buffers = self._make_pool(num_layers=4)
        engine = L2TransferEngine("direct")
        unaligned = torch.arange(10, dtype=torch.int64)
        t = L2Transfer(pool, None, unaligned, unaligned)
        with self.assertRaises(ValueError):
            engine.submit_host_to_device([t], transfer_layer_id_max=len(buffers))
        self.assertEqual(pool.to_page_calls, 0)


if __name__ == "__main__":
    unittest.main()
