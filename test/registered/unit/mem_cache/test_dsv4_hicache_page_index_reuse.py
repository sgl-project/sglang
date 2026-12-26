"""GPU unit tests for per-transfer physical page index reuse in DeepSeekV4PagedHostPool."""

from __future__ import annotations

import unittest

import torch

from sglang.srt.mem_cache.l2_transfer import L2Transfer, L2TransferEngine
from sglang.srt.mem_cache.memory_pool_host import DeepSeekV4PagedHostPool
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=20, stage="base-b", runner_config="1-gpu-small")


class _CountingDeepSeekV4PagedHostPool(DeepSeekV4PagedHostPool):
    """Real DeepSeekV4PagedHostPool subclass that counts _to_page_indices calls."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.to_page_calls = 0

    def _to_page_indices(self, indices: torch.Tensor) -> torch.Tensor:
        self.to_page_calls += 1
        return super()._to_page_indices(indices)


def _page_tokens(pages: list[int], page_size: int, device: str = "cpu") -> torch.Tensor:
    offs = torch.arange(page_size, dtype=torch.int64, device=device)
    p = torch.tensor(pages, dtype=torch.int64, device=device)
    return (p[:, None] * page_size + offs[None, :]).reshape(-1)


_KEEP_ALIVE_POOLS = []


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class TestDSV4HiCachePageIndexReuse(unittest.TestCase):
    def _make_pool(
        self,
        *,
        num_layers: int = 6,
        num_pages: int = 16,
        page_size: int = 64,
        item_bytes: int = 4096,
        layout: str = "page_first_direct",
        page_aligned_only: bool = True,
    ):
        dev_bufs = [
            torch.zeros((num_pages, item_bytes), dtype=torch.uint8, device="cuda")
            for _ in range(num_layers)
        ]
        pool = _CountingDeepSeekV4PagedHostPool(
            pool_name="test_dsv4_pool",
            device_buffers=dev_bufs,
            item_bytes=item_bytes,
            num_host_pages=num_pages,
            slot_page_size=page_size,
            layout=layout,
            allocator_type="pinned",
            page_aligned_only=page_aligned_only,
        )
        # Fill distinct non-zero payload per (page, layer)
        if layout == "layer_first":
            for layer_id in range(num_layers):
                for p in range(num_pages):
                    pool.kv_buffer[layer_id][p].fill_((layer_id * 17 + p * 3 + 1) % 251)
        else:
            for p in range(num_pages):
                for layer_id in range(num_layers):
                    pool.kv_buffer[p, layer_id].fill_((layer_id * 17 + p * 3 + 1) % 251)
        _KEEP_ALIVE_POOLS.append(pool)
        return pool, dev_bufs

    def test_direct_reuses_page_indices_and_copies_exact_bytes(self):
        for layout in ("page_first_direct", "layer_first"):
            with self.subTest(layout=layout):
                num_layers, page_size = 8, 64
                pool, dev_bufs = self._make_pool(
                    num_layers=num_layers, page_size=page_size, layout=layout
                )
                engine = L2TransferEngine("direct")
                h_idx = _page_tokens([3, 1, 7], page_size)
                d_idx = _page_tokens([5, 0, 12], page_size)

                t = L2Transfer(pool, None, h_idx, d_idx)
                engine.submit_host_to_device([t], transfer_layer_id_max=num_layers)
                torch.cuda.synchronize()

                # Exactly 2 calls total (1 host + 1 device), NOT 2 * num_layers.
                self.assertEqual(pool.to_page_calls, 2)
                for layer_id in range(num_layers):
                    for hp, dp in ((3, 5), (1, 0), (7, 12)):
                        expected = (layer_id * 17 + hp * 3 + 1) % 251
                        self.assertTrue(torch.all(dev_bufs[layer_id][dp] == expected))

    def test_consecutive_reloads_concurrent_same_pool_and_distinct_pools(self):
        num_layers, page_size = 6, 64
        pool_a, dev_a = self._make_pool(num_layers=num_layers, page_size=page_size)
        pool_b, dev_b = self._make_pool(num_layers=num_layers, page_size=page_size)
        engine = L2TransferEngine("direct")

        # 1) Two concurrent transfers on the same pool + one on a distinct pool
        t1 = L2Transfer(
            pool_a,
            None,
            _page_tokens([0, 2], page_size),
            _page_tokens([4, 6], page_size),
        )
        t2 = L2Transfer(
            pool_a,
            None,
            _page_tokens([1, 5], page_size),
            _page_tokens([8, 9], page_size),
        )
        t3 = L2Transfer(
            pool_b, None, _page_tokens([3], page_size), _page_tokens([10], page_size)
        )
        engine.submit_host_to_device([t1, t2, t3], transfer_layer_id_max=num_layers)
        torch.cuda.synchronize()

        self.assertEqual(pool_a.to_page_calls, 4)  # 2 transfers * 2 index tensors
        self.assertEqual(pool_b.to_page_calls, 2)
        for layer_id in range(num_layers):
            for hp, dp in ((0, 4), (2, 6), (1, 8), (5, 9)):
                self.assertTrue(
                    torch.all(dev_a[layer_id][dp] == (layer_id * 17 + hp * 3 + 1) % 251)
                )
            self.assertTrue(
                torch.all(dev_b[layer_id][10] == (layer_id * 17 + 3 * 3 + 1) % 251)
            )

        # 2) Consecutive reload with dynamic virtual-to-physical translation changing between runs
        offset = 0
        t_dyn = L2Transfer(
            pool_a,
            None,
            _page_tokens([6], page_size),
            _page_tokens([0], page_size),
            device_translate=lambda idx: idx + offset,
        )
        engine.submit_host_to_device([t_dyn], transfer_layer_id_max=num_layers)
        torch.cuda.synchronize()
        for layer_id in range(num_layers):
            self.assertTrue(
                torch.all(dev_a[layer_id][0] == (layer_id * 17 + 6 * 3 + 1) % 251)
            )

        offset = 2 * page_size  # virtual page 0 now maps to physical page 2
        engine.submit_host_to_device([t_dyn], transfer_layer_id_max=num_layers)
        torch.cuda.synchronize()
        for layer_id in range(num_layers):
            self.assertTrue(
                torch.all(dev_a[layer_id][2] == (layer_id * 17 + 6 * 3 + 1) % 251)
            )
        self.assertEqual(pool_a.to_page_calls, 8)

    def test_unaligned_indices_fallback_and_error(self):
        num_layers, page_size = 4, 64
        pool, _ = self._make_pool(
            num_layers=num_layers, page_size=page_size, page_aligned_only=True
        )
        engine = L2TransferEngine("direct")
        unaligned = torch.arange(10, dtype=torch.int64)
        t = L2Transfer(pool, None, unaligned, unaligned)
        with self.assertRaises(ValueError):
            engine.submit_host_to_device([t], transfer_layer_id_max=num_layers)
        self.assertEqual(pool.to_page_calls, 0)


if __name__ == "__main__":
    unittest.main()
