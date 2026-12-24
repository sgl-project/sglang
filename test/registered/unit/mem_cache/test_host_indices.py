"""Host-side KV index allocation and bookkeeping: CPU paged allocators avoid
Triton kernels even on Triton-capable platforms, and host request tables batch
prefix/extend writes through ``ReqToTokenPool.write``.
"""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.mem_cache.allocation import write_cache_indices
from sglang.srt.mem_cache.allocator import paged as paged_mod
from sglang.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _FakeKVCache:
    def __init__(self, size: int, page_size: int):
        self.size = size
        self.page_size = page_size
        self.device = "cpu"


class TestCPUAllocatorAndHostTableWrites(CustomTestCase):
    def test_cpu_paged_allocator_disables_triton_and_fused_write(self) -> None:
        """A CPU paged allocator disables Triton and fused decode writes even
        when the active platform advertises Triton support."""
        fake_platform = SimpleNamespace(
            capabilities=SimpleNamespace(supports_triton=True)
        )
        with mock.patch.object(paged_mod, "current_platform", fake_platform):
            alloc = PagedTokenToKVPoolAllocator(
                size=32,
                page_size=4,
                dtype=torch.bfloat16,
                device="cpu",
                kvcache=_FakeKVCache(32, 4),
                need_sort=False,
            )
        self.assertFalse(alloc.use_triton_kernels)
        self.assertFalse(alloc.supports_fused_decode_write)

        initial = alloc.available_size()
        prefix = torch.tensor([0], dtype=torch.int64)
        seq = torch.tensor([3], dtype=torch.int64)
        ext = alloc.alloc_extend(prefix, prefix, seq, seq, torch.tensor([-1]), 3)
        self.assertIsNotNone(ext)
        self.assertEqual(ext.device.type, "cpu")
        self.assertEqual(len(ext), 3)

        table = torch.zeros((2, 16), dtype=torch.int32)
        with self.assertRaises(ValueError):
            alloc.alloc_decode(
                torch.tensor([4]),
                torch.tensor([4]),
                ext[-1:],
                req_to_token_write=(table, torch.tensor([1])),
            )

        dec1 = alloc.alloc_decode(torch.tensor([4]), torch.tensor([4]), ext[-1:])
        dec2 = alloc.alloc_decode(torch.tensor([5]), torch.tensor([5]), dec1)
        self.assertIsNotNone(dec1)
        self.assertIsNotNone(dec2)
        self.assertEqual(dec2.device.type, "cpu")
        alloc.free(torch.cat([ext, dec1, dec2]))
        self.assertEqual(alloc.available_size(), initial)

    def test_write_cache_indices_batches_cpu_table_and_preserves_held_prefix(
        self,
    ) -> None:
        """On a CPU request table, ``write_cache_indices`` publishes fresh
        prefixes and new slots in one batched ``write`` while leaving held
        in-place prefixes untouched."""
        pool = ReqToTokenPool(
            size=4,
            row_width=16,
            device="cpu",
            enable_memory_saver=False,
        )
        # Seed row 1 with a held prefix sentinel that must not be overwritten.
        pool.req_to_token[1, :3] = torch.tensor([71, 72, 73], dtype=torch.int32)
        writes = []
        orig_write = pool.write

        def record_write(indices, values):
            writes.append((indices, values.clone()))
            orig_write(indices, values)

        pool.write = record_write
        req_rows = torch.tensor([1, 2], dtype=torch.int64)
        prefix_lens = torch.tensor([3, 2], dtype=torch.int64)
        extend_lens = torch.tensor([2, 3], dtype=torch.int64)
        seq_lens = prefix_lens + extend_lens
        out_cache_loc = torch.tensor([11, 12, 21, 22, 23], dtype=torch.int64)
        prefix_tensors = [
            torch.tensor([99, 98, 97], dtype=torch.int32),
            torch.tensor([31, 32], dtype=torch.int64),
        ]

        write_cache_indices(
            out_cache_loc=out_cache_loc,
            req_pool_indices_tensor=req_rows,
            req_pool_indices_cpu=req_rows,
            prefix_lens_tensor=prefix_lens,
            prefix_lens_cpu=prefix_lens,
            seq_lens_tensor=seq_lens,
            seq_lens_cpu=seq_lens,
            extend_lens_tensor=extend_lens,
            extend_lens_cpu=extend_lens,
            prefix_tensors=prefix_tensors,
            req_to_token_pool=pool,
            prefix_in_place=[True, False],
        )

        self.assertEqual(len(writes), 1)
        self.assertEqual(pool.req_to_token[1, :5].tolist(), [71, 72, 73, 11, 12])
        self.assertEqual(pool.req_to_token[2, :5].tolist(), [31, 32, 21, 22, 23])


if __name__ == "__main__":
    unittest.main()
