"""Validate native IPC JIT, allocation ranges and interior-pointer offsets on PPU."""

import unittest

import torch

from sglang.kernels.ops.communication.all_reduce import IPCManager
from sglang.srt.utils.device import is_sail
from sglang.test.ci.ci_register import register_ppu_ci
from sglang.test.test_utils import CustomTestCase

register_ppu_ci(est_time=60, suite="extra-test-1-gpu-ppu")


@unittest.skipUnless(is_sail() and torch.cuda.is_available(), "requires a PPU device")
class TestSailCudaIPC(CustomTestCase):
    def test_native_ipc_exports_interior_pointers_and_clears_range_cache(self):
        # Export cudaMalloc allocations even if the process uses VMM segments.
        pool = torch.cuda.MemPool()
        with torch.cuda.use_mem_pool(pool):
            storage = torch.empty(4096, dtype=torch.bfloat16, device="cuda")
            other = torch.empty(2048, dtype=torch.bfloat16, device="cuda")
        views = (storage, storage[17:], storage[511:])
        ptrs = [view.data_ptr() for view in views] + [other.data_ptr()]
        manager = IPCManager()
        self.addCleanup(manager.destroy)
        for _ in range(2):
            handles = manager.batch_get_handles(ptrs)
            self.assertEqual(len(handles), len(ptrs))
            self.assertEqual(tuple(handles[0][0]), tuple(handles[1][0]))
            self.assertEqual(tuple(handles[0][0]), tuple(handles[2][0]))
            base_offset = handles[0][1]
            for view, (_, offset) in zip(views, handles):
                self.assertEqual(
                    offset - base_offset, view.data_ptr() - storage.data_ptr()
                )
            # The local handle cache must return the exact original addresses.
            self.assertEqual(list(manager.batch_open_handles(handles)), ptrs)
        torch.cuda.synchronize()


if __name__ == "__main__":
    unittest.main()
