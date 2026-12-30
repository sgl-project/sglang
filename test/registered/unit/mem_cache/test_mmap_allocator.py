from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=17, suite="base-a-test-cpu")

import sys

sys.modules["libtpu"] = None
import ctypes
import ctypes.util
import mmap
import unittest
import unittest.mock

import torch

from sglang.srt.environ import envs
from sglang.srt.mem_cache.storage.mmap import mmap_allocator
from sglang.srt.mem_cache.storage.mmap.mmap_allocator import (
    _mmap_prefaulted,
)
from sglang.test.test_utils import CustomTestCase


class TestScopedPrefault(CustomTestCase):
    def test_explicit_zero_overrides_pool_default_and_scope_unwinds(self):
        size = 2 * mmap.PAGESIZE
        threads = envs.SGLANG_HICACHE_HOST_PARALLEL_ALLOC_THREADS

        def first_byte(n=size):
            return mmap_allocator.alloc_mmap((n,), torch.uint8)[0].item()

        with (
            threads.override(""),
            envs.SGLANG_HUGEPAGE_MODE.override("off"),
            unittest.mock.patch.object(mmap_allocator, "HUGEPAGE_BYTES_1GB", size),
            unittest.mock.patch.object(
                mmap_allocator,
                "_mmap_private_parallel_prefaulted",
                side_effect=lambda n, workers: bytearray([workers]) * n,
            ),
        ):
            with mmap_allocator.default_prefault_threads(2):
                self.assertEqual(first_byte(), 2)
                self.assertEqual(first_byte(mmap.PAGESIZE), 0)
                with threads.override(0):
                    self.assertEqual(first_byte(), 0)
                with threads.override(3):
                    self.assertEqual(first_byte(), 3)
                self.assertEqual(first_byte(), 2)
            self.assertEqual(first_byte(), 0)


class TestMmapAllocator(unittest.TestCase):
    def _assert_resident(self, mm, alloc_bytes):
        # mincore() reports per-page residency, so the invariant is checked
        # rather than inferred from the flags that were passed.
        addr = ctypes.addressof(ctypes.c_char.from_buffer(mm))
        npages = alloc_bytes // mmap.PAGESIZE
        vec = (ctypes.c_ubyte * npages)()
        libc = ctypes.CDLL(ctypes.util.find_library("c"), use_errno=True)
        if libc.mincore(ctypes.c_void_p(addr), ctypes.c_size_t(alloc_bytes), vec) != 0:
            self.skipTest("mincore unavailable")
        self.assertTrue(all(v & 1 for v in vec), "mapping was not fully pre-faulted")

    def test_mmap_prefaulted_leaves_no_lazy_page(self):
        """Both populate paths must return a mapping with every page resident.

        cudaHostRegister pins these buffers, so a page still unfaulted at
        registration lets the device read memory that is not backed yet.
        """
        alloc_bytes = 64 * mmap.PAGESIZE
        flags = mmap.MAP_SHARED | mmap.MAP_ANONYMOUS

        with self.subTest(path="madvise"):
            mm = _mmap_prefaulted(-1, alloc_bytes, flags)
            try:
                self._assert_resident(mm, alloc_bytes)
            finally:
                mm.close()

        # MAP_POPULATE is unreachable on a 5.14+ kernel, so CI never runs it;
        # force the branch or it ships untested.
        with (
            self.subTest(path="map_populate"),
            unittest.mock.patch(
                "sglang.srt.mem_cache.storage.mmap.mmap_allocator._has_madv_populate_write",
                return_value=False,
            ),
        ):
            mm = _mmap_prefaulted(-1, alloc_bytes, flags)
            try:
                self._assert_resident(mm, alloc_bytes)
            finally:
                mm.close()


if __name__ == "__main__":
    unittest.main()
