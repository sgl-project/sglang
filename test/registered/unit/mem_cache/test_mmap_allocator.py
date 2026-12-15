from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=9, suite="base-a-test-cpu")

import sys

sys.modules["libtpu"] = None
import ctypes
import ctypes.util
import mmap
import os
import signal
import tempfile
import unittest
import unittest.mock

import torch

from sglang.srt.mem_cache.pool_host.common import ShmHostTensorAllocator
from sglang.srt.mem_cache.storage.mmap import alloc_mmap, alloc_shm
from sglang.srt.mem_cache.storage.mmap.mmap_allocator import (
    _mmap_prefaulted,
    _mmap_private_parallel_prefaulted,
    _numa_bound,
    _numa_node_avail_bytes,
    _preferred_numa_node,
)

_ALLOC = "sglang.srt.mem_cache.storage.mmap.mmap_allocator."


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

    def test_private_parallel_prefaulted_is_resident_and_zeroed(self):
        """Fully resident and zeroed, including a ragged non-THP-aligned tail."""
        alloc_bytes = 9 * 2 * 1024 * 1024 + 3 * mmap.PAGESIZE
        for threads in (1, 4, 64):
            with self.subTest(threads=threads):
                mm = _mmap_private_parallel_prefaulted(alloc_bytes, threads)
                try:
                    self.assertEqual(len(mm), alloc_bytes)
                    self._assert_resident(mm, alloc_bytes)
                    self.assertEqual(mm[:].count(0), alloc_bytes)
                finally:
                    mm.close()

    def test_private_parallel_mapping_is_not_inherited_by_fork(self):
        """MADV_DONTFORK: a forked child touching the buffer must SIGSEGV."""
        alloc_bytes = 4 * mmap.PAGESIZE
        mm = _mmap_private_parallel_prefaulted(alloc_bytes, 2)
        addr = ctypes.addressof(ctypes.c_char.from_buffer(mm))
        try:
            pid = os.fork()
            if pid == 0:  # child: the mapping must not exist here
                ctypes.c_char.from_address(addr).value  # noqa: B018
                os._exit(0)
            _, status = os.waitpid(pid, 0)
            self.assertTrue(os.WIFSIGNALED(status), f"child exited with {status}")
            self.assertEqual(os.WTERMSIG(status), signal.SIGSEGV)
        finally:
            mm.close()

    def test_alloc_mmap_parallel_flag(self):
        from sglang.srt.environ import envs

        dims = (3, 1024 * 1024)
        with envs.SGLANG_HICACHE_HOST_PARALLEL_ALLOC_THREADS.override(4):
            with unittest.mock.patch(
                "sglang.srt.mem_cache.storage.mmap.mmap_allocator._mmap_prefaulted",
                side_effect=AssertionError("shared path must not run"),
            ):
                tensor = alloc_mmap(dims, torch.uint8)
            self.assertEqual(tensor.shape, dims)
            self.assertTrue(bool(tensor.eq(0).all()))
            tensor[2, -1] = 7
            self.assertEqual(int(tensor[2, -1]), 7)

            # A failure on the new path falls back to the shared mapping.
            with unittest.mock.patch(
                "sglang.srt.mem_cache.storage.mmap.mmap_allocator._mmap_private_parallel_prefaulted",
                side_effect=OSError("boom"),
            ):
                tensor = alloc_mmap(dims, torch.uint8)
            self.assertEqual(tensor.shape, dims)

    def test_alloc_mmap_parallel_flag_off_by_default(self):
        """Default off: the shared prefaulted mapping is used unchanged."""
        with unittest.mock.patch(
            "sglang.srt.mem_cache.storage.mmap.mmap_allocator._mmap_private_parallel_prefaulted",
            side_effect=AssertionError("parallel path must not run by default"),
        ):
            tensor = alloc_mmap((2, 1024), torch.uint8)
        self.assertEqual(tensor.shape, (2, 1024))

    def test_alloc_shm_hugepage_warning(self):
        from sglang.srt.environ import envs

        envs.SGLANG_HUGEPAGE_SIZE.override("2MB")
        try:
            # Should succeed by falling back to plain page size mapping
            dims = (2, 2)
            tensor, fd, mm = alloc_shm(dims, torch.float32)
            self.assertEqual(tensor.shape, dims)
            mm.close()
            os.close(fd)
        finally:
            envs.SGLANG_HUGEPAGE_SIZE.override(None)

    def test_numa_node_avail_bytes(self):
        """Free + file pages of the node minus the low watermarks of its own zones only."""
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(f"{d}/node1")
            with open(f"{d}/node1/meminfo", "w") as f:
                f.write(
                    "Node 1 MemTotal:     1000 kB\n"
                    "Node 1 MemFree:       400 kB\n"
                    "Node 1 Active(file):   30 kB\n"
                    "Node 1 Inactive(file): 20 kB\n"
                    "Node 1 Shmem:          99 kB\n"
                )
            with open(f"{d}/zoneinfo", "w") as f:
                f.write(
                    "Node 0, zone   Normal\n  pages free     5\n        min      1\n"
                    "        low      100\n        high     3\n"
                    "Node 1, zone      DMA\n  pages free     5\n        low      2\n"
                    "Node 1, zone   Normal\n  per-node stats\n      nr_inactive_anon 7\n"
                    "  pages free     5\n        min      1\n        low      3\n"
                    "        high     4\n  pagesets\n    cpu: 0\n              count: 9\n"
                    "              high:  378\n"
                )
            self.assertEqual(
                _numa_node_avail_bytes(1, d, f"{d}/zoneinfo"),
                (400 + 30 + 20) * 1024 - 5 * mmap.PAGESIZE,
            )

    def test_numa_bound_binds_only_when_the_node_fits(self):
        """MPOL_BIND to the preferred node with 4 GiB to spare, else stay preferred and warn."""
        from sglang.srt.environ import envs

        libnuma = unittest.mock.MagicMock()
        libnuma.numa_available.return_value = 0
        libnuma.mbind.return_value = 0
        nbytes = 1 << 30
        with (
            envs.SGLANG_HICACHE_HOST_NUMA_BIND.override(True),
            unittest.mock.patch(
                "sglang.srt.utils.numa_utils.get_libnuma", return_value=libnuma
            ),
            unittest.mock.patch(_ALLOC + "_preferred_numa_node", return_value=1),
        ):
            with unittest.mock.patch(
                _ALLOC + "_numa_node_avail_bytes", return_value=nbytes + (4 << 30)
            ):
                with _numa_bound(0x10000, nbytes):
                    pass
            base, size, mode, mask, maxnode, flags = libnuma.mbind.call_args.args
            self.assertEqual(
                (base, size, mode, mask[0], flags), (0x10000, nbytes, 2, 2, 0)
            )

            libnuma.mbind.reset_mock()
            with (
                unittest.mock.patch(
                    _ALLOC + "_numa_node_avail_bytes",
                    return_value=nbytes + (4 << 30) - 1,
                ),
                self.assertLogs(_ALLOC.rstrip("."), level="WARNING"),
            ):
                with _numa_bound(0x10000, nbytes):
                    pass
            libnuma.mbind.assert_not_called()

        with (
            envs.SGLANG_HICACHE_HOST_NUMA_BIND.override(False),
            unittest.mock.patch(
                "sglang.srt.utils.numa_utils.get_libnuma",
                side_effect=AssertionError("off: libnuma must not be asked"),
            ),
        ):
            with _numa_bound(0x10000, nbytes):
                pass

    def test_numa_bound_live_preferred_node_becomes_bind(self):
        """Real syscalls in a child: with node 0 preferred, the populated pool reports bind:0."""
        from sglang.srt.utils.numa_utils import get_libnuma

        libnuma = get_libnuma()
        if libnuma is None or libnuma.numa_available() < 0:
            self.skipTest("libnuma unavailable")
        r, w = os.pipe()
        pid = os.fork()
        if pid == 0:  # child: the mempolicy change stays out of the test process
            verdict = b"0"
            try:
                from sglang.srt.environ import envs

                libnuma.numa_set_preferred(0)
                if _preferred_numa_node(libnuma) != 0:
                    verdict = b"s"
                else:
                    with (
                        envs.SGLANG_HICACHE_HOST_NUMA_BIND.override(True),
                        unittest.mock.patch(_ALLOC + "_NUMA_BIND_MARGIN", 0),
                    ):
                        mm = _mmap_prefaulted(
                            -1, 16 * mmap.PAGESIZE, mmap.MAP_SHARED | mmap.MAP_ANONYMOUS
                        )
                    addr = ctypes.addressof(ctypes.c_char.from_buffer(mm))
                    with open("/proc/self/numa_maps") as f:
                        line = next(x for x in f if int(x.split()[0], 16) == addr)
                    verdict = b"1" if " bind:0 " in line else b"0"
            finally:
                os.write(w, verdict)
                os._exit(0)
        os.close(w)
        os.waitpid(pid, 0)
        verdict = os.read(r, 1)
        os.close(r)
        if verdict == b"s":
            self.skipTest("set_mempolicy not permitted")
        self.assertEqual(verdict, b"1")

    def test_shm_host_tensor_allocator_invalid_device(self):
        allocator = ShmHostTensorAllocator()
        with self.assertRaises(AssertionError) as ctx:
            allocator.allocate((2, 2), torch.float32, device="cuda")
        self.assertIn("only supports CPU allocations", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
