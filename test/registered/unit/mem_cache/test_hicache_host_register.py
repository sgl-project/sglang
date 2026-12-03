import ctypes
import gc
import os
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.environ import envs
from sglang.srt.mem_cache.memory_pool_host import (
    DeepSeekV4PagedHostPool,
)
from sglang.srt.mem_cache.pool_host import base
from sglang.srt.mem_cache.pool_host import base as host_base
from sglang.srt.mem_cache.pool_host import common as host_common
from sglang.srt.mem_cache.pool_host.common import (
    ALLOC_MEMORY_FUNCS,
    _cuda_host_register,
    _cuda_host_unregister,
    alloc_with_pin_memory_xpu,
)
from sglang.srt.mem_cache.storage.mmap import mmap_allocator
from sglang.srt.runtime_context import get_context
from sglang.srt.utils.common import temp_set_env
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=9, suite="base-a-test-cpu")


class _FakeBuffer:
    def __init__(self, base: int, size: int):
        self._base = base
        self._size = size

    def data_ptr(self) -> int:
        return self._base

    def numel(self) -> int:
        return self._size

    def element_size(self) -> int:
        return 1


class _FakeCudart:
    def __init__(self, fail_on_registration: int | None = None):
        self.registrations = []
        self.unregistrations = []
        self.fail_on_registration = fail_on_registration

    def cudaHostRegister(self, ptr: int, size: int, flags: int) -> int:
        self.registrations.append((ptr, size, flags))
        if len(self.registrations) == self.fail_on_registration:
            return 1
        return 0

    def cudaHostUnregister(self, ptr: int) -> int:
        self.unregistrations.append(ptr)
        return 0

    def cudaGetErrorString(self, rc: int) -> str:
        return "injected error"


class TestHiCacheHostRegister(CustomTestCase):
    def _hip_non_userptr(self):
        return (
            mock.patch.object(host_common, "_is_hip", True),
            mock.patch.dict(os.environ, {"HSA_USERPTR_FOR_PAGED_MEM": "0"}),
        )

    def test_hip_host_malloc_pool_is_exact_size_and_never_unregistered(self):
        """Both selectors must allocate exact-size pools; only the HSA selector guarantees GTT."""
        dims = (3, 5, 7)  # 105 bf16 elements: 210 bytes, not a power of two
        for switch, hsa_val, expect_gtt in (
            (False, "0", True),
            (True, None, False),
        ):
            with self.subTest(switch=switch, hsa_val=hsa_val):
                backing = (ctypes.c_uint8 * 210)()
                allocator = host_common.HostTensorAllocator(
                    allow_hicache_hip_host_malloc=True
                )
                cudart = _FakeCudart()
                with (
                    mock.patch.object(host_common, "_is_hip", True),
                    temp_set_env(HSA_USERPTR_FOR_PAGED_MEM=hsa_val),
                    envs.SGLANG_USE_HIP_HOST_MALLOC_FOR_HICACHE.override(switch),
                    mock.patch.object(
                        host_common,
                        "_hip_host_malloc",
                        return_value=ctypes.addressof(backing),
                    ) as malloc,
                    mock.patch.object(host_common, "_hip_host_free"),
                    mock.patch.object(allocator, "allocate") as allocate,
                    mock.patch.object(torch.cuda, "cudart", return_value=cudart),
                ):
                    self.assertEqual(
                        host_common.hip_host_memory_is_gtt(allocator), expect_gtt
                    )
                    buffer = host_common.alloc_with_host_register(
                        dims=dims,
                        dtype=torch.bfloat16,
                        device="cpu",
                        pin_memory=True,
                        allocator=allocator,
                    )
                    try:
                        malloc.assert_called_once_with(210)
                        allocate.assert_not_called()
                        self.assertEqual(buffer.shape, dims)
                        self.assertEqual(buffer.data_ptr(), ctypes.addressof(backing))
                        _cuda_host_unregister(buffer)
                    finally:
                        del buffer
                        gc.collect()
                self.assertEqual(cudart.registrations, [])
                self.assertEqual(cudart.unregistrations, [])

    def test_unpinned_preflight_keeps_hugetlb_credit_with_hip_switch(self):
        """Unpinned pools use HostTensorAllocator even with the switch on, so preflight keeps hugetlb credit."""
        gib = 1024**3
        allocator = host_common.HostTensorAllocator(allow_hicache_hip_host_malloc=True)
        with (
            get_context().override_server_args(
                model_path="dummy", enable_hierarchical_cache=True
            ),
            mock.patch.object(host_common, "_is_hip", True),
            temp_set_env(HSA_USERPTR_FOR_PAGED_MEM=None),
            envs.SGLANG_USE_HIP_HOST_MALLOC_FOR_HICACHE.override(True),
            envs.SGLANG_HUGEPAGE_SIZE.override("2MB"),
            envs.SGLANG_HUGEPAGE_MODE.override("prefer"),
            mock.patch.object(
                host_base,
                "available_host_memory_bytes",
                return_value=host_base.HICACHE_HOST_MEMORY_RESERVE_BYTES + gib,
            ),
            mock.patch.object(allocator, "free_hugetlb_bytes", return_value=4 * gib),
            mock.patch.object(host_base, "ranks_per_host", return_value=1),
        ):
            unpinned = host_base.host_memory_preflight(
                [2 * gib], allocator, "cpu", pin_memory=False
            )
            pinned = host_base.host_memory_preflight(
                [2 * gib], allocator, "cpu", pin_memory=True
            )
        self.assertLessEqual(unpinned.allocation_bytes, unpinned.available_bytes)
        self.assertGreater(pinned.allocation_bytes, pinned.available_bytes)

        # With hugepages off, unpinned preflight must also skip ROCm's pinned-memory clamp.
        with (
            mock.patch.object(host_base, "is_hip", return_value=True),
            mock.patch.object(host_common, "_is_hip", True),
            envs.SGLANG_HUGEPAGE_SIZE.override(""),
            mock.patch.object(
                host_base,
                "available_host_memory_bytes",
                return_value=host_base.HICACHE_HOST_MEMORY_RESERVE_BYTES + 8 * gib,
            ),
            mock.patch.object(host_base, "ranks_per_host", return_value=1),
            mock.patch(
                "sglang.srt.mem_cache.pool_host.rocm_budget.rocm_pinnable_share_bytes",
                return_value=gib,
            ),
        ):
            unpinned_plain = host_base.host_memory_preflight(
                [2 * gib], allocator, "cpu", pin_memory=False
            )
            pinned_plain = host_base.host_memory_preflight(
                [2 * gib], allocator, "cpu", pin_memory=True
            )
        self.assertLessEqual(
            unpinned_plain.allocation_bytes, unpinned_plain.available_bytes
        )
        self.assertGreater(pinned_plain.allocation_bytes, pinned_plain.available_bytes)

        # Also exercise a pool constructor (_SharedPageEnvelopeHostBacking) with pin_memory=False.
        from types import SimpleNamespace

        from sglang.srt.mem_cache.kv.memory.host_backing import (
            _SharedPageEnvelopeHostBacking,
        )

        dev_buf = torch.empty((4, 1024), dtype=torch.uint8)
        with (
            get_context().override_server_args(
                model_path="dummy", enable_hierarchical_cache=True
            ),
            mock.patch.object(host_common, "_is_hip", True),
            temp_set_env(HSA_USERPTR_FOR_PAGED_MEM=None),
            envs.SGLANG_USE_HIP_HOST_MALLOC_FOR_HICACHE.override(True),
            envs.SGLANG_HUGEPAGE_SIZE.override("2MB"),
            envs.SGLANG_HUGEPAGE_MODE.override("prefer"),
            mock.patch.object(
                host_base,
                "available_host_memory_bytes",
                return_value=host_base.HICACHE_HOST_MEMORY_RESERVE_BYTES + gib,
            ),
            mock.patch.object(
                host_common.HostTensorAllocator,
                "free_hugetlb_bytes",
                return_value=4 * gib,
            ),
            mock.patch.object(host_base, "ranks_per_host", return_value=1),
            mock.patch.object(
                host_common,
                "alloc_mmap",
                side_effect=lambda dims, dtype: torch.empty(16, dtype=dtype),
            ),
        ):
            backing = _SharedPageEnvelopeHostBacking(
                device_pools=[SimpleNamespace(page_size=1)],
                pool_names=["full"],
                buffer_infos=[
                    SimpleNamespace(
                        pages=dev_buf,
                        allocation=dev_buf,
                        registration_bytes=dev_buf.numel(),
                        grow_direction="up",
                    )
                ],
                host_to_device_ratio=0,
                host_size=2.0,
                pin_memory=False,
                device="cpu",
                allocator_type="default",
            )
            self.assertFalse(backing.pin_memory)

    def test_state_capturer_ignores_hicache_hip_switch_but_honors_hsa_env(self):
        """Non-HiCache callers keep mmap/register under the switch; HSA=0 still selects hipHostMalloc."""
        from sglang.srt.state_capturer import base as state_capturer_base
        from sglang.srt.state_capturer.base import BaseHostCache

        backing = (ctypes.c_uint8 * 16)()
        cudart = _FakeCudart()
        with (
            mock.patch.object(host_common, "_is_hip", True),
            mock.patch.object(state_capturer_base, "_is_hip", True),
            temp_set_env(HSA_USERPTR_FOR_PAGED_MEM=None),
            envs.SGLANG_USE_HIP_HOST_MALLOC_FOR_HICACHE.override(True),
            mock.patch.object(
                host_common, "_hip_host_malloc", return_value=ctypes.addressof(backing)
            ) as malloc,
            mock.patch.object(host_common, "_hip_host_free"),
            mock.patch.object(
                host_common,
                "alloc_mmap",
                side_effect=lambda dims, dtype: torch.empty(dims, dtype=dtype),
            ) as mmap_alloc,
            mock.patch.object(torch.cuda, "cudart", return_value=cudart),
        ):
            cache = BaseHostCache(2, 1, 2, "test", "cuda")
            ptr = cache.buffer.data_ptr()
            nbytes = cache.buffer.numel() * cache.buffer.element_size()
            try:
                malloc.assert_not_called()
                mmap_alloc.assert_called_once()
                self.assertEqual(cudart.registrations, [(ptr, nbytes, 0)])
            finally:
                cache.destroy()
        self.assertEqual(cudart.unregistrations, [ptr])

        # Standalone HiSparse (HiCache disabled) also opts out of the HiCache switch.
        with (
            get_context().override_server_args(
                model_path="dummy", enable_hierarchical_cache=False
            ),
            mock.patch.object(host_common, "_is_hip", True),
            temp_set_env(HSA_USERPTR_FOR_PAGED_MEM=None),
            envs.SGLANG_USE_HIP_HOST_MALLOC_FOR_HICACHE.override(True),
        ):
            non_hicache_alloc = host_common.get_allocator_from_storage("default")
            self.assertFalse(
                host_common.hip_host_memory_uses_hip_host_malloc(non_hicache_alloc)
            )
        with (
            get_context().override_server_args(
                model_path="dummy", enable_hierarchical_cache=True
            ),
            mock.patch.object(host_common, "_is_hip", True),
            temp_set_env(HSA_USERPTR_FOR_PAGED_MEM=None),
            envs.SGLANG_USE_HIP_HOST_MALLOC_FOR_HICACHE.override(True),
        ):
            hicache_alloc = host_common.get_allocator_from_storage("default")
            self.assertTrue(
                host_common.hip_host_memory_uses_hip_host_malloc(hicache_alloc)
            )

        with (
            mock.patch.object(host_common, "_is_hip", True),
            mock.patch.object(state_capturer_base, "_is_hip", True),
            temp_set_env(HSA_USERPTR_FOR_PAGED_MEM="0"),
            envs.SGLANG_USE_HIP_HOST_MALLOC_FOR_HICACHE.override(False),
            mock.patch.object(
                host_common, "_hip_host_malloc", return_value=ctypes.addressof(backing)
            ) as malloc,
            mock.patch.object(host_common, "_hip_host_free"),
            mock.patch.object(torch.cuda, "cudart", return_value=cudart),
        ):
            cache = BaseHostCache(2, 1, 2, "test", "cuda")
            try:
                malloc.assert_called_once_with(16)
            finally:
                cache.destroy()
                del cache
                gc.collect()

    def test_hip_host_pool_is_freed_once_after_its_last_view(self):
        """hipHostFree must wait for every view (the pools keep per-layer views)
        and run exactly once."""
        backing = (ctypes.c_uint8 * 64)()
        ptr = ctypes.addressof(backing)
        is_hip, env = self._hip_non_userptr()
        with (
            is_hip,
            env,
            mock.patch.object(host_common, "_hip_host_malloc", return_value=ptr),
            mock.patch.object(host_common, "_hip_host_free") as free,
        ):
            buffer = host_common.alloc_with_host_register(
                dims=(4, 16),
                dtype=torch.uint8,
                device="cpu",
                pin_memory=True,
                allocator=host_common.HostTensorAllocator(),
            )
            layer_view = buffer[1]
            del buffer
            gc.collect()
            free.assert_not_called()
            del layer_view
            gc.collect()
            free.assert_called_once_with(ptr)

    def test_gtt_exhaustion_names_the_cap_and_does_not_fall_back_to_userptr(self):
        """Running out of GTT must fail startup with the remedy, not silently
        fall back to a USERPTR pool."""
        allocator = host_common.HostTensorAllocator()
        out_of_memory = SimpleNamespace(
            hipHostMalloc=lambda ptr, nbytes, flags: 2,
            hipGetErrorString=lambda rc: b"out of memory",
        )
        is_hip, env = self._hip_non_userptr()
        with (
            is_hip,
            env,
            mock.patch.object(host_common, "_hip_runtime", return_value=out_of_memory),
            mock.patch.object(allocator, "allocate") as allocate,
            self.assertRaisesRegex(RuntimeError, "mem_info_gtt_total.*--hicache-size"),
        ):
            host_common.alloc_with_host_register(
                dims=(8,),
                dtype=torch.uint8,
                device="cpu",
                pin_memory=True,
                allocator=allocator,
            )
        allocate.assert_not_called()

    def test_layer_first_v4_pool_checks_per_mapping_hugetlb_rounding(self):
        alloc = mock.Mock(return_value=torch.empty(1, dtype=torch.uint8))
        device_buffers = [torch.empty(1, dtype=torch.uint8) for _ in range(3)]
        with (
            envs.SGLANG_HUGEPAGE_MODE.override("prefer"),
            envs.SGLANG_HUGEPAGE_SIZE.override("1GB"),
            mock.patch.object(
                base, "host_memory_budget_plain_hugetlb", return_value=(0, 2 * 1024**3)
            ),
            mock.patch(
                "sglang.srt.mem_cache.pool_host.common.hugetlb_pool_free_bytes",
                return_value=2 * 1024**3,
            ),
            mock.patch.object(base, "device_uses_allocator", return_value=True),
            mock.patch.dict(ALLOC_MEMORY_FUNCS, {"cpu": alloc}),
        ):
            with self.assertRaises(ValueError):
                DeepSeekV4PagedHostPool(
                    pool_name="test",
                    device_buffers=device_buffers,
                    item_bytes=11,
                    num_host_pages=4,
                    slot_page_size=2,
                    layout="layer_first",
                )
            DeepSeekV4PagedHostPool(
                pool_name="test",
                device_buffers=device_buffers,
                item_bytes=11,
                num_host_pages=4,
                slot_page_size=2,
                layout="page_first",
            )

    def test_unregister_releases_every_registered_chunk_once(self):
        gib = 1024**3
        base = 0x10000000
        buffer = _FakeBuffer(base, 2 * gib + 17)
        cudart = _FakeCudart()

        with (
            mock.patch.object(
                envs.SGLANG_HICACHE_HOST_REGISTER_CHUNK_GB,
                "get",
                return_value=1,
            ),
            mock.patch.object(torch.cuda, "cudart", return_value=cudart),
        ):
            _cuda_host_register(buffer, registration_granularity_bytes=gib)
            _cuda_host_unregister(buffer)
            _cuda_host_unregister(buffer)

        self.assertEqual(
            cudart.unregistrations,
            [base + 2 * gib, base + gib, base],
        )

    def test_registration_failure_rolls_back_prior_chunks(self):
        gib = 1024**3
        base = 0x10000000
        buffer = _FakeBuffer(base, 2 * gib + 17)
        cudart = _FakeCudart(fail_on_registration=2)

        with (
            mock.patch.object(
                envs.SGLANG_HICACHE_HOST_REGISTER_CHUNK_GB,
                "get",
                return_value=1,
            ),
            mock.patch.object(torch.cuda, "cudart", return_value=cudart),
            self.assertRaisesRegex(RuntimeError, "offset=1073741824"),
        ):
            _cuda_host_register(buffer, registration_granularity_bytes=gib)

        self.assertEqual(
            cudart.registrations,
            [(base, gib, 0), (base + gib, gib, 0)],
        )
        self.assertEqual(cudart.unregistrations, [base])

    def test_missing_copy_granularity_preserves_single_registration(self):
        gib = 1024**3
        base = 0x10000000
        total = 2 * gib + 17
        buffer = _FakeBuffer(base, total)
        cudart = _FakeCudart()

        with (
            mock.patch.object(
                envs.SGLANG_HICACHE_HOST_REGISTER_CHUNK_GB,
                "get",
                return_value=1,
            ),
            mock.patch.object(torch.cuda, "cudart", return_value=cudart),
        ):
            _cuda_host_register(buffer)

        self.assertEqual(cudart.registrations, [(base, total, 0)])

    def test_registration_boundaries_honor_page_copy_granularity(self):
        mib = 1024**2
        gib = 1024**3
        base = 0x10000000
        total = 2500 * mib
        page_copy_bytes = 300 * mib
        cudart = _FakeCudart()

        with (
            mock.patch.object(
                envs.SGLANG_HICACHE_HOST_REGISTER_CHUNK_GB,
                "get",
                return_value=1,
            ),
            mock.patch.object(torch.cuda, "cudart", return_value=cudart),
        ):
            _cuda_host_register(
                _FakeBuffer(base, total),
                registration_granularity_bytes=page_copy_bytes,
            )

        aligned_chunk = 900 * mib
        self.assertLessEqual(aligned_chunk, gib)
        self.assertEqual(
            cudart.registrations,
            [
                (base, aligned_chunk, 0),
                (base + aligned_chunk, aligned_chunk, 0),
                (base + 2 * aligned_chunk, 700 * mib, 0),
            ],
        )
        for ptr, _, _ in cudart.registrations:
            self.assertEqual((ptr - base) % page_copy_bytes, 0)

    def test_hugepage_buffer_registers_the_rounded_mapping(self):
        mib = 1024**2
        cudart = _FakeCudart()
        with (
            envs.SGLANG_HUGEPAGE_MODE.override("required"),
            envs.SGLANG_HUGEPAGE_SIZE.override("2MB"),
            mock.patch.object(
                mmap_allocator,
                "_alloc_hugepage",
                return_value=(ctypes.c_uint8 * 16)(),
            ),
            mock.patch.object(torch.cuda, "cudart", return_value=cudart),
        ):
            buffer = mmap_allocator.alloc_mmap((4,), torch.float32)
            _cuda_host_register(buffer)
            _cuda_host_unregister(buffer)

        # 16 tensor bytes round up to one 2 MiB hugepage; the whole page must
        # be registered, not the unaligned tensor size.
        self.assertEqual(cudart.registrations, [(buffer.data_ptr(), 2 * mib, 0)])
        self.assertEqual(cudart.unregistrations, [buffer.data_ptr()])

    def test_hugepage_registration_chunks_align_to_the_page_size(self):
        mib = 1024**2
        two_mib = 2 * mib
        base = 0x10000000
        total = 3076 * mib  # 1538 whole 2 MiB hugepages
        cudart = _FakeCudart()

        def register(granularity_mib):
            cudart.registrations.clear()
            _cuda_host_register(
                _FakeBuffer(base, total),
                registration_granularity_bytes=granularity_mib * mib,
            )
            return cudart.registrations[:]

        with (
            mock.patch.object(host_common, "tensor_uses_hugepage", return_value=True),
            envs.SGLANG_HUGEPAGE_SIZE.override("2MB"),
            mock.patch.object(
                envs.SGLANG_HICACHE_HOST_REGISTER_CHUNK_GB,
                "get",
                return_value=1,
            ),
            mock.patch.object(torch.cuda, "cudart", return_value=cudart),
        ):
            # lcm(2 MiB, 513 MiB) = 1026 MiB exceeds the 1 GiB chunk limit.
            with self.assertRaises(ValueError):
                register(513)
            # lcm(2 MiB, 301 MiB) = 602 MiB fits: chunks keep both grids.
            lcm_aligned = register(301)
            # A page-multiple granularity keeps the same grid.
            page_multiple = register(300)

        self.assertEqual([s for _, s, _ in lcm_aligned], [602 * mib] * 5 + [66 * mib])
        self.assertEqual(
            [s for _, s, _ in page_multiple], [900 * mib] * 3 + [376 * mib]
        )
        for registrations in (lcm_aligned, page_multiple):
            for ptr, size, _ in registrations:
                self.assertEqual((ptr - base) % two_mib, 0)
                self.assertEqual(size % two_mib, 0)

    def test_null_pinned_allocation_raises(self):
        """On XPU a null pinned buffer must fail at allocation, not at first transfer."""
        gib = 1024**3

        def alloc(buffer):
            with mock.patch.object(torch, "empty", return_value=buffer):
                return alloc_with_pin_memory_xpu(
                    (buffer.numel(),),
                    dtype=torch.uint8,
                    device="cpu",
                    pin_memory=True,
                    allocator=None,
                )

        with self.assertRaisesRegex(RuntimeError, r"2\.0 GiB .* null pointer"):
            alloc(_FakeBuffer(0, 2 * gib))
        # An empty tensor has data_ptr() == 0 on every backend and is not a failure.
        empty = _FakeBuffer(0, 0)
        self.assertIs(alloc(empty), empty)


if __name__ == "__main__":
    unittest.main()
