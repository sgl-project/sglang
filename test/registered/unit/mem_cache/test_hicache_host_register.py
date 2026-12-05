import ctypes
import gc
import os
import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.environ import envs
from sglang.srt.mem_cache.memory_pool_host import (
    DeepSeekV4PagedHostPool,
)
from sglang.srt.mem_cache.pool_host import base
from sglang.srt.mem_cache.pool_host import common as host_common
from sglang.srt.mem_cache.pool_host.common import (
    ALLOC_MEMORY_FUNCS,
    HostTensorAllocator,
    _cuda_host_register,
    _cuda_host_unregister,
    alloc_with_host_register,
    alloc_with_pin_memory_xpu,
)
from sglang.srt.mem_cache.storage.mmap import mmap_allocator
from sglang.test.ci.ci_register import register_cpu_ci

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


class TestHiCacheHostRegister(unittest.TestCase):
    def _hip_non_userptr(self):
        return (
            mock.patch.object(host_common, "_is_hip", True),
            mock.patch.dict(os.environ, {"HSA_USERPTR_FOR_PAGED_MEM": "0"}),
        )

    def test_hip_non_userptr_pool_is_exact_size_and_never_unregistered(self):
        """The pool must not be rounded up to a power of two (torch pin_memory pins
        256 GiB for a 180 GB pool) and destroy() must not cudaHostUnregister it."""
        dims = (3, 5, 7)  # 105 bf16 elements: 210 bytes, not a power of two
        backing = (ctypes.c_uint8 * 210)()
        allocator = host_common.HostTensorAllocator()
        cudart = _FakeCudart()
        is_hip, env = self._hip_non_userptr()
        with (
            is_hip,
            env,
            mock.patch.object(
                host_common, "_hip_host_malloc", return_value=ctypes.addressof(backing)
            ) as malloc,
            mock.patch.object(host_common, "_hip_host_free"),
            mock.patch.object(allocator, "allocate") as allocate,
            mock.patch.object(torch.cuda, "cudart", return_value=cudart),
        ):
            buffer = host_common.alloc_with_host_register(
                dims=dims,
                dtype=torch.bfloat16,
                device="cpu",
                pin_memory=True,
                allocator=allocator,
            )
            malloc.assert_called_once_with(210)
            allocate.assert_not_called()
            self.assertEqual(buffer.shape, dims)
            self.assertEqual(buffer.data_ptr(), ctypes.addressof(backing))
            _cuda_host_unregister(buffer)
        self.assertEqual(cudart.registrations, [])
        self.assertEqual(cudart.unregistrations, [])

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


class _RecordingAllocator(HostTensorAllocator):
    """Allocates plain memory and records whether a NUMA scope was open."""

    def __init__(self, state):
        super().__init__()
        self.state = state
        self.open_at_allocate = None

    def allocate(self, dims, dtype, device):
        self.open_at_allocate = self.state["open"]
        return torch.empty(dims, dtype=dtype)


class _ExternalAllocator(_RecordingAllocator):
    faults_pages_in_process = False


class TestHostPoolNumaPlacement(unittest.TestCase):
    """alloc_with_host_register places the pool on its GPU's NUMA node."""

    def _alloc(self, *, node, numa_node_arg=None, allocator_cls=_RecordingAllocator):
        state = {"open": 0, "scopes": [], "open_at_pin": None}
        allocator = allocator_cls(state)

        @contextmanager
        def fake_scope(target, *, strict):
            state["scopes"].append((target, strict))
            state["open"] += 1
            try:
                yield "bind" if strict else "preferred"
            finally:
                state["open"] -= 1

        def fake_pin(buffer, granularity):
            state["open_at_pin"] = state["open"]

        context = mock.MagicMock()
        context.server_args.numa_node = numa_node_arg
        with (
            mock.patch.object(host_common, "_host_pool_numa_node", return_value=node),
            mock.patch.object(host_common, "get_context", return_value=context),
            mock.patch.object(host_common.numa_utils, "allocate_on_node", fake_scope),
            mock.patch.object(host_common, "_cuda_host_register", fake_pin),
            mock.patch.object(
                host_common, "_uses_hip_owned_host_memory", return_value=False
            ),
        ):
            buffer = alloc_with_host_register(
                (1024,),
                dtype=torch.uint8,
                device="cpu",
                pin_memory=True,
                allocator=allocator,
            )
        self.assertEqual(buffer.numel(), 1024)
        # The policy must be in force while pages are faulted, by the
        # allocator's prefault or by pinning.
        expected_open = len(state["scopes"])
        self.assertEqual(allocator.open_at_allocate, expected_open)
        self.assertEqual(state["open_at_pin"], expected_open)
        return state["scopes"]

    def test_no_node_allocates_without_a_policy(self):
        self.assertEqual(self._alloc(node=None), [])

    def test_automatic_node_is_only_preferred(self):
        self.assertEqual(self._alloc(node=3), [(3, False)])

    def test_explicit_numa_node_is_bound(self):
        self.assertEqual(self._alloc(node=3, numa_node_arg=[3]), [(3, True)])

    def test_allocator_that_does_not_fault_its_pages_is_left_alone(self):
        self.assertEqual(self._alloc(node=3, allocator_cls=_ExternalAllocator), [])


if __name__ == "__main__":
    unittest.main()
