import ctypes
import os
import unittest
from contextlib import contextmanager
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
)
from sglang.srt.mem_cache.storage.mmap import mmap_allocator
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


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
