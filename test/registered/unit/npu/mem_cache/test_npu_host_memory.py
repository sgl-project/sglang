"""Unit tests for sglang.srt.mem_cache.pool_host.npu_host_memory."""

import sys
import unittest
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.mem_cache import memory_pool_host
from sglang.srt.mem_cache.hicache_storage import PoolName
from sglang.srt.mem_cache.hybrid_cache import hybrid_pool_assembler as assembler
from sglang.srt.mem_cache.memory_pool_host import (
    DeepSeekV4PagedHostPool,
    DeepSeekV4StateHostPool,
)
from sglang.srt.mem_cache.pool_host import npu_host_memory as hm
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=3, suite="extra-a-test-npu")


def _sgl_modules(**attrs):
    mods = {}
    for name in (
        "sgl_kernel_npu",
        "sgl_kernel_npu.operators",
        "sgl_kernel_npu.operators.mem_cache",
        "sgl_kernel_npu.operators.mem_cache.memfabric",
    ):
        mods[name] = ModuleType(name)
    leaf_name = "sgl_kernel_npu.operators.mem_cache.memfabric.host_memory"
    leaf = ModuleType(leaf_name)
    for key, value in attrs.items():
        setattr(leaf, key, value)
    mods[leaf_name] = leaf
    return mods


class TestBackendSelection(CustomTestCase):
    def test_defaults_to_acl_when_unset(self):
        with patch.dict("os.environ", {}, clear=True):
            # ACL is the default backend when the variable is unset.
            self.assertEqual(hm.host_memory_backend(), "acl")
            self.assertFalse(hm.memfabric_host_memory_enabled())
            self.assertTrue(hm.acl_host_memory_enabled())
            self.assertTrue(hm.ascendc_io_enabled())

    def test_memfabric(self):
        with patch.dict("os.environ", {"SGLANG_HICACHE_HOST_MEM_BACKEND": "MemFabric"}):
            self.assertEqual(hm.host_memory_backend(), "memfabric")
            self.assertTrue(hm.memfabric_host_memory_enabled())
            self.assertTrue(hm.ascendc_io_enabled())

    def test_acl(self):
        with patch.dict("os.environ", {"SGLANG_HICACHE_HOST_MEM_BACKEND": "acl"}):
            self.assertEqual(hm.host_memory_backend(), "acl")
            self.assertTrue(hm.acl_host_memory_enabled())
            self.assertTrue(hm.ascendc_io_enabled())


class TestLogAclMmapHostPool(CustomTestCase):
    def test_logs_resolved_page_size(self):
        for raw, expected in (("2MB", "2MB"), (None, "4KB"), ("64KB", "4KB")):
            with self.subTest(raw=raw):
                hm._log_acl_mmap_host_pool.cache_clear()
                with (
                    patch.object(hm.envs.SGLANG_HUGEPAGE_SIZE, "get", return_value=raw),
                    patch.object(hm.logger, "info") as log_info,
                ):
                    hm._log_acl_mmap_host_pool()
                log_info.assert_called_once()
                self.assertEqual(log_info.call_args.args[1], expected)


class TestBaseBackend(CustomTestCase):
    def test_ensure_capacity_noop(self):
        self.assertIsNone(hm.NpuHostMemoryBackend().ensure_capacity(1024, 0))

    def test_alloc_not_implemented(self):
        with self.assertRaises(NotImplementedError):
            hm.NpuHostMemoryBackend().alloc((1,), torch.float32, "npu", True, None)


class TestMemfabricInit(CustomTestCase):
    def test_defaults(self):
        backend = hm.MemfabricHostMemoryBackend()
        self.assertIsNone(backend._pool)
        self.assertFalse(backend._initialized)
        self.assertEqual(backend._reserved_bytes, 0)
        self.assertEqual(backend._allocated_bytes, 0)
        self.assertIsNone(backend._device_id)

    def test_get_offload_missing_package_raises(self):
        backend = hm.MemfabricHostMemoryBackend()
        with patch.dict(sys.modules, {"memfabric_hybrid": None}):
            with self.assertRaises(ImportError):
                backend._get_offload()

    def test_register_block_missing_package_raises(self):
        backend = hm.MemfabricHostMemoryBackend()
        with patch.dict(
            sys.modules,
            {
                "sgl_kernel_npu": None,
                "sgl_kernel_npu.operators.mem_cache.memfabric.host_memory": None,
            },
        ):
            with self.assertRaises(ImportError):
                backend._register_block(torch.zeros(4))

    def test_register_block_calls_kernel(self):
        backend = hm.MemfabricHostMemoryBackend()
        register = MagicMock()
        with patch.dict(sys.modules, _sgl_modules(register_host_memory=register)):
            backend._register_block(torch.zeros(4))
        register.assert_called_once()


class TestMemfabricEnsureCapacity(CustomTestCase):
    def _offload(self, ret=0):
        pool = MagicMock()
        pool.initialize.return_value = ret
        mod = SimpleNamespace(
            Offload=MagicMock(return_value=pool),
            OffloadConfig=MagicMock(return_value=SimpleNamespace()),
            Scene=SimpleNamespace(LOCAL="local"),
            Executor=SimpleNamespace(AICPU="aicpu"),
        )
        return pool, mod

    def test_initializes_pool(self):
        backend = hm.MemfabricHostMemoryBackend()
        pool, mod = self._offload(ret=0)
        set_pool = MagicMock()
        with patch.dict(
            sys.modules,
            {
                "memfabric_hybrid": SimpleNamespace(offload=mod),
                **_sgl_modules(set_memfabric_pool=set_pool),
            },
        ):
            backend.ensure_capacity(1024, 0)
        self.assertTrue(backend._initialized)
        self.assertEqual(backend._reserved_bytes, 1024)
        pool.initialize.assert_called_once()
        set_pool.assert_called_once()

    def test_initialize_failure_raises(self):
        backend = hm.MemfabricHostMemoryBackend()
        _, mod = self._offload(ret=5)
        with patch.dict(
            sys.modules,
            {
                "memfabric_hybrid": SimpleNamespace(offload=mod),
                **_sgl_modules(set_memfabric_pool=MagicMock()),
            },
        ):
            with self.assertRaises(RuntimeError):
                backend.ensure_capacity(1024, 0)
        self.assertIsNone(backend._pool)

    def test_different_device_raises(self):
        backend = hm.MemfabricHostMemoryBackend()
        backend._initialized = True
        backend._device_id = 0
        backend._reserved_bytes = 1024
        with self.assertRaises(RuntimeError):
            backend.ensure_capacity(512, 1)

    def test_exhausted_raises(self):
        backend = hm.MemfabricHostMemoryBackend()
        backend._initialized = True
        backend._device_id = 0
        backend._reserved_bytes = 100
        backend._allocated_bytes = 50
        with self.assertRaises(RuntimeError):
            backend.ensure_capacity(64, 0)

    def test_remaining_sufficient_ok(self):
        backend = hm.MemfabricHostMemoryBackend()
        backend._initialized = True
        backend._device_id = 0
        backend._reserved_bytes = 100
        backend._allocated_bytes = 10
        backend.ensure_capacity(50, 0)
        self.assertEqual(backend._reserved_bytes, 100)
        self.assertEqual(backend._allocated_bytes, 10)


class TestMemfabricAlloc(CustomTestCase):
    def test_uninitialized_raises(self):
        with self.assertRaises(RuntimeError):
            hm.MemfabricHostMemoryBackend().alloc(
                (4,), torch.float32, "npu", True, None
            )

    def test_exhausted_raises(self):
        backend = hm.MemfabricHostMemoryBackend()
        backend._initialized = True
        backend._reserved_bytes = 8
        backend._allocated_bytes = 8
        with self.assertRaises(RuntimeError):
            backend.alloc((4,), torch.float32, "npu", True, None)

    def test_allocates_and_accounts(self):
        backend = hm.MemfabricHostMemoryBackend()
        backend._initialized = True
        backend._reserved_bytes = 1024
        backend._allocated_bytes = 0
        tensor = torch.zeros(4)
        backend._pool = MagicMock()
        backend._pool.empty.return_value = tensor
        register = MagicMock()
        with patch.dict(sys.modules, _sgl_modules(register_host_memory=register)):
            out = backend.alloc((4,), torch.float32, "npu", True, None)
        self.assertIs(out, tensor)
        self.assertEqual(backend._allocated_bytes, 16)
        register.assert_called_once_with(tensor)


class TestAclBackend(CustomTestCase):
    def test_register_block_missing_package_raises(self):
        with patch.dict(
            sys.modules,
            {
                "sgl_kernel_npu": None,
                "sgl_kernel_npu.operators.mem_cache.memfabric.host_memory": None,
            },
        ):
            with self.assertRaises(ImportError):
                hm.AclHostMemoryBackend()._register_block(torch.zeros(4))

    def test_register_block_calls_kernel(self):
        backend = hm.AclHostMemoryBackend()
        register = MagicMock()
        with patch.dict(sys.modules, _sgl_modules(register_acl_host_memory=register)):
            backend._register_block(torch.zeros(4))
        register.assert_called_once()

    def test_alloc_uses_mmap(self):
        backend = hm.AclHostMemoryBackend()
        tensor = torch.zeros(4)
        register = MagicMock()
        with (
            patch.dict(sys.modules, _sgl_modules(register_acl_host_memory=register)),
            patch.object(hm, "alloc_mmap", return_value=tensor) as alloc,
            patch.object(hm, "_log_acl_mmap_host_pool") as log,
        ):
            out = backend.alloc((4,), torch.float32, "npu", True, None)
        self.assertIs(out, tensor)
        alloc.assert_called_once()
        log.assert_called_once()
        register.assert_called_once_with(tensor)


class TestGetHostMemoryBackend(CustomTestCase):
    def setUp(self):
        hm._backend = None

    def tearDown(self):
        hm._backend = None

    def test_defaults_to_acl_when_unset(self):
        with patch.dict("os.environ", {}, clear=True):
            self.assertIsInstance(hm.get_host_memory_backend(), hm.AclHostMemoryBackend)

    def test_memfabric_singleton(self):
        with patch.dict(
            "os.environ", {"SGLANG_HICACHE_HOST_MEM_BACKEND": "memfabric"}, clear=True
        ):
            first = hm.get_host_memory_backend()
            second = hm.get_host_memory_backend()
        self.assertIsInstance(first, hm.MemfabricHostMemoryBackend)
        self.assertIs(first, second)

    def test_acl(self):
        with patch.dict(
            "os.environ", {"SGLANG_HICACHE_HOST_MEM_BACKEND": "acl"}, clear=True
        ):
            backend = hm.get_host_memory_backend()
        self.assertIsInstance(backend, hm.AclHostMemoryBackend)


class TestMemfabricReservation(CustomTestCase):
    def test_no_backend_returns(self):
        npu_ns = SimpleNamespace(current_device=MagicMock())
        with (
            patch.object(hm, "memfabric_host_memory_enabled", return_value=True),
            patch.object(hm, "get_host_memory_backend", return_value=None),
            patch.object(torch, "npu", npu_ns, create=True),
        ):
            hm.ensure_memfabric_host_capacity(16)
        npu_ns.current_device.assert_not_called()


class TestDsv4HostMappings(CustomTestCase):
    def test_draft_swa_uses_its_own_memfabric_pool(self):
        def allocate(dims, *, dtype, device, **kwargs):
            return torch.empty(dims, dtype=dtype, device=device)

        for layout, lengths in (("layer_first", [48, 48]), ("page_first", [96])):
            with self.subTest(layout=layout):
                pool = DeepSeekV4PagedHostPool(
                    pool_name=str(PoolName.DRAFT_SWA),
                    device_buffers=[torch.empty((2, 16), dtype=torch.uint8)] * 2,
                    item_bytes=16,
                    num_host_pages=3,
                    slot_page_size=1,
                    layout=layout,
                    pin_memory=False,
                    defer_allocation=True,
                )
                pool.gpu_device = "npu"
                with (
                    patch.dict(
                        "os.environ", SGLANG_HICACHE_HOST_MEM_BACKEND="memfabric"
                    ),
                    patch.object(
                        memory_pool_host, "create_memfabric_host_backend"
                    ) as create,
                    patch.object(
                        memory_pool_host,
                        "host_memory_preflight",
                        return_value=(96, 1024),
                    ),
                    patch.object(memory_pool_host, "make_kernel_ptr_table"),
                    patch.object(torch, "tensor"),
                    patch.object(pool, "_init_write_back_staging_buffers"),
                ):
                    backend = create.return_value
                    backend.alloc.side_effect = allocate
                    pool.init_kv_buffer()
                create.assert_called_once_with(
                    lengths,
                    allocator=pool.allocator,
                    device="npu",
                )
                self.assertEqual(backend.alloc.call_count, len(lengths))
                self.assertEqual(
                    [t.nbytes for t in pool.get_hybrid_pool_buffer()], lengths
                )

    def test_mappings_match_paged_and_state_allocations(self):
        # Each row gives host pages, bytes per page and layer count.
        paged = {
            PoolName.SWA: (5, 16, 3),  # Two target layers and one packed draft.
            PoolName.DEEPSEEK_V4_C4: (10, 32, 1),
            PoolName.DEEPSEEK_V4_C4_INDEXER: (10, 8, 1),
            PoolName.DEEPSEEK_V4_C4_INDEXER_SCALE: (10, 4, 1),
            PoolName.DEEPSEEK_V4_C4_ROPE: (10, 4, 1),
            PoolName.DEEPSEEK_V4_C128: (2, 16, 1),
            PoolName.DEEPSEEK_V4_C128_ROPE: (2, 4, 1),
        }
        state = SimpleNamespace(
            pages=torch.empty((1, 3), dtype=torch.uint8), ring_size=1
        )
        for layout in (
            "layer_first",
            "page_first",
            "page_first_direct",
            "page_unified",
        ):
            with self.subTest(layout=layout):
                pools = {}
                for name, (pages, width, layers) in paged.items():
                    pools[name] = DeepSeekV4PagedHostPool(
                        pool_name=str(name),
                        device_buffers=[torch.empty((2, width), dtype=torch.uint8)]
                        * layers,
                        item_bytes=width,
                        num_host_pages=pages,
                        slot_page_size=1,
                        layout=layout,
                        pin_memory=False,
                        defer_allocation=True,
                    )
                pools[PoolName.DEEPSEEK_V4_C4_STATE] = DeepSeekV4StateHostPool(
                    pool_name=str(PoolName.DEEPSEEK_V4_C4_STATE),
                    state_infos=[state, state],
                    num_host_pages=5,
                    swa_page_size=1,
                    layout=layout,
                    pin_memory=False,
                    defer_allocation=True,
                )
                lengths = [
                    size
                    for pool in pools.values()
                    for size in pool.get_mapping_lengths()
                ]
                self.assertEqual(sum(lengths), 790)
                actual = []
                for pool in pools.values():
                    self.assertIsNone(pool.kv_buffer)
                    pool.init_kv_buffer()
                    actual.extend(t.nbytes for t in pool.get_hybrid_pool_buffer())
                self.assertEqual(lengths, actual)

    def test_v41_tiling_and_mismatch_error(self):
        def region(rows, width, slots):
            return SimpleNamespace(
                layer_ids=(0,),
                buffer_info=SimpleNamespace(
                    buffers=[torch.empty((rows, width), dtype=torch.uint8)],
                    page_slots=slots,
                ),
            )

        kv = SimpleNamespace(
            start_layer=0, kv_pools={1: object()}, index_pools={1: object()}
        )
        infos = {
            PoolName.DEEPSEEK_V4_C1: region(3, 10, 128),
            PoolName.DEEPSEEK_V4_C1_INDEXER: region(6, 4, 64),
        }
        memory = SimpleNamespace(hicache_mem_layout="page_first")
        with (
            patch.object(assembler, "get_memory", return_value=memory),
            patch.object(assembler, "_get_allocator_type", return_value="default"),
        ):
            entries = assembler._dsv4_low_ratio_entries(
                kv, infos, 128, 3, 1, defer_allocation=True
            )
        lengths = [
            size for entry in entries for size in entry.host_pool.get_mapping_lengths()
        ]
        self.assertEqual(lengths, [3 * 10, 3 * 2 * 4])
        for name in (
            PoolName.DEEPSEEK_V4_C1_INDEXER,
            PoolName.DEEPSEEK_V4_C1_INDEXER_SCALE,
        ):
            with (
                self.subTest(name=name),
                self.assertRaisesRegex(ValueError, "not tiled by native pages"),
            ):
                assembler._dsv4_low_ratio_regions(
                    kv, {**infos, name: region(6, 4, 48)}, 128
                )


class TestPinnedStaging(CustomTestCase):
    def setUp(self):
        hm._pinned_inflight.clear()

    def tearDown(self):
        hm._pinned_inflight.clear()

    @staticmethod
    def _event_recorder():
        events = []

        class _Event:
            def __init__(self):
                self._done = False
                events.append(self)

            def record(self):
                pass

            def query(self):
                return self._done

        return events, _Event

    def test_track_drops_completed(self):
        events, event_cls = self._event_recorder()
        with patch.object(torch, "npu", SimpleNamespace(Event=event_cls), create=True):
            hm.track_pinned_staging(torch.zeros(1))
            self.assertEqual(len(hm._pinned_inflight), 1)
            events[-1]._done = True
            hm.track_pinned_staging(torch.zeros(1))
        # the first (completed) entry is dropped; the second remains
        self.assertEqual(len(hm._pinned_inflight), 1)

    def test_to_device_no_sync(self):
        cpu = torch.arange(4, dtype=torch.float32)
        _, event_cls = self._event_recorder()
        with (
            patch.object(torch.Tensor, "pin_memory", lambda self: self),
            patch.object(torch, "npu", SimpleNamespace(Event=event_cls), create=True),
        ):
            out = hm.to_device_no_sync(cpu, "cpu")
        self.assertTrue(torch.equal(out, cpu))
        self.assertEqual(len(hm._pinned_inflight), 1)
        self.assertTrue(torch.equal(hm._pinned_inflight[0][0], cpu))


if __name__ == "__main__":
    unittest.main()
