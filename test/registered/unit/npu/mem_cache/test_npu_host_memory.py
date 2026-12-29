"""Unit tests for sglang.srt.mem_cache.pool_host.npu_host_memory."""

import sys
import unittest
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.mem_cache.hicache_storage import PoolName
from sglang.srt.mem_cache.pool_host import npu_host_memory as hm
from sglang.srt.utils import is_npu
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


def _mla_split_buffers(**attrs) -> Any:
    """The MLA split-buffer fields the reserve path reads."""
    return SimpleNamespace(**attrs)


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
    @unittest.skipUnless(is_npu(), "requires an Ascend NPU")
    @patch.object(hm, "_backend", hm.AclHostMemoryBackend())
    def test_rebuilt_index_k_page_receives_device_writes(self):
        """Device copies must reach the current page after K-only host rebuild."""
        from sglang.srt.hardware_backend.npu.memory_pool_npu import (
            NPUMHATokenToKOnlyPool,
        )
        from sglang.srt.mem_cache.pool_host.mha import MHATokenToKOnlyPoolHost

        index = NPUMHATokenToKOnlyPool(
            size=64,
            page_size=16,
            dtype=torch.bfloat16,
            head_num=1,
            head_dim=128,
            layer_num=2,
            device="npu",
            enable_memory_saver=False,
        )
        host = MHATokenToKOnlyPoolHost(
            buffer_info=index.get_device_pool_infos()[0].buffer_info,
            anchor_host=SimpleNamespace(
                page_size=16, size=144, device_capacity_tokens=64
            ),
            layout="layer_first",
        )
        self.addCleanup(host.destroy)
        rows = host.device_k_buffers[0][:16]
        for value in (3, 7):
            host._allocate_host_buffer()
            self.assertEqual(host.k_buffer.dtype, rows.dtype)
            self.assertTrue(host.k_buffer.is_pinned())
            rows.fill_(value)
            host.k_buffer.fill_(-1)
            host.k_buffer[0, :16].copy_(rows)
            self.assertTrue(torch.all(host.k_buffer[0, :16] == value))
            self.assertTrue(torch.all(host.k_buffer[1] == -1))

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


class TestReserveMlaSplit(CustomTestCase):
    def test_no_backend_returns(self):
        npu_ns = SimpleNamespace(current_device=MagicMock())
        with (
            patch.object(hm, "is_npu", return_value=True),
            patch.object(hm, "get_host_memory_backend", return_value=None),
            patch.object(torch, "npu", npu_ns, create=True),
        ):
            hm.reserve_mla_split_host_memory(
                num_pages=1,
                page_size=1,
                num_layers=1,
                k_width=1,
                v_width=0,
                dtype=torch.float32,
                v_dtype=torch.float32,
                buffers=_mla_split_buffers(
                    index_k=None,
                    index_scales=None,
                    index_layer_indices=[],
                    index_width=0,
                ),
            )
        npu_ns.current_device.assert_not_called()

    def test_computes_bytes(self):
        backend = MagicMock()
        buffers = _mla_split_buffers(
            index_k=torch.zeros(2, 1, 4),
            index_layer_indices=[0],
            index_width=8,
            index_scales=torch.zeros(1),
        )
        npu_ns = SimpleNamespace(current_device=MagicMock(return_value=0))
        with (
            patch.object(hm, "is_npu", return_value=True),
            patch.object(hm, "get_host_memory_backend", return_value=backend),
            patch.object(torch, "npu", npu_ns, create=True),
        ):
            hm.reserve_mla_split_host_memory(
                num_pages=2,
                page_size=4,
                num_layers=3,
                k_width=8,
                v_width=8,
                dtype=torch.float32,
                v_dtype=torch.float32,
                buffers=buffers,
            )
        backend.ensure_capacity.assert_called_once()
        total = backend.ensure_capacity.call_args.args[0]
        num_tokens = 2 * 4
        num_kv_rows = num_tokens * 3
        expected = num_kv_rows * 8 * 4 * 2
        num_index_tokens = 2 * 4
        num_indexer_rows = num_index_tokens * 1
        expected += num_indexer_rows * 8 * 4
        expected += num_indexer_rows * 4
        self.assertEqual(total, expected)

    def test_no_v_width_no_index(self):
        backend = MagicMock()
        buffers = _mla_split_buffers(
            index_k=None,
            index_scales=None,
            index_layer_indices=[],
            index_width=0,
        )
        npu_ns = SimpleNamespace(current_device=MagicMock(return_value=0))
        with (
            patch.object(hm, "is_npu", return_value=True),
            patch.object(hm, "get_host_memory_backend", return_value=backend),
            patch.object(torch, "npu", npu_ns, create=True),
        ):
            hm.reserve_mla_split_host_memory(
                num_pages=1,
                page_size=1,
                num_layers=1,
                k_width=4,
                v_width=0,
                dtype=torch.float32,
                v_dtype=torch.float32,
                buffers=buffers,
            )
        self.assertEqual(backend.ensure_capacity.call_args.args[0], 16)


class TestReserveDsv4Paged(CustomTestCase):
    def _info(self, page_bytes, n_buffers=1, n_states=0, page_slots=1) -> Any:
        return SimpleNamespace(
            buffer_info=SimpleNamespace(
                page_bytes=page_bytes,
                page_slots=page_slots,
                buffers=[object()] * n_buffers,
                states=[
                    SimpleNamespace(pages=torch.zeros(1, 3)) for _ in range(n_states)
                ],
            ),
            layer_ids=[0],
        )

    def test_non_npu_returns(self):
        with (
            patch.object(hm, "is_npu", return_value=False),
            patch.object(hm, "get_host_memory_backend") as get_backend,
        ):
            hm.reserve_dsv4_paged_host_memory(
                infos={},
                num_host_pages=1,
                swa_num_host_pages=1,
                c128_num_host_pages=1,
                num_draft_swa_layers=0,
            )
        get_backend.assert_not_called()

    def test_layer_first_with_c4_and_c128(self):
        backend = MagicMock()
        infos = {
            PoolName.SWA: self._info(16, n_buffers=2),
            PoolName.DEEPSEEK_V4_C4: self._info(32, n_buffers=1),
            PoolName.DEEPSEEK_V4_C4_INDEXER: self._info(8, n_buffers=1),
            PoolName.DEEPSEEK_V4_C4_INDEXER_SCALE: self._info(4, n_buffers=1),
            PoolName.DEEPSEEK_V4_C4_ROPE: self._info(4, n_buffers=1),
            PoolName.DEEPSEEK_V4_C4_STATE: self._info(0, n_buffers=0, n_states=2),
            PoolName.DEEPSEEK_V4_C128: self._info(16, n_buffers=1),
            PoolName.DEEPSEEK_V4_C128_ROPE: self._info(4, n_buffers=1),
        }
        memory = SimpleNamespace(hicache_mem_layout="layer_first")
        npu_ns = SimpleNamespace(current_device=MagicMock(return_value=0))
        with (
            patch.object(hm, "is_npu", return_value=True),
            patch.object(hm, "get_memory", return_value=memory),
            patch.object(hm, "get_host_memory_backend", return_value=backend),
            patch.object(torch, "npu", npu_ns, create=True),
        ):
            hm.reserve_dsv4_paged_host_memory(
                infos=infos,
                num_host_pages=10,
                swa_num_host_pages=5,
                c128_num_host_pages=2,
                num_draft_swa_layers=1,
            )
        # SWA: (2+1)*5*16=240; C4+indexer+scale+rope: 10*(32+8+4+4)=480;
        # C4 states: 2*(5*3)=30; C128+rope: 2*(16+4)=40 -> 790B total.
        backend.ensure_capacity.assert_called_once_with(790, 0)

    def test_page_first_without_ratio_pools(self):
        backend = MagicMock()
        infos = {PoolName.SWA: self._info(16, n_buffers=2)}
        memory = SimpleNamespace(hicache_mem_layout="page_first")
        npu_ns = SimpleNamespace(current_device=MagicMock(return_value=0))
        with (
            patch.object(hm, "is_npu", return_value=True),
            patch.object(hm, "get_memory", return_value=memory),
            patch.object(hm, "get_host_memory_backend", return_value=backend),
            patch.object(torch, "npu", npu_ns, create=True),
        ):
            hm.reserve_dsv4_paged_host_memory(
                infos=infos,
                num_host_pages=10,
                swa_num_host_pages=5,
                c128_num_host_pages=2,
                num_draft_swa_layers=0,
            )
        # one block for the entire pool (page-first): 2 buffers * 5 pages * 16B
        self.assertEqual(backend.ensure_capacity.call_args.args[0], 2 * 5 * 16)

    def test_no_backend_no_reserve(self):
        infos = {PoolName.SWA: self._info(16, n_buffers=1)}
        memory = SimpleNamespace(hicache_mem_layout="page_first")
        npu_ns = SimpleNamespace(current_device=MagicMock(return_value=0))
        with (
            patch.object(hm, "is_npu", return_value=True),
            patch.object(hm, "get_memory", return_value=memory),
            patch.object(hm, "get_host_memory_backend", return_value=None),
            patch.object(torch, "npu", npu_ns, create=True),
        ):
            hm.reserve_dsv4_paged_host_memory(
                infos=infos,
                num_host_pages=10,
                swa_num_host_pages=5,
                c128_num_host_pages=2,
                num_draft_swa_layers=0,
            )
        npu_ns.current_device.assert_not_called()

    def test_v41_tiling_and_mismatch_error(self):
        backend = MagicMock()
        memory = SimpleNamespace(hicache_mem_layout="page_first")
        npu_ns = SimpleNamespace(current_device=MagicMock(return_value=0))
        infos = {
            PoolName.DEEPSEEK_V4_C1: self._info(10, page_slots=128),
            PoolName.DEEPSEEK_V4_C1_INDEXER: self._info(4, page_slots=64),
        }
        with (
            patch.object(hm, "is_npu", return_value=True),
            patch.object(hm, "get_memory", return_value=memory),
            patch.object(hm, "get_host_memory_backend", return_value=backend),
            patch.object(torch, "npu", npu_ns, create=True),
        ):
            hm.reserve_dsv4_paged_host_memory(
                infos=infos,
                num_host_pages=3,
                swa_num_host_pages=0,
                c128_num_host_pages=0,
                num_draft_swa_layers=0,
            )
            backend.ensure_capacity.assert_called_once_with(3 * 10 + 3 * 2 * 4, 0)
            bad_infos = {
                PoolName.DEEPSEEK_V4_C1: self._info(10, page_slots=128),
                PoolName.DEEPSEEK_V4_C1_INDEXER: self._info(4, page_slots=48),
            }
            with self.assertRaisesRegex(ValueError, "not tiled by native pages"):
                hm.reserve_dsv4_paged_host_memory(
                    infos=bad_infos,
                    num_host_pages=3,
                    swa_num_host_pages=0,
                    c128_num_host_pages=0,
                    num_draft_swa_layers=0,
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
