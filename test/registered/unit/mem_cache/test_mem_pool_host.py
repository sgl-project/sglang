"""Unit tests for host-pool allocation and free-list bookkeeping."""

import contextlib
import json
import os
import threading
import unittest
import unittest.mock
import weakref
from functools import partial
from types import SimpleNamespace

import msgspec
import torch

from sglang.srt.environ import envs
from sglang.srt.mem_cache.device_pool_info import (
    IndexKeyBufferInfo,
    IndexKeyLayout,
    KVScaleBuffers,
    KVScaleLayout,
    MambaStateBufferInfo,
    MLABufferInfo,
    MLASplitBuffers,
)
from sglang.srt.mem_cache.hicache_storage import PoolName, PoolTransfer
from sglang.srt.mem_cache.memory_pool import (
    DSATokenToKVPool,
    MambaPool,
    MHATokenToKOnlyPool,
    MHATokenToKVPool,
    MHATokenToKVPoolFP4,
    MLATokenToKVPool,
)
from sglang.srt.mem_cache.memory_pool_host import (
    DeepSeekV4PagedHostPool,
    LogicalHostPool,
)
from sglang.srt.mem_cache.pool_host import HostPoolGroup, PoolEntry, base, common
from sglang.srt.mem_cache.pool_host import mamba as mamba_pool_host
from sglang.srt.mem_cache.pool_host.dsa import (
    DSAIndexerPoolHost,
)
from sglang.srt.mem_cache.pool_host.mamba import MambaPoolHost
from sglang.srt.mem_cache.pool_host.mha import (
    MHATokenToKOnlyPoolHost,
    MHATokenToKVPoolHost,
    get_mha_host_pool_cls,
)
from sglang.srt.mem_cache.pool_host.mha_mxfp8 import (
    MHATokenToKVPoolMXFP8Host,
    NPUModelSlimMXFP8KDynamicVPerChannelHost,
)
from sglang.srt.mem_cache.pool_host.mla import MLAHostAllocation, MLATokenToKVPoolHost
from sglang.srt.mem_cache.pool_host.npu_host_memory import (
    AclHostMemoryBackend,
    MemfabricHostMemoryBackend,
)
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.runtime_context import get_context
from sglang.srt.utils.torch_memory_saver_adapter import TorchMemorySaverAdapter
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestHostKVCache(CustomTestCase):
    def _lifecycle_group(self):
        return HostPoolGroup(
            [
                PoolEntry(
                    PoolName.KV, self.host_pool, self.device_pool, lambda layer: layer
                )
            ]
        )

    @unittest.mock.patch(
        "sglang.srt.mem_cache.pool_host.group.is_npu", return_value=False
    )
    def test_unsupported_side_pool_keeps_whole_group_resident(self, _is_npu):
        group = self._lifecycle_group()
        side = DeepSeekV4PagedHostPool(
            pool_name="c4",
            device_buffers=[torch.zeros(4, 8, dtype=torch.uint8)],
            item_bytes=8,
            num_host_pages=4,
            slot_page_size=2,
            pin_memory=False,
        )
        group.add_entry(
            PoolEntry(PoolName.DEEPSEEK_V4_C4, side, None, lambda layer: layer)
        )
        original = self.host_pool.kv_buffer
        with self.assertLogs(
            "sglang.srt.mem_cache.pool_host.group", level="WARNING"
        ) as logs:
            group.release_memory_occupation()
        self.assertIn("DeepSeekV4PagedHostPool", logs.output[0])
        group.resume_memory_occupation()
        self.assertIs(self.host_pool.kv_buffer, original)
        self.assertFalse(group.memory_occupation_released)

    def test_registered_npu_allocator_keeps_host_pool_resident(self):
        group = self._lifecycle_group()
        original = self.host_pool.kv_buffer
        target = "sglang.srt.mem_cache.pool_host.group"
        for backend in (AclHostMemoryBackend(), MemfabricHostMemoryBackend()):
            name = type(backend).__name__
            with (
                self.subTest(backend=name),
                unittest.mock.patch(target + ".is_npu", return_value=True),
                unittest.mock.patch(
                    target + ".get_host_memory_backend",
                    return_value=backend,
                ),
                self.assertLogs(target, level="WARNING") as logs,
            ):
                group.release_memory_occupation()
                self.assertIn(name, logs.output[0])
                group.resume_memory_occupation()
                self.assertIs(self.host_pool.kv_buffer, original)

    @unittest.mock.patch(
        "sglang.srt.mem_cache.pool_host.group.is_npu", return_value=False
    )
    def test_storage_attach_waits_for_host_memory_resume(self, _is_npu):
        group = self._lifecycle_group()
        attachment = unittest.mock.Mock()
        attachment.attach.return_value = (True, "attached")
        cache = SimpleNamespace(
            enable_storage=True,
            cache_controller=SimpleNamespace(mem_pool_host=group),
            _storage_attachment=attachment,
        )
        original = self.host_pool.kv_buffer
        UnifiedRadixCache.release_memory_occupation(cache)
        self.assertIs(self.host_pool.kv_buffer, original)
        cache.enable_storage = False
        UnifiedRadixCache.release_memory_occupation(cache)
        self.assertTrue(group.memory_occupation_released)
        ok, message = UnifiedRadixCache.attach_storage_backend(cache, "file")
        self.assertFalse(ok)
        self.assertIn("Resume", message)
        attachment.attach.assert_not_called()
        UnifiedRadixCache.resume_memory_occupation(cache)
        self.assertFalse(group.memory_occupation_released)
        self.assertEqual(
            UnifiedRadixCache.attach_storage_backend(cache, "file"), (True, "attached")
        )
        attachment.attach.assert_called_once()

    def setUp(self):
        self.page_size = 2
        # Small device pool is enough to construct the host pool.
        self.device_pool = MHATokenToKVPool(
            size=self.page_size * 2,
            page_size=self.page_size,
            dtype=torch.float16,
            head_num=2,
            head_dim=4,
            layer_num=2,
            device="cpu",
            enable_memory_saver=False,
        )
        self.host_pool = MHATokenToKVPoolHost(
            buffer_info=self.device_pool.get_device_pool_infos()[0].buffer_info,
            host_to_device_ratio=2.0,
            host_size=0,
            page_size=self.page_size,
            layout="layer_first",
            pin_memory=False,
            device="cpu",
            allocator_type="default",
            device_capacity_tokens=self.device_pool.size
            if self.device_pool.host_capacity_tokens is None
            else self.device_pool.host_capacity_tokens,
            start_layer=self.device_pool.start_layer,
            end_layer=self.device_pool.end_layer,
            write_back_staging=self.device_pool.hicache_write_back_staging,
        )

    def test_modelslim_release_rebuilds_k_scales(self):
        device = MHATokenToKVPool(
            size=4,
            page_size=2,
            dtype=torch.float16,
            head_num=1,
            head_dim=64,
            layer_num=2,
            device="cpu",
            enable_memory_saver=False,
        )
        pool = NPUModelSlimMXFP8KDynamicVPerChannelHost(
            buffer_info=device.get_device_pool_infos()[0].buffer_info,
            host_to_device_ratio=2,
            host_size=0,
            page_size=2,
            layout="page_first_direct",
            pin_memory=False,
            device="cpu",
            device_capacity_tokens=device.size,
            start_layer=0,
            end_layer=2,
        )
        self.addCleanup(pool.destroy)
        scales = weakref.ref(pool.k_scale_host)
        shape = pool.k_scale_host.shape
        pool.release_memory_occupation()
        self.assertIsNone(scales())
        pool.resume_memory_occupation()
        self.assertEqual(pool.k_scale_host.shape, shape)

    @unittest.mock.patch(
        "sglang.srt.mem_cache.pool_host.group.is_npu", return_value=False
    )
    def test_detached_shm_allocator_keeps_group_resident(self, _is_npu):
        from sglang.srt.mem_cache.pool_host.common import ShmHostTensorAllocator

        group = self._lifecycle_group()
        original = self.host_pool.kv_buffer
        with unittest.mock.patch.object(
            self.host_pool, "allocator", ShmHostTensorAllocator()
        ):
            for _ in range(2):
                with self.assertLogs(
                    "sglang.srt.mem_cache.pool_host.group", level="WARNING"
                ):
                    group.release_memory_occupation()
                self.assertFalse(group.memory_occupation_released)
                group.resume_memory_occupation()
                self.assertIs(self.host_pool.kv_buffer, original)

    def test_mxfp8_release_drops_scale_views_and_rebuilds_them(self):
        scales = tuple(torch.empty((3, 4), dtype=torch.uint8) for _ in range(2))
        info = msgspec.structs.replace(
            self.device_pool.get_device_pool_infos()[0].buffer_info,
            scales=KVScaleBuffers(
                k=scales, v=scales, layout=KVScaleLayout.MXFP8_INTERLEAVED
            ),
        )

        def cpu_staging(pool, *_):
            pool.can_use_write_back_jit = True
            pool.staging_page_capacity = 1

        with (
            unittest.mock.patch.object(
                MHATokenToKVPoolMXFP8Host,
                "_init_write_back_staging_buffers",
                cpu_staging,
            ),
            unittest.mock.patch(
                "sglang.srt.mem_cache.pool_host.mha_mxfp8.can_use_write_back_jit_kernel",
                return_value=True,
            ),
        ):
            pool = MHATokenToKVPoolMXFP8Host(
                info,
                host_to_device_ratio=2,
                host_size=0,
                page_size=self.page_size,
                layout="page_first",
                pin_memory=False,
                device_capacity_tokens=self.device_pool.size,
                start_layer=self.device_pool.start_layer,
                end_layer=self.device_pool.end_layer,
            )
        self.addCleanup(pool.destroy)

        def owner_ref(tensor):
            while tensor._base is not None:
                tensor = tensor._base
            return weakref.ref(tensor)

        owners = [owner_ref(pool.k_scale_host), owner_ref(pool.v_scale_host)]
        pool.release_memory_occupation()
        self.assertIsNone(pool.k_scale_host_layers)
        self.assertIsNone(pool.v_scale_host_layers)
        self.assertTrue(all(ref() is None for ref in owners))
        pool.resume_memory_occupation()
        for views, buffer in (
            (pool.k_scale_host_layers, pool.k_scale_host),
            (pool.v_scale_host_layers, pool.v_scale_host),
        ):
            self.assertEqual(len(views), pool.layer_num)
            self.assertTrue(
                all(
                    view.untyped_storage() is buffer.untyped_storage() for view in views
                )
            )

    def test_resume_samples_all_ranks_before_allocating(self):
        from sglang.srt.constants import GPU_MEMORY_TYPE_KV_CACHE
        from sglang.srt.managers.io_struct import ResumeMemoryOccupationReqInput
        from sglang.srt.managers.scheduler_components import weight_updater as updater

        other = TestHostKVCache()
        other.setUp()
        self.addCleanup(other.host_pool.destroy)
        pools = [self.host_pool, other.host_pool]
        groups = [self._lifecycle_group(), other._lifecycle_group()]
        requested = sum(self.host_pool.get_mapping_lengths())
        available = [base.HICACHE_HOST_MEMORY_RESERVE_BYTES + 2 * requested]
        samples = []

        def sample(**kwargs):
            samples.append(available[0])
            return available[0]

        managers = []
        for pool, group in zip(pools, groups):
            rebuild = pool._rebuild_host_buffers

            def allocate(rebuild=rebuild):
                rebuild()
                available[0] -= requested

            pool._rebuild_host_buffers = allocate
            cache = SimpleNamespace(
                prepare_resume_memory_occupation=group.prepare_resume_memory_occupation,
                resume_memory_occupation=group.resume_memory_occupation,
            )
            managers.append(
                SimpleNamespace(
                    offload_tags={GPU_MEMORY_TYPE_KV_CACHE},
                    _hicache_release_pending=False,
                    memory_saver_adapter=unittest.mock.Mock(enabled=False),
                    scheduler=SimpleNamespace(
                        tree_cache=cache, disaggregation_mode=None
                    ),
                )
            )

        request = ResumeMemoryOccupationReqInput(tags=[GPU_MEMORY_TYPE_KV_CACHE])
        resume = updater.SchedulerWeightUpdaterManager.resume_memory_occupation
        with (
            unittest.mock.patch(
                "sglang.srt.mem_cache.pool_host.group.is_npu", return_value=False
            ),
            unittest.mock.patch.object(
                updater,
                "get_memory",
                return_value=SimpleNamespace(release_hicache=True),
            ),
            updater.get_parallel().override(pp_size=1, attn_dp_enabled=False),
            unittest.mock.patch.object(base, "ranks_per_host", return_value=2),
            unittest.mock.patch.object(
                base, "available_host_memory_bytes", side_effect=sample
            ),
            unittest.mock.patch.object(
                updater, "control_request_all_gather_object"
            ) as gather,
        ):
            for group in groups:
                group.release_memory_occupation()

            # Rank 0 samples, then rank 1 samples and allocates while rank 0
            # waits at the barrier. Rank 0 must keep its earlier budget.
            def peer(error):
                gather.side_effect = lambda error: [error]
                resume(managers[1], request)
                return [error]

            gather.side_effect = peer
            resume(managers[0], request)
            self.assertEqual(
                samples, [base.HICACHE_HOST_MEMORY_RESERVE_BYTES + 2 * requested] * 2
            )
            self.assertEqual(available[0], base.HICACHE_HOST_MEMORY_RESERVE_BYTES)
            self.assertTrue(all(not manager.offload_tags for manager in managers))
            # A repeated request still joins the barrier, without allocating.
            resume(managers[0], request)
            self.assertEqual(gather.call_count, 6)
            self.assertEqual(len(samples), 2)

    def test_resume_scope_checks_whole_group_budget(self):
        group = self._lifecycle_group()
        other = TestHostKVCache()
        other.setUp()
        self.addCleanup(other.host_pool.destroy)
        group.add_entry(
            PoolEntry(
                PoolName.SWA, other.host_pool, other.device_pool, lambda layer: layer
            )
        )
        requested = sum(self.host_pool.get_mapping_lengths())
        with unittest.mock.patch(
            "sglang.srt.mem_cache.pool_host.group.is_npu", return_value=False
        ):
            group.release_memory_occupation()
            with base.host_memory_budget_scope((2 * requested - 1, 0)):
                with self.assertRaisesRegex(ValueError, "Not enough host memory"):
                    group.resume_memory_occupation()
            self.assertIsNotNone(self.host_pool.kv_buffer)
            self.assertIsNone(other.host_pool.kv_buffer)
            group.release_memory_occupation()
            with base.host_memory_budget_scope((2 * requested, 0)):
                group.resume_memory_occupation()
        self.assertIsNotNone(other.host_pool.kv_buffer)
        self.assertEqual(group.available_size(), self.host_pool.size)

    def test_resume_budget_uses_backed_side_pool_of_logical_anchor(self):
        logical = LogicalHostPool(self.host_pool.size, self.page_size)
        group = HostPoolGroup(
            [
                PoolEntry(PoolName.KV, logical, None, lambda layer: layer),
                PoolEntry(
                    PoolName.SWA, self.host_pool, self.device_pool, lambda layer: layer
                ),
            ]
        )
        with unittest.mock.patch(
            "sglang.srt.mem_cache.pool_host.group.is_npu", return_value=False
        ):
            group.release_memory_occupation()
        with unittest.mock.patch(
            "sglang.srt.mem_cache.pool_host.group.host_memory_budget_plain_hugetlb",
            return_value=(1024, 0),
        ) as budget:
            self.assertEqual(group.prepare_resume_memory_occupation(), (1024, 0))
            budget.assert_called_once_with(
                self.host_pool.allocator, torch.device("cpu")
            )
        group.entries = group.entries[:1]
        self.assertIsNone(group.prepare_resume_memory_occupation())

    def test_release_resume_drops_host_views_and_restores_capacity(self):
        """Offloading the pool frees its host buffers; resume restores capacity."""
        import weakref

        buffer = weakref.ref(self.host_pool.kv_buffer)
        self.host_pool.release_memory_occupation()
        # Idempotent: a second release is a no-op, not a double free.
        self.host_pool.release_memory_occupation()
        self.assertIsNone(buffer())
        self.assertIsNone(self.host_pool.kv_buffer)
        self.assertIsNone(self.host_pool.host_kv_data_refs)
        self.assertIsNone(self.host_pool.k_data_refs)
        self.assertEqual(self.host_pool.free_slots.numel(), 0)
        # A flush while offloaded must not expose unbacked slots.
        self.host_pool.clear()
        self.assertEqual(self.host_pool.available_size(), 0)
        self.assertIsNone(self.host_pool.alloc(self.page_size))

        self.host_pool.resume_memory_occupation()
        self.host_pool.resume_memory_occupation()
        self.assertIsNotNone(self.host_pool.kv_buffer)
        self.assertEqual(self.host_pool.available_size(), self.host_pool.size)
        self.assertIsNotNone(self.host_pool.alloc(self.page_size))
        # Views must point into the new buffer, not the freed one.
        self.assertIs(
            self.host_pool.k_data_refs[0].untyped_storage(),
            self.host_pool.kv_buffer.untyped_storage(),
        )

    def test_info_host_does_not_retain_owner_or_rebuild_pointer_tables(self):
        """Host construction preserves physical allocations without retaining pools."""
        import gc
        import weakref

        pool = MHATokenToKVPool(
            size=16,
            page_size=2,
            dtype=torch.float16,
            head_num=1,
            head_dim=4,
            layer_num=2,
            start_layer=7,
            end_layer=9,
            device="cpu",
            enable_memory_saver=False,
        )
        info = pool.get_device_pool_infos()[0]
        self.assertEqual(info.layer_ids, (7, 8))
        pointer_table = pool.k_data_ptrs
        owner = weakref.ref(pool)
        del pool
        gc.collect()
        self.assertIsNone(owner())
        host = MHATokenToKVPoolHost(
            info.buffer_info,
            2,
            0,
            2,
            "layer_first",
            pin_memory=False,
            device_capacity_tokens=8,
            start_layer=7,
            end_layer=9,
        )
        self.addCleanup(host.destroy)
        self.assertIs(host.device_k_data_ptrs, pointer_table)
        self.assertEqual(host.size, 18)
        self.assertIs(host.device_k_buffers[0], info.buffer_info.buffers.k[0])
        self.assertNotIn("device_pool", vars(host))
        self.assertNotIn("mtp_draft_device_pools", vars(host))

    def test_mha_model_layer_ids_follow_hybrid_and_empty_stage(self):
        """Hybrid compact buffer positions must not become model layer IDs."""
        from sglang.srt.mem_cache.memory_pool import HybridLinearKVPool

        for layers in ([7, 12], []):
            root = HybridLinearKVPool(
                size=8,
                page_size=2,
                dtype=torch.float16,
                head_num=1,
                head_dim=4,
                full_attention_layer_ids=layers,
                device="cpu",
                mamba_pool=None,
            )
            info = root.full_kv_pool.get_device_pool_infos()[0]
            self.assertEqual(info.layer_ids, tuple(layers))
            info.buffer_info.validate(layer_ids=info.layer_ids)
            self.assertEqual(len(info.buffer_info.buffers.k), len(layers))

    def test_packed_transfers_use_captured_target_and_draft_buffers(self):
        """Target and draft rows retain their bound destinations during transfer."""

        def copy_rows(*, src_layers, dst_layers, src_indices, dst_indices, page_size):
            for src, dst in zip(src_layers, dst_layers, strict=True):
                dst[dst_indices] = src[src_indices]

        for mla in (False, True):
            with self.subTest(mla=mla):
                pool_type = MLATokenToKVPool if mla else MHATokenToKVPool
                host_type = MLATokenToKVPoolHost if mla else MHATokenToKVPoolHost
                geometry = (
                    dict(kv_lora_rank=2, qk_rope_head_dim=2)
                    if mla
                    else dict(head_num=1, head_dim=4)
                )
                pools = tuple(
                    pool_type(
                        size=4,
                        page_size=2,
                        dtype=torch.float16,
                        layer_num=layers,
                        device="cpu",
                        enable_memory_saver=False,
                        **geometry,
                    )
                    for layers in (2, 1, 1)
                )
                host_inputs = dict(
                    device_capacity_tokens=pools[0].size,
                    start_layer=pools[0].start_layer,
                    end_layer=pools[0].end_layer,
                    draft_buffer_infos=tuple(
                        pool.get_device_pool_infos()[0].buffer_info
                        for pool in pools[1:]
                    ),
                )
                if mla:
                    host_inputs["target_layer_num"] = pools[0].layer_num
                host = host_type(
                    pools[0].get_device_pool_infos()[0].buffer_info,
                    host_to_device_ratio=2,
                    host_size=0,
                    page_size=2,
                    layout="layer_first",
                    pin_memory=False,
                    **host_inputs,
                )
                self.addCleanup(host.destroy)
                names = ("kv_buffer",) if mla else ("k_buffer", "v_buffer")
                buffers = [
                    buffer
                    for name in names
                    for pool in pools
                    for buffer in getattr(pool, name)
                ]
                for value, buffer in enumerate(buffers, 1):
                    buffer.fill_(value)
                source = torch.tensor([2, 3])
                saved = [buffer[source].clone() for buffer in buffers]
                destination = torch.tensor([4, 5])
                host_indices = torch.tensor([0, 1])
                module = "mla" if mla else "mha"
                with unittest.mock.patch(
                    f"sglang.srt.mem_cache.pool_host.{module}.transfer_kv_direct",
                    side_effect=copy_rows,
                    create=True,
                ):
                    with contextlib.ExitStack() as patches:
                        for pool in pools:
                            for name in names:
                                patches.enter_context(
                                    unittest.mock.patch.object(pool, name, None)
                                )
                        host.backup_from_device_all_layer(
                            pools[0], host_indices, source, "direct"
                        )
                        for buffer in buffers:
                            buffer.zero_()
                        for layer in range(4):
                            pool = pools[0] if layer < 2 else pools[layer - 1]
                            host.load_to_device_per_layer(
                                pool,
                                host_indices,
                                destination,
                                layer,
                                "direct",
                                is_draft=layer >= 2,
                            )
                for buffer, expected in zip(buffers, saved, strict=True):
                    torch.testing.assert_close(buffer[destination], expected)
                    self.assertEqual(torch.count_nonzero(buffer[:4]).item(), 0)

    def test_index_k_host_pool_joins_a_host_pool_group(self):
        """Grouping a main KV pool with a K-only index pool raised AttributeError."""
        index_pool = MHATokenToKOnlyPool(
            size=self.page_size * 2,
            page_size=self.page_size,
            dtype=torch.float16,
            head_num=1,
            head_dim=4,
            layer_num=2,
            device="cpu",
            enable_memory_saver=False,
        )
        index_host = MHATokenToKOnlyPoolHost(
            buffer_info=index_pool.get_device_pool_infos()[0].buffer_info,
            anchor_host=self.host_pool,
            layout="layer_first",
            pin_memory=False,
        )
        group = HostPoolGroup(
            [
                PoolEntry(
                    name=PoolName.KV,
                    host_pool=self.host_pool,
                    device_pool=self.device_pool,
                    layer_mapper=lambda layer_id: layer_id,
                    is_primary_index_anchor=True,
                ),
                PoolEntry(
                    name=PoolName.INDEXER,
                    host_pool=index_host,
                    device_pool=index_pool,
                    layer_mapper=lambda layer_id: layer_id,
                ),
            ]
        )
        self.assertFalse(group.can_use_write_back_jit)

    def test_reject_packed_scaled_kv_before_host_allocation(self):
        """Packed target or draft KV previously lost scales and used wrong row bytes."""
        from sglang.srt.layers.quantization.fp4_kv_cache_quant_method import (
            FP4MXBlock16KVCacheMethod,
            NVFP4KVCacheMethod,
        )

        for pool_cls, method in (
            (MHATokenToKVPool, FP4MXBlock16KVCacheMethod()),
            (
                MHATokenToKVPool,
                NVFP4KVCacheMethod(
                    num_layers=1, device="cpu", native_scale_layout=False
                ),
            ),
            (MHATokenToKVPoolFP4, None),
        ):
            pool = pool_cls(
                size=32,
                page_size=16,
                dtype=torch.bfloat16,
                head_num=2,
                head_dim=64,
                layer_num=1,
                device="cpu",
                enable_memory_saver=False,
                enable_alt_stream=False,
                quant_method=method,
            )
            for target, drafts in ((pool, ()), (self.device_pool, (pool,))):
                with self.subTest(
                    pool=type(pool).__name__, method=method, draft=bool(drafts)
                ):
                    with unittest.mock.patch.object(
                        base.HostKVCache,
                        "__init__",
                        side_effect=AssertionError(
                            "unsupported format reached allocation"
                        ),
                    ):
                        with self.assertRaisesRegex(
                            ValueError, "KV scale layout 'token'"
                        ):
                            MHATokenToKVPoolHost(
                                buffer_info=target.get_device_pool_infos()[
                                    0
                                ].buffer_info,
                                host_to_device_ratio=2,
                                host_size=0,
                                page_size=16,
                                layout="layer_first",
                                pin_memory=False,
                                draft_buffer_infos=tuple(
                                    pool.get_device_pool_infos()[0].buffer_info
                                    for pool in drafts
                                ),
                                device_capacity_tokens=target.size
                                if target.host_capacity_tokens is None
                                else target.host_capacity_tokens,
                                start_layer=target.start_layer,
                                end_layer=target.end_layer,
                                write_back_staging=target.hicache_write_back_staging,
                            )

    def test_unscaled_fp8_and_asymmetric_host_capacity(self):
        """The FP4 guard must not reject byte-backed FP8 or asymmetric rows."""
        from sglang.srt.layers.quantization.fp4_kv_cache_quant_method import (
            CPUFP8KVCacheMethod,
        )

        for dtype, method, v_head_dim in (
            (torch.float8_e4m3fn, None, 64),
            (torch.bfloat16, CPUFP8KVCacheMethod(), 64),
            (torch.bfloat16, None, 32),
        ):
            with self.subTest(dtype=dtype, method=method, v_head_dim=v_head_dim):
                pool = MHATokenToKVPool(
                    size=32,
                    page_size=16,
                    dtype=dtype,
                    head_num=2,
                    head_dim=64,
                    v_head_dim=v_head_dim,
                    layer_num=1,
                    device="cpu",
                    enable_memory_saver=False,
                    enable_alt_stream=False,
                    quant_method=method,
                )
                host = get_mha_host_pool_cls(
                    pool.get_device_pool_infos()[0].buffer_info
                )(
                    buffer_info=pool.get_device_pool_infos()[0].buffer_info,
                    device_capacity_tokens=pool.size,
                    start_layer=pool.start_layer,
                    end_layer=pool.end_layer,
                    host_to_device_ratio=2,
                    host_size=0,
                    page_size=16,
                    layout="page_first",
                    pin_memory=False,
                )
                self.addCleanup(host.destroy)
                expected_bytes = sum(
                    buf.numel() * buf.element_size()
                    for buf in (*pool.k_buffer, *pool.v_buffer)
                ) // (pool.size + pool.page_size)
                self.assertEqual(host.get_size_per_token(), expected_bytes)
                if v_head_dim != 64:
                    host.release_memory_occupation()
                    k = torch.empty(32)
                    with (
                        unittest.mock.patch.dict(
                            "sglang.srt.mem_cache.pool_host.mha.ALLOC_MEMORY_FUNCS",
                            {
                                "cpu": unittest.mock.Mock(
                                    side_effect=[k, MemoryError("V buffer")]
                                )
                            },
                        ),
                        unittest.mock.patch.object(host, "pin_memory", True),
                        unittest.mock.patch.object(base, "_is_cuda", True),
                        unittest.mock.patch.object(
                            base, "_cuda_host_unregister"
                        ) as unregister,
                    ):
                        unregister.side_effect = [RuntimeError("unregister K"), None]
                        with self.assertRaisesRegex(
                            RuntimeError, "unregister K"
                        ) as failure:
                            host.resume_memory_occupation()
                        self.assertIsInstance(
                            failure.exception.__context__, MemoryError
                        )
                        self.assertEqual(host.available_size(), 0)
                        host.release_memory_occupation()
                        self.assertEqual(
                            unregister.call_args_list,
                            [unittest.mock.call(k, strict=True)] * 2,
                        )
                    self.assertIsNone(host.kv_buffer)
                    host.resume_memory_occupation()
                    self.assertEqual(host.available_size(), host.logical_size)

    def test_multiple_attention_rows_per_token(self):
        for rows_per_token in (1, 3):
            device_pool = MHATokenToKVPool(
                size=4,
                page_size=self.page_size,
                dtype=torch.float16,
                head_num=2 * rows_per_token,
                head_dim=4,
                layer_num=2,
                device="cpu",
                enable_memory_saver=False,
            )
            # Report logical heads while retaining the wider physical rows.
            device_pool.head_num = 2
            for layout in (
                "layer_first",
                "page_first",
                "page_first_direct",
                "page_head",
            ):
                with self.subTest(rows_per_token=rows_per_token, layout=layout):
                    host_pool = MHATokenToKVPoolHost(
                        buffer_info=device_pool.get_device_pool_infos()[0].buffer_info,
                        host_to_device_ratio=2.0,
                        host_size=0,
                        page_size=self.page_size,
                        layout=layout,
                        pin_memory=False,
                        device_capacity_tokens=device_pool.size
                        if device_pool.host_capacity_tokens is None
                        else device_pool.host_capacity_tokens,
                        start_layer=device_pool.start_layer,
                        end_layer=device_pool.end_layer,
                        write_back_staging=device_pool.hicache_write_back_staging,
                    )
                    device_row = device_pool.k_buffer[0][0]
                    row_bytes = device_row.numel() * device_row.element_size()
                    self.assertEqual(host_pool.element_dim, device_row.numel())
                    self.assertEqual(host_pool.token_stride_size, row_bytes)
                    self.assertEqual(
                        host_pool.size_per_token, 2 * device_pool.layer_num * row_bytes
                    )
                    self.assertEqual(
                        host_pool.kv_buffer.nbytes,
                        host_pool.size * host_pool.size_per_token,
                    )

    def test_double_alloc(self):
        indices = self.host_pool.alloc(4)
        self.assertEqual(len(indices), 4)
        # Mimic bookkeeping corruption: push an already-used slot back to the
        # head of free_slots so the next alloc would hand out an in-use slot.
        leak = torch.tensor([int(indices[0])])
        self.host_pool.free_slots = torch.cat([leak, self.host_pool.free_slots])
        with self.assertRaises(AssertionError) as ctx:
            self.host_pool.alloc(4)
        msg = str(ctx.exception)
        self.assertIn("Double-alloc", msg)
        self.assertIn(f"[{int(leak[0])}]", msg)

    def test_double_free(self):
        indices = self.host_pool.alloc(4)
        self.assertEqual(len(indices), 4)
        self.host_pool.free(indices[:2])
        # indices[1] is double freed.
        with self.assertRaises(AssertionError) as ctx:
            self.host_pool.free(indices[1:])
        msg = str(ctx.exception)
        self.assertIn("Double-free", msg)
        self.assertIn(f"[{int(indices[1])}]", msg)


class TestLazyHostPoolRelease(CustomTestCase):
    @staticmethod
    def _make_mamba_pool():
        pool = MambaPoolHost.__new__(MambaPoolHost)
        pool.size = 8
        pool.page_size = 1
        pool.device = "cpu"
        pool.lock = threading.RLock()
        pool.clear()
        return pool

    @staticmethod
    def _make_deepseek_v4_pool():
        pool = DeepSeekV4PagedHostPool.__new__(DeepSeekV4PagedHostPool)
        pool.size = 8
        pool.slot_page_size = 2
        pool.lock = threading.RLock()
        pool.clear()
        return pool

    @staticmethod
    def _make_logical_pool():
        return LogicalHostPool(size=8, page_size=2)

    @staticmethod
    def _make_transfer_pool(*, page_aligned_only):
        pool = DeepSeekV4PagedHostPool.__new__(DeepSeekV4PagedHostPool)
        pool.pool_name = str(PoolName.DEEPSEEK_V4_C4_INDEXER)
        pool.slot_page_size = 4
        pool.layer_num = 1
        pool.page_aligned_only = page_aligned_only
        pool.device_ptrs = [0]
        pool.data_ptrs = [0]
        return pool

    def _assert_lazy_release(self, pool):
        self.assertEqual(pool.free(torch.empty(0, dtype=torch.int64)), 0)
        self.assertEqual(pool.num_release_slots, 0)
        self.assertEqual(pool.release_slots, [])

        allocated = pool.alloc(6)
        free_slots_before = pool.free_slots

        pool.free(allocated[:2])

        # free() should keep the primary free-list untouched and only record
        # the released chunk for a later merge.
        self.assertIs(pool.free_slots, free_slots_before)
        self.assertEqual(pool.num_release_slots, 2)
        self.assertEqual(len(pool.release_slots), 1)
        self.assertEqual(pool.available_size(), 4)

        # Consume the primary free-list first without merging pending slots.
        self.assertTrue(torch.equal(pool.alloc(2), torch.tensor([6, 7])))
        self.assertEqual(pool.num_release_slots, 2)

        # Once the primary free-list is exhausted, alloc() merges and reuses
        # the pending slots.
        self.assertTrue(torch.equal(pool.alloc(2), torch.tensor([0, 1])))
        self.assertEqual(pool.num_release_slots, 0)
        self.assertEqual(pool.release_slots, [])
        self.assertEqual(pool.available_size(), 0)

        pool.free(torch.tensor([0, 1]))
        pool.clear()
        self.assertEqual(pool.num_release_slots, 0)
        self.assertEqual(pool.release_slots, [])
        self.assertEqual(pool.available_size(), 8)

        # Exercise the general merge path with multiple released chunks.
        allocated = pool.alloc(8)
        pool.free(allocated[:2])
        pool.free(allocated[2:4])
        self.assertEqual(len(pool.release_slots), 2)
        self.assertTrue(torch.equal(pool.alloc(4), torch.tensor([0, 1, 2, 3])))
        self.assertEqual(pool.num_release_slots, 0)
        self.assertEqual(pool.release_slots, [])

    def test_mamba_pool_lazy_release(self):
        self._assert_lazy_release(self._make_mamba_pool())

    def test_mamba_host_preserves_empty_pp_stage(self):
        pool = MambaPool.__new__(MambaPool)
        pool.mamba_layer_ids = []
        pool.mamba_cache = SimpleNamespace(
            temporal=torch.empty((0, 5, 2, 2)),
            conv=[torch.empty((0, 5, 3, 2))],
        )
        pool._slot_siblings = []
        (info,) = pool.get_device_pool_infos()
        info.buffer_info.validate(layer_ids=info.layer_ids)
        host = MambaPoolHost(
            info.buffer_info,
            host_to_device_ratio=2,
            host_size=0,
            device_capacity=4,
            layout="page_first",
            pin_memory=False,
        )
        try:
            self.assertEqual(info.layer_ids, ())
            self.assertEqual(host.num_mamba_layers, 0)
            self.assertEqual(host.size_per_token, 0)
            self.assertEqual(host.size, 9)
            self.assertEqual(host.kv_buffer, [])
        finally:
            host.destroy()

    def test_deepseek_v4_pool_lazy_release(self):
        pool = self._make_deepseek_v4_pool()
        self._assert_lazy_release(pool)

        # Preserve the pool's page-aligned allocation behavior.
        pool.clear()
        self.assertEqual(len(pool.alloc(1)), 2)

    def test_grouped_page_rows_reject_unaligned_transfers(self):
        # FP4 indexer rows group their slots, so a partial page has no
        # well-defined token-granular copy and must not silently fall back.
        pool = self._make_transfer_pool(page_aligned_only=True)
        unaligned = torch.arange(3, dtype=torch.int64)
        with self.assertRaisesRegex(ValueError, "page-aligned"):
            pool.backup_from_device_all_layer(None, unaligned, unaligned, "direct")
        with self.assertRaisesRegex(ValueError, "page-aligned"):
            pool.load_to_device_per_layer(None, unaligned, unaligned, 0, "direct")

    def test_logical_pool_lazy_release(self):
        pool = self._make_logical_pool()
        self._assert_lazy_release(pool)

        # Preserve the logical pool's strict page-alignment checks.
        pool.clear()
        with self.assertRaises(ValueError):
            pool.alloc(1)
        with self.assertRaises(ValueError):
            pool.free(torch.tensor([0]))


class TestHostMemoryBudget(CustomTestCase):
    # Pinned so the two budget reads below see identical free memory; the real
    # psutil value drifts between calls and would flake the equality checks.
    _AVAILABLE = base.HICACHE_HOST_MEMORY_RESERVE_BYTES + 64 * (1024**3)

    def _budget_with_ranks(self, ranks):
        # Deliberate single-accessor stub: isolates the budget math from the
        # topology derivation, which the ranks_per_host case below covers.
        with (
            unittest.mock.patch.object(base, "ranks_per_host", return_value=ranks),
            unittest.mock.patch.object(
                base, "available_host_memory_bytes", return_value=self._AVAILABLE
            ),
            envs.SGLANG_HUGEPAGE_MODE.override("off"),
        ):
            return base.host_memory_preflight().available_bytes

    def test_budget_is_split_across_co_located_ranks(self):
        solo = self._budget_with_ranks(1)
        self.assertEqual(self._budget_with_ranks(4), solo // 4)

    def test_reserve_is_taken_before_the_split(self):
        # Each rank must not get its own copy of the reserve.
        budget = self._budget_with_ranks(8)
        self.assertLessEqual(
            budget * 8, self._AVAILABLE - base.HICACHE_HOST_MEMORY_RESERVE_BYTES
        )

    @staticmethod
    def _hugetlb_allocator(free_bytes):
        return unittest.mock.Mock(
            free_hugetlb_bytes=unittest.mock.Mock(return_value=free_bytes),
            supports_hugetlb=unittest.mock.Mock(return_value=True),
        )

    def _budget_for(
        self, allocator, device, available, ranks=8, mode="prefer", size="2MB"
    ):
        with (
            unittest.mock.patch.object(base, "ranks_per_host", return_value=ranks),
            unittest.mock.patch.object(
                base, "available_host_memory_bytes", return_value=available
            ),
            envs.SGLANG_HUGEPAGE_MODE.override(mode),
            envs.SGLANG_HUGEPAGE_SIZE.override(size),
        ):
            return base.host_memory_preflight(
                allocator=allocator, device=device
            ).available_bytes

    def test_budget_is_the_larger_of_plain_ram_and_the_hugetlb_pool(self):
        # One mapping is served entirely by the hugetlb pool or entirely by
        # plain pages, so the larger of the two is the budget; the reserve is
        # for the OS and applies to plain RAM only.
        gib = 1024**3
        reserve = base.HICACHE_HOST_MEMORY_RESERVE_BYTES
        for hugetlb_free, expected in (
            (96 * gib, 96 * gib // 8),  # the hugetlb pool bounds
            (16 * gib, 64 * gib // 8),  # plain RAM wins
        ):
            with self.subTest(hugetlb_free=hugetlb_free):
                budget = self._budget_for(
                    self._hugetlb_allocator(hugetlb_free),
                    "cuda",
                    available=reserve + 64 * gib,
                )
                self.assertEqual(budget, expected)

    def test_plain_budget_page_alignment(self):
        mib = 1024**2
        reserve = base.HICACHE_HOST_MEMORY_RESERVE_BYTES
        # Only the pool component rounds down to whole pages; plain RAM is
        # handed out unaligned.
        for hugetlb_free, plain, expected in (
            (13 * mib + mib // 2, 4 * mib, 12 * mib),
            (0, 13 * mib + mib // 2, 13 * mib + mib // 2),
        ):
            with self.subTest(hugetlb_free=hugetlb_free):
                budget = self._budget_for(
                    self._hugetlb_allocator(hugetlb_free),
                    "cuda",
                    available=reserve + plain,
                    ranks=1,
                )
                self.assertEqual(budget, expected)
        # A booked plain charge is measured unaligned as well.
        allocator = self._hugetlb_allocator(0)
        with (
            base.host_memory_budget_scope(13 * mib + mib // 2),
            envs.SGLANG_HUGEPAGE_MODE.override("prefer"),
            envs.SGLANG_HUGEPAGE_SIZE.override("2MB"),
        ):
            preflight = base.host_memory_preflight([13 * mib], allocator, "cuda")
            self.assertEqual(preflight.allocation_bytes, 13 * mib)
            self.assertEqual(preflight.available_bytes, 13 * mib + mib // 2)

    def test_allocation_bytes_rounds_each_mapping_on_the_hugetlb_path(self):
        # Two 1.1 GiB mappings reserve 4 pages of a 1 GiB-page pool, not the
        # 3 pages their plain sum suggests: each MAP_HUGETLB mapping rounds up
        # on its own.
        gib = 1024**3
        mapping_lengths = [int(1.1 * gib), int(1.1 * gib)]
        allocator = self._hugetlb_allocator(4 * gib)

        def allocation_bytes():
            return base.host_memory_preflight(
                mapping_lengths, allocator, "cuda"
            ).allocation_bytes

        with (
            envs.SGLANG_HUGEPAGE_MODE.override("prefer"),
            envs.SGLANG_HUGEPAGE_SIZE.override("1GB"),
        ):
            self.assertEqual(allocation_bytes(), 4 * gib)
            # With only 3 GiB of pool left the rounded batch (4 GiB) no longer
            # fits and falls back to its plain sum.
            allocator.free_hugetlb_bytes.return_value = 3 * gib
            self.assertEqual(allocation_bytes(), 2 * int(1.1 * gib))
            # npu pins through torch and never maps MAP_HUGETLB: plain sum.
            self.assertEqual(
                base.host_memory_preflight(
                    mapping_lengths, allocator, "npu"
                ).allocation_bytes,
                2 * int(1.1 * gib),
            )
            # The bookable boundary is this rank's pool share, not the
            # host-wide pool: 2 ranks, an 8 GiB pool and a 6 GiB batch bill
            # plain, which fits the 7 GiB per-rank plain budget.
            allocator.free_hugetlb_bytes.return_value = 8 * gib
            with (
                unittest.mock.patch.object(base, "ranks_per_host", return_value=2),
                unittest.mock.patch.object(
                    base,
                    "available_host_memory_bytes",
                    return_value=base.HICACHE_HOST_MEMORY_RESERVE_BYTES + 14 * gib,
                ),
            ):
                preflight = base.host_memory_preflight([6 * gib], allocator, "cuda")
                self.assertEqual(preflight.allocation_bytes, 6 * gib)
                self.assertEqual(preflight.available_bytes, 7 * gib)
        # Without SGLANG_HUGEPAGE_SIZE there is no page size to round to.
        with envs.SGLANG_HUGEPAGE_SIZE.override(""):
            self.assertEqual(allocation_bytes(), 2 * int(1.1 * gib))
        # mode=off opts out of rounding even with a page size set.
        with (
            envs.SGLANG_HUGEPAGE_MODE.override("off"),
            envs.SGLANG_HUGEPAGE_SIZE.override("1GB"),
        ):
            self.assertEqual(allocation_bytes(), 2 * int(1.1 * gib))

    def test_scope_books_plain_and_hugetlb_buckets_separately(self):
        # Inside a scope a prefer-mode charge books the pool bucket while the
        # rounded batch fits it, and plain RAM once it does not. One mapping
        # draws from one side only, so available_bytes is the larger bucket.
        gib = 1024**3
        half = gib + gib // 2
        allocator = self._hugetlb_allocator(0)  # the live pool is unused here
        with (
            base.host_memory_budget_scope((8 * gib, 3 * gib)),
            envs.SGLANG_HUGEPAGE_MODE.override("prefer"),
            envs.SGLANG_HUGEPAGE_SIZE.override("1GB"),
        ):
            preflight = base.host_memory_preflight([half], allocator, "cuda")
            self.assertEqual(preflight.allocation_bytes, 2 * gib)
            self.assertEqual(preflight.available_bytes, 8 * gib)
            self.assertEqual(
                base.host_memory_preflight(
                    allocator=allocator, device="cuda"
                ).available_bytes,
                8 * gib,
            )
            # The 4 GiB rounded batch exceeds the 1 GiB left in the pool
            # bucket, so it falls back to plain RAM; booking it also closes
            # the pool bucket.
            preflight = base.host_memory_preflight([half, half], allocator, "cuda")
            self.assertEqual(preflight.allocation_bytes, 2 * half)
            self.assertEqual(
                base.host_memory_preflight(
                    allocator=allocator, device="cuda"
                ).available_bytes,
                5 * gib,
            )
            # Plain RAM is the binding bucket for this oversized charge.
            overflow = base.host_memory_preflight([7 * gib], allocator, "cuda")
            self.assertLess(overflow.available_bytes, overflow.allocation_bytes)

    def test_required_mode_uses_only_hugetlb(self):
        gib = 1024**3
        budget = self._budget_for(
            self._hugetlb_allocator(24 * gib),
            "cuda",
            available=1 << 50,
            mode="required",
        )
        self.assertEqual(budget, 24 * gib // 8)
        # 9 MiB of hugetlb across 4 ranks is 2.25 MiB each, but a mapping only
        # ever takes whole 2 MiB pages, so each rank may claim just one page.
        mib = 1024**2
        budget = self._budget_for(
            self._hugetlb_allocator(9 * mib),
            "cuda",
            available=0,
            ranks=4,
            mode="required",
        )
        self.assertEqual(budget, 2 * mib)
        # ... and without a page size it is a configuration error.
        with self.assertRaisesRegex(ValueError, "SGLANG_HUGEPAGE_SIZE"):
            self._budget_for(
                unittest.mock.Mock(
                    supports_hugetlb=unittest.mock.Mock(return_value=True)
                ),
                "cuda",
                available=1 << 50,
                mode="required",
                size="",
            )
        # ... inside a budget scope too, which never samples host availability.
        with (
            base.host_memory_budget_scope(1 << 40),
            envs.SGLANG_HUGEPAGE_MODE.override("required"),
            envs.SGLANG_HUGEPAGE_SIZE.override(""),
        ):
            with self.assertRaisesRegex(ValueError, "SGLANG_HUGEPAGE_SIZE"):
                base.host_memory_preflight([mib], self._hugetlb_allocator(0), "cuda")


class TestHostPoolGroup(CustomTestCase):
    @staticmethod
    def _backup_under_host_pressure(
        order: tuple[PoolName, ...],
    ) -> tuple[list[str], set[str], dict[PoolName, list[int]]]:
        pools = {
            name: LogicalHostPool(2, page_size=1)
            for name in (PoolName.SWA, PoolName.MAMBA)
        }
        leaves: dict[str, dict[PoolName, torch.Tensor]] = {"a": {}, "b": {}}
        for slots in leaves.values():
            for name, pool in pools.items():
                indices = pool.alloc(1)
                assert indices is not None
                slots[name] = indices

        # Independent component evictions can give SWA and Mamba opposite host LRUs.
        lru = {PoolName.SWA: ["a", "b"], PoolName.MAMBA: ["b", "a"]}
        victims: list[str] = []

        def evict(name: PoolName, size: int) -> None:
            for leaf in lru[name]:
                if pools[name].available_size() >= size:
                    break
                if leaf in leaves:
                    victims.append(leaf)
                    # A host-leaf eviction releases every component, not just name.
                    for pool_name, indices in leaves.pop(leaf).items():
                        pools[pool_name].free(indices)

        group = HostPoolGroup(
            [
                PoolEntry(
                    name=name,
                    host_pool=pool,
                    device_pool=None,
                    layer_mapper=lambda layer: layer,
                    host_evict_fn=partial(evict, name),
                )
                for name, pool in pools.items()
            ]
        )
        transfers = [
            PoolTransfer(name=name, device_indices=torch.tensor([0])) for name in order
        ]
        assert group.resolve_host_transfers(transfers) is transfers
        assert tuple(transfer.name for transfer in transfers) == order
        assert len(victims) == 1
        assert all(pool.available_size() == 0 for pool in pools.values())

        allocations = {}
        for transfer in transfers:
            assert transfer.host_indices is not None
            allocations[transfer.name] = transfer.host_indices.tolist()
        return victims, set(leaves), allocations

    def test_host_reclamation_is_independent_of_transfer_order(self):
        # Rust HashMap iteration can deliver these two orders to different TP ranks.
        swa_first = self._backup_under_host_pressure((PoolName.SWA, PoolName.MAMBA))
        mamba_first = self._backup_under_host_pressure((PoolName.MAMBA, PoolName.SWA))
        self.assertEqual(swa_first, mamba_first)

    @staticmethod
    def _group(**sizes):
        return HostPoolGroup(
            [
                PoolEntry(
                    name=PoolName(name),
                    host_pool=LogicalHostPool(size=size, page_size=1),
                    device_pool=None,
                    layer_mapper=lambda layer_id: layer_id,
                    is_primary_index_anchor=name == PoolName.KV.value,
                )
                for name, size in sizes.items()
            ]
        )

    def test_resolve_and_release_multi_pool_allocation(self):
        group = self._group(kv=4, swa=2)
        primary = group.alloc(2)
        transfers = [
            PoolTransfer(name=PoolName.SWA, device_indices=torch.arange(2)),
            PoolTransfer(name=PoolName.INDEXER, indices_from_pool=PoolName.SWA),
        ]

        self.assertIsNotNone(
            group.resolve_host_transfers(
                transfers,
                primary_device_indices=torch.arange(2),
                primary_host_indices=primary,
            )
        )
        self.assertIs(transfers[1].host_indices, transfers[0].host_indices)
        group.free(primary)
        group.release_transfers(transfers)
        self.assertEqual(group.available_size(), 4)
        self.assertEqual(group.available_size(PoolName.SWA), 2)

    def test_resolve_rolls_back_partial_allocation(self):
        group = self._group(kv=4, swa=1, mamba=2)
        transfers = [
            PoolTransfer(name=PoolName.SWA, device_indices=torch.arange(2)),
            PoolTransfer(name=PoolName.MAMBA, device_indices=torch.arange(2)),
        ]

        self.assertIsNone(group.resolve_host_transfers(transfers))
        self.assertIsNone(transfers[0].host_indices)
        self.assertIsNone(transfers[1].host_indices)
        self.assertEqual(group.available_size(PoolName.SWA), 1)
        self.assertEqual(group.available_size(PoolName.MAMBA), 2)

    def test_reclaim_exception_rolls_back_side_allocations(self):
        group = self._group(kv=4, draft=2, mamba=2, swa=1)
        existing = group.alloc(2, pool=PoolName.DRAFT)
        transfers = [
            PoolTransfer(
                name=PoolName.DRAFT,
                device_indices=torch.arange(2),
                host_indices=existing,
            ),
            PoolTransfer(name=PoolName.MAMBA, device_indices=torch.arange(2)),
            PoolTransfer(name=PoolName.SWA, device_indices=torch.arange(2)),
        ]
        failure = RuntimeError("host reclaim failed")
        group.get_entry(PoolName.SWA).host_evict_fn = unittest.mock.Mock(
            side_effect=failure
        )

        with self.assertRaises(RuntimeError) as caught:
            group.resolve_host_transfers(transfers)

        self.assertIs(caught.exception, failure)
        self.assertIs(transfers[0].host_indices, existing)
        self.assertTrue(all(t.host_indices is None for t in transfers[1:]))
        self.assertEqual(group.available_size(PoolName.DRAFT), 0)
        self.assertEqual(group.available_size(PoolName.MAMBA), 2)
        self.assertEqual(group.available_size(PoolName.SWA), 1)

    def test_rollback_drains_allocations_when_free_raises(self):
        group = self._group(kv=4, draft=2, mamba=2, swa=2)
        transfers = [
            PoolTransfer(name=name, device_indices=torch.arange(2))
            for name in (PoolName.DRAFT, PoolName.MAMBA, PoolName.SWA)
        ]
        failure = RuntimeError("host allocation failed")
        cleanup_failure = RuntimeError("host free failed")
        original_free = group.free

        def free(indices, *, pool=None):
            if pool == PoolName.MAMBA:
                raise cleanup_failure
            return original_free(indices, pool=pool)

        with (
            unittest.mock.patch.object(
                group.get_pool(PoolName.SWA), "alloc", side_effect=failure
            ),
            unittest.mock.patch.object(group, "free", side_effect=free) as freed,
            self.assertRaises(RuntimeError) as caught,
        ):
            group.resolve_host_transfers(transfers)

        self.assertIs(caught.exception, failure)
        self.assertIs(caught.exception.__cause__, cleanup_failure)
        self.assertEqual(
            [call.kwargs["pool"] for call in freed.call_args_list],
            [PoolName.MAMBA, PoolName.DRAFT],
        )
        self.assertTrue(all(t.host_indices is None for t in transfers))
        self.assertEqual(group.available_size(PoolName.DRAFT), 2)
        self.assertEqual(group.available_size(PoolName.MAMBA), 0)

    def test_merged_backup_reclaims_full_side_pool(self):
        """A merged backup evicts Full KV and reclaims a full side pool to fit."""
        from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
            HybridCacheController,
        )
        from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
        from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

        group = self._group(kv=4, mamba=2)
        cached_pages = list(group.alloc(4).split(1))
        cached_states = group.alloc(2, pool=PoolName.MAMBA)

        def evict_full(count):
            group.free(torch.cat([cached_pages.pop() for _ in range(count)]))
            return count

        def reclaim_states(count):
            return group.free(cached_states[:count], pool=PoolName.MAMBA)

        state_reclaim = unittest.mock.Mock(side_effect=reclaim_states)
        group.get_entry(PoolName.MAMBA).host_evict_fn = state_reclaim
        controller = HybridCacheController.__new__(HybridCacheController)
        controller.mem_pool_host = group
        controller.write_queue = []
        cache = SimpleNamespace(cache_controller=controller, evict_host=evict_full)

        rows = torch.arange(2)
        state = PoolTransfer(name=PoolName.MAMBA, device_indices=rows)
        host_indices = UnifiedRadixCache._execute_kv_backup(
            cache, -1, rows, {ComponentType.MAMBA: [state]}, [], node_ids=[1, 2]
        )

        self.assertIsNotNone(host_indices)
        state_reclaim.assert_called_once_with(2)
        self.assertEqual(len(cached_pages), 2)
        self.assertEqual(len(controller.write_queue), 1)
        self.assertEqual(controller.write_queue[0].node_ids, [1, 2])
        self.assertEqual(group.available_size(PoolName.KV), 0)
        self.assertEqual(group.available_size(PoolName.MAMBA), 0)

    def test_write_rolls_back_unsubmitted_pools_on_side_allocation_failure(self):
        from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
            HybridCacheController,
        )

        for raises in (False, True):
            with self.subTest(raises=raises):
                group = self._group(kv=4, mamba=2, swa=2)
                controller = HybridCacheController.__new__(HybridCacheController)
                controller.mem_pool_host = group
                controller.write_queue = []
                transfers = [
                    PoolTransfer(name=PoolName.MAMBA, device_indices=torch.arange(2)),
                    PoolTransfer(name=PoolName.SWA, device_indices=torch.arange(2)),
                ]
                failure = RuntimeError("host side-pool allocation failed")
                with (
                    unittest.mock.patch.object(
                        group.get_pool(PoolName.SWA),
                        "alloc",
                        **(
                            {"side_effect": failure}
                            if raises
                            else {"return_value": None}
                        ),
                    ),
                    unittest.mock.patch.object(group, "free", wraps=group.free) as free,
                ):
                    if raises:
                        with self.assertRaises(RuntimeError) as caught:
                            controller.write(torch.arange(2), extra_pools=transfers)
                        self.assertIs(caught.exception, failure)
                    else:
                        self.assertIsNone(
                            controller.write(torch.arange(2), extra_pools=transfers)
                        )
                    self.assertEqual(free.call_count, 2)
                    self.assertEqual(
                        [
                            call.kwargs.get("pool", PoolName.KV)
                            for call in free.call_args_list
                        ],
                        [PoolName.MAMBA, PoolName.KV],
                    )
                self.assertEqual(controller.write_queue, [])
                self.assertTrue(all(t.host_indices is None for t in transfers))
                for name, expected in (
                    (PoolName.KV, 4),
                    (PoolName.MAMBA, 2),
                    (PoolName.SWA, 2),
                ):
                    self.assertEqual(group.available_size(name), expected)

    def test_write_keeps_allocations_after_queue_submission(self):
        from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
            HybridCacheController,
        )

        group = self._group(kv=4, mamba=2)
        controller = HybridCacheController.__new__(HybridCacheController)
        controller.mem_pool_host = group
        controller.write_queue = []
        transfers = [PoolTransfer(name=PoolName.MAMBA, device_indices=torch.arange(2))]
        with unittest.mock.patch.object(group, "free", wraps=group.free) as free:
            primary = controller.write(
                torch.arange(2), extra_pools=transfers, flush=False
            )
            free.assert_not_called()
        self.assertEqual(len(controller.write_queue), 1)
        self.assertIs(controller.write_queue[0].host_indices, primary)
        self.assertIs(controller.write_queue[0].pool_transfers[0], transfers[0])
        self.assertEqual(group.available_size(PoolName.KV), 2)
        self.assertEqual(group.available_size(PoolName.MAMBA), 0)


def _make_indexer_host(pool, anchor, *, packed_draft_device_pools=(), **kwargs):
    from sglang.srt.mem_cache.hybrid_cache.host_pool_config import (
        prepare_host_pool_config,
    )

    config = prepare_host_pool_config(
        root=pool,
        full_layer_mapping={i: i for i in range(pool.layer_num)},
        transfer_layer_id_max=pool.layer_num,
        transfer_page_size=anchor.page_size,
        packed_draft_device_pools=packed_draft_device_pools,
    ).sidecars[0]
    return DSAIndexerPoolHost(
        config.buffer_info,
        layer_mapping=config.device_to_host_layer,
        target_device_layer_num=pool.layer_num,
        num_host_pages=anchor.page_num,
        transfer_page_size=anchor.page_size,
        layout=anchor.layout,
        buffer_device=pool.device,
        dtype=pool.store_dtype,
        layer_sharded=pool.layer_shard_enabled,
        **kwargs,
    )


class TestDSAIndexerPoolInfo(CustomTestCase):
    """Host capacity and compact transfer layers must preserve the device information."""

    def _stub(self):
        pool = object.__new__(DSATokenToKVPool)
        pool.__dict__.update(
            layer_num=5,
            skip_kv_layers=[False] * 5,
            device="cpu",
            layer_shard_enabled=False,
            store_dtype=torch.bfloat16,
            size=64 * 8,
            start_layer=0,
            end_layer=5,
            kv_lora_rank=512,
            qk_rope_head_dim=64,
            index_head_dim=128,
            quant_block_size=128,
            page_size=64,
            index_page_size=64,
            index_kpool=1,
            model_layer_ids=tuple(range(5)),
            kv_buffer=[
                torch.empty((128, 1, 576), dtype=torch.bfloat16) for _ in range(5)
            ],
            kv_cache_dim=576,
            kv_scale_buffer=None,
            dsa_kv_cache_store_fp8=False,
            index_key_cache=SimpleNamespace(
                buffer=[torch.empty((2, 64 * 132), dtype=torch.uint8) for _ in range(5)]
            ),
            skip_topk_layers=[False] * 5,
        )
        pool.data_ptrs = torch.tensor(
            [b.data_ptr() for b in pool.kv_buffer], dtype=torch.uint64
        )
        return pool

    def test_replicated_dcp_preserves_kernel_page_budget_and_native_rows(self):
        """Replicated index storage rows must not inflate the existing host budget."""
        from sglang.srt.mem_cache.hybrid_cache.host_pool_config import (
            prepare_host_pool_config,
        )

        pool = self._stub()
        pool.page_size = 128
        pool.index_page_size = 64
        pool.index_key_cache.buffer = [
            torch.empty((2, 128 * 132), dtype=torch.uint8) for _ in range(5)
        ]
        config = prepare_host_pool_config(
            root=pool,
            full_layer_mapping={i: i for i in range(5)},
            transfer_layer_id_max=5,
            transfer_page_size=128,
        ).sidecars[0]
        host = DSAIndexerPoolHost(
            config.buffer_info,
            layer_mapping=config.device_to_host_layer,
            target_device_layer_num=5,
            num_host_pages=8,
            transfer_page_size=128,
            layout="page_first",
            buffer_device="cpu",
            dtype=pool.store_dtype,
            pin_memory=False,
            is_dummy=True,
        )
        self.addCleanup(host.destroy)
        self.assertEqual(config.buffer_info.page_bytes, 16896)
        self.assertEqual(host.dtype, torch.bfloat16)
        self.assertEqual(host.indexer_dtype, torch.uint8)
        self.assertEqual(host.indexer_page_stride_size, 8448)
        self.assertEqual(host.get_size_per_token(), 66 * 5)
        self.assertIs(
            host.packed_device_index_buffers[0], pool.index_key_cache.buffer[0]
        )
        self.assertEqual(host.get_mapping_lengths(), [9 * 5 * 8448])
        pool.page_size = 512
        with self.assertRaisesRegex(ValueError, "must split over page_size"):
            prepare_host_pool_config(
                root=pool,
                full_layer_mapping={i: i for i in range(5)},
                transfer_layer_id_max=5,
                transfer_page_size=512,
            )

    def test_compact_layers_preserve_host_geometry_and_draft_offsets(self):
        stub = self._stub()
        stub.skip_topk_layers = [False, True, True, False, True]
        anchor = MLATokenToKVPoolHost(
            MLAHostAllocation(
                dtype=stub.store_dtype,
                kv_lora_rank=stub.kv_lora_rank,
                qk_rope_head_dim=stub.qk_rope_head_dim,
                kv_cache_dim=stub.kv_lora_rank + stub.qk_rope_head_dim,
                size_per_token=(stub.kv_lora_rank + stub.qk_rope_head_dim)
                * stub.store_dtype.itemsize
                * stub.layer_num,
            ),
            device_capacity_tokens=stub.size,
            start_layer=stub.start_layer,
            end_layer=stub.end_layer,
            target_layer_num=stub.layer_num,
            host_to_device_ratio=2,
            host_size=0,
            page_size=64,
            layout="page_first",
            pin_memory=False,
        )
        host = _make_indexer_host(stub, anchor, pin_memory=False, is_dummy=True)
        for pool in (anchor, host):
            pool.release_memory_occupation()
            pool.clear()
            self.assertEqual(pool.available_size(), 0)
            with unittest.mock.patch.object(pool, "_rebuild_host_buffers") as rebuild:
                pool.resume_memory_occupation()
                rebuild.assert_not_called()
            self.assertEqual(pool.available_size(), pool.logical_size)
            self.assertIsNone(pool.kv_buffer)
        self.assertEqual(host.layer_num, 2)
        self.assertEqual(host.size, anchor.size)
        self.assertEqual(host.get_size_per_token(), 132 * 2)
        self.assertEqual(host._owned_device_layer_ids(stub), [0, 3])
        self.assertEqual(host._host_layer_index(3), 1)
        self.assertFalse(host._is_device_layer_owned(stub, 1))
        draft = self._stub()
        draft.layer_num = 1
        draft.model_layer_ids = (0,)
        draft.skip_topk_layers = [False]
        draft.kv_cache_dim = stub.kv_cache_dim = 576
        draft.kv_buffer = draft.kv_buffer[:1]
        draft.index_key_cache.buffer = draft.index_key_cache.buffer[:1]
        packed = _make_indexer_host(
            stub,
            anchor,
            packed_draft_device_pools=(draft,),
            pin_memory=False,
            is_dummy=True,
        )
        self.assertEqual(packed._draft_host_layer(5), 2)
        self.assertEqual(packed.get_size_per_token(), 132 * 3)

    def test_kv_sharing_consumers_relocate_without_latent_rows(self):
        """Consumer layers hold 0-row latent placeholders: relocation must move the
        providers' rows around them and still move the index keys."""
        pool = DSATokenToKVPool.__new__(DSATokenToKVPool)
        pool.memory_saver_adapter = TorchMemorySaverAdapter.create(enable=False)
        pool.custom_mem_pool = None
        pool.size, pool.page_size, pool.kv_cache_dim = 6, 2, 3
        pool.store_dtype, pool.device = torch.float32, "cpu"
        pool.layer_num = 3
        pool.skip_kv_layers = [False, True, False]
        pool.index_key_cache = unittest.mock.Mock()

        pool._create_buffers()
        self.assertEqual([buf.shape[0] for buf in pool.kv_buffer], [8, 0, 8])
        for layer, buf in enumerate(pool.kv_buffer):
            buf.copy_(torch.arange(buf.numel()).view_as(buf) + 100 * layer)
        before = [buf.clone() for buf in pool.kv_buffer]

        tgt, src = torch.tensor([5, 6]), torch.tensor([1, 2])
        pool.move_kv_cache(tgt, src)

        for layer in (0, 2):
            expected = before[layer].clone()
            expected[tgt] = before[layer][src]
            torch.testing.assert_close(pool.kv_buffer[layer], expected)
        self.assertEqual(pool.kv_buffer[1].shape[0], 0)
        pool.index_key_cache.move.assert_called_once_with(tgt, src)

    def test_kv_sharing_compacts_mla_and_indexer_layers(self):
        pool = self._stub()
        for i in (2, 4):
            pool.skip_kv_layers[i] = True
            pool.kv_buffer[i] = pool.kv_buffer[i][:0]
            pool.data_ptrs[i] = 0
        for i in (1, 3):
            pool.skip_topk_layers[i] = True
            pool.index_key_cache.buffer[i] = pool.index_key_cache.buffer[i][:0]

        kv, indexer = pool.get_device_pool_infos()
        self.assertEqual(kv.layer_ids, (0, 1, 3))
        self.assertEqual(indexer.layer_ids, (0, 2, 4))
        self.assertEqual(
            kv.buffer_info.data_ptrs.tolist(),
            [pool.kv_buffer[i].data_ptr() for i in kv.layer_ids],
        )

        kwargs = dict(
            host_to_device_ratio=2,
            host_size=0,
            page_size=pool.page_size,
            layout="layer_first",
            pin_memory=False,
            device="cpu",
            device_capacity_tokens=pool.size,
            start_layer=pool.start_layer,
            end_layer=pool.end_layer,
        )
        with self.assertRaisesRegex(ValueError, "target_layer_num=3"):
            MLATokenToKVPoolHost(
                kv.buffer_info, target_layer_num=pool.layer_num, **kwargs
            )

        host = MLATokenToKVPoolHost(kv.buffer_info, target_layer_num=3, **kwargs)
        self.addCleanup(host.destroy)
        self.assertEqual(host.layer_num, 3)


class TestHostPagePadding(CustomTestCase):
    """NIXL under O_DIRECT moves a page_first_direct page in place only if it
    starts on a 4 KiB block and spans whole blocks, so the host pools then lay
    their pages out at a 4 KiB-multiple stride."""

    PAGE_TOKENS = 64
    LAYERS = 3
    KV_PAGE_BYTES = LAYERS * PAGE_TOKENS * 67 * 2  # bf16 rows of 61 + 6: 25,728 B
    INDEX_PAGE_BYTES = LAYERS * PAGE_TOKENS * 132  # fp8 key + fp32 scale: 25,344 B
    PADDED_PAGE_BYTES = 7 * 4096

    def setUp(self):
        env = unittest.mock.patch.dict(
            os.environ, {"SGLANG_HICACHE_NIXL_USE_DIRECT_IO": "1"}
        )
        env.start()
        self.addCleanup(env.stop)

    @staticmethod
    def _published(extra_config):
        """Publish --hicache-storage-backend-extra-config for the pools built here."""
        return get_context().override_server_args(
            hicache_storage_backend_extra_config=(
                None if extra_config is None else json.dumps(extra_config)
            )
        )

    def _host_pools(
        self, allocator_type="nixl", extra_config=None, storage_pages_per_key=1
    ):
        """An MLA KV host pool in page_first_direct and its DSA indexer pool."""
        device = MLATokenToKVPool(
            size=self.PAGE_TOKENS * 4,
            page_size=self.PAGE_TOKENS,
            dtype=torch.bfloat16,
            kv_lora_rank=61,
            qk_rope_head_dim=6,
            layer_num=self.LAYERS,
            device="cpu",
            enable_memory_saver=False,
        )
        index_device = SimpleNamespace(
            layer_num=self.LAYERS,
            device="cpu",
            layer_shard_enabled=False,
            store_dtype=torch.bfloat16,
            start_layer=0,
            end_layer=self.LAYERS,
            index_head_dim=128,
            quant_block_size=128,
            page_size=self.PAGE_TOKENS,
            index_page_size=self.PAGE_TOKENS,
            skip_topk_layers=[False] * self.LAYERS,
            index_k_with_scale_buffer=[
                torch.empty((4, self.PAGE_TOKENS * 132), dtype=torch.uint8)
                for _ in range(self.LAYERS)
            ],
        )
        with self._published(extra_config):
            kv = MLATokenToKVPoolHost(
                device.get_device_pool_infos()[0].buffer_info,
                host_to_device_ratio=2,
                host_size=0,
                page_size=self.PAGE_TOKENS,
                layout="page_first_direct",
                pin_memory=False,
                allocator_type=allocator_type,
                device_capacity_tokens=device.size,
                start_layer=device.start_layer,
                end_layer=device.end_layer,
                target_layer_num=self.LAYERS,
            )
            self.addCleanup(kv.destroy)
            indexer = DSAIndexerPoolHost(
                IndexKeyBufferInfo(
                    page_size=self.PAGE_TOKENS,
                    compress_ratio=1,
                    key_layout=IndexKeyLayout.PAGED_FP8_KEYS_WITH_SCALES,
                    buffers=tuple(index_device.index_k_with_scale_buffer),
                ),
                layer_mapping={i: i for i in range(self.LAYERS)},
                target_device_layer_num=self.LAYERS,
                num_host_pages=kv.page_num,
                transfer_page_size=kv.page_size,
                layout=kv.layout,
                buffer_device=index_device.device,
                dtype=index_device.store_dtype,
                storage_pages_per_key=storage_pages_per_key,
                pin_memory=False,
                allocator_type=allocator_type,
            )
            self.addCleanup(indexer.destroy)
        return kv, indexer

    @staticmethod
    def _raw_pages(buffer, stride_bytes):
        """Every byte of a host buffer, padding included, one row per page."""
        stride = stride_bytes // buffer.element_size()
        return torch.as_strided(buffer, (buffer.shape[0], stride), (stride, 1)).view(
            torch.uint8
        )

    def test_alloc_padded_pages_spaces_pages_by_the_stride(self):
        granularities = []

        def alloc(dims, dtype, registration_granularity_bytes, **kwargs):
            granularities.append(registration_granularity_bytes)
            buffer = torch.zeros(dims, dtype=dtype)
            setattr(
                buffer,
                common._CUDA_HOST_REGISTERED_RANGES_ATTR,
                [(buffer.data_ptr(), buffer.nbytes)],
            )
            return buffer

        pages = common.alloc_padded_pages(
            alloc, (3, 5), page_num=4, page_stride_bytes=64, dtype=torch.float32
        )
        self.assertEqual(pages.shape, (4, 3, 5))
        self.assertEqual(pages.stride(0) * pages.element_size(), 64)
        self.assertEqual(granularities, [64])
        # destroy() unregisters through the view.
        self.assertEqual(
            getattr(pages, common._CUDA_HOST_REGISTERED_RANGES_ATTR),
            [(pages.data_ptr(), 4 * 64)],
        )

    def test_padded_pages_report_their_bytes_at_the_stride(self):
        kv, indexer = self._host_pools()
        pools = (
            ("kv", kv, kv.kv_buffer, self.KV_PAGE_BYTES),
            (
                "indexer",
                indexer,
                indexer.index_k_with_scale_buffer,
                self.INDEX_PAGE_BYTES,
            ),
        )
        for name, host, buffer, page_bytes in pools:
            with self.subTest(pool=name):
                self.assertEqual(host.storage_page_align, 4096)
                self.assertEqual(host.page_stride_bytes, self.PADDED_PAGE_BYTES)
                self.assertTrue(host.is_stride_page_aligned(4096))

                ptrs, sizes = host.get_page_buffer_meta(
                    torch.arange(self.PAGE_TOKENS, 4 * self.PAGE_TOKENS)
                )
                base_ptr = buffer.data_ptr()
                self.assertEqual(
                    ptrs, [base_ptr + p * self.PADDED_PAGE_BYTES for p in (1, 2, 3)]
                )
                self.assertEqual(sizes, [page_bytes] * 3)

                page = host.get_dummy_flat_data_page()
                page.view(torch.uint8).copy_(
                    torch.arange(page_bytes).remainder(251).to(torch.uint8)
                )
                host.set_from_flat_data_page(2 * self.PAGE_TOKENS, page)
                self.assertTrue(
                    torch.equal(host.get_data_page(2 * self.PAGE_TOKENS), page)
                )
                raw = self._raw_pages(buffer, self.PADDED_PAGE_BYTES)
                self.assertTrue(
                    torch.equal(raw[2, :page_bytes], page.view(torch.uint8))
                )
                self.assertEqual(raw[2, page_bytes:].count_nonzero().item(), 0)
                self.assertEqual(raw[[1, 3]].count_nonzero().item(), 0)

    def test_pages_stay_packed_when_a_key_spans_several(self):
        """A replicated DCP index-K key covers storage_pages_per_key pages, which
        reach storage packed, as a bounce slot holds them."""
        _, indexer = self._host_pools(storage_pages_per_key=2)
        buffer = indexer.index_k_with_scale_buffer
        self.assertEqual(indexer.storage_page_align, 1)
        self.assertTrue(buffer.is_contiguous())
        self.assertFalse(indexer.is_stride_page_aligned(4096))

        ptrs, sizes = indexer.get_page_buffer_meta(
            torch.arange(2 * self.PAGE_TOKENS, 6 * self.PAGE_TOKENS)
        )
        self.assertEqual(
            ptrs, [buffer.data_ptr() + p * self.INDEX_PAGE_BYTES for p in (2, 4)]
        )
        self.assertEqual(sizes, [2 * self.INDEX_PAGE_BYTES] * 2)

        page = indexer.get_dummy_flat_data_page()
        self.assertEqual(page.nbytes, 2 * self.INDEX_PAGE_BYTES)
        page.view(torch.uint8).copy_(
            torch.arange(page.nbytes).remainder(251).to(torch.uint8)
        )
        indexer.set_from_flat_data_page(4 * self.PAGE_TOKENS, page)
        self.assertTrue(torch.equal(indexer.get_data_page(4 * self.PAGE_TOKENS), page))
        stored = buffer.view(torch.uint8).flatten()[
            4 * self.INDEX_PAGE_BYTES : 6 * self.INDEX_PAGE_BYTES
        ]
        self.assertTrue(torch.equal(stored, page.view(torch.uint8)))


class TestMLAKvSplitMappingLengths(CustomTestCase):
    """Exercise split MLA host allocation, storage metadata, and transfer views."""

    @staticmethod
    def _pool(
        packed_fp8=False,
        indexer=True,
        index_page_size=16,
        packed_int8=False,
        layout="page_first_kv_split",
        draft_indexer_pools=0,
        draft_index_page_size=None,
    ):
        layer_num = 3
        kv_dtype = torch.int8 if packed_int8 else torch.bfloat16
        index_dtype = torch.int8 if packed_int8 else torch.bfloat16
        scale_dtype = torch.float16 if packed_int8 else torch.float32
        k_width = 528 if packed_int8 else 640
        info = MLABufferInfo(
            buffers=MLASplitBuffers(
                k=torch.empty((0, 1, k_width), dtype=kv_dtype),
                v=torch.empty((0, 1, 0 if packed_int8 else 64), dtype=kv_dtype),
                index_k=torch.empty((2, 0, index_page_size, 1, 128), dtype=index_dtype)
                if indexer
                else None,
                index_scales=torch.empty((2, 0, index_page_size, 1), dtype=scale_dtype)
                if indexer
                else None,
                index_layer_indices=(0, 1) if indexer else (),
                k_width=k_width,
                v_width=0 if packed_int8 else 64,
                index_width=128,
            ),
            data_ptrs=None,
            layer_indices=(0, 1, 2),
            device_layer_num=layer_num,
            page_size=16,
            kv_lora_rank=512,
            qk_rope_head_dim=64,
            kv_cache_dim=k_width if packed_int8 else 576,
            dtype=kv_dtype,
            device=torch.device("cpu"),
            packed_fp8=packed_fp8 or packed_int8,
        )
        drafts = ()
        if draft_indexer_pools:
            native = msgspec.structs.replace(
                info.buffers,
                k=torch.empty((3, 5, 16, 1, 512), dtype=torch.bfloat16),
                v=torch.empty((3, 5, 16, 1, 64), dtype=torch.bfloat16),
                index_k=torch.empty(
                    (2, 5, index_page_size, 1, 128), dtype=torch.bfloat16
                ),
                index_scales=torch.empty(
                    (2, 5, index_page_size, 1), dtype=torch.float32
                ),
                index_layer_indices=(0, 2),
            )
            draft = msgspec.structs.replace(
                native,
                k=native.k[:1].clone(),
                v=native.v[:1].clone(),
                index_k=torch.empty(
                    (1, 5, draft_index_page_size or index_page_size, 1, 128),
                    dtype=torch.bfloat16,
                ),
                index_scales=torch.empty(
                    (1, 5, draft_index_page_size or index_page_size, 1),
                    dtype=torch.float32,
                ),
                index_layer_indices=(0,),
            )
            info = msgspec.structs.replace(
                info, buffers=native, native_buffers=lambda: native
            )
            drafts = tuple(
                msgspec.structs.replace(
                    info,
                    buffers=draft,
                    native_buffers=lambda: draft,
                    layer_indices=(0,),
                    device_layer_num=1,
                )
                for _ in range(draft_indexer_pools)
            )
        return MLATokenToKVPoolHost(
            info,
            draft_buffer_infos=drafts,
            host_to_device_ratio=0,
            host_size=0,
            page_size=16,
            layout=layout,
            pin_memory=False,
            device_capacity_tokens=80,
            start_layer=0,
            end_layer=layer_num,
            target_layer_num=layer_num,
            host_token_capacity=80,
        )

    def test_release_drops_native_npu_bindings_in_both_layouts(self):
        for layout in ("page_first_kv_split", "layer_first_kv_split"):
            with self.subTest(layout=layout):
                pool = self._pool(index_page_size=4, layout=layout)
                self.addCleanup(pool.destroy)
                native = MLASplitBuffers(
                    k=torch.empty((3, 5, 16, 1, 512), dtype=torch.bfloat16),
                    v=torch.empty((3, 5, 16, 1, 64), dtype=torch.bfloat16),
                    index_k=torch.empty((2, 5, 4, 1, 128), dtype=torch.bfloat16),
                    index_scales=torch.empty((2, 5, 4, 1), dtype=torch.float32),
                    index_layer_indices=(0, 1),
                    k_width=512,
                    v_width=64,
                    index_width=128,
                )
                pool._native_buffers = native
                pool._native_infos = [SimpleNamespace(native_buffers=lambda: native)]
                pool._use_npu_transfer_bindings = True
                pool._init_npu_transfer_bindings()

                def owner_ref(tensor):
                    while tensor._base is not None:
                        tensor = tensor._base
                    return weakref.ref(tensor)

                owners = [
                    owner_ref(buffer)
                    for buffer in (
                        pool.k_buffer,
                        pool.v_buffer,
                        pool.index_k_buffer,
                        pool.index_k_scale_buffer,
                    )
                ]
                pool.release_memory_occupation()
                for name in (
                    "_npu_pool_bindings",
                    "_npu_layer_bindings",
                    "_npu_indexer_layer_bindings",
                ):
                    self.assertIsNone(getattr(pool, name), name)
                self.assertTrue(all(ref() is None for ref in owners))
                pool.resume_memory_occupation()
                self.assertIs(
                    pool._npu_layer_bindings[0]["host_k"].untyped_storage(),
                    pool.k_buffer.untyped_storage(),
                )
                backup = pool._npu_pool_bindings[0][5]
                self.assertIs(
                    backup["host_k"].untyped_storage(),
                    pool.index_k_buffer.untyped_storage(),
                )
                self.assertIs(
                    backup["host_index_k_scale"].untyped_storage(),
                    pool.index_k_scale_buffer.untyped_storage(),
                )

    def test_release_resume_rebuilds_kv_split_buffers(self):
        pool = self._pool()
        self.addCleanup(pool.destroy)
        k_buffer = weakref.ref(pool.k_buffer)
        v_buffer = weakref.ref(pool.v_buffer)
        index_buffer = weakref.ref(pool.index_k_buffer)
        self.assertIsNotNone(pool.alloc(16))

        pool.release_memory_occupation()
        self.assertIsNone(k_buffer())
        self.assertIsNone(v_buffer())
        self.assertIsNone(index_buffer())
        self.assertIsNone(pool.data_refs)
        self.assertIsNone(pool.data_ptrs)
        self.assertEqual(pool.available_size(), 0)

        pool.resume_memory_occupation()
        self.assertIsNotNone(pool.k_buffer)
        self.assertIsNotNone(pool.v_buffer)
        self.assertIsNotNone(pool.index_k_buffer)
        self.assertEqual(pool.available_size(), pool.size)
        # The rebuilt per-layer views address the new buffers.
        self.assertTrue(pool.data_refs)
        for view in pool.data_refs:
            self.assertIs(view.untyped_storage(), pool.k_buffer.untyped_storage())
        self.assertIsNotNone(pool.alloc(16))

    def test_npu_draft_indexer_transfer_bindings(self):
        module = "sglang.srt.mem_cache.pool_host.mla"
        indices = torch.arange(16, 32)
        for layout, host_axis, backup_op, load_op in (
            (
                "page_first_kv_split",
                1,
                "transfer_kv_all_layer_kv_split_lf_pf",
                "transfer_kv_per_layer_kv_split_pf_lf",
            ),
            (
                "layer_first_kv_split",
                0,
                "transfer_kv_all_layer_kv_split",
                "transfer_kv_per_layer_kv_split",
            ),
        ):
            for index_page_size in (16, 4):
                with self.subTest(layout=layout, index_page_size=index_page_size):
                    pool = self._pool(
                        layout=layout,
                        index_page_size=index_page_size,
                        draft_indexer_pools=1,
                    )
                    self.addCleanup(pool.destroy)
                    pool._init_npu_transfer_bindings()
                    draft = pool._native_infos[1].buffers
                    _, _, _, draft_key, draft_scale, _ = pool._npu_pool_bindings[1]
                    draft_host = (draft_key, draft_scale)
                    _, _, _, target_key, target_scale, _ = pool._npu_pool_bindings[0]
                    target_buffers = (target_key, target_scale)
                    self.assertEqual(
                        pool.get_mapping_lengths(),
                        [pool.k_buffer.nbytes, pool.v_buffer.nbytes]
                        + [
                            target.nbytes + draft_buffer.nbytes
                            for target, draft_buffer in zip(target_buffers, draft_host)
                        ],
                    )
                    self.assertEqual(pool.index_k_buffer.shape[host_axis], 3)
                    self.assertEqual(pool.index_k_scale_buffer.shape[host_axis], 3)
                    self.assertEqual(target_key.shape[host_axis], 2)
                    self.assertEqual(target_scale.shape[host_axis], 2)
                    pointers, sizes = pool.get_page_buffer_meta(indices)
                    storage_buffers = pool.get_hybrid_pool_buffer()
                    if host_axis == 1:
                        storage_pages = [buf[1] for buf in storage_buffers]
                    else:
                        storage_pages = [
                            layer[1] for buf in storage_buffers for layer in buf
                        ]
                    self.assertEqual(
                        pointers, [page.data_ptr() for page in storage_pages]
                    )
                    self.assertEqual(sizes, [page.nbytes for page in storage_pages])
                    self.assertEqual(
                        sum(sizes), sum(pool.get_mapping_lengths()) // pool.page_num
                    )
                    with (
                        unittest.mock.patch(
                            f"{module}.{backup_op}", create=True
                        ) as backup,
                        unittest.mock.patch(f"{module}.{load_op}", create=True) as load,
                    ):
                        pool.backup_from_device_all_layer(
                            None, indices, indices, "kernel_ascend"
                        )
                        copies_per_pool = 1 if index_page_size == pool.page_size else 2
                        self.assertEqual(backup.call_count, 2 * copies_per_pool)
                        unsharded_args = backup.call_args.kwargs
                        backup.reset_mock()
                        pool._layer_shard_enabled = True
                        pool.backup_from_device_all_layer(
                            None, indices, indices, "kernel_ascend"
                        )
                        self.assertEqual(backup.call_count, 2 * copies_per_pool)
                        pool.load_to_device_per_layer(
                            None, indices, indices, 3, "kernel_ascend", is_draft=True
                        )
                        self.assertEqual(load.call_count, copies_per_pool)
                        key = "index_k" if copies_per_pool == 1 else "k"
                        for args in (
                            unsharded_args,
                            backup.call_args.kwargs,
                            load.call_args.kwargs,
                        ):
                            self.assertEqual(args["page_size"], index_page_size)
                            self.assertEqual(
                                args[f"device_{key}"].data_ptr(),
                                draft.index_k.data_ptr(),
                            )
                            self.assertEqual(
                                args[f"host_{key}"].data_ptr(), draft_host[0].data_ptr()
                            )
                            self.assertEqual(
                                args["host_index_k_scale"].data_ptr(),
                                draft_host[1].data_ptr(),
                            )

    def test_npu_draft_indexers_share_host_allocations(self):
        for layout in ("page_first_kv_split", "layer_first_kv_split"):
            with self.subTest(layout=layout):
                with self.assertRaisesRegex(ValueError, "differs from the target"):
                    self._pool(
                        layout=layout, draft_indexer_pools=1, draft_index_page_size=4
                    )

                pool = self._pool(layout=layout, draft_indexer_pools=2)
                self.addCleanup(pool.destroy)
                pool._init_npu_transfer_bindings()
                shared_buffers = (pool.index_k_buffer, pool.index_k_scale_buffer)
                _, _, _, first_key, first_scale, _ = pool._npu_pool_bindings[1]
                _, _, _, second_key, second_scale, _ = pool._npu_pool_bindings[2]
                self.assertEqual(
                    pool.get_mapping_lengths(),
                    [pool.k_buffer.nbytes, pool.v_buffer.nbytes]
                    + [buffer.nbytes for buffer in shared_buffers],
                )
                for shared, first_draft, second_draft in zip(
                    shared_buffers, (first_key, first_scale), (second_key, second_scale)
                ):
                    storage_ptr = shared.untyped_storage().data_ptr()
                    self.assertEqual(
                        first_draft.untyped_storage().data_ptr(), storage_ptr
                    )
                    self.assertEqual(
                        second_draft.untyped_storage().data_ptr(), storage_ptr
                    )
                    self.assertNotEqual(first_draft.data_ptr(), second_draft.data_ptr())

    def test_kv_split_books_each_buffer_as_its_own_mapping(self):
        rows = 5 * 16
        with self.subTest("k, v and indexer mirrors"):
            pool = self._pool()
            self.addCleanup(pool.destroy)
            self.assertEqual(
                pool.get_mapping_lengths(),
                [
                    rows * 3 * 512 * 2,  # K at kv_lora_rank
                    rows * 3 * 64 * 2,  # V at qk_rope_head_dim
                    rows * 2 * 128 * 2,  # index K
                    rows * 2 * 4,  # FP32 scale mirror
                ],
            )
        with self.subTest("fp8 mirrors the packed k width"):
            pool = self._pool(packed_fp8=True)
            self.addCleanup(pool.destroy)
            self.assertEqual(pool.get_mapping_lengths()[0], rows * 3 * 640 * 2)
        with self.subTest("without indexer mirrors"):
            pool = self._pool(indexer=False)
            self.addCleanup(pool.destroy)
            self.assertEqual(
                pool.get_mapping_lengths(), [rows * 3 * 512 * 2, rows * 3 * 64 * 2]
            )

        with self.subTest("compressed indexer mirrors"):
            compressed = self._pool(index_page_size=4)
            self.addCleanup(compressed.destroy)
            compressed_lengths = compressed.get_mapping_lengths()[-2:]
            self.assertEqual(
                compressed_lengths,
                [
                    buf.numel() * buf.element_size()
                    for buf in (
                        compressed.index_k_buffer,
                        compressed.index_k_scale_buffer,
                    )
                ],
            )

    def test_storage_buffers_cover_every_page_segment(self):
        for packed_fp8 in (False, True):
            for indexer in (False, True):
                with self.subTest(packed_fp8=packed_fp8, indexer=indexer):
                    pool = self._pool(packed_fp8=packed_fp8, indexer=indexer)
                    self.addCleanup(pool.destroy)
                    expected = [pool.kv_buffer]
                    if not packed_fp8:
                        expected.append(pool.v_buffer)
                    if indexer:
                        expected.extend(
                            [pool.index_k_buffer, pool.index_k_scale_buffer]
                        )
                    buffers = pool.get_hybrid_pool_buffer()
                    self.assertEqual(
                        [id(b) for b in buffers], [id(b) for b in expected]
                    )
                    # Check a nonzero page and the final page, including FP32
                    # scale byte sizes. Counting buffers alone misses bad ranges.
                    indices = torch.cat([torch.arange(16, 32), torch.arange(64, 80)])
                    pointers, sizes = pool.get_page_buffer_meta(indices)
                    self.assertEqual(len(pointers), 2 * len(buffers))
                    self.assertEqual(len(sizes), len(pointers))
                    for i, (ptr, size) in enumerate(zip(pointers, sizes)):
                        buf = buffers[i % len(buffers)]
                        self.assertGreaterEqual(ptr, buf.data_ptr())
                        self.assertGreater(size, 0)
                        self.assertLessEqual(
                            ptr + size,
                            buf.data_ptr() + buf.numel() * buf.element_size(),
                        )
                    if indexer:
                        self.assertEqual(pool.index_k_scale_buffer.dtype, torch.float32)
                        self.assertEqual(sizes[len(buffers) - 1], 2 * 16 * 4)

    def test_layer_first_storage_page_matches_page_first_bytes(self):
        pages = [4, 1]
        for packed_fp8, packed_int8 in ((False, False), (True, False), (False, True)):
            for indexer in (False, True):
                with self.subTest(
                    packed_fp8=packed_fp8, packed_int8=packed_int8, indexer=indexer
                ):
                    page_pool, layer_pool = [
                        self._pool(
                            packed_fp8,
                            indexer,
                            index_page_size=4,
                            packed_int8=packed_int8,
                            layout=layout,
                        )
                        for layout in ("page_first_kv_split", "layer_first_kv_split")
                    ]
                    self.addCleanup(page_pool.destroy)
                    self.addCleanup(layer_pool.destroy)
                    source = page_pool.get_hybrid_pool_buffer()
                    target = layer_pool.get_hybrid_pool_buffer()
                    self.assertEqual(
                        layer_pool.get_mapping_lengths(),
                        page_pool.get_mapping_lengths(),
                    )
                    for src, dst in zip(source, target, strict=True):
                        values = (torch.arange(src.numel()) % 251 + 1).reshape(
                            src.shape
                        )
                        src.copy_(values)
                        dst.zero_()

                    indices = torch.cat(
                        [torch.arange(p * 16, (p + 1) * 16) for p in pages]
                    )
                    source_pages = [[b[p] for b in source] for p in pages]
                    target_pages = [
                        [layer[p] for b in target for layer in b] for p in pages
                    ]
                    for pool, segments in (
                        (page_pool, source_pages),
                        (layer_pool, target_pages),
                    ):
                        pointers, sizes = pool.get_page_buffer_meta(indices)
                        self.assertEqual(
                            list(zip(pointers, sizes, strict=True)),
                            [
                                (s.data_ptr(), s.nbytes)
                                for page in segments
                                for s in page
                            ],
                        )

                    for src_page, dst_page in zip(source_pages, target_pages):
                        payload = torch.cat(
                            [s.view(torch.uint8).flatten() for s in src_page]
                        )
                        for dst, chunk in zip(
                            dst_page, payload.split([s.nbytes for s in dst_page])
                        ):
                            dst.view(torch.uint8).flatten().copy_(chunk)
                    for src, dst in zip(source, target, strict=True):
                        self.assertTrue(
                            torch.equal(dst[:, pages], src[pages].transpose(0, 1))
                        )
                        self.assertEqual(dst[:, 0].count_nonzero().item(), 0)


class TestStridedStateDetection(CustomTestCase):
    def test_envelope_strided_slots_are_detected(self):
        num_slots, per_slot, envelope = 6, 4, 10
        raw = torch.zeros(num_slots * envelope)
        view = torch.as_strided(raw, size=(num_slots, per_slot), stride=(envelope, 1))
        self.assertTrue(MambaPoolHost._slots_are_strided(view))


def _mamba_state(layers, slots, strided=False):
    if strided:
        # Slot views into a wider envelope, as unified memory lays them out.
        return MambaStateBufferInfo(
            temporal=torch.randn(layers, slots, 2, 6)[..., :3],
            conv=(torch.randn(layers, slots, 4, 10)[..., :5],),
        )
    return MambaStateBufferInfo(
        temporal=torch.randn(layers, slots, 2, 3),
        conv=(torch.randn(layers, slots, 4, 5),),
    )


class TestMambaXpuBackupDispatch(CustomTestCase):
    """On XPU, transfer_kv_mamba_lf_pf takes one layer-first source tensor."""

    SLOTS = 6

    def _backup(self, mtp_draft_buffer_infos, strided=False, chunk_bytes=None):
        target = _mamba_state(layers=2, slots=self.SLOTS, strided=strided)
        host = MambaPoolHost(
            target,
            host_to_device_ratio=2,
            host_size=0,
            device_capacity=self.SLOTS,
            layout="page_first",
            pin_memory=False,
            mtp_draft_buffer_infos=mtp_draft_buffer_infos,
        )
        sources = []

        def lf_pf(*, src_layers, dst, src_indices, dst_indices, **_):
            # Reference semantics: dst[dst_i, layer, 0] = src_layers[layer][src_i].
            self.assertIsInstance(src_layers, torch.Tensor)
            sources.append(src_layers)
            for layer in range(src_layers.shape[0]):
                dst[dst_indices, layer, 0] = src_layers[layer][src_indices]

        device_indices = torch.tensor([4, 1, 3])
        host_indices = torch.tensor([0, 5, 2])
        with (
            unittest.mock.patch.object(mamba_pool_host, "_use_xpu_mamba_ops", True),
            unittest.mock.patch.object(
                mamba_pool_host,
                "_XPU_STACK_CHUNK_BYTES",
                chunk_bytes or mamba_pool_host._XPU_STACK_CHUNK_BYTES,
            ),
            unittest.mock.patch.object(
                mamba_pool_host, "transfer_kv_mamba_lf_pf", lf_pf, create=True
            ),
        ):
            host.backup_from_device_all_layer(
                None, host_indices, device_indices, "kernel"
            )
        try:
            layers = (target, *mtp_draft_buffer_infos)
            device_temporal = torch.cat([info.temporal for info in layers])
            device_conv = torch.cat([info.conv[0] for info in layers])
            for host_buf, device_buf in (
                (host.temporal_buffer, device_temporal),
                (host.conv_buffer[0], device_conv),
            ):
                for layer in range(device_buf.shape[0]):
                    torch.testing.assert_close(
                        host_buf[host_indices, layer, 0],
                        device_buf[layer][device_indices],
                    )
        finally:
            host.destroy()
        return target, sources

    def test_mtp_draft_layers_are_stacked(self):
        # Draft layers are separate allocations, so src_layers arrives as a list.
        _, sources = self._backup((_mamba_state(layers=1, slots=self.SLOTS),))
        self.assertEqual([tuple(s.shape[:2]) for s in sources], [(3, 3), (3, 3)])

    def test_mtp_draft_layers_with_strided_slots(self):
        # The strided-slot fallback reads `src_layers.device`, so the draft list
        # must already be one tensor when it runs.
        draft = _mamba_state(layers=1, slots=self.SLOTS, strided=True)
        _, sources = self._backup((draft,), strided=True)
        self.assertEqual([tuple(s.shape[:2]) for s in sources], [(3, 3), (3, 3)])

    def test_each_chunk_keeps_its_src_and_dst_slots_paired(self):
        # A 1-byte cap gives one slot per chunk, so a src/dst slice mismatch
        # across chunks lands state in the wrong host slot.
        draft = _mamba_state(layers=1, slots=self.SLOTS)
        _, sources = self._backup((draft,), chunk_bytes=1)
        self.assertEqual([tuple(s.shape[:2]) for s in sources], [(3, 1)] * 6)


class TestMambaHostPoolRelease(CustomTestCase):
    """The Mamba host pool rebuilds its state buffers across an offload."""

    SLOTS = 6

    def test_release_resume_rebuilds_state_buffers(self):
        target = _mamba_state(layers=2, slots=self.SLOTS)
        target = msgspec.structs.replace(
            target,
            extra_checkpoint_buffers=(
                torch.empty(self.SLOTS, 3),
                torch.empty(self.SLOTS, 5),
            ),
        )
        host = MambaPoolHost(
            target,
            host_to_device_ratio=2,
            host_size=0,
            device_capacity=self.SLOTS,
            layout="page_first",
            pin_memory=False,
        )
        self.addCleanup(host.destroy)
        temporal = weakref.ref(host.temporal_buffer)
        conv = weakref.ref(host.conv_buffer[0])
        self.assertIsNotNone(host.alloc(1))

        host.release_memory_occupation()
        host.clear()
        self.assertIsNone(host.alloc(1))
        self.assertIsNone(temporal())
        self.assertIsNone(conv())
        self.assertIsNone(host.kv_buffer)
        self.assertEqual(host.available_size(), 0)

        # Fail at the first convolution or the second extra state.
        for fail_at in (2, 4):
            allocated = []

            def allocate(dims, *, dtype, **kwargs):
                if len(allocated) + 1 == fail_at:
                    raise MemoryError("host buffer")
                allocated.append(torch.empty(dims, dtype=dtype))
                return allocated[-1]

            with (
                self.subTest(fail_at=fail_at),
                unittest.mock.patch.dict(
                    "sglang.srt.mem_cache.pool_host.mamba.ALLOC_MEMORY_FUNCS",
                    {"cpu": allocate},
                ),
                unittest.mock.patch.object(host, "pin_memory", True),
                unittest.mock.patch.object(base, "_is_cuda", True),
                unittest.mock.patch.object(base, "_cuda_host_unregister") as unregister,
            ):
                with self.assertRaisesRegex(MemoryError, "host buffer"):
                    host.resume_memory_occupation()
                self.assertEqual(
                    [id(call.args[0]) for call in unregister.call_args_list],
                    [id(tensor) for tensor in allocated],
                )
            self.assertIsNone(host.temporal_buffer)
            self.assertIsNone(host.slot_state_buffers)
            self.assertEqual(host.available_size(), 0)
        host.resume_memory_occupation()
        self.assertIsNotNone(host.temporal_buffer)
        self.assertIsNotNone(host.conv_buffer[0])
        self.assertIsNotNone(host.kv_buffer)
        self.assertEqual(host.available_size(), host.size)
        self.assertIsNotNone(host.alloc(1))


if __name__ == "__main__":
    unittest.main()
