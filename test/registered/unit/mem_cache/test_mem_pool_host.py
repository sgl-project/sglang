"""Unit tests for host-pool allocation and free-list bookkeeping."""

import contextlib
import json
import os
import sys
import threading
import unittest
import unittest.mock
from functools import partial
from types import SimpleNamespace

import torch

from sglang.srt.environ import envs
from sglang.srt.hf_transformers.mistral_utils import _remap_mistral_dsa_args
from sglang.srt.mem_cache.device_pool_info import (
    IndexKeyBufferInfo,
    IndexKeyLayout,
    MambaStateBufferInfo,
    MLABufferInfo,
    MLASplitBuffers,
)
from sglang.srt.mem_cache.dsa_cache_layer_split import LayerSplitDSATokenToKVPool
from sglang.srt.mem_cache.hicache_storage import PoolName, PoolTransfer
from sglang.srt.mem_cache.kv_cache_configurator import _should_elide_dsa_index_k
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
from sglang.srt.mem_cache.pool_host.common import ALLOC_MEMORY_FUNCS
from sglang.srt.mem_cache.pool_host.dsa import (
    DSAIndexerPoolHost,
)
from sglang.srt.mem_cache.pool_host.mamba import MambaPoolHost
from sglang.srt.mem_cache.pool_host.mha import (
    MHATokenToKOnlyPoolHost,
    MHATokenToKVPoolHost,
    get_mha_host_pool_cls,
)
from sglang.srt.mem_cache.pool_host.mla import MLAHostAllocation, MLATokenToKVPoolHost
from sglang.srt.runtime_context import get_context
from sglang.srt.utils.torch_memory_saver_adapter import TorchMemorySaverAdapter
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=11, suite="base-a-test-cpu")


class TestHostKVCache(CustomTestCase):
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

    def test_direct_page_first_direct_rejects_strided_rows(self):
        device = self.device_pool
        device.k_buffer = [
            torch.empty((buf.shape[0] * 2, *buf.shape[1:]), dtype=buf.dtype)[::2]
            for buf in device.k_buffer
        ]
        device.v_buffer = [
            torch.empty((buf.shape[0] * 2, *buf.shape[1:]), dtype=buf.dtype)[::2]
            for buf in device.v_buffer
        ]
        device._init_data_ptrs_and_strides()
        host = MHATokenToKVPoolHost(
            buffer_info=device.get_device_pool_infos()[0].buffer_info,
            host_to_device_ratio=2.0,
            host_size=0,
            page_size=self.page_size,
            layout="page_first_direct",
            pin_memory=False,
            device="cpu",
            allocator_type="default",
            device_capacity_tokens=device.size,
            start_layer=device.start_layer,
            end_layer=device.end_layer,
        )
        self.addCleanup(host.destroy)
        src = torch.tensor([0, 1])
        host_slots = host.alloc(len(src))
        with self.assertRaisesRegex(NotImplementedError, "direct_lf_pf"):
            host.backup_from_device_all_layer(device, host_slots, src, "direct")
        with self.assertRaisesRegex(NotImplementedError, "direct_pf_lf"):
            host.load_to_device_per_layer(device, host_slots, src, 0, "direct")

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

    def test_free_unallocated(self):
        indices = torch.tensor([1])
        with self.assertRaises(AssertionError) as ctx:
            self.host_pool.free(indices)
        msg = str(ctx.exception)
        self.assertIn("Double-free", msg)
        self.assertIn(f"[{int(indices[0])}]", msg)

    def test_free_after_clear(self):
        indices = self.host_pool.alloc(4)
        self.host_pool.clear()
        with self.assertRaises(AssertionError) as ctx:
            self.host_pool.free(indices)
        msg = str(ctx.exception)
        self.assertIn("Double-free", msg)
        self.assertIn(str(indices.tolist()), msg)

    def test_shm_allocator(self):
        shm_host_pool = MHATokenToKVPoolHost(
            buffer_info=self.device_pool.get_device_pool_infos()[0].buffer_info,
            host_to_device_ratio=2.0,
            host_size=0,
            page_size=self.page_size,
            layout="layer_first",
            pin_memory=False,
            device="cpu",
            allocator_type="shm",
            device_capacity_tokens=self.device_pool.size
            if self.device_pool.host_capacity_tokens is None
            else self.device_pool.host_capacity_tokens,
            start_layer=self.device_pool.start_layer,
            end_layer=self.device_pool.end_layer,
            write_back_staging=self.device_pool.hicache_write_back_staging,
        )
        self.assertIsNotNone(shm_host_pool.fd)
        self.assertGreaterEqual(shm_host_pool.fd, 0)

        indices = shm_host_pool.alloc(4)
        self.assertEqual(len(indices), 4)
        shm_host_pool.free(indices)

    def test_empty_free_keeps_release_list_empty(self):
        self.assertEqual(self.host_pool.free(torch.empty(0, dtype=torch.int64)), 0)
        self.assertEqual(self.host_pool.num_release_slots, 0)
        self.assertEqual(self.host_pool.release_slots, [])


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

    def test_fused_page_rows_keep_token_granular_transfers(self):
        pool = self._make_transfer_pool(page_aligned_only=False)
        unaligned = torch.arange(3, dtype=torch.int64)
        with unittest.mock.patch(
            "sglang.srt.mem_cache.memory_pool_host.transfer_cache_dsv4_mla"
        ) as transfer:
            pool.backup_from_device_all_layer(None, unaligned, unaligned, "direct")
            pool.load_to_device_per_layer(None, unaligned, unaligned, 0, "direct")
        self.assertEqual(transfer.call_count, 2)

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

    def test_ranks_per_host_divides_world_size_by_nodes(self):
        with (
            get_context().override_server_args(nnodes=2, tp_size=16),
            unittest.mock.patch.object(
                torch.distributed, "is_initialized", return_value=True
            ),
        ):
            self.assertEqual(base.ranks_per_host(), 8)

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

    def test_hugetlb_credit_is_gated_off(self):
        # No credit where a mapping cannot take MAP_HUGETLB: npu/musa allocate
        # with torch.empty(pin_memory=True) and never see the allocator, and
        # mode=off opts out entirely.
        gib = 1024**3
        reserve = base.HICACHE_HOST_MEMORY_RESERVE_BYTES
        allocator = self._hugetlb_allocator(96 * gib)
        for device, mode in (
            ("npu", "prefer"),
            ("npu:0", "prefer"),
            (torch.device("xpu"), "prefer"),
            ("cuda", "off"),
        ):
            with self.subTest(device=repr(device), mode=mode):
                budget = self._budget_for(
                    allocator, device, available=reserve + 64 * gib, mode=mode
                )
                self.assertEqual(budget, 64 * gib // 8)
                allocator.free_hugetlb_bytes.assert_not_called()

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

    def test_plain_budget_is_reported_as_is_without_a_hugetlb_pool(self):
        # A host below the reserve keeps its negative budget, and the failure
        # message that shows it, when there is no hugetlb pool to credit.
        gib = 1024**3
        budget = self._budget_for(self._hugetlb_allocator(0), "cuda", available=4 * gib)
        self.assertEqual(
            budget, (4 * gib - base.HICACHE_HOST_MEMORY_RESERVE_BYTES) // 8
        )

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

    def test_required_mode_is_ignored_by_unsupported_allocation_paths(self):
        gib = 1024**3
        reserve = base.HICACHE_HOST_MEMORY_RESERVE_BYTES
        allocator = unittest.mock.Mock(
            free_hugetlb_bytes=unittest.mock.Mock(return_value=96 * gib),
            supports_hugetlb=unittest.mock.Mock(return_value=False),
        )
        with unittest.mock.patch.object(base, "hugepage_size_requested") as parser:
            budget = self._budget_for(
                allocator, "cuda", available=reserve + 64 * gib, mode="required"
            )
            self.assertEqual(budget, 64 * gib // 8)
            parser.assert_not_called()
        allocator.free_hugetlb_bytes.assert_not_called()

    def test_guard_passes_its_allocator_and_device(self):
        device_pool = MHATokenToKVPool(
            size=4,
            page_size=2,
            dtype=torch.float16,
            head_num=2,
            head_dim=4,
            layer_num=2,
            device="cpu",
            enable_memory_saver=False,
        )

        def plain_alloc(dims, dtype, device, pin_memory, allocator, **kwargs):
            return torch.empty(dims, dtype=dtype)

        buffer_info = device_pool.get_device_pool_infos()[0].buffer_info
        with (
            unittest.mock.patch.object(
                base, "host_memory_preflight", return_value=(0, 1024**3)
            ) as budget,
            unittest.mock.patch.dict(ALLOC_MEMORY_FUNCS, {"cpu": plain_alloc}),
        ):
            pool = MHATokenToKVPoolHost(
                buffer_info=buffer_info,
                host_to_device_ratio=2.0,
                host_size=0,
                page_size=2,
                layout="layer_first",
                pin_memory=False,
                device="cpu",
                allocator_type="default",
                device_capacity_tokens=device_pool.size
                if device_pool.host_capacity_tokens is None
                else device_pool.host_capacity_tokens,
                start_layer=device_pool.start_layer,
                end_layer=device_pool.end_layer,
            )
        budget.assert_called_once_with(
            pool.get_mapping_lengths(), pool.allocator, buffer_info.device
        )


class TestHostTensorAllocatorHugetlb(CustomTestCase):
    def test_only_the_mmap_allocator_reports_the_hugetlb_pool(self):
        # Only the base allocate() maps MAP_HUGETLB; an allocator that gets its
        # memory elsewhere must not be credited with a pool it never touches.
        gib = 1024**3

        class Elsewhere(common.HostTensorAllocator):
            def allocate(self, dims, dtype, device):
                raise NotImplementedError

        with unittest.mock.patch.object(
            common, "hugetlb_pool_free_bytes", return_value=4 * gib
        ):
            self.assertEqual(common.HostTensorAllocator().free_hugetlb_bytes(), 4 * gib)
            self.assertEqual(common.HostTensorAllocator.free_hugetlb_bytes(), 4 * gib)
            self.assertEqual(common.ShmHostTensorAllocator().free_hugetlb_bytes(), 0)
            self.assertEqual(Elsewhere().free_hugetlb_bytes(), 0)

        resolve = common.get_allocator_class_from_storage
        self.assertIs(resolve("default"), common.HostTensorAllocator)
        self.assertFalse(resolve("shm").supports_hugetlb())
        for allocator_type, module in (
            ("mooncake", "mooncake.store"),
            ("mori", "mori.umbp"),
        ):
            with (
                self.subTest(allocator_type=allocator_type),
                unittest.mock.patch.dict(sys.modules, {module: None}),
            ):
                self.assertIs(resolve(allocator_type), common.HostTensorAllocator)
                self.assertIs(
                    type(common.get_allocator_from_storage(allocator_type)),
                    common.HostTensorAllocator,
                )

        config = {"tensorcast": {"daemon_address": "tcp://127.0.0.1:1"}}
        with unittest.mock.patch(
            "sglang.srt.runtime_context.get_memory",
            return_value=SimpleNamespace(hicache_storage_backend_extra_config=config),
        ):
            with unittest.mock.patch.dict(sys.modules, {"tensorcast.api.store": None}):
                self.assertIs(resolve("tensorcast"), common.HostTensorAllocator)
            config["tensorcast"]["transfer_mode"] = "scratch"
            self.assertIs(resolve("tensorcast"), common.HostTensorAllocator)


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

    @staticmethod
    def _anchor(stub):
        return MLATokenToKVPoolHost(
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

    def test_host_bytes_match_observed_allocation(self):
        info = self._stub().get_device_pool_infos()[1].buffer_info
        self.assertEqual(info.page_bytes, 8448)

    def test_sharded_rank_without_index_buffers_keeps_remote_callbacks(self):
        from sglang.srt.mem_cache.hybrid_cache.host_pool_config import (
            prepare_host_pool_config,
        )

        pool = self._stub()
        pool.layer_shard_enabled = True
        pool._owned_local_layer_range = lambda: (0, 1)
        pool.skip_topk_layers[0] = True
        pool.index_key_cache.buffer[0] = torch.empty((0, 64 * 132), dtype=torch.uint8)
        config = prepare_host_pool_config(
            root=pool,
            full_layer_mapping={i: i for i in range(5)},
            transfer_layer_id_max=5,
            transfer_page_size=64,
        ).sidecars[0]
        self.assertEqual(config.layer_mapping, {1: 1, 2: 2, 3: 3, 4: 4})
        self.assertEqual(config.device_to_host_layer, {})
        self.assertEqual(config.buffer_info.buffers, ())

    def test_compact_layers_preserve_host_geometry_and_draft_offsets(self):
        stub = self._stub()
        stub.skip_topk_layers = [False, True, True, False, True]
        anchor = self._anchor(stub)
        host = _make_indexer_host(stub, anchor, pin_memory=False, is_dummy=True)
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

    def test_kv_sharing_consumers_keep_their_index_keys_on_host(self):
        """Latent-cache sharing does not imply index-key sharing; dropping a
        consumer's keys on host silently corrupts top-k after a host hit."""
        sharing = (
            ["full"] * 17
            + ["shared", "shared", "full", "full"] * 13
            + ["shared", "shared", "full"]
        )
        kv_sources = [
            35 if layer > 35 and layer % 4 == 3 else layer for layer in range(72)
        ]
        config = _remap_mistral_dsa_args(
            {
                "num_hidden_layers": 72,
                "qk_rope_head_dim": 64,
                "dsa": {"index_topk": 2048, "index_sharing": ",".join(sharing)},
            }
        )
        consumers = [layer for layer, src in enumerate(kv_sources) if src != layer]

        # HiCache keeps the elided device layout that the host pool mirrors.
        override = get_context().override_server_args(enable_hierarchical_cache=True)
        override.install()
        self.addCleanup(override.restore)
        self.assertTrue(_should_elide_dsa_index_k(is_draft_worker=False))

        stub = self._stub()
        stub.layer_num = stub.end_layer = 72
        stub.model_layer_ids = tuple(range(72))
        stub.index_key_cache.buffer = [
            torch.empty((2, 64 * 132), dtype=torch.uint8) for _ in range(72)
        ]
        stub.skip_topk_layers = [p == "S" for p in config["index_topk_pattern"]]
        anchor = self._anchor(stub)
        mirror = _make_indexer_host(stub, anchor, pin_memory=False, is_dummy=True)

        owned = set(mirror._owned_device_layer_ids(stub))
        self.assertEqual(len(owned), 44)
        self.assertLessEqual(set(consumers), owned)
        self.assertEqual(mirror.layer_num, 44)
        self.assertEqual(anchor.layer_num, 72)

    def test_layer_split_kv_sharing_allocates_only_owned_provider_rows(self):
        pool = LayerSplitDSATokenToKVPool.__new__(LayerSplitDSATokenToKVPool)
        pool.start_layer, pool.layer_num = 0, 4
        pool.layer_shard_rank, pool.layer_shard_size = 0, 2
        pool.memory_saver_adapter = TorchMemorySaverAdapter.create(enable=False)
        pool.custom_mem_pool = None
        pool.size, pool.page_size, pool.kv_cache_dim = 6, 2, 3
        pool.store_dtype, pool.device = torch.float32, "cpu"
        pool.skip_kv_layers = [False, True, False, False]

        DSATokenToKVPool._create_buffers(pool)

        self.assertEqual([buf.shape[0] for buf in pool.kv_buffer], [8, 0, 0, 0])

    def test_kv_sharing_consumers_relocate_without_latent_rows(self):
        """Consumer layers hold 0-row latent placeholders: relocation must move the
        providers' rows around them and still move the index keys."""
        pool = DSATokenToKVPool.__new__(DSATokenToKVPool)
        pool.memory_saver_adapter = TorchMemorySaverAdapter.create(enable=False)
        pool.custom_mem_pool = None
        pool.size, pool.page_size, pool.kv_cache_dim = 6, 2, 3
        pool.store_dtype, pool.device = torch.float32, "cpu"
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

    def test_page_align_follows_nixl_o_direct(self):
        posix = {"plugin": {"posix": {"active": True}}}
        obj = {"plugin": {"obj": {"active": True}}}
        cases = [
            ("page_first_direct", "nixl", None, "1", 4096),
            ("page_first_direct", "nixl", posix, "1", 4096),
            ("page_first", "nixl", None, "1", 1),
            ("layer_first", "nixl", None, "1", 1),
            ("page_first_direct", "mooncake", None, "1", 1),
            ("page_first_direct", "nixl", None, "0", 1),
            ("page_first_direct", "nixl", {"use_direct_io": False}, "1", 1),
            # extra_config overrides the environment, as in HiCacheNixl
            ("page_first_direct", "nixl", {"use_direct_io": True}, "0", 4096),
            ("page_first_direct", "nixl", obj, "1", 1),
        ]
        for layout, backend, extra_config, direct_io, expected in cases:
            with (
                self.subTest(
                    layout=layout,
                    backend=backend,
                    extra_config=extra_config,
                    direct_io=direct_io,
                ),
                unittest.mock.patch.dict(
                    os.environ, {"SGLANG_HICACHE_NIXL_USE_DIRECT_IO": direct_io}
                ),
                self._published(extra_config),
            ):
                self.assertEqual(
                    common.get_storage_page_align(layout, backend), expected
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

    def test_pages_stay_packed_without_nixl_o_direct(self):
        for allocator_type, extra_config in (
            ("default", None),
            ("nixl", {"use_direct_io": False}),
        ):
            with self.subTest(allocator_type=allocator_type, extra_config=extra_config):
                kv, indexer = self._host_pools(allocator_type, extra_config)
                self.assertTrue(kv.kv_buffer.is_contiguous())
                self.assertTrue(indexer.index_k_with_scale_buffer.is_contiguous())
                self.assertEqual(kv.page_stride_bytes, self.KV_PAGE_BYTES)
                self.assertEqual(indexer.page_stride_bytes, self.INDEX_PAGE_BYTES)
                self.assertFalse(kv.is_stride_page_aligned(4096))
                self.assertFalse(indexer.is_stride_page_aligned(4096))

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
    """page_first_kv_split books K, V and the indexer mirrors as own mappings."""

    @staticmethod
    def _pool(
        packed_fp8=False, indexer=True, index_page_size=16, layout="page_first_kv_split"
    ):
        layer_num = 3
        info = MLABufferInfo(
            buffers=MLASplitBuffers(
                k=torch.empty((0, 1, 640), dtype=torch.bfloat16),
                v=torch.empty((0, 1, 64), dtype=torch.bfloat16),
                index_k=torch.empty(
                    (2, 0, index_page_size, 1, 128), dtype=torch.bfloat16
                )
                if indexer
                else None,
                index_scales=torch.empty(
                    (2, 0, index_page_size, 1), dtype=torch.float32
                )
                if indexer
                else None,
                index_layer_indices=(0, 1) if indexer else (),
                k_width=640,
                v_width=64,
                index_width=128,
            ),
            data_ptrs=None,
            layer_indices=(0, 1, 2),
            device_layer_num=layer_num,
            page_size=16,
            kv_lora_rank=512,
            qk_rope_head_dim=64,
            kv_cache_dim=576,
            dtype=torch.bfloat16,
            device=torch.device("cpu"),
            packed_fp8=packed_fp8,
        )
        return MLATokenToKVPoolHost(
            info,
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
        for packed_fp8 in (False, True):
            for indexer in (False, True):
                with self.subTest(packed_fp8=packed_fp8, indexer=indexer):
                    page_pool, layer_pool = [
                        self._pool(
                            packed_fp8, indexer, index_page_size=4, layout=layout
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

    def test_storage_buffer_enumeration_filters_optional_buffers(self):
        pool = self._pool()
        self.addCleanup(pool.destroy)
        # Preserve allocator-owned tensors for destroy(); only the accessor's
        # optional views are replaced during this check.
        with (
            unittest.mock.patch.object(pool, "index_k_buffer", None),
            unittest.mock.patch.object(pool, "index_k_scale_buffer", torch.empty(0)),
        ):
            self.assertEqual(
                [id(b) for b in pool.get_hybrid_pool_buffer()],
                [id(pool.kv_buffer), id(pool.v_buffer)],
            )
        for layout in ("layer_first", "page_first", "page_first_direct"):
            with (
                self.subTest(layout=layout),
                unittest.mock.patch.object(pool, "layout", layout),
            ):
                self.assertEqual(
                    [id(b) for b in pool.get_hybrid_pool_buffer()], [id(pool.kv_buffer)]
                )


class TestStridedStateDetection(CustomTestCase):
    def test_contiguous_slots_are_not_strided(self):
        for shape in ((8, 4), (8, 4, 3), (1, 5)):
            with self.subTest(shape=shape):
                self.assertFalse(
                    MambaPoolHost._slots_are_strided(torch.zeros(shape)),
                    "a contiguous slot array must take the direct path",
                )

    def test_envelope_strided_slots_are_detected(self):
        num_slots, per_slot, envelope = 6, 4, 10
        raw = torch.zeros(num_slots * envelope)
        view = torch.as_strided(raw, size=(num_slots, per_slot), stride=(envelope, 1))
        self.assertTrue(MambaPoolHost._slots_are_strided(view))

    def test_empty_tensor_is_not_strided(self):
        self.assertFalse(MambaPoolHost._slots_are_strided(torch.zeros((0, 4))))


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

    def test_target_only_passes_the_device_tensor(self):
        target, sources = self._backup(())
        self.assertIs(sources[0], target.temporal)
        self.assertIs(sources[1], target.conv[0])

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


if __name__ == "__main__":
    unittest.main()
