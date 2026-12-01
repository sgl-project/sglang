"""CPU acceptance tests for hf3fs MLA DCP storage (PR 1).

These tests drive the production backend with real host-pool page collapse,
Hf3fsMockClient file I/O, and Hf3fsLocalMetadataClient. No GPU, 3FS cluster,
or external metadata service is required.
"""

import os
import tempfile
import threading
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.managers.cache_controller import HiCacheController
from sglang.srt.mem_cache.hicache_storage import (
    HiCacheStorageConfig,
    PoolName,
    PoolTransfer,
    l3_page_span,
)
from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
    HybridCacheController,
)
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool, MLATokenToKVPool
from sglang.srt.mem_cache.pool_host import HostPoolGroup, PoolEntry
from sglang.srt.mem_cache.pool_host.dsa import DSAIndexerPoolHost
from sglang.srt.mem_cache.pool_host.mamba import MambaPoolHost
from sglang.srt.mem_cache.pool_host.mha import MHATokenToKVPoolHost
from sglang.srt.mem_cache.pool_host.mla import MLATokenToKVPoolHost
from sglang.srt.mem_cache.storage.hf3fs.mini_3fs_metadata_server import (
    Hf3fsLocalMetadataClient,
)
from sglang.srt.mem_cache.storage.hf3fs.storage_hf3fs import HiCacheHF3FS
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

PHYSICAL_PAGE = 4


def _config(tp_rank=0, *, dcp_size=2, tp_size=None, logical_page_size=None, **kwargs):
    if tp_size is None:
        tp_size = max(4, dcp_size)
    if logical_page_size is None:
        logical_page_size = PHYSICAL_PAGE * dcp_size
    values = dict(
        tp_rank=tp_rank,
        tp_size=tp_size,
        pp_rank=0,
        pp_size=1,
        attn_cp_rank=0,
        attn_cp_size=1,
        is_mla_model=True,
        enable_storage_metrics=False,
        is_page_first_layout=False,
        model_name="org/model-storage-dtype_bfloat16",
        dcp_size=dcp_size,
        dcp_rank=tp_rank % dcp_size,
        logical_page_size=logical_page_size if dcp_size > 1 else None,
    )
    values.update(kwargs)
    return HiCacheStorageConfig(**values)


def _make_mla_host(dcp_rank=0, dcp_size=2, layout="layer_first"):
    device = MLATokenToKVPool(
        size=64,
        page_size=PHYSICAL_PAGE,
        dtype=torch.bfloat16,
        kv_lora_rank=2,
        qk_rope_head_dim=1,
        layer_num=1,
        device="cpu",
        enable_memory_saver=False,
    )
    return MLATokenToKVPoolHost(
        device.get_device_pool_infos()[0].buffer_info,
        host_to_device_ratio=1.0,
        host_size=0,
        page_size=PHYSICAL_PAGE * dcp_size,
        layout=layout,
        pin_memory=False,
        device="cpu",
        dcp_size=dcp_size,
        dcp_rank=dcp_rank,
        device_capacity_tokens=(
            device.size
            if device.host_capacity_tokens is None
            else device.host_capacity_tokens
        ),
        start_layer=device.start_layer,
        end_layer=device.end_layer,
        target_layer_num=device.layer_num,
        layer_shard_enabled=device.layer_shard_enabled,
    )


def _make_mha_host(layout="layer_first"):
    device = MHATokenToKVPool(
        size=64,
        page_size=PHYSICAL_PAGE,
        dtype=torch.bfloat16,
        head_num=2,
        head_dim=2,
        layer_num=1,
        device="cpu",
        enable_memory_saver=False,
        enable_alt_stream=False,
    )
    return MHATokenToKVPoolHost(
        device.get_device_pool_infos()[0].buffer_info,
        host_to_device_ratio=1.0,
        host_size=0,
        page_size=PHYSICAL_PAGE,
        layout=layout,
        pin_memory=False,
        device="cpu",
        device_capacity_tokens=(
            device.size
            if device.host_capacity_tokens is None
            else device.host_capacity_tokens
        ),
        start_layer=device.start_layer,
        end_layer=device.end_layer,
    )


def _make_indexer(anchor, *, replicated=False):
    pool = DSAIndexerPoolHost.__new__(DSAIndexerPoolHost)
    pool.page_size = anchor.page_size
    pool.dcp_size = 1 if replicated else anchor.dcp_size
    pool.dcp_rank = 0 if replicated else anchor.dcp_rank
    pool.storage_pages_per_key = anchor.dcp_size if replicated else 1
    pool.layout = anchor.layout
    pool.size = anchor.logical_size if replicated else anchor.size
    pool.page_num = anchor.page_num * pool.storage_pages_per_key
    pool.layer_num = 1
    pool.indexer_dtype = torch.uint8
    pool.device = "cpu"
    pool.pin_memory = False
    pool.indexer_page_stride_size = 6
    pool.indexer_page_num = (pool.size + pool.page_size - 1) // pool.page_size
    shape = (
        (pool.layer_num, pool.indexer_page_num, 6)
        if pool.layout == "layer_first"
        else (pool.indexer_page_num, pool.layer_num, 1, 6)
    )
    pool.index_k_with_scale_buffer = (
        (torch.arange(torch.Size(shape).numel()) % 251).to(torch.uint8).reshape(shape)
    )
    return pool


def _page_indices(pool, pages):
    span = l3_page_span(pool)
    return torch.cat(
        [torch.arange(page * span, (page + 1) * span) for page in pages]
    ).long()


def _payloads(pool, pages):
    span = l3_page_span(pool)
    return [pool.get_data_page(page * span, flat=True).clone() for page in pages]


class TestHf3fsDcpBase(CustomTestCase):
    def setUp(self):
        self.tmp_obj = tempfile.TemporaryDirectory()
        self.tmp = self.tmp_obj.name
        self.addCleanup(self.tmp_obj.cleanup)

    def _store(self, config, pool, metadata, *, entries=2, file_path=None):
        # Match StorageBackendFactory's production byte geometry. Page-first
        # non-MLA transfers register K and V as separate K-sized components.
        if pool.layout in ("page_first", "page_first_direct"):
            bytes_per_page = pool.get_ksize_per_token() * pool.page_size
        else:
            bytes_per_page = pool.get_size_per_token() * pool.page_size
        if file_path is None:
            file_path = (
                os.path.join(self.tmp, "hicache")
                if config.dcp_size > 1
                else os.path.join(self.tmp, f"hicache.{config.tp_rank}.bin")
            )
        storage_kwargs = {"storage_config": config} if config.dcp_size > 1 else {}
        store = HiCacheHF3FS(
            rank=config.tp_rank,
            file_path=file_path,
            file_size=bytes_per_page * 128,
            numjobs=1,
            bytes_per_page=bytes_per_page,
            entries=entries,
            client_timeout=5,
            dtype=pool.get_dummy_flat_data_page().dtype,
            metadata_client=metadata,
            is_mla_model=config.is_mla_model,
            is_page_first_layout=config.is_page_first_layout,
            use_mock_client=True,
            tp_size=config.tp_size,
            **storage_kwargs,
        )
        self.addCleanup(store.close)
        store.register_mem_pool_host(pool)
        return store

    def _assert_primary_round_trip(self, config, *, entries=2, layout="layer_first"):
        metadata = Hf3fsLocalMetadataClient()
        pages = [0, 2, 1]
        keys = ["zero", "two", "one"]
        source = _make_mla_host(config.dcp_rank, config.dcp_size, layout)
        self.addCleanup(source.destroy)
        expected = _payloads(source, pages)
        writer = self._store(config, source, metadata, entries=entries)
        self.assertEqual(
            writer.batch_set_v1(keys, _page_indices(source, pages)), [True] * 3
        )

        target = _make_mla_host(config.dcp_rank, config.dcp_size, layout)
        self.addCleanup(target.destroy)
        target.kv_buffer.zero_()
        reader = self._store(config, target, metadata, entries=entries)
        self.assertEqual(
            reader.batch_get_v1(keys, _page_indices(target, pages)), [True] * 3
        )
        for actual, wanted in zip(_payloads(target, pages), expected, strict=True):
            torch.testing.assert_close(actual, wanted, rtol=0, atol=0)

    @staticmethod
    def _attach(anchor, entries=(), *, backend="hf3fs", mode="cache"):
        config = _config(anchor.dcp_rank, dcp_size=anchor.dcp_size)
        group = SimpleNamespace(
            entries=list(entries),
            size=anchor.size,
            logical_size=anchor.logical_size,
            layout=anchor.layout,
        )
        cc = HiCacheController.__new__(HiCacheController)
        cc.mem_pool_host = group
        cc.storage_host_pool = anchor
        cc.page_size = anchor.logical_page_size
        cc.enable_storage = False
        cc.host_memory_mode = mode
        cc.storage_stop_event = threading.Event()
        cc._stop_storage_threads = mock.Mock()
        cc._start_storage_threads = mock.Mock()
        cc._create_sync_groups = mock.Mock(return_value=[])
        cc._generate_storage_config = mock.Mock(return_value=config)
        with (
            mock.patch(
                "sglang.srt.managers.cache_controller.get_memory",
                return_value=SimpleNamespace(hicache_storage_key_scheme="rank-suffix"),
            ),
            mock.patch(
                "sglang.srt.managers.cache_controller.get_parallel",
                return_value=SimpleNamespace(attn_dcp_size=anchor.dcp_size),
            ),
            mock.patch("sglang.srt.managers.cache_controller.ensure_native_hash"),
            mock.patch(
                "sglang.srt.mem_cache.storage.StorageBackendFactory.create_backend"
            ) as factory,
        ):
            cc.attach_storage_backend(backend)
        return cc, factory


class TestHf3fsDcpAttach(TestHf3fsDcpBase):
    def test_valid_mla_dcp_attachment(self):
        for layout in ("layer_first", "page_first", "page_first_direct"):
            with self.subTest(layout=layout):
                anchor = _make_mla_host(1, 2, layout)
                self.addCleanup(anchor.destroy)
                cc, factory = self._attach(anchor)
                self.assertTrue(cc.enable_storage)
                factory.assert_called_once()

    def test_pr1_rejects_mamba_draft_and_other_sidecars(self):
        anchor = _make_mla_host(0, 2)
        self.addCleanup(anchor.destroy)
        draft = _make_mla_host(0, 2)
        self.addCleanup(draft.destroy)
        for name, pool in (
            (PoolName.MAMBA, MambaPoolHost.__new__(MambaPoolHost)),
            (PoolName.DRAFT, draft),
            (PoolName.SWA, _make_indexer(anchor)),
            (PoolName.DRAFT_INDEXER, _make_indexer(anchor)),
        ):
            with self.subTest(name=name), self.assertRaises(NotImplementedError):
                self._attach(anchor, [SimpleNamespace(name=name, host_pool=pool)])

    @staticmethod
    def _dynamic_controller(anchor):
        group = HostPoolGroup(
            [
                PoolEntry(
                    name=PoolName.KV,
                    host_pool=anchor,
                    device_pool=SimpleNamespace(),
                    layer_mapper=lambda layer: layer,
                    is_primary_index_anchor=True,
                )
            ]
        )
        controller = HybridCacheController.__new__(HybridCacheController)
        controller.mem_pool_host = group
        controller.storage_host_pool = anchor
        controller.enable_storage = True
        controller.storage_backend = mock.Mock()
        controller.storage_backend_type = "hf3fs"
        controller.extra_host_mem_release_queues = {}
        return controller

    @staticmethod
    def _dynamic_entry(name, pool):
        return PoolEntry(
            name=name,
            host_pool=pool,
            device_pool=SimpleNamespace(),
            layer_mapper=lambda layer: layer,
        )

    def _assert_dynamic_hf3fs_dcp_rejects(self, name, pool):
        anchor = _make_mla_host(0, 2)
        self.addCleanup(anchor.destroy)
        controller = self._dynamic_controller(anchor)
        entry = self._dynamic_entry(name, pool)
        with self.assertRaisesRegex(
            NotImplementedError, "only the INDEXER sidecar pool"
        ):
            controller.register_host_pool_entry(entry)
        self.assertNotIn(name, controller.mem_pool_host.entry_map)
        controller.storage_backend.register_mem_host_pool_v2.assert_not_called()

    def test_dynamic_hf3fs_dcp_registration_rejects_mamba(self):
        pool = MambaPoolHost.__new__(MambaPoolHost)
        pool.can_use_write_back_jit = False
        self._assert_dynamic_hf3fs_dcp_rejects(PoolName.MAMBA, pool)

    def test_dynamic_hf3fs_dcp_registration_rejects_draft(self):
        pool = _make_mla_host(0, 2)
        self.addCleanup(pool.destroy)
        self._assert_dynamic_hf3fs_dcp_rejects(PoolName.DRAFT, pool)

    def test_dynamic_hf3fs_dcp_registration_accepts_indexer(self):
        anchor = _make_mla_host(0, 2)
        self.addCleanup(anchor.destroy)
        controller = self._dynamic_controller(anchor)
        indexer = _make_indexer(anchor, replicated=True)
        indexer.can_use_write_back_jit = False
        entry = self._dynamic_entry(PoolName.INDEXER, indexer)
        controller.register_host_pool_entry(entry)
        self.assertIs(controller.mem_pool_host.get_pool(PoolName.INDEXER), indexer)
        controller.storage_backend.register_mem_host_pool_v2.assert_called_once_with(
            indexer, PoolName.INDEXER
        )

    def test_generic_dcp_guards_remain_fail_closed(self):
        anchor = _make_mla_host(0, 2)
        self.addCleanup(anchor.destroy)
        with self.assertRaisesRegex(NotImplementedError, "buffer_only"):
            self._attach(anchor, mode="buffer_only")
        with self.assertRaisesRegex(NotImplementedError, "storage"):
            self._attach(anchor, backend="nixl")
        anchor.layout = "page_head"
        with self.assertRaisesRegex(NotImplementedError, "generic MLA page layout"):
            self._attach(anchor)
        anchor.layout = "page_first"
        anchor.kv_buffer = None
        with self.assertRaisesRegex(NotImplementedError, "materialized MLA"):
            self._attach(anchor)


class TestHf3fsDcpStorage(TestHf3fsDcpBase):
    def test_dcp1_legacy_rank_namespace_and_round_trip(self):
        metadata = Hf3fsLocalMetadataClient()
        pool = _make_mla_host(0, 1)
        self.addCleanup(pool.destroy)
        page = pool.get_dummy_flat_data_page()
        store = HiCacheHF3FS(
            rank=1,
            file_path=os.path.join(self.tmp, "legacy.0.bin"),
            file_size=page.numel() * page.element_size() * 8,
            numjobs=1,
            bytes_per_page=page.numel() * page.element_size(),
            entries=2,
            client_timeout=5,
            dtype=page.dtype,
            metadata_client=metadata,
            is_mla_model=True,
            use_mock_client=True,
        )
        self.addCleanup(store.close)
        store.register_mem_pool_host(pool)
        self.assertEqual((store.tp_rank, store.rank), (1, 0))
        self.assertTrue(store.skip_backup)
        self.assertIn("0:kv", metadata._metadata)
        self.assertEqual(store.batch_set_v1(["key"], _page_indices(pool, [0])), True)

        writer_config = replace(_config(0, dcp_size=1, tp_size=1), tp_rank=0)
        source = _make_mla_host(0, 1)
        self.addCleanup(source.destroy)
        expected = _payloads(source, [1])[0]
        writer = self._store(writer_config, source, metadata)
        self.assertFalse(writer.skip_backup)
        self.assertEqual(writer.rank, 0)
        self.assertEqual(
            writer.batch_set_v1(["legacy"], _page_indices(source, [1])), [True]
        )
        target = _make_mla_host(0, 1)
        self.addCleanup(target.destroy)
        target.kv_buffer.zero_()
        reader = self._store(writer_config, target, metadata)
        self.assertEqual(
            reader.batch_get_v1(["legacy"], _page_indices(target, [1])), [True]
        )
        torch.testing.assert_close(_payloads(target, [1])[0], expected, rtol=0, atol=0)

    def _assert_dcp1_mha_round_trip(self, layout):
        config = replace(
            _config(0, dcp_size=1, tp_size=2),
            tp_rank=1,
            is_mla_model=False,
            is_page_first_layout=layout == "page_first",
        )
        metadata = Hf3fsLocalMetadataClient()
        pages = [1, 2]
        keys = ["legacy-mha-one", "legacy-mha-two"]
        source = _make_mha_host(layout)
        self.addCleanup(source.destroy)
        expected = _payloads(source, pages)
        writer = self._store(config, source, metadata)
        self.assertEqual((writer.tp_rank, writer.rank), (1, 1))
        self.assertFalse(writer.skip_backup)
        self.assertIn("1:kv", metadata._metadata)
        self.assertEqual(
            writer.mha_zero_copy,
            layout in ("page_first", "page_first_direct"),
        )
        results_per_key = 2 if writer.mha_zero_copy else 1
        self.assertEqual(
            writer.batch_set_v1(keys, _page_indices(source, pages)),
            [True] * (len(keys) * results_per_key),
        )

        target = _make_mha_host(layout)
        self.addCleanup(target.destroy)
        target.kv_buffer.zero_()
        reader = self._store(config, target, metadata)
        self.assertEqual(
            reader.batch_get_v1(keys, _page_indices(target, pages)),
            [True] * len(keys),
        )
        for actual, wanted in zip(_payloads(target, pages), expected, strict=True):
            torch.testing.assert_close(actual, wanted, rtol=0, atol=0)

    def test_dcp1_non_mla_keeps_tp_rank_and_round_trip(self):
        self._assert_dcp1_mha_round_trip("layer_first")

    def test_dcp1_mha_page_first_zero_copy_round_trip(self):
        self._assert_dcp1_mha_round_trip("page_first")

    def test_dcp1_mha_page_first_direct_zero_copy_round_trip(self):
        self._assert_dcp1_mha_round_trip("page_first_direct")

    def test_canonical_shards_and_first_group_writers(self):
        metadata = Hf3fsLocalMetadataClient()
        stores = {}
        pools = {}
        expected = {}
        for rank in range(4):
            config = _config(rank)
            pool = _make_mla_host(rank % 2, 2)
            self.addCleanup(pool.destroy)
            store = self._store(config, pool, metadata)
            stores[rank] = store
            pools[rank] = pool
            self.assertEqual(store.tp_rank, rank)
            self.assertEqual(store.rank, rank % 2)
            self.assertEqual(store.skip_backup, rank >= 2)
            if rank >= 2:
                self.assertEqual(store.file_path, stores[rank % 2].file_path)
                self.assertEqual(store.namespace, stores[rank % 2].namespace)

        for rank in (0, 1):
            pools[rank].kv_buffer.fill_(rank + 1)
            expected[rank] = _payloads(pools[rank], [0])[0]
            self.assertEqual(
                stores[rank].batch_set_v1(["shared"], _page_indices(pools[rank], [0])),
                [True],
            )
        self.assertEqual(len(metadata._metadata), 2)

        for rank in (2, 3):
            before = set(metadata._metadata)
            self.assertEqual(
                stores[rank].batch_set_v1(["shared"], _page_indices(pools[rank], [0])),
                True,
            )
            self.assertEqual(set(metadata._metadata), before)
            pools[rank].kv_buffer.zero_()
            self.assertEqual(
                stores[rank].batch_get_v1(["shared"], _page_indices(pools[rank], [0])),
                [True],
            )
            torch.testing.assert_close(
                _payloads(pools[rank], [0])[0],
                expected[rank % 2],
                rtol=0,
                atol=0,
            )

    def test_identity_separates_model_topology_page_pp_and_cp(self):
        metadata = Hf3fsLocalMetadataClient()
        baseline = _config(0)
        variants = (
            replace(baseline, model_name="org/other-storage-dtype_bfloat16"),
            replace(baseline, tp_size=2),
            replace(baseline, dcp_size=4, dcp_rank=0, logical_page_size=16),
            replace(baseline, logical_page_size=16),
            replace(baseline, pp_rank=1, pp_size=2),
            replace(baseline, attn_cp_rank=1, attn_cp_size=2),
            _config(1),
        )
        identities = set()
        for config in (baseline, *variants):
            pool = _make_mla_host(config.dcp_rank, config.dcp_size)
            self.addCleanup(pool.destroy)
            store = self._store(config, pool, metadata)
            identity = (store.file_path, store.namespace)
            self.assertNotIn(identity, identities)
            identities.add(identity)
            self.assertNotEqual(store.namespace, PoolName.KV)

    def test_flat_primary_round_trip_uses_logical_spans(self):
        for dcp_size in (2, 8):
            for entries in (1, 2):
                with self.subTest(dcp_size=dcp_size, entries=entries):
                    self._assert_primary_round_trip(
                        _config(1, dcp_size=dcp_size), entries=entries
                    )

    def test_zero_copy_primary_round_trip_uses_logical_spans(self):
        for layout in ("page_first", "page_first_direct"):
            with self.subTest(layout=layout):
                self._assert_primary_round_trip(
                    replace(_config(1), is_page_first_layout=layout == "page_first"),
                    layout=layout,
                )

    def test_row_sharded_indexer_round_trip_and_all_pages_query(self):
        config = _config(1)
        metadata = Hf3fsLocalMetadataClient()
        pages = [0, 2]
        keys = ["zero", "two"]
        source = _make_mla_host(1, 2, "page_first")
        indexer = _make_indexer(source)
        expected = _payloads(indexer, pages)
        writer = self._store(config, source, metadata)
        writer.register_mem_host_pool_v2(indexer, PoolName.INDEXER)
        transfer = PoolTransfer(
            name=PoolName.INDEXER,
            keys=keys,
            host_indices=_page_indices(indexer, pages),
        )
        self.assertEqual(
            writer.batch_set_v2([transfer]), {PoolName.INDEXER: [True, True]}
        )

        target = _make_mla_host(1, 2, "page_first")
        target_indexer = _make_indexer(target)
        target_indexer.index_k_with_scale_buffer.zero_()
        reader = self._store(config, target, metadata)
        reader.register_mem_host_pool_v2(target_indexer, PoolName.INDEXER)
        target_transfer = PoolTransfer(
            name=PoolName.INDEXER,
            keys=keys,
            host_indices=_page_indices(target_indexer, pages),
        )
        hit = reader.batch_exists_v2(keys, [target_transfer])
        self.assertEqual(hit.kv_hit_pages, 0)  # KV was intentionally not written.
        writer.batch_set_v1(keys, _page_indices(source, pages))
        hit = reader.batch_exists_v2(keys, [target_transfer])
        self.assertEqual(hit.kv_hit_pages, 2)
        self.assertEqual(hit.extra_pool_hit_pages[PoolName.INDEXER], 2)
        self.assertEqual(
            reader.batch_get_v2([target_transfer]),
            {PoolName.INDEXER: [True, True]},
        )
        for actual, wanted in zip(
            _payloads(target_indexer, pages), expected, strict=True
        ):
            torch.testing.assert_close(actual, wanted, rtol=0, atol=0)

    def test_replicated_indexer_uses_actual_packed_page_bytes(self):
        config = _config(0)
        metadata = Hf3fsLocalMetadataClient()
        pages = [0, 1]
        keys = ["zero", "one"]
        source = _make_mla_host(0, 2)
        indexer = _make_indexer(source, replicated=True)
        expected = _payloads(indexer, pages)
        writer = self._store(config, source, metadata, entries=1)
        writer.register_mem_host_pool_v2(indexer, PoolName.INDEXER)
        ctx = writer._pool_storage_ctx[PoolName.INDEXER]
        self.assertEqual(
            ctx.bytes_per_page,
            indexer.get_dummy_flat_data_page().numel()
            * indexer.get_dummy_flat_data_page().element_size(),
        )
        transfer = PoolTransfer(
            name=PoolName.INDEXER,
            keys=keys,
            host_indices=_page_indices(indexer, pages),
        )
        self.assertEqual(
            writer.batch_set_v2([transfer]), {PoolName.INDEXER: [True, True]}
        )

        target = _make_mla_host(0, 2)
        target_indexer = _make_indexer(target, replicated=True)
        target_indexer.index_k_with_scale_buffer.zero_()
        reader = self._store(config, target, metadata, entries=1)
        reader.register_mem_host_pool_v2(target_indexer, PoolName.INDEXER)
        target_transfer = PoolTransfer(
            name=PoolName.INDEXER,
            keys=keys,
            host_indices=_page_indices(target_indexer, pages),
        )
        self.assertEqual(
            reader.batch_get_v2([target_transfer]),
            {PoolName.INDEXER: [True, True]},
        )
        for actual, wanted in zip(
            _payloads(target_indexer, pages), expected, strict=True
        ):
            torch.testing.assert_close(actual, wanted, rtol=0, atol=0)

    def test_primary_wrong_index_count_raises_before_io(self):
        config = _config(0)
        metadata = Hf3fsLocalMetadataClient()
        pool = _make_mla_host(0, 2)
        store = self._store(config, pool, metadata)
        for method_name in ("batch_set_v1", "batch_get_v1"):
            with self.subTest(method=method_name):
                with mock.patch.object(
                    metadata,
                    "get_page_indices"
                    if method_name == "batch_get_v1"
                    else "reserve_and_allocate_page_indices",
                    wraps=getattr(
                        metadata,
                        "get_page_indices"
                        if method_name == "batch_get_v1"
                        else "reserve_and_allocate_page_indices",
                    ),
                ) as operation:
                    with self.assertRaisesRegex(ValueError, "host_indices"):
                        getattr(store, method_name)(
                            ["a", "b"], _page_indices(pool, [0])
                        )
                    operation.assert_not_called()
        with self.assertRaises(ValueError):
            store.batch_get_v1(["bad"], torch.tensor([1]))

    def test_sidecar_wrong_index_count_raises_before_io(self):
        config = _config(0)
        metadata = Hf3fsLocalMetadataClient()
        pool = _make_mla_host(0, 2)
        indexer = _make_indexer(pool, replicated=True)
        store = self._store(config, pool, metadata)
        store.register_mem_host_pool_v2(indexer, PoolName.INDEXER)
        for name in ("batch_set_v2", "batch_get_v2"):
            transfer = PoolTransfer(
                name=PoolName.INDEXER,
                keys=["a", "b"],
                host_indices=_page_indices(indexer, [0]),
            )
            with (
                self.subTest(method=name),
                self.assertRaisesRegex(ValueError, "host_indices"),
            ):
                getattr(store, name)([transfer])

    def test_model_identity_slash_hyphen_collision_is_prevented(self):
        metadata = Hf3fsLocalMetadataClient()
        config_a = _config(0, model_name="org/model-storage-dtype_bfloat16")
        config_b = _config(0, model_name="org-model-storage-dtype_bfloat16")
        pool_a = _make_mla_host(0, 2)
        self.addCleanup(pool_a.destroy)
        writer = self._store(config_a, pool_a, metadata)
        self.assertEqual(
            writer.batch_set_v1(["shared-model-key"], _page_indices(pool_a, [0])),
            [True],
        )

        pool_b = _make_mla_host(0, 2)
        self.addCleanup(pool_b.destroy)
        reader = self._store(config_b, pool_b, metadata)
        self.assertNotEqual(writer.file_path, reader.file_path)
        self.assertNotEqual(writer.namespace, reader.namespace)
        self.assertEqual(
            reader.batch_get_v1(["shared-model-key"], _page_indices(pool_b, [0])),
            [False],
        )

    def test_primary_bad_page_bytes_release_reserved_pages(self):
        metadata = Hf3fsLocalMetadataClient()
        pool = _make_mla_host(0, 2)
        self.addCleanup(pool.destroy)
        store = self._store(_config(0), pool, metadata)
        rank_meta = metadata._metadata[f"{store.rank}:{store.namespace}"]
        free_before = list(rank_meta.free_pages)
        bad_page = torch.zeros(1, dtype=pool.get_dummy_flat_data_page().dtype)
        with mock.patch.object(store.clients[0], "batch_write") as write:
            with self.assertRaisesRegex(ValueError, "page byte count mismatch"):
                store._batch_set(["bad-page"], [bad_page])
            write.assert_not_called()
        self.assertEqual(rank_meta.free_pages, free_before)
        self.assertFalse(rank_meta.key_to_index)

    def test_sidecar_bad_page_bytes_release_reserved_pages(self):
        metadata = Hf3fsLocalMetadataClient()
        pool = _make_mla_host(0, 2)
        self.addCleanup(pool.destroy)
        indexer = _make_indexer(pool, replicated=True)
        store = self._store(_config(0), pool, metadata)
        store.register_mem_host_pool_v2(indexer, PoolName.INDEXER)
        ctx = store._pool_storage_ctx[PoolName.INDEXER]
        rank_meta = metadata._metadata[f"{store.rank}:{ctx.namespace}"]
        free_before = list(rank_meta.free_pages)
        transfer = PoolTransfer(
            name=PoolName.INDEXER,
            keys=["bad-indexer-page"],
            host_indices=_page_indices(indexer, [0]),
        )
        with mock.patch.object(
            indexer, "get_data_page", return_value=torch.zeros(1, dtype=torch.uint8)
        ):
            with mock.patch.object(ctx.clients[0], "batch_write") as write:
                with self.assertRaisesRegex(ValueError, "page byte count mismatch"):
                    store.batch_set_v2([transfer])
                write.assert_not_called()
        self.assertEqual(rank_meta.free_pages, free_before)
        self.assertFalse(rank_meta.key_to_index)

    def test_mismatched_indices_do_not_release_existing_pages(self):
        metadata = Hf3fsLocalMetadataClient()
        pool = _make_mla_host(0, 2)
        self.addCleanup(pool.destroy)
        store = self._store(_config(0), pool, metadata)
        good_page = pool.get_dummy_flat_data_page()
        self.assertEqual(store._batch_set(["existing"], [good_page]), [True])
        rank_meta = metadata._metadata[f"{store.rank}:{store.namespace}"]
        existing_index = rank_meta.key_to_index["existing"]
        free_before = list(rank_meta.free_pages)
        with mock.patch.object(
            metadata,
            "reserve_and_allocate_page_indices",
            return_value=[(True, existing_index), (False, 123)],
        ):
            self.assertEqual(
                store._batch_set(
                    ["existing", "new-a", "new-b"],
                    [good_page, good_page, good_page],
                ),
                [False, False, False],
            )
        self.assertNotIn(existing_index, rank_meta.free_pages)
        self.assertEqual(rank_meta.free_pages, free_before)
        self.assertEqual(list(rank_meta.key_to_index), ["existing"])

    def test_sidecar_mismatched_indices_release_only_new_pages(self):
        metadata = Hf3fsLocalMetadataClient()
        pool = _make_mla_host(0, 2)
        self.addCleanup(pool.destroy)
        indexer = _make_indexer(pool, replicated=True)
        store = self._store(_config(0), pool, metadata)
        store.register_mem_host_pool_v2(indexer, PoolName.INDEXER)
        ctx = store._pool_storage_ctx[PoolName.INDEXER]
        transfer = PoolTransfer(
            name=PoolName.INDEXER,
            keys=["existing"],
            host_indices=_page_indices(indexer, [0]),
        )
        self.assertEqual(store.batch_set_v2([transfer]), {PoolName.INDEXER: [True]})
        rank_meta = metadata._metadata[f"{store.rank}:{ctx.namespace}"]
        existing_index = rank_meta.key_to_index["existing_indexer"]
        free_before = list(rank_meta.free_pages)
        mismatched = PoolTransfer(
            name=PoolName.INDEXER,
            keys=["existing", "new-a", "new-b"],
            host_indices=_page_indices(indexer, [0, 1, 2]),
        )
        with mock.patch.object(
            metadata,
            "reserve_and_allocate_page_indices",
            return_value=[(True, existing_index), (False, 123)],
        ):
            self.assertEqual(
                store.batch_set_v2([mismatched]),
                {PoolName.INDEXER: [False, False, False]},
            )
        self.assertNotIn(existing_index, rank_meta.free_pages)
        self.assertEqual(rank_meta.free_pages, free_before)
        self.assertEqual(list(rank_meta.key_to_index), ["existing_indexer"])

    def test_mixed_existing_and_new_pages_release_only_new_pages(self):
        metadata = Hf3fsLocalMetadataClient()
        pool = _make_mla_host(0, 2)
        self.addCleanup(pool.destroy)
        store = self._store(_config(0), pool, metadata)
        good_page = pool.get_dummy_flat_data_page()
        self.assertEqual(store._batch_set(["existing"], [good_page]), [True])
        rank_meta = metadata._metadata[f"{store.rank}:{store.namespace}"]
        existing_index = rank_meta.key_to_index["existing"]
        free_before = list(rank_meta.free_pages)
        bad_page = torch.zeros(1, dtype=good_page.dtype)
        with self.assertRaisesRegex(ValueError, "page byte count mismatch"):
            store._batch_set(
                ["existing", "new-good", "new-bad"],
                [good_page, good_page, bad_page],
            )
        self.assertNotIn(existing_index, rank_meta.free_pages)
        self.assertCountEqual(rank_meta.free_pages, free_before)
        self.assertEqual(list(rank_meta.key_to_index), ["existing"])

    def test_noncontiguous_source_releases_reserved_pages(self):
        metadata = Hf3fsLocalMetadataClient()
        pool = _make_mla_host(0, 2)
        self.addCleanup(pool.destroy)
        store = self._store(_config(0), pool, metadata)
        rank_meta = metadata._metadata[f"{store.rank}:{store.namespace}"]
        free_before = list(rank_meta.free_pages)
        good_page = pool.get_dummy_flat_data_page()
        noncontiguous = good_page.clone().reshape(-1, 2).transpose(0, 1)
        self.assertFalse(noncontiguous.is_contiguous())
        with self.assertRaises(AssertionError):
            store._batch_set(["noncontiguous"], [noncontiguous])
        self.assertEqual(rank_meta.free_pages, free_before)
        self.assertFalse(rank_meta.key_to_index)

    def test_sidecar_partial_hit_preserves_target_alignment(self):
        metadata = Hf3fsLocalMetadataClient()
        source = _make_mla_host(0, 2)
        self.addCleanup(source.destroy)
        indexer = _make_indexer(source, replicated=True)
        writer = self._store(_config(0), source, metadata)
        writer.register_mem_host_pool_v2(indexer, PoolName.INDEXER)
        keys = ["hit-a", "hit-b"]
        transfer = PoolTransfer(
            name=PoolName.INDEXER,
            keys=keys,
            host_indices=_page_indices(indexer, [0, 1]),
        )
        self.assertEqual(
            writer.batch_set_v2([transfer]), {PoolName.INDEXER: [True, True]}
        )
        expected_b = _payloads(indexer, [1])[0]

        target = _make_mla_host(0, 2)
        self.addCleanup(target.destroy)
        target_indexer = _make_indexer(target, replicated=True)
        target_indexer.index_k_with_scale_buffer.zero_()
        reader = self._store(_config(0), target, metadata)
        reader.register_mem_host_pool_v2(target_indexer, PoolName.INDEXER)
        target_transfer = PoolTransfer(
            name=PoolName.INDEXER,
            keys=["hit-a", "miss", "hit-b"],
            host_indices=_page_indices(target_indexer, [0, 1, 2]),
        )
        self.assertEqual(
            reader.batch_get_v2([target_transfer]),
            {PoolName.INDEXER: [True, False, True]},
        )
        torch.testing.assert_close(
            _payloads(target_indexer, [2])[0], expected_b, rtol=0, atol=0
        )
        torch.testing.assert_close(
            _payloads(target_indexer, [1])[0],
            torch.zeros_like(expected_b),
            rtol=0,
            atol=0,
        )

    def test_empty_batches_are_noops(self):
        metadata = Hf3fsLocalMetadataClient()
        pool = _make_mla_host(0, 2)
        self.addCleanup(pool.destroy)
        store = self._store(_config(0), pool, metadata)
        rank_meta = metadata._metadata[f"{store.rank}:{store.namespace}"]
        free_before = list(rank_meta.free_pages)
        self.assertEqual(store._batch_set([], []), [])
        self.assertEqual(store.batch_set_v2([]), {})
        self.assertEqual(store.batch_get_v2([]), {})
        self.assertEqual(rank_meta.free_pages, free_before)
        self.assertFalse(rank_meta.key_to_index)


if __name__ == "__main__":
    unittest.main()
