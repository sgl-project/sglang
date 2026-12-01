"""Unit tests for external-linker device pool assembly."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from sglang.srt.mem_cache.hicache_storage import (
    PoolHitPolicy,
    PoolName,
    PoolTransfer,
)
from sglang.srt.mem_cache.hybrid_cache.linker_pool_assembler import (
    DevicePoolEntry,
    DevicePoolGroup,
    _mha_device_pool_entry,
    resolve_hybrid_device_pool_group,
)
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=11, suite="base-a-test-cpu")


class TestDevicePoolEntry(CustomTestCase):
    def test_sparse_multi_component_layer_ranges(self):
        k0 = torch.zeros((8, 3), dtype=torch.uint8)
        k2 = torch.zeros((8, 5), dtype=torch.uint8)
        v0 = torch.zeros((8, 7), dtype=torch.uint8)
        v2 = torch.zeros((8, 11), dtype=torch.uint8)
        pool = DevicePoolEntry(
            name=PoolName.KV,
            indices_from_pool=PoolName.KV,
            device_pool=None,
            components=[[k0, k2], [v0, v2]],
            layer_mapping={0: 0, 2: 1},
            page_size=2,
            rows_are_pages=False,
            packed=False,
        )

        indices = torch.tensor([0, 1, 4, 5])
        locations = pool.prepare_locations(indices)
        self.assertEqual(locations, [0, 4])
        pointers, sizes = pool.get_page_buffer_meta(indices)
        self.assertEqual(
            pointers,
            [
                buffer[row].data_ptr()
                for row in locations
                for buffer in (k0, k2, v0, v2)
            ],
        )
        self.assertEqual(sizes, [6, 10, 14, 22] * 2)
        self.assertIsNone(pool.get_prepared_layer_range_meta(locations, 1))

        pointers, sizes, offsets = pool.get_prepared_layer_range_meta(locations, 2)
        self.assertEqual(
            pointers,
            [
                [k2[0].data_ptr()],
                [v2[0].data_ptr()],
                [k2[4].data_ptr()],
                [v2[4].data_ptr()],
            ],
        )
        self.assertEqual(sizes, [[10], [22], [10], [22]])
        self.assertEqual(offsets, [[6], [14], [6], [14]])

        # One grouped read carries every mapped layer of a component item.
        pointers, sizes, offsets = pool.get_prepared_layers_range_meta(
            locations, range(3)
        )
        self.assertEqual(
            pointers,
            [
                [k0[0].data_ptr(), k2[0].data_ptr()],
                [v0[0].data_ptr(), v2[0].data_ptr()],
                [k0[4].data_ptr(), k2[4].data_ptr()],
                [v0[4].data_ptr(), v2[4].data_ptr()],
            ],
        )
        self.assertEqual(sizes, [[6, 10], [14, 22]] * 2)
        self.assertEqual(offsets, [[0, 6], [0, 14]] * 2)
        self.assertIsNone(pool.get_prepared_layers_range_meta(locations, [1, 3]))

    def test_layer_ranges_preserve_layout_and_row_order(self):
        components = [
            [torch.zeros((6, width), dtype=torch.uint8) for width in widths]
            for widths in ((3, 5), (7, 11))
        ]
        buffers = [buffer for component in components for buffer in component]
        for packed in (True, False):
            pool = DevicePoolEntry(
                name=PoolName.KV,
                indices_from_pool=PoolName.KV,
                device_pool=None,
                components=components,
                layer_mapping={0: (0, 1)},
                page_size=1,
                rows_are_pages=True,
                packed=packed,
            )
            for rows in ([4, 0, 4], []):
                if packed:
                    ptrs = [
                        [buffer[row].data_ptr() for buffer in buffers] for row in rows
                    ]
                    sizes, offsets = [[3, 5, 7, 11]], [[0, 3, 8, 15]]
                else:
                    ptrs = [
                        [buffer[row].data_ptr() for buffer in component]
                        for row in rows
                        for component in components
                    ]
                    sizes, offsets = [[3, 5], [7, 11]], [[0, 3], [0, 7]]
                expected = (ptrs, sizes * len(rows), offsets * len(rows))
                for locations in (rows, np.asarray(rows, dtype=np.int64)):
                    with self.subTest(packed=packed, rows=rows, kind=type(locations)):
                        self.assertEqual(
                            pool.get_prepared_layer_range_meta(locations, 0), expected
                        )

    def test_grouped_ranges_match_per_layer_concatenation(self):
        def make_buffers(widths):
            return [torch.zeros((6, width), dtype=torch.uint8) for width in widths]

        cases = {
            # Layer 2 maps two buffers; layer 3 is a sharer hole.
            "packed": (
                [make_buffers((3, 4, 5, 6))],
                {0: 0, 1: 1, 2: (2, 3), 4: 0},
                True,
            ),
            "unpacked": (
                [make_buffers((3, 4, 5)), make_buffers((7, 8, 9))],
                {0: 0, 1: 1, 2: 2},
                False,
            ),
        }
        for name, (components, layer_mapping, packed) in cases.items():
            pool = DevicePoolEntry(
                name=PoolName.KV,
                indices_from_pool=PoolName.KV,
                device_pool=None,
                components=components,
                layer_mapping=layer_mapping,
                page_size=1,
                rows_are_pages=True,
                packed=packed,
            )
            locations = [5, 0, 3, 0]
            for group in (range(0, 3), range(2, 5), range(3, 4)):
                expected = None
                for layer in group:
                    meta = pool.get_prepared_layer_range_meta(locations, layer)
                    if meta is None:
                        continue
                    if expected is None:
                        expected = tuple([list(row) for row in rows] for rows in meta)
                        continue
                    for merged_rows, rows in zip(expected, meta):
                        for merged_row, row in zip(merged_rows, rows):
                            merged_row.extend(row)
                with self.subTest(name=name, group=group):
                    self.assertEqual(
                        pool.get_prepared_layers_range_meta(locations, group),
                        expected,
                    )

    def test_grouped_ranges_reject_unpacked_buffer_count_mismatch(self):
        pool = DevicePoolEntry(
            name=PoolName.KV,
            indices_from_pool=PoolName.KV,
            device_pool=None,
            components=[
                [torch.zeros((4, width), dtype=torch.uint8) for width in (3, 4, 5)]
            ],
            layer_mapping={0: 0, 1: (1, 2)},
            page_size=1,
            rows_are_pages=True,
            packed=False,
        )
        self.assertIsNotNone(pool.get_prepared_layers_range_meta([0], [1]))
        with self.assertRaisesRegex(ValueError, "different number of buffers"):
            pool.get_prepared_layers_range_meta([0], [0, 1])

    def test_rejects_invalid_pages_and_empty_buffers(self):
        with self.assertRaisesRegex(ValueError, "has no storage buffers"):
            DevicePoolEntry(
                name=PoolName.KV,
                indices_from_pool=PoolName.KV,
                device_pool=None,
                components=[],
                layer_mapping={},
                page_size=2,
                rows_are_pages=False,
            )

        pool = DevicePoolEntry(
            name=PoolName.KV,
            indices_from_pool=PoolName.KV,
            device_pool=None,
            components=[[torch.zeros((8, 3), dtype=torch.uint8)]],
            layer_mapping={0: 0},
            page_size=2,
            rows_are_pages=False,
        )
        for indices, error in (
            (torch.tensor([0]), "multiple of page_size"),
            (torch.tensor([1, 2]), "aligned contiguous pages"),
            (torch.tensor([0, 2]), "aligned contiguous pages"),
            (torch.tensor([8, 9]), "exceeds buffer shapes"),
        ):
            with self.subTest(indices=indices.tolist()):
                with self.assertRaisesRegex(ValueError, error):
                    pool.prepare_locations(indices)

    def test_mxfp8_pages_carry_their_scale_blocks(self):
        from sglang.srt.mem_cache.memory_pool import (
            MHATokenToKVPool,
            MHATokenToKVPoolMXFP8,
        )

        pool = MHATokenToKVPoolMXFP8.__new__(MHATokenToKVPoolMXFP8)
        pool.k_buffer = [
            torch.zeros((8, 1, 3), dtype=torch.float8_e4m3fn) for _ in range(2)
        ]
        pool.v_buffer = [
            torch.zeros((8, 1, 5), dtype=torch.float8_e4m3fn) for _ in range(2)
        ]
        pool.k_scale_buffer = [
            torch.zeros((2, 1, 4, 1, 2), dtype=torch.float8_e8m0fnu) for _ in range(2)
        ]
        pool.v_scale_buffer = [
            torch.zeros((2, 1, 4, 1, 3), dtype=torch.float8_e8m0fnu) for _ in range(2)
        ]
        entry = _mha_device_pool_entry(PoolName.KV, pool, {0: 0, 2: 1}, 4)

        self.assertEqual(entry.layer_mapping, {0: (0, 2, 4, 6), 2: (1, 3, 5, 7)})
        pointers, sizes = entry.get_page_buffer_meta(torch.arange(4, 8))
        self.assertEqual(
            pointers,
            [
                buffer[index].data_ptr()
                for buffer, index in zip(
                    [*pool.k_buffer, *pool.v_buffer, *pool.k_scale_buffer]
                    + pool.v_scale_buffer,
                    [4] * 4 + [1] * 4,
                )
            ],
        )
        self.assertEqual(sizes, [12, 12, 20, 20, 8, 8, 12, 12])

        fp4 = MHATokenToKVPool.__new__(MHATokenToKVPool)
        fp4.k_buffer, fp4.v_buffer = pool.k_buffer, pool.v_buffer
        fp4.k_scale_buffer, fp4.native_k_scale_buffer = pool.k_scale_buffer, None
        with self.assertRaisesRegex(ValueError, "FP4 scaled KV"):
            _mha_device_pool_entry(PoolName.KV, fp4, {0: 0}, 4)


class TestDevicePoolGroup(CustomTestCase):
    def test_resolve_transfers_expands_physical_pools(self):
        entries = [
            SimpleNamespace(
                name=PoolName.KV,
                indices_from_pool=PoolName.KV,
                translate_indices=lambda indices: indices,
            ),
            SimpleNamespace(
                name=PoolName.INDEXER,
                indices_from_pool=PoolName.KV,
                translate_indices=lambda indices: indices + 100,
            ),
        ]
        group = DevicePoolGroup(entries, num_layers=2, page_size=2)
        transfer = PoolTransfer(
            name=PoolName.KV,
            keys=["a", "b"],
            device_indices=torch.tensor([0, 1, 4, 5]),
            hit_policy=PoolHitPolicy.TRAILING_PAGES,
        )

        resolved = group.resolve_transfers([transfer])

        self.assertEqual(
            [item.name for item in resolved], [PoolName.KV, PoolName.INDEXER]
        )
        self.assertEqual(resolved[0].host_indices.tolist(), [0, 1, 4, 5])
        self.assertEqual(resolved[1].host_indices.tolist(), [100, 101, 104, 105])
        self.assertTrue(
            all(item.hit_policy == PoolHitPolicy.ALL_PAGES for item in resolved)
        )

    def test_partial_side_pool_requires_explicit_opt_in(self):
        entry = SimpleNamespace(
            name=PoolName.SWA,
            indices_from_pool=PoolName.SWA,
            translate_indices=lambda indices: indices + 100,
        )
        group = DevicePoolGroup([entry], num_layers=1, page_size=2)
        transfer = PoolTransfer(
            name=PoolName.SWA,
            keys=["b", "d"],
            device_indices=torch.tensor([20, 21, 24, 25]),
            hit_policy=PoolHitPolicy.TRAILING_PAGES,
        )

        self.assertEqual(group.resolve_transfers([transfer]), [])
        resolved = group.resolve_transfers(
            [transfer], allow_partial=True, allow_missing_kv=True
        )

        self.assertEqual(len(resolved), 1)
        self.assertEqual(resolved[0].name, PoolName.SWA)
        self.assertEqual(resolved[0].keys, ["b", "d"])
        self.assertEqual(resolved[0].host_indices.tolist(), [120, 121, 124, 125])
        self.assertEqual(resolved[0].hit_policy, PoolHitPolicy.TRAILING_PAGES)


class TestHybridDevicePoolAssembler(CustomTestCase):
    def test_mla_dedup_broadcasts_packed_draft_buffers_with_their_layer(self):
        """Dedup peers receive a packed MTP draft only through the broadcast of
        the transfer layer carrying it; that layer maps several buffers."""
        from sglang.srt.mem_cache.memory_pool import DSATokenToKVPool
        from sglang.srt.mem_cache.unified_cache.linker_mla_dedup import (
            LinkerMLADedupBroadcaster,
        )

        def dsa_pool(layers):
            pool = DSATokenToKVPool.__new__(DSATokenToKVPool)
            pool.page_size, pool.layer_num, pool.start_layer = 2, layers, 0
            pool.kv_buffer = [torch.zeros((8, 3), dtype=torch.uint8)] * layers
            pool.index_key_cache = SimpleNamespace(
                buffer=[torch.zeros((4, 7), dtype=torch.uint8)] * layers
            )
            return pool

        group = resolve_hybrid_device_pool_group(
            kvcache=dsa_pool(2),
            page_size=2,
            params=SimpleNamespace(mtp_draft_device_pools=(dsa_pool(1),)),
            components={ComponentType.FULL},
        )
        broadcaster = LinkerMLADedupBroadcaster.__new__(LinkerMLADedupBroadcaster)
        broadcaster.pools = group.entry_map
        broadcaster.buffers = {
            name: [list(component) for component in entry.components]
            for name, entry in group.entry_map.items()
        }
        broadcaster.kv_staging = None
        sent = []
        broadcaster._bcast_layer = lambda buffers, staging, indices, elem, index: (
            sent.append((buffers is broadcaster.buffers[PoolName.KV][0], index))
        )
        prepared = {name: (torch.tensor([0]), None) for name in group.entry_map}
        for layer in range(group.num_layers):
            broadcaster.broadcast_loaded_layer(layer, prepared)
        self.assertEqual(sorted(index for is_kv, index in sent if is_kv), [0, 1, 2])

    def test_unified_dsa_keys_distinguish_side_pools_and_draft_models(self):
        from sglang.srt.mem_cache.cache_init_params import CacheInitParams
        from sglang.srt.mem_cache.hicache_key_scheme import plan_unified_kv
        from sglang.srt.mem_cache.hybrid_cache import linker_key_identity
        from sglang.srt.mem_cache.memory_pool import DSATokenToKVPool

        target = DSATokenToKVPool.__new__(DSATokenToKVPool)
        target.page_size = 2
        target.layer_num = 1
        target.start_layer = 0
        target.dtype = target.store_dtype = torch.bfloat16
        target.kv_cache_dim = 16
        target.kv_buffer = [torch.zeros((8, 1, 16), dtype=target.store_dtype)]
        target.index_key_cache = SimpleNamespace(
            buffer=[torch.zeros((4, 64), dtype=torch.uint8)]
        )
        params = CacheInitParams(
            disable=False,
            req_to_token_pool=None,
            token_to_kv_pool_allocator=None,
            page_size=2,
        )
        spec = SimpleNamespace(
            speculative_algorithm="EAGLE",
            speculative_draft_model_path="org/draft-a",
            speculative_draft_model_revision=None,
            speculative_draft_model_quantization=None,
            speculative_draft_kv_cache_dtype=None,
            speculative_draft_window_size=None,
            speculative_draft_sink_size=None,
        )

        def build():
            group = resolve_hybrid_device_pool_group(
                kvcache=target,
                page_size=2,
                params=params,
                components={ComponentType.FULL},
            )
            return linker_key_identity.build_linker_unified_layout(
                target, group, model_name="org/target", params=params
            ).suffixes

        with (
            patch.object(
                linker_key_identity,
                "get_memory",
                return_value=SimpleNamespace(
                    hicache_storage_head_partition=None,
                    hicache_storage_layer_partition=None,
                ),
            ),
            patch.object(
                linker_key_identity,
                "get_parallel",
                return_value=SimpleNamespace(
                    attn_tp_rank=0, attn_tp_size=1, attn_dcp_size=1
                ),
            ),
            patch.object(linker_key_identity, "get_spec", return_value=spec),
        ):
            plain = build()
            params.mtp_draft_device_pools = (target,)
            packed_a = build()
            spec.speculative_draft_model_path = "org/draft-b"
            packed_b = build()

        canonical = plan_unified_kv(
            model_id="org/target-dtype_bfloat16",
            dtype="bfloat16",
            page_size=2,
            rank_replicated=True,
            local_kv_heads=0,
            attn_tp_rank=0,
            attn_tp_size=1,
            attn_cp_size=1,
            start_layer=0,
            end_layer=1,
            is_final_stage=True,
        ).suffixes
        self.assertEqual(plain[PoolName.KV], canonical)
        self.assertNotEqual(plain[PoolName.INDEXER], canonical)
        for pool_name in (PoolName.KV, PoolName.INDEXER):
            self.assertNotEqual(plain[pool_name], packed_a[pool_name])
            self.assertNotEqual(packed_a[pool_name], packed_b[pool_name])

    def _dspark_m31_nvfp4_group(self, *, target_layers, draft_layers):
        from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
        from sglang.srt.mem_cache.minimax_m3_nvfp4_pool import (
            MiniMaxM3Nvfp4IndexKPool,
            MiniMaxM3Nvfp4KVPool,
            MiniMaxM3Nvfp4MainKVPool,
        )

        def page_rows(pool_cls):
            pool = pool_cls.__new__(pool_cls)
            pool.page_size, pool.layer_num = 2, target_layers
            pool.rows = [
                torch.zeros((4, 4), dtype=torch.uint8) for _ in range(target_layers)
            ]
            return pool

        kvcache = MiniMaxM3Nvfp4KVPool.__new__(MiniMaxM3Nvfp4KVPool)
        kvcache.start_layer, kvcache.layer_num = 0, target_layers
        kvcache.main_pool = page_rows(MiniMaxM3Nvfp4MainKVPool)
        kvcache.index_k_pool = page_rows(MiniMaxM3Nvfp4IndexKPool)
        kvcache.index_k_layer_id_mapping = {i: i for i in range(target_layers)}
        draft = MHATokenToKVPool.__new__(MHATokenToKVPool)
        draft.page_size, draft.layer_num = 2, draft_layers
        draft.k_scale_buffer = draft.native_k_scale_buffer = None
        draft.k_buffer = [
            torch.zeros((8, 3), dtype=torch.uint8) for _ in range(draft_layers)
        ]
        draft.v_buffer = [
            torch.zeros((8, 3), dtype=torch.uint8) for _ in range(draft_layers)
        ]
        return resolve_hybrid_device_pool_group(
            kvcache=kvcache,
            page_size=2,
            params=SimpleNamespace(
                mtp_draft_device_pools=(), sidecar_draft_device_pools=(draft,)
            ),
            components={ComponentType.FULL},
        )

    def test_dspark_sidecar_loads_with_the_last_transfer_layer_groups(self):
        from concurrent.futures import ThreadPoolExecutor

        from sglang.srt.mem_cache.storage.mooncake_store.mooncake_direct_linker import (
            MooncakeDirectLinker,
        )
        from sglang.srt.mem_cache.unified_cache.unified_cache_linker import (
            LayerWiseLoadCounter,
        )

        group = self._dspark_m31_nvfp4_group(target_layers=8, draft_layers=5)
        calls = []

        def get_ranges(keys, ptrs, sizes, offsets):
            calls.append((keys[0], sum(map(sum, sizes))))
            return [sum(item) for item in sizes]

        linker = object.__new__(MooncakeDirectLinker)
        linker.num_layers = group.num_layers
        linker.load_layer_group, linker.load_threads = 3, 1
        linker.load_io_executor = ThreadPoolExecutor(1)
        self.addCleanup(linker.load_io_executor.shutdown)
        linker.pools = group.entry_map
        linker.storage = SimpleNamespace(
            store=SimpleNamespace(
                batch_get_session_start=lambda keys: [0] * len(keys),
                batch_get_session_end=lambda keys: None,
                batch_get_into_multi_buffer_ranges=get_ranges,
            ),
            _get_hybrid_page_component_keys=lambda keys, transfer: (keys, None),
            _tag_keys=lambda keys: keys,
        )
        linker.layer_done_counter = LayerWiseLoadCounter(group.num_layers)
        index = linker.layer_done_counter.update_producer()
        linker.load_layer_wise(
            index,
            [
                [
                    PoolTransfer(
                        name=name, keys=[name.value], host_indices=torch.arange(2, 4)
                    )
                    for name in (PoolName.KV, PoolName.INDEXER, PoolName.DRAFT)
                ]
            ],
        )
        self.assertTrue(linker.layer_done_counter.finish(index))

        # One read per pool and group of 3 layers. Target layer 0 waits only on
        # the first group, which carries no draft bytes; all draft KV (5 layers,
        # K and V, one 2-token page of 3-byte rows) rides the last two groups.
        kv, indexer, draft = (
            PoolName.KV.value,
            PoolName.INDEXER.value,
            PoolName.DRAFT.value,
        )
        self.assertEqual(
            calls,
            [
                (kv, 12),
                (indexer, 12),
                (kv, 12),
                (indexer, 12),
                (draft, 36),
                (kv, 8),
                (indexer, 8),
                (draft, 24),
            ],
        )

    def test_dspark_sidecar_waits_on_the_transfer_layer_carrying_it(self):
        from sglang.srt.mem_cache.storage.mooncake_store.mooncake_direct_linker import (
            MooncakeDirectLinker,
        )

        group = self._dspark_m31_nvfp4_group(target_layers=8, draft_layers=5)
        linker = object.__new__(MooncakeDirectLinker)
        linker.pools = group.entry_map
        waits = []
        linker.layer_done_counter = SimpleNamespace(wait_until=waits.append)
        draft_counter = linker.draft_layer_counter()
        for depth in range(5):
            draft_counter.wait_until(depth)
        # Depth i waits on the transfer layer whose ranges hold its K buffer.
        mapping = group.entry_map[PoolName.DRAFT].layer_mapping
        self.assertEqual([mapping[layer][0] for layer in waits], list(range(5)))

        with self.assertRaisesRegex(ValueError, "more layers than the target"):
            self._dspark_m31_nvfp4_group(target_layers=4, draft_layers=5)


class TestUmbpMultiBufferLayerMapping(CustomTestCase):
    """Check how UMBP groups multiple buffers assigned to one transfer layer."""

    @staticmethod
    def _entry(components, layer_mapping, *, packed=True):
        return DevicePoolEntry(
            name=PoolName.KV,
            indices_from_pool=PoolName.KV,
            device_pool=None,
            components=components,
            layer_mapping=layer_mapping,
            page_size=2,
            rows_are_pages=False,
            packed=packed,
        )

    def test_packed_draft_mapping_orders_layers_by_first_buffer(self):
        from sglang.srt.mem_cache.hybrid_cache.linker_pool_assembler import (
            _with_packed_draft_mapping,
        )
        from sglang.srt.mem_cache.storage.umbp.umbp_direct_linker import (
            _ordered_layers,
        )

        # Two target layers plus one packed draft layer mapped to layer 0.
        buffers = [torch.zeros((8, 4), dtype=torch.uint8) for _ in range(3)]
        mapping = _with_packed_draft_mapping(
            {0: 0, 1: 1}, target_device_layer_num=2, draft_layer_num=1
        )
        self.assertEqual(mapping, {0: (0, 2), 1: 1})

        entry = self._entry([buffers], mapping)
        self.assertEqual(_ordered_layers(entry), [0, 1])

    def test_mapped_indices_must_tile_the_component(self):
        from sglang.srt.mem_cache.storage.umbp.umbp_direct_linker import (
            _ordered_layers,
        )

        buffers = [torch.zeros((8, 4), dtype=torch.uint8) for _ in range(3)]
        # Buffer 2 is mapped by nobody, so the object would silently omit it.
        with self.assertRaisesRegex(ValueError, "not a contiguous bijection"):
            _ordered_layers(self._entry([buffers], {0: 0, 1: 1}))

    def test_empty_layer_mapping_is_rejected(self):
        from sglang.srt.mem_cache.storage.umbp.umbp_direct_linker import (
            _ordered_layers,
        )

        buffers = [torch.zeros((8, 4), dtype=torch.uint8)]
        with self.assertRaisesRegex(ValueError, "maps layer 1 to no buffer"):
            _ordered_layers(self._entry([buffers], {0: 0, 1: ()}))

    def test_interleaved_kv_layer_maps_to_both_buffers(self):
        from sglang.srt.mem_cache.storage.umbp.umbp_direct_linker import (
            _ordered_layers,
        )

        # The page_unified MHA shape: one component, [k0, v0, k1, v1].
        buffers = [torch.zeros((8, 4), dtype=torch.uint8) for _ in range(4)]
        entry = self._entry([buffers], {0: (0, 1), 1: (2, 3)})
        self.assertEqual(_ordered_layers(entry), [0, 1])

    def test_range_items_emits_every_buffer_of_a_multi_buffer_layer(self):
        from sglang.srt.mem_cache.storage.umbp.umbp_direct_linker import (
            UMBPDirectLinker,
            _PoolRangePlan,
        )

        buffers = [torch.zeros((8, 4), dtype=torch.uint8) for _ in range(4)]
        entry = self._entry([buffers], {0: (0, 1), 1: (2, 3)})
        plan = _PoolRangePlan(
            name=PoolName.KV, keys=["k"], locations=[0], entries_per_page=1, entry=entry
        )

        items = UMBPDirectLinker._range_items(
            object.__new__(UMBPDirectLinker), plan, [0, 1]
        )

        # One list per logical layer, each carrying that layer's two buffers in
        # (component, buffer) order -- the order the object is serialized in.
        self.assertEqual([len(layer) for layer in items], [2, 2])
        offsets = [item[3] for layer in items for item in layer]
        self.assertEqual(offsets, entry._component_offsets[0])


if __name__ == "__main__":
    unittest.main()
