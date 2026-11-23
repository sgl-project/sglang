"""Unit tests for external-linker device pool assembly."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from sglang.srt.environ import envs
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
from sglang.srt.mem_cache.page_interleave import (
    PageInterleavePlacement,
    PageShardSpec,
)
from sglang.srt.mem_cache.storage.kvcr.device_layout import KVCRLayout
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=11, suite="base-a-test-cpu")


class TestKVCRLayout(CustomTestCase):
    def setUp(self):
        # KVCR owns these value types; native transport is not needed for geometry.
        self.types_patch = patch.dict(
            "sys.modules",
            {
                "kvcr.types": SimpleNamespace(
                    RegionDescriptor=SimpleNamespace, MemoryRef=SimpleNamespace
                )
            },
        )
        self.types_patch.start()
        self.addCleanup(self.types_patch.stop)

    @staticmethod
    def group(*, rows=8, dtype=torch.uint8, replicated=False, page_size=2):
        entries = [
            DevicePoolEntry(
                name=PoolName.KV,
                indices_from_pool=PoolName.KV,
                device_pool=None,
                components=[
                    [torch.zeros((rows, width), dtype=dtype) for width in (3, 5)],
                    [torch.zeros((rows, width), dtype=dtype) for width in (7, 11)],
                ],
                layer_mapping={0: 0, 2: 1},
                page_size=page_size,
                rows_are_pages=False,
                packed=False,
            ),
            DevicePoolEntry(
                name=PoolName.INDEXER,
                indices_from_pool=PoolName.KV,
                device_pool=None,
                components=[[torch.zeros((rows, 26), dtype=dtype)[:, :13]]],
                layer_mapping={2: 0},
                page_size=page_size,
                rows_are_pages=True,
            ),
        ]
        return DevicePoolGroup(
            entries, num_layers=3, page_size=page_size, rank_replicated=replicated
        )

    def layout(self, group=None, **kwargs):
        return KVCRLayout(
            self.group() if group is None else group,
            model_name="model",
            endpoint_name="worker",
            **kwargs,
        )

    def test_named_pieces_match_page_and_sparse_layer_addresses(self):
        group = self.group()
        layout = self.layout(group)
        indices = torch.tensor([0, 1, 4, 5])
        prepared = layout.prepare(
            [PoolTransfer(PoolName.KV, keys=["a", "b"], device_indices=indices)]
        )
        full = layout.mappings(prepared)
        self.assertEqual(len(full), 1)
        self.assertEqual(len(full[0]), 4)
        registrations = {region.label: region for region in layout.registrations}
        self.assertEqual(sum(layout.pool_counts.values()), 5)
        for region in registrations.values():
            self.assertEqual(
                region.size, dict(layout.pool_layouts)[region.label.split(":")[0]]
            )
            self.assertGreaterEqual(region.stride, region.size)
        for entry, transfer in zip(group.entries, prepared):
            refs = [ref for key in transfer.keys for ref in full[0][key]]
            pointers = [
                registrations[ref.label].addr
                + ref.element_index * registrations[ref.label].stride
                for ref in refs
            ]
            sizes = [registrations[ref.label].size for ref in refs]
            self.assertEqual((pointers, sizes), entry.get_page_buffer_meta(indices))
        self.assertEqual(layout.mappings(prepared, layer=1), [])
        layer = layout.mappings(prepared, layer=2)[0]
        self.assertEqual([len(refs) for refs in layer.values()], [2, 2, 1, 1])
        self.assertTrue(
            all(
                ref.end_point_name == "worker"
                for refs in layer.values()
                for ref in refs
            )
        )

    def test_trailing_capacity_follows_logical_source(self):
        group = self.group()
        group.entries[1].indices_from_pool = PoolName.SWA
        layout = self.layout(group)
        self.assertEqual(sum(layout.trailing_counts.values()), 1)
        pool = layout._labels[PoolName.INDEXER][0][0].split(":")[0]
        self.assertEqual(layout.trailing_counts[pool], layout.pool_counts[pool])

    def test_admission_snapshots_translation_and_duplicate_destinations(self):
        group = self.group()
        remap = torch.arange(8)
        group.entry_map[PoolName.KV]._index_mapper = lambda indices: remap[indices]
        layout = self.layout(group)
        indices = torch.tensor([0, 1, 4, 5])
        transfer = PoolTransfer(
            PoolName.KV, keys=["same", "same"], device_indices=indices
        )
        prepared = layout.prepare([transfer])
        indices.fill_(0)
        remap.fill_(0)
        transfer.keys.clear()
        batches = layout.mappings(prepared)
        self.assertEqual(len(batches), 2)
        key = layout.encode_key("same", PoolName.KV)
        self.assertEqual([batch[key][0].element_index for batch in batches], [0, 2])
        self.assertEqual(prepared[0].locations, (0, 4))

    def test_namespace_tracks_compatibility_and_key_roundtrip(self):
        base = self.layout()
        larger = self.layout(self.group(rows=16))
        self.assertEqual(base.namespace, larger.namespace)
        self.assertEqual(
            base.namespace,
            KVCRLayout(
                self.group(), model_name="model", endpoint_name="replica"
            ).namespace,
        )
        self.assertNotEqual(
            base.namespace,
            KVCRLayout(
                self.group(), model_name="other", endpoint_name="worker"
            ).namespace,
        )
        for kwargs in ({"tp_rank": 1, "tp_size": 2}, {"cp_size": 2}, {"pp_size": 2}):
            self.assertNotEqual(base.namespace, self.layout(**kwargs).namespace)
        for group in (self.group(dtype=torch.float16), self.group(page_size=4)):
            self.assertNotEqual(base.namespace, self.layout(group).namespace)
        byte_backed = self.group()
        byte_backed.entries[0].device_pool = SimpleNamespace(dtype=torch.float8_e5m2)
        logical_fp8 = self.layout(byte_backed).namespace
        byte_backed.entries[0].device_pool.dtype = torch.float8_e4m3fn
        self.assertNotEqual(logical_fp8, self.layout(byte_backed).namespace)
        replicated = self.group(replicated=True)
        self.assertEqual(
            self.layout(replicated, tp_rank=0, tp_size=2).namespace,
            self.layout(replicated, tp_rank=3, tp_size=4).namespace,
        )
        key = base.encode_key("hash:with:separators", PoolName.KV)
        self.assertEqual(base.decode_key(key), (PoolName.KV, "hash:with:separators"))
        self.assertIsNone(base.decode_key(b"foreign"))
        self.assertIsNone(self.layout(tp_size=2).decode_key(key))

    def test_query_geometry_and_invalid_page_counts(self):
        layout = self.layout()
        query = layout.prepare([PoolTransfer(PoolName.KV, keys=["a"])])
        self.assertEqual(query[0].locations, ())
        with self.assertRaisesRegex(ValueError, "no locations"):
            layout.mappings(query)
        with self.assertRaisesRegex(ValueError, "keys.*pages"):
            layout.prepare(
                [
                    PoolTransfer(
                        PoolName.KV,
                        keys=["a", "b"],
                        device_indices=torch.tensor([0, 1]),
                    )
                ]
            )

    def test_packed_draft_mapping_and_noncontiguous_page_rejection(self):
        group = self.group()
        group.entry_map[PoolName.KV].layer_mapping = {0: (0, 1)}
        layout = self.layout(group)
        prepared = layout.prepare(
            [PoolTransfer(PoolName.KV, keys=["a"], device_indices=torch.tensor([0, 1]))]
        )
        key = layout.encode_key("a", PoolName.KV)
        self.assertEqual(
            layout.mappings(prepared, layer=0)[0][key],
            layout.mappings(prepared)[0][key],
        )
        entry = DevicePoolEntry(
            name=PoolName.KV,
            indices_from_pool=PoolName.KV,
            device_pool=None,
            components=[[torch.zeros((8, 6), dtype=torch.uint8)[:, :3]]],
            layer_mapping={0: 0},
            page_size=2,
            rows_are_pages=False,
        )
        with self.assertRaisesRegex(ValueError, "contiguous page pieces"):
            self.layout(DevicePoolGroup([entry], num_layers=1, page_size=2))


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
        buffers = [torch.zeros((6, width), dtype=torch.uint8) for width in (3, 5)]
        for packed in (True, False):
            pool = DevicePoolEntry(
                name=PoolName.KV,
                indices_from_pool=PoolName.KV,
                device_pool=None,
                components=[buffers],
                layer_mapping={0: (0, 1)},
                page_size=1,
                rows_are_pages=True,
                packed=packed,
            )
            for rows in ([4, 0, 4], []):
                ptrs = [[buffer[row].data_ptr() for buffer in buffers] for row in rows]
                expected = (ptrs, [[3, 5]] * len(rows), [[0, 3]] * len(rows))
                if not packed:
                    expected = tuple(
                        [[value] for row in part for value in row] for part in expected
                    )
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
                placement=None,
            ),
            SimpleNamespace(
                name=PoolName.INDEXER,
                indices_from_pool=PoolName.KV,
                translate_indices=lambda indices: indices + 100,
                placement=None,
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
            placement=None,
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

    def test_owned_pages_from_start_owner_match_the_owner_mask(self):
        """Slicing by the host rotation must pick exactly the pages whose
        locations the rank owns, for any unreduced start owner."""
        page_size, num_pages = 2, 7
        for shard_size in (2, 3):
            placement = PageInterleavePlacement(
                PageShardSpec(
                    shard_rank=0,
                    shard_size=shard_size,
                    page_size=page_size,
                    max_prefix_tokens=0,
                    chunk_tokens=0,
                )
            )
            for start_owner in range(2 * shard_size):
                logical_pages = [
                    shard_size * (9 - j) + (start_owner + j) % shard_size
                    for j in range(num_pages)
                ]
                locs = torch.tensor(
                    [p * page_size + o for p in logical_pages for o in range(page_size)]
                )
                keys = [f"k{j}" for j in range(num_pages)]
                for rank in range(shard_size):
                    with (
                        self.subTest(n=shard_size, start=start_owner, rank=rank),
                        envs.SGLANG_DEBUG_MEMORY_POOL.override(True),
                    ):
                        entry = DevicePoolEntry.__new__(DevicePoolEntry)
                        entry.name, entry.page_size = PoolName.KV, page_size
                        entry.placement, entry.shard_rank = placement, rank
                        owned_keys, owned = entry.owned_pages(keys, locs, start_owner)
                        mask = placement.owner_of(locs[::page_size]) == rank
                        self.assertEqual(
                            owned_keys, [k for k, m in zip(keys, mask.tolist()) if m]
                        )
                        self.assertEqual(
                            owned.tolist(), placement.filter_local(locs, rank).tolist()
                        )
                        with self.assertRaises(AssertionError):
                            entry.owned_pages(keys, locs, start_owner + 1)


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


class TestMhaDevicePoolAssembler(CustomTestCase):
    @staticmethod
    def pool(*, hnd=False, dtype=torch.bfloat16):
        from sglang.srt.environ import envs
        from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool

        with envs.SGLANG_USE_HND_KVCACHE.override(hnd):
            return MHATokenToKVPool(
                size=6,
                page_size=2,
                dtype=dtype,
                head_num=2,
                head_dim=3,
                v_head_dim=5,
                layer_num=2,
                device="cpu",
                enable_memory_saver=False,
                enable_alt_stream=False,
            )

    @staticmethod
    def group(pool, *, page_size=2, drafts=()):
        return resolve_hybrid_device_pool_group(
            kvcache=pool,
            page_size=page_size,
            params=SimpleNamespace(mtp_draft_device_pools=drafts),
            components={ComponentType.FULL},
        )

    def test_mha_packs_key_and_value_pages_for_each_layer(self):
        for hnd in (False, True):
            for dtype in (torch.bfloat16, torch.float8_e4m3fn):
                with self.subTest(hnd=hnd, dtype=dtype):
                    pool = self.pool(hnd=hnd, dtype=dtype)
                    group = self.group(pool)
                    self.assertFalse(group.rank_replicated)
                    self.assertEqual(group.num_layers, 2)
                    self.assertEqual(group.sources, {PoolName.KV: PoolName.KV})
                    entry = group.entry_map[PoolName.KV]
                    row = 1 if hnd else 2
                    buffers = pool.k_buffer + pool.v_buffer
                    pointers = [buffer[row].data_ptr() for buffer in buffers]
                    element_size = pool.k_buffer[0].element_size()
                    sizes = [12 * element_size] * 2 + [20 * element_size] * 2
                    indices = torch.tensor([2, 3])
                    self.assertEqual(
                        entry.get_page_buffer_meta(indices), (pointers, sizes)
                    )
                    self.assertEqual(entry.prepare_locations(indices), [row])
                    layer_pointers, layer_sizes, offsets = (
                        entry.get_prepared_layer_range_meta([row], 1)
                    )
                    self.assertEqual(layer_pointers, [[pointers[1], pointers[3]]])
                    self.assertEqual(layer_sizes, [[sizes[1], sizes[3]]])
                    self.assertEqual(offsets, [[sizes[0], sum(sizes[:3])]])
                    self.assertEqual(entry.device_pool.dtype, dtype)

    def test_mha_rejects_incomplete_or_incompatible_pool_layouts(self):
        from sglang.srt.mem_cache.hybrid_cache.linker_pool_assembler import (
            _build_mha_device_pool_group,
        )
        from sglang.srt.mem_cache.memory_pool import MHATokenToKVPoolMXFP8

        with self.assertRaisesRegex(ValueError, "MHATokenToKVPoolMXFP8"):
            _build_mha_device_pool_group(
                MHATokenToKVPoolMXFP8.__new__(MHATokenToKVPoolMXFP8), 2
            )
        pool = self.pool()
        with self.assertRaisesRegex(ValueError, "page size"):
            self.group(pool, page_size=4)
        with self.assertRaisesRegex(ValueError, "draft"):
            self.group(pool, drafts=(self.pool(),))
        pool.quant_method = object()
        with self.assertRaisesRegex(ValueError, "scale buffers"):
            self.group(pool)


if __name__ == "__main__":
    unittest.main()
