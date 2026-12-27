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
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _kv_entry(components, layer_mapping, *, page_size, rows_are_pages, packed):
    return DevicePoolEntry(
        name=PoolName.KV,
        indices_from_pool=PoolName.KV,
        device_pool=None,
        components=components,
        layer_mapping=layer_mapping,
        page_size=page_size,
        rows_are_pages=rows_are_pages,
        packed=packed,
    )


def _mamba_device_group(kvcache, params):
    return resolve_hybrid_device_pool_group(
        kvcache=kvcache,
        page_size=2,
        params=params,
        components={ComponentType.FULL, ComponentType.MAMBA},
    )


class TestDevicePoolEntry(CustomTestCase):
    def test_sparse_multi_component_layer_ranges(self):
        k0 = torch.zeros((8, 3), dtype=torch.uint8)
        k2 = torch.zeros((8, 5), dtype=torch.uint8)
        v0 = torch.zeros((8, 7), dtype=torch.uint8)
        v2 = torch.zeros((8, 11), dtype=torch.uint8)
        pool = _kv_entry(
            [[k0, k2], [v0, v2]],
            {0: 0, 2: 1},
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
        for packed, objects, sizes, offsets in (
            (True, [buffers], [[3, 5, 7, 11]], [[0, 3, 8, 15]]),
            (False, components, [[3, 5], [7, 11]], [[0, 3], [0, 7]]),
        ):
            pool = _kv_entry(
                components,
                {0: (0, 1)},
                page_size=1,
                rows_are_pages=True,
                packed=packed,
            )
            for rows in ([4, 0, 4], []):
                ptrs = [
                    [b[row].data_ptr() for b in obj] for row in rows for obj in objects
                ]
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
                [make_buffers((3, 4, 5, 6)), make_buffers((7, 8, 9, 10))],
                {0: 0, 1: 1, 2: (2, 3)},
                False,
            ),
        }
        for name, (components, layer_mapping, packed) in cases.items():
            pool = _kv_entry(
                components,
                layer_mapping,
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
    def test_mla_broadcast_restores_packed_draft_buffers(self):
        """Rank-zero load-back must broadcast both target and packed MTP KV."""
        from sglang.srt.mem_cache.unified_cache.linker_mla_dedup import (
            LinkerMLADedupBroadcaster,
        )

        buffers = [torch.zeros((4, width), dtype=torch.uint8) for width in (3, 5)]
        entry = SimpleNamespace(
            layer_mapping={0: (0, 1)},
            components=[buffers],
            page_size=1,
            buffer_meta=[[(4, 1, b.shape[1]) for b in buffers]],
        )
        group = SimpleNamespace(
            rank_replicated=True, entry_map={PoolName.KV: entry}, num_layers=1
        )
        with (
            patch("torch.distributed.get_rank", return_value=1),
            patch(
                "sglang.srt.mem_cache.mla_host_dedup.mla_dedup_rank_and_size",
                return_value=(1, 2),
            ),
        ):
            broadcaster = LinkerMLADedupBroadcaster(group, None, 0)
        payloads = iter((7, 11))
        with patch(
            "torch.distributed.broadcast",
            side_effect=lambda chunk, **_: chunk.fill_(next(payloads)),
        ):
            broadcaster.broadcast_loaded_layer(
                0, {PoolName.KV: (torch.tensor([2]), None)}
            )
        for buffer, value in zip(buffers, (7, 11)):
            self.assertTrue(torch.all(buffer[2] == value))
            self.assertEqual(buffer[:2].sum().item(), 0)
            self.assertEqual(buffer[3].sum().item(), 0)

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
    def setUp(self):
        super().setUp()
        from sglang.srt.runtime_context import get_parallel

        self.enterContext(get_parallel().override(attn_dcp_size=1))

    def _register_mooncake_buffers(self, group):
        from sglang.srt.mem_cache.storage.mooncake_store.mooncake_direct_linker import (
            MooncakeDirectLinker,
        )

        registrations = []
        linker = SimpleNamespace(
            storage=SimpleNamespace(registered_pools=group.entry_map),
            staging=None,
            _register_buffer=lambda ptr, size: registrations.append((ptr, size)),
        )
        MooncakeDirectLinker.register_buffers(linker)
        by_pointer = dict(registrations)
        self.assertEqual(len(registrations), len(by_pointer))
        return by_pointer

    def test_mooncake_registers_dsa_indexer_and_packed_draft_spans(self):
        from sglang.srt.mem_cache.hybrid_cache.linker_pool_assembler import (
            _build_dsa_device_pool_group,
        )

        _, _, _, target, *_ = self._mamba_hybrid_fixture(dsa=True, draft_dsa=True)
        _, _, _, draft, *_ = self._mamba_hybrid_fixture(dsa=True, draft_dsa=True)
        spans = {}
        for pool, kv_bytes, index_bytes in ((target, 18, 15), (draft, 12, 10)):
            pool.post_capture_active = True
            pool_spans = {
                pool.kv_buffer[0].data_ptr(): kv_bytes,
                pool.index_k_with_scale_buffer[0].data_ptr(): index_bytes,
            }
            owner = SimpleNamespace(get_final_buffer_spans=pool_spans.copy)
            pool._post_capture_owners = [(owner, lambda tokens: tokens)]
            spans.update(pool_spans)
        group = _build_dsa_device_pool_group(target, 2, (draft,))
        self.assertEqual(self._register_mooncake_buffers(group), spans)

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

    def test_dsa_window_roundtrip_includes_sparse_indexer_and_draft(self):
        """Restore every physical pool at new slots, including shared-topk gaps.

        A window pool needs a separate index space and expanded-layer mapping;
        skipping the indexer or packed draft silently corrupts resumed decode.
        """
        from sglang.srt.mem_cache.memory_pool import DSATokenToKVPool, MLATokenToKVPool
        from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool

        mla = dict(
            page_size=64,
            kv_lora_rank=8,
            qk_rope_head_dim=8,
            device="cpu",
            enable_memory_saver=False,
        )
        dsa = dict(**mla, index_head_dim=128, kv_cache_dim=16)
        cache = SWAKVPool(
            size=256,
            size_swa=256,
            page_size=64,
            dtype=torch.bfloat16,
            head_num=1,
            head_dim=16,
            swa_attention_layer_ids=[2],
            full_attention_layer_ids=[0, 1, 3],
            device="cpu",
            full_kv_pool_class=DSATokenToKVPool,
            swa_kv_pool_class=MLATokenToKVPool,
            full_kv_pool_kwargs=dict(**dsa, skip_topk_layers=[False, True, False]),
            swa_kv_pool_kwargs=mla,
        )
        full, swa = cache.full_kv_pool, cache.swa_kv_pool
        draft = DSATokenToKVPool(size=256, layer_num=1, dtype=torch.bfloat16, **dsa)
        for pool in (full, draft, swa):
            for buffer in pool.kv_buffer:
                buffer.copy_(torch.arange(buffer.shape[0]).view(-1, 1, 1))
        for pool in (full, draft):
            for buffer in pool.index_k_with_scale_buffer:
                buffer.copy_(torch.arange(buffer.shape[0]).view(-1, 1))
        group = resolve_hybrid_device_pool_group(
            kvcache=cache,
            page_size=64,
            params=SimpleNamespace(mtp_draft_device_pools=(draft,)),
            components={ComponentType.FULL, ComponentType.SWA},
        )
        self.assertEqual(group.num_layers, 4)
        self.assertEqual(
            group.sources,
            {
                PoolName.KV: PoolName.KV,
                PoolName.INDEXER: PoolName.KV,
                PoolName.SWA: PoolName.SWA,
            },
        )
        self.assertEqual(
            group.entry_map[PoolName.INDEXER].layer_mapping, {0: (0, 2), 3: 1}
        )
        self.assertEqual(group.entry_map[PoolName.SWA].layer_mapping, {2: 0})
        self._assert_window_roundtrip(group)
        # Check the original allocations too: an incomplete assembled view
        # can otherwise agree with itself while silently omitting draft state.
        for pool in (full, draft):
            for buffer in pool.kv_buffer:
                self.assertTrue(torch.equal(buffer[:64], buffer[128:192]))
            for buffer in pool.index_k_with_scale_buffer:
                if buffer.numel():
                    self.assertTrue(torch.equal(buffer[0:1], buffer[2:3]))
        self.assertTrue(
            torch.equal(swa.kv_buffer[0][64:128], swa.kv_buffer[0][192:256])
        )

    def _assert_window_roundtrip(self, group):
        import ctypes

        for name, entry in group.entry_map.items():
            source = torch.arange(64) if name != PoolName.SWA else torch.arange(64, 128)
            dest = source + 128
            ptrs, sizes = entry.get_page_buffer_meta(source)
            objects = [ctypes.string_at(ptr, size) for ptr, size in zip(ptrs, sizes)]
            packed = b"".join(objects)
            for layer in range(group.num_layers):
                ranges = entry.get_prepared_layer_range_meta(
                    entry.prepare_locations(dest), layer
                )
                if ranges is None:
                    continue
                for pointers, lengths, offsets in zip(*ranges):
                    for ptr, length, offset in zip(pointers, lengths, offsets):
                        ctypes.memmove(ptr, packed[offset : offset + length], length)
            ptrs, sizes = entry.get_page_buffer_meta(dest)
            self.assertEqual(
                [ctypes.string_at(ptr, size) for ptr, size in zip(ptrs, sizes)],
                objects,
                name,
            )

    def test_unified_linker_requires_plain_mla(self):
        """Only token-major MLA pages may use the shared MLA keys."""
        from sglang.srt.mem_cache.cache_init_params import CacheInitParams
        from sglang.srt.mem_cache.hybrid_cache.linker_key_identity import (
            build_linker_storage_layout,
        )
        from sglang.srt.mem_cache.memory_pool import (
            DSATokenToKVPool,
            MLATokenToKVPool,
        )
        from sglang.srt.runtime_context import get_context, get_parallel

        pool_kwargs = dict(
            size=64,
            page_size=64,
            dtype=torch.bfloat16,
            kv_lora_rank=8,
            qk_rope_head_dim=8,
            layer_num=1,
            device="cpu",
            enable_memory_saver=False,
        )

        def build(target, drafts=()):
            params = CacheInitParams(
                disable=False,
                req_to_token_pool=None,
                token_to_kv_pool_allocator=None,
                page_size=target.page_size,
                mtp_draft_device_pools=drafts,
            )
            group = resolve_hybrid_device_pool_group(
                kvcache=target,
                page_size=target.page_size,
                params=params,
                components={ComponentType.FULL},
            )
            return build_linker_storage_layout(target, group, params=params)

        with (
            get_context().override_server_args(
                served_model_name="org/target", hicache_storage_key_scheme="unified"
            ),
            get_parallel().override(attn_tp_rank=0, attn_cp_size=1, attn_dcp_size=1),
        ):
            mla = MLATokenToKVPool(**pool_kwargs)
            dsa = DSATokenToKVPool(index_head_dim=128, kv_cache_dim=16, **pool_kwargs)
            self.assertEqual(list(build(mla).entries), [PoolName.KV])
            with self.assertRaisesRegex(ValueError, "indexer"):
                build(dsa)
            with self.assertRaisesRegex(ValueError, "without packed drafts"):
                build(mla, drafts=(MLATokenToKVPool(**pool_kwargs),))
            # Seg-packing changes the byte order without changing the tensor shape.
            mla.mla_seg_page_layout = True
            with self.assertRaisesRegex(ValueError, "seg-packed MLA"):
                build(mla)

    def test_unified_linker_rejects_non_token_major_mha(self):
        from sglang.srt.mem_cache.cache_init_params import CacheInitParams
        from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
        from sglang.srt.runtime_context import get_context

        pool = MHATokenToKVPool(
            size=4,
            page_size=2,
            dtype=torch.bfloat16,
            layer_num=1,
            device="cpu",
            enable_memory_saver=False,
            head_num=1,
            head_dim=8,
            kv_cache_layout="nhd",
            enable_alt_stream=False,
        )
        # AITER vectorized_5d rows are whole blocks, so token rows would misaddress them.
        pool.kv_cache_layout = "vectorized_5d"
        params = CacheInitParams(
            disable=False,
            req_to_token_pool=None,
            token_to_kv_pool_allocator=None,
            page_size=2,
        )
        with (
            get_context().override_server_args(hicache_storage_key_scheme="unified"),
            self.assertRaisesRegex(ValueError, "NHD layout"),
        ):
            resolve_hybrid_device_pool_group(
                kvcache=pool,
                page_size=2,
                params=params,
                components={ComponentType.FULL},
            )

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
        linker.staging = None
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

    def _mamba_hybrid_fixture(
        self, *, dsa: bool, draft_dsa: bool, draft_page_size: int = 2
    ):
        from sglang.srt.mem_cache.memory_pool import (
            DSATokenToKVPool,
            HybridLinearKVPool,
            MLATokenToKVPool,
        )

        def kv_pool(
            is_dsa: bool, layers: int, page_size: int = 2, *, active_indexer=()
        ):
            cls = DSATokenToKVPool if is_dsa else MLATokenToKVPool
            pool = cls.__new__(cls)
            pool.page_size, pool.layer_num, pool.start_layer = page_size, layers, 0
            pool.kv_buffer = [
                torch.zeros((8, 3), dtype=torch.uint8) for _ in range(layers)
            ]
            pool.layer_router = SimpleNamespace(wrapped_view=lambda: None)
            if is_dsa:
                pool.index_key_cache = SimpleNamespace(
                    buffer=[
                        (
                            torch.zeros((4, 5), dtype=torch.uint8)
                            if i in active_indexer
                            else torch.empty(0, dtype=torch.uint8)
                        )
                        for i in range(layers)
                    ]
                )
            return pool

        def mamba_pool(layers: int):
            return SimpleNamespace(
                num_mamba_layers=layers,
                mamba_cache=SimpleNamespace(
                    temporal=torch.zeros((layers, 4, 3), dtype=torch.uint8),
                    conv=(torch.zeros((layers, 4, 2), dtype=torch.uint8),),
                ),
            )

        target_full = kv_pool(dsa, layers=2, active_indexer=(0,) if dsa else ())
        kvcache = HybridLinearKVPool.__new__(HybridLinearKVPool)
        kvcache.full_kv_pool = target_full
        kvcache.full_attention_layer_id_mapping = {1: 0, 3: 1}
        kvcache.start_layer = 0

        draft_kv = kv_pool(
            draft_dsa,
            layers=1,
            page_size=draft_page_size,
            active_indexer=(0,) if draft_dsa else (),
        )
        draft_mamba = mamba_pool(1)
        state = SimpleNamespace(
            ckpt_pool=None,
            short_conv_pool=SimpleNamespace(enabled=False),
            ngram_pool=SimpleNamespace(enabled=False),
            layer_map={0: 0, 2: 1},
            pool=mamba_pool(2),
        )
        params = SimpleNamespace(
            token_to_kv_pool_allocator=SimpleNamespace(state=state),
            mtp_draft_device_pools=(draft_kv,),
            mtp_draft_mamba_pools=(draft_mamba,),
            sidecar_draft_device_pools=(),
        )
        return kvcache, params, target_full, draft_kv, state.pool, draft_mamba

    def test_mamba_hybrid_packs_mtp_draft_kv_mamba_and_dsa_indexer_buffers(self):
        from sglang.test.test_utils import published_topology

        with published_topology():
            # DSA FULL + MAMBA packs target & draft KV, Mamba states, and DSA indexers.
            kvcache, params, target_full, draft_kv, target_mamba, draft_mamba = (
                self._mamba_hybrid_fixture(dsa=True, draft_dsa=True)
            )
            group = _mamba_device_group(kvcache, params)
            self.assertEqual(
                set(group.entry_map), {PoolName.KV, PoolName.MAMBA, PoolName.INDEXER}
            )
            kv_entry = group.entry_map[PoolName.KV]
            self.assertEqual(len(kv_entry.components[0]), 3)
            self.assertIs(kv_entry.components[0][0], target_full.kv_buffer[0])
            self.assertIs(kv_entry.components[0][1], target_full.kv_buffer[1])
            self.assertIs(kv_entry.components[0][2], draft_kv.kv_buffer[0])
            self.assertEqual(kv_entry.layer_mapping, {1: 0, 3: (1, 2)})

            mamba_entry = group.entry_map[PoolName.MAMBA]
            self.assertEqual(len(mamba_entry.components), 2)
            self.assertEqual([len(c) for c in mamba_entry.components], [3, 3])
            self.assertEqual(
                mamba_entry.components[0][2].data_ptr(),
                draft_mamba.mamba_cache.temporal[0].data_ptr(),
            )
            self.assertEqual(
                mamba_entry.components[1][0].data_ptr(),
                target_mamba.mamba_cache.conv[0][0].data_ptr(),
            )
            self.assertEqual(mamba_entry.layer_mapping, {0: 0, 2: (1, 2)})

            indexer_entry = group.entry_map[PoolName.INDEXER]
            self.assertEqual(len(indexer_entry.components[0]), 2)
            self.assertIs(
                indexer_entry.components[0][0], target_full.index_k_with_scale_buffer[0]
            )
            self.assertIs(
                indexer_entry.components[0][1], draft_kv.index_k_with_scale_buffer[0]
            )
            self.assertEqual(indexer_entry.layer_mapping, {1: (0, 1)})

            # Plain MLA FULL + MAMBA packs draft KV & Mamba without an INDEXER entry.
            mla_kv, mla_params, *_ = self._mamba_hybrid_fixture(
                dsa=False, draft_dsa=False
            )
            mla_group = _mamba_device_group(mla_kv, mla_params)
            self.assertEqual(set(mla_group.entry_map), {PoolName.KV, PoolName.MAMBA})
            self.assertEqual(
                mla_group.entry_map[PoolName.KV].layer_mapping, {1: 0, 3: (1, 2)}
            )
            self.assertEqual(
                mla_group.entry_map[PoolName.MAMBA].layer_mapping, {0: 0, 2: (1, 2)}
            )

    def test_mamba_hybrid_rejects_mismatched_packed_draft_kv(self):
        from sglang.test.test_utils import published_topology

        with published_topology():
            kvcache, params, *_ = self._mamba_hybrid_fixture(
                dsa=False, draft_dsa=True, draft_page_size=2
            )
            with self.assertRaisesRegex(ValueError, "MLA/DSA page layout"):
                _mamba_device_group(kvcache, params)

            kvcache_bad_page, params_bad_page, *_ = self._mamba_hybrid_fixture(
                dsa=True, draft_dsa=True, draft_page_size=4
            )
            with self.assertRaisesRegex(ValueError, "MLA/DSA page layout"):
                _mamba_device_group(kvcache_bad_page, params_bad_page)

    def test_mamba_hybrid_rejects_replicated_dsa_indexer_under_dcp(self):
        from unittest.mock import patch

        from sglang.srt.runtime_context import get_parallel
        from sglang.test.test_utils import published_topology

        with (
            published_topology(),
            get_parallel().override(attn_dcp_size=2, attn_dcp_rank=0),
        ):
            kvcache, params, *_ = self._mamba_hybrid_fixture(dsa=True, draft_dsa=True)
            with (
                patch(
                    "sglang.srt.mem_cache.hybrid_cache.linker_pool_assembler.dsa_shards_index_k",
                    return_value=False,
                ),
                self.assertRaisesRegex(ValueError, "sharded DSA index-K"),
            ):
                _mamba_device_group(kvcache, params)

            with patch(
                "sglang.srt.mem_cache.hybrid_cache.linker_pool_assembler.dsa_shards_index_k",
                return_value=True,
            ):
                group = _mamba_device_group(kvcache, params)
            indexer = group.entry_map[PoolName.INDEXER]
            self.assertTrue(indexer.dcp_sharded)
            self.assertEqual(indexer.page_size, 1)

    def test_compact_indexer_key_tag_isolates_from_dense_layout(self):
        from sglang.srt.mem_cache.hybrid_cache.linker_pool_assembler import (
            _compact_indexer_key_tag,
        )

        self.assertEqual(_compact_indexer_key_tag((0, 1, 2), 3), "")
        tag_a = _compact_indexer_key_tag((0, 2), 3)
        tag_b = _compact_indexer_key_tag((0, 1), 3)
        self.assertTrue(tag_a.startswith("c2_"))
        self.assertEqual(tag_a, _compact_indexer_key_tag((0, 2), 3))
        self.assertNotEqual(tag_a, tag_b)

    def test_mha_swa_direct_linker_pool_group(self):
        from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
        from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool

        kvcache = SWAKVPool(
            size=6,
            size_swa=6,
            page_size=2,
            dtype=torch.uint8,
            head_num=1,
            head_dim=3,
            swa_attention_layer_ids=[4, 6],
            full_attention_layer_ids=[5],
            device="cpu",
            enable_alt_stream=False,
            kv_cache_layout="nhd",
        )
        draft = MHATokenToKVPool(
            size=6,
            page_size=2,
            dtype=torch.uint8,
            head_num=1,
            head_dim=7,
            layer_num=1,
            device="cpu",
            enable_memory_saver=False,
            enable_alt_stream=False,
            kv_cache_layout="nhd",
        )
        params = SimpleNamespace(
            mtp_draft_device_pools=(), sidecar_draft_device_pools=(draft,)
        )
        group = resolve_hybrid_device_pool_group(
            kvcache=kvcache,
            page_size=2,
            params=params,
            components={ComponentType.FULL, ComponentType.SWA},
        )
        self.assertEqual(group.num_layers, 3)
        self.assertEqual(
            [group.entry_map[n].layer_mapping for n in (PoolName.KV, PoolName.SWA)],
            [{1: (0, 1, 2, 3)}, {0: (0, 2), 2: (1, 3)}],
        )
        draft.follows_target_swa_ids = True
        group = resolve_hybrid_device_pool_group(
            kvcache=kvcache,
            page_size=2,
            params=params,
            components={ComponentType.FULL, ComponentType.SWA},
        )
        self.assertEqual(
            [group.entry_map[n].layer_mapping for n in (PoolName.KV, PoolName.SWA)],
            [{1: (0, 1)}, {0: (0, 2), 2: (1, 3, 4, 5)}],
        )
        draft.post_capture_active = True
        draft_spans = {
            draft.k_buffer[0].data_ptr(): 28,
            draft.v_buffer[0].data_ptr(): 28,
        }
        draft._post_capture_owner = SimpleNamespace(
            get_final_buffer_spans=draft_spans.copy
        )
        for follows_swa in (False, True):
            with self.subTest(follows_swa=follows_swa):
                draft.follows_target_swa_ids = follows_swa
                group = resolve_hybrid_device_pool_group(
                    kvcache=kvcache,
                    page_size=2,
                    params=params,
                    components={ComponentType.FULL, ComponentType.SWA},
                )
                # Fused K/V views share storage, which Mooncake registers once.
                target_storages = (
                    buffer.untyped_storage()
                    for pool in (kvcache.full_kv_pool, kvcache.swa_kv_pool)
                    for buffer in (*pool.k_buffer, *pool.v_buffer)
                )
                expected = {
                    storage.data_ptr(): storage.nbytes() for storage in target_storages
                }
                self.assertEqual(
                    self._register_mooncake_buffers(group), expected | draft_spans
                )
        draft_spans.pop(draft.v_buffer[0].data_ptr())
        with self.assertRaisesRegex(RuntimeError, "Missing post-capture buffer span"):
            self._register_mooncake_buffers(group)

    def test_dsa_compact_indexer_skips_zero_row_placeholders(self):
        from sglang.srt.mem_cache.memory_pool import DSATokenToKVPool

        def dsa_pool(layers, active_layers):
            return DSATokenToKVPool(
                size=64,
                page_size=64,
                dtype=torch.bfloat16,
                kv_lora_rank=2,
                qk_rope_head_dim=1,
                layer_num=layers,
                device="cpu",
                enable_memory_saver=False,
                index_head_dim=128,
                index_buf_size=64,
                kv_cache_dim=3,
                skip_topk_layers=[
                    layer not in active_layers for layer in range(layers)
                ],
            )

        target = dsa_pool(4, active_layers={0, 2})
        params = SimpleNamespace(
            mtp_draft_device_pools=(), sidecar_draft_device_pools=()
        )
        group = resolve_hybrid_device_pool_group(
            kvcache=target,
            page_size=64,
            params=params,
            components={ComponentType.FULL},
        )
        self.assertEqual(group.num_layers, 4)
        self.assertTrue(group.rank_replicated)
        self.assertEqual(
            group.entry_map[PoolName.KV].layer_mapping, {0: 0, 1: 1, 2: 2, 3: 3}
        )
        indexer = group.entry_map[PoolName.INDEXER]
        self.assertEqual(indexer.layer_mapping, {0: 0, 2: 1})
        self.assertEqual(len(indexer.components[0]), 2)
        self.assertIs(indexer.components[0][0], target.index_k_with_scale_buffer[0])
        self.assertIs(indexer.components[0][1], target.index_k_with_scale_buffer[2])
        # Sparse layer_mapping skips unmapped layers in range-meta queries (e.g. Mooncake).
        self.assertIsNone(indexer.get_prepared_layers_range_meta([0], range(1, 2)))
        ptrs, sizes, offsets = indexer.get_prepared_layers_range_meta([0], range(0, 3))
        self.assertEqual(
            ptrs,
            [
                [
                    target.index_k_with_scale_buffer[0].data_ptr(),
                    target.index_k_with_scale_buffer[2].data_ptr(),
                ]
            ],
        )
        self.assertEqual(len(sizes[0]), 2)
        self.assertEqual(len(offsets[0]), 2)

        draft1 = dsa_pool(1, active_layers={0})
        group_draft = resolve_hybrid_device_pool_group(
            kvcache=target,
            page_size=64,
            params=SimpleNamespace(
                mtp_draft_device_pools=(draft1,), sidecar_draft_device_pools=()
            ),
            components={ComponentType.FULL},
        )
        indexer_draft = group_draft.entry_map[PoolName.INDEXER]
        self.assertEqual(indexer_draft.layer_mapping, {0: (0, 2), 2: 1})
        self.assertIs(
            indexer_draft.components[0][2], draft1.index_k_with_scale_buffer[0]
        )

        # Draft depth 1 packs onto target layer 1, which has no index-K buffer.
        draft2 = dsa_pool(2, active_layers={0, 1})
        with self.assertRaisesRegex(ValueError, "must store index-K"):
            resolve_hybrid_device_pool_group(
                kvcache=target,
                page_size=64,
                params=SimpleNamespace(
                    mtp_draft_device_pools=(draft2,), sidecar_draft_device_pools=()
                ),
                components={ComponentType.FULL},
            )

    def test_plain_mha_packs_k_then_v_per_page(self):
        from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool

        class _SubMHAPool(MHATokenToKVPool):
            pass

        def mha_pool(cls=MHATokenToKVPool, page_size=2):
            return cls(
                size=6,
                page_size=page_size,
                dtype=torch.bfloat16,
                head_num=1,
                head_dim=3,
                v_head_dim=5,
                layer_num=2,
                device="cpu",
                enable_memory_saver=False,
                enable_alt_stream=False,
            )

        params = SimpleNamespace(
            mtp_draft_device_pools=(), sidecar_draft_device_pools=()
        )

        def resolve(kvcache, dcp_size=1):
            from sglang.srt.runtime_context import get_context

            with get_context().override_server_args(dcp_size=dcp_size):
                return resolve_hybrid_device_pool_group(
                    kvcache=kvcache,
                    page_size=2,
                    params=params,
                    components={ComponentType.FULL},
                )

        kvcache = mha_pool()
        group = resolve(kvcache)
        self.assertEqual(group.num_layers, 2)
        self.assertFalse(group.rank_replicated)
        self.assertEqual(set(group.entry_map), {PoolName.KV})
        kv = group.entry_map[PoolName.KV]
        self.assertEqual(kv.layer_mapping, {0: (0, 2), 1: (1, 3)})
        self.assertEqual(kv.prepare_locations(torch.tensor([2, 3])), [2])
        # One page object: K of both layers (2 tokens x 6 B each), then V (x 10 B).
        _, sizes, offsets = kv.get_prepared_layer_range_meta([2], 1)
        self.assertEqual(sizes, [[12, 20]])
        self.assertEqual(offsets, [[12, 44]])

        with self.assertRaisesRegex(ValueError, "plain MHA"):
            resolve(kvcache, dcp_size=2)
        with self.assertRaisesRegex(ValueError, "plain MHA"):
            resolve(mha_pool(page_size=4))
        with self.assertRaisesRegex(ValueError, "plain MHA"):
            resolve(mha_pool(cls=_SubMHAPool))
        hnd_pool = mha_pool()
        hnd_pool.use_hnd = True
        hnd_pool.kv_cache_layout = "hnd"
        with self.assertRaisesRegex(ValueError, "NHD layout"):
            resolve(hnd_pool)
        vec_pool = mha_pool()
        vec_pool.kv_cache_layout = "vectorized_5d"
        with self.assertRaisesRegex(ValueError, "NHD layout"):
            resolve(vec_pool)
        params.mtp_draft_device_pools = (object(),)
        with self.assertRaisesRegex(ValueError, "plain MHA"):
            resolve(kvcache)


if __name__ == "__main__":
    unittest.main()
