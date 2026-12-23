"""Unit tests for the UMBP direct linker's rank-replicated key handling."""

import unittest
from types import SimpleNamespace

import torch

from sglang.srt.mem_cache.hicache_storage import PoolName, PoolTransfer
from sglang.srt.mem_cache.hybrid_cache.linker_pool_assembler import DevicePoolEntry
from sglang.srt.mem_cache.storage.umbp.umbp_direct_linker import (
    UMBPDirectLinker,
    _ordered_layers,
    _pool_storage_suffixes,
    _PoolRangePlan,
    _storage_suffix,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestStorageSuffix(CustomTestCase):
    def test_replicated_group_drops_the_tp_term(self):
        # MLA/DSA pages are byte-identical on every attention TP rank, so every
        # rank has to name the same object or the store holds tp_size copies.
        suffixes = {
            _storage_suffix(
                rank_replicated=True, tp_rank=rank, attn_cp_rank=0, pp_rank=0
            )
            for rank in range(8)
        }
        self.assertEqual(suffixes, {"cp0_pp0"})

    def test_sharded_group_keeps_one_keyspace_per_rank(self):
        suffixes = [
            _storage_suffix(
                rank_replicated=False, tp_rank=rank, attn_cp_rank=0, pp_rank=0
            )
            for rank in range(8)
        ]
        self.assertEqual(len(set(suffixes)), 8)
        self.assertEqual(suffixes[3], "tp3_cp0_pp0")

    def test_cp_and_pp_shard_even_when_replicated(self):
        # CP shards the sequence and PP shards layers, so neither may collapse.
        self.assertEqual(
            _storage_suffix(rank_replicated=True, tp_rank=0, attn_cp_rank=1, pp_rank=2),
            "cp1_pp2",
        )
        self.assertNotEqual(
            _storage_suffix(rank_replicated=True, tp_rank=0, attn_cp_rank=0, pp_rank=0),
            _storage_suffix(rank_replicated=True, tp_rank=0, attn_cp_rank=1, pp_rank=0),
        )

    def test_compact_dsa_indexer_gets_distinct_umbp_object_key(self):
        dense_entry = DevicePoolEntry(
            name=PoolName.INDEXER,
            indices_from_pool=PoolName.KV,
            device_pool=SimpleNamespace(
                index_k_with_scale_buffer=[
                    torch.empty((4, 8), dtype=torch.uint8) for _ in range(3)
                ]
            ),
            components=[[torch.empty((4, 8), dtype=torch.uint8) for _ in range(3)]],
            layer_mapping={0: 0, 1: 1, 2: 2},
            page_size=2,
            rows_are_pages=True,
        )
        compact_entry = DevicePoolEntry(
            name=PoolName.INDEXER,
            indices_from_pool=PoolName.KV,
            device_pool=SimpleNamespace(
                index_k_with_scale_buffer=[
                    torch.empty((4, 8), dtype=torch.uint8),
                    torch.empty((0, 8), dtype=torch.uint8),
                    torch.empty((4, 8), dtype=torch.uint8),
                ]
            ),
            components=[[torch.empty((4, 8), dtype=torch.uint8) for _ in range(2)]],
            layer_mapping={0: 0, 2: 1},
            page_size=2,
            rows_are_pages=True,
        )
        self.assertEqual(
            _pool_storage_suffixes({PoolName.INDEXER: dense_entry}, "cp0_pp0"), {}
        )
        compact_suffixes = _pool_storage_suffixes(
            {PoolName.INDEXER: compact_entry}, "cp0_pp0"
        )
        self.assertTrue(
            compact_suffixes[PoolName.INDEXER].startswith("cp0_pp0_idxcompact_")
        )
        seen = []

        class _FakeStorage:
            def _get_hybrid_page_component_keys(
                self, page_keys, transfer, *, rank_suffix=None
            ):
                seen.append(rank_suffix)
                suffix = rank_suffix or "cp0_pp0"
                return [f"{k}_{suffix}_{transfer.name}" for k in page_keys], 1

        linker = UMBPDirectLinker.__new__(UMBPDirectLinker)
        linker.storage = _FakeStorage()
        linker.pools = {PoolName.INDEXER: compact_entry}
        linker._pool_suffixes = compact_suffixes
        keys, mult = linker._object_keys_for_pages(
            ["p0"], PoolTransfer(PoolName.INDEXER, keys=["p0"])
        )
        self.assertEqual(mult, 1)
        self.assertEqual(seen, [compact_suffixes[PoolName.INDEXER]])
        self.assertEqual(
            keys, [f"p0_{compact_suffixes[PoolName.INDEXER]}_{PoolName.INDEXER}"]
        )


class TestPackedDraftRanges(CustomTestCase):
    def test_target_and_draft_share_a_transfer_layer(self):
        buffers = [torch.zeros((4, width), dtype=torch.uint8) for width in (3, 5, 7)]
        entry = DevicePoolEntry(
            name=PoolName.SWA,
            indices_from_pool=PoolName.SWA,
            device_pool=None,
            components=[buffers],
            layer_mapping={3: (0, 2), 5: 1},
            page_size=2,
            rows_are_pages=True,
        )
        self.assertEqual(_ordered_layers(entry), [3, 5])
        linker = UMBPDirectLinker.__new__(UMBPDirectLinker)
        linker.pools = {PoolName.SWA: entry}
        plan = _PoolRangePlan(PoolName.SWA, ["page"], [1], 1)
        self.assertEqual(
            linker._layer_group_ranges(plan, [3]),
            (
                [[buffers[0][1].data_ptr(), buffers[2][1].data_ptr()]],
                [[3, 7]],
                [[0, 8]],
            ),
        )
        self.assertEqual(
            linker._layer_group_ranges(plan, [3, 5]),
            (
                [
                    [
                        buffers[0][1].data_ptr(),
                        buffers[2][1].data_ptr(),
                        buffers[1][1].data_ptr(),
                    ]
                ],
                [[3, 7, 5]],
                [[0, 8, 3]],
            ),
        )
        entry.layer_mapping = {3: (0, 1), 5: 1}
        with self.assertRaisesRegex(ValueError, "maps buffer 1 more than once"):
            _ordered_layers(entry)


if __name__ == "__main__":
    unittest.main()
