"""Unit tests for the UMBP direct linker's rank-replicated key handling."""

import unittest
from types import SimpleNamespace

import torch

from sglang.srt.mem_cache.hicache_storage import PoolName, PoolTransfer
from sglang.srt.mem_cache.hybrid_cache.linker_pool_assembler import DevicePoolEntry
from sglang.srt.mem_cache.storage.umbp.umbp_direct_linker import (
    UMBPDirectLinker,
    _ordered_layers,
    _PoolRangePlan,
    _storage_suffix,
)
from sglang.srt.mem_cache.storage.umbp.umbp_store import UMBPStore
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=11, suite="base-a-test-cpu")


class TestStorageSuffix(CustomTestCase):
    def test_replicated_group_drops_the_tp_term(self):
        # MLA/DSA pages are byte-identical on every attention TP rank, so every
        # rank has to name the same object or the store holds tp_size copies.
        suffixes = {
            _storage_suffix(
                rank_replicated=True,
                tp_rank=rank,
                tp_size=8,
                attn_cp_rank=0,
                pp_rank=0,
            )
            for rank in range(8)
        }
        self.assertEqual(suffixes, {"cp0_pp0"})

    def test_sharded_group_keeps_one_keyspace_per_rank(self):
        suffixes = [
            _storage_suffix(
                rank_replicated=False,
                tp_rank=rank,
                tp_size=8,
                attn_cp_rank=0,
                pp_rank=0,
            )
            for rank in range(8)
        ]
        self.assertEqual(len(set(suffixes)), 8)
        self.assertEqual(suffixes[3], "tp3of8_cp0_pp0")
        self.assertEqual(
            _storage_suffix(
                rank_replicated=False,
                tp_rank=3,
                tp_size=4,
                attn_cp_rank=0,
                pp_rank=0,
            ),
            "tp3of4_cp0_pp0",
        )

    def test_cp_and_pp_shard_even_when_replicated(self):
        # CP shards the sequence and PP shards layers, so neither may collapse.
        self.assertEqual(
            _storage_suffix(
                rank_replicated=True, tp_rank=0, tp_size=1, attn_cp_rank=1, pp_rank=2
            ),
            "cp1_pp2",
        )
        self.assertNotEqual(
            _storage_suffix(
                rank_replicated=True, tp_rank=0, tp_size=1, attn_cp_rank=0, pp_rank=0
            ),
            _storage_suffix(
                rank_replicated=True, tp_rank=0, tp_size=1, attn_cp_rank=1, pp_rank=0
            ),
        )


class TestDirectLinkerKeys(CustomTestCase):
    def test_keys_carry_the_page_layout(self):
        """UMBP direct-linker keys must change when the pool's page layout changes."""
        entry = DevicePoolEntry(
            name=PoolName.SWA,
            indices_from_pool=PoolName.SWA,
            device_pool=None,
            components=[[torch.zeros((4, 8), dtype=torch.uint8)]],
            layer_mapping={0: 0},
            page_size=2,
            rows_are_pages=True,
        )
        store = SimpleNamespace(
            registered_pools={PoolName.SWA: entry},
            kv_rank_suffix="tp0of2_cp0_pp0",
            config_prefix=None,
        )
        keys, multiplier = UMBPStore._get_hybrid_page_component_keys(
            store, ["p0"], PoolTransfer(name=PoolName.SWA, keys=["p0"])
        )
        self.assertEqual(multiplier, 1)
        self.assertEqual(keys, [f"p0_tp0of2_cp0_pp0_{PoolName.SWA}_{entry.key_tag}"])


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
