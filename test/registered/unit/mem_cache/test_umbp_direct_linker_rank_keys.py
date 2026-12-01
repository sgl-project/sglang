"""Unit tests for the UMBP direct linker's rank-replicated key handling."""

import ctypes
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

import sglang.srt.mem_cache.unified_cache.unified_cache_linker as unified_cache_linker
from sglang.srt.mem_cache.hicache_storage import PoolName, PoolTransfer
from sglang.srt.mem_cache.hybrid_cache.linker_key_identity import (
    _head_group_entry,
)
from sglang.srt.mem_cache.hybrid_cache.linker_pool_assembler import DevicePoolEntry
from sglang.srt.mem_cache.storage.umbp import umbp_direct_linker
from sglang.srt.mem_cache.storage.umbp.umbp_direct_linker import (
    UMBPDirectLinker,
    _ordered_layers,
    _PoolRangePlan,
    _storage_suffix,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=11, suite="base-a-test-cpu")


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
        linker.pool_layers = {PoolName.SWA: [3, 5]}
        plan = _PoolRangePlan(PoolName.SWA, ["page"], [1], entry)
        self.assertEqual(
            entry.get_prepared_layers_range_meta(plan.locations, [3]),
            (
                [[buffers[0][1].data_ptr(), buffers[2][1].data_ptr()]],
                [[3, 7]],
                [[0, 8]],
            ),
        )
        self.assertEqual(
            linker._all_layer_ranges(plan),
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


class TestUnifiedHeadGroups(CustomTestCase):
    def test_head_group_offload_and_layer_wise_restore(self):
        buffers = [
            torch.arange(12 * 4 * 8, dtype=torch.int16).reshape(12, 4, 8) + 1000 * i
            for i in range(6)
        ]
        entry = DevicePoolEntry(
            name=PoolName.KV,
            indices_from_pool=PoolName.KV,
            device_pool=None,
            components=[buffers],
            layer_mapping={0: (0, 1), 1: (2, 3), 2: (4, 5)},
            page_size=2,
            rows_are_pages=False,
        )
        objects = {}

        def put(keys, object_sizes, ptrs, sizes, offsets):
            for key, size, ptr_row, size_row, offset_row in zip(
                keys, object_sizes, ptrs, sizes, offsets, strict=True
            ):
                payload = bytearray(size)
                for ptr, length, offset in zip(
                    ptr_row, size_row, offset_row, strict=True
                ):
                    payload[offset : offset + length] = ctypes.string_at(ptr, length)
                objects[key] = bytes(payload)
            return [True] * len(keys)

        def get(keys, ptrs, sizes, offsets):
            for key, ptr_row, size_row, offset_row in zip(
                keys, ptrs, sizes, offsets, strict=True
            ):
                for ptr, length, offset in zip(
                    ptr_row, size_row, offset_row, strict=True
                ):
                    ctypes.memmove(ptr, objects[key][offset : offset + length], length)
            return [True] * len(keys)

        linker = UMBPDirectLinker.__new__(UMBPDirectLinker)
        linker._unified_layout = SimpleNamespace(suffixes={PoolName.KV: ["H0", "H1"]})
        linker.storage = SimpleNamespace(
            config_prefix="tenant_model",
            client=SimpleNamespace(
                batch_put_ranges_from_ptr=put,
                batch_get_ranges_into_ptr=get,
                batch_exists=lambda keys: [key in objects for key in keys],
            ),
        )
        grouped_entry = _head_group_entry(entry, 2)
        linker.pools = {PoolName.KV: grouped_entry}
        linker.pool_layers = {PoolName.KV: [0, 1, 2]}
        linker.layer_group = 2
        linker.num_layers = 3
        linker._async_offload_index_snapshot = False
        linker._stats = {"offload": 0, "offload_batches": 0}
        self.enterContext(mock.patch.object(umbp_direct_linker, "RANGES_PER_CALL", 12))
        range_meta = self.enterContext(
            mock.patch.object(
                grouped_entry,
                "get_prepared_layers_range_meta",
                wraps=grouped_entry.get_prepared_layers_range_meta,
            )
        )
        linker.layer_done_counter = unified_cache_linker.LayerWiseLoadCounter(3)
        counter_index = linker.layer_done_counter.update_producer()
        ready = SimpleNamespace(synchronize=lambda: None)
        source_slots = torch.tensor([6, 7, 2, 3])
        dest_slots = torch.tensor([8, 9, 4, 5])
        offload = PoolTransfer(
            name=PoolName.KV, keys=["a", "b"], host_indices=source_slots
        )
        self.assertTrue(linker._run_offload([([offload], ready)]))
        self.assertEqual(linker._page_exists(["a", "b"], offload), [True, True])
        for page, start in (("a", 6), ("b", 2)):
            for group in range(2):
                expected = (
                    torch.stack(
                        [
                            b[start : start + 2, group * 2 : group * 2 + 2]
                            for b in buffers
                        ]
                    )
                    .numpy()
                    .tobytes()
                )
                self.assertEqual(objects[f"tenant_model_{page}_H{group}"], expected)

        load = PoolTransfer(name=PoolName.KV, keys=["a", "b"], host_indices=dest_slots)
        linker._run_layer_wise_batch(
            counter_index, linker._build_load_plans([[load]]), ready
        )
        self.assertTrue(linker.finish_layer_wise_loading(counter_index))
        for buffer in buffers:
            torch.testing.assert_close(buffer[dest_slots], buffer[source_slots])
        self.assertEqual(
            [call.args[0] for call in range_meta.call_args_list],
            [[3], [1], [4], [2], [4], [2]],
        )


if __name__ == "__main__":
    unittest.main()
