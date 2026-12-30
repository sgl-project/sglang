"""Unit tests for the UMBP direct linker's rank-replicated key handling."""

import ctypes
import os
import unittest
from enum import Enum
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.environ import envs
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.hicache_storage import PoolHitPolicy, PoolName, PoolTransfer
from sglang.srt.mem_cache.hybrid_cache.linker_pool_assembler import DevicePoolEntry
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
from sglang.srt.mem_cache.storage.umbp import umbp_direct_linker, umbp_store
from sglang.srt.mem_cache.storage.umbp.umbp_direct_linker import (
    UMBPDirectLinker,
    _ordered_layers,
    _storage_suffix,
)
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.runtime_context import get_context, get_parallel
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
        self.assertEqual(
            entry.get_prepared_layers_range_meta([1], [3]),
            (
                [[buffers[0][1].data_ptr(), buffers[2][1].data_ptr()]],
                [[3, 7]],
                [[0, 8]],
            ),
        )
        self.assertEqual(
            entry.get_prepared_layers_range_meta([1], [3, 5]),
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


class TestUnifiedKeys(CustomTestCase):
    def _make_linker(self, head_partition, client=None, *, pp_size=1):
        common = dict(
            size=10,
            page_size=2,
            dtype=torch.bfloat16,
            device="cpu",
            enable_memory_saver=False,
            head_num=4,
            head_dim=8,
            kv_cache_layout="nhd",
            enable_alt_stream=False,
        )
        components = {ComponentType.FULL}
        if pp_size > 1:
            from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool

            components.add(ComponentType.SWA)
            pool = SWAKVPool(
                size_swa=10,
                swa_attention_layer_ids=[0, 2],
                full_attention_layer_ids=[1],
                **common,
            )
        else:
            pool = MHATokenToKVPool(layer_num=3, **common)
        params = CacheInitParams(
            disable=False,
            req_to_token_pool=None,
            token_to_kv_pool_allocator=SimpleNamespace(get_kvcache=lambda: pool),
            page_size=pool.page_size,
            pp_size=pp_size,
        )
        config = SimpleNamespace(
            dram=SimpleNamespace(capacity_bytes=0),
            ssd=SimpleNamespace(ssd_backend="file"),
            distributed=None,
            standalone_process=None,
        )
        # Only the external Mori client and its configuration are simulated.
        imported = (
            lambda cfg: client,
            SimpleNamespace(from_environment=lambda: config),
            SimpleNamespace(Standalone="standalone"),
            None,
            None,
            None,
            None,
            None,
        )
        with (
            mock.patch.object(umbp_store, "_import_umbp_client", return_value=imported),
            mock.patch.dict(os.environ, UMBP_LAYER_GROUP="2"),
            get_context().override_server_args(
                served_model_name="model",
                hicache_storage_key_scheme="rank-suffix" if pp_size > 1 else "unified",
                hicache_storage_head_partition=head_partition,
            ),
            get_parallel().override(attn_tp_rank=0, attn_dcp_rank=0),
        ):
            linker = UMBPDirectLinker(
                None,
                params,
                components=components,
                extra_config={"extra_backend_tag": "tenant"},
            )
        self.addCleanup(linker.close)
        return linker, pool

    def test_pipeline_prefix_requires_all_stages_and_only_the_final_window(self):
        missing = set()
        mode = Enum("DeploymentMode", "Local StandaloneProcess")
        client = SimpleNamespace(
            get_deployment_mode=lambda: mode.Local,
            supports_ranged_io=lambda: True,
            register_memory=lambda ptr, size: True,
            batch_exists=lambda keys: [
                not any(key.endswith(suffix) for suffix in missing) for key in keys
            ],
        )
        linker, _ = self._make_linker(None, client, pp_size=3)
        transfers = [
            PoolTransfer(name=PoolName.KV, keys=list("abcde")),
            PoolTransfer(
                name=PoolName.SWA,
                keys=list("de"),
                hit_policy=PoolHitPolicy.TRAILING_PAGES,
            ),
        ]
        # Two pages per call. Only the middle stage lacks a full-attention
        # page, and only the last stage lacks part of the trailing window.
        with envs.UMBP_PP_EXISTS_KEYS_PER_CALL.override(6):
            missing.add("e_tp0_cp0_pp1_kv")
            self.assertEqual(linker.lookup("r", transfers), [1, 2, 3, 4])
            missing.add("d_tp0_cp0_pp2_swa")
            self.assertEqual(linker.lookup("r", transfers), [1, 2, 3])
            missing.add("a_tp0_cp0_pp2_swa")
            self.assertEqual(linker.lookup("r", transfers), [3])
            missing.add("a_tp0_cp0_pp0_kv")
            self.assertEqual(linker.lookup("r", transfers), [])

    def test_mori_rejects_several_head_groups_per_rank(self):
        with self.assertRaisesRegex(ValueError, "one KV head group per rank"):
            self._make_linker(head_partition=2)

    def test_unified_offload_and_layer_wise_restore(self):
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

        mode = Enum("DeploymentMode", "Local StandaloneProcess")
        client = SimpleNamespace(
            get_deployment_mode=lambda: mode.Local,
            supports_ranged_io=lambda: True,
            register_memory=lambda ptr, size: True,
            batch_put_ranges_from_ptr=put,
            batch_get_ranges_into_ptr=get,
            batch_exists=lambda keys: [key in objects for key in keys],
        )
        linker, pool = self._make_linker(head_partition=4, client=client)
        entry = linker.pools[PoolName.KV]
        buffers = [
            buffer.view(torch.int16)
            for pair in zip(pool.k_buffer, pool.v_buffer, strict=True)
            for buffer in pair
        ]
        for i, buffer in enumerate(buffers):
            buffer.copy_(torch.arange(buffer.numel()).reshape_as(buffer) + 1000 * i)
        # A packed page carries six ranges, so each call holds one object.
        self.enterContext(mock.patch.object(umbp_direct_linker, "RANGES_PER_CALL", 6))
        range_meta = self.enterContext(
            mock.patch.object(
                entry,
                "get_prepared_layers_range_meta",
                wraps=entry.get_prepared_layers_range_meta,
            )
        )
        counter_index = linker.layer_done_counter.update_producer()
        ready = SimpleNamespace(synchronize=lambda: None)
        source_slots = torch.tensor([6, 7, 2, 3])
        dest_slots = torch.tensor([8, 9, 4, 5])
        offload = PoolTransfer(
            name=PoolName.KV, keys=["a", "b"], host_indices=source_slots
        )
        self.assertTrue(linker._run_offload([([offload], ready)]))
        self.assertEqual(linker._page_exists(["a", "b"], offload), [True, True])
        (suffix,) = linker.storage.linker_pool_suffixes[PoolName.KV]
        self.assertRegex(suffix, r"^ukv1-[0-9a-f]{16}_L0-3_H0$")
        for page, start in (("a", 6), ("b", 2)):
            expected = torch.stack([b[start : start + 2] for b in buffers])
            self.assertEqual(
                objects[f"tenant_model-dtype_bfloat16_{page}_{suffix}"],
                expected.numpy().tobytes(),
            )

        load = PoolTransfer(name=PoolName.KV, keys=["a", "b"], host_indices=dest_slots)
        linker._run_layer_wise_batch(
            counter_index, linker._build_load_plans([[load]]), ready
        )
        self.assertTrue(linker.finish_layer_wise_loading(counter_index))
        for buffer in buffers:
            torch.testing.assert_close(buffer[dest_slots], buffer[source_slots])
        # Ranges are built once per plan and layer group, then split by call.
        self.assertEqual(
            [call.args[0] for call in range_meta.call_args_list],
            [[6, 2], [8, 4], [8, 4]],
        )


if __name__ == "__main__":
    unittest.main()
