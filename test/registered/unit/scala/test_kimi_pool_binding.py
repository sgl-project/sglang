# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import unittest
from math import prod
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.configs.mamba_utils import KimiLinearStateShape
from sglang.srt.environ import envs
from sglang.srt.managers.req import ReqKvInfo
from sglang.srt.mem_cache.kv_cache_configurator import KVCacheConfigurator
from sglang.srt.mem_cache.memory_pool import (
    HybridLinearKVPool,
    HybridReqToTokenPool,
    MambaPool,
    MLATokenToKVPool,
)
from sglang.srt.mem_cache.static_kv_storage import acquire_rows
from sglang.srt.runtime_context import get_context
from sglang.srt.scala.hybrid_pool import (
    ScalaHybridLinearKVPool,
    ScalaHybridMambaPool,
    ScalaHybridReqToTokenPool,
    ScalaKimiK3HybridReqToTokenPool,
    ScalaKimiK3MLATokenToKVPool,
    ScalaKimiMLATokenToKVPool,
)
from sglang.srt.scala.kimi import (
    KIMI_LINEAR_48B_KDA_LAYER_IDS,
    KIMI_LINEAR_48B_MLA_LAYER_IDS,
)
from sglang.srt.scala.kimi_k3 import (
    KIMI_K3_KDA_LAYER_IDS,
    KIMI_K3_MLA_LAYER_IDS,
    kimi_k3_mla_resident_layer_ids,
    kimi_k3_resident_layer_ids,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def kimi_hf_config(num_hidden_layers=27):
    return SimpleNamespace(
        model_type="kimi_linear",
        architectures=("KimiLinearForCausalLM",),
        num_hidden_layers=num_hidden_layers,
        linear_layer_ids=list(KIMI_LINEAR_48B_KDA_LAYER_IDS),
        full_attention_layer_ids=list(KIMI_LINEAR_48B_MLA_LAYER_IDS),
    )


def kda_cache_params():
    return SimpleNamespace(
        shape=SimpleNamespace(
            conv=[(3, 2), (2, 4)],
            temporal=(2, 3, 4),
            conv_shard_groups=None,
        ),
        dtype=SimpleNamespace(conv=torch.bfloat16, temporal=torch.float32),
        is_kda=True,
    )


def rank_local_kda_cache_params(tp_size):
    return SimpleNamespace(
        shape=KimiLinearStateShape.create(
            tp_world_size=tp_size,
            num_heads=4,
            head_dim=2,
            conv_kernel_size=4,
        ),
        dtype=SimpleNamespace(conv=torch.bfloat16, temporal=torch.float32),
        is_kda=True,
    )


class TestKimiPoolBinding(unittest.TestCase):
    @staticmethod
    def _kda_pool(tp_size):
        with get_context().override_server_args(enable_int8_mamba_checkpoint=False):
            return ScalaHybridReqToTokenPool(
                size=2,
                mamba_size=2,
                mamba_spec_state_size=3,
                row_width=8,
                device="cpu",
                enable_memory_saver=False,
                cache_params=rank_local_kda_cache_params(tp_size),
                mamba_layer_ids=list(KIMI_LINEAR_48B_KDA_LAYER_IDS),
                enable_mamba_extra_buffer=False,
                enable_overlap_schedule=False,
            ).mamba_pool

    def test_tp_uses_rank_local_kda_geometry_while_mla_stays_replicated(self):
        tp1_kda = self._kda_pool(1)
        tp2_kda = self._kda_pool(2)

        def storage_bytes(pool):
            return sum(
                storage.buffer.numel() * storage.buffer.element_size()
                for storage in pool.canonical_hosts
            )

        self.assertEqual(tp2_kda.get_kv_size_bytes() * 2, tp1_kda.get_kv_size_bytes())
        self.assertEqual(storage_bytes(tp2_kda) * 2, storage_bytes(tp1_kda))

        mla_args = dict(
            size=5,
            dtype=torch.bfloat16,
            page_size=1,
            layer_num=len(KIMI_LINEAR_48B_MLA_LAYER_IDS),
            device="cpu",
            enable_memory_saver=False,
            kv_lora_rank=4,
            qk_rope_head_dim=2,
        )
        with get_context().override_server_args(scala_resident_layers=None):
            rank0_mla = ScalaKimiMLATokenToKVPool(**mla_args)
            rank1_mla = ScalaKimiMLATokenToKVPool(**mla_args)
        self.assertEqual(rank0_mla.get_kv_size_bytes(), rank1_mla.get_kv_size_bytes())

    def test_scala_ledger_uses_virtual_allocator_and_local_pool_geometry(self):
        from sglang.srt.scala import kv_cache_configurator as scala_configurator
        from sglang.srt.scala.allocator import ScalaPagedTokenToKVPoolAllocator

        class FakeHybridReqPool:
            pass

        local_pool = SimpleNamespace(page_size=64, set_scala_paged_state_layout=Mock())
        allocator = ScalaPagedTokenToKVPoolAllocator(
            256,
            page_size=128,
            dtype=torch.bfloat16,
            device="cpu",
            kvcache=Mock(spec=HybridLinearKVPool, full_kv_pool=local_pool),
            need_sort=False,
        )
        req_pool = FakeHybridReqPool()
        with (
            patch.object(
                scala_configurator,
                "get_parallel",
                return_value=SimpleNamespace(attn_dcp_size=2, attn_dcp_rank=1),
            ),
            patch.object(
                scala_configurator,
                "get_exec",
                return_value=SimpleNamespace(
                    mamba=SimpleNamespace(enable_mamba_extra_buffer=False)
                ),
            ),
            patch.object(scala_configurator, "mamba_cache_chunk_size") as chunk_size,
            patch.object(scala_configurator, "mamba_track_grid") as track_grid,
            patch.object(
                scala_configurator, "ScalaHybridReqToTokenPool", FakeHybridReqPool
            ),
        ):
            scala_configurator.ScalaKVCacheConfigurator._attach_scala_ledger(
                SimpleNamespace(), allocator, req_pool
            )

        ledger = allocator.scala_ledger
        layout = ledger.paged_state_layout
        self.assertEqual(layout.allocator_page_size, 128)
        self.assertEqual(layout.physical_page_size, 64)
        self.assertEqual(layout.dcp_size, 2)
        self.assertEqual(layout.dcp_rank, 1)
        self.assertTrue(ledger.track_request_slots)
        local_pool.set_scala_paged_state_layout.assert_called_once_with(layout)
        self.assertIs(ledger.request_table, req_pool)
        # Without the extra buffer no checkpoint slot is tracked.
        chunk_size.assert_not_called()
        track_grid.assert_not_called()
        self.assertEqual(
            (ledger.mamba_cache_chunk_size, ledger.mamba_track_interval), (0, 0)
        )

    def test_kimi_k3_uses_native_rank_local_pools(self):
        with get_context().override_server_args(
            enable_int8_mamba_checkpoint=False,
            scala_resident_layers=None,
        ):
            req_pool = ScalaKimiK3HybridReqToTokenPool(
                size=2,
                mamba_size=2,
                mamba_spec_state_size=3,
                row_width=8,
                device="cpu",
                enable_memory_saver=False,
                cache_params=kda_cache_params(),
                mamba_layer_ids=list(KIMI_K3_KDA_LAYER_IDS),
                enable_mamba_extra_buffer=False,
                enable_overlap_schedule=False,
            )
        self.assertEqual(req_pool.mamba_pool.streamed_layer_ids, KIMI_K3_KDA_LAYER_IDS)
        self.assertEqual(
            tuple(req_pool.mamba_map),
            KIMI_K3_KDA_LAYER_IDS,
        )
        # The map holds SGLang's native ordinals; read as the backend reads it,
        # an ordinal resolves to one of two arenas, alternating.
        self.assertEqual(
            list(req_pool.mamba_map.values()), list(range(len(KIMI_K3_KDA_LAYER_IDS)))
        )
        arenas = req_pool.mamba_pool.mamba_cache.temporal
        for ordinal, layer_id in enumerate(KIMI_K3_KDA_LAYER_IDS):
            state = req_pool.mamba_pool.mamba2_layer_cache(req_pool.mamba_map[layer_id])
            self.assertEqual(state.temporal.data_ptr(), arenas[ordinal % 2].data_ptr())
        self.assertNotEqual(arenas[0].data_ptr(), arenas[1].data_ptr())

        with get_context().override_server_args(scala_resident_layers=None):
            mla_pool = self._k3_mla_pool()
        self.assertEqual(len(mla_pool.kv_buffer), len(KIMI_K3_MLA_LAYER_IDS))
        self.assertEqual(len({tensor.data_ptr() for tensor in mla_pool.kv_buffer}), 2)
        self.assertEqual(len(mla_pool.canonical_host.layers), 24)

    def _k3_req_pool(self):
        return ScalaKimiK3HybridReqToTokenPool(
            size=2,
            mamba_size=2,
            mamba_spec_state_size=3,
            row_width=8,
            device="cpu",
            enable_memory_saver=False,
            cache_params=kda_cache_params(),
            mamba_layer_ids=list(KIMI_K3_KDA_LAYER_IDS),
            enable_mamba_extra_buffer=False,
            enable_overlap_schedule=False,
        )

    def _k3_mla_pool(self):
        return ScalaKimiK3MLATokenToKVPool(
            size=5,
            dtype=torch.bfloat16,
            page_size=1,
            layer_num=len(KIMI_K3_MLA_LAYER_IDS),
            device="cpu",
            enable_memory_saver=False,
            kv_lora_rank=4,
            qk_rope_head_dim=2,
        )

    def test_kimi_k3_partial_resident_kda_layers(self):
        with get_context().override_server_args(
            enable_int8_mamba_checkpoint=False,
            scala_resident_layers=[0, 1, 2],
        ):
            req_pool = self._k3_req_pool()
        self.assertEqual(req_pool.mamba_pool.resident_layer_ids, (0, 1, 2))
        self.assertEqual(len(req_pool.mamba_pool.streamed_layer_ids), 66)
        self.assertNotIn(0, req_pool.mamba_pool.streamed_layer_ids)
        self.assertIsNotNone(req_pool.mamba_pool.resident_pool)
        # Partial residency keeps native logical ordinals for every KDA layer.
        self.assertEqual(tuple(req_pool.mamba_map), KIMI_K3_KDA_LAYER_IDS)

    def test_kimi_k3_resident_ids_follow_k3_topology(self):
        """One selection, split by family: KDA IDs feed the request pool, MLA
        IDs the page pool; an ID outside the model is rejected for both."""
        for selector in (kimi_k3_resident_layer_ids, kimi_k3_mla_resident_layer_ids):
            with self.subTest(selector=selector.__name__):
                with self.assertRaises(ValueError):
                    selector([93])
                with self.assertRaises(ValueError):
                    selector([3, 3])
                self.assertEqual(selector(None), ())
        self.assertEqual(kimi_k3_resident_layer_ids([90, 3, 0, 45]), (0, 45, 90))
        self.assertEqual(kimi_k3_mla_resident_layer_ids([90, 3, 0, 92]), (3, 92))

    def test_kimi_k3_resident_mla_layers_get_one_arena_each(self):
        """A resident MLA layer must not share its arena with any other layer
        and has no canonical row; the remaining layers keep alternating over
        the two streamed arenas by streamed ordinal with a canonical copy, and
        a retraction backup round-trips both kinds."""
        with get_context().override_server_args(
            scala_resident_layers=[92, 0, 3]  # KDA 0 is the request pool's business
        ):
            mla_pool = self._k3_mla_pool()
        self.assertEqual(mla_pool.resident_layer_ids, (3, 92))
        self.assertEqual(len(mla_pool.streamed_layer_ids), 22)
        self.assertEqual(mla_pool.arena_count, 4)
        pointers = [buffer.data_ptr() for buffer in mla_pool.kv_buffer]
        self.assertEqual(len(set(pointers)), 4)
        first, last = pointers[0], pointers[23]  # layers 3 and 92
        self.assertEqual(pointers.count(first), 1)
        self.assertEqual(pointers.count(last), 1)
        self.assertEqual(
            [first, last], [a.data_ptr() for a in mla_pool.resident_arenas]
        )
        streamed = pointers[1:23]
        self.assertEqual(streamed, [streamed[i % 2] for i in range(22)])
        self.assertEqual(
            {streamed[0], streamed[1]},
            {arena.data_ptr() for arena in mla_pool.streamed_arenas},
        )
        self.assertEqual(len(mla_pool.canonical_host.layers), 22)
        self.assertEqual(mla_pool.get_kv_size_bytes(), mla_pool.scala_arena_bytes())
        self.assertEqual(
            mla_pool.resident_arena_bytes, 2 * mla_pool.kv_buffer[0].nbytes
        )
        with self.assertRaisesRegex(ValueError, "PD"):
            mla_pool.get_contiguous_buf_infos()

        rows = torch.tensor([1, 3])
        canonical = mla_pool.canonical_host.buffer
        canonical[:, rows] = 7.0
        mla_pool.kv_buffer[0][rows] = 11.0
        mla_pool.kv_buffer[23][rows] = 13.0
        backup = mla_pool.get_cpu_copy(rows)
        canonical[:, rows] = 0.0
        mla_pool.kv_buffer[0][rows] = 0.0
        mla_pool.kv_buffer[23][rows] = 0.0
        mla_pool.load_cpu_copy(backup, rows)
        self.assertTrue(torch.all(canonical[:, rows] == 7.0))
        self.assertTrue(torch.all(mla_pool.kv_buffer[0][rows] == 11.0))
        self.assertTrue(torch.all(mla_pool.kv_buffer[23][rows] == 13.0))
        self.assertTrue(torch.all(mla_pool.kv_buffer[1][rows] == 0.0))  # streamed

    def test_kimi_k3_mla_arena_count_is_streamed_only(self):
        """One arena per MLA layer is residency and must be asked for by layer
        list, so the knob never silently stages pages into 24 arenas; the
        streamed count still bounds it, and listing every MLA layer leaves no
        streamed arena and no canonical copy at all."""
        with get_context().override_server_args(scala_resident_layers=None):
            with envs.SGLANG_SCALA_MLA_ARENA_COUNT.override(24):
                with self.assertRaisesRegex(ValueError, "scala-resident-layers"):
                    self._k3_mla_pool()
            with envs.SGLANG_SCALA_MLA_ARENA_COUNT.override(25):
                with self.assertRaises(ValueError):
                    self._k3_mla_pool()
            with envs.SGLANG_SCALA_MLA_ARENA_COUNT.override(3):
                mla_pool = self._k3_mla_pool()
        self.assertEqual(len({t.data_ptr() for t in mla_pool.kv_buffer}), 3)
        with (
            envs.SGLANG_SCALA_MLA_ARENA_COUNT.override(3),
            get_context().override_server_args(
                scala_resident_layers=list(KIMI_K3_MLA_LAYER_IDS[:22])
            ),
            self.assertRaisesRegex(ValueError, "1..2"),
        ):
            self._k3_mla_pool()
        with get_context().override_server_args(
            scala_resident_layers=list(KIMI_K3_MLA_LAYER_IDS[:-1])
        ):
            mla_pool = self._k3_mla_pool()
            self.assertEqual(mla_pool.streamed_arena_count, 1)
            self.assertEqual(mla_pool.canonical_host.buffer.shape[0], 1)
            with (
                envs.SGLANG_SCALA_MLA_ARENA_COUNT.override(2),
                self.assertRaisesRegex(ValueError, "1..1"),
            ):
                self._k3_mla_pool()
        with get_context().override_server_args(
            scala_resident_layers=list(KIMI_K3_MLA_LAYER_IDS)
        ):
            mla_pool = self._k3_mla_pool()
        self.assertEqual(len({t.data_ptr() for t in mla_pool.kv_buffer}), 24)
        self.assertEqual(mla_pool.streamed_layer_ids, ())
        self.assertIsNone(mla_pool.canonical_host)
        self.assertEqual(mla_pool.scala_host_bytes(), 0)

    def test_mla_uses_family_local_parity_and_two_layer_slab(self):
        size, page_size = 5, 1
        kv_lora_rank, rope_dim = 4, 2
        with get_context().override_server_args(scala_resident_layers=None):
            hybrid_pool = ScalaHybridLinearKVPool(
                size=size,
                dtype=torch.bfloat16,
                page_size=page_size,
                head_num=1,
                head_dim=1,
                full_attention_layer_ids=list(KIMI_LINEAR_48B_MLA_LAYER_IDS),
                device="cpu",
                mamba_pool=SimpleNamespace(),
                use_mla=True,
                kv_lora_rank=kv_lora_rank,
                qk_rope_head_dim=rope_dim,
                full_kv_pool_class=ScalaKimiMLATokenToKVPool,
            )
        pool = hybrid_pool.full_kv_pool
        pointers = tuple(
            hybrid_pool.get_key_buffer(layer_id).data_ptr()
            for layer_id in KIMI_LINEAR_48B_MLA_LAYER_IDS
        )

        self.assertIs(type(pool), ScalaKimiMLATokenToKVPool)
        self.assertEqual(hybrid_pool.scala_device, pool.scala_device)
        self.assertEqual(len(pool.arenas), 2)
        self.assertEqual(pointers, tuple(pointers[i % 2] for i in range(7)))
        # Global layers 3 and 7 are both odd, so this distinguishes family-local
        # ordinal parity from incorrect global-layer parity.
        self.assertNotEqual(pointers[0], pointers[1])
        self.assertEqual(len(set(pointers)), 2)
        self.assertEqual(
            tuple(pool.data_ptrs.cpu().tolist()),
            tuple(buffer.data_ptr() for buffer in pool.kv_buffer),
        )
        arena_storages = {a.untyped_storage().data_ptr() for a in pool.arenas}
        self.assertEqual(len(arena_storages), 2)
        self.assertTrue(
            all(
                buffer.untyped_storage().data_ptr() in arena_storages
                for buffer in pool.kv_buffer
            )
        )
        self.assertEqual(len(pool.canonical_host.layers), 7)

        expected_shape = (size + page_size, 1, kv_lora_rank + rope_dim)
        self.assertTrue(
            all(buffer.shape == expected_shape for buffer in pool.kv_buffer)
        )
        self.assertTrue(
            all(buffer.dtype == torch.bfloat16 for buffer in pool.kv_buffer)
        )
        key, value = hybrid_pool.get_kv_buffer(KIMI_LINEAR_48B_MLA_LAYER_IDS[-1])
        self.assertEqual(key.shape, expected_shape)
        self.assertEqual(value.shape, (size + page_size, 1, kv_lora_rank))
        expected_bytes = 2 * prod(expected_shape) * torch.bfloat16.itemsize
        self.assertEqual(pool.scala_arena_bytes(), expected_bytes)
        self.assertEqual(pool.get_kv_size_bytes(), expected_bytes)
        self.assertEqual(
            hybrid_pool.get_key_buffer(KIMI_LINEAR_48B_MLA_LAYER_IDS[0]).data_ptr(),
            pointers[0],
        )

    def test_kda_uses_two_physical_layers_and_native_request_slots(self):
        mamba_size = 4
        with get_context().override_server_args(enable_int8_mamba_checkpoint=False):
            req_pool = ScalaHybridReqToTokenPool(
                size=3,
                mamba_size=mamba_size,
                mamba_spec_state_size=3,
                row_width=8,
                device="cpu",
                enable_memory_saver=False,
                cache_params=kda_cache_params(),
                mamba_layer_ids=list(KIMI_LINEAR_48B_KDA_LAYER_IDS),
                enable_mamba_extra_buffer=False,
                enable_overlap_schedule=False,
            )
        pool = req_pool.mamba_pool
        # The map holds SGLang's native ordinals; the loop below reads each
        # layer as the backend does and finds its arena at ordinal % 2.
        self.assertEqual(
            req_pool.mamba_map,
            {
                layer_id: ordinal
                for ordinal, layer_id in enumerate(KIMI_LINEAR_48B_KDA_LAYER_IDS)
            },
        )
        self.assertEqual(pool.num_mamba_layers, 2)
        self.assertTrue(all(tensor.shape[0] == 2 for tensor in pool.mamba_cache.conv))
        self.assertEqual(pool.mamba_cache.temporal.shape[0], 2)

        states = []
        for ordinal, layer_id in enumerate(KIMI_LINEAR_48B_KDA_LAYER_IDS):
            state = req_pool.mamba2_layer_cache(layer_id)
            states.append(state)
            routed = pool.mamba2_layer_cache(req_pool.mamba_map[layer_id])
            arena = ordinal % 2
            for conv_view, routed_conv, raw_conv in zip(
                state.conv, routed.conv, pool.mamba_cache.conv, strict=True
            ):
                self.assertEqual(conv_view.data_ptr(), raw_conv[arena].data_ptr())
                self.assertEqual(routed_conv.data_ptr(), raw_conv[arena].data_ptr())
            self.assertEqual(
                state.temporal.data_ptr(),
                pool.mamba_cache.temporal[arena].data_ptr(),
            )
            self.assertEqual(
                routed.temporal.data_ptr(),
                pool.mamba_cache.temporal[arena].data_ptr(),
            )
        self.assertEqual(
            tuple(t.data_ptr() for t in states[0].conv)
            + (states[0].temporal.data_ptr(),),
            tuple(t.data_ptr() for t in states[2].conv)
            + (states[2].temporal.data_ptr(),),
        )
        self.assertEqual(
            tuple(t.data_ptr() for t in states[1].conv)
            + (states[1].temporal.data_ptr(),),
            tuple(t.data_ptr() for t in states[3].conv)
            + (states[3].temporal.data_ptr(),),
        )
        first_state_again = req_pool.mamba2_layer_cache(
            KIMI_LINEAR_48B_KDA_LAYER_IDS[0]
        )
        self.assertEqual(
            tuple(t.data_ptr() for t in first_state_again.conv)
            + (first_state_again.temporal.data_ptr(),),
            tuple(t.data_ptr() for t in states[0].conv)
            + (states[0].temporal.data_ptr(),),
        )

        slot_count = mamba_size + 1
        self.assertEqual(states[0].conv[0].shape, (slot_count, 3, 2))
        self.assertEqual(states[0].conv[1].shape, (slot_count, 2, 4))
        self.assertEqual(states[0].temporal.shape, (slot_count, 2, 3, 4))
        self.assertTrue(all(t.dtype == torch.bfloat16 for t in states[0].conv))
        self.assertEqual(states[0].temporal.dtype, torch.float32)
        expected_numel = (
            2 * slot_count * (prod((3, 2)) + prod((2, 4)) + prod((2, 3, 4)))
        )
        actual_numel = sum(t.numel() for t in pool.mamba_cache.conv)
        actual_numel += pool.mamba_cache.temporal.numel()
        self.assertEqual(actual_numel, expected_numel)
        expected_bytes = (
            2
            * slot_count
            * (
                (prod((3, 2)) + prod((2, 4))) * torch.bfloat16.itemsize
                + prod((2, 3, 4)) * torch.float32.itemsize
            )
        )
        actual_bytes = sum(t.numel() * t.element_size() for t in pool.mamba_cache.conv)
        actual_bytes += (
            pool.mamba_cache.temporal.numel() * pool.mamba_cache.temporal.element_size()
        )
        self.assertEqual(actual_bytes, expected_bytes)

    def test_recycled_kda_slot_clear_preserves_continuing_and_nonmember_slots(self):
        with get_context().override_server_args(enable_int8_mamba_checkpoint=False):
            req_pool = ScalaHybridReqToTokenPool(
                size=2,
                mamba_size=2,
                mamba_spec_state_size=3,
                row_width=8,
                device="cpu",
                enable_memory_saver=False,
                cache_params=kda_cache_params(),
                mamba_layer_ids=list(KIMI_LINEAR_48B_KDA_LAYER_IDS),
                enable_mamba_extra_buffer=False,
                enable_overlap_schedule=False,
            )

        def new_req(rid):
            return SimpleNamespace(rid=rid, kv=ReqKvInfo())

        def admit(reqs):
            # SGLang assigns the slots; the ledger then mirrors them on the host.
            acquire_rows(req_pool, req_pool.state, reqs)
            req_pool.record_scala_request_slots(reqs)

        predecessor, continuing = new_req("old"), new_req("continuing")
        admit([predecessor, continuing])
        recycled_slot = int(predecessor.kv.mamba_pool_idx)
        continuing_slot = int(continuing.kv.mamba_pool_idx)
        for storage in req_pool.mamba_pool.canonical_hosts:
            storage.buffer[:, 0].fill_(5)
            storage.buffer[:, recycled_slot].fill_(7)
            storage.buffer[:, continuing_slot].fill_(3)

        req_pool.state.release(req_pool, predecessor)
        req_pool.free(predecessor)
        replacement = new_req("replacement")
        admit([replacement])

        self.assertEqual(int(replacement.kv.mamba_pool_idx), recycled_slot)
        self.assertTrue(replacement.kv.mamba_needs_clear)
        self.assertEqual(
            req_pool.get_scala_mamba_slot(replacement.kv.req_pool_idx), recycled_slot
        )
        self.assertEqual(
            req_pool.get_scala_mamba_slot(continuing.kv.req_pool_idx), continuing_slot
        )
        self.assertEqual(
            (req_pool.scala_slot_allocations, req_pool.scala_slot_reuse), (3, 1)
        )
        physical = req_pool.translate_mamba_indices(
            replacement.kv.mamba_pool_idx.unsqueeze(0)
        )
        # The recycled slot's canonical rows are never cleared on the host: the
        # engine streams the slot's first-unit H2D from the slot's pinned zero
        # row per state tensor, so stale canonical rows stay until D2H overwrites them.
        self.assertEqual(int(physical.item()), recycled_slot)
        for storage in req_pool.mamba_pool.canonical_hosts:
            tensor = storage.buffer
            self.assertTrue(torch.all(tensor[:, recycled_slot] == 7))
            self.assertTrue(torch.all(tensor[:, continuing_slot] == 3))
            self.assertTrue(torch.all(tensor[:, 0] == 5))
        for zero_row, tensor in zip(
            req_pool.mamba_pool.zero_rows, req_pool.mamba_pool.arena_tensors_by_state
        ):
            self.assertEqual(tuple(zero_row.shape), (1, *tensor.shape[2:]))
            self.assertEqual(zero_row.dtype, tensor.dtype)
            self.assertEqual(zero_row.device.type, "cpu")
            self.assertEqual(torch.count_nonzero(zero_row), 0)
        # canonical storage mirrors every KDA state tensor for all 20 layers
        self.assertEqual(
            [
                tuple(storage.buffer.shape)
                for storage in req_pool.mamba_pool.canonical_hosts
            ],
            [
                (20, *tensor.shape[1:])
                for tensor in req_pool.mamba_pool.arena_tensors_by_state
            ],
        )

    def test_retraction_backup_round_trips_one_request_slot(self):
        """Resuming a retracted request must restore its recurrent state: SGLang
        names the request's slot by a 0-dim tensor, at backup and at restore."""
        with get_context().override_server_args(enable_int8_mamba_checkpoint=False):
            req_pool = ScalaHybridReqToTokenPool(
                size=2,
                mamba_size=2,
                mamba_spec_state_size=3,
                row_width=8,
                device="cpu",
                enable_memory_saver=False,
                cache_params=kda_cache_params(),
                mamba_layer_ids=list(KIMI_LINEAR_48B_KDA_LAYER_IDS),
                enable_mamba_extra_buffer=False,
                enable_overlap_schedule=False,
            )
        pool = req_pool.mamba_pool
        req = SimpleNamespace(rid="retracted", kv=ReqKvInfo())
        acquire_rows(req_pool, req_pool.state, [req])
        slot = req.kv.mamba_pool_idx
        self.assertEqual(slot.dim(), 0)

        for storage in pool.canonical_hosts:
            storage.buffer.fill_(1)
            storage.buffer[:, slot].fill_(7)
        backup = pool.get_cpu_copy(slot)
        for storage in pool.canonical_hosts:
            storage.buffer[:, slot].fill_(-1)
        pool.load_cpu_copy(backup, slot)

        for storage in pool.canonical_hosts:
            self.assertTrue(torch.all(storage.buffer[:, slot] == 7))
            others = [row for row in range(storage.buffer.shape[1]) if row != int(slot)]
            self.assertTrue(torch.all(storage.buffer[:, others] == 1))

    def test_pool_types_reject_wrong_kimi_geometry_and_keep_native_defaults(self):
        self.assertIs(HybridReqToTokenPool.mamba_pool_cls, MambaPool)
        self.assertIs(
            ScalaHybridReqToTokenPool.mamba_pool_cls,
            ScalaHybridMambaPool,
        )
        with self.assertRaisesRegex(
            ValueError, "exact Kimi KDA or Qwen3.8 GDN topology"
        ):
            ScalaHybridMambaPool(
                size=2,
                spec_state_size=2,
                cache_params=kda_cache_params(),
                mamba_layer_ids=list(KIMI_LINEAR_48B_KDA_LAYER_IDS[:-1]),
                device="cpu",
            )

        class OneArenaPerLayerPool(ScalaHybridMambaPool):
            arena_count = len(KIMI_LINEAR_48B_KDA_LAYER_IDS)

        with get_context().override_server_args(
            enable_int8_mamba_checkpoint=False, scala_resident_layers=None
        ):
            # With one arena per layer SGLang would fuse the decode checkpoint copy.
            with self.assertRaisesRegex(ValueError, "more logical layers than arenas"):
                OneArenaPerLayerPool(
                    size=2,
                    spec_state_size=2,
                    cache_params=kda_cache_params(),
                    mamba_layer_ids=list(KIMI_LINEAR_48B_KDA_LAYER_IDS),
                    device="cpu",
                )
            # Through the request pool, so the flag names are the ones SGLang passes.
            for flag in (
                "enable_linear_replayssm",
                "enable_linear_replayssm_spec",
                "replayssm_request_ring",
            ):
                with (
                    self.subTest(flag=flag),
                    self.assertRaisesRegex(ValueError, "ReplaySSM"),
                ):
                    ScalaHybridReqToTokenPool(
                        size=2,
                        mamba_size=2,
                        mamba_spec_state_size=3,
                        row_width=8,
                        device="cpu",
                        enable_memory_saver=False,
                        cache_params=kda_cache_params(),
                        mamba_layer_ids=list(KIMI_LINEAR_48B_KDA_LAYER_IDS),
                        enable_mamba_extra_buffer=False,
                        enable_overlap_schedule=False,
                        **{flag: True},
                    )

        native = HybridLinearKVPool(
            size=2,
            dtype=torch.bfloat16,
            page_size=1,
            head_num=1,
            head_dim=1,
            full_attention_layer_ids=list(KIMI_LINEAR_48B_MLA_LAYER_IDS),
            device="cpu",
            mamba_pool=SimpleNamespace(),
            use_mla=True,
            kv_lora_rank=2,
            qk_rope_head_dim=1,
            full_kv_pool_class=None,
        )
        self.assertIs(type(native.full_kv_pool), MLATokenToKVPool)
        self.assertEqual(len({t.data_ptr() for t in native.full_kv_pool.kv_buffer}), 7)

    def test_configurator_selects_scala_only_for_valid_enabled_kimi(self):
        from sglang.srt.scala.kv_cache_configurator import ScalaKVCacheConfigurator

        fake = SimpleNamespace(model_config=SimpleNamespace(hf_config=object()))
        self.assertIs(
            KVCacheConfigurator.get_hybrid_req_pool_class(fake), HybridReqToTokenPool
        )

        fake.model_config.hf_config = kimi_hf_config()
        with get_context().override_server_args(scala_resident_layers=None):
            self.assertIs(
                ScalaKVCacheConfigurator.get_hybrid_req_pool_class(fake),
                ScalaHybridReqToTokenPool,
            )
        with get_context().override_server_args(
            scala_resident_layers=list(KIMI_LINEAR_48B_KDA_LAYER_IDS)
        ):
            self.assertIs(
                ScalaKVCacheConfigurator.get_hybrid_req_pool_class(fake),
                HybridReqToTokenPool,
            )

        fake.model_config.hf_config = kimi_hf_config(num_hidden_layers=26)
        with (
            get_context().override_server_args(scala_resident_layers=None),
            self.assertRaisesRegex(ValueError, "requires 27 layers"),
        ):
            ScalaKVCacheConfigurator.get_hybrid_req_pool_class(fake)

    def test_configurator_injects_mla_pool_only_when_scala_is_enabled(self):
        from test_scala_configurator import make_configurator

        from sglang.srt.scala.kv_cache_configurator import ScalaKVCacheConfigurator

        with get_context().override_server_args(page_size=64):
            for cls, mla_pool, hybrid_pool in (
                (KVCacheConfigurator, MLATokenToKVPool, HybridLinearKVPool),
                (
                    ScalaKVCacheConfigurator,
                    ScalaKimiMLATokenToKVPool,
                    ScalaHybridLinearKVPool,
                ),
            ):
                with self.subTest(configurator=cls):
                    configurator = make_configurator(cls)
                    self.assertIs(
                        configurator._resolve_kv_pool_class(
                            kind="mla", default=MLATokenToKVPool
                        ),
                        mla_pool,
                    )
                    self.assertIs(
                        configurator.get_hybrid_linear_kv_pool_class(), hybrid_pool
                    )


if __name__ == "__main__":
    unittest.main()
