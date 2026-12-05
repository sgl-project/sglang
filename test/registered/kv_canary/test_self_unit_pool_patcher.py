from __future__ import annotations

import unittest
from dataclasses import replace

import torch

from sglang.kernels.ops.kv_canary.consts import MAX_REAL_KV_SOURCES, RealKvHashMode
from sglang.kernels.ops.kv_canary.verify import (
    CANARY_SLOT_BYTES,
    CanaryLaunchTag,
    RealKvSource,
    VerifyOrWriteContext,
    VerifyPlan,
    launch_canary_verify_kernel,
)
from sglang.srt.disaggregation.utils import build_transfer_entry_pairs
from sglang.srt.kv_canary.buffer_group import PoolKind
from sglang.srt.kv_canary.pool_patcher.api import (
    _POOL_ATTACHERS,
    attach_canary_buffers,
)
from sglang.srt.kv_canary.pool_patcher.buf_info_splice import (
    CANARY_K_HEAD_LAYER_ID,
    CANARY_K_TAIL_LAYER_ID,
    CANARY_V_HEAD_LAYER_ID,
    CANARY_V_TAIL_LAYER_ID,
)
from sglang.srt.mem_cache.memory_pool import HybridLinearKVPool
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.kv_canary.fixtures import (
    DEFAULT_DEVICE,
    make_base_config,
    make_hybrid_linear_pool,
    make_mha_pool,
    make_swa_pool,
)
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=13, stage="extra-a", runner_config="1-gpu-small")
register_amd_ci(est_time=45, suite="extra-a-test-1-gpu-small-amd")


class PoolPatcherHelper:
    def setUp(self):
        self.device = DEFAULT_DEVICE
        self.config = make_base_config()


class TestAttachCanaryBuffers(PoolPatcherHelper, CustomTestCase):
    def test_canary_buffer_group_allocate_full_only(self):
        """Verify MHA pools allocate only full canary buffers."""
        pool = make_mha_pool(self.device, num_slots=16, dim=8, layer_num=2)
        groups_tuple = attach_canary_buffers(
            pool=pool,
            config=self.config,
            device=self.device,
            kv_token_id_vs_position_offset=0,
        )
        groups = {g.kind: g for g in groups_tuple}
        self.assertEqual(set(groups.keys()), {PoolKind.FULL})
        group = groups[PoolKind.FULL]
        self.assertEqual(group.k_head.shape, (16, CANARY_SLOT_BYTES))
        self.assertEqual(group.k_tail.shape, (16, CANARY_SLOT_BYTES))
        self.assertIsNotNone(group.v_head)
        self.assertIsNotNone(group.v_tail)
        self.assertEqual(group.v_head.shape, (16, CANARY_SLOT_BYTES))

    def test_canary_buffer_group_allocate_full_and_swa(self):
        """Verify SWA pools allocate full and SWA canary buffers."""
        pool = make_swa_pool(self.device, full_slots=16, swa_slots=8)
        groups_tuple = attach_canary_buffers(
            pool=pool,
            config=self.config,
            device=self.device,
            kv_token_id_vs_position_offset=0,
        )
        groups = {g.kind: g for g in groups_tuple}
        self.assertEqual(set(groups.keys()), {PoolKind.FULL, PoolKind.SWA})
        self.assertEqual(groups[PoolKind.FULL].k_head.shape[0], 16)
        self.assertEqual(groups[PoolKind.SWA].k_head.shape[0], 8)
        self.assertIsNotNone(groups[PoolKind.SWA].swa_index_lut)
        self.assertIsNone(groups[PoolKind.FULL].swa_index_lut)

    def test_canary_buffer_group_allocate_hybrid_linear(self):
        """Verify HybridLinearKVPool is registered and allocates only full canary buffers."""
        self.assertIn(HybridLinearKVPool, _POOL_ATTACHERS)
        pool = make_hybrid_linear_pool(
            self.device, full_slots=16, dim=8, full_attention_layer_ids=(0, 3)
        )
        config = replace(self.config, real_kv_hash_mode=RealKvHashMode.PARTIAL)
        groups_tuple = attach_canary_buffers(
            pool=pool,
            config=config,
            device=self.device,
            kv_token_id_vs_position_offset=0,
        )
        groups = {g.kind: g for g in groups_tuple}
        self.assertEqual(set(groups.keys()), {PoolKind.FULL})
        group = groups[PoolKind.FULL]
        self.assertEqual(group.k_head.shape, (16, CANARY_SLOT_BYTES))
        self.assertEqual(group.k_tail.shape, (16, CANARY_SLOT_BYTES))
        self.assertIsNotNone(group.v_head)
        self.assertIsNotNone(group.v_tail)
        self.assertEqual(group.v_head.shape, (16, CANARY_SLOT_BYTES))
        self.assertIsNone(group.swa_index_lut)
        self.assertEqual(len(group.real_kv_sources_k), 1)
        self.assertEqual(len(group.real_kv_sources_v), 1)
        self.assertEqual(
            group.real_kv_sources_k[0].tensor.data_ptr(),
            pool.full_kv_pool.k_buffer[0].data_ptr(),
        )
        self.assertEqual(
            group.real_kv_sources_v[0].tensor.data_ptr(),
            pool.full_kv_pool.v_buffer[0].data_ptr(),
        )

    def test_hybrid_linear_rejects_mla_full_pool(self):
        """Verify HybridLinearKVPool with an MLA full sub-pool raises NotImplementedError."""
        pool = make_hybrid_linear_pool(self.device, use_mla=True)
        with self.assertRaises(NotImplementedError):
            attach_canary_buffers(
                pool=pool,
                config=self.config,
                device=self.device,
                kv_token_id_vs_position_offset=0,
            )

    def test_hybrid_linear_rejects_empty_full_layers(self):
        """Verify HybridLinearKVPool with no full-attention layers raises NotImplementedError."""
        pool = make_hybrid_linear_pool(self.device, full_attention_layer_ids=())
        with self.assertRaises(NotImplementedError):
            attach_canary_buffers(
                pool=pool,
                config=self.config,
                device=self.device,
                kv_token_id_vs_position_offset=0,
            )

    def test_hybrid_linear_rejects_non_nhd_layout(self):
        """Verify HybridLinearKVPool rejects non-NHD layouts whose dim-0 is not token slots."""
        for layout in ("hnd", "vectorized_5d", "page_major_layer_major"):
            with self.subTest(layout=layout):
                pool = make_hybrid_linear_pool(self.device, kv_cache_layout=layout)
                with self.assertRaises(NotImplementedError):
                    attach_canary_buffers(
                        pool=pool,
                        config=self.config,
                        device=self.device,
                        kv_token_id_vs_position_offset=0,
                    )


class TestRealKvSources(PoolPatcherHelper, CustomTestCase):
    def test_real_kv_sources_above_4_raises(self):
        """Verify too many real KV sources are rejected."""
        tensor = torch.zeros(4, 16, dtype=torch.uint8, device=self.device)
        sources = tuple(
            RealKvSource(
                tensor=tensor, page_size=1, num_bytes_per_token=16, read_bytes=16
            )
            for _ in range(MAX_REAL_KV_SOURCES + 1)
        )
        canary_buf = torch.zeros(
            4, CANARY_SLOT_BYTES, dtype=torch.uint8, device=self.device
        )
        plan = VerifyPlan.allocate(verify_capacity=1, device=self.device)
        violation_ring = torch.zeros(2, 8, dtype=torch.int64, device=self.device)
        violation_write_index = torch.zeros(1, dtype=torch.int32, device=self.device)
        slot_run_counter = torch.zeros(1, dtype=torch.int64, device=self.device)
        kernel_run_counter = torch.zeros(1, dtype=torch.int64, device=self.device)

        enable_chain_position_assert = torch.ones(
            1, dtype=torch.int32, device=self.device
        )

        with self.assertRaises(ValueError):
            launch_canary_verify_kernel(
                context=VerifyOrWriteContext(
                    canary_buf=canary_buf,
                    kernel_kind=CanaryLaunchTag.HEAD_K_FULL,
                    violation_ring=violation_ring,
                    violation_write_index=violation_write_index,
                    slot_run_counter=slot_run_counter,
                    kernel_run_counter=kernel_run_counter,
                    real_kv_sources=sources,
                    real_kv_hash_mode=RealKvHashMode.NONE,
                    enable_chain_position_assert=enable_chain_position_assert,
                ),
                plan=plan,
                check_verify_expected_token=True,
            )


class TestPoolPatcherBufferInfos(PoolPatcherHelper, CustomTestCase):
    def test_get_contiguous_buf_infos_inserts_canary_entries(self):
        """Verify contiguous buffer metadata includes canary entries after patching."""
        for patched in (False, True):
            with self.subTest(patched=patched):
                pool = make_mha_pool(self.device, num_slots=16, dim=8, layer_num=2)
                ptrs_before, _, _ = pool.get_contiguous_buf_infos()
                n_before = len(ptrs_before)

                if patched:
                    attach_canary_buffers(
                        pool=pool,
                        config=self.config,
                        device=self.device,
                        kv_token_id_vs_position_offset=0,
                    )
                    ptrs_after, _, _ = pool.get_contiguous_buf_infos()
                    self.assertEqual(len(ptrs_after), n_before + 4)
                else:
                    ptrs_after, _, _ = pool.get_contiguous_buf_infos()
                    self.assertEqual(ptrs_after, ptrs_before)

    def test_swa_attach_splices_full_into_contiguous_and_swa_into_state(self):
        """Verify SWA patching splices canary buffers into both buffer lists."""
        pool = make_swa_pool(self.device, full_slots=16, swa_slots=8)
        contiguous_before, _, _ = pool.get_contiguous_buf_infos()
        state_before, _, _ = pool.get_state_buf_infos()

        attach_canary_buffers(
            pool=pool,
            config=self.config,
            device=self.device,
            kv_token_id_vs_position_offset=0,
        )

        contiguous_after, _, _ = pool.get_contiguous_buf_infos()
        state_after, _, _ = pool.get_state_buf_infos()
        self.assertEqual(len(contiguous_after), len(contiguous_before) + 4)
        self.assertEqual(len(state_after), len(state_before) + 4)

    def test_hybrid_linear_attach_splices_contiguous_and_layer_ids_only(self):
        """Verify HybridLinearKVPool splices contiguous KV + layer IDs and leaves Mamba states untouched."""
        pool = make_hybrid_linear_pool(
            self.device, full_slots=16, dim=8, full_attention_layer_ids=(0, 3)
        )
        k_ptrs_orig = [b.data_ptr() for b in pool.full_kv_pool.k_buffer]
        v_ptrs_orig = [b.data_ptr() for b in pool.full_kv_pool.v_buffer]
        state_before = pool.get_state_buf_infos()

        groups_tuple = attach_canary_buffers(
            pool=pool,
            config=self.config,
            device=self.device,
            kv_token_id_vs_position_offset=0,
        )
        group = {g.kind: g for g in groups_tuple}[PoolKind.FULL]

        ptrs_after, _, _ = pool.get_contiguous_buf_infos()
        self.assertEqual(
            ptrs_after,
            [
                group.k_head.data_ptr(),
                *k_ptrs_orig,
                group.k_tail.data_ptr(),
                group.v_head.data_ptr(),
                *v_ptrs_orig,
                group.v_tail.data_ptr(),
            ],
        )
        self.assertEqual(pool.get_state_buf_infos(), state_before)

        layer_ids_after = pool.get_kv_layer_ids()
        self.assertEqual(
            layer_ids_after,
            [
                CANARY_K_HEAD_LAYER_ID,
                0,
                3,
                CANARY_K_TAIL_LAYER_ID,
                CANARY_V_HEAD_LAYER_ID,
                0,
                3,
                CANARY_V_TAIL_LAYER_ID,
            ],
        )
        self.assertEqual(len(layer_ids_after), len(ptrs_after))
        for lid in layer_ids_after:
            self.assertGreaterEqual(lid, 0)
            self.assertLess(lid, 1 << 32)
        pairs = build_transfer_entry_pairs(
            layer_ids_after,
            layer_ids_after,
            len(ptrs_after),
            len(ptrs_after),
        )
        self.assertEqual(pairs, [(i, i) for i in range(len(ptrs_after))])

    def test_hybrid_linear_pd_heterogeneous_pp_layer_id_pairing(self):
        """Verify sentinel layer IDs pair canary entries across heterogeneous PP stages."""
        prefill_pool = make_hybrid_linear_pool(
            self.device, full_slots=16, dim=8, full_attention_layer_ids=(3,)
        )
        decode_pool = make_hybrid_linear_pool(
            self.device, full_slots=16, dim=8, full_attention_layer_ids=(0, 3)
        )
        attach_canary_buffers(
            pool=prefill_pool,
            config=self.config,
            device=self.device,
            kv_token_id_vs_position_offset=0,
        )
        attach_canary_buffers(
            pool=decode_pool,
            config=self.config,
            device=self.device,
            kv_token_id_vs_position_offset=0,
        )

        prefill_ptrs, _, _ = prefill_pool.get_contiguous_buf_infos()
        decode_ptrs, _, _ = decode_pool.get_contiguous_buf_infos()
        prefill_ids = prefill_pool.get_kv_layer_ids()
        decode_ids = decode_pool.get_kv_layer_ids()

        self.assertEqual(
            prefill_ids,
            [
                CANARY_K_HEAD_LAYER_ID,
                3,
                CANARY_K_TAIL_LAYER_ID,
                CANARY_V_HEAD_LAYER_ID,
                3,
                CANARY_V_TAIL_LAYER_ID,
            ],
        )
        pairs = build_transfer_entry_pairs(
            prefill_ids,
            decode_ids,
            len(prefill_ptrs),
            len(decode_ptrs),
        )
        self.assertEqual(pairs, [(0, 0), (1, 2), (2, 3), (3, 4), (4, 6), (5, 7)])

    def test_hybrid_linear_page_size_16_buf_info_metadata(self):
        """Verify spliced canary buf_info lens and item_lens honor page_size=16."""
        page_size = 16
        full_slots = 32
        pool = make_hybrid_linear_pool(
            self.device,
            full_slots=full_slots,
            dim=8,
            full_attention_layer_ids=(0, 3),
            page_size=page_size,
        )
        _, lens_before, item_lens_before = pool.get_contiguous_buf_infos()

        attach_canary_buffers(
            pool=pool,
            config=self.config,
            device=self.device,
            kv_token_id_vs_position_offset=0,
        )
        _, lens_after, item_lens_after = pool.get_contiguous_buf_infos()

        expected_canary_len = full_slots * CANARY_SLOT_BYTES
        expected_canary_item_len = CANARY_SLOT_BYTES * page_size
        mid_before = len(lens_before) // 2
        self.assertEqual(
            lens_after,
            [
                expected_canary_len,
                *lens_before[:mid_before],
                expected_canary_len,
                expected_canary_len,
                *lens_before[mid_before:],
                expected_canary_len,
            ],
        )
        self.assertEqual(
            item_lens_after,
            [
                expected_canary_item_len,
                *item_lens_before[:mid_before],
                expected_canary_item_len,
                expected_canary_item_len,
                *item_lens_before[mid_before:],
                expected_canary_item_len,
            ],
        )

    def test_pd_layout_canary_inserted_correctly(self):
        """Verify PD (prefill-decode disaggregation) canary buffers are inserted in layout order."""
        pool = make_mha_pool(self.device, num_slots=16, dim=8, layer_num=2)
        k_ptrs_orig = [b.data_ptr() for b in pool.k_buffer]
        v_ptrs_orig = [b.data_ptr() for b in pool.v_buffer]

        groups_tuple = attach_canary_buffers(
            pool=pool,
            config=self.config,
            device=self.device,
            kv_token_id_vs_position_offset=0,
        )
        group = {g.kind: g for g in groups_tuple}[PoolKind.FULL]
        ptrs_after, _, _ = pool.get_contiguous_buf_infos()

        canary_k_ptrs = [group.k_head.data_ptr(), group.k_tail.data_ptr()]
        canary_v_ptrs = [group.v_head.data_ptr(), group.v_tail.data_ptr()]
        self.assertEqual(ptrs_after[0], canary_k_ptrs[0])
        self.assertEqual(ptrs_after[1 : 1 + len(k_ptrs_orig)], k_ptrs_orig)
        k_tail_idx = 1 + len(k_ptrs_orig)
        self.assertEqual(ptrs_after[k_tail_idx], canary_k_ptrs[1])
        self.assertEqual(ptrs_after[k_tail_idx + 1], canary_v_ptrs[0])
        v_start = k_tail_idx + 2
        self.assertEqual(ptrs_after[v_start : v_start + len(v_ptrs_orig)], v_ptrs_orig)
        self.assertEqual(ptrs_after[-1], canary_v_ptrs[1])


class TestCanaryBufferBudget(PoolPatcherHelper, CustomTestCase):
    def test_canary_buf_per_token_bytes_within_budget(self):
        """Verify canary per-token storage stays below the real KV budget."""
        pool = make_mha_pool(self.device, num_slots=16, dim=64, layer_num=2)
        groups_tuple = attach_canary_buffers(
            pool=pool,
            config=self.config,
            device=self.device,
            kv_token_id_vs_position_offset=0,
        )
        group = {g.kind: g for g in groups_tuple}[PoolKind.FULL]

        slot_stride_bytes = group.k_head.stride(0) * group.k_head.element_size()
        self.assertLessEqual(slot_stride_bytes, CANARY_SLOT_BYTES)

        real_kv_per_token_bytes = (
            pool.k_buffer[0].stride(0) * pool.k_buffer[0].element_size()
        )
        self.assertLess(slot_stride_bytes, real_kv_per_token_bytes)


if __name__ == "__main__":
    unittest.main()
