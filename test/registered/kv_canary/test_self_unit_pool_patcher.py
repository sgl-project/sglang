from __future__ import annotations

import dataclasses
import unittest
from unittest import mock

import torch

from sglang.kernels.ops.kv_canary.consts import (
    MAX_REAL_KV_SOURCES,
    RealKvHashMode,
)
from sglang.kernels.ops.kv_canary.verify import (
    CANARY_SLOT_BYTES,
    CanaryLaunchTag,
    RealKvSource,
    VerifyOrWriteContext,
    VerifyPlan,
    launch_canary_verify_kernel,
)
from sglang.srt.kv_canary.pool_patcher.cpu_copy import patch_label_copy
from sglang.srt.kv_canary.storage.api import PoolKind
from sglang.srt.kv_canary.storage.static import StaticCanaryStorage
from sglang.srt.mem_cache.memory_pool import (
    HybridLinearKVPool,
    MHATokenToKVPool,
    MHATokenToKVPoolFP4,
)
from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import (
    register_amd_ci,
    register_cpu_ci,
    register_cuda_ci,
)
from sglang.test.kv_canary.fixtures import (
    DEFAULT_DEVICE,
    make_base_config,
    make_mha_pool,
    make_real_mha_pool,
    make_real_mla_pool,
    make_swa_pool,
)
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=16, stage="extra-a", runner_config="1-gpu-small")
register_amd_ci(est_time=45, suite="extra-a-test-1-gpu-small-amd")
register_cpu_ci(est_time=9, stage="nightly", runner_config="cpu-intel-ut")


def attach_bands(*, pool, **kwargs):
    return StaticCanaryStorage.attach(pool=pool, **kwargs).bands()


class PoolPatcherHelper:
    def setUp(self):
        self.device = DEFAULT_DEVICE
        self.config = make_base_config()


class TestAttachCanaryBuffers(PoolPatcherHelper, CustomTestCase):
    def test_an_mha_pool_gets_one_label_per_slot_over_its_k_or_kv_rows(self):
        """One label row per slot; its fingerprint covers the first layer's K
        rows, and its V rows too when they are folded in."""
        config = dataclasses.replace(self.config, real_kv_hash_mode=RealKvHashMode.ALL)
        for fold_v in (False, True):
            with self.subTest(fold_v=fold_v):
                pool = make_mha_pool(self.device, num_slots=16, dim=8, layer_num=2)
                (group,) = attach_bands(
                    pool=pool,
                    config=dataclasses.replace(config, fold_v_into_fingerprint=fold_v),
                    device=self.device,
                    kv_token_id_vs_position_offset=0,
                )
                self.assertIs(group.kind, PoolKind.FULL)
                self.assertEqual(group.labels.shape, (16, CANARY_SLOT_BYTES))
                rows = [pool.k_buffer[0]] + ([pool.v_buffer[0]] if fold_v else [])
                self.assertEqual(
                    [source.tensor.data_ptr() for source in group.real_kv_sources],
                    [buffer.data_ptr() for buffer in rows],
                )

    def test_a_window_pool_gets_a_full_band_and_a_window_band(self):
        """Verify SWA pools allocate full and SWA label buffers."""
        pool = make_swa_pool(self.device, full_slots=16, swa_slots=8)
        groups_tuple = attach_bands(
            pool=pool,
            config=self.config,
            device=self.device,
            kv_token_id_vs_position_offset=0,
        )
        groups = {g.kind: g for g in groups_tuple}
        self.assertEqual(set(groups.keys()), {PoolKind.FULL, PoolKind.SWA})
        self.assertEqual(groups[PoolKind.FULL].labels.shape[0], 16)
        self.assertEqual(groups[PoolKind.SWA].labels.shape[0], 8)
        self.assertIsNotNone(groups[PoolKind.SWA].swa_index_lut)
        self.assertIsNone(groups[PoolKind.FULL].swa_index_lut)


class TestRealKvSources(PoolPatcherHelper, CustomTestCase):
    def test_real_kv_sources_above_4_raises(self):
        """Verify too many real KV sources are rejected."""
        tensor = torch.zeros(4, 16, dtype=torch.uint8, device=self.device)
        sources = tuple(
            RealKvSource(
                tensor=tensor,
                page_size=1,
                token_stride_bytes=16,
                read_bytes_per_segment=16,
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
                    kernel_kind=CanaryLaunchTag.HEAD_FULL,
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


class TestPdLabelEntries(PoolPatcherHelper, CustomTestCase):
    """PD carries a band's labels as one state entry of their own, read at the
    pages of the KV they label; the KV and window lists peers pair by position
    stay as the pools register them."""

    def _attach(self, pool):
        return attach_bands(
            pool=pool,
            config=self.config,
            device=self.device,
            kv_token_id_vs_position_offset=0,
        )

    def test_attach_leaves_the_kv_and_window_lists_alone(self):
        pool = make_swa_pool(self.device, full_slots=16, swa_slots=8)
        before = (pool.get_contiguous_buf_infos(), pool.get_state_buf_infos())
        self._attach(pool)
        self.assertEqual(
            (pool.get_contiguous_buf_infos(), pool.get_state_buf_infos()), before
        )


def _fill_labels(group, slots: torch.Tensor, *, seed: int) -> torch.Tensor:
    rows = torch.randint(
        0,
        256,
        (len(slots), CANARY_SLOT_BYTES),
        dtype=torch.uint8,
        device=slots.device,
        generator=torch.Generator(device=slots.device).manual_seed(seed),
    )
    group.labels[slots] = rows
    return rows


class TestRetractionCpuCopyCarriesLabels(PoolPatcherHelper, CustomTestCase):
    """A ``cpu_tensor`` retraction backup restores KV into new slots; the labels
    of those slots must come along, or the next forward reports the prefix."""

    def test_mha_restore_moves_labels_and_kv_to_the_new_slots(self):
        """Also through a hybrid linear pool, whose copy wraps its KV sub-pool's
        copy and the state's."""
        mha = make_real_mha_pool(self.device)
        hybrid = HybridLinearKVPool(
            size=32,
            dtype=torch.bfloat16,
            page_size=1,
            head_num=2,
            head_dim=64,
            full_attention_layer_ids=[1, 3],
            device=self.device,
            mamba_pool=None,
        )
        for name, pool, kv_pool in (
            ("mha", mha, mha),
            ("hybrid linear", hybrid, hybrid.full_kv_pool),
        ):
            with self.subTest(pool=name):
                (group,) = attach_bands(
                    pool=pool,
                    config=self.config,
                    device=self.device,
                    kv_token_id_vs_position_offset=0,
                )
                old = torch.tensor([3, 4, 5], device=self.device)
                new = torch.tensor([20, 21, 22], device=self.device)
                labels = _fill_labels(group, old, seed=1)
                kv_buffers = (*kv_pool.k_buffer, *kv_pool.v_buffer)
                for buffer in kv_buffers:
                    buffer[old] = torch.randn_like(buffer[old])
                kv = [buffer[old].clone() for buffer in kv_buffers]

                backup = pool.get_cpu_copy(old)
                group.labels.zero_()
                pool.load_cpu_copy(backup, new)

                self.assertTrue(torch.equal(group.labels[new], labels))
                for buffer, expected in zip(kv_buffers, kv, strict=True):
                    self.assertTrue(torch.equal(buffer[new], expected))

    def test_mla_restore_moves_labels_and_latent_rows_to_the_new_slots(self):
        pool = make_real_mla_pool(self.device)
        (band,) = attach_bands(
            pool=pool,
            config=self.config,
            device=self.device,
            kv_token_id_vs_position_offset=0,
        )
        old = torch.tensor([3, 4, 5], device=self.device)
        new = torch.tensor([20, 21, 22], device=self.device)
        labels = _fill_labels(band, old, seed=4)
        for buffer in pool.kv_buffer:
            buffer[old] = torch.randn_like(buffer[old])
        latent = [buffer[old].clone() for buffer in pool.kv_buffer]

        # The MLA pool's copies read the DCP layout.
        with get_parallel().override(attn_dcp_size=1, attn_dcp_rank=0):
            backup = pool.get_cpu_copy(old)
            band.labels.zero_()
            pool.load_cpu_copy(backup, new)

        self.assertTrue(torch.equal(band.labels[new], labels))
        for buffer, expected in zip(pool.kv_buffer, latent, strict=True):
            self.assertTrue(torch.equal(buffer[new], expected))

    def test_window_restore_drops_the_same_rows_from_labels_as_from_kv(self):
        """A restore whose window keeps fewer rows than the backup filters the
        window's copy; its labels must stay aligned with the rows kept."""
        pool = SWAKVPool(
            size=32,
            size_swa=16,
            page_size=1,
            dtype=torch.bfloat16,
            head_num=2,
            head_dim=64,
            swa_attention_layer_ids=[0],
            full_attention_layer_ids=[1],
            device=self.device,
        )
        full_to_swa = torch.zeros(33, dtype=torch.int64)
        # One expired row is still mapped at backup. Dropping it on resume
        # makes each restored chunk span two original chunks.
        window = pool.swa_kv_pool
        window.cpu_offloading_chunk_size = 2
        full_to_swa[2:7] = torch.arange(2, 7)
        full_to_swa[23:27] = torch.arange(9, 13)
        pool.register_mapping(full_to_swa.to(self.device))
        groups = attach_bands(
            pool=pool,
            config=self.config,
            device=self.device,
            kv_token_id_vs_position_offset=0,
        )
        by_kind = {g.kind: g for g in groups}
        full_group, swa_group = by_kind[PoolKind.FULL], by_kind[PoolKind.SWA]
        old = torch.arange(1, 7, device=self.device)
        new = torch.arange(21, 27, device=self.device)
        full_labels = _fill_labels(full_group, old, seed=2)
        saved = torch.arange(2, 7, device=self.device)
        swa_labels = _fill_labels(swa_group, saved, seed=3)
        window_kv = (window.k_buffer[0], window.v_buffer[0])
        for buffer in window_kv:
            buffer[saved] = torch.randn_like(buffer[saved])
        swa_kv = [buffer[saved] for buffer in window_kv]

        backup = pool.get_cpu_copy(old)
        full_group.labels.zero_()
        swa_group.labels.zero_()
        # A malformed window must be rejected before the full band is restored.
        bad_window = backup["swa"]._replace(labels=backup["swa"].labels[:-1])
        with self.assertRaisesRegex(ValueError, "chunk count"):
            pool.load_cpu_copy({**backup, "swa": bad_window}, new)
        self.assertFalse(full_group.labels.any())
        self.assertFalse(swa_group.labels.any())

        pool.load_cpu_copy(backup, new)
        self.assertTrue(torch.equal(full_group.labels[new], full_labels))
        kept = torch.arange(9, 13, device=self.device)
        for buffer, expected in zip(window_kv, swa_kv, strict=True):
            self.assertTrue(torch.equal(buffer[kept], expected[1:]))
        self.assertTrue(torch.equal(swa_group.labels[kept], swa_labels[1:]))

    def test_malformed_backup_leaves_destination_untouched(self):
        pool = make_real_mha_pool(self.device, MHATokenToKVPoolFP4, dtype=torch.uint8)
        pool.cpu_offloading_chunk_size = 2
        (band,) = attach_bands(
            pool=pool,
            config=self.config,
            device=self.device,
            kv_token_id_vs_position_offset=0,
        )
        old = torch.tensor([1, 2, 3], device=self.device)
        new = old + 10
        labels = _fill_labels(band, old, seed=5)
        buffers = (
            pool.k_buffer,
            pool.v_buffer,
            pool.k_scale_buffer,
            pool.v_scale_buffer,
        )
        for value, layers in enumerate(buffers, 1):
            for data in layers:
                data[old] = value
                data[new] = 0

        backup = pool.get_cpu_copy(old)
        missing_scale = pool.get_cpu_copy(old)
        missing_scale.layers[-1][-1].pop()
        sparse_kv = pool.get_cpu_copy(old)
        last_chunk = sparse_kv.layers[-1][-1]
        last_chunk[0] = last_chunk[0].to_sparse()
        for name, bad in (
            ("missing labels", backup.layers),
            ("missing layer", backup._replace(layers=backup.layers[:-1])),
            ("missing scale", missing_scale),
            ("sparse K in last chunk", sparse_kv),
            (
                "bad last label",
                backup._replace(labels=[backup.labels[0], backup.labels[1][:, :-1]]),
            ),
        ):
            with self.subTest(case=name):
                with self.assertRaises(ValueError):
                    pool.load_cpu_copy(bad, new)
                self.assertFalse(band.labels[new].any())
                for layers in buffers:
                    for data in layers:
                        self.assertFalse(data[new].any())

        pool.load_cpu_copy(backup, new)
        self.assertTrue(torch.equal(band.labels[new], labels))
        for layers in buffers:
            for data in layers:
                self.assertTrue(torch.equal(data[new], data[old]))

    def test_restore_lands_each_chunk_in_its_slots_one_chunk_at_a_time(self):
        """A backup of several chunks restores each chunk's labels into its own
        new slots, and reads cpu_offloading_chunk_size dynamically on each copy."""
        pool = make_real_mha_pool(self.device)
        (group,) = attach_bands(
            pool=pool,
            config=self.config,
            device=self.device,
            kv_token_id_vs_position_offset=0,
        )
        # Mutate chunk size after attach to ensure label chunks follow the pool's live setting.
        pool.cpu_offloading_chunk_size = 2
        old = torch.tensor([3, 9, 4, 12, 5], device=self.device)
        new = torch.tensor([20, 7, 21, 30, 22], device=self.device)
        labels = _fill_labels(group, old, seed=4)

        backup = pool.get_cpu_copy(old)
        group.labels.zero_()
        moved_rows = []
        to = torch.Tensor.to

        def recording_to(tensor, *args, **kwargs):
            if tensor.dtype == torch.uint8:
                moved_rows.append(tensor.shape[0])
            return to(tensor, *args, **kwargs)

        with mock.patch.object(torch.Tensor, "to", recording_to):
            pool.load_cpu_copy(backup, new)

        self.assertTrue(torch.equal(group.labels[new], labels))
        self.assertTrue(moved_rows)
        self.assertLessEqual(max(moved_rows), 2)

    def test_a_copy_that_is_not_a_layer_list_is_refused(self):
        pool = make_real_mha_pool(self.device)
        pool.get_cpu_copy = lambda indices: {"kv": []}
        patch_label_copy(pool, labels=torch.empty(0))
        with self.assertRaisesRegex(ValueError, "list of layers"):
            pool.get_cpu_copy(torch.tensor([1]))


class TestFp4BackupCarriesItsScales(PoolPatcherHelper, CustomTestCase):
    """An FP4 KV cache keeps per-slot block scales beside its packed K and V,
    and its CPU copy, the MHA one, moves them with K and V: rows restored into
    reused slots dequantize to the values backed up. The canary claims
    retraction carriage for such a pool, so PD decode on a supported platform takes it."""

    def test_restored_rows_bring_their_scales(self):
        from sglang.srt.kv_canary.gate import (
            CanaryGateConfig,
            refuse_unsupported_at_install,
        )
        from sglang.srt.layers.quantization.fp4_kv_cache_quant_method import (
            FP4MXBlock16KVCacheMethod,
        )
        from sglang.srt.layers.quantization.kvfp4_tensor import (
            FP4MXBlock16KVQuantizeUtil,
        )

        pool = MHATokenToKVPool(
            size=16,
            page_size=1,
            head_num=2,
            head_dim=32,
            dtype=torch.float4_e2m1fn_x2,
            layer_num=2,
            device=self.device,
            enable_memory_saver=False,
            quant_method=FP4MXBlock16KVCacheMethod(),
        )
        src = torch.tensor([3, 4], device=self.device)
        dst = torch.tensor([9, 10], device=self.device)
        # Source rows (K, V, K scales, V scales) = (1, 3, 5, 7); the reused
        # destination slots hold old scales 6 and 8, which the restore replaces.
        for layer in range(pool.layer_num):
            pool.k_buffer[layer][src] = 1
            pool.v_buffer[layer][src] = 3
            pool.k_scale_buffer[layer][src] = 5
            pool.v_scale_buffer[layer][src] = 7
            pool.k_scale_buffer[layer][dst] = 6
            pool.v_scale_buffer[layer][dst] = 8
        backed_up = [
            FP4MXBlock16KVQuantizeUtil.batched_dequantize(
                pool.k_buffer[layer][src], pool.k_scale_buffer[layer][src]
            )
            for layer in range(pool.layer_num)
        ]
        pool.load_cpu_copy(pool.get_cpu_copy(src), dst)
        for layer in range(pool.layer_num):
            self.assertTrue(bool((pool.k_buffer[layer][dst] == 1).all()))
            self.assertTrue(bool((pool.v_buffer[layer][dst] == 3).all()))
            self.assertTrue(bool((pool.k_scale_buffer[layer][dst] == 5).all()))
            self.assertTrue(bool((pool.v_scale_buffer[layer][dst] == 7).all()))
            restored = FP4MXBlock16KVQuantizeUtil.batched_dequantize(
                pool.k_buffer[layer][dst], pool.k_scale_buffer[layer][dst]
            )
            self.assertTrue(torch.equal(restored, backed_up[layer]))
        self.assertTrue(StaticCanaryStorage.retraction_carried(pool))
        config = CanaryGateConfig(
            backends=("trtllm_mha", "trtllm_mha"), disaggregation_mode="decode"
        )
        if torch.version.hip is not None:
            with self.assertRaisesRegex(ValueError, "ROCm is unsupported"):
                refuse_unsupported_at_install(pool=pool, config=config)
        else:
            refuse_unsupported_at_install(pool=pool, config=config)


class TestCanaryBufferBudget(PoolPatcherHelper, CustomTestCase):
    def test_canary_buf_per_token_bytes_within_budget(self):
        """Verify canary per-token storage stays below the real KV budget."""
        pool = make_mha_pool(self.device, num_slots=16, dim=64, layer_num=2)
        groups_tuple = attach_bands(
            pool=pool,
            config=self.config,
            device=self.device,
            kv_token_id_vs_position_offset=0,
        )
        group = {g.kind: g for g in groups_tuple}[PoolKind.FULL]

        slot_stride_bytes = group.labels.stride(0) * group.labels.element_size()
        self.assertLessEqual(slot_stride_bytes, CANARY_SLOT_BYTES)

        real_kv_per_token_bytes = (
            pool.k_buffer[0].stride(0) * pool.k_buffer[0].element_size()
        )
        self.assertLess(slot_stride_bytes, real_kv_per_token_bytes)


if __name__ == "__main__":
    unittest.main()
