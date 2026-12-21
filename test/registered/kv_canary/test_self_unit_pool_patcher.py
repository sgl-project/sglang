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
from sglang.srt.kv_canary.storage.api import PoolKind
from sglang.srt.kv_canary.storage.static import StaticCanaryStorage
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.kv_canary.fixtures import (
    DEFAULT_DEVICE,
    FakeMHAPool,
    FakeSWAPool,
    make_base_config,
    make_mha_pool,
    make_swa_pool,
)
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=16, stage="extra-a", runner_config="1-gpu-small")
register_amd_ci(est_time=45, suite="extra-a-test-1-gpu-small-amd")


def attach_bands(*, pool, **kwargs):
    if isinstance(pool, (FakeMHAPool, FakeSWAPool)):
        with mock.patch.object(StaticCanaryStorage, "serves", return_value=True):
            return StaticCanaryStorage.attach(pool=pool, **kwargs).bands()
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
