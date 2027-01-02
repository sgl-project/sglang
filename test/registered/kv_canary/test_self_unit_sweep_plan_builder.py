from __future__ import annotations

import unittest

import torch

from sglang.kernels.ops.kv_canary.consts import (
    CANARY_FIELD_PREV_HASH,
    TOKEN_TO_KV_SLOT_PADDING,
    UNBOUND_ROW,
    VIOLATION_FIELD_FAIL_REASON_BITS,
    FailReason,
)
from sglang.kernels.ops.kv_canary.verify import CanaryLaunchTag
from sglang.srt.kv_canary.storage.api import PoolKind
from sglang.srt.kv_canary.sweep_plan_builder import build_verify_plan_radix_sweep
from sglang.srt.mem_cache.unified_cache.components import ComponentType
from sglang.test.ci.ci_register import (
    register_amd_ci,
    register_cpu_ci,
    register_cuda_ci,
)
from sglang.test.kv_canary.fixtures import (
    DEFAULT_DEVICE,
    add_unified_child,
    make_band,
    make_req_to_token_pool,
    make_unified_radix_cache,
    make_unified_radix_chain,
)
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=14, stage="extra-a", runner_config="1-gpu-small")
register_amd_ci(est_time=30, suite="extra-a-test-1-gpu-small-amd")
register_cpu_ci(est_time=9, stage="nightly", runner_config="cpu-intel-ut")


class TestSelfUnitSweepPlanBuilder(CustomTestCase):
    def setUp(self) -> None:
        self.device = DEFAULT_DEVICE

    def test_build_verify_plan_radix_sweep(self) -> None:
        cache = make_unified_radix_chain([[100, 101, 102]], device=self.device)
        cache.req_to_token_pool = make_req_to_token_pool(self.device)
        out = build_verify_plan_radix_sweep(
            radix_cache=cache,
            band=make_band(num_slots=1024, device=self.device),
        )
        self.assertEqual(int(out.verify_num_valid.item()), 3)
        self.assertEqual(out.verify_slot_indices.dtype, torch.int64)
        self.assertEqual(out.verify_expected_positions.dtype, torch.int64)
        self.assertEqual(out.verify_prev_slot_indices.dtype, torch.int64)
        self.assertEqual(out.verify_slot_indices[:3].tolist(), [100, 101, 102])
        self.assertEqual(out.verify_expected_positions[:3].tolist(), [0, 1, 2])
        self.assertEqual(out.verify_prev_slot_indices[:3].tolist(), [-1, 100, 101])

    def test_radix_held_slot_still_swept(self) -> None:
        """Verify held radix slots are still included in sweep plans."""
        cache = make_unified_radix_cache()
        add_unified_child(cache, [42, 43, 44], lock_ref=1, device=self.device)
        cache.req_to_token_pool = make_req_to_token_pool(self.device)
        out = build_verify_plan_radix_sweep(
            radix_cache=cache,
            band=make_band(num_slots=1024, device=self.device),
        )
        self.assertEqual(out.verify_num_valid.item(), 3)
        self.assertEqual(out.verify_slot_indices.tolist(), [42, 43, 44])

    def test_truly_free_slot_not_swept(self) -> None:
        """Verify free radix slots are excluded from sweep plans."""
        empty_cache = make_unified_radix_chain([], device=self.device)
        empty_cache.req_to_token_pool = make_req_to_token_pool(self.device)
        out = build_verify_plan_radix_sweep(
            radix_cache=empty_cache,
            band=make_band(num_slots=1024, device=self.device),
        )
        self.assertEqual(int(out.verify_num_valid.item()), 0)

    def test_bad_window_slots_are_reported_without_indexing_past_the_table(self):
        cache = make_unified_radix_chain([[1, 2, 999]], device=self.device)
        cache.req_to_token_pool = make_req_to_token_pool(self.device)
        lut = torch.tensor([0, 1, 999], device=self.device)
        plan = build_verify_plan_radix_sweep(
            radix_cache=cache,
            band=make_band(num_slots=8, id_table=lut, device=self.device),
        )
        self.assertEqual(
            plan.verify_slot_indices.tolist(), [1, UNBOUND_ROW, UNBOUND_ROW]
        )
        self.assertEqual(plan.verify_prev_slot_indices.tolist(), [-1, 1, UNBOUND_ROW])

    def test_zero_full_slot_is_unbound(self):
        cache = make_unified_radix_chain([[1, 0, 3]], device=self.device)
        cache.req_to_token_pool = make_req_to_token_pool(self.device)
        plan = build_verify_plan_radix_sweep(
            radix_cache=cache, band=make_band(device=self.device)
        )
        self.assertEqual(plan.verify_slot_indices.tolist(), [1, UNBOUND_ROW, 3])
        self.assertEqual(plan.verify_prev_slot_indices.tolist(), [-1, 1, UNBOUND_ROW])

    def _window_sweep(self, mapping, *, evicted=False):
        cache = make_unified_radix_cache((ComponentType.FULL, ComponentType.SWA))
        cache.req_to_token_pool = make_req_to_token_pool(self.device)
        parent = add_unified_child(cache, [1, 2], swa_value=None if evicted else [5, 6])
        add_unified_child(cache, [3, 4], parent=parent, swa_value=[7, 8])
        band = make_band(
            num_slots=9,
            kind=PoolKind.SWA,
            device=self.device,
            id_table=torch.tensor([0, *mapping], device=self.device),
        )
        return build_verify_plan_radix_sweep(radix_cache=cache, band=band)

    def test_missing_resident_window_rows_are_unbound(self):
        for missing in (1, 2):  # Last parent slot or first child slot.
            with self.subTest(missing=missing):
                mapping = [5, 6, 7, 8]
                mapping[missing] = 0
                plan = self._window_sweep(mapping)
                expected = [5, 6, 7, 8]
                expected[missing] = UNBOUND_ROW
                self.assertEqual(plan.verify_slot_indices.tolist(), expected)
                self.assertEqual(
                    plan.verify_prev_slot_indices.tolist(), [-1, *expected[:-1]]
                )

    def test_evicted_window_parent_keeps_child_chain(self):
        plan = self._window_sweep([0, 0, 7, 8], evicted=True)
        self.assertEqual(plan.verify_num_valid.item(), 2)
        self.assertEqual(plan.verify_slot_indices.tolist(), [7, 8])
        self.assertEqual(plan.verify_expected_positions.tolist(), [2, 3])
        self.assertEqual(
            plan.verify_prev_slot_indices.tolist(), [TOKEN_TO_KV_SLOT_PADDING, 7]
        )

    @unittest.skipUnless(torch.cuda.is_available(), "requires GPU verification")
    def test_sweep_checks_successor_after_window_eviction(self):
        from sglang.test.kernels.kv_canary._canary_helpers import (
            make_canary_buf_pair,
            stamp_clean_chain,
        )
        from sglang.test.kernels.kv_canary._differential import run_verify_diff

        buffers = make_canary_buf_pair(num_slots=9, device=self.device)
        stamp_clean_chain(
            cuda_buf=buffers[0],
            ref_buf=buffers[1],
            slot_indices=[5, 6, 7, 8],
            tokens=[10, 11, 12, 13],
            positions=[0, 1, 2, 3],
        )
        plan = self._window_sweep([0, 0, 7, 8], evicted=True)

        def sweep():
            log, _ = run_verify_diff(
                buf_pair=buffers,
                plan_pair=(plan, plan),
                device=self.device,
                kernel_kind=CanaryLaunchTag.SWEEP_SWA,
                check_verify_expected_token=False,
            )
            return log

        self.assertEqual(sweep().write_index.item(), 0)
        for buf in buffers:
            buf.view(torch.int64)[8, CANARY_FIELD_PREV_HASH] ^= 1
        log = sweep()
        self.assertEqual(log.write_index.item(), 1)
        self.assertEqual(
            log.ring[0, VIOLATION_FIELD_FAIL_REASON_BITS].item(),
            FailReason.VERIFY_CHAIN_HASH_MISMATCH,
        )


if __name__ == "__main__":
    unittest.main()
