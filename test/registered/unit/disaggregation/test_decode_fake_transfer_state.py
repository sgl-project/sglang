"""A PD decode request runs no extend, so the clear an extend gives a newly
acquired state slot must happen at preallocation: a fake transfer (warmup)
writes no state, yet its decode reads the slot."""

import unittest

import torch

from sglang.srt.disaggregation.decode import clear_new_state_slot
from sglang.srt.environ import envs
from sglang.srt.managers.req import ReqKvInfo
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.scheduler_test_utils import FakeReq
from sglang.test.test_utils import CustomTestCase
from sglang.test.unified_allocator_fixtures import (
    build_mamba_pool,
    setup_allocator_context,
)

register_cpu_ci(est_time=4, suite="base-a-test-cpu")


def _slot_parts(state, slot):
    physical = state.slots.translate(slot).to(torch.int64)
    cache = state.pool.mamba_cache
    return [conv.index_select(1, physical) for conv in cache.conv] + [
        cache.temporal.index_select(1, physical)
    ]


class TestNewStateSlotStartsFromZero(CustomTestCase):
    def setUp(self):
        setup_allocator_context()

    def _acquire(self, bundle):
        req = FakeReq(kv=ReqKvInfo())
        self.assertIsNotNone(bundle.storage.acquire([req]))
        self.assertTrue(req.kv.mamba_needs_clear)
        return req, bundle.token_to_kv_pool_allocator.state

    def test_poisoned_slot_reads_zeros(self):
        with envs.SGLANG_DEBUG_POISON_POOL.override(True):
            bundle, _ = build_mamba_pool(page_size=1)
        req, state = self._acquire(bundle)
        for part in _slot_parts(state, req.kv.mamba_pool_idx):
            self.assertTrue(torch.isnan(part.float()).all())

        clear_new_state_slot(req, state=state)

        self.assertFalse(req.kv.mamba_needs_clear)
        for part in _slot_parts(state, req.kv.mamba_pool_idx):
            self.assertFalse(part.any())

    def test_previous_owner_state_is_dropped(self):
        bundle, _ = build_mamba_pool(page_size=1)
        req, state = self._acquire(bundle)
        physical = state.slots.translate(req.kv.mamba_pool_idx).to(torch.int64)
        for conv in state.pool.mamba_cache.conv:
            conv.index_fill_(1, physical, 1.5)
        state.pool.mamba_cache.temporal.index_fill_(1, physical, -2.0)

        clear_new_state_slot(req, state=state)

        for part in _slot_parts(state, req.kv.mamba_pool_idx):
            self.assertFalse(part.any())


if __name__ == "__main__":
    unittest.main()
