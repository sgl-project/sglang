"""Shared Mamba/GDN state-slot lifecycle regression.

One real cache/pool lifecycle exercises the three waiting paths:
rollback, retained-match rematch, and a live-source control.
"""

import unittest
from array import array

import torch

from sglang.srt.managers.req import Req
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.mem_cache.base_prefix_cache import EvictParams
from sglang.srt.mem_cache.common import match_kv_cache
from sglang.srt.mem_cache.static_kv_storage import acquire_rows
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.session.session_controller import Session
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kits.unified_radix_cache.config import CacheConfig
from sglang.test.kits.unified_radix_cache.hicache import (
    UnifiedRadixCacheHiCacheFixtures,
)
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=15, stage="base-b", runner_config="1-gpu-small")


@unittest.skipUnless(torch.cuda.is_available(), "mamba pool fixtures need CUDA")
class TestStateSlotLifecycle(UnifiedRadixCacheHiCacheFixtures, CustomTestCase):
    cfg = CacheConfig(components=(ComponentType.FULL, ComponentType.MAMBA))

    def _run_case(self, case: str):
        cache, pool, tokens = self._build_internal_mamba_fixture("write_through")
        token_ids = array("q", tokens)
        req = Req(
            rid="state-slot-lifecycle",
            origin_input_text="",
            origin_input_ids=array("q", tokens),
            sampling_params=SamplingParams(temperature=0, max_new_tokens=1),
            session=Session(4096, session_id="ordinary-session", streaming=False),
        )

        first = match_kv_cache(req, cache, token_ids, cow_mamba=True)
        self.assertTrue(req.kv.holds_mamba)
        self.assertIsNotNone(req.kv.mamba_cow_src_index)
        self.assertFalse(req.kv.mamba_needs_clear)

        if case == "rollback":
            scheduler = Scheduler.__new__(Scheduler)
            scheduler.tree_cache = cache
            scheduler.req_to_token_pool = pool
            scheduler.token_to_kv_pool_allocator = cache.token_to_kv_pool_allocator
            scheduler._drop_unadmitted_match(req)
            self.assertFalse(req.kv.holds_mamba)

        if case != "live_source":
            cache.evict(EvictParams(num_tokens=0, mamba_num=10))

        second = match_kv_cache(req, cache, token_ids, cow_mamba=True)
        if case != "live_source":
            self.assertIsNone(req.kv.mamba_cow_src_index)
            self.assertEqual(second.mamba_host_hit_length, 0)
        else:
            self.assertIsNotNone(req.kv.mamba_cow_src_index)
            self.assertFalse(req.kv.mamba_needs_clear)

        rows = acquire_rows(pool, pool.state, [req])
        self.assertIsNotNone(rows)
        if case != "live_source":
            self.assertTrue(req.kv.mamba_needs_clear)
        else:
            self.assertFalse(req.kv.mamba_needs_clear)

        # The first match must have been a real prefix match, not an empty one.
        self.assertGreater(first.device_prefix_len, 0)

    def test_rollback_releases_a_fresh_session_slot(self):
        self._run_case("rollback")

    def test_retained_match_restores_clear_after_source_loss(self):
        self._run_case("keep")

    def test_live_source_is_not_marked_for_clearing(self):
        self._run_case("live_source")

    def test_host_source_restores_without_a_clear(self):
        """A host-backed state is still a usable source after device eviction."""
        cache, pool, tokens = self._build_internal_mamba_fixture("write_back")
        token_ids = array("q", tokens)
        req = Req(
            rid="state-slot-host-source",
            origin_input_text="",
            origin_input_ids=array("q", tokens),
            sampling_params=SamplingParams(temperature=0, max_new_tokens=1),
            session=Session(4096, session_id="ordinary-session", streaming=False),
        )

        first = match_kv_cache(req, cache, token_ids, cow_mamba=True)
        self.assertIsNotNone(req.kv.mamba_cow_src_index)
        self.assertGreater(first.device_prefix_len, 0)

        cache.evict(EvictParams(num_tokens=0, mamba_num=10))
        second = match_kv_cache(req, cache, token_ids, cow_mamba=True)

        self.assertIsNone(req.kv.mamba_cow_src_index)
        self.assertGreater(second.mamba_host_hit_length, 0)
        self.assertFalse(req.kv.mamba_needs_clear)


if __name__ == "__main__":
    unittest.main()
