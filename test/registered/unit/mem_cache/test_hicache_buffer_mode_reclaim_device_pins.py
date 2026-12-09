"""Unit tests for buffer-mode device-pin reclaim on evict_for_alloc shortfall."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.mem_cache.base_prefix_cache import (
    CacheRequestHandle,
    EvictResult,
)
from sglang.srt.mem_cache.buffer_mode.pipeline import (
    BufferModePipeline,
    _AnchorLock,
)
from sglang.srt.mem_cache.kv.alloc.demand import KVDemand
from sglang.srt.mem_cache.kv.plan import TREE_TOKEN
from sglang.srt.mem_cache.unified_cache.component_type import BASE_COMPONENT_TYPE
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.runtime_context import get_context

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _make_own_pool_cache(state: dict[str, int]):
    cache = UnifiedRadixCache.__new__(UnifiedRadixCache)
    cache.disable = False
    cache.tree_components = (BASE_COMPONENT_TYPE,)
    cache._family_slot_ids = {TREE_TOKEN: BASE_COMPONENT_TYPE}
    cache._window_sub_pools_by_slot = lambda: {}
    cache.token_to_kv_pool_allocator = SimpleNamespace(
        pools_share_memory=False,
        owner_available_size=lambda: state["avail"],
    )
    cache.full_evictable_size = lambda: state["evictable"]

    def fake_evict(params, *, demand=None):
        take = min(params.num_tokens, state["evictable"])
        state["evictable"] -= take
        state["avail"] += take
        return EvictResult(num_tokens_evicted=take)

    cache._evict = fake_evict
    return cache


class TestBufferModeReclaimDevicePins(CustomTestCase):
    def setUp(self):
        override = get_context().override_server_args()
        override.install()
        self.addCleanup(override.restore)

    def test_evict_for_alloc_reclaims_buffer_anchor_locks_newest_first(self):
        state = {"avail": 256, "evictable": 0}
        node_tokens = {100: 16384, 200: 66048}

        cache = _make_own_pool_cache(state)
        cache.tree_core = SimpleNamespace(
            page_size=128,
            is_eagle=False,
            dec_full_pin=lambda nid: state.__setitem__(
                "evictable", state["evictable"] + node_tokens[nid]
            ),
        )

        pipeline = BufferModePipeline.__new__(BufferModePipeline)
        pipeline._cache = cache
        pipeline.reset()
        req_old = CacheRequestHandle("req_old", 0)
        req_new = CacheRequestHandle("req_new", 0)
        pipeline.anchor_locks[req_old] = _AnchorLock(node_id=100, tokens=16384)
        pipeline.anchor_locks[req_new] = _AnchorLock(node_id=200, tokens=66048)
        pipeline.anchor_locked_tokens_ = 16384 + 66048
        cache.buffer_pipeline = pipeline

        # Chunked prefill demands 8192 total free tokens (shortfall = 7936).
        res = cache.evict_for_alloc(KVDemand(full_tokens=8192))
        self.assertEqual(res.num_tokens_evicted, 7936)
        self.assertEqual(state["avail"], 8192)
        # Only the newest anchor lock was released; oldest waiting req kept its pin.
        self.assertNotIn(req_new, pipeline.anchor_locks)
        self.assertIn(req_old, pipeline.anchor_locks)
        self.assertEqual(pipeline.anchor_locked_tokens_, 16384)

    def test_evict_for_alloc_reclaims_anchor_locks_on_shared_memory_pool(self):
        state = {"avail": 0, "evictable": 0}
        node_tokens = {10: 2048, 20: 2048}

        cache = UnifiedRadixCache.__new__(UnifiedRadixCache)
        cache.disable = False
        cache.tree_components = (BASE_COMPONENT_TYPE,)
        cache.full_evictable_size = lambda: state["evictable"]
        cache.window_evictable_size = lambda name: 0
        cache.supports_mamba = lambda: False

        allocator = SimpleNamespace(
            pools_share_memory=True,
            window_pool_names=lambda: (),
            sub_pool_roles=lambda: ("full", (), None),
            page_demands=lambda demand: {"full": demand.full_tokens},
            fits_after_frees=lambda demands: state["avail"] >= demands.get("full", 0),
        )
        cache.token_to_kv_pool_allocator = allocator

        def fake_reclaim_jointly(demand, *, windows_first=False):
            need = max(0, demand.full_tokens - state["avail"])
            if state["evictable"] < need:
                return EvictResult()
            state["evictable"] -= need
            state["avail"] += need
            return EvictResult(num_tokens_evicted=need)

        cache.reclaim_jointly = fake_reclaim_jointly
        cache.tree_core = SimpleNamespace(
            page_size=128,
            is_eagle=False,
            dec_full_pin=lambda nid: state.__setitem__(
                "evictable", state["evictable"] + node_tokens[nid]
            ),
        )

        pipeline = BufferModePipeline.__new__(BufferModePipeline)
        pipeline._cache = cache
        pipeline.reset()
        req1 = CacheRequestHandle("req_1", 0)
        req2 = CacheRequestHandle("req_2", 0)
        pipeline.anchor_locks[req1] = _AnchorLock(node_id=10, tokens=2048)
        pipeline.anchor_locks[req2] = _AnchorLock(node_id=20, tokens=2048)
        pipeline.anchor_locked_tokens_ = 4096
        cache.buffer_pipeline = pipeline

        # Demand 3072 tokens: releasing only req2 (2048) is insufficient, so the
        # loop releases req1 too and then reclaim_jointly satisfies the demand.
        res = cache.evict_for_alloc(KVDemand(full_tokens=3072))
        self.assertEqual(res.num_tokens_evicted, 3072)
        self.assertEqual(state["avail"], 3072)
        self.assertEqual(pipeline.anchor_locks, {})
        self.assertEqual(pipeline.anchor_locked_tokens_, 0)

    def test_evict_for_alloc_preserves_active_load_back_anchor_lock(self):
        state = {"avail": 0, "evictable": 0}
        dec_calls = []

        cache = _make_own_pool_cache(state)

        def dec_full_pin(nid):
            dec_calls.append(nid)
            state["evictable"] += 2048

        cache.tree_core = SimpleNamespace(
            page_size=128, is_eagle=False, dec_full_pin=dec_full_pin
        )

        pipeline = BufferModePipeline.__new__(BufferModePipeline)
        pipeline._cache = cache
        pipeline.reset()
        req_other = CacheRequestHandle("req_other", 0)
        req_self = CacheRequestHandle("req_self", 0)
        pipeline.anchor_locks[req_other] = _AnchorLock(node_id=10, tokens=2048)
        pipeline.anchor_locks[req_self] = _AnchorLock(node_id=20, tokens=2048)
        pipeline.anchor_locked_tokens_ = 4096
        pipeline._active_load_back_request = req_self
        cache.buffer_pipeline = pipeline

        # Even when 8192 tokens cannot be met, req_self's own anchor pin stays intact.
        res = cache.evict_for_alloc(KVDemand(full_tokens=8192))
        self.assertEqual(res.num_tokens_evicted, 2048)
        self.assertEqual(dec_calls, [10])
        self.assertNotIn(req_other, pipeline.anchor_locks)
        self.assertIn(req_self, pipeline.anchor_locks)
        self.assertEqual(pipeline.anchor_locked_tokens_, 2048)

    def test_evict_for_alloc_drains_inflight_d2h_write_through_locks(self):
        state = {"avail": 256, "evictable": 0}
        cache = _make_own_pool_cache(state)
        cache._log_write_ack_metrics = Mock()

        sync_mock = Mock()
        ack_id = -(1 << 40) - 1
        ack = SimpleNamespace(
            node_ids=[ack_id], finish_event=SimpleNamespace(synchronize=sync_mock)
        )
        cc = SimpleNamespace(
            ack_write_queue=[ack],
            start_writing=Mock(),
        )
        cache.cache_controller = cc

        pipeline = BufferModePipeline.__new__(BufferModePipeline)
        pipeline._cache = cache
        pipeline.reset()
        pipeline.ongoing_write_through[ack_id] = object()

        def fake_finish_backup_ack(aid):
            pipeline.ongoing_write_through.pop(aid)
            state["evictable"] += 16384

        pipeline.finish_backup_ack = fake_finish_backup_ack
        cache.buffer_pipeline = pipeline

        res = cache.evict_for_alloc(KVDemand(full_tokens=8192))
        self.assertEqual(res.num_tokens_evicted, 7936)
        self.assertEqual(state["avail"], 8192)
        cc.start_writing.assert_called_once()
        sync_mock.assert_called_once()
        self.assertEqual(cc.ack_write_queue, [])
        self.assertEqual(pipeline.ongoing_write_through, {})

    def test_try_lock_anchor_skips_when_live_gpu_headroom_below_reserve(self):
        for shared_memory in (False, True):
            with self.subTest(shared_memory=shared_memory):
                state = {"avail": 1024, "evictable": 66048, "pinned": False}

                def inc_full_pin(nid, s=state):
                    s["pinned"] = True
                    s["evictable"] = 0

                def dec_full_pin(nid, s=state):
                    s["pinned"] = False
                    s["evictable"] = 66048

                cache = UnifiedRadixCache.__new__(UnifiedRadixCache)
                cache.tree_core = SimpleNamespace(
                    page_size=128,
                    is_eagle=False,
                    match_full_device_prefix=lambda key: (66048, 9613, 66048),
                    inc_full_pin=inc_full_pin,
                    dec_full_pin=dec_full_pin,
                )
                cache.full_evictable_size = lambda s=state: s["evictable"]
                cache.window_evictable_size = lambda name: 0
                cache.supports_mamba = lambda: False

                if shared_memory:
                    cache.token_to_kv_pool_allocator = SimpleNamespace(
                        pools_share_memory=True,
                        window_pool_names=lambda: (),
                        sub_pool_roles=lambda: ("full", (), None),
                        admits=lambda demand, evictable, s=state: (
                            s["avail"] + evictable["full"] >= demand.full_tokens
                        ),
                    )
                else:
                    cache.token_to_kv_pool_allocator = SimpleNamespace(
                        pools_share_memory=False,
                        owner_available_size=lambda s=state: s["avail"],
                    )

                pipeline = BufferModePipeline.__new__(BufferModePipeline)
                pipeline._cache = cache
                pipeline.reset()
                pipeline.anchor_lock_cap_tokens = 357120
                pipeline._anchor_min_headroom_tokens = 32768
                cache.buffer_pipeline = pipeline

                req = CacheRequestHandle("r_tight", 0)
                pipeline.set_prefix_ctx(req, [1] * 66048)

                # Pinning an evictable 66K branch would drop live headroom from
                # 67K -> 1K < 32K reserve, so it must unpin and return cap_skip.
                status, matched = pipeline.try_lock_anchor(req, 0)
                self.assertEqual((status, matched), ("cap_skip", 66048))
                self.assertFalse(state["pinned"])
                self.assertEqual(state["evictable"], 66048)
                self.assertEqual(pipeline.anchor_locks, {})

                # If the anchor is already locked by a running request
                # (newly_pinned == 0), pinning costs zero headroom and succeeds.
                state["evictable"] = 0
                cache.tree_core.inc_full_pin = lambda nid: None
                cache.tree_core.dec_full_pin = lambda nid: None
                status2, matched2 = pipeline.try_lock_anchor(req, 0)
                self.assertEqual((status2, matched2), ("locked", 66048))
                self.assertIn(req, pipeline.anchor_locks)


if __name__ == "__main__":
    unittest.main()
