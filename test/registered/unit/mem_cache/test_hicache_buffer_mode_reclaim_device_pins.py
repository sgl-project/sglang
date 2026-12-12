"""Unit tests for buffer-mode device-pin reclaim on evict_for_alloc shortfall."""

import threading
import unittest
from array import array
from types import SimpleNamespace
from unittest.mock import Mock

import torch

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
from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
    HybridCacheController,
    PPPrefetchDecision,
    PPPrefetchState,
    PPPrefetchTicket,
    PrefetchOperation,
)
from sglang.srt.mem_cache.kv.alloc.demand import KVDemand
from sglang.srt.mem_cache.kv.plan import TREE_STATE, TREE_TOKEN
from sglang.srt.mem_cache.kv.storage import KVStorage
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.static_kv_storage import StaticKVStorage
from sglang.srt.mem_cache.unified_cache.component_type import (
    BASE_COMPONENT_TYPE,
    ComponentType,
)
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.runtime_context import get_context

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _make_own_pool_cache(state: dict[str, int]):
    cache = UnifiedRadixCache.__new__(UnifiedRadixCache)
    cache.disable = False
    cache.tree_components = (BASE_COMPONENT_TYPE,)
    cache._family_slot_ids = {TREE_TOKEN: BASE_COMPONENT_TYPE}
    cache._window_slots = ()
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

        def fake_reclaim(units, *, windows_first=False, already_checked_fit=False):
            need = max(0, units.get("full", 0) - state["avail"])
            if state["evictable"] < need:
                return EvictResult()
            state["evictable"] -= need
            state["avail"] += need
            return EvictResult(num_tokens_evicted=need)

        cache._reclaim = fake_reclaim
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

    def test_fixed_mamba_pool_shortfall_does_not_release_full_anchors(self):
        """An independent state-pool shortfall must not drop queued FULL anchors."""
        state = {"avail": 16384, "evictable": 0, "mamba_avail": 0}
        cache = _make_own_pool_cache(state)
        cache.tree_components = (BASE_COMPONENT_TYPE, ComponentType.MAMBA)
        cache._family_slot_ids = {
            TREE_TOKEN: BASE_COMPONENT_TYPE,
            TREE_STATE: ComponentType.MAMBA,
        }
        cache.token_to_kv_pool_allocator = SimpleNamespace(
            pools_share_memory=False,
            owner_available_size=lambda: state["avail"],
            state_slots=SimpleNamespace(
                available_size=lambda: state["mamba_avail"],
                schedulable_available_size=lambda: state["mamba_avail"],
            ),
        )
        dec_full_pin = Mock()
        cache.tree_core = SimpleNamespace(
            page_size=128, is_eagle=False, dec_full_pin=dec_full_pin
        )

        pipeline = BufferModePipeline.__new__(BufferModePipeline)
        pipeline._cache = cache
        pipeline.reset()
        req1 = CacheRequestHandle("r1", 0)
        req2 = CacheRequestHandle("r2", 0)
        pipeline.anchor_locks[req1] = _AnchorLock(node_id=10, tokens=4096)
        pipeline.anchor_locks[req2] = _AnchorLock(node_id=20, tokens=4096)
        pipeline.anchor_locked_tokens_ = 8192
        cache.buffer_pipeline = pipeline

        # State-only shortfall (e.g. optional Mamba tracking slot when all fixed
        # Mamba slots belong to running requests) must keep all FULL anchors.
        cache.evict_for_alloc(KVDemand(state_slots=1))
        dec_full_pin.assert_not_called()
        self.assertEqual(set(pipeline.anchor_locks), {req1, req2})
        self.assertEqual(pipeline.anchor_locked_tokens_, 8192)

        # Joint demand where FULL already fits and only fixed Mamba is short:
        # FULL anchors must still stay intact.
        cache.evict_for_alloc(KVDemand(full_tokens=1024, state_slots=1))
        dec_full_pin.assert_not_called()
        self.assertEqual(set(pipeline.anchor_locks), {req1, req2})

    def test_try_lock_anchor_shared_full_swa_checks_same_tokens_headroom(self):
        """Shared FULL/SWA headroom check must price both FULL and SWA via
        KVDemand.same_tokens, not zero out window demand via completed()."""
        seen_demands = []
        state = {"evictable": 4096, "pinned": False}

        def inc_full_pin(nid):
            state["pinned"] = True
            state["evictable"] = 0

        def dec_full_pin(nid):
            state["pinned"] = False
            state["evictable"] = 4096

        cache = UnifiedRadixCache.__new__(UnifiedRadixCache)
        cache.pp_size = 1
        cache.tree_core = SimpleNamespace(
            page_size=128,
            is_eagle=False,
            match_full_device_prefix=lambda key: (4096, 1, 4096),
            inc_full_pin=inc_full_pin,
            dec_full_pin=dec_full_pin,
        )
        cache.full_evictable_size = lambda: state["evictable"]
        cache.window_evictable_size = lambda name: 0
        cache.supports_mamba = lambda: False

        # Remaining bytes fit 2048 in FULL alone, but NOT 2048 FULL + 2048 SWA.
        def fake_admits(demand, evictable):
            seen_demands.append(demand)
            total = demand.full_tokens + sum(demand.window_tokens.values())
            return total <= 2500

        cache.token_to_kv_pool_allocator = SimpleNamespace(
            pools_share_memory=True,
            window_pool_names=lambda: ("swa",),
            sub_pool_roles=lambda: ("full", ("swa",), None),
            admits=fake_admits,
        )

        pipeline = BufferModePipeline.__new__(BufferModePipeline)
        pipeline._cache = cache
        pipeline.reset()
        pipeline.anchor_lock_cap_tokens = 32768
        pipeline._anchor_min_headroom_tokens = 2048
        cache.buffer_pipeline = pipeline

        req = CacheRequestHandle("r_shared_swa", 0)
        pipeline.set_prefix_ctx(req, [1] * 4096)

        status, matched = pipeline.try_lock_anchor(req, 0)
        self.assertEqual((status, matched), ("cap_skip", 4096))
        self.assertFalse(state["pinned"])
        self.assertEqual(len(seen_demands), 1)
        self.assertEqual(seen_demands[0].full_tokens, 2048)
        self.assertEqual(dict(seen_demands[0].window_tokens), {"swa": 2048})

    def test_take_decode_uses_actual_new_page_count(self):
        """take_decode must ask make_room only for requests crossing a page
        boundary, avoiding unnecessary D2H syncs / anchor evictions."""
        for storage_cls in (KVStorage, StaticKVStorage):
            with self.subTest(storage=storage_cls.__name__):
                alloc_decode = Mock(return_value=torch.tensor([1, 2]))
                allocator = SimpleNamespace(page_size=128, alloc_decode=alloc_decode)
                storage = storage_cls.__new__(storage_cls)
                storage._allocator = allocator
                make_room = Mock()

                # Two requests going 129 -> 130 need 0 new pages.
                seq_lens_no_wrap = torch.tensor([130, 130], dtype=torch.int64)
                storage.take_decode(
                    rows=None,
                    seq_lens=seq_lens_no_wrap,
                    seq_lens_cpu=seq_lens_no_wrap,
                    last_loc=None,
                    make_room=make_room,
                )
                make_room.assert_not_called()
                self.assertEqual(alloc_decode.call_args.kwargs.get("num_new_pages"), 0)

                # One request wrapping 128 -> 129, one going 129 -> 130: 1 page.
                seq_lens_one_wrap = torch.tensor([129, 130], dtype=torch.int64)
                storage.take_decode(
                    rows=None,
                    seq_lens=seq_lens_one_wrap,
                    seq_lens_cpu=seq_lens_one_wrap,
                    last_loc=None,
                    make_room=make_room,
                )
                make_room.assert_called_once_with(128)
                self.assertEqual(alloc_decode.call_args.kwargs.get("num_new_pages"), 1)

    def test_reclaim_jointly_and_pool_shortfalls_avoid_duplicate_checks(self):
        """reclaim_jointly must not repeat fits_after_frees at _reclaim entry,
        and evict_pool_shortfalls must query _pool_available once per pool."""
        # 1) Shared-pool reclaim_jointly -> _reclaim skips initial fits_after_frees
        fits_calls = []
        evicted = {"done": False}

        def fake_fits(demands):
            fits_calls.append(dict(demands))
            return evicted["done"]

        cache = UnifiedRadixCache.__new__(UnifiedRadixCache)
        cache.disable = False
        cache.buffer_pipeline = None
        cache.evicts_by_joint_lru = False
        cache._sub_pool_roles = lambda: ("full", (), None)
        cache._units_demand = lambda demands: KVDemand(full_tokens=128)
        cache._reclaimable_units = lambda: {"full": 1}
        cache.full_evictable_size = lambda: 128
        cache._window_sub_pools_by_slot = lambda: {}
        cache.slot_id = lambda role: None

        def fake_evict_units(units, demands, result):
            evicted["done"] = True
            result.num_tokens_evicted += 128

        cache._evict_units = fake_evict_units
        cache.token_to_kv_pool_allocator = SimpleNamespace(
            pools_share_memory=True,
            page_size=128,
            window_pool_names=lambda: (),
            sub_pool_roles=lambda: ("full", (), None),
            page_demands=lambda d: {"full": 1},
            fits_after_frees=fake_fits,
            admits=lambda d, evictable=None: True,
            units_fit=lambda d: False,
            compaction_can_run=lambda: False,
        )

        res = cache.reclaim_jointly(KVDemand(full_tokens=128))
        self.assertEqual(res.num_tokens_evicted, 128)
        # Entry check in reclaim_jointly (False) + first loop check in _reclaim
        # (False) + second loop check after eviction (True); NOT repeated at
        # _reclaim entry before admits().
        self.assertEqual(len(fits_calls), 3)

        # 2) Non-shared evict_pool_shortfalls queries _pool_available once per pool
        avail_calls = []
        state = {"avail": 0, "evictable": 256}
        own_cache = _make_own_pool_cache(state)
        orig_avail = own_cache._pool_available

        def counting_avail(ct):
            avail_calls.append(ct)
            return orig_avail(ct)

        own_cache._pool_available = counting_avail
        own_cache.evict_pool_shortfalls(KVDemand(full_tokens=128))
        self.assertEqual(avail_calls, [BASE_COMPONENT_TYPE])

    def test_shared_memory_fitting_decode_computes_page_demands_once(self):
        """When a shared-memory allocation already fits, evict_for_alloc must
        compute page_demands only once and skip pin-reclaim work."""
        page_demands_calls = []

        def fake_page_demands(demand):
            page_demands_calls.append(demand)
            return {"full": demand.full_tokens}

        cache = UnifiedRadixCache.__new__(UnifiedRadixCache)
        cache.disable = False
        cache.token_to_kv_pool_allocator = SimpleNamespace(
            pools_share_memory=True,
            window_pool_names=lambda: (),
            page_demands=fake_page_demands,
            fits_after_frees=lambda demands: True,
        )
        cache._reclaim = Mock()

        pipeline = BufferModePipeline.__new__(BufferModePipeline)
        pipeline._cache = cache
        pipeline.reset()
        pipeline.anchor_locks[CacheRequestHandle("r1", 0)] = _AnchorLock(1, 1024)
        pipeline.ongoing_write_through[-1] = object()
        pipeline.drain_one_inflight_write_through_lock = Mock()
        pipeline.release_newest_anchor_lock = Mock()
        cache.buffer_pipeline = pipeline

        res = cache.evict_for_alloc(KVDemand(full_tokens=128))
        self.assertEqual(res.num_tokens_evicted, 0)
        self.assertEqual(len(page_demands_calls), 1)
        cache._reclaim.assert_not_called()
        pipeline.drain_one_inflight_write_through_lock.assert_not_called()
        pipeline.release_newest_anchor_lock.assert_not_called()

    def test_evict_for_alloc_drains_d2h_one_ack_at_a_time(self):
        """When two D2H backups are in flight and the first frees enough room,
        the second backup must stay asynchronous."""
        state = {"avail": 0, "evictable": 0}
        cache = _make_own_pool_cache(state)
        cache._log_write_ack_metrics = Mock()

        sync1 = Mock()
        sync2 = Mock()
        ack_id1 = -(1 << 40) - 1
        ack_id2 = -(1 << 40) - 2
        ack1 = SimpleNamespace(
            node_ids=[ack_id1], finish_event=SimpleNamespace(synchronize=sync1)
        )
        ack2 = SimpleNamespace(
            node_ids=[ack_id2], finish_event=SimpleNamespace(synchronize=sync2)
        )
        cc = SimpleNamespace(
            ack_write_queue=[ack1, ack2],
            start_writing=Mock(),
        )
        cache.cache_controller = cc

        pipeline = BufferModePipeline.__new__(BufferModePipeline)
        pipeline._cache = cache
        pipeline.reset()
        pipeline.ongoing_write_through[ack_id1] = object()
        pipeline.ongoing_write_through[ack_id2] = object()

        def fake_finish_backup_ack(aid):
            pipeline.ongoing_write_through.pop(aid)
            state["evictable"] += 256

        pipeline.finish_backup_ack = fake_finish_backup_ack
        cache.buffer_pipeline = pipeline

        # Demand 128 tokens: syncing only ack1 frees 256 -> ack2 stays async.
        res = cache.evict_for_alloc(KVDemand(full_tokens=128))
        self.assertEqual(res.num_tokens_evicted, 128)
        self.assertEqual(state["avail"], 128)
        sync1.assert_called_once()
        sync2.assert_not_called()
        self.assertEqual(cc.ack_write_queue, [ack2])
        self.assertEqual(set(pipeline.ongoing_write_through), {ack_id2})

    def test_pp_ready_carries_fresh_pin_decision_without_digest_drift(self):
        """PP0 decides pin_anchor at completion time in _pp_prefetch_ready
        (observing headroom spent while the L3 read was in flight) with
        record_digest=False so PP stage-capacity digests stay aligned."""
        for headroom_ok in (False, True):
            with self.subTest(headroom_ok=headroom_ok):
                state = {"evictable": 4096, "pinned": False}
                admits_kwargs = []

                def inc_full_pin(nid, s=state):
                    s["pinned"] = True
                    s["evictable"] = 0

                def dec_full_pin(nid, s=state):
                    s["pinned"] = False
                    s["evictable"] = 4096

                def fake_admits(demand, *, evictable=None, record_digest=True):
                    admits_kwargs.append(record_digest)
                    return headroom_ok

                cache0 = UnifiedRadixCache.__new__(UnifiedRadixCache)
                cache0.pp_size = 2
                cache0.pp_rank = 0
                cache0.ongoing_prefetch = {}
                cache0.prefetch_loaded_tokens_by_reqid = {}
                cache0.root_node_handle = lambda extra_key=None: 0
                cache0._handle_prefetch_result = Mock()
                cache0._all_reduce = lambda tensor, _op: None
                cache0.tree_core = SimpleNamespace(
                    page_size=128,
                    is_eagle=False,
                    is_root=lambda nid: nid == 0,
                    match_full_device_prefix=lambda key: (4096, 5, 4096),
                    inc_full_pin=inc_full_pin,
                    dec_full_pin=dec_full_pin,
                )
                cache0.full_evictable_size = lambda s=state: s["evictable"]
                cache0.window_evictable_size = lambda name: 0
                cache0.mamba_evictable_size = lambda: 0
                cache0.token_to_kv_pool_allocator = SimpleNamespace(
                    pools_share_memory=True,
                    window_pool_names=lambda: ("swa",),
                    sub_pool_roles=lambda: ("full", ("swa",), None),
                    admits=fake_admits,
                )

                pipeline0 = BufferModePipeline.__new__(BufferModePipeline)
                pipeline0._cache = cache0
                pipeline0.reset()
                pipeline0.anchor_lock_cap_tokens = 32768
                pipeline0._anchor_min_headroom_tokens = 2048
                cache0.buffer_pipeline = pipeline0

                handle = CacheRequestHandle("r_pp", 0)
                ticket = PPPrefetchTicket(
                    handle=handle,
                    prefetch_key=RadixKey(array("q", [2] * 256)),
                    last_hash=None,
                    prefix_keys=None,
                    matched_prefix_tokens=[1] * 4096,
                    pool_specs=(),
                )
                op = PrefetchOperation(handle, ticket.prefetch_key)
                op.host_indices = torch.arange(256, dtype=torch.int64)
                op.completed_tokens = 256
                pp_state = PPPrefetchState(ticket=ticket, operation=op)
                pp_state.ready_event.set()
                cache0.cache_controller = SimpleNamespace(
                    is_pp_prefetch_ready=lambda rid: True,
                    peek_pp_prefetch_state=lambda rid: pp_state,
                    take_ready_pp_prefetch=Mock(return_value=pp_state),
                    append_host_mem_release=Mock(),
                )

                verdicts = cache0._pp_prefetch_ready([handle])
                self.assertEqual(verdicts, [(True, headroom_ok)])
                # Temporary probe pin is always released and skips digest recording.
                self.assertFalse(state["pinned"])
                self.assertEqual(admits_kwargs, [False])

                # Downstream PP1 follows the ready verdict even if local state differs.
                ready, pin_anchor = verdicts[0]
                self.assertTrue(ready)
                cache0.pp_rank = 1
                cache0._finish_pp_prefetch(handle, pin_anchor=pin_anchor)
                if headroom_ok:
                    self.assertIn(handle, pipeline0.anchor_locks)
                    self.assertTrue(state["pinned"])
                else:
                    self.assertNotIn(handle, pipeline0.anchor_locks)
                    self.assertFalse(state["pinned"])

    def test_pp_renewal_generation_and_batched_retry_sync(self):
        """A higher-generation renewal arriving on PP1 before PP1 retires its
        consumed ticket must replace the old state and survive late
        consumed_only retirement; batched sync_pp_prefetch_decisions must relay
        multiple verdicts in one exchange and tolerate empty retry lists."""
        from queue import Queue
        from unittest.mock import patch

        cc0 = HybridCacheController.__new__(HybridCacheController)
        cc0.storage_config = SimpleNamespace(pp_rank=0)
        cc0.pp_prefetch_command_group = object()
        cc0.pp_prefetch_state_lock = threading.Lock()
        cc0.pp_prefetch_states = {}
        cc0.pp_prefetch_decisions = {}
        cc0.pp_prefetch_command_queue = Queue()
        cc0._next_pp_prefetch_generation = 0

        cc1 = HybridCacheController.__new__(HybridCacheController)
        cc1.storage_config = SimpleNamespace(pp_rank=1)
        cc1.pp_prefetch_command_group = object()
        cc1.pp_prefetch_state_lock = threading.Lock()
        cc1.pp_prefetch_states = {}
        cc1.pp_prefetch_decisions = {}
        cc1.page_size = 128
        cc1.prefetch_threshold = 128
        cc1.prefetch_tokens_occupied = 0
        cc1.prefetch_buffer = Queue()
        cc1.storage_stop_event = threading.Event()
        cc1.storage_backend = SimpleNamespace(consumes_kv_hints=lambda: False)
        cc1.mem_pool_host = SimpleNamespace(
            available_size=lambda pool=None: 1024,
            alloc=lambda size, pool=None: torch.arange(size, dtype=torch.int64),
            free=Mock(),
        )
        cc1._storage_hit_query = lambda op: (["h1"], 128)
        cc1._sync_prefetch_hit_query = lambda op, hits: hits

        handle = CacheRequestHandle("r_pp_shrunk", 0)
        key = RadixKey(array("q", [2] * 256))
        sub1 = cc0.submit_prefetch(handle, key, None, None, [1] * 256, None)
        ticket1 = cc0.pp_prefetch_command_queue.get_nowait()
        self.assertEqual(ticket1.generation, 1)
        self.assertTrue(sub1.decision)

        # Mark generation 1 consumed on both PP0 and PP1.
        cc0.pp_prefetch_states[handle.rid].consumed = True
        cc0.pp_prefetch_decisions.pop(handle.rid, None)
        op1_pp1 = PrefetchOperation(handle, key)
        cc1.pp_prefetch_states[handle.rid] = PPPrefetchState(
            ticket=ticket1, operation=op1_pp1, consumed=True
        )

        # PP0 shrinks and retires its consumed ticket, then submits generation 2.
        self.assertEqual(cc0.get_prefetch_submission(handle.rid).decision, False)
        cc0.release_pp_prefetch(handle.rid, consumed_only=True)
        self.assertIsNone(cc0.get_prefetch_submission(handle.rid))
        cc0.submit_prefetch(handle, key, None, None, [1] * 128, None)
        ticket2 = cc0.pp_prefetch_command_queue.get_nowait()
        self.assertEqual(ticket2.generation, 2)

        # PP1 receives ticket2 on its command worker BEFORE PP1 runs
        # _refetch_staged / release_pp_prefetch(consumed_only=True).
        commands = iter([ticket2, None])
        with (
            patch.object(torch.distributed, "get_rank", return_value=1),
            patch.object(
                torch.distributed, "get_process_group_ranks", return_value=[0, 1]
            ),
            patch(
                f"{HybridCacheController.__module__}.broadcast_pyobj",
                side_effect=lambda *args, **kwargs: [next(commands)],
            ),
        ):
            cc1.pp_prefetch_command_thread_func()

        new_state = cc1.pp_prefetch_states.get(handle.rid)
        self.assertIsNotNone(new_state)
        self.assertEqual(new_state.ticket.generation, 2)
        self.assertIsNot(new_state.operation, op1_pp1)
        self.assertFalse(new_state.consumed)

        # Late _refetch_staged on PP1 calls release_pp_prefetch(consumed_only=True)
        # and must preserve the new unconsumed generation-2 state.
        cc1.release_pp_prefetch(handle.rid, consumed_only=True)
        self.assertIs(cc1.pp_prefetch_states.get(handle.rid), new_state)

        # Batched retry decision sync relays multiple verdicts in one exchange
        # and handles empty batches cleanly without hanging.
        cache0 = UnifiedRadixCache.__new__(UnifiedRadixCache)
        cache0.pp_size = 2
        cache0.pp_rank = 0
        cache0.cache_controller = cc0
        cache0._pending_pp_prefetch_decisions = {}

        cache1 = UnifiedRadixCache.__new__(UnifiedRadixCache)
        cache1.pp_size = 2
        cache1.pp_rank = 1
        cache1.cache_controller = cc1
        cache1._pending_pp_prefetch_decisions = {}

        wire = []
        cache0._pp_sync = lambda data, **kw: wire.append(data.clone())
        cache1._pp_sync = lambda data, **kw: data.copy_(wire.pop(0))

        # Empty round: only 1 tiny header tensor exchanged, no bind calls.
        cache0.sync_pp_prefetch_decisions()
        self.assertEqual(len(wire), 1)
        cache1.sync_pp_prefetch_decisions()
        self.assertEqual(wire, [])

        # Multiple requests retried in the same pass -> one header + one payload.
        cache0.queue_pp_prefetch_decision("r_a", True)
        cache0.queue_pp_prefetch_decision("r_b", False)
        cache0.queue_pp_prefetch_decision("r_c", True)
        cache0.sync_pp_prefetch_decisions()
        self.assertEqual(len(wire), 2)
        cache1.sync_pp_prefetch_decisions()
        self.assertEqual(wire, [])
        self.assertIs(cc1.pp_prefetch_decisions["r_a"], PPPrefetchDecision.TICKETED)
        self.assertIs(cc1.pp_prefetch_decisions["r_b"], PPPrefetchDecision.SKIPPED)
        self.assertIs(cc1.pp_prefetch_decisions["r_c"], PPPrefetchDecision.TICKETED)


if __name__ == "__main__":
    unittest.main()
