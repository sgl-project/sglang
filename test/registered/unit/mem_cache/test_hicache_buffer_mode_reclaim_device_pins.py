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
    _StagedPrefetch,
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
from sglang.srt.mem_cache.storage_prefetch import StoragePrefetchRetries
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

        def fake_reclaim(units, *, windows_first=False):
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

    def test_pp_ticket_carries_single_anchor_pin_decision_across_stages(self):
        """PP0 decides pin_anchor once on the ticket; downstream stages follow
        the ticket instead of running a local headroom check that can diverge
        under differing D2H retirement timing."""
        for pin_decision in (False, True):
            with self.subTest(pin_anchor=pin_decision):
                state = {"avail": 0, "evictable": 4096, "pinned": False}

                def inc_full_pin(nid, s=state):
                    s["pinned"] = True
                    s["evictable"] = 0

                def dec_full_pin(nid, s=state):
                    s["pinned"] = False
                    s["evictable"] = 4096

                cache = UnifiedRadixCache.__new__(UnifiedRadixCache)
                cache.pp_size = 2
                cache.pp_rank = 1
                cache.ongoing_prefetch = {}
                cache.prefetch_loaded_tokens_by_reqid = {}
                cache.root_node_handle = lambda extra_key=None: 0
                cache._handle_prefetch_result = Mock()
                cache.tree_core = SimpleNamespace(
                    page_size=128,
                    is_eagle=False,
                    is_root=lambda nid: nid == 0,
                    match_full_device_prefix=lambda key: (4096, 5, 4096),
                    inc_full_pin=inc_full_pin,
                    dec_full_pin=dec_full_pin,
                )
                cache.full_evictable_size = lambda s=state: s["evictable"]
                cache.token_to_kv_pool_allocator = SimpleNamespace(
                    pools_share_memory=False,
                    owner_available_size=lambda s=state: s["avail"],
                )

                pipeline = BufferModePipeline.__new__(BufferModePipeline)
                pipeline._cache = cache
                pipeline.reset()
                pipeline.anchor_lock_cap_tokens = 32768
                pipeline._anchor_min_headroom_tokens = 8192
                cache.buffer_pipeline = pipeline

                # Probe on PP0 sees tight headroom -> returns False without
                # leaving anchor pinned.
                self.assertFalse(pipeline.has_anchor_headroom(5))
                self.assertFalse(state["pinned"])
                self.assertEqual(state["evictable"], 4096)

                handle = CacheRequestHandle("r_pp", 0)
                ticket = PPPrefetchTicket(
                    handle=handle,
                    prefetch_key=RadixKey(array("q", [2] * 256)),
                    last_hash=None,
                    prefix_keys=None,
                    matched_prefix_tokens=[1] * 4096,
                    pool_specs=(),
                    pin_anchor=pin_decision,
                )
                op = PrefetchOperation(handle, ticket.prefetch_key)
                op.host_indices = torch.arange(256, dtype=torch.int64)
                op.completed_tokens = 256
                cache.cache_controller = SimpleNamespace(
                    take_ready_pp_prefetch=Mock(
                        return_value=PPPrefetchState(ticket=ticket, operation=op)
                    ),
                    append_host_mem_release=Mock(),
                )

                cache._finish_pp_prefetch(handle)

                if pin_decision:
                    # Downstream honors ticket.pin_anchor=True even when local
                    # headroom is below reserve, matching PP0 identically.
                    self.assertIn(handle, pipeline.anchor_locks)
                    self.assertTrue(state["pinned"])
                else:
                    self.assertNotIn(handle, pipeline.anchor_locks)
                    self.assertFalse(state["pinned"])

    def test_pp_shrunk_refetch_retires_consumed_ticket_and_syncs_renewal(self):
        """When a staged PP prefetch shrinks, _refetch_staged must retire the
        consumed PP ticket so PP0 accepts the replacement read and
        sync_pp_prefetch_decision binds it on downstream PP stages."""
        cc0 = HybridCacheController.__new__(HybridCacheController)
        cc0.storage_config = SimpleNamespace(pp_rank=0)
        cc0.pp_prefetch_command_group = object()
        cc0.pp_prefetch_state_lock = threading.Lock()
        cc0.pp_prefetch_states = {}
        cc0.pp_prefetch_decisions = {}

        cc1 = HybridCacheController.__new__(HybridCacheController)
        cc1.storage_config = SimpleNamespace(pp_rank=1)
        cc1.pp_prefetch_command_group = object()
        cc1.pp_prefetch_state_lock = threading.Lock()
        cc1.pp_prefetch_states = {}
        cc1.pp_prefetch_decisions = {}

        handle = CacheRequestHandle("r_pp_shrunk", 0)
        ticket = PPPrefetchTicket(
            handle=handle,
            prefetch_key=RadixKey(array("q", [2] * 256)),
            last_hash=None,
            prefix_keys=None,
            matched_prefix_tokens=[1] * 256,
            pool_specs=(),
        )
        for cc in (cc0, cc1):
            op = PrefetchOperation(handle, ticket.prefetch_key)
            cc.pp_prefetch_states[handle.rid] = PPPrefetchState(
                ticket=ticket, operation=op, consumed=True
            )

        # Before retirement, PP0's consumed ticket rejects any new submission.
        self.assertEqual(cc0.get_prefetch_submission(handle.rid).decision, False)

        # _refetch_staged on both PP0 and PP1 retires the consumed ticket.
        for pp_rank, cc in ((0, cc0), (1, cc1)):
            cache = UnifiedRadixCache.__new__(UnifiedRadixCache)
            cache.pp_size = 2
            cache.pp_rank = pp_rank
            cache.cache_controller = cc
            cache.storage_prefetch_retries = StoragePrefetchRetries()
            pipeline = BufferModePipeline.__new__(BufferModePipeline)
            pipeline._cache = cache
            pipeline.reset()
            pipeline.release_staged_hold = Mock()
            staged = _StagedPrefetch(
                request=handle,
                key_tokens=array("q", [1] * 512),
                extra_key=None,
                cache_salt=None,
                matched_len=256,
                num_tokens=256,
                occupied_tokens=256,
                host_indices=torch.arange(256, dtype=torch.int64),
                aux_xfers=[],
                hash_values=[],
                operation_id=1,
            )
            pipeline._refetch_staged(staged)

        self.assertIsNone(cc0.get_prefetch_submission(handle.rid))
        self.assertNotIn(handle.rid, cc0.pp_prefetch_states)
        self.assertNotIn(handle.rid, cc1.pp_prefetch_states)

        # Downstream stage binds the renewed ticket via sync_pp_prefetch_decision.
        cache1 = UnifiedRadixCache.__new__(UnifiedRadixCache)
        cache1.pp_size = 2
        cache1.pp_rank = 1
        cache1.cache_controller = cc1
        cache1._all_reduce = lambda tensor, _op: tensor.fill_(1)
        cache1.sync_pp_prefetch_decision(handle.rid, None)
        self.assertIs(
            cc1.pp_prefetch_decisions.get(handle.rid), PPPrefetchDecision.TICKETED
        )


if __name__ == "__main__":
    unittest.main()
