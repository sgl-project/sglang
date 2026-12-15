"""Unit tests for buffer-mode device-pin reclaim and live anchor headroom."""

# ruff: noqa: E402

import unittest
from array import array
from collections import deque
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


def _make_own_pool_cache(
    state: dict[str, int],
    *,
    pp_size: int = 1,
    include_mamba: bool = False,
):
    cache = UnifiedRadixCache.__new__(UnifiedRadixCache)
    cache.disable = False
    cache.pp_size = pp_size
    cache._fenced_write_acks = deque()
    cache.metrics_collector = None
    cache.tree_components = (
        (BASE_COMPONENT_TYPE, ComponentType.MAMBA)
        if include_mamba
        else (BASE_COMPONENT_TYPE,)
    )
    cache._family_slot_ids = (
        {TREE_TOKEN: BASE_COMPONENT_TYPE, TREE_STATE: ComponentType.MAMBA}
        if include_mamba
        else {TREE_TOKEN: BASE_COMPONENT_TYPE}
    )
    cache._window_sub_pools_by_slot = lambda: {}
    cache.token_to_kv_pool_allocator = SimpleNamespace(
        pools_share_memory=False,
        owner_available_size=lambda: state["avail"],
    )
    cache.full_evictable_size = lambda: state["evictable"]

    if include_mamba:
        cache._pool_available = lambda ct: (
            state["mamba_avail"] if ct == ComponentType.MAMBA else state["avail"]
        )

    def fake_evict(params, *, demand=None):
        take = min(params.num_tokens, state["evictable"])
        state["evictable"] -= take
        state["avail"] += take
        if include_mamba and params.mamba_num > 0:
            take_m = min(params.mamba_num, state.get("mamba_evictable", 0))
            state["mamba_evictable"] = state.get("mamba_evictable", 0) - take_m
            state["mamba_avail"] = state.get("mamba_avail", 0) + take_m
        return EvictResult(num_tokens_evicted=take)

    cache._evict = fake_evict
    return cache


def _make_pipeline(cache: UnifiedRadixCache, *, min_headroom: int = 0):
    pipeline = BufferModePipeline.__new__(BufferModePipeline)
    pipeline._cache = cache
    pipeline.anchor_lock_cap_tokens = 100000
    pipeline._anchor_min_headroom_tokens = min_headroom
    pipeline.reset()
    cache.buffer_pipeline = pipeline
    return pipeline


class TestBufferModeReclaimDevicePins(CustomTestCase):
    def setUp(self):
        override = get_context().override_server_args()
        override.install()
        self.addCleanup(override.restore)

    def test_drains_merged_d2h_ack_via_writing_check_then_anchors_lifo(self):
        """D2H locks drain one merged ack at a time via writing_check so later
        copies stay async once room is freed; anchor locks release LIFO while
        protecting the request executing load-back."""
        state = {"avail": 0, "evictable": 0}
        node_tokens = {10: 512, 20: 1024}

        cache = _make_own_pool_cache(state)
        cache.tree_core = SimpleNamespace(
            page_size=128,
            is_eagle=False,
            dec_full_pin=lambda nid: state.__setitem__(
                "evictable", state["evictable"] + node_tokens[nid]
            ),
        )
        pipeline = _make_pipeline(cache)

        ev1 = SimpleNamespace(synchronize=Mock())
        ev2 = SimpleNamespace(synchronize=Mock())
        # First ACK carries two merged backup IDs; both must complete via writing_check.
        ack1 = SimpleNamespace(
            node_ids=[1, 2], finish_event=ev1, num_tokens_by_pool=None
        )
        ack2 = SimpleNamespace(node_ids=[3], finish_event=ev2, num_tokens_by_pool=None)
        cache.cache_controller = SimpleNamespace(
            start_writing=Mock(),
            ack_write_queue=[ack1, ack2],
        )
        pipeline.ongoing_write_through = {1: object(), 2: object(), 3: object()}
        completed_ids = []

        def fake_finish_backup_ack(ack_id):
            pipeline.ongoing_write_through.pop(ack_id)
            completed_ids.append(ack_id)
            state["evictable"] += 256

        pipeline.finish_backup_ack = fake_finish_backup_ack

        # Demand 512: draining merged ack1 (2 * 256) suffices; ack2 stays async.
        res = cache.evict_for_alloc(KVDemand(full_tokens=512))
        self.assertEqual(res.num_tokens_evicted, 512)
        self.assertEqual(state["avail"], 512)
        self.assertEqual(completed_ids, [1, 2])
        ev1.synchronize.assert_called_once()
        ev2.synchronize.assert_not_called()
        self.assertEqual(list(pipeline.ongoing_write_through), [3])

        # Drain remaining D2H + release anchors LIFO, protecting active req.
        state["avail"] = 0
        req_old = CacheRequestHandle("req_old", 0)
        req_active = CacheRequestHandle("req_active", 0)
        pipeline.anchor_locks[req_old] = _AnchorLock(node_id=10, tokens=512)
        pipeline.anchor_locks[req_active] = _AnchorLock(node_id=20, tokens=1024)
        pipeline.anchor_locked_tokens_ = 1536
        pipeline._active_load_back_request = req_active

        res2 = cache.evict_for_alloc(KVDemand(full_tokens=768))
        self.assertEqual(res2.num_tokens_evicted, 768)
        self.assertEqual(state["avail"], 768)
        self.assertEqual(completed_ids, [1, 2, 3])
        ev2.synchronize.assert_called_once()
        self.assertNotIn(req_old, pipeline.anchor_locks)
        self.assertIn(req_active, pipeline.anchor_locks)

    def test_mamba_only_shortfall_does_not_drop_full_anchor_locks(self):
        """On separate pools, a Mamba-only shortfall must not drop FULL anchor
        locks (which only pin FULL KV)."""
        state = {"avail": 4096, "evictable": 0, "mamba_avail": 0, "mamba_evictable": 0}
        cache = _make_own_pool_cache(state, include_mamba=True)
        cache.tree_core = SimpleNamespace(
            page_size=128,
            is_eagle=False,
            dec_full_pin=Mock(),
        )
        pipeline = _make_pipeline(cache)
        req = CacheRequestHandle("req_full", 0)
        pipeline.anchor_locks[req] = _AnchorLock(node_id=10, tokens=2048)
        pipeline.anchor_locked_tokens_ = 2048

        cache.evict_for_alloc(KVDemand(full_tokens=0, state_slots=1))
        self.assertIn(req, pipeline.anchor_locks)
        cache.tree_core.dec_full_pin.assert_not_called()

    def test_reclaim_jointly_shared_pool_reclaims_pins_and_skips_impossible(self):
        """Shared-memory reclaim_jointly runs real _reclaim_with_fit without
        redundant fits_after_frees checks, skips impossible/state-only demands,
        and reclaims pins only when FULL anchors can actually help."""
        state = {"avail": 0, "evictable": 0, "state_avail": 2, "state_evictable": 0}
        node_tokens = {10: 2048, 20: 2048}

        cache = UnifiedRadixCache.__new__(UnifiedRadixCache)
        cache.disable = False
        cache.pp_size = 1
        cache.evicts_by_joint_lru = False
        cache._fenced_write_acks = deque()
        cache.metrics_collector = None
        cache.tree_components = (BASE_COMPONENT_TYPE,)
        cache.full_evictable_size = lambda: state["evictable"]
        cache.supports_mamba = lambda: True
        cache.mamba_evictable_size = lambda: state["state_evictable"]
        cache._reclaimable_units = lambda: {
            "full": state["evictable"],
            "mamba": state["state_evictable"],
        }

        fits_calls = {"n": 0}
        admits_evictable_fulls = []

        def fits_after_frees(demands):
            fits_calls["n"] += 1
            return state["avail"] >= demands.get("full", 0) and state[
                "state_avail"
            ] >= demands.get("mamba", 0)

        def admits(demand, *, empty_pool=False, evictable=None):
            if empty_pool:
                return demand.full_tokens <= 4096 and demand.state_slots <= 4
            ev = evictable or {}
            admits_evictable_fulls.append(ev.get("full", 0))
            return (
                state["avail"] + ev.get("full", 0) >= demand.full_tokens
                and state["state_avail"] + ev.get("mamba", 0) >= demand.state_slots
            )

        allocator = SimpleNamespace(
            pools_share_memory=True,
            window_pool_names=lambda: (),
            sub_pool_roles=lambda: ("full", (), "mamba"),
            page_demands=lambda demand: {
                "full": demand.full_tokens,
                "mamba": demand.state_slots,
            },
            fits_after_frees=fits_after_frees,
            units_fit=lambda units: (
                state["avail"] >= units.get("full", 0)
                and state["state_avail"] >= units.get("mamba", 0)
            ),
            admits=admits,
            compaction_can_run=lambda: False,
        )
        cache.token_to_kv_pool_allocator = allocator
        cache._units_demand = lambda units: KVDemand(
            full_tokens=units.get("full", 0), state_slots=units.get("mamba", 0)
        )

        def fake_evict_units(reclaimable, demands, result):
            need = max(0, demands.get("full", 0) - state["avail"])
            take = min(need, reclaimable.get("full", 0), state["evictable"])
            state["evictable"] -= take
            state["avail"] += take
            result.num_tokens_evicted += take

        cache._evict_units = fake_evict_units
        cache.tree_core = SimpleNamespace(
            page_size=128,
            is_eagle=False,
            dec_full_pin=lambda nid: state.__setitem__(
                "evictable", state["evictable"] + node_tokens[nid]
            ),
        )
        pipeline = _make_pipeline(cache)
        req1 = CacheRequestHandle("req_1", 0)
        req2 = CacheRequestHandle("req_2", 0)
        pipeline.anchor_locks[req1] = _AnchorLock(node_id=10, tokens=2048)
        pipeline.anchor_locks[req2] = _AnchorLock(node_id=20, tokens=2048)
        pipeline.anchor_locked_tokens_ = 4096

        # 1) When free space already fits, reclaim_jointly runs fits_after_frees once.
        state["avail"] = 1024
        fits_calls["n"] = 0
        res_fit = cache.evict_for_alloc(KVDemand(full_tokens=512))
        self.assertEqual(res_fit.num_tokens_evicted, 0)
        self.assertEqual(fits_calls["n"], 1)
        self.assertEqual(len(pipeline.anchor_locks), 2)

        # 2) Impossible demand (> empty pool 4096): must not release pins.
        state["avail"] = 0
        res_big = cache.evict_for_alloc(KVDemand(full_tokens=8192))
        self.assertEqual(res_big.num_tokens_evicted, 0)
        self.assertEqual(len(pipeline.anchor_locks), 2)

        # 3) Unsatisfiable state-slot demand (needs 3, only 2 avail + 0 evictable):
        #    empty_pool admits(4) is True, but FULL anchors cannot relieve state slots.
        res_state = cache.evict_for_alloc(KVDemand(full_tokens=512, state_slots=3))
        self.assertEqual(res_state.num_tokens_evicted, 0)
        self.assertEqual(len(pipeline.anchor_locks), 2)

        # 4) Feasible demand (3072): releases req2 then req1 and evicts 3072
        #    with minimal fits_after_frees checks (initial miss + final fit)
        #    and caches the unchanged optimistic admits(4096) result across the
        #    no-op retry after releasing req2 (no duplicate 4096 before req1).
        fits_calls["n"] = 0
        admits_evictable_fulls.clear()
        res = cache.evict_for_alloc(KVDemand(full_tokens=3072))
        self.assertEqual(res.num_tokens_evicted, 3072)
        self.assertEqual(state["avail"], 3072)
        self.assertEqual(len(pipeline.anchor_locks), 0)
        self.assertEqual(fits_calls["n"], 2)
        self.assertEqual(admits_evictable_fulls, [0, 4096, 2048, 4096])

    def test_pp_stages_with_skewed_d2h_acks_evict_identical_victims(self):
        """When PP0 already finished D2H on leaf A while PP1 still holds A's
        D2H lock, draining local D2H pins before victim selection ensures both
        stages evict the exact same LRU leaf and neither drops local anchors."""

        def make_pp_stage(locked_leaf_a: bool):
            leaves = {"A": 256, "B": 256}
            locked = {"A"} if locked_leaf_a else set()
            evicted_order = []
            state = {"avail": 0, "evictable": 256 if locked_leaf_a else 512}
            cache = _make_own_pool_cache(state, pp_size=2)

            def lru_evict(params, *, demand=None):
                evicted = 0
                for name in ("A", "B"):
                    if evicted >= params.num_tokens:
                        break
                    if name in leaves and name not in locked:
                        toks = leaves.pop(name)
                        evicted_order.append(name)
                        state["evictable"] -= toks
                        state["avail"] += toks
                        evicted += toks
                return EvictResult(num_tokens_evicted=evicted)

            cache._evict = lru_evict
            cache.tree_core = SimpleNamespace(
                page_size=128, is_eagle=False, dec_full_pin=Mock()
            )
            pipeline = _make_pipeline(cache)
            if locked_leaf_a:
                ack = SimpleNamespace(
                    node_ids=[1],
                    finish_event=SimpleNamespace(synchronize=Mock()),
                    num_tokens_by_pool=None,
                )
                cache.cache_controller = SimpleNamespace(
                    start_writing=Mock(), ack_write_queue=[ack]
                )
                pipeline.ongoing_write_through = {1: object()}

                def finish_ack(ack_id):
                    pipeline.ongoing_write_through.pop(ack_id)
                    locked.discard("A")
                    state["evictable"] += 256

                pipeline.finish_backup_ack = finish_ack

            req = CacheRequestHandle("pp_req", 0)
            pipeline.anchor_locks[req] = _AnchorLock(node_id=99, tokens=1024)
            pipeline.anchor_locked_tokens_ = 1024
            return cache, pipeline, evicted_order

        pp0_cache, pp0_pipe, pp0_evicted = make_pp_stage(locked_leaf_a=False)
        pp1_cache, pp1_pipe, pp1_evicted = make_pp_stage(locked_leaf_a=True)

        pp0_cache.evict_for_alloc(KVDemand(full_tokens=256))
        pp1_cache.evict_for_alloc(KVDemand(full_tokens=256))

        # Both PP stages evict oldest leaf "A" (without PP1 skewing to "B").
        self.assertEqual(pp0_evicted, ["A"])
        self.assertEqual(pp1_evicted, ["A"])
        self.assertEqual(len(pp0_pipe.anchor_locks), 1)
        self.assertEqual(len(pp1_pipe.anchor_locks), 1)

        # Shared-pool reclaim_jointly must also pre-drain local D2H pins on
        # PP > 1 so skewed ACK completion never picks divergent LRU victims.
        def make_shared_pp_stage(locked_leaf_a: bool):
            leaves = {"A": 256, "B": 256}
            locked = {"A"} if locked_leaf_a else set()
            evicted_order = []
            state = {"avail": 0, "evictable": 256 if locked_leaf_a else 512}
            cache = UnifiedRadixCache.__new__(UnifiedRadixCache)
            cache.disable = False
            cache.pp_size = 2
            cache.evicts_by_joint_lru = False
            cache.full_evictable_size = lambda: state["evictable"]
            cache.supports_mamba = lambda: False
            cache._window_sub_pools_by_slot = lambda: {}
            cache._reclaimable_units = lambda: {"full": state["evictable"]}

            allocator = SimpleNamespace(
                pools_share_memory=True,
                window_pool_names=lambda: (),
                sub_pool_roles=lambda: ("full", (), None),
                page_demands=lambda demand: {"full": demand.full_tokens},
                fits_after_frees=lambda d: state["avail"] >= d.get("full", 0),
                units_fit=lambda u: state["avail"] >= u.get("full", 0),
                admits=lambda demand, *, empty_pool=False, evictable=None: (
                    True
                    if empty_pool
                    else state["avail"] + (evictable or {}).get("full", 0)
                    >= demand.full_tokens
                ),
                compaction_can_run=lambda: False,
            )
            cache.token_to_kv_pool_allocator = allocator
            cache._units_demand = lambda units: KVDemand(
                full_tokens=units.get("full", 0)
            )

            def fake_evict_units(reclaimable, demands, result):
                need = max(0, demands.get("full", 0) - state["avail"])
                for name in ("A", "B"):
                    if result.num_tokens_evicted >= need:
                        break
                    if name in leaves and name not in locked:
                        toks = leaves.pop(name)
                        evicted_order.append(name)
                        state["evictable"] -= toks
                        state["avail"] += toks
                        result.num_tokens_evicted += toks

            cache._evict_units = fake_evict_units
            pipeline = _make_pipeline(cache)
            if locked_leaf_a:
                pipeline.ongoing_write_through[1] = object()

                def drain_a():
                    if not pipeline.ongoing_write_through:
                        return False
                    pipeline.ongoing_write_through.clear()
                    locked.discard("A")
                    state["evictable"] += 256
                    return True

                pipeline.drain_one_inflight_write_through_lock = drain_a
            else:
                pipeline.drain_one_inflight_write_through_lock = lambda: False
            return cache, evicted_order

        sp0, sp0_evicted = make_shared_pp_stage(locked_leaf_a=False)
        sp1, sp1_evicted = make_shared_pp_stage(locked_leaf_a=True)
        sp0.evict_for_alloc(KVDemand(full_tokens=256))
        sp1.evict_for_alloc(KVDemand(full_tokens=256))
        self.assertEqual(sp0_evicted, ["A"])
        self.assertEqual(sp1_evicted, ["A"])

    def test_try_lock_anchor_enforces_headroom_and_allows_zero_cost_repin(self):
        """try_lock_anchor returns cap_skip and rolls back dec_full_pin when
        pinning would breach _anchor_min_headroom_tokens, while permitting
        zero-cost re-pins and skipping local checks under pp_size > 1."""
        state = {"avail": 512, "evictable": 2048}
        pin_count = {"n": 0}
        pins = []

        cache = _make_own_pool_cache(state)

        def inc_pin(nid):
            pins.append(("inc", nid))
            if pin_count["n"] == 0:
                state["evictable"] -= 1536
            pin_count["n"] += 1

        def dec_pin(nid):
            pins.append(("dec", nid))
            pin_count["n"] -= 1
            if pin_count["n"] == 0:
                state["evictable"] += 1536

        cache.tree_core = SimpleNamespace(
            page_size=128,
            is_eagle=False,
            match_full_device_prefix=lambda key: (1536, 42, 1536),
            inc_full_pin=inc_pin,
            dec_full_pin=dec_pin,
        )
        pipeline = _make_pipeline(cache, min_headroom=2048)
        empty_media = RadixKey(array("q")).media_identity

        def bind_req(rid: str):
            req = CacheRequestHandle(rid, 0)
            pipeline._prefetch_prefix_ctx[req] = (
                array("q", [1] * 1536),
                None,
                None,
                empty_media,
            )
            cache.ongoing_prefetch[req] = SimpleNamespace(
                prefetch_key=RadixKey(array("q"))
            )
            return req

        cache.ongoing_prefetch = {}
        req1 = bind_req("req_low_headroom")

        # avail(512) + evict_after(512) = 1024 < 2048 -> cap_skip + rollback.
        status, matched = pipeline.try_lock_anchor(req1, remaining_full_tokens=0)
        self.assertEqual((status, matched), ("cap_skip", 1536))
        self.assertEqual(pins, [("inc", 42), ("dec", 42)])
        self.assertNotIn(req1, pipeline.anchor_locks)
        self.assertEqual(pipeline.anchor_locked_tokens_, 0)

        # With enough headroom (avail=2048), pin succeeds.
        state["avail"] = 2048
        pins.clear()
        status2, _ = pipeline.try_lock_anchor(req1, remaining_full_tokens=0)
        self.assertEqual(status2, "locked")
        self.assertEqual(pins, [("inc", 42)])

        # Zero-cost re-pin on the already-pinned node succeeds even below reserve.
        state["avail"] = 0
        req_repin = bind_req("req_zero_cost_repin")
        status_repin, _ = pipeline.try_lock_anchor(req_repin, remaining_full_tokens=0)
        self.assertEqual(status_repin, "locked")

        # Under pp_size > 1, local headroom check is skipped even on fresh pin.
        cache.pp_size = 2
        pin_count["n"] = 0
        state["avail"] = 0
        state["evictable"] = 2048
        req_pp = bind_req("req_pp")
        status3, _ = pipeline.try_lock_anchor(req_pp, remaining_full_tokens=0)
        self.assertEqual(status3, "locked")

    def test_buffer_mode_decode_zero_new_pages_skips_make_room(self):
        """Paged decode needing 0 new pages must not call make_room (which
        would trigger unnecessary buffer-mode D2H syncs or anchor drops)."""
        seq_lens = torch.tensor([258, 258, 258, 258], dtype=torch.int64)
        sentinel = torch.tensor([1, 2, 3, 4], dtype=torch.int64)
        tree_cache = SimpleNamespace(buffer_pipeline=object())

        # StaticKVStorage
        static_alloc = SimpleNamespace(
            page_size=128, alloc_decode=Mock(return_value=sentinel)
        )
        static_storage = StaticKVStorage.__new__(StaticKVStorage)
        static_storage._allocator = static_alloc
        make_room_static = Mock()
        out_static = static_storage.take_decode(
            rows=None,
            seq_lens=seq_lens,
            seq_lens_cpu=seq_lens,
            last_loc=None,
            make_room=make_room_static,
            tree_cache=tree_cache,
        )
        self.assertIs(out_static, sentinel)
        make_room_static.assert_not_called()
        self.assertEqual(
            static_alloc.alloc_decode.call_args.kwargs.get("num_new_pages"), 0
        )

        # KVStorage (unified pool)
        unified_alloc = SimpleNamespace(
            page_size=128, alloc_decode=Mock(return_value=sentinel)
        )
        kv_storage = KVStorage.__new__(KVStorage)
        kv_storage._allocator = unified_alloc
        make_room_kv = Mock()
        out_kv = kv_storage.take_decode(
            rows=sentinel,
            seq_lens=seq_lens,
            seq_lens_cpu=seq_lens,
            last_loc=None,
            make_room=make_room_kv,
            tree_cache=tree_cache,
        )
        self.assertIs(out_kv, sentinel)
        make_room_kv.assert_not_called()
        self.assertEqual(
            unified_alloc.alloc_decode.call_args.kwargs.get("num_new_pages"), 0
        )

        # When one sequence crosses a page boundary (257 -> (257-1)%128 == 0),
        # make_room is called with exactly 1 page (128 tokens), not 4 * 128,
        # and the count is forwarded to alloc_decode.
        crossing = torch.tensor([257, 258, 258, 258], dtype=torch.int64)
        static_storage.take_decode(
            rows=None,
            seq_lens=crossing,
            seq_lens_cpu=crossing,
            last_loc=None,
            make_room=make_room_static,
            tree_cache=tree_cache,
        )
        make_room_static.assert_called_once_with(128)
        self.assertEqual(
            static_alloc.alloc_decode.call_args.kwargs.get("num_new_pages"), 1
        )

    def test_buffer_mode_extend_uses_exact_page_delta_and_forwards_count(self):
        """Paged buffer_only extend (including EAGLE) must request only the
        actual new page delta and forward num_new_pages to alloc_extend."""
        sentinel = torch.tensor([1, 2], dtype=torch.int64)
        tree_cache = SimpleNamespace(buffer_pipeline=object())

        # Growing 128 -> 256 with page_size=128 needs 1 new page (128 tokens), not 256.
        prefix_128 = torch.tensor([128], dtype=torch.int64)
        seq_256 = torch.tensor([256], dtype=torch.int64)
        last_loc = torch.tensor([127], dtype=torch.int64)

        static_alloc = SimpleNamespace(
            page_size=128, alloc_extend=Mock(return_value=sentinel)
        )
        static_storage = StaticKVStorage.__new__(StaticKVStorage)
        static_storage._allocator = static_alloc
        make_room_static = Mock()
        static_storage.take_extend(
            rows=None,
            prefix_lens=prefix_128,
            prefix_lens_cpu=prefix_128,
            seq_lens=seq_256,
            seq_lens_cpu=seq_256,
            last_loc=last_loc,
            num_tokens=128,
            make_room=make_room_static,
            tree_cache=tree_cache,
        )
        make_room_static.assert_called_once_with(128)
        self.assertEqual(
            static_alloc.alloc_extend.call_args.kwargs.get("num_new_pages"), 1
        )

        # In-page extend (130 -> 134) needs 0 new pages: skip make_room.
        prefix_130 = torch.tensor([130], dtype=torch.int64)
        seq_134 = torch.tensor([134], dtype=torch.int64)
        make_room_static.reset_mock()
        static_storage.take_extend(
            rows=None,
            prefix_lens=prefix_130,
            prefix_lens_cpu=prefix_130,
            seq_lens=seq_134,
            seq_lens_cpu=seq_134,
            last_loc=last_loc,
            num_tokens=4,
            make_room=make_room_static,
            tree_cache=tree_cache,
        )
        make_room_static.assert_not_called()
        self.assertEqual(
            static_alloc.alloc_extend.call_args.kwargs.get("num_new_pages"), 0
        )

        # Same for KVStorage (unified pool).
        unified_alloc = SimpleNamespace(
            page_size=128, alloc_extend=Mock(return_value=sentinel)
        )
        kv_storage = KVStorage.__new__(KVStorage)
        kv_storage._allocator = unified_alloc
        make_room_kv = Mock()
        kv_storage.take_extend(
            rows=sentinel,
            prefix_lens=prefix_128,
            prefix_lens_cpu=prefix_128,
            seq_lens=seq_256,
            seq_lens_cpu=seq_256,
            last_loc=last_loc,
            num_tokens=128,
            make_room=make_room_kv,
            tree_cache=tree_cache,
        )
        make_room_kv.assert_called_once_with(128)
        self.assertEqual(
            unified_alloc.alloc_extend.call_args.kwargs.get("num_new_pages"), 1
        )

    def test_evict_tolerates_minimal_fixtures_without_pipeline_or_pp_size(self):
        """Fixtures constructed via __new__ without buffer_pipeline or pp_size
        must still succeed in evict_pool_shortfalls."""
        state = {"avail": 0, "evictable": 256}
        cache = _make_own_pool_cache(state)
        del cache.pp_size
        # No buffer_pipeline attribute set either.
        res = cache.evict_pool_shortfalls(KVDemand(full_tokens=256))
        self.assertEqual(res.num_tokens_evicted, 256)
        self.assertEqual(state["avail"], 256)

    def test_non_buffer_decode_preserves_strict_allocator_signature(self):
        """Outside buffer_only mode, storage wrappers must not forward
        num_new_pages so strict/simulator allocators remain compatible."""
        seq_lens = torch.tensor([258, 258], dtype=torch.int64)
        sentinel = torch.tensor([1, 2], dtype=torch.int64)

        def strict_decode(sl, sl_cpu, last_loc):
            return sentinel

        static_alloc = SimpleNamespace(page_size=128, alloc_decode=strict_decode)
        static_storage = StaticKVStorage.__new__(StaticKVStorage)
        static_storage._allocator = static_alloc
        make_room = Mock()
        out = static_storage.take_decode(
            rows=None,
            seq_lens=seq_lens,
            seq_lens_cpu=seq_lens,
            last_loc=None,
            make_room=make_room,
            tree_cache=SimpleNamespace(buffer_pipeline=None),
        )
        self.assertIs(out, sentinel)
        make_room.assert_called_once_with(256)

    def test_reclaim_with_fit_stops_after_swa_only_eviction(self):
        """SWA-only eviction mutates result.window_num_tokens_evicted in place;
        _reclaim_with_fit must detect the delta by value and stop immediately."""
        state = {"swa_avail": 0, "swa_evictable": 256}
        evict_passes = []
        fits_calls = {"n": 0}

        cache = UnifiedRadixCache.__new__(UnifiedRadixCache)
        cache.disable = False
        cache.evicts_by_joint_lru = False
        cache.full_evictable_size = lambda: 0
        cache.supports_mamba = lambda: False
        cache._window_sub_pools_by_slot = lambda: {}
        cache._reclaimable_units = lambda: {"full": 0, "swa": state["swa_evictable"]}

        def fits_after_frees(demands):
            fits_calls["n"] += 1
            return state["swa_avail"] >= demands.get("swa", 0)

        allocator = SimpleNamespace(
            pools_share_memory=True,
            window_pool_names=lambda: ("swa",),
            sub_pool_roles=lambda: ("full", ("swa",), None),
            fits_after_frees=fits_after_frees,
            units_fit=lambda units: state["swa_avail"] >= units.get("swa", 0),
            admits=lambda demand, *, empty_pool=False, evictable=None: True,
            compaction_can_run=lambda: False,
        )
        cache.token_to_kv_pool_allocator = allocator
        cache._units_demand = lambda units: KVDemand(
            full_tokens=units.get("full", 0),
            window_tokens={"swa": units.get("swa", 0)},
        )

        def fake_evict_units(reclaimable, demands, result):
            evict_passes.append(set(reclaimable.keys()))
            if "swa" in reclaimable and state["swa_evictable"] >= 256:
                state["swa_evictable"] -= 256
                state["swa_avail"] += 256
                result.add(EvictResult(window_num_tokens_evicted={"swa": 256}))

        cache._evict_units = fake_evict_units
        result, fits = cache._reclaim_with_fit({"swa": 256})
        self.assertIs(fits, True)
        self.assertEqual(result.window_num_tokens_evicted, {"swa": 256})
        # Stops right after the first pass ("short" == {"swa"}) without running
        # spent_first ("full") or kept ("swa") again.
        self.assertEqual(evict_passes, [{"swa"}])
        self.assertEqual(fits_calls["n"], 2)

    def test_cpu_simulator_and_npu_alloc_decode_reuse_num_new_pages(self):
        """CPU simulator _alloc_decode_cpu and NPUPagedTokenToKVPoolAllocator
        must accept and reuse num_new_pages, and StaticKVStorage must forward
        num_new_pages on regular NPU while skipping HiSparse allocators."""
        import importlib.util
        from pathlib import Path
        from unittest.mock import patch

        from sglang.srt.hardware_backend.npu.allocator_npu import (
            NPUPagedTokenToKVPoolAllocator,
        )

        # 1) StaticKVStorage forwards num_new_pages on regular NPU, skips HiSparse.
        seq_lens = torch.tensor([258, 258], dtype=torch.int64)
        prefix_lens = torch.tensor([128, 128], dtype=torch.int64)
        last_loc = torch.tensor([127, 127], dtype=torch.int64)
        sentinel = torch.tensor([1, 2], dtype=torch.int64)
        tree_cache = SimpleNamespace(buffer_pipeline=object())

        npu_alloc = SimpleNamespace(
            page_size=128,
            alloc_extend=Mock(return_value=sentinel),
            alloc_decode=Mock(return_value=sentinel),
        )
        static_storage = StaticKVStorage.__new__(StaticKVStorage)
        static_storage._allocator = npu_alloc
        with patch("sglang.srt.mem_cache.static_kv_storage.is_npu", return_value=True):
            static_storage.take_extend(
                rows=None,
                prefix_lens=prefix_lens,
                prefix_lens_cpu=prefix_lens,
                seq_lens=seq_lens,
                seq_lens_cpu=seq_lens,
                last_loc=last_loc,
                num_tokens=260,
                make_room=Mock(),
                tree_cache=tree_cache,
            )
            static_storage.take_decode(
                rows=None,
                seq_lens=seq_lens,
                seq_lens_cpu=seq_lens,
                last_loc=last_loc,
                make_room=Mock(),
                tree_cache=tree_cache,
            )
        self.assertEqual(
            npu_alloc.alloc_extend.call_args.kwargs.get("num_new_pages"), 4
        )
        self.assertEqual(
            npu_alloc.alloc_decode.call_args.kwargs.get("num_new_pages"), 0
        )

        hisparse_alloc = SimpleNamespace(
            page_size=128,
            hisparse_attn_allocator=object(),
            get_extend_allocation_demand=Mock(return_value=256),
            alloc_extend=Mock(return_value=sentinel),
            alloc_decode=Mock(return_value=sentinel),
        )
        static_storage._allocator = hisparse_alloc
        static_storage.take_extend(
            rows=None,
            prefix_lens=prefix_lens,
            prefix_lens_cpu=prefix_lens,
            seq_lens=seq_lens,
            seq_lens_cpu=seq_lens,
            last_loc=last_loc,
            num_tokens=260,
            make_room=Mock(),
            tree_cache=tree_cache,
        )
        static_storage.take_decode(
            rows=None,
            seq_lens=seq_lens,
            seq_lens_cpu=seq_lens,
            last_loc=last_loc,
            make_room=Mock(),
            tree_cache=tree_cache,
        )
        self.assertNotIn("num_new_pages", hisparse_alloc.alloc_extend.call_args.kwargs)
        self.assertNotIn("num_new_pages", hisparse_alloc.alloc_decode.call_args.kwargs)

        # 2) NPUPagedTokenToKVPoolAllocator.alloc_decode reuses num_new_pages.
        npu_real = NPUPagedTokenToKVPoolAllocator.__new__(
            NPUPagedTokenToKVPoolAllocator
        )
        npu_real.page_size = 128
        npu_real.debug_mode = False
        npu_real.free_pages = torch.tensor([5, 6, 7], dtype=torch.int64)
        with patch(
            "sglang.srt.hardware_backend.npu.allocator_npu.get_num_new_pages",
            side_effect=AssertionError("should reuse num_new_pages"),
        ):
            out0 = npu_real.alloc_decode(
                torch.tensor([258, 258], dtype=torch.int64),
                torch.tensor([258, 258], dtype=torch.int64),
                torch.tensor([10, 20], dtype=torch.int64),
                num_new_pages=0,
            )
            self.assertEqual(out0.tolist(), [11, 21])
            self.assertEqual(npu_real.free_pages.tolist(), [5, 6, 7])
            out1 = npu_real.alloc_decode(
                torch.tensor([257, 258], dtype=torch.int64),
                torch.tensor([257, 258], dtype=torch.int64),
                torch.tensor([10, 20], dtype=torch.int64),
                num_new_pages=1,
            )
            self.assertEqual(out1.tolist(), [5 * 128, 21])
            self.assertEqual(npu_real.free_pages.tolist(), [6, 7])

        # 3) CPU simulator _alloc_decode_cpu accepts and reuses num_new_pages.
        sim_path = (
            Path(__file__).resolve().parents[4]
            / "tools/sglang-simulator/src/sglang_simulator/simulation/sglang/mem_cache_allocator.py"
        )
        if sim_path.exists():
            import sys
            import types

            sim_mod_name = "_test_sim_mem_cache_allocator"
            fake_hook_pkg = types.ModuleType("sglang_simulator.hook")
            fake_hook_pkg.BaseHook = object
            with patch.dict(
                sys.modules,
                {
                    "sglang_simulator": types.ModuleType("sglang_simulator"),
                    "sglang_simulator.hook": fake_hook_pkg,
                },
            ):
                spec = importlib.util.spec_from_file_location(sim_mod_name, sim_path)
                sim_mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(sim_mod)

            sim_alloc = SimpleNamespace(
                page_size=128,
                need_sort=False,
                free_pages=torch.tensor([5, 6, 7], dtype=torch.int64),
            )
            with patch(
                "sglang.srt.mem_cache.utils.get_num_new_pages",
                side_effect=AssertionError("should reuse num_new_pages"),
            ):
                sim_out0 = sim_mod._alloc_decode_cpu(
                    sim_alloc,
                    torch.tensor([258, 258], dtype=torch.int64),
                    torch.tensor([258, 258], dtype=torch.int64),
                    torch.tensor([10, 20], dtype=torch.int64),
                    num_new_pages=0,
                )
                self.assertEqual(sim_out0.tolist(), [11, 21])
                self.assertEqual(sim_alloc.free_pages.tolist(), [5, 6, 7])
                sim_out1 = sim_mod._alloc_decode_cpu(
                    sim_alloc,
                    torch.tensor([257, 258], dtype=torch.int64),
                    torch.tensor([257, 258], dtype=torch.int64),
                    torch.tensor([10, 20], dtype=torch.int64),
                    num_new_pages=1,
                )
                self.assertEqual(sim_out1.tolist(), [5 * 128, 21])
                self.assertEqual(sim_alloc.free_pages.tolist(), [6, 7])


if __name__ == "__main__":
    unittest.main()
