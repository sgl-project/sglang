"""Windows of different lengths are separate sub-pools named by their length.

A plan may declare several windows, each a sub-pool named by its own length.
Its prefix tree slot is named by its sub-pool. Storage, sizing, the allocator,
the prefix tree and PD peers hold any number of windows; host stores carry one
further window and refuse more where they read it.
"""

import random
import unittest
from array import array
from types import SimpleNamespace

import torch
from test_unified_chain_realize import _live_bytes, _page_bytes

from sglang.srt.mem_cache.base_prefix_cache import evictable_by_sub_pool
from sglang.srt.mem_cache.capacity import create_prefill_budget
from sglang.srt.mem_cache.kv.alloc.demand import KVDemand
from sglang.srt.mem_cache.kv.alloc.pricing import feasible, first_plan
from sglang.srt.mem_cache.kv.build import UnifiedBuildContext, build_kv_storage
from sglang.srt.mem_cache.kv.decl import (
    MHAGeometry,
    MLAGeometry,
    WindowLayers,
    WindowLifetime,
    kv_layer_decls,
    target_lifetimes,
    window_sub_pool_name,
)
from sglang.srt.mem_cache.kv.plan import (
    plan_kv_storage,
)
from sglang.srt.mem_cache.kv.sizing import KVSizingInputs, size_plan
from sglang.test.ci.ci_register import register_cpu_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase
from sglang.test.unified_allocator_fixtures import setup_allocator_context

register_cpu_ci(est_time=3, suite="base-a-test-cpu")
register_cuda_ci(est_time=15, stage="extra-a", runner_config="1-gpu-small")

_MHA = MHAGeometry(head_num=1, head_dim=8, v_head_dim=8, kv_cache_dtype=torch.bfloat16)
_MLA = MLAGeometry(kv_lora_rank=16, qk_rope_head_dim=8, kv_cache_dtype=torch.bfloat16)


def _decls(windows, geometry=_MHA):
    return kv_layer_decls(
        full_layer_ids=(0,),
        full_geometry=geometry,
        windows=[
            WindowLayers(layer_ids=(i + 1,), geometry=geometry, window=w)
            for i, w in enumerate(windows)
        ],
    )


def _plan(windows, geometry=_MHA):
    return plan_kv_storage(_decls(windows, geometry), page_size=4)


def _storage(windows, *, geometry=_MHA, device="cpu", lazy=True):
    return _build(
        _plan(windows, geometry), end_layer=len(windows) + 1, device=device, lazy=lazy
    )


def _build(plan, *, end_layer, device="cpu", lazy=True):
    setup_allocator_context()
    sized = size_plan(
        plan,
        KVSizingInputs(
            full_tokens=128,
            window_tokens=64,
            state_slots=0,
            max_running_requests=3,
            context_len=64,
            req_to_token_row_width=64,
            alignment=1,
        ),
    )
    ctx = UnifiedBuildContext(
        device=device,
        start_layer=0,
        end_layer=end_layer,
        enable_memory_saver=False,
        need_sort=False,
        max_num_reqs=3,
        lazy_compaction=lazy,
    )
    return build_kv_storage(plan, sized, ctx)


class TestDraftWindowFusesByLifetime(CustomTestCase):
    def test_draft_window_rides_in_the_target_window_of_its_length(self):
        """A draft window equal to any target window shares that window's
        entries; one equal to none gets a band of its own, named by its length
        as a target window of that length would be."""
        from sglang.srt.mem_cache.layout.fused_draft import (
            DraftKVGeometry,
            DraftKVProfile,
            DraftLayerSet,
            PlacementContext,
            place_fused_draft,
        )

        target_windows = (64, 16)
        decls = _decls(target_windows)
        for draft_window, host, new_band in (
            (64, "window_64", False),
            (16, "window_16", False),
            (8, "window_8", True),
        ):
            with self.subTest(draft_window=draft_window):
                placement = place_fused_draft(
                    profile=DraftKVProfile(
                        num_layers=1,
                        kinds={
                            "window": DraftLayerSet(
                                layer_ids=(0,),
                                window=draft_window,
                                geometry=DraftKVGeometry(
                                    head_num=1, head_dim=8, v_head_dim=8
                                ),
                            )
                        },
                    ),
                    num_runners=1,
                    ctx=PlacementContext(target_lifetimes=target_lifetimes(decls)),
                    store_dtype=torch.bfloat16,
                ).placement
                self.assertEqual(placement.hosts(), (host,))
                self.assertEqual(
                    host in placement.own_bands(target_lifetimes(decls)), new_band
                )
                self.assertIsInstance(placement.parts[host].lifetime, WindowLifetime)
                plan = plan_kv_storage(decls, page_size=4, fused_draft=placement)
                carriers = [
                    s.name for s in plan.sub_pools if s.spec.draft_part is not None
                ]
                self.assertEqual(carriers, [host])
                self.assertEqual(
                    len(plan.windows()), len(target_windows) + int(new_band)
                )


def _tree(*, evictable):
    return SimpleNamespace(
        full_evictable_size=lambda: evictable,
        window_evictable_size=lambda name: evictable,
        supports_mamba=lambda: False,
        supports_prefix_sharing=lambda: False,
        window_retain_size=lambda name: 16,
        window_checkpoint_interval=lambda: 0,
        window_reprefill_tail_tokens=lambda: 0,
    )


class TestEveryWindowBudget(CustomTestCase):
    """A decode preallocation is priced against every window's budget by name:
    a further window that cannot hold its running growth refuses the request."""

    def _allocator(self):
        storage = _storage((16, 8))
        return storage.allocator

    def _fits(self, allocator, held_back):
        page = allocator.page_size
        names = allocator.window_pool_names()
        budget = create_prefill_budget(allocator, _tree(evictable=0))
        budget.hold_at_least(0, held_back)
        return budget.admits(KVDemand(page, dict.fromkeys(names, page), 0))

    def _room(self, allocator, window):
        """The most tokens ``window`` can hold back beside the request."""
        page = allocator.page_size
        names = allocator.window_pool_names()
        low, high = 0, allocator.size_swa // page + 1
        while low < high:
            mid = (low + high + 1) // 2
            windows = dict.fromkeys(names, page)
            windows[window] += mid * page
            if allocator.admits(KVDemand(page, windows, 0), evictable={}):
                low = mid
            else:
                high = mid - 1
        return low * page

    def test_a_further_window_holding_back_its_growth_refuses(self):
        allocator = self._allocator()
        target = allocator.target_window_pool()
        (further,) = [n for n in allocator.window_pool_names() if n != target]
        page = allocator.page_size
        room = self._room(allocator, further)
        self.assertGreater(room, 0)
        # Holding nothing back, or all the room it has, the further window
        # admits the request ...
        self.assertTrue(self._fits(allocator, {}))
        self.assertTrue(self._fits(allocator, {further: room}))
        # ... and holding back one page more for running requests' growth
        # refuses it, though the target's window could serve.
        self.assertFalse(self._fits(allocator, {further: room + page}))


class TestSharedBytesServeEitherSide(CustomTestCase):
    """Regression: with every row cached and nothing free, a decode preallocation
    whose owner tokens need reclaimed window bytes must be admitted."""

    def test_window_entries_make_owner_room(self):
        from sglang.test.unified_allocator_fixtures import (
            UnifiedGeometry,
            build_unified_bundle,
            setup_allocator_context,
        )

        setup_allocator_context()
        allocator = build_unified_bundle(
            UnifiedGeometry(
                chain="swa",
                full_layer_ids=(0,),
                swa_layer_ids=(1,),
                page_size=4,
                full_tokens=256,
                swa_tokens=256,
                context_len=256,
            )
        ).token_to_kv_pool_allocator
        (window,) = allocator.window_pool_names()
        held = 0
        while allocator.alloc(4) is not None:
            held += 4
        owner = allocator.full_attn_allocator.sub_pool_name
        # Every row is a cached entry the prefix cache could evict.
        evictable = {owner: held, window: held}
        # More owner tokens than evicting the owner's own entries frees.
        demand = KVDemand(held + held // 2, {window: 4}, 0)
        self.assertTrue(allocator.admits(demand, evictable=evictable))
        self.assertTrue(
            create_prefill_budget(allocator, _tree(evictable=held)).admits(demand)
        )


class TestRunnerAddressesEveryWindow(CustomTestCase):
    def _runner(self, storage, req_to_token):
        from sglang.srt.mem_cache.kv.alloc.runner_ids import RunnerIds

        allocator = storage.allocator
        return RunnerIds(
            req_to_token=req_to_token,
            token_to_kv_pool_allocator=allocator,
            token_to_kv_pool=allocator.get_kvcache(),
            page_size=4,
            device="cpu",
        )

    def test_each_window_writes_and_reads_its_own_rows(self):
        """A runner over several window sub-pools names each one's write ids
        and page table through that sub-pool's own pages."""
        from test_runner_ids import _FakeForwardBatch

        for windows in ((64, 16), (64, 16, 8)):
            with self.subTest(windows=windows):
                storage = _storage(windows)
                allocator = storage.allocator
                names = sorted(window_sub_pool_name(w) for w in windows)
                held = allocator.alloc(8)
                virt = allocator.alloc(8)
                req_to_token = torch.zeros((3, 64), dtype=torch.int32)
                req_to_token[0, :16] = torch.cat([held, virt]).to(torch.int32)
                runner = self._runner(storage, req_to_token)
                self.assertEqual(runner.window_sub_pools, tuple(names))
                batch = _FakeForwardBatch(
                    req_pool_indices=torch.tensor([0]),
                    seq_lens=torch.tensor([16]),
                    seq_lens_cpu=torch.tensor([16]),
                    out_cache_loc=virt,
                )
                plan = runner.own_plan(batch)
                rows = set()
                for name in names:
                    band = allocator.window_allocators[name]
                    pages = band.ids.virtual_to_physical
                    want = pages[virt // 4] * 4 + virt % 4
                    got = plan.write_ids(runner, kind=name)
                    self.assertTrue(torch.equal(got, want), name)
                    table = plan.read_table(kind=name, reader=runner)
                    page_ids = table.ids[table.row_ids[0], :4]
                    want_pages = pages[req_to_token[0, :16:4].long() // 4]
                    self.assertTrue(torch.equal(page_ids.long(), want_pages), name)
                    rows.add((name, tuple(want.tolist())))
                self.assertEqual(len(rows), len(names))


class TestSeveralWindowsAllocate(CustomTestCase):
    def _check(self, device, seed, count):
        rng = random.Random(seed)
        realized = 0
        cases = (((64, 16), _MHA), ((64, 16), _MLA), ((64, 16, 8), _MHA))
        while realized < count:
            windows, geometry = cases[realized % len(cases)]
            storage = _storage(windows, geometry=geometry, device=device)
            allocator = storage.allocator
            self.assertEqual(
                set(allocator.window_allocators),
                {window_sub_pool_name(w) for w in windows},
            )
            raw = allocator.arena.raw
            raw.copy_(torch.randint(0, 256, raw.shape, dtype=torch.uint8))
            held = [allocator.alloc(rng.randint(1, 8) * 4) for _ in range(4)]
            for ids in held:
                if ids is not None and rng.random() < 0.4:
                    allocator.free(ids)
            snapshot = allocator.pricing_snapshot()
            demands = {b.name: rng.choice((0, 1, 2, 4)) for b in snapshot.bands}
            if not feasible(snapshot, demands):
                continue
            before = _live_bytes(allocator)
            taken = allocator.realize(first_plan(snapshot, demands))
            realized += 1
            after = _live_bytes(allocator)
            self.assertEqual(before.keys(), after.keys())
            for key, payload in before.items():
                self.assertTrue(torch.equal(payload, after[key]), key)
            for name, pages in demands.items():
                self.assertEqual(0 if name not in taken else taken[name].numel(), pages)
            ranges = _page_bytes(allocator, taken)
            for (_, end, a), (start, _, b) in zip(ranges, ranges[1:]):
                self.assertLessEqual(end, start, (a, b))

    def test_several_windows_build_and_realize_on_cpu(self):
        self._check("cpu", seed=3, count=60)


class TestTwoTargetWindowsRetire(CustomTestCase):
    def test_decode_retires_each_window_by_its_length(self):
        from sglang.srt.environ import envs
        from sglang.srt.managers.req import ReqKvInfo
        from sglang.srt.managers.schedule_batch import ScheduleBatch
        from sglang.srt.mem_cache.base_prefix_cache import (
            EvictParams,
            InsertParams,
            MatchPrefixParams,
        )
        from sglang.srt.mem_cache.cache_init_params import CacheInitParams
        from sglang.srt.mem_cache.radix_cache import RadixKey
        from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
        from sglang.srt.model_executor.forward_mode import ForwardMode

        long_window, short_window = 16, 8
        with (
            envs.SGLANG_OPT_RELEASE_PREFILL_SWA.override(True),
            envs.SGLANG_SWA_EVICTION_INTERVAL.override(1),
        ):
            storage = _storage((long_window, short_window))
            a = storage.allocator
            cache = UnifiedRadixCache(
                CacheInitParams(
                    disable=False,
                    req_to_token_pool=storage.requests,
                    token_to_kv_pool_allocator=a,
                    page_size=4,
                    sliding_window_size=long_window,
                    tree_slots=storage.tree_slots(),
                    tree_core_backend="python",
                )
            )
            prefix = a.alloc(16)
            self.assertIsNotNone(prefix)
            key = RadixKey(array("q", range(16)))
            cache.insert(InsertParams(key=key, value=prefix.clone()))
            node_id = cache.match_prefix(MatchPrefixParams(key=key)).last_device_node
            lock = cache.lock(node_id)
            req = SimpleNamespace(
                session=None,
                lock=lock,
                seqlen=17,
                decode_batch_idx=0,
                kv=ReqKvInfo(req_pool_idx=1, cache_protected_len=16),
            )
            storage.requests.req_to_token[1, :16] = prefix
            batch = ScheduleBatch(
                reqs=[req],
                tree_cache=cache,
                req_to_token_pool=storage.requests,
                token_to_kv_pool_allocator=a,
                forward_mode=ForwardMode.DECODE,
            )
            node = cache.tree_core.node_by_id(node_id)
            for frontier in range(20, 49, 4):
                ids = a.alloc(4)
                self.assertIsNotNone(ids, frontier)
                storage.requests.req_to_token[1, frontier - 4 : frontier] = ids
                req.seqlen = frontier + 1
                req.decode_batch_idx = frontier - 16
                batch.maybe_evict_swa()
                long, short = cache.window_slots()
                cache.evict(
                    EvictParams(window_num_tokens={"window_16": 80, "window_8": 80})
                )
                for ct, window in (
                    (long, long_window),
                    (short, short_window),
                ):
                    self.assertEqual(
                        node.component_data[ct].lock_ref,
                        int(req.decode_batch_idx < window),
                        (frontier, ct),
                    )
            for name, window in (
                ("window_16", long_window),
                ("window_8", short_window),
            ):
                self.assertEqual(a.window_allocators[name].allocated_count(), window)
            cache.free_kv_row(req.kv, [(16, 48)])
            cache.unlock(lock)
            cache.evict(
                EvictParams(
                    num_tokens=80,
                    window_num_tokens={"window_16": 80, "window_8": 80},
                )
            )
            self.assertEqual(storage.accounting_violations(), [])
            self.assertTrue(all(b.allocated_count() == 0 for b in a.members))


class TestThreeWindowTree(CustomTestCase):
    """A prefix tree keeps one slot per window sub-pool: each window's values,
    locks and evictions are its own."""

    def _cache(self):
        from sglang.srt.mem_cache.cache_init_params import CacheInitParams
        from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

        storage = _storage((16, 8, 4))
        cache = UnifiedRadixCache(
            CacheInitParams(
                disable=False,
                req_to_token_pool=storage.requests,
                token_to_kv_pool_allocator=storage.allocator,
                page_size=4,
                sliding_window_size=16,
                tree_slots=storage.tree_slots(),
                tree_core_backend="python",
            )
        )
        return storage, cache

    def test_each_window_slot_matches_locks_and_evicts_alone(self):
        from sglang.srt.mem_cache.base_prefix_cache import (
            EvictParams,
            InsertParams,
            MatchPrefixParams,
        )
        from sglang.srt.mem_cache.radix_cache import RadixKey

        storage, cache = self._cache()
        a = storage.allocator
        swa, swa_8, swa_4 = cache.window_slots()
        # No window plays a role: each slot goes by its own name.
        self.assertEqual(
            [ct.name for ct in (swa, swa_8, swa_4)],
            ["WINDOW_16", "WINDOW_8", "WINDOW_4"],
        )
        self.assertEqual(
            [
                (name, cache.window_slot_of(name), window)
                for name, window in cache.window_sub_pools()
            ],
            [("window_16", swa, 16), ("window_8", swa_8, 8), ("window_4", swa_4, 4)],
        )
        self.assertEqual(
            [
                cache.window_retain_size(n)
                for n in ("window_16", "window_8", "window_4")
            ],
            [16, 8, 4],
        )

        key = RadixKey(array("q", range(16)))
        cache.insert(InsertParams(key=key, value=a.alloc(16).clone()))
        match = cache.match_prefix(MatchPrefixParams(key=key))
        self.assertEqual(match.device_prefix_len, 16)
        node = cache.tree_core.node_by_id(match.last_device_node)
        for ct in (swa, swa_8, swa_4):
            self.assertEqual(
                cache.window_evictable_size(cache.window_sub_pool_of_slot(ct)), 16
            )
            self.assertIsNotNone(node.component_data[ct].value)

        # A lock holds each window slot's own trailing window of the prefix.
        lock = cache.lock(match.last_device_node)
        for ct in (swa, swa_8, swa_4):
            self.assertEqual(node.component_data[ct].lock_ref, 1)
        self.assertEqual(
            [
                cache.window_evictable_size(n)
                for n in ("window_16", "window_8", "window_4")
            ],
            [0, 8, 12],
        )
        # Each further window evicts what lies before its own window, alone.
        result = cache.evict(
            EvictParams(window_num_tokens={"window_8": 16, "window_4": 16})
        )
        self.assertEqual(
            result.window_num_tokens_evicted,
            {"window_16": 0, "window_8": 8, "window_4": 12},
        )
        self.assertEqual(result.num_tokens_evicted, 0)
        self.assertEqual(
            {b.sub_pool_name: b.allocated_count() for b in a.bands},
            {"full": 16, "window_16": 16, "window_8": 8, "window_4": 4},
        )
        # Every window still holds its trailing tokens: the prefix matches whole.
        self.assertEqual(
            cache.match_prefix(MatchPrefixParams(key=key)).device_prefix_len, 16
        )
        cache.unlock(lock)

        cache.evict(
            EvictParams(
                num_tokens=64,
                window_num_tokens={"window_16": 64, "window_8": 64, "window_4": 64},
            )
        )
        self.assertTrue(all(b.allocated_count() == 0 for b in a.members))
        self.assertEqual(storage.accounting_violations(), [])

    def test_every_window_releases_its_prefix_lock_alike(self):
        """Each window releases a request's prefix lock once the request has
        decoded past it, the first window like the others; the token lock
        stays until the request's final unlock."""
        from types import SimpleNamespace

        from sglang.srt.managers.req import ReqKvInfo
        from sglang.srt.mem_cache.base_prefix_cache import (
            InsertParams,
            MatchPrefixParams,
        )
        from sglang.srt.mem_cache.radix_cache import RadixKey
        from sglang.srt.mem_cache.unified_cache.component_type import ComponentType

        storage, cache = self._cache()
        a = storage.allocator
        w16, w8, w4 = cache.window_slots()
        key = RadixKey(array("q", range(16)))
        cache.insert(InsertParams(key=key, value=a.alloc(16).clone()))
        match = cache.match_prefix(MatchPrefixParams(key=key))
        node = cache.tree_core.node_by_id(match.last_device_node)
        lock = cache.lock(match.last_device_node)
        req = SimpleNamespace(
            session=None,
            lock=lock,
            decode_batch_idx=10,
            kv=ReqKvInfo(req_pool_idx=1, cache_protected_len=16),
        )

        def held():
            return [node.component_data[ct].lock_ref for ct in (w16, w8, w4)]

        # Past the 8- and 4-token windows only: those two let go.
        cache.release_swa_prefix_lock(req)
        self.assertEqual(held(), [1, 0, 0])
        # Past the first window too: it lets go the same way.
        req.decode_batch_idx = 16
        cache.release_swa_prefix_lock(req)
        self.assertEqual(held(), [0, 0, 0])
        self.assertFalse(lock.swa_released)
        self.assertTrue({w16, w8, w4} <= set(lock.receipt.skipped_lock_components))
        full = node.component_data[ComponentType.FULL]
        self.assertEqual(full.lock_ref, 1)
        # Released once: a later call changes nothing.
        cache.release_swa_prefix_lock(req)
        self.assertEqual(held(), [0, 0, 0])
        cache.unlock(lock)
        self.assertEqual(full.lock_ref, 0)
        cache.sanity_check()

    def test_first_window_is_one_window_among_others(self):
        """The tree's first window is read, evicted and reclaimed through the
        same per-slot interface as every further window."""
        from sglang.srt.mem_cache.base_prefix_cache import (
            EvictParams,
            InsertParams,
            MatchPrefixParams,
        )
        from sglang.srt.mem_cache.kv.alloc.demand import KVDemand
        from sglang.srt.mem_cache.radix_cache import RadixKey

        lengths = {"window_16": 16, "window_8": 8, "window_4": 4}
        for victim in range(3):
            with self.subTest(victim=victim):
                storage, cache = self._cache()
                a = storage.allocator
                slots = cache.window_slots()
                names = [name for name, _ in cache.window_sub_pools()]
                evictable = evictable_by_sub_pool(cache)
                for name, slot in zip(names, slots):
                    self.assertEqual(cache.window_slot_of(name), slot)
                    self.assertEqual(evictable[name], cache.window_evictable_size(name))
                key = RadixKey(array("q", range(32)))
                cache.insert(InsertParams(key=key, value=a.alloc(32).clone()))
                match = cache.match_prefix(MatchPrefixParams(key=key))
                lock = cache.lock(match.last_device_node)
                # A lock holds each window's own trailing window: the rest of
                # the prefix is each window's evictable history.
                self.assertEqual(
                    [cache.window_evictable_size(name) for name in names],
                    [32 - lengths[name] for name in names],
                )
                for ct, name in zip(slots, names):
                    self.assertEqual(
                        cache.window_available_size(name),
                        a.estimated_units_available(name),
                    )
                ct, name = slots[victim], names[victim]
                before = {
                    c: cache.window_evictable_size(n) for c, n in zip(slots, names)
                }
                result = cache.evict(EvictParams(window_num_tokens={name: 64}))
                self.assertEqual(result.num_tokens_evicted, 0)
                # The victim's whole history goes; another window's entries
                # on the same nodes go with it (up to that window's own
                # history), whichever window is the victim.
                self.assertEqual(
                    result.window_num_tokens_evicted,
                    {
                        cache.window_sub_pool_of_slot(c): min(before[c], before[ct])
                        for c in slots
                    },
                )
                self.assertEqual(cache.window_evictable_size(name), 0)
                cache.unlock(lock)
                # A demand on this window alone is reclaimed for it alone.
                held = {b.sub_pool_name: b.allocated_count() for b in a.bands}
                # More than the estimate, an upper bound: only a reclaim fits it.
                pages = -(-a.estimated_units_available(name) // 4) + 1
                cache.evict_for_alloc(KVDemand(window_tokens={name: pages * 4}))
                self.assertTrue(a.units_fit({name: pages}))
                after = {b.sub_pool_name: b.allocated_count() for b in a.bands}
                self.assertLess(after[name], held[name])
                self.assertEqual(storage.accounting_violations(), [])

    def test_reclaim_evicts_a_further_window_for_its_own_demand(self):
        from sglang.srt.mem_cache.base_prefix_cache import InsertParams
        from sglang.srt.mem_cache.radix_cache import RadixKey

        storage, cache = self._cache()
        a = storage.allocator
        # Fill the pool with cached prefixes.
        start = 1000
        while (ids := a.alloc(16)) is not None:
            key = RadixKey(array("q", range(start, start + 16)))
            cache.insert(InsertParams(key=key, value=ids.clone()))
            start += 16
        evictable = evictable_by_sub_pool(cache)
        pages = next(
            (
                n
                for n in range(1, 64)
                if not a.units_fit({"window_4": n})
                and a.admits(cache._units_demand({"window_4": n}), evictable=evictable)
            ),
            None,
        )
        self.assertIsNotNone(pages)
        full_before = cache.full_evictable_size()
        own_before = cache.window_evictable_size("window_4")
        self.assertTrue(cache.reclaim({"window_4": pages}))
        # The window's own entries go first and suffice: no token entry goes.
        self.assertLess(cache.window_evictable_size("window_4"), own_before)
        self.assertEqual(cache.full_evictable_size(), full_before)
        self.assertEqual(storage.accounting_violations(), [])


class TestWindowCapacityThroughWrappers(CustomTestCase):
    """REGRESSION: a wrapper backend's window capacity is that of the children it
    names; a refusal names the child and the wrapper it sits behind."""

    class _Leaf:
        def __init__(self, cap):
            self.max_window_sub_pools = cap

        def window_capacity_children(self):
            return []

    class _Hybrid(_Leaf):
        def __init__(self, prefill, decode):
            super().__init__(1)
            self.prefill_backend, self.decode_backend = prefill, decode

        def window_capacity_children(self):
            return [self.prefill_backend, self.decode_backend]

    class _Tbo(_Leaf):
        def __init__(self, primary, children):
            super().__init__(1)
            self.primary, self.children = primary, children

        def window_capacity_children(self):
            return [self.primary, *self.children]

    class _HybridLinear(_Leaf):
        def __init__(self, full, linear):
            super().__init__(1)
            self.full_attn_backend, self.linear_attn_backend = full, linear

        def window_capacity_children(self):
            return [self.full_attn_backend]

    def test_a_leaf_naming_its_kernels_like_a_wrapper_is_a_leaf(self):
        """REGRESSION: a leaf with a wrapper's attribute names (`prefill_backend =
        "fa2"`) is still a leaf; only the children a backend names count."""
        from sglang.srt.mem_cache.kv.alloc.runner_ids import check_window_capacity

        leaf = self._Leaf(1)
        leaf.prefill_backend, leaf.decode_backend = "fa2", "fa2"
        check_window_capacity(("window_4096",), leaf)
        with self.assertRaisesRegex(NotImplementedError, r"but _Leaf reads at most 1"):
            check_window_capacity(("window_4096", "window_128"), leaf)

    def test_a_wrapped_leaf_of_one_window_refuses_by_name(self):
        from sglang.srt.mem_cache.kv.alloc.runner_ids import check_window_capacity

        wrapper = self._Hybrid(self._Leaf(8), self._Leaf(1))
        with self.assertRaisesRegex(
            NotImplementedError, r"_Leaf \(behind _Hybrid\) reads at most 1"
        ):
            check_window_capacity(("window_4096", "window_128"), wrapper)


class TestTritonWindowLengths(CustomTestCase):
    """REGRESSION: Triton window rails take the windows the runner's sub-pools
    state, whatever the model's sliding window (even unset); a sub-pool stating
    none is refused."""

    def _lengths(self, declared, model_window):
        from types import SimpleNamespace

        from sglang.srt.layers.attention.triton_backend import TritonAttnBackend

        backend = SimpleNamespace(
            sliding_window_size=model_window,
            runner_ids=SimpleNamespace(
                window_sub_pools=tuple(declared), window_storage="full"
            ),
        )
        router = SimpleNamespace(
            sub_pool=lambda name: SimpleNamespace(window=declared.get(name))
        )
        runner = SimpleNamespace(token_to_kv_pool=SimpleNamespace(layer_router=router))
        return TritonAttnBackend._window_lengths(backend, runner)

    def test_an_unstated_window_is_refused(self):
        for model_window in (None, 32):
            with self.subTest(model_window=model_window):
                with self.assertRaisesRegex(ValueError, "state no window"):
                    self._lengths({"window_8": 8, "window_x": None}, model_window)


class TestMultiWindowMambaCascadeEvict(CustomTestCase):
    """REGRESSION: evicting an early-released shorter window while a wider
    peer window still pins the node (and defers releasing Mamba's lock) must
    spare locked Mamba instead of tripping the strand assertion."""

    def _cache(self):
        from sglang.srt.mem_cache.cache_init_params import CacheInitParams
        from sglang.srt.mem_cache.kv.decl import StateGeometry
        from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

        setup_allocator_context()
        decls = kv_layer_decls(
            full_layer_ids=(0,),
            full_geometry=_MHA,
            windows=[
                WindowLayers(layer_ids=(1,), geometry=_MHA, window=16),
                WindowLayers(layer_ids=(2,), geometry=_MHA, window=8),
            ],
            state_layer_ids=(3,),
            state_geometry=StateGeometry(
                conv_state_shapes=((3, 8),),
                conv_dtype=torch.bfloat16,
                temporal_state_shape=(1, 4, 8),
                temporal_dtype=torch.float32,
            ),
            checkpoint_interval=8,
        )
        plan = plan_kv_storage(decls, page_size=1)
        sized = size_plan(
            plan,
            KVSizingInputs(
                full_tokens=128,
                window_tokens=64,
                state_slots=16,
                max_running_requests=3,
                context_len=64,
                req_to_token_row_width=64,
                alignment=1,
            ),
        )
        storage = build_kv_storage(
            plan,
            sized,
            UnifiedBuildContext(
                device="cpu",
                start_layer=0,
                end_layer=4,
                enable_memory_saver=False,
                need_sort=False,
                max_num_reqs=3,
                lazy_compaction=True,
                state_cache_params=SimpleNamespace(layers=(3,)),
            ),
        )
        cache = UnifiedRadixCache(
            CacheInitParams(
                disable=False,
                req_to_token_pool=storage.requests,
                token_to_kv_pool_allocator=storage.allocator,
                page_size=1,
                sliding_window_size=16,
                tree_slots=storage.tree_slots(),
                tree_core_backend="python",
            )
        )
        return storage, cache

    def test_early_window_evict_spares_mamba_while_wider_window_pinned(self):
        from sglang.srt.managers.req import ReqKvInfo
        from sglang.srt.mem_cache.base_prefix_cache import (
            EvictParams,
            InsertParams,
            MatchPrefixParams,
        )
        from sglang.srt.mem_cache.radix_cache import RadixKey

        storage, cache = self._cache()
        a = storage.allocator
        key = RadixKey(array("q", range(16)))
        cache.insert(
            InsertParams(
                key=key,
                value=a.alloc(16).clone(),
                mamba_value=a.alloc_state_slots(1),
            )
        )
        node_id = cache.match_prefix(MatchPrefixParams(key=key)).last_device_node
        lock = cache.lock(node_id)

        # Decode past window_8 while window_16 (and therefore Mamba) remain pinned.
        req = SimpleNamespace(
            session=None,
            lock=lock,
            decode_batch_idx=8,
            kv=ReqKvInfo(req_pool_idx=1, cache_protected_len=16),
        )
        cache.release_swa_prefix_lock(req)
        cache.sanity_check()

        # Evicting window_8 must succeed and spare locked Mamba + window_16.
        ev1 = cache.evict(EvictParams(window_num_tokens={"window_8": 16}))
        self.assertEqual(ev1.window_num_tokens_evicted.get("window_8"), 16)
        self.assertEqual(ev1.window_num_tokens_evicted.get("window_16", 0), 0)
        self.assertEqual(cache.mamba_protected_size(), 1)
        cache.sanity_check()

        # Once window_16 also retires, dec_locks_below_windows unlocks Mamba;
        # evicting window_16 then cascades to Mamba cleanly with zero leaks.
        req.decode_batch_idx = 16
        cache.release_swa_prefix_lock(req)
        self.assertEqual(cache.mamba_protected_size(), 0)
        self.assertEqual(cache.mamba_evictable_size(), 1)
        ev2 = cache.evict(EvictParams(window_num_tokens={"window_16": 16}))
        self.assertEqual(ev2.window_num_tokens_evicted.get("window_16"), 16)
        self.assertEqual(cache.mamba_evictable_size(), 0)
        cache.sanity_check()

        cache.unlock(lock)
        cache.sanity_check()
        self.assertEqual(storage.accounting_violations(), [])

    def test_genuine_mamba_strand_without_peer_window_lock_still_asserts(self):
        from sglang.srt.mem_cache.base_prefix_cache import (
            InsertParams,
            MatchPrefixParams,
        )
        from sglang.srt.mem_cache.radix_cache import RadixKey
        from sglang.srt.mem_cache.unified_cache.components.base import (
            ComponentType,
            EvictLayer,
        )

        storage, cache = self._cache()
        a = storage.allocator
        key = RadixKey(array("q", range(16)))
        cache.insert(
            InsertParams(
                key=key,
                value=a.alloc(16).clone(),
                mamba_value=a.alloc_state_slots(1),
            )
        )
        node_id = cache.match_prefix(MatchPrefixParams(key=key)).last_device_node
        node = cache.tree_core.node_by_id(node_id)
        w8 = cache.tree_core.components_by_type[cache.window_slot_of("window_8")]
        mamba = cache.tree_core.components_by_type[ComponentType.MAMBA]

        # Simulate a real strand: Mamba locked with zero peer window locks.
        node.component_data[ComponentType.MAMBA].lock_ref = 1
        with self.assertRaises(AssertionError):
            cache.tree_core._should_cascade_evict_component(
                node,
                w8,
                mamba,
                EvictLayer.DEVICE,
                is_leaf=False,
                peer_device_locked=False,
            )


if __name__ == "__main__":
    unittest.main()
