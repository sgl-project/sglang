"""Unit tests for --radix-eviction-policy flash_gdsf on the unified radix cache."""

from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=15, stage="base-b", runner_config="1-gpu-small")

import itertools
import random
import unittest
from types import SimpleNamespace

import torch

from sglang.srt.mem_cache.base_prefix_cache import EvictParams
from sglang.srt.mem_cache.evict_policy import FlashGDSFStrategy
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.mem_cache.unified_cache.components.base import ComponentData
from sglang.srt.mem_cache.unified_cache.flash_gdsf import FlashGDSFTracker
from sglang.srt.mem_cache.utils import get_eviction_strategy
from sglang.test.kits.unified_radix_cache.config import CacheConfig
from sglang.test.kits.unified_radix_cache.fixtures import build_fixture, match_prefix
from sglang.test.kits.unified_radix_cache.mixins import UnifiedRadixCacheFixtures
from sglang.test.test_utils import CustomTestCase


class _DummyLRU:
    def __init__(self):
        self.cache = {}
        self._score_index = None

    def add(self, node):
        self.cache[node.id] = node
        if self._score_index is not None:
            self._score_index.add(node.id)

    def remove(self, node):
        if self._score_index is not None:
            self._score_index.remove(node.id)
        del self.cache[node.id]


class _DummyNode:
    def __init__(self, nid: int, key_len: int, parent=None):
        self.id = nid
        self.key = [0] * key_len
        self.parent = parent
        self.children = {}
        self.last_access_time = float(nid)
        self.component_data = {
            ComponentType.FULL: ComponentData(),
            ComponentType.MAMBA: ComponentData(),
        }
        self._fgdsf_holds_state = False
        self._fgdsf_states_below = 0
        self._fgdsf_state_branches = 0
        self._fgdsf_mamba_hits = 0
        self._fgdsf_ever_forked = False
        self._fgdsf_stamp_l1 = 0.0
        self._fgdsf_stamp_l2 = 0.0
        self._fgdsf_host_enter_seq = 0
        self._fgdsf_depth = 0 if parent is None else parent._fgdsf_depth + key_len
        self._fgdsf_live_l1 = None
        self._fgdsf_live_l2 = None


def _reference_pick(
    tracker: FlashGDSFTracker,
    lru: _DummyLRU,
    *,
    host: bool,
    exclude: set,
):
    """Stateless full-scan oracle that recomputes depth & fallback cost from scratch."""
    ct = ComponentType.MAMBA
    root = tracker.core.root_node
    s = tracker.strategy
    candidates = [
        n
        for n in lru.cache.values()
        if (n.component_data[ct].host_lock_ref if host else n.component_data[ct].lock_ref)
        <= 0
        and n not in exclude
    ]
    if not candidates:
        return None
    frac = s.l2_nursery_frac if host else s.l1_nursery_frac
    win = int(len(candidates) * frac) if frac > 0.0 else 0
    if 0 < win < len(candidates):
        newest = sorted(
            candidates,
            key=(
                (lambda n: n._fgdsf_host_enter_seq)
                if host
                else (lambda n: n.last_access_time)
            ),
            reverse=True,
        )
        nursery = set(
            itertools.islice(
                itertools.filterfalse(tracker._is_redundant_chunk_interior, newest),
                win,
            )
        )
        outside = [n for n in candidates if n not in nursery]
        candidates = outside or candidates

    def exact_score(node):
        depth = 0
        cur = node
        while cur is not root:
            depth += len(cur.key)
            cur = cur.parent
        fallback = 0
        cur = node.parent
        d_cur = depth - len(node.key)
        while cur is not None and cur is not root:
            cd = cur.component_data[ct]
            if cd.value is not None or (host and cd.host_value is not None):
                fallback = d_cur
                break
            d_cur -= len(cur.key)
            cur = cur.parent
        cost_pages = max(1e-6, s.restore_cost(fallback, depth) / tracker._page_cost)
        alpha = s.alpha_l2 if host else s.alpha_l1
        cost = 1.0 if alpha == 0.0 else (cost_pages if alpha == 1.0 else cost_pages**alpha)
        freq = s.init_weight + node._fgdsf_mamba_hits
        if node._fgdsf_ever_forked or len(node.children) > 1:
            freq += s.fork_bonus
        freq = min(s.freq_cap, freq)
        stamp = node._fgdsf_stamp_l2 if host else node._fgdsf_stamp_l1
        return stamp + freq * cost

    best = None
    best_key = None
    for n in candidates:
        key = (exact_score(n), n.last_access_time, n.id)
        if best is None or key < best_key:
            best, best_key = n, key
    return best


class TestFlashGDSFStrategyAndIndexCPU(CustomTestCase):
    """Pure-CPU tests for config validation and incremental _ScoreIndex parity."""

    def test_factory_and_config_validation(self):
        strat = get_eviction_strategy("flash_gdsf")
        self.assertIsInstance(strat, FlashGDSFStrategy)
        self.assertAlmostEqual(strat.l2_nursery_frac, 0.12)
        self.assertAlmostEqual(strat.init_weight, 0.25)

        custom = get_eviction_strategy(
            "flash_gdsf",
            {"alpha": 0.8, "init_weight": 0.5, "fork_bonus": 1.5, "l2_nursery_frac": 0.2},
        )
        self.assertAlmostEqual(custom.alpha_l1, 0.8)
        self.assertAlmostEqual(custom.alpha_l2, 0.8)
        self.assertAlmostEqual(custom.l2_nursery_frac, 0.2)

        for bad_cfg in (
            {"alpha": -0.1},
            {"init_weight": 0.0},
            {"fork_bonus": -1.0},
            {"init_weight": 2.0, "freq_cap": 1.0},
            {"l2_nursery_frac": 1.0},
            {"l2_nursery_frac": -0.05},
            {"d": 0.0, "e": 0.0},
        ):
            with self.assertRaises(ValueError):
                FlashGDSFStrategy(**bad_cfg)

    def test_incremental_score_index_matches_full_scan_oracle(self):
        """2,500-step randomized differential test over L1 & L2 with locks,
        hits, forks, nursery window, and redundant interior checkpoints."""
        rng = random.Random(20261222)
        root = _DummyNode(0, 0, None)
        core = SimpleNamespace(
            component_types=(ComponentType.FULL, ComponentType.MAMBA),
            page_size=64,
            root_node=root,
            enable_hicache=True,
            evictable_device_leaves=set(),
            can_reclaim_unit_device_leaf=lambda _n: True,
        )
        strategy = FlashGDSFStrategy(l2_nursery_frac=0.15)
        tracker = FlashGDSFTracker(core, strategy)
        dev_lru = _DummyLRU()
        host_lru = _DummyLRU()
        tracker.bind_lrus(dev_lru, host_lru)

        nodes = [root]
        next_id = 1
        clock = 1.0

        for step in range(2500):
            op = rng.random()
            if op < 0.28 and len(nodes) < 90:
                parent = rng.choice(nodes)
                n = _DummyNode(next_id, rng.choice((64, 128, 256, 512)), parent)
                next_id += 1
                clock += 1.0
                n.last_access_time = clock
                parent.children[n.id] = n
                if len(parent.children) > 1:
                    tracker.on_node_forked(parent)
                cd = n.component_data[ComponentType.MAMBA]
                if rng.random() < 0.7:
                    cd.value = True
                    dev_lru.add(n)
                    tracker.state_changed(n)
                    tracker.on_mamba_insert(n)
                elif rng.random() < 0.8:
                    cd.host_value = True
                    host_lru.add(n)
                    tracker.state_changed(n)
                    tracker.on_mamba_host_enter(n)
                nodes.append(n)
            elif op < 0.45 and len(nodes) > 1:
                n = rng.choice(nodes[1:])
                cd = n.component_data[ComponentType.MAMBA]
                if cd.value is not None or cd.host_value is not None:
                    clock += 1.0
                    n.last_access_time = clock
                    tracker.on_mamba_hit(n)
            elif op < 0.58 and len(nodes) > 1:
                n = rng.choice(nodes[1:])
                cd = n.component_data[ComponentType.MAMBA]
                if rng.random() < 0.5:
                    cd.lock_ref = 0 if cd.lock_ref else 1
                    if cd.lock_ref == 0 and cd.value is not None:
                        tracker.on_mamba_release(n)
                else:
                    cd.host_lock_ref = 0 if cd.host_lock_ref else 1
            elif op < 0.70 and len(dev_lru.cache) > 0:
                # Demote a random device state to host-only.
                n = rng.choice(list(dev_lru.cache.values()))
                cd = n.component_data[ComponentType.MAMBA]
                if cd.lock_ref == 0:
                    dev_lru.remove(n)
                    cd.value = None
                    cd.host_value = True
                    if n.id not in host_lru.cache:
                        host_lru.add(n)
                        tracker.on_mamba_host_enter(n)
                    tracker.state_changed(n)
            elif op < 0.85:
                # L1 pick comparison
                exclude = (
                    {rng.choice(list(dev_lru.cache.values()))}
                    if dev_lru.cache and rng.random() < 0.2
                    else set()
                )
                expected = _reference_pick(tracker, dev_lru, host=False, exclude=exclude)
                actual = tracker.pick_mamba_victim(dev_lru, host=False, exclude=exclude)
                self.assertIs(actual, expected, f"L1 mismatch at step {step}")
                if actual is not None:
                    dev_lru.remove(actual)
                    cd = actual.component_data[ComponentType.MAMBA]
                    cd.value = None
                    tracker.state_changed(actual)
            else:
                # L2 pick comparison
                exclude = (
                    {rng.choice(list(host_lru.cache.values()))}
                    if host_lru.cache and rng.random() < 0.2
                    else set()
                )
                expected = _reference_pick(tracker, host_lru, host=True, exclude=exclude)
                actual = tracker.pick_mamba_victim(host_lru, host=True, exclude=exclude)
                self.assertIs(actual, expected, f"L2 mismatch at step {step}")
                if actual is not None:
                    host_lru.remove(actual)
                    cd = actual.component_data[ComponentType.MAMBA]
                    cd.host_value = None
                    tracker.state_changed(actual)

        errors = []
        tracker.check(errors.append)
        self.assertEqual(errors, [])


@unittest.skipUnless(torch.cuda.is_available(), "cache fixtures need CUDA")
class TestMambaFlashGDSFEviction(UnifiedRadixCacheFixtures, CustomTestCase):
    cfg = CacheConfig(
        page_size=1,
        components=(ComponentType.FULL, ComponentType.MAMBA),
        num_layers=2,
        full_attention_layer_ids=(0,),
        mamba_cache_size=32,
        kv_size=4096,
        max_num_reqs=32,
        max_context_len=4096,
        eviction_policy="flash_gdsf",
    )
    tree_core_backend = "python"

    def setUp(self):
        self.cache, self.allocator, self.rtp = build_fixture(
            self.cfg, tree_core_backend=self.tree_core_backend
        )

    def _insert_state(self, tokens):
        return self._insert(
            self.cache, self.allocator, self.rtp, tokens
        ).last_device_node

    def _resumes_at_end(self, tokens):
        return match_prefix(self.cache, tokens).device_prefix_len == len(tokens)

    def _evict_states(self, count):
        self.cache.evict(EvictParams(mamba_num=count))

    def test_cheap_restore_goes_before_older_expensive_state(self):
        deep_and_oldest, shallow = list(range(1000, 1400)), list(range(100))
        self._insert_state(deep_and_oldest)
        self._insert_state(shallow)
        self._insert_state(list(range(200)))

        self._evict_states(1)

        self.assertTrue(self._resumes_at_end(deep_and_oldest))
        self.assertFalse(self._resumes_at_end(shallow))
        self.cache.sanity_check()

    def test_frequent_or_forked_state_outranks_cold_unshared_state(self):
        """A hot/forked prefix retains its state over a colder unshared state of
        comparable depth."""
        hot = list(range(1000, 1120))
        cold = list(range(2000, 2150))
        self._insert_state(hot)
        self._insert_state(cold)
        # Reusing and branching off `hot` raises its GDSF frequency weight.
        match_prefix(self.cache, hot)
        match_prefix(self.cache, hot)
        self._insert_state(hot + [9001, 9002])
        self._insert_state(hot + [9003, 9004])

        # Evict the two tiny unhit branch leaves first, then cold must go before hot.
        self._evict_states(3)

        self.assertTrue(self._resumes_at_end(hot))
        self.assertFalse(self._resumes_at_end(cold))
        self.cache.sanity_check()

    def test_state_under_a_shallower_state_is_cheap_to_rebuild(self):
        parent, child = list(range(200)), list(range(300))
        lone = list(range(1000, 1150))
        self._insert_state(parent)
        self._insert_state(child)
        self._insert_state(lone)

        self._evict_states(1)

        self.assertFalse(self._resumes_at_end(child))
        self.assertTrue(self._resumes_at_end(parent))
        self.assertTrue(self._resumes_at_end(lone))
        self.cache.sanity_check()

    def test_evicting_an_ancestor_raises_descendant_rebuild_cost(self):
        parent, child = list(range(100)), list(range(200))
        lone = list(range(1000, 1150))
        self._insert_state(parent)
        self._insert_state(child)
        self._insert_state(lone)

        self._evict_states(2)

        self.assertFalse(self._resumes_at_end(parent))
        self.assertFalse(self._resumes_at_end(lone))
        self.assertTrue(self._resumes_at_end(child))
        self.cache.sanity_check()

    def test_evicting_state_reclaims_orphan_kv(self):
        """Unit eviction: evicting a leaf state immediately frees its Full KV
        so orphan KV does not occupy the KV pool."""
        kv_before = self.cache.evictable_size()
        self._insert_state(list(range(1000, 1200)))
        self._insert_state(list(range(2000, 2050)))
        self.assertEqual(self.cache.evictable_size(), kv_before + 250)

        self._evict_states(1)

        # The cheaper 50-token state and its 50 orphan KV tokens are both freed.
        self.assertEqual(self.cache.evictable_size(), kv_before + 200)
        self.cache.sanity_check()

    def test_resumed_or_released_state_restarts_at_watermark(self):
        used, unused = list(range(1000, 1120)), list(range(2000, 2150))
        for how in ("match", "release"):
            with self.subTest(how=how):
                self.setUp()
                self._insert_state(unused)
                node = self._insert_state(used)
                self._insert_state(list(range(3000, 3100)))
                self._evict_states(1)
                if how == "match":
                    match_prefix(self.cache, used)
                else:
                    lock = self.cache.inc_lock_ref(node)
                    self.cache.dec_lock_ref(node, lock.to_dec_params())

                self._evict_states(1)

                self.assertTrue(self._resumes_at_end(used))
                self.assertFalse(self._resumes_at_end(unused))
                self.cache.sanity_check()

class TestMambaFlashGDSFEvictionRustFallback(TestMambaFlashGDSFEviction):
    """Selecting the default Rust backend falls back to Python TreeCore cleanly."""

    tree_core_backend = "rust"


@unittest.skipUnless(torch.cuda.is_available(), "cache fixtures need CUDA")
class TestFlashGDSFNonMambaFallback(UnifiedRadixCacheFixtures, CustomTestCase):
    """On a non-hybrid (Full-KV only) model, flash_gdsf acts cleanly as LRU."""

    cfg = CacheConfig(
        page_size=1,
        components=(ComponentType.FULL,),
        num_layers=2,
        full_attention_layer_ids=(0, 1),
        kv_size=1024,
        max_num_reqs=16,
        max_context_len=1024,
        eviction_policy="flash_gdsf",
    )

    def test_non_mamba_tree_falls_back_cleanly_to_lru(self):
        cache, allocator, rtp = build_fixture(self.cfg, tree_core_backend="python")
        self.assertIsNone(cache.tree_core.flash_gdsf)
        self._insert(cache, allocator, rtp, list(range(100)))
        cache.evict(EvictParams(num_tokens=50))
        cache.sanity_check()


@unittest.skipUnless(torch.cuda.is_available(), "cache fixtures need CUDA")
class TestMambaFlashGDSFEdgeCases(UnifiedRadixCacheFixtures, CustomTestCase):
    """Multi-token page_size, splits, lock protection, re-caching, and CLI validation."""

    cfg = CacheConfig(
        page_size=16,
        components=(ComponentType.FULL, ComponentType.MAMBA),
        num_layers=2,
        full_attention_layer_ids=(0,),
        mamba_cache_size=32,
        kv_size=8192,
        max_num_reqs=32,
        max_context_len=8192,
        eviction_policy="flash_gdsf",
        enable_mamba_extra_buffer=True,
    )

    def setUp(self):
        self.cache, self.allocator, self.rtp = build_fixture(
            self.cfg, tree_core_backend="python"
        )

    def _insert_state(self, tokens):
        return self._insert(
            self.cache, self.allocator, self.rtp, tokens
        ).last_device_node

    def _resumes_at_end(self, tokens):
        return match_prefix(self.cache, tokens).device_prefix_len == len(tokens)

    def test_page_size_16_splits_forks_and_orphan_kv(self):
        """Edge splits and forks under page_size=16 preserve depth & state counts."""
        base = self._make_seq(1, 20)  # 320 tokens
        branch_a = base + self._make_seq(1000, 10)  # 480 tokens
        branch_b = base + self._make_seq(2000, 4)  # 384 tokens
        split_mid = base[: 8 * 16] + self._make_seq(3000, 2)  # splits `base` at 128

        self._insert_state(branch_a)
        self._insert_state(branch_b)
        self._insert_state(split_mid)
        self.cache.sanity_check()

        # Evict cheapest unshared leaf (`split_mid` suffix) and verify orphan KV freed.
        kv_before = self.cache.evictable_size()
        self.cache.evict(EvictParams(mamba_num=1))
        self.assertLess(self.cache.evictable_size(), kv_before)
        self.assertFalse(self._resumes_at_end(split_mid))
        self.assertTrue(self._resumes_at_end(branch_a))
        self.cache.sanity_check()

    def test_re_cached_state_drops_stale_cost_after_shallower_state(self):
        """A state evicted and re-cached after a shallower state appeared above it
        must use the smaller gap cost rather than its old full-depth cost."""
        upper = self._make_seq(1, 16)  # 256 tokens (16 pages)
        child = upper + self._make_seq(500, 64)  # 1280 tokens
        lone = self._make_seq(5000, 60)  # 960 tokens (60 pages, score ~ 0.25*60 = 15)
        self._insert_state(upper)
        self._insert_state(child)
        self._insert_state(lone)
        self.cache.evict(EvictParams(mamba_num=1))  # evicts `upper` (0.25*16 = 4 < 15)
        self.assertFalse(self._resumes_at_end(upper))

        # Cache a shallower state at 192 tokens, then re-cache `upper` (gap=4 pages).
        # Even with reused_prefix freq boost (2.25), 2.25*4 = 9 < 15 (whereas stale
        # full-depth cost 2.25*16 = 36 would have wrongly outranked `lone`).
        shallower = upper[: 12 * 16]
        self._insert_state(shallower)
        self._insert_state(upper)

        self.cache.evict(EvictParams(mamba_num=1))
        self.assertFalse(self._resumes_at_end(upper))
        self.assertTrue(self._resumes_at_end(lone))
        self.cache.sanity_check()

    def test_locked_state_skipped_until_release(self):
        """A locked shallow state is skipped during eviction; unlocking makes it
        evictable and restamps its L1 watermark."""
        shallow = self._make_seq(100, 4)  # 64 tokens (4 pages)
        medium = self._make_seq(200, 8)  # 128 tokens (8 pages)
        deep = self._make_seq(300, 24)  # 384 tokens (24 pages)
        n_shallow = self._insert_state(shallow)
        n_medium = self._insert_state(medium)
        self._insert_state(deep)

        lock = self.cache.inc_lock_ref(n_shallow)
        self.cache.evict(EvictParams(mamba_num=1))
        # Inspect device state directly without calling match_prefix (which would bump hits).
        self.assertIsNotNone(
            self.cache.tree_core.get_component_device_value(n_shallow, ComponentType.MAMBA)
        )
        self.assertFalse(self._resumes_at_end(medium))
        self.cache.sanity_check()

        # Releasing the lock makes `shallow` evictable again (restamped at L1=2.0 -> 3.0 < 6.0).
        self.cache.dec_lock_ref(n_shallow, lock.to_dec_params())
        self.cache.evict(EvictParams(mamba_num=1))
        self.assertFalse(self._resumes_at_end(shallow))
        self.assertTrue(self._resumes_at_end(deep))
        self.cache.sanity_check()

    def test_validation_rejects_session_cache_and_write_back(self):
        from dataclasses import replace

        from sglang.srt.arg_groups.kv_cache_hook import handle_cache_compatibility
        from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
        from sglang.srt.server_args import ServerArgs

        bad_params = replace(
            self.cache.cache_init_params, enable_session_radix_cache=True
        )
        with self.assertRaises(ValueError):
            UnifiedRadixCache(params=bad_params)

        sa = ServerArgs(
            model_path="dummy",
            radix_eviction_policy="flash_gdsf",
            enable_hierarchical_cache=True,
            hicache_write_policy="write_back",
        )
        with self.assertRaises(ValueError):
            handle_cache_compatibility(sa)


@unittest.skipUnless(torch.cuda.is_available(), "cache fixtures need CUDA")
class TestMambaFlashGDSFHiCache(UnifiedRadixCacheFixtures, CustomTestCase):
    """End-to-end L1+L2 HiCache tests: L2 Flash-GDSF scoring, L2 nursery with
    redundant interior bypass, L2 3-tier host KV eviction, and write-through
    unit reclamation preserving host backups."""

    cfg = CacheConfig(
        page_size=1,
        components=(ComponentType.FULL, ComponentType.MAMBA),
        num_layers=2,
        full_attention_layer_ids=(0,),
        mamba_cache_size=32,
        kv_size=4096,
        max_num_reqs=32,
        max_context_len=4096,
        eviction_policy="flash_gdsf",
    )

    def _insert_state(self, cache, allocator, rtp, tokens):
        return self._insert(cache, allocator, rtp, tokens).last_device_node

    def test_write_through_unit_reclamation_preserves_host_copy(self):
        """Under write-through HiCache, evicting a backed-up device state
        preserves its host state & KV so subsequent matches hit L2."""
        cache, allocator, rtp = self._build_hicache_fixture(tree_core_backend="python")
        deep = list(range(1000, 1400))
        shallow = list(range(100))
        self._insert_state(cache, allocator, rtp, deep)
        self._insert_state(cache, allocator, rtp, shallow)
        self._backup_tree(cache)

        # Evict cheapest device state (`shallow`): L1 state goes, L2 stays!
        cache.evict(EvictParams(mamba_num=1))
        res = match_prefix(cache, shallow)
        self.assertEqual(res.device_prefix_len, 0)
        self.assertEqual(res.host_hit_length, len(shallow))
        self.assertGreaterEqual(res.mamba_host_hit_length, 1)
        cache.sanity_check()

    def test_l2_host_eviction_prefers_evicting_cold_shallow_state(self):
        """On L2 host Mamba eviction, a hot or deep state outlives a cold shallow state."""
        cache, allocator, rtp = self._build_hicache_fixture(tree_core_backend="python")
        cache.tree_core.flash_gdsf.strategy.l2_nursery_frac = 0.0

        deep_old = list(range(1000, 1400))
        shallow_new = list(range(2000, 2080))
        self._insert_state(cache, allocator, rtp, deep_old)
        self._insert_state(cache, allocator, rtp, shallow_new)
        self._backup_tree(cache)

        # Evict both from L1 so both reside in L2 host_lru.
        cache.evict(EvictParams(mamba_num=2))
        cache.sanity_check()

        # Evict 1 host Mamba state: cold shallow goes before older expensive deep.
        cache.evict_host(1, ComponentType.MAMBA)
        self.assertEqual(match_prefix(cache, deep_old).host_hit_length, len(deep_old))
        self.assertEqual(match_prefix(cache, shallow_new).host_hit_length, 0)
        cache.sanity_check()

    def test_l2_nursery_protects_new_leaf_and_bypasses_redundant_interior(self):
        """L2 nursery shields newly demoted leaf states while redundant unshared
        single-child interior checkpoints bypass nursery protection."""
        cache, allocator, rtp = self._build_hicache_fixture(tree_core_backend="python")
        cache.tree_core.flash_gdsf.strategy.l2_nursery_frac = 0.4

        # Build 3 older deep leaves, plus 1 unshared interior+child chain and 1 brand-new tiny leaf.
        s1 = list(range(1000, 1300))
        s2 = list(range(2000, 2300))
        s3 = list(range(3000, 3300))
        interior = list(range(4000, 4060))
        interior_child = interior + list(range(4500, 4800))
        tiny_new = list(range(5000, 5040))

        for seq in (s1, s2, s3, interior, interior_child, tiny_new):
            self._insert_state(cache, allocator, rtp, seq)
        self._backup_tree(cache)

        # Demote all 6 to L2; ensure `tiny_new` and `interior` enter L2 last.
        cache.evict(EvictParams(mamba_num=6))
        fgdsf = cache.tree_core.flash_gdsf
        # Explicitly verify `interior` is classified as a redundant chunk interior.
        interior_node = cache.tree_core.node_by_id(
            match_prefix(cache, interior).best_match_node
        )
        # Reset hit count caused by match_prefix above so interior stays unhit.
        interior_node._fgdsf_mamba_hits = 0
        fgdsf._invalidate_scores(interior_node)
        self.assertTrue(fgdsf._is_redundant_chunk_interior(interior_node))

        # Make tiny_new and interior the 2 newest L2 entries (nursery size = int(6*0.4) = 2).
        tiny_node = cache.tree_core.node_by_id(
            match_prefix(cache, tiny_new).best_match_node
        )
        tiny_node._fgdsf_mamba_hits = 0
        fgdsf.on_mamba_host_enter(tiny_node)
        fgdsf.on_mamba_host_enter(interior_node)

        # Evict 1 host state: `tiny_new` (40 tok) is shielded by nursery, so the
        # redundant `interior` (60 tok) bypasses nursery and is evicted first!
        cache.evict_host(1, ComponentType.MAMBA)
        self.assertIsNone(interior_node.component_data[ComponentType.MAMBA].host_value)
        self.assertIsNotNone(tiny_node.component_data[ComponentType.MAMBA].host_value)
        cache.sanity_check()

    def test_l2_host_kv_three_tier_eviction_reclaims_dead_kv_first(self):
        """Host Full-KV eviction reclaims unserved dead KV (tier 0) before live
        state-backed KV (tier 2), even if the dead KV was accessed more recently."""
        cache, allocator, rtp = self._build_hicache_fixture(tree_core_backend="python")
        cache.tree_core.flash_gdsf.strategy.l2_nursery_frac = 0.0

        # Older live branch vs newer branch whose state we evict from L2.
        live_branch = list(range(1000, 1150))
        dead_parent = list(range(2000, 2100))
        dead_leaf = dead_parent + list(range(2500, 2600))
        self._insert_state(cache, allocator, rtp, live_branch)
        self._insert_state(cache, allocator, rtp, dead_parent)
        self._insert_state(cache, allocator, rtp, dead_leaf)
        self._backup_tree(cache)

        # Demote all to L2 (so all Full KV are host-only).
        cache.evict(EvictParams(num_tokens=1000))
        # Evict the host Mamba state of `dead_leaf` (gap=100 < 150) — leaving `dead_leaf`
        # as an unserved host KV leaf (tier 0) while `live_branch` is live (tier 2).
        cache.evict_host(1, ComponentType.MAMBA)
        # Touch `dead_leaf` so it is MORE recent than `live_branch`.
        live_node = cache.tree_core.node_by_id(
            match_prefix(cache, live_branch).best_match_node
        )
        # Host KV eviction of 50 tokens must reclaim `dead_leaf` (tier 0), NOT `live_branch`!
        cache.evict_host(50, ComponentType.FULL)
        self.assertIsNotNone(live_node.component_data[ComponentType.FULL].host_value)
        cache.sanity_check()


if __name__ == "__main__":
    unittest.main()
