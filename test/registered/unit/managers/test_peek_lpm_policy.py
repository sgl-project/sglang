"""Unit tests for --schedule-policy peek-lpm and peek, and the pending radix tree.

CPU-only, no model. Tests that need the optional ``peek`` package
(``pip install "sglang[peek]"``) are skipped without it.
"""

import math
import random
import unittest
from array import array
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.managers import pending_tree as pending_tree_mod
from sglang.srt.managers import schedule_policy as spm
from sglang.srt.managers.req import Req
from sglang.srt.managers.schedule_policy import CacheAwarePolicy, SchedulePolicy
from sglang.srt.mem_cache.base_prefix_cache import EvictParams, InsertParams
from sglang.srt.mem_cache.common import match_kv_cache
from sglang.srt.mem_cache.radix_cache import RadixCache, RadixKey
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.test.ci.ci_register import register_cpu_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=20, suite="base-a-test-cpu")
register_cuda_ci(est_time=40, stage="base-b", runner_config="1-gpu-small")

_HAS_PEEK = pending_tree_mod._PendingTree is not None

try:
    # The fixture kit pulls device-only kernels, so it is imported lazily
    # elsewhere; the HiCache suite needs it as a base class, so guard it here
    # and skip the suite when it (or a GPU) is unavailable.
    from sglang.test.kits.unified_radix_cache.mixins import UnifiedRadixCacheFixtures
    from sglang.test.kits.unified_radix_cache.storage import (
        UnifiedRadixCacheStorageFixtures,
    )

    _HAS_KIT = True
except Exception:  # pragma: no cover - CPU-only or missing optional deps
    UnifiedRadixCacheFixtures = UnifiedRadixCacheStorageFixtures = object
    _HAS_KIT = False

# peek's cluster order needs peek-kv>=0.4.1 (aged_lead and its led index).
_HAS_PEEK_CLUSTER = _HAS_PEEK and pending_tree_mod._peek_kv_version() >= (0, 4, 1)


# Below MM_PAD_SHIFT_VALUE (1,000,000): a larger token reads as a multimodal pad,
# gives the request a cache salt and makes the pass unwalkable (lpm vs lpm).
_TOKEN_MAX = 900_000


def _count_walks(sp):
    """Count the pending-tree walks ``sp`` runs, so a parity test can require
    that its passes actually walked rather than fell back to lpm."""
    calls = []
    real = sp.pending_tree.walk

    def walk(queue):
        calls.append(len(queue))
        return real(queue)

    sp.pending_tree.walk = walk
    return calls


def _make_req(rid, ids):
    return Req(rid, "", array("q", ids), SamplingParams())


def _policy(name, tree_cache, **kw):
    return SchedulePolicy(
        policy=name,
        tree_cache=tree_cache,
        enable_hierarchical_cache=False,
        enable_priority_scheduling=False,
        schedule_low_priority_values_first=False,
        **kw,
    )


def _req(rid, ids, entered=None, processed=0):
    r = _make_req(rid, ids)
    if entered is not None:
        r.time_stats.set_wait_queue_entry_time(entered)
    r.arrival_processed_tokens = processed
    return r


def _cache_with(*prefixes):
    tree_cache = RadixCache.create_simulated()
    for p in prefixes:
        tree_cache.insert(InsertParams(key=RadixKey(token_ids=array("q", p))))
    return tree_cache


class TestPeekLpmRegistration(CustomTestCase):
    def test_registered_as_cache_aware(self):
        self.assertEqual(CacheAwarePolicy("peek-lpm"), CacheAwarePolicy.PEEK_LPM)

    def test_missing_peek_raises_clear_error(self):
        with patch.object(pending_tree_mod, "_PendingTree", None):
            with self.assertRaises(ImportError) as ctx:
                _policy("peek-lpm", RadixCache.create_simulated())
        self.assertIn("sglang[peek]", str(ctx.exception))

    def test_disabled_cache_degrades_to_fcfs_without_peek(self):
        # With no prefix cache peek-lpm is FCFS: no pending tree, no peek-kv.
        with patch.object(pending_tree_mod, "_PendingTree", None):
            sp = _policy("peek-lpm", RadixCache.create_simulated(disable=True))
        self.assertIsNone(sp.pending_tree)


@unittest.skipUnless(_HAS_PEEK, "peek extra not installed")
class TestPendingQueueTree(CustomTestCase):
    def test_unrepresentable_request_is_matched_not_raised(self):
        # A token id outside [0, 2^32) must not raise: the request is ranked
        # as lpm does while it waits.
        t = pending_tree_mod.PendingQueueTree()
        ok = _make_req("ok", [1, 2])
        t.sync([ok, _make_req("bad", [1, -5, 3])])
        self.assertEqual(t._unwalkable, {"bad"})
        t.sync([ok])
        self.assertFalse(t._unwalkable)

    def test_insert_and_remove(self):
        t = pending_tree_mod.PendingQueueTree()
        a, b = _make_req("a", [1, 2, 3]), _make_req("b", [1, 2, 4])
        t.sync([a, b])
        self.assertEqual(t.tree.pending_demand([1, 2]), 2)
        self.assertEqual(t.tree.pending_demand([1, 2, 3]), 1)
        t.sync([b])
        self.assertEqual(len(t._held), 1)
        self.assertEqual(t.tree.pending_demand([1, 2]), 1)
        self.assertEqual(t.tree.pending_demand([1, 2, 3]), 0)

    def test_resync_is_idempotent(self):
        t = pending_tree_mod.PendingQueueTree()
        q = [_make_req("a", [1, 2, 3])]
        t.sync(q)
        t.sync(q)
        self.assertEqual(t.tree.pending_demand([1, 2, 3]), 1)

    def test_same_size_swap_removes_departed(self):
        # One leaves and one arrives in a pass: same size, but the departed
        # request must still be removed.
        t = pending_tree_mod.PendingQueueTree()
        t.sync([_make_req("a", [1, 2, 3])])
        t.sync([_make_req("b", [7, 8, 9])])
        self.assertEqual(len(t._held), 1)
        self.assertEqual(t.tree.pending_demand([1, 2, 3]), 0)
        self.assertEqual(t.tree.pending_demand([7, 8, 9]), 1)

    def test_retracted_request_is_reinserted_with_its_output(self):
        # Re-read with its output, whether or not a pass saw it leave (the
        # scheduler does not rank an empty queue).
        for seen_leaving in (True, False):
            t = pending_tree_mod.PendingQueueTree()
            r = _make_req("a", [1, 2, 3])
            t.sync([r])
            if seen_leaving:
                t.sync([])
            r.output_ids = array("q", [4, 5])
            t.sync([r])
            self.assertEqual(t.tree.tokens(t._rid_to_int["a"]), [1, 2, 3, 4, 5])
            self.assertEqual(len(t._held), 1)

    def test_shrunk_prompt_is_reinserted(self):
        """An abort shrinks a queued request's prompt in place; the tree must
        re-read it rather than keep ranking the old tokens."""
        t = pending_tree_mod.PendingQueueTree()
        r = _make_req("a", [1, 2, 3])
        t.sync([r])
        r.origin_input_ids = array("q", [0])
        t.sync([r])
        self.assertEqual(t.tree.tokens(t._rid_to_int["a"]), [0])
        self.assertEqual(t.tree.pending_demand([1, 2, 3]), 0)

    def test_out_of_scope_cache_keeps_no_tree(self):
        # A non-unified cache is out of scope: no pending tree, plain lpm.
        sp = _policy("peek-lpm", _cache_with([1, 2, 3]))
        self.assertIsNone(sp.pending_tree)
        self.assertEqual(sp.policy, CacheAwarePolicy.LPM)
        q = [_make_req("a", [1, 2, 3, 4]), _make_req("b", [9, 9])]
        self.assertEqual([r.rid for r in sp.calc_priority(q)], ["a", "b"])


@unittest.skipUnless(_HAS_PEEK, "peek extra not installed")
class TestPeekLpmMatchesLpm(CustomTestCase):
    """Out of the walk's scope (simulated caches) peek-lpm is lpm: same order."""

    def _orders(self, prefixes, reqs_ids):
        orders = []
        for name in ("lpm", "peek-lpm"):
            sp = _policy(name, _cache_with(*prefixes))
            q = [_make_req(f"r{i}", ids) for i, ids in enumerate(reqs_ids)]
            orders.append([r.rid for r in sp.calc_priority(q)])
        return orders

    def test_longest_prefix_first(self):
        lpm, peek = self._orders(
            [list(range(100)), [500, 501]],
            [[7, 7], list(range(50)) + [1], [500, 501, 502], list(range(100)) + [1]],
        )
        self.assertEqual(peek, lpm)
        self.assertEqual(lpm[0], "r3")

    def test_in_batch_dedup(self):
        # Cold requests that share a >=32-token prefix: only the first runs
        # ahead, the rest are deprioritized to the tail.
        shared = list(range(1000, 1040))
        lpm, peek = self._orders(
            [list(range(10))],
            [shared + [1], [5, 5], shared + [2], list(range(10)) + [3], shared + [3]],
        )
        self.assertEqual(peek, lpm)

    def test_random_queues(self):
        rng = random.Random(0)
        groups = [
            [rng.randrange(_TOKEN_MAX) for _ in range(rng.randrange(1, 80))]
            for _ in range(6)
        ]
        for _ in range(20):
            cached = [g[: rng.randrange(1, len(g) + 1)] for g in rng.sample(groups, 3)]
            reqs = [
                rng.choice(groups)
                + [rng.randrange(_TOKEN_MAX) for _ in range(rng.randrange(1, 5))]
                for _ in range(rng.randrange(1, 40))
            ]
            lpm, peek = self._orders(cached, reqs)
            self.assertEqual(peek, lpm)


def _node(nid, tokens, **key_kw):
    return SimpleNamespace(
        id=nid, key=RadixKey(array("q", tokens), **key_kw), children={}
    )


@unittest.skipUnless(_HAS_PEEK, "peek extra not installed")
class TestCacheMirrorObserver(CustomTestCase):
    """The mirror follows structural events and the walk reads it."""

    def _mirror(self):
        root = _node(0, [])
        return root, pending_tree_mod._CacheMirrorObserver(
            SimpleNamespace(root_node=root)
        )

    def _hits(self, obs, reqs):
        t = pending_tree_mod.PendingQueueTree()
        t.sync(reqs)
        hits = t.tree.compute_main_hits_mirror(obs.mirror)
        return [hits.get(t._rid_to_int[r.rid], 0) for r in reqs]

    def test_add_split_remove(self):
        root, obs = self._mirror()
        a = _node(1, [1, 2, 3, 4])
        obs.on_add(root, a)
        q = [_make_req("x", [1, 2, 3, 4, 5]), _make_req("y", [1, 2, 9])]
        self.assertEqual(self._hits(obs, q), [4, 2])
        # Split [1,2,3,4] into [1,2] -> [3,4] and hang [9] under [1,2].
        p = _node(2, [1, 2])
        obs.on_split(a, p, 2)
        obs.on_add(p, _node(3, [9]))
        self.assertEqual(self._hits(obs, q), [4, 3])
        obs.on_remove(a)
        self.assertEqual(self._hits(obs, q), [2, 3])
        obs.on_reset(root)
        self.assertEqual(self._hits(obs, q), [0, 0])

    def test_bootstraps_existing_tree(self):
        root = _node(0, [])
        child = _node(1, [5, 6, 7])
        root.children[5] = child
        obs = pending_tree_mod._CacheMirrorObserver(SimpleNamespace(root_node=root))
        self.assertEqual(self._hits(obs, [_make_req("x", [5, 6, 8])]), [2])

    def test_namespaced_keys_are_skipped(self):
        # Namespaced subtrees never hold an unnamespaced prefix: the mirror
        # skips them and stays intact for unnamespaced requests.
        root, obs = self._mirror()
        lora = _node(1, [1, 2, 3], extra_key="lora-a")
        obs.on_add(root, lora)
        obs.on_split(lora, _node(2, [1], extra_key="lora-a"), 1)
        obs.on_remove(lora)
        obs.on_add(root, _node(3, [1, 2]))
        self.assertIsNone(obs.broken())
        self.assertEqual(self._hits(obs, [_make_req("x", [1, 2, 3])]), [2])

    def test_unrepresentable_key_breaks_mirror(self):
        root, obs = self._mirror()
        obs.on_add(root, _node(1, [1, 2], limit=1))
        self.assertIsNotNone(obs.broken())
        # A token id outside u32 breaks the mirror instead of raising in the
        # cache, for int64 buffers and lists alike.
        for tokens in (array("q", [1, -1]), [1, 1 << 40]):
            root, obs = self._mirror()
            node = _node(1, [0])
            node.key.token_ids = tokens
            obs.on_add(root, node)
            self.assertIsNotNone(obs.broken())


@unittest.skipUnless(_HAS_PEEK, "peek extra not installed")
@unittest.skipUnless(torch.cuda.is_available(), "cache fixtures require CUDA")
class TestPendingTreeWalkMatchesMatching(CustomTestCase):
    """On the Python tree core, the walk's hits and peek-lpm's order equal
    per-request matching and lpm's order, through inserts, splits, evictions."""

    def setUp(self):
        from sglang.test.kits.unified_radix_cache.config import CacheConfig
        from sglang.test.kits.unified_radix_cache.fixtures import build_fixture
        from sglang.test.kits.unified_radix_cache.mixins import (
            UnifiedRadixCacheFixtures,
        )

        self.kit = UnifiedRadixCacheFixtures()
        self.kit.cfg = CacheConfig(page_size=1, kv_size=4096, max_context_len=1024)
        self.cache, self.allocator, self.pool = build_fixture(
            self.kit.cfg, tree_core_backend="python"
        )

    def _insert(self, tokens):
        self.kit._insert(self.cache, self.allocator, self.pool, tokens)

    def _req(self, rid, tokens):
        r = _make_req(rid, tokens)
        return r

    def test_policy_keeps_tree_in_sync_with_queue(self):
        sp = _policy("peek-lpm", self.cache)
        q = [self._req("a", [1, 2, 3, 4]), self._req("b", [9, 9])]
        sp.calc_priority(q)
        self.assertEqual(len(sp.pending_tree._held), 2)
        sp.calc_priority(q[1:])
        self.assertEqual(len(sp.pending_tree._held), 1)

    def test_namespaced_request_blocks_walk_only_while_waiting(self):
        sp = _policy("peek-lpm", self.cache)
        salted = self._req("s", [1, 2, 3])
        salted.cache_salt = "tenant-a"
        plain = self._req("p", [4, 5])
        self.assertIsNone(sp.pending_tree.resident_hits([plain, salted]))
        self.assertEqual(sp.pending_tree.resident_hits([plain]), [0])

    def test_namespaced_cache_entries_keep_the_walk(self):
        # A cache_salt / LoRA request that was cached (and split, and evicted)
        # must not turn the walk off for later unnamespaced queues.
        sp = _policy("peek-lpm", self.cache)
        shared = list(range(300, 340))
        self.kit._insert(
            self.cache, self.allocator, self.pool, shared + [1], cache_salt="t"
        )
        self.kit._insert(
            self.cache, self.allocator, self.pool, shared + [2], extra_key="lora-a"
        )
        self._insert(shared[:20])
        self.cache.evict(EvictParams(num_tokens=10))
        q = [self._req("a", shared + [9]), self._req("b", [5, 6])]
        hits = sp.pending_tree.resident_hits(q)
        self.assertIsNotNone(hits)
        self.assertIsNone(sp.pending_tree._mirror.broken())
        for r, hit in zip(q, hits):
            match_kv_cache(r, self.cache)
            self.assertEqual(hit, r.prefix_len, r.rid)

    def test_second_attach_is_refused(self):
        # A second mirror would silently replace the first, leaving it stale.
        sp = _policy("peek-lpm", self.cache)
        self.assertIsNotNone(sp.pending_tree)
        other = pending_tree_mod.PendingQueueTree()
        self.assertIsNotNone(other.attach_cache(self.cache))
        self.assertIs(self.cache.tree_core.structure_observer, sp.pending_tree._mirror)

    def test_walk_equals_matching(self):
        rng = random.Random(1)
        sp = _policy("peek-lpm", self.cache)
        self.assertIsNotNone(sp.pending_tree._mirror, "mirror was not attached")
        groups = [
            [rng.randrange(1, 30000) for _ in range(rng.randrange(8, 120))]
            for _ in range(8)
        ]
        for step in range(30):
            g = rng.choice(groups)
            self._insert(g[: rng.randrange(1, len(g) + 1)])
            if step % 7 == 6:
                self.cache.evict(EvictParams(num_tokens=rng.randrange(1, 200)))
            q = [
                self._req(
                    f"s{step}r{i}", rng.choice(groups) + [rng.randrange(1, 30000)]
                )
                for i in range(rng.randrange(1, 24))
            ]
            hits = sp.pending_tree.resident_hits(q)
            self.assertIsNotNone(hits)
            for r, hit in zip(q, hits):
                match_kv_cache(r, self.cache)
                self.assertEqual(hit, r.prefix_len, r.rid)

    def test_order_equals_lpm(self):
        rng = random.Random(2)
        peek_sp = _policy("peek-lpm", self.cache)
        lpm_sp = _policy("lpm", self.cache)
        shared = list(range(20000, 20040))
        for p in ([1] * 50, list(range(100, 160)), shared[:10]):
            self._insert(p)
        for step in range(20):
            ids = [
                rng.choice([[1] * 50, list(range(100, 160)), shared, [7]])
                + [rng.randrange(1, 30000)]
                for _ in range(rng.randrange(1, 30))
            ]
            peek_q = [self._req(f"s{step}r{i}", t) for i, t in enumerate(ids)]
            lpm_q = [self._req(f"s{step}r{i}", t) for i, t in enumerate(ids)]
            peek_order = [r.rid for r in peek_sp.calc_priority(peek_q)]
            lpm_order = [r.rid for r in lpm_sp.calc_priority(lpm_q)]
            self.assertEqual(peek_order, lpm_order)
            self.assertEqual(
                [r.num_matched_prefix_tokens for r in peek_q],
                [r.num_matched_prefix_tokens for r in lpm_q],
            )

    def test_unbounded_above_cutoff(self):
        # Above lpm's 128 cutoff (where lpm falls back to FCFS) the walk keeps
        # ranking: warm (cached) requests still sort ahead of cold ones.
        from sglang.srt.managers.schedule_policy import (
            WAITING_QUEUE_PREFIX_MATCH_MAX,
        )

        warm = list(range(100, 160))
        self._insert(warm)
        n = WAITING_QUEUE_PREFIX_MATCH_MAX + 80  # safely above the cutoff
        q = []
        for i in range(n):
            if i % 2 == 0:
                q.append(self._req(f"w{i}", warm + [50000 + i]))  # cached prefix
            else:
                q.append(self._req(f"c{i}", [40000 + i, 41000 + i]))  # cold
        sp = _policy("peek-lpm", self.cache)
        order = [r.rid for r in sp.calc_priority(q)]
        warm_ids = {r.rid for r in q if r.rid[0] == "w"}
        # Every warm request precedes every cold one: cache-aware, not FCFS.
        self.assertEqual(set(order[: len(warm_ids)]), warm_ids)
        # The walk actually ran (each warm request matched the cached prefix).
        self.assertTrue(
            all(r.num_matched_prefix_tokens == len(warm) for r in q if r.rid[0] == "w")
        )

    def test_unwalkable_pass_keeps_lpm_cutoff(self):
        # A waiting cache_salt request makes the pass lpm's, with lpm's 128
        # cutoff (FCFS above it). Once it leaves, the walk ranks again.
        from sglang.srt.managers import schedule_policy as spm

        warm = list(range(100, 160))
        self._insert(warm)
        n = spm.WAITING_QUEUE_PREFIX_MATCH_MAX + 80
        q = []
        for i in range(n):
            if i % 2 == 0:
                q.append(self._req(f"w{i}", warm + [50000 + i]))
            else:
                q.append(self._req(f"c{i}", [40000 + i, 41000 + i]))
        q[3].cache_salt = "tenant-a"

        sp = _policy("peek-lpm", self.cache)
        order = [r.rid for r in sp.calc_priority(list(q))]
        self.assertFalse(sp.pending_tree.walkable())
        # lpm's own order above 128 (FCFS, or its bounded window).
        lpm_q = []
        for r in q:
            c = self._req(r.rid, list(r.origin_input_ids))
            c.cache_salt = r.cache_salt
            lpm_q.append(c)
        self.assertEqual(
            order, [r.rid for r in _policy("lpm", self.cache).calc_priority(lpm_q)]
        )
        self.assertEqual(
            sp._determine_active_policy(q, False), spm.CacheAgnosticPolicy.FCFS
        )
        self.assertEqual(
            sp._determine_active_policy(q[:128], False), CacheAwarePolicy.PEEK_LPM
        )

        rest = q[:3] + q[4:]
        order = [r.rid for r in sp.calc_priority(list(rest))]
        self.assertTrue(sp.pending_tree.walkable())
        warm_ids = {r.rid for r in rest if r.rid[0] == "w"}
        self.assertEqual(set(order[: len(warm_ids)]), warm_ids)
        with patch.object(spm, "PEEK_LPM_PREFIX_MATCH_MAX", 128):
            self.assertEqual(
                sp._determine_active_policy(rest, True), spm.CacheAgnosticPolicy.FCFS
            )

    def test_walk_skipped_above_configured_cutoff(self):
        # With SGLANG_PEEK_LPM_PREFIX_MATCH_MAX set, a queue above it falls back
        # to FCFS and must not pay for the co-walk; below it the walk still
        # runs. The walk is output-neutral above the cutoff (its result goes
        # unread), so only a call-count spy distinguishes skip from compute.
        from sglang.srt.managers import schedule_policy as spm

        self._insert(list(range(100, 160)))
        sp = _policy("peek-lpm", self.cache)
        with patch.object(spm, "PEEK_LPM_PREFIX_MATCH_MAX", 8):
            oversized = [self._req(f"o{i}", [200 + i, 300 + i]) for i in range(20)]
            with patch.object(
                sp.pending_tree, "walk", wraps=sp.pending_tree.walk
            ) as spy:
                order = [r.rid for r in sp.calc_priority(oversized)]
            # Walkable, so the fallback is the cutoff's doing, not lpm's pass.
            self.assertTrue(sp.pending_tree.walkable())
            spy.assert_not_called()
            self.assertEqual(order, [r.rid for r in oversized])  # FCFS order

            small = [self._req(f"s{i}", [200 + i, 300 + i]) for i in range(4)]
            with patch.object(
                sp.pending_tree, "walk", wraps=sp.pending_tree.walk
            ) as spy:
                sp.calc_priority(small)
            spy.assert_called_once()  # below the cutoff: the walk runs


@unittest.skipUnless(_HAS_PEEK, "peek extra not installed")
@unittest.skipUnless(torch.cuda.is_available(), "cache fixtures require CUDA")
class TestPeekLpmRandomizedAgainstLpm(CustomTestCase):
    """Random scheduler lifecycles on one cache: after every pass peek-lpm's
    order and num_matched_prefix_tokens must equal lpm's on the same queue.

    Events: arrivals (some LoRA / cache_salt), admission (tokens cached),
    aborts, decoding and retraction (sometimes with no pass between, as when
    the queue empties), namespaced cache entries, eviction and cache flush.
    A tiny vocabulary makes prefixes collide, so nodes split constantly.
    """

    def test_random_lifecycles_match_lpm(self):
        from sglang.test.kits.unified_radix_cache.config import CacheConfig
        from sglang.test.kits.unified_radix_cache.fixtures import build_fixture
        from sglang.test.kits.unified_radix_cache.mixins import (
            UnifiedRadixCacheFixtures,
        )

        for seed in range(6):
            rng = random.Random(seed)
            # Even seeds: no namespaced request ever waits, so every pass must
            # be the walk's. Odd seeds mix them in (those passes are lpm's).
            ns_rate = 0.05 if seed % 2 else 0.0
            kit = UnifiedRadixCacheFixtures()
            kit.cfg = CacheConfig(page_size=1, kv_size=1 << 15, max_context_len=1024)
            cache, alloc, pool = build_fixture(kit.cfg, tree_core_backend="python")
            peek_sp = _policy("peek-lpm", cache)
            lpm_sp = _policy("lpm", cache)
            self.assertIsNotNone(peek_sp.pending_tree)

            def tokens(n):
                return [rng.randrange(1, 6) for _ in range(n)]

            prefixes = [tokens(rng.randrange(8, 48)) for _ in range(6)]
            queue, running, passes, walked, nid = [], [], 0, 0, 0
            for step in range(250):
                op = rng.random()
                if op < 0.30:  # arrivals
                    for _ in range(rng.randrange(1, 5)):
                        nid += 1
                        r = _make_req(
                            f"s{seed}r{nid}",
                            rng.choice(prefixes)[: rng.randrange(1, 48)]
                            + tokens(rng.randrange(1, 12)),
                        )
                        if rng.random() < ns_rate:
                            r.cache_salt = "tenant"
                        elif rng.random() < ns_rate:
                            r.extra_key = "lora-a"
                        queue.append(r)
                elif op < 0.45 and queue:  # admit the front: its tokens get cached
                    for r in queue[: rng.randrange(1, 4)]:
                        queue.remove(r)
                        kit._insert(
                            cache,
                            alloc,
                            pool,
                            list(r.origin_input_ids) + list(r.output_ids),
                            extra_key=r.extra_key,
                            cache_salt=r.cache_salt,
                        )
                        running.append(r)
                elif op < 0.52 and queue:  # abort
                    queue.remove(rng.choice(queue))
                elif op < 0.62 and running:  # decode, then maybe retract
                    r = rng.choice(running)
                    r.output_ids = array("q", list(r.output_ids) + tokens(3))
                    if rng.random() < 0.5:
                        # Retraction caches what was computed (prompt + output).
                        kit._insert(
                            cache,
                            alloc,
                            pool,
                            list(r.origin_input_ids) + list(r.output_ids),
                            extra_key=r.extra_key,
                            cache_salt=r.cache_salt,
                        )
                        running.remove(r)
                        queue.append(r)
                        if rng.random() < 0.5:
                            continue  # no pass saw it leave and return
                elif op < 0.70:  # a namespaced entry lands in the cache
                    kit._insert(
                        cache,
                        alloc,
                        pool,
                        rng.choice(prefixes) + tokens(4),
                        cache_salt=rng.choice(["tenant", None]),
                        extra_key=rng.choice(["lora-a", None]),
                    )
                elif op < 0.80:
                    cache.evict(EvictParams(num_tokens=rng.randrange(1, 64)))
                elif op < 0.82:
                    cache.reset()
                    running.clear()
                if not queue:
                    continue
                peek_q = peek_sp.calc_priority(list(queue))
                peek = [(r.rid, r.num_matched_prefix_tokens) for r in peek_q]
                passes += 1
                walked += peek_sp.pending_tree.walkable()
                lpm_q = lpm_sp.calc_priority(list(queue))
                lpm = [(r.rid, r.num_matched_prefix_tokens) for r in lpm_q]
                self.assertEqual(peek, lpm, f"seed {seed} step {step}")
                queue = peek_q
            if not ns_rate:
                self.assertEqual(walked, passes, f"seed {seed}")
            del peek_sp, lpm_sp, cache, alloc, pool
            torch.cuda.empty_cache()


@unittest.skipUnless(_HAS_PEEK, "peek extra not installed")
@unittest.skipUnless(_HAS_KIT, "cache fixture kit not importable")
@unittest.skipUnless(torch.cuda.is_available(), "cache fixtures require CUDA")
class TestPeekLpmWithHiCache(UnifiedRadixCacheFixtures, CustomTestCase):
    """A HiCache host tier (device + host, no external storage) is in scope.
    peek-lpm attaches, and its order and num_matched_prefix_tokens -- which now
    span both tiers -- stay equal to lpm's across device->host write-back and
    host/device eviction.
    """

    def setUp(self):
        from sglang.test.kits.unified_radix_cache.config import CacheConfig

        self.cfg = CacheConfig(page_size=1, kv_size=4096, max_context_len=1024)
        self.cache, self.allocator, self.pool = self._build_hicache_fixture(
            tree_core_backend="python"
        )

    def _ins(self, tokens):
        self._insert(self.cache, self.allocator, self.pool, tokens)

    def test_host_tier_is_in_scope(self):
        sp = SchedulePolicy(
            policy="peek-lpm",
            tree_cache=self.cache,
            enable_hierarchical_cache=True,
            enable_priority_scheduling=False,
            schedule_low_priority_values_first=False,
        )
        self.assertIsNotNone(sp.pending_tree)
        self.assertIs(self.cache.tree_core.structure_observer, sp.pending_tree._mirror)

    def test_storage_keeps_the_walk(self):
        # L3 storage, present at attach or attached later (e.g. via the admin
        # endpoint), is in scope: the walk keeps ranking.
        self.cache.enable_storage = True
        self.addCleanup(setattr, self.cache, "enable_storage", False)
        sp = _policy("peek-lpm", self.cache)
        self.assertIsNotNone(sp.pending_tree)
        self.assertTrue(sp.pending_tree.walkable())

    def test_probing_linker_runs_the_pass_as_lpm(self):
        # A cache linker that probes the store per match (direct L3) reaches
        # past the tree, which peek-lpm's L1 + L2 walk does not see: such passes
        # are lpm's, probes included, and the walk resumes without one. A
        # device-only cache: the server rejects a linker with HiCache.
        from sglang.test.kits.unified_radix_cache.fixtures import build_fixture

        cache, alloc, pool = build_fixture(self.cfg, tree_core_backend="python")
        shared = self._make_seq(1000, 40)
        self._insert(cache, alloc, pool, shared)
        probes = []

        def match(key, req, result):
            probes.append(req.rid)
            # As the real linker: the store's hit replaces host_hit_length,
            # counted from the device end.
            ext = 30 if req.rid in ("r0", "r3") else 0
            return result._replace(host_hit_length=ext)

        peek_sp = _policy("peek-lpm", cache)
        lpm_sp = _policy("lpm", cache)
        self.assertTrue(peek_sp.pending_tree.walkable())
        cache.linker = SimpleNamespace(load_mode="layerwise", match=match)
        self.addCleanup(setattr, cache, "linker", None)
        self.assertFalse(peek_sp.pending_tree.walkable())
        ids = [shared[:30] + self._make_seq(7000 + 100 * i, 40) for i in range(3)] + [
            self._make_seq(9000 + 100 * i, 40) for i in range(3)
        ]
        peek_q = [_make_req(f"r{i}", t) for i, t in enumerate(ids)]
        lpm_q = [_make_req(f"r{i}", t) for i, t in enumerate(ids)]
        peek_order = [r.rid for r in peek_sp.calc_priority(list(peek_q))]
        peek_probes = sorted(probes)
        del probes[:]
        lpm_order = [r.rid for r in lpm_sp.calc_priority(list(lpm_q))]
        self.assertEqual(peek_order, lpm_order)
        self.assertEqual(
            [r.num_matched_prefix_tokens for r in peek_q],
            [r.num_matched_prefix_tokens for r in lpm_q],
        )
        self.assertEqual(peek_probes, sorted(probes))
        self.assertEqual(peek_order[0], "r0")  # the linker hit counted

        # A linker in prefetch mode does not probe per match: the walk runs.
        cache.linker = SimpleNamespace(load_mode="prefetch", match=match)
        self.assertTrue(peek_sp.pending_tree.walkable())

    def test_probing_linker_at_startup_keeps_no_tree(self):
        # A deployment started with a probing linker never walks: keep no tree
        # to sync. One in prefetch mode attaches.
        from sglang.test.kits.unified_radix_cache.fixtures import build_fixture

        cache, _, _ = build_fixture(self.cfg, tree_core_backend="python")
        cache.linker = SimpleNamespace(load_mode="layer_wise", match=None)
        why = pending_tree_mod.PendingQueueTree().attach_cache(cache)
        self.assertIn("linker", why or "")
        cache.linker = SimpleNamespace(load_mode="prefetch", match=None)
        self.addCleanup(setattr, cache, "linker", None)
        self.assertIsNone(pending_tree_mod.PendingQueueTree().attach_cache(cache))

    def test_device_prefix_read_once_per_head(self):
        # Under a host tier, the in-batch check's device prefix is read with
        # one tree walk per distinct 33-token head per pass, not per request.
        groups = [self._make_seq(1000 * (g + 1), 40) for g in range(2)]
        for p in groups:
            self._ins(p)
        sp = _policy("peek-lpm", self.cache)
        calls = []
        real = sp.pending_tree._device_prefix_len

        def counting(req, head):
            calls.append(req.rid)
            return real(req, head)

        sp.pending_tree._device_prefix_len = counting
        q = [_make_req(f"r{i}", groups[i % 2] + [5000 + i]) for i in range(10)]
        sp.calc_priority(q)
        self.assertEqual(len(calls), 2)
        sp.calc_priority(q)  # a new pass reads afresh
        self.assertEqual(len(calls), 4)

    def test_order_and_matches_equal_lpm_across_host_eviction(self):
        rng = random.Random(3)
        peek_sp = _policy("peek-lpm", self.cache)
        lpm_sp = _policy("lpm", self.cache)
        self.assertIsNotNone(peek_sp.pending_tree)
        groups = [
            self._make_seq(1000 * (g + 1), rng.randrange(20, 60)) for g in range(5)
        ]
        for p in groups:
            self._ins(p)

        walks = _count_walks(peek_sp)
        saw_host_hit = False
        for step in range(25):
            # Most steps back the tree up to host first, so the eviction demotes
            # device KV to a host-only backup (the node stays in the tree and the
            # mirror); the rest evict unbacked nodes, which die (on_remove). Both
            # must keep the walk equal to matching.
            if rng.random() < 0.7:
                self._simulate_backup_tree(self.cache)
            self.cache.evict(EvictParams(num_tokens=rng.randrange(1, 120)))
            ids = [
                rng.choice(groups)[: rng.randrange(1, 60)]
                + [rng.randrange(1, _TOKEN_MAX)]
                for _ in range(rng.randrange(1, 20))
            ]
            peek_q = [_make_req(f"s{step}r{i}", t) for i, t in enumerate(ids)]
            lpm_q = [_make_req(f"s{step}r{i}", t) for i, t in enumerate(ids)]
            peek_order = [r.rid for r in peek_sp.calc_priority(peek_q)]
            lpm_order = [r.rid for r in lpm_sp.calc_priority(lpm_q)]
            self.assertEqual(peek_order, lpm_order, f"step {step}")
            self.assertEqual(
                [r.num_matched_prefix_tokens for r in peek_q],
                [r.num_matched_prefix_tokens for r in lpm_q],
                f"step {step}",
            )
            saw_host_hit = saw_host_hit or any(
                getattr(r, "host_hit_length", 0) > 0 for r in lpm_q
            )
        self.assertEqual(len(walks), 25, "a pass fell back to lpm")
        # The run must actually exercise host-resident prefixes, or it would
        # prove nothing beyond the device-only suite.
        self.assertTrue(saw_host_hit, "no host-tier hit was exercised")

    def test_host_only_prefix_dedup_equals_lpm(self):
        # lpm's in-batch check reads the device prefix alone: two requests
        # sharing a host-only prefix are both "cold", so the second is
        # deferred. The walk's hit counts the host tokens; peek-lpm must still
        # defer it.
        shared = self._make_seq(5000, 40)
        self._ins(shared)
        self._simulate_backup_tree(self.cache)
        self.cache.evict(EvictParams(num_tokens=4096))
        peek_sp = _policy("peek-lpm", self.cache)
        lpm_sp = _policy("lpm", self.cache)
        ids = [shared + [1], [9] * 50, shared + [2]]
        pq = [_make_req(f"r{i}", t) for i, t in enumerate(ids)]
        lq = [_make_req(f"r{i}", t) for i, t in enumerate(ids)]
        po = [r.rid for r in peek_sp.calc_priority(pq)]
        lo = [r.rid for r in lpm_sp.calc_priority(lq)]
        self.assertEqual([(r.prefix_len, r.host_hit_length) for r in lq][0], (0, 40))
        self.assertEqual(lo, ["r0", "r1", "r2"])
        self.assertEqual(po, lo)
        self.assertEqual(
            [r.num_matched_prefix_tokens for r in pq],
            [r.num_matched_prefix_tokens for r in lq],
        )

    def test_bootstrap_picks_up_host_only_nodes(self):
        # Populate and demote to host BEFORE peek attaches: the mirror must
        # bootstrap from the current tree with the host-only nodes included, so
        # the very first pass already equals lpm (device + host).
        shared = self._make_seq(5000, 40)
        self._ins(shared)
        self._ins(shared + self._make_seq(9000, 4))
        self._simulate_backup_tree(self.cache)
        self.cache.evict(EvictParams(num_tokens=20))  # demote the deepest to host
        peek_sp = _policy("peek-lpm", self.cache)
        lpm_sp = _policy("lpm", self.cache)
        self.assertIsNotNone(peek_sp.pending_tree)
        self.assertTrue(peek_sp.pending_tree.walkable())
        ids = [shared + [7], self._make_seq(5000, 10) + [8], [1, 2, 3]]
        peek_q = [_make_req(f"r{i}", t) for i, t in enumerate(ids)]
        lpm_q = [_make_req(f"r{i}", t) for i, t in enumerate(ids)]
        self.assertEqual(
            [r.rid for r in peek_sp.calc_priority(peek_q)],
            [r.rid for r in lpm_sp.calc_priority(lpm_q)],
        )
        self.assertEqual(
            [r.num_matched_prefix_tokens for r in peek_q],
            [r.num_matched_prefix_tokens for r in lpm_q],
        )
        # The bootstrapped prefix is host-resident, not device.
        self.assertTrue(any(getattr(r, "host_hit_length", 0) > 0 for r in lpm_q))

    def test_write_back_and_reset_equal_lpm(self):
        # A fresh write-back cache (real device->host backup on evict) with a
        # mid-queue flush: peek-lpm must equal lpm on every pass.
        from sglang.test.kits.unified_radix_cache.fixtures import build_fixture

        cache, alloc, pool = build_fixture(self.cfg, tree_core_backend="python")
        self._init_hicache(cache, write_policy="write_back")
        rng = random.Random(7)
        peek_sp = _policy("peek-lpm", cache)
        lpm_sp = _policy("lpm", cache)
        self.assertIsNotNone(peek_sp.pending_tree)
        groups = [
            self._make_seq(2000 * (g + 1), rng.randrange(16, 40)) for g in range(4)
        ]
        for p in groups:
            self._insert(cache, alloc, pool, p)
        walks = _count_walks(peek_sp)
        saw_host = False
        for step in range(60):
            op = rng.random()
            if op < 0.5:  # real write-back backup + demote to host
                cache.evict(EvictParams(num_tokens=rng.randrange(1, 80)))
            elif op < 0.6:  # flush mid-queue
                cache.reset()
            else:
                self._insert(cache, alloc, pool, rng.choice(groups))
            ids = [
                rng.choice(groups)[: rng.randrange(1, 40)]
                + [rng.randrange(1, _TOKEN_MAX)]
                for _ in range(rng.randrange(1, 12))
            ]
            peek_q = [_make_req(f"w{step}_{i}", t) for i, t in enumerate(ids)]
            lpm_q = [_make_req(f"w{step}_{i}", t) for i, t in enumerate(ids)]
            self.assertEqual(
                [r.rid for r in peek_sp.calc_priority(peek_q)],
                [r.rid for r in lpm_sp.calc_priority(lpm_q)],
                f"step {step}",
            )
            self.assertEqual(
                [r.num_matched_prefix_tokens for r in peek_q],
                [r.num_matched_prefix_tokens for r in lpm_q],
                f"step {step}",
            )
            saw_host = saw_host or any(
                getattr(r, "host_hit_length", 0) > 0 for r in lpm_q
            )
        self.assertTrue(saw_host, "write-back host tier never exercised")
        self.assertEqual(len(walks), 60, "a pass fell back to lpm")

    def test_peek_ranks_host_resident_prefix(self):
        # The full `peek` policy (cluster order) on a HiCache cache: the walk
        # engages and feeds it device+host hits, so a prefix demoted to host is
        # still seen as cached -- num_matched matches what lpm's match returns.
        if not _HAS_PEEK_CLUSTER:
            self.skipTest("peek requires peek-kv>=0.4.1")
        g = self._make_seq(5000, 40)
        self._ins(g)
        self._ins(g + self._make_seq(9000, 4))
        self._simulate_backup_tree(self.cache)
        self.cache.evict(EvictParams(num_tokens=20))  # demote the prefix to host
        sp = SchedulePolicy(
            policy="peek",
            tree_cache=self.cache,
            enable_hierarchical_cache=True,
            enable_priority_scheduling=False,
            schedule_low_priority_values_first=False,
        )
        self.assertIsNotNone(sp.pending_tree)
        self.assertTrue(sp.pending_tree.walkable())
        warm = [_make_req(f"w{i}", g + [7000 + i]) for i in range(3)]
        q = warm + [_make_req("cold", [1, 2, 3])]
        order = [r.rid for r in sp.calc_priority(list(q))]
        self.assertEqual(sorted(order), sorted(r.rid for r in q))  # a permutation
        # The shared prefix is host-resident, and peek credited device+host.
        ref = _make_req("ref", g + [1])
        match_kv_cache(ref, self.cache)
        self.assertGreater(ref.host_hit_length, 0, "prefix should be host-resident")
        for w in warm:
            self.assertEqual(
                w.num_matched_prefix_tokens, ref.num_matched_prefix_tokens, w.rid
            )

    def test_peek_with_probing_linker_runs_as_lpm(self):
        # peek's walk is L1 + L2 too: a cache linker that probes per match
        # makes the pass lpm's, so an L3-only prefix shared by two requests is
        # admitted once and the second is deferred (the linker loads into
        # request-private slots, so admitting both would load it twice).
        if not _HAS_PEEK_CLUSTER:
            self.skipTest("peek requires peek-kv>=0.4.1")
        from sglang.test.kits.unified_radix_cache.fixtures import build_fixture

        cache, _, _ = build_fixture(self.cfg, tree_core_backend="python")

        def match(key, req, result):
            ext = 50 if req.rid.startswith("l3") else 0
            return result._replace(host_hit_length=ext)

        peek_sp = _policy("peek", cache)
        cache.linker = SimpleNamespace(load_mode="layerwise", match=match)
        self.addCleanup(setattr, cache, "linker", None)
        self.assertFalse(peek_sp.pending_tree.walkable())
        cold = [self._make_seq(3000 + 100 * i, 60) for i in range(3)]
        l3 = [self._make_seq(8000, 60) + [i] for i in range(2)]
        names = ["c0", "c1", "c2", "l30", "l31"]
        order = [
            r.rid
            for r in peek_sp.calc_priority(
                [_make_req(n, t) for n, t in zip(names, cold + l3)]
            )
        ]
        self.assertEqual(order, ["l30", "c0", "c1", "c2", "l31"])


class TestPeekRegistration(CustomTestCase):
    def test_registered_as_cache_aware(self):
        self.assertEqual(CacheAwarePolicy("peek"), CacheAwarePolicy.PEEK)

    def test_missing_peek_raises_clear_error(self):
        with patch.object(pending_tree_mod, "_PendingTree", None):
            with self.assertRaises(ImportError) as ctx:
                _policy("peek", RadixCache.create_simulated())
        self.assertIn("sglang[peek]", str(ctx.exception))

    @unittest.skipUnless(_HAS_PEEK, "peek extra not installed")
    def test_old_peek_kv_fails_at_startup(self):
        """peek-kv before 0.4.1 lacks the led index: peek must refuse to
        start, not crash the scheduler on its first ranked pass."""
        with patch.object(pending_tree_mod, "_peek_kv_version", return_value=(0, 4, 0)):
            with self.assertRaises(ImportError) as ctx:
                _policy("peek", RadixCache.create_simulated())
            self.assertIn("peek-kv>=0.4.1", str(ctx.exception))
            # peek-lpm does not call clpm_order and keeps working.
            pending_tree_mod.PendingQueueTree()

    @unittest.skipUnless(_HAS_PEEK_CLUSTER, "peek requires peek-kv>=0.4.1")
    def test_out_of_scope_cache_runs_as_lpm(self):
        tree_cache = RadixCache.create_simulated()
        tree_cache.insert(InsertParams(key=RadixKey(token_ids=array("q", [1, 2, 3]))))
        sp = _policy("peek", tree_cache)
        self.assertIsNone(sp.pending_tree)
        self.assertEqual(sp.policy, CacheAwarePolicy.LPM)
        q = [_req("a", [1, 2, 3, 4]), _req("b", [9, 9])]
        self.assertEqual([r.rid for r in sp.calc_priority(q)], ["a", "b"])


@unittest.skipUnless(_HAS_PEEK_CLUSTER, "peek requires peek-kv>=0.4.1")
@unittest.skipUnless(torch.cuda.is_available(), "cache fixtures require CUDA")
class TestPeekOrder(CustomTestCase):
    """On the Python tree core, where the walk ranks the queue."""

    def setUp(self):
        from sglang.test.kits.unified_radix_cache.config import CacheConfig
        from sglang.test.kits.unified_radix_cache.fixtures import build_fixture
        from sglang.test.kits.unified_radix_cache.mixins import (
            UnifiedRadixCacheFixtures,
        )

        self.kit = UnifiedRadixCacheFixtures()
        self.kit.cfg = CacheConfig(page_size=1, kv_size=4096, max_context_len=1024)
        self.cache, self.allocator, self.pool = build_fixture(
            self.kit.cfg, tree_core_backend="python"
        )

    def _insert(self, tokens):
        self.kit._insert(self.cache, self.allocator, self.pool, tokens)

    def _peek(self, name="peek", native=True, **kw):
        # One mirror per cache tree: detach the previous policy's first.
        self.cache.tree_core.structure_observer = None
        sp = _policy(name, self.cache, **kw)
        self.assertIsNotNone(sp.pending_tree, "walk is not in scope")
        if name == "peek" and native:
            # lpm's in-batch check can give the same pioneers and siblings, so
            # an order test must show that peek's cluster order ranked it.
            results = []
            real = sp.pending_tree.cluster_order

            def cluster_order(*args, **kwargs):
                out = real(*args, **kwargs)
                results.append(out is not None)
                return out

            sp.pending_tree.cluster_order = cluster_order
            self.addCleanup(
                lambda: self.assertTrue(
                    results and all(results), f"cluster order ran: {results}"
                )
            )
        return sp

    @staticmethod
    def _queue(t0=100.0):
        """3 singletons (oldest), a 5-request cluster, a 3-request cluster."""
        a, b = list(range(1000, 1100)), list(range(2000, 2050))
        q = [
            _req(f"s{i}", [9000 + 50 * i + j for j in range(40)], t0 + i)
            for i in range(3)
        ]
        q += [_req(f"a{i}", a + [5000 + i], t0 + 10 + i) for i in range(5)]
        q += [_req(f"b{i}", b + [6000 + i], t0 + 20 + i) for i in range(3)]
        return q

    def test_clusters_pioneers_first_siblings_last(self):
        sp = self._peek()
        sp.peek_fairness_share = 0.1  # the dynamic lane's floor
        order = [r.rid for r in sp.calc_priority(self._queue())]
        # Each cluster's first request (its pioneer) caches the shared prefix;
        # the rest of the cluster (siblings) waits for it, behind all pioneers.
        pioneers, siblings = order[:5], order[5:]
        self.assertEqual(set(pioneers), {"s0", "s1", "s2", "a0", "b0"})
        self.assertEqual(set(siblings), {"a1", "a2", "a3", "a4", "b1", "b2"})
        # Larger shared work (depth x size) first: cluster a before cluster b.
        self.assertLess(order.index("a0"), order.index("b0"))
        # Group-major: each cluster's siblings are contiguous.
        a_pos = sorted(order.index(f"a{i}") for i in range(1, 5))
        self.assertEqual(a_pos, list(range(a_pos[0], a_pos[0] + 4)))

    def test_fairness_lane_bounds_the_oldest_wait(self):
        # The oldest request in the first section is placed within the first
        # ceil(1 / share) slots, share >= 0.1 after any pass.
        for share in (0.1, 0.3, 0.6):
            sp = self._peek()
            sp.peek_fairness_share = share
            order = [r.rid for r in sp.calc_priority(self._queue())]
            self.assertGreaterEqual(sp.peek_fairness_share, 0.1)
            self.assertLess(
                order.index("s0"), math.ceil(1 / sp.peek_fairness_share), share
            )

    def test_warm_requests_first_with_matching_hits(self):
        warm = list(range(300, 360))
        self._insert(warm)
        q = self._queue() + [_req("w", warm + [7], 500.0)]
        peek_sp = self._peek()
        order = [r.rid for r in peek_sp.calc_priority(q)]
        self.assertEqual(order[0], "w")
        lpm_q = self._queue() + [_req("w", warm + [7], 500.0)]
        _policy("lpm", self.cache).calc_priority(lpm_q)
        self.assertEqual(
            {r.rid: r.num_matched_prefix_tokens for r in q},
            {r.rid: r.num_matched_prefix_tokens for r in lpm_q},
        )

    def test_unreusable_cached_request_is_not_deferred(self):
        """A cached request that cannot reuse its hit (logprobs from token one)
        stays warm, as lpm does not defer it, but ranks behind a warm request
        that reuses its hit: lpm sorts by reuse."""
        warm = list(range(300, 360))
        self._insert(warm)
        c = _req("c", warm[:32] + [8000 + j for j in range(40)], 400.0)
        w = _req("w", warm + [7], 500.0)
        w.return_logprob, w.logprob_start_len = True, 0
        r = _req("r", warm[:40] + [9], 600.0)
        sp = self._peek()
        sp.peek_fairness_share = 0.1
        order = [x.rid for x in sp.calc_priority(self._queue() + [c, w, r])]
        self.assertEqual(order[0], "r")
        self.assertLess(order.index("w"), order.index("s0"))  # warm section
        self.assertEqual(w.num_matched_prefix_tokens, 0)

    def test_shared_template_does_not_cluster(self):
        """A short shared head (a chat template) forms no cluster, so the dynamic
        lane's share does not collapse as if the queue were one cluster."""
        shares = []
        for tmpl_len in (0, 8):
            tmpl = list(range(50000, 50000 + tmpl_len))
            q = [
                _req(f"x{i}", tmpl + [7000 + 50 * i + j for j in range(40)], 1.0 + i)
                for i in range(20)
            ]
            sp = self._peek()
            # A nonzero arrival: 0 reads as unset and is stamped with the real clock.
            with patch.object(spm.time, "perf_counter", return_value=30.0):
                for _ in range(30):
                    sp.calc_priority(list(q))
            shares.append(sp.peek_fairness_share)
        self.assertAlmostEqual(shares[1], shares[0], places=3)

    def test_fairness_share_adapts_within_bounds(self):
        sp = self._peek()
        # All singletons, oldest past the age budget: share rises toward 0.6.
        lonely = [_req(f"x{i}", [7000 + 50 * i, i], 1.0 + i) for i in range(20)]
        for _ in range(30):
            sp.calc_priority(list(lonely))
        self.assertAlmostEqual(sp.peek_fairness_share, 0.6, places=3)
        # All clustered and just arrived: share falls to the 0.15 base.
        sp.peek_fairness_share = 0.6
        with patch.object(spm.time, "perf_counter", return_value=1e6):
            shared = list(range(4000, 4080))
            crowd = [_req(f"c{i}", shared + [i], 1e6) for i in range(20)]
            for _ in range(60):
                sp.calc_priority(list(crowd))
        self.assertAlmostEqual(sp.peek_fairness_share, 0.15, places=3)

    def test_rank_invariant_clock_ignores_wall_time(self):
        # With TP or PP, ranks stamp different wall times; the order must
        # depend only on processed prefill tokens.
        orders = []
        for skew in (0.0, 37.5):
            sp = self._peek(peek_rank_invariant=True)
            q = self._queue(t0=1000.0 + skew)
            for i, r in enumerate(q):
                r.arrival_processed_tokens = 10 * i
            orders.append([r.rid for r in sp.calc_priority(q, processed_tokens=5000)])
            self.assertLess(orders[-1].index("s0"), 10)
        self.assertEqual(orders[0], orders[1])

    def test_unwalkable_pass_is_lpm(self):
        warm = list(range(300, 360))
        self._insert(warm)

        def queue():
            q = self._queue() + [_req("w", warm + [7], 500.0)]
            q[4].cache_salt = "tenant-a"
            return q

        peek_q, lpm_q = queue(), queue()
        sp = self._peek(native=False)
        peek_order = [r.rid for r in sp.calc_priority(peek_q)]
        self.assertFalse(sp.pending_tree.walkable())
        lpm_order = [r.rid for r in _policy("lpm", self.cache).calc_priority(lpm_q)]
        self.assertEqual(peek_order, lpm_order)

    def test_unusable_order_falls_back_to_lpm(self):
        """If the native order is unusable (stale tokens or a malformed
        permutation), the pass ranks exactly as lpm, dropping no request."""
        for bad in (None, ([0, 0, 1], 0.3)):
            sp = self._peek(native=False)
            with patch.object(sp.pending_tree, "cluster_order", return_value=bad):
                peek_order = [r.rid for r in sp.calc_priority(self._queue())]
            lpm_sp = _policy("lpm", self.cache)
            lpm_order = [r.rid for r in lpm_sp.calc_priority(self._queue())]
            self.assertEqual(peek_order, lpm_order)

    def test_fallback_above_lpm_cutoff_keeps_fcfs(self):
        """When peek's order is unusable on a queue deeper than lpm's cutoff, the
        pass is lpm's FCFS: it must not re-match every waiting request."""
        shared = list(range(4000, 4080))
        self._insert(shared)
        n = spm.WAITING_QUEUE_PREFIX_MATCH_MAX + 10
        q = [
            _req(f"r{i}", (shared if i % 2 else [20000 + 3 * i]) + [i], 10.0 + i)
            for i in range(n)
        ]
        sp = self._peek(native=False)
        with patch.object(sp.pending_tree, "cluster_order", return_value=None):
            order = [r.rid for r in sp.calc_priority(list(q))]
        self.assertEqual(order, [r.rid for r in q])

    def test_keeps_ranking_above_lpm_cutoff(self):
        n = spm.WAITING_QUEUE_PREFIX_MATCH_MAX + 80
        shared = list(range(4000, 4080))
        q = [
            (
                _req(f"c{i}", shared + [i], 10.0 + i)
                if i % 2
                else _req(f"s{i}", [20000 + 3 * i, i], 10.0 + i)
            )
            for i in range(n)
        ]
        sp = self._peek()
        sp.peek_fairness_share = 0.1
        order = [r.rid for r in sp.calc_priority(list(q))]
        self.assertNotEqual(order, [r.rid for r in q])  # not FCFS
        self.assertEqual(order[0], "c1")  # the cluster's pioneer leads

    def test_rank_invariant_clock_with_disagreeing_stamps(self):
        # Two TP ranks whose wall-clock stamps disagree in order: the
        # rank-invariant clock (processed tokens) gives both the same order.
        orders = []
        for stamps in ((100.0, 101.0, 102.0), (102.5, 101.0, 100.0)):
            sp = self._peek(peek_rank_invariant=True)
            sp.peek_fairness_share = 0.6
            q = self._queue()
            for i, r in enumerate(q):
                r.arrival_processed_tokens = 10 * i
                r.time_stats.wait_queue_entry_time = stamps[i] if i < 3 else 200.0 + i
            with patch.object(spm.time, "perf_counter", return_value=103.0):
                orders.append(
                    [r.rid for r in sp.calc_priority(q, processed_tokens=5000)]
                )
        self.assertEqual(orders[0], orders[1])

    def test_request_with_output_keeps_the_cluster_order(self):
        # A retracted request returns with output_ids; the tree holds prompt +
        # output, so the pass still ranks by the cluster order.
        sp = self._peek()
        q = self._queue()
        q[0].output_ids = array("q", [1, 2, 3])
        sp.calc_priority(q)
        sp.calc_priority(q)

    def test_fallback_above_cutoff_sets_match_counts(self):
        warm = list(range(300, 360))
        self._insert(warm)
        sp = self._peek(native=False)
        sp.pending_tree.cluster_order = lambda *a, **k: None
        q = [_req("w", warm + [7], 500.0)] + [
            _req(f"c{i}", [7000 + 40 * i + j for j in range(30)], 501.0 + i)
            for i in range(spm.WAITING_QUEUE_PREFIX_MATCH_MAX)
        ]
        sp.calc_priority(q)
        self.assertEqual(q[0].num_matched_prefix_tokens, 60)

    def test_aged_cold_request_is_not_starved_by_warm_ones(self):
        # A cold request past the age budget leads the fairness lane, whatever
        # its section; before peek-kv 0.4.0's aged_first it stayed behind every
        # newer warm request (lpm does too).
        warm = list(range(300, 360))
        self._insert(warm)
        q = [_req("cold", [9000 + j for j in range(40)], 100.0)]
        q += [_req(f"w{i}", warm + [7000 + i], 1190.0 + i * 0.01) for i in range(30)]
        sp = self._peek()
        with patch.object(spm.time, "perf_counter", return_value=1200.0):
            order = [r.rid for r in sp.calc_priority(q)]
        self.assertLess(order.index("cold"), 10, order)

    def test_fairness_credit_admits_aged_request_one_per_pass(self):
        # One admission per pass (position 0) and a cached cluster gaining a
        # member each pass: the lane alone keeps position 0 for the cluster at
        # shares up to 0.5; the credit gives the old cold request position 0
        # within a few passes, and its admission pays for it.
        warm = list(range(300, 360))
        self._insert(warm)
        q = [_req("cold", [9000 + j for j in range(40)], 100.0)]
        q += [_req(f"w{i}", warm + [7000 + i], 1190.0 + i * 0.01) for i in range(20)]
        sp = self._peek()
        admitted = []
        with patch.object(spm.time, "perf_counter", return_value=1200.0):
            for step in range(10):
                q = sp.calc_priority(q)
                head = q.pop(0)
                sp.note_admitted([head])
                admitted.append(head.rid)
                if admitted[-1] == "cold":
                    break
                q.append(_req(f"n{step}", warm + [8000 + step], 1199.0))
            self.assertEqual(admitted[-1], "cold", admitted)
            self.assertLessEqual(len(admitted), 5, admitted)
            sp.calc_priority(q)
        self.assertLess(sp.peek_fairness_credit, 1.0)

    def test_due_credit_with_an_empty_queue(self):
        # The credit can be due when the queue empties (its requests admitted);
        # the empty order must not be read (it crashed the scheduler).
        warm = list(range(300, 360))
        self._insert(warm)
        sp = self._peek()
        q = [_req("a", warm + [1], 1190.0), _req("b", warm + [2], 1190.1)]
        with patch.object(spm.time, "perf_counter", return_value=1200.0):
            sp.calc_priority(q)
            sp.peek_fairness_credit = 1.0
            self.assertEqual(sp.calc_priority([]), [])
            self.assertEqual(sp.peek_fairness_credit, 1.0)

    def _credit_queue(self):
        warm = list(range(300, 360))
        self._insert(warm)
        q = [_req("cold", [9000 + j for j in range(40)], 100.0)]
        q += [_req(f"w{i}", warm + [7000 + i], 1199.0 + i * 0.01) for i in range(10)]
        return q

    def test_credit_counts_admissions_not_departures(self):
        # Aborted requests leave the queue without being admitted: no credit.
        sp = self._peek()
        q = self._credit_queue()
        with patch.object(spm.time, "perf_counter", return_value=1200.0):
            q = sp.calc_priority(q)
            q = [r for r in q if r.rid not in {"w5", "w6", "w7", "w8"}]
            sp.calc_priority(q)
            self.assertEqual(sp.peek_fairness_credit, 0.0)
            # Admissions add the share each.
            share = sp.peek_fairness_share
            sp.note_admitted(q[:2])
            self.assertAlmostEqual(sp.peek_fairness_credit, 2 * share)

    def test_credit_ignores_passes_peek_did_not_order(self):
        # A salted request makes the pass lpm's; what lpm admits adds nothing.
        sp = self._peek(native=False)
        q = self._credit_queue()
        salted = _req("salted", [5, 6, 7], 1199.5)
        salted.cache_salt = "t"
        with patch.object(spm.time, "perf_counter", return_value=1200.0):
            q = sp.calc_priority(q)
            for _ in range(4):
                q = sp.calc_priority(q + [salted])
                q.remove(salted)
                self.assertFalse(sp.pending_tree.walkable())
                sp.note_admitted([q.pop(0)])
            sp.calc_priority(q)
            self.assertEqual(sp.peek_fairness_credit, 0.0)

    def test_led_request_pays_once_by_identity(self):
        # The led request is tracked by object: its admission pays 1, and a new
        # request reusing its rid is a different request.
        sp = self._peek()
        q = self._credit_queue()
        with patch.object(spm.time, "perf_counter", return_value=1200.0):
            sp.peek_fairness_credit = 1.0
            q = sp.calc_priority(q)
            self.assertEqual(q[0].rid, "cold")
            share = sp.peek_fairness_share
            sp.note_admitted([q[0]])
            self.assertAlmostEqual(sp.peek_fairness_credit, share)
            sp.peek_fairness_credit = 1.0
            q = sp.calc_priority(q[1:] + [_req("cold", [1, 2, 3], 1199.9)])
            sp.note_admitted([r for r in q if r.rid == "cold"])
            self.assertEqual(sp.peek_fairness_credit, 1.0)

    def test_lead_skips_clustered_requests(self):
        # Old requests in a cluster are admitted with it, so the lead goes to
        # the aged request outside any cluster, even a younger one.
        warm = list(range(300, 360))
        self._insert(warm)
        sp = self._peek()
        head = [600 + j for j in range(64)]
        q = [_req(f"c{i}", head + [700 + i], 300.0 + i) for i in range(6)]
        q += [_req("lone", [9000 + j for j in range(40)], 1190.0)]
        q += [_req(f"w{i}", warm + [7000 + i], 1199.5 + i * 0.01) for i in range(20)]
        with patch.object(spm.time, "perf_counter", return_value=1200.0):
            sp.peek_fairness_credit = 1.0
            q = sp.calc_priority(q)
            self.assertEqual(q[0].rid, "lone")
            self.assertIs(sp._peek_led, q[0])

    def test_unset_arrival_is_not_led(self):
        # peek-kv treats arrival 0 as unset, never aged; so must the credit.
        warm = list(range(300, 360))
        self._insert(warm)
        sp = self._peek()
        q = [_req("z", warm + [1])]
        q += [_req(f"w{i}", warm + [7000 + i], 1199.0 + i * 0.01) for i in range(5)]
        with patch.object(spm.time, "perf_counter", return_value=1200.0):
            sp.peek_fairness_credit = 1.0
            q = sp.calc_priority(q)
            self.assertEqual(q[0].rid, "z")
            sp.note_admitted([q[0]])
            sp.calc_priority(q[1:])
            self.assertEqual(sp.peek_fairness_credit, 1.0)

    def test_random_queues_are_permutations_and_deterministic(self):
        rng = random.Random(3)
        heads = [
            list(range(100 * k, 100 * k + rng.randrange(33, 90))) for k in (1, 2, 3)
        ]
        self._insert(heads[0][:40])
        for step in range(20):
            ids = [
                rng.choice(heads + [[rng.randrange(30000, 40000)]])
                + [rng.randrange(1, 30000)]
                for _ in range(rng.randrange(1, 60))
            ]
            times = [rng.uniform(0, 10) for _ in ids]
            orders = []
            for _ in range(2):
                sp = self._peek()
                q = [
                    _req(f"s{step}r{i}", t, at)
                    for i, (t, at) in enumerate(zip(ids, times))
                ]
                with patch.object(spm.time, "perf_counter", return_value=20.0):
                    orders.append([r.rid for r in sp.calc_priority(q)])
                self.assertEqual(sorted(orders[-1]), sorted(r.rid for r in q))
            self.assertEqual(orders[0], orders[1])


@unittest.skipUnless(_HAS_KIT, "cache fixture kit not importable")
@unittest.skipUnless(torch.cuda.is_available(), "cache fixtures require CUDA")
class TestPeekLpmHiCacheFuzz(UnifiedRadixCacheFixtures, CustomTestCase):
    """Randomized parity under a host tier: arrivals (output appended, as after
    retraction), admission, device and host eviction, backup, load back through
    admission and reset, on a 4-token vocabulary so nodes split constantly, with
    lpm and peek-lpm taking turns to match first. Every pass must walk and give
    lpm's order and num_matched_prefix_tokens."""

    def _run(self, seed, write_policy, threshold):
        from sglang.test.kits.unified_radix_cache.config import CacheConfig
        from sglang.test.kits.unified_radix_cache.fixtures import build_fixture

        self.cfg = CacheConfig(page_size=1, kv_size=2048, max_context_len=1024)
        cache, alloc, pool = build_fixture(self.cfg, tree_core_backend="python")
        self._init_hicache(cache, write_policy=write_policy)
        if threshold is not None:
            cache.write_through_threshold = threshold
        rng = random.Random(seed)
        peek = SchedulePolicy(
            policy="peek-lpm",
            tree_cache=cache,
            enable_hierarchical_cache=True,
            enable_priority_scheduling=False,
            schedule_low_priority_values_first=False,
        )
        lpm = SchedulePolicy(
            policy="lpm",
            tree_cache=cache,
            enable_hierarchical_cache=True,
            enable_priority_scheduling=False,
            schedule_low_priority_values_first=False,
        )
        walks = _count_walks(peek)

        def toks(n):
            return [rng.randrange(1, 5) for _ in range(n)]

        heads = [toks(rng.randrange(20, 60)) for _ in range(5)]
        pq, lq, nid, passes, host_passes = {}, {}, 0, 0, 0
        for step in range(150):
            op = rng.random()
            if op < 0.25:
                for _ in range(rng.randrange(1, 6)):
                    nid += 1
                    ids = rng.choice(heads)[: rng.randrange(1, 60)] + toks(
                        rng.randrange(1, 10)
                    )
                    pq[f"r{nid}"] = _make_req(f"r{nid}", ids)
                    lq[f"r{nid}"] = _make_req(f"r{nid}", ids)
            elif op < 0.40 and pq:
                rid = rng.choice(list(pq))
                r = pq.pop(rid)
                lq.pop(rid)
                self._insert(cache, alloc, pool, list(r.origin_input_ids) + toks(3))
            elif op < 0.48 and pq:
                rid = rng.choice(list(pq))
                extra = toks(rng.randrange(1, 40))
                for d in (pq, lq):
                    d[rid].output_ids = array("q", list(d[rid].output_ids) + extra)
            elif op < 0.62:
                cache.evict(EvictParams(num_tokens=rng.randrange(1, 200)))
            elif op < 0.70:
                cache.evict_host(rng.randrange(1, 200))
            elif op < 0.80:
                self._backup_tree(cache)
            elif op < 0.90:
                r = self._load_back_through_admission(
                    cache, pool, rng.choice(heads) + toks(2)
                )
                if r.host_hit_length:
                    self._finish_pending_loads(cache)
                self._release_ongoing_load_back_locks(cache)
            elif op < 0.92:
                cache.reset()
            try:
                cache.writing_check()
            except Exception:
                pass
            if not pq:
                continue
            order = list(pq)
            if step % 2 == 0:
                lo = lpm.calc_priority([lq[k] for k in order])
                po = peek.calc_priority([pq[k] for k in order])
            else:
                po = peek.calc_priority([pq[k] for k in order])
                lo = lpm.calc_priority([lq[k] for k in order])
            passes += 1
            host_passes += any(r.host_hit_length > 0 for r in lo)
            self.assertEqual(
                [(r.rid, r.num_matched_prefix_tokens) for r in po],
                [(r.rid, r.num_matched_prefix_tokens) for r in lo],
                f"seed {seed} {write_policy} {threshold} step {step}",
            )
        self.assertEqual(len(walks), passes)
        return host_passes

    def test_order_equals_lpm(self):
        host_passes = 0
        for seed in range(4):
            for policy, threshold in (
                ("write_through", 1),
                ("write_through", None),
                ("write_back", None),
            ):
                host_passes += self._run(seed, policy, threshold)
                torch.cuda.empty_cache()
        self.assertGreater(host_passes, 0)


class TestPeekLpmOutsideTheTree(CustomTestCase):
    """Matches that do not come from the tree make the pass lpm's."""

    def _cache(self):
        from sglang.test.kits.unified_radix_cache.config import CacheConfig
        from sglang.test.kits.unified_radix_cache.fixtures import build_fixture

        cfg = CacheConfig(page_size=1, kv_size=4096, max_context_len=1024)
        return build_fixture(cfg, tree_core_backend="python")

    def test_streaming_session_turn_equals_lpm(self):
        # A turn matches its session slot's committed KV, which the tree does
        # not hold: lpm ranks it by those 200 tokens.
        from sglang.srt.session.streaming_session import SessionSlot

        cache, alloc, pool = self._cache()
        peek, lpm = _policy("peek-lpm", cache), _policy("lpm", cache)
        walks = _count_walks(peek)
        slot = SessionSlot()
        slot.kv.req_pool_idx = 0
        slot.kv.kv_committed_len = 200
        slot.kv.kv_allocated_len = 200
        cache.session.slots["s"] = slot
        cache.session._free_tail = lambda kv, n: None
        history, other = list(range(10, 210)), list(range(5000, 5100))
        cache.insert(
            InsertParams(
                key=RadixKey(token_ids=array("q", other[:80])),
                value=alloc.alloc(80),
            )
        )

        def reqs():
            turn = _make_req("turn", history + [7, 8, 9])
            turn.session = SimpleNamespace(streaming=True, session_id="s")
            return [_make_req("plain", other + [1]), turn]

        po = [(r.rid, r.num_matched_prefix_tokens) for r in peek.calc_priority(reqs())]
        lo = [(r.rid, r.num_matched_prefix_tokens) for r in lpm.calc_priority(reqs())]
        self.assertEqual(lo[0], ("turn", 200))
        self.assertEqual(po, lo)
        self.assertEqual(walks, [])

    def test_document_reuse_makes_the_pass_lpm(self):
        cache, _, _ = self._cache()
        peek = _policy("peek-lpm", cache)
        self.assertTrue(peek.pending_tree.walkable())
        cache.session.uocr_doc_reuse = SimpleNamespace()
        self.addCleanup(setattr, cache.session, "uocr_doc_reuse", None)
        self.assertFalse(peek.pending_tree.walkable())


class TestPeekLpmQueueAndKeys(CustomTestCase):
    """Request identity, lpm's bounded window, and media-prefix keys."""

    def setUp(self):
        from sglang.test.kits.unified_radix_cache.config import CacheConfig
        from sglang.test.kits.unified_radix_cache.fixtures import build_fixture
        from sglang.test.kits.unified_radix_cache.mixins import (
            UnifiedRadixCacheFixtures,
        )

        self.kit = UnifiedRadixCacheFixtures()
        self.kit.cfg = CacheConfig(page_size=1, kv_size=4096, max_context_len=1024)
        self.cache, self.allocator, self.pool = build_fixture(
            self.kit.cfg, tree_core_backend="python"
        )

    def _insert(self, tokens):
        self.kit._insert(self.cache, self.allocator, self.pool, tokens)

    def test_reused_rid_is_reread(self):
        # "x" is ranked and admitted; the queue empties, so no pass sees it
        # leave. A new request reuses rid "x" with other tokens of the same
        # length: it is ranked by its own tokens.
        warm = list(range(100, 160))
        self._insert(warm)
        peek, lpm = _policy("peek-lpm", self.cache), _policy("lpm", self.cache)
        walks = _count_walks(peek)
        peek.calc_priority(
            [_make_req("x", warm + [1]), _make_req("y", [7, 8] + [9] * 59)]
        )

        def reqs():
            return [
                _make_req("x", [5000 + i for i in range(61)]),
                _make_req("z", warm[:30] + [3] * 31),
            ]

        po = [(r.rid, r.num_matched_prefix_tokens) for r in peek.calc_priority(reqs())]
        lo = [(r.rid, r.num_matched_prefix_tokens) for r in lpm.calc_priority(reqs())]
        self.assertEqual(po, lo)
        self.assertEqual(len(walks), 2)

    def test_unwalkable_pass_uses_lpm_bounded_window(self):
        # Above 128 waiting, lpm may rank a bounded window instead of FCFS; an
        # unwalkable peek-lpm pass does the same.
        cap = self.cache.token_to_kv_pool_allocator.size
        shared = [10 + (i % 1000) for i in range(4100)]

        def build():
            q = []
            for i in range(140):
                if i in (0, 2, 4):
                    ids = shared + [200000 + i]
                elif i in (1, 3):
                    ids = [300000 + i * 10000 + j for j in range(cap + 1000)]
                else:
                    ids = [400000 + i * 10 + j for j in range(5)]
                q.append(_make_req(f"r{i}", ids))
            q[60].cache_salt = "tenant"
            return q

        self._insert(shared[:3000])
        peek, lpm = _policy("peek-lpm", self.cache), _policy("lpm", self.cache)
        po = [r.rid for r in peek.calc_priority(build())]
        lo = [r.rid for r in lpm.calc_priority(build())]
        self.assertTrue(lpm._bounded_active)
        self.assertEqual(po, lo)

    def test_walkable_pass_drops_the_bounded_window(self):
        peek = _policy("peek-lpm", self.cache)
        self.assertIsNotNone(peek.pending_tree)
        a = _make_req("a", [1, 2, 3])
        peek._bounded_active, peek._bounded_members = True, [a]
        walks = _count_walks(peek)
        peek.calc_priority([a, _make_req("b", [4, 5, 6])])
        self.assertEqual(len(walks), 1)
        self.assertFalse(peek._bounded_active)
        self.assertEqual(peek._bounded_members, [])

    def test_media_prefix_request_is_lpm(self):
        from sglang.srt.mem_cache.base_prefix_cache import InsertParams
        from sglang.srt.multimodal.cache.prefix_identity import (
            MediaCacheSpan,
            MediaPrefixIdentity,
        )

        toks = [11, 12, 13] + [777] * 10 + [21, 22, 23]
        ida = MediaPrefixIdentity.from_spans([MediaCacheSpan(3, 13, b"a" * 32)])
        idb = MediaPrefixIdentity.from_spans([MediaCacheSpan(3, 13, b"b" * 32)])
        key = RadixKey(array("q", toks), media_identity=ida)
        value = self.kit._alloc(self.allocator, len(toks))
        self.cache.insert(InsertParams(key=key, value=value[: len(key)]))
        peek, lpm = _policy("peek-lpm", self.cache), _policy("lpm", self.cache)
        walks = _count_walks(peek)

        def reqs():
            r = _make_req("m", toks + [99])
            r.media_prefix_identity = idb
            return [_make_req("p", [5, 6, 7]), r]

        po = [(r.rid, r.num_matched_prefix_tokens) for r in peek.calc_priority(reqs())]
        lo = [(r.rid, r.num_matched_prefix_tokens) for r in lpm.calc_priority(reqs())]
        self.assertEqual(po, lo)
        self.assertEqual(walks, [])

    def test_media_prefix_cache_is_out_of_scope(self):
        self.cache._enable_media_prefix = True
        why = pending_tree_mod.PendingQueueTree().attach_cache(self.cache)
        self.assertIn("media", why or "")

    def test_mirror_recovery_is_logged(self):
        peek = _policy("peek-lpm", self.cache)
        tree = peek.pending_tree
        broken = ["bad split"]
        tree._mirror.broken = lambda: broken[0]
        with self.assertLogs(pending_tree_mod.logger, "INFO") as logs:
            self.assertFalse(tree.walkable())
            broken[0] = None
            self.assertTrue(tree.walkable())
            broken[0] = "bad split"
            self.assertFalse(tree.walkable())
        self.assertEqual(sum("out of sync" in m for m in logs.output), 2)
        self.assertEqual(sum("back in sync" in m for m in logs.output), 1)


class TestPeekLpmWithL3Storage(UnifiedRadixCacheStorageFixtures, CustomTestCase):
    """A HiCache storage backend (L3, the file backend) is in scope: a prefetch
    from L3 lands as host nodes the mirror sees, so peek-lpm equals lpm."""

    def setUp(self):
        from sglang.test.kits.unified_radix_cache.config import CacheConfig

        self.cfg = CacheConfig(page_size=1, kv_size=4096, max_context_len=1024)

    def test_peek_ranks_prefetched_prefix(self):
        # peek on an L3 file backend: a prefix prefetched from storage is warm
        # (host hits from the walk) and goes ahead of cold requests.
        if not _HAS_PEEK_CLUSTER:
            self.skipTest("peek requires peek-kv>=0.4.1")
        from sglang.srt.mem_cache.base_prefix_cache import CacheRequestHandle
        from sglang.test.kits.unified_radix_cache.fixtures import build_fixture

        storage_dir = self._make_storage_dir()
        seq = self._make_seq(1000, 48)
        self._l3_produce(storage_dir, seq)
        cons, _, _ = build_fixture(self.cfg, tree_core_backend="python")
        self._init_hicache(
            cons, storage_backend="file", storage_dir=storage_dir, prefetch_threshold=1
        )
        sp = _policy("peek", cons)
        self.assertTrue(sp.pending_tree.walkable())
        self._consume_prefetch(cons, seq, CacheRequestHandle("pf", 0))
        cold = [
            _make_req(f"c{i}", self._make_seq(5000 + 100 * i, 60)) for i in range(3)
        ]
        warm = [_make_req(f"w{i}", seq + [i]) for i in range(2)]
        walks = _count_walks(sp)
        order = [r.rid for r in sp.calc_priority(cold + warm)]
        self.assertEqual(len(walks), 1, "the pass fell back to lpm")
        self.assertEqual(set(order[:2]), {"w0", "w1"})
        self.assertEqual([r.num_matched_prefix_tokens for r in warm], [48, 48])

    def test_prefetch_from_storage_equals_lpm(self):
        from sglang.srt.mem_cache.base_prefix_cache import CacheRequestHandle
        from sglang.test.kits.unified_radix_cache.fixtures import build_fixture

        kit = self
        storage_dir = kit._make_storage_dir()
        groups = [kit._make_seq(1000 * (g + 1), 40 + 8 * g) for g in range(3)]
        for seq in groups:
            kit._l3_produce(storage_dir, seq)
        cons, alloc, rtp = build_fixture(kit.cfg, tree_core_backend="python")
        kit._init_hicache(
            cons, storage_backend="file", storage_dir=storage_dir, prefetch_threshold=1
        )
        self.assertTrue(cons.enable_storage)
        peek_sp = _policy("peek-lpm", cons)
        lpm_sp = _policy("lpm", cons)
        self.assertIsNotNone(peek_sp.pending_tree)
        self.assertTrue(peek_sp.pending_tree.walkable())

        walks = _count_walks(peek_sp)
        reads = []
        real_read = peek_sp.pending_tree._device_prefix_len
        peek_sp.pending_tree._device_prefix_len = lambda r, h: (
            reads.append(r.rid) or real_read(r, h)
        )
        rng = random.Random(5)
        for step, seq in enumerate(groups[:2]):
            # Prefetch a group from L3 after peek-lpm attached: its host nodes
            # reach the mirror through the insert hooks.
            kit._consume_prefetch(cons, seq, CacheRequestHandle(f"pf{step}", 0))
            self.assertTrue(peek_sp.pending_tree.walkable())
            # Two requests on the prefetched (host-only) prefix exercise lpm's
            # in-batch check too.
            ids = [seq + [1], seq + [2]] + [
                rng.choice(groups)[: rng.randrange(8, 40)]
                + [rng.randrange(1, _TOKEN_MAX)]
                for _ in range(10)
            ]
            peek_q = [_make_req(f"s{step}r{i}", t) for i, t in enumerate(ids)]
            lpm_q = [_make_req(f"s{step}r{i}", t) for i, t in enumerate(ids)]
            self.assertEqual(
                [r.rid for r in peek_sp.calc_priority(peek_q)],
                [r.rid for r in lpm_sp.calc_priority(lpm_q)],
                f"step {step}",
            )
            self.assertEqual(
                [r.num_matched_prefix_tokens for r in peek_q],
                [r.num_matched_prefix_tokens for r in lpm_q],
                f"step {step}",
            )
            # The prefetched prefixes count, as host hits, and the second
            # request on one is deferred as lpm defers it.
            self.assertTrue(any(r.host_hit_length > 0 for r in lpm_q))
        self.assertEqual(len(walks), 2, "a pass fell back to lpm")
        self.assertTrue(reads, "the device-prefix check never ran")


class TestPeekLpmTreeCoreSelection(CustomTestCase):
    """peek-lpm asks for the Python tree core only where its walk can run."""

    def _select(
        self, policy="peek-lpm", explicit=False, linker=False, config=None, mode="null"
    ):
        from sglang.srt.mem_cache import kv_cache_builder as kcb

        memory = SimpleNamespace(
            enable_unified_cache_external_linker=linker,
            unified_cache_external_linker_config=config,
        )
        env = SimpleNamespace(
            SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND=SimpleNamespace(
                is_set=lambda: explicit
            )
        )
        with (
            patch.object(
                kcb, "get_schedule", lambda: SimpleNamespace(schedule_policy=policy)
            ),
            patch.object(kcb, "get_memory", lambda: memory),
            patch.object(
                kcb, "get_disagg", lambda: SimpleNamespace(disaggregation_mode=mode)
            ),
            patch.object(kcb, "envs", env),
        ):
            return kcb._peek_lpm_tree_core_backend()

    def test_walkable_deployments_use_python(self):
        self.assertEqual(self._select(), "python")
        self.assertEqual(
            self._select(linker=True, config={"load_mode": "prefetch"}), "python"
        )
        # PD decode never ranks a prefill queue.
        self.assertIsNone(self._select(linker=True, mode="decode"))
        self.assertIsNone(self._select(mode="decode"))

    def test_probing_linker_keeps_default_core(self):
        self.assertIsNone(self._select(linker=True))
        self.assertIsNone(self._select(linker=True, config={"load_mode": "layer_wise"}))

    def test_peek_uses_the_same_rule(self):
        self.assertEqual(self._select(policy="peek"), "python")
        self.assertIsNone(self._select(policy="peek", linker=True))

    def test_other_policies_and_explicit_backend_keep_default(self):
        self.assertIsNone(self._select(policy="lpm"))
        self.assertIsNone(self._select(explicit=True))


if __name__ == "__main__":
    unittest.main()
