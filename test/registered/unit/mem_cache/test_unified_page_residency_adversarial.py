"""Adversarial FULL residency traces on CPU with real radix trees and slot IDs."""

import math
import random
import sys
import unittest
from array import array
from unittest.mock import patch

import torch

from sglang.srt.mem_cache.base_prefix_cache import InsertParams, MatchPrefixParams
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.mem_cache.unified_cache.unified_tree_core import UnifiedTreeCore
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang.test.tree_slots import tree_slots_of

register_cpu_ci(est_time=8, suite="base-a-test-cpu")


def _cache(backend, page_size, **kwargs):
    return UnifiedRadixCache(
        CacheInitParams(
            disable=False,
            req_to_token_pool=None,
            token_to_kv_pool_allocator=None,
            page_size=page_size,
            tree_slots=tree_slots_of((ComponentType.FULL,)),
            tree_core_backend=backend,
            **kwargs,
        )
    )


def _insert(cache, tokens, shared=0):
    # Contiguous token IDs also serve as CPU slot IDs. The request already
    # shares the first 'shared' slots with the cache.
    return cache.insert(
        InsertParams(
            key=RadixKey(array("q", tokens)),
            value=torch.tensor(tokens, dtype=torch.int64),
            prev_prefix_len=shared,
        )
    ).last_device_node


def _match(core, tokens):
    return core.match_prefix(MatchPrefixParams(key=RadixKey(array("q", tokens))))


def _drain(step):
    # There are no backing pools for these synthetic slot IDs.
    step.device_frees.clear()
    step.host_frees.clear()
    assert not step.cache_actions
    return step


class _ResidencyScenarios:
    def _start(self, size, rate=1.0, draws=None):
        self.now = 0.0
        self.events = ([], [], [])
        cache = _cache(self.backend, size)
        core = cache.tree_core
        if self.backend == "rust":
            from sglang.srt.mem_cache.rust_tree_core.adapter import RustUnifiedTreeCore

            self.assertIsInstance(core, RustUnifiedTreeCore)
        else:
            self.assertIsInstance(core, UnifiedTreeCore)

        def observe(lifetimes, idle, gaps):
            for output, batch in zip(self.events, (lifetimes, idle, gaps)):
                output.extend(batch)

        core.configure_page_metrics(rate, observe, clock=lambda: self.now, draws=draws)
        return cache, core

    def _expect(self, lifetimes=(), idle=(), gaps=()):
        emitted = len(self.events[0])
        for actual, expected in zip(self.events, (lifetimes, idle, gaps)):
            self.assertEqual(sorted(actual), sorted(expected), f"at t={self.now}")
            actual.clear()
        return emitted

    def test_sparse_split_churn(self):
        """Detect lost, copied or resampled offsets and stale histories on slot reuse."""
        for size in (1, 4, 16):
            # Rounds reuse one tree. Stop the trace on its first discrepancy
            # so the next insert cannot hit an incompletely drained branch.
            with self.subTest(size=size):
                rng = random.Random(417)
                pages, rounds = 64, 24
                tokens = list(range(size, (pages + 1) * size))
                draws = [rng.random() for _ in range(rounds * pages)]
                cache, core = self._start(size, 0.125, draws.copy())
                for turn in range(rounds):
                    born = self.now
                    leaf = _insert(cache, tokens)
                    # Oracle uses absolute page ends, independent of the tree's
                    # fragment boundaries, handles, and traversal order.
                    sample = {
                        (i + 1) * size
                        for i in range(pages)
                        if draws[turn * pages + i] < 0.125
                    }
                    cuts = set(rng.sample(range(1, pages), 9))
                    for end in sample:
                        cuts.update((end // size - 1, end // size))
                    cuts = list(cuts - {0, pages})
                    rng.shuffle(cuts)
                    admissions = []
                    handles = {len(tokens): leaf}
                    for cut in [pages, *cuts]:
                        self.now += rng.randrange(4)
                        stop = cut * size
                        match = _match(core, tokens[:stop])
                        self.assertEqual(match.device_prefix_len, stop)
                        handles[stop] = match.last_device_node
                        self._expect()
                        # Use the original leaf even after it has split. The
                        # consumption limit can lie inside an ancestor page.
                        limit = (
                            len(tokens) if cut == pages else rng.randrange(len(tokens))
                        )
                        core.record_page_reuse(leaf, limit)
                        gaps = []
                        for end in sample:
                            if end <= limit and admissions:
                                previous = next(
                                    t for t, n in reversed(admissions) if end <= n
                                )
                                gaps.append(self.now - previous)
                        self._expect(gaps=gaps)
                        admissions.append((self.now, limit))

                    finalized = 0
                    boundaries = [0, *sorted(handles)]
                    for lo, hi in reversed(list(zip(boundaries, boundaries[1:]))):
                        self.now += 1
                        step = _drain(
                            core.evict_device_leaf(handles[hi], is_write_back=False)
                        )
                        self.assertEqual(step.tracker[ComponentType.FULL], hi - lo)
                        idle = [
                            self.now
                            - next(t for t, n in reversed(admissions) if end <= n)
                            for end in sample
                            if lo < end <= hi
                        ]
                        finalized += self._expect([self.now - born] * len(idle), idle)
                    self.assertEqual(finalized, len(sample))
                    self.assertEqual(core.full_evictable_size(), 0)
                    core.sanity_check([], [])

    def test_branch_insert_and_fragment_eviction(self):
        """An insert split must preserve prefix reuse without aging either sibling."""
        cache, core = self._start(2)
        a = _insert(cache, [2, 3, 4, 5, 6, 7])
        self.now = 1
        core.record_page_reuse(a, 6)
        self.now = 3
        b = _insert(cache, [2, 3, 8, 9], shared=2)
        self.now = 5
        core.record_page_reuse(b, 4)
        self._expect(gaps=[4])
        self.now = 8
        _drain(core.evict_device_leaf(a, is_write_back=False))
        self._expect([8, 8], [7, 7])
        self.now = 9
        core.record_page_reuse(b, 3)
        self._expect(gaps=[4])
        self.now = 11
        _drain(core.evict_device_leaf(b, is_write_back=False))
        self._expect([8], [6])
        parent = _match(core, [2, 3]).last_device_node
        _drain(core.evict_device_leaf(parent, is_write_back=False))
        self._expect([11], [2])

    def test_failed_write_back_with_pinned_host_descendant(self):
        """A refused drop keeps the parent alive, a retry only closes its pages."""
        cache, core = self._start(2)
        core.set_hicache_enabled()
        core.is_write_back = True
        parent = _insert(cache, [2, 3, 4, 5])
        self.now = 2
        child = _insert(cache, [2, 3, 4, 5, 6, 7], shared=4)
        core.record_page_reuse(child, 6)
        core.commit_backup(child, torch.tensor([100, 101]), {})
        self._expect()
        self.now = 4
        _drain(core.demote(child))
        self._expect([2], [2])
        pin = core.inc_host_lock_ref(child).to_dec_params()
        self.now = 6
        intent = _drain(core.evict_device_leaf(parent, is_write_back=True))
        self.assertIsNotNone(intent.backup_kv)
        self.assertFalse(_drain(core.drop_subtree_no_host(parent)).is_dropped)
        self._expect()
        core.dec_host_lock_ref(child, pin)
        self.now = 7
        core.record_page_reuse(parent, 2)
        self._expect(gaps=[5])
        self.now = 10
        self.assertTrue(_drain(core.drop_subtree_no_host(parent)).is_dropped)
        self._expect([10, 10], [3, 8])
        self.assertEqual(_match(core, [2, 3, 4, 5, 6, 7]).host_hit_length, 0)
        core.sanity_check([], [])

    def test_host_split_then_repeated_restore(self):
        """Ignore abandoned transfers and host time, redraw on each committed load."""
        cache, core = self._start(2, 0.5, [0.5, 0.1, 0.2, 0.8, 0.1, 0.2])
        core.set_hicache_enabled()
        tokens = [2, 3, 4, 5]
        leaf = _insert(cache, tokens)
        core.record_page_reuse(leaf, 4)
        core.commit_backup(leaf, torch.arange(100, 104), {})
        _drain(core.demote(leaf))
        self._expect([0], [0])
        self.now = 10
        head = _match(core, tokens[:2]).best_match_node
        self.assertNotEqual(head, leaf)
        for cycle in (1, 2):
            # No destination slots for the first spec. Retry much later.
            core.build_load_back_spec(leaf)
            self.now += 100
            kv, components = core.build_load_back_spec(leaf)
            self.assertEqual(kv.nodes_to_load, [head, leaf])
            core.commit_load_back(leaf, torch.arange(2, 6), kv, components)
            self.now += 2
            core.record_page_reuse(leaf, 4)
            self._expect()
            core.finish_load_back(leaf)
            self.now += 3
            core.record_page_reuse(leaf, 4)
            self._expect(gaps=[3] * cycle)
            self.now += 1
            _drain(core.demote(leaf))
            self._expect([6] * (cycle - 1), [1] * (cycle - 1))
            self.now += 2
            _drain(core.demote(head))
            self._expect([8], [3])
        _drain(core.drive_host_eviction(ComponentType.FULL, 4))
        self._expect()
        core.sanity_check([], [])

    def test_recompute_over_host_copy(self):
        """Recomputation restores a device page without a load-back transfer."""
        cache, core = self._start(2)
        core.set_hicache_enabled()
        tokens = [2, 3, 4, 5]
        leaf = _insert(cache, tokens)
        core.commit_backup(leaf, torch.arange(100, 104), {})
        self.now = 1
        core.record_page_reuse(leaf, 2)
        self.now = 4
        _drain(core.demote(leaf))
        self._expect([4, 4], [3, 4])
        self.now = 10
        restored = _insert(cache, tokens)
        self.now = 13
        core.record_page_reuse(restored, 2)
        self._expect()
        self.now = 15
        _drain(core.evict_device_leaf(restored, is_write_back=False))
        self._expect([5, 5], [2, 5])

    def test_reset_during_reuse(self):
        """Reset drops live samples but must not disable tracking on the next tree."""
        cache, core = self._start(2)
        leaf = _insert(cache, [2, 3, 4, 5])
        core.record_page_reuse(leaf, 4)
        _match(core, [2, 3])
        self.now = 9
        cache.reset()
        self._expect()
        fresh = _insert(cache, [2, 3, 4, 5])
        core.record_page_reuse(fresh, 2)
        core.record_page_reuse(fresh, 2)
        self._expect(gaps=[0])
        self.now += 1
        _drain(core.evict_device_leaf(fresh, is_write_back=False))
        self._expect([1, 1], [1, 1])


class TestPythonPageResidency(_ResidencyScenarios, CustomTestCase):
    backend = "python"


@unittest.skipUnless(sys.platform == "linux", "Rust TreeCore extension requires Linux")
class TestRustPageResidency(_ResidencyScenarios, CustomTestCase):
    backend = "rust"


class TestPageMetricsConfiguration(CustomTestCase):
    def test_invalid_sample_rates(self):
        """NaN passes separate lower and upper bound checks."""
        for rate in (
            -math.ulp(0.0),
            math.nextafter(1.0, 2.0),
            math.nan,
            math.inf,
            -math.inf,
        ):
            with self.subTest(rate=rate), self.assertRaises(ValueError):
                ServerArgs(
                    model_path="dummy",
                    device="cpu",
                    enable_metrics=True,
                    enable_kv_cache_page_metrics=True,
                    kv_cache_page_metrics_sample_rate=rate,
                ).resolve_once()

    def test_rust_request_with_session_fallback(self):
        """Metrics must reach the selected Python tree on a Rust capability fallback."""
        events = ([], [], [])

        class Collector:
            def __init__(self, labels):
                self.enabled = False

            def enable_page_metrics(self):
                self.enabled = True

            def observe_page_metrics(self, lifetimes, idle, gaps):
                if self.enabled:
                    for output, batch in zip(events, (lifetimes, idle, gaps)):
                        output.extend(batch)

        with (
            get_context().override_server_args(enable_metrics=True),
            get_parallel().override(tp_rank=0, pp_rank=0),
            patch(
                "sglang.srt.mem_cache.base_prefix_cache.resolve_collector_class",
                return_value=Collector,
            ),
        ):
            cache = _cache(
                "rust",
                2,
                enable_session_radix_cache=True,
                enable_metrics=True,
                enable_kv_cache_page_metrics=True,
                kv_cache_page_metrics_sample_rate=1.0,
            )
            self.assertIsInstance(cache.tree_core, UnifiedTreeCore)
            leaf = _insert(cache, [2, 3, 4, 5])
            cache.record_page_reuse(leaf, 4)
            cache.record_page_reuse(leaf, 3)
            _drain(cache.tree_core.evict_device_leaf(leaf, is_write_back=False))
        self.assertEqual([len(batch) for batch in events], [2, 2, 1])
        for batch in events:
            self.assertTrue(all(math.isfinite(t) and t >= 0 for t in batch))


if __name__ == "__main__":
    unittest.main()
