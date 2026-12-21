"""Shared Python and native TreeCore scenarios with a logical-page oracle."""

from array import array
from functools import partial
from types import SimpleNamespace
from unittest.mock import patch

import torch
from prometheus_client import CollectorRegistry, Counter, Histogram
from sglang.srt.managers.req import Req
from sglang.srt.managers.schedule_policies.planner import SchedulePlanner
from sglang.srt.managers.scheduler_components.prefill_admission import (
    AddReqResult,
    PrefillAdder,
)
from sglang.srt.mem_cache.base_prefix_cache import EvictParams
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.mem_cache.unified_cache.unified_tree_core import UnifiedTreeCore
from sglang.srt.observability.metrics_collector import RadixCacheMetricsCollector
from sglang.srt.runtime_context import get_parallel, restore_context, snapshot_context
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.test.kits.unified_radix_cache import fixtures
from sglang.test.kits.unified_radix_cache.config import CacheConfig
from sglang.test.kits.unified_radix_cache.mixins import UnifiedRadixCacheFixtures


class PageHistory:
    """Explicit sampled logical page numbers. No tree, allocator or sampling code."""

    def __init__(self):
        self.resident = {}
        self.lifetimes = []
        self.idle = []
        self.gaps = []

    def adopt(self, now, *sampled):
        for page in sampled:
            self.resident[page] = (now, [])

    def reuse(self, now, *consumed):
        for page in consumed:
            if page in self.resident:
                _, history = self.resident[page]
                if history:
                    self.gaps.append(now - history[-1])
                history.append(now)

    def evict(self, now):
        for start, history in self.resident.values():
            self.lifetimes.append(now - start)
            self.idle.append(now - (history[-1] if history else start))
        self.resident.clear()


class PageScenarios(UnifiedRadixCacheFixtures):
    def setUp(self):
        self.addCleanup(restore_context, snapshot_context())
        self.expected = PageHistory()
        self.actual = ([], [], [])
        self.now = 0

    def observe(self, lifetimes, idle, gaps):
        for samples, batch in zip(self.actual, (lifetimes, idle, gaps)):
            samples.extend(batch)

    def check(self):
        self.assertCountEqual(self.actual[0], self.expected.lifetimes)
        self.assertCountEqual(self.actual[1], self.expected.idle)
        self.assertCountEqual(self.actual[2], self.expected.gaps)

    def build(self, *, rate=1.0, draws=None, hicache=False, hybrid=False, events=False):
        self.cfg = (
            CacheConfig(
                page_size=4,
                components=(ComponentType.FULL, ComponentType.SWA),
                sliding_window_size=4,
            )
            if hybrid
            else CacheConfig(page_size=4)
        )
        registry = CollectorRegistry()
        params = partial(
            fixtures.CacheInitParams,
            enable_metrics=True,
            enable_kv_cache_page_metrics=True,
            kv_cache_page_metrics_sample_rate=rate,
        )
        with (
            get_parallel().override(tp_rank=0, pp_rank=0),
            patch.object(fixtures, "CacheInitParams", params),
            patch.object(
                RadixCacheMetricsCollector,
                "_counter_cls",
                staticmethod(partial(Counter, registry=registry)),
            ),
            patch.object(
                RadixCacheMetricsCollector,
                "_histogram_cls",
                staticmethod(partial(Histogram, registry=registry)),
            ),
        ):
            self.cache, self.allocator, self.pool = fixtures.build_fixture(
                self.cfg, tree_core_backend=self.backend, enable_kv_cache_events=events
            )
        self.assertEqual(torch.device(self.allocator.device).type, self.device)
        self.assertEqual(self.cache._tree_core_backend, self.backend)
        if self.backend == "rust":
            from sglang.srt.mem_cache.rust_tree_core.adapter import RustUnifiedTreeCore

            self.assertIsInstance(self.cache.tree_core, RustUnifiedTreeCore)
        else:
            self.assertIsInstance(self.cache.tree_core, UnifiedTreeCore)
        if hicache:
            self._init_hicache(self.cache)
        self.cache.tree_core.configure_page_metrics(
            rate, self.observe, clock=lambda: self.now, draws=draws
        )

    def insert(self, tokens):
        self._insert(self.cache, self.allocator, self.pool, tokens)
        return fixtures.match_prefix(self.cache, tokens).last_device_node

    def evict(self, now, tokens):
        self.now = now
        result = self.cache.evict(EvictParams(num_tokens=len(tokens)))
        self.assertEqual(result.num_tokens_evicted, len(tokens))
        self.expected.evict(now)
        self.check()

    def test_sparse_samples_survive_duplicate_and_split(self):
        self.build(rate=0.5, draws=[0.1, 0.5, 0.8, 0.2])
        tokens = self._make_seq(100, 4)
        leaf = self.insert(tokens)
        self.expected.adopt(0, 0, 3)
        self.now = 3
        self.cache.record_page_reuse(leaf, 16)
        self.expected.reuse(3, 0, 1, 2, 3)
        self.check()
        self.now = 6
        self.insert(tokens)
        self.now = 8
        split = fixtures.match_prefix(self.cache, tokens[:8])
        self.assertEqual(split.device_prefix_len, 8)
        leaf = fixtures.match_prefix(self.cache, tokens).last_device_node
        self.assertNotEqual(leaf, split.last_device_node)
        self.now = 9
        self.cache.record_page_reuse(leaf, 15)
        self.expected.reuse(9, 0, 1, 2)
        self.check()
        self.now = 12
        self.cache.record_page_reuse(leaf, 16)
        self.expected.reuse(12, 0, 1, 2, 3)
        self.check()
        self.evict(20, tokens)

    def test_reset_and_recycled_allocation_have_no_old_history(self):
        self.build()
        tokens = self._make_seq(100, 2)
        scratch = self._alloc(self.allocator, 8)
        self.allocator.free(scratch)
        self.assertEqual(
            self.cache.evict(EvictParams(num_tokens=8)).num_tokens_evicted, 0
        )
        self.check()
        self.now = 2
        node = self.insert(tokens)
        self.now = 4
        self.cache.record_page_reuse(node, 8)
        self.now = 6
        self.cache.reset()
        self.allocator.clear()
        self.check()
        self.now = 10
        node = self.insert(tokens)
        self.expected.adopt(10, 0, 1)
        self.now = 14
        self.cache.record_page_reuse(node, 7)
        self.expected.reuse(14, 0)
        self.check()
        self.evict(17, tokens)

    def request(self, rid, tokens):
        req = Req(
            rid=rid,
            origin_input_text="",
            origin_input_ids=array("q", tokens + list(range(8))),
            sampling_params=SamplingParams(temperature=0, max_new_tokens=1),
        )
        req.init_next_round_input(self.cache)
        return req

    def adder(self, chunk=None, **options):
        return PrefillAdder(
            page_size=self.cfg.page_size,
            tree_cache=self.cache,
            token_to_kv_pool_allocator=self.allocator,
            running_batch=SimpleNamespace(
                reqs=[], batch_size=lambda: 0, is_empty=lambda: True
            ),
            new_token_ratio=1.0,
            rem_input_tokens=256,
            rem_chunk_tokens=chunk,
            **options,
        )

    def admit(self, req, chunk=None):
        adder = self.adder(chunk)
        adder.add_one_req(req, has_chunked_req=False, truncation_align_size=None)
        self.assertEqual(adder.can_run_list, [req])
        return adder

    def test_only_committed_logical_requests_count(self):
        self.build()
        tokens = self._make_seq(100, 1)
        node = self.insert(tokens)
        self.expected.adopt(0, 0)
        self.now = 3
        planner = SchedulePlanner(
            policy="lpm",
            tree_cache=self.cache,
            enable_hierarchical_cache=False,
            enable_priority_scheduling=False,
            schedule_low_priority_values_first=False,
        )
        probe = Req(
            rid="probe",
            origin_input_text="",
            origin_input_ids=array("q", tokens + [1010]),
            sampling_params=SamplingParams(temperature=0, max_new_tokens=1),
        )
        planner.calc_priority([probe])
        self.assertEqual(probe.prefix_len, 4)
        self.check()
        self.now = 4
        req = self.request("first", tokens)
        self.assertEqual(req.prefix_len, 4)
        delay = SimpleNamespace(negotiate_should_allow_prefill=lambda **kwargs: False)
        deferred = self.adder(prefill_delayer_single_pass=delay)
        self.assertEqual(deferred.add_one_req(req, False, None), AddReqResult.OTHER)
        self.assertFalse(deferred.can_run_list)
        self.now = 5
        self.assertIs(self.admit(req, chunk=4).new_chunked_req, req)
        self.expected.reuse(5, 0)
        self.check()
        self.now = 7
        for _ in range(2):
            self.cache.unlock(self.cache.lock(node))
        continuation = self.adder(chunk=4)
        req.prefix_len = req.extend_end
        continuation.add_chunked_req(req, chunk_tokens=4)
        self.assertEqual(continuation.can_run_list, [req])
        self.cache.unlock(req.lock)
        self.now = 9
        req.reset_for_retract()
        req.init_next_round_input(self.cache)
        self.assertEqual(req.prefix_len, 4)
        self.admit(req)
        self.cache.unlock(req.lock)
        self.check()
        self.now = 11
        second = self.request("second", tokens)
        self.admit(second)
        self.cache.unlock(second.lock)
        self.expected.reuse(11, 0)
        self.check()
        self.evict(20, tokens)
