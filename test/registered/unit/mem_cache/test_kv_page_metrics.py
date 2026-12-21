"""KV page metric configuration and Prometheus output, using a private registry."""

import argparse
import unittest
from array import array
from functools import partial
from unittest.mock import patch

import torch
from prometheus_client import CollectorRegistry, Counter, Histogram
from sglang.srt.environ import envs
from sglang.srt.mem_cache.allocator.token import TokenToKVPoolAllocator
from sglang.srt.mem_cache.base_prefix_cache import EvictParams, InsertParams
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.observability.metrics_collector import (
    STAT_LOGGER_ROLE_RADIX_CACHE,
    RadixCacheMetricsCollector,
)
from sglang.srt.runtime_context import (
    get_observability,
    get_parallel,
    publish,
    restore_context,
    snapshot_context,
)
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.kits.unified_radix_cache import fixtures
from sglang.test.kits.unified_radix_cache.page_lifetimes import PageScenarios
from sglang.test.test_utils import CustomTestCase
from sglang.test.tree_slots import tree_slots_of

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

NAMES = (
    "sglang:kv_cache_page_lifetime_seconds",
    "sglang:kv_cache_page_idle_before_evict_seconds",
    "sglang:kv_cache_page_reuse_gap_seconds",
)
BOUNDS = (
    0.001,
    0.01,
    0.1,
    0.5,
    1,
    5,
    10,
    30,
    60,
    120,
    300,
    600,
    1800,
    3600,
    7200,
    14400,
    float("inf"),
)


def isolated_collector(registry):
    class Collector(RadixCacheMetricsCollector):
        _counter_cls = staticmethod(partial(Counter, registry=registry))
        _histogram_cls = staticmethod(partial(Histogram, registry=registry))

    return Collector


class TestPageMetrics(CustomTestCase):
    def setUp(self):
        self.addCleanup(restore_context, snapshot_context())

    def test_cli_defaults_and_rate_endpoints(self):
        parser = argparse.ArgumentParser()
        ServerArgs.add_cli_args(parser)
        base = ["--model-path", "dummy"]
        defaults = ServerArgs.from_cli_args(parser.parse_args(base))
        params = CacheInitParams(False, None, None, 1)
        for config in (defaults, params):
            self.assertFalse(config.enable_kv_cache_page_metrics)
            self.assertEqual(config.kv_cache_page_metrics_sample_rate, 0.01)
        for rate in (0, 0.25, 1):
            args = ServerArgs.from_cli_args(
                parser.parse_args(
                    base
                    + [
                        "--enable-metrics",
                        "--enable-kv-cache-page-metrics",
                        "--kv-cache-page-metrics-sample-rate",
                        str(rate),
                    ]
                )
            )
            publish(args, role="scheduler")
            self.assertTrue(get_observability().enable_kv_cache_page_metrics)
            self.assertEqual(
                get_observability().kv_cache_page_metrics_sample_rate, rate
            )

    def test_invalid_configuration_rejected_before_model_loading(self):
        for enabled, rate in [(False, 1)] + [
            (True, x)
            for x in (-0.001, 1.001, float("nan"), float("inf"), -float("inf"))
        ]:
            with (
                self.subTest(metrics=enabled, rate=rate),
                self.assertRaises(ValueError),
            ):
                ServerArgs(
                    model_path="dummy",
                    enable_metrics=enabled,
                    enable_kv_cache_page_metrics=True,
                    kv_cache_page_metrics_sample_rate=rate,
                ).resolve_once()

    def test_histogram_boundaries_and_label_cardinality(self):
        with envs.SGLANG_BUCKET_KV_CACHE_PAGE_DURATION.override(None):
            self._check_page_histograms(BOUNDS)

    def test_page_bucket_override_replaces_defaults_for_all_histograms(self):
        setting = envs.SGLANG_BUCKET_KV_CACHE_PAGE_DURATION
        with setting.override(""):
            with setting.override("0.5, 900, 5400, 28800"):
                self._check_page_histograms((0.5, 900, 5400, 28800, float("inf")))
            self._check_page_histograms(BOUNDS)

    def _check_page_histograms(self, bounds):
        registry = CollectorRegistry()
        labels = {"cache_type": "UnifiedRadixCache", "tenant": "test"}
        collector = isolated_collector(registry)(labels=labels)
        self.assertTrue(set(NAMES).isdisjoint(m.name for m in registry.collect()))
        collector.enable_page_metrics()
        long_durations = [1800, 3600, 7200, 14400, 14401]
        values = (
            [0.001, 601, *long_durations],
            [0, 1, *long_durations],
            [0.01, 0.25, 60, *long_durations],
        )
        collector.observe_page_metrics(*values)
        families = {m.name: m for m in registry.collect()}
        for name, observations in zip(NAMES, values):
            self.assertEqual(families[name].type, "histogram")
            buckets = {}
            for sample in families[name].samples:
                dimensions = dict(sample.labels)
                if sample.name == name + "_bucket":
                    buckets[float(dimensions.pop("le"))] = sample.value
                self.assertEqual(dimensions, labels)
            self.assertEqual(
                buckets, {b: sum(x <= b for x in observations) for b in bounds}
            )
            self.assertEqual(
                registry.get_sample_value(name + "_count", labels), len(observations)
            )
            self.assertAlmostEqual(
                registry.get_sample_value(name + "_sum", labels), sum(observations)
            )

    def _cycle(self, collector_cls, *, enabled, rate):
        publish(ServerArgs(model_path="dummy", tp_size=2, pp_size=3), role="scheduler")
        allocator = TokenToKVPoolAllocator(8, torch.float16, "cpu", None, False)
        params = CacheInitParams(
            disable=False,
            req_to_token_pool=ReqToTokenPool(
                size=2, row_width=8, device="cpu", enable_memory_saver=False
            ),
            token_to_kv_pool_allocator=allocator,
            page_size=1,
            tree_slots=tree_slots_of((ComponentType.FULL,)),
            tree_core_backend="python",
            enable_metrics=True,
            enable_kv_cache_page_metrics=enabled,
            kv_cache_page_metrics_sample_rate=rate,
        )
        with (
            get_parallel().override(tp_rank=1, pp_rank=2),
            get_observability().override(
                stat_loggers={STAT_LOGGER_ROLE_RADIX_CACHE: collector_cls},
                extra_metric_labels={"site": "test"},
            ),
        ):
            cache = UnifiedRadixCache(params)
            inserted = cache.insert(
                InsertParams(key=RadixKey(array("q", [4, 5])), value=allocator.alloc(2))
            )
            cache.record_page_reuse(inserted.last_device_node, 2)
            cache.record_page_reuse(inserted.last_device_node, 2)
            self.assertEqual(
                cache.evict(EvictParams(num_tokens=2)).num_tokens_evicted, 2
            )
            self.assertEqual(allocator.available_size(), 8)
            return cache.metrics_collector

    def test_cache_enablement_and_rank_labels(self):
        for enabled, rate in [(False, 1), (True, 0), (True, 1)]:
            with self.subTest(enabled=enabled, rate=rate):
                registry = CollectorRegistry()
                self._cycle(
                    isolated_collector(registry),
                    enabled=enabled,
                    rate=rate,
                )
                if not enabled or not rate:
                    names = {m.name for m in registry.collect()}
                    self.assertTrue(names.isdisjoint(NAMES))
                    continue
                labels = dict(
                    cache_type="UnifiedRadixCache",
                    tp_rank="1",
                    pp_rank="2",
                    dp_rank="0",
                    site="test",
                )
                for name in NAMES:
                    self.assertEqual(
                        registry.get_sample_value(name + "_count", labels), 2
                    )

    def test_legacy_collector_still_accounts_for_evicted_tokens(self):
        class LegacyCollector:
            def __init__(self, labels):
                self.evicted = 0

            def observe_eviction_duration(self, seconds):
                pass

            def increment_eviction_num_tokens(self, num_tokens):
                self.evicted += num_tokens

        collector = self._cycle(LegacyCollector, enabled=True, rate=1)
        self.assertEqual(collector.evicted, 2)


class TestCPUPageLifetimes(PageScenarios, CustomTestCase):
    device = "cpu"
    backend = "python"

    def build(self, **kwargs):
        with patch.object(fixtures, "get_device", return_value="cpu"):
            super().build(**kwargs)


if __name__ == "__main__":
    unittest.main()
