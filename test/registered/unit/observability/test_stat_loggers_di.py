"""Pure-CPU unit tests for ``ServerArgs.stat_loggers`` DI plumbing.

These tests cover the small, in-process pieces of the ``stat_loggers``
dependency injection feature:

* ``resolve_collector_class()`` returns the registered subclass when a role
  is present in ``stat_loggers`` and falls back to the default otherwise.
* Without any subclass override, collectors instantiate the real
  prometheus_client classes.

The full Engine-level integration test (which boots ``sgl.Engine`` and
verifies that emissions land on a FakeRayMetric-style recording double in
the scheduler subprocess) lives in
``test/registered/observability/test_metrics.py`` alongside the other
GPU-backed metrics tests.
"""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from sglang.srt.disaggregation.decode import DecodeTransferQueue
from sglang.srt.disaggregation.kv_events import KVSnapshotStats
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.managers.scheduler_components.metrics_reporter import (
    SchedulerMetricsReporter,
)
from sglang.srt.managers.scheduler_components.request_list import ListKind
from sglang.srt.mem_cache.hicache_storage import PoolName
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.observability.metrics_collector import (
    RadixCacheMetricsCollector,
    SchedulerMetricsCollector,
    SchedulerStats,
    StorageMetricsCollector,
    TokenizerMetricsCollector,
    radix_cache_metric_labels,
    resolve_collector_class,
)
from sglang.srt.runtime_context import get_context
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.test_utils import CustomTestCase


class _BoundRecordingMetric:
    def __init__(self, metric, labels):
        self.metric = metric
        self.labels = labels

    def inc(self, value=1):
        self.metric.increments.append((self.labels, value))

    def observe(self, value):
        self.metric.observations.append((self.labels, value))

    def set(self, value):
        self.metric.sets.append((self.labels, value))


class _RecordingMetric:
    """Small prometheus_client-compatible metric that preserves labels."""

    def __init__(self, *args, name=None, labelnames=(), **kwargs):
        self.name = name if name is not None else args[0]
        self.labelnames = tuple(labelnames)
        self.increments = []
        self.observations = []
        self.sets = []
        self.bound_labels = []

    def labels(self, *values, **labels):
        if values:
            labels = dict(zip(self.labelnames, values, strict=True))
        self.bound_labels.append(labels)
        return _BoundRecordingMetric(self, labels)


class _RecordingTokenizerMetricsCollector(TokenizerMetricsCollector):
    _counter_cls = _RecordingMetric
    _gauge_cls = _RecordingMetric
    _histogram_cls = _RecordingMetric


class _RecordingStorageMetricsCollector(StorageMetricsCollector):
    _counter_cls = _RecordingMetric
    _histogram_cls = _RecordingMetric


class _RecordingSchedulerMetricsCollector(SchedulerMetricsCollector):
    _counter_cls = _RecordingMetric
    _gauge_cls = _RecordingMetric
    _histogram_cls = _RecordingMetric


class _RecordingRadixCacheMetricsCollector(RadixCacheMetricsCollector):
    _counter_cls = _RecordingMetric
    _histogram_cls = _RecordingMetric


class TestResolveCollectorClass(unittest.TestCase):
    """The role table is read from the published `observability` bag."""

    def _resolve(self, role, default_cls, **fields):
        if not fields:
            return resolve_collector_class(role, default_cls)
        with get_context().override_server_args(**fields):
            return resolve_collector_class(role, default_cls)

    def test_returns_subclass_when_role_registered(self):
        class MyScheduler(SchedulerMetricsCollector):
            pass

        cls = self._resolve(
            "scheduler",
            SchedulerMetricsCollector,
            stat_loggers={"scheduler": MyScheduler},
        )
        self.assertIs(cls, MyScheduler)


class TestRadixCacheMetricLabels(unittest.TestCase):
    """Radix-cache series must stay distinct per scheduler rank: an unlabeled
    family is summed across local ranks by the multiprocess registry, which
    reported TP x the logical token count in production. The rank keys follow
    the storage collector's DP-aware convention so L2 and L3 series line up."""

    def test_labels_follow_the_storage_collector_rank_keys(self):
        parallel = SimpleNamespace(tp_rank=3, pp_rank=1, attn_tp_rank=1, attn_dp_rank=2)
        self.assertEqual(
            radix_cache_metric_labels("UnifiedRadixCache", parallel, True),
            {
                "cache_type": "UnifiedRadixCache",
                "tp_rank": 1,
                "pp_rank": 1,
                "dp_rank": 2,
            },
        )
        self.assertEqual(
            radix_cache_metric_labels("RadixCache", parallel, False),
            {"cache_type": "RadixCache", "tp_rank": 3, "pp_rank": 1, "dp_rank": 0},
        )


class TestHiCacheMetrics(unittest.TestCase):
    def test_storage_prefetch_lifecycle_metrics(self):
        labels = {"model_name": "test"}
        collector = _RecordingStorageMetricsCollector(labels=labels)

        collector.log_storage_prefetch_hit_tokens(21)
        collector.log_storage_prefetch_unfulfilled_tokens(4, "storage_transfer")
        collector.log_storage_prefetch_deferred_tokens(7, "device_capacity")

        self.assertEqual(
            collector.storage_prefetch_hit_tokens_total.increments, [(labels, 21)]
        )
        self.assertEqual(
            collector.storage_prefetch_unfulfilled_tokens_total.increments,
            [({**labels, "reason": "storage_transfer"}, 4)],
        )
        self.assertEqual(
            collector.storage_prefetch_deferred_tokens_total.increments,
            [({**labels, "reason": "device_capacity"}, 7)],
        )


class TestDeferredKVReleaseMetrics(CustomTestCase):
    def setUp(self):
        self.labels = {
            "model_name": "test",
            "engine_type": "decode",
            "tp_rank": 0,
            "pp_rank": 0,
            "moe_ep_rank": 0,
        }
        self.collector = SchedulerMetricsCollector.__new__(SchedulerMetricsCollector)
        self.collector.labels = self.labels
        self.collector.decode_deferred_kv_release_seconds = _RecordingMetric(
            name="sglang:decode_deferred_kv_release_seconds",
            labelnames=self.labels.keys(),
        )
        self.collector.decode_deferred_kv_release_total = _RecordingMetric(
            name="sglang:decode_deferred_kv_release_total",
            labelnames=list(self.labels.keys()) + ["outcome"],
        )
        self.collector.num_decode_deferred_kv_release_reqs = _RecordingMetric(
            name="sglang:num_decode_deferred_kv_release_reqs",
            labelnames=self.labels.keys(),
        )

    def test_records_duration_and_bounded_outcome(self):
        self.collector.observe_decode_deferred_kv_release(
            duration_seconds=0.25,
            outcome="drained",
        )

        self.assertEqual(
            self.collector.decode_deferred_kv_release_seconds.observations,
            [(self.labels, 0.25)],
        )
        self.assertEqual(
            self.collector.decode_deferred_kv_release_total.increments,
            [({**self.labels, "outcome": "drained"}, 1)],
        )
        with self.assertRaisesRegex(ValueError, "Invalid deferred KV release outcome"):
            self.collector.observe_decode_deferred_kv_release(
                duration_seconds=0.5,
                outcome="room-123",
            )

    def test_logs_current_deferred_release_count(self):
        queue = DecodeTransferQueue.__new__(DecodeTransferQueue)
        queue.queue = []
        queue._deferred_releases = [object(), object(), object()]
        reporter = SchedulerMetricsReporter.__new__(SchedulerMetricsReporter)
        reporter.scheduler_status_logger = None
        reporter.scheduler = SimpleNamespace(
            enable_hierarchical_cache=False,
            disaggregation_mode=DisaggregationMode.DECODE,
            get_max_running_requests=lambda: 16,
            disagg_decode_transfer_queue=queue,
            disagg_decode_prealloc_queue=SimpleNamespace(
                queue=[],
                num_tokens_pending_prealloc=0,
                pre_allocated_token_counts=lambda windows: (0, {}),
            ),
            max_total_num_tokens=1,
            running_batch=SimpleNamespace(reqs=[]),
            request_lists=lambda: {kind: [] for kind in ListKind},
            enable_fpm=False,
            enable_priority_scheduling=False,
            kv_events_publisher=SimpleNamespace(emit_kv_metrics=MagicMock()),
            pool_stats_observer=SimpleNamespace(
                get_pool_stats=lambda: SimpleNamespace(
                    update_scheduler_stats=lambda stats: None,
                    full_capacity=1,
                    windows=(),
                    target_window_stats=lambda: None,
                ),
                streaming_session_count=lambda: 0,
                session_held_tokens=lambda: 0,
            ),
        )
        reporter.stats = SchedulerStats()
        reporter.current_scheduler_metrics_enabled = True
        collector = MagicMock()
        collector.last_log_time = 0
        collector.num_decode_deferred_kv_release_reqs = (
            self.collector.num_decode_deferred_kv_release_reqs
        )
        collector.labels = self.labels
        collector.log_stats.side_effect = lambda stats: (
            SchedulerMetricsCollector.log_stats(collector, stats)
        )
        collector._log_gauge.side_effect = lambda gauge, data: (
            SchedulerMetricsCollector._log_gauge(collector, gauge, data)
        )
        reporter.metrics_collector = collector

        with (
            patch(
                "sglang.srt.managers.scheduler_components.metrics_reporter.ENABLE_METRICS_DEVICE_TIMER",
                False,
            ),
            patch(
                "sglang.srt.managers.scheduler_components.metrics_reporter.get_disagg",
                return_value=SimpleNamespace(
                    disaggregation_decode_host_receive_threshold=1
                ),
            ),
            patch(
                "sglang.srt.managers.scheduler_components.metrics_reporter.time.perf_counter",
                side_effect=[31.0, 31.0, 62.0, 62.0],
            ),
        ):
            reporter._maybe_log_idle_metrics()
            self.assertEqual(reporter.stats.num_decode_deferred_kv_release_reqs, 3)
            queue._deferred_releases.clear()
            reporter._maybe_log_idle_metrics()
            self.assertEqual(reporter.stats.num_decode_deferred_kv_release_reqs, 0)

        self.assertEqual(
            self.collector.num_decode_deferred_kv_release_reqs.sets,
            [(self.labels, 3), (self.labels, 0)],
        )

    def test_decode_report_logs_current_deferred_release_count(self):
        # Regression: report_decode_stats reads the queue in its message section
        # before the metrics block runs, so a reset inside the metrics block
        # would zero the gauge on every busy-path report.
        queue = DecodeTransferQueue.__new__(DecodeTransferQueue)
        queue.queue = []
        queue._deferred_releases = [object(), object()]
        batch = SimpleNamespace(
            reqs=[],
            seq_lens_cpu=None,
            forward_iter=1,
            dp_cooperation_info=None,
            spec_algorithm=SpeculativeAlgorithm.NONE,
        )
        reporter = SchedulerMetricsReporter.__new__(SchedulerMetricsReporter)
        reporter.scheduler = SimpleNamespace(
            enable_hierarchical_cache=False,
            disaggregation_mode=DisaggregationMode.DECODE,
            get_max_running_requests=lambda: 16,
            disagg_decode_transfer_queue=queue,
            disagg_decode_prealloc_queue=SimpleNamespace(
                queue=[],
                retracted_queue=[],
                num_tokens_pre_allocated=0,
                num_tokens_pending_prealloc=0,
                pre_allocated_token_counts=lambda windows: (0, {}),
            ),
            running_batch=batch,
            waiting_queue=[],
            request_lists=lambda: {kind: [] for kind in ListKind},
            enable_priority_scheduling=False,
            max_total_num_tokens=1,
            spec_algorithm=SimpleNamespace(is_none=lambda: True),
            pool_stats_observer=SimpleNamespace(
                get_pool_stats=lambda: SimpleNamespace(
                    get_decode_usage_msg_parts=lambda: [],
                    update_scheduler_stats=lambda stats: None,
                    full_capacity=1,
                    windows=(),
                    target_window_stats=lambda: None,
                ),
                streaming_session_count=lambda: 0,
                session_held_tokens=lambda: 0,
            ),
            kv_events_publisher=SimpleNamespace(
                emit_kv_metrics=lambda: None, publish_kv_events=lambda: None
            ),
        )
        reporter.stats = SchedulerStats()
        reporter.current_scheduler_metrics_enabled = True
        reporter.is_stats_logging_rank = False
        reporter.enable_mfu_metrics = False
        reporter.scheduler_status_logger = None
        reporter.forward_ct_decode = 0
        reporter.decode_log_interval = 1
        reporter.last_decode_stats_tic = 0.0
        reporter.num_generated_tokens = 0
        reporter.num_retracted_reqs = 0
        reporter.num_paused_reqs = 0
        reporter.fwd_occupancy = 0.0
        reporter._graph_backend_label = "cuda graph"
        reporter._calculate_utilization = lambda: None
        reporter._update_lora_metrics = lambda: None
        reporter._log_hicache_stats = lambda: None
        collector = MagicMock()
        collector.num_decode_deferred_kv_release_reqs = (
            self.collector.num_decode_deferred_kv_release_reqs
        )
        collector.labels = self.labels
        collector.log_stats.side_effect = lambda stats: (
            SchedulerMetricsCollector.log_stats(collector, stats)
        )
        collector._log_gauge.side_effect = lambda gauge, data: (
            SchedulerMetricsCollector._log_gauge(collector, gauge, data)
        )
        reporter.metrics_collector = collector

        with (
            patch(
                "sglang.srt.managers.scheduler_components.metrics_reporter.ENABLE_METRICS_DEVICE_TIMER",
                False,
            ),
            patch(
                "sglang.srt.managers.scheduler_components.metrics_reporter.RECORD_STEP_TIME",
                False,
            ),
            patch(
                "sglang.srt.managers.scheduler_components.metrics_reporter.get_disagg",
                return_value=SimpleNamespace(
                    disaggregation_decode_host_receive_threshold=1,
                    language_only=False,
                ),
            ),
            patch(
                "sglang.srt.managers.scheduler_components.metrics_reporter.time.perf_counter",
                return_value=10.0,
            ),
        ):
            reporter.report_decode_stats(can_run_cuda_graph=False, running_batch=batch)

        self.assertEqual(reporter.stats.num_decode_deferred_kv_release_reqs, 2)
        self.assertEqual(
            self.collector.num_decode_deferred_kv_release_reqs.sets,
            [(self.labels, 2)],
        )


class TestKVSnapshotMetrics(CustomTestCase):
    def setUp(self):
        self.labels = {"model_name": "test", "moe_ep_rank": 1, "dp_rank": 1}
        # The constructor also builds a GaugeHistogram and reads the schedule config,
        # which these tests do not use.
        module = "sglang.srt.observability.metrics_collector"
        schedule = SimpleNamespace(
            prefill_delayer_max_delay_passes=10,
            prefill_delayer_forward_passes_buckets=None,
            prefill_delayer_wait_seconds_buckets=None,
        )
        with (
            patch(f"{module}.GaugeHistogram"),
            patch(f"{module}.get_schedule", return_value=schedule),
        ):
            self.collector = _RecordingSchedulerMetricsCollector(
                labels=self.labels, server_args=None
            )

    @staticmethod
    def _stats(**requests):
        counts = {"ok": 0, "failed": 0, "busy": 0, "too_large": 0, "expired": 0}
        return KVSnapshotStats(
            shadow_blocks=7,
            waiting_requests=2,
            requests={**counts, **requests},
            export_durations=[0.002, 0.03],
        )

    def test_records_a_report(self):
        self.collector.observe_kv_snapshot_stats(self._stats(ok=3, expired=1))
        collector = self.collector
        self.assertEqual(
            collector.kv_events_snapshot_shadow_blocks.sets, [(self.labels, 7)]
        )
        self.assertEqual(
            collector.kv_events_snapshot_waiting_requests.sets, [(self.labels, 2)]
        )
        self.assertEqual(
            collector.kv_events_snapshot_export_duration_seconds.observations,
            [(self.labels, 0.002), (self.labels, 0.03)],
        )
        self.assertEqual(
            collector.kv_events_snapshot_requests.increments,
            [
                ({**self.labels, "status": "ok"}, 3),
                ({**self.labels, "status": "expired"}, 1),
            ],
        )

    def test_series_are_created_once(self):
        self.collector.observe_kv_snapshot_stats(self._stats())
        requests = self.collector.kv_events_snapshot_requests
        self.assertEqual(requests.name, "sglang:kv_events_snapshot_requests_total")
        self.collector.observe_kv_snapshot_stats(self._stats(busy=1))
        self.assertIs(self.collector.kv_events_snapshot_requests, requests)
        self.assertEqual(requests.increments, [({**self.labels, "status": "busy"}, 1)])


class TestRequestTimePerOutputToken(CustomTestCase):
    def _collector(self, labels):
        with get_context().override_server_args(
            prompt_tokens_buckets=None, generation_tokens_buckets=None
        ):
            return _RecordingTokenizerMetricsCollector(labels=labels)

    def _finish(self, collector, labels, **kwargs):
        collector.observe_one_finished_request(
            labels=labels,
            prompt_tokens=20,
            generation_tokens=101,
            cached_tokens=0,
            e2e_latency=2.5,
            has_grammar=False,
            **kwargs,
        )

    def test_observed_with_streaming_label(self):
        labels = {"model_name": "test"}
        collector = self._collector(labels)

        self._finish(collector, labels, is_streaming=True, time_per_output_token=0.02)
        self._finish(collector, labels, is_streaming=False, time_per_output_token=0.08)

        self.assertEqual(
            collector.histogram_request_time_per_output_token.observations,
            [
                ({**labels, "is_streaming": "true"}, 0.02),
                ({**labels, "is_streaming": "false"}, 0.08),
            ],
        )

    def test_not_observed_when_undefined(self):
        labels = {"model_name": "test"}
        collector = self._collector(labels)

        self._finish(collector, labels, time_per_output_token=None)

        self.assertEqual(
            collector.histogram_request_time_per_output_token.observations, []
        )


class TestHiCacheHostMambaStats(CustomTestCase):
    """The host Mamba pool of a hybrid-SSM model must be exported next to host KV,
    and only for models that have one: it fills long before host KV, and its
    unexported misses looked like a radix-tree bug."""

    def setUp(self):
        self.labels = {"model_name": "test"}

    def _reporter(self, entry_map):
        reporter = SchedulerMetricsReporter.__new__(SchedulerMetricsReporter)
        reporter.scheduler_status_logger = None
        tree_cache = MagicMock(spec=UnifiedRadixCache)
        tree_cache.full_kv_pool_host = SimpleNamespace(
            logical_size=1000, available_size=lambda: 400
        )
        tree_cache.host_pool_group = SimpleNamespace(entry_map=entry_map)
        reporter.scheduler = SimpleNamespace(
            enable_hierarchical_cache=True,
            tree_cache=tree_cache,
            kv_events_publisher=SimpleNamespace(emit_kv_metrics=MagicMock()),
        )
        reporter.stats = SchedulerStats()
        return reporter

    def _collector(self):
        collector = MagicMock()
        collector.labels = self.labels
        collector.enable_hierarchical_cache = True
        collector.hicache_host_mamba_used_states = _RecordingMetric(
            name="sglang:hicache_host_mamba_used_states",
            labelnames=self.labels.keys(),
        )
        collector.hicache_host_mamba_total_states = _RecordingMetric(
            name="sglang:hicache_host_mamba_total_states",
            labelnames=self.labels.keys(),
        )
        collector._log_gauge.side_effect = lambda gauge, data: (
            SchedulerMetricsCollector._log_gauge(collector, gauge, data)
        )
        return collector

    def test_reports_host_mamba_pool_next_to_host_kv(self):
        mamba_pool = SimpleNamespace(logical_size=138, available_size=lambda: 10)
        reporter = self._reporter(
            {PoolName.MAMBA: SimpleNamespace(host_pool=mamba_pool)}
        )

        reporter._log_hicache_stats()

        self.assertEqual(reporter.stats.hicache_host_used_tokens, 600)
        self.assertEqual(reporter.stats.hicache_host_total_tokens, 1000)
        self.assertEqual(reporter.stats.hicache_host_mamba_used_states, 128)
        self.assertEqual(reporter.stats.hicache_host_mamba_total_states, 138)

        collector = self._collector()
        SchedulerMetricsCollector.log_stats(collector, reporter.stats)
        self.assertEqual(
            collector.hicache_host_mamba_used_states.sets, [(self.labels, 128)]
        )
        self.assertEqual(
            collector.hicache_host_mamba_total_states.sets, [(self.labels, 138)]
        )

    def test_models_without_a_host_mamba_pool_export_no_series(self):
        reporter = self._reporter({PoolName.KV: SimpleNamespace(host_pool=None)})

        reporter._log_hicache_stats()

        self.assertEqual(reporter.stats.hicache_host_used_tokens, 600)
        self.assertEqual(reporter.stats.hicache_host_mamba_used_states, 0)
        self.assertEqual(reporter.stats.hicache_host_mamba_total_states, 0)

        collector = self._collector()
        SchedulerMetricsCollector.log_stats(collector, reporter.stats)
        self.assertEqual(collector.hicache_host_mamba_used_states.sets, [])
        self.assertEqual(collector.hicache_host_mamba_total_states.sets, [])

    def test_idle_report_refreshes_the_host_pools(self):
        # /flush_cache empties the host pools while no batch runs; the idle
        # publisher must re-read them, not republish the last batch's values.
        mamba_pool = SimpleNamespace(logical_size=138, available_size=lambda: 138)
        reporter = self._reporter(
            {PoolName.MAMBA: SimpleNamespace(host_pool=mamba_pool)}
        )
        reporter.scheduler.tree_cache.full_kv_pool_host = SimpleNamespace(
            logical_size=1000, available_size=lambda: 1000
        )
        reporter.scheduler.disaggregation_mode = DisaggregationMode.NULL
        reporter.scheduler.running_batch = SimpleNamespace(reqs=[])
        reporter.scheduler.request_lists = lambda: {kind: [] for kind in ListKind}
        reporter.scheduler.enable_fpm = False
        reporter.scheduler.enable_priority_scheduling = False
        reporter.scheduler.get_max_running_requests = lambda: 16
        reporter.scheduler.pool_stats_observer = SimpleNamespace(
            get_pool_stats=lambda: SimpleNamespace(
                update_scheduler_stats=lambda stats: None
            ),
            streaming_session_count=lambda: 0,
            session_held_tokens=lambda: 0,
        )
        reporter.current_scheduler_metrics_enabled = True
        reporter.stats.hicache_host_used_tokens = 600  # the last batch's report
        reporter.stats.hicache_host_mamba_used_states = 128
        collector = MagicMock()
        collector.last_log_time = -1e9  # past the 30 s window
        reporter.metrics_collector = collector

        with patch(
            "sglang.srt.managers.scheduler_components.metrics_reporter.ENABLE_METRICS_DEVICE_TIMER",
            False,
        ):
            reporter._maybe_log_idle_metrics()

        self.assertEqual(reporter.stats.hicache_host_used_tokens, 0)
        self.assertEqual(reporter.stats.hicache_host_mamba_used_states, 0)
        self.assertEqual(reporter.stats.hicache_host_mamba_total_states, 138)
        collector.log_stats.assert_called_once_with(reporter.stats)


class TestZeroSeededCounters(CustomTestCase):
    """Retraction/eviction counters must export a zero series from
    startup: a labelled counter with no bound label set is absent from
    /metrics, so scrapers cannot tell idle from unsupported."""

    def test_scheduler_retraction_counters_bound_at_init(self):
        labels = {"model_name": "test", "tp_rank": 0, "moe_ep_rank": 0}
        module = "sglang.srt.observability.metrics_collector"
        schedule = SimpleNamespace(
            prefill_delayer_max_delay_passes=10,
            prefill_delayer_forward_passes_buckets=None,
            prefill_delayer_wait_seconds_buckets=None,
        )
        with (
            patch(f"{module}.GaugeHistogram"),
            patch(f"{module}.get_schedule", return_value=schedule),
        ):
            collector = _RecordingSchedulerMetricsCollector(
                labels=labels, server_args=None
            )
        for counter in (
            collector.num_retracted_reqs_total,
            collector.num_retracted_input_tokens_total,
            collector.num_retracted_output_tokens_total,
            collector.num_retraction_aborted_reqs_total,
        ):
            self.assertIn(labels, counter.bound_labels)

    def test_radix_eviction_counter_bound_at_init(self):
        labels = {"cache_type": "RadixCache", "tp_rank": 0}
        collector = _RecordingRadixCacheMetricsCollector(labels=labels)
        self.assertIn(labels, collector.eviction_num_tokens.bound_labels)


if __name__ == "__main__":
    unittest.main()
