"""Pure-CPU unit tests for the `sglang:num_waiting_uncached_tokens` Prometheus gauge."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

from sglang.test.test_utils import (
    CustomTestCase,
    enter_scope,
    maybe_stub_sgl_kernel,
    published_topology,
)

maybe_stub_sgl_kernel()

from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.managers.scheduler_components.load_inquirer import (
    SchedulerLoadInquirer,
)
from sglang.srt.managers.scheduler_components.metrics_reporter import (
    SchedulerMetricsReporter,
)
from sglang.srt.managers.scheduler_components.request_list import ListKind
from sglang.srt.mem_cache.base_prefix_cache import CacheRequestHandle
from sglang.srt.observability.metrics_collector import (
    SchedulerMetricsCollector,
    SchedulerStats,
)
from sglang.srt.runtime_context import get_disagg


class _BoundRecordingMetric:
    def __init__(self, metric, labels):
        self.metric = metric
        self.labels = labels

    def set(self, value):
        self.metric.sets.append((self.labels, value))


class _RecordingGauge:
    def __init__(self, *args, name=None, labelnames=(), **kwargs):
        self.name = name if name is not None else args[0]
        self.labelnames = tuple(labelnames)
        self.kwargs = kwargs
        self.sets = []

    def labels(self, *values, **labels):
        if values:
            labels = dict(zip(self.labelnames, values, strict=True))
        return _BoundRecordingMetric(self, labels)


class TestWaitingUncachedTokensMetric(CustomTestCase):
    def setUp(self):
        super().setUp()
        enter_scope(self, published_topology())
        self.labels = {
            "model_name": "test-model",
            "engine_type": "unified",
            "tp_rank": "0",
            "pp_rank": "0",
            "moe_ep_rank": "0",
        }

    def _make_inquirer(
        self,
        *,
        waiting_reqs,
        chunked_req=None,
        waiting_queue_prefix_matched=True,
        recent_cache_hit_rate=0.75,
        storage_span=None,
        disaggregation_mode=DisaggregationMode.NULL,
    ):
        enter_scope(
            self, get_disagg().override(disaggregation_mode=disaggregation_mode.value)
        )
        return SchedulerLoadInquirer(
            max_total_num_tokens=1000,
            max_running_requests=10,
            pool_stats_observer=None,
            tp_worker=None,
            token_to_kv_pool_allocator=None,
            spec_algorithm=None,
            get_running_batch=None,
            get_waiting_queue=lambda: waiting_reqs,
            waiting_queue_prefix_matched=lambda: waiting_queue_prefix_matched,
            get_chunked_req=lambda: chunked_req,
            get_recent_cache_hit_rate=lambda: recent_cache_hit_rate,
            get_stats=None,
            get_request_lists=None,
            get_disagg_decode_prealloc_queue=None,
            get_spec_total_num_accept_tokens=None,
            get_spec_total_num_forward_ct=None,
            get_total_prefill_uncached_tokens=None,
            get_total_prefill_busy_us=None,
            get_decode_moment_totals=None,
            get_waiting_storage_span=Mock(return_value=storage_span),
        )

    def _make_collector_double(self):
        gauge = _RecordingGauge(
            name="sglang:num_waiting_uncached_tokens",
            labelnames=self.labels.keys(),
            multiprocess_mode="mostrecent",
        )
        collector = MagicMock()
        collector.last_log_time = 100.0
        collector.labels = self.labels
        collector.num_waiting_uncached_tokens = gauge
        collector._log_gauge.side_effect = lambda g, data: (
            SchedulerMetricsCollector._log_gauge(collector, g, data)
        )
        collector.log_num_waiting_uncached_tokens.side_effect = lambda val: (
            SchedulerMetricsCollector.log_num_waiting_uncached_tokens(collector, val)
        )
        collector.log_stats.side_effect = lambda stats: (
            SchedulerMetricsCollector.log_stats(collector, stats)
        )
        return collector, gauge

    def _make_reporter(
        self, load_inquirer, *, disaggregation_mode=DisaggregationMode.NULL
    ):
        reporter = SchedulerMetricsReporter.__new__(SchedulerMetricsReporter)
        reporter.scheduler_status_logger = None
        reporter.current_scheduler_metrics_enabled = True
        reporter._reset_device_timer_window = Mock()
        reporter._log_hicache_stats = Mock()
        reporter.stats = SchedulerStats()
        collector, gauge = self._make_collector_double()
        reporter.metrics_collector = collector
        reporter.scheduler = SimpleNamespace(
            enable_fpm=False,
            enable_priority_scheduling=False,
            disaggregation_mode=disaggregation_mode,
            running_batch=SimpleNamespace(reqs=[]),
            waiting_queue=[],
            request_lists=lambda: {kind: [] for kind in ListKind},
            load_inquirer=load_inquirer,
            kv_events_publisher=SimpleNamespace(emit_kv_metrics=Mock()),
            pool_stats_observer=SimpleNamespace(
                get_pool_stats=lambda: SimpleNamespace(
                    update_scheduler_stats=lambda stats: None
                ),
                streaming_session_count=lambda: 0,
                session_held_tokens=lambda: 0,
            ),
        )
        return reporter, collector, gauge

    def test_update_queue_stats_matches_load_inquirer_and_logs_gauge(self):
        waiting_req = SimpleNamespace(
            seqlen=100,
            num_matched_prefix_tokens=20,
            cache_request_handle=CacheRequestHandle("waiting", 0),
        )
        chunked_req = SimpleNamespace(
            seqlen=50, prefix_len=10, kv=SimpleNamespace(kv_allocated_len=10)
        )
        inquirer = self._make_inquirer(
            waiting_reqs=[waiting_req],
            chunked_req=chunked_req,
            waiting_queue_prefix_matched=True,
        )
        reporter, collector, gauge = self._make_reporter(inquirer)

        reporter._update_queue_stats(priority_enabled=False)
        self.assertEqual(reporter.stats.num_waiting_uncached_tokens, 120)

        collector.log_stats(reporter.stats)
        self.assertEqual(gauge.sets, [(self.labels, 120)])

    def test_unmatched_waiting_queue_uses_hit_rate_fallback_and_decode_is_zero(self):
        waiting_req = SimpleNamespace(
            seqlen=100,
            num_matched_prefix_tokens=0,
            cache_request_handle=CacheRequestHandle("waiting", 0),
        )
        chunked_req = SimpleNamespace(
            seqlen=50, prefix_len=10, kv=SimpleNamespace(kv_allocated_len=10)
        )
        inquirer = self._make_inquirer(
            waiting_reqs=[waiting_req],
            chunked_req=chunked_req,
            waiting_queue_prefix_matched=False,
            recent_cache_hit_rate=0.75,
        )
        reporter, _, _ = self._make_reporter(inquirer)
        reporter._update_queue_stats(priority_enabled=False)
        # 100 * (1 - 0.75) + (50 - 10) = 25 + 40 = 65
        self.assertEqual(reporter.stats.num_waiting_uncached_tokens, 65)

        decode_inquirer = self._make_inquirer(
            waiting_reqs=[waiting_req],
            chunked_req=chunked_req,
            disaggregation_mode=DisaggregationMode.DECODE,
        )
        decode_reporter, _, _ = self._make_reporter(
            decode_inquirer, disaggregation_mode=DisaggregationMode.DECODE
        )
        decode_reporter._update_queue_stats(priority_enabled=False)
        self.assertEqual(decode_reporter.stats.num_waiting_uncached_tokens, 0)

    def test_refresh_waiting_uncached_tokens_reuses_snapshot_or_falls_back(self):
        inquirer = Mock()
        inquirer.get_num_waiting_uncached_tokens.return_value = 340
        reporter, _, gauge = self._make_reporter(inquirer)

        # Reuses pre-computed LoadSnapshot count without re-walking queues.
        reporter.refresh_waiting_uncached_tokens(512)
        inquirer.get_num_waiting_uncached_tokens.assert_not_called()
        self.assertEqual(reporter.stats.num_waiting_uncached_tokens, 512)
        self.assertEqual(gauge.sets, [(self.labels, 512)])

        # Falls back to load_inquirer when snapshot is None.
        reporter.refresh_waiting_uncached_tokens(None)
        inquirer.get_num_waiting_uncached_tokens.assert_called_once_with()
        self.assertEqual(reporter.stats.num_waiting_uncached_tokens, 340)
        self.assertEqual(gauge.sets, [(self.labels, 512), (self.labels, 340)])

        # Disabled metrics reporter is a no-op.
        reporter.current_scheduler_metrics_enabled = False
        reporter.refresh_waiting_uncached_tokens(999)
        self.assertEqual(reporter.stats.num_waiting_uncached_tokens, 340)
        self.assertEqual(len(gauge.sets), 2)

    def test_idle_transition_zeroes_stale_waiting_uncached_tokens_immediately(self):
        inquirer = self._make_inquirer(waiting_reqs=[])
        reporter, _, gauge = self._make_reporter(inquirer)
        reporter.stats.num_waiting_uncached_tokens = 2048

        with (
            patch(
                "sglang.srt.managers.scheduler_components.metrics_reporter."
                "ENABLE_METRICS_DEVICE_TIMER",
                False,
            ),
            patch(
                "sglang.srt.managers.scheduler_components.metrics_reporter."
                "time.perf_counter",
                return_value=101.0,
            ),
        ):
            # Within the 30s idle window, stale waiting tokens must force publish.
            reporter._maybe_log_idle_metrics()

        self.assertEqual(reporter.stats.num_waiting_uncached_tokens, 0)
        self.assertEqual(gauge.sets, [(self.labels, 0)])


if __name__ == "__main__":
    unittest.main()
