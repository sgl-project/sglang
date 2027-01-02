"""sglang:num_waiting_uncached_tokens must match /v1/loads waiting uncached tokens across busy, idle, and stalled scheduler steps."""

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
from sglang.srt.managers.load_snapshot import LoadSnapshot
from sglang.srt.managers.scheduler import LOAD_STALL_REFRESH_S, Scheduler
from sglang.srt.managers.scheduler_components.load_inquirer import (
    SchedulerLoadInquirer,
)
from sglang.srt.managers.scheduler_components.load_publisher import (
    SchedulerLoadPublisher,
)
from sglang.srt.managers.scheduler_components.metrics_reporter import (
    SchedulerMetricsReporter,
)
from sglang.srt.managers.scheduler_components.request_list import ListKind
from sglang.srt.mem_cache.base_prefix_cache import CacheRequestHandle
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.observability.metrics_collector import SchedulerMetricsCollector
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
            get_max_running_requests=lambda: 10,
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
            get_disagg_prefill_bootstrap_queue=None,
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
        collector, gauge = self._make_collector_double()
        scheduler = SimpleNamespace(
            device="cpu",
            enable_fpm=False,
            enable_priority_scheduling=False,
            disaggregation_mode=disaggregation_mode,
            get_max_running_requests=lambda: 10,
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
        metrics_ctx = SimpleNamespace(
            enable_metrics=True,
            is_stats_logging_rank=True,
            current_scheduler_metrics_enabled=True,
        )
        with patch(
            "sglang.srt.managers.scheduler_components.metrics_reporter."
            "ENABLE_METRICS_DEVICE_TIMER",
            False,
        ):
            reporter = SchedulerMetricsReporter(
                scheduler=scheduler,
                metrics_collector_context=metrics_ctx,
                metrics_collector=collector,
            )
        reporter.scheduler_status_logger = None
        reporter._reset_device_timer_window = Mock()
        reporter._log_hicache_stats = Mock()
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

        # First value is published even when 0; duplicate steady-state value is skipped.
        reporter.refresh_waiting_uncached_tokens(0)
        reporter.refresh_waiting_uncached_tokens(0)
        inquirer.get_num_waiting_uncached_tokens.assert_not_called()
        self.assertEqual(gauge.sets, [(self.labels, 0)])

        # Reuses pre-computed LoadSnapshot count without re-walking queues and dedups.
        reporter.refresh_waiting_uncached_tokens(512)
        reporter.refresh_waiting_uncached_tokens(512)
        inquirer.get_num_waiting_uncached_tokens.assert_not_called()
        self.assertEqual(reporter.stats.num_waiting_uncached_tokens, 512)
        self.assertEqual(gauge.sets, [(self.labels, 0), (self.labels, 512)])

        # Falls back to load_inquirer when snapshot is None.
        reporter.refresh_waiting_uncached_tokens(None)
        inquirer.get_num_waiting_uncached_tokens.assert_called_once_with()
        self.assertEqual(reporter.stats.num_waiting_uncached_tokens, 340)
        self.assertEqual(
            gauge.sets,
            [(self.labels, 0), (self.labels, 512), (self.labels, 340)],
        )

        # Disabled metrics reporter is a no-op.
        reporter.current_scheduler_metrics_enabled = False
        reporter.refresh_waiting_uncached_tokens(999)
        self.assertEqual(reporter.stats.num_waiting_uncached_tokens, 340)
        self.assertEqual(len(gauge.sets), 3)

    def test_refresh_waiting_uncached_tokens_throttles_fallback_and_resyncs_after_log_stats(
        self,
    ):
        inquirer = Mock()
        inquirer.get_num_waiting_uncached_tokens.side_effect = [512, 512, 640, 0]
        reporter, _, gauge = self._make_reporter(inquirer)

        with patch(
            "sglang.srt.managers.scheduler_components.metrics_reporter.time.monotonic",
            side_effect=[10.0, 10.02, 10.06, 10.12],
        ):
            # t=10.00: initial fallback scan publishes 512.
            reporter.refresh_waiting_uncached_tokens(
                None, min_fallback_interval_s=LOAD_STALL_REFRESH_S
            )
            # t=10.02: within 50 ms window -> scan skipped.
            reporter.refresh_waiting_uncached_tokens(
                None, min_fallback_interval_s=LOAD_STALL_REFRESH_S
            )
            self.assertEqual(inquirer.get_num_waiting_uncached_tokens.call_count, 1)

            # t=10.06: past 50 ms -> scans again (still 512), gauge write skipped.
            reporter.refresh_waiting_uncached_tokens(
                None, min_fallback_interval_s=LOAD_STALL_REFRESH_S
            )
            self.assertEqual(inquirer.get_num_waiting_uncached_tokens.call_count, 2)
            self.assertEqual(gauge.sets, [(self.labels, 512)])

            # t=10.12: past 50 ms and changed to 640 -> publishes 640.
            reporter.refresh_waiting_uncached_tokens(
                None, min_fallback_interval_s=LOAD_STALL_REFRESH_S
            )
            self.assertEqual(inquirer.get_num_waiting_uncached_tokens.call_count, 3)
            self.assertEqual(gauge.sets, [(self.labels, 512), (self.labels, 640)])

        # After _maybe_log_idle_metrics publishes 0 via log_stats, returning to
        # 640 on a subsequent stall must publish 640 again instead of deduping.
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
            reporter._maybe_log_idle_metrics()

        reporter.refresh_waiting_uncached_tokens(640)
        self.assertEqual(
            gauge.sets,
            [
                (self.labels, 512),
                (self.labels, 640),
                (self.labels, 0),
                (self.labels, 640),
            ],
        )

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

    def test_update_queue_stats_reuses_passed_snapshot_without_rescanning(self):
        inquirer = Mock()
        inquirer.get_num_waiting_uncached_tokens.return_value = 999
        reporter, _, _ = self._make_reporter(inquirer)

        reporter._update_queue_stats(
            priority_enabled=False, num_waiting_uncached_tokens=777
        )
        self.assertEqual(reporter.stats.num_waiting_uncached_tokens, 777)
        inquirer.get_num_waiting_uncached_tokens.assert_not_called()

        # Zero is a valid pre-computed count and must not fall back to scanning.
        reporter._update_queue_stats(
            priority_enabled=False, num_waiting_uncached_tokens=0
        )
        self.assertEqual(reporter.stats.num_waiting_uncached_tokens, 0)
        inquirer.get_num_waiting_uncached_tokens.assert_not_called()

        # Omitting the sample falls back to load_inquirer.
        reporter._update_queue_stats(priority_enabled=False)
        self.assertEqual(reporter.stats.num_waiting_uncached_tokens, 999)
        inquirer.get_num_waiting_uncached_tokens.assert_called_once_with()

    def test_load_publisher_returns_sampled_snapshot_for_downstream_reuse(self):
        fake_socket = MagicMock()
        with patch(
            "sglang.srt.managers.scheduler_components.load_publisher._open_pub_socket",
            return_value=fake_socket,
        ):
            pub = SchedulerLoadPublisher(
                kv_events_config='{"publisher": "zmq", "endpoint": "tcp://*:5557"}',
                load_publish_endpoint="auto",
                publish_interval=1,
            )
        self.addCleanup(pub.close)
        self.assertTrue(pub.enable)

        snap = LoadSnapshot(
            num_running_reqs=1,
            num_waiting_reqs=2,
            num_used_tokens=100,
            max_total_num_tokens=1000,
            num_waiting_uncached_tokens=640,
        )
        provider = Mock(return_value=snap)

        # First call publishes and returns the sampled LoadSnapshot.
        first = pub.publish_load_stat(provider, force=True, snapshot=None)
        self.assertIs(first, snap)
        provider.assert_called_once_with()

        # Second identical call is deduped on the socket but still returns the
        # sampled LoadSnapshot so callers avoid a second queue walk.
        second = pub.publish_load_stat(provider, force=True, snapshot=None)
        self.assertIs(second, snap)
        self.assertEqual(provider.call_count, 2)
        self.assertEqual(fake_socket.send_multipart.call_count, 1)

    def test_process_batch_result_refreshes_idle_batch_and_forwards_snapshot(
        self,
    ):
        snap = LoadSnapshot(
            num_running_reqs=0,
            num_waiting_reqs=3,
            num_used_tokens=0,
            max_total_num_tokens=1000,
            num_waiting_uncached_tokens=4096,
        )
        inquirer = SimpleNamespace(
            get_loads=Mock(return_value=snap),
            get_num_waiting_uncached_tokens=Mock(return_value=777),
        )
        reporter, _collector, gauge = self._make_reporter(inquirer)

        class _BatchResultSchedulerStub:
            disaggregation_mode = Scheduler.disaggregation_mode

            def __init__(self) -> None:
                self.deferred_responses = MagicMock()
                self.scheduler_stage_metrics = None
                # Leave publish_load_snapshot returning None so the test proves
                # Scheduler reuses the snapshot returned by load_publisher.
                self.publish_load_snapshot = Mock(return_value=None)
                self.load_publisher = MagicMock()
                self.load_publisher.publish_load_stat.return_value = snap
                self.load_inquirer = inquirer
                self.batch_result_processor = MagicMock()
                self.process_batch_result_disagg_prefill = MagicMock()
                self.process_batch_result_dllm = MagicMock()
                self._on_step_processed = MagicMock()
                self.tree_cache = MagicMock()
                self._record_step_counters = MagicMock()
                self.enable_fpm = False
                self._maybe_clear_mm_inputs = MagicMock()
                self.maybe_send_health_check_signal = MagicMock()
                self.metrics_reporter = reporter

        s = _BatchResultSchedulerStub()

        # Idle batch (attention-DP collective peer) reuses snapshot to refresh gauge.
        idle_batch = SimpleNamespace(
            forward_mode=ForwardMode.IDLE,
            reqs=[],
            is_dllm=lambda: False,
            dp_balance_stats=None,
        )
        with patch("sglang.srt.managers.scheduler.flush_trace_batch"):
            Scheduler.process_batch_result(s, idle_batch, MagicMock())
        self.assertEqual(gauge.sets, [(self.labels, 4096)])
        self.assertEqual(reporter.stats.num_waiting_uncached_tokens, 4096)
        inquirer.get_num_waiting_uncached_tokens.assert_not_called()

        # Without a pre-computed snapshot, idle fallback scans are throttled to LOAD_STALL_REFRESH_S.
        s.publish_load_snapshot.return_value = None
        s.load_publisher.publish_load_stat.return_value = None
        inquirer.get_num_waiting_uncached_tokens.side_effect = [777, 888]
        with (
            patch("sglang.srt.managers.scheduler.flush_trace_batch"),
            patch(
                "sglang.srt.managers.scheduler_components.metrics_reporter.time.monotonic",
                side_effect=[
                    100.0,
                    100.0 + LOAD_STALL_REFRESH_S * 0.2,
                    100.0 + LOAD_STALL_REFRESH_S + 0.01,
                ],
            ),
        ):
            Scheduler.process_batch_result(s, idle_batch, MagicMock())
            Scheduler.process_batch_result(s, idle_batch, MagicMock())
            self.assertEqual(gauge.sets, [(self.labels, 4096), (self.labels, 777)])
            self.assertEqual(reporter.stats.num_waiting_uncached_tokens, 777)
            Scheduler.process_batch_result(s, idle_batch, MagicMock())
        self.assertEqual(
            gauge.sets,
            [(self.labels, 4096), (self.labels, 777), (self.labels, 888)],
        )
        self.assertEqual(reporter.stats.num_waiting_uncached_tokens, 888)

        # With metrics disabled, idle batch skips refresh altogether.
        s.publish_load_snapshot.return_value = snap
        s.load_publisher.publish_load_stat.return_value = snap
        reporter.current_scheduler_metrics_enabled = False
        with patch("sglang.srt.managers.scheduler.flush_trace_batch"):
            Scheduler.process_batch_result(s, idle_batch, MagicMock())
        self.assertEqual(len(gauge.sets), 3)
        self.assertEqual(reporter.stats.num_waiting_uncached_tokens, 888)

        # Extend, decode, disagg-prefill, and dLLM forward the sample directly without idle refresh.
        reporter.current_scheduler_metrics_enabled = True
        extend_batch = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            reqs=[],
            is_dllm=lambda: False,
            dp_balance_stats=None,
        )
        extend_result = MagicMock()
        with patch("sglang.srt.managers.scheduler.flush_trace_batch"):
            Scheduler.process_batch_result(s, extend_batch, extend_result)
        self.assertEqual(len(gauge.sets), 3)
        s.batch_result_processor.process_batch_result_prefill.assert_called_once_with(
            extend_batch, extend_result, num_waiting_uncached_tokens=4096
        )

        decode_batch = SimpleNamespace(
            forward_mode=ForwardMode.DECODE,
            reqs=[],
            is_dllm=lambda: False,
            dp_balance_stats=None,
        )
        decode_result = MagicMock()
        with patch("sglang.srt.managers.scheduler.flush_trace_batch"):
            Scheduler.process_batch_result(s, decode_batch, decode_result)
        self.assertEqual(len(gauge.sets), 3)
        s.batch_result_processor.process_batch_result_decode.assert_called_once_with(
            decode_batch, decode_result, num_waiting_uncached_tokens=4096
        )

        disagg_result = MagicMock()
        with (
            get_disagg().override(disaggregation_mode=DisaggregationMode.PREFILL.value),
            patch("sglang.srt.managers.scheduler.flush_trace_batch"),
        ):
            Scheduler.process_batch_result(s, extend_batch, disagg_result)
        self.assertEqual(len(gauge.sets), 3)
        s.process_batch_result_disagg_prefill.assert_called_once_with(
            extend_batch, disagg_result, num_waiting_uncached_tokens=4096
        )

        dllm_batch = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            reqs=[],
            is_dllm=lambda: True,
            dp_balance_stats=None,
        )
        dllm_result = MagicMock()
        with patch("sglang.srt.managers.scheduler.flush_trace_batch"):
            Scheduler.process_batch_result(s, dllm_batch, dllm_result)
        self.assertEqual(len(gauge.sets), 3)
        s.process_batch_result_dllm.assert_called_once_with(
            dllm_batch, dllm_result, num_waiting_uncached_tokens=4096
        )


if __name__ == "__main__":
    unittest.main()
