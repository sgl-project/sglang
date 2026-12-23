"""Unit tests for ReqTimeStats.

SchedulerReqTimeStats.to_output_time_stats converts perf_counter stamps to
wall-clock for the tokenizer. A field that was never stamped (0.0) must arrive
as None, not as a converted value, or "was this stamped?" checks downstream
fail. Concretely, a PD decode server never stamps prefill_finished_time
locally; if the sentinel arrived as a real stamp, first-token bookkeeping would
record ~node-uptime-sized garbage TTFT / inter-token-latency samples.

The same "was this stamped?" rule governs the gen_ai.latency.* span attrs: the
ones derived from finished_time are only emitted once it is stamped, and
set_finished_time() closes the trace root span, so they have to be derived
inside that call rather than by the caller.
"""

import pickle
import unittest
from functools import partial
from types import SimpleNamespace
from unittest import mock

import msgspec
from prometheus_client import CollectorRegistry, Histogram

import sglang.srt.observability.metrics_collector as metrics
import sglang.srt.observability.req_time_stats as rts
from sglang.srt.observability.trace import SpanAttributes
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=7, suite="base-a-test-cpu")


def _round_trip(
    time_stats: rts.SchedulerOutputTimeStats,
) -> rts.SchedulerOutputTimeStats:
    """The time stats as the tokenizer receives them over either IPC codec."""
    time_stats = pickle.loads(pickle.dumps(time_stats))
    return msgspec.msgpack.decode(
        msgspec.msgpack.encode(time_stats), type=rts.SchedulerOutputTimeStats
    )


def _meta_info(stats: rts.SchedulerReqTimeStats) -> dict:
    return _round_trip(stats.to_output_time_stats()).to_meta_info()


class TestOutputTimeStatsKeepUnsetStamps(CustomTestCase):
    def test_unset_stamp_stays_unset(self):
        stats = rts.SchedulerReqTimeStats(enable_metrics=True)
        stats.forward_entry_time = 123.456
        stats.prefill_finished_time = 0.0

        with mock.patch.object(rts, "global_diff_realtime_monotonic", 1_000_000.0):
            sent = _round_trip(stats.to_output_time_stats())

        self.assertIsNone(sent.prefill_finished_time)
        self.assertNotIn("prefill_finished_time", sent.to_meta_info())
        self.assertAlmostEqual(sent.forward_entry_time, 1_000_123.456)

    def test_metrics_disabled_still_sends_time_stats(self):
        # Scheduler timestamps are recorded for every request, so the output
        # stats are sent even when Prometheus metrics are off; only stamps
        # that were never recorded stay None.
        stats = rts.SchedulerReqTimeStats()
        stats.forward_entry_time = 123.456
        stats.prefill_finished_time = 0.0

        with mock.patch.object(rts, "global_diff_realtime_monotonic", 1_000_000.0):
            sent = _round_trip(stats.to_output_time_stats())

        self.assertAlmostEqual(sent.forward_entry_time, 1_000_123.456)
        self.assertIsNone(sent.prefill_finished_time)
        self.assertNotIn("prefill_finished_time", sent.to_meta_info())


class TestOutputMetaInfo(CustomTestCase):
    def test_first_token_latency_requires_valid_timestamps(self):
        for created, first, expected in (
            (1.0, 1.5, 0.5),
            (0.0, 1.5, None),
            (1.0, 0.0, None),
            (1.0, 1.0, None),
            (1.0, 0.5, None),
        ):
            with self.subTest(created=created, first=first):
                stats = rts.APIServerReqTimeStats()
                stats.created_time = created
                stats.first_token_time = first
                meta_info = stats.convert_to_output_meta_info()
                if expected is None:
                    self.assertNotIn("first_token_latency", meta_info)
                else:
                    self.assertAlmostEqual(meta_info["first_token_latency"], expected)

    def test_tpot_excludes_first_token_from_denominator(self):
        stats = rts.APIServerReqTimeStats()
        stats.created_time = 1.0
        stats.first_token_time = 1.5
        stats.finished_time = 3.5
        # 101 completion tokens, 100 of them in the 2.0s decode interval.
        self.assertAlmostEqual(stats.get_time_per_output_token(101), 0.02)
        self.assertAlmostEqual(stats.get_decode_throughput(101), 50.0)
        meta_info = stats.convert_to_output_meta_info(completion_tokens=101)
        self.assertAlmostEqual(meta_info["decode_throughput"], 50.0)

    def test_tpot_undefined_cases(self):
        for first, finished, completion_tokens in (
            # Single-batch finish: first token stamped in the same batch.
            (3.5, 3.5, 40),
            # First token never stamped.
            (0.0, 3.5, 40),
            # One or zero output tokens: no decode interval to measure.
            (1.5, 3.5, 1),
            (1.5, 3.5, 0),
        ):
            with self.subTest(
                first=first, finished=finished, completion_tokens=completion_tokens
            ):
                stats = rts.APIServerReqTimeStats()
                stats.created_time = 1.0
                stats.first_token_time = first
                stats.finished_time = finished
                self.assertIsNone(stats.get_time_per_output_token(completion_tokens))
                self.assertIsNone(stats.get_decode_throughput(completion_tokens))
                meta_info = stats.convert_to_output_meta_info(
                    completion_tokens=completion_tokens
                )
                self.assertNotIn("decode_throughput", meta_info)


class TestConvertToGenAiSpanAttrs(CustomTestCase):
    def _stats_after_first_token(self) -> rts.APIServerReqTimeStats:
        stats = rts.APIServerReqTimeStats()
        stats.created_time = 1.0
        stats.api_server_dispatch_finish_time = 1.1
        stats.first_token_time = 1.5
        return stats

    def test_prefill_without_finished_time_omits_e2e_and_decode(self):
        attrs = self._stats_after_first_token().convert_to_gen_ai_span_attrs()
        self.assertIn(SpanAttributes.GEN_AI_LATENCY_TIME_IN_MODEL_PREFILL, attrs)
        self.assertIn(SpanAttributes.GEN_AI_LATENCY_TIME_TO_FIRST_TOKEN, attrs)
        self.assertNotIn(SpanAttributes.GEN_AI_LATENCY_E2E, attrs)
        self.assertNotIn(SpanAttributes.GEN_AI_LATENCY_TIME_IN_MODEL_DECODE, attrs)
        self.assertNotIn(SpanAttributes.GEN_AI_LATENCY_TIME_IN_MODEL_INFERENCE, attrs)

    def test_finished_time_populates_e2e_and_decode(self):
        stats = self._stats_after_first_token()
        stats.finished_time = 2.0
        attrs = stats.convert_to_gen_ai_span_attrs()
        self.assertAlmostEqual(attrs[SpanAttributes.GEN_AI_LATENCY_E2E], 1.0)
        self.assertAlmostEqual(
            attrs[SpanAttributes.GEN_AI_LATENCY_TIME_IN_MODEL_DECODE], 0.5
        )
        self.assertAlmostEqual(
            attrs[SpanAttributes.GEN_AI_LATENCY_TIME_IN_MODEL_PREFILL], 0.4
        )
        self.assertAlmostEqual(
            attrs[SpanAttributes.GEN_AI_LATENCY_TIME_IN_MODEL_INFERENCE], 0.9
        )


class TestInitTraceCtx(CustomTestCase):
    def test_health_checks_are_not_traced(self):
        """In sync and async tracing alike, a health check gets no trace
        context and a normal request gets the one of the mode in use."""
        for async_tracing, matching_name, other_name in (
            (False, "TraceReqContext", "TraceReqContextAsync"),
            (True, "TraceReqContextAsync", "TraceReqContext"),
        ):
            with (
                self.subTest(async_tracing=async_tracing),
                mock.patch.object(
                    rts, "is_async_tracing_available", return_value=async_tracing
                ),
                mock.patch.object(rts, matching_name) as matching,
                mock.patch.object(rts, other_name) as other,
            ):
                stats = rts.APIServerReqTimeStats()
                stats.init_trace_ctx(rid="HEALTH_CHECK_1f2e", bootstrap_room=None)
                self.assertIsInstance(stats.trace_ctx, rts.TraceNullContext)
                matching.assert_not_called()
                other.assert_not_called()

                stats.init_trace_ctx(rid="req-1", bootstrap_room=None)
                self.assertIs(stats.trace_ctx, matching.return_value)
                other.assert_not_called()


class TestSetFinishedTimeSpanAttrs(CustomTestCase):
    def _tracing_stats(self) -> rts.APIServerReqTimeStats:
        stats = rts.APIServerReqTimeStats()
        stats.trace_ctx = mock.MagicMock()
        stats.trace_ctx.tracing_enable = True
        return stats

    def test_caller_attrs_not_mutated(self):
        stats = self._tracing_stats()
        stats.created_time = 1.0
        caller_attrs = {"gen_ai.request.id": "rid-1"}

        stats.set_finished_time(ts=2.0, span_attrs=caller_attrs)

        self.assertEqual(caller_attrs, {"gen_ai.request.id": "rid-1"})


class TestDecodeLoopTraceLimit(CustomTestCase):
    def setUp(self):
        limit = mock.patch.object(rts, "SGLANG_TRACE_DECODE_MAX_STEPS", 10)
        limit.start()
        self.addCleanup(limit.stop)

    def _stats(self, context_cls=rts.TraceReqContext):
        ctx = mock.MagicMock(spec=context_cls)
        ctx.tracing_enable = True
        ctx.trace_level = 3
        return rts.SchedulerReqTimeStats(trace_ctx=ctx, last_prefill_finished_time=1.0)

    def _decode_slices(self, stats):
        return [
            call.args[0]
            for call in stats.trace_ctx.trace_slice.call_args_list
            if call.args[0].slice_name == rts.RequestStage.DECODE_LOOP.stage_name
        ]

    def test_default_traces_every_step(self):
        self.assertEqual(rts.envs.SGLANG_TRACE_DECODE_MAX_STEPS.default, -1)
        self.assertEqual(rts.RequestStage.DECODE_LOOP.level, 3)
        with mock.patch.object(
            rts,
            "SGLANG_TRACE_DECODE_MAX_STEPS",
            rts.envs.SGLANG_TRACE_DECODE_MAX_STEPS.default,
        ):
            stats = self._stats()
            for i in range(12):
                stats.set_last_decode_finish_time(ts=2.0 + i)
            slices = self._decode_slices(stats)
        self.assertEqual([s.attrs["decode_ct"] for s in slices], list(range(12)))

    def test_limit_sync_and_async(self):
        for context_cls in (rts.TraceReqContext, rts.TraceReqContextAsync):
            with self.subTest(context=context_cls.__name__):
                stats = self._stats(context_cls=context_cls)
                for i in range(12):
                    stats.set_last_decode_finish_time(ts=2.0 + i)
                slices = self._decode_slices(stats)
                self.assertEqual(
                    [s.attrs["decode_ct"] for s in slices], list(range(10))
                )
                self.assertTrue(all(s.level == 3 for s in slices))
                for i, span in enumerate(slices):
                    self.assertEqual(
                        span.start_time_ns, rts.convert_time_to_realtime_ns(1.0 + i)
                    )
                    self.assertEqual(
                        span.end_time_ns, rts.convert_time_to_realtime_ns(2.0 + i)
                    )
                self.assertEqual(stats.decode_ct, 12)
                self.assertEqual(stats.last_decode_finish_time, 13.0)

    def test_configured_limits(self):
        # A negative limit traces every decode step (the default behavior).
        for limit, expected in ((-1, 12), (0, 0), (1, 1), (3, 3), (20, 12)):
            with (
                self.subTest(limit=limit),
                mock.patch.object(rts, "SGLANG_TRACE_DECODE_MAX_STEPS", limit),
            ):
                stats = self._stats()
                for i in range(12):
                    stats.set_last_scheduled_time(rts.ForwardMode.DECODE, ts=1.5 + i)
                    stats.set_last_decode_finish_time(ts=2.0 + i)
                self.assertEqual(len(self._decode_slices(stats)), expected)
                self.assertEqual(stats.trace_ctx.trace_event.call_count, expected)
                self.assertEqual(stats.decode_ct, 12)
                self.assertEqual(stats.last_decode_scheduled_time, 12.5)
                self.assertEqual(stats.last_decode_finish_time, 13.0)

                for mode in (rts.ForwardMode.EXTEND, rts.ForwardMode.PREBUILT):
                    stats.set_last_scheduled_time(mode, ts=14.0)
                self.assertEqual(stats.trace_ctx.trace_event.call_count, expected + 2)

    def test_requests_have_independent_limits(self):
        long_request = self._stats()
        short_request = self._stats()
        for i in range(15):
            long_request.set_last_decode_finish_time(ts=2.0 + i)
            if i < 4:
                short_request.set_last_decode_finish_time(ts=2.0 + i)
        self.assertEqual(len(self._decode_slices(long_request)), 10)
        self.assertEqual(len(self._decode_slices(short_request)), 4)

    def test_retract_preserves_limit_and_other_slices(self):
        with mock.patch.object(rts, "SGLANG_TRACE_DECODE_MAX_STEPS", 3):
            stats = self._stats()
            stats.set_last_decode_finish_time(ts=2.0)
            stats.set_last_decode_finish_time(ts=3.0)
            stats.set_retract_time(ts=4.0)
            stats.last_prefill_finished_time = 5.0
            stats.set_last_decode_finish_time(ts=6.0)
            stats.set_last_decode_finish_time(ts=7.0)
            slices = self._decode_slices(stats)
            self.assertEqual([s.attrs["decode_ct"] for s in slices], [0, 1, 2])
            self.assertEqual(
                slices[-1].start_time_ns, rts.convert_time_to_realtime_ns(5.0)
            )
            self.assertEqual(stats.decode_ct, 4)
            self.assertEqual(stats.last_decode_finish_time, 7.0)
            stats.trace_slice(rts.RequestStage.DECODE_FORWARD, 1.0, 7.0)
            self.assertEqual(
                stats.trace_ctx.trace_slice.call_args.args[0].slice_name,
                rts.RequestStage.DECODE_FORWARD.stage_name,
            )

    def test_prefill_and_prebuilt_do_not_consume_limit(self):
        for disagg_mode in (rts.DisaggregationMode.NULL, rts.DisaggregationMode.DECODE):
            with self.subTest(disagg_mode=disagg_mode):
                stats = self._stats()
                stats.disagg_mode = disagg_mode
                stats.last_forward_entry_time = 1.0
                stats.set_last_chunked_prefill_finish_time(ts=2.0)
                stats.set_prefill_finished_time(ts=3.0)
                if disagg_mode == rts.DisaggregationMode.DECODE:
                    stats.set_decode_prebuilt_finish_time(ts=3.0)
                self.assertEqual(stats.decode_ct, 0)
                stats.set_last_decode_finish_time(ts=4.0)
                slices = self._decode_slices(stats)
                self.assertEqual(len(slices), 1)
                self.assertEqual(slices[0].attrs["decode_ct"], 0)
                self.assertEqual(
                    slices[0].start_time_ns, rts.convert_time_to_realtime_ns(3.0)
                )

    def test_metrics_unaffected_by_limit(self):
        for limit in (0, 3):
            with (
                self.subTest(limit=limit),
                mock.patch.object(rts, "SGLANG_TRACE_DECODE_MAX_STEPS", limit),
            ):
                collector = mock.MagicMock()
                stats = rts.SchedulerReqTimeStats(
                    enable_metrics=True, metrics_collector=collector
                )
                for i in range(12):
                    stats.set_last_decode_finish_time(ts=2.0 + i)
                self.assertEqual(stats.last_decode_finish_time, 13.0)
                self.assertEqual(stats.decode_ct, 12)
                self.assertFalse(stats.trace_ctx.tracing_enable)


class TestQueueTimeAcrossRetraction(CustomTestCase):
    """A retracted request re-enters the waiting queue after its first forward.

    queue_time must be the total time spent waiting across every entry. It used
    to be first-forward minus the latest queue entry, which went negative.
    """

    T0 = 1000.0

    def _stats(self, disagg_mode=rts.DisaggregationMode.NULL):
        stats = rts.SchedulerReqTimeStats(disagg_mode=disagg_mode)
        stats.enable_metrics = True
        stats.metrics_collector = mock.MagicMock()
        return stats

    def _retract_once(self, stats, forward_calls=(0.10,), readmit_calls=(1.50,)):
        # waits: [0.00, 0.10) before the first forward, [1.00, 1.50) after retraction
        stats.set_wait_queue_entry_time(self.T0 + 0.00)
        for dt in forward_calls:
            stats.set_forward_entry_time(self.T0 + dt)
        stats.set_wait_queue_entry_time(self.T0 + 1.00)
        for dt in readmit_calls:
            stats.set_forward_entry_time(self.T0 + dt)
        stats.set_completion_time(self.T0 + 2.00)

    def test_retracted_request_reports_total_queue_time(self):
        stats = self._stats()
        self._retract_once(stats)

        self.assertAlmostEqual(_meta_info(stats)["queue_time"], 0.6)
        with mock.patch.object(rts, "SGLANG_TEST_REQUEST_TIME_STATS", True):
            self.assertIn("queue_duration=600.00ms", stats.convert_to_duration())

    def test_prefill_chunks_do_not_extend_queue_time(self):
        stats = self._stats()
        self._retract_once(
            stats, forward_calls=(0.10, 0.30, 0.50), readmit_calls=(1.50, 1.70)
        )

        self.assertAlmostEqual(stats.get_queueing_time(), 0.6)

    def test_queue_time_histogram_keeps_one_first_wait_sample(self):
        stats = self._stats()
        self._retract_once(stats)

        stats.metrics_collector.observe_queue_time.assert_called_once()
        (sample,) = stats.metrics_collector.observe_queue_time.call_args.args
        self.assertAlmostEqual(sample, 0.1)

    def test_decode_rebootstrap_counts_both_waits(self):
        stats = self._stats(disagg_mode=rts.DisaggregationMode.DECODE)
        stats.set_wait_queue_entry_time(self.T0 + 0.00)
        stats.set_forward_entry_time(self.T0 + 0.10)
        # held for re-bootstrap: not in the waiting queue until [1.00, 1.25)
        stats.set_retract_time(self.T0 + 0.50)
        stats.set_wait_queue_entry_time(self.T0 + 1.00)
        stats.set_forward_entry_time(self.T0 + 1.25)
        stats.set_quick_finish_time(self.T0 + 1.30)

        self.assertAlmostEqual(stats.get_queueing_time(), 0.35)

    def test_decode_rebootstrap_keeps_first_token_time(self):
        """A rebootstrapped decode request re-runs the prebuilt step; the first
        token's time must not move to the resume, but the decode-loop base must."""
        stats = self._stats(disagg_mode=rts.DisaggregationMode.DECODE)
        stats.set_decode_prebuilt_finish_time(self.T0 + 0.10)
        stats.set_retract_time(self.T0 + 0.50)
        stats.set_decode_prebuilt_finish_time(self.T0 + 1.25)

        sent = _round_trip(stats.to_output_time_stats())
        self.assertAlmostEqual(
            sent.decode_prebuilt_finish_time,
            rts.convert_time_to_realtime(self.T0 + 0.10),
        )
        with mock.patch.object(stats, "trace_slice") as trace_slice:
            stats.set_last_decode_finish_time(self.T0 + 1.30)
        trace_slice.assert_called_once_with(
            rts.RequestStage.DECODE_LOOP, self.T0 + 1.25, self.T0 + 1.30, mock.ANY
        )

    def test_prefill_retry_reset_discards_earlier_attempt_waits(self):
        stats = self._stats(disagg_mode=rts.DisaggregationMode.PREFILL)
        stats.set_wait_queue_entry_time(self.T0 + 0.00)
        stats.set_forward_entry_time(self.T0 + 0.30)
        stats.reset_prefill_retry_time()
        stats.set_wait_queue_entry_time(self.T0 + 1.00)
        stats.set_forward_entry_time(self.T0 + 1.20)

        self.assertAlmostEqual(stats.get_queueing_time(), 0.2)


class TestKVFetchTiming(CustomTestCase):
    def _stats(self, **kwargs):
        return rts.SchedulerReqTimeStats(
            enable_metrics=True, metrics_collector=mock.Mock(), **kwargs
        )

    def test_decode_uses_metadata_send_not_transfer_queue_entry(self):
        registry = CollectorRegistry()

        class Collector(metrics.SchedulerMetricsCollector):
            _counter_cls = _gauge_cls = _summary_cls = mock.MagicMock()
            _histogram_cls = partial(Histogram, registry=registry)

        base_labels = {"model_name": "test", "moe_ep_rank": "0"}
        with (
            mock.patch.object(metrics, "GaugeHistogram"),
            mock.patch.object(metrics, "get_schedule") as schedule,
        ):
            schedule.return_value.prefill_delayer_max_delay_passes = 10
            collector = Collector(labels=base_labels, server_args=None)
        stats = rts.SchedulerReqTimeStats(disagg_mode=rts.DisaggregationMode.DECODE)
        stats.set_metrics_collector(collector)
        stats.set_decode_prealloc_queue_entry_time(100.0)
        stats.set_decode_transfer_queue_entry_time(101.0)
        stats.set_decode_kv_fetch_start(103.0)
        stats.set_wait_queue_entry_time(105.0)
        with mock.patch.object(metrics, "is_scheduler_io_rank", return_value=True):
            stats.set_forward_entry_time(112.0)
        stats.set_forward_entry_time(113.0)
        stats.set_wait_queue_entry_time(114.0)
        stats.set_forward_entry_time(115.0)
        with mock.patch.object(metrics, "is_scheduler_io_rank", return_value=False):
            collector.observe_kv_fetch("pd", 3.0, 2.0, 7.0)

        name = "sglang:kv_fetch_stage_duration_seconds"
        for stage, duration in (
            ("waiting_to_start", 3.0),
            ("in_progress", 2.0),
            ("completed_waiting", 7.0),
        ):
            labels = {**base_labels, "source": "pd", "stage": stage}
            self.assertEqual(registry.get_sample_value(name + "_count", labels), 1)
            self.assertEqual(registry.get_sample_value(name + "_sum", labels), duration)
            self.assertEqual(
                registry.get_sample_value(name + "_bucket", {**labels, "le": "+Inf"}), 1
            )

    def test_only_complete_fetch_before_first_admission_counts(self):
        for scenario in ("local", "miss", "failed", "reset", "out_of_order"):
            with self.subTest(scenario=scenario):
                stats = self._stats()
                if scenario != "local":
                    fetch = stats.new_kv_fetch("hicache")
                    if scenario != "miss":
                        fetch.matched_at = 100.0
                        fetch.started_at = 101.0
                    if scenario == "reset":
                        fetch.ready_at = 102.0
                        stats.reset_prefill_retry_time()
                    if scenario == "out_of_order":
                        fetch.ready_at = 99.0
                stats.set_wait_queue_entry_time(100.0)
                stats.set_forward_entry_time(105.0)
                stats.metrics_collector.observe_kv_fetch.assert_not_called()
        self.assertIsNone(rts.SchedulerReqTimeStats().new_kv_fetch("hicache"))

    def test_capacity_retry_preserves_hit_but_prefill_retry_cannot_report_twice(self):
        stats = self._stats(disagg_mode=rts.DisaggregationMode.PREFILL)
        stats.set_wait_queue_entry_time(99.0)
        first = stats.new_kv_fetch("hicache")
        first.matched_at = 100.0
        retry = stats.new_kv_fetch("hicache", retry_hit=True)
        retry.started_at = 104.0
        retry.ready_at = 105.0
        first.ready_at = 106.0
        stats.set_forward_entry_time(108.0)
        stats.reset_prefill_retry_time()
        self.assertIsNone(stats.new_kv_fetch("hicache"))
        stats.set_wait_queue_entry_time(109.0)
        stats.set_forward_entry_time(110.0)
        self.assertEqual(
            stats.metrics_collector.observe_kv_fetch.call_args_list,
            [mock.call("hicache", 4.0, 1.0, 3.0)],
        )


class TestStorageAdmissionWait(CustomTestCase):
    def _stats(self):
        stats = rts.SchedulerReqTimeStats(
            enable_metrics=True, metrics_collector=mock.MagicMock()
        )
        stats.set_wait_queue_entry_time(100.0)
        return stats

    def test_blocked_polls_accumulate_wait_episodes(self):
        stats = self._stats()
        for observe, output_key in (
            (stats.observe_storage_prefetch_ready, "storage_prefetch_wait"),
            (stats.observe_storage_staging_ready, "storage_staging_wait"),
        ):
            with (
                self.subTest(gate=output_key),
                mock.patch.object(rts.time, "perf_counter") as clock,
            ):
                for ts, ready in (
                    (100.0, True),
                    (100.1, False),
                    (100.15, False),
                    (100.2, False),
                    (100.3, True),
                    (100.4, True),
                    (100.5, False),
                    (100.6, True),
                ):
                    clock.return_value = ts
                    observe(ready)
                    if not ready:
                        self.assertNotIn(output_key, _meta_info(stats))
                self.assertAlmostEqual(_meta_info(stats)[output_key], 0.3)

    def test_zero_and_open_intervals_survive_serialization(self):
        stats = self._stats()
        stats.observe_storage_prefetch_ready(True)
        stats.observe_storage_staging_ready(True)
        zero = _meta_info(stats)
        self.assertEqual(zero["storage_prefetch_wait"], 0.0)
        self.assertEqual(zero["storage_staging_wait"], 0.0)

        with mock.patch.object(rts.time, "perf_counter", return_value=100.1):
            stats.observe_storage_prefetch_ready(False)
            stats.observe_storage_staging_ready(False)
        incomplete = _meta_info(stats)
        self.assertNotIn("storage_prefetch_wait", incomplete)
        self.assertNotIn("storage_staging_wait", incomplete)

    def test_overlap_retraction_and_retry(self):
        stats = self._stats()
        with mock.patch.object(
            rts.time, "perf_counter", side_effect=[100.1, 100.2, 100.4, 100.5]
        ):
            stats.observe_storage_staging_ready(False)
            stats.observe_storage_prefetch_ready(False)
            stats.observe_storage_prefetch_ready(True)
            stats.observe_storage_staging_ready(True)
        stats.set_forward_entry_time(100.6)
        stats.set_wait_queue_entry_time(101.0)
        with mock.patch.object(rts.time, "perf_counter", side_effect=[101.1, 101.4]):
            stats.observe_storage_prefetch_ready(False)
            stats.observe_storage_prefetch_ready(True)
        stats.set_forward_entry_time(101.5)

        meta = _meta_info(stats)
        self.assertAlmostEqual(meta["storage_prefetch_wait"], 0.5)
        self.assertAlmostEqual(meta["storage_staging_wait"], 0.4)
        self.assertAlmostEqual(meta["queue_time"], 1.1)

        with mock.patch.object(rts.time, "perf_counter", return_value=102.0):
            stats.observe_storage_staging_ready(False)
        stats.reset_prefill_retry_time()
        stats.set_wait_queue_entry_time(103.0)
        meta = _meta_info(stats)
        self.assertEqual(meta["storage_prefetch_wait"], 0.0)
        self.assertEqual(meta["storage_staging_wait"], 0.0)

    def test_metrics_disabled_and_decode_do_not_record_local_prefetch(self):
        for stats in (
            rts.SchedulerReqTimeStats(),
            rts.SchedulerReqTimeStats(
                enable_metrics=True,
                metrics_collector=mock.MagicMock(),
                disagg_mode=rts.DisaggregationMode.DECODE,
            ),
        ):
            stats.set_wait_queue_entry_time(100.0)
            stats.observe_storage_prefetch_ready(False)
            stats.observe_storage_prefetch_ready(True)
            stats.observe_storage_staging_ready(False)
            stats.observe_storage_staging_ready(True)
            self.assertIsNone(stats.storage_prefetch_wait_s)
            self.assertIsNone(stats.storage_staging_wait_s)


class TestPrefillAdmissionTrace(CustomTestCase):
    def test_first_occurrence_of_each_reason_has_own_snapshot(self):
        ctx = SimpleNamespace(tracing_enable=True, trace_event=mock.Mock())
        stats = rts.SchedulerReqTimeStats(trace_ctx=ctx)
        stats.record_admission_wait("prefill_input_budget", remaining_input_tokens=20)
        stats.record_admission_wait("prefill_input_budget", remaining_input_tokens=10)
        stats.record_admission_wait("prefill_max_requests", max_requests=2)
        self.assertEqual(ctx.trace_event.call_count, 2)
        first = ctx.trace_event.call_args_list[0].args
        self.assertEqual(first[0], "try_schedule")
        self.assertEqual(first[1], 4)
        self.assertEqual(
            first[3],
            {"reason": "prefill_input_budget", "remaining_input_tokens": 20},
        )
        second = ctx.trace_event.call_args_list[1].args
        self.assertEqual(
            second[3],
            {"reason": "prefill_max_requests", "max_requests": 2},
        )

    def test_disabled_trace_ctx_has_no_state_or_events(self):
        ctx = SimpleNamespace(tracing_enable=False, trace_event=mock.Mock())
        stats_disabled = rts.SchedulerReqTimeStats(trace_ctx=ctx)
        stats_disabled.record_admission_wait("prefill_max_requests", max_requests=1)
        ctx.trace_event.assert_not_called()
        self.assertIsNone(stats_disabled._prefill_admission_reasons)

        stats_null = rts.SchedulerReqTimeStats()
        stats_null.record_admission_wait("prefill_max_requests", max_requests=1)
        self.assertIsNone(stats_null._prefill_admission_reasons)

    def test_post_forward_skipped_until_retry_reset(self):
        ctx = mock.MagicMock(tracing_enable=True)
        stats = rts.SchedulerReqTimeStats(trace_ctx=ctx)
        stats.set_wait_queue_entry_time(10.0)
        stats.record_admission_wait("prefill_input_budget", remaining_input_tokens=10)
        stats.set_forward_entry_time(12.0)
        stats.record_admission_wait("prefill_max_requests", max_requests=1)
        self.assertEqual(ctx.trace_event.call_count, 1)

        stats.reset_prefill_retry_time()
        stats.set_wait_queue_entry_time(20.0)
        stats.record_admission_wait("prefill_input_budget", remaining_input_tokens=5)
        self.assertEqual(ctx.trace_event.call_count, 2)
        self.assertEqual(ctx.trace_event.call_args.args[3]["remaining_input_tokens"], 5)

    def test_try_schedule_attaches_to_prefill_waiting_and_respects_trace_level(self):
        try:
            from opentelemetry import trace
            from opentelemetry.sdk.trace import TracerProvider
            from opentelemetry.sdk.trace.export import SimpleSpanProcessor
            from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
                InMemorySpanExporter,
            )
        except ImportError:
            self.skipTest("OpenTelemetry SDK not installed")

        from sglang.srt.observability import trace as implementation

        for level in (3, 4):
            with self.subTest(level=level):
                exporter = InMemorySpanExporter()
                provider = TracerProvider()
                provider.add_span_processor(SimpleSpanProcessor(exporter))
                tracer = provider.get_tracer("admission-test")
                parent = tracer.start_span("scheduler-thread")
                with mock.patch.object(
                    implementation, "opentelemetry_initialized", True
                ):
                    ctx = implementation.TraceReqContext("req", trace_level=level)
                ctx.root_span_context = trace.set_span_in_context(parent)
                ctx.thread_context = SimpleNamespace(
                    thread_span=parent, cur_slice_stack=[]
                )
                stats = rts.SchedulerReqTimeStats(enable_metrics=False, trace_ctx=ctx)
                stats.scheduler_recv_time = 9.0
                try:
                    with (
                        mock.patch.object(implementation, "tracer", tracer),
                        mock.patch.object(
                            rts, "global_diff_realtime_monotonic", 1000.0
                        ),
                    ):
                        stats.set_wait_queue_entry_time(10.0)
                        with mock.patch.object(
                            rts.time, "perf_counter", return_value=11.0
                        ):
                            stats.record_admission_wait(
                                "prefill_input_budget",
                                input_tokens=12,
                                remaining_input_tokens=10,
                            )
                        stats.set_forward_entry_time(12.0)
                        stats.set_prefill_finished_time(13.0)
                        # Retract and re-queue: must not emit a floating event.
                        stats.set_wait_queue_entry_time(15.0)
                        with mock.patch.object(
                            rts.time, "perf_counter", return_value=16.0
                        ):
                            stats.record_admission_wait(
                                "prefill_max_requests", max_requests=1
                            )
                        stats.set_forward_entry_time(17.0)
                        stats.set_completion_time(18.0)

                    spans = {s.name: s for s in exporter.get_finished_spans()}
                    self.assertIn("prefill_waiting", spans)
                    waiting_span = spans["prefill_waiting"]
                    if level >= 4:
                        self.assertEqual(len(waiting_span.events), 1)
                        event = waiting_span.events[0]
                        self.assertEqual(event.name, "try_schedule")
                        self.assertEqual(
                            event.attributes["reason"], "prefill_input_budget"
                        )
                        self.assertEqual(event.attributes["remaining_input_tokens"], 10)
                        self.assertGreaterEqual(
                            event.timestamp, waiting_span.start_time
                        )
                        self.assertLess(event.timestamp, waiting_span.end_time)
                    else:
                        self.assertEqual(len(waiting_span.events), 0)
                    self.assertIn("prefill_forward", spans)
                    self.assertEqual(
                        [e.name for e in spans["prefill_forward"].events], []
                    )
                    self.assertEqual([e.name for e in parent.events], ["retract"])
                    self.assertEqual(ctx.events_cache, [])
                finally:
                    ctx.tracing_enable = False
                    if parent.is_recording():
                        parent.end()
                    provider.shutdown()

    def test_async_scheduler_copy_flushes_level4_event(self):
        from sglang.srt.observability import trace_async as impl

        for level in (3, 4):
            with (
                self.subTest(level=level),
                mock.patch.object(
                    impl, "is_async_tracing_available", return_value=True
                ),
                mock.patch.object(impl._trace_mod, "opentelemetry_initialized", True),
                mock.patch.object(
                    impl._trace_mod, "get_global_trace_level", return_value=level
                ),
                mock.patch.object(impl, "_get_zmq_socket") as socket,
            ):
                ctx = impl.TraceReqContextAsync("req")
                restored = pickle.loads(pickle.dumps(ctx))
                socket.return_value.send_pyobj.reset_mock()
                stats = rts.SchedulerReqTimeStats(trace_ctx=restored)
                for remaining in (10, 5):
                    stats.record_admission_wait(
                        "prefill_input_budget",
                        remaining_input_tokens=remaining,
                    )
                restored.flush()
                ops = [
                    op
                    for call in socket.return_value.send_pyobj.call_args_list
                    for op in call.args[0]["operations"]
                    if op["type"] == "event"
                ]
                expected = int(level >= 4)
                self.assertEqual(len(ops), expected)
                if expected:
                    self.assertEqual(ops[0]["name"], "try_schedule")
                    self.assertEqual(ops[0]["level"], 4)
                    self.assertEqual(ops[0]["attrs"]["remaining_input_tokens"], 10)
                ctx.tracing_enable = restored.tracing_enable = False


if __name__ == "__main__":
    unittest.main()
