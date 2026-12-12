import unittest
from types import SimpleNamespace
from unittest.mock import Mock

try:
    from opentelemetry import trace
except ImportError:
    trace = None

from sglang.srt.observability.prefill_admission_trace import record_admission_wait
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def _parent(sampled=True):
    return trace.set_span_in_context(
        trace.NonRecordingSpan(
            trace.SpanContext(
                trace_id=1,
                span_id=2,
                is_remote=True,
                trace_flags=trace.TraceFlags(
                    trace.TraceFlags.SAMPLED if sampled else 0
                ),
            )
        )
    )


@unittest.skipIf(trace is None, "OpenTelemetry API not installed")
class TestAdmissionTrace(unittest.TestCase):
    def test_first_occurrence_of_each_reason_has_own_snapshot(self):
        ctx = SimpleNamespace(
            tracing_enable=True,
            trace_level=4,
            root_span_context=_parent(),
            trace_event=Mock(),
        )
        req = SimpleNamespace(time_stats=SimpleNamespace(trace_ctx=ctx))
        record_admission_wait(req, "prefill_input_budget", remaining_input_tokens=20)
        record_admission_wait(req, "prefill_input_budget", remaining_input_tokens=10)
        record_admission_wait(req, "prefill_max_requests", max_requests=2)
        self.assertEqual(ctx.trace_event.call_count, 2)
        first = ctx.trace_event.call_args_list[0].args
        self.assertEqual(first[0], "try_schedule")
        self.assertEqual(first[1], 4)
        self.assertEqual(
            first[3],
            {"reason": "prefill_input_budget", "remaining_input_tokens": 20},
        )

    def test_default_trace_level_3_does_not_emit_or_allocate_state(self):
        ctx = SimpleNamespace(
            tracing_enable=True,
            trace_level=3,
            root_span_context=_parent(),
            trace_event=Mock(),
        )
        record_admission_wait(
            SimpleNamespace(time_stats=SimpleNamespace(trace_ctx=ctx)),
            "prefill_max_requests",
            max_requests=1,
        )
        ctx.trace_event.assert_not_called()
        self.assertFalse(hasattr(ctx, "_prefill_admission_reasons"))

    def test_w3c_unsampled_parent_does_not_build_events_or_dedup_state(self):
        ctx = SimpleNamespace(
            tracing_enable=True,
            trace_level=4,
            root_span_context=_parent(False),
            trace_event=Mock(),
        )
        record_admission_wait(
            SimpleNamespace(time_stats=SimpleNamespace(trace_ctx=ctx)),
            "prefill_max_requests",
            max_requests=1,
        )
        ctx.trace_event.assert_not_called()
        self.assertFalse(hasattr(ctx, "_prefill_admission_reasons"))

    def test_try_schedule_attaches_to_prefill_waiting_across_clock_recalibration_and_retract(
        self,
    ):
        from unittest.mock import patch

        try:
            from opentelemetry.sdk.trace import TracerProvider
        except ImportError:
            self.skipTest("OpenTelemetry SDK not installed")
        from opentelemetry.sdk.trace.export import SimpleSpanProcessor
        from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
            InMemorySpanExporter,
        )

        from sglang.srt.observability import prefill_admission_trace as adm_mod
        from sglang.srt.observability import req_time_stats as rts_mod
        from sglang.srt.observability import trace as implementation

        exporter = InMemorySpanExporter()
        provider = TracerProvider()
        provider.add_span_processor(SimpleSpanProcessor(exporter))
        tracer = provider.get_tracer("admission-test")
        parent = tracer.start_span("scheduler-thread")
        ctx = implementation.TraceReqContext.__new__(implementation.TraceReqContext)
        ctx.tracing_enable = True
        ctx.trace_level = 4
        ctx.root_span_context = trace.set_span_in_context(parent)
        ctx.thread_context = SimpleNamespace(thread_span=parent, cur_slice_stack=[])
        ctx.last_span_context = None
        ctx.events_cache = []
        stats = rts_mod.SchedulerReqTimeStats(enable_metrics=False, trace_ctx=ctx)
        stats.scheduler_recv_time = 9.0
        req = SimpleNamespace(time_stats=stats)
        try:
            with (
                patch.object(implementation, "tracer", tracer),
                patch.object(rts_mod, "global_diff_realtime_monotonic", 1000.0),
            ):
                stats.set_wait_queue_entry_time(10.0)
                with patch.object(adm_mod.time, "perf_counter", return_value=11.0):
                    record_admission_wait(
                        req,
                        "prefill_input_budget",
                        input_tokens=12,
                        remaining_input_tokens=10,
                    )
                # Another arriving request recalibrates global clock diff backward by 5s.
                rts_mod.global_diff_realtime_monotonic = 995.0
                stats.set_forward_entry_time(12.0)
                stats.set_prefill_finished_time(13.0)
                # Retract and re-queue: a new rejection reason must not emit a
                # floating try_schedule event without a second prefill_waiting span.
                stats.set_wait_queue_entry_time(15.0)
                with patch.object(adm_mod.time, "perf_counter", return_value=16.0):
                    record_admission_wait(req, "prefill_max_requests", max_requests=1)
                stats.set_forward_entry_time(17.0)
                stats.set_completion_time(18.0)

            spans = {s.name: s for s in exporter.get_finished_spans()}
            self.assertIn("prefill_waiting", spans)
            waiting_span = spans["prefill_waiting"]
            self.assertEqual(len(waiting_span.events), 1)
            event = waiting_span.events[0]
            self.assertEqual(event.name, "try_schedule")
            self.assertEqual(event.attributes["reason"], "prefill_input_budget")
            self.assertEqual(event.attributes["remaining_input_tokens"], 10)
            self.assertGreaterEqual(event.timestamp, waiting_span.start_time)
            self.assertLess(event.timestamp, waiting_span.end_time)
            if "prefill_forward" in spans:
                self.assertEqual([e.name for e in spans["prefill_forward"].events], [])
            self.assertEqual([e.name for e in parent.events], ["retract"])
            self.assertEqual(ctx.events_cache, [])
        finally:
            ctx.tracing_enable = False
            if parent.is_recording():
                parent.end()
            provider.shutdown()

    def test_async_scheduler_copy_flushes_only_sampled_level4_event(self):
        import pickle
        from unittest.mock import patch

        from opentelemetry import propagate

        from sglang.srt.observability import trace_async as impl

        for level in (3, 4):
            with (
                patch.object(impl, "is_async_tracing_available", return_value=True),
                patch.object(impl._trace_mod, "opentelemetry_initialized", True),
                patch.object(
                    impl._trace_mod, "get_global_trace_level", return_value=level
                ),
                patch.object(impl, "_get_zmq_socket") as socket,
            ):
                for sampled in (True, False):
                    with self.subTest(level=level, sampled=sampled):
                        ctx = impl.TraceReqContextAsync("req")
                        carrier = {}
                        propagate.inject(carrier, context=_parent(sampled))
                        ctx._root_span_carrier = carrier
                        restored = pickle.loads(pickle.dumps(ctx))
                        socket.return_value.send_pyobj.reset_mock()
                        req = SimpleNamespace(
                            time_stats=SimpleNamespace(trace_ctx=restored)
                        )
                        for remaining in (10, 5):
                            record_admission_wait(
                                req,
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
                        expected = int(level >= 4 and sampled)
                        self.assertEqual(len(ops), expected)
                        if expected:
                            self.assertEqual(ops[0]["name"], "try_schedule")
                            self.assertEqual(ops[0]["level"], 4)
                            self.assertEqual(
                                ops[0]["attrs"]["remaining_input_tokens"], 10
                            )
                        ctx.tracing_enable = restored.tracing_enable = False

    def test_unsampled_or_uninstrumented_request_has_no_state_or_events(self):
        ctx = SimpleNamespace(tracing_enable=False, trace_event=Mock())
        record_admission_wait(
            SimpleNamespace(time_stats=SimpleNamespace(trace_ctx=ctx)),
            "prefill_max_requests",
            max_requests=1,
        )
        ctx.trace_event.assert_not_called()
        self.assertFalse(hasattr(ctx, "_prefill_admission_reasons"))
        record_admission_wait(
            SimpleNamespace(time_stats=SimpleNamespace()),
            "prefill_max_requests",
            max_requests=1,
        )


if __name__ == "__main__":
    unittest.main()
