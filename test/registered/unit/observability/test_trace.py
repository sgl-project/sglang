"""Unit tests for trace.py — no server, no model loading."""

import os

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import threading
import unittest
from http import HTTPStatus
from unittest.mock import patch

import sglang.srt.observability.trace as mod
from sglang.srt.observability.trace import (
    TraceReqContext,
    TraceSliceContext,
    get_global_trace_level,
    set_global_trace_level,
    trace_set_thread_info,
)

try:
    from opentelemetry import trace as otel_trace
    from opentelemetry.sdk.trace import TracerProvider

    _has_otel = True
except ImportError:
    _has_otel = False


class TestTraceFunctions(unittest.TestCase):
    def test_global_trace_level_env_var(self):
        # The level lives on ctx.resources and is seeded lazily from the env
        # on first read after a reset (no module reload involved).
        from sglang.srt.runtime_context import get_resources

        orig = get_resources().trace_level
        try:
            with patch.dict(os.environ, {"SGLANG_TRACE_LEVEL": "2"}):
                get_resources().trace_level = None
                self.assertEqual(get_global_trace_level(), 2)
            get_resources().trace_level = None  # SGLANG_TRACE_LEVEL unset → 3
            self.assertEqual(get_global_trace_level(), 3)
        finally:
            get_resources().trace_level = orig

        # Should not register anything


@unittest.skipUnless(_has_otel, "opentelemetry not installed")
class TestTraceReqContextEnabled(unittest.TestCase):
    def setUp(self):

        self.orig_initialized = mod.opentelemetry_initialized
        self.orig_tracer = mod.tracer
        self.orig_threads = mod.threads_info.copy()
        from sglang.srt.runtime_context import get_resources

        self.orig_level = get_resources().trace_level

        # Reset OTel global TracerProvider so set_tracer_provider works each test
        otel_trace._TRACER_PROVIDER_SET_ONCE._done = False
        otel_trace._TRACER_PROVIDER = None

        self.provider = TracerProvider()
        otel_trace.set_tracer_provider(self.provider)
        mod.opentelemetry_initialized = True
        mod.tracer = otel_trace.get_tracer("test")
        set_global_trace_level(3)

    def tearDown(self):
        mod.opentelemetry_initialized = self.orig_initialized
        mod.tracer = self.orig_tracer
        mod.threads_info.clear()
        mod.threads_info.update(self.orig_threads)
        from sglang.srt.runtime_context import get_resources

        get_resources().trace_level = self.orig_level

    def test_module_filtering(self):
        """global_trace_modules gates only explicitly named modules."""
        orig_modules = mod.global_trace_modules
        mod.global_trace_modules = ["request"]
        try:
            # Default empty module_name is never filtered
            ctx = TraceReqContext(rid="req-1")
            self.assertTrue(ctx.tracing_enable)
            # Listed module is traced
            ctx = TraceReqContext(rid="req-1", module_name="request")
            self.assertTrue(ctx.tracing_enable)
            # Unlisted module is filtered out
            ctx = TraceReqContext(rid="req-1", module_name="mooncake")
            self.assertFalse(ctx.tracing_enable)
        finally:
            mod.global_trace_modules = orig_modules

    def test_trace_slice_with_events_cache(self):
        ctx = TraceReqContext(rid="req-1")
        ctx.trace_req_start(ts=1000)

        # Add events to cache
        ctx.trace_event("schedule", level=1, ts=1500, attrs={"bid": "x"})
        self.assertEqual(len(ctx.events_cache), 1)

        # trace_slice_start + trace_slice_end flushes matching events
        ctx.trace_slice_start("prefill", level=1, ts=1200)
        ctx.trace_slice_end("prefill", level=1, ts=2000)
        self.assertEqual(len(ctx.events_cache), 0)

        ctx.trace_req_finish(ts=3000)

    def test_trace_slice_end_name_mismatch(self):
        ctx = TraceReqContext(rid="req-1")
        ctx.trace_req_start(ts=1000)
        ctx.trace_slice_start("prefill", level=1, ts=1500)
        # Mismatched name → warning, slice popped
        ctx.trace_slice_end("wrong_name", level=1, ts=2000)
        self.assertEqual(len(ctx.thread_context.cur_slice_stack), 0)
        ctx.trace_req_finish(ts=3000)

    def test_nested_slices(self):
        ctx = TraceReqContext(rid="req-1")
        ctx.trace_req_start(ts=1000)
        ctx.trace_slice_start("outer", level=1, ts=1500)
        ctx.trace_slice_start("inner", level=2, ts=1600)
        self.assertEqual(len(ctx.thread_context.cur_slice_stack), 2)
        ctx.trace_slice_end("inner", level=2, ts=1800)
        self.assertEqual(len(ctx.thread_context.cur_slice_stack), 1)
        ctx.trace_slice_end("outer", level=1, ts=2000)
        ctx.trace_req_finish(ts=3000)

    def test_abort_with_unclosed_slices(self):
        ctx = TraceReqContext(rid="req-1")
        ctx.trace_req_start(ts=1000)
        ctx.trace_slice_start("s1", level=1, ts=1500)
        ctx.trace_slice_start("s2", level=2, ts=1600)
        ctx.abort(ts=2000)
        self.assertIsNone(ctx.thread_context)

    def test_abort_with_events_cache(self):
        ctx = TraceReqContext(rid="req-1")
        ctx.trace_req_start(ts=1000)
        ctx.trace_event("evt", level=1, ts=1500)
        ctx.abort(ts=2000)
        self.assertEqual(len(ctx.events_cache), 0)

    def test_aborted_thread_span_is_an_error_only_for_server_faults(self):
        """A rejected request (4xx) or a caller's abort (no status) is not a
        failed span; a span is marked as an error only for a 5xx."""
        for abort_info, status in [
            (
                {"reason": "too long", "status_code": HTTPStatus.BAD_REQUEST},
                otel_trace.StatusCode.UNSET,
            ),
            (
                {"reason": "Aborted", "status_code": None},
                otel_trace.StatusCode.UNSET,
            ),
            (
                {
                    "reason": "KV transfer failed",
                    "status_code": HTTPStatus.INTERNAL_SERVER_ERROR,
                },
                otel_trace.StatusCode.ERROR,
            ),
        ]:
            with self.subTest(status_code=abort_info["status_code"]):
                ctx = TraceReqContext(rid="req-1")
                ctx.trace_req_start(ts=1000)
                thread_span = ctx.thread_context.thread_span
                ctx.abort(ts=2000, abort_info=abort_info)
                ctx.trace_req_finish(ts=3000)

                self.assertEqual(thread_span.status.status_code, status)
                self.assertEqual(thread_span.attributes["reason"], abort_info["reason"])
                # A missing status is left off the span, not exported as null.
                self.assertNotIn(None, thread_span.attributes.values())

    def test_aborted_request_records_its_status_on_the_root_span(self):
        """error.type carries the status; as on thread spans, only a 5xx is an error."""
        ERROR, UNSET = otel_trace.StatusCode.ERROR, otel_trace.StatusCode.UNSET
        for finish_reason, error_type, status in [
            ({"type": "abort", "message": "busy", "status_code": 503}, "503", ERROR),
            (
                {"type": "abort", "message": "too long", "status_code": 400},
                "400",
                UNSET,
            ),
            (
                {"type": "abort", "message": "Aborted", "status_code": None},
                "abort",
                UNSET,
            ),
            ({"type": "stop", "matched": 2}, None, UNSET),
        ]:
            with self.subTest(finish_reason=finish_reason):
                ctx = TraceReqContext(rid="req-1")
                ctx.trace_req_start(ts=1000)
                root_span = ctx.root_span
                ctx.trace_set_root_error(finish_reason)
                ctx.trace_req_finish(ts=2000)

                self.assertEqual(root_span.attributes.get("error.type"), error_type)
                self.assertEqual(root_span.status.status_code, status)

    def test_check_fast_return_by_level(self):
        ctx = TraceReqContext(rid="req-1")
        ctx.trace_req_start(ts=1000)
        ctx.trace_level = 1  # instance-level, set at init from global
        # Level 2 > trace_level 1 → fast return
        ctx.trace_slice_start("s", level=2, ts=1500)
        self.assertEqual(len(ctx.thread_context.cur_slice_stack), 0)
        ctx.trace_level = 3
        ctx.trace_req_finish(ts=2000)

    def test_getstate_enabled(self):
        ctx = TraceReqContext(rid="req-1")
        ctx.trace_req_start(ts=1000)
        state = ctx.__getstate__()
        self.assertTrue(state["tracing_enable"])
        self.assertEqual(state["rid"], "req-1")
        self.assertIn("root_span_context", state)
        ctx.trace_req_finish(ts=2000)

    def test_setstate_enabled(self):
        ctx = TraceReqContext(rid="req-1")
        ctx.trace_req_start(ts=1000)
        state = ctx.__getstate__()
        ctx.trace_req_finish(ts=2000)

        ctx2 = TraceReqContext(rid="req-2")
        ctx2.__setstate__(state)
        self.assertTrue(ctx2.tracing_enable)
        self.assertTrue(ctx2.is_copy)
        self.assertIsNotNone(ctx2.root_span_context)

    def test_setstate_with_last_span_context(self):
        """Covers __setstate__ path where last_span_context is truthy."""
        ctx = TraceReqContext(rid="req-1")
        ctx.trace_req_start(ts=1000)
        ctx.trace_slice_start("s1", level=1, ts=1500)
        ctx.trace_slice_end("s1", level=1, ts=2000)
        state = ctx.__getstate__()
        ctx.trace_req_finish(ts=3000)

        self.assertIsNotNone(state.get("last_span_context"))
        ctx2 = TraceReqContext(rid="req-2")
        ctx2.__setstate__(state)
        self.assertIsNotNone(ctx2.last_span_context)

    def test_events_cache_partial_match(self):
        """Events outside the slice time range stay in cache."""
        ctx = TraceReqContext(rid="req-1")
        ctx.trace_req_start(ts=1000)

        ctx.trace_event("early", level=1, ts=500)
        ctx.trace_event("inside", level=1, ts=1500)
        ctx.trace_event("late", level=1, ts=5000)

        ctx.trace_slice_start("s", level=1, ts=1200)
        ctx.trace_slice_end("s", level=1, ts=2000)
        # "early" (500 < 1200) and "late" (5000 >= 2000) stay in cache
        self.assertEqual(len(ctx.events_cache), 2)
        ctx.trace_req_finish(ts=6000)

    def test_trace_slice_combined_events_partial_match(self):
        """Events outside slice range stay in cache for trace_slice method."""
        ctx = TraceReqContext(rid="req-1")
        ctx.trace_req_start(ts=1000)

        ctx.trace_event("early", level=1, ts=500)
        ctx.trace_event("inside", level=1, ts=1500)

        s = TraceSliceContext("s", 1200, end_time_ns=2000, level=1)
        ctx.trace_slice(s)
        self.assertEqual(len(ctx.events_cache), 1)  # "early" stays
        ctx.trace_req_finish(ts=3000)


class TestHiCacheCallerAttributionAndGate(unittest.TestCase):
    """Caller attribution (caller_id/caller_role) and the 'hicache' trace-module
    gate introduced for HiCache prefetch/backup root spans."""

    def setUp(self):
        self._snap_threads = dict(mod.threads_info)
        self._orig_otel = mod.opentelemetry_initialized
        self._orig_modules = mod.global_trace_modules

    def tearDown(self):
        mod.opentelemetry_initialized = self._orig_otel
        mod.global_trace_modules = self._orig_modules
        mod.threads_info.clear()
        mod.threads_info.update(self._snap_threads)

    def test_set_thread_info_first_write_wins(self):
        pid = threading.get_native_id()
        trace_set_thread_info("Prefetch", 1, 0, 0)
        self.assertEqual(mod.threads_info[pid].thread_label, "Prefetch")
        # Re-registering the same thread is intentionally ignored.
        trace_set_thread_info("Backup", 9, 9, 9)
        self.assertEqual(mod.threads_info[pid].thread_label, "Prefetch")
        self.assertEqual(mod.threads_info[pid].tp_rank, 1)

    def test_trace_modules_hicache_is_opt_in(self):
        # The hicache root span reuses the existing module-name filter: by
        # default (modules=['request']) 'hicache' is filtered -> tracing_enable
        # False -> TraceNullContext -> only propagate caller/request_id (no
        # exported root span); listing 'hicache' opts into exporting it.
        set_global_trace_level(1)
        mod.opentelemetry_initialized = True
        # default: request only -> hicache filtered (just propagate).
        mod.global_trace_modules = ["request"]
        self.assertFalse(
            TraceReqContext(
                rid="r", role="Prefetch", module_name="hicache"
            ).tracing_enable
        )
        # opt-in: hicache listed -> enabled (root span exported).
        mod.global_trace_modules = ["request", "hicache"]
        self.assertTrue(
            TraceReqContext(
                rid="r", role="Backup", module_name="hicache"
            ).tracing_enable
        )
        # 'request' module is still allowed when listed.
        self.assertTrue(
            TraceReqContext(
                rid="r", role="Prefetch", module_name="request"
            ).tracing_enable
        )

    def test_trace_disable_takes_precedence(self):
        set_global_trace_level(1)
        mod.opentelemetry_initialized = False
        mod.global_trace_modules = ["hicache"]
        # Even with 'hicache' listed, tracing off -> disabled (TraceNullContext).
        self.assertFalse(
            TraceReqContext(
                rid="r", role="Prefetch", module_name="hicache"
            ).tracing_enable
        )


if __name__ == "__main__":
    unittest.main()
