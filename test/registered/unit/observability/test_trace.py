"""Unit tests for trace.py — no server, no model loading."""

import os

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=0, suite="base-a-test-cpu")

import threading
import unittest
from unittest.mock import patch

import sglang.srt.observability.trace as mod
from sglang.srt.environ import envs
from sglang.srt.observability.trace import (
    TraceReqContext,
    TraceSliceContext,
    get_global_trace_level,
    get_request_trace_level,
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


class TestTraceReqContextAsyncCopyAndReplay(unittest.TestCase):
    def setUp(self):
        import sglang.srt.observability.trace_async as async_mod

        self.async_mod = async_mod
        self.orig_initialized = mod.opentelemetry_initialized
        self.orig_tracer = mod.tracer
        self.orig_async_avail = async_mod.is_async_tracing_available
        self.orig_get_sock = async_mod._get_zmq_socket
        from sglang.srt.runtime_context import get_resources

        self.orig_level = get_resources().trace_level
        self.provider = None

        if _has_otel:
            self.orig_tracer_provider = otel_trace._TRACER_PROVIDER
            self.orig_set_once_done = otel_trace._TRACER_PROVIDER_SET_ONCE._done
            otel_trace._TRACER_PROVIDER_SET_ONCE._done = False
            otel_trace._TRACER_PROVIDER = None
            self.provider = TracerProvider(id_generator=mod.TraceCustomIdGenerator())
            otel_trace.set_tracer_provider(self.provider)
            mod.tracer = otel_trace.get_tracer("test_async")
        mod.opentelemetry_initialized = True
        async_mod.is_async_tracing_available = lambda: True
        set_global_trace_level(3)

    def tearDown(self):
        if _has_otel:
            if self.provider is not None:
                self.provider.shutdown()
            otel_trace._TRACER_PROVIDER = self.orig_tracer_provider
            otel_trace._TRACER_PROVIDER_SET_ONCE._done = self.orig_set_once_done
        mod.opentelemetry_initialized = self.orig_initialized
        mod.tracer = self.orig_tracer
        self.async_mod.is_async_tracing_available = self.orig_async_avail
        self.async_mod._get_zmq_socket = self.orig_get_sock
        mod.TraceCustomIdGenerator.preset_next_span_id(None)
        from sglang.srt.runtime_context import get_resources

        get_resources().trace_level = self.orig_level

    def test_copy_for_thread_emits_init_and_links_parent_span(self):
        batches = []

        class _DummySock:
            def send_pyobj(self, msg, flags=0):
                batches.append(msg)

        self.async_mod._get_zmq_socket = lambda: _DummySock()

        ctx = self.async_mod.TraceReqContextAsync(rid="req-async-1", role="unified")
        ctx._root_span_carrier = {
            "traceparent": "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"
        }
        ctx.trace_slice_start("parent_slice", level=1, ts=1100)
        parent_span_id = ctx._span_id_stack[0]

        copied = ctx.copy_for_thread()
        self.assertTrue(copied.tracing_enable)
        self.assertTrue(copied.is_copy)
        self.assertNotEqual(copied._context_id, ctx._context_id)
        self.assertEqual(copied._last_span_id, parent_span_id)
        self.assertEqual(
            copied._init_last_span_context,
            {
                "trace_id": int("4bf92f3577b34da6a3ce929d0e0e4736", 16),
                "span_id": parent_span_id,
            },
        )
        self.assertEqual(copied._operations[0]["type"], "init")

        if _has_otel:
            copied.rebuild_thread_context(ts=1150)
        copied.trace_slice_start("worker_slice", level=1, ts=1200)
        copied.trace_slice_end(
            "worker_slice", level=1, ts=1300, thread_finish_flag=True
        )
        copied.flush()
        ctx.trace_slice_end("parent_slice", level=1, ts=1400)
        ctx.trace_req_finish(ts=1500)

        replayed_slices = []

        class _FakeReplayCtx:
            def __init__(self, **kwargs):
                self.kwargs = kwargs
                self.tracing_enable = True
                self.last_span_context = None
                self.root_span_context = None
                self.is_copy = False
                self.start_time_ns = None

            def trace_req_start(self, ts=None):
                pass

            def rebuild_thread_context(self, ts=None, pid=None, root_span_context=None):
                pass

            def trace_slice_start(self, name, level, ts=None):
                replayed_slices.append(
                    (
                        "start",
                        name,
                        self.last_span_context,
                        getattr(
                            mod.TraceCustomIdGenerator._preset_local,
                            "span_id",
                            None,
                        ),
                    )
                )
                mod.TraceCustomIdGenerator.preset_next_span_id(None)

            def trace_slice_end(
                self, name, level, ts=None, attrs=None, thread_finish_flag=False
            ):
                replayed_slices.append(("end", name, thread_finish_flag))

            def trace_slice(self, slice_ctx, thread_finish_flag=False):
                pass

            def trace_req_finish(self, ts=None, attrs=None):
                pass

            def abort(self, ts=None, abort_info=None):
                pass

        exporter = self.async_mod._TraceExporterProcess.__new__(
            self.async_mod._TraceExporterProcess
        )
        contexts = {}
        for msg in batches:
            exporter._replay_batch(
                msg,
                contexts,
                {},
                mod.TraceCustomIdGenerator,
                _FakeReplayCtx,
                mod.TraceSliceContext,
                mod.TraceEvent,
            )

        worker_starts = [
            s for s in replayed_slices if s[:2] == ("start", "worker_slice")
        ]
        self.assertEqual(len(worker_starts), 1)
        if _has_otel:
            self.assertIsNotNone(worker_starts[0][2])
            self.assertEqual(worker_starts[0][2].span_id, parent_span_id)

        # Ensure preset_span_id does not leak when a slice fast-returns without consuming it
        class _FastReturnCtx(_FakeReplayCtx):
            def trace_slice_start(self, name, level, ts=None):
                return

            def trace_slice(self, slice_ctx, thread_finish_flag=False):
                return

        contexts[999] = (_FastReturnCtx(), 0.0)
        exporter._replay_batch(
            {
                "rid": "req-async-1",
                "context_id": 999,
                "operations": [
                    {
                        "type": "slice_start",
                        "name": "filtered_out",
                        "level": 2,
                        "ts": 2100,
                        "preset_span_id": 0x123456789ABCDEF0,
                    },
                    {
                        "type": "slice",
                        "slice_name": "filtered_slice",
                        "start_time_ns": 2200,
                        "end_time_ns": 2300,
                        "level": 2,
                        "preset_span_id": 0xFEDCBA9876543210,
                    },
                ],
            },
            contexts,
            {},
            mod.TraceCustomIdGenerator,
            _FastReturnCtx,
            mod.TraceSliceContext,
            mod.TraceEvent,
        )
        self.assertIsNone(
            getattr(mod.TraceCustomIdGenerator._preset_local, "span_id", None)
        )


@unittest.skipUnless(_has_otel, "opentelemetry not installed")
class TestRequestTraceLevel(unittest.TestCase):
    @envs.SGLANG_ENABLE_REQUEST_TRACE_LEVEL.override(True)
    def test_caller_tracestate_sets_the_level_else_the_global(self):
        from sglang.srt.runtime_context import get_resources

        traceparent = f"00-{'1' * 32}-{'1' * 16}-01"
        self.addCleanup(
            setattr, get_resources(), "trace_level", get_resources().trace_level
        )
        set_global_trace_level(1)
        self.assertEqual(
            get_request_trace_level(
                {"traceparent": traceparent, "tracestate": "sglang-trace-level=3"}
            ),
            3,
        )
        self.assertEqual(get_request_trace_level({"traceparent": traceparent}), 1)
        self.assertEqual(get_request_trace_level(None), 1)
        for value in ("abc", "1.5", "-1"):
            tracestate = f"sglang-trace-level={value}"
            header = {"traceparent": traceparent, "tracestate": tracestate}
            self.assertEqual(get_request_trace_level(header), 1)
        wants_3 = {"traceparent": traceparent, "tracestate": "sglang-trace-level=3"}
        with envs.SGLANG_ENABLE_REQUEST_TRACE_LEVEL.override(False):
            self.assertEqual(get_request_trace_level(wants_3), 1)
        set_global_trace_level(0)
        self.assertEqual(get_request_trace_level(wants_3), 0)


@unittest.skipUnless(_has_otel, "opentelemetry not installed")
class TestTraceReqContextEnabled(unittest.TestCase):
    def setUp(self):

        self.orig_initialized = mod.opentelemetry_initialized
        self.orig_tracer = mod.tracer
        self.orig_threads = mod.threads_info.copy()
        from sglang.srt.runtime_context import get_resources

        self.orig_level = get_resources().trace_level

        # Reset OTel global TracerProvider so set_tracer_provider works each test
        self.orig_tracer_provider = otel_trace._TRACER_PROVIDER
        self.orig_set_once_done = otel_trace._TRACER_PROVIDER_SET_ONCE._done
        otel_trace._TRACER_PROVIDER_SET_ONCE._done = False
        otel_trace._TRACER_PROVIDER = None

        self.provider = TracerProvider()
        otel_trace.set_tracer_provider(self.provider)
        mod.opentelemetry_initialized = True
        mod.tracer = otel_trace.get_tracer("test")
        set_global_trace_level(3)

    def tearDown(self):
        self.provider.shutdown()
        otel_trace._TRACER_PROVIDER = self.orig_tracer_provider
        otel_trace._TRACER_PROVIDER_SET_ONCE._done = self.orig_set_once_done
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
