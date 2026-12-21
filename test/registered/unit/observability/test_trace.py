"""Unit tests for trace.py — no server, no model loading."""

import os

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=0, suite="base-a-test-cpu")

import threading
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import sglang.srt.observability.trace as mod
from sglang.srt.environ import envs
from sglang.srt.observability.trace import (
    TraceCustomIdGenerator,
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


class TestTraceCustomIdGenerator(unittest.TestCase):
    def test_trace_ids_use_all_128_bits(self):
        """W3C trace IDs are 128-bit; the upper half must not be left zero."""
        generator = TraceCustomIdGenerator()
        ids = [generator.generate_trace_id() for _ in range(64)]
        self.assertTrue(all(0 < i < 2**128 for i in ids))
        self.assertTrue(any(i >= 2**64 for i in ids))

    def test_generators_created_at_the_same_instant_draw_different_ids(self):
        """Processes that start together must not share an ID sequence."""
        with patch("time.time", return_value=1792000000.123456):
            first, second = TraceCustomIdGenerator(), TraceCustomIdGenerator()
        self.assertNotEqual(
            [first.generate_trace_id() for _ in range(4)],
            [second.generate_trace_id() for _ in range(4)],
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


class TestRequestSpanUsageAttrs(unittest.TestCase):
    """Token usage on a request's root span (TokenizerManager.convert_to_span_attrs)."""

    PROMPT_TOKENS = 120
    CACHED_TOKENS = 96
    COMPLETION_TOKENS = 7

    @classmethod
    def setUpClass(cls):
        from sglang.test.test_utils import maybe_stub_sgl_kernel

        maybe_stub_sgl_kernel()
        from sglang.srt.managers.io_struct import BatchEmbeddingOutput
        from sglang.srt.managers.tokenizer_manager import TokenizerManager

        cls.BatchEmbeddingOutput = BatchEmbeddingOutput
        cls.TokenizerManager = TokenizerManager

    def _span_attrs(self, recv_obj, enable_trace=True):
        manager = SimpleNamespace(
            enable_trace=enable_trace, served_model_name="test-model"
        )
        state = SimpleNamespace(
            obj=SimpleNamespace(rid="req-1", sampling_params={"max_new_tokens": 16})
        )
        stats = SimpleNamespace(
            prompt_tokens=self.PROMPT_TOKENS, cached_tokens=self.CACHED_TOKENS
        )
        return self.TokenizerManager.convert_to_span_attrs(
            manager, state, recv_obj, 0, stats
        )

    def _generate_output(self):
        return SimpleNamespace(
            completion_tokens=[self.COMPLETION_TOKENS],
            finished_reasons=[{"type": "stop"}],
        )

    def test_generate_sets_current_and_legacy_names(self):
        attrs = self._span_attrs(self._generate_output())
        expected = {
            # Current OTel GenAI names
            "gen_ai.provider.name": "sglang",
            "gen_ai.usage.input_tokens": self.PROMPT_TOKENS,
            "gen_ai.usage.output_tokens": self.COMPLETION_TOKENS,
            "gen_ai.usage.cache_read.input_tokens": self.CACHED_TOKENS,
            # Deprecated names, kept for existing dashboards
            "gen_ai.usage.prompt_tokens": self.PROMPT_TOKENS,
            "gen_ai.usage.completion_tokens": self.COMPLETION_TOKENS,
            "gen_ai.usage.cached_tokens": self.CACHED_TOKENS,
        }
        for name, value in expected.items():
            with self.subTest(attribute=name):
                self.assertEqual(attrs[name], value)

    def test_embedding_sets_input_but_no_output_tokens(self):
        recv_obj = MagicMock(spec=self.BatchEmbeddingOutput)
        recv_obj.finished_reasons = [None]
        attrs = self._span_attrs(recv_obj)
        for name, value in {
            "gen_ai.usage.input_tokens": self.PROMPT_TOKENS,
            "gen_ai.usage.prompt_tokens": self.PROMPT_TOKENS,
            "gen_ai.usage.cache_read.input_tokens": self.CACHED_TOKENS,
            "gen_ai.usage.cached_tokens": self.CACHED_TOKENS,
        }.items():
            with self.subTest(attribute=name):
                self.assertEqual(attrs[name], value)
        self.assertNotIn("gen_ai.usage.output_tokens", attrs)
        self.assertNotIn("gen_ai.usage.completion_tokens", attrs)

    def test_nothing_when_tracing_is_off(self):
        attrs = self.TokenizerManager.convert_to_span_attrs(
            SimpleNamespace(enable_trace=False, served_model_name="test-model"),
            None,
            None,
            0,
            SimpleNamespace(),
        )
        self.assertEqual(attrs, {})


class TestTraceReqContextAsyncCopyForThread(unittest.TestCase):
    def _make_async_ctx(self, *, span_id_stack, last_span_id):
        from sglang.srt.observability.trace_async import TraceReqContextAsync

        ctx = TraceReqContextAsync.__new__(TraceReqContextAsync)
        ctx.rid = "req-thread-copy"
        ctx.tracing_enable = True
        ctx.trace_level = 3
        ctx.is_copy = False
        ctx._init_args = {
            "rid": "req-thread-copy",
            "bootstrap_room": None,
            "role": "prefill",
            "module_name": "request",
            "external_trace_header": None,
            "trace_level": 3,
        }
        ctx._operations = []
        ctx._flush_threshold = 100
        ctx.root_span = None
        ctx.root_span_context = None
        ctx._root_span_carrier = {
            "traceparent": "00-0123456789abcdef0123456789abcdef-1111111111111111-01"
        }
        ctx._span_id_stack = list(span_id_stack)
        ctx._last_span_id = last_span_id
        ctx._caller_pid = 0
        ctx._context_id = 42
        ctx._init_last_span_context = None
        return ctx

    def test_copy_for_thread_emits_init_and_links_parent_span(self):
        """Worker-thread copies get a fresh _context_id and must emit an init op
        plus parent span context so the async exporter does not drop their spans."""
        from sglang.srt.observability.trace_async import _TraceExporterProcess

        ctx = self._make_async_ctx(span_id_stack=[0x2222, 0x3333], last_span_id=0x1111)
        copied = ctx.copy_for_thread()
        try:
            self.assertNotEqual(copied._context_id, ctx._context_id)
            self.assertGreaterEqual(len(copied._operations), 1)
            self.assertEqual(
                copied._operations[0],
                {"type": "init", "init_args": ctx._init_args},
            )
            self.assertEqual(
                copied._init_last_span_context,
                {
                    "trace_id": 0x0123456789ABCDEF0123456789ABCDEF,
                    "span_id": 0x2222,
                },
            )

            # Verify exporter replay accepts the copied context and does not drop ops.
            created_contexts = []

            class _FakeTraceCtx:
                def __init__(self, **kwargs):
                    self.tracing_enable = True
                    self.kwargs = kwargs
                    created_contexts.append(self)

            exporter = _TraceExporterProcess.__new__(_TraceExporterProcess)
            contexts = {}
            exporter._replay_batch(
                {
                    "rid": copied.rid,
                    "context_id": copied._context_id,
                    "operations": list(copied._operations),
                },
                contexts,
                {},
                object,
                _FakeTraceCtx,
                object,
                object,
            )
            self.assertIn(copied._context_id, contexts)
            self.assertEqual(len(created_contexts), 1)
            self.assertEqual(created_contexts[0].kwargs["rid"], "req-thread-copy")
        finally:
            ctx.tracing_enable = False
            copied.tracing_enable = False

    def test_copy_for_thread_falls_back_to_last_span_id_when_stack_empty(self):
        ctx = self._make_async_ctx(span_id_stack=[], last_span_id=0x4444)
        copied = ctx.copy_for_thread()
        try:
            self.assertEqual(
                copied._init_last_span_context,
                {
                    "trace_id": 0x0123456789ABCDEF0123456789ABCDEF,
                    "span_id": 0x4444,
                },
            )
            self.assertEqual(copied._operations[0]["type"], "init")
        finally:
            ctx.tracing_enable = False
            copied.tracing_enable = False


if __name__ == "__main__":
    unittest.main()
