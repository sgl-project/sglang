"""Regression coverage for scheduler idle-state ownership.

A non-storage no-batch stall spins on_idle without sleeping, so the gate must
cap the O(queue) get_loads for both the DP-balancing writer and the load
socket, while an attention-DP rank stepping only idle batches must publish
every step. Work held outside the admitted request queues (async SHM
materialization) must keep the scheduler non-idle. A single-rank stall with
HiCache storage I/O in flight blocks for input rather than spinning. CPU-only:
builds a bare Scheduler with mocked collaborators, like test_scheduler_flush_cache.
"""

import time
import unittest
from concurrent.futures import Future
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import zmq

from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import (
    CustomTestCase,
    enter_scope,
    maybe_stub_sgl_kernel,
    published_topology,
)

maybe_stub_sgl_kernel()

from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components.deferred_responses import (
    DeferredResponses,
)
from sglang.srt.managers.scheduler_components.pause_state import PauseState
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    KeyedReqList,
    ListKind,
)
from sglang.srt.managers.scheduler_components.request_receiver import (
    SchedulerRequestReceiver,
)
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.models.unlimited_ocr_v2_support.async_shm import AsyncShmMaterializer
from sglang.srt.models.unlimited_ocr_v2_support.request_receiver import (
    UocrRequestReceiver,
)
from sglang.srt.observability.scheduler_stage_metrics import (
    SchedulerStageMetricsRecorder,
)

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestStallWaitsForInputDuringStorageIO(CustomTestCase):
    def _stalled_scheduler(self, recv_from_tokenizer) -> Scheduler:
        s = Scheduler.__new__(Scheduler)
        s.deferred_responses = DeferredResponses(
            output_streamer=None,
            request_retirer=None,
            send_abort=None,
        )
        s.scheduler_stage_metrics = SchedulerStageMetricsRecorder(enabled=False)
        s.on_idle = Scheduler.on_idle.__wrapped__.__get__(s)
        s.enable_hicache_storage = True
        s.enable_unified_cache_external_linker = False
        s.enable_lmcache = False
        s.world_group = SimpleNamespace(world_size=1)
        s.maybe_send_health_check_signal = MagicMock()
        s.is_fully_idle = MagicMock(return_value=False)  # stalled, not idle
        s.publish_load_snapshot = MagicMock(return_value=None)
        s.load_publisher = MagicMock()
        s.load_inquirer = MagicMock()
        s.metrics_reporter = MagicMock()
        s.dp_attn_adapter = MagicMock()
        s._last_stall_publish_ts = float("-inf")
        cache = UnifiedRadixCache.__new__(UnifiedRadixCache)
        cache.ongoing_prefetch = {"rid": None}
        cache.ongoing_backup = {}
        cache.buffer_pipeline = None
        s.tree_cache = cache
        receiver = object.__new__(SchedulerRequestReceiver)
        object.__setattr__(receiver, "recv_from_tokenizer", recv_from_tokenizer)
        s.request_receiver = receiver
        return s

    def _stall_seconds(self, s: Scheduler, wait_ms: int) -> float:
        with patch("sglang.srt.managers.scheduler.HICACHE_STORAGE_IO_WAIT_MS", wait_ms):
            start = time.monotonic()
            s.on_idle()
            return time.monotonic() - start

    def test_stall_waits_for_input_only_during_single_rank_storage_io(self):
        """A spinning stall takes the GIL back before the L3 reader runs, which
        halves its read rate, so with storage I/O in flight the stall must block
        on the request socket; a request, or a mode the wait was not measured
        in, must not be held for the timeout."""
        enter_scope(self, published_topology())
        context = zmq.Context()
        self.addCleanup(context.term)
        pull = context.socket(zmq.PULL)
        self.addCleanup(pull.close, 0)
        push = context.socket(zmq.PUSH)
        self.addCleanup(push.close, 0)
        pull.bind("inproc://stall-wait-for-input")
        push.connect("inproc://stall-wait-for-input")

        self.assertGreaterEqual(
            self._stall_seconds(self._stalled_scheduler(pull), wait_ms=50), 0.04
        )

        def storage_idle(s, scope):
            s.tree_cache.ongoing_prefetch = {}

        def prefill_server(s, scope):
            scope.enter_context(
                get_context().override_server_args(disaggregation_mode="prefill")
            )

        def two_ranks(s, scope):
            s.world_group = SimpleNamespace(world_size=2)

        def responses_held(s, scope):
            s.deferred_responses = MagicMock()
            s.deferred_responses.has_pending.return_value = True

        def rust_ring(s, scope):
            object.__setattr__(s.request_receiver, "recv_from_tokenizer", object())

        def request_arrives(s, scope):
            push.send(b"request")

        for keeps_spinning in (
            storage_idle,
            prefill_server,
            two_ranks,
            responses_held,
            rust_ring,
            request_arrives,
        ):
            with self.subTest(keeps_spinning.__name__), ExitStack() as scope:
                s = self._stalled_scheduler(pull)
                keeps_spinning(s, scope)
                self.assertLess(self._stall_seconds(s, wait_ms=10_000), 5)


class TestBatchResultPublish(CustomTestCase):
    def test_idle_and_extend_results_publish_every_step_decode_is_throttled(self):
        """An idle batch only joins the attention-DP collectives while other
        ranks work, so it is the rank's only chance to publish its queues."""
        enter_scope(self, published_topology())
        s = Scheduler.__new__(Scheduler)
        s.deferred_responses = MagicMock()
        s.scheduler_stage_metrics = None
        s.publish_load_snapshot = MagicMock(return_value=None)
        s.load_publisher = MagicMock()
        s.load_inquirer = MagicMock()
        s.batch_result_processor = MagicMock()
        s._on_step_processed = MagicMock()
        s.tree_cache = MagicMock()
        s._record_step_counters = MagicMock()
        s.metrics_reporter = MagicMock()
        s.enable_fpm = False
        s._maybe_clear_mm_inputs = MagicMock()
        s.maybe_send_health_check_signal = MagicMock()
        for mode, forced in [
            (ForwardMode.IDLE, True),
            (ForwardMode.EXTEND, True),
            (ForwardMode.DECODE, False),
        ]:
            with self.subTest(mode=mode):
                batch = SimpleNamespace(
                    reqs=[], forward_mode=mode, is_dllm=lambda: False
                )
                s.process_batch_result(batch, MagicMock())
                s.publish_load_snapshot.assert_called_with(force=forced)
                self.assertIs(
                    s.load_publisher.publish_load_stat.call_args.kwargs["force"],
                    forced,
                )


class TestAsyncShmIdleAccounting(CustomTestCase):
    def _materializer(self):
        self.enterContext(envs.SGLANG_UOCR_ASYNC_SHM_MAX_MB.override(1))
        materializer = AsyncShmMaterializer(
            max_recv_per_poll=1, discard=Mock(), max_items=2, workers=1
        )
        future = Future()
        self.addCleanup(materializer.shutdown)
        self.addCleanup(lambda: future.done() or future.set_result(None))
        self.assertTrue(future.set_running_or_notify_cancel())
        self.enterContext(
            patch.object(materializer.executor, "submit", return_value=future)
        )
        value = object()
        self.assertTrue(materializer.reserve_receive())
        materializer.submit(
            [value], finalize=Mock(), has_shm=lambda values: bool(values)
        )
        return materializer, future, value

    def _idle_scheduler(self, materializer):
        enter_scope(self, published_topology())
        scheduler = Scheduler.__new__(Scheduler)
        scheduler.deferred_responses = DeferredResponses(
            output_streamer=None,
            request_retirer=None,
            send_abort=None,
        )
        scheduler.scheduler_stage_metrics = SchedulerStageMetricsRecorder(enabled=False)
        scheduler.maybe_send_health_check_signal = MagicMock()
        scheduler.is_fully_idle = Scheduler.is_fully_idle.__get__(scheduler)
        scheduler.on_idle = Scheduler.on_idle.__wrapped__.__get__(scheduler)
        scheduler.metrics_reporter = MagicMock()
        scheduler.running_batch = MagicMock()
        scheduler.running_batch.is_empty.return_value = True
        scheduler.chunked_reqs = IndexedReqList(ListKind.CHUNKED)
        scheduler.dllm_manager = MagicMock()
        scheduler.last_batch = None
        self.enterContext(
            get_context().override_server_args(disable_overlap_schedule=True)
        )
        scheduler._pp_microbatches_drained = MagicMock(return_value=True)
        scheduler.waiting_queue = []
        scheduler.grammar_manager = SimpleNamespace(grammar_queue=[])
        scheduler.enable_hisparse = False
        scheduler.prefill_launched_reqs = KeyedReqList(ListKind.PREFILL_LAUNCHED)
        scheduler.running_reqs = []
        scheduler.dllm_config = None
        scheduler.disagg_prefill_bootstrap_queue = None
        scheduler.disagg_prefill_transfer_queue = IndexedReqList(ListKind.PD_SENDING)
        scheduler.disagg_decode_prealloc_queue = None
        scheduler.disagg_decode_transfer_queue = None
        scheduler.hisparse_coordinator = None
        scheduler.decode_offload_manager = None
        scheduler.enable_hierarchical_cache = False
        scheduler.enable_hicache_storage = False
        scheduler.enable_unified_cache_external_linker = False
        scheduler.enable_lmcache = False
        scheduler.dp_attn_adapter = MagicMock()
        scheduler.pause_state = PauseState()
        receiver = object.__new__(UocrRequestReceiver)
        object.__setattr__(receiver, "input_blocker", None)
        object.__setattr__(receiver, "async_shm_materializer", materializer)
        scheduler.request_receiver = receiver
        scheduler._last_stall_publish_ts = 0.0
        scheduler.publish_load_snapshot = MagicMock(return_value=None)
        scheduler.load_publisher = MagicMock()
        scheduler.load_inquirer = MagicMock()
        scheduler.enable_unified_memory = False
        scheduler.invariant_checker = MagicMock()
        scheduler.gc_controller = MagicMock()
        scheduler.forward_ct = 0
        scheduler.pool_stats_observer = MagicMock()
        scheduler.token_to_kv_pool_allocator = MagicMock()
        scheduler.token_to_kv_pool_allocator.verify_byte_accounting.return_value = []
        scheduler.kv_events_publisher = MagicMock()
        scheduler.new_token_ratio_tracker = MagicMock()
        scheduler.idle_sleeper = MagicMock()
        scheduler.input_blocker = None
        return scheduler

    def test_async_shm_entries_block_idle_until_drained(self):
        """Undelivered materialized requests must not enter idle sleep."""
        materializer, future, value = self._materializer()
        progress_wait = self.enterContext(
            patch.object(
                materializer,
                "wait_for_progress",
                wraps=materializer.wait_for_progress,
            )
        )
        scheduler = self._idle_scheduler(materializer)

        with patch("sglang.srt.managers.scheduler.time.monotonic", return_value=0.0):
            self.assertFalse(scheduler.is_fully_idle())
            self.assertTrue(scheduler.is_fully_idle(for_health_check=True))
            scheduler.on_idle()
            scheduler.idle_sleeper.maybe_sleep.assert_not_called()
            self.assertEqual(progress_wait.call_count, 1)

            future.set_result(None)
            self.assertFalse(scheduler.is_fully_idle())
            scheduler.on_idle()
            scheduler.idle_sleeper.maybe_sleep.assert_not_called()
            self.assertEqual(progress_wait.call_count, 2)

        self.assertEqual(materializer.pop_ready(), [value])
        self.assertTrue(scheduler.is_fully_idle())
        scheduler.on_idle()
        scheduler.idle_sleeper.maybe_sleep.assert_called_once_with()
        self.assertEqual(progress_wait.call_count, 2)


if __name__ == "__main__":
    unittest.main()
