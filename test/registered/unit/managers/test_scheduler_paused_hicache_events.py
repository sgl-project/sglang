"""A paused scheduler keeps reaping HiCache events, so a flush can succeed."""

import unittest
from types import MethodType, SimpleNamespace
from unittest.mock import MagicMock, Mock, call

from sglang.srt.runtime_context import get_context, get_disagg
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import (
    enter_scope,
    maybe_stub_sgl_kernel,
    published_topology,
)

maybe_stub_sgl_kernel()

from sglang.srt.disaggregation.mode import (
    DisaggregationMode,
    current_disaggregation_mode,
)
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

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _bind(state, *methods):
    """Bind the Scheduler's own `methods` to `state`, which holds only the
    fields they read."""
    for name in methods:
        setattr(state, name, MethodType(getattr(Scheduler, name), state))
    return state


class TestPausedHiCacheReap(unittest.TestCase):
    def setUp(self):
        enter_scope(self, published_topology())
        self.calls = Mock()
        self.calls.idle.return_value = True

    def _stub_scheduler(self, hicache=True, decode_hicache=False):
        s = SimpleNamespace(
            disaggregation_mode=current_disaggregation_mode(),
            enable_hierarchical_cache=hicache,
            enable_decode_hicache=decode_hicache,
            enable_unified_cache_external_linker=False,
            enable_lmcache=False,
            enable_hicache_storage=True,
            tree_cache=SimpleNamespace(check_hicache_events=self.calls.drain),
            _process_storage_prefetch_retries=self.calls.retry,
            is_fully_idle=self.calls.idle,
            metrics_reporter=Mock(),
            kv_events_publisher=Mock(),
            deferred_responses=DeferredResponses(
                output_streamer=None,
                request_retirer=None,
                send_abort=None,
            ),
        )
        return _bind(
            s,
            "_record_scheduler_state_for_paused_engine",
            "process_paused_linker_io",
            "_process_hicache_events",
        )

    def test_paused_iteration_reaps_once_before_recording_state(self):
        """Each paused iteration reaps HiCache events once, before it records
        idle or active, and retries no L3 prefetch."""
        for mode, decode_hicache in (
            (DisaggregationMode.NULL, False),
            (DisaggregationMode.PREFILL, False),
            (DisaggregationMode.DECODE, True),
        ):
            with (
                self.subTest(mode=mode.name),
                get_disagg().override(disaggregation_mode=mode.value),
            ):
                self.calls.reset_mock()
                s = self._stub_scheduler(decode_hicache=decode_hicache)
                s._record_scheduler_state_for_paused_engine()
                self.assertEqual(self.calls.mock_calls, [call.drain(), call.idle()])

    def test_no_reap_without_hicache_or_decode_radix_cache(self):
        """No reap without HiCache, and none on a PD decode worker without the
        decode radix cache, whose running loop does not reap either."""
        for mode, hicache in (
            (DisaggregationMode.NULL, False),
            (DisaggregationMode.DECODE, True),
        ):
            with (
                self.subTest(mode=mode.name, hicache=hicache),
                get_disagg().override(disaggregation_mode=mode.value),
            ):
                self.calls.reset_mock()
                s = self._stub_scheduler(hicache=hicache, decode_hicache=False)
                s._record_scheduler_state_for_paused_engine()
                self.assertEqual(self.calls.mock_calls, [call.idle()])


class _TreeCache:
    """The HiCache state is_fully_idle reads. check_hicache_events retires a
    queued write-through and a queued L3 prefetch, as writing_check and
    _drain_ack_prefetch do once the copies are acked."""

    def __init__(self, enable_storage):
        self.enable_storage = enable_storage
        self.ongoing_write_through, self.ongoing_load_back = {}, {}
        self.ongoing_prefetch, self.ongoing_backup = {}, {}
        self.reset = Mock()

    def check_hicache_events(self):
        self.ongoing_write_through.clear()
        self.ongoing_prefetch.clear()

    def transfers_in_flight(self):
        return bool(
            self.ongoing_write_through
            or self.ongoing_load_back
            or self.ongoing_prefetch
            or self.ongoing_backup
        )

    def wait_fenced_writes(self):
        pass


class TestPausedFlushWithPendingHiCacheAcks(unittest.TestCase):
    """flush_cache() behind a paused engine, with the real is_fully_idle and the
    real paused-iteration helper; the tree and the pools are stubbed."""

    def _paused_scheduler(self, storage):
        enter_scope(self, published_topology())
        s = SimpleNamespace(
            disaggregation_mode=current_disaggregation_mode(),
            uocr_runtime=None,
            inflight_steps=[],
        )
        s.request_receiver = SimpleNamespace()
        s.request_receiver.has_pending = MethodType(
            SchedulerRequestReceiver.has_pending, s.request_receiver
        )
        s.pause_state = PauseState()
        s.pause_state.pause()
        self.enterContext(
            get_context().override_server_args(disable_overlap_schedule=True)
        )
        s.last_batch = None
        s.chunked_reqs = IndexedReqList(ListKind.CHUNKED)
        s.running_batch = MagicMock()
        s.running_batch.is_empty.return_value = True
        s.waiting_queue = []
        s.dllm_manager = MagicMock()
        s._pp_microbatches_drained = MagicMock(return_value=True)
        s.grammar_manager = MagicMock()
        s.grammar_manager.grammar_queue = []
        s.enable_hierarchical_cache = True
        s.enable_hicache_storage = storage
        s.enable_decode_hicache = False
        s.enable_unified_cache_external_linker = False
        s.enable_lmcache = False
        s.enable_hisparse = False
        s.prefill_launched_reqs = KeyedReqList(ListKind.PREFILL_LAUNCHED)
        s.running_reqs = []
        s.dllm_config = None
        s.disagg_prefill_bootstrap_queue = None
        s.disagg_prefill_transfer_queue = IndexedReqList(ListKind.PD_SENDING)
        s.disagg_decode_prealloc_queue = None
        s.disagg_decode_transfer_queue = None
        s.hisparse_coordinator = None
        s.decode_offload_manager = None
        s.deferred_responses = DeferredResponses(
            output_streamer=None,
            request_retirer=None,
            send_abort=None,
        )
        s.tree_cache = _TreeCache(enable_storage=storage)
        s._process_storage_prefetch_retries = Mock()
        s.req_to_token_pool = MagicMock()
        s.token_to_kv_pool_allocator = MagicMock()
        s.draft_worker = None
        s.metrics_reporter = MagicMock()
        s.kv_events_publisher = MagicMock()
        s.invariant_checker = MagicMock()
        s.gc_controller = MagicMock()
        return _bind(
            s,
            "flush_cache",
            "is_fully_idle",
            "request_lists",
            "_pending_results",
            "_record_scheduler_state_for_paused_engine",
            "process_paused_linker_io",
            "_process_hicache_events",
        )

    def _assert_flush_needs_one_paused_iteration(self, s):
        self.assertFalse(s.flush_cache())
        s.tree_cache.reset.assert_not_called()

        s._record_scheduler_state_for_paused_engine()

        self.assertTrue(s.flush_cache())
        s.tree_cache.reset.assert_called_once()
        s._process_storage_prefetch_retries.assert_not_called()

    def test_write_through_pending_at_pause_does_not_block_flush(self):
        """A write-through still queued when the engine pauses is retired by the
        next paused iteration, so flush_cache() stops refusing."""
        s = self._paused_scheduler(storage=False)
        s.tree_cache.ongoing_write_through["r"] = object()
        self._assert_flush_needs_one_paused_iteration(s)

    def test_storage_prefetch_pending_at_pause_does_not_block_flush(self):
        """With L3 storage, a prefetch issued when a retract pause requeued its
        request is retired the same way."""
        s = self._paused_scheduler(storage=True)
        s.tree_cache.ongoing_prefetch["r"] = object()
        self._assert_flush_needs_one_paused_iteration(s)


if __name__ == "__main__":
    unittest.main()
