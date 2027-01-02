"""A paused scheduler keeps reaping HiCache events, so a flush can succeed."""

import unittest
from types import MethodType, SimpleNamespace
from unittest.mock import MagicMock, Mock

from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import (
    enter_scope,
    maybe_stub_sgl_kernel,
    published_topology,
)

maybe_stub_sgl_kernel()

from sglang.srt.disaggregation.mode import current_disaggregation_mode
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

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _bind(state, *methods):
    """Bind the Scheduler's own `methods` to `state`, which holds only the
    fields they read."""
    for name in methods:
        setattr(state, name, MethodType(getattr(Scheduler, name), state))
    return state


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
        s.spec_worker = None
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
