import unittest
from collections import deque
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.disaggregation.mode import DisaggregationMode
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

register_cpu_ci(est_time=11, suite="base-a-test-cpu")


def _make_req(is_retracted: bool, holds_kv: bool = False) -> MagicMock:
    req = MagicMock()
    req.is_retracted = is_retracted
    # Retracted and never-scheduled requests hold no request row.
    req.kv.holds_kv = holds_kv
    return req


class TestSchedulerFlushCacheAfterRetract(unittest.TestCase):
    """Regression coverage for flush_cache() no-oping while the engine is paused.

    With generation paused and running_batch drained, nothing in waiting_queue
    holds KV/pool state: neither requests pause_generation(mode="retract") just
    moved there, nor requests that were never scheduled at all. The latter are
    always present under high concurrency (in-flight targets exceed engine
    parallelism), where gating the flush on them starves weight updates until
    the caller's retry budget times out (reproduced in RL training at 512
    in-flight requests)."""

    def _new_scheduler(self) -> Scheduler:
        scheduler = Scheduler.__new__(Scheduler)
        scheduler.request_receiver = object.__new__(SchedulerRequestReceiver)
        scheduler.pause_state = PauseState()
        scheduler.pause_state.pause()
        scheduler.enable_overlap = False
        scheduler.last_batch = None
        scheduler.cur_batch = None
        scheduler.chunked_reqs = IndexedReqList(ListKind.CHUNKED)
        scheduler.disaggregation_mode = DisaggregationMode.NULL
        scheduler.running_batch = MagicMock()
        scheduler.running_batch.is_empty.return_value = True
        scheduler.result_queue = deque()
        scheduler.waiting_queue = []
        scheduler.dllm_manager = MagicMock()
        scheduler._pp_microbatches_drained = MagicMock(return_value=True)
        scheduler.grammar_manager = MagicMock()
        scheduler.grammar_manager.grammar_queue = []
        scheduler.enable_hierarchical_cache = False
        scheduler.enable_unified_cache_external_linker = False
        scheduler.enable_lmcache = False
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
        scheduler.weight_updater = SimpleNamespace(offload_tags=set())
        scheduler.deferred_responses = DeferredResponses(
            disaggregation_mode=DisaggregationMode.NULL,
            output_streamer=None,
            request_retirer=None,
            send_abort=None,
        )
        scheduler.tree_cache = MagicMock()
        scheduler.req_to_token_pool = MagicMock()
        scheduler.token_to_kv_pool_allocator = MagicMock()
        scheduler.draft_worker = None
        scheduler.metrics_reporter = MagicMock()
        scheduler.invariant_checker = MagicMock()
        scheduler.gc_freezer = MagicMock()
        return scheduler

    def test_flush_cache_succeeds_when_only_retracted_reqs_are_waiting(self):
        scheduler = self._new_scheduler()
        scheduler.waiting_queue = [_make_req(is_retracted=True)]

        self.assertTrue(scheduler.flush_cache())
        scheduler.tree_cache.reset.assert_called_once()
        scheduler.gc_freezer.on_cache_reset.assert_called_once()
        scheduler.req_to_token_pool.clear.assert_called_once()
        scheduler.token_to_kv_pool_allocator.clear.assert_called_once()

    def test_paused_flush_refuses_waiting_req_holding_kv(self):
        """A PD-decode request whose KV has arrived waits holding its request
        row; a paused flush would free KV it still owns."""
        scheduler = self._new_scheduler()
        scheduler.waiting_queue = [
            _make_req(is_retracted=False),
            _make_req(is_retracted=False, holds_kv=True),
        ]

        self.assertFalse(scheduler.flush_cache())
        scheduler.tree_cache.reset.assert_not_called()

    def test_flush_cache_does_not_ignore_waiting_reqs_while_unpaused(self):
        """ignore_waiting is gated on pause_state.paused inside flush_cache — a
        flush issued without pausing first must not be silently permissive."""
        scheduler = self._new_scheduler()
        scheduler.pause_state = PauseState()
        scheduler.waiting_queue = [_make_req(is_retracted=True)]

        self.assertFalse(scheduler.flush_cache())
        scheduler.tree_cache.reset.assert_not_called()

    def test_paused_flush_drains_pending_hicache_events_before_idle_check(self):
        """Paused loops skip per-step HiCache polling; flush_cache() must drain
        completed write-through / load-back acks so it does not time out."""
        scheduler = self._new_scheduler()
        scheduler.enable_hierarchical_cache = True
        scheduler.tree_cache.ongoing_write_through = {1: "pending_wt"}
        scheduler.tree_cache.ongoing_load_back = {2: "pending_lb"}
        scheduler.tree_cache.enable_storage = False

        def _drain():
            scheduler.tree_cache.ongoing_write_through.clear()
            scheduler.tree_cache.ongoing_load_back.clear()

        scheduler.tree_cache.check_hicache_events.side_effect = _drain

        with patch(
            "sglang.srt.managers.scheduler.current_platform.synchronize"
        ) as sync_mock:
            self.assertTrue(scheduler.flush_cache())

        sync_mock.assert_called_once()
        scheduler.tree_cache.check_hicache_events.assert_called_once()
        scheduler.tree_cache.reset.assert_called_once()

    def test_paused_flush_drains_decode_offload_progress_before_idle_check(self):
        """Paused decode engines with KV offload must also retire completed
        offload copies before is_fully_idle() checks ongoing_offload."""
        scheduler = self._new_scheduler()
        scheduler.disaggregation_mode = DisaggregationMode.DECODE
        offload_mgr = MagicMock()
        offload_mgr.ongoing_offload = {1: "pending_offload"}
        offload_mgr.check_offload_progress.side_effect = (
            lambda: offload_mgr.ongoing_offload.clear()
        )
        scheduler.decode_offload_manager = offload_mgr

        with patch(
            "sglang.srt.managers.scheduler.current_platform.synchronize"
        ) as sync_mock:
            self.assertTrue(scheduler.flush_cache())

        sync_mock.assert_called_once()
        offload_mgr.check_offload_progress.assert_called_once()
        scheduler.tree_cache.reset.assert_called_once()

    def test_unpaused_flush_does_not_drain_hicache_events(self):
        scheduler = self._new_scheduler()
        scheduler.pause_state = PauseState()
        scheduler.enable_hierarchical_cache = True
        scheduler.tree_cache.ongoing_write_through = {1: "pending_wt"}
        scheduler.tree_cache.ongoing_load_back = {}
        scheduler.tree_cache.enable_storage = False

        self.assertFalse(scheduler.flush_cache())
        scheduler.tree_cache.check_hicache_events.assert_not_called()
        scheduler.tree_cache.reset.assert_not_called()


if __name__ == "__main__":
    unittest.main()
