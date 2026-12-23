import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import (
    enter_scope,
    maybe_stub_sgl_kernel,
    published_topology,
)

maybe_stub_sgl_kernel()

from sglang.srt.managers import mm_schedule
from sglang.srt.managers.io_struct import PauseGenerationReqInput
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components.deferred_responses import (
    DeferredResponses,
)
from sglang.srt.managers.scheduler_components.inflight_steps import InflightSteps
from sglang.srt.managers.scheduler_components.pause_state import PauseState
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    KeyedReqList,
    ListKind,
)
from sglang.srt.managers.scheduler_components.request_receiver import (
    SchedulerRequestReceiver,
)
from sglang.srt.mem_cache.multimodal_cache import EmbeddingResult, MultiModalStaticCache

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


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
        enter_scope(self, published_topology())
        scheduler = Scheduler.__new__(Scheduler)
        scheduler.request_receiver = object.__new__(SchedulerRequestReceiver)
        object.__setattr__(scheduler.request_receiver, "input_blocker", None)
        scheduler.pause_state = PauseState()
        scheduler.pause_state.pause()
        self.enterContext(
            get_context().override_server_args(disable_overlap_schedule=True)
        )
        scheduler.last_batch = None
        scheduler.cur_batch = None
        scheduler.chunked_reqs = IndexedReqList(ListKind.CHUNKED)
        scheduler.running_batch = MagicMock()
        scheduler.running_batch.is_empty.return_value = True
        scheduler.inflight_steps = InflightSteps()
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
        scheduler.gc_controller = MagicMock()
        return scheduler

    def test_flush_cache_succeeds_after_a_retract_pause_with_hicache_copies_in_flight(
        self,
    ):
        """A weight update pauses with retract and then flushes. Only the running
        loop polls HiCache copies, so one still in flight when the pause arrives
        must not leave the flush refused for the whole pause."""
        scheduler = self._new_scheduler()
        scheduler.pause_state = PauseState()
        scheduler.enable_overlap_mlx = False
        scheduler.kv_events_publisher = MagicMock()
        scheduler.running_batch.reqs = []
        scheduler.enable_hierarchical_cache = True
        tree_cache = scheduler.tree_cache
        tree_cache.enable_storage = False
        tree_cache.ongoing_write_through = {1: "backup"}
        tree_cache.ongoing_load_back = {2: "load-back"}

        def drain():
            tree_cache.ongoing_write_through.clear()
            tree_cache.ongoing_load_back.clear()

        tree_cache.drain_host_transfers.side_effect = drain

        scheduler.pause_generation(PauseGenerationReqInput(mode="retract"))

        self.assertTrue(scheduler.flush_cache())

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

    def test_flush_cache_drops_cached_mm_embeddings(self):
        """Encoder outputs cached before a weight update must not survive the flush."""
        cache = MultiModalStaticCache(max_size=1 << 20)
        cache.set(mm_hash=1, embedding=EmbeddingResult(embedding=torch.zeros(4, 8)))
        scheduler = self._new_scheduler()

        with patch.object(mm_schedule, "embedding_cache", cache):
            self.assertTrue(scheduler.flush_cache())

        self.assertEqual(len(cache), 0)


if __name__ == "__main__":
    unittest.main()
