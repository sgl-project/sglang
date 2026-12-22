import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.runtime_context import get_context, get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import (
    enter_scope,
    maybe_stub_sgl_kernel,
    published_topology,
)

maybe_stub_sgl_kernel()

from sglang.srt.managers import mm_schedule
from sglang.srt.managers.req import Req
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
    move,
)
from sglang.srt.managers.scheduler_components.request_receiver import (
    SchedulerRequestReceiver,
)
from sglang.srt.managers.scheduler_components.weight_updater import (
    SchedulerWeightUpdaterManager,
)
from sglang.srt.mem_cache.multimodal_cache import EmbeddingResult, MultiModalStaticCache
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.session.session_controller import Session
from sglang.test.scheduler_test_utils import release_only_retirer

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _make_req(is_retracted: bool, holds_kv: bool = False) -> Req:
    req = Req("waiting", "", [1], SamplingParams(max_new_tokens=1))
    req.is_retracted = is_retracted
    if holds_kv:
        req.kv.req_pool_idx = 0
    return req


class TestSchedulerFlushCacheAfterRetract(unittest.TestCase):
    """Regression coverage for flush_cache() no-oping while the engine is paused.

    A paused update can leave hundreds of replayable requests queued.
    Waiting for those requests to drain would starve the update. A queued
    request that owns a row must still prevent reset.
    """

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
        scheduler.deferred_responses = DeferredResponses(
            output_streamer=None,
            request_retirer=None,
            send_abort=None,
        )
        scheduler.tree_cache = MagicMock()
        scheduler.request_retirer = release_only_retirer(scheduler.tree_cache)
        scheduler.request_retirer.send_abort_output = MagicMock()
        scheduler.req_to_token_pool = MagicMock()
        scheduler.token_to_kv_pool_allocator = MagicMock()
        scheduler.draft_worker = None
        scheduler.metrics_reporter = MagicMock()
        scheduler.invariant_checker = MagicMock()
        scheduler.gc_controller = MagicMock()
        return scheduler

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

    def test_paused_reset_retires_only_continuations_that_need_the_old_state(self):
        scheduler = self._new_scheduler()
        queue = scheduler.waiting_queue = IndexedReqList(ListKind.WAITING)
        continuation, first, replay = (_make_req(False) for _ in range(3))
        for req, consumed in ((continuation, 128), (first, 0)):
            req.session = Session(256, streaming=True, attention_eviction=True)
            req.session._inflight_req = req
            state = req.session.eviction_state
            state.physical_tokens = consumed
            req.eviction_request = state.prepare(
                [1], [[consumed]] * 3, evict_to=None, prefill_only=False
            )
            self.assertEqual(req.eviction_request.previous_committed_len, 0)
            self.assertFalse(req.kv.holds_kv)
        move([continuation, first, replay], queue)

        scheduler.running_batch.is_empty.return_value = False
        self.assertFalse(scheduler.flush_cache(empty_cache=False))
        self.assertEqual(list(queue), [continuation, first, replay])
        self.assertTrue(continuation.session._inflight)
        scheduler.tree_cache.reset.assert_not_called()

        scheduler.running_batch.is_empty.return_value = True
        with get_parallel().override(tp_group=SimpleNamespace(cpu_group=None)):
            updater = SchedulerWeightUpdaterManager(
                tp_worker=MagicMock(),
                draft_worker=None,
                memory_saver_adapter=None,
                flush_cache=scheduler.flush_cache,
                is_fully_idle=scheduler.is_fully_idle,
                scheduler=scheduler,
            )
        result = updater.flush_cache_after_weight_update(
            SimpleNamespace(flush_cache=True, torch_empty_cache=False), True, "updated"
        )
        self.assertEqual(result, (True, "updated"))
        scheduler.tree_cache.reset.assert_called_once()
        self.assertEqual(list(queue), [first, replay])
        self.assertTrue(first.session._inflight)
        self.assertFalse(continuation.session._inflight)
        self.assertIsNone(continuation.eviction_request)
        send = scheduler.request_retirer.send_abort_output
        send.assert_called_once()
        self.assertIs(send.call_args.args[1], continuation)
        self.assertEqual(send.call_args.args[0].finished_reason["status_code"], 503)

    def test_flush_refuses_dllm_block_between_overlap_steps(self):
        scheduler = self._new_scheduler()
        scheduler.pause_state.resume()
        scheduler.dllm_config = MagicMock()
        # A drain tick can leave both last_batch and inflight_steps empty
        # while a block still needs its final KV refresh.
        scheduler.dllm_manager.waiting_queue = [
            _make_req(is_retracted=False, holds_kv=True)
        ]
        with get_context().override_server_args(disable_overlap_schedule=False):
            self.assertFalse(scheduler.flush_cache(empty_cache=False))
            scheduler.tree_cache.reset.assert_not_called()
            scheduler.dllm_manager.waiting_queue.clear()
            self.assertTrue(scheduler.flush_cache(empty_cache=False))

    def test_paused_flush_ignores_only_dllm_requests_without_kv(self):
        scheduler = self._new_scheduler()
        scheduler.dllm_config = MagicMock()
        scheduler.dllm_manager.waiting_queue = [
            _make_req(is_retracted=False),
            _make_req(is_retracted=False, holds_kv=True),
        ]
        self.assertFalse(scheduler.flush_cache(empty_cache=False))
        scheduler.tree_cache.reset.assert_not_called()

        scheduler.dllm_manager.waiting_queue.pop()
        self.assertFalse(scheduler.is_fully_idle())
        self.assertTrue(scheduler.flush_cache(empty_cache=False))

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
