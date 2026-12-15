"""Idle gaps must not inflate prefill busy time or decode timing samples."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components.inflight_steps import InflightSteps
from sglang.srt.managers.scheduler_components.pause_state import PauseState
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    KeyedReqList,
    ListKind,
)
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import (
    CustomTestCase,
    enter_scope,
    published_topology,
)

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class _BeforeModelForward(Exception):
    pass


def _make_scheduler(schedule):
    scheduler = Scheduler.__new__(Scheduler)
    scheduler.weight_updater = SimpleNamespace(
        take_held_control_requests=lambda received: received
    )
    scheduler.enable_unified_cache_external_linker = False
    scheduler.running_reqs = KeyedReqList(ListKind.DECODING)
    scheduler.prefill_launched_reqs = KeyedReqList(ListKind.PREFILL_LAUNCHED)
    scheduler.tp_size = get_parallel().tp_size
    scheduler.dp_tp_group = SimpleNamespace(
        world_size=get_parallel().attn_tp_size
        if get_parallel().attn_dp_enabled
        else get_parallel().tp_size
    )
    scheduler.gracefully_exit = False
    scheduler.pause_state = PauseState()
    scheduler.kv_release_gate = None
    scheduler._sched_idled = False
    scheduler._prev_step = None
    scheduler._prev_prefill_end_ts = None
    scheduler.forward_ct = 0
    scheduler.processed_tokens_counter = 0
    scheduler.spec_algorithm = SpeculativeAlgorithm.NONE
    scheduler.enable_continuous_input_polling = False
    scheduler.is_generation = True
    scheduler.dllm_config = None
    get_context().override("test", disaggregation_mode="prefill")
    scheduler._poll_timeout_aborts = Mock(return_value=[])
    scheduler.scheduler_stage_metrics = None
    scheduler.metrics_reporter = SimpleNamespace(record_scheduler_active=Mock())
    scheduler.invariant_checker = Mock()
    scheduler.scripted_scheduler_hook = SimpleNamespace(
        on_run_batch=Mock(side_effect=_BeforeModelForward)
    )
    scheduler.profiler_manager = SimpleNamespace(_profile_batch_predicate=Mock())
    scheduler.total_prefill_busy_us = 0
    scheduler.total_prefill_uncached_tokens = 0
    scheduler.total_prefill_steps = 0
    scheduler.decode_moment_totals = [0.0] * 6
    scheduler.running_batch = ScheduleBatch(reqs=[])
    scheduler.last_batch = None
    scheduler.inflight_steps = InflightSteps()
    scheduler.chunked_reqs = IndexedReqList(ListKind.CHUNKED)
    scheduler._pending_chunked_abort_req = None
    scheduler.waiting_queue = IndexedReqList(ListKind.WAITING)
    scheduler.disagg_prefill_transfer_queue = []
    scheduler.disagg_decode_transfer_queue = SimpleNamespace(
        queue=[], staging_handler=None
    )
    scheduler.enable_staging = False
    scheduler.request_receiver = SimpleNamespace(
        recv_requests=Mock(side_effect=[[]] * len(schedule) + [StopIteration])
    )
    scheduler.process_input_requests = Mock()
    scheduler.disagg_prefill_bootstrap_queue = SimpleNamespace(
        move_bootstrapped=Mock(return_value=[])
    )
    scheduler.disagg_decode_prealloc_queue = SimpleNamespace(
        prefetch_prefill_dp_rank_queries=Mock(), queue=[]
    )
    scheduler.process_decode_queue = Mock(return_value=False)
    scheduler.ngram_embedding_manager = SimpleNamespace(
        prepare_for_forward=lambda batch, chunked_req: batch
    )
    scheduled_batches = iter(schedule)
    # Intake ends the test; extra admission attempts simply find no work.
    next_plan = Mock(
        side_effect=lambda *args, **kwargs: SimpleNamespace(
            running_batch=scheduler.running_batch,
            batch_to_run=next(scheduled_batches, None),
        )
    )
    scheduler.get_next_disagg_prefill_batch_to_run = next_plan
    scheduler.get_next_disagg_decode_batch_to_run = next_plan
    scheduler.get_next_batch_to_run = next_plan
    scheduler.get_new_batch_prefill = next_plan
    scheduler.should_process_last_batch_early = Mock(return_value=False)
    scheduler._war_barrier_is_coarse = Mock(return_value=True)
    scheduler._apply_war_barrier = Mock()
    scheduler.process_disagg_prefill_transfer_queue = Mock()
    scheduler.on_idle = Mock()
    return scheduler


class TestPrefillOverlapShutdownVote(CustomTestCase):
    """On shutdown the overlap prefill loop launches nothing new, yet still runs
    the one batch selection whose MLP-sync gather carries a group-local
    ShutdownReq to the other attention-DP ranks."""

    def setUp(self):
        super().setUp()
        enter_scope(self, published_topology(role="scheduler"))

    def _selections_after_shutdown(self, vote_pending: bool) -> int:
        scheduler = _make_scheduler([None])

        def honor_shutdown(**kwargs):
            scheduler.gracefully_exit = True
            return True

        scheduler.ingest_requests = Mock(side_effect=honor_shutdown)
        scheduler.dp_attn_adapter = SimpleNamespace(
            shutdown_vote_pending=lambda: vote_pending
        )
        Scheduler.event_loop_overlap_disagg_prefill(scheduler)
        return scheduler.get_next_disagg_prefill_batch_to_run.call_count

    def test_unsent_vote_still_reaches_the_gather(self):
        self.assertEqual(self._selections_after_shutdown(vote_pending=True), 1)

    def test_no_new_selection_without_a_vote_to_send(self):
        self.assertEqual(self._selections_after_shutdown(vote_pending=False), 0)


if __name__ == "__main__":
    unittest.main()
