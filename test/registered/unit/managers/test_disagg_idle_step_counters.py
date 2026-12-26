"""Disaggregated prefill overlap loop shutdown-vote selection behavior."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components.inflight_steps import InflightSteps
from sglang.srt.managers.scheduler_components.pause_state import PauseState
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    ListKind,
)
from sglang.srt.runtime_context import get_context
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import (
    CustomTestCase,
    enter_scope,
    published_topology,
)

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def _make_scheduler():
    scheduler = Scheduler.__new__(Scheduler)
    scheduler.gracefully_exit = False
    scheduler.pause_state = PauseState()
    scheduler._sched_idled = False
    scheduler.spec_algorithm = SpeculativeAlgorithm.NONE
    scheduler.is_generation = True
    scheduler.dllm_config = None
    get_context().override("test", disaggregation_mode="prefill")
    scheduler.invariant_checker = Mock()
    scheduler.running_batch = ScheduleBatch(reqs=[])
    scheduler.last_batch = None
    scheduler.inflight_steps = InflightSteps()
    scheduler.chunked_reqs = IndexedReqList(ListKind.CHUNKED)
    scheduler.waiting_queue = IndexedReqList(ListKind.WAITING)
    scheduler.disagg_prefill_bootstrap_queue = SimpleNamespace(
        move_bootstrapped=Mock(return_value=[])
    )
    scheduler.ngram_embedding_manager = SimpleNamespace(
        prepare_for_forward=lambda batch, chunked_req: batch
    )
    scheduler.get_next_disagg_prefill_batch_to_run = Mock(
        return_value=SimpleNamespace(
            running_batch=scheduler.running_batch,
            batch_to_run=None,
        )
    )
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
        scheduler = _make_scheduler()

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
