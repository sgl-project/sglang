"""Boundary tests for the scheduler's waiting / running request timeouts.

The poll is pure bookkeeping over timestamps -- no model, no GPU, no draft
worker -- so it is driven here directly instead of through a server. The 503
reaching the client is covered by scheduler/test_scheduler_control.py.
"""

import time
import unittest
from collections import deque
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import (
    CustomTestCase,
    enter_scope,
    maybe_stub_sgl_kernel,
    published_topology,
)

maybe_stub_sgl_kernel()

from sglang.srt.managers.io_struct import AbortReq, msgpack_decode, msgpack_encode
from sglang.srt.managers.req_types import FINISH_ABORT
from sglang.srt.managers.schedule_batch import Req
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    ListKind,
    move,
)
from sglang.srt.mem_cache.base_prefix_cache import (
    CacheRequestHandle,
    CacheRequestOutcome,
)
from sglang.test.scheduler_test_utils import (
    FakeReq,
    empty_request_lists,
    idle_penalty_status_pool,
)

register_cpu_ci(est_time=11, suite="base-a-test-cpu")


class _FakeReq(FakeReq):
    release_mm_inputs_on_abort = Req.release_mm_inputs_on_abort
    request_finish = Req.request_finish
    finish_outside_step = Req.finish_outside_step
    get_mm_token_counts = MagicMock()

    def __init__(self, rid, wait_entry=0.0, forward_entry=0.0, is_finished=False):
        self.rid = rid
        self.cache_request_handle = CacheRequestHandle(rid, 0)
        self.to_finish = None
        self.beam_group = None
        self.session = None
        self.multimodal_inputs = None
        self._finished = is_finished
        self.finished_reason = None
        self.output_ids = []
        self.weight_version_events = []
        self.prefill_weight_versions = None
        self.kv = SimpleNamespace(
            holds_kv=False, holds_mamba=False, retraction_backup=None
        )
        self.time_stats = SimpleNamespace(
            wait_queue_entry_time=wait_entry,
            forward_entry_time=forward_entry,
            trace_ctx=MagicMock(),
        )

    def finished(self):
        return self._finished or self.finished_reason is not None


def _req(
    rid: str, *, wait_entry: float = 0.0, forward_entry: float = 0.0, finished=False
):
    return _FakeReq(rid, wait_entry, forward_entry, finished)


def _batch(reqs):
    return SimpleNamespace(reqs=reqs, is_empty=lambda: not reqs)


def _scheduler(waiting_queue, running_reqs=(), last_batch_reqs=()):
    s = Scheduler.__new__(Scheduler)
    empty_request_lists(s)
    s.enable_continuous_input_polling = False
    s.result_queue = deque()
    move(waiting_queue, s.waiting_queue)
    s.enable_hierarchical_cache = False
    s.enable_hicache_storage = False
    s.enable_unified_cache_external_linker = False
    s.ipc_channels = SimpleNamespace(send_to_tokenizer=MagicMock())
    s.rust_server = None
    s.output_streamer = MagicMock()
    s.beam_coordinator = MagicMock()
    s.hisparse_coordinator = None
    s.tree_cache = MagicMock()
    s.running_batch = _batch(list(running_reqs))
    s.last_batch = _batch(list(last_batch_reqs)) if last_batch_reqs else None
    return s


class TestQueuedLimitAbort(CustomTestCase):
    def setUp(self):
        patcher = patch(
            "sglang.srt.managers.utils.get_serving",
            return_value=SimpleNamespace(weight_version="v0"),
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_hicache_without_storage_uses_common_abort_cleanup(self):
        candidate = _req("candidate", wait_entry=1.0)
        candidate.priority = 0
        incoming = _req("incoming", wait_entry=2.0)
        incoming.priority = 1

        s = _scheduler([candidate])
        s.max_queued_requests = 1
        s.enable_priority_scheduling = True
        s.schedule_low_priority_values_first = False
        s.enable_hierarchical_cache = True
        s.tree_cache = MagicMock(spec=["finish"])
        s.penalty_status_pool = idle_penalty_status_pool()
        s.init_request_retirer()

        self.assertFalse(s._abort_on_queued_limit(incoming))

        s.tree_cache.finish.assert_called_once_with(
            candidate.cache_request_handle, CacheRequestOutcome.ABORT
        )
        self.assertEqual(list(s.waiting_queue), [])

    def test_evicted_request_releases_the_memory_it_holds(self):
        """An evicted waiting request gives back its mamba slot, as every other
        queued abort does; otherwise the slot leaks."""
        candidate = _req("candidate", wait_entry=1.0)
        candidate.priority = 0
        candidate.kv.holds_mamba = True
        incoming = _req("incoming", wait_entry=2.0)
        incoming.priority = 1
        s = _scheduler([candidate])
        s.max_queued_requests = 1
        s.enable_priority_scheduling = True
        s.schedule_low_priority_values_first = False
        s.penalty_status_pool = idle_penalty_status_pool()
        s.init_request_retirer()

        with patch(
            "sglang.srt.managers.scheduler_components.request_retirer.release_kv_cache"
        ) as release:
            self.assertFalse(s._abort_on_queued_limit(incoming))

        release.assert_called_once_with(candidate, s.tree_cache, checkpoint=False)

    def test_evicting_the_incoming_rid_also_answers_the_incoming_request(self):
        """An evicted request sharing the incoming rid refuses the incoming one,
        which is retired like any refusal, with its own abort."""
        candidate = _req("same", wait_entry=1.0)
        candidate.priority = 0
        incoming = _req("same", wait_entry=2.0)
        incoming.priority = 1
        s = _scheduler([candidate])
        s.max_queued_requests = 1
        s.enable_priority_scheduling = True
        s.schedule_low_priority_values_first = False
        s.penalty_status_pool = idle_penalty_status_pool()
        s.init_request_retirer()

        self.assertTrue(s._abort_on_queued_limit(incoming))

        self.assertTrue(candidate.finished() and incoming.finished())
        self.assertEqual(s.ipc_channels.send_to_tokenizer.send_output.call_count, 2)


class TestWaitingTimeout(CustomTestCase):
    def test_emits_only_reqs_past_the_deadline_and_keeps_queue_intact(self):
        now = time.perf_counter()
        stale = _req("stale", wait_entry=now - 10)
        fresh = _req("fresh", wait_entry=now)
        s = _scheduler([stale, fresh])

        with envs.SGLANG_REQ_WAITING_TIMEOUT.override(1.0):
            aborts = s._poll_timeout_aborts()

        self.assertEqual([a.rid for a in aborts], ["stale"])
        self.assertEqual(aborts[0].finished_reason["type"], "abort")
        # The poll emits only; removal happens on every rank via the broadcast.
        self.assertEqual([r.rid for r in s.waiting_queue], ["stale", "fresh"])

    def test_unset_entry_time_is_never_emitted(self):
        # 0 is the "not yet stamped" sentinel; the guard is `0 < entry_time`.
        s = _scheduler([_req("unstamped", wait_entry=0.0)])
        with envs.SGLANG_REQ_WAITING_TIMEOUT.override(1e-9):
            self.assertEqual(s._poll_timeout_aborts(), [])

    def test_disabled_timeout_is_a_no_op(self):
        s = _scheduler([_req("stale", wait_entry=time.perf_counter() - 100)])
        with envs.SGLANG_REQ_WAITING_TIMEOUT.override(0):
            self.assertEqual(s._poll_timeout_aborts(), [])


class TestQueuedAbort(CustomTestCase):
    def setUp(self):
        enter_scope(self, published_topology())
        patcher = patch(
            "sglang.srt.managers.utils.get_serving",
            return_value=SimpleNamespace(weight_version="v0"),
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_popped_request_is_finished_and_a_later_abort_skips_it(self):
        req = _req("queued")
        # Still listed in the last batch, as a requeued or dLLM request is.
        s = _scheduler([req], last_batch_reqs=[req])
        s.disaggregation_mode = DisaggregationMode.NULL
        s.mm_receiver = None
        s.dllm_config = None
        s.grammar_manager = MagicMock()
        s.penalty_status_pool = idle_penalty_status_pool()
        s.init_request_retirer()
        s.request_retirer._detach = MagicMock()

        s.abort_request(AbortReq(rid="queued"))
        s.abort_request(AbortReq(abort_all=True))

        self.assertIsInstance(req.finished_reason, FINISH_ABORT)
        self.assertIsNone(req.to_finish)
        s.request_retirer._detach.assert_called_once_with(req)
        s.tree_cache.finish.assert_called_once_with(
            req.cache_request_handle, CacheRequestOutcome.ABORT
        )

    def test_hisparse_staged_request_is_finished_at_its_next_step(self):
        req = _req("staged")
        # Prefilled, in no batch, waiting for its host copy to land.
        staging = IndexedReqList(ListKind.HISPARSE_STAGING, req_of=lambda x: x.req)
        move([SimpleNamespace(req=req)], staging)
        s = _scheduler([])
        s.disaggregation_mode = DisaggregationMode.NULL
        s.hisparse_coordinator = SimpleNamespace(
            ack_staging_queue=staging,
            request_lists=lambda: {ListKind.HISPARSE_STAGING: staging},
        )
        s.mm_receiver = None
        s.dllm_config = None
        s.grammar_manager = MagicMock()

        s.abort_request(AbortReq(rid="staged"))

        self.assertIsInstance(req.to_finish, FINISH_ABORT)


class TestTimeoutAbortMatching(CustomTestCase):
    def setUp(self):
        enter_scope(self, published_topology())
        patcher = patch(
            "sglang.srt.managers.utils.get_serving",
            return_value=SimpleNamespace(weight_version="v0"),
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_timeout_spares_prefix_related_waiting_and_running_requests(self):
        """Timing out job_1 must leave fresh batch siblings job_10 and job_11 alive."""
        for phase in ("waiting", "running"):
            with self.subTest(phase=phase):
                now = time.perf_counter()
                stale = _req("job_1", wait_entry=now - 10, forward_entry=now - 10)
                queued = _req("job_10", wait_entry=now)
                running = _req("job_11", forward_entry=now)
                s = _scheduler(
                    [queued, stale] if phase == "waiting" else [queued],
                    running_reqs=[running, stale] if phase == "running" else [running],
                )
                s.disaggregation_mode = DisaggregationMode.NULL
                s.penalty_status_pool = idle_penalty_status_pool()
                s.init_request_retirer()

                with (
                    envs.SGLANG_REQ_WAITING_TIMEOUT.override(1.0),
                    envs.SGLANG_REQ_RUNNING_TIMEOUT.override(1.0),
                ):
                    aborts = s._poll_timeout_aborts()
                self.assertEqual([abort.rid for abort in aborts], ["job_1"])
                # Timeout messages cross IPC before every rank applies them.
                s.abort_request(msgpack_decode(msgpack_encode(aborts[0])))

                if phase == "waiting":
                    self.assertIsInstance(stale.finished_reason, FINISH_ABORT)
                else:
                    self.assertIsInstance(stale.to_finish, FINISH_ABORT)
                    self.assertEqual(stale.to_finish.status_code, 503)
                self.assertEqual(list(s.waiting_queue), [queued])
                self.assertFalse(queued.finished())
                self.assertIsNone(queued.to_finish)
                self.assertFalse(running.finished())
                self.assertIsNone(running.to_finish)

    def test_explicit_prefix_and_abort_all_still_cancel_groups(self):
        """Exact timeout targeting must preserve explicit group cancellation."""
        for abort in (AbortReq(rid="job_1"), AbortReq(abort_all=True)):
            with self.subTest(abort_all=abort.abort_all):
                reqs = [_req(rid) for rid in ("job_1", "job_10", "other")]
                s = _scheduler([], running_reqs=reqs)
                s.disaggregation_mode = DisaggregationMode.NULL
                s.abort_request(msgpack_decode(msgpack_encode(abort)))
                self.assertIsInstance(reqs[0].to_finish, FINISH_ABORT)
                self.assertIsInstance(reqs[1].to_finish, FINISH_ABORT)
                if abort.abort_all:
                    self.assertIsInstance(reqs[2].to_finish, FINISH_ABORT)
                else:
                    self.assertIsNone(reqs[2].to_finish)


class TestRunningTimeout(CustomTestCase):
    def setUp(self):
        enter_scope(self, published_topology())

    def test_emits_only_stale_unfinished_reqs_without_marking(self):
        now = time.perf_counter()
        stale = _req("stale", forward_entry=now - 10)
        fresh = _req("fresh", forward_entry=now)
        done = _req("done", forward_entry=now - 10, finished=True)
        s = _scheduler([], running_reqs=[stale, fresh, done])

        with envs.SGLANG_REQ_RUNNING_TIMEOUT.override(1.0):
            aborts = s._poll_timeout_aborts()

        self.assertEqual([a.rid for a in aborts], ["stale"])
        # to_finish is set by abort_request() on every rank, not by the poll.
        self.assertIsNone(stale.to_finish)
        self.assertIsNone(fresh.to_finish)
        self.assertIsNone(done.to_finish, "a finished req must not be aborted")

    def test_req_in_both_running_and_last_batch_is_emitted_once(self):
        stale = _req("stale", forward_entry=time.perf_counter() - 10)
        s = _scheduler([], running_reqs=[stale], last_batch_reqs=[stale])
        with envs.SGLANG_REQ_RUNNING_TIMEOUT.override(1.0):
            aborts = s._poll_timeout_aborts()
        self.assertEqual([a.rid for a in aborts], ["stale"])

    def test_pending_abort_is_not_emitted_again_while_forward_is_running(self):
        stale = _req("stale", forward_entry=time.perf_counter() - 10)
        fresh = _req("fresh", forward_entry=time.perf_counter())
        s = _scheduler([], last_batch_reqs=[fresh])
        s.enable_continuous_input_polling = True
        s.result_queue = deque([(_batch([stale]), None), (s.last_batch, None)])
        s.disaggregation_mode = DisaggregationMode.PREFILL
        s.mm_receiver = None
        s.dllm_config = None
        s.grammar_manager = MagicMock()
        s.disagg_prefill_bootstrap_queue = SimpleNamespace(
            queue=IndexedReqList(ListKind.PD_BOOTSTRAP)
        )
        with envs.SGLANG_REQ_RUNNING_TIMEOUT.override(1.0):
            aborts = s._poll_timeout_aborts()
            self.assertEqual([abort.rid for abort in aborts], ["stale"])
            # The broadcast abort marks to_finish before the GPU result arrives.
            s.abort_request(aborts[0])
            self.assertIsInstance(stale.to_finish, FINISH_ABORT)
            self.assertIsNone(fresh.to_finish)
            self.assertFalse(stale.finished())
            for _ in range(3):
                self.assertEqual(s._poll_timeout_aborts(), [])

    def test_queued_result_remains_visible_after_a_new_forward_launches(self):
        now = time.perf_counter()
        older = _req("older", forward_entry=now - 10)
        newer = _req("newer", forward_entry=now - 10)
        for pp_size in (1, 2):
            with (
                self.subTest(pp_size=pp_size),
                get_parallel().override(pp_size=pp_size),
            ):
                # Polling re-enters intake before last_batch advances to newer.
                last_req = older if pp_size == 1 else newer
                s = _scheduler([], last_batch_reqs=[last_req])
                s.enable_continuous_input_polling = pp_size == 1
                s.running_mbs = [s.running_batch]
                s.mbs = [s.last_batch, _batch([older])]
                if pp_size == 1:
                    s.result_queue = deque(
                        [(_batch([older]), None), (_batch([newer]), None)]
                    )

                with envs.SGLANG_REQ_RUNNING_TIMEOUT.override(1.0):
                    aborts = s._poll_timeout_aborts()
                    # Abort and weight-version updates share this request inventory.
                    self.assertEqual(s.collect_inflight_reqs(), {older, newer})

                self.assertEqual(
                    [a.rid for a in aborts],
                    ["older", "newer"] if pp_size == 1 else ["newer", "older"],
                )
                self.assertEqual(len(s.result_queue), 2 if pp_size == 1 else 0)

    def test_unset_forward_entry_time_is_never_emitted(self):
        s = _scheduler([], running_reqs=[_req("unstamped", forward_entry=0.0)])
        with envs.SGLANG_REQ_RUNNING_TIMEOUT.override(1e-9):
            self.assertEqual(s._poll_timeout_aborts(), [])

    def test_empty_batch_and_disabled_timeout_are_no_ops(self):
        s = _scheduler([])
        with envs.SGLANG_REQ_RUNNING_TIMEOUT.override(1.0):
            self.assertEqual(s._poll_timeout_aborts(), [])
        stale = _req("stale", forward_entry=time.perf_counter() - 100)
        s = _scheduler([], running_reqs=[stale])
        with envs.SGLANG_REQ_RUNNING_TIMEOUT.override(0):
            self.assertEqual(s._poll_timeout_aborts(), [])


if __name__ == "__main__":
    unittest.main()
