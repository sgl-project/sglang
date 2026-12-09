"""PP prefill stages must release each transfer in the same iteration and the same way.

Each PP stage sends the KV of its own layers, so its sender can conclude a
transfer at a different time, or with a different result, than the other
stages. PP0 decides from every stage's status in PPConsensusStore and forwards
the decision; every stage applies it instead of its own local poll.
"""

import threading
import time
import unittest
from collections import deque
from contextlib import contextmanager
from functools import partial
from http import HTTPStatus
from types import SimpleNamespace
from unittest.mock import Mock, patch

from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.disaggregation import prefill as prefill_module  # noqa: E402
from sglang.srt.disaggregation import utils  # noqa: E402
from sglang.srt.disaggregation.base import KVPoll  # noqa: E402
from sglang.srt.disaggregation.common import conn as conn_module  # noqa: E402
from sglang.srt.disaggregation.common.conn import (  # noqa: E402
    CommonKVManager,
    CommonKVSender,
    _pp_held_key,
)
from sglang.srt.disaggregation.mode import DisaggregationMode  # noqa: E402
from sglang.srt.disaggregation.pp_consensus_store import (  # noqa: E402
    PPConsensusStore,
)
from sglang.srt.disaggregation.prefill import (  # noqa: E402
    SchedulerDisaggregationPrefillMixin,
)
from sglang.srt.disaggregation.utils import (  # noqa: E402
    ABORT_REASON_DECODE,
    ABORT_REASON_REQUEST,
    ReqToMetadataIdxAllocator,
    TransferBackend,
    poll_and_all_reduce_transfer_release,
)
from sglang.srt.distributed.pp_sync_window import PPSyncSendWindow  # noqa: E402
from sglang.srt.managers.req_types import FINISH_LENGTH  # noqa: E402
from sglang.srt.managers.scheduler_components.request_list import (  # noqa: E402
    IndexedReqList,
    ListKind,
    move,
)
from sglang.srt.runtime_context import get_parallel  # noqa: E402
from sglang.test.ci.ci_register import register_cpu_ci  # noqa: E402
from sglang.test.scheduler_test_utils import (  # noqa: E402
    FakeReq,
    leaving_retirer,
)

register_cpu_ci(est_time=12, suite="base-a-test-cpu")


class _PPGroup:
    """In-process stand-in for the PP CPU group shared by both stages."""

    def __init__(self):
        self._broadcast = None
        self._inflight = deque()
        self.sends = 0

    def broadcast_object(self, obj, src=0):
        if obj is not None:
            self._broadcast = obj
        return self._broadcast

    def send_object(self, obj, dst, async_send=False, tag=0):
        self.sends += 1
        self._inflight.append(obj)
        return []

    def recv_object(self, src, tag=0):
        return self._inflight.popleft()


class _Sender:
    """Reads the stage's real store the way CommonKVSender does."""

    wait_transfer_end = CommonKVSender.wait_transfer_end
    failure_reason = CommonKVSender.failure_reason

    def __init__(self, kv_mgr, room):
        self.kv_mgr = kv_mgr
        self.bootstrap_room = room
        self.local_polls = 0
        self._pp_landed_passes = 0

    def poll(self):
        self.local_polls += 1
        return self.kv_mgr.request_status[self.bootstrap_room]

    def poll_pp_release(self):
        return CommonKVSender._check_status_pp_release(self, self.bootstrap_room)

    def failed_by_requested_abort(self):
        return CommonKVManager._failed_by_requested_abort_pp(
            self.kv_mgr, self.bootstrap_room
        )

    def clear(self):
        pass

    def failure_exception(self):
        raise RuntimeError(self.kv_mgr.failure_records.get(self.bootstrap_room))

    def get_transfer_metric(self):
        return None


class _Stage(SchedulerDisaggregationPrefillMixin):
    """One prefill PP stage running the real transfer-queue release path."""

    def __init__(self, pp_rank, pp_group):
        self.pp_rank = pp_rank
        self.store = PPConsensusStore(2, pp_rank, pp_group)
        self.kv_mgr = SimpleNamespace(
            request_status=self.store,
            failure_records={},
            failure_lock=threading.Lock(),
            _status_lock=threading.Lock(),
            deferred_bootstrap=None,
            pp_stage_release_margin=None,
        )
        self.kv_mgr._room_awaits_release = partial(
            CommonKVManager._room_awaits_release, self.kv_mgr
        )
        self.kv_mgr.check_status_pp_release = partial(
            CommonKVManager.check_status_pp_release, self.kv_mgr
        )
        # A timed-out release fails the room the way a backend does.
        self.kv_mgr.conclude_failure = Mock(
            side_effect=lambda bootstrap_room, failure_reason: self.fail(
                bootstrap_room, failure_reason
            )
        )
        self.pp_group = SimpleNamespace(
            recv_object=pp_group.recv_object, send_object=pp_group.send_object
        )
        self.pp_transfer_poll_send_window = PPSyncSendWindow(rounds=1)
        self.attn_cp_cpu_group = self.attn_tp_cpu_group = None
        self.disaggregation_mode = DisaggregationMode.PREFILL
        self.transfer_backend = TransferBackend.MOONCAKE
        self.disagg_prefill_transfer_queue = IndexedReqList(ListKind.PD_SENDING)
        self.req_to_metadata_buffer_idx_allocator = ReqToMetadataIdxAllocator(4)
        self.request_retirer = leaving_retirer()
        self.metrics_reporter = SimpleNamespace(enable_metrics=True)
        self.metrics_collector = Mock()
        self.scheduler_stage_metrics = None
        self.streamed = []
        self.output_streamer = SimpleNamespace(
            stream_output=lambda reqs, *args: self.streamed.extend(
                (req.rid, req.finished_reason) for req in reqs
            )
        )
        self._release_mm_inputs = lambda req: None

    def release(self):
        # Both stages share one process; scope the parallel place per stage.
        with get_parallel().override(pp_rank=self.pp_rank, pp_size=2, tp_rank=0):
            return self.process_disagg_prefill_transfer_queue()

    def transfer(self, rid, room, status=KVPoll.Transferring):
        self.store[room] = status
        req = FakeReq(
            rid=rid,
            bootstrap_room=room,
            bootstrap_host=prefill_module.FAKE_BOOTSTRAP_HOST,
            metadata_buffer_index=self.req_to_metadata_buffer_idx_allocator.alloc(),
            pending_bootstrap=False,
            finished_reason=None,
            return_logprob=False,
            return_routed_experts=False,
            disagg_kv_sender=_Sender(self.kv_mgr, room),
            time_stats=SimpleNamespace(
                set_prefill_kv_transfer_finish_time=lambda: None,
                set_completion_time=lambda: None,
                trace_ctx=SimpleNamespace(abort=lambda **kw: None),
            ),
        )
        req.finish_outside_step = lambda reason: setattr(req, "finished_reason", reason)
        move([req], self.disagg_prefill_transfer_queue)
        return req

    def fail(self, room, reason):
        """Fail a room the way a backend does: record the reason, then mark Failed."""
        CommonKVManager.record_failure(self.kv_mgr, room, reason)
        self.store[room] = KVPoll.Failed


class _StoreManager(CommonKVManager):
    """A stage's real manager on its real store, without sockets."""

    def __init__(self, store):
        self.request_status = store
        self.deferred_bootstrap = None
        self._deferred_ack_targets = {}
        self._deferred_ack_poisoned_rooms = set()
        self._staging_outstanding = {}
        self._staging_lock = threading.Lock()
        self.failure_lock = threading.Lock()
        self.failure_records = {}
        self.req_to_decode_prefix_len = {}
        self.transfer_infos = {}

    def open(self, room):
        """The room's real sender, once its transfer started."""
        self.update_status(room, KVPoll.Bootstrapping)
        self.update_status(room, KVPoll.Transferring)
        sender = CommonKVSender.__new__(CommonKVSender)
        sender.kv_mgr = self
        sender.bootstrap_room = room
        sender.conclude_state = None
        sender._pp_landed_passes = 0
        sender._owns_bootstrap_room = True
        sender.init_time = None
        sender._transfer_start_time = None
        sender.trace_ctx = Mock()
        return sender


def _classify(req, message, status_code=None):
    # A real transfer error carries a 500; a requested abort carries none.
    req.finished_reason = (
        "error" if status_code == HTTPStatus.INTERNAL_SERVER_ERROR else "abort"
    )


class TestPPPrefillReleaseConsensus(CustomTestCase):
    def setUp(self):
        self._patches = [
            patch.object(utils, "_all_reduce_polls", lambda polls, group: polls),
            patch.object(prefill_module, "prepare_abort", _classify),
        ]
        for p in self._patches:
            p.start()
        self.pp_group = _PPGroup()
        self.pp0 = _Stage(0, self.pp_group)
        self.pp1 = _Stage(1, self.pp_group)

    def tearDown(self):
        self.pp1.store.close()
        self.pp0.store.close()
        for p in self._patches:
            p.stop()

    def _replicated(self, key, expected):
        deadline = time.monotonic() + 2
        while self.pp0.store.collect(key) != expected:
            self.assertLess(time.monotonic(), deadline, f"{key} not replicated")
            time.sleep(0.01)

    def _iterate(self):
        """One scheduler iteration: PP0 decides and forwards, PP1 applies."""
        return self.pp0.release(), self.pp1.release()

    def _both(self, rid, room):
        return self.pp0.transfer(rid, room), self.pp1.transfer(rid, room)

    def test_release_waits_for_every_stage_then_frees_together(self):
        self._both("x", 8)
        self.pp0.store[8] = KVPoll.Success
        self._replicated(8, [KVPoll.Success, KVPoll.Transferring])

        # PP1's transfer is still running: neither stage releases.
        self._iterate()
        for stage in (self.pp0, self.pp1):
            self.assertEqual(len(stage.disagg_prefill_transfer_queue), 1)
            self.assertEqual(stage.streamed, [])

        self.pp1.store[8] = KVPoll.Success
        self._replicated(8, [KVPoll.Success, KVPoll.Success])
        self._iterate()
        for stage in (self.pp0, self.pp1):
            self.assertEqual(list(stage.disagg_prefill_transfer_queue), [])
            self.assertEqual([rid for rid, _ in stage.streamed], ["x"])
            self.assertEqual(
                stage.req_to_metadata_buffer_idx_allocator.available_size(), 4
            )

    def test_late_local_conclusion_waits_for_pp0(self):
        _, req1 = self._both("x", 10)
        self._replicated(10, [KVPoll.Transferring] * 2)

        self.pp0.release()
        # PP1 concludes locally after PP0 already decided "not yet".
        self.pp1.store[10] = KVPoll.Success
        self.pp1.release()

        self.assertEqual(list(self.pp1.disagg_prefill_transfer_queue), [req1])
        self.assertEqual(self.pp1.streamed, [])
        # The local poll that fires conclusion side effects only runs on release.
        self.assertEqual(req1.disagg_kv_sender.local_polls, 0)

        self.pp0.store[10] = KVPoll.Success
        self._replicated(10, [KVPoll.Success] * 2)
        self._iterate()
        self.assertEqual(self.pp1.streamed, [("x", req1.finished_reason)])
        self.assertEqual(req1.disagg_kv_sender.local_polls, 1)

    def test_failure_on_one_stage_carries_its_classification_everywhere(self):
        """A stage that succeeded locally must not report a 500 for a request
        another stage saw aborted; it concludes with the agreed classification."""
        for room, reason, expected in (
            (20, ABORT_REASON_DECODE, "abort"),
            (21, ABORT_REASON_REQUEST, "abort"),
            (22, "Failed to send kv chunk", "error"),
        ):
            with self.subTest(reason=reason):
                self.pp0.streamed.clear()
                self.pp1.streamed.clear()
                self._both("x", room)
                self.pp0.store[room] = KVPoll.Success
                self.pp1.fail(room, reason)
                self._replicated(room, [KVPoll.Success, KVPoll.Failed])

                self._iterate()

                # PP0 succeeded locally and holds no reason, yet concludes
                # the request the way PP1 saw it.
                self.assertEqual(self.pp0.streamed, [("x", expected)])
                self.assertEqual(self.pp1.streamed, [("x", expected)])
                self.assertEqual(list(self.pp0.disagg_prefill_transfer_queue), [])
                self.assertEqual(list(self.pp1.disagg_prefill_transfer_queue), [])

    def test_real_error_on_any_stage_outranks_an_abort_on_another(self):
        """One stage's transfer error must not be hidden by an abort on another."""
        self._both("x", 13)
        self.pp0.fail(13, ABORT_REASON_REQUEST)
        self.pp1.fail(13, "Failed to send kv chunk")
        self._replicated(13, [KVPoll.Failed, KVPoll.Failed])

        self._iterate()

        self.assertEqual(self.pp0.streamed, [("x", "error")])
        self.assertEqual(self.pp1.streamed, [("x", "error")])
        self.pp0.metrics_collector.increment_transfer_failed_reqs.assert_called_once()

    def test_requested_abort_is_not_counted_as_transfer_failure(self):
        """A requested abort must not inflate the transfer-failure metric."""
        self._both("x", 14)
        self.pp0.store[14] = KVPoll.Success
        self.pp1.fail(14, ABORT_REASON_DECODE)
        self._replicated(14, [KVPoll.Success, KVPoll.Failed])

        self._iterate()

        for stage in (self.pp0, self.pp1):
            self.assertEqual(stage.streamed, [("x", "abort")])
            stage.metrics_collector.increment_transfer_failed_reqs.assert_not_called()

    def test_failure_waits_for_every_stage_to_conclude(self):
        # One stage failed the room while the other stage's transfer worker
        # still sends from (and into) its pages: no stage may free the KV yet.
        for room, failed, sending in (
            (30, self.pp0, self.pp1),
            (31, self.pp1, self.pp0),
        ):
            with self.subTest(failed_stage=failed.pp_rank):
                self.pp0.streamed.clear()
                self.pp1.streamed.clear()
                self._both("x", room)
                failed.fail(room, ABORT_REASON_REQUEST)
                expected = [KVPoll.Transferring] * 2
                expected[failed.pp_rank] = KVPoll.Failed
                self._replicated(room, expected)

                self._iterate()
                for stage in (self.pp0, self.pp1):
                    self.assertEqual(len(stage.disagg_prefill_transfer_queue), 1)
                    self.assertEqual(stage.streamed, [])

                # The sending stage concludes: both stages release together.
                sending.store[room] = KVPoll.Success
                expected[sending.pp_rank] = KVPoll.Success
                self._replicated(room, expected)
                self._iterate()
                for stage in (self.pp0, self.pp1):
                    self.assertEqual(list(stage.disagg_prefill_transfer_queue), [])
                    self.assertEqual(stage.streamed, [("x", "abort")])

    @staticmethod
    def _count_staging(mgr):
        """Give a stage's manager the real staging counts and their PP sync."""
        mgr.defer_decode_allocation = False
        mgr._staging_outstanding = {}
        mgr._staging_lock = threading.Lock()
        for name in (
            "staging_holds_success",
            "_add_staging_outstanding",
            "_pop_staging_outstanding",
            "_sync_staging_held",
        ):
            setattr(mgr, name, partial(getattr(CommonKVManager, name), mgr))

    def test_success_waits_for_staging_chunks_on_every_stage(self):
        # A stage holds Success while its staging chunks are outstanding; PP0
        # must see PP1's hold through the store.
        for stage in (self.pp0, self.pp1):
            self._count_staging(stage.kv_mgr)
        self._both("x", 40)
        self.pp1.kv_mgr._add_staging_outstanding(40, 1)
        self.pp0.store[40] = KVPoll.Success
        self.pp1.store[40] = KVPoll.Success
        self._replicated(40, [KVPoll.Success, KVPoll.Success])

        self._iterate()
        for stage in (self.pp0, self.pp1):
            self.assertEqual(len(stage.disagg_prefill_transfer_queue), 1)

        self.pp1.kv_mgr._add_staging_outstanding(40, -1)
        self._replicated(_pp_held_key(40), [None, 0])
        self._iterate()
        for stage in (self.pp0, self.pp1):
            self.assertEqual(list(stage.disagg_prefill_transfer_queue), [])
            self.assertEqual([rid for rid, _ in stage.streamed], ["x"])

    def test_every_staging_count_change_syncs_the_held_flag(self):
        mgr = self.pp1.kv_mgr
        self._count_staging(mgr)
        self.pp1.store[41] = KVPoll.Transferring
        for release in (
            lambda: mgr._add_staging_outstanding(41, -1),
            lambda: mgr._pop_staging_outstanding(41),
        ):
            mgr._add_staging_outstanding(41, 1)
            self.assertEqual(self.pp1.store[_pp_held_key(41)], 1)
            release()
            self.assertEqual(self.pp1.store[_pp_held_key(41)], 0)
        # A guarded decrement of a room that is no longer counted leaves it
        # uncounted, instead of recording -1.
        mgr._pop_staging_outstanding(41)
        self.assertEqual(mgr._add_staging_outstanding(41, -1, if_counted=True), 0)
        self.assertNotIn(41, mgr._staging_outstanding)

    def _stage_release(self, margin=0, wait_s=5.0):
        """Switch SGLANG_ENABLE_PP_PD_PREFILL_STAGE_RELEASE on, as the PP prefill
        loop does on every stage."""
        for stage in (self.pp0, self.pp1):
            stage.kv_mgr.pp_stage_release_margin = margin
            stage.disagg_prefill_stage_release_wait_s = wait_s

    @contextmanager
    def _release_clock(self, on_wait=lambda: None):
        """Run a release on a clock that only a stage's wait advances; every
        step of that wait also runs on_wait."""
        clock = SimpleNamespace(now=0.0)

        def sleep(seconds):
            clock.now += seconds
            on_wait()

        fake_time = SimpleNamespace(
            **{**vars(time), "perf_counter": lambda: clock.now, "sleep": sleep}
        )
        with (
            patch.object(prefill_module, "time", fake_time),
            patch.object(conn_module, "time", fake_time),
        ):
            yield clock

    def _assert_freed_alike(self, reqs, done):
        """Both stages freed the request in this iteration, on the success path."""
        self.assertEqual([[req.rid for req in stage] for stage in done], [["x"]] * 2)
        for stage, req in zip((self.pp0, self.pp1), reqs):
            self.assertEqual(list(stage.disagg_prefill_transfer_queue), [])
            self.assertIsInstance(req.finished_reason, FINISH_LENGTH)
            self.assertEqual(stage.streamed, [("x", req.finished_reason)])
            stage.request_retirer.release.assert_called_once_with(req, checkpoint=True)

    def _pp1_real_sender(self, req, room):
        """Give PP1's request its real sender, on a manager that can tell decode."""
        mgr = _StoreManager(self.pp1.store)
        mgr.transfer_infos[room] = {
            "decode": SimpleNamespace(is_dummy=False, endpoint="host", dst_port=1)
        }
        mgr.send_kv_status_message = Mock()
        req.disagg_kv_sender = mgr.open(room)
        return mgr

    def test_stage_release_frees_each_stage_after_its_own_transfer(self):
        self._stage_release()
        reqs = self._both("x", 50)
        self.pp0.store[50] = KVPoll.Success
        self._replicated(50, [KVPoll.Success, KVPoll.Transferring])
        events = []
        self.pp1.disagg_prefill_deferred_frees = {reqs[1]: ["page"]}
        self.pp1.tree_cache = SimpleNamespace(
            apply_deferred_frees=lambda frees: events.append("held frees")
        )
        leave = self.pp1.request_retirer.release.side_effect

        def free(req, **kwargs):
            events.append("freed")
            leave(req)

        self.pp1.request_retirer.release.side_effect = free

        def land():
            events.append("landed")
            self.pp1.store[50] = KVPoll.Success

        # PP1's transfer ends only once PP1 waits for it at the release.
        with self._release_clock(land):
            done = self._iterate()

        # Stage 0 did not wait for PP1; PP1 freed nothing its transfer still read.
        self.assertEqual(events, ["landed", "held frees", "freed"])
        self._assert_freed_alike(reqs, done)
        self.pp1.kv_mgr.conclude_failure.assert_not_called()

    def test_stage_release_margin_counts_passes_after_stage0_landed(self):
        self._stage_release(margin=2)
        self._both("x", 51)
        self._replicated(51, [KVPoll.Transferring] * 2)
        # Passes before stage 0's own transfer landed do not count.
        self._iterate()
        self.pp0.store[51] = KVPoll.Success
        for _ in range(2):
            self._iterate()
            for stage in (self.pp0, self.pp1):
                self.assertEqual(len(stage.disagg_prefill_transfer_queue), 1)

        with self._release_clock(
            lambda: self.pp1.store.__setitem__(51, KVPoll.Success)
        ):
            self._iterate()
        for stage in (self.pp0, self.pp1):
            self.assertEqual([rid for rid, _ in stage.streamed], ["x"])

    def test_stage_release_send_failing_after_stage0_released(self):
        """A stage whose send fails after stage 0 decided the release still frees
        the request the way every other stage does, and reports the failure."""
        self._stage_release()
        reqs = self._both("x", 52)
        self.pp0.store[52] = KVPoll.Success
        self._replicated(52, [KVPoll.Success, KVPoll.Transferring])

        with (
            self._release_clock(lambda: self.pp1.fail(52, "Failed to send kv chunk")),
            self.assertLogs(prefill_module.logger, "WARNING") as logs,
            patch.object(prefill_module, "prepare_abort") as prepare_abort,
        ):
            done = self._iterate()

        self._assert_freed_alike(reqs, done)
        prepare_abort.assert_not_called()
        self.assertIn("after stage 0 released the request", logs.output[0])
        self.pp0.metrics_collector.increment_transfer_failed_reqs.assert_not_called()
        self.pp1.metrics_collector.increment_transfer_failed_reqs.assert_called_once()

    def test_stage_release_keeps_the_consensus_on_a_failure_stage0_sees(self):
        # A failed or aborted stage, or stage 0's own staging hold, keeps the
        # release with every stage: stage 0 decides nothing early.
        self._stage_release()
        for stage in (self.pp0, self.pp1):
            self._count_staging(stage.kv_mgr)
        for room, reason, expected in (
            (53, "Failed to send kv chunk", "error"),
            (54, ABORT_REASON_REQUEST, "abort"),
        ):
            with self.subTest(reason=reason):
                self.pp0.streamed.clear()
                self.pp1.streamed.clear()
                self._both("x", room)
                self.pp0.store[room] = KVPoll.Success
                self.pp1.fail(room, reason)
                self._replicated(room, [KVPoll.Success, KVPoll.Failed])
                self._iterate()
                for stage in (self.pp0, self.pp1):
                    self.assertEqual(stage.streamed, [("x", expected)])

        self._both("y", 55)
        self.pp0.kv_mgr._add_staging_outstanding(55, 1)
        self.pp0.store[55] = KVPoll.Success
        self._replicated(55, [KVPoll.Success, KVPoll.Transferring])
        self._iterate()
        for stage in (self.pp0, self.pp1):
            self.assertEqual(len(stage.disagg_prefill_transfer_queue), 1)

    def test_stage_release_abort_landing_after_stage0_released(self):
        # PP1 aborts its transfer before stage 0 can see it: freed like stage 0
        # frees it, and a requested abort is no transfer failure.
        self._stage_release()
        reqs = self._both("x", 56)
        self.pp0.store[56] = KVPoll.Success
        self._replicated(56, [KVPoll.Success, KVPoll.Transferring])

        with (
            self._release_clock(lambda: self.pp1.fail(56, ABORT_REASON_REQUEST)),
            patch.object(prefill_module, "prepare_abort") as prepare_abort,
        ):
            done = self._iterate()

        self._assert_freed_alike(reqs, done)
        prepare_abort.assert_not_called()
        self.pp1.metrics_collector.increment_transfer_failed_reqs.assert_not_called()

    def test_stage_release_wait_is_bounded_and_shared_by_a_pass(self):
        # PP1's transfers never end: one wait for the whole pass, then each room
        # fails there (decode is told) and is freed like on stage 0.
        self._stage_release(wait_s=0.2)
        for rid, room in (("x", 57), ("y", 58)):
            self._both(rid, room)
            self.pp0.store[room] = KVPoll.Success
            self._replicated(room, [KVPoll.Success, KVPoll.Transferring])

        with self._release_clock() as clock:
            done = self._iterate()

        self.assertAlmostEqual(clock.now, 0.2, places=3)
        self.assertEqual([[r.rid for r in stage] for stage in done], [["x", "y"]] * 2)
        failed = self.pp1.kv_mgr.conclude_failure.call_args_list
        self.assertEqual([call.kwargs["bootstrap_room"] for call in failed], [57, 58])
        self.assertIn("STAGE_RELEASE_WAIT_S", failed[0].kwargs["failure_reason"])
        self.assertEqual(
            self.pp1.metrics_collector.increment_transfer_failed_reqs.call_count, 2
        )
        self.pp0.kv_mgr.conclude_failure.assert_not_called()

    def test_stage_release_through_the_real_senders(self):
        mgr0, mgr1 = _StoreManager(self.pp0.store), _StoreManager(self.pp1.store)
        sender0, sender1 = mgr0.open(59), mgr1.open(59)
        # Both transfers landed, but PP1 still holds a staging chunk.
        mgr1._add_staging_outstanding(59, 1)
        mgr0.update_status(59, KVPoll.Success)
        mgr1.update_status(59, KVPoll.Success)
        self._replicated(59, [KVPoll.Success, KVPoll.Success])
        self._replicated(_pp_held_key(59), [None, 1])
        self.assertEqual(sender0.poll_pp_release(), KVPoll.Transferring)

        # Stage 0 no longer waits for PP1's hold, after one pass of margin.
        mgr0.pp_stage_release_margin = 1
        self.assertEqual(sender0.poll_pp_release(), KVPoll.Transferring)
        self.assertEqual(sender0.poll_pp_release(), KVPoll.Success)
        # PP1's own poll, which its release waits on, reads the hold.
        self.assertEqual(sender1.poll(), KVPoll.Transferring)
        mgr1._add_staging_outstanding(59, -1)
        self.assertEqual(sender1.poll(), KVPoll.Success)

        # A stage that has not bootstrapped keeps the release with every stage.
        sender0 = mgr0.open(60)
        mgr1.update_status(60, KVPoll.Bootstrapping)
        mgr0.update_status(60, KVPoll.Success)
        self._replicated(60, [KVPoll.Success, KVPoll.Bootstrapping])
        for _ in range(3):
            self.assertEqual(sender0.poll_pp_release(), KVPoll.Bootstrapping)

        # So does a failed stage while a third one still sends.
        sender0 = mgr0.open(62)
        mgr0.update_status(62, KVPoll.Success)
        three = [KVPoll.Success, KVPoll.Failed, KVPoll.Transferring]
        with patch.object(self.pp0.store, "collect", return_value=three):
            for _ in range(3):
                self.assertEqual(sender0.poll_pp_release(), KVPoll.Transferring)

    def test_stage_release_wait_timeout_through_the_real_sender(self):
        # PP1's real sender and conclude_failure: the wait ends at the budget,
        # decode is told once, and the room is freed like on stage 0.
        self._stage_release(wait_s=0.2)
        reqs = self._both("x", 61)
        mgr1 = self._pp1_real_sender(reqs[1], 61)
        self.pp0.store[61] = KVPoll.Success
        self._replicated(61, [KVPoll.Success, KVPoll.Transferring])

        with self._release_clock() as clock:
            done = self._iterate()

        self.assertAlmostEqual(clock.now, 0.2, places=3)
        self._assert_freed_alike(reqs, done)
        mgr1.send_kv_status_message.assert_called_once()
        status = mgr1.send_kv_status_message.call_args.kwargs["status"]
        self.assertEqual(status, KVPoll.Failed)
        self.assertNotIn(61, self.pp1.store)
        self.pp1.metrics_collector.increment_transfer_failed_reqs.assert_called_once()

    def test_stage_release_abort_reaching_the_real_sender_before_the_release(self):
        # The order on a server: stage 0 releases, PP1's sender takes the abort of
        # the same iteration, then PP1 applies the Success and does not wait.
        self._stage_release(wait_s=0.2)
        reqs = self._both("x", 63)
        mgr1 = self._pp1_real_sender(reqs[1], 63)
        self.pp0.store[63] = KVPoll.Success
        self._replicated(63, [KVPoll.Success, KVPoll.Transferring])

        with (
            self._release_clock() as clock,
            patch.object(prefill_module, "prepare_abort") as prepare_abort,
            self.assertNoLogs(prefill_module.logger, "WARNING"),
        ):
            done0 = self.pp0.release()
            reqs[1].disagg_kv_sender.abort()
            done1 = self.pp1.release()

        self.assertEqual(clock.now, 0.0)
        self._assert_freed_alike(reqs, (done0, done1))
        prepare_abort.assert_not_called()
        mgr1.send_kv_status_message.assert_called_once()
        told = mgr1.send_kv_status_message.call_args.kwargs
        self.assertEqual(told["status"], KVPoll.Failed)
        self.assertEqual(told["failure_reason"], ABORT_REASON_REQUEST)
        self.assertNotIn(63, self.pp1.store)
        for stage in (self.pp0, self.pp1):
            stage.metrics_collector.increment_transfer_failed_reqs.assert_not_called()


class _LocalSender:
    def __init__(self, poll, abort=False):
        self._poll = poll
        self._abort = abort

    def poll(self):
        return self._poll

    def failed_by_requested_abort(self):
        return self._abort


class TestTransferReleaseClassification(CustomTestCase):
    def test_requested_aborts_without_pp(self):
        senders = [
            _LocalSender(KVPoll.Success),
            _LocalSender(KVPoll.Transferring),
            _LocalSender(KVPoll.Failed, abort=True),
            _LocalSender(KVPoll.Failed, abort=False),
        ]
        with patch.object(utils, "_all_reduce_polls", lambda polls, group: polls):
            polls, requested_aborts = poll_and_all_reduce_transfer_release(
                senders, None, None
            )
        self.assertEqual(
            polls,
            [KVPoll.Success, KVPoll.Transferring, KVPoll.Failed, KVPoll.Failed],
        )
        self.assertEqual(requested_aborts, {2})

    def test_tp_peer_error_outranks_local_abort(self):
        """A TP peer's transfer error must win over this rank's own abort."""
        with patch.object(utils, "_all_reduce_polls", lambda f, group: [0] * len(f)):
            _, requested_aborts = poll_and_all_reduce_transfer_release(
                [_LocalSender(KVPoll.Failed, abort=True)], None, None
            )
        self.assertEqual(requested_aborts, frozenset())

    def test_no_failure_reduces_only_the_polls(self):
        """A step without a failed transfer must cost exactly main's two poll
        reductions; the abort reduction only runs once a failure is agreed."""
        reduce = Mock(side_effect=lambda polls, group: polls)
        with patch.object(utils, "_all_reduce_polls", reduce):
            _, requested_aborts = poll_and_all_reduce_transfer_release(
                [_LocalSender(KVPoll.Success), _LocalSender(KVPoll.Transferring)],
                None,
                None,
            )
        self.assertEqual(requested_aborts, frozenset())
        self.assertEqual(reduce.call_count, 2)


if __name__ == "__main__":
    unittest.main()
