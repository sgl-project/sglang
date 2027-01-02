import threading
import unittest
from collections import defaultdict
from http import HTTPStatus
from types import MethodType, SimpleNamespace
from unittest.mock import MagicMock, patch

from sglang.srt.disaggregation.base import KVPoll
from sglang.srt.disaggregation.common.conn import (
    CommonKVManager,
    CommonKVReceiver,
    KVTransferError,
)
from sglang.srt.disaggregation.decode import DecodePreallocQueue, DecodeRequest
from sglang.srt.managers.scheduler_components.request_list import ListKind
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.scheduler_test_utils import FakeReq, decode_queue
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

ROOM = 7
BOOTSTRAP_ADDR = "prefill:8998"


class _StubReceiver:
    def __init__(self, poll):
        self._poll = poll

    def poll(self):
        return self._poll


def _waiter(rid, room, poll):
    req = FakeReq(rid=rid, bootstrap_room=room, time_stats=MagicMock())
    return DecodeRequest(req=req, kv_receiver=_StubReceiver(poll))


def _prealloc_queue(decode_reqs):
    """The state _update_handshake_waiters reads, with that method bound."""
    queue = SimpleNamespace(
        pp_size=1,
        tp_rank=0,
        gloo_group=None,
        queue=decode_queue(ListKind.PD_PREALLOC, decode_reqs),
        scheduler=MagicMock(),
    )
    queue.scheduler.metrics_reporter.enable_metrics = True
    queue._update_handshake_waiters = MethodType(
        DecodePreallocQueue._update_handshake_waiters, queue
    )
    return queue


class _DecodeManager(CommonKVManager):
    """A decode connection's room status, without its sockets."""

    def __init__(self, policy):
        self.request_status = {}
        self.failure_lock = threading.Lock()
        self.failure_records = {}
        self._deferred_ack_targets = {}
        self._deferred_ack_poisoned_rooms = set()
        self._staging_outstanding = {}
        self.addr_to_rooms_tracker = defaultdict(set)
        self.prefill_response_tracker = {}
        self.required_prefill_response_num_table = {}
        self.defer_decode_allocation = policy == "prefill_complete"
        self.deferred_bootstrap = None


class TestHandshakeWaiterPastHandshake(CustomTestCase):
    @patch(
        "sglang.srt.disaggregation.decode.poll_and_all_reduce",
        side_effect=lambda receivers, group: [r.poll() for r in receivers],
    )
    @patch("sglang.srt.disaggregation.decode.prepare_abort")
    def test_fails_only_the_request_that_polls_past_the_handshake(
        self, mock_prepare_abort, _
    ):
        for poll in (KVPoll.Transferring, KVPoll.Success):
            with self.subTest(poll=poll):
                mock_prepare_abort.reset_mock()
                stray = _waiter("stray", ROOM, poll)
                healthy = _waiter("healthy", ROOM + 1, KVPoll.WaitingForInput)
                queue = _prealloc_queue([stray, healthy])

                queue._update_handshake_waiters()

                mock_prepare_abort.assert_called_once()
                (req, message), kwargs = mock_prepare_abort.call_args
                self.assertIs(req, stray.req)
                self.assertIn("rid='stray'", message)
                self.assertIn(f"bootstrap_room={ROOM}", message)
                self.assertEqual(
                    kwargs["status_code"], HTTPStatus.INTERNAL_SERVER_ERROR
                )
                metrics = queue.scheduler.metrics_collector
                metrics.increment_bootstrap_failed_reqs.assert_called_once()
                self.assertTrue(healthy.waiting_for_input)
                self.assertFalse(stray.waiting_for_input)


class TestSecondReceiverForRoom(CustomTestCase):
    def test_second_receiver_fails_alone_under_each_policy(self):
        for policy in ("early", "prefill_complete"):
            with self.subTest(policy=policy):
                mgr = _DecodeManager(policy)
                first = CommonKVReceiver(mgr, BOOTSTRAP_ADDR, ROOM)
                mgr.update_status(ROOM, KVPoll.Transferring)

                second = CommonKVReceiver(mgr, BOOTSTRAP_ADDR, ROOM)

                self.assertEqual(second.poll(), KVPoll.Failed)
                with self.assertRaises(KVTransferError) as ctx:
                    second.failure_exception()
                self.assertIn(f"bootstrap_room {ROOM}", ctx.exception.failure_reason)
                self.assertFalse(ctx.exception.is_from_another_rank)
                second.clear()
                # The first receiver keeps the room and lands its transfer.
                mgr.update_status(ROOM, KVPoll.Success)
                self.assertEqual(first.poll(), KVPoll.Success)
                self.assertEqual(mgr.failure_records, {})
                # Once it is cleared, a later request on the room (a
                # retraction rebootstrap) owns the room again.
                first.clear()
                third = CommonKVReceiver(mgr, BOOTSTRAP_ADDR, ROOM)
                self.assertEqual(third.poll(), KVPoll.Bootstrapping)


if __name__ == "__main__":
    unittest.main()
