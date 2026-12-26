"""Lifecycle tests for the shared pre-allocation bootstrap rendezvous."""

import itertools
import threading
import unittest
from collections import defaultdict
from types import SimpleNamespace
from unittest.mock import Mock, patch

from sglang.srt.disaggregation.base.conn import KVPoll
from sglang.srt.disaggregation.common import conn as common_conn
from sglang.srt.disaggregation.common.bootstrap import DeferredBootstrap
from sglang.srt.disaggregation.common.conn import (
    CommonKVManager,
    CommonKVReceiver,
    CommonKVSender,
    KVTransferError,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


class TestDeferredBootstrap(unittest.TestCase):
    def setUp(self):
        self.table = DeferredBootstrap(timeout=10)
        self.owner = object()
        self.endpoint = ("decode", 1234)

    def test_cancel_at_every_point_prevents_later_ready(self):
        for order in itertools.permutations(("open", "register", "cancel")):
            with self.subTest(order=order):
                table = DeferredBootstrap(10)
                notifications = []
                for action in order:
                    if action == "open":
                        table.open(1, self.owner)
                    elif action == "register":
                        notifications.append(table.register(1, self.endpoint))
                    else:
                        notifications.append(table.fail(1))
                self.assertTrue(table.rooms[1].failed)
                self.assertIsNone(table.complete(1, self.owner))
                self.assertIn(([self.endpoint], True), notifications)

    def test_duplicate_source_cannot_replace_owner(self):
        self.table.open(1, self.owner)
        other = object()
        self.assertIsNone(self.table.open(1, other))
        self.assertIsNone(self.table.complete(1, other))
        self.assertIsNone(self.table.close(1, other))
        self.assertIs(self.table.rooms[1].owner, self.owner)

    def test_endpoint_registration_is_idempotent_not_replaceable(self):
        self.table.open(1, self.owner)
        self.table.complete(1, self.owner)
        self.assertEqual(
            self.table.register(1, self.endpoint), ([self.endpoint], False)
        )
        self.assertIsNone(self.table.register(1, self.endpoint))
        self.assertIsNone(self.table.complete(1, self.owner))
        other = ("other", 9999)
        self.assertEqual(self.table.register(1, other), ([other], True))
        self.assertEqual(self.table.rooms[1].endpoints, [self.endpoint])

    def test_decode_dcp_fan_in_registers_every_rank(self):
        ranks = [("decode", port) for port in range(3)]
        self.table.open(1, self.owner)
        self.assertIsNone(self.table.register(1, ranks[0], fan_in=2))
        self.assertEqual(self.table.complete(1, self.owner), ([ranks[0]], False))
        self.assertEqual(
            self.table.register(1, ranks[1], fan_in=2), ([ranks[1]], False)
        )
        self.assertEqual(self.table.register(1, ranks[2], fan_in=2), ([ranks[2]], True))
        self.assertEqual(self.table.fail(1), (ranks[:2], True))

    def test_success_resets_room_for_either_arrival_order(self):
        for receiver_first in (True, False):
            with self.subTest(receiver_first=receiver_first):
                self.table.open(1, self.owner)
                self.table.register(1, self.endpoint)
                self.table.complete(1, self.owner)
                # The transfer worker, not the release, tells decode of Success.
                self.assertIsNone(self.table.close(1, self.owner, success=True))
                self.assertNotIn(1, self.table.rooms)
                new_owner = object()
                if receiver_first:
                    self.assertIsNone(self.table.register(1, self.endpoint))
                state = self.table.open(1, new_owner)
                self.assertFalse(state.ready)
                self.assertFalse(state.failed)
                if not receiver_first:
                    self.assertIsNone(self.table.register(1, self.endpoint))
                # A repeated cleanup from the retired sender cannot close this one.
                self.assertIsNone(self.table.close(1, self.owner, success=True))
                self.assertEqual(
                    self.table.complete(1, new_owner), ([self.endpoint], False)
                )
                self.table.close(1, new_owner, success=True)

    def test_next_request_registers_before_release(self):
        """Once decode hears Success it may resume the room's request before this
        side releases it. Its registration must start the next room, not attach
        to the finished one, whose readiness was already sent."""
        self.table.open(1, self.owner)
        self.table.register(1, self.endpoint)
        self.assertEqual(self.table.complete(1, self.owner), ([self.endpoint], False))
        self.table.conclude(1)
        self.assertTrue(self.table.awaits_release(1))
        self.assertIsNone(self.table.register(1, self.endpoint))
        self.assertIsNone(self.table.open(1, object()))
        self.assertIsNone(self.table.close(1, self.owner, success=True))
        self.assertFalse(self.table.awaits_release(1))
        new_owner = object()
        state = self.table.open(1, new_owner)
        self.assertFalse(state.ready or state.failed)
        self.assertEqual(self.table.complete(1, new_owner), ([self.endpoint], False))

    def test_next_request_cancelled_before_release_stays_cancelled(self):
        self.table.open(1, self.owner)
        self.table.register(1, self.endpoint)
        self.table.complete(1, self.owner)
        self.table.conclude(1)
        self.assertIsNone(self.table.register(1, self.endpoint))
        self.table.cancel(1)
        self.table.close(1, self.owner, success=True)
        self.assertTrue(self.table.open(1, object()).failed)

    def test_success_cannot_reset_cancelled_room(self):
        self.table.open(1, self.owner)
        self.table.fail(1)
        self.table.close(1, self.owner, success=True)
        self.assertEqual(self.table.register(1, self.endpoint), ([self.endpoint], True))

    def test_no_lock_escapes_any_operation(self):
        for operation in (
            lambda: self.table.open(1, self.owner),
            lambda: self.table.register(1, self.endpoint),
            lambda: self.table.complete(1, self.owner),
            lambda: self.table.fail(1),
            lambda: self.table.cancel(1),
            lambda: self.table.close(1, self.owner),
        ):
            operation()
            self.assertTrue(self.table.lock.acquire(blocking=False))
            self.table.lock.release()


class TestDuplicateBootstrapRoomOwnership(unittest.TestCase):
    def _make_manager(self, *, is_prefill: bool) -> CommonKVManager:
        mgr = CommonKVManager.__new__(CommonKVManager)
        mgr.request_status = {}
        mgr.failure_lock = threading.Lock()
        mgr.failure_records = {}
        mgr._status_lock = threading.Lock()
        mgr._staging_lock = threading.Lock()
        mgr._staging_outstanding = {}
        mgr._deferred_ack_targets = {}
        mgr._deferred_ack_poisoned_rooms = set()
        mgr._closed_rooms = None
        mgr._send_records = None
        mgr._staging_ctx = None
        mgr._dropped_aux_rooms = None
        mgr.req_to_decode_prefix_len = {}
        mgr.transfer_infos = {}
        mgr.required_prefill_response_num_table = {}
        mgr.prefill_response_tracker = {}
        mgr.addr_to_rooms_tracker = defaultdict(set)
        mgr.defer_decode_allocation = True
        mgr.deferred_bootstrap = DeferredBootstrap(timeout=10) if is_prefill else None
        mgr.sender_trace_module = None
        mgr.is_dummy_cp_rank = False
        mgr.enable_deferred_decode_kv_release = False
        mgr.bootstrap_timeout = 30
        mgr.waiting_timeout = 30
        mgr._notify_bootstrap = Mock()
        mgr._maybe_ack_drained_abort = Mock()
        return mgr

    def test_duplicate_sender_fails_inflight_room_and_isolates_failure_records(self):
        mgr = self._make_manager(is_prefill=True)
        with patch.object(
            common_conn, "get_parallel", return_value=SimpleNamespace(num_dp_ranks=1)
        ):
            owner = CommonKVSender(mgr, "127.0.0.1:8765", bootstrap_room=42)
            mgr.deferred_bootstrap.register(42, ("decode", 1234))
            mgr.update_status(42, KVPoll.WaitingForInput)
            mgr._notify_bootstrap.reset_mock()

            duplicate = CommonKVSender(mgr, "127.0.0.1:8765", bootstrap_room=42)

        # In-flight room collisions are ambiguous (handshake is keyed only by
        # room), so the live room fails closed and notifies decode, while the
        # duplicate does not take ownership or steal failure_records.
        self.assertFalse(duplicate._owns_bootstrap_room)
        self.assertEqual(duplicate.poll(), KVPoll.Failed)
        self.assertFalse(duplicate.failed_by_requested_abort())
        self.assertEqual(mgr.request_status[42], KVPoll.Failed)
        self.assertEqual(mgr.failure_records[42], "Duplicate bootstrap room")
        self.assertIs(mgr.deferred_bootstrap.rooms[42].owner, owner)
        self.assertTrue(mgr.deferred_bootstrap.rooms[42].failed)
        mgr._notify_bootstrap.assert_called_once_with(42, ([("decode", 1234)], True))

        # The duplicate must raise its local reason without popping or clearing
        # the owner's diagnostic record.
        with self.assertRaises(KVTransferError) as dup_err:
            duplicate.failure_exception()
        self.assertEqual(dup_err.exception.failure_reason, "Duplicate bootstrap room")
        self.assertFalse(dup_err.exception.is_from_another_rank)
        self.assertEqual(mgr.request_status[42], KVPoll.Failed)
        self.assertEqual(mgr.failure_records[42], "Duplicate bootstrap room")
        self.assertIs(mgr.deferred_bootstrap.rooms[42].owner, owner)

        # The real owner still consumes its own diagnostic record and cleans up.
        with self.assertRaises(KVTransferError) as owner_err:
            owner.failure_exception()
        self.assertEqual(owner_err.exception.failure_reason, "Duplicate bootstrap room")
        self.assertFalse(owner_err.exception.is_from_another_rank)
        self.assertNotIn(42, mgr.request_status)
        self.assertNotIn(42, mgr.failure_records)

    def test_duplicate_sender_preserves_concluded_success_and_prior_failure(self):
        # 1) Already-concluded / Success owner must not be flipped to Failed.
        mgr = self._make_manager(is_prefill=True)
        with patch.object(
            common_conn, "get_parallel", return_value=SimpleNamespace(num_dp_ranks=1)
        ):
            owner = CommonKVSender(mgr, "127.0.0.1:8765", bootstrap_room=42)
            mgr.deferred_bootstrap.conclude(42)
            mgr.update_status(42, KVPoll.Success)
            mgr._notify_bootstrap.reset_mock()

            duplicate = CommonKVSender(mgr, "127.0.0.1:8765", bootstrap_room=42)

        self.assertFalse(duplicate._owns_bootstrap_room)
        self.assertEqual(duplicate.poll(), KVPoll.Failed)
        self.assertEqual(mgr.request_status[42], KVPoll.Success)
        self.assertNotIn(42, mgr.failure_records)
        self.assertIs(mgr.deferred_bootstrap.rooms[42].owner, owner)
        self.assertFalse(mgr.deferred_bootstrap.rooms[42].failed)
        mgr._notify_bootstrap.assert_not_called()
        with self.assertRaises(KVTransferError) as dup_err:
            duplicate.failure_exception()
        self.assertEqual(dup_err.exception.failure_reason, "Duplicate bootstrap room")
        self.assertEqual(mgr.request_status[42], KVPoll.Success)

        # 2) Already-failed owner keeps its original root-cause failure reason.
        mgr2 = self._make_manager(is_prefill=True)
        with patch.object(
            common_conn, "get_parallel", return_value=SimpleNamespace(num_dp_ranks=1)
        ):
            owner2 = CommonKVSender(mgr2, "127.0.0.1:8765", bootstrap_room=43)
            mgr2.record_failure(43, "RDMA write error")
            mgr2.update_status(43, KVPoll.Failed)

            duplicate2 = CommonKVSender(mgr2, "127.0.0.1:8765", bootstrap_room=43)

        with self.assertRaises(KVTransferError) as dup2_err:
            duplicate2.failure_exception()
        self.assertEqual(dup2_err.exception.failure_reason, "Duplicate bootstrap room")
        self.assertEqual(mgr2.failure_records[43], "RDMA write error")
        with self.assertRaises(KVTransferError) as owner2_err:
            owner2.failure_exception()
        self.assertEqual(owner2_err.exception.failure_reason, "RDMA write error")
        self.assertFalse(owner2_err.exception.is_from_another_rank)

    def test_cancelled_room_owner_still_records_manager_failure(self):
        mgr = self._make_manager(is_prefill=True)
        mgr.deferred_bootstrap.cancel(99)
        with patch.object(
            common_conn, "get_parallel", return_value=SimpleNamespace(num_dp_ranks=1)
        ):
            sender = CommonKVSender(mgr, "127.0.0.1:8765", bootstrap_room=99)

        self.assertTrue(sender._owns_bootstrap_room)
        self.assertEqual(sender.poll(), KVPoll.Failed)
        self.assertEqual(mgr.request_status[99], KVPoll.Failed)
        self.assertEqual(
            mgr.failure_records[99], "Duplicate or cancelled bootstrap room"
        )
        with self.assertRaises(KVTransferError) as err:
            sender.failure_exception()
        self.assertEqual(
            err.exception.failure_reason, "Duplicate or cancelled bootstrap room"
        )
        self.assertFalse(err.exception.is_from_another_rank)
        self.assertNotIn(99, mgr.request_status)
        self.assertNotIn(99, mgr.failure_records)

    def test_duplicate_receiver_fails_inflight_and_preserves_success(self):
        # 1) In-flight decode collision fails closed so opposite-order A/B
        # arrivals cannot cross-pair A's KV with B's receiver.
        mgr = self._make_manager(is_prefill=False)
        owner = CommonKVReceiver(mgr, "127.0.0.1:8765", bootstrap_room=42)
        mgr.update_status(42, KVPoll.WaitingForInput)

        duplicate = CommonKVReceiver(mgr, "127.0.0.1:8765", bootstrap_room=42)

        self.assertFalse(duplicate._owns_bootstrap_room)
        self.assertEqual(duplicate.poll(), KVPoll.Failed)
        self.assertEqual(mgr.request_status[42], KVPoll.Failed)
        self.assertEqual(owner.poll(), KVPoll.Failed)
        self.assertEqual(mgr.failure_records[42], "Duplicate decode bootstrap room")

        # Duplicate failure_exception must not pop the owner's failure record.
        with self.assertRaises(KVTransferError) as dup_err:
            duplicate.failure_exception()
        self.assertEqual(
            dup_err.exception.failure_reason, "Duplicate decode bootstrap room"
        )
        self.assertFalse(dup_err.exception.is_from_another_rank)
        self.assertEqual(mgr.request_status[42], KVPoll.Failed)
        self.assertEqual(mgr.failure_records[42], "Duplicate decode bootstrap room")

        with self.assertRaises(KVTransferError) as owner_err:
            owner.failure_exception()
        self.assertEqual(
            owner_err.exception.failure_reason, "Duplicate decode bootstrap room"
        )
        self.assertFalse(owner_err.exception.is_from_another_rank)
        self.assertNotIn(42, mgr.request_status)
        self.assertNotIn(42, mgr.failure_records)

        # 2) Already-Success receiver must not be clobbered by a duplicate.
        mgr2 = self._make_manager(is_prefill=False)
        owner2 = CommonKVReceiver(mgr2, "127.0.0.1:8765", bootstrap_room=44)
        mgr2.update_status(44, KVPoll.Success)

        duplicate2 = CommonKVReceiver(mgr2, "127.0.0.1:8765", bootstrap_room=44)

        self.assertFalse(duplicate2._owns_bootstrap_room)
        self.assertEqual(duplicate2.poll(), KVPoll.Failed)
        self.assertEqual(mgr2.request_status[44], KVPoll.Success)
        self.assertEqual(owner2.poll(), KVPoll.Success)
        self.assertNotIn(44, mgr2.failure_records)
        with self.assertRaises(KVTransferError) as dup2_err:
            duplicate2.failure_exception()
        self.assertEqual(
            dup2_err.exception.failure_reason, "Duplicate decode bootstrap room"
        )
        self.assertEqual(mgr2.request_status[44], KVPoll.Success)


if __name__ == "__main__":
    unittest.main()
