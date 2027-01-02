"""Lifecycle tests for the shared pre-allocation bootstrap rendezvous."""

import itertools
import threading
import unittest
from queue import Queue

from sglang.srt.disaggregation.common.bootstrap import DeferredBootstrap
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
                self.assertIn(({self.endpoint: None}, True), notifications)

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
            self.table.register(1, self.endpoint), ({self.endpoint: None}, False)
        )
        self.assertIsNone(self.table.register(1, self.endpoint))
        self.assertIsNone(self.table.complete(1, self.owner))
        other = ("other", 9999)
        self.assertEqual(self.table.register(1, other), ({other: None}, True))
        self.assertEqual(self.table.rooms[1].endpoints, {self.endpoint: None})

    def test_decode_dcp_fan_in_registers_every_rank(self):
        ranks = [("decode", port) for port in range(3)]
        self.table.open(1, self.owner)
        self.assertIsNone(self.table.register(1, ranks[0], fan_in=2))
        self.assertEqual(self.table.complete(1, self.owner), ({ranks[0]: None}, False))
        self.assertEqual(
            self.table.register(1, ranks[1], fan_in=2), ({ranks[1]: None}, False)
        )
        self.assertEqual(
            self.table.register(1, ranks[2], fan_in=2), ({ranks[2]: None}, True)
        )
        self.assertEqual(self.table.fail(1), (dict.fromkeys(ranks[:2]), True))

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
                    self.table.complete(1, new_owner), ({self.endpoint: None}, False)
                )
                self.table.close(1, new_owner, success=True)

    def test_next_request_registers_before_release(self):
        """Once decode hears Success it may resume the room's request before this
        side releases it. Its registration must start the next room, not attach
        to the finished one, whose readiness was already sent."""
        self.table.open(1, self.owner)
        self.table.register(1, self.endpoint)
        self.assertEqual(
            self.table.complete(1, self.owner), ({self.endpoint: None}, False)
        )
        self.table.conclude(1)
        self.assertTrue(self.table.awaits_release(1))
        self.assertIsNone(self.table.register(1, self.endpoint))
        self.assertIsNone(self.table.open(1, object()))
        self.assertIsNone(self.table.close(1, self.owner, success=True))
        self.assertFalse(self.table.awaits_release(1))
        new_owner = object()
        state = self.table.open(1, new_owner)
        self.assertFalse(state.ready or state.failed)
        self.assertEqual(
            self.table.complete(1, new_owner), ({self.endpoint: None}, False)
        )

    def test_conflicting_next_registration_is_rejected_before_release(self):
        self.table.open(1, self.owner)
        self.table.register(1, self.endpoint)
        self.table.conclude(1)
        peers = [("decode", port) for port in (1, 2, 3)]
        self.assertIsNone(self.table.register(1, peers[0], fan_in=2))
        self.assertEqual(self.table.register(1, peers[1]), ({peers[1]: None}, True))
        self.assertIsNone(self.table.register(1, peers[1], fan_in=2))
        self.assertEqual(
            self.table.register(1, peers[2], fan_in=2), ({peers[2]: None}, True)
        )
        self.assertFalse(self.table.cancel(1, peers[2]))
        self.table.close(1, self.owner, success=True)
        owner = object()
        self.table.open(1, owner)
        self.assertEqual(
            self.table.complete(1, owner), (dict.fromkeys(peers[:2]), False)
        )

    def test_next_request_cancelled_before_release_stays_cancelled(self):
        self.table.open(1, self.owner)
        self.table.register(1, self.endpoint)
        self.table.complete(1, self.owner)
        self.table.conclude(1)
        self.assertIsNone(self.table.register(1, self.endpoint))
        self.table.cancel(1, self.endpoint)
        self.assertFalse(self.table.cancelled_by_decode(1))
        self.table.close(1, self.owner, success=True)
        self.assertTrue(self.table.open(1, object()).failed)

    def test_late_rank_gets_failure_while_cancelled_next_request_awaits_release(self):
        self.table.open(1, self.owner)
        self.table.register(1, self.endpoint)
        self.table.conclude(1)
        first, late = ("decode", 1), ("decode", 2)
        self.assertIsNone(self.table.register(1, first, fan_in=2))
        self.assertTrue(self.table.cancel(1, first))
        self.assertEqual(self.table.register(1, late, fan_in=2), ({late: None}, True))

    def test_success_cannot_reset_cancelled_room(self):
        self.table.open(1, self.owner)
        self.table.fail(1)
        self.table.close(1, self.owner, success=True)
        self.assertEqual(
            self.table.register(1, self.endpoint), ({self.endpoint: None}, True)
        )

    def test_rejected_receiver_abort_does_not_cancel_registered_receiver(self):
        other = ("10.0.0.2", 8000)
        self.table.open(1, self.owner)
        self.assertIsNone(self.table.register(1, self.endpoint))
        self.assertEqual(self.table.register(1, other), ({other: None}, True))
        self.assertFalse(self.table.cancel(1, other))
        self.assertFalse(self.table.rooms[1].failed)
        self.assertFalse(self.table.cancelled_by_decode(1))
        self.assertEqual(
            self.table.complete(1, self.owner), ({self.endpoint: None}, False)
        )

    def test_rejected_abort_cannot_claim_a_reused_room(self):
        rejected = ("other", 9999)
        self.table.open(1, self.owner)
        self.table.register(1, self.endpoint)
        self.assertEqual(self.table.register(1, rejected), ({rejected: None}, True))
        self.table.complete(1, self.owner)
        self.table.conclude(1)
        self.table.close(1, self.owner, success=True)

        self.assertFalse(self.table.cancel(1, rejected))
        self.assertNotIn(1, self.table.rooms)
        owner = object()
        self.table.open(1, owner)
        self.assertFalse(self.table.cancel(1, rejected))
        self.table.register(1, self.endpoint)
        self.assertEqual(self.table.complete(1, owner), ({self.endpoint: None}, False))

    def test_registered_receiver_can_cancel_before_sender_opens(self):
        self.table.register(1, self.endpoint)
        self.assertTrue(self.table.cancel(1, self.endpoint))
        self.assertTrue(self.table.open(1, self.owner).failed)

    def test_accepts_transfer_checks_registered_active_endpoint(self):
        other = ("10.0.0.2", 8000)
        self.assertFalse(self.table.accepts_transfer(1, self.endpoint))
        self.table.open(1, self.owner)
        self.table.register(1, self.endpoint)
        # Registered receiver is accepted even before complete() (PP stages).
        self.assertTrue(self.table.accepts_transfer(1, self.endpoint))
        self.assertFalse(self.table.accepts_transfer(1, other))
        self.table.complete(1, self.owner)
        self.table.conclude(1)
        self.assertFalse(self.table.accepts_transfer(1, self.endpoint))
        self.table.register(1, other)
        # Next request is promoted on close(success=True).
        self.assertFalse(self.table.accepts_transfer(1, other))
        self.table.close(1, self.owner, success=True)
        self.assertTrue(self.table.accepts_transfer(1, other))
        self.assertFalse(self.table.accepts_transfer(1, self.endpoint))

    def test_cancel_on_concluded_room_preserves_next_endpoint_on_old_endpoint_abort(
        self,
    ):
        next_ep = ("10.0.0.2", 8000)
        stranger = ("10.0.0.3", 8000)
        self.table.open(1, self.owner)
        self.table.register(1, self.endpoint)
        self.table.complete(1, self.owner)
        self.table.conclude(1)
        self.table.register(1, next_ep)

        self.assertFalse(self.table.cancel(1, self.endpoint))
        self.assertFalse(self.table.rooms[1].failed)
        self.assertFalse(self.table.cancel(1, stranger))
        self.assertFalse(self.table.rooms[1].failed)
        self.assertTrue(self.table.cancel(1, next_ep))
        self.assertTrue(self.table.rooms[1].failed)

    def test_no_lock_escapes_any_operation(self):
        for operation in (
            lambda: self.table.open(1, self.owner),
            lambda: self.table.register(1, self.endpoint),
            lambda: self.table.accepts_transfer(1, self.endpoint),
            lambda: self.table.complete(1, self.owner),
            lambda: self.table.fail(1),
            lambda: self.table.cancel(1, self.endpoint),
            lambda: self.table.close(1, self.owner),
        ):
            operation()
            self.assertTrue(self.table.lock.acquire(blocking=False))
            self.table.lock.release()


class TestEncoderFailures(unittest.TestCase):
    peer = ("decode", 1)

    def setUp(self):
        self.sent = Queue()
        self.table = DeferredBootstrap(
            60, notify_encoder_failure=lambda *args: self.sent.put(args)
        )
        self.worker = self.table.failures
        self.addCleanup(self.worker.close)

    def test_next_failure_during_release_in_either_order(self):
        for room in (1, 2):
            owner = object()
            self.table.open(room, owner)
            self.table.register(room, self.peer, generation=1)
            self.assertTrue(self.table.conclude(room))
            self.assertIsNone(self.table.register(room, self.peer, generation=1))
            self.assertFalse(self.table.cancel(room, self.peer, generation=1))
            if room == 1:
                self.table.register(room, self.peer, generation=2)
                self.assertEqual(
                    self.table.register(room, self.peer, generation=3),
                    ({self.peer: 3}, True),
                )
                self.assertFalse(self.table.cancel(room, self.peer, generation=3))
            self.table.fail_before_sender(room, 400)
            self.assertFalse(self.table.rooms[room].failed)
            self.table.close(room, owner, success=True)
            if room == 2:
                self.table.register(room, self.peer, generation=2)
            self.assertEqual(self.sent.get(timeout=5), (room, self.peer, 2, 400))

    def test_blocked_peer_does_not_block_others_or_resurrect_cancellations(self):
        release = threading.Event()
        self.addCleanup(release.set)

        def send(room, *args):
            self.sent.put(room)
            if room == 1:
                release.wait(5)
                raise TimeoutError()

        self.worker.send = send
        for room in range(1, 7):
            peer = ("other", 2) if room == 5 else self.peer
            self.table.register(room, peer, generation=1)
            self.table.fail_before_sender(room, 504)
            if room == 1:
                self.assertEqual(self.sent.get(timeout=5), 1)
        self.assertEqual(self.sent.get(timeout=5), 5)
        for room in (1, 2):
            self.assertTrue(self.table.cancel(room, self.peer, generation=1))
        self.table.rooms[3].expires_at = 0
        self.assertFalse(self.table.cancel(4, self.peer, generation=2))
        release.set()
        self.assertEqual(self.sent.get(timeout=5), 4)
        self.assertEqual(self.sent.get(timeout=5), 6)

    def block_first_send(self):
        release = threading.Event()
        self.addCleanup(release.set)

        def send(room, peer, generation, status):
            self.sent.put((room, generation))
            if room == 1:
                release.wait(5)

        self.worker.send = send
        self.table.register(1, self.peer, generation=1)
        self.table.fail_before_sender(1, 400)
        self.assertEqual(self.sent.get(timeout=5), (1, 1))
        return release

    def test_backlog_recovers_live_subscriptions_at_both_limits(self):
        """A full peer queue and a full peer table must not lose a wakeup."""
        self.worker.MAX_PEERS = 2
        self.worker.MAX_BACKLOG = 2
        self.worker.MAX_WORKERS = 1
        release = self.block_first_send()
        for room in range(2, 6):
            self.table.register(room, self.peer, generation=room)
            self.table.fail_before_sender(room, 400)
        for room in (6, 7, 8):
            self.table.fail_before_sender(room, 400)
            self.table.register(room, ("other", room), generation=room)
        with self.table.lock:
            self.assertLessEqual(len(self.worker.pending), 2)
            self.assertLessEqual(len(self.worker.pending[self.peer]), 2)
        self.assertTrue(self.table.cancel(3, self.peer, generation=3))
        self.assertTrue(self.table.cancel(7, ("other", 7), generation=7))
        self.table.register(4, self.peer, generation=9)
        self.table.register(4, self.peer, generation=4)
        release.set()
        self.assertCountEqual(
            [self.sent.get(timeout=5) for _ in range(5)],
            [(2, 2), (4, 9), (5, 5), (6, 6), (8, 8)],
        )

    def test_busy_peer_cannot_refill_ahead_of_a_waiting_peer(self):
        """Neither a new room nor a new generation may monopolize the last slot."""
        self.worker.MAX_PEERS = 1
        release = self.block_first_send()
        self.table.register(2, self.peer, generation=2)
        self.table.fail_before_sender(2, 400)
        self.table.register(3, ("other", 2), generation=3)
        self.table.fail_before_sender(3, 400)
        self.table.register(1, self.peer, generation=4)
        self.table.register(2, self.peer, generation=5)
        release.set()
        self.assertEqual(self.sent.get(timeout=5), (3, 3))
        self.assertCountEqual(
            [self.sent.get(timeout=5) for _ in range(2)], [(1, 4), (2, 5)]
        )

    def test_duplicate_registration_cannot_revive_or_replace_a_wakeup(self):
        """Replay cannot roll a failed subscription back or undo its cancellation."""
        release = self.block_first_send()
        for room in range(2, 5):
            self.table.register(room, self.peer, generation=3)
            self.table.fail_before_sender(room, 400)
        self.table.register(2, self.peer, generation=2)
        self.assertTrue(self.table.cancel(3, self.peer, generation=3))
        self.table.register(3, self.peer, generation=3)
        release.set()
        self.assertEqual(self.sent.get(timeout=5), (2, 3))
        self.assertEqual(self.sent.get(timeout=5), (4, 3))

    def test_retries_are_bounded_and_yield_to_other_peers(self):
        self.worker.MAX_WORKERS = 1
        release = threading.Event()
        self.addCleanup(release.set)

        def send(room, *args):
            self.sent.put(room)
            if room == 1:
                release.wait(5)
                raise TimeoutError()

        self.worker.send = send
        self.table.register(1, self.peer, generation=1)
        self.table.fail_before_sender(1, 400)
        self.assertEqual(self.sent.get(timeout=5), 1)
        self.table.register(2, ("other", 2))
        self.table.fail_before_sender(2, 400)
        release.set()
        self.assertEqual(self.sent.get(timeout=5), 2)
        for _ in range(self.worker.MAX_ATTEMPTS - 1):
            self.assertEqual(self.sent.get(timeout=5), 1)
        self.table.register(3, self.peer)
        self.table.fail_before_sender(3, 400)
        self.assertEqual(self.sent.get(timeout=5), 3)
        self.table.register(1, self.peer, generation=1)
        self.table.register(4, self.peer, generation=4)
        self.table.fail_before_sender(4, 400)
        self.assertEqual(self.sent.get(timeout=5), 4)


if __name__ == "__main__":
    unittest.main()
