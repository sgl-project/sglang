"""Lifecycle tests for the shared pre-allocation bootstrap rendezvous."""

import itertools
import unittest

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

    def test_conflicting_next_registration_is_rejected_before_release(self):
        self.table.open(1, self.owner)
        self.table.register(1, self.endpoint)
        self.table.conclude(1)
        peers = [("decode", port) for port in (1, 2, 3)]
        self.assertIsNone(self.table.register(1, peers[0], fan_in=2))
        self.assertEqual(self.table.register(1, peers[1]), ([peers[1]], True))
        self.assertIsNone(self.table.register(1, peers[1], fan_in=2))
        self.assertEqual(self.table.register(1, peers[2], fan_in=2), ([peers[2]], True))
        self.assertFalse(self.table.cancel(1, peers[2]))
        self.table.close(1, self.owner, success=True)
        owner = object()
        self.table.open(1, owner)
        self.assertEqual(self.table.complete(1, owner), (peers[:2], False))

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
        self.assertEqual(self.table.register(1, late, fan_in=2), ([late], True))

    def test_success_cannot_reset_cancelled_room(self):
        self.table.open(1, self.owner)
        self.table.fail(1)
        self.table.close(1, self.owner, success=True)
        self.assertEqual(self.table.register(1, self.endpoint), ([self.endpoint], True))

    def test_rejected_receiver_abort_does_not_cancel_registered_receiver(self):
        other = ("10.0.0.2", 8000)
        self.table.open(1, self.owner)
        self.assertIsNone(self.table.register(1, self.endpoint))
        self.assertEqual(self.table.register(1, other), ([other], True))
        self.assertFalse(self.table.cancel(1, other))
        self.assertFalse(self.table.rooms[1].failed)
        self.assertFalse(self.table.cancelled_by_decode(1))
        self.assertEqual(self.table.complete(1, self.owner), ([self.endpoint], False))

    def test_rejected_abort_cannot_claim_a_reused_room(self):
        rejected = ("other", 9999)
        self.table.open(1, self.owner)
        self.table.register(1, self.endpoint)
        self.assertEqual(self.table.register(1, rejected), ([rejected], True))
        self.table.complete(1, self.owner)
        self.table.conclude(1)
        self.table.close(1, self.owner, success=True)

        self.assertFalse(self.table.cancel(1, rejected))
        self.assertNotIn(1, self.table.rooms)
        owner = object()
        self.table.open(1, owner)
        self.assertFalse(self.table.cancel(1, rejected))
        self.table.register(1, self.endpoint)
        self.assertEqual(self.table.complete(1, owner), ([self.endpoint], False))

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


if __name__ == "__main__":
    unittest.main()
