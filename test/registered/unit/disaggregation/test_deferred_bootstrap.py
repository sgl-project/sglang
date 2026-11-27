"""Lifecycle tests for the shared pre-allocation bootstrap rendezvous."""

import itertools
import unittest
from unittest.mock import patch

from sglang.srt.disaggregation.common.bootstrap import DeferredBootstrap
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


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
                self.assertIn(((self.endpoint,), True), notifications)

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
            self.table.register(1, self.endpoint), ((self.endpoint,), False)
        )
        self.assertIsNone(self.table.register(1, self.endpoint))
        self.assertIsNone(self.table.complete(1, self.owner))
        other = ("other", 9999)
        self.assertEqual(self.table.register(1, other), ((other,), True))
        self.assertEqual(self.table.rooms[1].endpoints, (self.endpoint,))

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
                    self.table.complete(1, new_owner), ((self.endpoint,), False)
                )
                self.table.close(1, new_owner, success=True)

    def test_next_request_registers_before_release(self):
        """Once decode hears Success it may resume the room's request before this
        side releases it. Its registration must start the next room, not attach
        to the finished one, whose readiness was already sent."""
        self.table.open(1, self.owner)
        self.table.register(1, self.endpoint)
        self.assertEqual(
            self.table.complete(1, self.owner), ((self.endpoint,), False)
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
            self.table.complete(1, new_owner), ((self.endpoint,), False)
        )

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
        self.assertEqual(
            self.table.register(1, self.endpoint), ((self.endpoint,), True)
        )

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


class TestReplicaReceivers(unittest.TestCase):
    """Every attention-TP rank of an MLA decode receives a KV copy and registers
    the room; decode allocates only once all of them poll readiness."""

    N = 3

    def setUp(self):
        self.owner = object()
        self.receivers = tuple(("decode", 100 + i) for i in range(self.N))

    def test_readiness_reaches_all_receivers_once_in_any_order(self):
        events = [("register", r) for r in self.receivers] + [("complete", None)]
        for order in itertools.permutations(events):
            with self.subTest(order=order):
                table = DeferredBootstrap(10)
                table.open(1, self.owner)
                sent = []
                for action, receiver in order:
                    if action == "register":
                        notification = table.register(1, receiver, self.N)
                    else:
                        notification = table.complete(1, self.owner)
                    if notification is not None:
                        sent.append(notification)
                self.assertEqual(sent, [(self.receivers_in(order), False)])
                self.assertIsNone(table.complete(1, self.owner))

    def receivers_in(self, order):
        return tuple(r for action, r in order if action == "register")

    def test_true_duplicate_after_all_receivers_is_rejected(self):
        table = DeferredBootstrap(10)
        table.open(1, self.owner)
        for receiver in self.receivers:
            self.assertIsNone(table.register(1, receiver, self.N))
        extra = ("decode", 999)
        self.assertEqual(table.register(1, extra, self.N), ((extra,), True))
        # A receiver's repeated registration is idempotent.
        self.assertIsNone(table.register(1, self.receivers[0], self.N))
        self.assertEqual(table.rooms[1].endpoints, self.receivers)
        self.assertEqual(
            table.complete(1, self.owner), (self.receivers, False)
        )

    def test_receiver_count_mismatch_is_rejected(self):
        table = DeferredBootstrap(10)
        table.open(1, self.owner)
        table.register(1, self.receivers[0], self.N)
        other = self.receivers[1]
        self.assertEqual(table.register(1, other, self.N + 1), ((other,), True))
        self.assertEqual(table.rooms[1].endpoints, self.receivers[:1])

    def test_partial_registration_never_signals_and_failure_reaches_registered(self):
        for failure in ("prefill_fail", "decode_abort", "sender_close"):
            with self.subTest(failure=failure):
                table = DeferredBootstrap(10)
                table.open(1, self.owner)
                registered = self.receivers[:-1]
                for receiver in registered:
                    self.assertIsNone(table.register(1, receiver, self.N))
                self.assertIsNone(table.complete(1, self.owner))
                self.assertIsNone(table.handshake(1, self.owner))
                if failure == "prefill_fail":
                    notification = table.fail(1)
                elif failure == "decode_abort":
                    table.cancel(1)
                    notification = table.close(1, self.owner)
                else:
                    notification = table.close(1, self.owner)
                if failure == "decode_abort":
                    # Decode's own ABORT failed the room; close sends nothing.
                    self.assertIsNone(notification)
                else:
                    self.assertEqual(notification, (registered, True))
                late = self.receivers[-1]
                self.assertEqual(table.register(1, late, self.N), ((late,), True))
                self.assertIsNone(table.complete(1, self.owner))

    def test_partial_registration_room_expires(self):
        now = [0.0]
        with patch(
            "sglang.srt.disaggregation.common.bootstrap.time.monotonic",
            side_effect=lambda: now[0],
        ):
            table = DeferredBootstrap(10)
            table.register(1, self.receivers[0], self.N)
            table.open(2, self.owner)
            table.register(2, self.receivers[0], self.N)
            table.close(2, self.owner)
            now[0] = 11.0
            table.register(3, self.receivers[0])
            self.assertEqual(set(table.rooms), {3})

    def test_handshake_spans_last_registration_to_destination(self):
        now = [0.0]
        with patch(
            "sglang.srt.disaggregation.common.bootstrap.time.monotonic",
            side_effect=lambda: now[0],
        ):
            table = DeferredBootstrap(10)
            table.open(1, self.owner)
            table.complete(1, self.owner)
            for i, receiver in enumerate(self.receivers):
                now[0] = 1.0 + i
                table.register(1, receiver, self.N)
            now[0] = 5.5
            table.mark_destination(1)
            handshake = table.handshake(1, self.owner)
        self.assertEqual(handshake.endpoints, self.receivers)
        self.assertEqual(handshake.registered_at, 1.0 + self.N - 1)
        self.assertEqual(handshake.seconds, 5.5 - (1.0 + self.N - 1))

    def test_room_reuse_carries_all_next_receivers(self):
        for released_after in range(self.N + 1):
            with self.subTest(registered_before_release=released_after):
                table = DeferredBootstrap(10)
                table.open(1, self.owner)
                for receiver in self.receivers:
                    table.register(1, receiver, self.N)
                table.complete(1, self.owner)
                table.conclude(1)
                before = self.receivers[:released_after]
                for receiver in before:
                    self.assertIsNone(table.register(1, receiver, self.N))
                # Beyond the announced count the next room ignores it, as a
                # single receiver's next room does.
                if released_after == self.N:
                    self.assertIsNone(table.register(1, ("decode", 999), self.N))
                self.assertIsNone(table.close(1, self.owner, success=True))
                new_owner = object()
                self.assertIsNotNone(table.open(1, new_owner))
                if released_after < self.N:
                    self.assertIsNone(table.complete(1, new_owner))
                sent = []
                for receiver in self.receivers[released_after:]:
                    notification = table.register(1, receiver, self.N)
                    if notification is not None:
                        sent.append(notification)
                if released_after == self.N:
                    sent.append(table.complete(1, new_owner))
                self.assertEqual(sent, [(self.receivers, False)])


if __name__ == "__main__":
    unittest.main()
