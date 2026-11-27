"""Bookkeeping for bootstrap rendezvous before decode has reserved KV.

The transfer backend still owns the destination-pointer handshake and abort
draining. This table only joins a completed optimistic prefill with decode's
control endpoints. It performs no I/O, including while holding its lock.

A room's receivers are the decode ranks that each hold a replica of the
request's KV from this prefill rank: one, or every attention-TP rank of a
decode DP group whose attention TP exceeds prefill's (MLA). Decode allocates
only once all of them poll readiness, so readiness goes out once all have
registered, and a failure reaches every receiver registered so far.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass

import msgspec

Endpoint = tuple[str, int]
BootstrapNotification = tuple[tuple[Endpoint, ...], bool] | None


class DecodeHandshake(msgspec.Struct, frozen=True):
    endpoints: tuple[Endpoint, ...]
    # From the readiness message to decode's destination; a wait for decode's
    # registration is not part of it.
    seconds: float
    # time.monotonic() of the registration that completed the room's receivers.
    registered_at: float


@dataclass
class BootstrapRoom:
    owner: object | None = None
    endpoints: tuple[Endpoint, ...] = ()
    # Receivers decode announced with its first registration of the room.
    expected: int = 1
    ready: bool = False
    ready_notified: bool = False
    failed: bool = False
    expires_at: float = 0.0
    # time.monotonic() of the registration that completed the receivers, of the
    # readiness message, sent once both the source is ready and all receivers
    # have registered, and of decode's destination.
    registered_at: float | None = None
    ready_notified_at: float | None = None
    destination_at: float | None = None
    # The transfer succeeded and decode has been told; the owner has not
    # released the room yet.
    concluded: bool = False
    # Decode's registrations of the room's next request, which arrived while
    # this one was concluded but not released.
    next_endpoints: tuple[Endpoint, ...] = ()
    next_expected: int = 1
    next_registered_at: float | None = None

    @property
    def registered(self) -> bool:
        return len(self.endpoints) == self.expected


def _admits(
    endpoints: tuple[Endpoint, ...], expected: int, announced: int
) -> bool:
    """Whether a new receiver announcing `announced` receivers can join."""
    return not endpoints or (len(endpoints) < expected and announced == expected)


class DeferredBootstrap:
    def __init__(self, timeout: float):
        self.timeout = timeout
        self.rooms: dict[int, BootstrapRoom] = {}
        self.lock = threading.Lock()
        self._next_cleanup = 0.0

    def _room(self, room: int) -> BootstrapRoom:
        now = time.monotonic()
        if now >= self._next_cleanup:
            # Active senders own their lifetime. Unmatched endpoints and closed
            # rooms expire, including cancellation before the sender exists.
            self.rooms = {
                key: state
                for key, state in self.rooms.items()
                if state.owner is not None or state.expires_at > now
            }
            self._next_cleanup = now + min(1.0, self.timeout)
        return self.rooms.setdefault(room, BootstrapRoom(expires_at=now + self.timeout))

    @staticmethod
    def _notification(state: BootstrapRoom) -> BootstrapNotification:
        if not state.endpoints:
            return None
        if state.failed:
            return state.endpoints, True
        if state.ready and state.registered and not state.ready_notified:
            # One readiness message per transfer and PP stage, sent before
            # that stage's Success; so none can trail the room's Success
            # and accidentally admit the next transfer using this room.
            state.ready_notified = True
            state.ready_notified_at = time.monotonic()
            return state.endpoints, False
        return None

    def open(self, room: int, owner: object) -> BootstrapRoom | None:
        with self.lock:
            state = self._room(room)
            if state.owner is not None:
                return None
            state.owner = owner
            return state

    def register(
        self, room: int, endpoint: Endpoint, expected: int = 1
    ) -> BootstrapNotification:
        """Register one of the `expected` decode receivers of the room."""
        with self.lock:
            state = self._room(room)
            if state.concluded:
                # Decode heard Success, so this registers the room's next
                # request; it applies once this one is released.
                self._register_next(state, endpoint, expected)
                return None
            if endpoint not in state.endpoints:
                if not _admits(state.endpoints, state.expected, expected):
                    # A room identifies one request, not a reusable allocation
                    # slot. Reject another receiver without replacing any.
                    return (endpoint,), True
                if not state.endpoints:
                    state.expected = expected
                state.endpoints = state.endpoints + (endpoint,)
                if state.registered:
                    state.registered_at = time.monotonic()
            if state.failed:
                # The receivers registered before the failure were told then.
                return (endpoint,), True
            return self._notification(state)

    @staticmethod
    def _register_next(state: BootstrapRoom, endpoint: Endpoint, expected: int) -> None:
        if endpoint in state.next_endpoints or not _admits(
            state.next_endpoints, state.next_expected, expected
        ):
            return
        if not state.next_endpoints:
            state.next_expected = expected
        state.next_endpoints = state.next_endpoints + (endpoint,)
        if len(state.next_endpoints) == state.next_expected:
            state.next_registered_at = time.monotonic()

    def complete(self, room: int, owner: object) -> BootstrapNotification:
        with self.lock:
            state = self.rooms.get(room)
            if state is None or state.owner is not owner or state.failed:
                return None
            state.ready = True
            return self._notification(state)

    def conclude(self, room: int) -> bool:
        """Commit the room's transfer success before decode is told. False when
        a failure or cancellation won, which then owns decode's notification."""
        with self.lock:
            state = self.rooms.get(room)
            if state is None or state.owner is None or state.failed:
                return False
            state.concluded = True
            return True

    def awaits_release(self, room: int) -> bool:
        """Whether the room's previous request succeeded but is not released;
        its next request must not open the room until then."""
        with self.lock:
            state = self.rooms.get(room)
            return state is not None and state.owner is not None and state.concluded

    def mark_destination(self, room: int) -> None:
        with self.lock:
            state = self.rooms.get(room)
            if state is not None and state.destination_at is None:
                state.destination_at = time.monotonic()

    def handshake(self, room: int, owner: object) -> DecodeHandshake | None:
        with self.lock:
            state = self.rooms.get(room)
            if (
                state is None
                or state.owner is not owner
                or not state.registered
                or state.registered_at is None
                or state.ready_notified_at is None
                or state.destination_at is None
            ):
                return None
            return DecodeHandshake(
                endpoints=state.endpoints,
                seconds=state.destination_at - state.ready_notified_at,
                registered_at=state.registered_at,
            )

    def fail(self, room: int) -> BootstrapNotification:
        with self.lock:
            state = self._room(room)
            if state.failed or state.concluded:
                # Decode already holds a concluded transfer's Success.
                return None
            state.failed = True
            return self._notification(state)

    def cancel(self, room: int) -> None:
        """Record decode's ABORT; on a concluded room it cancels the room's
        next request, the only one decode can still abort."""
        with self.lock:
            self._room(room).failed = True

    def close(
        self, room: int, owner: object, *, success: bool = False
    ) -> BootstrapNotification:
        with self.lock:
            state = self.rooms.get(room)
            if state is None or state.owner is not owner:
                return None
            if not state.failed and (success or state.concluded):
                # The transfer worker already told decode. Registrations of the
                # room's next request that arrived since start that room.
                if not state.next_endpoints:
                    del self.rooms[room]
                else:
                    self.rooms[room] = BootstrapRoom(
                        endpoints=state.next_endpoints,
                        expected=state.next_expected,
                        registered_at=state.next_registered_at,
                        expires_at=time.monotonic() + self.timeout,
                    )
                return None
            state.owner = None
            state.concluded = False
            already_failed = state.failed
            state.failed = True
            state.expires_at = time.monotonic() + self.timeout
            # Retain a bounded tombstone: a late endpoint must not wait forever
            # or attach to a second request using the same bootstrap room.
            return None if already_failed else self._notification(state)
