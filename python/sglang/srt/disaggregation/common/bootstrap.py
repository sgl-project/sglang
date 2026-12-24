"""Bookkeeping for bootstrap rendezvous before decode has reserved KV.

The transfer backend still owns the destination-pointer handshake and abort
draining. This table only joins a completed optimistic prefill with decode's
control endpoint. It performs no I/O, including while holding its lock.
"""

from __future__ import annotations

import enum
import threading
import time

import msgspec

Endpoint = tuple[str, int]
BootstrapNotification = tuple[list[Endpoint], bool] | None


class Destinations(enum.Enum):
    """What prefill does with the destinations a decode rank sent for a room."""

    ACCEPT = enum.auto()
    # Of an earlier request of the room, or too early for its next one.
    IGNORE = enum.auto()
    # Decode has not heard how the room ended.
    SUCCEEDED = enum.auto()
    FAILED = enum.auto()


class BootstrapRoom(msgspec.Struct):
    owner: object | None = None
    endpoints: list[Endpoint] = []
    fan_in: int = 1
    ready: bool = False
    ready_notified: list[Endpoint] = []
    failed: bool = False
    expires_at: float = 0.0
    # The transfer succeeded and decode has been told; the owner has not
    # released the room yet.
    concluded: bool = False
    # Decode's registrations of the room's next request, which arrived while
    # this one was concluded but not released.
    next_endpoints: list[Endpoint] = []
    next_fan_in: int = 1
    # An earlier request used the room too.
    reused: bool = False


class DeferredBootstrap:
    def __init__(self, timeout: float):
        self.timeout = timeout
        self.rooms: dict[int, BootstrapRoom] = {}
        # When to forget each released success, oldest first.
        self.finished: dict[int, float] = {}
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
            while self.finished and next(iter(self.finished.values())) <= now:
                del self.finished[next(iter(self.finished))]
            self._next_cleanup = now + min(1.0, self.timeout)
        state = self.rooms.get(room)
        if state is None:
            state = self.rooms[room] = BootstrapRoom(
                expires_at=now + self.timeout,
                reused=self.finished.pop(room, None) is not None,
            )
        return state

    @staticmethod
    def _notification(
        state: BootstrapRoom, endpoints: list[Endpoint]
    ) -> BootstrapNotification:
        if not endpoints:
            return None
        if state.failed:
            return endpoints, True
        if state.ready:
            # One readiness message per transfer and PP stage, sent before
            # that stage's Success; so none can trail the room's Success
            # and accidentally admit the next transfer using this room.
            pending = [e for e in endpoints if e not in state.ready_notified]
            if pending:
                state.ready_notified = state.ready_notified + pending
                return pending, False
        return None

    def open(self, room: int, owner: object) -> BootstrapRoom | None:
        with self.lock:
            state = self._room(room)
            if state.owner is not None:
                return None
            state.owner = owner
            return state

    def register(
        self, room: int, endpoint: Endpoint, *, fan_in: int = 1
    ) -> BootstrapNotification:
        with self.lock:
            state = self._room(room)
            if state.concluded:
                # Decode heard Success, so this registers the room's next
                # request; it applies once this one is released.
                if not state.next_endpoints:
                    state.next_fan_in = fan_in
                if (
                    endpoint not in state.next_endpoints
                    and len(state.next_endpoints) < state.next_fan_in
                ):
                    state.next_endpoints = state.next_endpoints + [endpoint]
                return None
            if endpoint in state.endpoints:
                # Decode repeats a registration it got no answer to. Its
                # destinations follow on the same connection, so the room cannot
                # conclude before this readiness is sent.
                state.ready_notified = [
                    e for e in state.ready_notified if e != endpoint
                ]
                return self._notification(state, [endpoint])
            if not state.endpoints:
                state.fan_in = fan_in
            if fan_in != state.fan_in or len(state.endpoints) >= state.fan_in:
                # A room identifies one request, not a reusable allocation slot.
                # Reject another receiver without replacing the registered ones.
                return [endpoint], True
            state.endpoints = state.endpoints + [endpoint]
            return self._notification(state, [endpoint])

    def admit_destinations(self, room: int, endpoint: Endpoint) -> Destinations:
        """Decode repeats a room's destinations until it hears Success, so a copy
        can arrive after the room concluded or while its next request opens.
        Recording that copy would point the next transfer at released pages."""
        with self.lock:
            state = self.rooms.get(room)
            if state is None:
                if self.finished.get(room, 0.0) > time.monotonic():
                    return Destinations.SUCCEEDED
                return Destinations.ACCEPT
            if state.failed:
                return Destinations.FAILED
            if state.concluded:
                if endpoint in state.next_endpoints:
                    return Destinations.IGNORE
                return Destinations.SUCCEEDED
            if state.reused and endpoint not in state.endpoints:
                return Destinations.IGNORE
            return Destinations.ACCEPT

    def complete(self, room: int, owner: object) -> BootstrapNotification:
        with self.lock:
            state = self.rooms.get(room)
            if state is None or state.owner is not owner or state.failed:
                return None
            state.ready = True
            return self._notification(state, state.endpoints)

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

    def fail(self, room: int) -> BootstrapNotification:
        with self.lock:
            state = self._room(room)
            if state.failed or state.concluded:
                # Decode already holds a concluded transfer's Success.
                return None
            state.failed = True
            return self._notification(state, state.endpoints)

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
                # The transfer worker already told decode. A registration of the
                # room's next request that arrived since starts that room.
                if not state.next_endpoints:
                    del self.rooms[room]
                    self.finished.pop(room, None)
                    self.finished[room] = time.monotonic() + self.timeout
                else:
                    self.rooms[room] = BootstrapRoom(
                        endpoints=state.next_endpoints,
                        fan_in=state.next_fan_in,
                        expires_at=time.monotonic() + self.timeout,
                        reused=True,
                    )
                return None
            state.owner = None
            state.concluded = False
            already_failed = state.failed
            state.failed = True
            state.expires_at = time.monotonic() + self.timeout
            # Retain a bounded tombstone: a late endpoint must not wait forever
            # or attach to a second request using the same bootstrap room.
            return (
                None if already_failed else self._notification(state, state.endpoints)
            )
