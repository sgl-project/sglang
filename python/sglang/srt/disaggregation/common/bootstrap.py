"""Bookkeeping for bootstrap rendezvous before decode has reserved KV.

The transfer backend still owns the destination-pointer handshake and abort
draining. This table only joins a completed optimistic prefill with decode's
control endpoint. It performs no I/O, including while holding its lock.
"""

from __future__ import annotations

import threading
import time

import msgspec

Endpoint = tuple[str, int]
BootstrapNotification = tuple[list[Endpoint], bool] | None


class DecodeHandshake(msgspec.Struct, frozen=True):
    endpoints: tuple[Endpoint, ...]
    # From the latest readiness message to decode's destination; a wait for a
    # decode endpoint's registration is not part of it.
    seconds: float
    # time.monotonic() of the latest decode endpoint's registration of the room.
    registered_at: float


class BootstrapRoom(msgspec.Struct):
    owner: object | None = None
    endpoints: list[Endpoint] = []
    fan_in: int = 1
    ready: bool = False
    ready_notified: list[Endpoint] = []
    failed: bool = False
    cancelled_by_decode: bool = False
    expires_at: float = 0.0
    # time.monotonic() of the latest decode endpoint's registration, of the
    # latest readiness message, sent to each endpoint once both the source is
    # ready and that endpoint has registered, and of decode's destination.
    registered_at: float | None = None
    ready_notified_at: float | None = None
    destination_at: float | None = None
    # The transfer succeeded and decode has been told; the owner has not
    # released the room yet.
    concluded: bool = False
    # Decode's registrations of the room's next request, which arrived while
    # this one was concluded but not released.
    next_endpoints: list[Endpoint] = []
    next_fan_in: int = 1
    next_registered_at: float | None = None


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
                state.ready_notified_at = time.monotonic()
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
                # A cancelled next request will never be promoted on close().
                if state.failed:
                    return [endpoint], True
                if endpoint in state.next_endpoints:
                    return None
                if not state.next_endpoints:
                    state.next_fan_in = fan_in
                if fan_in != state.next_fan_in or len(state.next_endpoints) >= fan_in:
                    return [endpoint], True
                state.next_endpoints = state.next_endpoints + [endpoint]
                state.next_registered_at = time.monotonic()
                return None
            if endpoint in state.endpoints:
                return self._notification(state, [endpoint])
            if not state.endpoints:
                state.fan_in = fan_in
            if fan_in != state.fan_in or len(state.endpoints) >= state.fan_in:
                # A room identifies one request, not a reusable allocation slot.
                # Reject another receiver without replacing the registered ones.
                return [endpoint], True
            state.endpoints = state.endpoints + [endpoint]
            state.registered_at = time.monotonic()
            return self._notification(state, [endpoint])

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
                or not state.endpoints
                or state.registered_at is None
                or state.ready_notified_at is None
                or state.destination_at is None
            ):
                return None
            return DecodeHandshake(
                endpoints=tuple(state.endpoints),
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
            return self._notification(state, state.endpoints)

    def accepts_transfer(self, room: int, endpoint: Endpoint) -> bool:
        """Whether `endpoint` is registered to publish transfer metadata for `room`."""
        with self.lock:
            state = self.rooms.get(room)
            if state is None or state.failed or state.concluded:
                return False
            return endpoint in state.endpoints

    def cancel(self, room: int, endpoint: Endpoint) -> bool:
        """Cancel if the sender of ABORT owns the current or pending request."""
        with self.lock:
            # A late ABORT must not create a failed room after successful release.
            state = self.rooms.get(room)
            if state is None:
                return False
            endpoints = state.next_endpoints if state.concluded else state.endpoints
            if endpoint not in endpoints:
                return False
            if not state.failed and not state.concluded:
                state.cancelled_by_decode = True
            state.failed = True
            return True

    def cancelled_by_decode(self, room: int) -> bool:
        with self.lock:
            state = self.rooms.get(room)
            if state is None or state.owner is None:
                return False
            return state.cancelled_by_decode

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
                else:
                    self.rooms[room] = BootstrapRoom(
                        endpoints=state.next_endpoints,
                        fan_in=state.next_fan_in,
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
            return (
                None if already_failed else self._notification(state, state.endpoints)
            )
