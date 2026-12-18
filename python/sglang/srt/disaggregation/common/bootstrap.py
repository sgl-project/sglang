"""Bookkeeping for bootstrap rendezvous before decode has reserved KV.

The transfer backend still owns the destination-pointer handshake and abort
draining. This table only joins a completed optimistic prefill with decode's
control endpoint. It performs no I/O, including while holding its lock.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field

BootstrapNotification = tuple[list[tuple[str, int]], bool] | None


@dataclass
class BootstrapRoom:
    owner: object | None = None
    endpoints: set[tuple[str, int]] = field(default_factory=set)
    expected_endpoints: int | None = None
    ready: bool = False
    ready_notified: set[tuple[str, int]] = field(default_factory=set)
    failed: bool = False
    expires_at: float = 0.0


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
        if state.endpoints:
            if state.failed:
                return sorted(state.endpoints), True
            pending = state.endpoints - state.ready_notified
            if state.ready and pending:
                # One readiness message per destination. Decode must consume it
                # before publishing destinations, so none can trail Success
                # and accidentally admit the next transfer using this room.
                state.ready_notified.update(pending)
                return sorted(pending), False
        return None

    def open(self, room: int, owner: object) -> BootstrapRoom | None:
        with self.lock:
            state = self._room(room)
            if state.owner is not None:
                return None
            state.owner = owner
            return state

    def register(
        self, room: int, endpoint: tuple[str, int], expected_endpoints: int = 1
    ) -> BootstrapNotification:
        with self.lock:
            state = self._room(room)
            if expected_endpoints < 1 or (
                state.expected_endpoints is not None
                and state.expected_endpoints != expected_endpoints
            ):
                return [endpoint], True
            state.expected_endpoints = expected_endpoints
            if (
                endpoint not in state.endpoints
                and len(state.endpoints) >= expected_endpoints
            ):
                # Fan-out is bounded by the destination-pointer handshake's
                # topology. A colliding request cannot replace a receiver.
                return [endpoint], True
            state.endpoints.add(endpoint)
            if state.failed:
                return [endpoint], True
            return self._notification(state)

    def complete(self, room: int, owner: object) -> BootstrapNotification:
        with self.lock:
            state = self.rooms.get(room)
            if state is None or state.owner is not owner or state.failed:
                return None
            state.ready = True
            return self._notification(state)

    def fail(self, room: int) -> BootstrapNotification:
        with self.lock:
            state = self._room(room)
            if state.failed:
                return None
            state.failed = True
            return self._notification(state)

    def close(
        self, room: int, owner: object, *, success: bool = False
    ) -> BootstrapNotification:
        with self.lock:
            state = self.rooms.get(room)
            if state is None or state.owner is not owner:
                return None
            if success and not state.failed:
                # The caller clears transport state before sending Success.
                # Only then can decode reuse this room for recomputation.
                del self.rooms[room]
                return (sorted(state.endpoints), False) if state.endpoints else None
            state.owner = None
            already_failed = state.failed
            state.failed = True
            state.expires_at = time.monotonic() + self.timeout
            # Retain a bounded tombstone: a late endpoint must not wait forever
            # or attach to a second request using the same bootstrap room.
            return None if already_failed else self._notification(state)
