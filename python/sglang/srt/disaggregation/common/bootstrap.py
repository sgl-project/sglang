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
BootstrapNotification = tuple[dict[Endpoint, int | None], bool] | None


class BootstrapRoom(msgspec.Struct):
    owner: object | None = None
    endpoints: list[Endpoint] = []
    endpoint_generations: dict[Endpoint, int] = msgspec.field(default_factory=dict)
    fan_in: int = 1
    ready: bool = False
    ready_notified: list[Endpoint] = []
    failed: bool = False
    failed_wakeup_endpoints: list[Endpoint] = []
    failed_notified: list[Endpoint] = []
    # Count failed async replay attempts per endpoint without recording delivery.
    failed_retry_counts: dict[Endpoint, int] = msgspec.field(default_factory=dict)
    failure_status_code: int | None = None
    expires_at: float = 0.0
    # The transfer succeeded and decode has been told; the owner has not
    # released the room yet.
    concluded: bool = False
    # Decode's registrations of the room's next request, which arrived while
    # this one was concluded but not released.
    next_endpoints: list[Endpoint] = []
    next_endpoint_generations: dict[Endpoint, int] = msgspec.field(default_factory=dict)
    next_fan_in: int = 1


class DeferredBootstrap:
    def __init__(self, timeout: float, max_failed_notify_retries: int = 3):
        self.timeout = timeout
        self.max_failed_notify_retries = max_failed_notify_retries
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
            return {ep: state.endpoint_generations.get(ep) for ep in endpoints}, True
        if state.ready:
            # One readiness message per transfer and PP stage, sent before
            # that stage's Success; so none can trail the room's Success
            # and accidentally admit the next transfer using this room.
            pending = [e for e in endpoints if e not in state.ready_notified]
            if pending:
                state.ready_notified = state.ready_notified + pending
                return {ep: state.endpoint_generations.get(ep) for ep in pending}, False
        return None

    def open(self, room: int, owner: object) -> BootstrapRoom | None:
        with self.lock:
            state = self._room(room)
            if state.owner is not None:
                return None
            state.owner = owner
            return state

    def register_with_context(
        self,
        room: int,
        endpoint: Endpoint,
        *,
        fan_in: int = 1,
        generation: int | None = None,
    ) -> tuple[
        BootstrapNotification,
        bool,
        int | None,
        BootstrapRoom | None,
    ]:
        """Register `endpoint` and atomically snapshot failure-wakeup metadata."""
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
                if generation is not None and endpoint in state.next_endpoints:
                    state.next_endpoint_generations[endpoint] = generation
                return None, False, None, None
            if endpoint in state.endpoints:
                if generation is not None:
                    if (
                        generation != state.endpoint_generations.get(endpoint)
                        and endpoint in state.failed_notified
                    ):
                        state.failed_notified.remove(endpoint)
                    state.endpoint_generations[endpoint] = generation
                state.failed_retry_counts.pop(endpoint, None)
                if state.failed and endpoint not in state.failed_wakeup_endpoints:
                    state.failed_wakeup_endpoints = state.failed_wakeup_endpoints + [
                        endpoint
                    ]
                return (
                    self._notification(state, [endpoint]),
                    state.failed and endpoint in state.failed_wakeup_endpoints,
                    state.failure_status_code,
                    state,
                )
            if not state.endpoints:
                state.fan_in = fan_in
            if fan_in != state.fan_in or len(state.endpoints) >= state.fan_in:
                # A room identifies one request, not a reusable allocation slot.
                # Reject another receiver without replacing the registered ones.
                return ({endpoint: generation}, True), False, None, None
            state.endpoints = state.endpoints + [endpoint]
            if generation is not None:
                state.endpoint_generations[endpoint] = generation
            if state.failed and endpoint not in state.failed_wakeup_endpoints:
                state.failed_wakeup_endpoints = state.failed_wakeup_endpoints + [
                    endpoint
                ]
            return (
                self._notification(state, [endpoint]),
                state.failed and endpoint in state.failed_wakeup_endpoints,
                state.failure_status_code,
                state,
            )

    def register(
        self,
        room: int,
        endpoint: Endpoint,
        *,
        fan_in: int = 1,
        generation: int | None = None,
    ) -> BootstrapNotification:
        return self.register_with_context(
            room, endpoint, fan_in=fan_in, generation=generation
        )[0]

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

    def fail_with_context(
        self,
        room: int,
        *,
        unowned_only: bool = False,
        status_code: int | None = None,
    ) -> tuple[
        BootstrapNotification,
        BootstrapRoom | None,
    ]:
        with self.lock:
            state = self._room(room)
            if unowned_only and state.owner is not None:
                # A rejected encoder request never owned an active sender.
                return None, None
            if state.failed or state.concluded:
                # Decode already holds a concluded transfer's Success.
                return None, None
            state.failed = True
            state.failed_wakeup_endpoints = list(state.endpoints)
            state.failure_status_code = status_code
            if state.owner is None:
                state.expires_at = time.monotonic() + self.timeout
            return self._notification(state, state.endpoints), state

    def fail(
        self,
        room: int,
        *,
        unowned_only: bool = False,
        status_code: int | None = None,
    ) -> BootstrapNotification:
        return self.fail_with_context(
            room, unowned_only=unowned_only, status_code=status_code
        )[0]

    def room_state_for(self, room: int) -> BootstrapRoom | None:
        with self.lock:
            return self.rooms.get(room)

    def is_current_failed_room(
        self, room: int, expected_state: BootstrapRoom, endpoint: Endpoint
    ) -> bool:
        """Whether `expected_state` is still the active failed room for `endpoint`."""
        with self.lock:
            state = self.rooms.get(room)
            return (
                state is expected_state
                and state.failed
                and endpoint in state.failed_wakeup_endpoints
            )

    def mark_failed_notified(
        self,
        room: int,
        endpoint: Endpoint,
        *,
        generation: int | None = None,
        expected_state: BootstrapRoom | None = None,
    ) -> None:
        with self.lock:
            state = self.rooms.get(room)
            if (
                state is not None
                and (expected_state is None or state is expected_state)
                and state.endpoint_generations.get(endpoint) == generation
                and state.failed
                and endpoint not in state.failed_notified
            ):
                state.failed_notified = state.failed_notified + [endpoint]

    def pending_failures_for(
        self,
        endpoint: Endpoint,
        limit: int,
        *,
        exclude_wakeups: set[tuple[int, int, int | None]] | None = None,
    ) -> tuple[list[tuple[int, int | None, BootstrapRoom, int | None]], bool]:
        """Return up to `limit` un-notified failed rooms subscribed by `endpoint`,
        plus whether more remain."""
        now = time.monotonic()
        with self.lock:
            items: list[tuple[int, int | None, BootstrapRoom, int | None]] = []
            has_more = False
            for room, state in self.rooms.items():
                if (
                    state.failed
                    and (state.owner is not None or state.expires_at > now)
                    and endpoint in state.failed_wakeup_endpoints
                    and endpoint not in state.failed_notified
                    and state.failed_retry_counts.get(endpoint, 0)
                    < self.max_failed_notify_retries
                ):
                    generation = state.endpoint_generations.get(endpoint)
                    if (
                        exclude_wakeups is not None
                        and (room, id(state), generation) in exclude_wakeups
                    ):
                        continue
                    if len(items) >= limit:
                        has_more = True
                        break
                    items.append((room, state.failure_status_code, state, generation))
            return items, has_more

    def pending_failure_endpoints(
        self, active: set[Endpoint], limit: int
    ) -> list[Endpoint]:
        """Return up to `limit` endpoints not in `active` that have un-notified
        failed rooms."""
        now = time.monotonic()
        with self.lock:
            endpoints: list[Endpoint] = []
            seen = set(active)
            for state in self.rooms.values():
                if not state.failed or (
                    state.owner is None and state.expires_at <= now
                ):
                    continue
                for ep in state.failed_wakeup_endpoints:
                    if (
                        ep not in seen
                        and ep not in state.failed_notified
                        and state.failed_retry_counts.get(ep, 0)
                        < self.max_failed_notify_retries
                    ):
                        seen.add(ep)
                        endpoints.append(ep)
                        if len(endpoints) >= limit:
                            return endpoints
            return endpoints

    def record_failed_notify_failure(
        self,
        room: int,
        endpoint: Endpoint,
        *,
        generation: int | None = None,
        expected_state: BootstrapRoom | None = None,
    ) -> bool:
        """Record a failed async failure-wakeup attempt; return True while retries remain."""
        with self.lock:
            state = self.rooms.get(room)
            if (
                state is None
                or (expected_state is not None and state is not expected_state)
                or state.endpoint_generations.get(endpoint) != generation
                or not state.failed
                or endpoint not in state.failed_wakeup_endpoints
            ):
                return False
            count = state.failed_retry_counts.get(endpoint, 0) + 1
            state.failed_retry_counts[endpoint] = count
            return count < self.max_failed_notify_retries

    def accepts_transfer(self, room: int, endpoint: Endpoint) -> bool:
        """A different rank's readiness can trigger TRANSFER even after rejection here."""
        with self.lock:
            state = self.rooms.get(room)
            if state is None or state.failed:
                return False
            endpoints = state.next_endpoints if state.concluded else state.endpoints
            return endpoint in endpoints

    def cancel(self, room: int, endpoint: Endpoint | None = None) -> bool:
        """Accept ABORT only from a registered endpoint once the room has one."""
        with self.lock:
            state = self._room(room)
            endpoints = state.next_endpoints or state.endpoints
            if endpoint is not None and endpoints and endpoint not in endpoints:
                return False
            if state.failed and endpoint is not None:
                # Other subscribed ranks may still need the recorded failure.
                if endpoint in state.failed_wakeup_endpoints:
                    state.failed_wakeup_endpoints.remove(endpoint)
            else:
                state.failed = True
                state.failed_wakeup_endpoints = []
            return True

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
                        endpoint_generations=state.next_endpoint_generations,
                        fan_in=state.next_fan_in,
                        expires_at=time.monotonic() + self.timeout,
                    )
                return None
            state.owner = None
            state.concluded = False
            already_failed = state.failed
            state.failed = True
            if not already_failed:
                state.failed_wakeup_endpoints = list(state.endpoints)
            state.expires_at = time.monotonic() + self.timeout
            # Retain a bounded tombstone: a late endpoint must not wait forever
            # or attach to a second request using the same bootstrap room.
            return (
                None if already_failed else self._notification(state, state.endpoints)
            )
