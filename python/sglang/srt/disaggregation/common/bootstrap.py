"""Bookkeeping for bootstrap rendezvous before decode has reserved KV.

The transfer backend still owns the destination-pointer handshake and abort
draining. This table only joins a completed optimistic prefill with decode's
control endpoint. It performs no I/O, including while holding its lock.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from typing import Callable

import msgspec

Endpoint = tuple[str, int]
# A snapshot of the subscribing decode receivers. Only EPD uses generations.
Subscribers = dict[Endpoint, int | None]
BootstrapNotification = tuple[Subscribers, bool] | None

logger = logging.getLogger(__name__)


class DecodeHandshake(msgspec.Struct, frozen=True):
    endpoints: tuple[Endpoint, ...]
    # From the latest readiness message to decode's destination; a wait for a
    # decode endpoint's registration is not part of it.
    seconds: float
    # time.monotonic() of the latest decode endpoint's registration of the room.
    registered_at: float


class BootstrapRoom(msgspec.Struct):
    owner: object | None = None
    endpoints: Subscribers = {}
    fan_in: int = 1
    ready: bool = False
    ready_notified: list[Endpoint] = []
    failed: bool = False
    cancelled_by_decode: bool = False
    encoder_status: int | None = None
    deferred_wakeups: tuple[Endpoint, ...] = ()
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
    next_endpoints: Subscribers = {}
    next_fan_in: int = 1
    next_registered_at: float | None = None
    next_encoder_status: int | None = None


class DeferredBootstrap:
    def __init__(
        self, timeout: float, *, notify_encoder_failure: Callable | None = None
    ):
        self.timeout = timeout
        self.rooms: dict[int, BootstrapRoom] = {}
        self.lock = threading.Lock()
        self._next_cleanup = 0.0
        self.failures = (
            _EncoderFailures(self, notify_encoder_failure)
            if notify_encoder_failure is not None
            else None
        )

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
            if self.failures is not None:
                self.failures.expire()
            self._next_cleanup = now + min(1.0, self.timeout)
        return self.rooms.setdefault(room, BootstrapRoom(expires_at=now + self.timeout))

    @staticmethod
    def _notification(
        state: BootstrapRoom, endpoints: Subscribers
    ) -> BootstrapNotification:
        if not endpoints:
            return None
        if state.failed:
            return endpoints.copy(), True
        if state.ready:
            # One readiness message per transfer and PP stage, sent before
            # that stage's Success; so none can trail the room's Success
            # and accidentally admit the next transfer using this room.
            pending = {
                e: g for e, g in endpoints.items() if e not in state.ready_notified
            }
            if pending:
                state.ready_notified.extend(pending)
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
        self,
        room: int,
        endpoint: Endpoint,
        *,
        fan_in: int = 1,
        generation: int | None = None,
    ) -> BootstrapNotification:
        with self.lock:
            state = self._room(room)
            # A replay cannot claim the next room, revive a cancelled wakeup,
            # or reset an exhausted retry budget. TV2 orders each peer separately.
            if generation is not None:
                previous = state.endpoints.get(endpoint)
                if previous is not None and generation <= previous:
                    return None
            if state.concluded:
                # Decode heard Success, so this registers the room's next
                # request; it applies once this one is released.
                # A cancelled next request will never be promoted on close().
                if state.failed:
                    return {endpoint: generation}, True
                if endpoint in state.next_endpoints:
                    if state.next_endpoints[endpoint] != generation:
                        return {endpoint: generation}, True
                    return None
                if not state.next_endpoints:
                    state.next_fan_in = fan_in
                if fan_in != state.next_fan_in or len(state.next_endpoints) >= fan_in:
                    return {endpoint: generation}, True
                state.next_endpoints[endpoint] = generation
                state.next_registered_at = time.monotonic()
                return None
            if endpoint not in state.endpoints:
                if not state.endpoints:
                    state.fan_in = fan_in
                if fan_in != state.fan_in or len(state.endpoints) >= state.fan_in:
                    # Reject another receiver without replacing the registered ones.
                    return {endpoint: generation}, True
                state.registered_at = time.monotonic()
            elif generation != state.endpoints[endpoint] and not state.failed:
                # A recycled endpoint cannot replace a live receiver.
                return {endpoint: generation}, True
            state.endpoints[endpoint] = generation
            if state.encoder_status is not None:
                self.failures.enqueue(room, endpoint)
                return None
            return self._notification(state, {endpoint: generation})

    def fail_before_sender(self, room: int, status_code: int) -> None:
        """Remember an encoder error for both existing and late subscribers."""
        with self.lock:
            state = self._room(room)
            if state.failed:
                return
            if state.concluded:
                # Success is irrevocable. The next request can fail even
                # before its decode subscription arrives.
                state.next_encoder_status = status_code
            elif state.owner is None:
                self._fail_encoder(room, state, status_code)

    def _fail_encoder(self, room: int, state: BootstrapRoom, status_code: int) -> None:
        state.failed = True
        state.encoder_status = status_code
        state.expires_at = time.monotonic() + self.timeout
        for endpoint in state.endpoints:
            self.failures.enqueue(room, endpoint)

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

    def cancel(
        self, room: int, endpoint: Endpoint, *, generation: int | None = None
    ) -> bool:
        """Cancel if the sender of ABORT owns the current or pending request."""
        with self.lock:
            # A late ABORT must not create a failed room after successful release.
            state = self.rooms.get(room)
            if state is None:
                return False
            endpoints = state.next_endpoints if state.concluded else state.endpoints
            if endpoint not in endpoints or endpoints[endpoint] != generation:
                return False
            if state.encoder_status is not None:
                self.failures.cancel(room, endpoint)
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
                if not state.next_endpoints and state.next_encoder_status is None:
                    del self.rooms[room]
                else:
                    self.rooms[room] = BootstrapRoom(
                        endpoints=state.next_endpoints,
                        fan_in=state.next_fan_in,
                        registered_at=state.next_registered_at,
                        expires_at=time.monotonic() + self.timeout,
                    )
                    if state.next_encoder_status is not None:
                        self._fail_encoder(
                            room, self.rooms[room], state.next_encoder_status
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


# All bookkeeping shares the room lock. Only the send runs outside it.
class _EncoderFailures:
    """One outstanding send per peer, with no queue of executor tasks.

    The bounded index schedules one send per turn. A full queue stops
    admitting newer rooms until its batch drains. Missed wakeups stay on
    the corresponding rooms, so cancellation and expiry also retire them.
    """

    MAX_WORKERS = 8
    MAX_ATTEMPTS = 3
    MAX_PEERS = 1024
    MAX_BACKLOG = 128

    def __init__(self, table: DeferredBootstrap, send: Callable):
        self.table = table
        self.send = send
        self.pending: OrderedDict[Endpoint, OrderedDict[int, int]] = OrderedDict()
        self.busy: set[Endpoint] = set()
        self.saturated: set[Endpoint] = set()
        self.peers_full = False
        self.pool = ThreadPoolExecutor(
            self.MAX_WORKERS, thread_name_prefix="EPDFailure"
        )
        self.closed = False

    def enqueue(self, room: int, endpoint: Endpoint) -> None:
        if self.closed:
            return
        state = self.table.rooms[room]
        if endpoint in state.deferred_wakeups:
            return
        # A replacement generation yields its old slot first. Freeze new
        # admissions on peer overflow so a busy peer cannot refill forever.
        if self._discard(room, endpoint):
            self._refill()
        if self.peers_full or not self._admit(room, endpoint):
            # Reusing an older room must not jump ahead of waiting peers.
            if not state.deferred_wakeups:
                self.table.rooms[room] = self.table.rooms.pop(room)
            state.deferred_wakeups += (endpoint,)
        self._dispatch()

    def _admit(self, room: int, peer: Endpoint) -> bool:
        queue = self.pending.get(peer)
        if queue is None:
            if len(self.pending) >= self.MAX_PEERS:
                self.peers_full = True
                return False
            queue = self.pending[peer] = OrderedDict()
        elif peer in self.saturated or len(queue) >= self.MAX_BACKLOG:
            self.saturated.add(peer)
            return False
        queue[room] = self.MAX_ATTEMPTS
        return True

    def _refill(self) -> None:
        # Restore the oldest waiting rooms first, under the same lock as
        # enqueue and cancellation. A concurrent overflow cannot be lost.
        self.peers_full = False
        for room, state in self.table.rooms.items():
            if state.deferred_wakeups:
                state.deferred_wakeups = tuple(
                    peer
                    for peer in state.deferred_wakeups
                    if not self._admit(room, peer)
                )
                if self.peers_full:
                    break

    def cancel(self, room: int, peer: Endpoint) -> None:
        state = self.table.rooms[room]
        state.deferred_wakeups = tuple(p for p in state.deferred_wakeups if p != peer)
        if self._discard(room, peer):
            self._refill()
            self._dispatch()

    def _discard(self, room: int, peer: Endpoint) -> bool:
        queue = self.pending.get(peer)
        if not queue:
            return False
        queue.pop(room, None)
        if queue:
            return False
        del self.pending[peer]
        refill = peer in self.saturated or self.peers_full
        self.saturated.discard(peer)
        return refill

    def expire(self) -> None:
        refill = False
        for endpoint, queue in list(self.pending.items()):
            for room in list(queue):
                if room not in self.table.rooms:
                    refill |= self._discard(room, endpoint)
        if refill:
            self._refill()
            self._dispatch()

    def _dispatch(self) -> None:
        while len(self.busy) < self.MAX_WORKERS:
            peer = next((p for p in self.pending if p not in self.busy), None)
            if peer is None:
                return
            self.busy.add(peer)
            self.pool.submit(self._send_one, peer)

    def _send_one(self, peer: Endpoint) -> None:
        with self.table.lock:
            queue = self.pending.get(peer)
            if not queue:
                self.busy.remove(peer)
                self._dispatch()
                return
            room, attempts = next(iter(queue.items()))
            state = self.table.rooms[room]
            generation = state.endpoints[peer]
        retry = False
        try:
            if state.expires_at > time.monotonic():
                self.send(room, peer, generation, state.encoder_status)
        except Exception:
            logger.warning(
                "Failed to notify %s about encoder failure in room %s",
                peer,
                room,
                exc_info=True,
            )
            retry = attempts > 1
        finally:
            with self.table.lock:
                queue = self.pending.get(peer)
                if (
                    queue
                    and room in queue
                    and self.table.rooms.get(room) is state
                    and state.endpoints.get(peer) == generation
                ):
                    if retry:
                        queue[room] = attempts - 1
                        queue.move_to_end(room)
                    elif self._discard(room, peer):
                        self._refill()
                self.busy.remove(peer)
                if peer in self.pending:
                    self.pending.move_to_end(peer)
                self._dispatch()

    def close(self) -> None:
        with self.table.lock:
            self.closed = True
            self.pending.clear()
            self.saturated.clear()
        self.pool.shutdown(wait=False, cancel_futures=True)
