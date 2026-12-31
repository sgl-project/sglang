"""Bookkeeping for bootstrap rendezvous before decode has reserved KV.

The transfer backend still owns the destination-pointer handshake and abort
draining. This table only joins a completed optimistic prefill with decode's
control endpoint. It performs no I/O, including while holding its lock.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from collections import Counter
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

# Per-room prefill-done -> first-destination wait line on P (both arms of the
# late-binding experiment); off unless set, so P logs nothing new by default.
_LOG_P_KV_WAIT = os.environ.get("SGLANG_DISAGG_LATE_BINDING_P_LOG", "0") == "1"

# (endpoint, failed), or (endpoint, False, gen) for recompute readiness.
# (endpoint, False, gen, released_prefix_len): a readiness whose request freed
# its loaded hit prefix [0, released_prefix_len) on prefill.
BootstrapNotification = (
    tuple[tuple[str, int], bool]
    | tuple[tuple[str, int], bool, int]
    | tuple[tuple[str, int], bool, int, int]
    | None
)


@dataclass
class BootstrapRoom:
    owner: object | None = None
    endpoint: tuple[str, int] | None = None
    ready: bool = False
    ready_notified: bool = False
    failed: bool = False
    expires_at: float = 0.0
    # The transfer succeeded and decode has been told; the owner has not
    # released the room yet.
    concluded: bool = False
    # Decode's registration of the room's next request, which arrived while
    # this one was concluded but not released.
    next_endpoint: tuple[str, int] | None = None
    # Recompute generation; separate from a late-binding endpoint handoff.
    gen = 0
    # Late binding: decode endpoints this request was moved away from (REBIND).
    # Their late BOOTSTRAP/ABORT/metadata must not touch the room.
    stale_endpoints: set = field(default_factory=set)
    # Late binding: the generation of ``endpoint`` (0 BOOTSTRAP, +1 per handoff),
    # and destinations from a later owner whose REBIND has not arrived yet.
    bind_gen: int = 0
    parked_metadata: dict | None = None
    # time.time_ns() of prefill completion and of decode's first destination.
    ready_ns: int = 0
    metadata_ns: int = 0
    # Tokens of hit prefix this round's request freed on prefill.
    released_prefix_len: int = 0


class DeferredBootstrap:
    def __init__(self, timeout: float):
        self.timeout = timeout
        self.rooms: dict[int, BootstrapRoom] = {}
        self.lock = threading.Lock()
        self._next_cleanup = 0.0
        # Late-binding counters (rebind outcomes, stale-endpoint races) and the
        # prefill-done -> first-destination wait, all rooms and rebound rooms.
        self.counters: Counter = Counter()
        self._next_summary = time.monotonic() + 30.0
        # Parked destinations an accepted REBIND released, for the caller to
        # hand to the transfer backend (the bootstrap thread, which calls rebind).
        self.replay: list = []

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
        if state.endpoint is not None:
            if state.failed:
                return state.endpoint, True
            if state.ready and not state.ready_notified:
                # One readiness message per transfer and PP stage, sent before
                # that stage's Success; so none can trail the room's Success
                # and accidentally admit the next transfer using this room.
                state.ready_notified = True
                if state.released_prefix_len:
                    return state.endpoint, False, state.gen, state.released_prefix_len
                if state.gen:
                    return state.endpoint, False, state.gen
                return state.endpoint, False
        return None

    def open(self, room: int, owner: object) -> BootstrapRoom | None:
        with self.lock:
            state = self._room(room)
            if state.owner is not None:
                return None
            state.owner = owner
            return state

    def register(self, room: int, endpoint: tuple[str, int]) -> BootstrapNotification:
        with self.lock:
            state = self._room(room)
            if state.concluded:
                # Decode heard Success, so this registers the room's next
                # request; it applies once this one is released.
                if state.next_endpoint is None:
                    state.next_endpoint = endpoint
                return None
            if endpoint in state.stale_endpoints:
                # The handed-off rank's BOOTSTRAP arrived after the REBIND.
                self.counters["late_bootstrap_from_stale"] += 1
                logger.warning(
                    "Late binding: dropped BOOTSTRAP for room %s from stale "
                    "endpoint %s (room now bound to %s)",
                    room,
                    endpoint,
                    state.endpoint,
                )
                return None
            if state.endpoint is not None and state.endpoint != endpoint:
                # A room identifies one request, not a reusable allocation slot.
                # Reject another receiver without replacing the first endpoint.
                return endpoint, True
            state.endpoint = endpoint
            return self._notification(state)

    def complete(
        self, room: int, owner: object, released_prefix_len: int = 0
    ) -> BootstrapNotification:
        with self.lock:
            state = self.rooms.get(room)
            if state is None or state.owner is not owner or state.failed:
                return None
            state.ready = True
            state.released_prefix_len = released_prefix_len
            if state.ready_ns == 0:
                state.ready_ns = time.time_ns()
            return self._notification(state)

    def rebind(
        self,
        room: int,
        new_endpoint: tuple[str, int],
        old_endpoint: tuple[str, int],
        gen: int = 1,
        prior_endpoints: tuple = (),
    ) -> tuple[BootstrapNotification, str]:
        """Move a room's decode endpoint to generation ``gen`` of its binding,
        whose earlier generations were ``prior_endpoints`` + ``old_endpoint``.

        Returns (notification, verdict). The highest generation wins in any
        arrival order (REBINDs of one chain come from different decode ranks,
        so on different connections); an older one is ignored. A failed room
        records the generation and notifies its endpoint Failed; a newer
        generation after a destination is refused Failed (fail loud). A ready
        room is re-notified to the new endpoint.
        """
        with self.lock:
            state = self._room(room)
            if gen < state.bind_gen or (
                gen == state.bind_gen and new_endpoint == state.endpoint
            ):
                # Its endpoints are already stale here (the newer REBIND
                # carried them all).
                verdict = "rebind_superseded" if gen < state.bind_gen else "rebind_duplicate"
                notification = None
            elif (state.concluded or state.metadata_ns) and not state.failed:
                verdict, notification = "rebind_reject_bound", (new_endpoint, True)
            else:
                if state.failed:
                    verdict = "rebind_reject_failed"
                else:
                    # endpoint None: this stage has not seen the BOOTSTRAP yet.
                    verdict = "rebind_ok" if state.endpoint is not None else "rebind_ok_early"
                state.stale_endpoints.add(old_endpoint)
                state.stale_endpoints.update(prior_endpoints)
                # A rank the request comes back to is a fresh receiver: its old
                # receiver sends nothing more for the room (detach_for_handoff).
                state.stale_endpoints.discard(new_endpoint)
                state.endpoint = new_endpoint
                state.bind_gen = gen
                # The old endpoint may have had readiness; the new one has not.
                state.ready_notified = False
                notification = self._notification(state)
                if state.parked_metadata and not state.failed:
                    parked = state.parked_metadata.pop(new_endpoint, None)
                    if parked is not None:
                        self.replay.append(parked)
            self.counters[verdict] += 1
        if verdict.startswith("rebind_reject"):
            logger.error(
                "Late binding: %s room=%s new=%s old=%s gen=%s",
                verdict,
                room,
                new_endpoint,
                old_endpoint,
                gen,
            )
        return notification, verdict

    def note_metadata(
        self, room: int, endpoint: tuple[str, int], frames: list | None = None
    ) -> bool:
        """Record decode's first destination for a room (the hard binding).
        Returns False for a destination from an endpoint that is not the
        room's current one: it is from a later owner (a detached receiver
        sends none) whose REBIND came on another connection and is not here
        yet. Its frames are parked until that REBIND (``replay``); the caller
        keeps them from the transfer backend until then."""
        line = None
        with self.lock:
            state = self.rooms.get(room)
            if state is None:
                return True
            if (
                state.endpoint is not None
                and endpoint != state.endpoint
                and not state.concluded
            ):
                self.counters["metadata_parked"] += 1
                if state.parked_metadata is None:
                    state.parked_metadata = {}
                state.parked_metadata[endpoint] = frames
                return False
            if state.metadata_ns:
                return True
            state.metadata_ns = time.time_ns()
            if state.ready_ns:
                wait_ms = (state.metadata_ns - state.ready_ns) / 1e6
                rebound = int(bool(state.stale_endpoints))
                self.counters["wait_n"] += 1
                self.counters["wait_us_sum"] += int(wait_ms * 1000)
                if rebound:
                    self.counters["wait_rebound_n"] += 1
                    self.counters["wait_rebound_us_sum"] += int(wait_ms * 1000)
                line = (state.ready_ns, state.metadata_ns, wait_ms, rebound)
        if line is not None and _LOG_P_KV_WAIT:
            logger.info(
                "LATEBIND_P_KV_WAIT room=%d prefill_done_ns=%d send_metadata_ns=%d "
                "wait_ms=%.3f rebound=%d",
                room,
                *line,
            )
        self.maybe_log_summary()
        return True

    def maybe_log_summary(self, force: bool = False) -> None:
        now = time.monotonic()
        if not (_LOG_P_KV_WAIT or force) or (not force and now < self._next_summary):
            return
        self._next_summary = now + 30.0
        with self.lock:
            counters = dict(self.counters)
        logger.info("LATEBIND_P_SUMMARY %s", counters)

    def conclude(self, room: int) -> bool:
        """Commit the room's transfer success before decode is told. False when
        a failure or cancellation won, which then owns decode's notification."""
        with self.lock:
            state = self.rooms.get(room)
            if state is None or state.owner is None or state.failed:
                return False
            state.concluded = True
            # Stale marks belong to this request's registration; the room's
            # next request may legitimately register from the old endpoint.
            state.stale_endpoints.clear()
            return True

    def rebind_for_recompute(
        self, room: int, owner: object, gen: int
    ) -> tuple[bool, tuple[str, int] | None]:
        """Take the room's readiness back for a recompute of the same request
        (gen: the how-many-th time): the next ``complete`` notifies decode
        again, with gen. Returns whether the room took it, and decode's
        endpoint if it registered (to tell it the room is not ready). A failed
        room refuses. A concluded one (this stage sent KV that another stage's
        void made useless; decode holds no Success for the room) is reopened."""
        with self.lock:
            state = self.rooms.get(room)
            if state is None or state.owner is not owner or state.failed:
                return False, None
            state.concluded = False
            state.ready = False
            state.ready_notified = False
            state.gen = gen
            return True, state.endpoint

    def cancelled(self, room: int) -> bool:
        """Whether decode aborted the room or it failed."""
        with self.lock:
            state = self.rooms.get(room)
            return state is not None and state.failed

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
            return self._notification(state)

    def cancel(self, room: int, endpoint: tuple[str, int] | None = None) -> bool:
        """Record decode's ABORT; on a concluded room it cancels the room's
        next request, the only one decode can still abort.

        Returns False, without cancelling, for an ABORT from an endpoint the
        room was rebound away from: that rank no longer owns the request.
        """
        with self.lock:
            state = self._room(room)
            if endpoint is not None and endpoint in state.stale_endpoints:
                self.counters["abort_from_stale"] += 1
                logger.error(
                    "Late binding: ignored ABORT for room %s from stale endpoint %s",
                    room,
                    endpoint,
                )
                return False
            state.failed = True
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
                if state.next_endpoint is None:
                    del self.rooms[room]
                else:
                    self.rooms[room] = BootstrapRoom(
                        endpoint=state.next_endpoint,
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
