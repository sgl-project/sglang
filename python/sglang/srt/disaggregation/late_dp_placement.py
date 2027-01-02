"""Decode DP-rank placement at prefill readiness (``--load-balance-method kv_ready``).

DP-attention decode ranks step in lockstep, so the rank with the most running
requests sets every rank's step. A rank picked at admission (by the router's
``routed_dp_rank`` or the controller) balances requests in flight, but under a
deferred allocation policy a request waits for its prefill about as long as it
then decodes, so the in-flight count predicts the running count poorly. This
module binds the rank when the KV is about to arrive instead:

1. The request is dispatched as today to a home rank, whose KVReceiver registers
   the bootstrap room with prefill (BOOTSTRAP carries the home rank's endpoint).
2. When prefill's readiness reaches the home rank, before any reservation, the
   home rank releases the request locally (no ABORT to prefill), keeps a
   tombstone for the room and hands the request back to the controller
   (``DecodePlacementReq``).
3. The controller, which kept the request since its first dispatch, sends it to
   the rank with the fewest running + placed-not-yet-running requests, marked
   ``decode_late_placed``. That rank, possibly the home rank, skips BOOTSTRAP
   (prefill binds one endpoint per room) and reserves at once, as under the
   ``early`` policy. Prefill sends the KV and the transfer statuses to the
   endpoint in the chosen rank's TransferInfo.
4. A bootstrap failure prefill reports after the hand-back still goes to the
   home endpoint; the tombstone forwards it, and the controller aborts the rid
   on the rank that now holds it.
"""

from __future__ import annotations

import collections
import logging
import threading
import time
from typing import TYPE_CHECKING, List, Optional, Sequence

import msgspec
import zmq

from sglang.srt.environ import envs
from sglang.srt.managers.io_struct import (
    AbortReq,
    DecodePlacementReq,
    TokenizedGenerateReqInput,
    encode_time_stats,
    sock_send,
)
from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils.network import get_zmq_socket

if TYPE_CHECKING:
    from sglang.srt.managers.load_snapshot import LoadSnapshot
    from sglang.srt.managers.req import Req

logger = logging.getLogger(__name__)
# Share of a rank's KV capacity kept free of placements; arbitrary, it covers running
# requests' growth and decode's per-request reservation between snapshots.
_KV_HEADROOM_FRAC = 0.02


def _unready_prealloc_reqs(load: LoadSnapshot) -> int:
    # Rooms still waiting for readiness: this broker places them later, so they are
    # not this rank's load yet. Ready ones (placed here, awaiting KV allocation) are.
    if load.disaggregation is None:
        return 0
    ready = load.queues.prealloc_ready if load.queues is not None else 0
    return max(0, load.disaggregation.decode_prealloc_queue_reqs - ready)


def _prompt_tokens(req: TokenizedGenerateReqInput) -> int:
    return len(req.input_ids) if req.input_ids is not None else 0


def _kv_free_tokens(load: LoadSnapshot) -> Optional[int]:
    # Allocated KV plus ready prealloc requests (placed here, awaiting allocation);
    # unready registrations are left out, as this broker places them later.
    if load.max_total_num_tokens <= 0:
        return None
    committed = load.num_used_tokens + load.num_prealloc_ready_tokens
    headroom = int(_KV_HEADROOM_FRAC * load.max_total_num_tokens)
    return load.max_total_num_tokens - headroom - committed


def late_placement_enabled() -> bool:
    return get_parallel().load_balance_method == "kv_ready"


def _room_ttl_s() -> float:
    # Prefill's DeferredBootstrap keeps a room this long; no failure for it comes later.
    return (
        envs.SGLANG_DISAGGREGATION_WAITING_TIMEOUT.get()
        + envs.SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT.get()
    )


def eligible_for_late_placement(req: TokenizedGenerateReqInput) -> bool:
    """Whether the DP controller may hand ``req`` to another rank; if not, it stays
    on the rank that admitted it. Multimodal features can travel in shared memory
    that the first rank to read them unlinks, so the controller could not send them
    again, and a session's history lives on one rank. The controller's book and the
    decode rank both apply this."""
    return req.mm_inputs is None and req.session_params is None


# ----------------------------------------------------------------------------
# Decode rank side
# ----------------------------------------------------------------------------


class _Tombstone(msgspec.Struct):
    rid: str
    expires_at: float
    failure_reason: Optional[str] = None


class HandedBackRooms:
    """Rooms this rank handed back, so a later bootstrap failure prefill sends to
    this rank's endpoint can be forwarded. Written by the scheduler thread, read
    by the transfer backend's status thread."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        # In expiry order: every room gets the same TTL and is appended when added.
        self._rooms: collections.OrderedDict[int, _Tombstone] = (
            collections.OrderedDict()
        )
        # Rooms whose failure is recorded and not yet taken, each once.
        self._failed: List[int] = []

    def add(self, *, room: int, rid: str) -> None:
        with self._lock:
            self._rooms.pop(room, None)
            self._rooms[room] = _Tombstone(
                rid=rid, expires_at=time.monotonic() + _room_ttl_s()
            )

    def discard(self, room: int) -> Optional[str]:
        """Forget the room; return the failure prefill reported for it, if any."""
        with self._lock:
            tombstone = self._rooms.pop(room, None)
        return None if tombstone is None else tombstone.failure_reason

    def note_failure(self, *, room: int, reason: Optional[str]) -> bool:
        """Record a failure status for an untracked room; whether it was handed back."""
        with self._lock:
            tombstone = self._rooms.get(room)
            if tombstone is None:
                return False
            if tombstone.failure_reason is None:
                tombstone.failure_reason = reason or "Prefill bootstrap failed"
                self._failed.append(room)
            return True

    def take_failures(self) -> List[tuple[int, str, str]]:
        """(room, rid, reason) of failed rooms, each once; drops expired rooms.
        Called every scheduler iteration, so it touches only failed and expired
        rooms, not every tombstone."""
        now = time.monotonic()
        out = []
        with self._lock:
            for room in self._failed:
                # Gone when the room came back to this rank after its failure.
                tombstone = self._rooms.get(room)
                if tombstone is not None and tombstone.failure_reason is not None:
                    del self._rooms[room]
                    out.append((room, tombstone.rid, tombstone.failure_reason))
            self._failed.clear()
            while self._rooms:
                room, tombstone = next(iter(self._rooms.items()))
                if tombstone.expires_at > now:
                    break
                del self._rooms[room]
        return out


class DecodeLatePlacement:
    """A decode DP rank's side: hands requests back at readiness and forwards
    the bootstrap failures of handed-back rooms to the DP controller.

    Every attention-TP rank of the group releases the request and keeps the room's
    tombstone (prefill notifies each registered replica receiver); only the group's
    attention-TP rank 0 (``is_sender``) messages the controller, once per request."""

    def __init__(self, *, address: str, dp_rank: int, is_sender: bool) -> None:
        self.dp_rank = dp_rank
        self.rooms = HandedBackRooms()
        self._socket = None
        if is_sender:
            self._context = zmq.Context(1)
            self._socket = get_zmq_socket(self._context, zmq.PUSH, address, False)

    @staticmethod
    def should_hand_back(req: Req, *, is_rebootstrap: bool, is_fake: bool) -> bool:
        # A retraction's rebootstrap stays on the rank that holds its host backup;
        # a fake-transfer request (warmup, health check) or one not eligible for
        # late placement was never handed to the controller's book.
        return (
            req.decode_late_placement_eligible
            and not req.decode_late_placed
            and not is_rebootstrap
            and not is_fake
        )

    @staticmethod
    def skips_bootstrap(req: Req, *, is_rebootstrap: bool) -> bool:
        # Prefill bound a placed request's room when it signaled readiness. A
        # rebootstrap after a retraction registers the room again, as prefill
        # recomputes it, so decode waits for readiness instead of reserving.
        return req.decode_late_placed and not is_rebootstrap

    def hand_back(self, *, rid: str, room: int, prefill_dp_rank: Optional[int]) -> None:
        self.rooms.add(room=room, rid=rid)
        if self._socket is None:
            return
        sock_send(
            self._socket,
            DecodePlacementReq(
                rid=rid,
                bootstrap_room=room,
                home_dp_rank=self.dp_rank,
                prefill_dp_rank=prefill_dp_rank,
            ),
        )

    def note_placed_here(self, room: int) -> Optional[str]:
        """The room came back to this rank: its own receiver tracks it again.
        Return a failure prefill reported for it while it was away and that was
        not forwarded yet, for that receiver to take."""
        return self.rooms.discard(room)

    def forward_failures(self) -> None:
        for room, rid, reason in self.rooms.take_failures():
            if self._socket is None:
                continue
            sock_send(
                self._socket,
                DecodePlacementReq(
                    rid=rid,
                    bootstrap_room=room,
                    home_dp_rank=self.dp_rank,
                    failure_reason=reason,
                ),
            )


def maybe_create_decode_late_placement(address: str) -> Optional[DecodeLatePlacement]:
    if not late_placement_enabled():
        return None
    parallel = get_parallel()
    return DecodeLatePlacement(
        address=address,
        dp_rank=parallel.attn_dp_rank,
        is_sender=parallel.attn_tp_rank == 0,
    )


# ----------------------------------------------------------------------------
# Controller side
# ----------------------------------------------------------------------------


class _Pending(msgspec.Struct):
    # None once placed: only the rid and the placed rank are needed after that.
    req: Optional[TokenizedGenerateReqInput]
    expires_at: float
    aborted: bool = False
    # Handed back and waiting in the hold queue for a rank below its cap.
    held: bool = False
    prefill_dp_rank: Optional[int] = None
    # A bootstrap failure that arrived while held: placed at once, then aborted.
    failure_reason: Optional[str] = None
    # The rank it was placed on, once placed; kept to route a late failure.
    placed_rank: Optional[int] = None


class PlacementAction(msgspec.Struct, frozen=True):
    """Send ``obj`` to DP rank ``rank``, in list order."""

    rank: int
    obj: object


class LatePlacementBroker:
    """The controller's book of requests awaiting or done with placement, and its
    choice of rank. Pure bookkeeping: the controller performs the sends.

    A handed-back request waits in a FIFO hold queue until some active rank is below
    its cap (its snapshot's max_running_requests; 0 = unknown, no cap) and then goes
    to the least-loaded such rank with free KV for its prompt (a rank with few but
    long requests can be full). Holding here instead of in one rank's queue binds
    the request to whichever rank frees a slot first; prefill keeps the KV meanwhile,
    as it would while the request queued on a rank."""

    def __init__(self, num_dp_ranks: int) -> None:
        self.num_dp_ranks = num_dp_ranks
        # In expiry order: every entry gets the same TTL and is appended when added.
        self._pending: collections.OrderedDict[str, _Pending] = (
            collections.OrderedDict()
        )
        # Entries not placed yet: a client abort can only miss these.
        self._unplaced: set[str] = set()
        self._held: collections.deque[str] = collections.deque()
        # Per rank: running + waiting + transfer-queue + ready prealloc requests from
        # its latest snapshot, plus this broker's placements since that snapshot.
        self._load = [0] * num_dp_ranks
        self._cap = [0] * num_dp_ranks
        # Per rank: KV tokens a placement may still take (None = capacity unknown),
        # from its latest snapshot minus this broker's placements since.
        self._kv_free: List[Optional[int]] = [None] * num_dp_ranks
        self._snapshot_ts = [0.0] * num_dp_ranks

    def remember(self, req: TokenizedGenerateReqInput) -> None:
        if (
            req.rid is None
            or req.decode_late_placed
            or not eligible_for_late_placement(req)
        ):
            return
        now = time.monotonic()
        self._prune(now)
        self._pending.pop(req.rid, None)
        self._pending[req.rid] = _Pending(req=req, expires_at=now + _room_ttl_s())
        self._unplaced.add(req.rid)

    def note_abort(self, abort: AbortReq) -> None:
        # A placed request's rank receives the broadcast abort itself.
        for rid in self._unplaced:
            if abort.matches(rid):
                self._pending[rid].aborted = True

    def update_loads(self, loads: Sequence[LoadSnapshot]) -> None:
        for load in loads:
            rank = load.dp_rank
            if (
                not 0 <= rank < self.num_dp_ranks
                or load.timestamp == self._snapshot_ts[rank]
            ):
                continue
            self._snapshot_ts[rank] = load.timestamp
            self._load[rank] = max(
                0,
                load.num_running_reqs
                + load.num_waiting_reqs
                - _unready_prealloc_reqs(load),
            )
            self._kv_free[rank] = _kv_free_tokens(load)
            self._cap[rank] = load.max_running_requests

    def choose_rank(self, active_ranks: Sequence[int]) -> int:
        return min(active_ranks, key=lambda r: (self._load[r], r))

    def _rank_with_room(
        self, active_ranks: Sequence[int], kv_tokens: int
    ) -> Optional[int]:
        """The least-loaded rank below its cap with KV room for the request; else,
        below its cap, the one with the most free KV (the request waits there for
        memory, as it would without late placement); None when all are at the cap."""
        below_cap = [
            r for r in active_ranks if self._cap[r] <= 0 or self._load[r] < self._cap[r]
        ]
        if not below_cap:
            return None
        fits = [r for r in below_cap if self._kv_fits(r, kv_tokens)]
        if not fits:
            return max(below_cap, key=lambda r: (self._kv_free[r], -r))
        return min(fits, key=lambda r: (self._load[r], r))

    def _kv_fits(self, rank: int, kv_tokens: int) -> bool:
        free = self._kv_free[rank]
        return free is None or kv_tokens <= free

    def has_held(self) -> bool:
        return bool(self._held)

    def drain(self, active_ranks: Sequence[int]) -> List[PlacementAction]:
        """Place held requests: aborted or failed ones at once (they only abort),
        the rest in FIFO order while some rank is below its cap."""
        actions: List[PlacementAction] = []
        for rid in [r for r in self._held if self._ends_at_once(r)]:
            self._held.remove(rid)
            actions += self._place(rid, self.choose_rank(active_ranks))
        while self._held:
            rank = self._rank_with_room(active_ranks, self._kv_tokens(self._held[0]))
            if rank is None:
                break
            actions += self._place(self._held.popleft(), rank)
        return actions

    def _kv_tokens(self, rid: str) -> int:
        pending = self._pending.get(rid)
        if pending is None or pending.req is None:
            return 0
        return _prompt_tokens(pending.req)

    def _ends_at_once(self, rid: str) -> bool:
        pending = self._pending.get(rid)
        return pending is None or pending.aborted or pending.failure_reason is not None

    def on_placement_msg(
        self, msg: DecodePlacementReq, active_ranks: Sequence[int]
    ) -> List[PlacementAction]:
        pending = self._pending.get(msg.rid)
        if pending is None:
            logger.warning("Late DP placement: no pending request for rid %s", msg.rid)
            return []
        if msg.failure_reason is not None:
            return self._on_failure(msg, pending)
        if pending.placed_rank is not None or pending.held:
            # A duplicate hand-back would reserve the room twice.
            logger.warning("Late DP placement: rid %s handed back twice", msg.rid)
            return []
        pending.held = True
        pending.prefill_dp_rank = msg.prefill_dp_rank
        self._held.append(msg.rid)
        return self.drain(active_ranks)

    def num_pending(self) -> int:
        return len(self._pending)

    def _prune(self, now: float) -> None:
        # A request that never reaches readiness (aborted or failed on its home
        # rank) is never handed back; its entry expires with the tombstones.
        # Expired entries lead the expiry order, so only those are visited.
        expired_held = []
        while self._pending:
            rid, pending = next(iter(self._pending.items()))
            if pending.expires_at > now:
                break
            del self._pending[rid]
            if pending.held:
                expired_held.append((rid, pending))
            else:
                self._unplaced.discard(rid)
        for rid, pending in expired_held:
            # No rank holds it any more: the next drain aborts it on one.
            pending.failure_reason = pending.failure_reason or (
                "Late DP placement: held past the bootstrap timeout"
            )
            pending.expires_at = now + _room_ttl_s()
            self._pending[rid] = pending

    def _place(self, rid: str, rank: int) -> List[PlacementAction]:
        pending = self._pending.get(rid)
        if pending is None:  # expired while held
            return []
        req = pending.req
        assert req is not None
        req.decode_late_placed = True
        req.routed_dp_rank = None
        if pending.prefill_dp_rank is not None:
            req.disagg_prefill_dp_rank = pending.prefill_dp_rank
        req.time_stats = encode_time_stats(req.time_stats)
        pending.held = False
        pending.placed_rank = rank
        self._unplaced.discard(rid)
        self._load[rank] += 1
        if self._kv_free[rank] is not None:
            self._kv_free[rank] -= _prompt_tokens(req)
        actions = [PlacementAction(rank=rank, obj=req)]
        if pending.aborted or pending.failure_reason is not None:
            # The client's abort reached every rank while the request was between
            # ranks, or prefill failed the room while it was held; the placed rank
            # aborts it, which also tells prefill.
            actions.append(
                PlacementAction(
                    rank=rank,
                    obj=AbortReq(
                        rid=rid,
                        abort_message=pending.failure_reason,
                        exact_match=True,
                    ),
                )
            )
            self._pending.pop(rid, None)
        else:
            pending.req = None
        return actions

    def _on_failure(
        self, msg: DecodePlacementReq, pending: _Pending
    ) -> List[PlacementAction]:
        if pending.held:
            # Still in the hold queue: the next drain places and aborts it.
            pending.failure_reason = msg.failure_reason
            return []
        self._pending.pop(msg.rid, None)
        self._unplaced.discard(msg.rid)
        if pending.placed_rank is None:
            # The hand-back for this rid has not arrived yet: the home rank sends
            # its hand-back before it can see a failure for the room.
            logger.warning(
                "Late DP placement: failure before hand-back for rid %s", msg.rid
            )
            return []
        logger.info(
            "Late DP placement: forwarding bootstrap failure of rid %s (%s) to DP rank %d",
            msg.rid,
            msg.failure_reason,
            pending.placed_rank,
        )
        return [
            PlacementAction(
                rank=pending.placed_rank,
                obj=AbortReq(
                    rid=msg.rid, abort_message=msg.failure_reason, exact_match=True
                ),
            )
        ]
