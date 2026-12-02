"""Decode DP-rank placement at prefill readiness (``SGLANG_DISAGG_DECODE_LATE_DP_PLACEMENT``).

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
from typing import TYPE_CHECKING, Dict, List, Optional, Sequence

import msgspec
import zmq

from sglang.srt.environ import envs
from sglang.srt.managers.io_struct import (
    AbortReq,
    DecodePlacementReq,
    PickleWrapper,
    TokenizedGenerateReqInput,
    sock_send,
    wrap_as_pickle,
)
from sglang.srt.runtime_context import get_disagg, get_parallel
from sglang.srt.utils.network import get_zmq_socket

if TYPE_CHECKING:
    from sglang.srt.managers.load_snapshot import LoadSnapshot
    from sglang.srt.managers.schedule_batch import Req

logger = logging.getLogger(__name__)

_LOAD_AWARE_METHODS = frozenset({"total_requests", "total_tokens"})


# Arbitrary; often enough to follow load changes within a screen window.
_STATS_INTERVAL_S = 60.0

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


def _quantile(sorted_values: Sequence[float], q: float) -> float:
    if not sorted_values:
        return 0.0
    return sorted_values[int(q * (len(sorted_values) - 1))]


def _room_ttl_s() -> float:
    # Prefill's DeferredBootstrap keeps a room this long; no failure for it comes later.
    return (
        envs.SGLANG_DISAGGREGATION_WAITING_TIMEOUT.get()
        + envs.SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT.get()
    )


def late_dp_placement_inactive_reason() -> Optional[str]:
    """None when the flag is set and the deployment supports it; else why not."""
    from sglang.srt.arg_groups.choices import DEFERRED_DECODE_ALLOCATION_POLICIES

    disagg = get_disagg()
    parallel = get_parallel()
    if disagg.disaggregation_mode != "decode":
        return "decode role only"
    if (
        disagg.disaggregation_decode_allocation_policy
        not in DEFERRED_DECODE_ALLOCATION_POLICIES
    ):
        return "needs --disaggregation-decode-allocation-policy just_in_time or prefill_complete"
    if disagg.disaggregation_transfer_backend != "mooncake":
        return "needs --disaggregation-transfer-backend mooncake"
    if not parallel.attn_dp_enabled or parallel.num_dp_ranks <= 1:
        return "needs DP attention with more than one DP rank"
    if parallel.pp_size != 1:
        return "needs decode pipeline parallel size 1"
    if parallel.load_balance_method.lower() not in _LOAD_AWARE_METHODS:
        # The controller reads per-rank loads only for these methods.
        return "needs --load-balance-method total_requests or total_tokens"
    return None


def late_dp_placement_enabled() -> bool:
    return (
        envs.SGLANG_DISAGG_DECODE_LATE_DP_PLACEMENT.get()
        and late_dp_placement_inactive_reason() is None
    )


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
        self._rooms: Dict[int, _Tombstone] = {}

    def add(self, *, room: int, rid: str) -> None:
        with self._lock:
            self._rooms[room] = _Tombstone(
                rid=rid, expires_at=time.monotonic() + _room_ttl_s()
            )

    def discard(self, room: int) -> None:
        with self._lock:
            self._rooms.pop(room, None)

    def note_failure(self, *, room: int, reason: Optional[str]) -> bool:
        """Record a failure status for an untracked room; whether it was handed back."""
        with self._lock:
            tombstone = self._rooms.get(room)
            if tombstone is None:
                return False
            if tombstone.failure_reason is None:
                tombstone.failure_reason = reason or "Prefill bootstrap failed"
            return True

    def take_failures(self) -> List[tuple[int, str, str]]:
        """(room, rid, reason) of failed rooms, each once; drops expired rooms."""
        now = time.monotonic()
        out = []
        with self._lock:
            for room, tombstone in list(self._rooms.items()):
                if tombstone.failure_reason is not None:
                    out.append((room, tombstone.rid, tombstone.failure_reason))
                    del self._rooms[room]
                elif tombstone.expires_at <= now:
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
        # a fake-transfer request (warmup, health check) was never handed to the
        # controller's book.
        return not req.decode_late_placed and not is_rebootstrap and not is_fake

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

    def note_placed_here(self, room: int) -> None:
        """The room came back to this rank: its own receiver tracks it again."""
        self.rooms.discard(room)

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
    if not envs.SGLANG_DISAGG_DECODE_LATE_DP_PLACEMENT.get():
        return None
    if late_dp_placement_inactive_reason() is not None:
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
    held_since: float = 0.0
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
        self._pending: Dict[str, _Pending] = {}
        self._held: collections.deque[str] = collections.deque()
        # Per rank: running + waiting + transfer-queue + ready prealloc requests from
        # its latest snapshot, plus this broker's placements since that snapshot.
        self._load = [0] * num_dp_ranks
        self._cap = [0] * num_dp_ranks
        # Per rank: KV tokens a placement may still take (None = capacity unknown),
        # from its latest snapshot minus this broker's placements since.
        self._kv_free: List[Optional[int]] = [None] * num_dp_ranks
        self._snapshot_ts = [0.0] * num_dp_ranks
        # Hold seconds of the placements since the last stats line.
        self._hold_s: List[float] = []
        # Placements since the last stats line that skipped a less-loaded rank
        # without KV room, and those for which no rank had room.
        self._kv_skipped = 0
        self._kv_unfit = 0
        self._next_stats = time.monotonic() + _STATS_INTERVAL_S

    def remember(self, req: TokenizedGenerateReqInput) -> None:
        if req.rid is None or req.decode_late_placed:
            return
        now = time.monotonic()
        self._prune(now)
        self._pending[req.rid] = _Pending(req=req, expires_at=now + _room_ttl_s())

    def note_abort(self, abort: AbortReq) -> None:
        for rid, pending in self._pending.items():
            if abort.matches(rid):
                pending.aborted = True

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
            if self._cap[rank] != load.max_running_requests:
                logger.info(
                    "Late DP placement: DP rank %d cap %d (max_running_requests)",
                    rank,
                    load.max_running_requests,
                )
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
        least_loaded = min(below_cap, key=lambda r: (self._load[r], r))
        fits = [r for r in below_cap if self._kv_fits(r, kv_tokens)]
        if not fits:
            self._kv_unfit += 1
            return max(below_cap, key=lambda r: (self._kv_free[r], -r))
        rank = min(fits, key=lambda r: (self._load[r], r))
        if rank != least_loaded:
            self._kv_skipped += 1
        return rank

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
        pending.held_since = time.monotonic()
        pending.prefill_dp_rank = msg.prefill_dp_rank
        self._held.append(msg.rid)
        return self.drain(active_ranks)

    def maybe_log_stats(self) -> None:
        # Hold time adds to prefill's measured handshake (ready -> TransferInfo).
        now = time.monotonic()
        if now < self._next_stats:
            return
        self._next_stats = now + _STATS_INTERVAL_S
        hold, self._hold_s = sorted(self._hold_s), []
        kv_skipped, kv_unfit = self._kv_skipped, self._kv_unfit
        self._kv_skipped = self._kv_unfit = 0
        if not hold and not self._held:
            return
        logger.info(
            "Late DP placement: %d placed (%d skipped a less-loaded rank without KV "
            "room, %d found no rank with room), hold s p50 %.3f p90 %.3f max %.3f; "
            "held now %d",
            len(hold),
            kv_skipped,
            kv_unfit,
            _quantile(hold, 0.5),
            _quantile(hold, 0.9),
            _quantile(hold, 1.0),
            len(self._held),
        )

    def num_pending(self) -> int:
        return len(self._pending)

    def _prune(self, now: float) -> None:
        # A request that never reaches readiness (aborted or failed on its home
        # rank) is never handed back; its entry expires with the tombstones.
        if self._pending and next(iter(self._pending.values())).expires_at <= now:
            self._pending = {
                rid: p for rid, p in self._pending.items() if p.expires_at > now
            }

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
        if req.time_stats is not None and not isinstance(req.time_stats, PickleWrapper):
            req.time_stats = wrap_as_pickle(req.time_stats)
        if pending.held:
            self._hold_s.append(time.monotonic() - pending.held_since)
        pending.held = False
        pending.placed_rank = rank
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
                    obj=AbortReq(rid=rid, abort_message=pending.failure_reason),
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
                obj=AbortReq(rid=msg.rid, abort_message=msg.failure_reason),
            )
        ]
