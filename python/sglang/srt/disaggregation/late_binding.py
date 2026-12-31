"""Late binding of the decode DP rank (prototype, --disaggregation-decode-late-binding).

Under the prefill_complete allocation policy a request reaches a decode DP rank at
arrival but allocates KV only after prefill reports readiness. At that moment,
before any allocation, the rank may hand the request to a less committed DP rank
of the same decode server; the target re-binds the prefill room with REBIND.

Decision input: each rank's committed count, KV usage and last handoff target,
carried as three extra columns on the existing per-step MLP-sync gather, so every
rank decides from the same snapshot without a new collective.
Channel: a direct ZMQ PUSH/PULL between the decode schedulers (attn-TP rank 0 of
each DP group), addresses exchanged once at startup over the TP CPU group.

Room binding (--disaggregation-decode-late-binding-room): the row also carries the
rank's admission room net of its ready queue, the admission need of its first ready
request that did not fit, the need of its unacked handoff and its free request
slots. A failed fit check hands that request to the rank the deterministic
matching (choose_room_assignment) names, if any; a count-rule move needs room there
after the matching's assignments.
"""

from __future__ import annotations

import itertools
import logging
import pickle
import time
from collections import Counter, OrderedDict, deque
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Sequence, Tuple

import zmq

if TYPE_CHECKING:
    from sglang.srt.disaggregation.decode import DecodePreallocQueue, DecodeRequest

logger = logging.getLogger(__name__)

# Gathered row: (committed, kv_usage_permille, handoff_target_since_last_sync).
NUM_LOAD_COLUMNS = 3
# Fallback row for an inactive / missing DP slot: never a target, never a source.
INACTIVE_LOAD_ROW = (1 << 40, 1000, -1)
# Room binding row: + (room, head_need, sent_need, free_slots), all net of the
# rank's ready queue; an inactive slot has no room, no slot and no head. With room
# binding, (handoff_target, sent_need) describe the rank's one unacked handoff.
NUM_ROOM_COLUMNS = 7
INACTIVE_ROOM_ROW = INACTIVE_LOAD_ROW + (0, 0, 0, 0)
SUMMARY_INTERVAL_S = 30.0
# Bounded send queue per peer: a full queue fails the send (non-blocking).
HANDOFF_SNDHWM = 64
# Bounded fences / records on the target, and per-peer ACK/CANCEL outbox.
MAX_FENCED_IDS = 4096
MAX_OUTBOX = 4096
# A CANCEL is retried this many ack timeouts before it is dropped (fail-loud).
CANCEL_LIFETIME_FACTOR = 10
# Source polls (one per scheduler pass, in step on all ranks via the MLP-sync gather) a
# live target needs to ack: it ingests by the 2nd pass after the send and the source reads
# the ack on the 3rd; +1 for ZMQ delivery. Every wall-clock expiry here also waits these.
ACK_PASSES = 4
# Bounded startup wait for the pre-connected D->D sockets' handshakes.
PRECONNECT_WAIT_S = 5.0
_CONNECTED_EVENT = getattr(zmq, "EVENT_HANDSHAKE_SUCCEEDED", zmq.EVENT_CONNECTED)
# Always printed in LATEBIND_D_SUMMARY, zero included.
ALWAYS_REPORTED = (
    "handoff_out",
    "handoff_acked",
    "handoff_in",
    "handoff_send_fail",
    "peer_not_connected_skip",
    "ack_retry",
    "ack_send_fail",
    "cancel_retry",
    "handoff_timeout_abort",
    "late_handoff_dropped",
    "cancel_after_enqueue",
    "cancel_send_fail",
    "ack_unknown",
    "handoff_refused",
    "double_handoff",
    "abort_in_transit",
    "eligible",
    "eligible_with_session_id",
    "decide_target",
    "decide_no_target",
    "inelig_rebootstrap",
    "inelig_fake",
    "inelig_no_recv_req",
    "inelig_session_state",
    "inelig_no_receiver",
    "inelig_aborted",
    "inelig_cannot_detach",
)
# Added to ALWAYS_REPORTED with room binding on.
ROOM_REPORTED = (
    "room_rebind",
    "room_head_move",
    "room_no_target",
    "room_count_veto",
    "room_second_hop",
)


def inactive_row(width: int) -> tuple:
    """The row an inactive / missing DP slot decodes as, for a row this wide."""
    return INACTIVE_ROOM_ROW[:width]


def _net_room(rows: Sequence[Sequence[int]], active: Sequence[int]):
    """Room and free slots per active rank, less the handoffs announced to it in
    the snapshot (sent, not yet in the target's own columns)."""
    room = {r: int(rows[r][3]) for r in active}
    slots = {r: int(rows[r][6]) for r in active}
    for row in rows:
        target = int(row[2])
        if target in room:
            room[target] -= int(row[5])
            slots[target] -= 1
    return room, slots


def _active(rows: Sequence[Sequence[int]]) -> List[int]:
    return [r for r in range(len(rows)) if int(rows[r][0]) < INACTIVE_LOAD_ROW[0]]


def room_matching(rows: Sequence[Sequence[int]]):
    """The room matching of one snapshot: ({source: target or None}, room left,
    slots left), the last two per active rank after the assignments.

    rows[r] = (committed, kv_permille, handoff_target, room, head_need,
    sent_need, free_slots) from the same gather on every rank, so every rank
    computes the same matching. Sources: ranks with head_need > 0 and no unacked
    handoff, by need desc, then rank id. Each takes the other active rank with
    the most net room (tie: lowest id) where room >= need and a slot is free;
    the assignment lowers that rank's room by the need and its slots by one, so
    two sources never get the same room.
    """
    active = _active(rows)
    room, slots = _net_room(rows, active)
    sources = sorted(
        (r for r in active if int(rows[r][4]) > 0 and int(rows[r][2]) < 0),
        key=lambda r: (-int(rows[r][4]), r),
    )
    assigned: Dict[int, Optional[int]] = {}
    for source in sources:
        need = int(rows[source][4])
        fits = [t for t in active if t != source and room[t] >= need and slots[t] >= 1]
        target = min(fits, key=lambda t: (-room[t], t)) if fits else None
        assigned[source] = target
        if target is not None:
            room[target] -= need
            slots[target] -= 1
    return assigned, room, slots


def choose_room_assignment(
    rows: Sequence[Sequence[int]], self_rank: int
) -> Optional[int]:
    """Return the DP rank this rank's head (its first ready request that did not
    fit) should go to in room_matching(rows), or None."""
    if not (0 <= self_rank < len(rows)):
        return None
    return room_matching(rows)[0].get(self_rank)


def choose_handoff_target(
    rows: Sequence[Sequence[int]], self_rank: int, threshold: int
) -> Optional[int]:
    """Return the DP rank this rank should hand one ready request to, or None.

    rows[r] = (committed, kv_permille, handoff_target) from the same gather on
    every rank. A handoff announced in the snapshot counts +1 on its target.
    Rule ("late_count"): this rank is a source if committed >= min(committed)
    + threshold; the most committed source gets the minimum-count rank (tie:
    lowest rank id). Further sources (by count desc, then rank id) take the
    next-lowest ranks in order, so concurrent sources never pick the same
    target from one snapshot; a pair is used only if it still differs by
    >= threshold. KV usage (column 1) is logged, not used.
    """
    if threshold < 1 or not (0 <= self_rank < len(rows)):
        return None
    committed = [int(row[0]) for row in rows]
    for row in rows:
        if 0 <= int(row[2]) < len(rows):
            committed[int(row[2])] += 1
    active = [r for r in range(len(rows)) if int(rows[r][0]) < INACTIVE_LOAD_ROW[0]]
    if self_rank not in active or len(active) < 2:
        return None
    floor = min(committed[r] for r in active)
    sources = sorted(
        (r for r in active if committed[r] >= floor + threshold),
        key=lambda r: (-committed[r], r),
    )
    if self_rank not in sources:
        return None
    targets = sorted(active, key=lambda r: (committed[r], r))
    i = sources.index(self_rank)
    if i >= len(targets):
        return None
    target = targets[i]
    if target == self_rank or committed[self_rank] < committed[target] + threshold:
        return None
    return target


@dataclass
class LateBindingHandoff:
    """Source -> target: the original tokenized request plus the old endpoint."""

    recv_req: Any  # TokenizedGenerateReqInput as received by the source
    room: int
    old_endpoint: Tuple[str, int]
    source_dp_rank: int
    target_dp_rank: int
    sent_at: float  # time.time() on the source, just before the send
    handoff_id: str
    # Room binding: sent by a room move (a request moves by room at most once).
    room_move: bool = False
    # Generation of the target's binding of the room (the source's + 1), and the
    # endpoints of the generations before the source's, oldest first.
    bind_gen: int = 1
    prior_endpoints: Tuple[Tuple[str, int], ...] = ()


@dataclass
class LateBindingAck:
    """Target -> source: the handoff was enqueued (ok) or refused."""

    rid: str
    room: int
    handoff_id: str
    ok: bool
    reason: str = ""


@dataclass
class LateBindingCancel:
    """Source -> target after an ack timeout: fence or abort this handoff."""

    rid: str
    room: int
    handoff_id: str
    target_dp_rank: int
    source_dp_rank: int = -1


class DecodeLateBinding:
    """Per decode scheduler state for late binding (one per DP-rank process).

    Ownership rule: the source owns a handed-off request until the target's ack
    arrives. If no ack arrives within ack_timeout and ACK_PASSES of the source's
    own scheduler passes (a live target steps with it), the source terminally fails
    the request (client error, ABORT to P from the old endpoint) and sends
    CANCEL. The target drops a handoff whose id was cancelled; a CANCEL for an
    id it already enqueued aborts its copy. Either way one terminal owner.
    """

    def __init__(
        self,
        *,
        dp_rank: int,
        num_dp_ranks: int,
        threshold: int,
        is_sender: bool,
        local_ip: str,
        kv_manager=None,
        context: Optional[zmq.Context] = None,
        ack_timeout: float = 10.0,
        room: bool = False,
    ):
        self.dp_rank = dp_rank
        self.num_dp_ranks = num_dp_ranks
        self.threshold = threshold
        self.ack_timeout = ack_timeout
        # --disaggregation-decode-late-binding-room: the wider row and room moves.
        self.room = room
        self.is_sender = is_sender
        self.stats: Counter = Counter()
        self.rows: Optional[List[Tuple[int, int, int]]] = None
        self._rows_version = 0
        self._decided_version = -1
        # room_matching of the snapshot _plan_version (room binding).
        self._plan_version = -1
        self._plan = None
        # Target of the handoff made since the last gather (-1 none), and its
        # admission need (room binding; with it on, both last until its ack or
        # timeout is processed).
        self.sent_to = -1
        self.sent_need = 0
        self._ids = itertools.count()
        # Polls so far: this rank's scheduler passes.
        self.passes = 0
        # handoff_id -> (handoff, monotonic sent, owner context, passes at send).
        self.pending_acks: Dict[str, Tuple[LateBindingHandoff, float, Any, int]] = {}
        # Per-peer FIFO of (deadline, pass deadline, kind, handoff_id, bytes): ACKs
        # and CANCELs not yet accepted by the socket, retried non-blockingly every poll.
        self.outbox: Dict[int, deque] = {}
        # Peers whose PUSH socket finished the ZMTP handshake (socket monitor).
        self.connected: set = set()
        self._monitors: Dict[int, zmq.Socket] = {}
        # Received handoffs not yet carried by a scheduler receive pass.
        self.arrivals: List[LateBindingHandoff] = []
        # rid -> handoff, consumed by _create_receiver_and_enqueue on the target.
        self.incoming: Dict[str, LateBindingHandoff] = {}
        # Target fences: cancelled ids, and ids enqueued here (-> rid).
        self.cancelled: "OrderedDict[str, float]" = OrderedDict()
        self.enqueued: "OrderedDict[str, str]" = OrderedDict()
        # Source: rids this rank failed by an ack timeout; one handed back is refused.
        self.timed_out: "OrderedDict[str, float]" = OrderedDict()
        # (AbortReq, time.time(), passes) recently seen, for requests aborted in transit.
        self.recent_aborts: List[Tuple[Any, float, int]] = []
        # Source: terminal failure of a timed-out handoff (handoff, owner ctx), or
        # of a refused one (handoff, owner ctx, reason).
        self.on_timeout: Optional[Callable[..., None]] = None
        # Target: abort an enqueued copy whose handoff was cancelled (rid).
        self.on_cancel_enqueued: Optional[Callable[[str], None]] = None
        self._next_summary = time.monotonic() + SUMMARY_INTERVAL_S
        self.peers: List[Optional[str]] = []
        self._push: Dict[int, zmq.Socket] = {}
        self._ctx = context
        self.pull = None
        self.address = None
        if is_sender:
            from sglang.srt.utils.network import get_zmq_socket_on_host

            self._ctx = context or zmq.Context()
            port, self.pull = get_zmq_socket_on_host(
                self._ctx, zmq.PULL, host=local_ip, restrict_peers=True
            )
            self.address = f"tcp://{local_ip}:{port}"
        if kv_manager is not None:
            kv_manager.late_binding_stats = self.stats
            kv_manager.late_binding_handed_off = {}
        self.kv_manager = kv_manager

    # -- startup -------------------------------------------------------------
    def exchange_addresses(self, group, ranks_per_dp: int) -> None:
        """Collective over the TP CPU group (all ranks of the decode server)."""
        import torch.distributed as dist

        gathered: List[Optional[str]] = [None] * dist.get_world_size(group)
        dist.all_gather_object(gathered, self.address, group=group)
        # Group rank g belongs to DP rank g // ranks_per_dp; take its first rank.
        self.peers = [gathered[r * ranks_per_dp] for r in range(self.num_dp_ranks)]
        if any(peer is None for peer in self.peers):
            raise RuntimeError(f"Late binding: missing handoff address {self.peers}")

    # -- MLP-sync columns ----------------------------------------------------
    def local_row(
        self, committed: int, kv_usage: float, room: Optional[Tuple[int, int, int]] = None
    ) -> Tuple[int, ...]:
        row = (int(committed), int(round(kv_usage * 1000)), int(self.sent_to))
        if not self.room:
            return row
        room_left, head_need, free_slots = room
        return row + (int(room_left), int(head_need), int(self.sent_need), int(free_slots))

    def on_rows(self, rows: List[List[int]]) -> None:
        self.rows = [tuple(int(v) for v in row) for row in rows]
        self._rows_version += 1
        if not self.room:
            self.sent_to = -1

    # -- decision ------------------------------------------------------------
    def decide(
        self, decode_req: "DecodeRequest", need: Optional[int] = None
    ) -> Optional[int]:
        """Called when a prealloc request first becomes ready, before allocation.
        With room binding, ``need`` is its admission need: the count rule never
        moves it to a rank whose net room or slots cannot take it."""
        if decode_req.late_binding_hops > 0:
            return None  # cap: one handoff per request
        if self.rows is None or self._decided_version == self._rows_version:
            return None  # at most one handoff attempt per gathered snapshot
        if len(self.rows) != self.num_dp_ranks:
            return None
        if self.room and self.pending_acks:
            return None  # the row announces one handoff: one unacked at a time
        target = choose_handoff_target(self.rows, self.dp_rank, self.threshold)
        if target is not None and need is not None and not self.room_fits(target, need):
            self.stats["room_count_veto"] += 1
            return None
        if target is not None:
            self._decided_version = self._rows_version
        return target

    def _room_plan(self):
        if self._plan_version != self._rows_version:
            self._plan = room_matching(self.rows)
            self._plan_version = self._rows_version
        return self._plan

    def room_fits(self, target: int, need: int) -> bool:
        """Room and a slot on ``target`` after the snapshot's room matching, so a
        count move never lands in room the matching gave a blocked head."""
        _, room, slots = self._room_plan()
        return room[target] >= need and slots[target] >= 1

    def decide_room(self, need: int) -> Optional[int]:
        """Called at a failed fit check of a ready request: the rank the room
        matching assigns this rank's published head, if this request is covered
        by it (need <= the published head need). One handoff per snapshot,
        shared with the count rule; the one-room-move cap is the caller's."""
        if self.rows is None or self._decided_version == self._rows_version:
            return None
        if len(self.rows) != self.num_dp_ranks or self.pending_acks:
            return None
        if not 0 < need <= self.rows[self.dp_rank][4]:
            return None  # not (yet) this rank's published head
        assigned = self._room_plan()[0]
        if self.dp_rank not in assigned:
            return None
        target = assigned[self.dp_rank]
        if target is None:
            self.stats["room_no_target"] += 1
            return None
        self._decided_version = self._rows_version
        return target

    def room_head_reachable(self, need: int) -> bool:
        """Whether a head of ``need`` published now would be matched to a peer
        this rank can send to (or to none): the matching of the last snapshot
        with this head added. A head whose target is unconnected is not
        published, so it reserves no room it cannot use."""
        if self.rows is None or len(self.rows) != self.num_dp_ranks:
            return True
        rows = list(self.rows)
        rows[self.dp_rank] = rows[self.dp_rank][:4] + (need,) + rows[self.dp_rank][5:]
        target = room_matching(rows)[0].get(self.dp_rank)
        return target is None or target in self.connected

    def new_handoff_id(self, room: int) -> str:
        return f"{self.dp_rank}-{next(self._ids)}-{room}"

    # -- transport -----------------------------------------------------------
    def _socket_to(self, dp_rank: int) -> zmq.Socket:
        sock = self._push.get(dp_rank)
        if sock is None:
            sock = self._ctx.socket(zmq.PUSH)
            sock.setsockopt(zmq.LINGER, 0)
            sock.setsockopt(zmq.SNDHWM, HANDOFF_SNDHWM)
            # Queue only to a connected peer: no peer -> EAGAIN, not a hidden backlog.
            sock.setsockopt(zmq.IMMEDIATE, 1)
            self._monitors[dp_rank] = sock.get_monitor_socket(
                _CONNECTED_EVENT | zmq.EVENT_DISCONNECTED
            )
            sock.connect(self.peers[dp_rank])
            self._push[dp_rank] = sock
        return sock

    def _poll_monitors(self) -> None:
        from zmq.utils.monitor import recv_monitor_message

        for dp_rank, monitor in self._monitors.items():
            while True:
                try:
                    event = recv_monitor_message(monitor, zmq.NOBLOCK)
                except zmq.Again:
                    break
                if event["event"] == _CONNECTED_EVENT:
                    self.connected.add(dp_rank)
                elif event["event"] == zmq.EVENT_DISCONNECTED:
                    self.connected.discard(dp_rank)

    def connect_peers(self, wait_s: float = PRECONNECT_WAIT_S) -> None:
        """Startup: open every D->D PUSH socket and wait (bounded) for the
        handshakes, so first handoffs/ACKs do not race the connection."""
        others = [r for r in range(len(self.peers)) if r != self.dp_rank]
        for r in others:
            self._socket_to(r)
        deadline = time.monotonic() + wait_s
        while time.monotonic() < deadline:
            self._poll_monitors()
            if all(r in self.connected for r in others):
                break
            time.sleep(0.01)
        missing = [r for r in others if r not in self.connected]
        if missing:
            logger.warning("Late binding: DP%d not yet connected to %s", self.dp_rank, missing)

    def _send_bytes(self, dp_rank: int, data: bytes) -> bool:
        """Never blocks: a full queue, an unconnected peer or any socket error
        returns False."""
        try:
            self._socket_to(dp_rank).send(data, zmq.NOBLOCK)
            return True
        except zmq.ZMQError:
            return False

    def _try_send(self, dp_rank: int, obj) -> bool:
        return self._send_bytes(
            dp_rank, pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
        )

    def send_handoff(
        self, handoff: LateBindingHandoff, owner: Any = None, need: int = 0
    ) -> bool:
        """True only if the payload is queued; the caller detaches only then.
        Not retried: on failure the request simply stays on this rank."""
        self._poll_monitors()
        if handoff.target_dp_rank not in self.connected:
            self.stats["peer_not_connected_skip"] += 1
            return False
        if self.room and self.outbox.get(handoff.target_dp_rank):
            # Never ahead of an ACK/CANCEL still queued to that peer: a request
            # handed back to that peer arrives after the peer's ACK for it.
            self.stats["handoff_send_fail"] += 1
            return False
        if not self._try_send(handoff.target_dp_rank, handoff):
            self.stats["handoff_send_fail"] += 1
            return False
        self.sent_to = handoff.target_dp_rank
        self.sent_need = need
        self.stats["handoff_out"] += 1
        self.pending_acks[handoff.handoff_id] = (
            handoff,
            time.monotonic(),
            owner,
            self.passes,
        )
        return True

    def _enqueue_out(self, dp_rank: int, kind: str, handoff_id: str, obj, lifetime: float) -> None:
        box = self.outbox.setdefault(dp_rank, deque())
        if len(box) >= MAX_OUTBOX:
            _, _, old_kind, old_id, _ = box.popleft()
            self.stats[f"{old_kind}_send_fail"] += 1
            logger.error("Late binding: outbox to DP%d full, dropped %s %s", dp_rank, old_kind, old_id)
        data = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
        box.append(
            (time.monotonic() + lifetime, self.passes + ACK_PASSES, kind, handoff_id, data)
        )
        self.flush_outbox()

    def flush_outbox(self, now: Optional[float] = None) -> None:
        """Retry queued ACKs/CANCELs in order, without blocking; drop expired
        ones (past their deadline and ACK_PASSES polls) loudly. Called on every
        poll (every scheduler loop)."""
        now = time.monotonic() if now is None else now
        for dp_rank, box in self.outbox.items():
            while box:
                deadline, pass_deadline, kind, handoff_id, data = box[0]
                if now > deadline and self.passes >= pass_deadline:
                    box.popleft()
                    self.stats[f"{kind}_send_fail"] += 1
                    logger.error(
                        "Late binding: %s for handoff %s to DP%d never delivered",
                        kind,
                        handoff_id,
                        dp_rank,
                    )
                    continue
                if not self._send_bytes(dp_rank, data):
                    self.stats[f"{kind}_retry"] += 1
                    break
                box.popleft()

    def _drop_queued_ack(self, handoff_id: str, dp_rank: int) -> None:
        box = self.outbox.get(dp_rank)
        if box:
            self.outbox[dp_rank] = deque(
                e for e in box if not (e[2] == "ack" and e[3] == handoff_id)
            )

    def send_ack(self, handoff: LateBindingHandoff, ok: bool, reason: str = "") -> None:
        """Queued and retried until delivered or the source's ack timeout
        (deadline and passes) passed, after which the source has decided and
        ignores it."""
        ack = LateBindingAck(
            handoff.recv_req.rid, handoff.room, handoff.handoff_id, ok, reason
        )
        self._enqueue_out(
            handoff.source_dp_rank, "ack", handoff.handoff_id, ack, self.ack_timeout
        )

    def poll(self) -> List[LateBindingHandoff]:
        """Drain the PULL socket: returns handoffs to ingest; consumes acks and
        cancels; retries the outbox; enforces ack timeouts. Never blocks."""
        self.passes += 1
        arrivals: List[LateBindingHandoff] = []
        if self.pull is not None:
            while True:
                try:
                    data = self.pull.recv(zmq.NOBLOCK)
                except zmq.Again:
                    break
                msg = pickle.loads(data)
                if isinstance(msg, LateBindingAck):
                    self._on_ack(msg)
                elif isinstance(msg, LateBindingCancel):
                    self.on_cancel(msg)
                elif self.is_fenced(msg):
                    pass
                else:
                    arrivals.append(msg)
        self._poll_monitors()
        self.flush_outbox()
        self.check_timeouts()
        return arrivals

    def _settled(self) -> None:
        """Room binding: the announced handoff was acked, refused or timed out.
        The target enqueued it, and counted it in its live columns, before it
        sent the ACK, so a gather that misses it here already has it there."""
        if self.room:
            self.sent_to, self.sent_need = -1, 0

    def _on_ack(self, ack: LateBindingAck) -> None:
        entry = self.pending_acks.pop(ack.handoff_id, None)
        if entry is None:
            # Arrived after the timeout: the CANCEL already fences/aborts it.
            self.stats["ack_unknown"] += 1
            logger.error(
                "Late binding: ack for unknown/expired handoff %s rid=%s",
                ack.handoff_id,
                ack.rid,
            )
            return
        self._settled()
        if ack.ok:
            self.stats["handoff_acked"] += 1
            self.stats["handoff_ack_us_sum"] += int(
                (time.monotonic() - entry[1]) * 1e6
            )
        else:
            self.stats["handoff_refused"] += 1
            logger.error(
                "Late binding: target refused rid=%s room=%s: %s",
                ack.rid,
                ack.room,
                ack.reason,
            )
            # The target holds no copy and sent no REBIND: the timeout's terminal
            # path (client error, ABORT from the old endpoint, which P accepts).
            if self.on_timeout is not None:
                self.on_timeout(entry[0], entry[2], f"refused: {ack.reason}")

    def check_timeouts(self, now: Optional[float] = None) -> None:
        now = time.monotonic() if now is None else now
        for handoff_id, (handoff, sent, owner, sent_pass) in list(self.pending_acks.items()):
            # Wall deadline alone fires within one slow pass (first-time kernels),
            # before a live target had the passes it needs to ack.
            if now - sent <= self.ack_timeout or self.passes - sent_pass < ACK_PASSES:
                continue
            del self.pending_acks[handoff_id]
            self._settled()
            self._remember(self.timed_out, handoff.recv_req.rid, now)
            self.stats["handoff_timeout_abort"] += 1
            logger.warning(
                "LATEBIND_HANDOFF_TIMEOUT_ABORT rid=%s room=%s handoff_id=%s "
                "source=%d target=%d waited_ms=%.1f passes=%d",
                handoff.recv_req.rid,
                handoff.room,
                handoff_id,
                handoff.source_dp_rank,
                handoff.target_dp_rank,
                (now - sent) * 1000,
                self.passes - sent_pass,
            )
            # The timeout is final for this handoff: a later ACK is ignored
            # (_on_ack), and the CANCEL fences or aborts the target's copy.
            self._enqueue_out(
                handoff.target_dp_rank,
                "cancel",
                handoff_id,
                LateBindingCancel(
                    handoff.recv_req.rid,
                    handoff.room,
                    handoff_id,
                    handoff.target_dp_rank,
                    handoff.source_dp_rank,
                ),
                CANCEL_LIFETIME_FACTOR * self.ack_timeout,
            )
            if self.on_timeout is not None:
                self.on_timeout(handoff, owner)
        if self.kv_manager is not None:
            handed = self.kv_manager.late_binding_handed_off
            for room, at in list(handed.items()):
                if now - at > 10 * self.ack_timeout:
                    del handed[room]

    # -- target fences -------------------------------------------------------
    def _remember(self, table: "OrderedDict", key: str, value) -> None:
        table[key] = value
        while len(table) > MAX_FENCED_IDS:
            table.popitem(last=False)

    def is_fenced(self, handoff: LateBindingHandoff) -> bool:
        if handoff.handoff_id in self.cancelled:
            self.stats["late_handoff_dropped"] += 1
            logger.error(
                "Late binding: dropped handoff %s rid=%s that arrived after its CANCEL",
                handoff.handoff_id,
                handoff.recv_req.rid,
            )
            return True
        return False

    def note_enqueued(self, handoff: LateBindingHandoff) -> None:
        self._remember(self.enqueued, handoff.handoff_id, handoff.recv_req.rid)

    def on_cancel(self, cancel: LateBindingCancel) -> None:
        rid = self.enqueued.pop(cancel.handoff_id, None)
        if rid is None:
            # Not enqueued (yet): fence it; buffered arrivals are dropped too.
            self._remember(self.cancelled, cancel.handoff_id, time.monotonic())
            before = len(self.arrivals)
            self.arrivals = [a for a in self.arrivals if not self.is_fenced(a)]
            if before == len(self.arrivals):
                self.stats["cancel_fenced"] += 1
            return
        # Ack was lost or late: the source already failed the request, so the
        # copy here must stop too (exactly one terminal state). An ACK still
        # queued here is now moot; drop it.
        self.stats["cancel_after_enqueue"] += 1
        self._drop_queued_ack(cancel.handoff_id, cancel.source_dp_rank)
        logger.error(
            "Late binding: CANCEL after enqueue, aborting copy rid=%s handoff %s",
            rid,
            cancel.handoff_id,
        )
        if self.on_cancel_enqueued is not None:
            self.on_cancel_enqueued(rid)

    def admit(
        self,
        handoff: LateBindingHandoff,
        *,
        rid_present: Callable[[str], bool],
        enqueue: Callable[[Any], None],
        abort: Callable[[Any], None],
    ) -> bool:
        """Target: enqueue a received handoff, ack it, replay a transit abort."""
        if self.is_fenced(handoff):
            return False
        rid = handoff.recv_req.rid
        self.stats["handoff_in"] += 1
        if rid in self.timed_out:
            # This rank already failed the request (its CANCEL can trail a hop
            # back); the refusal makes the sender fail and ABORT its copy.
            self.stats["handoff_in_timed_out"] += 1
            logger.error("Late binding: handoff rid=%s was failed here by a timeout", rid)
            self.send_ack(handoff, False, "failed here by an ack timeout")
            return False
        if rid_present(rid):
            self.stats["double_handoff"] += 1
            logger.error("Late binding: double handoff, rid=%s already here", rid)
            self.send_ack(handoff, False, "duplicate rid on target")
            return False
        self.incoming[rid] = handoff
        enqueue(handoff.recv_req)
        if self.incoming.pop(rid, None) is not None:
            self.stats["handoff_in_not_enqueued"] += 1
            logger.error("Late binding: handoff rid=%s was not enqueued", rid)
            self.send_ack(handoff, False, "not enqueued")
            return False
        self.note_enqueued(handoff)
        self.send_ack(handoff, True)
        abort_req = self.aborted_in_transit(handoff)
        if abort_req is not None:
            self.stats["abort_in_transit"] += 1
            abort(abort_req)
        return True

    # -- aborts in transit ---------------------------------------------------
    def note_abort(self, abort_req) -> None:
        self._prune_aborts()
        self.recent_aborts.append((abort_req, time.time(), self.passes))

    def _prune_aborts(self) -> None:
        horizon = time.time() - 2 * self.ack_timeout
        self.recent_aborts = [
            e
            for e in self.recent_aborts
            if e[1] >= horizon or self.passes - e[2] < ACK_PASSES
        ]

    def aborted_in_transit(self, handoff: LateBindingHandoff) -> Optional[Any]:
        """An abort seen here after the handoff was sent and matching its rid
        (the source applies earlier aborts itself). Wall clocks of the source
        and target are compared; on one node they are the same clock."""
        self._prune_aborts()
        rid = handoff.recv_req.rid
        for abort_req, at, _ in self.recent_aborts:
            if at >= handoff.sent_at and abort_req.matches(rid):
                return abort_req
        return None

    # -- logging -------------------------------------------------------------
    def maybe_log_summary(self, force: bool = False) -> None:
        now = time.monotonic()
        if not force and now < self._next_summary:
            return
        self._next_summary = now + SUMMARY_INTERVAL_S
        reported = ALWAYS_REPORTED + ROOM_REPORTED if self.room else ALWAYS_REPORTED
        counters = {key: self.stats.get(key, 0) for key in reported}
        counters.update(self.stats)
        logger.info(
            "LATEBIND_D_SUMMARY dp=%d pending_acks=%d rows=%s %s",
            self.dp_rank,
            len(self.pending_acks),
            self.rows,
            counters,
        )
