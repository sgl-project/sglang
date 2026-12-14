"""Late decode-rank binding for disaggregated decode with several DP ranks.

With ``--disaggregation-decode-allocation-policy prefill_complete`` a decode
request holds no decode KV until its prefill is complete, which is seconds after
it arrived. A rank chosen at arrival therefore says little about how many
requests that rank will be decoding when this one starts. With
``SGLANG_DISAGG_DECODE_LATE_RANK_BIND=1``:

1. The DP controller dispatches the request as before. The rank it lands on
   (its *home* rank) creates the receiver and waits for the prefill.
2. When the prefill reports readiness, the home rank asks the controller
   (``DecodeRankBindReq``) before it allocates anything.
3. The controller picks the rank with the fewest *bound* requests (running,
   receiving, received and waiting, or ready and waiting for memory) plus the
   binds it has sent that the rank's load report does not show yet.
4. Home is the answer: it carries on. Another rank is the answer: home drops the
   request without telling prefill, and the controller re-sends its copy of the
   request to the target, whose receiver takes the room over
   (``BOOTSTRAP_REBIND``, which the prefill must have negotiated; a request
   whose prefill has not is never asked about and stays home). Multimodal and
   session requests are never parked or asked about either: they stay home.
   With ``SGLANG_DISAGG_DECODE_LATE_RANK_BIND_MOVE_SESSION_ID=1`` a request
   whose only session tag is the top-level ``session_id`` may move, when the
   server keeps no per-session KV (no ``--enable-session-radix-cache``): that
   id is then a routing identity with no state on the arrival rank.

Every decode request occupies the same number of batch rows, so the fewest
requests is also the fewest rows. Requests differ in KV tokens by orders of
magnitude (agentic contexts), so with
``SGLANG_DISAGG_DECODE_LATE_RANK_BIND_TOKEN_UNIT=T`` (> 0) the rule compares
``requests + (bound KV tokens + prompts of unconfirmed binds + this prompt) / T``
instead: a rank that just took a few long contexts stops looking light while
its load report still shows few requests.

This module holds the controller-side state and rule. It does no I/O.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Iterable, Optional

from sglang.srt.environ import envs
from sglang.srt.runtime_context import (
    get_device,
    get_disagg,
    get_exec,
    get_memory,
    get_parallel,
)
from sglang.srt.utils.log_utils import print_warning_once

# A bind the target's load report has not confirmed after this long is
# forgotten, so a lost request cannot weigh on a rank forever.
INFLIGHT_TTL_S = 10.0
# Past the prefill waiting timeout, a parked copy whose home rank never asked
# (failed, aborted or never able to move there) is dropped after this margin.
# A question that comes later still gets an answer: stay home.
PARKED_TTL_MARGIN_S = 60.0
# How often the controller looks for expired parked copies.
PARKED_SWEEP_INTERVAL_S = 10.0


def late_rank_bind_enabled() -> bool:
    """Whether this server binds decode requests to DP ranks at prefill
    completion. Read by the DP controller and by every scheduler."""
    if not envs.SGLANG_DISAGG_DECODE_LATE_RANK_BIND.get():
        return False
    if envs.SGLANG_RUST_SERVER.get():
        # No DP controller to ask.
        return False
    disagg = get_disagg()
    parallel = get_parallel()
    if disagg.enable_pd_role_switch:
        # The controller's wiring is fixed at launch; a rank may change role.
        return False
    if get_exec().moe.elastic_ep_backend is not None:
        # The set of DP ranks changes at runtime.
        return False
    if not (
        disagg.disaggregation_mode == "decode"
        and disagg.disaggregation_decode_allocation_policy == "prefill_complete"
        and parallel.num_dp_ranks > 1
        and parallel.pp_size == 1
        # One scheduler per DP rank: a move needs no cross-rank agreement.
        and parallel.attn_tp_size == 1
        and parallel.attn_cp_size == 1
        and not parallel.dcp_enabled
    ):
        return False
    if get_device().use_ray:
        # The Ray launcher does not wire the controller's question socket.
        print_warning_once(
            "SGLANG_DISAGG_DECODE_LATE_RANK_BIND is not supported with Ray; ignored."
        )
        return False
    if disagg.disaggregation_transfer_backend != "mooncake":
        # Only Mooncake has the message that hands the room over.
        print_warning_once(
            "SGLANG_DISAGG_DECODE_LATE_RANK_BIND needs the mooncake transfer "
            f"backend, not {disagg.disaggregation_transfer_backend}; ignored."
        )
        return False
    return True


def session_id_is_routing_only() -> bool:
    """Whether a top-level ``session_id`` leaves no state on the arrival rank:
    the switch is on and the server keeps no per-session radix KV. The
    top-level id (unlike ``session_params``) never reconstructs the prompt; it
    only names the session, e.g. for a router's session affinity."""
    return (
        envs.SGLANG_DISAGG_DECODE_LATE_RANK_BIND_MOVE_SESSION_ID.get()
        and not get_memory().enable_session_radix_cache
    )


def home_rank_reason(req: Any) -> Optional[str]:
    """Why a request never moves, or None when it may. Takes either the
    tokenized request (controller) or the scheduler's request (decode rank).

    Multimodal inputs are materialized (and shared memory handles released) on
    arrival; a session continuation (``session_params`` / ``session``) needs the
    session's earlier turns, which live on the arrival rank. A top-level
    ``session_id`` also keeps the request home unless
    :func:`session_id_is_routing_only`."""
    if (
        getattr(req, "mm_inputs", None) is not None
        or getattr(req, "multimodal_inputs", None) is not None
    ):
        return "multimodal"
    if (
        getattr(req, "session_params", None) is not None
        or getattr(req, "session", None) is not None
    ):
        return "session"
    if getattr(req, "session_id", None) is not None and not (
        session_id_is_routing_only()
    ):
        return "session_id"
    return None


def keeps_home_rank(req: Any) -> bool:
    """Requests that never move: their state on the arrival rank cannot be
    replayed on another one (see :func:`home_rank_reason`)."""
    return home_rank_reason(req) is not None


@dataclass
class _Parked:
    req: Any
    home: int
    room: Optional[int]
    pinned: bool
    tokens: int
    parked_at: float


class DecodeRankBinder:
    def __init__(
        self,
        num_ranks: int,
        *,
        stay_slack: int = 0,
        pin_cap: int = 16,
        inflight_ttl: float = INFLIGHT_TTL_S,
        parked_ttl: Optional[float] = None,
        token_unit: int = 0,
    ):
        self.num_ranks = num_ranks
        self.stay_slack = stay_slack
        # Tokens worth one bound request in the score; 0: requests only.
        self.token_unit = max(0, int(token_unit))
        self.pin_cap = max(1, pin_cap)
        self.inflight_ttl = inflight_ttl
        if parked_ttl is None:
            parked_ttl = (
                envs.SGLANG_DISAGGREGATION_WAITING_TIMEOUT.get() + PARKED_TTL_MARGIN_S
            )
        self.parked_ttl = parked_ttl
        # From the ranks' load reports.
        self.bound = [0] * num_ranks
        self.applied = [0] * num_ranks
        self.tokens = [0] * num_ranks
        # KV tokens of the bound requests (token_unit > 0 only).
        self.bound_tokens = [0] * num_ranks
        self.capacity = [0] * num_ranks
        self.last_timestamp = [0.0] * num_ranks
        # Binds sent per rank (cumulative) and the send times of the ones the
        # rank's report does not cover yet.
        self.sent = [0] * num_ranks
        self._unconfirmed: list[deque[float]] = [deque() for _ in range(num_ranks)]
        # Prompt tokens of those binds, in the same order.
        self._unconfirmed_tokens: list[deque[int]] = [deque() for _ in range(num_ranks)]
        self.parked: dict[str, _Parked] = {}
        self._next_sweep = 0.0
        # Counters for the log line.
        self.num_stay = 0
        self.num_moved = 0
        self.num_unknown = 0
        # Per-reason counters (diagnostics; cumulative). Dispatches the
        # controller did not park, by reason; parked copies; released copies
        # (home cannot rebind); and why a question was answered with home.
        self.num_parked = 0
        self.num_released = 0
        self.num_skipped: dict[str, int] = {}
        self.num_stay_by_reason: dict[str, int] = {}
        # Decisions where weighting tokens picked another rank than the
        # request count alone would have (token_unit > 0 only).
        self.num_token_overrides = 0

    def note_skipped(self, reason: str) -> None:
        self.num_skipped[reason] = self.num_skipped.get(reason, 0) + 1

    def counters(self) -> dict[str, int]:
        """Cumulative counters, for the controller's periodic log line."""
        out = {
            "parked": self.num_parked,
            "asked": self.num_stay + self.num_moved,
            "released": self.num_released,
            "moved": self.num_moved,
            "stay": self.num_stay,
            "unknown": self.num_unknown,
        }
        for reason, n in sorted(self.num_stay_by_reason.items()):
            out[f"stay_{reason}"] = n
        for reason, n in sorted(self.num_skipped.items()):
            out[f"skip_{reason}"] = n
        if self.token_unit > 0:
            out["token_overrides"] = self.num_token_overrides
        return out

    # -- parked copies -----------------------------------------------------

    def park(self, req: Any, home: int, *, now: Optional[float] = None) -> None:
        now = time.monotonic() if now is None else now
        input_ids = getattr(req, "input_ids", None)
        self.num_parked += 1
        self.parked[req.rid] = _Parked(
            req=req,
            home=home,
            room=getattr(req, "bootstrap_room", None),
            pinned=getattr(req, "routed_dp_rank", None) is not None,
            tokens=len(input_ids) if input_ids is not None else 0,
            parked_at=now,
        )

    def expire(self, *, now: Optional[float] = None) -> None:
        """Drop parked copies past their TTL. Called from the controller's
        event loop, so copies expire even when no request arrives."""
        now = time.monotonic() if now is None else now
        if now < self._next_sweep:
            return
        self._next_sweep = now + PARKED_SWEEP_INTERVAL_S
        cutoff = now - self.parked_ttl
        for rid in [r for r, p in self.parked.items() if p.parked_at < cutoff]:
            del self.parked[rid]

    def release(self, rid: str, *, room: Optional[int]) -> None:
        """The home rank keeps a request it cannot move (its prefill's version
        has no hand-over message): drop that attempt's copy now, not at its
        TTL. No bind is counted: nothing was decided here."""
        parked = self.parked.get(rid)
        self.num_released += 1
        if parked is not None and parked.room == room:
            del self.parked[rid]

    def drop(self, rid: Optional[str], *, abort_all: bool = False) -> None:
        """An abort passed through the controller. Like the schedulers' abort,
        the rid matches every parked rid it is a prefix of."""
        if abort_all:
            self.parked.clear()
        elif rid:
            for key in [k for k in self.parked if k.startswith(rid)]:
                del self.parked[key]

    # -- load state --------------------------------------------------------

    def update(self, loads: Iterable[Any], *, now: Optional[float] = None) -> None:
        now = time.monotonic() if now is None else now
        for load in loads:
            rank = load.dp_rank
            if not 0 <= rank < self.num_ranks:
                continue
            if load.timestamp != self.last_timestamp[rank]:
                self.last_timestamp[rank] = load.timestamp
                self.bound[rank] = load.num_decode_bound_reqs
                self.applied[rank] = load.num_late_bound_reqs
                # KV tokens in use, not num_total_tokens: that one adds the
                # prompts of requests still waiting for their prefill, which
                # are not bound to the rank that happens to hold them.
                self.tokens[rank] = load.num_used_tokens
                self.bound_tokens[rank] = load.num_decode_bound_tokens
                self.capacity[rank] = load.max_total_num_tokens
        for rank in range(self.num_ranks):
            self._settle(rank, now)

    def _settle(self, rank: int, now: float) -> None:
        pending = self._unconfirmed[rank]
        pending_tokens = self._unconfirmed_tokens[rank]
        # A restarted or out-of-step counter never makes the load negative.
        if self.applied[rank] > self.sent[rank]:
            self.sent[rank] = self.applied[rank]
        while len(pending) > self.sent[rank] - self.applied[rank]:
            pending.popleft()
            if pending_tokens:
                pending_tokens.popleft()
        while pending and now - pending[0] > self.inflight_ttl:
            pending.popleft()
            if pending_tokens:
                pending_tokens.popleft()
            self.sent[rank] -= 1

    def load(self, rank: int) -> int:
        return self.bound[rank] + len(self._unconfirmed[rank])

    def token_load(self, rank: int) -> int:
        """KV tokens bound to a rank: its last report plus the prompts of the
        binds that report does not show yet."""
        return self.bound_tokens[rank] + sum(self._unconfirmed_tokens[rank])

    # -- the rule ----------------------------------------------------------

    def choose(
        self, home: int, active: Iterable[int], *, pinned: bool = False, tokens: int = 0
    ) -> int:
        return self._choose(home, active, pinned=pinned, tokens=tokens)[0]

    def _choose(
        self, home: int, active: Iterable[int], *, pinned: bool = False, tokens: int = 0
    ) -> tuple[int, str]:
        """The rule; also says why home was kept ("" for a move)."""
        active = [r for r in active if 0 <= r < self.num_ranks]
        if home not in active:
            active.append(home)
        loads = {r: self.load(r) for r in active}
        if self.token_unit > 0 and not pinned:
            weighted = self._choose_weighted(home, active, loads, tokens)
            by_count = self._choose_by_count(home, active, loads, False, tokens)
            if weighted[0] != by_count[0]:
                self.num_token_overrides += 1
            return weighted
        return self._choose_by_count(home, active, loads, pinned, tokens)

    def _fits(self, rank: int, tokens: int) -> bool:
        cap = self.capacity[rank]
        return cap <= 0 or self.tokens[rank] + tokens <= cap

    def _choose_weighted(
        self, home: int, active: list[int], loads: dict[int, int], tokens: int
    ) -> tuple[int, str]:
        """Like the request-count rule, on requests + tokens / token_unit."""
        unit = float(self.token_unit)
        scores = {r: loads[r] + (self.token_load(r) + tokens) / unit for r in active}
        if scores[home] <= min(scores.values()) + self.stay_slack:
            return home, "load"
        candidates = [r for r in active if r != home and self._fits(r, tokens)]
        if not candidates:
            return home, "nofit"
        target = min(candidates, key=lambda r: (scores[r], loads[r], r))
        if scores[target] < scores[home]:
            return target, ""
        return home, "load"

    def _choose_by_count(
        self,
        home: int,
        active: list[int],
        loads: dict[int, int],
        pinned: bool,
        tokens: int,
    ) -> tuple[int, str]:
        least = min(loads.values())
        if pinned:
            if loads[home] < self.pin_cap or least >= loads[home]:
                return home, "pinned"
        elif loads[home] <= least + self.stay_slack:
            return home, "load"

        candidates = [r for r in active if r != home and self._fits(r, tokens)]
        if not candidates:
            return home, "nofit"
        target = min(candidates, key=lambda r: (loads[r], self.tokens[r], r))
        # Moving must make the request's rank strictly lighter.
        if loads[target] < loads[home]:
            return target, ""
        return home, "load"

    def decide(
        self,
        rid: str,
        home: int,
        active: Iterable[int],
        *,
        room: Optional[int] = None,
        now: Optional[float] = None,
    ) -> tuple[int, Any]:
        """Answer a home rank's question. Returns (target rank, the parked
        request to re-send when the target is not home, else None).

        The parked copy is taken only when its bootstrap room is the question's:
        a retry that reuses the rid gets a new room, and a question left over
        from the earlier attempt must not take the retry's copy."""
        now = time.monotonic() if now is None else now
        parked = self.parked.get(rid)
        if parked is not None and parked.room == room:
            del self.parked[rid]
        else:
            parked = None
        if parked is None:
            # Aborted, expired or another attempt here: home keeps whatever it
            # still has.
            self.num_unknown += 1
            target, reason = home, "unknown"
        else:
            target, reason = self._choose(
                home, active, pinned=parked.pinned, tokens=parked.tokens
            )
        self.sent[target] += 1
        self._unconfirmed[target].append(now)
        self._unconfirmed_tokens[target].append(
            parked.tokens if parked is not None else 0
        )
        if target == home:
            self.num_stay += 1
            self.num_stay_by_reason[reason] = self.num_stay_by_reason.get(reason, 0) + 1
            return home, None
        self.num_moved += 1
        return target, parked.req
