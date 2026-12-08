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
   whose prefill has not is never asked about and stays home).

Every decode request occupies the same number of batch rows, so the fewest
requests is also the fewest rows.

This module holds the controller-side state and rule. It does no I/O.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Iterable, Optional

from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_disagg, get_exec, get_parallel

# A bind the target's load report has not confirmed after this long is
# forgotten, so a lost request cannot weigh on a rank forever.
INFLIGHT_TTL_S = 10.0
# A parked copy whose home rank never asked (failed or aborted there) is
# dropped after this long.
PARKED_TTL_S = 900.0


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
    return (
        disagg.disaggregation_mode == "decode"
        and disagg.disaggregation_decode_allocation_policy == "prefill_complete"
        and parallel.num_dp_ranks > 1
        and parallel.pp_size == 1
        # One scheduler per DP rank: a move needs no cross-rank agreement.
        and parallel.attn_tp_size == 1
        and parallel.attn_cp_size == 1
        and not parallel.dcp_enabled
    )


@dataclass
class _Parked:
    req: Any
    home: int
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
        parked_ttl: float = PARKED_TTL_S,
    ):
        self.num_ranks = num_ranks
        self.stay_slack = stay_slack
        self.pin_cap = max(1, pin_cap)
        self.inflight_ttl = inflight_ttl
        self.parked_ttl = parked_ttl
        # From the ranks' load reports.
        self.bound = [0] * num_ranks
        self.applied = [0] * num_ranks
        self.tokens = [0] * num_ranks
        self.capacity = [0] * num_ranks
        self.last_timestamp = [0.0] * num_ranks
        # Binds sent per rank (cumulative) and the send times of the ones the
        # rank's report does not cover yet.
        self.sent = [0] * num_ranks
        self._unconfirmed: list[deque[float]] = [deque() for _ in range(num_ranks)]
        self.parked: dict[str, _Parked] = {}
        self._next_sweep = 0.0
        # Counters for the log line.
        self.num_stay = 0
        self.num_moved = 0
        self.num_unknown = 0

    # -- parked copies -----------------------------------------------------

    def park(self, req: Any, home: int, *, now: Optional[float] = None) -> None:
        now = time.monotonic() if now is None else now
        input_ids = getattr(req, "input_ids", None)
        self.parked[req.rid] = _Parked(
            req=req,
            home=home,
            pinned=getattr(req, "routed_dp_rank", None) is not None,
            tokens=len(input_ids) if input_ids is not None else 0,
            parked_at=now,
        )
        if now >= self._next_sweep:
            self._next_sweep = now + 30.0
            cutoff = now - self.parked_ttl
            for rid in [r for r, p in self.parked.items() if p.parked_at < cutoff]:
                del self.parked[rid]

    def drop(self, rid: Optional[str], *, abort_all: bool = False) -> None:
        """An abort passed through the controller. Abort rids are prefixes."""
        if abort_all:
            self.parked.clear()
        elif rid:
            # An exact hit is the common case; batch aborts name a prefix.
            if self.parked.pop(rid, None) is None:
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
                self.capacity[rank] = load.max_total_num_tokens
        for rank in range(self.num_ranks):
            self._settle(rank, now)

    def _settle(self, rank: int, now: float) -> None:
        pending = self._unconfirmed[rank]
        # A restarted or out-of-step counter never makes the load negative.
        if self.applied[rank] > self.sent[rank]:
            self.sent[rank] = self.applied[rank]
        while len(pending) > self.sent[rank] - self.applied[rank]:
            pending.popleft()
        while pending and now - pending[0] > self.inflight_ttl:
            pending.popleft()
            self.sent[rank] -= 1

    def load(self, rank: int) -> int:
        return self.bound[rank] + len(self._unconfirmed[rank])

    # -- the rule ----------------------------------------------------------

    def choose(
        self, home: int, active: Iterable[int], *, pinned: bool = False, tokens: int = 0
    ) -> int:
        active = [r for r in active if 0 <= r < self.num_ranks]
        if home not in active:
            active.append(home)
        loads = {r: self.load(r) for r in active}
        least = min(loads.values())
        if pinned:
            if loads[home] < self.pin_cap or least >= loads[home]:
                return home
        elif loads[home] <= least + self.stay_slack:
            return home

        def fits(rank: int) -> bool:
            cap = self.capacity[rank]
            return cap <= 0 or self.tokens[rank] + tokens <= cap

        candidates = [r for r in active if r != home and fits(r)]
        if not candidates:
            return home
        target = min(candidates, key=lambda r: (loads[r], self.tokens[r], r))
        # Moving must make the request's rank strictly lighter.
        return target if loads[target] < loads[home] else home

    def decide(
        self,
        rid: str,
        home: int,
        active: Iterable[int],
        *,
        now: Optional[float] = None,
    ) -> tuple[int, Any]:
        """Answer a home rank's question. Returns (target rank, the parked
        request to re-send when the target is not home, else None)."""
        now = time.monotonic() if now is None else now
        parked = self.parked.pop(rid, None)
        if parked is None:
            # Aborted or expired here: home keeps whatever it still has.
            self.num_unknown += 1
            target = home
        else:
            target = self.choose(
                home, active, pinned=parked.pinned, tokens=parked.tokens
            )
        self.sent[target] += 1
        self._unconfirmed[target].append(now)
        if target == home:
            self.num_stay += 1
            return home, None
        self.num_moved += 1
        return target, parked.req
