"""Location and run state used only by a directory with the prefill HBM tier enabled."""
from __future__ import annotations

from collections import OrderedDict

from .capacity import HeldSecondary, LocState
from .types import Run


class TierRun(Run):
    """A run also remembers the prefill location that last used its prefix."""
    __slots__ = ("home",)

    def __init__(self, pos0, keys, parent, now, rid):
        super().__init__(pos0, keys, parent, now, rid)
        self.home = None


class TierLocState(LocState):
    """A tier-enabled location accounts separately for transfers into prefill HBM. A host keeps apart the slots its
    capacity drops left to the tier (ctx_tier_evict): bytes it holds that the directory counts free."""
    __slots__ = ("tier", "tier_inflight", "tier_pace", "tier_next", "tier_out", "tier_grant", "tier_want", "tier_askers",
                 "tier_held", "tier_queued", "tier_flying", "tier_victims", "tier_kept", "tier_plain", "tier_wait")

    def __init__(self, loc, cfg):
        super().__init__(loc, cfg)
        self.tier = False
        self.tier_inflight = 0.0
        self.tier_pace = 0.0
        self.tier_next = 0.0
        self.tier_out = 0.0
        self.tier_grant = 0
        self.tier_want = 0
        self.tier_askers = set()
        self.tier_held = 0.0  # FA bytes of the host copies below, never in used, outgoing or secondary
        self.tier_queued = OrderedDict()  # victims chosen whose copy has not started yet, oldest first
        self.tier_flying = OrderedDict()  # victim -> its copy's move, oldest first
        # victims not landed (queued or in flight) in the order they were chosen: victim -> the pieces split off it
        # still in flight, a dict in split order (a split piece starts its copy at once; the victim keeps the rest)
        self.tier_victims = OrderedDict()
        self.tier_kept = OrderedDict()  # landed victims whose host copy is kept until a write needs it, oldest first
        self.tier_plain = None  # (a host, ctx_tier_evict) secondary_runs without a main copy on a gen GPU, in order
        self.tier_wait = 0.0  # FA bytes among tier_held of the queued and in-flight victims (the rest have landed)

    def over_evict(self):
        """over() with the tier's held host copies counted: by how much this host's slots are short."""
        if not self.tier_held:
            return self.over()
        n = self.tier_held / self.fa_block
        held = {p: n * bpb for p, bpb in self.fa_pools}
        return max((self.room_used(p) if self.planned_on else self.used[p]) + self.external[p] + self.secondary[p]
                   + held.get(p, 0.0) - c for p, c in self.cap.items())

    def out(self, nbytes, apart=False):
        """Keep a move into the tier out of the source's outgoing room when requested."""
        if apart:
            self.tier_out = max(0.0, self.tier_out + nbytes)
        else:
            self.outgoing = max(0.0, self.outgoing + nbytes)

    def reserve_fa(self, nblocks, sign=1, landed=False, at=None):
        """Room for a move's FA blocks on their way here: used, at every location (an uncounted one's engine has not
        written them yet, so its report cannot hold them). `landed`: the reservation ends as the copy takes its place
        (no room gained). `at`: the move is planned at that time (a paced tier location's next start moves on)."""
        if sign < 0 and not landed:
            self.gained()
        if self.tier and not landed:
            self.tier_inflight += sign * self.fa_bytes(nblocks)
            self.tier_grant -= nblocks if sign > 0 and self.tier_grant else 0
            if at is not None and self.tier_pace:
                self.tier_next = max(self.tier_next, at) + self.fa_bytes(nblocks) / self.tier_pace
        for p, bpb in self.fa_pools:
            self.used[p] += sign * nblocks * bpb
        if sign > 0 and self.sink is not None:
            self.sink.add(self)


    def landed_fa(self, nblocks):
        """A move's FA blocks landed here: its reservation ends (the copy holds them now). An uncounted location
        keeps them used until its engine's next report, the first to hold them."""
        if self.tier:
            self.tier_inflight -= self.fa_bytes(nblocks)
        if self.working is None:
            self.reserve_fa(nblocks, -1, landed=True)
        else:
            self.landed += nblocks


class TierHostLocState(HeldSecondary, TierLocState):
    """A host's TierLocState with host_secondary_once."""
    __slots__ = ()
