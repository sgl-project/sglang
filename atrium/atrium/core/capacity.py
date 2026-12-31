"""Capacity accounting per location and pool.

used     = bytes of copies and snapshots the directory knows at the location, plus bytes reserved for move
           destinations and request working copies (snapshots loaded into a request's working pages);
external = what the engine reports beyond that (generated tokens, working pages the directory does not track),
           derived from `report_free`: external = capacity - free - used at report time. With
           PolicyConfig.engine_pages_once copies the directory makes on pages the engine already holds (a claim, a
           publication) leave it in the same call (add_fa's `engine`): no byte counts twice until the next report.
secondary = bytes of secondary copies (and speculative snapshots): physically present, but free for any allocation;
           the directory drops them as soon as used + external + secondary exceeds the capacity. With
           PolicyConfig.host_secondary_once a host counts them used (HeldSecondary): its free bytes are its empty
           ones, and its external bytes leave them out (its engine reports their slots in use).
planned  = (PolicyConfig.planned_apart) the part of used that working copies of landings not reported yet hold
           (Directory.acquire to the lease's release): the engine has not allocated those pages, so its free bytes
           include them; room decisions count them only as far as the engine's reported demand reaches.
held at rest (gen GPUs) = main copies no request pins + secondary copies: pages the engine holds for the pool
           alone; kept below (1 - low watermark) x FA capacity - PolicyConfig.gen_rest_reserve (Directory._rest_cap).
"""
from collections import OrderedDict

from .config import CTX, GEN, GPU, HOST, SHARED


class LocState:
    __slots__ = ("loc", "cap", "used", "external", "fa_pools", "fa_block", "lc_pool", "runs", "snaps", "low", "high",
                 "main_bytes", "snap_bytes", "outgoing", "secondary", "secondary_snap", "secondary_runs",
                 "secondary_snaps", "sink", "gains", "accept_reserve", "lost", "pinned_main", "lease_blocks",
                 "offer_runs", "deferred", "pool_cap", "room_by_pool", "working", "landed", "left", "planned", "demand",
                 "planned_on", "cached", "pool", "engine_once", "free_now")

    tier = False  # tier locations use TierLocState; ordinary locations carry no tier state
    secondary_held = False  # (host_secondary_once: a host's secondary copies count as used, HeldSecondary)

    def __init__(self, loc, cfg):
        self.loc = loc
        cap = loc.capacity if isinstance(loc.capacity, dict) else {SHARED: int(loc.capacity)}
        self.cap = {k: float(v) for k, v in cap.items()}
        self.used = {k: 0.0 for k in self.cap}
        self.working = 0.0 if loc.uncounted else None  # (Location.uncounted: the FA bytes of its copies, not in used)
        # (uncounted) since its engine's last report: FA blocks of moves that landed here, still used, and FA bytes of
        # moves that left, still counted with the outgoing ones: that report holds neither change, the next one does
        self.landed = 0
        self.left = 0.0
        self.external = {k: 0.0 for k in self.cap}
        self.cached = {}  # (evict_global with ctx_pool, a ctx GPU: of its free bytes, the engine's cached prefixes)
        self.planned_on = False  # PolicyConfig.planned_apart, at a location that counts its copies in used
        self.planned = {k: 0.0 for k in self.cap}  # bytes of used planned for landings not reported yet
        self.demand = {k: 0.0 for k in self.cap}  # the engine's last reported demand (report_free shortfall; FA pools)
        self.lc_pool = {l.name: (l.name if l.name in self.cap else SHARED) for l in cfg.lifecycles}
        for name, p in self.lc_pool.items():
            if p not in self.cap:
                raise ValueError(f"{loc}: lifecycle {name!r} has no capacity entry of its own and there is no shared "
                                 f"{SHARED!r} one")
        fa = {}
        for l in cfg.fa:
            p = self.lc_pool[l.name]
            fa[p] = fa.get(p, 0) + l.page_bytes
        self.fa_pools = tuple(fa.items())  # ((pool, bytes per block), ...)
        self.fa_block = sum(b for _, b in self.fa_pools)  # (FA bytes per block, over its pools: fa_bytes)
        self.runs = OrderedDict()  # runs with blocks whose main copy is here, roughly oldest use first
        self.snaps = OrderedDict()  # snapshots here, roughly oldest use first
        pc = cfg.policy
        self.engine_once = pc.engine_pages_once  # (add_fa's `engine`)
        self.free_now = pc.gen_free_now and loc.role == GEN and loc.kind == GPU  # (room_due)
        if loc.role == GEN and loc.kind == GPU and pc.gen_watermarks:
            self.low, self.high = (float(x) for x in pc.gen_watermarks)
        elif loc.role == CTX and loc.kind == GPU and pc.ctx_watermarks:
            self.low, self.high = (float(x) for x in pc.ctx_watermarks)
        elif loc.kind == HOST and pc.host_watermarks:
            self.low, self.high = (float(x) for x in pc.host_watermarks)
        else:
            self.low, self.high = pc.watermarks[loc.role]
        self.secondary = {k: 0.0 for k in self.cap}
        self.secondary_snap = {k: 0.0 for k in self.cap}  # (the secondary snapshots' share of secondary)
        self.secondary_runs = OrderedDict()  # runs with secondary blocks here, oldest secondary copy first
        self.secondary_snaps = OrderedDict()  # secondary (speculative) snapshots here, oldest first
        self.sink = None  # the directory's set of locations whose occupancy grew (secondary copies to reclaim)
        self.gains = None  # the directory's set of locations that gained room since its last settle (gained)
        self.accept_reserve = 0.0  # extra free fraction kept when accepting units from another tier (ctx pool)
        self.pool_cap = 0.0  # bytes held for the pool alone kept at most (ctx pool, PolicyConfig.ctx_pool_cap; 0: off)
        self.room_by_pool = False  # a host's unit is checked in the pools its bytes go to (PolicyConfig.ctx_pool_room)
        self.main_bytes = 0.0  # FA bytes of main copies here (the eta statistic; held_rest)
        self.pinned_main = 0.0  # FA bytes of main copies here that a request pins (main_bytes - this: at rest)
        self.lease_blocks = 0  # FA blocks of copies here that readers lease, not counted in pinned_main
        self.snap_bytes = 0.0
        self.outgoing = 0.0  # bytes of planned moves out of here (free once they complete)
        self.lost = False  # its process died (Directory.drop_location): no unit is placed here until restored
        self.offer_runs = OrderedDict()  # runs with main copies offered here for local drops, in the order offered
        self.deferred = 0.0  # strict_room: bytes the last make_room here could not free yet (targets' moves pending)
        self.pool = None  # (host_pool) the host pool it belongs to

    # ---------------------------------------------------------------- byte bookkeeping
    def gained(self):
        """Room came here (a copy or a reservation went, bytes left, the engine reported more free, the capacity
        grew): the one place every such change goes through, so the directory wakes the spills waiting for it."""
        if self.gains is not None:
            self.gains.add(self)

    def add_fa(self, nblocks, sign=1, engine=False):
        """FA blocks of copies here (an uncounted location keeps them apart, as working). `engine`: new copies on pages
        its engine already holds (a claim's, a prefill's): its last report counted them in external, and with
        engine_pages_once they leave it as they enter used, so the free bytes stay that report's until the next one."""
        engine = engine and self.engine_once
        if sign < 0:
            self.gained()
        if self.working is not None:
            self.working += sign * self.fa_bytes(nblocks)
            return
        for p, bpb in self.fa_pools:
            self.used[p] += sign * nblocks * bpb
            if engine:
                self.external[p] = max(0.0, self.external[p] - nblocks * bpb)
        if sign > 0 and self.sink is not None:
            self.sink.add(self)

    def reserve_fa(self, nblocks, sign=1, landed=False):
        """Room for a move's FA blocks on their way here: used, at every location (an uncounted one's engine has not
        written them yet, so its report cannot hold them). `landed`: the reservation ends as the copy takes its place
        (no room gained)."""
        if sign < 0 and not landed:
            self.gained()
        for p, bpb in self.fa_pools:
            self.used[p] += sign * nblocks * bpb
        if sign > 0 and self.sink is not None:
            self.sink.add(self)

    def landed_fa(self, nblocks):
        """A move's FA blocks landed here: its reservation ends (the copy holds them now). An uncounted location
        keeps them used until its engine's next report, the first to hold them."""
        if self.working is None:
            self.reserve_fa(nblocks, -1, landed=True)
        else:
            self.landed += nblocks

    def left_fa(self, nbytes):
        """(Uncounted) FA bytes a move took away from here: free from now on, though its engine's last report still
        holds them; they count as outgoing until its next report."""
        self.outgoing += nbytes
        self.left += nbytes
        self.gained()

    def add_secondary_fa(self, nblocks, sign=1):
        for p, bpb in self.fa_pools:
            self.secondary[p] += sign * nblocks * bpb
        if sign > 0 and self.sink is not None:
            self.sink.add(self)

    def add_secondary_bytes(self, by_lc, sign=1):
        for name, n in by_lc.items():
            self.secondary[self.lc_pool[name]] += sign * n
            self.secondary_snap[self.lc_pool[name]] += sign * n
        if sign > 0 and self.sink is not None:
            self.sink.add(self)

    def secondary_total(self):
        return sum(self.secondary.values())

    def held_rest(self):
        """Bytes the engine holds here for the pool alone: main copies no request pins + secondary copies."""
        return self.main_bytes - self.pinned_main + self.secondary_total()

    def fa_cap(self):
        """Capacity of the pool(s) FA blocks live in."""
        return sum(self.cap[p] for p, _ in self.fa_pools)

    def over(self):
        """Bytes by which used + external + secondary exceed the capacity (the pool most over), <= 0 if they fit."""
        if self.planned_on:
            return max(self.room_used(p) + self.external[p] + self.secondary[p] - c for p, c in self.cap.items())
        return max(self.used[p] + self.external[p] + self.secondary[p] - c for p, c in self.cap.items())

    def room_used(self, p):
        """(planned_apart) used of pool p as room decisions read it: the planned landings only as far as the engine's
        demand reaches (what it allocates within its claim horizon, its landings about to start among it)."""
        pl = self.planned[p]
        return self.used[p] - pl + min(pl, self.demand[p])

    def add_planned(self, by_pool, sign=1):
        for p, n in by_pool.items():
            self.planned[p] += sign * n

    def set_demand(self, shortfall):
        """(planned_apart) the engine's reported demand (FA bytes), shared over the FA pools by their bytes a block."""
        tot = sum(b for _, b in self.fa_pools) or 1
        for p, bpb in self.fa_pools:
            self.demand[p] = float(shortfall) * bpb / tot

    def fa_bytes(self, nblocks):
        return nblocks * self.fa_block

    def add_bytes(self, by_lc, sign=1, engine=False):
        """Bytes by lifecycle of snapshots here (`engine`: as add_fa's, a snapshot published on its engine's pages)."""
        engine = engine and self.engine_once
        if sign < 0:
            self.gained()
        for name, n in by_lc.items():
            p = self.lc_pool[name]
            self.used[p] += sign * n
            if engine:
                self.external[p] = max(0.0, self.external[p] - n)
        if sign > 0 and self.sink is not None:
            self.sink.add(self)

    def free(self):
        """Free bytes of the tightest pool, and that pool's capacity."""
        _, f, c = self.tight()
        return f, c

    def tight(self, held=False):
        """The tightest pool (the smallest free fraction), its free bytes and its capacity. `held`: secondary copies
        are not free (PolicyConfig.secondary_held)."""
        pool, best, bcap = None, None, 0.0
        for p, c in self.cap.items():
            f = c - (self.room_used(p) if self.planned_on else self.used[p]) - self.external[p]
            if held:
                f -= self.secondary[p]
            if best is None or (c and f / c < best / max(bcap, 1)):
                pool, best, bcap = p, f, c
        return pool, best, bcap

    def pool_free(self, p):
        """Free bytes of pool p and its capacity."""
        c = self.cap[p]
        return c - (self.room_used(p) if self.planned_on else self.used[p]) - self.external[p], c

    #: pool_free with the secondary copies' bytes among the free ones (HeldSecondary.pool_free leaves them out): what a
    #: host pool takes its secondary bytes from (hostpool.py)
    pool_free_sec = pool_free

    def low_free(self, c):
        """Free bytes below which the location demotes: the low watermark."""
        return self.low * c

    def high_free(self, c):
        return self.high * c

    def room_due(self, f, c, shortfall=0.0):
        """Room due below the low watermark at free bytes f of capacity c, a claim's shortfall less: None when none.
        Free bytes and the moves out (outgoing) below it: room up to the high one. `free_now` (PolicyConfig.gen_free_now,
        a gen GPU): the free bytes alone below it, the moves out only sizing the room (none once they reach the high one,
        so no unit is ordered twice)."""
        if self.free_now:
            f -= shortfall
            return (self.high_free(c) - f - self.outgoing
                    if f < self.low_free(c) and f + self.outgoing < self.high_free(c) else None)
        f += self.outgoing - shortfall
        return self.high_free(c) - f if f < self.low_free(c) else None

    def total_used(self):
        return sum(self.used.values())

    def total_cap(self):
        return sum(self.cap.values())

    def set_free(self, free):
        """Engine report: free bytes (int for a shared pool, or {pool: bytes})."""
        if not isinstance(free, dict):
            if len(self.cap) != 1:
                raise ValueError("per-pool free bytes needed for a location with several pools")
            free = {next(iter(self.cap)): free}
        if self.working is not None and (self.landed or self.left):  # (uncounted: this report holds them)
            self.reserve_fa(self.landed, -1, landed=True)
            self.outgoing = max(0.0, self.outgoing - self.left)
            self.landed, self.left = 0, 0.0
        for p, f in free.items():  # (planned_apart: the engine's free bytes include the planned landings' pages)
            x = max(0.0, self.cap[p] - f - self.used[p] + (self.planned[p] if self.planned_on else 0.0))
            if x < self.external[p]:
                self.gained()
            self.external[p] = x
        if self.sink is not None:
            self.sink.add(self)


class HeldSecondary:
    """(PolicyConfig.host_secondary_once) A host whose secondary copies count as used, once. Its engine's free bytes
    (a unified arena's whole free chunks) leave out their slots, which secondary counts, so external = capacity - free
    - used - secondary (the free slots of partly used chunks), and its free bytes (tight, pool_free: the watermarks, a
    target's room) are its empty ones: over() and the watermarks each count a secondary copy once. A drop of one frees
    room here."""
    __slots__ = ()
    secondary_held = True

    def set_free(self, free):
        """LocState.set_free, external without the slots of secondary copies."""
        if isinstance(free, dict):
            free = {p: f + self.secondary[p] for p, f in free.items()}
        else:
            free = free + self.secondary_total()
        super().set_free(free)

    def tight(self):
        """LocState.tight over empty bytes."""
        pool, best, bcap = None, None, 0.0
        for p, c in self.cap.items():
            f = c - (self.room_used(p) if self.planned_on else self.used[p]) - self.external[p] - self.secondary[p]
            if best is None or (c and f / c < best / max(bcap, 1)):
                pool, best, bcap = p, f, c
        return pool, best, bcap

    def pool_free(self, p):
        """Empty bytes of pool p and its capacity."""
        f, c = super().pool_free(p)
        return f - self.secondary[p], c

    def add_secondary_fa(self, nblocks, sign=1):
        if sign < 0:
            self.gained()
        super().add_secondary_fa(nblocks, sign)

    def add_secondary_bytes(self, by_lc, sign=1):
        if sign < 0:
            self.gained()
        super().add_secondary_bytes(by_lc, sign)


class HostLocState(HeldSecondary, LocState):
    """A host's LocState with host_secondary_once."""
    __slots__ = ()
