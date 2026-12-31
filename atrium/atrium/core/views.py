"""The directory's API to its service: the views and small updates the service needs beyond the directory's own
calls, so that it never reads the directory's internal objects (runs, copies, location states, request records).

The service holds runs and snapshots only as opaque handles: it gets them in the records the directory hands out
(``Plan``, ``Lease``, ``Move``, ``Drop``, an offer's units) and passes them back to these calls. ``API`` names every
call and attribute the service may use, ``RECORD_FIELDS`` the record fields it may read; another implementation of the
directory implements exactly these. The modules in
``PYTHON_CORE_ONLY`` still reach into this implementation's internals (prefix streaming, readvice and the grant trail
wrap its private methods; the prefill-HBM tier's service part reads its tier state, and runs only with ctx_pool and
ctx_victim_tier): they work with this directory only."""
from __future__ import annotations

from collections import namedtuple

import numpy as np

from .config import GEN, GPU, HOST

#: a snapshot's place, resume position and window slots (the slots object the directory holds, not a copy)
SnapView = namedtuple("SnapView", "loc q slots")

#: the directory's calls and attributes the service uses (config objects, counters, the directory's own public calls
#: and the views below)
API = frozenset({
    # configuration and counters (read; reset_counter writes one)
    "cfg", "pc", "reads_cached", "counters", "calls",
    # requests, leases, publishing
    "lookup", "lookup_upto", "credit", "probe_left", "acquire", "release", "keep_lease", "renew_lease", "finish",
    "rename_request", "dedupe_source", "has_request", "publish_fa", "publish_snapshot", "transfer_main", "secured",
    "snap_held", "hold_transfer", "end_transfer", "transfer_hold", "held_offered",
    # moves, drops, locations
    "complete", "abort", "drop_failed_snap", "drop_local", "drop_local_snaps", "drop_location", "restore_location",
    "set_capacity", "report_free", "make_room_in", "offer", "offered_bytes", "snap_offer", "snap_offers",
    "ctx_reclaims", "readers_of", "lease_add", "lease_remove", "void", "tick",
    # views (this module)
    "matched", "path_segments", "tracked", "held_at", "copy_slots", "copy_labels", "move_src_slots",
    "move_src_labels", "landed_mask", "block_copies", "snap_published", "plan_snap", "plan_segments", "snap_view",
    "snap_key", "snap_offered", "offer_listed",
    "local_pins", "lease_ref", "lease_ranges", "lease_reads", "gen_gpu_ranges", "located", "holds_any", "open_leases", "pinned_leases", "cut_running_end",
    "cut_location", "cut_excluded", "has_location", "live_hosts", "outgoing_bytes", "secondary_by_pool", "low_watermark",
    "run_id", "reset_counter", "note_osl", "note_plan_failed",
    # d_yield (core/yields.py)
    "yields_watched", "yield_changes", "yield_read", "yield_unread", "drop_yielded", "yield_read_ends",
    # stats
    "unique_bytes", "pool_report", "pool_report_steps", "pool_gauges", "host_pool_gauges", "detail_gauges",
    "moves_stale",
})

#: Plan.cut's items, all the service reads of a cut (None: not cut); the rest is each core's own, read through
#: cut_running_end, cut_location and cut_excluded
PLAN_CUT = ("full", "at", "where")
#: calls whose values hold source-range handles: gen_gpu_ranges gives each core's own, (run, a, b, where), and located
#: takes them back and gives (run, a, b, location); the Python core's `where` is its LocState, so a handle is
#: compared by its location
RANGE_HANDLES = ("gen_gpu_ranges", "located")
#: record fields the service reads (atrium/core/types.py); run and snap are handles
RECORD_FIELDS = {
    "Plan": ("keys", "resume_blocks", "fa_sources", "matched_blocks", "est_cost", "cut", "snap_at", "pending_ref",
             "pending_blocks"),
    "Lease": ("id", "loads", "drops", "secure", "secure_snap", "snap", "pins", "released", "grant", "t"),
    "Move": ("id", "src", "dst", "kind", "nbytes", "reason", "run", "a", "b", "snap", "done", "after"),
    "Drop": ("loc", "kind", "nbytes", "reason", "a", "b", "q", "slots", "run"),
    "Copy": ("a", "b", "slots"),  # (an offer's units; drop_location's `lost` also reads `main`: an FA copy has one)
}

#: service modules that use this directory's internals (see the module's docstring)
PYTHON_CORE_ONLY = ("prefixstream", "readvice", "granttrail", "ctxtier", "tierchain", "tierdispatch", "tierflow",
                    "tiermembers", "tierorders", "tierpick", "tierrepark", "tiersources")


class Views:
    """The service's views of a ``Directory`` (a mixin of it). Locations are the caller's ``Location`` objects."""

    # ---------------------------------------------------------------- chains
    def matched(self, keys, n):
        """Blocks of keys[:n] the directory holds: the longest indexed prefix."""
        return self._match(keys, n)

    def path_segments(self, keys, n=None):
        """(run, lo, hi): the chain positions [lo, hi) each run of the trie covers on the path of keys[:n]."""
        n = len(keys) if n is None else min(n, len(keys))
        m = self._match(keys, n) if n else 0
        return list(self._path(self.index[keys[m - 1]], m)) if m else []

    def tracked(self, keys, k, location, reported) -> np.ndarray:
        """Positions [0, k) whose copy at ``location`` has exactly the reported page. Only a run's positions on this
        path count: past them an ancestor run holds a sibling branch's blocks at the same chain positions."""
        st = self.ls[location]
        if len(reported) < k:
            raise ValueError(f"tracked: {len(reported)} reported slots for {k} positions")
        ok = np.zeros(k, bool)
        for run, lo, hi in self.path_segments(keys, k):
            for c in run.ext:
                if c.loc is not st or c.slots is None:
                    continue
                x, y = max(c.a, lo, 0), min(c.b, hi, k)
                if x < y:
                    ok[x:y] = np.asarray(c.slots, np.int64)[x - c.a:y - c.a] == reported[x:y]
        return ok

    def held_at(self, keys, k, location) -> np.ndarray:
        """Positions [0, k) of which the directory has a copy at ``location`` (any slots)."""
        st = self.ls[location]
        ok = np.zeros(k, bool)
        for run, lo, hi in self.path_segments(keys, k):
            for c in run.ext:
                if c.loc is st:
                    x, y = max(c.a, lo, 0), min(c.b, hi, k)
                    if x < y:
                        ok[x:y] = True
        return ok

    def block_copies(self, key, i) -> list:
        """(location name, "main" | "secondary" | "copy", slot, pins, leases, moving) of each copy of block ``key`` at
        chain position i (a diagnostic)."""
        run = self.index.get(key)
        copies = []
        if run is not None:
            for c in run.ext:
                if c.a <= i < c.b:
                    sl = None if c.slots is None else int(c.slots[i - c.a])
                    copies.append((c.loc.loc.name, "main" if c.main else "secondary" if c.secondary else "copy", sl,
                                   c.pins, c.leases, c.moving))
        return copies

    @staticmethod
    def run_id(run) -> int:
        return run.rid

    # ---------------------------------------------------------------- slots
    def copy_slots(self, run, a, b, location):
        """Slots of blocks [a, b) of ``run`` at ``location`` (main copy or not), from the copies there; None when not
        all of them are known."""
        st = self.ls[location]
        out = np.full(b - a, -1, np.int64)
        for c in run.ext:
            if c.loc is not st or c.b <= a or c.a >= b or c.slots is None:
                continue
            x, y = max(a, c.a), min(b, c.b)
            out[x - a:y - a] = np.asarray(c.slots)[x - c.a:y - c.a]
        return None if (out < 0).any() else out

    def copy_labels(self, run, a, b, location):
        """Labels (``slots.e``) of blocks [a, b) of ``run`` at ``location`` (-1: none), as ``copy_slots`` finds the
        slots; None when no copy there has any."""
        st = self.ls[location]
        out, seen = np.full(b - a, -1, np.int64), False
        for c in run.ext:
            if c.loc is not st or c.b <= a or c.a >= b or c.slots is None or getattr(c.slots, "e", None) is None:
                continue
            x, y = max(a, c.a), min(b, c.b)
            out[x - a:y - a] = c.slots.e[x - c.a:y - c.a]
            seen = True
        return out if seen else None

    def move_src_slots(self, mv):
        """Source slots of a move: the source copy's (FA) or the snapshot's; None when not all of them are known."""
        if mv.kind == "fa":
            return self.copy_slots(mv.run, mv.a, mv.b, mv.src)
        return None if mv.snap.slots is None else np.asarray(mv.snap.slots, np.int64)

    def move_src_labels(self, mv):
        """Labels of a move's source blocks (``move_src_slots``'s)."""
        if mv.kind == "fa":
            return self.copy_labels(mv.run, mv.a, mv.b, mv.src)
        return getattr(mv.snap.slots, "e", None)

    def landed_mask(self, mv, dst_slots) -> np.ndarray:
        """Blocks of a completed FA move whose copy at its destination holds exactly ``dst_slots`` (the others were
        not moved: their main copy had changed meanwhile)."""
        st = self.ls[mv.dst]
        if len(dst_slots) < mv.b - mv.a:
            raise ValueError(f"landed_mask: {len(dst_slots)} slots for a move of {mv.b - mv.a} blocks")
        used = np.zeros(mv.b - mv.a, bool)
        for c in mv.run.ext:
            if c.loc is st and c.slots is not None and c.a < mv.b and c.b > mv.a:
                x, y = max(c.a, mv.a), min(c.b, mv.b)
                used[x - mv.a:y - mv.a] = (np.asarray(c.slots, np.int64)[x - c.a:y - c.a]
                                           == dst_slots[x - mv.a:y - mv.a])
        return used

    def holds_any(self, run, a, b, location, slots) -> bool:
        """Whether a copy of blocks [a, b) of ``run`` at ``location`` holds one of ``slots`` (a set of slot ids)."""
        st = self.ls[location]
        return any(c.loc is st and c.slots is not None and c.a < b and c.b > a
                   and not slots.isdisjoint(np.asarray(c.slots)[max(a, c.a) - c.a:min(b, c.b) - c.a].tolist())
                   for c in run.ext)

    # ---------------------------------------------------------------- snapshots
    def snap_published(self, keys, q, location, slots) -> bool:
        """The snapshot at q of the chain ``keys`` is at ``location`` with exactly ``slots`` (published as given)."""
        run = self.index.get(keys[q - 1])
        sn = run.snaps.get(q) if run is not None else None
        return sn is not None and sn.loc is self.ls[location] and sn.slots == slots

    @staticmethod
    def plan_snap(plan):
        """The window snapshot a plan reads (a handle), or None."""
        return plan._snap

    @staticmethod
    def plan_segments(plan) -> list:
        """(run, a, b, location) of each FA source segment of a plan: where it reads blocks [a, b) of ``run``."""
        return [(run, a, b, st.loc) for run, a, b, st in plan._segs]

    @staticmethod
    def snap_offered(sn) -> bool:
        """Snapshot ``sn``'s process may drop it on its own (an offer listed it: core/snapoffer.py)."""
        return sn.offered > 0

    @staticmethod
    def snap_view(sn):
        """SnapView of snapshot handle ``sn`` (None: None)."""
        return None if sn is None else SnapView(sn.loc.loc, sn.q, sn.slots)

    @staticmethod
    def snap_key(sn):
        """The key of the chain's block q - 1 of snapshot ``sn`` (the block it follows)."""
        return sn.run.keys[sn.q - 1 - sn.run.pos0]

    def offer_listed(self, location, runs) -> int:
        """How many of ``runs`` the offer of ``location`` lists now (Directory.offer: its process may drop their offered
        copies on its own)."""
        listed = self.ls[location].offer_runs
        return sum(1 for r in runs if r in listed)

    # ---------------------------------------------------------------- leases
    def local_pins(self, lease, location, q) -> list:
        """(run, a, b): the blocks below q that the request of ``lease`` pins at ``location`` and the lease reads from
        no source: FA already at the request's destination, which its receiver copies locally."""
        st = self.ls[location]
        leased = {(id(r0), a0, b0) for r0, a0, b0, _ in lease.ranges}
        return [(r0, a, min(b, q)) for r0, a, b, s0 in lease.req.pins
                if not (s0 is not st or (id(r0), a, b) in leased or a >= q)]

    @staticmethod
    def lease_ref(lease):
        """The request reference a lease was made for."""
        return lease.req.ref

    @staticmethod
    def lease_ranges(lease) -> list:
        """(run, a, b, location) of each source range a lease holds."""
        return [(run, a, b, st.loc) for run, a, b, st in lease.ranges]

    @staticmethod
    def lease_reads(lease) -> bool:
        """The lease reads something: a source range or a load."""
        return bool(lease.ranges or lease.loads)

    @staticmethod
    def gen_gpu_ranges(lease) -> list:
        """The lease's source ranges on gen GPUs, as opaque handles (``located`` turns them into (run, a, b,
        location))."""
        return [x for x in lease.ranges if x[3].loc.kind == GPU and x[3].loc.role == GEN]

    @staticmethod
    def located(ranges) -> list:
        """(run, a, b, location) of source-range handles (``gen_gpu_ranges``)."""
        return [(run, a, b, st.loc) for run, a, b, st in ranges]

    @staticmethod
    def renew_lease(lease, now) -> None:
        """A lease nobody forgot: its time-out counts from ``now``."""
        lease.t = now

    def open_leases(self) -> list:
        return list(self.leases.values())

    def pinned_leases(self, location):
        """(lease, its request reference, FA bytes it holds at ``location`` or the locations its units demote to):
        the open leases of plans (not grants) holding any there, newest first (lazily)."""
        st = self.ls[location]
        held = {st, *self._targets.get(st, ())}
        for lease in reversed(list(self.leases.values())):  # (ids are given out in insertion order)
            if lease.released or lease.grant:
                continue
            nb = sum(s.fa_bytes(b - a) for _, a, b, s in lease.ranges if s in held)
            if nb:
                yield lease, lease.req.ref, nb

    # ---------------------------------------------------------------- a plan's cut (Plan.cut, lookup)
    @staticmethod
    def cut_running_end(plan):
        """How far from the cut's position, at its location, main copies of running requests run on along the
        plan's path (None: none covers it). Never past the match: the path is the match's."""
        end, (x, _, segs, st) = None, plan._cut_at
        for r, a, b, s in segs:
            if s is not st:
                break
            ends = [c.b for c in r.ext if c.loc is st and c.main and c.pins and c.a <= max(x, a) < c.b]
            if not ends:
                break
            end = min(max(ends), b)
            if end < b:
                break
        return end

    @staticmethod
    def cut_location(plan):
        """The location a plan's match was cut at."""
        return plan._cut_at[3].loc

    def cut_excluded(self, plan, roles) -> bool:
        """A plan's cut is at a location a lookup excluding ``roles`` does not read, or a running_unread one."""
        st = plan._cut_at[3]
        return self._excluded(st, roles) or st.loc.running_unread

    def lookup_upto(self, keys, n, now, exclude_roles=None):
        """The lookup of keys[:n] (no observation), as a plan of the whole chain ``keys`` (est_cost: the rest)."""
        plan = self.lookup(keys[:n], now, _observe=False, exclude_roles=exclude_roles)
        plan.keys, plan.est_cost = keys, self.cfg.cost_ms(plan.resume_blocks, len(keys) - plan.resume_blocks)
        return plan

    # ---------------------------------------------------------------- locations and requests
    def has_location(self, location) -> bool:
        return location in self.ls

    def live_hosts(self) -> int:
        """Host locations not lost."""
        return sum(st.loc.kind == HOST and not st.lost for st in self.states)

    def has_request(self, ref) -> bool:
        return ref in self.reqs

    def outgoing_bytes(self, location) -> float:
        """Bytes of planned moves out of ``location``."""
        return self.ls[location].outgoing

    def secondary_by_pool(self, location) -> dict:
        """{pool: bytes of secondary copies at ``location``} (read only)."""
        return self.ls[location].secondary

    def low_watermark(self, location) -> float:
        return self.ls[location].low

    # ---------------------------------------------------------------- counters, metrics hooks, stats
    def reset_counter(self, name, value) -> None:
        self.counters[name] = value

    def note_osl(self, ref, max_tokens) -> None:
        """The metrics recorder (when on) learns a request's max_tokens; the directory never sees it."""
        if self._mx is not None:
            self._mx.note_osl(ref, int(max_tokens))

    def note_plan_failed(self, ref, code) -> None:
        if self._mx is not None:
            self._mx.plan_failed(ref, code)

    def moves_stale(self) -> int:
        """Moves out older than move_stale_s and not reported yet (no longer counted as free at their sources)."""
        return sum(1 for mv in self.moves.values() if mv.stale)

    def pool_gauges(self) -> dict:
        """Per location name, per pool: [capacity, used, secondary, external] bytes, and "outgoing"."""
        return {st.loc.name: {str(k): [int(st.cap[k]), int(st.used[k]), int(st.secondary[k]), int(st.external[k])]
                              for k in st.cap} | {"outgoing": int(st.outgoing)} for st in self.states}

    def detail_gauges(self, rep) -> dict:
        """The detailed stats' gauges: per location the bytes ``rep`` (a pool_report) names pinned, the working bytes
        of uncounted locations; the bytes moving, leased and in secondary copies, and per location the bytes leased
        there (leased_at) and moving out of it (outgoing_at)."""
        return {"pinned": {st.loc.name: int(rep["pinned"].get(st.loc.name, 0)) for st in self.states},
                "working": {st.loc.name: int(st.working) for st in self.states if st.working is not None},
                "moving_bytes": int(sum(st.outgoing for st in self.states)),
                "leased_bytes": int(sum(st.fa_bytes(st.lease_blocks) for st in self.states)),
                "secondary_bytes": int(sum(sum(st.secondary.values()) for st in self.states)),
                "leased_at": {st.loc.name: int(st.fa_bytes(st.lease_blocks)) for st in self.states},
                "outgoing_at": {st.loc.name: int(st.outgoing) for st in self.states}}
