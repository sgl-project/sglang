"""Gen GPUs whose engine takes any page of a resting hold back on its own, at any moment (d_yield).

The rank alone decides what it may take: a read that overlaps a reclaim fails its post-read check and that request
recomputes, and a move whose source pages it took is aborted. The directory only hints the order in which it takes
them: every block the location holds with pages (pinned, read, moving or a branch head alike), per run, as a unit of
its main copies there (lone 0 when every block keeps an idle readable host copy, which the main passes to:
`drop_yielded`; else 1) and one of its other copies there (secondary, or a non-main copy pinned, read or moving:
another copy holds the main, lone 0), each keyed by the run's last use. Its class is
4 x in flight + 2 x reader + lone: a run is read (`Run.readers` > 0) while a queued request's ADVICE names its blocks
(`yield_read`, until its pick, its leaving the queue or a new ADVICE: `yield_unread`) or an open lease reads its path
(from acquire to release: its LANDED, void, end or time-out), so the engine takes a page a request is about to read
only when no other page is left; it is in flight (``_yfl``) while an open lease reads it, or a gen-landing grant whose
GEN_PLAN went out (`yield_grant_read`, until the grant settles): a read is moving its bytes, and the engine's
admission of a request waits for it rather than break it (an ADVICE never counts: a queued request locks nothing).
Both count every run of the request's path, so a hold whose top page is read is read all the way down (the engine
takes a hold from its top). A lookup touches its whole path (`_touch_path`), so a head's key is at least
that of every run that hangs on it.

A gen that counts its own landing's reads of its own pool itself (READ_END: protocol CAP_D_YIELD_READ_END) holds that
read in flight from its post to its end with no hint: its grant puts only the runs it reads elsewhere in flight
(`yield_grant_read` ``own``). Once the service asked (`yield_read_ends`), the end of a run's last read in flight names
every watched location its units are at, which the service offers at once instead of at that rank's next FREE.

A watched location (`yield_watch`) keeps its hints as an index (`YieldIx`) that follows the runs the directory changed:
every change of a run that marks it for the eligibility scans (``_cmark``: their pins and leases included, a
non-main host copy's state sets the class) adds it to ``_ydirty`` too, a touch (`_touch`) and a change of its readers
add it to ``_ykey`` (its last use and reader bit alone); reading the index (`yield_changes`, `drop_yielded`)
recomputes the dirty runs, each in O(its copies), sets the key and reader bit of each used run in O(1), and tells each
reader the units that changed since it last read.

Before any location is watched (d_yield off) nothing here runs: ``_cmark`` is the eligibility marks themselves and
`_touch` the class's or one pool's (the first watch makes the first a tee, ``_Tee``, and binds `_touch_marked` over
the second, or `_touch_marked_op` over one pool's: no test at any mark's or touch's site), a hand-off's count of
duplicated blocks sits under a test of ``_yix`` (None), an acquire reads nothing (``Lease.yread`` keeps its empty
class default), so its release unreads nothing, and the service tests ``_yix`` before an ADVICE's read or its end
(`yield_read`, `yield_unread`): the normal path makes no call into this module and keeps nothing."""
from __future__ import annotations

from collections import Counter

import numpy as np

from .config import GEN, GPU, HOST
from .eligible import _NoMarks
from .types import Drop


class _Tee:
    """``Directory._cmark`` once a location is watched: a run marked for the eligibility scans is marked for the
    index too (with a value policy, whose scans keep no marks, ``_ydirty`` itself is the mark)."""
    __slots__ = ("a", "b")

    def __init__(self, a=None, b=None):
        self.a, self.b = a, b

    def add(self, run):
        self.a.add(run)
        self.b.add(run)


class YieldIx:
    """One watched location's hints: `units` {uid: (class, key, slots)}; `runs` {run: its slots here}, the runs with a
    main or a secondary copy here or any copy here with pages (a pinned, read or moving non-main one too: the engine
    holds and may take those pages as well); `slot_run` {slot: run} over every such copy (drop_yielded's lookup); `who`
    {reader: {uid: 1 its class or slots changed | 2 its class or key changed}} since that reader last read."""
    __slots__ = ("st", "units", "runs", "slot_run", "who")

    def __init__(self, st):
        self.st, self.units, self.runs, self.slot_run, self.who = st, {}, {}, {}, {}


class Yields:
    _ydirty = _ykey = None  # (runs changed / runs used since the index was read: sets once a location is watched)
    _yix = None  # {LocState: YieldIx}
    yields_watched = False  # (a location is watched: the service's test before a call into the hints, views.API)
    _yreads = None  # {request key: the runs its ADVICE reads} (yield_read)
    _yfl = ()  # {run: the open leases that read it} (in flight: _yield_lease; empty until a location is watched)
    _yend = None  # {YieldIx: a read in flight of a run there ended} since yield_read_ends (None: never asked)

    def offer_yield(self, location, now=None):
        """The hints at `location` (a gen GPU) as a full rebuild: [(uid, class, slots)] in the order (class, key, newest
        run first: on a tie a run before the head it hangs on), slots in block order; uid 2 x the run's id for its
        main copies, + 1 for its other copies; class 4 x in flight + 2 x reader + lone. O(every run): the index's
        reference."""
        if now is not None:
            self.now = now
        st = self.ls[location]
        if st.lost or st.loc.kind != GPU or st.loc.role != GEN:
            return []
        us = [(c, run.last_use, -uid, sl) for run in self.lru_runs if run.keys
              for uid, c, sl in self._yield_units(run, st)]
        us.sort(key=lambda x: x[:3])
        return [(-u, c, sl) for c, _, u, sl in us]

    def _yield_units(self, run, st):
        """`run`'s units at st: [(uid, class, slots)] of its main copies there with pages and of its other ones (a
        secondary copy, or a non-main one pinned, read or moving: the engine holds those pages too)."""
        cs = sorted((c for c in run.ext if c.loc is st and c.slots is not None), key=lambda c: c.a)
        ms, ss = [c for c in cs if c.main], [c for c in cs if not c.main]
        out, rd = [], self._yield_rd(run)
        if ms:
            lone = not all(self._host_kept(run, st, c.a, c.b) for c in ms)
            out.append((2 * run.rid, rd + lone, tuple(s for c in ms for s in c.slots)))
        if ss:
            out.append((2 * run.rid + 1, rd, tuple(s for c in ss for s in c.slots)))
        return out

    def _offer_tail(self, run, st):
        """Start of the longest tail [a, end) of `run` that `offer` may offer at st, or None."""
        end = run.end
        cut = run.pos0
        for ch in run.children:
            cut = max(cut, ch.pos0)
        for c in run.ext:
            if c.b <= cut:
                continue
            if c.loc is st:
                if not c.main or c.offered or c.busy():
                    cut = c.b
            elif not c.secondary:  # (a main copy elsewhere, or a copy in use; idle secondary copies go with it)
                cut = c.b
        for q in run.snap_q:
            if q > cut and run.snaps[q].busy():
                cut = q
        return cut if cut < end else None

    @staticmethod
    def _host_kept(run, st, a, b):
        """Every block of `run` in [a, b) has an idle readable non-main copy on a host that is not lost."""
        x = a
        for o in sorted((o for o in run.ext if not o.main and o.b > a and o.a < b and o.loc is not st
                         and o.loc.loc.kind == HOST and not o.loc.lost and o.loc.loc.readable and not o.offered
                         and not o.busy()), key=lambda o: o.a):
            if o.a > x:
                return False
            x = max(x, o.b)
        return x >= b

    # ------------------------------------------------------------------ readers
    def yield_read(self, key, plan):
        """Queued request `key`'s ADVICE reads `plan` (its arrival's probe, a READVICE, a retry's ADVICE): its path's
        runs are read until yield_unread(key) or its next ADVICE. O(the runs on its path)."""
        if self._yix is not None:
            self.yield_unread(key)
            self._yreads[key] = self._yield_reads(plan)

    def yield_unread(self, key):
        """Request `key`'s ADVICE no longer stands (its pick, which leases what it reads; its leaving the queue; its
        ctx's loss)."""
        if self._yreads:
            self._yield_unreads(self._yreads.pop(key, ()))

    def _yield_reads(self, plan):
        """The runs `plan` reads, each counted one more reader (acquire: its lease's; yield_read: an ADVICE's), once a
        location is watched."""
        runs = tuple(dict.fromkeys(seg[0] for seg in plan._segs))
        for run in runs:
            run.readers += 1
            self._ykey.add(run)
        return runs

    def _yield_unreads(self, runs):
        for run in runs:
            run.readers -= 1
            self._ykey.add(run)

    def _yield_lease(self, plan):
        """An acquire's runs: read, and in flight, until its release (_yield_unlease)."""
        runs, fl = self._yield_reads(plan), self._yfl
        for run in runs:
            fl[run] = fl.get(run, 0) + 1
        return runs

    def _yield_unlease(self, runs, flr=None):
        """A lease's release: its runs read no more, and those it read in flight (``flr``; None: all) are in flight
        once less; one no lease reads in flight any more names the watched locations its units are at (_yend)."""
        fl, end = self._yfl, self._yend
        for run in runs if flr is None else flr:
            if fl[run] == 1:
                del fl[run]
                if end is not None:
                    end.update(self._yat.get(run, ()))
            else:
                fl[run] -= 1
        self._yield_unreads(runs)

    def yield_grant_read(self, ref, own=None):
        """Gen-landing grant `ref`'s GEN_PLAN went out: its gen reads the runs the grant leases until it settles
        (its release). Once per grant. ``own``: the gen's location, when it counts its own pool's reads itself
        (READ_END): a run the grant leases there alone is read, not in flight."""
        g = self.grants.get(ref)
        if g is not None and not g.lease.yread:
            runs = tuple(dict.fromkeys(e[0] for e in g.lease.ranges))
            flr = runs
            if own is not None:
                st = self.ls[own]
                flr = g.lease.yfl = tuple(dict.fromkeys(e[0] for e in g.lease.ranges if e[3] is not st))
            fl = self._yfl
            for run in runs:
                run.readers += 1
                self._ykey.add(run)
            for run in flr:
                fl[run] = fl.get(run, 0) + 1
            g.lease.yread = runs

    def yield_read_ends(self):
        """The watched locations where a run's last read in flight ended since the last call (a lease's release, a
        grant's settle); the first call starts the count (READ_END: the service then offers them at once)."""
        end, self._yend = self._yend, set()
        return [ix.st.loc for ix in end] if end else ()

    def _touch_marked(self, run):
        """A watched directory's `_touch` (bound over the class's at the first watch): a touch marks the run's key."""
        self._ykey.add(run)
        run.last_use = self.now  # (Directory._touch's body, inline: a call of it would cost a frame per run)
        self.lru_runs.move_to_end(run)
        for st in run.locs:
            st.runs.move_to_end(run)
        if self.pc.secondary_held:
            self._held_touch(run)  # (heldcopies.py's _touch_held, which this replaces)

    def _touch_marked_op(self, run):
        """`_touch_marked` under one_pool: the key marked, then one pool's touch (onepool.py)."""
        self._ykey.add(run)
        self._op_touch(run)
        if self.pc.secondary_held:
            self._held_touch(run)

    def _yield_rd(self, run):
        return 2 * (run.readers > 0) | 4 * (run in self._yfl)

    # ------------------------------------------------------------------ the index of a watched location
    def yield_watch(self, location) -> YieldIx:
        """`location` (a gen GPU with d_yield) keeps its hints as an index from now on (built here once: O(all runs))."""
        st = self.ls[location]
        if self._yix is None:
            self._yix, self._yat, self._ydirty, self._ykey, self._yreads = {}, {}, set(), set(), {}
            self.yields_watched = True
            self._cmark = self._ydirty if isinstance(self._edirty, _NoMarks) else _Tee(self._edirty, self._ydirty)
            self._touch = self._touch_marked if self._op is None else self._touch_marked_op  # (an instance attribute)
            self._yfl = self._yfl or {}  # (the reads in flight are the leases', which outlive an index)
        ix = self._yix.get(st)
        if ix is None:
            ix = self._yix[st] = YieldIx(st)
            for run in list(self.lru_runs):  # (non-main copies too: no per-location list of them, once per location)
                self._yield_put(run, ix)
        return ix

    def yield_changes(self, location, who, now=None, full=False):
        """The hints at `location` for reader `who` (one rank there), as what changed since its last call: (full, units,
        places, gone). units: [(uid, class, slots)] new or whose slots changed; places: [(uid, class, key)] whose class
        or key is new or changed (a reader's start or end moves its units' class alone: no slots); gone: [uid]. `full`
        (asked, or the reader's first call): every unit, in both lists. O(the runs changed or used since the last
        read)."""
        if now is not None:
            self.now = now
        ix = self.yield_watch(location)
        self._yield_refresh()
        seen = ix.who.get(who)
        ix.who[who] = {}
        if full or seen is None:
            us = ix.units.items()
            return True, [(u, x[0], x[2]) for u, x in us], [(u, x[0], x[1]) for u, x in us], []
        units, places, gone = [], [], []
        for uid, f in seen.items():
            x = ix.units.get(uid)
            if x is None:
                gone.append(uid)
                continue
            if f & 1:
                units.append((uid, x[0], x[2]))
            if f & 2:
                places.append((uid, x[0], x[1]))
        return False, units, places, gone

    def _yield_refresh(self):
        """Recompute the runs changed since the last read at every watched location they are or were at; a run only
        used or read since then gets its new key and reader bits, O(1) per location it is at."""
        dirty, used = self._ydirty, self._ykey
        if dirty:
            ixs, at = self._yix, self._yat
            for run in dirty:
                for ix in {ixs[c.loc] for c in run.ext if c.loc in ixs} | at.get(run, set()):
                    self._yield_put(run, ix)
            dirty.clear()
        if used:
            at = self._yat
            for run in used:
                k, rd = run.last_use, self._yield_rd(run)
                for ix in at.get(run, ()):
                    for uid in (2 * run.rid, 2 * run.rid + 1):
                        x = ix.units.get(uid)
                        if x is not None and (x[1] != k or x[0] & 6 != rd):
                            self._yield_set(ix, uid, (x[0] & 1 | rd, k, x[2]))
            used.clear()

    def _yield_put(self, run, ix):
        """`run`'s units (offer_yield's rules) and the slots of all its copies at ix's location as they stand. A run of
        no key (a cut's held copies, ``_dead_runs``: it shares its origin's id) is left out: drop_location walks those
        anyway."""
        st = ix.st
        here = not st.lost and (run in st.runs or run in st.secondary_runs)
        sl = () if st.lost or not run.keys else tuple(
            s for c in run.ext if c.loc is st and c.slots is not None for s in c.slots)
        old = ix.runs.get(run)
        if old is None and not here and not sl:
            return
        if sl != old:
            sr = ix.slot_run
            for s in old or ():
                if sr.get(s) is run:
                    del sr[s]
            for s in sl:
                sr[s] = run
        at = self._yat.setdefault(run, set())
        if here or sl:
            ix.runs[run] = sl
            at.add(ix)
        else:
            del ix.runs[run]
            at.discard(ix)
            if not at:
                del self._yat[run]
        us = {u: (c, run.last_use, x) for u, c, x in self._yield_units(run, st)} if here or sl else {}
        for uid in (2 * run.rid, 2 * run.rid + 1):
            self._yield_set(ix, uid, us.get(uid))

    @staticmethod
    def _yield_set(ix, uid, new):
        old = ix.units.get(uid)
        if new == old:
            return
        if old is None or new is None:
            f = 3
        else:
            f = (old[2] != new[2]) | (old[0] != new[0] or old[1] != new[1]) << 1
        if new is None:
            del ix.units[uid]
        else:
            ix.units[uid] = new
        for seen in ix.who.values():
            seen[uid] = seen.get(uid, 0) | f

    def _check_yields(self):
        """Every watched location's index equals a rebuild: offer_yield's units with their keys, and the slots of every
        copy there, no slot named by two blocks; every run's readers are the open ADVICEs' and leases' that name it,
        and it is in flight as often as open leases name it in flight."""
        if not self._yix:
            return
        fl = Counter(r for x in self.leases.values() for r in (x.yread if x.yfl is None else x.yfl))
        n = Counter(r for t in self._yreads.values() for r in t) + Counter(r for x in self.leases.values()
                                                                           for r in x.yread)
        assert all(r.readers == n[r] for r in self.lru_runs), "yield readers"
        assert self._yfl == fl, "yield reads in flight"
        self._yield_refresh()
        for st, ix in self._yix.items():
            key = {r.rid: r.last_use for r in self.lru_runs}
            ref = {u: (c, key[u // 2], tuple(s)) for u, c, s in self.offer_yield(st.loc)}
            assert ref == ix.units, ("yield index", ref, ix.units)
            sr, named = {}, Counter()
            for run in [] if st.lost else [*self.lru_runs, *self._dead_runs]:
                for c in run.ext:
                    if c.loc is st and c.slots is not None:
                        named.update(s for s in c.slots if s >= 0)
                        if run.keys:
                            sr.update(dict.fromkeys(c.slots, run))
            assert sr == ix.slot_run, "yield slot lookup"
            assert not named or named.most_common(1)[0][1] == 1, ("a slot named twice", st.loc.name)

    def drop_yielded(self, location, slots, now=None):
        """The engine at `location` (a gen GPU with d_yield) took these slots of its at-rest copies back: the directory
        forgets them as a lost part of the location, in every copy there that names them (a non-main one pinned, read
        or moving too: its holders lose those blocks), a main copy passing first to a copy of its blocks that survives
        (`_hand_over_lost`), else its chain is cut there. Returns the orders; the reported slots are left out of every
        drop here. The location's index finds the runs that held them by slot (O(those runs))."""
        taken = np.unique(np.asarray(slots, np.int64))
        st = self.ls[location]

        def which(c):
            if not hasattr(c, "main") or c.slots is None:
                return False
            m = np.isin(np.asarray(c.slots, np.int64), taken)
            return m if m.any() else False

        ix = self.yield_watch(location)
        self._yield_refresh()
        sr = ix.slot_run
        runs = sorted({sr[s] for s in taken.tolist() if s in sr}, key=lambda r: r.rid)
        nb0 = st.held_rest()
        orders, _, _ = self.drop_location(location, which, now, runs=runs, reason="local", handover=True)
        self.counters["yield_drop_bytes"] += max(0.0, nb0 - st.held_rest())
        out = []
        for o in orders:
            if o.loc is location and o.kind == "fa" and o.slots is not None:
                sl = np.asarray(o.slots, np.int64)
                keep = sl[~np.isin(sl, taken)]
                if not keep.size:
                    continue
                if keep.size < sl.size:  # (a cut copy: the pages the engine still holds go back to it)
                    o = Drop(o.loc, "fa", st.fa_bytes(keep.size), o.reason, o.a, o.b, slots=keep.tolist(), run=o.run)
            out.append(o)
        return out
