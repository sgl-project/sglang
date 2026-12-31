"""Copies whose life the engine decides: a ctx GPU whose cache is its engine's own (PolicyConfig.ctx_private_copies),
a lost main copy handed to a copy that survives (PolicyConfig.lost_main_handover), and what a reader or a request holds
past a chain cut by lost pages (drop_location)."""
from __future__ import annotations

import numpy as np

from .config import CTX, GPU
from .types import Drop, Run


class EngineCopies:
    """A mixin of ``Directory``: what the directory does where an engine keeps or loses pages on its own."""

    def _private(self, st):
        """ctx_private_copies: st is a ctx GPU, whose cache is its engine's own."""
        return self.pc.ctx_private_copies and st.loc.kind == GPU and st.loc.role == CTX

    def _private_end(self, rq):
        """Request rq ended on its private ctx GPU (no gen took its main copy over): its main copies there that nothing
        else holds are no working copy any more, and what the engine keeps of them is its own cache, which no lookup
        reads (the prefill's HBM layer is only its tier). Where another live request holds a working copy of such a
        block elsewhere, that copy becomes the main one; the rest the directory forgets as it forgets lost pages
        (drop_location: handed over to a surviving copy, else the chain cut there). No FA drop goes to a whole-head
        ctx engine, whose pages they are; an attention-TP ctx instance (``device`` None) gets them: its members keep
        what they published until the directory drops it. Returns the other orders."""
        st, mine, out, left = rq.loc, {}, [], {}
        for r, a, b, s in rq.pins:
            if s is st:
                mine.setdefault(r, []).append((a, b))
        for r, spans in mine.items():
            here = [(max(a, c.a), min(b, c.b)) for c in r.ext if c.loc is st and c.main and not c.busy()
                    for a, b in spans if max(a, c.a) < min(b, c.b)]
            while here:
                x, y = here.pop()
                o = min((o for o in r.ext if o.pins and o.loc is not st and o.a < y and o.b > x),
                        key=lambda o: (o.a, o.loc.loc.id), default=None)
                if o is None:
                    left.setdefault(r, []).append((x, y))
                    continue
                u, v = max(o.a, x), min(o.b, y)
                self._set_main(r, u, v, o.loc, 0, out, "private_end")
                here += [(x, u)] * (x < u) + [(v, y)] * (v < y)
        gone = {id(c): m for r, spans in left.items() for c in r.ext if c.loc is st and c.main
                for m in [[any(a <= i < b for a, b in spans) for i in range(c.a, c.b)]] if any(m)}
        if gone:
            out += self.drop_location(st.loc, lambda x: gone.get(id(x)), runs=list(left), reason="private_end")[0]
        own = st.loc.device is not None
        return [o for o in out if not (own and isinstance(o, Drop) and o.kind == "fa" and o.loc is st.loc)]

    def _hand_over_lost(self, st, mains, out, reason):
        """The main copies lost at st (`mains`: {run: [(a, b)]}, as drop_location found them) pass to copies of their
        blocks that survive and hold their bytes: readable, not at st (one copy per block per location: st's own copies
        are the lost ones) nor at a lost location, not offered (its process may drop it on its own), and at rest or a
        request's working copy whose engine reported its pages (slots: a copy registered with its plan holds nothing
        until then, as _cut_holders reads it). In order: at rest first; then a copy lookups read (a host's, a gen's)
        before a ctx GPU's (lookups skip a private ctx and a ctx group; its request's hand-off moves the main copy
        on); then the one from the lowest lost block, the longest first; the location id only between equal copies.
        Returns the cut that is left: {run: the first chain position whose lost main copy found no such copy}."""
        left = {}
        for r, here in mains.items():
            while here:
                x, y = here.pop()
                o = min((o for o in r.ext if not o.main and o.a < y and o.b > x and o.loc is not st and not o.offered
                         and not o.loc.lost and o.loc.loc.readable and (not o.pins or o.slots is not None)),
                        key=lambda o: (o.pins > 0, o.loc.loc.role == CTX, o.a, -o.b, o.loc.loc.id), default=None)
                if o is None:
                    left[r] = min(left.get(r, x), x)
                    continue
                u, v = max(o.a, x), min(o.b, y)
                self._set_main(r, u, v, o.loc, 0, out, reason)
                self.counters["lost_main_handed_over_bytes"] += o.loc.fa_bytes(v - u)
                here += [(x, u)] * (x < u) + [(v, y)] * (v < y)
        return left

    @staticmethod
    def _lost_ranges(c, lost):
        """Lost block ranges of copy c (a snapshot: [(0, 1)] when any of it is lost, else [])."""
        m = True if lost is None else lost(c)
        if not hasattr(c, "main"):
            return [(0, 1)] if m is True or (m not in (None, False) and any(m)) else []
        if m is True:
            return [(c.a, c.b)]
        if m is None or m is False:
            return []
        if isinstance(m, np.ndarray):  # (a mask: its runs of True found without a walk per block)
            if len(m) > c.b - c.a:
                raise ValueError(f"lost: a mask of {len(m)} blocks for a copy of {c.b - c.a}")
            e = np.diff(np.concatenate(([0], m.astype(np.int8), [0])))
            return [(c.a + int(x), c.a + int(y)) for x, y in zip(np.flatnonzero(e == 1), np.flatnonzero(e == -1))]
        out, x, i = [], None, -1
        for i, v in enumerate(m):
            if v and x is None:
                x = i
            elif not v and x is not None:
                out.append((c.a + x, c.a + i))
                x = None
        if i >= c.b - c.a:
            raise ValueError(f"lost: a mask of {i + 1} blocks for a copy of {c.b - c.a}")
        if x is not None:
            out.append((c.a + x, c.b))
        return out

    def _cut_holders(self, frm, gone, st, snaps, held_sn):
        """drop_location, once its moves are given up (`frm`: run -> first position its cut drops; `gone`: run -> its
        lost ranges at st): pins and lease ranges on lost bytes are cut from their holders, and a snapshot of `snaps`
        not in `held_sn` leaves its lease. What a lease or a pin holds past a cut on bytes that survive stays held: its
        copies leave their run for a run of no key (``_dead_runs``), which no lookup finds, as non-main copies, and
        each drops when its last holder ends (_reap), as any idle non-main copy (counters cut_held_blocks,
        cut_held_bytes). Not held: an offered copy (its process may drop it on its own), and a working copy whose
        pages its engine has not reported (slots None: its drop frees nothing, and its request's report publishes its
        pages anew)."""
        if not (frm or gone or snaps):
            return  # (nothing lost or cut: every holder keeps what it holds, with no walk over them)
        held = {}
        for r, x in frm.items():
            lost = gone.get(r, ())
            for y in [x] + [y for ab in lost for y in ab]:
                self._split(r, y)
            busy = [c for c in r.ext if c.a >= x and (c.leases or c.pins and c.slots is not None) and not c.offered
                    and not (c.loc is st and any(a <= c.a and c.b <= b for a, b in lost))]
            if not busy:
                continue
            d = held[r] = Run(x, [], None, self.now, r.rid)
            self._dead_runs[d] = None
            for c in busy:
                n = c.b - c.a
                self._pin_main(c, -1)
                if c.main:
                    c.main = False
                    self._main_delta(r, c.loc, -n)
                self._pin_main(c, 1)
                r.ext.remove(c)
                d.ext.append(c)
                self._cmark.add(r)
                self.counters["cut_held_blocks"] += n
                self.counters["cut_held_bytes"] += c.loc.fa_bytes(n)
            self._merge(d)

        holes = {r: sorted(v) for r, v in gone.items()}  # (gone keeps its order: drop_location's drops follow it)

        def keep(r, a, b, s):
            x = frm.get(r)
            e = min(b, x) if x is not None else b
            pieces = [(r, u, v) for u, v in self._minus(a, e, holes[r])] if s is st and r in holes else [(r, a, e)]
            d = held.get(r)
            if d is not None and b > x:  # (past the cut: the held copies it covers)
                pieces += [(d, max(a, c.a), min(b, c.b)) for c in d.ext if c.loc is s and c.a < b and c.b > a]
            return [p for p in pieces if p[1] < p[2]]

        for rq in self.reqs.values():
            rq.pins = [(r2, x, y, s) for r, a, b, s in rq.pins for r2, x, y in keep(r, a, b, s)]
        for lease in self.leases.values():
            lease.ranges = [(r2, x, y, s) for r, a, b, s in lease.ranges for r2, x, y in keep(r, a, b, s)]
            if lease.snap is not None and lease.snap in snaps and lease.snap not in held_sn:
                lease.snap.leases -= 1
                self._cmark.add(lease.snap.run)
                lease.snap = None

    def _give_up_held(self, st, new):
        """transfer_main listed pages `new` at st. A copy past a cut that a lease or a pin still holds there
        (``_dead_runs``) may name some of them: the gen's landing took them over, and the report of the pages it let
        go cut their chain. They are the new listing's from here on; else the end of that copy's last holder would
        order the drop of pages the directory lists."""
        for c in [c for r in self._dead_runs for c in r.ext if c.loc is st and c.slots is not None]:
            old = np.asarray(c.slots, np.int64)
            m = (old >= 0) & np.isin(old, new)
            if m.any():
                c.slots = type(c.slots)(np.where(m, -1, old))  # (-1: no page of this copy)
                self.counters["cut_held_given_up_blocks"] += int(m.sum())

    def _hold_snap(self, sn):
        """drop_location: snapshot sn, past a cut and read, leaves the directory but keeps its pages until its last
        lease ends, as drop_failed_snap's (release). Returns where its drop waits."""
        sn.loc.add_bytes(sn.nbytes)  # (_drop_snap takes them off)
        self._dead_snaps[sn] = []
        self.counters["cut_held_snaps"] += 1
        return self._dead_snaps[sn]

    @staticmethod
    def _minus(a, b, holes):
        """[a, b) without the spans in `holes`: [(x, y)]."""
        out = []
        for x, y in sorted(holes):
            if y <= a or x >= b:
                continue
            if x > a:
                out.append((a, x))
            a = max(a, y)
        if a < b:
            out.append((a, b))
        return out

    @staticmethod
    def _idle_offered(c, st, mains):
        """Directory._unoffer drops copy c: an offered copy at st (a main one only with `mains`) nothing reads."""
        return c.offered and c.loc is st and (mains or not c.main) and not c.busy()

    def _handoff_pieces(self, rq, m, st, drops, slots):
        """transfer_main: (run, lo, hi, held) along the path of rq's first m blocks after st's offered copies there go
        (their pages replaced by the request's own); `held`: a busy offered main stays and the request does not pin it.
        Busy: another request's pin, a lease or a move; rq's own pins there (its early publication, claim_at_landing)
        are its own pages and go first. After the last piece: _give_up_held."""
        for r, lo, hi in self._path(self.index[rq.keys[m - 1]], m):
            if st.offer_runs or st.secondary_runs:
                self._unpin_own_offered(rq, r, lo, hi, st)
                self._unoffer(r, lo, hi, st, drops)
            busy = [(c.a, c.b) for c in r.ext if c.offered and c.loc is st and c.a < hi and c.b > lo]
            if not busy:
                yield r, lo, hi, False
                continue
            for x, y, held in sorted([(max(a, lo), min(b, hi), True) for a, b in busy]
                                     + [(a, b, False) for a, b in self._minus(lo, hi, busy)]):
                yield r, x, y, held
        if self._dead_runs and slots is not None:
            new = np.asarray(slots[:m], np.int64)
            self._give_up_held(st, new[self.tracked(rq.keys, len(new), st.loc, new)])

    def _dup_blocks(self, r, lo, hi, st, slots):
        """transfer_main at a d_yield gen (`yield_watch`; no work elsewhere): blocks of run r in [lo, hi) whose copy at
        st keeps pages other than the ones the engine reports for the request there (`slots`: per chain position), so
        both hold them."""
        if slots is None or st not in self._yix:
            return 0
        n = 0
        for c in r.ext:
            x, y = max(c.a, lo), min(c.b, hi, len(slots))
            if c.loc is st and c.slots is not None and x < y:
                n += int(np.count_nonzero(np.asarray(c.slots[x - c.a:y - c.a]) != np.asarray(slots[x:y])))
        return n

    def _unpin_own_offered(self, rq, r, lo, hi, st):
        """_handoff_pieces: rq's pins on offered copies of run r at st in [lo, hi) are released and leave rq.pins (the
        hand-off releases them anyway)."""
        offd = [(max(c.a, lo), min(c.b, hi)) for c in r.ext if c.offered and c.loc is st and c.a < hi and c.b > lo]
        if not offd:
            return
        pins = []
        for p in rq.pins:
            pr, a, b, s = p
            if pr is not r or s is not st or not any(x < b and y > a for x, y in offd):
                pins.append(p)
                continue
            for x, y in offd:
                if max(a, x) < min(b, y):
                    self._range_add(r, max(a, x), min(b, y), st, "pins", -1)
            pins += [(r, x, y, st) for x, y in self._minus(a, b, offd)]
        rq.pins = pins
