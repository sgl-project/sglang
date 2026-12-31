"""Prefix streaming: a request's prefix staged into the host memory of the
generation node it is bound to, and the gen-landing grant that holds its copies while the generation server lands the
prefix itself.

- ``stage``: blocks [a, b) of a request's chain are copied into one host location (the bound generation node's host):
  one host -> host move (reason "stage") per run piece and source location, from the main copies that rest on hosts.
  Blocks that location holds already (any copy) are not moved. A piece whose main copy rests where no host -> host
  move can read it (on a GPU, ``stage_source_gpu``; on a passive host when the target is passive too, nobody would
  move the bytes, ``stage_source_passive``; on an unreadable, sealed or lost location, ``stage_source_other``) is
  pushed, where the caller names a request (``push``: its ctx's opt-in, the service's), from that request's working
  copy: a move (reason "stage") out of its location, the ctx GPU that landed the prefix, which its process writes
  into the target. Elsewhere the range ends at that piece. Counted per piece: ``stage_moves_main``,
  ``stage_moves_ctx_push``. A completed move makes *staged* copies there (``Copy.staged``): never a main copy, held by
  the request's grant; when the grant lets them go they are reclaimed at once (a secondary copy where ``copies`` keeps
  one, else dropped). The main copy never moves; the working copy a push reads is never leased by the grant (its
  engine releases those pages), only marked moving until the push ends (``unpin`` leaves it until then).
- the grant (``GenGrant``): one lease, from the stage on, over the staged range's main copies and its copies at the
  target (those there already and the staged ones). While it is open, eviction, demotion, flips and drops skip both
  (the lease rule); only a loss takes them. ``grant`` makes one without staging, or extends one to the main copies of
  [0, k) (a generation server's admission, an early release past the staged range); ``open_grant`` starts its
  deadline (PolicyConfig.gen_land_deadline_s); ``settle_grant`` ends it (the generation server's terminal report, the
  request's end); the tick ends those past their deadline or whose lease ran out (``grants_ended``, for the caller).
- ``unpin``: a request's working copy of [a, b) at its location goes without an order (its engine released those
  pages: an early release); a main copy there stays.

None of it runs before a ``stage`` or a ``grant``: the directory's other paths see a move reason and a copy flag
they never meet."""
from __future__ import annotations

import collections

from .config import HOST
from .types import Lease, Move

#: the upper edges (ms) of the grant-life histogram (gen_land_grant_life_ms_le_<ms>; longer: _gt_ the last)
GRANT_LIFE_MS = (50, 100, 200, 300, 500, 750, 1000, 1500, 2000, 3000, 5000, 10000, 30000, 60000)


class GenGrant:
    """A request's gen-landing grant. `dst`: the host location its prefix is staged into (None: no staging); staging
    covers [a, b); main copies of [lo, hi) are leased. `moves`: its staging moves in flight (ids); `failed`: one was given
    up. `deadline`: None until it opens; `released`: its ctx released the prefix early; `ended`: why the tick ended it
    ("deadline", "lease"). `unheld`: the pieces (run, a, b, location) past the trie it reads through the P tier
    (gen_land_tier); its lease holds none of them. `t0`: when it was made (its life ends at ``settle_grant``)."""
    __slots__ = ("ref", "keys", "dst", "a", "b", "lo", "hi", "lease", "moves", "failed", "staged_bytes", "deadline",
                 "released", "retries", "ended", "unheld", "t0")

    def __init__(self, ref, keys, dst, a, lease):
        self.ref, self.keys, self.dst, self.lease = ref, keys, dst, lease
        self.a = self.b = self.lo = self.hi = a
        self.moves = set()
        self.unheld = []
        self.failed = False
        self.staged_bytes = 0.0  # bytes its staging moves made at dst
        self.deadline = None
        self.released = False
        self.retries = 0  # router retries of the request attached to it (same request id)
        self.ended = None
        self.t0 = lease.t


class Staging:
    """A mixin of ``Directory``: staging moves, staged copies and gen-landing grants."""

    def _init_staging(self):
        self.grants = {}  # request ref -> GenGrant
        self._stage_of = {}  # staging move id -> its grant
        self.grants_ended = []  # grants the tick ended (their deadline passed, or their lease ran out): the caller's

    def grant_of_move(self, move_id):
        """The grant a staging move in flight works for (None: another move, or its grant has ended)."""
        return self._stage_of.get(move_id)

    # ------------------------------------------------------------------ staging
    def stage(self, ref, keys, a, b, host, now=None, push=None):
        """Stage blocks [a, b) of `keys` into host location `host` for request `ref`. Returns (its grant, orders): the
        staging moves, and the drops / demotions that make room there. A request already staged keeps its grant (no
        move). The grant's `b` is where the staged range ends. `push`: a registered request (its ref here) whose working
        copy may be the source of a piece no host main copy can be staged from (None: none)."""
        self.calls["stage"] += 1
        if now is not None:
            self.now = now
        g = self.grants.get(ref)
        if g is not None:
            self.counters["stage_repeated"] += 1
            return g, []
        t = self.ls[host]
        g = self._new_grant(ref, keys, t, a)
        moves = []
        b = min(b, len(keys))
        b = min(b, self._match(keys, b)) if b > 0 else 0
        x = a
        if a < b and t.loc.kind == HOST and t.loc.exclusive is None and not t.loc.sealed and not t.lost:
            rq = self.reqs.get(push) if push is not None else None
            for r, lo, hi in sorted(self._path(self.index[keys[b - 1]], b), key=lambda seg: seg[1]):
                lo, hi = max(lo, a), min(hi, b)
                if lo >= hi:
                    continue
                x = self._stage_run(g, r, lo, hi, moves, rq)
                if x < hi:
                    break
        g.b = g.hi = max(a, x)
        out = []
        if moves:
            p, f, c = t.tight()
            f += t.outgoing
            if c and f < t.low_free(c):
                out = self._make_room(t, t.high_free(c) - f, pools={p})
        self.version += 1
        return g, self._settle(out) + moves

    def _stage_run(self, g, r, lo, hi, moves, rq=None):
        """Blocks [lo, hi) of run r for grant g: the copies at its target and the main copies elsewhere are leased, a
        staging move per piece that the target lacks, from its main copy, else from request rq's working copy (a push;
        rq None: none). Returns where the staged range ends (hi: all of it)."""
        t = g.dst
        cuts = {x for c in r.ext if c.a < hi and c.b > lo and (c.main or c.loc is t) for x in (c.a, c.b) if lo < x < hi}
        if rq is not None:  # (a push reads the working copy: its pins' ends cut too)
            cuts |= {x for pr, pa, pb, ps in rq.pins if pr is r and ps is rq.loc for x in (pa, pb) if lo < x < hi}
        pts = sorted({lo, hi} | cuts)
        pieces = []  # (x0, x1, a copy at the target, the main copy's location, a push from rq's location)
        end = hi
        why0 = None  # (why the piece before had no host source)
        for x0, x1 in zip(pts, pts[1:]):
            here = any(c.loc is t and c.a <= x0 and c.b >= x1 for c in r.ext)
            main = next((c.loc for c in r.ext if c.main and c.a <= x0 and c.b >= x1), None)
            push = False
            if main is None or not self._stage_source(main, t):
                why = ("gpu" if main is not None and main.loc.kind != HOST else
                       "passive" if main is not None and main.loc.passive and t.loc.passive else "other")
                if why != why0:
                    self.counters[f"stage_source_{why}"] += 1  # (per piece without a host source)
                why0 = why
                push = not here and rq is not None and self._pinned(rq, r, x0, x1)
                if main is None or rq is None or not (here or push):
                    end = x0
                    break
            else:
                why0 = None
            key = (here, main, push)
            if pieces and pieces[-1][2:] == key and pieces[-1][1] == x0:
                pieces[-1] = (pieces[-1][0], x1, *key)
            else:
                pieces.append((x0, x1, *key))
        for x0, x1, here, m, push in pieces:
            if here:
                self._grant_lease(g, r, x0, x1, t)
            else:
                src = rq.loc if push else m
                n = x1 - x0
                mv = Move(src.loc, t.loc, "fa", src.fa_bytes(n), "stage", run=r, a=x0, b=x1, id=next(self._ids),
                          t0=self.now)
                self._range_add(r, x0, x1, src, "moving", 1)  # (no outgoing bytes: the source copy stays)
                t.reserve_fa(n)
                self.moves[mv.id] = mv
                self._stage_of[mv.id] = g
                g.moves.add(mv.id)
                moves.append(mv)
                self.counters["stage_moves"] += 1
                self.counters["stage_moves_ctx_push" if push else "stage_moves_main"] += 1
            if m is not t and (self._stage_source(m, t) or (m.loc.readable and not m.loc.sliced and not m.lost)):
                self._grant_lease(g, r, x0, x1, m)  # (a main copy no move reads: leased where it can be read)
        self._merge(r)
        return end

    @staticmethod
    def _stage_source(m, t):
        """Whether a staging move into host t may read a main copy at m: a host other than t, readable, not lost, not
        sealed, and not passive when t is (between two passive hosts nobody moves the bytes)."""
        loc = m.loc
        return (m is t or (loc.kind == HOST and loc.readable and not m.lost and not loc.sealed
                           and not (loc.passive and t.loc.passive)))

    @staticmethod
    def _pinned(rq, r, x0, x1):
        """Whether request rq's pins at its location cover blocks [x0, x1) of run r: its working copy there."""
        x = x0
        for _, pa, pb, _ in sorted((e for e in rq.pins if e[0] is r and e[3] is rq.loc), key=lambda e: e[1]):
            if pa > x:
                break
            x = max(x, pb)
            if x >= x1:
                return True
        return x >= x1

    def _stage_complete(self, move, slots):
        """A staging move landed: staged copies at its target for the blocks still resident that the target lacks
        (held by the grant; none when the grant has ended); the main copy stays."""
        move.done = True
        self.moves.pop(move.id, None)
        src, dst = self.ls[move.src], self.ls[move.dst]
        r, a, b = move.run, move.a, move.b
        dst.landed_fa(b - a)
        self._range_add(r, a, b, src, "moving", -1)
        g = self._stage_of.pop(move.id, None)
        drops = []
        if g is not None:
            g.moves.discard(move.id)
            end = min(b, r.end) if r in self.lru_runs else a
            have = sorted((c.a, c.b) for c in r.ext if c.loc is dst and c.a < end and c.b > a)
            x, made = a, 0
            for ca, cb in have + [(end, end)]:
                if ca > x:
                    c = self._new_copy(r, x, ca, dst, False, slots=None if slots is None else slots[x - a:ca - a])
                    c.staged = True
                    self._grant_lease(g, r, x, ca, dst)
                    made += ca - x
                x = max(x, cb)
            g.staged_bytes += dst.fa_bytes(made)
            self.counters["staged_bytes"] += dst.fa_bytes(made)
        self._reap(r, a, b, drops, "read_done")
        self._merge(r)
        self.version += 1
        return self._settle(drops)

    def _stage_given_up(self, mv, drops, reason):
        """A staging move was given up (abort, a loss, move_deadline_s): its target's reservation goes, its grant
        notes the failure."""
        mv.done = True
        self.moves.pop(mv.id, None)
        self.ls[mv.dst].reserve_fa(mv.b - mv.a, -1)
        self._range_add(mv.run, mv.a, mv.b, self.ls[mv.src], "moving", -1)
        self._reap(mv.run, mv.a, mv.b, drops, reason)
        self._merge(mv.run)
        g = self._stage_of.pop(mv.id, None)
        if g is not None:
            g.moves.discard(mv.id)
            g.failed = True
        self.counters["stage_moves_given_up"] += 1

    # ------------------------------------------------------------------ grants
    def _new_grant(self, ref, keys, dst, a):
        self._lease_ids += 1
        lease = Lease(self._lease_ids, _Holder(ref, dst), [], None, [], self.now, grant=True)
        self.leases[lease.id] = lease
        g = self.grants[ref] = GenGrant(ref, keys, dst, a, lease)
        return g

    def _grant_lease(self, g, r, a, b, st):
        self._range_add(r, a, b, st, "leases", 1)
        g.lease.ranges.append((r, a, b, st))

    def grant(self, ref, keys, k, now=None):
        """The gen-landing grant of request `ref` over [0, k): its staging's grant, or a new one, extended to lease
        the main copies of [0, k) it does not hold yet (they stop at the first block without a readable main copy).
        Returns (grant, new)."""
        self.calls["grant"] += 1
        if now is not None:
            self.now = now
        g = self.grants.get(ref)
        new = g is None
        if new:
            g = self._new_grant(ref, keys, None, 0)
        want = k = min(k, len(g.keys))
        k = min(k, self._match(g.keys, k)) if k > 0 else 0
        if g.lo > 0 and k > 0:
            reach = self._lease_mains(g, 0, min(g.lo, k))
            if reach >= min(g.lo, k):
                g.lo = 0
        if g.lo == 0 and k > g.hi:
            g.hi = self._lease_mains(g, g.hi, k)
        if g.lo == 0 and want > g.hi:
            g.hi = self._lease_tier(g, g.hi, want)
        self.version += 1
        return g, new

    def _lease_tier(self, g, x, y):
        """Where the grant's reads of [x, y) past the trie stop (gen_land_tier: TierLand); here, at x."""
        return x

    def _lease_mains(self, g, x, y):
        """Lease the main copies of [x, y) of the grant's chain (readable; at its target, only outside the staged
        range, whose copies there it holds already); returns where they stop. A running request's copy at a gen read
        under the post-read counter (Location.read_counted) is leased and named in the lease's pins."""
        m = self._match(g.keys, y)
        if m <= x:
            return x
        segs = sorted(self._path(self.index[g.keys[m - 1]], m), key=lambda seg: seg[1])
        for r, lo, hi in segs:
            lo, hi = max(lo, x), min(hi, m)
            if lo >= hi:
                continue
            mains = sorted((c for c in r.ext if c.main and c.a < hi and c.b > lo), key=lambda c: c.a)
            pos = lo
            for c in mains:
                if c.a > pos or not c.loc.loc.readable or c.loc.loc.sliced or c.loc.lost:
                    return pos  # (a generation rank lands whole pages: it cannot gather head slices)
                counted = c.pins and c.loc.loc.read_counted  # (its read is granted under the running copy's hold)
                if c.pins and (c.loc.loc.read_pins or c.loc.loc.running_unread) and not counted:
                    self.counters["grant_cut_gen_running"] += 1  # (its engine may free them: no landing pins them)
                    return pos
                ca, cb = max(c.a, lo), min(c.b, hi)
                for pa, pb in ((ca, cb),) if c.loc is not g.dst else ((ca, min(cb, g.a)), (max(ca, g.b), cb)):
                    if pa < pb:
                        self._grant_lease(g, r, pa, pb, c.loc)
                        if counted:
                            g.lease.pins.setdefault(c.loc.loc, []).append((r, pa, pb))
                            self.counters["grant_gen_running_blocks"] += pb - pa
                pos = cb
            self._merge(r)
            if pos < hi:
                return pos
        return m

    def grant_stop(self, g, k, ref=None):
        """(a short GEN_ADMIT's diagnostics) (x, why): x, the first block of [0, k) grant ``g`` leases no main copy of,
        and what holds it: "gap" (no copy the directory knows), "lost", "unreadable", "sliced" (its main copy's
        location), "running" (a running request's copy its engine may free), what ``_stop_unindexed`` says of a block
        outside the index; "refused" when the leases reach k (a read the plan could not grant). Request ``ref``."""
        x = 0 if g.lo > 0 else min(g.hi, k)
        if x >= k:
            return x, "refused"
        if self._match(g.keys, x + 1) <= x:
            return x, self._stop_unindexed(g.keys, x, ref)
        c = next((c for c in self.index[g.keys[x]].ext if c.main and c.a <= x < c.b), None)
        return x, ("gap" if c is None else "lost" if c.loc.lost else "unreadable" if not c.loc.loc.readable else
                   "sliced" if c.loc.loc.sliced else "running" if c.pins else "refused")

    def _stop_unindexed(self, keys, x, ref):
        """grant_stop of block x outside the index: nothing the directory knows holds it (the P tier's says more)."""
        return "gap"

    def open_grant(self, ref, now, released=False):
        """The grant of request `ref` opens: its deadline starts (once); `released`: its ctx released the prefix."""
        g = self.grants.get(ref)
        if g is None:
            return None
        if g.deadline is None:
            g.deadline = now + self.pc.gen_land_deadline_s
            g.lease.t = now
        g.released = g.released or released
        return g

    def settle_grant(self, ref, now=None):
        """The grant of request `ref` ends: its lease goes (the staged copies with it, reclaimed at once); a staging
        move still in flight makes no copy when it lands. Counts its life from its making to `now` (only read for
        that; None: the directory's clock) as gen_land_grant_life_ms (its sum) and gen_land_grant_life_ms_le_<ms>
        (gt_ the last edge: GRANT_LIFE_MS). Returns the orders."""
        g = self.grants.pop(ref, None)
        if g is None:
            return []
        for mid in g.moves:
            self._stage_of.pop(mid, None)
        g.moves.clear()
        c, ms = self.counters, ((self.now if now is None else now) - g.t0) * 1e3
        c["grants_settled"] += 1
        c["gen_land_grant_life_ms"] += ms
        c["gen_land_grant_life_ms_" + next((f"le_{x}" for x in GRANT_LIFE_MS if ms <= x),
                                           f"gt_{GRANT_LIFE_MS[-1]}")] += 1
        return self.release(g.lease)

    def _end_grants(self, now):
        """Tick: grants past their deadline, or whose lease the lease time-out ended, end (``grants_ended``)."""
        out = []
        for g in list(self.grants.values()):
            why = "lease" if g.lease.released else "deadline" if g.deadline is not None and now >= g.deadline else None
            if why:
                g.ended = why
                self.counters[f"grants_ended_{why}"] += 1
                out += self.settle_grant(g.ref, now)
                self.grants_ended.append(g)
        return out

    def unpin(self, req_ref, a, b, location, mains=False):
        """Request `req_ref`'s engine at `location` released its pages of blocks [a, b) (an early release): its
        working copy of them there goes, and its drop names pages the engine holds no more (the caller sends it to
        nobody). A main copy there stays, at rest; with `mains`, a main copy there of what the request held that
        nobody else holds goes too, as drop_location takes a lost main copy: to a copy that survives (whatever
        lost_main_handover says: its engine freed them), else its chain is cut there. Nothing when the request is
        elsewhere by now. Returns the orders."""
        self.calls["unpin"] += 1
        rq = self.reqs.get(req_ref)
        if rq is None or a >= b or rq.loc is not self.ls[location]:
            return []
        st, keep, drops, freed = rq.loc, [], [], collections.defaultdict(list)
        for r, x, y, s in rq.pins:
            if s is not st or y <= a or x >= b:
                keep.append((r, x, y, s))
                continue
            lo, hi = max(x, a), min(y, b)
            self._range_add(r, lo, hi, s, "pins", -1)
            keep += [(r, x, lo, s)] * (x < lo) + [(r, hi, y, s)] * (hi < y)
            for c in [c for c in r.ext if c.loc is s and not c.main and not c.secondary and not c.busy()
                      and c.a < hi and c.b > lo]:
                self._remove_copy(r, c, drops, "prefix_released")
            self._merge(r)
            freed[r].append((lo, hi))
        rq.pins = keep
        self.version += 1
        out = self._settle(drops)
        if mains:
            out += self._drop_freed_mains(location, st, freed, req_ref)
        return out

    def release_prefill(self, req_ref, location, n, now=None, mains=False):
        """Request `req_ref`'s engine at ctx `location` ended its prefill and freed its pages of blocks [0, n) (a hit
        prefix its gen lands from its source); the rest of its pages it hands to its gen. Nothing of it stays here:
        its pins at the ctx go (unpin; [0, n) with `mains`), it computes no more (in-flight dedupe). Its prefill is
        not published: its gen's claim registers the chain. Returns the orders."""
        rq = self.reqs.get(req_ref)
        if rq is None or rq.loc is not self.ls[location]:
            return []
        if now is not None:
            self.now = now
        out = self.unpin(req_ref, 0, n, location, mains=mains) + self.unpin(req_ref, n, len(rq.keys), location)
        if rq.first is not None:
            self._uninflight(rq)
        rq.later = None
        if self._mx is not None:
            self._mx.publish_fa(req_ref, rq.loc)
        return out

    def _drop_freed_mains(self, location, st, freed, req_ref=None):
        """(unpin with mains) The main copies at st in `freed` ({run: [(lo, hi)]}) that nobody holds go."""
        span = {}  # (id of such a copy: its freed ranges, merged, within it)
        for r, ranges in freed.items():
            merged = []
            for lo, hi in sorted(ranges):
                if merged and lo <= merged[-1][1]:
                    merged[-1][1] = max(merged[-1][1], hi)
                else:
                    merged.append([lo, hi])
            for c in r.ext:
                if c.loc is st and c.main and not c.busy():
                    cut = [(max(lo, c.a), min(hi, c.b)) for lo, hi in merged if lo < c.b and hi > c.a]
                    if cut:
                        span[id(c)] = cut
        if not span:
            return []
        self.counters["unpin_freed_main_blocks"] += sum(b - a for cut in span.values() for a, b in cut)

        def lost(c):
            cut = span.get(id(c))
            if cut is None:
                return False
            if cut == [(c.a, c.b)]:
                return True
            m = [False] * (c.b - c.a)
            for a, b in cut:
                m[a - c.a:b - c.a] = [True] * (b - a)
            return m

        orders, _, _ = self.drop_location(location, lost, runs=list(freed), reason="prefix_released", handover=True)
        return orders

    def _check_grants(self):
        """check(): every grant's lease is open and a grant's; its staging moves are in flight; a staged copy is
        never a main or a secondary copy, a grant holds it, and it rests at a grant's target."""
        for ref, g in self.grants.items():
            assert g.ref == ref and g.lease.grant and not g.lease.released and self.leases.get(g.lease.id) is g.lease, g
            for mid in g.moves:
                assert self._stage_of.get(mid) is g and self.moves.get(mid) is not None, (ref, mid)
                assert self.moves[mid].reason == "stage", (ref, mid)
        for mid, g in self._stage_of.items():
            assert mid in g.moves and self.grants.get(g.ref) is g, mid
        targets = {g.dst for g in self.grants.values()}
        for r in self.lru_runs:
            for c in r.ext:
                if c.staged:
                    assert not c.main and not c.secondary and c.leases and c.loc in targets, ("staged copy", r, c)


class _Holder:
    """What a grant's lease names as its holder: its request's ref, at its target (a lease's ``req``)."""
    __slots__ = ("ref", "loc", "planned", "lease")

    def __init__(self, ref, loc):
        self.ref, self.loc, self.planned, self.lease = ref, loc, None, None
