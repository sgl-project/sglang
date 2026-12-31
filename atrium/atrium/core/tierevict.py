# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Chain eviction into the prefill HBM tier (PolicyConfig.ctx_tier_evict).

A host's ordinary capacity drop runs exactly as with the tier off. Each host extent it drops keeps its slots in a
detached entry instead of going back to the host: the directory counts those bytes free, the host holds them (LocState
tier_held) while the extent is copied into the lowest-value place in all P HBM. A victim worth less than every P page
drops at once. Every other victim's copy starts when it is chosen, into its target's free pages and then its pages
ranked at or below the victim; it waits for nothing. A landed copy is the entry's main at the victim's value; its host
copy stays until a write needs the slots. A write that needs
room takes it in the same call (_settle), backups before unique copies: landed copies, then the backup classes
host_pool_order drops first (by default the secondary copies of runs with no main copy on a gen GPU, secondary
snapshots, a gen's flip sources), oldest first in each, then the victims not landed: queued ones in the order they
were chosen, then copies in flight, newest first. Nothing waits for P room and no write waits for the tier. A request
whose engine adopts landed pages at its pick (tier_adopt) keeps their host copies held until it publishes those blocks:
there they become secondary copies of its run, as the tier off keeps a host copy that a request loaded; its end gives
back what it did not publish. With one_pool_lru a writer's own unit going at its gen (OnePool._op_here) is a victim
from there: its copy starts at once or it drops, and its pages go back when the copy lands.
"""
from __future__ import annotations

import math
from collections import OrderedDict

from .config import GEN, GPU, HOST
from .directory import Directory, _slice
from .poolorder import POOL_ORDERS
from .staging import Staging
from .tierpolicy import TierPolicy
from .tierrank import ChainRun
from .tierrequests import TierRequests
from .tierrescue import TierRescue
from .types import Copy, Drop, Lease, Move


def _by_id(st):
    return st.loc.id


def _minus(span, ranges):
    """The parts of block range ``span`` that no range of ``ranges`` covers, in order."""
    x, y = span
    left = []
    for a, b in sorted(ranges):
        if a > x:
            left.append((x, min(a, y)))
        x = max(x, b)
        if x >= y:
            return left
    return left + [(x, y)]


def _overlap(span, ranges):
    """Blocks of ``span`` that some range of ``ranges`` covers."""
    return span[1] - span[0] - sum(b - a for a, b in _minus(span, ranges))


def _within(span, ranges):
    """The parts of block range ``span`` that ``ranges`` cover, merged, in order."""
    return _minus(span, _minus(span, ranges))


_REFUSED = {"value": "lower_value", "native": "failed_no_page"}  # (a refused victim's count)
_OUTCOME = {"value": "lower_value"}  # (tier_timing: a refused victim's outcome, else failed)


class TierEvict:
    """Installed over TierChain (ctx_tier_evict); the tier-off and other tier paths keep their methods."""

    def _init_evict(self):
        self._tier_queue = OrderedDict()  # queued victim -> its host, in the order victims were chosen
        self._evict_queued = self._evict_inflight = 0  # blocks of the queued victims, of the copies in flight
        self._evict_head = {}  # a piece split off a victim (in flight) -> that victim (its key in tier_victims)
        self._evict_adopted = {}  # request -> [(entry, host, a, b)]: adopted ranges whose host copies wait for it
        self._evict_adopting = None  # (tier_adopt: the adopting request, during its drop_local)
        self._adopting, self._adopted_at = None, {}  # (tier_adopt) request -> the chain ranges it adopted
        self._adopted_copies = {}  # (tier_adopt) request -> [(entry, a, b, SIDs)]: the P main copies it took
        self._evict_gens = frozenset(st for st in self.states if st.loc.kind == GPU and st.loc.role == GEN)
        self._evict_plain = self._evict_flip = 0  # hosts' secondary blocks: of tier_plain runs, of flip sources
        self._evict_age = 0  # (the last tier_kept / tier_plain value: their ages, oldest first in each)
        self._evict_note = self._evict_born = None  # (tier_timing) the timer's note(kind, seconds); victim -> chosen at
        full, _, first = POOL_ORDERS[self.pc.host_pool_order]  # (the backup classes' order: host_pool_order's)
        self._evict_first, self._evict_order = first, tuple(c for c in full if c != "main")
        self._evict_at, lru = None, self.pc.one_pool and self.pc.one_pool_lru  # (_op_drop: the writer, for _drop_unit)
        for st in self.states:
            if st.loc.kind == HOST or lru and st in self._evict_gens:
                st.sink = self._grew  # (a host or gen whose occupancy grew takes its tier-held slots back: _settle)
            if st.loc.kind == HOST:
                st.tier_plain = OrderedDict()

    # ------------------------------------------------------------------ victims
    def _op_drop(self, st, g):
        """OnePool._op_drop; the writer's unit is a victim from gen st too, as the pool's unit would have been."""
        self._evict_at = st
        return self._drop_unit(g, "capacity")

    def _drop_unit(self, u, reason):
        gen, self._evict_at = self._evict_at, None
        if reason != "capacity" or u.kind != "tail":
            return Directory._drop_unit(self, u, reason)
        run = u.run
        mains = {(c.loc.loc, max(c.a, u.a), c.b): c.loc for c in run.ext
                 if c.main and (c.loc.loc.kind == HOST or c.loc is gen) and c.b > u.a}
        if not mains:
            return Directory._drop_unit(self, u, reason)
        keys = {k: run.keys[k[1] - run.pos0:k[2] - run.pos0] for k in mains}
        policy, last_use, home = self._chain_policy(u), run.last_use, run.home
        out, queued = [], False
        for o in Directory._drop_unit(self, u, reason):
            st = mains.get((o.loc, o.a, o.b)) if o.kind == "fa" and o.run is run else None
            if st is None:
                out.append(o)
                continue
            r = ChainRun(o.a, list(keys[o.loc, o.a, o.b]), last_use, next(self._tier_ids), policy)
            r.home = home
            r.ext.append(Copy(o.a, o.b, st, False, slots=o.slots))
            n = o.b - o.a
            self._evict_count("chosen", n)
            if st is gen:
                self._evict_gen(r, st, o, out)
                continue
            if self._chain_target(r, self.now, st, 1)[0] is None:
                self._evict_count(_REFUSED[self._chain_refusal], n)
                if self._evict_note is not None:
                    self._evict_note("life_" + _OUTCOME.get(self._chain_refusal, "failed"), 0.0)
                out.append(o)
                continue
            if self._evict_born is not None:
                self._evict_born[r] = self.now
            st.tier_held += o.nbytes
            st.tier_wait += o.nbytes
            self._grew.add(st)  # (a host still over its capacity gives held slots back at this call's settle)
            st.tier_queued[r] = None
            st.tier_victims[r] = {}
            self._tier_queue[r] = st
            self._evict_new(r)
            self._evict_queued += n
            queued = True
        if queued:
            self._evict_drain(self.now, out)
        return out

    def _evict_gen(self, r, st, o, out):
        """Victim r at gen st (o: its Drop): the copy of its first blocks starts now, as many as its target's room
        takes (its free pages, then its pages ranked at or below r), and the rest drops; all of it drops when no P has
        a page at or below it. As a host's victim, it waits for nothing."""
        n = r.end - r.pos0
        t, room = self._chain_target(r, self.now, st, n)
        if t is None:
            self._evict_count(_REFUSED[self._chain_refusal], n)
            if self._evict_note is not None:
                self._evict_note("life_" + _OUTCOME.get(self._chain_refusal, "failed"), 0.0)
            out.append(o)
            return
        k = min(n, room)
        if self._evict_born is not None:
            self._evict_born[r] = self.now
        st.tier_held, st.tier_wait, st.tier_victims[r] = st.tier_held + o.nbytes, st.tier_wait + o.nbytes, {}
        self._grew.add(st)
        if k < n:
            self._evict_count("gen_rest_dropped", self._evict_take(r, st, n - k, out, "failed"))
            del r.keys[k:]
        self._evict_count("chosen_at_gen", k)
        self._evict_plan(r, st, t, self.now, out)

    def _evict_drain(self, now, out):
        """Start the queued victims' copies, in the order they were chosen, each at once: into its target's room (its
        free pages, then its pages ranked at or below the victim), the rest of a longer victim to the next target. A
        victim (or its rest) worth less than every P page by now drops; nothing waits."""
        q = self._tier_queue
        while q:
            r, st = next(iter(q.items()))
            n = r.end - r.pos0
            t, room = self._chain_target(r, now, st, n)
            if t is None:
                self._evict_unqueue(r, st)
                self._evict_gone(r, st)
                self._evict_count(_REFUSED[self._chain_refusal], n)
                self._evict_release(r, st, out, _OUTCOME.get(self._chain_refusal, "failed"))
                continue
            k = min(n, room)
            if k < n:
                r = self._evict_split(r, k)
            else:
                self._evict_unqueue(r, st)
            self._evict_plan(r, st, t, now, out)

    def _evict_unqueue(self, r, st):
        del self._tier_queue[r]
        del st.tier_queued[r]
        self._evict_queued -= r.end - r.pos0

    def _evict_gone(self, r, st):
        """Victim (or split piece) r at st is neither queued nor in flight any more: its chosen victim leaves
        tier_victims once no piece of it is left."""
        v = self._evict_head.pop(r, r)
        heads = st.tier_victims[v]
        if v is not r:
            del heads[r]
        if not heads and v not in st.tier_queued and v not in st.tier_flying:
            del st.tier_victims[v]

    def _evict_split(self, r, k):
        """The first k blocks of queued victim r as a victim of their own (its copy starts now); r keeps its place."""
        c = r.ext[0]
        head = ChainRun(r.pos0, r.keys[:k], r.last_use, next(self._tier_ids), r.policy)
        head.home = r.home
        head.ext.append(Copy(c.a, c.a + k, c.loc, False, slots=_slice(c.slots, 0, k)))
        c.loc.tier_victims[r][head] = None
        self._evict_head[head] = r
        c.a, c.slots = c.a + k, _slice(c.slots, k, None)
        r.pos0 += k
        del r.keys[:k]
        self._evict_queued -= k
        if self._evict_born is not None:
            self._evict_born[head] = self._evict_born[r]
        return head

    def _evict_plan(self, r, st, t, now, out):
        n = r.end - r.pos0
        r.ext[0].moving = 1
        t.reserve_fa(n)
        mv = Move(st.loc, t.loc, "fa", st.fa_bytes(n), "demote", run=r, a=r.pos0, b=r.end, id=next(self._tier_ids),
                  t0=now)
        mv.tier_chain = True
        mv.tier_value = self._chain_priority(r, now)
        self.moves[mv.id] = self._tier_pending[mv.id] = mv
        st.tier_flying[r] = mv
        self._evict_inflight += n
        if self._evict_note is not None:
            self._evict_note("queue_wait", now - self._evict_born[r])
        out.append(mv)

    def _evict_release(self, r, st, out, why, which=None):
        """r's host copies at st (``which`` of them) go back to the host: a Drop of their slots. Their blocks. ``why``:
        the victim's outcome (landed, overwritten_queued, overwritten_inflight, lower_value, failed) for tier_timing.
        A landed entry's blocks no P main copy holds (promoted: _tier_drop_ranges) leave the tier's index with them."""
        n, gone = 0, []
        for c in [c for c in r.ext if c.loc is st and (which is None or which(c))]:
            self._pin_main(c, -1)  # (a promoted copy a read names: that read fails its check)
            r.ext.remove(c)
            nb = st.fa_bytes(c.b - c.a)
            st.tier_held -= nb
            if r not in self._tier_entries:  # (a victim not landed yet)
                st.tier_wait -= nb
            else:
                gone.append((c.a, c.b))
            n += c.b - c.a
            out.append(Drop(st.loc, "fa", nb, "tier", c.a, c.b, slots=c.slots, run=r))
        if gone:
            self._evict_unpromote(r, st, gone)
        if self._evict_born is not None and n:
            self._evict_timed(r, st, why)
        return n

    def _evict_unpromote(self, r, st, gone):
        """Host copies of landed entry r at st went (block ranges ``gone``): the blocks of them no P main copy holds
        leave the tier's index, the holders naming them there let them go, and r goes once nothing of it is left."""
        mains = [(c.a, c.b) for c in r.ext if c.main and c.loc.tier]
        left = [s for g in gone for s in _minus(g, mains)]
        if not left:
            return
        ix = self._tier_index
        for x, y in left:
            for k in r.keys[x - r.pos0:y - r.pos0]:
                if ix.get(k) is r:
                    del ix[k]
        for h in list(self._tier_holders.get(r, ())):
            named = self._tier_named(h)
            if named is not None:
                held = [(rr, u, v, s) for rr, a, b, s in named
                        for u, v in (_minus((a, b), left) if rr is r and s is st else ((a, b),))]
                if isinstance(h, Lease):
                    h.ranges = held
                else:
                    h.pins = held
            self._tier_unhold(h)
        if not r.ext:
            self._tier_entries.pop(r, None)
        self.version += 1

    def _evict_timed(self, r, st, why):
        self._evict_note("life_" + why, self.now - self._evict_born[r])
        if not any(c.loc is st for c in r.ext):
            del self._evict_born[r]

    def _reap(self, run, a, b, drops, reason):
        """Directory._reap; a landed entry's host copy stays held after its last reader (a write takes it: _settle)."""
        if run not in self._tier_entries:
            return Directory._reap(self, run, a, b, drops, reason)
        for c in [c for c in run.ext if not c.main and not c.busy() and c.a < b and c.b > a
                  and run not in c.loc.tier_kept]:
            self._remove_copy(run, c, drops, reason)

    def _evict_take(self, r, st, m, out, why):
        """Release up to m blocks of r's host copies at st, its last blocks first. Their number."""
        cut = max(c.b for c in r.ext if c.loc is st) - m
        if cut > min(c.a for c in r.ext if c.loc is st):
            self._split(r, cut)
            return self._evict_release(r, st, out, why, lambda c: c.a >= cut)
        return self._evict_release(r, st, out, why)

    def _evict_overwrite(self, r, st, mv, need, out):
        """A write needs ``need`` of copy mv's held slots while it is in flight: a longer copy gives only its last
        blocks and the rest still land (the pull's pages past mv.b go back when it lands: service/ctxtier.py), else the
        copy ends."""
        if need >= mv.b - mv.a:
            return self._tier_abort(mv, out, "overwritten")
        n = self._evict_take(r, st, need, out, "overwritten_inflight")
        del r.keys[len(r.keys) - n:]
        mv.b -= n
        mv.nbytes = st.fa_bytes(mv.b - mv.a)
        self.ls[mv.dst].reserve_fa(n, -1)
        self._evict_inflight -= n
        self._evict_count("overwritten_inflight", n)

    def _evict_count(self, what, n):
        self.counters["tier_evict_" + what + "_blocks"] += n
        self.counters["tier_evict_" + what + "_bytes"] += n * self.cfg.fa_block_bytes

    def _evict_queue_position(self, r):
        """(--stats-detail) A queued victim a write overwrites: the blocks queued ahead of it (all hosts), counted in
        power-of-two buckets, ``tier_overwritten_queued_ahead_le_<2^k>`` (``_0``: it was next to start)."""
        ahead = 0
        for v in self._tier_queue:
            if v is r:
                break
            ahead += v.end - v.pos0
        self.counters["tier_overwritten_queued_ahead_le_" + str(1 << max(0, ahead - 1).bit_length() if ahead else 0)] += 1

    # ------------------------------------------------------------------ a write takes the held slots back
    def _settle(self, out):
        """Directory._settle, a host's tier-held slots taken back first wherever its occupancy grew past them. A main unit
        dropped here (host_pool) makes other locations grow: the hosts its victims rest at, the P's their copies go to.
        They are settled in this call too, the lowest id first. It ends: a location comes in only when main blocks become
        a victim's or a victim's copy starts, and nothing here makes main blocks at a host or queues a victim again."""
        self._respill_wake()
        if self._failed:
            self._failed.clear()
        self._ops = 0
        g = self._grew
        while g:
            st = min(g, key=_by_id) if len(g) > 1 else next(iter(g))
            if st.tier_held:
                self._evict_reclaim(st, out)
            if (st.secondary_runs or st.secondary_snaps) and st.over() > 0 and not self._private(st):
                self._reclaim(st, out)
            g.discard(st)  # (what it grew by meanwhile is settled: both steps go by its occupancy now)
        return out

    def _evict_reclaim(self, st, out, victims=True):
        """Take st's slots back while they are short, backups before unique copies: landed copies (oldest first),
        then the backup classes host_pool_order drops first (by default plain secondary copies, secondary snapshots, a
        gen's flip sources; oldest first in each), then (`victims`) the victims not landed: queued ones in the order
        they were chosen, then copies in flight, newest first. The order's other classes go once no slot is held
        (_reclaim): the victims are main units it chose already. O(1) each; a landed or queued victim gives only the blocks needed, its last ones."""
        bpb, own = max(b for _, b in st.fa_pools), not self._private(st) and st.pool is None  # (a pool drops those)
        while st.tier_held and (x := st.over_evict()) > 0:
            need = math.ceil(x / bpb)
            if (r := self._evict_pick(st.tier_kept)) is not None:
                self._evict_count("secondary_overwritten", self._evict_take(r, st, need, out, "landed"))
                if not any(c.loc is st for c in r.ext):
                    del st.tier_kept[r]
                continue
            b = self._evict_backup(st, self._evict_first, out) if own else None
            if b is not None:
                b(x)
            elif victims and (r := self._evict_pick(st.tier_queued)) is not None:
                # (before any copy in flight: that one soon leaves a backup here, and cutting it wastes its link time)
                younger = next(iter(st.tier_victims)) is not r  # (an older victim is wholly in flight)
                if self._evict_note is not None:
                    self._evict_queue_position(r)
                if need >= r.end - r.pos0:
                    self._evict_unqueue(r, st)
                    self._evict_gone(r, st)
                    n = self._evict_release(r, st, out, "overwritten_queued")
                else:
                    n = self._evict_take(r, st, need, out, "overwritten_queued")
                    del r.keys[len(r.keys) - n:]
                    self._evict_queued -= n
                self._evict_count("overwritten_queued", n)
                if younger:
                    self._evict_count("overwritten_queued_younger", n)
            elif victims and (r := self._evict_pick(st.tier_flying, True)) is not None:
                self._evict_overwrite(r, st, st.tier_flying[r], need, out)
            else:
                return

    def _evict_pick(self, runs, newest=False):
        """The run of ``runs`` (oldest first) a write takes slots of next: the oldest (`newest`: the newest); None."""
        return next(reversed(runs) if newest else iter(runs), None)

    def _evict_new(self, r):
        """Victim r was chosen and queued (gen_land_tier: TierLand indexes it)."""

    def _reclaim(self, st, drops, over=None):
        """Directory._reclaim; a host drops its backups in host_pool_order's classes (by default the secondary copies
        of runs with no main copy on a gen GPU, its secondary snapshots, a gen's flip sources), oldest first in each.
        O(1) each."""
        if st.tier_plain is None:
            return Directory._reclaim(self, st, drops, over)
        over = st.over() if over is None else over
        for cls in self._evict_order:
            while over > 0 and (b := self._evict_backup(st, (cls,), drops)) is not None:
                over = b(over)
        return over

    def _evict_backup(self, st, classes, out):
        """Drop(over) -> over left of the oldest backup at host st in the first of `classes` holding one, or None.
        Plain copies go first in every order, so with none left a secondary run is a flip source."""
        for cls in classes:
            if cls == "plain" and st.tier_plain:
                run = next(iter(st.tier_plain))
                return lambda x: self._evict_secondaries(st, run, x, out, "other_secondary")
            if cls == "ssnap" and st.secondary_snaps:
                return lambda x: x - self._evict_snap(st, out)
            if cls == "flip" and st.secondary_runs and not st.tier_plain:
                run = next(iter(st.secondary_runs))
                return lambda x: self._evict_secondaries(st, run, x, out, "flip_source")
        return None

    def _evict_snap(self, st, drops):
        sn = next(iter(st.secondary_snaps))
        self.counters["tier_evict_reclaim_other_secondary_bytes"] += sn.total
        self._drop_snap(sn, "reclaim", drops)
        return sn.total

    def _evict_secondaries(self, st, run, over, drops, what):
        n = 0
        for c in [c for c in run.ext if c.loc is st and c.secondary]:
            n += c.b - c.a
            self._remove_copy(run, c, drops, "reclaim")
        self._evict_count("reclaim_" + what, n)
        return over - st.fa_bytes(n)

    def _secondary_delta(self, run, st, n):
        """Directory._secondary_delta; a host keeps its runs with no main copy on a gen GPU apart (tier_plain)."""
        Directory._secondary_delta(self, run, st, n)
        plain = st.tier_plain
        if plain is None:
            return
        if run in plain:
            self._evict_plain += n
            if n > 0:
                plain[run] = self._evict_age = self._evict_age + 1
                plain.move_to_end(run)
            elif st not in run.secondary_at:
                del plain[run]
        elif n > 0 and not any(t in self._evict_gens for t in run.locs):
            plain[run] = self._evict_age = self._evict_age + 1
            self._evict_plain += n
        else:
            self._evict_flip += n

    def _main_delta(self, run, st, n):
        """TierRescue._main_delta; a run's first main copy on a gen GPU makes its host secondary copies a flip source's,
        and its last one makes them other secondary copies again (the newest)."""
        if st not in self._evict_gens or not run.secondary_at:
            return TierRescue._main_delta(self, run, st, n)
        was = st in run.locs
        TierRescue._main_delta(self, run, st, n)
        if was is (st in run.locs) or any(t in self._evict_gens and t is not st for t in run.locs):
            return
        for h, k in run.secondary_at.items():
            if h.tier_plain is None:
                continue
            if was:
                h.tier_plain[run] = self._evict_age = self._evict_age + 1
            else:
                del h.tier_plain[run]
            k = k if was else -k
            self._evict_plain += k
            self._evict_flip -= k

    def set_capacity(self, location, capacity):
        """Directory.set_capacity (which returns nothing); a host whose new capacity leaves its tier-held slots short
        gives them back now, so a write routed next finds them. Returns those Drops: the caller routes them at once."""
        Directory.set_capacity(self, location, capacity)
        st, out = self.ls[location], []
        if st.tier_held:
            self._evict_reclaim(st, out)
        return out

    # ------------------------------------------------------------------ landing, failure
    def tier_cancel(self, move_id, now=None, reason="cancel"):
        """Void a pending copy (its pull failed, or its destination pages went): its victim's host slots go back.
        Returns the orders."""
        if now is not None:
            self.now = now
        out = []
        mv = self._tier_pending.get(move_id)
        if mv is not None:
            self._tier_abort(mv, out, reason)
        return out

    def _tier_complete(self, mv, slots):
        """The copy landed: it is the entry's main at the victim's value; a host copy stays (tier_kept)."""
        r, t, st = mv.run, self.ls[mv.dst], self.ls[mv.src]
        self._end_copy(mv, "landed")
        t.landed_fa(mv.b - mv.a)
        for c in r.ext:
            c.moving = 0
        out = []
        if st.tier_flying.pop(r, None) is not None:
            self._evict_gone(r, st)
            if st.loc.kind != HOST:  # (a gen's pages go back once their copy landed: _evict_gen)
                self._evict_release(r, st, out, "landed")
            else:
                st.tier_kept[r] = self._evict_age = self._evict_age + 1
                st.tier_wait -= mv.nbytes  # (its host copy's bytes: _evict_overwrite keeps them equal)
        self._tier_entries[r] = None
        self._new_copy(r, mv.a, mv.b, t, True, slots=slots)
        self._tier_landed(mv, t)
        if self.pc.tier_second_first:
            self.tier_seconds(r.keys, 0, len(r.keys), r.pos0)  # (an older entry of its blocks: none reads it again)
            if r.keys[-1] in self.index:  # (published again while it flew)
                self._tier_second(r)
        self._tier_index.update((k, r) for k in r.keys)
        if self._evict_note is not None:
            self._evict_note("move_landed", self.now - mv.t0)
            self.counters["tier_evict_landed_bytes_from_" + st.loc.name] += mv.nbytes
        r.completed_at = self.now
        r.advertised = mv.tier_value
        self.version += 1
        return self._settle(out)

    def _tier_abort(self, mv, out, reason):
        if mv.id not in self._tier_pending:
            return
        r, t, st = mv.run, self.ls[mv.dst], self.ls[mv.src]
        self._end_copy(mv, "overwritten_inflight" if reason == "overwritten" else "failed_" + reason)
        t.reserve_fa(mv.b - mv.a, -1)
        if self._evict_note is not None:
            self._evict_note("move_aborted", self.now - mv.t0)
        if st.tier_flying.pop(r, None) is not None:
            self._evict_gone(r, st)
            self._evict_release(r, st, out, "overwritten_inflight" if reason == "overwritten" else "failed")
        self.version += 1

    def _end_copy(self, mv, what):
        if self._mx is not None:
            born = None if self._evict_born is None else self._evict_born.get(mv.run)
            self._mx.tier_copy(mv, mv.t0 if born is None else born, what == "landed")
        del self._tier_pending[mv.id]
        self.moves.pop(mv.id, None)
        mv.done = True
        self._evict_inflight -= mv.b - mv.a
        if what is not None:  # (None: its victim is queued again, no outcome yet: tierrequeue.py)
            self._evict_count(what, mv.b - mv.a)

    def _tier_unindexed(self, r, c):
        """TierRescue._tier_unindexed; a P main copy's blocks that r's kept host copy holds stay indexed (promoted),
        but for an adopting request (tier_adopt)."""
        if not c.loc.tier or self._adopting is not None:
            return ((c.a, c.b),)
        return _minus((c.a, c.b), [(o.a, o.b) for o in r.ext if r in o.loc.tier_kept])

    def _tier_drop_ranges(self, r, st, ranges, out, reason):
        """Ranges of landed entry r at st went. Where its P main copy went, its kept host copy is its main again
        (promoted, counted ``promoted``): still in the tier's index, read by a lookup, and kept until a write needs
        its slots, in the order the tier keeps them (_evict_reclaim). An adopting request (tier_adopt) holds it
        instead with host copies on, or else it goes (the request publishes those blocks)."""
        if st.tier and self._adopting is not None:
            self._adopted_at.setdefault(self._adopting, []).extend(ranges)
            self._adopted_copies.setdefault(self._adopting, []).extend(
                (r, x, y, _slice(c.slots, x - c.a, y - c.a)) for c in r.ext if c.loc is st and c.main
                for a, b in ranges for x, y in ((max(a, c.a), min(b, c.b)),) if x < y)
        h = next((c.loc for c in r.ext if c.loc.loc.kind == HOST), None)
        if st is not h:
            TierRescue._tier_drop_ranges(self, r, st, ranges, out, reason)
        if h is not None:
            for a, b in ranges:
                self._split(r, a)
                self._split(r, b)
            if st.tier and self._evict_adopting is not None:
                self._evict_adopted.setdefault(self._evict_adopting, []).extend((r, h, a, b) for a, b in ranges)
                return
            if st.tier and self._adopting is None and r in h.tier_kept:
                self._evict_count("promoted", sum(c.b - c.a for c in r.ext if c.loc is h and any(
                    a <= c.a and c.b <= b for a, b in ranges)))
                if not any(c.main and c.loc.tier for c in r.ext):
                    self._tier_entries.unrank(r)
                return
            n = self._evict_release(r, h, out, "landed", lambda c: any(a <= c.a and c.b <= b for a, b in ranges))
            if st.tier:
                self._evict_count("displaced_with_host_copy", n)
            if not any(c.loc is h for c in r.ext):
                h.tier_kept.pop(r, None)
        if not r.ext:
            self._tier_entries.pop(r, None)

    # ------------------------------------------------------------------ adoption
    def tier_adopt(self, location, slots, req_ref, now=None):
        """drop_local of the SIDs request req_ref's engine adopted at its pick. With host secondary copies, their
        entries' host copies stay held for it (their blocks are its pages now): its publish of those blocks makes them
        secondary copies of its run (publish_fa), its end gives back the rest (_end_request). Returns the orders."""
        if self.pc.copies and HOST in self.pc.copies_at:
            self._evict_adopting = req_ref
        self._adopting = req_ref
        try:
            return self.drop_local(location, slots, now)
        finally:
            self._evict_adopting = self._adopting = None

    def tier_repark(self, req_ref, location, rows, now=None):
        """(gen_land_tier) Request req_ref's P parked again at its prefill end the pages its pick adopted at tier
        location ``location``: (position, first SID, count) ``rows``, SIDs consecutive in each. Each block whose
        adoption took its entry's main copy there at that SID gets that copy back, offered, its host copy the entry's
        again (no longer held for the request: _evict_adopted), and is no longer the request's (_adopted_at); the
        entry's rank goes to the P at the next publication.
        Returns the SIDs of the blocks it cannot restore (another entry holds their key since, or the core had already
        dropped them): nothing names them, so the P drops them."""
        if now is not None:
            self.now = now
        t = self.ls[location]
        pieces, ix, lost = self._adopted_copies.pop(req_ref, ()), self._tier_sids[t], []
        for x0, s0, n in rows:
            done = [False] * n
            for r, a, b, sl in pieces:
                lo, hi = max(a, x0), min(b, x0 + n)
                keys = r.keys[lo - r.pos0:hi - r.pos0]
                if (lo >= hi or any(done[lo - x0:hi - x0]) or sl is None
                        or list(map(int, sl[lo - a:hi - a])) != list(range(s0 + lo - x0, s0 + hi - x0))
                        or any(c.loc is t and c.a < hi and c.b > lo for c in r.ext)
                        or any(self._tier_index.get(k, r) is not r for k in keys)):
                    continue
                self._tier_entries[r] = None
                c = self._new_copy(r, lo, hi, t, True, slots=sl[lo - a:hi - a], engine=True)
                c.offered = True
                self.offer_gen += 1
                t.offer_runs[r] = self.offer_gen
                ix.update(dict.fromkeys(range(s0 + lo - x0, s0 + hi - x0), r))
                self._tier_index.update(dict.fromkeys(keys, r))
                if self.pc.tier_second_first and not r.second and r.keys[-1] in self.index:
                    self._tier_second(r)  # (published elsewhere while its pages were the request's: _tier_complete)
                self._tier_plan_touched[r] = None
                held = self._evict_adopted.get(req_ref)
                if held:
                    self._evict_adopted[req_ref] = [(e, h, u, v) for e, h, x, y in held for u, v in (
                        ((x, y),) if e is not r else ((x, min(y, lo)), (max(x, hi), y))) if u < v]
                self._adopted_at[req_ref] = [(u, v) for x, y in self._adopted_at.get(req_ref, ())
                                             for u, v in ((x, min(y, lo)), (max(x, hi), y)) if u < v]
                done[lo - x0:hi - x0] = [True] * (hi - lo)
                self.counters["tier_reparked_blocks"] += hi - lo
            lost += [s0 + i for i, ok in enumerate(done) if not ok]
        self.counters["tier_repark_unmatched_blocks"] += len(lost)
        self.version += 1
        return lost

    def publish_fa(self, keys, a, b, location, slots=None, req=None, now=None):
        """TierRequests.publish_fa; where it adds blocks its request adopted, their held host copies become secondary
        copies of its run (counted secondary_made, as the tier off's _reap counts a loaded host copy)."""
        held = self._evict_adopted.pop(req, None) if self._evict_adopted and req is not None else None
        if held is None:
            return TierRequests.publish_fa(self, keys, a, b, location, slots, req, now)
        new = self._match(keys, min(b, len(keys)))
        out = TierRequests.publish_fa(self, keys, a, b, location, slots, req, now)
        end = self._match(keys, min(b, len(keys)))
        for r, h, lo, hi in held:
            for c in self._adopted_free(r, h, lo, hi):
                x, y = max(c.a, new), min(c.b, end)
                if x >= y:
                    continue
                self._split(r, x)
                self._split(r, y)
                c = next(c for c in r.ext if c.loc is h and c.a == x)
                r.ext.remove(c)
                nb = h.fa_bytes(y - x)
                h.tier_held -= nb
                for run, u, v in self._path(self.index[keys[y - 1]], y):  # (the runs of [x, y), last first)
                    u = max(u, x)
                    if u < v:
                        cn = self._new_copy(run, u, v, h, False, slots=_slice(c.slots, u - x, v - x))
                        self._secondary_on(run, cn)
                    if u == x:
                        break
                self.counters["secondary_made_bytes"] += nb
                self._evict_count("adopted_secondary", y - x)
                if self._evict_born is not None:
                    self._evict_timed(r, h, "landed")
                self._grew.add(h)  # (secondary copies only ever occupy free space: _settle)
        self._evict_unadopt(held, out)
        return self._settle(out)

    def release_prefill(self, req_ref, location, n, now=None, mains=False):
        """Staging.release_prefill; with `mains`, the request's adopted blocks of [0, n) whose host copies it holds,
        new to the chain, get their main copy there (their P pages are freed, as a P main copy's release hands it
        over: ``adopted_main``), in chain order; what is left waits for its claim's publish_fa. One settle, once all
        are there: it may drop them again."""
        rq, out = self.reqs.get(req_ref), []
        held = self._evict_adopted.get(req_ref) if mains and rq is not None and rq.loc is self.ls[location] else None
        for r, h, lo, hi in sorted(held or (), key=lambda e: e[2]):
            for c in sorted(self._adopted_free(r, h, lo, hi), key=lambda c: c.a):
                y = min(c.b, n)
                m = self._match(rq.keys, y)
                if not c.a <= m < y:
                    continue
                self._split(r, m)
                self._split(r, y)
                c = next(o for o in r.ext if o.loc is h and o.a == m)
                r.ext.remove(c)
                h.tier_held -= h.fa_bytes(y - m)
                out += TierRequests.publish_fa(self, rq.keys, m, y, h.loc, slots=c.slots, now=now, settle=False)
                if rq.loc.tier:  # (its tier is their home, as the request's own publish there makes it)
                    self._tier_home(self.index[rq.keys[y - 1]], rq.loc)
                self._evict_count("adopted_main", y - m)
                if self._evict_born is not None:
                    self._evict_timed(r, h, "landed")
            if not any(c.loc is h for c in r.ext):
                h.tier_kept.pop(r, None)
            if not r.ext:
                self._tier_entries.pop(r, None)
        return self._settle(out) + Staging.release_prefill(self, req_ref, location, n, now, mains)

    def _drop_freed_mains(self, location, st, freed, req_ref=None):
        """Staging._drop_freed_mains, counting of its freed main blocks those its request adopted from its P tier
        (``unpin_freed_main_adopted_blocks``), and those whose chain is cut there (no copy took the main role:
        ``unpin_cut_blocks``, of them adopted ``unpin_cut_adopted_blocks``)."""
        spans = [(r, u, v) for r, ranges in freed.items() for c in r.ext if c.loc is st and c.main and not c.busy()
                 for u, v in _within((c.a, c.b), ranges)]
        out = Staging._drop_freed_mains(self, location, st, freed, req_ref)
        adopted = self._adopted_at.get(req_ref, ())
        c = self.counters
        for r, u, v in spans:
            mains = [(o.a, o.b) for o in r.ext if o.main and o.a < v and o.b > u]
            for x, y in _minus((u, v), mains):
                c["unpin_cut_blocks"] += y - x
                c["unpin_cut_adopted_blocks"] += _overlap((x, y), adopted)
            c["unpin_freed_main_adopted_blocks"] += _overlap((u, v), adopted)
        return out

    def _end_request(self, ref, out, reason):
        self._adopted_at.pop(ref, None)
        self._adopted_copies.pop(ref, None)
        held = self._evict_adopted.pop(ref, None) if self._evict_adopted else None
        if held:
            self._evict_unadopt(held, out)
        return TierRescue._end_request(self, ref, out, reason)

    def rename_request(self, old_ref, new_ref):
        Directory.rename_request(self, old_ref, new_ref)
        if old_ref in self._adopted_at:
            self._adopted_at[new_ref] = self._adopted_at.pop(old_ref)
        if old_ref in self._adopted_copies:
            self._adopted_copies[new_ref] = self._adopted_copies.pop(old_ref)
        if old_ref in self._evict_adopted:
            self._evict_adopted[new_ref] = self._evict_adopted.pop(old_ref)

    def _adopted_host(self, r, h, lo, hi):
        """Entry r's copies at host h of its adopted blocks [lo, hi) and of no other: a read of r that ended since the
        adoption may have merged them with the rest of r's, which the adopting request's chain need not share."""
        self._split(r, lo)
        self._split(r, hi)
        return [c for c in r.ext if c.loc is h and lo <= c.a and c.b <= hi]

    def _adopted_free(self, r, h, lo, hi):
        """Those of them no read holds: a hold names the entry, it would not keep a copy of the request's run."""
        return [c for c in self._adopted_host(r, h, lo, hi) if not c.leases]

    def _evict_unadopt(self, held, out):
        """The host copies still held for these adopted ranges go back (counted displaced_with_host_copy)."""
        for r, h, lo, hi in held:
            n = self._evict_release(r, h, out, "landed", self._adopted_host(r, h, lo, hi).__contains__)
            self._evict_count("displaced_with_host_copy", n)
            if not any(c.loc is h for c in r.ext):
                h.tier_kept.pop(r, None)
            if not r.ext:
                self._tier_entries.pop(r, None)

    def drop_location(self, location, lost=None, now=None, runs=None, reason="lost", handover=False):
        st, out = self.ls[location], []
        if st.tier_held:
            if now is not None:
                self.now = now
            self._evict_lost(st, lost, out, reason)
        orders, ended, moves = TierRescue.drop_location(self, location, lost, now, runs, reason, handover)
        return out + orders, ended, moves

    def _evict_lost(self, st, lost, out, reason):
        """Host st lost the slots ``lost`` names: the tier-held copies on them go."""
        hit = lambda r: any(self._lost_ranges(c, lost) for c in r.ext if c.loc is st)
        for r in [r for r in st.tier_kept if hit(r)]:
            del st.tier_kept[r]
            self._evict_release(r, st, out, "landed")
        for r in [r for r in st.tier_queued if hit(r)]:
            self._evict_unqueue(r, st)
            self._evict_gone(r, st)
            self._evict_count("failed_" + reason, self._evict_release(r, st, out, "failed"))
        for r, mv in [(r, mv) for r, mv in st.tier_flying.items() if hit(r)]:
            self._tier_abort(mv, out, reason)

    def report_free(self, location, free_bytes, shortfall=0.0, now=None, cached=None):
        # A host's report counts its tier-held slots in use (the directory counts them free); a P's counts free or
        # parked the pages of the pulls its stage 0 had not taken yet (tier_taken), which the directory counts in use.
        st, last = self.ls[location], self._tier_seen.get(self.ls[location])
        held = st.tier_held - (0 if last is None else st.fa_bytes(sum(
            mv.b - mv.a for mv in self._tier_pending.values() if mv.dst is location and mv.id > last)))
        if held:
            n = held / st.fa_block
            free_bytes = ({p: f + n * dict(st.fa_pools).get(p, 0.0) for p, f in free_bytes.items()}
                          if isinstance(free_bytes, dict) else free_bytes + held)
        return TierPolicy.report_free(self, location, free_bytes, shortfall, now, cached)
