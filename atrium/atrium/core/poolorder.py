"""The host pool's drop order (PolicyConfig.host_pool): per pool host and arena pool one lazy min-heap per list the
order reads, so a drop reads only entries that can free bytes where room is needed.

The classes go in host_pool_order: "flip_first" (the default) plain secondary blocks, secondary snapshots, flip-source
blocks, main units; "class" main units before flip-source blocks; "lru" each class's next unit, the least recently
used of them first (a secondary block's or a main unit's use: its run's last use; a snapshot's own when superseded or
fork-valued, else its chain's; ties in class order); "flip_first_snap_lru" plain secondary blocks, flip-source blocks,
then secondary snapshots and main units merged so; "value" flip_first's classes, the runs in the directory's own drop
order over the whole of each drop's hosts (poolvalue.py: their heaps keyed by rank, not by list position).

Main units go in the directory's victim order (Directory._order) over the candidates Directory._global_cands takes for
more than two locations, at the drop's hosts, less its per-location lists (they list units in the order they came to
each host, so placement would choose): of each list the first K (LRU: victim_batch; value: victim_scan) units that
free bytes where room is needed: the runs in LRU order, the snapshots in LRU order, the superseded snapshots in the
order they were superseded; with evict_hint a runs list passes over at most HELD_PASS chains it holds back and takes
them only when it finds nothing else, plus its one-request chains; the victim_sample draw. Unlike
Directory._global_cands it reads those lists for one or two hosts too, counts K after its byte filter, and reads a
snapshot only where it rests (Directory._global_cands also reaches a run's tail through a snapshot of it resting
elsewhere). A run is in the runs list only at the pool host holding its last block's main copy past its last live
branch point (_pool_live), for its FA arena pools: a pool drop's tail holds only blocks at the drop's hosts
(HostPool._tail_unit), and a drop for another arena pool reaches a tail through a snapshot inside it. So a list skips
nothing a drop could not take but busy units, and no scan stops at a skip limit. Plain secondary blocks and flip-source
blocks (a block of a secondary copy whose main copy is on a decode GPU) go in the runs' LRU order, secondary snapshots
by last use (fixed while one is secondary).

A list's key is the object's position in it: a sequence number stamped as the object enters the list or moves to its
end (_Listed; a secondary run: its position in the runs' LRU list, not its last use, which a call stamped earlier than
the last one sets back), so keys only grow. A change of position pushes a new entry; an older entry
of the object is stale-low and is pushed back with the current key when it reaches the top; an entry whose object left
the list there is dropped at the top; a heap past its bound is compacted before an entry goes in. A drop reads each
list through a merge of its heaps' valid tops: O(K) entries per list, O(log n) each. A run whose live host changes
(its main copies or its last block change, a branch at it ends, the pools form again) is pushed at the new one; one
with none is in no list until then, so no pass reads it. A touch pushes a run at its live host as last computed (a new
branch may have cut it: its entry goes at the top), reading none of its branches. Entries read during a drop step are
set aside and pushed back after it; only busy units (pinned, leased, moving: the reads and moves in flight) can be read
without being taken.
"""
from __future__ import annotations

import heapq
import itertools
from collections import OrderedDict

from .config import GEN, GPU
from .eligible import CAND_SCAN
from .evicthint import HELD_PASS
from .resume import run_may_be_in

_PARKED = ("main", "msnap", "sup")  # (the classes _pool_main reads: a busy object of theirs is parked)

# the pool's drop orders (PolicyConfig.host_pool_order): (the classes in order, those of them merged by last use with
# ties in class order, the classes a "strict" write drops at its targets before it takes a victim's slot not landed yet)
POOL_ORDERS = {"flip_first": (("plain", "ssnap", "flip", "main"), (), ("plain", "ssnap", "flip")),
               "class": (("plain", "ssnap", "main", "flip"), (), ("plain", "ssnap")),
               "lru": (("plain", "ssnap", "main", "flip"), ("plain", "ssnap", "main", "flip"), ("plain", "ssnap")),
               "flip_first_snap_lru": (("plain", "flip", "ssnap", "main"), ("ssnap", "main"), ("plain", "flip")),
               "value": (("plain", "ssnap", "flip", "main"), (), ("plain", "ssnap", "flip"))}  # (poolvalue.py)
_BOUND = {"main": "runs", "msnap": "snaps", "sup": "snaps", "plain": "secondary_runs", "flip": "secondary_runs",
          "ssnap": "secondary_snaps"}  # (heap size bounds)


def _nothing(_):
    return None


class _Listed(OrderedDict):
    """A list the pool reads in order: each object's position (stamped as it enters or moves to the end) in `pos`, and
    each such change pushed to the heaps."""

    def __init__(self, items, push, seq):
        self.push, self.seq, self.pos = _nothing, seq, {}
        super().__init__(items)
        self.push = push

    def __setitem__(self, key, value):
        new = key not in self
        OrderedDict.__setitem__(self, key, value)
        if new:
            self.pos[key] = next(self.seq)
            self.push(key)

    def move_to_end(self, key, last=True):
        OrderedDict.move_to_end(self, key, last)
        self.pos[key] = next(self.seq)
        self.push(key)

    def pop(self, key, *default):
        self.pos.pop(key, None)
        return OrderedDict.pop(self, key, *default)

    def __delitem__(self, key):
        OrderedDict.__delitem__(self, key)
        del self.pos[key]

    def __reduce__(self):  # (a copy is a plain list: the copied directory hooks its own, PoolOrder._order_hooked)
        return OrderedDict, (list(self.items()),)


class PoolOrder:
    """A mixin of ``Directory`` (with HostPool): the per-host heaps and the pool's drop loop."""

    def _order_init(self):
        seq = self._pool_seq = iter(range(1 << 62))  # (not itertools.count: copy.deepcopy copies a directory)
        self._pool_heaps = {}  # pool host -> {heap key: heap of (key, tie, seq, object)}
        self._pool_aside = []  # (host, heap key, entry) taken out during one drop step, pushed back after it
        self._pool_live_at = {}  # run -> its live pool host as last computed, none included (a branch may cut it)
        self._pool_gen = frozenset(st for st in self.states if st.loc.kind == GPU and st.loc.role == GEN)
        self._pool_cutting = False  # (inside a pool drop: HostPool._tail_unit's cut)
        snap_at = lambda sn, cls, lst: sn.loc.pool is not None and self._pool_put(sn.loc, cls, sn, lst.pos.get(sn))
        self.lru_runs = _Listed(self.lru_runs, self._pool_run_moved, seq)
        self.lru_snaps = _Listed(self.lru_snaps, lambda sn: snap_at(sn, "msnap", self.lru_snaps), seq)
        self.sup_snaps = _Listed(self.sup_snaps, lambda sn: snap_at(sn, "sup", self.sup_snaps), seq)

    def _order_host(self, h):
        """Hook h's lists to its heaps (filled by _order_fill); its snapshot list only tells of a snapshot come in."""
        self._pool_heaps[h] = {}
        seq = self._pool_seq
        h.snaps = _Listed(h.snaps, lambda sn, h=h: self._pool_snap_in(h, sn), seq)
        for attr, cls in (("secondary_runs", "plain"), ("secondary_snaps", "ssnap")):
            setattr(h, attr, _Listed(getattr(h, attr), lambda x, h=h, cls=cls: self._pool_put(h, cls, x), seq))

    def _order_fill(self):
        """Push every unit at the pool hosts (the pools formed anew)."""
        self._pool_live_at.clear()
        for heaps in self._pool_heaps.values():
            heaps.clear()
        if self._pool_park is not None:  # (one_pool: every unit is pushed again)
            self._pool_park.clear()
            self._pool_nparked.clear()
        for run in self.lru_runs:
            if any(h.pool is not None for h in run.locs):
                self._pool_run(run)
        for h in self._pool_heaps:
            for sn in h.snaps:
                self._pool_snap_in(h, sn)
            for run in h.secondary_runs:
                self._pool_put(h, "plain", run)
            for sn in h.secondary_snaps:
                self._pool_put(h, "ssnap", sn)

    def _order_release(self, h):
        for attr in ("snaps", "secondary_runs", "secondary_snaps"):
            setattr(h, attr, OrderedDict(getattr(h, attr)))
        self._pool_heaps.pop(h, None)

    def _order_hooked(self):
        """A copy of the directory (copy.deepcopy) has plain lists: hook them to heaps of its own, filled again."""
        if self.sup_snaps.__class__ is not _Listed:
            self._order_init()
            for pool in self._pools:
                pool.epoch += 1  # (units may have come in unpushed)
                for h in pool.hosts:
                    self._order_host(h)
            self._order_fill()

    # ---------------------------------------------------------------- heaps
    def _pool_live(self, run):
        """The pool host holding run's last block's main copy if that block is past its last live branch point: a pool
        drop's tail starts past the run's last main block held off the drop's hosts (HostPool._tail_unit), so a drop
        at hosts without it can take no tail of it (busy copies aside)."""
        s, e = run.pos0, None
        for ch in run.children:
            if ch.pos0 > s and ch.keys:
                s = ch.pos0
        if run.end > s:
            e = next((c.loc for c in run.ext if c.main and c.b == run.end), None)
        out = self._pool_live_at[run] = frozenset((e,)) if e is not None and e.pool is not None else frozenset()
        return out

    def _pool_key(self, h, hk, x):
        """x's current key in h's heap hk, or None once it left that list there."""
        cls = hk[0]
        if cls == "main":
            return self.lru_runs.pos.get(x) if h in self._pool_live(x) else None
        if cls in ("msnap", "sup"):
            return (self.lru_snaps if cls == "msnap" else self.sup_snaps).pos.get(x) if x.loc is h else None
        if cls == "ssnap":
            return x.last_use if x.loc is h and x.secondary and x.run.snaps.get(x.q) is x else None
        return self.lru_runs.pos.get(x) if h in x.secondary_at else None

    def _pool_put(self, h, cls, x, key=None):
        """Push x to h's heaps of class cls in the arena pools its bytes take there, with `key` (a secondary run: its
        LRU list position; a secondary snapshot: its last use, fixed while it is secondary)."""
        heaps = self._pool_heaps.get(h)
        if heaps is None or self.lru_runs.__class__ is not _Listed:  # (a copy not hooked yet: see _pool_run)
            return
        h.pool.epoch += 1  # (a unit came in: a pass that found nothing may find it)
        if cls == "ssnap":
            key = x.last_use
        elif cls in ("plain", "flip"):
            key = self.lru_runs.pos.get(x)
        if key is None:
            return  # (not in that list yet: its hook pushes it once it is)
        run = x if cls in ("main", "plain", "flip") else x.run
        e = (key, (run.rid, -1 if run is x else x.q), next(self._pool_seq), x)
        pools = h.fa_pools if run is x else [(h.lc_pool[name], 0) for name in x.nbytes]
        for p in {p for p, _ in pools}:
            hk = (cls, p)
            heap = heaps.get(hk)
            if heap is None:
                heap = heaps[hk] = []
            elif len(heap) >= 64 + 4 * len(getattr(h, _BOUND[cls])):
                one = {}  # (gone ones out, one entry per object: its lowest key)
                for y in heap:
                    if self._pool_key(h, hk, y[3]) is not None and (id(y[3]) not in one or y < one[id(y[3])]):
                        one[id(y[3])] = y
                heap[:] = one.values()
                heapq.heapify(heap)
            heapq.heappush(heap, e)  # (after: x may not be listed there yet, the top checks; its key only grows)

    def _pool_run_moved(self, run):
        live = self._pool_live_at.get(run)
        for e in self._pool_live(run) if live is None else live:
            self._pool_put(e, "main", run, self.lru_runs.pos.get(run))

    def _pool_run(self, run):
        """Push run to every list it is in at the pool hosts (its live host may have changed). Nothing in a copy of the
        directory not hooked yet: _order_hooked fills its heaps anew."""
        if self.lru_runs.__class__ is not _Listed:
            return
        k = self.lru_runs.pos.get(run)
        for e in self._pool_live(run):
            self._pool_put(e, "main", run, k)

    def _pool_snap_in(self, h, sn):
        """A snapshot at pool host h (come in, or listed): its LRU list and the superseded one."""
        self._pool_put(h, "msnap", sn, self.lru_snaps.pos.get(sn))
        self._pool_put(h, "sup", sn, self.sup_snaps.pos.get(sn))

    def _main_delta(self, run, st, n):
        self._pool_base["_main_delta"](run, st, n)
        if run.locs:
            self._pool_run(run)
        else:
            self._pool_live_at.pop(run, None)
        if n < 0 and st in self._pool_gen:  # (secondary copies that were flip sources by this main may be plain now)
            for h in run.secondary_at:
                if h.pool is not None:
                    self._pool_put(h, "plain", run)

    def _drop_tail(self, run, u0, reason, drops):
        self._pool_base["_drop_tail"](run, u0, reason, drops)
        if run.keys:  # (its last block is another one now)
            self._pool_run(run)
        elif run.parent is not None:  # (a branch ended: its parent's tail past it may be droppable now)
            self._pool_run(run.parent)

    def _pool_top(self, h, hk, heap):
        """The valid top entry of h's heap hk (stale ones pushed back with their key, gone ones out)."""
        while heap:
            k, tie, _, x = heap[0]
            cur = self._pool_key(h, hk, x)
            if cur is None:
                heapq.heappop(heap)
            elif cur > k:
                heapq.heapreplace(heap, (cur, tie, next(self._pool_seq), x))
            else:
                return heap[0]
        return None

    def _pool_take(self, hs, cls, pools):
        """Take out the smallest valid top among hosts hs' heaps of class cls in arena pools `pools`: (host, heap key,
        entry), or None."""
        best = None
        for h in hs:
            heaps = self._pool_heaps[h]
            for p in pools:
                heap = heaps.get((cls, p))
                e = self._pool_top(h, (cls, p), heap) if heap else None
                if e is not None and (best is None or e[:2] < best[2][:2]):
                    best = (h, (cls, p), e)
        if best is not None:
            heapq.heappop(self._pool_heaps[best[0]][best[1]])
            self._pool_aside.append(best)
        return best

    def _pool_stream(self, sources):
        """The objects of heaps `sources` [(host, heap key)] in key order, each once; every entry read is set aside."""
        tops, heaps = [], []
        for h, hk in sources:
            heap = self._pool_heaps[h].get(hk)
            e = self._pool_top(h, hk, heap) if heap else None
            if e is not None:
                tops.append((e[:3], len(heaps)))
                heaps.append((h, hk, heap))
        heapq.heapify(tops)
        seen = set()
        while tops:
            i = heapq.heappop(tops)[1]
            h, hk, heap = heaps[i]
            e = heapq.heappop(heap)
            self._pool_aside.append((h, hk, e))
            nxt = self._pool_top(h, hk, heap)
            if nxt is not None:
                heapq.heappush(tops, (nxt[:3], i))
            if id(e[3]) not in seen:
                seen.add(id(e[3]))
                yield e[3]

    def _pool_unaside(self):
        busy = self._pool_busy if self._pool_park is not None else None
        for h, hk, e in self._pool_aside:
            heaps = self._pool_heaps.get(h)
            if heaps is None:
                continue
            if busy and hk[0] in _PARKED and e[3] in busy:  # (one_pool: out until its run is marked, onepool.py rule 3)
                self._pool_park.setdefault(e[3] if hk[0] == "main" else e[3].run, []).append((h, hk, e))
                self._pool_nparked[h] = self._pool_nparked.get(h, 0) + 1
            else:
                heapq.heappush(heaps[hk], e)
        self._pool_aside.clear()
        if busy:
            busy.clear()

    # ---------------------------------------------------------------- the classes
    def _pool_plain(self, run, c):
        """[(a, b)]: the blocks of secondary copy c no main copy on a gen GPU holds (plain; the others flip sources)."""
        gens, out, a = self._pool_gen, [], c.a
        for m in sorted((m for m in run.ext if m.main and m.loc in gens and m.a < c.b and m.b > c.a),
                        key=lambda m: m.a):
            if m.a > a:
                out.append((a, m.a))
            a = max(a, m.b)
        if a < c.b:
            out.append((a, c.b))
        return out

    def _pool_secondaries(self, hs, pools, flip):
        """The oldest run with secondary blocks at hosts hs in `pools` (plain ones; `flip`: any): (key, run, [(host,
        a, b)])."""
        fa = lambda h: any(p in pools for p, _ in h.fa_pools)
        while True:
            t = self._pool_take(hs, "flip" if flip else "plain", pools)
            if t is None:
                return None
            h, _, (k, _, _, run) = t
            cs = [(c.loc, a, b) for c in run.ext if c.secondary and c.loc in hs and fa(c.loc)
                  for a, b in ([(c.a, c.b)] if flip else self._pool_plain(run, c))]
            if cs:
                return k, run, cs
            if not flip:  # (only flip sources at hs, so at h in any arena pool: that class takes them)
                self._pool_aside.pop()
                self._pool_put(h, "flip", run)

    def _pool_class(self, cls, hs, pools):
        """The first unit of class cls among hosts hs that frees bytes in `pools`: (its last use, action, the unit of a
        main one else None), or None."""
        if cls in ("plain", "flip"):
            got = self._pool_secondaries(hs, pools, cls == "flip")
            if got is None:
                return None
            _, run, cs = got
            return run.last_use, lambda out: self._pool_drop_copies(run, cs, cls, out), None  # ("lru" merges by use)
        if cls == "ssnap":
            t = self._pool_take(hs, "ssnap", pools)
            if t is None:
                return None
            sn = t[2][3]
            return t[2][0], lambda out: self._pool_drop_ssnap(sn, out), None
        return self._pool_main(hs, pools) if self._pool_cutting else self._pool_own_main(hs, pools)

    def _pool_own_main(self, hs, pools):
        """Rule 2's main unit at the one pool host hs (more than its capacity in use): Directory._order over
        Directory._global_cands' candidates there that free bytes in `pools`, the tail cut aside (the pool's lists
        hold a run only where its last block rests; a run ending elsewhere goes from its first block there)."""
        (h,) = hs
        got = self._global_cands(self.now, hs, keep=lambda u: self._pool_bytes(u, h, pools) > 0, n=1)
        return (self._pool_use(got[0]), lambda out: self._pool_drop_main(got[0], out), got[0]) if got else None

    def _pool_use(self, u):
        """Main unit u's last use: its run's; a snapshot unit's (no run) its own when superseded or fork-valued, else
        its chain's, as Directory._snap_unit prices it."""
        x = u.snap
        return u.run.last_use if x is None else x.last_use if u.sup or self._fork_valued(x) else max(
            x.last_use, x.run.last_use)

    def _pool_main(self, hs, pools):
        """The pool's next main unit at hosts hs: Directory._order over the module docstring's lists' candidates that
        free bytes in `pools`."""
        pc, now = self.pc, self.now
        K = pc.victim_scan if pc.kind != "lru" else pc.victim_batch
        hosts = sorted(hs, key=lambda h: h.loc.id)
        fa = {h: [p for p, _ in h.fa_pools if p in pools] for h in hosts}
        sp = {h: [p for p in h.cap if p in pools] for h in hosts}
        frees = lambda u: u is not None and sum(self._pool_bytes(u, h, pools) for h in hosts) > 0
        tail, snap, stream = (lambda r: self._tail_unit(r, now, hs)), (lambda x: self._snap_unit(x, now, hs)), (
            self._pool_stream)
        cands = self._pool_runs_first(stream([(e, ("main", p)) for e in hosts for p in fa[e]]), tail, frees, K)
        for cls in ("msnap", "sup"):
            cands += self._pool_first(stream([(h, (cls, p)) for h in hosts for p in sp[h]]), snap, frees, K)
        if self._hint:
            cands += [u for u in self._hint_cands(lambda r, t: self._tail_unit(r, t, hs), now, hs, K, run_may_be_in,
                                                  CAND_SCAN) if frees(u)]
        s = pc.victim_sample if pc.kind != "oracle" else pc.victim_scan * 4
        if s:
            fixed = self._fixed_sample
            runs, snaps = self._sample(s) if fixed is None else (
                [r for r in fixed[0] if r in self.lru_runs], [x for x in fixed[1] if x.run.snaps.get(x.q) is x])
            cands += [u for u in [self._tail_unit(r, now, hs) for r in runs] +
                      [self._snap_unit(x, now, hs) for x in snaps] if frees(u)]
        if not cands:
            return None
        u = self._order(cands, n=1)[0]
        return self._pool_use(u), lambda out: self._pool_drop_main(u, out), u

    def _pool_first(self, it, make, frees, K):
        """The first K units `make` builds from the objects of `it` that free bytes where room is needed (one_pool: an
        object without a unit, busy, is parked as its entries come back: onepool.py rule 3; its unit is decided where
        its end rests, at the heap's host)."""
        out, busy = [], self._pool_busy if self._pool_park is not None else None
        for x in it:
            u = make(x)
            if frees(u):
                out.append(u)
                if len(out) >= K:
                    break
            elif u is None and busy is not None:
                busy.add(x)
        return out

    def _pool_runs_first(self, it, tail, frees, K):
        """_pool_first over a runs list; with evict_hint as Directory._run_cands: past at most HELD_PASS chains it
        holds back, and those only when the list has nothing else."""
        if not self._hint:
            return self._pool_first(it, tail, frees, K)
        now, kept, out = self.now, [], []
        for r in it:
            if self._kept(r, now):
                kept.append(r)
                if len(kept) >= HELD_PASS:
                    self.counters["hint_pass_cap"] += 1
                    break
                continue
            u = tail(r)
            if frees(u):
                out.append(u)
                if len(out) >= K:
                    break
            elif u is None and self._pool_park is not None:
                self._pool_busy.add(r)
        return out or self._pool_first(itertools.chain(kept, it), tail, frees, K)

    def _pool_next(self, hs, pools, classes=None):
        """The pool's next unit at hosts hs freeing bytes in `pools` (host_pool_order; `classes`: those alone): (its
        last use, action, the unit of a main one else None, its class), or None. What it read stays aside."""
        got = None
        for cls in classes or self._pool_classes:
            if got is not None and cls not in self._pool_merge:
                break
            x = self._pool_class(cls, hs, pools)
            if x is not None and (got is None or x[0] < got[0]):
                got = (*x, cls)  # (merged classes: the least recently used of their next units, ties in class order)
                if cls not in self._pool_merge:
                    break
        return got

    # ---------------------------------------------------------------- drops
    def _pool_drop_copies(self, run, cs, cls, out):
        for h, a, b in cs:
            self._split(run, a)
            self._split(run, b)
            self.counters[f"pool_drop_{cls}_blocks"] += b - a
            self._remove_copy(run, next(c for c in run.ext if c.loc is h and c.secondary and c.a == a), out, "reclaim")

    def _pool_drop_ssnap(self, sn, out):
        self.counters["pool_drop_snap_bytes"] += sn.total
        self._drop_snap(sn, "reclaim", out)

    def _pool_drop_main(self, u, out):
        if u.kind == "snap":
            self.counters["pool_drop_main_snap_bytes"] += u.snap.total
        else:
            self.counters["pool_drop_main_blocks"] += sum(c.b - max(c.a, u.a) for c in u.run.ext if c.main
                                                          and c.loc.pool is not None and c.b > u.a)
        out += self._drop_unit(u, "capacity")

    def _pool_drop(self, hs, pools, out, enough, what, classes=None):
        """Drop units at hosts hs freeing bytes in `pools`, in the pool's order (host_pool_order; `classes`: those
        alone), until enough() holds, the call's room budget is spent ("budget"), nothing is left ("dry") or only busy
        units are ("held"); True once enough() holds."""
        self._order_hooked()
        while not enough():
            if what != "pool_own_drops" and not self._room_budget():  # (bytes over a host's capacity go now)
                self.counters["pool_wait_budget"] += 1
                return "budget"
            self._pool_cutting = what != "pool_own_drops"  # (rule 2 drops whatever holds its runs' ends)
            try:
                got = self._pool_next(hs, pools, classes)
                if got is None:
                    self.counters["pool_dry"] += 1
                    return "held" if self._pool_aside else "dry"  # (one_pool: a parked unit's mark bumps the epoch)
                c = self.counters
                n = c["pool_drop_main_blocks"] + c["pool_drop_plain_blocks"] + c["pool_drop_flip_blocks"]
                got[1](out)
                c[what + "_blocks"] += c["pool_drop_main_blocks"] + c["pool_drop_plain_blocks"] + c[
                    "pool_drop_flip_blocks"] - n
            finally:
                self._pool_cutting = False
                self._pool_unaside()
            self._room_act(())
            self.counters[what] += 1
        return True
