"""One pool of host memory (PolicyConfig.host_pool, with evict_global).

The hosts that one location demotes to form one pool (hosts shared by two locations' target lists join their pools).
1. A unit goes to physically empty slots only: no secondary copy is overwritten, and with "strict" no slot a victim
   holds for the P tier either (landed or not), while one of the writer's targets has empty room (its own node's host
   first, by path cost). Empty bytes are counted per arena pool of the host (capacity less used, external, secondary).
   A run's copies no target takes whole go in parts to the targets' empty slots, in the same order; with "strict",
   what all their empty slots cannot take goes to held slots, landed victims' at any target before those not landed,
   and those only once host_pool_order's first-pass classes are dropped at the targets (rule 4).
2. A pool host keeps no watermark of its own: once more than its capacity is in use (its engine's external bytes
   grew, its capacity shrank) it frees that alone (_pool_own), in rule 3's order (every class), its main units in
   the directory's victim order over its own candidates (Directory._global_cands there: the pool's lists hold a run
   only where its last block rests, and a run ending elsewhere goes from its first block here); the P tier takes back
   the slots its victims hold there (TierEvict._evict_reclaim). "strict" counts those slots in use there too and frees
   in the write path's order (rule 4): its landed victims' slots, the order's first-pass classes, its queued
   victims in the order they were chosen, its copies in flight newest first, then the other classes. No drop at a pool host goes by the directory's own
   drop paths (Directory._reclaim, _make_room, _make_room_for).
3. The lazy buffer is kept per writer: once the room of the pool hosts one writer demotes to (its reach set: its
   own host and the P hosts; room is empty bytes, the slots of victims landed in the P tier, and with
   host_pool_room "secondary" the secondary copies' bytes too, not the secondary snapshots': the only copy of their
   window state) falls below the hosts' low watermark in an arena pool, the pool drops among those hosts until their
   room and the slots of victims not landed yet (queued or in flight) are back at the high one, in one order
   (poolorder.py, host_pool_order): by default ("flip_first") plain secondary blocks, secondary snapshots, flip-source
   blocks (host copies of blocks whose main copy is in decode HBM), main units (the directory's victim order); "class"
   main units before flip sources; "lru" the classes' next units by last use; "flip_first_snap_lru" plain,
   flip-source, then secondary snapshots and main units by last use; "value" flip_first's classes with every run of
   the drop's hosts in the directory's order (poolvalue.py) ("secondary": the order less plain and flip blocks). A set below its low watermark whose victims not landed reach the high one drops nothing, and is read
   again only once bytes at its hosts grow or a capacity changes (Pool.parked). A write so finds empty slots at its
   targets, and drops nothing, while any host it reaches has some to spare. A drop at a settle sends the P tier's
   Moves with its Drops, as a write's drop does: every caller routes both (drop_local passes Moves on).
4. A write its targets' empty slots cannot take drops in that order only among its targets that could take it once
   their at-rest units were gone (Directory._room_bounds), until they can. When nothing there can go now and the
   writer's engine lacks pages now, its own first unit goes, here (as with the tier off): the pool's one room path.
   With "strict" the write first drops the order's first-pass classes alone (POOL_ORDERS) at the targets holding
   secondary bytes, so that a victim not landed yet keeps its slot while those could go instead; then it takes such
   a slot before the pool drops the other classes.
A tail the pool drops (rules 2, 3 and 4) holds only blocks at the drop's hosts: it starts past the run's last main
block held elsewhere. Its snapshots and every other copy of its blocks go with it (Directory._drop_tail): a snapshot
past its start resumes from blocks that are gone, and a secondary copy is free space (a cut past one would keep every
block with a copy on a decode GPU from the pool).
"""
from __future__ import annotations

import heapq
import math

from .config import HOST, NONE
from .poolorder import POOL_ORDERS, PoolOrder
from .poolvalue import PoolValue


class Pool:
    """Hosts joined by shared targets. Its writers' reach sets keep the watermark; `core` is the hosts in all of them
    (the P hosts), whose slack is summed once (core_sl), and each set sums only its other hosts (Reach.sl): a set is
    below its low watermark in arena pool p where core_sl[p] + its sl[p] < 0, the smallest sl[p] on top of heaps[p];
    `draining`: the sets whose drop the room budget cut short; `parked`: sets below it whose victims not landed reach
    the high one, in no heap until bytes at their hosts grow."""
    __slots__ = ("hosts", "set", "low", "high", "sets", "core", "core_sl", "heaps", "epoch", "draining", "parked")

    def __init__(self, hosts, low, high):
        self.hosts = tuple(sorted(hosts, key=lambda h: h.loc.id))
        self.set = frozenset(hosts)
        self.low, self.high = low, high
        self.sets, self.core, self.core_sl, self.heaps = [], frozenset(), {}, {}
        self.draining, self.parked = set(), set()
        self.epoch = 0  # (bumped as a unit comes in or a capacity moves: a dry pass before it may find something)


class Reach:
    """The pool hosts one writer demotes to: the lazy buffer is kept per such set."""
    __slots__ = ("hosts", "set", "rest", "sl", "ver", "drain", "dry", "dry_at", "i")

    def __init__(self, hosts, core, i):
        self.i = i  # (its place in Pool.sets: the order sets are settled in)
        self.hosts = tuple(sorted(hosts, key=lambda h: h.loc.id))
        self.set = frozenset(hosts)
        self.rest = tuple(h for h in self.hosts if h not in core)
        self.sl, self.ver = {}, 0
        self.drain = frozenset()  # arena pools whose drop to the high watermark the room budget cut short
        self.dry, self.dry_at = frozenset(), -1  # arena pools whose last drop found nothing (at pool epoch dry_at)


class _Grew:
    """A pool host's sink: the hosts whose bytes grew since the last settle (and the directory's own sink)."""
    __slots__ = ("grew", "fwd")

    def __init__(self, grew, fwd):
        self.grew, self.fwd = grew, fwd

    def add(self, st):
        self.grew.add(st)
        if self.fwd is not None:
            self.fwd.add(st)


class HostPool(PoolOrder):
    """A mixin of ``Directory``, installed per instance (enable_pool) over the methods the tier installed."""

    def _init_pool(self):
        pc = self.pc
        if not pc.evict_global or pc.host_pool not in ("strict", "loose"):
            raise ValueError(f"host_pool {pc.host_pool!r} needs evict_global and is strict or loose")
        if pc.ctx_pool and not pc.ctx_victim_tier:
            raise ValueError("host_pool with ctx_pool needs ctx_victim_tier: a pool host demotes nothing to ctx HBM")
        if pc.host_pool_room not in ("empty", "secondary"):
            raise ValueError(f"host_pool_room {pc.host_pool_room!r} is empty or secondary")
        # ("secondary": secondary copies' bytes are room, so a pass drops snapshots and main units only)
        self._pool_sec = pc.host_pool_room == "secondary"
        if pc.host_pool_order not in POOL_ORDERS:
            raise ValueError(f"host_pool_order {pc.host_pool_order!r}: one of {sorted(POOL_ORDERS)}")
        self._pool_classes, self._pool_merge, self._pool_seconds = POOL_ORDERS[pc.host_pool_order]
        self._pool_bg = tuple(c for c in self._pool_classes if c not in ("plain", "flip")) if self._pool_sec else None
        self._pool_unlanded = False  # (in _room_for: the first-pass classes are done at the targets)
        self._pool_marks = tuple(float(x) for x in pc.host_watermarks) or pc.watermarks[NONE]
        self._pool_strict = pc.host_pool == "strict" and pc.ctx_tier_evict
        self._pool_held = pc.ctx_tier_evict  # (victims for the P tier hold slots the directory counts free)
        self._pool_split = None  # (unit, source, [(target, blocks)]): _choose_target's parts, for _plan_moves
        self._pools, self._pool_grew, self._pool_in = [], set(), {}  # (_pool_in: host -> the sets it is not core in)
        self._order_init()
        self._pool_group()

    def _pool_group(self):
        """Form the pools from the demotion targets (again after a retarget)."""
        groups = []
        for ts in self._targets.values():
            hs = {t for t in ts if t.loc.kind == HOST}
            for g in [g for g in groups if g & hs]:
                groups.remove(g)
                hs |= g
            if hs:
                groups.append(hs)
        low, high = self._pool_marks
        was = {h for p in self._pools for h in p.hosts}
        drain = {s.set: s.drain for p in self._pools for s in p.sets}
        reach = {frozenset(t for t in ts if t.loc.kind == HOST) for ts in self._targets.values()} - {frozenset()}
        self._pools = sorted((Pool(hs, low, high) for hs in groups), key=lambda p: p.hosts[0].loc.id)
        self._pool_in = {}
        for pool in self._pools:
            sets = sorted((r for r in reach if r <= pool.set), key=lambda r: sorted(h.loc.id for h in r))
            pool.core = frozenset.intersection(*sets)
            pool.sets = [Reach(r, pool.core, i) for i, r in enumerate(sets)]
            for x in pool.sets:
                x.drain = drain.get(x.set, frozenset())
                if x.drain:
                    pool.draining.add(x)
                for h in x.rest:
                    self._pool_in.setdefault(h, []).append(x)
            for h in pool.hosts:
                h.pool, h.low, h.high = pool, 0.0, 0.0
                h.sink = _Grew(self._pool_grew, h.sink.fwd if isinstance(h.sink, _Grew) else h.sink)
                if h not in was:
                    self._order_host(h)
            self._pool_fresh(pool)
        for h in was - {h for p in self._pools for h in p.hosts}:
            h.pool, h.low, h.high, h.sink = None, low, high, h.sink.fwd
            self._order_release(h)
        self._order_fill()  # (a run's live hosts change with the pools)

    def _retarget(self):
        self._pool_base["_retarget"]()
        self._pool_group()

    def _tail_unit(self, run, now, relevant=None, start=0):
        """Directory._tail_unit; in the pool's own drops the tail starts past the run's last main block held off the
        drop's hosts, so it drops only blocks held there (rule 4: never another writer's host)."""
        if self._pool_cutting and relevant is not None:
            start = self._pool_start(run, relevant)
        return self._pool_base["_tail_unit"](run, now, relevant, start)

    @staticmethod
    def _pool_start(run, hs):
        return max((c.b for c in run.ext if c.main and c.loc not in hs), default=0)

    # ---------------------------------------------------------------- measures
    def _pool_empty(self, h, p, less=0.0):
        """Empty bytes of arena pool p at pool host h (capacity less used, external and secondary bytes), less `less`
        FA bytes (tier-held ones) at its share of the FA pools."""
        f = h.pool_free_sec(p)[0] - h.secondary[p]
        if less:
            f -= less * sum(b for q, b in h.fa_pools if q == p) / h.fa_block
        return f

    def _pool_free(self, h, less=0.0):
        """Empty FA bytes of pool host h: as many whole blocks as its tightest FA pool holds."""
        return min(self._pool_empty(h, p, less) / b for p, b in h.fa_pools) * h.fa_block

    def host_pool_gauges(self):
        """{pool host: {arena pool: [empty bytes, secondary bytes]}} (the service's stats)."""
        return {h.loc.name: {str(p): [int(self._pool_empty(h, p)), int(h.secondary[p])] for p in h.cap}
                for pool in self._pools for h in pool.hosts}

    def _pool_shorts(self, hosts, level, wait=False):
        """Per arena pool: bytes the room of `hosts` (a pool's, or a writer's reach set: empty bytes, with
        host_pool_room "secondary" secondary copies' bytes too) lacks to `level` x their capacity (<= 0: none).
        `wait`: the slots of victims for the P tier not landed yet (tier_wait) count used."""
        e, c, sec, wait = {}, {}, self._pool_sec, wait and self._pool_held
        for h in hosts:
            if not h.lost:
                for p, cap in h.cap.items():
                    e[p] = e.get(p, 0.0) + h.pool_free_sec(p)[0] - (h.secondary_snap[p] if sec else h.secondary[p])
                    c[p] = c.get(p, 0.0) + cap
                if wait and h.tier_wait:
                    for p, b in h.fa_pools:
                        e[p] -= h.tier_wait * b / h.fa_block
        return {p: level * c[p] - e[p] for p in c}

    def _pool_short(self, hosts, level):
        return max(self._pool_shorts(hosts, level).values(), default=0.0)

    # ---------------------------------------------------------------- the watermark, per reach set
    def _pool_sl(self, hosts, pool):
        """Per arena pool: the room of `hosts` above pool.low x their capacity, victims not landed counted used."""
        return {p: -v for p, v in self._pool_shorts(hosts, pool.low, True).items()}

    def _pool_fresh(self, pool, sets=None):
        """Sum the core's slack and that of `sets` (all of them: None) anew, and push the sets' sums."""
        pool.heaps = {} if sets is None else pool.heaps
        pool.core_sl = self._pool_sl(pool.core, pool)
        for x in pool.sets if sets is None else sets:
            self._pool_fresh_set(pool, x, self._pool_sl(x.rest, pool))

    def _pool_low(self, pool):
        """{reach set: arena pools where it is below the low watermark and, victims not landed counted as room, below
        the high one}. The sums only miss bytes freed since (a host is summed anew once its bytes grow, _Grew; a
        victim's queueing, landing or release frees), so a set they put below it is summed anew before it counts."""
        out = {}
        for p, heap in pool.heaps.items():
            back = []
            while heap:
                sl, ver, _, x = heap[0]
                if ver != x.ver:
                    heapq.heappop(heap)
                elif pool.core_sl.get(p, 0.0) + sl >= 0:
                    break
                else:
                    e = heapq.heappop(heap)
                    core, mine = self._pool_sl(pool.core, pool), self._pool_sl(x.rest, pool)
                    if core != pool.core_sl or mine != x.sl:
                        pool.core_sl = core
                        self._pool_fresh_set(pool, x, mine)
                    elif not self._pool_held or self._pool_shorts(x.hosts, pool.high)[p] > 0:
                        back.append(e)
                        out.setdefault(x, set()).add(p)
                    else:  # (its victims on their way reach the high watermark: no pick until bytes grow)
                        pool.parked.add(x)
            for e in back:
                heapq.heappush(heap, e)
        return out

    def _pool_fresh_set(self, pool, x, sl):
        x.sl, x.ver = sl, x.ver + 1
        pool.parked.discard(x)
        for p in {p for h in x.hosts for p in h.cap}:
            heap = pool.heaps.setdefault(p, [])
            if len(heap) > 4 * len(pool.sets) + 16:  # (stale entries past a bound go: amortized O(1) a push)
                heap[:] = [e for e in heap if e[1] == e[3].ver]
                heapq.heapify(heap)
            heapq.heappush(heap, (sl.get(p, 0.0), x.ver, id(x), x))

    def _pool_need(self, t, u):
        """{arena pool: bytes} unit u takes at pool host t."""
        if u.kind == "snap":
            out = {}
            for name, b in u.snap.nbytes.items():
                out[t.lc_pool[name]] = out.get(t.lc_pool[name], 0.0) + b
            return out
        n = sum(c.b - c.a for c in u.copies) if u.kind == "copies" else u.nbytes / t.fa_block
        return {p: n * b for p, b in t.fa_pools}

    def _pool_fits(self, t, u, less=0.0):
        return all(self._pool_empty(t, p, less) >= b for p, b in self._pool_need(t, u).items())

    # ---------------------------------------------------------------- placement
    def _choose_target(self, st, nbytes, u, avoid=None):
        """Directory._choose_target (the same order); a pool host has room by its empty bytes, and a run's copies no
        target takes whole go in parts (_pool_parts). "strict": slots victims for the P tier hold are taken only for
        what the targets' other empty slots cannot take, landed victims' before those not landed yet, and those only
        once no target holds secondary bytes or _room_for dropped the first-pass classes at them (None)."""
        ts = self._targets_for(st, u)
        self._pool_split = None
        held = (lambda h: h.tier_held) if self._pool_strict else None
        levels = (held, lambda h: h.tier_wait, None) if held else (None,)
        keeps = held and not self._pool_unlanded and self._pool_keeps(ts, u, st)
        for less in levels if u.kind != "copies" else (held,):  # (a unit in one piece: the first level taking it)
            if less is None and keeps:
                return None
            t = self._pool_one(st, nbytes, u, ts, avoid, less)
            if t is not None:
                return t
        if keeps and u.kind == "copies":
            levels = levels[:2]
        parts = self._pool_parts(st, u, ts, avoid, levels)
        if parts:
            self._pool_split = (u, st, parts)
            return parts[0][0]
        return None

    def _pool_keeps(self, ts, u, st):
        """The pool targets of ts holding secondary bytes where u would go: "strict" drops the first-pass classes
        there before a victim not landed yet loses its slot."""
        return frozenset(t for t in ts if t.pool is not None and not t.lost
                         and any(t.secondary[p] > 0 for p in self._unit_pools_at(t, u, st)))

    def _pool_one(self, st, nbytes, u, ts, avoid, less):
        """The cheapest target of ts that takes u whole (a pool host by its empty bytes less `less`(host))."""
        best, bk = None, None
        for t in ts:
            if t.pool is None:
                if not self._room(t, st, nbytes, self._unit_pools(t, u, st), self.pc.strict_room):
                    continue
                free = t.free()[0]
            else:
                if not self._pool_fits(t, u, less(t) if less else 0.0):
                    continue
                free = self._pool_free(t)  # (ties by empty bytes as the tier off counts them: one order)
            k = (t is avoid, self.path_cost(st, t), -free)
            if bk is None or k < bk:
                best, bk = t, k
        return best

    def _pool_parts(self, st, u, ts, avoid=None, levels=(None,)):
        """[(target, blocks)]: a run's copies u over the empty blocks of the pool targets ts, the cheapest first as
        _choose_target orders them; per level (`less`(host): FA bytes not counted empty there), at every target the
        blocks the levels before did not count. None when they lack room."""
        if u.kind != "copies":
            return None
        n, got, had = sum(c.b - c.a for c in u.copies), {}, {}
        order = sorted(((t is avoid, self.path_cost(st, t), -self._pool_free(t), t.loc.id), t) for t in ts
                       if t.pool is not None)
        for less in levels:
            for _, t in order:
                k = math.floor(self._pool_free(t, less(t) if less else 0.0) / t.fa_block + 1e-9)
                x = min(max(k - had.get(t, 0), 0), n)
                had[t] = max(k, had.get(t, 0))
                if x:
                    got[t] = got.get(t, 0) + x
                    n -= x
            if n <= 0:
                return [(t, got[t]) for _, t in order if t in got]
        return None

    def _room_pending(self, st, u):
        """strict_room: some target of u takes it once its moves out complete (a pool host: by its empty bytes)."""
        for t in self._targets_for(st, u):
            if t.pool is None:
                if self._room(t, st, u.nbytes, self._unit_pools(t, u, st)):
                    return True
            elif self._pool_fits(t, u, -t.outgoing):
                return True
        return self._pool_parts(st, u, self._targets_for(st, u), levels=(lambda h: -h.outgoing,)) is not None

    def _plan_moves(self, u, st, t, reason):
        sp = self._pool_split
        if sp is not None and sp[0] is u and sp[1] is st and sp[2][0][0] is t:
            self._pool_split = None
            if len(sp[2]) > 1:
                self.counters["pool_split_writes"] += 1
                return [mv for x, part in self._pool_cut(u, st, sp[2]) for mv in self._plan_moves(part, st, x, reason)]
        if t.pool is not None and u.kind == "copies":
            self._pool_count(u, st, t)
        return self._pool_base["_plan_moves"](u, st, t, reason)

    def _pool_cut(self, u, st, parts):
        """[(target, unit)]: u's copies cut at the parts' block boundaries (Directory._split), in block order."""
        from .directory import Unit
        run, cs, i, out = u.run, sorted(u.copies, key=lambda c: c.a), 0, []
        for t, k in parts:
            take = []
            while k > 0:
                c = cs[i]
                if c.b - c.a > k:
                    self._split(run, c.a + k)
                    cs.insert(i + 1, next(x for x in run.ext if x.loc is st and x.a == c.b))
                take.append(c)
                k -= c.b - c.a
                i += 1
            part = Unit("copies", u.v, u.age, st.fa_bytes(sum(c.b - c.a for c in take)), run=run, copies=take)
            part.leased = u.leased
            out.append((t, part))
        return out

    def _pool_count(self, u, st, t):
        """A unit written into pool host t: own node or not; the blocks it takes of victims not landed in P (lost);
        "loose": the blocks it takes of tier-held slots while the targets' empty slots could take it (rule-2
        exceptions)."""
        nb = sum(c.b - c.a for c in u.copies)
        self.counters["pool_write_own_blocks" if t.loc.node == st.loc.node else "pool_write_remote_blocks"] += nb
        if self._pool_held and self._evict_note is not None:  # (--stats-detail: per target host)
            self.counters["pool_write_blocks_to_" + t.loc.name] += nb
        if self._pool_held:
            lost = nb - self._pool_free(t, t.tier_wait) / t.fa_block
            if lost > 0:
                self.counters["pool_unlanded_victim_lost_blocks"] += math.ceil(lost)
                if self._pool_keeps(self._targets_for(st, u), u, st):  # (a secondary at the targets could have gone)
                    self.counters["pool_unlanded_victim_lost_beside_secondary_blocks"] += math.ceil(lost)
            took = nb - self._pool_free(t, t.tier_held) / t.fa_block
            if took > 0 and not self._pool_strict and self._pool_parts(
                    st, u, self._targets_for(st, u), levels=(lambda h: h.tier_held,)) is not None:
                self.counters["pool_rule2_exceptions_blocks"] += math.ceil(took)

    # ---------------------------------------------------------------- drops
    def _room_for(self, st, u, ts, out, here=False, keep=None, hard=False):
        """CtxHold._room_for; for pool targets: the pool's order drops only at the targets that could take u once
        their at-rest units were gone, until one takes u ("strict": first the secondary classes alone at the targets
        holding them, while a victim not landed yet could make room). When nothing there can go now and st's engine
        lacks pages now (hard, no copy st may let go of on its own), st's first unit goes ("here"): the pool's one room
        path."""
        base = self._pool_base["_room_for"]
        if all(t.pool is None for t in ts):
            return base(st, u, ts, out, here, keep, hard)
        hx = hard and here and not st.offer_runs and not st.secondary_total()
        able, ever = [], False
        for t in ts:
            if t.pool is not None:
                e, n, _ = self._room_bounds(t, st, u)
                ever |= e
                if n:
                    able.append(t)
        if not able:
            self.counters["pool_room_wait" if ever else "pool_room_none"] += 1
            return self._pool_here(st, keep) if hx else ("wait", None) if ever else ("none", None)
        self.counters["pool_room_takes"] += 1
        found = []

        def taken():
            t = self._choose_target(st, u.nbytes, u)
            if t is not None:
                found.append(t)
            return t is not None

        pools = set().union(*(self._unit_pools_at(t, u, st) for t in able))
        n, r = self.counters["pool_write_drops"], None
        sec = self._pool_strict and self._pool_keeps(ts, u, st)
        try:
            if sec:
                r = self._pool_drop(sec, set().union(*(self._unit_pools_at(t, u, st) for t in sec)), out, taken,
                                    "pool_write_drops", self._pool_seconds)
                self.counters["pool_write_drops_before_unlanded"] += self.counters["pool_write_drops"] - n
                self._pool_unlanded = r != "budget"
            if not found and r != "budget":
                r = self._pool_drop(frozenset(able), pools, out, taken, "pool_write_drops")
        finally:
            self._pool_unlanded = False
        if found:
            return "take", found[0]
        if r == "budget":
            return "wait", None
        return self._pool_here(st, keep) if hx else ("none", None)

    def _pool_here(self, st, keep):
        """Nothing at the writer's targets can go and its engine lacks pages now: st's first unit in the drop order
        goes, here (u's own or a colder one, as with the tier off)."""
        g = self._room_here_first(st, keep)
        if g is None:
            return "none", None
        self.counters["pool_room_here"] += 1
        return "here", g

    def _settle(self, out):
        """Every writer's reach set below its low watermark in an arena pool (victims not landed counted used) drops
        to the high one there (they count as room), among its own hosts (over calls, as the room budget allows), so a
        write finds empty slots at its targets while any host it reaches has some; then the installed _settle (which
        wakes the spills waiting for room). O(1) with nothing short: hosts whose bytes grew are summed anew, the core
        once (a parked set is pushed again then). A pass whose heaps held nothing there is not run again until a unit
        comes in or a capacity changes (Reach.dry); one that found only busy units is."""
        self._order_hooked()
        grew = self._pool_grew
        if grew:
            for pool in {h.pool for h in grew if h.pool is not None}:
                hit = [h for h in grew if h.pool is pool]
                core = any(h in pool.core for h in hit)
                if core:
                    pool.core_sl = self._pool_sl(pool.core, pool)
                sets = {x for h in hit for x in self._pool_in.get(h, ())}
                for x in sorted(sets | pool.parked if core else sets, key=lambda x: x.i):
                    self._pool_fresh_set(pool, x, self._pool_sl(x.rest, pool) if x in sets else x.sl)
            grew.clear()
        for pool in self._pools:
            low = self._pool_low(pool)
            for x in sorted(low.keys() | pool.draining, key=lambda x: x.i):  # (only sets short or draining)
                pools = x.drain | low.get(x, frozenset())
                if pools and not (pools <= x.dry and x.dry_at == pool.epoch):
                    r = self._pool_drop(x.set, pools, out, self._pool_enough(pool, x, pools), "pool_bg_drops",
                                        self._pool_bg)
                    x.drain = pools if r == "budget" else frozenset()
                    (pool.draining.add if x.drain else pool.draining.discard)(x)
                    x.dry, x.dry_at = (pools, pool.epoch) if r == "dry" else (frozenset(), -1)
                    pool.core_sl = self._pool_sl(pool.core, pool)
                    self._pool_fresh_set(pool, x, self._pool_sl(x.rest, pool))
        return self._pool_base["_settle"](out)

    def _pool_enough(self, pool, x, pools):
        return lambda: all(v <= 0 for p, v in self._pool_shorts(x.hosts, pool.high).items() if p in pools)

    def _pool_own(self, st, out):
        """Rule 2: pool host st, more than its capacity in use, frees that alone in the pool's order (its own lists
        aside); then, as with the pool off, the P tier gives back the slots its victims hold there (_evict_reclaim).
        "strict" counts those slots in use here too and frees in the write path's order: its landed victims' slots,
        the order's first-pass classes, its queued victims, its copies in flight (newest first), then the order's other
        classes one unit at a time (with the P tier a main unit dropped is a victim, whose slots go next)."""
        hs, less = frozenset((st,)), (lambda: st.tier_held) if self._pool_strict else (lambda: 0.0)
        short = lambda: frozenset(p for p in st.cap if self._pool_empty(st, p, less()) < 0)
        fits = lambda: not short()
        if not self._pool_strict:
            if not fits():
                self._pool_drop(hs, short(), out, fits, "pool_own_drops")
            if self._pool_held and st.tier_held and st.over_evict() > 0:
                self._pool_base["_evict_reclaim"](st, out)
            return out
        tier = self._pool_base["_evict_reclaim"]
        tier(st, out, victims=False)
        if not fits():
            self._pool_drop(hs, short(), out, fits, "pool_own_drops", self._pool_seconds)
        rest = tuple(c for c in self._pool_classes if c not in self._pool_seconds)
        while not fits():
            tier(st, out)
            n = self.counters["pool_own_drops"]
            if fits() or self._pool_drop(hs, short(), out, lambda: fits() or self.counters["pool_own_drops"] > n,
                                         "pool_own_drops", rest) is not True:
                break
        return out

    def _reclaim(self, st, drops, over=None):
        if st.pool is None:
            return self._pool_base["_reclaim"](st, drops, over)
        self._pool_own(st, drops)

    def _evict_reclaim(self, st, out, victims=True):
        """TierEvict._evict_reclaim; a "strict" pool host takes its slots back by rule 2 (_pool_own)."""
        if st.pool is None or not self._pool_strict:
            return self._pool_base["_evict_reclaim"](st, out, victims)
        self._pool_own(st, out)

    def _make_room(self, st, need, depth=0, pools=None, drop=True, hard=False):
        if st.pool is None or depth:
            return self._pool_base["_make_room"](st, need, depth, pools, drop, hard)
        return self._pool_own(st, [])

    def _make_room_for(self, st, u, ts, out, drop=True):
        """Directory._make_room_for; dropping at pool targets goes by the pool's one room path (_room_for)."""
        if not drop or all(t.pool is None for t in ts):
            return self._pool_base["_make_room_for"](st, u, ts, out, drop)
        self._room_for(st, u, ts, out)
        return self._valid(u, st)

    def set_capacity(self, location, capacity):
        out = self._pool_base["set_capacity"](location, capacity)
        st = self.ls[location]
        if st.pool is not None:
            st.pool.epoch += 1
            self._pool_grew.add(st)
        return out


def enable_pool(directory):
    """Install the pool over the methods in place (the tier's, when on): each keeps the one it wraps. host_pool_order
    "value": its main units' ranks too (poolvalue.py)."""
    value = directory.pc.host_pool_order == "value"
    names = ("_plan_moves", "_room_for", "_settle", "_retarget", "_main_delta", "_drop_tail", "set_capacity",
             "_reclaim", "_make_room", "_make_room_for", "_tail_unit") + (("_hint_seen", "_ev_rebuilt") if value else ())
    directory._pool_base = {name: getattr(directory, name) for name in names}
    if hasattr(directory, "_evict_reclaim"):
        directory._pool_base["_evict_reclaim"] = directory._evict_reclaim
    for cls in (PoolOrder, HostPool) + ((PoolValue,) if value else ()):
        for name, method in vars(cls).items():
            if callable(method) and not name.startswith("__") and (name != "_evict_reclaim" or hasattr(
                    directory, name)):
                setattr(directory, name, method.__get__(directory, type(directory)))
    directory._init_pool()
