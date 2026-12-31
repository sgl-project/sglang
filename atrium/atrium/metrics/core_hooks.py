"""Hooks of the directory core (atrium/core/directory.py). The core holds ``self._mx = attach(self)`` (None when
metrics are off) and calls one method per site behind ``if self._mx is not None:``; everything below runs only when
metrics are on, on the directory's own thread, with the directory's clock (``Directory.now``: monotonic seconds in
the service).

What it records:
- per request at placement (``acquire``): ISL in blocks, matched / resumed blocks, source blocks per tier relative
  to the destination GPU, snapshot type and rewind, what limited the resume point (miss reason, with eviction
  "ghosts": the first key of every evicted unit, so a later request that wants it is a regret), prefix age;
- stage times the directory sees (placed, loads landed, prefill published, hand-off, finish);
- capacity per location every second of directory time (cheap totals) and a content census every
  ``ATRIUM_METRICS_CENSUS_S`` (FA in use / at rest by age, newest / superseded snapshots, temporary duplicates,
  likely-dead bytes); the core's own counters;
- evictions (rule, age, value), planned moves (level 2), decode-end and next-arrival forecasts vs actual.
Nothing here imports atrium.core (duck typing), so the core can import it at module load.
"""
import bisect
import collections
import functools
import math
import os
import random
import sys
import time

from . import schema as S

NAN = float("nan")
_GPU, _HOST, _GEN = "gpu", "host", "gen"
_MOVE_REASON = {"demote": S.R_DEMOTE, "spill": S.R_SPILL}  # the reasons of planned moves (Directory._plan_moves)


def enabled():
    """Whether metrics are on."""
    from . import get

    return get() is not None


def attach(directory):
    """CoreHooks for a new Directory, or None when metrics are off."""
    from . import get

    rec = get()
    if rec is None:
        return None
    return CoreHooks(directory, rec)


class Forecaster:
    """Online forecasts, recorded and scored against what happened; nothing decides on them (no reader in the core,
    the service or the adapters).
    decode_end: at hand-off, end = now + max_tokens x (seconds per output token, EMA of finished requests);
    next_arrival: at decode end, the gap to the next request that continues it = running median of observed gaps."""

    def __init__(self, rec):
        self.rec = rec
        self.osl = {}
        self.admit = {}
        self.spt = None  # seconds per output token
        self.n_spt = 0
        self.gap_edges = [0.0] + [10 ** (k / 10) for k in range(-20, 41)]  # 0.01 s .. 1e4 s
        self.gap_cnt = [0] * (len(self.gap_edges) + 1)
        self.n_gap = 0
        self._median = NAN  # cached; refreshed every 64 observed gaps
        self.ends = collections.OrderedDict()  # req -> (t_end, predicted gap)

    def note_osl(self, req, osl):
        if osl and osl > 0:
            self.osl[req] = osl

    def on_admit(self, req, t):
        osl = self.osl.get(req)
        if osl is None:
            return
        pred = t + osl * self.spt if self.spt is not None and self.n_spt >= 20 else NAN
        self.admit[req] = (t, pred, osl)

    def on_finish(self, req, t):
        a = self.admit.pop(req, None)
        self.osl.pop(req, None)
        if a is not None:
            t0, pred, osl = a
            if pred == pred:
                self.rec.forecast(t0, S.FC_DECODE_END, req, pred - t0, t - t0)
            spt = (t - t0) / osl
            self.spt = spt if self.spt is None else 0.98 * self.spt + 0.02 * spt
            self.n_spt += 1
        self.ends[req] = (t, self._median)
        if len(self.ends) > 200000:
            self.ends.popitem(last=False)

    def gap_median(self):
        if self.n_gap < 20:
            return NAN
        half, acc = self.n_gap / 2, 0
        for i, c in enumerate(self.gap_cnt):
            acc += c
            if acc >= half:
                lo = self.gap_edges[i - 1] if i > 0 else 0.0
                hi = self.gap_edges[i] if i < len(self.gap_edges) else lo * 1.26
                return math.sqrt(max(lo, 1e-3) * hi)
        return NAN

    def on_arrival(self, t, req, prev):
        """Request `req` arrived continuing request `prev` (which ended earlier): score the gap forecast."""
        e = self.ends.get(prev)
        if e is None:
            return
        t_end, pred = e
        gap = t - t_end
        if pred == pred:
            self.rec.forecast(t_end, S.FC_NEXT_ARRIVAL, req, pred, gap)
        self.gap_cnt[bisect.bisect_right(self.gap_edges, max(gap, 0.0))] += 1
        self.n_gap += 1
        if self.n_gap % 64 == 20:
            self._median = self.gap_median()


class CoreHooks:
    def __init__(self, d, rec):
        self.d = d
        self.rec = rec
        self.lv2 = rec.level >= 2
        cfg = d.cfg
        self.tpb = cfg.tokens_per_block
        self.fa_bpb = cfg.fa_block_bytes
        self.name = {st: rec.dev_id(st.loc.name, st.loc.kind, st.loc.role, st.loc.node) for st in d.states}
        self._tier = {}
        self.ghost = collections.OrderedDict()  # first key of an evicted FA tail -> (t, rule, blocks, age)
        self.ghost_snap = collections.OrderedDict()  # key at q-1 of an evicted snapshot -> (t, rule, q, age)
        self.ghost_max = int(os.environ.get("ATRIUM_METRICS_GHOSTS", "262144"))
        self.cap_dt = 1.0
        self.census_dt = float(os.environ.get("ATRIUM_METRICS_CENSUS_S", "1") or 1)
        self.next_cap = -math.inf
        self.next_census = -math.inf
        self.census_budget = float(os.environ.get("ATRIUM_METRICS_CENSUS_BUDGET", "0.02") or 0.02)
        self.census_wall_next = 0
        self.fc = Forecaster(rec)
        # schema v3: evict rows for 1 in `evict_every` units (hash of the unit, deterministic); candidate pools of
        # make_room, 1 in `cands_every` per location and scope; the location whose make_room runs now
        self.evict_every = max(1, int(os.environ.get("ATRIUM_METRICS_EVICT_EVERY", "1") or 1))
        self.cands_every = max(1, int(os.environ.get("ATRIUM_METRICS_CANDS_EVERY", "8") or 8))
        self._cands_n = collections.Counter()
        self._room_st = None
        self._room_need = NAN
        # sampled invariant check of the copy model: runs read by recent requests + a random sample of all runs
        self._recent = collections.deque(maxlen=16)
        self._sample_pool = []
        self._rng = random.Random(1)
        self.inv_k = int(os.environ.get("ATRIUM_METRICS_INV_K", "16"))
        self.strict = os.environ.get("ATRIUM_METRICS_STRICT", "") not in ("", "0")
        self._lc_drafter = {l.name for l in cfg.win if l.name == "dflash"}
        self.time_calls()
        self._req_row = {}  # request -> its placement row (while registered; plan_failed rewrites it)
        self.errors = 0
        self._core_cids = {}
        for st in d.states:
            rec.device(NAN, self.name[st], NAN, NAN, st.total_cap())
        rec.update_meta(tokens_per_block=self.tpb, fa_block_bytes=self.fa_bpb,
                        locations=[[st.loc.name, st.loc.kind, st.loc.role, st.loc.node, st.total_cap()]
                                   for st in d.states],
                        policy=cfg.policy.kind, rewind_tokens=cfg.rewind_tokens)

    def _err(self, where):
        self.errors += 1
        if self.errors <= 3:
            import traceback

            sys.stderr.write(f"[atrium-metrics] core hook {where} failed (recording goes on):\n")
            traceback.print_exc()

    # ------------------------------------------------------------------------------------------ helpers
    def tier(self, s, d):
        td = self._tier.get(d)
        if td is None:
            td = self._tier[d] = {}
        v = td.get(s)
        if v is None:
            sl, dl = s.loc, d.loc
            if s is d:
                v = S.TIER_LOCAL_VRAM if sl.kind == _GPU else S.TIER_LOCAL_HOST
            elif sl.kind == _GPU:
                v = S.TIER_GEN_VRAM if sl.role == _GEN else S.TIER_CTX_VRAM
            elif sl.node == dl.node:
                v = S.TIER_LOCAL_HOST
            else:
                v = S.TIER_GEN_HOST if self.d.node_role.get(sl.node) == _GEN else S.TIER_CTX_HOST
            td[s] = v
        return v

    def note_osl(self, req, osl):
        """The output length (max tokens) of a request, from whoever knows it in the directory's process."""
        self.fc.note_osl(req, osl)

    def arrival(self, t, req, prev):
        """Request `req` arrived continuing `prev` (session / tree knowledge of the caller)."""
        try:
            self.fc.on_arrival(t, req, prev)
        except Exception:  # noqa: BLE001
            self._err("arrival")

    # ------------------------------------------------------------------------------------------ request path
    def acquire(self, plan, st, req, lease):
        try:
            d = self.d
            now = d.now
            keys = plan.keys
            n = len(keys)
            q = plan.resume_blocks
            m = plan.matched_blocks
            src = [0, 0, 0, 0, 0, 0]
            td = self._tier.get(st)
            locs = set()
            for _r, a, b, s in plan._segs:
                v = td.get(s) if td is not None else None
                src[self.tier(s, st) if v is None else v] += b - a
                locs.add(s)
                self._recent.append(_r)
            sn = plan._snap
            if sn is None:
                sk, stier, rw = S.SK_NONE, -1, 0
            else:
                rw = sn.q - q
                sk = S.SK_SUPERSEDED if sn.succ else (S.SK_REWIND if rw > 0 else S.SK_NEWEST)
                stier = self.tier(sn.loc, st)
            miss, lost, lost_since, lost_rule = S.M_NONE, 0, NAN, -1
            if n:
                mt = d._match(keys, n) if plan.exclude_roles else m
                if mt > m:
                    miss = S.M_EXCLUDED
                elif q < m:
                    miss = S.M_NO_SNAPSHOT
                    g = self.ghost_snap.get(keys[m - 1])
                    gf = self.ghost.get(keys[m]) if g is None and m < n else None
                    if g is not None:
                        miss = S.M_SNAPSHOT_EVICTED
                        lost, lost_since, lost_rule = m - q, now - g[0], g[1]
                        self.rec.regret(now, req, 1, g[1], now - g[0], g[3], lost, d.cfg.cost_ms(q, lost))
                    elif gf is not None:
                        # the chain was cut right after the match (a cut between snapshots, e.g. a gen rank's local
                        # drop): the snapshot beyond went with it, so the resume point fell back to q
                        miss = S.M_EVICTED
                        lost, lost_since, lost_rule = m - q + min(gf[2], n - m), now - gf[0], gf[1]
                        self.rec.regret(now, req, 0, gf[1], now - gf[0], gf[3], lost, d.cfg.cost_ms(q, lost))
                elif m < n:
                    g = self.ghost.get(keys[m])
                    if g is not None:
                        miss = S.M_EVICTED
                        lost, lost_since, lost_rule = min(g[2], n - m), now - g[0], g[1]
                        self.rec.regret(now, req, 0, g[1], now - g[0], g[3], lost, d.cfg.cost_ms(m, lost))
                    elif m == 0:
                        miss = S.M_COLD
            loads = lease.loads
            lb = 0.0
            for mv in loads:
                lb += mv.nbytes
            name = self.name[st]
            if sn is not None:
                locs.add(sn.loc)
            row = (now, req, name, n, m, q, src[0], src[1], src[2], src[3], src[4], src[5], sk, stier, rw, miss,
                   plan.age, plan.est_cost, lost, lost_since, lost_rule, len(loads), lb, len(locs) if q else 0)
            self.rec.add(S.T_REQUEST, row)
            rr = self._req_row
            rr[req] = row
            if len(rr) > 200000:  # requests that never finish (abandoned before finish) must not accumulate
                del rr[next(iter(rr))]
            self.rec.stage(now, req, S.ST_PLACE, name, q * self.tpb)  # (load start = place when n_loads > 0)
        except Exception:  # noqa: BLE001 - a metrics bug must not break the directory
            self._err("acquire")

    def plan_failed(self, req, miss=S.M_LOAD_FAILED, now=None):
        """The engine side gave the request's plan up after acquire (no slots for a source, a gen source refused,
        the landing failed or timed out): it computes from 0. Writes a newer request row (a reader keeps the
        latest per request) with resumed 0 and the reason."""
        row = self._req_row.get(req)
        if row is None:
            return
        t = self.d.now if now is None else now
        r = list(row)
        r[0], r[5], r[15] = t, 0, miss
        r[6:12] = [0] * 6
        self.rec.add(S.T_REQUEST, tuple(r))

    def release(self, lease):
        try:
            rq = lease.req
            self.rec.stage(self.d.now, rq.ref, S.ST_LEASE_RELEASED, self.name.get(rq.loc, -1))
        except Exception:  # noqa: BLE001
            self._err("release")

    def publish_fa(self, req, st):
        self.rec.stage(self.d.now, req, S.ST_PREFILL_REPORTED, self.name.get(st, -1))

    def transfer_main(self, req, st):
        try:
            now = self.d.now
            self.rec.stage(now, req, S.ST_HANDOFF_DONE, self.name.get(st, -1))
            self.fc.on_admit(req, now)
        except Exception:  # noqa: BLE001
            self._err("transfer_main")

    def finish(self, req, rq):
        try:
            now = self.d.now
            if rq.loc.loc.role == _GEN:  # (a request that ends elsewhere was given up: no decode end)
                self.rec.stage(now, req, S.ST_DECODE_REPORTED, self.name.get(rq.loc, -1))
            self._req_row.pop(req, None)
            self.fc.on_finish(req, now)
        except Exception:  # noqa: BLE001
            self._err("finish")

    # ------------------------------------------------------------------------------------------ decisions
    def drop_unit(self, u, reason):
        """A unit is evicted (``Directory._drop_unit``, before the drop): eviction row, ghost for regret."""
        try:
            d = self.d
            now = d.now
            H = d.stats.H
            tier = self._tier_of(u)
            reason = S.EVR_CAPACITY if reason == "capacity" else S.EVR_OTHER
            src = u.src if 0 <= u.src < len(S.CAND_SRCS) - 1 else S.CS_UNKNOWN
            room = self.name.get(self._room_st, -1)
            N = self.evict_every
            if u.kind == "snap":
                sn = u.snap
                rule = S.EV_SUPERSEDED if sn.succ else (S.EV_DEAD if u.age > H else S.EV_OTHER)
                r = sn.run
                self._ghost(self.ghost_snap, r.keys[sn.q - 1 - r.pos0], (now, rule, sn.q, u.age))
                if N == 1 or (r.rid * 2654435761 + sn.q) % N == 0:
                    self.rec.evict(now, self.name[sn.loc], 1, rule, sn.total, 0, u.age, u.v, H, reason, tier, src,
                                   room, N)
                return
            run, a = u.run, u.a
            keep = N == 1 or (run.rid * 2654435761 + a) % N == 0
            if u.age > H:
                rule = S.EV_DEAD
            elif not u.snaps:
                rule = S.EV_NO_SNAPSHOT_TAIL
            elif d.pc.kind == "lru":
                rule = S.EV_LRU
            else:
                rule = S.EV_VALUE
            self._ghost(self.ghost, run.keys[a - run.pos0], (now, rule, run.end - a, u.age))
            per = {}
            for c in run.ext:
                if c.b > a:
                    per[c.loc] = per.get(c.loc, 0) + c.b - max(c.a, a)
            if not keep:
                return
            for sn in u.snaps:
                self.rec.evict(now, self.name[sn.loc], 1, rule, sn.total, 0, u.age, u.v, H, reason, tier, src, room, N)
            for st, nblk in per.items():
                self.rec.evict(now, self.name[st], 0, rule, nblk * self.fa_bpb, nblk, u.age, u.v, H, reason, tier, src,
                               room, N)
        except Exception:  # noqa: BLE001
            self._err("drop_unit")

    def drop_local(self, st, run, a, nblk, age):
        """A gen rank dropped offered copies itself (``Directory.drop_offered``, before the cut): the chain is cut at
        position a of run (nblk blocks of it there); eviction row (rule and reason "local") and ghost, so a later
        request that wanted the prefix counts it as evicted by a local drop."""
        try:
            d = self.d
            now = d.now
            self._ghost(self.ghost, run.keys[a - run.pos0], (now, S.EV_LOCAL, run.end - a, age))
            N = self.evict_every
            if N == 1 or (run.rid * 2654435761 + a) % N == 0:
                self.rec.evict(now, self.name[st], 0, S.EV_LOCAL, nblk * self.fa_bpb, nblk, age, NAN, d.stats.H,
                               S.EVR_LOCAL, S.EVT_OTHER, S.CS_UNKNOWN, -1, N)
        except Exception:  # noqa: BLE001
            self._err("drop_local")

    def _tier_of(self, u):
        """Where the core's d3 order puts unit u: superseded snapshot, idle beyond the dead age, value."""
        d = self.d
        pc = d.pc
        if pc.reclaim_order != "d3" or pc.kind != "value":
            return S.EVT_OTHER
        if u.kind == "snap" and u.snap.succ and not d._fork_valued(u.snap):
            return S.EVT_SUPERSEDED
        H = d._dead_age() if pc.ladder else d.stats.H
        return S.EVT_DEAD if u.age > H else S.EVT_VALUE

    def make_room(self, st, need):
        """Directory._make_room starts at st (needs `need` bytes): the location the next evictions make room at."""
        self._room_st = st
        self._room_need = need

    def cands(self, scope, c, out, st=None):
        """A candidate pool was ordered (scope 0: st's own demotion candidates, 1: drop candidates of the pool, for
        the location whose make_room runs). Sampled 1 in cands_every per location and scope."""
        try:
            st = st if st is not None else self._room_st
            dev = self.name.get(st, -1)
            k = (dev, scope)
            self._cands_n[k] += 1
            if (self._cands_n[k] - 1) % self.cands_every or not c:
                return
            ages = sorted(u.age for u in c)
            vals = sorted(u.v for u in c)
            n = len(c)
            tiers = collections.Counter(self._tier_of(u) for u in c)
            ns = sum(1 for u in c if u.src in (1, 3))
            p = out[0] if out else None

            def q(xs, f):
                return xs[min(len(xs) - 1, int(f * len(xs)))]
            self.rec.cands((self.d.now, dev, scope, n, ns, tiers[S.EVT_SUPERSEDED], tiers[S.EVT_DEAD],
                            tiers[S.EVT_VALUE], q(ages, 0.1), q(ages, 0.5), q(ages, 0.9), q(vals, 0.5),
                            p.age if p else NAN, p.v if p else NAN, self._tier_of(p) if p else -1,
                            p.src if p else -1, p.nbytes if p else NAN, self._room_need, self.cands_every))
        except Exception:  # noqa: BLE001
            self._err("cands")

    def _ghost(self, g, key, val):
        g[key] = val
        g.move_to_end(key)
        if len(g) > self.ghost_max:
            g.popitem(last=False)

    def plan_moves(self, u, st, t, reason):
        """Moves are being planned for unit u from st to t (``Directory._plan_moves``): level 2 decision row."""
        if not self.lv2:
            return
        try:
            src, dst = st.loc, t.loc
            r = _MOVE_REASON.get(reason, S.R_OTHER)
            if src.kind == _HOST and dst.kind == _HOST:
                r = S.R_HOST_MOVE
            self.rec.plan_move(self.d.now, self.name[st], self.name[t], r, 1 if u.kind == "snap" else 0, u.nbytes,
                               u.age, u.v)
        except Exception:  # noqa: BLE001
            self._err("plan_moves")

    def tier_copy(self, mv, chosen, landed):
        """A P-tier copy ended (core TierEvict._end_copy): level 2 transfer row, t = its victim chosen (with
        --stats-detail, else its start), t_start its start, t_end now; ok: it landed."""
        if not self.lv2:
            return
        try:
            src, dst = self.d.ls[mv.src], self.d.ls[mv.dst]
            self.rec.transfer(chosen, mv.t0, self.d.now, self.name[src], self.name[dst], S.P_NIC_READ, S.R_DEMOTE, 0,
                              mv.nbytes, 1, self.name[dst], None, int(landed))
        except Exception:  # noqa: BLE001
            self._err("tier_copy")

    # ------------------------------------------------------------------------------------------ capacity
    def tick(self, now):
        """Directory tick: a capacity row per location every second, a content census every census_dt."""
        rec = self.rec
        rec.note_time(now)
        if now < self.next_cap:
            return
        try:
            self.next_cap = now + self.cap_dt if now - self.next_cap > self.cap_dt else self.next_cap + self.cap_dt
            c0 = time.perf_counter_ns()
            census = now >= self.next_census and c0 >= self.census_wall_next
            if census:
                self.next_census = now + self.census_dt
            self._capacity(now, census)
            self.check_sample(now)
            dt = time.perf_counter_ns() - c0
            rec.hist(S.H["census_ns" if census else "capacity_sample_ns"], dt)
            if census:
                # a census walks every run and snapshot: at most `census_budget` of the wall time
                self.census_wall_next = c0 + dt / self.census_budget
            self._pull_counters()
        except AssertionError:
            raise
        except Exception:  # noqa: BLE001
            self._err("tick")

    _TIMED = ("lookup", "acquire", "release", "publish_fa", "publish_snapshot", "transfer_main", "finish", "complete",
              "abort", "report_free", "tick")

    def time_calls(self, every=4):
        """Time the directory's public calls (one in `every`, wall ns, histogram dir_<call>_ns): the directory's CPU
        per call type. Wraps the methods of this one Directory instance; nothing changes when metrics are off."""
        d, rec = self.d, self.rec
        n = [0]
        for name in self._TIMED:
            fn = getattr(d, name, None)
            if fn is None:
                continue
            hid = rec.hist_id(f"dir_{name}_ns", "ns")

            def timed(*a, _fn=fn, _hid=hid, **k):
                n[0] += 1
                if n[0] % every:
                    return _fn(*a, **k)
                c0 = time.perf_counter_ns()
                try:
                    return _fn(*a, **k)
                finally:
                    rec.hist(_hid, time.perf_counter_ns() - c0)

            functools.update_wrapper(timed, fn)
            setattr(d, name, timed)

    def check_sample(self, now):
        """Verify the copy model on a sample of runs: the main copies of each run tile its blocks exactly once
        and no secondary copy is a main copy. A violation is a row of the invariant table (and an AssertionError when
        ATRIUM_METRICS_STRICT is set, as in the tests)."""
        d = self.d
        runs = list(self._recent)
        self._recent.clear()
        pool = self._sample_pool
        if pool:
            runs += [pool[self._rng.randrange(len(pool))] for _ in range(min(self.inv_k, len(pool)))]
        live = d.lru_runs
        seen = set()
        bad = []
        for r in runs:
            if id(r) in seen or r not in live:
                continue
            seen.add(id(r))
            x = r.pos0
            for c in sorted((c for c in r.ext if c.main), key=lambda c: c.a):
                if c.secondary:
                    bad.append((r, S.INV_SECONDARY_MAIN, c.a))
                if c.a > x:
                    bad.append((r, S.INV_GAP, x))
                elif c.a < x:
                    bad.append((r, S.INV_OVERLAP, c.a))
                x = max(x, c.b)
            if x != r.end:
                bad.append((r, S.INV_GAP if x < r.end else S.INV_OVERLAP, x))
        self.rec.count(S.C["invariant_checked"], len(seen))
        for r, kind, pos in bad:
            loc = next((c.loc for c in r.ext if c.main), None)
            self.rec.invariant(now, self.name.get(loc, -1), r.rid, kind, pos)
        if bad and self.strict:
            raise AssertionError(f"copy model violated: {[(r, S.INVARIANTS[k], p) for r, k, p in bad]}")

    def _pull_counters(self):
        d, rec, ids = self.d, self.rec, self._core_cids
        for prefix, src in (("core_", d.counters), ("core_calls_", d.calls)):
            for k, v in list(src.items()):
                cid = ids.get((prefix, k))
                if cid is None:
                    cid = ids[(prefix, k)] = rec.counter_id(prefix + k)
                rec.set_count(cid, v)
        H = d.stats.H
        if H != math.inf:
            cid = ids.get("H")
            if cid is None:
                cid = ids["H"] = rec.counter_id("core_H_ms")
            rec.set_count(cid, int(H * 1e3))

    def _capacity(self, now, census):
        d, rec = self.d, self.rec
        nreq = collections.Counter(rq.loc for rq in d.reqs.values())
        content = self._census(now) if census else None
        rows = rec._bufs[S.T_CAPACITY]
        for st in d.states:
            cap = st.total_cap()
            used = st.total_used()
            ext = sum(st.external.values())
            fa, snap = st.main_bytes, st.snap_bytes
            row = (now, self.name[st], cap, used, ext, fa, snap, st.outgoing,
                   cap - used - ext, cap * (1.0 - st.low), cap * (1.0 - st.high), NAN, nreq.get(st, 0))
            if content is None:
                rows.append(row + _NO_CENSUS)
            else:
                c = content[st]
                dup = max(0.0, used - fa - snap)
                rl = sorted(self._runlen.get(st, ()))
                rls = (sum(rl) / len(rl), float(rl[min(len(rl) - 1, int(0.9 * len(rl)))]), float(rl[-1])) if rl \
                    else (NAN, NAN, NAN)
                rows.append(row + (1, c[0], c[1], c[2], c[3], c[12], c[13], c[15], dup, c[4], c[5], c[6], c[7],
                                   c[8], c[9], c[10], c[11], c[14], c[15], c[16], c[17], c[18], c[19], c[20],
                                   c[21], c[22]) + rls)
        rec.count(S.C["capacity_rows"], len(d.states))
        if census:
            rec.count(S.C["census_n"])

    def _census(self, now):
        """Per location, one walk over every run and snapshot:
        [0 fa_active, 1 fa_rest, 2 snap_newest, 3 snap_superseded, 4 dead, 5-9 age buckets, 10 n_runs, 11 n_snaps,
         12 snap_fork_confirmed, 13 snap_fork_candidate (secondary snapshots), 14 main, 15 secondary, 16 inflight,
         17-19 FA bytes of blocks with 1 / 2 / 3+ copies in the pool, 20 snap_target, 21 snap_drafter,
         22 snap_secondary].
        Also refreshes the run sample of the invariant check."""
        d = self.d
        H = d.stats.H
        e0, e1, e2, e3 = S.AGE_EDGES
        bpb = self.fa_bpb
        drafter = self._lc_drafter
        acc = {st: [0.0] * 10 + [0, 0] + [0.0] * 11 for st in d.states}
        runlen = self._runlen = {st: [] for st in d.states}  # v3: at-rest main blocks per run per location
        pool = self._sample_pool = []
        for r in d.lru_runs:
            pool.append(r)
            rest = {}
            for c in r.ext:
                if c.main and not c.pins:
                    rest[c.loc] = rest.get(c.loc, 0) + c.b - c.a
            for st, nb in rest.items():
                runlen[st].append(nb)
            age = now - r.last_use
            k = 5 if age < e0 else 6 if age < e1 else 7 if age < e2 else 8 if age < e3 else 9
            dead = age > H
            ext = r.ext
            for c in ext:
                a = acc[c.loc]
                nb = (c.b - c.a) * bpb
                if c.main:
                    a[14] += nb
                    if c.pins:
                        a[0] += nb
                    else:
                        a[1] += nb
                        a[k] += nb
                        if dead:
                            a[4] += nb
                elif c.secondary:
                    a[15] += nb
                else:
                    a[16] += nb
            if len(ext) == 1:
                c = ext[0]
                acc[c.loc][17] += (c.b - c.a) * bpb
            else:
                self._multiplicity(ext, acc, bpb)
            for st in r.locs:
                acc[st][10] += 1
        for sn in d.lru_snaps:
            a = acc[sn.loc]
            age = now - sn.last_use
            nb = sn.total
            if getattr(sn, "kind", "end") == "fork":
                a[12] += nb
            else:
                a[3 if sn.succ else 2] += nb
            a[5 if age < e0 else 6 if age < e1 else 7 if age < e2 else 8 if age < e3 else 9] += nb
            if age > H:
                a[4] += nb
            a[11] += 1
            for lc, x in sn.nbytes.items():
                a[21 if lc in drafter else 20] += x
        for st in d.states:
            a = acc[st]
            for sn in getattr(st, "secondary_snaps", ()):
                a[13] += sn.total
                a[22] += sn.total
        return acc

    @staticmethod
    def _multiplicity(ext, acc, bpb):
        """FA bytes per location by the number of copies the block has (1, 2, 3+): a sweep over the copies' ends."""
        pts = sorted({x for c in ext for x in (c.a, c.b)})
        for lo, hi in zip(pts, pts[1:]):
            cov = [c for c in ext if c.a <= lo and c.b >= hi]
            if not cov:
                continue
            k = 17 if len(cov) == 1 else 18 if len(cov) == 2 else 19
            nb = (hi - lo) * bpb
            for c in cov:
                acc[c.loc][k] += nb


_NO_CENSUS = (0,) + (NAN,) * 14 + (-1, -1) + (NAN,) * 12  # census 0, then every content column (schema "capacity")
