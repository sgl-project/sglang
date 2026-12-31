"""The directory: where every FA block and window snapshot lives, leases, main copies, and the policy's reactions.

Structure:
- a trie of immutable key runs (`Run`); a per-key dict maps key -> run (positions come from the caller's key
  sequence, so the dict holds no offsets). Prefix chaining of keys makes the indexed set prefix-closed, so the
  longest present prefix is a binary search over the request's keys (O(log n) probes).
- per run, a short list of copies (`Copy`, intervals of blocks at one location) and a sorted list of snapshots.
- per call the work is O(runs on the path + copies touched); the only per-block work is the key index itself
  (bulk insert of new keys at publish, bulk delete at drop).
"""
from __future__ import annotations

import bisect
import collections
from collections import OrderedDict
from itertools import repeat

from ..metrics import core_hooks as _metrics_hooks
from .capacity import HostLocState, LocState
from .config import ABLATE, GEN, GPU, HOST, CTX, require_priors
from .ctxhold import LIVE, CtxHold
from .ctxtier import CtxTier, enable_tier
from .eligible import CAND_LOCAL, CAND_LOCAL_SAMPLE, CAND_SAMPLE, CAND_SCAN, LEASED, LOCAL, Eligible
from .enginecopies import EngineCopies
from .evicthint import EvictHint
from .heldcopies import HeldCopies
from .hostpool import enable_pool
from .introspection import Introspection
from .onepool import OnePool
from .leasemoves import LeaseMoves
from .paths import cost, rate
from .respill import Respills
from .reusestats import ForkStats, ReusePredictor, ReuseStats
from .resume import below, best_snap, first_in, pred_snap, rest_mains, run_may_be_in, snap_may_be_in
from .snapoffer import SnapOffers
from .staging import Staging
from .transferholds import TransferHolds
from .types import Copy, Drop, Lease, Move, Plan, Run, Snap
from .yields import Yields


class Req:
    __slots__ = ("ref", "keys", "loc", "pins", "snap_res", "lease", "cold", "first", "later", "cls", "mt", "snap_at",
                 "rb", "rest", "planned", "hold", "ses")
    def __init__(self, ref, keys, loc):
        self.ref, self.keys, self.loc = ref, keys, loc
        self.cold = False  # resumed less than cold_frac of its prompt (marks its new runs cold)
        self.first = None  # key of its first block to compute while it is in the in-flight index (in-flight dedupe)
        self.later = None  # that key while it does not compute yet (acquired with dedupe_source=False): dedupe_source
        self.cls = None  # system-prompt class (caller's meta), else the chain's first key
        self.mt = 0  # max_tokens (caller's meta)
        self.snap_at = ()  # fork points it snapshots during its prefill (its plan's), and their rewind tail (blocks)
        self.rb = 0
        self.pins = []  # [(run, a, b, LocState)]
        self.snap_res = []  # [(LocState, bytes by lifecycle)] snapshot working copies
        self.lease = None
        self.planned = None  # planned_apart: {pool: bytes} its landing's working copies hold in its location's used
        self.hold = None  # transfer_holds: the Lease holding what its engine reads at its pick (transferholds.py)
        self.ses = None  # evict_session: its prompt's session (evictsession.py)


class Unit:
    """A victim candidate: a tail of a run (FA [a, end) plus the snapshots that die with it), a standalone
    snapshot, or (for demotion) the at-rest copies of a run at one location (with move_leased, `leased`: its main
    copies there that only readers hold, moved under them)."""
    __slots__ = ("kind", "run", "a", "snaps", "snap", "copies", "nbytes", "v", "age", "src", "leased", "sup")
    def __init__(self, kind, v, age, nbytes, run=None, a=0, snaps=(), snap=None, copies=()):
        self.kind, self.v, self.age, self.nbytes = kind, v, age, nbytes
        self.run, self.a, self.snaps, self.snap, self.copies = run, a, snaps, snap, copies
        self.src = -1  # (metrics) where the candidate came from: a CAND_* of eligible.py (oldest-first scan / sample)
        self.leased = False
        self.sup = None  # (a snapshot's superseded state as _snap_unit read it, through Directory._view)


def _slice(slots, i, j):
    return None if slots is None else slots[i:j]


def _concat(x, y):
    return None if x is None or y is None else x + y


def _slots_at(src, x, y):
    """Blocks [x, y) of (first position, per-block slots), or None when not known (or out of range)."""
    if src is None:
        return None
    p0, s = src
    if x < p0 or y - p0 > len(s):
        return None
    return s[x - p0:y - p0]


class Directory(Respills, CtxHold, EngineCopies, LeaseMoves, EvictHint, Introspection, Staging, SnapOffers, Eligible,
                Yields, OnePool, HeldCopies, TransferHolds):
    #: moves of a retried spill given up in a row (_respill) before an unreadable location's main copies are dropped and
    #: a readable one's next plan backs off
    RESPILL_TRIES = 3
    def __init__(self, cfg, locations, node_roles=None):
        """`node_roles`: {node: role} of nodes with no GPU location here (a generation node whose GPUs run without
        atrium while atrium.hostd keeps its host memory in the pool); a node's role is otherwise its GPUs'. It decides
        how that node's host memory is read (PathConfig.host_read_via_nic)."""
        self.cfg = cfg
        self.pc = cfg.policy
        bad = set(self.pc.ablate) - set(ABLATE)
        if bad:
            raise ValueError(f"ablate: unknown rule(s) {sorted(bad)}; known: {ABLATE}")
        if self.pc.handoff_main not in ("gen", "ctx"):
            raise ValueError(f"handoff_main {self.pc.handoff_main!r}: 'gen' or 'ctx' ('keep' was removed)")
        if self.pc.green != "watermark":
            raise ValueError(f"green {self.pc.green!r}: 'watermark' (the forecast green line was removed)")
        if self.pc.ctx_private_copies and self.pc.copies and CTX in self.pc.copies_at:
            raise ValueError("ctx_private_copies: a ctx GPU's cache is its engine's own: keep 'ctx' out of copies_at")
        if self.pc.reuse_model not in ("survival", "predict"):
            raise ValueError(f"reuse_model {self.pc.reuse_model!r}: 'survival' or 'predict' ('hazard' was deleted)")
        self.states = []
        self.ls = {}
        self._running_unread = any(loc.running_unread for loc in locations)  # (a plan may stop before running pages)
        state, host = LocState, HostLocState
        if self.pc.ctx_pool and self.pc.ctx_victim_tier:
            from .tierstate import TierHostLocState, TierLocState
            state, host = TierLocState, TierHostLocState
        host = host if self.pc.host_secondary_once else state  # (a host's secondary copies count once: HeldSecondary)
        for i, loc in enumerate(locations):
            loc.id = i
            st = (host if loc.kind == HOST else state)(loc, cfg)
            self.states.append(st)
            self.ls[loc] = st
        self.node_role = {}
        self.host_of = {}
        self._gpu_roles = {}  # node -> the roles of its GPU locations (host_ctx)
        for st in self.states:
            l = st.loc
            if l.kind == GPU:
                self.node_role.setdefault(l.node, l.role)
                self._gpu_roles.setdefault(l.node, set()).add(l.role)
            else:
                self.host_of[l.node] = st
        for node, role in (node_roles or {}).items():
            self.node_role.setdefault(node, role)
        self._targets = {st: self._target_list(st) for st in self.states}
        # flip-only targets (PolicyConfig.flip_targets): GPU locations of those roles, for every other location
        self._flip_to = ({st: [t for t in self.states if t.loc.kind == GPU and t.loc.role in self.pc.flip_targets
                               and t is not st and t not in self._targets[st]] for st in self.states}
                         if self.pc.flip_targets else {})
        self._cost_cache = {}
        self._rate_cache = {}
        pc = self.pc
        # secondary copies: locations whose occupancy grew since the last settle (secondary copies there may have to
        # be reclaimed)
        self._grew = set()
        if pc.copies:
            for st in self.states:
                st.sink = self._grew
        self.reads_cached = bool(pc.evict_global and pc.ctx_pool and not pc.ctx_pool_room)
        if pc.ctx_pool:
            for st in self.states:
                if st.loc.kind == GPU and st.loc.role == CTX:
                    st.accept_reserve = pc.ctx_pool_reserve
                    st.pool_cap = pc.ctx_pool_cap
                    st.room_by_pool = pc.ctx_pool_room and len(st.cap) > 1  # (until its rank says otherwise)
        CtxTier._init_tier(self)
        for st in self.states:
            self._targets[st].sort(key=lambda t, st=st: self.path_cost(st, t))
            st.planned_on = bool(pc.planned_apart and st.working is None)
        # largest rewind tail any snapshot carries: the configured one
        self.rb_max = cfg.rewind_blocks
        #: no window lifecycle (full attention or MLA only): every block whose FA is resident is a resume point, so a
        #: request resumes at its longest resident prefix; with window lifecycles only where a snapshot serves it
        self.block_resume = not cfg.win
        self.fork = ForkStats(require_priors(pc))  # (a feature on without its workload priors stops here)
        self.price = 0.0  # fork-point space price: value per byte of the cheapest units dropped for capacity (EWMA)
        self.index = {}
        self.lru_runs = OrderedDict()
        self.lru_snaps = OrderedDict()
        # superseded snapshots (a newer snapshot exists further along the chain), in the order they were superseded;
        # fork points (used while superseded) are not in it: they are valued by their hazard, not as superseded
        self.sup_snaps = OrderedDict()
        self._init_hint()  # (evict_hint; capacity drops by idle time)
        self._init_eligible()  # (what the scans of a location found its runs to be, until they change: eligible.py)
        self._init_one_pool()  # (one_pool: the writers' scan indexes and the parked runs, onepool.py)
        self._rest_init()  # (gen_rest_host, chosen once: respill.py)
        self.reqs = {}
        self.leases = {}
        self.moves = {}
        self._dead_snaps = {}  # Snap -> its drops: gone from the directory, its pages held until its leases end
        self._dead_runs = {}  # runs of no key: the copies past a cut that a lease or a pin holds (_cut_holders)
        self.offer_gen = 0  # the last generation given to an offer listing (LocState.offer_runs' values, Snap.offered)
        # (run, LocState) -> Respill, for main copies left at rest on a gen whose spill a reader put off, failed or (on an
        # unreadable location) found no room: tick plans them again or, unreadable, drops them
        self._respill = {}
        self._freed = set()  # locations that gained room since the last settle (LocState.gained)
        self._failed = set()  # retried spills given up since the last settle (their own room wakes them not)
        for st in self.states:
            st.gains = self._freed
        self.moves_by_run = {}  # run -> in-flight FA moves of its blocks
        #: in-flight dedupe (PolicyConfig.dedupe): key of the first block a registered request computes -> requests
        self.inflight = {}
        self.stats = ReuseStats(self.pc)
        self.pr = ReusePredictor(self.pc, cfg.tokens_per_block) if self.pc.reuse_model == "predict" else None
        self.version = 0
        self.n_snap = 0
        self.calls = collections.Counter()
        self.counters = collections.Counter()
        self._lease_ids = 0
        # ids of runs and moves, one sequence per directory: no state shared between directories (a service,
        # a test's worlds), and the same ids a directory gave as the only one of its process; a range
        # iterator, not itertools.count: copy.deepcopy copies a directory (Python 3.14 copies no itertools object)
        self._ids = iter(range(1, 1 << 63))
        self.now = 0.0
        #: (age s, bytes) of units dropped for capacity, when the owner sets a list here (a
        #: long-running service does not, so it does not grow without bound)
        self.drop_ages = None
        self._mx = _metrics_hooks.attach(self)  # metrics hooks (ATRIUM_METRICS >= 1); None when off
        #: policy kind "oracle" (an upper bound, never deployable): knowledge of the
        #: future. next_use(run, pos, end, now) -> (seconds to the next request that resumes through block pos of
        #: run, first position in [pos, end) it no longer covers); snap_use(snap, now) -> seconds to the next request
        #: this snapshot serves; inf when nothing ever will.
        self.next_use = None
        self._oracle_alive = self.pc.kind == "oracle" and self.pc.oracle_level == "alive"
        self.snap_use = None
        self._view = LIVE  # what _tail_unit / _snap_unit read: the directory itself, or a dry run's overlay (DryRoom)
        self._fixed_sample = None  # (evict_global) one random sample for all the scans of a _room_for call
        self._skip_stops = 0  # candidate scans that stopped at their skip limit (_cands)
        self._ops = self._tick_ops = 0  # evict_global: drops and moves to make room, this call and this tick
        self._room_pend = {}  # evict_global: {LocState: {target: [bytes, drops]}} of a unit there that waits
        self._osample = None  # oracle: cached candidate lists to sample from (refreshed every few scans)
        self._init_staging()  # (prefix streaming: staging moves and gen-landing grants, none until a stage)
        if self._tier:
            enable_tier(self)
        if self.pc.host_pool:
            enable_pool(self)
        if pc.secondary_held:
            self._touch = self._touch_held if self._op is None else self._touch_held_op  # (heldcopies.py)
    # ================================================================== public API
    def lookup(self, keys, now=None, _observe=True, exclude_roles=None):
        """Longest usable resume point for `keys`, where its FA blocks and window snapshot are, and the cost of the
        rest. A resume point is a position a window snapshot serves; without window lifecycles every resident FA block
        is one (`block_resume`). Pure except for what it learns (the reuse-age statistic, the age ladder's
        `Run.long_idle`, the reuse predictor's labels) and its counters. `exclude_roles` (e.g. ("gen",)): GPU locations
        of these roles, and any Location object in it, are not read; the plan stops before the first block whose only
        main copy is there, unless that copy is the source of a move in flight (the load then reads the move's
        destination once it lands). At a `running_unread` location it also stops before a running request's copy."""
        if not exclude_roles and not self._running_unread:
            return self._lookup(keys, now, _observe)
        exclude_roles = tuple(exclude_roles or ())
        p = self._lookup(keys, now, _observe)
        cut = self._excluded_cut(p, exclude_roles)
        if cut is None:
            p.exclude_roles = exclude_roles
            return p
        full, why = p.matched_blocks, self._cut_why
        while cut is not None:
            self.counters["lookup_cut_excluded"] += 1
            p = self._lookup(keys[:cut], now, False)
            cut = self._excluded_cut(p, exclude_roles)
        # the plan is for the whole chain (acquire registers all of it); only its resume point was cut
        p.keys = keys
        p.cut, p._cut_at = (full, why[0], why[1]), why  # (the full match, where and why the first cut fell)
        p.est_cost = self.cfg.cost_ms(p.resume_blocks, len(keys) - p.resume_blocks)
        p.exclude_roles = exclude_roles
        return p
    def _lookup(self, keys, now, _observe):
        """`lookup` that reads every location."""
        self.calls["lookup"] += 1
        if now is not None:
            self.now = now
        cfg = self.cfg
        n = len(keys)
        m = self._match(keys, n)
        if m == 0:
            p = Plan(keys, 0, [], None, cfg.cost_ms(0, n), 0, float("nan"), self.version, snap_rb=cfg.rewind_blocks)
            if self.pc.dedupe and n:
                self._pending(p, keys, 0, n)
            return p
        r0 = self.index[keys[m - 1]]
        segs = self._path(r0, m)
        # (block_resume: the index is prefix-closed and every indexed block has one main copy, so [0, m) is resident)
        q, snap = (m, None) if self.block_resume else best_snap(segs, self.rb_max)
        srcs, psegs = [], []
        for r, lo, hi in reversed(segs):
            hi2 = min(hi, q)
            if lo >= hi2:
                break
            for c in sorted((c for c in r.ext if c.main and c.a < hi2 and c.b > lo), key=lambda c: c.a):
                a, b = max(c.a, lo), min(c.b, hi2)
                psegs.append((r, a, b, c.loc))
                if srcs and srcs[-1][0] is c.loc.loc and srcs[-1][2] == a:
                    srcs[-1] = (c.loc.loc, srcs[-1][1], b)
                else:
                    srcs.append((c.loc.loc, a, b))
        age = self.now - r0.last_use
        if q > 0 and _observe:
            self.stats.observe(age)
            if self.pc.ladder or self._hint:  # (a capped gap; with evict_value a return: evicthint.py)
                self._hint_seen(r0, keys, age)
        snap_src = (snap.loc.loc, snap.q) if snap is not None else None
        p = Plan(keys, q, srcs, snap_src, cfg.cost_ms(q, n - q), m, age, self.version, psegs, snap)
        pc = self.pc
        rb = cfg.rewind_blocks
        p.snap_rb = rb
        if pc.dedupe and m < n:
            self._pending(p, keys, m, n)
        if self.pr is not None and m < n:
            self.pr.used(keys[m], self.now)  # (a sampled run that was dropped and is wanted again)
        if pc.fork_snapshots and q + pc.fork_min_blocks <= m < n:
            # fork on its first resume: the request recomputes [q, m) and snapshots the window at m on its way
            nb = sum(cfg.snapshot_bytes(m, rb).values())
            if self.fork.value(1, 0.0) * cfg.cost_ms(q, m - q) / max(nb, 1) >= self.price:
                p.snap_at = [m]
            else:
                self.counters["fork_below_price"] += 1
        return p
    def _pending(self, p, keys, m, n):
        """In-flight dedupe: a registered request whose first block to compute is this chain's block m is computing it;
        `pending_blocks`: the blocks past m a wait for its prefill end lets this chain resume from (dedupe_reach)."""
        lst = self.inflight.get(keys[m])
        if not lst:
            return
        # (block_resume: every block rq publishes is a resume point, up to where this chain leaves rq's)
        own = self.pc.dedupe_reach != "snap" and not self.block_resume
        best, bn = None, 0
        for rq in lst:
            k = rq.keys
            hi = min(n, len(k))
            lo = m  # keys equal at m; the last equal position below hi
            while lo + 1 < hi:
                mid = (lo + hi) // 2
                if k[mid] == keys[mid]:
                    lo = mid
                else:
                    hi = mid
            d = lo + 1  # this chain leaves rq's at block d
            if own:
                # a resume point is a snapshot: rq's end snapshot covers [end - rb, end] (its rewind tail), a fork
                # point q in (m, d] is one itself; beyond the tail the wait gains nothing (on hardware such waits
                # parked requests and timed out)
                r = m
                for q in rq.snap_at + (len(k),):
                    if m < q <= d:
                        r = max(r, q)
                    elif q > d and q - rq.rb <= d:
                        r = d
                d = r
            if d - m > bn:
                best, bn = rq, d - m
        if best is not None:
            p.pending_ref, p.pending_blocks = best.ref, bn

    def _excluded_cut(self, plan, roles):
        """First chain position of `plan` whose FA main copy is a GPU of an excluded role and not the source of a move
        in flight (or, at a `running_unread` location, a running request's copy), or None."""
        if not plan.resume_blocks:
            return None
        for i, (r, a, b, st) in enumerate(plan._segs):
            cut = None
            if self._excluded(st, roles):
                x = a
                for mv in sorted(self.moves_by_run.get(r, ()), key=lambda m: m.a):
                    if mv.src is st.loc and mv.a <= x < mv.b:
                        x = mv.b
                if x < b:
                    cut = x
                    self._cut_why = (x, f"{st.loc.kind}_{st.loc.role}", plan._segs[i:], st)
            if st.loc.running_unread:
                x = min((max(a, c.a) for c in r.ext if c.loc is st and c.pins and c.a < b and c.b > a), default=b)
                if x < (b if cut is None else cut):
                    self.counters["lookup_cut_gen_running"] += 1
                    self._cut_why = (x, f"{st.loc.kind}_{st.loc.role}", (), st)
                    return x
            if cut is not None:
                return cut
        return None

    @staticmethod
    def _excluded(st, roles):
        """Location st is one a plan excluding `roles` (roles, and Location objects) does not read."""
        return st.loc.kind == GPU and st.loc.role in roles or any(x is st.loc for x in roles)

    def credit(self, plan, now=None, probe=None):
        """The recency and value credit acquire gives a plan's matched prefix, with no lease and no registration (an
        arrival's probe under lease_at_read): the LRU touch of the path, the one-request-chain and cold marks, the
        reuse predictor's labels; not the session's turn count, which the request's own acquire adds. O(path).
        `probe`: the probe's name (probe_left)."""
        self.now = self.now if now is None else now
        self._credit_matched(plan, False)
        if self._es is not None:
            self._es_arrive(plan, plan.keys, probe=probe)

    def _credit_matched(self, plan, turns):
        if plan.matched_blocks:
            r = self.index[plan.keys[plan.matched_blocks - 1]]
            self._touch_path(r)
            if self._hint:
                self._hint_matched(r)
            if self.pr is not None:
                x = r
                while x is not None:
                    self.pr.used(x.keys[0], self.now)
                    if turns and (x.parent is None or x.parent.pos0 == 0):
                        x.turns += 1  # (the lineage root: one more request resumed through the session)
                    x = x.parent
            if plan.resume_blocks:
                while r is not None:  # resumed through: no longer a cold one-shot chain
                    r.cold = False
                    r = r.parent

    def acquire(self, plan, dst, req_ref, now=None, keys=None, meta=None, dedupe_source=True):
        """Lease the plan's sources and register request `req_ref` with its working copy at `dst`. Returns a Lease whose
        `loads` are the moves (source -> dst) the mover must perform; release the lease when they landed. `keys`: the
        request's whole chain when the plan was looked up on a prefix of it (later calls -- publish, hand-off, finish --
        then cover the whole chain). `dedupe_source` False: the request does not compute yet (an engine's queued request
        whose landing starts early); in-flight dedupe makes no lookup wait for it until dedupe_source(req_ref)."""
        self.calls["acquire"] += 1
        if now is not None:
            self.now = now
        if plan.version != self.version:
            plan = self.lookup(plan.keys, _observe=False, exclude_roles=plan.exclude_roles)
        if req_ref in self.reqs:
            raise KeyError(f"request {req_ref!r} already registered")
        st = self.ls[dst]
        rq = Req(req_ref, plan.keys if keys is None else keys, st)
        rq.cold = plan.resume_blocks < self.pc.cold_frac * len(rq.keys)
        if meta:  # engine-visible request facts for the reuse predictor: max_tokens, system-prompt class
            rq.mt = int(meta.get("max_tokens", 0) or 0)
            rq.cls = meta.get("cls")
        if self.pc.dedupe and plan.matched_blocks < len(rq.keys):
            rq.first = rq.keys[plan.matched_blocks]
            rq.snap_at = tuple(plan.snap_at or ())
            rq.rb = plan.snap_rb
            if dedupe_source:
                self.inflight.setdefault(rq.first, []).append(rq)
            else:
                rq.later, rq.first = rq.first, None
        loads, ranges, unoffered = [], [], []
        pick = self.pc.copies
        pl = {} if st.planned_on else None  # (planned_apart: what the loads' working copies add to used here)
        for r, a, b, src in plan._segs:
            if src is st:
                self._range_add(r, a, b, st, "pins", 1)
                rq.pins.append((r, a, b, st))
            else:
                for x, y, s in (self._pick_sources(r, a, b, src, st) if pick else ((a, b, src),)):
                    if s is st:  # a secondary copy right here: zero load
                        self._ensure_copy(r, x, y, st, main=False, pin=1)
                        self.counters["load_local_bytes"] += st.fa_bytes(y - x)
                    else:
                        self._range_add(r, x, y, s, "leases", 1)
                        ranges.append((r, x, y, s))
                        u0 = dict(st.used) if pl is not None else None
                        self._unoffer(r, x, y, st, unoffered, mains=False)  # (the landing's pages replace them)
                        self._ensure_copy(r, x, y, st, main=False, pin=1)
                        for p in u0 or ():
                            pl[p] = pl.get(p, 0.0) + st.used[p] - u0[p]
                        loads += self._loads(r, x, y, s, dst, plan.exclude_roles)
                        if s is not src:
                            self.counters["load_from_secondary_bytes"] += st.fa_bytes(y - x)
                    rq.pins.append((r, x, y, st))
            self._merge(r)
        sn = plan._snap
        if sn is not None:
            if sn.secondary:
                self._snap_promote(sn)  # a speculative candidate proved useful: a fork snapshot from now on
            elif self.pc.fork_snapshots and (sn.kind == "fork" or sn.succ):
                # a resume at a fork point (a snapshot with a continuation beyond it): its hazard learns
                if sn.fork_uses == 0:
                    sn.kind = "fork"
                    sn.fork_uses = 1
                    self.fork.on_create()
                    self.sup_snaps.pop(sn, None)
                else:
                    self.fork.on_use(sn.fork_uses, self.now - sn.last_fork_use)
                    sn.fork_uses += 1
                sn.last_fork_use = self.now
                self.counters["fork_hits"] += 1
            sn.leases += 1
            self._cmark.add(sn.run)  # (a changed run: what the scans knew of it is unknown again, eligible.py)
            self.stats.observe_snapshot(bool(sn.succ) and sn.kind != "fork")
            self._touch_snap(sn)
            if sn.loc is not st:
                st.add_bytes(sn.nbytes)
                rq.snap_res.append((st, sn.nbytes))
                for lc, n in (sn.nbytes.items() if pl is not None else ()):
                    pl[st.lc_pool[lc]] = pl.get(st.lc_pool[lc], 0.0) + n
                loads.append(Move(sn.loc.loc, dst, "snap", sn.total, "load", snap=sn, id=next(self._ids)))
        self._credit_matched(plan, True)
        if self._es is not None:
            self._es_arrive(plan, rq.keys, rq)
        if pl:
            rq.planned = pl
            st.add_planned(pl)
        self._lease_ids += 1
        lease = Lease(self._lease_ids, rq, ranges, sn, loads, self.now, secure=self._to_secure(plan._segs),
                      pins=self._to_pin(ranges))
        if self._yix is not None:  # (d_yield: its path is read until its release, core/yields.py)
            lease.yread = self._yield_lease(plan)
        self._snap_secure(lease)  # (an offered snapshot: its process confirms it first, snapoffer.py)
        for mv in loads:
            if mv.after is not None:
                mv.after.followers.append((lease, mv.run, mv.a, mv.b))
        self.leases[lease.id] = lease
        rq.lease = lease
        self.reqs[req_ref] = rq
        if self._mx is not None:
            self._mx.acquire(plan, st, req_ref, lease)
        self.version += 1
        lease.drops = self._settle(unoffered)
        return lease

    def _pick_sources(self, r, a, b, src, dst):
        """Secondary copies: per piece of [a, b) (main copy at src), the copy nearest to dst among the main copy and
        secondary copies: [(x, y, LocState)]."""
        cands = [c for c in r.ext if c.a < b and c.b > a
                 and ((c.secondary and not c.offered and not (c.pins and c.loc.loc.running_unread))
                      or (c.main and c.loc is src))]
        if all(c.main for c in cands):
            return ((a, b, src),)
        pts = sorted({a, b} | {x for c in cands for x in (c.a, c.b) if a < x < b})
        out = []
        for x0, x1 in zip(pts, pts[1:]):
            best, bk = src, None
            for c in cands:
                if c.a <= x0 and c.b >= x1:
                    k = (self._rate(c.loc, dst), c.main)
                    if bk is None or k > bk:
                        best, bk = c.loc, k
            if out and out[-1][2] is best and out[-1][1] == x0:
                out[-1] = (out[-1][0], x1, best)
            else:
                out.append((x0, x1, best))
        return out

    def _loads(self, r, a, b, src, dst, roles=()):
        """Load moves for blocks [a, b) of r from src: parts whose source copy is the source of an in-flight move
        read that move's destination after it lands. With `load_moving_source`, a gen GPU source the plan may read
        (not of the excluded `roles`) is read at once: its lease keeps the copy until the read ends, and the move
        completes under it."""
        out = []
        x = a
        moving = self.moves_by_run.get(r, ())
        if moving and self.pc.load_moving_source and src.loc.role == GEN and not self._excluded(src, roles):
            moving = ()  # (the plan reads the gen's copy itself)
        for mv in sorted(moving, key=lambda m: m.a):
            if mv.src is not src.loc or mv.b <= x or mv.a >= b:
                continue
            lo, hi = max(x, mv.a), min(b, mv.b)
            if lo > x:
                out.append(Move(src.loc, dst, "fa", src.fa_bytes(lo - x), "load", run=r, a=x, b=lo, id=next(self._ids)))
            out.append(Move(mv.dst, dst, "fa", src.fa_bytes(hi - lo), "load", run=r, a=lo, b=hi, after=mv,
                            id=next(self._ids)))
            x = hi
        if x < b:
            out.append(Move(src.loc, dst, "fa", src.fa_bytes(b - x), "load", run=r, a=x, b=b, id=next(self._ids)))
            if src.loc.role == GEN:
                busy = any(c.pins for c in r.ext if c.loc is src and c.a < b and c.b > x)
                self.counters["load_from_gen_inflight_bytes" if busy else "load_from_gen_rest_bytes"] += \
                    src.fa_bytes(b - x)
        return out

    def release(self, lease):
        """The lease's reads are over: sources may be moved or dropped again."""
        self.calls["release"] += 1
        drops = []
        if lease.released:
            return drops
        lease.released = True
        self.leases.pop(lease.id, None)
        if lease.yread:
            self._yield_unlease(lease.yread, lease.yfl)
        self._unplan(lease.req)
        for r, a, b, s in lease.ranges:
            self._range_add(r, a, b, s, "leases", -1)
            self._reap(r, a, b, drops, "read_done")
            self._merge(r)
        if self._respill:
            self._respill_rearm([(r, s) for r, a, b, s in lease.ranges])
        if lease.snap is not None:
            lease.snap.leases -= 1
            self._cmark.add(lease.snap.run)
            if not lease.snap.leases and lease.snap in self._dead_snaps:  # (drop_failed_snap: its last read ended)
                lease.snap.loc.add_bytes(lease.snap.nbytes, -1)
                drops += self._dead_snaps.pop(lease.snap)
        if self._mx is not None and not (lease.grant or lease.hold):
            self._mx.release(lease)
        self.version += 1
        return self._settle(drops)

    def publish_fa(self, keys, a, b, location, slots=None, req=None, now=None):
        """Blocks [a, b) of `keys` are resident at `location` (its engine's pages: add_fa's `engine`). New
        blocks get their main copy there; blocks that already have a main copy become a working copy of `req` (or,
        without a request, are redundant and come back as a drop order). Blocks beyond a gap are not recorded."""
        self.calls["publish_fa"] += 1
        if now is not None:
            self.now = now
        drops = []
        st = self.ls[location]
        rq = self.reqs.get(req) if req is not None else None
        b = min(b, len(keys))
        if a >= b:
            return drops
        m = self._match(keys, b)
        if m < a:
            self.counters["publish_gap"] += 1
            return drops
        if m < b:
            newkeys = keys[m:b]
            newkeys = newkeys if isinstance(newkeys, list) else list(newkeys)
            parent = self.index[keys[m - 1]] if m else None
            ghost = self._hint_ghost(newkeys[0]) if self._hint else None
            if parent is not None and parent.end == m and not any(c.pos0 == m for c in parent.children):
                run = parent
                run.keys.extend(newkeys)
                self._cmark.add(run)
                self._touch(run)
            else:
                run = Run(m, newkeys, parent, self.now, next(self._ids))
                if parent is not None:
                    parent.children.append(run)
                    self._cmark.add(parent)
                self.lru_runs[run] = None
                if rq is not None and rq.cold:
                    run.cold = True
                if rq is not None:
                    run.cls = rq.cls if rq.cls is not None else rq.keys[0]
                if self._hint:
                    run.single, run.long_idle = ghost is None, parent.long_idle if parent is not None else 0
            if ghost is not None:
                self._hint_back(run, ghost)
            if rq is not None:
                run.mt = rq.mt
            self.index.update(zip(newkeys, repeat(run)))
            self._new_copy(run, m, b, st, True, pins=1 if rq else 0, slots=_slice(slots, m - a, None), engine=True)
            if rq:
                rq.pins.append((run, m, b, st))
            self._merge(run)
        if a < m:
            for r, lo, hi in self._path(self.index[keys[m - 1]], m):
                x, y = max(lo, a), min(hi, m)
                if x >= y:
                    continue
                if rq:
                    self._unoffer(r, x, y, st, drops, mains=False)  # (the request's own pages replace them)
                    self._ensure_copy(r, x, y, st, False, 1, slots=None if slots is None else (a, slots), engine=True)
                    rq.pins.append((r, x, y, st))
                    self._merge(r)
                else:
                    for c in r.ext:
                        if c.main and c.loc is not st and c.a < y and c.b > x:
                            nb = st.fa_bytes(min(c.b, y) - max(c.a, x))
                            drops.append(Drop(location, "fa", nb, "redundant", max(c.a, x), min(c.b, y), run=r))
                            self.counters["drop_redundant_bytes"] += nb
        if rq is not None and rq.first is not None:
            self._uninflight(rq)
        if rq is not None:
            rq.later = None
        if self._mx is not None and rq is not None:
            self._mx.publish_fa(req, st)
        self.version += 1
        return self._settle(drops)

    def publish_snapshot(self, keys, q, location, slots=None, req=None, now=None, rb=None, kind="end", secondary=False):
        """A window snapshot for resume position q (blocks) is resident at `location`. `rb`: its rewind tail in blocks
        (None: the configured one, as the plan's `Plan.snap_rb`); `kind`: "end" or "fork"
        (a fork point snapshotted on its first resume, `Plan.snap_at`); `secondary`: a speculative candidate that lives
        only in free space (a secondary copy) until a resume uses it."""
        self.calls["publish_snapshot"] += 1
        if now is not None:
            self.now = now
        st = self.ls[location]
        if self.block_resume:
            self.counters["snapshot_without_window"] += 1  # (no window lifecycle: nothing to snapshot, no use)
            return []
        if q <= 0 or q > len(keys) or keys[q - 1] not in self.index:
            self.counters["snapshot_rejected"] += 1
            return []
        if rb is None:
            rb = self.cfg.rewind_blocks
        if secondary and not self.pc.copies:
            self.counters["spec_ignored"] += 1  # speculative snapshots exist only as secondary copies
            return []
        run = self.index[keys[q - 1]]
        ex = run.snaps.get(q)
        if ex is not None:
            if ex.secondary and not secondary:
                if ex.loc is st and ex.rb >= rb:
                    self._snap_promote(ex, kind)
                    self.version += 1
                    return self._settle([])
                drops = []
                self._drop_snap(ex, "replaced", drops)
                return self._settle(drops + self.publish_snapshot(keys, q, location, slots, req, now, rb, kind))
            if ex.loc is st:
                return []
            nb = sum(self.cfg.snapshot_bytes(q, rb).values())
            self.counters["drop_redundant_bytes"] += nb
            return [Drop(location, "snap", nb, "redundant", q=q, slots=slots, run=run)]
        sn = Snap(run, q, st, self.cfg.snapshot_bytes(q, rb), self.now, slots, rb=rb, kind=kind, secondary=secondary)
        bisect.insort(run.snap_q, q)
        run.snaps[q] = sn
        self._cmark.add(run)
        if secondary:
            st.add_secondary_bytes(sn.nbytes)
            st.secondary_snaps[sn] = None
            run.n_secondary_snaps += 1
            self.counters["spec_snaps"] += 1
            self.version += 1
            return self._settle([])
        st.add_bytes(sn.nbytes, engine=True)  # (its engine's pages: add_fa's `engine`)
        st.snap_bytes += sn.total
        st.snaps[sn] = None
        self.lru_snaps[sn] = None
        self.n_snap += 1
        self._link_snap(sn)
        if kind == "fork":
            sn.fork_uses = 1
            self.fork.on_create()
            self.counters["fork_snaps"] += 1
        self.version += 1
        return self._settle([])

    def _link_snap(self, sn):
        run, q = sn.run, sn.q
        pred = pred_snap(run, q)
        if pred is not None:
            for t in list(pred.succ):
                if below(t, run, q):
                    self._remove_succ(pred, t)
                    self._add_succ(sn, t)
            self._add_succ(pred, sn)

    def _snap_promote(self, sn, kind="fork"):
        """A speculative (secondary) snapshot is used or published for real: it counts as capacity from now on."""
        st = sn.loc
        st.add_secondary_bytes(sn.nbytes, -1)
        st.secondary_snaps.pop(sn, None)
        sn.run.n_secondary_snaps -= 1
        sn.secondary = False
        self._cmark.add(sn.run)
        st.add_bytes(sn.nbytes)
        st.snap_bytes += sn.total
        st.snaps[sn] = None
        self.lru_snaps[sn] = None
        self.n_snap += 1
        sn.kind = kind
        sn.last_use = sn.last_fork_use = self.now
        if kind == "fork":
            sn.fork_uses = 1
            self.fork.on_create()
        self._link_snap(sn)
        self.counters["spec_promoted"] += 1

    def transfer_main(self, req_ref, to_location, now=None, slots=None):
        """The request's working copy of its whole prefix now exists at `to_location` (e.g. ctx -> gen hand-off):
        that copy becomes the main copy of the FA blocks, on pages its engine holds (add_fa's `engine`);
        the request's other working copies are released. Returns drop orders for copies now redundant. `slots`: the
        engine's slot of each block (chain positions 0..) at `to_location`, kept on the copies made there."""
        self.calls["transfer_main"] += 1
        if now is not None:
            self.now = now
        rq = self.reqs[req_ref]
        self._es_landed(rq)
        st = self.ls[to_location]
        drops = []
        keys = rq.keys
        m = self._match(keys, len(keys))
        new = []
        stay = self.pc.handoff_main == "ctx"  # (no block moves: the gen's copy is a working copy, then a secondary)
        sl, dup = None if slots is None else (0, slots), 0
        if m:
            for r, lo, hi, held in self._handoff_pieces(rq, m, st, drops, slots):
                if held:  # (an offered main a reader or a move still reads keeps its pages; this request's are apart)
                    self.counters["handoff_busy_offered_blocks"] += hi - lo
                    continue
                have = sum(min(c.b, hi) - max(c.a, lo) for c in r.ext if c.loc is st and c.a < hi and c.b > lo)
                if have:
                    self.counters["handoff_skip_bytes"] += st.fa_bytes(have)
                    if self._yix is not None:
                        dup += self._dup_blocks(r, lo, hi, st, slots)
                if stay:
                    self._ensure_copy(r, lo, hi, st, main=False, pin=1, slots=sl, engine=True)
                elif keep := ([] if self.pc.copies or st.loc.readable else rest_mains(r, lo, hi, st)):
                    # (an unreadable gen: a readable main copy at rest elsewhere stays main, no bytes)
                    self._ensure_copy(r, lo, hi, st, main=False, pin=1, slots=sl, engine=True)
                    take = self._minus(lo, hi, keep)
                    self.counters["handoff_main_kept_blocks"] += hi - lo - sum(b - a for a, b in take)
                    for a, b in take:
                        self._set_main(r, a, b, st, 0, drops, "handoff", slots=sl)
                else:
                    self._set_main(r, lo, hi, st, 1, drops, "handoff", slots=sl, engine=True)
                new.append((r, lo, hi, st))
        if dup:  # (the resting copy here stays pinned while the request holds its own pages: enginecopies)
            self.counters["handoff_dup_bytes"] += st.fa_bytes(dup)
            self.counters["handoff_dup_events"] += 1
        old, rq.pins = rq.pins, new
        for r, a, b, s in old:
            self._range_add(r, a, b, s, "pins", -1)
            self._reap(r, a, b, drops, "handoff")
            self._merge(r)
        for r, lo, hi, s in new:
            self._merge(r)
        for s, nb in rq.snap_res:
            s.add_bytes(nb, -1)
        rq.snap_res = []
        self._unplan(rq)
        rq.loc = st
        if self._mx is not None:
            self._mx.transfer_main(req_ref, st)
        self.version += 1
        return self._settle(drops)

    def dedupe_source(self, req_ref) -> bool:
        """In-flight dedupe: request `req_ref`, acquired with dedupe_source=False, computes now: lookups whose next
        block to compute is its first may wait for its prefill (as for a request acquired computing). False when
        there is nothing to register (unknown or ended, already registered, or its plan covered its chain)."""
        rq = self.reqs.get(req_ref)
        if rq is None or rq.later is None:
            return False
        rq.first, rq.later = rq.later, None
        self.inflight.setdefault(rq.first, []).append(rq)
        self.version += 1
        return True

    def _uninflight(self, rq):
        lst = self.inflight.get(rq.first)
        if lst is not None:
            if rq in lst:
                lst.remove(rq)
            if not lst:
                del self.inflight[rq.first]
        rq.first = None

    def rename_request(self, old_ref, new_ref):
        """Request `old_ref` is known as `new_ref` from now on (the service's orphans: a request the engine admitted
        again on another rank keeps its earlier registration under a new id until that rank frees it)."""
        if new_ref in self.reqs:
            raise KeyError(f"request {new_ref!r} already registered")
        rq = self.reqs.pop(old_ref)
        rq.ref = new_ref
        self.reqs[new_ref] = rq

    def finish(self, req_ref, now=None):
        """The request ended: its working copy becomes at rest (or is spilled, per policy; on a private ctx GPU it is
        forgotten, _private_end). Returns orders."""
        self.calls["finish"] += 1
        if now is not None:
            self.now = now
        out = []
        rq = self._end_request(req_ref, out, "finish")
        keys = rq.keys
        m = self._match(keys, len(keys))
        if m:
            r0 = self.index[keys[m - 1]]
            self._touch_path(r0)
            if self._hint:
                self._hint_finished(r0, m)
            if self._es is not None:
                self._es_finished(rq, r0, m)
            if rq.loc.loc.role == GEN and (self.pc.gen_finish == "spill" or not rq.loc.loc.readable):
                if self.pc.gen_finish != "spill":
                    self.counters["finish_spill_unreadable"] += 1  # (gen_finish "stay", forced off here)
                out += self._spill(r0, m, rq.loc)
                if not rq.loc.loc.readable:  # (what found no room stays at rest where nobody reads it: tick retries)
                    for r, lo, hi in self._path(r0, m):
                        self._queue_respill(r, rq.loc)
            elif self.pc.flip_at_finish and self.pc.copies and rq.loc.loc.role == GEN:
                for r, lo, hi in self._path(r0, m):  # (its prefix goes back onto copies at its gen's targets, no bytes)
                    if r.secondary_at or self.pc.flip_leased:
                        self._flip(r, rq.loc, out, lo, hi)
        elif self._es is not None:
            self._es_finished(rq, None, 0)
        if self._gen_capped(rq.loc):
            out += self._rest_cap(rq.loc)  # (its prompt is at rest now)
        if self._private(rq.loc):
            out += self._private_end(rq)
        if self._mx is not None:
            self._mx.finish(req_ref, rq)
        self.version += 1
        return self._settle(out)

    def keep_lease(self, req_ref):
        """The request's lease outlives it: its end (finish) leaves the lease open, and the caller releases it
        (release) once its readers are done (several processes that read one plan, some still reading). Returns the
        lease (None: the request has no open lease)."""
        rq = self.reqs.get(req_ref)
        lease = rq.lease if rq is not None else None
        if lease is None or lease.released:
            return None
        rq.lease = None
        return lease

    def _unplan(self, rq):
        """planned_apart: the request's landing is reported (its lease released), or the request ended or moved: its
        working copies count in used from now on, wholly."""
        if rq is not None and rq.planned:
            rq.loc.add_planned(rq.planned, -1)
            rq.planned = None

    def _end_request(self, ref, out, reason):
        """Unregister request `ref`: its lease is released, its pins and snapshot reservations go (drops of what is
        then unheld, with `reason`, appended to `out`). Returns the request."""
        rq = self.reqs.pop(ref)
        self._unplan(rq)
        if rq.first is not None:
            self._uninflight(rq)
        if rq.lease is not None and not rq.lease.released:
            out += self.release(rq.lease)
        # (its lease points back at it: an ended request kept in that cycle, with its key list, would live until the
        # next full collection, and a full collection walks the whole directory)
        rq.lease = None
        self._end_hold(rq, out)
        for r, a, b, s in rq.pins:
            self._range_add(r, a, b, s, "pins", -1)
            self._reap(r, a, b, out, reason)
            self._merge(r)
        for s, nb in rq.snap_res:
            s.add_bytes(nb, -1)
        return rq

    def complete(self, move, now=None, slots=None):
        """The mover finished `move` (bytes at the destination are complete). Loads need no completion. `slots`: the
        destination's slots (FA: one per block of [move.a, move.b); snapshot: the snapshot's), kept on the new copy."""
        self.calls["complete"] += 1
        if now is not None:
            self.now = now
        drops = []
        if move.reason == "load" or move.done:
            return drops
        if move.reason == "stage":
            return self._stage_complete(move, slots)
        move.done = True
        self.moves.pop(move.id, None)
        src, dst = self.ls[move.src], self.ls[move.dst]
        self._end_outgoing(src, move)
        if move.kind == "fa":
            r, a, b = move.run, move.a, move.b
            self._unregister(move)
            dst.landed_fa(b - a)
            self._range_add(r, a, b, src, "moving", -1)
            # the main copy moves where the source copy is still the idle main copy; a follower's lease keeps it from
            # being idle, so the main copy moves under it and the follower is handed over to the new copy below
            ok = [c for c in r.ext if c.loc is src and c.main and c.a >= a and c.b <= b and not c.pins
                  and not c.moving]
            moved = 0
            if ok and (dst.offer_runs or dst.secondary_runs):
                self._unoffer(r, a, b, dst, drops)  # (the moved pages replace a copy offered there meanwhile)
            for c in ok:
                n = c.b - c.a
                self._set_main(r, c.a, c.b, dst, 0, drops, "moved", slots=None if slots is None else (a, slots))
                moved += n
            if moved < b - a:
                self.counters["move_stale_blocks"] += (b - a) - moved
            if move.reason == "spill" and moved and self._respill:
                self._respill_settled(move, moved)
            if moved and src.working is not None:
                src.left_fa(src.fa_bytes(moved))
            for lease, _, fa_, fb in move.followers:
                if lease.released:
                    continue
                for c in [c for c in r.ext if c.loc is dst and c.main and c.a < min(fb, b) and c.b > max(fa_, a)]:
                    x, y = max(c.a, fa_, a), min(c.b, fb, b)
                    self._range_add(r, x, y, dst, "leases", 1)
                    lease.ranges.append((r, x, y, dst))
            move.followers = []
            self._reap(r, a, b, drops, "moved")
            self._merge(r)
        else:
            sn = move.snap
            dst.add_bytes(sn.nbytes, -1)
            sn.moving -= 1
            self._cmark.add(sn.run)
            if sn.run.snaps.get(sn.q) is sn and sn.loc is src and not sn.leases:
                old = sn.slots
                self._snap_relocate(sn, dst)
                sn.slots = slots
                drops.append(Drop(src.loc, "snap", sn.total, "moved", q=sn.q, slots=old, run=sn.run))
            else:
                self.counters["move_stale_snaps"] += 1
        self.version += 1
        return self._settle(drops)

    def abort(self, move):
        """The mover gave up on `move`: the source stays the main copy."""
        self.calls["abort"] += 1
        drops = []
        if move.reason == "load" or move.done:
            return drops
        self._give_up_move(move, drops, "abort")
        if move.kind == "fa" and not move.src.readable:
            self._queue_respill(move.run, self.ls[move.src])  # (nobody can read them there: tick spills them again)
        self.version += 1
        return self._settle(drops)

    def drop_failed_snap(self, move, released=False):
        """`move`, of a snapshot out of a GPU, failed (after `abort`): the snapshot goes (reason "move_failed") instead
        of staying the main copy there to be moved again. No lookup finds it from now on; its pages stay held (counted,
        its drop not sent) until the last lease that reads them ends (`release`), as a plan answered already may have
        started its read. `released`: its process released those pages itself; nothing to wait for or to drop there.
        The orders; None if it was gone or moved already."""
        sn = move.snap
        if sn.run.snaps.get(sn.q) is not sn or sn.loc is not self.ls[move.src]:
            return None
        drops = []
        self._drop_snap(sn, "move_failed", drops)
        self.version += 1
        if released:
            drops = []
        elif sn.leases:
            sn.loc.add_bytes(sn.nbytes)
            self._dead_snaps[sn], drops = drops, []
        return self._settle(drops)

    def snap_held(self, sn, lease) -> bool:
        """Snapshot ``sn``, read by a plan made under ``lease``, still names pages held for it: it is listed, or it is a
        failed move's snapshot (drop_failed_snap) that this lease, still live, keeps."""
        return sn.run.snaps.get(sn.q) is sn or (not lease.released and lease.snap is sn and sn in self._dead_snaps)

    def _busy_after(self, run, x):
        """Whether anything from chain position x of `run` on (its copies, its snapshots, the branches after x) is in
        use."""
        if any(c.b > x and c.busy() for c in run.ext) or any(q > x and run.snaps[q].busy() for q in run.snap_q):
            return True
        return any(self._busy_after(ch, ch.pos0) for ch in run.children if ch.pos0 > x)

    def _drop_after(self, run, x, reason, drops):
        """Drop `run` from chain position x on, with every branch that leaves it after x (branches first)."""
        for ch in [ch for ch in run.children if ch.pos0 > x]:
            self._drop_after(ch, ch.pos0, reason, drops)
        self._drop_tail(run, x, reason, drops)

    # ------------------------------------------------------------------ failures
    def drop_location(self, location, lost=None, now=None, runs=None, reason="lost", handover=False):
        """The bytes at `location` are gone: the process that held them died.

        `lost`: None = everything at `location` (a GPU; it then takes no unit until restore_location); else a
        function of a Copy or a Snap there: True (all of it), False / None (none of it) or a bool per block of a copy
        (a host location that lost one process's arena of several).

        - Requests registered at a wholly lost location end there (lease released, no spill).
        - With `lost_main_handover`, a lost main copy first passes to a copy of its blocks that survives
          (`_hand_over_lost`).
        - A chain whose main copy of a block is lost is cut before that block, with every branch that leaves the chain
          after it (residency stays prefix-closed: nothing after a lost block can be resumed from), and its snapshots
          past the cut. Lost non-main copies and lost snapshots go.
        - Pins and lease ranges on lost bytes are cut from their holders; a lost snapshot leaves its lease. What a lease
          or a pin holds past a cut, on bytes that survive, leaves the directory but keeps its pages until its last
          holder ends (_cut_holders, _hold_snap).
          Moves that read or write dropped bytes, or that touch a wholly lost location, are settled now as given up
          and no longer tracked: a later complete / abort of one does nothing (the caller frees its destination).

        `runs`: the runs whose copies at `location` may be lost (None: every run); `reason`: of the drops; `handover`:
        hand over as `lost_main_handover` does, for this call.

        Returns (orders, refs of the requests ended, moves settled). The drops of copies at the lost location are among
        the orders: the caller must not send them to a dead process."""
        self.calls["drop_location"] += 1
        if now is not None:
            self.now = now
        st = self.ls[location]
        whole = lost is None
        out, ended = [], []
        if whole:
            for ref in [r for r, rq in self.reqs.items() if rq.loc is st]:
                self._es_ended(self._end_request(ref, out, "lost"))
                ended.append(ref)
        # what is lost here: block ranges per run (and the first lost main block, where its chain is cut)
        gone, cut = collections.defaultdict(list), {}
        mains = {} if self.pc.lost_main_handover or handover else None  # (lost main ranges, to hand over)
        for r in list(self.lru_runs if runs is None else runs) + list(self._dead_runs):
            for c in r.ext:
                if c.loc is not st:
                    continue
                for a, b in self._lost_ranges(c, lost):
                    gone[r].append((a, b))
                    if c.main:
                        cut[r] = min(cut.get(r, a), a)
                        if mains is not None:
                            mains.setdefault(r, []).append((a, b))
        if mains:
            cut = self._hand_over_lost(st, mains, out, reason)
        frm = {}  # run -> first chain position dropped (its pos0: the whole run)
        stack = list(cut.items())
        while stack:
            r, x = stack.pop()
            if r in frm and frm[r] <= x:
                continue
            frm[r] = x
            stack += [(ch, ch.pos0) for ch in r.children if ch.pos0 > x]
        lost_sn = {sn for sn in list(st.snaps) + list(st.secondary_snaps) if self._lost_ranges(sn, lost)}
        snaps = set(lost_sn)
        for r, x in frm.items():
            snaps.update(r.snaps[q] for q in r.snap_q if q > x)
        for sn in [sn for sn in self._dead_snaps if sn.loc is st and self._lost_ranges(sn, lost)]:
            st.add_bytes(sn.nbytes, -1)  # (a held snapshot whose pages are gone: no drop)
            del self._dead_snaps[sn]
            snaps.add(sn)
            lost_sn.add(sn)
        held_sn = {sn for sn in snaps if sn.leases and not sn.offered and sn not in lost_sn}  # (past a cut, read)
        settled = []
        for mv in list(self.moves.values()):
            hit = whole and (mv.src is location or mv.dst is location)
            if mv.kind == "fa":
                x = frm.get(mv.run)
                hit = hit or (x is not None and mv.b > x) or (
                    mv.src is location and any(a < mv.b and b > mv.a for a, b in gone.get(mv.run, ())))
            else:
                hit = hit or mv.snap in snaps
            if hit:
                self._give_up_move(mv, out, "lost")
                settled.append(mv)
        self._cut_holders(frm, gone, st, snaps, held_sn)  # (after the moves: a held copy moves nowhere)
        for r, pieces in gone.items():
            for a, b in pieces:
                self._split(r, a)
                self._split(r, b)
                for c in [c for c in r.ext if c.loc is st and not c.main and c.a >= a and c.b <= b]:
                    self._remove_copy(r, c, out, reason)
            self._merge(r)
        for sn in sorted(snaps, key=lambda s: (s.run.rid, s.q)):
            if sn.run.snaps.get(sn.q) is sn:
                self._drop_snap(sn, reason, out if sn not in held_sn else self._hold_snap(sn))
        for r, x in sorted(frm.items(), key=lambda kv: (-kv[0].pos0, kv[0].rid)):  # branches before their parents
            self._drop_tail(r, x, reason, out)
        if self._dead_runs:
            self._dead_runs = {d: None for d in self._dead_runs if d.ext}  # (those whose last holder ended)
        if whole:
            st.lost = True
            st.external = {k: 0.0 for k in st.external}
            self._retarget()
        self.counters["locations_lost" if whole else "location_parts_lost" if reason == "lost" else
                      f"location_parts_{reason}"] += 1
        self.version += 1
        return self._settle(out), ended, settled

    def _give_up_move(self, mv, drops, reason):
        """`mv` is given up (abort; its bytes are lost): the source stays the main copy, the destination's reservation
        goes; a later complete / abort of it does nothing. `reason`: of the drops the reap emits."""
        if mv.reason == "stage":
            return self._stage_given_up(mv, drops, reason)
        mv.done = True
        self.moves.pop(mv.id, None)
        src, dst = self.ls[mv.src], self.ls[mv.dst]
        self._end_outgoing(src, mv)
        if mv.kind == "fa":
            self._unregister(mv)
            mv.followers = []
            dst.reserve_fa(mv.b - mv.a, -1)
            self._range_add(mv.run, mv.a, mv.b, src, "moving", -1)
            self._reap(mv.run, mv.a, mv.b, drops, reason)
            self._merge(mv.run)
            if mv.reason == "spill":
                self._respill_settled(mv, None)
        else:
            dst.add_bytes(mv.snap.nbytes, -1)
            mv.snap.moving -= 1
            self._cmark.add(mv.snap.run)

    # ------------------------------------------------------------------ local reclaim (gen GPUs, ctx-pool GPUs)
    def offer(self, location, now=None, runs=False):
        """Units a generation GPU's process may drop on its own, the moment its engine lacks pages, without asking:
        every secondary copy there, then at-rest main copies -- tails of runs: units idle beyond H first, then
        lowest value (LRU: oldest) -- until PolicyConfig.gen_offer bytes (default gen_rest_reserve) are offered. Loads do not pick an offered secondary copy; moves from an offered copy go to its own node's
        host only (its process executes them). An offered copy stays offered until it is gone (dropped here, moved away,
        or dropped by the process: `drop_local`) or a request reads it: `acquire` lists it in the lease's `secure`, and
        the read may start only once the process confirmed it still holds the pages and will not drop them (`secured`:
        the copies named leave the offer, unless their run was listed again since). A main tail is offered only when
        dropping it touches nothing in use: every block of it has its main copy there, idle, and no other copy but idle
        secondary ones, no branch leaves the run inside it, no snapshot beyond its start is in use.
        With ctx_hold, a ctx GPU of the ctx pool (whose engine asks for pages before it lacks them: the caller knows)
        offers every such tail that no demotion target has room for and that is worth less than what its cheapest
        demotion target would drop to take it (dropping it there is the smaller loss: a demotion into a full target
        loses that target's units instead); without it, nothing.
        Returns [(kind, Copy list)] in drop order: kind "secondary" first, then "main" (one entry per run), each list
        in block order (a process short of a few pages drops only a unit's last pages: `drop_local` cuts the chain at
        the first of them); with `runs`, [(kind, Copy list, run)]."""
        self.calls["offer"] += 1
        if now is not None:
            self.now = now
        st = self.ls[location]
        if st.lost or st.loc.kind != GPU:
            return []
        hold = False
        if st.loc.role == GEN:  # (gen_flip_ready: its secondary copies only, whose main copies are elsewhere)
            target = 0.0 if self.pc.gen_flip_ready else self.pc.gen_offer or self.pc.gen_rest_reserve
        elif st.loc.role == CTX and self.pc.ctx_pool and self.pc.ctx_hold:
            hold = True
            target = float("inf")
        else:
            return []
        if target <= 0 and not self.pc.gen_flip_ready:
            return []
        out = []
        # (every unit's copies in block order: its process may drop only the last pages of a unit)
        for run in st.secondary_runs:
            cs = sorted((c for c in run.ext if c.loc is st and c.secondary), key=lambda c: c.a)
            for c in cs:
                c.offered = True
            out.append(("secondary", cs, run))
        mains, nbytes = [], 0.0
        for run in list(st.offer_runs):
            cs = sorted((c for c in run.ext if c.loc is st and c.offered and c.main), key=lambda c: c.a)
            if not cs:
                del st.offer_runs[run]
                continue
            nbytes += st.fa_bytes(sum(c.b - c.a for c in cs))
            if not any(c.busy() for c in cs):  # (a unit being read or moved is not droppable now)
                self.offer_gen += 1  # (listed again: the process offers it again once this arrives, `secured`)
                st.offer_runs[run] = self.offer_gen
                mains.append((run, cs))
        if nbytes < target:
            H = self._dead_age() if self.pc.ladder else self.stats.H
            cands, units = [], {}
            for run in st.runs:
                if run in st.offer_runs:
                    continue
                a = self._offer_tail(run, st)
                if a is None:
                    continue
                if hold:
                    u = self._tail_unit(run, self.now)
                    if u is None or self._choose_target(st, u.nbytes, u) is not None:
                        continue  # (a target has room for it: a demotion keeps it)
                    units[run] = u
                age = self.now - run.last_use
                nb = st.fa_bytes(run.end - a)
                v = run.last_use if self.pc.kind == "lru" else \
                    self._p(age, run) * self.cfg.cost_ms(a, run.end - a) / max(nb, 1)
                cands.append((age <= H, v, -age, run.rid, run, a, nb))
            if units:
                # (a tail worth more than what the target would lose for it is not offered: demoted when room is due)
                losses = self._hold_losses(st, max(u.nbytes for u in units.values()))
                less = {r for r, u in units.items() if losses is not None and self._worth_less(u, u.nbytes, losses)}
                cands = [x for x in cands if x[4] in less]
            cands.sort(key=lambda x: x[:4])
            for *_k, run, a, nb in cands:
                if nbytes >= target:
                    break
                self._split(run, a)
                cs = sorted((c for c in run.ext if c.loc is st and c.a >= a), key=lambda c: c.a)
                for c in cs:
                    c.offered = True
                self.offer_gen += 1
                st.offer_runs[run] = self.offer_gen
                mains.append((run, cs))
                nbytes += nb
                self.counters["offered_bytes"] += nb
        out += [("main", cs, run) for run, cs in mains]
        return out if runs else [(k, cs) for k, cs, _ in out]

    def offered_bytes(self, location):
        """FA bytes of the main copies offered at `location` (its process may drop them on its own)."""
        st = self.ls[location]
        n = 0
        for run in st.offer_runs:
            n += sum(c.b - c.a for c in run.ext if c.loc is st and c.offered and c.main)
        return st.fa_bytes(n)

    def ctx_reclaims(self, location, on: bool) -> None:
        """Whether the rank of ctx GPU `location` gives its pages back ahead of a prefill (its FREE reports carry its
        demand, it drops offered units on its own: HELLO reclaim). ctx_pool_room checks a host's unit per pool only
        there; elsewhere the tightest pool answers, as without the switch."""
        st = self.ls[location]
        st.room_by_pool = bool(on and st.accept_reserve and self.pc.ctx_pool_room and len(st.cap) > 1)

    def _to_secure(self, segs):
        """{gen Location: (slots, {run: (its offer's generation there, [(a, b) of the copies named])})} of offered main
        copies on a plan's resumed prefix (its main-copy segments, whichever copy the plan reads them from: dropping one
        cuts the chain there). Before any read starts, each one's process must confirm it still holds those pages and
        takes them out of its offer (`secured`)."""
        out = {}
        for r, a, b, s in segs:
            if not s.offer_runs or r not in s.offer_runs:
                continue
            for c in r.ext:
                if c.offered and c.main and c.loc is s and c.a < b and c.b > a:
                    sl, runs = out.setdefault(s.loc, ([], {}))
                    if c.slots is not None:
                        sl.extend(int(v) for v in c.slots)
                    runs.setdefault(r, (s.offer_runs[r], []))[1].append((c.a, c.b))
        return out

    @staticmethod
    def _to_pin(ranges):
        """{Location: [(run, a, b)]}: the leased ranges a read takes from a running request's copy (pinned by it) at a
        `read_pins` location, whose engine may free those pages on its own. Before the read starts that location's
        process must confirm it keeps them until the lease ends (`secured`, as for offered copies); the caller tells it
        the end."""
        out = {}
        for r, a, b, s in ranges:
            if s.loc.read_pins and any(c.loc is s and c.pins and c.a < b and c.b > a for c in r.ext):
                out.setdefault(s.loc, []).append((r, a, b))
        return out

    def secured(self, lease, location, ok):
        """The process at `location` answered for the lease's offered copies there: ok = it still held every page and
        took them out of its offer: exactly the copies the question named are ordinary copies again (a process with
        finer units keeps the rest offered). Not ok = it had dropped some (its drop_local came first and cut the plan):
        the caller fails the read. A lease released meanwhile changes nothing (an offer sent after the question may have
        offered the units again); nor does a run an offer listed since the question (each listing has its own
        generation, `offer`): the process answered before that offer reached it, so it holds the run offered again."""
        self.calls["secured"] += 1
        self._snap_secured(lease, location, ok)
        got = lease.secure.pop(location, None)
        if not ok:
            self.counters["secure_failed"] += 1
            return
        if got is None or lease.released:
            return
        st = self.ls[location]
        for r, (g, spans) in got[1].items():
            if st.offer_runs.get(r, g) != g:
                self.counters["secured_offer_renewed"] += 1
                continue
            for a, b in spans:
                self._split(r, a)
                self._split(r, b)
                for c in r.ext:
                    if c.loc is st and c.offered and c.main and a <= c.a and c.b <= b:
                        c.offered = False
            if not any(c.loc is st and c.offered and c.main for c in r.ext):
                st.offer_runs.pop(r, None)
            self._merge(r)

    def drop_local(self, location, slots, now=None):
        """The process at `location` dropped these slots of offered copies on its own (its engine needed the pages):
        the directory forgets them, as a lost part of the location (`drop_location`): an offered main copy cuts its
        chain there. Slots of copies that are not offered are ignored. Returns the orders: what dies with a cut, here
        and elsewhere, incl. its snapshots; the reported slots are left out of every drop here."""
        lost = {int(x) for x in slots}
        out = []
        for o in self.drop_offered(location, lambda c: [int(v) in lost for v in c.slots] if c.slots is not None
                                   else False, now):
            if isinstance(o, Drop) and o.loc is location and o.kind == "fa" and o.slots is not None:  # (a Move passes)
                keep = [int(v) for v in o.slots if int(v) not in lost]
                if not keep:
                    continue
                if len(keep) < len(o.slots):  # (a cut copy: the pages the process still holds go back to it)
                    o = Drop(o.loc, "fa", self.ls[location].fa_bytes(len(keep)), o.reason, o.a, o.b, slots=keep,
                             run=o.run)
            out.append(o)
        return out

    def drop_offered(self, location, which, now=None):
        """`drop_local` by copy: `which(copy)` -> True, False or a bool per block of an offered copy at `location`."""
        self.calls["drop_local"] += 1
        st = self.ls[location]
        runs = list(st.offer_runs) + [r for r in st.secondary_runs if r not in st.offer_runs]
        runs += self._held_runs(st, runs)  # (transfer_holds: an offered copy a hold reads, transferholds.py)

        def lost(c):
            if not hasattr(c, "main") or not c.offered:
                return False
            m = which(c)
            if m is True or m is False or m is None:
                return bool(m)
            return m if any(m) else False

        nb0 = st.held_rest()
        if self._mx is not None:
            for r in runs:
                for c in r.ext:
                    m = lost(c) if c.loc is st else False
                    if m is False:
                        continue
                    a = c.a if m is True else c.a + m.index(True)
                    n = (c.b - c.a) if m is True else sum(1 for v in m if v)
                    self._mx.drop_local(st, r, a, n, self.now - r.last_use)
        orders, _, _ = self.drop_location(location, lost, now, runs=runs, reason="local")
        self.counters["local_drop_bytes"] += max(0.0, nb0 - st.held_rest())
        return orders

    def _unoffer(self, run, a, b, st, drops, mains=True):
        """Offered idle copies at st in [a, b) (main ones too unless ``mains`` is False) are dropped: a request's own
        pages there replace them. A busy one stays (a reader's unoffer reply or a move settles it). Returns mains."""
        if not any(self._idle_offered(c, st, mains) and c.a < b and c.b > a for c in run.ext):
            return ()
        self._split(run, a)
        self._split(run, b)
        keep, mains = mains, []
        for c in [c for c in run.ext if self._idle_offered(c, st, keep) and c.a >= a and c.b <= b]:
            if c.main:
                mains.append((c.a, c.b))
            self._remove_copy(run, c, drops, "unoffered")
        return mains

    def _rest_cap(self, st):
        """Rest cap: st (a gen GPU) holds for the pool alone at most (1 - low watermark) x FA capacity -
        gen_rest_reserve (a ctx GPU with a residency cap: ctx_pool_cap); beyond it secondary copies go (oldest first),
        then the location makes room (demotes or drops) for the rest. Moves out of st count as gone."""
        limit = st.pool_cap or ((1.0 - st.low) * st.fa_cap() - self.pc.gen_rest_reserve)
        over = st.held_rest() - st.outgoing - limit
        if over <= 0:
            return []
        self.counters["rest_cap_over"] += 1
        out = []
        while over > 0 and st.secondary_runs:
            over = self._drop_oldest_secondary_run(st, over, out, "rest_cap")
        if over > 0:
            out += self._make_room(st, over, pools={p for p, _ in st.fa_pools})
        if not out and not st.deferred:
            self.counters["rest_cap_unmet"] += 1  # (over the cap, no order, nothing in flight to wait for: #91)
        return out

    def _gen_capped(self, st):
        return self.pc.gen_rest_reserve > 0 and st.loc.kind == GPU and st.loc.role == GEN and not st.lost

    def restore_location(self, location):
        """A wholly lost location is back (its process restarted, empty): it takes units again."""
        st = self.ls[location]
        if st.lost:
            st.lost, st.cached = False, {}  # (an empty engine caches no prefix until its first FREE says so)
            if self._yix is not None:  # (d_yield: what it holds is offered again, core/yields.py)
                self._ydirty.update([*st.runs, *st.secondary_runs])
            self._retarget()
            self._respill_rearm(list(self._respill))

    def set_capacity(self, location, capacity):
        """`location`'s capacity changes (a host whose node lost or regained a process's arena): {pool: bytes}. A
        location over its new capacity makes room at the next tick."""
        st = self.ls[location]
        for k, v in capacity.items():
            if float(v) > st.cap[k]:
                st.gained()
            elif float(v) < st.cap[k] and st.pool is not None:
                st.sink.add(st)  # (a pool host's units may not fit any more: it drops alone at the next settle)
            st.cap[k] = float(v)
        self.version += 1

    def _retarget(self):
        self._targets = {s: [t for t in self._target_list(s) if not t.lost] for s in self.states}
        if self._flip_to:
            self._flip_to = {s: [t for t in ts if not t.lost] for s, ts in self._flip_to.items()}

    def report_free(self, location, free_bytes, shortfall=0.0, now=None, cached=None):
        """Engine report of free bytes (and an admission shortfall). Below the low watermark the location demotes
        its lowest-value at-rest units until it is back at the high watermark. `cached` ({pool: bytes}, if reads_cached):
        the engine's cached prefixes among the free bytes, no room for a host's unit (_room). Returns [Move | Drop]."""
        self.calls["report_free"] += 1
        if now is not None:
            self.now = now
        st = self.ls[location]
        st.set_free(free_bytes)
        if self.reads_cached:
            st.cached = dict(cached or {})
        if st.planned_on:
            st.set_demand(shortfall)
        p, f, c = st.tight()
        hard = shortfall > 0 or f < 0  # (the engine lacks pages now: a claim, or more in use than the pool holds)
        p, f, c = st.tight(True) if self._held(st) else (p, f, c)
        if st.planned_on:  # (the shortfall below holds the planned landings the demand reaches)
            f += min(st.planned[p], st.demand[p])
        need, out = st.room_due(f, c, shortfall), []
        if need is not None:
            out = self._make_room(st, need, pools={p}, hard=hard)
            if hard and not out and not st.deferred and self.pc.transfer_holds:  # (held ranges stay: transferholds.py)
                self._held_skipped(st)
        if self._gen_capped(st) or st.pool_cap:
            out += self._rest_cap(st)
        return self._settle(out)

    def make_room_in(self, location, lifecycle, nbytes, now=None):
        """A rank's claim on the pool of one lifecycle (a ctx GPU whose window pool lacks one chunk's pages while no
        chunk runs; an FA claim would keep the FA pool the tightest, and report_free makes room in the tightest pool
        only): room for `nbytes` there, made by that pool's own units (_make_room pools={pool}). Returns
        [Move | Drop]."""
        self.calls["make_room_in"] += 1
        if now is not None:
            self.now = now
        st = self.ls[location]
        return self._settle(self._make_room(st, float(nbytes), pools={st.lc_pool[lifecycle]}, hard=True))

    def tick(self, now):
        """Background step: the reuse predictor's census, lease expiry, then per location the watermarks and the
        gen rest cap. Returns [Move | Drop]."""
        self.calls["tick"] += 1
        self.now = now
        self._tick_ops = 0
        if self._mx is not None:
            self._mx.tick(now)
        out = []
        self._learn_tick(now)  # (the reuse predictor's census; evict_value's episodes and table: evictvalue.py)
        if self.pc.lease_timeout_s is not None:
            for lease in [l for l in self.leases.values() if now - l.t > self.pc.lease_timeout_s]:
                self.counters["lease_expired"] += 1
                out += self.release(lease)
        if self.pc.move_stale_s is not None:
            gone = []
            for mv in self.moves.values():  # (in the order they were planned)
                if now - mv.t0 <= self.pc.move_stale_s:
                    break
                if not mv.stale:
                    # its bytes no longer count as free at its source (a later complete / abort subtracts nothing)
                    mv.stale = True
                    st = self.ls[mv.src]
                    st.outgoing = max(0.0, st.outgoing - mv.nbytes * (mv.reason != "stage"))
                    self.counters["move_stale"] += 1
                    self.counters["move_stale_bytes"] += mv.nbytes
                    if self.pc.move_deadline_s > 0 and mv.reason != "load":
                        gone.append(mv)  # (move_deadline_s: it stops pinning its source)
            for mv in gone:  # (as abort: the source stays the main copy; the service frees the destination on DONE)
                self.counters["move_stale_released"] += 1
                self._give_up_move(mv, out, "stale")
                if mv.kind == "fa" and not mv.src.readable:
                    self._queue_respill(mv.run, self.ls[mv.src])
            self.version += 1 if gone else 0
        if self.grants:
            out += self._end_grants(now)  # (prefix streaming: grants past their deadline, or whose lease ran out)
        if self._respill:
            self._respill_wake()  # (room gained by a call that does not settle: set_capacity)
            out += self._respill_unreadable()
        for st in self.states:
            p, f, c = st.tight()
            hard = f < 0
            p, f, c = st.tight(True) if self._held(st) else (p, f, c)
            need = st.room_due(f, c)
            if c and need is not None:
                out += self._make_room(st, need, pools={p}, hard=hard)
            if self._gen_capped(st) or st.pool_cap:
                out += self._rest_cap(st)
        return self._settle(out)

    # ================================================================== structure helpers
    def _match(self, keys, n):
        idx = self.index
        if n == 0:
            return 0
        if keys[n - 1] in idx:
            return n
        lo, hi = 0, n - 1
        while lo < hi:
            mid = (lo + hi + 1) >> 1
            if keys[mid - 1] in idx:
                lo = mid
            else:
                hi = mid - 1
        return lo

    @staticmethod
    def _path(r0, m):
        segs = []
        r, hi = r0, m
        while r is not None:
            segs.append((r, r.pos0, hi))
            hi = r.pos0
            r = r.parent
        return segs

    @property
    def n_sup(self):
        return len(self.sup_snaps)

    def _add_succ(self, p, s):
        if not p.succ and not self._fork_valued(p):
            self.sup_snaps[p] = None
        p.succ.append(s)
        s.pred = p

    def _remove_succ(self, p, s):
        p.succ.remove(s)
        s.pred = None
        if not p.succ:
            self.sup_snaps.pop(p, None)

    def _touch(self, run):  # (bound over by one_pool's, secondary_held's and a watched directory's: onepool.py, ...)
        run.last_use = self.now
        self.lru_runs.move_to_end(run)
        for st in run.locs:
            st.runs.move_to_end(run)

    def _touch_path(self, r):
        while r is not None:
            self._touch(r)
            r = r.parent

    def _touch_snap(self, sn):
        sn.last_use = self.now
        self.lru_snaps.move_to_end(sn)
        sn.loc.snaps.move_to_end(sn)

    # ------------------------------------------------------------------ copies
    def _split(self, run, x):
        new = None
        for c in run.ext:
            if c.a < x < c.b:
                d = Copy(x, c.b, c.loc, c.main, c.pins, c.leases, c.moving, _slice(c.slots, x - c.a, None), c.secondary,
                         c.offered, c.staged)
                c.slots = _slice(c.slots, 0, x - c.a)
                c.b = x
                if new is None:
                    new = []
                new.append(d)
        if new:
            run.ext.extend(new)

    def _merge(self, run):
        ext = run.ext
        if len(ext) < 2:
            return
        ext.sort(key=lambda c: (c.loc.loc.id, c.a))
        out = [ext[0]]
        for c in ext[1:]:
            p = out[-1]
            if p.b == c.a and p.same_state(c):
                p.b = c.b
                p.slots = _concat(p.slots, c.slots)
            else:
                out.append(c)
        run.ext = out

    def _range_add(self, run, a, b, st, field, d):
        self._cmark.add(run)
        self._split(run, a)
        self._split(run, b)
        pins = field in ("pins", "leases")
        for c in run.ext:
            if c.loc is st and c.a >= a and c.b <= b:
                if pins:
                    self._pin_main(c, -1)
                setattr(c, field, getattr(c, field) + d)
                if pins:
                    self._pin_main(c, 1)
                if c.secondary and d > 0:
                    self._secondary_off(run, c)  # a secondary copy that is read / pinned counts as capacity again

    @staticmethod
    def _pin_main(c, sign):
        """Pinned main bytes and leased blocks at c's location (LocState.pinned_main, lease_blocks): -1 before a change
        of c's state, +1 after."""
        if c.main and c.pins:
            st = c.loc
            st.pinned_main += sign * st.fa_bytes(c.b - c.a)
        elif c.leases:
            c.loc.lease_blocks += sign * (c.b - c.a)

    def _main_delta(self, run, st, n):
        self._cmark.add(run)
        k = run.locs.get(st, 0) + n
        if k:
            if st not in run.locs:
                st.runs[run] = None
                if self._op is not None:
                    self._op_enter(run, st)
            run.locs[st] = k
        else:
            run.locs.pop(st, None)
            st.runs.pop(run, None)
        st.main_bytes += st.fa_bytes(n)

    def _new_copy(self, run, a, b, st, main, pins=0, slots=None, engine=False):
        self._cmark.add(run)
        c = Copy(a, b, st, main, pins=pins, slots=slots)
        run.ext.append(c)
        st.add_fa(b - a, engine=engine)
        if main:
            self._main_delta(run, st, b - a)
        self._pin_main(c, 1)
        return c

    def _remove_copy(self, run, c, drops, reason):
        self._cmark.add(run)
        self._pin_main(c, -1)
        run.ext.remove(c)
        st = c.loc
        if c.secondary:
            st.add_secondary_fa(c.b - c.a, -1)
            self._secondary_delta(run, st, -(c.b - c.a))
        else:
            st.add_fa(c.b - c.a, -1)
        if c.main:
            self._main_delta(run, st, -(c.b - c.a))
        nb = st.fa_bytes(c.b - c.a)
        drops.append(Drop(st.loc, "fa", nb, reason, c.a, c.b, slots=c.slots, run=run))
        self.counters[f"drop_{reason}_bytes"] += nb

    def _reap(self, run, a, b, drops, reason):
        """Non-main copies in [a, b) that nothing holds any more: dropped (single copy at rest), or with secondary
        copies on kept as secondary copies (free space only)."""
        dead = [c for c in run.ext if not c.main and not c.secondary and not c.busy() and c.a < b and c.b > a]
        if self.pc.copies:
            at = self.pc.copies_at
            for c in dead:
                st = c.loc
                kept = self._keeps(st) if self._held(st) else (HOST if st.loc.kind == HOST else st.loc.role) in at
                if run.keys and kept:  # (no key: _cut_holders')
                    self._secondary_on(run, c)
                    self.counters["secondary_made_bytes"] += c.loc.fa_bytes(c.b - c.a)
                else:
                    self._remove_copy(run, c, drops, reason)
            return
        for c in dead:
            self._remove_copy(run, c, drops, reason)

    # ------------------------------------------------------------------ secondary copies
    def _secondary_delta(self, run, st, n):
        self._cmark.add(run)
        k = run.secondary_at.get(st, 0) + n
        if k:
            run.secondary_at[st] = k
            if n > 0:
                st.secondary_runs[run] = None
                st.secondary_runs.move_to_end(run)
        else:
            run.secondary_at.pop(st, None)
            st.secondary_runs.pop(run, None)

    def _secondary_on(self, run, c):
        """Idle non-main copy c becomes a secondary: free space for the accounting, still readable."""
        n = c.b - c.a
        c.secondary, c.staged = True, False
        c.loc.add_fa(n, -1)
        c.loc.add_secondary_fa(n)
        self._secondary_delta(run, c.loc, n)

    def _secondary_off(self, run, c):
        """Secondary copy c is pinned, leased or becomes the main copy: it counts as capacity again."""
        n = c.b - c.a
        c.secondary = False
        c.loc.add_secondary_fa(n, -1)
        c.loc.add_fa(n)
        self._secondary_delta(run, c.loc, -n)

    def _drop_oldest_secondary_run(self, st, over, drops, reason):
        """Drop every secondary copy at st of the run whose secondary copies there are the oldest; returns `over` less
        their bytes (subtracted copy by copy)."""
        run = next(iter(st.secondary_runs))
        for c in [c for c in run.ext if c.loc is st and c.secondary]:
            over -= st.fa_bytes(c.b - c.a)
            self._remove_copy(run, c, drops, reason)
        st.secondary_runs.pop(run, None)  # (no secondary copy left there)
        return over

    def _reclaim(self, st, drops, over=None):
        """Drop secondary copies at st (oldest first: FA secondary copies, then speculative snapshots) until used +
        external + secondary fit the capacity (`over`: until that many bytes went). O(1) per secondary copy, no data
        moves. Returns the bytes still short."""
        over = st.over() if over is None else over
        while over > 0:
            if st.secondary_runs:
                over = self._drop_oldest_secondary_run(st, over, drops, "reclaim")
            elif st.secondary_snaps:
                sn = next(iter(st.secondary_snaps))
                over -= sn.total
                self._drop_snap(sn, "reclaim", drops)
            else:
                break
        return over

    def _settle(self, out):
        """End of a public call: retried spills waiting on a target that gained room are planned again
        (_respill_wake); reclaim secondary copies wherever used / external grew past the capacity."""
        self._respill_wake()
        if self._failed:
            self._failed.clear()
        self._ops = 0  # (the retried spills woken here count toward this call)
        g = self._grew
        if g:
            for st in sorted(g, key=lambda x: x.loc.id) if len(g) > 1 else g:
                if (st.secondary_runs or st.secondary_snaps) and st.over() > 0 and not self._private(st):
                    self._reclaim(st, out)
            g.clear()
        return out

    def _ensure_copy(self, run, a, b, st, main, pin, slots=None, engine=False):
        """A copy of blocks [a, b) at st (made where missing; `main` / `pin` applied to all of it). `slots`:
        (first position, per-block slots) the engine reported for st: new copies take theirs, copies at st that had
        none get them; copies that had slots keep them. `engine`: st's engine holds the new copies' pages already."""
        self._cmark.add(run)
        self._split(run, a)
        self._split(run, b)
        have = sorted((c for c in run.ext if c.loc is st and c.a < b and c.b > a), key=lambda c: c.a)
        x = a
        for c in have:
            if c.a > x:
                self._new_copy(run, x, c.a, st, main, pins=pin, slots=_slots_at(slots, x, c.a), engine=engine)
            self._pin_main(c, -1)
            if c.secondary:
                self._secondary_off(run, c)
            if main and not c.main:
                c.main, c.staged = True, False  # (a staged copy that becomes the main copy is no staged copy)
                self._main_delta(run, st, c.b - c.a)
            c.pins += pin
            self._pin_main(c, 1)
            if c.slots is None:
                c.slots = _slots_at(slots, c.a, c.b)
            x = c.b
        if x < b:
            self._new_copy(run, x, b, st, main, pins=pin, slots=_slots_at(slots, x, b), engine=engine)

    def _set_main(self, run, a, b, st, pin, drops, reason, slots=None, engine=False):
        self._split(run, a)
        self._split(run, b)
        for c in run.ext:
            if c.main and c.loc is not st and c.a >= a and c.b <= b:
                self._pin_main(c, -1)
                c.main = False
                self._pin_main(c, 1)
                self._main_delta(run, c.loc, -(c.b - c.a))
        self._ensure_copy(run, a, b, st, True, pin, slots, engine)
        self._reap(run, a, b, drops, reason)

    def _unregister(self, move):
        lst = self.moves_by_run.get(move.run)
        if lst is not None:
            lst.remove(move)
            if not lst:
                del self.moves_by_run[move.run]

    def _snap_relocate(self, sn, dst):
        self._cmark.add(sn.run)
        src = sn.loc
        src.add_bytes(sn.nbytes, -1)
        src.snap_bytes -= sn.total
        src.snaps.pop(sn, None)
        sn.loc = dst
        dst.add_bytes(sn.nbytes)
        dst.snap_bytes += sn.total
        dst.snaps[sn] = None

    # ------------------------------------------------------------------ drops of whole units
    def _drop_snap(self, sn, reason, drops):
        run = sn.run
        self._cmark.add(run)
        del run.snaps[sn.q]
        run.snap_q.remove(sn.q)
        st = sn.loc
        if sn.secondary:
            st.add_secondary_bytes(sn.nbytes, -1)
            st.secondary_snaps.pop(sn, None)
            run.n_secondary_snaps -= 1
            drops.append(Drop(st.loc, "snap", sn.total, reason, q=sn.q, slots=sn.slots, run=sn.run))
            self.counters[f"drop_{reason}_bytes"] += sn.total
            return
        st.add_bytes(sn.nbytes, -1)
        st.snap_bytes -= sn.total
        st.snaps.pop(sn, None)
        self.lru_snaps.pop(sn, None)
        self.n_snap -= 1
        p = sn.pred
        if p is not None:
            self._remove_succ(p, sn)
        succ, sn.succ = sn.succ, []
        self.sup_snaps.pop(sn, None)
        for t in succ:
            t.pred = None
            if p is not None:
                self._add_succ(p, t)
        drops.append(Drop(st.loc, "snap", sn.total, reason, q=sn.q, slots=sn.slots, run=sn.run))
        self.counters[f"drop_{reason}_bytes"] += sn.total
        self.counters["snap_drops"] += 1

    def _drop_tail(self, run, u0, reason, drops):
        """Drop FA [u0, end) of `run` (all copies; none may be busy) and its snapshots beyond u0."""
        for q in [q for q in run.snap_q if q > u0]:
            self._drop_snap(run.snaps[q], reason, drops)
        self._split(run, u0)
        for c in [c for c in run.ext if c.a >= u0]:
            self._remove_copy(run, c, drops, reason)
        gone = run.keys[u0 - run.pos0:]
        collections.deque(map(self.index.__delitem__, gone), maxlen=0)
        del run.keys[u0 - run.pos0:]
        self._cmark.add(run)
        self.counters["fa_blocks_dropped"] += len(gone)
        if self._hint:
            self._hint_dropped(run, gone)
        if self._es is not None:
            self._es_dropped(run, u0, gone)
        if not run.keys:
            self.lru_runs.pop(run, None)
            for st in list(run.locs):
                st.runs.pop(run, None)
            run.locs.clear()
            if run.parent is not None:
                run.parent.children.remove(run)
                self._cmark.add(run.parent)
        self.version += 1

    def _drop_unit(self, u, reason):
        if self._mx is not None:
            self._mx.drop_unit(u, reason)
        drops = []
        if reason == "capacity":
            if self._age_edges is not None:
                self._count_capacity_drop(u)
            if self._es is not None and u.kind == "tail":
                self._es_count_drop(u)
            if self.drop_ages is not None:
                self.drop_ages.append((u.age, u.nbytes))
            if (self.pc.kind == "value" or self._oracle_alive) and u.v >= 0:
                self.price = u.v if not self.price else 0.95 * self.price + 0.05 * u.v
        if u.kind == "tail":
            self._drop_tail(u.run, u.a, reason, drops)
        elif u.kind == "snap":
            self._drop_snap(u.snap, reason, drops)
        self.version += 1
        return drops

    # ================================================================== policy: value and victims
    def _tail_unit(self, run, now, relevant=None, start=0):
        view = self._view  # (the directory as it is, or a dry run's overlay: CtxHold._room_for)
        end = view.end(run)
        cut = run.pos0
        for ch in run.children:
            if ch.pos0 > cut and view.end(ch) > ch.pos0:
                cut = ch.pos0
        for c in run.ext:
            if c.b > cut and c.busy():
                cut = c.b
        qs = run.snap_q
        if run.n_secondary_snaps or view.dry:
            qs = [q for q in qs if not run.snaps[q].secondary and not view.gone(run.snaps[q])]
        for q in qs:
            if q > cut and run.snaps[q].busy():
                cut = q
        if run.ses:  # (evict_session: what no session's last prompt needs goes alone)
            cut = self._es_cut(run, cut, end)
        if relevant is not None:  # (room in `relevant`: a prefix held elsewhere only stays; host_pool: from `start`)
            cut = min(max(first_in(run, cut, relevant), start), end)
        if cut >= end:
            return None
        fa_bpb = self.cfg.fa_block_bytes
        age = now - run.last_use
        if self.block_resume:
            # every block is a resume point: dropping [cut, end) loses its recompute after the prefix that stays
            nbytes = (end - cut) * fa_bpb
            if self.pc.kind == "lru":
                v = run.last_use
            elif self.pc.kind == "oracle":
                v = self._oracle_v(run, cut, end, cut, nbytes, now, age)
            else:
                v = self._p(age, run) * self.cfg.cost_ms(cut, end - cut) / max(nbytes, 1)
            return Unit("tail", v, age, nbytes, run=run, a=cut)
        i = bisect.bisect_right(qs, cut)
        inside = qs[i:]
        if not inside or inside[-1] < end:
            # FA beyond the last snapshot of this run serves no resume point: dead weight
            u0 = max(cut, inside[-1]) if inside else cut
            v = run.last_use if self.pc.kind == "lru" else 0.0
            return Unit("tail", v, age, (end - u0) * fa_bpb, run=run, a=u0)
        s_end = run.snaps[inside[-1]]
        u0 = max(cut, inside[-2]) if len(inside) >= 2 else cut
        snaps = [run.snaps[q] for q in inside if q > u0]
        nbytes = (end - u0) * fa_bpb + sum(s.total for s in snaps)
        if self.pc.kind == "lru":
            v = run.last_use
        else:
            p = view.pred(s_end)
            f = min(p.q if p is not None else 0, u0)
            if self.pc.kind == "oracle":
                v = self._oracle_v(run, u0, end, f, nbytes, now, age)
            else:
                v = self._p(age, run) * self.cfg.cost_ms(f, end - f) / max(nbytes, 1)
        return Unit("tail", v, age, nbytes, run=run, a=u0, snaps=snaps)

    def _oracle_v(self, run, a, b, f, nbytes, now, age):
        """Oracle value of FA [a, b) of run (resume fallback f <= a). oracle_level "full": recompute the next user
        saves, per byte, per second until it comes; 0 when no request ever resumes through it. "time": the current
        value's cost per byte over the seconds to the next use. "alive": the current value function for units some
        request will use again; -1 (dropped first) for the others."""
        dt, ce = self.next_use(run, a, b, now)
        lvl = self.pc.oracle_level
        if dt == float("inf") or ce <= a:
            return 0.0 if lvl == "full" else -1.0
        if lvl == "full":
            return self.cfg.cost_ms(f, ce - f) / max(nbytes, 1) / max(dt, 1.0)
        c = self.cfg.cost_ms(f, b - f) / max(nbytes, 1)
        return c / max(dt, 1.0) if lvl == "time" else self._p(age, run) * c

    def _p(self, age, run=None):
        """Reuse probability of a unit idle for `age` s: the learned survival, with the age ladder on top
        (probably dead beyond max idle + margin; held near the idle cap for sessions that showed capped gaps); with
        reuse_model "predict", times the predictor's P(used again)^predict_gamma once it is ready."""
        pr = self.pr
        if pr is not None and pr.ready and run is not None:
            return self._p_survival(age, run) * pr.p(run, self.now) ** self.pc.predict_gamma
        return self._p_survival(age, run)

    def _p_survival(self, age, run=None):
        """The survival model alone (with the ladder)."""
        p = self.stats.p_reuse(age)
        pc = self.pc
        if not pc.ladder:
            return p
        dead = self._dead_age()
        if age > dead:
            return self.stats.floor * pc.dead_factor
        if run is not None and run.long_idle and age >= pc.max_idle_s - pc.cap_lead_s:
            return max(p, pc.cap_return_p)
        return p

    def _dead_age(self):
        return self.pc.max_idle_s + self.pc.idle_margin_s

    def _fork_valued(self, sn):
        return self.pc.fork_snapshots and (sn.kind == "fork" or sn.fork_uses > 0)

    def _snap_value(self, sn, now, last=None):
        view = self._view
        last = sn.last_use if last is None else last
        if self.pc.kind == "lru":
            return last
        p = view.pred(sn)
        f = p.q if p is not None else 0
        if self.pc.kind == "oracle":
            dt = self.snap_use(sn, now)
            if dt == float("inf"):
                return 0.0 if self.pc.oracle_level == "full" else -1.0
            if self.pc.oracle_level != "alive":
                return self.cfg.cost_ms(f, sn.q - f) / max(sn.total, 1) / max(dt, 1.0)
        if self._fork_valued(sn):
            # learned hazard of a fork point with k uses, idle since its last use
            p = self.fork.value(sn.fork_uses, now - sn.last_fork_use)
        else:
            w = self.stats.superseded_weight(*view.counts(self)) if view.has_succ(sn) else 1.0
            p = self._p(now - last, sn.run) * w
        return p * self.cfg.cost_ms(f, sn.q - f) / max(sn.total, 1)

    def _snap_unit(self, sn, now, relevant=None):
        """A superseded snapshot is a unit of its own; a leaf snapshot (the newest on its chain) only dies with the
        FA tail it makes usable (dropping it alone would turn that whole tail into dead weight), except for room where
        it rests when that tail rests elsewhere: it goes alone, and the tail stays (dead weight there)."""
        view = self._view
        if sn.busy() or view.gone(sn):
            return None
        tu = self._tail_unit(sn.run, now, relevant)
        if tu is not None and sn.q > tu.a:
            return tu  # dies with its run's tail: the candidate is that tail
        succ = view.has_succ(sn)
        if not succ and (relevant is None or sn.loc not in relevant or sn.secondary):
            return None
        # a leaf alone is priced on its chain's reuse age (what ReuseStats learns): its own last_use stops at publication
        last = sn.last_use if succ or self._fork_valued(sn) else max(sn.last_use, sn.run.last_use)
        u = Unit("snap", self._snap_value(sn, now, last), now - last, sn.total, snap=sn)
        u.sup = succ
        return u

    def _order(self, cands, hot=None, n=None):
        """LRU: superseded snapshots, then oldest first. Value: lowest value first (ties: older first); with
        reclaim_order "d3": superseded snapshots, then units idle beyond H, then lowest value per byte. `hot` (age
        ladder): units younger than this go last. Duplicates (a run's tail reached from two lists) removed. The first
        `n` (default victim_batch)."""
        cands.sort(key=self._order_key(hot))
        n = self.pc.victim_batch if n is None else n
        seen, out = set(), []
        for u in cands:
            k = (u.kind, id(u.run) if u.kind != "snap" else id(u.snap))
            if k not in seen:
                seen.add(k)
                out.append(u)
                if len(out) >= n:
                    break
        return out

    def _order_key(self, hot=None):
        """The sort key of the drop order (_order): smaller goes first."""
        ab = self.pc.ablate
        fv = self._fork_valued
        sup = (lambda u: u.kind == "snap" and (u.snap.succ if u.sup is None else u.sup) and not fv(u.snap)) if (
            "superseded_first" not in ab) else (lambda u: False)
        if self.pc.kind == "lru":
            # superseded window snapshots first, as d3 does for value: they are young, so LRU age alone never reaches
            # them
            key = lambda u: (0 if sup(u) else 1, u.v)
            if self._hint:
                key = self._hint_key(key)
            elif self._es is not None:
                key = self._es_key(key)
        elif self.pc.kind == "oracle" and not self._oracle_alive:
            key = lambda u: (u.v, -u.age)
            hot = None
        elif self.pc.reclaim_order == "d3":
            H = self._dead_age() if self.pc.ladder else self.stats.H
            if "dead_after_h" in ab:
                H = float("inf")
            if "value_order" in ab:
                key = lambda u: (0 if sup(u) else 1 if u.age > H else 2, -u.age)
            else:
                key = lambda u: (0 if sup(u) else 1 if u.age > H else 2, u.v, -u.age)
        elif "value_order" in ab:
            key = lambda u: -u.age
        else:
            key = lambda u: (u.v, -u.age)
        if hot is not None:
            k0 = key
            key = lambda u: (u.age < hot, k0(u))
        if self._oracle_alive:
            # oracle "alive": units no request will use again go first, the rest in the current order
            k1 = key
            key = lambda u: (u.v >= 0, k1(u))
        return key

    @staticmethod
    def _in(u, relevant):
        if u.kind == "snap":
            return u.snap.loc in relevant
        for c in u.run.ext:
            if c.b > u.a and not c.secondary and c.loc in relevant:
                return True
        return any(s.loc in relevant for s in u.snaps)

    def _global_cands(self, now, relevant=None, keep=None, scan=None, n=None):
        """Drop candidates of the pool (or of the locations in `relevant`), best victim first: the oldest few of each
        list (LRU: `victim_batch`; value: `victim_scan`; `scan`: that many) plus the oldest superseded snapshots
        (young, yet the first to go under LRU and reclaim_order d3; under reclaim_order "value" priced by their learned
        weight). `keep`: only the candidates it accepts (before the best are taken); `n`: how many (`_order`)."""
        K = scan if scan is not None else self.pc.victim_scan if self.pc.kind != "lru" else self.pc.victim_batch
        pr = ps = None
        tail, snap = self._tail_unit, self._snap_unit
        if relevant is not None:
            pr, ps = run_may_be_in, snap_may_be_in
            tail, snap = (lambda r, t: self._tail_unit(r, t, relevant)), (lambda x, t: self._snap_unit(x, t, relevant))
        if relevant is not None and len(relevant) <= 2:
            at = None  # (one location: its own list, with what the scans keep about its runs: eligible.py)
            if len(relevant) > 1:
                # equal last uses keep a stable order: the locations by id, each one's runs / snapshots as it lists
                # them (iterating a set of objects would order them by their addresses)
                sts = sorted(relevant, key=lambda x: x.loc.id)
                runs = sorted(dict.fromkeys(r for st in sts for r in st.runs), key=lambda r: r.last_use)
                snaps = sorted((s for st in sts for s in st.snaps), key=lambda s: s.last_use)
            else:
                (at,) = relevant
                runs, snaps = at.runs, at.snaps  # (iterated in place: no copy)
            c = self._run_cands(runs, now, relevant, K, pr, tail, at)
            c += self._cands(iter(snaps), snap, now, relevant, K, ps, CAND_SCAN, None, ("snap", relevant))
        else:
            c = self._run_cands(self.lru_runs, now, relevant, K, pr, tail)
            c += self._cands(iter(self.lru_snaps), snap, now, relevant, K, ps, CAND_SCAN, None, ("snap", relevant))
            c += self._cands(iter(self.sup_snaps), snap, now, relevant, K, ps, CAND_SCAN, None, ("snap", relevant))
            if relevant is not None and self.pc.evict_global:
                # and the oldest few of each place: a pool scan gives up after the chains it cannot use and finds
                # nothing when the oldest ones are in other places or held (a place's list has a unit demoted into it
                # at its end whatever its age, so the pool's scan stays first)
                for st0 in sorted(relevant, key=lambda x: x.loc.id):
                    c += self._run_cands(st0.runs, now, relevant, K, pr, tail)
                    c += self._cands(iter(st0.snaps), snap, now, relevant, K, ps, CAND_SCAN, None, ("snap", st0))
        if self._hint:  # (one-request chains, and evict_value's short ones, are young: oldest-first scans miss them)
            c += self._hint_cands(tail, now, relevant, K, pr, CAND_SCAN)
        k = self.pc.victim_scan * 4 if self.pc.kind == "oracle" else self.pc.victim_sample
        if k:
            if self._fixed_sample is None:
                runs, snaps = self._sample(k)
            else:  # (what earlier drops of the call left of it)
                runs = [r for r in self._fixed_sample[0] if r in self.lru_runs]
                snaps = [s for s in self._fixed_sample[1] if s.run.snaps.get(s.q) is s]
            c += self._cands(iter(runs), tail, now, relevant, len(runs), pr, CAND_SAMPLE, None, ("sample", relevant))
            c += self._cands(iter(snaps), snap, now, relevant, len(snaps), ps, CAND_SAMPLE, None, ("sample", relevant))
        if keep is not None:
            c = [u for u in c if keep(u)]
        out = self._order(c, n=n)
        if self._mx is not None and not self._view.dry:
            self._mx.cands(1, c, out)
        return out

    def _global_victim(self, now, relevant=None):
        c = self._global_cands(now, relevant)
        return c[0] if c else None

    def _refresh(self, u, now, relevant):
        """Re-derive a queued drop candidate from the present state (None if it is gone or not droppable)."""
        if u.kind == "snap":
            sn = u.snap
            if sn.run.snaps.get(sn.q) is not sn:
                return None
            v = self._snap_unit(sn, now, relevant)
        else:
            if u.run not in self.lru_runs:
                return None
            v = self._tail_unit(u.run, now, relevant)
        if v is None or (relevant is not None and not self._in(v, relevant)):
            return None
        v.src = u.src
        return v

    def _local_unit(self, run, now, st):
        copies = self._local_copies(run, st)
        if not copies:
            return None
        lo = min(c.a for c in copies)
        hi = max(c.b for c in copies)
        n = sum(c.b - c.a for c in copies)
        age = now - run.last_use
        if self.pc.kind == "lru":
            v = run.last_use
        elif self.pc.kind == "oracle":
            v = self._oracle_v(run, lo, hi, lo, st.fa_bytes(hi - lo), now, age)
        else:
            v = self._p(age, run) * self.cfg.cost_ms(lo, hi - lo) / max(st.fa_bytes(hi - lo), 1)
        return Unit("copies", v, age, st.fa_bytes(n), run=run, copies=copies)

    def _leased_cands(self, st, now, keep=None):
        """move_leased: demotion candidates at st made of the main copies there that only readers hold (leased, not
        pinned, not moving), oldest first. `keep`: only the candidates it accepts."""
        def unit(run, t):
            copies = self._leased_copies(run, st)
            if not copies:
                return None
            u = Unit("copies", run.last_use, t - run.last_use, st.fa_bytes(sum(c.b - c.a for c in copies)), run=run,
                     copies=copies)
            u.leased = True
            return u

        c = self._runs_at(st, LEASED, unit, now, self.pc.victim_batch, CAND_LOCAL)
        return c if keep is None else [u for u in c if keep(u)]

    def _local_cands(self, st, now, keep=None):
        """Demotion candidates at st (at-rest main copies of runs, snapshots), best victim first. `keep`: only the
        candidates it accepts (before the best are taken)."""
        K = self.pc.victim_scan if self.pc.kind != "lru" else self.pc.victim_batch
        c = self._runs_at(st, LOCAL, lambda r, t: self._local_unit(r, t, st), now, K, CAND_LOCAL)
        c += self._cands(iter(st.snaps), lambda s, t: None if s.busy() else
                         Unit("snap", self._snap_value(s, t), t - s.last_use, s.total, snap=s), now, None, K, None,
                         CAND_LOCAL, None, ("snap", st))
        ks = 4 * K if self.pc.kind == "oracle" else self.pc.victim_sample
        if ks and st.loc.kind == GPU and len(st.runs) > K:
            import random  # young units too (a sample)

            rs = random.Random(len(st.runs) * 7919 + int(now)).sample(list(st.runs), min(ks, len(st.runs)))
            c += self._cands(iter(rs), lambda r, t: self._local_unit(r, t, st), now, None, len(rs), None,
                             CAND_LOCAL_SAMPLE, None, ("sample", st))
        if keep is not None:
            c = [u for u in c if keep(u)]
        out = self._order(c, self.pc.hot_window_s if self.pc.ladder and st.loc.kind == GPU else None)
        if self._mx is not None:
            self._mx.cands(0, c, out, st)
        return out

    # ------------------------------------------------------------------ placement
    def _target_list(self, st):
        out = []
        tl = self._op_reach(st, tuple(self.pc.gen_demote_targets if st.loc.role == GEN and self.pc.gen_demote_targets
                                      else self.pc.demote_targets.get(st.loc.role, ())))
        if self.pc.ctx_pool and CTX not in tl and (st.loc.kind == HOST or (
                st.loc.role == GEN and self.cfg.paths.gen_read_via_nic and not self.pc.ctx_pool_room)):
            # ctx pool: ctx HBM takes at-rest FA from hosts, and from gens only when a gen's HBM is read over its
            # NIC: without that path the move would read the gen over NVLink, which slows its decode. ctx_pool_room:
            # from hosts only (their overflow)
            tl += (CTX,)
        for t in tl:
            if t == "host_same_node":  # (the host locations of its machine: its node's, or Location.machine's)
                if st.loc.machine is None:
                    h = self.host_of.get(st.loc.node)
                    out += [h] if h is not None and h is not st else []
                else:
                    out += [s for s in self.states if s.loc.kind == HOST and s is not st
                            and (s.loc.machine if s.loc.machine is not None else s.loc.node) == st.loc.machine]
            elif t == "host":
                out += [s for s in self.states if s.loc.kind == HOST and s is not st]
            elif t == "host_nogpu":  # (host memory of a node without GPUs: an arena written and read over NICs)
                out += [s for s in self.states if s.loc.kind == HOST and s is not st and s.loc.node not in
                        self.node_role]
            elif t == "host_ctx":  # (host memory of a node whose GPUs are all ctx GPUs, or declared ctx without any)
                out += [s for s in self.states if s.loc.kind == HOST and s is not st
                        and self._gpu_roles.get(s.loc.node, {self.node_role.get(s.loc.node)}) == {CTX}]
            elif t in (CTX, GEN):
                out += [s for s in self.states if s.loc.kind == GPU and s.loc.role == t and s is not st]
        res = list(dict.fromkeys(out))  # (each once, in order)
        if st.loc.sealed:
            # head slices: a sealed location's units go only to a location exclusive to it (its own host domain)
            res = [s for s in res if s.loc.exclusive is st.loc]
        elif any(s.loc.exclusive is not None or (st.loc.sliced and s.loc.kind != HOST) for s in res):
            # an exclusive location takes no one else's units; a sliced one's are written out whole into hosts only
            res = [s for s in res if s.loc.exclusive is None and (s.loc.kind == HOST or not st.loc.sliced)]
        if st.loc.passive:
            res = [s for s in res if not s.loc.passive]  # (nobody could move the bytes: see Location.passive)
        return res

    def path_cost(self, src, dst):
        """Cost weight per byte of moving from src to dst (LocState or Location): what the bytes cost the busy GPUs
        they cross, not their time (paths.cost)."""
        src = self.ls.get(src, src)
        dst = self.ls.get(dst, dst)
        key = (src, dst)
        c = self._cost_cache.get(key)
        if c is None:
            c = self._cost_cache[key] = cost(self.cfg.paths, self.node_role, src.loc, dst.loc)
        return c

    def _targets_for(self, st, u):
        """Demotion targets of unit u at st: an offered unit is moved by st's own process only (to its node's host);
        no other process may read it."""
        if u.kind == "snap" and u.snap.offered:
            return []  # (an offered snapshot is dropped, never moved: its process may let it go, snapoffer.py)
        ts = self._targets[st]
        if u.kind == "copies" and any(c.offered for c in u.copies):
            ts = [t for t in ts if t.loc.kind == HOST and t.loc.node == st.loc.node]
        return ts

    def _unit_pools(self, t, u, src=None):
        """ctx_pool_room: {pool: bytes} unit u would occupy at a ctx GPU t when it comes from a host (``src``); None
        otherwise (one pool there, the switch off, or another source): the tightest pool answers."""
        if not (t.room_by_pool and src is not None and src.loc.kind == HOST) or len(t.cap) < 2:
            return None
        if u.kind == "snap":
            out = collections.Counter()
            for name, b in u.snap.nbytes.items():
                out[t.lc_pool[name]] += b
            return out
        tot = sum(b for _, b in t.fa_pools)
        return {p: u.nbytes * b / tot for p, b in t.fa_pools}

    def _make_room_for(self, st, u, ts, out, drop=True):
        """No target `ts` of unit u at st has room: make room at the cheapest that could hold u once emptied
        (_could_hold; the order ignores where a retried spill last failed). Returns whether u is still whole."""
        able = [x for x in ts if self._could_hold(x, u)]
        if able:
            t0 = min(able, key=lambda x: (self.path_cost(st, x), -x.free()[0]))
            need, p0 = self._room_need(t0, u)
            out += self._make_room(t0, need, 1, {p0}, drop)
        return self._valid(u, st)

    @staticmethod
    def _could_hold(t, u):
        """Could t hold unit u if it held nothing else (each pool's capacity): the least a target to make room at
        needs. (MR !76's check that a target's droppable bytes suffice is of the same kind: the two are to merge into
        one feasible-target test.)"""
        if u.kind == "copies":
            n = sum(c.b - c.a for c in u.copies)
            return all(t.cap[p] >= n * b for p, b in t.fa_pools)
        return all(t.cap[t.lc_pool[k]] >= b for k, b in u.snap.nbytes.items())

    def _room_need(self, t0, u):
        """Bytes to free at t0 so that unit u fits above its high watermark, and the pool they are needed in: t0's
        tightest pool (the one _room checks)."""
        p0, f0, c0 = t0.tight()
        return u.nbytes + t0.high * c0 - (f0 + t0.outgoing), p0

    def _room_pending(self, st, u):
        """strict_room: some target of u takes it once the moves out of that target complete (room counting its
        outgoing); then st waits for them instead of dropping."""
        return any(self._room(t, st, u.nbytes, self._unit_pools(t, u, st)) for t in self._targets_for(st, u))

    def _choose_target(self, st, nbytes, u, avoid=None):
        """The cheapest target of u at st with room (`avoid`, where a retried spill last failed: only if no other)."""
        best, bk = None, None
        for t in self._targets_for(st, u):
            if not self._room(t, st, nbytes, self._unit_pools(t, u, st), self.pc.strict_room):
                continue
            k = (t is avoid, self.path_cost(st, t), -t.free()[0])
            if bk is None or k < bk:
                best, bk = t, k
        return best

    def _rate(self, src, dst):
        """Bytes/s of a load src -> dst (LocStates); ranks the copies a load may read (nearest copy; paths.rate)."""
        key = (src, dst)
        r = self._rate_cache.get(key)
        if r is None:
            r = self._rate_cache[key] = rate(self.cfg.paths, self.node_role, src.loc, dst.loc)
        return r

    def _end_outgoing(self, src, mv):
        """Move `mv` out of `src` ended (complete or given up): its bytes stop counting as free there, unless they
        already did (stale)."""
        if mv.stale:
            self.counters["move_stale_ended"] += 1
        else:
            src.outgoing = max(0.0, src.outgoing - mv.nbytes)

    def _plan_moves(self, u, st, t, reason):
        if self._mx is not None:
            self._mx.plan_moves(u, st, t, reason)
        moves = []
        self._cmark.add(u.run if u.kind == "copies" else u.snap.run)
        if u.kind == "copies":
            for c in u.copies:
                n = c.b - c.a
                nb = st.fa_bytes(n)
                c.moving += 1
                st.outgoing += nb
                t.reserve_fa(n)
                mv = Move(st.loc, t.loc, "fa", nb, reason, run=u.run, a=c.a, b=c.b, id=next(self._ids), t0=self.now)
                self.moves[mv.id] = mv
                self.moves_by_run.setdefault(u.run, []).append(mv)
                moves.append(mv)
        else:
            sn = u.snap
            sn.moving += 1
            st.outgoing += sn.total
            t.add_bytes(sn.nbytes)
            mv = Move(st.loc, t.loc, "snap", sn.total, reason, snap=sn, id=next(self._ids), t0=self.now)
            self.moves[mv.id] = mv
            moves.append(mv)
        self.version += 1
        return moves

    def _make_room(self, st, need, depth=0, pools=None, drop=True, hard=False):
        """Free `need` bytes at st: demote its lowest-value at-rest units to the cheapest target with room; if no
        target has room, make room at the cheapest target first (recursively, at most two levels; a host never makes
        room at another host), and if the pool is full, drop
        the lowest-value unit among those that hold bytes where room is needed. Candidates come from one scan
        (a queue), re-validated when taken; a queue is rescanned only when it runs dry. `pools`: the pools of st the
        room is needed in (None: all of them). A unit counts by the bytes it frees there, and one that frees none
        there is not taken: an FA claim on a GPU whose FA and window pages are separate pools is not met by demoting
        snapshots, nor a full window pool by demoting FA.
        `drop=False`: demotions only, no drop. `hard`:
        the engine lacks the pages now (evict_global: _room_for)."""
        now, out, freed = self.now, [], 0.0
        relevant, stops = None, self._skip_stops
        lq, gq, guard = [], [], 0
        pools = set(st.cap) if pools is None else pools
        fa_bpb = sum(b for p, b in st.fa_pools if p in pools)
        if self._held(st):  # (its secondary copies first: no bytes move)
            freed = self._drop_held(st, need, pools, out)

        def pb(x):
            return self._pool_bytes(x, st, pools)

        def frees(x):
            return pb(x) > 0

        keep = frees if pools != set(st.cap) else None  # (one pool, or all of them: every unit here frees some)
        if self._mx is not None:
            self._mx.make_room(st, need)
        if st.secondary_held and drop and keep is None and st.pool is None and (
                st.secondary_runs or st.secondary_snaps):  # (host_secondary_once: a host's backups go first)
            freed = need - self._reclaim(st, out, need)
            self.counters["reclaim_for_room_bytes"] += freed
        while freed < need and guard < self.pc.max_moves_per_call:
            guard += 1
            if self.pc.evict_global and not self._room_budget():
                self.counters["room_wait_budget"] += 1
                st.deferred = need - freed
                return out
            u = None
            while lq and u is None:
                x = lq.pop(0)
                u = x if self._valid(x, st) else None
            if u is None:
                lq = self._local_cands(st, now, keep)
                u = lq.pop(0) if lq else None
            if u is None and self.pc.move_leased and st.loc.role == GEN:
                lq = self._leased_cands(st, now, keep)  # (nothing at rest: what queued plans are still to read)
                u = lq.pop(0) if lq else None
            if u is None:
                # nothing to move: only drops of units with bytes here can help
                gc = self._global_cands(now, {st}, keep) if drop else None
                g = gc[0] if gc else None
                if g is None:
                    if self._skip_stops > stops:  # (the scans stopped at their skip limit behind busy runs: #91)
                        self.counters["cand_scan_skip_limit"] += 1
                        self._note_skipstop(st)  # (by st's role, and its pinned split)
                    break
                freed += pb(g)
                out += self._room_act(self._drop_unit(g, "capacity"))
                continue
            if self.pc.copies and u.kind == "copies" and (u.run.secondary_at or self.pc.flip_leased):
                n = self._flip(u.run, st, out)
                if n:  # the main copy went onto secondary copies at targets with room, no bytes moved
                    self._room_act(())
                    freed += n * fa_bpb
                    continue
            t = self._choose_target(st, u.nbytes, u)
            if drop and self._op_lru and st in self._op_writers:  # (one LRU over st and the pool: onepool.py)
                g = self._op_here(st, u, t, keep)
                if g is not None:
                    lq.insert(0, u)
                    freed += pb(g)
                    out += self._room_act(self._op_drop(st, g))
                    continue
            if t is None and self._flip_to.get(st) and u.kind == "copies" and u.run.secondary_at:
                n = self._flip(u.run, st, out, fallback=True)
                if n:  # no demotion target has room: the main copy goes onto a flip-only target's secondary copy
                    self._room_act(())
                    freed += n * fa_bpb
                    continue
            ts = self._targets_for(st, u)
            if t is None and depth < 2 and ts and st.loc.kind != HOST and not self._drops_among(ts):
                # (a host without a host target with room drops: making room at another host from here would move
                # that host's units on, possibly back to this one; evict_global over last-tier targets: the drops below)
                t0 = min(ts, key=lambda x: (self.path_cost(st, x), -x.free()[0]))
                n0, p0 = self._room_need(t0, u)
                if self.pc.evict_global:
                    # (evict_global) t0 passes down what it can, no drop: every drop is chosen below, in the one order
                    # over all the targets that can take u
                    if self._targets[t0]:
                        out += self._make_room(t0, n0, depth + 1, {p0}, drop=False)
                        if not self._valid(u, st):
                            continue
                        t = self._choose_target(st, u.nbytes, u)
                else:
                    g = self._cheaper_here(st, t0, now, keep, u.nbytes) if self.pc.ctx_hold and drop else None
                    if g is not None:
                        # (ctx_hold) making room at t0 for u drops what t0 values least; one here is worth less: it
                        # goes instead, with no copy (a full target takes a unit only by losing another)
                        self.counters["drop_here_by_value"] += 1
                        lq.insert(0, u)
                        freed += pb(g)
                        out += self._drop_unit(g, "capacity")
                        continue
                    out += self._make_room(t0, n0, depth + 1, {p0}, drop)
                    if not self._valid(u, st):
                        continue  # the recursion dropped or moved it
                    t = self._choose_target(st, u.nbytes, u)
            if t is None and self.pc.strict_room and self._room_pending(st, u):
                # the target frees its bytes when its moves out complete: wait for them (no drop now)
                self.counters["room_pending"] += 1
                st.deferred = need - freed
                return out
            if t is None and self.pc.evict_global and ts is not None:
                # evict_global: drops in the one order among st and u's targets, until one takes u or st's unit comes
                if not drop:
                    break
                r, x = self._room_for(st, u, ts, out, True, keep, hard)
                if r == "here":
                    lq.insert(0, u)  # try u again once there may be room
                    freed += pb(x)
                    out += self._room_act(self._drop_unit(x, "capacity"))
                    continue
                if r == "wait":
                    st.deferred = need - freed
                    return out
                if r == "none":
                    if self._valid(u, st):
                        break  # (nothing to drop here, and no target can take u)
                    continue
                t = x
            elif relevant is None:
                relevant = self._relevant(st)
            if t is None:
                if not drop:
                    break
                g = self._pop_global(gq, now, relevant)
                if g is None:
                    gq = self._global_cands(now, relevant)
                    g = self._pop_global(gq, now, relevant)
                if g is None:
                    if self._skip_stops > stops:  # (no drop candidate after a scan stopped at its skip limit: #91)
                        self.counters["cand_scan_skip_limit_drop"] += 1
                    break
                lq.insert(0, u)  # try u again once there may be room
                freed += pb(g)
                out += self._room_act(self._drop_unit(g, "capacity"))
                continue
            if self.pc.evict_global and not self._room_budget():  # (the room is made: u moves in the next call)
                self.counters["room_wait_budget"] += 1
                st.deferred = need - freed
                return out
            freed += pb(u)
            out += self._room_act(self._plan_moves(u, st, t, "demote"))
        st.deferred = 0.0
        return out

    @staticmethod
    def _pool_bytes(u, st, pools):
        """Bytes unit u frees at st in `pools`: its main copies there, its snapshots there."""
        if u.kind == "snap":
            sn = u.snap
            return sum(n for name, n in sn.nbytes.items() if st.lc_pool[name] in pools) if sn.loc is st else 0.0
        b = 0.0
        bpb = sum(x for p, x in st.fa_pools if p in pools)
        if bpb:
            if u.kind == "copies":
                b = sum(c.b - c.a for c in u.copies) * bpb
            else:
                for c in u.run.ext:
                    if c.loc is st and c.main and not c.secondary and c.b > u.a:
                        b += (c.b - max(c.a, u.a)) * bpb
        for sn in u.snaps:
            if sn.loc is st:
                b += sum(n for name, n in sn.nbytes.items() if st.lc_pool[name] in pools)
        return b

    def _pop_global(self, gq, now, relevant):
        while gq:
            g = self._refresh(gq.pop(0), now, relevant)
            if g is not None:
                return g
        return None

    @staticmethod
    def _valid(u, st):
        if u.kind == "snap":
            sn = u.snap
            return sn.run.snaps.get(sn.q) is sn and sn.loc is st and not sn.busy()
        ext = u.run.ext
        if u.leased:
            return all(c in ext and c.main and c.loc is st and not c.pins and not c.moving for c in u.copies)
        return all(c in ext and c.main and c.loc is st and not c.busy() for c in u.copies)

    def _relevant(self, st):
        rel, frontier = {st}, [st]
        for _ in range(3):
            nxt = []
            for s in frontier:
                for t in self._targets[s]:
                    if t not in rel:
                        rel.add(t)
                        nxt.append(t)
            frontier = nxt
        return rel

    def _spill(self, r0, m, st):
        """Decode ended on a gen: move the request's at-rest FA main copies there to the cheapest target (own host
        by default config)."""
        out = []
        for r, lo, hi in self._path(r0, m):
            if self.pc.copies and (r.secondary_at or self.pc.flip_leased):
                self._flip(r, st, out, lo, hi)  # old blocks whose secondary copy survives elsewhere are not spilled
            copies = [c for c in r.ext if c.loc is st and c.main and not c.busy() and c.a < hi and c.b > lo]
            if any(c.loc is st and c.main and c.leases and not c.pins and c.a < hi and c.b > lo for c in r.ext):
                self._queue_respill(r, st)  # (no running request holds it, a reader does: spilled once it is done)
            if not copies:
                continue
            n = sum(c.b - c.a for c in copies)
            u = Unit("copies", 0.0, 0.0, st.fa_bytes(n), run=r, copies=copies)
            t = self._choose_target(st, u.nbytes, u)
            ts = self._targets_for(st, u)
            if t is None and ts and self._drops_among(ts):
                how, t = self._room_for(st, u, ts, out)
                if how == "wait":
                    self.counters["spill_room_wait"] += 1  # (the copies stay; the next call or tick tries again)
                    continue
                if not self._valid(u, st):
                    continue
            elif t is None and ts:
                if not self._make_room_for(st, u, ts, out, drop=not self.pc.evict_global):
                    continue
                t = self._choose_target(st, u.nbytes, u)
                if t is None and self.pc.evict_global and not (self.pc.strict_room and self._room_pending(st, u)):
                    # (the same fallback as _make_room's: drops among the targets in the one value order)
                    how, t = self._room_for(st, u, ts, out)
                    if how == "wait":
                        self.counters["spill_room_wait"] += 1
                        continue
                    if not self._valid(u, st):
                        continue
            if t is None:
                if self.pc.strict_room and self._room_pending(st, u):
                    self.counters["spill_pending"] += 1  # (decode end: the copies stay; the watermark retries)
                    continue
                self.counters["spill_no_room"] += 1
                e = self._queue_respill(r, st) if st.loc.readable else None  # (unreadable: queued by finish)
                if e is not None:  # (D5: the tick plans it again after the back-off, or once a target gains room)
                    e.next_t = self.now + self._respill_wait(e)
                continue
            out += self._plan_moves(u, st, t, "spill")
        return out

    def _drops_among(self, ts):
        """evict_global: room for a unit no target `ts` takes comes from drops among them, when none of them demotes
        on (the last tier). A target that does (a host or ctx GPU of the ctx pool) makes room by its own demotions
        first: a drop there would lose what the tier below it still has room for."""
        return self.pc.evict_global and not any(self._targets[x] for x in ts)

    def _flip(self, run, st, drops, lo=0, hi=None, fallback=False):
        """Demotion without bytes (secondary copies): where a target of st (cheapest first) holds a secondary copy of
        blocks that are at-rest main copies at st and has room for them, that secondary copy becomes the main copy (st
        keeps a secondary copy). ``fallback``: the flip-only targets (flip_targets) instead, for when no demotion
        target of st has room: a main copy goes there only when the bytes have no cheaper place to go (it is read
        from there later). Without ``fallback``: with flip_anywhere also any other host that holds such a copy (no
        bytes move, so who may write where does not matter), and with flip_leased also a host's copy that readers
        lease (counted as used there already: it needs no room), as a host's secondary copy with host_secondary_once.
        Returns blocks flipped."""
        if hi is None:
            hi = run.end
        done = 0
        lsd = self.pc.flip_leased and not fallback
        ts = self._flip_to.get(st, []) if fallback else self._targets[st]
        if not fallback and self.pc.flip_anywhere and not st.loc.sealed:
            ts = list(ts)
            for x in run.ext:
                t = x.loc
                if (x.secondary or lsd and x.leases and not x.main) and t.loc.kind == HOST and t is not st and \
                        t.loc.exclusive is None and t not in ts:
                    ts.append(t)
        for t in ts:
            if not run.secondary_at.get(t) and not lsd:
                continue
            sp = [(x.a, x.b, x.secondary) for x in run.ext if x.loc is t and not x.offered and (  # (offered: may go)
                x.secondary or lsd and x.leases and not x.main and t.loc.kind == HOST)]
            hm = [(c.a, c.b) for c in run.ext if c.loc is st and c.main and not c.busy()]
            for xa, xb, sec in sp:
                for ca, cb in hm:
                    a, b = max(xa, ca, lo), min(xb, cb, hi)
                    if a >= b:
                        continue
                    nb = t.fa_bytes(b - a)
                    if sec and not t.secondary_held and not self._room(t, st, nb, None, self.pc.strict_room):
                        continue
                    self._set_main(run, a, b, t, 0, drops, "flip")
                    done += b - a
                    self.counters["flip_bytes"] += nb
        if done:
            self._merge(run)
        return done
