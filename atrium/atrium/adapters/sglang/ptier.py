# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The prefill-HBM last tier of a prefill server (``ATRIUM_SGL_P_TIER=1``).

A host block the directory would drop moves into this server's HBM instead (a pull, ORDERS move op "pull"): into
pages of SGLang's own allocator that its tree never sees, each stage its own layers, under a slot id stage 0 gives
the block (``TIER_SID`` + a counter, unique for the life of the process). The host copy goes once the pull landed
(``tier_landed``). The server drops a parked block by its own LRU (SGLang needs the pages, or a younger pull does),
reported lost, or when the directory says so; it never writes one back. A later request of this server reads it with
a device copy on the load thread (``local``), before the batch's NIXL reads are posted.

Stage 0 decides, at its pass's safe point (``before_process``) and in SGLang's evictions, and relays each decision in
order (``PPRelay``, request ""): stages 1..n-1 apply the same at the same point, so every stage's allocator and
evictable size stay identical. A parked page counts as evictable unless a load reads it; a page a pull still writes,
or one a load reads, is held (SGLang's idle check counts it as a session's).

A fetch (ORDERS move op "fetch", CAP_TIER_FETCH) copies another prefill server's parked pages before the service
answers the plan that reads them: stage 0 takes pages as for a pull, each stage reads its own member of the owner into
them on the fetch thread (not paced) and then that member's word and hold slots (``EpochReader.validate``), and answers
its own DONE. The PLAN that follows names the fetch: stage 0 lands its pages at its next safe point (relayed), read by
that request only (``staged``), before the plan is READY; they go back when that read ends, never parked for others."""

import bisect
import collections
import dataclasses
import logging
import queue
import threading
import time

import numpy as np

from atrium.mover.slots import merge_runs
from atrium.service import protocol as P

from .arenamem import device_thread
from .linker import covered, sub_source
from .loads import load_batch
from .pageids import tier_page_ids
from .ptierland import Landing, le as _le
from .rankstate import Source
from .settings import PrefillSettings
from .tiercore import TierCore  # re-export: the startup-selected linker for this tier
from .tierruns import Parked, expand, inside, segments

log = logging.getLogger("atrium.sglang.p")

TIER_SID = 1 << 40
#: counters the stats line always carries with the tier on
STAT_KEYS = ("tier_parked", "tier_pending", "tier_reading", "tier_pulls", "tier_pulls_refused", "tier_pulls_done",
             "tier_pulls_failed", "tier_pull_bytes", "tier_pull_us", "tier_pull_mbs", "tier_pull_wait_us",
             "tier_pull_copy_us", "tier_evict_need_pages", "tier_evict_pull_pages", "tier_drop_pages",
             "tier_read_pages", "tier_read_cut", "tier_evict_young_pages", "tier_evict_age_ms",
             "tier_read_first_blocks", "tier_read_again_blocks", "tier_gone_read_blocks", "tier_gone_unread_blocks",
             "tier_cut_reqs")
#: (``grant``) counters its stats line always carries: tier_write_before_take is 0 by construction
GRANT_KEYS = ("tier_takes", "tier_take_pages", "tier_landings_refused", "tier_write_before_take",
              "tier_empty_evicted_pages", "tier_ring_slow", "pp_tier_alloc_failed")
YOUNG_S = 80.0  # (stats only) an eviction this soon after the page landed or was last read: tier_evict_young_pages
LOAD_LOOK_S = 5e-3  # the pull thread's look at the stage's load batches while one still reads
#: (stats) edges in us of the pulls' wait and copy histograms (tier_pull_wait_us_le_<edge>,
#: tier_pull_copy_us_le_<edge>, then _le_inf): each pull counts once, in the first bucket its time does not exceed
WAIT_US = (100, 250, 500, 1000, 2000, 5000, 10000, 50000, 100000, 500000)
COPY_US = (10000, 25000, 50000, 100000, 200000, 400000, 800000, 1600000, 5000000)


class _Pull:
    """One pull on this stage, from its pages' allocation until it lands or fails."""

    __slots__ = ("s0", "n", "mid", "mv", "ids", "pages", "boot", "abandon", "ok", "kept", "ended", "hold", "t0", "rg")

    def __init__(self, s0, n, mid, mv, ids, boot, hold=None):
        self.s0, self.n, self.mid, self.mv, self.ids, self.boot, self.hold = s0, n, mid, mv, ids, boot, hold
        self.pages, self.abandon, self.ok, self.kept, self.ended = None, False, False, False, threading.Event()
        self.t0 = time.perf_counter()  # (stats) when this stage took it (a landing's: got it): its wait from here
        self.rg = None  # (a pull into a landing) its sid ranges


class PTier(Landing):
    """One stage's tier: scheduler thread, but ``local`` (the load thread), the pull worker and (``grant``,
    ptierland.py) ``order`` (the pool thread) and the fence thread."""

    chain = False  # (PTierChain: its pulls take no fetch, so no fetch thread's reader)

    def __init__(self, rank, pool, *, page_bytes, floor=0.10, per_pass=16, slice_mib=32, gbs=1.0, bufs=(),
                 device=None, copy=None, timeout_s=60.0, start_thread=True, gens=None, grant=False):
        self.rank, self.pool, self.ps, self.start_thread = rank, pool, pool.page_size, start_thread
        self.floor = int(floor * pool.num_pages)  # pages kept free of parked and pulled ones
        self.per_pass, self.slice = per_pass, max(1, (slice_mib << 20) // page_bytes)
        self.rate = gbs * 1e9  # bytes per second of this stage's pull reads (0: not paced)
        self.bufs, self.device, self.timeout_s = bufs, device, timeout_s
        self._copy, self._copier = copy, None  # copy(dsts, srcs, sizes) returns once copied (default: _gpu_copy)
        self.loc = None  # this server's location, as stage 0 last relayed it
        self.pending = {}  # first sid -> _Pull
        self.npending = 0
        # the parked sids as runs (tierruns.py), least recently used first, each dropping from its end (the directory
        # cuts a chain at its first lost block); a run read is not evictable, one dropped while read is doomed (its
        # pages go when its last read ends); a run's since (time.monotonic): eviction ages, stats only
        self.parked = self._initial_cache()
        self.cut_rids = set()  # (stats only) stage 0's distinct request ids whose lookup was cut
        self.reads = {}  # rid -> the sid ranges its lookup marked
        self.mids = {}  # stage 0: move id -> first sid of its pull
        self.orders = collections.deque()  # stage 0: pulls not taken yet
        self.lost = []  # stage 0: arrays of the sids its own LRU dropped, reported at its next safe point
        self.next = TIER_SID
        # export epochs (``gens``, exportepoch.HoldGens): each pull's hold slot, which a peer server's read of its pages
        # checks after the read; first sid of the pull -> (slot, pages), and those firsts in order
        self.gens, self.holds, self.hold_keys = gens, {}, []
        self.staged = {}  # rid -> the sid range of its fetch's pages (parked, read by rid only; ``unmark``)
        self.reader = None  # the fetch thread's own exportepoch.EpochReader (its scratch is not the load thread's)
        self.stats, self.wstats, self.lstats, self.fstats = (collections.Counter() for _ in range(4))  # (per thread)
        self.core = self.relay = self.lead = self.mover = self.make_group = self.fence = None  # (attach)
        self.t_next = 0.0
        self.clock = time.monotonic  # (ages and lifetimes, stats only: the stage's clock once attached)
        self.jobs, self.fjobs = queue.Queue(), queue.Queue()
        self.thread = self.fthread = None
        self._land_init(grant)

    def _initial_cache(self):
        self.read_once = np.zeros(self.pool.num_pages + 1, dtype=np.bool_)
        return Parked(self.read_once)

    def attach(self, core, make_group) -> None:
        """The stage's linker (``TierCore``): its relay, mover, group factory and forward fence; the pull worker."""
        self.core, self.relay, self.lead, self.mover = core, core.relay, core.relay.stage == 0, core.mover
        self.clock = core.clock
        # (the pull and fetch workers' groups: the hub's background slab, as the scheduler alone opens its own)
        self.make_group, self.fence = getattr(make_group, "background", make_group), core.fence
        if not self.chain and getattr(self.mover, "epoch", None) is not None:  # (the fetch thread's scratch, at boot)
            from .exportepoch import EpochReader

            self.reader = EpochReader(self.mover)
            self.reader.reserve(max(b.num_pages for b in self.mover.bufs))
        if self.grant:
            self.rank.tier_order = self.order
        if self.start_thread:
            self.thread = device_thread(self._run, self.device, f"atrium-ptier-{core.relay.stage}")
            self.thread.start()
            if self.grant:
                self._land_start_thread()

    def evictable(self) -> int:
        k = self.parked
        return k.n - k.nread + k.ndead + self.lands.nempty

    evicts = evictable  # (around_evict: this eviction goes through the tier; PTierChain: stage 0's decision)

    def held(self) -> int:
        return self.npending + self.parked.nread + self.lands.ngranted

    def own(self, src) -> bool:
        return src.kind == "gpu" and src.loc == self.loc

    # ---- safe points (scheduler thread) ----
    def round(self) -> None:
        """Stage 0 (``before_process``): what the service ordered since the last pass, in order, then at most
        ``per_pass`` pulls."""
        r = self.rank
        if r.degraded or not r.ready:  # (plain SGLang until the service answers: what it knew is gone)
            r.tier_in.clear()
            self.orders.clear()
            self.mids.clear()
            self.lost.clear()
            self.gmids.clear()
            self.want = self.ahead = 0
            if len(self.parked) or self.lands.nempty:
                self._do(("reset",))
            return
        if r.loc != self.loc:
            self._do(("loc", r.loc))
        q = r.tier_in
        while q:
            kind, val = q.popleft()
            if kind == "pull":
                if val.get("op") == "fetch":  # (a request waits for it)
                    self.orders.appendleft(val)
                else:
                    self.orders.append(val)
            elif kind == "landed":
                for mid in val:
                    s0, rg = self.mids.pop(int(mid), None), self.gmids.pop(int(mid), None)
                    if s0 is not None:
                        self._do(("land", s0))
                    elif rg is not None:
                        self._do(("park", rg))
            elif kind == "fetched":
                self._fetched(*val)
            elif kind != "drops":  # (ptierland.py)
                self._land_in(kind, val)
            elif int(val[0]) in self.pending:  # a failed pull's slots: its pages go back
                self.mids.pop(self.pending[int(val[0])].mid, None)
                self._do(("unpull", int(val[0])))
            elif self.grant and self._land_drops(val):  # (a failed pull's landing: empty again)
                pass
            else:  # the directory's drop (a sid not parked here is ignored)
                rg = self.parked.held_in(segments(val))
                if len(rg):
                    self._do(("free", rg, False))
                    self.stats["tier_drop_pages"] += int(rg[:, 1].sum())
        for _ in range(min(self.per_pass, len(self.orders))):
            self._take(self.orders.popleft())
        if self.grant:
            self._land_pass()
        if self.lost:
            r.exec_tier_lost(np.concatenate(self.lost))
            self.lost = []

    def _fetched(self, fid, rid, plan) -> None:
        """Stage 0: the PLAN of fetch ``fid`` came: its pages land, read by ``rid`` only, then the plan is READY; when
        the fetch is gone or its request no longer waits, they go back and the request computes."""
        s0 = self.mids.pop(int(fid), None)
        p = None if s0 is None else self.pending.get(s0)
        if p is not None and p.ok and self.rank.exec_waits(rid):
            self._do(("staged", s0, rid))
            self.rank.exec_fetched(rid, plan)
            return
        if p is not None:
            self._do(("unpull", s0))
        self.stats["tier_fetch_unused"] += 1
        self.rank.exec_fetched(rid, plan, ok=False)

    def apply(self) -> None:
        """Stages 1..n-1 (``before_process``, after the relay): stage 0's decisions of this pass."""
        while True:
            found, op = self.relay.take("", "T")
            if not found:
                return
            self._apply(op)

    def _do(self, op):
        self.relay.put("", "T", op)
        return self._apply(op)

    def _apply(self, op):
        kind = op[0]
        if kind == "free":  # (sid ranges: the directory's, ascending, or the LRU's, each from its end)
            return self._free(op[1], op[2])
        elif kind == "cut":  # stats only: stage 0 counted a new request, on the existing tier relay
            self.stats["tier_cut_reqs"] += 1
        elif kind == "land":
            p = self.pending.pop(op[1], None)
            if p is not None:
                self.npending -= p.n
                self.parked.land(p.s0, p.pages, self.clock())
        elif kind == "unpull":  # (every stage answered DONE: no read of it runs)
            p = self.pending.pop(op[1], None)
            if p is not None:
                self.npending -= p.n
                if self.holds:
                    self._move_holds(np.array([[p.s0, p.n]]))
                self.pool.free(p.pages)
        elif kind == "staged":  # (a fetch's pages: read by one request, which marks them; they go when it ends)
            _, s0, rid = op
            p = self.pending.pop(s0, None)
            if p is not None:
                self.npending -= p.n
                now, rg = self.clock(), np.array([[s0, p.n]], np.int64)
                self.parked.land(s0, p.pages, now)
                self.parked.mark(rg, now)
                self.unmark(rid)
                self.reads[rid] = self.staged[rid] = rg
        elif kind == "pull":
            _, s0, mv = op
            pages = self.pool.take(_n(mv))
            if pages is None:
                self.stats["pp_tier_alloc_failed"] += 1
                log.error("ATRIUM_SGL P stage %d: no pages for stage 0's pull %s: the stages diverged",
                          self.relay.stage, mv["id"])
                self.rank.exec_tier_done(int(mv["id"]), False, self.relay.nstages)
                return
            self._start(s0, mv, pages)
        elif kind == "loc":
            self.loc = op[1]
        elif kind != "reset":  # (a landing's: ptierland.py)
            self._land_apply(op)
        else:  # "reset": a degraded server drops what it parked (a page a load reads goes when the load ends)
            self._move_all_holds()
            self._gone(self.parked.free_all())
            self._land_apply(("give", self.lands.pick(self.lands.nempty)))

    def _take(self, mv) -> None:
        """Stage 0: a pull, if its pages leave ``floor`` free with what SGLang may not take back (parked pages from
        the LRU head make room, reported lost); else refused alone (tier_pulls_refused, and by why: _room when
        parked pages cannot make room, _alloc when SGLang's allocator has no such pages)."""
        mid, n = int(mv["id"]), _n(mv)
        k = self.floor + n - self.pool.free_pages()
        pages, room = None, k <= self.evictable()
        if room:
            if k > 0:
                rg = self.parked.lru(k)
                self._aged(self._do(("free", rg, True)))
                self._lose(rg)
                self.stats["tier_evict_pull_pages"] += int(rg[:, 1].sum())
            pages = self.pool.take(n)
        if pages is None:
            self.stats["tier_pulls_refused"] += 1
            self.stats["tier_pulls_refused_" + ("alloc" if room else "room")] += 1
            self.rank.exec_tier_done(mid, False, 1)
            return
        s0, self.next = self.next, self.next + n
        self.mids[mid] = s0
        self.relay.put("", "T", ("pull", s0, mv))
        self._start(s0, mv, pages)

    def _start(self, s0, mv, pages) -> None:
        fetch = mv.get("op") == "fetch"
        n, hold = len(pages), self.gens.take() if self.gens is not None and not fetch else None
        p = _Pull(s0, n, int(mv["id"]), mv, tier_page_ids(pages, self.fence), self.rank.boot, hold)
        if hold is not None:
            self.holds[s0] = (hold[0], n)
            bisect.insort(self.hold_keys, s0)
        self.pending[s0] = p
        self.npending += p.n
        if not fetch:
            self.stats["tier_pulls"] += 1
            self.jobs.put(p)
            return
        self.stats["tier_fetches"] += 1
        if self.fthread is None and self.start_thread:
            self.fthread = device_thread(self._frun, self.device, f"atrium-pfetch-{self.relay.stage}")
            self.fthread.start()
        self.fjobs.put(p)

    def _lose(self, rg) -> None:
        if len(rg):
            self.lost.append(expand(rg, desc=True))

    def _aged(self, spans) -> None:
        now = self.clock()
        self.stats["tier_evict_young_pages"] += sum(n for n, t in spans if now - t < YOUNG_S)
        self.stats["tier_evict_age_ms"] += int(sum(n * (now - t) for n, t in spans) * 1e3)

    def _free(self, rg, desc) -> list:
        if self.holds:
            self._move_holds(rg)
        pages, spans = self.parked.free(rg, desc)
        self._gone(pages)
        return spans

    def _gone(self, pages) -> None:
        """Count parked pages only when physically freed, including a doomed page's last unmark."""
        read = int(np.count_nonzero(self.read_once[pages]))
        self.stats["tier_gone_read_blocks"] += read
        self.stats["tier_gone_unread_blocks"] += len(pages) - read
        self.pool.free(pages)

    def _move_holds(self, rg) -> None:
        """Sid ranges ``rg`` go: the hold slot of each pull they touch moves on before any page is freed (a peer's read
        of that pull fails its check) and is free again; the pull's other pages stay parked, for this server's reads."""
        ks = self.hold_keys
        for a, n in rg.tolist():
            i = max(0, bisect.bisect_right(ks, a) - 1)
            while i < len(ks) and ks[i] < a + n:
                slot, m = self.holds[ks[i]]
                if ks[i] + m <= a:
                    i += 1
                    continue
                self.gens.invalidate(slot, "drop")
                self.gens.put(slot)
                del self.holds[ks[i]], ks[i]

    def evict(self, tokens: int) -> int:
        """SGLang evicts ``tokens``: parked pages from the LRU head go first (stage 0 picks and reports them lost, the
        other stages free what it picked). Returns the tokens freed."""
        if self.lead:
            k = min(-(-int(tokens) // self.ps), self.evictable())
            er = self._land_evict(k) if self.grant else None  # (empty landings first)
            rg = self.parked.lru(k - (0 if er is None else int(er[:, 1].sum())))
            self.relay.put("", "E", rg if er is None else (er, rg))
            self._lose(rg)
        else:
            found, rg = self.relay.take("", "E")
            if not found:
                self.stats["pp_missing_tier_evict"] += 1
                log.error("ATRIUM_SGL P stage %d: no stage-0 tier eviction for this one", self.relay.stage)
                return 0
            er, rg = rg if isinstance(rg, tuple) else (None, rg)
        e = 0 if er is None or not len(er) else self._land_evicted(er)
        self._aged(self._free(rg, True))
        n = int(rg[:, 1].sum())
        self.stats["tier_evict_need_pages"] += n
        return (n + e) * self.ps

    # ---- local reads (scheduler thread, but ``local``) ----
    def _own(self, plan, dev: int, n: int):
        """The sids of the plan's own-location pages in [dev, dev + n) (None: none)."""
        out = [s.src_pages[max(s.a, dev) - s.a: min(s.b, dev + n) - s.a] for s in plan.sources
               if self.own(s) and s.a < dev + n and s.b > dev]
        return np.concatenate(out) if out else None

    def cut(self, plan, lo: int, n: int) -> int:
        """Stage 0's lookup: ``covered``, then cut at the first own-location page not parked here."""
        m = c = covered(plan, lo, n)
        for s in plan.sources:
            if self.own(s) and s.a < lo + m and s.b > lo:
                x = max(s.a, lo)
                for a, k in segments(s.src_pages[x - s.a: min(s.b, lo + m) - s.a]).tolist():
                    g = self.parked.lead(a, k)
                    x += g
                    if g < k:
                        m = x - lo
                        break
        self.stats["tier_read_cut"] += c - m
        return m

    def mark(self, rid: str, plan, dev: int, n: int) -> None:
        """A lookup's own pages [dev, dev + n) are read: not evictable until its read ends (``unmark``)."""
        sids = self._own(plan, dev, n) if n else None
        rg = None if sids is None else segments(sids)
        if rg is not None:
            self.parked.mark(rg, self.clock())
        self.unmark(rid)
        if rg is not None:
            self.reads[rid] = rg

    def unmark(self, rid: str) -> None:
        st = self.staged.pop(rid, None) if self.staged else None
        if st is not None:  # (a fetch's pages: never parked for others; they go when the last read of them ends)
            self.parked.free(st)
        rg = self.reads.pop(rid, None)
        if rg is not None:
            self._gone(self.parked.unmark(rg, self.clock()))

    def resolve(self, rid: str, plan, dev: int, n: int):
        """``load``: the plan with its own-location pages as this stage's page ids (source kind "local"); None when one
        of them was not marked by ``rid``'s lookup (a plan stage 0 took that differs from the lookup's): computed."""
        sids = self._own(plan, dev, n)
        if sids is None:
            return plan
        marked = self.reads.get(rid)
        if marked is None or not inside(sids, marked):
            return None
        out = []
        for s in plan.sources:
            if self.own(s):
                if s.a >= dev + n or s.b <= dev:
                    continue
                s = sub_source(s, max(s.a, dev), min(s.b, dev + n))
                s = dataclasses.replace(s, kind="local", src_pages=self.parked.pages_of(s.src_pages))
            out.append(s)
        return dataclasses.replace(plan, sources=out)

    def local(self, reads) -> list:
        """Load thread: a batch's "local" reads, copied on this GPU (returns once they are), and the reads left."""
        own = [r for r in reads if r[1].kind == "local"]
        if not own:
            return reads
        runs = [merge_runs(dst, src.src_pages) for _, src, dst, *_ in own]
        d0, s0, n = (np.concatenate(x) for x in zip(*runs))
        rows = [(b.base + d0 * b.page_bytes, b.base + s0 * b.page_bytes, n * b.page_bytes) for b in self.bufs]
        (self._copy or self._gpu_copy)(*(np.concatenate(x) for x in zip(*rows)))
        self.lstats["tier_read_pages"] += int(n.sum())
        for _, src, *_ in own:  # sequential sources count shared pages read by two requests in this batch twice
            pages = src.src_pages
            again = int(np.count_nonzero(self.read_once[pages]))
            self.lstats["tier_read_first_blocks"] += len(pages) - again
            self.lstats["tier_read_again_blocks"] += again
            self.read_once[pages] = True
        return [r for r in reads if r[1].kind != "local"]

    def _gpu_copy(self, dsts, srcs, sizes) -> None:
        import torch

        if self._copier is None:
            from atrium.mover.copier import Copier
            from atrium.mover.streams import make_stream

            self._copier, self._stream = Copier(), make_stream(self.device, torch_mod=torch)
        with torch.cuda.device(self.device):
            self._copier.copy_ranges(dsts, srcs, sizes, self._stream.cuda_stream)
            ev = torch.cuda.Event()
            ev.record(self._stream)
        ev.synchronize()

    # ---- the pull worker ----
    def _run(self) -> None:
        while (p := self.jobs.get()) is not None:
            self.run_pull(p)

    def _frun(self) -> None:
        while (p := self.fjobs.get()) is not None:
            self.run_pull(p)

    def run_pull(self, p) -> None:
        try:
            if isinstance(p, list):
                self._gpulls(p)
            elif p.mv.get("op") == "fetch":
                self._fetch(p)
            else:
                self._pull(p)
        except Exception:
            log.exception("ATRIUM_SGL P stage %d: pull %s", self.relay.stage,
                          [x.mid for x in p] if isinstance(p, list) else p.mid)
        finally:
            for x in p if isinstance(p, list) else (p,):
                x.ended.set()

    def _pull(self, p: _Pull) -> None:
        """Every slice of the pull's host slots into its pages, one at a time, at most ``rate``, while no load batch of
        the stage is in flight; "at_once" (the service's ctx_tier_idle, which paces between pulls): back to back. Then
        this stage's DONE (none for a pull of this process before a degrade)."""
        p.pages = p.ids.get()
        mv, t0, nbytes, t1 = p.mv, time.perf_counter(), 0, None
        src = Source("host", int(mv["src"]), None, 0, p.n, P.unpack(mv["src_slots"]), epochs=mv.get("epochs"),
                     owner_boots=mv.get("boots"))
        ok, at_once = True, bool(mv.get("at_once"))
        for a in range(0, p.n, self.slice):
            if p.abandon if at_once else not self._turn(p):
                ok = False
                break
            g, b, t_post = self.make_group(), min(p.n, a + self.slice), time.monotonic()
            t1 = time.perf_counter() if t1 is None else t1
            try:
                nb = load_batch(self.mover, [(f"pull {p.mid}", sub_source(src, a, b), p.pages[a:b])], g, None)
                g.arm()
                ok = g.wait(self.timeout_s, 1e-3) == "done"
            except Exception:
                log.exception("ATRIUM_SGL P stage %d: pull %d slice [%d, %d)", self.relay.stage, p.mid, a, b)
                ok = False
            if not ok:
                p.kept = not self._quiet(g)
                break
            nbytes += nb
            if self.rate > 0 and not at_once:
                self.t_next = max(self.t_next, t_post) + nb / self.rate
        p.ok = ok
        t2 = time.perf_counter()
        self._pull_end(p, ok, nbytes, t0, t1 or t2, t2)
        if p.boot == self.rank.boot:
            self.rank.exec_tier_done(p.mid, ok, self.relay.nstages,
                                     np.arange(p.s0, p.s0 + p.n, dtype=np.int64) if self.lead else None, p.kept,
                                     *((p.pages, p.hold) if ok and p.hold is not None else ()))

    def _pull_end(self, p: _Pull, ok, nbytes, t0, t1, t2) -> None:
        w = self.wstats
        w["tier_pulls_done" if ok else "tier_pulls_failed"] += 1
        w["tier_pull_bytes"] += nbytes
        w["tier_pull_us"] += int((t2 - t0) * 1e6)
        wait, copy = int((t1 - p.t0) * 1e6), int((t2 - t1) * 1e6)
        w["tier_pull_wait_us"] += wait  # (taken here, or a landing's got here -> its first slice posted)
        w["tier_pull_wait_us_le_" + _le(WAIT_US, wait)] += 1
        w["tier_pull_copy_us"] += copy  # (its first slice posted -> this stage's DONE)
        w["tier_pull_copy_us_le_" + _le(COPY_US, copy)] += 1
        w["tier_kept_pages"] += p.n if p.kept else 0

    def order(self, mvs) -> None:
        """Pool thread (``grant``): the pulls of one ORDERS message into landings ("sids": [[first sid, count], ...]),
        one job for the pull worker at once; stage 0 notes each one's landing for its pass. Counted on stage 0:
        tier_landing_idle_ms (its landing granted -> the pull here)."""
        job, now = [], self.clock()
        for mv in mvs:
            rg = np.asarray(mv["sids"], np.int64).reshape(-1, 2)
            p = _Pull(int(rg[0, 0]), int(rg[:, 1].sum()), int(mv["id"]), mv, None, self.rank.boot)
            p.rg, self.inflight[p.mid] = rg, p
            job.append(p)
            s = next((s for s in self.lands.segs if s.granted and s.s0 <= p.s0 < s.s0 + s.n), None)
            if self.lead and s is not None:
                self._land_count(self.ostats, "tier_landing_idle_ms", now - s.t)
        self.jobs.put(job)
        if self.lead:
            self.rank.tier_in.append(("order", [(p.mid, p.rg) for p in job]))

    def _gpulls(self, job) -> None:
        """The pulls of one ORDERS message into landings: each only into pages this stage took and fenced (else not
        ok, counted tier_write_before_take), all posted at once, then each one's DONE. A failed one is counted by its
        why (tier_pull_failed_<why>: not_taken, abandoned, error, or its group's end state)."""
        reads, live = [], []
        for p in job:
            p.pages = None if p.abandon else self.lands.taken(p.rg, self.fenced_end)
            if p.pages is None:
                self.wstats["tier_write_before_take"] += 0 if p.abandon else 1
                self._gdone(p, False, 0, time.perf_counter(), "abandoned" if p.abandon else "not_taken")
                continue
            mv = p.mv
            reads.append((f"pull {p.mid}", Source("host", int(mv["src"]), None, 0, p.n, P.unpack(mv["src_slots"]),
                                                  epochs=mv.get("epochs"), owner_boots=mv.get("boots")), p.pages))
            live.append(p)
        if not live:
            return
        g, nb, why, t1 = None, 0, "error", time.perf_counter()
        try:
            g = self.make_group()
            nb = self._load_pulls(reads, g)
            g.arm()
            why = g.wait(self.timeout_s, 1e-3)
        except Exception:
            log.exception("ATRIUM_SGL P stage %d: pulls %s", self.relay.stage, [p.mid for p in live])
        kept = why != "done" and g is not None and not self._quiet(g)
        for p in live:
            p.kept = kept
            self._gdone(p, why == "done", nb if why == "done" and p is live[0] else 0, t1, why)

    def _load_pulls(self, reads, group):
        return load_batch(self.mover, reads, group, None)

    def _gdone(self, p: _Pull, ok, nbytes, t1, why) -> None:
        p.ok = ok
        self._pull_end(p, ok, nbytes, p.t0, t1, time.perf_counter())
        self.wstats["tier_pull_failed_" + why] += 0 if ok else 1
        self.inflight.pop(p.mid, None)
        if p.boot == self.rank.boot:
            self.rank.exec_tier_done(p.mid, ok, self.relay.nstages, expand(p.rg) if self.lead else None, p.kept)

    def _fetch(self, p: _Pull) -> None:
        """Each part's pages of this stage's member of the owner into the fetch's pages, at once (a request waits);
        then that member's word and hold slots, read back: a moved one, an unknown member or a failed read fails it.
        Then this stage's DONE."""
        p.pages = p.ids.get()
        t0, x, k, reads, grants, g, ok = time.perf_counter(), 0, self.relay.stage, [], [], None, False
        for part in p.mv["parts"]:
            m, n = part["members"][k], int(part["b"]) - int(part["a"])
            reads.append((f"fetch {p.mid}", Source("gpu", int(part["src"]), m["name"], x, x + n, P.unpack(m["pages"])),
                          p.pages[x:x + n]))
            grants.append((m["name"], dict(m["epoch"], read_a=x, read_b=x + n)))
            x += n
        try:
            if not p.abandon:
                g = self.make_group()
                load_batch(self.mover, reads, g, None)
                g.arm()
                ok = g.wait(self.timeout_s, 1e-3) == "done" and self.reader.validate(grants, self.timeout_s)
        except Exception:
            log.exception("ATRIUM_SGL P stage %d: fetch %d", self.relay.stage, p.mid)
            ok = False
        if not ok and g is not None:
            p.kept = not self._quiet(g)
        p.ok = ok
        f = self.fstats
        f["tier_fetches_done" if ok else "tier_fetches_failed"] += 1
        f["tier_fetch_pages"] += p.n if ok else 0
        f["tier_fetch_us"] += int((time.perf_counter() - t0) * 1e6)
        if p.boot == self.rank.boot:
            self.rank.exec_tier_done(p.mid, ok, self.relay.nstages,
                                     np.arange(p.s0, p.s0 + p.n, dtype=np.int64) if self.lead else None, p.kept)

    def _turn(self, p: _Pull) -> bool:
        """Before a slice: the stage's loads first, then the rate (False: the pull was given up). One sleep to the pace
        time; while a load batch of the stage still reads, a look every LOAD_LOOK_S (a group has no blocking wait)."""
        while not p.abandon:
            dt = self.t_next - time.monotonic()
            if dt <= 0 and all(b.group.quiet for b in list(self.core.counter.batches.values())):
                return True
            time.sleep(dt if dt > 0 else LOAD_LOOK_S)
        return False

    def _quiet(self, g) -> bool:
        """A failed slice: cancelled, and waited for until nothing of it can still write its pages."""
        try:
            g.cancel()
        except Exception:  # noqa: BLE001 - not quiet: kept
            return False
        t_end = time.monotonic() + self.timeout_s
        while not g.quiet and time.monotonic() < t_end:
            g.state()
            time.sleep(1e-3)
        return bool(g.quiet)

    # ---- reset / close ----
    def reset(self) -> None:
        """SGLang's cache flush (``LinkerCore.reset``): every parked page goes back and so does every pull whose reads
        ended, reported lost by stage 0 (those the service knew); a pull whose reads may still land is kept and the
        reset raises, as a kept load batch does. Landings (``grant``) go back too, but a kept pull's; stage 0 reports
        those of the pulls the service sent lost."""
        segs = self._land_freeze()  # (first: a pull ordered from now on finds no landing to write)
        gp = list(self.inflight.values())
        for p in [*self.pending.values(), *gp]:
            p.abandon = True
        t_end = time.monotonic() + self.timeout_s
        self._move_all_holds()
        ids, pages = self.parked.clear()
        lost, kept = [ids, *map(expand, self.gmids.values())], []
        gk = [p for p in gp if not p.ended.wait(max(0.0, t_end - time.monotonic())) or p.kept]
        self._land_reset(segs, [p.rg for p in gk])
        kept += [p.mid for p in gk]
        for s0, p in list(self.pending.items()):
            if not p.ended.wait(max(0.0, t_end - time.monotonic())) or p.kept:
                kept.append(p.mid)
                continue
            del self.pending[s0]
            self.npending -= p.n
            self.pool.free(p.pages)
            lost += [np.arange(s0, s0 + p.n)] if p.ok else []
        self._gone(pages)
        self.reads.clear()
        self.staged.clear()
        self.mids = {m: s0 for m, s0 in self.mids.items() if s0 in self.pending}
        lost = np.concatenate(lost)
        if self.lead and lost.size:
            self.rank.exec_tier_lost(lost)
        if kept:
            raise RuntimeError(f"tier reset: the reads of pulls {kept} may still land; their pages are kept")

    def _move_all_holds(self) -> None:
        for slot, _ in self.holds.values():
            self.gens.invalidate(slot, "drop")
            self.gens.put(slot)
        self.holds.clear()
        self.hold_keys.clear()

    def close(self) -> None:
        for q, t in ((self.jobs, self.thread), (self.fjobs, self.fthread), (self.fence_q, self.ethread)):
            if t is not None:
                q.put(None)
                t.join(timeout=5)
        self.thread = self.fthread = self.ethread = None

    def counters(self) -> dict:
        d = dict.fromkeys(STAT_KEYS, 0)
        d.update(self.stats)
        d.update(self.wstats)
        d.update(self.lstats)
        d.update(self.fstats)
        d.update(self.ostats)
        d.update(tier_parked=len(self.parked), tier_pending=self.npending, tier_reading=self.parked.nread)
        if self.grant:
            d = {**dict.fromkeys(GRANT_KEYS, 0), **d}
            d.update(tier_landing_empty=self.lands.nempty, tier_landing_granted=self.lands.ngranted)
        d["tier_pull_mbs"] = d["tier_pull_bytes"] // max(1, d["tier_pull_us"])
        return d


def make_tier(rank, pool, mover) -> PTier:
    """A stage's tier from its settings (``ATRIUM_SGL_P_TIER_*``) over SGLang's allocator (``pool``) and the mover."""
    r = PrefillSettings.read
    cls, extra = PTier, {}
    if r("tier_chain"):
        from .ptierchain import PTierChain

        cls = PTierChain
        extra["common_pages"] = getattr(rank, "tier_common_pages", pool.num_pages)
        extra["stage_pages"] = getattr(rank, "tier_stage_pages", (pool.num_pages,))
        extra["words"] = None if rank.tier_export is None else rank.tier_export.pages  # (ATRIUM_SGL_P_TIER_SID_WORDS)
    return cls(rank, pool, page_bytes=mover.page_bytes, floor=r("tier_floor"), per_pass=r("tier_per_pass"),
                 slice_mib=r("tier_slice_mib"), gbs=r("tier_gbs"), bufs=mover.bufs, device=mover.device,
                 timeout_s=r("load_deadline_s") + 30.0,
                 gens=None if rank.tier_export is None else rank.tier_export.holds, grant=r("tier_grant"), **extra)


def _n(mv) -> int:
    """The pages a pull or a fetch takes."""
    return int(mv["n"]) if mv.get("op") == "fetch" else len(P.unpack(mv["src_slots"]))
