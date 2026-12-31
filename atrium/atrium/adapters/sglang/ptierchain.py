# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The chain tier's pulls into this server's own pages (ATRIUM_SGL_P_TIER_CHAIN).

A pull (ORDERS move op "pull", "chain": True, "value": the victim's priority) reaches stage 0 alone. At its next pass
stage 0 takes the pull's pages: its free pages first (``pool.take``: no launch), then its cheapest parked pages ranked
at or below "value" (their holds and generations invalidated first, reported lost, as SGLang's evictions do); fewer
such pages: the pull is refused. It relays the choice, ("pull", s0, mv, displaced ranges, free count): every stage
takes the same parked ranges and as many free pages, in the same pass. Each stage's fence thread waits until its free
pages' ids reached the host after the forwards launched before the take, then hands the pull to its pull worker:
nothing waits on the scheduler thread, and no credit or window bounds a copy. Each stage answers its own DONE; the
service's "tier_landed" parks the pages at the pull's value on every stage, a failed pull's pages go back ("unpull").
All PP stages use min(N) native pages; larger physical pools keep their excess unused at boot.
"""

import math
import queue
import time

import numpy as np

from atrium.service import protocol as P

from .ptier import PTier, log
from .ptierchainread import ChainCore, ChainReads
from .rankstate import Source
from .tierpriority import RankedParked

REPARKED_VALUE = (2,)  # (a reparked tier hit, until the service publishes its rank: above every published rank)
POLL_S = 1e-3  # the pull worker's look at its posted jobs (the poll period of the former blocking wait)
IDLE_S = 0.01  # its look at the read side's error cleanup while nothing is posted
_NONE2 = np.zeros((0, 2), np.int64)
#: (stats) stage 0's evictions by the allocator's free pages before them: tier_evict_free_before_le_<2^k>, then _le_inf
FREE_BEFORE = tuple(f"tier_evict_free_before_le_{1 << k}" for k in range(18)) + ("tier_evict_free_before_le_inf",)


class _ChainPull:
    """One chain pull on this stage, from the pass that took its pages until it lands or goes back: ``taken``, the
    parked pages it displaced; ``ids``, its free pages (fenced by the fence thread); ``pages``, both once fenced."""
    __slots__ = ("s0", "n", "mid", "mv", "value", "taken", "ids", "npages", "pages", "boot", "abandon", "ok", "kept",
                 "hold", "t0", "short")

    def __init__(self, s0, n, mv, taken, ids, npages, boot, short):
        self.s0, self.n, self.mid, self.mv, self.value = s0, n, int(mv["id"]), mv, mv.get("value", ())
        self.taken, self.ids, self.npages, self.boot, self.short = taken, ids, npages, boot, short
        self.pages, self.hold = None, None
        self.abandon = self.ok = self.kept = False
        self.t0 = time.perf_counter()


class _Posted:
    """One job's reads, posted together: its NIC group and its local copy (``tierhost.LocalCopy``; the HostCopies
    itself when an enqueue raised; None). ``why``: set once it failed; it then ends when quiet, else kept at ``end``."""
    __slots__ = ("live", "group", "end", "local", "nbytes", "t1", "why", "cancelled")

    def __init__(self, live, group, end):
        self.live, self.group, self.end, self.local, self.nbytes = live, group, end, None, 0
        self.t1, self.why, self.cancelled = time.perf_counter(), None, False


class PTierChain(ChainReads, PTier):
    chain, core_type = True, ChainCore

    def __init__(self, *args, common_pages=None, stage_pages=None, words=None, **kw):
        kw.update(grant=False, floor=0)
        super().__init__(*args, **kw)
        self.mapped, self.pending_labels, self.hold_live = {}, {}, {}
        self.batch = []  # (the pulls this pass took, handed to the fence thread at its end)
        self.last_mid = self.told_mid = -1  # (stage 0: the last pull it took; the last it told its FREE)
        self.posted, self.host_copies = [], None  # (pull worker only)
        # ATRIUM_SGL_P_TIER_SID_WORDS: the exported page words (exportepoch.PageWords). A parked page's word is its
        # SID + 1 from its landing or repark until any take removes it (0 from then), so a reader checks the pages it
        # read against the SIDs of its own plan; with READY "tier_sid_words" no take moves a landing's hold slot
        self.sid_words = words
        if words is None:
            self.page_gen = np.zeros(self.pool.num_pages + 1, np.uint64)
        else:  # (this stage's own reads check the same words; SIDs continue the process's: a rebuild reuses none)
            self.page_gen = words.memory[:self.pool.num_pages + 1]
            self.next = max(self.next, words.sid)
        from .chainnotify import generation_store
        self._generation_store = generation_store()
        n = self.pool.num_pages
        self.common_pages = n if common_pages is None else int(common_pages)
        unused = n - self.common_pages
        if unused < 0:
            raise ValueError("the common PP page count must not exceed the native page pool")
        self.unused = self.pool.take(unused) if unused else None
        if unused and self.unused is None:
            raise RuntimeError("common PP capacity must be reserved before native allocations")
        self.rank.tier_common_pages = self.common_pages
        self.stats.update(tier_common_pages=self.common_pages, tier_unused_pages=unused, tier_physical_pages=n,
                          tier_native_reclaim_pages=0, tier_evict_ns=0, tier_evict_rest_ns=0, tier_evict_calls=0,
                          tier_evict_ask_pages=0, tier_evict_free_before_pages=0,
                          tier_chain_free_pages=0, tier_chain_displaced_pages=0,
                          tier_pulls_refused_value=0, pp_tier_alloc_failed=0, pp_tier_pull_diverged=0,
                          tier_reparked_reqs=0, tier_reparked_pages=0)
        log.info("ATRIUM_SGL P chain tier N=%d all_N=%s min_N=%d unused=%d", n, tuple(stage_pages or (n,)),
                 self.common_pages, unused)

    def _initial_cache(self):
        self.read_once = None
        return RankedParked()

    def attach(self, core, make_group):
        super().attach(core, make_group)
        if self.lead:
            self.rank.tier_taken = self.last_mid
        if self.start_thread:
            self._land_start_thread()  # (the fence thread: each pass's pulls once their free pages are fenced)

    def evictable(self):
        return self.parked.n

    def evicts(self):
        # (around_evict) stage 0 decides; a follower takes the tier path exactly when stage 0's verdict is queued
        return self.parked.n if self.lead else ("", "E") in self.relay.inq

    def held(self):
        return self.npending + self.pool.num_pages - self.common_pages

    def evict(self, tokens):
        """SGLang evicts ``tokens``: the cheapest parked pages go (metadata only; stage 0 picks, reports them lost and
        relays them with its count)."""
        if self.lead:
            ask, free, st = math.ceil(tokens / self.ps), self.pool.free_pages(), self.stats
            st["tier_evict_ask_pages"] += ask  # (what SGLang asked for, and its allocator's free pages before)
            st["tier_evict_free_before_pages"] += free
            st[FREE_BEFORE[min((max(free, 1) - 1).bit_length(), len(FREE_BEFORE) - 1)]] += 1
            rg, pages, owners = self.parked.reclaim(min(ask, self.parked.n))
            self._lose(rg)
        else:
            found, e = self.relay.take("", "E")
            if not found:
                self.stats["pp_missing_tier_evict"] += 1
                return 0
            rg, n = e
            pages, _, owners = self.parked.take_lowest(rg)
        self._released(pages, (), owners)
        self._gone(pages)
        self.stats["tier_native_reclaim_pages"] += len(pages)
        if self.lead:
            n = len(pages)
            self.relay.put("", "E", (rg, n))
        elif len(pages) != n:
            self.stats["pp_tier_evict_diverged"] += 1
        return n * self.ps

    def lead_take(self, n):
        """Stage 0's lead claim (leadclaim.py): the n pages an eviction of n pages would take now (``parked.reclaim``:
        the cheapest parked pages, a repark's included), taken as an eviction takes them (generations, then holds,
        invalidated) but not freed: they are the request's hit pages. ([[SID, count, owner], ...] or None when fewer
        than n are parked, their pages; a row's owner is its landing's key, None for a run without one)."""
        if self.parked.n < n:
            return None, None
        each = []
        rg, pages, owners = self.parked.reclaim(n, each)
        self._released(pages, (), owners)
        return [[a, k, o] for (a, k), o in zip(rg.tolist(), each)], pages

    def lead_apply(self, rows):
        """Every later stage, at its claim of the request: stage 0's lead ``rows`` taken here, as stage 0 took them.
        (their pages in row order, whether this stage held fewer: the stages diverged)."""
        rg = np.asarray([r[:2] for r in rows], np.int64).reshape(-1, 2)
        pages, _, owners = self.parked.take_lowest(rg)
        self._released(pages, (), owners)
        return pages, len(pages) != int(rg[:, 1].sum())

    def _retire(self, rg):
        owners = self.parked.owners_in(rg)
        pages, spans = self.parked.free(rg)
        self._released(pages, spans, owners)
        return pages

    def _released(self, pages, spans, owners):
        # Invalidation precedes every reuse of these pages (SGLang's, or a pull's copy): their generations first, then
        # the hold of each landing they belong to. The scheduler is the sole writer.
        if self.sid_words is not None:  # (SID words: these pages' go to 0; the landing's other pages keep theirs)
            self.sid_words.store(pages, 0)
            if self.rank.tier_sid_words:  # (no reader checks a hold slot: none moves, none is relabelled)
                for first, n in owners.items():
                    self.hold_live[first] -= n
                    if not self.hold_live[first]:
                        self.gens.put(self.holds.pop(first)[0])
                        del self.hold_live[first]
                return
        else:
            self._generation_store(self.page_gen.ctypes.data, pages.ctypes.data, len(pages))
        for first, n in owners.items():
            slot, _ = self.holds[first]
            gen = self.gens.invalidate(slot, "drop")
            self.hold_live[first] -= n
            if self.hold_live[first]:
                # The label slot stays for the residual pages, with its already-invalidated generation.
                self.pending_labels[first] = (slot, gen)
            else:
                self.gens.put(slot)
                del self.holds[first]
                del self.hold_live[first]
                self.pending_labels.pop(first, None)

    def repark(self, key, rows, pages, rid):
        """Every stage, at the prefill end of request ``rid`` (``NativeTierCore.repark``): the pages its pick adopted
        from this tier, (position, SID, count) ``rows`` in order, are parked again under their SIDs (metadata only), as
        one landing ``key`` with a hold slot of its own, at REPARKED_VALUE until the service publishes their rank. Its
        TIER_REPARKED names them; the decode rank lands that prefix from them, as from any tier copy."""
        hold = self.gens.take() if self.gens is not None else None
        now, off = self.clock(), 0
        for _, sid, k in rows:
            self.parked.land(sid, pages[off:off + k], now, REPARKED_VALUE, owner=None if hold is None else key)
            off += k
        if self.sid_words is not None:  # (their SIDs' words again, before any reader is advised them: same bytes)
            self.sid_words.put(pages[:off], np.concatenate([np.arange(sid + 1, sid + k + 1) for _, sid, k in rows]))
        if hold is not None:
            self.holds[key] = (hold[0], off)
            self.hold_live[key] = off
        self.stats["tier_reparked_reqs"] += 1
        self.stats["tier_reparked_pages"] += off
        self.rank.exec_tier_reparked(rid, key, rows, pages, hold, self.relay.nstages)

    def _gone(self, pages):
        self.pool.free(pages)

    def _lose(self, rg):
        if len(rg):
            self.lost.append(rg)

    def _free(self, rg, desc):
        self._gone(self._retire(rg))
        return []

    # ---- stage 0's pass ----
    def round(self):
        """Stage 0 (``before_process``): what the service said since the last pass, in order: pulls (their pages
        taken now), landings, drops and published values."""
        r = self.rank
        if r.degraded or not r.ready:
            r.tier_in.clear()
            self.mids.clear()
            self.lost.clear()
            if len(self.parked):
                self._do(("reset",))
            return
        if r.loc != self.loc:
            self._do(("loc", r.loc))
        while r.tier_in:
            kind, val = r.tier_in.popleft()
            if kind == "pull":
                self._take(val)
            elif kind == "landed":
                s0s = [s0 for mid in val if (s0 := self.mids.pop(int(mid), None)) is not None]
                if s0s:
                    self._do(("land", s0s))
            elif kind == "dropped":
                slots, ranges = val
                p = self.pending.get(int(slots[0]))
                if p is not None:  # (a failed pull's slots: its pages go back on every stage)
                    self.mids.pop(p.mid, None)
                    self._do(("unpull", p.s0))
                    continue
                rg = self.parked.held_in(ranges)
                if len(rg):
                    self._do(("free", rg, False))
                    self.stats["tier_drop_pages"] += int(rg[:, 1].sum())
            elif kind == "published":
                self._do(("chain_publish", val))
        if self.lost or self.last_mid != self.told_mid:  # (the losses reach the service before a FREE counts them)
            lost, self.lost, self.told_mid = self.lost, [], self.last_mid
            r.exec_tier_lost_ranges(lost, self.last_mid)
        self._pass_end()

    def _take(self, mv):
        """Stage 0: a pull's pages, its free pages first, then its cheapest parked pages ranked at or below the
        pull's value (reported lost); else refused alone (tier_pulls_refused_value)."""
        mid, n = int(mv["id"]), len(P.unpack(mv["src_slots"]))
        self.last_mid = mid
        f = min(n, self.pool.free_pages())
        drg = _NONE2
        if f < n:
            drg = self.parked.cheapest(n - f)
            if "value" in mv and len(drg):
                drg = self.parked.at_most(drg, mv["value"])
            if int(drg[:, 1].sum()) < n - f:
                self.stats["tier_pulls_refused"] += 1
                self.stats["tier_pulls_refused_value"] += 1
                self.rank.exec_tier_done(mid, False, 1, refused="value")
                return
        s0, self.next = self.next, self.next + n
        if self.sid_words is not None:
            self.sid_words.sid = self.next
        self.mids[mid] = s0
        self._lose(drg)
        self._do(("pull", s0, mv, drg, f))

    def apply(self):
        """Stages 1..n-1 (``before_process``, after the relay): every decision stage 0 made in this pass."""
        while True:
            found, op = self.relay.take("", "T")
            if not found:
                break
            self._apply(op)
        self._pass_end()

    def _pass_end(self):
        if self.batch:
            batch, self.batch = self.batch, []
            self.fence_q.put(batch)
        if self.pending_labels:
            self.rank.exec_tier_labels([dict(first=first, hold=list(label))
                                        for first, label in self.pending_labels.items()])
            self.pending_labels.clear()

    def _apply(self, op):
        kind = op[0]
        if kind == "pull":
            return self._start_pull(*op[1:])
        if kind == "land":
            for s0 in op[1]:
                self._land(s0)
            return
        if kind == "unpull":
            p = self.pending.pop(op[1], None)
            if p is not None:
                self.npending -= p.npages
                self._return(p)
            return
        if kind == "chain_publish":
            if op[1]:
                self.parked.publish(*op[1])
            return
        if kind == "reset":
            return self.reset(lose=False)
        return super()._apply(op)

    def _start_pull(self, s0, mv, drg, f):
        """Every stage: the parked ranges ``drg`` stage 0 chose and ``f`` free pages become pull ``s0``'s pages.
        Fewer here (the stages diverged): the pull fails on this stage, its pages kept for its unpull."""
        n = len(P.unpack(mv["src_slots"]))
        taken = np.empty(0, np.int64)
        if len(drg):
            taken, spans, owners = self.parked.take_lowest(drg)
            self._released(taken, spans, owners)
        fresh = self.pool.take(f) if f else None
        short = len(taken) != n - f or f > 0 and fresh is None
        if short:
            self.stats["pp_tier_pull_diverged" if len(taken) != n - f else "pp_tier_alloc_failed"] += 1
            log.error("ATRIUM_SGL P stage %d: pull %s took %d of %d parked and %s of %d free pages: the stages "
                      "diverged", self.relay.stage, mv["id"], len(taken), n - f, "none" if fresh is None else f, f)
        ids = None if fresh is None else self.ring.ids(fresh, self.fence, s0 + n, self.stats)
        p = _ChainPull(s0, n, mv, taken, ids, len(taken) + (0 if fresh is None else f), self.rank.boot, short)
        self.pending[s0] = p
        self.npending += p.npages
        self.batch.append(p)
        self.stats["tier_pulls"] += 1
        self.stats["tier_chain_free_pages"] += 0 if fresh is None else f
        self.stats["tier_chain_displaced_pages"] += len(taken)

    def _land(self, s0):
        """Every stage: pull ``s0`` landed on every stage; its pages are parked at its value, under its hold."""
        p = self.pending.pop(s0, None)
        if p is None:
            return
        self.npending -= p.npages
        if not p.ok or p.pages is None:
            self.stats["pp_tier_land_diverged"] += 1
            self._return(p)
            return
        self.holds[s0] = (p.hold[0], p.n)
        self.hold_live[s0] = p.n
        self.parked.land(s0, p.pages, self.clock(), p.value, owner=s0)

    def _return(self, p):
        """Pull ``p``'s pages back to SGLang (its free pages by their host ids once fenced, else by SGLang's own) and its
        hold slot back (never published)."""
        if p.hold is not None:
            self.gens.put(p.hold[0])
            p.hold = None
        if self.sid_words is not None and p.pages is not None:  # (a DONE may have given them their SIDs' words)
            self.sid_words.store(p.pages, 0)
        if len(p.taken):
            self.pool.free(p.taken)
        if p.ids is not None:
            pg = p.ids.dev if p.ids.host is None else p.ids.host
            if isinstance(pg, np.ndarray):
                self.pool.free(pg)
            else:
                self.pool.band.free_page_ids(pg)

    # ---- the fence thread ----
    def _fenced(self, job):
        """A pass's pulls: each one's free pages on the host after the forwards launched before the take, then the
        whole job to the pull worker. A fence that raised fails its pull (not_fenced)."""
        for p in job:
            fresh = np.empty(0, np.int64)
            if p.ids is not None:
                try:
                    p.ids.wait()  # (a short pull's too: the id ring reuses its start only once its last take is fenced)
                    fresh = p.ids.host
                except Exception:  # noqa: BLE001 - its pages stay unwritten; its DONE fails it
                    log.exception("ATRIUM_SGL P stage %d: fence of pull %d", self.relay.stage, p.mid)
                    continue
            if not p.short:
                p.pages = np.concatenate([p.taken, fresh]) if len(p.taken) else np.asarray(fresh, np.int64)
        self.jobs.put(job)

    # ---- the pull worker ----
    def run_pull(self, job):
        try:
            self._gpulls(job)
        except Exception:
            log.exception("ATRIUM_SGL P stage %d: pull %s", self.relay.stage, [p.mid for p in job])

    def _gpulls(self, job):
        """Post one job's reads at once, its local host copies and its NIC reads together, then reap every posted
        job that ended. No wait per job and no pace; the scheduler neither waits nor participates."""
        reads, live = [], []
        for p in job:
            if p.abandon or p.pages is None:
                self._gdone(p, False, 0, time.perf_counter(),
                            "abandoned" if p.abandon else "diverged" if p.short else "not_fenced")
                continue
            mv, src = p.mv, int(p.mv["src"])
            g = self.rank.locs.get(src)  # (a GPU location: a victim at its decode GPU, one_pool_lru's writer unit)
            reads.append((f"pull {p.mid}", Source("host" if g is None else "gpu", src, None if g is None else g["name"],
                                                  0, p.n, P.unpack(mv["src_slots"]), epochs=mv.get("epochs"),
                                                  owner_boots=mv.get("boots")), p.pages))
            live.append(p)
        if live:
            e = _Posted(live, self.make_group(), time.monotonic() + self.timeout_s)
            phase = "load"
            try:
                e.nbytes = self._load_pulls(reads, e.group, e)
                phase = "arm"
                e.group.arm()
            except Exception as error:
                self.wstats["tier_pull_errors"] += 1
                if e.local is None and self.host_copies is not None and self.host_copies.uncertain:
                    e.local = self.host_copies  # (an enqueue that raised: quiet once its whole stream is)
                self._fail(e, self._pull_exception(phase, error, live))
            self.posted.append(e)
        self._reap()

    def _reap(self):
        """Every posted job that ended: its pulls' DONEs, kept when its reads may still write their pages. A failed job
        is cancelled and waits, unblocking, up to ``timeout_s`` for its reads to go quiet."""
        now = time.monotonic()
        for e in tuple(self.posted):
            if e.why is None:
                try:
                    st = e.group.state()
                    if st == "done" and e.local is not None and not e.local.ended():
                        st = "pending"
                except Exception as error:
                    self.wstats["tier_pull_errors"] += 1
                    st = self._pull_exception("wait", error, e.live)
                if st == "pending" and now < e.end:
                    continue
                if st == "done":
                    quiet = e.group.quiet
                    self._end(e, quiet, "done" if quiet else "not_quiet", not quiet)
                    continue
                self._fail(e, st)
            if e.cancelled and e.group.quiet and (e.local is None or e.local.quiet()):
                self._end(e, False, e.why, False)
            elif not e.cancelled or time.monotonic() >= e.end:
                self._end(e, False, e.why, True)
            else:
                e.group.state()

    def _fail(self, e, why):
        e.why, e.end = why, time.monotonic() + self.timeout_s
        try:
            e.group.cancel()
            e.cancelled = True
        except Exception:  # an unproved cancellation keeps the pages
            pass

    def _end(self, e, ok, why, kept):
        self.posted.remove(e)
        for p in e.live:
            p.kept = kept
            self._gdone(p, ok, e.nbytes if ok and p is e.live[0] else 0, e.t1, why)

    def _gdone(self, p, ok, nbytes, t1, why):
        """This stage's DONE of pull ``p``: landed here, with its pages and a hold slot taken for them (none free:
        ownerless, not ok); stage 0's carries the pull's SIDs."""
        if ok and not p.abandon:
            p.hold = self.gens.take() if self.gens is not None else None
            if p.hold is None:
                self.stats["tier_landing_ownerless"] += 1
                ok, why = False, "ownerless"
        p.ok = ok and not p.abandon
        if p.ok and self.sid_words is not None:  # (before its DONE: no reader is advised a page before its SID's word)
            self.sid_words.put(p.pages, np.arange(p.s0 + 1, p.s0 + p.n + 1))
        self._pull_end(p, p.ok, nbytes, p.t0, t1, time.perf_counter())
        if not p.ok:
            self.wstats["tier_pull_failed_" + ("abandoned" if why == "done" else why)] += 1
        if p.boot == self.rank.boot:
            self.rank.exec_tier_done(p.mid, p.ok, self.relay.nstages,
                                     np.arange(p.s0, p.s0 + p.n, dtype=np.int64) if self.lead else None, p.kept,
                                     *((p.pages, p.hold) if p.ok else ()))

    def _pull_exception(self, phase, error, live):
        """Failure-only diagnostics, without importing modules on the pull worker."""
        why = phase + "_" + type(error).__name__
        self.wstats["tier_pull_errors_" + why] += 1
        seen = self.__dict__.setdefault("_pull_error_log", {})
        now = time.monotonic()
        if now - seen.get(why, -math.inf) >= 60:
            seen[why] = now
            log.warning("ATRIUM_SGL P stage %d: chain pull reason=%s moves=%s error=%r",
                        self.relay.stage, why, [p.mid for p in live], error)
        return why

    def _run(self):
        while True:
            try:
                job = self.jobs.get(timeout=POLL_S if self.posted else IDLE_S)
            except queue.Empty:
                job = ()
            if job is None:
                return
            if self.host_copies is None:  # (from the first turn: READY's arenas are mapped before any pull)
                from .tierhost import HostCopies

                self.host_copies = HostCopies(self)
            self.host_copies.premap()
            self.run_pull(job)
            self._reap_kept()

    def _reap_kept(self):
        """Background only: the read side's error cleanup (NativeTierCore replaces it: its reads are native)."""
        self.core.reap_peers()

    def _load_pulls(self, reads, group, posted):
        """The local host copies enqueued on their stream (``posted.local``), then the NIC reads posted meanwhile."""
        from .tierhost import HostCopies

        if self.host_copies is None:
            self.host_copies = HostCopies(self)
        rest, nbytes, posted.local = self.host_copies.copy(reads)
        return nbytes + (super()._load_pulls(rest, group) if rest else 0)

    # ---- reset / close ----
    def reset(self, lose=True):
        """SGLang's cache flush, or a degraded server (relayed, ``lose`` off): every parked page goes back (stage 0
        reports them lost); a pending pull is abandoned and goes back with its unpull."""
        for p in self.pending.values():
            p.abandon = True
        rg = self.parked.cheapest(self.parked.n)
        if self.lead and lose:
            self._lose(rg)
        self._free(rg, False)
        self.reads.clear()
        self.mapped.clear()

    def _move_all_holds(self):
        super()._move_all_holds()
        self.hold_live.clear()

    def close(self):
        thread = self.thread
        super().close()
        if (thread is None or not thread.is_alive()) and self.host_copies is not None:
            self.host_copies.close()
