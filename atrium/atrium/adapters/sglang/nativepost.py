# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The native poster's glue (``ATRIUM_SGL_P_NATIVE_POST=1``; the poster is ``_notify.c``'s ap_*). At a load batch's
start (``LinkerCore.start``, scheduler thread, before its forward is launched) its group is opened natively (its
deadline runs from there), two readiness words are written on the GPU (``cuStreamWriteValue32``: one behind the
batch's page-id copies on the scheduler's stream, one behind the forwards already launched on the forward stream, the
fence) and its reads go to the poster thread in one call. From then on nothing the forward waits for needs a thread of
this process: the poster waits for the words, posts the reads through NIXL's C API on the agents the Python binding
made, seals each layer and closes the group; the notify thread raises the layers' flags. The scheduler enqueues the
forward's GPU waits at once (``LayerCounter``: no ``_posted``), and the load thread only collects the batch's
statistics (``Poster.end``).

There is no per-batch Python posting: the prefill stage refuses the switch at startup (``prefill.PrefillAgent``) when
anything its loads would need is not done here (the Python poller, owner boots, no poster). A batch
whose start fails (a refused submit, a stream write that failed) is cancelled: its requests fail and are computed.
The startup ABI probe (``notify_abi``) posts one loopback READ through the poster in a fresh interpreter first."""

import collections
import ctypes
import os
import time

import numpy as np

from . import loads
from .notify import QUIET, agent_ptr, libnixl_path, native_lib
from .pageids import IdRing
from .peerhandles import keep_sources
from .ppfwd import AtPick
from .schedpost import DeferredLogger, register_scheduler
from .settings import PrefillSettings

log = DeferredLogger("atrium.sglang.p")
_VP = ctypes.c_void_p
_TYPED, _PROBED = [], []
#: ap_wait's codes
WHY = {-2: "out of memory", -3: "a list or a request failed", -4: "a post failed",
       -5: "its group ended first (cancelled, or its deadline passed)", -6: "a page id below 0",
       -7: "the NIC agents are isolated"}


def lib():
    """``native_lib`` with the poster's calls typed, or None."""
    L = native_lib()
    if L is not None and not _TYPED:
        i, i64 = ctypes.c_int, ctypes.c_int64
        L.ap_capi.argtypes, L.ap_capi.restype = [ctypes.c_char_p], i
        L.ap_boot.argtypes, L.ap_boot.restype = [i, i], i
        L.ap_set_capi.argtypes = [_VP]
        L.ap_set_poll_us.argtypes = [i64]
        L.ap_isolate.argtypes = [i]
        L.ap_stats.argtypes = [_VP]
        L.ap_submit.argtypes = [_VP, i, _VP, _VP, i, _VP, i, _VP, _VP, _VP, i64, i64, i, _VP, _VP, i, _VP, i64, _VP,
                                _VP, _VP]
        L.ap_submit.restype = _VP
        L.ap_grant.argtypes, L.ap_grant.restype = [_VP, i, i, _VP, _VP, _VP], i
        L.ap_check_segment_bytes.argtypes, L.ap_check_segment_bytes.restype = [i, i], ctypes.c_size_t
        L.ap_check_pool.argtypes, L.ap_check_pool.restype = [_VP, _VP, i, i, i, i, _VP], _VP
        L.ap_check_pool_free.argtypes, L.ap_check_pool_free.restype = [_VP], i
        L.ap_check_pool_kept.argtypes, L.ap_check_pool_kept.restype = [_VP], i
        L.ap_check_stats.argtypes = [_VP, _VP]
        L.ap_submit_checks.argtypes, L.ap_submit_checks.restype = L.ap_submit.argtypes + [_VP], _VP
        L.ap_grant_checks.argtypes, L.ap_grant_checks.restype = L.ap_grant.argtypes + [_VP], i
        L.ap_set_grant_wait_us.argtypes = [i64]
        L.ap_wait.argtypes, L.ap_wait.restype = [_VP, _VP, i64], i
        L.an_stream_write.argtypes = [_VP, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint]
        L.an_stream_write.restype = i
        _TYPED.append(True)
    return L


def capi_path() -> str:
    """NIXL's C API next to the libnixl the process loaded ('' when none is)."""
    p = libnixl_path()
    return os.path.join(os.path.dirname(p), "libnixl_capi.so") if p else ""


def stats(L) -> dict:
    a = np.zeros(5, np.uint64)
    L.ap_stats(a.ctypes.data)
    return dict(zip(("batches", "xfers", "release_errors", "released", "given_up"), a.tolist()))


def isolate() -> None:
    """An agent of the process is inside a connect that never returned (``SglMover._nic_stuck``): the poster posts
    nothing from now on."""
    if _TYPED:
        native_lib().ap_isolate(1)


class Words:
    """Readiness word pairs (copy, fence) of one stage, each with its own generation, in a slab of their own (pinned
    and device-mapped with ``pinned``) allocated at boot and zeroed then: never a group's flag words, which only grow
    (an older wait may still be queued on them). A word may still get a late GPU write of an earlier batch (one given up
    before its words came): it is only ever a readiness word, written on one stream, and the poster waits for its
    batch's generation exactly, which such a write never holds. ``pairs`` bound the batches between their start and
    their end on the load thread; a batch past them is refused (its requests compute)."""

    def __init__(self, pairs: int, pinned: bool):
        from .notify import _Words

        self.slab = _Words(2 * pairs, pinned)
        self.free = collections.deque((2 * k, 0) for k in range(pairs))

    def take(self) -> tuple:
        """Scheduler thread: (first word, generation) of a free pair, with its next generation."""
        try:
            w, gen = self.free.pop()
        except IndexError:
            raise RuntimeError(f"all {self.slab.n // 2} readiness word pairs are in use") from None
        return w, gen % 0xFFFFFFFF + 1

    def give(self, pair) -> None:
        """Load thread: the poster is done with the pair."""
        self.free.append(pair)


def fence_word(hub, mailbox, fence, slab, at: int, gen: int) -> None:
    """ATRIUM_SGL_P_READ_AHEAD (every stage): the batch's reads wait for its page ids only. No page on the free list
    is in use by a forward already launched (a stage frees a batch's pages only at its result, after its own forward of
    it, or once they were sent), so the fence word only starts the missing-grant deadline: it goes into the mailbox
    (fields 4, 5), which the native submit keeps, and is written only when a request waits for a grant."""
    if mailbox is not None:
        hub.stream_write(fence, slab.dbase + 4 * at, gen)
        mailbox[0, 4], mailbox[0, 5] = slab.base + 4 * at, gen


class Poster:
    """The native posting of one prefill stage (``LinkerCore.poster``); its mover's tables, its readiness words and
    its page-id ring (``ring``) are made once, and the poster's threads start here, bound to the calling thread's CUDA
    context when ``bind``. Raises when they cannot."""

    read_ahead = False  # ATRIUM_SGL_P_READ_AHEAD (``fence_word``)

    def __init__(self, mover, order, bind: bool, pairs: int = 64, grant_wait_ms: float = 25.0, stage: int = -1,
                 core=None):
        self.lib, self.mover = lib(), mover
        if self.lib is None:
            raise RuntimeError("no native notify library")
        self.checks = getattr(mover, "native_checks", None)
        if getattr(mover, "epoch", None) is not None and self.checks is None:
            raise RuntimeError("export epochs need the native post-read check pool initialized at startup")
        self.lib.an_set_failure_stage(stage)
        r = self.lib.ap_boot(len(mover.posters), int(bind))
        if r:
            raise RuntimeError(f"the native poster's threads did not start (ap_boot -> {r})")
        self.bufs = np.array([(b.base, b.page_bytes, mover.layer_index[b.layer]) for b in mover.bufs],
                             np.int64).reshape(-1, 3)
        full = list(order) + sorted(set(range(mover.nlayers)) - set(order))
        self.order = (ctypes.c_int * len(full))(*full)
        self.agents = np.array([agent_ptr(p.agent) for p in mover.posters], np.int64)
        self.words = Words(pairs, pinned=bind)  # (bind: a CUDA context, so pinned memory the GPU writes)
        pages = {}
        for b in mover.bufs:  # (loads in flight hold distinct pages of the pool: twice it leaves room for late ends)
            pages[b.lg] = max(pages.get(b.lg, 0), b.num_pages)
        self.ring = IdRing(2 * sum(pages.values()), pinned=bind)
        self.lib.ap_set_grant_wait_us(int(grant_wait_ms * 1e3))  # (ATRIUM_SGL_P_GRANT_WAIT_MS)
        if self.checks is not None and core is not None:
            self.checks.owner = core
        self.pick_class = AtPicks
        if core is not None and getattr(core.rank, "grant_trace", None) is not None:
            from .granttrace import configure_poster

            configure_poster(self, core.rank.grant_trace)
        # The leader's PLAN follows its own pick: keep its fence-based grant budget and parent methods.
        if core is not None and core.at_pick and stage > 0 and PrefillSettings.read("grant_early"):
            from .earlygrant import configure

            configure(self, core)
        # From here the scheduler alone opens the hub's groups (no lock), and its log records are deferred to the
        # load thread (``schedpost``). Embedded movers may own their native groups directly, with no hub.
        if hasattr(mover, "hub"):
            mover.hub().scheduler_mode(bind)
        register_scheduler(self)

    def start_batch(self, core, b, jobs: dict) -> None:
        """ATRIUM_SGL_P_NATIVE_POST: batch ``b``'s reads to the native poster (``start``). A batch it cannot
        take is cancelled at once (counted ``native_refused``): its requests fail at their result and compute.
        ``start_us``: this thread's time in it (the read and part build, the words, the submit)."""
        t0 = time.perf_counter_ns()
        copies, core.copies = core.copies, None
        b.copies = copies
        if copies is not None:  # (ids_ring_full: page-id runs the ring had no room for, each an allocation)
            core.stats["ids_allocs"] += copies.allocs
            core.stats["ids_ring_full"] += copies.full
        picks = None if core.picks is None else core.picks(core, b, jobs)
        try:
            try:
                reads = core._reads(jobs, lambda ids: ids, picks and picks.at_start)
            except loads.ReadPrepFailure as error:
                reads = error.remainder(core, b, jobs, lambda ids: ids, picks and picks.at_start)
            if core.check is not None:
                core.check.planned(reads)
            fence = getattr(core.fence, "cuda_stream", core.fence)  # (the forward stream's handle)
            self.start(b, reads, {rid: k for k, rid in enumerate(jobs)},
                       None if copies is None else copies.handle(), fence, picks and picks.pend())
        except Exception as e:  # noqa: BLE001 - its requests compute; counted and logged
            b.error = f"not posted natively: {e!r}"
            core._complain("native_refused", "load batch %d %s", b.index, b.error)
            b.group.cancel()
            b.armed.set()  # (nothing to post: its forward's waits go on the stream at once, as a native batch's)
            if copies is not None:  # (nothing reads its page ids: their runs go back)
                copies.ids_read[0] = 1
            if picks is not None:
                picks.drop()
            return
        if picks is not None:
            picks.hand()
        core.stats["native_batches"] += 1
        core.stats["start_us"] += (time.perf_counter_ns() - t0) // 1000

    def start(self, b, reads, req_of: dict, copies, fence, pend=None) -> None:
        """Scheduler thread, at batch ``b``'s start: its group opened natively, its words written behind its page-id
        copies (``copies``: their stream, None for host page ids) and the fence (``fence``: the forward stream, or
        None), and its ``reads`` (destinations ``pageids.HostPages``) handed to the poster thread, which sets
        ``b.copies.ids_read`` once it reads them no more. ``pend`` (a byte per request, or None): 1 for a request whose
        reads come later (``grant``); the poster waits for them until ``grant_wait_ms`` past its words, then fails the
        request alone. Raises, with nothing handed on, when it cannot (the caller cancels the group)."""
        g, m = b.group, self.mover
        hub = g.hub
        hub.open_native(g)
        if not g.native:
            raise RuntimeError(f"the native notify poller did not take its group ({hub.why})")
        checked = False
        for _, src, *_ in reads:
            if src.handles:
                keep_sources(g, [src])
            if self.checks is not None and src.native_check:
                checked = True
        try:
            parts, names, keep, peers = (m.native_parts(reads, req_of, checks=True) if checked
                                        else m.native_parts(reads, req_of))
        except Exception as error:
            if not g.nreq or not hasattr(error, "read_request"):
                raise
            failed = error.read_request
            g.fail_req(req_of[failed])
            remaining = [read for read in reads if read[0] != failed]
            parts, names, keep, peers = m.native_parts(remaining, req_of, group=g, checks=checked)
        if self.checks is not None:
            g.native_checks = self.checks  # (registered scratch lives through QUIET, beyond Poster.end)
        bounds = [p._vram_bounds for p in m.posters]
        lb = (_VP * len(bounds))(*[x.ctypes.data if x.size else None for x in bounds])
        nlb = np.array([x.size for x in bounds], np.int64)
        cn = (ctypes.c_char_p * len(names))(*[n if isinstance(n, bytes) else n.encode() for n in names])
        b.mailbox = None
        if pend is not None:
            if pend.ndim == 2:  # prepared grants already occupy their request rows
                b.mailbox = pend
            else:
                b.mailbox = np.zeros((len(pend) + 1, 6), np.int64)
                b.mailbox[0, 0], b.mailbox[1:, 0] = len(pend), pend
            g.mailbox = b.mailbox  # (the notify thread observes the fence even while a native post is blocked)
        pair, slab = self.words.take(), self.words.slab
        try:
            w, gen = pair
            ready = [(w + j, s) for j, s in enumerate((copies, fence)) if s is not None]
            if self.read_ahead and fence is not None:
                ready.pop()
                fence_word(hub, b.mailbox, fence, slab, w + 1, gen)
            for at, stream in ready:
                hub.stream_write(stream, slab.dbase + 4 * at, gen)
            rp = (_VP * 2)(*[slab.base + 4 * at for at, _ in ready])
            want = (ctypes.c_uint32 * 2)(gen, gen)
            pfail = np.zeros(max(1, len(parts) * len(bounds)), np.uint8)
            if not checked:
                h = self.lib.ap_submit(g._gp, len(ready), rp, want, len(self.bufs), self.bufs.ctypes.data, len(bounds),
                                       self.agents.ctypes.data, lb, nlb.ctypes.data, 1, m.device, len(parts),
                                       parts.ctypes.data, cn, len(self.order), self.order, loads.POST_PAR_MIN,
                                       pfail.ctypes.data, None if b.copies is None else b.copies.ids_read.ctypes.data,
                                       None if b.mailbox is None else b.mailbox.ctypes.data)
            else:
                h = self.lib.ap_submit_checks(g._gp, len(ready), rp, want, len(self.bufs), self.bufs.ctypes.data,
                                              len(bounds), self.agents.ctypes.data, lb, nlb.ctypes.data, 1, m.device,
                                              len(parts), parts.ctypes.data, cn, len(self.order), self.order,
                                              loads.POST_PAR_MIN, pfail.ctypes.data,
                                              None if b.copies is None else b.copies.ids_read.ctypes.data,
                                              None if b.mailbox is None else b.mailbox.ctypes.data, self.checks.pool)
            if not h:
                raise RuntimeError("the native poster refused the batch (ap_submit)")
        except BaseException:
            self.words.give(pair)
            raise
        g.handed()
        b.native, b.ap, b.peers, b.words, b.grants = True, h, peers, pair, []
        b.keep = (parts, names, pfail, cn, lb, nlb, bounds, keep, rp, want, reads, pend)

    def grant(self, b, k: int, reads, read_error: bool = False) -> bool:
        """Any thread (the pool thread as a PLAN comes): request ``k`` of batch ``b``, started without its reads
        (its ``pend`` byte), gets them in one call, or (``reads`` None: its grant was short, or ``read_error`` its
        preparation failed) fails alone. True when
        the poster took them; False when it no longer waits for them (it went without the request, which failed, or
        the batch ended). The mailbox publishes its pointer fields atomically, with no mutex, wait or KV copy;
        raises where ``native_parts`` does. The batch keeps the mailbox through the last callback, even after end."""
        if b.ap is None or b.mailbox is None:
            return False
        if reads is None:
            return self.lib.ap_grant(b.mailbox.ctypes.data, k, -2 if read_error else -1, None, None, None) == 0
        checked = False
        for _, src, *_ in reads:
            if src.handles:
                keep_sources(b.group, [src])
            if self.checks is not None and src.native_check:
                checked = True
        parts, names, keep, peers = (self.mover.native_parts(reads, {reads[0][0]: k}, checks=True) if checked
                                    else self.mover.native_parts(reads, {reads[0][0]: k}))
        cn = (ctypes.c_char_p * len(names))(*[n if isinstance(n, bytes) else n.encode() for n in names])
        pfail = np.zeros(len(parts) * len(self.mover.posters) + 1, np.uint8)  # (its last byte: taken)
        grants = b.grants
        grants.append((parts, names, pfail, cn, keep, peers, reads))  # (kept before the call: the job reads them)
        if not checked:
            taken = self.lib.ap_grant(b.mailbox.ctypes.data, k, len(parts), parts.ctypes.data, cn, pfail.ctypes.data) == 0
        else:
            taken = self.lib.ap_grant_checks(b.mailbox.ctypes.data, k, len(parts), parts.ctypes.data, cn,
                                             pfail.ctypes.data, self.checks.pool) == 0
        if not taken:
            grants.pop()  # (only the pool thread appends; end replaces the list after the job ended)
        return taken

    def end(self, core, b) -> None:
        """Load thread: until the poster is done with ``b`` (the interpreter lock released), then its statistics. A
        read it could not post fails its request alone (a list, request or post of it), else raises (its group failed,
        and is closed). Nothing of ``b`` is the poster's afterwards. A job the poster still has past the finish
        timeout (it can only be inside a NIXL call that does not return: the deadline stops it otherwise) is logged
        and counted ``native_stuck``: its forward waits for it."""
        m, out = self.mover, np.zeros(20, np.int64)
        m._note_group(b.group, b.peers)
        code = self.lib.ap_wait(b.ap, out.ctypes.data, int(core.counter.finish_timeout_s * 1e9))
        if code == 1:
            core.lstats["native_stuck"] += 1
            log.critical("ATRIUM_SGL P load batch %d: the native poster has had it for %.0f s (inside a NIXL call); "
                         "its forward waits for it", b.index, core.counter.finish_timeout_s)
            code = self.lib.ap_wait(b.ap, out.ctypes.data, -1)
        k = len(m.posters)
        late = [g for g in b.grants if g[2][-1]]  # (the grants it took)
        done = [b.keep[:3], *(g[:3] for g in late)]  # (each one's parts, their remote agents, their failed posts)
        self.words.give(b.words)
        b.ap = b.keep = b.words = None
        b.grants = []
        for g in late:
            m._note_group(b.group, g[5])
        nb, x, rows, first, _, p, i, st, wait, to_first, post, nrf, rc, rp, ri, rst, *pk = (int(v) for v in out)
        ls = core.lstats
        ls["read_bytes"] += nb
        ls["ids_wait_us"] += wait // 1000
        ls["post_first_us"] += first // 1000
        ls["post_us"] += post // 1000
        ls["start_first_us"] += to_first // 1000
        if core.counter.new_event is not None:
            ls["post_fence_us"] += first // 1000
        if any(pk[:3]):  # (ATRIUM_SGL_P_GRANT_AT_PICK: grants after the start, requests failed without one, the wait)
            ls["grants_late"] += pk[0]
            ls["grant_expired"] += pk[1]
            ls["grant_wait_us"] += pk[2] // 1000
        if pk[3]:
            ls["grants_early"] = ls.get("grants_early", 0) + pk[3]
        m.stats["load_xfers"] += x
        m.stats["load_bytes"] += nb
        m.stats["load_descs"] += rows
        for parts, names, pfail in done:
            m.stats["loads"] += len(parts)
            for q, name in {(j % k, names[j]) for j in np.flatnonzero(pfail[:len(names)])}:
                m.posters[q]._failed(None, name)  # (as NicAgent.post: each failed post's peer connection goes)
        if nrf:  # (first request failures were logged/counted natively; this summarizes transfers)
            log.warning("ATRIUM_SGL P load batch %d: %d read(s) not posted, their requests fail: first %s (part %d, "
                        "poster %d, NIXL status %d)", b.index, nrf, WHY.get(rc, rc), rp, ri, rst)
        if code:
            m.stats["load_errors"] += 1
            raise RuntimeError(f"native poster: {WHY.get(code, code)} (part {p}, poster {i}, NIXL status {st})")


class AtPicks:
    """ATRIUM_SGL_P_NATIVE_POST with grant at pick (``LinkerCore.picks``): the requests of load batch ``b`` admitted
    at their pick (``ppfwd.AtPick``). The scheduler submits every pick pending, then enqueues its PLAN handoff to the
    pool thread (``hand``). The pool hands its reads to the poster in one call (``late``), whether the PLAN came
    before or after the handoff. Nothing waits for a PLAN: each request posts once its words and grant are in. A
    request without a grant by ``ATRIUM_SGL_P_GRANT_WAIT_MS`` past the fence fails alone (``grant_expired``)."""

    def __init__(self, core, b, jobs: dict):
        self.core, self.b, self.jobs = core, b, jobs
        self.k = {rid: k for k, rid in enumerate(jobs)}
        self.pending = []  # (rid, ref) handed to the pool thread after the native submit

    def at_start(self, rid: str, ref: str, n: int):
        """Scheduler thread: the pick stays pending; only the pool thread reads its PLAN."""
        self.pending.append((rid, ref))
        return None

    def pend(self):
        """The ``pend`` bytes of ``Poster.start`` (None: this batch has no at-pick requests)."""
        if not self.pending:
            return None
        p = np.zeros(len(self.jobs), np.uint8)
        p[[self.k[rid] for rid, _ in self.pending]] = 1
        return p

    def hand(self) -> None:
        """Scheduler thread, the batch handed to the poster: each pending request's PLAN to ``late`` as it comes. One
        wake of the pool thread when a PLAN is here already: no message comes to end its idle poll."""
        rank, b = self.core.rank, self.b
        b.picks = [ref for _, ref in self.pending]
        self.core.stats["pick_pending"] += len(self.pending)
        for rid, ref in self.pending:
            rank.hand_pick(ref, lambda plan, rid=rid: self.late(rid, plan))
        # (checked after every append: a PLAN stored after the check came in a message, which ends that poll itself)
        plans = rank._advised if rank.read_at_pick else rank._pick_plans
        if plans and not plans.keys().isdisjoint(b.picks):
            self.core.stats["pick_hand_wakes"] += 1
            rank.ch.wake()

    def late(self, rid: str, plan) -> None:
        """The pool thread, as the PLAN of pending request ``rid`` comes: its reads to the poster, or its failure
        (short); counted ``pick_granted``, ``pick_short_late``, or ``pick_too_late`` (the poster went without it)."""
        core = self.core
        _, dev, n, *rest = self.jobs[rid]
        ok = plan is not None and plan.resume_pages >= dev + n
        try:
            reads = core._reads({rid: (plan, dev, n, *rest)}, lambda ids: ids) if ok else None
            taken = core.poster.grant(self.b, self.k[rid], reads)
        except Exception:  # noqa: BLE001 - native first-cause logging names this failed preparation once
            if not core.poster.grant(self.b, self.k[rid], None, read_error=True):
                core.gstats["pick_too_late"] += 1
            return
        if ok and taken and reads and core.check is not None:
            core.check.planned(reads)
        core.gstats["pick_granted" if ok and taken else "pick_short_late" if taken else "pick_too_late"] += 1

    def drop(self) -> None:
        """Scheduler thread, the batch refused at its start: no PLAN of its picks is read here (it fails whole)."""
        for plan, *_ in self.jobs.values():
            if isinstance(plan, AtPick):
                self.core.rank.drop_pick(plan.key)


def start(hub) -> str:
    """After the startup probe (``NotifyHub.prepare``): '' once the probe's READ went through the poster and NIXL's C
    API is loaded here, else why not (the prefill stage then refuses the switch)."""
    from . import notify_abi

    why = notify_abi.POST_WHY
    if not why:
        r = lib().ap_capi(capi_path().encode())
        why = f"ap_capi({capi_path()!r}) -> {r}" if r else ""
    return why


def probe(agent, name: str, src: int, dst: int, n: int) -> str:
    """The startup probe's check of the poster (``notify_abi``, a fresh interpreter): one loopback READ of ``n``
    bytes from ``src`` into ``dst`` (DRAM ``agent`` registered) through it into a native group of one layer, which the
    poster closes. '' once it reported done and quiet and its request went back, else why not; the caller compares
    the bytes."""
    L = lib()
    r = L.ap_capi(capi_path().encode()) or L.ap_boot(1, 0)
    if r:
        return f"ap_capi / ap_boot -> {r}"
    s0 = stats(L)
    words = (ctypes.c_uint32 * 2)()  # (its flag and status: kept, the notify thread writes them until it is quiet)
    _PROBED.append(words)
    gp = L.an_open(1, ctypes.addressof(words), ctypes.addressof(words) + 4, 1, 5_000_000_000, None, 0)
    if not gp:
        return "an_open failed"
    # (every array the job names lives until ap_wait returned)
    zero, at, out = np.zeros(1, np.int64), np.array([src], np.int64), np.zeros(20, np.int64)
    bufs, agents = np.array([dst, n, 0], np.int64), np.array([agent_ptr(agent)], np.int64)
    parts = np.array([zero.ctypes.data, zero.ctypes.data, 0, 1, 0, 0, at.ctypes.data, 0, 0, 0], np.int64)
    names, order, lb = (ctypes.c_char_p * 1)(name.encode()), (ctypes.c_int * 1)(0), (_VP * 1)(None)
    h = L.ap_submit(gp, 0, None, None, 1, bufs.ctypes.data, 1, agents.ctypes.data, lb, zero.ctypes.data, 0, 0, 1,
                    parts.ctypes.data, names, 1, order, loads.POST_PAR_MIN, None, None, None)
    code = L.ap_wait(h, out.ctypes.data, -1) if h else "no job"
    end = time.monotonic() + 5.0
    while not (words[1] & QUIET and stats(L)["released"] > s0["released"]) and time.monotonic() < end:
        time.sleep(0.001)
    s = {k: v - s0[k] for k, v in stats(L).items()}
    if code or out[0] != n or out[1] != 1 or words[1] != 1 | QUIET or s["released"] != 1 or s["release_errors"]:
        return f"ap_wait {code}, {out[0]} B in {out[1]} transfers, status {words[1]:#x}, {s}"
    return ""
