# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Prepare granted PLANs on receipt; bind them at pick without a pool-thread handoff.

Selected once by ATRIUM_SGL_P_GRANT_EARLY on stages after the leader. Source descriptors have no destination until
the C poster binds the request's interval and page-ID pointer. The slot is single-use and retained by its batch
through native completion.
"""

import ctypes
import hashlib
import importlib.util
import os
from pathlib import Path
import subprocess
import sysconfig

import numpy as np

from atrium import prebuilt

from . import nativepost
from .notify import NOT_SUPPORTED, WAIT_FLUSH, WAIT_GEQ, NotifyGroup
from .peerhandles import keep_sources


class Positions:
    """A source interval's placeholder destination; only its length and origin enter source preparation."""

    def __init__(self, source):
        self.ptr, self.n = source.a, source.b - source.a

    def __len__(self):
        return self.n


class Prepared(tuple):
    __slots__ = ()

    def __new__(cls, poster, plan):
        resume_pages = 0 if plan is None else plan.resume_pages
        slot = np.zeros(8, np.int64)
        ptr = slot.ctypes.data
        reads = [] if plan is None else [(plan.ref, src, Positions(src)) for src in plan.sources]
        try:
            raw, names, keep, peers = poster.mover.native_parts(reads, {r[0]: 0 for r in reads}, checks=True)
            parts = np.zeros((len(raw), 12), np.int64)
            parts[:, :11], parts[:, 11] = raw, raw[:, 1]
            cn = (ctypes.c_char_p * len(names))(*[n if isinstance(n, bytes) else n.encode() for n in names])
            pfail = np.zeros(len(parts) * len(poster.mover.posters) + 1, np.uint8)
            count = len(parts) if plan is not None else -1
        except Exception:  # unreadable metadata fails this request through the existing preparation-failure byte
            parts, names, keep, peers, cn = np.zeros((0, 12), np.int64), [], [], set(), None
            pfail, count = np.zeros(1, np.uint8), -2
        bundle = (parts, names, pfail, cn, (keep, plan, slot, ptr), peers, reads)
        pool = None if poster.checks is None else poster.checks.pool
        poster.early_lib.ap_prepare(ptr, count, parts.ctypes.data, cn, pfail.ctypes.data, pool, resume_pages)
        return super().__new__(cls, bundle)

    # The batch retains this same tuple; taking a PLAN does not destroy its wrapper on the scheduler.
    plan = property(lambda self: self[4][1])
    slot = property(lambda self: self[4][2])
    ptr = property(lambda self: self[4][3])
    bundle = property(lambda self: self)
    resume_pages = property(lambda self: 0 if self.plan is None else self.plan.resume_pages)


class NeedGroup(NotifyGroup):
    """The first existing layer wait publishes need in the same native call that enqueues the CUDA wait."""

    __slots__ = ()

    def wait_layer(self, stream, layer, flush=True):
        self.__class__ = NotifyGroup
        h = self.hub
        if h.gpu_wait:
            flags = WAIT_FLUSH if flush and h.flush else 0
            result = NeedGroup.need_lib.an_stream_wait_need(stream, self.flag_addr(layer), self.seq,
                                                      WAIT_GEQ | flags, self.mailbox.ctypes.data)
            if result == NOT_SUPPORTED and flags:
                h.flush, h.why_wait = False, "no FLUSH flag on this device: plain cuStreamWaitValue32"
                result = h.stream_wait(stream, self.flag_addr(layer), self.seq, WAIT_GEQ)
            if result == 0:
                return
            h.gpu_wait, h.why_wait = False, f"cuStreamWaitValue32: CUresult {result}: waits on the calling thread"
        else:
            NeedGroup.need_lib.ap_need(self.mailbox.ctypes.data)
        self.wait_layer_cpu(layer)


class Picks(nativepost.AtPicks):
    def __init__(self, core, b, jobs):
        self.core, self.b, self.jobs = core, b, jobs
        self.k, self.pending = {}, []  # only late callbacks need a Python request-index map

    def hand(self):
        if self.pending:
            return super().hand()

    def pend(self):
        if not self.pending:
            return None
        poster, rank = self.core.poster, self.core.rank
        box, bundles, self.pending = poster.bind(self.pending, self.jobs, self.k, *self.prepared(rank),
                                                poster.ring.arr, poster.ring.base, poster.short)
        self.b.grants = bundles
        if self.core.check is not None:  # optional checksum diagnostics already add per-request Python work
            plans = {g[4][1].ref: g[4][1] for g in bundles if g[4][1] is not None and g[4][2][1] >= 0}
            selected = {rid: (plans[p.ref], dev, n, ids) for rid, (p, dev, n, ids) in self.jobs.items()
                        if isinstance(p, nativepost.AtPick) and p.ref in plans and plans[p.ref].resume_pages >= dev + n}
            self.core.check.planned(self.core._reads(selected, lambda ids: ids))
        return np.frombuffer(box, np.int64).reshape(-1, 6)

    def prepared(self, rank):
        """(the prepared plans a pick binds, keyed as its pick, and the picks still owed one)"""
        return rank._pick_plans, rank._pick_refs

    def late(self, rid, prepared):
        drains = self.core.poster.mover._draining_peers  # (pool thread, the drains' owner: nicdrain.py)
        if prepared is None or drains and not drains.isdisjoint(prepared[5]):
            prepared = self.core.poster.short
        _, dev, n, ids, *_ = self.jobs[rid]
        poster, b = self.core.poster, self.b
        bundle = prepared.bundle
        grants = b.grants
        grants.append(bundle)
        keep_sources(b.group, (r[1] for r in bundle[6]))
        taken = poster.early_lib.ap_grant_prepared(b.mailbox.ctypes.data, self.k[rid], prepared.ptr,
                                                  ids.ptr, dev, n) == 0
        if not taken:
            grants.pop()
        ok = prepared.resume_pages >= dev + n and prepared.slot[1] >= 0
        self.core.gstats["pick_granted" if ok and taken else "pick_short_late" if taken else "pick_too_late"] += 1
        if ok and taken and self.core.check is not None:
            self.core.check.planned(self.core._reads({rid: (prepared.plan, dev, n, ids)}, lambda x: x))
        return taken, ok


class Poster(nativepost.Poster):
    def start(self, b, reads, req_of, copies, fence, pend=None):
        if self.mover._draining_peers:  # (names resolved at the PLAN, maybe before a drain began: nicdrain.py)
            self.mover._refuse_draining(b.grants)
        early = b.grants
        if reads or pend is None:
            super().start(b, reads, req_of, copies, fence, pend)
        else:
            self._start_empty(b, copies, fence, pend)
        if pend is not None:
            b.grants = early
            if pend[-1, 1]:  # only a missing PLAN needs a first-layer publication
                b.group.__class__ = NeedGroup
                NeedGroup.need_lib = self.early_lib


    def end(self, core, b):
        # Native descriptor arrays end with the post job on this load worker, as in the parent. Only mappings and
        # native check scratch live through QUIET; never defer destruction of every prepared PLAN to hub._open.
        for bundle in b.grants:
            keep_sources(b.group, (r[1] for r in bundle[6]))
        return super().end(core, b)

    def _start_empty(self, b, copies, fence, pend):
        """All reads arrive through prepared slots; reuse immutable submit metadata made at startup."""
        g, hub = b.group, b.group.hub
        hub.open_native(g)
        if not g.native:
            raise RuntimeError(f"the native notify poller did not take its group ({hub.why})")
        g.native_checks = self.checks
        b.mailbox = g.mailbox = pend
        pair, slab = self.words.take(), self.words.slab
        try:
            w, gen = pair
            ready = [(w + j, stream) for j, stream in enumerate((copies, fence)) if stream is not None]
            if self.read_ahead and fence is not None:
                ready.pop()
                nativepost.fence_word(hub, pend, fence, slab, w + 1, gen)
            for at, stream in ready:
                hub.stream_write(stream, slab.dbase + 4 * at, gen)
            rp = (ctypes.c_void_p * 2)(*[slab.base + 4 * at for at, _ in ready])
            want = (ctypes.c_uint32 * 2)(gen, gen)
            h = self.lib.ap_submit(g._gp, len(ready), rp, want, *self.empty_args,
                                   None if b.copies is None else b.copies.ids_read.ctypes.data, pend.ctypes.data)
            if not h:
                raise RuntimeError("the native poster refused the batch (ap_submit)")
        except BaseException:
            self.words.give(pair)
            raise
        g.handed()
        b.native, b.ap, b.peers, b.words = True, h, self.empty_peers, pair
        b.keep = self.empty_keep + (rp, want, (), pend)


class TracePicks(Picks):
    def __init__(self, core, b, jobs):
        from .granttrace import TracePicks as ParentTracePicks

        Picks.__init__(self, core, b, jobs)
        ParentTracePicks.__init__(self, core, b, jobs)

    def at_start(self, rid, ref, n):
        self.b.grant_trace[self.k[rid]] = self.rec.bind(ref, self.b.group, self.b.index, self.b.group.seq, True)
        self.rec.hand(ref)
        return Picks.at_start(self, rid, ref, n)

    def pend(self):
        box = Picks.pend(self)
        if box is not None:
            for k, row in enumerate(box[1:-1]):
                if row[0] == 7:
                    slot = (ctypes.c_int64 * 8).from_address(int(row[1]))
                    valid = slot[1] >= 0 and slot[6] >= row[3] + row[4]
                    self.rec.returned(self.b.grant_trace[k], True, bool(valid))
        return box

    def late(self, rid, prepared):
        row = self.b.grant_trace[self.k[rid]]
        self.rec.enter(row)
        taken, valid = Picks.late(self, rid, prepared)
        self.rec.returned(row, taken, valid)


def configure(poster, core):
    """Startup only: the parent implementation stays selected when the switch is off."""
    L = nativepost.lib()
    ptr, i, i64 = ctypes.c_void_p, ctypes.c_int, ctypes.c_int64
    L.ap_prepare.argtypes = [ptr, i, ptr, ptr, ptr, ptr, i64]
    L.ap_grant_prepared.argtypes, L.ap_grant_prepared.restype = [ptr, i, ptr, ptr, i64, i64], i
    L.ap_need.argtypes = [ptr]
    L.an_stream_wait_need.argtypes = [ptr, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint, ptr]
    L.an_stream_wait_need.restype = i
    poster.early_lib = L
    poster.bind = binder()
    poster.short = Prepared(poster, None)
    # The prefill stage's local buffers, registrations and posting agents are fixed before Poster is constructed.
    bounds = [p._vram_bounds for p in poster.mover.posters]
    lb = (ptr * len(bounds))(*[x.ctypes.data if x.size else None for x in bounds])
    nlb, parts, pfail = np.array([x.size for x in bounds], np.int64), np.zeros((0, 10), np.int64), np.zeros(1, np.uint8)
    poster.empty_args = (len(poster.bufs), poster.bufs.ctypes.data, len(bounds), poster.agents.ctypes.data,
                         lb, nlb.ctypes.data, 1, poster.mover.device, 0, parts.ctypes.data, None,
                         len(poster.order), poster.order, nativepost.loads.POST_PAR_MIN, pfail.ctypes.data)
    poster.empty_keep, poster.empty_peers = (parts, (), pfail, None, lb, nlb, bounds, ()), frozenset()
    trace = getattr(core.rank, "grant_trace", None)
    if trace is None:
        poster.__class__, poster.pick_class = Poster, Picks
    else:
        from .granttrace import TracePoster

        class TracedPoster(Poster, TracePoster):
            def _start_empty(self, b, copies, fence, pend):
                rows = b.grant_trace
                table = (ctypes.c_void_p * len(rows))(*rows) if rows is not None else None
                b.group.grant_trace = table
                self.lib.rows = ctypes.addressof(table) if table is not None else None
                try:
                    Poster._start_empty(self, b, copies, fence, pend)
                except BaseException:
                    for row in rows or ():
                        self.rec.abort(row)
                    raise
                finally:
                    self.lib.rows = None

        poster.__class__, poster.pick_class = TracedPoster, TracePicks
    original = core.rank._plan_of

    def plan_of(message, ref, n):
        plan = original(message, ref, n)
        if message.get("plan_id") is None or message.get("void") or message.get("replace") is not None:
            return plan
        a = message.get("attempt")
        if (ref if a is None else (ref, a)) in getattr(core.rank, "_pick_gone", ()):
            return plan
        if core.rank.degraded:
            return plan
        if trace is not None:
            trace.prepare(ref)
        return Prepared(poster, plan)

    core.rank._plan_of = plan_of


def binder():
    """Startup only: load the batch binding loop, with no Python callback for an early PLAN."""
    src = Path(__file__).with_name("_grantbind.c")
    digest = hashlib.sha256(src.read_bytes() + sysconfig.get_config_var("SOABI").encode()).hexdigest()[:16]
    directory = Path(os.environ.get("TRTLLM_ATRIUM_NATIVE_DIR", Path.home() / ".cache/atrium"))
    directory.mkdir(parents=True, exist_ok=True)
    name = "grantbind_" + digest + sysconfig.get_config_var("EXT_SUFFIX")
    target = Path(prebuilt.find(name) or directory / name)
    if not target.exists():
        temporary = target.with_name(target.name + "." + str(os.getpid()))
        try:
            subprocess.run([os.environ.get("CC", "cc"), "-O2", "-shared", "-fPIC",
                            "-I" + sysconfig.get_path("include"), str(src), "-o", str(temporary)],
                           check=True, capture_output=True, text=True)
            os.replace(temporary, target)
        finally:
            temporary.unlink(missing_ok=True)
    spec = importlib.util.spec_from_file_location("_grantbind", target)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.bind
