# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Selected native peer posting; logical mailbox requests and source verdict banks have separate geometry.

Startup selects this owner alongside pick-owned local pages; no local copy is posted by its worker threads.
"""
import ctypes
from dataclasses import dataclass

import numpy as np

from . import loads, nativepost
from .pageids import IdRing
from .peerhandles import keep_sources
from .schedpost import register_scheduler
from .tierstate import TierSource

_VP = ctypes.c_void_p


def lib():
    out = nativepost.lib()
    i, i64 = ctypes.c_int, ctypes.c_int64
    out.ap_boot_chain.argtypes, out.ap_boot_chain.restype = [i, i], i
    out.ap_submit_chain_checks.argtypes = out.ap_submit_checks.argtypes + [i, _VP, _VP, _VP, _VP]
    out.ap_submit_chain_checks.restype = _VP
    out.ap_grant_chain_checks.argtypes = out.ap_grant_checks.argtypes + [_VP, _VP]
    out.ap_grant_chain_checks.restype = i
    out.ap_prepare_chain.argtypes = [_VP, i, _VP, _VP, _VP, _VP, i64, _VP, _VP]
    out.ap_grant_prepared_chain.argtypes = [_VP, i, _VP, _VP, i64, i64]
    out.ap_grant_prepared_chain.restype = i
    out.ap_need.argtypes = [_VP]
    return out


@dataclass
class Parts:
    rows: np.ndarray
    names: tuple
    banks: np.ndarray
    keep: tuple
    peers: frozenset


def prepare(mover, reads, req_of):
    """The ordinary native row construction, with one immutable bank byte alongside each emitted part."""
    rows, names, keep, peers, bases, banks = [], [], [], set(), {}, []
    try:
        for tag, src, dst, *keys in reads:
            keys, readable = (keys[0] if keys else None), False
            for part in mover.parts(src, np.arange(len(dst)), keys):
                if mover._peer_boots or part.versioned:
                    raise RuntimeError(f"{tag}: an owner-bound read cannot be posted natively")
                name = mover._peer_names.get(part.peer) if part.names is None else part.names[0]
                if name is None or mover._nic_stuck:
                    raise KeyError(f"not connected to {part.peer}")
                rb = bases.get((id(part.regions), keys))
                if rb is None:
                    rb = bases[id(part.regions), keys] = mover._remote_bases(part.regions, keys)
                readable = readable or bool((rb >= 0).any())
                sp, dp = (np.ascontiguousarray(a, np.int64) for a in (part.source, part.destination))
                e = np.asarray(() if part.bounds is None else part.bounds, np.int64)
                keep.extend((sp, dp, rb, e, src))
                rows.append((sp.ctypes.data, dst.ptr, dp.ctypes.data, sp.size, int(part.kind == "VRAM"), part.device,
                             rb.ctypes.data, e.ctypes.data if e.size else 0, e.size, req_of[tag], src.native_check))
                banks.append(int(isinstance(src, TierSource)))
                names.extend((name, *(p[part.peer] for p in mover._poster_names)))
                peers.add(part.peer)
            if not readable:
                raise RuntimeError(f"{tag}: nothing to read from {src.kind} {src.peer}")
    except Exception as error:  # (the request whose rows failed: ChainPoster.start fails it alone, as main's start)
        error.read_request = tag
        raise
    return Parts(np.array(rows, np.int64).reshape(-1, 11), tuple(names), np.array(banks, np.uint8),
                 tuple(keep), frozenset(peers))


def surviving(mover, reads, req_of, group, error):
    """Failure path only (main's ``_surviving_parts``): each request whose rows cannot be built fails alone and
    recomputes; the others' rows are built again in their order. Nothing of the batch was submitted yet."""
    while True:
        group.fail_req(req_of[error.read_request])
        reads = [read for read in reads if read[0] != error.read_request]
        try:
            return prepare(mover, reads, req_of)
        except Exception as again:
            error = again


class ChainPoster(nativepost.Poster):
    """Own the native peer job; no Python completion callback publishes data checks or layer flags."""
    def __init__(self, mover, order, bind, pairs=64, grant_wait_ms=25.0, stage=-1, core=None):
        self.lib, self.mover, self.checks = lib(), mover, mover.native_checks
        self.lib.an_set_failure_stage(stage)
        rc = self.lib.ap_boot_chain(len(mover.posters), int(bind))
        if rc:
            raise RuntimeError(f"chain native poster boot failed: {rc}")
        self.bufs = np.array([(b.base, b.page_bytes, mover.layer_index[b.layer]) for b in mover.bufs],
                             np.int64).reshape(-1, 3)
        full = list(order) + sorted(set(range(mover.nlayers)) - set(order))
        self.order = (ctypes.c_int * len(full))(*full)
        self.agents = np.array([nativepost.agent_ptr(p.agent) for p in mover.posters], np.int64)
        self.words = nativepost.Words(pairs, pinned=bind)
        pages = {}
        for b in mover.bufs:
            pages[b.lg] = max(pages.get(b.lg, 0), b.num_pages)
        self.ring = IdRing(2 * sum(pages.values()), pinned=bind)
        self.lib.ap_set_grant_wait_us(int(grant_wait_ms * 1e3))
        self.pick_class = nativepost.AtPicks
        if core is not None:
            self.checks.owner = core
        # As main's Poster: from here the scheduler alone opens the hub's groups (no lock), and its log records are
        # deferred to the load thread (``schedpost``).
        if hasattr(mover, "hub"):
            mover.hub().scheduler_mode(bind)
        register_scheduler(self)

    def start_batch(self, core, b, jobs):
        """LinkerCore's native batch start: the chain core's own (``NativeTierCore._start_native``)."""
        core._start_native(b, jobs)

    def start(self, b, reads, req_of, copies, fence, pend=None, failures=None):
        g, m = b.group, self.mover
        g.hub.open_native(g)
        if not g.native:
            raise RuntimeError("chain posting requires the native notify owner")
        for _, src, *_ in reads:
            if src.handles:
                keep_sources(g, [src])
        try:
            data = prepare(m, reads, req_of)
        except Exception as error:
            data = surviving(m, reads, req_of, g, error)
        bounds = [p._vram_bounds for p in m.posters]
        lb = (_VP * len(bounds))(*[x.ctypes.data if x.size else None for x in bounds])
        nlb = np.array([x.size for x in bounds], np.int64)
        cn = (ctypes.c_char_p * len(data.names))(*[n if isinstance(n, bytes) else n.encode() for n in data.names])
        b.mailbox = None
        if pend is not None:
            if pend.ndim == 2:
                b.mailbox = pend
            else:
                b.mailbox = np.zeros((len(pend) + 1, 6), np.int64)
                b.mailbox[0, 0], b.mailbox[1:, 0] = len(pend), pend
            g.mailbox = b.mailbox
        slots = None if b.mailbox is None else np.zeros((g.requests, 2), np.uint64)
        pair, slab = self.words.take(), self.words.slab
        try:
            w, gen = pair
            ready = [(w + j, s) for j, s in enumerate((copies, fence)) if s is not None]
            if self.read_ahead and fence is not None:
                ready.pop()
                nativepost.fence_word(g.hub, b.mailbox, fence, slab, w + 1, gen)
            for at, stream in ready:
                g.hub.stream_write(stream, slab.dbase + 4 * at, gen)
            rp = (_VP * 2)(*[slab.base + 4 * at for at, _ in ready])
            want = (ctypes.c_uint32 * 2)(gen, gen)
            pfail = np.zeros(max(1, len(data.rows) * len(bounds)), np.uint8)
            h = self.lib.ap_submit_chain_checks(
                g._gp, len(ready), rp, want, len(self.bufs), self.bufs.ctypes.data, len(bounds),
                self.agents.ctypes.data, lb, nlb.ctypes.data, 1, m.device, len(data.rows), data.rows.ctypes.data,
                cn, len(self.order), self.order, loads.POST_PAR_MIN, pfail.ctypes.data,
                None if b.copies is None else b.copies.ids_read.ctypes.data,
                None if b.mailbox is None else b.mailbox.ctypes.data, self.checks.pool,
                g.requests, data.banks.ctypes.data, None if slots is None else slots.ctypes.data,
                None if failures is None else failures.ctypes.data, None)
            if not h:
                raise RuntimeError("native chain submission refused")
        except BaseException:
            self.words.give(pair)
            raise
        g.native_checks = self.checks
        g.handed()
        b.native, b.ap, b.peers, b.words, b.grants = True, h, data.peers, pair, []
        # Companion slots share the mailbox's lifetime, including a producer losing READY to expiry/close.
        g.chain_slots = slots
        b.keep = (data.rows, data.names, pfail, cn, lb, nlb, bounds, data, rp, want, reads, pend, failures)

    def grant(self, b, k, reads, read_error=False):
        if b.ap is None or b.mailbox is None:
            return False
        slots = b.group.chain_slots
        if reads is None:
            return self.lib.ap_grant_chain_checks(b.mailbox.ctypes.data, k, -2 if read_error else -1,
                                                 None, None, None, self.checks.pool, None, slots.ctypes.data) == 0
        for _, src, *_ in reads:
            if src.handles:
                keep_sources(b.group, [src])
        data = prepare(self.mover, reads, {reads[0][0]: k} if reads else {})
        cn = (ctypes.c_char_p * len(data.names))(*[n if isinstance(n, bytes) else n.encode() for n in data.names])
        pfail = np.zeros(len(data.rows) * len(self.mover.posters) + 1, np.uint8)
        grants = b.grants
        # Parent accounting consumes the same first seven tuple fields as main's grant path.
        grants.append((data.rows, data.names, pfail, cn, (data,), data.peers, reads))
        taken = self.lib.ap_grant_chain_checks(b.mailbox.ctypes.data, k, len(data.rows), data.rows.ctypes.data,
                                              cn, pfail.ctypes.data, self.checks.pool,
                                              data.banks.ctypes.data, slots.ctypes.data) == 0
        if not taken:
            grants.pop()
        return taken
