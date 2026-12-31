# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Prepared peer sources for the selected chain poster; main's mailbox and origin fields stay unchanged.

The ninth prepared word names immutable source-bank bytes. Word seven names immutable int64
[count, begin, end, ...] coverage intervals from the separately owned adoption receipt.
This module does not adopt pages or enable the combined runtime.
"""
import ctypes

import numpy as np

from . import earlygrant
from .chainchecks import NativeChainGroup
from .chainnative import ChainPoster, prepare
from .notify import NOT_SUPPORTED, WAIT_FLUSH, WAIT_GEQ
from .peerhandles import keep_sources


class Prepared(earlygrant.Prepared):
    def __new__(cls, poster, plan, *, owned=None, sources=None):
        resume = 0 if plan is None else plan.resume_pages
        slot = np.zeros(9, np.int64)
        sources = (() if plan is None else plan.sources) if sources is None else sources
        reads = [(plan.ref, src, earlygrant.Positions(src)) for src in sources]
        try:
            data = prepare(poster.mover, reads, {r[0]: 0 for r in reads})
            parts = np.zeros((len(data.rows), 12), np.int64)
            parts[:, :11], parts[:, 11] = data.rows, data.rows[:, 1]
            cn = (ctypes.c_char_p * len(data.names))(*[n if isinstance(n, bytes) else n.encode() for n in data.names])
            pfail = np.zeros(len(parts) * len(poster.mover.posters) + 1, np.uint8)
            names, keep, peers, banks = data.names, data.keep, data.peers, data.banks
            count = len(parts) if plan is not None else -1
        except Exception:  # preparation failure uses the existing native request failure, with no worker callback
            parts, names, keep, peers, cn = np.zeros((0, 12), np.int64), (), (), frozenset(), None
            pfail, banks, count = np.zeros(1, np.uint8), np.zeros(0, np.uint8), -2
        bundle = (parts, names, pfail, cn, (keep, plan, slot, slot.ctypes.data, banks, owned), peers, reads)
        poster.lib.ap_prepare_chain(slot.ctypes.data, count, parts.ctypes.data, cn, pfail.ctypes.data,
                                    poster.checks.pool, resume, banks.ctypes.data, None if owned is None else owned.ctypes.data)
        return tuple.__new__(cls, bundle)


class NeedGroup(NativeChainGroup):
    """Main's first-wait NEED operation, returning to the chain group's two-bank verdict implementation."""
    __slots__ = ()

    def wait_layer(self, stream, layer, flush=True):
        self.__class__ = NativeChainGroup
        h = self.hub
        if h.gpu_wait:
            flags = WAIT_FLUSH if flush and h.flush else 0
            result = h.lib.an_stream_wait_need(stream, self.flag_addr(layer), self.seq,
                                               WAIT_GEQ | flags, self.mailbox.ctypes.data)
            if result == NOT_SUPPORTED and flags:
                h.flush, h.why_wait = False, "no FLUSH flag on this device: plain cuStreamWaitValue32"
                result = h.stream_wait(stream, self.flag_addr(layer), self.seq, WAIT_GEQ)
            if result == 0:
                return
            h.gpu_wait, h.why_wait = False, f"cuStreamWaitValue32: CUresult {result}: waits on the calling thread"
        else:
            h.lib.ap_need(self.mailbox.ctypes.data)
        self.wait_layer_cpu(layer)


class Picks(earlygrant.Picks):
    def late(self, rid, prepared):
        if prepared is None:
            prepared = self.core.poster.short
        elif (drains := self.core.poster.mover._draining_peers) and not drains.isdisjoint(prepared[5]):
            prepared = self.core.poster.short  # (pool thread, the drains' owner: nicdrain.py)
        _, dev, n, ids, *_ = self.jobs[rid]
        poster, b = self.core.poster, self.b
        bundle, grants = prepared.bundle, b.grants
        grants.append(bundle)
        keep_sources(b.group, (r[1] for r in bundle[6]))
        taken = poster.lib.ap_grant_prepared_chain(b.mailbox.ctypes.data, self.k[rid], prepared.ptr,
                                                  ids.ptr, dev, n) == 0
        if not taken:
            grants.pop()
        ok = prepared.resume_pages >= dev + n and prepared.slot[1] >= 0
        self.core.gstats["pick_granted" if ok and taken else "pick_short_late" if taken else "pick_too_late"] += 1
        if ok and taken and self.core.check is not None:
            self.core.check.planned(self.core._reads({rid: (prepared.plan, dev, n, ids)}, lambda x: x))
        return taken, ok


class Poster(ChainPoster):
    """Startup-selected EARLY variant; callers still own decoder and capability selection."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        ptr = ctypes.c_void_p
        self.lib.an_stream_wait_need.argtypes = [ptr, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint, ptr]
        self.lib.an_stream_wait_need.restype = ctypes.c_int
        self.early_lib, self.pick_class = self.lib, Picks
        self.bind, self.short = earlygrant.binder(), Prepared(self, None)

    def start(self, b, reads, req_of, copies, fence, pend=None, failures=None):
        if self.mover._draining_peers:  # (names resolved at the PLAN, maybe before a drain began: nicdrain.py)
            self.mover._refuse_draining(b.grants)
        early = b.grants
        super().start(b, reads, req_of, copies, fence, pend, failures)
        if pend is not None:
            b.grants = early
            if pend[-1, 1]:
                b.group.__class__ = NeedGroup

    def end(self, core, b):
        for bundle in b.grants:
            keep_sources(b.group, (r[1] for r in bundle[6]))
        return super().end(core, b)
