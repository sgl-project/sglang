# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Chain-only per-layer completion: local CUDA tokens and ordinary/tier failure provenance.

Words use the hub's own reservation (``notifywords.WordOwner``: the scheduler alone opens a scheduler-owned hub's
groups, the pool thread reaps them, every other thread uses the background slab); a chain group's range adds its
local ready words after its control words. Native handles, source snapshots and completion words remain owned until
QUIET; DONE itself proves all payload writes ended. Startup selects these hub methods only in a chain process, on the
hub and on its background slab. Ordinary methods and the native poster remain unchanged.
"""
import ctypes
import time
import types

import numpy as np

from atrium.mover import nic

from .notify import NotifyGroup, agent_ptr, handle_ptr
from .notifywords import WordOwner
from .tierstate import TierNotifyGroup


class _Local(ctypes.Structure):
    _fields_ = [("ready", ctypes.c_void_p), ("seq", ctypes.c_uint32), ("n", ctypes.c_uint32),
                ("generation", ctypes.c_void_p), ("pages", ctypes.c_void_p), ("expected", ctypes.c_void_p),
                ("changed_ranges", ctypes.c_uint64)]


class _Part(ctypes.Structure):
    _fields_ = [("agent", ctypes.c_void_p), ("n", ctypes.c_int), ("reqs", ctypes.c_void_p),
                ("layers", ctypes.c_void_p)]


class _Check(ctypes.Structure):
    _fields_ = [("agent", ctypes.c_void_p), ("req", ctypes.c_void_p), ("layer", ctypes.c_int),
                ("local", ctypes.c_void_p), ("want", ctypes.c_void_p), ("n", ctypes.c_int)]


class LocalRead:
    def __init__(self, group, layer, generation, pages, expected):
        self.keep = generation, pages, expected
        self.record = _Local(group.local_address(layer), group.seq, len(pages), generation.ctypes.data,
                             pages.ctypes.data, expected.ctypes.data, 0)
        self._handle = ctypes.addressof(self.record)


class _LocalAgent:
    def check_xfer_state(self, handle):
        r = handle.record
        if ctypes.c_uint32.from_address(r.ready).value < r.seq:
            return "PROC"
        generation, pages, expected = handle.keep
        bad = generation[pages] != expected
        r.changed_ranges = int(np.count_nonzero(bad & np.r_[True, ~bad[:-1]])) if len(bad) else 0
        return "ERR" if r.changed_ranges else "DONE"


LOCAL = _LocalAgent()


def generation_store():
    # PyDLL: a store of a few hundred words keeps the interpreter lock (a CDLL call gives it up, and a busy thread can
    # then hold the scheduler's reclaim for a whole switch interval)
    from .notify import native_lib
    fn = ctypes.PyDLL(native_lib()._name).an_invalidate_pages
    fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
    fn.restype = None
    return fn


def configure(hub):
    hub._open = types.MethodType(_open, hub)
    hub._seal = types.MethodType(_seal, hub)
    hub._reap_one = types.MethodType(_reap_one, hub)
    hub._py_state = types.MethodType(_py_state, hub)
    hub.scheduler_mode = types.MethodType(_scheduler_mode, hub)
    if hub._background is not None:
        configure(hub._background)
    if hub.lib is not None:
        hub.lib.an_invalidate_pages.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
        hub.lib.an_add_chain.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p,
                                         ctypes.c_int, ctypes.c_void_p, ctypes.c_int]
        hub.lib.an_enable_local()


def _py_state(self, agent, handle):
    if agent is LOCAL:
        return {"DONE": 0, "PROC": 1, "ERR": -1}[agent.check_xfer_state(handle)]
    from .notifypoll import PyPoller
    return PyPoller._py_state(self, agent, handle)


class ChainNotifyGroup(TierNotifyGroup):
    __slots__ = ("requests", "local_words", "local_records", "report_failure", "reported")

    def __init__(self, nlayers, *args, nreq=0, hub=None, **kwargs):
        from .notify import hub as process_hub
        hub = process_hub() if hub is None else hub
        self.requests, self.local_words, self.local_records = nreq, nlayers, []
        self.report_failure, self.reported = None, None
        super().__init__(nlayers, *args, nreq=2 * nreq, hub=hub, **kwargs)

    def req_failed(self, k):
        tier_failed = NotifyGroup.req_failed(self, k + self.requests)
        if tier_failed and self.report_failure is not None and (self.reported is None or k not in self.reported):
            if self.reported is None:
                self.reported = set()
            self.reported.add(k)
            self.report_failure(self, k, self.req_why(k + self.requests))
        return super().req_failed(k) or tier_failed

    ordinary_failed = NotifyGroup.req_failed

    def add_check(self, layer, agent, handle, req, local, want):
        # One load owner prepares records; cancellation/arming already waits for that owner to finish.
        # The existing seal acquisition publishes every record, with no per-check lock acquisition.
        self._checks = self._checks or []
        self._checks.append([agent, handle, layer | req << 16, int(local), tuple(map(int, want)), 0])

    def local_address(self, layer):
        return self.hub.words.base + 4 * (self.w0 + self.nlayers + 1 + (self.nreq + 3) // 4 + layer)

    def add_local(self, layer, req, generation, pages, expected):
        # Single load poster, before this layer is sealed: same immutable handle handoff as a prepared NIC read.
        h = LocalRead(self, layer, generation, pages, expected)
        self.local_records.append((req, h))
        return h

    def local_ready(self, layer, stream=None):
        address = self.local_address(layer)
        if stream is None:  # CPU mover used by acceptance traces; copies have already returned.
            ctypes.c_uint32.from_address(address).value = self.seq
        else:
            device = self.hub.words.dbase + address - self.hub.words.base
            self.hub.stream_write(stream, device, self.seq)




def _scheduler_mode(self, bind):
    """WordOwner.scheduler_mode, then the background slab it made gets the chain methods too."""
    WordOwner.scheduler_mode(self, bind)
    configure(self._background)


def _open(self, g: NotifyGroup, owned):
    """WordOwner._open with the group's local ready words after its control words. Like a flag, a local word is never
    lowered (an older group's wait may still name it); this group's seq is larger than anything stored there."""
    ncontrol = 1 + (g.nreq + 3) // 4
    nwords = g.nlayers + ncontrol + getattr(g, "local_words", 0)
    if owned:
        w0 = g.w0 = self.words.take(nwords)
        self._seq += 1
        g.seq = self._seq
        self.stats["groups"] += 1
        self.control[w0:w0 + ncontrol] = 0
    else:
        with self._mu:
            background = self._background
            if background is None:
                self.reap_locked()
                w0 = g.w0 = self.words.take(nwords)
                self._seq += 1
                g.seq = self._seq
                self.control[w0:w0 + ncontrol] = 0
                self._live[w0] = g  # the reap ring can inspect g once this lock is released
                self.stats["groups"] += 1
        if background is not None:  # scheduler startup won this group's race for the main slab
            g.hub = background
            return background._open(g, owned)
    g.generation = self.words.tokens[w0] >> 32  # (its range is g's until g is reaped: no lock needed)


def _seal(self, g: NotifyGroup, layer: int) -> None:
    """Hand the handles added since the last call to the poller, then seal ``layer`` there (-1: every layer,
    the group is closed)."""
    new = g._handles[g._sent:]
    if not g._open:
        self._start(g)
    checks = g._checks[g._csent:] if g._checks else ()
    if g.native:
        gp = g._gp
        keep, parts, records = [], [], []
        address = agent_ptr if self._status_cb is None else id
        cuts = [0] + [k for k in range(1, len(new)) if new[k][0] is not new[k - 1][0]] + [len(new)]
        for a, b in zip(cuts, cuts[1:]) if new else ():
            part = new[a:b]
            reqs = (ctypes.c_void_p * len(part))(*[handle_ptr(h) for _, h, _ in part])
            lays = (ctypes.c_int * len(part))(*[l for _, _, l in part])
            keep.extend((reqs, lays))
            parts.append(_Part(0 if part[0][0] is LOCAL else address(part[0][0]), len(part),
                               ctypes.addressof(reqs), ctypes.addressof(lays)))
        for agent, h, lw, local, want, _ in checks:
            wanted = (ctypes.c_uint64 * len(want))(*want)
            keep.append(wanted)
            records.append(_Check(address(agent), handle_ptr(h), lw, local, ctypes.addressof(wanted), len(want)))
        r = self.lib.an_add_chain(gp, len(parts), (_Part * len(parts))(*parts),
                                  len(records), (_Check * len(records))(*records), layer)
        if r != 0:
            if layer < 0:
                g._armed = False  # cancellation retries publication of the still-owned accepted handles
            raise RuntimeError(f"notify: an_add_chain -> {r}")
        g._sent, g._csent = len(g._handles), len(g._checks)
        if layer < 0:
            g._gp = None  # only a successfully published close lets the poller retire the group
        return
    g._sent, g._csent = len(g._handles), len(g._checks)
    with self._py_mu:  # (the poller's view changes in one step: a layer is never sealed before its handles count)
        for _, _, l in new:
            g._left[l & 0xFFFF] += 1
            g._term.append(0)
        for c in checks:
            g._left[c[2] & 0xFFFF] += 1
        if layer < 0:
            g._pseal[:] = True
            g._pclosed = True
        else:
            g._pseal[layer] = True
    self.py_poll()

def _reap_one(self, w0: int, g) -> bool:
    """WordOwner._reap_one returning the group's local ready words with its range."""
    if g.native and self.scheduler_owned and not self.lib.an_retire_generation(self.words.gen_base + 8 * w0,
                                                                                g.generation):
        return False
    handles = g._handles + g._checks if g._checks else g._handles
    for agent, h, *_ in (handles if nic.RELEASE is None else nic.native_first([x[:2] for x in handles])):
        if not self._release(agent, h):
            self._defer(agent, h)
    g._handles, g._checks = [], ()
    g.peer_handles = None
    g.mailbox = None
    if not g.t_done:
        g.t_done = time.monotonic()
    g.final = int(self.control[w0])
    if g.rfail is not None:
        g._rfinal = g.rfail.copy()
    del self._live[w0]
    self.words.give(w0, g.nlayers + 1 + (g.nreq + 3) // 4 + getattr(g, "local_words", 0))
    return True
