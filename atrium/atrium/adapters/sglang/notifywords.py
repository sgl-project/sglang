# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Host word slabs for the native notify poller, and their generations, retained until every writer has retired.

A group's token (that of its first word, where every writer looks) packs its generation, retiring bit and external
writer count. The native poller owns its words through QUIET. In native scheduler mode only the scheduler allocates,
exceptional writers (a cancel, a refusal, a request's failure) reserve a count atomically with no lock, and the pool
thread's reap marks the token retiring, defers reuse while a writer remains, then advances the generation before it
returns the range through a deque. Otherwise every writer holds the hub's lock, as reap does: the generation is then
advanced with a plain store. Every hub the native thread may use is kept for the process (``_NATIVE_HELD``).
"""
import collections
import ctypes
import time
from typing import List

import numpy as np

from atrium.mover import nic

from .agentlock import NO_LOCK, agent_lock
from .notifypoll import CANCELLED, QUIET

#: NIXL status call signature (tests install a Python one)
STATUS_FN = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p)
#: NIXL post call signature (agent, handle, extra parameters; tests install a Python one)
POST_FN = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)
#: Held for the process: the notify thread is process-wide and outlives any owner. Each native hub (its words, its
#: control words, its status and post entries and, through its reaper, every group not yet quiet: stamps, mailbox,
#: trace rows), since the thread writes or calls them until QUIET, and a replaced entry may still be in a call. The
#: thread also runs through the interpreter's teardown, so the list has one reference that is never dropped.
_NATIVE_HELD: List[object] = []
ctypes.pythonapi.Py_IncRef(ctypes.py_object(_NATIVE_HELD))


class _Words:
    """A slab of 32-bit words in pinned host memory (device-mapped under unified addressing), handed out in runs."""

    def __init__(self, n: int, pinned: bool):
        self.n = int(n)
        self._keep = None
        if pinned:
            from cuda.bindings import runtime as rt

            err, ptr = rt.cudaHostAlloc(4 * self.n, rt.cudaHostAllocPortable | rt.cudaHostAllocMapped)
            if err != rt.cudaError_t.cudaSuccess:
                raise RuntimeError(f"cudaHostAlloc {4 * self.n} B: {err}")
            self.base = int(ptr)
            err, dptr = rt.cudaHostGetDevicePointer(self.base, 0)
            self.dbase = int(dptr) if err == rt.cudaError_t.cudaSuccess else self.base
        else:
            self._keep = (ctypes.c_uint32 * self.n)()
            self.base = ctypes.addressof(self._keep)
            self.dbase = self.base
        self.arr = np.ctypeslib.as_array((ctypes.c_uint32 * self.n).from_address(self.base))
        self.arr[:] = 0
        self.generations = np.full(self.n, 1 << 32, np.uint64)
        #: word a's token is at gen_base + 8 * a; tokens reads one as an int (no per-call ctypes or numpy object)
        self.gen_base, self.tokens = self.generations.ctypes.data, memoryview(self.generations)
        self.advance = None  # scheduler mode: token changes are atomic release stores (``an_advance_generation``)
        self.returned = None  # native mode: pool -> scheduler publication queue
        self._free: List[tuple] = [(0, self.n)]  # (start, length), coalesced lazily

    def take(self, k: int) -> int:
        returned = self.returned
        if returned:  # (only the scheduler pops: a non-empty deque stays non-empty until it does)
            free = self._free
            while returned:
                free.append(returned.popleft())
        for i, (a, n) in enumerate(self._free):
            if n >= k:
                if n == k:
                    self._free.pop(i)
                else:
                    self._free[i] = (a + k, n - k)
                return a
        self._free.sort()
        merged: List[tuple] = []
        for a, n in self._free:
            if merged and merged[-1][0] + merged[-1][1] == a:
                merged[-1] = (merged[-1][0], merged[-1][1] + n)
            else:
                merged.append((a, n))
        self._free = merged
        for i, (a, n) in enumerate(self._free):
            if n >= k:
                if n == k:
                    self._free.pop(i)
                else:
                    self._free[i] = (a + k, n - k)
                return a
        raise MemoryError(f"notify words: no run of {k} free")

    def give(self, a: int, k: int) -> None:
        if self.advance is None:  # (the hub's lock held, as by every writer of this slab)
            self.tokens[a] = ((self.tokens[a] >> 32) + 1) << 32
        else:
            self.advance(self.gen_base + 8 * a, 1)
        (self._free if self.returned is None else self.returned).append((a, k))


class WordOwner:
    """``NotifyHub``'s ownership of word ranges: opening, cancelling and reaping groups. In scheduler mode
    (``scheduler_mode``, the native poster's startup) the scheduler alone opens groups, with no lock; the pool thread
    reaps them (``reap_round``); a background slab serves every other thread's groups (peer probes)."""

    def release_off_python(self) -> bool:
        """Every STRICT agent's handle release goes to the notify thread from here on (``nic.RELEASE``): NIXL's binding
        of releaseXferReq waits for the agent's mutex holding the interpreter lock. False: no native release entry."""
        if not self.native or not self.lib.an_release_ready():
            return False
        self.lib.an_release_later.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
        self.lib.an_release_later.restype = ctypes.c_int
        from .notify import agent_ptr, handle_ptr

        self._release_ptrs = (agent_ptr if self._status_cb is None else id, handle_ptr)  # (tests' agents: their ids)
        nic.RELEASE = self.release_later
        return True

    def release_later(self, pairs: list) -> list:
        """``nic.RELEASE``: the pairs of STRICT agents (no Python lock: ``agent_lock``) go to the notify thread,
        marked released (their finalizer must not release them again); the rest, or all when the queue refuses
        them, are returned for the caller to release."""
        take, rest = [], []
        for a, h in pairs:
            (take if agent_lock(a) is NO_LOCK else rest).append((a, h))
        n = len(take)
        if n:
            ptr, hptr = self._release_ptrs
            agents = (ctypes.c_void_p * n)(*[ptr(a) for a, _ in take])
            reqs = (ctypes.c_void_p * n)(*[hptr(h) for _, h in take])
            if self.lib.an_release_later(n, agents, reqs):
                return pairs
            for _, h in take:
                if hasattr(h, "_released"):
                    h._released = True
        self.stats["release_native"] = self.stats.get("release_native", 0) + n
        return rest

    def scheduler_mode(self, bind):
        """The native poster's startup, on the scheduler thread: from here the scheduler alone opens this hub's
        groups (``bind``: its stream entry points resolved now, so that no engine hook enters the loader)."""
        if not self.native:
            raise RuntimeError("native scheduler requires native notification")
        if bind and self.lib.an_stream_boot():
            raise RuntimeError("native scheduler requires CUDA stream memory operations")
        if self._background is None:
            self._background = type(self)(words=self.words.n, pinned=self.pinned, _runtime=self)
        self._stream_ready = self._stream_ready or bool(bind)
        if self.words.returned is None:
            with self._mu:
                self._ring.extend(self._live.values())
                self.words.advance, self.words.returned = self.lib.an_advance_generation, collections.deque()
                self.scheduler_owned = True

    def _open(self, g, owned):
        """Assign the words and sequence number of a new group. The scheduler's own groups take no lock: the
        pool thread learns of them through ``_new_groups`` (``NotifyGroup``) and returns their words through
        ``_Words.returned``."""
        ncontrol = 1 + (g.nreq + 3) // 4
        # flag words keep the last seq stored (never reset: a wait of an older group may still be queued on a stream
        # and must stay satisfied); the new seq is larger by construction. The status word (and the request bytes
        # after it) must read 0 before a reap can see the group (under _mu, or before ``_new_groups`` names it).
        if owned:
            w0 = g.w0 = self.words.take(g.nlayers + ncontrol)
            self._seq += 1
            g.seq = self._seq
            self.stats["groups"] += 1
            self.control[w0:w0 + ncontrol] = 0
        else:
            with self._mu:
                background = self._background
                if background is None:
                    self.reap_locked()
                    w0 = g.w0 = self.words.take(g.nlayers + ncontrol)
                    self._seq += 1
                    g.seq = self._seq
                    self.control[w0:w0 + ncontrol] = 0
                    self._live[w0] = g  # the reap ring can inspect g once this lock is released
                    self.stats["groups"] += 1
            if background is not None:  # scheduler startup won this probe's race for the main slab
                g.hub = background
                return background._open(g, owned)
        g.generation = self.words.tokens[w0] >> 32  # (its range is g's until g is reaped: no lock needed)

    def _cancel(self, g) -> None:
        if g.native and self.scheduler_owned:
            r = self.lib.an_cancel_generation(self.control_base + 4 * g.w0,
                        self.words.gen_base + 8 * g.w0, g.generation)
            self.stats["late_writes_dropped"] += r == 0xFFFFFFFF
        elif g.native:
            with self._mu:
                if not self.owns_words(g):
                    return
                r = self.lib.an_cancel(self.control_base + 4 * g.w0)
                if r & 0xFF == CANCELLED and not self.at_quiet:
                    self.words.arr[g.w0:g.w0 + g.nlayers] = g.seq
        else:
            with self._py_mu:  # (a pass that ends the group between the check and the store would lose its QUIET)
                # after reap the words are another group's (its generation moved on); membership in the Python
                # poller retains this range until the poller's last write, including this cancellation
                if not self.owns_words(g) or g not in self._py:
                    return
                if int(self.control[g.w0]) & 0xFF == 0:
                    self.control[g.w0] = CANCELLED
            self.py_poll()

    def reap(self) -> int:
        """Release the handles and words of every quiet group (its background slab's too); returns how many."""
        background = self._background
        n = 0
        if background is not None:
            if background._py:
                background.py_poll()
            n = background.reap()
        with self._mu:
            return n + self.reap_locked()

    def reap_round(self) -> int:
        """The pool thread's reap, once per round, of a scheduler-owned hub (the scheduler never reaps; only this
        caller pops or turns ``_ring``): the groups in open order from the first one, while they are quiet, and one
        more group in turn when the first is not, so a round never scans every live group. A round with nothing to
        reap takes no lock and makes no native call. Returns how many groups it reaped."""
        n = 0
        background = self._background
        if background is not None and (background._live or background._unreleased):
            n = background.reap()  # (startup and peer probes only)
        ring, live, status = self._ring, self._live, self.control_u32
        if not (self._new_groups or self._unreleased):
            if not ring:
                return n
            g = ring[0]
            if not status[g.w0] & QUIET and live.get(g.w0) is g:
                ring.rotate(-1)  # (the next round looks at the next group)
                return n
        k = 0
        with self._mu:
            self._drain_groups()
            if self._unreleased:
                self._release_late()
            while ring:
                g = ring[0]
                if live.get(g.w0) is not g:  # (reaped by a full ``reap``)
                    ring.popleft()
                elif status[g.w0] & QUIET and self._reap_one(g.w0, g):
                    ring.popleft()
                    k += 1
                else:
                    ring.rotate(-1)
                    break
            self.stats["reaped"] += k
        return n + k

    def reap_locked(self) -> int:
        """Release the handles and words of quiet groups (returns how many groups). A release a fenced agent refuses
        is kept (the handle stays allocated in the agent) and done at a later reap, once the agent takes calls."""
        self._drain_groups()
        if self._unreleased:
            self._release_late()
        n = 0
        for w0, g in list(self._live.items()):
            if not int(self.control[w0]) & QUIET or g in self._py:
                continue  # (a Python-polled group: once the poller's last pass took it out of _py)
            n += self._reap_one(w0, g)
        self.stats["reaped"] += n
        return n

    def _release_late(self) -> None:
        kept = [(a, h) for a, h in nic.native_first(self._unreleased) if not self._release(a, h)]
        self.stats["release_late"] = self.stats.get("release_late", 0) + len(self._unreleased) - len(kept)
        self._unreleased = kept

    def _reap_one(self, w0: int, g) -> bool:
        """Quiet group ``g`` (under ``_mu``): its handles released, its words back (False: not yet, an exceptional
        external writer still owns its range; never waited for). Only a scheduler-owned hub has writers that take no
        lock, so only there is the range retired against them."""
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
        self.words.give(w0, g.nlayers + 1 + (g.nreq + 3) // 4)
        return True

    def live(self) -> int:
        n = 0 if self._background is None else self._background.live()
        with self._mu:
            self._drain_groups()
            return n + len(self._live)

    def _drain_groups(self):
        new = self._new_groups
        while new:  # (only the reaper pops, under _mu)
            g = new.popleft()
            self._live[g.w0] = g
            self._ring.append(g)

    def owns_words(self, g):
        """Caller holds _mu, or the poller owns g through its final write."""
        if self.words.tokens[g.w0] >> 32 == g.generation:
            return True
        self.stats["late_writes_dropped"] += 1
        return False

    def fail_request(self, g, req):
        if self.scheduler_owned:
            written = self.lib.an_fail_request_generation(g.rfail.ctypes.data + req,
                                                          self.words.gen_base + 8 * g.w0, g.generation)
            self.stats["late_writes_dropped"] += not written
            return
        with self._mu:
            if self.owns_words(g):
                g.rfail[req] = 1

    def _refuse_native(self, g):
        """An unsubmitted scheduler group needs no Python fallback, even after runtime verification failed."""
        g.native = g._armed = True  # reap must retain the writer token as soon as QUIET can become visible
        g._sealed[:] = True
        self.lib.an_refuse_generation(self.words.base + 4 * g.w0,
                                      self.control_base + 4 * g.w0, g.nlayers, g.seq,
                                      self.words.gen_base + 8 * g.w0, g.generation)


def _have_cuda() -> bool:
    try:
        from cuda.bindings import runtime as rt

        err, n = rt.cudaGetDeviceCount()
        return err == rt.cudaError_t.cudaSuccess and n > 0
    except Exception:  # noqa: BLE001
        return False
