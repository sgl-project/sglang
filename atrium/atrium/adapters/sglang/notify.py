# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Completion of a set of transfers, made visible to the GPU per layer (``NotifyGroup``).

A load into an engine's pages is many NIXL transfers, each filling one layer's pages. The forward must not read a
layer before its bytes landed, and the scheduler thread must not wait for them. A ``NotifyGroup`` holds the handles,
tagged by layer, and one 32-bit flag word per layer in pinned host memory; a native thread (``_notify.c``: no
interpreter lock, no CUDA call) polls the handles and stores the group's sequence number into a layer's flag once the
layer's transfers completed. ``wait_layer(stream, layer)`` enqueues ``cuStreamWaitValue32(flag >= seq)`` with the
FLUSH flag (remote writes that reached the device before the wait is satisfied are visible to the work after it) on
the consumer's stream: the GPU waits, not a thread.

States (``state()``): "pending", "done", "failed" (a transfer failed), "deadline", "cancelled". On every state but
done the thread stores all flags at once (no GPU wait is left hanging) and the pages hold garbage: the consumer reads
``state()`` before it commits the batch. A group made with ``nreq`` requests narrows a failed transfer to its request
(``reserve(..., req)``, ``req_failed``): its pages hold garbage, the others' are right, the group is not failed (a
failed transfer ends its layer as a landed one does); at the deadline every request with a transfer still in flight
fails. ``quiet``: every handle has reached a final state, so nothing can still write
the pages: only then may the pages, the words or the handles be reused (``NotifyHub.reap`` releases the handles and
words of quiet groups).

Post-read checks (``add_check``, a group with ``nreq``): one more handle per checked request, prepared, posted by the
poller after that request's reads landed; a word read unlike the granted one marks the request (``_notify.c``). Its
layer's flag waits for it: once the forward is past its waits the request's byte is final, and no caller waits.

When the native thread cannot be used (no compiler, a build directory that cannot be written, libnixl symbol
missing, ``ATRIUM_NOTIFY_NATIVE=0``, or its status call disagrees with the binding's on a real transfer),
``NotifyHub.py_poll`` does the same work from the caller's thread, with the interpreter lock: same states, same
flags. It is called from three threads (the pool thread's rounds, the scheduler thread's state and CPU waits, the load
thread's seals) while the load and pool threads post on the same agents; an agent without NIXL's STRICT sync is not
thread-safe, so every call on such an agent (the Python poller's status calls and releases here, and every call of
``nicagent.NixlAgent``, whose binding is reached through ``nicagent.FencedBinding`` only) holds that agent's lock
(``agentlock``), which a connect past its time-out fences: a status the fence refuses reads as still in progress
(nothing it covers is released), a handle release it refuses is kept and done at a later reap.

A layer's flag does not wait for the layers posted after it: ``seal_layer(l)`` says no more transfers will be added
to layer ``l`` and hands what was added so far to the poller, so the flag of ``l`` goes up when its own transfers are
done while the caller is still posting the next layers (``arm`` seals every layer). The forward of a batch then
overlaps the posting and the transfers of its later layers.

A group owns its flag words and sequence number from its creation, not from ``arm``: the forward may enqueue
``wait_layer`` while another thread is still posting the group's transfers, and that wait must already name the
words the completion thread will store (an unarmed group's flags are never stored, so the GPU waits). Where the
device refuses the FLUSH flag (CUDA_ERROR_NOT_SUPPORTED: no flush of remote writes), waits go without it
(``NotifyHub.flush`` False); where it refuses stream waits altogether (stream memory operations off in the kernel
module), ``wait_layer`` waits on the calling thread (``NotifyHub.gpu_wait`` False). ``why_wait`` says which.

Fragile, and an open item: the native thread calls NIXL's C++ status method from the loaded libnixl by
its mangled name (``nixlAgent::getXferStatus``), on the ``nixlAgent*`` that ``agent_ptr`` reads out of the binding's
pybind11 object at a fixed offset. Before any real handle reaches native polling, a fresh interpreter validates
the binding's binary and layout with its own agent and loopback transfer. It never uses an inherited agent or lock.
A failed probe or a status disagreement leaves the hub on the Python poller and logs its reason and elapsed time. It
lives in this adapter, not in the shared mover, until it is rebuilt on ``atrium.mover.nicloop`` (the native NIXL
post-and-poll loop built against NIXL's headers), which keeps one native NIXL loop in atrium."""

import collections
import contextlib
import ctypes
import hashlib
import logging
import os
import subprocess
import tempfile
import threading
import time
from typing import Dict, List, Optional

import numpy as np

from atrium import prebuilt
from atrium.mover import nic

from .agentlock import NO_LOCK, AgentFenced, AgentLock, agent_lock  # noqa: F401 - (the agents' lock: also here)
from .notifypoll import CANCELLED, DEADLINE, DONE, ERRED, EXPIRED, FAILED, QUIET, PyPoller
from .notifywords import _NATIVE_HELD, POST_FN, STATUS_FN, _Words, WordOwner, _have_cuda  # noqa: F401 - (API here)
from .schedpost import wake_pipe
from .settings import NicSettings, NotifySettings, PrefillSettings

__all__ = ["AgentFenced", "AgentLock", "NotifyGroup", "NotifyHub", "WAIT_GEQ", "WAIT_FLUSH", "hub", "native_lib"]

_NAMES = {0: "pending", DONE: "done", FAILED: "failed", DEADLINE: "deadline", CANCELLED: "cancelled"}
_NAMES[EXPIRED] = "expired"  # (the watchdog, loadwatchdog.py)
#: cuStreamWaitValue32 flags (CUstreamWaitValue_flags)
WAIT_GEQ, WAIT_FLUSH = 0x0, 1 << 30
NOT_SUPPORTED = 801  # CUresult CUDA_ERROR_NOT_SUPPORTED

_LIB_LOCK = threading.Lock()
_UNLOCKED = contextlib.nullcontext()  # a scheduler-owned group's builder lock (NotifyGroup._lk): none
_LIB = None
LIB_WHY = ""


def native_lib():
    """``_notify.c`` built with the system C compiler (once per source version, into TRTLLM_ATRIUM_NATIVE_DIR, default
    ~/.cache/atrium) and loaded, or None (``LIB_WHY`` says why: e.g. a directory that cannot be written and holds no
    build of this version; the groups are then polled in Python, as the copy pacer runs its Python loop there)."""
    global _LIB, LIB_WHY
    if _LIB is not None:
        return _LIB or None
    with _LIB_LOCK:
        if _LIB is not None:
            return _LIB or None
        try:
            src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_notify.c")
            code = open(src, "rb").read()
            for name in ("../../metrics/_granttrace.h", "_earlygrant.h", "_chainpost.h", "_chainpost_api.h"):
                code += open(os.path.join(os.path.dirname(src), name), "rb").read()
            d = NicSettings.read("native_dir") or os.path.join(
                os.path.expanduser("~"), ".cache", "atrium")
            os.makedirs(d, exist_ok=True)
            name = f"atrium_notify_{hashlib.sha256(code).hexdigest()[:12]}.so"
            so = prebuilt.find(name) or os.path.join(d, name)
            if not os.path.exists(so):
                fd, tmp = tempfile.mkstemp(suffix=".so", dir=d)
                os.close(fd)
                cc = os.environ.get("CC", "cc")
                r = subprocess.run([cc, "-O2", "-shared", "-fPIC", "-pthread", "-o", tmp, src, "-ldl"],
                                   capture_output=True, text=True, timeout=120)
                if r.returncode != 0:
                    os.unlink(tmp)
                    raise RuntimeError(f"{cc} failed: {r.stderr.strip()[-400:]}")
                os.replace(tmp, so)
            L = ctypes.CDLL(so)
            L.an_start.argtypes, L.an_start.restype = [ctypes.c_char_p], ctypes.c_int
            L.an_open.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int64,
                                  ctypes.c_void_p, ctypes.c_int]
            L.an_open.restype = ctypes.c_void_p
            L.an_open_generation.argtypes = [*L.an_open.argtypes, ctypes.c_void_p, ctypes.c_uint64]
            L.an_open_generation.restype = ctypes.c_void_p
            for name in ("an_cancel_generation", "an_fail_request_generation"):
                fn = getattr(L, name)
                fn.argtypes, fn.restype = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64], ctypes.c_uint32
            L.an_refuse_generation.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
                                               ctypes.c_uint32, ctypes.c_void_p, ctypes.c_uint64]
            L.an_refuse_generation.restype = ctypes.c_uint32
            L.an_retire_generation.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
            L.an_retire_generation.restype = ctypes.c_int
            L.an_advance_generation.argtypes, L.an_advance_generation.restype = [ctypes.c_void_p, ctypes.c_int], None
            L.an_stream_boot.restype = ctypes.c_int
            for name in ("an_stream_wait_ready", "an_stream_write_ready"):
                fn = getattr(L, name)
                fn.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint]
                fn.restype = ctypes.c_int
            L.an_late_writes_dropped.restype = ctypes.c_uint64
            L.an_add.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
                                 ctypes.c_int]
            L.an_add.restype = ctypes.c_int
            L.an_cancel.argtypes, L.an_cancel.restype = [ctypes.c_void_p], ctypes.c_uint32
            L.an_set_status_fn.argtypes = [ctypes.c_void_p]
            L.an_set_failure_stage.argtypes = [ctypes.c_int]
            L.an_set_failure_identity.argtypes, L.an_set_failure_identity.restype = [ctypes.c_char_p] * 2, None
            L.an_load_errors.restype = ctypes.c_uint64
            L.an_checks_unquiet.restype = ctypes.c_uint64
            L.an_reads_unquiet.restype = ctypes.c_uint64
            L.an_set_poll_us.argtypes = [ctypes.c_int64]
            L.an_set_release_at_quiet.argtypes = [ctypes.c_int]
            L.an_set_done_fd.argtypes = [ctypes.c_int]
            L.an_status_of.argtypes, L.an_status_of.restype = [ctypes.c_void_p, ctypes.c_void_p], ctypes.c_int
            L.an_stats.argtypes = [ctypes.POINTER(ctypes.c_uint64)]
            L.an_stream_wait.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint]
            L.an_stream_wait.restype = ctypes.c_int
            L.an_running.restype = ctypes.c_int
            L.an_add_check.argtypes, L.an_add_check.restype = [ctypes.c_void_p] * 3 + [
                ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int], ctypes.c_int
            L.an_set_post_fn.argtypes, L.an_post_of.argtypes = [ctypes.c_void_p], [ctypes.c_void_p] * 2  # (int results)
            L.an_check_stats.argtypes = [ctypes.POINTER(ctypes.c_uint64)]
            L.an_set_failure_fd.argtypes = L.an_set_notfound_quiet.argtypes = [ctypes.c_int]
            try:
                mod = nic.nixl_module()  # (the module this process's agents use: NicAgent's default)
            except Exception:  # noqa: BLE001 - (no NIXL here, or it fails to load: NOT_FOUND counts as may-have-sent)
                mod = None
            L.an_set_notfound_quiet(int(nic.notfound_quiet(mod)))
            _LIB = L
            LIB_WHY = f"native ({so})"
            return L
        except Exception as exc:  # noqa: BLE001 - the Python poller does the same work
            _LIB = False
            LIB_WHY = f"no native notify ({exc!r})"
            return None


REQ_READ, REQ_MOVED, REQ_UNCHECKED = 1, 2, 3
REQ_EXPIRED, REQ_SHORT, REQ_POST = 4, 5, 6

PROBE_TIMEOUT_S = 30.0
log = logging.getLogger(__name__)


def agent_ptr(nixl_agent) -> int:
    """The ``nixlAgent*`` inside a Python ``nixl_agent`` (its ``agent`` attribute, a pybind11 instance whose simple
    layout keeps the value pointer right after the object header). Checked by ``NotifyHub.verify`` on a real handle."""
    obj = nixl_agent.agent
    return ctypes.c_void_p.from_address(id(obj) + 2 * ctypes.sizeof(ctypes.c_void_p)).value


def handle_ptr(h) -> int:
    """A NIXL transfer handle as the raw ``nixlXferReqH*`` (the binding's handle objects carry it as ``_handle``)."""
    return int(getattr(h, "_handle", h))


def libnixl_path() -> str:
    """The libnixl.so the process loaded (/proc/self/maps), else ''."""
    try:
        for line in open("/proc/self/maps"):
            p = line.split()[-1] if line.strip() else ""
            if p.endswith("/libnixl.so") or "/libnixl.so." in p:
                return p
    except OSError:
        pass
    return ""


class NotifyGroup:
    """One set of transfers whose completion the GPU waits for, per layer (module doc): ``NotifyHub.group(n)``, or
    ``NotifyGroup(n)`` on the process's hub."""

    __slots__ = ("hub", "nlayers", "deadline_s", "seq", "w0", "_handles", "_armed", "_term", "_left", "_t0", "native",
                 "t_arm", "t_done", "nbytes", "tag", "_sent", "_sealed", "_gp", "_open", "_pseal", "_pclosed",
                 "grant_trace", "_lk", "stamps", "read_epochs", "peer_handles", "final", "nreq", "rfail", "_rfinal", "req_of",
                 "mailbox", "_checks", "_csent", "native_checks", "generation")

    def __init__(self, nlayers: int, deadline_s: float = 30.0, tag=None, hub: Optional["NotifyHub"] = None,
                 stamps: bool = False, nreq: int = 0, *, background: bool = False):
        self.hub = hub if hub is not None else _process_hub()
        self.nlayers = int(nlayers)
        self.nreq = int(nreq)  # per-request failure (module doc): one byte per request after the status word
        self.req_of = None  # (the poster's) request -> its index in [0, nreq)
        self.deadline_s = float(deadline_s)
        # A scheduler-owned group has one builder (the scheduler); posting and cancellation live in native atomics.
        owned = not background and self.hub.scheduler_owned
        self._lk = _UNLOCKED if owned else threading.Lock()  # add / seal against a cancel from another thread
        #: per layer, the time.monotonic_ns() at which its flag was stored (0: not yet); None unless asked for
        self.stamps = np.zeros(self.nlayers, np.int64) if stamps else None
        self._handles: List[tuple] = []  # (agent wrapper, handle, layer)
        #: post-read checks [agent wrapper, handle, layer word, local address, words wanted, Python poller state]
        self._checks, self._csent = (), 0
        self._armed = False  # every layer sealed: nothing more may be added
        self._sent = 0  # handles already handed to the poller
        self._sealed = np.zeros(self.nlayers, bool)
        self._open = False  # handed to a poller (at the first seal)
        self._gp = None  # the completion thread's group, while it may still be given handles
        self._term: List[int] = []  # Python poller, per handed handle: 0 in flight, 1 success, 2 error
        self._left: Optional[np.ndarray] = None  # Python poller, per layer: handles not yet successful
        self._pseal: Optional[np.ndarray] = None  # Python poller, per layer: sealed
        self._pclosed = False
        self._t0 = 0.0
        self.native = False
        self.t_arm = 0.0
        self.t_done = 0.0
        self.nbytes = 0
        self.tag = tag
        self.peer_handles = None
        self.grant_trace = None  # diagnostic row pointers, retained through QUIET
        self.mailbox = None  # native grant deadlines: the notify thread observes this allocation until QUIET
        self.native_checks = None  # registered native scratch is kept beyond the posting job, until this group ends
        self.final: Optional[int] = None  # its status word as it was when its words were reaped (given to others)
        self.read_epochs = ()  # physical owners and the epochs granted for this group's source bytes
        #: first slot (flags start at w0, status at w0 in the host control array) and sequence number, fixed here: a wait
        #: enqueued before ``arm`` names the same words and value as one enqueued after
        self.hub._open(self, owned)
        self.rfail, self._rfinal = None, None  # (``_rfinal``: the bytes as they were when its words were reaped)
        if self.nreq:
            a = self.w0 + 1
            self.rfail = self.hub.control[a: a + (self.nreq + 3) // 4].view(np.uint8)[: self.nreq]
        if owned:
            self.hub._new_groups.append(self)  # fully initialized before the pool can inspect it

    # -------------------------------------------------------------- building
    def add(self, layer: int, agent, handle, nbytes: int = 0) -> None:
        """A transfer that fills (part of) ``layer``, already posted: ``agent`` is the ``nixl_agent`` that posted it.
        A poster that must own its transfer from the post on reserves the entry first (``reserve`` / ``bind``)."""
        self.bind(self.reserve(layer, agent, nbytes), handle)

    def reserve(self, layer: int, agent, nbytes: int = 0, req: int = 0) -> list:
        """The entry of a transfer about to be posted into ``layer`` by ``agent``: in the group before the post, so
        that nothing of the group is allocated after it; ``bind`` gives it its handle as the first thing after the
        post, ``unreserve`` takes it back when the post fails. An entry is never handed on unbound: the linker seals
        and cancels a group only once its loads stopped posting (``linker``: a cancel waits for the batch's arm).
        ``req``: the index of the request it reads for (a group made with ``nreq``)."""
        if not 0 <= int(layer) < self.nlayers:
            raise ValueError(f"layer {layer} outside [0, {self.nlayers})")
        if req and not 0 <= req < self.nreq:
            raise ValueError(f"request {req} outside [0, {self.nreq})")
        ent = [agent, None, int(layer) | req << 16]  # (the pollers' layer word: its request above bit 16)
        with self._lk:
            if self._armed:
                raise RuntimeError("notify group already armed")
            if self._sealed[int(layer)]:
                raise RuntimeError(f"notify layer {layer} already sealed")
            self._handles.append(ent)
            self.nbytes += int(nbytes)
        return ent

    def bind(self, ent: list, handle) -> None:
        """Reserved entry ``ent``'s transfer was posted: its handle (the group owns the transfer from here)."""
        ent[1] = handle
        h = self.hub._runtime
        if h.native and not h.verified and h._status_cb is None:
            with h._verify_lock:
                if h.native and not h.verified:
                    h.verified = h.verify(ent[0], handle)

    def add_check(self, layer: int, agent, handle, req: int, local: int, want) -> None:
        """Request ``req``'s post-read check in ``layer``: ``handle`` a READ ``agent`` prepared, not posted, of
        len(want) 8-byte words into registered memory at ``local`` that must then hold ``want``; the group frees it."""
        if not (self.nreq and 0 <= req < self.nreq and 0 <= int(layer) < self.nlayers):
            raise ValueError(f"check of request {req} in layer {layer}: outside the group")
        with self._lk:
            if self._armed or self._sealed[int(layer)]:
                raise RuntimeError(f"notify layer {layer} already sealed")
            self._checks = self._checks or []
            self._checks.append([agent, handle, int(layer) | req << 16, int(local), tuple(map(int, want)), 0])

    def req_why(self, k: int) -> int:
        """Request ``k``'s first cause (REQ_*; 0: its reads are right), a field read, no poll."""
        r, f = self.rfail[k], self._rfinal
        return int(r if f is None else f[k])

    def unreserve(self, ent: list, nbytes: int = 0) -> bool:
        """Reserved entry ``ent`` whose post failed or never came: out of the group again (True). An entry that holds a
        handle stays, whatever its poster reported: its transfer was posted (False)."""
        if ent[1] is not None:  # (every poster stopped: a handle is not bound from here on)
            return False
        with self._lk:
            for k in range(len(self._handles) - 1, self._sent - 1, -1):
                if self._handles[k] is ent:
                    del self._handles[k]
                    self.nbytes -= int(nbytes)
                    return True
        return False

    def seal_layer(self, layer: int) -> None:
        """No more transfers will be added to ``layer``: what was added so far (to any layer) goes to the poller,
        and the layer's flag goes up once its own transfers are done, whatever is added to other layers later."""
        with self._lk:
            if self._armed or self._sealed[int(layer)]:
                return
            self._sealed[int(layer)] = True
            self.hub._seal(self, int(layer))

    def arm(self) -> None:
        """Seal every layer: the group is complete. Call once, after every ``add``."""
        with self._lk:
            if self._armed:
                return
            self._armed = True
            self._sealed[:] = True
            self.hub._seal(self, -1)

    seal = arm  # the linker's name for it

    def handed(self) -> None:
        """The native poster took the group (``nativepost``): it seals and closes it from here on, so nothing of this
        process does (``arm`` and ``seal_layer`` are no-ops; ``cancel`` only claims its status, which stops the
        poster)."""
        with self._lk:
            self._armed = True
            self._sealed[:] = True
            self._gp = None

    # -------------------------------------------------------------- consumer
    def flag_addr(self, layer: int) -> int:
        return self.hub.words.dbase + 4 * (self.w0 + int(layer))

    def wait_layer(self, stream: int, layer: int, flush: bool = True) -> None:
        """Enqueue on ``stream`` a GPU wait until ``layer``'s bytes landed (or the group ended in another state).
        Where the driver has no stream waits, this thread waits instead."""
        h = self.hub
        if h.gpu_wait:
            fl = WAIT_FLUSH if flush and h.flush else 0
            r = h.stream_wait(stream, self.flag_addr(layer), self.seq, WAIT_GEQ | fl)
            if r == NOT_SUPPORTED and fl:  # a device without a flush of remote writes: the plain wait
                h.flush, h.why_wait = False, "no FLUSH flag on this device: plain cuStreamWaitValue32"
                r = h.stream_wait(stream, self.flag_addr(layer), self.seq, WAIT_GEQ)
            if r == 0:
                return
            h.gpu_wait, h.why_wait = False, f"cuStreamWaitValue32: CUresult {r}: waits on the calling thread"
        if h.scheduler_owned:
            raise RuntimeError(f"native scheduler requires GPU stream waits: {h.why_wait}")
        self.wait_layer_cpu(layer)

    def wait_layer_cpu(self, layer: int, poll_s: float = 20e-6) -> bool:
        """Block until ``layer``'s flag is stored (any final state stores it); False after deadline + 5 s without."""
        t_end = time.monotonic() + self.deadline_s + 5.0
        while not self.layer_ready(layer):
            if self._open and not self.native:
                self.hub.py_poll()
            if time.monotonic() >= t_end:
                return False
            time.sleep(poll_s)
        return True

    def layer_ready(self, layer: int) -> bool:
        """CPU view of a layer's flag (tests, diagnostics)."""
        return int(self.hub.words.arr[self.w0 + int(layer)]) >= self.seq > 0

    def raw_status(self) -> int:
        if self.w0 < 0:
            return 0
        v, f = int(self.hub.control[self.w0]), self.final  # (the word first: a reap sets final first)
        return v if f is None else f

    def state(self) -> str:
        if not self._open:
            return "pending"
        if not self.native:
            self.hub.py_poll()
        return _NAMES.get(self.raw_status() & 0xFF, "pending")

    @property
    def quiet(self) -> bool:
        return bool(self.raw_status() & QUIET)
    expired = property(lambda self: self.raw_status() & 0xFF == EXPIRED)  # (the watchdog's: every flag stored)

    def done(self) -> bool:
        return self.state() == "done"
    erred = property(lambda self: bool(self.raw_status() & ERRED))  # (read once quiet: a handle ended in error)

    @property
    def polled(self) -> bool:  # followed by the Python poller: it moves only when polled (``state``)
        return self._open and not self.native

    @property
    def failed(self) -> bool:  # (a read, no poll; with ``quiet_release`` set before any flag of the group is stored)
        return (self.raw_status() & 0xFF) not in (0, DONE)

    def req_failed(self, k: int) -> bool:
        """A group made with ``nreq``: did request ``k``'s read fail? Its byte, or the group's state when the group
        failed as a whole (cancelled, a forced failure, a record the poller could not take). A read, no poll."""
        if self.raw_status() & 0xFF not in (0, DONE, DEADLINE):
            return True
        r, f = self.rfail[k], self._rfinal  # (the byte first: a reap copies them first)
        return bool(r if f is None else f[k])

    def fail_req(self, k: int) -> None:
        """A group made with ``nreq``, its poster, before any read of request ``k`` is posted: that request's read
        fails (its pages hold garbage), the others land. Its byte, stored before any flag of its layers can be."""
        if not 0 <= k < self.nreq:
            raise ValueError(f"request {k} outside [0, {self.nreq})")
        self.rfail[k] = 1

    def cancel(self) -> str:
        """Make the group fail as cancelled (no-op once it ended); returns the state after."""
        with self._lk:
            if not self._open:
                self.hub._start(self)
            # Claim before closing: an empty refused batch could otherwise finish during an_add's GIL release.
            self.hub._cancel(self)
        self.arm()  # closed only after cancellation is visible to the poller
        return self.state()

    def abort(self, why: str = "") -> str:
        """``cancel`` under the linker's name (``why`` is kept in ``tag`` when the group has none)."""
        if why and self.tag is None:
            self.tag = why
        return self.cancel()

    def wait(self, timeout_s: float = 30.0, poll_s: float = 50e-6) -> str:
        """CPU wait until the group ends (probes, epoch validation, tests, and benchmarks)."""
        t_end = time.monotonic() + timeout_s
        while True:
            st = self.state()
            if st != "pending" or time.monotonic() >= t_end:
                return st
            time.sleep(poll_s)


class NotifyHub(WordOwner, PyPoller):
    """Per-process owner of the completion thread and the flag words (``hub()``)."""

    def __init__(self, words: int = 1 << 16, pinned: Optional[bool] = None, native: Optional[bool] = None,
                 poll_us: int = 20, status_fn=None, post_fn=None, _runtime=None):
        if pinned is None:
            pinned = _have_cuda()
        self.words = _Words(words, pinned)
        # A queued stream wait must see only completion sequences, even after its run is split or reused.
        self.control = np.empty(self.words.n, dtype=np.uint32)
        self.control.fill(0)  # fault the control pages in at boot on each slab
        self.control_base, self.control_u32 = self.control.ctypes.data, memoryview(self.control)
        self.pinned = pinned
        self._runtime, self._background = self if _runtime is None else _runtime, None
        self.scheduler_owned = self._stream_ready = False
        #: scheduler-owned: groups the scheduler opened, not yet seen by the reaper; the reaper's open-order ring
        self._new_groups, self._ring = collections.deque(), collections.deque()
        self._mu = threading.Lock()
        self._py_mu = threading.Lock()  # the Python poller's view of its groups
        self._seq = 0
        self._live: Dict[int, NotifyGroup] = {}  # w0 -> group not yet reaped
        self._py: List[NotifyGroup] = []         # groups polled in Python
        self._unreleased: List[tuple] = []  # (agent, handle) releases a fenced agent refused: done at a later reap
        self.why = ""
        self._status_cb = self._post_cb = None
        want_native = native if native is not None else NotifySettings.read("native")
        self.lib = _runtime.lib if _runtime is not None else native_lib() if want_native else None
        self.native = False
        if _runtime is not None:  # (a background slab of a running hub: its native thread, status and post entries)
            self.native, self.why, self._status_cb = _runtime.native, _runtime.why, _runtime._status_cb
            self._post_cb, status_fn, post_fn = _runtime._post_cb, _runtime._py_status, _runtime._py_post_fn
        elif self.lib is not None:
            _NATIVE_HELD.append(self)  # (before C has any entry or word of it; a background slab is held by its hub)
            self.lib.an_set_poll_us(int(poll_us))
            if status_fn is not None:  # tests: a Python status call (agent, handle) -> 0 / 1 / -1
                self._status_cb = STATUS_FN(lambda a, h: int(status_fn(a, h)))
                self.lib.an_set_status_fn(ctypes.cast(self._status_cb, ctypes.c_void_p))
                if post_fn is not None:  # (tests: a Python post call (agent, handle) -> 0 / 1 / -1)
                    self._post_cb = POST_FN(lambda a, h, x: int(post_fn(a, h)))
                self.lib.an_set_post_fn(None if post_fn is None else ctypes.cast(self._post_cb, ctypes.c_void_p))
                r = self.lib.an_start(None)
            else:
                path = libnixl_path()
                r = self.lib.an_start(path.encode() if path else None)
            self.native = r == 0
            self.why = LIB_WHY if self.native else f"an_start -> {r} ({LIB_WHY})"
        else:
            self.why = LIB_WHY or "native off"
        self._py_status, self._py_post_fn = status_fn, post_fn
        self.verified = False  # the native status call was compared with the binding's on a real handle
        self.post_ok = self._post_cb is not None  # (native: its post entry posted the startup probe's READ, prepare)
        self.abi_ready = False
        #: ATRIUM_SGL_P_NATIVE_POST: the native poster passed the startup probe and NIXL's C API is loaded
        #: (``nativepost.start``); ``post_why`` says why not
        self.post_ready, self.post_why = False, "the startup probe did not run"
        self._verify_lock = threading.Lock()
        self.gpu_wait, self.why_wait = True, ""
        self.at_quiet, self._done_w = (False, -1) if _runtime is None else (_runtime.at_quiet, _runtime._done_w)
        self.flush = True  # waits carry the FLUSH flag (off where the device refuses it)
        self.stats = {"groups": 0, "py_polls": 0, "reaped": 0, "fallback": 0, "verify_us": 0,
                      "late_writes_dropped": 0}
        if _runtime is not None:
            self.stats = _runtime.stats

    def quiet_release(self) -> int:
        """A failed group's flags wait for its QUIET (``_notify.c``, process-wide), so a forward past its waits shares
        no page with a read; returns the process's wake pipe's read end, a byte per finished group (``wake_pipe``)."""
        if self._done_w < 0:
            self.at_quiet = True
            self._done_r, self._done_w = wake_pipe()
            if self.native:
                self.lib.an_set_release_at_quiet(1)
                self.lib.an_set_done_fd(self._done_w)
        return self._done_r

    def wake(self) -> None:
        if self._done_w >= 0:
            with contextlib.suppress(BlockingIOError):  # (a full pipe already holds a wake-up)
                os.write(self._done_w, b"\1")

    # -------------------------------------------------------------- groups
    def group(self, nlayers: int, deadline_s: float = 30.0, tag=None, stamps: bool = False,
              nreq: int = 0, *, background: bool = False) -> NotifyGroup:
        return NotifyGroup(nlayers, deadline_s, tag, hub=self, stamps=stamps, nreq=nreq, background=background)

    def _seal(self, g: NotifyGroup, layer: int) -> None:
        """Hand the handles added since the last call to the poller, then seal ``layer`` there (-1: every layer,
        the group is closed)."""
        new = g._handles[g._sent:]
        g._sent = len(g._handles)
        if not g._open:
            self._start(g)
        checks = g._checks[g._csent:] if g._checks else ()
        g._csent = len(g._checks)
        if g.native:
            gp = g._gp
            if layer < 0:
                g._gp = None  # closed: the thread frees it once it is quiet
            for agent, h, lw, local, want, _ in checks:  # (before the seal below, which may be their layer's)
                r = self.lib.an_add_check(gp, agent_ptr(agent) if self._status_cb is None else id(agent), handle_ptr(h),
                                          lw, local, (ctypes.c_uint64 * len(want))(*want), len(want))
                if r != 0:
                    raise RuntimeError(f"notify: an_add_check -> {r}")
            # one record per run of handles of the same agent (several agents post for one group); the seal with
            # the last one
            cuts = [0] + [k for k in range(1, len(new)) if new[k][0] is not new[k - 1][0]] + [len(new)]
            for a, b in zip(cuts, cuts[1:]) if new else [(0, 0)]:
                part = new[a:b]
                n = len(part)
                reqs = (ctypes.c_void_p * max(1, n))(*[handle_ptr(h) for _, h, _ in part])
                lays = (ctypes.c_int * max(1, n))(*[l for _, _, l in part])
                agent = 0
                if n:
                    agent = agent_ptr(part[0][0]) if self._status_cb is None else id(part[0][0])
                r = self.lib.an_add(gp, agent, n, reqs, lays, layer if b == len(new) else -2)
                if r != 0:
                    raise RuntimeError(f"notify: an_add -> {r}")
            return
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

    def _start(self, g: NotifyGroup) -> None:
        """Hand ``g`` to its poller: the native one, else (or when it cannot take it) the Python one. Its deadline
        runs from here."""
        g._open = True
        g.t_arm = time.monotonic()
        if self.scheduler_owned and not self._runtime.native:
            self._refuse_native(g)
            return
        if self.native and self._runtime.native:
            gp = self.lib.an_open_generation(g.nlayers, self.words.base + 4 * g.w0,
                                  self.control_base + 4 * g.w0, g.seq, int(g.deadline_s * 1e9),
                                  None if g.stamps is None else g.stamps.ctypes.data, g.nreq,
                                  self.words.gen_base + 8 * g.w0, g.generation)
            if gp:
                g._gp, g.native = gp, True
            elif self.scheduler_owned:
                self._refuse_native(g)
            else:
                self._fallback("native group allocation failed", time.monotonic())
        if not g.native:
            g._left = np.zeros(g.nlayers, np.int64)
            g._pseal = np.zeros(g.nlayers, bool)
            g._t0 = g.t_arm
            with self._mu:
                self._py.append(g)

    def open_native(self, g: NotifyGroup) -> None:
        """The native poster's group (``nativepost``): to its poller now, before anything is posted, so that its
        deadline runs from its batch's start."""
        if not g._open:
            self._start(g)

    # -------------------------------------------------------------- reuse
    def defer_release(self, agent, h) -> None:
        """A release of handle ``h`` that ``agent`` refused while fenced: done at a later reap."""
        with self._mu:
            self._defer(agent, h)

    def _defer(self, agent, h) -> None:
        self._unreleased.append((agent, h))
        self.stats["release_deferred"] = self.stats.get("release_deferred", 0) + 1

    def _release(self, agent, h) -> bool:
        """Release ``h`` on ``agent``; False when the agent refused it (fenced: kept for later)."""
        rel = getattr(agent, "release_xfer_handle", None)
        if rel is None:
            return True
        try:
            with agent_lock(agent):
                rel(h)
        except AgentFenced:
            return False
        except Exception:  # noqa: BLE001 - already released / agent gone
            pass
        return True

    # -------------------------------------------------------------- GPU side
    def stream_wait(self, stream: int, addr: int, value: int, flags: int) -> int:
        """cuStreamWaitValue32 on ``stream``; returns 0, or NOT_SUPPORTED (the caller waits on its thread); raises on
        any other error."""
        r = -1
        if self.lib is not None:
            fn = self.lib.an_stream_wait_ready if self._stream_ready else self.lib.an_stream_wait
            r = fn(ctypes.c_void_p(int(stream)), int(addr), int(value) & 0xFFFFFFFF, int(flags))
        if r == -1:
            from cuda.bindings import driver as cu

            err = cu.cuStreamWaitValue32(cu.CUstream(int(stream)), cu.CUdeviceptr(int(addr)), int(value), int(flags))
            r = int(err[0] if isinstance(err, tuple) else err)
        if r not in (0, NOT_SUPPORTED):
            raise RuntimeError(f"cuStreamWaitValue32: CUresult {r}")
        return r

    def stream_write(self, stream: int, addr: int, value: int) -> None:
        """cuStreamWriteValue32 of ``value`` to ``addr`` on ``stream``, with its memory barrier (the native poster's
        readiness words); raises on any error."""
        from .nativepost import lib

        fn = self.lib.an_stream_write_ready if self._stream_ready else lib().an_stream_write
        r = fn(ctypes.c_void_p(int(stream)), int(addr), int(value) & 0xFFFFFFFF, 0)
        if r:
            raise RuntimeError(f"cuStreamWriteValue32: CUresult {r}")

    # -------------------------------------------------------------- checks
    def can_check(self) -> bool:
        """Post-read checks run: the Python poller posts them itself, the native one once its post entry is good."""
        return not self.native or self.post_ok

    def prepare(self, nixl_agent) -> bool:
        """Finish the isolated ABI probe during mover startup, before its hello and READY."""
        from . import notify_abi

        if not self.native or self._status_cb is not None:
            return self.native
        with self._verify_lock:
            if self.abi_ready:
                return True
            begin = time.monotonic()
            lock_budget = (1 + NicSettings.read('init_retries')) * NicSettings.read('lock_s')
            why = notify_abi.validate(nixl_agent, lock_budget + PROBE_TIMEOUT_S)
            elapsed = int((time.monotonic() - begin) * 1e6)
            self.stats['abi_probe_us'] = elapsed
            if why:
                return self._fallback(why, begin)
            self.abi_ready, self.post_ok = True, bool(notify_abi.RECEIPT.get("post"))
            self.release_off_python()  # (the probe proved the agent and handle layout the release entry reads)
            log.info('ATRIUM_SGL native notify startup ABI ready in %.3f ms', elapsed / 1000)
            if PrefillSettings.read("native_post"):
                from .nativepost import start

                self.post_why = start(self)
                self.post_ready = not self.post_why
            return True

    def verify(self, nixl_agent, handle) -> bool:
        """Cheap first-handle agreement check, using the ABI receipt obtained before READY."""
        if not self.native:
            return True
        begin = time.monotonic()
        if not self.abi_ready:
            return self._fallback('startup ABI probe was not completed before transfers', begin)
        errors = []
        try:
            before = nixl_agent.check_xfer_state(handle)
        except Exception as error:
            before = 'ERR'
            errors.append(repr(error))
        try:
            st = self.lib.an_status_of(agent_ptr(nixl_agent), handle_ptr(handle))
        except Exception as error:
            return self._fallback(f"native status entry unavailable: {error!r}", begin)
        try:
            after = nixl_agent.check_xfer_state(handle)
        except Exception as error:
            after = 'ERR'
            errors.append(repr(error))
        if errors:
            self.stats['verify_transfer_errors'] = self.stats.get('verify_transfer_errors', 0) + 1
            log.warning('native notify first transfer failed: %s; native status %s', '; '.join(errors), st)
            if st >= 0:
                self.stats['verify_deferred'] = self.stats.get('verify_deferred', 0) + 1
                return False
        ok = (st == 0 and after == "DONE") or (st == 1 and before == "PROC") or (st < 0 and after == "ERR")
        if not ok:
            return self._fallback(f"native status {st} vs binding {before}/{after}", begin)
        self.stats["verify_us"] += int((time.monotonic() - begin) * 1e6)
        log.info("native notify verified in %.3f ms", self.stats["verify_us"] / 1000)
        return True

    def _fallback(self, why: str, begin: float) -> bool:
        elapsed = int((time.monotonic() - begin) * 1e6)
        self.native = False
        nic.RELEASE = None if nic.RELEASE == self.release_later else nic.RELEASE
        self.why = f"{why}: Python poller"
        self.stats["fallback"] += 1
        self.stats["verify_us"] += elapsed
        log.warning("native notify fallback after %.3f ms: %s", elapsed / 1000, self.why)
        return False

    def native_stats(self) -> dict:
        if self.lib is None:
            return {}
        a = (ctypes.c_uint64 * 7)()
        self.lib.an_stats(a)
        c = (ctypes.c_uint64 * 8)()
        self.lib.an_check_stats(c)
        return dict(zip(("ok", "failed", "deadline", "cancelled", "polls", "active", "groups", "checks_posted",
                         "checks_ok", "checks_word_moved", "checks_hold_moved", "checks_failed", "checks_skipped",
                         "checks_wait_ns", "checks_gen_moved", "request_load_errors", "late_writes_dropped",
                         "checks_unquiet_kept",
                         "load_reads_unquiet"),
                        [*a, *c, self.lib.an_load_errors(), self.lib.an_late_writes_dropped(),
                         self.lib.an_checks_unquiet(), self.lib.an_reads_unquiet()]))


_HUB: Optional[NotifyHub] = None
_HUB_LOCK = threading.Lock()


def hub(**kw) -> NotifyHub:
    """The process's hub (made on first use)."""
    global _HUB
    if _HUB is not None:
        return _HUB
    with _HUB_LOCK:
        if _HUB is None:
            _HUB = NotifyHub(**kw)
        return _HUB


def _process_hub() -> NotifyHub:
    return hub()
