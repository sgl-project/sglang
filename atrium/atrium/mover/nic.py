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
"""RDMA over the NICs (NIXL, UCX ``rc``) between this process's memory and a peer process's host arena or GPU pools.

One ``NicAgent`` per rail a process uses (its GPU's rail; with TRTLLM_ATRIUM_NIC_RAILS >= 2 a second one on its second
rail for striped reads: atrium.platform.topology), next to the KV transceiver's NIXL agent: its UCX context is made with
its own transport list (``rc,cuda_copy,self`` on that rail), so GPU memory goes over GPUDirect RDMA while the
transceiver keeps the deployment's UCX settings. Registrations are at most 2 GiB (a direct MR of 2^32 bytes or more
wraps on these nodes): a host arena is registered per pool region in slot-aligned pieces (a unified arena: in whole
chunks; a slot never straddles two registrations, so a peer needs no split), GPU pools per physical piece (descriptors
are split at the piece boundaries of both sides: here, and the peer's ``remote_bounds``).

Transfers are one-sided: the peer's process takes no part (its agent only has to exist and have registered that
memory). A process that is only ever a target (``atrium.hostd``) makes its agent without NIXL's progress thread (which
polls without pause: one core per agent) and calls ``progress`` now and then instead. Connecting to a peer is the one
call that waits for the far side; it can be bounded (``NicAgent.connect``, opt-in). Imports nothing from tensorrt_llm
or torch.
"""

import collections
import contextlib
import ctypes
import hashlib
import importlib
import logging
import os
import threading
from typing import Callable, Dict, List, NoReturn, Optional, Sequence, Tuple

import numpy as np

from atrium.platform import topology
from atrium.platform.fatal import fatal_exit

from .names import CONNECT_TIMEOUT_ENV

log = logging.getLogger("atrium.mover.nic")


class NotPosted(RuntimeError):
    """A transfer refused before NIXL was asked to post it (an agent a connect past its time-out holds): nothing of it
    went out."""


class UnquietWrite(RuntimeError):
    """A post whose failure came after NIXL took it (``NicAgent.post`` with ``hung=True``): rows of it may still land,
    in the peer's memory for a WRITE, in ours for a READ, so its caller keeps that memory for good (a demotion's
    destination: reported hung, never ended; a probe's private scratch)."""


#: NIXL 1.5.2 refuses a post with these before its backend runs (a stale remote section: nixl_agent.cpp:1132-1138,
#: raised by the binding as nixlNotFoundError); the UCX backend never returns NIXL_ERR_NOT_FOUND from a post. Every
#: other failure may come after rows went out: a later row's operation failed, or the flush after the last one
#: (ucx_backend.cpp:1219-1252), so even one row may be on the wire.
_SENT_NOTHING = ("nixlNotFoundError",)
#: the NIXL versions that holds for (checked against their source); any other: NOT_FOUND may have sent too
NOTFOUND_QUIET_VERSIONS = ("1.5.2",)
_NOTFOUND_QUIET = None  # (decided once, at startup: notfound_quiet)


def nixl_version(mod=None) -> Optional[str]:
    """The version of the NIXL Python package ``mod`` was imported from (default: the one ``nixl_module`` imports):
    its ``__version__``, else its distribution's metadata; None when unknown."""
    from importlib import metadata

    try:
        mod = nixl_module() if mod is None else mod
        version = getattr(mod, "__version__", None)
        if version:
            return str(version)
        for dist in metadata.packages_distributions().get(mod.__name__.split(".")[0], ()):
            return metadata.version(dist)
    except Exception:  # noqa: BLE001 - unknown: NOT_FOUND then counts as may-have-sent
        return None
    return None


def notfound_quiet(mod=None) -> bool:
    """Whether a post's NIXL_ERR_NOT_FOUND proves nothing of it went out: only on a NIXL version checked for it, by
    exact match (NOTFOUND_QUIET_VERSIONS). Decided once, at startup (an agent's or a native library's: ``mod``, the
    module the agent uses), and logged with the version string; a failed post reads the decision only, and treats
    NOT_FOUND as may-have-sent while none was made."""
    global _NOTFOUND_QUIET
    if _NOTFOUND_QUIET is None:
        version = nixl_version(mod)
        _NOTFOUND_QUIET = version in NOTFOUND_QUIET_VERSIONS
        (log.info if _NOTFOUND_QUIET else log.warning)(
            "NIXL Python package %r: a failed post's NIXL_ERR_NOT_FOUND counts as %s (exact versions checked: %s)",
            version, "sent nothing" if _NOTFOUND_QUIET else "may have sent", ", ".join(NOTFOUND_QUIET_VERSIONS))
    return _NOTFOUND_QUIET


def sent_nothing(error) -> bool:
    """A failed post's exception (None: it returned ERR) proves nothing of it went out."""
    return isinstance(error, NotPosted) or (_NOTFOUND_QUIET is True and type(error).__name__ in _SENT_NOTHING)


def unquiet_stop(what, rows, why, rank=None, group=None) -> NoReturn:
    """A post failed once NIXL had it: the backend may have sent some of its ``rows`` and NIXL keeps the error without
    asking it again, so nothing proves them quiet before their memory, this process's or a peer's, is reused. The
    process stops, its reason in a private file (``fatal_exit``: never a write that could wait on a logging pipe); the
    reason is built inside the guard, so nothing raised on the way keeps the process from exiting."""
    try:
        count = rows.size if isinstance(rows, np.ndarray) else rows
        cause = why if isinstance(why, str) else f"raised {type(why).__name__}" if why is not None else "returned ERR"
        fatal_exit(f"unquiet_{what}_post descriptors={count} cause={cause.replace(' ', '_')}", rank=rank, group=group)
    finally:
        os._exit(70)


class NicDraining(RuntimeError):
    """A peer whose remote agent drains after a failed transfer or new metadata (``NicAgent._mark``): no new transfer
    to it; its next connect waits until ``NicAgent.drain`` removed the old one."""

__all__ = ["CONNECT_TIMEOUT_ENV", "KEEP_LOG_HANDLERS_ENV", "NOTFOUND_QUIET_VERSIONS", "NicAgent", "NotPosted",
           "REG_MAX", "Striped", "keep_log_handlers_on", "keep_logging_handlers", "log_handlers_state", "nixl_module",
           "nixl_version", "notfound_quiet", "rail_device", "rail_devices", "rails_env", "reopen_closed_log_handlers",
           "second_rail", "sent_nothing", "stripe_rows", "UnquietWrite", "unquiet_stop"]

#: largest registration (bytes): a direct MR of 2^32 bytes or more wraps on these nodes
REG_MAX = 2 << 30


def _cuda_ctx():
    """(libcuda, the calling thread's current CUDA context), or None (no driver library, not initialized, no context):
    a helper thread that makes UCX endpoints on the caller's behalf runs in the caller's context."""
    try:
        lib = ctypes.CDLL("libcuda.so.1")
        ctx = ctypes.c_void_p()
        if lib.cuCtxGetCurrent(ctypes.byref(ctx)) == 0 and ctx.value:
            return lib, ctx
    except (OSError, AttributeError):
        pass
    return None


#: ``TRTLLM_ATRIUM_KEEP_LOG_HANDLERS`` (default on; ``0`` only as an escape hatch): NIXL's import may not close this
#: process's logging handlers
#: (``keep_logging_handlers``), and a TensorRT-LLM asynchronous log handler found closed is replaced
#: (``reopen_closed_log_handlers``).
KEEP_LOG_HANDLERS_ENV = "TRTLLM_ATRIUM_KEEP_LOG_HANDLERS"


def keep_log_handlers_on(environ=None) -> bool:
    environ = os.environ if environ is None else environ
    return (environ.get(KEEP_LOG_HANDLERS_ENV, "") or "").strip() != "0"


def nixl_module():
    """NIXL's Python package (``nixl_cu13``, ``nixl_cu12`` or the ``nixl`` meta-package), imported without closing
    the process's logging handlers (unless ``TRTLLM_ATRIUM_KEEP_LOG_HANDLERS=0``)."""
    keep = keep_log_handlers_on()
    for name in ("nixl_cu13", "nixl_cu12", "nixl"):
        try:
            with keep_logging_handlers(keep):
                return importlib.import_module(name)
        except ImportError:
            continue
    raise ImportError("no NIXL Python package (nixl_cu13 / nixl_cu12 / nixl)")


@contextlib.contextmanager
def keep_logging_handlers(on: bool = True):
    """While inside (``on``): ``logging.config.dictConfig`` does not close the handlers the process already has.

    NIXL configures its logger the first time it is imported (``nixl_cu13/logging.py`` ``setup_logging``:
    ``logging.config.dictConfig``), and a non-incremental dictConfig first closes EVERY handler of the process
    (``logging.config._clearExistingHandlers``). TensorRT-LLM's asynchronous stdout handler (``TLLM_LOG_ASYNC=1``)
    closed that way writes each record on the calling thread: the executor then blocks whenever the job's stdout
    forwarding stalls, and the attention-DP ranks wait for it (all 16 gen ranks were seen stopped 6-8 s every 7 min
    21 s in ``logger._write_now`` < ``profile_step_fn``; a run without atrium, which does not import NIXL's Python
    package, had no such writes). NIXL's own handler is still installed."""
    import logging.config

    orig = getattr(logging.config, "_clearExistingHandlers", None)
    if not on or orig is None:
        yield
        return
    logging.config._clearExistingHandlers = lambda: None
    try:
        yield
    finally:
        logging.config._clearExistingHandlers = orig


def log_handlers_state(logger_name: str = "TRT-LLM") -> str:
    """The logger's handlers by class, a closed one (``_closed`` set) marked: e.g. ``_AsyncStreamHandler closed``."""
    import logging

    hs = logging.getLogger(logger_name).handlers
    return ", ".join(type(h).__name__ + (" closed" if getattr(h, "_closed", False) is True else "")
                     for h in hs) or "none"


def reopen_closed_log_handlers(logger_name: str = "TRT-LLM") -> int:
    """Replace each closed asynchronous handler (a handler with a ``_closed`` flag set, i.e. TensorRT-LLM's
    ``_AsyncStreamHandler``) of the logger with a new one of the same class on the same stream; returns how many.
    Covers a handler closed before ``keep_logging_handlers`` could act (another import of NIXL came first)."""
    import logging

    log = logging.getLogger(logger_name)
    n = 0
    for h in list(log.handlers):
        if getattr(h, "_closed", False) is not True or not hasattr(h, "stream"):
            continue
        kw = {k: getattr(h, k) for k in ("max_chars", "error_wait_s", "flush_timeout_s") if hasattr(h, k)}
        new = type(h)(h.stream, **kw)
        new.setFormatter(h.formatter)
        new.setLevel(h.level)
        for f in h.filters:
            new.addFilter(f)
        log.addHandler(new)
        log.removeHandler(h)
        n += 1
    return n


def rail_devices(device: int) -> str:
    """UCX_NET_DEVICES of the rail of the node's GPU ``device`` (atrium.platform.topology: TRTLLM_ATRIUM_NIC_DEVICES,
    the node's rail-named devices, its PCI topology, or the GB300 tray's names)."""
    rs = topology.rails()
    return rs.device(rs.of_gpu(device))


def rail_device(rail: int) -> str:
    """UCX_NET_DEVICES of rail ``rail`` (``second_rail``'s, a host daemon's)."""
    return topology.rails().device(rail)


def rails_env(net_devices: str) -> Dict[str, str]:
    """The UCX lane counts of an agent on several ports (``net_devices`` ``a:1,b:1,...``: one rail's planes): a READ
    or WRITE large enough to split is striped over all of them, where UCX's defaults use fewer. {} for one port."""
    n = sum(1 for d in net_devices.split(",") if d.strip())
    return {"UCX_MAX_RMA_RAILS": str(n), "UCX_MAX_RNDV_RAILS": str(n)} if n > 1 else {}


def second_rail(device: int) -> Optional[int]:
    """The rail the node's GPU ``device`` stripes large reads over besides its own (None: none). On the GB300 tray
    the other rail of its pair (rails 0 and 1 next to GPUs 0 and 1, rails 2 and 3 next to GPUs 2 and 3; measured: one
    rail 57 GB/s, two 95-106)."""
    return topology.rails().second_of_gpu(device)


def stripe_rows(n: np.ndarray, parts: int) -> List[slice]:
    """Rows (byte counts ``n``) cut into ``parts`` runs of consecutive rows with about equal bytes (fewer when there
    are fewer rows)."""
    n = np.asarray(n, np.int64)
    parts = max(1, min(int(parts), int(n.size)))
    if parts == 1:
        return [slice(0, int(n.size))]
    cum = np.cumsum(n)
    cuts = np.searchsorted(cum, cum[-1] * np.arange(1, parts) / parts, side="left") + 1
    cuts = np.clip(cuts, 1, n.size - 1)
    edges = [0] + sorted(set(int(c) for c in cuts)) + [int(n.size)]
    return [slice(a, b) for a, b in zip(edges, edges[1:]) if b > a]


class Striped:
    """One transfer posted in parts on several agents (rails). Its state is "PROC" until every part has ended, then
    "ERR" if any part failed: the pages of a failed transfer are reused only once nothing writes them any more."""

    __slots__ = ("parts", "ended")

    def __init__(self, parts: List[Tuple["NicAgent", object]], failed_to_post: int = 0):
        self.parts = list(parts)
        #: per part: None (in flight), "DONE" or "ERR"; parts that failed to post count as ended in error
        self.ended: List[Optional[str]] = [None] * len(self.parts) + ["ERR"] * int(failed_to_post)

    def state(self) -> str:
        for i, (agent, h) in enumerate(self.parts):
            if self.ended[i] is None:
                st = agent.state(h)
                if st in ("DONE", "ERR"):
                    self.ended[i] = st
        if any(e is None for e in self.ended):
            return "PROC"
        return "ERR" if "ERR" in self.ended else "DONE"


#: ATRIUM_SGL_P_LOAD_WATCHDOG (adapters/sglang/loadwatchdog.py): ``hook([(agent, handle)])`` hands releases to the
#: native notify thread and returns the pairs it did not take; NIXL's binding of releaseXferReq waits for the agent's
#: mutex holding the interpreter lock
RELEASE = None


def release(agent, h) -> None:
    """Release transfer handle ``h`` of NIXL agent ``agent`` (raises as ``release_xfer_handle`` does when no hook
    takes it)."""
    if RELEASE is None or RELEASE([(agent, h)]):
        agent.release_xfer_handle(h)


def native_first(pairs: list) -> list:
    """(agent, handle) ``pairs`` the hook (``RELEASE``) did not take: the caller releases those itself."""
    return pairs if RELEASE is None or not pairs else RELEASE(pairs)


class NicAgent:
    """A NIXL agent with its own UCX transports. ``post`` starts a one-sided READ or WRITE of (address, bytes) rows
    between this process's registered memory and a connected peer's; ``state`` polls it. ``prog_thread`` False: no
    NIXL progress thread (a target only: ``progress`` instead); ``tls``: its UCX transports (default
    TRTLLM_ATRIUM_NIC_TLS, else ``rc,cuda_copy,self``). ``net_devices`` may list one rail's plane ports
    (``rails_env``: one agent stripes over all of them).

    An engine adapter that makes the NIXL agent its own way passes ``make(nixl module, name, env) -> agent`` (``env``:
    the UCX variables this agent wants, which ``make`` applies while it creates it), and ``gid_index`` /
    ``connect_timeout_s`` for the defaults it gives them (None: ``topology.ucx_gid_index``, i.e.
    TRTLLM_ATRIUM_NIC_GID_INDEX or the port's, and ``CONNECT_TIMEOUT_ENV`` or 0; an explicit "" GID index leaves it to
    UCX)."""

    def __init__(self, name: str, net_devices: str, nixl=None, prog_thread: bool = True, tls: Optional[str] = None,
                 *, make: Optional[Callable] = None, gid_index: Optional[str] = None,
                 connect_timeout_s: Optional[float] = None):
        mod = nixl if nixl is not None else nixl_module()
        notfound_quiet(mod)  # (decided once, before any post, from the module the agent uses)
        env = {"UCX_TLS": tls or os.environ.get("TRTLLM_ATRIUM_NIC_TLS", "rc,cuda_copy,self"),
               "UCX_NET_DEVICES": net_devices,
               "UCX_IB_GID_INDEX": topology.ucx_gid_index(net_devices) if gid_index is None else gid_index,
               **rails_env(net_devices)}
        kw = {} if prog_thread else {"enable_prog_thread": False}
        self.prog_thread = not kw
        if make is not None:
            self.agent = make(mod, name, env)
        else:
            saved = {k: os.environ.get(k) for k in env}
            os.environ.update({k: v for k, v in env.items() if v})
            try:
                self.agent = mod.nixl_agent(name, mod.nixl_agent_config(backends=["UCX"], **kw))
            finally:
                for k, v in saved.items():
                    if v is None:
                        os.environ.pop(k, None)
                    else:
                        os.environ[k] = v
        self.name = name
        self.env = env
        self.registered: List[Tuple[int, int, str]] = []
        self._vram_bounds = np.empty(0, np.int64)  # sorted starts and ends of VRAM registrations (split points)
        self._dram_bounds = np.empty(0, np.int64)  # the same of DRAM registrations (a peer cuts its rows there)
        self._peers: Dict[str, Tuple[bytes, object]] = {}
        self._retained_keys = set()
        self._draining: Dict[object, list] = {}  # peer name -> handles its failed posts left (failure path only)
        #: owner hook ``on_drain(agent, peer)``: told of each failure; the owner's one thread then takes the marks
        #: (``take_marks``) and drains (``drain``). Without one the failing caller drains itself (``_mark``)
        self.on_drain: Optional[Callable] = None
        self._marks: collections.deque = collections.deque()  # (peer, site, why, handle) until the owner takes them
        self._handle_peer: Dict[int, str] = {}  # id(handle) -> peer key (a failed transfer drops its connection)
        self.errors = 0
        self.unquiet_writes = self.unquiet_reads = 0  # failed posts that may have sent rows into memory kept (hung)
        self.connect_timeout_s = (float(os.environ.get(CONNECT_TIMEOUT_ENV, "0")) if connect_timeout_s is None
                                  else float(connect_timeout_s))
        self._blocked: Dict[str, threading.Thread] = {}  # peer key -> a connect still blocked past the timeout
        self.connect_timeouts = 0

    # ------------------------------------------------------------------ registration
    def register(self, rows: Sequence[Tuple[int, int]], kind: str, device: int = 0) -> None:
        rows = [(int(a), int(n)) for a, n in rows if int(n) > 0]
        big = [n for _, n in rows if n > REG_MAX]
        if big:
            raise ValueError(f"NIC registration of {max(big)} B above {REG_MAX} B")
        if not rows:
            return
        self.agent.register_memory([(a, n, int(device) if kind == "VRAM" else 0, "") for a, n in rows], kind)
        self.registered.extend((a, n, kind) for a, n in rows)
        pts = np.asarray([a for a, _ in rows] + [a + n for a, n in rows], np.int64)
        if kind == "VRAM":
            self._vram_bounds = np.unique(np.concatenate([self._vram_bounds, pts]))
        elif kind == "DRAM":
            self._dram_bounds = np.unique(np.concatenate([self._dram_bounds, pts]))

    def deregister(self, rows: Sequence[Tuple[int, int]], kind: str, device: int = 0) -> None:
        """Remove exact registered rows after NIXL succeeds; unrelated registrations stay live."""
        rows = [(int(a), int(n)) for a, n in rows if int(n) > 0]
        if not rows:
            return
        desc = self.agent.get_reg_descs(
            [(a, n, int(device) if kind == "VRAM" else 0, "") for a, n in rows], kind)
        self.agent.deregister_memory(desc)
        removed = {(a, n, kind) for a, n in rows}
        self.registered[:] = [r for r in self.registered if r not in removed]
        points = np.asarray([x for a, n, k in self.registered if k == kind
                             for x in (a, a + n)], np.int64)
        if kind == "VRAM":
            self._vram_bounds = np.unique(points)
        elif kind == "DRAM":
            self._dram_bounds = np.unique(points)

    def register_slots(self, base: int, slot_bytes: int, num_slots: int, kind: str, device: int = 0) -> None:
        """A pool region (``num_slots`` slots of ``slot_bytes`` from ``base``) in slot-aligned pieces."""
        per = max(1, REG_MAX // int(slot_bytes))
        self.register([(base + i * slot_bytes, min(per, num_slots - i) * slot_bytes)
                       for i in range(0, int(num_slots), per)], kind, device)

    def registered_bytes(self) -> Dict[str, int]:
        out: Dict[str, int] = {}
        for _, n, k in self.registered:
            out[k] = out.get(k, 0) + n
        return out

    def metadata(self) -> bytes:
        return bytes(self.agent.get_agent_metadata())

    def gid_desc(self) -> dict:
        """Its GID index as a hello carries it, {"gid": UCX_IB_GID_INDEX} ("": UCX chooses, as on an InfiniBand port);
        {} when it was made without one."""
        gid = self.env.get("UCX_IB_GID_INDEX")
        return {} if gid is None else {"gid": gid}

    def progress(self) -> None:
        """An agent without a progress thread: handle what peers sent it (a new peer's connection set-up; one-sided
        transfers into its memory need nothing here). NIXL progresses its UCX workers when asked for notifications."""
        self.agent.get_new_notifs()

    # ------------------------------------------------------------------ peers
    def remote_key(self, owner: str, boot: str, metadata: bytes) -> str:
        """A process-versioned connection key. A changed registration under the same boot gets a separate key."""
        key = f"{owner}/{boot}"
        previous = self._peers.get(key)
        if previous is not None and previous[0] != metadata:
            key += "/" + hashlib.sha256(metadata).hexdigest()
        return key

    def retain_remote(self, key: str) -> None:
        """Keep ``key`` even on transfer failure. Its caller releases it only after every accepted user is quiet."""
        self._retained_keys.add(key)

    def release_remote(self, key: str) -> bool:
        """Retire an unused retained key; False while a connect helper can still modify this agent.

        The caller guarantees that no queued or running transfer can use it, including notify and epoch reads.
        A native name shared by another key remains loaded until that key is released too.
        """
        if any(th.is_alive() for th in self._blocked.values()):
            return False
        ent = self._peers.get(key)
        if ent is not None:
            if not any(k != key and v[1] == ent[1] for k, v in list(self._peers.items())):
                self.agent.remove_remote_agent(ent[1])
            del self._peers[key]
        self._blocked.pop(key, None)
        self._retained_keys.discard(key)
        return True

    def connect(self, key: str, meta: bytes):
        """The remote agent of a peer (added once per metadata; a peer that came back with new metadata, or whose
        connection failed, is added again).

        Adding a peer and connecting to it are C calls that do not return while the far side does not answer (a hung
        peer process, a rail that does not route); the caller is a rank's pool thread, and every landing, move and
        report of the rank waits behind it. With ``connect_timeout_s`` > 0 (``CONNECT_TIMEOUT_ENV``, opt-in; 30 s is
        far above a healthy connect's milliseconds and below the 60 s of silence after which a rank degrades) a new
        peer is connected on a helper thread (in the caller's CUDA context) and the caller waits at most that. Past
        it the caller gets a TimeoutError: the read or write that needed the peer fails (a landing computes its
        prompt instead, a move is given up), and while that helper stays blocked every further connect to the peer
        fails at once, with no new thread. If the helper ever returns, the peer is known and the next call finds
        it. ``connect_timeout_s`` 0 (the default): the connect runs on the caller's thread with no limit."""
        ent = self._peers.get(key)
        if ent is not None and ent[0] == meta:
            return ent[1]
        if self.connect_timeout_s <= 0:
            return self._connect(key, meta)
        th = self._blocked.get(key)
        if th is not None:
            if th.is_alive():
                raise TimeoutError(f"NIC connect to {key}: an earlier connect is still blocked")
            del self._blocked[key]  # (it returned: the peer is known now, or the connect failed and is tried again)
            ent = self._peers.get(key)
            if ent is not None and ent[0] == meta:
                return ent[1]
        box: dict = {}
        ctx = _cuda_ctx()

        def run():
            if ctx is not None:
                ctx[0].cuCtxSetCurrent(ctx[1])
            try:
                box["peer"] = self._connect(key, meta)
            except BaseException as exc:  # noqa: BLE001 - raised in the caller
                box["err"] = exc

        th = threading.Thread(target=run, name=f"atrium-nic-connect-{key}", daemon=True)
        th.start()
        th.join(self.connect_timeout_s)
        if th.is_alive():
            self._blocked[key] = th
            self.connect_timeouts += 1
            raise TimeoutError(f"NIC connect to {key} did not return in {self.connect_timeout_s:g} s")
        if "err" in box:
            raise box["err"]
        return box["peer"]

    def _connect(self, key: str, meta: bytes):
        # New metadata for a retained key must go through remote_key first: replacing this key removes its old agent.
        ent = self._peers.get(key)
        if ent is not None and ent[0] == meta:
            return ent[1]
        if ent is not None:
            self._mark(ent[1], "_connect", "new metadata")
            if self.on_drain is not None or ent[1] in self._draining:
                raise NicDraining(f"NIC peer {key}: new metadata, the old connection drains first")
        name = self.agent.add_remote_agent(bytes(meta))
        try:
            self.agent.make_connection(name)
        except Exception:  # noqa: BLE001 - the first transfer connects
            pass
        self._peers[key] = (bytes(meta), name)
        return name

    # ------------------------------------------------------------------ transfers
    @staticmethod
    def _cut(la: np.ndarray, ra: np.ndarray, n: np.ndarray, bounds: np.ndarray, on_local: bool):
        """Rows whose range (local or remote side) crosses one of ``bounds``, cut there (both sides alike)."""
        if not bounds.size or not la.size:
            return la, ra, n
        x = la if on_local else ra
        i0 = np.searchsorted(bounds, x, side="right")
        i1 = np.searchsorted(bounds, x + n - 1, side="right")
        cross = np.flatnonzero(i1 > i0)
        if not cross.size:
            return la, ra, n
        keep = np.ones(la.size, bool)
        keep[cross] = False
        out_l, out_r, out_n = [la[keep]], [ra[keep]], [n[keep]]
        for j in cross.tolist():
            a, r, m = int(la[j]), int(ra[j]), int(n[j])
            base = a if on_local else r
            cuts = bounds[(bounds > base) & (bounds < base + m)].tolist()
            prev = 0
            for c in [c - base for c in cuts] + [m]:
                out_l.append(np.asarray([a + prev], np.int64))
                out_r.append(np.asarray([r + prev], np.int64))
                out_n.append(np.asarray([c - prev], np.int64))
                prev = c
        return np.concatenate(out_l), np.concatenate(out_r), np.concatenate(out_n)

    def _split(self, la: np.ndarray, ra: np.ndarray, n: np.ndarray):
        """Rows whose local range crosses a VRAM registration boundary, cut there (both sides alike)."""
        return self._cut(la, ra, n, self._vram_bounds, True)

    def vram_bounds(self) -> list:
        return [int(x) for x in self._vram_bounds]

    def dram_bounds(self) -> list:
        """Starts and ends of the DRAM registrations. A peer that addresses this process's host arena with its own
        carving (a whole-head rank writing an attention-TP member's arena, which registered it in pieces of its
        head-slice slots) cuts its rows there: NIXL refuses a row that spans two registrations (NIXL_ERR_NOT_FOUND)."""
        return [int(x) for x in self._dram_bounds]

    def post(self, op: str, local: Tuple[np.ndarray, np.ndarray], local_kind: str, local_device: int,
             remote: np.ndarray, remote_kind: str, peer, remote_device: int = 0, remote_bounds=None,
             hung: bool = False) -> object:
        """Start ``op`` ("READ": remote -> local, "WRITE": local -> remote) of rows: ``local`` = (addresses, bytes),
        ``remote`` = addresses (same bytes). Returns the transfer handle. A failed post raises to its caller only when
        nothing of it went out (``sent_nothing``); otherwise the process stops (``unquiet_stop``), except a post whose
        caller keeps the memory it may still land in for good (``hung``), which raises ``UnquietWrite``."""
        la = np.asarray(local[0], np.int64)
        n = np.asarray(local[1], np.int64)
        ra = np.asarray(remote, np.int64)
        if local_kind == "VRAM":
            la, ra, n = self._split(la, ra, n)
        if remote_bounds is not None and len(remote_bounds):
            la, ra, n = self._cut(la, ra, n, np.asarray(remote_bounds, np.int64), False)
        ldev = np.full(la.size, int(local_device) if local_kind == "VRAM" else 0, np.int64)
        rdev = np.full(ra.size, int(remote_device) if remote_kind == "VRAM" else 0, np.int64)
        ld = self.agent.get_xfer_descs(np.stack([la, n, ldev], 1), local_kind)
        rd = self.agent.get_xfer_descs(np.stack([ra, n, rdev], 1), remote_kind)
        h = self.agent.initialize_xfer(op, ld, rd, peer)
        self._handle_peer[id(h)] = peer  # (before the transfer starts: nothing after it may fail its caller)
        try:
            st = self.agent.transfer(h)
        except BaseException as e:
            self._post_failed(op, la, h, peer, e, hung)
            raise
        if st == "ERR":
            self._post_failed(op, la, h, peer, None, hung)
            raise RuntimeError(f"NIXL {op} of {la.size} rows failed to start")
        return h

    def _post_failed(self, op: str, rows, h, peer, error, hung: bool) -> None:
        """Error path of ``post``: the process stops unless nothing went out, or the caller keeps the memory rows may
        still land in (``UnquietWrite``, raised whatever the drain below raises); then the handle is no longer tracked
        and ``peer`` drains."""
        try:
            quiet = sent_nothing(error)
            keep = not quiet and hung
        except BaseException:
            quiet = keep = False
        if not quiet and not keep:
            unquiet_stop(op, rows, error, self.name, peer)
        why = f"post raised {type(error).__name__}" if error is not None else "post returned ERR"
        try:
            self._handle_peer.pop(id(h), None)
            self._failed(h, peer, why)
        finally:
            if keep:
                if op == "WRITE":
                    self.unquiet_writes += 1
                else:
                    self.unquiet_reads += 1
                raise UnquietWrite(f"NIXL {op} of {rows.size} rows with {peer}: {why} after NIXL took it") from error

    def prepare(self, op: str, local: np.ndarray, remote: np.ndarray, size: int, peer) -> object:
        """A transfer handle of ``op`` between host rows (``local`` / ``remote`` addresses, ``size`` bytes each),
        initialized and not started: its caller posts, polls and releases it (a notify group's post-read check)."""
        la, ra = np.asarray(local, np.int64), np.asarray(remote, np.int64)
        n, zero = np.full(la.size, int(size), np.int64), np.zeros(la.size, np.int64)
        ld = self.agent.get_xfer_descs(np.stack([la, n, zero], 1), "DRAM")
        rd = self.agent.get_xfer_descs(np.stack([ra, n, zero], 1), "DRAM")
        return self.agent.initialize_xfer(op, ld, rd, peer)

    def detach(self, h) -> None:
        """``h`` is polled and released by its caller (a notify group), not by ``state``: its failure no longer
        drops its peer's connection here."""
        self._handle_peer.pop(id(h), None)

    def state(self, h) -> str:
        """"DONE", "PROC" or "ERR" (a finished or failed handle is released; NIXL may also raise for a failed one,
        e.g. NIXL_ERR_REMOTE_DISCONNECT: reported as "ERR", and that peer is connected again at its next use)."""
        try:
            st = self.agent.check_xfer_state(h)
        except Exception:  # noqa: BLE001 - the transfer failed; the caller handles "ERR"
            st = "ERR"
        if st in ("DONE", "ERR"):
            peer = self._handle_peer.pop(id(h), None)
            if st == "ERR":
                self._failed(h, peer)
            else:
                try:
                    release(self.agent, h)
                except Exception:  # noqa: BLE001 - nothing left to do with it
                    pass
        return st

    def _failed(self, h, peer, why: str = "") -> None:
        """A transfer of this agent to ``peer`` failed (its post, or its state): counted, and ``peer`` drains."""
        self.errors += 1
        try:
            from atrium import metrics

            rec = metrics.get()
            if rec is not None:
                rec.count(rec.counter_id("nic_failed"))
        except ImportError:
            pass
        if peer is None:
            if h is not None:
                try:
                    release(self.agent, h)
                except Exception:  # noqa: BLE001 - nothing left to do with it
                    pass
            return
        # no release and no remove_remote_agent here: other transfers of this agent may still land from or to
        # ``peer``, and an invalidated peer makes them report NIXL_ERR_NOT_FOUND at once (nixl_agent.cpp:1231)
        self._mark(peer, "_failed", why or ("transfer ended ERR" if h is not None else "native post failed"), h)

    def _mark(self, peer, site: str, why: str, h=None) -> None:
        """Failure path only: ``peer`` drains until nothing of this agent can still be in flight to it (``drain``).
        With an owner (``on_drain``) the mark is only queued (one deque append, from any thread) and the owner is told:
        its own thread takes it (``take_marks``), decides when the peer is quiet and drains it. Without one the
        failing caller drains every draining peer whose handles this agent no longer tracks, at once."""
        if self.on_drain is not None:
            self._marks.append((peer, site, why, h))
            self.on_drain(self, peer)
            return
        first = peer not in self._draining
        held = self._draining.setdefault(peer, [])
        if h is not None:
            held.append(h)
        if first:
            own = sum(1 for p in list(self._handle_peer.values()) if p == peer)
            kept = any(k in self._retained_keys and n == peer for k, (_, n) in list(self._peers.items()))
            self.log_drain(peer, site, why, -1, own, kept)
        self.drain(lambda name: True)  # (its own tracked handles decide: ``drain``)

    def take_marks(self) -> list:
        """The owner's thread: the queued marks, moved into ``_draining`` (their handles held until ``drain``).
        Returns [(peer, site, why, first: its drain starts here, kept: a retained key names it)]."""
        out = []
        while self._marks:
            peer, site, why, h = self._marks.popleft()
            first = peer not in self._draining
            held = self._draining.setdefault(peer, [])
            if h is not None:
                held.append(h)
            kept = any(k in self._retained_keys and n == peer for k, (_, n) in self._peers.items())
            out.append((peer, site, why, first, kept))
        return out

    def begin_drain(self, peer) -> None:
        """The owner's thread: ``peer`` drains on this agent too (its owner drains a peer on all its agents)."""
        self._draining.setdefault(peer, [])

    def log_drain(self, peer, site: str, why: str, groups: int, transfers: int, kept: bool) -> None:
        """The one WARNING of a drain (``groups``: what its owner waits for, -1 none / not known)."""
        log.warning("ATRIUM_NIC drain agent=%s peer=%s site=%s reason=%s groups=%d transfers=%d then=%s",
                    self.name, peer, site, "_".join(why.split()), groups, transfers, "kept" if kept else "removed")

    def draining(self) -> list:
        """Peer names marked by a failure, not removed yet (their owner's drain predicate decides)."""
        return list(self._draining)

    def drain(self, quiet) -> None:
        """Failure path only: remove each draining peer for which ``quiet(name)`` holds (its owner has nothing in
        flight to it) and this agent tracks no handle to, with the handles its failed posts left; its keys connect
        again at next use. A retained key's agent stays: its owner releases it (``release_remote``)."""
        for name in list(self._draining):
            if not quiet(name) or name in self._handle_peer.values():
                continue
            for h in self._draining.pop(name):
                try:
                    release(self.agent, h)
                except Exception:  # noqa: BLE001 - nothing left to do with it
                    pass
            keys = [key for key, (_, n) in self._peers.items() if n == name]
            if any(key in self._retained_keys for key in keys):
                continue  # (its owner releases it at quiet: ``release_remote``)
            for key in keys:
                del self._peers[key]
            try:
                self.agent.remove_remote_agent(name)
            except Exception:  # noqa: BLE001 - it is gone either way
                pass
