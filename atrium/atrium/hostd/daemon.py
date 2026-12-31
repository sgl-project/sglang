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
"""The host daemon's process: its exchange with the directory service (``HostDaemon``) and its command line."""

import argparse
import collections
import functools
import os
import signal
import socket
import sys
import time
from typing import Callable, List, Optional

if not __package__:  # run as a script: the repository root on the path
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from atrium.platform import topology  # noqa: E402
from atrium.service import protocol as P  # noqa: E402

__all__ = ["HostDaemon", "main"]


def _log(msg: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} [atrium-hostd] {msg}", flush=True)


def _rss() -> int:
    """This process's resident bytes (its arena, once populated, is most of it)."""
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    return 0


def _threads() -> str:
    """This process's threads by name ("python3 x1, ZMQbg/IO/0 x1, ..."): a NIXL progress thread would show here."""
    names = collections.Counter()
    try:
        for t in os.listdir("/proc/self/task"):
            with open(f"/proc/self/task/{t}/comm") as f:
                names[f.read().strip()] += 1
    except OSError:
        return "?"
    return ", ".join(f"{n} x{c}" for n, c in sorted(names.items()))


class HostDaemon:
    """A host daemon's side of the protocol over a channel (``atrium.service.client``): ``hello``, then ``pump`` until
    it stops. ``arena``: ``base``, ``size``, ``blob`` (None: reached over the NIC only); ``agents``: [(rail, NicAgent)]
    that registered it; ``health()``: the heartbeat's fields (default: its NUMA node's free bytes, its resident bytes).
    It answers READY (the carving of its arena, checked against its size; an arena carved by KV buffer, its regions
    too), RESET (hello again: the service lost it or restarted) and a late WELCOME (the directory was built without
    it: hello again every ``late_retry_s``). ``capabilities``: the facts its hello declares about its node (protocol
    CAP_*; None: none, as a generation node's daemon). ``shared``: the socket that lends its arena to the GPU processes
    of its node (shared.py ``serve``, TRTLLM_ATRIUM_HOSTD_SHARED=1): its hello declares it (CAP_HOSTD_SHARED), its
    header names this daemon's boot, and ``pump`` serves it; None: the arena is reached over the NIC only."""

    def __init__(self, name: str, host: str, numa: int, arena, agents: list, channel, heartbeat_s: float = 1.0,
                 boot: Optional[str] = None, health: Optional[Callable[[], dict]] = None, late_retry_s: float = 60.0,
                 clock: Callable[[], float] = time.monotonic, token: Optional[str] = None,
                 platform: Optional[dict] = None, capabilities: Optional[dict] = None, shared=None,
                 optional: bool = False):
        self.name, self.host, self.numa = name, host, int(numa)
        self.token = token  # the deployment token its hello carries (None: none)
        self.platform = platform  # what it read of its node, its hello's "platform" (None: nothing)
        self.capabilities = capabilities  # what it declares about its node, its hello's "capabilities" (None: nothing)
        self.refused: Optional[str] = None  # why the directory refused its hello: it does not join, main exits
        self.arena = arena
        self.optional = bool(optional)  # (a device daemon: the directory does not wait for it, service/quorum.py)
        self.agents = list(agents)
        self.ch = channel
        self.heartbeat_s = float(heartbeat_s)
        self.boot = boot or f"{socket.gethostname()}-{os.getpid()}-{time.time_ns()}"
        self.health = health or self._health
        self.late_retry_s = float(late_retry_s)
        self.clock = clock
        self.ready: Optional[dict] = None  # the last READY (its carve)
        self.counters = collections.Counter()
        self._t_beat = -1e18
        self._late_until = None  # a late WELCOME: no heartbeats until then, then hello again
        self.shared = shared
        if shared is not None:
            shared.header["boot"] = self.boot  # (a reader maps the arena only under the boot its READY names)

    def _health(self) -> dict:
        from atrium.platform.hostmem import numa_free_bytes

        try:
            free = int(numa_free_bytes(self.numa))
        except OSError:  # (no such NUMA node here: the heartbeat goes anyway)
            free = -1
        return {"numa_free": free, "rss": _rss()}

    def hello_msg(self) -> dict:
        bounds = self.agents[0][1].dram_bounds() if self.agents else []
        vram = getattr(self.arena, "mem", "DRAM") == "VRAM" and self.arena.size > 0
        if vram and self.agents:  # (a peer cuts its rows at the arena's VRAM pieces and its table's DRAM ones alike)
            bounds = sorted(set(bounds) | set(self.agents[0][1].vram_bounds()))
        rails = [{"rail": int(r), "meta": a.metadata(), "devices": getattr(a, "env", {}).get("UCX_NET_DEVICES"),
                  **(a.gid_desc() if hasattr(a, "gid_desc") else {})} for r, a in self.agents]
        msg = {"t": P.HELLO, "name": self.name, "role": P.HOSTD, "host": self.host, "numa": self.numa,
               "boot": self.boot, "arena": {"size": int(self.arena.size), "base": int(self.arena.base),
                                            "blob": getattr(self.arena, "blob", None),
                                            "numa": self.numa,
                                            "nic": rails, "dram_bounds": bounds}}
        if vram:
            msg["arena"].update(mem="VRAM", device=int(self.arena.device),
                                gens_mem=[int(x) for x in self.arena.gens_mem])
        if self.optional:
            msg["optional"] = True
        if self.token is not None:
            msg["token"] = self.token
        if self.platform:
            msg["platform"] = self.platform
        caps = dict(self.capabilities or {})
        if self.shared is not None:
            caps[P.CAP_HOSTD_SHARED] = self.shared.name
        if caps:
            msg["capabilities"] = caps
        return msg

    def hello(self) -> None:
        if self.refused is not None:
            return
        self.ready = None
        self.counters["hellos"] += 1
        msg = self.hello_msg()
        if self.counters["hellos"] == 1:  # (what it says of its node, once, from the hello as sent)
            _log(f"{self.name}: hello: {topology.hello_facts_line(msg)}")
        self.ch.send(msg)

    def bye(self) -> None:
        self.ch.send({"t": P.BYE})

    def pump(self, timeout_s: float = 0.0) -> None:
        """Messages (waiting at most ``timeout_s`` for one), the heartbeat when due, the NIC agents' progress."""
        msgs = self.ch.poll(timeout_s)
        if self.ch.broken:  # (#64: a frame written to the old connection may be lost)
            msgs = []
            self.counters["channel_breaks"] += 1
            self.ch.mend()
            if self.ready is None:
                self.hello()  # (before READY the hello may be lost; after it, the daemon sends only its health,
                # each beat replacing the last: nothing the service keeps is lost, the host copies stay)
        for m in msgs:
            self._on_msg(m)
        now = self.clock()
        if self._late_until is not None:
            if now >= self._late_until:
                self._late_until = None
                self.hello()
        elif now - self._t_beat >= self.heartbeat_s:
            self._t_beat = now
            self.counters["heartbeats"] += 1
            self.ch.send({"t": P.FREE, **self.health()})
        for _, agent in self.agents:
            agent.progress()
        if self.shared is not None:
            self.shared.pump()  # (readers of its node that ask for the arena's descriptor)
        self.counters["progress"] += 1

    def _on_msg(self, m: dict) -> None:
        t = m.get("t")
        if t == P.WELCOME:
            if m.get("late"):
                self.counters["late"] += 1
                if self.optional:  # (main exits: the engine's GPU gets its memory back)
                    self.refused = "the directory was built without this device daemon"
                    _log(f"{self.name}: device arena: NONE: {self.refused}")
                    return
                self._late_until = self.clock() + self.late_retry_s
                _log(f"{self.name}: the directory was built without this daemon (--expect too small, or it started "
                     f"late): its arena is not in the pool; hello again in {self.late_retry_s:g} s")
        elif t == P.READY:
            self._on_ready(m)
        elif t == P.REFUSED:
            self.refused = str(m.get("why") or "refused")
            self.counters["refused"] += 1
            _log(f"{self.name}: the directory refused this daemon: {self.refused}")
        elif t == P.RESET:
            self.counters["resets"] += 1
            _log(f"{self.name}: the service does not know this daemon (it restarted, or lost this daemon): hello again")
            self.hello()
        elif t == P.CONFIG:
            pass  # (operators' switches are for the ranks)
        else:
            self.counters[f"msg_unknown_{t}"] += 1

    def _on_ready(self, m: dict) -> None:
        carve = m.get("carve") or {}
        need = int(carve.get("bytes", 0))
        if need > int(self.arena.size):
            self.counters["carve_too_big"] += 1
            _log(f"ERROR {self.name}: the service carved {need} bytes out of an arena of {self.arena.size}: the ctx "
                 f"ranks would write past it")
        outside = self._regions_outside(carve.get("regions") or {})
        if outside:
            self.counters["carve_regions_outside"] += 1
            _log(f"ERROR {self.name}: KV buffer regions {outside[:3]} lie outside the arena [{self.arena.base:#x}, "
                 f"{self.arena.base + self.arena.size:#x}): its writers would write past it")
        self.ready = m
        self.counters["ready"] += 1
        carved = getattr(self.arena, "carved", None)
        if carved is not None:
            carved(m)
        nreg = len(carve.get("regions") or {})
        _log(f"{self.name}: ready{' without memory (empty)' if m.get('empty') else ''}: node {m.get('node')}, host "
             f"location {m.get('host_loc')}, arena {m.get('arena')}, "
             f"slots {carve.get('num_slots')} ({need / (1 << 30):.1f} of {self.arena.size / (1 << 30):.1f} GiB"
             f"{', unified ' + str(carve['unified']) if carve.get('unified') else ''}"
             f"{f', {nreg} KV buffer regions' if nreg else ''})")

    def _regions_outside(self, regions: dict) -> list:
        """The keys of an arena carved by KV buffer (READY ``carve`` "regions": {key: [address, bytes per page,
        slots]}, one region per buffer, one after another) whose region does not lie inside this arena."""
        lo, hi = int(self.arena.base), int(self.arena.base) + int(self.arena.size)
        return [k for k, (addr, pb, n) in regions.items() if int(addr) < lo or int(addr) + int(pb) * int(n) > hi]

    def stats_line(self) -> str:
        c = self.counters
        sh = self.shared
        lent = (f"; lent to {sh.served} readers ({len(sh.conns)} connected, {sh.refused} of another user refused, "
                f"{sh.failed} failed)") if sh is not None else ""
        return (f"{self.name}: {'ready' if self.ready else 'not ready'}, hellos {c['hellos']} resets {c['resets']} "
                f"heartbeats {c['heartbeats']} progress calls {c['progress']}{lent}; threads: {_threads()}")


def _unboost_paths() -> List[str]:
    """The files the watermark-boost clear reads into page cache (unboost.py)."""
    return [p for p in (os.environ.get("TRTLLM_ATRIUM_HOST_UNBOOST_CACHE_PATHS", "")
                        or os.environ.get("TRTLLM_ATRIUM_DROP_CACHE_PATHS", "")).split(":") if p]


def _unboosted_arena(nbytes: int, numa: int, reserve: int, low: int, make=None):
    """TRTLLM_ATRIUM_HOST_UNBOOST=1: the arena populated down to the full reserve (the room the boosted min watermark
    needs), the NUMA node's watermark boost cleared (unboost.py), then populated on down to the lower reserve; a node
    that cannot be cleared keeps the full one. Kept in ``arena.unboost``, which the caller logs. ``make``: the arena's
    class (HostArena; shared.SharedArena with TRTLLM_ATRIUM_HOSTD_SHARED=1)."""
    from atrium.platform import unboost
    from atrium.platform.hostmem import drop_page_cache

    from .arena import HostArena

    paths = _unboost_paths()
    arena = (make or HostArena)(nbytes, numa, floor=reserve, keep_tail=True)
    first = arena.populated
    res = unboost.clear(numa, paths)
    drop_page_cache(paths)
    if res["result"] in ("cleared", "nothing to do"):
        arena.populate(low)
    arena.trim()
    res["grown_gib"] = round((arena.size - first) / (1 << 30), 1)
    res["reserve_gib"] = round(low / (1 << 30), 1)
    arena.unboost = res
    return arena


def _arena_or_empty(build: Callable[[], object], numa: int, allow_empty: bool, name: str):
    """The arena ``build`` makes. With ``allow_empty``, a NUMA node without room for one (``ArenaEmpty``) gives an
    empty arena instead: the daemon still says hello and beats, and the directory counts it as a member without
    capacity. Without it, the error stands (the daemon exits)."""
    from .arena import ArenaEmpty, EmptyArena

    try:
        return build()
    except ArenaEmpty as exc:
        if not allow_empty:
            raise
        _log(f"WARNING {name}: no room for an arena on NUMA node {numa} ({exc}): joins without memory (--allow-empty)")
        return EmptyArena(numa, str(exc))


def node_facts(host: str, no_gpus: bool, hello_facts) -> tuple:
    """(capabilities, platform) of its hello. A node none of whose GPUs serves the deployment (``--no-gpus``, the
    launcher's: a memory node) declares no_gpus and the fabric domain of the node alone, ``node:<host>``: no NVLink
    fabric reaches its memory. Otherwise nothing is declared and the fabric is its node's NVLink domain, GPU 0's, read
    without a CUDA context (``hello_facts``: atrium.platform.topology's)."""
    if no_gpus:
        return {P.CAP_NO_GPUS: True}, {"fabric": f"node:{host}"}
    return None, hello_facts(0, host)


def _rails(text: str, numa: int) -> List[int]:
    from .arena import numa_rails

    return [int(x) for x in text.split(",") if x.strip()] if text.strip() else numa_rails(numa)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="atrium host daemon: one NUMA node's host memory of a generation node "
                                             "in the pool, its GPU processes running without atrium")
    ap.add_argument("--numa", type=int, required=True, help="its NUMA node (the arena's memory and its CPUs)")
    ap.add_argument("--service", default=os.environ.get("TRTLLM_ATRIUM_SERVICE", ""),
                    help="the directory service: tcp://host:port or a file it writes (default TRTLLM_ATRIUM_SERVICE)")
    ap.add_argument("--name", default="", help="default hostd-<host name>-<NUMA node>")
    ap.add_argument("--rails", default="", help="its NIC rails, e.g. 0,1 (default: the ones next to its NUMA node)")
    ap.add_argument("--node", default="auto", choices=("auto", "worker", "infra"),
                    help="the NUMA reserve to keep: a node that runs only GPU workers keeps "
                         "TRTLLM_ATRIUM_HOST_NUMA_RESERVE_GIB_WORKER when set (auto: worker unless this node is the "
                         "batch host, the frontend head or the directory's)")
    ap.add_argument("--heartbeat-s", type=float, default=1.0)
    ap.add_argument("--progress-ms", type=float, default=10.0,
                    help="how often its NIC agents handle what peers sent them (new connections)")
    ap.add_argument("--log-s", type=float, default=60.0)
    ap.add_argument("--no-bind", action="store_true", help="do not bind to its NUMA node's CPUs")
    ap.add_argument("--no-gpus", action="store_true",
                    help="no GPU of this node serves the deployment (a memory node): its hello declares no_gpus, so "
                         "its node has no role and its host memory is a host_nogpu demotion target, and names the "
                         "node's own fabric domain (node:<host>: its memory is reached over the NICs only)")
    ap.add_argument("--unique-agent-names", action="store_true",
                    default=os.environ.get("TRTLLM_ATRIUM_HOSTD_UNIQUE_NAMES", "0") not in ("", "0"),
                    help="process-unique NIC agent names, including after pid reuse "
                         "(default TRTLLM_ATRIUM_HOSTD_UNIQUE_NAMES)")
    ap.add_argument("--allow-empty", action="store_true",
                    default=os.environ.get("TRTLLM_ATRIUM_HOSTD_ALLOW_EMPTY", "0") not in ("", "0"),
                    help="a NUMA node without room for an arena: join without memory (0 bytes, capacity 0) instead "
                         "of exiting (default TRTLLM_ATRIUM_HOSTD_ALLOW_EMPTY)")
    ap.add_argument("--require-full-arena", action="store_true",
                    help="exit before registration if the NUMA node could not populate the full requested arena")
    ap.add_argument("--shared", action="store_true",
                    default=(os.environ.get("TRTLLM_ATRIUM_HOSTD_SHARED", "0") or "0").strip() == "1",
                    help="the arena on a memfd that the GPU processes of this node map read-only and read over C2C: "
                         "its descriptor is served on a Unix socket its hello names (hostd_shared); writes stay NIC "
                         "writes (default TRTLLM_ATRIUM_HOSTD_SHARED)")
    ap.add_argument("--shared-dir", default=os.environ.get("TRTLLM_ATRIUM_HOSTD_SHARED_DIR", ""),
                    help="with --shared: the socket as a file in this directory (one every process of the node sees, "
                         "not under /dev/shm) instead of the abstract namespace, for readers in another network "
                         "namespace (default TRTLLM_ATRIUM_HOSTD_SHARED_DIR)")
    ap.add_argument("--device-stage", type=int, default=None,
                    help="a device daemon: the GPU memory of prefill stage S's GPU of this node, taken once that "
                         "stage's KV pool exists (its pool file), as one more arena of this node (hostd/device.py)")
    ap.add_argument("--device-arena-gib", type=float, default=0.0,
                    help="with --device-stage: the device arena's size (default 0: the GPU's free memory)")
    ap.add_argument("--device-margin-gib", type=float, default=2.0,
                    help="with --device-stage: GPU memory always left free (the arena shrinks; under 4 GiB: none)")
    ap.add_argument("--pool-file-dir", default=os.environ.get("ATRIUM_SGL_P_POOL_FILE_DIR", ""),
                    help="with --device-stage: where the stage writes its pool file (default "
                         "ATRIUM_SGL_P_POOL_FILE_DIR)")
    ap.add_argument("--pool-wait-s", type=float, default=2400.0,
                    help="with --device-stage: how long to wait for the pool file (then it joins without memory)")
    a = ap.parse_args(argv)
    t_start = time.time()  # (a pool file older than this daemon is a previous run's)
    if not a.service:
        ap.error("no service address (--service or TRTLLM_ATRIUM_SERVICE)")
    if a.device_stage is not None and a.shared:
        ap.error("--device-stage: a device arena is never lent (--shared)")
    from atrium.service.client import ZmqChannel, env_token, resolve_service

    from .arena import numa_cpus, register

    host = topology.host_name()
    name = a.name or (f"hostd-{host}-{a.numa}" if a.device_stage is None else f"hostd-{host}-dev{a.device_stage}")
    if not a.no_bind:
        cpus = set(numa_cpus(a.numa)) & os.sched_getaffinity(0)
        if cpus:
            os.sched_setaffinity(0, cpus)
        else:
            _log(f"{name}: none of NUMA node {a.numa}'s CPUs is allowed here: not bound")
    tls = os.environ.get("TRTLLM_ATRIUM_HOSTD_NIC_TLS", "rc,self")
    if a.device_stage is None:
        arena, lend = _host_arena(a, host, name)
        rails, reg = _rails(a.rails, a.numa), {}
    else:
        from .device import open_device_arena

        arena, gpu = open_device_arena(a.device_stage, host, a.numa, a.pool_file_dir, t_start, a.pool_wait_s,
                                       a.device_arena_gib, a.device_margin_gib, name, _log)
        lend, rails = None, ([int(x) for x in a.rails.split(",") if x.strip()] if a.rails.strip() else
                             [topology.rails().of_gpu(gpu)] if gpu is not None else [])
        reg = {"kind": "VRAM", "device": arena.device, "host_rows": [arena.gens_mem]} if arena.size else {}
        if "cuda_copy" not in tls.split(","):  # (UCX's CUDA memory detection, for the VRAM registration)
            tls += ",cuda_copy"
    t0 = time.monotonic()
    agents = (register(arena, rails, name, tls=tls, log=_log, unique_names=a.unique_agent_names, **reg)
              if arena.size else [])
    if agents:
        _log(f"{name}: registered with the NICs of rails {rails} in {time.monotonic() - t0:.1f} s "
             f"({len(agents[0][1].dram_bounds()) // 2} pieces per rail), no progress thread; threads: {_threads()}")
    try:  # (a deployment token that is not the address file's: another deployment's directory)
        addr, token = resolve_service(a.service, token=env_token())
    except ValueError as exc:
        _log(f"{name}: {exc}")
        sys.exit(2)
    ch = ZmqChannel(addr, name)
    from atrium.platform.topology import hello_facts

    caps, platform = node_facts(host, a.no_gpus, hello_facts)
    d = HostDaemon(name, host, a.numa, arena, agents, ch, heartbeat_s=a.heartbeat_s, token=token, platform=platform,
                   capabilities=caps, shared=lend, optional=a.device_stage is not None)
    stop = []
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: stop.append(1))
    d.hello()
    t_log = time.monotonic()
    while not stop and d.refused is None:
        d.pump(a.progress_ms / 1e3)
        if time.monotonic() - t_log >= a.log_s:
            t_log = time.monotonic()
            _log(d.stats_line())
    _log(f"{name}: stopping: {d.stats_line()}")
    if d.refused is None:
        d.bye()
    ch.close()
    if lend is not None:
        lend.close()
    if d.refused is not None:
        sys.exit(2)  # (it never joined: a launcher sees the daemon fail)


def _host_arena(a, host: str, name: str) -> tuple:
    """(arena, the socket it is lent on or None) of a host daemon: its NUMA node's memory, sized and populated."""
    from .arena import HostArena, size_arena

    if a.node == "auto":
        from atrium.platform.hostmem import node_infra

        infra = node_infra(host, "hostd", [])
        worker = not infra
    else:
        infra, worker = a.node, a.node == "worker"
    from atrium.platform import unboost

    ub = unboost.enabled() and not os.environ.get("TRTLLM_ATRIUM_HOST_GIB", "").strip()
    grow = ub and unboost.grows()  # (TRTLLM_ATRIUM_HOST_UNBOOST_GROW=0: cleared, the arena keeps the full reserve)
    nbytes, reserve, sizing = size_arena(a.numa, worker, less=unboost.max_boost(a.numa) if grow else 0,
                                         unboost_paths=_unboost_paths() if ub else None)
    sizing["infra"] = infra or ""
    _log(f"{name}: host arena sizing {sizing}")

    make = [HostArena]
    if a.shared:  # (a memfd: shared.py; hugetlb pages where the NUMA node's free ones hold it)
        from .shared import SharedArena, hugetlb_page

        make[0] = functools.partial(SharedArena, name=name, hugetlb=hugetlb_page(a.numa, nbytes))

    def build():
        if not ub:
            return make[0](nbytes, a.numa, floor=reserve)
        ar = _unboosted_arena(nbytes, a.numa, reserve, sizing.get("low_reserve", reserve), make=make[0])
        _log(f"{name}: watermark boost {ar.unboost}")
        return ar

    try:
        arena = _arena_or_empty(build, a.numa, a.allow_empty, name)
    except OSError as exc:
        if make[0] is HostArena:
            raise
        _log(f"WARNING {name}: no shared arena ({exc!r}): an anonymous one, reached over the NIC only")
        make[0] = HostArena
        arena = _arena_or_empty(build, a.numa, a.allow_empty, name)
    if a.require_full_arena and arena.size < (arena.requested_size if arena.size else nbytes):
        message = (f"{name}: NUMA node {a.numa} requested {nbytes} arena bytes, "
                   f"populated {arena.size}: {arena.stopped}")
        arena.close()
        raise SystemExit(message)
    pages = f", {arena.pages()}" if hasattr(arena, "pages") else ""
    pages += f", reclaimed at its floor: {arena.reclaimed}" if getattr(arena, "reclaimed", None) else ""
    _log(f"{name}: host arena of {arena.size / (1 << 30):.1f} GiB on NUMA node {a.numa} at {arena.base:#x}, populated "
         f"in {arena.populate_s:.1f} s{' (stopped: ' + arena.stopped + ')' if arena.stopped else ''}{pages}")
    lend = None
    if getattr(arena, "sealed", False):
        from .shared import serve

        try:
            lend = serve(arena, name, a.shared_dir)
            _log(f"{name}: the arena is lent to the GPU processes of this node on {lend.name}")
        except OSError as exc:
            _log(f"WARNING {name}: the shared arena's socket failed ({exc!r}): its arena is reached over the NIC only")
    return arena, lend


if __name__ == "__main__":
    main()
