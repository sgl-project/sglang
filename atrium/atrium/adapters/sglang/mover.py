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
"""The mover of one SGLang GPU process (``SglMover``): its KV pool buffers and host arena as slot stores, its NIXL
agents, its peers; prefill loads over the NICs (``loads.Loads``), decode demotions (``demotions.Demotions``), the
probes of its sources (``probes.Probes``).

SGLang keeps one contiguous tensor per KV buffer; page ``p`` of a buffer is the ``page_bytes`` bytes at ``base + p *
page_bytes``, the same page id in every buffer (the shared mover's ``SlotStore`` with one layer group, 0). Buffers are
matched across processes by ``key`` (the same string on prefill stages, decode ranks and host arenas for the same
layer's data), never by position: a prefill stage holds only its layers' buffers and reads exactly those from a decode
rank or a host arena that holds all of them.

A decode rank's host arena is plain pinned memory (cudaHostAlloc on the GPU's NUMA node; ``ATRIUM_SGL_ARENA_GIB``),
one region per buffer, registered with this rank's NIXL agent in slot-aligned pieces under 2 GiB so a prefill stage
can read it. ``ATRIUM_SGL_ARENA_ALLOC=mmap``: private anonymous memory instead (populated under the same NUMA policy on
``ATRIUM_SGL_ARENA_POPULATE_THREADS`` (16) threads, then ``cudaHostRegister``): the driver's own pinned allocation
counts as shared memory in the kernel, which keeps trying to compact around it. Its slots are laid out from the top
down (slot ``s`` at position ``slots - 1 - s``; the arena says ``mirror``, ``ATRIUM_SGL_ARENA_MIRROR=0`` turns
it off): the service hands a block run its slots in descending order while SGLang hands out pages in ascending order,
and only runs that step the same way on both sides merge into one range. Every reader of such an arena is a process
of this adapter, which honours the field; the service selects it for host daemons when every engine rank declares
``host_mirror``. The service still carves its buffer regions bottom-up; READ and WRITE translate logical slots
within each region together.

Second rail (``ATRIUM_SGL_NIC_RAILS=2`` on decode ranks): a decode rank registers its pool and arena with a second
agent on the other rail of its socket and publishes both; a prefill stage reads a decode rank over the rail of that
rank's socket with its own rail's parity (the second agent when the two parities differ).

Connections. A changed GPU owner stays unreadable until its matching PEER_EXPORT attaches; a host daemon
connects from its complete READY arena descriptor. Connection work runs on the rank's pool thread,
never on the read path.
A connect that does not return within the shared mover's opt-in
time-out (``TRTLLM_ATRIUM_NIC_CONNECT_TIMEOUT_S``) leaves the peer unreachable and every agent of this process
unusable (a NIXL call that never returned may hold the agent). ``ATRIUM_SGL_NIC_PROGRESS_US`` (unset: NIXL's 0): the
delay of the NIXL progress thread of every agent this process makes; at 0 that thread spins on one core.

Wire shapes. ``desc()`` is merged into HELLO: ``nic`` {"meta": NIXL metadata, "dram_bounds": host registration edges},
``export`` (buffers by key, their registration edges, the CUDA ordinal) and ``arena`` (the service's arena fields,
its ``regions`` by key, ``mirror`` mapping and ``blob`` export handle or None). The service relays ``export`` + ``nic``
in PEER_EXPORT (``on_peer``) and every arena in READY (``on_ready``). A host source's pages and a demotion's
destination slots are global slots (arena << 32 | slot).
"""

import collections
import ctypes
import dataclasses
import logging
import os
import socket
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Optional, Sequence, Tuple

from atrium.mover.nic import REG_MAX, second_rail
from atrium.mover.slots import SlotStore
from atrium.platform import topology

from .arenamem import (alloc_plain, arena_carve, arena_group_slots, bind_device, cuda_rt, numa_cpus, page_numa,
                       set_mempolicy_bind, set_mempolicy_default)
from .demotions import Demotions
from .loads import Loads
from .nicdrain import PENDING_RETRY_LONG, NicDrain, NicDraining  # noqa: F401 - (re-exported)
from .nicagent import IB_SYS, NIC_ENV, NixlAgent, arena_numa, nic_devices, nic_port, physical_gpu
from .peerhandles import PeerHandle, PeerHandles
from .probes import Probes
from .rankstate import OWNER_BOOT_FIELD
from .settings import GATHER_ENV, MoverSettings, RankSettings
from .slotgens import SlotGenWriter

__all__ = ["Buf", "GATHER_ENV", "SglMover"]

log = logging.getLogger("atrium.sglang.mover")

GATHER_MAX_PAGES = 65536  # pages of one native call (their numbers are on the device meanwhile)


@dataclasses.dataclass(frozen=True)
class Buf:
    """One KV buffer: page ``p`` at ``base + p * page_bytes``; ``layer`` = the model layer it belongs to (the notify
    layer of a prefill stage is its position among the stage's layers)."""

    key: str
    layer: int
    base: int
    page_bytes: int
    num_pages: int
    lg: int = 0  # its layer group (a window pool's buffers: 1, with their own page ids)


def _bufs(layout) -> List[Buf]:
    """Buffers of a layout: a ``Buf`` list, or anything with ``bufs`` / ``buffers`` of objects carrying key, layer,
    base, page_bytes (or slot_bytes) and num_pages (or num_slots)."""
    src = layout
    for name in ("bufs", "buffers"):
        if hasattr(layout, name):
            src = getattr(layout, name)
            src = src() if callable(src) else src
            break
    out = []
    for b in src:
        if isinstance(b, Buf):
            out.append(b)
            continue
        pb = getattr(b, "page_bytes", None) or getattr(b, "slot_bytes")
        n = getattr(b, "num_pages", None) or getattr(b, "num_slots")
        out.append(Buf(str(b.key), int(getattr(b, "layer", getattr(b, "layer_id", -1))), int(b.base), int(pb), int(n),
                       int(getattr(b, "lg", 0))))
    return out


class SglMover(Probes, Loads, Demotions, NicDrain):
    """One per SGLang GPU process (module doc). ``role``: "ctx" (a prefill stage: loads) or "gen" (a decode rank:
    arena, demotions, a read source). ``device``: the process's CUDA ordinal of its GPU; ``rail``: the node's GPU index
    (default: from CUDA_VISIBLE_DEVICES)."""

    def __init__(self, layout, device: int, role: str, cfg: Optional[dict] = None, rail: Optional[int] = None,
                 name: Optional[str] = None, nixl=None, notify_hub=None, pacer=None, epoch=None):
        self.device = int(device)
        self.rail = int(physical_gpu(self.device) if rail is None else rail)
        self.role = role
        self.bufs: List[Buf] = _bufs(layout)
        if not self.bufs:
            raise ValueError("mover: the layout has no buffers")
        keys = [b.key for b in self.bufs]
        if len(set(keys)) != len(keys):
            raise ValueError("mover: duplicate buffer keys")
        self.by_key: Dict[str, Buf] = {b.key: b for b in self.bufs}
        self.num_pages = min(b.num_pages for b in self.bufs)
        self.page_bytes = int(sum(b.page_bytes for b in self.bufs))  # this process's bytes per page (all its buffers)
        self.grouped = len({b.lg for b in self.bufs}) > 1  # two layer groups (CAP_GROUPED_REGIONS)
        layers = sorted({b.layer for b in self.bufs})
        #: notify layer of a model layer (its position among this process's layers)
        self.layer_index: Dict[int, int] = {layer: i for i, layer in enumerate(layers)}
        self.nlayers = len(layers)
        self.name = name or f"atrium-{role}-{socket.gethostname()}-{os.getpid()}-{self.device}"
        self.cfg = dict(cfg or {})
        self.owner_boot = RankSettings.read("owner_boot")
        self._nixl_mod = nixl
        self.nic: Optional[NixlAgent] = None
        self.nic2: Optional[NixlAgent] = None  # a decode rank's agent on the other rail of its socket
        self.posters: List[NixlAgent] = []  # a prefill stage's agents that post reads (the first is ``nic``)
        self._poster_names: List[Dict[str, object]] = []  # per poster after the first: peer -> its remote agent
        self.wnic: Optional[NixlAgent] = None  # demotions over the NIC on an agent of their own (demotions.py)
        self._wnames: Dict[str, object] = {}  # peer -> its remote agent on ``wnic``
        self._post_pool: Optional[ThreadPoolExecutor] = None
        self.port: Optional[dict] = None  # this rail's device as sysfs shows it (open)
        #: peer name -> {"md", "hbm": {key: (base, page bytes, pages)} | None, "hbm_bounds", "device",
        #: "host": the same for its arena | None, "host_bounds", "host_mirror", "host_mem": its (NIXL kind, device)}
        self.peers: Dict[str, dict] = {}
        self._peer_names: Dict[str, object] = {}
        self._pending_peers = {}
        self._pending_checks = {}
        self._drains = collections.deque()  # agents with queued drain marks (nicdrain.py): failure path only
        self._drain_peers = {}  # peer -> its drain: the pool thread's alone (nicdrain.py)
        self._draining_peers = frozenset()
        #: READY owner identities; retired owners remain unreadable until their full export is connected.
        self._peer_boots: dict[str, str] = {}
        #: Owners whose full export must attach before an arena-only READY can reconnect them.
        self._awaiting_exports: set = set()
        #: peers this process cannot read or write (a connection that failed or never came back): peer -> why.
        #: A read or a demotion naming one fails at once, before anything is posted.
        self.unreachable: Dict[str, str] = {}
        self._nic_stuck = ""  # an agent of this process is inside a connect that never returned: nothing is posted
        self.stage = getattr(layout, "stage", None)  # the prefill stage (for the probe lines)
        #: "<peer>/<hbm|host>" -> (ok, why, ms) of the probe read of that source over its current connection
        self.probes: Dict[str, tuple] = {}
        self._probe_buf = None  # (address, mapping) of the scratch page the probes read into (open)
        self._probe_pending = None  # failed scratch registration retained until rollback succeeds
        self._probe_mem = ("DRAM", 0)  # the scratch's kind of memory and device
        self._group_peers: collections.OrderedDict = collections.OrderedDict()  # id(notify group) -> peers it reads
        self._probe_expect: set = set()  # the sources READY announced
        self._probe_said = None
        self.arenas: Dict[int, str] = {}  # arena index (READY) -> owner's peer name
        self.own_arena: Optional[int] = None
        self.reads_peers = False  # a decode rank that lands hit prefixes reads as a prefill stage does (genland)
        self.arena: Optional[dict] = None
        self._arena_mem = None
        self._arena_pinned = set()
        self._arena_regs = []
        self.slot_gens = None  # ATRIUM_SGL_READ_AT_PICK on a decode rank: its host-slot generations (slotgens.py)
        self.gather = None  # the page gather of the own arena (ATRIUM_SGL_HOST_COPY_GATHER=1), or None
        self.gather_why = ""  # why there is none although it was asked for
        self.gather_info: dict = {}  # its batch, memory, threads, kernel
        self._hub = notify_hub
        self._pacer = pacer
        self._arena_desc: Dict[int, dict] = {}  # READY's arena entries (a decode rank connects to one when it writes)
        self._lock = threading.Lock()
        self.last_error: Optional[str] = None  # why the latest failed demotion failed
        self.stats = {"loads": 0, "load_bytes": 0, "load_xfers": 0, "load_descs": 0, "load_errors": 0, "demotes": 0,
                      "demote_bytes": 0, "demote_errors": 0, "nic_demotes": 0, "nic_demote_bytes": 0,
                      "nic_demote_xfers": 0, "nic_demote_descs": 0, "nic_post_us": 0, "connect_errors": 0,
                      "connect_deferred": 0, "nic_idle_queued_us": 0,
                      "connect_pending": 0, "connect_pending_long": 0, "connect_deferred_long": 0,
                      "probe_failures": 0, "demote_hung": 0, "demote_hung_ended": 0, "demote_unquiet_posts": 0,
                      "demote_unquiet_polls": 0, "isolated_refused": 0,
                      "desc_fenced": 0}
        self._peer_handles = PeerHandles(self.stats)
        self.epoch, self._epoch_agents, self._epoch_registrations = epoch, [], []
        self._init_demotions()
        self.epoch_reader = self.read_checks = None
        if epoch is not None:
            from .exportepoch import EpochReader, ReadChecks

            self.epoch_reader, self.read_checks = EpochReader(self), ReadChecks(self)
            epoch.movers.append(self)

    # ------------------------------------------------------------------ set-up
    def open(self, arena_bytes: int = 0) -> "SglMover":
        """NIXL agent on this GPU's rail, pools registered (VRAM); on a decode rank with ``arena_bytes`` a host arena
        (pinned, this socket) registered (DRAM). A prefill stage also makes the process's notify hub here (not at its
        first batch)."""
        dev = nic_devices(self.rail)
        self.port, *planes = [nic_port(d) for d in dev.split(",")]  # (a plane list: every port of the rail)
        if os.path.isdir(IB_SYS) and not all(p["present"] for p in (self.port, *planes)):
            raise RuntimeError(f"mover: rail {self.rail} device {dev} is not on this node ({NIC_ENV}); it has "
                               f"{sorted(os.listdir(IB_SYS))}")
        agent_name = f"{self.name}-{os.urandom(12).hex()}" if self.owner_boot else self.name
        self.nic = NixlAgent(agent_name, dev, nixl=self._nixl_mod)
        if self.role == "gen" and MoverSettings.read("nic_rails") >= 2:
            self.nic2 = NixlAgent(agent_name + "-r2", nic_devices(second_rail(self.rail)), nixl=self._nixl_mod)
        for nic in self._nics():
            for b in self.bufs:
                nic.register_slots(b.base, b.page_bytes, b.num_pages, "VRAM", self.device)
        if arena_bytes and self.role == "gen":
            self._open_arena(int(arena_bytes))
            if self.arena is not None and self.grouped and MoverSettings.read("gather"):
                self.gather_why = "the page gather copies one layer group"
            elif self.arena is not None and MoverSettings.read("gather"):
                self._open_gather()
        if self.role == "gen" and MoverSettings.read("nic_write_agent"):
            self.wnic = NixlAgent(f"{agent_name}-w", dev, nixl=self._nixl_mod)
            for b in self.bufs:
                self.wnic.register_slots(b.base, b.page_bytes, b.num_pages, "VRAM", self.device)
        if self.role == "gen" and RankSettings.read("read_at_pick"):
            self.slot_gens = SlotGenWriter(self.arena, max(b.num_pages for b in self.bufs),
                                           self._nics() + ([self.wnic] if self.wnic is not None else []))
        k = MoverSettings.read("nic_posters") if self.role == "ctx" else 1
        self.posters = [self.nic]
        for i in range(1, k):
            nic = NixlAgent(f"{agent_name}-p{i}", dev, nixl=self._nixl_mod)
            for b in self.bufs:
                nic.register_slots(b.base, b.page_bytes, b.num_pages, "VRAM", self.device)
            self.posters.append(nic)
            self._poster_names.append({})
        if k > 1:
            self._post_pool = ThreadPoolExecutor(k - 1, "atrium-p-post", bind_device, (self.device,))
        for nic in [*self.posters, *([self.wnic] if self.wnic is not None else [])]:
            nic.on_drain = self._on_drain  # (a peer whose transfer failed drains: nicdrain.py)
        if self.epoch is not None:
            self._epoch_agents = self._nics() + self.posters[1:] + ([self.wnic] if self.wnic is not None else [])
            for nic in self._epoch_agents:
                self.epoch.register(nic)
        if MoverSettings.read("nic_probe"):
            self._open_probe()
        if self.role == "ctx":
            hub = self.hub()
            if not self.nic.strict and hub.native:  # the completion thread polls while this agent posts
                hub.native, hub.why = False, "NIXL agent without strict sync: Python poller"
            elif hub.native:
                hub.prepare(self.nic.agent)
        if self.epoch is not None:
            self.epoch_reader.reserve(max(b.num_pages for b in self.bufs))
            self._epoch_registrations = [{"agent": nic.name, "meta": nic.metadata()} for nic in self._epoch_agents]
        return self

    def _nics(self) -> list:
        return [n for n in (self.nic, self.nic2) if n is not None]

    def hub(self):
        if self._hub is None:
            from . import notify

            self._hub = notify.hub(**({"native": False} if self.role == "gen" and self.owner_boot else {}))
        return self._hub

    def _open_arena(self, nbytes: int, *, flat: bool = False) -> None:
        group_slots = arena_group_slots(self.bufs, nbytes) if self.grouped and not flat else None
        slots = int(nbytes // self.page_bytes) if group_slots is None else group_slots[min(group_slots)]
        if slots <= 0 or (group_slots is not None and min(group_slots.values()) <= 0):
            return
        rt = cuda_rt()
        numa = arena_numa(self.rail)
        how = MoverSettings.read("arena_alloc")
        bound = set_mempolicy_bind(numa)
        regions: Dict[str, Tuple[int, int, int]] = {}
        mems = self._arena_mem = []
        pieces = [("blocks", self.page_bytes)] if flat else [(b.key, b.page_bytes) for b in self.bufs]
        sizes = [slots * pb for _, pb in pieces]  # one region per buffer, or one flat split-group arena
        if group_slots is not None:  # one allocation, carved by the reference carve
            pieces = [("grouped", 1)]
            sizes = [sum(group_slots[b.lg] * b.page_bytes for b in self.bufs)]
        threads = MoverSettings.read("arena_populate_threads")
        t0 = t1 = time.monotonic()
        try:
            if how == "mmap" and threads > 0:
                # private anonymous memory touched on several threads at once: one thread clearing hundreds of GiB of
                # 64 KB pages takes minutes, four ranks of a node doing it together more
                mems, how_ = alloc_plain(sizes, numa, False, threads)
                self._arena_mem = mems
                bound = bound and how_["bound"]
                t1 = time.monotonic()
            for i, ((key, pb), size) in enumerate(zip(pieces, sizes)):
                if how == "mmap":  # anonymous memory, populated under the policy, then pinned and mapped for the GPU
                    import mmap

                    if threads > 0:
                        ptr = mems[i][0]
                    else:
                        m = mmap.mmap(-1, size, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS | mmap.MAP_POPULATE)
                        ptr = ctypes.addressof(ctypes.c_char.from_buffer(m))
                        mems.append((ptr, m))
                    # (a child of a fork would get its own copy of every pinned page: it does not inherit them)
                    ctypes.CDLL(None, use_errno=True).madvise(ctypes.c_void_p(ptr), ctypes.c_size_t(size), 10)
                    (err,) = rt.cudaHostRegister(ptr, size, rt.cudaHostRegisterPortable | rt.cudaHostRegisterMapped)
                else:
                    err, ptr = rt.cudaHostAlloc(size, rt.cudaHostAllocPortable | rt.cudaHostAllocMapped)
                if err != rt.cudaError_t.cudaSuccess:
                    raise RuntimeError(f"host arena ({how}): {size} B for {key}: {err}")
                if how == "mmap":
                    self._arena_pinned.add(int(ptr))
                else:
                    mems.append((int(ptr), None))
                regions[key] = (int(ptr), pb, slots)
            if group_slots is not None:
                regions = arena_carve(self.bufs, regions.pop("grouped")[0], group_slots)
        except Exception:
            self._close_arena()
            raise
        finally:
            if bound:
                set_mempolicy_default()
        try:
            t2 = time.monotonic()
            for nic in self._nics():
                for key, (base, pb, n) in regions.items():
                    per = max(1, REG_MAX // pb)
                    rows = [(base + i * pb, min(per, n - i) * pb)
                            for i in range(0, n, per)]
                    nic.register_slots(base, pb, n, "DRAM")
                    self._arena_regs.append((nic, rows))
            #: seconds: touching the pages (mmap on several threads), allocating / pinning them, the NIC registration
            times = {"populate_s": round(t1 - t0, 1), "pin_s": round(t2 - t1, 1),
                     "nic_s": round(time.monotonic() - t2, 1)}
            log.info("ATRIUM_SGL mover %s: host arena %d slots (%s, %d threads): %s",
                     self.name, slots, how, threads, times)
            first = next(iter(regions.values()))[0]
            self.arena = {"slots": slots, "numa": numa, "numa_bound": bound,
                          "numa_seen": page_numa(first), "alloc": how,
                          "times": times, "regions": regions,
                          "mirror": MoverSettings.read("arena_mirror"),
                          **({"group_slots": group_slots} if group_slots is not None else {})}
        except Exception:
            self._close_arena()
            raise

    def _open_gather(self) -> None:
        """The page gather of this rank's arena (``atrium.mover.pagegather``), its memory taken here: one batch of HBM
        staging (``ATRIUM_SGL_HOST_COPY_GATHER_MIB``, 64 MiB of whole pages) plus 512 KB of page numbers, and two
        batches of pinned host staging on the arena's NUMA node; ``ATRIUM_SGL_HOST_COPY_SCATTER_THREADS`` (2) threads
        of that node scatter, the kernel on ``ATRIUM_SGL_HOST_COPY_GATHER_CTAS`` (4) blocks. Anything that fails
        leaves the demotions on the batched copy (``gather_why``)."""
        try:
            import numpy as np
            import torch

            from atrium.mover.pagegather import GatherStage, gather_kernel

            batch = max(1, (MoverSettings.read("gather_mib") << 20) // self.page_bytes)
            nbytes, rt, host = batch * self.page_bytes, cuda_rt(), []
            with torch.cuda.device(self.device):
                stage = torch.empty(nbytes, dtype=torch.uint8, device=f"cuda:{self.device}")
                pages = torch.empty(GATHER_MAX_PAGES, dtype=torch.int64, device=f"cuda:{self.device}")
                fn, mod, arch = gather_kernel(self.device)  # (after the first allocation: the context is current)
                bound = set_mempolicy_bind(self.arena["numa"])
                try:
                    for _ in range(2):
                        err, ptr = rt.cudaHostAlloc(nbytes, rt.cudaHostAllocPortable | rt.cudaHostAllocMapped)
                        if err != rt.cudaError_t.cudaSuccess:
                            raise RuntimeError(f"host staging: {nbytes} B: {err}")
                        host.append(int(ptr))
                        self._arena_mem.append((int(ptr), None))  # freed with the arena
                finally:
                    if bound:
                        set_mempolicy_default()
                g = GatherStage([b.base for b in self.bufs], [b.page_bytes for b in self.bufs],
                                [self.arena["regions"][b.key][0] for b in self.bufs], host, batch,
                                pool_pages=min(b.num_pages for b in self.bufs), slots=self.arena["slots"],
                                threads=MoverSettings.read("scatter_threads"),
                                max_pages=GATHER_MAX_PAGES, fn=fn, cpus=numa_cpus(self.arena["numa"]),
                                ctas=MoverSettings.read("gather_ctas"),
                                dev_pages=pages.data_ptr(), dev_stage=stage.data_ptr())
                tab = torch.from_numpy(g.table().view(np.int64)).to(f"cuda:{self.device}")
                g.cfg.tab, g.keep = tab.data_ptr(), (mod, stage, pages, tab)
            self.gather = g
            self.gather_info = {"batch_pages": batch, "hbm_bytes": nbytes + 8 * GATHER_MAX_PAGES,
                                "host_bytes": 2 * nbytes, "threads": g.threads, "kernel": arch,
                                "cpus": len(numa_cpus(self.arena["numa"]))}
            log.info("ATRIUM_SGL mover %s: page gather on: %s", self.name, self.gather_info)
        except Exception as e:  # noqa: BLE001 - the demotions stay on the batched copy
            self.gather_why = repr(e)
            log.error("ATRIUM_SGL mover %s: page gather asked for (%s=1) but off: %r", self.name, GATHER_ENV, e)

    def native_post(self, nic, *args):
        """The one door of every native READ and WRITE of this process (loads, posters, probes, demotions): none goes
        through once its agents are isolated (``_nic_stuck``: a connect that did not return may still hold one of
        them), whatever prepared or queued it before."""
        if self._nic_stuck:
            self.stats["isolated_refused"] += 1
            raise RuntimeError(f"NIC agents isolated ({self._nic_stuck}): nothing is posted")
        return nic.post(*args)

    def _replace_post_pool(self) -> None:
        """After a submit to the posting pool raised (``Loads._post_layer``): the pool is retired first (its queued
        helpers cancelled, those running joined; a helper the layer gave up on posts nothing either way), then a new
        one takes the next layer's posts."""
        self._post_pool.shutdown(wait=True, cancel_futures=True)
        self._post_pool = ThreadPoolExecutor(len(self.posters) - 1, "atrium-p-post", bind_device, (self.device,))

    def _close_arena(self) -> None:
        """Release owned arena resources after close or a partial open."""
        if self.slot_gens is not None:
            self.slot_gens.close()
        while self._arena_regs:
            nic, rows = self._arena_regs[0]
            nic.deregister(rows, "DRAM")
            self._arena_regs.pop(0)  # retry only registrations that have not been removed
        if self._arena_mem:
            rt = cuda_rt()
            for ptr, m in self._arena_mem:
                if m is None:
                    rt.cudaFreeHost(ptr)
                else:
                    if ptr in self._arena_pinned:
                        rt.cudaHostUnregister(ptr)
                    m.close()
        self._arena_mem = None
        self._arena_pinned.clear()
    def close(self, *, invalidate: bool = True) -> None:
        if self.epoch is not None:
            if self not in self.epoch.movers:
                return
            with self._lock:
                self._closing = True
                busy = bool(self._jobs or self._polling or self.epoch_reader.pending())
            if invalidate:  # A failed, unannounced open has granted no memory to readers.
                self.epoch.bump()
            if busy:
                raise RuntimeError("mover close: transfers still own their sources and destinations")
        if (checks := getattr(self, "native_checks", None)) is not None:
            checks.close_mover()
        if self._post_pool is not None:
            self._post_pool.shutdown(wait=False)
        if self._pacer is not None:
            self._pacer.close()
        if self.gather is not None:
            self.gather.close()
        self._rollback_probe()
        self._close_arena()
        if self.epoch is not None:
            self.epoch.movers.remove(self)
            self.epoch.readers.remove(self.epoch_reader)
            self.epoch.agents[:] = [nic for nic in self.epoch.agents if nic not in self._epoch_agents]
            self._epoch_agents.clear()
    # ------------------------------------------------------------------ stores and descriptions
    def _store(self, kind: str, regions: Dict[str, Tuple[int, int, int]], keys: Sequence[str], owner: str,
               device: int = 0) -> SlotStore:
        groups, n = {}, {}
        for k in keys:  # (a key's group is this process's buffer of that key's: keys name the same data everywhere)
            lg = self.by_key[k].lg
            groups[lg] = groups.get(lg, ()) + ((int(regions[k][0]), int(regions[k][1])),)
            n[lg] = min(n.get(lg, int(regions[k][2])), int(regions[k][2]))
        return SlotStore(kind, device, groups, n, owner)

    def stores(self) -> Dict[str, SlotStore]:
        keys = [b.key for b in self.bufs]
        hbm = {b.key: (b.base, b.page_bytes, b.num_pages) for b in self.bufs}
        out = {"hbm": self._store("gpu", hbm, keys, self.name, self.device)}
        if self.arena:
            out["host"] = self._store("host", self.arena["regions"], keys, self.name)
        for peer, d in self.peers.items():
            mine = [k for k in keys if d["hbm"] and k in d["hbm"]]
            if mine:
                out[f"{peer}/hbm"] = self._store("peer", d["hbm"], mine, peer, d["device"])
            if d["host"] and all(k in d["host"] for k in keys):
                out[f"{peer}/host"] = self._store("host", d["host"], keys, peer)
        return out

    def desc(self) -> dict:
        """HELLO fields (module doc): ``nic``, ``export`` and, on a decode rank with an arena, ``arena`` with its
        ``regions`` (protocol CAP_ARENA_REGIONS: {key: [address, bytes per page, slots]}). An agent a connect past its
        time-out holds, with no metadata read before (``NixlAgent.metadata``), is said to have no NIC: ``nic`` None."""
        from .agentlock import AgentFenced

        nic = self.nic
        n2 = self.nic2
        fenced = False
        try:
            meta = None if nic is None else nic.metadata()
            meta2 = None if n2 is None else n2.metadata()
        except AgentFenced:
            self.stats["desc_fenced"] += 1
            fenced = True
        out = {"nic": None if nic is None or fenced else {
                   "meta": meta, "devices": nic.env["UCX_NET_DEVICES"], "meta2": meta2,
                   "devices2": None if n2 is None else n2.env["UCX_NET_DEVICES"]},
               "export": {"device": self.device, "rail": self.rail, "host": topology.host_name(),
                          "bufs": {b.key: [b.base, b.page_bytes, b.num_pages] for b in self.bufs},
                          "bounds": [] if nic is None else nic.vram_bounds()},
               "arena": None}
        if self.arena:
            a = self.arena
            hb = [] if nic is None else nic.dram_bounds()
            gs = a.get("group_slots")
            out["arena"] = {"size": a["slots"] * self.page_bytes if gs is None else
                            sum(gs[b.lg] * b.page_bytes for b in self.bufs),
                            "num_slots": {"0": a["slots"]} if gs is None else {str(lg): n for lg, n in gs.items()},
                            "numa": a.get("numa"), "base": 0,
                            "regions": {k: [int(x) for x in v] for k, v in a["regions"].items()},
                            "blob": None, "mirror": bool(a.get("mirror")),
                            **({"gens": self.slot_gens.layout()} if self.slot_gens is not None else {})}
            if out['nic'] is not None:
                out['nic']['dram_bounds'] = hb
        if self.epoch is not None:
            if not fenced:
                for registration, nic in zip(self._epoch_registrations, self._epoch_agents):
                    if nic is self.nic:
                        registration["meta"] = meta
                    elif nic is self.nic2:
                        registration["meta"] = meta2
            out["read_epoch"] = self.epoch.metadata([dict(r) for r in self._epoch_registrations])
        return out

    def connect(self, peer: str, desc: dict) -> None:
        """A peer process by its ``desc()``, or by the parts of it the service relays (``on_peer``, ``on_ready``): a
        rank's pool (``export``) and arena, or a host daemon's arena (its READY entry: ``regions``, ``nic_bounds``).
        A restarted owner needs its matching PEER_EXPORT before an arena-only READY can attach it."""
        if not self.owner_boot and OWNER_BOOT_FIELD in desc:
            desc = {k: v for k, v in desc.items() if k != OWNER_BOOT_FIELD}
        if self.owner_boot and (desc.get(OWNER_BOOT_FIELD) is not None
                                or self.peers.get(peer, {}).get(OWNER_BOOT_FIELD) is not None):
            return self._connect_owned(peer, desc)
        if peer in self._awaiting_exports and not desc.get("export"):
            return
        d = self.peers.setdefault(peer, {"md": None, "hbm": None, "hbm_bounds": [], "device": 0, "host": None,
                                         "host_bounds": [], "host_mirror": False})
        ex, ar, nic = desc.get("export"), desc.get("arena"), desc.get("nic")
        if self.epoch is not None or "read_epoch" in desc:
            d["read_epoch"] = desc.get("read_epoch")
        if ex:
            d["hbm"] = {k: tuple(int(x) for x in v) for k, v in ex["bufs"].items()}
            d["hbm_bounds"], d["device"] = list(ex.get("bounds") or ()), int(ex.get("device", 0))
            d["rail"] = ex.get("rail")
        if ar:
            regions = ar.get("regions") or {}
            d["host"] = {k: tuple(int(x) for x in v) for k, v in regions.items()} or None
            d["host_bounds"] = list(ar.get("nic_bounds") or (
                nic.get("dram_bounds") if isinstance(nic, dict) else ()) or ())
            d["host_mirror"], d["host_mem"] = bool(ar.get("mirror")), (ar.get("mem", "DRAM"), int(ar.get("device", 0)))
        md = nic.get("meta") if isinstance(nic, dict) else nic
        md2 = nic.get("meta2") if isinstance(nic, dict) else None
        if isinstance(nic, dict) and nic.get("rail") is not None and d.get("rail") is None:
            d["rail"] = nic["rail"]
        if md2 and d.get("rail") is not None and (self.rail ^ d["rail"]) & 1:
            md, d["rail2"] = md2, True  # the rail of the peer's socket with this rail's parity
        elif d.get("rail2"):
            md = None  # (a READY arena entry after the PEER_EXPORT: it names the first agent only)
        if md and self.nic is not None and bytes(md) != d["md"]:
            d["md"], d["probed"] = bytes(md), set()
            for kind in ("hbm", "host"):
                self.probes.pop(f"{peer}/{kind}", None)  # (answers over the connection that is gone)
            if not ex:  # another process under this name: the pool it had is gone, its PEER_EXPORT brings the new one
                d["hbm"], d["hbm_bounds"] = None, []
            self.unreachable.pop(peer, None)
            d[OWNER_BOOT_FIELD] = desc.get(OWNER_BOOT_FIELD)
            self._attach(peer, d)
        self._probe(peer, d)

    def read_refusal(self, owner: str):
        """Why a new read cannot be accepted, apart from its grant/handle boot comparison."""
        if self._nic_stuck:
            return "stuck"
        if owner in self._awaiting_exports or owner in self._pending_peers:
            return "boot"
        if owner in self.unreachable:
            return "unreachable"
        return None

    def _retire_peer(self, peer):
        old = self.peers.pop(peer, None)
        if old is not None and "mapping" in old:
            self._peer_handles.retire(old["mapping"])

    def _connect_owned(self, peer: str, desc: dict) -> None:
        previous = self.peers.get(peer)
        if previous is None and peer in self._pending_peers:
            previous = self._pending_peers[peer][0]
        boot = desc.get(OWNER_BOOT_FIELD)
        changed_boot = previous is not None and previous.get(OWNER_BOOT_FIELD) != boot
        if changed_boot:
            self._cut(peer, "owner changed: waiting for its export", retiring=True)
            self._retire_peer(peer)
            self._pending_peers.pop(peer, None)
            self._pending_checks.pop(peer, None)
            if not desc.get("export") and int((desc.get("arena") or {}).get("owner_loc", 0)) >= 0:
                self._awaiting_exports.add(peer)
            previous = None
        if boot is not None:
            self._peer_boots[peer] = boot
        if peer in self._awaiting_exports and not desc.get("export"):
            return
        d = (dict(previous) if previous is not None else
             {"md": None, "hbm": None, "hbm_bounds": [], "device": 0, "host": None,
              "host_bounds": [], "host_mirror": False})
        ex, ar, nic = desc.get("export"), desc.get("arena"), desc.get("nic")
        if self.epoch is not None or "read_epoch" in desc:
            d["read_epoch"] = desc.get("read_epoch")
        if ex:
            d["hbm"] = {k: tuple(int(x) for x in v) for k, v in ex["bufs"].items()}
            d["hbm_bounds"], d["device"] = list(ex.get("bounds") or ()), int(ex.get("device", 0))
            d["rail"] = ex.get("rail")
        if ar:
            d["host"] = {k: tuple(int(x) for x in v) for k, v in (ar.get("regions") or {}).items()} or None
            d["host_bounds"] = list(ar.get("nic_bounds") or
                                    (nic.get("dram_bounds") if isinstance(nic, dict) else ()) or ())
            d["host_mirror"], d["host_mem"] = bool(ar.get("mirror")), (ar.get("mem", "DRAM"), int(ar.get("device", 0)))
        md = nic.get("meta") if isinstance(nic, dict) else nic
        md2 = nic.get("meta2") if isinstance(nic, dict) else None
        if isinstance(nic, dict) and nic.get("rail") is not None and d.get("rail") is None:
            d["rail"] = nic["rail"]
        if md2 and d.get("rail") is not None and (self.rail ^ d["rail"]) & 1:
            md, d["rail2"] = md2, True
        elif d.get("rail2"):
            md = d["md"]
        d[OWNER_BOOT_FIELD] = boot
        if md:
            d["md"] = bytes(md)
        if previous is not None and d == previous:
            return
        self._cut(peer, "connecting a replacement export", retiring=True)
        self._retire_peer(peer)
        for kind in ("hbm", "host"):
            self.probes.pop(f"{peer}/{kind}", None)
        if md and self.nic is not None and self._attach(peer, d):
            self.peers[peer] = d
            self.unreachable.pop(peer, None)
            d["probed"] = set()
            self._probe(peer, d)

    def _attach(self, peer: str, d: dict) -> bool:
        """Connect this process's agents to a peer. A reused native name waits for its old mapping to retire;
        other errors make the peer unreachable until new metadata arrives. A timed-out agent stays isolated."""
        key = peer
        if d.get(OWNER_BOOT_FIELD) is not None:
            key = self.nic.remote_key(peer, d[OWNER_BOOT_FIELD], d["md"])
            d["mapping"] = PeerHandle(d[OWNER_BOOT_FIELD], key)
            d["cut"] = d["mapping"].cut
        try:
            if "mapping" in d:
                self._peer_handles.track(d["mapping"], self.nic, key)
            self._peer_names[peer] = self._connected(self.nic, key, d["md"])
            for nic, names in zip(self.posters[1:], self._poster_names):
                if "mapping" in d:
                    self._peer_handles.track(d["mapping"], nic, key)
                names[peer] = self._connected(nic, key, d["md"])
            if self.wnic is not None and d["host"] is not None:
                if "mapping" in d:
                    self._peer_handles.track(d["mapping"], self.wnic, key)
                self._wnames[peer] = self._connected(self.wnic, key, d["md"])
            if d.get(OWNER_BOOT_FIELD) is not None:
                d["names"] = tuple(names[peer] for names in [self._peer_names, *self._poster_names])
                d["write_name"] = self._wnames.get(peer)
                d["mapping"].complete(d, d["names"], d["write_name"])
            self._pending_peers.pop(peer, None)
            self._pending_checks.pop(peer, None)
            self.unreachable.pop(peer, None)  # (a drain of its old connection named it meanwhile: nicdrain.py)
            self.stats["connect_pending"] = len(self._pending_peers)
            return True
        except Exception as e:  # noqa: BLE001 - this peer is not a source or a destination of this process
            self._peer_names.pop(peer, None)
            self._wnames.pop(peer, None)
            for names in self._poster_names:
                names.pop(peer, None)
            d.pop("names", None)
            d.pop("write_name", None)
            # The binding exposes its exception type and status text, not a numeric status field.
            if d.get(OWNER_BOOT_FIELD) is not None and (type(e).__name__ == "nixlNotAllowedError"
                    or "NIXL_ERR_NOT_ALLOWED" in str(e)):
                waiting = {entry for entry in self._peer_handles.entries
                           if entry[1].startswith(peer + "/") and entry[1] != key}
                if waiting:
                    d.pop("mapping", None)
                    self._pending_peers[peer] = (d, waiting)
                    self._pending_checks.setdefault(peer, 0)
                    self.stats["connect_pending"] = len(self._pending_peers)
                    self.unreachable[peer] = "waiting for the previous remote registration to retire"
                    self.stats["connect_deferred"] += 1
                    log.info("ATRIUM_SGL mover %s: waiting for %s's previous registration to retire",
                             self.name, peer)
                    return
            if isinstance(e, NicDraining):  # new metadata: the old connection drains first (nicdrain.py)
                self._pending_peers[peer] = (d, set())
                self._pending_checks.setdefault(peer, 0)
                self.stats["connect_pending"] = len(self._pending_peers)
                self.unreachable[peer] = "waiting for its old connection to drain"
                return
            self.unreachable[peer] = repr(e)
            self.stats["connect_errors"] += 1
            if isinstance(e, TimeoutError):
                self._nic_stuck = str(e)
            log.critical("ATRIUM_SGL mover %s: cannot connect to %s: %r; reads and writes naming it fail", self.name,
                         peer, e)

    def on_ready(self, m: dict) -> None:
        """READY: the arenas by index. A prefill stage connects to every arena's owner (it reads them all); a decode
        rank notes its own and connects to the host daemons' (the arenas it writes besides its own), and to every
        other arena too where it lands hit prefixes (``reads_peers``) or writes them (READY ``writes_peers``)."""
        reader = self.role == "ctx" or self.reads_peers
        writer = reader or bool(m.get("writes_peers"))  # (one_pool: it writes the other ranks' arenas too)
        locations = [x for x in m.get("locs", ())
                     if reader and x.get("role") == "gen" and x["name"] != self.name]
        locations.extend(dict(a, name=a["owner"]) for a in m.get("arenas", ())
                         if writer or int(a.get("owner_loc", 0)) < 0)
        for loc in locations if self.owner_boot else ():
            boot = loc.get(OWNER_BOOT_FIELD)
            if boot is None:
                continue
            peer = loc["name"]
            if peer == self.name:
                continue
            if self._peer_boots.get(peer) == boot:
                continue
            self._awaiting_exports.add(peer)
            reason = "owner restarted: " if peer in self._peer_boots else ""
            self._cut(peer, reason + "waiting for PEER_EXPORT", retiring=True)
            self._retire_peer(peer)
            for kind in ("hbm", "host"):
                self.probes.pop(f"{peer}/{kind}", None)
            for idx, owner in list(self.arenas.items()):
                if owner == peer:
                    self.arenas.pop(idx)
                    self._arena_desc.pop(idx, None)
            self._peer_boots[peer] = boot
            if int(loc.get("owner_loc", 0)) < 0:
                self._awaiting_exports.discard(peer)
        self.own_arena = m.get("own_arena")
        self.move_deadline_s = float(m.get("move_deadline_s", 0) or 0)  # (the service's policy; 0: none)

        def mine(a):
            return writer or int(a.get("owner_loc", 0)) < 0  # (a host daemon has no location)

        self._probe_expect = {f"{a['owner']}/host" for a in m.get("arenas", ())
                              if a.get("nic") and int(a["idx"]) != self.own_arena and mine(a)}
        if reader:
            self._probe_expect |= {f"{x['name']}/hbm" for x in m.get("locs", ())
                                   if x.get("role") == "gen" and x["name"] != self.name}
        self.ready_arenas = m.get("arenas", ())  # (a prefill stage's tier maps its node's now: tierhost.py)
        for a in m.get("arenas", ()):
            idx = int(a["idx"])
            self.arenas[idx] = a["owner"]
            self._arena_desc[idx] = a
            if not a.get("nic") or idx == self.own_arena:
                continue
            if mine(a):
                self.connect(a["owner"], {"arena": a, "nic": a["nic"], **(
                    {OWNER_BOOT_FIELD: a[OWNER_BOOT_FIELD]} if OWNER_BOOT_FIELD in a else {}), **(
                    {"read_epoch": a["read_epoch"]} if "read_epoch" in a else {})})

    def on_peer(self, m: dict) -> None:
        """Attach the export matching the known READY owner; an early or stale reply waits for a matching READY."""
        if m.get("name") and m.get("export"):
            peer = m["name"]
            boot = m.get("export_boot") if self.owner_boot else None
            if peer in self._peer_boots and self._peer_boots[peer] != boot:
                return
            previous = self.peers.get(peer)
            if previous is not None and previous.get(OWNER_BOOT_FIELD) != boot:
                self._cut(peer, "export owner changed", retiring=True)
                self._retire_peer(peer)
            desc = {"export": m["export"], "nic": m.get("nic"),
                    OWNER_BOOT_FIELD: boot, **(
                        {"read_epoch": m["read_epoch"]} if "read_epoch" in m else {})}
            if peer in self._awaiting_exports and self._peer_boots.get(peer) == boot:
                desc["arena"] = next((a for a in self._arena_desc.values() if a["owner"] == peer), None)
            self.connect(peer, desc)
            if peer in self._peer_names:
                self._awaiting_exports.discard(peer)
