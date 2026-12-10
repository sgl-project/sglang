# SPDX-License-Identifier: Apache-2.0
"""Client side of a remote-DRAM HiCache L3: services that each hold one pinned DRAM pool.

Each service (``nixl_dram_l3.py``, one per decode node or NUMA node) owns a key -> slot index and answers a few
JSON requests over ZMQ; the bytes never pass through it. This client routes every key to one service by CRC32,
reserves or looks up slots there, and moves the data itself with one-sided NIXL WRITE/READ (UCX: RDMA on InfiniBand)
between the caller's registered host memory and the service's pool, then commits or releases.

The store interface mirrors the subset of Mooncake's ``MooncakeDistributedStore`` that ``MooncakeStore`` uses
(``register_buffer``, ``batch_is_exist``, ``batch_put_from``, ``batch_get_into`` and their multi-buffer forms,
``remove_all``), so the HiCache object layout and batching of ``MooncakeStore`` carry over unchanged.

Imports only stdlib, msgspec, pyzmq, numpy and nixl (the last three lazily), so this file also runs on its own.
"""

import ctypes
import glob
import itertools
import json
import logging
import math
import mmap
import os
import socket
import threading
import time
import uuid
import zlib
from typing import Any, Dict, List, Optional, Sequence, Tuple

import msgspec

logger = logging.getLogger(__name__)

PROTO = 1
# Service codes for a slot request (alloc) or lookup.
EXISTS, BUSY, NO_SPACE, TOO_BIG = -1, -2, -3, -4
# Per-object results returned to the store: 0 (put) or the byte count (get) on success, else one of these.
ERR_MISSING = -2  # get: not stored
ERR_SIZE = -3  # get: stored with another size
ERR_XFER = -4  # the transfer failed or timed out
ERR_RPC = -5  # the service did not answer
ERR_SPACE = -6  # put: no slot
ERR_LEASE = -7  # put: written, but the reservation had expired
ERR_BUSY = -8  # put: another writer had the key reserved and has not stored it
ERR_VERIFY = -9  # get: the bytes read differ from the CRC32 recorded when the object was written

EXTRA_PREFIX = "nixl_dram_"


class NixlDramError(RuntimeError):
    pass


class NixlDramConfig(msgspec.Struct, frozen=True, kw_only=True):
    """Settings, each from ``--hicache-storage-backend-extra-config`` key ``nixl_dram_<name>``."""

    registry_dir: str = ""  # shared directory the services publish themselves in
    endpoints: str = ""  # or explicit host:port[,host:port...]
    expected_services: int = (
        0  # required with registry_dir: every rank must route over the same set
    )
    ucx_devices: str = (
        "mlx5_0,mlx5_1,mlx5_2,mlx5_5"  # IB devices UCX may use; "" lets UCX choose
    )
    transport: str = "nixl"  # nixl (UCX) | shm (same-host test transport) | nvlink (fabric-exported pool, stage 2)
    # nvlink: the CUDA device whose context maps the pools and issues the copies; -1: the process's current device.
    nvlink_device: int = -1
    # nvlink: cudaHostRegister the buffers passed to register_buffer. Off: the host cache pins its pools itself.
    nvlink_pin_local: bool = False
    # nvlink: let the transport create a CUDA context on nvlink_device. Off: it refuses a device this process does
    # not already run on (a serving stage must import with its own GPU). On only for tools without a model.
    nvlink_create_context: bool = False
    num_workers: int = 2  # UCX workers of this process's NIXL agent
    engine_config: str = ""  # extra UCX settings for NIXL's engine_config, K=V,K=V
    # Register each host buffer as NIXL descriptors of at most this many MiB, cut on whole pages, instead of one
    # region: UCX then makes one ibv_reg_mr per piece and NIC, not one thread per 2 GiB of the region. 0: one region.
    reg_chunk_mib: int = 0
    rpc_timeout_s: float = 30.0
    xfer_timeout_s: float = 60.0
    lease_s: float = 300.0  # how long a service keeps a reservation or read pin without a commit or release
    discovery_timeout_s: float = 600.0
    # Record a CRC32 of every object written and check it after every read; a mismatch is not used (a miss).
    # A check mode: it costs one CPU pass over the bytes per write and per read.
    verify: bool = False

    @classmethod
    def load(cls, extra_config: Optional[dict] = None) -> "NixlDramConfig":
        values = {
            k[len(EXTRA_PREFIX) :]: v
            for k, v in (extra_config or {}).items()
            if k.startswith(EXTRA_PREFIX)
        }
        unknown = set(values) - set(cls.__struct_fields__)
        if unknown:
            raise ValueError(
                f"unknown nixl_dram settings: {sorted(EXTRA_PREFIX + k for k in unknown)}"
            )
        if isinstance(values.get("endpoints"), (list, tuple)):
            values["endpoints"] = ",".join(values["endpoints"])
        cfg = msgspec.convert(values, cls, strict=False)
        cfg.validate()
        return cfg

    def validate(self):
        if self.transport not in ("nixl", "shm", "nvlink"):
            raise ValueError(
                f"nixl_dram_transport must be nixl, shm or nvlink, not {self.transport!r}"
            )
        if not self.endpoints and not self.registry_dir:
            raise ValueError(
                "nixl_dram needs nixl_dram_registry_dir or nixl_dram_endpoints"
            )
        if self.registry_dir and not self.endpoints and self.expected_services <= 0:
            raise ValueError(
                "nixl_dram_expected_services must be set with a registry directory, so that every rank routes "
                "keys over the same services"
            )
        if self.reg_chunk_mib < 0:
            raise ValueError(
                f"nixl_dram_reg_chunk_mib must be 0 (one region) or positive, not {self.reg_chunk_mib}"
            )
        if min(self.rpc_timeout_s, self.xfer_timeout_s, self.lease_s) <= 0:
            raise ValueError("nixl_dram timeouts and lease must be positive")
        if self.lease_s <= self.xfer_timeout_s:
            # A slot whose lease ran out can be handed to another key; a write still in flight would then land in it.
            raise ValueError(
                f"nixl_dram_lease_s ({self.lease_s}) must exceed nixl_dram_xfer_timeout_s ({self.xfer_timeout_s})"
            )

    def devices(self) -> List[str]:
        return [d.strip() for d in self.ucx_devices.split(",") if d.strip()]


def registration_ranges(
    ptr: int, size: int, unit: int, limit: int
) -> List[Tuple[int, int]]:
    """[(address, bytes)] covering [ptr, ptr + size) in pieces of whole units, each at most `limit` bytes (one unit
    if a unit is larger), so a transfer part inside one unit never spans two registrations. One piece if `limit` or
    `unit` is 0 or the buffer fits in `limit`."""
    if limit <= 0 or unit <= 0 or size <= limit:
        return [(ptr, size)]
    # Cuts also on 64 KiB (aarch64's largest base page), so no two pieces share an OS page UCX's rcache could merge.
    unit = math.lcm(unit, 1 << 16)
    step = max(limit // unit, 1) * unit
    return [(ptr + off, min(step, size - off)) for off in range(0, size, step)]


def _crc32(ptrs: Sequence[int], sizes: Sequence[int]) -> int:
    """CRC32 of an object's parts, in order, read in place from host memory."""
    crc = 0
    for p, n in zip(ptrs, sizes):
        crc = zlib.crc32((ctypes.c_char * int(n)).from_address(int(p)), crc)
    return crc


def discover_services(
    cfg: NixlDramConfig, clock=time.monotonic, sleep=time.sleep
) -> List[dict]:
    """Every service record, sorted, so that all ranks route keys identically."""
    if cfg.endpoints:
        return [
            {"endpoint": e.strip(), "service": e.strip()}
            for e in cfg.endpoints.split(",")
            if e.strip()
        ]
    deadline = clock() + cfg.discovery_timeout_s
    while True:
        records = []
        for path in sorted(glob.glob(os.path.join(cfg.registry_dir, "*.json"))):
            try:
                with open(path) as f:
                    records.append(json.load(f))
            except (OSError, ValueError):
                continue  # being replaced; read it on the next pass
        if len(records) > cfg.expected_services:
            raise NixlDramError(
                f"{len(records)} services in {cfg.registry_dir}, more than nixl_dram_expected_services "
                f"{cfg.expected_services}: {[r.get('service') for r in records]}"
            )
        if len(records) == cfg.expected_services:
            return sorted(
                records,
                key=lambda r: (
                    str(r.get("host")),
                    int(r.get("numa", 0)),
                    int(r.get("port", 0)),
                ),
            )
        if clock() >= deadline:
            raise NixlDramError(
                f"only {len(records)} of {cfg.expected_services} services in {cfg.registry_dir} after "
                f"{cfg.discovery_timeout_s:.0f} s: {[r.get('service') for r in records]}"
            )
        sleep(1.0)


class _Rpc:
    """One REQ socket per (thread, service); requests to several services are sent first, then all are received."""

    def __init__(self, endpoints: Sequence[str], timeout_s: float):
        import zmq

        self.zmq = zmq
        self.endpoints = list(endpoints)
        self.timeout_ms = int(timeout_s * 1000)
        self.ctx = zmq.Context()
        self.local = threading.local()
        self.lock = threading.Lock()
        self.all_socks = []

    def _sock(self, i):
        socks = getattr(self.local, "socks", None)
        if socks is None:
            socks = self.local.socks = {}
        s = socks.get(i)
        if s is None:
            s = self.ctx.socket(self.zmq.REQ)
            s.setsockopt(self.zmq.LINGER, 0)
            s.setsockopt(self.zmq.RCVTIMEO, self.timeout_ms)
            s.setsockopt(self.zmq.SNDTIMEO, self.timeout_ms)
            s.connect(f"tcp://{self.endpoints[i]}")
            socks[i] = s
            with self.lock:
                self.all_socks.append(s)
        return s

    def _reset(self, i):
        s = self.local.socks.pop(i, None)
        if s is not None:
            s.close(0)

    def call_many(
        self, requests: Dict[int, Tuple[dict, Optional[bytes]]]
    ) -> Tuple[Dict[int, Tuple[dict, Optional[bytes]]], Dict[int, str]]:
        """({service: (reply, payload)}, {service: error}) for {service: (request, payload)}."""
        replies, errors, sent = {}, {}, []
        for i, (req, payload) in requests.items():
            try:
                frames = [json.dumps(req).encode()] + (
                    [payload] if payload is not None else []
                )
                self._sock(i).send_multipart(frames)
                sent.append(i)
            except self.zmq.ZMQError as e:
                errors[i] = f"send to {self.endpoints[i]}: {e}"
                self._reset(i)
        for i in sent:
            try:
                frames = self._sock(i).recv_multipart()
            except (
                self.zmq.ZMQError
            ) as e:  # timeout: a REQ socket cannot send again until it gets its reply
                errors[i] = (
                    f"no reply from {self.endpoints[i]} in {self.timeout_ms} ms: {e}"
                )
                self._reset(i)
                continue
            reply = json.loads(frames[0])
            if not reply.get("ok"):
                errors[i] = f"{self.endpoints[i]}: {reply.get('error')}"
                continue
            replies[i] = (reply, frames[1] if len(frames) > 1 else None)
        return replies, errors

    def close(self):
        with self.lock:
            for s in self.all_socks:
                s.close(0)
            self.all_socks.clear()
        self.ctx.term()


class NixlTransport:
    """One-sided READ/WRITE between this process's registered host memory and the services' pools via NIXL's UCX
    backend."""

    mapped_pool = False  # this process holds no mapping of a service's pool

    def __init__(self, name: str, cfg: NixlDramConfig):
        from nixl._api import nixl_agent, nixl_agent_config, nixl_thread_sync_t

        # Prefetch and backup threads post transfers concurrently.
        # Rig diagnostics (default on / off): SGLANG_HICACHE_NIXL_DRAM_PROG_THREAD=0 drops NIXL's progress thread.
        conf = nixl_agent_config(
            enable_prog_thread=os.environ.get("SGLANG_HICACHE_NIXL_DRAM_PROG_THREAD", "1") != "0",
            enable_listen_thread=False,
            backends=[],
            sync_mode=nixl_thread_sync_t.NIXL_THREAD_SYNC_RW,
        )
        self.agent = nixl_agent(name, conf)
        params = {"num_workers": str(cfg.num_workers)}
        if cfg.devices():
            # NIXL 1.5 splits device_list on ", " and appends ":1" to each (UCX NET_DEVICES).
            params["device_list"] = ", ".join(cfg.devices())
        if cfg.engine_config:
            params["engine_config"] = cfg.engine_config
        self.agent.create_backend("UCX", params)
        self.params = params
        self.regs = []
        self.remotes = []

    def register_local(self, ranges: Sequence[Tuple[int, int]]):
        self.regs.append(
            self.agent.register_memory([(p, n, 0, "") for p, n in ranges], "DRAM")
        )

    def add_remote(self, hello: dict, payload: Optional[bytes]):
        if not payload:
            raise NixlDramError(
                f"service {hello.get('service')} sent no NIXL metadata (transport {hello.get('transport')})"
            )
        name = self.agent.add_remote_agent(payload)
        self.remotes.append(name)
        return name

    def remove_remote(self, name):
        if name in self.remotes:
            self.remotes.remove(name)
        self.agent.remove_remote_agent(name)

    def post(self, op: str, remote, local, remote_descs):
        import numpy as np

        agent = self.agent
        ld = agent.get_xfer_descs(np.asarray(local, dtype=np.uint64), "DRAM")
        rd = agent.get_xfer_descs(np.asarray(remote_descs, dtype=np.uint64), "DRAM")
        handle = agent.initialize_xfer(op, ld, rd, remote)
        state = agent.transfer(handle)
        if state == "ERR":
            agent.release_xfer_handle(handle)
            raise NixlDramError(
                f"NIXL {op} of {len(local)} descriptor(s) to {remote} failed to post"
            )
        return [handle, state, remote]

    def wait(self, posted, deadline: float) -> str:
        """DONE, ERR (finished with an error), or TIMEOUT (may still be moving data)."""
        handle, state, _ = posted
        agent = self.agent
        try:
            while state == "PROC":
                if time.monotonic() >= deadline:
                    return "TIMEOUT"
                time.sleep(0.00005)
                state = agent.check_xfer_state(handle)
            return "DONE" if state == "DONE" else "ERR"
        except Exception as e:
            # e.g. nixlRemoteDisconnectError: an error of this service's transfer only, so the other services'
            # posted transfers are still waited for and released.
            logger.error("HiCache NIXL DRAM L3: transfer status to %s: %r", posted[2], e)
            return "ERR"
        finally:
            try:
                agent.release_xfer_handle(handle)
            except Exception as e:
                # NIXL could not cancel it, so the handle stays leaked rather than reused.
                logger.error(
                    "HiCache NIXL DRAM L3: release of a transfer handle failed: %s", e
                )

    def close(self):
        for name in self.remotes:
            try:
                self.agent.remove_remote_agent(name)
            except Exception:
                pass
        for reg in self.regs:
            self.agent.deregister_memory(reg)
        self.regs, self.remotes = [], []


class ShmTransport:
    """Same-host transport for tests and smoke checks: maps a service's /dev/shm pool and copies with memmove. It
    enforces what NIXL does: local ranges must be registered, remote ranges must lie in the pool."""

    mapped_pool = False  # a test transport: its stale mappings are left to the reconnect path

    def __init__(self, name: str, cfg: NixlDramConfig):
        self.local = []
        self.maps = []
        self.libc = ctypes.CDLL(None, use_errno=True)
        self.libc.mmap.restype = ctypes.c_void_p
        self.libc.mmap.argtypes = [
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_long,
        ]
        self.libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]

    def register_local(self, ranges: Sequence[Tuple[int, int]]):
        self.local.extend((p, p + n) for p, n in ranges)

    def add_remote(self, hello: dict, payload: Optional[bytes]):
        fd = os.open(hello["shm_path"], os.O_RDWR)
        try:
            addr = self.libc.mmap(
                None, hello["pool_bytes"], 3, 0x01, fd, 0
            )  # PROT_READ|WRITE, MAP_SHARED
        finally:
            os.close(fd)
        if addr in (None, ctypes.c_void_p(-1).value):
            raise NixlDramError(
                f"mmap of {hello['shm_path']} failed: errno {ctypes.get_errno()}"
            )
        remote = (hello["pool_base"], hello["pool_bytes"], addr)
        self.maps.append(remote)
        return remote

    def remove_remote(self, remote):
        if remote in self.maps:
            self.maps.remove(remote)
            self.libc.munmap(remote[2], remote[1])

    def post(self, op: str, remote, local, remote_descs):
        base, size, mapped = remote
        for (la, n, _), (ra, rn, _) in zip(local, remote_descs):
            if n != rn or not any(s <= la and la + n <= e for s, e in self.local):
                raise NixlDramError(f"local range 0x{la:x}+{n} is not registered")
            if not (base <= ra and ra + n <= base + size):
                raise NixlDramError(f"remote range 0x{ra:x}+{n} is outside the pool")
            dst, src = (
                (mapped + ra - base, la) if op == "WRITE" else (la, mapped + ra - base)
            )
            ctypes.memmove(dst, src, n)
        return None

    def wait(self, posted, deadline: float) -> str:
        return "DONE"

    def close(self):
        for _, size, mapped in self.maps:
            self.libc.munmap(mapped, size)
        self.maps, self.local = [], []


class NvlinkTransport:
    """NVLink transport: a service's pool is fabric-exported pinned host memory (cuMemCreate on a host NUMA node). This
    process imports it, maps it with access for its own GPU, and copies between its registered host memory and the
    pool with one cudaMemcpyBatchAsync per transfer: host memory to host memory, nothing staged in GPU memory."""

    # While any client maps a pool its memory stays allocated on the service's node, also after the service died:
    # the client drops the mapping when it cannot re-add the service (NixlDramClient._drop_mapping).
    mapped_pool = True

    def __init__(self, name: str, cfg: NixlDramConfig):
        import numpy as np

        try:
            from . import nvlink_vmm
        except ImportError:  # this file loaded on its own (the tier's harness)
            import nvlink_vmm

        self.np, self.vmm = np, nvlink_vmm
        device = cfg.nvlink_device
        if device < 0:
            import torch

            device = torch.cuda.current_device()
        self.importer = nvlink_vmm.Importer(device=device, create_context=cfg.nvlink_create_context)
        self.device_numa = dict(nvlink_vmm.gpus_by_numa()).get(device)
        self.misplaced = []  # (address, bytes, share of sampled pages on the device's NUMA node) of buffers warned about
        self.pin_local = cfg.nvlink_pin_local
        self.local_start = np.empty(0, dtype=np.uint64)
        self.local_end = np.empty(0, dtype=np.uint64)
        self.pinned, self.maps = [], []
        self.lock = threading.Lock()

    def register_local(self, ranges: Sequence[Tuple[int, int]]):
        np = self.np
        if self.pin_local:
            for p, n in ranges:
                self.pinned += self.vmm.host_register(ptr=p, size=n)
        for p, n in ranges:
            self._check_placement(p, n)
        with self.lock:
            rows = sorted(
                list(zip(self.local_start.tolist(), self.local_end.tolist()))
                + [(p, p + n) for p, n in ranges]
            )
            self.local_start = np.array([r[0] for r in rows], dtype=np.uint64)
            self.local_end = np.array([r[1] for r in rows], dtype=np.uint64)

    def _check_placement(self, ptr: int, size: int):
        nodes = [x for x in self.vmm.page_nodes(ptr=ptr, size=size) if x >= 0]
        if not nodes or self.device_numa is None:
            logger.info("HiCache NIXL DRAM L3 (nvlink): placement of host buffer 0x%x not checked (no answer)", ptr)
            return
        share = sum(x == self.device_numa for x in nodes) / len(nodes)
        logger.info(
            "HiCache NIXL DRAM L3 (nvlink): host buffer 0x%x: %d of %d sampled pages on NUMA node %d of GPU %d",
            ptr,
            sum(x == self.device_numa for x in nodes),
            len(nodes),
            self.device_numa,
            self.importer.device,
        )
        if share < 0.9:
            self.misplaced.append((ptr, size, share))
            # Measured in the stage 2 harness on VR200: 28-36 GiB/s against 210-340 GiB/s on the GPU's own node.
            logger.warning(
                "HiCache NIXL DRAM L3 (nvlink): host buffer 0x%x (%.1f GiB) has %.0f%% of its sampled pages on NUMA "
                "node %d of GPU %d (found nodes %s); copies between the pool and memory on another NUMA node than "
                "the GPU's are 6 to 12 times slower",
                ptr,
                size / (1 << 30),
                100 * share,
                self.device_numa,
                self.importer.device,
                sorted(set(nodes)),
            )

    def add_remote(self, hello: dict, payload: Optional[bytes]):
        np, nb = self.np, self.vmm.FABRIC_HANDLE_BYTES
        chunks = [(int(o), int(n)) for o, n in hello.get("nvl_chunks") or []]
        if not chunks or payload is None or len(payload) != nb * len(chunks):
            raise NixlDramError(
                f"service {hello.get('service')} sent {len(payload or b'')} bytes of fabric handles for "
                f"{len(chunks)} chunk(s) (transport {hello.get('transport')})"
            )
        mapping = self.importer.map(
            fabric=[payload[i * nb : (i + 1) * nb] for i in range(len(chunks))],
            chunks=chunks,
            nbytes=hello["pool_bytes"],
            granularity=int(hello.get("nvl_granularity") or 0),
        )
        # A copy must stay inside one chunk (one allocation of the service); the service cuts chunks on slabs.
        chunk_start = np.array([o for o, _ in chunks], dtype=np.uint64)
        chunk_end = np.array([o + n for o, n in chunks], dtype=np.uint64)
        remote = (hello["pool_base"], hello["pool_bytes"], mapping, chunk_start, chunk_end)
        self.maps.append(remote)
        return remote

    def remove_remote(self, remote):
        if remote in self.maps:
            self.maps.remove(remote)
            self.importer.unmap(remote[2])

    def post(self, op: str, remote, local, remote_descs):
        np = self.np
        base, size, mapping, chunk_start, chunk_end = remote
        la = np.asarray(local, dtype=np.uint64).reshape(-1, 3)
        ra = np.asarray(remote_descs, dtype=np.uint64).reshape(-1, 3)
        addr, n = la[:, 0], np.ascontiguousarray(la[:, 1])
        if la.shape != ra.shape or not np.array_equal(n, ra[:, 1]):
            raise NixlDramError("local and remote descriptors differ in count or size")
        i = np.searchsorted(self.local_start, addr, side="right").astype(np.int64) - 1
        if len(self.local_start) == 0 or bool((i < 0).any()) or bool((addr + n > self.local_end[i]).any()):
            raise NixlDramError(f"a local range of {len(n)} is not registered")
        off = ra[:, 0] - np.uint64(base)
        if bool((ra[:, 0] < np.uint64(base)).any()) or bool((off + n > np.uint64(size)).any()):
            raise NixlDramError(f"a remote range of {len(n)} is outside the pool")
        c = np.searchsorted(chunk_start, off, side="right").astype(np.int64) - 1
        if bool((off + n > chunk_end[c]).any()):
            raise NixlDramError(f"a remote range of {len(n)} crosses a pool chunk")
        mapped = np.ascontiguousarray(off + np.uint64(mapping.addr))
        local_addr = np.ascontiguousarray(addr)
        dsts, srcs = (mapped, local_addr) if op == "WRITE" else (local_addr, mapped)
        stream = self.importer.post(dsts=dsts, srcs=srcs, sizes=n)
        return stream, dsts, srcs, n  # the arrays stay alive until wait()

    def wait(self, posted, deadline: float) -> str:
        return self.importer.wait(stream=posted[0], deadline=deadline)

    def close(self):
        for remote in self.maps:
            self.importer.unmap(remote[2])
        self.maps = []
        self.vmm.host_unregister(self.pinned)
        self.pinned = []
        self.importer.close()


RECONNECT_MIN_S, RECONNECT_MAX_S = 1.0, 30.0
RECONNECT_DRAIN_S = 5.0  # longest a reconnect waits for other threads' transfers on the old agent


class _Conn:
    """One service's connection state: transfers in flight on its current agent, and reconnect backoff."""

    def __init__(self, pid, epoch=None):
        self.cv = threading.Condition()
        self.inflight = 0
        self.reconnecting = False
        self.next_try = 0.0  # the first reconnect is immediate
        self.backoff = RECONNECT_MIN_S
        self.pid = pid
        # The pool this client mapped; a service that restarts answers with another one (services older than the
        # nvlink transport send none: None).
        self.epoch = epoch
        self.past_epochs = set()  # pools this client mapped before: a reply for one of them is a late reply
        # Its control plane stopped answering: it may come back as a new process, which transfers to the old agent
        # do not report (they hang until the transfer timeout), so the next transfer re-adds the agent first.
        self.suspect = False


class NixlDramClient:
    """A store over every service: keys are routed by CRC32, so all ranks must see the same sorted service list."""

    def __init__(self, cfg: NixlDramConfig, name: Optional[str] = None, transport=None):
        self.cfg = cfg
        self.name = (
            name
            or f"sglang-hicache-l3-{socket.gethostname()}-{os.getpid()}-{uuid.uuid4().hex[:8]}"
        )
        self.services = discover_services(cfg)
        if not self.services:
            raise NixlDramError("no NIXL DRAM L3 service configured")
        self.rpc = _Rpc([s["endpoint"] for s in self.services], cfg.rpc_timeout_s)
        if transport is None:
            transport = {"nixl": NixlTransport, "shm": ShmTransport, "nvlink": NvlinkTransport}[
                cfg.transport
            ](self.name, cfg)
        self.transport = transport
        self.remotes = []
        self.page_units: Dict[int, int] = {}  # buffer address -> bytes no transfer part crosses (set_page_units)
        replies, errors = self.rpc.call_many(
            {
                i: ({"op": "hello", "proto": PROTO, "client": self.name}, None)
                for i in range(len(self.services))
            }
        )
        if errors:
            self.rpc.close()
            raise NixlDramError(f"NIXL DRAM L3 services unreachable: {errors}")
        self.service_names = []
        for i in range(len(self.services)):
            hello, payload = replies[i]
            if hello.get("transport") != cfg.transport:
                raise NixlDramError(
                    f"service {hello.get('service')} serves transport {hello.get('transport')}, this client "
                    f"{cfg.transport}"
                )
            self.remotes.append(self.transport.add_remote(hello, payload))
            self.service_names.append(hello.get("service"))
        self.pool_bytes = sum(
            replies[i][0]["pool_bytes"] for i in range(len(self.services))
        )
        self._seq = itertools.count()
        self._lock = threading.Lock()
        self._conn = [
            _Conn(replies[i][0].get("pid"), replies[i][0].get("epoch"))
            for i in range(len(self.services))
        ]
        self._reconnect_logged = time.monotonic()
        self.counters = dict(
            puts=0,
            put_bytes=0,
            put_skipped=0,
            put_failed=0,
            gets=0,
            get_bytes=0,
            get_missing=0,
            get_failed=0,
            exists_queries=0,
            rpc_errors=0,
            xfer_errors=0,
            verified=0,
            verify_mismatch=0,
            verify_unknown=0,
            reconnects=0,
            reconnect_failed=0,
            reconnect_skipped=0,
            stale_pool=0,
            stale_replies=0,
            dropped_mappings=0,
            retried_reads=0,
            retried_writes=0,
        )
        self._first = {"put": False, "get": False, "verify": False}
        self._verify_logged = time.monotonic()
        logger.info(
            "HiCache NIXL DRAM L3: %d service(s) %s, %.1f GiB in all, transport %s, UCX devices %s%s",
            len(self.services),
            self.service_names,
            self.pool_bytes / (1 << 30),
            cfg.transport,
            cfg.devices() or "any",
            ", verify on (CRC32 per object)" if cfg.verify else "",
        )
        logger.info(
            "HiCache NIXL DRAM L3: reconnect on transfer error on (re-add the service's NIXL agent, retry its reads "
            "and writes once; backoff %.0f-%.0f s per service)",
            RECONNECT_MIN_S,
            RECONNECT_MAX_S,
        )
        # SGLANG_HICACHE_NIXL_DRAM_STAGING_MIB=N: register only an N MiB staging region and bounce every transfer
        # through it, instead of registering the whole host pool (registering ~1 TB per node slowed every step).
        self._staging = None
        self._init_staging(int(os.environ.get("SGLANG_HICACHE_NIXL_DRAM_STAGING_MIB", "0") or 0))

    def _init_staging(self, staging_mib: int):
        if staging_mib <= 0:
            return
        import torch

        buf = mmap.mmap(-1, staging_mib << 20)
        addr = ctypes.addressof(ctypes.c_char.from_buffer(buf))
        self.transport.register_local([(addr, staging_mib << 20)])
        self._staging = (buf, addr, staging_mib << 20)
        self._stage_t = torch.frombuffer(buf, dtype=torch.uint8)
        self._staging_lock = threading.Lock()
        self._host_views = []  # (base, size, uint8 tensor over the host buffer), from register_buffer
        self._row_views = {}  # (buffer index, row bytes) -> [rows, row bytes] view of that buffer
        logger.info("HiCache NIXL DRAM L3: staging region %d MiB registered; host pool is not registered", staging_mib)

    # -- helpers
    def _token(self) -> str:
        return f"{self.name}:{next(self._seq)}"

    def _route(self, keys: Sequence[str]) -> Dict[int, List[int]]:
        n, groups = len(self.services), {}
        for i, k in enumerate(keys):
            groups.setdefault(zlib.crc32(k.encode()) % n, []).append(i)
        return groups

    def _count(self, **kw):
        with self._lock:
            for k, v in kw.items():
                self.counters[k] += v

    def _call(self, requests):
        """rpc.call_many, plus the checks a mapped pool needs. A reply names the pool it speaks for (`epoch`); the slot
        addresses in it are only good in that pool, and a mapped transport (shm, nvlink) reports no error when it
        copies somewhere else. So a reply for another pool than the mapped one first gets the service re-added (it
        was replaced), and is thrown away if it still is not the mapped pool's: then it is a late reply of the
        service that was there before (it sat in this thread's socket while an earlier request timed out)."""
        sent = {s: self._conn[s].epoch for s in requests}
        replies, errors = self.rpc.call_many(requests)
        for s, (reply, _) in list(replies.items()):
            epoch, conn = reply.get("epoch"), self._conn[s]
            if epoch is None or conn.epoch is None or epoch == conn.epoch:
                continue
            if epoch in conn.past_epochs:  # a pool this client has left already: nothing to learn about the service
                self._count(stale_replies=1)
                del replies[s]
                errors[s] = f"stale reply from {self.rpc.endpoints[s]}: for pool {epoch}, its pool is {conn.epoch}"
                continue
            self._count(stale_pool=1)
            logger.warning(
                "HiCache NIXL DRAM L3: %s answers for pool %s, this client mapped pool %s: the service was "
                "replaced; re-adding it",
                self.service_names[s],
                epoch,
                conn.epoch,
            )
            conn.suspect = True
            self._reconnect(s, "its pool was replaced")
            if epoch != conn.epoch:
                del replies[s]
                errors[s] = f"stale reply from {self.rpc.endpoints[s]}: for pool {epoch}, its pool is {conn.epoch}"
        for s, e in list(errors.items()):
            # A request that failed after its service was re-added says nothing about the service that is there now.
            if e.startswith(("send to ", "no reply from ")) and self._conn[s].epoch != sent[s]:
                errors[s] = f"stale failure ({e}): sent before the service was replaced"
        return replies, errors

    def _rpc_failed(self, what: str, errors: Dict[int, str]):
        self._count(rpc_errors=len(errors))
        for i, e in errors.items():
            if e.startswith(("send to ", "no reply from ")) or "pool not ready" in e:
                self._conn[i].suspect = True
                self._drop_idle_mapping(i)
            logger.error(
                "HiCache NIXL DRAM L3: %s on %s failed: %s",
                what,
                self.service_names[i],
                e,
            )

    @staticmethod
    def _parts(ptrs, sizes) -> Tuple[List[List[int]], List[List[int]]]:
        return (
            [list(p) if isinstance(p, (list, tuple)) else [p] for p in ptrs],
            [list(s) if isinstance(s, (list, tuple)) else [s] for s in sizes],
        )

    @staticmethod
    def _descs(items, ptr_parts, size_parts):
        """Local and remote descriptor rows for [(object index, remote address)]: an object's parts are contiguous in
        its slot."""
        local, remote = [], []
        for i, addr in items:
            off = 0
            for p, s in zip(ptr_parts[i], size_parts[i]):
                local.append((int(p), int(s), 0))
                remote.append((addr + off, int(s), 0))
                off += int(s)
        return local, remote

    def _transfer(
        self, op: str, plans: Dict[int, list], ptr_parts, size_parts, epochs=None
    ) -> Dict[int, str]:
        if self._staging is None:
            return self._transfer_direct(op, plans, ptr_parts, size_parts, epochs)
        with self._staging_lock:  # one staged transfer at a time per client bounds in-flight bytes
            return self._transfer_staged(op, plans, ptr_parts, size_parts)

    def _transfer_staged(self, op, plans, ptr_parts, size_parts) -> Dict[int, str]:
        """Bounce through the registered staging region in chunks. Host parts are grouped by (host buffer, size) and
        moved with one torch index_select / index_copy_ per group, so the copies run without the GIL; parts that do
        not sit on a row of their buffer fall back to memmove. A service's state is its worst chunk's."""
        import numpy as np

        _, base, cap = self._staging
        rank = {"DONE": 0, "TIMEOUT": 1, "ERR": 2}
        state: Dict[int, str] = {}
        items = [(s, i, addr) for s, its in plans.items() for i, addr in its]
        totals = [sum(int(x) for x in size_parts[i]) for _, i, _ in items]
        k = 0
        while k < len(items):
            chunk, used = [], 0
            while k < len(items):
                n = totals[k]
                if n > cap:
                    logger.error("HiCache NIXL DRAM L3: object of %d bytes exceeds the %d byte staging region", n, cap)
                    state[items[k][0]] = "ERR"
                    k += 1
                    continue
                if used + n > cap:
                    break
                chunk.append(k)
                used += n
                k += 1
            if not chunk:
                continue
            # flatten parts: service, host pointer, size, remote address
            svc, ptr, size, raddr = [], [], [], []
            for c in chunk:
                s, i, addr = items[c]
                off = 0
                for p, n in zip(ptr_parts[i], size_parts[i]):
                    svc.append(s)
                    ptr.append(int(p))
                    size.append(int(n))
                    raddr.append(addr + off)
                    off += int(n)
            svc, ptr, size, raddr = (np.asarray(x, dtype=np.int64) for x in (svc, ptr, size, raddr))
            dst = self._stage_layout(ptr, size)  # staging offset per part
            if op == "WRITE":
                self._stage_copy(True, ptr, size, dst)
            descs = {}
            for s in np.unique(svc):
                m = svc == s
                local = np.stack([base + dst[m], size[m], np.zeros(int(m.sum()), np.int64)], axis=1).astype(np.uint64)
                remote = np.stack([raddr[m], size[m], np.zeros(int(m.sum()), np.int64)], axis=1).astype(np.uint64)
                descs[int(s)] = (local, remote, sum(1 for c in chunk if items[c][0] == s))
            st = self._post_wait(op, descs)
            if op == "READ":
                done = np.isin(svc, [s for s, v in st.items() if v == "DONE"])
                if done.any():
                    self._stage_copy(False, ptr[done], size[done], dst[done])
            for s, v in st.items():
                if rank.get(v, 2) > rank.get(state.get(s, "DONE"), 2):
                    state[s] = v
                else:
                    state.setdefault(s, v)
        return state

    def _stage_layout(self, ptr, size):
        """Staging offset of each part: parts are laid out group by group ((host buffer, size) groups, in order of
        first appearance), so each group is one contiguous [rows, size] block of the staging region."""
        import numpy as np

        bases = np.asarray([v[0] for v in self._host_views] or [0], dtype=np.int64)
        buf = np.searchsorted(bases, ptr, side="right") - 1
        key = buf * (1 << 40) + size
        _, first, inv = np.unique(key, return_index=True, return_inverse=True)
        order = np.argsort(first, kind="stable")  # group ids in order of first appearance
        rank_of = np.empty_like(order)
        rank_of[order] = np.arange(len(order))
        g = rank_of[inv]
        dst = np.empty(len(ptr), dtype=np.int64)
        off = 0
        for gi in range(len(order)):
            m = np.nonzero(g == gi)[0]
            dst[m] = off + np.arange(len(m), dtype=np.int64) * size[m[0]]
            off += int(size[m].sum())
        return dst

    def _stage_copy(self, to_stage: bool, ptr, size, dst):
        """Host parts <-> staging. One torch op per (host buffer, size) group whose parts sit on rows of the buffer;
        the rest (unregistered addresses, unaligned parts) are copied one by one with memmove."""
        import numpy as np
        import torch

        _, base, _ = self._staging
        bases = np.asarray([v[0] for v in self._host_views] or [0], dtype=np.int64)
        buf = np.searchsorted(bases, ptr, side="right") - 1
        slow = np.ones(len(ptr), dtype=bool)
        if self._host_views:
            for b in np.unique(buf[buf >= 0]):
                hb, hs, ht = self._host_views[int(b)]
                for n in np.unique(size[buf == b]):
                    m = np.nonzero((buf == b) & (size == n))[0]
                    rel = ptr[m] - hb
                    ok = (rel % n == 0) & (rel + n <= hs)
                    m = m[ok]
                    if len(m) == 0:
                        continue
                    if not np.all(np.diff(dst[m]) == n):  # staging rows of a group are contiguous by layout
                        continue
                    rows = self._row_views.get((int(b), int(n)))
                    if rows is None:
                        rows = ht[: (hs // int(n)) * int(n)].view(-1, int(n))
                        self._row_views[(int(b), int(n))] = rows
                    idx = torch.from_numpy((ptr[m] - hb) // n)
                    stage = self._stage_t[int(dst[m[0]]) : int(dst[m[0]]) + len(m) * int(n)].view(len(m), int(n))
                    if to_stage:
                        torch.index_select(rows, 0, idx, out=stage)
                    else:
                        rows.index_copy_(0, idx, stage)
                    slow[m] = False
        for j in np.nonzero(slow)[0]:
            a, b = (base + int(dst[j]), int(ptr[j])) if to_stage else (int(ptr[j]), base + int(dst[j]))
            ctypes.memmove(a, b, int(size[j]))

    def _post_wait(self, op: str, descs: Dict[int, tuple]) -> Dict[int, str]:
        """descs: {service: (local, remote, object count)}; post one transfer per service, then wait for all.
        A service whose transfer ends in ERR gets its NIXL agent re-added (_reconnect) and the transfer is retried
        once (a READ so a broken connection does not cut the caller's hit prefix; a WRITE rewrites the same bytes into
        the same reserved slots). A TIMEOUT re-adds only if the registry shows the service's process was replaced."""
        state = self._post_wait_once(op, descs)
        broken = [s for s, v in state.items() if v == "ERR"]
        replaced = [s for s, v in state.items() if v == "TIMEOUT" and self._replaced(s)]
        if broken or replaced:
            again = {s: descs[s] for s in broken if self._reconnect(s)}
            for s in replaced:  # its data may still be moving: no retry; the slots wait for their lease
                self._reconnect(s, "a transfer timeout to a replaced process")
            if again:
                self._count(**{"retried_reads" if op == "READ" else "retried_writes": len(again)})
                state.update(self._post_wait_once(op, again))
            self._log_reconnects()
        return state

    def _replaced(self, s: int) -> bool:
        """Whether the registry's record of service s names another process than the one this client talks to."""
        if not self.cfg.registry_dir:
            return False
        try:
            with open(os.path.join(self.cfg.registry_dir, f"{self.service_names[s]}.json")) as f:
                pid = json.load(f).get("pid")
        except (OSError, ValueError):
            return False
        return pid is not None and pid != self._conn[s].pid

    def _post_wait_once(self, op: str, descs: Dict[int, tuple]) -> Dict[int, str]:
        posted, state = {}, {}
        for s, desc in descs.items():
            local, remote, count = desc[:3]
            epoch = desc[3] if len(desc) > 3 else None
            conn = self._conn[s]
            if conn.suspect and not self._reconnect(s, "its control plane failed"):
                state[s] = "ERR"
                continue
            if self.remotes[s] is None:  # its mapping was dropped and the re-add has not succeeded yet
                state[s] = "ERR"
                continue
            with conn.cv:
                if conn.reconnecting:  # its agent is being re-added: a miss now, never a wait
                    state[s] = "ERR"
                    continue
                if epoch is not None and conn.epoch is not None and epoch != conn.epoch:
                    # the slots were given out in a pool that another thread has replaced since: never copy there
                    state[s] = "ERR"
                    continue
                conn.inflight += 1
            try:
                posted[s] = self.transport.post(op, self.remotes[s], local, remote)
            except Exception as e:
                self._leave(s)
                logger.error(
                    "HiCache NIXL DRAM L3: %s of %d object(s) on %s failed to post: %s",
                    op,
                    count,
                    self.service_names[s],
                    e,
                )
                state[s] = "ERR"
        deadline = time.monotonic() + self.cfg.xfer_timeout_s
        for s, p in posted.items():
            state[s] = self.transport.wait(p, deadline)
            self._leave(s, state[s] == "DONE")
            if state[s] != "DONE":
                logger.error(
                    "HiCache NIXL DRAM L3: %s of %d object(s) on %s: %s%s",
                    op,
                    descs[s][2],
                    self.service_names[s],
                    state[s],
                    (
                        f" after {self.cfg.xfer_timeout_s:.0f} s; its slots stay reserved or pinned until the "
                        "lease ends, as data may still be moving"
                        if state[s] == "TIMEOUT"
                        else ""
                    ),
                )
        failed = sum(1 for v in state.values() if v != "DONE")
        if failed:
            self._count(xfer_errors=failed)
        return state

    def _leave(self, s: int, done: bool = False):
        conn = self._conn[s]
        with conn.cv:
            conn.inflight -= 1
            if done:
                conn.backoff = RECONNECT_MIN_S  # the connection works again
            if conn.reconnecting and conn.inflight == 0:
                conn.cv.notify_all()

    def _reconnect(self, s: int, why: str = "a transfer error") -> bool:
        """Re-add service s's NIXL agent from a fresh hello (the registry's record must still name the same
        endpoint). At most one reconnect per service at a time and per backoff interval; callers never wait on it."""
        conn = self._conn[s]
        with conn.cv:
            now = time.monotonic()
            if conn.reconnecting or now < conn.next_try:
                skip = True
            else:
                skip = False
                conn.reconnecting = True
                conn.next_try = now + conn.backoff
                conn.backoff = min(2 * conn.backoff, RECONNECT_MAX_S)
                # Other threads' transfers on the old agent end first (each ends by its own deadline).
                drained = conn.cv.wait_for(lambda: conn.inflight == 0, timeout=RECONNECT_DRAIN_S)
        if skip:
            self._count(reconnect_skipped=1)
            return False
        t0, err, pid = time.monotonic(), None, None
        try:
            if not drained:
                raise NixlDramError(f"{conn.inflight} transfer(s) still in flight on the old agent")
            pid = self._readd(s)
        except Exception as e:
            err = e
        with conn.cv:
            conn.reconnecting = False
            old_pid, conn.pid = conn.pid, pid if err is None else conn.pid
            if err is None:
                conn.suspect = False
        self._count(**({"reconnects": 1} if err is None else {"reconnect_failed": 1}))
        if err is None:
            logger.warning(
                "HiCache NIXL DRAM L3: reconnect to %s after %s ok in %.3f s (service pid %s -> %s%s); next "
                "allowed in %.0f s",
                self.service_names[s],
                why,
                time.monotonic() - t0,
                old_pid,
                pid,
                ", same process: its data is kept" if pid == old_pid else ", a new process: its data is gone",
                conn.next_try - time.monotonic(),
            )
        else:
            logger.error(
                "HiCache NIXL DRAM L3: reconnect to %s after %s failed in %.3f s: %s; its objects are misses until "
                "the next try in %.0f s",
                self.service_names[s],
                why,
                time.monotonic() - t0,
                err,
                conn.next_try - time.monotonic(),
            )
        return err is None

    def _readd(self, s: int):
        if self.cfg.registry_dir:
            path = os.path.join(self.cfg.registry_dir, f"{self.service_names[s]}.json")
            with open(path) as f:
                rec = json.load(f)
            if rec.get("endpoint") != self.rpc.endpoints[s]:
                raise NixlDramError(
                    f"registry {path} names endpoint {rec.get('endpoint')}, this client routes to "
                    f"{self.rpc.endpoints[s]}"
                )
        replies, errors = self.rpc.call_many(
            {s: ({"op": "hello", "proto": PROTO, "client": self.name}, None)}
        )
        if errors:
            self._drop_mapping(s)
            raise NixlDramError(errors[s])
        hello, payload = replies[s]
        if hello.get("service") != self.service_names[s]:
            raise NixlDramError(f"hello answered by {hello.get('service')}")
        if self.remotes[s] is not None:
            try:
                self.transport.remove_remote(self.remotes[s])
            except Exception as e:  # already gone (a failed earlier re-add): add it anyway
                logger.warning("HiCache NIXL DRAM L3: remove of %s's agent: %r", self.service_names[s], e)
            self.remotes[s] = None
        self.remotes[s] = self.transport.add_remote(hello, payload)
        conn = self._conn[s]
        if conn.epoch is not None and conn.epoch != hello.get("epoch"):
            conn.past_epochs.add(conn.epoch)
        conn.epoch = hello.get("epoch")
        return hello.get("pid")

    def _drop_mapping(self, s: int):
        """Let go of service s's pool when the service cannot be re-added (mapped transports only; called with no
        transfer in flight). Its control plane is gone, so the mapping is of no use, and a restarted service can
        only get the node's memory back once every client has dropped the old pool."""
        if not self.transport.mapped_pool or self.remotes[s] is None:
            return
        try:
            self.transport.remove_remote(self.remotes[s])
        except Exception as e:
            logger.warning("HiCache NIXL DRAM L3: drop of %s's mapping: %r", self.service_names[s], e)
        self.remotes[s] = None
        self._conn[s].suspect = True
        self._count(dropped_mappings=1)
        logger.warning(
            "HiCache NIXL DRAM L3: dropped the mapping of %s's pool (its control plane does not answer); its "
            "objects are misses until it is re-added",
            self.service_names[s],
        )

    def _drop_idle_mapping(self, s: int):
        """_drop_mapping when service s's control plane fails, unless a transfer is in flight on its mapping (that
        transfer ends by itself; the next failed request drops). A client whose requests all fail posts no transfer
        and so never reaches _reconnect: without this it would hold a dead service's pool for good."""
        if not self.transport.mapped_pool:
            return
        conn = self._conn[s]
        with conn.cv:
            if conn.reconnecting or conn.inflight:
                return
            conn.reconnecting = True
        try:
            self._drop_mapping(s)
        finally:
            with conn.cv:
                conn.reconnecting = False

    def _log_reconnects(self):
        now = time.monotonic()
        with self._lock:
            due = now - self._reconnect_logged >= 60.0
            if due:
                self._reconnect_logged = now
                c = dict(self.counters)
        if due:
            logger.info(
                "HiCache NIXL DRAM L3: reconnects %d ok, %d failed, %d skipped (backoff or in progress); %d reads and "
                "%d writes retried; %d transfer errors",
                c["reconnects"],
                c["reconnect_failed"],
                c["reconnect_skipped"],
                c["retried_reads"],
                c["retried_writes"],
                c["xfer_errors"],
            )

    def _transfer_direct(
        self, op: str, plans: Dict[int, list], ptr_parts, size_parts, epochs=None
    ) -> Dict[int, str]:
        """Post one transfer per service, then wait for all; {service: DONE | ERR | TIMEOUT}."""
        descs = {}
        for s, items in plans.items():
            if items:
                local, remote = self._descs(items, ptr_parts, size_parts)
                descs[s] = (local, remote, len(items), (epochs or {}).get(s))  # + the pool the slots are in
        return self._post_wait(op, descs)

    # -- the store interface MooncakeStore uses
    def set_page_units(self, units: Dict[int, int]):
        """{buffer address: a whole number of pages in bytes} for buffers registered later (reg_chunk_mib)."""
        self.page_units.update(units)

    def register_buffer(self, ptr: int, size: int) -> int:
        ptr, size = int(ptr), int(size)
        if self._staging is not None:
            # Not registered; a uint8 view of it lets staged copies run as torch ops (staging mode).
            view = (ctypes.c_uint8 * size).from_address(ptr)
            import torch

            self._host_views.append((ptr, size, torch.frombuffer(view, dtype=torch.uint8)))
            self._host_views.sort(key=lambda v: v[0])
            self._row_views.clear()
            logger.info("HiCache NIXL DRAM L3: host buffer 0x%x (%.2f GiB) not registered (staging mode)", ptr, size / (1 << 30))
            return 0
        if os.environ.get("SGLANG_HICACHE_NIXL_DRAM_SKIP_HOST_REGISTER") == "1":
            # Rig diagnostic: no UCX registration of the host pool; any L3 transfer would then fail.
            logger.info("HiCache NIXL DRAM L3: host buffer 0x%x (%.2f GiB) NOT registered (SKIP_HOST_REGISTER)", ptr, size / (1 << 30))
            return 0
        ranges = registration_ranges(
            ptr, size, self.page_units.get(ptr, 0), self.cfg.reg_chunk_mib << 20
        )
        t0 = time.monotonic()
        self.transport.register_local(ranges)
        logger.info(
            "HiCache NIXL DRAM L3: registered host buffer 0x%x, %.2f GiB%s",
            ptr,
            size / (1 << 30),
            (
                f", {len(ranges)} descriptors of <= {max(n for _, n in ranges) / (1 << 20):.0f} MiB "
                f"in {time.monotonic() - t0:.1f} s"
                if len(ranges) > 1
                else ""
            ),
        )
        return 0

    def batch_is_exist(self, keys: List[str]) -> List[int]:
        out = [0] * len(keys)
        groups = self._route(keys)
        replies, errors = self._call(
            {
                s: ({"op": "exists", "keys": [keys[i] for i in idx]}, None)
                for s, idx in groups.items()
            }
        )
        if errors:
            self._rpc_failed("exists", errors)
        for s, (reply, _) in replies.items():
            for i, present in zip(groups[s], reply["present"]):
                out[i] = 1 if present else 0
        self._count(exists_queries=len(keys))
        return out

    def _request_all(self, op: str, groups, keys, tokens, per_key=None, **fields):
        """One ``op`` request per service for its keys (and per_key lists, split the same way); failed services are
        logged and left out of the replies."""
        per_key = per_key or {}
        replies, errors = self._call(
            {
                s: (
                    {
                        "op": op,
                        "keys": [keys[i] for i in idx],
                        "token": tokens[s],
                        **{k: [v[i] for i in idx] for k, v in per_key.items()},
                        **fields,
                    },
                    None,
                )
                for s, idx in groups.items()
            }
        )
        if errors:
            self._rpc_failed(op, errors)
        return replies

    def batch_put_from(
        self, keys: List[str], ptrs: List[Any], sizes: List[Any]
    ) -> List[int]:
        ptr_parts, size_parts = self._parts(ptrs, sizes)
        totals = [sum(s) for s in size_parts]
        results = [ERR_RPC] * len(keys)
        groups = self._route(keys)
        tokens = {s: self._token() for s in groups}
        replies = self._request_all(
            "alloc",
            groups,
            keys,
            tokens,
            per_key={"sizes": totals},
            lease_s=self.cfg.lease_s,
        )
        plans, skipped, busy = self._plan_writes(groups, replies, results)
        crcs = None
        if self.cfg.verify:  # the caller keeps the pages unchanged until this call returns
            crcs = {
                i: _crc32(ptr_parts[i], size_parts[i])
                for items in plans.values()
                for i, _ in items
            }
        epochs = {s: reply.get("epoch") for s, (reply, _) in replies.items()}
        state = self._transfer("WRITE", plans, ptr_parts, size_parts, epochs)
        put, put_bytes = self._commit(
            plans, state, keys, tokens, totals, results, crcs
        )
        if (
            busy
        ):  # written by another writer of the same key: stored only once it committed
            present = self.batch_is_exist([keys[i] for i in busy])
            for i, p in zip(busy, present):
                results[i] = 0 if p else ERR_BUSY
            skipped += sum(present)
        self._count(
            puts=put,
            put_bytes=put_bytes,
            put_skipped=skipped,
            put_failed=len(keys) - put - skipped,
        )
        if put and not self._first["put"]:
            self._first["put"] = True
            logger.info(
                "HiCache NIXL DRAM L3: first write ok, %d object(s), %d bytes",
                put,
                put_bytes,
            )
        return results

    @staticmethod
    def _plan_writes(groups, replies, results):
        """({service: [(object, slot address)]} to write, objects already stored, objects another writer of the same
        key, hence the same bytes, is writing); a stored object succeeds without a write."""
        plans, skipped, busy, no_space = {}, 0, [], 0
        for s, (reply, _) in replies.items():
            plans[s] = []
            for i, addr in zip(groups[s], reply["addrs"]):
                if addr >= 0:
                    plans[s].append((i, addr))
                elif addr == EXISTS:
                    results[i] = 0
                    skipped += 1
                elif addr == BUSY:
                    busy.append(i)
                else:
                    results[i] = ERR_SPACE
                    no_space += 1
        if no_space:
            logger.error(
                "HiCache NIXL DRAM L3: no slot for %d object(s) (the pool is full of objects being written or "
                "read, or an object is larger than a slab)",
                no_space,
            )
        return plans, skipped, busy

    def _commit(self, plans, state, keys, tokens, totals, results, crcs=None):
        """Publish what was written (with each object's CRC32 under verify), free what failed; a timed-out write
        keeps its slots until the lease ends. Returns (objects, bytes) stored."""
        commits = {
            s: (
                {
                    "op": "commit",
                    "token": tokens[s],
                    "keys": [keys[i] for i, _ in items],
                    "ok": [state.get(s) == "DONE"] * len(items),
                    **({"crcs": [crcs[i] for i, _ in items]} if crcs is not None else {}),
                },
                None,
            )
            for s, items in plans.items()
            if items and state.get(s) != "TIMEOUT"
        }
        replies, errors = self._call(commits) if commits else ({}, {})
        if errors:  # the reservations expire with their lease
            self._rpc_failed("commit", errors)
        put = put_bytes = lost = 0
        for s, items in plans.items():
            done = replies[s][0]["done"] if s in replies else [False] * len(items)
            for (i, _), d in zip(items, done):
                if d:
                    results[i] = 0
                    put += 1
                    put_bytes += totals[i]
                else:
                    results[i] = ERR_LEASE if state.get(s) == "DONE" else ERR_XFER
                    lost += state.get(s) == "DONE"
        if lost:
            logger.error(
                "HiCache NIXL DRAM L3: %d written object(s) were not committed (lease expired?)",
                lost,
            )
        return put, put_bytes

    def batch_get_into(
        self, keys: List[str], ptrs: List[Any], sizes: List[Any]
    ) -> List[int]:
        ptr_parts, size_parts = self._parts(ptrs, sizes)
        totals = [sum(s) for s in size_parts]
        results = [ERR_RPC] * len(keys)
        groups = self._route(keys)
        tokens = {s: self._token() for s in groups}
        replies = self._request_all(
            "lookup", groups, keys, tokens, lease_s=self.cfg.lease_s
        )
        plans, missing = self._plan_reads(groups, replies, totals, results)
        epochs = {s: reply.get("epoch") for s, (reply, _) in replies.items()}
        state = self._transfer("READ", plans, ptr_parts, size_parts, epochs)
        pinned = {
            s
            for s, (reply, _) in replies.items()
            if max(reply["addrs"]) >= 0 and state.get(s) != "TIMEOUT"
        }
        _, errors = self._call(
            {s: ({"op": "release", "token": tokens[s]}, None) for s in pinned}
        )
        if errors:  # the pins expire with their lease
            self._rpc_failed("release", errors)
        got = got_bytes = 0
        for s, items in plans.items():
            for i, _ in items:
                if state.get(s) == "DONE":
                    results[i] = totals[i]
                    got += 1
                    got_bytes += totals[i]
                else:
                    results[i] = ERR_XFER
        if self.cfg.verify:
            got, got_bytes = self._verify_reads(
                groups, replies, plans, state, keys, ptr_parts, size_parts, totals, results, got, got_bytes
            )
        self._count(
            gets=got,
            get_bytes=got_bytes,
            get_missing=missing,
            get_failed=len(keys) - got - missing,
        )
        if got and not self._first["get"]:
            self._first["get"] = True
            logger.info(
                "HiCache NIXL DRAM L3: first read ok, %d object(s), %d bytes",
                got,
                got_bytes,
            )
        return results

    def _verify_reads(
        self, groups, replies, plans, state, keys, ptr_parts, size_parts, totals, results, got, got_bytes
    ):
        """Check each object read against the CRC32 its writer committed; a mismatch becomes ERR_VERIFY. A service
        that keeps no CRC for an object (written without verify) leaves it unchecked."""
        ok = bad = unknown = 0
        first_bad = None
        for s, items in plans.items():
            if state.get(s) != "DONE":
                continue
            reply = replies[s][0]
            want = dict(zip(groups[s], reply.get("crcs") or [None] * len(groups[s])))
            for i, _ in items:
                if want.get(i) is None:
                    unknown += 1
                elif _crc32(ptr_parts[i], size_parts[i]) == want[i]:
                    ok += 1
                else:
                    bad += 1
                    first_bad = first_bad or keys[i]
                    results[i] = ERR_VERIFY
                    got -= 1
                    got_bytes -= totals[i]
        self._count(verified=ok, verify_mismatch=bad, verify_unknown=unknown)
        if bad:
            logger.error(
                "HiCache NIXL DRAM L3: verify mismatch on %d object(s) (first %s): the bytes read differ from the "
                "CRC32 recorded at write; not used",
                bad,
                first_bad,
            )
        now = time.monotonic()
        with self._lock:
            first = ok and not self._first["verify"]
            self._first["verify"] = self._first["verify"] or bool(ok)
            due = now - self._verify_logged >= 60.0
            if first or due:
                self._verify_logged = now
                c = dict(self.counters)
        if first or due:
            logger.info(
                "HiCache NIXL DRAM L3: verify: %d object(s) matched their write CRC32, %d mismatched, %d had none",
                c["verified"],
                c["verify_mismatch"],
                c["verify_unknown"],
            )
        return got, got_bytes

    @staticmethod
    def _plan_reads(groups, replies, totals, results):
        """{service: [(object, slot address)]} to read; a stored object of another size is never read."""
        plans, missing, mismatched = {}, 0, 0
        for s, (reply, _) in replies.items():
            plans[s] = []
            for i, addr, size in zip(groups[s], reply["addrs"], reply["sizes"]):
                if addr < 0:
                    results[i] = ERR_MISSING
                    missing += 1
                elif size != totals[i]:
                    results[i] = ERR_SIZE
                    mismatched += 1
                else:
                    plans[s].append((i, addr))
        if mismatched:
            logger.error(
                "HiCache NIXL DRAM L3: %d stored object(s) differ in size from the page they would fill; "
                "not read",
                mismatched,
            )
        return plans, missing

    def batch_put_from_multi_buffers(self, keys, ptrs, sizes) -> List[int]:
        return self.batch_put_from(keys, ptrs, sizes)

    def batch_get_into_multi_buffers(self, keys, ptrs, sizes) -> List[int]:
        return self.batch_get_into(keys, ptrs, sizes)

    def remove_all(self) -> int:
        replies, errors = self.rpc.call_many(
            {s: ({"op": "clear"}, None) for s in range(len(self.services))}
        )
        if errors:
            self._rpc_failed("clear", errors)
        return sum(r["removed"] for r, _ in replies.values())

    def service_stats(self) -> Dict[str, dict]:
        replies, errors = self.rpc.call_many(
            {s: ({"op": "stats"}, None) for s in range(len(self.services))}
        )
        if errors:
            self._rpc_failed("stats", errors)
        return {self.service_names[s]: r for s, (r, _) in replies.items()}

    def close(self):
        if self.cfg.verify:
            c = dict(self.counters)
            logger.info(
                "HiCache NIXL DRAM L3: verify: %d object(s) matched their write CRC32, %d mismatched, %d had none",
                c["verified"],
                c["verify_mismatch"],
                c["verify_unknown"],
            )
        try:
            self.transport.close()
        finally:
            self.rpc.close()
