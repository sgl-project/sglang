# SPDX-License-Identifier: Apache-2.0
"""Client side of a remote-DRAM HiCache L3 (v2): multi-stream concurrent NVLink copy + fast control plane.

Enhancements over v1:
  1. Multi-stream concurrent NVLink copy (``SGLANG_HICACHE_NVL3_COPY_STREAMS=8``): each remote L3 shard
     copies on its own non-blocking CUDA stream (``shard_idx % copy_streams``) with single batch sync via
     ``NvlinkTransport.wait_many()``, eliminating single-stream serialization across 8 decode-node shards.
  2. Fast control plane:
     - ``msgspec.msgpack`` binary framing (negotiated via ``hello`` with seamless JSON fallback; per-thread
       Encoder/Decoder for thread safety).
     - Compact 16-byte ``blake2b(digest_size=16)`` binary keys (negotiated when server enables ``--compact-keys``
       and msgpack codec is active; routing stays on original string keys for 100% deterministic 1024-slot LUT).
     - Lookup-lease reuse (``reuse_lookup_lease`` / ``pin_on_lookup``): pins slots during read ``batch_is_exist``
       so the immediately following ``batch_get_into`` skips the redundant ``lookup`` RPC round-trip.
  3. Eviction-gated prefix-head refresh (``touch_prefix``): on tail hits, piggybacks upstream ``prefix_keys``
     onto ``release`` (or parallel ``touch_prefix``) ONLY for shards actively evicting (``ev=1``; 0% overhead
     when under-capacity).

Imports only stdlib, msgspec (optional fallback), pyzmq, numpy and nixl (the last three lazily).
"""

import ctypes
import functools
import glob
import inspect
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
from hashlib import blake2b as _blake2b
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    import msgspec

    _HAS_MSGSPEC_STRUCT = hasattr(msgspec, "Struct") and hasattr(msgspec, "convert")
    _HAS_MSGSPEC_MSGPACK = (
        hasattr(msgspec, "msgpack")
        and hasattr(msgspec.msgpack, "Encoder")
        and hasattr(msgspec.msgpack, "Decoder")
    )
except Exception:
    msgspec = None  # type: ignore[assignment]
    _HAS_MSGSPEC_STRUCT = False
    _HAS_MSGSPEC_MSGPACK = False

logger = logging.getLogger(__name__)

PROTO = 1
COMPACT_KEY_BYTES = 16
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
ERR_VERIFY = (
    -9
)  # get: the bytes read differ from the CRC32 recorded when the object was written

EXTRA_PREFIX = "nixl_dram_"


@functools.lru_cache(maxsize=65536)
def _compact_str_key(key: str) -> bytes:
    return _blake2b(key.encode("utf-8"), digest_size=COMPACT_KEY_BYTES).digest()


def compact_key(key) -> bytes:
    """Canonical 16-byte blake2b digest for an L3 object key (cached for hot repeat prefixes)."""
    if type(key) is bytes:
        if len(key) == COMPACT_KEY_BYTES:
            return key
        return _blake2b(key, digest_size=COMPACT_KEY_BYTES).digest()
    return _compact_str_key(key)


class NixlDramError(RuntimeError):
    pass


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() not in ("0", "false", "no", "off")


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return int(raw.strip())


if _HAS_MSGSPEC_STRUCT:
    _ConfigBase = msgspec.Struct
    _config_kw = dict(frozen=True, kw_only=True)
else:

    class _FallbackStruct:
        pass

    _ConfigBase = _FallbackStruct  # type: ignore[misc]
    _config_kw = {}


class NixlDramConfig(_ConfigBase, **_config_kw):  # type: ignore[misc]
    """Settings, each from ``--hicache-storage-backend-extra-config`` key ``nixl_dram_<name>``."""

    registry_dir: str = ""
    endpoints: str = ""
    expected_services: int = 0
    ucx_devices: str = "mlx5_0,mlx5_1,mlx5_2,mlx5_5"
    transport: str = "nixl"  # nixl | shm | nvlink
    nvlink_device: int = -1
    nvlink_pin_local: bool = False
    nvlink_create_context: bool = False
    # v2 multi-stream concurrent NVLink copy (overridden by SGLANG_HICACHE_NVL3_COPY_STREAMS when set)
    nvlink_copy_streams: int = 8
    # v2 fast control plane
    rpc_codec: str = "auto"  # auto (negotiate msgpack + JSON fallback) | msgpack | json
    compact_keys: bool = True  # use 16B blake2b wire keys when server advertises --compact-keys + msgpack
    reuse_lookup_lease: bool = (
        False  # pin slots on read exists so batch_get_into skips lookup RPC
    )
    lookup_lease_s: float = 15.0  # short lease for pinned-on-exists keys
    touch_prefix: bool = True  # participate in eviction-gated prefix-head refresh when server enables --touch-prefix
    num_workers: int = 2
    engine_config: str = ""
    reg_chunk_mib: int = 0
    rpc_timeout_s: float = 30.0
    xfer_timeout_s: float = 60.0
    lease_s: float = 300.0
    discovery_timeout_s: float = 600.0
    verify: bool = False

    if not _HAS_MSGSPEC_STRUCT:

        def __init__(self, **kwargs):
            defaults = {
                k: v
                for k, v in NixlDramConfig.__dict__.items()
                if not k.startswith("_")
                and not callable(v)
                and not isinstance(v, (classmethod, staticmethod))
            }
            for k, v in defaults.items():
                object.__setattr__(self, k, kwargs.get(k, v))

    @classmethod
    def _field_names(cls):
        if _HAS_MSGSPEC_STRUCT:
            return set(cls.__struct_fields__)
        return {
            k
            for k, v in cls.__dict__.items()
            if not k.startswith("_")
            and not callable(v)
            and not isinstance(v, (classmethod, staticmethod))
        }

    @classmethod
    def load(cls, extra_config: Optional[dict] = None) -> "NixlDramConfig":
        values = {
            k[len(EXTRA_PREFIX) :]: v
            for k, v in (extra_config or {}).items()
            if k.startswith(EXTRA_PREFIX)
        }
        # Environment overrides (applied only when not explicitly set in extra_config)
        if (
            "nvlink_copy_streams" not in values
            and "SGLANG_HICACHE_NVL3_COPY_STREAMS" in os.environ
        ):
            values["nvlink_copy_streams"] = _env_int(
                "SGLANG_HICACHE_NVL3_COPY_STREAMS", 8
            )
        if "rpc_codec" not in values and "SGLANG_HICACHE_NVL3_RPC_CODEC" in os.environ:
            values["rpc_codec"] = os.environ["SGLANG_HICACHE_NVL3_RPC_CODEC"].strip()
        if (
            "compact_keys" not in values
            and "SGLANG_HICACHE_NVL3_COMPACT_KEYS" in os.environ
        ):
            values["compact_keys"] = _env_bool("SGLANG_HICACHE_NVL3_COMPACT_KEYS", True)
        if (
            "reuse_lookup_lease" not in values
            and "SGLANG_HICACHE_NVL3_REUSE_LOOKUP_LEASE" in os.environ
        ):
            values["reuse_lookup_lease"] = _env_bool(
                "SGLANG_HICACHE_NVL3_REUSE_LOOKUP_LEASE", False
            )
        if (
            "touch_prefix" not in values
            and "SGLANG_HICACHE_NVL3_TOUCH_PREFIX" in os.environ
        ):
            values["touch_prefix"] = _env_bool("SGLANG_HICACHE_NVL3_TOUCH_PREFIX", True)

        unknown = set(values) - cls._field_names()
        if unknown:
            raise ValueError(
                f"unknown nixl_dram settings: {sorted(EXTRA_PREFIX + k for k in unknown)}"
            )
        if isinstance(values.get("endpoints"), (list, tuple)):
            values["endpoints"] = ",".join(values["endpoints"])
        if _HAS_MSGSPEC_STRUCT:
            cfg = msgspec.convert(values, cls, strict=False)
        else:
            cfg = cls(**values)
        cfg.validate()
        return cfg

    def validate(self):
        if self.transport not in ("nixl", "shm", "nvlink"):
            raise ValueError(
                f"nixl_dram_transport must be nixl, shm or nvlink, not {self.transport!r}"
            )
        if self.rpc_codec not in ("auto", "msgpack", "json"):
            raise ValueError(
                f"nixl_dram_rpc_codec must be auto, msgpack or json, not {self.rpc_codec!r}"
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
        if (
            min(
                self.rpc_timeout_s,
                self.xfer_timeout_s,
                self.lease_s,
                self.lookup_lease_s,
            )
            <= 0
        ):
            raise ValueError("nixl_dram timeouts and lease must be positive")
        if self.lease_s <= self.xfer_timeout_s:
            raise ValueError(
                f"nixl_dram_lease_s ({self.lease_s}) must exceed nixl_dram_xfer_timeout_s ({self.xfer_timeout_s})"
            )

    def devices(self) -> List[str]:
        return [d.strip() for d in self.ucx_devices.split(",") if d.strip()]


def registration_ranges(
    ptr: int, size: int, unit: int, limit: int
) -> List[Tuple[int, int]]:
    if limit <= 0 or unit <= 0 or size <= limit:
        return [(ptr, size)]
    unit = math.lcm(unit, 1 << 16)
    step = max(limit // unit, 1) * unit
    return [(ptr + off, min(step, size - off)) for off in range(0, size, step)]


def _crc32(ptrs: Sequence[int], sizes: Sequence[int]) -> int:
    crc = 0
    for p, n in zip(ptrs, sizes):
        crc = zlib.crc32((ctypes.c_char * int(n)).from_address(int(p)), crc)
    return crc


def discover_services(
    cfg: NixlDramConfig, clock=time.monotonic, sleep=time.sleep
) -> List[dict]:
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
                continue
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
    """One REQ socket per (thread, service); supports per-service negotiated msgspec.msgpack with JSON fallback."""

    def __init__(
        self, endpoints: Sequence[str], timeout_s: float, allow_msgpack: bool = True
    ):
        import zmq

        self.zmq = zmq
        self.endpoints = list(endpoints)
        self.timeout_ms = int(timeout_s * 1000)
        self.allow_msgpack = bool(allow_msgpack and _HAS_MSGSPEC_MSGPACK)
        self.codecs: List[str] = ["json"] * len(self.endpoints)
        self.ctx = zmq.Context()
        self.local = threading.local()
        self.lock = threading.Lock()
        self.all_socks = []

    def set_codec(self, i: int, codec: str):
        self.codecs[i] = (
            "msgpack" if (codec == "msgpack" and self.allow_msgpack) else "json"
        )

    def _mp_pair(self):
        if not self.allow_msgpack:
            return None, None
        pair = getattr(self.local, "mp_pair", None)
        if pair is None:
            pair = (msgspec.msgpack.Encoder(), msgspec.msgpack.Decoder())
            self.local.mp_pair = pair
        return pair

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
        socks = getattr(self.local, "socks", None)
        s = socks.pop(i, None) if socks is not None else None
        if s is not None:
            s.close(0)

    def call_many(
        self,
        requests: Dict[int, Tuple[dict, Optional[bytes]]],
        force_json: bool = False,
    ) -> Tuple[Dict[int, Tuple[dict, Optional[bytes]]], Dict[int, str]]:
        """({service: (reply, payload)}, {service: error}) for {service: (request, payload)}."""
        replies, errors, sent = {}, {}, []
        enc, dec = self._mp_pair()
        for i, (req, payload) in requests.items():
            try:
                if (not force_json) and self.codecs[i] == "msgpack" and enc is not None:
                    hdr = enc.encode(req)
                else:
                    hdr = json.dumps(req).encode()
                frames = [hdr] + ([payload] if payload is not None else [])
                self._sock(i).send_multipart(frames)
                sent.append(i)
            except self.zmq.ZMQError as e:
                errors[i] = f"send to {self.endpoints[i]}: {e}"
                self._reset(i)
        for i in sent:
            try:
                frames = self._sock(i).recv_multipart()
            except self.zmq.ZMQError as e:
                errors[i] = (
                    f"no reply from {self.endpoints[i]} in {self.timeout_ms} ms: {e}"
                )
                self._reset(i)
                continue
            raw = frames[0]
            if raw and raw[0] == 0x7B:  # '{' -> JSON
                reply = json.loads(raw)
            elif dec is not None:
                reply = dec.decode(raw)
            else:
                errors[i] = (
                    f"{self.endpoints[i]}: non-JSON reply received without msgspec"
                )
                continue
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

    mapped_pool = False

    def __init__(self, name: str, cfg: NixlDramConfig):
        from nixl._api import nixl_agent, nixl_agent_config, nixl_thread_sync_t

        conf = nixl_agent_config(
            enable_prog_thread=os.environ.get(
                "SGLANG_HICACHE_NIXL_DRAM_PROG_THREAD", "1"
            )
            != "0",
            enable_listen_thread=False,
            backends=[],
            sync_mode=nixl_thread_sync_t.NIXL_THREAD_SYNC_RW,
        )
        self.agent = nixl_agent(name, conf)
        params = {"num_workers": str(cfg.num_workers)}
        if cfg.devices():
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

    def post(
        self, op: str, remote, local, remote_descs, shard_idx: Optional[int] = None
    ):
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
            logger.error(
                "HiCache NIXL DRAM L3: transfer status to %s: %r", posted[2], e
            )
            return "ERR"
        finally:
            try:
                agent.release_xfer_handle(handle)
            except Exception as e:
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
    """Same-host transport for tests and smoke checks: maps a service's /dev/shm pool and copies with memmove."""

    mapped_pool = False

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
            addr = self.libc.mmap(None, hello["pool_bytes"], 3, 0x01, fd, 0)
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

    def post(
        self, op: str, remote, local, remote_descs, shard_idx: Optional[int] = None
    ):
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
    """NVLink transport (v2 multi-stream): fabric-exported pinned host memory with per-shard CUDA copy streams and
    single batch synchronization via ``wait_many()``."""

    mapped_pool = True

    def __init__(self, name: str, cfg: NixlDramConfig):
        import numpy as np

        try:
            from . import nvlink_vmm
        except ImportError:
            import nvlink_vmm

        self.np, self.vmm = np, nvlink_vmm
        device = cfg.nvlink_device
        if device < 0:
            import torch

            device = torch.cuda.current_device()
        copy_streams = nvlink_vmm.resolve_copy_streams(
            getattr(cfg, "nvlink_copy_streams", None)
        )
        self.importer = nvlink_vmm.Importer(
            device=device,
            create_context=cfg.nvlink_create_context,
            copy_streams=copy_streams,
        )
        self.copy_streams = self.importer.num_copy_streams
        self.device_numa = dict(nvlink_vmm.gpus_by_numa()).get(device)
        self.misplaced = []
        self.pin_local = cfg.nvlink_pin_local
        self.local_start = np.empty(0, dtype=np.uint64)
        self.local_end = np.empty(0, dtype=np.uint64)
        self.pinned, self.maps = [], []
        self._next_remote_idx = 0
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
            logger.info(
                "HiCache NIXL DRAM L3 (nvlink): placement of host buffer 0x%x not checked (no answer)",
                ptr,
            )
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
        chunk_start = np.array([o for o, _ in chunks], dtype=np.uint64)
        chunk_end = np.array([o + n for o, n in chunks], dtype=np.uint64)
        with self.lock:
            r_idx = self._next_remote_idx
            self._next_remote_idx += 1
        remote = (
            hello["pool_base"],
            hello["pool_bytes"],
            mapping,
            chunk_start,
            chunk_end,
            r_idx,
        )
        self.maps.append(remote)
        return remote

    def remove_remote(self, remote):
        if remote in self.maps:
            self.maps.remove(remote)
            self.importer.unmap(remote[2])

    def post(
        self, op: str, remote, local, remote_descs, shard_idx: Optional[int] = None
    ):
        np = self.np
        base, size, mapping, chunk_start, chunk_end = remote[:5]
        r_idx = remote[5] if len(remote) > 5 else 0
        s_idx = r_idx if shard_idx is None else int(shard_idx)
        la = np.asarray(local, dtype=np.uint64).reshape(-1, 3)
        ra = np.asarray(remote_descs, dtype=np.uint64).reshape(-1, 3)
        addr, n = la[:, 0], np.ascontiguousarray(la[:, 1])
        if la.shape != ra.shape or not np.array_equal(n, ra[:, 1]):
            raise NixlDramError("local and remote descriptors differ in count or size")
        i = np.searchsorted(self.local_start, addr, side="right").astype(np.int64) - 1
        if (
            len(self.local_start) == 0
            or bool((i < 0).any())
            or bool((addr + n > self.local_end[i]).any())
        ):
            raise NixlDramError(f"a local range of {len(n)} is not registered")
        off = ra[:, 0] - np.uint64(base)
        if bool((ra[:, 0] < np.uint64(base)).any()) or bool(
            (off + n > np.uint64(size)).any()
        ):
            raise NixlDramError(f"a remote range of {len(n)} is outside the pool")
        c = np.searchsorted(chunk_start, off, side="right").astype(np.int64) - 1
        if bool((off + n > chunk_end[c]).any()):
            raise NixlDramError(f"a remote range of {len(n)} crosses a pool chunk")
        mapped = np.ascontiguousarray(off + np.uint64(mapping.addr))
        local_addr = np.ascontiguousarray(addr)
        dsts, srcs = (mapped, local_addr) if op == "WRITE" else (local_addr, mapped)
        stream = self.importer.post(dsts=dsts, srcs=srcs, sizes=n, shard_idx=s_idx)
        return stream, dsts, srcs, n  # keep arrays alive until wait() / wait_many()

    def wait(self, posted, deadline: float) -> str:
        return self.importer.wait(stream=posted[0], deadline=deadline)

    def wait_many(
        self, posted_by_svc: Dict[int, Any], deadline: float
    ) -> Dict[int, str]:
        """Single batch sync across all posted shard streams (keeps posted numpy arrays alive until completion)."""
        streams = {s: p[0] for s, p in posted_by_svc.items()}
        return self.importer.wait_many(streams, deadline=deadline)

    def close(self):
        for remote in self.maps:
            self.importer.unmap(remote[2])
        self.maps = []
        self.vmm.host_unregister(self.pinned)
        self.pinned = []
        self.importer.close()


RECONNECT_MIN_S, RECONNECT_MAX_S = 1.0, 30.0
RECONNECT_DRAIN_S = 5.0


class _Conn:
    """One service's connection state: transfers in flight on its current agent, and reconnect backoff."""

    def __init__(self, pid, epoch=None):
        self.cv = threading.Condition()
        self.inflight = 0
        self.reconnecting = False
        self.next_try = 0.0
        self.backoff = RECONNECT_MIN_S
        self.pid = pid
        self.epoch = epoch
        self.past_epochs = set()
        self.suspect = False


ROUTE_TABLE_SIZE = 1024
ROUTE_TABLE_MASK = ROUTE_TABLE_SIZE - 1
_MAX_PENDING_LEASE_BATCHES = 4


def _build_weighted_route_lut(
    pool_bytes: Sequence[int], table_size: int = ROUTE_TABLE_SIZE
) -> Tuple[Tuple[int, ...], List[int]]:
    """Build a deterministic `table_size`-entry routing LUT proportional to each shard's `pool_bytes`
    using largest-remainder (Hamilton) apportionment. Uniform 1/n when all pools have equal size."""
    n = len(pool_bytes)
    if n == 0:
        raise NixlDramError(
            "no NIXL DRAM L3 service configured for weighted route table"
        )
    if table_size <= 0 or (table_size & (table_size - 1)) != 0:
        raise ValueError(
            f"route table size must be a positive power of two, not {table_size}"
        )
    weights = [int(w) for w in pool_bytes]
    total = sum(weights)
    if total <= 0 or all(w == weights[0] for w in weights):
        weights = [1] * n
        total = n
    floors = [(table_size * w) // total for w in weights]
    remainders = [(table_size * w) % total for w in weights]
    leftover = table_size - sum(floors)
    counts = list(floors)
    for idx in sorted(range(n), key=lambda i: (-remainders[i], i))[:leftover]:
        counts[idx] += 1
    lut = tuple(i for i, c in enumerate(counts) for _ in range(c))
    return lut, counts


def _accepts_shard_idx(fn) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    if "shard_idx" in sig.parameters:
        return True
    return any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())


class NixlDramClient:
    """A store over every service: keys are routed by CRC32 over a capacity-weighted 1024-slot LUT."""

    def __init__(self, cfg: NixlDramConfig, name: Optional[str] = None, transport=None):
        self.cfg = cfg
        self.name = (
            name
            or f"sglang-hicache-l3-{socket.gethostname()}-{os.getpid()}-{uuid.uuid4().hex[:8]}"
        )
        self.services = discover_services(cfg)
        if not self.services:
            raise NixlDramError("no NIXL DRAM L3 service configured")
        allow_mp = (cfg.rpc_codec != "json") and _HAS_MSGSPEC_MSGPACK
        self.rpc = _Rpc(
            [s["endpoint"] for s in self.services],
            cfg.rpc_timeout_s,
            allow_msgpack=allow_mp,
        )
        if transport is None:
            transport = {
                "nixl": NixlTransport,
                "shm": ShmTransport,
                "nvlink": NvlinkTransport,
            }[cfg.transport](self.name, cfg)
        self.transport = transport
        self._post_takes_shard_idx = _accepts_shard_idx(self.transport.post)
        self._has_wait_many = callable(getattr(self.transport, "wait_many", None))
        self.remotes = []
        self.page_units: Dict[int, int] = {}
        hello_codecs = ["msgpack", "json"] if allow_mp else ["json"]
        replies, errors = self.rpc.call_many(
            {
                i: (
                    {
                        "op": "hello",
                        "proto": PROTO,
                        "client": self.name,
                        "codecs": hello_codecs,
                    },
                    None,
                )
                for i in range(len(self.services))
            },
            force_json=True,
        )
        if errors:
            self.rpc.close()
            raise NixlDramError(f"NIXL DRAM L3 services unreachable: {errors}")
        self.service_names = []
        self._service_compact_keys: List[bool] = []
        self._service_pin_on_lookup: List[bool] = []
        self._service_touch_prefix: List[bool] = []
        self._shard_evicting: List[bool] = []
        for i in range(len(self.services)):
            hello, payload = replies[i]
            if hello.get("transport") != cfg.transport:
                raise NixlDramError(
                    f"service {hello.get('service')} serves transport {hello.get('transport')}, this client "
                    f"{cfg.transport}"
                )
            self.remotes.append(self.transport.add_remote(hello, payload))
            self.service_names.append(hello.get("service"))
            self._apply_hello_caps(i, hello)
        self._service_pool_bytes = [
            int(replies[i][0]["pool_bytes"]) for i in range(len(self.services))
        ]
        self.pool_bytes = sum(self._service_pool_bytes)
        self._route_lut, route_counts = _build_weighted_route_lut(
            self._service_pool_bytes
        )
        self._seq = itertools.count()
        self._lock = threading.Lock()
        self._lease_tls = threading.local()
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
            lookup_lease_hits=0,
            lookup_lease_misses=0,
            lookup_lease_released=0,
            lookup_rpcs_saved=0,
            touch_prefix_sent=0,
            touch_prefix_skipped_under_cap=0,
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
        logger.info(
            "HiCache NIXL DRAM L3: weighted route table active (table=%d): %s",
            len(self._route_lut),
            ", ".join(
                f"{self.service_names[i]}={route_counts[i]}/{len(self._route_lut)} "
                f"({self._service_pool_bytes[i] / (1 << 30):.1f} GiB)"
                for i in range(len(self.services))
            ),
        )
        logger.info(
            "HiCache NIXL DRAM L3 v2: codecs=%s compact_keys=%s pin_on_lookup=%s reuse_lookup_lease=%s "
            "touch_prefix=%s copy_streams=%s",
            sorted(set(self.rpc.codecs)),
            any(self._service_compact_keys),
            any(self._service_pin_on_lookup),
            cfg.reuse_lookup_lease,
            any(self._service_touch_prefix),
            getattr(self.transport, "copy_streams", 1),
        )
        self._staging = None
        self._init_staging(
            int(os.environ.get("SGLANG_HICACHE_NIXL_DRAM_STAGING_MIB", "0") or 0)
        )

    def _apply_hello_caps(self, i: int, hello: dict):
        codec = hello.get("codec", "json")
        self.rpc.set_codec(i, codec)
        features = set(hello.get("features") or ())
        use_compact = bool(
            self.cfg.compact_keys
            and hello.get("compact_keys", False)
            and self.rpc.codecs[i] == "msgpack"
        )
        pin_ok = "pin_on_lookup" in features
        tp_ok = bool(self.cfg.touch_prefix and hello.get("touch_prefix", False))
        ev_now = bool(hello.get("evicting", 0))
        while len(self._service_compact_keys) <= i:
            self._service_compact_keys.append(False)
            self._service_pin_on_lookup.append(False)
            self._service_touch_prefix.append(False)
            self._shard_evicting.append(False)
        self._service_compact_keys[i] = use_compact
        self._service_pin_on_lookup[i] = pin_ok
        self._service_touch_prefix[i] = tp_ok
        self._shard_evicting[i] = ev_now

    def _wire_keys(self, s: int, keys: Sequence[str]) -> List[Any]:
        if s < len(self._service_compact_keys) and self._service_compact_keys[s]:
            return [compact_key(k) for k in keys]
        return list(keys)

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
        self._host_views = []
        self._row_views = {}
        logger.info(
            "HiCache NIXL DRAM L3: staging region %d MiB registered; host pool is not registered",
            staging_mib,
        )

    # -- helpers
    def _token(self) -> str:
        return f"{self.name}:{next(self._seq)}"

    def _route(self, keys: Sequence[str]) -> Dict[int, List[int]]:
        lut = self._route_lut
        groups: Dict[int, List[int]] = {}
        for i, k in enumerate(keys):
            groups.setdefault(
                lut[zlib.crc32(k.encode()) & ROUTE_TABLE_MASK], []
            ).append(i)
        return groups

    def _count(self, **kw):
        with self._lock:
            for k, v in kw.items():
                self.counters[k] += v

    def _call(self, requests, force_json: bool = False):
        sent = {s: self._conn[s].epoch for s in requests}
        replies, errors = self.rpc.call_many(requests, force_json=force_json)
        for s, (reply, _) in list(replies.items()):
            if "ev" in reply and s < len(self._shard_evicting):
                self._shard_evicting[s] = bool(reply["ev"])
            epoch, conn = reply.get("epoch"), self._conn[s]
            if epoch is None or conn.epoch is None or epoch == conn.epoch:
                continue
            if epoch in conn.past_epochs:
                self._count(stale_replies=1)
                del replies[s]
                errors[s] = (
                    f"stale reply from {self.rpc.endpoints[s]}: for pool {epoch}, its pool is {conn.epoch}"
                )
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
                errors[s] = (
                    f"stale reply from {self.rpc.endpoints[s]}: for pool {epoch}, its pool is {conn.epoch}"
                )
        for s, e in list(errors.items()):
            if (
                e.startswith(("send to ", "no reply from "))
                and self._conn[s].epoch != sent[s]
            ):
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
        with self._staging_lock:
            return self._transfer_staged(op, plans, ptr_parts, size_parts)

    def _transfer_staged(self, op, plans, ptr_parts, size_parts) -> Dict[int, str]:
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
                    logger.error(
                        "HiCache NIXL DRAM L3: object of %d bytes exceeds the %d byte staging region",
                        n,
                        cap,
                    )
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
            svc, ptr, size, raddr = (
                np.asarray(x, dtype=np.int64) for x in (svc, ptr, size, raddr)
            )
            dst = self._stage_layout(ptr, size)
            if op == "WRITE":
                self._stage_copy(True, ptr, size, dst)
            descs = {}
            for s in np.unique(svc):
                m = svc == s
                local = np.stack(
                    [base + dst[m], size[m], np.zeros(int(m.sum()), np.int64)], axis=1
                ).astype(np.uint64)
                remote = np.stack(
                    [raddr[m], size[m], np.zeros(int(m.sum()), np.int64)], axis=1
                ).astype(np.uint64)
                descs[int(s)] = (
                    local,
                    remote,
                    sum(1 for c in chunk if items[c][0] == s),
                )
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
        import numpy as np

        bases = np.asarray([v[0] for v in self._host_views] or [0], dtype=np.int64)
        buf = np.searchsorted(bases, ptr, side="right") - 1
        key = buf * (1 << 40) + size
        _, first, inv = np.unique(key, return_index=True, return_inverse=True)
        order = np.argsort(first, kind="stable")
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
                    if not np.all(np.diff(dst[m]) == n):
                        continue
                    rows = self._row_views.get((int(b), int(n)))
                    if rows is None:
                        rows = ht[: (hs // int(n)) * int(n)].view(-1, int(n))
                        self._row_views[(int(b), int(n))] = rows
                    idx = torch.from_numpy((ptr[m] - hb) // n)
                    stage = self._stage_t[
                        int(dst[m[0]]) : int(dst[m[0]]) + len(m) * int(n)
                    ].view(len(m), int(n))
                    if to_stage:
                        torch.index_select(rows, 0, idx, out=stage)
                    else:
                        rows.index_copy_(0, idx, stage)
                    slow[m] = False
        for j in np.nonzero(slow)[0]:
            a, b = (
                (base + int(dst[j]), int(ptr[j]))
                if to_stage
                else (int(ptr[j]), base + int(dst[j]))
            )
            ctypes.memmove(a, b, int(size[j]))

    def _post_wait(self, op: str, descs: Dict[int, tuple]) -> Dict[int, str]:
        state = self._post_wait_once(op, descs)
        broken = [s for s, v in state.items() if v == "ERR"]
        replaced = [s for s, v in state.items() if v == "TIMEOUT" and self._replaced(s)]
        if broken or replaced:
            again = {s: descs[s] for s in broken if self._reconnect(s)}
            for s in replaced:
                self._reconnect(s, "a transfer timeout to a replaced process")
            if again:
                self._count(
                    **{
                        "retried_reads" if op == "READ" else "retried_writes": len(
                            again
                        )
                    }
                )
                state.update(self._post_wait_once(op, again))
            self._log_reconnects()
        return state

    def _replaced(self, s: int) -> bool:
        if not self.cfg.registry_dir:
            return False
        try:
            with open(
                os.path.join(self.cfg.registry_dir, f"{self.service_names[s]}.json")
            ) as f:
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
            if self.remotes[s] is None:
                state[s] = "ERR"
                continue
            with conn.cv:
                if conn.reconnecting:
                    state[s] = "ERR"
                    continue
                if epoch is not None and conn.epoch is not None and epoch != conn.epoch:
                    state[s] = "ERR"
                    continue
                conn.inflight += 1
            try:
                if self._post_takes_shard_idx:
                    posted[s] = self.transport.post(
                        op, self.remotes[s], local, remote, shard_idx=s
                    )
                else:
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
        if posted and self._has_wait_many:
            batch_states = self.transport.wait_many(posted, deadline)
            for s in posted:
                st = batch_states.get(s, "ERR")
                state[s] = st
                self._leave(s, st == "DONE")
                if st != "DONE":
                    logger.error(
                        "HiCache NIXL DRAM L3: %s of %d object(s) on %s: %s%s",
                        op,
                        descs[s][2],
                        self.service_names[s],
                        st,
                        (
                            f" after {self.cfg.xfer_timeout_s:.0f} s; its slots stay reserved or pinned until the "
                            "lease ends, as data may still be moving"
                            if st == "TIMEOUT"
                            else ""
                        ),
                    )
        else:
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
                conn.backoff = RECONNECT_MIN_S
            if conn.reconnecting and conn.inflight == 0:
                conn.cv.notify_all()

    def _reconnect(self, s: int, why: str = "a transfer error") -> bool:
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
                drained = conn.cv.wait_for(
                    lambda: conn.inflight == 0, timeout=RECONNECT_DRAIN_S
                )
        if skip:
            self._count(reconnect_skipped=1)
            return False
        t0, err, pid = time.monotonic(), None, None
        try:
            if not drained:
                raise NixlDramError(
                    f"{conn.inflight} transfer(s) still in flight on the old agent"
                )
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
                ", same process: its data is kept"
                if pid == old_pid
                else ", a new process: its data is gone",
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
        allow_mp = getattr(self.rpc, "allow_msgpack", False)
        hello_codecs = ["msgpack", "json"] if allow_mp else ["json"]
        call_many = self.rpc.call_many
        try:
            replies, errors = call_many(
                {
                    s: (
                        {
                            "op": "hello",
                            "proto": PROTO,
                            "client": self.name,
                            "codecs": hello_codecs,
                        },
                        None,
                    )
                },
                force_json=True,
            )
        except TypeError:
            replies, errors = call_many(
                {
                    s: (
                        {
                            "op": "hello",
                            "proto": PROTO,
                            "client": self.name,
                            "codecs": hello_codecs,
                        },
                        None,
                    )
                }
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
            except Exception as e:
                logger.warning(
                    "HiCache NIXL DRAM L3: remove of %s's agent: %r",
                    self.service_names[s],
                    e,
                )
            self.remotes[s] = None
        self.remotes[s] = self.transport.add_remote(hello, payload)
        if hasattr(self.rpc, "set_codec") and hasattr(self, "_service_compact_keys"):
            self._apply_hello_caps(s, hello)
        conn = self._conn[s]
        if conn.epoch is not None and conn.epoch != hello.get("epoch"):
            conn.past_epochs.add(conn.epoch)
        conn.epoch = hello.get("epoch")
        new_pool_bytes = int(hello.get("pool_bytes", self._service_pool_bytes[s]))
        updated_counts = None
        with self._lock:
            if new_pool_bytes != self._service_pool_bytes[s]:
                self._service_pool_bytes[s] = new_pool_bytes
                self.pool_bytes = sum(self._service_pool_bytes)
                new_lut, updated_counts = _build_weighted_route_lut(
                    self._service_pool_bytes
                )
                self._route_lut = new_lut
                pool_snapshot = list(self._service_pool_bytes)
        if updated_counts is not None:
            logger.info(
                "HiCache NIXL DRAM L3: weighted route table updated after reconnect to %s (table=%d): %s",
                self.service_names[s],
                len(self._route_lut),
                ", ".join(
                    f"{self.service_names[i]}={updated_counts[i]}/{len(self._route_lut)} "
                    f"({pool_snapshot[i] / (1 << 30):.1f} GiB)"
                    for i in range(len(self.services))
                ),
            )
        return hello.get("pid")

    def _drop_mapping(self, s: int):
        if not self.transport.mapped_pool or self.remotes[s] is None:
            return
        try:
            self.transport.remove_remote(self.remotes[s])
        except Exception as e:
            logger.warning(
                "HiCache NIXL DRAM L3: drop of %s's mapping: %r",
                self.service_names[s],
                e,
            )
        self.remotes[s] = None
        self._conn[s].suspect = True
        self._count(dropped_mappings=1)
        logger.warning(
            "HiCache NIXL DRAM L3: dropped the mapping of %s's pool (its control plane does not answer); its "
            "objects are misses until it is re-added",
            self.service_names[s],
        )

    def _drop_idle_mapping(self, s: int):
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
        descs = {}
        for s, items in plans.items():
            if items:
                local, remote = self._descs(items, ptr_parts, size_parts)
                descs[s] = (local, remote, len(items), (epochs or {}).get(s))
        return self._post_wait(op, descs)

    # -- lookup-lease cache (thread-local, bounded, proactively released)
    def _lease_batches(self) -> List[dict]:
        batches = getattr(self._lease_tls, "batches", None)
        if batches is None:
            batches = self._lease_tls.batches = []
        return batches

    def _release_tokens_batch(self, token_pairs: Sequence[Tuple[int, str]]):
        if not token_pairs:
            return
        # Group by shard (each shard takes one release per token; if multiple tokens on same shard, send sequentially)
        pending = list(token_pairs)
        while pending:
            reqs = {}
            rest = []
            for s, tok in pending:
                if s not in reqs:
                    reqs[s] = ({"op": "release", "token": tok}, None)
                else:
                    rest.append((s, tok))
            _, errors = self._call(reqs)
            if errors:
                self._rpc_failed("release", errors)
            self._count(lookup_lease_released=len(reqs))
            pending = rest

    def release_lookup_leases(self):
        """Proactively release any unconsumed thread-local pinned lookup leases (zero pin leaks)."""
        batches = self._lease_batches()
        if not batches:
            return
        now = time.monotonic()
        to_release: List[Tuple[int, str]] = []
        for b in batches:
            if b["deadline"] > now:
                for s, tok in b["tokens"].items():
                    to_release.append((s, tok))
        batches.clear()
        self._release_tokens_batch(to_release)

    def _store_lookup_lease(self, batch: dict):
        batches = self._lease_batches()
        now = time.monotonic()
        # Prune expired batches first
        live = [b for b in batches if b["deadline"] > now]
        overflow: List[Tuple[int, str]] = []
        while len(live) >= _MAX_PENDING_LEASE_BATCHES:
            old = live.pop(0)
            for s, tok in old["tokens"].items():
                overflow.append((s, tok))
        live.append(batch)
        batches[:] = live
        if overflow:
            self._release_tokens_batch(overflow)

    def _consume_lookup_leases(self, keys: Sequence[str]):
        """Check thread-local lookup leases for ``keys``. Returns:
        - cached: {key_index: (shard, addr, size, crc, epoch)} for valid leased hits
        - consumed_tokens: list of (shard, token) to release once READ finishes
        Any batch matched by >=1 key is popped completely so unused keys in that batch are released promptly."""
        batches = self._lease_batches()
        if not batches:
            return {}, []
        now = time.monotonic()
        cached: Dict[int, Tuple[int, int, int, Optional[int], Any]] = {}
        matched_batch_ids = set()
        remaining = []
        for idx, b in enumerate(batches):
            if b["deadline"] <= now:
                continue
            b_keys = b["keys"]
            hit_any = False
            for i, k in enumerate(keys):
                if i in cached:
                    continue
                rec = b_keys.get(k)
                if rec is not None:
                    s, addr, size, crc = rec
                    ep = b["epochs"].get(s)
                    # Only reuse if the shard's pool epoch still matches
                    if (
                        ep is None
                        or self._conn[s].epoch is None
                        or ep == self._conn[s].epoch
                    ):
                        cached[i] = (s, addr, size, crc, ep)
                        hit_any = True
            if hit_any:
                matched_batch_ids.add(idx)
            else:
                remaining.append(b)
        consumed_tokens: List[Tuple[int, str]] = []
        for idx in matched_batch_ids:
            for s, tok in batches[idx]["tokens"].items():
                consumed_tokens.append((s, tok))
        batches[:] = remaining
        return cached, consumed_tokens

    # -- the store interface MooncakeStore uses
    def set_page_units(self, units: Dict[int, int]):
        self.page_units.update(units)

    def register_buffer(self, ptr: int, size: int) -> int:
        ptr, size = int(ptr), int(size)
        if self._staging is not None:
            view = (ctypes.c_uint8 * size).from_address(ptr)
            import torch

            self._host_views.append(
                (ptr, size, torch.frombuffer(view, dtype=torch.uint8))
            )
            self._host_views.sort(key=lambda v: v[0])
            self._row_views.clear()
            logger.info(
                "HiCache NIXL DRAM L3: host buffer 0x%x (%.2f GiB) not registered (staging mode)",
                ptr,
                size / (1 << 30),
            )
            return 0
        if os.environ.get("SGLANG_HICACHE_NIXL_DRAM_SKIP_HOST_REGISTER") == "1":
            logger.info(
                "HiCache NIXL DRAM L3: host buffer 0x%x (%.2f GiB) NOT registered (SKIP_HOST_REGISTER)",
                ptr,
                size / (1 << 30),
            )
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

    def batch_is_exist(
        self,
        keys: List[str],
        *,
        for_write: bool = False,
        pin_for_read: Optional[bool] = None,
    ) -> List[int]:
        out = [0] * len(keys)
        if not keys:
            return out
        groups = self._route(keys)
        want_pin = (not for_write) and (
            self.cfg.reuse_lookup_lease if pin_for_read is None else bool(pin_for_read)
        )
        lease_s = min(self.cfg.lookup_lease_s, self.cfg.lease_s)
        tokens: Dict[int, str] = {}
        reqs: Dict[int, Tuple[dict, Optional[bytes]]] = {}
        for s, idx in groups.items():
            wkeys = self._wire_keys(s, [keys[i] for i in idx])
            if (
                want_pin
                and s < len(self._service_pin_on_lookup)
                and self._service_pin_on_lookup[s]
            ):
                tok = self._token()
                tokens[s] = tok
                reqs[s] = (
                    {
                        "op": "exists",
                        "keys": wkeys,
                        "pin": True,
                        "token": tok,
                        "lease_s": lease_s,
                    },
                    None,
                )
            else:
                req: Dict[str, Any] = {"op": "exists", "keys": wkeys}
                if for_write:
                    req["for_write"] = True
                reqs[s] = (req, None)
        replies, errors = self._call(reqs)
        if errors:
            self._rpc_failed("exists", errors)

        lease_keys: Dict[str, Tuple[int, int, int, Optional[int]]] = {}
        lease_tokens: Dict[int, str] = {}
        lease_epochs: Dict[int, Any] = {}
        for s, (reply, _) in replies.items():
            idx = groups[s]
            present_list = reply["present"]
            for i, present in zip(idx, present_list):
                out[i] = 1 if present else 0
            if s in tokens and "addrs" in reply:
                addrs = reply["addrs"]
                sizes = reply["sizes"]
                crcs = reply.get("crcs") or [None] * len(idx)
                pinned_any = False
                for i, a, sz, crc in zip(idx, addrs, sizes, crcs):
                    if a >= 0:
                        lease_keys[keys[i]] = (s, a, sz, crc)
                        pinned_any = True
                if pinned_any:
                    lease_tokens[s] = tokens[s]
                    lease_epochs[s] = reply.get("epoch")

        if lease_tokens:
            # Leave 0.5s safety margin before server-side expiry
            self._store_lookup_lease(
                {
                    "tokens": lease_tokens,
                    "epochs": lease_epochs,
                    "deadline": time.monotonic() + max(0.5, lease_s - 0.5),
                    "keys": lease_keys,
                }
            )
        self._count(exists_queries=len(keys))
        return out

    def _request_all(self, op: str, groups, keys, tokens, per_key=None, **fields):
        per_key = per_key or {}
        replies, errors = self._call(
            {
                s: (
                    {
                        "op": op,
                        "keys": self._wire_keys(s, [keys[i] for i in idx]),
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
        if self.cfg.verify:
            crcs = {
                i: _crc32(ptr_parts[i], size_parts[i])
                for items in plans.values()
                for i, _ in items
            }
        epochs = {s: reply.get("epoch") for s, (reply, _) in replies.items()}
        state = self._transfer("WRITE", plans, ptr_parts, size_parts, epochs)
        put, put_bytes = self._commit(plans, state, keys, tokens, totals, results, crcs)
        if busy:
            present = self.batch_is_exist(
                [keys[i] for i in busy], for_write=True, pin_for_read=False
            )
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
        commits = {
            s: (
                {
                    "op": "commit",
                    "token": tokens[s],
                    "keys": self._wire_keys(s, [keys[i] for i, _ in items]),
                    "ok": [state.get(s) == "DONE"] * len(items),
                    **(
                        {"crcs": [crcs[i] for i, _ in items]}
                        if crcs is not None
                        else {}
                    ),
                },
                None,
            )
            for s, items in plans.items()
            if items and state.get(s) != "TIMEOUT"
        }
        replies, errors = self._call(commits) if commits else ({}, {})
        if errors:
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

    def touch_prefix(self, prefix_keys: Sequence[str]) -> int:
        """Eviction-gated prefix-head refresh: sends ``touch_prefix`` ONLY to shards actively evicting."""
        if not prefix_keys or not self.cfg.touch_prefix:
            return 0
        evicting_any = any(
            self._service_touch_prefix[s] and self._shard_evicting[s]
            for s in range(len(self._shard_evicting))
        )
        if not evicting_any:
            self._count(touch_prefix_skipped_under_cap=len(prefix_keys))
            return 0
        groups = self._route(prefix_keys)
        reqs = {}
        sent_n = 0
        skipped_n = 0
        for s, idx in groups.items():
            if (
                s < len(self._shard_evicting)
                and self._service_touch_prefix[s]
                and self._shard_evicting[s]
            ):
                reqs[s] = (
                    {
                        "op": "touch_prefix",
                        "keys": self._wire_keys(s, [prefix_keys[i] for i in idx]),
                    },
                    None,
                )
                sent_n += len(idx)
            else:
                skipped_n += len(idx)
        if skipped_n:
            self._count(touch_prefix_skipped_under_cap=skipped_n)
        if not reqs:
            return 0
        replies, errors = self._call(reqs)
        if errors:
            self._rpc_failed("touch_prefix", errors)
        self._count(touch_prefix_sent=sent_n)
        return sum(int(r.get("touched", 0)) for r, _ in replies.values())

    def batch_get_into(
        self,
        keys: List[str],
        ptrs: List[Any],
        sizes: List[Any],
        *,
        prefix_keys: Optional[Sequence[str]] = None,
    ) -> List[int]:
        ptr_parts, size_parts = self._parts(ptrs, sizes)
        totals = [sum(s) for s in size_parts]
        results = [ERR_RPC] * len(keys)
        if not keys:
            return results

        # 1. Try to satisfy keys from thread-local lookup leases pinned during batch_is_exist
        cached_hits, consumed_lease_tokens = self._consume_lookup_leases(keys)
        if cached_hits:
            self._count(lookup_lease_hits=len(cached_hits))
        uncovered_indices = [i for i in range(len(keys)) if i not in cached_hits]
        if uncovered_indices:
            if consumed_lease_tokens:
                self._count(lookup_lease_misses=len(uncovered_indices))
        else:
            # Eliminated the entire lookup RPC round-trip!
            self._count(lookup_rpcs_saved=1)

        plans: Dict[int, list] = {}
        epochs: Dict[int, Any] = {}
        key_crcs: Dict[int, Optional[int]] = {}
        missing = 0
        mismatched = 0

        for i, (s, addr, size, crc, ep) in cached_hits.items():
            if ep is not None:
                epochs.setdefault(s, ep)
            key_crcs[i] = crc
            if size != totals[i]:
                results[i] = ERR_SIZE
                mismatched += 1
            else:
                plans.setdefault(s, []).append((i, addr))

        # 2. Fallback lookup RPC only for keys not covered by a valid lookup lease
        lookup_replies: Dict[int, Tuple[dict, Optional[bytes]]] = {}
        lookup_tokens: Dict[int, str] = {}
        if uncovered_indices:
            sub_keys = [keys[i] for i in uncovered_indices]
            sub_groups_rel = self._route(sub_keys)
            # Map back to original key indices
            sub_groups = {
                s: [uncovered_indices[j] for j in rel]
                for s, rel in sub_groups_rel.items()
            }
            lookup_tokens = {s: self._token() for s in sub_groups}
            lookup_replies = self._request_all(
                "lookup", sub_groups, keys, lookup_tokens, lease_s=self.cfg.lease_s
            )
            for s, (reply, _) in lookup_replies.items():
                epochs[s] = reply.get("epoch")
                crcs = reply.get("crcs") or [None] * len(sub_groups[s])
                for i, addr, size, crc in zip(
                    sub_groups[s], reply["addrs"], reply["sizes"], crcs
                ):
                    key_crcs[i] = crc
                    if addr < 0:
                        results[i] = ERR_MISSING
                        missing += 1
                    elif size != totals[i]:
                        results[i] = ERR_SIZE
                        mismatched += 1
                    else:
                        plans.setdefault(s, []).append((i, addr))

        if mismatched:
            logger.error(
                "HiCache NIXL DRAM L3: %d stored object(s) differ in size from the page they would fill; not read",
                mismatched,
            )

        # 3. Execute concurrent multi-stream NVLink / NIXL / SHM READ transfer
        state = self._transfer("READ", plans, ptr_parts, size_parts, epochs)

        got = got_bytes = 0
        for s, items in plans.items():
            for i, _ in items:
                if state.get(s) == "DONE":
                    results[i] = totals[i]
                    got += 1
                    got_bytes += totals[i]
                else:
                    results[i] = ERR_XFER

        # 4. Release all pinned tokens (both consumed lookup leases and fallback lookups)
        #    AND piggyback eviction-gated prefix-head refresh onto the exact same call_many batch!
        release_pairs: List[Tuple[int, str]] = []
        seen_tok = set()
        for s, tok in consumed_lease_tokens:
            if state.get(s) != "TIMEOUT" and (s, tok) not in seen_tok:
                seen_tok.add((s, tok))
                release_pairs.append((s, tok))
        for s, (reply, _) in lookup_replies.items():
            if (
                reply["addrs"]
                and max(reply["addrs"]) >= 0
                and state.get(s) != "TIMEOUT"
            ):
                tok = lookup_tokens[s]
                if (s, tok) not in seen_tok:
                    seen_tok.add((s, tok))
                    release_pairs.append((s, tok))

        touch_by_shard: Dict[int, List[Any]] = {}
        if prefix_keys and got > 0 and self.cfg.touch_prefix:
            evicting_any = any(
                self._service_touch_prefix[s] and self._shard_evicting[s]
                for s in range(len(self._shard_evicting))
            )
            if not evicting_any:
                self._count(touch_prefix_skipped_under_cap=len(prefix_keys))
            else:
                pgroups = self._route(prefix_keys)
                sent_n = skipped_n = 0
                for s, pidx in pgroups.items():
                    if (
                        s < len(self._shard_evicting)
                        and self._service_touch_prefix[s]
                        and self._shard_evicting[s]
                    ):
                        touch_by_shard[s] = self._wire_keys(
                            s, [prefix_keys[i] for i in pidx]
                        )
                        sent_n += len(pidx)
                    else:
                        skipped_n += len(pidx)
                if sent_n:
                    self._count(touch_prefix_sent=sent_n)
                if skipped_n:
                    self._count(touch_prefix_skipped_under_cap=skipped_n)

        # Combine first release per shard + standalone touch_prefix for non-releasing shards into ONE call_many!
        pending = list(release_pairs)
        first_round = True
        while pending or (first_round and touch_by_shard):
            reqs: Dict[int, Tuple[dict, Optional[bytes]]] = {}
            rest: List[Tuple[int, str]] = []
            for s, tok in pending:
                if s not in reqs:
                    req: Dict[str, Any] = {"op": "release", "token": tok}
                    if first_round and s in touch_by_shard:
                        req["touch_keys"] = touch_by_shard.pop(s)
                    reqs[s] = (req, None)
                else:
                    rest.append((s, tok))
            if first_round and touch_by_shard:
                for s, wkeys in list(touch_by_shard.items()):
                    reqs[s] = ({"op": "touch_prefix", "keys": wkeys}, None)
                touch_by_shard.clear()
            if reqs:
                _, errors = self._call(reqs)
                if errors:
                    self._rpc_failed("release", errors)
            pending = rest
            first_round = False

        if self.cfg.verify:
            got, got_bytes = self._verify_reads(
                plans,
                state,
                keys,
                ptr_parts,
                size_parts,
                totals,
                results,
                key_crcs,
                got,
                got_bytes,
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
        self,
        plans,
        state,
        keys,
        ptr_parts,
        size_parts,
        totals,
        results,
        key_crcs,
        got,
        got_bytes,
    ):
        ok = bad = unknown = 0
        first_bad = None
        for s, items in plans.items():
            if state.get(s) != "DONE":
                continue
            for i, _ in items:
                want = key_crcs.get(i)
                if want is None:
                    unknown += 1
                elif _crc32(ptr_parts[i], size_parts[i]) == want:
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

    def batch_put_from_multi_buffers(self, keys, ptrs, sizes) -> List[int]:
        return self.batch_put_from(keys, ptrs, sizes)

    def batch_get_into_multi_buffers(
        self, keys, ptrs, sizes, *, prefix_keys=None
    ) -> List[int]:
        return self.batch_get_into(keys, ptrs, sizes, prefix_keys=prefix_keys)

    def remove_all(self) -> int:
        self.release_lookup_leases()
        replies, errors = self.rpc.call_many(
            {s: ({"op": "clear"}, None) for s in range(len(self.services))}
        )
        if errors:
            self._rpc_failed("clear", errors)
        for s in range(len(self._shard_evicting)):
            self._shard_evicting[s] = False
        return sum(r["removed"] for r, _ in replies.values())

    def service_stats(self) -> Dict[str, dict]:
        replies, errors = self.rpc.call_many(
            {s: ({"op": "stats"}, None) for s in range(len(self.services))}
        )
        if errors:
            self._rpc_failed("stats", errors)
        return {self.service_names[s]: r for s, (r, _) in replies.items()}

    def close(self):
        try:
            self.release_lookup_leases()
        except Exception:
            pass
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
