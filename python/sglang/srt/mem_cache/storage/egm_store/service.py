# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to SGLang project

"""Standalone EGM store service: one process owns one NUMA's EGM slab; Engines are clients.

The service never touches KV payloads. It allocates slots, publishes objects and
pins them for readers; clients import the slab once over CUDA Fabric (one
writable ``kv_peer_read`` lease per client) and copy directly between their own
device pool and the slab (reads and writes). Clients may run on other nodes of
the same NVLink domain.

* Writes: ``alloc`` reserves one slot per new key (existing or in-flight keys are
  reported so the writer skips them, which is the cross-Engine dedup), the client
  copies, then ``commit`` publishes. ``abort`` frees the slots.
* Reads: ``acquire`` pins every key of a load until ``release`` or the lease
  deadline; a missing key fails the whole acquire before any copy starts, so the
  caller can recompute. The client checks the deadline after its copy lands.
* Eviction: LRU over committed, unpinned objects of the requested slot size, only
  when the slab has no free slot. Pins and in-flight writes are never evicted.
  With ``--lru-order batch`` (default) every call touches its keys tail first, so a
  prefix's head ends newest and eviction takes the tails of shared prefixes first;
  ``prefix`` touches them in key order, which ages the head first. ``touch`` only
  refreshes held keys in the same order, without pinning them.
* Directory (optional): with ``--master`` the service registers with the domain
  master (``master.py``) and reports the keys it commits and evicts, so Engines
  find pages with one master lookup instead of asking every store.
* Liveness: leases and reservations carry deadlines, so a dead or stuck client
  (local or on another node) never holds a pin or a slot past its TTL. A
  reservation that expires, or whose client disconnects, is quarantined
  indefinitely by default (fail-closed) so a late copy from a slow writer cannot
  land in a reused slot; setting ``--quarantine-ms`` explicitly opts into timed
  cooldown reuse.

Control is line-delimited JSON over a Unix socket and/or TCP (one persistent
connection per client thread). TCP clients must present the job secret in
``hello``. Usage::

    python -m sglang.srt.mem_cache.storage.egm_store.service \\
        --numa 0 --capacity-gib 64 --listen /tmp/egm-numa0.sock \\
        --tcp 0.0.0.0:29600 --secret-file /shared/job/egm.secret \\
        [--master tcp://10.0.0.1:29700 --advertise 10.0.0.2]
"""

import argparse
import base64
import json
import logging
import math
import os
import signal
import socket
import socketserver
import subprocess
import threading
import time
import uuid
from collections import Counter, OrderedDict

logger = logging.getLogger(__name__)

# kv_peer_read needs 128-byte aligned offsets and strides; a slot is a page object.
ALIGN = 128
EXISTS, FULL = -1, -2
LEASE_TTL_MS = 10_000
WRITE_TTL_MS = 30_000
MAX_TTL_MS = 86_400_000
# None = fail-closed indefinite quarantine (un-drained slots are never reused within a slab epoch).
QUARANTINE_MS = None
MAX_PRE_AUTH_BYTES = 4096
MAX_JSON_LINE_BYTES = 16 * 1024 * 1024
PRE_AUTH_TIMEOUT_S = 5.0
MAX_CONNECTIONS = 1024
MAX_PENDING_CHANGES = 1_000_000


def _reject_json_constant(value):
    raise ValueError(f"non-standard JSON constant {value!r} is not allowed")


def _loads_json(raw):
    return json.loads(raw, parse_constant=_reject_json_constant)


def _readline_bounded(stream, max_bytes):
    line = stream.readline(max_bytes + 1)
    if len(line) > max_bytes:
        raise ValueError(f"request line exceeds {max_bytes}-byte limit")
    return line


def _checked_positive_int(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


def _validate_keys(keys):
    if isinstance(keys, (str, bytes)) or not isinstance(keys, (list, tuple)):
        raise ValueError("keys must be a list or tuple of strings")
    for key in keys:
        if not isinstance(key, str):
            raise ValueError(f"key must be a str, got {type(key).__name__}")
        try:
            key.encode("utf-8")
        except UnicodeEncodeError as error:
            raise ValueError(f"key is not valid UTF-8: {error}") from error
    return keys


def _parse_ttl(ttl_ms, default_s):
    if ttl_ms is None:
        return default_s, int(round(default_s * 1e3))
    if (
        isinstance(ttl_ms, bool)
        or not isinstance(ttl_ms, (int, float))
        or not math.isfinite(ttl_ms)
        or ttl_ms <= 0
        or ttl_ms > MAX_TTL_MS
    ):
        raise ValueError(f"ttl_ms must be finite in (0, {MAX_TTL_MS}], got {ttl_ms!r}")
    return ttl_ms / 1e3, int(ttl_ms)


def _parse_quarantine_s(quarantine_ms):
    if quarantine_ms is None:
        return None
    if (
        isinstance(quarantine_ms, bool)
        or not isinstance(quarantine_ms, (int, float))
        or not math.isfinite(quarantine_ms)
        or quarantine_ms < 0
    ):
        raise ValueError(
            f"quarantine_ms must be None or a finite non-negative number, got {quarantine_ms!r}"
        )
    return quarantine_ms / 1e3


def _default_device_for_numa(numa: int) -> int:
    # First GPU on host NUMA `numa`, with the historical even/odd fallback.
    fallback = 2 * numa
    try:
        from cuda.bindings import driver as drv

        err = drv.cuInit(0)
        if isinstance(err, tuple):
            err = err[0]
        if err != drv.CUresult.CUDA_SUCCESS:
            return fallback
        err, count = drv.cuDeviceGetCount()
        if err != drv.CUresult.CUDA_SUCCESS:
            return fallback
        for device in range(int(count)):
            err, handle = drv.cuDeviceGet(device)
            if err != drv.CUresult.CUDA_SUCCESS:
                continue
            err, host_numa = drv.cuDeviceGetAttribute(
                drv.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID, handle
            )
            if err == drv.CUresult.CUDA_SUCCESS and int(host_numa) == numa:
                return device
    except Exception:
        logger.debug("EGM NUMA device query failed", exc_info=True)
    return fallback


def cluster_uuid():
    """NVLink domain id of this node (one per NVL72), or None when unavailable."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "-q"], capture_output=True, text=True, timeout=60
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    for line in out.splitlines():
        if "ClusterUUID" in line:
            value = line.split(":", 1)[1].strip()
            return value if value and value != "N/A" else None
    return None


class SlotStore:
    def __init__(
        self,
        region,
        capacity,
        lease_ttl_ms=LEASE_TTL_MS,
        write_ttl_ms=WRITE_TTL_MS,
        quarantine_ms=QUARANTINE_MS,
        clock=time.monotonic,
        lru_order="batch",
        max_changes=MAX_PENDING_CHANGES,
    ):
        if lru_order not in ("batch", "prefix"):
            raise ValueError(f"lru_order must be batch or prefix, got {lru_order!r}")
        self.region = region
        self.tail_first = lru_order == "batch"
        self.capacity = _checked_positive_int(capacity, "capacity")
        self.lease_ttl, _ = _parse_ttl(lease_ttl_ms, LEASE_TTL_MS / 1e3)
        self.write_ttl, _ = _parse_ttl(write_ttl_ms, WRITE_TTL_MS / 1e3)
        self.quarantine_s = _parse_quarantine_s(quarantine_ms)
        self.max_changes = _checked_positive_int(max_changes, "max_changes")
        self.clock = clock
        self.lock = threading.Lock()
        self.cursor = 0
        self.free = {}  # slot size -> [offset]
        self.objects = OrderedDict()  # key -> (offset, size); oldest first
        self.pins = Counter()  # key -> active reader leases
        self.leases = {}  # token -> (keys, deadline)
        # token -> ([(key, offset, size)], deadline, keys already held, in key order)
        self.writes = {}
        self.reserved = set()  # keys being written
        self.quarantine = []  # (reusable_at, size, offset)
        self.stats = Counter()
        # key -> held now; the latest change per key, kept only while a master is attached.
        self._changes = None
        self._changes_overflow = False

    # ---- allocation ----

    def _touch_order(self, keys):
        return reversed(keys) if self.tail_first else keys

    def _changed(self, key, held):
        if self._changes is not None:
            if key not in self._changes and len(self._changes) >= self.max_changes:
                self._changes = None
                self._changes_overflow = True
                return
            self._changes[key] = held

    def _take(self, size, evict, protected=()):
        slots = self.free.get(size)
        if slots:
            return slots.pop()
        if self.capacity - self.cursor >= size:
            offset, self.cursor = self.cursor, self.cursor + size
            return offset
        if not evict:
            return None
        for key, (offset, osize) in self.objects.items():
            if osize == size and not self.pins[key] and key not in protected:
                del self.objects[key]
                self.pins.pop(key, None)
                self._changed(key, False)
                self.stats["evicted"] += 1
                return offset
        return None

    def alloc(self, keys, size, ttl_ms=None, evict=True):
        """``evict=False`` reports FULL instead of evicting, so the writer can place the page elsewhere."""
        keys = _validate_keys(keys)
        raw_size = _checked_positive_int(size, "size")
        aligned = (raw_size + ALIGN - 1) // ALIGN * ALIGN
        if aligned > self.capacity:
            raise ValueError(
                f"aligned slot size {aligned} exceeds capacity {self.capacity}"
            )
        ttl, ttl_ms_int = _parse_ttl(ttl_ms, self.write_ttl)
        token, offsets, entries = uuid.uuid4().hex, [], []
        with self.lock:
            # Touch held keys before taking slots and protect them from eviction in this call.
            held = [key for key in keys if key in self.objects]
            protected = set(held)
            for key in self._touch_order(held):
                self.objects.move_to_end(key)
            for key in keys:
                if key in self.objects or key in self.reserved:
                    self.stats["put_dedup"] += 1
                    offsets.append(EXISTS)
                    continue
                offset = self._take(aligned, evict, protected=protected)
                if offset is None:
                    self.stats["put_full"] += 1
                    offsets.append(FULL)
                    continue
                self.reserved.add(key)
                entries.append((key, offset, aligned))
                offsets.append(offset)
            self.stats["put_new"] += len(entries)
            if entries:
                self.writes[token] = (entries, self.clock() + ttl, held)
        return token, offsets, ttl_ms_int

    def _abort_locked(self, token, now, quarantine=False):
        entry = self.writes.pop(token, None)
        if entry is None:
            return False
        entries, deadline, _ = entry
        if deadline <= now:
            quarantine = True
            self.stats["write_expired"] += 1
        reusable_at = math.inf if self.quarantine_s is None else now + self.quarantine_s
        for key, offset, size in entries:
            self.reserved.discard(key)
            if quarantine:
                self.quarantine.append((reusable_at, size, offset))
                self.stats["quarantined"] += 1
            else:
                self.free.setdefault(size, []).append(offset)
                self.stats["aborted"] += 1
        return True

    def commit(self, token):
        with self.lock:
            now = self.clock()
            entry = self.writes.get(token)
            if entry is None:
                self.stats["commit_expired"] += 1
                raise KeyError("reservation expired or unknown")
            entries, deadline, held = entry
            if deadline <= now:
                self._abort_locked(token, now, quarantine=True)
                self.stats["commit_expired"] += 1
                raise KeyError("reservation expired or unknown")
            del self.writes[token]
            for key, offset, size in self._touch_order(entries):
                self.reserved.discard(key)
                self.objects[key] = (offset, size)
                self._changed(key, True)
                self.stats["committed"] += 1
            # The new tail landed after the alloc touched the held head; touch the head
            # again so it stays newest. Prefix order keeps the old behaviour (tail newest).
            if self.tail_first:
                for key in reversed(held):
                    if key in self.objects:
                        self.objects.move_to_end(key)

    def abort(self, token, quarantine=False):
        """quarantine=True when the client may still have a copy in flight (expiry, lost connection)."""
        with self.lock:
            return self._abort_locked(token, self.clock(), quarantine=quarantine)

    def abort_many(self, tokens, quarantine=False):
        with self.lock:
            now = self.clock()
            aborted = 0
            for token in tokens:
                if self._abort_locked(token, now, quarantine=quarantine):
                    aborted += 1
            return aborted

    def live_writes(self, tokens):
        with self.lock:
            return {token for token in tokens if token in self.writes}

    # ---- reads ----

    def exists(self, keys):
        keys = _validate_keys(keys)
        with self.lock:
            self.stats["exists"] += len(keys)
            return [key in self.objects for key in keys]

    def touch(self, keys):
        """Refresh the held keys' LRU positions without pinning them; returns how many were held."""
        keys = _validate_keys(keys)
        with self.lock:
            held = [key for key in keys if key in self.objects]
            for key in self._touch_order(held):
                self.objects.move_to_end(key)
            self.stats["touched"] += len(held)
            return len(held)

    def acquire(self, keys, ttl_ms=None):
        keys = _validate_keys(keys)
        ttl, ttl_ms_int = _parse_ttl(ttl_ms, self.lease_ttl)
        with self.lock:
            missing = sum(key not in self.objects for key in keys)
            if missing:
                self.stats["acquire_missing"] += 1
                return None
            token = uuid.uuid4().hex
            unique = list(dict.fromkeys(keys))
            for key in self._touch_order(unique):
                self.pins[key] += 1
                self.objects.move_to_end(key)
            self.leases[token] = (unique, self.clock() + ttl)
            self.stats["acquired_keys"] += len(unique)
            return token, [self.objects[key][0] for key in keys], ttl_ms_int

    def renew(self, token, ttl_ms=None):
        """The lease's new length in ms, or None when it has already lapsed or been released."""
        ttl, ttl_ms_int = _parse_ttl(ttl_ms, self.lease_ttl)
        with self.lock:
            now = self.clock()
            entry = self.leases.get(token)
            if entry is None:
                return None
            keys, deadline = entry
            if deadline <= now:
                del self.leases[token]
                self._unpin(keys)
                self.stats["lease_expired"] += 1
                return None
            self.leases[token] = (keys, now + ttl)
            return ttl_ms_int

    def _unpin(self, keys):
        for key in keys:
            self.pins[key] -= 1
            if self.pins[key] <= 0:
                del self.pins[key]

    def release(self, token):
        with self.lock:
            keys, _ = self.leases.pop(token, ((), None))
            self._unpin(keys)

    def reap(self):
        """Expire leases and reservations past their deadline; return quarantined slots that cooled down."""
        with self.lock:
            now = self.clock()
            for token in [
                t for t, (_, deadline) in self.leases.items() if deadline <= now
            ]:
                keys, _ = self.leases.pop(token)
                self._unpin(keys)
                self.stats["lease_expired"] += 1
            for token in [
                t for t, (_, deadline, _) in self.writes.items() if deadline <= now
            ]:
                self._abort_locked(token, now, quarantine=True)
            cooled = [q for q in self.quarantine if q[0] <= now]
            self.quarantine = [q for q in self.quarantine if q[0] > now]
            for _, size, offset in cooled:
                self.free.setdefault(size, []).append(offset)
            self.stats["unquarantined"] += len(cooled)

    def drop(self, keys):
        """Evict now (fault injection: object disappears between lookup and load)."""
        keys = _validate_keys(keys)
        dropped = 0
        with self.lock:
            for key in keys:
                if key in self.objects and not self.pins[key]:
                    offset, size = self.objects.pop(key)
                    self.free.setdefault(size, []).append(offset)
                    self._changed(key, False)
                    dropped += 1
            self.stats["dropped"] += dropped
        return dropped

    def track_changes(self):
        """Start a change log and return every key held now (the snapshot for a master)."""
        with self.lock:
            self._changes = {}
            self._changes_overflow = False
            return list(self.objects)

    def stop_tracking_changes(self):
        """Disable incremental change tracking (e.g. while disconnected from a master)."""
        with self.lock:
            self._changes = None
            self._changes_overflow = False

    def take_changes(self):
        """(added, removed) since the last call or snapshot."""
        with self.lock:
            if self._changes_overflow:
                self._changes_overflow = False
                raise RuntimeError("change log overflowed; full snapshot required")
            changes, self._changes = self._changes or {}, {}
        added = [key for key, held in changes.items() if held]
        return added, [key for key, held in changes.items() if not held]

    def status(self):
        """Bytes allocatable without evicting (quarantined slots excluded), for master placement."""
        with self.lock:
            free = self.capacity - self.cursor
            free += sum(size * len(slots) for size, slots in self.free.items())
            return dict(
                free=free,
                objects=len(self.objects),
                evicted=self.stats["evicted"],
            )

    def snapshot(self):
        with self.lock:
            used = sum(size for _, size in self.objects.values())
            return dict(
                objects=len(self.objects),
                used_bytes=used,
                capacity_bytes=self.capacity,
                bump_bytes=self.cursor,
                pinned_keys=len(self.pins),
                leases=len(self.leases),
                writes=len(self.writes),
                quarantine=len(self.quarantine),
                **self.stats,
            )


class _Handler(socketserver.StreamRequestHandler):
    def setup(self):
        super().setup()
        if self.connection.family != socket.AF_UNIX:
            self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            self.connection.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)

    def handle(self):
        store, writes, leases = self.server.store, set(), set()
        # Unix-socket peers are already restricted by the socket file mode; TCP peers must prove the secret.
        authenticated = (
            self.server.secret is None or self.connection.family == socket.AF_UNIX
        )
        self.connection.settimeout(
            self.server.idle_timeout_s if authenticated else self.server.auth_timeout_s
        )
        try:
            while True:
                limit = (
                    self.server.max_line_bytes
                    if authenticated
                    else self.server.max_pre_auth_bytes
                )
                try:
                    line = _readline_bounded(self.rfile, limit)
                except socket.timeout:
                    return
                except ValueError as error:
                    response = dict(ok=False, error=f"{type(error).__name__}: {error}")
                    self.wfile.write(json.dumps(response).encode() + b"\n")
                    self.wfile.flush()
                    return
                if not line:
                    return
                try:
                    req = _loads_json(line)
                    if not isinstance(req, dict):
                        raise ValueError("request must be a JSON object")
                    op = req.get("op")
                    if op == "hello":
                        if (
                            not authenticated
                            and req.get("secret") != self.server.secret
                        ):
                            store.stats["auth_rejected"] += 1
                            raise PermissionError("bad or missing secret")
                        authenticated = True
                        self.connection.settimeout(self.server.idle_timeout_s)
                        value = dict(
                            store_id=self.server.store_id,
                            descriptor=self.server.descriptor,
                            capacity=store.capacity,
                            numa=self.server.numa,
                            pid=os.getpid(),
                            host=socket.gethostname(),
                            cluster_uuid=self.server.cluster_uuid,
                            lease_ttl_ms=int(store.lease_ttl * 1e3),
                        )
                    elif not authenticated:
                        raise PermissionError("hello with the job secret first")
                    elif op == "lease":
                        value = self.server.exports.lease(
                            writable=bool(req.get("writable"))
                        )
                        leases.add(value["lease_id"])
                    elif op == "unlease":
                        leases.discard(req["lease_id"])
                        self.server.exports.unlease(req["lease_id"])
                        value = True
                    elif op == "exists":
                        value = store.exists(req["keys"])
                    elif op == "touch":
                        value = store.touch(req["keys"])
                    elif op == "acquire":
                        got = store.acquire(req["keys"], req.get("ttl_ms"))
                        value = (
                            None
                            if got is None
                            else dict(token=got[0], offsets=got[1], ttl_ms=got[2])
                        )
                    elif op == "renew":
                        value = store.renew(req["token"], req.get("ttl_ms"))
                    elif op == "release":
                        store.release(req["token"])
                        value = True
                    elif op == "alloc":
                        token, offsets, ttl_ms = store.alloc(
                            req["keys"],
                            req["size"],
                            req.get("ttl_ms"),
                            evict=req.get("evict", True),
                        )
                        if any(offset >= 0 for offset in offsets):
                            if len(writes) >= 64:
                                writes = store.live_writes(writes)
                            writes.add(token)
                        value = dict(
                            token=token,
                            offsets=offsets,
                            ttl_ms=ttl_ms,
                            evicted=store.stats["evicted"],
                        )
                    elif op == "commit":
                        writes.discard(req["token"])
                        store.commit(req["token"])
                        value = True
                    elif op == "abort":
                        writes.discard(req["token"])
                        store.abort(
                            req["token"], quarantine=bool(req.get("quarantine"))
                        )
                        value = True
                    elif op == "drop":
                        value = store.drop(req["keys"])
                    elif op == "stats":
                        value = dict(
                            store.snapshot(), leases=self.server.exports.outstanding()
                        )
                    else:
                        raise ValueError(f"unknown op {op!r}")
                    response = dict(ok=True, value=value)
                except Exception as error:  # noqa: BLE001 - reported to the client
                    response = dict(ok=False, error=f"{type(error).__name__}: {error}")
                self.wfile.write(json.dumps(response).encode() + b"\n")
                self.wfile.flush()
                if not authenticated:
                    return
        finally:
            # Pins stay until their deadline: a peer that lost its connection may still be copying out.
            # Reservations are quarantined for the same reason; a late write must not hit a reused slot.
            if writes:
                orphans = store.abort_many(writes, quarantine=True)
                if orphans:
                    store.stats["orphan_writes"] += orphans
            # The slab outlives every lease (it is freed only with the process), so a lease
            # whose client vanished is released here without waiting for an unmap ACK.
            for lease_id in leases:
                self.server.exports.unlease(lease_id)


class _SlabExports:
    """kv_peer_read leases on the slab, one per importing client, all under the slab epoch."""

    def __init__(self, slab, exporter, epoch):
        self.slab, self.exporter, self.epoch = slab, exporter, epoch
        self._lock = threading.Lock()
        self._open = set()  # lease ids handed out and not yet released

    def lease(self, writable):
        with self._lock:
            desc = self.exporter.export(
                self.slab.handle,
                self.slab.size,
                region_id=self.epoch,
                writable=writable,
            )
            self._open.add(desc.lease_id)
        return dict(
            lease_id=desc.lease_id,
            epoch=self.epoch,
            descriptor=base64.b64encode(desc.to_bytes()).decode(),
        )

    def unlease(self, lease_id):
        # Idempotent: the client's `unlease` and its connection closing both land here.
        with self._lock:
            if lease_id in self._open:
                self._open.discard(lease_id)
                self.exporter.release_export(lease_id)

    def outstanding(self):
        with self._lock:
            return len(self._open)


class _BoundedServerMixin:
    daemon_threads = True
    auth_timeout_s = PRE_AUTH_TIMEOUT_S
    idle_timeout_s = None
    max_pre_auth_bytes = MAX_PRE_AUTH_BYTES
    max_line_bytes = MAX_JSON_LINE_BYTES
    max_connections = MAX_CONNECTIONS

    def __init__(self, *args, max_connections=MAX_CONNECTIONS, **kwargs):
        self._conn_slots = threading.BoundedSemaphore(max_connections)
        super().__init__(*args, **kwargs)

    def process_request(self, request, client_address):
        if not self._conn_slots.acquire(blocking=False):
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except Exception:
            self._conn_slots.release()
            raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._conn_slots.release()


class _UnixServer(
    _BoundedServerMixin, socketserver.ThreadingMixIn, socketserver.UnixStreamServer
):
    pass


class _TcpServer(
    _BoundedServerMixin, socketserver.ThreadingMixIn, socketserver.TCPServer
):
    allow_reuse_address = True


def parse_address(address):
    """'tcp://host:port' -> ('tcp', (host, port)); 'unix:/path' or '/path' -> ('unix', path)."""
    if address.startswith("tcp://"):
        host, port = address[len("tcp://") :].rsplit(":", 1)
        return "tcp", (host, int(port))
    return "unix", address[len("unix:") :] if address.startswith("unix:") else address


class StoreClient:
    """Engine-side client: one persistent control connection per thread, one imported slab per process.

    The slab is imported through ``reader`` (a ``kv_peer_read.KvPeerReader`` on ``device``),
    writable unless ``writable=False``; :meth:`close` unmaps it once no copy uses it.
    """

    def __init__(
        self,
        address,
        device,
        secret=None,
        local_cluster_uuid=None,
        reader=None,
        writable=True,
        rpc_timeout: float | None = 5.0,
    ):
        self.rpc_timeout = rpc_timeout
        self.address, self.device, self.secret = address, device, secret
        self.reader, self.region, self.lease_id = reader, None, None
        self.evicting = False
        self._kind, self._target = parse_address(address)
        self._local = threading.local()
        self._conn_lock = threading.Lock()
        self._conns: list[tuple[socket.socket, object]] = []
        self._closed = False
        self.descriptor = None
        hello = self.rpc("hello")
        self.descriptor, self.capacity, self.numa = (
            hello["descriptor"],
            hello["capacity"],
            hello["numa"],
        )
        self.host, self.cluster_uuid = hello["host"], hello["cluster_uuid"]
        self.store_id, self.epoch = hello["store_id"], self.descriptor["epoch"]
        if (
            local_cluster_uuid
            and self.cluster_uuid
            and local_cluster_uuid != self.cluster_uuid
        ):
            raise ValueError(
                f"EGM store {address} on {self.host} is in NVLink domain {self.cluster_uuid}, this "
                f"Engine in {local_cluster_uuid}: a Fabric slab cannot be imported across domains"
            )
        from sglang.srt.mem_cache.storage.supernode.kv_peer_read import (
            PeerRegionDescriptor,
        )

        lease = self.rpc("lease", writable=writable)
        desc = PeerRegionDescriptor.from_bytes(base64.b64decode(lease["descriptor"]))
        if lease["epoch"] != self.epoch:
            raise ConnectionError("EGM store service restarted with a new slab")
        self.lease_id = lease["lease_id"]
        try:
            self.region = reader.import_region(desc, writable=writable)
        except Exception as error:
            self._unlease_quietly()
            raise RuntimeError(
                f"importing the EGM slab of {address} ({self.host}) failed; both ends must share "
                f"an NVLink domain and an IMEX channel: {error}"
            ) from error
        self.slab_bytes = self.region.size

    def close(self):
        """Unmap the slab and close every open control connection."""
        try:
            if self.region is not None:
                region, self.region = self.region, None
                self.reader.unmap(region)
                self._unlease_quietly()
        finally:
            with self._conn_lock:
                self._closed = True
                conns, self._conns = self._conns, []
            self._local.stream = None
            self._local.sock = None
            for sock, stream in conns:
                for handle in (stream, sock):
                    try:
                        handle.close()
                    except OSError:
                        pass

    def _unlease_quietly(self):
        try:
            self.rpc("unlease", lease_id=self.lease_id)
        except (ConnectionError, RuntimeError, PermissionError):
            pass  # The service drops a lease when its connection closes anyway.

    def _connect(self):
        if self._kind == "tcp":
            sock = socket.create_connection(
                self._target,
                timeout=30 if self.rpc_timeout is None else self.rpc_timeout,
            )
            sock.settimeout(self.rpc_timeout)
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
        else:
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            sock.settimeout(self.rpc_timeout)
            sock.connect(self._target)
        return sock

    def _stream(self):
        if self._closed:
            raise ConnectionError(f"EGM store client {self.address} is closed")
        stream = getattr(self._local, "stream", None)
        if stream is None:
            sock = self._connect()
            stream = sock.makefile("rwb")
            try:
                hello = self._call(
                    stream,
                    "hello",
                    {"secret": self.secret} if self.secret is not None else {},
                )
                if not hello["ok"]:
                    raise PermissionError(hello["error"])
                # A restarted service owns a new slab; offsets from it must never index the old import.
                if (
                    self.descriptor is not None
                    and hello["value"]["descriptor"]["epoch"]
                    != self.descriptor["epoch"]
                ):
                    raise ConnectionError("EGM store service restarted with a new slab")
            except Exception:
                for handle in (stream, sock):
                    try:
                        handle.close()
                    except OSError:
                        pass
                raise
            with self._conn_lock:
                if self._closed:
                    for handle in (stream, sock):
                        try:
                            handle.close()
                        except OSError:
                            pass
                    raise ConnectionError(f"EGM store client {self.address} is closed")
                self._conns.append((sock, stream))
            self._local.sock, self._local.stream = sock, stream
            self._local.hello = hello["value"]
        return stream

    @staticmethod
    def _call(stream, op, args):
        stream.write(json.dumps(dict(op=op, **args)).encode() + b"\n")
        stream.flush()
        line = stream.readline()
        if not line:
            raise ConnectionError("EGM store service closed the connection")
        return _loads_json(line)

    def rpc(self, op, **args):
        try:
            stream = self._stream()
            if op == "hello":
                return self._local.hello
            result = self._call(stream, op, args)
        except PermissionError:
            raise
        except (OSError, ValueError) as error:
            # Reconnect (and re-check the slab epoch) next time. TimeoutError
            # is an OSError, so a store stuck mid-reply also lands here.
            sock = getattr(self._local, "sock", None)
            stream = getattr(self._local, "stream", None)
            self._local.stream = None
            self._local.sock = None
            if sock is not None or stream is not None:
                with self._conn_lock:
                    self._conns = [pair for pair in self._conns if pair[0] is not sock]
                for handle in (stream, sock):
                    if handle is not None:
                        try:
                            handle.close()
                        except OSError:
                            pass
            raise ConnectionError(
                f"EGM store service {self.address} unreachable: {error}"
            ) from error
        if not result["ok"]:
            raise RuntimeError(result["error"])
        return result["value"]

    def exists_many(self, keys):
        return self.rpc("exists", keys=list(keys))

    def touch(self, keys):
        """Refresh where the store's LRU holds these keys; returns how many it held."""
        return self.rpc("touch", keys=list(keys))

    def acquire(self, keys, ttl_ms=None):
        """(token, offsets, deadline) with every key pinned, or None when any key is missing.

        ``deadline`` is on this host's monotonic clock, taken before the request is sent,
        so it never outlasts the server-side lease.
        """
        sent = time.monotonic()
        got = self.rpc(
            "acquire", keys=list(keys), **({} if ttl_ms is None else {"ttl_ms": ttl_ms})
        )
        return (
            None
            if got is None
            else (got["token"], got["offsets"], sent + got["ttl_ms"] / 1e3)
        )

    def renew(self, token, ttl_ms=None):
        """The lease's new deadline on this host's monotonic clock, or None when it already lapsed."""
        sent = time.monotonic()
        got = self.rpc(
            "renew", token=token, **({} if ttl_ms is None else {"ttl_ms": ttl_ms})
        )
        return None if got is None else sent + got / 1e3

    def release(self, token):
        self.rpc("release", token=token)

    def alloc(self, keys, size, ttl_ms=None, evict=True):
        """(token, offsets, deadline); commit after ``deadline`` is rejected by the service."""
        sent = time.monotonic()
        got = self.rpc(
            "alloc",
            keys=list(keys),
            size=size,
            evict=evict,
            **({} if ttl_ms is None else {"ttl_ms": ttl_ms}),
        )
        if got.get("evicted"):
            self.evicting = True
        return got["token"], got["offsets"], sent + got["ttl_ms"] / 1e3

    def commit(self, token):
        self.rpc("commit", token=token)

    def abort(self, token, quarantine=False):
        """``quarantine=True`` when a copy into the reserved slots may still land."""
        self.rpc("abort", token=token, quarantine=quarantine)

    def drop(self, keys):
        return self.rpc("drop", keys=list(keys))

    def stats(self):
        return self.rpc("stats")


class _Reporter:
    """Keeps this store registered with the domain master and streams its key changes.

    Any failure (master restart, network, unknown epoch) re-registers with a full
    snapshot, so a dropped batch of changes never leaves the master out of date.
    """

    def __init__(self, store, master, identity, heartbeat_s, flush_s=0.02):
        self.store, self.master, self.identity = store, master, identity
        self.heartbeat_s, self.flush_s = heartbeat_s, flush_s
        self._stopping = threading.Event()

    def stop(self):
        self._stopping.set()

    def run(self):
        from .master import StaleStore

        registered, last = False, 0.0
        while not self._stopping.is_set():
            try:
                if not registered:
                    self._register()
                    registered, last = True, time.monotonic()
                elif self._flush(force=time.monotonic() - last >= self.heartbeat_s):
                    last = time.monotonic()
            except (
                StaleStore,
                ConnectionError,
                RuntimeError,
                PermissionError,
            ) as error:
                if registered:
                    logger.warning(
                        "EGM master report failed, re-registering: %s", error
                    )
                registered = False
                self.store.stop_tracking_changes()
                self.store.stats["master_errors"] += 1
                time.sleep(self.heartbeat_s)
            time.sleep(self.flush_s)

    def _register(self):
        self.master.rpc("register", **self.identity)
        keys = self.store.track_changes()
        self.master.rpc(
            "report",
            store_id=self.identity["store_id"],
            epoch=self.identity["epoch"],
            snapshot=keys,
            status=self.store.status(),
        )
        self.store.stats["master_registered"] += 1

    def _flush(self, force):
        added, removed = self.store.take_changes()
        if not (added or removed or force):
            return False
        self.master.rpc(
            "report",
            store_id=self.identity["store_id"],
            epoch=self.identity["epoch"],
            add=added,
            delete=removed,
            status=self.store.status(),
        )
        return True


def _store_identity(args, numa, epoch, capacity, domain):
    host = socket.gethostname()
    if args.tcp:
        advertise = args.advertise or socket.gethostbyname(host)
        address = f"tcp://{advertise}:{args.tcp.rsplit(':', 1)[1]}"
        store_id = address
    else:
        # Reachable from this node only.
        address, store_id = args.listen, f"unix:{args.listen}@{host}"
    return dict(
        store_id=store_id,
        address=address,
        host=host,
        numa=numa,
        cluster_uuid=domain,
        epoch=epoch,
        capacity=capacity,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--numa", type=int, required=True)
    p.add_argument(
        "--device",
        type=int,
        help="CUDA device that owns the slab; defaults to the NUMA's first GPU",
    )
    p.add_argument("--capacity-gib", type=float, required=True)
    p.add_argument("--listen", help="Unix socket path")
    p.add_argument(
        "--tcp", help="HOST:PORT to also serve on TCP (clients on other nodes)"
    )
    p.add_argument(
        "--secret-file", help="job secret TCP clients must present; required with --tcp"
    )
    p.add_argument("--master", help="tcp://HOST:PORT of the domain master (master.py)")
    p.add_argument(
        "--advertise",
        help="host or IP other nodes use to reach --tcp; defaults to this host's address",
    )
    p.add_argument("--heartbeat-s", type=float, default=1.0)
    p.add_argument("--lease-ttl-ms", type=int, default=LEASE_TTL_MS)
    p.add_argument("--write-ttl-ms", type=int, default=WRITE_TTL_MS)
    p.add_argument(
        "--quarantine-ms",
        type=int,
        default=QUARANTINE_MS,
        help="Optional finite cooldown (ms) before reusing quarantined slots; omit for fail-closed indefinite quarantine",
    )
    p.add_argument(
        "--lru-order",
        choices=["batch", "prefix"],
        default="batch",
        help="order a call touches its keys in: batch = tail first (prefix head newest)",
    )
    p.add_argument("--ready", help="write a JSON file once listening")
    p.add_argument(
        "--stats-out", help="write final stats JSON here on SIGTERM / SIGINT"
    )
    p.add_argument(
        "--stats-interval",
        type=float,
        default=0,
        help="also append stats lines every N s",
    )
    args = p.parse_args()
    if not args.listen and not args.tcp:
        p.error("need --listen and/or --tcp")
    if (args.tcp or args.master) and not args.secret_file:
        p.error("--tcp and --master need --secret-file")
    import torch

    from sglang.srt.mem_cache.storage.supernode.kv_peer_read import KvPeerExporter
    from sglang.srt.utils.cuda_vmm_utils import create_host_numa_allocation

    device = (
        args.device if args.device is not None else _default_device_for_numa(args.numa)
    )
    capacity = int(args.capacity_gib * (1 << 30)) // ALIGN * ALIGN
    torch.cuda.set_device(device)
    torch.cuda.init()  # a current context for the driver calls below
    # Unmapped here: the service never touches the bytes, it only exports the handle.
    slab = create_host_numa_allocation(capacity, args.numa)
    epoch = uuid.uuid4().hex
    exports = _SlabExports(slab=slab, exporter=KvPeerExporter(device), epoch=epoch)
    store = SlotStore(
        slab,
        capacity,
        args.lease_ttl_ms,
        args.write_ttl_ms,
        args.quarantine_ms,
        lru_order=args.lru_order,
    )
    if args.secret_file:
        with open(args.secret_file) as f:
            secret = f.read().strip()
        if not secret:
            p.error("--secret-file must contain a non-empty secret")
    else:
        secret = None
    servers = []
    if args.listen:
        if os.path.exists(args.listen):
            raise FileExistsError(args.listen)
        servers.append(_UnixServer(args.listen, _Handler))
        os.chmod(args.listen, 0o600)
    if args.tcp:
        host, port = args.tcp.rsplit(":", 1)
        servers.append(_TcpServer((host, int(port)), _Handler))
    domain = cluster_uuid()
    # No FABRIC handle in hello: each client asks for its own lease (op "lease").
    descriptor = dict(epoch=epoch, logical_bytes=capacity, allocation_bytes=slab.size)
    identity = _store_identity(
        args,
        numa=args.numa,
        epoch=epoch,
        capacity=capacity,
        domain=domain,
    )
    for server in servers:
        server.store, server.descriptor, server.numa = store, descriptor, args.numa
        server.exports = exports
        server.secret, server.cluster_uuid = secret, domain
        server.store_id = identity["store_id"]
    if args.master:
        from .master import MasterClient

        reporter = _Reporter(
            store=store,
            master=MasterClient(args.master, secret=secret),
            identity=identity,
            heartbeat_s=args.heartbeat_s,
        )
        threading.Thread(target=reporter.run, daemon=True, name="egm-report").start()

    def stop(*_):
        if args.stats_out:
            with open(args.stats_out, "w") as out:
                json.dump(dict(time=time.time(), **store.snapshot()), out)
        if args.listen:
            os.unlink(args.listen)
        os._exit(
            0
        )  # The slab dies with the process; importers keep their own mapping alive.

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)

    def reaper():
        while True:
            time.sleep(0.2)
            store.reap()

    threading.Thread(target=reaper, daemon=True).start()
    if args.stats_interval and args.stats_out:

        def sample():
            while True:
                time.sleep(args.stats_interval)
                with open(args.stats_out + ".jsonl", "a") as out:
                    out.write(
                        json.dumps(dict(time=time.time(), **store.snapshot())) + "\n"
                    )

        threading.Thread(target=sample, daemon=True).start()
    for server in servers[1:]:
        threading.Thread(target=server.serve_forever, daemon=True).start()
    if args.ready:
        with open(args.ready, "w") as out:
            json.dump(
                dict(
                    store_id=identity["store_id"],
                    listen=args.listen,
                    tcp=args.tcp,
                    numa=args.numa,
                    device=device,
                    capacity=capacity,
                    pid=os.getpid(),
                    host=socket.gethostname(),
                    cluster_uuid=domain,
                ),
                out,
            )
    servers[0].serve_forever()


if __name__ == "__main__":
    main()
