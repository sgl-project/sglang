# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to SGLang project

"""Domain master for EGM store services: membership, prefix directory and placement.

One process per NVLink domain, metadata only. Stores keep owning slots, pins and
leases, and readers still ``acquire`` by key at the store, which returns the slot
offsets under a pin. A stale directory entry therefore costs a miss (the reader
recomputes), never a read of the wrong slot, so the directory carries no slot
offsets or allocation generations.

* Membership: a store registers with its slab epoch and reports at least once
  per heartbeat. A store silent for ``suspect_s`` is no longer offered for
  placement and is used for lookups only when no other holder exists; after
  ``offline_s`` it is dropped with every key it held. Registering with a new
  epoch (a restarted store) drops the old keys as well.
* Directory: stores report the keys they commit and evict, and send a full
  snapshot whenever they (re)register, so a restarted master is rebuilt by its
  stores within one heartbeat.
* Lookup: the longest prefix of the given page keys held by live stores, one
  holder per page, preferring the caller's node and NUMA.
* Placement: the live store with the most free bytes, excluding the stores the
  caller already tried. Free bytes come from the last report, minus what was
  placed since, so concurrent writers spread out between heartbeats.

Control is length-prefixed ``msgspec`` msgpack (default) or line-delimited JSON
over TCP with the job secret (auto-detected per connection on the same port).
Usage::

    python -m sglang.srt.mem_cache.storage.supernode.egm_store.master --tcp 0.0.0.0:29700 \\
        --secret-file /shared/job/egm.secret
"""

import argparse
import hashlib
import json
import os
import signal
import socket
import socketserver
import struct
import threading
import time
from collections import Counter

import msgspec

HEARTBEAT_S = 1.0
# Same two-stage liveness as the Mooncake master (10 s suspect, 30 s offline).
SUSPECT_S = 10.0
OFFLINE_S = 30.0

ACTIVE, SUSPECT = "active", "suspect"
_MSGPACK_MAGIC = b"MSGP"
_LEN_STRUCT = struct.Struct(">I")
MAX_PRE_AUTH_BYTES = 4096
MAX_FRAME_BYTES = 64 * 1024 * 1024
PRE_AUTH_TIMEOUT_S = 5.0
MAX_CONNECTIONS = 1024


def _reject_json_constant(value):
    raise ValueError(f"non-standard JSON constant {value!r} is not allowed")


def _loads_json(raw):
    return json.loads(raw, parse_constant=_reject_json_constant)


def _readline_bounded(stream, max_bytes):
    line = stream.readline(max_bytes + 1)
    if len(line) > max_bytes:
        raise ValueError(f"request line exceeds {max_bytes}-byte limit")
    return line


def _read_exact(stream, n):
    buf = stream.read(n)
    if not buf or len(buf) < n:
        return b""
    return buf


def _checked_nonneg_int(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
    return value


def _checked_positive_int(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


def _compact_key(key):
    if isinstance(key, bytes):
        if len(key) != 16:
            raise ValueError(
                f"compact binary key must be exactly 16 bytes, got {len(key)}"
            )
        return key
    if not isinstance(key, str):
        raise ValueError(f"key must be str or 16-byte bytes, got {type(key).__name__}")
    return hashlib.blake2b(key.encode(), digest_size=16).digest()


def _validate_status(status):
    if status is None:
        return None
    if not isinstance(status, dict):
        raise ValueError("status must be a dict")
    if "free" not in status or "objects" not in status:
        raise ValueError("status must include 'free' and 'objects'")
    free = _checked_nonneg_int(status["free"], "status.free")
    objects = _checked_nonneg_int(status["objects"], "status.objects")
    evicted = (
        _checked_nonneg_int(status["evicted"], "status.evicted")
        if "evicted" in status
        else None
    )
    return free, objects, evicted


class StaleStore(Exception):
    """The store is unknown to the master or reports an old epoch; it must register again."""


class _Member:
    __slots__ = (
        "store_id",
        "address",
        "host",
        "numa",
        "cluster_uuid",
        "epoch",
        "capacity",
        "free",
        "objects",
        "evicted",
        "seen",
        "keys",
    )

    def __init__(
        self, store_id, address, host, numa, cluster_uuid, epoch, capacity, now
    ):
        self.store_id, self.address, self.host, self.numa = (
            store_id,
            address,
            host,
            numa,
        )
        self.cluster_uuid, self.epoch, self.capacity = cluster_uuid, epoch, capacity
        self.free, self.objects, self.evicted, self.seen = capacity, 0, 0, now
        self.keys = set()

    def describe(self, state):
        return dict(
            store_id=self.store_id,
            address=self.address,
            host=self.host,
            numa=self.numa,
            epoch=self.epoch,
            capacity=self.capacity,
            free=self.free,
            objects=self.objects,
            evicted=self.evicted,
            state=state,
        )


class Directory:
    """Thread-safe master state; the socket server is a thin shell around it."""

    def __init__(
        self,
        suspect_s=SUSPECT_S,
        offline_s=OFFLINE_S,
        clock=time.monotonic,
        compact_keys=True,
    ):
        self.suspect_s, self.offline_s, self.clock = suspect_s, offline_s, clock
        self.compact_keys = bool(compact_keys)
        self.lock = threading.Lock()
        self.members = {}  # store_id -> _Member
        self.holders = {}  # key -> [store_id], in report order
        self.cluster_uuid = None  # NVLink domain of the first store with one
        self.stats = Counter()

    def _norm_keys(self, keys):
        if isinstance(keys, (str, bytes)) or not isinstance(keys, (list, tuple)):
            raise ValueError("keys must be a list or tuple")
        if self.compact_keys:
            return [_compact_key(k) for k in keys]
        out = []
        for k in keys:
            if not isinstance(k, str):
                raise ValueError(f"key must be str, got {type(k).__name__}")
            out.append(k)
        return out

    # ---- membership ----

    def register(self, store_id, address, host, numa, cluster_uuid, epoch, capacity):
        for name, val in (("store_id", store_id), ("address", address), ("host", host)):
            if not isinstance(val, str) or not val:
                raise ValueError(f"{name} must be a non-empty string")
        if isinstance(numa, bool) or not isinstance(numa, int):
            raise ValueError(f"numa must be an int, got {numa!r}")
        capacity = _checked_nonneg_int(capacity, "capacity")
        with self.lock:
            if cluster_uuid and self.cluster_uuid and cluster_uuid != self.cluster_uuid:
                self.stats["register_rejected_domain"] += 1
                raise ValueError(
                    f"store {store_id} is in NVLink domain {cluster_uuid}, this master serves "
                    f"{self.cluster_uuid}: its slab cannot be imported by the other stores' clients"
                )
            self.cluster_uuid = self.cluster_uuid or cluster_uuid
            old = self.members.get(store_id)
            if old is not None:
                self._purge(old)
                self.stats["reregistered" if old.epoch == epoch else "restarted"] += 1
            self.members[store_id] = _Member(
                store_id=store_id,
                address=address,
                host=host,
                numa=numa,
                cluster_uuid=cluster_uuid,
                epoch=epoch,
                capacity=capacity,
                now=self.clock(),
            )
            self.stats["registered"] += 1

    def report(self, store_id, epoch, add=(), delete=(), snapshot=None, status=None):
        """Apply one batch of store events; ``snapshot`` replaces every key the store held."""
        norm_snapshot = self._norm_keys(snapshot) if snapshot is not None else None
        norm_add = self._norm_keys(add)
        norm_delete = self._norm_keys(delete)
        parsed_status = _validate_status(status)
        with self.lock:
            member = self.members.get(store_id)
            if member is None or member.epoch != epoch:
                self.stats["report_stale"] += 1
                raise StaleStore(f"store {store_id} epoch {epoch} is not registered")
            member.seen = self.clock()
            if norm_snapshot is not None:
                self._purge(member)
                self._add_normalized(member, norm_snapshot)
                self.stats["snapshots"] += 1
            self._add_normalized(member, norm_add)
            self._delete_normalized(member, norm_delete)
            if parsed_status is not None:
                free, objects, evicted = parsed_status
                member.free, member.objects = free, objects
                if evicted is not None:
                    member.evicted = evicted
            self.stats["reports"] += 1
            self.stats["report_keys"] += len(norm_add) + len(norm_delete)

    def _add_normalized(self, member, keys):
        for key in keys:
            if key not in member.keys:
                member.keys.add(key)
                self.holders.setdefault(key, []).append(member.store_id)

    def _delete_normalized(self, member, keys):
        for key in keys:
            if key in member.keys:
                member.keys.discard(key)
                self._unhold(key, member.store_id)

    def _unhold(self, key, store_id):
        holders = self.holders.get(key)
        if holders is None:
            return
        holders.remove(store_id)
        if not holders:
            del self.holders[key]

    def _purge(self, member):
        for key in member.keys:
            self._unhold(key, member.store_id)
        member.keys = set()

    def _state(self, member, now):
        age = now - member.seen
        return ACTIVE if age < self.suspect_s else SUSPECT

    def sweep(self):
        """Drop stores silent past ``offline_s``, with every key they held."""
        now = self.clock()
        with self.lock:
            gone = [m for m in self.members.values() if now - m.seen >= self.offline_s]
            for member in gone:
                self._purge(member)
                del self.members[member.store_id]
            self.stats["offline"] += len(gone)
        return [m.store_id for m in gone]

    def describe(self):
        now = self.clock()
        with self.lock:
            return [
                m.describe(self._state(m, now))
                for m in self.members.values()
                if now - m.seen < self.offline_s
            ]

    # ---- lookup / placement ----

    def lookup(self, keys, host=None, numa=None, prefix=True):
        """One holder per key (None for a miss); with ``prefix`` stop at the first miss.

        Returns (store_ids, pages): ``pages[i]`` indexes ``store_ids`` or is -1.
        """
        norm_keys = self._norm_keys(keys)
        now = self.clock()
        with self.lock:
            rank = {}
            for member in self.members.values():
                age = now - member.seen
                if age >= self.offline_s:
                    continue
                # Lower is better: live before suspect, then same NUMA, then same node.
                rank[member.store_id] = (
                    age >= self.suspect_s,
                    not (member.host == host and member.numa == numa),
                    member.host != host,
                )
            store_ids, index, pages = [], {}, []
            for key in norm_keys:
                live = [s for s in self.holders.get(key, ()) if s in rank]
                if not live:
                    if prefix:
                        break
                    pages.append(-1)
                    continue
                best = min(live, key=rank.__getitem__)
                if best not in index:
                    index[best] = len(store_ids)
                    store_ids.append(best)
                pages.append(index[best])
            self.stats["lookups"] += 1
            self.stats["lookup_keys"] += len(norm_keys)
            self.stats["lookup_hits"] += sum(p >= 0 for p in pages)
        return store_ids, pages

    def place(self, nbytes, exclude=(), host=None, numa=None):
        """The live store with the most free bytes that fits ``nbytes``, or None."""
        nbytes = _checked_positive_int(nbytes, "nbytes")
        now = self.clock()
        with self.lock:
            candidates = [
                m
                for m in self.members.values()
                if m.store_id not in exclude
                and now - m.seen < self.suspect_s
                and m.free >= nbytes
            ]
            if not candidates:
                self.stats["place_none"] += 1
                return None
            # Most free first; ties go to the caller's node, so a near store wins when equal.
            best = max(
                candidates, key=lambda m: (m.free, m.host == host, m.numa == numa)
            )
            best.free -= nbytes
            self.stats["placed"] += 1
            return best.store_id

    def snapshot_stats(self):
        with self.lock:
            return dict(
                stores=len(self.members),
                keys=len(self.holders),
                replicas=sum(len(m.keys) for m in self.members.values()),
                cluster_uuid=self.cluster_uuid,
                **self.stats,
            )


class _Handler(socketserver.StreamRequestHandler):
    def setup(self):
        super().setup()
        self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.connection.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
        with self.server.connections_lock:
            self.server.connections.add(self.connection)

    def finish(self):
        with self.server.connections_lock:
            self.server.connections.discard(self.connection)
        super().finish()

    def handle(self):
        directory, secret = self.server.directory, self.server.secret
        authenticated = secret is None
        self.connection.settimeout(
            self.server.idle_timeout_s if authenticated else self.server.auth_timeout_s
        )
        try:
            first = self.rfile.read(1)
        except socket.timeout:
            return
        if not first:
            return
        msgpack = False
        first_line = None
        first_limit = (
            self.server.max_frame_bytes
            if authenticated
            else self.server.max_pre_auth_bytes
        )
        try:
            if first == _MSGPACK_MAGIC[:1]:
                rest = _read_exact(self.rfile, len(_MSGPACK_MAGIC) - 1)
                if first + rest == _MSGPACK_MAGIC:
                    msgpack = True
                else:
                    rem = max(first_limit - len(first) - len(rest), 0)
                    first_line = first + rest + _readline_bounded(self.rfile, rem)
            else:
                rem = max(first_limit - len(first), 0)
                first_line = first + _readline_bounded(self.rfile, rem)
        except socket.timeout:
            return
        except ValueError as error:
            response = dict(ok=False, error=f"{type(error).__name__}: {error}")
            self.wfile.write(json.dumps(response).encode() + b"\n")
            self.wfile.flush()
            return

        while True:
            limit = (
                self.server.max_frame_bytes
                if authenticated
                else self.server.max_pre_auth_bytes
            )
            fatal_framing = False
            try:
                if msgpack:
                    hdr = _read_exact(self.rfile, _LEN_STRUCT.size)
                    if not hdr:
                        return
                    frame_len = _LEN_STRUCT.unpack(hdr)[0]
                    if frame_len == 0 or frame_len > limit:
                        fatal_framing = True
                        raise ValueError(
                            f"msgpack frame length {frame_len} exceeds {limit}-byte limit"
                        )
                    payload = _read_exact(self.rfile, frame_len)
                    if not payload:
                        return
                    req = msgspec.msgpack.decode(payload)
                else:
                    if first_line is not None:
                        line, first_line = first_line, None
                    else:
                        try:
                            line = _readline_bounded(self.rfile, limit)
                        except ValueError:
                            fatal_framing = True
                            raise
                    if not line:
                        return
                    try:
                        req = _loads_json(line)
                    except ValueError:
                        fatal_framing = True
                        raise
                if not isinstance(req, dict):
                    raise ValueError("request must be a mapping")
                op = req.pop("op", None)
                if op == "hello":
                    if not authenticated and req.get("secret") != secret:
                        with directory.lock:
                            directory.stats["auth_rejected"] += 1
                        raise PermissionError("bad or missing secret")
                    authenticated = True
                    self.connection.settimeout(self.server.idle_timeout_s)
                    value = dict(pid=os.getpid(), host=socket.gethostname())
                elif not authenticated:
                    raise PermissionError("hello with the job secret first")
                else:
                    value = self._dispatch(directory, op, req)
                response = dict(ok=True, value=value)
            except socket.timeout:
                return
            except StaleStore as error:
                response = dict(ok=False, stale=True, error=str(error))
            except Exception as error:  # noqa: BLE001 - reported to the client
                response = dict(ok=False, error=f"{type(error).__name__}: {error}")
            if msgpack:
                out = msgspec.msgpack.encode(response)
                self.wfile.write(_LEN_STRUCT.pack(len(out)) + out)
            else:
                self.wfile.write(json.dumps(response).encode() + b"\n")
            self.wfile.flush()
            if not authenticated or fatal_framing:
                return

    @staticmethod
    def _dispatch(directory, op, req):
        if op == "register":
            directory.register(**req)
            return True
        if op == "report":
            directory.report(**req)
            return True
        if op == "lookup":
            store_ids, pages = directory.lookup(
                req["keys"],
                host=req.get("host"),
                numa=req.get("numa"),
                prefix=req.get("prefix", True),
            )
            return dict(stores=store_ids, pages=pages)
        if op == "place":
            return directory.place(
                nbytes=req["nbytes"],
                exclude=set(req.get("exclude", ())),
                host=req.get("host"),
                numa=req.get("numa"),
            )
        if op == "members":
            return directory.describe()
        if op == "stats":
            return directory.snapshot_stats()
        raise ValueError(f"unknown op {op!r}")


class _TcpServer(socketserver.ThreadingMixIn, socketserver.TCPServer):
    daemon_threads = True
    allow_reuse_address = True
    auth_timeout_s = PRE_AUTH_TIMEOUT_S
    idle_timeout_s = None
    max_pre_auth_bytes = MAX_PRE_AUTH_BYTES
    max_frame_bytes = MAX_FRAME_BYTES

    def __init__(self, *args, max_connections=MAX_CONNECTIONS, **kwargs):
        self.connections = set()
        self.connections_lock = threading.Lock()
        self._conn_slots = threading.BoundedSemaphore(max_connections)
        self._stop_event = threading.Event()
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

    def stop(self):
        """Stop serving and drop every client connection, as a process exit would."""
        self._stop_event.set()
        self.shutdown()
        with self.connections_lock:
            for connection in list(self.connections):
                try:
                    connection.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
        self.server_close()


class _ConnLocal(threading.local):
    sock = None
    stream = None


class MasterClient:
    """One persistent connection per thread; raises ConnectionError when the master is unreachable."""

    def __init__(self, address, secret=None, timeout=5.0, protocol="msgpack"):
        if not address.startswith("tcp://"):
            raise ValueError(f"master address must be tcp://host:port, got {address!r}")
        if protocol not in ("json", "msgpack"):
            raise ValueError(f"unsupported master protocol {protocol!r}")
        host, port = address[len("tcp://") :].rsplit(":", 1)
        self.address = address
        self._target = (host, int(port))
        self.secret = secret
        self.timeout = timeout
        self.protocol = protocol
        self._local = _ConnLocal()
        self._conn_lock = threading.Lock()
        self._conns: list[tuple[socket.socket, object]] = []
        self._closed = False

    def _stream(self):
        if self._closed:
            raise ConnectionError(f"EGM master client {self.address} is closed")
        stream = self._local.stream
        if stream is None:
            sock = socket.create_connection(self._target, timeout=self.timeout)
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            stream = sock.makefile("rwb")
            try:
                if self.protocol == "msgpack":
                    stream.write(_MSGPACK_MAGIC)
                reply = self._call(stream, dict(op="hello", secret=self.secret))
                if not reply["ok"]:
                    raise PermissionError(reply["error"])
            except Exception:
                try:
                    stream.close()
                except OSError:
                    pass
                try:
                    sock.close()
                except OSError:
                    pass
                raise
            with self._conn_lock:
                if self._closed:
                    try:
                        stream.close()
                    except OSError:
                        pass
                    try:
                        sock.close()
                    except OSError:
                        pass
                    raise ConnectionError(f"EGM master client {self.address} is closed")
                self._conns.append((sock, stream))
            self._local.sock, self._local.stream = sock, stream
        return stream

    def _drop_local_conn(self):
        sock = self._local.sock
        stream = self._local.stream
        self._local.sock = None
        self._local.stream = None
        if sock is not None or stream is not None:
            with self._conn_lock:
                self._conns = [pair for pair in self._conns if pair[0] is not sock]
        for handle in (stream, sock):
            if handle is not None:
                try:
                    handle.close()
                except OSError:
                    pass

    def _call(self, stream, request):
        if self.protocol == "msgpack":
            payload = msgspec.msgpack.encode(request)
            stream.write(_LEN_STRUCT.pack(len(payload)) + payload)
            stream.flush()
            hdr = _read_exact(stream, _LEN_STRUCT.size)
            if not hdr:
                raise ConnectionError("EGM master closed the connection")
            body = _read_exact(stream, _LEN_STRUCT.unpack(hdr)[0])
            if not body:
                raise ConnectionError("EGM master closed the connection")
            return msgspec.msgpack.decode(body)
        stream.write(json.dumps(request).encode() + b"\n")
        stream.flush()
        line = stream.readline()
        if not line:
            raise ConnectionError("EGM master closed the connection")
        return _loads_json(line)

    def rpc(self, op, **args):
        # Every op is safe to replay (key sets, re-register plus snapshot, a placement estimate),
        # so a cached connection that died with a restarted master is retried once on a fresh one.
        for retry in (False, True):
            reused = self._local.stream is not None
            try:
                reply = self._call(self._stream(), dict(op=op, **args))
                break
            except PermissionError:
                raise  # A wrong secret is not an outage; it subclasses OSError.
            except (OSError, ValueError) as error:
                self._drop_local_conn()
                if retry or not reused or self._closed:
                    raise ConnectionError(
                        f"EGM master {self.address} unreachable: {error}"
                    ) from error
        if not reply["ok"]:
            raise (StaleStore if reply.get("stale") else RuntimeError)(reply["error"])
        return reply["value"]

    def close(self):
        with self._conn_lock:
            self._closed = True
            conns, self._conns = self._conns, []
        self._local.sock = None
        self._local.stream = None
        for sock, stream in conns:
            for handle in (stream, sock):
                try:
                    handle.close()
                except OSError:
                    pass


def serve(bind, secret, suspect_s=SUSPECT_S, offline_s=OFFLINE_S, compact_keys=True):
    """Start a master in background threads; returns (server, directory). Used by main() and tests."""
    if not isinstance(secret, str) or not secret.strip():
        raise ValueError("secret must be a non-empty string")
    host, port = bind.rsplit(":", 1)
    server = _TcpServer((host, int(port)), _Handler)
    directory = Directory(
        suspect_s=suspect_s, offline_s=offline_s, compact_keys=compact_keys
    )
    server.directory, server.secret = directory, secret
    stop_event = server._stop_event

    def sweeper():
        interval = min(1.0, suspect_s / 4)
        while not stop_event.wait(interval):
            directory.sweep()

    threading.Thread(target=sweeper, daemon=True, name="egm-master-sweep").start()
    threading.Thread(
        target=server.serve_forever, daemon=True, name="egm-master"
    ).start()
    return server, directory


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--tcp", required=True, help="HOST:PORT to serve on")
    p.add_argument(
        "--secret-file", required=True, help="job secret every client must present"
    )
    p.add_argument("--suspect-s", type=float, default=SUSPECT_S)
    p.add_argument("--offline-s", type=float, default=OFFLINE_S)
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
    p.add_argument(
        "--compact-keys",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="hash directory keys to 16-byte digests to cut master RAM and lookup cost (default: enabled)",
    )
    args = p.parse_args()
    with open(args.secret_file) as f:
        secret = f.read().strip()
    if not secret:
        p.error("--secret-file must contain a non-empty secret")
    server, directory = serve(
        bind=args.tcp,
        secret=secret,
        suspect_s=args.suspect_s,
        offline_s=args.offline_s,
        compact_keys=args.compact_keys,
    )

    def stop(*_):
        if args.stats_out:
            with open(args.stats_out, "w") as out:
                json.dump(dict(time=time.time(), **directory.snapshot_stats()), out)
        os._exit(0)

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    if args.ready:
        with open(args.ready, "w") as out:
            json.dump(
                dict(tcp=args.tcp, pid=os.getpid(), host=socket.gethostname()), out
            )
    while True:
        time.sleep(args.stats_interval or 3600)
        if args.stats_interval and args.stats_out:
            with open(args.stats_out + ".jsonl", "a") as out:
                out.write(
                    json.dumps(dict(time=time.time(), **directory.snapshot_stats()))
                    + "\n"
                )


if __name__ == "__main__":
    main()
