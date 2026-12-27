"""
Copyright 2025 SGLang Team
Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""

"""
KV caching events
"""

import atexit
import enum
import hashlib
import ipaddress
import logging
import os
import queue
import shutil
import tempfile
import threading
import time
from abc import ABC, abstractmethod
from collections import OrderedDict, deque
from itertools import count
from queue import Queue
from typing import Any, Callable, Literal, Optional, Union, get_args

import msgspec
import zmq
from pydantic import BaseModel, model_validator

from sglang.srt.runtime_context import (
    describe_kv_events_publisher,
    get_exec,
    get_observability,
    get_parallel,
)
from sglang.srt.utils.network import (
    NetworkAddress,
    get_local_ip_auto,
    is_unreachable_host,
    is_zmq_endpoint_ipv6,
    parse_peer_host_port,
)

logger = logging.getLogger(__name__)


def select_kv_publisher_dp_rank(
    attn_dp_size: int, attn_dp_rank: int, dp_rank: Optional[int]
) -> int:
    """Index used to offset this scheduler's KV-event publisher port.

    Each independent KV cache must publish on its own port so a consumer can
    subscribe per replica. There are always ``dp_size`` such publishers; which
    rank distinguishes them depends on the parallelism mode:

    - DP-attention (``attn_dp_size > 1``): each attention-DP rank owns a KV
      cache shard, so distinguish by ``attn_dp_rank``.
    - Pure DP (``attn_dp_size == 1``): every worker has ``attn_dp_rank == 0``,
      so distinguish by ``dp_rank`` (the data-parallel replica index).

    Both span ``0..dp_size-1``, matching the ``dp_size`` advertised in
    ``/server_info`` and the per-rank ports the router subscribes to.
    """
    if attn_dp_size > 1:
        return attn_dp_rank
    return dp_rank or 0


def is_kv_publisher_rank(kv_events_config: Optional[str]) -> bool:
    """Whether this scheduler owns a KV-event publisher slot: one per
    independent KV cache (pp/attn-TP/attn-CP rank 0). Shared by
    `SchedulerKvEventsPublisher` and `SchedulerLoadPublisher`, which must
    gate identically or their /server_info-derived ports disagree.
    """
    parallel = get_parallel()
    return bool(
        kv_events_config
        and parallel.pp_rank == 0
        and parallel.attn_tp_rank == 0
        and parallel.attn_cp_rank == 0
    )


# Advertised as `load_topic` in /server_info; the load socket carries only
# load, so subscribers can subscribe-all.
LOAD_TOPIC = "load"

# Hosts a PUB socket binds rather than connects to. Matched on the parsed
# host, not a substring: "::" appears inside every IPv6 address, so a
# substring test would wrongly call a concrete remote host bindable.
_BIND_WILDCARD_HOSTS = frozenset({"*", "0.0.0.0", "::"})
# Same set in the bracketed form `parse_advertisable_tcp` emits on /server_info.
_ADVERTISED_WILDCARD_HOSTS = frozenset({"*", "0.0.0.0", "::", "[::]"})


_IPV4_WILDCARD_HOSTS = frozenset({"*", "0.0.0.0"})
_IPV6_WILDCARD_HOSTS = frozenset({"::", "[::]"})


def _system_ipv6_v6only() -> bool:
    try:
        with open("/proc/sys/net/ipv6/bindv6only", encoding="utf-8") as f:
            return f.read().strip() == "1"
    except OSError:
        return False


def _parse_host_ip(
    host: str,
) -> Optional[ipaddress.IPv4Address | ipaddress.IPv6Address]:
    raw = host[1:-1] if host.startswith("[") and host.endswith("]") else host
    raw = raw.split("%", 1)[0].strip()
    try:
        return ipaddress.ip_address(raw)
    except ValueError:
        return None


def _socket_accepts_host(
    bound_host: str,
    addr: NetworkAddress,
    *,
    allow_loopback: bool,
    ipv6_v6only: bool,
) -> bool:
    if bound_host in _IPV4_WILDCARD_HOSTS:
        return not addr.is_ipv6
    if bound_host in _IPV6_WILDCARD_HOSTS:
        return addr.is_ipv6 or not ipv6_v6only
    raw_bound = (
        bound_host[1:-1]
        if bound_host.startswith("[") and bound_host.endswith("]")
        else bound_host
    ).split("%", 1)[0]
    if not allow_loopback and is_unreachable_host(raw_bound):
        return False
    bound_ip = _parse_host_ip(raw_bound)
    addr_ip = _parse_host_ip(addr.host)
    if bound_ip is not None and addr_ip is not None:
        return bound_ip == addr_ip
    return raw_bound == addr.host


def _bound_socket_hosts(
    server_args: Any, descriptor: dict[str, Any]
) -> tuple[str, ...]:
    """Return the bind hosts of every locally bound ZMQ socket described by ``descriptor``."""
    from sglang.srt.arg_groups.model_override_base import resolving_view

    hosts = [descriptor["endpoint_host"]]
    resolved = resolving_view(server_args)
    raw = resolved.kv_events_config
    if raw:
        try:
            cfg = KVEventsConfig.from_cli(raw)
        except Exception:
            return tuple(hosts)
        if "replay_endpoint_port_base" in descriptor:
            replay = parse_advertisable_tcp(cfg.replay_endpoint)
            if replay is not None:
                hosts.append(replay[0])
        if "snapshot_endpoint_port_base" in descriptor:
            snapshot = parse_advertisable_tcp(cfg.snapshot_endpoint)
            if snapshot is not None:
                hosts.append(snapshot[0])
        if "load_endpoint_port_base" in descriptor:
            load_range, _ = resolve_load_pub_range(
                kv_endpoint=cfg.endpoint,
                replay_endpoint=cfg.replay_endpoint,
                snapshot_endpoint=cfg.snapshot_endpoint,
                dp_size=descriptor["dp_size"],
                load_publish_endpoint=resolved.load_publish_endpoint,
            )
            if load_range is not None:
                hosts.append(load_range[0])
    return tuple(hosts)


def resolve_kv_events_advertise_host(
    dist_init_addr: Optional[str] = None,
    *,
    endpoint_host: Optional[str] = None,
    bound_hosts: Optional[tuple[str, ...]] = None,
) -> Optional[str]:
    """Return this node's routable host for multi-node KV/load ZMQ endpoints.

    IPv6 literals are returned bracketed (e.g. ``[fd00::2]``) so subscribers
    can splice ``tcp://{host}:{port}`` without ambiguity. Returns ``None`` if
    no non-loopback address compatible with every locally bound socket family
    can be determined.
    """
    active_hosts = bound_hosts or ((endpoint_host,) if endpoint_host else ())
    ipv6_v6only = _system_ipv6_v6only()
    parsed_ips = [_parse_host_ip(h) for h in active_hosts]
    requires_ipv4 = any(
        h in _IPV4_WILDCARD_HOSTS
        or (ip is not None and ip.version == 4 and h not in _IPV4_WILDCARD_HOSTS)
        for h, ip in zip(active_hosts, parsed_ips)
    )
    requires_ipv6 = any(
        (h in _IPV6_WILDCARD_HOSTS and ipv6_v6only)
        or (ip is not None and ip.version == 6 and h not in _IPV6_WILDCARD_HOSTS)
        for h, ip in zip(active_hosts, parsed_ips)
    )
    if requires_ipv4 and requires_ipv6:
        logger.warning(
            "kv-events: bound sockets %r mix incompatible IPv4 and IPv6 "
            "endpoints; omitting shared advertise host",
            active_hosts,
        )
        return None
    prefer_ipv6 = (
        bool(active_hosts)
        and not requires_ipv4
        and (requires_ipv6 or all(h in _IPV6_WILDCARD_HOSTS for h in active_hosts))
    )
    allow_loopback = False
    if dist_init_addr:
        dist_host, _ = parse_peer_host_port(dist_init_addr)
        allow_loopback = bool(
            dist_host and is_unreachable_host(dist_host.split("%", 1)[0])
        )

    try:
        ip = get_local_ip_auto(
            fallback="127.0.0.1" if allow_loopback else None,
            peer_addr=dist_init_addr,
            prefer_ipv6=prefer_ipv6,
        )
    except (ValueError, ImportError) as e:
        logger.warning(
            "kv-events: failed to resolve local advertise host (%s); "
            "set SGLANG_HOST_IP or install optional netifaces for SGLANG_LOCAL_IP_NIC",
            e,
        )
        return None
    raw = ip.strip()
    if raw.startswith("[") and raw.endswith("]"):
        raw = raw[1:-1]
    raw = raw.split("%", 1)[0].strip()
    if not raw:
        return None
    addr = NetworkAddress(raw, 0)
    if not allow_loopback and is_unreachable_host(addr.host):
        return None
    if not all(
        _socket_accepts_host(
            h, addr, allow_loopback=allow_loopback, ipv6_v6only=ipv6_v6only
        )
        for h in active_hosts
    ):
        logger.warning(
            "kv-events: resolved host %r is incompatible with bound sockets "
            "%r; set SGLANG_HOST_IP or bind all ZMQ endpoints to a shared "
            "address family",
            addr.host,
            active_hosts,
        )
        return None
    return f"[{addr.host}]" if addr.is_ipv6 else addr.host


def gather_kv_events_dp_rank_hosts(server_args: Any) -> Optional[list[str]]:
    """Gather the reachable host for each publishing DP rank across nodes.

    Collective over ``pp_rank == 0``'s TP group when DP-attention spans
    multiple nodes (``nnodes >= 2`` and ``attn_dp_size >= 2``). Only
    group-uniform topology and joiner checks gate entry into the collective so
    per-node config mismatches or local IP-detection errors never strand peers.
    """
    parallel = get_parallel()
    if (
        parallel.pp_rank != 0
        or parallel.attn_dp_size < 2
        or parallel.nnodes < 2
        or get_exec().moe.is_ep_joiner
    ):
        return None

    kv_events_config = get_observability().kv_events_config
    descriptor = describe_kv_events_publisher(server_args) if kv_events_config else None
    wildcard_kv = (
        descriptor is not None
        and descriptor["endpoint_host"] in _ADVERTISED_WILDCARD_HOSTS
    )

    local_entry: Optional[tuple[int, Optional[str], int]] = None
    if wildcard_kv and is_kv_publisher_rank(kv_events_config):
        dp_rank = select_kv_publisher_dp_rank(
            parallel.attn_dp_size, parallel.attn_dp_rank, parallel.dp_rank
        )
        host = resolve_kv_events_advertise_host(
            parallel.dist_init_addr,
            bound_hosts=_bound_socket_hosts(server_args, descriptor),
        )
        local_entry = (dp_rank, host, parallel.node_rank)

    gathered = parallel.tp_group.all_gather_object(local_entry)
    if not wildcard_kv:
        return None

    dp_size = descriptor["dp_size"]
    hosts_by_rank: dict[int, str] = {}
    node_ranks: set[int] = set()
    for item in gathered:
        if item is not None:
            rank, host, node_rank = item
            if 0 <= rank < dp_size:
                node_ranks.add(node_rank)
                if host is not None:
                    hosts_by_rank[rank] = host

    # When every pp_rank 0 publisher runs on node 0 (e.g. PP stages that each
    # fit on one node), single-host worker_url substitution already reaches all
    # ranks and avoids overriding proxies/port-forwards.
    if node_ranks == {0}:
        return None

    if len(hosts_by_rank) != dp_size:
        logger.warning(
            "kv-events: resolved hosts for only %d/%d multi-node DP ranks "
            "(rank=%s); omitting dp_rank_hosts from /server_info. Set "
            "SGLANG_HOST_IP or SGLANG_LOCAL_IP_NIC if auto-detection fails.",
            len(hosts_by_rank),
            dp_size,
            parallel.tp_rank,
        )
        return None
    return [hosts_by_rank[r] for r in range(dp_size)]


def parse_tcp_port(endpoint: Optional[str]) -> Optional[int]:
    """Legal port of a tcp:// endpoint regardless of host, or None.

    Host-agnostic: answers "which ports does something else occupy" for the
    collision checks (the replay ROUTER binds any host spelling).
    """
    if not endpoint or not endpoint.startswith("tcp://"):
        return None
    try:
        port = NetworkAddress.parse(endpoint[len("tcp://") :]).port
    except ValueError:
        return None
    return port if 0 < port <= 65535 else None


def parse_advertisable_tcp(endpoint: Optional[str]) -> Optional[tuple[str, int]]:
    """``(host, port)`` of a tcp:// endpoint fit for /server_info, else None.

    Any host (KV events work connect-style); IPv6 re-bracketed so consumers
    can splice ``tcp://{host}:{port}``. Bare unbracketed IPv6 is rejected —
    same parse as the resolver, so descriptor and bind agree.
    """
    if not endpoint or not endpoint.startswith("tcp://"):
        return None
    try:
        addr = NetworkAddress.parse(endpoint[len("tcp://") :])
    except ValueError:
        return None
    if not addr.host or not (0 < addr.port <= 65535):
        return None
    host = f"[{addr.host}]" if addr.is_ipv6 else addr.host
    return host, addr.port


def parse_bindable_tcp(endpoint: Optional[str]) -> Optional[tuple[str, int]]:
    """``(host, port)`` if a PUB socket can BIND this tcp:// endpoint, else
    None. A concrete host is connect-style here, so a load PUB there would
    reach nobody while reporting no error."""
    if not endpoint or not endpoint.startswith("tcp://"):
        return None
    try:
        addr = NetworkAddress.parse(endpoint[len("tcp://") :])
    except ValueError:
        return None
    if addr.host not in _BIND_WILDCARD_HOSTS or not (0 < addr.port <= 65535):
        return None
    return addr.host, addr.port


def resolve_load_pub_range(
    *,
    kv_endpoint: Optional[str],
    replay_endpoint: Optional[str],
    dp_size: int,
    load_publish_endpoint: Optional[str] = None,
    snapshot_endpoint: Optional[str] = None,
) -> tuple[Optional[tuple[str, int]], Optional[str]]:
    """``((host, base), reason)`` for the load PUB range — exactly one is None.

    Rank ``r`` binds ``base + r`` and ``/server_info`` advertises ``base``.
    Single source of truth for both the bind (`SchedulerLoadPublisher`) and
    the advertisement (`describe_kv_events_publisher`), so they cannot drift.

    Opt-in via ``--load-publish-endpoint``: unset (or ``off``) disables it, so
    an upgrade never reserves a port a co-hosted neighbor's KV publisher would
    bind. ``auto`` packs the range after the KV-event range, bumping past an
    overlapping replay or snapshot ROUTER range (with the conventional
    replay = kv + 1, always); an explicit ``tcp://`` address sets it outright.

    ``reason`` is set when an operator would want to know why publishing is
    off (unusable endpoint, collision, u16 overflow) and None when the decline
    is unremarkable (feature off). Callers log it once; /server_info calls
    this per request, so it must not log here.

    Two inherited limits, both from the KV-event discovery structure: with
    ``page_size`` <= 0 `describe_kv_events_publisher` suppresses the whole
    block, so the range binds unadvertised; and with DP-attention across
    ``nnodes`` > 1 the single advertised base is paired with one worker-URL
    host, so ranks on other nodes are unreachable at that host
    (`warn_multi_node_kv_events` says so at startup).
    """
    # Opt-in: off unless the operator sets `auto` (derive) or an address, so an
    # upgrade never claims a port a co-hosted neighbor's KV publisher binds.
    mode = (load_publish_endpoint or "").strip()
    if dp_size < 1 or not mode or mode.lower() == "off":
        return None, None

    if mode.lower() == "auto":
        resolved = parse_bindable_tcp(kv_endpoint)
        if resolved is None:
            why = (
                "--kv-events-config is not set"
                if kv_endpoint is None
                else f"{kv_endpoint!r} is not one"
            )
            return None, (
                f"--load-publish-endpoint=auto needs a bindable wildcard-host "
                f"tcp:// --kv-events-config endpoint to pack after; {why}"
            )
        host, kv_base = resolved
        base = kv_base + dp_size
        # Pack after any replay or snapshot range the load range overlaps.
        # The base only moves up from past the KV range, so it never lands
        # back on it.
        others = [parse_tcp_port(replay_endpoint), parse_tcp_port(snapshot_endpoint)]
        moved = True
        while moved:
            moved = False
            for port in others:
                if port is not None and base < port + dp_size and port < base + dp_size:
                    base = port + dp_size
                    moved = True
    else:
        # Explicit address. Discovery still needs the kv_events block, absent
        # for a non-tcp KV endpoint — so the range would bind but never
        # advertise.
        if parse_tcp_port(kv_endpoint) is None:
            absent = (
                "without --kv-events-config"
                if kv_endpoint is None
                else f"for endpoint {kv_endpoint!r}"
            )
            return None, (
                f"--load-publish-endpoint={mode!r} needs a routable tcp:// "
                f"--kv-events-config endpoint: routers discover the load range "
                f"through /server_info's kv_events block, absent {absent}, so "
                f"the socket would be bound but never advertised"
            )
        resolved = parse_bindable_tcp(mode)
        if resolved is None:
            return None, (
                f"--load-publish-endpoint={mode!r} is not a bindable tcp:// "
                f"address (a concrete host would be connected to, not bound)"
            )
        host, base = resolved
        for port in (
            parse_tcp_port(kv_endpoint),
            parse_tcp_port(replay_endpoint),
            parse_tcp_port(snapshot_endpoint),
        ):
            if port is not None and base < port + dp_size and port < base + dp_size:
                return None, (
                    f"--load-publish-endpoint range [{base}, {base + dp_size}) "
                    f"overlaps the kv-events range [{port}, {port + dp_size})"
                )
    if base + dp_size - 1 > 65535:
        return None, f"load port range from {base} would run past the u16 ceiling"
    return (host, base), None


class EventBatch(
    msgspec.Struct,
    array_like=True,  # type: ignore[call-arg]
    gc=False,  # type: ignore[call-arg]
):
    ts: float
    events: list[Any]
    attn_dp_rank: Optional[int] = None


class KVCacheEvent(
    msgspec.Struct,
    omit_defaults=True,  # type: ignore[call-arg]
    gc=False,  # type: ignore[call-arg]
    tag=True,
):
    """Base class for all KV cache-related events.

    Events are tagged msgpack maps: ``type`` carries the class name and every
    other key is a field name. Fields left at their defaults are omitted;
    an ``UNSET`` default distinguishes omission from an explicit ``None``.
    This is the same encoding vLLM uses for its ``KVCacheEvent``, so a consumer
    such as Dynamo decodes both engines with one code path.

    Consumers must select ``request_cache_salt`` by field presence: explicit null
    means unsalted; omission falls back to ``cache_salt``. It is omitted when
    equal to ``cache_salt`` or outside the Dynamo format.
    Native ``sgl-router`` namespace handling is unchanged.

    ``request_cache_salt`` is the namespace supplied to the engine, which may
    already be derived by a proxy; ``cache_salt`` is the engine cache namespace.

    The caller namespace does not imply cross-media prefix reuse: the engine
    scopes the whole request, including leading text, to its media identities.
    Routers must also honor that scope when estimating reusable prefixes.

    ``EventBatch`` stays a positional array ``[ts, events, attn_dp_rank]``; a
    publisher with a snapshot endpoint appends ``publisher_id`` to live batches.
    """


class StorageMedium(str, enum.Enum):
    """Storage tier for KV cache events."""

    GPU = "GPU"  # L1: device HBM
    CPU = "CPU_PINNED"  # L2: host pinned memory
    DISK = "DISK"  # L3: SSD / NVMe
    EXTERNAL = "EXTERNAL"  # L4: shared / remote pool (e.g. Mooncake)


class BlockStored(KVCacheEvent):
    block_hashes: list[int]
    parent_block_hash: Optional[int]
    token_ids: list[int]
    block_size: int
    lora_id: Optional[int]
    medium: Optional[str] = None
    # Engine cache namespace, including multimodal identities when applicable.
    # Block hashes are already namespaced by it and remain opaque cache IDs.
    cache_salt: Optional[str] = None
    # Session that triggered this store. Attribution only: the blocks may be
    # shared with other sessions, and the hash does not depend on it.
    session_id: Optional[str] = None
    # Public adapter name for router lookup. Published hashes are opaque IDs
    # scoped to the internal cache namespace, including the adapter load.
    lora_name: Optional[str] = None
    # Dynamo format only. Per block (aligned with block_hashes): [start, length,
    # label] runs of multimodal tokens whose item carried a caller routing
    # label. Labels are routing metadata only and never affect hashes or reuse.
    mm_routing_spans: Optional[list[list[tuple[int, int, str]]]] = None
    # Supplied request namespace; omitted when cache_salt is already sufficient.
    # Explicit None means unsalted, not a fallback to the engine namespace.
    request_cache_salt: str | None | msgspec.UnsetType = msgspec.UNSET
    # None is the framework's own GPU/host memory; a publishing storage backend
    # names itself. Consumers that do not know the owner must skip the event.
    ownership: Optional[str] = None


class BlockRemoved(KVCacheEvent):
    block_hashes: list[int]
    medium: Optional[str] = None
    # Same meaning as BlockStored.ownership.
    ownership: Optional[str] = None


class AllBlocksCleared(KVCacheEvent):
    pass


# The dynamo format publishes namespaced hashes as block hashes. If you change
# these tags, all of these hashes change. unified_tree_core.rs has Rust copies.
_NAMESPACE_SEED_TAG = b"sglang-kv-event-namespace-v1"
_BIDIR_NAMESPACE_SEED_TAG = b"sglang-kv-event-namespace-bidir-v1"
# rust/sglang-radix-tree/src/node.rs has Rust copies of these prefix constants.
_BIDIR_EXTRA_KEY_SENTINEL = "\x1fsglang_bidir"
_BIDIR_EXTRA_KEY_PREFIX = f"{_BIDIR_EXTRA_KEY_SENTINEL}:"
_BIDIR_EXTRA_KEY_ESCAPE = f"{_BIDIR_EXTRA_KEY_SENTINEL}-"


def _encode_bidir_extra_key(*, state_hash: str, caller_key: Optional[str]) -> str:
    caller = caller_key or ""
    return f"{_BIDIR_EXTRA_KEY_PREFIX}{state_hash}|{len(caller)}|{caller}"


def _escape_causal_extra_key(extra_key: Optional[str]) -> Optional[str]:
    if extra_key is not None and extra_key.startswith(_BIDIR_EXTRA_KEY_SENTINEL):
        return f"{_BIDIR_EXTRA_KEY_ESCAPE}{extra_key}"
    return extra_key


def _unescape_causal_extra_key(extra_key: Optional[str]) -> Optional[str]:
    if extra_key is not None and extra_key.startswith(
        f"{_BIDIR_EXTRA_KEY_ESCAPE}{_BIDIR_EXTRA_KEY_SENTINEL}"
    ):
        return extra_key[len(_BIDIR_EXTRA_KEY_ESCAPE) :]
    return extra_key


def _is_bidir_extra_key(extra_key: Optional[str]) -> bool:
    return bool(extra_key and extra_key.startswith(_BIDIR_EXTRA_KEY_PREFIX))


def _external_extra_key_namespace(
    extra_key: Optional[str],
) -> tuple[bool, Optional[str]]:
    # Causal keys seed unescaped; bidir keys stay in a disjoint seed domain.
    if _is_bidir_extra_key(extra_key):
        return True, extra_key
    return False, _unescape_causal_extra_key(extra_key)


def kv_event_namespace_seed(
    *, extra_key: Optional[str], cache_salt: Optional[str]
) -> Optional[bytes]:
    """Return the seed for namespaced_block_hash, or None for no namespace."""
    if extra_key is None and cache_salt is None:
        return None
    is_bidir, raw_extra_key = _external_extra_key_namespace(extra_key)
    digest = hashlib.sha256(
        _BIDIR_NAMESPACE_SEED_TAG if is_bidir else _NAMESPACE_SEED_TAG
    )
    # The presence byte and the length prefix make ("a", "bc") and ("ab", "c") differ.
    for part in (raw_extra_key, cache_salt):
        if part is None:
            digest.update(b"\x00")
            continue
        encoded = part.encode("utf-8")
        digest.update(b"\x01" + len(encoded).to_bytes(8, "little") + encoded)
    return digest.digest()


def namespaced_block_hash(block_hash: int, *, namespace_seed: Optional[bytes]) -> int:
    """Return the namespaced hash of a published block hash.

    If namespace_seed is None, the result is ``block_hash``. If not, the result is
    the first 8 bytes of SHA-256(seed, block_hash as 8 big-endian bytes), as int64.
    """
    if namespace_seed is None:
        return block_hash
    digest = hashlib.sha256(
        namespace_seed + block_hash.to_bytes(8, "big", signed=True)
    ).digest()
    return int.from_bytes(digest[:8], "big", signed=True)


class KVEventBatch(EventBatch):
    events: list[Union[BlockStored, BlockRemoved, AllBlocksCleared]]


class _KVEventBatchWithId(KVEventBatch):
    """A live batch of a publisher with a snapshot endpoint: the batch, then
    the publisher id as a fourth element."""

    publisher_id: bytes = b""


# What became of a snapshot request, as the metrics count it: the reply's
# status, with FAILED split by why the state was dropped (snapshot_max_blocks
# or an error), or expired when it waited past the idle timeout unanswered.
SnapshotRequestStatus = Literal["ok", "failed", "busy", "too_large", "expired"]
SNAPSHOT_REQUEST_STATUSES: tuple[str, ...] = get_args(SnapshotRequestStatus)


class KVSnapshotStats(msgspec.Struct, frozen=True):
    """A snapshot endpoint's numbers for metrics, as one read returns them."""

    # Blocks the snapshot state holds, counted as snapshot_max_blocks counts
    # them; 0 once the state is dropped.
    shadow_blocks: int
    # Snapshot requests waiting for an export.
    waiting_requests: int
    # Snapshot requests answered or expired since the previous read, by
    # status; cursor requests are not counted.
    requests: dict[str, int]
    # Seconds each export since the previous read took.
    export_durations: list[float]


class EventPublisher(ABC):
    """
    Lightweight publisher for EventBatch batches with
    support for DP attention.

    In DP attention - each rank has its own Scheduler and
    KV cache instance in order to avoid duplicate events
    and ensure proper event attribution. In our implementation

    - Each DP rank has its own EventPublisher
    - Publishers annotate events with the dp rank
    - This allows consumers to distinguish events from different DP ranks
    """

    @abstractmethod
    def publish(self, events: EventBatch) -> None:
        """Emit events in order.

        Implementations should guarantee at-least-once delivery and
        monotonic ordering (e.g., via sequence numbers).
        """

    @abstractmethod
    def shutdown(self) -> None:
        """Shutdown the publisher."""

    def describe_local_source(
        self, block_size: int, advertise_host: Optional[str] = None
    ) -> Optional[dict[str, Any]]:
        """Describe a source accessible to a separate local process, if any."""
        return None

    def snapshot_stats(self) -> Optional[KVSnapshotStats]:
        """The snapshot endpoint's numbers since the previous call, if there
        is one; the scheduler reads them for metrics."""
        return None

    def local_relay_endpoint(self) -> Optional[str]:
        """The private socket the embedded Rust server relays, if any."""
        return None


class NullEventPublisher(EventPublisher):
    """No-op implementation (default when disabled)."""

    def publish(self, events) -> None:
        return

    def shutdown(self) -> None:
        return


class _ReplayState(msgspec.Struct):
    batches: deque[tuple[int, bytes]]
    last_progress: float


SNAPSHOT_REQUEST = b"snapshot"
# Asks only where the stream is: the reply is a lone header with total 0.
CURSOR_REQUEST = b"cursor"
# Version of the snapshot reply. Bump on any incompatible change.
SNAPSHOT_FORMAT = 1
# Default seconds from one snapshot export to the next.
DEFAULT_SNAPSHOT_MIN_INTERVAL = 1.0
# Default cap on the blocks the snapshot state holds.
DEFAULT_SNAPSHOT_MAX_BLOCKS = 1_000_000


class SnapshotStatus(enum.IntEnum):
    """What a snapshot reply holds: the second field of its header."""

    OK = 0
    # The state failed; no snapshot until the engine restarts, which a
    # subscriber sees as a new publisher id.
    FAILED = 1
    # Too many requests wait for a slot; ask again shortly.
    BUSY = 2


class KVSnapshotHeader(
    msgspec.Struct,
    array_like=True,  # type: ignore[call-arg]
    gc=False,  # type: ignore[call-arg]
):
    """First frame of every snapshot chunk; the second is a ``KVEventBatch``.

    A snapshot is the cache state right after live batch ``cursor``: the
    stores of its chunks rebuild that state, and the live stream resumes at
    ``cursor + 1`` (-1 before the first batch). It arrives as ``total``
    chunks numbered from 0, and is usable only once all of them are in.

    A ``cursor`` request is answered by this header alone, with ``total``
    0: a subscriber that has applied every batch up to ``cursor`` is up to
    date, even when no live batch has reached it for a while.
    """

    format: int
    # A ``SnapshotStatus``; a chunk that is not ``OK`` is empty.
    status: int
    cursor: int
    index: int
    total: int
    # The id this publisher's live batches carry; a snapshot applies to the
    # live stream only when the two match.
    publisher_id: bytes
    # The topic of the live batches, so a subscriber can apply a snapshot
    # before any live batch has reached it.
    topic: str


class _SnapshotChunks:
    """The unsent chunks of one snapshot reply, each packed when it is sent.

    Holds the exported stores (bytes shared with the shadow, and with every
    reply at the same cursor) and packs one ``(header, batch)`` message at a
    time, so a pending reply costs a list of references, not its bytes.
    """

    __slots__ = (
        "_pieces",
        "_fields",
        "_ts",
        "_rank",
        "_pack",
        "_index",
        "_total",
        "_frames",
    )

    def __init__(
        self,
        pieces: list[bytes],
        fields: dict[str, Any],
        ts: float,
        rank: int,
        pack: msgspec.msgpack.Encoder,
    ) -> None:
        self._pieces = pieces
        self._fields = fields  # status, cursor, publisher_id, topic
        self._ts = ts
        self._rank = rank
        self._pack = pack
        step = KVCacheShadow.EVENTS_PER_CHUNK
        # An empty cache still answers with one (empty) chunk.
        self._total = max(1, -(-len(pieces) // step))
        self._index = 0
        self._frames: Optional[tuple[bytes, bytes]] = None

    def __len__(self) -> int:
        return self._total - self._index

    def __getitem__(self, i: int) -> tuple[bytes, bytes]:
        assert i == 0, "only the next chunk is packed"
        if self._frames is None:
            step = KVCacheShadow.EVENTS_PER_CHUNK
            start = self._index * step
            header = KVSnapshotHeader(
                format=SNAPSHOT_FORMAT,
                index=self._index,
                total=self._total,
                **self._fields,
            )
            self._frames = (
                self._pack.encode(header),
                _encode_batch(
                    pack=self._pack,
                    ts=self._ts,
                    pieces=self._pieces[start : start + step],
                    attn_dp_rank=self._rank,
                ),
            )
        return self._frames

    def popleft(self) -> None:
        self._index += 1
        self._frames = None


class _SnapshotState(msgspec.Struct):
    # Unsent chunks of the reply, packed one at a time.
    batches: Any
    last_progress: float


class _SnapshotCounters:
    """Snapshot request and export counts for snapshot_stats.

    The publishing thread writes the totals and the scheduler thread reads
    them, keeping what it read last to report the difference; neither writes
    what the other writes.
    """

    # Exports past this many between two reads go untimed.
    MAX_EXPORT_DURATIONS = 64

    def __init__(self) -> None:
        self._totals = dict.fromkeys(SNAPSHOT_REQUEST_STATUSES, 0)
        self._read = dict.fromkeys(SNAPSHOT_REQUEST_STATUSES, 0)
        self._export_durations = deque[float](maxlen=self.MAX_EXPORT_DURATIONS)

    def count(self, status: SnapshotRequestStatus) -> None:
        self._totals[status] += 1

    def time_export(self, seconds: float) -> None:
        self._export_durations.append(seconds)

    def read(self, shadow_blocks: int, waiting_requests: int) -> KVSnapshotStats:
        requests = {}
        for status in SNAPSHOT_REQUEST_STATUSES:
            total = self._totals[status]
            requests[status] = total - self._read[status]
            self._read[status] = total
        durations = []
        while self._export_durations:
            durations.append(self._export_durations.popleft())
        return KVSnapshotStats(
            shadow_blocks=shadow_blocks,
            waiting_requests=waiting_requests,
            requests=requests,
            export_durations=durations,
        )


class _Run(msgspec.Struct, array_like=True):
    """Consecutive blocks of one published store that are still cached."""

    hashes: list[int]
    parent: Optional[int]
    # Its msgpack bytes; a cut drops them, the next export makes them again.
    encoded: Optional[bytes]
    # One entry per block; None when the store had none.
    spans: Optional[list]
    block_size: int
    lora_id: Optional[int]
    # As published; medium_key is the plain string the indexes use.
    medium: Optional[str]
    medium_key: str
    cache_salt: Optional[str]
    lora_name: Optional[str]
    request_cache_salt: str | None | msgspec.UnsetType
    # Decoded by a cut, dropped by the next export; None otherwise.
    tokens: Optional[list] = None


class KVCacheShadow:
    """The cache state a subscriber that missed no event would hold, kept as
    the published stores themselves.

    Each ``BlockStored`` stays one run: its block hashes, parent, attributes
    and the encoded bytes that were published. A removal trims the run (or,
    when it falls inside, splits it); only then are the run's tokens decoded,
    and they are encoded again at the next export. ``AllBlocksCleared`` drops
    everything. A removal without a medium applies to every medium. A block
    stored again in the same medium before its removal is held once per
    store, and each removal takes one copy: the engine publishes a store per
    cached copy (radix nodes that differ only in a non-LoRA ``extra_key``),
    and a subscriber that counts stores keeps the block until the last copy
    goes. Exporting the runs, each after the run that holds its parent,
    rebuilds the state the stream would have built. Events that carry an
    ``ownership`` report a storage backend's own residency on the same
    stream; they are left out, as sgl-router leaves them out, so a snapshot
    is the engine's own cache.
    """

    # Runs per snapshot chunk; a run holds one published store.
    EVENTS_PER_CHUNK = 64

    def __init__(self) -> None:
        # run id -> run
        self._runs: dict[int, _Run] = {}
        # medium key -> block hash -> run id
        self._where: dict[str, dict[int, int]] = {}
        # medium key -> block hash -> run ids of the earlier copies of a block
        # that was stored again before its removal (rare; usually empty).
        self._copies: dict[str, dict[int, list[int]]] = {}
        self._next = 0
        # Blocks held, as len() reports them.
        self._blocks = 0
        self._pack = msgspec.msgpack.Encoder()
        # Untyped: a bigram (EAGLE) page carries token pairs, not ints.
        self._dec = msgspec.msgpack.Decoder()

    def __len__(self) -> int:
        """Blocks held: a block in two media counts twice, and so does a
        block stored again before its removal."""
        return self._blocks

    @staticmethod
    def _medium(medium: Optional[str]) -> str:
        # A store without a medium is a device store. An enum member hashes by
        # its name, not its value, so use the plain string as the key.
        if medium is None:
            return StorageMedium.GPU.value
        return medium.value if isinstance(medium, enum.Enum) else medium

    def apply(self, event: Any, encoded: bytes) -> None:
        """Fold one published event; ``encoded`` is its msgpack encoding."""
        if (
            isinstance(event, (BlockStored, BlockRemoved))
            and event.ownership is not None
        ):
            return
        if isinstance(event, BlockStored):
            n = len(event.block_hashes)
            if n > 1 and len(event.token_ids) != event.block_size * n:
                raise ValueError("BlockStored tokens do not align with its hashes")
            key = self._medium(event.medium)
            where = self._where.setdefault(key, {})
            spans = event.mm_routing_spans
            if event.session_id is not None:
                # session_id is attribution for the request, not block state.
                encoded = self._pack.encode(
                    BlockStored(
                        block_hashes=event.block_hashes,
                        parent_block_hash=event.parent_block_hash,
                        token_ids=event.token_ids,
                        block_size=event.block_size,
                        lora_id=event.lora_id,
                        medium=event.medium,
                        cache_salt=event.cache_salt,
                        lora_name=event.lora_name,
                        mm_routing_spans=spans,
                        request_cache_salt=event.request_cache_salt,
                    )
                )
            rid = self._next
            self._next += 1
            self._blocks += n
            self._runs[rid] = _Run(
                hashes=list(event.block_hashes),
                parent=event.parent_block_hash,
                encoded=encoded,
                spans=None if spans is None else list(spans),
                block_size=event.block_size,
                lora_id=event.lora_id,
                medium=event.medium,
                medium_key=key,
                cache_salt=event.cache_salt,
                lora_name=event.lora_name,
                request_cache_salt=event.request_cache_salt,
            )
            for block_hash in event.block_hashes:
                old = where.get(block_hash)
                if old is not None:
                    # Another copy of the block: keep the earlier one too.
                    self._copies.setdefault(key, {}).setdefault(block_hash, []).append(
                        old
                    )
                where[block_hash] = rid
        elif isinstance(event, BlockRemoved):
            keys = (
                list(self._where)
                if event.medium is None
                else [self._medium(event.medium)]
            )
            # Back to front: the engine evicts from the tail, which trims a run.
            for block_hash in reversed(event.block_hashes):
                for key in keys:
                    where = self._where.get(key)
                    if where is None:
                        continue
                    copies = self._copies.get(key)
                    earlier = None if copies is None else copies.get(block_hash)
                    if not earlier:
                        rid = where.pop(block_hash, None)
                    else:
                        # One of several copies goes; the block stays.
                        rid = earlier.pop()
                        if not earlier:
                            del copies[block_hash]
                    if rid is not None:
                        self._blocks -= 1
                        self._drop(rid=rid, block_hash=block_hash, key=key)
        elif isinstance(event, AllBlocksCleared):
            self._runs.clear()
            self._where.clear()
            self._copies.clear()
            self._blocks = 0
        else:
            raise ValueError(f"Unsupported KV event: {type(event).__name__}")

    def _move(self, key: str, block_hash: int, old: int, new: int) -> None:
        """Point the copy of ``block_hash`` held by run ``old`` at run ``new``."""
        where = self._where[key]
        if where.get(block_hash) == old:
            where[block_hash] = new
            return
        earlier = self._copies[key][block_hash]
        earlier[earlier.index(old)] = new

    def _drop(self, rid: int, block_hash: int, key: str) -> None:
        """Remove one block from its run; blocks after it become a new run."""
        run = self._runs[rid]
        hashes, size = run.hashes, run.block_size
        i = len(hashes) - 1 if hashes[-1] == block_hash else hashes.index(block_hash)
        if run.tokens is None:
            run.tokens = self._dec.decode(run.encoded)["token_ids"]
        tokens = run.tokens
        if i < len(hashes) - 1:
            rest = self._next
            self._next += 1
            self._runs[rest] = msgspec.structs.replace(
                run,
                hashes=hashes[i + 1 :],
                parent=block_hash,
                encoded=None,
                spans=None if run.spans is None else run.spans[i + 1 :],
                tokens=tokens[(i + 1) * size :],
            )
            for later in hashes[i + 1 :]:
                self._move(key=key, block_hash=later, old=rid, new=rest)
        del hashes[i:]
        del tokens[i * size :]
        if run.spans is not None:
            del run.spans[i:]
        run.encoded = None
        if not hashes:
            del self._runs[rid]

    def _encode(self, rid: int) -> bytes:
        """The published bytes of run ``rid``; a run that a removal cut is
        encoded again, and keeps the bytes in place of its tokens."""
        run = self._runs[rid]
        if run.encoded is None:
            run.encoded = self._pack.encode(
                BlockStored(
                    block_hashes=run.hashes,
                    parent_block_hash=run.parent,
                    token_ids=run.tokens,
                    block_size=run.block_size,
                    lora_id=run.lora_id,
                    medium=run.medium,
                    cache_salt=run.cache_salt,
                    lora_name=run.lora_name,
                    mm_routing_spans=run.spans,
                    request_cache_salt=run.request_cache_salt,
                )
            )
            run.tokens = None
        return run.encoded

    def _parent_run(self, parent: Optional[int], key: str) -> Optional[int]:
        if parent is None:
            return None
        where = self._where.get(key)
        prid = None if where is None else where.get(parent)
        if prid is None:
            # The parent may be held in another medium only; it still comes first.
            for other in self._where.values():
                prid = other.get(parent)
                if prid is not None:
                    break
        return prid

    def export(self) -> list[bytes]:
        """Encoded stores of every run, each after the run holding its parent."""
        emitted: set[int] = set()
        waiting: dict[int, list[int]] = {}
        out: list[bytes] = []
        for rid, run in self._runs.items():
            prid = self._parent_run(parent=run.parent, key=run.medium_key)
            if prid is not None and prid != rid and prid not in emitted:
                waiting.setdefault(prid, []).append(rid)
                continue
            out.append(self._encode(rid))
            emitted.add(rid)
            if waiting:
                stack = [rid]
                while stack:
                    for child in waiting.pop(stack.pop(), ()):
                        out.append(self._encode(child))
                        emitted.add(child)
                        stack.append(child)
        if len(emitted) != len(self._runs):
            # Runs whose parents form a cycle are never emitted.
            logger.warning(
                "KV snapshot left out runs: exported %d of %d",
                len(emitted),
                len(self._runs),
            )
        return out


class ZmqEventPublisher(EventPublisher):
    """Reliable PUB/ROUTER publisher with an in-memory replay buffer.

    Spawns a separate thread to handle publishing from a queue.
    Replay sends are nonblocking and resume after backpressure. Pending replays
    retain a bounded number of history snapshots and expire after 30 seconds
    without send progress; abandoned replays do not send a completion marker.

    Parameters
    ----------
    endpoint:
        PUB address. Use ``tcp://*:5557`` to bind or ``tcp://host:5557`` to
        connect, unless overridden by ``bind``.
    replay_endpoint:
        Optional ROUTER address for replay requests. When given, subscribers can
        request missed batches by sending the starting sequence number as an
        8-byte big-endian integer.
    snapshot_endpoint:
        Optional ROUTER address that serves the current cache state. A
        DEALER asks as it does for a replay, with the single frame
        ``snapshot``. The reply is one or more ``[header, batch]`` messages:
        a ``KVSnapshotHeader`` and a ``KVEventBatch`` of stores, parents
        before children. Like a replay it is sent a bounded number of
        messages per publishing step, so a large cache does not stall live
        publication. With a snapshot endpoint, every live batch carries a
        fourth element, ``[ts, events, attn_dp_rank, publisher_id]``: 16
        random bytes fixed for the life of the publisher, also in the
        snapshot header, so a subscriber can tell a restarted publisher from
        a gap in the stream. The header also names the live topic. A DEALER
        that sends cursor instead gets the header alone, without an
        export: the sequence number and id of the stream right now.
    buffer_steps:
        Number of past batches to keep for replay;
        nothing is kept without ``replay_endpoint``.
    hwm:
        ZeroMQ high-water-mark for PUB socket.
    max_queue_size:
        Maximum number of events to buffer in memory.
    topic:
        Topic to publish events to.
    bind:
        Whether to bind the PUB socket. When unset, preserve the endpoint-based
        heuristic: bind wildcard, IPC and inproc addresses; connect otherwise.
    snapshot_min_interval:
        Seconds from one snapshot export to the next. A request shares the
        last export if that export is at least as new as the stream was when
        the request arrived; otherwise it waits for the next export, which
        the requests waiting with it share.
    snapshot_max_blocks:
        Blocks the snapshot state may hold. Past it the publisher logs a
        warning once, drops the state and answers FAILED from then on.
    local_relay:
        Also bind the PUB socket on a private ``ipc://`` address, which the
        embedded Rust server serves over gRPC.
    """

    SHUTDOWN_TIMEOUT: float = 1.0
    END_SEQ = (-1).to_bytes(8, "big", signed=True)
    MAX_PENDING_REPLAYS = 16
    # Past this many waiting replay requests, a request is dropped.
    MAX_WAITING_REPLAYS = 16
    # The send budget and idle timeout apply to snapshot replies as well.
    REPLAY_SEND_BUDGET = 256
    REPLAY_IDLE_TIMEOUT = 30.0
    MAX_PENDING_SNAPSHOTS = 4
    # Past this many waiting requests, a request gets a busy reply.
    MAX_WAITING_SNAPSHOTS = 64
    SNAPSHOT_SEND_HWM = 16
    # (cursor, exported stores) of the last export, while a request may share
    # it: one that arrived when the stream was at that cursor or before.
    _exported: Optional[tuple[int, list[bytes]]] = None
    # time.monotonic() when the last export was made.
    _last_export: float = float("-inf")
    # The status a FAILED reply counts under: too_large once
    # snapshot_max_blocks dropped the state.
    _failed_status: SnapshotRequestStatus = "failed"

    # Snapshots are off unless __init__ is given a snapshot_endpoint.
    _snapshot: Optional[zmq.Socket] = None
    _snapshot_endpoint: Optional[str] = None
    _local_snapshot_endpoint: Optional[str] = None
    _shadow: Optional[KVCacheShadow] = None
    _last_seq: int = -1
    _publisher_id: Optional[bytes] = None

    def __init__(
        self,
        attn_dp_rank: int,
        endpoint: str = "tcp://*:5557",
        replay_endpoint: Optional[str] = None,
        snapshot_endpoint: Optional[str] = None,
        buffer_steps: int = 10_000,
        hwm: int = 100_000,
        max_queue_size: int = 100_000,
        topic: str = "",
        bind: Optional[bool] = None,
        snapshot_min_interval: float = DEFAULT_SNAPSHOT_MIN_INTERVAL,
        snapshot_max_blocks: int = DEFAULT_SNAPSHOT_MAX_BLOCKS,
        local_relay: bool = False,
    ) -> None:
        # Storage
        self._event_queue = Queue[Optional[EventBatch]](maxsize=max_queue_size)
        self._buffer = deque[tuple[int, bytes]](maxlen=buffer_steps)
        self._pending_replays: OrderedDict[bytes, _ReplayState] = OrderedDict()
        # (start sequence, arrival time) of the replay requests past
        # MAX_PENDING_REPLAYS, in arrival order.
        self._waiting_replays: OrderedDict[bytes, tuple[int, float]] = OrderedDict()

        # ZMQ sockets
        self._ctx = zmq.Context.instance()
        self._pub: Optional[zmq.Socket] = None
        self._local_pub_endpoint: Optional[str] = None
        self._local_replay_endpoint: Optional[str] = None
        self._replay: Optional[zmq.Socket] = None
        self._dp_rank = attn_dp_rank
        self._endpoint = self.offset_endpoint_port(endpoint, self._dp_rank)
        self._bind = bind
        self._replay_endpoint = self.offset_endpoint_port(
            replay_endpoint, self._dp_rank
        )
        self._snapshot_endpoint = self.offset_endpoint_port(
            endpoint=snapshot_endpoint, data_parallel_rank=self._dp_rank
        )
        self._snapshot: Optional[zmq.Socket] = None
        self._local_snapshot_endpoint: Optional[str] = None
        # None when snapshots are off, or after the shadow failed.
        self._shadow: Optional[KVCacheShadow] = (
            None if snapshot_endpoint is None else KVCacheShadow()
        )
        self._pending_snapshots: OrderedDict[bytes, _SnapshotState] = OrderedDict()
        # (arrival time, last published sequence at arrival) of the snapshot
        # requests that wait for a slot or for the interval, in arrival order.
        self._waiting_snapshots: OrderedDict[bytes, tuple[float, int]] = OrderedDict()
        self._snapshot_min_interval = snapshot_min_interval
        self._snapshot_max_blocks = snapshot_max_blocks
        self._snapshot_counters = _SnapshotCounters()
        self._last_seq = -1
        self._publisher_id: Optional[bytes] = (
            None if snapshot_endpoint is None else os.urandom(16)
        )
        self._hwm = hwm
        self._local_relay = local_relay
        self._relay_endpoint: Optional[str] = None
        self._relay_dir: Optional[str] = None
        self._socket_setup()
        self._snapshot_socket_setup()

        # Payload
        self._seq_gen = count()
        self._topic = topic
        self._topic_bytes = topic.encode("utf-8")

        # Thread
        self._running = True
        logger.info("Starting ZMQ publisher thread")

        self._thread = threading.Thread(
            target=self._publisher_thread, daemon=True, name="zmq-publisher"
        )
        self._thread.start()

        atexit.register(self.shutdown)

    def publish(self, events: EventBatch) -> None:
        if not self._running:
            raise RuntimeError("Publisher is closed")
        if events.attn_dp_rank is None:
            events.attn_dp_rank = self._dp_rank
        self._event_queue.put(events)

    def describe_local_source(
        self, block_size: int, advertise_host: Optional[str] = None
    ) -> Optional[dict[str, Any]]:
        """Report the bound socket, not a port reconstructed from global DP size.

        Connect-style publishers and inproc sockets have no subscribable local
        endpoint. They keep working as before, but are not advertised to external
        processes. Wildcard binds are reachable on loopback from this node, or
        on advertise_host when the caller names one.
        """

        def local_endpoint(endpoint: Optional[str]) -> Optional[str]:
            if endpoint is None:
                return None
            if endpoint.startswith("ipc://"):
                return endpoint
            if parse_advertisable_tcp(endpoint) is None:
                return None
            address = NetworkAddress.parse(endpoint[len("tcp://") :])
            host = address.host
            if host in ("*", "0.0.0.0"):
                host = advertise_host or "127.0.0.1"
            elif host == "::":
                host = advertise_host or "::1"
            return NetworkAddress(host, address.port).to_tcp()

        endpoint = local_endpoint(self._local_pub_endpoint)
        if endpoint is None:
            return None
        source = {
            "dp_rank": self._dp_rank,
            "endpoint": endpoint,
            "topic": self._topic_bytes.decode("utf-8"),
            "block_size": block_size,
        }
        replay_endpoint = local_endpoint(self._local_replay_endpoint)
        if replay_endpoint is not None:
            source["replay_endpoint"] = replay_endpoint
        snapshot_endpoint = local_endpoint(self._local_snapshot_endpoint)
        if snapshot_endpoint is not None:
            source["snapshot_endpoint"] = snapshot_endpoint
        return source

    def snapshot_stats(self) -> Optional[KVSnapshotStats]:
        """The snapshot endpoint's numbers since the previous call, read on
        the scheduler thread while the publishing thread runs."""
        if self._snapshot_endpoint is None:
            return None
        shadow = self._shadow
        return self._snapshot_counters.read(
            shadow_blocks=0 if shadow is None else len(shadow),
            waiting_requests=len(self._waiting_snapshots),
        )

    def local_relay_endpoint(self) -> Optional[str]:
        return self._relay_endpoint

    def shutdown(self) -> None:
        """Stop the publisher thread and clean up resources."""
        self._running = False
        try:
            self._event_queue.put_nowait(None)
        except queue.Full:
            pass

        start = time.time()
        pending_items = True
        while pending_items and (time.time() - start < self.SHUTDOWN_TIMEOUT):
            pending_items = not self._event_queue.empty()
            if pending_items:
                time.sleep(0.1)

        if pending_items:
            logger.warning(
                "Warning: Queue still has %s items after %s seconds timeout",
                self._event_queue.qsize(),
                self.SHUTDOWN_TIMEOUT,
            )

        if self._thread.is_alive():
            self._thread.join(timeout=self.SHUTDOWN_TIMEOUT)

        # Clean up ZMQ resources
        try:
            if self._pub is not None:
                self._pub.close(linger=0)
            if self._replay is not None:
                self._replay.close(linger=0)
            if self._snapshot is not None:
                self._snapshot.close(linger=0)
        finally:
            pass  # Do not terminate context; other sockets may use it
        if self._relay_dir is not None:
            shutil.rmtree(self._relay_dir, ignore_errors=True)

    def _socket_setup(self) -> None:
        """Initialize sockets
        https://pyzmq.readthedocs.io/en/v19.0.0/morethanbindings.html#thread-safety
        """
        if self._pub is None:
            self._pub = self._ctx.socket(zmq.PUB)
            self._pub.set_hwm(self._hwm)
            if is_zmq_endpoint_ipv6(self._endpoint):
                self._pub.setsockopt(zmq.IPV6, 1)
            # Default heuristic: bind if wildcard / * present, else connect.
            # bind stable, connect volatile convention.
            # ``0.0.0.0`` is the IPv4 bind-all wildcard alongside ``*``
            # and ``::``; ``/server_info`` advertises it as a wildcard,
            # so the publisher must bind it for the advertised endpoint
            # to actually be listening.
            should_bind = self._bind
            if should_bind is None:
                should_bind = (
                    "*" in self._endpoint
                    or "::" in self._endpoint
                    or "0.0.0.0" in self._endpoint
                    or self._endpoint.startswith("ipc://")
                    or self._endpoint.startswith("inproc://")
                )
            if should_bind:
                logger.debug(
                    f"ZmqEventPublisher socket publisher_endpoint bind to {self._endpoint}"
                )
                self._pub.bind(self._endpoint)
                self._local_pub_endpoint = self._bound_endpoint(self._pub)
            else:
                self._pub.connect(self._endpoint)

        # Set up replay socket: use ROUTER
        # 1) handles multiple REQ clients (identities)
        # 2) lets us send back one request → many replies (streamed events)
        # 3) works in our non‑blocking poll loop alongside PUB
        if self._replay_endpoint is not None:
            self._replay = self._ctx.socket(zmq.ROUTER)
            # Default ROUTER sends silently drop messages at the peer's HWM.
            self._replay.setsockopt(zmq.ROUTER_MANDATORY, 1)
            if is_zmq_endpoint_ipv6(self._replay_endpoint):
                self._replay.setsockopt(zmq.IPV6, 1)
            logger.debug(
                f"ZmqEventPublisher socket replay_endpoint bind to {self._replay_endpoint}"
            )
            self._replay.bind(self._replay_endpoint)
            self._local_replay_endpoint = self._bound_endpoint(self._replay)

        # After the user's endpoint, whose bound address is read above.
        if self._local_relay:
            self._bind_relay()

    def _snapshot_socket_setup(self) -> None:
        if self._snapshot_endpoint is None:
            return
        self._snapshot = self._ctx.socket(zmq.ROUTER)
        self._snapshot.setsockopt(zmq.ROUTER_MANDATORY, 1)
        if is_zmq_endpoint_ipv6(self._snapshot_endpoint):
            self._snapshot.setsockopt(zmq.IPV6, 1)
        # Few chunks wait in the socket per client: a client that does not
        # read keeps its snapshot pending (at most MAX_PENDING_SNAPSHOTS) until
        # the idle timeout, instead of parking all of it in zmq.
        self._snapshot.setsockopt(zmq.SNDHWM, self.SNAPSHOT_SEND_HWM)
        self._snapshot.bind(self._snapshot_endpoint)
        self._local_snapshot_endpoint = self._bound_endpoint(self._snapshot)

    def _bind_relay(self) -> None:
        """Bind the private socket in its own 0700 directory. A failure (for example
        a TMPDIR too long for a socket path) leaves only the gRPC stream off."""
        try:
            self._relay_dir = tempfile.mkdtemp(prefix="sglang-kv-events-")
            endpoint = f"ipc://{os.path.join(self._relay_dir, 'relay')}"
            self._pub.bind(endpoint)
        except (OSError, zmq.ZMQError) as error:
            logger.warning(
                "KV events are not served on the gRPC port: "
                "cannot bind the relay socket: %s",
                error,
            )
            if self._relay_dir is not None:
                shutil.rmtree(self._relay_dir, ignore_errors=True)
                self._relay_dir = None
            return
        self._relay_endpoint = endpoint

    @staticmethod
    def _bound_endpoint(socket: zmq.Socket) -> str:
        endpoint = socket.getsockopt_string(zmq.LAST_ENDPOINT)
        if endpoint.startswith("ipc://"):
            path = endpoint[len("ipc://") :]
            # Capture the publisher's working directory at bind time so a
            # separate process can use the address. Abstract IPC names are
            # independent of the filesystem and must remain unchanged.
            if not path.startswith("@"):
                endpoint = f"ipc://{os.path.abspath(path)}"
        return endpoint

    def _publisher_thread(self) -> None:
        """Background thread that processes the event queue."""
        self._pack = msgspec.msgpack.Encoder()

        assert self._pub is not None  # narrows type for mypy

        while self._running or self._event_queue.qsize() > 0:
            # --- replay (non-critical) ---------------------------------
            if self._replay is not None:
                try:
                    self._service_replay()
                except Exception as e:
                    logger.exception("Error in replay: %s", e)

            # --- snapshot (non-critical) -------------------------------
            if self._snapshot is not None:
                try:
                    self._service_snapshot()
                except Exception as e:
                    logger.exception("Error in snapshot: %s", e)

            # --- main queue (critical) ---------------------------------
            # A snapshot larger than one send budget goes out over several
            # rounds; do not idle between them.
            unsent_snapshot = self._snapshot is not None and self._pending_snapshots
            try:
                event = self._event_queue.get(
                    timeout=0.1 if not unsent_snapshot else 0.001
                )
                if event is None:
                    break  # Sentinel received, exit thread
            except queue.Empty:
                continue

            try:
                seq = next(self._seq_gen)

                if self._snapshot is None:
                    payload = self._pack.encode(event)
                else:
                    payload = self._encode_and_record(event)
                seq_bytes = seq.to_bytes(8, "big")
                self._pub.send_multipart((self._topic_bytes, seq_bytes, payload))

                if self._replay is not None:
                    self._buffer.append((seq, payload))
                self._last_seq = seq
                self._release_export()
                self._event_queue.task_done()

            except Exception as e:
                # Publishing failed;  back-off a bit to avoid a tight error loop
                logger.exception("Error in publisher thread: %s", e)
                time.sleep(0.1)

    def _encode_and_record(self, batch: EventBatch) -> bytes:
        """Encode a batch event by event and fold the events into the shadow.

        The fold happens before the batch is sent, on the publishing thread,
        so a snapshot always covers exactly the batches up to its sequence.
        """
        pieces = [self._pack.encode(event) for event in batch.events]
        if self._shadow is not None:
            try:
                for event, piece in zip(batch.events, pieces):
                    self._shadow.apply(event=event, encoded=piece)
            except Exception:
                logger.exception(
                    "KV snapshot fold failed; snapshots are unavailable until "
                    "the engine restarts"
                )
                self._shadow = None
            else:
                self._cap_shadow()
        return _encode_batch(
            pack=self._pack,
            ts=batch.ts,
            pieces=pieces,
            attn_dp_rank=batch.attn_dp_rank,
            publisher_id=self._publisher_id,
        )

    def _cap_shadow(self) -> None:
        """Drop the state once it holds more than snapshot_max_blocks blocks;
        snapshots answer FAILED from then on."""
        blocks = len(self._shadow)
        if blocks > self._snapshot_max_blocks:
            logger.warning(
                "KV snapshot state holds %d blocks, more than snapshot_max_blocks "
                "(%d); snapshots are unavailable until the engine restarts",
                blocks,
                self._snapshot_max_blocks,
            )
            self._failed_status = "too_large"
            self._shadow = None

    def _service_snapshot(self) -> None:
        """Advance bounded snapshot work without blocking live publication."""
        assert self._snapshot is not None

        # Read at the pending limit too: libzmq releases a closed peer only
        # when the socket is read, and a request past the limit waits here.
        if self._snapshot.poll(0, zmq.POLLIN):
            self._receive_snapshot_request()
        while (
            self._waiting_snapshots
            and len(self._pending_snapshots) < self.MAX_PENDING_SNAPSHOTS
        ):
            client_id, (since, arrived_at) = next(iter(self._waiting_snapshots.items()))
            if time.monotonic() - since >= self.REPLAY_IDLE_TIMEOUT:
                # Its subscriber has stopped waiting for it.
                del self._waiting_snapshots[client_id]
                logger.warning("Snapshot request of %r expired waiting", client_id)
                self._snapshot_counters.count("expired")
                continue
            if not self._can_start_snapshot(arrived_at):
                # Requests wait in arrival order until the interval is over.
                break
            del self._waiting_snapshots[client_id]
            self._start_snapshot(client_id=client_id, arrived_at=arrived_at)
        self._send_pending(
            what="Snapshot",
            socket=self._snapshot,
            pending=self._pending_snapshots,
            frames_of=self._snapshot_frames,
        )

    def _receive_snapshot_request(self) -> None:
        assert self._snapshot is not None

        frames = self._snapshot.recv_multipart()
        if len(frames) == 3 and frames[2] == CURSOR_REQUEST:
            self._send_cursor(frames[0])
            return
        if len(frames) != 3 or frames[2] != SNAPSHOT_REQUEST:
            logger.warning("Invalid snapshot request: %s", frames[1:])
            return
        client_id = frames[0]
        if client_id in self._pending_snapshots or client_id in self._waiting_snapshots:
            # One snapshot at a time per connection.
            logger.debug("Ignoring a repeated snapshot request of %r", client_id)
            return
        if len(self._waiting_snapshots) >= self.MAX_WAITING_SNAPSHOTS:
            self._send_busy(client_id)
            return
        # Started in arrival order once a slot is free and the interval allows.
        self._waiting_snapshots[client_id] = (time.monotonic(), self._last_seq)

    def _send_busy(self, client_id: bytes) -> None:
        """Turn a request away while too many wait: one empty chunk marked
        busy, so its subscriber asks again shortly."""
        assert self._snapshot is not None
        self._snapshot_counters.count("busy")
        message = self._snapshot_chunks(
            cursor=self._last_seq, status=SnapshotStatus.BUSY
        )[0]
        try:
            self._snapshot.send_multipart(
                (client_id, b"", *message), flags=zmq.DONTWAIT
            )
        except zmq.ZMQError as error:
            logger.debug("Dropping busy reply for %r: %s", client_id, error)

    def _start_snapshot(self, client_id: bytes, arrived_at: int) -> None:
        # Taken on the publishing thread, between two batches, so the state
        # is exactly the one after batch `_last_seq`, unless the request
        # shares the last export.
        cursor = self._last_seq
        shared = self._shared_export_cursor(arrived_at)
        if self._shadow is not None and shared is not None:
            cursor = shared
        try:
            chunks = self._snapshot_chunks(cursor=cursor, status=self._shadow_status())
        except Exception:
            logger.exception(
                "KV snapshot export failed; snapshots are unavailable until "
                "the engine restarts"
            )
            self._shadow = None
            chunks = self._snapshot_chunks(cursor=cursor, status=SnapshotStatus.FAILED)
        self._snapshot_counters.count(
            "ok" if self._shadow is not None else self._failed_status
        )
        self._pending_snapshots[client_id] = _SnapshotState(
            batches=chunks, last_progress=time.monotonic()
        )

    def _send_cursor(self, client_id: bytes) -> None:
        """Answer a cursor request at once: the header of a snapshot taken
        now, without its chunks, so no export is made."""
        assert self._snapshot is not None
        header = KVSnapshotHeader(
            format=SNAPSHOT_FORMAT,
            index=0,
            total=0,
            **self._snapshot_fields(
                cursor=self._last_seq, status=self._shadow_status()
            ),
        )
        try:
            self._snapshot.send_multipart(
                (client_id, b"", self._pack.encode(header)), flags=zmq.DONTWAIT
            )
        except zmq.ZMQError as error:
            # The subscriber asks again at its next poll.
            logger.debug("Dropping cursor reply for %r: %s", client_id, error)

    def _snapshot_fields(self, cursor: int, status: SnapshotStatus) -> dict[str, Any]:
        return {
            "status": status,
            "cursor": cursor,
            "publisher_id": self._publisher_id,
            "topic": self._topic,
        }

    def _can_start_snapshot(self, arrived_at: int) -> bool:
        """Whether the oldest waiting request, which arrived when the stream
        was at `arrived_at`, can start now: at once when it shares the last
        export or gets a FAILED reply, otherwise once snapshot_min_interval
        seconds have passed since the last export."""
        if self._shadow is None:
            # A FAILED reply exports nothing.
            return True
        if self._shared_export_cursor(arrived_at) is not None:
            return True
        return time.monotonic() - self._last_export >= self._snapshot_min_interval

    def _shared_export_cursor(self, arrived_at: int) -> Optional[int]:
        """The last export's cursor if a request that arrived when the stream
        was at `arrived_at` may share it: the export then covers everything
        published before the request, as one taken at its arrival would."""
        if self._exported is not None and self._exported[0] >= arrived_at:
            return self._exported[0]
        return None

    def _release_export(self) -> None:
        """After a live batch, keep the last export only while a waiting
        request may still share it."""
        if self._exported is not None and not any(
            arrived_at <= self._exported[0]
            for _since, arrived_at in self._waiting_snapshots.values()
        ):
            self._exported = None

    def _shadow_status(self) -> SnapshotStatus:
        if self._shadow is None:
            return SnapshotStatus.FAILED
        return SnapshotStatus.OK

    def _snapshot_chunks(self, cursor: int, status: SnapshotStatus) -> _SnapshotChunks:
        """The chunks of a snapshot, packed as they are sent.

        Requests at the same cursor share one export. A reply that is not
        ``OK`` is one empty chunk.
        """
        pieces: list[bytes] = []
        if status == SnapshotStatus.OK:
            assert self._shadow is not None
            if self._exported is None or self._exported[0] != cursor:
                self._last_export = time.monotonic()
                self._exported = (cursor, self._shadow.export())
                self._snapshot_counters.time_export(
                    time.monotonic() - self._last_export
                )
            pieces = self._exported[1]
        return _SnapshotChunks(
            pieces=pieces,
            fields=self._snapshot_fields(cursor=cursor, status=status),
            ts=time.time(),
            rank=self._dp_rank,
            pack=self._pack,
        )

    @staticmethod
    def _snapshot_frames(state: _SnapshotState) -> tuple[tuple[bytes, ...], bool]:
        return state.batches[0], len(state.batches) == 1

    def _service_replay(self) -> None:
        """Advance bounded replay work without blocking live publication."""
        assert self._replay is not None

        # Read at the pending limit too: libzmq releases a closed peer only
        # when the socket is read, and a request past the limit waits here.
        if self._replay.poll(0, zmq.POLLIN):
            self._receive_replay_request()
        while (
            self._waiting_replays
            and len(self._pending_replays) < self.MAX_PENDING_REPLAYS
        ):
            client_id, (start_seq, since) = self._waiting_replays.popitem(last=False)
            if time.monotonic() - since >= self.REPLAY_IDLE_TIMEOUT:
                # Its reader has stopped waiting for it.
                logger.warning("Replay request of %r expired waiting", client_id)
                continue
            self._start_replay(client_id=client_id, start_seq=start_seq)
        self._send_pending(
            what="Replay",
            socket=self._replay,
            pending=self._pending_replays,
            frames_of=self._replay_frames,
        )

    def _replay_frames(self, state: _ReplayState) -> tuple[tuple[bytes, ...], bool]:
        if state.batches:
            seq, payload = state.batches[0]
            return (self._topic_bytes, seq.to_bytes(8, "big"), payload), False
        return (b"", self.END_SEQ, b""), True

    def _send_pending(
        self,
        what: str,
        socket: zmq.Socket,
        pending: OrderedDict[bytes, Any],
        frames_of: Callable[[Any], tuple[tuple[bytes, ...], bool]],
    ) -> None:
        """Send queued messages to their requesters, up to the send budget.

        ``frames_of(state)`` gives a request's next message and whether it is the last;
        ``what`` only names the requests in the log.
        """
        budget = self.REPLAY_SEND_BUDGET
        for _ in range(len(pending)):
            if budget == 0:
                break
            client_id, state = pending.popitem(last=False)
            if time.monotonic() - state.last_progress >= self.REPLAY_IDLE_TIMEOUT:
                logger.warning(
                    "%s expired without send progress for %r", what, client_id
                )
                continue

            while budget > 0:
                budget -= 1
                frames, last = frames_of(state)
                try:
                    socket.send_multipart((client_id, b"", *frames), flags=zmq.DONTWAIT)
                except zmq.Again:
                    # Keep the unsent message (including the terminal marker).
                    pending[client_id] = state
                    break
                except zmq.ZMQError as error:
                    logger.warning(
                        "Abandoning %s for %r: %s", what.lower(), client_id, error
                    )
                    break

                state.last_progress = time.monotonic()
                if last:
                    break  # The final message was accepted by the socket.
                state.batches.popleft()
            else:
                pending[client_id] = state

    def _receive_replay_request(self) -> None:
        assert self._replay is not None  # narrows type for mypy

        frame = self._replay.recv_multipart()
        if len(frame) != 3:
            logger.warning("Invalid replay request: %s", frame)
            return
        client_id, _, start_seq_bytes = frame
        if client_id in self._pending_replays or client_id in self._waiting_replays:
            # One replay at a time per connection.
            logger.debug("Ignoring a repeated replay request of %r", client_id)
            return
        if len(self._waiting_replays) >= self.MAX_WAITING_REPLAYS:
            logger.warning("Dropping a replay request of %r: too many wait", client_id)
            return
        # Started in arrival order once a slot is free.
        self._waiting_replays[client_id] = (
            int.from_bytes(start_seq_bytes, "big"),
            time.monotonic(),
        )

    def _start_replay(self, client_id: bytes, start_seq: int) -> None:
        # Pin this request's retained payloads while live events rotate the buffer.
        # Admission and idle limits bound the number and lifetime of snapshots.
        self._pending_replays[client_id] = _ReplayState(
            batches=deque((seq, buf) for seq, buf in self._buffer if seq >= start_seq),
            last_progress=time.monotonic(),
        )

    @staticmethod
    def offset_endpoint_port(
        endpoint: Optional[str], data_parallel_rank: int
    ) -> Optional[str]:
        """Helper function to offset the port in an endpoint by
            the data parallel rank.

        Args:
            endpoint: The endpoint string
                (e.g., "tcp://*:5557" or "inproc://cache")
            data_parallel_rank: The data parallel rank to offset by

        Returns:
            The endpoint with the port offset by data_parallel_rank
                or suffix appended
        """
        # Do nothing if input is None or data_parallel_rank is 0
        if not endpoint or data_parallel_rank == 0:
            return endpoint

        if "inproc" in endpoint or endpoint.startswith("ipc://"):
            return f"{endpoint}_dp{data_parallel_rank}"
        if "tcp" in endpoint:
            if endpoint and ":" in endpoint:
                # Get everything after the last colon (the port)
                last_colon_idx = endpoint.rfind(":")
                base_addr = endpoint[:last_colon_idx]
                base_port = int(endpoint[last_colon_idx + 1 :])
                new_port = base_port + data_parallel_rank
                return f"{base_addr}:{new_port}"
            return endpoint
        raise ValueError("Invalid endpoint: must contain 'inproc', 'ipc' or 'tcp'")


class KVEventsConfig(BaseModel):
    """Configuration for KV event publishing."""

    publisher: str = "null"
    """The publisher to use for publishing kv events. Can be "null", "zmq".
    """

    endpoint: str = "tcp://*:5557"
    """The zmq endpoint to use for publishing kv events.
    """

    bind: Optional[bool] = None
    """Bind (true) or connect (false) the PUB socket. When unset, infer from
    the endpoint as before. Use true to bind a concrete address such as loopback.
    """

    replay_endpoint: Optional[str] = None
    """The zmq endpoint to use for replaying kv events.
    """

    snapshot_endpoint: Optional[str] = None
    """The zmq endpoint that serves a snapshot of the current cache state."""

    snapshot_min_interval: float = DEFAULT_SNAPSHOT_MIN_INTERVAL
    """Seconds from one snapshot export to the next. A snapshot request at a
    newer cursor waits for the next export, which the requests waiting with it
    share, so a client that asks in a loop costs one export per interval. 0
    exports at every new cursor. A waiting request expires after 30 seconds,
    so the interval must be shorter.
    """

    snapshot_max_blocks: int = DEFAULT_SNAPSHOT_MAX_BLOCKS
    """Blocks the snapshot state may hold, a block in two media counted twice.
    Past it the publisher logs a warning once, drops the state and answers
    snapshot and cursor requests with FAILED until the engine restarts. A
    block costs scheduler memory that grows with the page size: roughly
    0.1 KB at page size 1, 0.2 to 0.3 KB at 16 and up to 2 KB at 256.
    """

    buffer_steps: int = 10_000
    """The number of steps to cache for replay endpoint. Will only save
    events from the last N steps for the replay endpoint.
    """

    hwm: int = 100_000
    """The zmq high water mark for the event publisher. After queueing N events,
    events will start dropping if the consumer is not keeping up.
    """

    max_queue_size: int = 100_000
    """The maximum number of events to queue while waiting for publishing.
    """

    topic: str = ""
    """The topic to use for the event publisher. Consumers can subscribe to
    this topic to receive events.
    """

    format: Literal["default", "dynamo"] = "default"
    """The event format. "default" is the SGLang format. "dynamo" is the format
    the Dynamo KV router reads: block hashes also depend on extra_key and
    cache_salt (see ``namespaced_block_hash``), and BlockStored has lora_name
    and, for requests with mm_routing_labels, mm_routing_spans.
    """

    @model_validator(mode="after")
    def _check_snapshot_format(self) -> "KVEventsConfig":
        # With a snapshot endpoint every batch carries a publisher id as a
        # fourth element, which Dynamo's positional decoder rejects.
        if self.format == "dynamo" and self.snapshot_endpoint is not None:
            raise ValueError(
                'snapshot_endpoint cannot be used with "format": "dynamo": '
                "it adds a publisher id to every batch, which the Dynamo "
                "decoder rejects"
            )
        return self

    @model_validator(mode="after")
    def _check_snapshot_min_interval(self) -> "KVEventsConfig":
        timeout = ZmqEventPublisher.REPLAY_IDLE_TIMEOUT
        if not 0 <= self.snapshot_min_interval < timeout:
            raise ValueError(
                f"snapshot_min_interval must be at least 0 and below {timeout:g} "
                "seconds, how long a snapshot request may wait"
            )
        return self

    @model_validator(mode="after")
    def _check_snapshot_max_blocks(self) -> "KVEventsConfig":
        if self.snapshot_max_blocks < 1:
            raise ValueError("snapshot_max_blocks must be at least 1")
        return self

    @classmethod
    def from_cli(cls, cli_value: str) -> "KVEventsConfig":
        """Parse the CLI value for the event publisher config."""
        return KVEventsConfig.model_validate_json(cli_value)


def uses_dynamo_format(kv_events_config: Optional[str]) -> bool:
    if not kv_events_config:
        return False
    return KVEventsConfig.from_cli(kv_events_config).format == "dynamo"


class EventPublisherFactory:
    _registry: dict[str, Callable[..., EventPublisher]] = {
        "null": NullEventPublisher,
        "zmq": ZmqEventPublisher,
    }

    @classmethod
    def register_publisher(cls, name: str, ctor: Callable[..., EventPublisher]) -> None:
        if name in cls._registry:
            raise KeyError(f"publisher '{name}' already registered")
        cls._registry[name] = ctor

    @classmethod
    def create(
        cls, config: Optional[str], attn_dp_rank: int = 0, local_relay: bool = False
    ) -> EventPublisher:
        """Create publisher from a config mapping. ``local_relay`` applies to the
        "zmq" publisher only."""
        if not config:
            return NullEventPublisher()
        config = KVEventsConfig.from_cli(config)
        config_dict = config.model_dump()
        # The cache event recorder uses the format. The publisher does not accept it.
        config_dict.pop("format")

        kind = config_dict.pop("publisher", "null")
        if kind == "null":
            return NullEventPublisher()
        if kind == "zmq":
            config_dict["local_relay"] = local_relay
        try:
            constructor = cls._registry[kind]
        except KeyError as exc:
            raise ValueError(f"Unknown event publisher '{kind}'") from exc
        return constructor(attn_dp_rank=attn_dp_rank, **config_dict)


def _encode_batch(
    pack: msgspec.msgpack.Encoder,
    ts: float,
    pieces: list[bytes],
    attn_dp_rank: Optional[int],
    publisher_id: Optional[bytes] = None,
) -> bytes:
    """msgpack bytes of a batch whose events are already encoded.

    Equal to encoding the ``KVEventBatch`` in one call: each piece goes in as
    a ``msgspec.Raw``. Events are encoded one by one so the same bytes serve
    the live frame and the snapshot. A given ``publisher_id`` follows as a
    fourth element.
    """
    events: list[Any] = [msgspec.Raw(piece) for piece in pieces]
    if publisher_id is None:
        return pack.encode(
            KVEventBatch(ts=ts, events=events, attn_dp_rank=attn_dp_rank)
        )
    return pack.encode(
        _KVEventBatchWithId(
            ts=ts, events=events, attn_dp_rank=attn_dp_rank, publisher_id=publisher_id
        )
    )
