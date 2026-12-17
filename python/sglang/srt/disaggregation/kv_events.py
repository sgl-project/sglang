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
import sys
import tempfile
import threading
import time
from abc import ABC, abstractmethod
from collections import OrderedDict, deque
from itertools import count
from queue import Queue
from typing import Any, Callable, Literal, Optional, Union

import msgspec
import zmq
from pydantic import BaseModel

from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils.network import NetworkAddress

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
) -> tuple[Optional[tuple[str, int]], Optional[str]]:
    """``((host, base), reason)`` for the load PUB range — exactly one is None.

    Rank ``r`` binds ``base + r`` and ``/server_info`` advertises ``base``.
    Single source of truth for both the bind (`SchedulerLoadPublisher`) and
    the advertisement (`describe_kv_events_publisher`), so they cannot drift.

    Opt-in via ``--load-publish-endpoint``: unset (or ``off``) disables it, so
    an upgrade never reserves a port a co-hosted neighbor's KV publisher would
    bind. ``auto`` packs the range after the KV-event range, bumping past an
    overlapping replay ROUTER range (with the conventional replay = kv + 1,
    always); an explicit ``tcp://`` address sets it outright.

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
        replay_base = parse_tcp_port(replay_endpoint)
        if (
            replay_base is not None
            and base < replay_base + dp_size
            and replay_base < base + dp_size
        ):
            # Overlap implies kv < replay < kv + 2*dp_size, so packing after
            # the replay range also clears the KV range.
            base = replay_base + dp_size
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
        for port in (parse_tcp_port(kv_endpoint), parse_tcp_port(replay_endpoint)):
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

    ``EventBatch`` stays a positional array ``[ts, events, attn_dp_rank]``.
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


class EncodedKVEvents(msgspec.Struct, frozen=True):
    """KV cache events already encoded as msgspec encodes them: the
    concatenated elements of ``KVEventBatch.events``."""

    count: int
    data: bytes


def _msgpack_array_header(length: int) -> bytes:
    if length < 16:
        return bytes((0x90 | length,))
    if length < 1 << 16:
        return b"\xdc" + length.to_bytes(2, "big")
    return b"\xdd" + length.to_bytes(4, "big")


def encode_kv_event_batch(
    *, ts: float, events: EncodedKVEvents, attn_dp_rank: Optional[int]
) -> bytes:
    """The bytes msgspec encodes for ``KVEventBatch(ts, events, attn_dp_rank)``."""
    # EventBatch is array_like: [ts, events, attn_dp_rank].
    return b"".join(
        (
            b"\x93",
            msgspec.msgpack.encode(ts),
            _msgpack_array_header(events.count),
            events.data,
            msgspec.msgpack.encode(attn_dp_rank),
        )
    )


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

    def publish_encoded(self, *, ts: float, events: EncodedKVEvents) -> None:
        """Publish a ``KVEventBatch`` whose events are already encoded.

        The default decodes them for ``publish``; the ZMQ publishers send the
        bytes as they are.
        """
        decoded = msgspec.msgpack.decode(
            encode_kv_event_batch(ts=ts, events=events, attn_dp_rank=None),
            type=KVEventBatch,
        )
        self.publish(decoded)

    @abstractmethod
    def shutdown(self) -> None:
        """Shutdown the publisher."""

    def describe_local_source(
        self, block_size: int, advertise_host: Optional[str] = None
    ) -> Optional[dict[str, Any]]:
        """Describe a source accessible to a separate local process, if any."""
        return None

    def local_relay_endpoint(self) -> Optional[str]:
        """The private socket the embedded Rust server relays, if any."""
        return None


class NullEventPublisher(EventPublisher):
    """No-op implementation (default when disabled)."""

    def publish(self, events) -> None:
        return

    def publish_encoded(self, *, ts: float, events: EncodedKVEvents) -> None:
        return

    def shutdown(self) -> None:
        return


def _should_bind(*, endpoint: str, bind: Optional[bool]) -> bool:
    # Default heuristic: bind if wildcard / * present, else connect.
    # bind stable, connect volatile convention.
    # ``0.0.0.0`` is the IPv4 bind-all wildcard alongside ``*``
    # and ``::``; ``/server_info`` advertises it as a wildcard,
    # so the publisher must bind it for the advertised endpoint
    # to actually be listening.
    if bind is not None:
        return bind
    return (
        "*" in endpoint
        or "::" in endpoint
        or "0.0.0.0" in endpoint
        or endpoint.startswith("ipc://")
        or endpoint.startswith("inproc://")
    )


def _describe_local_source(
    *,
    dp_rank: int,
    pub_endpoint: Optional[str],
    replay_endpoint: Optional[str],
    topic: str,
    block_size: int,
    advertise_host: Optional[str],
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

    endpoint = local_endpoint(pub_endpoint)
    if endpoint is None:
        return None
    source = {
        "dp_rank": dp_rank,
        "endpoint": endpoint,
        "topic": topic,
        "block_size": block_size,
    }
    replay_endpoint = local_endpoint(replay_endpoint)
    if replay_endpoint is not None:
        source["replay_endpoint"] = replay_endpoint
    return source


class _ReplayState(msgspec.Struct):
    batches: deque[tuple[int, bytes]]
    last_progress: float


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
    buffer_steps:
        Number of past batches to keep for replay.
    hwm:
        ZeroMQ high-water-mark for PUB socket.
    max_queue_size:
        Maximum number of events to buffer in memory.
    topic:
        Topic to publish events to.
    bind:
        Whether to bind the PUB socket. When unset, preserve the endpoint-based
        heuristic: bind wildcard, IPC and inproc addresses; connect otherwise.
    local_relay:
        Also bind the PUB socket on a private ``ipc://`` address, which the
        embedded Rust server serves over gRPC.
    """

    SHUTDOWN_TIMEOUT: float = 1.0
    END_SEQ = (-1).to_bytes(8, "big", signed=True)
    MAX_PENDING_REPLAYS = 16
    REPLAY_SEND_BUDGET = 256
    REPLAY_IDLE_TIMEOUT = 30.0

    def __init__(
        self,
        attn_dp_rank: int,
        endpoint: str = "tcp://*:5557",
        replay_endpoint: Optional[str] = None,
        buffer_steps: int = 10_000,
        hwm: int = 100_000,
        max_queue_size: int = 100_000,
        topic: str = "",
        bind: Optional[bool] = None,
        local_relay: bool = False,
    ) -> None:
        # Storage
        # An EventBatch, or the bytes of one from publish_encoded.
        self._event_queue = Queue[Union[EventBatch, bytes, None]](
            maxsize=max_queue_size
        )
        self._buffer = deque[tuple[int, bytes]](maxlen=buffer_steps)
        self._pending_replays: OrderedDict[bytes, _ReplayState] = OrderedDict()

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
        self._hwm = hwm
        self._local_relay = local_relay
        self._relay_endpoint: Optional[str] = None
        self._relay_dir: Optional[str] = None
        self._socket_setup()

        # Payload
        self._seq_gen = count()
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

    def publish_encoded(self, *, ts: float, events: EncodedKVEvents) -> None:
        if not self._running:
            raise RuntimeError("Publisher is closed")
        self._event_queue.put(
            encode_kv_event_batch(ts=ts, events=events, attn_dp_rank=self._dp_rank)
        )

    def describe_local_source(
        self, block_size: int, advertise_host: Optional[str] = None
    ) -> Optional[dict[str, Any]]:
        return _describe_local_source(
            dp_rank=self._dp_rank,
            pub_endpoint=self._local_pub_endpoint,
            replay_endpoint=self._local_replay_endpoint,
            topic=self._topic_bytes.decode("utf-8"),
            block_size=block_size,
            advertise_host=advertise_host,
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
            if _should_bind(endpoint=self._endpoint, bind=self._bind):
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
            logger.debug(
                f"ZmqEventPublisher socket replay_endpoint bind to {self._replay_endpoint}"
            )
            self._replay.bind(self._replay_endpoint)
            self._local_replay_endpoint = self._bound_endpoint(self._replay)

        # After the user's endpoint, whose bound address is read above.
        if self._local_relay:
            self._bind_relay()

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

            # --- main queue (critical) ---------------------------------
            try:
                event = self._event_queue.get(timeout=0.1)
                if event is None:
                    break  # Sentinel received, exit thread
            except queue.Empty:
                continue

            try:
                seq = next(self._seq_gen)

                payload = (
                    event if isinstance(event, bytes) else self._pack.encode(event)
                )
                seq_bytes = seq.to_bytes(8, "big")
                self._pub.send_multipart((self._topic_bytes, seq_bytes, payload))

                self._buffer.append((seq, payload))
                self._event_queue.task_done()

            except Exception as e:
                # Publishing failed;  back-off a bit to avoid a tight error loop
                logger.exception("Error in publisher thread: %s", e)
                time.sleep(0.1)

    def _service_replay(self) -> None:
        """Advance bounded replay work without blocking live publication."""
        assert self._replay is not None

        if len(self._pending_replays) < self.MAX_PENDING_REPLAYS and self._replay.poll(
            0, zmq.POLLIN
        ):
            self._receive_replay_request()

        budget = self.REPLAY_SEND_BUDGET
        for _ in range(len(self._pending_replays)):
            if budget == 0:
                break
            client_id, state = self._pending_replays.popitem(last=False)
            if time.monotonic() - state.last_progress >= self.REPLAY_IDLE_TIMEOUT:
                logger.warning("Replay expired without send progress for %r", client_id)
                continue

            while budget > 0:
                budget -= 1
                if state.batches:
                    seq, payload = state.batches[0]
                    seq_bytes = seq.to_bytes(8, "big")
                else:
                    seq_bytes, payload = self.END_SEQ, b""
                try:
                    self._replay.send_multipart(
                        (
                            client_id,
                            b"",
                            self._topic_bytes if state.batches else b"",
                            seq_bytes,
                            payload,
                        ),
                        flags=zmq.DONTWAIT,
                    )
                except zmq.Again:
                    # Keep the unsent batch (including the terminal marker).
                    self._pending_replays[client_id] = state
                    break
                except zmq.ZMQError as error:
                    logger.warning("Abandoning replay for %r: %s", client_id, error)
                    break

                state.last_progress = time.monotonic()
                if not state.batches:
                    break  # The terminal marker was accepted by the socket.
                state.batches.popleft()
            else:
                self._pending_replays[client_id] = state

    def _receive_replay_request(self) -> None:
        assert self._replay is not None  # narrows type for mypy

        frame = self._replay.recv_multipart()
        if len(frame) != 3:
            logger.warning("Invalid replay request: %s", frame)
            return
        client_id, _, start_seq_bytes = frame
        start_seq = int.from_bytes(start_seq_bytes, "big")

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


def _rust_publisher_can_bind(endpoint: Optional[str]) -> bool:
    """Whether the Rust publisher binds this address as pyzmq would: it has no
    inproc or abstract-namespace ipc transport, and takes a tcp host as written
    instead of resolving a name."""
    if endpoint is None:
        return True
    if endpoint.startswith("ipc://"):
        return not endpoint.startswith("ipc://@")
    if not endpoint.startswith("tcp://"):
        return False
    try:
        host = NetworkAddress.parse(endpoint[len("tcp://") :]).host
    except ValueError:
        return False
    if host in _BIND_WILDCARD_HOSTS:
        return True
    try:
        ipaddress.ip_address(host)
    except ValueError:
        return False
    return True


def _rust_publisher_fallback_reason(
    *, endpoint: str, replay_endpoint: Optional[str], bind: Optional[bool]
) -> Optional[str]:
    if sys.platform != "linux":
        return "the Rust KV event publisher supports Linux only"
    for address in (endpoint, replay_endpoint):
        if not _rust_publisher_can_bind(address):
            return f"the Rust KV event publisher cannot bind {address!r}"
    if not _should_bind(endpoint=endpoint, bind=bind):
        return "the Rust KV event publisher binds and cannot connect"
    return None


def _absolute_ipc_endpoint(endpoint: Optional[str]) -> Optional[str]:
    # A separate process resolves an advertised path from its own directory.
    if endpoint is None or not endpoint.startswith("ipc://"):
        return endpoint
    return f"ipc://{os.path.abspath(endpoint[len('ipc://') :])}"


class RustZmqEventPublisher(EventPublisher):
    """ZmqEventPublisher with the queue, sockets and replay buffer in Rust.

    The wire format, sequence numbers and replay protocol are the same, and
    ``publish`` waits while the queue is full. The pure-Rust ZeroMQ sockets
    differ from libzmq: ``hwm`` bounds one queue shared by all subscribers, and
    a subscriber or replay reader that holds up a send for a second is
    dropped; a subscriber reconnects and repairs the gap through replay.
    """

    def __init__(
        self,
        attn_dp_rank: int,
        endpoint: str = "tcp://*:5557",
        replay_endpoint: Optional[str] = None,
        buffer_steps: int = 10_000,
        hwm: int = 100_000,
        max_queue_size: int = 100_000,
        topic: str = "",
        bind: Optional[bool] = None,
        local_relay: bool = False,
    ) -> None:
        native = _load_kv_events_extension()
        self._dp_rank = attn_dp_rank
        self._topic = topic
        self._encoder = msgspec.msgpack.Encoder()
        # Same private 0700 directory as ZmqEventPublisher._bind_relay.
        self._relay_dir: Optional[str] = None
        relay_endpoint = None
        if local_relay:
            try:
                self._relay_dir = tempfile.mkdtemp(prefix="sglang-kv-events-")
                relay_endpoint = f"ipc://{os.path.join(self._relay_dir, 'relay')}"
            except OSError as error:
                logger.warning(
                    "KV events are not served on the gRPC port: "
                    "cannot create the relay socket directory: %s",
                    error,
                )
        offset = ZmqEventPublisher.offset_endpoint_port
        try:
            self._publisher = native.Publisher(
                endpoint=_absolute_ipc_endpoint(offset(endpoint, attn_dp_rank)),
                replay_endpoint=_absolute_ipc_endpoint(
                    offset(replay_endpoint, attn_dp_rank)
                ),
                relay_endpoint=relay_endpoint,
                topic=topic,
                buffer_steps=max(buffer_steps, 0),
                # Queue(maxsize<=0) and a 0 high-water mark are unbounded.
                max_queue_size=max(max_queue_size, 0),
                hwm=max(hwm, 0),
            )
        except BaseException:
            self._remove_relay_dir()
            raise
        if self._publisher.local_relay_endpoint is None:
            self._remove_relay_dir()
        atexit.register(self.shutdown)

    def publish(self, events: EventBatch) -> None:
        if events.attn_dp_rank is None:
            events.attn_dp_rank = self._dp_rank
        self._publisher.publish(self._encoder.encode(events))

    def publish_encoded(self, *, ts: float, events: EncodedKVEvents) -> None:
        self._publisher.publish(
            encode_kv_event_batch(ts=ts, events=events, attn_dp_rank=self._dp_rank)
        )

    def describe_local_source(
        self, block_size: int, advertise_host: Optional[str] = None
    ) -> Optional[dict[str, Any]]:
        return _describe_local_source(
            dp_rank=self._dp_rank,
            pub_endpoint=self._publisher.local_pub_endpoint,
            replay_endpoint=self._publisher.local_replay_endpoint,
            topic=self._topic,
            block_size=block_size,
            advertise_host=advertise_host,
        )

    def local_relay_endpoint(self) -> Optional[str]:
        return self._publisher.local_relay_endpoint

    def shutdown(self) -> None:
        self._publisher.shutdown()
        self._remove_relay_dir()

    def _remove_relay_dir(self) -> None:
        if self._relay_dir is not None:
            shutil.rmtree(self._relay_dir, ignore_errors=True)
            self._relay_dir = None


def _load_kv_events_extension():
    from sglang.srt.rust_extensions import load_rust_extension

    return load_rust_extension("sglang.srt.rust_extensions._kv_events")


def _zmq_publisher_class(
    *, endpoint: str, replay_endpoint: Optional[str], bind: Optional[bool]
) -> Callable[..., EventPublisher]:
    """Resolve SGLANG_KV_EVENT_PUBLISHER_BACKEND for the "zmq" publisher."""
    backend = envs.SGLANG_KV_EVENT_PUBLISHER_BACKEND.get()
    if backend == "python":
        return ZmqEventPublisher
    if backend != "rust":
        raise ValueError(
            f"Unknown SGLANG_KV_EVENT_PUBLISHER_BACKEND {backend!r}; "
            "expected 'python' or 'rust'"
        )
    reason = _rust_publisher_fallback_reason(
        endpoint=endpoint, replay_endpoint=replay_endpoint, bind=bind
    )
    if reason is None:
        try:
            _load_kv_events_extension()
        except (ImportError, OSError, RuntimeError) as error:
            reason = f"the Rust KV event publisher is unavailable ({error})"
    if reason is not None:
        logger.warning("Using the Python KV event publisher: %s", reason)
        return ZmqEventPublisher
    return RustZmqEventPublisher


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
        if constructor is ZmqEventPublisher:
            constructor = _zmq_publisher_class(
                endpoint=config_dict["endpoint"],
                replay_endpoint=config_dict["replay_endpoint"],
                bind=config_dict["bind"],
            )
        return constructor(attn_dp_rank=attn_dp_rank, **config_dict)
