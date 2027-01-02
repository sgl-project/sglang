"""Per-scheduler load reporting for load-aware routers.

Each scheduler publishes a periodic `LoadStat` gauge on its own ZMQ PUB
socket so out-of-process load-aware routers can route on real queue depth
instead of a router-side in-flight counter. The in-deployment counterpart
lives in `sglang.srt.managers.load_snapshot` (SHM / PUSH to node 0), which a router
that only knows the worker URL cannot subscribe to; the port is instead
advertised via `/server_info` (`runtime_context.describe_kv_events_publisher`).
The payload is a compact tagged subset of `LoadSnapshot` so the wire
contract stays fixed as the snapshot grows.

Framing is the KV-event socket's, so one subscriber loop handles both:
``[b"load", big-endian i64 seq, msgpack LoadStat]``. The transport is a
plain synchronous PUB socket (a send just enqueues to ZMQ's IO thread) —
no background thread or replay buffer, which a gauge does not need.

Opt-in via `--load-publish-endpoint` (`auto` to pack after the KV range, or
an explicit address); off by default so an upgrade never reserves a port a
co-hosted neighbor's KV publisher binds. The port comes from
`resolve_load_pub_range` (the same function `/server_info` advertises with,
so the two cannot drift). With `auto`, a worker's ZMQ footprint is
`2 * num_dp_ranks` ports after its KV base (`2 * num_dp_ranks + 1` with the
conventional adjacent replay), so co-hosted workers must space their KV
bases that far apart or move the range with an explicit address.
"""

from __future__ import annotations

import atexit
import logging
import time
from itertools import count
from typing import TYPE_CHECKING, Callable, Optional

import msgspec
import zmq

from sglang.srt.disaggregation.kv_events import (
    LOAD_TOPIC,
    KVEventsConfig,
    is_kv_publisher_rank,
    resolve_load_pub_range,
    select_kv_publisher_dp_rank,
)
from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils.network import NetworkAddress, is_zmq_endpoint_ipv6

if TYPE_CHECKING:
    from sglang.srt.managers.load_snapshot import LoadSnapshot

logger = logging.getLogger(__name__)

# Default call throttle (overridden with the DP-snapshot interval so the two
# sinks fire in phase). Publish at most once per this many calls unless force.
LOAD_PUBLISH_INTERVAL = 5

# An unchanged stat is re-sent at most this often; a changed one always goes
# out immediately, so transitions are never delayed. Bounds the send rate on
# the idle spin loop (on_idle force-publishes every iteration).
LOAD_PUBLISH_HEARTBEAT_S = 1.0

# Small HWM: load is a gauge, so shedding at a full pipe loses readings the
# next heartbeat supersedes. ZMQ_CONFLATE (true newest-wins) is unusable — it
# keeps a single frame, breaking the 3-frame framing — so a bounded backlog
# is the closest fit.
LOAD_PUB_HWM = 8

_encoder = msgspec.msgpack.Encoder()


class LoadStat(
    msgspec.Struct,
    array_like=True,  # type: ignore[call-arg]
    # No omit_defaults: it may trim trailing defaults, shortening a shape the
    # router decodes positionally.
    gc=False,  # type: ignore[call-arg]
    tag=True,  # type: ignore[call-arg]
):
    """Per-scheduler runtime load snapshot.

    Wire shape (tag + array_like): ``["LoadStat", num_running_reqs,
    num_waiting_reqs, num_tokens, max_total_num_tokens, attn_dp_rank,
    num_waiting_uncached_tokens, num_total_tokens, max_running_requests,
    total_prefill_uncached_tokens, total_prefill_busy_us]``.

    The first six positions are the #34608-compatible prefix. Current routers
    ignore appended fields, so extending the payload preserves compatibility.
    """

    num_running_reqs: int
    num_waiting_reqs: int
    num_tokens: int  # KV tokens in use
    max_total_num_tokens: int  # KV capacity; 0 when unknown
    # attn_dp_rank under DP attention, else the plain dp_rank; informational
    # only (the router keys by socket rank). Name follows EventBatch's.
    attn_dp_rank: Optional[int] = None
    num_waiting_uncached_tokens: int = 0  # Uncached prompt tokens awaiting prefill
    num_total_tokens: int = 0  # KV tokens in use plus queued request tokens
    max_running_requests: int = 0  # Scheduler running-request limit
    total_prefill_uncached_tokens: int = 0  # Cumulative uncached prefill tokens
    total_prefill_busy_us: int = 0  # Cumulative prefill step time in microseconds
    num_waiting_prefetch_tokens: int = 0  # L3 tokens queued/running in prefetch
    total_prefetch_tokens: int = 0  # Cumulative L3 tokens loaded via prefetch
    total_prefetch_busy_us: int = 0  # Cumulative L3 prefetch transfer time in us
    total_prefill_steps: int = 0  # Cumulative prefill forward steps
    total_decode_steps: int = 0  # Cumulative decode forward steps
    total_decode_busy_us: int = 0  # Cumulative decode step time in us
    total_prefetch_reqs: int = 0  # Cumulative L3 prefetch requests completed


def _open_pub_socket(endpoint: str) -> zmq.Socket:
    """Bind the load PUB socket. Module-level so tests can stub the one side
    effect while exercising the real gating and port derivation. Not
    get_zmq_socket: that sets SNDHWM=0, defeating LOAD_PUB_HWM."""
    sock = zmq.Context.instance().socket(zmq.PUB)
    try:
        sock.set_hwm(LOAD_PUB_HWM)
        sock.setsockopt(zmq.LINGER, 0)
        if is_zmq_endpoint_ipv6(endpoint):
            sock.setsockopt(zmq.IPV6, 1)
        sock.bind(endpoint)
    except Exception:
        sock.close()  # don't leak the handle on the shared context
        raise
    return sock


class SchedulerLoadPublisher:
    """Owns one scheduler's dedicated load PUB socket and the throttled,
    best-effort `publish_load_stat` path.

    Enabled on the same condition as KV-event publishing
    (`is_kv_publisher_rank`), keyed per rank like it
    (`select_kv_publisher_dp_rank`) so pure-DP replicas don't collide. Stays
    a no-op (`_socket is None`) when disabled or no range is resolvable.
    """

    def __init__(
        self,
        *,
        kv_events_config: Optional[str],
        load_publish_endpoint: Optional[str] = None,
        publish_interval: int = LOAD_PUBLISH_INTERVAL,
    ) -> None:
        # _socket is None == disabled: every early return below leaves it so,
        # and publish_load_stat then skips the snapshot entirely.
        self._socket: Optional[zmq.Socket] = None
        self._rank = 0
        self._seq = count()
        self._publish_counter = 0
        self._publish_interval = max(1, publish_interval)
        # Last sent counts + timestamp, driving the dedup/heartbeat.
        self._last_counts: Optional[tuple] = None
        self._last_publish_ts = 0.0
        self._publish_failed = False
        if not is_kv_publisher_rank(kv_events_config):
            return
        try:
            cfg = KVEventsConfig.from_cli(kv_events_config)
        except Exception:
            # Malformed config: the KV publisher would fail too; stay a no-op.
            return
        if cfg.publisher == "null" or not cfg.endpoint:
            # KV publishing off. Silent: an opted-in server already failed in
            # check_load_publish_args, so reaching here means load publishing
            # wasn't requested (this runs before the resolver sees the mode).
            return
        # Same resolver /server_info advertises with, so a router never
        # subscribes to a range this declines — except a runtime bind failure
        # below, which the advertisement can't retract (router sees silence).
        resolved, reason = resolve_load_pub_range(
            kv_endpoint=cfg.endpoint,
            replay_endpoint=cfg.replay_endpoint,
            snapshot_endpoint=cfg.snapshot_endpoint,
            dp_size=get_parallel().num_dp_ranks,
            load_publish_endpoint=load_publish_endpoint,
        )
        if resolved is None:
            if reason:
                logger.warning("load-publisher disabled: %s", reason)
            return
        host, base = resolved
        parallel = get_parallel()
        self._rank = select_kv_publisher_dp_rank(
            parallel.attn_dp_size, parallel.attn_dp_rank, parallel.dp_rank
        )
        endpoint = NetworkAddress(host, base + self._rank).to_tcp()
        try:
            self._socket = _open_pub_socket(endpoint)
            # No scheduler shutdown hook to close() from; LINGER=0 keeps a
            # hard exit safe. (The KV-event publisher cleans up the same way.)
            atexit.register(self.close)
        except Exception:
            # Best-effort: a bind failure must not take down startup.
            logger.warning(
                "load-publisher disabled: failed to bind the load socket at "
                "%r; /server_info advertises this range but nothing is "
                "listening on it",
                endpoint,
                exc_info=True,
            )

    @property
    def enable(self) -> bool:
        """True when a real load PUB socket is bound."""
        return self._socket is not None

    def publish_load_stat(
        self,
        load_provider: Callable[[], LoadSnapshot],
        force: bool = False,
        snapshot: Optional[LoadSnapshot] = None,
    ) -> Optional[LoadSnapshot]:
        """Publish a load snapshot, throttled to `publish_interval` calls
        unless `force`; an unchanged stat is re-sent at most once per
        [`LOAD_PUBLISH_HEARTBEAT_S`], a changed one always immediately.

        `load_provider` reads live scheduler state
        (`SchedulerLoadInquirer.get_loads`), used over metrics stats which
        are only populated under `--enable-metrics`. Skipped when the caller
        passes `snapshot` (one it already computed for the DP-balancing sink
        this cycle). Returns the `LoadSnapshot` used or sampled (or `snapshot`
        if disabled/throttled) so downstream sinks can reuse it without
        re-walking the scheduler queues.

        Best-effort: never crashes the loop (routers fall back to their own
        counter).
        """
        if self._socket is None:
            return snapshot

        self._publish_counter += 1
        if not force and self._publish_counter < self._publish_interval:
            return snapshot
        # Reset where the throttle passes, not on send: a dedup hit or
        # provider failure would otherwise leave it saturated, silently
        # disengaging the throttle onto the O(queue) provider every step.
        self._publish_counter = 0

        now = time.monotonic()
        load = snapshot
        try:
            if load is None:
                load = load_provider()
            decode_steps = int(load.decode_moments[0]) if load.decode_moments else 0
            decode_busy_us = int(load.decode_moments[2]) if load.decode_moments else 0
            counts = (
                load.num_running_reqs,
                load.num_waiting_reqs,
                load.num_used_tokens,
                load.max_total_num_tokens,
                load.num_waiting_uncached_tokens,
                load.num_total_tokens,
                load.max_running_requests,
                load.total_prefill_uncached_tokens,
                load.total_prefill_busy_us,
                load.num_waiting_prefetch_tokens,
                load.total_prefetch_tokens,
                load.total_prefetch_busy_us,
                load.total_prefill_steps,
                decode_steps,
                decode_busy_us,
                load.total_prefetch_reqs,
            )
            if (
                counts == self._last_counts
                and now - self._last_publish_ts < LOAD_PUBLISH_HEARTBEAT_S
            ):
                return load
            payload = _encoder.encode(LoadStat(*counts[:4], self._rank, *counts[4:]))
            seq = next(self._seq).to_bytes(8, "big")
            # PUB never blocks — it sheds at HWM. A silently dropped reading is
            # superseded by the next heartbeat.
            self._socket.send_multipart((LOAD_TOPIC.encode(), seq, payload))
            self._last_counts = counts
            self._last_publish_ts = now
            self._publish_failed = False
            return load
        except Exception:
            # Never crash the scheduler loop over a routing hint; log once per
            # failure episode (this runs every loop, so don't flood).
            if not self._publish_failed:
                self._publish_failed = True
                logger.warning(
                    "load-publisher: publish failed; routers fall back to "
                    "their in-flight load signal",
                    exc_info=True,
                )
            return load

    def close(self) -> None:
        if self._socket is not None:
            self._socket.close()
            self._socket = None
