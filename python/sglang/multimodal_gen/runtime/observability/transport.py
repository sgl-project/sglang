# SPDX-License-Identifier: Apache-2.0
"""Track generation requests pending in ZMQ transport to local replicas."""

from __future__ import annotations

import asyncio
import os
import tempfile
import uuid
from collections.abc import Iterable, Iterator
from contextlib import contextmanager, suppress
from typing import TYPE_CHECKING, Any

import zmq
import zmq.asyncio

from sglang.multimodal_gen.runtime.disaggregation.roles import RoleType
from sglang.multimodal_gen.runtime.ipc_array import is_local_endpoint
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

if TYPE_CHECKING:
    from prometheus_client import CollectorRegistry

logger = init_logger(__name__)

# Intentionally distinct from ipc_array's "sgldiffusion-request-" prefix so
# generated routing IDs are never mistaken for shared-memory scratch directories.
_TRANSPORT_ROUTING_ID_PREFIX = b"sgldiffusion-transport-"
_default_transport_gauge: Any | None = None


def _get_transport_gauge(registry: CollectorRegistry | None) -> Any:
    """Create the transport gauge lazily so PROMETHEUS_MULTIPROC_DIR is honored.

    When using the process-global default registry (registry is None), reuse a
    single Gauge instance so repeated FastAPI lifespans in the same process do
    not trigger duplicate timeseries registration errors.
    """
    global _default_transport_gauge
    from prometheus_client import Gauge

    if registry is not None:
        return Gauge(
            "sglang:diffusion_num_transport_reqs",
            "Generation requests sent to a local scheduler replica and not yet received.",
            ("role", "replica"),
            multiprocess_mode="mostrecent",
            registry=registry,
        )
    if _default_transport_gauge is None:
        _default_transport_gauge = Gauge(
            "sglang:diffusion_num_transport_reqs",
            "Generation requests sent to a local scheduler replica and not yet received.",
            ("role", "replica"),
            multiprocess_mode="mostrecent",
        )
    return _default_transport_gauge


def transport_endpoint(server_args: Any) -> str | None:
    """IPC endpoint where local replica drivers report received routing IDs."""
    if not getattr(server_args, "enable_metrics", False):
        return None
    if getattr(server_args, "disagg_role", None) != RoleType.MONOLITHIC:
        return None
    port = getattr(server_args, "port", None)
    if port is None:
        return None
    return f"ipc://{tempfile.gettempdir()}/sglang-diffusion-transport-{port}"


def make_transport_routing_id() -> bytes:
    """Mint a unique ZMQ routing ID when array_ipc_request does not provide one."""
    return _TRANSPORT_ROUTING_ID_PREFIX + uuid.uuid4().hex.encode("ascii")


class TransportTracker:
    """HTTP-server tracker for generation requests in ZMQ transport.

    All mutations happen on the HTTP server's single asyncio event loop.
    Tracking by routing ID makes discard() idempotent, so duplicate, late,
    or unknown receipt reports are no-ops and the gauge can never go negative.
    """

    def __init__(
        self,
        *,
        role: str,
        endpoints: Iterable[str] = (),
        registry: CollectorRegistry | None = None,
    ) -> None:
        self._role = role
        self._in_transport: dict[bytes, str] = {}
        self._counts: dict[str, int] = {}
        self.transport = _get_transport_gauge(registry)
        for endpoint in endpoints:
            if is_local_endpoint(endpoint):
                self._counts.setdefault(endpoint, 0)
                self._publish(endpoint)

    def _publish(self, endpoint: str) -> None:
        self.transport.labels(self._role, endpoint).set(self._counts.get(endpoint, 0))

    def add(self, routing_id: bytes, endpoint: str) -> bool:
        if not routing_id or not is_local_endpoint(endpoint):
            return False
        if routing_id in self._in_transport:
            return False
        self._in_transport[routing_id] = endpoint
        self._counts[endpoint] = self._counts.get(endpoint, 0) + 1
        self._publish(endpoint)
        return True

    def discard(self, routing_id: bytes) -> bool:
        endpoint = self._in_transport.pop(routing_id, None)
        if endpoint is None:
            return False
        self._counts[endpoint] = max(0, self._counts.get(endpoint, 1) - 1)
        self._publish(endpoint)
        return True

    @contextmanager
    def track(self, endpoint: str, routing_id: bytes | None) -> Iterator[None]:
        if not routing_id or not is_local_endpoint(endpoint):
            yield
            return
        added = self.add(routing_id, endpoint)
        try:
            yield
        finally:
            if added:
                self.discard(routing_id)

    def reset(self) -> None:
        self._in_transport.clear()
        for endpoint in self._counts:
            self._counts[endpoint] = 0
            self._publish(endpoint)


class TransportTrackingHandle:
    """Owns the HTTP-server transport tracker, listener task, and IPC socket."""

    def __init__(
        self,
        *,
        tracker: TransportTracker,
        client: Any,
        context: zmq.asyncio.Context,
        socket: zmq.asyncio.Socket,
        endpoint: str,
    ) -> None:
        self.tracker = tracker
        self._client = client
        self._context = context
        self._socket = socket
        self._endpoint = endpoint
        self._cleaned_up = False
        self.task = asyncio.create_task(self._run_listener())

    def _cleanup_socket(self) -> None:
        if self._cleaned_up:
            return
        self._cleaned_up = True
        self._socket.close(linger=0)
        self._context.destroy(linger=0)
        if self._endpoint.startswith("ipc://"):
            with suppress(FileNotFoundError):
                os.unlink(self._endpoint.removeprefix("ipc://"))

    async def _run_listener(self) -> None:
        try:
            while True:
                try:
                    frames = await self._socket.recv_multipart()
                except zmq.ZMQError as e:
                    logger.warning(
                        "Transport metrics listener stopped on %s: %s",
                        self._endpoint,
                        e,
                    )
                    return
                for routing_id in frames:
                    self.tracker.discard(routing_id)
        finally:
            self._cleanup_socket()

    async def close(self) -> None:
        self._client.set_transport_tracker(None)
        self.task.cancel()
        with suppress(asyncio.CancelledError):
            await self.task
        self._cleanup_socket()
        self.tracker.reset()


def start_transport_tracking(
    server_args: Any,
    client: Any,
    *,
    registry: CollectorRegistry | None = None,
    endpoint: str | None = None,
) -> TransportTrackingHandle | None:
    """Bind the IPC PULL socket and enable transport tracking for local replicas.

    Returns None without publishing a gauge if metrics are disabled, the
    topology is unsupported, no replica is local, or the IPC bind fails.
    """
    resolved_endpoint = (
        endpoint if endpoint is not None else transport_endpoint(server_args)
    )
    if resolved_endpoint is None:
        return None
    local_endpoints = [
        ep
        for ep in getattr(server_args, "scheduler_endpoints", ())
        if is_local_endpoint(ep)
    ]
    if not local_endpoints:
        return None

    context = zmq.asyncio.Context()
    socket = context.socket(zmq.PULL)
    socket.setsockopt(zmq.LINGER, 0)
    try:
        socket.bind(resolved_endpoint)
    except zmq.ZMQError as e:
        logger.warning(
            "Failed to bind transport metrics endpoint %s, transport tracking disabled: %s",
            resolved_endpoint,
            e,
        )
        socket.close(linger=0)
        context.destroy(linger=0)
        return None

    # Publish the gauge only after the listener socket is bound and healthy.
    try:
        tracker = TransportTracker(
            role=server_args.disagg_role.value,
            endpoints=local_endpoints,
            registry=registry,
        )
        client.set_transport_tracker(tracker)
        return TransportTrackingHandle(
            tracker=tracker,
            client=client,
            context=context,
            socket=socket,
            endpoint=resolved_endpoint,
        )
    except Exception:
        client.set_transport_tracker(None)
        socket.close(linger=0)
        context.destroy(linger=0)
        if resolved_endpoint.startswith("ipc://"):
            with suppress(FileNotFoundError):
                os.unlink(resolved_endpoint.removeprefix("ipc://"))
        raise


class TransportReporter:
    """Replica driver side: reports received ZMQ routing IDs to the HTTP server."""

    def __init__(self, context: zmq.Context, endpoint: str) -> None:
        self._socket = context.socket(zmq.PUSH)
        self._socket.setsockopt(zmq.SNDHWM, 1000)
        self._socket.setsockopt(zmq.LINGER, 0)
        # Drop instead of queueing while the HTTP server is not connected.
        self._socket.setsockopt(zmq.IMMEDIATE, 1)
        self._socket.connect(endpoint)
        self._warned = False

    def report_received(self, identities: Iterable[bytes]) -> None:
        frames = list(dict.fromkeys(ident for ident in identities if ident))
        if not frames:
            return
        try:
            self._socket.send_multipart(frames, flags=zmq.NOBLOCK)
        except zmq.Again:
            pass
        except zmq.ZMQError as e:
            if not self._warned:
                self._warned = True
                logger.warning("Failed to send transport receipt update: %s", e)

    def close(self) -> None:
        self._socket.close(linger=0)


def init_transport_reporter(
    context: zmq.Context, server_args: Any
) -> TransportReporter | None:
    """Replica driver: connect transport reporter when metrics are enabled."""
    endpoint = transport_endpoint(server_args)
    if endpoint is None:
        return None
    try:
        return TransportReporter(context=context, endpoint=endpoint)
    except zmq.ZMQError as e:
        logger.warning(
            "Failed to connect transport metrics endpoint %s, transport reporting disabled: %s",
            endpoint,
            e,
        )
        return None
