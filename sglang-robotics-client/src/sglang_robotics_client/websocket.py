# SPDX-License-Identifier: Apache-2.0
"""WebSocket clients for ``/v1/actions/realtime`` and ``/openpi/policy``.

The server handles one request at a time per connection (receive, infer,
send) and sends a metadata frame first on connect. So each client allows one
request in flight, and a request timeout closes the socket: the server keeps
computing, and its late reply would otherwise be read as the next one.

Requests are never retried. After a connection is lost, the next ``infer``
reconnects and sends the new observation.
"""

from __future__ import annotations

from collections.abc import Mapping
from types import TracebackType
from typing import Literal

from sglang_robotics_client.metadata import PolicyMetadata
from sglang_robotics_client.models import (
    ActionResult,
    Observation,
    Parameters,
    RuntimeOptions,
)

# realtime: envelope replies with server_timing; openpi: OpenPI drop-in, raw replies.
Endpoint = Literal["realtime", "openpi"]


class WebSocketActionClient:
    """Blocking WebSocket client (``websockets.sync``). Not thread-safe; one owner."""

    def __init__(
        self,
        base_url: str,
        *,
        endpoint: Endpoint = "realtime",
        timeout: float | None = 60.0,
        headers: Mapping[str, str] | None = None,
    ) -> None:
        """Create a client; nothing connects until ``connect`` or the first ``infer``.

        Args:
            base_url: Server root, e.g. ``http://127.0.0.1:30000``; ``http``/``https``
                map to ``ws``/``wss``.
            endpoint: ``"realtime"`` for ``/v1/actions/realtime``, ``"openpi"`` for
                ``/openpi/policy``.
            timeout: Per-exchange timeout in seconds, or ``None`` for no timeout.
            headers: Extra handshake headers (reserved for auth, deferred).
        """
        raise NotImplementedError

    @property
    def metadata(self) -> PolicyMetadata | None:
        """Metadata from the latest handshake, or None before the first connect."""
        raise NotImplementedError

    @property
    def connected(self) -> bool:
        """True while the socket is open and usable."""
        raise NotImplementedError

    def connect(self) -> PolicyMetadata:
        """Open the socket and read the metadata frame. No-op if already connected.

        Returns:
            The served policy's metadata.

        Raises:
            ActionClientError: If connecting or the metadata frame times out or fails,
                or if metadata differs from a previous connection.
        """
        raise NotImplementedError

    def infer(
        self,
        observation: Observation,
        *,
        parameters: Parameters = Parameters(),
        runtime: RuntimeOptions = RuntimeOptions(),
        request_id: str | None = None,
        validate: bool = True,
    ) -> ActionResult:
        """Send one observation and wait for its action chunk.

        Connects first if needed. The request itself is sent once.

        Args:
            observation: The robot snapshot to plan from.
            parameters: Sampling parameters; unset fields use server defaults.
            runtime: Execution options; unset fields use server defaults.
            request_id: Id sent to the server (realtime only); generated if omitted.
            validate: Check the request against the handshake metadata before sending.

        Returns:
            The action chunk, shape ``[action_horizon, action_dim]``. ``server_timing``
            is set on both endpoints; ``request_id`` only where the reply carries one.

        Raises:
            ValueError: Local validation failed; nothing was sent.
            DeadlineExpiredError: ``deadline_expired`` frame; socket stays open.
            TimeoutError: No reply within ``timeout``; socket closed.
            ActionClientError: Any other failure (error frame, close 1008 or 1011,
                transport error, or malformed reply); socket closed.
        """
        raise NotImplementedError

    def close(self) -> None:
        """Close the socket and stop reconnecting. Idempotent."""
        raise NotImplementedError

    def __enter__(self) -> WebSocketActionClient:
        raise NotImplementedError

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        raise NotImplementedError


class AsyncWebSocketActionClient:
    """asyncio twin of ``WebSocketActionClient`` with the same semantics.

    A second ``infer`` while one is in flight raises ``RuntimeError`` instead of
    queuing, since the server would serialize it behind a now-stale request.
    """

    def __init__(
        self,
        base_url: str,
        *,
        endpoint: Endpoint = "realtime",
        timeout: float | None = 60.0,
        headers: Mapping[str, str] | None = None,
    ) -> None:
        """Create a client; see ``WebSocketActionClient.__init__``."""
        raise NotImplementedError

    @property
    def metadata(self) -> PolicyMetadata | None:
        """Metadata from the latest handshake, or None before the first connect."""
        raise NotImplementedError

    @property
    def connected(self) -> bool:
        """True while the socket is open and usable."""
        raise NotImplementedError

    async def connect(self) -> PolicyMetadata:
        """Open the socket and read the metadata frame; see ``WebSocketActionClient.connect``."""
        raise NotImplementedError

    async def infer(
        self,
        observation: Observation,
        *,
        parameters: Parameters = Parameters(),
        runtime: RuntimeOptions = RuntimeOptions(),
        request_id: str | None = None,
        validate: bool = True,
    ) -> ActionResult:
        """Send one observation and await its chunk; see ``WebSocketActionClient.infer``.

        Cancelling the awaiting task closes the socket, for the same stale-reply reason
        as a timeout.
        """
        raise NotImplementedError

    async def close(self) -> None:
        """Close the socket and stop reconnecting. Idempotent."""
        raise NotImplementedError

    async def __aenter__(self) -> AsyncWebSocketActionClient:
        raise NotImplementedError

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        raise NotImplementedError
