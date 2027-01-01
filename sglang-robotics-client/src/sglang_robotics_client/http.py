# SPDX-License-Identifier: Apache-2.0
"""Synchronous HTTP client for ``/v1/actions/*``.

Speaks msgpack by default (``Content-Type`` and ``Accept: application/msgpack``),
which avoids JSON image serialization. One ``requests.Session`` is kept open so
calls reuse the TCP connection.
"""

from __future__ import annotations

import time
import uuid
from collections.abc import Mapping
from types import TracebackType
from urllib.parse import quote

import requests

from sglang_robotics_client import _wire, codec
from sglang_robotics_client.errors import ActionClientError
from sglang_robotics_client.metadata import PolicyMetadata
from sglang_robotics_client.models import (
    ActionResult,
    Observation,
    Parameters,
    ResponseFormat,
    RuntimeOptions,
)


def _error_detail(response: requests.Response) -> object:
    try:
        body = response.json()
        if isinstance(body, dict) and "detail" in body:
            return body["detail"]
        return body
    except Exception:
        return response.text


def _raise_for_status(response: requests.Response) -> None:
    if response.status_code < 400:
        return
    detail = _error_detail(response)
    message = f"HTTP {response.status_code}: {detail}"
    raise ActionClientError(message, status=response.status_code, detail=detail)


class HttpActionClient:
    """Blocking client for ``POST /v1/actions/generations``, ``GET /v1/actions/metadata`` and ``DELETE /v1/actions/sessions/{id}``.

    Requests are never retried; a failed call raises and the caller decides.
    Not thread-safe; use one client per thread.
    """

    def __init__(
        self,
        base_url: str,
        *,
        timeout: float | None = 60.0,
        headers: Mapping[str, str] | None = None,
    ) -> None:
        """Create a client; no network traffic until the first call.

        Args:
            base_url: Server root, e.g. ``http://127.0.0.1:30000``.
            timeout: Per-request timeout in seconds, or ``None`` for no timeout.
            headers: Extra headers sent on every request (reserved for auth, deferred).
        """
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout
        self._session = requests.Session()
        if headers:
            self._session.headers.update(headers)
        self._metadata: PolicyMetadata | None = None

    def metadata(self, *, refresh: bool = False) -> PolicyMetadata:
        """Return the served policy's metadata, fetched once and cached.

        Args:
            refresh: Fetch again instead of returning the cached copy.

        Raises:
            ActionClientError: If the server cannot be reached or the body is not
                the expected metadata shape.
        """
        if self._metadata is not None and not refresh:
            return self._metadata
        try:
            response = self._session.get(
                f"{self._base_url}/v1/actions/metadata",
                timeout=self._timeout,
            )
        except requests.Timeout as exc:
            raise TimeoutError(f"GET /v1/actions/metadata timed out: {exc}") from exc
        except requests.RequestException as exc:
            raise ActionClientError(f"GET /v1/actions/metadata failed: {exc}") from exc
        _raise_for_status(response)
        try:
            payload = response.json()
        except Exception as exc:
            raise ActionClientError(
                f"Failed to decode metadata JSON: {exc}", status=response.status_code
            ) from exc
        self._metadata = PolicyMetadata.from_payload(payload)
        return self._metadata

    def generate(
        self,
        observation: Observation,
        *,
        parameters: Parameters = Parameters(),
        runtime: RuntimeOptions = RuntimeOptions(),
        response_format: ResponseFormat = "envelope",
        request_id: str | None = None,
        validate: bool = True,
    ) -> ActionResult:
        """Send one observation and return one action chunk.

        Args:
            observation: The robot snapshot to plan from.
            parameters: Sampling parameters; unset fields use server defaults.
            runtime: Execution options; unset fields use server defaults.
            response_format: ``"envelope"`` (with usage and timings) or ``"raw"``.
            request_id: Id sent to the server; generated if omitted.
            validate: Check the request against cached metadata before sending.

        Returns:
            The action chunk, shape ``[action_horizon, action_dim]``.

        Raises:
            ValueError: Local validation failed; nothing was sent.
            TimeoutError: No reply within ``timeout``.
            ActionClientError: Any other failure: HTTP 400 or 5xx (``status`` is set),
                a transport error, or an undecodable or malformed reply.
        """
        expected_shape: tuple[int, int] | None = None
        if validate:
            meta = self.metadata()
            meta.validate_observation(observation)
            meta.validate_request(parameters=parameters, runtime=runtime)
            horizon = (
                parameters.action_horizon
                if parameters.action_horizon is not None
                else meta.action_horizon
            )
            expected_shape = (horizon, meta.action_dim)

        req_id = request_id or f"act_{uuid.uuid4().hex}"
        payload = _wire.build_envelope_request(
            observation=observation,
            parameters=parameters,
            runtime=runtime,
            request_id=req_id,
            response_format=response_format,
        )
        body = codec.packb(payload)

        try:
            response = self._session.post(
                f"{self._base_url}/v1/actions/generations",
                data=body,
                headers={
                    "Content-Type": "application/msgpack",
                    "Accept": "application/msgpack",
                },
                timeout=self._timeout,
            )
        except requests.Timeout as exc:
            raise TimeoutError(
                f"POST /v1/actions/generations timed out: {exc}"
            ) from exc
        except requests.RequestException as exc:
            raise ActionClientError(
                f"POST /v1/actions/generations failed: {exc}"
            ) from exc

        received_at = time.monotonic()
        _raise_for_status(response)

        content_type = response.headers.get("content-type", "").lower()
        if "msgpack" in content_type:
            decoded = codec.unpackb(response.content)
        else:
            try:
                decoded = response.json()
            except Exception as exc:
                raise ActionClientError(
                    f"Failed to decode response JSON: {exc}",
                    status=response.status_code,
                ) from exc

        if response_format == "raw":
            return _wire.parse_raw_reply(
                decoded, expected_shape=expected_shape, received_at=received_at
            )
        return _wire.parse_envelope_reply(
            decoded, expected_shape=expected_shape, received_at=received_at
        )

    def release_session(self, session_id: str) -> None:
        """Drop server-side episode state for ``session_id`` (``DELETE /v1/actions/sessions/{id}``).

        Idempotent, so safe to retry. A no-op for policies without sessions (Pi0.5).

        Raises:
            ActionClientError: If the server reports a failure.
        """
        encoded_id = quote(session_id, safe="")
        try:
            response = self._session.delete(
                f"{self._base_url}/v1/actions/sessions/{encoded_id}",
                timeout=self._timeout,
            )
        except requests.Timeout as exc:
            raise TimeoutError(
                f"DELETE /v1/actions/sessions/{session_id} timed out: {exc}"
            ) from exc
        except requests.RequestException as exc:
            raise ActionClientError(
                f"DELETE /v1/actions/sessions/{session_id} failed: {exc}"
            ) from exc
        _raise_for_status(response)

    def close(self) -> None:
        """Close the underlying connection pool. Idempotent."""
        self._session.close()

    def __enter__(self) -> HttpActionClient:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()
