# Copyright 2023-2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Deterministic HTTP request/response correlation helpers for trace attribution.

Extracts standard correlation headers (`x-request-id`, `request-id`,
`x-client-request-id`, and W3C `traceparent`) without inferring missing IDs from
timestamps, echoes `x-request-id` on HTTP responses, and propagates correlation
fields onto engine request objects for profiler trace attribution.
"""

from __future__ import annotations

import re
from typing import Any, Optional, Tuple

REQUEST_ID_HEADERS: Tuple[str, ...] = (
    "x-request-id",
    "request-id",
    "x-client-request-id",
)
TRACEPARENT_HEADER = "traceparent"
RESPONSE_REQUEST_ID_HEADER = "x-request-id"
MAX_CORRELATION_ID_LEN = 200

_TRACEPARENT_RE = re.compile(
    r"^([\da-fA-F]{2})-([\da-fA-F]{32})-([\da-fA-F]{16})-[\da-fA-F]{2}$"
)
_TRACE_ID_HEX_RE = re.compile(r"^[\da-fA-F]{32}$")


def normalize_correlation_id(value: Any) -> Optional[str]:
    """Return a trimmed HTTP-header-safe ASCII correlation ID in `1..200` chars, or `None`."""
    if not isinstance(value, str):
        return None
    trimmed = value.strip()
    if not (0 < len(trimmed) <= MAX_CORRELATION_ID_LEN):
        return None
    if not all(0x20 <= ord(ch) <= 0x7E for ch in trimmed):
        return None
    return trimmed


def _normalize_trace_id(value: Any) -> Optional[str]:
    if not isinstance(value, str):
        return None
    trimmed = value.strip().lower()
    if _TRACE_ID_HEX_RE.match(trimmed) is None or trimmed == "0" * 32:
        return None
    return trimmed


def trace_id_from_traceparent(value: Any) -> Optional[str]:
    """Extract a valid W3C Trace Context 32-hex lowercase trace ID from `traceparent`."""
    if not isinstance(value, str):
        return None
    match = _TRACEPARENT_RE.match(value.strip())
    if match is None:
        return None
    version = match.group(1).lower()
    trace_id = match.group(2).lower()
    parent_id = match.group(3).lower()
    if version == "ff" or trace_id == "0" * 32 or parent_id == "0" * 16:
        return None
    return trace_id


def _lookup_header(headers: Any, *names: str) -> Optional[str]:
    if headers is None:
        return None
    # Starlette Headers / case-insensitive mappings expose `.get(name)`.
    getter = getattr(headers, "get", None)
    if callable(getter) and not isinstance(headers, dict):
        for name in names:
            cid = normalize_correlation_id(getter(name))
            if cid is not None:
                return cid
        return None
    if isinstance(headers, dict):
        wanted = {name.lower(): idx for idx, name in enumerate(names)}
        best_rank: Optional[int] = None
        best_val: Optional[str] = None
        for key, raw_val in headers.items():
            if not isinstance(key, str):
                continue
            rank = wanted.get(key.lower())
            if rank is None:
                continue
            cid = normalize_correlation_id(raw_val)
            if cid is not None and (best_rank is None or rank < best_rank):
                best_rank = rank
                best_val = cid
        return best_val
    items_fn = getattr(headers, "items", None)
    if callable(items_fn):
        return _lookup_header(dict(items_fn()), *names)
    return None


def extract_correlation_headers(
    headers: Any,
) -> Tuple[Optional[str], Optional[str]]:
    """Extract `(request_id, trace_id)` from an HTTP headers mapping."""
    request_id = _lookup_header(headers, *REQUEST_ID_HEADERS)
    raw_tp = _lookup_header(headers, TRACEPARENT_HEADER)
    trace_id = trace_id_from_traceparent(raw_tp) if raw_tp is not None else None
    return request_id, trace_id


def extract_request_correlation(
    raw_request: Any,
) -> Tuple[Optional[str], Optional[str]]:
    """Extract `(request_id, trace_id)` from a Starlette/FastAPI `Request`."""
    if raw_request is None:
        return None, None
    return extract_correlation_headers(getattr(raw_request, "headers", None))


def apply_request_correlation(
    obj: Any,
    headers_or_request: Any,
    *,
    response_id: Any = None,
    overwrite: bool = False,
) -> Tuple[Optional[str], Optional[str]]:
    """Populate `external_request_id`, `trace_id`, and optional `response_id` on `obj`."""
    headers = (
        getattr(headers_or_request, "headers", headers_or_request)
        if headers_or_request is not None
        else None
    )
    req_id, trace_id = extract_correlation_headers(headers)
    if obj is not None:
        if overwrite:
            resolved_req_id = req_id
            resolved_trace_id = trace_id
        else:
            existing_req_id = normalize_correlation_id(
                getattr(obj, "external_request_id", None)
            )
            resolved_req_id = existing_req_id if existing_req_id is not None else req_id
            existing_trace_id = _normalize_trace_id(getattr(obj, "trace_id", None))
            resolved_trace_id = (
                existing_trace_id if existing_trace_id is not None else trace_id
            )
        if hasattr(obj, "external_request_id"):
            obj.external_request_id = resolved_req_id
        req_id = resolved_req_id
        if hasattr(obj, "trace_id"):
            obj.trace_id = resolved_trace_id
        trace_id = resolved_trace_id

        if response_id is not None and hasattr(obj, "response_id"):
            if getattr(obj, "response_id", None) is None:
                if isinstance(response_id, list):
                    cleaned = [normalize_correlation_id(v) for v in response_id]
                    if any(cleaned):
                        obj.response_id = [v or "" for v in cleaned]
                else:
                    norm_resp = normalize_correlation_id(response_id)
                    if norm_resp is not None:
                        obj.response_id = norm_resp
    return req_id, trace_id


def resolve_response_request_id(
    request_id: Optional[str] = None,
    fallback_id: Any = None,
) -> Optional[str]:
    """Pick the `x-request-id` value to echo on an HTTP response."""
    cid = normalize_correlation_id(request_id)
    if cid is not None:
        return cid
    if isinstance(fallback_id, (list, tuple)):
        for item in fallback_id:
            cid = normalize_correlation_id(item)
            if cid is not None:
                return cid
        return None
    return normalize_correlation_id(fallback_id)


def attach_correlation_headers(
    response: Any,
    *,
    request_id: Optional[str] = None,
    fallback_id: Any = None,
) -> Any:
    """Attach `x-request-id` onto a Starlette/FastAPI `Response` if absent."""
    if response is None:
        return response
    resp_headers = getattr(response, "headers", None)
    if resp_headers is None:
        return response
    if _lookup_header(resp_headers, RESPONSE_REQUEST_ID_HEADER) is not None:
        return response
    resolved = resolve_response_request_id(request_id, fallback_id)
    if resolved is not None:
        resp_headers[RESPONSE_REQUEST_ID_HEADER] = resolved
    return response


def _extract_asgi_request_id(raw_headers: Any) -> Optional[str]:
    if not raw_headers:
        return None
    wanted = {
        name.encode("latin-1"): idx for idx, name in enumerate(REQUEST_ID_HEADERS)
    }
    best_rank: Optional[int] = None
    best_val: Optional[str] = None
    for item in raw_headers:
        if not isinstance(item, (tuple, list)) or len(item) != 2:
            continue
        raw_k, raw_v = item
        if not isinstance(raw_k, (bytes, bytearray)) or not isinstance(
            raw_v, (bytes, bytearray)
        ):
            continue
        rank = wanted.get(bytes(raw_k).lower())
        if rank is None:
            continue
        try:
            decoded = bytes(raw_v).decode("latin-1")
        except UnicodeDecodeError:
            continue
        cid = normalize_correlation_id(decoded)
        if cid is not None and (best_rank is None or rank < best_rank):
            best_rank = rank
            best_val = cid
    return best_val


class RequestCorrelationMiddleware:
    """Pure-ASGI middleware echoing incoming `x-request-id` on every HTTP response,
    including validation/auth/exception responses, without buffering SSE streams."""

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        req_id = _extract_asgi_request_id(scope.get("headers"))
        if req_id is None:
            await self.app(scope, receive, send)
            return

        header_key_bytes = RESPONSE_REQUEST_ID_HEADER.encode("latin-1")
        header_val_bytes = req_id.encode("latin-1")

        async def send_with_correlation(message: Any) -> None:
            if (
                isinstance(message, dict)
                and message.get("type") == "http.response.start"
            ):
                raw_hdrs = list(message.get("headers") or [])
                has_req_id = any(
                    isinstance(k, (bytes, bytearray))
                    and bytes(k).lower() == header_key_bytes
                    for k, _ in raw_hdrs
                )
                if not has_req_id:
                    raw_hdrs.append((header_key_bytes, header_val_bytes))
                    message = {**message, "headers": raw_hdrs}
            await send(message)

        await self.app(scope, receive, send_with_correlation)
