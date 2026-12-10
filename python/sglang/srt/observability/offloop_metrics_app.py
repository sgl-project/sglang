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
"""Prometheus `/metrics` ASGI app that collects metrics off the event loop.

`prometheus_client.make_asgi_app` collects and renders metrics synchronously on
the event loop. With `PROMETHEUS_MULTIPROC_DIR`, collection reads and merges
every per-process mmap file, which takes hundreds of milliseconds on large
deployments and stalls every other request on the HTTP server meanwhile.

`OffloopMetricsApp` is a drop-in replacement that:
  * runs the stock `make_wsgi_app` in a worker thread (`asyncio.to_thread`), so
    the output is byte-identical to the stock exporter;
  * lets concurrent scrapes of the same `(name[], Accept, Accept-Encoding)` key
    share one in-flight collection (no caching: a scrape that starts after the
    previous one finished always collects fresh values);
  * runs at most one collection at a time, so scrapes with different keys cannot
    pile up worker threads that all read the same mmap files, and skips queued
    collections whose clients have all gone away.
"""

from __future__ import annotations

import asyncio
import functools
from typing import Any, Callable, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, urlencode

_ScrapeKey = Tuple[str, str, str]
_ScrapeResponse = Tuple[int, List[Tuple[bytes, bytes]], bytes]


def _canonical_query_string(raw_query: str) -> str:
    # The stock exporter only reads `name[]`; sort and dedupe it so equivalent
    # scrapes share one key.
    names = parse_qs(raw_query).get("name[]") if raw_query else None
    if not names:
        return ""
    return urlencode([("name[]", v) for v in sorted(set(names))])


def _invoke_wsgi_sync(
    wsgi_app: Callable[..., Any],
    query_string: str,
    accept_header: str,
    accept_encoding_header: str,
) -> _ScrapeResponse:
    status_code = 500
    response_headers: List[Tuple[bytes, bytes]] = []

    def start_response(status: str, headers: List[Tuple[str, str]]) -> None:
        nonlocal status_code, response_headers
        status_code = int(status.split(" ", 1)[0])
        response_headers = [
            (k.lower().encode("latin-1"), v.encode("latin-1")) for k, v in headers
        ]

    environ = {
        "REQUEST_METHOD": "GET",
        "PATH_INFO": "/metrics",
        "QUERY_STRING": query_string,
        "HTTP_ACCEPT": accept_header,
        "HTTP_ACCEPT_ENCODING": accept_encoding_header,
    }
    body_iter = wsgi_app(environ, start_response)
    try:
        body = b"".join(body_iter)
    finally:
        close_fn = getattr(body_iter, "close", None)
        if callable(close_fn):
            close_fn()
    return status_code, response_headers, body


class _LoopState:
    """Per-event-loop bookkeeping; asyncio primitives must not cross loops."""

    def __init__(self, loop: asyncio.AbstractEventLoop) -> None:
        self.loop = loop
        self.collect_lock = asyncio.Lock()
        self.inflight: Dict[_ScrapeKey, asyncio.Task[_ScrapeResponse]] = {}
        self.waiters: Dict[_ScrapeKey, int] = {}


class OffloopMetricsApp:
    """ASGI 3.0 drop-in for `prometheus_client.make_asgi_app` that never blocks the loop."""

    def __init__(self, registry: Any, *, disable_compression: bool = False) -> None:
        from prometheus_client import make_wsgi_app

        self._wsgi_app = make_wsgi_app(
            registry=registry, disable_compression=disable_compression
        )
        self._state: Optional[_LoopState] = None
        # Number of collections actually run; exposed for tests.
        self.collections: int = 0

    def _get_state(self) -> _LoopState:
        loop = asyncio.get_running_loop()
        if self._state is None or self._state.loop is not loop:
            self._state = _LoopState(loop)
        return self._state

    async def _collect(self, state: _LoopState, key: _ScrapeKey) -> _ScrapeResponse:
        async with state.collect_lock:
            if not state.waiters.get(key):
                # Every client gave up while queued behind another key; skip the work.
                raise asyncio.CancelledError()
            response = await asyncio.to_thread(_invoke_wsgi_sync, self._wsgi_app, *key)
            self.collections += 1
            return response

    @staticmethod
    def _on_collect_done(
        state: _LoopState, key: _ScrapeKey, task: asyncio.Task[_ScrapeResponse]
    ) -> None:
        if state.inflight.get(key) is task:
            del state.inflight[key]
        # Mark the exception as retrieved even if every waiter was cancelled.
        if not task.cancelled():
            task.exception()

    async def scrape(
        self,
        *,
        query_string: str = "",
        accept_header: str = "",
        accept_encoding: str = "",
    ) -> _ScrapeResponse:
        key: _ScrapeKey = (
            _canonical_query_string(query_string),
            accept_header,
            accept_encoding,
        )
        state = self._get_state()
        task = state.inflight.get(key)
        if task is None or task.done():
            task = asyncio.create_task(self._collect(state, key))
            task.add_done_callback(functools.partial(self._on_collect_done, state, key))
            state.inflight[key] = task
        state.waiters[key] = state.waiters.get(key, 0) + 1
        try:
            # Shield so a disconnecting client does not cancel the shared collection.
            return await asyncio.shield(task)
        finally:
            remaining = state.waiters[key] - 1
            if remaining:
                state.waiters[key] = remaining
            else:
                del state.waiters[key]

    async def __call__(self, scope: Dict[str, Any], receive: Any, send: Any) -> None:
        assert scope.get("type") == "http"
        query_raw = scope.get("query_string", b"")
        accept_parts: List[str] = []
        encoding_parts: List[str] = []
        for raw_k, raw_v in scope.get("headers", ()):
            k = raw_k.decode("latin-1").lower()
            if k == "accept":
                accept_parts.append(raw_v.decode("latin-1"))
            elif k == "accept-encoding":
                encoding_parts.append(raw_v.decode("latin-1"))

        status, headers, body = await self.scrape(
            query_string=query_raw.decode("utf-8"),
            accept_header=",".join(accept_parts),
            accept_encoding=",".join(encoding_parts),
        )

        # Same as make_asgi_app: answer every method and skip disconnected clients.
        payload = await receive()
        if payload.get("type") == "http.request":
            await send(
                {
                    "type": "http.response.start",
                    "status": status,
                    "headers": list(headers),
                }
            )
            await send({"type": "http.response.body", "body": body})
