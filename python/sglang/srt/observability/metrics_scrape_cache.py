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
"""Off-loop Prometheus `/metrics` ASGI wrapper with TTL caching and single-flight coalescing."""

from __future__ import annotations

import asyncio
import math
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, urlencode

_CacheKey = Tuple[str, str, str]
_ScrapeResponse = Tuple[int, List[Tuple[bytes, bytes]], bytes]


@dataclass(frozen=True)
class _CacheEntry:
    timestamp: float
    response: _ScrapeResponse


def _canonical_query_string(raw_query: str) -> str:
    if not raw_query:
        return ""
    params = parse_qs(raw_query, keep_blank_values=True)
    names = params.get("name[]")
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


class CachedMetricsApp:
    """ASGI 3.0 `/metrics` app running `make_wsgi_app` via `asyncio.to_thread` with TTL cache.

    Coalesces concurrent cold/expired scrapes for the same canonical
    `(query_string, Accept, Accept-Encoding)` key via `asyncio.shield` single-flight
    and serves warm hits directly from a bounded LRU cache.
    """

    def __init__(
        self,
        registry: Any,
        *,
        cache_ttl_ms: float,
        max_cache_entries: int = 16,
        max_concurrent_scrapes: int = 1,
        max_inflight_keys: Optional[int] = None,
        disable_compression: bool = False,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        from prometheus_client import make_wsgi_app

        self._wsgi_app = make_wsgi_app(
            registry=registry, disable_compression=disable_compression
        )
        ttl_ms = float(cache_ttl_ms)
        if not math.isfinite(ttl_ms) or ttl_ms < 0.0:
            raise ValueError(
                f"cache_ttl_ms must be a finite non-negative number, got {cache_ttl_ms!r}"
            )
        self._cache_ttl_s = ttl_ms / 1000.0
        self._max_cache_entries = max(1, int(max_cache_entries))
        self._max_concurrent_scrapes = max(1, int(max_concurrent_scrapes))
        self._max_inflight_keys = (
            self._max_cache_entries
            if max_inflight_keys is None
            else max(1, int(max_inflight_keys))
        )
        self._clock = clock

        self._cache: OrderedDict[_CacheKey, _CacheEntry] = OrderedDict()
        self._inflight: Dict[_CacheKey, asyncio.Task[_ScrapeResponse]] = {}
        self._scrape_sem: Optional[asyncio.Semaphore] = None
        self._scrape_sem_loop: Optional[asyncio.AbstractEventLoop] = None

        # Observability / test counters
        self.scrapes: int = 0
        self.cache_hits: int = 0

    def _get_semaphore(self) -> asyncio.Semaphore:
        loop = asyncio.get_running_loop()
        if self._scrape_sem is None or self._scrape_sem_loop is not loop:
            self._scrape_sem = asyncio.Semaphore(self._max_concurrent_scrapes)
            self._scrape_sem_loop = loop
        return self._scrape_sem

    def _get_cached(self, key: _CacheKey) -> Optional[_ScrapeResponse]:
        if self._cache_ttl_s <= 0.0:
            return None
        entry = self._cache.get(key)
        if entry is None:
            return None
        if (self._clock() - entry.timestamp) < self._cache_ttl_s:
            self._cache.move_to_end(key)
            self.cache_hits += 1
            return entry.response
        del self._cache[key]
        return None

    def _put_cached(self, key: _CacheKey, response: _ScrapeResponse) -> None:
        if self._cache_ttl_s <= 0.0 or response[0] != 200:
            return
        now = self._clock()
        expired = [
            k
            for k, v in self._cache.items()
            if (now - v.timestamp) >= self._cache_ttl_s
        ]
        for k in expired:
            del self._cache[k]
        self._cache[key] = _CacheEntry(timestamp=now, response=response)
        self._cache.move_to_end(key)
        while len(self._cache) > self._max_cache_entries:
            self._cache.popitem(last=False)

    async def _run_single_flight(self, key: _CacheKey) -> _ScrapeResponse:
        query_string, accept_header, accept_encoding = key
        try:
            async with self._get_semaphore():
                cached = self._get_cached(key)
                if cached is not None:
                    return cached
                response = await asyncio.to_thread(
                    _invoke_wsgi_sync,
                    self._wsgi_app,
                    query_string,
                    accept_header,
                    accept_encoding,
                )
                self.scrapes += 1
                self._put_cached(key, response)
                return response
        finally:
            self._inflight.pop(key, None)

    async def scrape(
        self,
        *,
        query_string: str = "",
        accept_header: str = "",
        accept_encoding: str = "",
    ) -> _ScrapeResponse:
        key: _CacheKey = (
            _canonical_query_string(query_string),
            accept_header,
            accept_encoding,
        )
        cached = self._get_cached(key)
        if cached is not None:
            return cached

        task = self._inflight.get(key)
        if task is None:
            if len(self._inflight) >= self._max_inflight_keys:
                return (
                    503,
                    [
                        (b"content-type", b"text/plain; charset=utf-8"),
                        (b"retry-after", b"1"),
                    ],
                    b"# HTTP 503 Too many distinct /metrics scrapes in flight\n",
                )
            task = asyncio.create_task(self._run_single_flight(key))
            task.add_done_callback(lambda t: None if t.cancelled() else t.exception())
            self._inflight[key] = task
        return await asyncio.shield(task)

    async def __call__(self, scope: Dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            return

        method = scope.get("method", "GET").upper()
        if method == "OPTIONS":
            await send(
                {
                    "type": "http.response.start",
                    "status": 200,
                    "headers": [(b"allow", b"OPTIONS, GET, HEAD")],
                }
            )
            await send({"type": "http.response.body", "body": b""})
            return

        if method not in ("GET", "HEAD"):
            body = b"# HTTP 405 Method Not Allowed; use OPTIONS, GET, or HEAD\n"
            await send(
                {
                    "type": "http.response.start",
                    "status": 405,
                    "headers": [
                        (b"content-type", b"text/plain; charset=utf-8"),
                        (b"allow", b"OPTIONS, GET, HEAD"),
                        (b"content-length", str(len(body)).encode("latin-1")),
                    ],
                }
            )
            await send({"type": "http.response.body", "body": body})
            return

        query_raw = scope.get("query_string", b"")
        query_str = (
            query_raw.decode("utf-8")
            if isinstance(query_raw, (bytes, bytearray))
            else str(query_raw)
        )
        accept_parts: List[str] = []
        encoding_parts: List[str] = []
        for raw_k, raw_v in scope.get("headers", ()):
            k = (
                raw_k.decode("latin-1").lower()
                if isinstance(raw_k, (bytes, bytearray))
                else str(raw_k).lower()
            )
            v = (
                raw_v.decode("latin-1")
                if isinstance(raw_v, (bytes, bytearray))
                else str(raw_v)
            )
            if k == "accept":
                accept_parts.append(v)
            elif k == "accept-encoding":
                encoding_parts.append(v)

        status, headers, body = await self.scrape(
            query_string=query_str,
            accept_header=",".join(accept_parts),
            accept_encoding=",".join(encoding_parts),
        )
        await send(
            {
                "type": "http.response.start",
                "status": status,
                "headers": list(headers),
            }
        )
        await send(
            {
                "type": "http.response.body",
                "body": b"" if method == "HEAD" else body,
            }
        )
