# SPDX-License-Identifier: Apache-2.0
"""Shared client interface, HTTP session lifecycle and errors for search backends."""

import asyncio
from abc import ABC, abstractmethod
from typing import Any, Optional
from urllib.parse import urlsplit

import aiohttp
import msgspec

MAX_ERROR_BODY_CHARS = 500


class SearchClientError(RuntimeError):
    """Raised when a native web search backend request fails."""

    def __init__(self, message: str, *, status_code: int | None = None):
        super().__init__(message)
        self.status_code = status_code


def truncate_error_body(text: str, max_chars: int = MAX_ERROR_BODY_CHARS) -> str:
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 3].rstrip() + "..."


def error_detail(response_text: str) -> str:
    """The message out of a JSON error body, or the body itself when there is none."""
    try:
        body = msgspec.json.decode(response_text)
    except Exception:
        return truncate_error_body(response_text)
    if isinstance(body, dict):
        nested = body.get("error")
        message = (
            nested.get("message") if isinstance(nested, dict) else body.get("message")
        )
        if isinstance(message, str):
            return truncate_error_body(message)
    return truncate_error_body(response_text)


def _normalize_domain(value: str) -> str:
    """A rule without surrounding whitespace or DNS root dots."""
    value = value.strip()
    host, sep, rest = value.partition("/")
    host = host.strip(".")
    return f"{host}{sep}{rest}" if host else ""


def _covers(domain: str, rule: str) -> bool:
    domain = _normalize_domain(domain).lower()
    rule = _normalize_domain(rule).lower()
    if not domain or not rule:
        return False
    return domain == rule or domain.endswith("." + rule)


def url_matches_domains(url: str, rules: list[str]) -> bool:
    try:
        host = urlsplit(url).hostname
    except ValueError:
        return False
    return bool(host) and any(_covers(host, rule) for rule in rules)


def resolve_domain_filters(
    domains: list[str] | None, exclude_domains: list[str] | None
) -> tuple[list[str], list[str]] | None:
    """Normalize an allowlist/blocklist pair; None means the allowlist is exhausted.

    Broad exclusions remove matching allowlist entries, while narrower subdomain
    exclusions (e.g. ``sub.example.com`` under ``example.com``) are kept so
    backends never silently widen past the caller's blocklist.
    """
    allowed = [
        normalized
        for domain in (domains or [])
        if isinstance(domain, str) and domain.strip()
        if (normalized := _normalize_domain(domain))
    ]
    excluded = [
        normalized
        for domain in (exclude_domains or [])
        if isinstance(domain, str) and domain.strip()
        if (normalized := _normalize_domain(domain))
    ]
    if domains and not allowed:
        return None
    if allowed and excluded:
        allowed = [d for d in allowed if not any(_covers(d, ex) for ex in excluded)]
        if not allowed:
            return None
        excluded = [ex for ex in excluded if any(_covers(ex, a) for a in allowed)]
    return allowed, excluded


class SearchClient(ABC):
    """A web search backend: a search call, a page fetch, and one pooled session."""

    provider: str
    error_class: type[SearchClientError] = SearchClientError

    def __init__(self, *, base_url: str, timeout: float = 30.0):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._session: Optional[aiohttp.ClientSession] = None
        self._session_lock = asyncio.Lock()

    @abstractmethod
    def _headers(self) -> dict[str, str]: ...

    @abstractmethod
    async def search(
        self,
        query: str,
        *,
        num_results: int | None = None,
        domains: list[str] | None = None,
        exclude_domains: list[str] | None = None,
        location: str | dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Run a web search and return ``{"results": [...]}``."""

    @abstractmethod
    async def contents(self, urls: list[str]) -> dict[str, Any]:
        """Fetch page contents for ``urls``, one result per URL."""

    def _format_error(self, status: int, response_text: str) -> SearchClientError:
        return self.error_class(
            f"{self.provider} search request failed with status {status}: "
            f"{error_detail(response_text)}",
            status_code=status,
        )

    def _decode_error(self, response_text: str) -> SearchClientError:
        return self.error_class(
            f"Failed to decode the {self.provider} search response: "
            f"{truncate_error_body(response_text)}"
        )

    async def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        session = await self._get_session()
        async with session.post(
            f"{self.base_url}{path}", json=payload, headers=self._headers()
        ) as response:
            response_text = await response.text()
            if response.status >= 400:
                raise self._format_error(response.status, response_text)
            try:
                return await response.json()
            except Exception as exc:
                raise self._decode_error(response_text) from exc

    async def _get_session(self) -> aiohttp.ClientSession:
        # Reuse a single session across requests so the connection pool and
        # DNS cache survive; aiohttp.ClientSession is meant to be long-lived.
        if self._session is None:
            async with self._session_lock:
                if self._session is None:
                    self._session = aiohttp.ClientSession(
                        timeout=aiohttp.ClientTimeout(total=self.timeout)
                    )
        return self._session

    async def close(self) -> None:
        if self._session is not None:
            await self._session.close()
            self._session = None
