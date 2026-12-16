# SPDX-License-Identifier: Apache-2.0
"""Base client interface and shared HTTP session lifecycle for search backends."""

import asyncio
from abc import ABC, abstractmethod
from typing import Any, Optional

import aiohttp

MAX_ERROR_BODY_CHARS = 500


def truncate_error_body(text: str, max_chars: int = MAX_ERROR_BODY_CHARS) -> str:
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 3].rstrip() + "..."


def _covers(domain: str, rule: str) -> bool:
    domain = domain.lower().lstrip(".")
    rule = rule.lower().lstrip(".")
    return domain == rule or domain.endswith("." + rule)


def resolve_domain_filters(
    domains: list[str] | None, exclude_domains: list[str] | None
) -> tuple[list[str], list[str]] | None:
    """Normalize a search allowlist/blocklist pair, or None when nothing is left.

    Excluded domains are subtracted from the allowlist so a backend never has to
    send both lists; None means the allowlist is exhausted and the caller must
    return no results rather than run an unfiltered query.
    """
    allowed = [d.strip() for d in (domains or []) if isinstance(d, str) and d.strip()]
    excluded = [
        d.strip() for d in (exclude_domains or []) if isinstance(d, str) and d.strip()
    ]
    if domains and not allowed:
        return None
    if allowed and excluded:
        allowed = [d for d in allowed if not any(_covers(d, ex) for ex in excluded)]
        if not allowed:
            return None
        excluded = []
    return allowed, excluded


class SearchClientError(RuntimeError):
    """Base error raised when a native web search backend request fails."""

    def __init__(self, message: str, *, status_code: int | None = None):
        super().__init__(message)
        self.status_code = status_code


class SearchClient(ABC):
    """Abstract base class for SGLang's native web search and fetch clients."""

    def __init__(self, *, base_url: str, timeout: float = 30.0):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._session: Optional[aiohttp.ClientSession] = None
        self._session_lock = asyncio.Lock()

    @abstractmethod
    def _headers(self) -> dict[str, str]:
        """Return HTTP headers to send with every API request."""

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
        """Execute a web search and return normalized results."""

    @abstractmethod
    async def contents(self, urls: list[str]) -> dict[str, Any]:
        """Fetch page contents for one or more URLs."""

    def _format_error(self, status: int, response_text: str) -> SearchClientError:
        detail = truncate_error_body(response_text)
        return SearchClientError(
            f"Search API request failed with status {status}: {detail}",
            status_code=status,
        )

    def _decode_error(self, response_text: str) -> SearchClientError:
        detail = truncate_error_body(response_text)
        return SearchClientError(f"Failed to decode search API response: {detail}")

    async def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        session = await self._get_session()
        url = f"{self.base_url}{path}"
        async with session.post(
            url,
            json=payload,
            headers=self._headers(),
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
        # DNS cache survive; aiohttp.ClientSession is intended to be long-lived.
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
