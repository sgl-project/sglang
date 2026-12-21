# SPDX-License-Identifier: Apache-2.0
import asyncio
import logging
import math
from typing import Any, Optional
from urllib.parse import urlsplit

import msgspec

from sglang.srt.entrypoints.search.base import (
    SearchClient,
    SearchClientError,
    resolve_domain_filters,
)
from sglang.srt.environ import envs
from sglang.srt.utils import print_warning_once

logger = logging.getLogger(__name__)

EPOCHAL_API_BASE_URL = "https://api.epochal.com"
EPOCHAL_MIN_RESULTS = 1
EPOCHAL_MAX_RESULTS = 20
EPOCHAL_MAX_CHARACTERS = 50_000
_KEYLESS_KEY = "keyless"


class EpochalSearchConfig(msgspec.Struct, frozen=True, kw_only=True):
    num_results: int = 10

    @classmethod
    def from_env(cls) -> "EpochalSearchConfig":
        num_results = envs.SGLANG_WEB_SEARCH_NUM_RESULTS.get()
        if not EPOCHAL_MIN_RESULTS <= num_results <= EPOCHAL_MAX_RESULTS:
            print_warning_once(
                f"Ignoring SGLANG_WEB_SEARCH_NUM_RESULTS={num_results!r}; Epochal "
                f"serves {EPOCHAL_MIN_RESULTS} to {EPOCHAL_MAX_RESULTS} results."
            )
            return cls()
        return cls(num_results=num_results)


def _country_code(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    code = value.strip().upper()
    return code if len(code) == 2 and code.isalpha() else None


def _coordinate(value: Any, *, limit: float) -> float | None:
    # Booleans, NaN, infinity, 10**400 and out-of-range coordinates drop out
    # here rather than failing JSON encoding or sending invalid geography.
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) and -limit <= number <= limit else None


def _epochal_location(location: str | dict[str, Any] | None) -> Any:
    """Translate an OpenAI/Anthropic location into Epochal's Location schema."""
    if isinstance(location, str):
        return _country_code(location)
    if not isinstance(location, dict):
        return None
    country = _country_code(location.get("country"))
    latitude = _coordinate(location.get("latitude"), limit=90.0)
    longitude = _coordinate(location.get("longitude"), limit=180.0)
    if latitude is None or longitude is None:
        return country
    place: dict[str, Any] = {"latitude": latitude, "longitude": longitude}
    if country is not None:
        place["country"] = country
    return place


def _log_origin(url: str) -> str:
    # A page URL can carry userinfo and a signed query, which ``hostname`` drops;
    # a malformed one must not abort the whole batch from a log line.
    try:
        parts = urlsplit(url)
        host = parts.hostname
    except ValueError:
        return "<invalid-url>"
    return f"{parts.scheme}://{host}" if host else "<unknown-host>"


def _page_error(
    url: str, error: str, *, status_code: int | None = None
) -> dict[str, Any]:
    # The error stays out of ``text`` so it is never cached as page content that
    # a later browser.find would match.
    return {
        "url": url,
        "final_url": url,
        "title": "",
        "text": "",
        "summary": None,
        "error": error,
        # The provider's own HTTP status, which a caller maps to its error code;
        # None when the page itself, not the request for it, is what failed.
        "status_code": status_code,
    }


class EpochalClient(SearchClient):
    provider = "Epochal"

    def __init__(
        self,
        api_key: Optional[str] = None,
        *,
        config: Optional[EpochalSearchConfig] = None,
        base_url: Optional[str] = None,
        timeout: float = 30.0,
    ):
        self.api_key = (api_key or "").strip() or _KEYLESS_KEY
        self.is_keyless = self.api_key == _KEYLESS_KEY
        self.config = config or EpochalSearchConfig()
        super().__init__(base_url=base_url or EPOCHAL_API_BASE_URL, timeout=timeout)

    def _headers(self) -> dict[str, str]:
        return {"x-api-key": self.api_key, "Content-Type": "application/json"}

    def _search_payload(
        self,
        query: str,
        *,
        num_results: int | None = None,
        domains: list[str] | None = None,
        exclude_domains: list[str] | None = None,
        location: str | dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        filters = resolve_domain_filters(domains, exclude_domains)
        if filters is None:
            return None
        allowed, excluded = filters
        wanted = self.config.num_results if num_results is None else int(num_results)
        payload: dict[str, Any] = {
            "query": query,
            "num_results": max(EPOCHAL_MIN_RESULTS, min(wanted, EPOCHAL_MAX_RESULTS)),
        }
        if allowed:
            payload["domains"] = allowed
        if excluded:
            payload["exclude_domains"] = excluded
        place = _epochal_location(location)
        if place is not None:
            payload["location"] = place
        return payload

    async def search(
        self,
        query: str,
        *,
        num_results: int | None = None,
        domains: list[str] | None = None,
        exclude_domains: list[str] | None = None,
        location: str | dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        payload = self._search_payload(
            query,
            num_results=num_results,
            domains=domains,
            exclude_domains=exclude_domains,
            location=location,
        )
        if payload is None:
            # The allowlist is exhausted; an unfiltered query would ignore it.
            return {"requestId": None, "results": []}

        data = await self._post("/v1/search", payload)
        results = []
        for item in data.get("results") or []:
            snippet = item.get("snippet") or ""
            results.append(
                {
                    "url": item.get("url") or "",
                    "title": item.get("title") or "",
                    # The browser tool reads highlights first, then text.
                    "highlights": [snippet] if snippet else [],
                    "text": item.get("text") or "",
                }
            )
        return {"requestId": data.get("request_id"), "results": results}

    async def fetch(self, url: str) -> dict[str, Any]:
        data = await self._post(
            "/v1/fetch", {"url": url, "max_characters": EPOCHAL_MAX_CHARACTERS}
        )
        if data.get("status") == "error":
            failure = data.get("page_error")
            detail = "Page could not be fetched."
            if isinstance(failure, dict):
                detail = failure.get("message") or detail
                code = failure.get("http_status_code")
                if code is not None:
                    detail = f"HTTP {code}: {detail}"
            return _page_error(url, detail)

        return {
            "url": url,
            "final_url": data.get("final_url") or url,
            "title": data.get("title") or "",
            "text": data.get("content") or "",
            "summary": data.get("description"),
            "error": None,
        }

    async def contents(self, urls: list[str]) -> dict[str, Any]:
        pages = await asyncio.gather(
            *(self.fetch(url) for url in urls), return_exceptions=True
        )
        results = []
        for url, page in zip(urls, pages):
            if isinstance(page, BaseException):
                if not isinstance(page, Exception):
                    raise page
                kind = type(page).__name__
                logged = kind
                status_code = None
                if isinstance(page, SearchClientError) and page.status_code:
                    status_code = page.status_code
                    logged = f"{kind} (HTTP {status_code})"
                # The failure detail can quote the request, so the log gets the
                # origin and the kind of failure, never the URL or its query.
                logger.warning("Web fetch failed for %s: %s", _log_origin(url), logged)
                # asyncio.TimeoutError stringifies to "", which a caller would
                # read back as "no error".
                page = _page_error(url, str(page) or kind, status_code=status_code)
            results.append(page)
        return {"results": results}

    def _format_error(self, status: int, response_text: str) -> SearchClientError:
        error = super()._format_error(status, response_text)
        # Both are an operator's to fix, so they are logged server-side too.
        if status == 401:
            if self.is_keyless:
                logger.warning(
                    "Web search rejected keyless access; set EPOCHAL_API_KEY on "
                    "this server: %s",
                    error,
                )
            else:
                logger.warning(
                    "Web search rejected EPOCHAL_API_KEY on this server: %s", error
                )
        elif status == 429 and self.is_keyless:
            logger.warning(
                "Web search keyless rate limit reached; set EPOCHAL_API_KEY on "
                "this server for higher limits: %s",
                error,
            )
        return error
