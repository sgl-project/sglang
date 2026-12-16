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
    truncate_error_body,
)
from sglang.srt.environ import envs
from sglang.srt.utils import print_warning_once

logger = logging.getLogger(__name__)

EPOCHAL_API_BASE_URL = "https://api.epochal.com"
_KEYLESS_KEY = "keyless"
EPOCHAL_DEFAULT_NUM_RESULTS = 10
EPOCHAL_MIN_RESULTS = 1
EPOCHAL_MAX_RESULTS = 20
EPOCHAL_DEFAULT_MAX_CHARACTERS = 50_000
EPOCHAL_MAX_CHARACTERS = 1_000_000


class EpochalClientError(SearchClientError):
    """Raised when an Epochal API request fails."""


class EpochalSearchConfig(msgspec.Struct, frozen=True, kw_only=True):
    num_results: int = EPOCHAL_DEFAULT_NUM_RESULTS

    @classmethod
    def from_env(cls) -> "EpochalSearchConfig":
        num_results = envs.SGLANG_WEB_SEARCH_NUM_RESULTS.get()
        if not EPOCHAL_MIN_RESULTS <= num_results <= EPOCHAL_MAX_RESULTS:
            print_warning_once(
                f"Ignoring invalid SGLANG_WEB_SEARCH_NUM_RESULTS={num_results!r}; "
                f"expected a value from {EPOCHAL_MIN_RESULTS} to {EPOCHAL_MAX_RESULTS}."
            )
            num_results = EPOCHAL_DEFAULT_NUM_RESULTS
        return cls(num_results=num_results)


def _normalize_country_code(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    code = value.strip().upper()
    return code if len(code) == 2 and code.isalpha() else None


def _normalize_coordinate(value: Any) -> float | None:
    """Return a JSON-serializable coordinate, or None when the client sent junk."""
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _normalize_epochal_location(location: str | dict[str, Any] | None) -> Any:
    """Translate OpenAI/Anthropic location dicts to Epochal's Location schema."""
    if location is None:
        return None
    if isinstance(location, str):
        return _normalize_country_code(location)
    if isinstance(location, dict):
        country = _normalize_country_code(location.get("country"))
        latitude = _normalize_coordinate(location.get("latitude"))
        longitude = _normalize_coordinate(location.get("longitude"))
        if latitude is not None and longitude is not None:
            place: dict[str, Any] = {"latitude": latitude, "longitude": longitude}
            if country is not None:
                place["country"] = country
            return place
        return country
    return None


def _extract_error_message(response_text: str) -> str:
    """Return the human-readable error message from an Epochal JSON error body."""
    try:
        parsed = msgspec.json.decode(response_text)
    except Exception:
        return truncate_error_body(response_text)
    if isinstance(parsed, dict):
        err = parsed.get("error")
        if isinstance(err, dict) and isinstance(err.get("message"), str):
            return truncate_error_body(err["message"])
        if isinstance(parsed.get("message"), str):
            return truncate_error_body(parsed["message"])
    return truncate_error_body(response_text)


def _log_origin(url: str) -> str:
    """Scheme and host only: a page URL can carry credentials and a signed query.

    ``netloc`` would keep the userinfo, and a malformed URL makes ``urlsplit``
    (or ``hostname``) raise, which would abort the whole batch from a log line.
    """
    try:
        parts = urlsplit(url)
        host = parts.hostname
    except ValueError:
        return "<invalid-url>"
    return f"{parts.scheme}://{host}" if host else "<unknown-host>"


def _page_error_message(page_error: Any) -> str:
    if not isinstance(page_error, dict):
        return "Page could not be fetched."
    detail = page_error.get("message") or "Page could not be fetched."
    code = page_error.get("http_status_code")
    return f"HTTP {code}: {detail}" if code is not None else detail


def _page_error_result(url: str, error: str) -> dict[str, Any]:
    # Keep the error out of ``text`` so it is never cached as page content a
    # later ``browser.find`` can match.
    return {
        "url": url,
        "final_url": url,
        "title": "",
        "text": "",
        "summary": None,
        "error": error,
    }


class EpochalClient(SearchClient):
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
        return {
            "x-api-key": self.api_key,
            "Content-Type": "application/json",
        }

    def _search_payload(
        self,
        query: str,
        *,
        num_results: int | None = None,
        domains: list[str] | None = None,
        exclude_domains: list[str] | None = None,
        location: str | dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        effective_num = self.config.num_results if num_results is None else num_results
        effective_num = max(
            EPOCHAL_MIN_RESULTS, min(int(effective_num), EPOCHAL_MAX_RESULTS)
        )
        payload: dict[str, Any] = {
            "query": query,
            "num_results": effective_num,
        }
        filters = resolve_domain_filters(domains, exclude_domains)
        if filters is None:
            return None
        allowed, excluded = filters
        if allowed:
            payload["domains"] = allowed
        if excluded:
            payload["exclude_domains"] = excluded
        normalized_location = _normalize_epochal_location(location)
        if normalized_location is not None:
            payload["location"] = normalized_location
        return payload

    def _fetch_payload(
        self, url: str, *, max_characters: int = EPOCHAL_DEFAULT_MAX_CHARACTERS
    ) -> dict[str, Any]:
        clamped = max(1, min(int(max_characters), EPOCHAL_MAX_CHARACTERS))
        return {
            "url": url,
            "max_characters": clamped,
        }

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
            return {"requestId": None, "results": []}

        data = await self._post("/v1/search", payload)
        results = []
        for item in data.get("results") or []:
            snippet = item.get("snippet") or ""
            entry: dict[str, Any] = {
                "url": item.get("url") or "",
                "title": item.get("title") or "",
                "highlights": [snippet] if snippet else [],
                "snippet": snippet,
            }
            if item.get("text"):
                entry["text"] = item["text"]
            if item.get("published_at") is not None:
                entry["published_at"] = item["published_at"]
            results.append(entry)
        return {
            "requestId": data.get("request_id"),
            "results": results,
        }

    async def fetch(
        self, url: str, *, max_characters: int = EPOCHAL_DEFAULT_MAX_CHARACTERS
    ) -> dict[str, Any]:
        data = await self._post(
            "/v1/fetch",
            self._fetch_payload(url, max_characters=max_characters),
        )
        if data.get("status") == "error":
            return _page_error_result(url, _page_error_message(data.get("page_error")))

        return {
            "url": url,
            "final_url": data.get("final_url") or url,
            "title": data.get("title") or "",
            "text": data.get("content") or "",
            "summary": data.get("description"),
            "error": None,
        }

    async def contents(
        self, urls: list[str], *, max_characters: int = EPOCHAL_DEFAULT_MAX_CHARACTERS
    ) -> dict[str, Any]:
        if not urls:
            return {"results": []}
        pages = await asyncio.gather(
            *(self.fetch(url, max_characters=max_characters) for url in urls),
            return_exceptions=True,
        )
        results = []
        for url, page in zip(urls, pages):
            if isinstance(page, BaseException):
                # The failure detail can quote the request, so the log gets the
                # origin and the kind of failure, never the URL or its query.
                detail = type(page).__name__
                if isinstance(page, SearchClientError) and page.status_code:
                    detail = f"{detail} (HTTP {page.status_code})"
                logger.warning("Web fetch failed for %s: %s", _log_origin(url), detail)
                # An exception such as TimeoutError stringifies to "", which a
                # caller would read as "no error".
                page = _page_error_result(url, str(page) or type(page).__name__)
            results.append(page)
        return {"results": results}

    def _format_error(self, status: int, response_text: str) -> EpochalClientError:
        # Both cases are an operator's to fix, so they are logged server-side.
        detail = _extract_error_message(response_text)
        if status == 401:
            logger.warning(
                "Web search rejected EPOCHAL_API_KEY on this server: %s", detail
            )
        elif status == 429 and self.is_keyless:
            logger.warning(
                "Web search keyless rate limit reached; set EPOCHAL_API_KEY on "
                "this server for higher limits: %s",
                detail,
            )
        return EpochalClientError(
            f"Web search request failed with status {status}: {detail}",
            status_code=status,
        )

    def _decode_error(self, response_text: str) -> EpochalClientError:
        return EpochalClientError(
            f"Failed to decode web search API response: "
            f"{truncate_error_body(response_text)}"
        )
