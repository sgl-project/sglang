# SPDX-License-Identifier: Apache-2.0
import asyncio
import logging
from typing import Any

import msgspec

from sglang.srt.entrypoints.search.base import (
    SearchClient,
    SearchClientError,
    resolve_domain_filters,
    url_matches_domains,
)
from sglang.srt.environ import envs
from sglang.srt.utils import print_warning_once

logger = logging.getLogger(__name__)

KEENABLE_API_BASE_URL = "https://api.keenable.ai"
KEENABLE_MIN_RESULTS = 1
KEENABLE_MAX_RESULTS = 50
KEENABLE_TITLE_HEADER = "X-Keenable-Title"
KEENABLE_TITLE_VALUE = "sglang"


class KeenableSearchConfig(msgspec.Struct, frozen=True, kw_only=True):
    num_results: int = 10

    @classmethod
    def from_env(cls) -> "KeenableSearchConfig":
        num_results = envs.SGLANG_WEB_SEARCH_NUM_RESULTS.get()
        if not KEENABLE_MIN_RESULTS <= num_results <= KEENABLE_MAX_RESULTS:
            print_warning_once(
                f"Ignoring SGLANG_WEB_SEARCH_NUM_RESULTS={num_results!r}; Keenable "
                f"serves {KEENABLE_MIN_RESULTS} to {KEENABLE_MAX_RESULTS} results."
            )
            return cls()
        return cls(num_results=num_results)


def _search_entry(item: dict[str, Any]) -> dict[str, Any]:
    snippet = item.get("snippet") or ""
    entry: dict[str, Any] = {
        "url": item.get("url") or "",
        "title": item.get("title") or "",
        # The browser tool reads highlights first, then text.
        "highlights": [snippet] if snippet else [],
        "text": "",
    }
    if item.get("published_at") is not None:
        entry["published_at"] = item["published_at"]
    return entry


def _page_error(
    url: str,
    error: str,
    *,
    final_url: str | None = None,
) -> dict[str, Any]:
    # The error stays out of ``text`` so it is never cached as page content that
    # a later browser.find would match.
    return {
        "url": url,
        "final_url": final_url or url,
        "title": "",
        "text": "",
        "summary": None,
        "error": error,
        # None when the page itself, not the provider request, failed.
        "status_code": None,
    }


def _format_page_error(item: dict[str, Any]) -> str:
    raw_error = item.get("error")
    detail = "Page could not be fetched."
    if isinstance(raw_error, dict):
        detail = raw_error.get("message") or raw_error.get("code") or detail
    elif isinstance(raw_error, str) and raw_error.strip():
        detail = raw_error.strip()
    http_status = item.get("status_code")
    if http_status is not None and not detail.startswith(f"HTTP {http_status}"):
        detail = f"HTTP {http_status}: {detail}"
    return detail


class KeenableClient(SearchClient):
    provider = "Keenable"

    def __init__(
        self,
        api_key: str | None = None,
        *,
        config: KeenableSearchConfig | None = None,
        base_url: str | None = None,
        timeout: float = 30.0,
    ):
        self.api_key = (api_key or "").strip() or None
        self.is_keyless = self.api_key is None
        self.config = config or KeenableSearchConfig()
        self._search_path = "/v1/search/public" if self.is_keyless else "/v1/search"
        self._fetch_path = "/v1/fetch/public" if self.is_keyless else "/v1/fetch"
        super().__init__(base_url=base_url or KEENABLE_API_BASE_URL, timeout=timeout)

    def _headers(self) -> dict[str, str]:
        if self.api_key is not None:
            return {"X-API-Key": self.api_key, "Content-Type": "application/json"}
        return {
            KEENABLE_TITLE_HEADER: KEENABLE_TITLE_VALUE,
            "Content-Type": "application/json",
        }

    def _clamped_num_results(self, num_results: int | None) -> int:
        wanted = self.config.num_results if num_results is None else int(num_results)
        return max(KEENABLE_MIN_RESULTS, min(wanted, KEENABLE_MAX_RESULTS))

    def _search_payload(
        self,
        query: str,
        *,
        num_results: int | None = None,
        site: str | None = None,
        excluded: list[str],
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "query": query,
            "max_results": self._clamped_num_results(num_results),
        }
        if site is not None:
            payload["site"] = site
        if excluded:
            payload["exclude_domains"] = excluded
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
        del location  # Keenable search takes no structured location.
        filters = resolve_domain_filters(domains, exclude_domains)
        if filters is None:
            # The allowlist is exhausted; an unfiltered query would ignore it.
            return {"requestId": None, "results": []}
        allowed, excluded = filters
        if len(allowed) > 1:
            return await self._search_allowed_sites(
                query,
                num_results=num_results,
                allowed=allowed,
                excluded=excluded,
            )
        payload = self._search_payload(
            query,
            num_results=num_results,
            site=allowed[0] if allowed else None,
            excluded=excluded,
        )
        data = await self._post(self._search_path, payload)
        results = [
            _search_entry(item)
            for item in data.get("results") or []
            if isinstance(item, dict)
        ]
        return {"requestId": data.get("request_id"), "results": results}

    async def _search_allowed_sites(
        self,
        query: str,
        *,
        num_results: int | None,
        allowed: list[str],
        excluded: list[str],
    ) -> dict[str, Any]:
        # Keenable takes one ``site`` host per query, so fan out one query per
        # allowed site and merge their matches up to the result cap.
        responses = await asyncio.gather(
            *(
                self._post(
                    self._search_path,
                    self._search_payload(
                        query,
                        num_results=num_results,
                        site=site,
                        excluded=excluded,
                    ),
                )
                for site in allowed
            ),
            return_exceptions=True,
        )
        results: list[dict[str, Any]] = []
        seen_urls: set[str] = set()
        request_id = None
        for data in responses:
            if isinstance(data, BaseException):
                raise data
            if request_id is None:
                request_id = data.get("request_id")
            for item in data.get("results") or []:
                if not isinstance(item, dict):
                    continue
                url = item.get("url") or ""
                if not url_matches_domains(url, allowed) or url in seen_urls:
                    continue
                seen_urls.add(url)
                results.append(_search_entry(item))
        return {
            "requestId": request_id,
            "results": results[: self._clamped_num_results(num_results)],
        }

    async def contents(self, urls: list[str]) -> dict[str, Any]:
        if not urls:
            return {"results": []}
        data = await self._post(self._fetch_path, {"urls": list(urls)})
        results = []
        for index, item in enumerate(data.get("results") or []):
            if not isinstance(item, dict):
                continue
            fallback_url = urls[index] if index < len(urls) else ""
            item_url = item.get("url") or fallback_url
            final_url = item.get("final_url") or item_url
            if item.get("error") is not None:
                results.append(
                    _page_error(
                        item_url,
                        _format_page_error(item),
                        final_url=final_url,
                    )
                )
                continue
            results.append(
                {
                    "url": item_url,
                    "final_url": final_url,
                    "title": item.get("title") or "",
                    "text": item.get("content") or "",
                    "summary": None,
                    "error": None,
                }
            )
        return {"results": results}

    def _format_error(self, status: int, response_text: str) -> SearchClientError:
        error = super()._format_error(status, response_text)
        # Both are an operator's to fix, so they are logged server-side too.
        if status == 401:
            if self.is_keyless:
                logger.warning(
                    "Web search rejected keyless access; set KEENABLE_API_KEY on "
                    "this server: %s",
                    error,
                )
            else:
                logger.warning(
                    "Web search rejected KEENABLE_API_KEY on this server: %s", error
                )
        elif status == 429 and self.is_keyless:
            logger.warning(
                "Web search keyless rate limit reached; set KEENABLE_API_KEY on "
                "this server for higher limits: %s",
                error,
            )
        return error
