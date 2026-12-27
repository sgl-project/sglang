# SPDX-License-Identifier: Apache-2.0
"""Context.dev web search and Markdown page reads."""

import asyncio
import logging
from typing import Any
from urllib.parse import urlsplit

import aiohttp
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

CONTEXT_DEV_API_BASE_URL = "https://api.context.dev/v1"
CONTEXT_DEV_MAX_RESULTS = 100
# Allow the server to finish before the shared client's 30-second deadline.
_SCRAPE_TIMEOUT_MS = 25_000


def _web_url(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    try:
        parsed = urlsplit(value)
        return (
            parsed.scheme in ("https", "http")
            and bool(parsed.hostname)
            and parsed.username is None
            and parsed.port != 0
        )
    except ValueError:
        return False


class ContextDevClient(SearchClient):
    provider = "Context.dev"

    def __init__(
        self, api_key: str | None, *, base_url: str = CONTEXT_DEV_API_BASE_URL
    ):
        if not api_key or not api_key.strip():
            raise ValueError(
                "CONTEXT_DEV_API_KEY is required when SGLANG_WEB_SEARCH_PROVIDER=contextdev"
            )
        super().__init__(base_url=base_url)
        self.api_key = api_key.strip()
        self.num_results = envs.SGLANG_WEB_SEARCH_NUM_RESULTS.get()
        if not 1 <= self.num_results <= CONTEXT_DEV_MAX_RESULTS:
            print_warning_once(
                f"Ignoring invalid SGLANG_WEB_SEARCH_NUM_RESULTS={self.num_results!r}; "
                f"Context.dev accepts 1 to {CONTEXT_DEV_MAX_RESULTS} results."
            )
            self.num_results = 10

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.api_key}"}

    async def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        # Never replay a billable POST on a redirect or echo a provider body
        # (which may contain credentials or a signed URL) into tool output.
        session = await self._get_session()
        async with session.post(
            self.base_url + path,
            headers=self._headers(),
            json=payload,
            allow_redirects=False,
        ) as response:
            if not 200 <= response.status < 300:
                raise SearchClientError(
                    f"{self.provider} request failed with status {response.status}",
                    status_code=response.status,
                )
            try:
                return msgspec.json.decode(await response.read(), type=dict)
            except msgspec.DecodeError:
                raise SearchClientError(f"Invalid {self.provider} response") from None

    async def search(
        self,
        query: str,
        *,
        num_results: int | None = None,
        domains: list[str] | None = None,
        exclude_domains: list[str] | None = None,
        location: str | dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if not isinstance(query, str) or not query.strip():
            raise SearchClientError("Context.dev requires a non-empty query")
        filters = resolve_domain_filters(domains, exclude_domains)
        if filters is None:
            return {"results": []}
        allowed, excluded = filters
        index: dict[str, Any] = {"id": "web"}
        if allowed:
            index["includeDomains"] = allowed
        if excluded:
            index["excludeDomains"] = excluded
        wanted = self.num_results if num_results is None else num_results
        limit = max(1, min(wanted, CONTEXT_DEV_MAX_RESULTS))
        data = await self._post(
            "/search", {"query": query, "index": index, "limit": limit}
        )
        hits = data.get("results")
        if not isinstance(hits, list):
            raise SearchClientError("Missing Context.dev search results")
        results = []
        for hit in hits:
            if not isinstance(hit, dict) or not _web_url(hit.get("url")):
                continue
            url = hit["url"]
            if allowed and not url_matches_domains(url, allowed):
                continue
            if excluded and url_matches_domains(url, excluded):
                continue
            results.append(
                {
                    "url": url,
                    "title": str(hit.get("title") or ""),
                    "summary": str(hit.get("description") or ""),
                }
            )
        return {"results": results[:limit]}

    async def _fetch(self, url: str) -> dict[str, Any]:
        if not _web_url(url):
            return {"url": url, "error": "Invalid web URL"}
        try:
            data = await self._post(
                "/web/scrape",
                {
                    "url": url,
                    "formats": {"markdown": True},
                    "sharedParams": {"mainContentOnly": True},
                    "maxAgeMs": 0,
                    "timeoutOpts": {
                        "milliseconds": _SCRAPE_TIMEOUT_MS,
                        "behavior": "fail",
                    },
                },
            )
        except SearchClientError as exc:
            logger.warning("Context.dev fetch failed: %s", exc)
            return {"url": url, "error": str(exc), "status_code": exc.status_code}
        except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
            logger.warning("Context.dev fetch failed: %s", type(exc).__name__)
            return {"url": url, "error": "Context.dev request failed"}
        markdown = data.get("markdown")
        final_url = data.get("url")
        if isinstance(markdown, dict) and markdown.get("success") is False:
            code = markdown.get("error_code")
            if code in ("WEBSITE_BLOCKED", "REQUEST_TIMEOUT", "PDF_IMAGES_ONLY"):
                return {"url": url, "error": f"{self.provider}: {code}"}
        if (
            not data.get("isPartial")
            and _web_url(final_url)
            and isinstance(markdown, dict)
            and markdown.get("success") is True
            and isinstance(markdown.get("data"), str)
            and markdown["data"].strip()
        ):
            metadata = data.get("metadata")
            return {
                "url": url,
                "final_url": final_url,
                "title": str(metadata.get("title") or "")
                if isinstance(metadata, dict)
                else "",
                "text": markdown["data"],
            }
        return {"url": url, "error": "Context.dev returned no complete Markdown"}

    async def contents(self, urls: list[str]) -> dict[str, Any]:
        return {"results": await asyncio.gather(*(self._fetch(url) for url in urls))}
