# SPDX-License-Identifier: Apache-2.0
from typing import Any, Optional

import msgspec

from sglang.srt.entrypoints.search.base import (
    SearchClient,
    SearchClientError,
    resolve_domain_filters,
    url_matches_domains,
)
from sglang.srt.environ import envs
from sglang.srt.utils import print_warning_once

EXA_API_BASE_URL = "https://api.exa.ai"
EXA_INTEGRATION_HEADER = "x-exa-integration"
EXA_INTEGRATION_NAME = "sglang"
EXA_DEFAULT_NUM_RESULTS = 10
EXA_MAX_RESULTS = 100
EXA_DEFAULT_SEARCH_TYPE = "auto"
EXA_DEFAULT_HIGHLIGHTS = True

_SEARCH_TYPES = {"instant", "fast", "auto", "deep-lite", "deep", "deep-reasoning"}


class ExaClientError(SearchClientError):
    """Raised when an Exa API request fails."""


class ExaSearchConfig(msgspec.Struct, frozen=True, kw_only=True):
    num_results: int = EXA_DEFAULT_NUM_RESULTS
    search_type: str = EXA_DEFAULT_SEARCH_TYPE
    include_highlights: bool = EXA_DEFAULT_HIGHLIGHTS

    @classmethod
    def from_env(cls) -> "ExaSearchConfig":
        # EnvField handles type parsing (int/bool) and rejects a value that
        # does not parse; here we only enforce the semantic bounds that the
        # generic descriptors cannot express.
        num_results = envs.SGLANG_EXA_NUM_RESULTS.get()
        if not 1 <= num_results <= EXA_MAX_RESULTS:
            print_warning_once(
                f"Ignoring invalid SGLANG_EXA_NUM_RESULTS={num_results!r}; "
                f"expected a value from 1 to {EXA_MAX_RESULTS}."
            )
            num_results = EXA_DEFAULT_NUM_RESULTS

        search_type = envs.SGLANG_EXA_SEARCH_TYPE.get()
        if search_type not in _SEARCH_TYPES:
            print_warning_once(
                f"Ignoring invalid SGLANG_EXA_SEARCH_TYPE={search_type!r}; "
                f"expected one of {', '.join(sorted(_SEARCH_TYPES))}."
            )
            search_type = EXA_DEFAULT_SEARCH_TYPE

        return cls(
            num_results=num_results,
            search_type=search_type,
            include_highlights=envs.SGLANG_EXA_INCLUDE_HIGHLIGHTS.get(),
        )


class ExaClient(SearchClient):
    provider = "Exa"
    error_class = ExaClientError

    def __init__(
        self,
        api_key: str,
        *,
        config: Optional[ExaSearchConfig] = None,
        base_url: str = EXA_API_BASE_URL,
        timeout: float = 30.0,
    ):
        self.api_key = api_key
        self.config = config or ExaSearchConfig()
        super().__init__(base_url=base_url, timeout=timeout)

    def _headers(self) -> dict[str, str]:
        return {
            "x-api-key": self.api_key,
            "Content-Type": "application/json",
            EXA_INTEGRATION_HEADER: EXA_INTEGRATION_NAME,
        }

    def _build_search_payload(
        self,
        query: str,
        *,
        num_results: int | None = None,
        allowed: list[str],
        excluded: list[str],
    ) -> dict[str, Any]:
        effective_num = self.config.num_results if num_results is None else num_results
        effective_num = max(1, min(int(effective_num), EXA_MAX_RESULTS))
        payload: dict[str, Any] = {
            "query": query,
            "numResults": effective_num,
            "type": self.config.search_type,
        }
        # Exa rejects a payload carrying both lists; any remaining subdomain
        # exclusions under ``allowed`` are applied client-side in search().
        if allowed:
            payload["includeDomains"] = allowed
        elif excluded:
            payload["excludeDomains"] = excluded
        if self.config.include_highlights:
            payload["contents"] = {"highlights": True}
        return payload

    def _search_payload(
        self,
        query: str,
        *,
        num_results: int | None = None,
        domains: list[str] | None = None,
        exclude_domains: list[str] | None = None,
    ) -> dict[str, Any] | None:
        filters = resolve_domain_filters(domains, exclude_domains)
        if filters is None:
            return None
        allowed, excluded = filters
        return self._build_search_payload(
            query, num_results=num_results, allowed=allowed, excluded=excluded
        )

    def _contents_payload(self, urls: list[str]) -> dict[str, Any]:
        payload: dict[str, Any] = {"urls": urls, "text": True}
        if self.config.include_highlights:
            payload["highlights"] = True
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
        del location  # Exa search takes no structured location.
        filters = resolve_domain_filters(domains, exclude_domains)
        if filters is None:
            # The allowlist is exhausted; an unfiltered query would ignore it.
            return {"results": []}
        allowed, excluded = filters
        payload = self._build_search_payload(
            query, num_results=num_results, allowed=allowed, excluded=excluded
        )
        data = await self._post("/search", payload)
        if allowed and excluded and isinstance(data.get("results"), list):
            data = {
                **data,
                "results": [
                    item
                    for item in data["results"]
                    if not (
                        isinstance(item, dict)
                        and url_matches_domains(item.get("url") or "", excluded)
                    )
                ],
            }
        return data

    async def contents(self, urls: list[str]) -> dict[str, Any]:
        return await self._post("/contents", self._contents_payload(urls))
