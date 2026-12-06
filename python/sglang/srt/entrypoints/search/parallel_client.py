# SPDX-License-Identifier: Apache-2.0
from typing import Any

import aiohttp


class ParallelClient:
    def __init__(
        self,
        api_key: str,
        *,
        base_url: str = "https://api.parallel.ai",
        timeout: float = 30.0,
    ):
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self._timeout = aiohttp.ClientTimeout(total=timeout)
        self._session: aiohttp.ClientSession | None = None

    async def search(self, query: str) -> dict[str, Any]:
        data = await self._post(
            "/v1/search",
            {
                "search_queries": [query],
                "mode": "fast",
                "advanced_settings": {"max_results": 10},
            },
        )
        return {
            "requestId": data.get("search_id"),
            "results": [self._browser_result(item) for item in data["results"]],
        }

    async def contents(self, urls: list[str]) -> dict[str, Any]:
        data = await self._post(
            "/v1/extract",
            {"urls": urls, "advanced_settings": {"full_content": True}},
        )
        return {
            "results": [self._browser_result(item) for item in data["results"]],
        }

    @staticmethod
    def _browser_result(item: dict[str, Any]) -> dict[str, Any]:
        return {
            "url": item["url"],
            "title": item.get("title"),
            "highlights": item.get("excerpts"),
            "text": item.get("full_content"),
        }

    async def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        if self._session is None:
            self._session = aiohttp.ClientSession(
                headers={"x-api-key": self._api_key}, timeout=self._timeout
            )
        async with self._session.post(
            f"{self._base_url}{path}", json=payload, allow_redirects=False
        ) as response:
            if response.status == 401:
                raise RuntimeError(
                    "Parallel API returned HTTP 401. Check PARALLEL_API_KEY "
                    "on the SGLang server."
                )
            if response.status != 200:
                raise RuntimeError(f"Parallel API returned HTTP {response.status}")
            return await response.json()

    async def close(self) -> None:
        if self._session is not None:
            await self._session.close()
            self._session = None
