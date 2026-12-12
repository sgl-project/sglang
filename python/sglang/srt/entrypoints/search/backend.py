# SPDX-License-Identifier: Apache-2.0
"""Provider selection for SGLang's native web search backends."""

from sglang.srt.entrypoints.search.base import SearchClient
from sglang.srt.entrypoints.search.epochal_client import (
    EpochalClient,
    EpochalSearchConfig,
)
from sglang.srt.entrypoints.search.exa_client import (
    ExaClient,
    ExaSearchConfig,
)
from sglang.srt.environ import envs

DEFAULT_WEB_SEARCH_PROVIDER = "epochal"
SUPPORTED_WEB_SEARCH_PROVIDERS = ("epochal", "exa")
DISABLED_WEB_SEARCH_PROVIDERS = frozenset({"none", "off", "disabled"})


def _clean(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = value.strip()
    return cleaned or None


def _selected_provider() -> str:
    raw = _clean(envs.SGLANG_WEB_SEARCH_PROVIDER.get())
    return raw.lower() if raw else DEFAULT_WEB_SEARCH_PROVIDER


def native_web_search_enabled() -> bool:
    """Return True unless native web search is disabled via ``SGLANG_WEB_SEARCH_PROVIDER``."""
    return _selected_provider() not in DISABLED_WEB_SEARCH_PROVIDERS


def create_web_search_backend() -> SearchClient | None:
    """Instantiate the configured web search backend."""
    provider = _selected_provider()

    if provider in DISABLED_WEB_SEARCH_PROVIDERS:
        return None

    if provider == "epochal":
        return EpochalClient(
            _clean(envs.EPOCHAL_API_KEY.get()),
            config=EpochalSearchConfig.from_env(),
        )

    if provider == "exa":
        api_key = _clean(envs.EXA_API_KEY.get())
        if not api_key:
            raise ValueError(
                "EXA_API_KEY is required when SGLANG_WEB_SEARCH_PROVIDER=exa"
            )
        return ExaClient(api_key, config=ExaSearchConfig.from_env())

    choices = ", ".join(repr(p) for p in (*SUPPORTED_WEB_SEARCH_PROVIDERS, "none"))
    raise ValueError(f"SGLANG_WEB_SEARCH_PROVIDER must be one of {choices}")
