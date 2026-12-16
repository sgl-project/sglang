# SPDX-License-Identifier: Apache-2.0
"""Provider selection for SGLang's native web search backends."""

from sglang.srt.entrypoints.search.base import SearchClient
from sglang.srt.entrypoints.search.epochal_client import (
    EpochalClient,
    EpochalSearchConfig,
)
from sglang.srt.entrypoints.search.exa_client import ExaClient, ExaSearchConfig
from sglang.srt.environ import envs

SUPPORTED_WEB_SEARCH_PROVIDERS = ("epochal", "exa")
_DISABLED_WEB_SEARCH_PROVIDERS = frozenset({"", "none", "off", "disabled"})


def _clean(value: str | None) -> str | None:
    if value is None:
        return None
    return value.strip() or None


def _selected_provider() -> str | None:
    """Return the configured provider, or None when native web search is off.

    Native web search is opt-in: a server that configures neither a provider nor
    a vendor key never sends model-generated queries to an external API.
    """
    provider = _clean(envs.SGLANG_WEB_SEARCH_PROVIDER.get())
    if provider is not None:
        provider = provider.lower()
        if provider in _DISABLED_WEB_SEARCH_PROVIDERS:
            return None
        if provider not in SUPPORTED_WEB_SEARCH_PROVIDERS:
            choices = ", ".join(
                repr(p) for p in (*SUPPORTED_WEB_SEARCH_PROVIDERS, "none")
            )
            raise ValueError(
                f"SGLANG_WEB_SEARCH_PROVIDER={provider!r} must be one of {choices}"
            )
        return provider

    # Keep an existing EXA_API_KEY deployment on Exa instead of moving its
    # traffic to another provider on upgrade.
    if _clean(envs.EXA_API_KEY.get()):
        return "exa"
    if _clean(envs.EPOCHAL_API_KEY.get()):
        return "epochal"
    return None


def native_web_search_enabled() -> bool:
    """Return True when the operator configured a native web search provider."""
    return _selected_provider() is not None


def create_web_search_backend() -> SearchClient | None:
    """Instantiate the configured web search backend, or None when disabled."""
    provider = _selected_provider()

    if provider is None:
        return None

    if provider == "exa":
        api_key = _clean(envs.EXA_API_KEY.get())
        if not api_key:
            raise ValueError(
                "EXA_API_KEY is required when SGLANG_WEB_SEARCH_PROVIDER=exa"
            )
        return ExaClient(api_key, config=ExaSearchConfig.from_env())

    # Epochal serves a keyless free tier, so EPOCHAL_API_KEY stays optional.
    return EpochalClient(
        _clean(envs.EPOCHAL_API_KEY.get()), config=EpochalSearchConfig.from_env()
    )
