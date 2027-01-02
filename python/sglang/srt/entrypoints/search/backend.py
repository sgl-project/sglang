# SPDX-License-Identifier: Apache-2.0
"""Provider selection for SGLang's native web search backends."""

from sglang.srt.entrypoints.search.base import SearchClient
from sglang.srt.entrypoints.search.epochal_client import (
    EpochalClient,
    EpochalSearchConfig,
)
from sglang.srt.entrypoints.search.exa_client import ExaClient, ExaSearchConfig
from sglang.srt.entrypoints.search.keenable_client import (
    KeenableClient,
    KeenableSearchConfig,
)
from sglang.srt.environ import envs

SUPPORTED_WEB_SEARCH_PROVIDERS = ("epochal", "exa", "keenable")
_DISABLED_WEB_SEARCH_PROVIDERS = frozenset({"", "none", "off", "disabled"})


def _clean(value: str | None) -> str | None:
    return value.strip() or None if value is not None else None


def _selected_provider() -> str | None:
    """The configured provider, or None when native web search is off.

    Search is opt-in: a server that configures neither a provider nor a vendor
    key never sends a model-generated query to an external API.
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

    # An existing EXA_API_KEY deployment keeps its traffic on Exa over upgrade.
    if _clean(envs.EXA_API_KEY.get()):
        return "exa"
    if _clean(envs.EPOCHAL_API_KEY.get()):
        return "epochal"
    if _clean(envs.KEENABLE_API_KEY.get()):
        return "keenable"
    return None


def native_web_search_enabled() -> bool:
    return _selected_provider() is not None


def create_web_search_backend() -> SearchClient | None:
    """The configured web search backend, or None when search is off."""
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
    if provider == "keenable":
        # Keenable serves a keyless public tier, so KEENABLE_API_KEY stays optional.
        return KeenableClient(
            _clean(envs.KEENABLE_API_KEY.get()),
            config=KeenableSearchConfig.from_env(),
        )

    # Epochal serves a keyless free tier, so EPOCHAL_API_KEY stays optional.
    return EpochalClient(
        _clean(envs.EPOCHAL_API_KEY.get()), config=EpochalSearchConfig.from_env()
    )
