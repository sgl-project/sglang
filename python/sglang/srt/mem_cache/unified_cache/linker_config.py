"""Serializable configuration for the dynamic linker backend.

Keep validation free of backend and device imports: argument parsing also runs
in the frontend, while the plugin is imported only in the cache-owning worker.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


def parse_linker_load_options(
    config: dict[str, Any] | None,
) -> tuple[str, str, bool, dict[str, Any]]:
    """Separate common load options from backend-specific configuration."""
    if config is not None and not isinstance(config, dict):
        raise ValueError(
            "--unified-cache-external-linker-config must be a JSON object."
        )
    backend_config = dict(config or {})
    load_mode = backend_config.pop("load_mode", "layer_wise")
    prefetch_policy = backend_config.pop("prefetch_policy", "timeout")
    prefetch_async_lookup = backend_config.pop("prefetch_async_lookup", False)
    if load_mode not in ("layer_wise", "prefetch", "owned"):
        raise ValueError(f"Invalid linker load_mode: {load_mode!r}.")
    if prefetch_policy not in ("best_effort", "wait_complete", "timeout"):
        raise ValueError(f"Invalid linker prefetch_policy: {prefetch_policy!r}.")
    # Mooncake backend: keep draft KV in the store for the last N tokens of a
    # prompt only (0: every page). Needs request-owned loads.
    draft_tail_tokens = backend_config.get("draft_tail_tokens", 0)
    if (
        isinstance(draft_tail_tokens, bool)
        or not isinstance(draft_tail_tokens, int)
        or draft_tail_tokens < 0
    ):
        raise ValueError("Linker draft_tail_tokens must be a non-negative integer.")
    if draft_tail_tokens and load_mode != "owned":
        raise ValueError("Linker draft_tail_tokens needs load_mode 'owned'.")
    if not isinstance(prefetch_async_lookup, bool):
        raise ValueError("Linker prefetch_async_lookup must be a boolean.")
    # Mooncake backend: store the pools of a page as one object, or as two
    # objects cut on an allocator size bin.
    for key in ("pack_page_objects", "pack_page_split"):
        if not isinstance(backend_config.get(key, False), bool):
            raise ValueError(f"Linker {key} must be a boolean.")
    if backend_config.get("pack_page_split") and not backend_config.get(
        "pack_page_objects"
    ):
        raise ValueError("Linker pack_page_split needs pack_page_objects.")
    return load_mode, prefetch_policy, prefetch_async_lookup, backend_config


@dataclass(frozen=True)
class UnifiedCacheLinkerConfig:
    linker: str
    linker_module_path: str
    linker_extra_config: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, value: dict[str, Any] | None) -> UnifiedCacheLinkerConfig:
        flag = "--unified-cache-external-linker-config"
        if not isinstance(value, dict):
            raise ValueError(f"{flag} must be a JSON object.")
        unknown = value.keys() - cls.__dataclass_fields__.keys()
        if unknown:
            raise ValueError(f"{flag}: unknown fields: {sorted(unknown)}")
        for name in ("linker", "linker_module_path"):
            entry = value.get(name)
            if not isinstance(entry, str) or not entry.strip():
                raise ValueError(f"{flag}: {name} must be a non-empty string.")
        extra = value.get("linker_extra_config", {})
        if not isinstance(extra, dict):
            raise ValueError(f"{flag}: linker_extra_config must be a JSON object.")
        return cls(value["linker"], value["linker_module_path"], dict(extra))
