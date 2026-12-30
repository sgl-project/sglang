"""Read-only capability discovery for an active Live Update engine."""

from __future__ import annotations

from collections.abc import Sequence

import msgspec
from sglang_live_update.contracts import (
    FRAMEWORK_SELF_PREFIXES,
    INITIALIZERS,
    STARTUP_ONLY_PREFIXES,
    is_startup_only,
)
from sglang_live_update.diagnostics import REFUSAL_CODES
from sglang_live_update.plan import Evidence, _epoch, startup_use
from sglang_live_update.recorder import ProcessRole, Stage, StageRecord
from sglang_live_update.source_tree import SourceTree


class Capabilities(msgspec.Struct, frozen=True):
    capability_epoch: str
    tree_digest: str
    ready: bool
    live_roles: tuple[str, ...]
    live_entries: dict[str, list[str]]
    boundaries: dict[str, tuple[str, ...]]
    rules_summary: dict[str, bool]
    refusal_codes: dict[str, dict]


def capabilities(
    records: Sequence[StageRecord],
    source_tree: SourceTree | None = None,
    *,
    tree_digest: str = "",
    expected_processes=(),
    backend_certified: bool = False,
    allow_live_runtime: bool = False,
) -> Capabilities:
    if source_tree:
        tree_digest = source_tree.active_digest()
    flags = backend_certified, allow_live_runtime
    evidence = Evidence(records, expected_processes, *flags)
    ready = bool(evidence.ranks) and not evidence.errors
    live_roles = tuple(
        role.value
        for role in (ProcessRole.RANK, ProcessRole.DETOKENIZER, ProcessRole.HTTP)
        if evidence.loaded_by_role[role]
    )
    # Candidates are hints. Only a fresh check authorizes a concrete edit.
    entries = {}
    blocked = set(evidence.pinned)
    for symbols in evidence.role_stages.values():
        for key, stages in symbols.items():
            if startup_use(stages) or Stage.BACKENDS in stages:
                blocked.add(key)
    if ready:
        for role in live_roles:
            for key in evidence.role_stages[ProcessRole(role)]:
                path, _, name = key.partition("::")
                if key in blocked or "<" in key or is_startup_only(path):
                    continue
                if name.split(".")[-1] in INITIALIZERS:
                    continue
                entries.setdefault(key, []).append(role)
    return Capabilities(
        capability_epoch=_epoch(records, tree_digest, *flags, expected_processes),
        tree_digest=tree_digest,
        ready=ready,
        live_roles=live_roles,
        live_entries=entries,
        boundaries={
            "framework_self": FRAMEWORK_SELF_PREFIXES,
            "startup_only": STARTUP_ONLY_PREFIXES,
        },
        rules_summary={
            "allow_async_and_generators": True,
            "allow_nested_functions_and_lambdas": True,
            "allow_http_and_detokenizer_swap": True,
            "allow_new_private_helpers": True,
            "allow_loaded_imports": True,
            "allow_signature_changes": False,
            "allow_optional_parameters": True,
            "allow_new_methods": True,
            "allow_fallback_default": False,
        },
        refusal_codes={code: spec.copy() for code, spec in REFUSAL_CODES.items()},
    )


build_capabilities = capabilities
