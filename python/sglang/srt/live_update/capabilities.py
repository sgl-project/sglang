"""Read-only discovery for a single process roster and active source digest."""

from __future__ import annotations

from collections.abc import Sequence

import msgspec

from sglang.srt.live_update.contracts import RESTART_POLICY
from sglang.srt.live_update.diagnostics import REFUSAL_CODES
from sglang.srt.live_update.plan import Level, _epoch, _Evidence
from sglang.srt.live_update.recorder import Stage, StageRecord
from sglang.srt.live_update.source_tree import SourceTree


class ActiveEntry(msgspec.Struct, frozen=True):
    path: str
    symbol: str
    expected_level: Level
    owner: str
    mode: str
    profile: str
    stages: tuple[Stage, ...]
    rewrite_hints: tuple[str, ...]
    reenter_event_loop: bool


class Capabilities(msgspec.Struct, frozen=True):
    capability_epoch: str
    tree_digest: str
    ready: bool
    live_entries: tuple[ActiveEntry, ...]
    restart_policy: dict[str, tuple[str, ...]]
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
    prefix: str = "",
) -> Capabilities:
    """Eligibility precedes diff-specific dependency and effect checks."""
    if source_tree:
        tree_digest = source_tree.active_digest()
    flags = backend_certified, allow_live_runtime
    evidence = _Evidence(records, expected_processes, *flags)
    ready = bool(evidence.ranks) and not evidence.errors
    entries = []
    for key, grant in sorted(evidence.grants.items()):
        path, symbol = key.split("::", 1)
        if not ready or not path.startswith(prefix):
            continue
        ob, reasons = evidence.entry(key)
        if not reasons and not evidence.data[path]:
            stages = tuple(sorted(evidence.stages.get(key, ())))
            hints = grant.rewrite_hints or ("Preserve interface and bindings",)
            entries.append(
                ActiveEntry(
                    path,
                    symbol,
                    ob.level,
                    grant.owner,
                    grant.mode,
                    grant.profile,
                    stages,
                    hints,
                    ob.reenter_event_loop,
                )
            )
    return Capabilities(
        _epoch(records, tree_digest, *flags, expected_processes),
        tree_digest,
        ready,
        tuple(entries),
        {owner.value: prefixes for owner, prefixes in RESTART_POLICY.items()},
        {
            "allow_new_helpers": True,
            "private_single_hop_only": True,
            "allow_new_imports": True,
            "loaded_bindings_only": True,
            "allow_signature_changes": False,
            "file_changes_require_restart": True,
            "allow_fallback_default": False,
            "external_full_restart": True,
        },
        {code: spec.copy() for code, spec in REFUSAL_CODES.items()},
    )


build_capabilities = capabilities
