"""Stable, machine-readable refusal protocol shared by check and capabilities."""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

import msgspec


class Diagnostic(msgspec.Struct, frozen=True):
    code: str
    category: Literal["REWRITE", "RESTART", "REFRESH", "INVALID"]
    path: str
    symbol: str
    reason: str
    risk: str
    rewrite: str
    rewrite_allowed: bool
    fallback: str | None


# Every refusal has exactly one category, including for mixed changes.
def _rule(category, reason, risk, rewrite):
    return {
        "category": category,
        "reason": reason,
        "risk": risk,
        "rewrite": rewrite,
        "rewrite_allowed": category == "REWRITE",
    }


REFUSAL_CODES = {
    "LU_NEW_HELPER": _rule(
        "REWRITE", "New definition", "Stale bindings", "Inline pure helpers"
    ),
    "LU_TOP_IMPORT": _rule(
        "REWRITE", "Import changed", "Stale globals", "Reuse a binding"
    ),
    "LU_IMPORT_NOT_READY": _rule(
        "REWRITE", "Import unavailable", "New module", "Reuse a binding"
    ),
    "LU_SIGNATURE_CHANGED": _rule(
        "REWRITE", "Signature changed", "Stale defaults", "Keep the API"
    ),
    "LU_KERNEL_SIGNATURE_CHANGED": _rule(
        "REWRITE", "Kernel changed", "ABI drift", "Keep the ABI"
    ),
    "LU_LAYOUT_CHANGED": _rule(
        "REWRITE", "Layout changed", "Stale state", "Keep definition order"
    ),
    "LU_NEW_CLOSURE": _rule(
        "REWRITE", "Closure changed", "Stale captures", "Use local values"
    ),
    "LU_NOT_ALLOWLISTED": _rule(
        "REWRITE", "No grant", "Unknown use", "Use an active entry"
    ),
    "LU_NOT_OBSERVED": _rule(
        "RESTART", "No observations", "Unknown use", "Exercise and recheck"
    ),
    "LU_PARENT_CONSUMER": _rule(
        "RESTART", "HTTP use", "Stale parent", "Restart externally"
    ),
    "LU_UNKNOWN_OWNER": _rule(
        "RESTART", "Unknown owner", "Stale code", "Restart externally"
    ),
    "LU_WEIGHT_DEPENDENCY": _rule(
        "RESTART", "Weight producer", "Stale snapshot", "Reload weights"
    ),
    "LU_PERSISTENT_EFFECT": _rule(
        "RESTART", "Persistent write", "Stale state", "Restart owner"
    ),
    "LU_OPAQUE_TARGET": _rule(
        "RESTART", "Opaque target", "Stale wrapper", "Restart workers"
    ),
    "LU_KERNEL_UNCERTIFIED": _rule(
        "RESTART", "No adapter", "Stale build", "Rebuild kernel"
    ),
    "LU_FILE_ADDED_DELETED": _rule(
        "RESTART", "File set changed", "Stale imports", "Restart owner"
    ),
    "LU_POLICY_CHANGED": _rule(
        "RESTART", "Grant changed", "Self-authorization", "Rebuild baseline"
    ),
    "LU_DERIVED_STATE": _rule(
        "RESTART", "Derived state", "Cached value", "Restart owner"
    ),
    "LU_RESTART_REQUIRED": _rule(
        "RESTART", "Worker state", "Stale state", "Restart workers"
    ),
    "LU_PROVENANCE_GAP": _rule(
        "REFRESH", "Evidence gap", "Missed build", "Restore coverage"
    ),
    "LU_STALE_CAPABILITY": _rule(
        "REFRESH", "Epoch drift", "Stale check", "Refresh and recheck"
    ),
    "LU_INVALID_SOURCE": _rule(
        "INVALID", "Invalid input", "Import failure", "Fix source"
    ),
}


# Reuse immutable messages across ranks without caching their admission decisions.
@lru_cache(maxsize=4096)
def diagnostic(code, path, symbol, detail, fallback):
    fields = REFUSAL_CODES[code].copy()
    if detail:
        fields["reason"] += f" ({detail})"
    return Diagnostic(code=code, path=path, symbol=symbol, fallback=fallback, **fields)
