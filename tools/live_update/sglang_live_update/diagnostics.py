"""Machine-readable refusal diagnostics shared by check, plan, and capabilities."""

from __future__ import annotations

from functools import lru_cache

from sglang.srt.live_update.plan import Diagnostic


def _rule(category, reason, risk, rewrite):
    return {
        "category": category,
        "reason": reason,
        "risk": risk,
        "rewrite": rewrite,
        "rewrite_allowed": category == "REWRITE",
    }


REFUSAL_CODES = {
    "LU_SIGNATURE_CHANGED": _rule(
        "REWRITE",
        "Signature changed",
        "Stale defaults or call ABI",
        "Keep function signature",
    ),
    "LU_KERNEL_SIGNATURE_CHANGED": _rule(
        "REWRITE", "Kernel signature changed", "ABI drift", "Keep kernel ABI"
    ),
    "LU_LAYOUT_CHANGED": _rule(
        "REWRITE",
        "Module/class layout changed",
        "Stale top-level state",
        "Edit inside function bodies",
    ),
    "LU_IMPORT_NOT_READY": _rule(
        "REWRITE",
        "Import unavailable",
        "Unloaded module",
        "Reuse an already-loaded module",
    ),
    "LU_NEW_HELPER": _rule(
        "REWRITE",
        "Unsupported new helper",
        "Unbound helper",
        "Inline the calculation or use a private helper if no method dispatch is needed",
    ),
    "LU_OPAQUE_TARGET": _rule(
        "RESTART",
        "Opaque callable target",
        "Wrapper hides __code__",
        "Restart owner process",
    ),
    "LU_KERNEL_UNCERTIFIED": _rule(
        "RESTART",
        "Unsupported kernel file",
        "No live kernel adapter",
        "Restart workers",
    ),
    "LU_FILE_ADDED_DELETED": _rule(
        "RESTART",
        "File added or deleted",
        "Module tree changed",
        "Restart owner process",
    ),
    "LU_DERIVED_STATE": _rule(
        "RESTART",
        "Cached instance field",
        "Old value may survive the edit",
        "Restart the owner and compare a cache hit against the new build",
    ),
    "LU_BUFFER_TARGET": _rule(
        "RESTART",
        "New buffer destination",
        "A live object may retain the change",
        "Rebuild the owning process",
    ),
    "LU_PINNED": _rule(
        "RESTART",
        "Active frame",
        "Old code remains in use",
        "Restart the owning process",
    ),
    "LU_STARTUP_ONLY": _rule(
        "RESTART",
        "Startup/constructor code changed",
        "Already executed at boot",
        "Restart owner process",
    ),
    "LU_RESTART_REQUIRED": _rule(
        "RESTART", "Restart required", "Non-swappable state", "Restart workers"
    ),
    "LU_PROVENANCE_GAP": _rule(
        "REFRESH",
        "Incomplete stage evidence",
        "Missing stage record",
        "Refresh evidence or restart",
    ),
    "LU_STALE_CAPABILITY": _rule(
        "REFRESH",
        "Stale digest or epoch",
        "Source tree changed",
        "Refresh status and retry",
    ),
    "LU_INVALID_SOURCE": _rule(
        "INVALID", "Invalid source or path", "Syntax/path error", "Fix source"
    ),
}


@lru_cache(maxsize=4096)
def diagnostic(code, path, symbol, detail, fallback):
    fields = REFUSAL_CODES[code].copy()
    if detail:
        fields["reason"] += f" ({detail})"
    return Diagnostic(code=code, path=path, symbol=symbol, fallback=fallback, **fields)
