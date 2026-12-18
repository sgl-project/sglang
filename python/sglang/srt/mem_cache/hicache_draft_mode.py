from __future__ import annotations

VALID_HICACHE_DRAFT_MODES = ("auto", "packed", "sidecar")


def normalize_hicache_draft_mode(value: str) -> str:
    mode = (value or "auto").strip().lower()
    if mode not in VALID_HICACHE_DRAFT_MODES:
        raise ValueError(
            "SGLANG_HICACHE_DRAFT_MODE must be one of "
            f"{VALID_HICACHE_DRAFT_MODES}; got {value!r}."
        )
    return mode


def resolve_hicache_draft_mode(
    *,
    mode: str,
    packable: bool,
    disable_packed_mtp: bool,
) -> str:
    """Resolve the configured draft placement against this draft's layout.

    ``auto`` keeps the upstream default (pack when supported, sidecar
    otherwise). ``packed`` and ``sidecar`` are explicit and must not silently
    fall back: packed on an unsupported draft raises instead of degrading.
    ``disable_packed_mtp`` is the legacy alias for ``sidecar``.
    """
    mode = normalize_hicache_draft_mode(mode)
    if mode == "sidecar":
        return "sidecar"
    if mode == "packed":
        if not packable:
            raise ValueError(
                "SGLANG_HICACHE_DRAFT_MODE=packed, but this MTP draft cannot be "
                "packed into the target page (unsupported speculative algorithm "
                "or draft layout). Use sidecar or auto."
            )
        return "packed"
    if disable_packed_mtp:
        return "sidecar"
    return "packed" if packable else "sidecar"
