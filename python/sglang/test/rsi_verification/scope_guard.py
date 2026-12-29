"""Diff-jail validator ensuring auto-mergeable RSI policy PRs never touch mechanism files."""

from __future__ import annotations

import fnmatch
from pathlib import PurePosixPath
from typing import Iterable, List

ALLOWED_RSI_POLICY_GLOBS = (
    "python/sglang/srt/policies/*.py",
    "python/sglang/srt/policies/**/*.py",
    "test/registered/unit/managers/test_*policy*.py",
    "test/registered/unit/mem_cache/test_*policy*.py",
)


def is_allowed_rsi_policy_path(rel_path: str) -> bool:
    norm = PurePosixPath(rel_path.strip().lstrip("./")).as_posix()
    if not norm or ".." in PurePosixPath(norm).parts:
        return False
    return any(fnmatch.fnmatch(norm, pat) for pat in ALLOWED_RSI_POLICY_GLOBS)


def verify_rsi_diff_scope(changed_paths: Iterable[str]) -> List[str]:
    """Return all changed paths that violate the Tier A RSI auto-merge allowlist."""
    forbidden: List[str] = []
    for raw in changed_paths:
        cleaned = raw.strip()
        if not cleaned:
            continue
        if not is_allowed_rsi_policy_path(cleaned):
            forbidden.append(cleaned)
    return forbidden
