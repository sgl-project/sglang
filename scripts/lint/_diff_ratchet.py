"""Shared git diff-ratchet helpers for pre-commit lint hooks."""

from __future__ import annotations

import os
import subprocess
from collections.abc import Callable
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
# Fork clones name the upstream repo `upstream`.
MAIN_REFS = ("upstream/main", "origin/main")


def git(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True)


def has_commit(ref: str) -> bool:
    return git("rev-parse", "-q", "--verify", f"{ref}^{{commit}}").returncode == 0


def find_base(in_ci: bool) -> str | None:
    if in_ci:
        # A PR's merge commit has the base tip as first parent; a push, the previous commit.
        result = git("rev-parse", "-q", "--verify", "HEAD^1^{commit}")
    else:
        mains = [ref for ref in MAIN_REFS if has_commit(ref)]
        if not mains:
            return None
        # During a sync, HEAD is still the topic tip. Compare with the incoming
        # main tree even if main has advanced since the merge started.
        if has_commit("MERGE_HEAD") and any(
            git("merge-base", "--is-ancestor", "MERGE_HEAD", ref).returncode == 0
            for ref in mains
        ):
            result = git("rev-parse", "--verify", "MERGE_HEAD^{commit}")
        else:
            result = git("merge-base", "HEAD", *mains)
    return result.stdout.decode().strip() if result.returncode == 0 else None


def changed_files(
    base: str, scanned: Callable[[str], bool]
) -> tuple[list[str], list[str]]:
    """Scanned paths the change touches, as they were at base and as they are now."""
    fields = git("diff", "-M", "--name-status", "-z", base).stdout.split(b"\0")
    before, after = [], []
    i = 0
    while i < len(fields) - 1:
        status = fields[i].decode()[0]
        if status in "RC":
            old, new = os.fsdecode(fields[i + 1]), os.fsdecode(fields[i + 2])
            i += 3
        else:
            old = new = os.fsdecode(fields[i + 1])
            i += 2
        if status in "DMR" and scanned(old):
            before.append(old)
        if status in "AMRC" and scanned(new):
            after.append(new)
    return before, after
