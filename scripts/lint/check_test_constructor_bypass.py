#!/usr/bin/env python3
"""
Pre-commit hook: a change may not add `.__new__(...)` calls to tests.

`Scheduler.__new__(Scheduler)` plus hand-set attributes copies a production
object without its `__init__`, and every new constructor field breaks the copy.
Totals over the touched files are compared, so moves and file splits stay
neutral.
"""

from __future__ import annotations

import ast
import os
import subprocess
import sys
import warnings
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SCAN_PATHS = ("test/registered/", "python/sglang/test/")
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


def dunder_new_call_lines(source: bytes, name: str) -> list[int]:
    if b"__new__" not in source:
        return []
    tree = ast.parse(source, filename=name)
    return sorted(
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "__new__"
        # A class's own `__new__` calling `super().__new__(cls)` is not a bypass.
        and not (
            isinstance(node.func.value, ast.Call)
            and isinstance(node.func.value.func, ast.Name)
            and node.func.value.func.id == "super"
        )
    )


def scanned(path: str) -> bool:
    return path.startswith(SCAN_PATHS) and path.endswith(".py")


def changed_files(base: str) -> tuple[list[str], list[str]]:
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


def main() -> int:
    in_ci = bool(os.environ.get("GITHUB_ACTIONS"))
    base = find_base(in_ci)
    if base is None:
        if in_ci:
            print("ERROR: no base commit to compare with; check out with history.")
            return 1
        refs = " or ".join(MAIN_REFS)
        print(f"NOTE: skipped, no {refs} to compare with; CI runs this check.")
        return 0

    # Old escape sequences in some tests are not this check's business.
    warnings.simplefilter("ignore", SyntaxWarning)
    old_paths, new_paths = changed_files(base)
    before = 0
    for path in old_paths:
        try:
            before += len(
                dunder_new_call_lines(git("show", f"{base}:{path}").stdout, path)
            )
        except SyntaxError:
            pass  # An unparsable base counts as none: stricter, never looser.
    after = 0
    sites = []
    for path in new_paths:
        try:
            lines = dunder_new_call_lines((REPO_ROOT / path).read_bytes(), path)
        except SyntaxError as e:
            print(f"ERROR: cannot parse {path}: {e}")
            return 1
        after += len(lines)
        if lines:
            sites.append(f"{path}: lines {', '.join(map(str, lines))}")

    if after > before:
        print(
            f"ERROR: this change raises the `__new__` calls in tests from {before} "
            f"to {after}; they build objects while skipping the constructor:"
        )
        for line in sites:
            print(f"  {line}")
        print(
            "Build the object through its constructor, or move the logic under "
            "test into a plain module the test constructs directly, or delete the "
            "test if it guards no invariant another test or an e2e test does not "
            "already cover. If these calls came in with a merge of main, fetch "
            "main and rerun."
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
