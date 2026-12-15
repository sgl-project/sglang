#!/usr/bin/env python3
"""
Pre-commit hook: stop tests from adding constructor bypasses.

`obj = Scheduler.__new__(Scheduler)` (or `object.__new__(Scheduler)`) followed
by hand-set attributes builds a copy of a production object that skips its
`__init__`. Every new field the constructor gains breaks these copies. Such a
test is either deleted, or the logic it tests moves into a plain module the
test constructs directly.

The `.__new__(...)` calls in the Python files under test/registered/ and
python/sglang/test/ that the change touches are counted before and after it;
the change may not raise the total. Comparing totals keeps moves, renames, and
file splits neutral. The base is the PR's base tip in CI (the merge commit's
first parent, or the previous commit on a push), and the merge base with main
locally.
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
# A fork's clone usually names the upstream repo `upstream`; CI and direct
# clones name it `origin`.
MAIN_REFS = ("upstream/main", "origin/main")


def git(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True)


def has_commit(ref: str) -> bool:
    return git("rev-parse", "-q", "--verify", f"{ref}^{{commit}}").returncode == 0


def find_base(in_ci: bool) -> str | None:
    if in_ci:
        result = git("rev-parse", "-q", "--verify", "HEAD^1^{commit}")
    else:
        mains = [ref for ref in MAIN_REFS if has_commit(ref)]
        if not mains:
            return None
        # A merge being committed already contains MERGE_HEAD's calls.
        merging = ["MERGE_HEAD"] if has_commit("MERGE_HEAD") else []
        result = git("merge-base", "HEAD", *mains, *merging)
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
        # `super().__new__(cls)` inside a class's own `__new__` builds it properly.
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
