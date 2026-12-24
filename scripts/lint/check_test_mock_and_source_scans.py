#!/usr/bin/env python3
"""
Pre-commit hook: a change may not add mock-only test functions or AST/source
scans (`ast.parse`, `inspect.getsource`, `inspect.getsourcelines`) to tests.

Totals over the touched files are compared against the base commit, so moves
and file splits stay neutral while existing debt cannot grow.
"""

from __future__ import annotations

import ast
import os
import subprocess
import sys
import warnings
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SCAN_PATHS = ("test/registered/",)
# Fork clones name the upstream repo `upstream`.
MAIN_REFS = ("upstream/main", "origin/main")

MOCK_ASSERT_ATTRS = frozenset(
    {
        "assert_called",
        "assert_called_once",
        "assert_called_with",
        "assert_called_once_with",
        "assert_any_call",
        "assert_has_calls",
        "assert_not_called",
    }
)
REAL_ASSERT_ATTRS = frozenset({"raises", "warns", "fail", "approx"})
SOURCE_SCAN_CALLS = {
    ("ast", "parse"),
    ("inspect", "getsource"),
    ("inspect", "getsourcelines"),
}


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
        # A merge being committed already contains MERGE_HEAD's calls.
        merging = ["MERGE_HEAD"] if has_commit("MERGE_HEAD") else []
        result = git("merge-base", "HEAD", *mains, *merging)
    return result.stdout.decode().strip() if result.returncode == 0 else None


def _iter_test_functions(tree: ast.Module):
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name.startswith("test_"):
                yield node
        elif isinstance(node, ast.ClassDef):
            for item in node.body:
                if isinstance(
                    item, (ast.FunctionDef, ast.AsyncFunctionDef)
                ) and item.name.startswith("test_"):
                    yield item


def _is_mock_only_test(func: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    mock_asserts = 0
    real_asserts = 0
    for node in ast.walk(func):
        if isinstance(node, ast.Assert):
            real_asserts += 1
        elif isinstance(node, ast.Call):
            fn = node.func
            if isinstance(fn, ast.Attribute):
                if fn.attr in MOCK_ASSERT_ATTRS:
                    mock_asserts += 1
                elif fn.attr.startswith("assert") or fn.attr in REAL_ASSERT_ATTRS:
                    real_asserts += 1
            elif isinstance(fn, ast.Name):
                if fn.id.startswith("assert") or fn.id in REAL_ASSERT_ATTRS:
                    real_asserts += 1
    return mock_asserts > 0 and real_asserts == 0


def _imported_source_scan_names(tree: ast.Module) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module in ("ast", "inspect"):
            for alias in node.names:
                if (node.module, alias.name) in SOURCE_SCAN_CALLS:
                    names.add(alias.asname or alias.name)
    return names


def scan_source(source: bytes, name: str) -> tuple[list[int], list[int]]:
    tree = ast.parse(source, filename=name)

    mock_only_lines = sorted(
        func.lineno for func in _iter_test_functions(tree) if _is_mock_only_test(func)
    )

    direct_scan_names = _imported_source_scan_names(tree)
    source_scan_lines: list[int] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        fn = node.func
        if (
            isinstance(fn, ast.Attribute)
            and isinstance(fn.value, ast.Name)
            and (fn.value.id, fn.attr) in SOURCE_SCAN_CALLS
        ):
            source_scan_lines.append(node.lineno)
        elif isinstance(fn, ast.Name) and fn.id in direct_scan_names:
            source_scan_lines.append(node.lineno)
    source_scan_lines.sort()

    return mock_only_lines, source_scan_lines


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

    warnings.simplefilter("ignore", SyntaxWarning)
    old_paths, new_paths = changed_files(base)

    before_mock = 0
    before_scan = 0
    for path in old_paths:
        try:
            mock_lines, scan_lines = scan_source(
                git("show", f"{base}:{path}").stdout, path
            )
            before_mock += len(mock_lines)
            before_scan += len(scan_lines)
        except SyntaxError:
            pass  # An unparsable base counts as none: stricter, never looser.

    after_mock = 0
    after_scan = 0
    mock_sites: list[str] = []
    scan_sites: list[str] = []
    for path in new_paths:
        try:
            mock_lines, scan_lines = scan_source((REPO_ROOT / path).read_bytes(), path)
        except SyntaxError as e:
            print(f"ERROR: cannot parse {path}: {e}")
            return 1
        after_mock += len(mock_lines)
        after_scan += len(scan_lines)
        if mock_lines:
            mock_sites.append(f"{path}: lines {', '.join(map(str, mock_lines))}")
        if scan_lines:
            scan_sites.append(f"{path}: lines {', '.join(map(str, scan_lines))}")

    failed = False
    if after_mock > before_mock:
        failed = True
        print(
            f"ERROR: this change raises mock-only test functions from {before_mock} "
            f"to {after_mock} (only `assert_called*` assertions, no observable "
            f"result or state check):"
        )
        for line in mock_sites:
            print(f"  {line}")
        print(
            "Assert an observable return value, state transition, or error, or "
            "drop the test (see .claude/rules/unit-test-admission.md). If these "
            "came in with a merge of main, fetch main and rerun."
        )

    if after_scan > before_scan:
        failed = True
        print(
            f"ERROR: this change raises AST/source-scan calls (`ast.parse`, "
            f"`inspect.getsource`, `inspect.getsourcelines`) in tests from "
            f"{before_scan} to {after_scan}:"
        )
        for line in scan_sites:
            print(f"  {line}")
        print(
            "Test behavior instead of code shape, or move a genuine repo-wide "
            "structural check into `scripts/lint/` as a pre-commit hook (see "
            ".claude/rules/unit-test-admission.md). If these came in with a "
            "merge of main, fetch main and rerun."
        )

    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
