#!/usr/bin/env python3
"""
Pre-commit hook: diff-ratchet rejecting newly added test anti-patterns:

1. Constructor bypasses (`X.__new__(...)`, excluding `super().__new__(...)`)
   under `test/registered/` and `python/sglang/test/`.
2. Mock-only `test_*` functions (only `assert_called*` / `call_args*` /
   `call_count` / `called` / `mock_calls` checks, with no observable result,
   state, or error assertion) under `test/registered/`.
3. AST / source-text scans (`ast.parse`, `inspect.getsource`,
   `inspect.getsourcelines`, or `.read_text()` on `__file__` / `.py` source
   paths) under `test/registered/`.
4. Niche-hardware tests (`test/registered/unit/npu/`,
   `test/registered/unit/hardware_backend/{musa,mlu,mlx}/`) registering in
   `base-a-test-cpu`.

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
ALL_SCAN_PATHS = ("test/registered/", "python/sglang/test/")
TEST_ONLY_PATHS = ("test/registered/",)
NICHE_HW_CPU_PATHS = (
    "test/registered/unit/npu/",
    "test/registered/unit/hardware_backend/musa/",
    "test/registered/unit/hardware_backend/mlu/",
    "test/registered/unit/hardware_backend/mlx/",
)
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
MOCK_INSPECT_ATTRS = frozenset(
    {
        "call_args",
        "call_args_list",
        "call_count",
        "called",
        "mock_calls",
    }
)
REAL_ASSERT_ATTRS = frozenset({"raises", "warns", "fail", "approx"})
SOURCE_SCAN_CALLS = {
    ("ast", "parse"),
    ("inspect", "getsource"),
    ("inspect", "getsourcelines"),
}

RULE_MESSAGES = {
    "dunder_new": (
        "`__new__` constructor bypasses in tests",
        "Build the object through its constructor, move the logic under test "
        "into a plain module the test constructs directly, or delete the test "
        "if it guards no invariant another test or an e2e test does not "
        "already cover.",
    ),
    "mock_only": (
        "mock-only test functions (only `assert_called*` / `call_args*` / "
        "`call_count` / `called` / `mock_calls` checks, no observable result "
        "or state check)",
        "Assert an observable return value, state transition, or error, or "
        "drop the test (see .claude/rules/unit-test-admission.md).",
    ),
    "source_scan": (
        "AST/source-scan calls (`ast.parse`, `inspect.getsource`, "
        "`inspect.getsourcelines`, or `.read_text()` on `.py` / `__file__` "
        "paths) in tests",
        "Test behavior instead of code shape, or move a genuine repo-wide "
        "structural check into `scripts/lint/` as a pre-commit hook (see "
        ".claude/rules/unit-test-admission.md).",
    ),
    "niche_hw_cpu_ci": (
        "niche-hardware tests registered in `base-a-test-cpu`",
        "Register hardware-specific tests on their own backend suite instead "
        "of `base-a-test-cpu` (see .claude/rules/unit-test-admission.md).",
    ),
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


def _references_mock_inspect(node: ast.AST) -> bool:
    return any(
        isinstance(sub, ast.Attribute) and sub.attr in MOCK_INSPECT_ATTRS
        for sub in ast.walk(node)
    )


def _is_mock_only_test(func: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    mock_asserts = 0
    real_asserts = 0
    for node in ast.walk(func):
        if isinstance(node, ast.Assert):
            if _references_mock_inspect(node):
                mock_asserts += 1
            else:
                real_asserts += 1
        elif isinstance(node, ast.Call):
            fn = node.func
            if isinstance(fn, ast.Attribute):
                if fn.attr in MOCK_ASSERT_ATTRS:
                    mock_asserts += 1
                elif fn.attr.startswith("assert") or fn.attr in REAL_ASSERT_ATTRS:
                    if _references_mock_inspect(node):
                        mock_asserts += 1
                    else:
                        real_asserts += 1
            elif isinstance(fn, ast.Name):
                if fn.id.startswith("assert") or fn.id in REAL_ASSERT_ATTRS:
                    if _references_mock_inspect(node):
                        mock_asserts += 1
                    else:
                        real_asserts += 1
    return mock_asserts > 0 and real_asserts == 0


def _is_source_read_text(call: ast.Call) -> bool:
    """True when `expr.read_text(...)` reads a Python source file (`__file__` or `.py`)."""
    if not (isinstance(call.func, ast.Attribute) and call.func.attr == "read_text"):
        return False
    for sub in ast.walk(call.func.value):
        if isinstance(sub, ast.Attribute) and sub.attr == "__file__":
            return True
        if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
            if sub.value.endswith(".py") or "python/sglang/" in sub.value:
                return True
    return False


def _is_base_cpu_ci_registration(call: ast.Call) -> bool:
    fn = call.func
    name = (
        fn.id
        if isinstance(fn, ast.Name)
        else (fn.attr if isinstance(fn, ast.Attribute) else None)
    )
    if name != "register_cpu_ci":
        return False
    for kw in call.keywords:
        if (
            kw.arg == "suite"
            and isinstance(kw.value, ast.Constant)
            and kw.value.value == "base-a-test-cpu"
        ):
            return True
    return False


def scan_source(source: bytes, path: str) -> dict[str, list[int]]:
    hits: dict[str, list[int]] = {
        "dunder_new": [],
        "mock_only": [],
        "source_scan": [],
        "niche_hw_cpu_ci": [],
    }
    tree = ast.parse(source, filename=path)
    in_tests = path.startswith(TEST_ONLY_PATHS)
    in_niche_hw = path.startswith(NICHE_HW_CPU_PATHS)

    direct_scan_names: set[str] = set()
    if in_tests:
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module in ("ast", "inspect"):
                for alias in node.names:
                    if (node.module, alias.name) in SOURCE_SCAN_CALLS:
                        direct_scan_names.add(alias.asname or alias.name)

        for node in tree.body:
            if isinstance(
                node, (ast.FunctionDef, ast.AsyncFunctionDef)
            ) and node.name.startswith("test_"):
                if _is_mock_only_test(node):
                    hits["mock_only"].append(node.lineno)
            elif isinstance(node, ast.ClassDef):
                for item in node.body:
                    if isinstance(
                        item, (ast.FunctionDef, ast.AsyncFunctionDef)
                    ) and item.name.startswith("test_"):
                        if _is_mock_only_test(item):
                            hits["mock_only"].append(item.lineno)

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        fn = node.func
        if isinstance(fn, ast.Attribute):
            if fn.attr == "__new__" and not (
                isinstance(fn.value, ast.Call)
                and isinstance(fn.value.func, ast.Name)
                and fn.value.func.id == "super"
            ):
                hits["dunder_new"].append(node.lineno)
            elif in_tests and (
                (
                    isinstance(fn.value, ast.Name)
                    and (fn.value.id, fn.attr) in SOURCE_SCAN_CALLS
                )
                or _is_source_read_text(node)
            ):
                hits["source_scan"].append(node.lineno)
        elif in_tests and isinstance(fn, ast.Name) and fn.id in direct_scan_names:
            hits["source_scan"].append(node.lineno)

        if in_niche_hw and _is_base_cpu_ci_registration(node):
            hits["niche_hw_cpu_ci"].append(node.lineno)

    for lines in hits.values():
        lines.sort()
    return hits


def scanned(path: str) -> bool:
    return path.startswith(ALL_SCAN_PATHS) and path.endswith(".py")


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

    before = {rule: 0 for rule in RULE_MESSAGES}
    for path in old_paths:
        try:
            hits = scan_source(git("show", f"{base}:{path}").stdout, path)
            for rule, lines in hits.items():
                before[rule] += len(lines)
        except SyntaxError:
            pass  # An unparsable base counts as none: stricter, never looser.

    after = {rule: 0 for rule in RULE_MESSAGES}
    sites: dict[str, list[str]] = {rule: [] for rule in RULE_MESSAGES}
    for path in new_paths:
        try:
            hits = scan_source((REPO_ROOT / path).read_bytes(), path)
        except SyntaxError as e:
            print(f"ERROR: cannot parse {path}: {e}")
            return 1
        for rule, lines in hits.items():
            after[rule] += len(lines)
            if lines:
                sites[rule].append(f"{path}: lines {', '.join(map(str, lines))}")

    failed = False
    for rule, (label, advice) in RULE_MESSAGES.items():
        if after[rule] > before[rule]:
            failed = True
            print(
                f"ERROR: this change raises {label} from {before[rule]} to "
                f"{after[rule]}:"
            )
            for line in sites[rule]:
                print(f"  {line}")
            print(
                f"{advice} If these came in with a merge of main, fetch main and rerun."
            )

    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
