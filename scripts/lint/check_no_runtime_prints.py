#!/usr/bin/env python3
"""
Pre-commit hook: diff-ratchet rejecting newly added bare `print()` calls in
core runtime code under `python/sglang/srt/`.

Interactive CLI demos (`entrypoints/ollama/`), debug utilities (`debug_utils/`),
offline weight packers (`model_loader/expert_pack/`), benchmark/test files, and
`if __name__ == "__main__":` blocks are excluded. Totals over the touched files
are compared against the base commit so moves and file splits stay neutral while
existing debt cannot grow.
"""

from __future__ import annotations

import ast
import os
import sys
import warnings
from pathlib import Path

from _diff_ratchet import MAIN_REFS, REPO_ROOT, changed_files, find_base, git
from check_no_bare_pytest_main import is_main_guard

SCAN_PREFIX = "python/sglang/srt/"
EXCLUDED_PREFIXES = (
    "python/sglang/srt/debug_utils/",
    "python/sglang/srt/entrypoints/ollama/",
    "python/sglang/srt/model_loader/expert_pack/",
)


def scanned(path: str) -> bool:
    if not path.startswith(SCAN_PREFIX) or not path.endswith(".py"):
        return False
    if path.startswith(EXCLUDED_PREFIXES):
        return False
    name = Path(path).name
    if name.startswith(("bench_", "test_")) or name.endswith("_test.py"):
        return False
    return True


def scan_source(source: bytes, path: str) -> list[int]:
    tree = ast.parse(source, filename=path)
    lines: list[int] = []

    def walk(node: ast.AST) -> None:
        if isinstance(node, ast.If) and is_main_guard(node.test):
            for stmt in node.orelse:
                walk(stmt)
            return
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "print"
        ):
            lines.append(node.lineno)
        for child in ast.iter_child_nodes(node):
            walk(child)

    walk(tree)
    lines.sort()
    return lines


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
    old_paths, new_paths = changed_files(base, scanned)

    before = 0
    for path in old_paths:
        try:
            before += len(scan_source(git("show", f"{base}:{path}").stdout, path))
        except SyntaxError:
            pass

    after = 0
    sites: list[str] = []
    for path in new_paths:
        try:
            lines = scan_source((REPO_ROOT / path).read_bytes(), path)
        except SyntaxError as e:
            print(f"ERROR: cannot parse {path}: {e}")
            return 1
        after += len(lines)
        if lines:
            sites.append(f"{path}: lines {', '.join(map(str, lines))}")

    if after > before:
        print(
            f"ERROR: this change raises bare `print()` calls in core runtime "
            f"code (`python/sglang/srt/`) from {before} to {after}:"
        )
        for site in sites:
            print(f"  {site}")
        print(
            "Use `logger.*` for permanent runtime logs and remove temporary "
            "debug prints before committing (see .claude/rules/general-code-style.md). "
            "If these came in with a merge of main, fetch main and rerun."
        )
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
