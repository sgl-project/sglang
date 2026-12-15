#!/usr/bin/env python3
"""
Pre-commit hook: stop tests from adding constructor bypasses.

`obj = Scheduler.__new__(Scheduler)` (or `object.__new__(Scheduler)`) followed
by hand-set attributes builds a copy of a production object that skips its
`__init__`. Every new field the constructor gains breaks these copies. Such a
test is either deleted, or the logic it tests moves into a plain module the
test constructs directly.

Every `.__new__(...)` call in the tracked Python files under test/registered/
and python/sglang/test/ is counted per file and ratcheted against a checked-in
baseline: a file may not exceed its entry, and a file without an entry may
have none. An entry above the current count only prints a note asking for
`--update`, so a change that removes bypasses never fails this check.
"""

import argparse
import ast
import json
import subprocess
import sys
import warnings
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SCAN_GLOBS = ("test/registered/*.py", "python/sglang/test/*.py")
BASELINE = Path(__file__).resolve().with_name("test_constructor_bypass_baseline.json")
UPDATE_CMD = "python3 scripts/lint/check_test_constructor_bypass.py --update"


def new_call_lines(tree: ast.AST) -> list[int]:
    return sorted(
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "__new__"
    )


def current_sites() -> dict[str, list[int]]:
    tracked = subprocess.run(
        ["git", "ls-files", "-z", "--", *SCAN_GLOBS],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split("\0")
    sites = {}
    for rel in filter(None, tracked):
        path = REPO_ROOT / rel
        if not path.is_file():
            continue
        source = path.read_text(encoding="utf-8")
        if "__new__" not in source:
            continue
        try:
            tree = ast.parse(source, filename=rel)
        except SyntaxError as e:
            raise SystemExit(f"ERROR: cannot parse {rel}: {e}")
        lines = new_call_lines(tree)
        if lines:
            sites[rel] = lines
    return sites


def write_baseline(counts: dict[str, int]) -> None:
    BASELINE.write_text(json.dumps(dict(sorted(counts.items())), indent=2) + "\n")


def main(argv) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument(
        "--update",
        action="store_true",
        help="lower baseline entries to the current counts and drop zero ones; "
        "when the baseline is missing, write it from the current tree",
    )
    args = parser.parse_args(argv)

    # Old escape sequences in some tests are not this check's business.
    warnings.simplefilter("ignore", SyntaxWarning)
    sites = current_sites()
    current = {path: len(lines) for path, lines in sites.items()}

    if not BASELINE.is_file():
        if args.update:
            write_baseline(current)
            print(f"Wrote {BASELINE.relative_to(REPO_ROOT)} from the current tree.")
            return 0
        print(f"ERROR: {BASELINE.relative_to(REPO_ROOT)} is missing.")
        return 1

    baseline = json.loads(BASELINE.read_text())
    if args.update:
        lowered = {p: min(n, current.get(p, 0)) for p, n in baseline.items()}
        baseline = {p: n for p, n in lowered.items() if n}
        write_baseline(baseline)

    grown = [
        f"{p}: {n} (baseline {baseline.get(p, 0)}), lines {', '.join(map(str, sites[p]))}"
        for p, n in current.items()
        if n > baseline.get(p, 0)
    ]
    stale = [
        f"{p}: {current.get(p, 0)} (baseline {n})"
        for p, n in baseline.items()
        if current.get(p, 0) < n
    ]

    if grown:
        print(
            "ERROR: tests that build an object through `__new__`, skipping its constructor:"
        )
        for line in grown:
            print(f"  {line}")
        print(
            "Do not raise the baseline. Build the object through its constructor, "
            "or move the logic under test into a plain module the test constructs "
            "directly, or delete the test if it guards no invariant another test "
            "or an e2e test does not already cover. If the file was only moved "
            "or renamed, move its baseline entry to the new path by hand."
        )
    if stale:
        print("NOTE: the constructor-bypass baseline is above the current counts:")
        for line in stale:
            print(f"  {line}")
        print(
            f"Run `{UPDATE_CMD}` and commit {BASELINE.relative_to(REPO_ROOT)} "
            "in the same change. On a merge conflict in the baseline, take "
            "either side and run it again."
        )
    return 1 if grown else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
