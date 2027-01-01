#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SGLang project
"""Ratchet-style SPDX license header check for SGLang source files.

Require an approved SPDX header and flag new restrictive notices.
Compare notices at the same path against HEAD locally or the PR merge base.
The full-tree audit reports all notices, including pre-existing ones.

Modes:
  check_license_headers.py FILES...   check the given files (pre-commit)
  check_license_headers.py --diff REF check files changed vs merge-base(REF)
  check_license_headers.py --all      check every tracked source file
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from collections import Counter

SOURCE_EXTENSIONS = {
    ".py",
    ".pyi",
    ".mu",
    ".cu",
    ".cuh",
    ".cpp",
    ".cc",
    ".h",
    ".hpp",
    ".rs",
}

HEADER_LINES = 30
ALLOWED_LICENSES = {"Apache-2.0", "MIT", "BSD-2-Clause", "BSD-3-Clause"}

_COMMENT = re.compile(r"^\s*(?:#|//|/\*|\*)\s*(.*?)\s*(?:\*/)?$")
_LICENSE = re.compile(r"SPDX-License-Identifier:\s*(.*)", re.IGNORECASE)
_RESTRICTED = re.compile(
    r"\b(?:non[ -]?commercial|proprietary|research use only|"
    r"Mozilla Public License|"
    r"GNU (?:Affero |Lesser )?General Public License|[AL]?GPL(?:v?\d+)?|MPL)\b",
    re.IGNORECASE,
)


def notices(lines):
    return Counter(
        comment[1]
        for line in lines
        if (comment := _COMMENT.match(line)) and _RESTRICTED.search(comment[1])
    )


def check_file(path: str, base: str | None = "HEAD") -> list[str]:
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            lines = f.read().splitlines()
    except OSError as e:
        return [f"unreadable: {e}"]

    if not any(line.strip() for line in lines):
        return []

    errors = []
    found = False
    for number, line in enumerate(lines, 1):
        comment = _COMMENT.match(line)
        if not comment:
            continue
        if match := _LICENSE.search(comment[1]):
            if number <= HEADER_LINES and match.start() == 0:
                found = True
            license_id = match[1].strip()
            if license_id not in ALLOWED_LICENSES:
                errors.append(f"line {number}: unapproved license {license_id!r}")

    flagged = notices(lines)
    if not errors and flagged and base and _git("ls-tree", "-z", base, "--", path):
        flagged -= notices(_git("show", f"{base}:{path}").splitlines())
    if flagged:
        errors.append("restrictive notice requires review: " + ", ".join(flagged))
    if not found:
        errors.append(
            "missing SPDX-License-Identifier in first 30 lines; verify the source "
            "license before adding a header. Preserve existing notices."
        )
    return errors


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], check=True, capture_output=True, text=True, errors="replace"
    ).stdout


def diff_files(merge_base: str) -> list[str]:
    out = _git("diff", "--name-only", "-z", "--diff-filter=ACMR", merge_base, "HEAD")
    return [line for line in out.split("\0") if line]


def all_files() -> list[str]:
    return _git("ls-files", "-z").split("\0")


def wants_check(path: str) -> bool:
    return path.endswith(tuple(SOURCE_EXTENSIONS))


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("files", nargs="*")
    parser.add_argument(
        "--diff", metavar="REF", help="check files changed vs merge-base(REF)"
    )
    parser.add_argument(
        "--all", action="store_true", help="check every tracked source file"
    )
    args = parser.parse_args(argv)

    base = "HEAD"
    if args.all:
        base = None
        candidates = all_files()
    elif args.diff:
        base = _git("merge-base", args.diff, "HEAD").strip()
        candidates = diff_files(base)
    else:
        candidates = args.files

    failures = {}
    for path in candidates:
        if not wants_check(path):
            continue
        errors = check_file(path, base)
        if errors:
            failures[path] = errors

    for path, errors in failures.items():
        for error in errors:
            print(f"{path}: {error}\n")
    if failures:
        print(f"license header check failed for {len(failures)} file(s)")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
