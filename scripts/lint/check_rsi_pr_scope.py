#!/usr/bin/env python3
"""Enforce the Tier A policy diff allowlist for RSI fast-merge pull requests."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO_ROOT / "python"))

from sglang.test.rsi_verification.scope_guard import (  # noqa: E402
    ALLOWED_RSI_POLICY_GLOBS,
    verify_rsi_diff_scope,
)


def _git_changed_files(base_ref: str) -> list[str]:
    proc = subprocess.run(
        ["git", "diff", "--name-only", f"{base_ref}...HEAD"],
        cwd=_REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    return [line.strip() for line in proc.stdout.splitlines() if line.strip()]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "paths",
        nargs="*",
        help="Explicit relative paths to check; uses git diff against --base when omitted.",
    )
    parser.add_argument(
        "--base",
        default="origin/main",
        help="Git base ref when paths are not supplied explicitly.",
    )
    args = parser.parse_args(argv)

    targets = list(args.paths) if args.paths else _git_changed_files(args.base)
    violations = verify_rsi_diff_scope(targets)
    if violations:
        print(
            "RSI policy PR scope violation: mechanism files require manual architecture review.",
            file=sys.stderr,
        )
        print(f"Allowed globs: {list(ALLOWED_RSI_POLICY_GLOBS)}", file=sys.stderr)
        for path in violations:
            print(f"  forbidden: {path}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
