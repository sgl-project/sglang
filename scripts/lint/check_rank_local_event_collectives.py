#!/usr/bin/env python3
"""Reject rank-local CUDA event .query() guards gating collective-bearing calls."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO_ROOT / "python"))

from sglang.test.rsi_verification.ast_effect_gate import (  # noqa: E402
    scan_rank_local_event_collectives,
)

_DEFAULT_SCAN_DIRS = (
    "python/sglang/srt/managers",
    "python/sglang/srt/mem_cache",
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "paths",
        nargs="*",
        help="Python files or directories to scan; defaults to srt/managers and srt/mem_cache.",
    )
    args = parser.parse_args(argv)

    raw_targets = args.paths if args.paths else list(_DEFAULT_SCAN_DIRS)
    files: list[Path] = []
    for raw in raw_targets:
        candidate = Path(raw)
        if not candidate.is_absolute():
            candidate = _REPO_ROOT / candidate
        if candidate.is_dir():
            files.extend(sorted(candidate.rglob("*.py")))
        elif candidate.suffix == ".py" and candidate.exists():
            files.append(candidate)

    failed = False
    for path in files:
        for v in scan_rank_local_event_collectives(path):
            failed = True
            rel = (
                path.relative_to(_REPO_ROOT)
                if path.is_relative_to(_REPO_ROOT)
                else path
            )
            print(f"{rel}:{v.lineno}:{v.col}: [{v.rule}] {v.detail}", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
