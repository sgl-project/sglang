"""Decide whether changed test files need per-commit PPU CI.

Read paths-filter's JSON list from CHANGED_FILES or argv[1]. Parse the files
under PPU_TESTS_ROOT (the checkout by default) without importing test code.
"""

import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]

# Load the stdlib-only registry without importing sglang or torch on ubuntu-latest.
sys.path.insert(0, str(REPO_ROOT / "python" / "sglang" / "test" / "ci"))

from ci_register import HWBackend, ut_parse_one_file  # noqa: E402


def ppu_per_commit_files(paths, root=REPO_ROOT):
    hits = []
    for rel in paths:
        path = root / rel
        if path.suffix != ".py" or not path.is_file():
            continue
        try:
            registries, _ = ut_parse_one_file(str(path))
        except (SyntaxError, ValueError) as e:
            # Let run_suite surface a broken test instead of silently skipping CI.
            print(f"::warning::{rel}: {e}", file=sys.stderr)
            hits.append(rel)
            continue
        if any(r.backend == HWBackend.PPU and not r.nightly for r in registries):
            hits.append(rel)
    return hits


def main():
    raw = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("CHANGED_FILES", "")
    paths = json.loads(raw) if raw.strip() else []
    root = Path(os.environ.get("PPU_TESTS_ROOT") or REPO_ROOT)
    hits = ppu_per_commit_files(paths, root)
    for rel in hits:
        print(f"PPU per-commit test changed: {rel}", file=sys.stderr)
    print("true" if hits else "false")


if __name__ == "__main__":
    main()
