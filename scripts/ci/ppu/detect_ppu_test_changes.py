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


def _log_text(text):
    # Quote control characters and neutralize both workflow-command syntaxes.
    return (
        ascii(text)
        .replace("%", r"\x25")
        .replace("::", r"\x3a\x3a")
        .replace("##[", r"\x23#[")
    )


def ppu_per_commit_files(paths, root=REPO_ROOT):
    root = root.resolve()
    hits = []
    for rel in paths:
        path = root / rel
        if path.suffix != ".py":
            continue
        try:
            resolved = path.resolve(strict=True)
        except (OSError, RuntimeError):
            continue
        if not resolved.is_relative_to(root) or not resolved.is_file():
            continue
        try:
            registries, _ = ut_parse_one_file(str(resolved))
        except (SyntaxError, ValueError) as e:
            # Let run_suite surface a broken test instead of silently skipping CI.
            print(f"::warning::{_log_text(rel)}: {_log_text(str(e))}", file=sys.stderr)
            hits.append(rel)
            continue
        if any(
            r.backend == HWBackend.PPU
            and not r.nightly
            and not (r.effective_suite or "").startswith("nightly-")
            for r in registries
        ):
            hits.append(rel)
    return hits


def main():
    raw = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("CHANGED_FILES", "")
    paths = json.loads(raw) if raw.strip() else []
    root = Path(os.environ.get("PPU_TESTS_ROOT") or REPO_ROOT)
    hits = ppu_per_commit_files(paths, root)
    for rel in hits:
        print(f"PPU per-commit test changed: {_log_text(rel)}", file=sys.stderr)
    print("true" if hits else "false")


if __name__ == "__main__":
    main()
