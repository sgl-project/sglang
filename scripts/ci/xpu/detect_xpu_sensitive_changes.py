"""Decide whether a PR touches shared code that XPU depends on.

Reads a JSON list of changed paths (dorny/paths-filter `list-files: json`) from
the CHANGED_FILES env var or argv[1], and prints `true` if any of them is an
XPU-only file or a shared file that already carries an XPU branch, else `false`.

Files are read from the base-branch checkout (REPO_ROOT), never from the PR, so
a PR cannot opt itself out, and new files never count.
"""

import json
import os
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]

# Markers of an XPU code path in shared code.
XPU_MARKER = re.compile(
    r"\bis_xpu\(|\b_is_xpu\b|torch\.xpu\b|hardware_backend\.xpu\b|\bintel_xpu\b"
)
XPU_ONLY = re.compile(r"(^|/)(hardware_backend/xpu/|[^/]*xpu[^/]*\.py$)")
EXTRA = {"python/pyproject_xpu.toml"}


def xpu_sensitive_files(paths, root=REPO_ROOT):
    hits = []
    for rel in paths:
        if not rel.startswith("python/sglang/") and rel not in EXTRA:
            continue
        if rel in EXTRA or XPU_ONLY.search(rel):
            hits.append(rel)
            continue
        path = root / rel
        if path.suffix != ".py" or not path.is_file() or "/test/" in rel:
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        if XPU_MARKER.search(text):
            hits.append(rel)
    return hits


def main():
    raw = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("CHANGED_FILES", "")
    paths = json.loads(raw) if raw.strip() else []
    hits = xpu_sensitive_files(paths)
    for rel in hits:
        print(f"XPU-sensitive file changed: {rel}", file=sys.stderr)
    print("true" if hits else "false")


if __name__ == "__main__":
    main()
