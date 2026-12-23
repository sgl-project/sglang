"""Compare a checkout (including untracked files) to the running tree, never HEAD."""

from __future__ import annotations

import hashlib
import os
import subprocess
from pathlib import Path

from sglang.srt.live_update.source_tree import (
    InvalidSourcePathError,
    SourceTree,
    StaleTreeError,
    validate_rel_path,
)


def discover_changes(
    active: SourceTree, checkout: str | Path = "."
) -> tuple[str, dict[str, bytes | None]]:
    root = subprocess.check_output(
        ["git", "rev-parse", "--show-toplevel"], cwd=checkout, text=True
    )
    package = Path(root.rstrip("\n"), "python/sglang")
    base, remaining = active.manifest()
    paths = subprocess.check_output(
        ["git", "ls-files", "-z", "--cached", "--others", "--", "."], cwd=package
    )
    changes = {}
    for raw in sorted(set(paths.split(b"\0"))):
        try:
            name = validate_rel_path(os.fsdecode(raw))
        except InvalidSourcePathError:
            continue
        file = package / name
        if file.resolve().is_relative_to(package) and file.is_file():
            data = file.read_bytes()
            if remaining.pop(name, None) != hashlib.sha256(data).digest():
                changes[name] = data
    changes.update(dict.fromkeys(remaining))
    if active.digest() != base:
        raise StaleTreeError("Active source changed during discovery")
    return base, changes
