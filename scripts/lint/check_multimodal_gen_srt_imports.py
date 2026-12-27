#!/usr/bin/env python3
"""
Pre-commit hook: diff-ratchet guarding the boundary between
`sglang.multimodal_gen` and internal `sglang.srt` packages.

Only foundational `sglang.srt` packages listed in `ALLOWED_SRT_PREFIXES` may be
imported from `python/sglang/multimodal_gen/`. Runtime imports (outside
`if TYPE_CHECKING:`) targeting any other `sglang.srt` package are counted on
touched files against the merge-base commit, so existing debt cannot grow.

Pass `--audit` to print the repo-wide breakdown by `sglang.srt.<subpackage>`
and exit 0.
"""

from __future__ import annotations

import argparse
import ast
import os
import subprocess
import sys
import warnings
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
PKG_ROOT = Path("python")
SCAN_PREFIX = "python/sglang/multimodal_gen/"
# Fork clones name the upstream repo `upstream`.
MAIN_REFS = ("upstream/main", "origin/main")

ALLOWED_SRT_PREFIXES = (
    "sglang.srt.environ",
    "sglang.srt.platforms",
    "sglang.srt.utils",
    "sglang.srt.observability",
    "sglang.srt.distributed",
    "sglang.srt.hardware_backend",
)


def _git(*args: str) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True)


def _has_commit(ref: str) -> bool:
    return _git("rev-parse", "-q", "--verify", f"{ref}^{{commit}}").returncode == 0


def _find_base(in_ci: bool) -> str | None:
    if in_ci:
        # A PR's merge commit has the base tip as first parent; a push, the previous commit.
        result = _git("rev-parse", "-q", "--verify", "HEAD^1^{commit}")
    else:
        mains = [ref for ref in MAIN_REFS if _has_commit(ref)]
        if not mains:
            return None
        # During a sync, HEAD is still the topic tip. Compare with the incoming
        # main tree even if main has advanced since the merge started.
        if _has_commit("MERGE_HEAD") and any(
            _git("merge-base", "--is-ancestor", "MERGE_HEAD", ref).returncode == 0
            for ref in mains
        ):
            result = _git("rev-parse", "--verify", "MERGE_HEAD^{commit}")
        else:
            result = _git("merge-base", "HEAD", *mains)
    return result.stdout.decode().strip() if result.returncode == 0 else None


def _is_type_checking(test: ast.expr) -> bool:
    return (isinstance(test, ast.Name) and test.id == "TYPE_CHECKING") or (
        isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING"
    )


def _is_disallowed_srt(module: str) -> bool:
    if module == "sglang.srt":
        return True
    if not module.startswith("sglang.srt."):
        return False
    return not any(
        module == prefix or module.startswith(prefix + ".")
        for prefix in ALLOWED_SRT_PREFIXES
    )


def _bucket(module: str) -> str:
    if module == "sglang.srt":
        return "sglang.srt"
    return ".".join(module.split(".")[:3])


def _resolve_import_from(
    node: ast.ImportFrom, package_parts: tuple[str, ...]
) -> list[str]:
    if node.level:
        if node.level > len(package_parts):
            return []
        base_parts = package_parts[: len(package_parts) - node.level + 1]
        base = ".".join(base_parts + ((node.module,) if node.module else ()))
    else:
        base = node.module or ""

    if not base:
        return []
    if base in ("sglang", "sglang.srt"):
        resolved: list[str] = []
        for alias in node.names:
            if alias.name == "*":
                if base == "sglang.srt":
                    resolved.append(base)
            else:
                resolved.append(f"{base}.{alias.name}")
        return resolved
    return [base]


def _scan_source(source: bytes, path: str) -> list[tuple[int, str]]:
    """Return `(lineno, module)` hits for disallowed runtime `sglang.srt` imports."""
    tree = ast.parse(source, filename=path)
    rel = Path(path).relative_to(PKG_ROOT)
    package_parts = rel.parent.parts

    hits: list[tuple[int, str]] = []
    pending: list[ast.AST] = list(tree.body)
    while pending:
        node = pending.pop()
        if isinstance(node, ast.If) and _is_type_checking(node.test):
            pending.extend(node.orelse)
            continue
        if isinstance(node, ast.Import):
            for alias in node.names:
                if _is_disallowed_srt(alias.name):
                    hits.append((node.lineno, alias.name))
        elif isinstance(node, ast.ImportFrom):
            for target in _resolve_import_from(node, package_parts):
                if _is_disallowed_srt(target):
                    hits.append((node.lineno, target))
        else:
            pending.extend(ast.iter_child_nodes(node))

    hits.sort()
    return hits


def _scanned(path: str) -> bool:
    return path.startswith(SCAN_PREFIX) and path.endswith(".py")


def _changed_files(base: str) -> tuple[list[str], list[str]] | None:
    """Scanned paths the change touches, as they were at base and as they are now."""
    proc = _git("diff", "-M", "--name-status", "-z", base)
    if proc.returncode != 0:
        detail = proc.stderr.decode("utf-8", errors="replace").strip()
        print(f"ERROR: git diff against {base} failed: {detail}", file=sys.stderr)
        return None
    fields = proc.stdout.split(b"\0")
    before: list[str] = []
    after: list[str] = []
    i = 0
    while i < len(fields) - 1:
        status = fields[i].decode()[0]
        if status in "RC":
            old, new = os.fsdecode(fields[i + 1]), os.fsdecode(fields[i + 2])
            i += 3
        else:
            old = new = os.fsdecode(fields[i + 1])
            i += 2
        if status in "DMR" and _scanned(old):
            before.append(old)
        if status in "AMRC" and _scanned(new):
            after.append(new)
    return before, after


def _run_audit() -> int:
    counts: Counter[str] = Counter()
    files_with_hits: set[str] = set()
    scan_dir = REPO_ROOT / SCAN_PREFIX
    for path in sorted(scan_dir.rglob("*.py")):
        rel = path.relative_to(REPO_ROOT).as_posix()
        try:
            hits = _scan_source(path.read_bytes(), rel)
        except SyntaxError as e:
            print(f"WARNING: cannot parse {rel}: {e}", file=sys.stderr)
            continue
        if hits:
            files_with_hits.add(rel)
            for _, module in hits:
                counts[_bucket(module)] += 1

    total = sum(counts.values())
    print(
        f"Audit: {total} disallowed runtime sglang.srt imports across "
        f"{len(files_with_hits)} files under {SCAN_PREFIX}"
    )
    print(f"Allowed prefixes: {', '.join(ALLOWED_SRT_PREFIXES)}")
    if counts:
        width = max(len(pkg) for pkg in counts)
        print(f"\n{'Subpackage'.ljust(width)}  Count")
        print(f"{'-' * width}  -----")
        for pkg, count in sorted(counts.items(), key=lambda item: (-item[1], item[0])):
            print(f"{pkg.ljust(width)}  {count}")
    return 0


def _run_ratchet() -> int:
    in_ci = bool(os.environ.get("GITHUB_ACTIONS"))
    base = _find_base(in_ci)
    if base is None:
        if in_ci:
            print("ERROR: no base commit to compare with; check out with history.")
            return 1
        refs = " or ".join(MAIN_REFS)
        print(f"NOTE: skipped, no {refs} to compare with; CI runs this check.")
        return 0

    changed = _changed_files(base)
    if changed is None:
        return 1
    old_paths, new_paths = changed

    before = 0
    for path in old_paths:
        try:
            before += len(_scan_source(_git("show", f"{base}:{path}").stdout, path))
        except SyntaxError:
            pass  # An unparsable base counts as none: stricter, never looser.

    after = 0
    sites: list[str] = []
    for path in new_paths:
        try:
            hits = _scan_source((REPO_ROOT / path).read_bytes(), path)
        except SyntaxError as e:
            print(f"ERROR: cannot parse {path}: {e}")
            return 1
        after += len(hits)
        for lineno, module in hits:
            sites.append(f"  {path}:{lineno}: {module}")

    if after > before:
        print(
            f"ERROR: this change raises disallowed runtime `sglang.srt` imports "
            f"in `{SCAN_PREFIX}` from {before} to {after}:"
        )
        print("\n".join(sites))
        print(
            "Move shared primitives to `sglang.kernels`, `sglang.srt.utils`, "
            "or `sglang.srt.platforms` instead of coupling `multimodal_gen` to "
            "internal `sglang.srt` packages (or guard annotation-only imports "
            "with `if TYPE_CHECKING:`). Allowed prefixes: "
            + ", ".join(ALLOWED_SRT_PREFIXES)
            + "."
        )
        return 1

    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Guard multimodal_gen against new internal sglang.srt imports."
    )
    parser.add_argument(
        "--audit",
        action="store_true",
        help="Print a repo-wide summary table by sglang.srt subpackage and exit 0.",
    )
    args = parser.parse_args(argv)
    warnings.simplefilter("ignore", SyntaxWarning)
    return _run_audit() if args.audit else _run_ratchet()


if __name__ == "__main__":
    sys.exit(main())
