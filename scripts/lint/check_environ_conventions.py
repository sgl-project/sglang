#!/usr/bin/env python3
"""
Pre-commit hook enforcing `.agents/skills/env-var-conventions/SKILL.md`:

- Rule A (zero-tolerance across `python/sglang/srt/environ.py`):
  forbid `DISABLE_*` / `SGLANG_DISABLE_*` defaulting to `True` on
  `EnvBool` / `EnvBoolWithAlias`, forbid `SGL_*` descriptors on `Envs`,
  and forbid duplicate descriptor names on `Envs`.
- Rule B (diff-ratchet on `python/sglang/srt/**/*.py`, excluding `environ.py`):
  reject any net increase in raw `SGLANG_*` / `SGL_*` reads via `os.getenv`,
  `os.environ.get`, `os.environ[...]`, `get_bool_env_var`, or `get_int_env_var`.
- Rule C (newly added descriptors in `python/sglang/srt/environ.py`):
  require every descriptor added relative to the base commit to be referenced
  at least once outside its definition line.
"""

from __future__ import annotations

import ast
import io
import os
import subprocess
import sys
import tokenize
import warnings
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
ENVIRON_PATH = "python/sglang/srt/environ.py"
SRT_PREFIX = "python/sglang/srt/"
# Fork clones name the upstream repo `upstream`.
MAIN_REFS = ("upstream/main", "origin/main")

RAW_ENV_PREFIXES = ("SGLANG_", "SGL_")
RAW_HELPER_FUNCS = frozenset({"get_bool_env_var", "get_int_env_var"})
BOOL_DESCRIPTORS = frozenset({"EnvBool", "EnvBoolWithAlias"})
DESC_CLASS_NAMES = frozenset(
    {
        "EnvBool",
        "EnvInt",
        "EnvFloat",
        "EnvStr",
        "EnvTuple",
        "EnvJSON",
        "EnvBoolWithAlias",
        "EnvIntWithAlias",
        "EnvStrWithAlias",
    }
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


def _find_envs_class(source: bytes, path: str) -> ast.ClassDef | None:
    tree = ast.parse(source, filename=path)
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "Envs":
            return node
    return None


def _iter_env_descriptors(
    envs_cls: ast.ClassDef,
) -> list[tuple[str, int, int, ast.Call]]:
    """Return `(name, start_line, end_line, call_node)` for each descriptor in `Envs`."""
    entries: list[tuple[str, int, int, ast.Call]] = []
    for stmt in envs_cls.body:
        value: ast.expr | None = None
        names: list[str] = []
        if isinstance(stmt, ast.Assign):
            value = stmt.value
            names = [t.id for t in stmt.targets if isinstance(t, ast.Name)]
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            value = stmt.value
            names = [stmt.target.id]
        if not isinstance(value, ast.Call) or not isinstance(value.func, ast.Name):
            continue
        if value.func.id not in DESC_CLASS_NAMES and not value.func.id.startswith(
            "Env"
        ):
            continue
        end_lineno = stmt.end_lineno or stmt.lineno
        for name in names:
            entries.append((name, stmt.lineno, end_lineno, value))
    return entries


def _is_bool_default_true(call: ast.Call) -> bool:
    if not isinstance(call.func, ast.Name) or call.func.id not in BOOL_DESCRIPTORS:
        return False
    default_node = (
        call.args[0]
        if call.args
        else next((kw.value for kw in call.keywords if kw.arg == "default"), None)
    )
    return isinstance(default_node, ast.Constant) and default_node.value is True


def _check_rule_a(environ_source: bytes) -> list[str]:
    """Validate `Envs` definitions across the full `environ.py`."""
    envs_cls = _find_envs_class(environ_source, ENVIRON_PATH)
    if envs_cls is None:
        return [f"ERROR: could not locate `class Envs` in `{ENVIRON_PATH}`."]

    errors: list[str] = []
    seen: dict[str, int] = {}
    for name, lineno, _, call in _iter_env_descriptors(envs_cls):
        if name in seen:
            errors.append(
                f"ERROR: duplicate `Envs` descriptor `{name}` at "
                f"{ENVIRON_PATH}:{lineno} (first defined at line {seen[name]})."
            )
        else:
            seen[name] = lineno

        if name.startswith("SGL_"):
            errors.append(
                f"ERROR: forbidden `SGL_*` descriptor `{name}` at "
                f"{ENVIRON_PATH}:{lineno}. Use the `SGLANG_` prefix instead."
            )

        if (
            name.startswith("DISABLE_") or "_DISABLE_" in name
        ) and _is_bool_default_true(call):
            errors.append(
                f"ERROR: forbidden double-negative default `{name} = "
                f"{call.func.id}(True)` at {ENVIRON_PATH}:{lineno}. "
                "Use `ENABLE_* = EnvBool(False)` or default `DISABLE_*` to `False`."
            )

    return errors


def _is_sglang_key(node: ast.expr | None) -> str | None:
    if (
        isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and node.value.startswith(RAW_ENV_PREFIXES)
    ):
        return node.value
    return None


def _is_os_environ_attr(node: ast.expr, environ_aliases: set[str]) -> bool:
    if isinstance(node, ast.Name) and node.id in environ_aliases:
        return True
    return (
        isinstance(node, ast.Attribute)
        and node.attr == "environ"
        and isinstance(node.value, ast.Name)
        and node.value.id == "os"
    )


def _first_arg_or_kw(call: ast.Call, kw_name: str) -> ast.expr | None:
    if call.args:
        return call.args[0]
    return next((kw.value for kw in call.keywords if kw.arg == kw_name), None)


def _scan_raw_env_reads(source: bytes, path: str) -> list[tuple[int, str]]:
    """Return `(lineno, desc)` for raw `SGLANG_*` / `SGL_*` reads."""
    tree = ast.parse(source, filename=path)
    getenv_aliases: set[str] = set()
    environ_aliases: set[str] = set()
    helper_aliases: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            if node.module == "os":
                for alias in node.names:
                    local = alias.asname or alias.name
                    if alias.name == "getenv":
                        getenv_aliases.add(local)
                    elif alias.name == "environ":
                        environ_aliases.add(local)
            else:
                for alias in node.names:
                    if alias.name in RAW_HELPER_FUNCS:
                        helper_aliases.add(alias.asname or alias.name)

    hits: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn = node.func
            if isinstance(fn, ast.Attribute):
                if (
                    fn.attr == "getenv"
                    and isinstance(fn.value, ast.Name)
                    and fn.value.id == "os"
                ):
                    key = _is_sglang_key(_first_arg_or_kw(node, "key"))
                    if key is not None:
                        hits.append((node.lineno, f'os.getenv("{key}")'))
                elif fn.attr == "get" and _is_os_environ_attr(
                    fn.value, environ_aliases
                ):
                    key = _is_sglang_key(_first_arg_or_kw(node, "key"))
                    if key is not None:
                        hits.append((node.lineno, f'os.environ.get("{key}")'))
                elif fn.attr in RAW_HELPER_FUNCS:
                    key = _is_sglang_key(_first_arg_or_kw(node, "name"))
                    if key is not None:
                        hits.append((node.lineno, f'{fn.attr}("{key}")'))
            elif isinstance(fn, ast.Name):
                if fn.id in getenv_aliases:
                    key = _is_sglang_key(_first_arg_or_kw(node, "key"))
                    if key is not None:
                        hits.append((node.lineno, f'getenv("{key}")'))
                elif fn.id in helper_aliases or fn.id in RAW_HELPER_FUNCS:
                    key = _is_sglang_key(_first_arg_or_kw(node, "name"))
                    if key is not None:
                        hits.append((node.lineno, f'{fn.id}("{key}")'))
        elif isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Load):
            if not _is_os_environ_attr(node.value, environ_aliases):
                continue
            key = _is_sglang_key(node.slice)
            if key is not None:
                hits.append((node.lineno, f'os.environ["{key}"]'))

    hits.sort()
    return hits


def _is_rule_b_path(path: str) -> bool:
    return path.startswith(SRT_PREFIX) and path.endswith(".py") and path != ENVIRON_PATH


def _changed_rule_b_files(base: str) -> tuple[list[str], list[str]] | None:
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
        if status in "DMR" and _is_rule_b_path(old):
            before.append(old)
        if status in "AMRC" and _is_rule_b_path(new):
            after.append(new)
    return before, after


def _check_rule_b(base: str) -> tuple[list[str], bool]:
    changed = _changed_rule_b_files(base)
    if changed is None:
        return [], True
    old_paths, new_paths = changed

    before = 0
    for path in old_paths:
        try:
            before += len(
                _scan_raw_env_reads(_git("show", f"{base}:{path}").stdout, path)
            )
        except SyntaxError:
            pass  # An unparsable base counts as none: stricter, never looser.

    after = 0
    sites: list[str] = []
    for path in new_paths:
        try:
            hits = _scan_raw_env_reads((REPO_ROOT / path).read_bytes(), path)
        except SyntaxError as e:
            return [f"ERROR: cannot parse {path}: {e}"], True
        after += len(hits)
        for lineno, desc in hits:
            sites.append(f"  {path}:{lineno}: {desc}")

    if after > before:
        msg = [
            f"ERROR: this change raises raw `SGLANG_*`/`SGL_*` env reads under "
            f"`{SRT_PREFIX}` from {before} to {after}:",
            *sites,
            f"Register an `EnvField` on `Envs` in `{ENVIRON_PATH}` and read it "
            "via `envs.<NAME>.get()` (see `.agents/skills/env-var-conventions/SKILL.md`).",
        ]
        return msg, True

    return [], False


def _name_token_lines(source_text: str) -> dict[str, list[int]]:
    """Map identifier names to line numbers using Python tokenization."""
    lines_by_name: dict[str, list[int]] = {}
    for tok in tokenize.generate_tokens(io.StringIO(source_text).readline):
        if tok.type == tokenize.NAME:
            lines_by_name.setdefault(tok.string, []).append(tok.start[0])
    return lines_by_name


def _has_reference_outside_def(
    name: str,
    def_start: int,
    def_end: int,
    name_lines: dict[str, list[int]],
) -> bool:
    if any(not (def_start <= ln <= def_end) for ln in name_lines.get(name, ())):
        return True

    proc = _git("grep", "-n", "-w", "-F", "--", name)
    if proc.returncode not in (0, 1):
        return True  # Avoid false positives if git grep itself errors.
    for raw in proc.stdout.decode("utf-8", errors="ignore").splitlines():
        parts = raw.split(":", 2)
        if len(parts) < 3:
            continue
        rel_path, _, _ = parts
        if rel_path == ENVIRON_PATH:
            continue
        return True
    return False


def _check_rule_c(base: str, environ_source: bytes) -> list[str]:
    base_proc = _git("show", f"{base}:{ENVIRON_PATH}")
    if base_proc.returncode != 0:
        return []
    try:
        base_cls = _find_envs_class(base_proc.stdout, ENVIRON_PATH)
        cur_cls = _find_envs_class(environ_source, ENVIRON_PATH)
    except SyntaxError as e:
        return [f"ERROR: cannot parse `{ENVIRON_PATH}`: {e}"]
    if base_cls is None or cur_cls is None:
        return []

    base_names = {name for name, _, _, _ in _iter_env_descriptors(base_cls)}
    cur_entries = _iter_env_descriptors(cur_cls)
    added = [
        (name, start, end)
        for name, start, end, _ in cur_entries
        if name not in base_names
    ]
    if not added:
        return []

    name_lines = _name_token_lines(environ_source.decode("utf-8", errors="replace"))
    errors: list[str] = []
    for name, start, end in added:
        if not _has_reference_outside_def(name, start, end, name_lines):
            errors.append(
                f"ERROR: newly added `Envs` descriptor `{name}` at "
                f"{ENVIRON_PATH}:{start} has no references outside its definition."
            )
    return errors


def main() -> int:
    warnings.simplefilter("ignore", SyntaxWarning)
    environ_file = REPO_ROOT / ENVIRON_PATH
    try:
        environ_source = environ_file.read_bytes()
    except OSError as e:
        print(f"ERROR: cannot read `{ENVIRON_PATH}`: {e}")
        return 1

    try:
        errors = _check_rule_a(environ_source)
    except SyntaxError as e:
        print(f"ERROR: cannot parse `{ENVIRON_PATH}`: {e}")
        return 1

    in_ci = bool(os.environ.get("GITHUB_ACTIONS"))
    base = _find_base(in_ci)
    if base is None:
        if in_ci:
            errors.append(
                "ERROR: no base commit to compare with; check out with history."
            )
        else:
            refs = " or ".join(MAIN_REFS)
            print(f"NOTE: rules B/C skipped, no {refs} to compare with; CI runs them.")
    else:
        rule_b_errors, rule_b_failed = _check_rule_b(base)
        errors.extend(rule_b_errors)
        errors.extend(_check_rule_c(base, environ_source))
        if rule_b_failed and not errors:
            return 1

    if errors:
        print("\n".join(errors))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
