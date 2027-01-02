"""Static checks behind the scoped routes of _pr-test-detect-changes.yml: its
path filters, read as data, and the modules python/sglang imports, read by AST.

Nothing here imports the scanned code, so a check runs without GPU or kernels.
"""

import ast
import functools
import os
import re
from typing import Callable, Dict, FrozenSet, Iterable, List

import yaml

# python/sglang/test/ci/ -> the repository root.
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), *[os.pardir] * 4))
DETECT_CHANGES_YML = os.path.join(".github", "workflows", "_pr-test-detect-changes.yml")
_PACKAGE_DIR = os.path.join("python", "sglang")


def load_filters(workflow: str = DETECT_CHANGES_YML) -> Dict[str, List[str]]:
    """`{filter: [glob]}` of every dorny/paths-filter step in `workflow`, with
    anchors flattened as paths-filter flattens them."""
    with open(os.path.join(REPO_ROOT, workflow), encoding="utf-8") as f:
        wf = yaml.safe_load(f)
    filters = {}
    for job in wf["jobs"].values():
        for step in job.get("steps") or []:
            if str(step.get("uses", "")).startswith("dorny/paths-filter"):
                for name, globs in yaml.safe_load(step["with"]["filters"]).items():
                    filters[name] = _flatten(globs)
    return filters


def _flatten(value) -> List[str]:
    if isinstance(value, list):
        return [g for item in value for g in _flatten(item)]
    return [value]


def _split_top(body: str, sep: str) -> List[str]:
    parts, depth, start = [], 0, 0
    for i, ch in enumerate(body):
        depth += ch in "({"
        depth -= ch in ")}"
        if ch == sep and depth == 0:
            parts.append(body[start:i])
            start = i + 1
    return parts + [body[start:]]


def _close(pattern: str, start: int) -> int:
    depth = 0
    for i in range(start, len(pattern)):
        depth += pattern[i] in "({"
        depth -= pattern[i] in ")}"
        if depth == 0:
            return i
    raise ValueError(f"unbalanced glob: {pattern!r}")


def _translate(pattern: str) -> str:
    out, i = [], 0
    while i < len(pattern):
        if pattern.startswith("**/", i):
            out.append("(?:[^/]+/)*")
            i += 3
        elif pattern.startswith("**", i):
            out.append(".*")
            i += 2
        elif pattern.startswith("!(", i):
            end = _close(pattern, i + 1)
            alts = "|".join(
                _translate(a) for a in _split_top(pattern[i + 2 : end], "|")
            )
            # A whole-segment negation: the segment matches none of the alternatives.
            out.append(f"(?!(?:{alts})(?:/|$))[^/]+")
            i = end + 1
        elif pattern[i] == "{":
            end = _close(pattern, i)
            alts = "|".join(
                _translate(a) for a in _split_top(pattern[i + 1 : end], ",")
            )
            out.append(f"(?:{alts})")
            i = end + 1
        elif pattern[i] == "*":
            out.append("[^/]*")
            i += 1
        elif pattern[i] == "?":
            out.append("[^/]")
            i += 1
        else:
            out.append(re.escape(pattern[i]))
            i += 1
    return "".join(out)


@functools.lru_cache(maxsize=None)
def glob_regex(pattern: str) -> "re.Pattern[str]":
    """A paths-filter glob as a regex, for the subset the scoped-route anchors
    use: `**`, `*`, `?`, `{a,b}`, and `!(a|b)` spanning a whole path segment."""
    return re.compile(_translate(pattern) + r"\Z")


def matcher(globs: Iterable[str]) -> Callable[[str], bool]:
    regexes = [glob_regex(g) for g in globs]
    return lambda path: any(r.match(path) for r in regexes)


def expand_braces(pattern: str) -> List[str]:
    """`a/{b,c}.py` -> [`a/b.py`, `a/c.py`], so each alternative can be checked."""
    start = pattern.find("{")
    if start < 0:
        return [pattern]
    end = _close(pattern, start)
    head, tail = pattern[:start], pattern[end + 1 :]
    return [
        expanded
        for alt in _split_top(pattern[start + 1 : end], ",")
        for expanded in expand_braces(head + alt + tail)
    ]


@functools.lru_cache(maxsize=None)
def module_paths() -> Dict[str, str]:
    """`{module: repo-relative path}` for every .py file under python/sglang."""
    out = {}
    for dirpath, dirnames, filenames in os.walk(os.path.join(REPO_ROOT, _PACKAGE_DIR)):
        dirnames[:] = [d for d in dirnames if d != "__pycache__"]
        for name in filenames:
            if not name.endswith(".py"):
                continue
            path = os.path.relpath(os.path.join(dirpath, name), REPO_ROOT)
            module = os.path.relpath(path, "python")[: -len(".py")].replace(os.sep, ".")
            out[module.removesuffix(".__init__")] = path.replace(os.sep, "/")
    return out


def _resolve(name: str, modules: Dict[str, str]) -> str:
    """The longest prefix of dotted `name` that is a module file, or ''."""
    parts = name.split(".")
    while parts:
        candidate = ".".join(parts)
        if candidate in modules:
            return candidate
        parts.pop()
    return ""


@functools.lru_cache(maxsize=None)
def imported_modules(module: str) -> FrozenSet[str]:
    """The modules `module` names: every import statement at any depth, and every
    string constant that is a dotted module name (importlib, mock.patch targets)."""
    modules = module_paths()
    path = modules[module]
    with open(os.path.join(REPO_ROOT, path), encoding="utf-8") as f:
        tree = ast.parse(f.read(), path)
    package = module if path.endswith("__init__.py") else module.rpartition(".")[0]
    names = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names += [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:
                parent = package.split(".")[: len(package.split(".")) - node.level + 1]
                base = ".".join(parent + ([base] if base else []))
            names += [base] + [f"{base}.{alias.name}" for alias in node.names]
        elif (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and node.value.startswith("sglang.")
        ):
            names.append(node.value)
    resolved = {_resolve(name, modules) for name in names}
    return frozenset(resolved - {"", module})


@functools.lru_cache(maxsize=None)
def string_constants(module: str) -> FrozenSet[str]:
    path = module_paths()[module]
    with open(os.path.join(REPO_ROOT, path), encoding="utf-8") as f:
        tree = ast.parse(f.read(), path)
    return frozenset(
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
    )


def under(module: str, package: str) -> bool:
    return module == package or module.startswith(package + ".")
