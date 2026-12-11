#!/usr/bin/env python3
"""
Pre-commit hook: reject orjson and FastAPI's ORJSONResponse.

orjson up to at least 3.13.0 has unpatched heap overflows in `dumps` and a
key-cache flaw that can forge what `loads` returns (CVE-2026-120505 and
others). SGLang imports meteorjson, Trail of Bits' fork with the same API, and
renders responses with `sglang.srt.utils.json_response.ORJSONResponse`.
FastAPI's `ORJSONResponse` always calls orjson.

It reads the syntax tree, so comments and strings never match. It rejects:
  * `import orjson`, `import json, orjson`, `import orjson as fast`, and
    `from orjson import ...`;
  * `from fastapi.responses import ORJSONResponse` (aliased, or among other
    names) and `from fastapi.responses import *`;
  * a qualified `ORJSONResponse` that resolves to `fastapi.responses`, such as
    `responses.ORJSONResponse` after `from fastapi import responses`.

Names are resolved per file, not per scope. Dynamic imports such as
`importlib.import_module("orjson")` are not checked.
"""

import ast
import sys

BANNED_MODULE = "orjson"
FASTAPI_RESPONSES = "fastapi.responses"
FASTAPI_CLASS = "ORJSONResponse"


def _is_orjson(module: str) -> bool:
    return module == BANNED_MODULE or module.startswith(BANNED_MODULE + ".")


def _dotted_name(node: ast.expr):
    """`a.b.c` for a chain of names and attributes, else None."""
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name):
        return None
    parts.append(node.id)
    return ".".join(reversed(parts))


def check_source(source: str, path: str = "<string>") -> list[tuple[int, str]]:
    """(line, message) for every banned import or use in `source`."""
    tree = ast.parse(source, filename=path)
    errors = []
    bound = {}  # local name -> the module or object it names
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if _is_orjson(alias.name):
                    errors.append(
                        (node.lineno, f"`import {alias.name}`: import meteorjson")
                    )
                if alias.asname:
                    bound[alias.asname] = alias.name
                else:
                    head = alias.name.split(".")[0]
                    bound[head] = head
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            if _is_orjson(node.module):
                errors.append(
                    (node.lineno, f"`from {node.module} import`: import meteorjson")
                )
                continue
            for alias in node.names:
                if node.module == FASTAPI_RESPONSES and alias.name in (
                    FASTAPI_CLASS,
                    "*",
                ):
                    errors.append(
                        (
                            node.lineno,
                            f"`from {FASTAPI_RESPONSES} import {alias.name}`: "
                            f"import {FASTAPI_CLASS} from sglang.srt.utils.json_response",
                        )
                    )
                bound[alias.asname or alias.name] = f"{node.module}.{alias.name}"
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Attribute) and node.attr == FASTAPI_CLASS):
            continue
        base = _dotted_name(node.value)
        if base is None:
            continue
        head, _, rest = base.partition(".")
        if head not in bound:
            continue
        resolved = bound[head] + ("." + rest if rest else "")
        if resolved == FASTAPI_RESPONSES:
            errors.append(
                (
                    node.lineno,
                    f"`{base}.{FASTAPI_CLASS}` is FastAPI's: use "
                    f"sglang.srt.utils.json_response.{FASTAPI_CLASS}",
                )
            )
    return sorted(errors)


def main(paths: list[str]) -> int:
    failed = False
    for path in paths:
        with open(path, encoding="utf-8") as f:
            source = f.read()
        try:
            errors = check_source(source, path)
        except SyntaxError:
            continue  # check-ast reports it
        for line, message in errors:
            print(f"{path}:{line}: {message}")
            failed = True
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
