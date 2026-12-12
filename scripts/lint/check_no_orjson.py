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

Names resolve through Python's scopes: an import inside one function does not
reach another, a parameter or assignment shadows an outer import, a
comprehension's loop variable stays inside the comprehension, and a class body
is not visible from its methods. Within one scope a name counts as FastAPI's
if any import there binds it to `fastapi.responses`, whatever else binds it and
in whatever order. Dynamic imports such as `importlib.import_module("orjson")`
are not checked.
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


class _Scope:
    def __init__(self, parent, is_class: bool = False):
        self.parent = parent
        self.is_class = is_class
        self.bound = set()  # every name any statement binds here
        self.imports = {}  # name -> everything an import here binds it to

    def bind_import(self, name: str, target: str) -> None:
        self.bound.add(name)
        self.imports.setdefault(name, set()).add(target)

    def bind_other(self, name: str) -> None:
        self.bound.add(name)

    def lookup(self, name: str) -> set:
        """What `name` may import here, from the innermost scope binding it.
        An enclosing class body is skipped, as Python skips it for the
        functions and comprehensions nested in it."""
        scope, innermost = self, True
        while scope is not None:
            if (innermost or not scope.is_class) and name in scope.bound:
                return scope.imports.get(name, set())
            scope, innermost = scope.parent, False
        return set()


class _Checker(ast.NodeVisitor):
    def __init__(self):
        self.scope = _Scope(None)
        self.errors = []
        self.uses = []  # (Attribute node, the scope it appears in)

    def _visit_in(self, scope: _Scope, nodes) -> None:
        outer, self.scope = self.scope, scope
        for node in nodes:
            self.visit(node)
        self.scope = outer

    def _function_scope(self, args: ast.arguments) -> _Scope:
        scope = _Scope(self.scope)
        for arg in (*args.posonlyargs, *args.args, *args.kwonlyargs):
            scope.bind_other(arg.arg)
        for arg in (args.vararg, args.kwarg):
            if arg is not None:
                scope.bind_other(arg.arg)
        return scope

    def visit_FunctionDef(self, node) -> None:
        # Decorators, defaults and annotations run in the enclosing scope.
        for decorator in node.decorator_list:
            self.visit(decorator)
        self.visit(node.args)
        if node.returns is not None:
            self.visit(node.returns)
        self.scope.bind_other(node.name)
        self._visit_in(self._function_scope(node.args), node.body)

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_Lambda(self, node) -> None:
        self.visit(node.args)
        self._visit_in(self._function_scope(node.args), [node.body])

    def visit_ClassDef(self, node) -> None:
        for expr in (*node.decorator_list, *node.bases, *node.keywords):
            self.visit(expr)
        self.scope.bind_other(node.name)
        self._visit_in(_Scope(self.scope, is_class=True), node.body)

    def _visit_comprehension(self, node, elements) -> None:
        # The first iterable runs in the enclosing scope; loop variables,
        # conditions, later iterables and the elements run in the
        # comprehension's own.
        generators = node.generators
        self.visit(generators[0].iter)
        outer, self.scope = self.scope, _Scope(self.scope)
        for index, generator in enumerate(generators):
            self.visit(generator.target)
            if index:
                self.visit(generator.iter)
            for condition in generator.ifs:
                self.visit(condition)
        for element in elements:
            self.visit(element)
        self.scope = outer

    def visit_ListComp(self, node) -> None:
        self._visit_comprehension(node, [node.elt])

    visit_SetComp = visit_GeneratorExp = visit_ListComp

    def visit_DictComp(self, node) -> None:
        self._visit_comprehension(node, [node.key, node.value])

    def visit_Import(self, node) -> None:
        for alias in node.names:
            if _is_orjson(alias.name):
                self.errors.append(
                    (node.lineno, f"`import {alias.name}`: import meteorjson")
                )
            if alias.asname:
                self.scope.bind_import(alias.asname, alias.name)
            else:
                head = alias.name.split(".")[0]
                self.scope.bind_import(head, head)

    def visit_ImportFrom(self, node) -> None:
        if node.level or not node.module:
            for alias in node.names:
                self.scope.bind_other(alias.asname or alias.name)
            return
        if _is_orjson(node.module):
            self.errors.append(
                (node.lineno, f"`from {node.module} import`: import meteorjson")
            )
            return
        for alias in node.names:
            if node.module == FASTAPI_RESPONSES and alias.name in (FASTAPI_CLASS, "*"):
                self.errors.append(
                    (
                        node.lineno,
                        f"`from {FASTAPI_RESPONSES} import {alias.name}`: "
                        f"import {FASTAPI_CLASS} from sglang.srt.utils.json_response",
                    )
                )
            self.scope.bind_import(
                alias.asname or alias.name, f"{node.module}.{alias.name}"
            )

    def visit_ExceptHandler(self, node) -> None:
        if node.name:
            self.scope.bind_other(node.name)
        self.generic_visit(node)

    def visit_Name(self, node) -> None:
        if isinstance(node.ctx, (ast.Store, ast.Del)):
            self.scope.bind_other(node.id)

    def visit_Attribute(self, node) -> None:
        if node.attr == FASTAPI_CLASS:
            self.uses.append((node, self.scope))
        self.generic_visit(node)


def check_source(source: str, path: str = "<string>") -> list[tuple[int, str]]:
    """(line, message) for every banned import or use in `source`."""
    checker = _Checker()
    checker.visit(ast.parse(source, filename=path))
    errors = list(checker.errors)
    # Resolved after the whole file is read, so a binding later in a scope
    # still counts, as it does at run time.
    for node, scope in checker.uses:
        base = _dotted_name(node.value)
        if base is None:
            continue
        head, _, rest = base.partition(".")
        suffix = "." + rest if rest else ""
        if any(target + suffix == FASTAPI_RESPONSES for target in scope.lookup(head)):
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
