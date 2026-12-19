"""Diff two versions of a Python file by definition, not by line.

Names are qualified names: the ``co_qualname`` of a function's code object,
which is also the key the stage record files it under. Comments, blank lines
and line numbers do not count.
"""

from __future__ import annotations

import ast
from collections import defaultdict
from typing import Optional

import msgspec


class AddedFunction(msgspec.Struct, frozen=True, kw_only=True):
    """A new module-private helper whose stage obligation derives from its callers."""

    qualname: str
    callers: tuple[str, ...] = ()
    has_unknown_callers: bool = False


class ImportChange(msgspec.Struct, frozen=True, kw_only=True):
    """An added or updated absolute import binding in a Python module."""

    module: str
    bound_name: str
    imported_name: Optional[str] = None
    used_only_by: tuple[str, ...] = ()


class FileDiff(msgspec.Struct, frozen=True, kw_only=True):
    """What an edit of one file changes, and what it refuses."""

    changed: tuple[str, ...] = ()
    added: tuple[AddedFunction, ...] = ()
    imports: tuple[ImportChange, ...] = ()
    kernel_functions: tuple[tuple[str, str], ...] = ()
    refused: tuple[str, ...] = ()
    refused_functions: tuple[str, ...] = ()


_TRANSPARENT_DECORATORS: frozenset[str] = frozenset(
    {
        "staticmethod",
        "classmethod",
        "property",
        "abstractmethod",
        "abc.abstractmethod",
        "override",
        "typing.override",
        "final",
        "typing.final",
        "contextmanager",
        "contextlib.contextmanager",
        "wraps",
        "functools.wraps",
        "torch.no_grad",
        "torch.inference_mode",
        "capacity_decision",
    }
)


def _strip_docstrings(node: ast.AST) -> None:
    for sub in ast.walk(node):
        if isinstance(
            sub, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
        ):
            if (
                sub.body
                and isinstance(sub.body[0], ast.Expr)
                and isinstance(sub.body[0].value, ast.Constant)
                and isinstance(sub.body[0].value.value, str)
            ):
                sub.body = sub.body[1:] or [ast.Pass()]


def _is_immutable_literal(expr: Optional[ast.AST]) -> bool:
    if expr is None:
        return False
    if isinstance(expr, ast.Constant):
        return True
    if (
        isinstance(expr, ast.UnaryOp)
        and isinstance(expr.op, (ast.UAdd, ast.USub))
        and isinstance(expr.operand, ast.Constant)
    ):
        return True
    if isinstance(expr, ast.Tuple):
        return all(_is_immutable_literal(e) for e in expr.elts)
    return False


def _decorator_name(dec: ast.expr) -> str:
    target = dec.func if isinstance(dec, ast.Call) else dec
    return ast.unparse(target)


def _classify_decorators(fn: ast.AST) -> tuple[str, str]:
    """Return ('plain' | 'kernel' | 'opaque', kernel_family_or_reason)."""
    kernel_family = ""
    for dec in fn.decorator_list:
        dname = _decorator_name(dec)
        if f".{dname}".endswith(
            (".triton.jit", ".triton.autotune", ".triton.heuristics")
        ):
            kernel_family = "triton.jit"
        elif "cute.kernel" in dname or "cute.jit" in dname:
            kernel_family = "cute.kernel"
        elif "flydsl" in dname.lower():
            kernel_family = "flydsl"
        elif dname in _TRANSPARENT_DECORATORS or dname.endswith(
            (".setter", ".getter", ".deleter")
        ):
            continue
        else:
            return "opaque", dname
    if kernel_family:
        return "kernel", kernel_family
    return "plain", ""


def _ann_dump(expr: Optional[ast.AST]) -> str:
    return ast.dump(expr) if expr is not None else ""


def _compatible_signature(old_fn: ast.AST, new_fn: ast.AST) -> bool:
    oa, na = old_fn.args, new_fn.args
    if _ann_dump(old_fn.returns) != _ann_dump(new_fn.returns):
        return False
    if [x.arg for x in oa.posonlyargs] != [x.arg for x in na.posonlyargs]:
        return False
    if [_ann_dump(x.annotation) for x in oa.posonlyargs] != [
        _ann_dump(x.annotation) for x in na.posonlyargs
    ]:
        return False
    if (oa.vararg is None) != (na.vararg is None) or (oa.kwarg is None) != (
        na.kwarg is None
    ):
        return False
    if oa.vararg and (
        oa.vararg.arg != na.vararg.arg
        or _ann_dump(oa.vararg.annotation) != _ann_dump(na.vararg.annotation)
    ):
        return False
    if oa.kwarg and (
        oa.kwarg.arg != na.kwarg.arg
        or _ann_dump(oa.kwarg.annotation) != _ann_dump(na.kwarg.annotation)
    ):
        return False

    o_names = [a.arg for a in oa.args]
    n_names = [a.arg for a in na.args]
    if len(n_names) < len(o_names) or n_names[: len(o_names)] != o_names:
        return False
    for o_arg, n_arg in zip(oa.args, na.args):
        if _ann_dump(o_arg.annotation) != _ann_dump(n_arg.annotation):
            return False
    for n_arg in na.args[len(oa.args) :]:
        if n_arg.annotation is not None:
            return False

    o_all_pos = [a.arg for a in oa.posonlyargs] + o_names
    n_all_pos = [a.arg for a in na.posonlyargs] + n_names

    # Map existing positional (including posonly!) defaults by parameter name
    o_pos_defs: dict[str, ast.AST] = {}
    if oa.defaults:
        for arg_name, d_expr in zip(o_all_pos[-len(oa.defaults) :], oa.defaults):
            o_pos_defs[arg_name] = d_expr
    n_pos_defs: dict[str, ast.AST] = {}
    if na.defaults:
        for arg_name, d_expr in zip(n_all_pos[-len(na.defaults) :], na.defaults):
            n_pos_defs[arg_name] = d_expr

    # Existing parameters cannot lose defaults or introduce non-literal defaults
    for arg_name in o_all_pos:
        od = o_pos_defs.get(arg_name)
        nd = n_pos_defs.get(arg_name)
        if (od is None) != (nd is None):
            return False
        if od is not None and nd is not None and ast.dump(od) != ast.dump(nd):
            if not _is_immutable_literal(nd):
                return False
    # Newly appended positional parameters MUST have immutable literal defaults
    for arg_name in n_all_pos[len(o_all_pos) :]:
        nd = n_pos_defs.get(arg_name)
        if not _is_immutable_literal(nd):
            return False

    o_kw_names = [a.arg for a in oa.kwonlyargs]
    n_kw_names = [a.arg for a in na.kwonlyargs]
    o_kw = dict(zip(o_kw_names, oa.kw_defaults))
    n_kw = dict(zip(n_kw_names, na.kw_defaults))
    o_kw_ann = {a.arg: _ann_dump(a.annotation) for a in oa.kwonlyargs}
    n_kw_ann = {a.arg: _ann_dump(a.annotation) for a in na.kwonlyargs}
    if not set(o_kw).issubset(set(n_kw)):
        return False
    for k, od in o_kw.items():
        if o_kw_ann[k] != n_kw_ann[k]:
            return False
        nd = n_kw[k]
        if (od is None) != (nd is None):
            return False
        if od is not None and nd is not None and ast.dump(od) != ast.dump(nd):
            if not _is_immutable_literal(nd):
                return False
    for k in set(n_kw) - set(o_kw):
        # Required kwonly parameter has kw_default == None -> MUST refuse!
        if n_kw_ann[k] or not _is_immutable_literal(n_kw[k]):
            return False

    return True


def _has_forbidden_body_constructs(old_fn: ast.AST, new_fn: ast.AST) -> Optional[str]:
    if isinstance(old_fn, ast.AsyncFunctionDef) or isinstance(
        new_fn, ast.AsyncFunctionDef
    ):
        return "async_function"
    for tag, fn in (("old", old_fn), ("new", new_fn)):
        for sub in ast.walk(fn):
            if sub is not fn and isinstance(
                sub, (ast.FunctionDef, ast.AsyncFunctionDef)
            ):
                continue
            if isinstance(sub, (ast.Yield, ast.YieldFrom)):
                return f"{tag}_generator"
            if isinstance(sub, (ast.Global, ast.Nonlocal)):
                return f"{tag}_global_or_nonlocal"

    def _nested_dumps(root_fn: ast.AST) -> list[tuple[str, str]]:
        items: list[tuple[str, str]] = []
        for sub in ast.walk(root_fn):
            if sub is not root_fn and isinstance(
                sub, (ast.FunctionDef, ast.AsyncFunctionDef)
            ):
                items.append((sub.name, ast.dump(sub)))
        return items

    if _nested_dumps(old_fn) != _nested_dumps(new_fn):
        return "nested_function_changed"
    return None


def _stmt_import_bindings(
    s: ast.stmt,
) -> list[tuple[str, str, Optional[str], tuple[str, ...]]]:
    """Yield ``(bound_name, module, imported_name, canonical_key)`` per binding."""
    out: list[tuple[str, str, Optional[str], tuple[str, ...]]] = []
    if isinstance(s, ast.Import):
        for alias in s.names:
            bound = alias.asname or alias.name.split(".", 1)[0]
            imp_attr = (
                "__submodule__"
                if (alias.asname is None and "." in alias.name)
                else None
            )
            kind = "import_sub" if imp_attr else "import"
            out.append((bound, alias.name, imp_attr, (kind, alias.name, bound)))
    elif isinstance(s, ast.ImportFrom) and s.level == 0 and s.module:
        for alias in s.names:
            if alias.name == "*":
                continue
            bound = alias.asname or alias.name
            out.append(
                (bound, s.module, alias.name, ("from", s.module, alias.name, bound))
            )
    return out


def _collect_top_imports(
    body: list[ast.stmt],
) -> tuple[dict[str, tuple[str, Optional[str], tuple[str, ...]]], list[str]]:
    """Return (bound_name -> (module, imported_name, canonical_key), bad_import_reasons)."""
    imp_map: dict[str, tuple[str, Optional[str], tuple[str, ...]]] = {}
    bad: list[str] = []
    for s in body:
        if isinstance(s, ast.Import):
            for bound, mod, imp_attr, bkey in _stmt_import_bindings(s):
                if bound in imp_map:
                    bad.append(f"duplicate_import_binding:{bound}:{ast.dump(s)}")
                imp_map[bound] = (mod, imp_attr, bkey)
        elif isinstance(s, ast.ImportFrom):
            if s.level != 0 or not s.module:
                for alias in s.names:
                    b_rel = alias.asname or alias.name
                    if b_rel in imp_map:
                        bad.append(f"duplicate_import_binding:{b_rel}:{ast.dump(s)}")
                    imp_map[b_rel] = ("<relative>", alias.name, ("rel", str(s.level), s.module or "", alias.name, b_rel))
                bad.append(f"relative_import:{ast.unparse(s)}")
                continue
            for alias in s.names:
                if alias.name == "*":
                    bad.append(f"star_import:{s.module}")
            for bound, mod, imp_attr, bkey in _stmt_import_bindings(s):
                if bound in imp_map:
                    bad.append(f"duplicate_import_binding:{bound}:{ast.dump(s)}")
                imp_map[bound] = (mod, imp_attr, bkey)
    return imp_map, bad


def _module_mutated_tc_names(body: list[ast.stmt]) -> set[str]:
    """Collect any module-scope writes/rebindings of ``TYPE_CHECKING`` or ``typing``."""
    mutated: set[str] = set()
    targets = ("TYPE_CHECKING", "typing")

    def _visit(node: ast.AST, top_stmt: bool = False) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name in targets:
                mutated.add(node.name)
            for dec in node.decorator_list:
                _visit(dec)
            for d in node.args.defaults:
                _visit(d)
            for d in node.args.kw_defaults:
                if d is not None:
                    _visit(d)
            for a in (
                *node.args.posonlyargs,
                *node.args.args,
                *node.args.kwonlyargs,
                *(x for x in (node.args.vararg, node.args.kwarg) if x is not None),
            ):
                if a.annotation is not None:
                    _visit(a.annotation)
            if node.returns is not None:
                _visit(node.returns)
            return
        if isinstance(node, ast.ClassDef):
            if node.name in targets:
                mutated.add(node.name)
            for dec in node.decorator_list:
                _visit(dec)
            for b in node.bases:
                _visit(b)
            for kw in node.keywords:
                _visit(kw)
            return
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            if not top_stmt:
                for alias in node.names:
                    if isinstance(node, ast.ImportFrom) and alias.name == "*":
                        mutated.update(targets)
                        continue
                    bound = (
                        alias.asname or alias.name.split(".", 1)[0]
                        if isinstance(node, ast.Import)
                        else alias.asname or alias.name
                    )
                    if bound in targets:
                        mutated.add(bound)
            return
        if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            if node.id in targets:
                mutated.add(node.id)
        elif (
            isinstance(node, ast.Attribute)
            and isinstance(node.ctx, (ast.Store, ast.Del))
            and isinstance(node.value, ast.Name)
            and node.value.id == "typing"
            and node.attr == "TYPE_CHECKING"
        ):
            mutated.add("typing.TYPE_CHECKING")
        elif isinstance(node, ast.ExceptHandler) and node.name in targets:
            mutated.add(node.name)
        elif isinstance(node, (ast.MatchAs, ast.MatchStar)) and node.name in targets:
            mutated.add(node.name)
        elif isinstance(node, ast.MatchMapping) and node.rest in targets:
            mutated.add(node.rest)
        for ch in ast.iter_child_nodes(node):
            _visit(ch)

    for s in body:
        _visit(s, top_stmt=True)
    return mutated


def _is_canonical_type_checking_guard(
    stmt: ast.stmt,
    seen_bindings: set[tuple[str, ...]],
    mutated: set[str],
) -> bool:
    """True iff ``stmt`` is a canonical ``if [typing.]TYPE_CHECKING:`` import-only block."""
    if not isinstance(stmt, ast.If):
        return False
    test = stmt.test
    is_tc = (
        isinstance(test, ast.Name)
        and test.id == "TYPE_CHECKING"
        and ("from", "typing", "TYPE_CHECKING", "TYPE_CHECKING") in seen_bindings
        and "TYPE_CHECKING" not in mutated
    )
    is_typing_tc = (
        isinstance(test, ast.Attribute)
        and isinstance(test.value, ast.Name)
        and test.value.id == "typing"
        and test.attr == "TYPE_CHECKING"
        and ("import", "typing", "typing") in seen_bindings
        and "typing" not in mutated
        and "typing.TYPE_CHECKING" not in mutated
    )
    if not (is_tc or is_typing_tc):
        return False
    return all(
        isinstance(b, (ast.Import, ast.ImportFrom, ast.Pass))
        or (
            isinstance(b, ast.Expr)
            and isinstance(b.value, ast.Constant)
            and isinstance(b.value.value, str)
        )
        for b in stmt.body
    )


def _find_name_users(
    tree: ast.Module, target_names: set[str]
) -> dict[str, tuple[set[str], bool]]:
    """Map target_name -> (outer_function_users, used_at_module_or_class_scope)."""
    users: dict[str, set[str]] = defaultdict(set)
    escaped_scope: dict[str, bool] = defaultdict(bool)

    def visit(node: ast.AST, cur_fn: Optional[str]) -> None:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            return
        if isinstance(node, ast.ClassDef) and cur_fn is None:
            for dec in node.decorator_list:
                visit(dec, None)
            for b in node.bases:
                visit(b, None)
            for kw in node.keywords:
                visit(kw, None)
            for st in node.body:
                if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    for dec in st.decorator_list:
                        visit(dec, None)
                    for d in st.args.defaults:
                        visit(d, None)
                    for d in st.args.kw_defaults:
                        if d is not None:
                            visit(d, None)
                    q = f"{node.name}.{st.name}"
                    for sub in st.body:
                        visit(sub, q)
                else:
                    visit(st, None)
            return
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and cur_fn is None:
            for dec in node.decorator_list:
                visit(dec, None)
            for d in node.args.defaults:
                visit(d, None)
            for d in node.args.kw_defaults:
                if d is not None:
                    visit(d, None)
            for sub in node.body:
                visit(sub, node.name)
            return
        if isinstance(node, ast.Name) and node.id in target_names:
            if cur_fn is None:
                escaped_scope[node.id] = True
            else:
                users[node.id].add(cur_fn)
        for ch in ast.iter_child_nodes(node):
            visit(ch, cur_fn)

    for st in tree.body:
        visit(st, None)
    return {n: (users[n], escaped_scope[n]) for n in target_names}


def _collect_all_def_qualnames(body: list[ast.stmt], prefix: str = "") -> list[str]:
    out: list[str] = []
    for s in body:
        if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef)):
            out.append(f"{prefix}{s.name}")
        elif isinstance(s, ast.ClassDef):
            out.append(f"{prefix}{s.name}")
            out.extend(_collect_all_def_qualnames(s.body, f"{prefix}{s.name}."))
    return out


def diff_source(old_src: Optional[str], new_src: Optional[str]) -> FileDiff:
    """Compare two versions of one file; None stands for an absent file."""
    if old_src is None and new_src is None:
        return FileDiff()
    if old_src is None:
        try:
            nt = ast.parse(new_src or "")
            defs = tuple(_collect_all_def_qualnames(nt.body))
        except SyntaxError:
            return FileDiff(refused=("<file>: syntax_error",))
        return FileDiff(
            refused=("<file>: file_added",),
            refused_functions=defs,
        )
    if new_src is None:
        try:
            ot = ast.parse(old_src)
            defs = tuple(_collect_all_def_qualnames(ot.body))
        except SyntaxError:
            defs = ()
        return FileDiff(
            refused=("<file>: file_deleted",),
            refused_functions=defs,
        )

    try:
        ot = ast.parse(old_src)
        nt = ast.parse(new_src)
    except SyntaxError as exc:
        return FileDiff(refused=(f"<file>: syntax_error ({exc.msg})",))

    _strip_docstrings(ot)
    _strip_docstrings(nt)
    if ast.dump(ot) == ast.dump(nt):
        return FileDiff()

    changed: list[str] = []
    added_raw: list[str] = []
    kernel_fns: list[tuple[str, str]] = []
    refused: list[str] = []
    refused_fns: list[str] = []
    imports_out: list[ImportChange] = []

    # Keep __future__ directives strictly unchanged.
    o_future = [
        ast.dump(s)
        for s in ot.body
        if isinstance(s, ast.ImportFrom) and s.module == "__future__"
    ]
    n_future = [
        ast.dump(s)
        for s in nt.body
        if isinstance(s, ast.ImportFrom) and s.module == "__future__"
    ]
    if o_future != n_future:
        refused.append("<module>: future_import_changed")

    # Check top-level imports per individual binding (appending a new symbol to
    # `from m import Base` no longer falsely marks `Base` changed).
    o_imp, o_bad_imp = _collect_top_imports(ot.body)
    n_imp, n_bad_imp = _collect_top_imports(nt.body)
    if n_bad_imp != o_bad_imp:
        for b in sorted(set(n_bad_imp) ^ set(o_bad_imp)):
            refused.append(f"<module>: {b}")
    # Also track full list of top-level import dumps to detect changes to shadowed bindings!
    o_all_imp_dumps = [
        ast.dump(s) for s in ot.body if isinstance(s, (ast.Import, ast.ImportFrom))
    ]
    n_all_imp_dumps = [
        ast.dump(s) for s in nt.body if isinstance(s, (ast.Import, ast.ImportFrom))
    ]
    if o_all_imp_dumps != n_all_imp_dumps and any(
        b.startswith("duplicate_import_binding:") for b in (o_bad_imp + n_bad_imp)
    ):
        refused.append("<module>: shadowed_import_binding_changed")
    for bname in sorted(set(o_imp) - set(n_imp)):
        refused.append(f"<module>: import_removed ({bname})")
    changed_imp_names: dict[str, tuple[str, Optional[str]]] = {}
    for bname, (mod, imp_attr, nkey) in n_imp.items():
        prev = o_imp.get(bname)
        if prev is None:
            if imp_attr == "__submodule__":
                refused.append(f"<module>: dotted_import_without_alias ({mod})")
            else:
                changed_imp_names[bname] = (mod, imp_attr)
        elif prev[2] != nkey:
            refused.append(f"<module>: import_rebound ({bname})")

    common_imp_keys = {
        k for b, (_, _, k) in o_imp.items() if b in n_imp and n_imp[b][2] == k
    }
    o_tc_mutated = _module_mutated_tc_names(ot.body)
    n_tc_mutated = _module_mutated_tc_names(nt.body)

    def walk_scope(o_body: list[ast.stmt], n_body: list[ast.stmt], prefix: str) -> None:
        o_defs: dict[str, list[ast.AST]] = defaultdict(list)
        n_defs: dict[str, list[ast.AST]] = defaultdict(list)
        o_exec: list[str] = []
        n_exec: list[str] = []
        o_order: list[str] = []
        n_order: list[str] = []

        def _emit_imp_order(
            stmt: ast.stmt, seen_keys: set[tuple[str, ...]], order_list: list[str]
        ) -> bool:
            is_raw = isinstance(stmt, ast.ImportFrom) and (
                stmt.level != 0
                or not stmt.module
                or any(a.name == "*" for a in stmt.names)
            )
            if is_raw:
                order_list.append(f"<imp_raw:{ast.dump(stmt)}>")
                return True
            emitted = False
            for _, _, _, bkey in _stmt_import_bindings(stmt):
                seen_keys.add(bkey)
                if bkey in common_imp_keys:
                    order_list.append(f"<imp:{bkey}>")
                    emitted = True
            return emitted

        o_has_imp_or_exec = False
        o_seen_imp_keys: set[tuple[str, ...]] = set()
        for s in o_body:
            if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                o_defs[s.name].append(s)
                o_order.append(f"<def:{s.name}>")
            elif isinstance(s, (ast.Import, ast.ImportFrom)) and not prefix:
                if _emit_imp_order(s, o_seen_imp_keys, o_order):
                    o_has_imp_or_exec = True
            elif not (
                isinstance(s, ast.Expr)
                and isinstance(s.value, ast.Constant)
                and isinstance(s.value.value, str)
            ):
                o_has_imp_or_exec = True
                if not prefix and _is_canonical_type_checking_guard(
                    s, o_seen_imp_keys, o_tc_mutated
                ):
                    d = f"<tc_guard:{ast.dump(s.test)}:{[ast.dump(x) for x in s.orelse]}>"
                else:
                    d = ast.dump(s)
                o_exec.append(d)
                o_order.append(d)

        n_seen_imp_keys: set[tuple[str, ...]] = set()
        for s in n_body:
            if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                n_defs[s.name].append(s)
                n_order.append(f"<def:{s.name}>")
            elif isinstance(s, (ast.Import, ast.ImportFrom)) and not prefix:
                _emit_imp_order(s, n_seen_imp_keys, n_order)
            elif not (
                isinstance(s, ast.Expr)
                and isinstance(s.value, ast.Constant)
                and isinstance(s.value.value, str)
            ):
                if not prefix and _is_canonical_type_checking_guard(
                    s, n_seen_imp_keys, n_tc_mutated
                ):
                    d = f"<tc_guard:{ast.dump(s.test)}:{[ast.dump(x) for x in s.orelse]}>"
                else:
                    d = ast.dump(s)
                n_exec.append(d)
                n_order.append(d)

        # Compare non-def statements, AND verify existing definitions did not cross
        # an executable statement or import binding!
        if o_exec != n_exec or (
            o_has_imp_or_exec
            and [x for x in o_order if not x.startswith("<def:") or x[5:-1] in n_defs]
            != [x for x in n_order if not x.startswith("<def:") or x[5:-1] in o_defs]
        ):
            scope_lbl = prefix.rstrip(".") or "<module>"
            refused.append(f"{scope_lbl}: statement_or_constant_changed")
            if prefix:
                refused_fns.append(prefix.rstrip("."))

        for rname in sorted(set(o_defs) - set(n_defs)):
            qual = f"{prefix}{rname}"
            refused.append(f"{qual}: definition_removed")
            refused_fns.append(qual)

        for name, nds in n_defs.items():
            qual = f"{prefix}{name}"
            ods = o_defs.get(name)
            if ods is None:
                if not prefix and len(nds) == 1 and isinstance(nds[0], ast.FunctionDef):
                    dk, fam = _classify_decorators(nds[0])
                    if dk == "kernel":
                        kernel_fns.append((qual, fam))
                        continue
                    if (
                        name.startswith("_")
                        and dk == "plain"
                        and not nds[0].decorator_list
                        and _has_forbidden_body_constructs(nds[0], nds[0]) is None
                        and all(
                            _is_immutable_literal(d)
                            for d in nds[0].args.defaults
                        )
                        and all(
                            _is_immutable_literal(d)
                            for d in nds[0].args.kw_defaults
                            if d is not None
                        )
                    ):
                        added_raw.append(qual)
                        continue
                refused.append(f"{qual}: definition_added")
                refused_fns.append(qual)
                continue

            if len(ods) != 1 or len(nds) != 1 or type(ods[0]) is not type(nds[0]):
                if [ast.dump(x) for x in ods] != [ast.dump(x) for x in nds]:
                    refused.append(f"{qual}: overloaded_or_retyped")
                    refused_fns.append(qual)
                continue

            od, nd = ods[0], nds[0]
            if isinstance(nd, ast.ClassDef):
                if [
                    ast.dump(x) for x in od.bases + od.keywords + od.decorator_list
                ] != [ast.dump(x) for x in nd.bases + nd.keywords + nd.decorator_list]:
                    refused.append(f"{qual}: class_header_changed")
                    refused_fns.append(qual)
                else:
                    walk_scope(od.body, nd.body, f"{qual}.")
                continue

            if ast.dump(od) == ast.dump(nd):
                continue

            dk_old, fam_old = _classify_decorators(od)
            dk_new, fam_new = _classify_decorators(nd)
            if dk_new == "kernel" and dk_old == "kernel" and fam_old == fam_new:
                if prefix:
                    refused.append(f"{qual}: class_scoped_kernel")
                    refused_fns.append(qual)
                    continue

                if [_decorator_name(d) for d in od.decorator_list] != [
                    _decorator_name(d) for d in nd.decorator_list
                ]:
                    refused.append(f"{qual}: kernel_decorator_wrapper_changed")
                    refused_fns.append(qual)
                    continue
                kernel_fns.append((qual, fam_new))
                continue

            if [ast.dump(x) for x in od.decorator_list] != [
                ast.dump(x) for x in nd.decorator_list
            ]:
                refused.append(f"{qual}: decorator_changed")
                refused_fns.append(qual)
                continue

            if dk_new == "opaque":
                refused.append(f"{qual}: opaque_decorator ({fam_new})")
                refused_fns.append(qual)
                continue

            if prefix and name in ("__init__", "__new__", "__init_subclass__"):
                refused.append(f"{qual}: constructor_on_live_class")
                refused_fns.append(qual)
                continue

            bad_body = _has_forbidden_body_constructs(od, nd)
            if bad_body is not None:
                refused.append(f"{qual}: {bad_body}")
                refused_fns.append(qual)
                continue

            if not _compatible_signature(od, nd):
                refused.append(f"{qual}: incompatible_signature")
                refused_fns.append(qual)
                continue

            changed.append(qual)

    walk_scope(ot.body, nt.body, "")

    # Changing a cache writer or one of its callees can leave stale values.
    def _dict_cache_writers(tree: ast.Module) -> set[str]:
        _mod_ctors = {
            "dict",
            "defaultdict",
            "OrderedDict",
            "WeakKeyDictionary",
            "WeakValueDictionary",
            "set",
            "list",
        }
        mutators = {"setdefault", "update", "add", "append", "extend", "pop", "clear"}

        def _call_name(call: ast.Call) -> str:
            if isinstance(call.func, ast.Name):
                return call.func.id
            return call.func.attr if isinstance(call.func, ast.Attribute) else ""

        containers: set[str] = set()
        for st in tree.body:
            if not isinstance(st, (ast.Assign, ast.AnnAssign)):
                continue
            val = st.value
            if isinstance(val, (ast.Dict, ast.List, ast.Set)) or (
                isinstance(val, ast.Call) and _call_name(val) in _mod_ctors
            ):
                targets = st.targets if isinstance(st, ast.Assign) else [st.target]
                for t in targets:
                    if isinstance(t, ast.Name) and not t.id.endswith("REGISTRY"):
                        containers.add(t.id)

        writers: set[str] = set()
        callees: dict[str, set[str]] = defaultdict(set)

        def _is_mod_or_self_cache(node: ast.expr) -> bool:
            while isinstance(node, ast.Subscript):
                node = node.value
            if isinstance(node, ast.Name):
                return node.id in containers
            return (
                isinstance(node, ast.Attribute)
                and isinstance(node.value, ast.Name)
                and node.value.id == "self"
                and "cache" in node.attr.lower()
            )

        def _scan(stmts: list[ast.stmt], pfx: str = "") -> None:
            for s in stmts:
                if isinstance(s, ast.ClassDef):
                    _scan(s.body, f"{pfx}{s.name}.")
                elif isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    q = f"{pfx}{s.name}"
                    for n in ast.walk(s):
                        target = None
                        if isinstance(n, ast.AugAssign):
                            target = n.target
                        elif (
                            isinstance(n, (ast.Subscript, ast.Attribute))
                            and isinstance(n.ctx, (ast.Store, ast.Del))
                        ):
                            target = n
                        elif isinstance(n, ast.Call):
                            name = _call_name(n)
                            if name:
                                callees[q].add(name)
                            if isinstance(n.func, ast.Attribute) and name in mutators:
                                target = n.func.value
                        if target is not None and _is_mod_or_self_cache(target):
                            writers.add(q)

        _scan(tree.body)
        return writers | {name for q in writers for name in callees[q]}

    if changed or added_raw:
        cache_writers = _dict_cache_writers(ot) | _dict_cache_writers(nt)

        def _without_cache_writers(names: list[str]) -> list[str]:
            kept = []
            for q in names:
                if q in cache_writers or q.rsplit(".", 1)[-1] in cache_writers:
                    refused.append(f"{q}: writes_dict_cache")
                    refused_fns.append(q)
                else:
                    kept.append(q)
            return kept

        if cache_writers:
            changed = _without_cache_writers(changed)
            added_raw = _without_cache_writers(added_raw)

    # Resolve users of added private helpers and changed imports
    track_names = set(added_raw) | set(changed_imp_names)
    usage = _find_name_users(nt, track_names) if track_names else {}

    swapped_or_added = set(changed) | set(added_raw) | {k for k, _ in kernel_fns}
    swapped_or_added_py = set(changed) | set(added_raw)
    added_structs: list[AddedFunction] = []
    for hname in added_raw:
        fn_users, mod_esc = usage.get(hname, (set(), False))
        non_self_users = fn_users - {hname}
        external_users = non_self_users - (swapped_or_added_py - {hname})
        unknown = bool(mod_esc or external_users or not non_self_users)
        if unknown:
            refused.append(f"{hname}: helper_escaped_or_uncalled")
            refused_fns.append(hname)
        else:
            added_structs.append(
                AddedFunction(
                    qualname=hname,
                    callers=tuple(sorted(non_self_users)),
                    has_unknown_callers=False,
                )
            )

    for bname, (mod, imp_attr) in sorted(changed_imp_names.items()):
        fn_users, mod_esc = usage.get(bname, (set(), False))
        if mod_esc or not fn_users or not fn_users.issubset(swapped_or_added):
            used_only: tuple[str, ...] = ()
            if mod_esc:
                refused.append(f"<module>: import_used_at_module_scope ({bname})")
        else:
            used_only = tuple(sorted(fn_users))
        imports_out.append(
            ImportChange(
                module=mod,
                bound_name=bname,
                imported_name=imp_attr,
                used_only_by=used_only,
            )
        )

    return FileDiff(
        changed=tuple(changed),
        added=tuple(added_structs),
        imports=tuple(imports_out),
        kernel_functions=tuple(kernel_fns),
        refused=tuple(refused),
        refused_functions=tuple(dict.fromkeys(refused_fns)),
    )
