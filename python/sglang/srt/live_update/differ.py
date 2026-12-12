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
        if dname in ("triton.jit", "triton.autotune") or dname.endswith(
            (".triton.jit", ".triton.autotune")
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


def _compatible_signature(old_fn: ast.AST, new_fn: ast.AST) -> bool:
    oa, na = old_fn.args, new_fn.args
    if [x.arg for x in oa.posonlyargs] != [x.arg for x in na.posonlyargs]:
        return False
    if (oa.vararg is None) != (na.vararg is None) or (oa.kwarg is None) != (
        na.kwarg is None
    ):
        return False
    if oa.vararg and oa.vararg.arg != na.vararg.arg:
        return False
    if oa.kwarg and oa.kwarg.arg != na.kwarg.arg:
        return False

    o_names = [a.arg for a in oa.args]
    n_names = [a.arg for a in na.args]
    if len(n_names) < len(o_names) or n_names[: len(o_names)] != o_names:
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
    if not set(o_kw).issubset(set(n_kw)):
        return False
    for k, od in o_kw.items():
        nd = n_kw[k]
        if (od is None) != (nd is None):
            return False
        if od is not None and nd is not None and ast.dump(od) != ast.dump(nd):
            if not _is_immutable_literal(nd):
                return False
    for k in set(n_kw) - set(o_kw):
        # Required kwonly parameter has kw_default == None -> MUST refuse!
        if not _is_immutable_literal(n_kw[k]):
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


def _collect_top_imports(
    body: list[ast.stmt],
) -> tuple[dict[str, tuple[str, Optional[str], str]], list[str]]:
    """Return (bound_name -> (module, imported_name, dump), bad_relative_or_star_reasons)."""
    imp_map: dict[str, tuple[str, Optional[str], str]] = {}
    bad: list[str] = []
    for s in body:
        if isinstance(s, ast.Import):
            for alias in s.names:
                bound = alias.asname or alias.name.split(".", 1)[0]
                if bound in imp_map:
                    bad.append(f"duplicate_import_binding:{bound}:{ast.dump(s)}")
                if alias.asname is None and "." in alias.name:
                    imp_map[bound] = (alias.name, "__submodule__", ast.dump(s))
                else:
                    imp_map[bound] = (alias.name, None, ast.dump(s))
        elif isinstance(s, ast.ImportFrom):
            if s.level != 0 or not s.module:
                for alias in s.names:
                    b_rel = alias.asname or alias.name
                    if b_rel in imp_map:
                        bad.append(f"duplicate_import_binding:{b_rel}:{ast.dump(s)}")
                    imp_map[b_rel] = ("<relative>", alias.name, ast.dump(s))
                bad.append(f"relative_import:{ast.unparse(s)}")
                continue
            for alias in s.names:
                if alias.name == "*":
                    bad.append(f"star_import:{s.module}")
                    continue
                bound = alias.asname or alias.name
                if bound in imp_map:
                    bad.append(f"duplicate_import_binding:{bound}:{ast.dump(s)}")
                imp_map[bound] = (s.module, alias.name, ast.dump(s))
    return imp_map, bad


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

    # Check top-level imports (including removed relative or shadowed imports)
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
    for bname, (mod, imp_attr, ndump) in n_imp.items():
        prev = o_imp.get(bname)
        if prev is None or prev[2] != ndump:
            if imp_attr == "__submodule__":
                refused.append(f"<module>: dotted_import_without_alias ({mod})")
            else:
                changed_imp_names[bname] = (mod, imp_attr)

    def walk_scope(o_body: list[ast.stmt], n_body: list[ast.stmt], prefix: str) -> None:
        o_defs: dict[str, list[ast.AST]] = defaultdict(list)
        n_defs: dict[str, list[ast.AST]] = defaultdict(list)
        o_exec: list[str] = []
        n_exec: list[str] = []
        o_order: list[str] = []
        n_order: list[str] = []

        common_imp_dumps = {
            ast.dump(s)
            for s in o_body
            if isinstance(s, (ast.Import, ast.ImportFrom)) and not prefix
        } & {
            ast.dump(s)
            for s in n_body
            if isinstance(s, (ast.Import, ast.ImportFrom)) and not prefix
        }
        o_has_imp_or_exec = False
        for s in o_body:
            if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                o_defs[s.name].append(s)
                o_order.append(f"<def:{s.name}>")
            elif isinstance(s, (ast.Import, ast.ImportFrom)) and not prefix:
                d = ast.dump(s)
                if d in common_imp_dumps:
                    o_has_imp_or_exec = True
                    o_order.append(f"<imp:{d}>")
            elif not (
                isinstance(s, ast.Expr)
                and isinstance(s.value, ast.Constant)
                and isinstance(s.value.value, str)
            ):
                o_has_imp_or_exec = True
                d = ast.dump(s)
                o_exec.append(d)
                o_order.append(d)

        for s in n_body:
            if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                n_defs[s.name].append(s)
                n_order.append(f"<def:{s.name}>")
            elif isinstance(s, (ast.Import, ast.ImportFrom)) and not prefix:
                d = ast.dump(s)
                if d in common_imp_dumps:
                    n_order.append(f"<imp:{d}>")
            elif not (
                isinstance(s, ast.Expr)
                and isinstance(s.value, ast.Constant)
                and isinstance(s.value.value, str)
            ):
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

                def _dec_head_sig(d: ast.expr) -> str:
                    target = d.func if isinstance(d, ast.Call) else d
                    return ast.unparse(target)

                if [_dec_head_sig(d) for d in od.decorator_list] != [
                    _dec_head_sig(d) for d in nd.decorator_list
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

    # 15-line conservative dict-cache writer guard: if a changed/added function or its
    # intra-file callee writes to a module-level `= {}` dict (excluding `*REGISTRY`)
    # or `self.*cache*` attribute, refuse in-place swap (-> WARM_RESTART).
    def _dict_cache_writers(tree: ast.Module) -> set[str]:
        mod_dicts: set[str] = set()
        for st in tree.body:
            if isinstance(st, (ast.Assign, ast.AnnAssign)):
                val = getattr(st, "value", None)
                if isinstance(val, ast.Dict) and len(val.keys) == 0:
                    tgts = st.targets if isinstance(st, ast.Assign) else [st.target]
                    for t in tgts:
                        if isinstance(t, ast.Name) and not t.id.endswith("REGISTRY"):
                            mod_dicts.add(t.id)
        writers: set[str] = set()
        callees: dict[str, set[str]] = defaultdict(set)

        def _scan(stmts: list[ast.stmt], pfx: str = "") -> None:
            for s in stmts:
                if isinstance(s, ast.ClassDef):
                    _scan(s.body, f"{pfx}{s.name}.")
                elif isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    q = f"{pfx}{s.name}"
                    writes = False
                    for n in ast.walk(s):
                        if isinstance(n, ast.Subscript) and isinstance(
                            n.ctx, (ast.Store, ast.Del)
                        ):
                            if (
                                isinstance(n.value, ast.Name)
                                and n.value.id in mod_dicts
                            ):
                                writes = True
                            elif (
                                isinstance(n.value, ast.Attribute)
                                and isinstance(n.value.value, ast.Name)
                                and n.value.value.id == "self"
                                and "cache" in n.value.attr.lower()
                            ):
                                writes = True
                        elif (
                            isinstance(n, ast.Attribute)
                            and isinstance(n.ctx, (ast.Store, ast.Del))
                            and isinstance(n.value, ast.Name)
                            and n.value.id == "self"
                            and "cache" in n.attr.lower()
                        ):
                            writes = True
                        elif isinstance(n, ast.Call) and isinstance(
                            n.func, ast.Attribute
                        ):
                            callees[q].add(n.func.attr)
                            if n.func.attr in ("setdefault", "update"):
                                if (
                                    isinstance(n.func.value, ast.Name)
                                    and n.func.value.id in mod_dicts
                                ):
                                    writes = True
                                elif (
                                    isinstance(n.func.value, ast.Attribute)
                                    and isinstance(n.func.value.value, ast.Name)
                                    and n.func.value.value.id == "self"
                                    and "cache" in n.func.value.attr.lower()
                                ):
                                    writes = True
                        elif isinstance(n, ast.Call) and isinstance(n.func, ast.Name):
                            callees[q].add(n.func.id)
                    if writes:
                        writers.add(q)

        _scan(tree.body)
        extra: set[str] = set()
        for wq in writers:
            extra |= callees.get(wq, set())
        return writers | extra

    if changed or added_raw:
        cache_writers = _dict_cache_writers(ot) | _dict_cache_writers(nt)
        if cache_writers:
            kept_changed: list[str] = []
            for q in changed:
                if q in cache_writers or q.rsplit(".", 1)[-1] in cache_writers:
                    refused.append(f"{q}: writes_dict_cache")
                    refused_fns.append(q)
                else:
                    kept_changed.append(q)
            changed = kept_changed
            kept_added: list[str] = []
            for h in added_raw:
                if h in cache_writers or h.rsplit(".", 1)[-1] in cache_writers:
                    refused.append(f"{h}: writes_dict_cache")
                    refused_fns.append(h)
                else:
                    kept_added.append(h)
            added_raw = kept_added

    # Resolve users of added private helpers and changed imports
    track_names = set(added_raw) | set(changed_imp_names)
    usage = _find_name_users(nt, track_names) if track_names else {}

    swapped_or_added = set(changed) | set(added_raw) | {k for k, _ in kernel_fns}
    added_structs: list[AddedFunction] = []
    for hname in added_raw:
        fn_users, mod_esc = usage.get(hname, (set(), False))
        external_users = fn_users - (swapped_or_added - {hname})
        unknown = bool(mod_esc or external_users or not fn_users)
        if unknown:
            refused.append(f"{hname}: helper_escaped_or_uncalled")
            refused_fns.append(hname)
        else:
            added_structs.append(
                AddedFunction(
                    qualname=hname,
                    callers=tuple(sorted(fn_users - {hname})),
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
