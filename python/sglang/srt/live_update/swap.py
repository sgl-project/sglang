"""Replace code objects and literal defaults of changed functions in place (Part 3.1).

Modules, classes, and function objects keep their identity; ``__code__`` (and,
for compatible literal parameter defaults, ``__defaults__`` / ``__kwdefaults__``)
are updated atomically by walking ``module.__dict__`` and class dictionaries
directly in O(module_defs) time without scanning or unfreezing the GC heap.
Uncertain constructs (changed nested closures, non-literal default mutations,
or dynamic signature changes) are conservatively refused by ``differ.py`` so the
planner routes them to ``WARM_RESTART``.
"""

from __future__ import annotations

import ast
import copy
import importlib
import math
import sys
import types
from typing import Any, Optional

import msgspec

from sglang.srt.live_update import differ


class Refused(Exception):
    """The edit cannot be expressed as an in-place code swap."""


class FunctionUndo(msgspec.Struct, frozen=True, kw_only=True):
    func: types.FunctionType
    code: types.CodeType
    defaults: Optional[tuple[object, ...]] = None
    kwdefaults: Optional[dict[str, object]] = None
    cache_wrappers: tuple[Any, ...] = ()


class SwapReport(msgspec.Struct, frozen=True, kw_only=True):
    functions: tuple[str, ...]
    undo: tuple[FunctionUndo, ...] = ()
    added_attrs: tuple[tuple[types.ModuleType, str], ...] = ()
    replaced_attrs: tuple[tuple[types.ModuleType, str, object], ...] = ()


def _collect_codes(code: types.CodeType, out: dict[str, list[types.CodeType]]) -> None:
    out.setdefault(code.co_qualname, []).append(code)
    for const in code.co_consts:
        if isinstance(const, types.CodeType):
            _collect_codes(const, out)


def _const_key(val: Any) -> Any:
    if isinstance(val, types.CodeType):
        return ("code", _code_fingerprint(val))
    if isinstance(val, float):
        if math.isnan(val):
            return ("nan",)
        return ("float", val, math.copysign(1.0, val))
    if isinstance(val, tuple):
        return ("tuple", tuple(_const_key(x) for x in val))
    if isinstance(val, frozenset):
        return ("frozenset", frozenset(_const_key(x) for x in val))
    return (type(val).__qualname__, val)


def _code_fingerprint(code: types.CodeType) -> tuple[Any, ...]:
    """Compare executable bytecode, exception table, flags, and constants (ignoring docstring at slot 0)."""
    consts = list(code.co_consts)
    if (
        consts
        and isinstance(consts[0], str)
        and code.co_name
        not in ("<lambda>", "<genexpr>", "<listcomp>", "<setcomp>", "<dictcomp>")
    ):
        consts = [None] + consts[1:]
    return (
        code.co_code,
        code.co_exceptiontable,
        code.co_flags,
        code.co_argcount,
        code.co_posonlyargcount,
        code.co_kwonlyargcount,
        code.co_nlocals,
        code.co_names,
        code.co_varnames,
        code.co_freevars,
        code.co_cellvars,
        tuple(_const_key(c) for c in consts),
    )


def _unwrap_callable(obj: Any, cache_holders: list[Any]) -> list[types.FunctionType]:
    """Extract underlying ``FunctionType``(s) from descriptors and transparent wrappers."""
    out: list[types.FunctionType] = []
    seen: set[int] = set()

    def _step(cur: Any) -> None:
        if id(cur) in seen or type(cur).__name__ == "LazyImport":
            return
        seen.add(id(cur))
        if isinstance(cur, types.FunctionType):
            out.append(cur)
        if isinstance(cur, (staticmethod, classmethod)):
            _step(cur.__func__)
        elif isinstance(cur, property):
            for acc in (cur.fget, cur.fset, cur.fdel):
                if acc is not None:
                    _step(acc)
        w = getattr(cur, "__wrapped__", None)
        if w is not None:
            if callable(getattr(cur, "cache_clear", None)):
                cache_holders.append(cur)
            _step(w)

    _step(obj)
    return out


def _module_functions(
    module: types.ModuleType,
    filename: str,
    target_quals: Optional[set[str]] = None,
) -> tuple[list[types.FunctionType], dict[types.FunctionType, list[Any]]]:
    """Collect ``FunctionType`` objects reachable through ``module.__dict__`` and its classes."""
    found: list[types.FunctionType] = []
    seen_fn: set[int] = set()
    caches_by_fn: dict[types.FunctionType, list[Any]] = {}

    def _visit_obj(val: Any) -> None:
        holders: list[Any] = []
        for fn in _unwrap_callable(val, holders):
            if (
                fn.__code__.co_filename == filename
                and fn.__globals__ is module.__dict__
                and (target_quals is None or fn.__code__.co_qualname in target_quals)
            ):
                if id(fn) not in seen_fn:
                    seen_fn.add(id(fn))
                    found.append(fn)
                if holders:
                    caches_by_fn.setdefault(fn, []).extend(holders)

    seen_cls: set[int] = set()

    def _visit_class(cls_obj: type) -> None:
        if id(cls_obj) in seen_cls:
            return
        seen_cls.add(id(cls_obj))
        for cval in list(cls_obj.__dict__.values()):
            if (
                isinstance(cval, type)
                and getattr(cval, "__module__", None) == module.__name__
            ):
                _visit_class(cval)
            else:
                _visit_obj(cval)

    for val in list(module.__dict__.values()):
        if (
            isinstance(val, type)
            and getattr(val, "__module__", None) == module.__name__
        ):
            _visit_class(val)
        else:
            _visit_obj(val)
    return found, caches_by_fn


_NON_LITERAL = object()


def _extract_ast_default_specs(
    src: str, target_quals: set[str]
) -> dict[str, tuple[list[tuple[str, Any, str]], list[tuple[str, Any, str]]]]:
    tree = ast.parse(src)
    out: dict[str, tuple[list[tuple[str, Any, str]], list[tuple[str, Any, str]]]] = {}

    def _eval_lit(expr: ast.AST) -> Any:
        if not differ._is_immutable_literal(expr):
            return _NON_LITERAL
        try:
            return ast.literal_eval(expr)
        except Exception:
            return _NON_LITERAL

    def walk(body: list[ast.stmt], prefix: str = "") -> None:
        for s in body:
            if isinstance(s, ast.ClassDef):
                walk(s.body, f"{prefix}{s.name}.")
            elif isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef)):
                q = f"{prefix}{s.name}"
                if q in target_quals:
                    all_pos = [a.arg for a in s.args.posonlyargs] + [
                        a.arg for a in s.args.args
                    ]
                    pos_sp = (
                        [
                            (pname, _eval_lit(d), ast.dump(d))
                            for pname, d in zip(
                                all_pos[-len(s.args.defaults) :], s.args.defaults
                            )
                        ]
                        if s.args.defaults
                        else []
                    )
                    kw_sp = [
                        (a.arg, _eval_lit(d), ast.dump(d))
                        for a, d in zip(s.args.kwonlyargs, s.args.kw_defaults)
                        if d is not None
                    ]
                    out[q] = (pos_sp, kw_sp)

    walk(tree.body)
    return out


def apply(*, module: types.ModuleType, old_src: str, new_src: str) -> SwapReport:
    """Swap the functions of ``module`` whose body or literal defaults differ."""
    fdiff = differ.diff_source(old_src, new_src)
    if fdiff.refused:
        raise Refused(list(fdiff.refused))
    if not fdiff.changed and not fdiff.added and not fdiff.imports:
        return SwapReport(functions=())

    filename = getattr(module, "__file__", None) or "<module>"
    old_codes: dict[str, list[types.CodeType]] = {}
    new_codes: dict[str, list[types.CodeType]] = {}
    _collect_codes(compile(old_src, filename, "exec", dont_inherit=True), old_codes)
    _collect_codes(compile(new_src, filename, "exec", dont_inherit=True), new_codes)

    changed_set = set(fdiff.changed)
    old_specs = _extract_ast_default_specs(old_src, changed_set)
    new_specs = _extract_ast_default_specs(new_src, changed_set)

    target_old_codes = {c for q in changed_set for c in old_codes.get(q, ())}
    cur_frame = sys._getframe(0)
    for tid, frame in sys._current_frames().items():
        f = frame
        while f is not None:
            if f is not cur_frame and f.f_code in target_old_codes:
                raise Refused([f"{f.f_code.co_qualname}: active frame on thread {tid}"])
            f = f.f_back

    live_fns, caches_by_fn = _module_functions(module, filename, changed_set)
    matched_quals = {fn.__code__.co_qualname for fn in live_fns}
    missing_quals = sorted(changed_set - matched_quals)
    if missing_quals:
        raise Refused(
            [f"{q}: zero live matches in loaded module" for q in missing_quals]
        )
    planned_swaps: list[
        tuple[
            types.FunctionType,
            types.CodeType,
            bool,
            Optional[tuple[Any, ...]],
            Optional[dict[str, Any]],
            tuple[Any, ...],
        ]
    ] = []

    for fn in live_fns:
        qual = fn.__code__.co_qualname
        olds = sorted(old_codes.get(qual, []), key=lambda c: c.co_firstlineno)
        news = sorted(new_codes.get(qual, []), key=lambda c: c.co_firstlineno)
        lines = [c.co_firstlineno for c in olds]
        if len(olds) != len(news) or len(set(lines)) != len(lines):
            raise Refused([f"{qual}: cannot match code objects one to one"])
        if fn.__code__.co_firstlineno not in lines:
            raise Refused([f"{qual}: live code lineno does not match old_src"])
        new_code = news[lines.index(fn.__code__.co_firstlineno)]
        if new_code.co_freevars != fn.__code__.co_freevars:
            raise Refused([f"{qual}: closure freevars changed"])
        if new_code.co_cellvars != fn.__code__.co_cellvars:
            raise Refused([f"{qual}: closure cellvars changed"])

        update_defs = qual in new_specs
        pos_d: Optional[tuple[Any, ...]] = None
        kw_d: Optional[dict[str, Any]] = None
        if update_defs:
            o_p, o_k = old_specs.get(qual, ([], []))
            n_p, n_k = new_specs[qual]
            old_rt_pos = fn.__defaults__ or ()
            old_pos_map = {
                pname: (old_rt_pos[i], adump)
                for i, (pname, _, adump) in enumerate(o_p)
                if i < len(old_rt_pos)
            }
            built_pos: list[Any] = []
            for pname, lval, ndump in n_p:
                if pname in old_pos_map and old_pos_map[pname][1] == ndump:
                    built_pos.append(old_pos_map[pname][0])
                elif lval is not _NON_LITERAL:
                    built_pos.append(lval)
                else:
                    raise Refused([f"{qual}: non-literal default changed on {pname}"])
            pos_d = tuple(built_pos) if built_pos else None

            old_rt_kw = fn.__kwdefaults__ or {}
            old_kw_dumps = {kname: adump for kname, _, adump in o_k}
            built_kw: dict[str, Any] = {}
            for kname, lval, ndump in n_k:
                if kname in old_rt_kw and old_kw_dumps.get(kname) == ndump:
                    built_kw[kname] = old_rt_kw[kname]
                elif lval is not _NON_LITERAL:
                    built_kw[kname] = lval
                else:
                    raise Refused([f"{qual}: non-literal kwdefault changed on {kname}"])
            kw_d = built_kw if built_kw else None

        planned_swaps.append(
            (fn, new_code, update_defs, pos_d, kw_d, tuple(caches_by_fn.get(fn, ())))
        )

    resolved_imports: list[tuple[str, object]] = []
    for imp in fdiff.imports:
        if imp.imported_name == "__submodule__":
            top_m = importlib.import_module(imp.module)
            val: object = importlib.import_module(imp.module.split(".", 1)[0])
            _ = top_m
        elif imp.imported_name is not None:
            mod_obj = importlib.import_module(imp.module)
            val = getattr(mod_obj, imp.imported_name)
        else:
            val = importlib.import_module(imp.module)
        resolved_imports.append((imp.bound_name, val))

    added_fns: list[tuple[str, types.FunctionType]] = []
    if fdiff.added:
        added_names = {a.qualname for a in fdiff.added}
        added_specs = _extract_ast_default_specs(new_src, added_names)
        for a in fdiff.added:
            acodes = new_codes.get(a.qualname, [])
            if len(acodes) != 1:
                raise Refused([f"{a.qualname}: ambiguous code object for added helper"])
            p_sp, k_sp = added_specs.get(a.qualname, ([], []))
            if any(v is _NON_LITERAL for _, v, _ in p_sp + k_sp):
                raise Refused([f"{a.qualname}: non-literal default on added helper"])
            pos_d = tuple(v for _, v, _ in p_sp) if p_sp else None
            kw_d = {k: v for k, v, _ in k_sp} if k_sp else None
            new_fn = types.FunctionType(acodes[0], module.__dict__, a.qualname, pos_d)
            if kw_d is not None:
                new_fn.__kwdefaults__ = dict(kw_d)
            added_fns.append((a.qualname, new_fn))

    added_attrs: list[tuple[types.ModuleType, str]] = []
    replaced_attrs: list[tuple[types.ModuleType, str, object]] = []
    for attr_name, val in [*resolved_imports, *added_fns]:
        if hasattr(module, attr_name):
            replaced_attrs.append((module, attr_name, getattr(module, attr_name)))
        else:
            added_attrs.append((module, attr_name))
        setattr(module, attr_name, val)

    undos: list[FunctionUndo] = []
    for fn, new_code, update_defs, pos_d, kw_d, cache_ws in planned_swaps:
        undos.append(
            FunctionUndo(
                func=fn,
                code=fn.__code__,
                defaults=fn.__defaults__,
                kwdefaults=(
                    copy.copy(fn.__kwdefaults__)
                    if fn.__kwdefaults__ is not None
                    else None
                ),
                cache_wrappers=cache_ws,
            )
        )
        fn.__code__ = new_code
        if update_defs:
            fn.__defaults__ = pos_d
            fn.__kwdefaults__ = copy.copy(kw_d) if kw_d is not None else None
        for cw in cache_ws:
            cw.cache_clear()

    return SwapReport(
        functions=fdiff.changed,
        undo=tuple(undos),
        added_attrs=tuple(added_attrs),
        replaced_attrs=tuple(replaced_attrs),
    )


def verify(*, module: types.ModuleType, expected_src: str) -> None:
    """Raise if ``module``'s live callables do not match ``expected_src``."""
    filename = getattr(module, "__file__", None) or "<module>"
    exp_tree = ast.parse(expected_src)
    exp_codes: dict[str, list[types.CodeType]] = {}
    _collect_codes(
        compile(expected_src, filename, "exec", dont_inherit=True), exp_codes
    )

    kernel_quals: set[str] = set()
    for top_k in exp_tree.body:
        if isinstance(top_k, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if differ._classify_decorators(top_k)[0] == "kernel":
                kernel_quals.add(top_k.name)
        elif isinstance(top_k, ast.ClassDef):
            for mk in top_k.body:
                if isinstance(mk, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    if differ._classify_decorators(mk)[0] == "kernel":
                        kernel_quals.add(f"{top_k.name}.{mk.name}")

    top_quals = {
        q
        for q in exp_codes
        if q != "<module>" and ".<locals>." not in q and q not in kernel_quals
    }
    exp_specs = _extract_ast_default_specs(expected_src, top_quals)
    live_fns, _ = _module_functions(module, filename, top_quals)
    live_by_qual: dict[str, list[types.FunctionType]] = {}
    for fn in live_fns:
        live_by_qual.setdefault(fn.__code__.co_qualname, []).append(fn)

    for qual in top_quals:
        fns = live_by_qual.get(qual, [])
        if not fns:
            continue
        exp_fps = {_code_fingerprint(c) for c in exp_codes.get(qual, ())}
        p_sp, k_sp = exp_specs.get(qual, ([], []))
        for fn in fns:
            if _code_fingerprint(fn.__code__) not in exp_fps:
                raise RuntimeError(f"Live function {qual} code/constants mismatch")
            if len(fns) == 1:
                rt_pos = fn.__defaults__ or ()
                if len(rt_pos) != len(p_sp):
                    raise RuntimeError(
                        f"Live function {qual} __defaults__ length mismatch"
                    )
                for idx, (_, lval, _) in enumerate(p_sp):
                    if lval is not _NON_LITERAL and (
                        type(rt_pos[idx]) is not type(lval) or rt_pos[idx] != lval
                    ):
                        raise RuntimeError(
                            f"Live function {qual} default mismatch at index {idx}"
                        )
                rt_kw = fn.__kwdefaults__ or {}
                if set(rt_kw.keys()) != {k for k, _, _ in k_sp}:
                    raise RuntimeError(
                        f"Live function {qual} __kwdefaults__ keys mismatch"
                    )
                for kname, lval, _ in k_sp:
                    if lval is not _NON_LITERAL and (
                        type(rt_kw[kname]) is not type(lval) or rt_kw[kname] != lval
                    ):
                        raise RuntimeError(
                            f"Live function {qual} kwdefault mismatch on {kname}"
                        )


def rollback(report: SwapReport) -> None:
    """Put back the code objects and module attributes that ``report`` changed."""
    for u in reversed(report.undo):
        u.func.__code__ = u.code
        u.func.__defaults__ = u.defaults
        u.func.__kwdefaults__ = (
            copy.copy(u.kwdefaults) if u.kwdefaults is not None else None
        )
        for cw in u.cache_wrappers:
            cw.cache_clear()
    for mod, name, prev_val in reversed(report.replaced_attrs):
        setattr(mod, name, prev_val)
    for mod, name in reversed(report.added_attrs):
        try:
            delattr(mod, name)
        except AttributeError:
            pass
