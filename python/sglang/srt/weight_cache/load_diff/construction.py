# SPDX-License-Identifier: Apache-2.0
"""Record the owner before loading and check which module edits can be replayed."""

from __future__ import annotations

import weakref
from typing import Any, Dict, List, Optional, Tuple

import msgspec
from torch import nn

from .format import (
    ModuleLevel,
    Walk,
    items_of,
    structure_digest,
    vars_of,
    walk_model,
)


def record_construction(model: nn.Module) -> Any:
    """Owner: what ``model`` holds right after construction, before weights load.

    Called by ``WeightSnapshotLoader._load_raw``. The record holds weak references
    to the model and its objects until ``export`` consumes it."""
    module_level = ModuleLevel()
    walk = walk_model(model, module_level=module_level, keep_objects=True)
    refs = {}
    for path, desc in walk.values.items():
        if desc[0] in ("c", "o", "x", "g") and (ref := _weak(walk.objects[path])):
            refs[path] = ref
    hooks = {
        name: tuple((f, k, _weak(h) or h) for f, k, h in _hooks(m))
        for name, m in model.named_modules()
    }
    children = {
        name: tuple(k for k, v in m._modules.items() if v is not None)
        for name, m in walk.modules
    }
    return Baseline(
        model=weakref.ref(model),
        structure=structure_digest(model),
        modules={name: (type(m), _weak(m)) for name, m in walk.modules},
        children=children,
        hooks=hooks,
        values=walk.values,
        refs=refs,
        module_level=module_level,
        problems=walk.problems,
    )


# PyTorch's own hook tables on a module.
_HOOK_FIELDS = tuple(sorted(f for f in vars(nn.Module()) if "hook" in f))


def _hooks(module: nn.Module) -> tuple:
    """The hooks registered on ``module``, in the order they run: (table,
    key, hook) for each."""
    fields = vars_of(module)
    return tuple(
        (field, key, hook)
        for field in _HOOK_FIELDS
        if issubclass(type(fields.get(field)), dict)
        for key, hook in items_of(fields[field])
    )


def _same_hooks(built: tuple, now: tuple) -> bool:
    return len(built) == len(now) and all(
        b[:2] == n[:2] and (b[2]() if isinstance(b[2], weakref.ref) else b[2]) is n[2]
        for b, n in zip(built, now)
    )


def _weak(value: Any) -> Optional[weakref.ref]:
    try:
        return weakref.ref(value)
    except TypeError:
        return None


class Baseline(msgspec.Struct):
    """A model as it was built, before loading: what export compares with.
    Besides weak references, it holds only what Python modules' namespaces
    hold anyway, so it keeps nothing of the model alive. ``refs`` holds a weak
    reference to each object it saw that allows one, so that a new object at
    a reused address is not taken for the old one."""

    model: Any  # a weak reference to the model
    structure: Tuple[bytes, int, int]
    modules: Dict[str, Tuple[type, Optional[weakref.ref]]]
    children: Dict[str, Tuple[str, ...]]
    hooks: Dict[str, tuple]
    values: Dict[tuple, tuple]
    refs: Dict[tuple, Any]
    module_level: ModuleLevel
    problems: List[str]

    def same(self, path: tuple, value: Any) -> bool:
        """Whether ``value`` is the object the model held at ``path`` when it
        was built (as far as ids and weak references tell)."""
        built = self.values.get(path)
        if built is None or len(built) < 3 or built[1] is not type(value):
            return False
        ref = self.refs.get(path)
        return built[2] == id(value) and (ref is None or ref() is value)


def _module_changes(
    baseline: Baseline, after: Walk, model: nn.Module
) -> Tuple[Dict[str, int], List[str], List[str]]:
    """The modules now (name -> id), the names loading removed, and the
    problems: modules added, replaced or re-classed, hooks changed, and what
    the walks could not read."""
    problems = list(after.problems) + list(baseline.problems)
    modules_now: Dict[str, int] = {}
    for name, module in after.modules:
        modules_now[name] = id(module)
        built = baseline.modules.get(name)
        if built is None or built[1] is None or built[1]() is not module:
            what = "added" if built is None else "replaced"
        elif built[0] is not type(module):
            what = "re-classed"
        else:
            continue
        problems.append(
            f"{name or '<model>'}: a {type(module).__qualname__} module that "
            f"loading {what}"
        )
    removed = [name for name in baseline.modules if name not in modules_now]
    modules_by_name = dict(after.modules)
    for name in removed:
        parent, _, leaf = name.rpartition(".")
        parent_mod = modules_by_name.get(parent)
        if (
            parent_mod is not None
            and leaf in parent_mod._modules
            and parent_mod._modules[leaf] is None
        ):
            problems.append(
                f"{name}: module slot was set to None; a reader cannot "
                "distinguish it from deletion"
            )
    for name, module in after.modules:
        built_children = baseline.children.get(name)
        if built_children is None:
            continue
        cur_children = tuple(k for k, v in module._modules.items() if v is not None)
        cur_set = set(cur_children)
        built_set = set(built_children)
        if [k for k in built_children if k in cur_set] != [
            k for k in cur_children if k in built_set
        ]:
            problems.append(f"{name or '<model>'}: loading reordered child modules")
    for name, module in model.named_modules():
        if not _same_hooks(baseline.hooks.get(name, ()), _hooks(module)):
            problems.append(
                f"{name or '<model>'}: loading added, removed or reordered hooks"
            )
    return modules_now, removed, problems
