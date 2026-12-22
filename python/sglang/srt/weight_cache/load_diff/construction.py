# SPDX-License-Identifier: Apache-2.0
"""Record the owner before loading and check which module edits can be replayed."""

from __future__ import annotations

import weakref
from typing import Any, Dict, List, Optional, Sequence, Tuple

import msgspec
from torch import nn

from .format import (
    ModuleLevel,
    NewModule,
    Walk,
    items_of,
    object_state,
    rebuildable_module,
    structure_digest,
    vars_of,
    walk_model,
)


def record_construction(model: nn.Module) -> Any:
    """Owner: what ``model`` holds right after construction, before weights load.

    Called by ``SnapshotLoader._record_construction``. The record refers to the
    model and its objects weakly; ``export`` takes it."""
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
    states = {
        path: object_state(walk.objects[path])
        for path, desc in walk.values.items()
        if desc[0] == "o" and path in refs
    }
    return Baseline(
        states=states,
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
    states: Dict[tuple, Optional[tuple]]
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
) -> Tuple[Dict[str, int], List[str], List[NewModule], List[str]]:
    """The modules now (name -> id), the names loading removed, the allowlisted
    modules loading added, and the problems: modules replaced, re-classed,
    reordered, set to None, added outside REBUILDABLE_CLASSES, or hooks changed."""
    problems = list(after.problems) + list(baseline.problems)
    built_ids = {
        id(ref())
        for _, ref in baseline.modules.values()
        if ref is not None and ref() is not None
    }
    # Also a module the model held outside its module tree (e.g. in a list).
    built_ids.update(
        id(ref()) for ref in baseline.refs.values() if isinstance(ref(), nn.Module)
    )
    modules_now: Dict[str, int] = {}
    added: Dict[int, Tuple[nn.Module, List[str]]] = {}
    for name, module in after.modules:
        modules_now[name] = id(module)
        built = baseline.modules.get(name)
        cls = type(module)
        if built is not None and built[1] is not None and built[1]() is module:
            if built[0] is cls:
                continue
            what = "re-classed"
        elif built is not None:
            what = "replaced"
        elif id(module) in built_ids:
            what = "put under another name"
        else:
            try:
                known = rebuildable_module(cls.__module__, cls.__qualname__)
            except KeyError:
                known = None
            if known is cls:
                added.setdefault(id(module), (module, []))[1].append(name)
                continue
            what = "added"
        problems.append(
            f"{name or '<model>'}: a {cls.__qualname__} module that loading {what}"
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
    new_modules = [
        NewModule(
            names,
            type(module).__module__,
            type(module).__qualname__,
            bool(vars_of(module).get("training", True)),
        )
        for module, names in added.values()
    ]
    problems += _replay_problems(baseline, after, modules_now, new_modules)
    return modules_now, removed, new_modules, problems


def _replay_problems(
    baseline: Baseline,
    after: Walk,
    modules_now: Dict[str, int],
    new_modules: Sequence[NewModule],
) -> List[str]:
    """Verify added modules append after existing children in replay order and
    contain no empty (None) child slots."""
    by_name = dict(after.modules)
    children: Dict[str, List[str]] = {}
    for new in new_modules:
        for name in new.names:
            parent, _, leaf = name.rpartition(".")
            children.setdefault(parent, []).append(leaf)
    problems = []
    for parent, leaves in children.items():
        prefix = parent + "." if parent else ""
        built = [
            name[len(prefix) :]
            for name in baseline.modules
            if name
            and name.startswith(prefix)
            and "." not in name[len(prefix) :]
            and name in modules_now
        ]
        held = vars_of(by_name[parent])["_modules"]
        if built + leaves != [key for key, child in held.items() if child is not None]:
            problems.append(
                f"{parent or '<model>'}: loading added modules among its children "
                "in an order a reader would not repeat"
            )
    for new in new_modules:
        slots = vars_of(by_name[new.names[0]])["_modules"]
        if any(child is None for child in slots.values()):
            problems.append(
                f"{new.names[0]}: a {new.qualname} module that loading added, "
                "with an empty child slot"
            )
    return problems
