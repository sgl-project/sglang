# SPDX-License-Identifier: Apache-2.0
"""Compare Python state with the construction baseline and encode replay operations."""

from __future__ import annotations

import sys
import types
from collections import OrderedDict, defaultdict
from typing import Any, Dict, List, Set

import torch

from .construction import Baseline
from .format import (
    MUTABLE_CONTAINERS,
    EncodeContext,
    StorageTable,
    Unencodable,
    Walk,
    decode_key,
    encode_path,
    encode_value,
    is_data_leaf,
    is_named_tuple,
    leaf_key,
    object_state,
    path_str,
)


def _encode_context(
    baseline: Baseline,
    after: Walk,
    table: StorageTable,
    tensor_ids: Dict[int, int],
    device: torch.device,
) -> EncodeContext:
    def keep(here, value):
        built = baseline.values.get(here)
        if built is None:
            return False
        if is_data_leaf(value):  # unchanged data: the reader's own may differ
            return built == ("v", leaf_key(value))
        return built[0] in ("c", "o", "g", "x", "y") and baseline.same(here, value)

    # Plain objects and containers/NamedTuples the reader already holds at a
    # kept path are referred to there; fresh mutable containers and rebuilt
    # NamedTuples are registered at their first actual encoding so shadowed
    # alias paths cannot hide a loaded value.
    paths: Dict[int, tuple] = {}
    for path, desc in after.values.items():
        if desc[0] == "o":
            paths.setdefault(desc[2], path)
    for path, desc in reversed(list(after.values.items())):
        if (
            desc[0] == "c"
            and (desc[1] in MUTABLE_CONTAINERS or is_named_tuple(desc[1]))
            and baseline.same(path, after.objects[path])
        ):
            paths[desc[2]] = path
    built_paths = {
        baseline.values[path][2]: path
        for path in baseline.states
        if baseline.refs[path]() is not None
    }
    return EncodeContext(
        built_paths=built_paths,
        moved={},
        tensor_ids=tensor_ids,
        first_paths=paths,
        module_names={id(m): name for name, m in reversed(after.modules)},
        device=device,
        keep=keep,
        addresses=sorted(
            {
                (whole.data_ptr(), whole.data_ptr() + nbytes)
                for _, nbytes, whole in table.storages
                if nbytes
            }
            | {
                (t.data_ptr(), t.data_ptr() + t.numel() * t.element_size())
                for t in after.local.values()
                if t.numel()
            }
        ),
    )


def _global_name(value: Any) -> str:
    for module_name, module in list(sys.modules.items()):
        if issubclass(type(module), types.ModuleType):
            for key, item in list(vars(module).items()):
                if item is value:
                    return f"{module_name}:{key}"
    return f"a module-level {type(value).__qualname__}"


def _global_change(path: tuple, old: tuple, new: tuple, value: Any) -> str:
    fields = "its items"
    a, b = old[3], new[3]
    if type(a[0]) is not str and type(b[0]) is not str:  # (type, id, items)
        before, after = dict(a[2]), dict(b[2])
        changed = [
            k for k in before.keys() | after.keys() if before.get(k) != after.get(k)
        ]
        fields = ", ".join(sorted(map(str, changed))[:10])
    return (
        f"{path_str(path)}: loading changed {_global_name(value)}, a module-level "
        f"object the model refers to ({fields}); a reader keeps its own"
    )


def _refill(old: tuple, new: tuple, path: tuple, after: Walk) -> bool:
    """Whether the same container changed in a way per-item operations do not
    repeat: a list's length, an OrderedDict's order, a defaultdict's factory,
    or a plain dict whose iteration order differs from what per-item tensor
    placement + scalar ops would produce."""
    if old[3] == new[3]:
        return False
    if issubclass(new[1], (list, OrderedDict, defaultdict)):
        return True
    if new[1] is dict:
        old_keys, new_keys = old[3], new[3]
        old_set, new_set = set(old_keys), set(new_keys)
        surviving = [k for k in old_keys if k in new_set]
        # _apply_changes installs tensor places (walk order), then local places
        # (grouped by first-seen id(tensor) in after.local), then replays ops.
        local_rank: Dict[int, int] = {}
        for t in after.local.values():
            local_rank.setdefault(id(t), len(local_rank))
        new_ordinary = [
            k
            for k in new_keys
            if k not in old_set
            and after.values.get(path + (("k", k),), ("",))[0] == "t"
        ]
        new_locals = sorted(
            (
                k
                for k in new_keys
                if k not in old_set
                and after.values.get(path + (("k", k),), ("",))[0] == "l"
            ),
            key=lambda k: local_rank[id(after.local[path + (("k", k),)])],
        )
        new_others = [
            k
            for k in new_keys
            if k not in old_set
            and after.values.get(path + (("k", k),), ("",))[0] not in ("t", "l")
        ]
        return tuple(surviving + new_ordinary + new_locals + new_others) != new_keys
    return False


def _diff(
    baseline: Baseline,
    after: Walk,
    ctx: EncodeContext,
    modules_now: set[str],
    problems: List[str],
) -> List[list]:
    """The operations that turn a model as built into ``after``: set a value
    where one changed or appeared, refill a container whose length, order or
    factory changed, delete what is gone. A tensor is never an operation:
    every place of a tensor is installed. A change of a module-level object
    is a problem.

    An operation stands for everything under its path except the items it
    keeps (the reader's own object, see EncodeContext.keep) and the
    attributes of tensors: those are compared on their own."""
    before = baseline.values
    ops: List[list] = []
    op_paths: Set[tuple] = set()
    homes: Set[tuple] = set(after.homes.values())
    apart: Set[tuple] = set(homes)  # compared on their own
    registered = {
        (name, key) for name, registry in after.registries for key, *_ in registry
    }

    def shadowed(path):
        if path in apart:
            return False
        for n in range(len(path) - 1, 1, -1):
            if path[:n] in apart:
                return False
            if path[:n] in op_paths:
                return True
        return False

    def emit(kind, path, value=None):
        try:
            op = [kind, encode_path(path, ctx)]
            if kind != "del":
                op.append(encode_value(value, path, ctx))
        except Unencodable as e:
            problems.append(
                f"{path_str(path)}: loading left {e}; a reader cannot get it"
            )
            return
        ops.append(op)
        op_paths.add(path)
        if kind != "del":
            apart.update(_keep_paths(op[2], path, set()))

    for path, new in after.values.items():
        if shadowed(path):
            continue
        old = before.get(path)
        # Transformers runs post_init on the owner but skips weight
        # initialization on meta. Replay its module marker even when loading
        # left it unchanged. The validator compares this like any other field.
        if (
            len(path) == 2
            and path[-1] == ("a", "_is_hf_initialized")
            and type(after.objects[path]) is bool
        ):
            old = None
        if (
            path[-1][0] == "a"
            and path[:-1] in homes
            and before.get(path[:-1]) != ("t",)
        ):
            old = None  # an attribute of a tensor where the model held none
        tag = new[0]
        same = (
            old is not None
            and old[0] == tag
            and tag in ("c", "o", "g", "x", "y")
            and baseline.same(path, after.objects[path])
        )
        if tag in ("t", "l"):
            continue  # Every tensor place is installed separately.
        if tag == "r" and old == new:
            # The target path can stay the same while its object changes.
            same = baseline.same(new[1], after.objects[path])
        if old == new and (same or tag not in ("c", "o", "g", "x", "y", "r")):
            continue
        if same and tag == "g":
            problems.append(_global_change(path, old, new, after.objects[path]))
        elif same and tag == "c" and _refill(old, new, path, after):
            emit("fill", path, after.objects[path])
        elif not same:
            emit("set", path, after.objects[path])
        # else: the same container or object, compared item by item

    for path in before:
        if path in after.values or path[-1][0] == "p" or shadowed(path):
            continue
        parent = path[:-1]
        if len(parent) == 1:
            name, key = parent[0], path[-1][1]
            child = f"{name}.{key}" if name else key
            same_parent = (
                name in modules_now
                and (name, key) not in registered
                and child not in modules_now
            )
        else:
            now = after.values.get(parent)
            same_parent = now is not None and (
                (now[0] in ("c", "o") and baseline.same(parent, after.objects[parent]))
                or (now[0] == "t" and parent in after.homes.values())
            )
        if same_parent:
            emit("del", path)
    return ops


def _keep_paths(encoded: Any, path: tuple, out: Set[tuple]) -> Set[tuple]:
    if type(encoded) is list and encoded:
        if encoded[0] == "keep":
            out.add(path)
        elif encoded[0] in ("tuple", "list", "ntuple"):
            for i, item in enumerate(encoded[-1]):
                _keep_paths(item, path + (("i", i),), out)
        elif encoded[0] in ("dict", "odict", "ddict"):
            for key, item in encoded[-1]:
                _keep_paths(item, path + (("k", decode_key(key)),), out)
    return out


def _moved_problems(baseline: Baseline, after: Walk, ctx: EncodeContext) -> List[str]:
    """An object the model was built with that loading moved is the reader's
    own, as built: one that loading also changed is a problem."""
    if not ctx.moved:
        return []
    roots = {new: built for built, (_, new) in ctx.moved.items()}
    lengths = sorted({len(root) for root in roots})
    inside = {}
    outside = []
    problems = []
    for path, desc in after.values.items():
        tag = desc[0]
        if tag not in ("o", "g", "c"):
            continue
        root = next((path[:n] for n in lengths if path[:n] in roots), None)
        held = after.objects[path]
        if tag == "c":
            if desc[1] in MUTABLE_CONTAINERS or is_named_tuple(desc[1]):
                if root is not None:
                    inside[id(held)] = path
                elif not baseline.same(path, held):
                    outside.append(path)
            continue
        if root is None:
            continue
        if tag == "g":
            original = roots[root] + path[len(root) :]
            if desc == baseline.values.get(original):
                continue
        else:
            state = baseline.states.get(ctx.built_paths.get(id(held)))
            if state is not None and state == object_state(held):
                continue
        problems.append(
            f"{path_str(path)}: loading moved the object built at "
            f"{path_str(roots[root])} to {path_str(root)} and changed it"
        )
    for path in outside:
        source = inside.get(id(after.objects[path]))
        if source is not None:
            problems.append(
                f"{path_str(path)}: loading put here what the moved object "
                f"holds at {path_str(source)}"
            )
    return problems
