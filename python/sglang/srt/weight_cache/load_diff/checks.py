# SPDX-License-Identifier: Apache-2.0
"""Check reader compatibility before fetch and validate the storages received at install."""

from __future__ import annotations

import itertools
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import torch
from torch import nn

from sglang.srt.weight_cache.schema import StorageMeta

from .format import (
    MODULE_FIELDS,
    Manifest,
    ModuleLevel,
    NewModule,
    SnapshotError,
    Structure,
    _has_dict,
    decode_path,
    is_data_leaf,
    is_module_level_object,
    path_str,
    rebuildable_module,
    resolve_path,
    structure_digest,
)
from .guards import (
    _check_ntuples,
    _iter_modules,
    _iter_refs,
    _protected_ids,
    _valid_ref_path,
    _writable,
)
from .replay import _at


def _dry_run(
    model: nn.Module,
    m: Manifest,
    metas: Mapping[str, StorageMeta],
    given: Mapping[str, torch.Tensor],
) -> None:
    """What install can check without a byte and without changing ``model``
    (see install). Raises SnapshotError."""
    expected = {str(sid): e for sid, e in enumerate(m.storages) if e.nbytes}
    problems = []
    if set(given) != set(expected) or set(metas) != set(expected):
        problems.append(
            f"{len(given)} storages given and {len(metas)} listed for {len(expected)}"
        )
    for name, entry in expected.items():
        storage, meta = given.get(name), metas.get(name)
        if not (
            isinstance(storage, torch.Tensor)
            and storage.dtype == torch.uint8
            and storage.numel() == entry.nbytes
            and isinstance(meta, StorageMeta)
            and meta.nbytes == entry.nbytes
        ):
            problems.append(f"storage {name}: not {entry.nbytes} bytes")
    if problems:
        raise SnapshotError("the storages are not the manifest's", problems)
    _check_structure(model, m.structure)
    modules = dict(model.named_modules(remove_duplicate=False))
    paths = itertools.chain(
        (e.home for e in m.tensors),
        (place.path for place in m.places),
        (op[1] for op in m.ops),
        (path for e in m.local for path in e.places),
    )
    names = {registry.module for registry in m.registered}
    names.update(decode_path(path)[0] for path in paths)
    added_names, _ = _validate_new_modules(modules, m.new_modules)
    missing = sorted(
        name for name in names if name not in modules and name not in added_names
    )
    if missing:
        raise SnapshotError(
            "cannot install",
            [f"{name or '<model>'}: no such module here" for name in missing[:20]],
        )
    module_ids = {id(mod) for mod in modules.values()}
    module_level: Optional[ModuleLevel] = None

    def is_global(value: Any) -> bool:
        nonlocal module_level
        kind = type(value)
        # Fast short-circuit matching is_module_level_object exemptions (atoms,
        # tuples, frozensets, non-set data leaves, tensors, model modules) so
        # check_install skips scanning sys.modules unless needed.
        if (
            issubclass(
                kind, (type(None), bool, int, float, str, bytes, tuple, frozenset)
            )
            or (kind is not set and is_data_leaf(value))
            or issubclass(kind, torch.Tensor)
            or id(value) in module_ids
        ):
            return False
        if module_level is None:
            module_level = ModuleLevel()
        return is_module_level_object(value, module_level, module_ids)

    protected = _protected_ids(modules)
    _built_objects(model, m, is_global, protected)
    unreachable = _unreachable(modules, m, is_global, protected, added_names)
    if unreachable:
        raise SnapshotError("cannot install", unreachable[:20])


def _validate_new_modules(
    modules: Dict[str, nn.Module], new_modules: Sequence[NewModule]
) -> Tuple[Set[str], List[Tuple[str, str, str, int]]]:
    """Validate every ``NewModule`` before mutation: allowlisted class, no
    collision with existing skeleton modules or duplicate names, and acyclic
    parent-before-child attachment order across all aliases and module
    identities. Returns ``(added_names, attach_order)``."""
    added_names: Set[str] = set()
    pending: List[Tuple[str, str, str, int]] = []
    problems: List[str] = []
    for idx, new in enumerate(new_modules):
        try:
            rebuildable_module(new.module, new.qualname)
        except KeyError as e:
            problems.append(f"{new.names[0]}: KeyError: {e}")
            continue
        for name in new.names:
            if name in modules:
                problems.append(f"{name}: added module collides with existing module")
            elif name in added_names:
                problems.append(f"{name}: duplicate added module name")
            else:
                added_names.add(name)
                parent, _, leaf = name.rpartition(".")
                pending.append((parent, leaf, name, idx))
    if problems:
        raise SnapshotError("cannot install", problems[:20])
    known = set(modules)
    order: List[Tuple[str, str, str, int]] = []
    while pending:
        ready = [item for item in pending if item[0] in known]
        if not ready:
            stuck = [item[2] for item in pending[:20]]
            raise SnapshotError(
                "cannot install",
                [
                    f"{name}: missing parent or cyclic module hierarchy"
                    for name in stuck
                ],
            )
        for item in ready:
            order.append(item)
            known.add(item[2])
        ready_names = {item[2] for item in ready}
        pending = [item for item in pending if item[2] not in ready_names]
    # Also reject cycles across distinct added module identities.
    name_to_idx = {name: idx for _, _, name, idx in order}
    edges: Dict[int, Set[int]] = {}
    for parent, _, _, child_idx in order:
        parent_idx = name_to_idx.get(parent)
        if parent_idx is not None:
            edges.setdefault(parent_idx, set()).add(child_idx)
    state: Dict[int, int] = {}

    def _has_cycle(node: int) -> bool:
        state[node] = 1
        for nxt in edges.get(node, ()):
            if state.get(nxt) == 1 or (state.get(nxt, 0) == 0 and _has_cycle(nxt)):
                return True
        state[node] = 2
        return False

    for idx in range(len(new_modules)):
        if state.get(idx, 0) == 0 and _has_cycle(idx):
            raise SnapshotError(
                "cannot install",
                [f"{new_modules[idx].names[0]}: cyclic added module graph"],
            )
    return added_names, order


def _built_objects(
    model: nn.Module,
    m: Manifest,
    is_global: Optional[Callable[[Any], bool]] = None,
    protected: Optional[Set[int]] = None,
    *,
    module_level: Optional[ModuleLevel] = None,
) -> List[Any]:
    """The construction-time objects ``model`` holds at ``m.built`` paths: what
    ``["built", n]`` values stand for. Resolved before anything is mutated,
    rejecting protected/global paths, ``None``, and non-dict objects."""
    if not m.built:
        return []
    modules = dict(model.named_modules(remove_duplicate=False))
    boundaries = {decode_path(path) for path in m.boundaries}
    if is_global is None or protected is None:
        ml = ModuleLevel() if module_level is None else module_level
        module_ids = {id(mod) for mod in modules.values()}

        def _is_global(value: Any) -> bool:
            return is_module_level_object(value, ml, module_ids)

        is_global = _is_global
        protected = _protected_ids(modules)
    out = []
    for encoded in m.built:
        path = decode_path(encoded)
        _valid_ref_path(modules, path, boundaries, is_global, protected)
        with _at(path):
            obj = resolve_path(modules, path)
        if (
            obj is None
            or issubclass(type(obj), (torch.Tensor, nn.Module))
            or not _has_dict(obj)
        ):
            raise SnapshotError(
                "cannot install",
                [f"{path_str(path)}: not a construction-time object"],
            )
        out.append(obj)
    return out


def _unreachable(
    modules: Dict[str, nn.Module],
    m: Manifest,
    is_global: Optional[Callable[[Any], bool]] = None,
    protected: Optional[Set[int]] = None,
    added_names: Optional[Set[str]] = None,
) -> List[str]:
    """Check every place and operation before any byte moves: reachability,
    writability (rejecting ``MODULE_FIELDS`` / surviving registrations /
    boundaries / globals), every ``["ref", path]`` & ``["module", name]``, and
    every allowlisted ``["ntuple", mod, qual, items]`` class and field count."""
    added = added_names or set()
    boundaries = {decode_path(path) for path in m.boundaries}
    kept_regs = {
        (registry.module, entry.name)
        for registry in m.registered
        for entry in registry.entries
    }
    removed_mods = set(m.removed_modules)
    made = {
        (registry.module, ("p", entry.name))
        for registry in m.registered
        for entry in registry.entries
    }

    def has(path: tuple) -> bool:
        if len(path) == 1 and path[0] in added:
            return True
        if any(path[:n] in made for n in range(1, len(path) + 1)):
            return True
        if path[0] in added:
            return False
        try:
            resolve_path(modules, path)
        except (KeyError, IndexError, TypeError):
            return False
        return True

    problems: List[str] = []

    def check_target(path: tuple, *, in_place: bool = False) -> None:
        if path[0] in added:
            steps = path[1:]
            last = len(path) + 1 if in_place else len(path)
            if (
                not steps
                or steps[-1][0] == "p"
                or any(kind == "p" for kind, _ in steps[1:])
                or any(path[:n] in boundaries for n in range(2, last))
                or (steps[0][0] == "a" and steps[0][1] in MODULE_FIELDS)
            ):
                problems.append(f"{path_str(path)}: not a place to write")
            return
        try:
            _writable(
                modules,
                path,
                boundaries,
                is_global,
                in_place=in_place,
                protected=protected,
                dry_run=True,
                kept_regs=kept_regs,
                removed_mods=removed_mods,
            )
        except SnapshotError as e:
            problems.extend(e.problems)

    places = [decode_path(place.path) for place in m.places]
    places += [decode_path(path) for e in m.local for path in e.places]
    later = []
    for path in places:
        if has(path[:-1]):
            check_target(path)
            made.add(path)
        else:
            later.append(path)
    for op in m.ops:
        path = decode_path(op[1])
        check_target(path, in_place=op[0] == "fill")
        if not has(path if op[0] == "fill" else path[:-1]):
            problems.append(f"{path_str(path)}: nothing here to {op[0]}")
        else:
            if op[0] != "del":
                made.add(path)
                for mod_name in _iter_modules(op[2]):
                    if mod_name not in modules and mod_name not in added:
                        problems.append(
                            f"{path_str(path)}: unknown module {mod_name!r}"
                        )
                for ref_path in _iter_refs(op[2]):
                    try:
                        _valid_ref_path(
                            modules, ref_path, boundaries, is_global, protected
                        )
                    except SnapshotError as e:
                        problems.extend(e.problems)
                    if not has(ref_path):
                        problems.append(
                            f"{path_str(path)}: ref target {path_str(ref_path)} does not exist"
                        )
                problems.extend(_check_ntuples(op[2], path))
    for path in later:
        if has(path[:-1]):
            check_target(path)
            made.add(path)
        else:
            problems.append(f"{path_str(path)}: no holder here for a tensor")
    return problems


def _check_structure(model: nn.Module, want: Structure) -> None:
    digest, modules, registrations = structure_digest(model)
    if digest != want.digest:
        raise SnapshotError(
            "this reader built another model than the owner",
            [
                f"{modules} module names and {registrations} registrations here, "
                f"{want.modules} and {want.registrations} there"
            ],
        )


def _check_storages(
    m: Manifest, metas: Mapping[str, StorageMeta], given: Mapping[str, torch.Tensor]
) -> torch.device:
    """``given`` and the SnapshotManifest's ``metas`` must both be exactly the
    storages with bytes: each a whole uint8 storage of its size, on the CPU
    or, for the model's ones, all on one device. Returns that device."""
    expected = {str(sid): e for sid, e in enumerate(m.storages) if e.nbytes}
    problems = []
    if set(given) != set(expected) or set(metas) != set(expected):
        problems.append(
            f"{len(given)} storages given and {len(metas)} listed for {len(expected)}"
        )
    device = None
    for name, entry in expected.items():
        storage, meta = given.get(name), metas.get(name)
        if storage is None or meta is None:
            problems.append(f"storage {name}: missing")
            continue
        if entry.where == "model" and device is None:
            device = storage.device
        on = device if entry.where == "model" else torch.device("cpu")
        if not (
            type(storage) is torch.Tensor
            and storage.dtype == torch.uint8
            and storage.device == on
            and storage.dim() == 1
            and storage.is_contiguous()
            and storage.numel() == entry.nbytes
            and storage.storage_offset() == 0
            and storage.untyped_storage().nbytes() == entry.nbytes
            and isinstance(meta, StorageMeta)
            and meta.nbytes == entry.nbytes
            and meta.device == storage.device.type
        ):
            problems.append(f"storage {name}: not {entry.nbytes} bytes on {on}")
    if problems:
        raise SnapshotError("the storages are not the manifest's", problems)
    if device is None:  # the model has no bytes off the CPU
        device = (
            torch.device("cuda", torch.cuda.current_device())
            if torch.cuda.is_available()
            else torch.device("cpu")
        )
    return device
