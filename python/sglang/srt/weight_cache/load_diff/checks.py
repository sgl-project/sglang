# SPDX-License-Identifier: Apache-2.0
"""Check reader compatibility before fetch and validate the storages received at install."""

from __future__ import annotations

import itertools
from typing import Any, Callable, Dict, List, Mapping, Optional, Set

import torch
from torch import nn

from sglang.srt.weight_cache.schema import StorageMeta

from .format import (
    Manifest,
    ModuleLevel,
    SnapshotError,
    Structure,
    _named_modules,
    decode_path,
    is_data_leaf,
    is_module_level_object,
    path_str,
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
    modules = _check_structure(model, m.structure)
    paths = itertools.chain(
        (e.home for e in m.tensors),
        (place.path for place in m.places),
        (op[1] for op in m.ops),
        (path for e in m.local for path in e.places),
    )
    names = {registry.module for registry in m.registered}
    names.update(decode_path(path)[0] for path in paths)
    missing = sorted(name for name in names if name not in modules)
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
    unreachable = _unreachable(modules, m, is_global, protected)
    if unreachable:
        raise SnapshotError("cannot install", unreachable[:20])


def _unreachable(
    modules: Dict[str, nn.Module],
    m: Manifest,
    is_global: Optional[Callable[[Any], bool]] = None,
    protected: Optional[Set[int]] = None,
) -> List[str]:
    """Check every place and operation before any byte moves: reachability,
    writability (rejecting ``MODULE_FIELDS`` / surviving registrations /
    boundaries / globals), every ``["ref", path]`` & ``["module", name]``, and
    every allowlisted ``["ntuple", mod, qual, items]`` class and field count."""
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
        if any(path[:n] in made for n in range(1, len(path) + 1)):
            return True
        try:
            resolve_path(modules, path)
        except (KeyError, IndexError, TypeError):
            return False
        return True

    problems: List[str] = []

    def check_target(path: tuple, *, in_place: bool = False) -> None:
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
                    if mod_name not in modules:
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


def _check_structure(model: nn.Module, want: Structure) -> Dict[str, nn.Module]:
    modules = _named_modules(model)
    digest, count, registrations = structure_digest(modules)
    if digest != want.digest:
        raise SnapshotError(
            "this reader built another model than the owner",
            [
                f"{count} module names and {registrations} registrations here, "
                f"{want.modules} and {want.registrations} there"
            ],
        )
    return modules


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
