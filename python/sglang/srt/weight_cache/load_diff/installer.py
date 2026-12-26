# SPDX-License-Identifier: Apache-2.0
"""Reconstruct tensor views and registries, apply changes and verify the reader."""

from __future__ import annotations

import logging
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import torch
from torch import nn

from sglang.srt.weight_cache.schema import LoadSpec, SnapshotManifest

from .checks import (
    _built_objects,
    _check_storages,
    _check_structure,
    _dry_run,
    _validate_new_modules,
)
from .format import (
    Manifest,
    ModuleLevel,
    NewModule,
    Registry,
    SnapshotError,
    TensorEntry,
    decode_manifest,
    decode_path,
    is_module_level_object,
    make_view,
    path_str,
    rebuildable_module,
    resolve_path,
    step_into,
    vars_of,
)
from .guards import _protected_ids
from .replay import _apply_changes, _at, _dict_pop, _dict_set, _exact_dict
from .verify import _verify_install

logger = logging.getLogger(__package__)


def install(
    *,
    skeleton: nn.Module,
    manifest: SnapshotManifest,
    storages: dict[str, torch.Tensor],
    spec: LoadSpec,
    dry_run: bool = False,
) -> nn.Module:
    """Reader: attach ``storages`` to the meta-built ``skeleton`` and set the values
    loading changed on the owner. Never post-processes.

    A dry run (``check_install``) takes meta stand-ins for the storages, reads no
    byte and leaves the skeleton and the process as they are. It checks what
    can be known before any byte moves: the manifest decodes and is valid,
    the storages are the manifest's by name and size, the reader built the
    owner's structure, and every module the manifest writes to exists. It
    does not replay the value operations: one that cannot be applied fails
    in the real install, as do the storages' devices and the digests.

    ``storages`` must be exactly ``manifest.storages``: the same names, sizes
    and devices. A registered tensor keeps the identity of the one the reader
    built where it can (``torch.utils.swap_tensors``). The result is checked
    against the owner's export (_verify_install: views, registrations, values,
    BLAKE3 of every storage). Nothing is put back on failure: drop the
    skeleton and keep the storages mapped until the process exits, since it,
    or a cache it shares, may still refer to them."""
    m = decode_manifest(manifest.load_diff)
    if dry_run:
        _dry_run(skeleton, m, manifest.storages, storages)
        return skeleton
    device = _check_storages(m, manifest.storages, storages)
    module_level = ModuleLevel()
    built = _built_objects(skeleton, m, module_level=module_level)  # before mutation
    tensors, swapped = _install(
        skeleton, m, storages, device, built, module_level=module_level
    )
    stats = _verify_install(skeleton, m, tensors, device, built)
    stats.update(
        tensors=len(tensors), swapped=swapped, ops=len(m.ops), local=len(m.local)
    )
    logger.info("load-diff: installed %s", stats)
    return skeleton


def _install(
    model: nn.Module,
    m: Manifest,
    given: Mapping[str, torch.Tensor],
    device: torch.device,
    built: Sequence[Any] = (),
    *,
    module_level: Optional[ModuleLevel] = None,
) -> Tuple[List[torch.Tensor], int]:
    """Install ``m`` in ``model``: added modules, tensors (views of storages),
    registries, removed modules, then places and operations. Returns the
    tensors by tensor id, and how many kept the identity of the tensor the
    reader built."""
    _check_structure(model, m.structure)
    modules = dict(model.named_modules(remove_duplicate=False))
    _add_modules(modules, m.new_modules)
    if module_level is None:
        module_level = ModuleLevel()
    module_ids = {id(mod) for mod in modules.values()}

    def is_global(value: Any) -> bool:
        return is_module_level_object(value, module_level, module_ids)

    storages = [
        given[str(sid)]
        if e.nbytes
        else torch.empty(
            0, dtype=torch.uint8, device=device if e.where == "model" else "cpu"
        )
        for sid, e in enumerate(m.storages)
    ]
    tensors, swapped = _build_tensors(
        modules, m.tensors, storages, module_level, is_global
    )
    _set_registries(modules, m.registered, tensors)
    for name in m.removed_modules:
        parent, _, leaf = name.rpartition(".")
        if parent in modules:
            _dict_pop(modules[parent]._modules, leaf)
    protected = _protected_ids(modules)
    _apply_changes(modules, m, tensors, device, is_global, protected, built)
    return tensors, swapped


def _add_modules(
    modules: Dict[str, nn.Module], new_modules: Sequence[NewModule]
) -> None:
    """Two-phase safe creation & topological attachment of allowlisted added
    modules without running ``__init__``. Rejects collisions with existing
    modules, duplicate names, and missing/cyclic parents before mutation."""
    if not new_modules:
        return
    _, attach_order = _validate_new_modules(modules, new_modules)
    instances: List[nn.Module] = []
    for new in new_modules:
        with _at((new.names[0],)):
            cls = rebuildable_module(new.module, new.qualname)
            module = object.__new__(cls)
            nn.Module.__init__(module)
            vars_of(module)["training"] = new.training
            instances.append(module)
    for parent, leaf, name, idx in attach_order:
        module = instances[idx]
        with _at((name,)):
            _dict_pop(vars_of(modules[parent]), leaf)
            _dict_set(modules[parent]._modules, leaf, module)
            modules[name] = module


def _build_tensors(
    modules: Dict[str, nn.Module],
    entries: Sequence[TensorEntry],
    storages: Sequence[torch.Tensor],
    module_level: ModuleLevel,
    is_global: Callable[[Any], bool],
) -> Tuple[List[torch.Tensor], int]:
    tensors: List[torch.Tensor] = []
    used: Set[int] = set()
    swapped, not_swapped = 0, []
    for e in entries:
        view = make_view(
            storages[e.sid].untyped_storage(), e.offset, e.dtype, e.shape, e.stride
        )
        home = decode_path(e.home)
        try:
            built = resolve_path(modules, home)
        except (KeyError, IndexError, TypeError):
            built = None
        if not issubclass(type(built), torch.Tensor) or id(built) in used:
            built = None
        if built is not None and (
            (built in module_level and not (len(home) == 2 and home[1][0] == "p"))
            or _global_holder(modules, home, is_global)
        ):
            built = None
        tensor = _new_tensor(view, e.cls, e.requires_grad, built)
        if built is not None:
            used.add(id(built))
            if type(built) is type(tensor) and _swap(built, tensor):
                tensor = built
                swapped += 1
            else:
                vars_of(tensor).update(vars_of(built))
                not_swapped.append(path_str(home))
        tensors.append(tensor)
    if not_swapped:
        # Whatever still refers to the tensor built there keeps a meta
        # tensor; it fails when used, not silently.
        logger.warning(
            "load-diff: %d tensor(s) replaced instead of swapped, e.g. %s",
            len(not_swapped),
            ", ".join(not_swapped[:5]),
        )
    return tensors, swapped


def _global_holder(
    modules: Dict[str, nn.Module], path: tuple, is_global: Callable[[Any], bool]
) -> bool:
    """Whether an object that holds what is at ``path`` (below its module) is a
    module-level one; False when the path does not exist yet."""
    holder = modules.get(path[0])
    try:
        for kind, key in path[1:-1]:
            holder = step_into(holder, kind, key)
            if is_global(holder):
                return True
    except (KeyError, IndexError, TypeError, AttributeError):
        pass
    return False


def _new_tensor(view: torch.Tensor, cls: str, requires_grad: bool, built: Any):
    if cls == "tensor":
        return view.requires_grad_(requires_grad) if requires_grad else view
    if cls == "parameter":
        return nn.Parameter(view, requires_grad=requires_grad)
    if (
        built is not None
        and f"{type(built).__module__}.{type(built).__qualname__}" == cls
    ):
        return torch.Tensor._make_subclass(type(built), view, requires_grad)
    raise SnapshotError(
        "cannot install",
        [f"a {cls} tensor, and this reader built no such tensor there"],
    )


def _swap(built: torch.Tensor, new: torch.Tensor) -> bool:
    """Give ``built`` the data of ``new`` and keep its own attributes."""
    saved = dict(vars_of(built))
    try:
        torch.utils.swap_tensors(built, new)
    except Exception:  # e.g. another tensor still refers to it
        return False
    vars_of(built).clear()
    vars_of(built).update(saved)
    return True


def _set_registries(
    modules: Dict[str, nn.Module],
    registered: Sequence[Registry],
    tensors: Sequence[torch.Tensor],
) -> None:
    """Every module's parameters and buffers as the owner's after loading,
    preserving the owner's exact registration iteration order."""
    for registry in registered:
        module = modules[registry.module]
        resolved = []
        for e in registry.entries:
            tensor = None if e.tid is None else tensors[e.tid]
            if e.kind == "p" and tensor is not None:
                if not isinstance(tensor, nn.Parameter):
                    raise SnapshotError(
                        "cannot install",
                        [f"{registry.module}.{e.name}: not a parameter"],
                    )
            resolved.append((e, tensor))
        # Clear in place before reinserting so _parameters and _buffers keep
        # the owner's exact insertion order while preserving dict identity.
        _exact_dict(module._parameters)
        _exact_dict(module._buffers)
        type(module._parameters).clear(module._parameters)
        type(module._buffers).clear(module._buffers)
        module._non_persistent_buffers_set.clear()
        for e, tensor in resolved:
            store = module._parameters if e.kind == "p" else module._buffers
            _dict_pop(vars_of(module), e.name)
            _dict_set(store, e.name, tensor)
            if e.kind == "b" and not e.persistent:
                module._non_persistent_buffers_set.add(e.name)
