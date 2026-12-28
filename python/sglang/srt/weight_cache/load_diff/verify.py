# SPDX-License-Identifier: Apache-2.0
"""Re-walk the installed model and check it against the exported manifest."""

from __future__ import annotations

import time
from collections import OrderedDict, defaultdict
from typing import Any, Dict, List, Sequence

import torch
from torch import nn

from .format import (
    FACTORIES,
    DecodeContext,
    Manifest,
    SnapshotError,
    StorageTable,
    Walk,
    build_storage_table,
    decode_key,
    decode_path,
    decode_value,
    is_named_tuple,
    items_of,
    leaf_key,
    parse_dtype,
    path_str,
    resolve_path,
    storage_digests,
    vars_of,
    walk_model,
)
from .memory import _local_key, _localize


def _verify_install(
    model: nn.Module,
    m: Manifest,
    tensors: Sequence[torch.Tensor],
    device,
    built: Sequence[Any] = (),
) -> Dict[str, Any]:
    """The self-test: walk the installed model as the owner walked it, and
    require, from the tensors actually there, every place to hold the
    tensor the manifest names, as the same view (storage, byte offset,
    dtype, shape, stride) of a storage with the owner's BLAKE3 digest; every
    registration as the owner's; every value loading set to read back as
    set, and every deleted one gone. It shows that install repeated export;
    it does not validate the owner. Raises SnapshotError."""
    tic = time.perf_counter()
    boundaries = {decode_path(path) for path in m.boundaries}
    walk = walk_model(model, boundaries=boundaries, keep_objects=True)
    modules = dict(walk.modules)
    problems = list(walk.problems) + _localize(walk, device)
    table = build_storage_table(walk.tensors, device)
    problems += table.problems + _local_problems(walk, m, table, device)
    expected: Dict[tuple, int] = {}
    for registry in m.registered:
        for e in registry.entries:
            if e.tid is not None:
                expected[(registry.module, ("p", e.name))] = e.tid
    for place in m.places:
        expected[decode_path(place.path)] = place.tid
    sids: Dict[int, int] = {}  # reader's storage id -> owner's, and back
    back: Dict[int, int] = {}
    for path in walk.tensors.keys() | expected.keys():
        tid, tensor = expected.get(path), walk.tensors.get(path)
        if tid is None:
            problems.append(f"{path_str(path)}: a tensor the owner does not have here")
        elif tensor is None:
            problems.append(f"{path_str(path)}: no tensor here")
        elif tensor is not tensors[tid] or id(tensor) not in table.views:
            problems.append(f"{path_str(path)}: not the tensor installed for it")
        else:
            sid, *geometry = table.views[id(tensor)]
            want = m.tensors[tid]
            if (
                sids.setdefault(sid, want.sid) != want.sid
                or back.setdefault(want.sid, sid) != sid
                or geometry != [want.offset, want.dtype, want.shape, want.stride]
            ):
                problems.append(f"{path_str(path)}: another view than the owner's")
    for sid, (where, nbytes, _) in enumerate(table.storages):
        owner = m.storages[sids[sid]] if sid in sids else None
        if owner is not None and (owner.nbytes, owner.where) != (nbytes, where):
            problems.append(f"storage {sids[sid]}: {nbytes} bytes on {where} here")
    problems += _registration_problems(walk, m, tensors)
    for new in m.new_modules:
        held = [modules.get(name) for name in new.names]
        cls = type(held[0])
        if not (
            all(module is held[0] for module in held)
            and (cls.__module__, cls.__qualname__) == (new.module, new.qualname)
            and vars_of(held[0]).get("training") is new.training
        ):
            problems.append(f"{new.names[0]}: not the module the owner added")
    ctx = DecodeContext(modules, tensors, device, built)
    for op in m.ops:
        path = decode_path(op[1])
        try:
            value = resolve_path(modules, path)
        except (KeyError, IndexError, TypeError):
            if op[0] != "del":
                problems.append(f"{path_str(path)}: missing")
            continue
        if op[0] == "del":
            problems.append(f"{path_str(path)}: still here")
        elif not _holds(op[2], value, ctx):
            problems.append(f"{path_str(path)}: not the value the owner set")
    t_walk = time.perf_counter()
    if not problems:
        digests = storage_digests([whole for _, _, whole in table.storages])
        for sid, digest in enumerate(digests):
            owner_sid = sids.get(sid)
            if owner_sid is None or m.storages[owner_sid].digest != digest:
                problems.append(f"storage {owner_sid}: its bytes are not the owner's")
    if problems:
        raise SnapshotError(
            "the installed model is not the one the owner exported", problems
        )
    return {"check_s": t_walk - tic, "digest_s": time.perf_counter() - t_walk}


def _holds(want: Any, value: Any, ctx: DecodeContext) -> bool:
    """Whether ``value`` is what the encoding ``want`` describes: data equal
    (floats by their bits), tensors, modules and references the very same
    objects, containers of the same type item by item; ``["keep"]`` stands
    for whatever the reader holds there."""
    if type(want) is not list:
        return type(value) is type(want) and leaf_key(value) == leaf_key(want)
    tag, args = want[0], want[1:]
    if tag == "keep":
        return True
    if tag == "tensor":
        return value is ctx.tensors[args[0]]
    if tag == "module":
        return value is ctx.modules.get(args[0])
    if tag == "ref":
        try:
            return value is resolve_path(ctx.modules, decode_path(args[0]))
        except (KeyError, IndexError, TypeError):
            return False
    if tag == "built":
        return value is ctx.built[args[0]]
    if tag == "ntuple":
        cls = type(value)
        return (
            is_named_tuple(cls)
            and (cls.__module__, cls.__qualname__) == (args[0], args[1])
            and len(value) == len(args[2])
            and all(_holds(w, v, ctx) for w, v in zip(args[2], value))
        )
    if tag in ("tuple", "list"):
        kind = tuple if tag == "tuple" else list
        return (
            type(value) is kind
            and len(value) == len(args[0])
            and all(_holds(w, v, ctx) for w, v in zip(args[0], value))
        )
    if tag in ("dict", "odict", "ddict"):
        kind = {"dict": dict, "odict": OrderedDict, "ddict": defaultdict}[tag]
        if type(value) is not kind:
            return False
        items = items_of(value)
        if [k for k, _ in items] != [decode_key(k) for k, _ in args[-1]]:
            return False
        if tag == "ddict" and value.default_factory is not (
            None if args[0] is None else FACTORIES[args[0]]
        ):
            return False
        return all(_holds(w, v, ctx) for (_, w), (_, v) in zip(args[-1], items))
    decoded = decode_value(want, ("",), ctx)  # dtype, device, size, enum, set
    return type(value) is type(decoded) and value == decoded


def _local_problems(
    walk: Walk, m: Manifest, table: StorageTable, device: torch.device
) -> List[str]:
    """Every place of a process-local tensor holds the reader's own tensor of
    the owner's dtype and shape, one per entry, in no storage it was sent."""
    expected = {
        decode_path(path): i for i, e in enumerate(m.local) for path in e.places
    }
    sent = {whole.untyped_storage().data_ptr() for _, _, whole in table.storages}
    held: Dict[int, int] = {}
    entry_of_id: Dict[int, int] = {}
    storage_of: Dict[int, tuple] = {}
    problems = []
    for path in walk.local.keys() | expected.keys():
        i, tensor = expected.get(path), walk.local.get(path)
        if i is None:
            problems.append(
                f"{path_str(path)}: a process-local tensor the owner does not have here"
            )
            continue
        if tensor is None:
            problems.append(f"{path_str(path)}: no process-local tensor here")
            continue
        e = m.local[i]
        on = device if e.where == "model" else torch.device("cpu")
        if not (
            tensor.dtype == parse_dtype(e.dtype)
            and list(tensor.shape) == e.shape
            and tensor.device == on
            and held.setdefault(i, id(tensor)) == id(tensor)
            and entry_of_id.setdefault(id(tensor), i) == i
            and (tensor.numel() == 0 or tensor.untyped_storage().data_ptr() not in sent)
        ):
            problems.append(
                f"{path_str(path)}: not the reader's own process-local tensor"
            )
        else:
            storage_of[i] = _local_key(tensor)
    owners: Dict[tuple, int] = {}
    for i, key in storage_of.items():
        root = i if m.local[i].same_as is None else m.local[i].same_as
        if storage_of.get(root) != key or owners.setdefault(key, root) != root:
            problems.append(f"local[{i}]: not on the storage the owner's shares")
    return problems


def _registration_problems(
    walk: Walk, m: Manifest, tensors: Sequence[torch.Tensor]
) -> List[str]:
    """Registrations in exact iteration order per module."""
    got = {
        name: [(key, kind, id(t), persistent) for key, kind, t, persistent in registry]
        for name, registry in walk.registries
    }
    problems = []
    for registry in m.registered:
        want = [
            (
                e.name,
                e.kind,
                id(None if e.tid is None else tensors[e.tid]),
                e.persistent,
            )
            for e in registry.entries
        ]
        if got.pop(registry.module, None) != want:
            problems.append(
                f"{registry.module or '<model>'}: its registrations are not the owner's"
            )
    for name in got:
        problems.append(f"{name or '<model>'}: a module the owner does not have")
    return problems
