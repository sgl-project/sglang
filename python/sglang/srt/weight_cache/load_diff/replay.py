# SPDX-License-Identifier: Apache-2.0
"""Bind tensor paths and replay the owner’s Python attribute and container changes."""

from __future__ import annotations

from collections import OrderedDict, defaultdict
from typing import Any, Callable, Dict, List, Optional, Sequence, Set

import torch
from torch import nn

from .format import (
    MUTABLE_CONTAINERS,
    DecodeContext,
    Manifest,
    SnapshotError,
    decode_path,
    decode_value,
    items_of,
    parse_dtype,
    path_str,
    resolve_path,
    vars_of,
)
from .guards import _check_ntuples, _iter_refs, _valid_ref_path, _writable

_MISSING = object()


def _apply_changes(
    modules: Dict[str, nn.Module],
    m: Manifest,
    tensors: Sequence[torch.Tensor],
    device: torch.device,
    is_global: Callable[[Any], bool],
    protected: Optional[Set[int]] = None,
) -> None:
    """The places whose holder exists already (so that the operations on a
    tensor's attributes find the tensor), the operations in the owner's walk
    order (each one's holder comes before it), then the places in what the
    operations made. A process-local tensor is the reader's own, zeroed."""
    boundaries = {decode_path(path) for path in m.boundaries}
    ctx = DecodeContext(modules, tensors, device)
    local: List[torch.Tensor] = []
    for e in m.local:
        if e.same_as is not None:
            local.append(local[e.same_as].detach())
        else:
            local.append(
                torch.zeros(
                    e.shape,
                    dtype=parse_dtype(e.dtype),
                    device=device if e.where == "model" else "cpu",
                )
            )
    placed = [(decode_path(p.path), tensors[p.tid]) for p in m.places] + [
        (decode_path(path), local[i])
        for i, e in enumerate(m.local)
        for path in e.places
    ]
    later = []
    for path, tensor in placed:
        try:  # nothing is written when the holder or the index is missing
            _place(modules, path, tensor, boundaries, is_global, protected)
        except (KeyError, IndexError, TypeError, SnapshotError):
            later.append((path, tensor))
    for op in m.ops:
        path = decode_path(op[1])
        with _at(path):
            _apply(op, path, ctx, boundaries, is_global, protected)
    for path, tensor in later:
        with _at(path):
            _place(modules, path, tensor, boundaries, is_global, protected)

    _check_tensor_bindings(modules=modules, placed=placed)


def _check_tensor_bindings(modules, placed):
    # A later set/fill can replace an earlier binding, including a scratch alias.
    for path, tensor in placed:
        with _at(path):
            if resolve_path(modules, path) is not tensor:
                raise SnapshotError(
                    "cannot install", [f"{path_str(path)}: tensor binding overwritten"]
                )


class _at:
    """Name the path when installing there fails on a missing holder."""

    def __init__(self, path: tuple):
        self.path = path

    def __enter__(self):
        return self

    def __exit__(self, kind, error, tb):
        if kind is not None and issubclass(kind, (KeyError, IndexError, TypeError)):
            raise SnapshotError(
                "cannot install",
                [f"{path_str(self.path)}: {kind.__name__}: {error}"],
            ) from error
        return False


def _exact_dict(d: Any) -> None:
    if type(d) not in (dict, OrderedDict, defaultdict):
        raise SnapshotError(
            "cannot install", [f"a {type(d).__qualname__} is not a dict"]
        )


def _dict_set(d: dict, key: Any, value: Any) -> None:
    _exact_dict(d)
    type(d).__setitem__(d, key, value)


def _dict_pop(d: dict, key: Any) -> None:
    _exact_dict(d)
    if dict.__contains__(d, key):
        type(d).__delitem__(d, key)


def _assign(modules: Dict[str, nn.Module], path: tuple, value: Any) -> None:
    holder = resolve_path(modules, path[:-1])
    kind, key = path[-1]
    if kind == "a":
        _dict_set(vars_of(holder), key, value)
    elif kind == "k":
        _dict_set(holder, key, value)
    elif kind == "i" and type(holder) is list:
        list.__setitem__(holder, key, value)
    elif kind == "i" and issubclass(type(holder), tuple):
        items = list(tuple.__iter__(holder))
        items[key] = value
        _assign(modules, path[:-1], tuple.__new__(type(holder), items))
    else:
        raise SnapshotError("cannot install", [f"{path_str(path)}: cannot write there"])


def _apply(
    op: list,
    path: tuple,
    ctx: DecodeContext,
    boundaries,
    is_global=None,
    protected=None,
) -> None:
    _writable(
        ctx.modules,
        path,
        boundaries,
        is_global,
        in_place=op[0] == "fill",
        protected=protected,
    )
    if op[0] == "del":
        holder = resolve_path(ctx.modules, path[:-1])
        kind, key = path[-1]
        if kind not in ("a", "k"):
            raise SnapshotError("cannot install", [f"{path_str(path)}: cannot delete"])
        _dict_pop(vars_of(holder) if kind == "a" else holder, key)
        return
    for ref_path in _iter_refs(op[2]):
        _valid_ref_path(ctx.modules, ref_path, boundaries, is_global, protected)
    ntuple_problems = _check_ntuples(op[2], path)
    if ntuple_problems:
        raise SnapshotError("cannot install", ntuple_problems)
    value = decode_value(op[2], path, ctx)
    if op[0] == "set":
        _assign(ctx.modules, path, value)
        return
    # fill: the same list or dict, with the owner's items (and factory)
    target = resolve_path(ctx.modules, path)
    kind = type(target)
    if kind is not type(value) or kind not in MUTABLE_CONTAINERS:
        raise SnapshotError("cannot install", [f"{path_str(path)}: not a {kind}"])
    # ``value`` may be ``target`` itself (a reference to it): read it first.
    items = items_of(value)
    factory = getattr(value, "default_factory", None)
    kind.clear(target)
    if kind is list:
        list.extend(target, [v for _, v in items])
    else:
        for k, v in items:
            kind.__setitem__(target, k, v)
    if kind is defaultdict:
        target.default_factory = factory


def _place(modules, path, tensor, boundaries, is_global=None, protected=None) -> None:
    """Point ``path`` at ``tensor`` (a place of it), unless it is there."""
    try:
        here = resolve_path(modules, path)
    except (KeyError, IndexError):  # a place that loading added
        here = _MISSING
    if here is not tensor:
        _writable(modules, path, boundaries, is_global, protected=protected)
        _assign(modules, path, tensor)
