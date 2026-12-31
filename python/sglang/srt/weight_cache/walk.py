# SPDX-License-Identifier: Apache-2.0
"""Shared traversal of a live weight-cache model.

A visitor decides which edges are visible, how paths are represented and
when a reference ends descent. Each traversal owns its identity and class
caches. Handlers always recurse through visit, including model extensions.
"""

from __future__ import annotations

import sys
from _thread import LockType
from collections import OrderedDict
from dataclasses import is_dataclass
from enum import Enum
from functools import cache, partial
from types import FunctionType, MethodType, SimpleNamespace

import msgspec
import torch
from torch import nn


class WalkError(RuntimeError):
    """An object violates a handler's traversal contract."""


# A class's MRO and namespace, read through ``type`` itself: a metaclass of
# the model's cannot run code on these reads.
_TYPE_MRO = type.__dict__["__mro__"]
_TYPE_DICT = type.__dict__["__dict__"]


class ModelWalker:
    """Dispatch each node to its exact handler after the visitor applies its policy.

    enter() can select a fallback or return None for a leaf or reference.
    Export revisits containers along every path, stopping only at cycles.
    Validation assigns reference ordinals before dispatch, including cycles.
    """

    def __init__(self, visitor):
        self.active = set() if visitor.revisit_containers else None
        self.visitor = visitor
        self.handlers = visitor.handlers
        self.local_by_class: dict[type, frozenset[str]] = {}

    def visit(self, obj, path, depth=0, scratch=False):
        exact = self.handlers.get(type(obj))
        handler = self.visitor.enter(obj, path, depth, exact, scratch)
        if handler is None:
            return
        if self.active is None or handler not in _CONTAINER_HANDLERS:
            handler(self, obj, path, depth)
            return
        key = id(obj)
        if key in self.active:
            self.visitor.cycle(obj, path)
            return
        self.active.add(key)
        try:
            handler(self, obj, path, depth)
        finally:
            self.active.remove(key)

    def local_fields(self, cls, path):
        if cls in self.local_by_class:
            return self.local_by_class[cls]
        names = set()
        for base in _TYPE_MRO.__get__(cls):
            namespace = _TYPE_DICT.__get__(base)
            if self.visitor.strict_fields and namespace.get("__slots__"):
                raise WalkError(f"{path}: unsupported slots")
            declared = namespace.get("_process_local_fields", ())
            if type(declared) not in (tuple, set, frozenset):
                if self.visitor.strict_fields:
                    raise WalkError(f"Invalid process-local declaration on {cls}")
                continue
            for name in declared:
                if type(name) is str:
                    names.add(name)
                elif self.visitor.strict_fields:
                    raise WalkError(f"Invalid process-local declaration on {cls}")
        self.local_by_class[cls] = frozenset(names)
        return self.local_by_class[cls]

    def fields(self, obj, path, depth, *, fields=None):
        local = self.local_fields(type(obj), path)
        for child, name, value in self.visitor.fields(obj, path, fields):
            self.visit(value, child, depth + 1, name in local and value is not None)

    def tensor(self, obj, path, depth):
        if self.visitor.tensor(obj, path):
            self.fields(obj, path, depth)

    def sequence(self, obj, path, depth):
        items = self.visitor.begin_sequence(obj, path)
        for i, value in enumerate(items):
            self.visit(value, self.visitor.item_path(path, i), depth + 1)

    def mapping(self, obj, path, depth):
        items = (
            OrderedDict.items(obj)
            if issubclass(type(obj), OrderedDict)
            else dict.items(obj)
        )
        items = self.visitor.begin_mapping(obj, path, items)
        for i, (key, value) in enumerate(items):
            child = self.visitor.mapping_path(self, path, i, key, depth)
            self.visit(value, child, depth + 1)


_CONTAINER_HANDLERS = (ModelWalker.sequence, ModelWalker.mapping)
ATOM_TYPES = (type(None), bool, int, float, str, bytes)
ATOM = object()

COMMON_HANDLERS = {
    **dict.fromkeys(ATOM_TYPES, ATOM),
    torch.Tensor: ModelWalker.tensor,
    nn.Parameter: ModelWalker.tensor,
    list: ModelWalker.sequence,
    tuple: ModelWalker.sequence,
    dict: ModelWalker.mapping,
    OrderedDict: ModelWalker.mapping,
}


# Logical state handlers. Export can only follow edges it can replay.
def state_fallback(visitor, obj, path):
    cls = type(obj)
    if (
        issubclass(cls, tuple)
        and hasattr(cls, "_fields")
        and not hasattr(obj, "__dict__")
    ):
        return ModelWalker.sequence
    if _state_value(visitor, obj, path):
        return None
    from transformers import PretrainedConfig

    if isinstance(obj, PretrainedConfig):
        family, handler = PretrainedConfig, _hf_config
    elif isinstance(obj, msgspec.Struct):
        family, handler = msgspec.Struct, _struct
    elif isinstance(obj, nn.Module):
        family, handler = nn.Module, ModelWalker.fields
    elif not isinstance(obj, type) and is_dataclass(obj):
        return ModelWalker.fields
    else:
        raise WalkError(f"{path}: unsupported {cls.__qualname__}")
    # Proxies of different kinds can share the same concrete type.
    if issubclass(cls, family):
        visitor.handlers[cls] = handler
    return handler


def _state_value(visitor, obj, path) -> bool:
    """Compare immutable values by content. Interning can differ by process."""
    cls = type(obj)
    if obj is _UNINITIALIZED:
        visitor.emit("uninitialized")
    elif cls in (torch.dtype, torch.device, torch.layout):
        visitor.emit(cls.__name__, str(obj))
    elif isinstance(obj, Enum):
        visitor.emit("enum", cls.__module__, cls.__qualname__, obj.name)
    elif cls is range:
        visitor.emit("range", obj.start, obj.stop, obj.step)
    elif obj is torch.nn.functional.gelu:
        # Transformers' GELUTanh binds "approximate" via functools.partial.
        visitor.emit("builtin", "torch.nn.functional.gelu")
    elif cls is type and issubclass(obj, nn.Module):
        # Packed weight loaders can close over their defining module class.
        module = sys.modules.get(obj.__module__)
        if module is None or vars(module).get(obj.__name__) is not obj:
            raise WalkError(f"{path}: unsupported dynamic class")
        visitor.emit("module_class", obj.__module__, obj.__qualname__)
    else:
        return False
    return True


def _set(walk, obj, path, depth):
    # Only accept members we can order without process-specific identities.
    if all(type(v) is str for v in obj) or all(type(v) is int for v in obj):
        walk.visitor.emit("set", sorted(obj))
    elif all(isinstance(v, Enum) for v in obj):
        walk.visitor.emit(
            "enum_set",
            sorted((type(v).__module__, type(v).__qualname__, v.name) for v in obj),
        )
    else:
        raise WalkError(f"{path}: unsupported set members")


def _struct(walk, obj, path, depth):
    names = type(obj).__struct_fields__
    walk.visitor.emit("fields", len(names))
    for name in names:
        walk.visitor.emit("field", name)
        walk.visit(getattr(obj, name), f"{path}.{name}", depth + 1)
    if getattr(obj, "__dict__", None):
        raise WalkError(f"{path}: unexpected struct attributes")


def _partial(walk, obj, path, depth):
    for key in ("func", "args", "keywords", "__dict__"):
        walk.visit(getattr(obj, key), f"{path}.{key}", depth + 1)


def _method(walk, obj, path, depth):
    # A weight loader must be a real method of this receiver's class.
    fn, receiver = obj.__func__, obj.__self__
    if fn.__closure__ or not any(
        vars(base).get(fn.__name__) is fn for base in type(receiver).__mro__
    ):
        raise WalkError(f"{path}: unsupported dynamic method")
    walk.visitor.emit("method", fn.__module__, fn.__qualname__)
    walk.visit(receiver, f"{path}.__self__", depth + 1)


def _function(walk, fn, path, depth):
    # Resolve code by identity in the trusted common build. Preserve
    # defaults, bound configuration and closure references, never call it.
    if not fn.__module__ or (
        ("<locals>" in fn.__qualname__ or fn.__name__ == "<lambda>")
        and not fn.__module__.startswith("sglang.srt.")
    ):
        raise WalkError(f"{path}: unsupported dynamic function")
    walk.visitor.emit(
        "function", fn.__module__, fn.__qualname__, fn.__code__.co_firstlineno
    )
    for key in ("__defaults__", "__kwdefaults__", "__dict__"):
        walk.visit(getattr(fn, key), f"{path}.{key}", depth + 1)
    for name, cell in zip(fn.__code__.co_freevars, fn.__closure__ or (), strict=True):
        walk.visit(cell.cell_contents, f"{path}.{name}", depth + 1)


def _group(walk, obj, path, depth):
    # Communicators are rebuilt locally. Ignore the local instance counter.
    walk.visitor.emit(
        "group",
        obj.unique_name.rsplit(":", 1)[0],
        obj.ranks,
        obj.rank,
        obj.rank_in_group,
        obj.world_size,
        obj.device.type,
    )


def _process_group(walk, obj, path, depth):
    # Group handles and creation counters are local. These queries use only
    # local metadata, so validation never needs peers to enter a collective.
    walk.visitor.emit(
        "process_group",
        obj.group_desc,
        torch.distributed.get_backend(obj),
        torch.distributed.get_process_group_ranks(obj),
        obj.rank(),
        obj.size(),
    )


def _stream(walk, obj, path, depth):
    if obj.device.index != torch.cuda.current_device():
        raise WalkError(f"{path}: nonlocal stream")
    walk.visitor.emit("stream", obj.priority, obj == torch.cuda.default_stream())


def _lock(walk, obj, path, depth):
    if obj.locked():
        raise WalkError(f"{path}: lock held during snapshot")


_UNINITIALIZED = object()


def _gatherer(walk, obj, path, depth):
    # Scheduling determines the capacity of the reader's lazy buffer.
    fields = vars(obj).copy()
    fields.pop("_max_tokens")
    if obj._state is obj._UNINIT:
        fields["_state"] = _UNINITIALIZED
    walk.fields(obj, path, depth, fields=fields)


def _hf_config(walk, obj, path, depth):
    # LoadSpec sorts JSON keys recursively. Walk the live values in that
    # order so we still check their types and references.
    fields = dict(sorted(vars(obj).items()))
    fields.pop("_name_or_path", None)
    fields.pop("name_or_path", None)
    if obj is walk.visitor.root_config:
        fields.pop("context_len", None)
    previous = walk.visitor.in_hf_config
    walk.visitor.in_hf_config = True
    try:
        walk.fields(obj, path, depth, fields=fields)
    finally:
        walk.visitor.in_hf_config = previous


_STATE_HANDLERS = {
    **COMMON_HANDLERS,
    torch.Size: ModelWalker.sequence,
    SimpleNamespace: ModelWalker.fields,
    set: _set,
    frozenset: _set,
    partial: _partial,
    MethodType: _method,
    FunctionType: _function,
    torch.cuda.Stream: _stream,
    torch.distributed.ProcessGroup: _process_group,
    LockType: _lock,
}


def state_handlers(model_class):
    factory = _MODEL_HANDLERS.get(model_class)
    return _STATE_HANDLERS.copy() if factory is None else _STATE_HANDLERS | factory()


@cache
def _qwen3_handlers():
    # Keep the Qwen3 runtime out of generic export and validation.
    from sglang.srt.distributed.device_communicators.triton_symm_mem_ag import (
        MultimemAllGatherer,
    )
    from sglang.srt.distributed.parallel_state import GroupCoordinator
    from sglang.srt.layers.amx_utils import PackWeightMethod
    from sglang.srt.layers.dual_gemm import DualGemm
    from sglang.srt.layers.layer_boundary.construction import StagePlan
    from sglang.srt.layers.layer_boundary.residual.add_norm import PlainAdd
    from sglang.srt.layers.layer_boundary.stage import StageBoundary
    from sglang.srt.layers.logprob_processor import InputLogprobProcessor
    from sglang.srt.layers.quantization.fp8_activation import DenseSiluAndMulQuant
    from sglang.srt.layers.quantization.unquant import (
        UnquantizedEmbeddingMethod,
        UnquantizedLinearMethod,
    )

    return {
        GroupCoordinator: _group,
        MultimemAllGatherer: _gatherer,
        PackWeightMethod: ModelWalker.fields,
        DualGemm: ModelWalker.fields,
        StagePlan: ModelWalker.fields,
        PlainAdd: ModelWalker.fields,
        StageBoundary: ModelWalker.fields,
        InputLogprobProcessor: ModelWalker.fields,
        DenseSiluAndMulQuant: ModelWalker.fields,
        UnquantizedEmbeddingMethod: ModelWalker.fields,
        UnquantizedLinearMethod: ModelWalker.fields,
    }


@cache
def _qwen3_moe_handlers():
    from sglang.srt.layers.moe.moe_runner.runner import MoeRunner
    from sglang.srt.layers.moe.moe_runner.triton import TritonRunnerCore
    from sglang.srt.layers.moe.token_dispatcher.standard import StandardDispatcher
    from sglang.srt.utils.common import LazyValue

    # Walk the lazy expert descriptor's fields without materializing its
    # weight views. The reader's closure must still refer to its own model.
    return _qwen3_handlers() | {
        MoeRunner: ModelWalker.fields,
        TritonRunnerCore: ModelWalker.fields,
        StandardDispatcher: ModelWalker.fields,
        LazyValue: ModelWalker.fields,
    }


# Keyed by LoadSpec.model_class. Unregistered models get common handlers only.
_MODEL_HANDLERS = {
    "sglang.srt.models.qwen3.Qwen3ForCausalLM": _qwen3_handlers,
    "sglang.srt.models.qwen3_moe.Qwen3MoeForCausalLM": _qwen3_moe_handlers,
}
