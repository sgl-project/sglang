# SPDX-License-Identifier: Apache-2.0
"""Compare a rank's final state with its raw load, independently of replay.

The owner observes the model before export. The reader derives the same records
from live objects after install. Neither side consumes exporter IDs, paths or
change lists. The enclosing manifest binds this attestation to a rank and spec.

This first version admits trusted, same-code models with ordinary instance
fields. Unsupported state refuses the snapshot. Call at a quiescent point,
after post-processing/installation and before inference or runtime binding.
"""

from __future__ import annotations

import sys
from _thread import LockType
from collections import OrderedDict, defaultdict
from dataclasses import is_dataclass
from enum import Enum
from functools import cache, partial
from types import FunctionType, MethodType, SimpleNamespace
from typing import NamedTuple

import blake3
import msgspec
import torch
from torch import nn
from transformers import PretrainedConfig

from sglang.srt.weight_cache.schema import LoadSpec

_HEADER = b"SGV\x05"
_PARTS = ("Python state", "tensor layout", "storage bytes")
_SIZE = 32
_BATCH_BYTES = 64 << 10
_EMPTY_ORDERED_DICT = msgspec.msgpack.encode(
    ("object", OrderedDict.__module__, OrderedDict.__qualname__)
) + msgspec.msgpack.encode(("mapping", 0))
_StorageRange = tuple[torch.device, int, int]


class ValidationError(RuntimeError):
    """The final state differs or is outside the supported contract."""


def check_format(*, attestation: bytes) -> None:
    """Reject unsupported or truncated attestations before fetching weights."""
    if (
        type(attestation) is not bytes
        or len(attestation) != len(_HEADER) + _SIZE * len(_PARTS)
        or not attestation.startswith(_HEADER)
    ):
        raise ValidationError("Invalid snapshot attestation format or length")


class Observation(msgspec.Struct, frozen=True):
    digests: tuple[bytes, bytes, bytes]
    # Process-local addresses never enter the wire format.
    ranges: frozenset[_StorageRange]

    @property
    def attestation(self) -> bytes:
        return _HEADER + b"".join(self.digests)

    def check_storages(self, storages: dict[str, torch.Tensor]) -> None:
        # Publication and write-back may only send distinct, hashed allocations.
        # The model can also own additional ranges such as the expert map.
        remaining = set(self.ranges)
        for name, data in storages.items():
            if not data.numel():
                continue
            key = (data.device, data.data_ptr(), data.nbytes)
            if key not in remaining:
                raise ValidationError(
                    f"Storage {name} is not a distinct live weight allocation"
                )
            remaining.remove(key)


def attest(*, model: nn.Module, spec: LoadSpec) -> bytes:
    """Return the raw reference without retaining process-local addresses."""
    return observe(model=model, spec=spec).attestation


def validate(
    *,
    model: nn.Module,
    storages: dict[str, torch.Tensor],
    attestation: bytes,
    spec: LoadSpec,
) -> None:
    """Reader: compare final state and require coverage of every fetched range."""
    check_format(attestation=attestation)
    expected = memoryview(attestation)[len(_HEADER) :]
    actual = observe(model=model, spec=spec, reader=True)
    actual.check_storages(storages)
    differences = [
        name
        for i, name in enumerate(_PARTS)
        if actual.digests[i] != expected[i * _SIZE : (i + 1) * _SIZE]
    ]
    if differences:
        raise ValidationError("Snapshot mismatch in " + ", ".join(differences))


def _expert_map():
    from sglang.srt.eplb.expert_location import get_global_expert_location_metadata

    return get_global_expert_location_metadata()


def observe(*, model: nn.Module, spec: LoadSpec, reader: bool = False) -> Observation:
    """Freeze the live model before export or after replay, independently of the plan."""
    try:
        walk = _Walk(model, spec.model_class)
        walk.visit(spec.role, "role")
        walk.visit(model, "model")
        if spec.role == "target":
            walk.visit(_expert_map(), "expert_map")
        layout, contents, ranges = _tensor_digests(walk.tensors, reader=reader)
        return Observation(digests=(walk.digest(), layout, contents), ranges=ranges)
    except ValidationError:
        raise
    except Exception as exc:
        raise ValidationError(f"Cannot fingerprint snapshot: {exc}") from exc


def _local_fields(cls, path):
    names = set()
    for base in cls.__mro__:
        namespace = vars(base)
        if namespace.get("__slots__"):
            raise ValidationError(f"{path}: unsupported slots")
        fields = namespace.get("_process_local_fields", ())
        if type(fields) not in (tuple, set, frozenset) or any(
            type(key) is not str for key in fields
        ):
            raise ValidationError(f"Invalid process-local declaration on {cls}")
        names.update(fields)
    return names


class _TensorView(NamedTuple):
    """One distinct tensor, indexed by its first visit in the model graph."""

    index: int
    path: str
    tensor: torch.Tensor
    scratch: bool


class _Walk:
    """Fingerprint the live object graph in first-visit order.

    Immutable values compare by content. All other objects go through the
    same reference checks before dispatch. Handlers recurse through visit
    so aliases and cycles work across different types.
    """

    def __init__(self, model, model_class):
        factory = _MODEL_HANDLERS.get(model_class)
        self.handlers = (
            self._HANDLERS if factory is None else self._HANDLERS | factory()
        )
        self.in_hf_config = False
        self.state = blake3.blake3()
        self.encoder = msgspec.msgpack.Encoder()
        self.pending = bytearray()
        self.local_by_class = {}
        self.seen = {}
        self.tensors: list[_TensorView] = []
        self.local = set()
        self.root_config = vars(model).get("config")

    def emit(self, *record):
        # Append complete records so batching leaves the attestation bytes unchanged.
        self.encoder.encode_into(record, self.pending, -1)
        if len(self.pending) >= _BATCH_BYTES:
            self._flush()

    def _flush(self):
        self.state.update(self.pending)
        self.pending.clear()

    def digest(self):
        self._flush()
        return self.state.digest()

    def visit(self, obj, path, depth=0, *, scratch=False):
        if depth > 96:
            raise ValidationError(f"{path}: nesting too deep")
        cls = type(obj)
        handler = self.handlers.get(cls)
        if handler is None and self._value(obj, path, depth):
            return

        # Assign an ordinal before descending, including for runtime handles.
        # Repeated references emit that ordinal instead of walking a cycle.
        key = id(obj)
        if key in self.seen:
            # Each alias must independently permit discarding scratch bytes.
            if cls is torch.Tensor and scratch != (key in self.local):
                raise ValidationError(
                    f"{path}: Registered tensor or ordinary field aliases scratch"
                )
            self.emit("ref", self.seen[key])
            return
        self.seen[key] = len(self.seen)
        # Empty hook tables still have identity and may be aliased by other fields.
        if (
            cls is OrderedDict
            and handler is _Walk._mapping
            and not obj
            and not vars(obj)
        ):
            self.pending.extend(_EMPTY_ORDERED_DICT)
            if len(self.pending) >= _BATCH_BYTES:
                self._flush()
            return
        self.emit("object", cls.__module__, cls.__qualname__)

        if scratch:
            self.local.add(key)
        if handler is None:
            handler = self._fallback_handler(obj, path)
        handler(self, obj, path, depth)

    def _fallback_handler(self, obj, path):
        # These families define a common field layout across concrete classes.
        if isinstance(obj, PretrainedConfig):
            return _Walk._hf_config
        if isinstance(obj, msgspec.Struct):
            return _Walk._struct
        if isinstance(obj, nn.Module) or (
            not isinstance(obj, type) and is_dataclass(obj)
        ):
            return _Walk._fields
        raise ValidationError(f"{path}: unsupported {type(obj).__qualname__}")

    def _value(self, obj, path, depth) -> bool:
        """Compare immutable values by content. Interning can differ by process."""
        cls = type(obj)
        if cls in (type(None), bool, int, float, str, bytes):
            self.emit(cls.__name__, obj)
        elif cls in (torch.dtype, torch.device, torch.layout):
            self.emit(cls.__name__, str(obj))
        elif isinstance(obj, Enum):
            self.emit("enum", cls.__module__, cls.__qualname__, obj.name)
        elif cls is range:
            self.emit("range", obj.start, obj.stop, obj.step)
        elif cls in (tuple, torch.Size) or (
            issubclass(cls, tuple)
            and hasattr(cls, "_fields")
            and not hasattr(obj, "__dict__")
        ):
            self.emit("tuple", cls.__module__, cls.__qualname__, len(obj))
            self._items(obj, path, depth)
        elif obj is torch.nn.functional.gelu:
            # Transformers' GELUTanh binds "approximate" via functools.partial.
            self.emit("builtin", "torch.nn.functional.gelu")
        elif cls is type and issubclass(obj, nn.Module):
            # Packed weight loaders can close over their defining module class.
            module = sys.modules.get(obj.__module__)
            if module is None or vars(module).get(obj.__name__) is not obj:
                raise ValidationError(f"{path}: unsupported dynamic class")
            self.emit("module_class", obj.__module__, obj.__qualname__)
        else:
            return False
        return True

    def _items(self, obj, path, depth):
        for i, value in enumerate(obj):
            self.visit(value, f"{path}[{i}]", depth + 1)

    def _list(self, obj, path, depth):
        self.emit("items", len(obj))
        self._items(obj, path, depth)

    def _mapping(self, obj, path, depth):
        if type(obj) is OrderedDict and vars(obj):
            raise ValidationError(f"{path}: unsupported OrderedDict attributes")
        # Module registries and other mappings have observable iteration order.
        self.emit("mapping", len(obj))
        items = obj.items()
        if self.in_hf_config and type(obj) is dict:
            items = sorted(items)
        for i, (key, value) in enumerate(items):
            self.visit(key, f"{path}.key[{i}]", depth + 1)
            self.visit(value, f"{path}[{i}]", depth + 1)

    def _set(self, obj, path, depth):
        # Only accept members we can order without process-specific identities.
        if all(type(v) is str for v in obj) or all(type(v) is int for v in obj):
            self.emit("set", sorted(obj))
        elif all(isinstance(v, Enum) for v in obj):
            self.emit(
                "enum_set",
                sorted((type(v).__module__, type(v).__qualname__, v.name) for v in obj),
            )
        else:
            raise ValidationError(f"{path}: unsupported set members")

    def _struct(self, obj, path, depth):
        names = type(obj).__struct_fields__
        self.emit("fields", len(names))
        for name in names:
            self.emit("field", name)
            self.visit(getattr(obj, name), f"{path}.{name}", depth + 1)
        if getattr(obj, "__dict__", None):
            raise ValidationError(f"{path}: unexpected struct attributes")

    def _partial(self, obj, path, depth):
        for key in ("func", "args", "keywords", "__dict__"):
            self.visit(getattr(obj, key), f"{path}.{key}", depth + 1)

    def _method(self, obj, path, depth):
        # A weight loader must be a real method of this receiver's class.
        fn, receiver = obj.__func__, obj.__self__
        if fn.__closure__ or not any(
            vars(base).get(fn.__name__) is fn for base in type(receiver).__mro__
        ):
            raise ValidationError(f"{path}: unsupported dynamic method")
        self.emit("method", fn.__module__, fn.__qualname__)
        self.visit(receiver, f"{path}.__self__", depth + 1)

    def _function(self, fn, path, depth):
        # Resolve code by identity in the trusted common build. Preserve
        # defaults, bound configuration and closure references, never call it.
        if not fn.__module__ or (
            ("<locals>" in fn.__qualname__ or fn.__name__ == "<lambda>")
            and not fn.__module__.startswith("sglang.srt.")
        ):
            raise ValidationError(f"{path}: unsupported dynamic function")
        self.emit(
            "function", fn.__module__, fn.__qualname__, fn.__code__.co_firstlineno
        )
        for key in ("__defaults__", "__kwdefaults__", "__dict__"):
            self.visit(getattr(fn, key), f"{path}.{key}", depth + 1)
        for name, cell in zip(
            fn.__code__.co_freevars, fn.__closure__ or (), strict=True
        ):
            self.visit(cell.cell_contents, f"{path}.{name}", depth + 1)

    def _group(self, obj, path, depth):
        # Communicators are rebuilt locally. Ignore the local instance counter.
        self.emit(
            "group",
            obj.unique_name.rsplit(":", 1)[0],
            obj.ranks,
            obj.rank,
            obj.rank_in_group,
            obj.world_size,
            obj.device.type,
        )

    def _process_group(self, obj, path, depth):
        # Group handles and creation counters are local. These queries use only
        # local metadata, so validation never needs peers to enter a collective.
        self.emit(
            "process_group",
            obj.group_desc,
            torch.distributed.get_backend(obj),
            torch.distributed.get_process_group_ranks(obj),
            obj.rank(),
            obj.size(),
        )

    def _stream(self, obj, path, depth):
        if obj.device.index != torch.cuda.current_device():
            raise ValidationError(f"{path}: nonlocal stream")
        self.emit("stream", obj.priority, obj == torch.cuda.default_stream())

    def _lock(self, obj, path, depth):
        if obj.locked():
            raise ValidationError(f"{path}: lock held during snapshot")

    def _tensor(self, obj, path, depth):
        # The layout pass handles storage. Tensor attributes still matter.
        index = len(self.tensors)
        self.emit("tensor", index)
        self.tensors.append(_TensorView(index, path, obj, id(obj) in self.local))
        self._fields(obj, path, depth)

    def _gatherer(self, obj, path, depth):
        # Scheduling determines the capacity of the reader's lazy buffer.
        fields = vars(obj).copy()
        fields.pop("_max_tokens")
        uninitialized = "_state" if obj._state is obj._UNINIT else None
        self._fields(obj, path, depth, fields=fields, uninitialized=uninitialized)

    def _hf_config(self, obj, path, depth):
        # LoadSpec sorts JSON keys recursively. Walk the live values in that
        # order so we still check their types and references.
        fields = dict(sorted(vars(obj).items()))
        fields.pop("_name_or_path", None)
        fields.pop("name_or_path", None)
        if obj is self.root_config:
            fields.pop("context_len", None)
        previous = self.in_hf_config
        self.in_hf_config = True
        try:
            self._fields(obj, path, depth, fields=fields)
        finally:
            self.in_hf_config = previous

    def _fields(self, obj, path, depth, *, fields=None, uninitialized=None):
        cls = type(obj)
        if cls not in self.local_by_class:
            self.local_by_class[cls] = _local_fields(cls=cls, path=path)
        local = self.local_by_class[cls]
        is_module = isinstance(obj, nn.Module)
        if fields is None:
            fields = vars(obj)
        self.emit("fields", len(fields))
        # Forward code can iterate vars(self). Sorting would hide reordering.
        for name, value in fields.items():
            where = f"{path}.{name}"
            if is_module and name.startswith("_") and "hook" in name and value:
                raise ValidationError(f"{where}: active hooks are unsupported")
            self.emit("field", name)
            if name in local and value is not None:
                if type(value) is not torch.Tensor:
                    raise ValidationError(f"{where}: expected a scratch tensor")
                self.visit(value, where, depth + 1, scratch=True)
            elif uninitialized is not None and name == uninitialized:
                self.emit("uninitialized")
            else:
                self.visit(value, where, depth + 1)

    _HANDLERS = {
        torch.Tensor: _tensor,
        nn.Parameter: _tensor,
        SimpleNamespace: _fields,
        list: _list,
        dict: _mapping,
        OrderedDict: _mapping,
        set: _set,
        frozenset: _set,
        partial: _partial,
        MethodType: _method,
        FunctionType: _function,
        torch.cuda.Stream: _stream,
        torch.distributed.ProcessGroup: _process_group,
        LockType: _lock,
    }


@cache
def _qwen3_handlers():
    """Import Qwen3 dependencies only when validating a model.

    Use _fields only for helpers fully described by vars(). Runtime handles
    need a dedicated handler for the state that can be compared across ranks.
    """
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
        GroupCoordinator: _Walk._group,
        MultimemAllGatherer: _Walk._gatherer,
        PackWeightMethod: _Walk._fields,
        DualGemm: _Walk._fields,
        StagePlan: _Walk._fields,
        PlainAdd: _Walk._fields,
        StageBoundary: _Walk._fields,
        InputLogprobProcessor: _Walk._fields,
        DenseSiluAndMulQuant: _Walk._fields,
        UnquantizedEmbeddingMethod: _Walk._fields,
        UnquantizedLinearMethod: _Walk._fields,
    }


# Keyed by LoadSpec.model_class. Unregistered models get common handlers only.
_MODEL_HANDLERS = {"sglang.srt.models.qwen3.Qwen3ForCausalLM": _qwen3_handlers}


def _tensor_digests(
    tensors: list[_TensorView], *, reader: bool
) -> tuple[bytes, bytes, frozenset[_StorageRange]]:
    """Hash every view's layout, but hash each non-scratch allocation only once."""
    layout = blake3.blake3()
    weights = []
    scratch = defaultdict(list)
    for storage, views in _storage_groups(tensors).items():
        # The first tensor in graph order gives the group a stable ID.
        first = views[0]
        for view in views:
            if view.scratch != first.scratch:
                raise ValidationError(f"{view.path}: scratch aliases model storage")
            layout.update(_encode_layout(view, first.index, storage))

        # Cover the entire allocation, including padding outside visible views.
        raw = torch.empty(0, dtype=torch.uint8, device=storage.device).set_(storage)
        if not first.scratch:
            weights.append(raw)
        elif reader and raw.numel():
            scratch[raw.device].append((views[-1].path, raw))

    for group in scratch.values():
        counts = torch.stack([torch.count_nonzero(raw) for _, raw in group])
        for (path, _), count in zip(group, counts.tolist(), strict=True):
            if count:
                raise ValidationError(f"{path}: reader scratch is not zero")

    contents = blake3.blake3()
    for digest in _hash_bytes(weights):
        contents.update(digest)
    ranges = frozenset((raw.device, raw.data_ptr(), raw.nbytes) for raw in weights)
    return layout.digest(), contents.digest(), ranges


def _checked_storage(view: _TensorView) -> torch.UntypedStorage:
    tensor = view.tensor
    if (
        tensor.layout != torch.strided
        or tensor.is_quantized
        or tensor.is_nested
        or tensor.is_meta
        or tensor.is_conj()
        or tensor.is_neg()
        or (hasattr(torch.Tensor, "has_names") and tensor.has_names())
    ):
        raise ValidationError(f"{view.path}: unsupported tensor representation")
    # Compare device kinds across processes, but require each GPU to be local.
    if tensor.is_cuda and tensor.device.index != torch.cuda.current_device():
        raise ValidationError(f"{view.path}: tensor on a different CUDA device")
    return tensor.untyped_storage()


def _storage_groups(
    tensors: list[_TensorView],
) -> dict[torch.UntypedStorage, list[_TensorView]]:
    """Resolve containment by address, then group views in graph order."""
    storages = [_checked_storage(view) for view in tensors]
    spans_by_device = defaultdict(list)
    for index, storage in enumerate(storages):
        # Empty allocations share a null pointer. Keep their storage identity.
        if storage.nbytes():
            start = storage.data_ptr()
            spans_by_device[storage.device].append(
                (start, start + storage.nbytes(), index)
            )

    for spans in spans_by_device.values():
        # At equal starts, visit the widest range first. A later range is
        # disjoint (including adjacent), contained, or crosses the outer end.
        outer_end = -1
        for start, end, index in sorted(spans, key=lambda span: (span[0], -span[1])):
            if start >= outer_end:
                outer = storages[index]
                outer_end = end
            elif end <= outer_end:
                storages[index] = outer
            else:
                raise ValidationError(f"{tensors[index].path}: crossing storage ranges")

    # Insertion order keeps both groups and members independent of addresses.
    groups = defaultdict(list)
    for view, storage in zip(tensors, storages, strict=True):
        groups[storage].append(view)
    return groups


def _encode_layout(
    view: _TensorView, group_id: int, storage: torch.UntypedStorage
) -> bytes:
    """Encode one view in bytes relative to its outer allocation."""
    tensor = view.tensor
    item_bytes = tensor.element_size()
    # A contained storage wrapper may become an ordinary view after install.
    displacement = tensor.untyped_storage().data_ptr() - storage.data_ptr()
    offset = displacement + tensor.storage_offset() * item_bytes
    strides = [stride * item_bytes for stride in tensor.stride()]
    size = storage.nbytes()

    # The last reachable element starts at the far corner of a strided view.
    last = offset + sum(
        (dim - 1) * stride for dim, stride in zip(tensor.shape, strides)
    )
    if offset % item_bytes or (tensor.numel() and last + item_bytes > size):
        raise ValidationError(f"{view.path}: invalid tensor range")

    # Field order is part of the attestation format.
    return msgspec.msgpack.encode(
        (
            view.index,
            group_id,
            size,
            view.scratch,
            offset,
            list(tensor.shape),
            strides,
            str(tensor.dtype),
            tensor.device.type,
            tensor.requires_grad,
            tensor.is_inference(),
        )
    )


def _hash_bytes(weights: list[torch.Tensor]) -> list[bytes]:
    """BLAKE3 per logical storage. Batch CUDA work and bound host temporaries."""
    results = [b""] * len(weights)
    cuda_indices = defaultdict(list)
    for i, raw in enumerate(weights):
        if raw.is_cuda and raw.numel():
            cuda_indices[raw.device].append(i)
            continue

        digest = blake3.blake3()
        for chunk in raw.split(8 << 20):
            # Exposing the original CPU storage to NumPy disables resizing.
            digest.update(chunk.to("cpu", copy=True).numpy())
        results[i] = digest.digest()

    if cuda_indices:
        from sglang.kernels.ops.memory.gpu_tensor_hash_blake3 import gpu_tensors_blake3

        # Restore graph order after hashing one batch per device.
        for indices in cuda_indices.values():
            batch = gpu_tensors_blake3([weights[i] for i in indices])
            for i, result in zip(indices, batch, strict=True):
                results[i] = result

    if any(len(digest) != _SIZE for digest in results):
        raise ValidationError("Missing or malformed storage digest")
    return results
