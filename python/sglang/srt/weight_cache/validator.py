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
from functools import partial
from types import FunctionType, MethodType, SimpleNamespace

import blake3
import msgspec
import torch
from torch import nn
from transformers import PretrainedConfig

from sglang.srt.weight_cache.schema import LoadSpec

_HEADER = b"SGV\x04"
_PARTS = ("Python state", "tensor layout", "storage bytes")
_SIZE = 32
# These helpers only hold ordinary Python fields. Other native/opaque holders
# need an explicit policy before publication.
_GROUP = "sglang.srt.distributed.parallel_state.GroupCoordinator"
_GATHERER = (
    "sglang.srt.distributed.device_communicators.triton_symm_mem_ag.MultimemAllGatherer"
)
_PLAIN_HOLDERS = {
    _GATHERER,
    "sglang.srt.layers.amx_utils.PackWeightMethod",
    "sglang.srt.layers.dual_gemm.DualGemm",
    "sglang.srt.layers.layer_boundary.construction.StagePlan",
    "sglang.srt.layers.layer_boundary.residual.add_norm.PlainAdd",
    "sglang.srt.layers.layer_boundary.stage.StageBoundary",
    "sglang.srt.layers.logprob_processor.InputLogprobProcessor",
    "sglang.srt.layers.moe.moe_runner.runner.MoeRunner",
    "sglang.srt.layers.moe.moe_runner.triton.TritonRunnerCore",
    "sglang.srt.layers.moe.token_dispatcher.standard.StandardDispatcher",
    "sglang.srt.layers.quantization.fp8_activation.DenseSiluAndMulQuant",
    "sglang.srt.multimodal.vision_geometry_cache.BoundedVisionGeometryCache",
    "sglang.srt.multimodal.vit_cuda_graph_runner.ViTCudaGraphRunner",
    "sglang.srt.utils.common.LazyValue",
    "sglang.srt.layers.quantization.unquant.UnquantizedLinearMethod",
    "sglang.srt.layers.quantization.unquant.UnquantizedEmbeddingMethod",
}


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


def attest(*, model: nn.Module, spec: LoadSpec) -> bytes:
    """Owner: freeze this rank's raw reference before publishing any bytes."""
    return _HEADER + b"".join(_describe(model, spec, None))


def validate(
    *,
    model: nn.Module,
    storages: dict[str, torch.Tensor],
    attestation: bytes,
    spec: LoadSpec,
) -> None:
    """Reader: use fetched ranges only to check isolation of local scratch."""
    check_format(attestation=attestation)
    expected = memoryview(attestation)[len(_HEADER) :]
    actual = _describe(model, spec, storages)
    differences = [
        name
        for i, name in enumerate(_PARTS)
        if actual[i] != expected[i * _SIZE : (i + 1) * _SIZE]
    ]
    if differences:
        raise ValidationError("Snapshot mismatch in " + ", ".join(differences))


def _expert_map():
    from sglang.srt.eplb.expert_location import get_global_expert_location_metadata

    return get_global_expert_location_metadata()


def _describe(model, spec, fetched):
    try:
        walk = _Walk(model)
        walk.visit(spec.role, "role")
        walk.visit(model, "model")
        if spec.role == "target":
            walk.visit(_expert_map(), "expert_map")
        layout, contents = _tensor_digests(walk.tensors, walk.local, fetched)
        return walk.state.digest(), layout, contents
    except ValidationError:
        raise
    except Exception as exc:
        raise ValidationError(f"Cannot fingerprint snapshot: {exc}") from exc


def _local_fields(cls):
    names = set()
    for base in cls.__mro__:
        fields = vars(base).get("_process_local_fields", ())
        if type(fields) not in (tuple, set, frozenset) or any(
            type(key) is not str for key in fields
        ):
            raise ValidationError(f"Invalid process-local declaration on {cls}")
        names.update(fields)
    return names


class _Walk:
    """Fingerprint the live object graph in first-visit order.

    Add immutable values to _value, exact types with special state to _HANDLERS,
    and audited helpers fully described by vars() to _PLAIN_HOLDERS. Always
    recurse through visit so all handlers share the same alias and cycle checks.
    """

    def __init__(self, model):
        self.state = blake3.blake3()
        self.seen = {}
        self.tensors = []
        self.local = set()
        self.root_config = vars(model).get("config")

    def emit(self, *record):
        self.state.update(msgspec.msgpack.encode(record))

    def visit(self, obj, path, depth=0, *, scratch=False):
        if depth > 96:
            raise ValidationError(f"{path}: nesting too deep")
        if self._value(obj, path, depth):
            return

        # Assign an ordinal before descending, including for runtime handles.
        # Repeated references emit that ordinal instead of walking a cycle.
        cls = type(obj)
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
        self.emit("object", cls.__module__, cls.__qualname__)

        handler = self._HANDLERS.get(cls)
        if handler is not None:
            handler(self, obj, path, depth)
        elif isinstance(obj, msgspec.Struct):
            self._struct(obj, path, depth)
        elif f"{cls.__module__}.{cls.__qualname__}" == _GROUP:
            self._group(obj)
        else:
            self._instance(obj, path, depth, scratch)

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
        for i, (key, value) in enumerate(obj.items()):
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

    def _group(self, obj):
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

    def _stream(self, obj, path, depth):
        if obj.device.index != torch.cuda.current_device():
            raise ValidationError(f"{path}: nonlocal stream")
        self.emit("stream", obj.priority, obj == torch.cuda.default_stream())

    def _lock(self, obj, path, depth):
        if obj.locked():
            raise ValidationError(f"{path}: lock held during snapshot")

    # Match exact types. A subclass may carry extra state its base handler
    # cannot see. Unrecognized objects must pass the field checks below.
    _HANDLERS = {
        list: _list,
        dict: _mapping,
        OrderedDict: _mapping,
        set: _set,
        frozenset: _set,
        partial: _partial,
        MethodType: _method,
        FunctionType: _function,
        torch.cuda.Stream: _stream,
        LockType: _lock,
    }

    def _instance(self, obj, path, depth, scratch):
        cls = type(obj)
        kind = f"{cls.__module__}.{cls.__qualname__}"
        if cls in (torch.Tensor, nn.Parameter):
            if scratch:
                self.local.add(id(obj))
            self.emit("tensor", len(self.tensors))
            self.tensors.append((path, obj))
            # Continue into attributes, e.g. FP8 scale.format_ue8m0.
        elif isinstance(obj, type) or not (
            isinstance(obj, nn.Module)
            or cls is SimpleNamespace
            or is_dataclass(obj)
            or kind in _PLAIN_HOLDERS
        ):
            raise ValidationError(f"{path}: unsupported {cls.__qualname__}")
        if any(vars(base).get("__slots__") for base in cls.__mro__):
            raise ValidationError(f"{path}: unsupported slots")
        self._fields(obj, kind, path, depth)

    def _fields(self, obj, kind, path, depth):
        fields = vars(obj)
        if isinstance(obj, PretrainedConfig):
            # Match LoadSpec's HF policy. Keep the reader's local paths and
            # serving limit, while still checking every derived model field.
            fields = fields.copy()
            fields.pop("_name_or_path", None)
            fields.pop("name_or_path", None)
            if obj is self.root_config:
                fields.pop("context_len", None)
        local = _local_fields(type(obj))
        self.emit("fields", len(fields))
        # Forward code can iterate vars(self). Sorting would hide reordering.
        for name, value in fields.items():
            where = f"{path}.{name}"
            if (
                isinstance(obj, nn.Module)
                and name.startswith("_")
                and "hook" in name
                and value
            ):
                raise ValidationError(f"{where}: active hooks are unsupported")
            self.emit("field", name)
            if name in local and value is not None:
                if type(value) is not torch.Tensor:
                    raise ValidationError(f"{where}: expected a scratch tensor")
                self.visit(value, where, depth + 1, scratch=True)
            elif kind == _GATHERER and name == "_state" and value is type(obj)._UNINIT:
                self.emit("uninitialized")
            else:
                self.visit(value, where, depth + 1)


def _groups(tensors):
    """Return groups of (tensor index, displacement in bytes) in stable order.

    A wrapper over a subrange can become a view into the outer storage at
    install. Collapse containment, reject crossing spans and keep adjacent
    ranges separate. Addresses never enter a digest.
    """
    spans = defaultdict(list)
    groups = []
    empty = {}
    for i, (path, t) in enumerate(tensors):
        if (
            t.layout != torch.strided
            or t.is_quantized
            or t.is_nested
            or t.is_meta
            or t.is_conj()
            or t.is_neg()
            or (hasattr(torch.Tensor, "has_names") and t.has_names())
        ):
            raise ValidationError(f"{path}: unsupported tensor representation")
        # A rank can use host memory and its local GPU. Do not bake an
        # absolute GPU ordinal into a cross-process reference.
        if t.is_cuda and t.device.index != torch.cuda.current_device():
            raise ValidationError(f"{path}: tensor on a different CUDA device")
        storage = t.untyped_storage()
        if not storage.nbytes():
            # Unrelated zero-byte allocations all have a null pointer.
            empty.setdefault(storage, []).append((i, 0))
        else:
            start = storage.data_ptr()
            spans[t.device].append((start, start + storage.nbytes(), i, storage))

    groups.extend(empty.items())
    for entries in spans.values():
        end = -1
        for start, stop, i, storage in sorted(entries, key=lambda v: (v[0], -v[1])):
            if start >= end:
                base, end = start, stop
                members = []
                groups.append((storage, members))
            if stop > end:
                raise ValidationError(f"{tensors[i][0]}: crossing storage ranges")
            members.append((i, start - base))
    # Number groups by first occurrence in the graph, never by pointer order.
    for _, members in groups:
        members.sort()
    return sorted(groups, key=lambda group: group[1][0][0])


def _tensor_digests(tensors, local, fetched):
    layout = blake3.blake3()
    contents = blake3.blake3()
    weights = []
    for storage, members in _groups(tensors):
        group = members[0][0]
        size = storage.nbytes()
        scratch = id(tensors[group][1]) in local
        for index, shift in members:
            path, t = tensors[index]
            if (id(t) in local) != scratch:
                raise ValidationError(f"{path}: scratch aliases model storage")
            item = t.element_size()
            offset = shift + t.storage_offset() * item
            stride = [s * item for s in t.stride()]
            extent = sum((n - 1) * s for n, s in zip(t.shape, stride)) + item
            if offset % item or (t.numel() and offset + extent > size):
                raise ValidationError(f"{path}: invalid tensor range")
            layout.update(
                msgspec.msgpack.encode(
                    (
                        index,
                        group,
                        size,
                        scratch,
                        offset,
                        list(t.shape),
                        stride,
                        str(t.dtype),
                        t.device.type,
                        t.requires_grad,
                        t.is_inference(),
                    )
                )
            )
        raw = torch.empty(0, dtype=torch.uint8, device=storage.device).set_(storage)
        if not scratch:
            weights.append(raw)
        elif fetched is not None and size:
            start = storage.data_ptr()
            for data in fetched.values():
                if (
                    data.device == storage.device
                    and data.numel()
                    and data.data_ptr() < start + size
                    and start < data.data_ptr() + data.nbytes
                ):
                    raise ValidationError(f"{path}: scratch overlaps fetched storage")
            if torch.count_nonzero(raw).item():
                raise ValidationError(f"{path}: reader scratch is not zero")
    for digest in _hash_bytes(weights):
        contents.update(digest)
    return layout.digest(), contents.digest()


def _hash_bytes(weights: list[torch.Tensor]) -> list[bytes]:
    """BLAKE3 per logical storage. Batch CUDA work and bound host temporaries."""
    results = [b""] * len(weights)
    devices = defaultdict(list)
    for i, raw in enumerate(weights):
        if raw.is_cuda and raw.numel():
            devices[raw.device].append(i)
        else:
            h = blake3.blake3()
            for chunk in raw.split(8 << 20):
                # Exposing the original CPU storage to NumPy disables resizing.
                h.update(chunk.to("cpu", copy=True).numpy())
            results[i] = h.digest()
    if devices:
        from sglang.kernels.ops.memory.gpu_tensor_hash_blake3 import gpu_tensors_blake3

        for indices in devices.values():
            batch = gpu_tensors_blake3([weights[i] for i in indices])
            for i, digest in zip(indices, batch, strict=True):
                results[i] = digest
    if any(len(digest) != _SIZE for digest in results):
        raise ValidationError("Missing or malformed storage digest")
    return results
