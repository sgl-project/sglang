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

from collections import OrderedDict, defaultdict
from typing import NamedTuple

import blake3
import msgspec
import torch
from torch import nn

from sglang.srt.weight_cache.schema import LoadSpec
from sglang.srt.weight_cache.walk import (
    ATOM,
    STATE_HANDLERS,
    ModelWalker,
    WalkError,
    state_fallback,
)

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
        visitor = ValidationVisitor(model, spec.model_class)
        walk = ModelWalker(visitor)
        walk.visit(spec.role, "role")
        walk.visit(model, "model")
        if spec.role == "target":
            walk.visit(_expert_map(), "expert_map")
        layout, contents, ranges = _tensor_digests(visitor.tensors, reader=reader)
        return Observation(digests=(visitor.digest(), layout, contents), ranges=ranges)
    except WalkError as exc:
        raise ValidationError(str(exc)) from exc
    except ValidationError:
        raise
    except Exception as exc:
        raise ValidationError(f"Cannot fingerprint snapshot: {exc}") from exc


class _TensorView(NamedTuple):
    """One distinct tensor, indexed by its first visit in the model graph."""

    index: int
    path: str
    tensor: torch.Tensor
    scratch: bool


class ValidationVisitor:
    strict_fields = True
    revisit_containers = False

    def __init__(self, model, model_class):
        from sglang.srt.weight_cache.config import SNAPSHOT_MODELS

        # Fallback dispatch caches exact types for this traversal only.
        self.handlers = STATE_HANDLERS.copy()
        profile = SNAPSHOT_MODELS.get(model_class)
        if profile is not None:
            self.handlers.update(profile.extra_handlers())
        self.in_hf_config = False
        self.field_records: dict[str, bytes] = {}
        self.state = blake3.blake3()
        self.encoder = msgspec.msgpack.Encoder()
        self.pending = bytearray()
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

    def enter(self, obj, path, depth, handler, scratch):
        if depth > 96:
            raise ValidationError(f"{path}: nesting too deep")
        cls = type(obj)
        if scratch and cls is not torch.Tensor:
            raise ValidationError(f"{path}: expected a scratch tensor")
        if handler is ATOM:
            self.emit(cls.__name__, obj)
            return None
        if handler is None:
            handler = state_fallback(self, obj, path)
            if handler is None:
                return None
        # Tuple identity can differ across processes. Lists retain alias identity.
        if handler is ModelWalker.sequence and cls is not list:
            return handler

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
            return None
        self.seen[key] = len(self.seen)
        # Empty hook tables still have identity and may be aliased by other fields.
        if (
            cls is OrderedDict
            and handler is ModelWalker.mapping
            and not obj
            and not vars(obj)
        ):
            self.pending.extend(_EMPTY_ORDERED_DICT)
            if len(self.pending) >= _BATCH_BYTES:
                self._flush()
            return None
        self.emit("object", cls.__module__, cls.__qualname__)

        if scratch:
            self.local.add(key)
        return handler

    def tensor(self, obj, path):
        index = len(self.tensors)
        self.emit("tensor", index)
        self.tensors.append(_TensorView(index, path, obj, id(obj) in self.local))
        return True

    def fields(self, obj, path, fields):
        if fields is None:
            fields = vars(obj)
        self.emit("fields", len(fields))
        is_module = isinstance(obj, nn.Module)
        for name, value in fields.items():
            where = f"{path}.{name}"
            if is_module and name.startswith("_") and "hook" in name and value:
                raise ValidationError(f"{where}: active hooks are unsupported")
            if type(name) is str:
                record = self.field_records.get(name)
                if record is None:
                    record = self.field_records[name] = self.encoder.encode(
                        ("field", name)
                    )
                self.pending.extend(record)
            else:
                self.emit("field", name)
            yield where, name, value

    def begin_sequence(self, obj, path):
        if type(obj) is list:
            self.emit("items", len(obj))
        else:
            cls = type(obj)
            self.emit("tuple", cls.__module__, cls.__qualname__, len(obj))
        return obj

    def item_path(self, path, i):
        return f"{path}[{i}]"

    def begin_mapping(self, obj, path, items):
        if type(obj) is OrderedDict and vars(obj):
            raise ValidationError(f"{path}: unsupported OrderedDict attributes")
        self.emit("mapping", len(obj))
        return sorted(items) if self.in_hf_config and type(obj) is dict else items

    def mapping_path(self, walk, path, i, key, depth):
        walk.visit(key, f"{path}.key[{i}]", depth + 1)
        return self.item_path(path, i)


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
