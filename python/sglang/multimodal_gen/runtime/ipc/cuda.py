# SPDX-License-Identifier: Apache-2.0
"""Keep CUDA tensors off the control socket for local scheduler hops.

Two hops share the same tree walk:

- ComfyUI / DiffGenerator ↔ rank-0: replace tensors with ``CudaIpcRef``
  handles before encoding, rebuild with ``UntypedStorage._new_shared_cuda``
- ComfyUI multi-rank recv: detach tensors for NCCL, encode the skeleton,
  attach them again (not the disagg extract path)
"""

from __future__ import annotations

import copy
import dataclasses
from dataclasses import dataclass
from typing import Any

import torch

from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

logger = init_logger(__name__)

_DEVICE_GENERATOR_TYPES = frozenset({"cuda", "xpu", "npu", "mps"})

# Producer-side retain: CUDA IPC cannot open a handle in the same process,
# and the allocation must stay alive until the consumer maps it.
# Do not LRU-evict: a live handle that is dropped before the peer maps it
# silently corrupts the hop.
_PRODUCER_TENSORS: dict[tuple[bytes, int, bytes, int], torch.Tensor] = {}
_WARNED_ASYNC_ALLOC = False


def release_retained_producer_tensors() -> None:
    """Drop producer-side IPC retains after the peer has mapped them."""
    _PRODUCER_TENSORS.clear()


@dataclass
class CudaIpcRef:
    """Serializable CUDA IPC handle plus enough metadata to rebuild the tensor."""

    dtype: str
    shape: tuple[int, ...]
    stride: tuple[int, ...]
    storage_offset: int
    device_index: int
    handle: bytes
    storage_size_bytes: int
    storage_offset_bytes: int
    ref_counter_handle: bytes
    ref_counter_offset: int
    event_handle: bytes
    event_sync_required: bool

    def _producer_key(self):
        # Views can share one allocation, but each export has its own counter.
        return (
            self.handle,
            self.storage_offset_bytes,
            self.ref_counter_handle,
            self.ref_counter_offset,
        )

    @classmethod
    def from_tensor(cls, tensor: torch.Tensor) -> CudaIpcRef:
        if not tensor.is_cuda:
            raise TypeError("CudaIpcRef only shares CUDA tensors")
        tensor = tensor.detach().contiguous()
        (
            device_index,
            handle,
            storage_size_bytes,
            storage_offset_bytes,
            ref_counter_handle,
            ref_counter_offset,
            event_handle,
            event_sync_required,
        ) = tensor.untyped_storage()._share_cuda_()
        ref = cls(
            dtype=str(tensor.dtype).removeprefix("torch."),
            shape=tuple(tensor.shape),
            stride=tuple(tensor.stride()),
            storage_offset=int(tensor.storage_offset()),
            device_index=int(device_index),
            handle=handle,
            storage_size_bytes=int(storage_size_bytes),
            storage_offset_bytes=int(storage_offset_bytes),
            ref_counter_handle=ref_counter_handle,
            ref_counter_offset=int(ref_counter_offset),
            event_handle=event_handle,
            event_sync_required=bool(event_sync_required),
        )
        if handle is not None and storage_size_bytes:
            _PRODUCER_TENSORS[ref._producer_key()] = tensor
        return ref

    def materialize(self) -> torch.Tensor:
        dtype = getattr(torch, self.dtype)
        if self.handle is None or self.storage_size_bytes == 0:
            return torch.empty(
                self.shape, dtype=dtype, device=f"cuda:{self.device_index}"
            )

        local = _PRODUCER_TENSORS.pop(self._producer_key(), None)
        if local is not None:
            # No peer mapping will consume this export's reference. As in
            # PyTorch's CUDA storage cache hit, release it exactly once.
            torch.UntypedStorage._release_ipc_counter_cuda(
                self.ref_counter_handle, self.ref_counter_offset
            )
            return local.detach().clone()

        torch.cuda._lazy_init()
        storage = torch.UntypedStorage._new_shared_cuda(
            self.device_index,
            self.handle,
            self.storage_size_bytes,
            self.storage_offset_bytes,
            self.ref_counter_handle,
            self.ref_counter_offset,
            self.event_handle,
            self.event_sync_required,
        )
        typed = torch.storage.TypedStorage(
            wrap_storage=storage, dtype=dtype, _internal=True
        )
        mapped = torch._utils._rebuild_tensor(
            typed, self.storage_offset, self.shape, self.stride
        )
        # Own a private copy so the IPC mapping can be released immediately.
        return mapped.clone()


def validate_device_generator_state(device_type: str, state: Any) -> None:
    if device_type not in _DEVICE_GENERATOR_TYPES:
        raise ValueError(f"Unsupported generator device type: {device_type!r}")
    if (
        not isinstance(state, torch.Tensor)
        or state.dtype != torch.uint8
        or state.device.type != "cpu"
        or state.ndim != 1
    ):
        raise ValueError("Invalid generator state tensor")


@dataclass
class DeviceGeneratorRef:
    """Serializable non-CPU generator state restored on the worker's device."""

    device_type: str
    state: torch.Tensor

    @staticmethod
    def _create_generator(device: torch.device | str) -> torch.Generator:
        return torch.Generator(device=device)

    def materialize(self, device: torch.device | None = None) -> torch.Generator:
        validate_device_generator_state(self.device_type, self.state)
        target: torch.device | str = (
            device
            if device is not None and device.type == self.device_type
            else self.device_type
        )
        return self._create_generator(target).set_state(self.state)


def spill_cuda_tensors(value: Any, *, in_place: bool = False) -> Any:
    """Replace CUDA tensors with ``CudaIpcRef`` handles.

    By default dataclasses are shallow-copied so the caller's tensors stay
    intact (needed on the client, which still holds the original ``Req``).
    Scheduler replies can pass ``in_place=True``.
    """
    return _map_tree(value, _spill_one, copy_dataclasses=not in_place)


def materialize_cuda_refs(value: Any, *, device: torch.device | None = None) -> Any:
    """Rebuild CUDA tensors and device generators from local IPC refs in place."""
    memo: dict[int, torch.Generator] = {}

    def _materialize(item: Any) -> Any:
        if isinstance(item, CudaIpcRef):
            return item.materialize()
        if isinstance(item, DeviceGeneratorRef):
            ref_id = id(item)
            if ref_id not in memo:
                memo[ref_id] = item.materialize(device=device)
            return memo[ref_id]
        return item

    return _map_tree(value, _materialize, copy_dataclasses=False)


def _spill_one(value: Any) -> Any:
    if isinstance(value, torch.Tensor) and value.is_cuda:
        try:
            return CudaIpcRef.from_tensor(value)
        except RuntimeError as exc:
            # cudaMallocAsync (ComfyUI default) cannot export IPC handles.
            # Leave the tensor in place so the encoder falls back to a host copy.
            msg = str(exc)
            if "shareIpcHandle" not in msg and "cudaMallocAsync" not in msg:
                raise
            global _WARNED_ASYNC_ALLOC
            if not _WARNED_ASYNC_ALLOC:
                _WARNED_ASYNC_ALLOC = True
                logger.warning(
                    "CUDA IPC export failed (%s); falling back to a host MessagePack "
                    "copy. ComfyUI's default cudaMallocAsync pool cannot export "
                    "IPC handles.",
                    exc,
                )
    return value


def _map_tree(value: Any, fn, copy_dataclasses: bool) -> Any:
    replaced = fn(value)
    if replaced is not value:
        return replaced
    if isinstance(value, list):
        return [_map_tree(item, fn, copy_dataclasses) for item in value]
    if isinstance(value, tuple):
        return tuple(_map_tree(item, fn, copy_dataclasses) for item in value)
    if isinstance(value, dict):
        return {
            key: _map_tree(item, fn, copy_dataclasses) for key, item in value.items()
        }
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        if copy_dataclasses:
            value = copy.copy(value)
        for field in dataclasses.fields(value):
            current = getattr(value, field.name, None)
            updated = _map_tree(current, fn, copy_dataclasses)
            if updated is not current:
                setattr(value, field.name, updated)
        return value
    return value


_SEP = "\x1f"


def detach_cuda_tensors(value: Any) -> tuple[Any, dict[str, torch.Tensor]]:
    """Copy the tree, replace CUDA tensors with ``None``, collect them by path."""
    tensors: dict[str, torch.Tensor] = {}
    skeleton = _detach(value, "", tensors)
    return skeleton, tensors


def attach_cuda_tensors(
    value: Any,
    tensors: dict[str, torch.Tensor],
    device: torch.device | None = None,
) -> Any:
    """Put detached CUDA tensors back onto the skeleton."""
    if device is not None:
        moved: dict[str, torch.Tensor] = {}
        for key, tensor in tensors.items():
            moved[key] = (
                tensor
                if tensor.device == device
                else tensor.to(device, non_blocking=True)
            )
        tensors = moved
    return _attach(value, "", tensors)


def _join(prefix: str, part: str) -> str:
    return part if not prefix else f"{prefix}{_SEP}{part}"


def _detach(value: Any, prefix: str, tensors: dict[str, torch.Tensor]) -> Any:
    if isinstance(value, torch.Tensor) and value.is_cuda:
        tensors[prefix] = value
        return None
    if isinstance(value, list):
        return [
            _detach(item, _join(prefix, str(i)), tensors)
            for i, item in enumerate(value)
        ]
    if isinstance(value, tuple):
        return tuple(
            _detach(item, _join(prefix, str(i)), tensors)
            for i, item in enumerate(value)
        )
    if isinstance(value, dict):
        return {
            key: _detach(item, _join(prefix, str(key)), tensors)
            for key, item in value.items()
        }
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        value = copy.copy(value)
        for field in dataclasses.fields(value):
            current = getattr(value, field.name, None)
            updated = _detach(current, _join(prefix, field.name), tensors)
            if updated is not current:
                setattr(value, field.name, updated)
        return value
    return value


def _attach(value: Any, prefix: str, tensors: dict[str, torch.Tensor]) -> Any:
    if prefix in tensors:
        return tensors[prefix]
    if isinstance(value, list):
        return [
            _attach(item, _join(prefix, str(i)), tensors)
            for i, item in enumerate(value)
        ]
    if isinstance(value, tuple):
        return tuple(
            _attach(item, _join(prefix, str(i)), tensors)
            for i, item in enumerate(value)
        )
    if isinstance(value, dict):
        return {
            key: _attach(item, _join(prefix, str(key)), tensors)
            for key, item in value.items()
        }
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        for field in dataclasses.fields(value):
            current = getattr(value, field.name, None)
            updated = _attach(current, _join(prefix, field.name), tensors)
            if updated is not current:
                setattr(value, field.name, updated)
        return value
    return value
