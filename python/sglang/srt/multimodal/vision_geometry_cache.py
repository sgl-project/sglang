# Copyright 2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Byte- and entry-bounded LRU cache for invariant vision encoder geometry."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import fields, is_dataclass
from typing import Any, Hashable, Optional, Protocol, runtime_checkable

import torch

# hard GPU memory upper bounds per vision encoder instance
DEFAULT_VISION_GEOMETRY_CACHE_MAX_BYTES = 32 * 1024 * 1024
DEFAULT_VISION_GEOMETRY_CACHE_MAX_ENTRIES = 16
# reject oversized one-off grids (e.g. long videos) so hot image layouts stay resident
DEFAULT_VISION_GEOMETRY_CACHE_MAX_ENTRY_BYTES = 16 * 1024 * 1024


@runtime_checkable
class VisionGeometryCacheOwner(Protocol):
    def clear_geometry_cache(self) -> None: ...


def clear_vision_geometry_caches(model: torch.nn.Module) -> None:
    """clear bounded vision geometry caches on model and any composed submodules"""
    for module in model.modules():
        if isinstance(module, VisionGeometryCacheOwner):
            module.clear_geometry_cache()


def tensor_version_token(
    tensor: torch.Tensor,
) -> tuple[int, Optional[int], torch.dtype, torch.device, tuple[int, ...]]:
    """identity and mutation token for a tensor; skips _version on inference tensors"""
    version = None if tensor.is_inference() else int(tensor._version)
    return (
        tensor.data_ptr(),
        version,
        tensor.dtype,
        tensor.device,
        tuple(tensor.shape),
    )


def _collect_tensor_storage_bytes(
    value: Any,
    seen_storages: set[tuple[torch.device, int]],
) -> int:
    if isinstance(value, torch.Tensor):
        if value.numel() == 0:
            return 0
        storage = value.untyped_storage()
        storage_key = (value.device, storage.data_ptr())
        if storage_key in seen_storages:
            return 0
        seen_storages.add(storage_key)
        return int(storage.nbytes())
    if isinstance(value, (tuple, list)):
        return sum(_collect_tensor_storage_bytes(item, seen_storages) for item in value)
    if isinstance(value, dict):
        return sum(
            _collect_tensor_storage_bytes(item, seen_storages)
            for item in value.values()
        )
    if is_dataclass(value) and not isinstance(value, type):
        return sum(
            _collect_tensor_storage_bytes(value.__dict__[f.name], seen_storages)
            for f in fields(value)
        )
    return 0


def estimate_tensor_bytes(value: Any) -> int:
    """sum retained backing storage bytes across all tensors inside value"""
    return _collect_tensor_storage_bytes(value, set())


class BoundedVisionGeometryCache:
    """Byte- and entry-bounded LRU cache for immutable vision geometry tensors.

    Enforces three hard bounds at all times:
    1. ``total_bytes <= max_bytes``
    2. ``len(cache) <= max_entries``
    3. Entries larger than ``max_entry_bytes`` are skipped without evicting
       existing entries.

    Any change to ``generation_token`` clears the entire cache immediately so
    stale weight generations are never retained in device memory.
    """

    def __init__(
        self,
        *,
        max_bytes: int = DEFAULT_VISION_GEOMETRY_CACHE_MAX_BYTES,
        max_entries: int = DEFAULT_VISION_GEOMETRY_CACHE_MAX_ENTRIES,
        max_entry_bytes: int = DEFAULT_VISION_GEOMETRY_CACHE_MAX_ENTRY_BYTES,
    ) -> None:
        self.max_bytes = max_bytes
        self.max_entries = max_entries
        self.max_entry_bytes = min(max_entry_bytes, max_bytes)
        self._entries: OrderedDict[Hashable, tuple[Any, int]] = OrderedDict()
        self._total_bytes: int = 0
        self._generation_token: Optional[Hashable] = None

    @property
    def total_bytes(self) -> int:
        return self._total_bytes

    def __len__(self) -> int:
        return len(self._entries)

    def __contains__(self, key: Hashable) -> bool:
        return key in self._entries

    def clear(self) -> None:
        self._entries.clear()
        self._total_bytes = 0

    def _sync_generation(self, generation_token: Hashable) -> None:
        if generation_token != self._generation_token:
            self.clear()
            self._generation_token = generation_token

    def get(
        self,
        key: Hashable,
        *,
        generation_token: Hashable = None,
    ) -> Optional[Any]:
        self._sync_generation(generation_token)
        entry = self._entries.get(key)
        if entry is None:
            return None
        self._entries.move_to_end(key)
        return entry[0]

    def put(
        self,
        key: Hashable,
        value: Any,
        *,
        generation_token: Hashable = None,
    ) -> bool:
        self._sync_generation(generation_token)
        nbytes = estimate_tensor_bytes(value)
        if (
            self.max_entries <= 0
            or self.max_bytes <= 0
            or nbytes > self.max_entry_bytes
            or nbytes > self.max_bytes
        ):
            return False

        existing = self._entries.pop(key, None)
        if existing is not None:
            self._total_bytes -= existing[1]

        while self._entries and (
            len(self._entries) >= self.max_entries
            or self._total_bytes + nbytes > self.max_bytes
        ):
            _, (_, evicted_bytes) = self._entries.popitem(last=False)
            self._total_bytes -= evicted_bytes

        self._entries[key] = (value, nbytes)
        self._total_bytes += nbytes
        return True
