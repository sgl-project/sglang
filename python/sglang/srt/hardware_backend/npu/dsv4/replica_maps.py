"""Compact dynamic EPLB tables for captured V4.1 Top-6 routing."""

from typing import Optional

import numpy as np
import torch

from sglang.srt.eplb.expert_location import (
    ExpertLocationMetadata,
    get_global_expert_location_metadata,
)


def _pack_layers(
    location: ExpertLocationMetadata, layers: slice
) -> Optional[torch.Tensor]:
    """Pack ordered prefixes, not the inverse map: locality can prune replicas.

    The inverse map bounds the fan-out before pruning, so the trailing
    capacity padding need not be scanned at each placement update.
    """
    dense = location.logical_to_all_physical_map_cpu[layers].numpy()
    depth, experts, capacity = dense.shape
    inverse = location.physical_to_logical_map_cpu[layers].numpy()
    if inverse.min() < 0 or inverse.max() >= experts:
        return None
    keys = inverse + np.arange(depth)[:, None] * experts
    fanout = np.bincount(keys.ravel()).max()
    if fanout >= capacity or (dense[:, :, fanout] != -1).any():
        return None
    dense = dense[:, :, :fanout]
    valid = dense != -1
    if not valid[:, :, 0].all() or (valid[:, :, 1:] > valid[:, :, :-1]).any():
        return None
    counts = valid.sum(axis=2, dtype=np.int32)
    sizes = counts.sum(axis=1)
    live = location.num_physical_experts
    if (sizes > live).any():
        return None
    values = dense[valid]
    if values.min() < 0 or values.max() >= live:
        return None
    packed = np.zeros((depth, experts + capacity), dtype=np.int32)
    np.cumsum(counts[:, :-1], axis=1, out=packed[:, 1:experts])
    entries = packed[:, experts:]
    entries[np.arange(capacity) < sizes[:, None]] = values
    return torch.from_numpy(packed)


class _ReplicaMaps:
    def __init__(self, layers: torch.Tensor):
        self.layers = layers

    @torch.inference_mode()
    def refresh(
        self, location: ExpertLocationMetadata, layer_ids: Optional[list[int]]
    ) -> None:
        """Refresh the changed span from the merged CPU mirror with one transfer."""
        if layer_ids is not None and not layer_ids:
            return
        span = (
            slice(None)
            if layer_ids is None
            else slice(min(layer_ids), max(layer_ids) + 1)
        )
        packed = _pack_layers(location, span)
        if packed is None:
            raise ValueError("Invalid dynamic replica table after expert placement")
        self.layers[span].copy_(packed, non_blocking=True)


def _same_view(view: torch.Tensor, source: torch.Tensor) -> bool:
    return (
        view.device == source.device
        and view.dtype == source.dtype
        and view.shape == source.shape
        and view.stride() == source.stride()
        and view.data_ptr() == source.data_ptr()
    )


def compact_replica_map(
    mapping: torch.Tensor, replicas: torch.Tensor, layer_id: int, physical: int
) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
    """Only cache views whose owner will refresh them after every placement change."""
    if not (
        mapping.shape[0] == 384
        and 384 <= physical <= mapping.shape[1] <= 512
        and mapping.shape[1] % 8 == 0
    ):
        return None
    location = get_global_expert_location_metadata()
    if (
        location is None
        or not 0 <= layer_id < location.num_layers
        or physical != location.num_physical_experts
        or not _same_view(mapping, location.logical_to_all_physical_map[layer_id])
        or not _same_view(
            replicas, location.logical_to_all_physical_map_num_valid[layer_id]
        )
    ):
        return None
    cache = location.dispatch_cache
    if cache is None:
        if torch.get_device_module(mapping.device).is_current_stream_capturing():
            return None
        packed = _pack_layers(location, slice(None))
        if packed is None:
            return None
        cache = location.dispatch_cache = _ReplicaMaps(packed.to(mapping.device))
    elif not isinstance(cache, _ReplicaMaps):
        return None
    data = cache.layers[layer_id]
    return data[384:], data[:384]
