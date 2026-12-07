"""A TreeCore emits CacheActions through the TreeCoreInterface to guide
Controller behavior.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import msgspec

from sglang.srt.mem_cache.unified_cache.component_type import ComponentType

if TYPE_CHECKING:
    import torch

    from sglang.srt.mem_cache.unified_cache.unified_tree_core_interface import NodeId


class RotatedKVSlots(msgspec.Struct, frozen=True):
    """Device KV slots of one chain under logical-page KV sharding: a
    page-aligned run whose page k is owned by class
    ``(rotation_phase + k) % shard_size``. Freeing them types each page's
    owner on the host instead of reading the slots back."""

    indices: torch.Tensor
    rotation_phase: int


def device_kv_slots(
    indices: torch.Tensor, rotation_phase: Optional[int]
) -> torch.Tensor | RotatedKVSlots:
    """Tag a page-aligned run of device KV slots with the rotation phase of its
    first page; without sharding (None) keep the bare tensor."""
    if rotation_phase is None:
        return indices
    return RotatedKVSlots(indices, rotation_phase)


def unpack_device_kv_slots(
    item: torch.Tensor | RotatedKVSlots,
) -> tuple[torch.Tensor, Optional[int]]:
    """The slots of a device free item and their rotation phase (None untagged)."""
    if isinstance(item, RotatedKVSlots):
        return item.indices, item.rotation_phase
    return item, None


class FreeDeviceKV(msgspec.Struct, frozen=True):
    """Free unreferenced device KV slots (a SWA-aware combined free)."""

    indices: list[torch.Tensor | RotatedKVSlots]


class FreeDeviceKVFullOnly(msgspec.Struct, frozen=True):
    """Free the full side only, for a tombstoned node whose SWA peers are gone;
    FreeDeviceKV would release the SWA side twice."""

    indices: list[torch.Tensor]
    # Whether the slots were a tree node's value rather than the inserting request's.
    tree_owned: bool = False


class ComponentAction(msgspec.Struct, frozen=True):
    """Base for component-routed actions; the cache dispatches each one to
    ``component_type``'s class-level ``apply_component_action``; every subclass
    declares its ``component_type`` field."""


class UpdatePendingBackupOnNodeSplit(ComponentAction, frozen=True):
    """Update pending backups for the prefix and child produced by a split.

    The cache first relocates write-through/linker publication lists when
    ``ack_id`` is present, then routes this same action once to FULL for
    component-owned buffer-write dependencies. Buffer-only splits may have
    no tree acknowledgment.
    """

    ack_id: int | None
    old_node_id: NodeId
    new_node_id: NodeId
    new_child_node_id: NodeId
    component_type: ComponentType = ComponentType.FULL


class FreeComponentDeviceSlot(ComponentAction, frozen=True):
    """Free only the given ``component_type``'s device KV slots."""

    indices: list[torch.Tensor | RotatedKVSlots]
    component_type: ComponentType


class FreeComponentHostSlot(ComponentAction, frozen=True):
    """Free the given ``component_type``'s host KV pages."""

    host_indices: list[torch.Tensor]
    component_type: ComponentType


class BackupKV(msgspec.Struct, frozen=True):
    """Back up node_ids device->host in order, stopping at the first failure; write-through
    ids form a contiguous root-first parent chain (each id's parent precedes it), write-back
    actions carry a single eviction victim."""

    node_ids: list[NodeId]


class MambaEvictExcessPathStates(ComponentAction, frozen=True):
    """Per-path Mamba state-cap eviction from the tail's root path; applied at
    the insert's commit barrier, after the walk-time backups whose
    write-through locks shield the backed-up chain."""

    tail_node_id: NodeId
    component_type: ComponentType = ComponentType.MAMBA


class RebuildFullToSWAMapping(ComponentAction, frozen=True):
    """Rebuild the SWA allocator's full->swa index mapping for loaded chunks."""

    full_indices: list[torch.Tensor]
    swa_indices: list[torch.Tensor]
    component_type: ComponentType = ComponentType.SWA


class RecoverSWAWithLockedFull(ComponentAction, frozen=True):
    """Recover an SWA tombstone whose full is locked: keep the locked full, remap it
    onto the incoming full's SWA translation, and free only the incoming full."""

    node_id: NodeId
    kept_full: torch.Tensor
    incoming_full: torch.Tensor
    component_type: ComponentType = ComponentType.SWA


class RecoverEvictedSWA(ComponentAction, frozen=True):
    """Recover evicted SWA on kept Full IDs by moving the incoming SWA mapping,
    leaving Full cleanup and tree publication to the caller."""

    component_type: ComponentType
    kept_full: torch.Tensor
    incoming_full: torch.Tensor


class SWARebuild(ComponentAction, frozen=True):
    """Rebuild a node's SWA value by translating its source full value, then store it."""

    node_id: NodeId
    source_value: torch.Tensor
    component_type: ComponentType = ComponentType.SWA


# The cache handles these directly; split updates also reach their component.
CacheAction = (
    UpdatePendingBackupOnNodeSplit | FreeDeviceKV | FreeDeviceKVFullOnly | BackupKV
)
