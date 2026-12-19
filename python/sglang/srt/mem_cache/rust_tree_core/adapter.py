"""The Rust TreeCore adapter: satisfies ``UnifiedTreeCoreInterface`` over the
``mem_cache`` extension's ``RustUnifiedTreeCoreBinding``."""

from __future__ import annotations

import sys
from array import array
from collections import OrderedDict
from typing import TYPE_CHECKING, Callable, Mapping, Optional, Sequence

import msgspec
import torch

from sglang.srt.disaggregation.kv_events import (
    AllBlocksCleared,
    BlockRemoved,
    BlockStored,
    StorageMedium,
    _is_bidir_extra_key,
    kv_event_namespace_seed,
    namespaced_block_hash,
)
from sglang.srt.environ import envs
from sglang.srt.mem_cache.base_prefix_cache import (
    DecLockRefParams,
    DecLockRefResult,
    IncLockRefResult,
    InsertParams,
    InsertResult,
    MatchPrefixParams,
    MatchResult,
)
from sglang.srt.mem_cache.events import (
    KVCacheEventRecorder,
    KvEventLoraNames,
    mm_routing_spans,
    slice_mm_routing_spans,
)
from sglang.srt.mem_cache.evict_policy import StateCostStrategy
from sglang.srt.mem_cache.hicache_storage import PoolHitPolicy, PoolName, PoolTransfer
from sglang.srt.mem_cache.kv.plan import TREE_STATE, TREE_WINDOW
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.rust_tree_core.extension import bindings
from sglang.srt.mem_cache.unified_cache.cache_action import (
    BackupKV,
    FreeComponentDeviceSlot,
    FreeComponentHostSlot,
    FreeDeviceKV,
    FreeDeviceKVFullOnly,
    MambaEvictExcessPathStates,
    RebuildFullToSWAMapping,
    RecoverSWAWithLockedFull,
    SWARebuild,
    UpdatePendingBackupOnNodeSplit,
)
from sglang.srt.mem_cache.unified_cache.component_type import (
    BASE_COMPONENT_TYPE,
    ComponentType,
    tree_slot_ids,
)
from sglang.srt.mem_cache.unified_cache.components import CacheTransferPhase
from sglang.srt.mem_cache.unified_cache.tree_core_registry import (
    NATIVE_FAMILY_IDS,
    non_native_slots,
    several_window_slots,
)
from sglang.srt.mem_cache.unified_cache.unified_tree_core import StorageBackupSpec
from sglang.srt.mem_cache.unified_cache.unified_tree_core_interface import (
    BufferBackupSnapshot,
    BufferBackupState,
    DecSwaLockOnlyResult,
    DemoteResult,
    DriveHostEvictionResult,
    DropSubtreeNoHostResult,
    EvictDeviceLeafResult,
    EvictDeviceNextNodeResult,
    InsertStepResult,
    NodeId,
    RadixCacheWalkResult,
    TreePathNodeInfo,
    UnifiedTreeCoreInterface,
    uses_joint_lru,
)
from sglang.srt.mem_cache.utils import (
    get_eviction_strategy,
)
from sglang.srt.multimodal.cache.prefix_identity import MediaPrefixIdentity
from sglang.srt.runtime_context import get_exec
from sglang.srt.utils import assert_int64_array

if TYPE_CHECKING:
    from sglang.srt.managers.req import Req
    from sglang.srt.mem_cache.cache_init_params import CacheInitParams
    from sglang.srt.mem_cache.hicache_storage import PoolTransferResult
    from sglang.srt.mem_cache.unified_cache.cache_action import (
        CacheAction,
        ComponentAction,
    )
    from sglang.srt.mem_cache.unified_cache.unified_tree_core import UnifiedTreeNode


def _tlru_float_config(native_bindings, threshold, next_prompt_estimate):
    """Pass numeric values without changing Python's integer/float distinction."""
    if not all(
        isinstance(value, (int, float)) for value in (threshold, next_prompt_estimate)
    ):
        raise TypeError("T-LRU parameters must be integer or floating-point numbers")
    threshold = float(threshold)
    if isinstance(next_prompt_estimate, int):
        return native_bindings.TlruFloatConfig(
            threshold, 0.0, integer_estimate=next_prompt_estimate
        )
    return native_bindings.TlruFloatConfig(threshold, float(next_prompt_estimate))


def _radix_key_buffer(key: RadixKey) -> array | memoryview:
    """The key's token ids honoring `limit`, a zero-copy memoryview when capped;
    the same for a bigram key, since the binding derives its own atoms."""
    token_ids = key.token_ids
    assert_int64_array(token_ids, "tree key token ids")
    n = len(token_ids) if key.limit is None else min(key.limit, len(token_ids))
    return token_ids if n == len(token_ids) else memoryview(token_ids)[:n]


_BLOCK_ROUTING_SPAN_CAPACITY = 1 << 18


def _resolve_rust_routing_spans(
    block_hashes: Sequence[int],
    token_ids,
    block_size: int,
    medium: StorageMedium,
    occurrence_spans: tuple[tuple[int, int, str], ...],
    block_routing_spans: Optional[OrderedDict[int, list[tuple[int, int, str]]]],
    block_mediums: Optional[dict[int, set[StorageMedium]]] = None,
):
    if occurrence_spans:
        spans = mm_routing_spans(
            token_ids,
            block_size,
            len(block_hashes),
            occurrence_spans=occurrence_spans,
        )
        if spans is not None and block_routing_spans is not None:
            for block_hash, block_span in zip(block_hashes, spans):
                if block_span:
                    block_routing_spans[block_hash] = block_span
                    block_routing_spans.move_to_end(block_hash)
                    if block_mediums is not None:
                        block_mediums.setdefault(block_hash, set()).add(medium)
                    if len(block_routing_spans) > _BLOCK_ROUTING_SPAN_CAPACITY:
                        evicted_hash, _ = block_routing_spans.popitem(last=False)
                        if block_mediums is not None:
                            block_mediums.pop(evicted_hash, None)
        return spans
    # Preserve cached spans for blocks still live on another resident tier
    # (first-label-wins across GPU/CPU); eviction from the last tier clears them.
    if block_routing_spans and any(h in block_routing_spans for h in block_hashes):
        per_block = []
        any_span = False
        for idx, block_hash in enumerate(block_hashes):
            cached = block_routing_spans.get(block_hash)
            if cached is not None:
                if block_mediums is not None:
                    block_mediums.setdefault(block_hash, set()).add(medium)
                per_block.append(cached)
                any_span = True
            else:
                block_tokens = token_ids[idx * block_size : (idx + 1) * block_size]
                fallback = mm_routing_spans(block_tokens, block_size, 1)
                block_span = fallback[0] if fallback else []
                per_block.append(block_span)
                any_span = any_span or bool(block_span)
        return per_block if any_span else None
    return mm_routing_spans(token_ids, block_size, len(block_hashes))


def _kv_event_from_tagged(
    event: tuple,
    lora_names: KvEventLoraNames,
    dynamo_format: bool = False,
    *,
    routing_spans: bool = True,
    occurrence_spans: tuple[tuple[int, int, str], ...] = (),
    block_routing_spans: Optional[OrderedDict[int, list[tuple[int, int, str]]]] = None,
    block_mediums: Optional[dict[int, set[StorageMedium]]] = None,
):
    """Build the Python KV cache event for one of the binding's tagged tuples.

    Rust hashes are LoRA-agnostic; extra_key selects the LoRA
    namespace, applied here as in KVCacheEventRecorder.
    """
    tag = event[0]
    if tag == "block_stored":
        lora_name = (
            lora_names.resolve(event[8]) if dynamo_format else lora_names.get(event[8])
        )
        seed = (
            kv_event_namespace_seed(extra_key=event[8], cache_salt=None)
            if not dynamo_format
            and (lora_name is not None or _is_bidir_extra_key(event[8]))
            else None
        )
        parent = event[2]
        block_hashes = [namespaced_block_hash(h, namespace_seed=seed) for h in event[1]]
        medium = StorageMedium(event[5])
        return BlockStored(
            block_hashes=block_hashes,
            parent_block_hash=(
                None
                if parent is None
                else namespaced_block_hash(parent, namespace_seed=seed)
            ),
            token_ids=event[3],
            block_size=event[4],
            lora_id=None,
            medium=medium,
            cache_salt=event[6],
            request_cache_salt=(
                event[9] if dynamo_format and event[10] else msgspec.UNSET
            ),
            session_id=event[7],
            lora_name=lora_name,
            mm_routing_spans=(
                _resolve_rust_routing_spans(
                    block_hashes,
                    event[3],
                    event[4],
                    medium,
                    occurrence_spans,
                    block_routing_spans,
                    block_mediums,
                )
                if dynamo_format and routing_spans
                else None
            ),
        )
    if tag == "block_removed":
        seed = (
            kv_event_namespace_seed(extra_key=event[3], cache_salt=None)
            if not dynamo_format
            and (lora_names.get(event[3]) is not None or _is_bidir_extra_key(event[3]))
            else None
        )
        block_hashes = [namespaced_block_hash(h, namespace_seed=seed) for h in event[1]]
        medium = StorageMedium(event[2])
        if block_routing_spans is not None and block_mediums is not None:
            for block_hash in block_hashes:
                mediums = block_mediums.get(block_hash)
                if mediums is not None:
                    mediums.discard(medium)
                    if not mediums:
                        block_mediums.pop(block_hash, None)
                        block_routing_spans.pop(block_hash, None)
        return BlockRemoved(
            block_hashes=block_hashes,
            medium=medium,
        )
    if tag == "all_blocks_cleared":
        if block_routing_spans is not None:
            block_routing_spans.clear()
        if block_mediums is not None:
            block_mediums.clear()
        return AllBlocksCleared()
    raise ValueError(f"unknown kv event tag: {tag}")


class _CoreIds:
    """The tree's slot ids and the ids the native core stores them by: the core
    keeps one slot per family, by that family's own id, whatever id the tree
    gives the slot."""

    def __init__(self, tree_slots):
        slot_ids = tree_slot_ids(tree_slots)
        self._to_core = {
            slot_ids[slot.component]: int(NATIVE_FAMILY_IDS[slot.family])
            for slot in tree_slots
        }
        self._to_tree = {core: tree for tree, core in self._to_core.items()}
        self.window: Optional[ComponentType] = self._to_tree.get(
            int(NATIVE_FAMILY_IDS[TREE_WINDOW])
        )

    def core(self, component_type: ComponentType) -> int:
        """The core's id for a tree slot. A component the tree does not keep
        passes through as is, for the core to refuse in its own terms."""
        return self._to_core.get(component_type, int(component_type))

    def tree(self, core_id: int) -> ComponentType:
        tree_id = self._to_tree.get(int(core_id))
        return ComponentType(core_id) if tree_id is None else tree_id


def _cache_action_from_tagged(action: tuple, ids: _CoreIds) -> CacheAction:
    """Build the Python CacheAction for one of the binding's tagged tuples."""
    tag = action[0]
    if tag == "free_device_kv":
        return FreeDeviceKV(indices=list(action[1]))
    if tag == "free_device_kv_full_only":
        return FreeDeviceKVFullOnly(indices=list(action[1]), tree_owned=action[2])
    if tag == "backup_kv":
        return BackupKV(node_ids=list(action[1]))
    if tag == "mamba_evict_excess_path_states":
        return MambaEvictExcessPathStates(tail_node_id=action[1])
    if tag == "update_pending_backup_on_node_split":
        return UpdatePendingBackupOnNodeSplit(
            ack_id=action[1],
            old_node_id=action[2],
            new_node_id=action[3],
            new_child_node_id=action[4],
        )
    if tag == "free_component_device_slot":
        return FreeComponentDeviceSlot(
            component_type=ids.tree(action[1]), indices=list(action[2])
        )
    if tag == "free_component_host_slot":
        return FreeComponentHostSlot(
            component_type=ids.tree(action[1]), host_indices=list(action[2])
        )
    if tag == "rebuild_full_to_swa_mapping":
        return RebuildFullToSWAMapping(
            full_indices=list(action[1]),
            swa_indices=list(action[2]),
            component_type=ids.window,
        )
    if tag == "recover_swa_with_locked_full":
        return RecoverSWAWithLockedFull(
            node_id=action[1],
            kept_full=action[2],
            incoming_full=action[3],
            component_type=ids.window,
        )
    if tag == "swa_rebuild":
        return SWARebuild(
            node_id=action[1], source_value=action[2], component_type=ids.window
        )
    raise ValueError(f"unknown cache action tag: {tag}")


def _cache_actions_from_tagged(
    actions: Sequence[tuple], ids: _CoreIds
) -> list[CacheAction]:
    """Build the Python CacheActions for the binding's tagged tuples, in order."""
    return [_cache_action_from_tagged(action, ids) for action in actions]


def _inc_lock_ref_result_from_binding(result, ids: _CoreIds) -> IncLockRefResult:
    return IncLockRefResult(
        delta=result.delta,
        node_id=result.node_id,
        skipped_lock_components=tuple(
            ids.tree(ct) for ct in result.skipped_lock_components
        ),
        component_lock_uuids={
            ids.tree(ct): uuid for ct, uuid in result.component_lock_uuids.items()
        },
        component_host_lock_uuids={
            ids.tree(ct): uuid for ct, uuid in result.component_host_lock_uuids.items()
        },
    )


def _dec_lock_ref_params_to_binding(
    bindings_module, params: DecLockRefParams, ids: _CoreIds
):
    """Use the owning module's type for both production and inspection bindings."""
    return bindings_module.DecLockRefParamsBinding(
        node_id=params.node_id,
        skipped_lock_components=[ids.core(ct) for ct in params.skipped_lock_components],
        component_lock_uuids={
            ids.core(ct): uuid for ct, uuid in params.component_lock_uuids.items()
        },
        component_host_lock_uuids={
            ids.core(ct): uuid for ct, uuid in params.component_host_lock_uuids.items()
        },
    )


def _transfer_to_binding(
    transfer: PoolTransfer, names: Mapping[str, str] = {}
) -> tuple:
    """The binding's (name, host_indices, device_indices, nodes_to_load, keys,
    hit_policy) tuple; ``names`` renames host pools to the core's names."""
    name = str(transfer.name)
    return (
        names.get(name, name),
        transfer.host_indices,
        transfer.device_indices,
        transfer.nodes_to_load,
        transfer.keys,
        transfer.hit_policy.value,
    )


def _transfer_from_binding(
    transfer: tuple, names: Mapping[str, str] = {}
) -> PoolTransfer:
    """Build the Python PoolTransfer for one of the binding's transfer tuples;
    ``names`` renames the core's host pools to the cache's."""
    name, host_indices, device_indices, nodes_to_load, keys, hit_policy = transfer
    return PoolTransfer(
        name=names.get(name) or name,
        host_indices=host_indices,
        device_indices=device_indices,
        keys=keys,
        hit_policy=PoolHitPolicy(hit_policy),
        nodes_to_load=nodes_to_load,
    )


def _pool_hits_to_core(
    hits: Mapping[str, int], names: Mapping[str, str]
) -> dict[str, int]:
    """Rekey per-pool hit pages by the core's pool names; a renamed pool's count
    wins over any entry already under its core name, in either order."""
    out: dict[str, int] = {}
    renamed: set[str] = set()
    for name, pages in hits.items():
        core = names.get(str(name))
        if core is not None:
            out[core] = pages
            renamed.add(core)
        elif str(name) not in renamed:
            out[str(name)] = pages
    return out


def _comp_xfers_to_binding(
    comp_xfers: dict[ComponentType, list[PoolTransfer]],
    ids: _CoreIds,
    names: Mapping[str, str] = {},
) -> dict[int, list[tuple]]:
    """Rekey per-component transfers by the core's ids."""
    return {
        ids.core(ct): [_transfer_to_binding(x, names) for x in xfers]
        for ct, xfers in comp_xfers.items()
    }


def _comp_xfers_from_binding(
    comp_xfers: dict[int, list[tuple]], ids: _CoreIds, names: Mapping[str, str] = {}
) -> dict[ComponentType, list[PoolTransfer]]:
    """Rekey the binding's per-component transfer tuples by the tree's ids."""
    return {
        ids.tree(ct): [_transfer_from_binding(x, names) for x in xfers]
        for ct, xfers in comp_xfers.items()
    }


def _tracker_to_binding(
    tracker: dict[ComponentType, int], ids: _CoreIds
) -> dict[int, int]:
    """Rekey a tree-id tracker by the core's ids."""
    return {ids.core(component): freed for component, freed in tracker.items()}


class _RustKVCacheEventRecorder(KVCacheEventRecorder):
    """Expose the Rust event queue through the Python recorder interface.

    The tree's own placement events come from the Rust queue. The Python
    queue carries only what the cache enqueues itself (a storage backend's
    residency events) and drains after the Rust events.
    """

    def __init__(
        self,
        binding,
        enabled: bool,
        page_size: int,
        lora_names: KvEventLoraNames,
        dynamo_format: bool = False,
        *,
        track_mm_routing_spans: bool = True,
    ):
        self._binding = binding
        self._native_events: list = []
        self._block_routing_spans: OrderedDict[int, list[tuple[int, int, str]]] = (
            OrderedDict()
        )
        self._block_mediums: dict[int, set[StorageMedium]] = {}
        # End token depth (from root) and resident tiers for stored block hashes
        # (populated only on trees that can publish Dynamo MM routing spans).
        self._track_mm_routing_spans = (
            enabled and dynamo_format and track_mm_routing_spans
        )
        self._block_depth: OrderedDict[int, int] = OrderedDict()
        self._block_depth_mediums: dict[int, set[StorageMedium]] = {}
        super().__init__(
            enabled=enabled,
            page_size=page_size,
            dynamo_format=dynamo_format,
            lora_names=lora_names,
        )

    def clear_routing_spans(self) -> None:
        self._block_routing_spans.clear()
        self._block_mediums.clear()
        self._block_depth.clear()
        self._block_depth_mediums.clear()

    def _record_block_depths(
        self,
        block_hashes: Sequence[int],
        start_depth: int,
        block_size: int,
        medium: StorageMedium,
    ) -> None:
        if not self._track_mm_routing_spans or block_size <= 0:
            return
        for i, block_hash in enumerate(block_hashes):
            self._block_depth[block_hash] = start_depth + (i + 1) * block_size
            self._block_depth.move_to_end(block_hash)
            mediums = self._block_depth_mediums.get(block_hash)
            if mediums is None:
                self._block_depth_mediums[block_hash] = {medium}
            else:
                mediums.add(medium)
            if len(self._block_depth) > _BLOCK_ROUTING_SPAN_CAPACITY:
                evicted_hash, _ = self._block_depth.popitem(last=False)
                self._block_depth_mediums.pop(evicted_hash, None)

    def _prune_block_depths(self, event: tuple) -> None:
        if not self._track_mm_routing_spans:
            return
        tag = event[0]
        if tag == "block_removed":
            medium = StorageMedium(event[2])
            for block_hash in event[1]:
                mediums = self._block_depth_mediums.get(block_hash)
                if mediums is not None:
                    mediums.discard(medium)
                    if not mediums:
                        self._block_depth_mediums.pop(block_hash, None)
                        self._block_depth.pop(block_hash, None)
        elif tag == "all_blocks_cleared":
            self._block_depth.clear()
            self._block_depth_mediums.clear()

    def drain_native(
        self,
        *,
        occurrence_key: Optional[RadixKey] = None,
        first_offset: Optional[int] = None,
        terminal_end_offset: Optional[int] = None,
        relative_to_parent: bool = False,
    ) -> None:
        tagged = self._binding.take_events()
        if not tagged:
            return
        if occurrence_key is None:
            for event in tagged:
                if self._track_mm_routing_spans and event[0] == "block_stored":
                    parent = event[2]
                    start_depth = 0 if parent is None else self._block_depth.get(parent)
                    if start_depth is not None:
                        self._record_block_depths(
                            event[1], start_depth, event[4], StorageMedium(event[5])
                        )
                else:
                    self._prune_block_depths(event)
                self._native_events.append(
                    _kv_event_from_tagged(
                        event,
                        self.lora_names,
                        self.dynamo_format,
                        block_routing_spans=self._block_routing_spans,
                        block_mediums=self._block_mediums,
                    )
                )
            return

        last_stored_idx = -1
        first_stored_idx = -1
        for idx, event in enumerate(tagged):
            if event[0] == "block_stored":
                if first_stored_idx < 0:
                    first_stored_idx = idx
                last_stored_idx = idx

        base_depth: Optional[int] = 0
        if relative_to_parent:
            base_depth = None
            if first_stored_idx >= 0 and first_offset is not None:
                first_parent = tagged[first_stored_idx][2]
                if first_parent is None:
                    base_depth = 0
                elif first_parent in self._block_depth:
                    base_depth = self._block_depth[first_parent] - first_offset
            elif first_stored_idx >= 0 and tagged[first_stored_idx][2] is None:
                base_depth = 0

        key_spans = occurrence_key.mm_routing_spans
        batch_end_offsets: dict[int, int] = {}
        for idx, event in enumerate(tagged):
            occ = ()
            if event[0] == "block_stored":
                parent = event[2]
                event_len = len(event[3])
                offset: Optional[int] = None
                if parent is None:
                    offset = 0
                elif base_depth is not None and parent in self._block_depth:
                    offset = self._block_depth[parent] - base_depth
                elif parent in batch_end_offsets:
                    offset = batch_end_offsets[parent]
                elif first_offset is not None and idx == first_stored_idx:
                    offset = first_offset
                elif (
                    terminal_end_offset is not None
                    and idx == last_stored_idx
                    and terminal_end_offset >= event_len
                ):
                    offset = terminal_end_offset - event_len
                if offset is not None:
                    if event[1]:
                        batch_end_offsets[event[1][-1]] = offset + event_len
                    if base_depth is not None:
                        self._record_block_depths(
                            event[1],
                            base_depth + offset,
                            event[4],
                            StorageMedium(event[5]),
                        )
                    elif parent in self._block_depth:
                        self._record_block_depths(
                            event[1],
                            self._block_depth[parent],
                            event[4],
                            StorageMedium(event[5]),
                        )
                    if key_spans:
                        occ = slice_mm_routing_spans(
                            key_spans,
                            offset,
                            offset + event_len,
                        )
                elif parent in self._block_depth:
                    self._record_block_depths(
                        event[1],
                        self._block_depth[parent],
                        event[4],
                        StorageMedium(event[5]),
                    )
            else:
                self._prune_block_depths(event)
            self._native_events.append(
                _kv_event_from_tagged(
                    event,
                    self.lora_names,
                    self.dynamo_format,
                    occurrence_spans=occ,
                    block_routing_spans=self._block_routing_spans,
                    block_mediums=self._block_mediums,
                )
            )

    def record_store(self, node, medium=None, *, session_id=None) -> None:
        raise NotImplementedError("The Rust tree core records placements natively")

    def record_remove(self, node, medium=None) -> None:
        raise NotImplementedError("The Rust tree core records placements natively")

    def record_all_cleared(self) -> None:
        self.drain_native()
        self.clear_routing_spans()
        self._binding.record_all_cleared_event()

    def take(self) -> list:
        self.drain_native()
        events = self._native_events
        self._native_events = []
        events.extend(super().take())
        return events


class RustUnifiedTreeCore(UnifiedTreeCoreInterface):
    """A TreeCore backed by the Rust extension binding."""

    _bindings = bindings
    supports_rotation_base = True
    supports_joint_eviction = True

    def _cache_action_from_tagged(self, action: tuple) -> CacheAction | ComponentAction:
        return _cache_action_from_tagged(action, self._ids)

    def _cache_actions_from_tagged(
        self, actions: Sequence[tuple]
    ) -> list[CacheAction | ComponentAction]:
        return [self._cache_action_from_tagged(action) for action in actions]

    def _insert_step_from_binding(self, step) -> InsertStepResult:
        """Build the interface step for the binding's step (result on the final one)."""
        result = None
        if step.result is not None:
            # A stepped insert delivers all actions through steps, never the result.
            assert not step.result.cache_actions
            result = InsertResult(
                prefix_len=step.result.prefix_len,
                last_device_node=step.result.last_device_node,
                mamba_exist=step.result.mamba_exist,
                swa_branch_inserted=step.result.swa_branch_inserted,
                host_insert_dropped=step.result.host_insert_dropped,
                rotation_tail_declined=step.result.rotation_tail_declined,
                adopted_ranges=(
                    {
                        self._ids.tree(component_type): list(ranges)
                        for component_type, ranges in step.result.adopted_ranges.items()
                    }
                    if step.result.adopted_ranges is not None
                    else None
                ),
            )
        return InsertStepResult(
            actions=self._cache_actions_from_tagged(step.actions), result=result
        )

    def _match_result_from_binding(self, result) -> MatchResult:
        """Build the Python MatchResult for the binding's match result."""
        return MatchResult(
            device_prefix_len=result.device_prefix_len,
            last_device_node=result.last_device_node_id,
            last_host_node=result.last_host_node_id,
            best_match_node=result.best_match_node_id,
            last_visited_node_id=result.last_visited_node_id,
            full_device_match_len=result.full_device_match_len,
            host_hit_length=result.host_hit_length,
            window_host_hit_lengths=(
                {}
                if self._ids.window is None
                else {self._ids.window: result.swa_host_hit_length}
            ),
            swa_branching_seqlen=result.swa_branching_seqlen,
            mamba_host_hit_length=result.mamba_host_hit_length,
            mamba_branching_seqlen=result.mamba_branching_seqlen,
            full_kv_hit_length=result.full_kv_hit_length,
            cache_actions=self._cache_actions_from_tagged(result.cache_actions),
        )

    def _fill_evict_result(self, binding_result, result):
        """Map a binding eviction step into an interface step result; both carry
        this step's deltas, frees, and actions."""
        for component, delta in binding_result.tracker.items():
            result.tracker[self._ids.tree(component)] = delta
        for component, tensors in binding_result.new_device_frees.items():
            result.device_frees[self._ids.tree(component)].extend(tensors)
        for component, tensors in binding_result.new_host_frees.items():
            result.host_frees[self._ids.tree(component)].extend(tensors)
        result.cache_actions.extend(
            self._cache_actions_from_tagged(binding_result.cache_actions)
        )
        return result

    def __init__(self, params: CacheInitParams):
        assert params.tree_slots is not None
        self.tree_components = params.tree_components
        families = {slot.family for slot in params.tree_slots}
        # Each family's slot id: the adapter names a slot by its family, never
        # by a kind.
        self._family_slot_ids: dict[str, ComponentType] = {}
        slot_ids = tree_slot_ids(params.tree_slots)
        for slot in params.tree_slots:
            self._family_slot_ids.setdefault(slot.family, slot_ids[slot.component])

        # TODO(Jialin): Port session-reference-aware TreeCore support from #29173.
        if params.enable_session_radix_cache:
            raise ValueError(
                "--enable-session-radix-cache is not supported by the Rust TreeCore"
            )

        # TODO(Jialin): Port custom component registration from #25754 and
        # C128 support from #33676.
        if several_window_slots(params.tree_slots):
            raise ValueError(
                "Rust TreeCore keeps one window slot; this tree has "
                f"{[s.component for s in params.tree_slots if s.family == TREE_WINDOW]}"
            )
        unsupported_components = non_native_slots(params.tree_slots)
        if unsupported_components:
            names = ", ".join(
                sorted(
                    f"{slot.component} ({slot.family})"
                    for slot in unsupported_components
                )
            )
            raise ValueError(f"Rust TreeCore does not support components: {names}")
        if params.component_registry_override:
            raise ValueError(
                "Rust TreeCore does not support component_registry_override"
            )
        # The core keeps each family's slot by its own id; translate at the
        # binding, so the tree's ids never reach it.
        self._ids = _CoreIds(params.tree_slots)
        # The window slot the joint order covers (the tree's one window).
        self.joint_window_type: Optional[ComponentType] = (
            self.slot_id(TREE_WINDOW)
            if uses_joint_lru(params, self.tree_components)
            else None
        )
        # Validate the same constructor options as Python before passing the
        # configured eviction parameters to the native strategy.
        eviction_strategy = get_eviction_strategy(
            params.eviction_policy, params.eviction_policy_config
        )
        tlru_tail_budget = 0
        tlru_float_config = None
        if params.eviction_policy.lower() == "tlru":
            threshold = eviction_strategy.threshold
            next_prompt_estimate = eviction_strategy.next_prompt_estimate
            if isinstance(threshold, int) and isinstance(next_prompt_estimate, int):
                # Subtract before clamping to preserve arbitrary-size integers.
                tlru_tail_budget = min(
                    max(threshold - next_prompt_estimate, 0), 2 * sys.maxsize + 1
                )
            else:
                tlru_float_config = _tlru_float_config(
                    self._bindings, threshold, next_prompt_estimate
                )
        numbers = {slot.family: slot for slot in params.tree_slots}
        window = numbers[TREE_WINDOW].window if TREE_WINDOW in families else None
        # The core names its window host pool `swa`; the cache's may go by the
        # window sub-pool's name.
        window_pool = (
            numbers[TREE_WINDOW].host_pool if TREE_WINDOW in families else None
        )
        self._pool_names_to_core: dict[str, str] = (
            {window_pool: str(PoolName.SWA)}
            if window_pool is not None and window_pool != PoolName.SWA
            else {}
        )
        self._pool_names_from_core = {
            core: name for name, core in self._pool_names_to_core.items()
        }
        if TREE_WINDOW in families and (window is None or window <= 0):
            raise ValueError("the SWA tree component requires a positive window")

        self._page_size = params.page_size
        self._swa_backup_index_mapper: Optional[
            Callable[[torch.Tensor], torch.Tensor]
        ] = None
        allocator = params.token_to_kv_pool_allocator
        if allocator is not None and TREE_WINDOW in families:
            if allocator.hands_out_virtual_ids:
                # Window rows go by the owner's ids: the copy translates them
                # when it is submitted, after any page move.
                self._swa_backup_index_mapper = lambda ids: ids
        self.is_eagle = params.is_eagle and TREE_STATE not in families
        self.enable_media_prefix = params.enable_media_prefix

        # The cache owns allocation; keep its allocator for resolving current
        # unified SWA addresses when building a host backup.
        self._allocator = params.token_to_kv_pool_allocator
        if params.token_to_kv_pool_allocator:
            device = torch.device(params.token_to_kv_pool_allocator.device)
            # A bare "cuda" means the process's current device, not cuda:0.
            if device.type == "cuda" and device.index is None:
                device = torch.device("cuda", torch.cuda.current_device())
            self.device = device
        else:
            self.device = torch.device("cpu")

        self.enable_kv_cache_events = params.enable_kv_cache_events
        # A publishing storage backend also turns this on at launch, for
        # every shard (keep_request_cache_salt).
        self._emit_request_cache_salt = (
            params.enable_kv_cache_events and params.dynamo_kv_event_format
        )
        has_mamba = TREE_STATE in families
        from sglang.srt.mem_cache.kv_cache_configurator import (
            host_only_mamba_checkpoint,
        )

        mamba_max_states_per_path = (
            get_exec().mamba.mamba_path_state_cap if has_mamba else -1
        )

        self._binding = self._binding_class()(
            self._bindings.TreeCoreInitParamsBinding(
                eviction_policy=params.eviction_policy,
                slru_protected_threshold=getattr(
                    eviction_strategy, "protected_threshold", 2
                ),
                tlru_tail_budget=tlru_tail_budget,
                tlru_float_config=tlru_float_config,
                state_cost=(
                    (eviction_strategy.d, eviction_strategy.e)
                    if isinstance(eviction_strategy, StateCostStrategy)
                    else None
                ),
                page_size=params.page_size,
                is_write_back=False,
                enable_hicache=False,
                write_through_threshold=256,
                empty_device_indices=torch.empty(
                    0, dtype=torch.int64, device=self.device
                ),
                # The window slot's history, as SWAComponent keeps it, the
                # fused draft's front rows included.
                swa_sliding_window_size=window,
                swa_req_ring=not params.swa_gates_prefix_match,
                enable_kv_cache_events=params.enable_kv_cache_events,
                dynamo_kv_event_format=params.dynamo_kv_event_format,
                mamba_cache_chunk_size=(
                    numbers[TREE_STATE].checkpoint_interval if has_mamba else None
                ),
                mamba_max_states_per_path=(
                    mamba_max_states_per_path
                    if mamba_max_states_per_path >= 0
                    else None
                ),
                mamba_host_only_checkpoint=(
                    host_only_mamba_checkpoint() if has_mamba else False
                ),
                # The joint Full/SWA LRU, kept only where uses_joint_lru holds.
                joint_lru=uses_joint_lru(params, self.tree_components),
            ),
            # Each slot's id and family: the native core picks a slot's driver
            # by its family.
            [
                (self._ids.core(slot_ids[slot.component]), slot.family)
                for slot in params.tree_slots
            ],
        )
        self.kv_events = _RustKVCacheEventRecorder(
            self._binding,
            enabled=params.enable_kv_cache_events,
            page_size=params.page_size,
            lora_names=params.kv_event_lora_names,
            dynamo_format=params.dynamo_kv_event_format,
            track_mm_routing_spans=(
                params.enable_mm_routing_spans and not self.is_eagle
            ),
        )
        self._active_insert_key: Optional[RadixKey] = None
        # The default-root empty result, prebuilt once from the binding.
        self._empty_match_result = self._match_result_from_binding(
            self._binding.empty_match_result()
        )

    def _binding_class(self) -> type:
        """The extension binding class this core constructs."""
        if self.enable_media_prefix:
            if self.is_eagle:
                return self._bindings.RustMediaBigramUnifiedTreeCoreBinding
            return self._bindings.RustMediaUnifiedTreeCoreBinding
        if self.is_eagle:
            return self._bindings.RustBigramUnifiedTreeCoreBinding
        return self._bindings.RustUnifiedTreeCoreBinding

    # ==== Tree API ====

    def reset(self) -> None:
        self._binding.reset()
        self._active_insert_key = None
        self.kv_events.clear_routing_spans()
        # Node handles are never re-minted, so the fresh root gets a new one.
        self._empty_match_result = self._match_result_from_binding(
            self._binding.empty_match_result()
        )

    def node_by_id(self, node_id: NodeId) -> UnifiedTreeNode:
        # TODO(Jialin): Move the remaining Python-node consumers to
        # backend-neutral APIs: sessions (#29173), C128 (#33676).
        raise NotImplementedError("node_by_id: not yet ported to the Rust tree core")

    def slot_id(self, family: str) -> Optional[ComponentType]:
        """The id of the tree's slot of ``family``; None when it has none."""
        return self._family_slot_ids.get(family)

    @property
    def root_node(self) -> UnifiedTreeNode:
        raise NotImplementedError("root_node: not yet ported to the Rust tree core")

    def swa_tombstone_ranges(
        self,
        key: RadixKey,
        start: int,
        end: int,
        component_type: ComponentType,
    ) -> list[tuple[int, int]]:
        if component_type != self.slot_id(TREE_WINDOW):
            raise NotImplementedError("The Rust tree core supports one window slot")
        return self._binding.swa_tombstone_ranges(
            self._bindings.MatchParamsBinding(
                key=_radix_key_buffer(key),
                extra_key=key.extra_key,
                cache_salt=key.cache_salt,
                media_boundaries=key.media_identity.slice(0, key._raw_len()).boundaries,
            ),
            start,
            end,
        )

    def attach_swa_window(
        self,
        key: RadixKey,
        window_start: int,
        window_end: int,
        swa_values: torch.Tensor,
        component_type: ComponentType,
    ) -> list[CacheAction | ComponentAction]:
        if component_type != self.slot_id(TREE_WINDOW):
            raise NotImplementedError("The Rust tree core supports one window slot")
        return self._cache_actions_from_tagged(
            self._binding.attach_swa_window(
                self._bindings.MatchParamsBinding(
                    key=_radix_key_buffer(key),
                    extra_key=key.extra_key,
                    cache_salt=key.cache_salt,
                    media_boundaries=key.media_identity.slice(
                        0, key._raw_len()
                    ).boundaries,
                ),
                window_start,
                window_end,
                swa_values,
            )
        )

    def inc_lock_ref(
        self,
        node_id: NodeId,
        skip_lock_components: Sequence[ComponentType] = (),
    ) -> IncLockRefResult:
        result = self._binding.inc_lock_ref(
            node_id, [self._ids.core(ct) for ct in skip_lock_components]
        )
        return _inc_lock_ref_result_from_binding(result, self._ids)

    def dec_lock_ref(
        self,
        node_id: NodeId,
        params: DecLockRefParams,
        skip_swa: bool = False,
    ) -> DecLockRefResult:
        self._binding.dec_lock_ref(
            node_id,
            _dec_lock_ref_params_to_binding(self._bindings, params, self._ids),
            skip_swa,
        )
        return DecLockRefResult()

    def dec_window_lock_only(
        self,
        node_id: NodeId,
        component_type: ComponentType,
        params: DecLockRefParams,
    ) -> DecSwaLockOnlyResult:
        result = DecSwaLockOnlyResult()
        new_device_frees, new_host_frees, actions = self._binding.dec_window_lock_only(
            node_id,
            self._ids.core(component_type),
            _dec_lock_ref_params_to_binding(self._bindings, params, self._ids),
        )
        for component, tensors in new_device_frees.items():
            result.device_frees[self._ids.tree(component)].extend(tensors)
        for component, tensors in new_host_frees.items():
            result.host_frees[self._ids.tree(component)].extend(tensors)
        result.cache_actions.extend(self._cache_actions_from_tagged(actions))
        return result

    def dec_swa_lock_only(
        self,
        node_id: NodeId,
        params: DecLockRefParams,
    ) -> DecSwaLockOnlyResult:
        result = DecSwaLockOnlyResult()
        new_device_frees, new_host_frees, actions = self._binding.dec_swa_lock_only(
            node_id, _dec_lock_ref_params_to_binding(self._bindings, params, self._ids)
        )
        for component, tensors in new_device_frees.items():
            result.device_frees[self._ids.tree(component)].extend(tensors)
        for component, tensors in new_host_frees.items():
            result.host_frees[self._ids.tree(component)].extend(tensors)
        result.cache_actions.extend(self._cache_actions_from_tagged(actions))
        return result

    # ==== Device eviction (driven step-wise by the Controller's evict()) ====

    def start_joint_eviction(self) -> None:
        self._binding.start_joint_eviction()

    def next_joint_eviction_victim(self) -> Optional[tuple[ComponentType, NodeId]]:
        victim = self._binding.next_joint_eviction_victim()
        return None if victim is None else (self._ids.tree(victim[0]), victim[1])

    def end_joint_eviction(self) -> None:
        self._binding.end_joint_eviction()

    def evict_device_start(
        self, component_type: ComponentType, request_cnt: int
    ) -> None:
        self._binding.evict_device_start(self._ids.core(component_type), request_cnt)

    def evict_device_next_node(
        self, component_type: ComponentType, tracker: dict[ComponentType, int]
    ) -> EvictDeviceNextNodeResult:
        binding_result = self._binding.evict_device_next_node(
            self._ids.core(component_type), _tracker_to_binding(tracker, self._ids)
        )
        result = EvictDeviceNextNodeResult(
            node_id=binding_result.node_id,
            made_progress=binding_result.made_progress,
            unbacked_tokens=binding_result.unbacked_tokens,
            mamba_backup_node_id=binding_result.mamba_backup_node_id,
            swa_backup_node_id=binding_result.swa_backup_node_id,
            swa_backup_num_tokens=binding_result.swa_backup_num_tokens,
        )
        return self._fill_evict_result(binding_result, result)

    def finish_mamba_state_eviction(self, node_id: NodeId) -> EvictDeviceNextNodeResult:
        binding_result = self._binding.finish_mamba_state_eviction(node_id)
        result = EvictDeviceNextNodeResult(
            node_id=binding_result.node_id,
            made_progress=binding_result.made_progress,
            unbacked_tokens=binding_result.unbacked_tokens,
        )
        return self._fill_evict_result(binding_result, result)

    def finish_swa_state_eviction(self, node_id: NodeId) -> EvictDeviceNextNodeResult:
        binding_result = self._binding.finish_swa_state_eviction(node_id)
        result = EvictDeviceNextNodeResult(
            node_id=binding_result.node_id,
            made_progress=binding_result.made_progress,
            unbacked_tokens=binding_result.unbacked_tokens,
        )
        return self._fill_evict_result(binding_result, result)

    def evict_device_leaf(
        self, node_id: NodeId, is_write_back: bool
    ) -> EvictDeviceLeafResult:
        # The binding reads is_write_back from the core's current config.
        assert is_write_back == self.is_write_back, (
            "is_write_back must match the core's current config"
        )
        binding_result = self._binding.evict_device_leaf(node_id)
        backup = binding_result.backup_kv
        result = EvictDeviceLeafResult(
            unbacked_tokens=binding_result.unbacked_tokens,
            backup_kv=self._cache_action_from_tagged(backup)
            if backup is not None
            else None,
        )
        return self._fill_evict_result(binding_result, result)

    def mark_write_back_queued(
        self, node_id: NodeId, copied: Sequence[NodeId] = ()
    ) -> int:
        return self._binding.mark_write_back_queued(node_id, list(copied))

    def demote(self, node_id: NodeId) -> DemoteResult:
        binding_result = self._binding.demote(node_id)
        return self._fill_evict_result(binding_result, DemoteResult())

    def evict_device_end(self, component_type: ComponentType) -> None:
        self._binding.evict_device_end(self._ids.core(component_type))

    def inc_host_lock_ref(self, node_id: NodeId) -> IncLockRefResult:
        result = self._binding.inc_host_lock_ref(node_id)
        return _inc_lock_ref_result_from_binding(result, self._ids)

    def dec_host_lock_ref(
        self, node_id: NodeId, params: DecLockRefParams
    ) -> DecLockRefResult:
        self._binding.dec_host_lock_ref(
            node_id, _dec_lock_ref_params_to_binding(self._bindings, params, self._ids)
        )
        return DecLockRefResult()

    def evictable_size(self) -> int:
        return self._binding.evictable_size()

    def protected_size(self) -> int:
        return self._binding.protected_size()

    def component_evictable_size(self, component_type: ComponentType) -> int:
        return self._binding.component_evictable_size(self._ids.core(component_type))

    def component_protected_size(self, component_type: ComponentType) -> int:
        return self._binding.component_protected_size(self._ids.core(component_type))

    def full_evictable_size(self) -> int:
        return self._binding.full_evictable_size()

    def full_protected_size(self) -> int:
        return self._binding.full_protected_size()

    def _slot_size(self, size_of: Callable[[int], int], family: str) -> int:
        """``size_of`` the tree's slot of ``family``; 0 when it has none."""
        slot_id = self.slot_id(family)
        return 0 if slot_id is None else size_of(self._ids.core(slot_id))

    def mamba_evictable_size(self) -> int:
        return self._slot_size(self._binding.component_evictable_size, TREE_STATE)

    def mamba_protected_size(self) -> int:
        return self._slot_size(self._binding.component_protected_size, TREE_STATE)

    def total_size(self) -> tuple[int, int]:
        return self._binding.total_size()

    def all_values_flatten(self) -> torch.Tensor:
        return self._binding.all_values_flatten()

    def walk_for_kv_canary(
        self, unlocked_only: bool, swa_resident_only: bool
    ) -> RadixCacheWalkResult:
        result = self._binding.walk_for_kv_canary(unlocked_only, swa_resident_only)
        return RadixCacheWalkResult(
            slot_indices=result.slot_indices,
            positions=result.positions,
            prev_slot_indices=result.prev_slot_indices,
        )

    def _record_all_cleared_event(self) -> None:
        self.kv_events.record_all_cleared()

    def take_events(self) -> list:
        return self.kv_events.take()

    def storage_event_metadata(self, node_id: NodeId) -> dict:
        keys, tagged = self._binding.storage_event_metadata(node_id)
        events = [
            _kv_event_from_tagged(
                event,
                self.kv_events.lora_names,
                self.kv_events.dynamo_format,
                routing_spans=False,
            )
            for event in tagged
        ]
        return dict(zip(keys, events, strict=True))

    def keep_request_cache_salt(self) -> None:
        self._emit_request_cache_salt = self.kv_events.dynamo_format

    def all_mamba_values_flatten(self) -> torch.Tensor:
        return self._binding.all_mamba_values_flatten()

    def match_prefix(self, params: MatchPrefixParams) -> MatchResult:
        key = params.key
        result = self._binding.match_prefix(
            self._bindings.MatchParamsBinding(
                key=_radix_key_buffer(key),
                extra_key=key.extra_key,
                cache_salt=key.cache_salt,
                media_boundaries=key.media_identity.slice(0, key._raw_len()).boundaries,
            )
        )
        return self._match_result_from_binding(result)

    def match_full_device_prefix(self, key: RadixKey) -> tuple[int, NodeId, int]:
        return self._binding.match_full_device_prefix(
            self._bindings.MatchParamsBinding(
                key=_radix_key_buffer(key),
                extra_key=key.extra_key,
                cache_salt=key.cache_salt,
                media_boundaries=key.media_identity.slice(0, key._raw_len()).boundaries,
            )
        )

    def inc_full_pin(self, node_id: NodeId) -> None:
        self._binding.inc_full_pin(node_id)

    def dec_full_pin(self, node_id: NodeId) -> None:
        self._binding.dec_full_pin(node_id)

    @property
    def empty_match_result(self) -> MatchResult:
        return self._empty_match_result

    def is_full_device_evicted(self, node_id: NodeId) -> bool:
        return self._binding.is_full_device_evicted(node_id)

    def collect_full_device_indices(
        self, from_node_id: NodeId, until_node_id: NodeId
    ) -> torch.Tensor:
        return self._binding.collect_full_device_indices(from_node_id, until_node_id)

    def begin_insert(self, params: InsertParams) -> InsertStepResult:
        key = params.key
        value = params.value
        if value is None:
            # The binding always receives a value tensor; fall back to the
            # token ids materialized on the core's device.
            value = torch.tensor(
                _radix_key_buffer(key), dtype=torch.int64, device=self.device
            )
        # Shared identity marks inheritance;
        # equal-but-distinct salts use the explicit path.
        has_request_cache_salt = (
            self._emit_request_cache_salt
            and key.request_cache_salt is not key.cache_salt
        )
        track_spans = (
            self.kv_events.enabled
            and self.kv_events.dynamo_format
            and bool(key.mm_routing_spans)
        )
        if track_spans:
            self.kv_events.drain_native()
            self._active_insert_key = key
        else:
            self._active_insert_key = None
        try:
            step = self._binding.begin_insert(
                self._bindings.InsertParamsBinding(
                    key=_radix_key_buffer(key),
                    value=value,
                    extra_key=key.extra_key,
                    cache_salt=key.cache_salt,
                    media_boundaries=key.media_identity.slice(
                        0, key._raw_len()
                    ).boundaries,
                    request_cache_salt=(
                        key.request_cache_salt if has_request_cache_salt else None
                    ),
                    has_request_cache_salt=has_request_cache_salt,
                    session_id=params.session_id,
                    mamba_value=params.mamba_value,
                    mamba_host_value=params.mamba_host_value,
                    allow_missing_mamba=params.allow_missing_mamba,
                    prev_prefix_len=params.prev_prefix_len,
                    swa_evicted_seqlen=params.get_evicted_seqlen(
                        self.slot_id(TREE_WINDOW)
                    ),
                    swa_branching_seqlen=params.swa_branching_seqlen,
                    inserted_len=params.inserted_len,
                    priority=0 if params.priority is None else params.priority,
                    track_adopted_ranges=params.track_adopted_ranges,
                    rotation_base=params.rotation_base,
                )
            )
        except BaseException:
            self._active_insert_key = None
            raise
        if self._active_insert_key is not None:
            try:
                aligned_len = (
                    len(self._active_insert_key) // self._page_size * self._page_size
                )
                terminal_end_offset = (
                    aligned_len
                    if step.result is not None and step.result.prefix_len < aligned_len
                    else None
                )
                self.kv_events.drain_native(
                    occurrence_key=self._active_insert_key,
                    terminal_end_offset=terminal_end_offset,
                )
            finally:
                if step.result is not None:
                    self._active_insert_key = None
        return self._insert_step_from_binding(step)

    def resume_insert(self) -> InsertStepResult:
        try:
            step = self._binding.resume_insert()
        except BaseException:
            self._active_insert_key = None
            raise
        if self._active_insert_key is not None:
            try:
                aligned_len = (
                    len(self._active_insert_key) // self._page_size * self._page_size
                )
                terminal_end_offset = (
                    aligned_len
                    if step.result is not None and step.result.prefix_len < aligned_len
                    else None
                )
                self.kv_events.drain_native(
                    occurrence_key=self._active_insert_key,
                    terminal_end_offset=terminal_end_offset,
                )
            finally:
                if step.result is not None:
                    self._active_insert_key = None
        return self._insert_step_from_binding(step)

    def has_ongoing_insert(self) -> bool:
        return self._binding.has_ongoing_insert()

    def end_insert(self) -> list[CacheAction | ComponentAction]:
        try:
            actions = self._cache_actions_from_tagged(self._binding.end_insert())
        finally:
            active_key = self._active_insert_key
            self._active_insert_key = None
            if active_key is not None:
                self.kv_events.drain_native(occurrence_key=active_key)
        return actions

    def drive_host_eviction(
        self, component_type: ComponentType, num_tokens: int
    ) -> DriveHostEvictionResult:
        binding_result = self._binding.drive_host_eviction(
            self._ids.core(component_type),
            num_tokens,
            envs.SGLANG_HICACHE_SKIP_HOST_DUPLICATE_RECLAIM.get(),
        )
        return self._fill_evict_result(binding_result, DriveHostEvictionResult())

    def evict_excess_path_states(
        self,
        tail_node_id: NodeId,
        device_frees: dict[ComponentType, list[torch.Tensor]],
        host_frees: dict[ComponentType, list[torch.Tensor]],
        cache_actions: list[CacheAction | ComponentAction],
    ) -> None:
        binding_result = self._binding.evict_excess_path_states(tail_node_id)
        for component, tensors in binding_result.new_device_frees.items():
            device_frees[self._ids.tree(component)].extend(tensors)
        for component, tensors in binding_result.new_host_frees.items():
            host_frees[self._ids.tree(component)].extend(tensors)
        cache_actions.extend(
            self._cache_actions_from_tagged(binding_result.cache_actions)
        )

    # ==== HiCache ====

    def set_hicache_enabled(self) -> None:
        self._binding.set_hicache_enabled()

    def set_host_memory_buffer_only(self) -> None:
        self._binding.set_host_memory_buffer_only()

    def set_mamba_path_cap_counts_host(self, enabled: bool) -> None:
        self._binding.set_mamba_path_cap_counts_host(enabled)

    @property
    def is_host_memory_buffer_only(self) -> bool:
        return self._binding.is_host_memory_buffer_only()

    @property
    def page_size(self) -> int:
        # Read-only: the Rust core freezes it at construction.
        return self._page_size

    @property
    def enable_hicache(self) -> bool:
        return self._binding.enable_hicache()

    @property
    def has_swa_host_pool(self) -> bool:
        return self._binding.has_swa_host_pool()

    @has_swa_host_pool.setter
    def has_swa_host_pool(self, value: bool) -> None:
        # The Rust core has no unset path; reject a True -> False transition.
        assert value or not self.has_swa_host_pool
        if value:
            self._binding.set_has_swa_host_pool()

    @property
    def write_through_threshold(self) -> int:
        return self._binding.write_through_threshold()

    @write_through_threshold.setter
    def write_through_threshold(self, value: int) -> None:
        # The cache assigns tree_core.write_through_threshold at HiCache init.
        self._binding.set_write_through_threshold(value)

    @property
    def is_write_back(self) -> bool:
        return self._binding.is_write_back()

    @is_write_back.setter
    def is_write_back(self, value: bool) -> None:
        # The cache assigns tree_core.is_write_back at HiCache init; forward it.
        self._binding.set_is_write_back(value)

    @property
    def enable_storage(self) -> bool:
        return self._binding.enable_storage()

    @enable_storage.setter
    def enable_storage(self, value: bool) -> None:
        # The cache assigns tree_core.enable_storage at storage init; forward it.
        self._binding.set_enable_storage(value)

    @property
    def enable_external_cache_linker(self) -> bool:
        return self._binding.enable_external_cache_linker()

    @enable_external_cache_linker.setter
    def enable_external_cache_linker(self, value: bool) -> None:
        self._binding.set_enable_external_cache_linker(value)

    def insert_host(
        self,
        node_id: NodeId,
        key: RadixKey,
        host_value: torch.Tensor,
        hash_value: list[str],
        *,
        rotation_base: Optional[int] = None,
    ) -> InsertResult:
        # Shared identity marks inheritance;
        # equal-but-distinct salts use the explicit path.
        has_request_cache_salt = (
            self._emit_request_cache_salt
            and key.request_cache_salt is not key.cache_salt
        )
        track_spans = (
            self.kv_events.enabled
            and self.kv_events.dynamo_format
            and bool(key.mm_routing_spans)
        )
        if track_spans:
            self.kv_events.drain_native()
        result = self._binding.insert_host(
            node_id,
            key.extra_key,
            _radix_key_buffer(key),
            host_value,
            list(hash_value),
            key.cache_salt,
            request_cache_salt=(
                key.request_cache_salt if has_request_cache_salt else None
            ),
            has_request_cache_salt=has_request_cache_salt,
            rotation_base=rotation_base,
            media_boundaries=key.media_identity.slice(0, key._raw_len()).boundaries,
        )
        if track_spans:
            self.kv_events.drain_native(
                occurrence_key=key,
                first_offset=result.prefix_len,
                relative_to_parent=True,
            )
        return InsertResult(
            prefix_len=result.prefix_len,
            total_len=result.total_len,
            last_device_node=result.last_device_node,
            inserted_host_node=result.inserted_host_node,
            host_insert_dropped=result.host_insert_dropped,
            mamba_exist=result.mamba_exist,
            cache_actions=self._cache_actions_from_tagged(result.cache_actions),
        )

    def build_backup_kv_action(self, node_id: NodeId) -> BackupKV:
        action = self._cache_action_from_tagged(
            self._binding.build_backup_kv_action(node_id)
        )
        assert isinstance(action, BackupKV)
        return action

    def build_backup_spec(
        self, node_id: NodeId
    ) -> tuple[torch.Tensor, dict[ComponentType, list[PoolTransfer]]]:
        device_value, comp_xfers = self._binding.build_backup_spec(node_id)
        comp_xfers = _comp_xfers_from_binding(
            comp_xfers, self._ids, self._pool_names_from_core
        )
        self._refresh_swa_backup_indices(comp_xfers.get(self.slot_id(TREE_WINDOW), ()))
        return device_value, comp_xfers

    def _refresh_swa_backup_indices(self, transfers: Sequence[PoolTransfer]) -> None:
        if not transfers:
            return
        if self._swa_backup_index_mapper is None:
            return
        for transfer in transfers:
            if (
                self._pool_names_to_core.get(str(transfer.name), transfer.name)
                != PoolName.SWA
                or not transfer.nodes_to_load
            ):
                continue
            # Compaction can relocate SWA rows after the tree records them.
            # FULL virtual IDs retain their meaning across that relocation.
            full_values = [
                self.get_component_device_value(node_id, BASE_COMPONENT_TYPE)
                for node_id in transfer.nodes_to_load
            ]
            transfer.device_indices = self._swa_backup_index_mapper(
                torch.cat(full_values)
            ).to(torch.int64)

    def build_storage_backup_spec(
        self, node_id: NodeId, pass_prefix_keys: bool
    ) -> Optional[StorageBackupSpec]:
        spec = self._binding.build_storage_backup_spec(node_id, pass_prefix_keys)
        if spec is None:
            return None
        # Token ids cross the boundary as raw int64 bytes, not per-token ints.
        token_ids = array("q")
        token_ids.frombytes(spec.token_ids)
        return StorageBackupSpec(
            host_value=spec.host_value,
            token_ids=token_ids,
            hash_value=spec.hash_value,
            prefix_keys=spec.prefix_keys,
            comp_xfers=_comp_xfers_from_binding(
                spec.comp_xfers, self._ids, self._pool_names_from_core
            ),
        )

    def build_hicache_transfers(
        self,
        component_type: ComponentType,
        node_id: NodeId,
        phase: CacheTransferPhase,
        *,
        host_indices: Optional[torch.Tensor] = None,
        token_ids: Optional[Sequence[int]] = None,
        prefetch_tokens: int = 0,
        staging_tokens: int = 0,
        last_hash: Optional[str] = None,
    ) -> Optional[list[PoolTransfer]]:
        transfers = self._binding.build_hicache_transfers(
            self._ids.core(component_type),
            node_id,
            phase.value,
            host_indices,
            # TODO: Forward token ids when Rust Mamba prefetch consumes them.
            None,
            prefetch_tokens,
            staging_tokens,
            last_hash,
        )
        if transfers is None:
            return None
        transfers = [
            _transfer_from_binding(transfer, self._pool_names_from_core)
            for transfer in transfers
        ]
        if phase == CacheTransferPhase.BACKUP_HOST:
            self._refresh_swa_backup_indices(transfers)
        return transfers

    def build_load_back_spec(
        self, node_id: NodeId, req: Optional[Req] = None
    ) -> tuple[PoolTransfer, dict[ComponentType, list[PoolTransfer]]]:
        # Component hooks take primitives, not Req: extract its fields here.
        mamba_pool_idx = req.kv.mamba_pool_idx if req is not None else None
        kv_xfer, comp_xfers = self._binding.build_load_back_spec(
            node_id, mamba_pool_idx
        )
        kv_xfer = _transfer_from_binding(kv_xfer, self._pool_names_from_core)
        comp_xfers = _comp_xfers_from_binding(
            comp_xfers, self._ids, self._pool_names_from_core
        )
        return kv_xfer, comp_xfers

    def prefetch_anchor_info(
        self, node_id: NodeId
    ) -> tuple[Optional[str], Optional[str]]:
        return self._binding.prefetch_anchor_info(node_id)

    def is_write_through_compatible(self) -> bool:
        return self._binding.is_write_through_compatible()

    def is_backuped(self, node_id: NodeId) -> bool:
        return self._binding.node_backuped(node_id)

    def needs_incremental_component_backup(self, node_id: NodeId) -> bool:
        return self._binding.needs_incremental_component_backup(node_id)

    def is_root(self, node_id: NodeId) -> bool:
        return self._binding.is_root(node_id)

    def get_parent_node_id(self, node_id: NodeId) -> Optional[NodeId]:
        return self._binding.parent_node_id(node_id)

    def get_last_hash_value(self, node_id: NodeId) -> Optional[str]:
        return self._binding.get_last_hash_value(node_id)

    def get_prefix_hash_values(self, node_id: NodeId) -> list[str]:
        return self._binding.get_prefix_hash_values(node_id)

    def get_hash_values(self, node_id: NodeId) -> list[str]:
        return self._binding.get_hash_values(node_id)

    def snapshot_buffer_backup(
        self, node_id: NodeId, pass_prefix_keys: bool
    ) -> Optional[BufferBackupSnapshot]:
        snapshot = self._binding.snapshot_buffer_backup(node_id, pass_prefix_keys)
        if snapshot is None:
            return None
        token_ids = array("q")
        token_ids.frombytes(snapshot.key_token_ids)
        return BufferBackupSnapshot(
            node_id=snapshot.node_id,
            parent_node_id=snapshot.parent_node_id,
            parent_is_root=snapshot.parent_is_root,
            parent_last_hash=snapshot.parent_last_hash,
            hash_values=snapshot.hash_values,
            key=RadixKey(
                token_ids,
                extra_key=snapshot.extra_key,
                is_bigram=snapshot.is_bigram,
                cache_salt=snapshot.cache_salt,
                media_identity=MediaPrefixIdentity(
                    tuple(
                        (offset, bytes(digest))
                        for offset, digest in snapshot.media_boundaries
                    )
                ),
            ),
            prefix_keys=snapshot.prefix_keys,
        )

    def validate_buffer_backup(
        self, node_id: NodeId, expected_key_length: int
    ) -> Optional[BufferBackupState]:
        state = self._binding.validate_buffer_backup(node_id, expected_key_length)
        if state is None:
            return None
        return BufferBackupState(
            parent_node_id=state.parent_node_id,
            parent_is_root=state.parent_is_root,
            parent_last_hash=state.parent_last_hash,
        )

    def backfill_missing_hash_values(self) -> int:
        return self._binding.backfill_missing_hash_values()

    def root_node_handle(self, extra_key: Optional[str] = None) -> NodeId:
        return self._binding.root_node_handle(extra_key)

    def rotation_base_of(self, node_id: NodeId) -> Optional[int]:
        return self._binding.rotation_base_of(node_id)

    def rotation_base_below(self, node_id: NodeId, key: RadixKey) -> Optional[int]:
        page = key[: self.page_size]
        return self._binding.rotation_base_below(
            node_id,
            key.extra_key,
            _radix_key_buffer(page),
            key.cache_salt,
            media_boundaries=page.media_identity.boundaries,
        )

    def rotation_phase_of(self, node_id: NodeId) -> Optional[int]:
        return self._binding.rotation_phase_of(node_id)

    def dfs_weight_order(self, node_ids: Sequence[NodeId]) -> list[int]:
        return self._binding.dfs_weight_order(list(node_ids))

    def commit_hicache_transfers(
        self,
        node_id: NodeId,
        phase: CacheTransferPhase,
        comp_xfers: dict[ComponentType, list[PoolTransfer]],
        *,
        cache_actions: list[CacheAction | ComponentAction],
        insert_result: Optional[InsertResult] = None,
        pool_storage_result: Optional[PoolTransferResult] = None,
    ) -> None:
        actions, mamba_exist = self._binding.commit_hicache_transfers(
            node_id,
            phase.value,
            _comp_xfers_to_binding(comp_xfers, self._ids, self._pool_names_to_core),
            (
                None
                if insert_result is None
                else (
                    insert_result.total_len,
                    insert_result.inserted_host_node,
                    insert_result.mamba_exist,
                )
            ),
            (
                None
                if pool_storage_result is None
                else (
                    pool_storage_result.kv_hit_pages,
                    _pool_hits_to_core(
                        pool_storage_result.extra_pool_hit_pages,
                        self._pool_names_to_core,
                    ),
                )
            ),
        )
        if insert_result is not None and mamba_exist is not None:
            insert_result.mamba_exist = mamba_exist
        cache_actions.extend(self._cache_actions_from_tagged(actions))

    def commit_backup(
        self,
        node_id: NodeId,
        host_indices: torch.Tensor,
        comp_xfers: dict[ComponentType, list[PoolTransfer]],
    ) -> None:
        self._binding.commit_backup(
            node_id,
            host_indices,
            _comp_xfers_to_binding(comp_xfers, self._ids, self._pool_names_to_core),
        )

    def commit_load_back(
        self,
        node_id: NodeId,
        device_indices: torch.Tensor,
        kv_xfer: PoolTransfer,
        comp_xfers: dict[ComponentType, list[PoolTransfer]],
    ) -> list[CacheAction | ComponentAction]:
        actions = self._binding.commit_load_back(
            node_id,
            device_indices,
            _transfer_to_binding(kv_xfer, self._pool_names_to_core),
            _comp_xfers_to_binding(comp_xfers, self._ids, self._pool_names_to_core),
        )
        return self._cache_actions_from_tagged(actions)

    def drop_subtree_no_host(self, node_id: NodeId) -> DropSubtreeNoHostResult:
        binding_result = self._binding.drop_subtree_no_host(node_id)
        result = DropSubtreeNoHostResult(is_dropped=binding_result.dropped)
        return self._fill_evict_result(binding_result, result)

    def mark_write_through_pending(
        self, node_ids: list[NodeId], ack_id: NodeId
    ) -> list[NodeId]:
        return self._binding.mark_write_through_pending(list(node_ids), ack_id)

    def finish_write_through(self, node_ids: list[NodeId], ack_id: int) -> None:
        self._binding.finish_write_through(list(node_ids), ack_id)

    def finish_load_back(self, anchor_node_id: NodeId) -> None:
        self._binding.finish_load_back(anchor_node_id)

    def build_external_linker_offload_transfers(
        self, node_id: NodeId
    ) -> Optional[list[PoolTransfer]]:
        transfers = self._binding.build_external_linker_offload_transfers(node_id)
        if transfers is None:
            return None
        return [
            _transfer_from_binding(transfer, self._pool_names_from_core)
            for transfer in transfers
        ]

    def mark_external_cache_stored_path(
        self, from_node_id: NodeId, until_node_id: NodeId
    ) -> None:
        self._binding.mark_external_cache_stored_path(from_node_id, until_node_id)

    def mark_external_linker_offload_pending(self, node_id: NodeId) -> None:
        self._binding.mark_external_linker_offload_pending(node_id)

    def finish_external_linker_offload(
        self, node_ids: Sequence[NodeId], ack_id: NodeId, success: bool
    ) -> None:
        self._binding.finish_external_linker_offload(list(node_ids), ack_id, success)

    @property
    def write_back_duplicate_reclaim_digest(self) -> int:
        return self._binding.write_back_duplicate_reclaim_digest()

    def adjust_component_size(
        self, node_id: NodeId, component_type: ComponentType, delta: int
    ) -> None:
        self._binding.adjust_component_size(
            node_id, self._ids.core(component_type), delta
        )

    def collect_path_info(
        self, end_node_ids: Sequence[NodeId]
    ) -> tuple[tuple[TreePathNodeInfo, ...], ...]:
        paths = self._binding.collect_path_info(list(end_node_ids))
        return tuple(tuple(TreePathNodeInfo(*node) for node in path) for path in paths)

    def set_component_device_value(
        self, node_id: NodeId, component_type: ComponentType, value: torch.Tensor
    ) -> None:
        self._binding.set_component_device_value(
            node_id, self._ids.core(component_type), value.to(torch.int64)
        )

    def get_component_device_value(
        self, node_id: NodeId, component_type: ComponentType
    ) -> Optional[torch.Tensor]:
        return self._binding.get_component_device_value(
            node_id, self._ids.core(component_type)
        )

    def component_has_host_value_only(
        self, node_id: NodeId, component_type: ComponentType
    ) -> bool:
        return self._binding.component_has_host_value_only(
            node_id, self._ids.core(component_type)
        )

    # ==== Others ====

    def sanity_check(
        self,
        ongoing_write_through: list[tuple[int, NodeId]],
        ongoing_load_back: list[tuple[int, NodeId]],
    ) -> None:
        self._binding.sanity_check(ongoing_write_through, ongoing_load_back)

    def pretty_print(self) -> None:
        self._binding.pretty_print()
