from __future__ import annotations

import heapq
from typing import TYPE_CHECKING, Callable, Optional, Sequence

import torch

from sglang.srt.mem_cache.base_prefix_cache import (
    DecLockRefParams,
    IncLockRefResult,
    InsertResult,
    MatchPrefixParams,
    MatchResult,
)
from sglang.srt.mem_cache.hicache_storage import (
    PoolName,
    PoolTransfer,
    PoolTransferResult,
)
from sglang.srt.mem_cache.kv.alloc.demand import KVDemand
from sglang.srt.mem_cache.kv.plan import TREE_TOKEN
from sglang.srt.mem_cache.unified_cache.cache_action import (
    FreeComponentDeviceSlot,
    UpdatePendingBackupOnNodeSplit,
    device_kv_slots,
    unpack_device_kv_slots,
)
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.mem_cache.unified_cache.components.base import (
    CacheTransferPhase,
    EvictLayer,
    ExternalLinkerLoadPhase,
    LinkerTransferPhase,
    TreeComponent,
    next_component_uuid,
)

if TYPE_CHECKING:
    from sglang.srt.managers.req import Req
    from sglang.srt.mem_cache.radix_cache import RadixKey
    from sglang.srt.mem_cache.unified_cache.cache_action import (
        CacheAction,
        ComponentAction,
    )
    from sglang.srt.mem_cache.unified_cache.unified_tree_core import UnifiedTreeNode
    from sglang.srt.mem_cache.unified_cache.unified_tree_core_interface import NodeId


class FullComponent(TreeComponent):
    component_type = ComponentType.FULL
    family = TREE_TOKEN
    # A Full host lock is a segment; its boundary moves with the inserted prefix.
    split_boundary_keys = ("host_uuid",)

    def __init__(self, cache, params, slot):
        super().__init__(cache, params, slot)
        # HiCache state: set to host KV pool when HiCache enabled
        self._full_kv_pool_host = None
        # Lazy bind eviction strategy since tree core is initialized after component init.
        self.session_ref_eviction_strategy = (
            self._session_ref_eviction_strategy
            if cache.enable_session_radix_cache
            else None
        )
        # Persistent lazy min-heaps keyed by session_ref_eviction_strategy(node).
        self._device_eviction_heap: Optional[list] = None
        self._evict_device_heap: list = []
        self._host_eviction_heap: Optional[list] = None
        self._declined_device_nodes: list[UnifiedTreeNode] = []

    def reset_eviction_state(self) -> None:
        self._device_eviction_heap = None
        self._evict_device_heap = []
        self._host_eviction_heap = None
        self._declined_device_nodes.clear()

    def _supports_persistent_heap(self) -> bool:
        return bool(
            getattr(self.tree_core.eviction_strategy, "monotonic_priority", False)
        )

    def _push_leaf_if_active(self, heap: Optional[list], node: UnifiedTreeNode) -> None:
        if heap is not None and self.session_ref_eviction_strategy is not None:
            heapq.heappush(heap, (self.session_ref_eviction_strategy(node), node))

    def _ensure_persistent_heap(
        self,
        heap: Optional[list],
        leaves: set[UnifiedTreeNode],
    ) -> list:
        """Return a bounded persistent lazy heap, or build a fresh one."""
        if (
            not self._supports_persistent_heap()
            or heap is None
            or len(heap) > 2 * len(leaves) + 64
        ):
            rebuilt = [(self.session_ref_eviction_strategy(n), n) for n in leaves]
            heapq.heapify(rebuilt)
            return rebuilt
        return heap

    def _ensure_eviction_strategy(self) -> None:
        if self.session_ref_eviction_strategy is None:
            self.session_ref_eviction_strategy = (
                self.tree_core.eviction_strategy.get_priority
            )

    def _on_session_ref_decreased(self, node: UnifiedTreeNode) -> None:
        if self.session_ref_eviction_strategy is None:
            return
        if (
            self._device_eviction_heap is not None
            and self.tree_core._is_device_walk_candidate(node)
        ):
            self._push_leaf_if_active(self._device_eviction_heap, node)
        if (
            self._host_eviction_heap is not None
            and node in self.tree_core.evictable_host_leaves
        ):
            self._push_leaf_if_active(self._host_eviction_heap, node)

    def _dec_session_coverage(self, session_id: str, leaf: UnifiedTreeNode) -> None:
        node = leaf
        while node is not None and node is not self.tree_core.root_node:
            cd = node.component_data[self.component_type]
            assert cd.session_ref > 0
            cd.session_ref -= 1
            self._on_session_ref_decreased(node)
            node = node.parent

    def _advance_session_coverage(
        self,
        session_id: str,
        leaf: UnifiedTreeNode,
        old_ancestor: Optional[UnifiedTreeNode],
    ) -> None:
        stop = old_ancestor if old_ancestor is not None else self.tree_core.root_node
        node = leaf
        while (
            node is not None
            and node is not stop
            and node is not self.tree_core.root_node
        ):
            node.component_data[self.component_type].session_ref += 1
            node = node.parent

    def _recede_session_coverage(
        self,
        session_id: str,
        leaf: UnifiedTreeNode,
        fallback: Optional[UnifiedTreeNode],
    ) -> None:
        stop = fallback if fallback is not None else self.tree_core.root_node
        node = leaf
        while (
            node is not None
            and node is not stop
            and node is not self.tree_core.root_node
        ):
            cd = node.component_data[self.component_type]
            assert cd.session_ref > 0
            cd.session_ref -= 1
            self._on_session_ref_decreased(node)
            node = node.parent

    def create_match_validator(
        self, match_device_only: bool = False
    ) -> Callable[[UnifiedTreeNode], bool]:
        if match_device_only:
            return lambda node: (
                node.component_data[self.component_type].value is not None
            )

        # HiCache: evicted + backuped nodes are valid match boundaries.
        return lambda node: (
            node.component_data[self.component_type].value is not None or node.backuped
        )

    def finalize_match_result_in_tree_core(
        self,
        result: MatchResult,
        params: MatchPrefixParams,
        value_chunks: list[torch.Tensor],
        best_value_len: int,
    ) -> MatchResult:
        # Compute Full KV host hit length: walk from last_host_node up to
        # last_device_node, summing host_value lengths of evicted nodes.
        ct = self.component_type
        kv_host_hit = 0
        node = result.best_match_node
        root_node = self.tree_core.root_node
        while node is not result.last_device_node and node is not root_node:
            full_host = node.component_data[ct].host_value
            if full_host is not None:
                kv_host_hit += len(full_host)
            node = node.parent
        if kv_host_hit > 0:
            return result._replace(
                host_hit_length=max(result.host_hit_length, kv_host_hit)
            )
        return result

    def evict_component(
        self,
        node: UnifiedTreeNode,
        device_frees: dict[ComponentType, list[torch.Tensor]],
        host_frees: dict[ComponentType, list[torch.Tensor]],
        cache_actions: list[CacheAction | ComponentAction],
        target: EvictLayer = EvictLayer.DEVICE,
    ) -> tuple[int, int]:
        cd = node.component_data[self.component_type]
        freed = 0
        host_freed = 0

        # Device layer
        if EvictLayer.DEVICE in target and cd.value is not None:
            device_frees[self.component_type].append(
                device_kv_slots(cd.value, self.tree_core.rotation_phase_of(node.id))
            )
            # Progress toward an eviction request and the ledger move are
            # both in allocator units (see reclaimable_value_len).
            freed = self.reclaimable_value_len(node)
            self.tree_core.component_evictable_size_[self.component_type] -= freed
            # NOTE: cd.value = None is deferred to _cascade_evict (Full as trigger)
            # because SWA's free_swa still needs to read Full.value.
            # cd.value = None

        # Host layer
        if EvictLayer.HOST in target and cd.host_value is not None:
            host_freed = len(cd.host_value)
            host_frees[self.component_type].append(cd.host_value)
            cd.host_value = None
        return freed, host_freed

    def eviction_priority(self, is_leaf: bool) -> int:
        return 0 if is_leaf else 2

    def _session_ref_eviction_strategy(self, node: UnifiedTreeNode):
        ref = self.session_ref(node)
        return ref > 0, ref, self.tree_core.eviction_strategy.get_priority(node)

    def _evict_device_start(self, request_cnt: int) -> None:
        self._ensure_eviction_strategy()
        self._evict_device_request_cnt = request_cnt
        self._evict_device_last_node = None
        self._declined_device_nodes.clear()
        self._evict_device_heap = self._ensure_persistent_heap(
            self._device_eviction_heap, self.tree_core.evictable_device_leaves
        )
        if self._supports_persistent_heap():
            self._device_eviction_heap = self._evict_device_heap

    def _evict_device_next_node(
        self,
        tracker: dict[ComponentType, int],
        device_frees: dict[ComponentType, list[torch.Tensor]],
        host_frees: dict[ComponentType, list[torch.Tensor]],
        cache_actions: list[CacheAction | ComponentAction],
    ) -> Optional[NodeId]:
        ct = self.component_type
        lv = self._evict_device_last_node
        if (
            lv is not None
            and lv.parent is not None
            and self.tree_core._is_device_walk_candidate(lv.parent)
        ):
            self._push_leaf_if_active(self._evict_device_heap, lv.parent)
        self._evict_device_last_node = None
        heap = self._evict_device_heap
        is_candidate = self.tree_core._is_device_walk_candidate
        get_prio = self.session_ref_eviction_strategy
        persistent = self._supports_persistent_heap()
        while tracker[ct] < self._evict_device_request_cnt and heap:
            prio, x = heapq.heappop(heap)
            if not is_candidate(x):
                continue
            if persistent:
                cur_prio = get_prio(x)
                if cur_prio != prio:
                    heapq.heappush(heap, (cur_prio, x))
                    continue
            self._evict_device_last_node = x
            return x.id
        return None

    def _evict_device_end(self) -> None:
        if self._supports_persistent_heap() and self._device_eviction_heap is not None:
            for n in self._declined_device_nodes:
                if n in self.tree_core.evictable_device_leaves:
                    self._push_leaf_if_active(self._device_eviction_heap, n)
        else:
            self._device_eviction_heap = None
            self._host_eviction_heap = None
        self._declined_device_nodes.clear()
        self._evict_device_heap = []
        self._evict_device_last_node = None

    def on_device_leaf_added(self, node: UnifiedTreeNode) -> None:
        self._push_leaf_if_active(self._device_eviction_heap, node)

    def on_device_drop_declined(self, node: UnifiedTreeNode) -> None:
        if self._device_eviction_heap is not None:
            if self.is_evict_device_ongoing:
                self._declined_device_nodes.append(node)
            else:
                self._push_leaf_if_active(self._device_eviction_heap, node)

    def on_host_leaf_added(self, node: UnifiedTreeNode) -> None:
        self._push_leaf_if_active(self._host_eviction_heap, node)

    def drive_host_eviction(
        self,
        num_tokens: int,
        tracker: dict[ComponentType, int],
        device_frees: dict[ComponentType, list[torch.Tensor]],
        host_frees: dict[ComponentType, list[torch.Tensor]],
        cache_actions: list[CacheAction | ComponentAction],
    ) -> None:
        """Evict host leaves to free KV host pool space."""
        self._ensure_eviction_strategy()
        if tracker[self.component_type] >= num_tokens:
            return
        host_leaves = self.tree_core.evictable_host_leaves
        heap = self._ensure_persistent_heap(self._host_eviction_heap, host_leaves)
        persistent = self._supports_persistent_heap()
        # Keep _host_eviction_heap active for the loop so _evict_host_leaf
        # collapsing a parent triggers on_host_leaf_added onto this heap.
        self._host_eviction_heap = heap
        ct = self.component_type
        get_prio = self.session_ref_eviction_strategy
        try:
            while tracker[ct] < num_tokens and heap:
                prio, x = heapq.heappop(heap)
                if x not in host_leaves:
                    continue
                if persistent:
                    cur_prio = get_prio(x)
                    if cur_prio != prio:
                        heapq.heappush(heap, (cur_prio, x))
                        continue
                self.tree_core._evict_host_leaf(
                    x, tracker, device_frees, host_frees, cache_actions=cache_actions
                )
        finally:
            if not persistent:
                self._host_eviction_heap = None

    def acquire_component_lock(
        self,
        node: UnifiedTreeNode,
        result: IncLockRefResult,
        lock_host: bool = False,
    ) -> IncLockRefResult:
        ct = self.component_type

        # Only the last host node needs to be protected.
        if lock_host:
            cd = node.component_data[ct]
            # write_back mode: the anchor may be device-only (no host_value); pin it anyway.
            if cd.host_value is None and not self.tree_core.is_write_back:
                return result
            if cd.metadata.get("host_uuid") is None:
                cd.metadata["host_uuid"] = next_component_uuid(ct)
            result.set_lock_uuid(ct, cd.metadata["host_uuid"], lock_host=True)
            cd.host_lock_ref += 1
            self.tree_core._update_evictable_leaf_sets(node)
            return result

        root = self.tree_core.root_node
        cur = node

        # The bottom device-evicted segment is locked too (no ledger move —
        # nothing is on device); a load-back that materializes a value under
        # lock credits protected directly.
        while cur is not root and cur.component_data[ct].value is None:
            cur.component_data[ct].lock_ref += 1
            cur = cur.parent

        # Lock the device-on segment up to root
        delta = 0
        while cur is not root:
            cd = cur.component_data[ct]
            assert cd.value is not None, (
                f"FULL invariant broken: evicted ancestor {cur.id} above device-on segment"
            )
            if cd.lock_ref == 0:
                key_len = self.reclaimable_value_len(cur)
                self.tree_core.component_evictable_size_[ct] -= key_len
                self.tree_core.component_protected_size_[ct] += key_len
                delta += key_len
            cd.lock_ref += 1
            self.tree_core.evictable_device_leaves.discard(cur)
            cur = cur.parent
        result.delta = delta
        return result

    def release_component_lock(
        self,
        node: UnifiedTreeNode,
        params: DecLockRefParams,
        lock_host: bool = False,
    ) -> None:
        ct = self.component_type
        if lock_host:
            if ct not in params.component_host_lock_uuids:
                # This receipt did not acquire the Full host component.
                return
            boundary_uuid = params.get_lock_uuid(ct, lock_host=True)
            assert boundary_uuid is not None, "Full host lock receipt has no boundary"
            while True:
                cd = node.component_data[ct]
                if cd.host_value is None and not self.tree_core.is_write_back:
                    return
                assert cd.host_lock_ref > 0, (
                    f"Full host segment release hit host_lock_ref=0 on node {node.id}"
                )
                cd.host_lock_ref -= 1
                self.tree_core._update_evictable_leaf_sets(node)
                if cd.metadata.get("host_uuid") == boundary_uuid:
                    break
                assert node.parent is not None, (
                    f"Full host lock boundary {boundary_uuid} is not an ancestor "
                    f"of receipt anchor {params.node_id}"
                )
                node = node.parent
            return

        root = self.tree_core.root_node
        cur = node
        while cur != root:
            cd = cur.component_data[ct]
            assert cd.lock_ref > 0, (
                f"FULL segment release hit lock_ref=0 on node {cur.id}"
            )
            if cd.lock_ref == 1 and cd.value is not None:
                key_len = self.reclaimable_value_len(cur)
                self.tree_core.component_evictable_size_[ct] += key_len
                self.tree_core.component_protected_size_[ct] -= key_len
            cd.lock_ref -= 1
            if cd.lock_ref == 0:
                self.tree_core._update_evictable_leaf_sets(cur)
            cur = cur.parent

    # ---- HiCache Hooks ----

    def build_hicache_transfers(
        self,
        node: Optional[UnifiedTreeNode],
        phase: CacheTransferPhase,
        *,
        mamba_pool_idx: Optional[torch.Tensor] = None,
        host_indices: Optional[torch.Tensor] = None,
        token_ids: Optional[Sequence[int]] = None,
        prefetch_tokens: int = 0,
        staging_tokens: int = 0,
        last_hash: Optional[str] = None,
        # Buffer-mode PREFETCH describes prefix_key without a resident node.
        prefix_key: Optional[RadixKey] = None,
    ) -> Optional[list[PoolTransfer]]:
        ct = self.component_type

        if phase == CacheTransferPhase.BACKUP_HOST:
            # Full KV backup is handled by the main flow
            # (cache_controller.write on host_value directly).
            # No extra PoolTransfer needed.
            return None

        if phase == CacheTransferPhase.LOAD_BACK:
            assert node is not None
            # `node` is best_match_node. FULL device evict only from leaves,
            # so once we hit a device-on node, everything above is also device-on
            backed_up: list[torch.Tensor] = []
            nodes: list = []
            cur = node
            while cur.evicted:
                cd = cur.component_data[ct]
                assert cd.host_value is not None
                backed_up.append(cd.host_value)
                nodes.append(cur)
                cur = cur.parent
            backed_up.reverse()
            nodes.reverse()
            return [
                PoolTransfer(
                    name=PoolName.KV,
                    host_indices=(
                        torch.cat(backed_up)
                        if backed_up
                        else torch.empty((0,), dtype=torch.int64, device="cpu")
                    ),
                    device_indices=None,
                    nodes_to_load=[n.id for n in nodes],
                )
            ]

        return None

    def commit_hicache_transfer(
        self,
        node: UnifiedTreeNode,
        phase: CacheTransferPhase,
        transfers: list[PoolTransfer] = (),
        *,
        cache_actions: list[CacheAction | ComponentAction],
        insert_result: Optional[InsertResult] = None,
        pool_storage_result: Optional[PoolTransferResult] = None,
    ) -> None:
        ct = self.component_type

        if phase == CacheTransferPhase.BACKUP_HOST:
            if transfers and transfers[0].host_indices is not None:
                node.component_data[ct].host_value = transfers[0].host_indices.clone()

        elif phase == CacheTransferPhase.LOAD_BACK:
            if not transfers or transfers[0].device_indices is None:
                self.tree_core._update_evictable_leaf_sets(node)
                return

            xfer = transfers[0]
            device_indices = xfer.device_indices
            loaded = [
                self.tree_core.node_by_id(nid) for nid in xfer.nodes_to_load or []
            ]
            chain_len = sum(len(n.component_data[ct].host_value) for n in loaded)
            assert len(device_indices) == chain_len, (
                f"load-back filled {len(device_indices)} device slots for a chain "
                f"of {chain_len} host tokens"
            )
            offset = 0
            for n in loaded:
                cd = n.component_data[ct]
                was_evicted = cd.value is None
                n_len = len(cd.host_value)
                cd.value = device_indices[offset : offset + n_len].clone()
                offset += n_len
                if was_evicted and n.parent is not None:
                    n.parent.device_child_count += 1
                # Full uses leaf sets, not LRU. A value materialized under
                # lock is protected; the last release moves it to evictable.
                ledger = self.reclaimable_value_len(n)
                if cd.lock_ref > 0:
                    self.tree_core.component_protected_size_[ct] += ledger
                else:
                    self.tree_core.component_evictable_size_[ct] += ledger
            for n in loaded:
                self.tree_core._update_evictable_leaf_sets(n)
            if loaded and loaded[0].parent is not None:
                self.tree_core._update_evictable_leaf_sets(loaded[0].parent)

            self.tree_core._update_evictable_leaf_sets(node)

    def build_external_linker_transfer(
        self,
        phase: LinkerTransferPhase,
        node: Optional[UnifiedTreeNode],
        keys: Optional[Sequence[str]],
    ) -> Optional[PoolTransfer]:
        if phase == LinkerTransferPhase.OFFLOAD:
            if node is None or not node.hash_value:
                return None
            value = node.component_data[self.component_type].value
            if value is None:
                return None
            return PoolTransfer(
                name=PoolName.KV,
                device_indices=value.to(torch.int64),
                keys=list(node.hash_value),
            )

        if not keys:
            return None

        if phase == LinkerTransferPhase.LOOKUP:
            return PoolTransfer(name=PoolName.KV, keys=list(keys))

        if phase == LinkerTransferPhase.LOAD:
            storage, sub_pool = self.storage_and_sub_pool()
            num_tokens = len(keys) * self.cache.page_size
            if not storage.units_fit(sub_pool, num_tokens):
                self.cache.evict_for_alloc(KVDemand(full_tokens=num_tokens))
            slots = storage.take_units(sub_pool, num_tokens)
            if slots is None:
                return None

            return PoolTransfer(
                name=PoolName.KV,
                device_indices=slots.to(torch.int64),
                keys=list(keys),
            )

    def update_external_linker_load(
        self,
        phase: ExternalLinkerLoadPhase,
        req: Req,
        full_transfer: PoolTransfer,
        transfer: PoolTransfer,
        prefix_len: int,
    ) -> Optional[PoolTransfer]:
        if phase == ExternalLinkerLoadPhase.ABORT:
            storage, sub_pool = self.storage_and_sub_pool()
            storage.release_taken(sub_pool, transfer.device_indices)
            return None
        return transfer

    def free_host_values(self, host_values: list[torch.Tensor]) -> None:
        if self._full_kv_pool_host is None:
            return
        for host_value in host_values:
            self.cache.host_pool_group.free(host_value, pool=PoolName.KV)

    def apply_component_action(self, action: ComponentAction) -> None:
        if isinstance(action, UpdatePendingBackupOnNodeSplit):
            # Custom FULL components track buffer-write dependencies.
            pass
        elif isinstance(action, FreeComponentDeviceSlot):
            storage, sub_pool = self.storage_and_sub_pool()
            for indices, phase in map(unpack_device_kv_slots, action.indices):
                # tree values are page-aligned copies of a kv row: page-exact segments
                storage.free_units(sub_pool, indices, rotation_base=phase)
        else:
            raise AssertionError(
                f"FullComponent: unhandled ComponentAction {type(action).__name__}"
            )
