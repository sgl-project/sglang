from __future__ import annotations

import heapq
import logging
import os
from typing import TYPE_CHECKING, Callable, Iterator, Optional, Sequence

import torch

from sglang.srt.mem_cache.base_prefix_cache import (
    DecLockRefParams,
    EvictParams,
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
from sglang.srt.mem_cache.unified_cache.cache_action import (
    FreeComponentDeviceSlot,
    UpdatePendingBackupOnNodeSplit,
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
    from sglang.srt.managers.schedule_batch import Req
    from sglang.srt.mem_cache.radix_cache import RadixKey
    from sglang.srt.mem_cache.unified_cache.cache_action import (
        CacheAction,
        ComponentAction,
    )
    from sglang.srt.mem_cache.unified_cache.unified_tree_core import UnifiedTreeNode
    from sglang.srt.mem_cache.unified_cache.unified_tree_core_interface import NodeId


logger = logging.getLogger(__name__)
# One host-eviction heap per device-eviction walk instead of one rebuild per call.
_WALK_HEAP = os.environ.get("SGLANG_HICACHE_HOST_EVICT_WALK_HEAP", "0") == "1"
_WALK_HEAP_VERIFY = (
    os.environ.get("SGLANG_HICACHE_HOST_EVICT_WALK_HEAP_VERIFY", "0") == "1"
)
_walk_heap_logged = [False]


class FullComponent(TreeComponent):
    component_type = ComponentType.FULL
    _hw_on = False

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

    def _ensure_eviction_strategy(self) -> None:
        if self.session_ref_eviction_strategy is None:
            self.session_ref_eviction_strategy = (
                self.tree_core.eviction_strategy.get_priority
            )

    def _dec_session_coverage(self, session_id: str, leaf: UnifiedTreeNode) -> None:
        node = leaf
        while node is not None and node is not self.tree_core.root_node:
            cd = node.component_data[self.component_type]
            assert cd.session_ref > 0
            cd.session_ref -= 1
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

    def redistribute_on_node_split(
        self, new_parent: UnifiedTreeNode, child: UnifiedTreeNode
    ):
        ct = self.component_type
        new_parent.component_data[ct].lock_ref = child.component_data[ct].lock_ref
        new_parent.component_data[ct].session_ref = child.component_data[ct].session_ref
        child_cd = child.component_data[ct]
        new_parent.component_data[ct].host_lock_ref = child_cd.host_lock_ref
        # A Full host lock starts as a one-node segment. Splitting that node
        # extends the segment through the inserted prefix, so its boundary
        # moves to the prefix's older edge just like the SWA segment boundary.
        host_uuid = child_cd.metadata.pop("host_uuid", None)
        if host_uuid is not None:
            new_parent.component_data[ct].metadata["host_uuid"] = host_uuid
        assert new_parent.component_data[ct].session_ids is None
        split_len = len(new_parent.key)
        if child_cd.value is not None:
            new_parent.component_data[ct].value = child_cd.value[:split_len].clone()
            child_cd.value = child_cd.value[split_len:].clone()
        if child_cd.host_value is not None:
            new_parent.component_data[ct].host_value = child_cd.host_value[
                :split_len
            ].clone()
            child_cd.host_value = child_cd.host_value[split_len:].clone()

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
            device_frees[self.component_type].append(cd.value)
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
        if _WALK_HEAP and self._hw_supported():
            self._hw_open()
        self._evict_device_heap = [
            (self.session_ref_eviction_strategy(n), n)
            for n in self.tree_core.evictable_device_leaves
        ]
        heapq.heapify(self._evict_device_heap)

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
            heapq.heappush(
                self._evict_device_heap,
                (self.session_ref_eviction_strategy(lv.parent), lv.parent),
            )
        self._evict_device_last_node = None
        while tracker[ct] < self._evict_device_request_cnt and self._evict_device_heap:
            _, x = heapq.heappop(self._evict_device_heap)
            if not self.tree_core._is_device_walk_candidate(x):
                continue
            self._evict_device_last_node = x
            return x.id
        return None

    def _evict_device_end(self) -> None:
        self._evict_device_heap = []
        self._evict_device_last_node = None
        if self._hw_on:
            self._hw_close()

    def _host_eviction_walk(
        self, parent_ready: Callable[[UnifiedTreeNode, UnifiedTreeNode], bool]
    ) -> Iterator[UnifiedTreeNode]:
        """Yield host leaves coldest-first. After each yield a parent is pushed
        when ``parent_ready(child, parent)`` says it has become a host leaf."""
        self._ensure_eviction_strategy()
        heap = [
            (self.session_ref_eviction_strategy(n), n)
            for n in self.tree_core.evictable_host_leaves
        ]
        heapq.heapify(heap)
        while heap:
            _, x = heapq.heappop(heap)
            yield x
            p = x.parent
            if p is not None and parent_ready(x, p):
                heapq.heappush(heap, (self.session_ref_eviction_strategy(p), p))

    def drive_host_eviction(
        self,
        num_tokens: int,
        tracker: dict[ComponentType, int],
        device_frees: dict[ComponentType, list[torch.Tensor]],
        host_frees: dict[ComponentType, list[torch.Tensor]],
        cache_actions: list[CacheAction | ComponentAction],
    ) -> None:
        """Evict host leaves to free KV host pool space."""
        if self._hw_on:
            return self._drive_host_eviction_walk_heap(
                num_tokens, tracker, device_frees, host_frees, cache_actions
            )
        ct = self.component_type
        leaves = self.tree_core.evictable_host_leaves
        for x in self._host_eviction_walk(lambda _child, p: p in leaves):
            if tracker[ct] >= num_tokens:
                break
            if x not in leaves:
                continue
            self.tree_core._evict_host_leaf(
                x, tracker, device_frees, host_frees, cache_actions=cache_actions
            )

    # ==== SGLANG_HICACHE_HOST_EVICT_WALK_HEAP ====
    # drive_host_eviction rebuilds a heap over every evictable host leaf on each call, and a
    # host-full device-eviction walk calls it once per victim. Inside a walk this keeps one heap:
    # leaves that joined since the last call are pushed, entries that left are skipped at pop, and
    # an entry whose stored key is stale is re-pushed with its current key. The keys
    # (last_access_time from the global counter) are unique and never decrease, so a popped entry
    # whose stored key equals its current key is the minimum of the current leaves: the same victim,
    # in the same order, as the per-call rebuild.

    def _hw_supported(self) -> bool:
        """Exactness needs unique, never-decreasing keys: plain LRU (last_access_time from the
        global counter), no session-ref strategy, no joint LRU (it restores older suffix times)."""
        ok = (
            self.session_ref_eviction_strategy is None
            or self.session_ref_eviction_strategy
            == getattr(self.tree_core.eviction_strategy, "get_priority", None)
        ) and (
            type(self.tree_core.eviction_strategy).__name__ == "LRUStrategy"
            and getattr(self.tree_core, "joint_lru", None) is None
        )
        if not ok and not _walk_heap_logged[0]:
            _walk_heap_logged[0] = True
            logger.warning(
                "SGLANG_HICACHE_HOST_EVICT_WALK_HEAP ignored: needs LRU eviction without "
                "session-ref or joint LRU"
            )
        return ok

    def _hw_open(self) -> None:
        self._ensure_eviction_strategy()
        self._hw_heap = []
        self._hw_live = set()
        self._hw_on = True
        if not hasattr(self, "_hw_stats"):
            self._hw_stats = dict(
                walks=0, calls=0, victims=0, keys=0, stale=0, bad=0, ties=0
            )
        self._hw_stats["walks"] += 1
        if not _walk_heap_logged[0]:
            _walk_heap_logged[0] = True
            logger.info(
                "HiCache host eviction: one heap per device-eviction walk "
                "(SGLANG_HICACHE_HOST_EVICT_WALK_HEAP) verify=%d",
                _WALK_HEAP_VERIFY,
            )

    def _hw_close(self) -> None:
        self._hw_on = False
        self._hw_heap = []
        self._hw_live = set()
        st = self._hw_stats
        if _WALK_HEAP_VERIFY and st["walks"] % 200 == 0:
            (logger.error if st["bad"] else logger.info)(
                "HOST_EVICT_WALK_HEAP_VERIFY walks=%d calls=%d victims=%d keys=%d stale=%d bad=%d ties=%d",
                st["walks"],
                st["calls"],
                st["victims"],
                st["keys"],
                st["stale"],
                st["bad"],
                st["ties"],
            )

    def _drive_host_eviction_walk_heap(
        self, num_tokens, tracker, device_frees, host_frees, cache_actions
    ) -> None:
        ct = self.component_type
        leaves = self.tree_core.evictable_host_leaves
        heap, live, st = self._hw_heap, self._hw_live, self._hw_stats
        prio = self.session_ref_eviction_strategy
        st["calls"] += 1
        # live = the per-call rebuild's heap members: the leaves now, then parents pushed below.
        live -= live - leaves
        added = leaves - live
        for n in added:
            heapq.heappush(heap, (prio(n), n))
        live |= added
        st["keys"] += len(added)
        cand = set(leaves) if _WALK_HEAP_VERIFY else None
        while heap and tracker[ct] < num_tokens:
            key, x = heapq.heappop(heap)
            if x not in leaves:
                if x in live:
                    # Left the leaves during this call: the rebuild still yields it and pushes its parent.
                    live.discard(x)
                    self._hw_push_parent(x, leaves, live, heap, prio, cand)
                continue
            cur = prio(x)
            st["keys"] += 1
            if cur != key:
                st["stale"] += 1
                heapq.heappush(heap, (cur, x))
                continue
            live.discard(x)
            if cand is not None:
                self._hw_verify(x, cur, cand, leaves, prio)
            st["victims"] += 1
            self.tree_core._evict_host_leaf(
                x, tracker, device_frees, host_frees, cache_actions=cache_actions
            )
            self._hw_push_parent(x, leaves, live, heap, prio, cand)

    def _hw_push_parent(self, x, leaves, live, heap, prio, cand) -> None:
        p = x.parent
        if p is not None and p in leaves:
            if cand is not None:
                cand.add(p)
            if p not in live:
                heapq.heappush(heap, (prio(p), p))
                live.add(p)
                self._hw_stats["keys"] += 1

    def _hw_verify(self, x, key, cand, leaves, prio) -> None:
        best = None
        ties = 0
        for n in cand:
            if n in leaves:
                k = prio(n)
                if best is None or k < best[0]:
                    best, ties = (k, n), 0
                elif k == best[0]:
                    ties += 1
        st = self._hw_stats
        st["ties"] += ties
        if best is None or best[1] is not x:
            st["bad"] += 1
            if st["bad"] <= 5:
                logger.error(
                    "HOST_EVICT_WALK_HEAP_VERIFY_FAIL victim=%s key=%r expected=%s key=%r",
                    getattr(x, "id", x),
                    key,
                    getattr(best[1], "id", None) if best else None,
                    best[0] if best else None,
                )

    def peek_host_eviction_candidates(
        self, num_tokens: int
    ) -> list[tuple[NodeId, int, Optional[list[str]]]]:
        """drive_host_eviction's order without the eviction: a parent joins the
        heap once every child has been taken, mirroring the leaf cascade."""
        tc = self.tree_core
        children_left: dict[UnifiedTreeNode, int] = {}

        def parent_ready(child: UnifiedTreeNode, p: UnifiedTreeNode) -> bool:
            left = children_left.get(p, len(p.children)) - 1
            children_left[p] = left
            return left == 0 and tc._is_host_leaf(p, ignore_children=True)

        out: list[tuple[NodeId, int, Optional[list[str]]]] = []
        covered = 0
        for x in self._host_eviction_walk(parent_ready):
            if covered >= num_tokens:
                break
            n = len(x.key)
            out.append((x.id, n, x.hash_value))
            covered += n
        return out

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
                n_len = len(cd.host_value)
                cd.value = device_indices[offset : offset + n_len].clone()
                offset += n_len
                # Full uses leaf sets, not LRU. A value materialized under
                # lock is protected; the last release moves it to evictable.
                ledger = self.reclaimable_value_len(n)
                if cd.lock_ref > 0:
                    self.tree_core.component_protected_size_[ct] += ledger
                else:
                    self.tree_core.component_evictable_size_[ct] += ledger
                self.tree_core._update_evictable_leaf_sets(n)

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
            shortfall = max(0, num_tokens - storage.available_units(sub_pool))
            if shortfall:
                self.cache.evict(EvictParams(num_tokens=shortfall))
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
            for indices in action.indices:
                # tree values are page-aligned copies of a kv row: page-exact segments
                storage.free_units(sub_pool, indices)
        else:
            raise AssertionError(
                f"FullComponent: unhandled ComponentAction {type(action).__name__}"
            )
