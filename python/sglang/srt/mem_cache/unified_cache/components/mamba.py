from __future__ import annotations

import heapq
import math
from dataclasses import replace
from typing import TYPE_CHECKING, Callable, Optional, Sequence

import torch

from sglang.srt.mem_cache.base_prefix_cache import (
    DecLockRefParams,
    EvictParams,
    IncLockRefResult,
    InsertParams,
    InsertResult,
    MatchPrefixParams,
    MatchResult,
)
from sglang.srt.mem_cache.evict_policy import StateCostStrategy
from sglang.srt.mem_cache.hicache_storage import (
    PoolHitPolicy,
    PoolName,
    PoolTransfer,
    PoolTransferResult,
)
from sglang.srt.mem_cache.kv.alloc.demand import KVDemand
from sglang.srt.mem_cache.kv.plan import TREE_STATE
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.unified_cache.cache_action import (
    FreeComponentDeviceSlot,
    FreeComponentHostSlot,
    MambaEvictExcessPathStates,
)
from sglang.srt.mem_cache.unified_cache.component_type import (
    BASE_COMPONENT_TYPE,
    ComponentType,
)
from sglang.srt.mem_cache.unified_cache.components.base import (
    BufferLoadBackContext,
    CacheTransferPhase,
    EvictLayer,
    ExternalLinkerLoadPhase,
    InternalStateBackup,
    LinkerTransferPhase,
    LRURefreshPhase,
    PrepareLoadBackResult,
    PreparePrefetchResult,
    TreeComponent,
    get_and_increase_time_counter,
)
from sglang.srt.mem_cache.unified_cache.unified_tree_core_interface import (
    BaseEvictionResult,
)
from sglang.srt.runtime_context import get_disagg, get_exec

if TYPE_CHECKING:
    from sglang.srt.managers.req import Req
    from sglang.srt.mem_cache.cache_init_params import CacheInitParams
    from sglang.srt.mem_cache.kv.plan import TreeSlot
    from sglang.srt.mem_cache.unified_cache.cache_action import (
        CacheAction,
        ComponentAction,
    )
    from sglang.srt.mem_cache.unified_cache.unified_tree_core import UnifiedTreeNode
    from sglang.srt.mem_cache.unified_cache.unified_tree_core_interface import NodeId
    from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache


def branching_checkpoint_depth(
    full_kv_hit_length: int, mamba_boundary_len: int, checkpoint_grid: int
) -> Optional[int]:
    """The branch checkpoint depth: the last ``checkpoint_grid`` multiple
    within the full-KV hit, when past ``mamba_boundary_len``; else None."""
    aligned = full_kv_hit_length // checkpoint_grid * checkpoint_grid
    return aligned if aligned > mamba_boundary_len else None


class MambaComponent(TreeComponent):
    component_type = ComponentType.MAMBA
    family = TREE_STATE
    # Subclasses that skip this __init__ (MLX auxiliary state) keep the LRU walk.
    state_cost: Optional[StateCostStrategy] = None
    # Nothing parked, for the same subclasses (they reach _try_alloc_mamba_slot).
    _parked: Sequence = ()
    _step = 0

    def __init__(
        self, cache: UnifiedRadixCache, params: CacheInitParams, slot: TreeSlot
    ):

        assert params.req_to_token_pool.holds_state_slots, (
            "MambaComponent requires a request table with state slots, got "
            f"{type(params.req_to_token_pool)}"
        )
        # Without the extra buffer only the sequence-end state exists, so a cached
        # state needs page 1; a disabled tree caches none.
        if not params.enable_mamba_extra_buffer and not params.disable:
            assert params.page_size == 1, (
                f"MambaComponent requires page_size=1 when mamba_extra_buffer is disabled, got {params.page_size}"
            )
        super().__init__(cache, params, slot)
        self.mamba_cache_chunk_size = slot.checkpoint_interval
        # params.page_size is the tree page the allocator actually uses, already
        # widened by dcp_size, so it is the one grid a checkpoint depth can land on.
        self.mamba_checkpoint_grid = math.lcm(
            slot.checkpoint_interval, params.page_size
        )
        mamba = get_exec().mamba
        self.mamba_max_states_per_path = mamba.mamba_path_state_cap
        self.checkpoints_level = mamba.hybrid_cache_checkpoints_level
        policy = mamba.hybrid_cache_checkpoint_policy
        self.publishes_prompt_end = policy != "decode"
        self.prompt_only = self.checkpoints_level == 2 and policy == "prefill"
        # --radix-eviction-policy state_cost: None keeps the LRU walk.
        self.state_cost = (
            StateCostStrategy(**(params.eviction_policy_config or {}))
            if params.eviction_policy.lower() == "state_cost"
            else None
        )
        self._cost_watermark = 0.0
        self._cost_heap: list[tuple[float, int, UnifiedTreeNode]] = []
        from sglang.srt.mem_cache.kv_cache_configurator import (
            host_only_mamba_checkpoint,
        )

        self.host_only_checkpoint = host_only_mamba_checkpoint()
        # (scheduler step, tracking slot, copy done event) of finished requests'
        # checkpoints still being copied to host; see reap_parked_slots.
        self._parked: list = []
        self._step = 0
        # HiCache state
        self._mamba_pool_host = None  # set to host mamba pool when HiCache enabled

    def needs_incremental_backup(self, node: UnifiedTreeNode) -> bool:
        data = node.component_data[self.component_type]
        return data.value is not None and data.host_value is None

    def _inc_session_coverage(self, session_id: str, leaf: UnifiedTreeNode) -> None:
        cd = leaf.component_data[self.component_type]
        cd.session_ref += 1
        if cd.session_ref == 1:
            self._refresh_session_partition(leaf)

    def _dec_session_coverage(self, session_id: str, leaf: UnifiedTreeNode) -> None:
        cd = leaf.component_data[self.component_type]
        assert cd.session_ref > 0
        cd.session_ref -= 1
        if cd.session_ref == 0:
            self._refresh_session_partition(leaf)

    def _advance_session_coverage(
        self,
        session_id: str,
        leaf: UnifiedTreeNode,
        old_ancestor: Optional[UnifiedTreeNode],
    ) -> None:
        self._inc_session_coverage(session_id, leaf)
        if old_ancestor is not None:
            self._dec_session_coverage(session_id, old_ancestor)

    def _recede_session_coverage(
        self,
        session_id: str,
        leaf: UnifiedTreeNode,
        fallback: Optional[UnifiedTreeNode],
    ) -> None:
        self._dec_session_coverage(session_id, leaf)
        if fallback is not None:
            self._inc_session_coverage(session_id, fallback)

    def refresh_lru(
        self,
        phase: LRURefreshPhase,
        node: UnifiedTreeNode,
        root_node: UnifiedTreeNode,
    ) -> None:
        # A match consumes only best_match_node's mamba state (cf. inc_lock_ref,
        # which locks just this node's mamba value), unlike Full whose whole matched
        # path is reused as prefix. Refreshing ancestors would keep a whole session's
        # states adjacent in the mamba LRU and evict cold sessions wholesale, so touch
        # only the used state. New leaf states enter the LRU via
        # commit_insert_component_data, so the insert walk (WALKDOWN) is a no-op here.
        ct = self.component_type
        match phase:
            case LRURefreshPhase.WALKDOWN:
                return
            case LRURefreshPhase.MATCH_END:
                cd = node.component_data[ct]
                if cd.value is not None:
                    self.tree_core.lru_lists[ct].reset_node_mru(node)
                    self._cost_mark_used(node)
                fgdsf = getattr(self.tree_core, "flash_gdsf", None)
                if fgdsf is not None and (
                    cd.value is not None
                    or (self.tree_core.enable_hicache and cd.host_value is not None)
                ):
                    fgdsf.on_mamba_hit(node)
            case LRURefreshPhase.INSERT_END:
                return
            case _:
                raise ValueError(f"Unknown LRURefreshPhase: {phase}")

    def create_match_validator(
        self, match_device_only: bool = False
    ) -> Callable[[UnifiedTreeNode], bool]:
        ct = self.component_type
        # Host-only checkpoints never occupy a GPU slot. Counting the host
        # value as a device-prefix match keeps Full KV indices reachable.
        host_counts_as_device = self._mamba_host_only_checkpoint()
        if match_device_only and not host_counts_as_device:
            return lambda node: node.component_data[ct].value is not None

        # HiCache: evicted + backuped (host_value present) is also a valid match
        return lambda node: (
            node.component_data[ct].value is not None
            or node.component_data[ct].host_value is not None
        )

    def finalize_match_result_in_tree_core(
        self,
        result: MatchResult,
        params: MatchPrefixParams,
        value_chunks: list[torch.Tensor],
        best_value_len: int,
    ) -> MatchResult:
        last_node = result.best_match_node

        mamba_boundary_len = result.device_prefix_len + result.host_hit_length

        # Full KV may extend beyond the latest reusable Mamba state. The branching
        # point is the last Mamba-cache-chunk-aligned position within the Full-KV hit
        # that lies beyond the current Mamba boundary. With HiCache, incremental
        # persistence of a new branching state is eager only for write-through;
        # write-back preserves it when its device slot is evicted.
        branching_seqlen = branching_checkpoint_depth(
            result.full_kv_hit_length, mamba_boundary_len, self.mamba_checkpoint_grid
        )

        # HiCache: if mamba was evicted from device but has host backup,
        # ensure mamba_host_hit_length >= 1 so load_back is triggered.
        if self.has_host_value_only(last_node):
            result = result._replace(
                mamba_host_hit_length=max(result.mamba_host_hit_length, 1)
            )

        return result._replace(mamba_branching_seqlen=branching_seqlen)

    def finalize_match_result_in_cache(
        self, params: MatchPrefixParams, result: MatchResult
    ) -> MatchResult:
        # Copy-on-write the matched device mamba state into a per-request slot.
        if not params.cow_mamba:
            return result
        src_index = self.tree_core.get_component_device_value(
            result.best_match_node, self.component_type
        )
        if src_index is None:
            # A source from an earlier match of an unadmitted request may have
            # been evicted and its slot reused since; never carry it over.
            req = params.req
            if req is not None and req.kv.mamba_cow_src_index is not None:
                req.kv.mamba_cow_src_index = None
                # The slot kept from that match never received its copy.
                req.kv.mamba_needs_clear = req.kv.holds_mamba
            return result
        req = params.req
        assert req is not None
        # A deferred slot is bound with the row (`StateStorage.acquire`); the
        # staged copy still runs, as it does into a slot taken here.
        if not req.kv.holds_mamba and not params.defer_cow_slot:
            storage, sub_pool = self._state()
            dst_index = storage.take_state_slots(sub_pool, 1)
            if dst_index is None:
                # Pin the window via inc/dec_lock_ref so evict's SWA release
                # stops at this request's window boundary instead of walking to
                # root and over-decrementing locks held by other requests.
                lock_result = self.cache.inc_lock_ref(result.best_match_node)
                self.cache.evict_for_alloc(KVDemand(state_slots=1))
                dst_index = storage.take_state_slots(sub_pool, 1)
                self.cache.dec_lock_ref(
                    result.best_match_node, lock_result.to_dec_params()
                )
                assert dst_index is not None, "Can not alloc mamba cache"
            req.kv.mamba_pool_idx = dst_index[0]
        req.kv.mamba_cow_src_index = src_index
        req.kv.mamba_needs_clear = False
        return result

    def _mamba_host_only_checkpoint(self) -> bool:
        return self.host_only_checkpoint

    def _copy_mamba_slot_to_host(
        self, insert_params: InsertParams, slot: torch.Tensor
    ) -> None:
        host_pool = self._mamba_pool_host
        if host_pool is None:
            raise RuntimeError(
                "SGLANG_OPT_MAMBA_HOST_ONLY_CHECKPOINT requires "
                "--enable-hierarchical-cache"
            )
        host_indices = host_pool.alloc(1)
        if host_indices is None:
            self.cache.evict_host(1, ComponentType.MAMBA)
            host_indices = host_pool.alloc(1)
        if host_indices is None:
            raise RuntimeError(
                "Not enough host memory for a mamba host-only checkpoint"
            )
        device_indices = slot.reshape(-1).to(dtype=torch.int64)
        # A finished request's tracking slot is parked, not freed, until its copy lands;
        # when the host waits for the copy anyway, the slot is freed at once.
        park = (
            insert_params.mamba_host_src_freed
            and insert_params.mamba_host_src_keep_idx is not None
            and not self._host_waits_for_copy()
        )
        try:
            done = self._backup_mamba_slot(
                host_indices,
                device_indices,
                source_freed=insert_params.mamba_host_src_freed and not park,
                parked=park,
            )
        except Exception:
            self.free_host_values([host_indices])
            raise
        insert_params.mamba_host_copy_done = done
        if park:
            self._parked.append((self._step, slot.reshape(-1).clone(), done))
            insert_params.mamba_keep_idx = insert_params.mamba_host_src_keep_idx
            insert_params.mamba_host_parked = True
        insert_params.mamba_host_value = host_indices
        insert_params.mamba_host_src = None

    def parked_slot_count(self) -> int:
        return sum(int(slot.numel()) for _, slot, _ in self._parked)

    def reap_parked_slots(self, *, force: bool = False) -> None:
        """Free parked slots two scheduler steps after their copy was queued; counting
        steps, not polling events, frees the same slots on every rank."""
        if not force:
            self._step += 1
        if not self._parked:
            return
        keep = []
        storage, sub_pool = self._state()
        for step, slot, done in self._parked:
            if force or step <= self._step - 2:
                done.synchronize()
                storage.free_state_slots(sub_pool, slot)
            else:
                keep.append((step, slot, done))
        self._parked = keep

    def _host_waits_for_copy(self) -> bool:
        # The write-back fence's rule: without it some reader or writer of the slots
        # (a CPU thread, another stream) does not follow the streams that wait.
        return not self.cache._can_fence_write_back_on_streams()

    def _backup_mamba_slot(
        self,
        host_indices: torch.Tensor,
        device_indices: torch.Tensor,
        *,
        source_freed: bool,
        parked: bool = False,
    ):
        from sglang.srt.managers.cache_controller import CacheOperation

        controller = self.cache.cache_controller
        if controller is None or controller.l2_transfer_engine is None:
            raise RuntimeError(
                "SGLANG_OPT_MAMBA_HOST_ONLY_CHECKPOINT requires the hicache "
                "transfer engine"
            )
        engine = controller.l2_transfer_engine
        transfer = PoolTransfer(
            name=PoolName.MAMBA,
            host_indices=host_indices,
            device_indices=device_indices,
        )
        empty = host_indices.new_empty(0)
        operation = CacheOperation(empty, empty, node_id=-1, pool_transfers=[transfer])
        write_host, write_device, write_pools = controller._move_write_operation(
            operation
        )
        transfers = controller._l2_transfers(write_host, write_device, write_pools)
        completion = engine.submit_device_to_host(transfers)
        done = completion.finish_event
        if controller.kv_storage is not None:
            # A unified-pool page move reuses the slot's old bytes only after this read.
            controller.kv_storage.record_host_transfer(done, transfers, writes=False)
        if source_freed or self._host_waits_for_copy():
            # The slot is freed next, or nothing orders its next writer.
            done.synchronize()
            return done
        # Loads of the host slot, and the next forward of a request that keeps the
        # slot, wait on the copy on the GPU; a parked slot is freed only after its
        # reap waits on the host, so no stream writes it earlier.
        if not parked:
            for stream in self.cache._write_back_wait_streams():
                stream.wait_event(done)
        engine.host_to_device_stream.wait_event(done)
        return done

    def _stash_host_checkpoint_source(
        self,
        insert_params: InsertParams,
        slot: torch.Tensor,
        *,
        is_finished: bool,
        keep_idx: Optional[int] = None,
    ) -> None:
        insert_params.mamba_host_src = slot.reshape(-1).to(dtype=torch.int64)
        insert_params.mamba_host_src_freed = is_finished
        insert_params.mamba_host_src_keep_idx = keep_idx

    def materialize_host_only_checkpoint(
        self, insert_params: InsertParams, key
    ) -> bool:
        src = insert_params.mamba_host_src
        if src is None:
            return False
        if self._destination_has_mamba(key):
            insert_params.mamba_host_src = None
            return True
        self._copy_mamba_slot_to_host(insert_params, src)
        return False

    def _destination_has_mamba(self, key) -> bool:
        # Match only. This walk does not COW a GPU slot.
        if len(key) == 0:
            return False
        result = self.cache.tree_core.match_prefix(MatchPrefixParams(key=key))
        self.cache._apply_cache_actions(list(result.cache_actions))
        node = result.best_match_node
        if node is None:
            return False
        node_id = node if isinstance(node, int) else node.id
        paths = self.cache.tree_core.collect_path_info([node_id])
        if not paths or not paths[0] or paths[0][-1].path_end != len(key):
            return False
        ct = self.component_type
        if self.cache.tree_core.get_component_device_value(node_id, ct) is not None:
            return True
        return self.cache.tree_core.component_has_host_value_only(node_id, ct)

    def _release_unused_host_checkpoint(
        self,
        insert_result: Optional[InsertResult],
        insert_params: Optional[InsertParams],
    ) -> None:
        if insert_params is None or insert_params.mamba_host_value is None:
            return
        inserted = insert_result is not None and not insert_result.mamba_exist
        if not inserted:
            if insert_params.mamba_host_copy_done is not None:
                # Rare: the copy may still be writing the slot that is freed here.
                insert_params.mamba_host_copy_done.synchronize()
            self.free_host_values([insert_params.mamba_host_value])

    def _commit_host_only_checkpoint(
        self,
        node: UnifiedTreeNode,
        params: InsertParams,
        result: InsertResult,
        cache_actions: list[CacheAction | ComponentAction],
    ) -> None:
        ct = self.component_type
        cd = node.component_data[ct]
        if cd.host_value is not None or cd.value is not None:
            result.mamba_exist = True
            return
        self._publish_host_state(node, params.mamba_host_value.clone())
        cd.value = None
        host_lru = self.tree_core.host_lru_lists[ct]
        if not host_lru.in_list(node):
            host_lru.insert_mru(node)
            fgdsf = getattr(self.tree_core, "flash_gdsf", None)
            if fgdsf is not None:
                fgdsf.on_mamba_host_enter(node)
        node.last_access_time = get_and_increase_time_counter()
        result.mamba_exist = False
        self._emit_excess_path_states_eviction(node, cache_actions)

    def commit_insert_component_data(
        self,
        node: UnifiedTreeNode,
        is_new_leaf: bool,
        params: InsertParams,
        result: InsertResult,
        cache_actions: list[CacheAction | ComponentAction],
    ) -> None:
        if params.mamba_host_value is not None:
            assert params.mamba_value is None
            self._commit_host_only_checkpoint(node, params, result, cache_actions)
            return
        if params.mamba_value is None and params.allow_missing_mamba:
            result.mamba_exist = True
            return
        assert params.mamba_value is not None
        if is_new_leaf:
            self.tree_core.set_component_device_value(
                node.id, self.component_type, params.mamba_value
            )
            self._cost_mark_used(node)
            self._emit_excess_path_states_eviction(node, cache_actions)
            return
        if node.component_data[self.component_type].value is None:
            self.tree_core.set_component_device_value(
                node.id, self.component_type, params.mamba_value
            )
            fgdsf = getattr(self.tree_core, "flash_gdsf", None)
            if fgdsf is not None:
                fgdsf.on_mamba_insert(node, reused_prefix=True)
            node.last_access_time = get_and_increase_time_counter()
            self._cost_mark_used(node)
            self._cost_forget_gains(node)
            self._emit_excess_path_states_eviction(node, cache_actions)
            return
        self.tree_core.lru_lists[self.component_type].reset_node_mru(node)
        fgdsf = getattr(self.tree_core, "flash_gdsf", None)
        if fgdsf is not None:
            fgdsf.on_mamba_insert(node, reused_prefix=True)
        node.last_access_time = get_and_increase_time_counter()
        self._cost_mark_used(node)
        result.mamba_exist = True

    def _emit_excess_path_states_eviction(
        self,
        tail: UnifiedTreeNode,
        cache_actions: list[CacheAction | ComponentAction],
    ) -> None:
        """Defer the path-cap eviction so it runs after the insert's BackupKV."""
        if self.mamba_max_states_per_path < 0:
            return
        cache_actions.append(MambaEvictExcessPathStates(tail.id))

    def _evict_excess_path_states(
        self,
        tail: UnifiedTreeNode,
        device_frees: dict[ComponentType, list[torch.Tensor]],
        host_frees: dict[ComponentType, list[torch.Tensor]],
        cache_actions: list[CacheAction | ComponentAction],
    ) -> None:
        """Evict shallow eligible device checkpoints beyond the path cap.

        Full KV and any existing host backup are retained. The tail, forks (or
        the nearest state ancestor above a stateless fork), locked nodes
        (including a pending backup chain's write-through locks), and device
        leaves are preserved, so the cap is a best-effort soft limit. Freed
        slots are collected into the caller's dicts. With
        ``mamba_path_cap_counts_host``, host copies count toward the cap too and
        a capped state loses its host copy unless it is locked or in flight.
        """
        cap = self.mamba_max_states_per_path
        if cap < 0:
            return

        ct = self.component_type
        count_host = self.tree_core.mamba_path_cap_counts_host
        host_holders = self._mamba_host_only_checkpoint() or count_host
        holders: list[tuple[UnifiedTreeNode, bool]] = []
        seen_fork_below = False
        node = tail
        while node is not None and node is not self.tree_core.root_node:
            cd = node.component_data[ct]
            if cd.value is not None or (host_holders and cd.host_value is not None):
                holders.append((node, seen_fork_below))
                seen_fork_below = False
            elif len(node.children) > 1:
                seen_fork_below = True
            node = node.parent

        excess = len(holders) - cap
        if excess <= 0:
            return

        tracker = {component: 0 for component in self.cache.tree_components}
        for node, protects_fork in reversed(holders):
            if excess <= 0 or node is tail:
                break
            cd = node.component_data[ct]
            has_device = cd.value is not None
            if cd.lock_ref > 0 or len(node.children) != 1 or protects_fork:
                continue
            # With count_host, a host copy in flight (backup or load-back) also stays.
            host_freeable = cd.host_lock_ref == 0 and not (
                count_host
                and (
                    node.write_through_pending_id is not None
                    or node.load_back_pending_id is not None
                )
            )
            if not has_device and not host_freeable:
                continue
            if node in self.tree_core.evictable_device_leaves:
                continue
            free_host = (
                cd.host_value is not None
                and host_freeable
                and (count_host or not has_device)
            )
            for evict, target in (
                (has_device, EvictLayer.DEVICE),
                (free_host, EvictLayer.HOST),
            ):
                if not evict:
                    continue
                self.tree_core._evict_component_and_detach_lru(
                    node,
                    self,
                    device_frees,
                    host_frees,
                    target=target,
                    tracker=tracker,
                    cache_actions=cache_actions,
                )
                self.tree_core._cascade_evict(
                    node,
                    self,
                    tracker,
                    device_frees,
                    host_frees,
                    cache_actions=cache_actions,
                    target=target,
                )
            excess -= 1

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
        if cd.value is not None and cd.host_value is not None:
            self.tree_core.mamba_host_duplicates -= 1

        # Device layer
        if EvictLayer.DEVICE in target and cd.value is not None:
            device_frees[self.component_type].append(cd.value)
            freed = self.reclaimable_value_len(node)
            self.tree_core.component_evictable_size_[self.component_type] -= freed
            cd.value = None

        # Host layer
        host_lru = self.tree_core.host_lru_lists[self.component_type]
        if EvictLayer.HOST in target and cd.host_value is not None:
            host_freed = len(cd.host_value)
            host_frees[self.component_type].append(cd.host_value)
            cd.host_value = None
            if host_lru.in_list(node):
                host_lru.remove_node(node)

        # After device tombstone: if only host_value remains, insert into host LRU
        fgdsf = getattr(self.tree_core, "flash_gdsf", None)
        if (
            target is EvictLayer.DEVICE
            and cd.value is None
            and cd.host_value is not None
        ):
            if not host_lru.in_list(node):
                host_lru.insert_mru(node)
                if fgdsf is not None:
                    fgdsf.on_mamba_host_enter(node)

        if fgdsf is not None:
            fgdsf.state_changed(node)

        return freed, host_freed

    def _publish_host_state(
        self, node: UnifiedTreeNode, host_value: torch.Tensor
    ) -> None:
        node.component_data[self.component_type].host_value = host_value
        fgdsf = getattr(self.tree_core, "flash_gdsf", None)
        if fgdsf is not None:
            fgdsf.state_changed(node)

    def _evict_device_start(self, request_cnt: int) -> None:
        """Begin the device-eviction walk from this component's LRU cursor."""
        self._evict_device_request_cnt = request_cnt
        self._evict_device_use_flash_gdsf = (
            getattr(self.tree_core, "flash_gdsf", None) is not None
        )
        if self._evict_device_use_flash_gdsf:
            self._evict_device_cursor = None
            self._evict_device_visited = set()
            return
        self._evict_device_visited = None
        if self.state_cost is not None:
            self._cost_begin_walk()
            self._evict_device_cursor = None
        elif self.tree_core.enable_session_radix_cache:
            lru = self.tree_core.lru_lists[self.component_type]
            lru.cursor_begin()
            self._evict_device_cursor = lru.cursor_next()
        else:
            self._evict_device_cursor = self.tree_core.lru_lists[
                self.component_type
            ].get_lru_no_lock()

    def _evict_device_next_node(
        self,
        tracker: dict[ComponentType, int],
        device_frees: dict[ComponentType, list[torch.Tensor]],
        host_frees: dict[ComponentType, list[torch.Tensor]],
        cache_actions: list[CacheAction | ComponentAction],
    ) -> NodeId | InternalStateBackup | None:
        """Advance one device-eviction step and return a leaf, if selected.

        An internal tombstone is one complete step so the caller can apply its
        pending frees and recheck allocator capacity before the next mutation.
        If the previous node's eviction removed the cursor, the walk resumes
        from the partition sentinel with session refs on, else it restarts at
        the LRU tail.
        """
        if getattr(self, "_evict_device_use_flash_gdsf", False):
            ct = self.component_type
            if tracker[ct] >= self._evict_device_request_cnt:
                return None
            lru = self.tree_core.lru_lists[ct]
            fgdsf = self.tree_core.flash_gdsf
            x = fgdsf.pick_mamba_victim(
                lru, host=False, exclude=self._evict_device_visited
            )
            if x is None:
                return None
            self._evict_device_visited.add(x)
            assert x.component_data[ct].value is not None
            if x in self.tree_core.evictable_device_leaves:
                return x.id
            return self._evict_internal_state(
                x, tracker, device_frees, host_frees, cache_actions
            )
        if self.state_cost is not None:
            return self._cost_next_node(
                tracker, device_frees, host_frees, cache_actions
            )
        ct = self.component_type
        lru = self.tree_core.lru_lists[ct]
        enabled = self.tree_core.enable_session_radix_cache
        if self._evict_device_cursor is not None and not lru.in_list(
            self._evict_device_cursor
        ):
            self._evict_device_cursor = (
                lru.cursor_next() if enabled else lru.get_lru_no_lock()
            )
        if (
            tracker[ct] >= self._evict_device_request_cnt
            or self._evict_device_cursor is None
            or not lru.in_list(self._evict_device_cursor)
        ):
            return None

        x = self._evict_device_cursor
        assert x.component_data[ct].value is not None
        if x in self.tree_core.evictable_device_leaves and (
            not enabled or self._can_evict_leaf_atomically(x)
        ):
            self._evict_device_cursor = (
                lru.cursor_next() if enabled else lru.get_prev_no_lock(x)
            )
            return x.id
        if not enabled:
            self._evict_device_cursor = lru.get_prev_no_lock(x)
        backup = self._evict_internal_state(
            x, tracker, device_frees, host_frees, cache_actions
        )
        if backup is not None:
            return backup
        if enabled:
            self._evict_device_cursor = lru.cursor_next()
        return None

    def _evict_internal_state(
        self,
        x: UnifiedTreeNode,
        tracker: dict[ComponentType, int],
        device_frees: dict[ComponentType, list[torch.Tensor]],
        host_frees: dict[ComponentType, list[torch.Tensor]],
        cache_actions: list[CacheAction | ComponentAction],
    ) -> Optional[InternalStateBackup]:
        """Tombstone one internal state, or ask for its host backup first."""
        cd = x.component_data[self.component_type]
        if (
            self.tree_core.enable_hicache
            and self.tree_core.is_write_back
            and cd.host_value is None
            and x.component_data[BASE_COMPONENT_TYPE].value is not None
        ):
            # Keep the state live until the controller has attempted its host
            # backup (backuped covers Full KV only). Session cursors advance
            # after the resumed tombstone.
            return InternalStateBackup(node_id=x.id, num_tokens=1)
        self.tree_core._evict_component_and_detach_lru(
            x,
            self,
            target=EvictLayer.DEVICE,
            tracker=tracker,
            device_frees=device_frees,
            host_frees=host_frees,
            cache_actions=cache_actions,
        )
        self.tree_core._cascade_evict(
            x,
            self,
            tracker,
            device_frees=device_frees,
            host_frees=host_frees,
            cache_actions=cache_actions,
        )
        return None

    def _evict_device_end(self) -> None:
        """Clear the device-eviction walk cursor state."""
        if not getattr(self, "_evict_device_use_flash_gdsf", False):
            if self.state_cost is not None:
                self._cost_heap = []
            elif self.tree_core.enable_session_radix_cache:
                self.tree_core.lru_lists[self.component_type].cursor_end()
        self._evict_device_cursor = None
        self._evict_device_use_flash_gdsf = False
        self._evict_device_visited = None

    def _cost_mark_used(self, node: UnifiedTreeNode) -> None:
        """Stamp a state at the watermark: cached, resumed, or released by its
        last request."""
        if self.state_cost is not None:
            cd = node.component_data[self.component_type]
            cd.metadata["cost_stamp"] = self._cost_watermark

    def _cost_forget_gains(self, node: UnifiedTreeNode) -> None:
        """Drop the cached gains a state set on ``node`` can make too high: its
        own, which may predate a shallower state, and those of the nearest
        states below it. Their seeds fall to their stamps, a lower bound, so the
        walk recomputes them before trusting the order."""
        if self.state_cost is None:
            return
        ct = self.component_type
        node.component_data[ct].metadata.pop("cost_gain", None)
        stack = list(node.children.values())
        while stack:
            x = stack.pop()
            cd = x.component_data[ct]
            if cd.value is not None:
                cd.metadata.pop("cost_gain", None)
            else:
                stack.extend(x.children.values())

    def _cost_priority(self, node: UnifiedTreeNode) -> float:
        metadata = node.component_data[self.component_type].metadata
        return metadata.get("cost_stamp", self._cost_watermark) + metadata.get(
            "cost_gain", 0.0
        )

    def _cost_refresh_gain(self, node: UnifiedTreeNode) -> float:
        """Recompute the prefill to rebuild ``node`` from the nearest shallower
        device state, or from token 0 without one, and return its priority."""
        ct = self.component_type
        root = self.tree_core.root_node
        depth = 0
        gap = None
        x = node
        while x is not root:
            depth += len(x.key)
            x = x.parent
            if gap is None and x is not root and x.component_data[ct].value is not None:
                gap = depth
        fallback = 0 if gap is None else depth - gap
        metadata = node.component_data[ct].metadata
        metadata["cost_gain"] = self.state_cost.restore_cost(fallback, depth)
        return self._cost_priority(node)

    def _cost_begin_walk(self) -> None:
        """Seed the walk with the last known gains; a popped entry is rechecked,
        since evicting a shallower state during the walk raises its gain."""
        lru = self.tree_core.lru_lists[self.component_type]
        heap = []
        x = lru.get_lru_no_lock()
        while x is not None:
            heap.append((self._cost_priority(x), x.id, x))
            x = lru.get_prev_no_lock(x)
        heapq.heapify(heap)
        self._cost_heap = heap

    def _cost_is_candidate(self, node: UnifiedTreeNode) -> bool:
        cd = node.component_data[self.component_type]
        lru = self.tree_core.lru_lists[self.component_type]
        return cd.value is not None and cd.lock_ref == 0 and lru.in_list(node)

    def _cost_pop(self) -> Optional[UnifiedTreeNode]:
        heap = self._cost_heap
        while heap:
            priority, node_id, node = heapq.heappop(heap)
            if not self._cost_is_candidate(node):
                continue
            current = self._cost_refresh_gain(node)
            if current > priority:
                heapq.heappush(heap, (current, node_id, node))
                continue
            self._cost_watermark = max(self._cost_watermark, current)
            return node
        return None

    def _cost_next_node(
        self,
        tracker: dict[ComponentType, int],
        device_frees: dict[ComponentType, list[torch.Tensor]],
        host_frees: dict[ComponentType, list[torch.Tensor]],
        cache_actions: list[CacheAction | ComponentAction],
    ) -> NodeId | InternalStateBackup | None:
        """One eviction step in priority order, with the LRU walk's contract."""
        if tracker[self.component_type] >= self._evict_device_request_cnt:
            return None
        # A resumed backup that found its victim changed re-selects it here.
        x = self._evict_device_cursor
        self._evict_device_cursor = None
        if x is None or not self._cost_is_candidate(x):
            x = self._cost_pop()
        if x is None:
            return None
        if x in self.tree_core.evictable_device_leaves:
            return x.id
        return self._evict_internal_state(
            x, tracker, device_frees, host_frees, cache_actions
        )

    def acquire_component_lock(
        self,
        node: UnifiedTreeNode,
        result: IncLockRefResult,
        lock_host: bool = False,
    ) -> IncLockRefResult:
        ct = self.component_type
        if node is self.tree_core.root_node:
            return result
        cd = node.component_data[ct]
        value = cd.host_value if lock_host else cd.value
        # Tombstones are counted too; ledger/LRU track only data-bearing
        # nodes (a value materialized under lock is credited to protected
        # at the materialization site).
        if lock_host:
            if cd.host_lock_ref == 0 and value is not None:
                host_lru = self.tree_core.host_lru_lists[ct]
                if host_lru.in_list(node):
                    host_lru.remove_node(node)
            cd.host_lock_ref += 1
        else:
            if cd.lock_ref == 0 and value is not None:
                vlen = self.reclaimable_value_len(node)
                self.tree_core.component_evictable_size_[ct] -= vlen
                self.tree_core.component_protected_size_[ct] += vlen
            cd.lock_ref += 1
        return result

    def release_component_lock(
        self,
        node: UnifiedTreeNode,
        params: DecLockRefParams,
        lock_host: bool = False,
    ) -> None:
        ct = self.component_type
        if node is self.tree_core.root_node:
            return
        cd = node.component_data[ct]

        value = cd.host_value if lock_host else cd.value
        if lock_host:
            assert cd.host_lock_ref > 0, (
                f"Mamba release hit host_lock_ref=0 on node {node.id}"
            )
            cd.host_lock_ref -= 1
            if cd.host_lock_ref == 0:
                if cd.value is None and cd.host_value is not None:
                    host_lru = self.tree_core.host_lru_lists[ct]
                    if not host_lru.in_list(node):
                        host_lru.insert_mru(node)
                        fgdsf = getattr(self.tree_core, "flash_gdsf", None)
                        if fgdsf is not None:
                            fgdsf.on_mamba_host_enter(node)
                self.tree_core._update_evictable_leaf_sets(node)
            return

        assert cd.lock_ref > 0, f"Mamba release hit lock_ref=0 on node {node.id}"
        if cd.lock_ref == 1 and value is not None:
            vlen = self.reclaimable_value_len(node)
            self.tree_core.component_evictable_size_[ct] += vlen
            self.tree_core.component_protected_size_[ct] -= vlen
        cd.lock_ref -= 1
        if cd.lock_ref == 0:
            if value is not None:
                fgdsf = getattr(self.tree_core, "flash_gdsf", None)
                if fgdsf is not None:
                    fgdsf.on_mamba_release(node)
                self._cost_mark_used(node)
            self.tree_core._update_evictable_leaf_sets(node)

    def _try_alloc_mamba_slot(
        self,
        req: Optional[Req] = None,
        *,
        insert_params: Optional[InsertParams] = None,
        cache_len: int = 0,
    ) -> Optional[torch.Tensor]:
        storage, sub_pool = self._state()
        slot = storage.take_state_slots(sub_pool, 1)
        if slot is None:
            if insert_params is not None:
                assert req is not None
                if self._reuse_checkpoint(
                    req=req, params=insert_params, length=cache_len
                ):
                    return None
            if req is not None and get_exec().mamba.enable_mamba_extra_buffer_lazy:
                lock = req.lock
                ct = self.component_type
                if (
                    lock is not None
                    and not lock.swa_released
                    and ct not in lock.receipt.skipped_lock_components
                ):
                    # Prefill has consumed the COW source; retain only its KV locks.
                    self.cache.dec_lock_ref(
                        lock.node,
                        replace(
                            lock.receipt,
                            skipped_lock_components=tuple(
                                c for c in self.cache.tree_components if c != ct
                            ),
                        ),
                    )
                    lock.receipt.skipped_lock_components += (ct,)
            if self._parked:
                self.reap_parked_slots(force=True)
                slot = storage.take_state_slots(sub_pool, 1)
        if slot is None:
            self.cache.evict_for_alloc(KVDemand(state_slots=1))
            slot = storage.take_state_slots(sub_pool, 1)
        return slot

    def checkpoint_takes_state_slot(self, req: Req) -> bool:
        """Whether checkpointing the unfinished ``req`` up to its extend end
        (capped at ``bidir_prefix_len`` for bidir requests) takes a state slot
        (`prepare_for_caching_req`)."""
        if self._mamba_host_only_checkpoint():
            return False
        token_ids_len = min(len(req.full_untruncated_fill_ids), req.extend_end)
        if req.bidir_prefix_len >= 0:
            token_ids_len = min(token_ids_len, req.bidir_prefix_len)
        if self.cache.enable_mamba_extra_buffer:
            cache_len = req.kv.mamba_last_track_seqlen
        elif self.quantizes_checkpoints:
            return False
        else:
            cache_len = req.extend_end
        if cache_len is None or cache_len > token_ids_len:
            return False
        return not self._defers_checkpoint(req, token_ids_len, cache_len)

    def lease_checkpoint_state_slots(self, reqs: Sequence[Req]):
        """Lease in one take the slots checkpointing ``reqs`` takes one by
        one (`_try_alloc_mamba_slot`). A count off by a request costs only a
        slot given back or a take of its own, never a different decision."""
        storage, sub_pool = self._state()
        count = sum(1 for req in reqs if self.checkpoint_takes_state_slot(req))
        return storage.lease_state_slots(sub_pool, count)

    def _alloc_mamba_slot(self, req: Optional[Req] = None) -> torch.Tensor:
        """Allocate a slot required for request state or load-back."""
        slot = self._try_alloc_mamba_slot(req)
        assert slot is not None, "Can not alloc mamba cache"
        return slot

    def _state(self):
        """The storage whose state this component's values are, and the
        sub-pool they are slots of."""
        storage = self.cache.kv_storage()
        return storage, storage.tree_sub_pool(
            self.component_type.name, family=self.family
        )

    @property
    def quantizes_checkpoints(self) -> bool:
        storage, sub_pool = self._state()
        return storage.quantizes_checkpoints(sub_pool)

    def _reuse_checkpoint(self, *, req: Req, params: InsertParams, length: int) -> bool:
        length -= length % self.tree_core.page_size
        key = RadixKey.from_req(req, req.full_untruncated_fill_ids, limit=length)
        matched, node, depth = self.tree_core.match_full_device_prefix(key)
        if matched != length or depth != length:
            return False
        params.mamba_reuse_value = self.tree_core.get_component_device_value(
            node, self.component_type
        )
        return params.mamba_reuse_value is not None

    def _commit_int8_checkpoint(
        self,
        req: Req,
        params: InsertParams,
        cache_len: int,
        *,
        finished_state: Optional[torch.Tensor] = None,
    ) -> int:
        replacement = None
        if self.cache.enable_mamba_extra_buffer:
            if finished_state is None:
                replacement = self._try_alloc_mamba_slot(req)
                if replacement is None:
                    return self._skip_checkpoint(params=params, cache_len=cache_len)
            elif req.kv.mamba_last_track_seqlen is None:
                params.mamba_reuse_value = self.tree_core.get_component_device_value(
                    req.last_node, self.component_type
                )
                return cache_len

        storage, sub_pool = self._state()
        slot = storage.take_checkpoint_slot(sub_pool)
        if slot is None and not self._reuse_checkpoint(
            req=req, params=params, length=cache_len
        ):
            self.cache.evict(EvictParams(mamba_num=1))
            slot = storage.take_checkpoint_slot(sub_pool)
        if slot is None:
            if replacement is not None:
                storage.free_state_slots(sub_pool, replacement)
            if finished_state is not None:
                return cache_len if params.mamba_reuse_value is not None else 0
            return self._skip_checkpoint(params=params, cache_len=cache_len)

        if replacement is not None:
            src = storage.donate_tracking_slot(sub_pool, req, replacement)
        elif finished_state is not None:
            src = finished_state
        else:
            src = req.kv.mamba_pool_idx.view(-1)
        storage.store_checkpoint(sub_pool, src, slot)
        if replacement is not None:
            storage.free_state_slots(sub_pool, src)
        params.mamba_value = slot
        return cache_len

    def _skip_checkpoint(self, params: InsertParams, cache_len: int) -> int:
        if params.mamba_reuse_value is not None:
            return cache_len
        if (
            self.checkpoints_level == 2
            and self.publishes_prompt_end
            and (self.cache.enable_mamba_extra_buffer or self.quantizes_checkpoints)
            and not self.cache.window_slots()
        ):
            params.mamba_checkpoint_deferred = True
        else:
            params.mamba_checkpoint_dropped = True
        return 0

    def _free_mamba_value(self, mamba_value: torch.Tensor) -> None:
        storage, sub_pool = self._state()
        if storage.quantizes_checkpoints(sub_pool):
            storage.free_checkpoints(sub_pool, mamba_value)
        else:
            storage.free_state_slots(sub_pool, mamba_value)

    def _select_finished_checkpoint(
        self, req: Req, token_ids_len: int
    ) -> Optional[tuple[int, int]]:
        # None means donate nothing, not "no slot found".
        pool = self.cache.req_to_token_pool
        keep_idx = pool.get_mamba_ping_pong_keep_idx(req)
        cache_len = req.kv.mamba_last_track_seqlen
        if cache_len is None:
            # No new checkpoint in the final short chunk: re-touch the committed
            # prefix only while its device state survives. Decode may leave it
            # unlocked; an evicted state cannot use an untracked ping-pong slot.
            cache_len = 0
            if (
                self.tree_core.get_component_device_value(
                    req.last_node, self.component_type
                )
                is not None
            ):
                cache_len = req.kv.cache_protected_len

        if cache_len <= token_ids_len:
            return cache_len, keep_idx

        # Overshoot: the latest state ran past the key. The other slot always
        # holds a tensor; only this seqlen says whether a key can name it.
        previous_cache_len = req.kv.mamba_prev_track_seqlen
        if (
            pool.mamba_ping_pong_track_buffer_size != 2
            or previous_cache_len is None
            or previous_cache_len > token_ids_len
        ):
            return None
        return previous_cache_len, pool.get_mamba_ping_pong_other_idx(keep_idx)

    def _defers_checkpoint(
        self, req: Req, token_ids_len: int, checkpoint_len: int
    ) -> bool:
        if (
            self.checkpoints_level >= 3
            or self.cache.is_swa_enabled
            or req.shares_history
            or checkpoint_len == req.mamba_branching_seqlen
        ):
            return False
        # TODO: Publish streaming sessions' first-prompt FULL KV when KV-only
        # checkpoints are supported. Session handoff bypasses final insertion,
        # so deferred prompts currently remain private to their session.
        completed_len = req.extend_end if req.bidir_prefix_len >= 0 else token_ids_len
        prompt_len = len(req.origin_input_ids)
        if completed_len < prompt_len:
            return True
        if get_disagg().disaggregation_mode == "prefill":
            return False
        return not self.publishes_prompt_end or checkpoint_len > prompt_len

    # A state-only block-bidirectional prefill ends where its key ends,
    # so keeping its exact state spares later questions a recompute.
    def _track_state_only_end(self, req: Req, token_ids_len: int) -> None:
        if req.bidir_prefix_len != token_ids_len:
            return
        tracked = req.kv.mamba_last_track_seqlen
        live_len = max(req.kv.kv_committed_len, len(req.origin_input_ids))
        if (
            live_len != token_ids_len
            or not req.is_prefill_only
            or token_ids_len % self.tree_core.page_size != 0
            or tracked is None
            or not 0 < tracked < token_ids_len
            or req.kv.mamba_ping_pong_track_buffer is None
        ):
            return
        keep_idx = self.cache.req_to_token_pool.get_mamba_ping_pong_keep_idx(req)
        storage, sub_pool = self._state()
        storage.copy_state(
            sub_pool=sub_pool,
            src=req.kv.mamba_pool_idx.unsqueeze(0),
            dst=req.kv.mamba_ping_pong_track_buffer[keep_idx].unsqueeze(0),
        )
        req.kv.mamba_prev_track_seqlen = tracked
        req.kv.mamba_last_track_seqlen = token_ids_len

    def prepare_for_caching_req(
        self,
        req: Req,
        insert_params: InsertParams,
        token_ids_len: int,
        is_finished: bool,
    ) -> Optional[int]:
        if self.cache.enable_mamba_extra_buffer:
            cache_len = req.kv.mamba_last_track_seqlen
        else:
            cache_len = req.kv.kv_committed_len if is_finished else req.extend_end
            if is_finished:
                storage, sub_pool = self._state()
                replay_lag = storage.settle_replay(
                    sub_pool=sub_pool, slot=req.kv.mamba_pool_idx
                )
                if cache_len > token_ids_len or (
                    req.bidir_prefix_len >= 0 and replay_lag > 0
                ):
                    return 0
                cache_len -= replay_lag

        if is_finished:
            if self.cache.enable_mamba_extra_buffer:
                if req.bidir_prefix_len >= 0:
                    self._track_state_only_end(req=req, token_ids_len=token_ids_len)
                checkpoint = self._select_finished_checkpoint(req, token_ids_len)
                if checkpoint is None:
                    return 0
                cache_len, keep_idx = checkpoint
                if not self._mamba_host_only_checkpoint():
                    insert_params.mamba_keep_idx = keep_idx
                slot = req.kv.mamba_ping_pong_track_buffer[keep_idx]
            else:
                keep_idx = None
                slot = req.kv.mamba_pool_idx
            if self.prompt_only and cache_len > len(req.origin_input_ids):
                return 0
            active_value = slot.unsqueeze(-1).clone()
            if self._mamba_host_only_checkpoint():
                self._stash_host_checkpoint_source(
                    insert_params, active_value, is_finished=True, keep_idx=keep_idx
                )
                return cache_len
            if self.quantizes_checkpoints:
                return self._commit_int8_checkpoint(
                    req=req,
                    params=insert_params,
                    cache_len=cache_len,
                    finished_state=active_value,
                )
            insert_params.mamba_value = active_value
            return cache_len
        else:
            if cache_len is None:
                return 0
            if cache_len > token_ids_len or self._defers_checkpoint(
                req, token_ids_len, cache_len
            ):
                insert_params.mamba_checkpoint_deferred = True
                return 0
            if self._mamba_host_only_checkpoint():
                if self.cache.enable_mamba_extra_buffer:
                    keep_idx = (
                        self.cache.req_to_token_pool.get_mamba_ping_pong_keep_idx(req)
                    )
                    src_slot = req.kv.mamba_ping_pong_track_buffer[keep_idx]
                    # The host flag, not .item() behind the in-flight forward.
                    empty = req.kv.mamba_ping_pong_empty[keep_idx]
                else:
                    src_slot = req.kv.mamba_pool_idx
                    empty = int(src_slot.reshape(-1)[0].item()) < 0
                if empty:
                    return 0
                self._stash_host_checkpoint_source(
                    insert_params, src_slot, is_finished=False
                )
                return cache_len
            if self.quantizes_checkpoints:
                return self._commit_int8_checkpoint(
                    req=req, params=insert_params, cache_len=cache_len
                )

            slot = self._try_alloc_mamba_slot(
                req, insert_params=insert_params, cache_len=cache_len
            )
            if slot is None:
                return self._skip_checkpoint(params=insert_params, cache_len=cache_len)
            storage, sub_pool = self._state()
            if self.cache.enable_mamba_extra_buffer:
                slot = storage.donate_tracking_slot(sub_pool, req, slot)
            else:
                storage.copy_state(sub_pool, req.kv.mamba_pool_idx.unsqueeze(0), slot)
            insert_params.mamba_value = slot
            return cache_len

    def cleanup_after_caching_req(
        self,
        req: Req,
        is_finished: bool,
        insert_result: Optional[InsertResult] = None,
        insert_params: Optional[InsertParams] = None,
    ) -> None:
        if self._mamba_host_only_checkpoint():
            self._release_unused_host_checkpoint(insert_result, insert_params)
        if is_finished:
            mamba_value_inserted = (
                insert_result is not None and not insert_result.mamba_exist
            )
            if (
                self.cache.enable_mamba_extra_buffer
                and req.kv.mamba_last_track_seqlen is None
                and insert_result is not None
                and not insert_result.rotation_tail_declined
            ):
                # prepare_for_caching_req fell back to the committed prefix, whose
                # node must already hold a state; an untracked slot must never land.
                assert insert_result.mamba_exist, (
                    "finish-time insert without a tracked Mamba state must hit an "
                    "existing node"
                )

            if self.quantizes_checkpoints:
                insert_value_unused = (
                    not mamba_value_inserted
                    and insert_params is not None
                    and insert_params.mamba_value is not None
                )
                if insert_value_unused:
                    self._free_mamba_value(insert_params.mamba_value)
                storage, sub_pool = self._state()
                storage.release_state(sub_pool, req)
                return

            if self.cache.enable_mamba_extra_buffer:
                # Keep the slot prepare picked, so cleanup cannot pick another.
                prepared_keep_idx = (
                    insert_params.mamba_keep_idx if insert_params is not None else None
                )
                keep_idx = prepared_keep_idx if mamba_value_inserted else None
                if insert_params is not None and insert_params.mamba_host_parked:
                    # Host-only: parked until its D2H copy lands (reap_parked_slots).
                    keep_idx = prepared_keep_idx
                storage, sub_pool = self._state()
                storage.release_state(sub_pool, req, keep=keep_idx)
                return

            # Host-only copies the request slot; it does not donate it.
            request_slot_still_owned = not mamba_value_inserted or (
                self._mamba_host_only_checkpoint()
                and (insert_params is None or insert_params.mamba_value is None)
            )
            if request_slot_still_owned:
                storage, sub_pool = self._state()
                storage.release_state(sub_pool, req)
        else:
            if insert_params.mamba_checkpoint_deferred:
                return
            if insert_params.mamba_value is not None and (
                insert_result is None or insert_result.mamba_exist
            ):
                self._free_mamba_value(insert_params.mamba_value)
            req.kv.mamba_last_track_seqlen = None
            req.kv.mamba_prev_track_seqlen = None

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
            # One state per node, valid only at the node's end boundary.
            return PoolTransfer(
                name=PoolName.MAMBA,
                device_indices=value,
                keys=[node.hash_value[-1]],
                hit_policy=PoolHitPolicy.TRAILING_PAGES,
            )

        if not keys:
            return None

        transfer = PoolTransfer(
            name=PoolName.MAMBA,
            keys=[keys[-1]],
            hit_policy=PoolHitPolicy.TRAILING_PAGES,
        )
        if phase == LinkerTransferPhase.LOAD:
            transfer.device_indices = self._try_alloc_mamba_slot()
            if transfer.device_indices is None:
                return None
        return transfer

    def update_external_linker_load(
        self,
        phase: ExternalLinkerLoadPhase,
        req: Req,
        full_transfer: PoolTransfer,
        transfer: PoolTransfer,
        prefix_len: int,
    ) -> Optional[PoolTransfer]:
        storage, sub_pool = self._state()
        if phase == ExternalLinkerLoadPhase.ABORT:
            storage.free_state_slots(sub_pool, transfer.device_indices)
            return None

        assert phase == ExternalLinkerLoadPhase.PREPARE
        if req.kv.holds_mamba:
            storage.free_state_slots(sub_pool, req.kv.mamba_pool_idx.unsqueeze(0))
        # The layer-gated load writes the request's private state directly.
        req.kv.mamba_pool_idx = transfer.device_indices[0]
        self._adopt_loaded_state(req)
        if self.cache.enable_mamba_extra_buffer and not storage.quantizes_checkpoints(
            sub_pool
        ):
            req.kv.mamba_linker_prefix_len = prefix_len
        return transfer

    def _adopt_loaded_state(self, req: Req) -> None:
        # A loaded state supersedes the replay cursor and the deferred CoW/clear.
        storage, sub_pool = self._state()
        storage.restart_replay(sub_pool, req.kv.mamba_pool_idx.unsqueeze(0))
        req.kv.mamba_cow_src_index = None
        req.kv.mamba_needs_clear = False

    # ---- HiCache Hooks ----

    def prepare_load_back(
        self,
        node_id: NodeId,
        *,
        req: Optional[Req] = None,
    ) -> PrepareLoadBackResult:
        if (
            req is None
            or req.kv.holds_mamba
            or not self.tree_core.component_has_host_value_only(
                node_id, self.component_type
            )
        ):
            return PrepareLoadBackResult()
        dst = self._alloc_request_state_slot(req)
        assert dst is not None, "Cannot alloc mamba for load_back"
        return PrepareLoadBackResult(allocated_mamba_slot=dst)

    def _alloc_request_state_slot(self, req: Req) -> Optional[torch.Tensor]:
        storage, sub_pool = self._state()
        dst = storage.take_state_slots(sub_pool, 1)
        if dst is None:
            self.cache.evict_for_alloc(KVDemand(state_slots=1))
            dst = storage.take_state_slots(sub_pool, 1)
        if dst is not None:
            req.kv.mamba_pool_idx = dst[0]
        return dst

    def finalize_load_back(
        self, req: Optional[Req], prep: PrepareLoadBackResult, success: bool
    ) -> None:
        if req is None:
            return
        if success:
            # A host checkpoint may have filled a slot kept from an earlier
            # match. A KV-only load must preserve a pending device copy.
            if req.mamba_host_hit_length > 0 and req.kv.holds_mamba:
                self._adopt_loaded_state(req)
            return
        # A refused load-back leaves req at its device anchor (req.last_node), which
        # holds a device state unless it is the root (init_load_back retries a
        # non-root anchor without one): extend from that state.
        anchor_state = self.tree_core.get_component_device_value(
            req.last_node, self.component_type
        )
        if anchor_state is not None:
            # The deferred CoW fills prepare's slot, or the one allocated at admission.
            req.kv.mamba_cow_src_index = anchor_state
            req.kv.mamba_needs_clear = False
            return
        req.kv.mamba_cow_src_index = None
        # The H->D copy never ran: return the slot prepare allocated; a slot the
        # request already held starts cleared, as a prefix at the root does.
        if prep.allocated_mamba_slot is not None:
            storage, sub_pool = self._state()
            storage.free_state_slots(sub_pool, prep.allocated_mamba_slot)
            req.kv.mamba_pool_idx = None
        elif req.kv.holds_mamba:
            req.kv.mamba_needs_clear = True

    def prepare_buffer_load_back(
        self, req: Req, staged: list[PoolTransfer]
    ) -> Optional[BufferLoadBackContext]:
        node_copy = next((t for t in staged if t.name == PoolName.MAMBA), None)
        assert (
            node_copy is not None
            and node_copy.host_indices is not None
            and node_copy.host_indices.numel() == 1
        ), "Mamba buffer load-back requires one staged checkpoint"
        prep = PrepareLoadBackResult()
        if not req.kv.holds_mamba:
            dst = self._alloc_request_state_slot(req)
            if dst is None:
                return None
            prep = PrepareLoadBackResult(allocated_mamba_slot=dst)
        return _MambaBufferLoadBackContext(self, req, node_copy, prep)

    def prepare_prefetch(
        self,
        node_id: NodeId,
        *,
        prefetch_tokens: int = 0,
    ) -> PreparePrefetchResult:
        # One state slot per fetch, allocated once the hit is known.
        return PreparePrefetchResult(staging_tokens=1)

    def alloc_prefetch_staging(self, num_tokens: int) -> Optional[torch.Tensor]:
        host_indices = self._mamba_pool_host.alloc(num_tokens)
        if host_indices is None:
            self.cache.evict_host(num_tokens, ComponentType.MAMBA)
            host_indices = self._mamba_pool_host.alloc(num_tokens)
        return host_indices

    def build_hicache_transfers(
        self,
        node: UnifiedTreeNode,
        phase: CacheTransferPhase,
        *,
        mamba_pool_idx: Optional[torch.Tensor] = None,
        host_indices: Optional[torch.Tensor] = None,
        token_ids: Optional[Sequence[int]] = None,
        prefetch_tokens: int = 0,
        staging_tokens: int = 0,
        last_hash: Optional[str] = None,
    ) -> Optional[list[PoolTransfer]]:
        ct = self.component_type

        if phase == CacheTransferPhase.BACKUP_HOST:
            cd = node.component_data[ct]
            if cd.value is None:
                return None
            return [
                PoolTransfer(
                    name=PoolName.MAMBA,
                    device_indices=cd.value,
                )
            ]

        if phase == CacheTransferPhase.LOAD_BACK:
            transfers: list[PoolTransfer] = []

            cd = node.component_data[ct]
            if cd.value is not None:
                return None

            # restore single node if host_value exists. A host-only checkpoint
            # keeps no GPU slot on the node, so the request copy below is the
            # only H->D.
            if (
                cd.host_value is not None
                and cd.value is None
                and not self._mamba_host_only_checkpoint()
            ):
                transfers.append(
                    PoolTransfer(
                        name=PoolName.MAMBA,
                        host_indices=cd.host_value,
                        nodes_to_load=[node.id],
                    )
                )

            # Per-request mamba CoW: H→D copy into the request's device slot pre-allocated on the caller side.
            cd = node.component_data[ct]
            if mamba_pool_idx is not None and cd.host_value is not None:
                transfers.append(
                    PoolTransfer(
                        name=PoolName.MAMBA,
                        host_indices=cd.host_value,
                        device_indices=mamba_pool_idx.unsqueeze(0),
                    )
                )

            return transfers if transfers else None

        if phase == CacheTransferPhase.BACKUP_STORAGE:
            cd = node.component_data[ct]
            if cd.host_value is None or not node.hash_value:
                return None
            return [
                PoolTransfer(
                    name=PoolName.MAMBA,
                    host_indices=cd.host_value,
                    keys=[node.hash_value[-1]],
                    hit_policy=PoolHitPolicy.TRAILING_PAGES,
                )
            ]

        if phase == CacheTransferPhase.PREFETCH:
            if staging_tokens == 0:
                return None
            # Staging is allocated once the hit is known; the placeholder key
            # carries the single trailing page this pool loads.
            return [
                PoolTransfer(
                    name=PoolName.MAMBA,
                    keys=["__placeholder__"],
                    hit_policy=PoolHitPolicy.TRAILING_PAGES,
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
                cd = node.component_data[ct]
                if cd.host_value is None:
                    self._publish_host_state(node, transfers[0].host_indices.clone())
                    if cd.value is not None:
                        self.tree_core.mamba_host_duplicates += 1

        elif phase == CacheTransferPhase.LOAD_BACK:
            # Host-only: the only transfer targets the request's slot, which
            # must not become the node's value.
            if not transfers or self._mamba_host_only_checkpoint():
                return
            transfer = transfers[0]
            if transfer.device_indices is not None:
                # The materialization primitive owns the ledger/LRU moves,
                # including crediting protected when restored under lock.
                self.tree_core.set_component_device_value(
                    node.id, ct, transfer.device_indices.clone()
                )
                self._cost_mark_used(node)
                self._cost_forget_gains(node)

        elif phase == CacheTransferPhase.PREFETCH:
            if not transfers:
                return
            transfer = transfers[0]
            host_indices = transfer.host_indices
            loaded = (
                pool_storage_result is not None
                and pool_storage_result.extra_pool_hit_pages.get(PoolName.MAMBA, 0) >= 1
            )
            target_node = (
                self.tree_core.node_by_id(insert_result.inserted_host_node)
                if insert_result is not None
                and insert_result.inserted_host_node is not None
                else None
            )
            if (
                host_indices is None
                or target_node is None
                or not loaded
                or target_node.component_data[ct].host_value is not None
            ):
                cache_actions.append(
                    FreeComponentHostSlot(
                        [host_indices], component_type=ComponentType.MAMBA
                    )
                )
                if insert_result is not None:
                    insert_result.mamba_exist = True
                return

            self._publish_host_state(target_node, host_indices.clone())
            if target_node.component_data[ct].value is not None:
                self.tree_core.mamba_host_duplicates += 1
            else:
                host_lru = self.tree_core.host_lru_lists[ct]
                if not host_lru.in_list(target_node):
                    host_lru.insert_mru(target_node)
                    fgdsf = getattr(self.tree_core, "flash_gdsf", None)
                    if fgdsf is not None:
                        fgdsf.on_mamba_host_enter(target_node)
            if insert_result is not None:
                insert_result.mamba_exist = False

    def drive_host_eviction(
        self,
        num_tokens: int,
        tracker: dict[ComponentType, int],
        device_frees: dict[ComponentType, list[torch.Tensor]],
        host_frees: dict[ComponentType, list[torch.Tensor]],
        cache_actions: list[CacheAction | ComponentAction],
    ) -> None:
        """Evict mamba host resources.
        Internal nodes: private tombstone (free host mamba only).
        Host leaves: atomic eviction via _evict_host_leaf."""
        ct = self.component_type
        host_lru = self.tree_core.host_lru_lists[ct]
        enabled = self.tree_core.enable_session_radix_cache
        fgdsf = getattr(self.tree_core, "flash_gdsf", None)
        if fgdsf is not None:
            visited: set[UnifiedTreeNode] = set()
            while tracker[ct] < num_tokens:
                x = fgdsf.pick_mamba_victim(host_lru, host=True, exclude=visited)
                if x is None:
                    break
                visited.add(x)
                cd = x.component_data[ct]
                if x in self.tree_core.evictable_host_leaves:
                    self.tree_core._evict_host_leaf(
                        x, tracker, device_frees, host_frees, cache_actions=cache_actions
                    )
                else:
                    assert cd.host_value is not None
                    self.tree_core._evict_component_and_detach_lru(
                        x,
                        self,
                        target=EvictLayer.HOST,
                        tracker=tracker,
                        device_frees=device_frees,
                        host_frees=host_frees,
                        cache_actions=cache_actions,
                    )
                    self.tree_core._cascade_evict(
                        x,
                        self,
                        tracker,
                        device_frees=device_frees,
                        host_frees=host_frees,
                        target=EvictLayer.HOST,
                        cache_actions=cache_actions,
                    )
                    self.tree_core._update_evictable_leaf_sets(x)
            return

        if enabled:
            host_lru.cursor_begin()
            x = host_lru.cursor_next(host_lock=True)
        else:
            x = host_lru.get_lru_no_host_lock()
        while tracker[ct] < num_tokens and x is not None and host_lru.in_list(x):
            if not enabled:
                x_next = host_lru.get_prev_no_host_lock(x)
            cd = x.component_data[ct]
            if x in self.tree_core.evictable_host_leaves and (
                not enabled or self._can_evict_leaf_atomically(x)
            ):
                # Host leaf: atomic eviction (all components host + delete)
                self.tree_core._evict_host_leaf(
                    x, tracker, device_frees, host_frees, cache_actions=cache_actions
                )
            else:
                # Internal (or a leaf a session still pins): tombstone Mamba + cascade
                assert cd.host_value is not None
                self.tree_core._evict_component_and_detach_lru(
                    x,
                    self,
                    target=EvictLayer.HOST,
                    tracker=tracker,
                    device_frees=device_frees,
                    host_frees=host_frees,
                    cache_actions=cache_actions,
                )
                self.tree_core._cascade_evict(
                    x,
                    self,
                    tracker,
                    device_frees=device_frees,
                    host_frees=host_frees,
                    target=EvictLayer.HOST,
                    cache_actions=cache_actions,
                )
                self.tree_core._update_evictable_leaf_sets(x)
            if enabled:
                x = host_lru.cursor_next(host_lock=True)
            else:
                x = x_next
        if enabled:
            host_lru.cursor_end()

    def free_host_values(self, host_values: list[torch.Tensor]) -> None:
        if self._mamba_pool_host is None:
            return
        for host_value in host_values:
            self.cache.host_pool_group.free(host_value, pool=PoolName.MAMBA)

    def apply_component_action(self, action: ComponentAction) -> None:
        if isinstance(action, MambaEvictExcessPathStates):
            result = BaseEvictionResult()
            # Drain even if the walk raises so tombstoned slots are not leaked;
            # the walk runs behind the tree-core interface (Rust runs it natively).
            try:
                self.tree_core.evict_excess_path_states(
                    action.tail_node_id,
                    result.device_frees,
                    result.host_frees,
                    result.cache_actions,
                )
            finally:
                self.cache._apply_eviction_result(result)
            return
        if isinstance(action, FreeComponentDeviceSlot):
            for indices in action.indices:
                self._free_mamba_value(indices)
            return
        if isinstance(action, FreeComponentHostSlot):
            for host_indices in action.host_indices:
                if host_indices is not None and host_indices.numel() > 0:
                    self.cache.cache_controller.append_host_mem_release(
                        extra_pools=[
                            PoolTransfer(name=PoolName.MAMBA, host_indices=host_indices)
                        ]
                    )
            return
        raise AssertionError(
            f"MambaComponent: unhandled ComponentAction {type(action).__name__}"
        )


class _MambaBufferLoadBackContext(BufferLoadBackContext):
    """Loads the staged state into the published node's slot and, layer-gated,
    into the request's own: a device CoW would run before the layer gate."""

    def __init__(
        self,
        component: MambaComponent,
        req: Req,
        node_copy: PoolTransfer,
        prep: PrepareLoadBackResult,
    ):
        self.component = component
        self.req = req
        self.node_copy = node_copy
        self.prep = prep
        self.load_xfers = (
            PoolTransfer(
                name=PoolName.MAMBA,
                host_indices=node_copy.host_indices,
                device_indices=req.kv.mamba_pool_idx.unsqueeze(0),
            ),
        )

    def finalize_allocation(self, success: bool) -> None:
        req = self.req
        if not success:
            self.component.finalize_load_back(req, self.prep, success=False)
            return
        self.component._adopt_loaded_state(req)

    def get_insert_fields(self) -> dict[str, torch.Tensor]:
        return {"mamba_value": self.node_copy.device_indices}

    def get_redundant_device_slots(
        self, insert_result: InsertResult
    ) -> list[tuple[PoolName, torch.Tensor]]:
        # A SWA-only repair can keep the tail's existing checkpoint.
        if not insert_result.mamba_exist:
            return []
        return [(PoolName.MAMBA, self.node_copy.device_indices)]
