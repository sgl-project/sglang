from __future__ import annotations

from typing import TYPE_CHECKING, Callable, Optional, Sequence

import torch

from sglang.srt.environ import envs
from sglang.srt.mem_cache.base_prefix_cache import (
    DecLockRefParams,
    IncLockRefResult,
    InsertParams,
    InsertResult,
    MatchPrefixParams,
    MatchResult,
)
from sglang.srt.mem_cache.hicache_storage import (
    PoolHitPolicy,
    PoolName,
    PoolTransfer,
    PoolTransferResult,
)
from sglang.srt.mem_cache.kv.alloc.demand import KVDemand
from sglang.srt.mem_cache.kv.plan import TREE_WINDOW
from sglang.srt.mem_cache.unified_cache.cache_action import (
    FreeComponentDeviceSlot,
    FreeComponentHostSlot,
    FreeDeviceKVFullOnly,
    RebuildFullToSWAMapping,
    RecoverEvictedSWA,
    RecoverSWAWithLockedFull,
    SWARebuild,
)
from sglang.srt.mem_cache.unified_cache.component_type import (
    BASE_COMPONENT_TYPE,
    ComponentType,
)
from sglang.srt.mem_cache.unified_cache.components.base import (
    CacheTransferPhase,
    EvictLayer,
    ExternalLinkerLoadPhase,
    InternalStateBackup,
    LinkerTransferPhase,
    LRURefreshPhase,
    PreparePrefetchResult,
    TreeComponent,
    next_component_uuid,
    windows_stand_alone,
)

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


class SWAComponent(TreeComponent):
    """Sliding window attention component.

    Each SWA node stores translated SWA pool indices as its component
    value, independent of the full attention indices on the same tree node.
    When SWA data is evicted from an internal node the node is tombstoned
    — its SWA component value becomes None while the full attention
    value stays intact.
    """

    family = TREE_WINDOW
    # The window-boundary uuids mark the node's older edge, which a split moves
    # to the parent; both tiers migrate with it.
    split_boundary_keys = ("uuid", "host_uuid")

    @property
    def window_sub_pool(self) -> str:
        """The window sub-pool this slot keeps: the name a request's cursor
        for this window goes by."""
        name = self.__dict__.get("_window_sub_pool")
        if name is None:
            name = self.storage_and_sub_pool()[1]
            self.__dict__["_window_sub_pool"] = name
        return name

    def __init__(
        self, cache: UnifiedRadixCache, params: CacheInitParams, slot: TreeSlot
    ):
        # DeepSeek V4 HiSparse forces --disable-radix-cache, where this component
        # only frees through free_swa_segment / free / free_group_*, which the
        # HiSparse allocator defines.
        assert params.token_to_kv_pool_allocator.has_window_pool, (
            f"SWAComponent requires an SWA allocator, got {type(params.token_to_kv_pool_allocator)}"
        )
        if slot.window is None or slot.window <= 0:
            raise ValueError("SWAComponent requires a positive window in its slot")

        super().__init__(cache, params, slot)
        # The host pool of the slot's HiCache copies: the window sub-pool's
        # own under unified memory, else the window host pool.
        self.pool_name = PoolName.SWA if slot.host_pool is None else slot.host_pool
        self._independent = windows_stand_alone(params.tree_slots)
        self._session_leaf_covered_len: dict[str, dict[UnifiedTreeNode, int]] = {}
        # The history a prefix keeps, which every reader of the window needs
        # (a fused draft's reads included); not the model's attention window.
        self.sliding_window_size = slot.window
        self.gates_prefix_match = params.swa_gates_prefix_match
        self.full_window_pages = (
            self.sliding_window_size + params.page_size - 1
        ) // params.page_size
        # HiCache state: set to host SWA pool when HiCache enabled
        self._swa_kv_pool_host = None
        # The running device-eviction walk's leaf-collapse mode.
        self._evict_device_collapse_leaves = True
        # Whether the running walk still passes over branch tails.
        self._evict_device_spares_tails = True
        # Spared nodes to recheck once the running walk ends.
        self._evict_device_pending_recheck: list[UnifiedTreeNode] = []
        # The first pass's last offered leaf; passed if the caller could not free it.
        self._evict_device_offered: Optional[UnifiedTreeNode] = None
        # Candidates the caller could not free; the rest of the walk skips them.
        self._evict_device_declined: set[UnifiedTreeNode] = set()

    component_type = ComponentType.SWA
    pool_name = PoolName.SWA
    _independent = False

    def restore_buffer_mapping(self, full_indices, window_indices):
        self.cache._apply_cache_action(
            RebuildFullToSWAMapping(
                [full_indices], [window_indices], component_type=self.component_type
            )
        )

    def _collect_unbacked_swa_nodes(
        self, node: UnifiedTreeNode
    ) -> list[UnifiedTreeNode]:
        """Nodes whose SWA data needs a host backup, deepest first.

        Buffer mode stages one node per FIFO backup intent; cache mode backs
        up every device-only node within one sliding window of ``node``.
        """
        if not self.tree_core.has_swa_host_pool:
            return []
        if self.tree_core.is_host_memory_buffer_only:
            cd = node.component_data[self.component_type]
            return [node] if cd.value is not None else []
        return self._collect_unbacked_swa_nodes_in_window(node)

    def _collect_unbacked_swa_nodes_in_window(
        self, node: UnifiedTreeNode
    ) -> list[UnifiedTreeNode]:
        ct = self.component_type
        covered = 0
        unbacked: list[UnifiedTreeNode] = []
        cur = node
        while (
            cur is not self.tree_core.root_node and covered < self.sliding_window_size
        ):
            # A copy in the same write-back batch already committed this SWA
            # host value.
            if (
                cur.write_through_pending_id is not None
                and not self.tree_core._is_round_write_pending(cur)
            ):
                break

            cd = cur.component_data[ct]
            value = cd.value if cd.value is not None else cd.host_value
            if value is None:
                break
            covered += len(value)
            if cd.value is not None and cd.host_value is None:
                unbacked.append(cur)
            cur = cur.parent
        return unbacked

    def needs_incremental_backup(self, node: UnifiedTreeNode) -> bool:
        return bool(self._collect_unbacked_swa_nodes(node))

    def reset_session_state(self) -> None:
        super().reset_session_state()
        self._session_leaf_covered_len = {}

    def _walk_session_coverage(
        self,
        leaf: UnifiedTreeNode,
        span: int,
        delta: int,
    ) -> int:
        node = leaf
        covered = 0
        while node is not self.tree_core.root_node and covered < span:
            cd = node.component_data[self.component_type]
            if delta < 0:
                assert cd.session_ref > 0
            prev_ref = cd.session_ref
            cd.session_ref += delta
            if (prev_ref == 0) != (cd.session_ref == 0):
                self._refresh_session_partition(node)
            covered += len(node.key)
            node = node.parent
        return covered

    def _inc_session_coverage(self, session_id: str, leaf: UnifiedTreeNode) -> None:
        covered_by_leaf = self._session_leaf_covered_len.setdefault(session_id, {})
        assert leaf not in covered_by_leaf
        target_span = self.sliding_window_size + self.tree_core.page_size
        covered = self._walk_session_coverage(leaf, target_span, 1)
        assert covered > 0
        covered_by_leaf[leaf] = covered

    def _dec_session_coverage(self, session_id: str, leaf: UnifiedTreeNode) -> None:
        covered_by_leaf = self._session_leaf_covered_len.get(session_id)
        assert covered_by_leaf is not None and leaf in covered_by_leaf
        covered_len = covered_by_leaf.pop(leaf)
        if not covered_by_leaf:
            self._session_leaf_covered_len.pop(session_id, None)
        actual = self._walk_session_coverage(leaf, covered_len, -1)
        assert actual == covered_len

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

    def validate_session_state(
        self,
        reachable_nodes: set[UnifiedTreeNode],
        report_error: Callable[[str], None],
    ) -> None:
        super().validate_session_state(reachable_nodes, report_error)
        ct = self.component_type

        for session_id, covered_by_leaf in self._session_leaf_covered_len.items():
            for leaf, covered_len in covered_by_leaf.items():
                if leaf not in self._session_leaves.get(session_id, ()):
                    report_error(
                        f"{ct} session {session_id!r} coverage leaf {leaf.id} is not indexed"
                    )
                if covered_len <= 0:
                    report_error(
                        f"{ct} session {session_id!r} leaf {leaf.id} covered_len={covered_len}"
                    )

        for session_id, leaves in self._session_leaves.items():
            covered_by_leaf = self._session_leaf_covered_len.get(session_id, {})
            for leaf in leaves:
                if leaf not in covered_by_leaf:
                    report_error(
                        f"{ct} session {session_id!r} leaf {leaf.id} has no coverage record"
                    )

    def _translate_full_to_swa(self, full_indices: torch.Tensor) -> torch.Tensor:
        # Tree component values use int64 indices; the storage hands them so.
        storage, sub_pool = self.storage_and_sub_pool()
        return storage.window_ids(sub_pool, full_indices)

    def _unified_allocator(self):
        """The unified pool's allocator, or None when running on the static pool."""
        allocator = self.cache.token_to_kv_pool_allocator
        if allocator.hands_out_virtual_ids:
            return allocator
        return None

    def _set_swa(
        self, kept_full: torch.Tensor, incoming_full: torch.Tensor
    ) -> torch.Tensor:
        """Move incoming SWA rows to kept Full IDs and return their SWA indices."""
        storage, sub_pool = self.storage_and_sub_pool()
        return storage.rehome_window(sub_pool, kept_full, incoming_full)

    def refresh_lru(
        self,
        phase: LRURefreshPhase,
        node: UnifiedTreeNode,
        root_node: UnifiedTreeNode,
    ) -> None:
        match phase:
            case LRURefreshPhase.WALKDOWN:
                # Walk-down would refresh every visited ancestor to MRU,
                # but most are outside the active sliding window and must
                # stay evictable. Window-bounded refresh runs at
                # MATCH_END / INSERT_END instead.
                return
            case LRURefreshPhase.MATCH_END | LRURefreshPhase.INSERT_END:
                joint_lru = self.tree_core.joint_lru
                self.tree_core.lru_lists[
                    self.component_type
                ].reset_node_and_window_ancestors_mru(
                    node,
                    root_node,
                    self.sliding_window_size + self.tree_core.page_size,
                    self.node_has_component_data,
                    on_refresh=(
                        joint_lru.window_stamper()
                        if joint_lru is not None
                        and self.component_type == self.tree_core.joint_window_type
                        else None
                    ),
                )

            case _:
                raise ValueError(f"Unknown LRURefreshPhase: {phase}")

    def create_match_validator(
        self, match_device_only: bool = False
    ) -> Callable[[UnifiedTreeNode], bool]:
        sliding_window_size = self.sliding_window_size
        ct = self.component_type
        state = {"len": float("inf")}
        gates_prefix_match = self.gates_prefix_match

        def validator(node: UnifiedTreeNode) -> bool:
            cd = node.component_data[ct]
            # HiCache: a host-only tombstone is a valid match boundary too
            # — load_back will restore SWA from host before use.
            if cd.value is None and (match_device_only or cd.host_value is None):
                state["len"] = 0
                if not gates_prefix_match and (node.backuped or not node.evicted):
                    return True
                return False
            state["len"] += len(node.key)
            return state["len"] >= sliding_window_size

        return validator

    def finalize_match_result_in_tree_core(
        self,
        result: MatchResult,
        params: MatchPrefixParams,
        value_chunks: list[torch.Tensor],
        best_value_len: int,
    ) -> MatchResult:
        ct = self.component_type
        swa_boundary_len = result.device_prefix_len + result.host_hit_length

        # Full KV may extend beyond the latest reusable SWA window. The branching
        # point is the last page-aligned position within the Full-KV hit that lies
        # beyond the current SWA boundary.
        aligned_seqlen = (
            result.full_kv_hit_length // self.tree_core.page_size
        ) * self.tree_core.page_size
        branching_seqlen = aligned_seqlen if aligned_seqlen > swa_boundary_len else None

        n_swa = 0
        swa_host_hit = 0
        node = result.best_match_node
        root = self.tree_core.root_node
        while node is not root and n_swa < self.sliding_window_size:
            cd = node.component_data[ct]
            if cd.value is not None:
                n_swa += len(cd.value)
            elif cd.host_value is not None:
                # TODO(hzh): load_back may currently restore a full host-tombstone
                # segment whose length exceeds sliding_window_size. Once
                # load_back is constrained to fetch only one sliding window
                # worth of pages, cap swa_host_hit at sliding_window_size
                # here so the scheduler budget matches the actual device-pool
                # consumption.
                swa_host_hit += len(cd.host_value)
                n_swa += len(cd.host_value)
            else:
                break
            node = node.parent

        window_host_hit_lengths = {**result.window_host_hit_lengths, ct: swa_host_hit}
        # The branch point reads only the match's joint lengths, which no
        # window's finalizer changes, so every window gives the same one.
        return result._replace(
            window_host_hit_lengths=window_host_hit_lengths,
            swa_branching_seqlen=branching_seqlen,
        )

    @staticmethod
    def _segments(*, node, start, end):
        # Earlier components may have split the original insertion span.
        segments = []
        while end > start:
            node_start = end - len(node.key)
            assert node_start >= start
            segments.append((node, node_start, end))
            end, node = node_start, node.parent
        return reversed(segments)

    def _clip_to_window(self, *, node, start, end, window_start, cache_actions):
        if node.component_data[self.component_type].value is not None:
            return None
        assert window_start % self.tree_core.page_size == 0, (
            f"{self.component_type}: swa_evicted_seqlen must be page-aligned, {window_start=}"
        )
        live_start = max(start, window_start)
        if live_start >= end:
            return None
        if live_start > start:
            _, action = self.tree_core._split_node(node.key, node, live_start - start)
            if action is not None:
                cache_actions.append(action)
        return live_start

    def _publish_window(self, *, node, cache_actions):
        cache_actions.append(
            SWARebuild(
                node.id,
                node.component_data[BASE_COMPONENT_TYPE].value,
                component_type=self.component_type,
            )
        )

    def _recover_from_incoming(
        self, *, node, incoming_full, start, end, result, cache_actions
    ):
        full_cd = node.component_data[BASE_COMPONENT_TYPE]
        old_full = full_cd.value
        if self._independent:
            cache_actions.append(
                RecoverEvictedSWA(
                    component_type=self.component_type,
                    kept_full=old_full,
                    incoming_full=incoming_full,
                )
            )
            self._publish_window(node=node, cache_actions=cache_actions)
            return
        # A locked SWA tombstone also has Full locked, so only an unlocked
        # Full value can be replaced by the incoming ids.
        if full_cd.lock_ref > 0:
            cache_actions.append(
                RecoverSWAWithLockedFull(
                    node.id, old_full, incoming_full, component_type=self.component_type
                )
            )
            return
        result.record_adopted_range(BASE_COMPONENT_TYPE, start, end)
        full_cd.value = incoming_full.clone()
        cache_actions.append(FreeDeviceKVFullOnly([old_full], tree_owned=True))
        self._publish_window(node=node, cache_actions=cache_actions)

    def update_component_on_insert_overlap(
        self,
        node: UnifiedTreeNode,
        prefix_len: int,
        total_prefix_len: int,
        value_slice: torch.Tensor,
        params: InsertParams,
        result: InsertResult,
        cache_actions: list[CacheAction | ComponentAction],
    ) -> int:
        if params.prev_prefix_len >= total_prefix_len + prefix_len:
            return prefix_len

        # Never recover below the request's protected prefix: the incoming row
        # there holds the node's own canonical ids, so a lower window cursor
        # would free pages the node keeps (mirrors the Rust core).
        window_start = max(
            params.get_evicted_seqlen(self.component_type), params.prev_prefix_len
        )
        consumed_from = prefix_len
        duplicate_windows = []
        for fragment, start, end in self._segments(
            node=node, start=total_prefix_len, end=total_prefix_len + prefix_len
        ):
            live_start = self._clip_to_window(
                node=fragment,
                start=start,
                end=end,
                window_start=window_start,
                cache_actions=cache_actions,
            )
            if live_start is None:
                duplicate_start = max(start, window_start)
                if self._independent and duplicate_start < end:
                    duplicate_windows.append(
                        value_slice[
                            duplicate_start - total_prefix_len : end - total_prefix_len
                        ]
                    )
                continue
            result.record_adopted_range(self.component_type, live_start, end)
            self._recover_from_incoming(
                node=fragment,
                incoming_full=value_slice[
                    live_start - total_prefix_len : end - total_prefix_len
                ],
                start=live_start,
                end=end,
                result=result,
                cache_actions=cache_actions,
            )
            if not self._independent:
                consumed_from = min(consumed_from, live_start - total_prefix_len)
        if duplicate_windows:
            cache_actions.append(
                FreeComponentDeviceSlot(
                    duplicate_windows, component_type=self.component_type
                )
            )
        return consumed_from

    def _populate_range(
        self, *, node, start, end, params, result, cap_leaf, cache_actions
    ):
        for fragment, start, end in self._segments(node=node, start=start, end=end):
            live_start = self._clip_to_window(
                node=fragment,
                start=start,
                end=end,
                window_start=params.get_evicted_seqlen(self.component_type),
                cache_actions=cache_actions,
            )
            if live_start is None:
                continue
            parent = (
                self._maybe_split_leaf_for_swa_lock(fragment, cache_actions)
                if cap_leaf
                else None
            )
            # Older fragments publish first so the tail remains more-MRU.
            if parent is not None:
                self._publish_window(node=parent, cache_actions=cache_actions)
            self._publish_window(node=fragment, cache_actions=cache_actions)
            result.record_adopted_range(self.component_type, live_start, end)

    def recover_after_unevict(
        self,
        node: UnifiedTreeNode,
        prefix_len: int,
        total_prefix_len: int,
        params: InsertParams,
        result: InsertResult,
        cache_actions: list[CacheAction | ComponentAction],
    ) -> None:
        # _unevict_node_on_insert already wrote the request's fresh KV slice
        # into the base value. We just need to rebuild SWA from that slice for
        # the in-window portion. There is no old SWA slot to free here.
        self._populate_range(
            node=node,
            start=total_prefix_len,
            end=total_prefix_len + prefix_len,
            params=params,
            result=result,
            cap_leaf=self._independent,
            cache_actions=cache_actions,
        )

    def commit_insert_component_data(
        self,
        node: UnifiedTreeNode,
        is_new_leaf: bool,
        params: InsertParams,
        result: InsertResult,
        cache_actions: list[CacheAction | ComponentAction],
    ) -> None:
        branching_seqlen = params.swa_branching_seqlen
        if branching_seqlen is not None:
            assert params.key is not None
            result.swa_branch_inserted = len(params.key) >= branching_seqlen

        if not is_new_leaf:
            # An earlier checkpoint or another request may have built this window.
            if (
                params.swa_prompt_end
                and node is not self.tree_core.root_node
                and node.component_data[self.component_type].value is not None
            ):
                self._mark_prompt_end(node)
            return

        # Another window may have split this leaf; use the full aligned insert span.
        end = (
            len(params.key) // self.tree_core.page_size * self.tree_core.page_size
            if self._independent
            else result.prefix_len + len(node.key)
        )
        # The node the new leaf hangs from, above every piece of it that
        # another window's capping or this window's boundary split made.
        top, span = node, len(node.key)
        while span < end - result.prefix_len:
            top = top.parent
            span += len(top.key)
        attach = top.parent
        self._populate_range(
            node=node,
            start=result.prefix_len,
            end=end,
            params=params,
            result=result,
            cap_leaf=True,
            cache_actions=cache_actions,
        )
        if params.swa_prompt_end and end > params.get_evicted_seqlen(
            self.component_type
        ):
            self._mark_prompt_end(node)
        self._recheck_window_above(attach)

    def _mark_prompt_end(self, node: UnifiedTreeNode) -> None:
        """Mark ``node`` as a prompt end; the previous prompt end on its path,
        which this prompt runs through, loses its mark."""
        ct = self.component_type
        node.component_data[ct].metadata["prompt_end"] = True
        x = node.parent
        while x is not self.tree_core.root_node:
            if x.component_data[ct].metadata.pop("prompt_end", None):
                self._recheck_window_above(x)
            x = x.parent

    def on_leaf_removed(self, parent: UnifiedTreeNode) -> None:
        self._recheck_window_above(parent)

    def _recheck_window_above(self, node: UnifiedTreeNode) -> None:
        """Recheck ``node`` and its ancestors less than one window above its end,
        whose branch-tail status depends on the path below them."""
        tokens_above = 0
        while (
            node is not self.tree_core.root_node
            and tokens_above < self.sliding_window_size
        ):
            self._recheck_spared(node)
            tokens_above += len(node.key)
            node = node.parent

    def _recheck_window_below(self, node: UnifiedTreeNode) -> None:
        """Recheck the descendants whose window reaches into ``node``."""
        window = self.sliding_window_size
        stack = [(node, 0)]
        while stack:
            parent, base = stack.pop()
            reached = [
                (child, base + len(child.key))
                for child in parent.children.values()
                if base + len(child.key) < window
            ]
            # By id, so both cores recheck in the same order.
            for child, tokens_below in sorted(reached, key=lambda c: c[0].id):
                self._recheck_spared(child)
                stack.append((child, tokens_below))

    def _recheck_spared(self, node: UnifiedTreeNode) -> None:
        """Return a spared, unlocked ``node`` to the walk if it no longer ends a branch;
        during a walk, once the walk ends, so its cursor never jumps."""
        if self.is_evict_device_ongoing:
            self._evict_device_pending_recheck.append(node)
        else:
            self._recheck_spared_now(node)

    def _recheck_spared_now(self, node: UnifiedTreeNode) -> None:
        lru = self.tree_core.lru_lists[self.component_type]
        if (
            lru.is_spared(node)
            and node.component_data[self.component_type].lock_ref == 0
            and not self._is_in_branch_tail(node)
        ):
            lru.unspare(node)

    def _maybe_split_leaf_for_swa_lock(
        self,
        leaf: UnifiedTreeNode,
        cache_actions: list[CacheAction | ComponentAction],
    ) -> Optional[UnifiedTreeNode]:
        """Cap a fresh in-window SWA leaf at one page-aligned window so locking it pins
        only one window of SWA pool, not the whole (long chunked-prefill) leaf; return
        the split-off parent (older window) or None. The SWA value is stamped later, so
        this runs on the tombstone leaf.
        """
        ct = self.component_type
        cd = leaf.component_data[ct]
        if leaf is self.tree_core.root_node or cd.lock_ref > 0:
            return None

        page_size = self.tree_core.page_size
        # Smallest page-aligned size that still covers the sliding window.
        tail_size = (self.sliding_window_size + page_size - 1) // page_size * page_size
        leaf_len = len(leaf.key)
        if leaf_len <= tail_size:
            return None
        split_at = leaf_len - tail_size
        if page_size > 1 and (split_at % page_size != 0 or leaf_len % page_size != 0):
            return None

        new_parent, action = self.tree_core._split_node(leaf.key, leaf, split_at)
        assert action is None or action.ack_id is None, (
            "fresh SWA leaf cannot be write-through-pending"
        )
        if action is not None:
            cache_actions.append(action)
        return new_parent

    def redistribute_on_node_split(
        self, new_parent: UnifiedTreeNode, child: UnifiedTreeNode
    ):
        super().redistribute_on_node_split(new_parent, child)
        ct = self.component_type
        parent_cd = new_parent.component_data[ct]
        child_cd = child.component_data[ct]
        if parent_cd.host_value is None:
            return
        host_lru = self.tree_core.host_lru_lists[ct]
        # Host-locked halves stay out of the host LRU: in-flight IO
        # holds them, and host acquire removed the node at 0->1.
        if parent_cd.value is None and parent_cd.host_lock_ref == 0:
            if host_lru.in_list(child):
                host_lru.insert_after(child, new_parent)
            else:
                host_lru.insert_mru(new_parent)
        if (
            child_cd.value is None
            and child_cd.host_lock_ref == 0
            and not host_lru.in_list(child)
        ):
            host_lru.insert_mru(child)

    def evict_component(
        self,
        node: UnifiedTreeNode,
        device_frees: dict[ComponentType, list[torch.Tensor]],
        host_frees: dict[ComponentType, list[torch.Tensor]],
        cache_actions: list[CacheAction | ComponentAction],
        target: EvictLayer = EvictLayer.DEVICE,
    ) -> tuple[int, int]:
        ct = self.component_type
        cd = node.component_data[ct]
        freed = 0
        host_freed = 0

        # Device layer
        if EvictLayer.DEVICE in target and cd.value is not None:
            # Pass full indices to free_swa so slots with no SWA pair are
            # skipped. Freeing swa_value directly would double free those
            # entries since they all map to the same sentinel slot.
            device_frees[self.component_type].append(
                node.component_data[BASE_COMPONENT_TYPE].value
            )
            freed = self.reclaimable_value_len(node)
            self.tree_core.component_evictable_size_[ct] -= freed
            cd.value = None
            if cd.metadata.pop("prompt_end", None) and node.parent is not None:
                self._recheck_window_above(node.parent)

        # Host layer
        host_lru = self.tree_core.host_lru_lists[ct]
        if EvictLayer.HOST in target and cd.host_value is not None:
            host_freed = len(cd.host_value)
            host_frees[ct].append(cd.host_value)
            cd.host_value = None
            if host_lru.in_list(node):
                host_lru.remove_node(node)

        # After device tombstone: if host_value remains, move into host LRU
        if (
            target is EvictLayer.DEVICE
            and cd.value is None
            and cd.host_value is not None
        ):
            if not host_lru.in_list(node):
                host_lru.insert_mru(node)

        # A node without SWA on either tier ends every match through it.
        if (freed or host_freed) and cd.value is None and cd.host_value is None:
            if node.parent is not None:
                self._recheck_window_above(node.parent)
            self._recheck_window_below(node)

        return freed, host_freed

    def eviction_priority(self, is_leaf: bool) -> int:
        return 0 if is_leaf else 1

    def evict_device_start(
        self,
        request_cnt: int,
        *,
        collapse_leaves: bool = True,
        spare_tails: bool = True,
    ) -> None:
        """Begin a device-eviction walk. Without ``collapse_leaves``, evicting an
        entry on a device leaf strips this component only, leaving Full; without
        ``spare_tails``, branch tails go in plain LRU order."""
        super().evict_device_start(request_cnt)
        self._evict_device_collapse_leaves = collapse_leaves
        self._evict_device_spares_tails = spare_tails

    def collapses_leaves(self) -> bool:
        return self._evict_device_collapse_leaves

    def _is_in_branch_tail(self, node: UnifiedTreeNode) -> bool:
        """Whether tombstoning ``node`` leaves a match point without a full window:
        a leaf, a fork or a prompt-end checkpoint lies less than one window below it
        on a live path, and the window behind that point is live."""
        ct = self.component_type
        window = self.sliding_window_size
        above = self._live_tokens_above(node)
        # (candidate, tokens from node's start to the candidate's end)
        stack = [(node, len(node.key))]
        while stack:
            x, tokens = stack.pop()
            is_match_point = len(x.children) != 1 or x.component_data[ct].metadata.get(
                "prompt_end"
            )
            if is_match_point and tokens + above >= window:
                return True
            for child in x.children.values():
                below = tokens + len(child.key)
                if below - len(node.key) < window and not self._is_swa_dead(child):
                    stack.append((child, below))
        return False

    def _live_tokens_above(self, node: UnifiedTreeNode) -> int:
        """Live SWA tokens above ``node``, up to one window;
        a full window at the root."""
        window = self.sliding_window_size
        tokens, x = 0, node.parent
        while tokens < window:
            if x is self.tree_core.root_node:
                return window
            if self._is_swa_dead(x):
                return tokens
            tokens += len(x.key)
            x = x.parent
        return tokens

    def _is_swa_dead(self, node: UnifiedTreeNode) -> bool:
        cd = node.component_data[self.component_type]
        return cd.value is None and cd.host_value is None

    def _restart_device_walk(self) -> None:
        lru = self.tree_core.lru_lists[self.component_type]
        if self.tree_core.enable_session_radix_cache:
            lru.cursor_begin()
            self._evict_device_cursor = lru.cursor_next()
        else:
            self._evict_device_cursor = lru.get_lru_no_lock()

    def _skip_branch_tails(self) -> None:
        """Carry locked windows and branch tails behind the spare marker in LRU order;
        once no unreferenced window is left, reclaim from the LRU end."""
        ct = self.component_type
        lru = self.tree_core.lru_lists[ct]
        while self._evict_device_spares_tails:
            # The session partition sentinel stops it: referenced windows go last.
            x = lru.first_unspared()
            if x is None:
                self._evict_device_spares_tails = False
                self._restart_device_walk()
            elif x is self._evict_device_offered:
                # The caller could not free it (a failed backup, a pinned child):
                # pass it this walk and recheck it once the walk ends.
                lru.spare(x)
                self._evict_device_declined.add(x)
                self._recheck_spared(x)
            elif x.component_data[ct].lock_ref > 0 or self._is_in_branch_tail(x):
                lru.spare(x)
            else:
                self._evict_device_cursor = x
                return

    def _skip_declined(self) -> None:
        """Move the reclaim cursor past leaves the caller could not free."""
        lru = self.tree_core.lru_lists[self.component_type]
        enabled = self.tree_core.enable_session_radix_cache
        while self._evict_device_cursor in self._evict_device_declined:
            self._evict_device_cursor = (
                lru.cursor_next()
                if enabled
                else lru.get_prev_no_lock(self._evict_device_cursor)
            )

    def _evict_device_start(self, request_cnt: int) -> None:
        """Begin the device-eviction walk at the spare marker."""
        self._evict_device_request_cnt = request_cnt
        self._evict_device_spares_tails = True
        self._evict_device_offered = None
        self._evict_device_declined.clear()
        if self.tree_core.enable_session_radix_cache:
            self.tree_core.lru_lists[self.component_type].cursor_begin()
        self._evict_device_cursor = None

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
        the LRU tail; the first pass takes its candidate at the spare marker.
        """
        ct = self.component_type
        lru = self.tree_core.lru_lists[ct]
        enabled = self.tree_core.enable_session_radix_cache
        reclaiming = not self._evict_device_spares_tails
        if (
            reclaiming
            and self._evict_device_cursor is not None
            and not lru.in_list(self._evict_device_cursor)
        ):
            self._evict_device_cursor = (
                lru.cursor_next() if enabled else lru.get_lru_no_lock()
            )
        if tracker[ct] >= self._evict_device_request_cnt:
            return None
        self._skip_branch_tails()
        reclaiming = not self._evict_device_spares_tails
        if reclaiming and self._evict_device_declined:
            self._skip_declined()
        if self._evict_device_cursor is None or not lru.in_list(
            self._evict_device_cursor
        ):
            return None

        x = self._evict_device_cursor
        assert x.component_data[ct].value is not None
        if (
            self._evict_device_collapse_leaves
            and x in self.tree_core.evictable_device_leaves
            and (not enabled or self._can_evict_leaf_atomically(x))
        ):
            if reclaiming:
                self._evict_device_cursor = (
                    lru.cursor_next() if enabled else lru.get_prev_no_lock(x)
                )
            else:
                # The caller frees the leaf; if it cannot, the next step passes it.
                self._evict_device_offered = x
            return x.id
        if reclaiming and not enabled:
            self._evict_device_cursor = lru.get_prev_no_lock(x)
        cd = x.component_data[ct]
        if (
            self.tree_core.enable_hicache
            and self.tree_core.is_write_back
            and self.tree_core.has_swa_host_pool
            and cd.host_value is None
            and not x.backuped
            and x.component_data[BASE_COMPONENT_TYPE].value is not None
        ):
            # Reserve the whole unbacked window, not just this victim, before
            # its best-effort host backup and resumed internal tombstone.
            needed = sum(
                len(node.component_data[ct].value)
                for node in self._collect_unbacked_swa_nodes(x)
            )
            if needed:
                if not self._independent and ct == self.tree_core.slot_id(TREE_WINDOW):
                    # The tree's one window defers its backup to the controller
                    # and resumes the tombstone after it, as the native core
                    # does.
                    return InternalStateBackup(node_id=x.id, num_tokens=needed)
                # Stand-alone windows back up inline, each alike.
                if (
                    self._swa_kv_pool_host is not None
                    and self._swa_kv_pool_host.available_size() < needed
                ):
                    self.cache.evict_host(needed, ct)
                self.cache.backup_node_for_write_back(x.id)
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
        if reclaiming and enabled:
            self._evict_device_cursor = lru.cursor_next()
        return None

    def _evict_device_end(self) -> None:
        """Clear the device-eviction walk cursor state."""
        lru = self.tree_core.lru_lists[self.component_type]
        if self.tree_core.enable_session_radix_cache:
            lru.cursor_end()
        self._evict_device_cursor = None
        self._evict_device_offered = None
        self._evict_device_declined.clear()
        self._evict_device_collapse_leaves = True
        for node in self._evict_device_pending_recheck:
            self._recheck_spared_now(node)
        self._evict_device_pending_recheck = []

    def acquire_component_lock(
        self,
        node: UnifiedTreeNode,
        result: IncLockRefResult,
        lock_host: bool = False,
    ) -> IncLockRefResult:
        """Lock the contiguous segment covering the trailing window.

        Every node in [node, boundary] is counted, tombstones included, so
        the paired release decrements the same contiguous segment with no
        carried skip state. Coverage is position-based (len(cur.key)); the
        boundary node is always uuid-stamped, so a release without a uuid
        means the segment reached the root. Ledger/LRU transitions track
        only data-bearing nodes; a value materialized later under lock is
        credited to protected by set_component_device_value.
        """
        ct = self.component_type
        root = self.tree_core.root_node
        sliding_window_size = self.sliding_window_size
        covered = 0
        swa_uuid = None
        uuid_key = "host_uuid" if lock_host else "uuid"
        lru = (
            self.tree_core.host_lru_lists[ct]
            if lock_host
            else self.tree_core.lru_lists[ct]
        )

        cur = node
        while cur != root and covered < sliding_window_size:
            comp = cur.component_data[ct]
            value = comp.host_value if lock_host else comp.value
            ref = comp.host_lock_ref if lock_host else comp.lock_ref
            if ref == 0 and value is not None:
                if lock_host:
                    if lru.in_list(cur):
                        lru.remove_node(cur)
                else:
                    key_len = self.reclaimable_value_len(cur)
                    self.tree_core.component_evictable_size_[ct] -= key_len
                    self.tree_core.component_protected_size_[ct] += key_len
            if lock_host:
                comp.host_lock_ref = ref + 1
            else:
                comp.lock_ref = ref + 1
            covered += len(cur.key)
            if covered >= sliding_window_size:
                if comp.metadata.get(uuid_key) is None:
                    comp.metadata[uuid_key] = next_component_uuid(ct)
                swa_uuid = comp.metadata[uuid_key]
            cur = cur.parent

        result.set_lock_uuid(ct, swa_uuid, lock_host=lock_host)
        return result

    def release_component_lock(
        self,
        node: UnifiedTreeNode,
        params: DecLockRefParams,
        lock_host: bool = False,
    ) -> None:
        ct = self.component_type
        root = self.tree_core.root_node
        if node is root:
            return
        swa_uuid_for_lock = params.get_lock_uuid(ct, lock_host=lock_host)
        dec_swa = True
        uuid_key = "host_uuid" if lock_host else "uuid"

        cur = node
        while cur != root and dec_swa:
            comp = cur.component_data[ct]
            ref = comp.host_lock_ref if lock_host else comp.lock_ref
            # Acquire counted every segment node and splits copy refs, so a
            # zero here means the release does not mirror its acquire.
            assert ref > 0, (
                f"SWA segment release hit {'host_' if lock_host else ''}"
                f"lock_ref=0 on node {cur.id}"
            )
            value = comp.host_value if lock_host else comp.value
            if ref == 1 and value is not None:
                if lock_host:
                    if comp.value is None:
                        host_lru = self.tree_core.host_lru_lists[ct]
                        if not host_lru.in_list(cur):
                            host_lru.insert_mru(cur)
                else:
                    key_len = self.reclaimable_value_len(cur)
                    self.tree_core.component_evictable_size_[ct] += key_len
                    self.tree_core.component_protected_size_[ct] -= key_len
            if lock_host:
                comp.host_lock_ref = ref - 1
            else:
                comp.lock_ref = ref - 1
            if ref == 1:
                # This may have been the last lock holding the node out of
                # the evictable-leaf sets; refresh it here rather than rely
                # on the Full walk running after this one.
                self.tree_core._update_evictable_leaf_sets(cur)
                if not lock_host:
                    self._recheck_spared(cur)
            if swa_uuid_for_lock and comp.metadata.get(uuid_key) == swa_uuid_for_lock:
                dec_swa = False
            cur = cur.parent

    def release_window_lock(
        self,
        node: UnifiedTreeNode,
        swa_uuid_for_lock: Optional[int],
        device_frees: dict[ComponentType, list[torch.Tensor]],
        host_frees: dict[ComponentType, list[torch.Tensor]],
        cache_actions: list[CacheAction | ComponentAction],
    ) -> None:
        """Early-release the SWA lock along [node, swa_uuid_for_lock]; this
        method touches only SWA state. The wrapping ``dec_swa_lock_only`` also
        drops strictly-lower-priority co-located locks (e.g. Mamba) per the
        receipt; the Full lock stays so the request's prefix is protected.

        Called when a request's decode position has advanced past the sliding
        window. The caller must invoke this at most once per
        (node, swa_uuid_for_lock) pair.
        """
        ct = self.component_type
        root = self.tree_core.root_node

        cur = node
        while cur is not root:
            cd = cur.component_data[ct]
            assert cd.lock_ref > 0, (
                f"SWA window release hit lock_ref=0 on node {cur.id}"
            )
            cd.lock_ref -= 1
            if cd.lock_ref == 0:
                self.tree_core._update_evictable_leaf_sets(cur)
                self._recheck_spared(cur)
            if cd.lock_ref == 0 and cd.value is not None:
                value_len = self.reclaimable_value_len(cur)
                self.tree_core.component_protected_size_[ct] -= value_len
                self.tree_core.component_evictable_size_[ct] += value_len
                if self.tree_core._is_device_leaf(cur):
                    self.tree_core._evict_component_and_detach_lru(
                        cur,
                        self,
                        target=EvictLayer.DEVICE,
                        device_frees=device_frees,
                        host_frees=host_frees,
                        cache_actions=cache_actions,
                    )

            if swa_uuid_for_lock and cd.metadata.get("uuid") == swa_uuid_for_lock:
                break
            cur = cur.parent

    def prepare_for_caching_req(
        self,
        req: Req,
        insert_params: InsertParams,
        token_ids_len: int,
        is_finished: bool,
    ) -> Optional[int]:
        # Unfinished requests can already have an SWA-evicted prefix; preserve
        # that boundary so insertion creates a tombstone instead of live SWA KV.
        insert_params.set_evicted_seqlen(
            self.component_type, req.kv.get_evicted_seqlen(self.window_sub_pool)
        )

        # A recurrent checkpoint must stay attached to its exact token prefix.
        # Let MambaComponent select the insertion length for hybrid caches.
        if self.cache.is_mamba_enabled:
            return None

        branching_seqlen = req.swa_branching_seqlen
        if branching_seqlen is None or branching_seqlen <= req.kv.cache_protected_len:
            return None

        # An EAGLE key with N bigrams spans N + 1 raw tokens.
        effective_cache_len = branching_seqlen + int(self.tree_core.is_eagle)
        if effective_cache_len > token_ids_len:
            return None

        # Record the logical SWA branch boundary for insertion.
        insert_params.swa_branching_seqlen = branching_seqlen
        return effective_cache_len

    def _free_out_of_window_slots(
        self,
        req: Req,
        pre_len: int,
        *,
        retain_ranges: Optional[list[tuple[int, int]]] = None,
    ) -> None:
        floor = self.cache.swa_retain_floor(req, window=self.sliding_window_size)
        self.cache.kv_storage().advance(
            req,
            pre_len,
            window=self.sliding_window_size,
            retain_floor=floor,
            window_sub_pool=self.window_sub_pool,
            reprefill_tail_tokens=self.cache.window_reprefill_tail_tokens(req),
            shares_prefixes=True,
            retain_ranges=retain_ranges,
        )

    def free_out_of_window_slots(
        self,
        req: Req,
        pre_len: int,
        insert_params: InsertParams,
        *,
        retain_ranges: Optional[list[tuple[int, int]]] = None,
    ) -> None:
        self._free_out_of_window_slots(req, pre_len, retain_ranges=retain_ranges)
        insert_params.set_evicted_seqlen(
            self.component_type, req.kv.get_evicted_seqlen(self.window_sub_pool)
        )

    def cleanup_after_caching_req(
        self,
        req: Req,
        is_finished: bool,
        insert_result: Optional[InsertResult] = None,
        insert_params: Optional[InsertParams] = None,
    ) -> None:
        if insert_result is not None and insert_result.swa_branch_inserted:
            req.swa_branching_seqlen = None

        # Free unused SWA slots after inserting the branch, but not the window
        # of an interior resume point above the branch that the same checkpoint
        # (or the unpublished advance that follows) still inserts or keeps.
        if (
            not is_finished
            and insert_result is not None
            and insert_result.swa_branch_inserted
            and envs.SGLANG_OPT_UNIFIED_CACHE_FREE_OUT_OF_WINDOW_SLOTS.get()
        ):
            forward_key_len = len(req.get_fill_ids()) - int(self.tree_core.is_eagle)
            forward_key_len = self.cache.swa_branch_free_frontier(forward_key_len)
            self._free_out_of_window_slots(req, forward_key_len - 1)

    # ---- HiCache Hooks ----

    def prepare_prefetch(
        self,
        node_id: NodeId,
        *,
        prefetch_tokens: int = 0,
    ) -> PreparePrefetchResult:
        # unified_kv keeps SWA as a device-only ring -- nothing to prefetch into.
        if self._swa_kv_pool_host is None:
            return PreparePrefetchResult()
        num_pages = min(prefetch_tokens // self.cache.page_size, self.full_window_pages)
        return PreparePrefetchResult(staging_tokens=num_pages * self.cache.page_size)

    def alloc_prefetch_staging(self, num_tokens: int) -> Optional[torch.Tensor]:
        assert self._swa_kv_pool_host is not None
        host_indices = self._swa_kv_pool_host.alloc(num_tokens)
        if host_indices is None:
            self.cache.evict_host(num_tokens, self.component_type)
            host_indices = self._swa_kv_pool_host.alloc(num_tokens)
        return host_indices

    def buffer_backup_keys(
        self, node: UnifiedTreeNode, hash_values: list[str]
    ) -> dict[PoolName, list[str]]:
        # Buffer mode stages the node's own SWA rows, one key per page from
        # the chain's tail, so admission needs no transfer (and no device op).
        if not self.tree_core.is_host_memory_buffer_only:
            return {}
        cd = node.component_data[self.component_type]
        if not self.tree_core.has_swa_host_pool or cd.value is None:
            return {self.pool_name: []}
        rows = (
            node.component_data[BASE_COMPONENT_TYPE].value
            if self._unified_allocator() is not None
            else cd.value
        )
        num_pages = len(rows) // self._swa_kv_pool_host.page_size
        if num_pages == 0 or num_pages > len(hash_values):
            return {self.pool_name: []}
        return {self.pool_name: list(hash_values[-num_pages:])}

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

        # unified_kv keeps SWA as a device-only ring.
        if not self.tree_core.has_swa_host_pool and self.tree_core.enable_hicache:
            return None

        if phase == CacheTransferPhase.BACKUP_HOST:
            unbacked_swa_nodes = self._collect_unbacked_swa_nodes(node)
            if not unbacked_swa_nodes:
                return None
            unbacked_swa_nodes.reverse()
            # The unified pool names window rows by the owner's token ids; the
            # transfer translates them when it is submitted, after any move.
            value_type = (
                BASE_COMPONENT_TYPE if self._unified_allocator() is not None else ct
            )
            return [
                PoolTransfer(
                    name=self.pool_name,
                    device_indices=torch.cat(
                        [n.component_data[value_type].value for n in unbacked_swa_nodes]
                    ).to(torch.int64),
                    nodes_to_load=[n.id for n in unbacked_swa_nodes],
                )
            ]

        if phase == CacheTransferPhase.LOAD_BACK:
            # `node` is best_match_node; the SWA validator guarantees every
            # ancestor within `sliding_window_size` has value or host_value.
            n_swa = 0
            backed_up: list[torch.Tensor] = []
            nodes: list = []
            cur = node
            while (
                cur is not self.tree_core.root_node and n_swa < self.sliding_window_size
            ):
                cd = cur.component_data[ct]
                assert cd.host_value is not None or cd.value is not None
                if cd.value is not None:
                    # device exists, skip it
                    n_swa += len(cd.value)
                else:
                    # host only, collect it
                    backed_up.append(cd.host_value)
                    nodes.append(cur)
                    n_swa += len(cd.host_value)
                cur = cur.parent

            if not backed_up:
                return None

            backed_up.reverse()
            nodes.reverse()

            return [
                PoolTransfer(
                    name=self.pool_name,
                    host_indices=torch.cat(backed_up),
                    device_indices=None,
                    nodes_to_load=[n.id for n in nodes],
                )
            ]

        if phase == CacheTransferPhase.BACKUP_STORAGE:
            cd = node.component_data[ct]
            if cd.host_value is None or not node.hash_value:
                return None
            num_pages = len(cd.host_value) // self.tree_core.page_size
            if num_pages == 0:
                return None
            return [
                PoolTransfer(
                    name=self.pool_name,
                    host_indices=cd.host_value[-num_pages * self.tree_core.page_size :],
                    keys=node.hash_value[-num_pages:],
                    hit_policy=PoolHitPolicy.TRAILING_PAGES,
                )
            ]

        if phase == CacheTransferPhase.PREFETCH:
            # Staging is allocated once the hit is known; the placeholders carry
            # the planned page count and _sync_trailing_keys fills the real hashes.
            num_pages = staging_tokens // self.tree_core.page_size
            if num_pages == 0:
                return None
            return [
                PoolTransfer(
                    name=self.pool_name,
                    keys=["__placeholder__"] * num_pages,
                    hit_policy=PoolHitPolicy.TRAILING_PAGES,
                )
            ]

        return None

    def build_external_linker_transfer(
        self,
        phase: LinkerTransferPhase,
        node: Optional[UnifiedTreeNode],
        keys: Optional[Sequence[str]],
    ) -> Optional[PoolTransfer]:
        page = self.cache.page_size
        window_pages = (self.sliding_window_size + page - 1) // page

        if phase == LinkerTransferPhase.OFFLOAD:
            if node is None or not node.hash_value:
                return None
            value = node.component_data[self.component_type].value
            if value is None or len(value) < page:
                return None

            num_pages = len(value) // page
            return PoolTransfer(
                name=self.pool_name,
                device_indices=value[-num_pages * page :].to(torch.int64),
                keys=node.hash_value[-num_pages:],
                hit_policy=PoolHitPolicy.TRAILING_PAGES,
            )

        if not keys:
            return None

        # `keys` already start at the first device-uncached page, so the trailing
        # window is simply their tail.
        tail_keys = list(keys[max(0, len(keys) - window_pages) :])
        if not tail_keys:
            return None

        transfer = PoolTransfer(
            name=self.pool_name,
            keys=tail_keys,
            hit_policy=PoolHitPolicy.TRAILING_PAGES,
        )
        if phase == LinkerTransferPhase.LOAD:
            num_tokens = len(tail_keys) * page
            storage, sub_pool = self.storage_and_sub_pool()
            if not storage.units_fit(sub_pool, num_tokens):
                self.cache.evict_for_alloc(
                    KVDemand(window_tokens={sub_pool: num_tokens})
                )
            transfer.device_indices = storage.take_units(sub_pool, num_tokens)
            if transfer.device_indices is None:
                return None
            transfer.device_indices = transfer.device_indices.to(torch.int64)
        return transfer

    def update_external_linker_load(
        self,
        phase: ExternalLinkerLoadPhase,
        req: Req,
        full_transfer: PoolTransfer,
        transfer: PoolTransfer,
        prefix_len: int,
    ) -> Optional[PoolTransfer]:
        storage, sub_pool = self.storage_and_sub_pool()
        if phase == ExternalLinkerLoadPhase.ABORT:
            storage.release_taken(sub_pool, transfer.device_indices)
            return None

        if phase == ExternalLinkerLoadPhase.PREPARE:
            swa_len = len(transfer.device_indices)
            storage.bind_window(
                sub_pool,
                full_transfer.device_indices[-swa_len:],
                transfer.device_indices,
            )
            page = self.cache.page_size
            window = ((self.sliding_window_size + page - 1) // page) * page
            boundary = max(0, prefix_len - window)
            req.kv.set_evicted_seqlen(
                self.window_sub_pool,
                max(req.kv.get_evicted_seqlen(self.window_sub_pool), boundary),
            )
        return transfer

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
            if not transfers or transfers[0].host_indices is None:
                return
            xfer = transfers[0]
            offset = 0
            for node_id in xfer.nodes_to_load or [node.id]:
                target = self.tree_core.node_by_id(node_id)
                cd = target.component_data[ct]
                assert cd.value is not None and cd.host_value is None
                size = len(cd.value)
                cd.host_value = xfer.host_indices[offset : offset + size].clone()
                offset += size
            assert offset == len(xfer.host_indices)
            return

        if phase == CacheTransferPhase.LOAD_BACK:
            assert transfers and transfers[0].device_indices is not None
            xfer = transfers[0]
            device_indices = xfer.device_indices

            full_chunks: list[torch.Tensor] = []
            swa_chunks: list[torch.Tensor] = []
            offset = 0
            for nid in xfer.nodes_to_load or []:
                n = self.tree_core.node_by_id(nid)
                cd_n = n.component_data[ct]
                cd_full_n = n.component_data[BASE_COMPONENT_TYPE]
                n_tokens = len(cd_n.host_value)
                swa_chunk = device_indices[offset : offset + n_tokens].clone()
                self.tree_core.set_component_device_value(
                    n.id, self.component_type, swa_chunk
                )
                assert cd_full_n.value is not None and len(cd_full_n.value) == n_tokens
                full_chunks.append(cd_full_n.value)
                swa_chunks.append(swa_chunk)
                offset += n_tokens
            assert offset == len(xfer.host_indices)
            # rebuild the mapping for the loaded SWA chunk, defer to orchestrator level
            if full_chunks:
                cache_actions.append(
                    RebuildFullToSWAMapping(
                        full_chunks, swa_chunks, component_type=self.component_type
                    )
                )
            return

        if phase == CacheTransferPhase.PREFETCH:
            self._commit_prefetch(
                node,
                transfers,
                cache_actions=cache_actions,
                insert_result=insert_result,
                pool_storage_result=pool_storage_result,
            )
            return

    def _release_swa_host(
        self,
        host_indices: torch.Tensor,
        cache_actions: list[CacheAction | ComponentAction],
    ) -> None:
        if host_indices is not None and host_indices.numel() > 0:
            cache_actions.append(
                FreeComponentHostSlot(
                    [host_indices], component_type=self.component_type
                )
            )

    def _attach_swa_host_value(
        self, node: UnifiedTreeNode, host_indices: torch.Tensor
    ) -> None:
        """Write host_indices into node's SWA host_value and refresh tree state."""
        ct = self.component_type
        cd = node.component_data[ct]
        cd.host_value = host_indices.clone()
        host_lru = self.tree_core.host_lru_lists[ct]
        if cd.value is None and not host_lru.in_list(node):
            host_lru.insert_mru(node)
        self.tree_core._update_evictable_leaf_sets(node)
        if node.parent:
            self.tree_core._update_evictable_leaf_sets(node.parent)

    def _commit_prefetch(
        self,
        anchor,
        transfers: list[PoolTransfer],
        *,
        cache_actions: list[CacheAction | ComponentAction],
        insert_result: Optional[InsertResult] = None,
        pool_storage_result: Optional[PoolTransferResult] = None,
    ) -> None:
        """Fill the prefetched SWA window onto the leaf→anchor path.

        All-or-nothing over the staged window: ``loaded_pages`` is the cross-rank
        MIN, so ``loaded_pages < window_pages`` drops the whole window (keeps the
        tree identical across TP ranks). Otherwise map the buffer to token range
        ``[loaded_start, total_len)`` and walk leaf→anchor, filling SWA
        tombstones and releasing slices that already have host_value.
        """
        if not transfers:
            return
        ct = self.component_type
        page_size = self.tree_core.page_size
        host_indices = transfers[0].host_indices
        window_require_pages = (
            host_indices.numel() // page_size if host_indices is not None else 0
        )
        loaded_pages = (
            pool_storage_result.extra_pool_hit_pages.get(self.pool_name, 0)
            if pool_storage_result
            else 0
        )
        target = (
            self.tree_core.node_by_id(insert_result.inserted_host_node)
            if insert_result is not None
            and insert_result.inserted_host_node is not None
            else None
        )
        if (
            target is None
            or window_require_pages == 0
            or loaded_pages < window_require_pages
        ):
            self._release_swa_host(host_indices, cache_actions)
            return

        # Buffer covers token range [loaded_start, total_len).
        loaded_start = insert_result.total_len - window_require_pages * page_size

        # Walk leaf → anchor; ``pos`` is the right edge of ``cur`` in tokens.
        pos, cur = insert_result.total_len, target
        while cur is not anchor and pos > loaded_start:
            node_start = pos - len(cur.key)
            # Intersection of cur's range and the buffer.
            fill_start = max(node_start, loaded_start)
            fill_len = pos - fill_start
            buf_off = fill_start - loaded_start
            slice_ = host_indices[buf_off : buf_off + fill_len]

            cd = cur.component_data[ct]
            if cd.host_value is None and fill_len > 0:
                # Tombstone: split off the in-buffer tail if needed, then fill.
                if fill_start > node_start:
                    _, action = self.tree_core._split_node(
                        cur.key, cur, fill_start - node_start
                    )
                    if action is not None:
                        cache_actions.append(action)
                self._attach_swa_host_value(cur, slice_)
            else:
                # Already has SWA (or empty overlap): drop this slice.
                self._release_swa_host(slice_, cache_actions)

            pos = node_start
            cur = cur.parent

        # Buffer prefix that fell outside the anchor→leaf path.
        if pos > loaded_start:
            self._release_swa_host(host_indices[: pos - loaded_start], cache_actions)

    def drive_host_eviction(
        self,
        num_tokens: int,
        tracker: dict[ComponentType, int],
        device_frees: dict[ComponentType, list[torch.Tensor]],
        host_frees: dict[ComponentType, list[torch.Tensor]],
        cache_actions: list[CacheAction | ComponentAction],
    ) -> None:
        """Evict SWA host resources.
        Internal nodes: private tombstone (free SWA host only).
        Host leaves: atomic eviction via _evict_host_leaf."""
        ct = self.component_type
        host_lru = self.tree_core.host_lru_lists[ct]
        enabled = self.tree_core.enable_session_radix_cache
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
            if enabled:
                x = host_lru.cursor_next(host_lock=True)
            else:
                x = x_next
        if enabled:
            host_lru.cursor_end()

    def free_host_values(self, host_values: list[torch.Tensor]) -> None:
        if self._swa_kv_pool_host is None:
            return
        for host_value in host_values:
            self.cache.host_pool_group.free(host_value, pool=self.pool_name)

    def apply_component_action(self, action: ComponentAction) -> None:
        storage, sub_pool = self.storage_and_sub_pool()
        if isinstance(action, FreeComponentDeviceSlot):
            for indices in action.indices:
                # Component values are page-aligned copies of a kv row.
                storage.free_units(sub_pool, indices)
            return
        if isinstance(action, FreeComponentHostSlot):
            for host_indices in action.host_indices:
                if host_indices is not None and host_indices.numel() > 0:
                    self.cache.cache_controller.append_host_mem_release(
                        extra_pools=[
                            PoolTransfer(name=self.pool_name, host_indices=host_indices)
                        ]
                    )
            return
        if isinstance(action, RebuildFullToSWAMapping):
            assert len(action.full_indices) == len(action.swa_indices)
            for full, swa in zip(action.full_indices, action.swa_indices):
                storage.bind_window(sub_pool, full, swa)
            return
        if isinstance(action, RecoverEvictedSWA):
            self._set_swa(action.kept_full, action.incoming_full)
            return
        if isinstance(action, RecoverSWAWithLockedFull):
            # Keep the locked full; hand the node the INCOMING ids' swa pages,
            # freeing only the incoming full, then store the swa on the node.
            swa_value = self._set_swa(action.kept_full, action.incoming_full)
            storage.release_rehomed_owner_rows(action.incoming_full)
            self.tree_core.set_component_device_value(
                action.node_id, self.component_type, swa_value
            )
            return
        if isinstance(action, SWARebuild):
            if not self._independent:
                self.tree_core.set_component_device_value(
                    action.node_id,
                    self.component_type,
                    self._translate_full_to_swa(action.source_value),
                )
                return
            # A later window hook may split this span before actions execute.
            # Publish every resulting fragment, including the new ancestors.
            node = self.tree_core.node_by_id(action.node_id)
            remaining = action.source_value.numel()
            while remaining:
                count = len(node.key)
                assert 0 < count <= remaining
                source = action.source_value[remaining - count : remaining]
                self.tree_core.set_component_device_value(
                    node.id, self.component_type, self._translate_full_to_swa(source)
                )
                remaining -= count
                node = node.parent
            return
        raise AssertionError(
            f"SWAComponent: unhandled ComponentAction {type(action).__name__}"
        )
