//! SWA (sliding-window attention) component driver: overrides the methods SWA
//! customizes and inherits the rest from the `TreeComponent` defaults.
//! SWA values arrive pool-resolved; the full->SWA index translation happens at
//! the cache boundary.

use std::collections::HashMap;

use tch::{Kind, Tensor};

use crate::cache_action::{
    DeviceFrees, FreeComponentHostSlot, FreeDeviceKVFullOnly, RebuildFullToSwaMapping,
    RecoverSwaWithLockedFull, SwaRebuild,
};
use crate::components::TreeComponent;
use crate::components::{ComponentType, FULL, Family, SWA};
use crate::node::ChildKeyType;
use crate::node::Node;
use crate::node::{NodeId, NodeIdx_, TreeCoreRuntimeError, ValueSlotIdx};
use crate::unified_tree_core::{
    CacheActions, CacheInitParams, CacheTransferPhase, DecLockRefParams, EvictLayer,
    IncLockRefResult, InsertCommitParams, InsertParams, InsertResult, LRURefreshPhase,
    MatchPrefixParams, MatchResult, PoolHitPolicy, PoolName, PoolTransfer, PoolTransferResult,
    UnifiedTreeCore,
};

/// SWA component driver; owns the SWA device/host value slots.
pub struct SwaComponent {
    /// Sliding window size in tokens.
    sliding_window_size: usize,
    /// Per-request rings are rebuilt by the request and do not gate tree reuse.
    swa_req_ring: bool,
    preserve_full_ids: bool,
}

impl SwaComponent {
    /// The component's device value slot.
    pub const DEVICE: ValueSlotIdx = ValueSlotIdx::device(SWA);
    /// The component's host value slot.
    pub const HOST: ValueSlotIdx = ValueSlotIdx::host(SWA);
}

impl SwaComponent {
    /// Build the driver from the tree's init params.
    pub fn new(params: &CacheInitParams) -> Self {
        let sliding_window_size = params
            .swa_sliding_window_size
            .expect("the SWA component requires swa_sliding_window_size");
        assert!(
            sliding_window_size > 0,
            "swa_sliding_window_size must be positive"
        );
        SwaComponent {
            sliding_window_size,
            swa_req_ring: params.swa_req_ring,
            preserve_full_ids: false,
        }
    }

    /// Keep the node's FULL IDs during unlocked window recovery.
    pub fn preserving_full_ids(mut self) -> Self {
        self.preserve_full_ids = true;
        self
    }

    /// Cap a fresh in-window SWA leaf at one page-aligned window so locking it pins
    /// only one window of SWA pool, not the whole (long chunked-prefill) leaf; return
    /// the split-off parent (older window) or None. The SWA value is stamped later, so
    /// this runs on the tombstone leaf.
    fn maybe_split_leaf_for_swa_lock_<K: ChildKeyType>(
        &self,
        tree_core: &mut UnifiedTreeCore<K>,
        leaf_id: NodeIdx_,
        cache_actions: &mut CacheActions,
    ) -> Option<NodeIdx_> {
        let leaf = tree_core.arena.node(leaf_id);
        if leaf.is_root() || leaf.device_lock_ref(SWA) > 0 {
            return None;
        }

        let page_size = tree_core.page_size;
        // Smallest page-aligned size that still covers the sliding window.
        let tail_size = self.sliding_window_size.div_ceil(page_size) * page_size;
        let leaf_len = leaf.key.atom_len();
        if leaf_len <= tail_size {
            return None;
        }
        let split_at = leaf_len - tail_size;
        if page_size > 1
            && (!split_at.is_multiple_of(page_size) || !leaf_len.is_multiple_of(page_size))
        {
            return None;
        }

        let (new_parent, action) = tree_core.split_node_(leaf_id, split_at);
        assert!(
            action.as_ref().is_none_or(|action| action.ack_id.is_none()),
            "fresh SWA leaf cannot be write-through-pending"
        );
        if let Some(action) = action {
            cache_actions.push(Box::new(action));
        }
        Some(new_parent)
    }

    // Tier-selected SWA slot reads for the lock walks; `host` picks the host slot.
    fn has_value<K: ChildKeyType>(node: &Node<K>, host: bool) -> bool {
        if host {
            node.has_host_value(SWA)
        } else {
            node.has_device_value(SWA)
        }
    }

    fn lock_ref<K: ChildKeyType>(node: &Node<K>, host: bool) -> u32 {
        if host {
            node.host_lock_ref(SWA)
        } else {
            node.device_lock_ref(SWA)
        }
    }

    fn inc_lock_ref<K: ChildKeyType>(node: &mut Node<K>, host: bool) {
        if host {
            node.inc_host_lock_ref(SWA);
        } else {
            node.inc_device_lock_ref(SWA);
        }
    }

    fn dec_lock_ref<K: ChildKeyType>(node: &mut Node<K>, host: bool) {
        if host {
            node.dec_host_lock_ref(SWA);
        } else {
            node.dec_device_lock_ref(SWA);
        }
    }

    fn swa_uuid<K: ChildKeyType>(node: &Node<K>, host: bool) -> Option<i64> {
        if host {
            node.swa_host_uuid
        } else {
            node.swa_uuid
        }
    }

    /// Nodes whose SWA data needs a host backup, deepest first. Buffer mode
    /// stages one node per FIFO backup intent; cache mode backs up every
    /// device-only node within one sliding window of `node_id`.
    fn collect_unbacked_swa_nodes_<K: ChildKeyType>(
        &self,
        tree_core: &UnifiedTreeCore<K>,
        node_id: NodeIdx_,
    ) -> Vec<NodeIdx_> {
        if !tree_core.has_swa_host_pool {
            return Vec::new();
        }
        if tree_core.is_host_memory_buffer_only {
            return if tree_core.arena.node(node_id).has_device_value(SWA) {
                vec![node_id]
            } else {
                Vec::new()
            };
        }
        self.collect_unbacked_swa_nodes_in_window_(tree_core, node_id)
    }

    /// Nodes within one sliding window of `node_id` whose SWA data sits on
    /// device with no host copy, deepest first. The walk stops at a node an
    /// in-flight backup already covers: that ack owns everything above it, so
    /// two acks can never claim the same node.
    fn collect_unbacked_swa_nodes_in_window_<K: ChildKeyType>(
        &self,
        tree_core: &UnifiedTreeCore<K>,
        node_id: NodeIdx_,
    ) -> Vec<NodeIdx_> {
        let mut covered_tokens = 0;
        let mut unbacked: Vec<NodeIdx_> = Vec::new();
        let mut cur_id = node_id;
        while covered_tokens < self.sliding_window_size {
            let cur = tree_core.arena.node(cur_id);
            // A copy in the same write-back batch already committed this SWA
            // host value.
            if cur.is_root()
                || (cur.write_through_pending_id.is_some()
                    && !tree_core.is_round_write_pending_(cur))
            {
                break;
            }
            let (on_device, on_host) = (cur.has_device_value(SWA), cur.has_host_value(SWA));
            covered_tokens += if on_device {
                cur.device_value_len(SWA)
            } else if on_host {
                cur.host_value_len(SWA)
            } else {
                break;
            };
            if on_device && !on_host {
                unbacked.push(cur_id);
            }
            cur_id = cur.parent();
        }
        unbacked
    }

    /// Whether tombstoning `node_id` leaves a match point without a full window:
    /// a leaf, a fork or a prompt-end checkpoint lies less than one window below it
    /// on a live path, and the window behind that point is live.
    fn is_in_branch_tail_<K: ChildKeyType>(
        &self,
        tree_core: &UnifiedTreeCore<K>,
        node_id: NodeIdx_,
    ) -> bool {
        let window = self.sliding_window_size;
        let above = self.live_tokens_above_(tree_core, node_id);
        let top_len = tree_core.arena.node(node_id).key.atom_len();
        // (candidate, tokens from node_id's start to the candidate's end)
        let mut stack = vec![(node_id, top_len)];
        while let Some((idx, tokens)) = stack.pop() {
            let node = tree_core.arena.node(idx);
            let is_match_point = node.children.len() != 1 || node.swa_prompt_end;
            if is_match_point && tokens + above >= window {
                return true;
            }
            for &child in node.children.values() {
                let child_node = tree_core.arena.node(child);
                let below = tokens + child_node.key.atom_len();
                if below - top_len < window && !Self::is_swa_dead_(child_node) {
                    stack.push((child, below));
                }
            }
        }
        false
    }

    /// Live SWA tokens above `node_id`, up to one window; a full window at the root.
    fn live_tokens_above_<K: ChildKeyType>(
        &self,
        tree_core: &UnifiedTreeCore<K>,
        node_id: NodeIdx_,
    ) -> usize {
        let window = self.sliding_window_size;
        let mut tokens = 0;
        let mut up = tree_core.arena.node(node_id).try_parent();
        while tokens < window {
            let Some(idx) = up else {
                return window;
            };
            let ancestor = tree_core.arena.node(idx);
            if ancestor.is_root() {
                return window;
            }
            if Self::is_swa_dead_(ancestor) {
                return tokens;
            }
            tokens += ancestor.key.atom_len();
            up = ancestor.try_parent();
        }
        tokens
    }

    fn is_swa_dead_<K: ChildKeyType>(node: &Node<K>) -> bool {
        !node.has_device_value(SWA) && !node.has_host_value(SWA)
    }

    /// Mark `node_id` as a prompt end; the previous prompt end on its path,
    /// which this prompt runs through, loses its mark.
    fn mark_prompt_end_<K: ChildKeyType>(
        &self,
        tree_core: &mut UnifiedTreeCore<K>,
        node_id: NodeIdx_,
    ) {
        tree_core.arena.node_mut(node_id).swa_prompt_end = true;
        let mut cur = tree_core.arena.node(node_id).parent();
        while !tree_core.arena.node(cur).is_root() {
            let node = tree_core.arena.node_mut(cur);
            let cleared = std::mem::take(&mut node.swa_prompt_end);
            let parent = node.parent();
            if cleared {
                self.recheck_window_above_(tree_core, cur);
            }
            cur = parent;
        }
    }

    /// Recheck `node_id` and its ancestors less than one window above its end,
    /// whose branch-tail status depends on the path below them.
    fn recheck_window_above_<K: ChildKeyType>(
        &self,
        tree_core: &mut UnifiedTreeCore<K>,
        mut node_id: NodeIdx_,
    ) {
        let mut tokens_above = 0;
        while !tree_core.arena.node(node_id).is_root() && tokens_above < self.sliding_window_size {
            self.recheck_spared_(tree_core, node_id);
            let node = tree_core.arena.node(node_id);
            tokens_above += node.key.atom_len();
            node_id = node.parent();
        }
    }

    /// Recheck the descendants whose window reaches into `node_id`.
    fn recheck_window_below_<K: ChildKeyType>(
        &self,
        tree_core: &mut UnifiedTreeCore<K>,
        node_id: NodeIdx_,
    ) {
        let mut stack = vec![(node_id, 0)];
        while let Some((parent, base)) = stack.pop() {
            let mut reached: Vec<(NodeIdx_, usize)> = tree_core
                .arena
                .node(parent)
                .children
                .values()
                .map(|&child| (child, base + tree_core.arena.node(child).key.atom_len()))
                .filter(|&(_, tokens_below)| tokens_below < self.sliding_window_size)
                .collect();
            // By id, so both cores recheck in the same order.
            reached.sort_by_key(|&(child, _)| tree_core.arena.node(child).id);
            for (child, tokens_below) in reached {
                self.recheck_spared_(tree_core, child);
                stack.push((child, tokens_below));
            }
        }
    }

    /// Return a spared, unlocked node to the walk if it no longer ends a branch;
    /// during a walk, once the walk ends, so its cursor never jumps.
    fn recheck_spared_<K: ChildKeyType>(
        &self,
        tree_core: &mut UnifiedTreeCore<K>,
        node_id: NodeIdx_,
    ) {
        let state = tree_core.component_state_mut(SWA);
        if state.is_evict_device_ongoing {
            state.evict_device_pending_recheck.push(node_id);
        } else {
            self.recheck_spared_now_(tree_core, node_id);
        }
    }

    fn recheck_spared_now_<K: ChildKeyType>(
        &self,
        tree_core: &mut UnifiedTreeCore<K>,
        node_id: NodeIdx_,
    ) {
        if tree_core.device_lru_list(SWA).is_spared(node_id)
            && tree_core.arena.node(node_id).device_lock_ref(SWA) == 0
            && !self.is_in_branch_tail_(tree_core, node_id)
        {
            tree_core.device_lru_list_mut(SWA).unspare(node_id);
        }
    }

    /// Stamp SWA onto a new leaf's in-window part and mark a prompt end there.
    fn commit_new_leaf_<K: ChildKeyType>(
        &self,
        tree_core: &mut UnifiedTreeCore<K>,
        node_id: NodeIdx_,
        params: &InsertCommitParams<'_>,
        result: &mut InsertResult,
        cache_actions: &mut CacheActions,
    ) {
        let node_start = result.prefix_len;
        let node_end = node_start + tree_core.arena.node(node_id).key.atom_len();
        // A boundary above the leaf skips the split (Python's negative split_pos).
        if params.swa_evicted_seqlen >= node_start {
            let split_pos = params.swa_evicted_seqlen - node_start;
            if split_pos >= tree_core.arena.node(node_id).key.atom_len() {
                // Entire leaf is outside the SWA window; left as a tombstone.
                return;
            }
            if split_pos > 0 {
                // Node straddles the boundary: split into an out-of-window parent
                // (tombstone) and an in-window child; `node` becomes the child.
                let (_, action) = tree_core.split_node_(node_id, split_pos);
                if let Some(action) = action {
                    cache_actions.push(Box::new(action));
                }
            }
        }
        result.record_adopted_range(SWA, node_start.max(params.swa_evicted_seqlen), node_end);
        // Cap the in-window leaf at one window for lock granularity, then rebuild SWA
        // onto the in-window node(s) at apply time; rebuild the older prefix first so
        // the in-window tail lands more-MRU.
        let capped_parent = self.maybe_split_leaf_for_swa_lock_(tree_core, node_id, cache_actions);
        if let Some(capped_parent) = capped_parent {
            cache_actions.push(Box::new(SwaRebuild {
                node_id: tree_core.arena.node(capped_parent).id,
                source_value: tree_core
                    .arena
                    .device_value(capped_parent, FULL)
                    .shallow_clone(),
            }));
        }
        cache_actions.push(Box::new(SwaRebuild {
            node_id: tree_core.arena.node(node_id).id,
            source_value: tree_core.arena.device_value(node_id, FULL).shallow_clone(),
        }));
        if params.swa_prompt_end {
            self.mark_prompt_end_(tree_core, node_id);
        }
    }

    /// Carry locked windows and branch tails behind the spare marker in LRU order;
    /// once nothing else is left, reclaim from the LRU end.
    fn skip_branch_tails_<K: ChildKeyType>(
        &self,
        tree_core: &mut UnifiedTreeCore<K>,
        cursor: Option<NodeIdx_>,
    ) -> Option<NodeIdx_> {
        if !tree_core.component_state(SWA).evict_device_spares_tails {
            return cursor;
        }
        loop {
            let Some(x) = tree_core.device_lru_list(SWA).first_unspared() else {
                tree_core.component_state_mut(SWA).evict_device_spares_tails = false;
                return tree_core
                    .device_lru_list(SWA)
                    .get_lru_no_lock(&tree_core.arena);
            };
            let x_id = tree_core.arena.node(x).id;
            if tree_core.component_state(SWA).evict_device_offered == Some(x_id) {
                // The caller could not free it (a failed backup, a pinned child):
                // pass it this walk and recheck it once the walk ends.
                tree_core.device_lru_list_mut(SWA).spare(x);
                tree_core
                    .component_state_mut(SWA)
                    .evict_device_declined
                    .push(x_id);
                self.recheck_spared_(tree_core, x);
                continue;
            }
            if tree_core.arena.node(x).device_lock_ref(SWA) == 0
                && !self.is_in_branch_tail_(tree_core, x)
            {
                return Some(x);
            }
            tree_core.device_lru_list_mut(SWA).spare(x);
        }
    }
}

impl SwaComponent {
    /// Queue a free of the given SWA host slots; empty tensors are dropped.
    fn release_swa_host_(&self, host_indices: Tensor, cache_actions: &mut CacheActions) {
        if host_indices.numel() > 0 {
            cache_actions.push(Box::new(FreeComponentHostSlot {
                component_type: SWA,
                host_indices: vec![host_indices],
            }));
        }
    }

    /// Write host_indices into node's SWA host_value and refresh tree state.
    fn attach_swa_host_value_<K: ChildKeyType>(
        &self,
        tree_core: &mut UnifiedTreeCore<K>,
        node_id: NodeIdx_,
        host_indices: Tensor,
    ) {
        let node = tree_core.arena.node_mut(node_id);
        let device_on = node.has_device_value(SWA);
        node.set_host_value(SWA, host_indices.copy());
        let host_lru = tree_core.host_lru_list_mut(SWA);
        if !device_on && !host_lru.in_list(Some(node_id)) {
            host_lru.insert_mru(node_id);
        }
        tree_core.update_evictable_leaf_sets_(node_id);
        if let Some(parent) = tree_core.arena.node(node_id).try_parent() {
            tree_core.update_evictable_leaf_sets_(parent);
        }
    }

    /// Fill the prefetched SWA window onto the leaf→anchor path.
    ///
    /// All-or-nothing over the staged window: `loaded_pages` is the cross-rank
    /// MIN, so `loaded_pages < window_pages` drops the whole window (keeps the
    /// tree identical across TP ranks). Otherwise map the buffer to token range
    /// `[loaded_start, total_len)` and walk leaf→anchor, filling SWA
    /// tombstones and releasing slices that already have host_value.
    fn commit_prefetch_<K: ChildKeyType>(
        &self,
        tree_core: &mut UnifiedTreeCore<K>,
        node_id: NodeIdx_,
        transfers: Vec<PoolTransfer>,
        cache_actions: &mut CacheActions,
        insert_result: Option<&InsertResult>,
        pool_storage_result: Option<&PoolTransferResult>,
    ) {
        if transfers.is_empty() {
            return;
        }
        let page_size = tree_core.page_size;
        let transfer = &transfers[0];
        let window_require_pages = transfer
            .host_indices
            .as_ref()
            .map_or(0, |host| host.numel() / page_size);
        let loaded_pages = pool_storage_result.map_or(0, |result| {
            result
                .extra_pool_hit_pages
                .get(&PoolName::Swa)
                .copied()
                .unwrap_or(0)
        });
        let target = insert_result
            .and_then(|result| result.inserted_host_node)
            .map(|id| {
                tree_core
                    .arena
                    .resolve(id)
                    .expect("prefetch insert results must reference live nodes")
            });

        let (Some(target), Some(host_indices)) = (target, transfer.host_indices.as_ref()) else {
            if let Some(host_indices) = &transfer.host_indices {
                self.release_swa_host_(host_indices.shallow_clone(), cache_actions);
            }
            return;
        };
        if window_require_pages == 0 || loaded_pages < window_require_pages {
            self.release_swa_host_(host_indices.shallow_clone(), cache_actions);
            return;
        }
        let insert_result = insert_result.expect("target implies an insert result");

        // The buffer covers token range [loaded_start, total_len).
        let loaded_start = insert_result.total_len - window_require_pages * page_size;

        // Walk leaf -> anchor; pos is the right edge of cur in tokens.
        let mut pos = insert_result.total_len;
        let mut cur = target;
        while cur != node_id && pos > loaded_start {
            let cur_node = tree_core.arena.node(cur);
            let node_start = pos - cur_node.key.atom_len();
            // Intersection of cur's range and the buffer.
            let fill_start = node_start.max(loaded_start);
            let fill_len = pos - fill_start;
            let buf_off = fill_start - loaded_start;
            let slice = host_indices.narrow(0, buf_off as i64, fill_len as i64);
            let parent = cur_node
                .try_parent()
                .expect("prefetch walk reached a root before the anchor");

            if !cur_node.has_host_value(SWA) && fill_len > 0 {
                // Tombstone: split off the in-buffer tail if needed, then fill.
                if fill_start > node_start {
                    let (_, action) = tree_core.split_node_(cur, fill_start - node_start);
                    if let Some(action) = action {
                        cache_actions.push(Box::new(action));
                    }
                }
                self.attach_swa_host_value_(tree_core, cur, slice);
            } else {
                // Already has SWA (or empty overlap): drop this slice.
                self.release_swa_host_(slice, cache_actions);
            }

            pos = node_start;
            cur = parent;
        }

        // Buffer prefix that fell outside the anchor->leaf path.
        if pos > loaded_start {
            self.release_swa_host_(
                host_indices.narrow(0, 0, (pos - loaded_start) as i64),
                cache_actions,
            );
        }
    }
}

impl<K: ChildKeyType> TreeComponent<K> for SwaComponent {
    fn needs_incremental_backup(&self, tree_core: &UnifiedTreeCore<K>, node_id: NodeIdx_) -> bool {
        !self
            .collect_unbacked_swa_nodes_(tree_core, node_id)
            .is_empty()
    }

    fn component_type(&self) -> ComponentType {
        SWA
    }

    fn family(&self) -> Family {
        Family::Window
    }

    fn refresh_lru(
        &self,
        tree_core: &mut UnifiedTreeCore<K>,
        phase: LRURefreshPhase,
        node_id: NodeIdx_,
    ) {
        match phase {
            // Walk-down would refresh every visited ancestor to MRU, but most
            // are outside the active sliding window and must stay evictable.
            // Window-bounded refresh runs at MATCH_END / INSERT_END instead.
            LRURefreshPhase::Walkdown => {}
            LRURefreshPhase::MatchEnd | LRURefreshPhase::InsertEnd => {
                let window = self.sliding_window_size + tree_core.page_size;
                let stamps_joint_lru = tree_core.joint_lru.is_some();
                let mut refreshed = Vec::new();
                let (lru, arena) = tree_core.device_lru_list_mut_with_arena(SWA);
                lru.reset_node_and_window_ancestors_mru(node_id, window, arena, |node| {
                    let included = node.has_device_value(SWA);
                    if included && stamps_joint_lru {
                        refreshed.push(node.idx);
                    }
                    included
                });
                if !refreshed.is_empty() {
                    // The first refreshed (deepest) node is the newest, as in the
                    // refreshed SWA LRU order.
                    let newest_tick = tree_core
                        .arena
                        .get_and_batch_bump_access_counter(refreshed.len() as i64);
                    let joint_lru = tree_core.joint_lru.as_mut().expect("checked above");
                    for (i, idx) in refreshed.into_iter().enumerate() {
                        joint_lru.set_swa_tick(idx, newest_tick - i as i64);
                    }
                }
            }
        }
    }

    fn create_match_validator(
        &self,
        _tree_core: &UnifiedTreeCore<K>,
        match_device_only: bool,
    ) -> Box<dyn FnMut(&UnifiedTreeCore<K>, NodeIdx_) -> bool> {
        let sliding_window_size = self.sliding_window_size;
        // A per-request SWA ring is not stored in tree nodes. Its layout, not
        // the presence of a host tier, determines whether tombstones gate reuse.
        let swa_req_ring = self.swa_req_ring;
        let mut contiguous_len = usize::MAX;
        Box::new(move |tree_core: &UnifiedTreeCore<K>, node_id: NodeIdx_| {
            let node = tree_core.arena.node(node_id);
            // HiCache: a host-only tombstone is a valid match boundary too
            // — load_back will restore SWA from host before use.
            if !node.has_device_value(SWA) && (match_device_only || !node.has_host_value(SWA)) {
                contiguous_len = 0;
                return swa_req_ring && (node.backuped() || !node.evicted());
            }
            contiguous_len = contiguous_len.saturating_add(node.key.atom_len());
            contiguous_len >= sliding_window_size
        })
    }

    fn finalize_match_result_in_tree_core(
        &self,
        tree_core: &UnifiedTreeCore<K>,
        mut result: MatchResult,
        _last_device_node_idx: NodeIdx_,
        best_match_node_idx: NodeIdx_,
        params: &MatchPrefixParams<'_, K>,
        value_chunks: &[Tensor],
        best_value_len: usize,
    ) -> MatchResult {
        let swa_boundary_len = result.device_prefix_len + result.host_hit_length;

        // Branch at the last page-aligned Full-KV position past the SWA boundary.
        let page_aligned_full_hit_len =
            result.full_kv_hit_length / tree_core.page_size * tree_core.page_size;
        result.swa_branching_seqlen =
            (page_aligned_full_hit_len > swa_boundary_len).then_some(page_aligned_full_hit_len);

        // Sum the SWA tokens backing the match, walking up from the best match
        // until one sliding window is covered; host-resident chunks count
        // toward the SWA host hit.
        let mut n_swa = 0;
        let mut swa_host_hit = 0;
        let mut node = tree_core.arena.node(best_match_node_idx);
        while !node.is_root() && n_swa < self.sliding_window_size {
            if node.has_device_value(SWA) {
                n_swa += node.device_value_len(SWA);
            } else if node.has_host_value(SWA) {
                // TODO(hzh): once load_back is constrained to fetch only one
                // sliding window worth of pages, cap swa_host_hit at
                // sliding_window_size so the scheduler budget matches the
                // actual device-pool consumption.
                let host_len = node.host_value_len(SWA);
                swa_host_hit += host_len;
                n_swa += host_len;
            } else {
                break;
            }
            node = tree_core.arena.node(node.parent());
        }
        if swa_host_hit > 0 {
            result.swa_host_hit_length = result.swa_host_hit_length.max(swa_host_hit);
        }
        result
    }

    fn update_component_on_insert_overlap(
        &self,
        tree_core: &mut UnifiedTreeCore<K>,
        node_id: NodeIdx_,
        prefix_len: usize,
        total_prefix_len: usize,
        value_slice: Tensor,
        params: &InsertParams<'_, K>,
        result: &mut InsertResult,
        cache_actions: &mut CacheActions,
    ) -> usize {
        if params.prev_prefix_len >= total_prefix_len + prefix_len {
            return prefix_len;
        }

        let node = tree_core.arena.node_mut(node_id);
        let is_tombstone = !node.has_device_value(SWA);
        if !is_tombstone {
            return prefix_len;
        }

        // Never recover below the request's protected prefix: its incoming ids are the node's own.
        let swa_evicted_seqlen = params.swa_evicted_seqlen.max(params.prev_prefix_len);
        // A locked tombstone is legal (segment locks count every node); the
        // full-value swap below is safe because full lock_ref >= swa
        // lock_ref, so a locked-SWA node always takes the Recover branch.
        assert_eq!(
            swa_evicted_seqlen % tree_core.page_size,
            0,
            "Swa: swa_evicted_seqlen must be page-aligned, swa_evicted_seqlen={swa_evicted_seqlen}"
        );

        if swa_evicted_seqlen <= total_prefix_len {
            // Branch 1: entire value_slice is within SWA window — recover
            result.record_adopted_range(SWA, total_prefix_len, total_prefix_len + prefix_len);
            if node.device_lock_ref(FULL) > 0 || self.preserve_full_ids {
                cache_actions.push(Box::new(RecoverSwaWithLockedFull {
                    node_id: node.id,
                    kept_full: node.device_value(FULL).shallow_clone(),
                    incoming_full: value_slice,
                }));
                return 0;
            }
            result.record_adopted_range(FULL, total_prefix_len, total_prefix_len + prefix_len);
            let old_full = node.take_device_value(FULL);
            node.set_device_value(FULL, value_slice.copy());
            cache_actions.push(Box::new(FreeDeviceKVFullOnly {
                indices: vec![old_full],
                tree_owned: true,
            }));
            cache_actions.push(Box::new(SwaRebuild {
                node_id: node.id,
                source_value: value_slice,
            }));
            0
        } else if swa_evicted_seqlen < total_prefix_len + prefix_len {
            // Branch 2: value_slice[start_idx:] is within SWA window — partial recover
            let start_idx = swa_evicted_seqlen - total_prefix_len;
            result.record_adopted_range(SWA, swa_evicted_seqlen, total_prefix_len + prefix_len);
            let node_ext_id = node.id;
            let preserve_full = node.device_lock_ref(FULL) > 0 || self.preserve_full_ids;
            let full_len = node.device_value_len(FULL);
            let old_full =
                node.device_value(FULL)
                    .narrow(0, start_idx as i64, (full_len - start_idx) as i64);
            let (_, action) = tree_core.split_node_(node_id, start_idx);
            if let Some(action) = action {
                cache_actions.push(Box::new(action));
            }
            let new_full = value_slice.narrow(0, start_idx as i64, (prefix_len - start_idx) as i64);
            if preserve_full {
                cache_actions.push(Box::new(RecoverSwaWithLockedFull {
                    node_id: node_ext_id,
                    kept_full: old_full,
                    incoming_full: new_full,
                }));
                return start_idx;
            }
            result.record_adopted_range(FULL, swa_evicted_seqlen, total_prefix_len + prefix_len);
            let node = tree_core.arena.node_mut(node_id);
            let _ = node.take_device_value(FULL);
            node.set_device_value(FULL, new_full.copy());
            cache_actions.push(Box::new(FreeDeviceKVFullOnly {
                indices: vec![old_full],
                tree_owned: true,
            }));
            cache_actions.push(Box::new(SwaRebuild {
                node_id: node_ext_id,
                source_value: new_full,
            }));
            start_idx
        } else {
            // Branch 3: entire value_slice is outside SWA window — not consumed
            prefix_len
        }
    }

    fn recover_after_unevict(
        &self,
        tree_core: &mut UnifiedTreeCore<K>,
        node_id: NodeIdx_,
        prefix_len: usize,
        total_prefix_len: usize,
        params: &InsertParams<'_, K>,
        result: &mut InsertResult,
        cache_actions: &mut CacheActions,
    ) {
        // _unevict_node_on_insert already wrote the request's fresh KV slice
        // into the base value. We just need to rebuild SWA from that slice for
        // the in-window portion. There is no old SWA slot to free here.
        let node = tree_core.arena.node(node_id);
        if node.has_device_value(SWA) {
            return;
        }
        let swa_evicted_seqlen = params.swa_evicted_seqlen;
        assert_eq!(
            swa_evicted_seqlen % tree_core.page_size,
            0,
            "Swa: swa_evicted_seqlen must be page-aligned, swa_evicted_seqlen={swa_evicted_seqlen}"
        );

        if swa_evicted_seqlen <= total_prefix_len {
            // entire node is within the SWA window
        } else if swa_evicted_seqlen < total_prefix_len + prefix_len {
            let start_idx = swa_evicted_seqlen - total_prefix_len;
            let (_, action) = tree_core.split_node_(node_id, start_idx);
            if let Some(action) = action {
                cache_actions.push(Box::new(action));
            }
        } else {
            return;
        }
        result.record_adopted_range(
            SWA,
            total_prefix_len.max(swa_evicted_seqlen),
            total_prefix_len + prefix_len,
        );
        cache_actions.push(Box::new(SwaRebuild {
            node_id: tree_core.arena.node(node_id).id,
            source_value: tree_core.arena.device_value(node_id, FULL).shallow_clone(),
        }));
    }

    fn commit_insert_component_data(
        &self,
        tree_core: &mut UnifiedTreeCore<K>,
        node_id: NodeIdx_,
        is_new_leaf: bool,
        params: &InsertCommitParams<'_>,
        result: &mut InsertResult,
        cache_actions: &mut CacheActions,
    ) {
        if let Some(branching_seqlen) = params.swa_branching_seqlen {
            result.swa_branch_inserted = params.aligned_key_len >= branching_seqlen;
        }

        if is_new_leaf {
            // The node the new leaf hangs from, before boundary or capping splits.
            let attach = tree_core.arena.node(node_id).parent();
            self.commit_new_leaf_(tree_core, node_id, params, result, cache_actions);
            self.recheck_window_above_(tree_core, attach);
            return;
        }
        // An earlier checkpoint or another request may have built this window.
        if params.swa_prompt_end
            && !tree_core.arena.node(node_id).is_root()
            && tree_core.arena.has_device_value(node_id, SWA)
        {
            self.mark_prompt_end_(tree_core, node_id);
        }
    }

    fn redistribute_on_node_split(
        &self,
        tree_core: &mut UnifiedTreeCore<K>,
        new_parent_id: NodeIdx_,
        child_id: NodeIdx_,
    ) {
        let (new_parent, child) = tree_core.arena.node_pair_mut(new_parent_id, child_id);
        let split_len = new_parent.key.atom_len() as i64;
        Node::split_path_slots(new_parent, child, SWA, split_len);
        if child.has_host_value(SWA) {
            // Device-tombstoned sides park in the host LRU. Host-locked
            // halves stay out of it: in-flight IO holds them, and host
            // acquire removed the node at 0->1.
            let parent_parks =
                !new_parent.has_device_value(SWA) && new_parent.host_lock_ref(SWA) == 0;
            let child_parks = !child.has_device_value(SWA) && child.host_lock_ref(SWA) == 0;
            let host_lru = tree_core.host_lru_list_mut(SWA);
            if parent_parks {
                if host_lru.in_list(Some(child_id)) {
                    host_lru.insert_after(child_id, new_parent_id);
                } else {
                    host_lru.insert_mru(new_parent_id);
                }
            }
            if child_parks && !host_lru.in_list(Some(child_id)) {
                host_lru.insert_mru(child_id);
            }
        }

        // The window-boundary uuids mark the node's older edge, which the
        // split moves to the parent — both tiers migrate with it.
        let (new_parent, child) = tree_core.arena.node_pair_mut(new_parent_id, child_id);
        new_parent.swa_uuid = child.swa_uuid.take();
        new_parent.swa_host_uuid = child.swa_host_uuid.take();
    }

    fn evict_component(
        &self,
        tree_core: &mut UnifiedTreeCore<K>,
        node_id: NodeIdx_,
        device_frees: &mut DeviceFrees,
        host_frees: &mut HashMap<ComponentType, Vec<Tensor>>,
        cache_actions: &mut CacheActions,
        target: EvictLayer,
    ) -> (usize, usize) {
        let ct = SWA;
        let node = tree_core.arena.node(node_id);
        let mut freed = 0;
        let mut host_freed = 0;

        // Device layer
        if target.contains(EvictLayer::Device) && node.has_device_value(SWA) {
            // Pass full indices to free_swa so slots with no SWA pair are
            // skipped. Freeing swa_value directly would double free those
            // entries since they all map to the same sentinel slot.
            device_frees
                .entry(ct)
                .or_default()
                .push(node.device_value(FULL).shallow_clone().into());
            freed = tree_core.component_reclaimable_value_len_(node_id, SWA);
            let node = tree_core.arena.node_mut(node_id);
            let _ = node.take_device_value(SWA);
            let dropped_mark = std::mem::take(&mut node.swa_prompt_end);
            let parent = node.try_parent();
            tree_core.dec_evictable_size(SWA, freed);
            if let (true, Some(parent)) = (dropped_mark, parent) {
                self.recheck_window_above_(tree_core, parent);
            }
        }

        // Host layer
        let node = tree_core.arena.node_mut(node_id);
        if target.contains(EvictLayer::Host) && node.has_host_value(SWA) {
            host_freed = node.host_value_len(SWA);
            host_frees
                .entry(ct)
                .or_default()
                .push(node.take_host_value(SWA));
            let host_lru = tree_core.host_lru_list_mut(SWA);
            if host_lru.in_list(Some(node_id)) {
                host_lru.remove_node(node_id);
            }
        }

        // After device tombstone: if host_value remains, move into host LRU
        let node = tree_core.arena.node(node_id);
        if target == EvictLayer::Device && !node.has_device_value(SWA) && node.has_host_value(SWA) {
            let host_lru = tree_core.host_lru_list_mut(SWA);
            if !host_lru.in_list(Some(node_id)) {
                host_lru.insert_mru(node_id);
            }
        }

        // A node without SWA on either tier ends every match through it.
        let node = tree_core.arena.node(node_id);
        if (freed > 0 || host_freed > 0) && Self::is_swa_dead_(node) {
            if let Some(parent) = node.try_parent() {
                self.recheck_window_above_(tree_core, parent);
            }
            self.recheck_window_below_(tree_core, node_id);
        }

        (freed, host_freed)
    }

    fn eviction_priority(&self, is_leaf: bool) -> i64 {
        if is_leaf { 0 } else { 1 }
    }

    fn evict_device_start(&self, tree_core: &mut UnifiedTreeCore<K>, request_cnt: usize) {
        // The first pass takes its candidates at the spare marker.
        tree_core.set_evict_device_start(SWA, request_cnt);
        tree_core.component_state_mut(SWA).evict_device_cursor = None;
    }

    /// Advance one device-eviction step and return a leaf, if selected.
    ///
    /// An internal tombstone is one complete step so the caller can apply its
    /// pending frees and recheck allocator capacity before the next mutation.
    fn evict_device_next_node(
        &self,
        tree_core: &mut UnifiedTreeCore<K>,
        tracker: &mut HashMap<ComponentType, usize>,
        device_frees: &mut DeviceFrees,
        host_frees: &mut HashMap<ComponentType, Vec<Tensor>>,
        cache_actions: &mut CacheActions,
    ) -> Option<NodeIdx_> {
        let ct = SWA;
        assert!(
            tree_core.component_state(SWA).is_evict_device_ongoing,
            "Swa device eviction not started"
        );
        assert!(
            tree_core
                .component_state(SWA)
                .evict_device_pending_node
                .is_none(),
            "finish the pending internal SWA eviction before advancing"
        );
        let mut cursor = tree_core.component_state(SWA).evict_device_cursor;
        // The cursor is re-validated (reset to the LRU end) if the previous
        // node's eviction removed it; the first pass takes its candidate at the marker.
        if !tree_core.component_state(SWA).evict_device_spares_tails
            && cursor.is_some_and(|c| !tree_core.device_lru_list(SWA).in_list(Some(c)))
        {
            cursor = tree_core
                .device_lru_list(SWA)
                .get_lru_no_lock(&tree_core.arena);
        }
        let next = 'step: {
            if tracker[&ct] >= tree_core.component_state(SWA).evict_device_request_cnt {
                break 'step None;
            }
            cursor = self.skip_branch_tails_(tree_core, cursor);
            let declined = &tree_core.component_state(SWA).evict_device_declined;
            if !declined.is_empty() {
                while let Some(c) = cursor {
                    if !declined.contains(&tree_core.arena.node(c).id) {
                        break;
                    }
                    cursor = tree_core
                        .device_lru_list(SWA)
                        .get_prev_no_lock(c, &tree_core.arena);
                }
            }
            let Some(x) = cursor else {
                break 'step None;
            };
            assert!(
                tree_core.arena.has_device_value(x, SWA),
                "Swa eviction cursor on a valueless node {x}"
            );
            if !tree_core.component_state(SWA).evict_device_spares_tails {
                cursor = tree_core
                    .device_lru_list(SWA)
                    .get_prev_no_lock(x, &tree_core.arena);
            }
            // The SWA LRU filters its own transfer/request locks. A Full load
            // pin can also cover an ancestor outside the loaded SWA window,
            // whose separately restored SWA rows remain independently evictable.
            if !tree_core.component_state(SWA).evict_device_strip_only
                && tree_core.evictable_device_leaves.contains(x)
            {
                let x_id = tree_core.arena.node(x).id;
                let state = tree_core.component_state_mut(SWA);
                if state.evict_device_spares_tails {
                    // The caller frees the leaf; if it cannot, the next step passes it.
                    state.evict_device_offered = Some(x_id);
                }
                break 'step Some(x);
            }
            let node = tree_core.arena.node(x);
            if tree_core.enable_hicache
                && tree_core.is_write_back
                && tree_core.has_swa_host_pool
                && !node.has_host_value(SWA)
                && !node.has_host_value(FULL)
                && node.has_device_value(FULL)
            {
                // Backup may include several unbacked ancestors. Let the
                // controller reserve that whole window outside the core lock.
                let needed = self
                    .collect_unbacked_swa_nodes_(tree_core, x)
                    .iter()
                    .map(|&idx| tree_core.arena.device_value(idx, SWA).numel())
                    .sum();
                if needed > 0 {
                    let node_id = node.id;
                    let state = tree_core.component_state_mut(SWA);
                    state.evict_device_pending_node = Some(node_id);
                    state.evict_device_pending_num_tokens = needed;
                    break 'step None;
                }
            }
            // Internal nodes are tombstoned inline (no IO).
            tree_core.evict_component_and_detach_lru_(
                x,
                ct,
                device_frees,
                host_frees,
                cache_actions,
                EvictLayer::Device,
                Some(tracker),
            );
            tree_core.cascade_evict_(
                x,
                ct,
                tracker,
                device_frees,
                host_frees,
                cache_actions,
                EvictLayer::Device,
            );
            None
        };
        tree_core.component_state_mut(SWA).evict_device_cursor = cursor;
        next
    }

    fn evict_device_end(&self, tree_core: &mut UnifiedTreeCore<K>) {
        tree_core.set_evict_device_end(SWA);
        let state = tree_core.component_state_mut(SWA);
        for node_id in std::mem::take(&mut state.evict_device_pending_recheck) {
            self.recheck_spared_now_(tree_core, node_id);
        }
    }

    fn on_leaf_removed(&self, tree_core: &mut UnifiedTreeCore<K>, parent: NodeIdx_) {
        self.recheck_window_above_(tree_core, parent);
    }

    /// Evict SWA host resources.
    /// Internal nodes: private tombstone (free SWA host only).
    /// Host leaves: atomic eviction via _evict_host_leaf.
    fn drive_host_eviction(
        &self,
        tree_core: &mut UnifiedTreeCore<K>,
        num_tokens: usize,
        tracker: &mut HashMap<ComponentType, usize>,
        device_frees: &mut DeviceFrees,
        host_frees: &mut HashMap<ComponentType, Vec<Tensor>>,
        cache_actions: &mut CacheActions,
    ) {
        let ct = SWA;
        let mut x = tree_core
            .host_lru_list(SWA)
            .get_lru_no_lock(&tree_core.arena);
        loop {
            if tracker[&ct] >= num_tokens {
                break;
            }
            let Some(cur) = x else {
                break;
            };
            if !tree_core.host_lru_list(SWA).in_list(Some(cur)) {
                break;
            }
            let x_next = tree_core
                .host_lru_list(SWA)
                .get_prev_no_lock(cur, &tree_core.arena);
            // The host LRU filters SWA's own locks. A Full load-back pin may
            // cover an ancestor outside the SWA transfer window.
            if tree_core.evictable_host_leaves.contains(cur) {
                tree_core.evict_host_leaf_(cur, tracker, device_frees, host_frees, cache_actions);
            } else {
                assert!(
                    tree_core.arena.has_host_value(cur, SWA),
                    "SWA host LRU member {cur} has no host value"
                );
                tree_core.evict_component_and_detach_lru_(
                    cur,
                    ct,
                    device_frees,
                    host_frees,
                    cache_actions,
                    EvictLayer::Host,
                    Some(tracker),
                );
                tree_core.cascade_evict_(
                    cur,
                    ct,
                    tracker,
                    device_frees,
                    host_frees,
                    cache_actions,
                    EvictLayer::Host,
                );
            }
            x = x_next;
        }
    }

    fn build_hicache_transfers(
        &self,
        tree_core: &UnifiedTreeCore<K>,
        node_id: NodeIdx_,
        phase: CacheTransferPhase,
        _mamba_pool_idx: Option<Tensor>,
        _host_indices: Option<Tensor>,
        _token_ids: Option<&[i64]>,
        _prefetch_tokens: usize,
        staging_tokens: usize,
        _last_hash: Option<&str>,
    ) -> Result<Option<Vec<PoolTransfer>>, TreeCoreRuntimeError> {
        // unified_kv keeps SWA as a device-only ring.
        if !tree_core.has_swa_host_pool && tree_core.enable_hicache {
            return Ok(None);
        }
        Ok(match phase {
            CacheTransferPhase::BackupHost => {
                let unbacked_swa_nodes = self.collect_unbacked_swa_nodes_(tree_core, node_id);
                if unbacked_swa_nodes.is_empty() {
                    return Ok(None);
                }
                // Ancestors first: the host span is contiguous and the commit
                // scatters it back in this order. Device values already hold
                // SWA-pool indices (translated at insert time); host pool
                // indexing wants int64.
                let (device_indices, backup_node_ids): (Vec<Tensor>, Vec<NodeId>) =
                    unbacked_swa_nodes
                        .iter()
                        .rev()
                        .map(|&idx| {
                            let node = tree_core.arena.node(idx);
                            (node.device_value(SWA).to_kind(Kind::Int64), node.id)
                        })
                        .unzip();
                Some(vec![PoolTransfer {
                    name: PoolName::Swa,
                    device_indices: Some(Tensor::cat(&device_indices, 0)),
                    nodes_to_load: Some(backup_node_ids),
                    ..Default::default()
                }])
            }
            CacheTransferPhase::LoadBack => {
                // `node` is best_match_node; the SWA validator guarantees every
                // ancestor within `sliding_window_size` has value or host_value.
                let mut n_swa = 0;
                let mut backed_up: Vec<Tensor> = Vec::new();
                let mut nodes_to_load: Vec<NodeId> = Vec::new();
                let mut cur = tree_core.arena.node(node_id);
                while !cur.is_root() && n_swa < self.sliding_window_size {
                    if let Some(value) = cur.try_device_value(SWA) {
                        // Device exists, skip it.
                        n_swa += value.size()[0] as usize;
                    } else if let Some(host_value) = cur.try_host_value(SWA) {
                        // Host only, collect it.
                        backed_up.push(host_value.shallow_clone());
                        nodes_to_load.push(cur.id);
                        n_swa += host_value.size()[0] as usize;
                    } else {
                        return Err(TreeCoreRuntimeError::SwaLoadBackMissingValue {
                            node_id: cur.id,
                        });
                    }
                    cur = tree_core.arena.node(cur.parent());
                }
                if backed_up.is_empty() {
                    return Ok(None);
                }
                backed_up.reverse();
                nodes_to_load.reverse();
                Some(vec![PoolTransfer {
                    name: PoolName::Swa,
                    host_indices: Some(Tensor::cat(&backed_up, 0)),
                    nodes_to_load: Some(nodes_to_load),
                    ..Default::default()
                }])
            }
            CacheTransferPhase::BackupStorage => {
                let node = tree_core.arena.node(node_id);
                let Some(host_value) = node.try_host_value(SWA) else {
                    return Ok(None);
                };
                let Some(hash_value) = node.hash_value.as_ref().filter(|h| !h.is_empty()) else {
                    return Ok(None);
                };
                let page_size = tree_core.page_size as i64;
                let num_pages = host_value.size()[0] / page_size;
                if num_pages == 0 {
                    return Ok(None);
                }
                let host_len = host_value.size()[0];
                Some(vec![PoolTransfer {
                    name: PoolName::Swa,
                    host_indices: Some(host_value.narrow(
                        0,
                        host_len - num_pages * page_size,
                        num_pages * page_size,
                    )),
                    keys: Some(
                        hash_value[hash_value.len().saturating_sub(num_pages as usize)..].to_vec(),
                    ),
                    hit_policy: PoolHitPolicy::TrailingPages,
                    ..Default::default()
                }])
            }
            CacheTransferPhase::Prefetch => {
                // Staging is allocated once the hit is known; the placeholders
                // carry the planned page count and the trailing hashes fill in
                // at commit.
                let num_pages = staging_tokens / tree_core.page_size;
                if num_pages == 0 {
                    return Ok(None);
                }
                Some(vec![PoolTransfer {
                    name: PoolName::Swa,
                    keys: Some(vec!["__placeholder__".to_string(); num_pages]),
                    hit_policy: PoolHitPolicy::TrailingPages,
                    ..Default::default()
                }])
            }
        })
    }

    fn build_external_linker_offload_transfer(
        &self,
        tree_core: &UnifiedTreeCore<K>,
        node_id: NodeIdx_,
    ) -> Option<PoolTransfer> {
        let node = tree_core.arena.node(node_id);
        let hashes = node
            .hash_value
            .as_ref()
            .filter(|hashes| !hashes.is_empty())?;
        let value = node.try_device_value(SWA)?;
        let num_pages = value.size()[0] as usize / tree_core.page_size;
        if num_pages == 0 {
            return None;
        }
        let num_tokens = num_pages * tree_core.page_size;
        Some(PoolTransfer {
            name: PoolName::Swa,
            device_indices: Some(
                value
                    .narrow(0, value.size()[0] - num_tokens as i64, num_tokens as i64)
                    .to_kind(Kind::Int64),
            ),
            keys: Some(hashes[hashes.len().saturating_sub(num_pages)..].to_vec()),
            hit_policy: PoolHitPolicy::TrailingPages,
            ..Default::default()
        })
    }

    fn commit_hicache_transfer(
        &self,
        tree_core: &mut UnifiedTreeCore<K>,
        node_id: NodeIdx_,
        phase: CacheTransferPhase,
        transfers: Vec<PoolTransfer>,
        cache_actions: &mut CacheActions,
        insert_result: Option<&mut InsertResult>,
        pool_storage_result: Option<&PoolTransferResult>,
    ) {
        match phase {
            CacheTransferPhase::BackupHost => {
                let Some(transfer) = transfers.first() else {
                    return;
                };
                let Some(host_indices) = &transfer.host_indices else {
                    return;
                };
                // A missing or empty `nodes_to_load` means the span is this node's alone.
                let target_ids = transfer
                    .nodes_to_load
                    .as_deref()
                    .filter(|ids| !ids.is_empty());
                let Some(target_ids) = target_ids else {
                    let node = tree_core.arena.node_mut(node_id);
                    if !node.has_host_value(SWA) {
                        node.set_host_value(SWA, host_indices.copy());
                    }
                    return;
                };
                let mut offset = 0i64;
                for &target_id in target_ids {
                    let target_idx = tree_core
                        .arena
                        .resolve(target_id)
                        .expect("backup transfers must reference live nodes");
                    let target = tree_core.arena.node(target_idx);
                    assert!(
                        target.has_device_value(SWA) && !target.has_host_value(SWA),
                        "SWA backup target {} is not device-only",
                        target.id
                    );
                    let size = target.device_value_len(SWA) as i64;
                    tree_core.arena.set_host_value(
                        target_idx,
                        SWA,
                        host_indices.narrow(0, offset, size).copy(),
                    );
                    offset += size;
                }
                assert_eq!(offset, host_indices.size()[0]);
            }
            CacheTransferPhase::LoadBack => {
                let transfer = transfers
                    .first()
                    .expect("SWA LOAD_BACK commit requires a transfer");
                let device_indices = transfer
                    .device_indices
                    .as_ref()
                    .expect("SWA LOAD_BACK commit requires device indices");
                let mut full_chunks: Vec<Tensor> = Vec::new();
                let mut swa_chunks: Vec<Tensor> = Vec::new();
                let mut offset = 0i64;
                for &loaded_id in transfer.nodes_to_load.iter().flatten() {
                    let loaded_idx = tree_core
                        .arena
                        .resolve(loaded_id)
                        .expect("load-back transfers must reference live nodes");
                    let n_tokens = tree_core.arena.host_value_len(loaded_idx, SWA) as i64;
                    let swa_chunk = device_indices.narrow(0, offset, n_tokens).copy();
                    tree_core.set_component_device_value_(
                        loaded_idx,
                        SWA,
                        swa_chunk.shallow_clone(),
                    );
                    let full_value = tree_core
                        .arena
                        .device_value(loaded_idx, FULL)
                        .shallow_clone();
                    assert_eq!(full_value.size()[0], n_tokens);
                    full_chunks.push(full_value);
                    swa_chunks.push(swa_chunk);
                    offset += n_tokens;
                }
                let host_indices = transfer
                    .host_indices
                    .as_ref()
                    .expect("SWA LOAD_BACK commit requires host indices");
                assert_eq!(offset, host_indices.size()[0]);
                // Rebuild the full->swa mapping for the loaded chunks at the orchestration layer.
                if !full_chunks.is_empty() {
                    cache_actions.push(Box::new(RebuildFullToSwaMapping {
                        full_indices: full_chunks,
                        swa_indices: swa_chunks,
                    }));
                }
            }
            CacheTransferPhase::Prefetch => {
                self.commit_prefetch_(
                    tree_core,
                    node_id,
                    transfers,
                    cache_actions,
                    insert_result.as_deref(),
                    pool_storage_result,
                );
            }
            CacheTransferPhase::BackupStorage => {}
        }
    }

    fn acquire_component_lock(
        &self,
        tree_core: &mut UnifiedTreeCore<K>,
        node_id: NodeIdx_,
        mut result: IncLockRefResult,
        lock_host: bool,
    ) -> IncLockRefResult {
        // Lock the contiguous segment covering the trailing window.
        //
        // Every node in [node, boundary] is counted, tombstones included, so
        // the paired release decrements the same contiguous segment with no
        // carried skip state. Coverage is position-based (key length); the
        // boundary node is always uuid-stamped, so a release without a uuid
        // means the segment reached the root. Ledger/LRU transitions track
        // only data-bearing nodes; a value materialized later under lock is
        // credited to protected by set_component_device_value.
        let sliding_window_size = self.sliding_window_size;
        let mut covered = 0;
        let mut swa_uuid = None;

        let mut cur = node_id;
        loop {
            let node = tree_core.arena.node(cur);
            if node.is_root() || covered >= sliding_window_size {
                break;
            }
            let parent = node.parent();
            let key_len = node.key.atom_len();
            let has_value = Self::has_value(node, lock_host);
            let value_len = tree_core.component_reclaimable_value_len_(cur, SWA);
            let newly_locked = Self::lock_ref(node, lock_host) == 0;
            Self::inc_lock_ref(tree_core.arena.node_mut(cur), lock_host);
            if newly_locked && has_value {
                if lock_host {
                    let host_lru = tree_core.host_lru_list_mut(SWA);
                    if host_lru.in_list(Some(cur)) {
                        host_lru.remove_node(cur);
                    }
                } else {
                    tree_core.dec_evictable_size(SWA, value_len);
                    tree_core.inc_protected_size(SWA, value_len);
                }
            }
            covered += key_len;
            if covered >= sliding_window_size {
                swa_uuid = Some(self.get_or_fill_uuid(tree_core, cur, lock_host));
            }
            cur = parent;
        }

        result.set_lock_uuid(SWA.idx() as u8, swa_uuid, lock_host);
        result
    }

    fn release_component_lock(
        &self,
        tree_core: &mut UnifiedTreeCore<K>,
        node_id: NodeIdx_,
        params: &DecLockRefParams,
        lock_host: bool,
    ) {
        if tree_core.arena.node(node_id).is_root() {
            return;
        }
        let swa_uuid_for_lock = params.get_lock_uuid(SWA.idx() as u8, lock_host);

        let mut cur = node_id;
        loop {
            let node = tree_core.arena.node(cur);
            if node.is_root() {
                break;
            }
            let parent = node.parent();
            let lock_ref = Self::lock_ref(node, lock_host);
            // Acquire counted every segment node and splits copy refs, so a
            // zero here means the release does not mirror its acquire.
            assert!(
                lock_ref > 0,
                "SWA segment release hit {}lock_ref=0 on node {cur}",
                if lock_host { "host_" } else { "" }
            );
            let has_value = Self::has_value(node, lock_host);
            let value_len = tree_core.component_reclaimable_value_len_(cur, SWA);
            if lock_ref == 1 && has_value {
                if lock_host {
                    if !node.has_device_value(SWA) {
                        let host_lru = tree_core.host_lru_list_mut(SWA);
                        if !host_lru.in_list(Some(cur)) {
                            host_lru.insert_mru(cur);
                        }
                    }
                } else {
                    tree_core.inc_evictable_size(SWA, value_len);
                    tree_core.dec_protected_size(SWA, value_len);
                }
            }
            Self::dec_lock_ref(tree_core.arena.node_mut(cur), lock_host);
            if lock_ref == 1 {
                // This may have been the last lock holding the node out of
                // the evictable-leaf sets; refresh it here rather than rely
                // on the Full walk running after this one.
                tree_core.update_evictable_leaf_sets_(cur);
                if !lock_host {
                    self.recheck_spared_(tree_core, cur);
                }
            }
            if swa_uuid_for_lock.is_some()
                && Self::swa_uuid(tree_core.arena.node(cur), lock_host) == swa_uuid_for_lock
            {
                break;
            }
            cur = parent;
        }
    }

    /// Early-release the SWA lock along [node, swa_uuid_for_lock]; this
    /// method touches only SWA state. The wrapping `dec_swa_lock_only` also
    /// drops strictly-lower-priority co-located locks (e.g. Mamba) per the
    /// receipt; the Full lock stays so the request's prefix is protected.
    ///
    /// Called when a request's decode position has advanced past the sliding
    /// window. The caller must invoke this at most once per
    /// (node, swa_uuid_for_lock) pair.
    fn release_window_lock(
        &self,
        tree_core: &mut UnifiedTreeCore<K>,
        node_id: NodeIdx_,
        params: &DecLockRefParams,
        device_frees: &mut DeviceFrees,
        host_frees: &mut HashMap<ComponentType, Vec<Tensor>>,
        cache_actions: &mut CacheActions,
    ) {
        if tree_core.arena.node(node_id).is_root() {
            return;
        }
        let swa_uuid_for_lock = params.get_lock_uuid(SWA.idx() as u8, false);
        let ct = SWA;
        let mut cur = node_id;
        loop {
            let node = tree_core.arena.node(cur);
            if node.is_root() {
                break;
            }
            let parent = node.parent();
            assert!(
                node.device_lock_ref(SWA) > 0,
                "SWA window release hit lock_ref=0 on node {cur}"
            );
            let has_value = node.has_device_value(SWA);
            let value_len = tree_core.component_reclaimable_value_len_(cur, SWA);
            let now_unlocked = node.device_lock_ref(SWA) == 1;
            tree_core.arena.node_mut(cur).dec_device_lock_ref(SWA);
            if now_unlocked {
                tree_core.update_evictable_leaf_sets_(cur);
                self.recheck_spared_(tree_core, cur);
            }
            if now_unlocked && has_value {
                tree_core.dec_protected_size(SWA, value_len);
                tree_core.inc_evictable_size(SWA, value_len);
                if tree_core.is_evictable_device_leaf_(tree_core.arena.node(cur)) {
                    tree_core.evict_component_and_detach_lru_(
                        cur,
                        ct,
                        device_frees,
                        host_frees,
                        cache_actions,
                        EvictLayer::Device,
                        /* tracker = */ None,
                    );
                }
            }

            if swa_uuid_for_lock.is_some()
                && tree_core.arena.node(cur).swa_uuid == swa_uuid_for_lock
            {
                break;
            }
            cur = parent;
        }
    }
}

#[cfg(test)]
#[path = "../tests/components/swa.rs"]
mod tests;
