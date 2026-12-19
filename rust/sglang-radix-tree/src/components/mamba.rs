//! Mamba (SSM state) component driver: overrides the methods Mamba customizes
//! and inherits the rest from the `TreeComponent` defaults.
//! Mamba data is per-leaf single-slot state; sizes count slots, not tokens.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

use tch::Tensor;

use crate::cache_action::{DeviceFrees, FreeComponentHostSlot, MambaEvictExcessPathStates};
use crate::components::TreeComponent;
use crate::components::{ComponentType, FULL, Family, MAMBA};
use crate::node::ChildKeyType;
use crate::node::Node;
use crate::node::{NodeArena, NodeId, NodeIdx_, TreeCoreRuntimeError, ValueSlotIdx};
use crate::unified_lru_list::CostPriority;
use crate::unified_tree_core::{
    CacheActions, CacheInitParams, CacheTransferPhase, DecLockRefParams, EvictLayer,
    IncLockRefResult, InsertCommitParams, InsertResult, LRURefreshPhase, MatchPrefixParams,
    MatchResult, PoolHitPolicy, PoolName, PoolTransfer, PoolTransferResult, UnifiedTreeCore,
};

/// Mamba component driver; owns the Mamba device/host value slots.
pub struct MambaComponent {
    /// Joint chunk/tree-page alignment for the mamba branching seqlen.
    mamba_checkpoint_grid: usize,
    /// Per-root-path cap on cached Mamba states; None means unlimited.
    mamba_max_states_per_path: Option<usize>,
    /// Host checkpoints count as a device-prefix match.
    mamba_host_only_checkpoint: bool,
    /// state_cost prefill cost coefficients (d, e); None keeps the LRU walk.
    state_cost: Option<(f64, f64)>,
}

impl MambaComponent {
    /// The component's device value slot.
    pub const DEVICE: ValueSlotIdx = ValueSlotIdx::device(MAMBA);
    /// The component's host value slot.
    pub const HOST: ValueSlotIdx = ValueSlotIdx::host(MAMBA);
}

impl MambaComponent {
    /// Build the driver from the tree's init params.
    pub fn new(params: &CacheInitParams) -> Self {
        let mamba_cache_chunk_size = params
            .mamba_cache_chunk_size
            .expect("the Mamba component requires mamba_cache_chunk_size");
        MambaComponent {
            // A donated checkpoint must land on both the model's chunk grid and
            // a radix-node boundary. `params.page_size` is already widened by DCP.
            mamba_checkpoint_grid: least_common_multiple(mamba_cache_chunk_size, params.page_size),
            mamba_max_states_per_path: params.mamba_max_states_per_path,
            mamba_host_only_checkpoint: params.mamba_host_only_checkpoint,
            state_cost: params.state_cost,
        }
    }

    #[inline]
    fn has_host_only_value_<K: ChildKeyType>(arena: &NodeArena<K>, node_idx: NodeIdx_) -> bool {
        !arena.has_device_value(node_idx, MAMBA) && arena.has_host_value(node_idx, MAMBA)
    }

    #[inline]
    fn has_fallback_checkpoint_<K: ChildKeyType>(
        arena: &NodeArena<K>,
        host: bool,
        node_idx: NodeIdx_,
    ) -> bool {
        if host {
            arena.has_device_value(node_idx, MAMBA) || arena.has_host_value(node_idx, MAMBA)
        } else {
            arena.has_device_value(node_idx, MAMBA)
        }
    }

    /// Prefill cost to rebuild `node_idx` from the nearest shallower fallback
    /// checkpoint, or from token 0 without one.
    fn compute_cost_gain_<K: ChildKeyType>(
        arena: &NodeArena<K>,
        host: bool,
        node_idx: NodeIdx_,
        (d, e): (f64, f64),
    ) -> f64 {
        let mut depth = 0usize;
        let mut gap = None;
        let mut x = node_idx;
        while let Some(parent) = arena.node(x).try_parent() {
            depth += arena.node(x).key.atom_len();
            if gap.is_none()
                && !arena.node(parent).is_root()
                && Self::has_fallback_checkpoint_(arena, host, parent)
            {
                gap = Some(depth);
            }
            x = parent;
        }
        let fallback = gap.map_or(0, |gap| depth - gap);
        let span = (depth - fallback) as f64;
        let quadratic = (depth * depth - fallback * fallback) as f64;
        d * span + e * quadratic / 2e5
    }

    #[inline]
    fn host_cost_<K: ChildKeyType>(&self, tree_core: &UnifiedTreeCore<K>) -> Option<(f64, f64)> {
        let cost = self.state_cost?;
        // Host state_cost needs HiCache and skips window-gated trees
        // (Full+SWA+Mamba), where an ancestor can keep a Mamba slot after an
        // earlier SWA segment is evicted.
        if !tree_core.enable_hicache || tree_core.slot_of_family(Family::Window).is_some() {
            return None;
        }
        Some(cost)
    }

    // ---- Device state_cost (inline Node fields, zero HashMap) ----

    /// Stamp a device state at the device watermark: cached, resumed, or
    /// released by its last request.
    fn device_cost_mark_used_<K: ChildKeyType>(
        &self,
        tree_core: &mut UnifiedTreeCore<K>,
        node_idx: NodeIdx_,
    ) {
        if self.state_cost.is_some() {
            let watermark = tree_core.mamba_cost_watermark;
            tree_core.arena.node_mut(node_idx).cost_stamp = watermark;
        }
    }

    /// Zero the cached device gains a state set on `node_idx` can make too high:
    /// its own, which may predate a shallower state, and those of the nearest
    /// device states below it.
    fn device_cost_forget_gains_<K: ChildKeyType>(
        &self,
        tree_core: &mut UnifiedTreeCore<K>,
        node_idx: NodeIdx_,
    ) {
        if self.state_cost.is_none() {
            return;
        }
        tree_core.arena.node_mut(node_idx).cost_gain = 0.0;
        let mut stack: Vec<NodeIdx_> = tree_core
            .arena
            .node(node_idx)
            .children
            .values()
            .copied()
            .collect();
        while let Some(x) = stack.pop() {
            if tree_core.arena.has_device_value(x, MAMBA) {
                tree_core.arena.node_mut(x).cost_gain = 0.0;
            } else {
                stack.extend(tree_core.arena.node(x).children.values().copied());
            }
        }
    }

    /// A device state's priority from its last known gain.
    fn device_cost_priority_<K: ChildKeyType>(
        &self,
        tree_core: &UnifiedTreeCore<K>,
        node_idx: NodeIdx_,
    ) -> f64 {
        let node = tree_core.arena.node(node_idx);
        let stamp = if node.cost_stamp.is_nan() {
            tree_core.mamba_cost_watermark
        } else {
            node.cost_stamp
        };
        stamp + node.cost_gain
    }

    fn device_cost_refresh_priority_<K: ChildKeyType>(
        &self,
        tree_core: &mut UnifiedTreeCore<K>,
        node_idx: NodeIdx_,
        cost: (f64, f64),
    ) -> f64 {
        let gain =
            Self::compute_cost_gain_(&tree_core.arena, /* host = */ false, node_idx, cost);
        tree_core.arena.node_mut(node_idx).cost_gain = gain;
        self.device_cost_priority_(tree_core, node_idx)
    }

    /// Seed the device walk in O(N) directly from `Node` fields, reusing the
    /// heap's backing vector so one-slot walks neither hash nor reallocate.
    fn device_cost_begin_walk_<K: ChildKeyType>(&self, tree_core: &mut UnifiedTreeCore<K>) {
        let mut entries = std::mem::take(&mut tree_core.mamba_cost_heap).into_vec();
        entries.clear();
        let mut cursor = tree_core
            .device_lru_list(MAMBA)
            .get_lru_no_lock(&tree_core.arena);
        while let Some(x) = cursor {
            let priority = self.device_cost_priority_(tree_core, x);
            entries.push(Reverse((CostPriority(priority), x)));
            cursor = tree_core
                .device_lru_list(MAMBA)
                .get_prev_no_lock(x, &tree_core.arena);
        }
        tree_core.mamba_cost_heap = BinaryHeap::from(entries);
    }

    fn device_cost_is_candidate_<K: ChildKeyType>(
        &self,
        tree_core: &UnifiedTreeCore<K>,
        node_idx: NodeIdx_,
    ) -> bool {
        tree_core.device_lru_list(MAMBA).in_list(Some(node_idx))
            && tree_core.arena.has_device_value(node_idx, MAMBA)
            && tree_core.arena.node(node_idx).device_lock_ref(MAMBA) == 0
    }

    fn device_cost_pop_<K: ChildKeyType>(
        &self,
        tree_core: &mut UnifiedTreeCore<K>,
        cost: (f64, f64),
    ) -> Option<NodeIdx_> {
        while let Some(Reverse((CostPriority(priority), x))) = tree_core.mamba_cost_heap.pop() {
            if !self.device_cost_is_candidate_(tree_core, x) {
                continue;
            }
            let current = self.device_cost_refresh_priority_(tree_core, x, cost);
            if current > priority {
                tree_core
                    .mamba_cost_heap
                    .push(Reverse((CostPriority(current), x)));
                continue;
            }
            tree_core.mamba_cost_watermark = tree_core.mamba_cost_watermark.max(current);
            return Some(x);
        }
        None
    }

    // ---- Host state_cost (persistent lazy min-heap) ----

    /// Stamp a host state at the host watermark. Watermarks are monotonic
    /// non-decreasing, so existing heap entries stay valid lower bounds.
    fn host_cost_mark_used_<K: ChildKeyType>(
        &self,
        tree_core: &mut UnifiedTreeCore<K>,
        node_idx: NodeIdx_,
    ) {
        if self.host_cost_(tree_core).is_none() {
            return;
        }
        let node_id = tree_core.arena.node(node_idx).id;
        let state = tree_core
            .mamba_host_cost
            .get_or_insert_with(Default::default);
        let watermark = state.watermark;
        state.records.entry(node_id).or_default().stamp = watermark;
    }

    /// Stamp a checkpoint entering the host tier and enqueue it in one map
    /// lookup. Seeds the initial gain on fresh admission (or after an
    /// invalidation while locked) so fresh checkpoints enter at their true
    /// priority instead of piling up tied at `watermark + 0`.
    fn host_cost_admit_<K: ChildKeyType>(
        &self,
        tree_core: &mut UnifiedTreeCore<K>,
        node_idx: NodeIdx_,
        clear_gain: bool,
    ) {
        let Some(cost) = self.host_cost_(tree_core) else {
            return;
        };
        let node_id = tree_core.arena.node(node_idx).id;
        let state = tree_core
            .mamba_host_cost
            .get_or_insert_with(Default::default);
        let watermark = state.watermark;
        state.next_gen += 1;
        let heap_gen = state.next_gen;
        let rec = state.records.entry(node_id).or_default();
        rec.stamp = watermark;
        if clear_gain || rec.gain.is_nan() {
            rec.gain =
                Self::compute_cost_gain_(&tree_core.arena, /* host = */ true, node_idx, cost);
        }
        rec.heap_gen = heap_gen;
        let priority = rec.stamp + rec.gain;
        state
            .heap
            .push(Reverse((CostPriority(priority), node_id, heap_gen)));
        self.host_cost_maybe_compact_(tree_core, cost);
    }

    /// Recompute cached host gains that a new checkpoint on `node_idx` can
    /// shrink (its own and those of the nearest host-only checkpoints below it),
    /// pushing updated lower bounds onto the persistent heap.
    fn host_cost_forget_gains_<K: ChildKeyType>(
        &self,
        tree_core: &mut UnifiedTreeCore<K>,
        node_idx: NodeIdx_,
    ) {
        let Some(cost) = self.host_cost_(tree_core) else {
            return;
        };
        let node_id = tree_core.arena.node(node_idx).id;
        if let Some(state) = tree_core.mamba_host_cost.as_mut()
            && let Some(rec) = state.records.get_mut(&node_id)
        {
            rec.gain = f64::NAN;
        }
        let mut stack: Vec<NodeIdx_> = tree_core
            .arena
            .node(node_idx)
            .children
            .values()
            .copied()
            .collect();
        while let Some(x) = stack.pop() {
            if Self::has_fallback_checkpoint_(&tree_core.arena, /* host = */ true, x) {
                if Self::has_host_only_value_(&tree_core.arena, x) {
                    let x_id = tree_core.arena.node(x).id;
                    let in_lru = tree_core.host_lru_list(MAMBA).in_list(Some(x));
                    if in_lru {
                        let gain = Self::compute_cost_gain_(
                            &tree_core.arena,
                            /* host = */ true,
                            x,
                            cost,
                        );
                        let state = tree_core
                            .mamba_host_cost
                            .get_or_insert_with(Default::default);
                        let watermark = state.watermark;
                        state.next_gen += 1;
                        let heap_gen = state.next_gen;
                        let rec = state.records.entry(x_id).or_default();
                        if rec.stamp.is_nan() {
                            rec.stamp = watermark;
                        }
                        rec.gain = gain;
                        rec.heap_gen = heap_gen;
                        let priority = rec.stamp + rec.gain;
                        state
                            .heap
                            .push(Reverse((CostPriority(priority), x_id, heap_gen)));
                    } else if let Some(state) = tree_core.mamba_host_cost.as_mut()
                        && let Some(rec) = state.records.get_mut(&x_id)
                    {
                        rec.gain = f64::NAN;
                    }
                }
            } else {
                stack.extend(tree_core.arena.node(x).children.values().copied());
            }
        }
        self.host_cost_maybe_compact_(tree_core, cost);
    }

    /// Rebuild the persistent host min-heap from the host LRU list in O(N),
    /// reusing the heap's backing vector.
    fn host_cost_rebuild_heap_<K: ChildKeyType>(
        &self,
        tree_core: &mut UnifiedTreeCore<K>,
        cost: (f64, f64),
    ) {
        let mut entries = std::mem::take(
            &mut tree_core
                .mamba_host_cost
                .get_or_insert_with(Default::default)
                .heap,
        )
        .into_vec();
        entries.clear();
        let mut cursor = tree_core
            .host_lru_list(MAMBA)
            .get_lru_no_lock(&tree_core.arena);
        while let Some(x) = cursor {
            let next = tree_core
                .host_lru_list(MAMBA)
                .get_prev_no_lock(x, &tree_core.arena);
            let node_id = tree_core.arena.node(x).id;
            let state = tree_core.mamba_host_cost.as_mut().unwrap();
            let watermark = state.watermark;
            state.next_gen += 1;
            let heap_gen = state.next_gen;
            let rec = state.records.entry(node_id).or_default();
            if rec.stamp.is_nan() {
                rec.stamp = watermark;
            }
            if rec.gain.is_nan() {
                rec.gain =
                    Self::compute_cost_gain_(&tree_core.arena, /* host = */ true, x, cost);
            }
            rec.heap_gen = heap_gen;
            let priority = rec.stamp + rec.gain;
            entries.push(Reverse((CostPriority(priority), node_id, heap_gen)));
            cursor = next;
        }
        tree_core.mamba_host_cost.as_mut().unwrap().heap = BinaryHeap::from(entries);
    }

    /// Compact the persistent host heap once stale entries exceed live LRU members.
    fn host_cost_maybe_compact_<K: ChildKeyType>(
        &self,
        tree_core: &mut UnifiedTreeCore<K>,
        cost: (f64, f64),
    ) {
        let Some(heap_len) = tree_core.mamba_host_cost.as_ref().map(|s| s.heap.len()) else {
            return;
        };
        let lru_len = tree_core.host_lru_list(MAMBA).len();
        if lru_len == 0 {
            tree_core.mamba_host_cost.as_mut().unwrap().heap.clear();
        } else if heap_len > 2 * lru_len + 64 {
            self.host_cost_rebuild_heap_(tree_core, cost);
        }
    }

    fn host_cost_is_candidate_<K: ChildKeyType>(
        &self,
        tree_core: &UnifiedTreeCore<K>,
        node_idx: NodeIdx_,
    ) -> bool {
        tree_core.host_lru_list(MAMBA).in_list(Some(node_idx))
            && Self::has_host_only_value_(&tree_core.arena, node_idx)
            && tree_core.arena.node(node_idx).host_lock_ref(MAMBA) == 0
    }

    fn host_cost_pop_<K: ChildKeyType>(
        &self,
        tree_core: &mut UnifiedTreeCore<K>,
        cost: (f64, f64),
    ) -> Option<NodeIdx_> {
        loop {
            let Reverse((CostPriority(priority), node_id, heap_gen)) =
                tree_core.mamba_host_cost.as_mut()?.heap.pop()?;
            let Ok(x) = tree_core.arena.resolve(node_id) else {
                tree_core
                    .mamba_host_cost
                    .as_mut()
                    .unwrap()
                    .records
                    .remove(&node_id);
                continue;
            };
            if !self.host_cost_is_candidate_(tree_core, x) {
                continue;
            }
            let state = tree_core.mamba_host_cost.as_mut().unwrap();
            let Some(rec) = state.records.get_mut(&node_id) else {
                continue;
            };
            if rec.heap_gen != heap_gen {
                continue;
            }
            let gain = Self::compute_cost_gain_(&tree_core.arena, /* host = */ true, x, cost);
            if rec.stamp.is_nan() {
                rec.stamp = state.watermark;
            }
            rec.gain = gain;
            let current = rec.stamp + rec.gain;
            if current > priority {
                state
                    .heap
                    .push(Reverse((CostPriority(current), node_id, heap_gen)));
                continue;
            }
            state.watermark = state.watermark.max(current);
            return Some(x);
        }
    }

    /// One device-eviction step in priority order, with the LRU walk's contract.
    fn cost_next_node_<K: ChildKeyType>(
        &self,
        tree_core: &mut UnifiedTreeCore<K>,
        cost: (f64, f64),
        tracker: &mut HashMap<ComponentType, usize>,
        device_frees: &mut DeviceFrees,
        host_frees: &mut HashMap<ComponentType, Vec<Tensor>>,
        cache_actions: &mut CacheActions,
    ) -> Option<NodeIdx_> {
        if tracker[&MAMBA] >= tree_core.component_state(MAMBA).evict_device_request_cnt {
            return None;
        }
        // A resumed backup that found its victim changed re-selects it here.
        let reselect = tree_core
            .component_state_mut(MAMBA)
            .evict_device_cursor
            .take()
            .filter(|&x| self.device_cost_is_candidate_(tree_core, x));
        let x = match reselect {
            Some(x) => x,
            None => self.device_cost_pop_(tree_core, cost)?,
        };
        if tree_core.evictable_device_leaves.contains(x) {
            return Some(x);
        }
        self.evict_internal_state_(
            tree_core,
            x,
            tracker,
            device_frees,
            host_frees,
            cache_actions,
        );
        None
    }

    /// Tombstone one internal state, or queue its host backup first.
    fn evict_internal_state_<K: ChildKeyType>(
        &self,
        tree_core: &mut UnifiedTreeCore<K>,
        x: NodeIdx_,
        tracker: &mut HashMap<ComponentType, usize>,
        device_frees: &mut DeviceFrees,
        host_frees: &mut HashMap<ComponentType, Vec<Tensor>>,
        cache_actions: &mut CacheActions,
    ) {
        let node = tree_core.arena.node(x);
        if tree_core.enable_hicache
            && tree_core.is_write_back
            && !node.has_host_value(MAMBA)
            && node.has_device_value(FULL)
        {
            // Keep the state live until the controller finishes D->H I/O
            // (backuped covers Full KV only).
            // Native code never calls Python while holding the tree lock.
            let node_id = node.id;
            tree_core
                .component_state_mut(MAMBA)
                .evict_device_pending_node = Some(node_id);
            return;
        }
        // Other policies and already-backed states need no I/O.
        tree_core.evict_component_and_detach_lru_(
            x,
            MAMBA,
            device_frees,
            host_frees,
            cache_actions,
            EvictLayer::Device,
            Some(tracker),
        );
        tree_core.cascade_evict_(
            x,
            MAMBA,
            tracker,
            device_frees,
            host_frees,
            cache_actions,
            EvictLayer::Device,
        );
    }
}

fn least_common_multiple(lhs: usize, rhs: usize) -> usize {
    let mut a = lhs;
    let mut b = rhs;
    while b != 0 {
        (a, b) = (b, a % b);
    }
    lhs / a * rhs
}

impl MambaComponent {
    // Tier-selected mamba slot read for the lock paths; `host` picks the host slot.
    fn has_value<K: ChildKeyType>(node: &Node<K>, host: bool) -> bool {
        if host {
            node.has_host_value(MAMBA)
        } else {
            node.has_device_value(MAMBA)
        }
    }

    /// Defer the path-cap eviction so it runs after the insert's BackupKV.
    fn emit_excess_path_states_eviction_(
        &self,
        tail_node_id: NodeId,
        cache_actions: &mut CacheActions,
    ) {
        if self.mamba_max_states_per_path.is_none() {
            return;
        }
        cache_actions.push(Box::new(MambaEvictExcessPathStates { tail_node_id }));
    }

    /// Store a hicache host index and leave the node without a GPU mamba slot.
    fn commit_host_only_checkpoint<K: ChildKeyType>(
        &self,
        tree_core: &mut UnifiedTreeCore<K>,
        node_id: NodeIdx_,
        host_value: &Tensor,
        result: &mut InsertResult,
        cache_actions: &mut CacheActions,
    ) {
        if tree_core.arena.has_device_value(node_id, MAMBA) {
            tree_core.device_lru_list_mut(MAMBA).reset_node_mru(node_id);
            let tick = tree_core.arena.get_and_bump_access_counter();
            tree_core.arena.node_mut(node_id).last_access_counter = tick;
            self.device_cost_mark_used_(tree_core, node_id);
            result.mamba_exist = true;
            return;
        }
        if tree_core.arena.has_host_value(node_id, MAMBA) {
            if tree_core.host_lru_list(MAMBA).in_list(Some(node_id)) {
                tree_core.host_lru_list_mut(MAMBA).reset_node_mru(node_id);
            }
            let tick = tree_core.arena.get_and_bump_access_counter();
            tree_core.arena.node_mut(node_id).last_access_counter = tick;
            self.host_cost_mark_used_(tree_core, node_id);
            result.mamba_exist = true;
            return;
        }
        tree_core
            .arena
            .set_host_value(node_id, MAMBA, host_value.shallow_clone());
        self.host_cost_forget_gains_(tree_core, node_id);
        if !tree_core.host_lru_list(MAMBA).in_list(Some(node_id)) {
            tree_core.host_lru_list_mut(MAMBA).insert_mru(node_id);
        }
        self.host_cost_admit_(tree_core, node_id, /* clear_gain = */ true);
        let tick = tree_core.arena.get_and_bump_access_counter();
        tree_core.arena.node_mut(node_id).last_access_counter = tick;
        result.mamba_exist = false;
        self.emit_excess_path_states_eviction_(tree_core.arena.node(node_id).id, cache_actions);
    }

    /// Evict one host Mamba victim: atomic host-leaf delete or private tombstone.
    fn evict_host_node_<K: ChildKeyType>(
        &self,
        tree_core: &mut UnifiedTreeCore<K>,
        cur: NodeIdx_,
        tracker: &mut HashMap<ComponentType, usize>,
        device_frees: &mut HashMap<ComponentType, Vec<Tensor>>,
        host_frees: &mut HashMap<ComponentType, Vec<Tensor>>,
        cache_actions: &mut CacheActions,
    ) {
        // The host LRU filters Mamba's own locks. A Full load-back pin may
        // cover an ancestor whose Mamba state is not being transferred.
        if tree_core.evictable_host_leaves.contains(cur) {
            // Host leaf: atomic eviction (all components host + delete)
            tree_core.evict_host_leaf_(cur, tracker, device_frees, host_frees, cache_actions);
            return;
        }
        // Internal: tombstone Mamba + cascade
        assert!(
            tree_core.arena.has_host_value(cur, MAMBA),
            "Mamba host LRU member {cur} has no host value"
        );
        tree_core.evict_component_and_detach_lru_(
            cur,
            MAMBA,
            device_frees,
            host_frees,
            cache_actions,
            EvictLayer::Host,
            Some(tracker),
        );
        tree_core.cascade_evict_(
            cur,
            MAMBA,
            tracker,
            device_frees,
            host_frees,
            cache_actions,
            EvictLayer::Host,
        );
    }
}

impl<K: ChildKeyType> TreeComponent<K> for MambaComponent {
    fn host_only_checkpoint_counts_as_device(&self) -> bool {
        self.mamba_host_only_checkpoint
    }

    fn component_type(&self) -> ComponentType {
        MAMBA
    }

    fn family(&self) -> Family {
        Family::State
    }

    fn needs_incremental_backup(&self, tree_core: &UnifiedTreeCore<K>, node_id: NodeIdx_) -> bool {
        let node = tree_core.arena.node(node_id);
        node.has_device_value(MAMBA) && !node.has_host_value(MAMBA)
    }

    /// A match consumes only the best-match node's mamba state, so MATCH_END
    /// touches just that node; new-leaf states enter the LRU at insert commit,
    /// so WALKDOWN and INSERT_END are no-ops.
    fn refresh_lru(
        &self,
        tree_core: &mut UnifiedTreeCore<K>,
        phase: LRURefreshPhase,
        node_id: NodeIdx_,
    ) {
        match phase {
            LRURefreshPhase::Walkdown => {}
            LRURefreshPhase::MatchEnd => {
                if tree_core.arena.has_device_value(node_id, MAMBA) {
                    tree_core.device_lru_list_mut(MAMBA).reset_node_mru(node_id);
                    self.device_cost_mark_used_(tree_core, node_id);
                } else if tree_core.arena.has_host_value(node_id, MAMBA) {
                    if tree_core.host_lru_list(MAMBA).in_list(Some(node_id)) {
                        tree_core.host_lru_list_mut(MAMBA).reset_node_mru(node_id);
                    }
                    self.host_cost_mark_used_(tree_core, node_id);
                }
            }
            LRURefreshPhase::InsertEnd => {}
        }
    }

    /// A per-match predicate accepting nodes that hold mamba data.
    fn create_match_validator(
        &self,
        _tree_core: &UnifiedTreeCore<K>,
        match_device_only: bool,
    ) -> Box<dyn FnMut(&UnifiedTreeCore<K>, NodeIdx_) -> bool> {
        // HiCache: evicted + backuped (host_value present) is also a valid match.
        // Host-only mode never puts the checkpoint on a GPU slot, so that host
        // value must also keep the Full KV device prefix reachable.
        let host_counts_as_device = self.mamba_host_only_checkpoint;
        Box::new(move |tree_core: &UnifiedTreeCore<K>, node_id: NodeIdx_| {
            let node = tree_core.arena.node(node_id);
            node.has_device_value(MAMBA)
                || ((host_counts_as_device || !match_device_only) && node.has_host_value(MAMBA))
        })
    }

    /// The mamba branching seqlen and the host-only hit bump.
    fn finalize_match_result_in_tree_core(
        &self,
        tree_core: &UnifiedTreeCore<K>,
        mut result: MatchResult,
        _last_device_node_idx: NodeIdx_,
        best_match_node_idx: NodeIdx_,
        _params: &MatchPrefixParams<'_, K>,
        _value_chunks: &[Tensor],
        _best_value_len: usize,
    ) -> MatchResult {
        let mamba_boundary_len = result.device_prefix_len + result.host_hit_length;

        // Full KV may extend beyond the latest reusable Mamba state. The branching
        // point is the last checkpoint-grid-aligned position within the Full-KV hit
        // that lies beyond the current Mamba boundary.
        let aligned_seqlen =
            result.full_kv_hit_length / self.mamba_checkpoint_grid * self.mamba_checkpoint_grid;
        result.mamba_branching_seqlen =
            (aligned_seqlen > mamba_boundary_len).then_some(aligned_seqlen);

        // HiCache: if mamba was evicted from device but has host backup,
        // ensure mamba_host_hit_length >= 1 so load_back is triggered.
        let last_node = tree_core.arena.node(best_match_node_idx);
        if !last_node.has_device_value(MAMBA) && last_node.has_host_value(MAMBA) {
            result.mamba_host_hit_length = result.mamba_host_hit_length.max(1);
        }
        result
    }

    /// Attach the donated mamba slot to the insert target leaf.
    fn commit_insert_component_data(
        &self,
        tree_core: &mut UnifiedTreeCore<K>,
        node_id: NodeIdx_,
        is_new_leaf: bool,
        params: &InsertCommitParams<'_>,
        result: &mut InsertResult,
        cache_actions: &mut CacheActions,
    ) {
        assert!(
            params.mamba_value.is_none() || params.mamba_host_value.is_none(),
            "mamba insert sets both a device slot and a host checkpoint"
        );
        if params.mamba_value.is_none() && params.mamba_host_value.is_none() {
            if params.allow_missing_mamba {
                result.mamba_exist = true;
                return;
            }
        } else if params.mamba_value.is_none()
            && let Some(host_value) = params.mamba_host_value
        {
            self.commit_host_only_checkpoint(tree_core, node_id, host_value, result, cache_actions);
            return;
        }
        let mamba_value = params
            .mamba_value
            .expect("mamba insert requires a donated mamba_value");

        if is_new_leaf {
            tree_core
                .arena
                .set_device_value(node_id, MAMBA, mamba_value.shallow_clone());
            tree_core.device_lru_list_mut(MAMBA).insert_mru(node_id);
            let tokens = tree_core.component_reclaimable_value_len_(node_id, MAMBA);
            tree_core.inc_evictable_size(MAMBA, tokens);
            self.device_cost_mark_used_(tree_core, node_id);
            self.emit_excess_path_states_eviction_(tree_core.arena.node(node_id).id, cache_actions);
            return;
        }
        if !tree_core.arena.has_device_value(node_id, MAMBA) {
            let had_host_value = tree_core.arena.has_host_value(node_id, MAMBA);
            tree_core.set_component_device_value_(node_id, MAMBA, mamba_value.shallow_clone());
            let tick = tree_core.arena.get_and_bump_access_counter();
            tree_core.arena.node_mut(node_id).last_access_counter = tick;
            self.device_cost_mark_used_(tree_core, node_id);
            self.device_cost_forget_gains_(tree_core, node_id);
            if !had_host_value {
                self.host_cost_forget_gains_(tree_core, node_id);
            }
            self.emit_excess_path_states_eviction_(tree_core.arena.node(node_id).id, cache_actions);
            return;
        }
        tree_core.device_lru_list_mut(MAMBA).reset_node_mru(node_id);
        let tick = tree_core.arena.get_and_bump_access_counter();
        tree_core.arena.node_mut(node_id).last_access_counter = tick;
        self.device_cost_mark_used_(tree_core, node_id);
        result.mamba_exist = true;
    }

    /// Mamba data stays on the original leaf; the new prefix node gets none.
    /// Evict shallow Mamba device checkpoints beyond the per-path cap on the
    /// tail's root path; Full KV, host backups, the tail, forks (or the nearest
    /// state ancestor above a stateless fork), locked nodes, and device leaves
    /// are preserved (a best-effort soft cap). With `mamba_path_cap_counts_host`,
    /// host copies count toward the cap too and a capped state loses its host
    /// copy unless that copy is locked or in flight.
    fn evict_excess_path_states(
        &self,
        tree_core: &mut UnifiedTreeCore<K>,
        tail_node_id: NodeIdx_,
        device_frees: &mut DeviceFrees,
        host_frees: &mut HashMap<ComponentType, Vec<Tensor>>,
        cache_actions: &mut CacheActions,
    ) {
        let Some(cap) = self.mamba_max_states_per_path else {
            return;
        };
        let count_host = tree_core.mamba_path_cap_counts_host;
        // (node, protects_fork): holders on the root path, tail-first.
        let mut holders: Vec<(NodeIdx_, bool)> = Vec::new();
        let mut seen_fork_below = false;
        let mut cursor = Some(tail_node_id);
        while let Some(node_id) = cursor {
            let node = tree_core.arena.node(node_id);
            if node.is_root() {
                break;
            }
            let host_holder =
                (self.mamba_host_only_checkpoint || count_host) && node.has_host_value(MAMBA);
            if node.has_device_value(MAMBA) || host_holder {
                holders.push((node_id, seen_fork_below));
                seen_fork_below = false;
            } else if node.children.len() > 1 {
                seen_fork_below = true;
            }
            cursor = node.parent;
        }
        let mut excess = holders.len().saturating_sub(cap);
        if excess == 0 {
            return;
        }
        // Cache-level apply: the counts are not reported, only the frees.
        let mut tracker: HashMap<ComponentType, usize> = HashMap::new();
        for &(node_id, protects_fork) in holders.iter().rev() {
            if excess == 0 || node_id == tail_node_id {
                break;
            }
            let node = tree_core.arena.node(node_id);
            let has_device = node.has_device_value(MAMBA);
            if node.device_lock_ref(MAMBA) > 0 || node.children.len() != 1 || protects_fork {
                continue;
            }
            // With count_host, a host copy in flight (backup or load-back) also stays.
            let host_freeable = node.host_lock_ref(MAMBA) == 0
                && !(count_host
                    && (node.write_through_pending_id.is_some() || node.is_load_back_pending()));
            if !has_device && !host_freeable {
                continue;
            }
            if tree_core.evictable_device_leaves.contains(node_id) {
                continue;
            }
            let free_host =
                node.has_host_value(MAMBA) && host_freeable && (count_host || !has_device);
            for (evict, layer) in [
                (has_device, EvictLayer::Device),
                (free_host, EvictLayer::Host),
            ] {
                if !evict {
                    continue;
                }
                tree_core.evict_component_and_detach_lru_(
                    node_id,
                    MAMBA,
                    device_frees,
                    host_frees,
                    cache_actions,
                    layer,
                    Some(&mut tracker),
                );
                tree_core.cascade_evict_(
                    node_id,
                    MAMBA,
                    &mut tracker,
                    device_frees,
                    host_frees,
                    cache_actions,
                    layer,
                );
            }
            excess -= 1;
        }
    }

    /// Free the node's mamba slot on the targeted layer(s).
    fn evict_component(
        &self,
        tree_core: &mut UnifiedTreeCore<K>,
        node_id: NodeIdx_,
        device_frees: &mut DeviceFrees,
        host_frees: &mut HashMap<ComponentType, Vec<Tensor>>,
        cache_actions: &mut CacheActions,
        target: EvictLayer,
    ) -> (usize, usize) {
        let ct = MAMBA;
        let node = tree_core.arena.node(node_id);
        let mut freed = 0;
        let mut host_freed = 0;

        // Device layer
        if target.contains(EvictLayer::Device) && node.has_device_value(MAMBA) {
            freed = tree_core.component_reclaimable_value_len_(node_id, MAMBA);
            device_frees.entry(ct).or_default().push(
                tree_core
                    .arena
                    .node_mut(node_id)
                    .take_device_value(MAMBA)
                    .into(),
            );
            tree_core.dec_evictable_size(MAMBA, freed);
        }

        // Host layer
        let node = tree_core.arena.node_mut(node_id);
        if target.contains(EvictLayer::Host) && node.has_host_value(MAMBA) {
            host_freed = node.host_value_len(MAMBA);
            host_frees
                .entry(ct)
                .or_default()
                .push(node.take_host_value(MAMBA));
            let host_lru = tree_core.host_lru_list_mut(MAMBA);
            if host_lru.in_list(Some(node_id)) {
                host_lru.remove_node(node_id);
            }
        }

        // After device tombstone: if only host_value remains, insert into host LRU
        let node = tree_core.arena.node(node_id);
        if target == EvictLayer::Device
            && !node.has_device_value(MAMBA)
            && node.has_host_value(MAMBA)
        {
            let host_lru = tree_core.host_lru_list_mut(MAMBA);
            if !host_lru.in_list(Some(node_id)) {
                host_lru.insert_mru(node_id);
            }
            self.host_cost_admit_(tree_core, node_id, /* clear_gain = */ true);
        }

        (freed, host_freed)
    }

    /// Begin the device-eviction walk from this component's LRU cursor.
    fn evict_device_start(&self, tree_core: &mut UnifiedTreeCore<K>, request_cnt: usize) {
        tree_core.set_evict_device_start(MAMBA, request_cnt);
        if self.state_cost.is_some() {
            self.device_cost_begin_walk_(tree_core);
            tree_core.component_state_mut(MAMBA).evict_device_cursor = None;
            return;
        }
        let cursor = tree_core
            .device_lru_list(MAMBA)
            .get_lru_no_lock(&tree_core.arena);
        tree_core.component_state_mut(MAMBA).evict_device_cursor = cursor;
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
        let ct = MAMBA;
        assert!(
            tree_core.component_state(MAMBA).is_evict_device_ongoing,
            "Mamba device eviction not started"
        );
        assert!(
            tree_core
                .component_state(MAMBA)
                .evict_device_pending_node
                .is_none(),
            "finish the pending internal Mamba eviction before advancing"
        );
        if let Some(cost) = self.state_cost {
            return self.cost_next_node_(
                tree_core,
                cost,
                tracker,
                device_frees,
                host_frees,
                cache_actions,
            );
        }
        let mut cursor = tree_core.component_state(MAMBA).evict_device_cursor;
        // The cursor is re-validated (reset to LRU head) if the previous
        // node's eviction removed it.
        if cursor.is_some_and(|c| !tree_core.device_lru_list(MAMBA).in_list(Some(c))) {
            cursor = tree_core
                .device_lru_list(MAMBA)
                .get_lru_no_lock(&tree_core.arena);
        }
        let next = 'step: {
            if tracker[&ct] >= tree_core.component_state(MAMBA).evict_device_request_cnt {
                break 'step None;
            }
            let Some(x) = cursor else {
                break 'step None;
            };
            if !tree_core.device_lru_list(MAMBA).in_list(Some(x)) {
                break 'step None;
            }
            assert!(
                tree_core.arena.has_device_value(x, MAMBA),
                "Mamba eviction cursor on a valueless node {x}"
            );
            cursor = tree_core
                .device_lru_list(MAMBA)
                .get_prev_no_lock(x, &tree_core.arena);
            // The Mamba LRU filters its own transfer/request locks. Full load
            // pins and expanded SWA backups can cover unrelated Mamba state
            // restored by a later request, which remains independently evictable.
            if tree_core.evictable_device_leaves.contains(x) {
                break 'step Some(x);
            }
            self.evict_internal_state_(
                tree_core,
                x,
                tracker,
                device_frees,
                host_frees,
                cache_actions,
            );
            None
        };
        tree_core.component_state_mut(MAMBA).evict_device_cursor = cursor;
        next
    }

    /// Clear the device-eviction walk cursor state.
    fn evict_device_end(&self, tree_core: &mut UnifiedTreeCore<K>) {
        if self.state_cost.is_some() {
            tree_core.mamba_cost_heap.clear();
        }
        tree_core.set_evict_device_end(MAMBA);
    }

    /// Single-node mamba lock; host locks also detach from the host LRU.
    fn acquire_component_lock(
        &self,
        tree_core: &mut UnifiedTreeCore<K>,
        node_id: NodeIdx_,
        result: IncLockRefResult,
        lock_host: bool,
    ) -> IncLockRefResult {
        let node = tree_core.arena.node(node_id);
        if node.is_root() {
            return result;
        }
        // Tombstones are counted too; ledger/LRU track only data-bearing
        // nodes (a value materialized under lock is credited to protected
        // at the materialization site).
        let has_value = Self::has_value(node, lock_host);
        if lock_host {
            if node.host_lock_ref(MAMBA) == 0 && has_value {
                let host_lru = tree_core.host_lru_list_mut(MAMBA);
                if host_lru.in_list(Some(node_id)) {
                    host_lru.remove_node(node_id);
                }
            }
            tree_core.arena.inc_host_lock_ref(node_id, MAMBA);
        } else {
            let value_len = tree_core.component_reclaimable_value_len_(node_id, MAMBA);
            if node.device_lock_ref(MAMBA) == 0 {
                tree_core.dec_evictable_size(MAMBA, value_len);
                tree_core.inc_protected_size(MAMBA, value_len);
            }
            tree_core.arena.inc_device_lock_ref(node_id, MAMBA);
        }
        result
    }

    /// Single-node mamba unlock; host unlocks reinsert into the host LRU.
    fn release_component_lock(
        &self,
        tree_core: &mut UnifiedTreeCore<K>,
        node_id: NodeIdx_,
        _params: &DecLockRefParams,
        lock_host: bool,
    ) {
        if tree_core.arena.node(node_id).is_root() {
            return;
        }
        if lock_host {
            let (unlocked, host_only) = {
                let node = tree_core.arena.node_mut(node_id);
                assert!(
                    node.host_lock_ref(MAMBA) > 0,
                    "Mamba release hit host_lock_ref=0 on node {node_id}"
                );
                node.dec_host_lock_ref(MAMBA);
                let unlocked = node.host_lock_ref(MAMBA) == 0;
                let host_only = !node.has_device_value(MAMBA) && node.has_host_value(MAMBA);
                (unlocked, host_only)
            };
            if unlocked {
                if host_only {
                    let host_lru = tree_core.host_lru_list_mut(MAMBA);
                    if !host_lru.in_list(Some(node_id)) {
                        host_lru.insert_mru(node_id);
                    }
                    self.host_cost_admit_(tree_core, node_id, /* clear_gain = */ false);
                }
                tree_core.update_evictable_leaf_sets_(node_id);
            }
            return;
        }
        let node = tree_core.arena.node(node_id);
        let device_lock_ref = node.device_lock_ref(MAMBA);
        assert!(
            device_lock_ref > 0,
            "Mamba release hit lock_ref=0 on node {node_id}"
        );
        if device_lock_ref == 1 {
            let value_len = tree_core.component_reclaimable_value_len_(node_id, MAMBA);
            tree_core.inc_evictable_size(MAMBA, value_len);
            tree_core.dec_protected_size(MAMBA, value_len);
        }
        tree_core.arena.dec_device_lock_ref(node_id, MAMBA);
        if device_lock_ref == 1 {
            if tree_core.arena.has_device_value(node_id, MAMBA) {
                self.device_cost_mark_used_(tree_core, node_id);
            }
            tree_core.update_evictable_leaf_sets_(node_id);
        }
    }

    /// Build the mamba transfer descriptors for the given phase.
    fn build_hicache_transfers(
        &self,
        tree_core: &UnifiedTreeCore<K>,
        node_id: NodeIdx_,
        phase: CacheTransferPhase,
        mamba_pool_idx: Option<Tensor>,
        host_indices: Option<Tensor>,
        _token_ids: Option<&[i64]>,
        _prefetch_tokens: usize,
        staging_tokens: usize,
        _last_hash: Option<&str>,
    ) -> Result<Option<Vec<PoolTransfer>>, TreeCoreRuntimeError> {
        Ok(match phase {
            CacheTransferPhase::BackupHost => {
                let node = tree_core.arena.node(node_id);
                if node.has_host_value(MAMBA) {
                    return Ok(None);
                }
                node.try_device_value(MAMBA).map(|value| {
                    vec![PoolTransfer {
                        name: PoolName::Mamba,
                        device_indices: Some(value.shallow_clone()),
                        ..Default::default()
                    }]
                })
            }
            CacheTransferPhase::LoadBack => {
                let node = tree_core.arena.node(node_id);
                if node.has_device_value(MAMBA) {
                    return Ok(None);
                }
                let mut transfers = Vec::new();
                // restore single node if host_value exists. A host-only
                // checkpoint keeps no GPU slot on the node, so the request copy
                // below is the only H->D.
                if !self.mamba_host_only_checkpoint
                    && let Some(host_value) = node.try_host_value(MAMBA)
                {
                    transfers.push(PoolTransfer {
                        name: PoolName::Mamba,
                        host_indices: Some(host_value.shallow_clone()),
                        nodes_to_load: Some(vec![node.id]),
                        ..Default::default()
                    });
                }
                // Per-request mamba CoW (H->D copy into the request's device slot,
                // pre-allocated on caller side).
                if let (Some(mamba_pool_idx), Some(host_value)) =
                    (mamba_pool_idx, node.try_host_value(MAMBA))
                {
                    transfers.push(PoolTransfer {
                        name: PoolName::Mamba,
                        host_indices: Some(host_value.shallow_clone()),
                        device_indices: Some(mamba_pool_idx.unsqueeze(0)),
                        ..Default::default()
                    });
                }
                if transfers.is_empty() {
                    None
                } else {
                    Some(transfers)
                }
            }
            CacheTransferPhase::BackupStorage => {
                let node = tree_core.arena.node(node_id);
                let Some(host_value) = node.try_host_value(MAMBA) else {
                    return Ok(None);
                };
                let Some(hash_value) = node.hash_value.as_ref().filter(|h| !h.is_empty()) else {
                    return Ok(None);
                };
                Some(vec![PoolTransfer {
                    name: PoolName::Mamba,
                    host_indices: Some(host_value.shallow_clone()),
                    keys: Some(vec![hash_value[hash_value.len() - 1].clone()]),
                    hit_policy: PoolHitPolicy::TrailingPages,
                    ..Default::default()
                }])
            }
            CacheTransferPhase::Prefetch => {
                if staging_tokens == 0 {
                    return Ok(None);
                }
                // Staging is allocated once the hit is known; the placeholder
                // key carries the single trailing page this pool loads.
                Some(vec![PoolTransfer {
                    name: PoolName::Mamba,
                    keys: Some(vec!["__placeholder__".to_string()]),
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
        let hash_value = node.hash_value.as_ref().filter(|h| !h.is_empty())?;
        let device_indices = node.try_device_value(MAMBA)?;
        // One state per node, valid only at the node's end boundary.
        Some(PoolTransfer {
            name: PoolName::Mamba,
            device_indices: Some(device_indices.shallow_clone()),
            keys: Some(vec![hash_value[hash_value.len() - 1].clone()]),
            hit_policy: PoolHitPolicy::TrailingPages,
            ..Default::default()
        })
    }

    /// Post-transfer mamba bookkeeping for the given phase.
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
                if let Some(transfer) = transfers.first()
                    && let Some(host_indices) = &transfer.host_indices
                {
                    let node = tree_core.arena.node_mut(node_id);
                    if !node.has_host_value(MAMBA) {
                        node.set_host_value(MAMBA, host_indices.copy());
                    }
                }
            }
            CacheTransferPhase::LoadBack => {
                // Host-only: the only transfer targets the request's slot,
                // which must not become the node's value.
                if self.mamba_host_only_checkpoint {
                    return;
                }
                let Some(transfer) = transfers.first() else {
                    return;
                };
                if let Some(device_indices) = &transfer.device_indices {
                    // The materialization primitive owns the ledger/LRU moves,
                    // including crediting protected when restored under lock.
                    tree_core.set_component_device_value_(node_id, MAMBA, device_indices.copy());
                    self.device_cost_mark_used_(tree_core, node_id);
                    self.device_cost_forget_gains_(tree_core, node_id);
                }
            }
            // The python elif chain has no BACKUP_STORAGE arm.
            CacheTransferPhase::BackupStorage => {}
            CacheTransferPhase::Prefetch => {
                let Some(transfer) = transfers.first() else {
                    return;
                };
                let host_indices = transfer.host_indices.as_ref();
                let loaded = pool_storage_result.is_some_and(|result| {
                    result
                        .extra_pool_hit_pages
                        .get(&PoolName::Mamba)
                        .copied()
                        .unwrap_or(0)
                        >= 1
                });
                let target_node_id = insert_result
                    .as_deref()
                    .and_then(|result| result.inserted_host_node)
                    .map(|id| {
                        tree_core
                            .arena
                            .resolve(id)
                            .expect("prefetch insert results must reference live nodes")
                    });
                let attach_target = match (host_indices, target_node_id) {
                    (Some(_), Some(target))
                        if loaded && !tree_core.arena.has_host_value(target, MAMBA) =>
                    {
                        Some(target)
                    }
                    _ => None,
                };
                let Some(target) = attach_target else {
                    // The buffer cannot attach: free it and let the caller keep
                    // its own donated slot bookkeeping.
                    cache_actions.push(Box::new(FreeComponentHostSlot {
                        component_type: MAMBA,
                        host_indices: host_indices
                            .map(|host| vec![host.shallow_clone()])
                            .unwrap_or_default(),
                    }));
                    if let Some(insert_result) = insert_result {
                        insert_result.mamba_exist = true;
                    }
                    return;
                };
                let host_indices = host_indices.expect("an attach target implies host indices");
                tree_core
                    .arena
                    .set_host_value(target, MAMBA, host_indices.copy());
                if !tree_core.arena.has_device_value(target, MAMBA) {
                    self.host_cost_forget_gains_(tree_core, target);
                    let host_lru = tree_core.host_lru_list_mut(MAMBA);
                    if !host_lru.in_list(Some(target)) {
                        host_lru.insert_mru(target);
                    }
                    self.host_cost_admit_(tree_core, target, /* clear_gain = */ true);
                }
                if let Some(insert_result) = insert_result {
                    insert_result.mamba_exist = false;
                }
            }
        }
    }

    /// Evict mamba host resources: internal nodes tombstone privately, host
    /// leaves evict atomically.
    fn drive_host_eviction(
        &self,
        tree_core: &mut UnifiedTreeCore<K>,
        num_tokens: usize,
        tracker: &mut HashMap<ComponentType, usize>,
        device_frees: &mut DeviceFrees,
        host_frees: &mut HashMap<ComponentType, Vec<Tensor>>,
        cache_actions: &mut CacheActions,
    ) {
        let ct = MAMBA;
        if let Some(cost) = self.host_cost_(tree_core) {
            self.host_cost_maybe_compact_(tree_core, cost);
            while tracker[&ct] < num_tokens {
                let Some(cur) = self.host_cost_pop_(tree_core, cost) else {
                    break;
                };
                self.evict_host_node_(
                    tree_core,
                    cur,
                    tracker,
                    device_frees,
                    host_frees,
                    cache_actions,
                );
            }
            return;
        }
        let mut x = tree_core
            .host_lru_list(MAMBA)
            .get_lru_no_lock(&tree_core.arena);
        while tracker[&ct] < num_tokens {
            let Some(cur) = x else {
                break;
            };
            if !tree_core.host_lru_list(MAMBA).in_list(Some(cur)) {
                break;
            }
            let x_next = tree_core
                .host_lru_list(MAMBA)
                .get_prev_no_lock(cur, &tree_core.arena);
            self.evict_host_node_(
                tree_core,
                cur,
                tracker,
                device_frees,
                host_frees,
                cache_actions,
            );
            x = x_next;
        }
    }
}

#[cfg(test)]
#[path = "../tests/components/mamba.rs"]
mod tests;
