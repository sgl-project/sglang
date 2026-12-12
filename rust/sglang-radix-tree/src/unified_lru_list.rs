//! Self-contained LRU order over `NodeIdx_`s: MRU at the head side, LRU at the
//! tail side. Node semantics stay with callers through predicates; the reset
//! walks read parent links from the arena.

use std::collections::HashSet;

use crate::node::ChildKeyType;
use crate::node::Node;
use crate::node::NodeArena;
use crate::node::{NodeIdx_, ValueSlotIdx};

/// Index into the cell table; distinct from `NodeIdx_` so shifted and unshifted
/// ids cannot be mixed.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
struct CellId(usize);

/// Head sentinel cell.
const HEAD: CellId = CellId(0);
/// Tail sentinel cell.
const TAIL: CellId = CellId(1);
/// Spare sentinel cell: members between it and the tail were passed over by a walk,
/// so the next walk can start past them.
const SPARED: CellId = CellId(2);
/// Table offset: node ids map to cells after the sentinels.
const OFFSET: usize = 3;

/// One doubly-linked cell; a node's cell lives at `NodeIdx_ + OFFSET`.
#[derive(Clone, Copy, Default)]
struct Cell {
    prev: CellId,
    next: CellId,
    in_list: bool,
    /// Linked inside the spare partition.
    spared: bool,
}

/// LRU list over `NodeIdx_`s, with head/tail sentinel cells keeping the link
/// operations branchless. External APIs take `NodeIdx_`s; internal (`_`-suffixed)
/// interfaces work on `CellId`s.
pub struct UnifiedLRUList {
    /// The (component × tier) value slot whose lock gates this list's walkers.
    slot: ValueSlotIdx,
    /// Cell table indexed by `NodeIdx_ + OFFSET`; cells 0-2 are the sentinels.
    cells: Vec<Cell>,
    /// Number of member cells, excluding the sentinels.
    len: usize,
}

impl UnifiedLRUList {
    pub fn new(slot: ValueSlotIdx) -> Self {
        UnifiedLRUList {
            slot,
            cells: vec![
                // Sentinels link to each other and stay permanently flagged so
                // the gated cell accessors admit them.
                Cell {
                    prev: HEAD,
                    next: SPARED,
                    in_list: true,
                    spared: false,
                },
                Cell {
                    prev: SPARED,
                    next: TAIL,
                    in_list: true,
                    spared: false,
                },
                Cell {
                    prev: HEAD,
                    next: TAIL,
                    in_list: true,
                    spared: false,
                },
            ],
            len: 0,
        }
    }

    // ==== List operations ====

    fn add_node_after_(&mut self, prev: CellId, cell: CellId) {
        self.new_cell_(cell);
        let next = self.cell_(prev).next;
        self.connect_(cell, next);
        self.connect_(prev, cell);
    }

    fn add_node_(&mut self, cell: CellId) {
        self.add_node_after_(HEAD, cell);
    }

    fn remove_node_(&mut self, cell: CellId) {
        let Cell { prev, next, .. } = *self.cell_(cell);
        self.connect_(prev, next);
        // Unflag the cell; the stale prev/next are never read while unlisted.
        let unlinked = self.cell_mut_(cell);
        unlinked.in_list = false;
        unlinked.spared = false;
        self.len -= 1;
    }

    // ==== NodeIdx_ <-> CellId plumbing ====

    /// The node's cell slot; the only `NodeIdx_` -> `CellId` crossing.
    fn cell_of_(node_id: NodeIdx_) -> CellId {
        CellId(node_id.0 + OFFSET)
    }

    /// The cell's node; the only `CellId` -> `NodeIdx_` crossing.
    fn node_of_(cell: CellId) -> NodeIdx_ {
        NodeIdx_(cell.0 - OFFSET)
    }

    /// The cell, asserting it is linked (sentinels always are).
    #[track_caller]
    fn cell_(&self, id: CellId) -> &Cell {
        let cell = &self.cells[id.0];
        assert!(
            cell.in_list,
            "node {} not in the LRU list",
            Self::node_of_(id)
        );
        cell
    }

    #[track_caller]
    fn cell_mut_(&mut self, id: CellId) -> &mut Cell {
        let cell = &mut self.cells[id.0];
        assert!(
            cell.in_list,
            "node {} not in the LRU list",
            Self::node_of_(id)
        );
        cell
    }

    /// Admit an unlisted cell: grow the table to cover it, then flag and count
    /// it before any connections.
    fn new_cell_(&mut self, cell: CellId) {
        if cell.0 >= self.cells.len() {
            self.cells.resize(cell.0 + 1, Cell::default());
        }
        assert!(
            !self.cells[cell.0].in_list,
            "new_cell_: cell {cell:?} already in the LRU list"
        );
        self.cells[cell.0].in_list = true;
        self.len += 1;
    }

    /// Whether the cell is linked into the list; safe on cells beyond the table.
    fn in_list_(&self, cell: CellId) -> bool {
        self.cells.get(cell.0).is_some_and(|cell| cell.in_list)
    }

    /// Link `a -> b`.
    fn connect_(&mut self, a: CellId, b: CellId) {
        self.cell_mut_(a).next = b;
        self.cell_mut_(b).prev = a;
    }

    /// Insert a node as the most-recently-used; panics if already a member.
    pub fn insert_mru(&mut self, node_id: NodeIdx_) {
        self.add_node_(Self::cell_of_(node_id));
    }

    /// Insert beside an existing member without refreshing its recency.
    pub fn insert_after(&mut self, prev_node_id: NodeIdx_, node_id: NodeIdx_) {
        let (prev, cell) = (Self::cell_of_(prev_node_id), Self::cell_of_(node_id));
        self.add_node_after_(prev, cell);
        self.cell_mut_(cell).spared = self.cell_(prev).spared;
    }

    /// Remove a member node, resetting its cell; panics if not a member.
    pub fn remove_node(&mut self, node_id: NodeIdx_) {
        self.remove_node_(Self::cell_of_(node_id));
    }

    /// Move a member node back to the most-recently-used position.
    pub fn reset_node_mru(&mut self, node_id: NodeIdx_) {
        let cell = Self::cell_of_(node_id);
        self.remove_node_(cell);
        self.add_node_(cell);
    }

    /// Move a member node to the most-recent end of the spare partition.
    pub fn spare(&mut self, node_id: NodeIdx_) {
        let cell = Self::cell_of_(node_id);
        self.remove_node_(cell);
        self.add_node_after_(SPARED, cell);
        self.cell_mut_(cell).spared = true;
    }

    /// Move a spared member to the least-recent end of the rest of the list.
    pub fn unspare(&mut self, node_id: NodeIdx_) {
        let cell = Self::cell_of_(node_id);
        if self.in_list_(cell) && self.cell_(cell).spared {
            self.remove_node_(cell);
            let prev = self.cell_(SPARED).prev;
            self.add_node_after_(prev, cell);
        }
    }

    /// Whether a member sits in the spare partition.
    pub fn is_spared(&self, node_id: NodeIdx_) -> bool {
        let cell = Self::cell_of_(node_id);
        self.in_list_(cell) && self.cell_(cell).spared
    }

    /// The member right after the spare marker toward the head, locked or not.
    pub fn first_unspared(&self) -> Option<NodeIdx_> {
        let prev = self.cell_(SPARED).prev;
        (prev != HEAD).then(|| Self::node_of_(prev))
    }

    /// Re-rank the `should_include` nodes from `node_id` up to its root
    /// (exclusive) as the MRU run, deepest first.
    pub fn reset_node_and_parents_mru<K: ChildKeyType>(
        &mut self,
        node_id: NodeIdx_,
        arena: &NodeArena<K>,
        mut should_include: impl FnMut(&Node<K>) -> bool,
    ) {
        let mut prev = HEAD;
        let mut cur = node_id;
        loop {
            let node = arena.node(cur);
            let Some(parent) = node.try_parent() else {
                break;
            };
            if should_include(node) {
                let cell = Self::cell_of_(cur);
                self.remove_node_(cell);
                self.add_node_after_(prev, cell);
                prev = cell;
            }
            cur = parent;
        }
    }

    /// Like `reset_node_and_parents_mru`, stopping once `window_size` atoms
    /// are covered; excluded ancestors consume the window too.
    pub fn reset_node_and_window_ancestors_mru<K: ChildKeyType>(
        &mut self,
        node_id: NodeIdx_,
        window_size: usize,
        arena: &NodeArena<K>,
        mut should_include: impl FnMut(&Node<K>) -> bool,
    ) {
        let mut prev = HEAD;
        let mut accumulated = 0;
        let mut cur = node_id;
        while accumulated < window_size {
            let node = arena.node(cur);
            let Some(parent) = node.try_parent() else {
                break;
            };
            if should_include(node) {
                let cell = Self::cell_of_(cur);
                self.remove_node_(cell);
                self.add_node_after_(prev, cell);
                prev = cell;
            }
            accumulated += node.key.atom_len();
            cur = parent;
        }
    }

    /// Whether the node is a member (`None` is never a member).
    pub fn in_list(&self, node_id: Option<NodeIdx_>) -> bool {
        node_id.is_some_and(|id| self.in_list_(Self::cell_of_(id)))
    }

    /// The nearest predecessor of `cell` satisfying `pred`, walking toward the
    /// head; `cell` itself is excluded.
    fn get_prev_where_(
        &self,
        cell: CellId,
        mut pred: impl FnMut(NodeIdx_) -> bool,
    ) -> Option<NodeIdx_> {
        let mut cell = self.cell_(cell).prev;
        while cell != HEAD {
            if cell != SPARED {
                let node = Self::node_of_(cell);
                if pred(node) {
                    return Some(node);
                }
            }
            cell = self.cell_(cell).prev;
        }
        None
    }

    /// The nearest predecessor of a member satisfying `pred`; panics if
    /// `node_id` is not a member.
    pub fn get_prev_where(
        &self,
        node_id: NodeIdx_,
        pred: impl FnMut(NodeIdx_) -> bool,
    ) -> Option<NodeIdx_> {
        self.get_prev_where_(Self::cell_of_(node_id), pred)
    }

    /// The least-recent member whose lock on the list's own slot is free.
    pub fn get_lru_no_lock<K: ChildKeyType>(&self, arena: &NodeArena<K>) -> Option<NodeIdx_> {
        self.get_lru_where(|id| arena.node(id).lock_ref_(self.slot) == 0)
    }

    /// The nearest more-recent member whose lock on the list's own slot is
    /// free, from `node_id`.
    pub fn get_prev_no_lock<K: ChildKeyType>(
        &self,
        node_id: NodeIdx_,
        arena: &NodeArena<K>,
    ) -> Option<NodeIdx_> {
        self.get_prev_where(node_id, |id| arena.node(id).lock_ref_(self.slot) == 0)
    }

    /// The least-recently-used member satisfying `pred`.
    pub fn get_lru_where(&self, pred: impl FnMut(NodeIdx_) -> bool) -> Option<NodeIdx_> {
        self.get_prev_where_(TAIL, pred)
    }

    /// Number of member cells, excluding the sentinels.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Materialize the current members from most to least recent.
    ///
    /// Inspection callers need an owned snapshot across the Python boundary;
    /// the linked-list iterator itself never escapes the Rust core.
    pub(crate) fn snapshot_node_ids(&self) -> Vec<NodeIdx_> {
        let mut node_ids = Vec::with_capacity(self.len);
        let mut cell = self.cell_(HEAD).next;
        while cell != TAIL {
            if cell != SPARED {
                node_ids.push(Self::node_of_(cell));
            }
            cell = self.cell_(cell).next;
        }
        node_ids
    }

    // ==== Test-only conveniences ====

    /// The members, MRU to LRU.
    #[cfg(test)]
    pub fn iter(&self) -> impl Iterator<Item = NodeIdx_> + '_ {
        let mut cell = self.cell_(HEAD).next;
        std::iter::from_fn(move || {
            if cell == SPARED {
                cell = self.cell_(cell).next;
            }
            if cell == TAIL {
                return None;
            }
            let node = Self::node_of_(cell);
            cell = self.cell_(cell).next;
            Some(node)
        })
    }

    /// Panics if the links, membership flags, or member counter are inconsistent.
    /// Reads cells raw: it inspects possibly-inconsistent state that the gated
    /// accessors would reject.
    #[cfg(test)]
    pub fn validate(&self) {
        let mut count = 0;
        let mut prev = HEAD;
        let mut cell = self.cells[HEAD.0].next;
        let mut spared_seen = false;
        while cell != TAIL {
            if cell == SPARED && !spared_seen {
                spared_seen = true;
                assert_eq!(
                    self.cells[cell.0].prev, prev,
                    "validate: broken prev link at the spare sentinel"
                );
                prev = cell;
                cell = self.cells[cell.0].next;
                continue;
            }
            assert!(
                cell.0 >= OFFSET && cell.0 < self.cells.len(),
                "validate: cell {cell:?} out of bounds"
            );
            assert_eq!(
                self.cells[cell.0].prev, prev,
                "validate: broken prev link at cell {cell:?}"
            );
            assert!(
                self.cells[cell.0].in_list,
                "validate: membership mismatch at cell {cell:?}"
            );
            assert_eq!(
                self.cells[cell.0].spared, spared_seen,
                "validate: spare flag mismatch at cell {cell:?}"
            );
            count += 1;
            assert!(count <= self.len, "validate: cycle detected");
            prev = cell;
            cell = self.cells[cell.0].next;
        }
        assert_eq!(self.cells[TAIL.0].prev, prev, "validate: broken tail link");
        assert!(spared_seen, "validate: spare sentinel unlinked");
        assert_eq!(count, self.len, "validate: length mismatch");
        let flagged = self
            .cells
            .iter()
            .skip(OFFSET)
            .filter(|cell| cell.in_list)
            .count();
        assert_eq!(flagged, self.len, "validate: membership mismatch");
    }
    /// Test-only: desynchronize `len` to force integrity errors.
    #[cfg(test)]
    pub(crate) fn bump_len_for_test(&mut self) {
        self.len += 1;
    }

    /// Walk a LRU doubly-linked list, collect integrity errors.
    pub(crate) fn check_linked_list_(&self, label: &str, errors: &mut Vec<String>) {
        let mut visited: HashSet<usize> = HashSet::new();
        let mut prev = HEAD;
        let mut x = self.cells[HEAD.0].next;
        let mut spared_seen = false;
        while x != TAIL {
            if x == SPARED && !spared_seen {
                spared_seen = true;
                if self.cells[x.0].prev != prev {
                    errors.push(format!("{label} broken prev at the spare sentinel"));
                }
                prev = x;
                x = self.cells[x.0].next;
                continue;
            }
            if x.0 < OFFSET {
                errors.push(format!("{label} broken chain: link points at a sentinel"));
                break;
            }
            let Some(cell) = self.cells.get(x.0) else {
                errors.push(format!("{label} broken chain: cell {} out of bounds", x.0));
                break;
            };
            if cell.prev != prev {
                errors.push(format!("{label} broken prev at node {}", Self::node_of_(x)));
            }
            if !cell.in_list {
                errors.push(format!(
                    "{label} node {} in list not flagged",
                    Self::node_of_(x)
                ));
            }
            if cell.spared != spared_seen {
                errors.push(format!(
                    "{label} node {} spare flag mismatch",
                    Self::node_of_(x)
                ));
            }
            if !visited.insert(x.0) {
                errors.push(format!("{label} cycle at node {}", Self::node_of_(x)));
                break;
            }
            prev = x;
            x = cell.next;
        }
        // The tail backlink closes the list onto the last visited member.
        if x == TAIL && self.cells[TAIL.0].prev != prev {
            errors.push(format!("{label} broken tail backlink"));
        }
        if x == TAIL && !spared_seen {
            errors.push(format!("{label} spare sentinel unlinked"));
        }
        // Every flagged member cell must be reachable from the head.
        for (idx, cell) in self.cells.iter().enumerate().skip(OFFSET) {
            if cell.in_list && !visited.contains(&idx) {
                errors.push(format!(
                    "{label} node {} flagged but unreachable",
                    idx - OFFSET
                ));
            }
        }
        if visited.len() != self.len {
            errors.push(format!(
                "{label} list={} != len={}",
                visited.len(),
                self.len
            ));
        }
    }
}

// Eviction priority keys.

/// Eviction-priority key, ordered lexicographically; lower evicts first.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub struct PriorityKey(pub i64, pub i64);

/// A state_cost priority; `total_cmp` gives it the total order a heap needs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CostPriority(pub f64);

impl Eq for CostPriority {}

impl PartialOrd for CostPriority {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for CostPriority {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.0.total_cmp(&other.0)
    }
}

/// Ranks nodes for eviction; lower priority evicts first.
pub trait EvictionStrategy<K: ChildKeyType> {
    /// The node's eviction priority.
    fn get_priority(&self, node: &Node<K>) -> PriorityKey;
}

/// Least-recently-used.
pub struct LruStrategy;

impl<K: ChildKeyType> EvictionStrategy<K> for LruStrategy {
    fn get_priority(&self, node: &Node<K>) -> PriorityKey {
        PriorityKey(node.last_access_counter, 0)
    }
}

/// Least-frequently-used; LRU within a hit count.
pub struct LfuStrategy;

impl<K: ChildKeyType> EvictionStrategy<K> for LfuStrategy {
    fn get_priority(&self, node: &Node<K>) -> PriorityKey {
        PriorityKey(node.hit_count, node.last_access_counter)
    }
}

/// First-in-first-out over creation order.
pub struct FifoStrategy;

impl<K: ChildKeyType> EvictionStrategy<K> for FifoStrategy {
    fn get_priority(&self, node: &Node<K>) -> PriorityKey {
        PriorityKey(node.creation_counter, 0)
    }
}

/// Most-recently-used first.
pub struct MruStrategy;

impl<K: ChildKeyType> EvictionStrategy<K> for MruStrategy {
    fn get_priority(&self, node: &Node<K>) -> PriorityKey {
        PriorityKey(-node.last_access_counter, 0)
    }
}

/// First-in-last-out over creation order.
pub struct FiloStrategy;

impl<K: ChildKeyType> EvictionStrategy<K> for FiloStrategy {
    fn get_priority(&self, node: &Node<K>) -> PriorityKey {
        PriorityKey(-node.creation_counter, 0)
    }
}

/// Priority-aware: lower node priority evicts first, LRU within a priority.
pub struct PriorityStrategy;

impl<K: ChildKeyType> EvictionStrategy<K> for PriorityStrategy {
    fn get_priority(&self, node: &Node<K>) -> PriorityKey {
        PriorityKey(node.priority, node.last_access_counter)
    }
}

/// Segmented LRU: probationary nodes (hits below the threshold) evict before
/// protected ones, LRU within a segment.
pub struct SlruStrategy {
    pub protected_threshold: i64,
}

impl<K: ChildKeyType> EvictionStrategy<K> for SlruStrategy {
    fn get_priority(&self, node: &Node<K>) -> PriorityKey {
        PriorityKey(
            (node.hit_count >= self.protected_threshold) as i64,
            node.last_access_counter,
        )
    }
}

/// Tail-optimized LRU: reclaim whole nodes within the conversation's tail
/// budget before other nodes, using recency within each group.
pub struct TlruStrategy {
    /// max(threshold - next_prompt_estimate, 0), in logical tokens.
    pub tail_budget: usize,
    /// Preserve Python's operation order when either parameter is a float.
    pub float_config: Option<TlruFloatConfig>,
}

#[derive(Clone, Copy)]
pub struct TlruFloatConfig {
    pub threshold: f64,
    pub next_prompt_estimate: TlruPromptEstimate,
}

/// How Python evaluates history + next_prompt_estimate before subtraction.
#[derive(Clone, Copy)]
pub enum TlruPromptEstimate {
    Float(f64),
    /// Add the actual history before converting to float, as Python does.
    Integer(i128),
}

impl TlruFloatConfig {
    pub(crate) fn is_tel_safe(&self, history: usize, cached_without_node: usize) -> bool {
        let next_prompt = match self.next_prompt_estimate {
            TlruPromptEstimate::Float(estimate) => history as f64 + estimate,
            TlruPromptEstimate::Integer(estimate) => estimate
                .checked_add(history as i128)
                .expect("T-LRU history + next_prompt_estimate overflowed i128")
                as f64,
        };
        let budget = next_prompt - self.threshold;
        // Match Python's max(budget, 0) and exact int >= float comparison.
        // NaN stays unsafe; casting the integer to f64 could round it upward.
        budget <= 0.0
            || (budget < (usize::MAX as u128 + 1) as f64
                && cached_without_node >= budget.ceil() as usize)
    }
}

impl<K: ChildKeyType> EvictionStrategy<K> for TlruStrategy {
    fn get_priority(&self, node: &Node<K>) -> PriorityKey {
        let cached_without_node = node.tlru_cached_prefix_len - node.key.atom_len();
        let tel_safe = match self.float_config {
            Some(config) => config.is_tel_safe(node.tlru_history_len, cached_without_node),
            None => node.tlru_history_len - cached_without_node <= self.tail_budget,
        };
        PriorityKey(if tel_safe { -1 } else { 0 }, node.last_access_counter)
    }
}

/// The strategy for an eviction-policy name.
pub fn get_eviction_strategy<K: ChildKeyType>(
    policy: &str,
    slru_protected_threshold: i64,
    tlru_tail_budget: usize,
    tlru_float_config: Option<TlruFloatConfig>,
) -> Box<dyn EvictionStrategy<K> + Send> {
    match policy.to_lowercase().as_str() {
        // Under joint eviction each component keeps its own lru order.
        "lru" | "joint_lru" => Box::new(LruStrategy),
        "lfu" => Box::new(LfuStrategy),
        "fifo" => Box::new(FifoStrategy),
        "mru" => Box::new(MruStrategy),
        "filo" => Box::new(FiloStrategy),
        "priority" => Box::new(PriorityStrategy),
        "slru" => Box::new(SlruStrategy {
            protected_threshold: slru_protected_threshold,
        }),
        "tlru" => Box::new(TlruStrategy {
            tail_budget: tlru_tail_budget,
            float_config: tlru_float_config,
        }),
        // state_cost ranks Mamba states in the component; Full KV stays in recency order.
        "state_cost" => Box::new(LruStrategy),
        other => panic!(
            "Unknown eviction policy: {other}. Supported policies: \
             'lru', 'lfu', 'fifo', 'mru', 'filo', 'priority', 'slru', 'tlru', 'joint_lru', 'state_cost'."
        ),
    }
}

/// Device SWA access ticks for joint Full/SWA eviction (the joint_lru policy),
/// indexed by arena slot. They come from the arena counter that stamps Full's
/// `last_access_counter`, so the two compare. A tick follows the node's place in
/// the device SWA LRU list: stamped when a value enters it or moves to its MRU
/// end, inherited by a split's prefix, cleared when the value leaves it.
#[derive(Default)]
pub(crate) struct JointLRU {
    swa_ticks: Vec<Option<i64>>,
}

impl JointLRU {
    pub(crate) fn swa_tick(&self, idx: NodeIdx_) -> Option<i64> {
        self.swa_ticks.get(idx.0).copied().flatten()
    }

    pub(crate) fn set_swa_tick(&mut self, idx: NodeIdx_, tick: i64) {
        if idx.0 >= self.swa_ticks.len() {
            self.swa_ticks.resize(idx.0 + 1, None);
        }
        self.swa_ticks[idx.0] = Some(tick);
    }

    pub(crate) fn clear_swa_tick(&mut self, idx: NodeIdx_) {
        if let Some(tick) = self.swa_ticks.get_mut(idx.0) {
            *tick = None;
        }
    }
}

#[cfg(test)]
#[path = "tests/unified_lru_list.rs"]
mod tests;
