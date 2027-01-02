//! The radix prefix tree of cached KV.
#![allow(unused_variables)]

pub use crate::cache_action::{BackupKV, CacheAction, CacheActions};
use crate::cache_action::{
    DeviceFree, DeviceFrees, FreeDeviceKV, FreeDeviceKVFullOnly, UpdatePendingBackupOnNodeSplit,
};
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::sync::Arc;

use sha2::{Digest, Sha256};
use tch::{Kind, Tensor};

use crate::components::{
    self, ComponentSet, FullComponent, MambaComponent, SwaComponent, TreeComponent,
};
use crate::components::{
    BASE_COMPONENT_TYPE, ComponentType, FULL, Family, MAMBA, MAX_COMPONENT_TYPES,
    NUM_BASE_COMPONENT_TYPES, SWA,
};
use crate::node::AccessEvents;
use crate::node::Node;
use crate::node::NodeArena;
use crate::node::NodeSet;
use crate::node::{ChildKeyType, HashDigest, KeyNamespace, KeyNamespaceRef, KeyQuery};
use crate::node::{NodeAccessError, NodeId, NodeIdx_, TreeCoreRuntimeError, ValueSlotIdx};
use crate::unified_lru_list::CostPriority;
use crate::unified_lru_list::{
    EvictionStrategy, PriorityKey, TlruFloatConfig, get_eviction_strategy,
};
use crate::unified_lru_list::{JointLRU, UnifiedLRUList};

// A 42-bit mask keeps digest multiplication by 1_000_003 within i64.
const COEXIST_RECLAIM_DIGEST_MULTIPLIER: i64 = 1_000_003;
const COEXIST_RECLAIM_DIGEST_MASK: i64 = (1 << 42) - 1;
const COMPONENT_UUID_RANGE_SIZE: i64 = 100_000_000_000_000;

const fn component_uuid_initial_value(component_type: ComponentType) -> i64 {
    let range_index = match component_type.idx() {
        1 => 0,
        0 => 1,
        2 => 2,
        other => other as i64,
    };
    (range_index + 1) * COMPONENT_UUID_RANGE_SIZE
}

fn next_coexist_reclaim_digest(current: i64, node_id: NodeId, component_idx: usize) -> i64 {
    let event = (node_id as i64 + 1) * NUM_BASE_COMPONENT_TYPES as i64 + component_idx as i64;
    (current * COEXIST_RECLAIM_DIGEST_MULTIPLIER + event) & COEXIST_RECLAIM_DIGEST_MASK
}

// ---- interface types ----

/// A node's position, topology, and FULL value length on a root-to-node path.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TreePathNodeInfo {
    pub node_id: NodeId,
    pub parent_id: NodeId,
    /// Half-open offsets from the root, in tokens (or bigrams for bigram keys).
    pub path_start: usize,
    pub path_end: usize,
    /// Logical FULL device indices; None when absent.
    pub full_value_len: Option<usize>,
    /// Number of immediate children at the time of the snapshot.
    pub num_children: usize,
}

/// Receipt returned by `inc_lock_ref` and replayed by `dec_lock_ref`.
#[derive(Default)]
pub struct IncLockRefResult {
    /// Tokens newly protected (moved out of evictable) by this lock.
    pub delta: Option<usize>,
    /// The node the lock was taken on; a release replays the receipt there only.
    pub node_id: Option<NodeId>,
    /// Components the acquire left untaken; the release skips them too.
    pub skipped_lock_components: ComponentSet,
    /// A recorded None means the segment reaches the root; absence means no receipt.
    pub component_lock_uuids: HashMap<u8, Option<i64>>,
    pub component_host_lock_uuids: HashMap<u8, Option<i64>>,
}

impl IncLockRefResult {
    pub fn set_lock_uuid(&mut self, component: u8, uuid: Option<i64>, lock_host: bool) {
        let uuids = if lock_host {
            &mut self.component_host_lock_uuids
        } else {
            &mut self.component_lock_uuids
        };
        uuids.insert(component, uuid);
    }

    pub fn to_dec_params(&self) -> DecLockRefParams {
        DecLockRefParams {
            node_id: self.node_id,
            skipped_lock_components: self.skipped_lock_components,
            component_lock_uuids: self.component_lock_uuids.clone(),
            component_host_lock_uuids: self.component_host_lock_uuids.clone(),
        }
    }
}

/// Receipt required by `dec_lock_ref`.
#[derive(Default)]
pub struct DecLockRefParams {
    /// The node the matching acquire locked; a missing or mispaired anchor is
    /// a protocol violation.
    pub node_id: Option<NodeId>,
    /// Components the matching acquire left untaken.
    pub skipped_lock_components: ComponentSet,
    pub component_lock_uuids: HashMap<u8, Option<i64>>,
    pub component_host_lock_uuids: HashMap<u8, Option<i64>>,
}

impl DecLockRefParams {
    pub fn get_lock_uuid(&self, component: u8, lock_host: bool) -> Option<i64> {
        let uuids = if lock_host {
            &self.component_host_lock_uuids
        } else {
            &self.component_lock_uuids
        };
        uuids[&component]
    }
}

/// Result of `dec_lock_ref`.
#[derive(Default)]
pub struct DecLockRefResult {}

/// Result of a prefix match.
pub struct MatchResult {
    /// Length of the device-resident matched prefix; its KV indices are read
    /// off the path to `last_device_node_id` (`collect_full_device_indices`).
    pub device_prefix_len: usize,
    /// Last matched node still resident on device.
    pub last_device_node_id: NodeId,
    /// Last matched node on host; equals `last_device_node_id` without HiCache.
    pub last_host_node_id: NodeId,
    /// Deepest node accepted by all component validators; anchors host->device load-back.
    pub best_match_node_id: NodeId,
    /// Deepest node stepped into, even if rejected; None when no node was stepped into.
    pub last_visited_node_id: Option<NodeId>,
    /// Optional reusable prefix length in the FULL validator's device-value scan,
    /// before node-boundary or auxiliary constraints. None means no shorter prefix
    /// was reported.
    pub full_device_match_len: Option<usize>,
    /// Full-KV tokens that hit on host and must be loaded back to device.
    pub host_hit_length: usize,
    /// SWA tokens that hit on host (within the sliding window) and will be
    /// loaded back into the SWA device pool.
    pub swa_host_hit_length: usize,
    /// Per-window-slot host hit lengths (all window slots, including single-window).
    pub window_host_hit_lengths: HashMap<ComponentType, usize>,
    /// The longest page-aligned position that could have hit if an SWA window existed.
    pub swa_branching_seqlen: Option<usize>,
    /// Mamba slots that hit on host and will be loaded back; 0 or 1.
    pub mamba_host_hit_length: usize,
    /// The longest chunk-aligned position that could have hit if a mamba state existed.
    pub mamba_branching_seqlen: Option<usize>,
    /// Longest Full-KV prefix available on either device or host, independent
    /// of other components.
    pub full_kv_hit_length: usize,
    /// Actions for the controller to apply.
    pub cache_actions: CacheActions,
}

/// Params for a prefix match; the key is borrowed from the caller.
pub struct MatchPrefixParams<'k, K: ChildKeyType> {
    /// the read-only query, either a stored key or a view of raw inputs
    pub key: &'k dyn KeyQuery<K>,
    /// Namespace of the query; picks the matching subtree root.
    pub namespace: KeyNamespaceRef<'k>,
}

pub(crate) type MatchValidator<'a, K> = Box<dyn FnMut(&UnifiedTreeCore<K>, NodeIdx_) -> bool + 'a>;

/// Params for an insert; the borrowed query is snapshotted before the walk suspends.
pub struct InsertParams<'k, K: ChildKeyType> {
    /// Logical-page owner rotation; None keeps unsharded insert behavior.
    pub rotation_base: Option<i64>,
    /// a stored key or a raw-token view, materialized only for the owned walk
    pub key: &'k dyn KeyQuery<K>,
    /// Namespace of the insert; picks the matching subtree root.
    pub namespace: KeyNamespaceRef<'k>,
    /// Request session attributed to newly stored blocks. This is event metadata only;
    /// it does not participate in tree matching or block hashing.
    pub session_id: Option<&'k str>,
    /// Device KV indices covering the key, one row per atom.
    pub value: Tensor,
    /// Tokens of this request already cached before the insert (the duplicate
    /// window starts past them).
    pub prev_prefix_len: usize,
    /// The request's SWA-evicted prefix boundary; SWA data below it stays tombstoned.
    pub swa_evicted_seqlen: usize,
    /// Per-window evicted seqlens when multiple window slots exist (None falls back to `swa_evicted_seqlen`).
    pub window_evicted_seqlens: Option<HashMap<ComponentType, usize>>,
    /// The Full-KV-derived boundary whose SWA window this insert should materialize.
    pub swa_branching_seqlen: Option<usize>,
    /// The donated mamba slot for the insert target leaf; None on non-mamba trees.
    pub mamba_value: Option<Tensor>,
    /// Host-pool index for a checkpoint that keeps no GPU slot. Mutually
    /// exclusive with `mamba_value`.
    pub mamba_host_value: Option<Tensor>,
    /// Both mamba values stay empty and the leaf already holds the checkpoint.
    pub allow_missing_mamba: bool,
    /// The inserting request already inserted [0, here); only the nodes past it
    /// count a hit (and get threshold-checked), so a request counts each node once.
    pub inserted_len: usize,
    /// Eviction priority floor applied along the walked path.
    pub priority: i64,
    /// Whether the result should report which incoming ranges the tree retained.
    pub track_adopted_ranges: bool,
}

impl<K: ChildKeyType> InsertParams<'_, K> {
    pub fn get_window_evicted_seqlen(&self, component_type: ComponentType) -> usize {
        match &self.window_evicted_seqlens {
            Some(map) => map.get(&component_type).copied().unwrap_or(0),
            None => self.swa_evicted_seqlen,
        }
    }
}

/// component data needed after the insert key has moved into its leaf
pub struct InsertCommitParams<'a> {
    /// page-aligned atom count, retained after a cold commit moves the key
    pub aligned_key_len: usize,
    pub swa_evicted_seqlen: usize,
    pub window_evicted_seqlens: Option<&'a HashMap<ComponentType, usize>>,
    pub swa_branching_seqlen: Option<usize>,
    pub mamba_value: Option<&'a Tensor>,
    pub mamba_host_value: Option<&'a Tensor>,
    pub allow_missing_mamba: bool,
}

impl InsertCommitParams<'_> {
    pub fn get_window_evicted_seqlen(&self, component_type: ComponentType) -> usize {
        match self.window_evicted_seqlens {
            Some(map) => map.get(&component_type).copied().unwrap_or(0),
            None => self.swa_evicted_seqlen,
        }
    }
}

/// Result of an insert.
#[derive(Default)]
pub struct InsertResult {
    /// The incoming pages use another chain rotation and were not adopted.
    pub rotation_tail_declined: bool,
    /// Incoming value rows the caller may release as duplicates. For a
    /// write-through insert_host, structurally matched nodes that lacked Full
    /// host state are refilled and therefore excluded from this count.
    pub prefix_len: usize,
    /// The inserted key's full (page-aligned) length.
    pub total_len: usize,
    /// The device-resident node at the end of the inserted path.
    pub last_device_node_id: Option<NodeId>,
    /// Whether the cache holds Mamba state covering the inserted sequence;
    /// vacuously true for an empty insert.
    pub mamba_exist: bool,
    /// Whether this insert reached the requested SWA branch boundary.
    pub swa_branch_inserted: bool,
    /// The deepest host-backed node an insert_host attached or matched.
    pub inserted_host_node: Option<NodeId>,
    /// Whether a conflicting rotation or an unbacked parent rejected host pages.
    pub host_insert_dropped: bool,
    /// Incoming ranges retained by each component, in key-relative atom offsets.
    pub adopted_ranges: Option<HashMap<ComponentType, Vec<(usize, usize)>>>,
    /// Actions for the controller to apply.
    pub cache_actions: CacheActions,
}

impl InsertResult {
    pub fn record_adopted_range(
        &mut self,
        component_type: ComponentType,
        start: usize,
        end: usize,
    ) {
        let Some(adopted_ranges) = self.adopted_ranges.as_mut() else {
            return;
        };
        if start >= end {
            return;
        }
        let ranges = adopted_ranges.entry(component_type).or_default();
        if let Some((previous_start, previous_end)) = ranges.last_mut()
            && start <= *previous_end
        {
            *previous_start = (*previous_start).min(start);
            *previous_end = (*previous_end).max(end);
        } else {
            ranges.push((start, end));
        }
    }
}

/// One step of a resumable insert: the Controller executes `actions`, then
/// resumes while `result` is None; `result` is set on the final step.
pub struct InsertStepResult {
    pub actions: CacheActions,
    pub result: Option<InsertResult>,
}

// WALK -> OVERLAP (existing device values) -> COMMIT -> TAIL.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum InsertPhase {
    Walk,
    Overlap,
    Commit,
    Tail,
}

/// In-flight resumable-insert state persisted across step barriers; owns its
/// key/value/params snapshot so the walk survives across boundary calls.
pub(crate) struct InsertWalkState<K: ChildKeyType> {
    pub(crate) phase: InsertPhase,
    pub(crate) node_id: NodeIdx_,
    pub(crate) overlap_node_id: Option<NodeIdx_>,
    pub(crate) overlap_prefix_len: usize,
    /// the full page-aligned insert key; a cold commit moves it into the leaf
    key: K,
    aligned_key_len: usize,
    pub(crate) value: Tensor,
    namespace: KeyNamespace,
    session_id: Option<Arc<str>>,
    rotation_base: Option<i64>,
    pub(crate) prev_prefix_len: usize,
    swa_evicted_seqlen: usize,
    window_evicted_seqlens: Option<HashMap<ComponentType, usize>>,
    swa_branching_seqlen: Option<usize>,
    mamba_value: Option<Tensor>,
    mamba_host_value: Option<Tensor>,
    allow_missing_mamba: bool,
    inserted_len: usize,
    priority: i64,
    track_adopted_ranges: bool,
    pub(crate) total_prefix_length: usize,
    is_new_leaf: bool,
    target_node_id: Option<NodeIdx_>,
    result: Option<InsertResult>,
    /// Emitted actions awaiting the next barrier flush (or the final step).
    pub(crate) pending_actions: CacheActions,
    /// The node the walk's last queued backup ended on; later chains stop there.
    backup_chain_tail: Option<NodeId>,
}

/// A new walk or the result of an empty or declined insert.
#[allow(clippy::large_enum_variant)]
pub(crate) enum InsertWalkStart<K: ChildKeyType> {
    Walk(InsertWalkState<K>),
    Complete(InsertResult),
}

pub(crate) enum InsertWalkProgress {
    Overlap,
    Actions,
    Complete,
}

impl<K: ChildKeyType> InsertWalkState<K> {
    pub(crate) fn finish(self) -> InsertStepResult {
        InsertStepResult {
            actions: self.pending_actions,
            result: self.result,
        }
    }

    /// Free and split bookkeeping can wait; other actions pause the walk.
    pub(crate) fn has_barrier_actions_since(&self, start: usize) -> bool {
        self.pending_actions[start..]
            .iter()
            .any(|action| action.requires_insert_barrier())
    }
}

/// Result of a KV-canary walk: parallel per-slot rows over the tree's FULL device slots.
pub struct KvCanaryWalkResult {
    /// Device slot index of each emitted token.
    pub slot_indices: Vec<i64>,
    /// Token depth from the root for each emitted slot.
    pub positions: Vec<i64>,
    /// The preceding device slot on the path (-1 at a chain start).
    pub prev_slot_indices: Vec<i64>,
}

/// A HiCache pool transfer descriptor.
#[derive(Default)]
pub struct PoolTransfer {
    /// The pool this transfer targets.
    pub name: PoolName,
    /// Host-side indices for the device<->host path.
    pub host_indices: Option<Tensor>,
    /// Device-side indices, filled in once the transfer lands on device.
    pub device_indices: Option<Tensor>,
    /// Per-page storage keys for the host<->storage path.
    pub keys: Option<Vec<String>>,
    /// How storage prefix-matches this pool's pages.
    pub hit_policy: PoolHitPolicy,
    /// The nodes a load-back restores, ancestors first (external handles).
    pub nodes_to_load: Option<Vec<NodeId>>,
}

/// Hit policy for storage's per-pool prefix matching.
#[derive(Copy, Clone, PartialEq, Eq, Debug, Default)]
pub enum PoolHitPolicy {
    /// Every page in the hit range must exist.
    #[default]
    AllPages,
    /// Only the last N pages must exist (window/state pools).
    TrailingPages,
}

impl PoolHitPolicy {
    /// The python PoolHitPolicy enum value.
    pub fn as_str(self) -> &'static str {
        match self {
            PoolHitPolicy::AllPages => "all_pages",
            PoolHitPolicy::TrailingPages => "trailing_pages",
        }
    }
}

/// Pool names used as PoolTransfer identifiers. The tree core reads only the
/// named variants; any other python PoolName passes through as `Other`.
#[derive(Clone, PartialEq, Eq, Hash, Debug, Default)]
pub enum PoolName {
    #[default]
    Kv,
    Mamba,
    Swa,
    Other(Box<str>),
}

/// Result of a HiCache pool transfer.
#[derive(Default)]
pub struct PoolTransferResult {
    /// Pages of the KV pool the storage transfer completed.
    pub kv_hit_pages: usize,
    /// Completed pages per auxiliary pool.
    pub extra_pool_hit_pages: HashMap<PoolName, usize>,
}

/// A device->storage backup spec.
#[derive(Default)]
pub struct StorageBackupSpec {
    /// The node's FULL host value (the storage write's source indices).
    pub host_value: Tensor,
    /// Raw token ids spanned by the node's key.
    pub token_ids: Vec<i64>,
    /// The node's per-page hash chain (the storage keys).
    pub hash_value: Option<Vec<String>>,
    /// Ancestor-chain hashes, root-to-parent, when requested.
    pub prefix_keys: Option<Vec<String>>,
    /// Auxiliary per-component transfers riding the same storage write.
    pub comp_xfers: HashMap<ComponentType, Vec<PoolTransfer>>,
}

/// Immutable metadata for a queued buffer-only backup.
pub struct BufferBackupSnapshot {
    pub node_id: NodeId,
    pub parent_node_id: NodeId,
    pub parent_is_root: bool,
    pub parent_last_hash: Option<String>,
    pub token_ids: Vec<i64>,
    pub media_boundaries: Vec<(usize, [u8; 32])>,
    pub extra_key: Option<String>,
    pub cache_salt: Option<String>,
    pub is_bigram: bool,
    pub hash_values: Vec<String>,
    pub prefix_keys: Option<Vec<String>>,
}

pub struct BufferBackupState {
    pub parent_node_id: NodeId,
    pub parent_is_root: bool,
    pub parent_last_hash: Option<String>,
}

/// Which storage layer(s) an eviction targets.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum EvictLayer {
    Device,
    Host,
    All,
}

impl EvictLayer {
    /// Whether this target includes `layer` (the Python IntFlag `in` membership).
    pub fn contains(self, layer: EvictLayer) -> bool {
        self == EvictLayer::All || self == layer
    }
}

/// The request fields load-back planning reads.
#[derive(Default)]
pub struct Req {
    /// Mamba pool slot backing the request, when one is assigned.
    pub mamba_pool_idx: Option<Tensor>,
}

/// When the LRU is refreshed during a tree walk.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum LRURefreshPhase {
    Walkdown,
    MatchEnd,
    InsertEnd,
}

/// Direction of a HiCache transfer.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum CacheTransferPhase {
    BackupHost,
    LoadBack,
    BackupStorage,
    Prefetch,
}

/// Per-component tree-wide bookkeeping (device-tier accounting and walk state).
#[derive(Default)]
pub struct ComponentState {
    /// Evictable device token count.
    pub(crate) evictable_size: usize,
    /// Locked (protected) device token count.
    pub(crate) protected_size: usize,
    /// Whether a device-eviction walk is between start and end.
    pub(crate) is_evict_device_ongoing: bool,
    /// The walk's resume point, captured at return time since the returned
    /// leaf may be freed: the leaf's parent for Full, the LRU predecessor for
    /// SWA and Mamba.
    pub(crate) evict_device_cursor: Option<NodeIdx_>,
    /// Internal component victim waiting for the controller's host backup attempt.
    /// A generation-checked handle survives host eviction during that I/O.
    pub(crate) evict_device_pending_node: Option<NodeId>,
    /// SWA host capacity needed for the pending victim's complete backup window.
    pub(crate) evict_device_pending_num_tokens: usize,
    /// Token budget for the current eviction walk.
    pub(crate) evict_device_request_cnt: usize,
    /// The walk evicts this component alone from device leaves, never collapsing
    /// a leaf with its Full value (a joint walk's SWA side).
    pub(crate) evict_device_strip_only: bool,
}

/// (access tick, component index, rank, node); a min-heap pops the oldest first,
/// and the rank breaks ties within a component.
pub(crate) type JointEvictionEntry = (i64, usize, usize, NodeIdx_);

/// One joint eviction walk over eligible Full leaves and SWA entries.
pub(crate) struct JointEvictionWalk {
    heap: BinaryHeap<Reverse<JointEvictionEntry>>,
    /// A selected Full leaf's parent, re-admitted once it becomes a leaf.
    last_full_parent: Option<NodeIdx_>,
}

/// Tree-construction parameters: the tree-consumed slice of the cache's init params.
pub struct CacheInitParams {
    /// Eviction-policy name resolved into the tree's strategy.
    pub eviction_policy: String,
    /// Hit count at which SLRU promotes a node to the protected segment.
    pub slru_protected_threshold: i64,
    /// Nonnegative T-LRU threshold minus the next-prompt estimate, in tokens.
    pub tlru_tail_budget: usize,
    /// Original arithmetic for floating-point T-LRU parameters, when configured.
    pub tlru_float_config: Option<TlruFloatConfig>,
    /// state_cost prefill cost coefficients (d, e); set selects state_cost for Mamba states.
    pub state_cost: Option<(f64, f64)>,
    /// Atoms per radix page; children are keyed by their key's first page.
    pub page_size: usize,
    /// Whether the cache runs the write-back (vs write-through) policy.
    pub is_write_back: bool,
    /// Whether the host tier (HiCache) is wired.
    pub enable_hicache: bool,
    /// Hit count at which a node earns a host write-through backup.
    pub write_through_threshold: i64,
    /// Empty int64 index tensor supplied on the cache's device.
    pub empty_device_indices: Tensor,
    /// SWA sliding window size in tokens; None when SWA is disabled.
    pub swa_sliding_window_size: Option<usize>,
    /// Whether SWA lives in a per-request ring rather than cached paged slots.
    pub swa_req_ring: bool,
    /// Whether the cache wired a host SWA pool (HiCache).
    pub has_swa_host_pool: bool,
    /// Whether tree mutations emit BlockStored/BlockRemoved events.
    pub enable_kv_cache_events: bool,
    /// If true, events use the dynamo format: namespaced block hashes and extra_key.
    pub dynamo_kv_event_format: bool,
    /// Chunk alignment for the mamba branching seqlen; None when Mamba is disabled.
    pub mamba_cache_chunk_size: Option<usize>,
    /// Per-root-path cap on cached Mamba states; None means unlimited.
    pub mamba_max_states_per_path: Option<usize>,
    /// Host-only mamba checkpoints never occupy a GPU slot. A host value then
    /// still counts as a device-prefix match so Full KV indices stay reachable.
    pub mamba_host_only_checkpoint: bool,
    /// Keep SWA access ticks for joint Full/SWA eviction: the joint_lru policy on a
    /// Full/SWA tree over the unified memory pool's two-ended allocator.
    pub joint_lru: bool,
}

impl Default for CacheInitParams {
    fn default() -> Self {
        CacheInitParams {
            eviction_policy: "lru".to_string(),
            slru_protected_threshold: 2,
            tlru_tail_budget: 0,
            tlru_float_config: None,
            state_cost: None,
            page_size: 1,
            is_write_back: false,
            enable_hicache: false,
            write_through_threshold: 256,
            empty_device_indices: Tensor::empty([0], (Kind::Int64, tch::Device::Cpu)),
            swa_sliding_window_size: None,
            swa_req_ring: false,
            has_swa_host_pool: false,
            enable_kv_cache_events: false,
            dynamo_kv_event_format: false,
            mamba_cache_chunk_size: None,
            mamba_max_states_per_path: None,
            mamba_host_only_checkpoint: false,
            joint_lru: false,
        }
    }
}

/// Radix tree of cached token prefixes; each node carries its KV per component.
/// A single eviction step's outputs: this step's per-component evicted
/// counts (deltas, for the Controller to accumulate) and freed tensors.
#[derive(Default, Debug)]
pub struct EvictionStepResult {
    pub tracker: HashMap<ComponentType, usize>,
    pub device_frees: DeviceFrees,
    pub host_frees: HashMap<ComponentType, Vec<Tensor>>,
    pub cache_actions: CacheActions,
    pub backup_kv: Option<BackupKV>,
    /// Full device tokens freed without a host copy during this device step.
    pub unbacked_tokens: usize,
    /// Back up this internal Mamba state before resuming its device tombstone.
    pub mamba_backup_node_id: Option<NodeId>,
    /// Back up this internal SWA window before resuming its device tombstone.
    pub swa_backup_node_id: Option<NodeId>,
    /// Required SWA host capacity, including unbacked ancestors in the window.
    pub swa_backup_num_tokens: usize,
}

/// Per-slot specification passed to `UnifiedTreeCore::new_with_slot_specs`.
#[derive(Clone, Debug)]
pub struct TreeSlotSpec {
    pub component_type: ComponentType,
    pub family: Family,
    pub window_size: Option<usize>,
    pub host_pool: Option<PoolName>,
}

/// The radix tree mechanism: owns the tree structure, per-node values, the
/// per-component LRUs, the size/leaf bookkeeping, and the component drivers,
/// plus `reset()`.
pub struct UnifiedTreeCore<K: ChildKeyType> {
    pub(crate) arena: NodeArena<K>,
    /// Ordered component registry; each driver reports its own type.
    components: Vec<Arc<dyn TreeComponent<K> + Send + Sync>>,
    /// Prebuilt per-type driver lookup, indexed by `ComponentType::idx`.
    components_by_type: Vec<Option<Arc<dyn TreeComponent<K> + Send + Sync>>>,
    /// First slot of each family, indexed by `Family::idx`.
    slot_of_family: [Option<ComponentType>; Family::COUNT],
    /// All window-family slots in registration order.
    window_slots: Vec<ComponentType>,
    /// True when the tree has more than one window slot (windows stand alone).
    independent_windows: bool,
    /// Per-component bookkeeping, indexed by `ComponentType::idx`.
    pub(crate) component_states: Vec<ComponentState>,
    /// Nodes currently eligible for device eviction (D-leaves).
    pub(crate) evictable_device_leaves: NodeSet,
    /// Nodes currently eligible for host eviction (H-leaves).
    pub(crate) evictable_host_leaves: NodeSet,
    /// Full has no device LRU; track host/device duplicates in insertion order.
    pub(crate) full_coexisting_host_nodes: NodeSet,
    pub(crate) mamba_host_duplicates: usize,
    /// The leaf whose component-only copy this walk is making; host reclaim keeps its Full host copy.
    ongoing_backup_leaf: Option<NodeIdx_>,
    pub(crate) write_back_coexist_reclaim_digest: i64,
    write_back_queued_count: usize,
    /// Present only during a device-eviction step, including its cascades.
    tracked_unbacked_tokens: Option<usize>,
    /// Per-component device-tier LRU lists, indexed by `ComponentType::idx`.
    pub(crate) device_lru_lists: Vec<UnifiedLRUList>,
    /// Per-component host-tier LRU lists, indexed by `ComponentType::idx`.
    pub(crate) host_lru_lists: Vec<UnifiedLRUList>,
    /// Device-eviction candidates; the lowest priority is popped first.
    pub(crate) full_evict_device_heap: BinaryHeap<Reverse<(PriorityKey, NodeIdx_)>>,
    /// Kept across one Full device-eviction walk: no priority changes mid-walk.
    pub(crate) full_evict_host_heap: Option<BinaryHeap<Reverse<(PriorityKey, NodeIdx_)>>>,
    /// Mamba states of the running state_cost walk; the lowest priority is popped first.
    pub(crate) mamba_cost_heap: BinaryHeap<Reverse<(CostPriority, NodeIdx_)>>,
    /// The state_cost watermark: the highest priority evicted so far.
    pub(crate) mamba_cost_watermark: f64,
    /// Eviction-priority strategy; lower priority evicts first.
    pub(crate) eviction_strategy: Box<dyn EvictionStrategy<K> + Send>,
    /// Keep path depths and branch high-water marks only for T-LRU.
    pub(crate) tlru_bookkeeping: bool,
    /// Atoms per radix page; children are keyed by their key's first page.
    pub(crate) page_size: usize,
    /// Whether the cache runs the write-back (vs write-through) policy.
    pub(crate) is_write_back: bool,
    /// Whether the host tier (HiCache) is wired.
    pub(crate) enable_hicache: bool,
    /// Whether the host tier stages one node per FIFO backup intent rather than
    /// caching windows; buffer mode sizes its storage keys off a single node.
    pub(crate) is_host_memory_buffer_only: bool,
    /// Whether the storage tier (L3) is wired; gates page-hash computation.
    pub(crate) enable_storage: bool,
    /// Whether a direct device-to-external-cache linker is wired.
    pub(crate) enable_external_cache_linker: bool,
    /// Whether the cache wired a host SWA pool (HiCache).
    pub(crate) has_swa_host_pool: bool,
    /// Whether tree mutations emit BlockStored/BlockRemoved events.
    pub(crate) enable_kv_cache_events: bool,
    /// If true, events use the dynamo format: namespaced block hashes and extra_key.
    pub(crate) dynamo_kv_event_format: bool,
    /// Queued placement events, drained by take_events.
    pub(crate) kv_event_queue: Vec<KvCacheEvent<K::Atom>>,
    /// Namespaced event hashes, seeded only by cache_salt; events omit extra_key.
    pub(crate) namespaced_event_hashes: HashMap<NodeId, Vec<HashDigest>>,
    /// Hit count at which a node earns a host write-through backup.
    pub(crate) write_through_threshold: i64,
    /// The per-path Mamba cap also counts host copies and frees the host
    /// copies of the states it caps (decided at HiCache init).
    pub(crate) mamba_path_cap_counts_host: bool,

    /// Per-component monotonic sources for lock-segment UUIDs.
    pub(crate) component_uuid_counters: Vec<i64>,
    /// Shared empty device-index tensor (an empty match's indices).
    pub(crate) empty_device_indices: Tensor,
    /// The single in-flight resumable insert, if suspended at a barrier.
    ongoing_insert_walk_state: Option<InsertWalkState<K>>,
    /// Window slots participating in `joint_lru`, in component registration order.
    pub(crate) joint_window_types: Vec<ComponentType>,
    /// Device window access ticks, kept only under the joint_lru policy on the unified
    /// memory pool's multi-ended allocator (`CacheInitParams::joint_lru`).
    pub(crate) joint_lru: Option<JointLRU>,
    /// The running joint eviction walk, if any.
    pub(crate) joint_walk: Option<JointEvictionWalk>,
}

impl<K: ChildKeyType> UnifiedTreeCore<K> {
    /// Adjust the component's evictable or protected count of reclaimable tokens.
    /// Counters are unchanged on error; the caller keeps backing consistent.
    /// This changes counters only; roots and device tombstones are ignored.
    pub fn adjust_component_size(
        &mut self,
        node_id: NodeId,
        component_type: ComponentType,
        delta: i64,
    ) -> Result<(), TreeCoreRuntimeError> {
        let node_idx = self.arena.resolve(node_id)?;
        if self.try_component_by_type_(component_type).is_none() {
            return Err(TreeCoreRuntimeError::ComponentNotEnabled { component_type });
        }
        let node = self.arena.node(node_idx);
        if node.is_root() || !node.has_device_value(component_type) {
            return Ok(());
        }
        let protected = node.device_lock_ref(component_type) > 0;
        let state = self.component_state_mut(component_type);
        let size = if protected {
            &mut state.protected_size
        } else {
            &mut state.evictable_size
        };
        let updated = usize::try_from(delta.unsigned_abs())
            .ok()
            .and_then(|magnitude| {
                if delta >= 0 {
                    size.checked_add(magnitude)
                } else {
                    size.checked_sub(magnitude)
                }
            })
            .ok_or(TreeCoreRuntimeError::InvalidComponentSizeDelta {
                node_id,
                component_type,
                current: *size,
                delta,
                protected,
            })?;
        *size = updated;
        Ok(())
    }

    /// Copy root-to-node paths in input order, keeping duplicates and excluding roots.
    /// An invalid node id fails the whole call.
    pub fn collect_path_info(
        &self,
        node_ids: &[NodeId],
    ) -> Result<Vec<Vec<TreePathNodeInfo>>, TreeCoreRuntimeError> {
        node_ids
            .iter()
            .map(|&node_id| {
                let mut current = self.arena.resolve(node_id)?;
                let mut path = Vec::new();
                loop {
                    let node = self.arena.node(current);
                    if node.is_root() {
                        break;
                    }
                    let parent = node.parent();
                    path.push(TreePathNodeInfo {
                        node_id: node.id,
                        parent_id: self.arena.node(parent).id,
                        path_start: 0,
                        path_end: node.key.atom_len(),
                        full_value_len: node
                            .has_device_value(FULL)
                            .then(|| node.device_value_len(FULL)),
                        num_children: node.children.len(),
                    });
                    current = parent;
                }
                path.reverse();
                let mut start = 0;
                for info in &mut path {
                    let length = info.path_end;
                    info.path_start = start;
                    start += length;
                    info.path_end = start;
                }
                Ok(path)
            })
            .collect()
    }

    /// Fresh per-component device and host LRU lists sized to `num_slots`.
    pub(crate) fn new_lru_lists(num_slots: usize) -> (Vec<UnifiedLRUList>, Vec<UnifiedLRUList>) {
        let device = (0..num_slots)
            .map(|i| UnifiedLRUList::new(ValueSlotIdx::device(ComponentType::from_idx(i))))
            .collect();
        let host = (0..num_slots)
            .map(|i| UnifiedLRUList::new(ValueSlotIdx::host(ComponentType::from_idx(i))))
            .collect();
        (device, host)
    }

    fn num_slots(&self) -> usize {
        self.components_by_type.len()
    }

    /// Whether `component_type` is one of this tree's window slots.
    pub(crate) fn is_window_slot(&self, component_type: ComponentType) -> bool {
        self.window_slots.contains(&component_type)
    }

    /// The ordinal index of `component_type` in `joint_window_types`, if tracked.
    pub(crate) fn joint_window_ordinal(&self, component_type: ComponentType) -> Option<usize> {
        self.joint_window_types
            .iter()
            .position(|&ct| ct == component_type)
    }

    /// The component's device-tier LRU list.
    pub(crate) fn device_lru_list(&self, component_type: ComponentType) -> &UnifiedLRUList {
        &self.device_lru_lists[component_type.idx()]
    }

    /// The component's device-tier LRU list, mutable.
    pub(crate) fn device_lru_list_mut(
        &mut self,
        component_type: ComponentType,
    ) -> &mut UnifiedLRUList {
        &mut self.device_lru_lists[component_type.idx()]
    }

    /// The component's host-tier LRU list.
    pub(crate) fn host_lru_list(&self, component_type: ComponentType) -> &UnifiedLRUList {
        &self.host_lru_lists[component_type.idx()]
    }

    /// The component's host-tier LRU list, mutable.
    pub(crate) fn host_lru_list_mut(
        &mut self,
        component_type: ComponentType,
    ) -> &mut UnifiedLRUList {
        &mut self.host_lru_lists[component_type.idx()]
    }

    /// The LRU list gated by the slot's lock.
    pub(crate) fn lru_list_(&self, slot: ValueSlotIdx) -> &UnifiedLRUList {
        let idx = slot.component_type().idx();
        if slot.is_host() {
            &self.host_lru_lists[idx]
        } else {
            &self.device_lru_lists[idx]
        }
    }

    /// The LRU list gated by the slot's lock, mutable.
    pub(crate) fn lru_list_mut_(&mut self, slot: ValueSlotIdx) -> &mut UnifiedLRUList {
        let idx = slot.component_type().idx();
        if slot.is_host() {
            &mut self.host_lru_lists[idx]
        } else {
            &mut self.device_lru_lists[idx]
        }
    }

    /// The component's device LRU list, mutable, paired with the arena the
    /// reset walks read.
    pub(crate) fn device_lru_list_mut_with_arena(
        &mut self,
        component_type: ComponentType,
    ) -> (&mut UnifiedLRUList, &NodeArena<K>) {
        (
            &mut self.device_lru_lists[component_type.idx()],
            &self.arena,
        )
    }

    /// The component's tree-wide bookkeeping state.
    pub(crate) fn component_state(&self, component_type: ComponentType) -> &ComponentState {
        &self.component_states[component_type.idx()]
    }

    /// The component's mutable tree-wide bookkeeping state.
    pub(crate) fn component_state_mut(
        &mut self,
        component_type: ComponentType,
    ) -> &mut ComponentState {
        &mut self.component_states[component_type.idx()]
    }

    /// The component's evictable device-token count.
    pub(crate) fn evictable_size_(&self, component_type: ComponentType) -> usize {
        self.component_state(component_type).evictable_size
    }

    /// The component's protected (locked) device-token count.
    pub(crate) fn protected_size_(&self, component_type: ComponentType) -> usize {
        self.component_state(component_type).protected_size
    }

    /// Begin the component's device-eviction bookkeeping for up to
    /// `request_cnt` tokens; panics if a walk is already in progress.
    pub(crate) fn set_evict_device_start(
        &mut self,
        component_type: ComponentType,
        request_cnt: usize,
    ) {
        let state = self.component_state_mut(component_type);
        assert!(
            !state.is_evict_device_ongoing,
            "{component_type:?} device eviction already in progress"
        );
        state.is_evict_device_ongoing = true;
        state.evict_device_request_cnt = request_cnt;
        state.evict_device_cursor = None;
        state.evict_device_pending_node = None;
        state.evict_device_pending_num_tokens = 0;
        state.evict_device_strip_only = false;
    }

    /// Finish the component's device-eviction bookkeeping; panics if no walk
    /// is in progress.
    pub(crate) fn set_evict_device_end(&mut self, component_type: ComponentType) {
        let state = self.component_state_mut(component_type);
        assert!(
            state.is_evict_device_ongoing,
            "{component_type:?} device eviction not started"
        );
        state.is_evict_device_ongoing = false;
        state.evict_device_cursor = None;
        state.evict_device_pending_node = None;
        state.evict_device_pending_num_tokens = 0;
        state.evict_device_strip_only = false;
    }

    /// Add newly evictable device tokens to the component's evictable size.
    pub(crate) fn inc_evictable_size(&mut self, component_type: ComponentType, tokens: usize) {
        self.component_state_mut(component_type).evictable_size += tokens;
    }

    /// Subtract freed device tokens from the component's evictable size.
    pub(crate) fn dec_evictable_size(&mut self, component_type: ComponentType, tokens: usize) {
        let state = self.component_state_mut(component_type);
        state.evictable_size = state.evictable_size.checked_sub(tokens).unwrap_or_else(|| {
            panic!("dec_evictable_size: {component_type:?} evictable size underflow")
        });
    }

    /// Add newly locked device tokens to the component's protected size.
    pub(crate) fn inc_protected_size(&mut self, component_type: ComponentType, tokens: usize) {
        self.component_state_mut(component_type).protected_size += tokens;
    }

    /// Subtract unlocked device tokens from the component's protected size.
    pub(crate) fn dec_protected_size(&mut self, component_type: ComponentType, tokens: usize) {
        let state = self.component_state_mut(component_type);
        state.protected_size = state.protected_size.checked_sub(tokens).unwrap_or_else(|| {
            panic!("dec_protected_size: {component_type:?} protected size underflow")
        });
    }

    fn validate_components_(component_types: &[ComponentType], page_size: usize) {
        assert!(
            !component_types.is_empty(),
            "at least one component type is required"
        );
        assert!(
            component_types.contains(&BASE_COMPONENT_TYPE),
            "the base (Full) component is required"
        );
        assert!(page_size >= 1, "page_size must be at least 1");
    }

    /// Validate the component configuration used by the public bindings.
    pub fn validate_init_params(
        params: &CacheInitParams,
        slots: &[(ComponentType, Family)],
    ) -> Result<(), String> {
        let specs: Vec<TreeSlotSpec> = slots
            .iter()
            .map(|&(component_type, family)| TreeSlotSpec {
                component_type,
                family,
                window_size: None,
                host_pool: None,
            })
            .collect();
        Self::validate_init_params_with_specs(params, &specs)
    }

    /// Validate a tree slot specification list (supporting 0, 1, or N window slots).
    pub fn validate_init_params_with_specs(
        params: &CacheInitParams,
        specs: &[TreeSlotSpec],
    ) -> Result<(), String> {
        if specs.is_empty() || specs[0].family != Family::Token {
            return Err("the first slot must belong to the token family".to_owned());
        }
        let mut seen_slots = ComponentSet::EMPTY;
        let mut token_count = 0usize;
        let mut state_count = 0usize;
        let mut window_count = 0usize;
        for spec in specs {
            if spec.component_type.idx() >= MAX_COMPONENT_TYPES {
                return Err(format!(
                    "slot id {} exceeds maximum supported component slots ({MAX_COMPONENT_TYPES})",
                    spec.component_type.idx()
                ));
            }
            if seen_slots.contains(spec.component_type) {
                return Err(format!("duplicate slot id {:?}", spec.component_type));
            }
            seen_slots.insert(spec.component_type);
            match spec.family {
                Family::Token => {
                    token_count += 1;
                    if spec.component_type != FULL {
                        return Err(format!(
                            "the native Token driver serves slot {FULL:?}, not {:?}",
                            spec.component_type
                        ));
                    }
                }
                Family::State => {
                    state_count += 1;
                    if spec.component_type != MAMBA {
                        return Err(format!(
                            "the native State driver serves slot {MAMBA:?}, not {:?}",
                            spec.component_type
                        ));
                    }
                }
                Family::Window => {
                    if spec.component_type == FULL || spec.component_type == MAMBA {
                        return Err(format!(
                            "window slot cannot use reserved slot {:?}",
                            spec.component_type
                        ));
                    }
                    if window_count == 0 && spec.component_type != SWA {
                        return Err(format!(
                            "the first window slot must be {SWA:?}, not {:?}",
                            spec.component_type
                        ));
                    }
                    if state_count > 0 {
                        return Err("window slots must precede the state slot".to_owned());
                    }
                    window_count += 1;
                    if spec
                        .window_size
                        .or(params.swa_sliding_window_size)
                        .is_none()
                    {
                        return Err("the window slot requires swa_sliding_window_size".to_owned());
                    }
                }
            }
        }
        if token_count != 1 || state_count > 1 {
            return Err("only one token slot and at most one state slot are supported".to_owned());
        }
        if state_count > 0 && params.mamba_cache_chunk_size.is_none() {
            return Err("the state slot requires mamba_cache_chunk_size".to_owned());
        }
        if params.page_size == 0 {
            return Err("page_size must be at least 1".to_owned());
        }
        let eviction_policy = params.eviction_policy.to_lowercase();
        if !matches!(
            eviction_policy.as_str(),
            "lru"
                | "lfu"
                | "fifo"
                | "mru"
                | "filo"
                | "priority"
                | "slru"
                | "tlru"
                | "joint_lru"
                | "state_cost"
        ) {
            return Err(format!(
                "Unknown eviction policy: {eviction_policy}. Supported policies: \
                 'lru', 'lfu', 'fifo', 'mru', 'filo', 'priority', 'slru', 'tlru', 'joint_lru', 'state_cost'."
            ));
        }
        if eviction_policy == "state_cost" && params.state_cost.is_none() {
            return Err("eviction policy 'state_cost' requires state_cost".to_owned());
        }
        Ok(())
    }

    /// Build a core for `slots`, each slot's id and family as the plan gives
    /// them: the family chooses the driver, the id names its slot.
    pub fn new_with_slots(params: CacheInitParams, slots: Vec<(ComponentType, Family)>) -> Self {
        let specs = slots
            .into_iter()
            .map(|(component_type, family)| TreeSlotSpec {
                component_type,
                family,
                window_size: None,
                host_pool: None,
            })
            .collect();
        Self::new_with_slot_specs(params, specs)
    }

    /// Build a core from full per-slot specifications (supports N window slots).
    pub fn new_with_slot_specs(params: CacheInitParams, specs: Vec<TreeSlotSpec>) -> Self {
        let slot_ids: Vec<ComponentType> = specs.iter().map(|s| s.component_type).collect();
        Self::validate_components_(&slot_ids, params.page_size);
        let independent_windows = specs
            .iter()
            .filter(|spec| spec.family == Family::Window)
            .count()
            > 1;
        let mut components = Vec::with_capacity(specs.len());
        for spec in &specs {
            let component: Arc<dyn TreeComponent<K> + Send + Sync> = match spec.family {
                Family::Token => Arc::new(FullComponent),
                Family::Window => {
                    let window_size = spec
                        .window_size
                        .or(params.swa_sliding_window_size)
                        .expect("the SWA component requires swa_sliding_window_size");
                    let pool_name = spec.host_pool.clone().unwrap_or(PoolName::Swa);
                    Arc::new(SwaComponent::new_for_slot(
                        spec.component_type,
                        window_size,
                        pool_name,
                        independent_windows,
                        &params,
                    ))
                }
                Family::State => Arc::new(MambaComponent::new(&params)),
            };
            assert_eq!(
                component.component_type(),
                spec.component_type,
                "the native {:?} driver serves slot {:?}",
                spec.family,
                component.component_type()
            );
            components.push(component);
        }
        Self::new_with_components_(params, components)
    }

    /// A core for `component_types`, each named slot given the family its
    /// native driver serves.
    #[cfg(test)]
    pub fn new(params: CacheInitParams, component_types: Vec<ComponentType>) -> Self {
        let slots = component_types
            .into_iter()
            .map(|slot| (slot, components::native_family(slot)))
            .collect();
        Self::new_with_slots(params, slots)
    }

    /// Construct a core from a fixed set of native component drivers.
    pub(crate) fn new_with_components_(
        params: CacheInitParams,
        components: Vec<Arc<dyn TreeComponent<K> + Send + Sync>>,
    ) -> Self {
        let component_types: Vec<_> = components.iter().map(|c| c.component_type()).collect();
        Self::validate_components_(&component_types, params.page_size);
        let num_slots = component_types
            .iter()
            .map(|ct| ct.idx() + 1)
            .max()
            .unwrap_or(0)
            .max(NUM_BASE_COMPONENT_TYPES);
        let arena = NodeArena::new(component_types, params.page_size);
        let (device_lru_lists, host_lru_lists) = Self::new_lru_lists(num_slots);
        let component_uuid_counters = (0..num_slots)
            .map(|idx| component_uuid_initial_value(ComponentType::from_idx(idx)))
            .collect();
        let joint_lru_enabled = params.joint_lru;
        let mut tree_core = UnifiedTreeCore {
            arena,
            components: Vec::new(),
            components_by_type: vec![None; num_slots],
            slot_of_family: Default::default(),
            window_slots: Vec::new(),
            independent_windows: false,
            component_states: (0..num_slots).map(|_| ComponentState::default()).collect(),
            evictable_device_leaves: NodeSet::new(),
            evictable_host_leaves: NodeSet::new(),
            full_coexisting_host_nodes: NodeSet::new(),
            mamba_host_duplicates: 0,
            ongoing_backup_leaf: None,
            write_back_coexist_reclaim_digest: 0,
            write_back_queued_count: 0,
            tracked_unbacked_tokens: None,
            device_lru_lists,
            host_lru_lists,
            full_evict_device_heap: BinaryHeap::new(),
            full_evict_host_heap: None,
            mamba_cost_heap: BinaryHeap::new(),
            mamba_cost_watermark: 0.0,
            eviction_strategy: get_eviction_strategy(
                &params.eviction_policy,
                params.slru_protected_threshold,
                params.tlru_tail_budget,
                params.tlru_float_config,
            ),
            tlru_bookkeeping: params.eviction_policy.eq_ignore_ascii_case("tlru"),
            page_size: params.page_size,
            is_write_back: params.is_write_back,
            enable_hicache: params.enable_hicache,
            is_host_memory_buffer_only: false,
            enable_storage: false,
            enable_external_cache_linker: false,
            has_swa_host_pool: params.has_swa_host_pool,
            enable_kv_cache_events: params.enable_kv_cache_events,
            dynamo_kv_event_format: params.dynamo_kv_event_format,
            kv_event_queue: Vec::new(),
            namespaced_event_hashes: HashMap::new(),
            write_through_threshold: params.write_through_threshold,
            mamba_path_cap_counts_host: false,
            component_uuid_counters,
            empty_device_indices: params.empty_device_indices,
            ongoing_insert_walk_state: None,
            joint_window_types: Vec::new(),
            joint_lru: None,
            joint_walk: None,
        };
        for component in components {
            tree_core.register_component_(component);
        }
        tree_core.independent_windows = tree_core.window_slots.len() > 1;
        if joint_lru_enabled {
            tree_core.joint_window_types = tree_core.window_slots.clone();
            tree_core.joint_lru = Some(JointLRU::new(tree_core.joint_window_types.len()));
        }
        tree_core
    }

    /// Build a core from component drivers, validated like the Python binding.
    pub fn with_components(
        params: CacheInitParams,
        components: Vec<Arc<dyn TreeComponent<K> + Send + Sync>>,
    ) -> Self {
        let slots: Vec<_> = components
            .iter()
            .map(|component| (component.component_type(), component.family()))
            .collect();
        if let Err(error) = Self::validate_init_params(&params, &slots) {
            panic!("with_components: {error}");
        }
        Self::new_with_components_(params, components)
    }

    /// Read a live slot without checking its node ID.
    pub fn node(&self, idx: NodeIdx_) -> &Node<K> {
        self.arena.node(idx)
    }

    /// The arena slot of a live node.
    pub fn resolve(&self, node_id: NodeId) -> Result<NodeIdx_, NodeAccessError> {
        self.arena.resolve(node_id)
    }

    /// Atoms per radix page.
    pub fn page_size(&self) -> usize {
        self.page_size
    }

    /// Report issued ticks, from the root's tick 1 on, and Full device evictions to `events`.
    /// Panics once a tick past the root's was issued or an observer is attached.
    pub fn set_access_events(&mut self, events: Box<dyn AccessEvents>) {
        self.arena.set_access_events(events);
    }

    /// Rebuild the root, LRUs, sizes, evictable-leaf sets, and the empty
    /// match result.
    pub fn reset(&mut self) {
        self.arena.reset();
        let num_slots = self.num_slots();
        if let Some(joint_lru) = &mut self.joint_lru {
            *joint_lru = JointLRU::new(self.joint_window_types.len());
        }
        self.component_states = (0..num_slots).map(|_| ComponentState::default()).collect();
        self.evictable_device_leaves = NodeSet::new();
        self.evictable_host_leaves = NodeSet::new();
        self.full_coexisting_host_nodes = NodeSet::new();
        self.mamba_host_duplicates = 0;
        self.ongoing_backup_leaf = None;
        self.write_back_coexist_reclaim_digest = 0;
        self.write_back_queued_count = 0;
        self.tracked_unbacked_tokens = None;
        let (device_lru_lists, host_lru_lists) = Self::new_lru_lists(num_slots);
        self.device_lru_lists = device_lru_lists;
        self.host_lru_lists = host_lru_lists;
        self.full_evict_device_heap.clear();
        self.full_evict_host_heap = None;
        self.mamba_cost_heap.clear();
        self.mamba_cost_watermark = 0.0;
        self.namespaced_event_hashes.clear();
        self.ongoing_insert_walk_state = None;
        // Like the component walks above, a suspended joint walk ends here.
        self.joint_walk = None;
    }

    /// Create a keyed, parented node not yet in its parent's child map;
    /// `creation_counter` None keeps the fresh allocation stamp.
    pub(crate) fn new_node_(
        &mut self,
        key: K,
        parent_id: NodeIdx_,
        priority: i64,
        hit_count: i64,
        creation_counter: Option<i64>,
        extra_key: Option<&str>,
    ) -> NodeIdx_ {
        let parent = self.arena.node(parent_id);
        let namespace = if parent.is_root() {
            KeyNamespace::new(extra_key, None)
        } else {
            parent.namespace.clone()
        };
        self.new_node_in_namespace_(
            key,
            parent_id,
            priority,
            hit_count,
            creation_counter,
            namespace.as_ref(),
        )
    }

    pub(crate) fn new_node_in_namespace_(
        &mut self,
        key: K,
        parent_id: NodeIdx_,
        priority: i64,
        hit_count: i64,
        creation_counter: Option<i64>,
        namespace: KeyNamespaceRef<'_>,
    ) -> NodeIdx_ {
        let new_node_id = self.arena.alloc_detached(priority);
        // New nodes retain the inserter's metadata; existing nodes keep theirs.
        let parent = self.arena.node(parent_id);
        let ns = if parent.is_root() {
            namespace.to_owned()
        } else {
            parent
                .namespace
                .with_request_cache_salt(namespace.request_cache_salt())
        };
        let new_node = self.arena.node_mut(new_node_id);
        new_node.key = key;
        new_node.parent = Some(parent_id);
        new_node.namespace = ns;
        new_node.hit_count = hit_count;
        if let Some(creation_counter) = creation_counter {
            new_node.creation_counter = creation_counter;
        }
        new_node_id
    }

    /// Mint the next lock-segment UUID for a component.
    pub(crate) fn next_component_uuid_(&mut self, component_type: ComponentType) -> i64 {
        let counter = &mut self.component_uuid_counters[component_type.idx()];
        *counter += 1;
        *counter
    }

    /// Bump the reference count on a node's component locks. Components in
    /// `skip_lock_components` are left untaken; the receipt records the anchor
    /// node and the skipped set so the paired release mirrors them.
    pub fn inc_lock_ref(
        &mut self,
        node_id: NodeId,
        skip_lock_components: ComponentSet,
    ) -> Result<IncLockRefResult, NodeAccessError> {
        let node_idx = self.arena.resolve(node_id)?;
        let mut result = IncLockRefResult {
            node_id: Some(self.arena.node(node_idx).id),
            skipped_lock_components: skip_lock_components,
            ..Default::default()
        };
        for i in 0..self.components.len() {
            let component = Arc::clone(&self.components[i]);
            if skip_lock_components.contains(component.component_type()) {
                continue;
            }
            result = component
                .acquire_component_lock(self, node_idx, result, /* lock_host = */ false);
        }
        self.update_evictable_leaf_sets_(node_idx);
        Ok(result)
    }

    /// Pin only the FULL device values on a node's root path.
    pub fn inc_full_pin(&mut self, node_id: NodeId) -> Result<(), NodeAccessError> {
        let node_idx = self.arena.resolve(node_id)?;
        let full = self.component_by_type_(FULL);
        full.acquire_component_lock(
            self,
            node_idx,
            IncLockRefResult::default(),
            /* lock_host = */ false,
        );
        self.update_evictable_leaf_sets_(node_idx);
        Ok(())
    }

    /// Release a FULL-only root-path pin.
    pub fn dec_full_pin(&mut self, node_id: NodeId) -> Result<(), NodeAccessError> {
        let node_idx = self.arena.resolve(node_id)?;
        let full = self.component_by_type_(FULL);
        full.release_component_lock(
            self,
            node_idx,
            &DecLockRefParams::default(),
            /* lock_host = */ false,
        );
        self.update_evictable_leaf_sets_(node_idx);
        Ok(())
    }

    /// A receipt releases only the node its acquire returned; a mispaired or
    /// unanchored one would silently release (or steal) another holder's segment.
    fn assert_receipt_anchor_(&self, node_idx: NodeIdx_, params: &DecLockRefParams) {
        let node_handle = self.arena.node(node_idx).id;
        assert!(
            params.node_id == Some(node_handle),
            "lock receipt anchored on node {:?} released on node {node_handle}",
            params.node_id
        );
    }

    /// Release each component this receipt acquired. Auxiliaries go first so
    /// Full, whose walk refreshes leaf membership on every node it unlocks,
    /// sees their final refs; the auxiliary walks also refresh the nodes they
    /// unlock, so the order is not load-bearing for the sets.
    fn release_components_(
        &mut self,
        node_idx: NodeIdx_,
        params: &DecLockRefParams,
        lock_host: bool,
        skip_swa_and_below: bool,
    ) {
        let swa_priority = if skip_swa_and_below {
            self.slot_of_family(Family::Window)
                .and_then(|window| self.try_component_by_type_(window))
                .map(|swa| swa.eviction_priority(/* is_leaf = */ false))
        } else {
            None
        };
        for i in (0..self.components.len()).rev() {
            let component = Arc::clone(&self.components[i]);
            let ct = component.component_type();
            if params.skipped_lock_components.contains(ct) {
                continue;
            }
            if let Some(swa_priority) = swa_priority
                && (Some(ct) == self.slot_of_family(Family::Window)
                    || component.eviction_priority(/* is_leaf = */ false) < swa_priority)
            {
                continue;
            }
            component.release_component_lock(self, node_idx, params, lock_host);
        }
    }

    /// Decrease the reference count on a node's component locks. The receipt
    /// is required: a release must replay its acquire's evidence. After an SWA
    /// early release (`dec_swa_lock_only`), `skip_swa` leaves SWA and the
    /// lower-priority components it already dropped alone.
    pub fn dec_lock_ref(
        &mut self,
        node_id: NodeId,
        params: &DecLockRefParams,
        skip_swa: bool,
    ) -> Result<DecLockRefResult, NodeAccessError> {
        let node_idx = self.arena.resolve(node_id)?;
        self.assert_receipt_anchor_(node_idx, params);
        self.release_components_(node_idx, params, /* lock_host = */ false, skip_swa);
        self.update_evictable_leaf_sets_(node_idx);
        // TODO: delta is not aggregated from components; no caller uses it yet.
        Ok(DecLockRefResult::default())
    }

    /// Release one window's lock without releasing other components.
    pub fn dec_window_lock_only(
        &mut self,
        node_id: NodeId,
        component_type: ComponentType,
        params: &DecLockRefParams,
        device_frees: &mut DeviceFrees,
        host_frees: &mut HashMap<ComponentType, Vec<Tensor>>,
        cache_actions: &mut CacheActions,
    ) -> Result<(), NodeAccessError> {
        let node_idx = self.arena.resolve(node_id)?;
        self.assert_receipt_anchor_(node_idx, params);
        if self.arena.node(node_idx).is_root()
            || params.skipped_lock_components.contains(component_type)
        {
            return Ok(());
        }
        self.component_by_type_(component_type).release_window_lock(
            self,
            node_idx,
            params,
            device_frees,
            host_frees,
            cache_actions,
        );
        Ok(())
    }

    /// Release locks of components ranking below the windows (e.g. Mamba) once
    /// every window has released its own early; returns the released components.
    pub fn dec_locks_below_windows(
        &mut self,
        node_id: NodeId,
        params: &DecLockRefParams,
    ) -> Result<Vec<ComponentType>, NodeAccessError> {
        let node_idx = self.arena.resolve(node_id)?;
        self.assert_receipt_anchor_(node_idx, params);
        let Some(window) = self
            .slot_of_family(Family::Window)
            .and_then(|slot| self.try_component_by_type_(slot))
        else {
            return Ok(Vec::new());
        };
        if self.arena.node(node_idx).is_root() {
            return Ok(Vec::new());
        }
        let window_priority = window.eviction_priority(/* is_leaf = */ false);
        let mut released = Vec::new();
        for i in (0..self.components.len()).rev() {
            let component = Arc::clone(&self.components[i]);
            let ct = component.component_type();
            if params.skipped_lock_components.contains(ct) {
                continue;
            }
            if component.eviction_priority(/* is_leaf = */ false) < window_priority {
                component
                    .release_component_lock(self, node_idx, params, /* lock_host = */ false);
                released.push(ct);
            }
        }
        Ok(released)
    }

    /// Early-release the SWA portion of a request's tree lock, plus any
    /// strictly-lower-priority locks (e.g. Mamba) co-located on the node.
    pub fn dec_swa_lock_only(
        &mut self,
        node_id: NodeId,
        params: &DecLockRefParams,
        device_frees: &mut DeviceFrees,
        host_frees: &mut HashMap<ComponentType, Vec<Tensor>>,
        cache_actions: &mut CacheActions,
    ) -> Result<(), NodeAccessError> {
        let node_idx = self.arena.resolve(node_id)?;
        self.assert_receipt_anchor_(node_idx, params);
        let Some(swa) = self
            .slot_of_family(Family::Window)
            .and_then(|window| self.try_component_by_type_(window))
        else {
            return Ok(());
        };
        swa.release_window_lock(
            self,
            node_idx,
            params,
            device_frees,
            host_frees,
            cache_actions,
        );

        // Drop strictly-lower-priority locks co-located on the node, skipping
        // any the paired inc never took.
        let swa_priority = swa.eviction_priority(/* is_leaf = */ false);
        for i in (0..self.components.len()).rev() {
            let component = Arc::clone(&self.components[i]);
            if params
                .skipped_lock_components
                .contains(component.component_type())
            {
                continue;
            }
            if component.eviction_priority(/* is_leaf = */ false) < swa_priority {
                component
                    .release_component_lock(self, node_idx, params, /* lock_host = */ false);
            }
        }
        Ok(())
    }

    /// Evict shallow Mamba device checkpoints beyond the per-path cap on the
    /// tail's root path; the mamba component drives the walk.
    pub fn evict_excess_path_states(
        &mut self,
        tail_node_id: NodeId,
    ) -> Result<EvictionStepResult, NodeAccessError> {
        let tail_node_id = self.arena.resolve(tail_node_id)?;
        let mut result = EvictionStepResult::default();
        let component = self.component_by_type_(self.family_slot_(Family::State));
        component.evict_excess_path_states(
            self,
            tail_node_id,
            &mut result.device_frees,
            &mut result.host_frees,
            &mut result.cache_actions,
        );
        Ok(result)
    }

    /// Bump the reference count on a node's host-side component locks.
    pub fn inc_host_lock_ref(
        &mut self,
        node_id: NodeId,
    ) -> Result<IncLockRefResult, NodeAccessError> {
        let node_idx = self.arena.resolve(node_id)?;
        let mut result = IncLockRefResult {
            node_id: Some(self.arena.node(node_idx).id),
            ..Default::default()
        };
        for i in 0..self.components.len() {
            let component = Arc::clone(&self.components[i]);
            result = component
                .acquire_component_lock(self, node_idx, result, /* lock_host = */ true);
        }
        self.update_evictable_leaf_sets_(node_idx);
        Ok(result)
    }

    /// Decrease the reference count on a node's host-side component locks.
    /// The receipt is required, as for `dec_lock_ref`.
    pub fn dec_host_lock_ref(
        &mut self,
        node_id: NodeId,
        params: &DecLockRefParams,
    ) -> Result<DecLockRefResult, NodeAccessError> {
        let node_idx = self.arena.resolve(node_id)?;
        self.assert_receipt_anchor_(node_idx, params);
        self.release_components_(node_idx, params, /* lock_host = */ true, false);
        self.update_evictable_leaf_sets_(node_idx);
        Ok(DecLockRefResult::default())
    }

    /// Match a key; returns the device prefix length + boundary NodeIds.
    pub fn match_prefix(&mut self, params: &MatchPrefixParams<'_, K>) -> MatchResult {
        if params.key.query_len() < self.page_size {
            return self.empty_match_result();
        }
        let (mut validators, mut device_validators) = self.create_match_validators_();
        self.match_prefix_with_validators_(params, &mut validators, &mut device_validators)
    }

    /// Run a scan with tree-local validators that may borrow per-match state.
    pub(crate) fn match_prefix_with_validators_(
        &mut self,
        params: &MatchPrefixParams<'_, K>,
        validators: &mut [MatchValidator<'_, K>],
        device_validators: &mut [MatchValidator<'_, K>],
    ) -> MatchResult {
        let aligned_key_len = params.key.query_len() / self.page_size * self.page_size;
        if aligned_key_len == 0 {
            return self.empty_match_result();
        }
        // The walk reads only [0, aligned_key_len); the ragged tail never enters.
        let key = params.key;

        let root_id = self.arena.root();
        let (
            value,
            best_match_node_id,
            best_match_device_node_id,
            best_match_device_value_len,
            full_kv_hit_length,
            last_visited_node_id,
            action,
        ) = self.match_prefix_helper_(
            root_id,
            params.namespace,
            key,
            aligned_key_len,
            validators,
            device_validators,
        );
        self.match_post_processor_(
            params,
            root_id,
            value,
            best_match_node_id,
            best_match_device_node_id,
            best_match_device_value_len,
            full_kv_hit_length,
            last_visited_node_id,
            action,
        )
    }

    /// Read-only FULL-device match, independent of auxiliary components.
    /// Returns the request match and the complete root-path length pinned by
    /// the deepest node; they differ when the key ends inside that node.
    pub fn match_full_device_prefix(
        &self,
        key: &dyn KeyQuery<K>,
        namespace: KeyNamespaceRef<'_>,
    ) -> (usize, NodeId, usize) {
        let aligned_key_len = key.query_len() / self.page_size * self.page_size;
        let mut node_id = self.arena.root();
        let mut offset = 0;
        let mut pinned_len = 0;
        while offset < aligned_key_len {
            let Some(child_id) = self.arena.child_on_page_in_namespace(
                node_id,
                namespace,
                key.query_page(offset, self.page_size).as_ref(),
            ) else {
                break;
            };
            let child = self.arena.node(child_id);
            if !child.has_device_value(FULL) {
                break;
            }
            let prefix_len = key.common_prefix_len(offset, &child.key, self.page_size);
            if prefix_len == 0 {
                break;
            }
            offset += prefix_len;
            pinned_len += child.device_value_len(FULL);
            node_id = child_id;
            if prefix_len < child.key.atom_len() {
                break;
            }
        }
        (offset, self.arena.node(node_id).id, pinned_len)
    }

    /// Build default validators in component order, without borrowing the core.
    pub(crate) fn create_match_validators_<'a>(
        &self,
    ) -> (Vec<MatchValidator<'a, K>>, Vec<MatchValidator<'a, K>>) {
        let separate_device_match = self.enable_hicache;
        let mut validators: Vec<MatchValidator<'a, K>> = Vec::with_capacity(self.components.len());
        let mut device_validators: Vec<MatchValidator<'a, K>> = if separate_device_match {
            Vec::with_capacity(self.components.len())
        } else {
            Vec::new()
        };
        for i in 0..self.components.len() {
            let component = Arc::clone(&self.components[i]);
            if separate_device_match {
                validators.push(
                    component.create_match_validator(self, /* match_device_only = */ false),
                );
                device_validators
                    .push(component.create_match_validator(self, /* match_device_only = */ true));
            } else {
                validators
                    .push(component.create_match_validator(self, /* match_device_only = */ true));
            }
        }

        (validators, device_validators)
    }

    /// Walk the tree for `key`; returns matched value chunks, the best match,
    /// the best device-resident match, its device value length, and any split action.
    pub(crate) fn match_prefix_helper_(
        &mut self,
        root_id: NodeIdx_,
        namespace: KeyNamespaceRef<'_>,
        key: &dyn KeyQuery<K>,
        aligned_key_len: usize,
        validators: &mut [MatchValidator<'_, K>],
        device_validators: &mut [MatchValidator<'_, K>],
    ) -> (
        Vec<Tensor>,
        NodeIdx_,
        NodeIdx_,
        usize,
        usize,
        Option<NodeId>,
        Option<UpdatePendingBackupOnNodeSplit>,
    ) {
        // Non-HiCache mode has only device-resident matches, so the scheduler
        // device anchor follows the best match. In HiCache mode, host-backed
        // nodes can also match, so we separately track the best device-resident
        // match for scheduler prefix indices and locking.
        let mut node_id = root_id;
        // Walk cursor: atoms of `key` already matched.
        let mut offset = 0;
        let mut value: Vec<Tensor> = Vec::new();
        let mut best_match_node_id = node_id;
        let mut best_match_device_node_id = node_id;
        let mut best_match_device_value_len = 0;
        let mut full_kv_hit_length = 0;
        let mut action: Option<UpdatePendingBackupOnNodeSplit> = None;
        let separate_device_match = self.enable_hicache;

        fn update_best_if_valid<K: ChildKeyType>(
            tree: &UnifiedTreeCore<K>,
            node_id: NodeIdx_,
            value_len: usize,
            separate_device_match: bool,
            validators: &mut [MatchValidator<'_, K>],
            device_validators: &mut [MatchValidator<'_, K>],
            best_match_node_id: &mut NodeIdx_,
            best_match_device_node_id: &mut NodeIdx_,
            best_match_device_value_len: &mut usize,
        ) {
            // Every validator observes every node (stateful validators need the full walk).
            let matched = validators
                .iter_mut()
                .fold(true, |acc, validator| validator(tree, node_id) & acc);
            if matched {
                *best_match_node_id = node_id;
            }
            if !separate_device_match {
                if matched {
                    *best_match_device_value_len = value_len;
                    *best_match_device_node_id = node_id;
                }
                return;
            }
            if device_validators
                .iter_mut()
                .fold(true, |acc, validator| validator(tree, node_id) & acc)
            {
                *best_match_device_value_len = value_len;
                *best_match_device_node_id = node_id;
            }
        }

        while offset < aligned_key_len {
            let Some(child_id) = self.arena.child_on_page_in_namespace(
                node_id,
                namespace,
                key.query_page(offset, self.page_size).as_ref(),
            ) else {
                break;
            };
            let child = self.arena.node(child_id);
            // HiCache: a dead node (evicted and not backuped) stops the traversal.
            if child.evicted() && !child.backuped() {
                break;
            }
            let prefix_len = key.common_prefix_len(offset, &child.key, self.page_size);
            full_kv_hit_length += prefix_len;
            if prefix_len < child.key.atom_len() {
                let (split_node_id, split_action) = self.split_node_(child_id, prefix_len);
                node_id = split_node_id;
                action = split_action;
                let node = self.arena.node(node_id);
                if !node.evicted() {
                    value.push(node.device_value(FULL).shallow_clone());
                }
                update_best_if_valid(
                    self,
                    node_id,
                    value.len(),
                    separate_device_match,
                    validators,
                    device_validators,
                    &mut best_match_node_id,
                    &mut best_match_device_node_id,
                    &mut best_match_device_value_len,
                );
                break;
            }

            if !child.evicted() {
                value.push(child.device_value(FULL).shallow_clone());
            }
            node_id = child_id;
            update_best_if_valid(
                self,
                node_id,
                value.len(),
                separate_device_match,
                validators,
                device_validators,
                &mut best_match_node_id,
                &mut best_match_device_node_id,
                &mut best_match_device_value_len,
            );
            offset += prefix_len;
        }

        let last_visited_node_id = (node_id != root_id).then(|| self.arena.node(node_id).id);
        (
            value,
            best_match_node_id,
            best_match_device_node_id,
            best_match_device_value_len,
            full_kv_hit_length,
            last_visited_node_id,
            action,
        )
    }

    fn device_prefix_covered_by_match_(
        &self,
        best_match_node_id: NodeIdx_,
    ) -> Option<(NodeIdx_, usize)> {
        let host_only = self
            .components
            .iter()
            .any(|component| component.host_only_checkpoint_counts_as_device());
        if !self.enable_hicache || !host_only || self.arena.node(best_match_node_id).is_root() {
            return None;
        }
        let mut path = Vec::new();
        let mut cur = best_match_node_id;
        loop {
            let node = self.arena.node(cur);
            if node.is_root() {
                break;
            }
            path.push(cur);
            cur = node.parent();
        }
        path.reverse();

        let mut validators = Vec::new();
        for i in 0..self.components.len() {
            if self.components[i].component_type() == MAMBA {
                continue;
            }
            let component = Arc::clone(&self.components[i]);
            validators.push(component.create_match_validator(self, /* match_device_only = */ true));
        }

        let mut device_node = self.arena.root();
        let mut device_len = 0usize;
        let mut running_len = 0usize;
        for id in path {
            let node = self.arena.node(id);
            if node.evicted() || !node.has_device_value(FULL) {
                break;
            }
            running_len += node.device_value_len(FULL);
            let ok = validators
                .iter_mut()
                .fold(true, |acc, validator| validator(self, id) && acc);
            if ok {
                device_node = id;
                device_len = running_len;
            }
        }
        Some((device_node, device_len))
    }

    /// Assemble the MatchResult from the walk outputs.
    pub(crate) fn match_post_processor_(
        &mut self,
        params: &MatchPrefixParams<'_, K>,
        root_id: NodeIdx_,
        value: Vec<Tensor>,
        best_match_node_id: NodeIdx_,
        best_match_device_node_id: NodeIdx_,
        best_match_device_value_len: usize,
        full_kv_hit_length: usize,
        last_visited_node_id: Option<NodeId>,
        action: Option<UpdatePendingBackupOnNodeSplit>,
    ) -> MatchResult {
        for i in 0..self.components.len() {
            // Full uses last_access ticks, not LRU.
            if self.components[i].component_type() == BASE_COMPONENT_TYPE {
                continue;
            }
            let component = Arc::clone(&self.components[i]);
            component.refresh_lru(self, LRURefreshPhase::MatchEnd, best_match_node_id);
        }

        // Re-stamp the matched path with fresh ticks, newest leaf-ward.
        let mut path = Vec::new();
        let mut cur = Some(best_match_node_id);
        while let Some(id) = cur {
            path.push(id);
            cur = self.arena.node(id).try_parent();
        }
        let newest_tick = self
            .arena
            .get_and_batch_bump_access_counter(path.len() as i64);
        for (i, id) in path.iter().enumerate() {
            self.arena.node_mut(*id).last_access_counter = newest_tick - i as i64;
        }

        // last_host_node will be used as the starting node for the subsequent
        // `prefetch_from_storage` flow. We directly use best_match_node here,
        // because best_match_node represents the node where all components
        // have reached consensus on both device & host availability.
        let last_host_node_id = if self.enable_hicache {
            best_match_node_id
        } else {
            best_match_device_node_id
        };

        let walk_device_prefix_len = value[..best_match_device_value_len]
            .iter()
            .map(|chunk| chunk.size()[0] as usize)
            .sum();
        // The mamba state at best_match covers the whole prefix ending there.
        // GPU Full pages in front of that checkpoint are device hits even when
        // those nodes do not hold their own mamba value. The anchor still stops
        // at the first evicted page, so backed-up pages stay a host hit.
        let (best_match_device_node_id, device_prefix_len) =
            match self.device_prefix_covered_by_match_(best_match_node_id) {
                Some((node_id, len)) if len > walk_device_prefix_len => (node_id, len),
                _ => (best_match_device_node_id, walk_device_prefix_len),
            };
        let mut result = MatchResult {
            device_prefix_len,
            last_device_node_id: self.arena.node(best_match_device_node_id).id,
            last_host_node_id: self.arena.node(last_host_node_id).id,
            best_match_node_id: self.arena.node(best_match_node_id).id,
            last_visited_node_id,
            full_device_match_len: None,
            host_hit_length: 0,
            mamba_host_hit_length: 0,
            mamba_branching_seqlen: None,
            swa_host_hit_length: 0,
            window_host_hit_lengths: HashMap::new(),
            swa_branching_seqlen: None,
            full_kv_hit_length,
            cache_actions: Vec::new(),
        };
        for i in 0..self.components.len() {
            let component = Arc::clone(&self.components[i]);
            result = component.finalize_match_result_in_tree_core(
                self,
                result,
                best_match_device_node_id,
                best_match_node_id,
                params,
                &value,
                best_match_device_value_len,
            );
        }
        result.cache_actions = action
            .into_iter()
            .map(|action| Box::new(action) as Box<dyn CacheAction>)
            .collect();
        result
    }

    /// An empty match: no device prefix, every boundary anchored at the root.
    pub fn empty_match_result(&self) -> MatchResult {
        let root_id = self.arena.node(self.arena.root()).id;
        MatchResult {
            device_prefix_len: 0,
            last_device_node_id: root_id,
            last_host_node_id: root_id,
            best_match_node_id: root_id,
            last_visited_node_id: None,
            full_device_match_len: None,
            host_hit_length: 0,
            swa_host_hit_length: 0,
            window_host_hit_lengths: HashMap::new(),
            swa_branching_seqlen: None,
            full_kv_hit_length: 0,
            mamba_host_hit_length: 0,
            mamba_branching_seqlen: None,
            cache_actions: Vec::new(),
        }
    }

    /// Whether the node's FULL device value has been evicted.
    pub fn is_full_device_evicted(&self, node_id: NodeId) -> Result<bool, NodeAccessError> {
        let node_id = self.arena.resolve(node_id)?;
        Ok(self.arena.node(node_id).evicted())
    }

    /// Concatenate FULL device values from ``from_node`` up to (exclusive)
    /// ``until_node``, in root order; empty tensor if the path is empty.
    pub fn collect_full_device_indices(
        &self,
        from_node_id: NodeId,
        until_node_id: NodeId,
    ) -> Result<Tensor, NodeAccessError> {
        let from_node_id = self.arena.resolve(from_node_id)?;
        let until_node_id = self.arena.resolve(until_node_id)?;
        let mut prefix_chunks: Vec<Tensor> = Vec::new();
        let mut node_id = from_node_id;
        while node_id != until_node_id {
            let node = self.arena.node(node_id);
            prefix_chunks.push(node.device_value(FULL).shallow_clone());
            node_id = node.parent();
        }
        if prefix_chunks.is_empty() {
            return Ok(self.empty_device_indices.shallow_clone());
        }
        prefix_chunks.reverse();
        Ok(Tensor::cat(&prefix_chunks, 0))
    }

    /// Refresh a node's access tick and component LRU positions.
    pub(crate) fn touch_node_(&mut self, node_id: NodeIdx_) {
        let tick = self.arena.get_and_bump_access_counter();
        let node = self.arena.node_mut(node_id);
        node.last_access_counter = tick;
        if node.is_root() {
            return;
        }
        for i in 0..self.components.len() {
            // Full uses leaf sets, not LRU.
            if self.components[i].component_type() == BASE_COMPONENT_TYPE {
                continue;
            }
            let component = Arc::clone(&self.components[i]);
            component.refresh_lru(self, LRURefreshPhase::Walkdown, node_id);
        }
    }

    /// Increment hit count; check whether a write backup should be fired.
    pub(crate) fn inc_hit_count_and_check_(&mut self, node_id: NodeIdx_) -> bool {
        let node = self.arena.node_mut(node_id);
        if node.evicted() {
            return false;
        }
        if self.is_write_back {
            return false;
        }
        node.hit_count += 1;

        if self.enable_external_cache_linker {
            return Self::needs_external_linker_offload_(node)
                && node.hit_count >= self.write_through_threshold;
        }

        self.enable_hicache && !node.backuped() && node.hit_count >= self.write_through_threshold
    }

    /// Insert device values to the tree per the provided key.
    pub fn insert(&mut self, params: &InsertParams<'_, K>) -> InsertResult {
        self.try_insert(params)
            .unwrap_or_else(|error| panic!("{error}"))
    }

    /// Fallible variant of [`Self::insert`].
    pub fn try_insert(
        &mut self,
        params: &InsertParams<'_, K>,
    ) -> Result<InsertResult, TreeCoreRuntimeError> {
        // Single-shot pump over the resumable walk: run every step inline and
        // fold the step actions into the result for the caller to apply.
        let mut actions: CacheActions = Vec::new();
        let mut step = self.try_begin_insert(params)?;
        loop {
            actions.append(&mut step.actions);
            if let Some(mut result) = step.result {
                result.cache_actions = actions;
                return Ok(result);
            }
            step = self.try_resume_insert()?;
        }
    }

    /// Start the insert, running to its first barrier or completion.
    pub fn begin_insert(&mut self, params: &InsertParams<'_, K>) -> InsertStepResult {
        self.try_begin_insert(params)
            .unwrap_or_else(|error| panic!("{error}"))
    }

    /// Fallible variant of [`Self::begin_insert`].
    pub fn try_begin_insert(
        &mut self,
        params: &InsertParams<'_, K>,
    ) -> Result<InsertStepResult, TreeCoreRuntimeError> {
        if self.ongoing_insert_walk_state.is_some() {
            return Err(TreeCoreRuntimeError::ConcurrentInsertWalk);
        }
        match self.start_insert_walk_(params) {
            InsertWalkStart::Complete(result) => Ok(InsertStepResult {
                actions: Vec::new(),
                result: Some(result),
            }),
            InsertWalkStart::Walk(state) => {
                self.ongoing_insert_walk_state = Some(state);
                self.try_resume_insert()
            }
        }
    }

    /// Initialize a caller-owned walk; its owner enforces single-flight inserts.
    pub(crate) fn start_insert_walk_(
        &mut self,
        params: &InsertParams<'_, K>,
    ) -> InsertWalkStart<K> {
        let aligned_key_len = params.key.query_len() / self.page_size * self.page_size;
        if aligned_key_len == 0 {
            // An empty insert still touches the root.
            let root_id = self.arena.root();
            self.touch_node_(root_id);
            {
                let node = self.arena.node_mut(root_id);
                node.priority = node.priority.max(params.priority);
            }
            return InsertWalkStart::Complete(InsertResult {
                prefix_len: 0,
                total_len: 0,
                last_device_node_id: Some(self.arena.node(root_id).id),
                inserted_host_node: None,
                host_insert_dropped: false,
                rotation_tail_declined: false,
                mamba_exist: true,
                swa_branch_inserted: false,
                adopted_ranges: None,
                cache_actions: Vec::new(),
            });
        }
        let root_id = self.arena.root();
        self.touch_node_(root_id);
        {
            let node = self.arena.node_mut(root_id);
            node.priority = node.priority.max(params.priority);
        }
        if let Some(rotation_base) = params.rotation_base
            && let Some((prefix_len, node_id)) =
                self.rotation_conflict_(params, aligned_key_len, rotation_base)
        {
            return InsertWalkStart::Complete(InsertResult {
                prefix_len,
                last_device_node_id: Some(self.arena.node(node_id).id),
                rotation_tail_declined: true,
                adopted_ranges: params.track_adopted_ranges.then(HashMap::new),
                ..InsertResult::default()
            });
        }
        // The walk reads only [0, aligned_key_len); the ragged tail never enters.
        InsertWalkStart::Walk(InsertWalkState {
            phase: InsertPhase::Walk,
            node_id: root_id,
            overlap_node_id: None,
            overlap_prefix_len: 0,
            key: params.key.owned_prefix(aligned_key_len),
            aligned_key_len,
            value: params.value.narrow(0, 0, aligned_key_len as i64),
            namespace: params.namespace.to_owned(),
            session_id: params.session_id.map(Arc::from),
            rotation_base: params.rotation_base,
            prev_prefix_len: params.prev_prefix_len,
            swa_evicted_seqlen: params.swa_evicted_seqlen,
            window_evicted_seqlens: params.window_evicted_seqlens.clone(),
            swa_branching_seqlen: params.swa_branching_seqlen,
            mamba_value: params.mamba_value.as_ref().map(Tensor::shallow_clone),
            mamba_host_value: params.mamba_host_value.as_ref().map(Tensor::shallow_clone),
            allow_missing_mamba: params.allow_missing_mamba,
            inserted_len: params.inserted_len,
            priority: params.priority,
            track_adopted_ranges: params.track_adopted_ranges,
            total_prefix_length: 0,
            is_new_leaf: false,
            target_node_id: None,
            result: Some(InsertResult {
                adopted_ranges: params.track_adopted_ranges.then(HashMap::new),
                ..InsertResult::default()
            }),
            pending_actions: Vec::new(),
            backup_chain_tail: None,
        })
    }

    /// Check the matched chain before insert can restore, repoint, split, or
    /// free any incoming pages. A mixed rotation would invalidate the cyclic
    /// page-owner mapping used by logical-page KV sharding.
    fn rotation_conflict_(
        &self,
        params: &InsertParams<'_, K>,
        aligned_key_len: usize,
        rotation_base: i64,
    ) -> Option<(usize, NodeIdx_)> {
        let mut node_id = self.arena.root();
        let mut matched = 0;
        while matched < aligned_key_len {
            let Some(child_id) = self.arena.child_on_page_in_namespace(
                node_id,
                params.namespace,
                &params.key.query_page(matched, self.page_size),
            ) else {
                break;
            };
            let child = self.arena.node(child_id);
            let prefix_len = params
                .key
                .common_prefix_len(matched, &child.key, self.page_size)
                .min(aligned_key_len - matched);
            node_id = child_id;
            matched += prefix_len;
            if prefix_len < child.key.atom_len() {
                break;
            }
        }
        let node = self.arena.node(node_id);
        (!node.is_root() && node.rotation_base != Some(rotation_base)).then_some((matched, node_id))
    }

    /// Continue the suspended insert after its step actions were executed.
    pub fn resume_insert(&mut self) -> InsertStepResult {
        self.try_resume_insert()
            .unwrap_or_else(|error| panic!("{error}"))
    }

    /// Fallible variant of [`Self::resume_insert`].
    pub fn try_resume_insert(&mut self) -> Result<InsertStepResult, TreeCoreRuntimeError> {
        let mut state = self
            .ongoing_insert_walk_state
            .take()
            .ok_or(TreeCoreRuntimeError::NoInFlightInsert)?;
        match self.advance_insert_walk_(&mut state, false) {
            InsertWalkProgress::Complete => Ok(state.finish()),
            InsertWalkProgress::Actions => {
                let actions = std::mem::take(&mut state.pending_actions);
                self.ongoing_insert_walk_state = Some(state);
                Ok(InsertStepResult {
                    actions,
                    result: None,
                })
            }
            InsertWalkProgress::Overlap => unreachable!("ordinary overlap runs inline"),
        }
    }

    /// Whether an insert walk is suspended at a barrier.
    pub fn has_ongoing_insert(&self) -> bool {
        self.ongoing_insert_walk_state.is_some()
    }

    /// Finish the insert (idempotent); returns still-pending actions to drain.
    pub fn end_insert(&mut self) -> CacheActions {
        self.ongoing_insert_walk_state
            .take()
            .map(|state| state.pending_actions)
            .unwrap_or_default()
    }

    /// Advance a supplied walk, optionally stopping before overlap claims.
    pub(crate) fn advance_insert_walk_(
        &mut self,
        state: &mut InsertWalkState<K>,
        pause_at_overlap: bool,
    ) -> InsertWalkProgress {
        loop {
            let flushed_len = state.pending_actions.len();
            match state.phase {
                InsertPhase::Walk => self.insert_walk_step_(state),
                InsertPhase::Overlap => {}
                InsertPhase::Commit => self.insert_commit_step_(state),
                InsertPhase::Tail => {
                    self.insert_tail_step_(state);
                    return InsertWalkProgress::Complete;
                }
            }
            // The ordinary path completes overlap in the same iteration as WALK.
            if state.phase == InsertPhase::Overlap {
                if pause_at_overlap {
                    return InsertWalkProgress::Overlap;
                }
                self.insert_overlap_step_(state);
            }
            if state.has_barrier_actions_since(flushed_len) {
                return InsertWalkProgress::Actions;
            }
        }
    }

    /// Process one walked node, appending its barrier actions to the state.
    fn insert_walk_step_(&mut self, state: &mut InsertWalkState<K>) {
        // Walk cursor: atoms of `key` already matched (also the running prefix length).
        let cursor = state.total_prefix_length;
        let child_id = if cursor < state.aligned_key_len {
            self.arena.child_on_page_in_namespace(
                state.node_id,
                state.namespace.as_ref(),
                state.key.page_at(cursor, self.page_size),
            )
        } else {
            None
        };
        let Some(child_id) = child_id else {
            state.phase = InsertPhase::Commit;
            return;
        };
        let mut node_id = child_id;
        // Under joint_lru an access to only the prefix keeps the suffix's recency.
        let suffix_tick = self
            .joint_lru
            .is_some()
            .then(|| self.arena.node(node_id).last_access_counter);
        self.touch_node_(node_id);
        let node = self.arena.node(node_id);
        let prefix_len = state.key.match_len(cursor, &node.key, self.page_size);
        if prefix_len < node.key.atom_len() {
            let (split_node_id, action) = self.split_node_(node_id, prefix_len);
            if let Some(tick) = suffix_tick {
                self.arena.node_mut(node_id).last_access_counter = tick;
            }
            node_id = split_node_id;
            if let Some(action) = action {
                state.pending_actions.push(Box::new(action));
            }
        }
        {
            let node = self.arena.node_mut(node_id);
            node.priority = node.priority.max(state.priority);
        }

        if !self.arena.node(node_id).evicted() {
            state.overlap_node_id = Some(node_id);
            state.overlap_prefix_len = prefix_len;
            state.phase = InsertPhase::Overlap;
            return;
        }
        let params = InsertParams {
            rotation_base: state.rotation_base,
            key: &state.key,
            namespace: state.namespace.as_ref(),
            session_id: state.session_id.as_deref(),
            value: state.value.shallow_clone(),
            prev_prefix_len: state.prev_prefix_len,
            swa_evicted_seqlen: state.swa_evicted_seqlen,
            window_evicted_seqlens: state.window_evicted_seqlens.clone(),
            swa_branching_seqlen: state.swa_branching_seqlen,
            mamba_value: state.mamba_value.as_ref().map(Tensor::shallow_clone),
            mamba_host_value: state.mamba_host_value.as_ref().map(Tensor::shallow_clone),
            allow_missing_mamba: state.allow_missing_mamba,
            inserted_len: state.inserted_len,
            priority: state.priority,
            track_adopted_ranges: state.track_adopted_ranges,
        };
        self.unevict_node_on_insert_(
            node_id,
            &state.value.narrow(0, cursor as i64, prefix_len as i64),
            state.session_id.as_deref(),
        );
        state
            .result
            .as_mut()
            .expect("insert result exists during the walk")
            .record_adopted_range(BASE_COMPONENT_TYPE, cursor, cursor + prefix_len);
        // FULL was restored from the request's fresh KV. Aux
        // components (e.g. SWA) may still hold tombstones and need
        // to rebuild their value from the same slice.
        for i in 0..self.components.len() {
            if self.components[i].component_type() == BASE_COMPONENT_TYPE {
                continue;
            }
            let component = Arc::clone(&self.components[i]);
            component.recover_after_unevict(
                self,
                node_id,
                prefix_len,
                cursor,
                &params,
                state
                    .result
                    .as_mut()
                    .expect("insert result exists during the walk"),
                &mut state.pending_actions,
            );
        }
        self.finish_insert_walk_node_(state, node_id, prefix_len);
    }

    pub(crate) fn insert_overlap_step_(&mut self, state: &mut InsertWalkState<K>) {
        let node_id = state.overlap_node_id.expect("overlap node exists");
        let prefix_len = state.overlap_prefix_len;
        let cursor = state.total_prefix_length;
        let params = InsertParams {
            rotation_base: state.rotation_base,
            key: &state.key,
            namespace: state.namespace.as_ref(),
            session_id: state.session_id.as_deref(),
            value: state.value.shallow_clone(),
            prev_prefix_len: state.prev_prefix_len,
            swa_evicted_seqlen: state.swa_evicted_seqlen,
            window_evicted_seqlens: state.window_evicted_seqlens.clone(),
            swa_branching_seqlen: state.swa_branching_seqlen,
            mamba_value: state.mamba_value.as_ref().map(Tensor::shallow_clone),
            mamba_host_value: state.mamba_host_value.as_ref().map(Tensor::shallow_clone),
            allow_missing_mamba: state.allow_missing_mamba,
            inserted_len: state.inserted_len,
            priority: state.priority,
            track_adopted_ranges: state.track_adopted_ranges,
        };
        let value_slice = state.value.narrow(0, cursor as i64, prefix_len as i64);
        let mut consumed_from = prefix_len;
        // Let each component claim ownership of overlapping KV slots.
        for i in 0..self.components.len() {
            let component = Arc::clone(&self.components[i]);
            let comp_consumed_from = component.update_component_on_insert_overlap(
                self,
                node_id,
                prefix_len,
                cursor,
                value_slice.shallow_clone(),
                &params,
                state
                    .result
                    .as_mut()
                    .expect("insert result exists during the walk"),
                &mut state.pending_actions,
            );
            consumed_from = consumed_from.min(comp_consumed_from);
        }

        let dup_start = state.prev_prefix_len.saturating_sub(cursor);
        if dup_start < consumed_from && self.independent_windows {
            // Each window component released its duplicate slices or rehomed them.
            state.pending_actions.push(Box::new(FreeDeviceKVFullOnly {
                indices: vec![value_slice.narrow(
                    0,
                    dup_start as i64,
                    (consumed_from - dup_start) as i64,
                )],
                tree_owned: false,
            }));
        } else if dup_start < consumed_from {
            // The duplicate slice may straddle this request's own eviction
            // floor; below it only the full side is still ours to release.
            let dup_len = consumed_from - dup_start;
            let evicted_seqlen =
                self.slot_of_family(Family::Window)
                    .map_or(state.swa_evicted_seqlen, |ct| {
                        state
                            .window_evicted_seqlens
                            .as_ref()
                            .map_or(state.swa_evicted_seqlen, |m| {
                                m.get(&ct).copied().unwrap_or(0)
                            })
                    });
            let swa_already_freed = evicted_seqlen
                .saturating_sub(cursor + dup_start)
                .min(dup_len);
            if swa_already_freed > 0 {
                state.pending_actions.push(Box::new(FreeDeviceKVFullOnly {
                    indices: vec![value_slice.narrow(
                        0,
                        dup_start as i64,
                        swa_already_freed as i64,
                    )],
                    tree_owned: false,
                }));
            }
            if swa_already_freed < dup_len {
                let start = dup_start + swa_already_freed;
                // The duplicates are the request's own pages, allocated under
                // the insert's rotation base.
                let rotation_phase = state
                    .rotation_base
                    .map(|base| base + ((cursor + start) / self.page_size) as i64);
                state.pending_actions.push(Box::new(FreeDeviceKV {
                    indices: vec![DeviceFree {
                        value: value_slice.narrow(
                            0,
                            start as i64,
                            (dup_len - swa_already_freed) as i64,
                        ),
                        rotation_phase,
                    }],
                }));
            }
        }
        state.overlap_node_id = None;
        state.phase = InsertPhase::Walk;
        self.finish_insert_walk_node_(state, node_id, prefix_len);
    }

    fn finish_insert_walk_node_(
        &mut self,
        state: &mut InsertWalkState<K>,
        node_id: NodeIdx_,
        prefix_len: usize,
    ) {
        // Nodes this request already inserted were counted back then.
        let node_end = state.total_prefix_length + prefix_len;
        if node_end > state.inserted_len && self.inc_hit_count_and_check_(node_id) {
            let backup = self.insert_backup_action_(state, node_id);
            state.pending_actions.push(Box::new(backup));
        }
        state.node_id = node_id;
        state.total_prefix_length += prefix_len;
    }

    /// Create the tail leaf and run the component commit hooks.
    fn insert_commit_step_(&mut self, state: &mut InsertWalkState<K>) {
        // Create new leaf for remaining suffix. A leaf survives on its Full
        // value alone; auxiliary components (SWA, Mamba) may legitimately hold
        // only a tombstone for this span (e.g. the whole leaf is outside the SWA
        // window). Materialize it anyway so the Full KV stays cacheable.
        let target_node_id = if state.total_prefix_length < state.aligned_key_len {
            state.is_new_leaf = true;
            state
                .result
                .as_mut()
                .expect("insert result exists during commit")
                .record_adopted_range(
                    BASE_COMPONENT_TYPE,
                    state.total_prefix_length,
                    state.aligned_key_len,
                );
            // a cold leaf takes the walk's key; partial hits still copy their suffix
            let leaf_key = if state.total_prefix_length == 0 {
                std::mem::take(&mut state.key)
            } else {
                K::from(
                    state.key.as_ref()[state.total_prefix_length..state.aligned_key_len].to_vec(),
                )
            };
            let leaf_value = state.value.narrow(
                0,
                state.total_prefix_length as i64,
                (state.aligned_key_len - state.total_prefix_length) as i64,
            );
            let new_node_id = self.add_new_node_in_namespace_(
                state.node_id,
                leaf_key,
                &leaf_value,
                state.priority,
                state.namespace.as_ref(),
                state.session_id.as_deref(),
            );
            self.arena.node_mut(new_node_id).rotation_base = state.rotation_base;
            new_node_id
        } else {
            state.node_id
        };
        state.target_node_id = Some(target_node_id);

        // Finalize: let each component attach its data to the target node.
        // e.g. Mamba attaches mamba_value to the leaf node
        // All hooks run before their emitted actions execute; an action failure
        // fail-stops the process, so partial-commit state is never observed.
        let result = state
            .result
            .as_mut()
            .expect("insert result exists during commit");
        result.prefix_len = state.total_prefix_length;
        result.last_device_node_id = Some(self.arena.node(target_node_id).id);
        let params = InsertCommitParams {
            aligned_key_len: state.aligned_key_len,
            swa_evicted_seqlen: state.swa_evicted_seqlen,
            window_evicted_seqlens: state.window_evicted_seqlens.as_ref(),
            swa_branching_seqlen: state.swa_branching_seqlen,
            mamba_value: state.mamba_value.as_ref(),
            mamba_host_value: state.mamba_host_value.as_ref(),
            allow_missing_mamba: state.allow_missing_mamba,
        };
        for i in 0..self.components.len() {
            let component = Arc::clone(&self.components[i]);
            component.commit_insert_component_data(
                self,
                target_node_id,
                state.is_new_leaf,
                &params,
                result,
                &mut state.pending_actions,
            );
        }
        state.phase = InsertPhase::Tail;
    }

    /// Whether an auxiliary component has new device data missing from Host.
    fn needs_incremental_component_backup_(&self, node_id: NodeIdx_) -> bool {
        self.components.iter().any(|component| {
            let component_type = component.component_type();
            component_type != BASE_COMPONENT_TYPE
                && component.needs_incremental_backup(self, node_id)
        })
    }

    /// Check whether the insert target needs a Host backup.
    fn should_backup_after_insert_(
        &mut self,
        state: &InsertWalkState<K>,
        target_node_id: NodeIdx_,
    ) -> bool {
        if self.is_write_back {
            return false;
        }
        if state.is_new_leaf {
            // The new leaf runs to the end of the aligned key.
            return state.aligned_key_len > state.inserted_len
                && self.inc_hit_count_and_check_(target_node_id);
        }

        let node = self.arena.node(target_node_id);
        self.enable_hicache
            && node.backuped()
            && node.write_through_pending_id.is_none()
            && self.needs_incremental_component_backup_(target_node_id)
    }

    /// Refresh the LRUs and append the insert backup: a new-leaf write-through,
    /// or an SWA window publish on an existing backed node.
    fn insert_tail_step_(&mut self, state: &mut InsertWalkState<K>) {
        let target_node_id = state
            .target_node_id
            .expect("the commit step sets the target");
        if !self.arena.node(target_node_id).is_root() {
            for i in 0..self.components.len() {
                // Full uses leaf sets, not LRU.
                if self.components[i].component_type() == BASE_COMPONENT_TYPE {
                    continue;
                }
                let component = Arc::clone(&self.components[i]);
                component.refresh_lru(self, LRURefreshPhase::InsertEnd, target_node_id);
            }
        }

        if self.should_backup_after_insert_(state, target_node_id) {
            let backup = self.insert_backup_action_(state, target_node_id);
            state.pending_actions.push(Box::new(backup));
        }
    }

    /// Split `child` at `split_len` and return the new prefix and a split action the caller applies; resolve `child` from its `NodeId` right before the call, and never split during a suspended insert or an open eviction walk.
    pub fn split_node_(
        &mut self,
        child_id: NodeIdx_,
        split_len: usize,
    ) -> (NodeIdx_, Option<UpdatePendingBackupOnNodeSplit>) {
        assert!(
            split_len > 0 && split_len.is_multiple_of(self.page_size),
            "split_node_: split_len {split_len} must be a nonzero page multiple"
        );
        let page_size = self.page_size;

        // The new node takes the child's prefix, link position, and stats.
        let child = self.arena.node(child_id);
        assert!(
            !child.write_back_queued,
            "splitting node {child_id} while it is queued for a write-back demote"
        );
        let parent_id = child.parent();
        let child_namespace = child.namespace.clone();
        let child_external_cache_stored = child.external_cache_stored;
        let child_rotation_base = child.rotation_base;
        let child_tlru_history_len = child.tlru_history_len;
        let (key_head, key_tail) = child.key.split_at(split_len);
        // key_head keeps the original key's first page, which keys the parent's child map.
        let parent_map_key = key_head.child_key(page_size);
        let new_node_id = self.new_node_in_namespace_(
            key_head,
            parent_id,
            child.priority,
            child.hit_count,
            Some(child.creation_counter),
            child_namespace.as_ref(),
        );
        self.arena.node_mut(new_node_id).children.insert(
            (child_namespace.clone(), key_tail.child_key(page_size)),
            child_id,
        );
        self.arena.node_mut(new_node_id).external_cache_stored = child_external_cache_stored;
        self.arena.node_mut(new_node_id).rotation_base = child_rotation_base;
        if self.tlru_bookkeeping {
            // Splitting preserves the suffix's depth and branch history.
            let prefix_len = self
                .arena
                .node(parent_id)
                .tlru_cached_prefix_len
                .checked_add(split_len)
                .expect("T-LRU path length overflow");
            let prefix = self.arena.node_mut(new_node_id);
            prefix.tlru_cached_prefix_len = prefix_len;
            prefix.tlru_history_len = child_tlru_history_len;
        }

        let child = self.arena.node_mut(child_id);
        child.parent = Some(new_node_id);
        child.key = key_tail;
        let (new_node_hash, child_hash) =
            crate::node::split_node_hash_value(child.hash_value.take(), split_len, self.page_size);
        child.hash_value = child_hash;
        self.arena.node_mut(new_node_id).hash_value = new_node_hash;
        let child_handle = self.arena.node(child_id).id;
        if let Some(mut parent_event_hashes) = self.namespaced_event_hashes.remove(&child_handle) {
            let child_event_hashes = parent_event_hashes.split_off(split_len / self.page_size);
            parent_event_hashes.shrink_to_fit();
            let new_node_handle = self.arena.node(new_node_id).id;
            self.namespaced_event_hashes
                .insert(new_node_handle, parent_event_hashes);
            self.namespaced_event_hashes
                .insert(child_handle, child_event_hashes);
        }

        for i in 0..self.components.len() {
            let component = Arc::clone(&self.components[i]);
            component.redistribute_on_node_split(self, new_node_id, child_id);
        }
        let replaced = self
            .arena
            .insert_child_edge(parent_id, parent_map_key, new_node_id);
        assert_eq!(
            replaced,
            Some(child_id),
            "split_node_: the parent's page entry must map to the split child"
        );

        // Preserve the load-back pin across a split.
        self.arena.node_mut(new_node_id).load_back_pending_id =
            self.arena.node(child_id).load_back_pending_id;

        let ack_id = self.arena.node(child_id).write_through_pending_id;
        if let Some(ack_id) = ack_id {
            self.arena.node_mut(new_node_id).write_through_pending_id = Some(ack_id);
        }
        // Buffer-only writes are tracked by the cache rather than a node ack.
        let action = if ack_id.is_some() || self.is_host_memory_buffer_only {
            Some(UpdatePendingBackupOnNodeSplit {
                ack_id,
                old_node_id: self.arena.node(child_id).id,
                new_node_id: self.arena.node(new_node_id).id,
                new_child_node_id: self.arena.node(child_id).id,
            })
        } else {
            None
        };

        // A split does not access the suffix; keep both fragments at its old position.
        self.for_each_component_lru_(
            new_node_id,
            &mut |lru, node_id| lru.insert_after(child_id, node_id),
            EvictLayer::Device,
            /* skip_existing = */ true,
        );
        // A split moves no data, so each window fragment keeps the suffix's access.
        if let Some(joint_lru) = &mut self.joint_lru {
            for (window_idx, &window) in self.joint_window_types.iter().enumerate() {
                if self.device_lru_lists[window.idx()].in_list(Some(new_node_id)) {
                    let tick = joint_lru
                        .window_tick(window_idx, child_id)
                        .expect("a device window entry has an access tick");
                    joint_lru.set_window_tick(window_idx, new_node_id, tick);
                }
            }
        }
        // Other policies count the suffix as just accessed; under joint_lru it
        // keeps its Full recency too.
        if self.joint_lru.is_none() {
            let tick = self.arena.get_and_bump_access_counter();
            self.arena.node_mut(child_id).last_access_counter = tick;
        }

        self.update_evictable_leaf_sets_(new_node_id);
        self.update_evictable_leaf_sets_(child_id);
        self.update_full_coexisting_host_tracking_(new_node_id);
        (new_node_id, action)
    }

    /// Record a new tail's depth and raise ancestor history without shrinking
    /// it on eviction. Only T-LRU needs this O(path nodes) worst-case walk.
    fn set_tlru_lens_and_raise_history_(&mut self, node_id: NodeIdx_, parent_id: NodeIdx_) {
        if !self.tlru_bookkeeping {
            return;
        }
        let depth = self
            .arena
            .node(parent_id)
            .tlru_cached_prefix_len
            .checked_add(self.arena.node(node_id).key.atom_len())
            .expect("T-LRU path length overflow");
        let node = self.arena.node_mut(node_id);
        node.tlru_cached_prefix_len = depth;
        node.tlru_history_len = node.tlru_history_len.max(depth);
        let mut ancestor = Some(parent_id);
        while let Some(ancestor_id) = ancestor {
            let node = self.arena.node_mut(ancestor_id);
            if node.tlru_history_len >= depth {
                break;
            }
            node.tlru_history_len = depth;
            ancestor = node.try_parent();
        }
    }

    /// Create a leaf holding `value` under `parent`.
    pub(crate) fn add_new_node_(
        &mut self,
        parent_id: NodeIdx_,
        key: K,
        value: &Tensor,
        priority: i64,
        extra_key: Option<&str>,
    ) -> NodeIdx_ {
        let parent = self.arena.node(parent_id);
        let namespace = if parent.is_root() {
            KeyNamespace::new(extra_key, None)
        } else {
            parent.namespace.clone()
        };
        self.add_new_node_in_namespace_(
            parent_id,
            key,
            value,
            priority,
            namespace.as_ref(),
            /* session_id = */ None,
        )
    }

    pub(crate) fn add_new_node_in_namespace_(
        &mut self,
        parent_id: NodeIdx_,
        key: K,
        value: &Tensor,
        priority: i64,
        namespace: KeyNamespaceRef<'_>,
        session_id: Option<&str>,
    ) -> NodeIdx_ {
        let page_size = self.page_size;
        let child_map_key = key.child_key(page_size);
        let new_node_id = self.new_node_in_namespace_(
            key, parent_id, priority, /* hit_count = */ 0, /* creation_counter = */ None,
            namespace,
        );
        self.arena.set_device_value(new_node_id, FULL, value.copy());
        self.set_tlru_lens_and_raise_history_(new_node_id, parent_id);
        let displaced = self
            .arena
            .insert_child_edge(parent_id, child_map_key, new_node_id);
        assert!(
            displaced.is_none(),
            "add_new_node_: parent {parent_id} already has a child on the new node's page"
        );
        let tokens = self.component_reclaimable_value_len_(new_node_id, FULL);
        self.inc_evictable_size(FULL, tokens);
        if self.enable_storage || self.enable_external_cache_linker {
            let hash_values = self.arena.compute_node_hash_values(new_node_id, page_size);
            self.arena.node_mut(new_node_id).hash_value = Some(hash_values);
        }

        self.update_evictable_leaf_sets_(new_node_id);
        self.update_evictable_leaf_sets_(parent_id);
        self.record_store_event_(new_node_id, StorageMedium::Gpu, session_id);
        new_node_id
    }

    /// Restore an evicted node's Full device value from fresh KV indices
    /// during insert.
    pub(crate) fn unevict_node_on_insert_(
        &mut self,
        node_id: NodeIdx_,
        fresh_value: &Tensor,
        session_id: Option<&str>,
    ) {
        self.arena
            .set_device_value(node_id, FULL, fresh_value.copy());
        let tokens = self.component_reclaimable_value_len_(node_id, FULL);
        // A value materialized under lock is protected; the last release
        // moves it to evictable.
        if self.arena.device_lock_ref(node_id, FULL) > 0 {
            self.inc_protected_size(FULL, tokens);
        } else {
            self.inc_evictable_size(FULL, tokens);
        }
        self.update_evictable_leaf_sets_(node_id);
        self.update_full_coexisting_host_tracking_(node_id);
        if let Some(parent_id) = self.arena.node(node_id).try_parent() {
            self.update_evictable_leaf_sets_(parent_id);
        }
        self.record_store_event_(node_id, StorageMedium::Gpu, session_id);
    }

    /// Update both device and host leaf sets for a node.
    pub(crate) fn update_evictable_leaf_sets_(&mut self, node_id: NodeIdx_) {
        let node = self.arena.node(node_id);
        let is_evictable_device_leaf = self.is_evictable_device_leaf_(node);
        let is_evictable_host_leaf = self.is_evictable_host_leaf_(node);
        if is_evictable_device_leaf {
            self.evictable_device_leaves.add(node_id);
        } else {
            self.evictable_device_leaves.discard(node_id);
        }
        if is_evictable_host_leaf {
            if !self.evictable_host_leaves.contains(node_id) {
                self.evictable_host_leaves.add(node_id);
                if let Some(heap) = self.full_evict_host_heap.as_mut() {
                    let key = self
                        .eviction_strategy
                        .get_priority(self.arena.node(node_id));
                    heap.push(Reverse((key, node_id)));
                }
            }
        } else {
            self.evictable_host_leaves.discard(node_id);
        }
    }

    /// Refresh Full's lazily maintained device/host coexistence registry.
    pub(crate) fn update_full_coexisting_host_tracking_(&mut self, node_id: NodeIdx_) {
        if self.is_settled_full_coexisting_host_node_(self.arena.node(node_id)) {
            self.full_coexisting_host_nodes.add(node_id);
        } else {
            self.full_coexisting_host_nodes.discard(node_id);
        }
    }

    fn is_settled_full_coexisting_host_node_(&self, node: &Node<K>) -> bool {
        !node.is_root()
            && node.has_device_value(FULL)
            && node.has_host_value(FULL)
            && self.is_full_host_value_settled_(node)
            && !node.is_load_back_pending()
    }

    /// No in-flight copy writes the node's Full host value (a queued SWA
    /// window backup marks ancestors but writes only their SWA slots).
    fn is_full_host_value_settled_(&self, node: &Node<K>) -> bool {
        !node.write_back_queued
            && (node.write_through_pending_id.is_none() || self.is_round_write_pending_(node))
    }

    /// Apply lru_op to each aux component's LRU that has data on this node.
    /// If skip_existing=True, skip components already in the target LRU list.
    pub(crate) fn for_each_component_lru_(
        &mut self,
        node_id: NodeIdx_,
        lru_op: &mut dyn FnMut(&mut UnifiedLRUList, NodeIdx_),
        target: EvictLayer,
        skip_existing: bool,
    ) {
        assert!(
            target != EvictLayer::All,
            "for_each_component_lru_: EvictLayer::All is not a single layer"
        );
        for i in 0..self.components.len() {
            let ct = self.components[i].component_type();
            // Full uses leaf sets, not LRU.
            if ct == BASE_COMPONENT_TYPE {
                continue;
            }
            let node = self.arena.node(node_id);
            let slot = if target == EvictLayer::Host {
                ValueSlotIdx::host(ct)
            } else {
                ValueSlotIdx::device(ct)
            };
            if !node.has_value_(slot) {
                continue;
            }
            let lru = self.lru_list_mut_(slot);
            if skip_existing && lru.in_list(Some(node_id)) {
                continue;
            }
            lru_op(lru, node_id);
        }
    }

    /// Register a component driver into the ordered fan-out list and the
    /// by-type lookup slot; rejects duplicate slot ids and duplicate non-window families.
    pub(crate) fn register_component_(
        &mut self,
        component: Arc<dyn TreeComponent<K> + Send + Sync>,
    ) {
        let component_type = component.component_type();
        let slot = &mut self.components_by_type[component_type.idx()];
        assert!(
            slot.is_none(),
            "duplicate component type {component_type:?}"
        );
        *slot = Some(Arc::clone(&component));
        let family = component.family();
        if family == Family::Window {
            if self.slot_of_family[family.idx()].is_none() {
                self.slot_of_family[family.idx()] = Some(component_type);
            }
            self.window_slots.push(component_type);
        } else {
            assert!(
                self.slot_of_family[family.idx()].is_none(),
                "a second {family:?} slot ({component_type:?}); the native core keeps one per non-window family"
            );
            self.slot_of_family[family.idx()] = Some(component_type);
        }
        self.components.push(component);
    }

    /// The tree's slot of `family`, if it has one.
    pub(crate) fn slot_of_family(&self, family: Family) -> Option<ComponentType> {
        self.slot_of_family[family.idx()]
    }

    /// The tree's slot of `family`; panics when it has none.
    fn family_slot_(&self, family: Family) -> ComponentType {
        self.slot_of_family(family)
            .unwrap_or_else(|| panic!("the tree has no {family:?} slot"))
    }

    /// Panics if the component is not enabled, matching the python KeyError.
    fn assert_component_enabled_(&self, component_type: ComponentType) {
        let _ = self.component_by_type_(component_type);
    }

    /// The component driver for `component_type`; panics if not enabled.
    fn component_by_type_(
        &self,
        component_type: ComponentType,
    ) -> Arc<dyn TreeComponent<K> + Send + Sync> {
        self.try_component_by_type_(component_type)
            .unwrap_or_else(|| panic!("{component_type:?} component is not enabled"))
    }

    /// Consult the configured driver, including when a wrapper reuses a base component.
    pub(crate) fn component_reclaimable_value_len_(
        &self,
        node_id: NodeIdx_,
        component_type: ComponentType,
    ) -> usize {
        self.components_by_type[component_type.idx()]
            .as_ref()
            .unwrap_or_else(|| panic!("{component_type:?} component is not enabled"))
            .reclaimable_value_len(self.arena.node(node_id))
    }

    /// The component driver for `component_type`, or None when not enabled.
    fn try_component_by_type_(
        &self,
        component_type: ComponentType,
    ) -> Option<Arc<dyn TreeComponent<K> + Send + Sync>> {
        // Cloning the Arc hands out an owned driver, leaving the registry unborrowed.
        self.components_by_type
            .get(component_type.idx())
            .and_then(|slot| slot.clone())
    }

    /// Begin a component's device-eviction walk for up to request_cnt tokens.
    pub fn evict_device_start(&mut self, component_type: ComponentType, request_cnt: usize) {
        self.component_by_type_(component_type)
            .evict_device_start(self, request_cnt);
    }

    /// Advance one component eviction step and report whether it progressed.
    pub fn evict_device_next_node(
        &mut self,
        component_type: ComponentType,
        baseline: &HashMap<ComponentType, usize>,
    ) -> (Option<NodeId>, EvictionStepResult) {
        assert!(
            self.component_state(component_type)
                .evict_device_pending_node
                .is_none(),
            "finish the pending internal {component_type:?} eviction before advancing"
        );
        let mut tracker = baseline.clone();
        // The walk gates on the walked component's entry, so seed it.
        tracker.entry(component_type).or_insert(0);
        let mut result = EvictionStepResult::default();
        assert!(self.tracked_unbacked_tokens.is_none());
        self.tracked_unbacked_tokens = Some(0);
        let node_id = self
            .component_by_type_(component_type)
            .evict_device_next_node(
                self,
                &mut tracker,
                &mut result.device_frees,
                &mut result.host_frees,
                &mut result.cache_actions,
            );
        result.unbacked_tokens = self.tracked_unbacked_tokens.take().unwrap();
        let state = self.component_state(component_type);
        if Some(component_type) == self.slot_of_family(Family::State) {
            result.mamba_backup_node_id = state.evict_device_pending_node;
        } else if self.is_window_slot(component_type) {
            result.swa_backup_node_id = state.evict_device_pending_node;
            result.swa_backup_num_tokens = state.evict_device_pending_num_tokens;
        }
        for (ct, total) in tracker {
            let delta = total - baseline.get(&ct).copied().unwrap_or(0);
            if delta > 0 {
                result.tracker.insert(ct, delta);
            }
        }
        (node_id.map(|idx| self.arena.node(idx).id), result)
    }

    /// Finish an internal Mamba eviction after the controller has attempted
    /// and acknowledged its host backup. A failed backup still drops the
    /// state so an imminent device allocation can make progress.
    pub fn finish_mamba_state_eviction(&mut self, node_id: NodeId) -> EvictionStepResult {
        self.finish_internal_component_eviction_(self.family_slot_(Family::State), node_id)
    }

    /// Finish an internal SWA eviction after its best-effort host backup.
    pub fn finish_swa_state_eviction(&mut self, node_id: NodeId) -> EvictionStepResult {
        self.finish_internal_component_eviction_(self.family_slot_(Family::Window), node_id)
    }

    /// Finish an internal window-slot eviction for an explicit window component.
    pub fn finish_swa_state_eviction_for(
        &mut self,
        component_type: ComponentType,
        node_id: NodeId,
    ) -> EvictionStepResult {
        self.finish_internal_component_eviction_(component_type, node_id)
    }

    fn finish_internal_component_eviction_(
        &mut self,
        component_type: ComponentType,
        node_id: NodeId,
    ) -> EvictionStepResult {
        let state = self.component_state_mut(component_type);
        assert!(
            state.is_evict_device_ongoing,
            "{component_type:?} device eviction not started"
        );
        assert_eq!(
            state.evict_device_pending_node,
            Some(node_id),
            "no matching pending internal {component_type:?} eviction"
        );
        state.evict_device_pending_node = None;
        state.evict_device_pending_num_tokens = 0;
        let mut result = EvictionStepResult::default();
        // Host eviction or a caller's intervening mutation may have removed
        // the node, pinned its state, or changed the component's LRU.
        let Ok(node_idx) = self.arena.resolve(node_id) else {
            return result;
        };
        let is_state = Some(component_type) == self.slot_of_family(Family::State);
        let node = self.arena.node(node_idx);
        // Own-component locks protect DMA sources; another component's
        // transfer may mark this node without using its restored state.
        // Match the Mamba walk's load-back guard. SWA can be independently
        // evicted outside a pending Full load-back's restored SWA window.
        if !node.has_device_value(component_type)
            || self.arena.device_lock_ref(node_idx, component_type) > 0
            || (is_state && node.is_load_back_pending())
            || !self.device_lru_list(component_type).in_list(Some(node_idx))
        {
            return result;
        }
        if (self.evictable_device_leaves.contains(node_idx)
            && !self.component_state(component_type).evict_device_strip_only)
            || (is_state && !node.has_device_value(FULL))
        {
            // Re-select through the ordinary walk if the victim's shape has
            // changed; an internal-state finish must never demote Full KV.
            self.component_state_mut(component_type).evict_device_cursor = Some(node_idx);
            return result;
        }
        assert!(self.tracked_unbacked_tokens.is_none());
        self.tracked_unbacked_tokens = Some(0);
        self.evict_component_and_detach_lru_(
            node_idx,
            component_type,
            &mut result.device_frees,
            &mut result.host_frees,
            &mut result.cache_actions,
            EvictLayer::Device,
            Some(&mut result.tracker),
        );
        self.cascade_evict_(
            node_idx,
            component_type,
            &mut result.tracker,
            &mut result.device_frees,
            &mut result.host_frees,
            &mut result.cache_actions,
            EvictLayer::Device,
        );
        result.unbacked_tokens = self.tracked_unbacked_tokens.take().unwrap();
        result
    }

    /// Finish a component's device-eviction walk.
    pub fn evict_device_end(&mut self, component_type: ComponentType) {
        assert_eq!(
            self.write_back_queued_count, 0,
            "a device-eviction walk ended with queued write-back victims not demoted"
        );
        self.ongoing_backup_leaf = None;
        self.component_by_type_(component_type)
            .evict_device_end(self);
    }

    /// Begin a joint Full/Window eviction walk over one heap of eligible Full leaves
    /// and all tracked window entries, ordered by their access ticks.
    pub fn start_joint_eviction(&mut self) {
        assert!(
            self.joint_walk.is_none(),
            "joint eviction already in progress"
        );
        assert!(
            self.joint_lru.is_some(),
            "joint eviction needs a joint_lru tree"
        );
        let windows = self.joint_window_types.clone();
        // Window victims evict through each window's walk without collapsing Full leaves.
        for &window in &windows {
            self.evict_device_start(window, usize::MAX);
            self.component_state_mut(window).evict_device_strip_only = true;
        }
        let mut heap = BinaryHeap::new();
        for idx in self.evictable_device_leaves.iter() {
            let rank = self.arena.node(idx).id;
            heap.push(Reverse(self.joint_eviction_entry_(idx, FULL, rank)));
        }
        // Equal window ticks (a split's fragments) keep that window's LRU order.
        for &window in &windows {
            let mut cursor = self.device_lru_list(window).get_lru_no_lock(&self.arena);
            let mut rank = 0;
            while let Some(idx) = cursor {
                heap.push(Reverse(self.joint_eviction_entry_(idx, window, rank)));
                rank += 1;
                cursor = self
                    .device_lru_list(window)
                    .get_prev_no_lock(idx, &self.arena);
            }
        }
        self.joint_walk = Some(JointEvictionWalk {
            heap,
            last_full_parent: None,
        });
    }

    fn component_order_(&self, component_type: ComponentType) -> usize {
        self.components
            .iter()
            .position(|c| c.component_type() == component_type)
            .expect("component must be registered")
    }

    fn joint_eviction_entry_(
        &self,
        idx: NodeIdx_,
        component_type: ComponentType,
        rank: usize,
    ) -> JointEvictionEntry {
        let tick = if component_type == FULL {
            self.arena.node(idx).last_access_counter
        } else {
            let window_idx = self
                .joint_window_ordinal(component_type)
                .expect("window component must be tracked by joint_lru");
            self.joint_lru
                .as_ref()
                .expect("joint eviction needs a joint_lru tree")
                .window_tick(window_idx, idx)
                .expect("a device window entry has an access tick")
        };
        (tick, self.component_order_(component_type), rank, idx)
    }

    /// Pop the oldest still-eligible entry. A window victim becomes that window walk's
    /// cursor; a Full victim is a device leaf for the caller to evict.
    pub fn next_joint_eviction_victim(&mut self) -> Option<(ComponentType, NodeId)> {
        let walk = self
            .joint_walk
            .as_mut()
            .expect("joint eviction not started");
        if let Some(parent) = walk.last_full_parent.take()
            && self.evictable_device_leaves.contains(parent)
        {
            let rank = self.arena.node(parent).id;
            let entry = self.joint_eviction_entry_(parent, FULL, rank);
            self.joint_walk_mut_().heap.push(Reverse(entry));
        }
        loop {
            let Reverse((_, slot_order, _, idx)) = self.joint_walk_mut_().heap.pop()?;
            let ct = self.components[slot_order].component_type();
            if ct == FULL {
                if self.evictable_device_leaves.contains(idx) {
                    let node = self.arena.node(idx);
                    let (parent, node_id) = (node.try_parent(), node.id);
                    self.joint_walk_mut_().last_full_parent = parent;
                    return Some((FULL, node_id));
                }
            // A cascade or an earlier step may have removed this window entry.
            } else if self.device_lru_list(ct).in_list(Some(idx))
                && self.arena.device_lock_ref(idx, ct) == 0
            {
                self.component_state_mut(ct).evict_device_cursor = Some(idx);
                return Some((ct, self.arena.node(idx).id));
            }
        }
    }

    fn joint_walk_mut_(&mut self) -> &mut JointEvictionWalk {
        self.joint_walk
            .as_mut()
            .expect("joint eviction not started")
    }

    /// End the joint eviction walk and all window walks.
    pub fn end_joint_eviction(&mut self) {
        assert!(self.joint_walk.is_some(), "joint eviction not started");
        let windows = self.joint_window_types.clone();
        for window in windows {
            self.evict_device_end(window);
        }
        self.joint_walk = None;
    }

    /// See `UnifiedTreeCoreInterface.mark_write_back_queued`.
    pub fn mark_write_back_queued(
        &mut self,
        node_id: NodeId,
        copied: Vec<NodeId>,
    ) -> Result<usize, NodeAccessError> {
        let node_idx = self.arena.resolve(node_id)?;
        let copied = copied
            .into_iter()
            .map(|copied_id| self.arena.resolve(copied_id))
            .collect::<Result<Vec<_>, _>>()?;
        let node = self.arena.node_mut(node_idx);
        assert!(
            !node.write_back_queued && node.has_device_value(FULL),
            "node {node_id} is not a device-resident victim to queue"
        );
        node.write_back_queued = true;
        self.write_back_queued_count += 1;
        let device_len = self.component_reclaimable_value_len_(node_idx, FULL);
        if !copied.is_empty() {
            for covered in copied.into_iter().filter(|&covered| covered != node_idx) {
                self.update_full_coexisting_host_tracking_(covered);
            }
            self.full_coexisting_host_nodes.add(node_idx);
        }
        Ok(device_len)
    }

    /// Evict one device leaf (demote if backuped, delete if write-through);
    /// for a write-back node with Full KV or component state missing from
    /// host, return the BackupKV for the cache to execute and then demote,
    /// else None.
    pub fn evict_device_leaf(
        &mut self,
        node_id: NodeId,
        is_write_back: bool,
    ) -> Result<(Option<BackupKV>, EvictionStepResult), NodeAccessError> {
        let node_id = self.arena.resolve(node_id)?;
        let mut result = EvictionStepResult::default();
        {
            let node = self.arena.node(node_id);
            assert!(
                self.is_evictable_device_leaf_(node)
                    || self.is_evictable_after_queued_children_(node),
                "node {node_id} is not a D-leaf"
            );
            // Only the running walk's own copies may be in flight; a covered
            // node joins with a copy of its own, since demoting it would free
            // slots the pending copy reads.
            assert!(
                node.write_through_pending_id.is_none()
                    || (self.is_round_write_pending_(node) && !node.backuped()),
                "D-leaf {} has write {:?} in flight",
                node.id,
                node.write_through_pending_id
            );
        }
        assert!(self.tracked_unbacked_tokens.is_none());
        self.tracked_unbacked_tokens = Some(0);
        let backuped = self.arena.node(node_id).backuped();
        if is_write_back && (!backuped || self.needs_incremental_component_backup_(node_id)) {
            if backuped {
                // Keep this leaf's Full host KV while its component-only backup runs.
                self.ongoing_backup_leaf = Some(node_id);
            }
            let backup = self
                .build_backup_kv_action_(self.arena.node(node_id), /* write_back = */ true);
            result.unbacked_tokens = self.tracked_unbacked_tokens.take().unwrap();
            return Ok((Some(backup), result));
        }
        if backuped {
            self.demote_(
                node_id,
                &mut result.tracker,
                &mut result.device_frees,
                &mut result.host_frees,
                &mut result.cache_actions,
            );
            result.unbacked_tokens = self.tracked_unbacked_tokens.take().unwrap();
            return Ok((None, result));
        }

        // Write-through: node has no backup, delete entirely.
        self.delete_unbacked_device_leaf_(
            node_id,
            &mut result.tracker,
            &mut result.device_frees,
            &mut result.host_frees,
            &mut result.cache_actions,
        );
        result.unbacked_tokens = self.tracked_unbacked_tokens.take().unwrap();
        Ok((None, result))
    }

    /// Write-back fallback when a D-leaf's D->H backup fails under host
    /// memory pressure: drop the subtree rooted at the unbacked leaf so
    /// device eviction keeps making progress instead of leaving its KV
    /// unevictable until host space frees up.
    pub fn drop_subtree_no_host(
        &mut self,
        node_id: NodeId,
    ) -> Result<(bool, EvictionStepResult), NodeAccessError> {
        let node_id = self.arena.resolve(node_id)?;
        let mut result = EvictionStepResult::default();
        {
            let node = self.arena.node(node_id);
            assert!(
                self.is_evictable_device_leaf_(node),
                "node {node_id} is not a D-leaf"
            );
            // A failed backup never issues the D->H copy, so the subtree root has
            // no host state and no in-flight DMA reading its device slots.
            assert!(!node.backuped() && node.write_through_pending_id.is_none());
            if node.is_host_locked() || node.is_load_back_pending() {
                return Ok((false, result));
            }
        }
        let mut descendants: Vec<NodeIdx_> = Vec::new();
        let mut stack: Vec<NodeIdx_> = self
            .arena
            .node(node_id)
            .children
            .values()
            .copied()
            .collect();
        while let Some(cur_id) = stack.pop() {
            let cur = self.arena.node(cur_id);
            if cur.is_device_locked()
                || cur.is_host_locked()
                || cur.write_through_pending_id.is_some()
                || cur.is_load_back_pending()
            {
                return Ok((false, result));
            }
            descendants.push(cur_id);
            stack.extend(cur.children.values().copied());
        }
        for &desc_id in descendants.iter().rev() {
            {
                let desc = self.arena.node(desc_id);
                // Host-only by construction: a device descendant would contradict
                // this node being a D-leaf, and D-leaves evict before ancestors.
                assert!(
                    desc.evicted() && desc.backuped(),
                    "node {desc_id} not host-only"
                );
                assert!(desc.write_through_pending_id.is_none());
            }
            self.release_all_component_layers_(
                desc_id,
                StorageMedium::Cpu,
                &mut result.tracker,
                &mut result.device_frees,
                &mut result.host_frees,
                &mut result.cache_actions,
            );
            self.remove_leaf_from_parent_(desc_id);
        }
        self.delete_unbacked_device_leaf_(
            node_id,
            &mut result.tracker,
            &mut result.device_frees,
            &mut result.host_frees,
            &mut result.cache_actions,
        );
        Ok((true, result))
    }

    /// Free every component layer on the node and detach it from the LRU
    /// lists and evictable leaf sets.
    pub(crate) fn release_all_component_layers_(
        &mut self,
        node_id: NodeIdx_,
        medium: StorageMedium,
        tracker: &mut HashMap<ComponentType, usize>,
        device_frees: &mut DeviceFrees,
        host_frees: &mut HashMap<ComponentType, Vec<Tensor>>,
        cache_actions: &mut CacheActions,
    ) {
        self.record_remove_event_(node_id, medium);
        for i in 0..self.components.len() {
            let component_type = self.components[i].component_type();
            self.evict_component_and_detach_lru_(
                node_id,
                component_type,
                device_frees,
                host_frees,
                cache_actions,
                EvictLayer::All,
                Some(tracker),
            );
        }
        self.evictable_device_leaves.discard(node_id);
        self.evictable_host_leaves.discard(node_id);
    }

    /// Delete a device leaf that has no host backup, freeing all layers.
    pub(crate) fn delete_unbacked_device_leaf_(
        &mut self,
        node_id: NodeIdx_,
        tracker: &mut HashMap<ComponentType, usize>,
        device_frees: &mut DeviceFrees,
        host_frees: &mut HashMap<ComponentType, Vec<Tensor>>,
        cache_actions: &mut CacheActions,
    ) {
        self.release_all_component_layers_(
            node_id,
            StorageMedium::Gpu,
            tracker,
            device_frees,
            host_frees,
            cache_actions,
        );
        let parent = self.arena.node(node_id).parent();
        self.remove_leaf_from_parent_(node_id);
        self.update_evictable_leaf_sets_(parent);
        self.iteratively_delete_tombstone_leaf_(
            parent,
            tracker,
            device_frees,
            host_frees,
            cache_actions,
        );
    }

    /// Evict a component's host-side resources.
    pub fn drive_host_eviction(
        &mut self,
        component_type: ComponentType,
        num_tokens: usize,
    ) -> EvictionStepResult {
        self.drive_host_eviction_with_options(component_type, num_tokens, false)
    }

    /// Skip Full duplicate reclaim when requested by the controller, while
    /// preserving the normal host-leaf eviction walk.
    pub fn drive_host_eviction_with_options(
        &mut self,
        component_type: ComponentType,
        num_tokens: usize,
        skip_full_duplicate_reclaim: bool,
    ) -> EvictionStepResult {
        let mut result = EvictionStepResult::default();
        if let Some(component) = self.try_component_by_type_(component_type) {
            // The drive gates on the driven component's entry, so seed it.
            result.tracker.insert(component_type, 0);
            if self.is_write_back
                && !(skip_full_duplicate_reclaim && component_type == BASE_COMPONENT_TYPE)
            {
                component.reclaim_coexisting_host_values(
                    self,
                    num_tokens,
                    &mut result.tracker,
                    &mut result.device_frees,
                    &mut result.host_frees,
                    &mut result.cache_actions,
                );
            }
            component.drive_host_eviction(
                self,
                num_tokens,
                &mut result.tracker,
                &mut result.device_frees,
                &mut result.host_frees,
                &mut result.cache_actions,
            );
        }
        result
    }

    pub(crate) fn can_reclaim_coexisting_host_value_(
        &self,
        node_id: NodeIdx_,
        component_type: ComponentType,
    ) -> bool {
        let node = self.arena.node(node_id);
        !node.is_root()
            && self.ongoing_backup_leaf != Some(node_id)
            && node.has_device_value(component_type)
            && node.has_host_value(component_type)
            && if component_type == FULL {
                self.is_full_host_value_settled_(node) && !node.is_load_back_pending()
            } else {
                // Full load-back pins may include ancestors outside the Mamba transfer.
                node.write_through_pending_id.is_none()
            }
            && node.host_lock_ref(component_type) == 0
    }

    /// Free one component's host value while its device value remains resident.
    pub(crate) fn release_coexisting_host_value_(
        &mut self,
        node_id: NodeIdx_,
        component_type: ComponentType,
        tracker: &mut HashMap<ComponentType, usize>,
        device_frees: &mut DeviceFrees,
        host_frees: &mut HashMap<ComponentType, Vec<Tensor>>,
        cache_actions: &mut CacheActions,
    ) {
        assert!(
            self.can_reclaim_coexisting_host_value_(node_id, component_type),
            "cannot reclaim coexisting {component_type:?} host value from node {node_id}"
        );
        if component_type == BASE_COMPONENT_TYPE {
            // BlockRemoved tracks Full host residency, not auxiliary slices.
            self.record_remove_event_(node_id, StorageMedium::Cpu);
        }
        self.evict_component_and_detach_lru_(
            node_id,
            component_type,
            device_frees,
            host_frees,
            cache_actions,
            EvictLayer::Host,
            Some(tracker),
        );
        let victim_id = self.arena.node(node_id).id;
        self.write_back_coexist_reclaim_digest = next_coexist_reclaim_digest(
            self.write_back_coexist_reclaim_digest,
            victim_id,
            component_type.idx(),
        );
    }

    /// Atomically evict all components on a host leaf.
    ///
    /// All freed tokens are accumulated into *tracker*.
    pub(crate) fn evict_host_leaf_(
        &mut self,
        node_id: NodeIdx_,
        tracker: &mut HashMap<ComponentType, usize>,
        device_frees: &mut DeviceFrees,
        host_frees: &mut HashMap<ComponentType, Vec<Tensor>>,
        cache_actions: &mut CacheActions,
    ) {
        assert!(
            self.is_evictable_host_leaf_(self.arena.node(node_id)),
            "node {node_id} is not an H-leaf"
        );
        self.record_remove_event_(node_id, StorageMedium::Cpu);
        for i in 0..self.components.len() {
            let component_type = self.components[i].component_type();
            let (_, host_freed) = self.evict_component_and_detach_lru_(
                node_id,
                component_type,
                device_frees,
                host_frees,
                cache_actions,
                EvictLayer::All,
                None,
            );
            *tracker.entry(component_type).or_insert(0) += host_freed;
        }
        self.evictable_host_leaves.discard(node_id);
        let parent = self.arena.node(node_id).parent();
        self.remove_leaf_from_parent_(node_id);
        self.iteratively_delete_tombstone_leaf_(
            parent,
            tracker,
            device_frees,
            host_frees,
            cache_actions,
        );
    }

    /// Release a node's device KV once its host copy exists; the node stays in the
    /// tree, now host-only.
    pub fn demote(&mut self, node_id: NodeId) -> Result<EvictionStepResult, TreeCoreRuntimeError> {
        let node_id = self.arena.resolve(node_id)?;
        let mut result = EvictionStepResult::default();
        // Skip a deferred demote when a load-back now pins the device indices.
        if self.arena.node(node_id).is_load_back_pending() {
            return Ok(result);
        }
        {
            let node = self.arena.node(node_id);
            if node.evicted() || !node.backuped() {
                return Err(TreeCoreRuntimeError::InvalidDemoteState {
                    node_id: node.id,
                    evicted: node.evicted(),
                    backuped: node.backuped(),
                });
            }
        }
        self.demote_(
            node_id,
            &mut result.tracker,
            &mut result.device_frees,
            &mut result.host_frees,
            &mut result.cache_actions,
        );
        Ok(result)
    }

    /// Drop a backed-up node's device value, keeping the host copy.
    pub(crate) fn demote_(
        &mut self,
        node_id: NodeIdx_,
        tracker: &mut HashMap<ComponentType, usize>,
        device_frees: &mut DeviceFrees,
        host_frees: &mut HashMap<ComponentType, Vec<Tensor>>,
        cache_actions: &mut CacheActions,
    ) {
        {
            let node = self.arena.node(node_id);
            assert!(!node.evicted() && node.backuped());
            assert!(
                node.write_through_pending_id.is_none(),
                "demoting node {} while write {:?} still reads its device slots",
                node.id,
                node.write_through_pending_id
            );
        }
        if self.arena.node(node_id).write_back_queued {
            self.arena.node_mut(node_id).write_back_queued = false;
            self.write_back_queued_count -= 1;
        }
        self.evict_component_and_detach_lru_(
            node_id,
            BASE_COMPONENT_TYPE,
            device_frees,
            host_frees,
            cache_actions,
            EvictLayer::Device,
            Some(tracker),
        );
        self.cascade_evict_(
            node_id,
            BASE_COMPONENT_TYPE,
            tracker,
            device_frees,
            host_frees,
            cache_actions,
            EvictLayer::Device,
        );
        self.record_remove_event_(node_id, StorageMedium::Gpu);

        // after device eviction, insert aux components into host LRU.
        self.for_each_component_lru_(
            node_id,
            &mut UnifiedLRUList::insert_mru,
            EvictLayer::Host,
            /* skip_existing = */ true,
        );
        let parent = self.arena.node(node_id).parent();
        self.update_evictable_leaf_sets_(parent);
    }

    /// Cascade eviction from trigger to lower-or-equal priority components.
    pub(crate) fn cascade_evict_(
        &mut self,
        node_id: NodeIdx_,
        trigger_component_type: ComponentType,
        tracker: &mut HashMap<ComponentType, usize>,
        device_frees: &mut DeviceFrees,
        host_frees: &mut HashMap<ComponentType, Vec<Tensor>>,
        cache_actions: &mut CacheActions,
        target: EvictLayer,
    ) {
        if target == EvictLayer::Device
            && self
                .component_state(trigger_component_type)
                .evict_device_strip_only
        {
            self.update_evictable_leaf_sets_(node_id);
            return;
        }
        let is_leaf = match target {
            EvictLayer::Device => self.evictable_device_leaves.contains(node_id),
            EvictLayer::Host => self.evictable_host_leaves.contains(node_id),
            EvictLayer::All => panic!("cascade_evict_: EvictLayer::All is not a single layer"),
        };

        let trigger_component = self.component_by_type_(trigger_component_type);
        let trigger_priority = trigger_component.eviction_priority(is_leaf);
        let trigger_internal_priority =
            trigger_component.eviction_priority(/* is_leaf = */ false);
        let peer_locks = self.peer_locks_at_priority_(
            node_id,
            trigger_component_type,
            trigger_internal_priority,
            target,
        );

        for i in 0..self.components.len() {
            let component = Arc::clone(&self.components[i]);
            let ct = component.component_type();
            let should_evict = self
                .should_cascade_evict_component_(
                    node_id,
                    trigger_component_type,
                    component.as_ref(),
                    target,
                    is_leaf,
                    (trigger_priority, trigger_internal_priority),
                    peer_locks,
                )
                .unwrap_or_else(|message| panic!("{message}"));
            if !should_evict {
                continue;
            }
            self.evict_component_and_detach_lru_(
                node_id,
                ct,
                device_frees,
                host_frees,
                cache_actions,
                target,
                Some(tracker),
            );
        }

        // Now that all components (including SWA which depends on Full.value)
        // have been freed, we can safely tombstone Full.value.
        // This is deferred from evict_component because free_swa needs it.
        if target == EvictLayer::Device && trigger_component_type == BASE_COMPONENT_TYPE {
            let _ = self.arena.take_device_value(node_id, FULL);
        }

        self.update_evictable_leaf_sets_(node_id);
    }

    /// Whether any peer component at `trigger_internal_priority` still holds a
    /// device or host lock on `node_id` (e.g. a wider window while a narrower
    /// window releases early before `dec_locks_below_windows`).
    fn peer_locks_at_priority_(
        &self,
        node_id: NodeIdx_,
        trigger_component_type: ComponentType,
        trigger_internal_priority: i64,
        target: EvictLayer,
    ) -> (bool, bool) {
        let node = self.arena.node(node_id);
        let mut peer_device_locked = false;
        let mut peer_host_locked = false;
        for other in &self.components {
            let ct = other.component_type();
            if ct == trigger_component_type
                || other.eviction_priority(/* is_leaf = */ false) != trigger_internal_priority
            {
                continue;
            }
            if target.contains(EvictLayer::Device) && node.device_lock_ref(ct) != 0 {
                peer_device_locked = true;
            }
            if target.contains(EvictLayer::Host) && node.host_lock_ref(ct) != 0 {
                peer_host_locked = true;
            }
        }
        (peer_device_locked, peer_host_locked)
    }

    /// Decide whether one component participates in a cascade eviction.
    ///
    /// Lock violations are returned instead of panicking so the inspection
    /// binding can translate them to Python ``AssertionError``. Production
    /// cascade eviction converts the same error back into its existing panic.
    fn should_cascade_evict_component_(
        &self,
        node_id: NodeIdx_,
        trigger_component_type: ComponentType,
        component: &dyn TreeComponent<K>,
        target: EvictLayer,
        is_leaf: bool,
        (trigger_priority, trigger_internal_priority): (i64, i64),
        (peer_device_locked, peer_host_locked): (bool, bool),
    ) -> Result<bool, String> {
        let component_type = component.component_type();
        if component.eviction_priority(is_leaf) > trigger_priority
            || component_type == trigger_component_type
        {
            return Ok(false);
        }

        let node = self.arena.node(node_id);
        let has_target_data = match target {
            EvictLayer::Device => node.has_device_value(component_type),
            EvictLayer::Host | EvictLayer::All => node.has_host_value(component_type),
        };
        if !has_target_data {
            return Ok(false);
        }

        let comp_internal_priority = component.eviction_priority(/* is_leaf = */ false);
        let lock_ref = node.device_lock_ref(component_type);
        let host_lock_ref = node.host_lock_ref(component_type);
        // A component whose true internal priority is >= the trigger is present
        // only via leaf-collapse or peer-tier cascade; its lock is a legitimate
        // pin. A strictly-lower-priority tier (e.g. Mamba below windows) is
        // also legitimately pinned while a peer at the trigger's internal
        // priority still holds a lock (multi-window early release defers
        // `dec_locks_below_windows` until every window releases). Without a
        // peer lock, a lock on a strictly-lower tier is a real strand.
        if target.contains(EvictLayer::Device) && lock_ref != 0 {
            if comp_internal_priority >= trigger_internal_priority || peer_device_locked {
                return Ok(false);
            }
            return Err(format!(
                "cascade_evict_: a {component_type:?} device lock strands node {node_id}"
            ));
        }
        if target.contains(EvictLayer::Host) && host_lock_ref != 0 {
            if comp_internal_priority >= trigger_internal_priority || peer_host_locked {
                return Ok(false);
            }
            return Err(format!(
                "cascade_evict_: a {component_type:?} host lock strands node {node_id}"
            ));
        }
        Ok(true)
    }

    /// Unlink a leaf from its parent.
    pub(crate) fn remove_leaf_from_parent_(&mut self, node_id: NodeIdx_) {
        assert!(
            !self.arena.node(node_id).write_back_queued,
            "deleting node {node_id} while it is queued for a write-back demote"
        );
        let node_handle = self.arena.node(node_id).id;
        // Arena slots are reused, so discard tracking before freeing the node.
        self.full_coexisting_host_nodes.discard(node_id);
        if let Some(joint_lru) = &mut self.joint_lru {
            joint_lru.clear_node(node_id);
        }
        self.namespaced_event_hashes
            .remove(&self.arena.node(node_id).id);
        // The arena is the registry: freeing detaches by page key and recycles the slot.
        self.arena
            .free_leaf(node_id)
            .expect("remove_leaf_from_parent_: a deletable leaf");
        for component in &self.components {
            component.on_node_removed(node_handle);
        }
    }

    /// Evict one component on the node and detach its LRU entries.
    pub(crate) fn evict_component_and_detach_lru_(
        &mut self,
        node_id: NodeIdx_,
        component_type: ComponentType,
        device_frees: &mut DeviceFrees,
        host_frees: &mut HashMap<ComponentType, Vec<Tensor>>,
        cache_actions: &mut CacheActions,
        target: EvictLayer,
        tracker: Option<&mut HashMap<ComponentType, usize>>,
    ) -> (usize, usize) {
        let had_host_copy = self.arena.has_host_value(node_id, component_type);
        let component = self.component_by_type_(component_type);
        let (device_freed, host_freed) = component.evict_component(
            self,
            node_id,
            device_frees,
            host_frees,
            cache_actions,
            target,
        );
        if let Some(tracker) = tracker {
            let freed = if target.contains(EvictLayer::Device) {
                device_freed
            } else {
                host_freed
            };
            *tracker.entry(component_type).or_insert(0) += freed;
        }
        if component_type == BASE_COMPONENT_TYPE
            && !had_host_copy
            && let Some(unbacked_tokens) = self.tracked_unbacked_tokens.as_mut()
        {
            *unbacked_tokens += device_freed;
        }
        if component_type == BASE_COMPONENT_TYPE && device_freed > 0 {
            let last_access = self.arena.node(node_id).last_access_counter;
            if let Some(events) = &mut self.arena.access_events {
                events.full_device_release(last_access, device_freed);
            }
        }

        // Detach from the targeted LRU list(s).
        if target.contains(EvictLayer::Device) {
            let lru = self.device_lru_list_mut(component_type);
            if lru.in_list(Some(node_id)) {
                lru.remove_node(node_id);
            }
            if let Some(window_idx) = self.joint_window_ordinal(component_type)
                && let Some(joint_lru) = &mut self.joint_lru
            {
                joint_lru.clear_window_tick(window_idx, node_id);
            }
        }
        if target.contains(EvictLayer::Host) {
            let lru = self.host_lru_list_mut(component_type);
            if lru.in_list(Some(node_id)) {
                lru.remove_node(node_id);
            }
        }
        (device_freed, host_freed)
    }

    /// Walk up from *deleted_node* and cascade-delete childless ancestors.
    ///
    /// Only the Full (base) component decides whether a node survives:
    ///   - Full device present  → keep as D-leaf
    ///   - Full host present    → keep as H-leaf
    ///   - neither              → evict all remaining data, delete, continue up
    pub(crate) fn iteratively_delete_tombstone_leaf_(
        &mut self,
        deleted_node_parent_id: NodeIdx_,
        tracker: &mut HashMap<ComponentType, usize>,
        device_frees: &mut DeviceFrees,
        host_frees: &mut HashMap<ComponentType, Vec<Tensor>>,
        cache_actions: &mut CacheActions,
    ) {
        let ct = BASE_COMPONENT_TYPE;
        let mut cur = deleted_node_parent_id;
        loop {
            let node = self.arena.node(cur);
            if node.is_root() || !node.children.is_empty() {
                break;
            }
            if node.is_device_locked() || node.is_host_locked() {
                break;
            }
            let has_device = node.has_device_value(ct);
            let has_host = node.has_host_value(ct);

            if has_device {
                self.update_evictable_leaf_sets_(cur);
                break;
            }

            // Full device absent — clean up orphaned aux device data.
            for i in 0..self.components.len() {
                let component = Arc::clone(&self.components[i]);
                if self.arena.has_device_value(cur, component.component_type()) {
                    self.evict_component_and_detach_lru_(
                        cur,
                        component.component_type(),
                        device_frees,
                        host_frees,
                        cache_actions,
                        EvictLayer::Device,
                        Some(tracker),
                    );
                }
            }

            if has_host {
                self.update_evictable_leaf_sets_(cur);
                break;
            }

            // Full absent on both layers — evict remaining host data, delete.
            for i in 0..self.components.len() {
                let component = Arc::clone(&self.components[i]);
                if self.arena.has_host_value(cur, component.component_type()) {
                    self.evict_component_and_detach_lru_(
                        cur,
                        component.component_type(),
                        device_frees,
                        host_frees,
                        cache_actions,
                        EvictLayer::Host,
                        Some(tracker),
                    );
                }
            }

            self.evictable_host_leaves.discard(cur);
            let parent = self.arena.node(cur).parent();
            self.remove_leaf_from_parent_(cur);
            self.update_evictable_leaf_sets_(parent);
            cur = parent;
        }
    }

    /// Whether the node is an evictable Full device leaf.
    pub(crate) fn is_evictable_device_leaf_(&self, node: &Node<K>) -> bool {
        if node.is_root() || node.evicted() {
            return false;
        }
        if node.is_device_locked() {
            return false;
        }
        if node.is_load_back_pending() {
            return false;
        }
        if node
            .children
            .values()
            .any(|&child_id| self.arena.has_device_value(child_id, FULL))
        {
            return false;
        }
        true
    }

    /// The node's pending write belongs to the running walk's batch.
    pub(crate) fn is_round_write_pending_(&self, node: &Node<K>) -> bool {
        node.write_through_pending_id.is_some_and(|ack_id| {
            self.arena
                .resolve(ack_id)
                .is_ok_and(|ack_idx| self.arena.node(ack_idx).write_back_queued)
        })
    }

    /// D-leaf once the queued victims below it are demoted.
    pub(crate) fn is_evictable_after_queued_children_(&self, node: &Node<K>) -> bool {
        if node.is_root()
            || node.evicted()
            || node.is_device_locked()
            || node.is_load_back_pending()
            || node.write_back_queued
            || (node.write_through_pending_id.is_some() && !self.is_round_write_pending_(node))
        {
            return false;
        }
        node.children.values().all(|&child_id| {
            let child = self.arena.node(child_id);
            !child.has_device_value(FULL) || child.write_back_queued
        })
    }

    /// The Full device walk may take the node: an unqueued D-leaf, or under
    /// write_back a parent whose device children are all queued. The walk's
    /// heap may hold a node freed since it was pushed.
    pub(crate) fn is_device_walk_candidate_(&self, node_id: NodeIdx_) -> bool {
        if self.evictable_device_leaves.contains(node_id) {
            return !self.arena.node(node_id).write_back_queued;
        }
        self.is_write_back
            && self.arena.is_allocated(node_id)
            && self.is_evictable_after_queued_children_(self.arena.node(node_id))
    }

    /// Whether the node is an evictable Full host leaf.
    fn is_evictable_host_leaf_(&self, node: &Node<K>) -> bool {
        if node.is_root() || !node.evicted() {
            return false;
        }
        if !node.backuped() {
            return false;
        }
        if node.is_load_back_pending() {
            return false;
        }
        if node.is_host_locked() {
            return false;
        }
        // Segment locks count evicted nodes too: a device-locked candidate is
        // a live segment's anchor, and evict_host_leaf_ would delete it.
        if node.is_device_locked() {
            return false;
        }
        if !node.children.is_empty() {
            return false;
        }
        true
    }

    pub fn is_host_memory_buffer_only(&self) -> bool {
        self.is_host_memory_buffer_only
    }

    pub fn enable_hicache(&self) -> bool {
        self.enable_hicache
    }

    pub fn has_swa_host_pool(&self) -> bool {
        self.has_swa_host_pool
    }

    pub fn is_write_back(&self) -> bool {
        self.is_write_back
    }

    pub fn set_is_write_back(&mut self, value: bool) {
        self.is_write_back = value;
    }

    pub fn write_through_threshold(&self) -> i64 {
        self.write_through_threshold
    }

    pub fn set_write_through_threshold(&mut self, value: i64) {
        self.write_through_threshold = value;
    }

    /// Make the per-path Mamba cap count and free host copies; decided at HiCache init.
    pub fn set_mamba_path_cap_counts_host(&mut self, enabled: bool) {
        self.mamba_path_cap_counts_host = enabled;
    }

    pub fn enable_storage(&self) -> bool {
        self.enable_storage
    }

    pub fn enable_external_cache_linker(&self) -> bool {
        self.enable_external_cache_linker
    }

    pub fn write_back_coexist_reclaim_digest(&self) -> i64 {
        self.write_back_coexist_reclaim_digest
    }

    /// Mark the host tier (HiCache) as wired.
    pub fn set_hicache_enabled(&mut self) {
        self.enable_hicache = true;
    }

    /// Mark the host tier as buffer-only; wired after the host pools are built.
    pub fn set_host_memory_buffer_only(&mut self) {
        self.is_host_memory_buffer_only = true;
    }

    /// Whether the storage tier (L3) is wired; storage attaches after tree construction.
    pub fn set_enable_storage(&mut self, value: bool) {
        self.enable_storage = value;
    }

    /// Enable or disable the direct external-cache linker.
    pub fn set_enable_external_cache_linker(
        &mut self,
        value: bool,
    ) -> Result<(), TreeCoreRuntimeError> {
        // Stored marks describe the store being detached, not the next one.
        if !value {
            for node_id in self.collect_all_nodes_() {
                self.arena.node_mut(node_id).external_cache_stored = false;
            }
        }
        self.enable_external_cache_linker = value;
        Ok(())
    }

    // ==== KV cache placement events ====

    /// Append an event, coalescing it with a compatible queue tail.
    fn enqueue_kv_event_(&mut self, event: KvCacheEvent<K::Atom>) {
        match (self.kv_event_queue.last_mut(), event) {
            (
                Some(KvCacheEvent::BlockRemoved {
                    block_hashes: tail_hashes,
                    medium: tail_medium,
                    extra_key: tail_extra_key,
                }),
                KvCacheEvent::BlockRemoved {
                    mut block_hashes,
                    medium,
                    extra_key,
                },
            ) if *tail_medium == medium && *tail_extra_key == extra_key => {
                tail_hashes.append(&mut block_hashes)
            }
            (
                Some(KvCacheEvent::BlockStored {
                    block_hashes: tail_hashes,
                    token_ids: tail_token_ids,
                    block_size: tail_block_size,
                    medium: tail_medium,
                    namespace: tail_namespace,
                    has_request_cache_salt: tail_has_request_cache_salt,
                    session_id: tail_session_id,
                    ..
                }),
                KvCacheEvent::BlockStored {
                    mut block_hashes,
                    parent_block_hash,
                    mut token_ids,
                    block_size,
                    medium,
                    namespace,
                    has_request_cache_salt,
                    session_id,
                },
            ) if *tail_medium == medium
                && *tail_block_size == block_size
                && *tail_namespace == namespace
                && *tail_has_request_cache_salt == has_request_cache_salt
                && (!has_request_cache_salt
                    || tail_namespace.ptr_eq(&namespace)
                    || tail_namespace.as_ref().request_cache_salt()
                        == namespace.as_ref().request_cache_salt())
                && *tail_session_id == session_id
                && !tail_hashes.is_empty()
                && parent_block_hash == tail_hashes.last().copied() =>
            {
                tail_hashes.append(&mut block_hashes);
                tail_token_ids.append(&mut token_ids);
            }
            (_, event) => self.kv_event_queue.push(event),
        }
    }

    /// Fill the event chain through `node_id`, using only cache_salt.
    fn ensure_namespaced_event_hashes_(&mut self, node_id: NodeIdx_) {
        let node = self.arena.node(node_id);
        if self.namespaced_event_hashes.contains_key(&node.id) {
            return;
        }
        let namespace = node.namespace.clone();

        let mut missing = Vec::new();
        let mut cursor = Some(node_id);
        let mut prior = None;
        while let Some(id) = cursor {
            let node = self.arena.node(id);
            if node.is_root() || node.key.atom_len() == 0 {
                break;
            }
            assert_eq!(
                node.namespace, namespace,
                "radix path contains mismatched cache namespaces"
            );
            if let Some(hashes) = self.namespaced_event_hashes.get(&node.id) {
                prior = hashes.last().copied();
                break;
            }
            missing.push(id);
            cursor = node.try_parent();
        }

        if prior.is_none() {
            prior = namespace.cache_salt().map(|cache_salt| {
                let mut hasher = Sha256::new();
                hasher.update(b"sglang-cache-salt-v1\0");
                hasher.update(cache_salt.as_bytes());
                hasher.finalize().into()
            });
        }
        for id in missing.into_iter().rev() {
            let (handle, hashes) = {
                let node = self.arena.node(id);
                (
                    node.id,
                    crate::node::get_hash_digests::<K>(
                        node.key.as_ref(),
                        prior.as_ref(),
                        self.page_size,
                    ),
                )
            };
            if let Some(last) = hashes.last() {
                prior = Some(*last);
            }
            self.namespaced_event_hashes.insert(handle, hashes);
        }
    }

    /// Build one BlockStored per page and coalesce compatible queue neighbors.
    fn record_store_event_(
        &mut self,
        node_id: NodeIdx_,
        medium: StorageMedium,
        session_id: Option<&str>,
    ) {
        if !self.enable_kv_cache_events {
            return;
        }
        for event in self.store_events_(node_id, medium, session_id) {
            self.enqueue_kv_event_(event);
        }
    }

    /// One parent-linked BlockStored per page of `node_id`; hashes lazily if needed.
    fn store_events_(
        &mut self,
        node_id: NodeIdx_,
        medium: StorageMedium,
        session_id: Option<&str>,
    ) -> Vec<KvCacheEvent<K::Atom>> {
        if self.arena.node(node_id).hash_value.is_none() {
            let hash_values = self.arena.compute_node_hash_values(node_id, self.page_size);
            self.arena.node_mut(node_id).hash_value = Some(hash_values);
        }
        let namespace = self.arena.node(node_id).namespace.clone();
        let has_request_cache_salt = self.dynamo_kv_event_format
            && namespace.as_ref().request_cache_salt() != namespace.cache_salt();
        let session_id: Option<Arc<str>> = session_id.map(Arc::from);
        let namespaced = self.arena.node(node_id).namespace != KeyNamespace::default();
        if namespaced {
            self.ensure_namespaced_event_hashes_(node_id);
        }
        let namespace_seed = self.namespace_seed_(node_id);
        {
            let node = self.arena.node(node_id);
            let mut parent_block_hash = node
                .parent
                .and_then(|parent_id| {
                    let parent = self.arena.node(parent_id);
                    if namespaced {
                        self.namespaced_event_hashes
                            .get(&parent.id)
                            .and_then(|hashes| hashes.last())
                            .map(crate::node::hash_digest_to_int64)
                    } else {
                        parent
                            .get_last_hash_value()
                            .map(crate::node::hash_str_to_int64)
                    }
                })
                .map(|parent| namespaced_block_hash(namespace_seed.as_ref(), parent));
            let num_pages = node.key.atom_len().div_ceil(self.page_size);
            let mut events = Vec::with_capacity(num_pages);
            let mut append_event = |page: &[K::Atom], block_hash| {
                let block_hash = namespaced_block_hash(namespace_seed.as_ref(), block_hash);
                events.push(KvCacheEvent::BlockStored {
                    block_hashes: vec![block_hash],
                    parent_block_hash,
                    token_ids: page.to_vec(),
                    block_size: page.len(),
                    medium,
                    namespace: namespace.clone(),
                    has_request_cache_salt,
                    session_id: session_id.clone(),
                });
                parent_block_hash = Some(block_hash);
            };
            if namespaced {
                let hashes = &self.namespaced_event_hashes[&node.id];
                assert!(
                    hashes.len() >= num_pages,
                    "store event: {} page hashes for {num_pages} pages",
                    hashes.len()
                );
                for (page, digest) in node.key.as_ref().chunks(self.page_size).zip(hashes) {
                    append_event(page, crate::node::hash_digest_to_int64(digest));
                }
            } else {
                let hashes = node.hash_value.as_ref().expect("hashed above");
                assert!(
                    hashes.len() >= num_pages,
                    "store event: {} page hashes for {num_pages} pages",
                    hashes.len()
                );
                for (page, hash) in node.key.as_ref().chunks(self.page_size).zip(hashes) {
                    append_event(page, crate::node::hash_str_to_int64(hash));
                }
            }
            events
        }
    }

    /// Queue one BlockRemoved carrying all the node's page hashes; hashes lazily if needed.
    fn record_remove_event_(&mut self, node_id: NodeIdx_, medium: StorageMedium) {
        if !self.enable_kv_cache_events {
            return;
        }
        if self.arena.node(node_id).hash_value.is_none() {
            let hash_values = self.arena.compute_node_hash_values(node_id, self.page_size);
            self.arena.node_mut(node_id).hash_value = Some(hash_values);
        }
        let namespaced = self.arena.node(node_id).namespace != KeyNamespace::default();
        if namespaced {
            self.ensure_namespaced_event_hashes_(node_id);
        }
        let node = self.arena.node(node_id);
        let num_pages = node.key.atom_len().div_ceil(self.page_size);
        let block_hashes: Vec<i64> = if namespaced {
            self.namespaced_event_hashes[&node.id][..num_pages]
                .iter()
                .map(crate::node::hash_digest_to_int64)
                .collect()
        } else {
            node.hash_value.as_ref().expect("hashed above")[..num_pages]
                .iter()
                .map(|hash| crate::node::hash_str_to_int64(hash))
                .collect()
        };
        let namespace_seed = self.namespace_seed_(node_id);
        let block_hashes: Vec<i64> = block_hashes
            .into_iter()
            .map(|hash| namespaced_block_hash(namespace_seed.as_ref(), hash))
            .collect();
        if !block_hashes.is_empty() {
            let extra_key = node.namespace.extra_key_arc();
            self.enqueue_kv_event_(KvCacheEvent::BlockRemoved {
                block_hashes,
                medium,
                extra_key,
            });
        }
    }

    /// The namespaced-hash seed of `node_id`; None in the default format.
    fn namespace_seed_(&self, node_id: NodeIdx_) -> Option<HashDigest> {
        if !self.dynamo_kv_event_format {
            return None;
        }
        kv_event_namespace_seed(&self.arena.node(node_id).namespace)
    }

    /// Queue the all-cleared marker.
    pub fn record_all_cleared_event(&mut self) {
        if self.enable_kv_cache_events {
            self.enqueue_kv_event_(KvCacheEvent::AllBlocksCleared);
        }
    }

    /// Take all queued events, leaving the queue empty.
    pub fn take_events(&mut self) -> Vec<KvCacheEvent<K::Atom>> {
        std::mem::take(&mut self.kv_event_queue)
    }

    /// The storage keys of `node_id` and the per-page BlockStored each would
    /// publish as. Never queued: native backend inventory decides residency later.
    pub fn storage_event_metadata(
        &mut self,
        node_id: NodeId,
    ) -> Result<(Vec<String>, Vec<KvCacheEvent<K::Atom>>), NodeAccessError> {
        let node = self.arena.resolve(node_id)?;
        let events = self.store_events_(node, StorageMedium::Cpu, None);
        let keys = self.arena.node(node).hash_value.clone().unwrap_or_default();
        Ok((keys, events))
    }

    /// Mark the SWA host pool as wired; pools attach after tree construction.
    pub fn set_has_swa_host_pool(&mut self) {
        self.has_swa_host_pool = true;
    }

    /// Insert a host-side (backuped) tree path descending from the given node.
    pub fn insert_host(
        &mut self,
        node_id: NodeId,
        extra_key: Option<&str>,
        key: K,
        host_value: Tensor,
        hash_value: Vec<String>,
    ) -> Result<InsertResult, TreeCoreRuntimeError> {
        self.insert_host_in_namespace(
            node_id,
            KeyNamespaceRef::new(extra_key, /* cache_salt = */ None),
            key,
            host_value,
            hash_value,
            None,
        )
    }

    pub fn insert_host_in_namespace(
        &mut self,
        node_id: NodeId,
        namespace: KeyNamespaceRef<'_>,
        key: K,
        host_value: Tensor,
        hash_value: Vec<String>,
        rotation_base: Option<i64>,
    ) -> Result<InsertResult, TreeCoreRuntimeError> {
        let total_len = key.atom_len();
        let mut node_id = self.arena.resolve(node_id)?;
        let anchor = self.arena.node(node_id);
        if !anchor.is_root() && anchor.namespace.as_ref() != namespace {
            return Err(TreeCoreRuntimeError::InsertHostNamespaceMismatch { node_id: anchor.id });
        }
        self.touch_node_(node_id);
        if total_len == 0 {
            return Ok(InsertResult {
                prefix_len: 0,
                total_len: 0,
                last_device_node_id: None,
                inserted_host_node: None,
                host_insert_dropped: false,
                rotation_tail_declined: false,
                mamba_exist: true,
                swa_branch_inserted: false,
                adopted_ranges: None,
                cache_actions: Vec::new(),
            });
        }

        if let Some(rotation_base) = rotation_base
            && let Some(child_id) = self.arena.child_on_page_in_namespace(
                node_id,
                namespace,
                key.page_at(0, self.page_size),
            )
            && self.arena.node(child_id).rotation_base != Some(rotation_base)
        {
            return Ok(InsertResult {
                total_len,
                host_insert_dropped: true,
                ..Default::default()
            });
        }

        // Walk cursor: atoms of `key` already matched structurally.
        let mut matched_length = 0;
        // For write-through, only a leading already-host-resident prefix is a
        // duplicate that the caller may free. Structurally matching device-only
        // nodes consume fresh host indices and must not contribute to this count.
        let mut host_prefix_len = 0;
        let mut refilled_unbacked_node = false;
        let mut inserted_host_node = None;
        let mut cache_actions: CacheActions = Vec::new();
        while matched_length < total_len {
            let Some(child_id) = self.arena.child_on_page_in_namespace(
                node_id,
                namespace,
                key.page_at(matched_length, self.page_size),
            ) else {
                break;
            };
            node_id = child_id;
            // Under joint_lru an access to only the prefix keeps the suffix's recency.
            let suffix_tick = self
                .joint_lru
                .is_some()
                .then(|| self.arena.node(node_id).last_access_counter);
            self.touch_node_(node_id);
            let matched_start = matched_length;
            let node = self.arena.node(node_id);
            let prefix_len = key.match_len(matched_length, &node.key, self.page_size);
            let node_key_len = node.key.atom_len();
            matched_length += prefix_len;

            if prefix_len < node_key_len {
                let (split_node_id, action) = self.split_node_(node_id, prefix_len);
                if let Some(tick) = suffix_tick {
                    self.arena.node_mut(node_id).last_access_counter = tick;
                }
                node_id = split_node_id;
                if let Some(action) = action {
                    cache_actions.push(Box::new(action));
                }
            }

            if !self.is_write_back {
                if self.arena.node(node_id).has_host_value(FULL) {
                    assert!(
                        !refilled_unbacked_node,
                        "insert_host: write-through path has a backed node below an unbacked node"
                    );
                    host_prefix_len = matched_length;
                    continue;
                }

                refilled_unbacked_node = true;
                self.arena.set_host_value(
                    node_id,
                    FULL,
                    host_value
                        .narrow(0, matched_start as i64, prefix_len as i64)
                        .copy(),
                );
                if self.arena.node(node_id).hash_value.is_none() {
                    let first_page = matched_start / self.page_size;
                    let last_page = matched_length / self.page_size;
                    self.arena.node_mut(node_id).hash_value =
                        Some(hash_value[first_page..last_page].to_vec());
                }
                self.update_evictable_leaf_sets_(node_id);
                if let Some(parent_id) = self.arena.node(node_id).try_parent() {
                    self.update_evictable_leaf_sets_(parent_id);
                }
                self.update_full_coexisting_host_tracking_(node_id);
                self.record_store_event_(node_id, StorageMedium::Cpu, /* session_id = */ None);
                inserted_host_node = Some(self.arena.node(node_id).id);
            }
        }

        let mut result = InsertResult {
            prefix_len: if self.is_write_back {
                matched_length
            } else {
                host_prefix_len
            },
            total_len,
            last_device_node_id: None,
            inserted_host_node,
            host_insert_dropped: false,
            rotation_tail_declined: false,
            mamba_exist: false,
            swa_branch_inserted: false,
            adopted_ranges: None,
            cache_actions,
        };
        if matched_length == total_len {
            let node = self.arena.node(node_id);
            if result.inserted_host_node.is_none() && !node.is_root() && node.has_host_value(FULL) {
                result.inserted_host_node = Some(self.arena.node(node_id).id);
            }
            return Ok(result);
        }

        // Under write-through, a host-only suffix below a device-only parent
        // would violate the invariant that a backed-up child has a backed-up
        // parent. Keep any split actions produced by the walk, but do not
        // materialize the suffix.
        let parent = self.arena.node(node_id);
        if !self.is_write_back && !parent.is_root() && !parent.backuped() {
            result.host_insert_dropped = true;
            return Ok(result);
        }

        let priority = self.arena.node(node_id).priority;
        let new_node_id = self.new_node_in_namespace_(
            key.suffix(matched_length),
            node_id,
            priority,
            /* hit_count = */ 0,
            /* creation_counter = */ None,
            namespace,
        );
        self.set_tlru_lens_and_raise_history_(new_node_id, node_id);
        self.arena.node_mut(new_node_id).rotation_base = rotation_base;
        {
            // The suffix moves into a right-sized list; the matched head drops.
            let mut hash_value = hash_value;
            let suffix = hash_value.split_off(matched_length / self.page_size);
            self.arena.node_mut(new_node_id).hash_value = Some(suffix);
        }
        self.arena.set_host_value(
            new_node_id,
            FULL,
            host_value
                .narrow(
                    0,
                    matched_length as i64,
                    (total_len - matched_length) as i64,
                )
                .copy(),
        );
        let child_map_key = self.arena.node(new_node_id).key.child_key(self.page_size);
        let displaced = self
            .arena
            .insert_child_edge(node_id, child_map_key, new_node_id);
        assert!(
            displaced.is_none(),
            "insert_host: parent {node_id} already has a child on the new node's page"
        );
        self.update_evictable_leaf_sets_(new_node_id);
        self.update_evictable_leaf_sets_(node_id);
        result.inserted_host_node = Some(self.arena.node(new_node_id).id);
        self.record_store_event_(
            new_node_id,
            StorageMedium::Cpu,
            /* session_id = */ None,
        );
        Ok(result)
    }

    /// Read a node's device->host backup spec (device value + component transfers) now.
    pub fn build_backup_spec(
        &self,
        node_id: NodeId,
    ) -> Result<(Tensor, HashMap<ComponentType, Vec<PoolTransfer>>), NodeAccessError> {
        let node_id = self.arena.resolve(node_id)?;
        Ok(self.build_backup_spec_(self.arena.node(node_id)))
    }

    /// Gather device value backup spec.
    pub(crate) fn build_backup_spec_(
        &self,
        node: &Node<K>,
    ) -> (Tensor, HashMap<ComponentType, Vec<PoolTransfer>>) {
        // Overlapping backup chains may revisit a node whose Full KV already
        // has a host copy. Keep building transfers for auxiliary components,
        // but do not allocate and overwrite Full host KV a second time.
        let device_value = if node.backuped() {
            self.empty_device_indices.shallow_clone()
        } else {
            node.device_value(FULL).shallow_clone()
        };
        let mut comp_xfers: HashMap<ComponentType, Vec<PoolTransfer>> = HashMap::new();
        for i in 0..self.components.len() {
            let component_type = self.components[i].component_type();
            if component_type == BASE_COMPONENT_TYPE {
                continue;
            }
            let transfers = self.components[i]
                .build_hicache_transfers(
                    self,
                    node.idx,
                    CacheTransferPhase::BackupHost,
                    /* mamba_pool_idx = */ None,
                    /* host_indices = */ None,
                    /* token_ids = */ None,
                    /* prefetch_tokens = */ 0,
                    /* staging_tokens = */ 0,
                    /* last_hash = */ None,
                )
                .unwrap();
            if let Some(transfers) = transfers
                && !transfers.is_empty()
            {
                comp_xfers.insert(component_type, transfers);
            }
        }
        (device_value, comp_xfers)
    }

    /// Gather a node's device->storage backup spec; None if the node is not backuped.
    pub fn build_storage_backup_spec(
        &self,
        node_id: NodeId,
        pass_prefix_keys: bool,
    ) -> Result<Option<StorageBackupSpec>, NodeAccessError> {
        let node_id = self.arena.resolve(node_id)?;
        let node = self.arena.node(node_id);
        if !node.backuped() {
            return Ok(None);
        }
        let prefix_keys = pass_prefix_keys.then(|| self.arena.prefix_hash_values(node.parent));
        let mut comp_xfers: HashMap<ComponentType, Vec<PoolTransfer>> = HashMap::new();
        for i in 0..self.components.len() {
            let component_type = self.components[i].component_type();
            if component_type == BASE_COMPONENT_TYPE {
                continue;
            }
            let transfers = self.components[i]
                .build_hicache_transfers(
                    self,
                    node_id,
                    CacheTransferPhase::BackupStorage,
                    /* mamba_pool_idx = */ None,
                    /* host_indices = */ None,
                    /* token_ids = */ None,
                    /* prefetch_tokens = */ 0,
                    /* staging_tokens = */ 0,
                    /* last_hash = */ None,
                )
                .unwrap();
            if let Some(transfers) = transfers
                && !transfers.is_empty()
            {
                comp_xfers.insert(component_type, transfers);
            }
        }
        Ok(Some(StorageBackupSpec {
            host_value: node.host_value(FULL).shallow_clone(),
            token_ids: K::raw_token_ids(node.key.as_ref()).into_owned(),
            hash_value: node.hash_value.clone(),
            prefix_keys,
            comp_xfers,
        }))
    }

    /// Route a build_hicache_transfers call to the component for the given type.
    pub fn build_hicache_transfers(
        &self,
        component_type: ComponentType,
        node_id: NodeId,
        phase: CacheTransferPhase,
        host_indices: Option<Tensor>,
        token_ids: Option<&[i64]>,
        prefetch_tokens: usize,
        staging_tokens: usize,
        last_hash: Option<&str>,
    ) -> Result<Option<Vec<PoolTransfer>>, TreeCoreRuntimeError> {
        let node_id = self.arena.resolve(node_id)?;
        self.component_by_type_(component_type)
            .build_hicache_transfers(
                self,
                node_id,
                phase,
                /* mamba_pool_idx = */ None,
                host_indices,
                token_ids,
                prefetch_tokens,
                staging_tokens,
                last_hash,
            )
    }

    /// Build the H->D load-back KV transfer plus per-component aux transfers.
    pub fn build_load_back_spec(
        &self,
        node_id: NodeId,
        req: Option<&Req>,
    ) -> Result<(PoolTransfer, HashMap<ComponentType, Vec<PoolTransfer>>), TreeCoreRuntimeError>
    {
        let anchor_id = node_id;
        let node_id = self.arena.resolve(node_id)?;
        // Component hooks take primitives, not Req: extract its fields here.
        let mamba_pool_idx = req.and_then(|r| r.mamba_pool_idx.as_ref());
        let mut kv_transfers = self
            .component_by_type_(BASE_COMPONENT_TYPE)
            .build_hicache_transfers(
                self,
                node_id,
                CacheTransferPhase::LoadBack,
                /* mamba_pool_idx = */ None,
                /* host_indices = */ None,
                /* token_ids = */ None,
                /* prefetch_tokens = */ 0,
                /* staging_tokens = */ 0,
                /* last_hash = */ None,
            )?
            .unwrap();
        let kv_xfer = kv_transfers.remove(0);
        let mut comp_xfers: HashMap<ComponentType, Vec<PoolTransfer>> = HashMap::new();
        for i in 0..self.components.len() {
            let component_type = self.components[i].component_type();
            if component_type == BASE_COMPONENT_TYPE {
                continue;
            }
            let transfers = self.components[i].build_hicache_transfers(
                self,
                node_id,
                CacheTransferPhase::LoadBack,
                mamba_pool_idx.map(Tensor::shallow_clone),
                /* host_indices = */ None,
                /* token_ids = */ None,
                /* prefetch_tokens = */ 0,
                /* staging_tokens = */ 0,
                /* last_hash = */ None,
            )?;
            if let Some(transfers) = transfers
                && !transfers.is_empty()
            {
                comp_xfers.insert(component_type, transfers);
            }
        }
        // Reject transfers that would claim a node pinned by another load-back anchor.
        let mut any_foreign_pin = false;
        for &pinned_id in kv_xfer.nodes_to_load.iter().flatten().chain(
            comp_xfers
                .values()
                .flatten()
                .filter_map(|xfer| xfer.nodes_to_load.as_ref())
                .flatten(),
        ) {
            let pinned_idx = self.arena.resolve(pinned_id)?;
            any_foreign_pin |= self
                .arena
                .node(pinned_idx)
                .load_back_pending_id
                .is_some_and(|id| id != anchor_id);
        }
        if any_foreign_pin {
            let empty_kv = PoolTransfer {
                name: PoolName::Kv,
                host_indices: Some(Tensor::empty([0], (Kind::Int64, tch::Device::Cpu))),
                nodes_to_load: Some(Vec::new()),
                ..Default::default()
            };
            return Ok((empty_kv, HashMap::new()));
        }
        Ok((kv_xfer, comp_xfers))
    }

    /// Validate that every external node handle names a live node.
    pub(crate) fn validate_node_handles(&self, node_ids: &[NodeId]) -> Result<(), NodeAccessError> {
        for &node_id in node_ids {
            self.arena.resolve(node_id)?;
        }
        Ok(())
    }

    fn validate_pool_transfer_handles<'a>(
        &self,
        transfers: impl IntoIterator<Item = &'a PoolTransfer>,
    ) -> Result<(), NodeAccessError> {
        for transfer in transfers {
            if let Some(node_ids) = &transfer.nodes_to_load {
                self.validate_node_handles(node_ids)?;
            }
        }
        Ok(())
    }

    /// The anchor node's caller-defined key and cache salt.
    pub fn prefetch_anchor_info(
        &self,
        node_id: NodeId,
    ) -> Result<(Option<String>, Option<String>), NodeAccessError> {
        let node_id = self.arena.resolve(node_id)?;
        Ok((
            self.arena.node_extra_key(node_id).map(str::to_string),
            self.arena.node_cache_salt(node_id).map(str::to_string),
        ))
    }

    /// Whether the node's Full KV is present on host.
    pub fn node_backuped(&self, node_id: NodeId) -> Result<bool, NodeAccessError> {
        let node_id = self.arena.resolve(node_id)?;
        Ok(self.arena.node(node_id).backuped())
    }

    /// Whether an auxiliary component has device data missing from host.
    pub fn needs_incremental_component_backup(
        &self,
        node_id: NodeId,
    ) -> Result<bool, NodeAccessError> {
        let node_id = self.arena.resolve(node_id)?;
        Ok(self.needs_incremental_component_backup_(node_id))
    }

    /// Whether the node is a (default or named) root.
    pub fn is_root(&self, node_id: NodeId) -> Result<bool, NodeAccessError> {
        let node_id = self.arena.resolve(node_id)?;
        Ok(self.arena.node(node_id).is_root())
    }

    /// The parent node's external handle, or None for the root.
    pub fn parent_node_id(&self, node_id: NodeId) -> Result<Option<NodeId>, NodeAccessError> {
        let node_id = self.arena.resolve(node_id)?;
        Ok(self
            .arena
            .node(node_id)
            .try_parent()
            .map(|parent_id| self.arena.node(parent_id).id))
    }

    /// The node's last page hash, or None when it was never hashed.
    pub fn get_last_hash_value(&self, node_id: NodeId) -> Result<Option<String>, NodeAccessError> {
        let node_id = self.arena.resolve(node_id)?;
        Ok(self
            .arena
            .node(node_id)
            .get_last_hash_value()
            .map(str::to_string))
    }

    /// The hash chain of the node's ancestors, in root-to-parent order.
    pub fn get_prefix_hash_values(&self, node_id: NodeId) -> Result<Vec<String>, NodeAccessError> {
        let node_id = self.arena.resolve(node_id)?;
        Ok(self
            .arena
            .prefix_hash_values(self.arena.node(node_id).parent))
    }

    /// The hash values owned by this node, excluding its ancestors.
    pub fn get_hash_values(&self, node_id: NodeId) -> Result<Vec<String>, NodeAccessError> {
        let node_id = self.arena.resolve(node_id)?;
        Ok(self
            .arena
            .node(node_id)
            .hash_value
            .clone()
            .unwrap_or_default())
    }

    pub fn snapshot_buffer_backup(
        &self,
        node_id: NodeId,
        pass_prefix_keys: bool,
    ) -> Option<BufferBackupSnapshot> {
        let node_id = self.arena.resolve(node_id).ok()?;
        let node = self.arena.node(node_id);
        if node.is_root() || !node.has_device_value(FULL) {
            return None;
        }
        let hash_values = node.hash_value.as_ref()?.clone();
        if hash_values.is_empty() {
            return None;
        }
        let parent_node_id = node.try_parent()?;
        let parent = self.arena.node(parent_node_id);
        Some(BufferBackupSnapshot {
            node_id: node.id,
            parent_node_id: parent.id,
            parent_is_root: parent.is_root(),
            parent_last_hash: parent.get_last_hash_value().map(str::to_string),
            token_ids: K::raw_token_ids(node.key.as_ref()).into_owned(),
            media_boundaries: K::media_boundaries(node.key.as_ref()),
            extra_key: node.namespace.extra_key().map(str::to_string),
            cache_salt: node.namespace.cache_salt().map(str::to_string),
            is_bigram: K::IS_BIGRAM,
            hash_values,
            prefix_keys: pass_prefix_keys.then(|| self.arena.prefix_hash_values(node.parent)),
        })
    }

    pub fn validate_buffer_backup(
        &self,
        node_id: NodeId,
        expected_key_length: usize,
    ) -> Option<BufferBackupState> {
        let node_id = self.arena.resolve(node_id).ok()?;
        let node = self.arena.node(node_id);
        if !node.has_device_value(FULL) || node.key.atom_len() != expected_key_length {
            return None;
        }
        let parent_node_id = node.try_parent()?;
        let parent = self.arena.node(parent_node_id);
        Some(BufferBackupState {
            parent_node_id: parent.id,
            parent_is_root: parent.is_root(),
            parent_last_hash: parent.get_last_hash_value().map(str::to_string),
        })
    }

    /// Hash every node built while storage was disabled.
    pub fn backfill_missing_hash_values(&mut self) -> usize {
        let root_id = self.arena.root();
        let mut filled = 0;
        for node_id in self.collect_all_nodes_() {
            if node_id == root_id || self.arena.node(node_id).hash_value.is_some() {
                continue;
            }
            let hash_values = self.arena.compute_node_hash_values(node_id, self.page_size);
            self.arena.node_mut(node_id).hash_value = Some(hash_values);
            filled += 1;
        }
        filled
    }

    /// The NodeId anchoring matches; the single root serves every namespace.
    pub fn root_node_handle(&self, _extra_key: Option<&str>) -> NodeId {
        self.arena.node(self.arena.root()).id
    }

    /// The chain's logical-page rotation, or None on the root/unsharded nodes.
    pub fn rotation_base_of(&self, node_id: NodeId) -> Result<Option<i64>, NodeAccessError> {
        let node_id = self.arena.resolve(node_id)?;
        Ok(self.arena.node(node_id).rotation_base)
    }

    /// The rotation of the child that the key's first page would extend.
    pub fn rotation_base_below(
        &self,
        node_id: NodeId,
        namespace: KeyNamespaceRef<'_>,
        key: &K,
    ) -> Result<Option<i64>, NodeAccessError> {
        let node_id = self.arena.resolve(node_id)?;
        if key.atom_len() == 0 {
            return Ok(None);
        }
        Ok(self
            .arena
            .child_on_page_in_namespace(node_id, namespace, key.page_at(0, self.page_size))
            .and_then(|child_id| self.arena.node(child_id).rotation_base))
    }

    /// The rotation base plus the node's first position-page: the shard owner
    /// of its first page, which host backups draw their slots from.
    pub fn rotation_phase_of(&self, node_id: NodeId) -> Result<Option<i64>, NodeAccessError> {
        Ok(self.rotation_phase_(self.arena.resolve(node_id)?))
    }

    /// Logical-page KV sharding: the node's rotation base plus its first
    /// position-page; host backups draw slots of the same owners, and a free
    /// of its device value types its pages by it.
    pub(crate) fn rotation_phase_(&self, node_idx: NodeIdx_) -> Option<i64> {
        let mut node = self.arena.node(node_idx);
        let rotation_base = node.rotation_base?;
        let mut prefix_len = 0;
        while !node.is_root() {
            node = self.arena.node(node.parent());
            prefix_len += node.key.atom_len();
        }
        Some(rotation_base + (prefix_len / self.page_size) as i64)
    }

    /// Return input indices in depth-first, subtree-weight order.
    pub fn dfs_weight_order(&self, node_ids: &[NodeId]) -> Result<Vec<usize>, NodeAccessError> {
        let mut node_to_indices: HashMap<NodeIdx_, Vec<usize>> = HashMap::new();
        for (index, &node_id) in node_ids.iter().enumerate() {
            let node_id = self.arena.resolve(node_id)?;
            node_to_indices.entry(node_id).or_default().push(index);
        }

        let mut node_to_weight: HashMap<NodeIdx_, usize> = HashMap::new();
        for (&node_id, indices) in &node_to_indices {
            let mut cursor = node_id;
            loop {
                *node_to_weight.entry(cursor).or_default() += indices.len();
                let Some(parent) = self.arena.node(cursor).try_parent() else {
                    break;
                };
                cursor = parent;
            }
        }

        let mut order = Vec::with_capacity(node_ids.len());
        let mut stack = vec![(self.arena.root(), false)];
        while let Some((node_id, emit)) = stack.pop() {
            if emit {
                if let Some(indices) = node_to_indices.get(&node_id) {
                    order.extend(indices);
                }
                continue;
            }

            stack.push((node_id, true));
            let mut children: Vec<NodeIdx_> = self
                .arena
                .node(node_id)
                .children
                .values()
                .copied()
                .filter(|child| node_to_weight.contains_key(child))
                .collect();
            children.sort_by(|left, right| {
                node_to_weight[right]
                    .cmp(&node_to_weight[left])
                    .then_with(|| {
                        self.arena
                            .node(*left)
                            .creation_counter
                            .cmp(&self.arena.node(*right).creation_counter)
                    })
            });
            stack.extend(children.into_iter().rev().map(|child| (child, false)));
        }
        Ok(order)
    }

    pub fn build_backup_kv_action(&self, node_id: NodeId) -> Result<BackupKV, NodeAccessError> {
        let node_id = self.arena.resolve(node_id)?;
        Ok(self.build_backup_kv_action_(self.arena.node(node_id), false))
    }

    /// Queued backups already hold the ancestors from the previous walk step.
    fn insert_backup_action_(&self, state: &mut InsertWalkState<K>, node_id: NodeIdx_) -> BackupKV {
        let node = self.arena.node(node_id);
        if self.enable_external_cache_linker {
            return self.build_backup_kv_action_(node, /* write_back = */ false);
        }
        let stop_at = state.backup_chain_tail.replace(node.id);
        self.build_backup_chain_(node, stop_at)
    }

    /// Build the backup action for a node; write-through also chains its
    /// unbacked ancestors.
    pub(crate) fn build_backup_kv_action_(&self, node: &Node<K>, write_back: bool) -> BackupKV {
        if write_back {
            return BackupKV {
                node_ids: vec![node.id],
            };
        }
        self.build_backup_chain_(node, /* stop_at = */ None)
    }

    /// The node and its unbacked ancestors below `stop_at`, ancestors first.
    fn build_backup_chain_(&self, node: &Node<K>, stop_at: Option<NodeId>) -> BackupKV {
        let mut chain = vec![node.id];
        let mut ancestor = node.try_parent();
        while let Some(ancestor_idx) = ancestor {
            let ancestor_node = self.arena.node(ancestor_idx);
            if Some(ancestor_node.id) == stop_at
                || ancestor_node.is_root()
                || ancestor_node.backuped()
                || ancestor_node.external_cache_stored
                || (self.enable_external_cache_linker
                    && ancestor_node.write_through_pending_id.is_some())
            {
                break;
            }
            chain.push(ancestor_node.id);
            ancestor = ancestor_node.try_parent();
        }
        // write_through: Ancestors first to preserve backup invariant
        chain.reverse();
        BackupKV { node_ids: chain }
    }

    /// Commit each component's HiCache transfers onto the node.
    pub fn commit_hicache_transfers(
        &mut self,
        node_id: NodeId,
        phase: CacheTransferPhase,
        comp_xfers: HashMap<ComponentType, Vec<PoolTransfer>>,
        cache_actions: &mut CacheActions,
        mut insert_result: Option<&mut InsertResult>,
        pool_storage_result: Option<&PoolTransferResult>,
    ) -> Result<(), NodeAccessError> {
        let node_id = self.arena.resolve(node_id)?;
        self.validate_pool_transfer_handles(comp_xfers.values().flatten())?;
        if let Some(insert_result) = insert_result.as_deref() {
            if let Some(last_device_node_id) = insert_result.last_device_node_id {
                self.arena.resolve(last_device_node_id)?;
            }
            if let Some(inserted_host_node) = insert_result.inserted_host_node {
                self.arena.resolve(inserted_host_node)?;
            }
        }
        for (component_type, transfers) in comp_xfers {
            self.component_by_type_(component_type)
                .commit_hicache_transfer(
                    self,
                    node_id,
                    phase,
                    transfers,
                    cache_actions,
                    insert_result.as_deref_mut(),
                    pool_storage_result,
                );
        }
        Ok(())
    }

    /// Commit a successful backup to the node.
    pub fn commit_backup(
        &mut self,
        node_id: NodeId,
        host_indices: Tensor,
        comp_xfers: HashMap<ComponentType, Vec<PoolTransfer>>,
    ) -> Result<(), NodeAccessError> {
        let node_id = self.arena.resolve(node_id)?;
        self.validate_pool_transfer_handles(comp_xfers.values().flatten())?;
        let mut cache_actions: CacheActions = Vec::new();
        if host_indices.numel() > 0 {
            let kv_xfer = PoolTransfer {
                name: PoolName::Kv,
                host_indices: Some(host_indices),
                ..Default::default()
            };
            self.component_by_type_(BASE_COMPONENT_TYPE)
                .commit_hicache_transfer(
                    self,
                    node_id,
                    CacheTransferPhase::BackupHost,
                    vec![kv_xfer],
                    &mut cache_actions,
                    /* insert_result = */ None,
                    /* pool_storage_result = */ None,
                );
        }
        for (component_type, transfers) in comp_xfers {
            self.component_by_type_(component_type)
                .commit_hicache_transfer(
                    self,
                    node_id,
                    CacheTransferPhase::BackupHost,
                    transfers,
                    &mut cache_actions,
                    /* insert_result = */ None,
                    /* pool_storage_result = */ None,
                );
        }
        assert!(cache_actions.is_empty()); // BACKUP_HOST emits no actions
        // The controller marks the transfer pending after this commit. Register
        // the duplicate in finish_write_through, once its acknowledgment also
        // establishes the ancestor-first order of any intervening split.
        Ok(())
    }

    /// Commit a successful H->D load-back onto the node; the SWA full->swa mapping
    /// rebuild is deferred to the orchestration layer.
    pub fn commit_load_back(
        &mut self,
        node_id: NodeId,
        device_indices: Tensor,
        mut kv_xfer: PoolTransfer,
        comp_xfers: HashMap<ComponentType, Vec<PoolTransfer>>,
    ) -> Result<CacheActions, NodeAccessError> {
        let anchor_id = node_id;
        let node_id = self.arena.resolve(node_id)?;
        let loaded_node_indices = kv_xfer
            .nodes_to_load
            .iter()
            .flatten()
            .map(|&loaded_id| self.arena.resolve(loaded_id))
            .collect::<Result<Vec<_>, _>>()?;
        self.validate_pool_transfer_handles(comp_xfers.values().flatten())?;
        let mut cache_actions: CacheActions = Vec::new();
        kv_xfer.device_indices = Some(device_indices);
        let nodes_to_load = kv_xfer.nodes_to_load.clone();
        if self.is_write_back {
            // Pin Full KV host slots against duplicate reclaim until the ack.
            // Auxiliary pools have independent host locks and may legitimately
            // load the same radix node under a different anchor.
            for (&pinned_id, &pinned_idx) in
                nodes_to_load.iter().flatten().zip(&loaded_node_indices)
            {
                let pinned = self.arena.node_mut(pinned_idx);
                assert!(
                    pinned.load_back_pending_id.is_none_or(|id| id == anchor_id),
                    "node {pinned_id} pinned by load-back {:?}, new anchor {anchor_id}",
                    pinned.load_back_pending_id
                );
                pinned.load_back_pending_id = Some(anchor_id);
                self.update_evictable_leaf_sets_(pinned_idx);
            }
        }
        self.component_by_type_(BASE_COMPONENT_TYPE)
            .commit_hicache_transfer(
                self,
                node_id,
                CacheTransferPhase::LoadBack,
                vec![kv_xfer],
                &mut cache_actions,
                /* insert_result = */ None,
                /* pool_storage_result = */ None,
            );
        for loaded_idx in loaded_node_indices {
            self.record_store_event_(loaded_idx, StorageMedium::Gpu, /* session_id = */ None);
        }
        for (component_type, transfers) in comp_xfers {
            self.component_by_type_(component_type)
                .commit_hicache_transfer(
                    self,
                    node_id,
                    CacheTransferPhase::LoadBack,
                    transfers,
                    &mut cache_actions,
                    /* insert_result = */ None,
                    /* pool_storage_result = */ None,
                );
        }
        self.update_evictable_leaf_sets_(node_id);
        Ok(cache_actions)
    }

    /// Finalize load-back state along the anchor's root path.
    ///
    /// Write-back clears matching Full KV source pins. Write-through has no
    /// pins, but both policies refresh Full host/device duplicate tracking once
    /// the device copies are visible.
    pub fn finish_load_back(&mut self, anchor_node_id: NodeId) -> Result<(), NodeAccessError> {
        let mut node_id = Some(self.arena.resolve(anchor_node_id)?);
        while let Some(idx) = node_id {
            if self.arena.node(idx).is_root() {
                break;
            }
            if self.is_write_back {
                if self.arena.node(idx).load_back_pending_id != Some(anchor_node_id) {
                    node_id = self.arena.node(idx).try_parent();
                    continue;
                }
                self.arena.node_mut(idx).load_back_pending_id = None;
                // The pin blocked leaf-set membership; re-evaluate it.
                self.update_evictable_leaf_sets_(idx);
            }
            self.update_full_coexisting_host_tracking_(idx);
            node_id = self.arena.node(idx).try_parent();
        }
        Ok(())
    }

    /// Mark every node covered by one in-flight write-through backup, and return
    /// them ancestors first: publish links each host store event to its parent.
    pub fn mark_write_through_pending(
        &mut self,
        node_ids: Vec<NodeId>,
        ack_id: NodeId,
    ) -> Result<Vec<NodeId>, NodeAccessError> {
        let node_indices = node_ids
            .into_iter()
            .map(|node_id| {
                self.arena
                    .resolve(node_id)
                    .map(|node_idx| (node_id, node_idx))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let mut marked: Vec<(usize, NodeId)> = Vec::with_capacity(node_indices.len());
        for (node_id, node_idx) in node_indices {
            let depth = self.depth_from_root_(node_idx);
            let node = self.arena.node(node_idx);
            match node.write_through_pending_id {
                None => self.arena.node_mut(node_idx).write_through_pending_id = Some(ack_id),
                Some(pending_id) if pending_id == ack_id => {}
                // An earlier copy in the same batch covers the node.
                Some(_) => assert!(
                    self.is_round_write_pending_(node),
                    "node {} is already pending under a different write-through ack",
                    node.id
                ),
            }
            marked.push((depth, node_id));
        }
        marked.sort_unstable();
        Ok(marked.into_iter().map(|(_, node_id)| node_id).collect())
    }

    fn depth_from_root_(&self, node_idx: NodeIdx_) -> usize {
        let mut depth = 0;
        let mut node = self.arena.node(node_idx);
        while !node.is_root() {
            depth += 1;
            node = self.arena.node(node.parent());
        }
        depth
    }

    /// Build transfers for a node with no stored or pending external copy.
    pub fn build_external_linker_offload_transfers(
        &self,
        node_id: NodeId,
    ) -> Result<Option<Vec<PoolTransfer>>, NodeAccessError> {
        let node_id = self.arena.resolve(node_id)?;
        if !Self::needs_external_linker_offload_(self.arena.node(node_id)) {
            return Ok(None);
        }

        let transfers = self
            .components
            .iter()
            .filter_map(|component| component.build_external_linker_offload_transfer(self, node_id))
            .collect();
        Ok(Some(transfers))
    }

    fn needs_external_linker_offload_(node: &Node<K>) -> bool {
        !node.external_cache_stored && node.write_through_pending_id.is_none()
    }

    /// Mark the path from `from_node_id` to, but excluding, `until_node_id` as
    /// available in the external cache.
    pub fn mark_external_cache_stored_path(
        &mut self,
        from_node_id: NodeId,
        until_node_id: NodeId,
    ) -> Result<(), TreeCoreRuntimeError> {
        let from = self.arena.resolve(from_node_id)?;
        let until = self.arena.resolve(until_node_id)?;
        let mut path = Vec::new();
        let mut current = from;
        while current != until {
            let node = self.arena.node(current);
            let Some(parent) = node.try_parent() else {
                return Err(TreeCoreRuntimeError::ExternalCachePathNotAncestor {
                    from_node_id,
                    until_node_id,
                });
            };
            path.push(current);
            current = parent;
        }
        for node_id in path {
            self.arena.node_mut(node_id).external_cache_stored = true;
        }
        Ok(())
    }

    /// Publish an accepted external offload as pending.
    pub fn mark_external_linker_offload_pending(
        &mut self,
        node_id: NodeId,
    ) -> Result<(), TreeCoreRuntimeError> {
        let node_idx = self.arena.resolve(node_id)?;
        let node = self.arena.node(node_idx);
        if !Self::needs_external_linker_offload_(node) {
            return Err(TreeCoreRuntimeError::InvalidExternalCacheOffloadState {
                node_id,
                stored: node.external_cache_stored,
                pending_id: node.write_through_pending_id,
            });
        }
        self.arena.node_mut(node_idx).write_through_pending_id = Some(node_id);
        Ok(())
    }

    /// Finalize external-store state for an offload and its split fragments.
    pub fn finish_external_linker_offload(
        &mut self,
        node_ids: &[NodeId],
        ack_id: NodeId,
        success: bool,
    ) -> Result<(), TreeCoreRuntimeError> {
        let node_indices = node_ids
            .iter()
            .map(|&node_id| self.arena.resolve(node_id))
            .collect::<Result<Vec<_>, _>>()?;
        for (&node_id, &node_idx) in node_ids.iter().zip(&node_indices) {
            let node = self.arena.node(node_idx);
            if node.write_through_pending_id != Some(ack_id) {
                return Err(TreeCoreRuntimeError::InvalidExternalCacheOffloadState {
                    node_id,
                    stored: node.external_cache_stored,
                    pending_id: node.write_through_pending_id,
                });
            }
        }
        for node_id in node_indices {
            let node = self.arena.node_mut(node_id);
            node.write_through_pending_id = None;
            node.external_cache_stored |= success;
        }
        Ok(())
    }

    /// Clear the write-through-pending mark (when it matches ack_id) and record the
    /// host store event for each acked node.
    pub fn finish_write_through(
        &mut self,
        node_ids: Vec<NodeId>,
        ack_id: usize,
    ) -> Result<(), NodeAccessError> {
        let node_indices = node_ids
            .into_iter()
            .map(|node_id| self.arena.resolve(node_id))
            .collect::<Result<Vec<_>, _>>()?;
        // mark_write_back_queued already registered a batch's copies.
        let queued_copy = self
            .arena
            .resolve(ack_id)
            .is_ok_and(|ack_idx| self.arena.node(ack_idx).write_back_queued);
        for node_idx in node_indices {
            let node = self.arena.node_mut(node_idx);
            if node.write_through_pending_id == Some(ack_id) {
                node.write_through_pending_id = None;
                if !queued_copy {
                    self.update_full_coexisting_host_tracking_(node_idx);
                }
            }
            // A queued SWA backup can cover an ancestor whose settled Full
            // host copy was reclaimed before this ack. Do not republish it.
            if self.arena.node(node_idx).has_host_value(FULL) {
                self.record_store_event_(
                    node_idx,
                    StorageMedium::Cpu,
                    /* session_id = */ None,
                );
            }
        }
        Ok(())
    }

    /// Snapshot matched nodes and their spans without splitting or refreshing them.
    fn collect_matched_spans_(
        &self,
        key: &K,
        namespace: KeyNamespaceRef<'_>,
        end: usize,
    ) -> Vec<(NodeIdx_, usize, usize)> {
        let mut spans = Vec::new();
        let mut node_id = self.arena.root();
        let mut pos = 0;
        while pos < end && key.atom_len() - pos >= self.page_size {
            let Some(child_id) = self.arena.child_on_page_in_namespace(
                node_id,
                namespace,
                key.page_at(pos, self.page_size),
            ) else {
                break;
            };
            let child = self.arena.node(child_id);
            if !child.has_device_value(FULL) && !child.has_host_value(FULL) {
                break;
            }
            let prefix_len = key.match_len(pos, &child.key, self.page_size);
            if prefix_len == 0 {
                break;
            }
            spans.push((child_id, pos, prefix_len));
            if prefix_len < child.key.atom_len() {
                break;
            }
            node_id = child_id;
            pos += prefix_len;
        }
        spans
    }

    fn validate_swa_span_(
        &self,
        key: &K,
        start: usize,
        end: usize,
        component_type: ComponentType,
    ) -> Result<(), String> {
        if !self.is_window_slot(component_type) {
            return Err("SWA component is not enabled".into());
        }
        if start > end || end > key.atom_len() {
            return Err(format!(
                "invalid SWA span [{start}, {end}) for key length {}",
                key.atom_len()
            ));
        }
        Ok(())
    }

    /// Maximal SWA-device-tombstoned ranges within the requested key span.
    /// Host-backed FULL nodes remain traversable; an absent FULL copy stops the walk.
    pub fn swa_tombstone_ranges(
        &self,
        key: &K,
        namespace: KeyNamespaceRef<'_>,
        start: usize,
        end: usize,
    ) -> Result<Vec<(usize, usize)>, String> {
        let window = self
            .slot_of_family(Family::Window)
            .ok_or_else(|| "SWA component is not enabled".to_owned())?;
        self.swa_tombstone_ranges_for(key, namespace, start, end, window)
    }

    /// Maximal tombstoned ranges for a specific window slot within `[start, end)`.
    pub fn swa_tombstone_ranges_for(
        &self,
        key: &K,
        namespace: KeyNamespaceRef<'_>,
        start: usize,
        end: usize,
        component_type: ComponentType,
    ) -> Result<Vec<(usize, usize)>, String> {
        self.validate_swa_span_(key, start, end, component_type)?;
        let mut ranges: Vec<(usize, usize)> = Vec::new();
        if start == end {
            return Ok(ranges);
        }
        for (child_id, pos, prefix_len) in self.collect_matched_spans_(key, namespace, end) {
            let seg_end = pos + prefix_len;
            if seg_end <= start || self.arena.has_device_value(child_id, component_type) {
                continue;
            }
            let lo = start.max(pos);
            let hi = end.min(seg_end);
            if let Some(last) = ranges.last_mut()
                && last.1 == lo
            {
                last.1 = hi;
            } else {
                ranges.push((lo, hi));
            }
            if hi >= end {
                break;
            }
        }
        Ok(ranges)
    }

    /// Publish loaded SWA slots into an existing tombstoned span.
    /// Validate the entire operation before splitting or publishing any values.
    /// The caller must supply values on the tree's device; Python bindings check this.
    pub fn attach_swa_window(
        &mut self,
        key: &K,
        namespace: KeyNamespaceRef<'_>,
        window_start: usize,
        window_end: usize,
        swa_values: &Tensor,
    ) -> Result<CacheActions, String> {
        let window = self
            .slot_of_family(Family::Window)
            .ok_or_else(|| "SWA component is not enabled".to_owned())?;
        self.attach_swa_window_for(key, namespace, window_start, window_end, swa_values, window)
    }

    /// Publish loaded window slots for an explicit window component into a tombstoned span.
    pub fn attach_swa_window_for(
        &mut self,
        key: &K,
        namespace: KeyNamespaceRef<'_>,
        window_start: usize,
        window_end: usize,
        swa_values: &Tensor,
        component_type: ComponentType,
    ) -> Result<CacheActions, String> {
        self.validate_swa_span_(key, window_start, window_end, component_type)?;
        if swa_values.kind() != Kind::Int64 {
            return Err("attach_swa_window requires int64 values".to_owned());
        }
        if swa_values.size() != [((window_end - window_start) as i64)] {
            return Err(format!(
                "attach_swa_window size mismatch: got {:?} for [{window_start}, {window_end})",
                swa_values.size()
            ));
        }
        if window_start == window_end {
            return Ok(Vec::new());
        }
        // Buffer-mode staging rounds the SWA window to complete tree pages;
        // matched prefixes and storage-hit lengths use those same logical pages.
        // Splitting at an unaligned offset would break the radix page keys.
        if !window_start.is_multiple_of(self.page_size)
            || !window_end.is_multiple_of(self.page_size)
        {
            return Err("attach_swa_window boundaries must be page aligned".into());
        }
        let spans = self.collect_matched_spans_(key, namespace, window_end);
        let mut covered = window_start;
        for &(child_id, pos, prefix_len) in &spans {
            if pos + prefix_len <= window_start {
                continue;
            }
            if self.arena.has_device_value(child_id, component_type) {
                return Err(format!(
                    "attach_swa_window over live SWA at [{}, {})",
                    window_start.max(pos),
                    window_end.min(pos + prefix_len)
                ));
            }
            covered = window_end.min(pos + prefix_len);
        }
        if covered != window_end {
            return Err(format!(
                "attach_swa_window covered {covered} of [{window_start}, {window_end})"
            ));
        }

        let mut actions: CacheActions = Vec::new();
        for (child_id, pos, prefix_len) in spans {
            let seg_end = window_end.min(pos + prefix_len);
            if seg_end <= window_start {
                continue;
            }
            let seg_start = window_start.max(pos);
            let mut target = child_id;
            if seg_start > pos {
                // The original handle remains on the suffix, our target.
                let (_, action) = self.split_node_(target, seg_start - pos);
                if let Some(action) = action {
                    actions.push(Box::new(action));
                }
            }
            if seg_start + self.arena.node(target).key.atom_len() > seg_end {
                let (fragment, action) = self.split_node_(target, seg_end - seg_start);
                if let Some(action) = action {
                    actions.push(Box::new(action));
                }
                target = fragment;
            }
            let values = swa_values
                .narrow(
                    0,
                    (seg_start - window_start) as i64,
                    (seg_end - seg_start) as i64,
                )
                .copy();
            self.set_component_device_value_(target, component_type, values);
        }
        Ok(actions)
    }

    /// Store an auxiliary component's device value onto a node and restamp
    /// its LRU.
    pub fn set_component_device_value(
        &mut self,
        node_id: NodeId,
        component_type: ComponentType,
        value: Tensor,
    ) -> Result<(), NodeAccessError> {
        let node_idx = self.arena.resolve(node_id)?;
        self.assert_component_enabled_(component_type);
        self.set_component_device_value_(node_idx, component_type, value);
        Ok(())
    }

    /// Slot-keyed aux store (internal): set the device value and restamp the LRU.
    pub(crate) fn set_component_device_value_(
        &mut self,
        node_id: NodeIdx_,
        component_type: ComponentType,
        value: Tensor,
    ) {
        assert!(
            component_type != BASE_COMPONENT_TYPE,
            "set_component_device_value: auxiliary components only"
        );
        if component_type == MAMBA && self.arena.has_host_value(node_id, MAMBA) {
            self.mamba_host_duplicates += 1;
        }
        self.arena.set_device_value(node_id, component_type, value);
        let tokens = self.component_reclaimable_value_len_(node_id, component_type);
        let host_lru = self.host_lru_list_mut(component_type);
        if host_lru.in_list(Some(node_id)) {
            host_lru.remove_node(node_id);
        }
        self.device_lru_list_mut(component_type).insert_mru(node_id);
        if let Some(window_idx) = self.joint_window_ordinal(component_type)
            && self.joint_lru.is_some()
        {
            let tick = self.arena.get_and_bump_access_counter();
            self.joint_lru
                .as_mut()
                .expect("checked above")
                .set_window_tick(window_idx, node_id, tick);
        }
        // A value materialized under lock is protected; the last release
        // moves it to evictable.
        if self.arena.device_lock_ref(node_id, component_type) > 0 {
            self.inc_protected_size(component_type, tokens);
        } else {
            self.inc_evictable_size(component_type, tokens);
        }
    }

    /// Logical radix-key lengths for transfer nodes, preserving caller order.
    pub fn get_node_key_lengths(&self, node_ids: &[NodeId]) -> Result<Vec<usize>, NodeAccessError> {
        node_ids
            .iter()
            .map(|&node_id| {
                let node_id = self.arena.resolve(node_id)?;
                Ok(self.arena.node(node_id).key.atom_len())
            })
            .collect()
    }

    /// The component's device value on the node, or None if evicted.
    pub fn get_component_device_value(
        &self,
        node_id: NodeId,
        component_type: ComponentType,
    ) -> Result<Option<&Tensor>, NodeAccessError> {
        let node_id = self.arena.resolve(node_id)?;
        self.assert_component_enabled_(component_type);
        Ok(self.arena.try_device_value(node_id, component_type))
    }

    /// Whether the component's data is device-evicted but host-backed.
    pub fn component_has_host_value_only(
        &self,
        node_id: NodeId,
        component_type: ComponentType,
    ) -> Result<bool, NodeAccessError> {
        let node_idx = self.arena.resolve(node_id)?;
        self.assert_component_enabled_(component_type);
        Ok(!self.arena.has_device_value(node_idx, component_type)
            && self.arena.has_host_value(node_idx, component_type))
    }

    /// Read-only check of the host invariants required by write-through.
    /// The administrative caller must first drain in-flight cache operations.
    pub fn is_write_through_compatible(&self) -> bool {
        for node_id in self.collect_all_nodes_() {
            let node = self.arena.node(node_id);
            if node.is_root() {
                continue;
            }
            if !node.has_host_value(FULL) {
                if self.components.iter().any(|component| {
                    let ct = component.component_type();
                    ct != FULL && node.has_host_value(ct)
                }) {
                    return false;
                }
            } else {
                let parent = self.arena.node(node.parent());
                if !parent.is_root() && !parent.has_host_value(FULL) {
                    return false;
                }
            }
        }
        true
    }

    /// Verify tree-structure, leaf-set, LRU, size, and ongoing-op invariants; raise
    /// AssertionError on any violation. ongoing_* args are (id, node_id) pairs.
    pub fn sanity_check(
        &self,
        ongoing_write_through: &[(i64, NodeId)],
        ongoing_load_back: &[(i64, NodeId)],
    ) {
        if let Err(message) = self.try_sanity_check(ongoing_write_through, ongoing_load_back) {
            self.pretty_print();
            panic!("{message}");
        }
    }

    /// Fallible variant of [`Self::sanity_check`] for language bindings.
    pub fn try_sanity_check(
        &self,
        ongoing_write_through: &[(i64, NodeId)],
        ongoing_load_back: &[(i64, NodeId)],
    ) -> Result<(), String> {
        let mut errors: Vec<String> = Vec::new();
        let all_nodes = self.collect_all_nodes_();
        let all_node_set: HashSet<NodeIdx_> = all_nodes.iter().copied().collect();

        // ── PART 1: Tree Structure ──
        // The single root: value-less, protected, parent-less, no node-level edges.
        let root_idx = self.arena.root();
        let root = self.arena.node(root_idx);
        for i in 0..self.components.len() {
            let ct = self.components[i].component_type();
            if root.has_device_value(ct) {
                errors.push(format!(
                    "[Root] root {root_idx} holds a {ct:?} device value"
                ));
            }
            if root.has_host_value(ct) {
                errors.push(format!("[Root] root {root_idx} holds a {ct:?} host value"));
            }
            if root.device_lock_ref(ct) == 0 {
                errors.push(format!("[Root] root {root_idx} {ct:?} lock_ref=0"));
            }
        }
        if root.try_parent().is_some() {
            errors.push(format!("[Root] root {root_idx} has a parent pointer"));
        }
        // Leaf sets aside, every live arena slot must be tree-reachable.
        let orphans: Vec<NodeIdx_> = self
            .arena
            .live_ids()
            .filter(|id| !all_node_set.contains(id))
            .collect();
        if !orphans.is_empty() {
            errors.push(format!(
                "[Tree] {} orphaned live nodes: {:?}",
                orphans.len(),
                &orphans[..orphans.len().min(5)]
            ));
        }
        for (&node_handle, hashes) in &self.namespaced_event_hashes {
            let Ok(node_id) = self.arena.resolve(node_handle) else {
                errors.push(format!(
                    "[Events] event hashes reference freed node {node_handle}"
                ));
                continue;
            };
            let node = self.arena.node(node_id);
            if node.namespace == KeyNamespace::default() {
                errors.push(format!(
                    "[Events] default-namespace node {node_handle} carries event hashes"
                ));
            }
            let expected_pages = node.key.atom_len().div_ceil(self.page_size);
            if hashes.len() != expected_pages {
                errors.push(format!(
                    "[Events] node {node_handle} has {} event hashes for {expected_pages} pages",
                    hashes.len()
                ));
            }
        }
        // Parent ↔ child bidirectional consistency
        for &node_id in &all_nodes {
            for ((edge_namespace, edge_key), &child_id) in &self.arena.node(node_id).children {
                let child = self.arena.node(child_id);
                let child_parent = child.try_parent();
                if child_parent != Some(node_id) {
                    errors.push(format!(
                        "[Tree] child {child_id} parent={child_parent:?}, expected {node_id}"
                    ));
                }
                if child.key.atom_len() == 0 {
                    errors.push(format!("[Tree] node {child_id} has an empty key"));
                    continue;
                }
                if !child.key.atom_len().is_multiple_of(self.page_size) {
                    errors.push(format!("[Tree] node {child_id} key is not page-aligned"));
                    continue;
                }
                // The edge key must be the child's own namespaced child key.
                if *edge_key != child.key.child_key(self.page_size) {
                    errors.push(format!(
                        "[Tree] child {child_id} not mapped under its own child key"
                    ));
                }
                if *edge_namespace != child.namespace {
                    errors.push(format!(
                        "[Tree] child {child_id} namespace {:?} filed under {edge_namespace:?}",
                        child.namespace
                    ));
                }
                // Namespaces partition at the root; below it children inherit.
                if !self.arena.node(node_id).is_root()
                    && child.namespace != self.arena.node(node_id).namespace
                {
                    errors.push(format!(
                        "[Tree] child {child_id} namespace differs from its parent's"
                    ));
                }
                if let Some(value) = child.try_device_value(FULL)
                    && value.size()[0] as usize != child.key.atom_len()
                {
                    errors.push(format!(
                        "[Tree] node {child_id} Full value length {} != key length {}",
                        value.size()[0],
                        child.key.atom_len()
                    ));
                }
                if let Some(value) = child.try_host_value(FULL)
                    && value.size()[0] as usize != child.key.atom_len()
                {
                    errors.push(format!(
                        "[Tree] node {child_id} Full host value length {} != key length {}",
                        value.size()[0],
                        child.key.atom_len()
                    ));
                }
            }
        }

        // ── PART 2: Per-node state machine and leaf qualification ──
        let mut expected_dev_leaves: HashSet<NodeIdx_> = HashSet::new();
        let mut expected_hst_leaves: HashSet<NodeIdx_> = HashSet::new();
        let mut expected_full_coexisting_host_nodes: HashSet<NodeIdx_> = HashSet::new();
        let mut expected_mamba_duplicates = 0;

        for &node_id in &all_nodes {
            if self.arena.node(node_id).is_root() {
                continue;
            }
            let node = self.arena.node(node_id);
            let full_dev = node.has_device_value(FULL);
            let full_hst = node.has_host_value(FULL);

            // Full is the tree backbone, so aux data requires Full data.
            for i in 0..self.components.len() {
                let ct = self.components[i].component_type();
                if ct == BASE_COMPONENT_TYPE {
                    continue;
                }
                if ct == MAMBA && node.has_device_value(ct) && node.has_host_value(ct) {
                    expected_mamba_duplicates += 1;
                }
                if node.has_device_value(ct) && !full_dev {
                    errors.push(format!(
                        "node {node_id} {ct:?} device present but Full.value=None"
                    ));
                }
                // Auxiliary host data may outlive Full host data under write-back.
                // Host-only mamba keeps Full on device and the checkpoint on host.
                let host_only_ok =
                    full_dev && self.components[i].host_only_checkpoint_counts_as_device();
                let excused = host_only_ok || (self.is_write_back && full_dev);
                if node.has_host_value(ct) && !full_hst && !excused {
                    errors.push(format!(
                        "node {node_id} {ct:?} host present but Full.host_value=None"
                    ));
                }
            }

            // Every node must keep Full data on at least one layer.
            if !full_dev && !full_hst {
                errors.push(format!(
                    "node {node_id} dead: no Full device and no Full host"
                ));
            }

            // Parent prefixes must keep data whenever the child does.
            let parent_id = node.parent();
            if !self.arena.node(parent_id).is_root() {
                let parent = self.arena.node(parent_id);
                if full_dev && !parent.has_device_value(FULL) {
                    errors.push(format!(
                        "node {node_id} device present but parent {parent_id} evicted"
                    ));
                }
                if full_hst && !parent.has_host_value(FULL) && !self.is_write_back {
                    errors.push(format!(
                        "node {node_id} backed up but parent {parent_id} not backed up"
                    ));
                }
            }

            // Lock hierarchy must stay sane (the u32 counters cannot go negative).
            let full_lock = node.device_lock_ref(FULL);
            for i in 0..self.components.len() {
                let ct = self.components[i].component_type();
                let lock_ref = node.device_lock_ref(ct);
                if ct != BASE_COMPONENT_TYPE && full_lock < lock_ref {
                    errors.push(format!(
                        "node {node_id} full_lock={full_lock} < {ct:?}_lock={lock_ref}"
                    ));
                }
                // Locked tombstones are legal: segment locks count every
                // node in [start, boundary], data-bearing or not.
            }

            // Collect expected leaf qualification (single pass)
            if self.is_evictable_device_leaf_(node) {
                expected_dev_leaves.insert(node_id);
            }
            if self.is_evictable_host_leaf_(node) {
                expected_hst_leaves.insert(node_id);
            }
            if self.is_settled_full_coexisting_host_node_(node) {
                expected_full_coexisting_host_nodes.insert(node_id);
            }
        }

        // ── PART 3: Tracking structures ──

        // Device leaf set must match the expected leaves.
        let device_leaves: HashSet<NodeIdx_> = self.evictable_device_leaves.iter().collect();
        if device_leaves != expected_dev_leaves {
            let extra: Vec<NodeIdx_> = device_leaves
                .difference(&expected_dev_leaves)
                .copied()
                .take(5)
                .collect();
            let missing: Vec<NodeIdx_> = expected_dev_leaves
                .difference(&device_leaves)
                .copied()
                .take(5)
                .collect();
            if !extra.is_empty() {
                errors.push(format!("D-leaf extra: {extra:?}"));
            }
            if !missing.is_empty() {
                errors.push(format!("D-leaf missing: {missing:?}"));
            }
        }

        // Host leaf set must match the expected leaves.
        let host_leaves: HashSet<NodeIdx_> = self.evictable_host_leaves.iter().collect();
        if host_leaves != expected_hst_leaves {
            let extra: Vec<NodeIdx_> = host_leaves
                .difference(&expected_hst_leaves)
                .copied()
                .take(5)
                .collect();
            let missing: Vec<NodeIdx_> = expected_hst_leaves
                .difference(&host_leaves)
                .copied()
                .take(5)
                .collect();
            if !extra.is_empty() {
                errors.push(format!("H-leaf extra: {extra:?}"));
            }
            if !missing.is_empty() {
                errors.push(format!("H-leaf missing: {missing:?}"));
            }
        }

        if self.mamba_host_duplicates != expected_mamba_duplicates {
            errors.push(format!(
                "Mamba duplicate count mismatch: {} != {expected_mamba_duplicates}",
                self.mamba_host_duplicates
            ));
        }

        // Lazy tracking permits stale entries, but not missing or recycled ones.
        let full_coexisting_host_nodes: HashSet<NodeIdx_> =
            self.full_coexisting_host_nodes.iter().collect();
        let missing: Vec<NodeIdx_> = expected_full_coexisting_host_nodes
            .difference(&full_coexisting_host_nodes)
            .copied()
            .take(5)
            .collect();
        if !missing.is_empty() {
            errors.push(format!("Full host coexistence missing: {missing:?}"));
        }
        let ghosts: Vec<NodeIdx_> = full_coexisting_host_nodes
            .difference(&all_node_set)
            .copied()
            .take(5)
            .collect();
        if !ghosts.is_empty() {
            errors.push(format!("Full host coexistence ghosts: {ghosts:?}"));
        }

        // D-leaf ∩ H-leaf = ∅
        let overlap: Vec<NodeIdx_> = device_leaves.intersection(&host_leaves).copied().collect();
        if !overlap.is_empty() {
            errors.push(format!(
                "[Leaf] {} in both sets: {:?}",
                overlap.len(),
                &overlap[..overlap.len().min(5)]
            ));
        }

        // Stale nodes: leaf sets must only contain tree-reachable nodes
        let stale: Vec<NodeIdx_> = device_leaves.difference(&all_node_set).copied().collect();
        if !stale.is_empty() {
            errors.push(format!(
                "{} stale nodes in device_leaves: {:?}",
                stale.len(),
                &stale[..stale.len().min(5)]
            ));
        }
        let stale: Vec<NodeIdx_> = host_leaves.difference(&all_node_set).copied().collect();
        if !stale.is_empty() {
            errors.push(format!(
                "{} stale nodes in host_leaves: {:?}",
                stale.len(),
                &stale[..stale.len().min(5)]
            ));
        }

        // Per-component LRU tracking
        for i in 0..self.components.len() {
            let ct = self.components[i].component_type();
            let lru = self.device_lru_list(ct);
            let host_lru = self.host_lru_list(ct);
            if ct == BASE_COMPONENT_TYPE {
                // Full uses leaf sets, not LRU
                if lru.len() > 0 {
                    errors.push(format!("Full device LRU not empty: {}", lru.len()));
                }
                if host_lru.len() > 0 {
                    errors.push(format!("Full host LRU not empty: {}", host_lru.len()));
                }
                // Linked-list integrity
                lru.check_linked_list_(&format!("[device][{ct:?}]"), &mut errors);
                host_lru.check_linked_list_(&format!("[host][{ct:?}]"), &mut errors);
            } else {
                // Aux device values must match the device LRU; aux host-only
                // states must match the host LRU; never both at once.
                let mut device_count = 0;
                let mut host_only_count = 0;
                // A host lock delists its node, so locked nodes are exempt.
                let mut host_locked_listed = 0;
                for &node_id in &all_nodes {
                    if self.arena.node(node_id).is_root() {
                        continue;
                    }
                    let node = self.arena.node(node_id);
                    let has_device = node.has_device_value(ct);
                    if has_device != lru.in_list(Some(node_id)) {
                        errors.push(format!(
                            "{ct:?} device LRU mismatch at node {node_id}: value={has_device} in_lru={}",
                            lru.in_list(Some(node_id))
                        ));
                    }
                    let host_only = !has_device && node.has_host_value(ct);
                    let host_listed = host_lru.in_list(Some(node_id));
                    let host_locked = node.host_lock_ref(ct) > 0;
                    if host_locked {
                        host_locked_listed += host_listed as usize;
                    } else if host_only != host_listed {
                        errors.push(format!(
                            "{ct:?} host LRU mismatch at node {node_id}: host_only={host_only} in_lru={host_listed}"
                        ));
                    }
                    if lru.in_list(Some(node_id)) && host_lru.in_list(Some(node_id)) {
                        errors.push(format!("{ct:?} node {node_id} in both device and host LRU"));
                    }
                    device_count += has_device as usize;
                    host_only_count += (host_only && !host_locked) as usize;
                }
                if device_count != lru.len() {
                    errors.push(format!(
                        "{ct:?} device LRU: tree={device_count} != lru={}",
                        lru.len()
                    ));
                }
                let host_listed_count = host_lru.len().saturating_sub(host_locked_listed);
                if host_only_count != host_listed_count {
                    errors.push(format!(
                        "{ct:?} host LRU: tree={host_only_count} != lru={host_listed_count}"
                    ));
                }
                // Linked-list integrity
                lru.check_linked_list_(&format!("[device][{ct:?}]"), &mut errors);
                host_lru.check_linked_list_(&format!("[host][{ct:?}]"), &mut errors);
            }
        }

        // ── PART 4: Size Accounting ──
        for i in 0..self.components.len() {
            let ct = self.components[i].component_type();
            let mut evictable = 0usize;
            let mut protected = 0usize;
            for &node_id in &all_nodes {
                let node = self.arena.node(node_id);
                let tokens = self.components[i].reclaimable_value_len(node);
                if node.device_lock_ref(ct) > 0 {
                    protected += tokens;
                } else {
                    evictable += tokens;
                }
            }
            let recorded = self.component_state(ct);
            if recorded.evictable_size != evictable {
                errors.push(format!(
                    "[Size] {ct:?} evictable={} != recomputed={evictable}",
                    recorded.evictable_size
                ));
            }
            if recorded.protected_size != protected {
                errors.push(format!(
                    "[Size] {ct:?} protected={} != recomputed={protected}",
                    recorded.protected_size
                ));
            }
        }

        // ── PART 5: Ongoing Operations ──
        for &(op_id, node_id) in ongoing_write_through {
            match self.arena.resolve(node_id) {
                Err(_) => {
                    errors.push(format!("[Ongoing] write_through node {op_id} not in tree"));
                }
                Ok(idx) if self.arena.device_lock_ref(idx, FULL) == 0 => {
                    errors.push(format!("[Ongoing] write_through node {op_id} lock_ref=0"));
                }
                Ok(_) => {}
            }
        }
        for &(op_id, node_id) in ongoing_load_back {
            match self.arena.resolve(node_id) {
                Err(_) => {
                    errors.push(format!("[Ongoing] load_back node {op_id} not in tree"));
                }
                Ok(idx) if self.arena.device_lock_ref(idx, FULL) == 0 => {
                    errors.push(format!("[Ongoing] load_back node {op_id} lock_ref=0"));
                }
                Ok(_) => {}
            }
        }
        // Reject load-back pins that would survive their operation.
        let ongoing_load_ids: HashSet<NodeId> =
            ongoing_load_back.iter().map(|&(_, id)| id).collect();
        for &node_id in &all_nodes {
            let pending = self.arena.node(node_id).load_back_pending_id;
            if let Some(anchor) = pending
                && !ongoing_load_ids.contains(&anchor)
            {
                errors.push(format!(
                    "[Ongoing] node {node_id} load_back_pending_id={anchor} \
                     has no live load-back"
                ));
            }
        }

        if !errors.is_empty() {
            return Err(format!(
                "Sanity check FAILED ({} violations across {} nodes):\n{}",
                errors.len(),
                all_nodes.len(),
                errors
                    .iter()
                    .map(|e| format!("  {e}"))
                    .collect::<Vec<_>>()
                    .join("\n")
            ));
        }
        Ok(())
    }

    /// Every live node in the tree.
    pub(crate) fn collect_all_nodes_(&self) -> Vec<NodeIdx_> {
        let mut nodes: Vec<NodeIdx_> = Vec::new();
        // The visited guard keeps a corrupted (cyclic) tree from hanging the walk.
        let mut visited: HashSet<NodeIdx_> = HashSet::new();
        let mut stack: Vec<NodeIdx_> = vec![self.arena.root()];
        while let Some(node_id) = stack.pop() {
            if !visited.insert(node_id) {
                continue;
            }
            nodes.push(node_id);
            stack.extend(self.arena.node(node_id).children.values().copied());
        }
        nodes
    }
}

#[cfg(any(test, feature = "inspection"))]
impl<K: ChildKeyType> UnifiedTreeCore<K> {
    // Test-only inspection support for the backend-neutral Python suite.

    /// Whether the external node handle is currently live.
    pub fn inspect_contains_node(&self, node_id: NodeId) -> bool {
        self.arena.resolve(node_id).is_ok()
    }

    /// A materialized snapshot of the node's child handles.
    pub fn inspect_get_child_node_ids(
        &self,
        node_id: NodeId,
    ) -> Result<Vec<NodeId>, NodeAccessError> {
        let node_id = self.arena.resolve(node_id)?;
        Ok(self
            .arena
            .node(node_id)
            .children
            .values()
            .map(|&child_id| self.arena.node(child_id).id)
            .collect())
    }

    /// Logical radix-key length in key atoms.
    pub fn inspect_get_node_key_length(&self, node_id: NodeId) -> Result<usize, NodeAccessError> {
        let node_id = self.arena.resolve(node_id)?;
        Ok(self.arena.node(node_id).key.atom_len())
    }

    /// Materialized raw token ids spanned by the node key.
    pub fn inspect_get_node_token_ids(&self, node_id: NodeId) -> Result<Vec<i64>, NodeAccessError> {
        let node_id = self.arena.resolve(node_id)?;
        Ok(K::raw_token_ids(self.arena.node(node_id).key.as_ref()).into_owned())
    }

    /// Whether this core's key representation uses overlapping bigrams.
    pub fn inspect_is_node_key_bigram(&self, node_id: NodeId) -> Result<bool, NodeAccessError> {
        let node_id = self.arena.resolve(node_id)?;
        Ok(!self.arena.node(node_id).is_root() && K::IS_BIGRAM)
    }

    /// A shallow tensor snapshot of a component's host value.
    pub fn inspect_get_component_host_value(
        &self,
        node_id: NodeId,
        component_type: ComponentType,
    ) -> Result<Option<Tensor>, NodeAccessError> {
        let node_id = self.arena.resolve(node_id)?;
        self.assert_component_enabled_(component_type);
        Ok(self
            .arena
            .node(node_id)
            .try_host_value(component_type)
            .map(Tensor::shallow_clone))
    }

    /// A component's device lock count on a node.
    pub fn inspect_get_component_device_lock_ref(
        &self,
        node_id: NodeId,
        component_type: ComponentType,
    ) -> Result<u32, NodeAccessError> {
        let node_id = self.arena.resolve(node_id)?;
        self.assert_component_enabled_(component_type);
        Ok(self.arena.node(node_id).device_lock_ref(component_type))
    }

    /// A component's host lock count on a node.
    pub fn inspect_get_component_host_lock_ref(
        &self,
        node_id: NodeId,
        component_type: ComponentType,
    ) -> Result<u32, NodeAccessError> {
        let node_id = self.arena.resolve(node_id)?;
        self.assert_component_enabled_(component_type);
        Ok(self.arena.node(node_id).host_lock_ref(component_type))
    }

    /// A node's accumulated match count.
    pub fn inspect_get_node_hit_count(&self, node_id: NodeId) -> Result<i64, NodeAccessError> {
        let node_id = self.arena.resolve(node_id)?;
        Ok(self.arena.node(node_id).hit_count)
    }

    /// A node's in-flight write-through acknowledgement id.
    pub fn inspect_get_write_through_pending_id(
        &self,
        node_id: NodeId,
    ) -> Result<Option<usize>, NodeAccessError> {
        let node_id = self.arena.resolve(node_id)?;
        Ok(self.arena.node(node_id).write_through_pending_id)
    }

    /// Whether a node is known to be stored in the external cache.
    pub fn inspect_is_external_cache_stored(
        &self,
        node_id: NodeId,
    ) -> Result<bool, NodeAccessError> {
        let node_id = self.arena.resolve(node_id)?;
        Ok(self.arena.node(node_id).external_cache_stored)
    }

    /// Whether a node is in a component's device LRU.
    pub fn inspect_is_node_in_device_lru(
        &self,
        node_id: NodeId,
        component_type: ComponentType,
    ) -> Result<bool, NodeAccessError> {
        if self.try_component_by_type_(component_type).is_none() {
            return Ok(false);
        }
        let node_id = self.arena.resolve(node_id)?;
        Ok(self.device_lru_list(component_type).in_list(Some(node_id)))
    }

    /// Whether a node is in a component's host LRU.
    pub fn inspect_is_node_in_host_lru(
        &self,
        node_id: NodeId,
        component_type: ComponentType,
    ) -> Result<bool, NodeAccessError> {
        if self.try_component_by_type_(component_type).is_none() {
            return Ok(false);
        }
        let node_id = self.arena.resolve(node_id)?;
        Ok(self.host_lru_list(component_type).in_list(Some(node_id)))
    }

    /// Materialize a component's device LRU from most to least recent.
    pub fn inspect_get_component_device_lru_node_ids(
        &self,
        component_type: ComponentType,
    ) -> Vec<NodeId> {
        if self.try_component_by_type_(component_type).is_none() {
            return Vec::new();
        }
        self.device_lru_list(component_type)
            .snapshot_node_ids()
            .into_iter()
            .map(|node_id| self.arena.node(node_id).id)
            .collect()
    }

    /// Whether a live node belongs to the device-evictable leaf set.
    pub fn inspect_is_device_evictable_leaf(&self, node_id: NodeId) -> bool {
        self.arena
            .resolve(node_id)
            .is_ok_and(|node_id| self.evictable_device_leaves.contains(node_id))
    }

    /// Whether a live node belongs to the host-evictable leaf set.
    pub fn inspect_is_host_evictable_leaf(&self, node_id: NodeId) -> bool {
        self.arena
            .resolve(node_id)
            .is_ok_and(|node_id| self.evictable_host_leaves.contains(node_id))
    }

    /// Whether the node is currently eligible as a Full device leaf.
    pub fn inspect_is_device_leaf(&self, node_id: NodeId) -> Result<bool, NodeAccessError> {
        let node_id = self.arena.resolve(node_id)?;
        let node = self.arena.node(node_id);
        if node.is_root() || node.evicted() || node.is_device_locked() {
            return Ok(false);
        }
        Ok(!node
            .children
            .values()
            .any(|&child_id| self.arena.has_device_value(child_id, FULL)))
    }

    /// Materialize every live tree node handle.
    pub fn inspect_get_all_node_ids(&self) -> Vec<NodeId> {
        self.collect_all_nodes_()
            .into_iter()
            .map(|node_id| self.arena.node(node_id).id)
            .collect()
    }

    /// Protected token count for one component.
    pub fn inspect_component_protected_size(&self, component_type: ComponentType) -> usize {
        self.component_protected_size(component_type)
    }

    /// Replace a node's hash chain without updating other bookkeeping.
    pub fn inspect_set_node_hash_values(
        &mut self,
        node_id: NodeId,
        hash_values: Option<Vec<String>>,
    ) -> Result<(), NodeAccessError> {
        let node_id = self.arena.resolve(node_id)?;
        self.arena.node_mut(node_id).hash_value = hash_values;
        Ok(())
    }

    /// Replace a component's device value without updating bookkeeping.
    pub fn inspect_set_component_device_value_raw(
        &mut self,
        node_id: NodeId,
        component_type: ComponentType,
        value: Option<Tensor>,
    ) -> Result<(), NodeAccessError> {
        let node_id = self.arena.resolve(node_id)?;
        self.assert_component_enabled_(component_type);
        self.arena
            .node_mut(node_id)
            .state_mut_(ValueSlotIdx::device(component_type))
            .value = value;
        Ok(())
    }

    /// Replace a component's host value without updating bookkeeping.
    pub fn inspect_set_component_host_value_raw(
        &mut self,
        node_id: NodeId,
        component_type: ComponentType,
        value: Option<Tensor>,
    ) -> Result<(), NodeAccessError> {
        let node_id = self.arena.resolve(node_id)?;
        self.assert_component_enabled_(component_type);
        self.arena
            .node_mut(node_id)
            .state_mut_(ValueSlotIdx::host(component_type))
            .value = value;
        Ok(())
    }

    /// Replace a component's device lock count without updating bookkeeping.
    pub fn inspect_set_component_device_lock_ref(
        &mut self,
        node_id: NodeId,
        component_type: ComponentType,
        lock_ref: u32,
    ) -> Result<(), NodeAccessError> {
        let node_id = self.arena.resolve(node_id)?;
        self.assert_component_enabled_(component_type);
        self.arena
            .node_mut(node_id)
            .set_lock_ref_(ValueSlotIdx::device(component_type), lock_ref);
        Ok(())
    }

    /// Remove a node from a component's device LRU.
    pub fn inspect_remove_node_from_device_lru(
        &mut self,
        node_id: NodeId,
        component_type: ComponentType,
    ) -> Result<(), NodeAccessError> {
        let node_id = self.arena.resolve(node_id)?;
        self.assert_component_enabled_(component_type);
        self.device_lru_list_mut(component_type)
            .remove_node(node_id);
        Ok(())
    }

    /// Insert a node as a component's most-recent host-LRU entry.
    pub fn inspect_insert_node_into_host_lru(
        &mut self,
        node_id: NodeId,
        component_type: ComponentType,
    ) -> Result<(), NodeAccessError> {
        let node_id = self.arena.resolve(node_id)?;
        self.assert_component_enabled_(component_type);
        self.host_lru_list_mut(component_type).insert_mru(node_id);
        Ok(())
    }

    /// Replace a component's evictable-device token count.
    pub fn inspect_set_component_evictable_size(
        &mut self,
        component_type: ComponentType,
        value: usize,
    ) {
        self.assert_component_enabled_(component_type);
        self.component_state_mut(component_type).evictable_size = value;
    }

    /// Replace a component's protected-device token count.
    pub fn inspect_set_component_protected_size(
        &mut self,
        component_type: ComponentType,
        value: usize,
    ) {
        self.assert_component_enabled_(component_type);
        self.component_state_mut(component_type).protected_size = value;
    }

    /// Refresh Full device/host duplicate tracking for a node.
    pub fn inspect_update_duplicate_tracking(
        &mut self,
        node_id: NodeId,
    ) -> Result<(), NodeAccessError> {
        let node_id = self.arena.resolve(node_id)?;
        self.update_full_coexisting_host_tracking_(node_id);
        Ok(())
    }

    /// Advance one suspended insert walk step without flushing its pending actions.
    pub fn inspect_advance_insert_walk_once(&mut self) -> Result<(), &'static str> {
        let Some(mut state) = self.ongoing_insert_walk_state.take() else {
            return Err("no in-flight insert");
        };
        if !matches!(state.phase, InsertPhase::Walk) {
            self.ongoing_insert_walk_state = Some(state);
            return Err("in-flight insert is not in walk phase");
        }
        self.insert_walk_step_(&mut state);
        if state.phase == InsertPhase::Overlap {
            self.insert_overlap_step_(&mut state);
        }
        self.ongoing_insert_walk_state = Some(state);
        Ok(())
    }

    /// Evict one component layer and detach the corresponding LRU entry.
    pub fn inspect_evict_component(
        &mut self,
        node_id: NodeId,
        component_type: ComponentType,
        target: EvictLayer,
    ) -> Result<EvictionStepResult, NodeAccessError> {
        let node_id = self.arena.resolve(node_id)?;
        self.assert_component_enabled_(component_type);
        let mut result = EvictionStepResult::default();
        self.evict_component_and_detach_lru_(
            node_id,
            component_type,
            &mut result.device_frees,
            &mut result.host_frees,
            &mut result.cache_actions,
            target,
            Some(&mut result.tracker),
        );
        Ok(result)
    }

    /// Validate component locks for a cascade without mutating the tree.
    pub fn inspect_validate_cascade_evict(
        &self,
        node_id: NodeId,
        trigger_component_type: ComponentType,
        target: EvictLayer,
    ) -> Result<(), TreeCoreRuntimeError> {
        let node_id = self.arena.resolve(node_id)?;
        self.assert_component_enabled_(trigger_component_type);
        let is_leaf = match target {
            EvictLayer::Device => self.evictable_device_leaves.contains(node_id),
            EvictLayer::Host => self.evictable_host_leaves.contains(node_id),
            EvictLayer::All => false,
        };
        let trigger_component = self.component_by_type_(trigger_component_type);
        let trigger_priority = trigger_component.eviction_priority(is_leaf);
        let trigger_internal_priority =
            trigger_component.eviction_priority(/* is_leaf = */ false);
        let peer_locks = self.peer_locks_at_priority_(
            node_id,
            trigger_component_type,
            trigger_internal_priority,
            target,
        );
        for component in &self.components {
            self.should_cascade_evict_component_(
                node_id,
                trigger_component_type,
                component.as_ref(),
                target,
                is_leaf,
                (trigger_priority, trigger_internal_priority),
                peer_locks,
            )
            .map_err(TreeCoreRuntimeError::InspectionAssertion)?;
        }
        Ok(())
    }

    /// Delete childless tombstone ancestors starting at `node_id`.
    pub fn inspect_cleanup_tombstone_ancestors(
        &mut self,
        node_id: NodeId,
    ) -> Result<EvictionStepResult, NodeAccessError> {
        let node_id = self.arena.resolve(node_id)?;
        let mut result = EvictionStepResult::default();
        self.iteratively_delete_tombstone_leaf_(
            node_id,
            &mut result.tracker,
            &mut result.device_frees,
            &mut result.host_frees,
            &mut result.cache_actions,
        );
        Ok(result)
    }

    /// Run one component's real match-result finalizer.
    pub fn inspect_finalize_component_match_result(
        &self,
        component_type: ComponentType,
        result: MatchResult,
        params: &MatchPrefixParams<'_, K>,
        value_chunks: &[Tensor],
        best_value_len: usize,
    ) -> Result<MatchResult, NodeAccessError> {
        let last_device_node_idx = self.arena.resolve(result.last_device_node_id)?;
        self.arena.resolve(result.last_host_node_id)?;
        let best_match_node_idx = self.arena.resolve(result.best_match_node_id)?;
        Ok(self
            .component_by_type_(component_type)
            .finalize_match_result_in_tree_core(
                self,
                result,
                last_device_node_idx,
                best_match_node_idx,
                params,
                value_chunks,
                best_value_len,
            ))
    }

    /// Build the ordered device-to-host backup node list.
    pub fn inspect_build_backup_node_ids(
        &self,
        node_id: NodeId,
        write_back: bool,
    ) -> Result<Vec<NodeId>, NodeAccessError> {
        let node_id = self.arena.resolve(node_id)?;
        Ok(self
            .build_backup_kv_action_(self.arena.node(node_id), write_back)
            .node_ids)
    }
}

impl<K: ChildKeyType> UnifiedTreeCore<K> {
    /// Print the tree structure for debugging.
    pub fn pretty_print(&self) {
        println!("{}", self.pretty_format_());
    }

    /// The pretty_print rendering: one indented
    /// `[id] key_len full_lock component=yes/no` line per node.
    fn pretty_format_(&self) -> String {
        let mut lines: Vec<String> = Vec::new();
        let mut visited: HashSet<NodeIdx_> = HashSet::new();
        let mut stack: Vec<(NodeIdx_, usize)> = vec![(self.arena.root(), 0)];
        while let Some((node_id, indent)) = stack.pop() {
            if !visited.insert(node_id) {
                continue;
            }
            let node = self.arena.node(node_id);
            let component_str = self
                .components
                .iter()
                .map(|component| {
                    let ct = component.component_type();
                    let state = if node.has_device_value(ct) {
                        "yes"
                    } else {
                        "no"
                    };
                    format!("{ct:?}={state}")
                })
                .collect::<Vec<_>>()
                .join(" ");
            lines.push(format!(
                "{} [{}] {} full_lock={} {}",
                " ".repeat(indent),
                node.id,
                node.key.atom_len(),
                node.device_lock_ref(FULL),
                component_str
            ));
            stack.extend(node.children.values().map(|&child| (child, indent + 2)));
        }
        lines.join("\n")
    }

    /// Evictable token count of the FULL (base) component.
    pub fn evictable_size(&self) -> usize {
        self.evictable_size_(FULL)
    }

    /// Protected (locked) token count of the FULL (base) component.
    pub fn protected_size(&self) -> usize {
        self.protected_size_(FULL)
    }

    /// Evictable token count for one component (0 if the component is absent).
    pub fn component_evictable_size(&self, component_type: ComponentType) -> usize {
        self.try_component_by_type_(component_type)
            .map_or(0, |_| self.evictable_size_(component_type))
    }

    /// Protected token count for one component (0 if the component is absent).
    pub fn component_protected_size(&self, component_type: ComponentType) -> usize {
        self.try_component_by_type_(component_type)
            .map_or(0, |_| self.protected_size_(component_type))
    }

    /// FULL component evictable token count.
    pub fn full_evictable_size(&self) -> usize {
        self.evictable_size()
    }

    /// FULL component protected token count.
    pub fn full_protected_size(&self) -> usize {
        self.protected_size()
    }

    /// `size_of` the tree's slot of `family`; 0 when it has none.
    fn family_size_(&self, family: Family, size_of: fn(&Self, ComponentType) -> usize) -> usize {
        self.slot_of_family(family)
            .map_or(0, |slot| size_of(self, slot))
    }

    /// SWA component evictable token count.
    pub fn swa_evictable_size(&self) -> usize {
        self.family_size_(Family::Window, Self::evictable_size_)
    }

    /// Mamba component evictable token count.
    pub fn mamba_evictable_size(&self) -> usize {
        self.family_size_(Family::State, Self::evictable_size_)
    }

    /// SWA component protected token count.
    pub fn swa_protected_size(&self) -> usize {
        self.family_size_(Family::Window, Self::protected_size_)
    }

    /// Mamba component protected token count.
    pub fn mamba_protected_size(&self) -> usize {
        self.family_size_(Family::State, Self::protected_size_)
    }

    /// (full_tokens, aux_tokens) summed across the whole tree.
    pub fn total_size(&self) -> (usize, usize) {
        let mut total_size = 0;
        let mut total_aux_size = 0;
        let mut stack: Vec<NodeIdx_> = vec![self.arena.root()];
        while let Some(node_id) = stack.pop() {
            let node = self.arena.node(node_id);
            total_size += node.device_value_len(FULL);
            for i in 0..self.components.len() {
                let ct = self.components[i].component_type();
                if ct == BASE_COMPONENT_TYPE {
                    continue;
                }
                if let Some(value) = node.try_device_value(ct) {
                    total_aux_size += value.size()[0] as usize;
                }
            }
            stack.extend(self.arena.node(node_id).children.values().copied());
        }
        (total_size, total_aux_size)
    }

    /// Every FULL device value in the tree, concatenated.
    pub fn all_values_flatten(&self) -> Tensor {
        components::all_values_flatten(self, FULL)
    }

    /// Flatten every FULL device slot into (slot, position, prev-slot) rows for the KV-canary sweep.
    pub fn walk_for_kv_canary(
        &self,
        unlocked_only: bool,
        swa_resident_only: bool,
    ) -> KvCanaryWalkResult {
        let window_slot = self.slot_of_family(Family::Window);
        let swa_filter = swa_resident_only && window_slot.is_some();
        let mut slot_indices: Vec<i64> = Vec::new();
        let mut positions: Vec<i64> = Vec::new();
        let mut prev_slot_indices: Vec<i64> = Vec::new();
        // (node, is_root, atom depth from root, last device slot on the path above)
        let mut stack: Vec<(NodeIdx_, bool, i64, i64)> = vec![(self.arena.root(), true, 0, -1)];
        while let Some((node_id, is_root, depth, parent_last_slot)) = stack.pop() {
            let node = self.arena.node(node_id);
            let node_slots: Vec<i64> = node
                .try_device_value(FULL)
                .map(|value| {
                    Vec::<i64>::try_from(&value.to(tch::Device::Cpu))
                        .expect("device values are 1-D int64 tensors")
                })
                .unwrap_or_default();

            let mut emit = !is_root;
            if unlocked_only {
                // Unified SWA owns an independent component lock. A node can still
                // hold Full KV for a running request while its SWA slots are unused.
                emit = emit
                    && if swa_filter {
                        window_slot.is_some_and(|window| node.device_lock_ref(window) == 0)
                    } else {
                        node.device_lock_ref(FULL) == 0
                    };
            }
            let swa_resident = !swa_filter
                || is_root
                || window_slot.is_some_and(|window| node.has_device_value(window));
            if swa_filter {
                emit = emit && swa_resident;
            }

            // Skipped nodes still advance depth; when filtering on SWA residency,
            // a tombstoned parent has no window mapping so children see an
            // explicit -1 eviction boundary instead of a stale FULL predecessor.
            let mut chain_last_slot = if swa_resident { parent_last_slot } else { -1 };
            for (j, &slot) in node_slots.iter().enumerate() {
                if emit {
                    slot_indices.push(slot);
                    positions.push(depth + j as i64);
                    prev_slot_indices.push(if j == 0 {
                        parent_last_slot
                    } else {
                        node_slots[j - 1]
                    });
                }
                if swa_resident {
                    chain_last_slot = slot;
                }
            }

            // Device-evicted nodes hold no slots but still span their key length.
            let child_depth = depth + node.key.atom_len() as i64;
            for &child_id in node.children.values() {
                stack.push((child_id, false, child_depth, chain_last_slot));
            }
        }
        KvCanaryWalkResult {
            slot_indices,
            positions,
            prev_slot_indices,
        }
    }

    /// Every Mamba device value in the tree, concatenated.
    pub fn all_mamba_values_flatten(&self) -> Tensor {
        match self.slot_of_family(Family::State) {
            Some(state) => components::all_values_flatten(self, state),
            None => self.empty_device_indices.shallow_clone(),
        }
    }
}

// KV cache placement events.

/// Storage tier of a stored/removed block.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum StorageMedium {
    Gpu,
    Cpu,
}

impl StorageMedium {
    /// The python StorageMedium enum value.
    pub fn as_str(self) -> &'static str {
        match self {
            StorageMedium::Gpu => "GPU",
            StorageMedium::Cpu => "CPU_PINNED",
        }
    }
}

// The dynamo format publishes namespaced hashes as block hashes. If you change
// these tags, all of these hashes change. disaggregation/kv_events.py has Python
// copies (and node.rs mirrors the bidir escape-prefix constants).
const KV_EVENT_NAMESPACE_SEED_TAG: &[u8] = b"sglang-kv-event-namespace-v1";
const BIDIR_KV_EVENT_NAMESPACE_SEED_TAG: &[u8] = b"sglang-kv-event-namespace-bidir-v1";

/// The seed for `namespaced_block_hash`, or None for no namespace.
pub(crate) fn kv_event_namespace_seed(namespace: &KeyNamespace) -> Option<HashDigest> {
    if *namespace == KeyNamespace::default() {
        return None;
    }
    let (is_bidir, raw_extra_key) =
        crate::node::external_extra_key_namespace(namespace.extra_key());
    let mut hasher = Sha256::new();
    hasher.update(if is_bidir {
        BIDIR_KV_EVENT_NAMESPACE_SEED_TAG
    } else {
        KV_EVENT_NAMESPACE_SEED_TAG
    });
    // The presence byte and the length prefix make ("a", "bc") and ("ab", "c") differ.
    for part in [raw_extra_key, namespace.cache_salt()] {
        match part {
            None => hasher.update([0u8]),
            Some(part) => {
                hasher.update([1u8]);
                hasher.update((part.len() as u64).to_le_bytes());
                hasher.update(part.as_bytes());
            }
        }
    }
    Some(hasher.finalize().into())
}

/// Return the namespaced hash of a published block hash. If there is no namespace,
/// the result is `block_hash`. If not, it is the first 8 bytes of SHA-256(seed, block_hash).
pub(crate) fn namespaced_block_hash(seed: Option<&HashDigest>, block_hash: i64) -> i64 {
    let Some(seed) = seed else {
        return block_hash;
    };
    let mut hasher = Sha256::new();
    hasher.update(seed);
    hasher.update(block_hash.to_be_bytes());
    let digest: HashDigest = hasher.finalize().into();
    crate::node::hash_digest_to_int64(&digest)
}

/// A KV placement event; one stored event may carry multiple same-sized pages.
#[derive(Clone, Debug)]
pub enum KvCacheEvent<A> {
    BlockStored {
        block_hashes: Vec<i64>,
        parent_block_hash: Option<i64>,
        token_ids: Vec<A>,
        block_size: usize,
        medium: StorageMedium,
        namespace: KeyNamespace,
        /// Emit the namespace's request salt, including explicit null.
        has_request_cache_salt: bool,
        session_id: Option<Arc<str>>,
    },
    BlockRemoved {
        block_hashes: Vec<i64>,
        medium: StorageMedium,
        extra_key: Option<Arc<str>>,
    },
    AllBlocksCleared,
}

impl<A: PartialEq> PartialEq for KvCacheEvent<A> {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (
                Self::BlockStored {
                    block_hashes: left_hashes,
                    parent_block_hash: left_parent,
                    token_ids: left_tokens,
                    block_size: left_size,
                    medium: left_medium,
                    namespace: left_namespace,
                    has_request_cache_salt: left_has_salt,
                    session_id: left_session,
                },
                Self::BlockStored {
                    block_hashes: right_hashes,
                    parent_block_hash: right_parent,
                    token_ids: right_tokens,
                    block_size: right_size,
                    medium: right_medium,
                    namespace: right_namespace,
                    has_request_cache_salt: right_has_salt,
                    session_id: right_session,
                },
            ) => {
                left_hashes == right_hashes
                    && left_parent == right_parent
                    && left_tokens == right_tokens
                    && left_size == right_size
                    && left_medium == right_medium
                    && left_namespace == right_namespace
                    && left_has_salt == right_has_salt
                    && (!left_has_salt
                        || left_namespace.as_ref().request_cache_salt()
                            == right_namespace.as_ref().request_cache_salt())
                    && left_session == right_session
            }
            (
                Self::BlockRemoved {
                    block_hashes: left_hashes,
                    medium: left_medium,
                    extra_key: left_key,
                },
                Self::BlockRemoved {
                    block_hashes: right_hashes,
                    medium: right_medium,
                    extra_key: right_key,
                },
            ) => {
                left_hashes == right_hashes && left_medium == right_medium && left_key == right_key
            }
            (Self::AllBlocksCleared, Self::AllBlocksCleared) => true,
            _ => false,
        }
    }
}

impl<A: Eq> Eq for KvCacheEvent<A> {}
#[cfg(test)]
#[path = "tests/unified_tree_core.rs"]
mod tests;
