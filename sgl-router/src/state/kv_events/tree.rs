//! Hash-keyed radix tree for KV-cache event indexing.
//!
//! Each non-root node represents one block hash (`i64`). A node's children
//! are keyed by the *next* block hash in a chain, so a path from the root
//! down to depth `n` represents a chain of `n` block hashes. Every node
//! tracks the [`KvWorkerId`]s that hold the chain ending at that node, and
//! on which storage [`Tiers`] each of them holds it.
//!
//! The tree is fed by `BlockStored` / `BlockRemoved` / `AllBlocksCleared`
//! events from SGLang workers (decoded by [`super::wire`]) and is queried
//! via [`HashTree::match_prefix`] to find which workers already hold the
//! longest prefix of an incoming request's block-hash chain.
//!
//! # Concurrency: sharded so the event-write path stops blocking matches
//!
//! WHY this is sharded: the routing hot path (`prefix_depths` /
//! `match_prefix`) takes a read lock while the ZMQ KV-event pump takes a
//! write lock per event per worker. Under one process-wide lock every
//! write blocked every concurrent match. The tree is therefore split into
//! [`N_SHARDS`] independent [`TreeState`]s, each behind its own
//! [`parking_lot::RwLock`], keyed by the chain's ROOT block hash — a radix
//! chain lives entirely inside one shard, so a routing read takes exactly
//! one shard's lock and reads on other roots proceed in parallel. The
//! integer-keyed maps (`children`, `by_hash`, `nodes` — block hashes and
//! node ids) use [`FxHashMap`] / [`FxHashSet`]; worker-keyed maps keep
//! std's SipHash.
//!
//! Dropping SipHash there is safe, but NOT because the keys are
//! unguessable: block hashes are unsalted SHA256 over token blocks
//! ([`super::hash`]), so a client holding the tokenizer computes them
//! offline, and steering one into a chosen FxHash bucket is a search over
//! digests, not an inversion. What makes it safe is the cost of PLANTING
//! one: a hash reaches these maps only when an engine actually caches that
//! block and publishes `BlockStored`, so each colliding key costs a real
//! inference request. Node ids are minted internally and never
//! client-influenced.
//!
//! [`HashTree::route_insert`] / [`HashTree::route_match`] resolve a
//! `Some(parent_hash)` across shards so a continuation lands in the shard
//! already holding its chain; `remove` / `clear_worker` / `evict_lru` fan
//! out over every shard, and the node cap `evict_lru` applies is global.
//!
//! Those cross-shard passes never hold all shards at once, so a second
//! writer landing between a scan and the write it feeds can re-root a
//! chain under the chosen SHARD's sentinel rather than
//! `shard_of(block_hashes[0])` — where `match_prefix(None, …)` can never
//! reach it again. There genuinely are two writers: the pump, and
//! `KvEventIndex::remove_worker` on the service-discovery task. So
//! [`HashTree::writer`] serialises them. Readers never take it.
//!
//! Which leaves a reader's own scan able to go stale the same way, so
//! [`HashTree::descend_match_shard`] re-checks the parent it resolved under
//! the descent's own lock and falls back to `shard_of(block_hashes[0])` —
//! never to the nominated shard's sentinel, which would match nothing.
//!
//! # Reverse index
//!
//! `BlockRemoved` events carry only `block_hashes` and no parent context,
//! so without an index from `block_hash → set of nodes carrying that hash`
//! we'd have to walk the whole tree. We maintain that reverse index per
//! shard as [`TreeState::by_hash`]. The same hash can legitimately appear
//! at multiple positions (e.g. as the last block of one chain and as the
//! second block of another) within a shard, so each entry is a *set* of
//! node IDs.
//!
//! # Pruning
//!
//! When a worker is dropped from a node and the node has no remaining
//! workers AND no children, we detach it from its parent and remove it
//! from the reverse index. Pruning cascades upward iteratively (chains
//! can be deep — the recursive form would risk stack-overflow for
//! pathological inputs). Pruning is shard-local: a chain never crosses a
//! shard boundary.
//!
//! # Storage tiers
//!
//! An engine running a hierarchical cache holds a block on device and, once
//! it has been backed up, on host pinned memory (or a storage backend) as
//! well. It publishes every tier transition as its own event, tagged with a
//! `medium`: a host-tier `BlockStored` when the backup lands, a device-tier
//! `BlockRemoved` when the device copy is evicted, a host-tier `BlockRemoved`
//! when the host copy goes.
//!
//! The two orderings differ by write policy, and neither may be assumed.
//! Under write-through the pending D2H copy holds a lock ref, so the host
//! store is published before the device eviction. Under write-back
//! `_detach_backuped` publishes the device removal as soon as host slots are
//! reserved and the host store follows only when the copy lands — the
//! inverse. The tree therefore has to converge either way, and it does: a
//! removal clears only its own tier, and a later store re-adds the chain.
//!
//! WHY the tree keeps the tiers apart instead of treating any `BlockRemoved`
//! as "the worker lost the block": a device eviction that leaves a host copy
//! behind does not end the worker's ability to serve the prefix — it loads
//! the copy back at memory speed instead of recomputing it. Dropping the
//! worker on that event makes every prefix unroutable after one device
//! turnover, even though the fleet still holds it for the whole host
//! retention horizon, and the repeat request lands on a random worker that
//! then prefills it cold. Ownership here is "any tier", which is what makes
//! the prefix routable again. [`MatchResult::tiers`] reports which tier each
//! owner holds it on so a policy can price a load-back against an in-place
//! hit; no policy consumes it yet — the routing path reads
//! [`HashTree::prefix_depths`], which is tier-blind by design.
//!
//! Untagged events keep their pre-tiering meaning: an untagged store is a
//! device store, an untagged remove clears every tier. A store tagged with a
//! `medium` this build cannot rank is dropped rather than filed under a
//! guess, while a removal tagged with one clears every tier. See [`Tiers`].

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;
use std::time::Instant;

use parking_lot::{Mutex, RwLock};
use rustc_hash::{FxHashMap, FxHashSet};
use tracing::{debug, error};

use super::pending::PendingPrefixes;
use crate::tokenizer::MEDIA_TAG_MARK;

mod snapshot;

pub(super) use snapshot::ShapeViolation;
pub use snapshot::{RestoreError, SnapshotNode};

/// Number of independent tree shards. A power of two so `shard_of` selects
/// with a shift, not a modulo; large enough that distinct chains rarely
/// collide, small enough that a per-shard `RwLock` + arena is free.
const N_SHARDS: usize = 32;

// `shard_of` shifts by `64 - log2(N_SHARDS)` and indexes `shards`, both
// only correct for a power of two >= 2.
const _: () = assert!(
    N_SHARDS.is_power_of_two() && N_SHARDS >= 2,
    "N_SHARDS must be a power of two and at least 2",
);

/// Fibonacci-hashing constant. One worker emits many distinct chains;
/// mixing the root hash keeps that write load off a single shard.
const SHARD_MIX: u64 = 0x9E37_79B9_7F4A_7C15;

/// Map a chain-root block hash to its shard index, taken from the
/// best-mixed top bits of the multiplicative hash.
fn shard_of(root_hash: i64) -> usize {
    let mixed = (root_hash as u64).wrapping_mul(SHARD_MIX);
    (mixed >> (64 - N_SHARDS.trailing_zeros())) as usize
}

/// Process-wide monotonic epoch used to derive cheap millisecond-resolution
/// timestamps for [`Node::last_used`]. Initialised lazily on first use.
static PROCESS_EPOCH: OnceLock<Instant> = OnceLock::new();

/// Milliseconds elapsed since [`PROCESS_EPOCH`]. Truncates from `u128` to
/// `u64`; with `u64` ms we have ~584 million years of headroom which is
/// fine.
fn now_millis() -> u64 {
    PROCESS_EPOCH
        .get_or_init(Instant::now)
        .elapsed()
        .as_millis() as u64
}

/// Identifier for a worker endpoint, refined by DP-attention rank.
///
/// Workers running with multiple DP-attention ranks emit independent event
/// streams (one per rank), and each rank holds a disjoint slice of the KV
/// cache. We therefore track them as separate cache-holders.
///
/// The name is intentionally namespaced (`KvWorkerId`) to avoid collision
/// with [`crate::core::worker_registry::WorkerId`], which is a UUID-string
/// identity used by the worker registry.
///
/// # Provenance
///
/// Instances should only be minted by the kv_events module itself
/// (subscriber registry → pump → tree) so the `url` always comes from
/// the worker registry's authoritative URL. External callers can read
/// the fields and use them to query the tree, but constructing fresh
/// IDs from arbitrary URLs would let routing logic resolve to
/// non-registered endpoints. Use [`KvWorkerId::new`] when constructing
/// from a tested path; do not assemble struct literals from
/// user-controlled input.
#[derive(Clone, Eq, Hash, PartialEq, Debug)]
pub struct KvWorkerId {
    pub url: String,
    pub dp_rank: u32,
}

impl KvWorkerId {
    /// Explicit constructor — preferred over struct-literal syntax so
    /// future tightening of provenance has a single chokepoint.
    pub fn new(url: String, dp_rank: u32) -> Self {
        Self { url, dp_rank }
    }
}

/// The storage tiers on which one worker holds one block — a bitset, because
/// a backed-up block sits on device AND host at once (module docs, "Storage
/// tiers").
///
/// A worker owns a block, and is a routing candidate for it, while ANY bit is
/// set.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub struct Tiers(u8);

impl Tiers {
    /// Device HBM: `medium = "GPU"`, or an untagged event from a publisher
    /// that predates tiering.
    pub const DEVICE: Tiers = Tiers(1);
    /// Host pinned memory: `medium = "CPU_PINNED"`.
    pub const HOST: Tiers = Tiers(1 << 1);
    /// L3 local SSD / NVMe: `medium = "DISK"`.
    pub const DISK: Tiers = Tiers(1 << 2);
    /// L4 shared / remote pool, e.g. Mooncake: `medium = "EXTERNAL"`.
    ///
    /// Separate from [`Self::DISK`] rather than folded into one "storage" bit
    /// because the engine treats them as distinct tiers
    /// (`StorageMedium` in `python/sglang/srt/disaggregation/kv_events.py`).
    /// Sharing a bit would make an L3 eviction erase the router's knowledge of
    /// an L4 copy on a fleet running both.
    pub const EXTERNAL: Tiers = Tiers(1 << 3);
    /// Every tier — what an untagged `BlockRemoved` clears.
    pub const ALL: Tiers = Self::DEVICE
        .union(Self::HOST)
        .union(Self::DISK)
        .union(Self::EXTERNAL);
    /// Every tier with its metric label, in bit order. [`TierCounts`] is
    /// indexed by position in this table, and the order is preference order:
    /// a device copy is served in place, a host copy by load-back from host
    /// memory, local disk slower still, a remote pool slower again.
    pub const SLOTS: [(Tiers, &'static str); TIER_SLOT_COUNT] = [
        (Self::DEVICE, "device"),
        (Self::HOST, "host"),
        (Self::DISK, "disk"),
        (Self::EXTERNAL, "external"),
    ];

    /// The `StorageMedium` strings SGLang puts on the wire
    /// (`python/sglang/srt/disaggregation/kv_events.py`) and the tier each
    /// lands on. The single source for both the tree's ranking and the event
    /// tally's medium labels, so a medium the tree ranks can never be one the
    /// tally reports as unknown.
    pub const WIRE_MEDIA: [(&'static str, Tiers); 4] = [
        ("GPU", Self::DEVICE),
        ("CPU_PINNED", Self::HOST),
        ("DISK", Self::DISK),
        ("EXTERNAL", Self::EXTERNAL),
    ];

    /// The tiers a `BlockStored` tagged `medium` lands on. Untagged reads as
    /// device, which is what the event meant before tiers existed. An unknown
    /// tag lands on NO tier: the store is dropped rather than filed under a
    /// guess.
    ///
    /// Filing it on device would turn every store on a future medium into a
    /// device hit. Filing it on an "unranked" catch-all tier is no better — it
    /// makes the worker a routing candidate for a tier whose cost this build
    /// cannot price, and a load-back the router assumes is cheap may be a
    /// remote fetch dearer than recomputing the prefix elsewhere. Dropping
    /// costs at most one cold prefill and is visible: the event still counts
    /// on the tally's `unknown` medium row, and the string is logged once.
    pub fn for_store(medium: Option<&str>) -> Tiers {
        match medium {
            None => Self::DEVICE,
            Some(m) => Self::known(m).unwrap_or_default(),
        }
    }

    /// The tiers a `BlockRemoved` tagged `medium` clears: its own, or every
    /// tier when the tag is absent or unrecognised.
    ///
    /// Deliberately asymmetric with [`Self::for_store`], which drops an
    /// unknown tag instead of widening it. A removal is the one direction
    /// where guessing wide is safe and guessing narrow is not: over-removal
    /// costs at most one cold prefill, while a permanently stale owner is the
    /// one failure a routing index must never manufacture. An engine that
    /// stores under a `medium` this build knows but frees the block under one
    /// it does not would otherwise strand that bit until the worker is
    /// dropped entirely.
    pub fn for_remove(medium: Option<&str>) -> Tiers {
        medium.and_then(Self::known).unwrap_or(Self::ALL)
    }

    fn known(medium: &str) -> Option<Tiers> {
        Self::WIRE_MEDIA
            .iter()
            .find(|(name, _)| *name == medium)
            .map(|(_, tier)| *tier)
    }

    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// Whether every bit of `other` is set here.
    pub const fn contains(self, other: Tiers) -> bool {
        self.0 & other.0 == other.0
    }

    pub fn insert(&mut self, other: Tiers) {
        self.0 |= other.0;
    }

    pub fn remove(&mut self, other: Tiers) {
        self.0 &= !other.0;
    }

    /// The bits set in both.
    pub const fn intersection(self, other: Tiers) -> Tiers {
        Tiers(self.0 & other.0)
    }

    /// The bits set here and not in `other`.
    pub const fn difference(self, other: Tiers) -> Tiers {
        Tiers(self.0 & !other.0)
    }

    /// The bits set in either. `const` so the tier tables can be built from
    /// the individual tiers rather than from raw bit arithmetic.
    pub const fn union(self, other: Tiers) -> Tiers {
        Tiers(self.0 | other.0)
    }

    /// Raw bits, for the one place a tier set crosses a process boundary:
    /// [`SnapshotNode::tiers`].
    pub const fn bits(self) -> u8 {
        self.0
    }

    /// Read a [`SnapshotNode::tiers`] entry back, keeping only the tiers this
    /// build ranks.
    ///
    /// Follows [`Self::for_store`]'s rule, not [`Self::for_remove`]'s, because
    /// a restore *is* a store: a bit this build does not know is dropped, and
    /// an entry naming only unknown bits comes back empty so
    /// [`HashTree::restore_snapshot`] skips that carrier entirely. The two
    /// alternatives are both worse than one cold prefill — folding an unknown
    /// bit onto device turns a future tier's carrier into a preferred device
    /// owner here, and widening to [`Self::ALL`] invents holdings the
    /// producer never claimed.
    ///
    /// Zero reads as empty for the same reason. It cannot come from a
    /// same-build producer (every exported carrier holds at least one bit),
    /// so it is either a malformed producer or a carrier that holds only
    /// tiers this build has no name for.
    pub const fn from_bits(bits: u8) -> Tiers {
        Tiers(bits & Self::ALL.0)
    }
}

/// Number of entries in [`Tiers::SLOTS`].
pub const TIER_SLOT_COUNT: usize = 4;

// The three tier tables have to stay in step, and nothing about adding a
// `pub const` tier would otherwise force it:
//
// * a bit missing from `ALL` is a bit an untagged `BlockRemoved` never
//   clears — a permanently stale owner, the one failure `for_remove` exists
//   to prevent;
// * a bit missing from `SLOTS` is never counted by `tally_tiers` nor
//   decremented by `account_remove`, so the tier is invisible in
//   `sgl_router_kv_tree_blocks` — this bug class, one tier later. The
//   `debug_recount_occupancy` oracle cannot catch it either, because it
//   walks the same `SLOTS`.
const _: () = {
    let mut union = Tiers(0);
    let mut i = 0;
    while i < TIER_SLOT_COUNT {
        union = union.union(Tiers::SLOTS[i].0);
        i += 1;
    }
    assert!(
        union.0 == Tiers::ALL.0,
        "Tiers::ALL must be exactly the union of Tiers::SLOTS",
    );
    let mut i = 0;
    while i < Tiers::WIRE_MEDIA.len() {
        assert!(
            Tiers::ALL.contains(Tiers::WIRE_MEDIA[i].1),
            "every wire medium must map to a tier that SLOTS ranks",
        );
        i += 1;
    }
};

/// How many nodes one carrier holds on each tier, indexed like
/// [`Tiers::SLOTS`]. A node held on device and host counts under both.
pub type TierCounts = [u64; TIER_SLOT_COUNT];

/// Count one node's worth of `bits` into `counts`.
fn tally_tiers(counts: &mut TierCounts, bits: Tiers) {
    for (slot, (tier, _)) in Tiers::SLOTS.iter().enumerate() {
        if bits.contains(*tier) {
            counts[slot] += 1;
        }
    }
}

/// Shard-local interned handle for a [`KvWorkerId`], keeping `String` URLs
/// out of per-node maps and replacing SipHash over strings with `u32` FxHash.
type WorkerIdx = u32;

#[derive(Debug, Default)]
struct WorkerInterner {
    to_idx: FxHashMap<KvWorkerId, WorkerIdx>,
    /// Each live slot stores `(worker, node_refs)` where `node_refs` is the
    /// exact count of non-root nodes currently referencing this slot. A slot
    /// is reclaimed as soon as `node_refs` reaches zero, independent of
    /// occupancy bookkeeping.
    slots: Vec<Option<(KvWorkerId, usize)>>,
    free: Vec<WorkerIdx>,
}

impl WorkerInterner {
    fn intern(&mut self, worker: &KvWorkerId) -> WorkerIdx {
        if let Some(&idx) = self.to_idx.get(worker) {
            return idx;
        }
        let idx = if let Some(reused) = self.free.pop() {
            self.slots[reused as usize] = Some((worker.clone(), 0));
            reused
        } else {
            let idx = u32::try_from(self.slots.len()).expect("worker table overflow");
            self.slots.push(Some((worker.clone(), 0)));
            idx
        };
        self.to_idx.insert(worker.clone(), idx);
        idx
    }

    #[inline]
    fn get_idx(&self, worker: &KvWorkerId) -> Option<WorkerIdx> {
        self.to_idx.get(worker).copied()
    }

    #[inline]
    fn resolve(&self, idx: WorkerIdx) -> &KvWorkerId {
        &self.slots[idx as usize]
            .as_ref()
            .expect("live WorkerIdx must resolve to an interned worker")
            .0
    }

    #[inline]
    fn add_ref(&mut self, idx: WorkerIdx) {
        if let Some((_, refs)) = self.slots[idx as usize].as_mut() {
            *refs += 1;
        }
    }

    /// Decrements `node_refs` by `count` and reclaims the slot when it hits 0.
    fn dec_refs(&mut self, idx: WorkerIdx, count: usize) {
        if count == 0 {
            return;
        }
        let should_release = if let Some((_, refs)) = self.slots[idx as usize].as_mut() {
            *refs = refs.saturating_sub(count);
            *refs == 0
        } else {
            false
        };
        if should_release {
            self.release_slot(idx);
        }
    }

    fn release_if_unused(&mut self, idx: WorkerIdx) {
        if self.slots[idx as usize]
            .as_ref()
            .is_some_and(|(_, refs)| *refs == 0)
        {
            self.release_slot(idx);
        }
    }

    fn release_slot(&mut self, idx: WorkerIdx) {
        if let Some((worker, _)) = self.slots[idx as usize].take() {
            self.to_idx.remove(&worker);
            self.free.push(idx);
        }
    }
}

/// Compact per-node carrier set: 0 heap allocations for single-worker nodes
/// (the common case in a radix tree) and a `Box<FxHashMap>` for shared blocks,
/// demoting back to `Single` or `Empty` as carriers leave.
#[derive(Debug, Default)]
enum CompactWorkers {
    #[default]
    Empty,
    Single(WorkerIdx, Tiers),
    Map(Box<FxHashMap<WorkerIdx, Tiers>>),
}

impl CompactWorkers {
    #[inline]
    fn is_empty(&self) -> bool {
        match self {
            Self::Empty => true,
            Self::Single(_, _) => false,
            Self::Map(map) => map.is_empty(),
        }
    }

    #[inline]
    fn contains(&self, worker: WorkerIdx) -> bool {
        match self {
            Self::Empty => false,
            Self::Single(w, _) => *w == worker,
            Self::Map(map) => map.contains_key(&worker),
        }
    }

    /// Add `tiers` to `worker`'s hold, creating the entry on first sight, and
    /// return `(newly_set_bits, newly_present_on_node)`. Never leaves an entry
    /// with no bits.
    fn add_tiers(&mut self, worker: WorkerIdx, tiers: Tiers) -> (Tiers, bool) {
        if tiers.is_empty() {
            return (Tiers::default(), false);
        }
        match self {
            Self::Empty => {
                *self = Self::Single(worker, tiers);
                (tiers, true)
            }
            Self::Single(existing, held) => {
                if *existing == worker {
                    let added = tiers.difference(*held);
                    held.insert(tiers);
                    (added, false)
                } else {
                    let prev_worker = *existing;
                    let prev_tiers = *held;
                    let mut map = FxHashMap::with_capacity_and_hasher(2, Default::default());
                    map.insert(prev_worker, prev_tiers);
                    map.insert(worker, tiers);
                    *self = Self::Map(Box::new(map));
                    (tiers, true)
                }
            }
            Self::Map(map) => match map.get_mut(&worker) {
                Some(held) => {
                    let added = tiers.difference(*held);
                    held.insert(tiers);
                    (added, false)
                }
                None => {
                    map.insert(worker, tiers);
                    (tiers, true)
                }
            },
        }
    }

    fn demote_if_small(&mut self) {
        if let Self::Map(map) = self {
            if map.is_empty() {
                *self = Self::Empty;
            } else if map.len() == 1 {
                let (&w, &t) = map.iter().next().unwrap();
                *self = Self::Single(w, t);
            }
        }
    }

    /// Removes `tiers` from `worker`'s hold; returns `(released_bits, removed_from_node)`.
    fn remove_tiers(&mut self, worker: WorkerIdx, tiers: Tiers) -> (Tiers, bool) {
        match self {
            Self::Empty => (Tiers::default(), false),
            Self::Single(existing, held) => {
                if *existing != worker {
                    return (Tiers::default(), false);
                }
                let released = held.intersection(tiers);
                held.remove(tiers);
                if held.is_empty() {
                    *self = Self::Empty;
                    (released, true)
                } else {
                    (released, false)
                }
            }
            Self::Map(map) => {
                let mut released = Tiers::default();
                let mut departed = false;
                if let Some(held) = map.get_mut(&worker) {
                    released = held.intersection(tiers);
                    held.remove(tiers);
                    if held.is_empty() {
                        map.remove(&worker);
                        departed = true;
                    }
                }
                self.demote_if_small();
                (released, departed)
            }
        }
    }

    fn remove(&mut self, worker: WorkerIdx) -> Option<Tiers> {
        match self {
            Self::Empty => None,
            Self::Single(existing, held) => {
                if *existing == worker {
                    let prev = *held;
                    *self = Self::Empty;
                    Some(prev)
                } else {
                    None
                }
            }
            Self::Map(map) => {
                let removed = map.remove(&worker);
                self.demote_if_small();
                removed
            }
        }
    }

    #[inline]
    fn for_each(&self, mut f: impl FnMut(WorkerIdx, Tiers)) {
        match self {
            Self::Empty => {}
            Self::Single(w, t) => f(*w, *t),
            Self::Map(map) => {
                for (&w, &t) in map.iter() {
                    f(w, t);
                }
            }
        }
    }

    fn to_worker_map(&self, interner: &WorkerInterner) -> HashMap<KvWorkerId, Tiers> {
        match self {
            Self::Empty => HashMap::new(),
            Self::Single(w, t) => {
                let mut out = HashMap::with_capacity(1);
                out.insert(interner.resolve(*w).clone(), *t);
                out
            }
            Self::Map(map) => {
                let mut out = HashMap::with_capacity(map.len());
                for (&w, &t) in map.iter() {
                    out.insert(interner.resolve(w).clone(), t);
                }
                out
            }
        }
    }
}

/// Compact per-node child map: 0 heap allocations for leaves and linear chains.
#[derive(Debug, Default)]
enum CompactChildren {
    #[default]
    Empty,
    Single(i64, NodeId),
    Map(Box<FxHashMap<i64, NodeId>>),
}

impl CompactChildren {
    #[inline]
    fn is_empty(&self) -> bool {
        match self {
            Self::Empty => true,
            Self::Single(_, _) => false,
            Self::Map(map) => map.is_empty(),
        }
    }

    #[inline]
    fn get(&self, key: i64) -> Option<NodeId> {
        match self {
            Self::Empty => None,
            Self::Single(k, v) => (*k == key).then_some(*v),
            Self::Map(map) => map.get(&key).copied(),
        }
    }

    #[inline]
    fn contains_key(&self, key: i64) -> bool {
        self.get(key).is_some()
    }

    fn insert(&mut self, key: i64, value: NodeId) {
        match self {
            Self::Empty => *self = Self::Single(key, value),
            Self::Single(existing_k, existing_v) => {
                if *existing_k == key {
                    *existing_v = value;
                } else {
                    let prev_k = *existing_k;
                    let prev_v = *existing_v;
                    let mut map = FxHashMap::with_capacity_and_hasher(2, Default::default());
                    map.insert(prev_k, prev_v);
                    map.insert(key, value);
                    *self = Self::Map(Box::new(map));
                }
            }
            Self::Map(map) => {
                map.insert(key, value);
            }
        }
    }

    fn remove(&mut self, key: i64) {
        match self {
            Self::Empty => {}
            Self::Single(existing_k, _) => {
                if *existing_k == key {
                    *self = Self::Empty;
                }
            }
            Self::Map(map) => {
                map.remove(&key);
                if map.is_empty() {
                    *self = Self::Empty;
                } else if map.len() == 1 {
                    let (&k, &v) = map.iter().next().unwrap();
                    *self = Self::Single(k, v);
                }
            }
        }
    }

    #[inline]
    fn for_each_value(&self, mut f: impl FnMut(NodeId)) {
        match self {
            Self::Empty => {}
            Self::Single(_, v) => f(*v),
            Self::Map(map) => {
                for &v in map.values() {
                    f(v);
                }
            }
        }
    }

    #[cfg(test)]
    fn keys_vec(&self) -> Vec<i64> {
        match self {
            Self::Empty => Vec::new(),
            Self::Single(k, _) => vec![*k],
            Self::Map(map) => map.keys().copied().collect(),
        }
    }
}

/// Compact reverse-index entry: 0 heap allocations for unique block hashes.
#[derive(Debug)]
enum CompactNodeIds {
    Single(NodeId),
    Many(Box<FxHashSet<NodeId>>),
}

impl CompactNodeIds {
    #[inline]
    fn len(&self) -> usize {
        match self {
            Self::Single(_) => 1,
            Self::Many(set) => set.len(),
        }
    }

    #[inline]
    fn is_empty(&self) -> bool {
        match self {
            Self::Single(_) => false,
            Self::Many(set) => set.is_empty(),
        }
    }

    #[inline]
    fn only(&self) -> Option<NodeId> {
        match self {
            Self::Single(id) => Some(*id),
            Self::Many(set) if set.len() == 1 => set.iter().next().copied(),
            Self::Many(_) => None,
        }
    }

    fn insert(&mut self, id: NodeId) {
        match self {
            Self::Single(existing) => {
                if *existing != id {
                    let prev = *existing;
                    let mut set = FxHashSet::with_capacity_and_hasher(2, Default::default());
                    set.insert(prev);
                    set.insert(id);
                    *self = Self::Many(Box::new(set));
                }
            }
            Self::Many(set) => {
                set.insert(id);
            }
        }
    }

    /// Removes `id`; returns `true` when the entry becomes empty and should be
    /// removed from `by_hash`.
    #[must_use]
    fn remove(&mut self, id: NodeId) -> bool {
        match self {
            Self::Single(existing) => *existing == id,
            Self::Many(set) => {
                set.remove(&id);
                if set.is_empty() {
                    true
                } else {
                    if set.len() == 1 {
                        let only = *set.iter().next().unwrap();
                        *self = Self::Single(only);
                    }
                    false
                }
            }
        }
    }

    #[inline]
    fn any(&self, mut f: impl FnMut(NodeId) -> bool) -> bool {
        match self {
            Self::Single(id) => f(*id),
            Self::Many(set) => set.iter().copied().any(f),
        }
    }

    #[inline]
    fn find(&self, mut f: impl FnMut(NodeId) -> bool) -> Option<NodeId> {
        match self {
            Self::Single(id) => f(*id).then_some(*id),
            Self::Many(set) => set.iter().copied().find(|&id| f(id)),
        }
    }

    #[inline]
    fn extend_into(&self, out: &mut Vec<NodeId>) {
        match self {
            Self::Single(id) => out.push(*id),
            Self::Many(set) => out.extend(set.iter().copied()),
        }
    }
}

const _: () = assert!(size_of::<CompactWorkers>() <= 16);
const _: () = assert!(size_of::<CompactChildren>() <= 24);
const _: () = assert!(size_of::<CompactNodeIds>() <= 16);

/// Result of [`HashTree::match_prefix`]. `Default` is the no-match result:
/// zero depth, no carriers on any tier.
#[derive(Debug, Clone, Default)]
pub struct MatchResult {
    /// Number of leading block hashes from the input slice that matched a
    /// path from the root.
    pub matched_blocks: usize,
    /// Every worker holding the deepest matched node, and the tiers it holds
    /// it on. A worker without the device bit serves the prefix by loading it
    /// back from a lower tier — cheaper than a cold prefill, dearer than
    /// serving in place — which is the ordering a policy would prefer on.
    /// Empty when `matched_blocks == 0`.
    ///
    /// The single carrier list: [`Self::workers`] and [`Self::device_workers`]
    /// are derived from it, so no two views of one match can disagree.
    pub tiers: HashMap<KvWorkerId, Tiers>,
}

impl MatchResult {
    /// Whether `worker` holds the deepest matched node on any tier.
    /// Prefer this to `workers().contains(…)`, which clones every carrier
    /// (each one a `String` allocation) to answer a membership question.
    pub fn holds(&self, worker: &KvWorkerId) -> bool {
        self.tiers.contains_key(worker)
    }

    /// Workers holding the deepest matched node on ANY tier.
    pub fn workers(&self) -> HashSet<KvWorkerId> {
        self.tiers.keys().cloned().collect()
    }

    /// The subset of [`Self::workers`] holding the deepest matched node on
    /// device.
    pub fn device_workers(&self) -> HashSet<KvWorkerId> {
        self.tiers
            .iter()
            .filter(|(_, tiers)| tiers.contains(Tiers::DEVICE))
            .map(|(w, _)| w.clone())
            .collect()
    }
}

/// Internal stable handle to a tree node.
///
/// We use an arena (`FxHashMap<NodeId, Node>`) instead of `Arc<RwLock<Node>>`
/// + `Weak` because:
/// 1. We need to enumerate every node (e.g. for `clear_worker` and
///    `evict_lru`); a flat map is direct and cheap.
/// 2. The reverse index needs a *stable* key per node — `Weak` would force
///    upgrades on every lookup and complicate prune semantics.
///
/// Node ids are unique *within a shard* only; the shard a node lives in is
/// implied by the chain root, never stored.
type NodeId = u64;

/// A single tree node. Non-root nodes are keyed by their `block_hash`
/// (which is shared across siblings only insofar as the reverse index
/// records every position); within a single parent's children map there is
/// at most one child per `block_hash`.
///
/// `last_used` is an [`AtomicU64`] of milliseconds since [`PROCESS_EPOCH`].
/// Storing it atomically lets the match path mutate it under a *read* lock
/// on [`TreeState`], which is essential because matching is on the routing
/// hot path. `Relaxed` ordering is sufficient: eviction only needs
/// approximate freshness, and ties at the millisecond boundary tie-break
/// by [`NodeId`].
#[derive(Debug)]
struct Node {
    block_hash: i64,
    /// Hash of the parent block on the chain that produced this node, or
    /// `None` if this node hangs directly off the root sentinel.
    /// Stored for diagnostic / chain-reconstruction only — the actual
    /// parent pointer lives in [`Node::parent`]. Tests and future
    /// inspectors read this; suppress dead-code warning in non-test builds.
    #[allow(dead_code)]
    parent_block_hash: Option<i64>,
    /// `None` only for the root sentinel.
    parent: Option<NodeId>,
    /// Carriers of the chain ending here, each with the tiers it holds the
    /// block on. A carrier is dropped the moment its last tier bit clears;
    /// an entry with empty tiers never exists (see [`TreeState::insert`]).
    workers: CompactWorkers,
    /// Children keyed by next-block hash.
    children: CompactChildren,
    last_used: AtomicU64,
}

impl Node {
    fn new_child(block_hash: i64, parent_block_hash: Option<i64>, parent: NodeId) -> Self {
        Self {
            block_hash,
            parent_block_hash,
            parent: Some(parent),
            workers: CompactWorkers::Empty,
            children: CompactChildren::Empty,
            last_used: AtomicU64::new(now_millis()),
        }
    }
}

/// Where one `insert` hangs its chain. The two halves are separate because a
/// root-attach still records the hash: [`TreeState::resolve_parent`]'s case 3
/// keeps `parent_block_hash` on the chain's first node so a later
/// `BlockStored` for that parent can relink it through the reverse index, and
/// [`HashTree::route_insert`] has to force a root-attach in a shard that may
/// hold a local copy of the hash. Collapsing them back into one `Option`
/// silently drops that breadcrumb.
#[derive(Clone, Copy, Debug)]
struct ParentLink {
    /// Fed to [`TreeState::resolve_parent`]. `None` roots the chain whatever
    /// the shard's own reverse index holds.
    attach: Option<i64>,
    /// Recorded as the first node's `parent_block_hash`.
    breadcrumb: Option<i64>,
}

/// Inner mutable state of one shard. Cross-method invariants:
///
/// * `nodes[ROOT_ID]` is always present and is the only node with
///   `parent == None`.
/// * For every non-root node `n`: `nodes[n.parent].children[&n.block_hash]
///   == n`'s id (i.e., parent's child pointer round-trips).
/// * `by_hash[h]` contains the id of every non-root node `n` with
///   `n.block_hash == h`. Root is never in `by_hash`.
/// * Pruning runs after every worker-removal that empties a node: prune
///   detaches from parent, removes from `by_hash`, and recurses upward.
///
/// Node ids are unique within this shard only; two shards may both mint
/// id 1.
#[derive(Debug)]
struct TreeState {
    nodes: FxHashMap<NodeId, Node>,
    by_hash: FxHashMap<i64, CompactNodeIds>,
    next_id: NodeId,
    /// Shard-local worker interner so per-node maps store 4-byte `WorkerIdx`
    /// handles instead of cloning `KvWorkerId` strings on every block.
    workers: WorkerInterner,
    /// Nodes each carrier holds, per tier. Booked at every site where a
    /// carrier's tier bits on a node change (`account_add_idx` /
    /// `account_remove_idx` / `account_remove_counts_idx`), so a scrape reads
    /// it without walking the tree. A carrier holding nothing has no row.
    occupancy: FxHashMap<WorkerIdx, TierCounts>,
    /// Times the occupancy bookkeeping contradicted itself, by reason. Both
    /// reasons mean the same class of bug — bits added without being booked —
    /// but the symptom the operator sees is a worker's
    /// `sgl_router_kv_tree_blocks` rows vanishing while it still holds nodes,
    /// which the metric's own HELP text says means "this worker publishes
    /// nothing". A counter is the only thing separating those.
    accounting_errors: [u64; ACCOUNTING_REASONS.len()],
}

/// Reasons in [`TreeState::accounting_errors`] order.
pub const ACCOUNTING_REASONS: [&str; 2] = ["missing_row", "underflow"];
const REASON_MISSING_ROW: usize = 0;
const REASON_UNDERFLOW: usize = 1;

const ROOT_ID: NodeId = 0;
/// Sentinel block_hash for the root. Real workers can in principle emit
/// `i64::MIN`, but the root is never looked up via `by_hash` so collisions
/// don't matter.
const ROOT_HASH_SENTINEL: i64 = i64::MIN;

impl TreeState {
    fn new() -> Self {
        let mut nodes = FxHashMap::default();
        nodes.insert(
            ROOT_ID,
            Node {
                block_hash: ROOT_HASH_SENTINEL,
                parent_block_hash: None,
                parent: None,
                workers: CompactWorkers::Empty,
                children: CompactChildren::Empty,
                last_used: AtomicU64::new(now_millis()),
            },
        );
        Self {
            nodes,
            by_hash: FxHashMap::default(),
            next_id: 1,
            workers: WorkerInterner::default(),
            occupancy: FxHashMap::default(),
            accounting_errors: [0; ACCOUNTING_REASONS.len()],
        }
    }

    fn alloc_id(&mut self) -> NodeId {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    /// Book `delta` nodes-per-tier newly held by `worker` — one row lookup
    /// per chain in `insert`, or per chunk-carrier in snapshot restore.
    fn account_add_idx(&mut self, worker: WorkerIdx, delta: TierCounts) {
        if delta.iter().all(|&c| c == 0) {
            return;
        }
        match self.occupancy.get_mut(&worker) {
            Some(counts) => {
                for (acc, d) in counts.iter_mut().zip(delta) {
                    *acc += d;
                }
            }
            None => {
                self.occupancy.insert(worker, delta);
            }
        }
    }

    /// Book one node's worth of `removed` tier bits `worker` no longer holds.
    fn account_remove_idx(&mut self, worker: WorkerIdx, removed: Tiers) {
        let mut delta = TierCounts::default();
        tally_tiers(&mut delta, removed);
        self.account_remove_counts_idx(worker, delta);
    }

    /// Book `delta` nodes-per-tier `worker` no longer holds, dropping the
    /// carrier's row once it holds nothing.
    ///
    /// Takes a whole-carrier delta rather than one node's bits so
    /// `clear_worker` can book a fleet-sized tree in ONE call: booking per
    /// node would emit one `error!` per node on the failure path below, which
    /// is hundreds of thousands of lines written while holding the tree's
    /// write lock — every routing decision blocked behind a log flood.
    fn account_remove_counts_idx(&mut self, worker: WorkerIdx, delta: TierCounts) {
        if delta.iter().all(|&c| c == 0) {
            return;
        }
        let Some(counts) = self.occupancy.get_mut(&worker) else {
            self.accounting_errors[REASON_MISSING_ROW] += 1;
            let resolved = self.workers.resolve(worker);
            error!(
                worker = %resolved.url,
                dp_rank = resolved.dp_rank,
                "tree invariant violation: releasing tiers for a carrier with no occupancy row",
            );
            return;
        };
        let mut underflowed = false;
        for (acc, d) in counts.iter_mut().zip(delta) {
            underflowed |= *acc < d;
            *acc = acc.saturating_sub(d);
        }
        if underflowed {
            // Saturating so a release can never wrap the gauge — but then the
            // all-zero test below would drop a row for a carrier that still
            // holds nodes, and a missing series reads as "this worker
            // publishes nothing". Count it so a release build is not blind;
            // assert so a debug run stops at the release that exposed it.
            self.accounting_errors[REASON_UNDERFLOW] += 1;
            debug_assert!(
                false,
                "occupancy underflow: a tier was released that was never booked",
            );
        }
        if counts.iter().all(|&c| c == 0) {
            self.occupancy.remove(&worker);
        }
    }

    /// Insert a brand-new child under `parent_id` and wire up the reverse
    /// index. Caller is responsible for ensuring `parent_id`'s child slot
    /// for `block_hash` is empty (else this overwrites it).
    ///
    /// Returns `None` if `parent_id` does not exist — an invariant
    /// violation. The pump runs in a long-lived task; panicking here would
    /// take down the entire cache-aware path, so we log and bail.
    fn create_child(
        &mut self,
        parent_id: NodeId,
        block_hash: i64,
        parent_block_hash: Option<i64>,
    ) -> Option<NodeId> {
        let id = self.alloc_id();
        self.nodes.insert(
            id,
            Node::new_child(block_hash, parent_block_hash, parent_id),
        );
        let Some(parent) = self.nodes.get_mut(&parent_id) else {
            error!(
                parent_id,
                block_hash,
                "tree invariant violation: create_child called with unknown parent_id; discarding new node",
            );
            self.nodes.remove(&id);
            return None;
        };
        parent.children.insert(block_hash, id);
        self.by_hash
            .entry(block_hash)
            .and_modify(|ids| ids.insert(id))
            .or_insert(CompactNodeIds::Single(id));
        Some(id)
    }

    /// The child of `parent_id` keyed by `block_hash`, created with
    /// `parent_block_hash` as its breadcrumb when absent. `None` only when
    /// `parent_id` itself is missing — see [`Self::create_child`].
    fn child_or_create(
        &mut self,
        parent_id: NodeId,
        block_hash: i64,
        parent_block_hash: Option<i64>,
    ) -> Option<NodeId> {
        let existing = self
            .nodes
            .get(&parent_id)
            .and_then(|n| n.children.get(block_hash));
        existing.or_else(|| self.create_child(parent_id, block_hash, parent_block_hash))
    }

    /// Pick the parent node id for an incoming `BlockStored` event, given
    /// that this shard is already known to own (or be the fallback for)
    /// the chain.
    ///
    /// Resolution order:
    /// 1. `parent_hash == None` → root.
    /// 2. A carrier already containing `worker` → use it.
    /// 3. No carrier contains the worker (none at all, or only other
    ///    workers'): fall back to root. The
    ///    new chain still carries `parent_hash` on its first node so that
    ///    if the parent's `BlockStored` arrives later we can reconstruct
    ///    the link via the reverse index.
    ///
    /// Takes only [`ParentLink::attach`]; case 3's breadcrumb is applied by
    /// the caller, which is why a forced root-attach can still record the
    /// hash. [`HashTree::route_insert`] has already made this decision
    /// globally: case 1 and the no-owner fallback arrive as `None`, a
    /// `parent_hash` no shard carries arrives unchanged and lands on case 3
    /// here, and case 2 arrives pointing into this shard. The
    /// remaining root fallback is defence against a routing/local
    /// disagreement.
    fn resolve_parent(
        &self,
        worker: &KvWorkerId,
        worker_idx: WorkerIdx,
        parent_hash: Option<i64>,
    ) -> NodeId {
        let Some(parent_hash) = parent_hash else {
            return ROOT_ID;
        };
        let Some(candidates) = self.by_hash.get(&parent_hash) else {
            debug!(
                worker = %worker.url,
                dp_rank = worker.dp_rank,
                parent_hash,
                "parent_hash not in tree; attaching new chain to root",
            );
            return ROOT_ID;
        };
        // Only a carrier this worker holds: hanging the chain under another
        // worker's node would hide it from `prefix_depths`, which counts a
        // worker from level 1.
        if let Some(cand) = candidates.find(|cand| {
            self.nodes
                .get(&cand)
                .is_some_and(|n| n.workers.contains(worker_idx))
        }) {
            return cand;
        }
        debug!(
            worker = %worker.url,
            dp_rank = worker.dp_rank,
            parent_hash,
            n_candidates = candidates.len(),
            "parent_hash carried only by other workers; attaching new chain to root",
        );
        ROOT_ID
    }

    /// Mark every node along `block_hashes` as held by `worker` on `tiers`,
    /// adding to whatever tiers it already holds there. Empty `tiers` is a
    /// no-op: a carrier entry with no tier would be an owner of nothing, and
    /// `remove` relies on "no bits ⇒ no entry" to know when to prune.
    fn insert(
        &mut self,
        worker: &KvWorkerId,
        parent: ParentLink,
        block_hashes: &[i64],
        tiers: Tiers,
    ) {
        if block_hashes.is_empty() || tiers.is_empty() {
            return;
        }
        let worker_idx = self.workers.intern(worker);
        let mut current = self.resolve_parent(worker, worker_idx, parent.attach);
        let mut prev_hash = parent.breadcrumb;
        let now = now_millis();
        // Occupancy is booked once for the whole chain, not per block.
        let mut delta = TierCounts::default();
        for &h in block_hashes {
            // `break`, not `return`: the tier bits are already written into
            // the nodes visited so far, so bailing without reaching
            // `account_add` below would leave the occupancy gauge permanently
            // short by exactly those blocks.
            let Some(child_id) = self.child_or_create(current, h, prev_hash) else {
                break;
            };
            let Some(child) = self.nodes.get_mut(&child_id) else {
                error!(
                    child_id,
                    block_hash = h,
                    "tree invariant violation: child node missing immediately after fetch/create; aborting chain",
                );
                break;
            };
            let (added, newly_present) = child.workers.add_tiers(worker_idx, tiers);
            child.last_used.store(now, Ordering::Relaxed);
            if newly_present {
                self.workers.add_ref(worker_idx);
            }
            tally_tiers(&mut delta, added);
            current = child_id;
            prev_hash = Some(h);
        }
        self.account_add_idx(worker_idx, delta);
        self.workers.release_if_unused(worker_idx);
    }

    /// Whether this shard's reverse index carries any of `block_hashes`, so
    /// [`HashTree::remove_tiered`] can skip it under a read lock instead of
    /// write-locking it to find there was nothing to do.
    fn carries_any(&self, block_hashes: &[i64]) -> bool {
        block_hashes.iter().any(|h| self.by_hash.contains_key(h))
    }

    /// Clear `tiers` from `worker`'s hold on every node carrying any hash in
    /// `block_hashes`. The worker leaves a node once no tier bit remains, and
    /// a node that becomes empty + childless is pruned.
    fn remove(&mut self, worker: &KvWorkerId, block_hashes: &[i64], tiers: Tiers) {
        let Some(worker_idx) = self.workers.get_idx(worker) else {
            return;
        };
        // Collect all node ids to touch (fixed snapshot — avoids iterator
        // invalidation when pruning mutates `by_hash`).
        let mut targets: Vec<NodeId> = Vec::new();
        for h in block_hashes {
            if let Some(ids) = self.by_hash.get(h) {
                ids.extend_into(&mut targets);
            }
        }
        let mut departed_nodes = 0usize;
        for id in targets {
            // Node may already be gone if a previous prune in this batch
            // cascaded through it — skip silently.
            let (prunable, released) = match self.nodes.get_mut(&id) {
                Some(node) => {
                    let (released, departed) = node.workers.remove_tiers(worker_idx, tiers);
                    if departed {
                        departed_nodes += 1;
                    }
                    (
                        node.workers.is_empty() && node.children.is_empty(),
                        released,
                    )
                }
                None => (false, Tiers::default()),
            };
            self.account_remove_idx(worker_idx, released);
            if prunable {
                self.prune_cascade(id);
            }
        }
        self.workers.dec_refs(worker_idx, departed_nodes);
    }

    fn clear_worker(&mut self, worker: &KvWorkerId) {
        let Some(worker_idx) = self.workers.get_idx(worker) else {
            return;
        };
        // Snapshot ids before mutation.
        let ids: Vec<NodeId> = self
            .nodes
            .keys()
            .copied()
            .filter(|&id| id != ROOT_ID)
            .collect();
        let mut prune_candidates: Vec<NodeId> = Vec::new();
        // Accumulated over every node, then booked once — see
        // `account_remove_counts_idx`.
        let mut delta = TierCounts::default();
        let mut departed_nodes = 0usize;
        for id in ids {
            let removed = self.nodes.get_mut(&id).and_then(|node| {
                node.workers
                    .remove(worker_idx)
                    .map(|held| (held, node.workers.is_empty() && node.children.is_empty()))
            });
            if let Some((held, prunable)) = removed {
                departed_nodes += 1;
                tally_tiers(&mut delta, held);
                if prunable {
                    prune_candidates.push(id);
                }
            }
        }
        self.account_remove_counts_idx(worker_idx, delta);
        debug_assert!(
            !self.occupancy.contains_key(&worker_idx),
            "occupancy row remained after clearing every node for worker",
        );
        self.occupancy.remove(&worker_idx);
        self.workers.dec_refs(worker_idx, departed_nodes);
        self.workers.release_if_unused(worker_idx);
        for id in prune_candidates {
            // Re-check: cascading prune from a sibling may have already
            // removed this id.
            if self.nodes.contains_key(&id) {
                self.prune_cascade(id);
            }
        }
    }

    /// Detach `start` and walk up, pruning every ancestor that becomes
    /// empty + childless. Iterative — chains can be long.
    fn prune_cascade(&mut self, start: NodeId) {
        let mut cursor = start;
        loop {
            if cursor == ROOT_ID {
                return;
            }
            // Peek at the node before removal so we know its parent + hash.
            let (parent_id, block_hash) = match self.nodes.get(&cursor) {
                Some(n) => match n.parent {
                    Some(p) => (p, n.block_hash),
                    None => {
                        error!(
                            cursor,
                            "tree invariant violation: non-root node has no parent; aborting prune",
                        );
                        return;
                    }
                },
                None => return,
            };
            // Confirm prune precondition (cheap defensive check).
            let prunable = self
                .nodes
                .get(&cursor)
                .map(|n| n.workers.is_empty() && n.children.is_empty())
                .unwrap_or(false);
            if !prunable {
                return;
            }
            // Detach from parent's children map.
            if let Some(parent) = self.nodes.get_mut(&parent_id) {
                parent.children.remove(block_hash);
            }
            // Remove from reverse index.
            if let Some(ids) = self.by_hash.get_mut(&block_hash) {
                if ids.remove(cursor) {
                    self.by_hash.remove(&block_hash);
                }
            }
            // Drop the node itself.
            self.nodes.remove(&cursor);
            // Walk up.
            cursor = parent_id;
            // Stop unless the parent is now also empty + childless.
            let parent_prunable = self
                .nodes
                .get(&cursor)
                .map(|n| cursor != ROOT_ID && n.workers.is_empty() && n.children.is_empty())
                .unwrap_or(false);
            if !parent_prunable {
                return;
            }
        }
    }

    /// Whether `hash` starts a chain in this shard: a direct child of the root.
    fn is_chain_root(&self, hash: i64) -> bool {
        self.nodes
            .get(&ROOT_ID)
            .is_some_and(|root| root.children.contains_key(hash))
    }

    /// Read-only match path. Takes `&self` (not `&mut self`) so the public
    /// [`HashTree::match_prefix`] can hold only a read lock — matching is
    /// the routing hot path and write-locking it would serialise all
    /// routing decisions across tokio worker threads. `last_used` is an
    /// [`AtomicU64`] specifically so the touch-on-descend can happen
    /// through a shared reference.
    ///
    /// Note the asymmetry with [`TreeState::resolve_parent`] (used by
    /// `insert`): that function disambiguates a multi-candidate
    /// `parent_hash` by preferring a worker-owned node. This function has
    /// no worker context to do the same, so multiple candidates fall back
    /// to root. The asymmetry is intentional for v1; the public doc on
    /// [`HashTree::match_prefix`] documents the policy for callers.
    fn match_prefix(&self, parent_hash: Option<i64>, block_hashes: &[i64]) -> MatchResult {
        if block_hashes.is_empty() {
            return MatchResult::default();
        }
        // Determine starting node: root, or the unique node carrying
        // `parent_hash`. Multiple matches: bail to root (caller should
        // have a single canonical context).
        let start = match parent_hash {
            None => ROOT_ID,
            Some(p) => self
                .by_hash
                .get(&p)
                .and_then(CompactNodeIds::only)
                .unwrap_or(ROOT_ID),
        };

        let mut current = start;
        let mut matched = 0usize;
        let now = now_millis();
        for &h in block_hashes {
            let next = self.nodes.get(&current).and_then(|n| n.children.get(h));
            match next {
                Some(child_id) => {
                    // Touch as we descend. Atomic store under a shared
                    // borrow — no &mut needed.
                    if let Some(child) = self.nodes.get(&child_id) {
                        child.last_used.store(now, Ordering::Relaxed);
                    }
                    current = child_id;
                    matched += 1;
                }
                None => break,
            }
        }
        // `current` is the deepest matched node once anything matched; with
        // nothing matched it is still `start`, whose carriers belong to the
        // caller-supplied parent and must not be reported.
        let tiers: HashMap<KvWorkerId, Tiers> = (matched > 0)
            .then(|| self.nodes.get(&current))
            .flatten()
            .map(|n| n.workers.to_worker_map(&self.workers))
            .unwrap_or_default();
        MatchResult {
            matched_blocks: matched,
            tiers,
        }
    }

    /// Contiguous prefix depth for every worker on the chain, in one descent.
    /// `insert` marks a worker at every node it descends, so "holds the first
    /// `d` blocks" means present at each of levels `1..=d`. A worker is frozen
    /// at the first level that omits it, so a `remove`d interior node stops the
    /// count at the hole instead of counting past it.
    fn prefix_depths(
        &self,
        parent_hash: Option<i64>,
        block_hashes: &[i64],
    ) -> HashMap<KvWorkerId, usize> {
        if block_hashes.is_empty() {
            return HashMap::new();
        }
        // Same start resolution as `match_prefix`: an ambiguous `parent_hash`
        // has no worker context to disambiguate, so fall back to root.
        let start = match parent_hash {
            None => ROOT_ID,
            Some(p) => self
                .by_hash
                .get(&p)
                .and_then(CompactNodeIds::only)
                .unwrap_or(ROOT_ID),
        };
        // Track interned `WorkerIdx` values in-place across the walk; resolve
        // and clone `KvWorkerId` once on the way out.
        let mut depths: Vec<(WorkerIdx, usize)> = Vec::new();
        let mut alive: Vec<WorkerIdx> = Vec::new();
        let mut current = start;
        let mut reached = 0usize;
        let now = now_millis();
        for &h in block_hashes {
            let Some(child_id) = self.nodes.get(&current).and_then(|n| n.children.get(h)) else {
                break;
            };
            let Some(child) = self.nodes.get(&child_id) else {
                break;
            };
            child.last_used.store(now, Ordering::Relaxed);
            current = child_id;
            reached += 1;
            if reached == 1 {
                debug_assert!(alive.is_empty());
                // Absent here means never in `alive`: a tail held without
                // block 0 is reported as holding nothing. Presence is "on any
                // tier" — a worker whose device copy was evicted but whose
                // host backup remains still holds the level.
                child.workers.for_each(|w, _| alive.push(w));
            } else {
                alive.retain(|&w| {
                    if child.workers.contains(w) {
                        true
                    } else {
                        depths.push((w, reached - 1));
                        false
                    }
                });
            }
            if alive.is_empty() {
                break;
            }
        }
        // Whoever is still tracked held every level the walk reached.
        let mut out = HashMap::with_capacity(depths.len() + alive.len());
        for (w, d) in depths {
            out.insert(self.workers.resolve(w).clone(), d);
        }
        for w in alive {
            out.insert(self.workers.resolve(w).clone(), reached);
        }
        out
    }

    /// Count of *non-root* nodes in this shard.
    fn node_count(&self) -> usize {
        // Subtract one for the root sentinel.
        self.nodes.len().saturating_sub(1)
    }

    /// Drop already-empty (no-worker, no-child) leaves in this shard. These
    /// hang around only because of pruning races — they're free wins.
    /// Returns the number of nodes dropped (including cascade ancestors).
    fn drop_empty_leaves(&mut self) -> usize {
        let count_before = self.nodes.len();
        let empty_leaves: Vec<NodeId> = self
            .nodes
            .iter()
            .filter_map(|(&id, n)| {
                if id != ROOT_ID && n.workers.is_empty() && n.children.is_empty() {
                    Some(id)
                } else {
                    None
                }
            })
            .collect();
        for id in empty_leaves {
            if self.nodes.contains_key(&id) {
                self.prune_cascade(id);
            }
        }
        count_before - self.nodes.len()
    }

    /// Timestamp + shard-local id of the LRU leaf, for global eviction
    /// ordering; `None` if the shard has no leaves. Millisecond ties break
    /// by `NodeId`, and `last_used` is read `Relaxed` — approximate
    /// freshness is fine for eviction.
    fn lru_leaf(&self) -> Option<(u64, NodeId)> {
        let mut oldest: Option<(u64, NodeId)> = None;
        for (&id, n) in &self.nodes {
            if id == ROOT_ID || !n.children.is_empty() {
                continue;
            }
            let ts = n.last_used.load(Ordering::Relaxed);
            match oldest {
                None => oldest = Some((ts, id)),
                Some((cur_ts, cur_id)) if (ts, id) < (cur_ts, cur_id) => oldest = Some((ts, id)),
                _ => {}
            }
        }
        oldest
    }

    /// Force-evict the leaf with shard-local id `victim` and cascade-prune.
    /// Returns the number of nodes removed, or 0 if the node is gone or is
    /// no longer a leaf (raced away between selection and eviction).
    ///
    /// Eviction intentionally evicts, so the carriers are dropped even though
    /// they still hold the block. They are drained rather than cleared so each
    /// one's tiers can be released through `account_remove`, keeping the
    /// occupancy gauge in step, and so the cascade precondition holds.
    fn evict_leaf(&mut self, victim: NodeId) -> usize {
        let is_leaf = self
            .nodes
            .get(&victim)
            .map(|n| n.children.is_empty())
            .unwrap_or(false);
        if !is_leaf {
            return 0;
        }
        let count_before = self.nodes.len();
        let drained = match self.nodes.get_mut(&victim) {
            Some(node) => std::mem::take(&mut node.workers),
            None => CompactWorkers::Empty,
        };
        match drained {
            CompactWorkers::Empty => {}
            CompactWorkers::Single(worker, held) => {
                self.account_remove_idx(worker, held);
                self.workers.dec_refs(worker, 1);
            }
            CompactWorkers::Map(map) => {
                for (worker, held) in *map {
                    self.account_remove_idx(worker, held);
                    self.workers.dec_refs(worker, 1);
                }
            }
        }
        self.prune_cascade(victim);
        count_before - self.nodes.len()
    }
}

/// Public hash-keyed radix tree. Cheap to clone an [`Arc`] of; the
/// underlying state is `Send + Sync`. Split into [`N_SHARDS`] independent
/// [`TreeState`]s keyed by chain root, with writers serialised by
/// [`Self::writer`] — see the module docs for both.
#[derive(Debug)]
pub struct HashTree {
    shards: Vec<RwLock<TreeState>>,
    /// Held for the whole of every mutation, so a multi-shard write and the
    /// cross-shard scan that chose its target are atomic against the other
    /// writer. Readers never take it.
    writer: Mutex<()>,
    pub(super) lora: Mutex<HashMap<KvWorkerId, sgl_kv_indexer::lora::LoraIndex>>,
    /// Route-time predictions, kept apart from the event-driven shards.
    pending: PendingPrefixes,
    /// Where each chat with images was routed, per worker URL. KV events can
    /// confirm such a chat only up to its first image (the engine derives image
    /// token ids from pixels the router never sees), so this remembers the
    /// rest for `--cache-media-affinity-ttl-ms`.
    media: PendingPrefixes,
    /// The same placements per DP rank, owned as `"{url}#{rank}"`.
    media_ranks: PendingPrefixes,
    /// Token ids marking an image in a rendered prompt; a prompt carrying one
    /// is a media chat.
    media_tokens: OnceLock<Vec<u32>>,
    /// Lookups where media affinity broke a tie on the shared prefix.
    media_tiebreaks: AtomicU64,
}

impl Default for HashTree {
    fn default() -> Self {
        Self::new()
    }
}

impl HashTree {
    pub fn new() -> Self {
        let mut shards = Vec::with_capacity(N_SHARDS);
        for _ in 0..N_SHARDS {
            shards.push(RwLock::new(TreeState::new()));
        }
        Self {
            shards,
            writer: Mutex::new(()),
            lora: Mutex::new(HashMap::new()),
            pending: PendingPrefixes::default(),
            media: PendingPrefixes::default(),
            media_ranks: PendingPrefixes::default(),
            media_tokens: OnceLock::new(),
            media_tiebreaks: AtomicU64::new(0),
        }
    }

    pub fn pending(&self) -> &PendingPrefixes {
        &self.pending
    }

    pub fn media(&self) -> &PendingPrefixes {
        &self.media
    }

    pub fn media_ranks(&self) -> &PendingPrefixes {
        &self.media_ranks
    }

    pub(crate) fn record_media_tiebreak(&self) {
        self.media_tiebreaks.fetch_add(1, Ordering::Relaxed);
    }

    pub fn media_tiebreaks(&self) -> u64 {
        self.media_tiebreaks.load(Ordering::Relaxed)
    }

    /// Set the image placeholder token ids once, at startup.
    pub fn set_media_tokens(&self, ids: Vec<u32>) {
        let _ = self.media_tokens.set(ids);
    }

    /// Position of the prompt's first image placeholder when media affinity is
    /// enabled and the placeholder carries its identity tag, which only a chat's
    /// routing ids do (see [`crate::tokenizer::tag_images`]). `None` for a text
    /// prompt, with media affinity off, or for ids that were never tagged: a
    /// caller's `input_ids`, or a `/generate` or completions prompt spelling the
    /// placeholder out. Those carry no image identity, so a placement keyed from
    /// them would stand for every image behind the same text; they route by
    /// their text, as without media affinity.
    pub fn first_media_position(&self, tokens: &[u32]) -> Option<usize> {
        if !self.media.is_enabled() {
            return None;
        }
        let ids = self.media_tokens.get().filter(|ids| !ids.is_empty())?;
        let position = tokens.iter().position(|t| ids.contains(t))?;
        (tokens.get(position + 1) == Some(&MEDIA_TAG_MARK)).then_some(position)
    }

    /// Whether media affinity applies to this prompt: it is enabled and the
    /// prompt carries a tagged image placeholder.
    pub fn is_media_prompt(&self, tokens: &[u32]) -> bool {
        self.first_media_position(tokens).is_some()
    }

    /// Resolve an `insert`'s `parent_hash` over the COMPLETE carrier set and
    /// return the shard to write in plus the [`ParentLink`] to write with,
    /// mirroring [`TreeState::resolve_parent`]:
    /// 1. `None` → root shard, nothing to attach to or record.
    /// 2. No shard carries it → root shard, attach `Some(p)`. No shard can
    ///    re-derive a parent from a hash none of them holds, so this lands on
    ///    `resolve_parent`'s case 3 and root-attaches there.
    /// 3. A `worker`-owned carrier ("owned" = held on ANY tier) → that
    ///    carrier's shard, attach `Some(p)`.
    /// 4. Only other workers' carriers → root shard, attach `None`: the
    ///    chain becomes an orphan the match re-anchor finds, since hung under
    ///    a node its worker does not hold it would be invisible to
    ///    `prefix_depths`.
    ///
    /// Case 4's `attach: None` is load-bearing: a shard that happens to hold
    /// one local copy of `parent_hash` would otherwise re-derive a parent
    /// from its partial reverse index and attach under a node the global
    /// decision rejected. The breadcrumb stays `Some(p)` throughout, because
    /// forcing the attach point is not a reason to forget which parent the
    /// engine named — the unsharded tree recorded it in every one of these
    /// cases.
    ///
    /// `block_hashes` is non-empty (the caller early-returns on empty).
    fn route_insert(
        &self,
        worker: &KvWorkerId,
        parent_hash: Option<i64>,
        block_hashes: &[i64],
    ) -> (usize, ParentLink) {
        let root_shard = shard_of(block_hashes[0]);
        let Some(p) = parent_hash else {
            return (
                root_shard,
                ParentLink {
                    attach: None,
                    breadcrumb: None,
                },
            );
        };
        // How many nodes carry `p`, and which shard holds one `worker` owns.
        let mut total_carriers = 0usize;
        let mut worker_owned_shard: Option<usize> = None;
        for (idx, shard) in self.shards.iter().enumerate() {
            let st = shard.read();
            let Some(ids) = st.by_hash.get(&p) else {
                continue;
            };
            // A prune drops the key with its last id, so an empty set should
            // not exist. Not depending on that: it would count as no carrier
            // yet still nominate this shard, and the write would root the
            // chain under a sentinel that is not `shard_of(block_hashes[0])`
            // — unreachable from `match_prefix(None, ..)` from then on.
            if ids.is_empty() {
                continue;
            }
            total_carriers += ids.len();
            if worker_owned_shard.is_none() {
                if let Some(worker_idx) = st.workers.get_idx(worker) {
                    if ids.any(|id| {
                        st.nodes
                            .get(&id)
                            .is_some_and(|n| n.workers.contains(worker_idx))
                    }) {
                        worker_owned_shard = Some(idx);
                    }
                }
            }
        }
        let breadcrumb = Some(p);
        match (total_carriers, worker_owned_shard) {
            // Nothing carries `p`, so no shard can resolve it to a node; it
            // root-attaches inside the shard, on `resolve_parent`'s case 3.
            (0, _) => (
                root_shard,
                ParentLink {
                    attach: breadcrumb,
                    breadcrumb,
                },
            ),
            (_, Some(idx)) => (
                idx,
                ParentLink {
                    attach: breadcrumb,
                    breadcrumb,
                },
            ),
            // Forced root-attach, breadcrumb kept.
            (_, None) => (
                root_shard,
                ParentLink {
                    attach: None,
                    breadcrumb,
                },
            ),
        }
    }

    /// Resolve the match path's start point across shards and return
    /// `(shard, effective_parent_hash)`. Only a UNIQUE carrier of `p` is
    /// honored; zero or several fall back to the root shard with `None`,
    /// for the reason [`Self::route_insert`] gives. The hot path passes
    /// `None` and never scatters. `block_hashes` is non-empty (the caller
    /// early-returns on empty).
    ///
    /// The result holds only for as long as no shard lock is dropped, so it
    /// is advisory: [`Self::descend_match_shard`] re-checks it under the
    /// descent's own lock.
    fn route_match(&self, parent_hash: Option<i64>, block_hashes: &[i64]) -> (usize, Option<i64>) {
        let root_shard = shard_of(block_hashes[0]);
        let Some(p) = parent_hash else {
            return (root_shard, None);
        };
        let mut total = 0usize;
        let mut only_shard: Option<usize> = None;
        for (idx, shard) in self.shards.iter().enumerate() {
            if let Some(ids) = shard.read().by_hash.get(&p).filter(|ids| !ids.is_empty()) {
                total += ids.len();
                only_shard = Some(idx);
                if total > 1 {
                    return (root_shard, None);
                }
            }
        }
        match total {
            1 => (only_shard.unwrap_or(root_shard), Some(p)),
            _ => (root_shard, None),
        }
    }

    /// Descend the shard that can answer for `parent_hash`, re-checking
    /// [`Self::route_match`]'s resolution under the descent's own read lock.
    ///
    /// The scan and the descent are separate lock scopes and readers never
    /// take [`Self::writer`], so a write in between can prune `p` or give it
    /// a second carrier in the chosen shard. The in-shard start resolution
    /// would then fall back to THAT shard's sentinel — but the chain hangs
    /// off `shard_of(block_hashes[0])`'s, so the descent matches nothing and
    /// a caller passing `Some(p)` silently gets `matched_blocks == 0` where
    /// the unsharded tree returns the real match. Re-checking makes the
    /// resolution and the descent atomic, and a stale one falls back to the
    /// chain's own root shard — which is what "fall back to root" means once
    /// the tree is sharded, and what the ambiguous case already does.
    ///
    /// A carrier appearing in a DIFFERENT shard is not re-checked: that
    /// costs a second cross-shard scan to turn a real match into a root
    /// fall-back. `block_hashes` is non-empty (callers early-return on
    /// empty).
    fn descend_match_shard<R>(
        &self,
        parent_hash: Option<i64>,
        block_hashes: &[i64],
        descend: impl Fn(&TreeState, Option<i64>) -> R,
    ) -> R {
        let (idx, effective_parent) = self.route_match(parent_hash, block_hashes);
        self.descend_routed(idx, effective_parent, block_hashes, descend)
    }

    /// The half of [`Self::descend_match_shard`] that runs after the scan,
    /// split out so a test can hand it a resolution that has already gone
    /// stale — the state a racing writer leaves behind, which no sequential
    /// call can reach.
    fn descend_routed<R>(
        &self,
        idx: usize,
        effective_parent: Option<i64>,
        block_hashes: &[i64],
        descend: impl Fn(&TreeState, Option<i64>) -> R,
    ) -> R {
        if let Some(p) = effective_parent {
            let shard = self.shards[idx].read();
            if shard.by_hash.get(&p).is_some_and(|ids| ids.len() == 1) {
                return descend(&shard, Some(p));
            }
        }
        descend(&self.shards[shard_of(block_hashes[0])].read(), None)
    }

    /// Base events retain their published keys. LoRA uses an independent
    /// per-worker ID map; raw IDs are never query keys for adapter requests.
    pub fn store_event(&self, worker: &KvWorkerId, event: &super::wire::BlockStored) {
        let tiers = Tiers::for_store(event.medium.as_deref());
        let Some(name) = event.lora_name.as_deref().filter(|s| !s.is_empty()) else {
            self.insert_tiered(worker, event.parent_block_hash, &event.block_hashes, tiers);
            return;
        };
        let mut maps = self.lora.lock();
        let stores =
            maps.entry(worker.clone())
                .or_default()
                .store(sgl_kv_indexer::lora::LoraStore {
                    hashes: event.block_hashes.clone(),
                    parent: event.parent_block_hash,
                    tokens: event.token_ids.clone(),
                    block_size: event.block_size as usize,
                    bigram: event.is_bigram,
                    name: name.to_string(),
                    salt: event.cache_salt.clone(),
                    tiers: tiers.bits(),
                    component_mask: None,
                });
        for store in stores {
            self.insert_tiered(
                worker,
                store.parent,
                &store.hashes,
                Tiers::from_bits(store.tiers),
            );
        }
    }

    pub fn remove_event(&self, worker: &KvWorkerId, hashes: &[i64], tiers: Tiers) {
        let mut maps = self.lora.lock();
        if let Some(map) = maps.get_mut(worker) {
            for (hash, bits) in map.remove(hashes, tiers.bits()) {
                self.remove_tiered(worker, &[hash], Tiers::from_bits(bits));
            }
        } else {
            self.remove_tiered(worker, hashes, tiers);
        }
    }

    pub(super) fn restore_lora(&self, maps: &[(KvWorkerId, Vec<sgl_kv_indexer::lora::LoraBlock>)]) {
        let mut lora = self.lora.lock();
        for (worker, blocks) in maps {
            lora.entry(worker.clone()).or_default().restore(blocks);
        }
    }

    /// Apply an untagged `BlockStored` event: a device store. See
    /// [`Self::insert_tiered`].
    pub fn insert(&self, worker: &KvWorkerId, parent_hash: Option<i64>, block_hashes: &[i64]) {
        self.insert_tiered(worker, parent_hash, block_hashes, Tiers::DEVICE);
    }

    /// Apply a `BlockStored` event on `tiers` (from its `medium`, via
    /// [`Tiers::for_store`]).
    ///
    /// Walks from `parent_hash`'s node (or root) and descends along
    /// `block_hashes`, marking every visited node as held by `worker` on
    /// `tiers` in addition to any tier it already holds there. Empty
    /// `block_hashes` or empty `tiers` is a no-op.
    pub fn insert_tiered(
        &self,
        worker: &KvWorkerId,
        parent_hash: Option<i64>,
        block_hashes: &[i64],
        tiers: Tiers,
    ) {
        if block_hashes.is_empty() || tiers.is_empty() {
            return;
        }
        // The scan and the write it feeds must be one critical section: a
        // prune in between re-roots the chain under the chosen shard's
        // sentinel and orphans it.
        let _writer = self.writer.lock();
        let (idx, parent) = self.route_insert(worker, parent_hash, block_hashes);
        self.shards[idx]
            .write()
            .insert(worker, parent, block_hashes, tiers);
    }

    /// Apply an untagged `BlockRemoved` event: the worker loses the blocks on
    /// every tier. See [`Self::remove_tiered`].
    pub fn remove(&self, worker: &KvWorkerId, block_hashes: &[i64]) {
        self.remove_tiered(worker, block_hashes, Tiers::ALL);
    }

    /// Apply a `BlockRemoved` event for `tiers` (from its `medium`, via
    /// [`Tiers::for_remove`]).
    ///
    /// For every node carrying any hash in `block_hashes`, clear `tiers`
    /// from `worker`'s hold on it. The worker stays an owner of the node
    /// while it holds the block on any other tier — a device eviction after a
    /// host backup leaves the worker a host-tier owner. Once no tier remains
    /// the worker is dropped, and nodes that become empty AND childless are
    /// pruned (cascading upward).
    ///
    /// Removing the worker from a node does NOT remove the node if other
    /// workers still hold it.
    ///
    /// A removed hash can be a chain root in one shard and an interior block
    /// elsewhere, so this fans out. A shard carrying none of the hashes is
    /// skipped under a READ lock — write-locking all [`N_SHARDS`] per
    /// `BlockRemoved` would block every routing match, the exact cost the
    /// sharding removes. Safe because [`Self::writer`] is held.
    pub fn remove_tiered(&self, worker: &KvWorkerId, block_hashes: &[i64], tiers: Tiers) {
        // Empty `tiers` clears nothing, so the fan-out below would take the
        // writer mutex and write-lock every carrying shard to do no work.
        if block_hashes.is_empty() || tiers.is_empty() {
            return;
        }
        let _writer = self.writer.lock();
        for shard in &self.shards {
            if !shard.read().carries_any(block_hashes) {
                continue;
            }
            shard.write().remove(worker, block_hashes, tiers);
        }
    }

    /// Apply an `AllBlocksCleared` event for `worker`.
    ///
    /// Fans out: a worker can hold chains in many shards. Also the
    /// scale-down path (`KvEventIndex::remove_worker`), which runs off the
    /// pump task — hence [`Self::writer`]. Pending prefixes are per URL, so
    /// clearing any rank drops the whole worker's.
    pub fn clear_worker(&self, worker: &KvWorkerId) {
        let mut lora = self.lora.lock();
        lora.remove(worker);
        let _writer = self.writer.lock();
        for shard in &self.shards {
            shard.write().clear_worker(worker);
        }
        self.pending.forget_worker(&worker.url);
        self.media.forget_worker(&worker.url);
        self.media_ranks
            .forget_worker(&format!("{}#{}", worker.url, worker.dp_rank));
    }

    /// Find the longest path from the root that matches a prefix of
    /// `block_hashes`, optionally starting from the node carrying
    /// `parent_hash`.
    ///
    /// Returns the deepest matched node's worker set and how many blocks
    /// matched.
    ///
    /// As a side-effect, touches `last_used` on every node visited along
    /// the match — so frequently-matched paths are kept hot for
    /// [`HashTree::evict_lru`]. The touch is an atomic `Relaxed` store, so
    /// this method only needs a read lock on a single shard and many
    /// threads can match concurrently across shards.
    ///
    /// # Ambiguous `parent_hash`
    /// If `parent_hash == Some(p)` and `p` is carried by multiple nodes
    /// (the "same hash in two chains" case), this method cannot
    /// disambiguate and falls back to matching from the root. Callers
    /// that need a specific chain should split the request or call with
    /// `parent_hash = None`. (`insert` resolves the same ambiguity by
    /// preferring a worker-owned candidate; `match_prefix` has no worker
    /// context, so the asymmetry is intentional.)
    ///
    /// # Orphaned chains
    /// When nothing matches from the root, the leading blocks may simply never
    /// have been announced to this router: an engine publishes a block once,
    /// when it stores it, so a router that subscribes after the engine cached a
    /// shared prefix (the chat template's preamble, a coding agent's long system
    /// prompt) never sees it, and every later chain arrives under an
    /// unknown parent and is rooted at its own first hash (`resolve_parent`).
    /// The root-anchored walk then misses at block 0 for every request. So
    /// unless the root match covers the whole query, this re-anchors on each
    /// later query block that starts a chain, however deep, counts the skipped
    /// blocks as matched, and keeps the deepest match: neither a short root
    /// match (another engine re-announced the preamble after a restart) nor one
    /// worker's short orphan chain early in the query may hide a longer chain.
    /// That is exact: block hashes chain over the whole prefix, so a stored
    /// block equal to query block `s` means blocks `0..=s` are identical, and
    /// an engine holding a block holds its ancestors.
    pub fn match_prefix(&self, parent_hash: Option<i64>, block_hashes: &[i64]) -> MatchResult {
        if block_hashes.is_empty() {
            return MatchResult::default();
        }
        let matched = self.descend_match_shard(parent_hash, block_hashes, |shard, parent| {
            shard.match_prefix(parent, block_hashes)
        });
        if parent_hash.is_some() || matched.matched_blocks == block_hashes.len() {
            return matched;
        }
        let mut best = matched;
        for (skip, shard) in self.chain_roots(block_hashes) {
            let mut candidate = self.shards[shard]
                .read()
                .match_prefix(None, &block_hashes[skip..]);
            candidate.matched_blocks += skip;
            if candidate.matched_blocks > best.matched_blocks {
                best = candidate;
                if best.matched_blocks == block_hashes.len() {
                    break;
                }
            }
        }
        best
    }

    /// How many leading blocks of `block_hashes` each worker holds
    /// contiguously, in one descent under one shard's read lock.
    /// [`Self::match_prefix`] names only the deepest matched node's holders,
    /// so it cannot answer this. Absent = none. Re-anchors past an unseen
    /// prefix exactly as [`Self::match_prefix`] does, so the two depths agree.
    pub fn prefix_depths(
        &self,
        parent_hash: Option<i64>,
        block_hashes: &[i64],
    ) -> HashMap<KvWorkerId, usize> {
        if block_hashes.is_empty() {
            return HashMap::new();
        }
        let mut depths = self.descend_match_shard(parent_hash, block_hashes, |shard, parent| {
            shard.prefix_depths(parent, block_hashes)
        });
        if parent_hash.is_some() || depths.values().any(|&d| d == block_hashes.len()) {
            return depths;
        }
        for (skip, shard) in self.chain_roots(block_hashes) {
            let found = self.shards[shard]
                .read()
                .prefix_depths(None, &block_hashes[skip..]);
            for (worker, depth) in found {
                let depth = depth + skip;
                depths
                    .entry(worker)
                    .and_modify(|deepest| *deepest = (*deepest).max(depth))
                    .or_insert(depth);
            }
        }
        depths
    }

    /// Each query block after the first that starts a chain, with the shard
    /// holding that chain. A chain is rooted in the shard of its first hash,
    /// so each block costs one shard read lock and one map probe; skipped only
    /// when the root-anchored match already covers the whole query.
    fn chain_roots<'a>(
        &'a self,
        block_hashes: &'a [i64],
    ) -> impl Iterator<Item = (usize, usize)> + 'a {
        (1..block_hashes.len()).filter_map(move |skip| {
            let shard = shard_of(block_hashes[skip]);
            self.shards[shard]
                .read()
                .is_chain_root(block_hashes[skip])
                .then_some((skip, shard))
        })
    }

    /// Number of non-root nodes across all shards, summed under a per-shard
    /// read lock — a point-in-time sum, not one consistent instant. The
    /// input a [`HashTree::evict_lru`] cap check takes, and what a size
    /// gauge would read.
    pub fn node_count(&self) -> usize {
        self.shards.iter().map(|s| s.read().node_count()).sum()
    }

    /// Distinct block-hash keys in the reverse index, summed across shards
    /// (one hash can appear in several — one chain's root, another's
    /// interior). Exposed for invariant tests: nonzero here with
    /// `node_count() == 0` means a prune path leaked `by_hash`.
    pub fn reverse_index_size(&self) -> usize {
        self.shards.iter().map(|s| s.read().by_hash.len()).sum()
    }

    /// Times the occupancy bookkeeping contradicted itself, by
    /// [`ACCOUNTING_REASONS`], summed across shards. Always zero on a correct
    /// tree; rendered so a release build, where the debug assertion is
    /// compiled out, still says so out loud.
    pub fn accounting_errors(&self) -> [u64; ACCOUNTING_REASONS.len()] {
        let mut total = [0u64; ACCOUNTING_REASONS.len()];
        for shard in &self.shards {
            for (acc, c) in total.iter_mut().zip(shard.read().accounting_errors) {
                *acc += c;
            }
        }
        total
    }

    /// Nodes each carrier holds on each tier, summed across shards and sorted
    /// by carrier. Rendered as `sgl_router_kv_tree_blocks`; against the
    /// engine's own per-tier occupancy for the same pod it is the tree's
    /// coverage of that tier — the number that says whether a tier the engine
    /// holds is visible to routing at all (module docs, "Storage tiers").
    ///
    /// Read off the per-shard accounting rather than walked, so a scrape costs
    /// one read lock per shard plus a merge over carriers. Like
    /// [`Self::node_count`], a point-in-time aggregate rather than one
    /// consistent instant. A carrier holding nothing has no row.
    pub fn tier_occupancy(&self) -> Vec<(KvWorkerId, TierCounts)> {
        let mut total: HashMap<KvWorkerId, TierCounts> = HashMap::new();
        for shard in &self.shards {
            let st = shard.read();
            for (&worker_idx, counts) in &st.occupancy {
                let acc = total
                    .entry(st.workers.resolve(worker_idx).clone())
                    .or_default();
                for (a, c) in acc.iter_mut().zip(counts) {
                    *a += c;
                }
            }
        }
        let mut rows: Vec<(KvWorkerId, TierCounts)> = total.into_iter().collect();
        rows.sort_by(|a, b| (&a.0.url, a.0.dp_rank).cmp(&(&b.0.url, b.0.dp_rank)));
        rows
    }

    /// Evict least-recently-used nodes until `node_count() <= max_size`
    /// across the whole tree: first the already-empty leaves in every
    /// shard, then the globally-oldest leaf one at a time. Returns the
    /// total nodes pruned, cascade ancestors included.
    ///
    /// The LRU is global, not a per-shard quota, which would evict hot
    /// entries in a busy shard while idle shards sat under theirs.
    /// Selection takes the per-shard locks one at a time, so
    /// [`Self::writer`] is held throughout — otherwise a concurrent
    /// inserter makes the cap a target rather than a postcondition.
    ///
    /// Nothing outside the tests calls this yet, so the cap is available
    /// rather than enforced: today the tree is bounded only by the fleet's
    /// own `BlockRemoved` turnover. Whoever wires it up runs it off the hot
    /// path — it holds [`Self::writer`] for the whole sweep.
    pub fn evict_lru(&self, max_size: usize) -> usize {
        let _writer = self.writer.lock();
        let mut remaining = self.node_count();
        if remaining <= max_size {
            return 0;
        }
        let mut pruned = 0usize;

        // Phase 1: free empty leaves everywhere. `remaining` tracks the
        // global count so the between-shard cap check costs no extra scan.
        for shard in &self.shards {
            let dropped = shard.write().drop_empty_leaves();
            pruned += dropped;
            remaining -= dropped;
            if remaining <= max_size {
                return pruned;
            }
        }

        // Phase 2: evict the globally-oldest leaf one at a time. Bound the
        // loop by the total node count so a degenerate tree can't spin.
        let mut iters = 0usize;
        let max_iters = remaining.saturating_add(1);
        while remaining > max_size && iters < max_iters {
            iters += 1;
            // Oldest leaf globally; (ts, node id, shard) makes it
            // deterministic under ties.
            let mut target: Option<(u64, NodeId, usize)> = None;
            for (idx, shard) in self.shards.iter().enumerate() {
                if let Some((ts, id)) = shard.read().lru_leaf() {
                    let cand = (ts, id, idx);
                    match target {
                        None => target = Some(cand),
                        Some(cur) if cand < cur => target = Some(cand),
                        _ => {}
                    }
                }
            }
            let Some((_, victim, idx)) = target else {
                break; // no leaves anywhere
            };
            let dropped = self.shards[idx].write().evict_leaf(victim);
            if dropped == 0 {
                // The chosen leaf is no longer a leaf. Re-scan on the next
                // iteration rather than spin on a stale pick.
                continue;
            }
            pruned += dropped;
            remaining -= dropped;
        }
        pruned
    }
}

// Whitebox test helpers: the in-module tests assert on internal structure
// (reverse-index membership, `parent_block_hash` chaining), which now sits
// behind a per-shard layout.

#[cfg(test)]
impl HashTree {
    /// Whether every carrier on every node in every shard holds at least
    /// one tier. `remove` and `prune_cascade` rely on "no bits ⇒ no entry";
    /// a violation means a node can never be pruned and a worker never
    /// dropped.
    fn debug_no_empty_carrier(&self) -> bool {
        self.shards.iter().all(|s| {
            let st = s.read();
            st.nodes.values().all(|n| {
                let mut ok = true;
                n.workers.for_each(|_, t| {
                    if t.is_empty() {
                        ok = false;
                    }
                });
                ok
            })
        })
    }

    /// Whether every chain root lives in `shard_of` its own block hash —
    /// the invariant `match_prefix(None, …)` rests on, since it looks only
    /// in `shard_of(block_hashes[0])`.
    fn debug_roots_in_own_shard(&self) -> bool {
        self.shards.iter().enumerate().all(|(idx, s)| {
            s.read().nodes[&ROOT_ID]
                .children
                .keys_vec()
                .into_iter()
                .all(|h| shard_of(h) == idx)
        })
    }

    /// Whether any shard's reverse index carries `hash`.
    fn debug_has_hash(&self, hash: i64) -> bool {
        self.shards
            .iter()
            .any(|s| s.read().by_hash.contains_key(&hash))
    }

    /// Distinct nodes carrying `hash`, summed across shards.
    fn debug_hash_node_count(&self, hash: i64) -> usize {
        self.shards
            .iter()
            .map(|s| {
                s.read()
                    .by_hash
                    .get(&hash)
                    .map(|set| set.len())
                    .unwrap_or(0)
            })
            .sum()
    }

    /// `parent_block_hash` of the node carrying `hash`. Panics unless
    /// exactly one node carries it; callers build unambiguous chains.
    fn debug_parent_block_hash(&self, hash: i64) -> Option<i64> {
        let mut found: Option<Option<i64>> = None;
        for shard in &self.shards {
            let st = shard.read();
            if let Some(set) = st.by_hash.get(&hash) {
                let id = set
                    .only()
                    .expect("debug_parent_block_hash: hash not unique");
                assert!(
                    found.is_none(),
                    "debug_parent_block_hash: hash present in multiple shards",
                );
                found = Some(st.nodes[&id].parent_block_hash);
            }
        }
        found.expect("debug_parent_block_hash: hash not present")
    }

    /// Recompute [`Self::tier_occupancy`] by walking every node in every
    /// shard — the oracle the incrementally maintained counters are checked
    /// against.
    ///
    /// Its ceiling: it shares `tally_tiers` and [`Tiers::SLOTS`] with the code
    /// it checks, so it proves only that incremental booking agrees with a
    /// full walk. It is blind by construction to WHICH tier is right — a
    /// SLOTS/bit mismatch would mis-tally identically on both sides. The
    /// example-based tier tests and the compile-time coupling asserts own
    /// that half.
    fn debug_recount_occupancy(&self) -> Vec<(KvWorkerId, TierCounts)> {
        let mut total: HashMap<KvWorkerId, TierCounts> = HashMap::new();
        for shard in &self.shards {
            let st = shard.read();
            for (&id, node) in &st.nodes {
                if id == ROOT_ID {
                    continue;
                }
                node.workers.for_each(|worker_idx, held| {
                    let acc = total
                        .entry(st.workers.resolve(worker_idx).clone())
                        .or_default();
                    tally_tiers(acc, held);
                });
            }
        }
        let mut rows: Vec<(KvWorkerId, TierCounts)> = total.into_iter().collect();
        rows.sort_by(|a, b| (&a.0.url, a.0.dp_rank).cmp(&(&b.0.url, b.0.dp_rank)));
        rows
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod test_support {
    use super::*;

    pub(super) fn worker(url: &str, dp_rank: u32) -> KvWorkerId {
        KvWorkerId {
            url: url.to_string(),
            dp_rank,
        }
    }

    pub(super) fn workers(ids: &[&KvWorkerId]) -> HashSet<KvWorkerId> {
        ids.iter().map(|w| (*w).clone()).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::test_support::{worker, workers};
    use super::*;

    /// A router that subscribes after the engine cached the shared preamble
    /// (block 10 here) never sees that block: every later store names it as the
    /// parent, `resolve_parent` cannot find it, and the chain is rooted at its
    /// own first hash, so without re-anchoring every request matched 0.
    #[test]
    fn match_reanchors_past_never_announced_preamble() {
        let tree = HashTree::new();
        let a = worker("http://a", 0);
        let b = worker("http://b", 0);
        // Engine `a` stored [10, 11, 12, 13] before the router subscribed; the
        // router only sees later continuations under the unknown parent 10.
        tree.insert(&a, Some(10), &[11, 12, 13]);
        tree.insert(&b, Some(10), &[21, 22]);

        let m = tree.match_prefix(None, &[10, 11, 12, 13, 14]);
        assert_eq!(m.matched_blocks, 4, "the unseen preamble block counts");
        assert_eq!(m.workers(), workers(&[&a]));
        let m = tree.match_prefix(None, &[10, 21, 22, 23]);
        assert_eq!(m.matched_blocks, 3);
        assert_eq!(m.workers(), workers(&[&b]));

        // Per-worker depths re-anchor the same way.
        let depths = tree.prefix_depths(None, &[10, 11, 12, 13, 14]);
        assert_eq!(depths.get(&a), Some(&4));
        assert_eq!(depths.get(&b), None);

        // A request sharing only the preamble has nothing to re-anchor on.
        assert_eq!(tree.match_prefix(None, &[10, 99, 98]).matched_blocks, 0);
        assert!(tree.prefix_depths(None, &[10, 99, 98]).is_empty());
    }

    /// Re-anchoring never overrides a root-anchored match, and reaches past a
    /// long unseen shared prefix: an 80-block system prompt the engine cached
    /// before the router subscribed (a coding agent's, on MiniMax-M3.1).
    /// A short orphan chain early in the query does not hide a longer one that
    /// starts later: `a` holds only block 11, `b` (subscribed later) holds 13..17.
    #[test]
    fn reanchor_keeps_the_deepest_orphan_chain() {
        let tree = HashTree::new();
        let a = worker("http://a", 0);
        let b = worker("http://b", 0);
        tree.insert(&a, Some(10), &[11]);
        tree.insert(&b, Some(12), &[13, 14, 15, 16, 17]);

        let query = [10, 11, 12, 13, 14, 15, 16, 17, 18];
        let m = tree.match_prefix(None, &query);
        assert_eq!(m.matched_blocks, 8);
        assert_eq!(m.workers(), workers(&[&b]));
        let depths = tree.prefix_depths(None, &query);
        assert_eq!(depths.get(&a), Some(&2));
        assert_eq!(depths.get(&b), Some(&8));
    }

    #[test]
    fn reanchor_is_only_a_fallback_and_reaches_deep() {
        let tree = HashTree::new();
        let a = worker("http://a", 0);
        let b = worker("http://b", 0);
        tree.insert(&a, None, &[1, 2]);
        // An orphan (unknown parent 77) rooted at 2.
        tree.insert(&b, Some(77), &[2, 3, 4]);
        assert_eq!(tree.match_prefix(None, &[1, 2]).workers(), workers(&[&a]));

        // Blocks 100..180 are the unseen system prompt; the session's own
        // blocks 180.. were announced under the unknown parent 179.
        let system: Vec<i64> = (100..180).collect();
        tree.insert(&b, Some(179), &[180, 181, 182]);
        let query: Vec<i64> = system.iter().copied().chain([180, 181, 182, 183]).collect();
        let m = tree.match_prefix(None, &query);
        assert_eq!(m.matched_blocks, 83);
        assert_eq!(m.workers(), workers(&[&b]));
        assert_eq!(tree.prefix_depths(None, &query).get(&b), Some(&83));
        // A query sharing only the unseen system prompt still misses.
        let fresh: Vec<i64> = system.iter().copied().chain([500, 501]).collect();
        assert_eq!(tree.match_prefix(None, &fresh).matched_blocks, 0);
    }

    /// Once one worker re-announces the shared preamble from the root (a
    /// restarted engine), another worker's longer orphan chain past it must
    /// still win: the root match being non-zero cannot skip the re-anchor.
    #[test]
    fn reanchor_runs_past_a_shorter_root_match() {
        let tree = HashTree::new();
        let a = worker("http://a", 0);
        let b = worker("http://b", 0);
        let session: Vec<i64> = (1000..1050).collect();
        tree.insert(&b, Some(7), &session);
        tree.insert(&a, None, &[7, 9999]);

        let query: Vec<i64> = std::iter::once(7).chain(session.iter().copied()).collect();
        let m = tree.match_prefix(None, &query);
        assert_eq!(m.matched_blocks, 51);
        assert_eq!(m.workers(), workers(&[&b]));
        let depths = tree.prefix_depths(None, &query);
        assert_eq!(depths.get(&a), Some(&1));
        assert_eq!(depths.get(&b), Some(&51));
    }

    /// A chain stored under a parent that only another worker is known to
    /// hold still counts for its own worker at full depth, and keeps counting
    /// after that other worker drops the parent.
    #[test]
    fn depth_counts_a_chain_hung_under_another_workers_block() {
        let tree = HashTree::new();
        let a = worker("http://a", 0);
        let b = worker("http://b", 0);
        tree.insert(&a, None, &[10]);
        tree.insert(&b, Some(10), &[11, 12, 13]);

        let query = [10, 11, 12, 13, 14];
        let depths = tree.prefix_depths(None, &query);
        assert_eq!(depths.get(&a), Some(&1));
        assert_eq!(depths.get(&b), Some(&4));

        tree.clear_worker(&a);
        let depths = tree.prefix_depths(None, &query);
        assert_eq!(depths.get(&a), None);
        assert_eq!(depths.get(&b), Some(&4));
    }

    /// One descent answers for every worker at its *own* depth, where
    /// `match_prefix` names only whoever sits at the deepest matched node.
    /// Also pins that a `remove`d interior block stops the count at the hole.
    #[test]
    fn prefix_depths_answers_every_worker_at_its_own_depth() {
        let chain = [1i64, 2, 3, 4];
        let (deep, shallow, holed) = (
            worker("http://a", 0),
            worker("http://b", 0),
            worker("http://c", 0),
        );
        let tree = HashTree::new();
        tree.insert(&deep, None, &chain);
        tree.insert(&shallow, None, &chain[..2]);
        tree.insert(&holed, None, &chain);
        tree.remove(&holed, &chain[1..2]);

        let depths = tree.prefix_depths(None, &chain);
        assert_eq!(depths.get(&deep), Some(&4), "holds the whole chain");
        assert_eq!(depths.get(&shallow), Some(&2), "holds two of four");
        assert_eq!(depths.get(&holed), Some(&1), "stops at the cleared block");
        assert_eq!(depths.get(&worker("http://d", 0)), None, "holds nothing");

        // Contiguity matters: `remove` left `holed` listed at the deepest node,
        // so `match_prefix` credits it with the full chain scored here at 1.
        let m = tree.match_prefix(None, &chain);
        assert_eq!(m.matched_blocks, 4);
        assert_eq!(m.workers(), workers(&[&deep, &holed]));
    }

    #[test]
    fn empty_match_returns_zero_no_workers() {
        let tree = HashTree::new();
        let m = tree.match_prefix(None, &[]);
        assert_eq!(m.matched_blocks, 0);
        assert!(m.workers().is_empty());

        let m2 = tree.match_prefix(None, &[1, 2, 3]);
        assert_eq!(m2.matched_blocks, 0);
        assert!(m2.workers().is_empty());
    }

    /// The write-back sequence the engine publishes for a backed-up block:
    /// device store, host store once the D2H copy lands, then a DEVICE-tagged
    /// removal when the device copy is evicted. The worker still holds the
    /// block on host, so it must stay an owner — just no longer a device one.
    /// Only the host-tagged removal ends ownership.
    #[test]
    fn device_eviction_after_host_backup_keeps_the_worker_as_host_owner() {
        let tree = HashTree::new();
        let a = worker("http://a", 0);
        tree.insert_tiered(&a, None, &[1, 2, 3], Tiers::for_store(Some("GPU")));
        tree.insert_tiered(&a, None, &[1, 2, 3], Tiers::for_store(Some("CPU_PINNED")));

        let m = tree.match_prefix(None, &[1, 2, 3]);
        assert_eq!(m.matched_blocks, 3);
        assert_eq!(m.workers(), workers(&[&a]));
        assert_eq!(m.device_workers(), workers(&[&a]), "held on device too");

        tree.remove_tiered(&a, &[3], Tiers::for_remove(Some("GPU")));
        let m = tree.match_prefix(None, &[1, 2, 3]);
        assert_eq!(m.matched_blocks, 3, "host copy keeps the chain matchable");
        assert_eq!(
            m.workers(),
            workers(&[&a]),
            "host-only holder is still an owner"
        );
        assert!(
            m.device_workers().is_empty(),
            "but no longer a device owner"
        );

        tree.remove_tiered(&a, &[3], Tiers::for_remove(Some("CPU_PINNED")));
        let m = tree.match_prefix(None, &[1, 2, 3]);
        assert_eq!(m.matched_blocks, 2, "last tier gone: node pruned");
    }

    /// The routing path reads `prefix_depths`, not `match_prefix`, so the
    /// tier fix has to show up there: a chain whose device copy was evicted
    /// after a host backup still scores at its full depth. The untagged
    /// removal is the control — it clears every tier and the depth collapses,
    /// which is what the tier-blind tree did for the tagged case too.
    #[test]
    fn prefix_depths_survive_a_device_eviction_with_a_host_backup() {
        let tree = HashTree::new();
        let a = worker("http://a", 0);
        tree.insert_tiered(&a, None, &[1, 2, 3], Tiers::for_store(Some("GPU")));
        tree.insert_tiered(&a, None, &[1, 2, 3], Tiers::for_store(Some("CPU_PINNED")));

        // Block 1 included on purpose. `prefix_depths` SEEDS its live set from
        // level 1 and narrows from there, so evicting only from block 2 onward
        // would leave that seed exercised against device-held state alone — and
        // a seed narrowed to device owners would send every host-only worker to
        // depth 0, restoring this bug with the suite still green.
        tree.remove_tiered(&a, &[1, 2, 3], Tiers::for_remove(Some("GPU")));
        assert_eq!(
            tree.prefix_depths(None, &[1, 2, 3]).get(&a).copied(),
            Some(3),
            "host backup keeps every level attributed to the worker",
        );

        tree.remove_tiered(&a, &[1, 2, 3], Tiers::for_remove(None));
        assert_eq!(
            tree.prefix_depths(None, &[1, 2, 3]).get(&a).copied(),
            None,
            "an untagged removal still clears every tier, host backup included",
        );
    }

    /// Untagged events keep the pre-tiering contract: a bare `BlockStored` is
    /// a device store, a bare `BlockRemoved` clears every tier at once. A
    /// publisher that never tags must see exactly the behaviour it always had.
    #[test]
    fn untagged_events_keep_the_legacy_meaning() {
        let tree = HashTree::new();
        let a = worker("http://a", 0);
        tree.insert(&a, None, &[1, 2]);
        let m = tree.match_prefix(None, &[1, 2]);
        assert_eq!(
            m.device_workers(),
            workers(&[&a]),
            "untagged store is device"
        );

        // Add a host copy, then an UNTAGGED removal: must clear both.
        tree.insert_tiered(&a, None, &[1, 2], Tiers::HOST);
        tree.remove(&a, &[2]);
        assert_eq!(tree.match_prefix(None, &[1, 2]).matched_blocks, 1);
    }

    /// An unknown medium is asymmetric on purpose: the store is dropped (no
    /// tier at all), while a removal tagged with it clears every tier. Filing
    /// the store under a guess would make the worker a routing candidate on a
    /// tier this build cannot price; narrowing the removal to a bit that was
    /// never set would leave a stale owner forever.
    #[test]
    fn unknown_medium_drops_the_store_and_removes_everything() {
        assert_eq!(Tiers::for_store(Some("NVLINK_PEER")), Tiers::default());
        assert_eq!(Tiers::for_remove(Some("NVLINK_PEER")), Tiers::ALL);
        assert_eq!(Tiers::for_store(None), Tiers::DEVICE);
        assert_eq!(Tiers::for_remove(None), Tiers::ALL);
        assert_eq!(Tiers::for_store(Some("CPU_PINNED")), Tiers::HOST);
        assert_eq!(Tiers::for_store(Some("DISK")), Tiers::DISK);
        assert_eq!(Tiers::for_store(Some("EXTERNAL")), Tiers::EXTERNAL);
        // A known tag clears its own tier and nothing else.
        assert_eq!(Tiers::for_remove(Some("DISK")), Tiers::DISK);
        assert_eq!(Tiers::for_remove(Some("EXTERNAL")), Tiers::EXTERNAL);

        let tree = HashTree::new();
        let a = worker("http://a", 0);
        let b = worker("http://b", 0);
        tree.insert_tiered(&a, None, &[1], Tiers::DEVICE);
        tree.insert_tiered(&a, None, &[1], Tiers::HOST);
        tree.insert_tiered(&b, None, &[1], Tiers::for_store(Some("NVLINK_PEER")));
        let m = tree.match_prefix(None, &[1]);
        assert_eq!(
            m.workers(),
            workers(&[&a]),
            "a store on an unrankable tier must not make the worker an owner"
        );
        tree.remove_tiered(&a, &[1], Tiers::for_remove(Some("NVLINK_PEER")));
        assert_eq!(
            tree.match_prefix(None, &[1]).matched_blocks,
            0,
            "an unknown-medium removal clears every tier the worker held",
        );
    }

    /// Tiers are per (node, worker): a device removal by one worker must not
    /// touch another worker's hold on the same node, and a node whose
    /// carriers differ by tier reports the device subset exactly.
    #[test]
    fn tiers_are_tracked_per_worker() {
        let tree = HashTree::new();
        let a = worker("http://a", 0);
        let b = worker("http://b", 0);
        tree.insert_tiered(&a, None, &[1, 2], Tiers::DEVICE);
        tree.insert_tiered(&b, None, &[1, 2], Tiers::HOST);

        let m = tree.match_prefix(None, &[1, 2]);
        assert_eq!(m.workers(), workers(&[&a, &b]));
        assert_eq!(m.device_workers(), workers(&[&a]));

        tree.remove_tiered(&a, &[2], Tiers::DEVICE);
        let m = tree.match_prefix(None, &[1, 2]);
        assert_eq!(m.workers(), workers(&[&b]), "a dropped, b untouched");
        assert!(m.device_workers().is_empty());
    }

    /// A store on no tier must not create a carrier: `remove` relies on
    /// "no bits ⇒ no entry" to know when a node is prunable.
    #[test]
    fn empty_tier_insert_is_noop() {
        let tree = HashTree::new();
        let a = worker("http://a", 0);
        tree.insert_tiered(&a, None, &[1], Tiers::default());
        assert_eq!(tree.node_count(), 0);
    }

    /// The per-tier occupancy is maintained incrementally at every mutation
    /// site, so it is checked against a full recount after a sequence that
    /// exercises all of them: tiered stores, partial and full removals,
    /// `clear_worker`, and LRU eviction.
    #[test]
    fn tier_occupancy_matches_a_full_recount_after_mixed_mutations() {
        let tree = HashTree::new();
        let a = worker("http://a", 0);
        let b = worker("http://b", 1);
        let c = worker("http://c", 0);

        tree.insert_tiered(&a, None, &[1, 2, 3, 4], Tiers::DEVICE);
        tree.insert_tiered(&a, None, &[1, 2], Tiers::HOST);
        tree.insert_tiered(&b, None, &[1, 2, 3], Tiers::HOST);
        tree.insert_tiered(&b, None, &[1, 2, 5, 6], Tiers::DEVICE);
        tree.insert_tiered(&c, None, &[7], Tiers::for_store(Some("EXTERNAL")));
        tree.insert_tiered(&c, None, &[8], Tiers::for_store(Some("NVLINK_PEER")));
        for r in 0..40i64 {
            tree.insert(&c, None, &[r * 4096 + 11, r * 4096 + 12]);
        }
        assert_eq!(tree.tier_occupancy(), tree.debug_recount_occupancy());

        // Spot-check the shape: a holds 4 device nodes and 2 host nodes.
        let rows = tree.tier_occupancy();
        let (_, a_counts) = rows.iter().find(|(w, _)| *w == a).unwrap();
        assert_eq!(a_counts[0], 4, "device");
        assert_eq!(a_counts[1], 2, "host");
        assert_eq!(a_counts[2], 0, "disk");
        let (_, c_counts) = rows.iter().find(|(w, _)| *w == c).unwrap();
        assert_eq!(c_counts[3], 1, "external");
        assert_eq!(
            tree.match_prefix(None, &[8]).matched_blocks,
            0,
            "a store on an unrankable medium is booked nowhere because it is              never applied",
        );

        // Partial removal (device only) on a node held on both tiers, then a
        // removal that clears the last tier and prunes.
        tree.remove_tiered(&a, &[2], Tiers::DEVICE);
        tree.remove_tiered(&a, &[4], Tiers::ALL);
        assert_eq!(tree.tier_occupancy(), tree.debug_recount_occupancy());

        // Whole-worker clear, then LRU eviction down to a small cap.
        tree.clear_worker(&b);
        assert_eq!(tree.tier_occupancy(), tree.debug_recount_occupancy());
        assert!(tree.evict_lru(10) > 0);
        assert_eq!(tree.tier_occupancy(), tree.debug_recount_occupancy());
        assert!(
            tree.tier_occupancy().iter().all(|(w, _)| *w != b),
            "a cleared worker must leave no occupancy row",
        );
    }

    /// `DISK` (L3) and `EXTERNAL` (L4) are distinct tiers in the engine's own
    /// `StorageMedium`, so they must not share a bit: on a fleet running both,
    /// folding them would make an L3 eviction erase the router's knowledge of
    /// the L4 copy.
    #[test]
    fn disk_and_external_are_independent_tiers() {
        let tree = HashTree::new();
        let a = worker("http://a", 0);
        tree.insert_tiered(&a, None, &[1], Tiers::for_store(Some("EXTERNAL")));
        tree.insert_tiered(&a, None, &[1], Tiers::for_store(Some("DISK")));

        tree.remove_tiered(&a, &[1], Tiers::for_remove(Some("DISK")));
        assert_eq!(
            tree.match_prefix(None, &[1]).workers(),
            workers(&[&a]),
            "an L3 eviction must not take the L4 copy with it",
        );

        tree.remove_tiered(&a, &[1], Tiers::for_remove(Some("EXTERNAL")));
        assert_eq!(tree.match_prefix(None, &[1]).matched_blocks, 0);
    }

    /// Three invariants every mutation site has to preserve — the shape that
    /// rots under a later refactor — asserted after EVERY step of a
    /// deterministic random walk over every operation and every medium:
    ///
    /// * `tier_occupancy()` equals a full node-walk recount, now summed over
    ///   shards rather than read off one map.
    /// * No carrier entry with empty tiers exists, which `remove` and
    ///   `prune_cascade` rely on to know when a node is prunable.
    /// * Every chain root sits in `shard_of` its own hash — the only reason
    ///   `match_prefix(None, ..)` can find it by looking in one shard.
    #[test]
    fn tree_invariants_hold_under_a_random_walk() {
        // xorshift64*, so the walk is reproducible without a dev-dependency.
        struct Rng(u64);
        impl Rng {
            fn next(&mut self) -> u64 {
                self.0 ^= self.0 >> 12;
                self.0 ^= self.0 << 25;
                self.0 ^= self.0 >> 27;
                self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
            }
            fn below(&mut self, n: u64) -> u64 {
                self.next() % n
            }
        }

        const MEDIA: [Option<&str>; 6] = [
            Some("GPU"),
            Some("CPU_PINNED"),
            Some("DISK"),
            Some("EXTERNAL"),
            Some("NVLINK_PEER"),
            None,
        ];

        for seed in 1..=16u64 {
            let tree = HashTree::new();
            let ws: Vec<KvWorkerId> = (0..4)
                .map(|i| worker(&format!("http://w{i}"), i % 2))
                .collect();
            let mut rng = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);

            for step in 0..400 {
                let w = &ws[rng.below(ws.len() as u64) as usize];
                let medium = MEDIA[rng.below(MEDIA.len() as u64) as usize];
                // A small hash space so chains collide and share nodes.
                let hashes: Vec<i64> = (0..1 + rng.below(4))
                    .map(|_| rng.below(12) as i64)
                    .collect();
                // Sometimes anchor to a hash that may or may not be in the
                // tree, to exercise `resolve_parent`'s fallbacks.
                let parent = (rng.below(4) == 0).then(|| rng.below(12) as i64);

                match rng.below(16) {
                    0 => tree.clear_worker(w),
                    1 => {
                        tree.evict_lru(rng.below(20) as usize);
                    }
                    2..=6 => tree.remove_tiered(w, &hashes, Tiers::for_remove(medium)),
                    _ => tree.insert_tiered(w, parent, &hashes, Tiers::for_store(medium)),
                }

                assert_eq!(
                    tree.tier_occupancy(),
                    tree.debug_recount_occupancy(),
                    "seed {seed} step {step}: incremental occupancy diverged from a full recount",
                );
                assert!(
                    tree.debug_no_empty_carrier(),
                    "seed {seed} step {step}: a carrier is present holding no tier",
                );
                assert!(
                    tree.debug_roots_in_own_shard(),
                    "seed {seed} step {step}: a chain root is in the wrong shard, \
                     so match_prefix(None, ..) can never reach it again",
                );
            }
        }
    }

    /// `AllBlocksCleared` is the pod-restart / scale-down path
    /// (`remove_worker` clears every rank), so it must drop a carrier
    /// regardless of which tiers it held — a hold on any lower tier is still
    /// a hold. Asserted at the tree, not only through the rendered metric, so
    /// a metrics refactor cannot take the coverage with it.
    #[test]
    fn clear_worker_drops_carriers_on_every_tier() {
        let tree = HashTree::new();
        let a = worker("http://a", 0);
        let b = worker("http://b", 0);
        tree.insert_tiered(&a, None, &[1, 2], Tiers::HOST);
        tree.insert_tiered(&a, None, &[3], Tiers::for_store(Some("EXTERNAL")));
        tree.insert_tiered(&b, None, &[1, 2], Tiers::DEVICE);

        tree.clear_worker(&a);
        assert_eq!(
            tree.match_prefix(None, &[1, 2]).workers(),
            workers(&[&b]),
            "a host-only carrier must be cleared like any other",
        );
        assert_eq!(tree.match_prefix(None, &[3]).matched_blocks, 0);
        assert!(
            tree.tier_occupancy().iter().all(|(w, _)| *w != a),
            "a cleared worker must leave no occupancy row on any tier",
        );
        assert_eq!(tree.tier_occupancy(), tree.debug_recount_occupancy());
    }

    /// `resolve_parent` disambiguates a shared hash by preferring a candidate
    /// the worker already holds — on ANY tier. Narrowing that to device owners
    /// would re-anchor a continuation at the root once the worker's device
    /// copy was evicted, fragmenting the very prefix the host tier still
    /// serves. The shape is a shared system prompt whose block hash also
    /// appears in another chain.
    #[test]
    fn ambiguous_parent_resolves_through_a_host_only_hold() {
        let tree = HashTree::new();
        let a = worker("http://a", 0);
        let b = worker("http://b", 0);
        tree.insert_tiered(&a, None, &[5, 7], Tiers::DEVICE);
        tree.insert_tiered(&a, None, &[5, 7], Tiers::HOST);
        tree.remove_tiered(&a, &[5, 7], Tiers::for_remove(Some("GPU")));
        // A second chain carrying hash 7, so `parent_hash = 7` is ambiguous.
        tree.insert_tiered(&b, None, &[6, 7], Tiers::DEVICE);

        tree.insert_tiered(&a, Some(7), &[8], Tiers::DEVICE);
        assert_eq!(
            tree.prefix_depths(None, &[5, 7, 8]).get(&a).copied(),
            Some(3),
            "the continuation must attach under the host-only hold, not at root",
        );
    }

    #[test]
    fn single_insert_and_match() {
        let tree = HashTree::new();
        let a = worker("http://a", 0);
        tree.insert(&a, None, &[1, 2, 3]);

        let m = tree.match_prefix(None, &[1, 2, 3]);
        assert_eq!(m.matched_blocks, 3);
        assert_eq!(m.workers(), workers(&[&a]));

        let m = tree.match_prefix(None, &[1, 2]);
        assert_eq!(m.matched_blocks, 2);
        assert_eq!(m.workers(), workers(&[&a]));

        // Diverges at depth 3 (input asks for 4, tree has 3).
        let m = tree.match_prefix(None, &[1, 2, 4]);
        assert_eq!(m.matched_blocks, 2);
        assert_eq!(m.workers(), workers(&[&a]));

        // No match at root.
        let m = tree.match_prefix(None, &[9, 9]);
        assert_eq!(m.matched_blocks, 0);
        assert!(m.workers().is_empty());
    }

    #[test]
    fn two_workers_overlapping_prefix() {
        let tree = HashTree::new();
        let a = worker("http://a", 0);
        let b = worker("http://b", 0);
        tree.insert(&a, None, &[1, 2, 3]);
        tree.insert(&b, None, &[1, 2, 4]);

        // Common prefix node carries both.
        let m = tree.match_prefix(None, &[1, 2]);
        assert_eq!(m.matched_blocks, 2);
        assert_eq!(m.workers(), workers(&[&a, &b]));

        // Divergent leaf carries only the matching worker.
        let m = tree.match_prefix(None, &[1, 2, 3]);
        assert_eq!(m.matched_blocks, 3);
        assert_eq!(m.workers(), workers(&[&a]));

        let m = tree.match_prefix(None, &[1, 2, 4]);
        assert_eq!(m.matched_blocks, 3);
        assert_eq!(m.workers(), workers(&[&b]));
    }

    #[test]
    fn continuation_insert_chains_via_parent_hash() {
        let tree = HashTree::new();
        let a = worker("http://a", 0);
        tree.insert(&a, None, &[1, 2]);
        tree.insert(&a, Some(2), &[3]);

        let m = tree.match_prefix(None, &[1, 2, 3]);
        assert_eq!(m.matched_blocks, 3);
        assert_eq!(m.workers(), workers(&[&a]));
    }

    #[test]
    fn remove_specific_blocks_drops_worker_at_those_nodes() {
        let tree = HashTree::new();
        let a = worker("http://a", 0);
        tree.insert(&a, None, &[1, 2, 3]);
        // Sanity.
        assert_eq!(tree.node_count(), 3);

        // Remove A from the node carrying hash=2. Per spec: that node loses
        // A; descendants are NOT recursively touched, but `match_prefix`
        // returns the deepest matched *node*'s worker set. Node 2 still
        // exists (it has child 3), but its worker set is now empty.
        tree.remove(&a, &[2]);

        // Node 2 still in tree (has child 3).
        // Match length 2 lands on node 2 (workers empty), so workers={}.
        let m = tree.match_prefix(None, &[1, 2]);
        assert_eq!(m.matched_blocks, 2);
        assert!(m.workers().is_empty());

        // Match length 3 lands on node 3 (workers still has A).
        let m = tree.match_prefix(None, &[1, 2, 3]);
        assert_eq!(m.matched_blocks, 3);
        assert_eq!(m.workers(), workers(&[&a]));

        // Reverse-index sanity for hash 2: still present (node holds it).
        assert!(tree.debug_has_hash(2));
    }

    #[test]
    fn clear_worker_drops_exclusive_branches_keeps_shared_nodes() {
        let tree = HashTree::new();
        let a = worker("http://a", 0);
        let b = worker("http://b", 0);
        tree.insert(&a, None, &[1, 2, 3]);
        tree.insert(&b, None, &[1, 2, 4]);
        let n_before = tree.node_count();
        assert_eq!(n_before, 4); // 1, 2, 3, 4

        tree.clear_worker(&a);

        // [1,2,3] no longer has A; node 3 prunes (only A held it).
        let m = tree.match_prefix(None, &[1, 2, 3]);
        // Node 3 was pruned, so only 2 levels match.
        assert_eq!(m.matched_blocks, 2);
        assert_eq!(m.workers(), workers(&[&b]));

        // [1,2] now has only B (A was the only other holder of node 2;
        // wait — actually A held 1 and 2 too. But B also holds 1 and 2.)
        let m = tree.match_prefix(None, &[1, 2]);
        assert_eq!(m.matched_blocks, 2);
        assert_eq!(m.workers(), workers(&[&b]));

        // Node count: root + 1 + 2 + 4 (no 3) = 3 non-root nodes.
        assert_eq!(tree.node_count(), 3);
    }

    #[test]
    fn pruning_cascades_when_only_worker_clears() {
        let tree = HashTree::new();
        let a = worker("http://a", 0);
        tree.insert(&a, None, &[1, 2, 3]);
        assert_eq!(tree.node_count(), 3);

        tree.clear_worker(&a);
        // Whole chain prunes; only the root sentinel remains.
        // node_count() returns *non-root* count, so it should be 0.
        assert_eq!(tree.node_count(), 0);
        // Reverse index for these hashes should be empty.
        assert!(!tree.debug_has_hash(1));
        assert!(!tree.debug_has_hash(2));
        assert!(!tree.debug_has_hash(3));
    }

    #[test]
    fn pruning_cascades_via_remove_blockhashes() {
        let tree = HashTree::new();
        let a = worker("http://a", 0);
        tree.insert(&a, None, &[1, 2, 3]);

        // Remove all of A's blocks at once.
        tree.remove(&a, &[1, 2, 3]);
        assert_eq!(tree.node_count(), 0);
    }

    #[test]
    fn same_hash_in_two_chains_both_tracked_in_reverse_index() {
        let tree = HashTree::new();
        let a = worker("http://a", 0);
        // Two chains share hash=5 but at different positions.
        tree.insert(&a, None, &[1, 5]);
        tree.insert(&a, None, &[2, 5]);

        // Both chains exist independently.
        let m = tree.match_prefix(None, &[1, 5]);
        assert_eq!(m.matched_blocks, 2);
        assert_eq!(m.workers(), workers(&[&a]));

        let m = tree.match_prefix(None, &[2, 5]);
        assert_eq!(m.matched_blocks, 2);
        assert_eq!(m.workers(), workers(&[&a]));

        // Hash 5 is carried by 2 distinct nodes, summed across shards.
        assert_eq!(tree.debug_hash_node_count(5), 2);

        // BlockRemoved [5] should remove A from BOTH nodes-carrying-5.
        // Both nodes are leaves, so both prune.
        tree.remove(&a, &[5]);
        // Remaining nodes: 1 and 2 (still hold A).
        assert_eq!(tree.node_count(), 2);
        let m = tree.match_prefix(None, &[1, 5]);
        assert_eq!(m.matched_blocks, 1);
        assert_eq!(m.workers(), workers(&[&a]));
        let m = tree.match_prefix(None, &[2, 5]);
        assert_eq!(m.matched_blocks, 1);
        assert_eq!(m.workers(), workers(&[&a]));
    }

    /// Two chains whose ROOT hashes collide into the SAME shard stay fully
    /// independent. Every other multi-root test spreads roots across
    /// shards; this pins the colliding case.
    #[test]
    fn colliding_roots_in_same_shard_stay_independent() {
        // Guarded so a change to N_SHARDS / SHARD_MIX fails loudly rather
        // than silently making the test a no-op.
        assert_eq!(
            shard_of(1),
            shard_of(22),
            "test premise: roots 1 and 22 must share a shard",
        );
        let tree = HashTree::new();
        let a = worker("http://a", 0);
        let b = worker("http://b", 0);
        tree.insert(&a, None, &[1, 900]);
        tree.insert(&b, None, &[22, 901]);

        // Each chain matches in full with only its own worker.
        let m = tree.match_prefix(None, &[1, 900]);
        assert_eq!(m.matched_blocks, 2);
        assert_eq!(m.workers(), workers(&[&a]));
        let m = tree.match_prefix(None, &[22, 901]);
        assert_eq!(m.matched_blocks, 2);
        assert_eq!(m.workers(), workers(&[&b]));

        // Removing A's chain leaves B's chain in the shared shard untouched.
        tree.remove(&a, &[1, 900]);
        assert_eq!(tree.match_prefix(None, &[1, 900]).matched_blocks, 0);
        let m = tree.match_prefix(None, &[22, 901]);
        assert_eq!(m.matched_blocks, 2);
        assert_eq!(m.workers(), workers(&[&b]));
        assert_eq!(tree.node_count(), 2);
    }

    #[test]
    fn dp_rank_distinguishes_workers() {
        let tree = HashTree::new();
        let w0 = worker("http://u", 0);
        let w1 = worker("http://u", 1);
        tree.insert(&w0, None, &[1, 2, 3]);
        tree.insert(&w1, None, &[1, 2, 4]);

        // Common prefix has both ranks.
        let m = tree.match_prefix(None, &[1, 2]);
        assert_eq!(m.matched_blocks, 2);
        assert_eq!(m.workers(), workers(&[&w0, &w1]));

        // Divergent leaves: each rank on its own.
        let m = tree.match_prefix(None, &[1, 2, 3]);
        assert_eq!(m.matched_blocks, 3);
        assert_eq!(m.workers(), workers(&[&w0]));

        let m = tree.match_prefix(None, &[1, 2, 4]);
        assert_eq!(m.matched_blocks, 3);
        assert_eq!(m.workers(), workers(&[&w1]));
    }

    #[test]
    fn parent_hash_resolution_picks_worker_owned_node() {
        let tree = HashTree::new();
        let a = worker("http://a", 0);
        let b = worker("http://b", 0);
        // Two nodes both end up carrying hash=5 (same trick as the
        // "same hash in two chains" test).
        tree.insert(&a, None, &[1, 5]);
        tree.insert(&b, None, &[2, 5]);
        // A continues from its 5.
        tree.insert(&a, Some(5), &[7]);

        // The chain 1->5->7 must exist with A.
        let m = tree.match_prefix(None, &[1, 5, 7]);
        assert_eq!(m.matched_blocks, 3);
        assert_eq!(m.workers(), workers(&[&a]));

        // The chain 2->5 should NOT have a 7-child (we routed to A's branch).
        let m = tree.match_prefix(None, &[2, 5, 7]);
        assert_eq!(m.matched_blocks, 2);
        assert_eq!(m.workers(), workers(&[&b]));
    }

    #[test]
    fn ambiguous_parent_hash_unowned_falls_back_to_root() {
        let tree = HashTree::new();
        let a = worker("http://a", 0);
        let b = worker("http://b", 0);
        let c = worker("http://c", 0);
        // Two nodes carry hash=5, neither is owned by C.
        tree.insert(&a, None, &[1, 5]);
        tree.insert(&b, None, &[2, 5]);
        // C tries to extend with parent_hash=5; resolution should fall
        // back to root with the new chain rooted at hash=9.
        tree.insert(&c, Some(5), &[9]);

        // C is reachable as a fresh root child at hash=9.
        let m = tree.match_prefix(None, &[9]);
        assert_eq!(m.matched_blocks, 1);
        assert_eq!(m.workers(), workers(&[&c]));
    }

    /// A `parent_hash` no shard carries root-attaches, but the chain's first
    /// node keeps the hash so a later `BlockStored` for the parent can be
    /// linked back through the reverse index (`resolve_parent`, case 3).
    /// Resolving the parent globally must not drop that breadcrumb on the
    /// way into the shard.
    #[test]
    fn unknown_parent_hash_root_attaches_but_keeps_the_breadcrumb() {
        let tree = HashTree::new();
        let a = worker("http://a", 0);
        tree.insert(&a, Some(99), &[1, 2]);

        let m = tree.match_prefix(None, &[1, 2]);
        assert_eq!(m.matched_blocks, 2, "the chain must attach at root");
        assert!(m.holds(&a));
        assert_eq!(
            tree.debug_parent_block_hash(1),
            Some(99),
            "the unresolved parent must stay recorded on the chain's first node",
        );
    }

    /// The forced root-attach of an unowned-ambiguous `parent_hash` must not
    /// cost the chain its breadcrumb: the unsharded tree recorded the hash on
    /// the first node whether or not `resolve_parent` fell back to root, and a
    /// later `BlockStored` for that parent relinks through it.
    #[test]
    fn ambiguous_unowned_parent_root_attaches_but_keeps_the_breadcrumb() {
        let tree = HashTree::new();
        let a = worker("http://a", 0);
        let b = worker("http://b", 0);
        let c = worker("http://c", 0);
        // Two carriers of hash 5, neither held by C.
        tree.insert(&a, None, &[1, 5]);
        tree.insert(&b, None, &[2, 5]);
        tree.insert(&c, Some(5), &[1009]);

        assert_eq!(
            tree.match_prefix(None, &[1009]).matched_blocks,
            1,
            "the chain must still root-attach",
        );
        assert_eq!(
            tree.debug_parent_block_hash(1009),
            Some(5),
            "forcing the attach point must not drop the recorded parent",
        );
    }

    /// Regression: an unowned-ambiguous `parent_hash` must attach the new
    /// chain at ROOT even when its first hash routes to a shard that
    /// locally carries `parent_hash` in exactly one node — the case where a
    /// naive per-shard resolve attaches under that node instead.
    #[test]
    fn unowned_ambiguous_parent_force_roots_even_on_carrier_shard() {
        // Guard the premise; a change to the shard count / mix needs new
        // constants, not a silently weakened test.
        assert_ne!(
            shard_of(1),
            shard_of(2),
            "test premise: roots 1 and 2 must be on different shards",
        );
        assert_eq!(
            shard_of(1009),
            shard_of(1),
            "test premise: continuation root 1009 must collide with root 1's shard",
        );

        let tree = HashTree::new();
        let a = worker("http://a", 0);
        let b = worker("http://b", 0);
        let c = worker("http://c", 0);
        tree.insert(&a, None, &[1, 5]); // node-5 in shard_of(1)
        tree.insert(&b, None, &[2, 5]); // node-5 in shard_of(2)

        // C owns neither node-5, so the two carriers of 5 force a
        // root-attach: 1009 becomes a fresh root child, not a child of 1->5.
        tree.insert(&c, Some(5), &[1009]);

        let m = tree.match_prefix(None, &[1009]);
        assert_eq!(
            m.matched_blocks, 1,
            "1009 must attach at root, reachable as a top-level child",
        );
        assert_eq!(m.workers(), workers(&[&c]));

        // And 1->5 must NOT have grown a 1009 child. Walk the shard itself:
        // the tree-level match would re-anchor on the orphan 1009.
        let m = tree.shards[shard_of(1)]
            .read()
            .match_prefix(None, &[1, 5, 1009]);
        assert_eq!(
            m.matched_blocks, 2,
            "1009 must NOT be attached under the shard's node carrying 5",
        );
    }

    /// Regression: [`HashTree::route_match`] drops each shard's read lock
    /// before the descent takes one, and readers never take
    /// [`HashTree::writer`], so its resolution can go stale. A parent pruned
    /// in that window leaves the shard's own start resolution falling back to
    /// the NOMINATED shard's sentinel — which carries none of the chain, so
    /// `matched_blocks` comes back 0 where the unsharded tree returns the
    /// real match. The fall-back has to be the chain's own root shard.
    ///
    /// Driven through [`HashTree::descend_routed`] with a hand-made stale
    /// pair: sequentially, `route_match` and the re-check always agree.
    #[test]
    fn a_pruned_parent_falls_back_to_the_chains_root_shard() {
        let tree = HashTree::new();
        let a = worker("http://a", 0);
        let chain = [1i64, 2, 3];
        // Negative so it cannot collide with the chain; stepped until it
        // lands off the chain's shard, which is what makes descending the
        // nominated shard observably wrong.
        let mut p = -7i64;
        while shard_of(p) == shard_of(chain[0]) {
            p -= 1;
        }
        tree.insert(&a, None, &chain);
        tree.insert(&a, None, &[p]);

        let (idx, parent) = tree.route_match(Some(p), &chain);
        assert_eq!(
            (idx, parent),
            (shard_of(p), Some(p)),
            "test premise: `p` resolves uniquely, to a shard that is not the chain's",
        );

        // The racing writer prunes `p` — empty and childless, so the node goes.
        tree.remove(&a, &[p]);

        assert_eq!(
            tree.shards[idx]
                .read()
                .match_prefix(Some(p), &chain)
                .matched_blocks,
            0,
            "test premise: the nominated shard's sentinel carries no chain, \
             so an in-shard fall-back to root matches nothing",
        );

        let m = tree.descend_routed(idx, parent, &chain, |shard, parent| {
            shard.match_prefix(parent, &chain)
        });
        assert_eq!(
            m.matched_blocks,
            chain.len(),
            "a stale resolution must fall back to the chain's root shard",
        );
        assert_eq!(m.workers(), workers(&[&a]));

        let depths = tree.descend_routed(idx, parent, &chain, |shard, parent| {
            shard.prefix_depths(parent, &chain)
        });
        assert_eq!(
            depths.get(&a),
            Some(&chain.len()),
            "`prefix_depths` shares the fall-back",
        );
    }

    /// The other shape of the same staleness: `p` gains a second carrier in
    /// the nominated shard between the scan and the descent. Ambiguity there
    /// means the shard starts from its own sentinel, so the fall-back must
    /// again be the chain's root shard rather than that shard's root.
    #[test]
    fn a_parent_that_gained_a_carrier_falls_back_to_the_chains_root_shard() {
        let tree = HashTree::new();
        let a = worker("http://a", 0);
        let chain = [1i64, 2, 3];
        let p = -7i64;
        // Two chain roots sharing ONE shard, and not the chain's: the second
        // carrier has to land in the shard the scan already nominated.
        let mut h1 = 4i64;
        while shard_of(h1) == shard_of(chain[0]) {
            h1 += 1;
        }
        let mut h2 = h1 + 1;
        while shard_of(h2) != shard_of(h1) {
            h2 += 1;
        }
        tree.insert(&a, None, &chain);
        tree.insert(&a, None, &[h1, p]);

        let (idx, parent) = tree.route_match(Some(p), &chain);
        assert_eq!(
            (idx, parent),
            (shard_of(h1), Some(p)),
            "test premise: one carrier of `p`, off the chain's shard",
        );

        // The racing writer roots a second chain carrying `p` in that shard.
        tree.insert(&a, None, &[h2, p]);

        assert_eq!(
            tree.shards[idx]
                .read()
                .match_prefix(Some(p), &chain)
                .matched_blocks,
            0,
            "test premise: ambiguity sends the descent to the wrong sentinel",
        );

        let m = tree.descend_routed(idx, parent, &chain, |shard, parent| {
            shard.match_prefix(parent, &chain)
        });
        assert_eq!(
            m.matched_blocks,
            chain.len(),
            "a resolution invalidated by a second carrier must fall back to \
             the chain's root shard",
        );
        assert_eq!(m.workers(), workers(&[&a]));
    }

    /// Two concurrent writers must not be able to orphan a chain. A prune
    /// from `KvEventIndex::remove_worker`'s task landing between `insert`'s
    /// shard scan and its write leaves the insert re-rooting the chain under
    /// the CHOSEN SHARD's sentinel — not `shard_of(block_hashes[0])`, so
    /// `match_prefix(None, …)` can never reach it again. Fails without
    /// [`HashTree::writer`].
    #[test]
    fn concurrent_writers_never_orphan_a_chain() {
        use std::sync::atomic::AtomicBool;
        use std::sync::Arc;

        let tree = Arc::new(HashTree::new());
        let a = worker("http://a", 0);
        let b = worker("http://b", 0);
        // `h0` must route to a different shard than the chain root `r`, so
        // a wrongly-rooted continuation is observable.
        let (r, p) = (1i64, 5i64);
        let mut h0 = 2i64;
        while shard_of(h0) == shard_of(r) {
            h0 += 1;
        }

        let stop = Arc::new(AtomicBool::new(false));
        let clearer = {
            let (tree, b, stop) = (tree.clone(), b.clone(), stop.clone());
            std::thread::spawn(move || {
                while !stop.load(Ordering::Relaxed) {
                    tree.clear_worker(&b);
                }
            })
        };

        for _ in 0..20_000 {
            tree.insert(&b, None, &[r, p]);
            tree.insert(&a, Some(p), &[h0]);
            assert!(
                tree.debug_roots_in_own_shard(),
                "a continuation was re-rooted in the wrong shard: unreachable \
                 from match_prefix(None, ..) for the rest of the process",
            );
            tree.clear_worker(&a);
        }

        stop.store(true, Ordering::Relaxed);
        clearer.join().expect("clearer thread panicked");
    }

    #[test]
    fn reinsert_same_chain_idempotent() {
        let tree = HashTree::new();
        let a = worker("http://a", 0);
        tree.insert(&a, None, &[1, 2, 3]);
        tree.insert(&a, None, &[1, 2, 3]);

        assert_eq!(tree.node_count(), 3);
        let m = tree.match_prefix(None, &[1, 2, 3]);
        assert_eq!(m.matched_blocks, 3);
        assert_eq!(m.workers(), workers(&[&a]));
    }

    #[test]
    fn empty_block_hashes_insert_is_noop() {
        let tree = HashTree::new();
        let a = worker("http://a", 0);
        tree.insert(&a, None, &[]);
        assert_eq!(tree.node_count(), 0);
    }

    #[test]
    fn eviction_smoke_drops_to_below_cap() {
        let tree = HashTree::new();
        // 50 distinct chains of length 1. Each chain gets its own root child.
        for i in 0..50i64 {
            let w = worker("http://w", i as u32);
            tree.insert(&w, None, &[i]);
        }
        assert_eq!(tree.node_count(), 50);

        let evicted = tree.evict_lru(10);
        // Each leaf hangs directly off root, so cascade-pruning never
        // cascades past the leaf itself: count must equal exactly the
        // number of nodes we needed to drop.
        assert_eq!(evicted, 40, "expected to evict exactly 40, got {evicted}");
        assert_eq!(
            tree.node_count(),
            10,
            "expected node_count == 10, got {}",
            tree.node_count()
        );
    }

    #[test]
    fn eviction_under_cap_is_noop() {
        let tree = HashTree::new();
        let a = worker("http://a", 0);
        tree.insert(&a, None, &[1, 2, 3]);

        let evicted = tree.evict_lru(100);
        assert_eq!(evicted, 0);
        assert_eq!(tree.node_count(), 3);
    }

    #[test]
    fn eviction_prefers_oldest_leaves() {
        let tree = HashTree::new();
        let a = worker("http://a", 0);
        // First chain: oldest.
        tree.insert(&a, None, &[100, 101, 102]);
        // Tiny sleep to force last_used differentiation at millisecond
        // resolution. The 2ms gap is generous vs. the 1ms tick.
        std::thread::sleep(std::time::Duration::from_millis(2));
        // Second chain: newer.
        tree.insert(&a, None, &[200, 201, 202]);

        // Match the newer chain to bump its last_used.
        std::thread::sleep(std::time::Duration::from_millis(2));
        let _ = tree.match_prefix(None, &[200, 201, 202]);

        // Force eviction down to 3 nodes; the older chain should go first.
        // The leaf 102 is the LRU; pruning it cascades up through 101 and
        // 100 (each becomes empty + childless), so a single victim drops
        // the whole older chain — exactly 3 nodes evicted.
        let evicted = tree.evict_lru(3);
        assert_eq!(evicted, 3, "expected to evict exactly 3, got {evicted}");
        assert_eq!(tree.node_count(), 3);

        // The newer chain should still match fully.
        let m = tree.match_prefix(None, &[200, 201, 202]);
        assert_eq!(m.matched_blocks, 3);
        assert_eq!(m.workers(), workers(&[&a]));
    }

    #[test]
    fn batched_block_stored_chains_correctly() {
        let tree = HashTree::new();
        let a = worker("http://a", 0);
        // BlockStored carrying multiple hashes: each chains off its
        // predecessor, and parent_hash applies to the FIRST.
        tree.insert(&a, None, &[10, 20, 30]);

        let m = tree.match_prefix(None, &[10, 20, 30]);
        assert_eq!(m.matched_blocks, 3);
        assert_eq!(m.workers(), workers(&[&a]));

        // Confirm parent_block_hash chain: node carrying 30 should record
        // parent_block_hash = Some(20), 20 -> Some(10), 10 -> None.
        assert_eq!(tree.debug_parent_block_hash(30), Some(20));
        assert_eq!(tree.debug_parent_block_hash(20), Some(10));
        assert_eq!(tree.debug_parent_block_hash(10), None);
    }

    #[test]
    fn remove_does_not_drop_node_held_by_other_workers() {
        let tree = HashTree::new();
        let a = worker("http://a", 0);
        let b = worker("http://b", 0);
        tree.insert(&a, None, &[1, 2, 3]);
        tree.insert(&b, None, &[1, 2, 3]);
        assert_eq!(tree.node_count(), 3);

        // A removes its blocks; B still holds them.
        tree.remove(&a, &[1, 2, 3]);
        assert_eq!(tree.node_count(), 3);

        let m = tree.match_prefix(None, &[1, 2, 3]);
        assert_eq!(m.matched_blocks, 3);
        assert_eq!(m.workers(), workers(&[&b]));
    }

    /// Distinct chain roots spread over several shards, yet every chain
    /// still matches in full — the routing invariant sharding relies on.
    #[test]
    fn distinct_roots_spread_across_shards() {
        let tree = HashTree::new();
        let a = worker("http://a", 0);
        for r in 0..64i64 {
            tree.insert(&a, None, &[r * 1000, r * 1000 + 1]);
        }
        assert_eq!(tree.node_count(), 128);

        // Else the test is not exercising cross-shard routing at all.
        let used_shards = (0..64i64)
            .map(|r| shard_of(r * 1000))
            .collect::<std::collections::BTreeSet<_>>()
            .len();
        assert!(
            used_shards > 1,
            "expected roots to span multiple shards, got {used_shards}",
        );

        // Every chain still matches in full.
        for r in 0..64i64 {
            let m = tree.match_prefix(None, &[r * 1000, r * 1000 + 1]);
            assert_eq!(m.matched_blocks, 2, "chain {r} must match fully");
            assert_eq!(m.workers(), workers(&[&a]));
        }
    }

    #[test]
    fn compact_storage_transitions_and_unknown_worker_noop() {
        // CompactWorkers: Empty -> Single -> Map -> Single -> Empty + empty-tier guard
        let mut w = CompactWorkers::Empty;
        assert!(w.is_empty());
        assert_eq!(w.add_tiers(0, Tiers::default()), (Tiers::default(), false));
        assert!(matches!(w, CompactWorkers::Empty));
        assert_eq!(w.add_tiers(0, Tiers::DEVICE), (Tiers::DEVICE, true));
        assert!(matches!(w, CompactWorkers::Single(0, _)));
        assert_eq!(w.add_tiers(0, Tiers::DEVICE), (Tiers::default(), false));
        assert_eq!(w.add_tiers(0, Tiers::HOST), (Tiers::HOST, false));
        assert_eq!(w.add_tiers(1, Tiers::DEVICE), (Tiers::DEVICE, true));
        assert!(matches!(w, CompactWorkers::Map(_)));
        assert_eq!(w.add_tiers(1, Tiers::DEVICE), (Tiers::default(), false));
        assert_eq!(w.remove_tiers(0, Tiers::DEVICE), (Tiers::DEVICE, false));
        assert!(w.contains(0));
        assert_eq!(w.remove_tiers(0, Tiers::HOST), (Tiers::HOST, true));
        assert!(!w.contains(0));
        assert!(matches!(w, CompactWorkers::Single(1, _)));
        assert_eq!(w.remove(1), Some(Tiers::DEVICE));
        assert!(matches!(w, CompactWorkers::Empty));

        // CompactChildren: Empty -> Single -> Map -> Single -> Empty
        let mut c = CompactChildren::Empty;
        assert!(c.is_empty());
        c.insert(10, 1);
        assert!(matches!(c, CompactChildren::Single(10, 1)));
        c.insert(10, 2);
        assert_eq!(c.get(10), Some(2));
        c.insert(20, 3);
        assert!(matches!(c, CompactChildren::Map(_)));
        assert_eq!(c.get(10), Some(2));
        assert_eq!(c.get(20), Some(3));
        c.remove(10);
        assert!(matches!(c, CompactChildren::Single(20, 3)));
        c.remove(20);
        assert!(matches!(c, CompactChildren::Empty));

        // CompactNodeIds: Single miss, Single -> Many -> Single -> empty
        let mut ids = CompactNodeIds::Single(1);
        assert_eq!(ids.only(), Some(1));
        assert!(!ids.remove(99));
        assert_eq!(ids.only(), Some(1));
        ids.insert(1);
        assert!(matches!(ids, CompactNodeIds::Single(1)));
        ids.insert(2);
        assert!(matches!(ids, CompactNodeIds::Many(_)));
        assert_eq!(ids.only(), None);
        assert!(!ids.remove(1));
        assert!(matches!(ids, CompactNodeIds::Single(2)));
        assert_eq!(ids.only(), Some(2));
        assert!(ids.remove(2));

        // Removing / clearing a worker never seen by the tree is a safe no-op.
        let tree = HashTree::new();
        let a = worker("http://a", 0);
        let b = worker("http://b", 0);
        let c_w = worker("http://c", 0);
        let ghost = worker("http://ghost", 0);
        tree.insert(&a, None, &[1, 2, 3, 4]);
        tree.insert(&b, None, &[1, 2]);
        tree.insert(&c_w, None, &[1, 2, 3]);
        tree.remove(&ghost, &[1, 2, 3]);
        tree.clear_worker(&ghost);
        let depths = tree.prefix_depths(None, &[1, 2, 3, 4]);
        assert_eq!(depths.get(&a), Some(&4));
        assert_eq!(depths.get(&b), Some(&2));
        assert_eq!(depths.get(&c_w), Some(&3));
        assert_eq!(tree.tier_occupancy(), tree.debug_recount_occupancy());
    }

    #[test]
    fn worker_interner_reclaims_slots_under_churn_and_lazy_snapshot_restore() {
        let tree = HashTree::new();
        let anchor = worker("http://steady:8000", 0);
        tree.insert(&anchor, None, &[42, 43]);

        // 1) Churn ephemeral pod IPs via clear_worker on an anchored shard.
        for i in 0..500u32 {
            let ephemeral = worker(&format!("http://10.0.{}.{}:8000", i / 256, i % 256), 0);
            tree.insert(&ephemeral, None, &[42, 43, 100 + i as i64]);
            tree.clear_worker(&ephemeral);
        }
        // 2) Churn via block-level remove only (never calling clear_worker).
        for i in 500..1_000u32 {
            let ephemeral = worker(&format!("http://10.0.{}.{}:8000", i / 256, i % 256), 0);
            let chain = [42, 43, 100 + i as i64];
            tree.insert(&ephemeral, None, &chain);
            tree.remove(&ephemeral, &chain);
        }
        // 3) Churn via LRU leaf eviction only (with anchor kept newer on the same shard).
        let anchor_shard = shard_of(42);
        let mut same_shard_hash = 200_000i64;
        for i in 1_000..1_100u32 {
            while shard_of(same_shard_hash) != anchor_shard {
                same_shard_hash += 1;
            }
            let h = same_shard_hash;
            same_shard_hash += 1;
            let ephemeral = worker(&format!("http://10.0.{}.{}:8000", i / 256, i % 256), 0);
            tree.insert(&ephemeral, None, &[h]);
            // Mark the ephemeral leaf oldest so evict_lru(2) deterministically evicts it.
            {
                let st = tree.shards[anchor_shard].read();
                let id = st.by_hash[&h].only().unwrap();
                st.nodes[&id].last_used.store(0, Ordering::Relaxed);
            }
            tree.evict_lru(2);
        }
        {
            let st = tree.shards[anchor_shard].read();
            assert_eq!(st.workers.to_idx.len(), 1);
            assert_eq!(
                st.workers.slots.len(),
                2,
                "interner must reuse the single freed slot across clear/remove/evict"
            );
        }
        assert_eq!(
            tree.match_prefix(None, &[42, 43]).workers(),
            workers(&[&anchor])
        );
        assert_eq!(tree.tier_occupancy(), tree.debug_recount_occupancy());

        // Sparse snapshot restore must NOT eagerly intern empty-tier or
        // unreferenced workers into any shard.
        let dst = HashTree::new();
        let empty_tier_worker = worker("http://empty-tier:8000", 0);
        let used = worker("http://used:8000", 0);
        let unreferenced = worker("http://unreferenced:8000", 0);
        let snap_nodes = vec![SnapshotNode {
            parent: None,
            block_hash: 42,
            workers: vec![0, 1],
            tiers: vec![0, Tiers::DEVICE.bits()],
        }];
        dst.restore_snapshot(
            &[
                empty_tier_worker.clone(),
                used.clone(),
                unreferenced.clone(),
            ],
            &snap_nodes,
        )
        .unwrap();
        for (idx, shard) in dst.shards.iter().enumerate() {
            let st = shard.read();
            assert!(st.workers.get_idx(&empty_tier_worker).is_none());
            assert!(st.workers.get_idx(&unreferenced).is_none());
            assert_eq!(st.workers.get_idx(&used).is_some(), idx == anchor_shard);
        }
        assert_eq!(dst.tier_occupancy(), dst.debug_recount_occupancy());
    }
}
