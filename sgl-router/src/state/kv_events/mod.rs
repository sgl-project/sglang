//! ZMQ-based KV-cache event indexer for cache-aware routing.
//!
//! Decodes the msgpack wire format emitted by SGLang's `ZmqEventPublisher`
//! (`python/sglang/srt/disaggregation/kv_events.py`) and maintains the
//! router-side index used for cache-aware request routing.
//!
//! # Submodules
//!
//! - [`wire`] — msgpack types and [`decode_event_batch`]; the contract
//!   with the SGLang publisher. Pure decoding; no I/O.
//! - [`hash`] — block-hash compute mirroring SGLang `get_hash_str`.
//! - [`tree`] — hash-keyed radix tree consumed by the routing path,
//!   tracking the storage tier each worker holds a block on.
//! - [`tally`] — per-(kind, medium) counters of the events the pump applied.
//! - [`subscriber`] — per-worker ZMQ SUB tasks.
//! - [`discovery`] — `/server_info` parse → publisher endpoint.
//! - `engine_snapshot`: client for the engine's own cache state, for a late start.
//! - [`index`] — public façade bundling the tree + subscribers + pump.
//! - [`bootstrap`] — peer-snapshot wire format, fetch client and per-rank
//!   tracker, so a booting replica can prewarm its tree from a warm sibling
//!   instead of routing cache-blind.

pub mod block_size_oracle;
pub mod bootstrap;
mod cursor_check;
pub mod discovery;
mod engine_snapshot;
pub mod hash;
pub mod index;
pub mod pending;
pub mod prefix_provider;
pub mod subscriber;
pub mod tally;
pub mod tree;
pub mod wire;

pub use block_size_oracle::BlockSizeOracle;
pub use bootstrap::{BootstrapState, BootstrapTracker, PeerRegistry, WireWorker};
pub(crate) use discovery::{classify_bigram, format_tcp_endpoint};
pub use discovery::{fetch_event_config, EventConfig, RankEndpoints};
pub use hash::{compute_block_hashes, compute_block_hashes_bigram, sha256_to_i64, CacheNamespace};
pub use index::{KvEventIndex, KvIndexMetrics};
pub use pending::PendingPrefixes;
pub use prefix_provider::{PrefixLookupResult, RadixTreePrefixProvider};
pub use subscriber::{KvEventSubscriberRegistry, SubKind, WorkerEvent};
pub use tally::{EventKind, EventTally, ReplayOutcome, TallyRow};
pub use tree::{
    HashTree, KvWorkerId, MatchResult, SnapshotNode, TierCounts, Tiers, ACCOUNTING_REASONS,
    TIER_SLOT_COUNT,
};
pub use wire::{
    decode_event_batch, BlockRemoved, BlockStored, DecodeError, KvCacheEvent, KvEventBatch,
};
