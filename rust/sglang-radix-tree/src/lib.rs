//! Reusable Rust radix-tree core for SGLang's KV cache, with an optional
//! Tensor/PyO3 production backend exposed to Python as `mem_cache`.
// TODO(Jialin): Replace recoverable panics with explicit Rust errors and map
// them to PyErr at the Python boundary.
#![allow(
    dead_code,
    unsafe_op_in_unsafe_fn,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::owned_cow,
    clippy::panic,
    clippy::print_stdout,
    clippy::too_many_arguments,
    clippy::type_complexity,
    clippy::unimplemented,
    clippy::unreachable,
    clippy::useless_conversion
)]

mod cache_action;
mod components;
mod node;
#[cfg(feature = "python-extension")]
mod python_bindings;
#[cfg(all(test, feature = "torch"))]
#[path = "tests/test_utils.rs"]
pub(crate) mod test_utils;
mod unified_lru_list;
mod unified_tree_core;
mod value;

pub use cache_action::{
    FreeComponentDeviceSlot, FreeComponentHostSlot, FreeDeviceKV, FreeDeviceKVFullOnly,
    MambaEvictExcessPathStates, RebuildFullToSwaMapping, RecoverSwaWithLockedFull, SwaRebuild,
    UpdatePendingBackupOnNodeSplit,
};
pub use components::{ComponentSet, ComponentType, FULL, MAMBA, SWA};
pub use node::{
    ChildKeyType, KeyNamespace, KeyNamespaceRef, NodeAccessError, NodeId, TreeCoreRuntimeError,
};
pub use unified_tree_core::{
    BackupKV, BufferBackupSnapshot, BufferBackupState, CacheAction, CacheActions, CacheInitParams,
    CacheTransferPhase, DecLockRefParams, DecLockRefResult, EvictLayer, EvictionStepResult,
    FullDeviceEvictionCandidate, IncLockRefResult, InsertParams, InsertResult, InsertStepResult,
    KvCacheEvent, KvCanaryWalkResult, MatchPrefixParams, MatchResult, PoolHitPolicy, PoolName,
    PoolTransfer, PoolTransferResult, Req, StorageBackupSpec, StorageMedium, UnifiedTreeCore,
};
pub use value::{PageValue, RadixValue};
