//! Cache actions returned to the cache for execution.

use std::fmt::Debug;

use crate::components::ComponentType;
use crate::node::NodeId;
use crate::value::RadixValue;

pub trait CacheAction: Debug + Send {
    fn tag(&self) -> &'static str;

    /// Whether insertion must pause for the cache to apply this action.
    fn requires_insert_barrier(&self) -> bool {
        true
    }

    #[cfg(feature = "python-extension")]
    fn into_py_tagged(
        self: Box<Self>,
        py: pyo3::Python<'_>,
    ) -> pyo3::PyResult<pyo3::Py<pyo3::PyAny>>;

    /// Native callers and Rust tests downcast to the concrete action to read its payload.
    fn as_any(&self) -> &dyn std::any::Any;
}

pub type CacheActions = Vec<Box<dyn CacheAction>>;

macro_rules! impl_cache_action {
    // An action carrying index values, generic over the value backend.
    (<$value:ident> $action:ty, $tag:literal $(, insert_barrier = $barrier:expr)? $(,)?) => {
        $crate::cache_action::impl_cache_action!(
            @impl [$value: $crate::value::RadixValue] $action, $tag $(, insert_barrier = $barrier)?
        );
    };
    (@impl [$($generics:tt)*] $action:ty, $tag:literal $(, insert_barrier = $barrier:expr)?) => {
        impl<$($generics)*> $crate::cache_action::CacheAction for $action {
            fn tag(&self) -> &'static str {
                $tag
            }

            $(fn requires_insert_barrier(&self) -> bool {
                $barrier
            })?

            #[cfg(feature = "python-extension")]
            fn into_py_tagged(
                self: Box<Self>,
                py: pyo3::Python<'_>,
            ) -> pyo3::PyResult<pyo3::Py<pyo3::PyAny>> {
                <$action>::into_py_tagged(*self, py)
            }

            fn as_any(&self) -> &dyn std::any::Any {
                self
            }
        }
    };
    ($action:ty, $tag:literal $(, insert_barrier = $barrier:expr)? $(,)?) => {
        $crate::cache_action::impl_cache_action!(@impl [] $action, $tag $(, insert_barrier = $barrier)?);
    };
}
pub(crate) use impl_cache_action;

/// Duplicate device KV slices the cache frees after the insert.
#[derive(Debug)]
pub struct FreeDeviceKV<V: RadixValue> {
    pub indices: Vec<V>,
}

/// Free the full side only, for a tombstoned node whose SWA peers are gone;
/// FreeDeviceKV would release the SWA side twice.
#[derive(Debug)]
pub struct FreeDeviceKVFullOnly<V: RadixValue> {
    pub indices: Vec<V>,
    /// Whether the slots were a tree node's value rather than the inserting request's.
    pub tree_owned: bool,
}

/// Update cache-side write bookkeeping after a node split:
///
/// ```text
/// parent -> node    =>    parent -> new_node -> new_child
/// ```
///
/// old_node_id (the pre-split node) is replaced by new_node_id + new_child_node_id.
#[derive(Debug)]
pub struct UpdatePendingBackupOnNodeSplit {
    /// None when buffer-only bookkeeping has no tree-tracked write.
    pub ack_id: Option<usize>,
    pub old_node_id: NodeId,
    pub new_node_id: NodeId,
    pub new_child_node_id: NodeId,
}

/// Per-path Mamba state-cap eviction from the tail's root path; applied at
/// the insert's commit barrier, after the walk-time backups whose
/// write-through locks shield the backed-up chain.
#[derive(Debug)]
pub struct MambaEvictExcessPathStates {
    pub tail_node_id: NodeId,
}

/// Free only the given component's device KV slots.
#[derive(Debug)]
pub struct FreeComponentDeviceSlot<V: RadixValue> {
    pub component_type: ComponentType,
    pub indices: Vec<V>,
}

/// Free the given component's host KV pages.
#[derive(Debug)]
pub struct FreeComponentHostSlot<V: RadixValue> {
    pub component_type: ComponentType,
    pub host_indices: Vec<V>,
}

/// Rebuild the SWA allocator's full->swa index mapping for loaded chunks.
#[derive(Debug)]
pub struct RebuildFullToSwaMapping<V: RadixValue> {
    pub full_indices: Vec<V>,
    pub swa_indices: Vec<V>,
}

/// Recover an SWA tombstone whose full is locked: keep the locked full, remap
/// it onto the incoming full's SWA translation, and free only the incoming full.
#[derive(Debug)]
pub struct RecoverSwaWithLockedFull<V: RadixValue> {
    pub node_id: NodeId,
    pub kept_full: V,
    pub incoming_full: V,
}

/// Rebuild a node's SWA value by translating its source full value, then store it.
#[derive(Debug)]
pub struct SwaRebuild<V: RadixValue> {
    pub node_id: NodeId,
    pub source_value: V,
}

/// A device->host backup work item for the cache to execute.
#[derive(Default, Debug)]
pub struct BackupKV {
    /// Backup these nodes device->host in order, stopping at the first failure; the
    /// caller orders them parent-before-child for write-through and child-first for
    /// write-back. External handles: the list crosses to the orchestrator.
    pub node_ids: Vec<NodeId>,
}

self::impl_cache_action!(<V> FreeDeviceKV<V>, "free_device_kv", insert_barrier = false);
self::impl_cache_action!(
    <V> FreeDeviceKVFullOnly<V>,
    "free_device_kv_full_only",
    insert_barrier = false
);
self::impl_cache_action!(BackupKV, "backup_kv");
self::impl_cache_action!(
    UpdatePendingBackupOnNodeSplit,
    "update_pending_backup_on_node_split",
    insert_barrier = false
);
self::impl_cache_action!(MambaEvictExcessPathStates, "mamba_evict_excess_path_states");
self::impl_cache_action!(<V> FreeComponentDeviceSlot<V>, "free_component_device_slot");
self::impl_cache_action!(<V> FreeComponentHostSlot<V>, "free_component_host_slot");
self::impl_cache_action!(<V> RebuildFullToSwaMapping<V>, "rebuild_full_to_swa_mapping");
self::impl_cache_action!(<V> RecoverSwaWithLockedFull<V>, "recover_swa_with_locked_full");
self::impl_cache_action!(<V> SwaRebuild<V>, "swa_rebuild");
