//! Cache actions returned to the cache for execution.

use std::collections::HashMap;
use std::fmt::Debug;
use std::ops::{Deref, DerefMut};

use tch::Tensor;

use crate::components::ComponentType;
use crate::node::NodeId;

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

    #[cfg(any(test, feature = "inspection"))]
    fn as_any(&self) -> &dyn std::any::Any;
}

pub type CacheActions = Vec<Box<dyn CacheAction>>;

#[cfg(feature = "python-extension")]
#[doc(hidden)]
#[macro_export]
macro_rules! __cache_action_python {
    ($($item:item)*) => { $($item)* };
}

#[cfg(not(feature = "python-extension"))]
#[doc(hidden)]
#[macro_export]
macro_rules! __cache_action_python {
    ($($item:item)*) => {};
}

#[cfg(any(test, feature = "inspection"))]
#[doc(hidden)]
#[macro_export]
macro_rules! __cache_action_inspect {
    ($($item:item)*) => { $($item)* };
}

#[cfg(not(any(test, feature = "inspection")))]
#[doc(hidden)]
#[macro_export]
macro_rules! __cache_action_inspect {
    ($($item:item)*) => {};
}

/// Implement a tagged cache action with the type's own Python encoder.
#[macro_export]
macro_rules! impl_cache_action {
    ($action:ty, $tag:literal $(, insert_barrier = $barrier:expr)? $(,)?) => {
        impl $crate::CacheAction for $action {
            fn tag(&self) -> &'static str {
                $tag
            }

            $(fn requires_insert_barrier(&self) -> bool {
                $barrier
            })?

            $crate::__cache_action_python! {
                fn into_py_tagged(
                    self: ::std::boxed::Box<Self>,
                    py: $crate::pyo3::Python<'_>,
                ) -> $crate::pyo3::PyResult<$crate::pyo3::Py<$crate::pyo3::PyAny>> {
                    <$action>::into_py_tagged(*self, py)
                }
            }

            $crate::__cache_action_inspect! {
                fn as_any(&self) -> &dyn ::core::any::Any {
                    self
                }
            }
        }
    };
}
pub(crate) use impl_cache_action;

/// A device value a tree step frees. Under logical-page KV sharding
/// `rotation_phase` is the chain's rotation base plus the value's first
/// position-page: page k of the value is owned by class
/// `(rotation_phase + k) % shard_size`, so the cache frees it without reading
/// the slots back. None without sharding.
#[derive(Debug)]
pub struct DeviceFree {
    pub value: Tensor,
    pub rotation_phase: Option<i64>,
}

impl From<Tensor> for DeviceFree {
    fn from(value: Tensor) -> Self {
        Self {
            value,
            rotation_phase: None,
        }
    }
}

impl Deref for DeviceFree {
    type Target = Tensor;

    fn deref(&self) -> &Tensor {
        &self.value
    }
}

impl DerefMut for DeviceFree {
    fn deref_mut(&mut self) -> &mut Tensor {
        &mut self.value
    }
}

/// Device values a tree step frees, per component.
pub type DeviceFrees = HashMap<ComponentType, Vec<DeviceFree>>;

/// Duplicate device KV slices the cache frees after the insert.
#[derive(Debug)]
pub struct FreeDeviceKV {
    pub indices: Vec<DeviceFree>,
}

/// Free the full side only, for a tombstoned node whose SWA peers are gone;
/// FreeDeviceKV would release the SWA side twice.
#[derive(Debug)]
pub struct FreeDeviceKVFullOnly {
    pub indices: Vec<Tensor>,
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
pub struct FreeComponentDeviceSlot {
    pub component_type: ComponentType,
    pub indices: Vec<Tensor>,
}

/// Free the given component's host KV pages.
#[derive(Debug)]
pub struct FreeComponentHostSlot {
    pub component_type: ComponentType,
    pub host_indices: Vec<Tensor>,
}

/// Rebuild the SWA allocator's full->swa index mapping for loaded chunks.
#[derive(Debug)]
pub struct RebuildFullToSwaMapping {
    pub component_type: ComponentType,
    pub full_indices: Vec<Tensor>,
    pub swa_indices: Vec<Tensor>,
}

/// Rehome incoming SWA pages onto an existing node's kept Full IDs (used when
/// multiple window slots manage their values independently of Full).
#[derive(Debug)]
pub struct RecoverEvictedSwa {
    pub component_type: ComponentType,
    pub kept_full: Tensor,
    pub incoming_full: Tensor,
}

/// Recover an SWA tombstone whose full is locked: keep the locked full, remap
/// it onto the incoming full's SWA translation, and free only the incoming full.
#[derive(Debug)]
pub struct RecoverSwaWithLockedFull {
    pub component_type: ComponentType,
    pub node_id: NodeId,
    pub kept_full: Tensor,
    pub incoming_full: Tensor,
}

/// Rebuild a node's SWA value by translating its source full value, then store it.
#[derive(Debug)]
pub struct SwaRebuild {
    pub component_type: ComponentType,
    pub node_id: NodeId,
    pub source_value: Tensor,
}

/// A device->host backup work item for the cache to execute.
#[derive(Default, Debug)]
pub struct BackupKV {
    /// Backup these nodes device->host in order, stopping at the first failure; the
    /// caller orders them parent-before-child for write-through and child-first for
    /// write-back. External handles: the list crosses to the orchestrator.
    pub node_ids: Vec<NodeId>,
}

self::impl_cache_action!(FreeDeviceKV, "free_device_kv", insert_barrier = false);
self::impl_cache_action!(
    FreeDeviceKVFullOnly,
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
self::impl_cache_action!(FreeComponentDeviceSlot, "free_component_device_slot");
self::impl_cache_action!(FreeComponentHostSlot, "free_component_host_slot");
self::impl_cache_action!(RebuildFullToSwaMapping, "rebuild_full_to_swa_mapping");
self::impl_cache_action!(RecoverEvictedSwa, "recover_evicted_swa");
self::impl_cache_action!(RecoverSwaWithLockedFull, "recover_swa_with_locked_full");
self::impl_cache_action!(SwaRebuild, "swa_rebuild");
