//! A radix-tree node, owned by the `NodeArena` and referenced by `NodeIdx_`.

use std::borrow::{Borrow, Cow};
use std::collections::HashMap;
use std::collections::hash_map::{DefaultHasher, RandomState};
use std::fmt::Debug;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use hashbrown::hash_map::Entry;
use hashbrown::{Equivalent, HashMap as HashBrownMap};
use sha2::{Digest, Sha256};
use tch::Tensor;

use crate::components::{ComponentType, FULL, NUM_BASE_COMPONENT_TYPES, SWA};

const BIDIR_EXTRA_KEY_PREFIX: &str = "\x1fsglang_bidir:";
const BIDIR_EXTRA_KEY_ESCAPE: &str = "\x1fsglang_bidir-";
const BIDIR_EXTRA_KEY_ESCAPED_PREFIX: &str = "\x1fsglang_bidir-\x1fsglang_bidir";

// Match Python's _external_extra_key_namespace byte for byte.
pub(crate) fn external_extra_key_namespace(extra_key: Option<&str>) -> (bool, Option<&str>) {
    match extra_key {
        Some(key) if key.starts_with(BIDIR_EXTRA_KEY_PREFIX) => (true, Some(key)),
        Some(key) if key.starts_with(BIDIR_EXTRA_KEY_ESCAPED_PREFIX) => {
            (false, key.strip_prefix(BIDIR_EXTRA_KEY_ESCAPE))
        }
        other => (false, other),
    }
}

/// The two independent dimensions that partition a radix tree.
#[derive(Debug)]
struct KeyNamespaceData {
    extra_key: Option<Arc<str>>,
    cache_salt: Option<Arc<str>>,
    // Event metadata, excluded from namespace equality and hashing.
    request_cache_salt: Option<Arc<str>>,
    hash: u64,
}

/// Compact, shared namespace stored on nodes and child edges.
///
/// The default namespace is represented without an allocation. Non-default
/// namespaces share one immutable allocation down a radix path.
#[derive(Clone, Debug, Default)]
pub struct KeyNamespace(Option<Arc<KeyNamespaceData>>);

/// Borrowed namespace used by match/insert lookups without allocating.
#[derive(Clone, Copy, Debug)]
pub struct KeyNamespaceRef<'a> {
    pub extra_key: Option<&'a str>,
    pub cache_salt: Option<&'a str>,
    request_cache_salt: Option<&'a str>,
    hash: u64,
}

fn key_namespace_hash(extra_key: Option<&str>, cache_salt: Option<&str>) -> u64 {
    if extra_key.is_none() && cache_salt.is_none() {
        return 0;
    }
    let mut hasher = DefaultHasher::new();
    extra_key.hash(&mut hasher);
    cache_salt.hash(&mut hasher);
    hasher.finish()
}

impl<'a> KeyNamespaceRef<'a> {
    pub fn new(extra_key: Option<&'a str>, cache_salt: Option<&'a str>) -> Self {
        let cache_salt = cache_salt.filter(|salt| !salt.is_empty());
        Self {
            extra_key,
            cache_salt,
            request_cache_salt: cache_salt,
            hash: key_namespace_hash(extra_key, cache_salt),
        }
    }

    // Metadata-only annotations never create a distinct cache namespace.
    pub fn with_request_cache_salt(mut self, value: Option<&'a str>) -> Self {
        self.request_cache_salt = value.filter(|salt| !salt.is_empty());
        self
    }

    pub fn request_cache_salt(self) -> Option<&'a str> {
        self.request_cache_salt
    }

    pub fn to_owned(self) -> KeyNamespace {
        if self.extra_key.is_none()
            && self.cache_salt.is_none()
            && self.request_cache_salt.is_none()
        {
            return KeyNamespace::default();
        }
        let cache_salt: Option<Arc<str>> = self.cache_salt.map(Into::into);
        let request_cache_salt = if self.request_cache_salt == self.cache_salt {
            cache_salt.clone()
        } else {
            self.request_cache_salt.map(Into::into)
        };
        KeyNamespace(Some(Arc::new(KeyNamespaceData {
            extra_key: self.extra_key.map(Into::into),
            cache_salt,
            request_cache_salt,
            hash: self.hash,
        })))
    }
}

impl Default for KeyNamespaceRef<'_> {
    fn default() -> Self {
        Self::new(None, None)
    }
}

impl PartialEq for KeyNamespaceRef<'_> {
    fn eq(&self, other: &Self) -> bool {
        self.extra_key == other.extra_key && self.cache_salt == other.cache_salt
    }
}

impl Eq for KeyNamespaceRef<'_> {}

impl Hash for KeyNamespaceRef<'_> {
    fn hash<H: Hasher>(&self, state: &mut H) {
        state.write_u64(self.hash);
    }
}

impl KeyNamespace {
    pub fn new(extra_key: Option<&str>, cache_salt: Option<&str>) -> Self {
        KeyNamespaceRef::new(extra_key, cache_salt).to_owned()
    }

    pub fn as_ref(&self) -> KeyNamespaceRef<'_> {
        match self.0.as_deref() {
            Some(namespace) => KeyNamespaceRef {
                extra_key: namespace.extra_key.as_deref(),
                cache_salt: namespace.cache_salt.as_deref(),
                request_cache_salt: namespace.request_cache_salt.as_deref(),
                hash: namespace.hash,
            },
            None => KeyNamespaceRef::default(),
        }
    }

    pub fn ptr_eq(&self, other: &Self) -> bool {
        match (&self.0, &other.0) {
            (Some(left), Some(right)) => Arc::ptr_eq(left, right),
            (None, None) => true,
            _ => false,
        }
    }

    pub fn extra_key(&self) -> Option<&str> {
        self.as_ref().extra_key
    }

    pub fn cache_salt(&self) -> Option<&str> {
        self.as_ref().cache_salt
    }

    pub fn cache_salt_arc(&self) -> Option<Arc<str>> {
        self.0
            .as_ref()
            .and_then(|namespace| namespace.cache_salt.clone())
    }

    pub fn request_cache_salt(&self) -> Option<Arc<str>> {
        self.0
            .as_deref()
            .and_then(|namespace| namespace.request_cache_salt.clone())
    }

    pub fn with_request_cache_salt(&self, value: Option<&str>) -> Self {
        let value = value.filter(|salt| !salt.is_empty());
        if self.as_ref().request_cache_salt() == value {
            return self.clone();
        }
        let cache_salt = self.cache_salt_arc();
        let request_cache_salt = if cache_salt.as_deref() == value {
            cache_salt.clone()
        } else {
            value.map(Arc::from)
        };
        Self(Some(Arc::new(KeyNamespaceData {
            extra_key: self.extra_key_arc(),
            cache_salt,
            request_cache_salt,
            hash: self.as_ref().hash,
        })))
    }

    pub fn extra_key_arc(&self) -> Option<Arc<str>> {
        self.0
            .as_ref()
            .and_then(|namespace| namespace.extra_key.clone())
    }
}

impl PartialEq for KeyNamespace {
    fn eq(&self, other: &Self) -> bool {
        self.ptr_eq(other) || self.as_ref() == other.as_ref()
    }
}

impl Eq for KeyNamespace {}

impl Hash for KeyNamespace {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.as_ref().hash(state);
    }
}

type ChildMap<K> = HashBrownMap<(KeyNamespace, K), NodeIdx_, RandomState>;

/// Borrowed view of a namespaced child edge used for allocation-free lookup.
struct ChildEdgeRef<'a, K: ChildKeyType> {
    namespace: KeyNamespaceRef<'a>,
    page: &'a [K::Atom],
}

impl<K: ChildKeyType> Hash for ChildEdgeRef<'_, K> {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.namespace.hash(state);
        self.page.hash(state);
    }
}

impl<K: ChildKeyType> Equivalent<(KeyNamespace, K)> for ChildEdgeRef<'_, K> {
    fn equivalent(&self, edge: &(KeyNamespace, K)) -> bool {
        self.namespace == edge.0.as_ref() && self.page == edge.1.as_ref()
    }
}

/// A radix-tree node, generic over the child-key type `K` (single-token or bigram).
pub struct Node<K: ChildKeyType> {
    /// Parent handle; `None` for the root or a not-yet-attached child.
    pub parent: Option<NodeIdx_>,
    /// Own arena slot; stamped by the arena on allocation (hand-built nodes
    /// default it to the id value).
    pub(crate) idx: NodeIdx_,
    /// The namespace this node belongs to.
    pub namespace: KeyNamespace,
    /// Child edges keyed by (namespace, the child's page key); the namespace
    /// component mirrors the child's namespace at every level.
    pub children: ChildMap<K>,
    /// The page key labelling the edge from the parent (also this node's key in the
    /// parent's `children`); empty for the root.
    pub key: K,
    /// Inline per-(component × tier) value state for the 3 base slots (FULL,
    /// first window SWA, MAMBA): device slots 0..3 first, host slots 3..6 after.
    pub values: [ValueState; NUM_INLINE_VALUE_SLOTS],
    /// First window (SWA) lock-window uuid; stamped where a device lock walk fills the window.
    pub swa_uuid: Option<i64>,
    /// First window (SWA) lock-window uuid for host locks.
    pub swa_host_uuid: Option<i64>,
    /// Per-node storage for window slots beyond the first (`ComponentType >= 3`).
    /// `None` whenever a tree has at most one window slot (zero per-node heap alloc).
    pub extra_windows: Option<Box<[ExtraWindowSlot]>>,
    /// Full host-lock segment boundary uuid. A split migrates it to the new prefix.
    pub full_host_uuid: Option<i64>,
    /// Per-page hash chain; None when the node was never hashed.
    /// TODO: Store raw digests and hex-encode only at the Python or storage boundary.
    pub hash_value: Option<Vec<String>>,
    /// Whether this node is available through the direct external-cache linker.
    pub external_cache_stored: bool,
    /// Chain-wide logical-page owner rotation, retained across node splits.
    pub rotation_base: Option<i64>,
    /// The in-flight write-through backup's ack id.
    pub write_through_pending_id: Option<usize>,
    /// Queued for its demote by the running write-back eviction walk.
    pub write_back_queued: bool,
    /// Load-back anchor currently reading this node's Full host slots.
    /// Auxiliary transfers are protected by their component locks.
    pub load_back_pending_id: Option<NodeId>,
    /// Monotonic access tick for LRU ordering (exact; not wall-clock).
    pub last_access_counter: i64,
    /// state_cost eviction watermark at this state's last use; NaN before its first.
    pub cost_stamp: f64,
    /// Last computed prefill to rebuild this state from a shallower one.
    pub cost_gain: f64,
    /// Tick stamped at construction.
    pub creation_counter: i64,
    /// Match hits accumulated for write-through and LFU decisions.
    pub hit_count: i64,
    /// Logical root-path length; maintained only for T-LRU.
    pub tlru_cached_prefix_len: usize,
    /// Greatest subtree depth reached, retained when cached tails are evicted.
    pub tlru_history_len: usize,
    /// Eviction priority; the root uses `i64::MIN` and is never a leaf.
    pub priority: i64,
    /// This node's external handle; minted once, never recycled.
    pub id: NodeId,
}

impl<K: ChildKeyType> Node<K> {
    /// Whether this is the root (no parent).
    pub fn is_root(&self) -> bool {
        self.parent.is_none()
    }

    /// The parent's id; panics on a root.
    #[track_caller]
    pub fn parent(&self) -> NodeIdx_ {
        self.parent
            .unwrap_or_else(|| panic!("node {} is a root and has no parent", self.id))
    }

    /// The parent's id, or `None` on a root.
    pub fn try_parent(&self) -> Option<NodeIdx_> {
        self.parent
    }

    /// Whether this node has no children (a tree leaf).
    pub fn is_leaf(&self) -> bool {
        self.children.is_empty()
    }

    /// Tree-level: Full KV not on device (non-root with value=None).
    pub fn evicted(&self) -> bool {
        self.parent.is_some() && !self.has_device_value(FULL)
    }

    /// Tree-level: Full KV present on host.
    pub fn backuped(&self) -> bool {
        self.has_host_value(FULL)
    }

    /// The last page's hash value, or None when the node was never hashed.
    pub fn get_last_hash_value(&self) -> Option<&str> {
        self.hash_value
            .as_ref()
            .and_then(|h| h.last())
            .map(String::as_str)
    }

    /// The component's device value; panics if unset.
    pub fn device_value(&self, component_type: ComponentType) -> &Tensor {
        self.value_(ValueSlotIdx::device(component_type))
    }

    /// The component's device value, or None when unset.
    pub fn try_device_value(&self, component_type: ComponentType) -> Option<&Tensor> {
        self.try_value_(ValueSlotIdx::device(component_type))
    }

    /// Whether the component's device value is present.
    pub fn has_device_value(&self, component_type: ComponentType) -> bool {
        self.has_value_(ValueSlotIdx::device(component_type))
    }

    /// Logical length of the stored device-index tensor, or 0 when absent.
    pub fn device_value_len(&self, component_type: ComponentType) -> usize {
        self.value_len_(ValueSlotIdx::device(component_type))
    }

    /// Allocator slots reclaimed on eviction; roots and absent device values contribute zero.
    /// Ordinary backing uses logical length; released/shared backing needs its own accounting.
    pub fn device_reclaimable_value_len(&self, component_type: ComponentType) -> usize {
        if self.is_root() {
            return 0;
        }
        self.device_value_len(component_type)
    }

    /// Set the component's device value; panics if already set.
    pub fn set_device_value(&mut self, component_type: ComponentType, value: Tensor) {
        self.set_value_(ValueSlotIdx::device(component_type), value);
    }

    /// Take the component's device value; panics if unset.
    pub fn take_device_value(&mut self, component_type: ComponentType) -> Tensor {
        self.take_value_(ValueSlotIdx::device(component_type))
    }

    /// The component's device lock refcount.
    pub fn device_lock_ref(&self, component_type: ComponentType) -> u32 {
        self.lock_ref_(ValueSlotIdx::device(component_type))
    }

    /// Bump the component's device lock refcount by one.
    pub fn inc_device_lock_ref(&mut self, component_type: ComponentType) {
        self.inc_lock_ref_(ValueSlotIdx::device(component_type));
    }

    /// Drop the component's device lock refcount by one; panics when unlocked.
    pub fn dec_device_lock_ref(&mut self, component_type: ComponentType) {
        self.dec_lock_ref_(ValueSlotIdx::device(component_type));
    }

    /// Copy the component's device lock refcount from `src_node`.
    pub fn copy_device_lock_ref(&mut self, component_type: ComponentType, src_node: &Node<K>) {
        let slot = ValueSlotIdx::device(component_type);
        self.set_lock_ref_(slot, src_node.lock_ref_(slot));
    }

    /// Copy the component's host lock refcount from `src_node`.
    pub fn copy_host_lock_ref(&mut self, component_type: ComponentType, src_node: &Node<K>) {
        let slot = ValueSlotIdx::host(component_type);
        self.set_lock_ref_(slot, src_node.lock_ref_(slot));
    }

    /// Split the component's device value between a new parent and the child.
    pub fn redistribute_child_device_value(
        parent_node: &mut Node<K>,
        child_node: &mut Node<K>,
        component_type: ComponentType,
        split_len: i64,
    ) {
        Node::redistribute_child_value_(
            parent_node,
            child_node,
            ValueSlotIdx::device(component_type),
            split_len,
        );
    }

    /// The component's host value; panics if unset.
    pub fn host_value(&self, component_type: ComponentType) -> &Tensor {
        self.value_(ValueSlotIdx::host(component_type))
    }

    /// The component's host value, or None when unset.
    pub fn try_host_value(&self, component_type: ComponentType) -> Option<&Tensor> {
        self.try_value_(ValueSlotIdx::host(component_type))
    }

    /// Whether the component's host value is present.
    pub fn has_host_value(&self, component_type: ComponentType) -> bool {
        self.has_value_(ValueSlotIdx::host(component_type))
    }

    /// The component's host value length, or 0 when value-less.
    pub fn host_value_len(&self, component_type: ComponentType) -> usize {
        self.value_len_(ValueSlotIdx::host(component_type))
    }

    /// Set the component's host value; panics if already set.
    pub fn set_host_value(&mut self, component_type: ComponentType, value: Tensor) {
        self.set_value_(ValueSlotIdx::host(component_type), value);
    }

    /// Take the component's host value; panics if unset.
    pub fn take_host_value(&mut self, component_type: ComponentType) -> Tensor {
        self.take_value_(ValueSlotIdx::host(component_type))
    }

    /// The component's host lock refcount (the host lock).
    pub fn host_lock_ref(&self, component_type: ComponentType) -> u32 {
        self.lock_ref_(ValueSlotIdx::host(component_type))
    }

    /// Bump the component's host lock refcount by one.
    pub fn inc_host_lock_ref(&mut self, component_type: ComponentType) {
        self.inc_lock_ref_(ValueSlotIdx::host(component_type));
    }

    /// Drop the component's host lock refcount by one; panics when unlocked.
    pub fn dec_host_lock_ref(&mut self, component_type: ComponentType) {
        self.dec_lock_ref_(ValueSlotIdx::host(component_type));
    }

    /// Split the component's host value between a new parent and the child.
    pub fn redistribute_child_host_value(
        parent_node: &mut Node<K>,
        child_node: &mut Node<K>,
        component_type: ComponentType,
        split_len: i64,
    ) {
        Node::redistribute_child_value_(
            parent_node,
            child_node,
            ValueSlotIdx::host(component_type),
            split_len,
        );
    }

    /// Split a component whose data covers the whole path: the new parent
    /// inherits both lock refcounts and takes the head of each value.
    pub fn split_path_slots(
        parent_node: &mut Node<K>,
        child_node: &mut Node<K>,
        component_type: ComponentType,
        split_len: i64,
    ) {
        parent_node.copy_device_lock_ref(component_type, child_node);
        parent_node.copy_host_lock_ref(component_type, child_node);
        if child_node.has_device_value(component_type) {
            Node::redistribute_child_device_value(
                parent_node,
                child_node,
                component_type,
                split_len,
            );
        }
        if child_node.has_host_value(component_type) {
            Node::redistribute_child_host_value(parent_node, child_node, component_type, split_len);
        }
    }

    /// Whether any component holds a device lock on this node.
    pub fn is_device_locked(&self) -> bool {
        self.values[..NUM_BASE_COMPONENT_TYPES]
            .iter()
            .any(|state| state.lock_ref > 0)
            || self
                .extra_windows
                .as_deref()
                .is_some_and(|extras| extras.iter().any(|slot| slot.device.lock_ref > 0))
    }

    /// Whether any component holds a host lock on this node.
    pub fn is_host_locked(&self) -> bool {
        self.values[NUM_BASE_COMPONENT_TYPES..]
            .iter()
            .any(|state| state.lock_ref > 0)
            || self
                .extra_windows
                .as_deref()
                .is_some_and(|extras| extras.iter().any(|slot| slot.host.lock_ref > 0))
    }

    /// The lock-window boundary uuid for a window component (`SWA` or extra window).
    pub fn window_uuid(&self, component_type: ComponentType, host: bool) -> Option<i64> {
        if component_type == SWA {
            if host {
                self.swa_host_uuid
            } else {
                self.swa_uuid
            }
        } else {
            let slot = &self
                .extra_windows
                .as_deref()
                .expect("window_uuid: extra window slot missing on node")
                [component_type.idx() - NUM_BASE_COMPONENT_TYPES];
            if host { slot.host_uuid } else { slot.uuid }
        }
    }

    /// Mutable access to the lock-window boundary uuid for a window component.
    pub fn window_uuid_mut(
        &mut self,
        component_type: ComponentType,
        host: bool,
    ) -> &mut Option<i64> {
        if component_type == SWA {
            if host {
                &mut self.swa_host_uuid
            } else {
                &mut self.swa_uuid
            }
        } else {
            let slot = &mut self
                .extra_windows
                .as_deref_mut()
                .expect("window_uuid_mut: extra window slot missing on node")
                [component_type.idx() - NUM_BASE_COMPONENT_TYPES];
            if host {
                &mut slot.host_uuid
            } else {
                &mut slot.uuid
            }
        }
    }

    /// Whether an in-flight load-back currently pins this node's Full slots.
    pub fn is_load_back_pending(&self) -> bool {
        self.load_back_pending_id.is_some()
    }

    // ==== Crate-internal tree wiring ====

    fn make_extra_windows(num_extra_windows: usize) -> Option<Box<[ExtraWindowSlot]>> {
        (num_extra_windows > 0).then(|| {
            (0..num_extra_windows)
                .map(|_| ExtraWindowSlot::default())
                .collect::<Vec<_>>()
                .into_boxed_slice()
        })
    }

    /// A fresh root: no parent, no value, lowest eviction priority.
    pub(crate) fn new_root(id: NodeId) -> Self {
        Self::new_root_with_extra(id, 0)
    }

    /// A fresh root with optional extra window slots beyond the first window.
    pub(crate) fn new_root_with_extra(id: NodeId, num_extra_windows: usize) -> Self {
        Node {
            parent: None,
            namespace: KeyNamespace::default(),
            children: ChildMap::with_hasher(RandomState::new()),
            key: K::default(),
            values: Default::default(),
            swa_uuid: None,
            swa_host_uuid: None,
            extra_windows: Self::make_extra_windows(num_extra_windows),
            full_host_uuid: None,
            hash_value: Some(Vec::new()),
            external_cache_stored: false,
            rotation_base: None,
            write_through_pending_id: None,
            write_back_queued: false,
            load_back_pending_id: None,
            last_access_counter: 0,
            cost_stamp: f64::NAN,
            cost_gain: 0.0,
            creation_counter: 0,
            hit_count: 0,
            tlru_cached_prefix_len: 0,
            tlru_history_len: 0,
            priority: i64::MIN,
            id,
            idx: NodeIdx_(id),
        }
    }

    /// A detached child reached by edge `key`; `attach_child` sets the parent link.
    pub(crate) fn new_child(id: NodeId, key: K, priority: i64) -> Self {
        Self::new_child_with_extra(id, key, priority, 0)
    }

    /// A detached child with optional extra window slots beyond the first window.
    pub(crate) fn new_child_with_extra(
        id: NodeId,
        key: K,
        priority: i64,
        num_extra_windows: usize,
    ) -> Self {
        Node {
            parent: None,
            namespace: KeyNamespace::default(),
            children: ChildMap::with_hasher(RandomState::new()),
            key,
            values: Default::default(),
            swa_uuid: None,
            swa_host_uuid: None,
            extra_windows: Self::make_extra_windows(num_extra_windows),
            full_host_uuid: None,
            hash_value: None,
            external_cache_stored: false,
            rotation_base: None,
            write_through_pending_id: None,
            write_back_queued: false,
            load_back_pending_id: None,
            last_access_counter: 0,
            cost_stamp: f64::NAN,
            cost_gain: 0.0,
            creation_counter: 0,
            hit_count: 0,
            tlru_cached_prefix_len: 0,
            tlru_history_len: 0,
            priority,
            id,
            idx: NodeIdx_(id),
        }
    }

    /// The namespaced edge key for this node's own edge from its parent.
    pub(crate) fn edge_key(&self, page_size: usize) -> (KeyNamespace, K) {
        (self.namespace.clone(), self.key.child_key(page_size))
    }

    /// Link `child` under this node, keyed by its namespaced page key; errors on
    /// a duplicate key. Panics if `child` is already attached (an internal invariant).
    /// The caller sets `child.namespace` first; the edge key mirrors it.
    pub(crate) fn attach_child(
        &mut self,
        child: &mut Node<K>,
        page_size: usize,
    ) -> Result<(), TreeCoreRuntimeError> {
        // Only fresh, detached nodes are ever attached.
        assert!(
            child.parent.is_none(),
            "attach_child: node {} is already attached to parent {:?}",
            child.id,
            child.parent
        );
        let parent_idx = self.idx;
        match self.children.entry(child.edge_key(page_size)) {
            Entry::Occupied(_) => Err(TreeCoreRuntimeError::DuplicateChildKey {
                parent: self.id,
                key: format!("{:?}", child.key),
            }),
            Entry::Vacant(slot) => {
                slot.insert(child.idx);
                child.parent = Some(parent_idx);
                Ok(())
            }
        }
    }

    /// Unlink this node from `parent`: drop it from `parent.children` and clear its own
    /// parent link; panics on a broken parent<->child link (an internal invariant).
    pub(crate) fn detach_from_parent(&mut self, parent: &mut Node<K>, page_size: usize) {
        // A live child is always registered under its namespaced page key.
        match parent.children.remove(&self.edge_key(page_size)) {
            Some(idx) if idx == self.idx => self.parent = None,
            found => panic!(
                "detach_from_parent: parent {} has no child {} under key {:?} (found {:?})",
                parent.id, self.id, self.key, found
            ),
        }
    }

    // ==== Internal slot-keyed lookups ====

    /// The slot's value state (internal slot-keyed lookup).
    pub(crate) fn state_(&self, slot: ValueSlotIdx) -> &ValueState {
        let idx = slot.component_type().idx();
        if idx < NUM_BASE_COMPONENT_TYPES {
            &self.values[if slot.is_host() {
                NUM_BASE_COMPONENT_TYPES + idx
            } else {
                idx
            }]
        } else {
            let extra = &self
                .extra_windows
                .as_deref()
                .expect("state_: extra window slot missing on node")
                [idx - NUM_BASE_COMPONENT_TYPES];
            if slot.is_host() {
                &extra.host
            } else {
                &extra.device
            }
        }
    }

    /// The slot's mutable value state (internal slot-keyed lookup).
    pub(crate) fn state_mut_(&mut self, slot: ValueSlotIdx) -> &mut ValueState {
        let idx = slot.component_type().idx();
        if idx < NUM_BASE_COMPONENT_TYPES {
            &mut self.values[if slot.is_host() {
                NUM_BASE_COMPONENT_TYPES + idx
            } else {
                idx
            }]
        } else {
            let extra = &mut self
                .extra_windows
                .as_deref_mut()
                .expect("state_mut_: extra window slot missing on node")
                [idx - NUM_BASE_COMPONENT_TYPES];
            if slot.is_host() {
                &mut extra.host
            } else {
                &mut extra.device
            }
        }
    }

    /// The slot's value, or None when unset (internal slot-keyed lookup).
    pub(crate) fn try_value_(&self, slot: ValueSlotIdx) -> Option<&Tensor> {
        self.state_(slot).value.as_ref()
    }

    /// The slot's value; panics if no value is set (internal slot-keyed lookup).
    pub(crate) fn value_(&self, slot: ValueSlotIdx) -> &Tensor {
        self.try_value_(slot).unwrap_or_else(|| {
            panic!(
                "value: {:?}/{} slot has no value on node {}",
                slot.component_type(),
                slot.tier(),
                self.id
            )
        })
    }

    /// Whether the slot's value is present (internal slot-keyed lookup).
    pub(crate) fn has_value_(&self, slot: ValueSlotIdx) -> bool {
        self.state_(slot).value.is_some()
    }

    /// The slot's value length, or 0 when value-less (internal slot-keyed lookup).
    pub(crate) fn value_len_(&self, slot: ValueSlotIdx) -> usize {
        self.state_(slot)
            .value
            .as_ref()
            .map_or(0, |v| v.size()[0] as usize)
    }

    /// Set the slot's value; panics if a value is already set (internal slot-keyed lookup).
    pub(crate) fn set_value_(&mut self, slot: ValueSlotIdx, value: Tensor) {
        if slot.component_type().single_value_per_node() {
            assert_eq!(
                value.size()[0],
                1,
                "set_value: {:?}/{} expects a single state slot on node {}",
                slot.component_type(),
                slot.tier(),
                self.id
            );
        } else {
            assert_eq!(
                value.size()[0] as usize,
                self.key.atom_len(),
                "set_value: {:?}/{} value length differs from the key on node {}",
                slot.component_type(),
                slot.tier(),
                self.id
            );
        }
        let node_id = self.id;
        let state = self.state_mut_(slot);
        assert!(
            state.value.is_none(),
            "set_value: {:?}/{} slot already set on node {node_id}",
            slot.component_type(),
            slot.tier()
        );
        state.value = Some(value);
    }

    /// Take the slot's value, leaving it value-less; panics if no value is set
    /// (internal slot-keyed lookup).
    pub(crate) fn take_value_(&mut self, slot: ValueSlotIdx) -> Tensor {
        let node_id = self.id;
        self.state_mut_(slot).value.take().unwrap_or_else(|| {
            panic!(
                "take_value: {:?}/{} slot has no value on node {node_id}",
                slot.component_type(),
                slot.tier()
            )
        })
    }

    /// Split the slot's value on `child_node` at `split_len`: the deep-copied head
    /// rows land on `parent_node`, the tail rows replace the value on `child_node`
    /// (internal slot-keyed lookup).
    pub(crate) fn redistribute_child_value_(
        parent_node: &mut Node<K>,
        child_node: &mut Node<K>,
        slot: ValueSlotIdx,
        split_len: i64,
    ) {
        let child_node_id = child_node.id;
        let value = child_node.take_value_(slot);
        let len = value.size()[0];
        // A boundary split would leave one side with a present-but-empty value.
        assert!(
            0 < split_len && split_len < len,
            "redistribute_child_value: split_len {split_len} out of range (0, {len}) on node {child_node_id}"
        );
        let head = value.narrow(0, 0, split_len).copy();
        let tail = value.narrow(0, split_len, len - split_len).copy();
        child_node.set_value_(slot, tail);
        parent_node.set_value_(slot, head);
    }

    /// The slot's lock refcount (internal slot-keyed lookup).
    pub(crate) fn lock_ref_(&self, slot: ValueSlotIdx) -> u32 {
        self.state_(slot).lock_ref
    }

    /// Set the slot's lock refcount (internal slot-keyed lookup).
    pub(crate) fn set_lock_ref_(&mut self, slot: ValueSlotIdx, lock_ref: u32) {
        self.state_mut_(slot).lock_ref = lock_ref;
    }

    /// Bump the slot's lock refcount by one (internal slot-keyed lookup).
    pub(crate) fn inc_lock_ref_(&mut self, slot: ValueSlotIdx) {
        self.state_mut_(slot).lock_ref += 1;
    }

    /// Drop the slot's lock refcount by one; panics on an unlocked node
    /// (internal slot-keyed lookup).
    pub(crate) fn dec_lock_ref_(&mut self, slot: ValueSlotIdx) {
        let node_id = self.id;
        let state = self.state_mut_(slot);
        state.lock_ref = state.lock_ref.checked_sub(1).unwrap_or_else(|| {
            panic!(
                "dec_lock_ref: {:?}/{} lock_ref underflow on node {node_id}",
                slot.component_type(),
                slot.tier()
            )
        });
    }
}

// Node handles and per-slot value state.

/// External node handle — the only node identity that crosses the FFI.
/// Minted monotonically and never recycled, so a freed node's id can never
/// alias a later allocation (the arena's id map is the ABA guard).
pub type NodeId = usize;

/// A reusable arena slot; store `NodeId` to identify a node across edits.
#[derive(Copy, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct NodeIdx_(pub(crate) usize);

impl std::fmt::Display for NodeIdx_ {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// Number of inline (component × tier) value slots on a node: device tier first, host after.
pub const NUM_INLINE_VALUE_SLOTS: usize = 2 * NUM_BASE_COMPONENT_TYPES;

/// Identifies one (component × tier) value slot on a node (inline or extra window).
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub struct ValueSlotIdx {
    component_type: ComponentType,
    is_host: bool,
}

impl ValueSlotIdx {
    /// The component's device-tier slot.
    pub const fn device(component_type: ComponentType) -> Self {
        Self {
            component_type,
            is_host: false,
        }
    }

    /// The component's host-tier slot.
    pub const fn host(component_type: ComponentType) -> Self {
        Self {
            component_type,
            is_host: true,
        }
    }

    /// Whether this is a host-tier slot.
    pub const fn is_host(self) -> bool {
        self.is_host
    }

    /// The component this slot belongs to.
    pub const fn component_type(self) -> ComponentType {
        self.component_type
    }

    /// The slot's tier name, for diagnostics.
    pub fn tier(self) -> &'static str {
        if self.is_host() { "host" } else { "device" }
    }
}

/// Per-node state for an additional window slot beyond the first (`ComponentType >= 3`).
#[derive(Default)]
pub struct ExtraWindowSlot {
    pub device: ValueState,
    pub host: ValueState,
    pub uuid: Option<i64>,
    pub host_uuid: Option<i64>,
}

/// Per-(component × tier) node state: the KV-index `value` (held opaquely)
/// and the in-flight `lock_ref`.
#[derive(Default)]
pub struct ValueState {
    /// KV pool indices; `None` = value-less (root) or tombstone (evicted / out-of-window).
    pub value: Option<Tensor>,
    /// In-flight request refcount; a host slot's own `lock_ref` IS the host lock.
    pub lock_ref: u32,
}

// Tree-core runtime errors.

/// A public node handle does not name a live arena node.
#[derive(Clone, Copy, Debug, Eq, PartialEq, thiserror::Error)]
#[error("node {node_id} is not allocated")]
pub struct NodeAccessError {
    pub node_id: NodeId,
}

/// Errors surfaced from the tree-core runtime API when a caller violates a documented
/// contract (freeing an unallocated node, allocating under a freed parent).
#[allow(clippy::enum_variant_names)]
#[derive(Debug, thiserror::Error)]
pub enum TreeCoreRuntimeError {
    /// A public NodeId no longer names a live arena node.
    #[error(transparent)]
    NodeAccess(#[from] NodeAccessError),
    /// The requested component is not configured for this core.
    #[error("component {component_type:?} is not enabled")]
    ComponentNotEnabled { component_type: ComponentType },
    /// A signed adjustment would underflow or overflow the selected device ledger.
    #[error(
        "invalid size delta {delta} for node {node_id} component {component_type:?}: current={current}, protected={protected}"
    )]
    InvalidComponentSizeDelta {
        node_id: NodeId,
        component_type: ComponentType,
        current: usize,
        delta: i64,
        protected: bool,
    },
    /// `begin_insert`/`insert` called while a resumable insert is suspended.
    #[error("concurrent insert walks")]
    ConcurrentInsertWalk,
    /// `resume_insert` called without a suspended insert.
    #[error("no in-flight insert")]
    NoInFlightInsert,
    /// Overlap preparation must complete before incoming values can be consumed.
    #[error("invalid insert overlap: {0}")]
    InvalidInsertOverlap(&'static str),
    /// A `NodeIdx_` beyond the arena's bounds — never allocated. `size` is the
    /// arena's current slot count, so valid ids are `0..size`.
    #[error("node access out of bounds: id {id} not in [0, {size})")]
    NodeAccessOutOfBound { id: NodeIdx_, size: usize },
    /// `free` called on an in-range slot that is already free — a double free.
    #[error("double free: node {id} is already free")]
    NodeDoubleFree { id: NodeIdx_ },
    /// `free` called on a root (no parent) — roots are protected.
    #[error("cannot free node {id}: it is a root (protected)")]
    RootNotFreeable { id: NodeIdx_ },
    /// `free` called on a non-leaf node — only leaves are freeable.
    #[error("cannot free non-leaf node {id}: it has {num_children} children")]
    FreeNonLeafNode { id: NodeIdx_, num_children: usize },
    /// `alloc_child` under an in-range parent slot that holds no live node.
    #[error("alloc_child: parent {id} is not allocated")]
    ParentNotAllocated { id: NodeIdx_ },
    /// `alloc_child` under a parent that already has a child at the same key.
    #[error("cannot add a child under parent {parent}: key {key} already has a child")]
    DuplicateChildKey { parent: NodeId, key: String },
    /// `demote` requires a device-resident Full value with a completed host backup.
    #[error(
        "cannot demote node {node_id}: expected device-resident Full value with host backup (evicted={evicted}, backuped={backuped})"
    )]
    InvalidDemoteState {
        node_id: NodeId,
        evicted: bool,
        backuped: bool,
    },
    /// SWA load-back cannot cross a node that has no value on either tier.
    #[error("SWA load-back traversal reached node {node_id} without a device or host value")]
    SwaLoadBackMissingValue { node_id: NodeId },
    /// A host insert below a non-root anchor must remain in that anchor's namespace.
    #[error("insert_host namespace does not match non-root anchor {node_id}")]
    InsertHostNamespaceMismatch { node_id: NodeId },
    /// An inspection-only invariant check failed without mutating the tree.
    #[cfg(any(test, feature = "inspection"))]
    #[error("{0}")]
    InspectionAssertion(String),
    /// The existing device anchor must be on the restored endpoint's root path.
    #[error("node {until_node_id} is not an ancestor of node {from_node_id}")]
    ExternalCachePathNotAncestor {
        from_node_id: NodeId,
        until_node_id: NodeId,
    },
    /// External offload lifecycle calls must observe valid state transitions.
    #[error(
        "invalid external offload state for node {node_id}: stored={stored}, pending={pending_id:?}"
    )]
    InvalidExternalCacheOffloadState {
        node_id: NodeId,
        stored: bool,
        pending_id: Option<NodeId>,
    },
}

// Unigram and bigram child keys.

/// An owned child key (one radix page); `Atom` is the per-position token (`i64` single,
/// `(i64, i64)` bigram/EAGLE). `Borrow<[Atom]>` lets a borrowed page slice
/// query a `HashMap` keyed by owned keys.
pub trait ChildKeyType:
    Clone
    + Send
    + Sync
    + Eq
    + Hash
    + Default
    + Debug
    + AsRef<[Self::Atom]>
    + Borrow<[Self::Atom]>
    + From<Vec<Self::Atom>>
{
    type Atom: Clone + Eq + Hash + Send + Sync;

    /// Whether this key represents overlapping token bigrams rather than
    /// individual tokens. This is type metadata, not per-node state.
    const IS_BIGRAM: bool;

    /// The key over the boundary's raw token ids; ownership passes straight
    /// through, so the unigram key never copies.
    fn key_from(token_ids: Cow<'_, Vec<i64>>) -> Cow<'_, Self>;

    fn key_with_media<'a>(
        token_ids: Cow<'a, Vec<i64>>,
        boundaries: &[(usize, [u8; 32])],
    ) -> Cow<'a, Self> {
        assert!(
            boundaries.is_empty(),
            "this tree does not accept media identities"
        );
        Self::key_from(token_ids)
    }

    /// materialize a bounded raw-token slice directly into the owned key
    fn owned_key_with_media(tokens: &[i64], boundaries: &[(usize, [u8; 32])]) -> Self {
        Self::key_with_media(Cow::Owned(tokens.to_vec()), boundaries).into_owned()
    }

    /// a lookup view; ordinary keys retain their existing conversion path
    fn query_key<'a>(
        token_ids: &'a Vec<i64>,
        boundaries: &'a [(usize, [u8; 32])],
    ) -> impl KeyQuery<Self> + 'a
    where
        Self: 'a,
    {
        Self::key_with_media(Cow::Borrowed(token_ids), boundaries)
    }

    /// raw tokens and full identities in one radix atom, including both bigram endpoints
    fn atom_tokens(atom: &Self::Atom) -> impl Iterator<Item = (i64, Option<&[u8; 32]>)>;

    /// The atom's token ids as non-negative storage-hash words.
    fn hash_words(atom: &Self::Atom) -> impl Iterator<Item = u64>;

    /// The raw token ids spanned by `atoms`; the unigram view borrows, bigram
    /// atoms (overlapping by one) materialize.
    fn raw_token_ids(atoms: &[Self::Atom]) -> Cow<'_, [i64]>;

    /// Sparse media histories in raw-token coordinates, including the slice's initial state.
    fn media_boundaries(_atoms: &[Self::Atom]) -> Vec<(usize, [u8; 32])> {
        Vec::new()
    }

    /// Number of atoms in this key; an atom is one radix position — a token normally,
    /// a token pair for bigram/EAGLE keys.
    fn atom_len(&self) -> usize {
        self.as_ref().len()
    }

    /// The first radix page (`page_size` atoms) as an owned key — a node's
    /// child-map key under its parent; panics on a key shorter than a page.
    fn child_key(&self, page_size: usize) -> Self {
        let atom_len = self.atom_len();
        assert!(
            atom_len >= page_size,
            "child_key: key of {atom_len} atoms is shorter than a page ({page_size})"
        );
        self.as_ref()[..page_size].to_vec().into()
    }

    /// The single page starting at `start`, zero-copy.
    fn page_at(&self, start: usize, page_size: usize) -> &[Self::Atom] {
        let end = start + page_size;
        let atom_len = self.atom_len();
        assert!(
            end <= atom_len,
            "page_at: page [{start}, {end}) reaches beyond the key length {atom_len}"
        );
        &self.as_ref()[start..end]
    }

    /// Page-quantized common-prefix length of the tail from `start` with `other`.
    fn match_len(&self, start: usize, other: &Self, page_size: usize) -> usize {
        let atom_len = self.atom_len();
        assert!(
            start <= atom_len,
            "match_len: start {start} beyond the key length {atom_len}"
        );
        let common = self.as_ref()[start..]
            .iter()
            .zip(other.as_ref())
            .take_while(|(a, b)| a == b)
            .count();
        common / page_size * page_size
    }

    /// The owned suffix from `start`; empty when `start` equals the length.
    fn suffix(&self, start: usize) -> Self {
        let atom_len = self.atom_len();
        assert!(
            start <= atom_len,
            "suffix: start {start} beyond the key length {atom_len}"
        );
        self.as_ref()[start..].to_vec().into()
    }

    /// The key truncated to a whole number of pages.
    fn page_aligned(&self, page_size: usize) -> Self {
        let aligned_len = self.atom_len() / page_size * page_size;
        self.as_ref()[..aligned_len].to_vec().into()
    }

    /// Split into (head, tail) owned keys at `split_idx`; panics on a boundary
    /// split, which would leave one side empty.
    fn split_at(&self, split_idx: usize) -> (Self, Self) {
        let atom_len = self.atom_len();
        assert!(
            0 < split_idx && split_idx < atom_len,
            "split_at: split_idx {split_idx} out of range (0, {atom_len})"
        );
        let (head, tail) = self.as_ref().split_at(split_idx);
        (head.to_vec().into(), tail.to_vec().into())
    }
}

/// a read-only query that can borrow raw inputs without expanding every media token
pub trait KeyQuery<K: ChildKeyType>: Send + Sync {
    fn query_len(&self) -> usize;
    fn query_page(&self, start: usize, page_size: usize) -> Cow<'_, [K::Atom]>;
    fn common_prefix_len(&self, start: usize, other: &K, page_size: usize) -> usize;
    /// snapshot the aligned insert key before the walk can suspend
    fn owned_prefix(&self, length: usize) -> K;
}

impl<K: ChildKeyType> KeyQuery<K> for K {
    fn query_len(&self) -> usize {
        self.atom_len()
    }

    fn query_page(&self, start: usize, page_size: usize) -> Cow<'_, [K::Atom]> {
        Cow::Borrowed(self.page_at(start, page_size))
    }

    fn common_prefix_len(&self, start: usize, other: &K, page_size: usize) -> usize {
        self.match_len(start, other, page_size)
    }

    fn owned_prefix(&self, length: usize) -> K {
        K::from(self.as_ref()[..length].to_vec())
    }
}

impl<K: ChildKeyType> KeyQuery<K> for Cow<'_, K> {
    fn query_len(&self) -> usize {
        self.as_ref().atom_len()
    }

    fn query_page(&self, start: usize, page_size: usize) -> Cow<'_, [K::Atom]> {
        Cow::Borrowed(self.as_ref().page_at(start, page_size))
    }

    fn common_prefix_len(&self, start: usize, other: &K, page_size: usize) -> usize {
        self.as_ref().match_len(start, other, page_size)
    }

    fn owned_prefix(&self, length: usize) -> K {
        self.as_ref().owned_prefix(length)
    }
}

// the binding owns these snapshots for the entire lookup; no query reference is stored
struct MediaKeyQuery<'a> {
    tokens: &'a [i64],
    boundaries: &'a [(usize, [u8; 32])],
}

impl<K: ChildKeyType> KeyQuery<K> for MediaKeyQuery<'_> {
    fn query_len(&self) -> usize {
        self.tokens.len().saturating_sub(usize::from(K::IS_BIGRAM))
    }

    fn owned_prefix(&self, length: usize) -> K {
        let raw_len = if length == 0 {
            0
        } else {
            length + usize::from(K::IS_BIGRAM)
        };
        K::owned_key_with_media(&self.tokens[..raw_len], self.boundaries)
    }

    fn query_page(&self, start: usize, page_size: usize) -> Cow<'_, [K::Atom]> {
        let end = start + page_size + usize::from(K::IS_BIGRAM);
        let first = self
            .boundaries
            .partition_point(|(offset, _)| *offset <= start);
        // carry the identity active at the page start, including pages inside a media span
        let boundaries: Vec<_> = self.boundaries[first.saturating_sub(1)..]
            .iter()
            .take_while(|(offset, _)| *offset < end)
            .map(|(offset, digest)| (offset.saturating_sub(start), *digest))
            .collect();
        let page = K::owned_key_with_media(&self.tokens[start..end], &boundaries);
        Cow::Owned(page.as_ref().to_vec())
    }

    fn common_prefix_len(&self, start: usize, other: &K, page_size: usize) -> usize {
        let remaining = self.tokens.len().saturating_sub(usize::from(K::IS_BIGRAM)) - start;
        let mut boundary = self
            .boundaries
            .partition_point(|(offset, _)| *offset <= start);
        let mut identity = boundary.checked_sub(1).map(|i| &self.boundaries[i].1);
        let mut matched = 0;
        // compare only the visited node; full 32-byte identities are never compressed
        for (index, atom) in other.as_ref().iter().take(remaining).enumerate() {
            let matches = K::atom_tokens(atom).enumerate().all(|(endpoint, stored)| {
                let position = start + index + endpoint;
                if boundary < self.boundaries.len() && self.boundaries[boundary].0 <= position {
                    identity = Some(&self.boundaries[boundary].1);
                    boundary += 1;
                }
                stored == (self.tokens[position], identity)
            });
            if !matches {
                break;
            }
            matched += 1;
        }
        matched / page_size * page_size
    }
}

/// Wide multimodal sentinels use the same non-negative int64 domain as tree keys.
fn hash_word(token_id: i64) -> u64 {
    u64::try_from(token_id).expect("token id must be a non-negative int64")
}

impl ChildKeyType for Vec<i64> {
    type Atom = i64;
    const IS_BIGRAM: bool = false;

    fn key_from(token_ids: Cow<'_, Vec<i64>>) -> Cow<'_, Self> {
        token_ids
    }

    fn atom_tokens(atom: &i64) -> impl Iterator<Item = (i64, Option<&[u8; 32]>)> {
        std::iter::once((*atom, None))
    }

    fn hash_words(atom: &i64) -> impl Iterator<Item = u64> {
        std::iter::once(hash_word(*atom))
    }

    fn raw_token_ids(atoms: &[i64]) -> Cow<'_, [i64]> {
        Cow::Borrowed(atoms)
    }
}

impl ChildKeyType for Vec<(i64, i64)> {
    type Atom = (i64, i64);
    const IS_BIGRAM: bool = true;

    /// N+1 raw token ids become N overlapping (t_i, t_{i+1}) bigram atoms.
    fn key_from(token_ids: Cow<'_, Vec<i64>>) -> Cow<'_, Self> {
        Cow::Owned(token_ids.windows(2).map(|w| (w[0], w[1])).collect())
    }

    fn atom_tokens(atom: &(i64, i64)) -> impl Iterator<Item = (i64, Option<&[u8; 32]>)> {
        [(atom.0, None), (atom.1, None)].into_iter()
    }

    fn hash_words(atom: &(i64, i64)) -> impl Iterator<Item = u64> {
        [hash_word(atom.0), hash_word(atom.1)].into_iter()
    }

    fn raw_token_ids(atoms: &[(i64, i64)]) -> Cow<'_, [i64]> {
        let Some(first) = atoms.first() else {
            return Cow::Owned(Vec::new());
        };
        Cow::Owned(
            std::iter::once(first.0)
                .chain(atoms.iter().map(|atom| atom.1))
                .collect(),
        )
    }
}

// Per-page hash chains.

/// The full causal media identity is shared, never truncated into a token ID.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub struct MediaToken {
    token: i64,
    identity: Option<Arc<[u8; 32]>>,
}

// KV events still expose ordinary token ids; the full identity is in their block hashes.
#[cfg(feature = "python-extension")]
impl<'py> pyo3::IntoPyObject<'py> for MediaToken {
    type Target = pyo3::types::PyInt;
    type Output = pyo3::Bound<'py, Self::Target>;
    type Error = std::convert::Infallible;

    fn into_pyobject(self, py: pyo3::Python<'py>) -> Result<Self::Output, Self::Error> {
        self.token.into_pyobject(py)
    }
}

fn collect_media_boundaries<'a>(
    tokens: impl Iterator<Item = &'a MediaToken>,
) -> Vec<(usize, [u8; 32])> {
    let mut previous = None;
    let mut boundaries = Vec::new();
    for (offset, token) in tokens.enumerate() {
        if token.identity != previous {
            if let Some(identity) = &token.identity {
                boundaries.push((offset, **identity));
            }
            previous = token.identity.clone();
        }
    }
    boundaries
}

impl MediaToken {
    fn hash_words(&self) -> impl Iterator<Item = u64> + '_ {
        std::iter::once(hash_word(self.token)).chain(self.identity.iter().flat_map(|identity| {
            // token IDs cannot occupy this tag, making the encoding unambiguous
            std::iter::once(u64::MAX).chain(
                identity
                    .chunks_exact(8)
                    .map(|word| u64::from_le_bytes(word.try_into().unwrap())),
            )
        }))
    }
}

fn media_tokens(tokens: &[i64], boundaries: &[(usize, [u8; 32])]) -> Vec<MediaToken> {
    let mut boundaries = boundaries.iter().peekable();
    let mut identity = None;
    tokens
        .iter()
        .enumerate()
        .map(|(index, token)| {
            if let Some((start, digest)) = boundaries.peek()
                && *start == index
            {
                identity = Some(Arc::new(*digest));
                boundaries.next();
            }
            MediaToken {
                token: *token,
                identity: identity.clone(),
            }
        })
        .collect()
}

impl ChildKeyType for Vec<MediaToken> {
    type Atom = MediaToken;
    const IS_BIGRAM: bool = false;

    fn query_key<'a>(
        token_ids: &'a Vec<i64>,
        boundaries: &'a [(usize, [u8; 32])],
    ) -> impl KeyQuery<Self> + 'a
    where
        Self: 'a,
    {
        MediaKeyQuery {
            tokens: token_ids,
            boundaries,
        }
    }

    fn atom_tokens(atom: &MediaToken) -> impl Iterator<Item = (i64, Option<&[u8; 32]>)> {
        std::iter::once((atom.token, atom.identity.as_deref()))
    }

    fn key_from(token_ids: Cow<'_, Vec<i64>>) -> Cow<'_, Self> {
        Cow::Owned(media_tokens(&token_ids, &[]))
    }

    fn key_with_media<'a>(
        token_ids: Cow<'a, Vec<i64>>,
        boundaries: &[(usize, [u8; 32])],
    ) -> Cow<'a, Self> {
        Cow::Owned(media_tokens(&token_ids, boundaries))
    }

    fn owned_key_with_media(tokens: &[i64], boundaries: &[(usize, [u8; 32])]) -> Self {
        media_tokens(tokens, boundaries)
    }

    fn hash_words(atom: &MediaToken) -> impl Iterator<Item = u64> {
        atom.hash_words()
    }

    fn raw_token_ids(atoms: &[MediaToken]) -> Cow<'_, [i64]> {
        Cow::Owned(atoms.iter().map(|atom| atom.token).collect())
    }

    fn media_boundaries(atoms: &[MediaToken]) -> Vec<(usize, [u8; 32])> {
        collect_media_boundaries(atoms.iter())
    }
}

impl ChildKeyType for Vec<(MediaToken, MediaToken)> {
    type Atom = (MediaToken, MediaToken);
    const IS_BIGRAM: bool = true;

    fn query_key<'a>(
        token_ids: &'a Vec<i64>,
        boundaries: &'a [(usize, [u8; 32])],
    ) -> impl KeyQuery<Self> + 'a
    where
        Self: 'a,
    {
        MediaKeyQuery {
            tokens: token_ids,
            boundaries,
        }
    }

    fn atom_tokens(
        atom: &(MediaToken, MediaToken),
    ) -> impl Iterator<Item = (i64, Option<&[u8; 32]>)> {
        [
            (atom.0.token, atom.0.identity.as_deref()),
            (atom.1.token, atom.1.identity.as_deref()),
        ]
        .into_iter()
    }

    fn key_from(token_ids: Cow<'_, Vec<i64>>) -> Cow<'_, Self> {
        Self::key_with_media(token_ids, &[])
    }

    fn key_with_media<'a>(
        token_ids: Cow<'a, Vec<i64>>,
        boundaries: &[(usize, [u8; 32])],
    ) -> Cow<'a, Self> {
        Cow::Owned(Self::owned_key_with_media(&token_ids, boundaries))
    }

    fn owned_key_with_media(tokens: &[i64], boundaries: &[(usize, [u8; 32])]) -> Self {
        media_tokens(tokens, boundaries)
            .windows(2)
            .map(|pair| (pair[0].clone(), pair[1].clone()))
            .collect()
    }

    fn hash_words(atom: &(MediaToken, MediaToken)) -> impl Iterator<Item = u64> {
        atom.0.hash_words().chain(atom.1.hash_words())
    }

    fn raw_token_ids(atoms: &[(MediaToken, MediaToken)]) -> Cow<'_, [i64]> {
        let Some(first) = atoms.first() else {
            return Cow::Owned(Vec::new());
        };
        Cow::Owned(
            std::iter::once(first.0.token)
                .chain(atoms.iter().map(|atom| atom.1.token))
                .collect(),
        )
    }

    fn media_boundaries(atoms: &[(MediaToken, MediaToken)]) -> Vec<(usize, [u8; 32])> {
        collect_media_boundaries(
            atoms
                .iter()
                .map(|atom| &atom.0)
                .chain(atoms.last().map(|atom| &atom.1)),
        )
    }
}

pub(crate) const DIGEST_LEN: usize = 32;
pub(crate) type HashDigest = [u8; DIGEST_LEN];

/// Preserve u32 page hashes; wide pages use a 0xff tag and little-endian u64 words.
pub(crate) fn hash_page<K: ChildKeyType>(
    page: &[K::Atom],
    prior: Option<&HashDigest>,
) -> HashDigest {
    let mut hasher = Sha256::new();
    if let Some(prior) = prior {
        hasher.update(prior);
    }
    let wide = page
        .iter()
        .flat_map(K::hash_words)
        .any(|word| word > u32::MAX as u64);
    if wide {
        // match hash_binding.cpp; the tag makes the encoding length odd
        hasher.update([0xff]);
    }
    for atom in page {
        for word in K::hash_words(atom) {
            if wide {
                hasher.update(word.to_le_bytes());
            } else {
                hasher.update((word as u32).to_le_bytes());
            }
        }
    }
    hasher.finalize().into()
}

/// Lowercase-hex encoding of a digest.
fn digest_to_hex(digest: &HashDigest) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(DIGEST_LEN * 2);
    for byte in digest {
        out.push(HEX[(byte >> 4) as usize] as char);
        out.push(HEX[(byte & 0x0f) as usize] as char);
    }
    out
}

/// Decode a chained-in hex hash back to its raw digest.
fn parse_prior_hash(prior_hash: &str) -> HashDigest {
    let bytes = prior_hash.as_bytes();
    assert_eq!(
        bytes.len(),
        DIGEST_LEN * 2,
        "prior hash must be a 64-char hex digest"
    );
    let nibble = |b: u8| -> u8 {
        match b {
            b'0'..=b'9' => b - b'0',
            b'a'..=b'f' => b - b'a' + 10,
            b'A'..=b'F' => b - b'A' + 10,
            _ => panic!("prior hash contains a non-hex character"),
        }
    };
    let mut digest = [0u8; DIGEST_LEN];
    for (i, out) in digest.iter_mut().enumerate() {
        *out = (nibble(bytes[i * 2]) << 4) | nibble(bytes[i * 2 + 1]);
    }
    digest
}

/// Per-page chained hashes over key atoms, seeded from an optional prior hex hash.
pub fn get_hash_str<K: ChildKeyType>(
    atoms: &[K::Atom],
    prior_hash: Option<&str>,
    page_size: usize,
) -> Vec<String> {
    assert!(page_size > 0, "page_size must be positive");
    // An empty prior chains nothing.
    let mut prior = prior_hash
        .filter(|prior| !prior.is_empty())
        .map(parse_prior_hash);
    let mut hash_values = Vec::with_capacity(atoms.len().div_ceil(page_size));
    for page in atoms.chunks(page_size) {
        let digest = hash_page::<K>(page, prior.as_ref());
        hash_values.push(digest_to_hex(&digest));
        prior = Some(digest);
    }
    hash_values
}

/// Per-page chained raw digests, seeded from an optional prior digest.
pub(crate) fn get_hash_digests<K: ChildKeyType>(
    atoms: &[K::Atom],
    prior: Option<&HashDigest>,
    page_size: usize,
) -> Vec<HashDigest> {
    assert!(page_size > 0, "page_size must be positive");
    let mut prior = prior.copied();
    let mut digests = Vec::with_capacity(atoms.len().div_ceil(page_size));
    for page in atoms.chunks(page_size) {
        let digest = hash_page::<K>(page, prior.as_ref());
        digests.push(digest);
        prior = Some(digest);
    }
    digests
}

/// The hash's first 16 hex chars as a signed 64-bit block id for events.
pub fn hash_str_to_int64(hash_str: &str) -> i64 {
    u64::from_str_radix(&hash_str[..16], 16).expect("hash must be a hex digest") as i64
}

/// The raw digest's first eight bytes as the event protocol's signed i64.
pub(crate) fn hash_digest_to_int64(digest: &HashDigest) -> i64 {
    i64::from_be_bytes(digest[..8].try_into().expect("digest has eight bytes"))
}

/// Split a node's hash list at a page boundary; None-safe when never hashed.
pub fn split_node_hash_value(
    hash_values: Option<Vec<String>>,
    split_idx: usize,
    page_size: usize,
) -> (Option<Vec<String>>, Option<Vec<String>>) {
    let Some(mut new_node_hash) = hash_values else {
        return (None, None);
    };
    let child_hash = new_node_hash.split_off(split_idx / page_size);
    // Progressive splits must not retain the pre-split capacity on the head.
    new_node_hash.shrink_to_fit();
    (Some(new_node_hash), Some(child_hash))
}

// Node arena storage.

/// Observer of a tree's issued access ticks and Full device evictions.
pub trait AccessEvents: Send {
    /// A tick range starting at `first_tick` was issued; ticks restart at 1 when the tree resets.
    fn issued(&mut self, first_tick: i64);
    /// A node last accessed at tick `last_access` was evicted from the device (demoted or deleted), freeing `tokens`
    /// Full device tokens (the driver's reclaimable length); replacements, duplicates and reset are not reported.
    fn full_device_release(&mut self, last_access: i64, tokens: usize);
}

/// Owns every `Node`; parent/children/LRU hold `NodeIdx_`s into it, with a freelist
/// and a single root; child edges are keyed by (namespace, page key).
pub struct NodeArena<K: ChildKeyType> {
    /// Node store indexed by `NodeIdx_`; `None` marks a freed slot.
    nodes: Vec<Option<Node<K>>>,
    /// Freed slot ids available for reuse.
    free: Vec<NodeIdx_>,
    /// External handle -> live slot; a freed `NodeId` leaves the map, so a
    /// stale handle can never alias a recycled slot.
    id_map: HashMap<NodeId, NodeIdx_>,
    /// Next external handle; monotonic, never recycled (survives `reset`).
    next_id: NodeId,
    /// The tree's single root; every namespace hangs off it.
    root: NodeIdx_,
    /// Monotonic counter stamped into `Node::last_access_counter`.
    access_counter: i64,
    /// Optional observer of issued ticks and Full device evictions; kept across `reset`.
    pub(crate) access_events: Option<Box<dyn AccessEvents>>,
    /// The component types this tree runs (every root is locked for each).
    component_types: Vec<ComponentType>,
    /// Extra window slots beyond the 3 inline slots (0 for 0/1-window trees).
    num_extra_windows: usize,
    /// Atoms per radix page; children are keyed by their key's first page.
    page_size: usize,
}

impl<K: ChildKeyType> NodeArena<K> {
    /// Build an arena for the given component types and install a fresh root.
    pub fn new(component_types: Vec<ComponentType>, page_size: usize) -> Self {
        let num_extra_windows = component_types
            .iter()
            .map(|ct| ct.idx())
            .max()
            .unwrap_or(0)
            .saturating_sub(NUM_BASE_COMPONENT_TYPES - 1);
        let mut arena = NodeArena {
            nodes: Vec::new(),
            free: Vec::new(),
            id_map: HashMap::new(),
            next_id: 0,
            root: NodeIdx_(0),
            access_counter: 0,
            access_events: None,
            component_types,
            num_extra_windows,
            page_size,
        };
        arena.reset();
        arena
    }

    /// Drop all nodes, then reinstall the root.
    pub fn reset(&mut self) {
        self.nodes.clear();
        self.free.clear();
        // next_id is NOT reset: pre-reset handles must miss, never alias.
        self.id_map.clear();
        self.access_counter = 0;
        self.root = self.alloc_root();
    }

    /// Attach `events` to an untouched, unobserved tree, reporting the root's tick 1 to it first.
    pub(crate) fn set_access_events(&mut self, mut events: Box<dyn AccessEvents>) {
        assert!(
            self.access_events.is_none(),
            "set_access_events: an observer is already attached"
        );
        assert_eq!(
            self.access_counter, 1,
            "set_access_events: the tree must be untouched"
        );
        events.issued(1);
        self.access_events = Some(events);
    }

    /// The live slot for an external handle.
    pub fn resolve(&self, id: NodeId) -> Result<NodeIdx_, NodeAccessError> {
        self.id_map
            .get(&id)
            .copied()
            .ok_or(NodeAccessError { node_id: id })
    }

    /// Mint the next external handle for the slot and index it.
    fn mint_id_(&mut self, idx: NodeIdx_) -> NodeId {
        let id = self.next_id;
        self.next_id += 1;
        self.id_map.insert(id, idx);
        id
    }

    /// Allocate a protected, value-less root: locked (`lock_ref = 1`) for each
    /// component type and never entering a leaf/LRU set.
    pub fn alloc_root(&mut self) -> NodeIdx_ {
        let idx = self.reserve();
        let id = self.mint_id_(idx);
        let tick = self.get_and_bump_access_counter();
        let num_extra = self.num_extra_windows;
        let node = self.nodes[idx.0].insert(Node::new_root_with_extra(id, num_extra));
        node.idx = idx;
        node.last_access_counter = tick;
        node.creation_counter = tick;
        for &ct in &self.component_types {
            node.set_lock_ref_(ValueSlotIdx::device(ct), 1);
        }
        idx
    }

    /// Whether the slot holds a live node.
    pub fn is_allocated(&self, id: NodeIdx_) -> bool {
        self.nodes.get(id.0).is_some_and(Option::is_some)
    }

    /// Every live node id, in slot order.
    pub fn live_ids(&self) -> impl Iterator<Item = NodeIdx_> + '_ {
        self.nodes
            .iter()
            .enumerate()
            .filter_map(|(idx, slot)| slot.as_ref().map(|_| NodeIdx_(idx)))
    }

    /// Chain page hashes from the parent, or seed a new chain with the namespace.
    pub fn compute_node_hash_values(&self, node_id: NodeIdx_, page_size: usize) -> Vec<String> {
        let node = self.node(node_id);
        let parent_hash = node.parent.and_then(|parent_id| {
            let parent = self.node(parent_id);
            if parent.key.atom_len() > 0 {
                parent.get_last_hash_value()
            } else {
                None
            }
        });
        let prior = parent_hash.map(str::to_owned).or_else(|| {
            let namespace = node.namespace.as_ref();
            if namespace == KeyNamespaceRef::default() {
                return None;
            }
            // Match Python's storage_namespace_seed byte for byte.
            let (is_bidir, raw_extra_key) = external_extra_key_namespace(namespace.extra_key);
            let mut hasher = Sha256::new();
            hasher.update(if is_bidir {
                b"sglang-cache-namespace-bidir-v1".as_slice()
            } else {
                b"sglang-cache-namespace-v1".as_slice()
            });
            for part in [raw_extra_key, namespace.cache_salt] {
                match part {
                    None => hasher.update([0u8]),
                    Some(part) => {
                        hasher.update([1u8]);
                        hasher.update((part.len() as u64).to_le_bytes());
                        hasher.update(part.as_bytes());
                    }
                }
            }
            Some(digest_to_hex(&hasher.finalize().into()))
        });
        crate::node::get_hash_str::<K>(node.key.as_ref(), prior.as_deref(), page_size)
    }

    /// The ancestor chain's hash values ending at `node_id`, in root-to-node
    /// order; the walk stops below the nearest never-hashed ancestor.
    pub fn prefix_hash_values(&self, node_id: Option<NodeIdx_>) -> Vec<String> {
        let mut chunks: Vec<&Vec<String>> = Vec::new();
        let mut cursor = node_id;
        while let Some(id) = cursor {
            let node = self.node(id);
            let Some(hash_value) = node.hash_value.as_ref() else {
                break;
            };
            chunks.push(hash_value);
            cursor = node.parent;
        }
        chunks
            .iter()
            .rev()
            .flat_map(|chunk| chunk.iter().cloned())
            .collect()
    }

    /// The node's caller-defined namespace key; None for the default.
    pub fn node_extra_key(&self, node_id: NodeIdx_) -> Option<&str> {
        self.node(node_id).namespace.extra_key()
    }

    /// The node's cache salt; None for an unsalted namespace.
    pub fn node_cache_salt(&self, node_id: NodeIdx_) -> Option<&str> {
        self.node(node_id).namespace.cache_salt()
    }

    /// The tree's single root.
    pub fn root(&self) -> NodeIdx_ {
        self.root
    }

    /// The node's child on the page within the namespace, if any.
    pub fn child_on_page(
        &self,
        id: NodeIdx_,
        extra_key: Option<&str>,
        page: &[K::Atom],
    ) -> Option<NodeIdx_> {
        self.child_on_page_in_namespace(
            id,
            KeyNamespaceRef::new(extra_key, /* cache_salt = */ None),
            page,
        )
    }

    /// The node's child on the page within the full radix namespace, if any.
    pub fn child_on_page_in_namespace(
        &self,
        id: NodeIdx_,
        namespace: KeyNamespaceRef<'_>,
        page: &[K::Atom],
    ) -> Option<NodeIdx_> {
        self.node(id)
            .children
            .get(&ChildEdgeRef::<K> { namespace, page })
            .copied()
    }

    /// The root's child on the key's first page within the namespace, if any.
    pub fn root_child(&self, extra_key: Option<&str>, page: &[K::Atom]) -> Option<NodeIdx_> {
        self.child_on_page(self.root, extra_key, page)
    }

    /// The root's child on the key's first page within the full radix namespace.
    pub fn root_child_in_namespace(
        &self,
        namespace: KeyNamespaceRef<'_>,
        page: &[K::Atom],
    ) -> Option<NodeIdx_> {
        self.child_on_page_in_namespace(self.root, namespace, page)
    }

    /// Whether any root edge files under the namespace.
    pub fn namespace_exists(&self, extra_key: Option<&str>) -> bool {
        self.full_namespace_exists(KeyNamespaceRef::new(
            extra_key, /* cache_salt = */ None,
        ))
    }

    /// Whether any root edge files under the full radix namespace.
    pub fn full_namespace_exists(&self, namespace: KeyNamespaceRef<'_>) -> bool {
        self.node(self.root)
            .children
            .keys()
            .any(|(stored, _)| stored.as_ref() == namespace)
    }

    /// Install `child` under `parent` on its namespaced `map_key`; returns the
    /// displaced child, if any. The key's namespace mirrors the child's.
    pub fn insert_child_edge(
        &mut self,
        parent: NodeIdx_,
        map_key: K,
        child: NodeIdx_,
    ) -> Option<NodeIdx_> {
        let namespace = self.node(child).namespace.clone();
        self.node_mut(parent)
            .children
            .insert((namespace, map_key), child)
    }

    /// Reserve a detached child and attach it under `parent`; `extra_key` names the
    /// namespace for root children (deeper nodes inherit the parent's).
    pub fn alloc_child(
        &mut self,
        parent: NodeIdx_,
        key: K,
        priority: i64,
        extra_key: Option<&str>,
    ) -> Result<NodeIdx_, TreeCoreRuntimeError> {
        self.alloc_child_in_namespace(
            parent,
            key,
            priority,
            KeyNamespaceRef::new(extra_key, /* cache_salt = */ None),
        )
    }

    /// Reserve and attach a child in the full radix namespace.
    pub fn alloc_child_in_namespace(
        &mut self,
        parent: NodeIdx_,
        key: K,
        priority: i64,
        namespace: KeyNamespaceRef<'_>,
    ) -> Result<NodeIdx_, TreeCoreRuntimeError> {
        // Validate the parent and attach the child before committing a slot, so a
        // rejected add reserves nothing.
        let size = self.nodes.len();
        match self.nodes.get(parent.0) {
            None => return Err(TreeCoreRuntimeError::NodeAccessOutOfBound { id: parent, size }),
            Some(None) => return Err(TreeCoreRuntimeError::ParentNotAllocated { id: parent }),
            Some(Some(_)) => {}
        }
        let idx = self
            .free
            .last()
            .copied()
            .unwrap_or(NodeIdx_(self.nodes.len()));
        let mut child_node =
            Node::new_child_with_extra(self.next_id, key, priority, self.num_extra_windows);
        child_node.idx = idx;
        let tick = self.get_and_bump_access_counter();
        child_node.last_access_counter = tick;
        child_node.creation_counter = tick;
        let page_size = self.page_size;
        // Root children adopt the op namespace; deeper nodes inherit the parent's.
        child_node.namespace = if parent == self.root {
            namespace.to_owned()
        } else {
            self.node(parent).namespace.clone()
        };
        self.node_mut(parent)
            .attach_child(&mut child_node, page_size)?;
        match self.free.pop() {
            Some(popped) => {
                // The freed slot we peeked is still the freelist head and still free.
                assert_eq!(popped, idx, "freelist head changed between peek and pop");
                assert!(
                    self.nodes[idx.0].is_none(),
                    "freelist popped a live slot {idx} (freelist corruption)"
                );
                self.nodes[idx.0] = Some(child_node);
            }
            None => self.nodes.push(Some(child_node)),
        }
        self.mint_id_(idx);
        Ok(idx)
    }

    /// Allocate a detached node (empty key, no parent) for the tree to wire in.
    pub fn alloc_detached(&mut self, priority: i64) -> NodeIdx_ {
        let idx = self.reserve();
        let id = self.mint_id_(idx);
        let tick = self.get_and_bump_access_counter();
        let num_extra = self.num_extra_windows;
        let node = self.nodes[idx.0].insert(Node::new_child_with_extra(
            id,
            K::default(),
            priority,
            num_extra,
        ));
        node.idx = idx;
        node.last_access_counter = tick;
        node.creation_counter = tick;
        idx
    }

    /// Reserve an empty slot (reusing a freed one when available), returning its id.
    fn reserve(&mut self) -> NodeIdx_ {
        match self.free.pop() {
            Some(idx) => {
                assert!(
                    self.nodes[idx.0].is_none(),
                    "freelist popped a live slot {idx} (freelist corruption)"
                );
                idx
            }
            None => {
                self.nodes.push(None);
                NodeIdx_(self.nodes.len() - 1)
            }
        }
    }

    /// Detach a leaf from its parent and return its slot to the freelist.
    pub fn free_leaf(&mut self, id: NodeIdx_) -> Result<(), TreeCoreRuntimeError> {
        let size = self.nodes.len();
        // Validate and take the leaf out in one step.
        let mut child_node = match self.nodes.get_mut(id.0) {
            None => return Err(TreeCoreRuntimeError::NodeAccessOutOfBound { id, size }),
            Some(None) => return Err(TreeCoreRuntimeError::NodeDoubleFree { id }),
            Some(Some(node)) if node.is_root() => {
                return Err(TreeCoreRuntimeError::RootNotFreeable { id });
            }
            Some(Some(node)) if !node.is_leaf() => {
                return Err(TreeCoreRuntimeError::FreeNonLeafNode {
                    id,
                    num_children: node.children.len(),
                });
            }
            Some(slot) => slot.take().expect("validated non-root leaf"),
        };
        // A validated non-root leaf always has a parent to unlink from.
        let parent = child_node.parent();
        let page_size = self.page_size;
        let parent_node = self.node_mut(parent);
        child_node.detach_from_parent(parent_node, page_size);
        self.id_map.remove(&child_node.id);
        self.free.push(id);
        Ok(())
    }

    /// Number of live nodes.
    pub fn len(&self) -> usize {
        self.nodes.len() - self.free.len()
    }

    /// Shared access to a live node; panics on a dead or out-of-range id.
    #[track_caller]
    pub fn node(&self, id: NodeIdx_) -> &Node<K> {
        let size = self.nodes.len();
        self.nodes
            .get(id.0)
            .unwrap_or_else(|| panic!("node access out of bounds: id {id} not in [0, {size})"))
            .as_ref()
            .unwrap_or_else(|| panic!("node {id} is not allocated"))
    }

    /// Mutable access to a live node; panics on a dead or out-of-range id.
    #[track_caller]
    pub fn node_mut(&mut self, id: NodeIdx_) -> &mut Node<K> {
        let size = self.nodes.len();
        self.nodes
            .get_mut(id.0)
            .unwrap_or_else(|| panic!("node access out of bounds: id {id} not in [0, {size})"))
            .as_mut()
            .unwrap_or_else(|| panic!("node {id} is not allocated"))
    }

    /// The node's device value for the component; panics if unset.
    pub fn device_value(&self, id: NodeIdx_, component_type: ComponentType) -> &Tensor {
        self.node(id).device_value(component_type)
    }

    /// The node's device value for the component, or None when unset.
    pub fn try_device_value(&self, id: NodeIdx_, component_type: ComponentType) -> Option<&Tensor> {
        self.node(id).try_device_value(component_type)
    }

    /// Whether the node holds the component's device value.
    pub fn has_device_value(&self, id: NodeIdx_, component_type: ComponentType) -> bool {
        self.node(id).has_device_value(component_type)
    }

    /// Logical length of the node's stored device-index tensor, or 0 when absent.
    pub fn device_value_len(&self, id: NodeIdx_, component_type: ComponentType) -> usize {
        self.node(id).device_value_len(component_type)
    }

    /// Set the node's device value for the component; panics if already set.
    pub fn set_device_value(&mut self, id: NodeIdx_, component_type: ComponentType, value: Tensor) {
        self.node_mut(id).set_device_value(component_type, value);
    }

    /// Take the node's device value for the component; panics if unset.
    pub fn take_device_value(&mut self, id: NodeIdx_, component_type: ComponentType) -> Tensor {
        self.node_mut(id).take_device_value(component_type)
    }

    /// The node's device lock refcount for the component.
    pub fn device_lock_ref(&self, id: NodeIdx_, component_type: ComponentType) -> u32 {
        self.node(id).device_lock_ref(component_type)
    }

    /// The node's host value for the component; panics if unset.
    pub fn host_value(&self, id: NodeIdx_, component_type: ComponentType) -> &Tensor {
        self.node(id).host_value(component_type)
    }

    /// Whether the node holds the component's host value.
    pub fn has_host_value(&self, id: NodeIdx_, component_type: ComponentType) -> bool {
        self.node(id).has_host_value(component_type)
    }

    /// The node's host value length for the component, or 0 when value-less.
    pub fn host_value_len(&self, id: NodeIdx_, component_type: ComponentType) -> usize {
        self.node(id).host_value_len(component_type)
    }

    /// Set the node's host value for the component; panics if already set.
    pub fn set_host_value(&mut self, id: NodeIdx_, component_type: ComponentType, value: Tensor) {
        self.node_mut(id).set_host_value(component_type, value);
    }

    /// Take the node's host value for the component; panics if unset.
    pub fn take_host_value(&mut self, id: NodeIdx_, component_type: ComponentType) -> Tensor {
        self.node_mut(id).take_host_value(component_type)
    }

    /// The node's host lock refcount for the component.
    pub fn host_lock_ref(&self, id: NodeIdx_, component_type: ComponentType) -> u32 {
        self.node(id).host_lock_ref(component_type)
    }

    /// Bump the node's device lock refcount for the component.
    pub fn inc_device_lock_ref(&mut self, id: NodeIdx_, component_type: ComponentType) {
        self.node_mut(id).inc_device_lock_ref(component_type);
    }

    /// Drop the node's device lock refcount for the component; panics when unlocked.
    pub fn dec_device_lock_ref(&mut self, id: NodeIdx_, component_type: ComponentType) {
        self.node_mut(id).dec_device_lock_ref(component_type);
    }

    /// Bump the node's host lock refcount for the component.
    pub fn inc_host_lock_ref(&mut self, id: NodeIdx_, component_type: ComponentType) {
        self.node_mut(id).inc_host_lock_ref(component_type);
    }

    /// Mutable access to a live parent/child pair at once. Internal-only accessor:
    /// panics on a dead id or when `child_node_id` is not a child of `parent_node_id`.
    #[track_caller]
    pub fn node_pair_mut(
        &mut self,
        parent_node_id: NodeIdx_,
        child_node_id: NodeIdx_,
    ) -> (&mut Node<K>, &mut Node<K>) {
        assert_ne!(
            parent_node_id, child_node_id,
            "node_pair_mut: distinct nodes required, got {parent_node_id} twice"
        );
        let size = self.nodes.len();
        assert!(
            parent_node_id.0 < size && child_node_id.0 < size,
            "node_pair_mut: id out of bounds ({parent_node_id}, {child_node_id}) vs size {size}"
        );
        let [parent_slot, child_slot] = self
            .nodes
            .get_disjoint_mut([parent_node_id.0, child_node_id.0])
            .expect("distinct in-bounds indices");
        let parent_node = parent_slot.as_mut().expect("live node");
        let child_node = child_slot.as_mut().expect("live node");
        assert_eq!(
            child_node.try_parent(),
            Some(parent_node_id),
            "node_pair_mut: node {child_node_id} is not a child of {parent_node_id}"
        );
        (parent_node, child_node)
    }

    /// Advance the access counter by `delta` ticks and return the newest one,
    /// reserving the whole range for the caller to assign.
    pub fn get_and_batch_bump_access_counter(&mut self, delta: i64) -> i64 {
        assert!(
            delta > 0,
            "get_and_batch_bump_access_counter: delta {delta} must be positive"
        );
        if let Some(events) = &mut self.access_events {
            events.issued(self.access_counter + 1);
        }
        self.access_counter += delta;
        self.access_counter
    }

    /// Bump the access counter and return the new tick (for stamping `last_access_counter`).
    pub fn get_and_bump_access_counter(&mut self) -> i64 {
        self.get_and_batch_bump_access_counter(1)
    }
}

// Shared node membership for eviction leaves and Full host duplicates.

/// An insertion-ordered set of arena slots. Full host duplicate reclamation
/// consumes this order directly; leaf eviction ranks members in a policy heap.
/// Links are indexed by arena slot: membership/removal are O(1), insertion is
/// amortized O(1), and iteration visits only current members.
pub struct NodeSet {
    /// Per arena slot: `Some((previous, next))` in insertion order, or `None` if absent.
    /// `END` marks a missing neighbor at either end.
    links: Vec<Option<(NodeIdx_, NodeIdx_)>>,
    /// First member in insertion order, or `END` when empty.
    head: NodeIdx_,
    /// Last member in insertion order; new members append here. `END` when empty.
    tail: NodeIdx_,
    /// Number of current members, excluding absent slots in `links`.
    len: usize,
}

impl Default for NodeSet {
    fn default() -> Self {
        Self::new()
    }
}

impl NodeSet {
    const END: NodeIdx_ = NodeIdx_(usize::MAX);

    pub fn new() -> Self {
        Self {
            links: Vec::new(),
            head: Self::END,
            tail: Self::END,
            len: 0,
        }
    }

    pub fn contains(&self, node_id: NodeIdx_) -> bool {
        self.links.get(node_id.0).is_some_and(Option::is_some)
    }

    /// Existing membership keeps its position; a removed/reinserted slot is
    /// appended, matching assignment to Python's insertion-ordered dict.
    pub fn add(&mut self, node_id: NodeIdx_) {
        assert_ne!(
            node_id,
            Self::END,
            "node slot is reserved for the set sentinel"
        );
        if node_id.0 >= self.links.len() {
            self.links.resize(node_id.0 + 1, None);
        }
        if self.links[node_id.0].is_some() {
            return;
        }
        self.links[node_id.0] = Some((self.tail, Self::END));
        if self.tail == Self::END {
            self.head = node_id;
        } else {
            self.links[self.tail.0].as_mut().unwrap().1 = node_id;
        }
        self.tail = node_id;
        self.len += 1;
    }

    pub fn discard(&mut self, node_id: NodeIdx_) {
        let Some((prev, next)) = self.links.get_mut(node_id.0).and_then(Option::take) else {
            return;
        };
        if prev == Self::END {
            self.head = next;
        } else {
            self.links[prev.0].as_mut().unwrap().1 = next;
        }
        if next == Self::END {
            self.tail = prev;
        } else {
            self.links[next.0].as_mut().unwrap().0 = prev;
        }
        self.len -= 1;
    }

    /// Visit members from `head` to `tail` by following each entry's `next` link.
    pub fn iter(&self) -> impl ExactSizeIterator<Item = NodeIdx_> + '_ {
        // Keep an exact size hint so eviction heaps can reserve once.
        NodeSetIter {
            links: &self.links,
            current: self.head,
            remaining: self.len,
        }
    }

    // Test-only conveniences: production callers use add/discard/contains/iter.
    #[cfg(test)]
    pub fn len(&self) -> usize {
        self.len
    }

    #[cfg(test)]
    pub fn is_empty(&self) -> bool {
        self.head == Self::END
    }
}

struct NodeSetIter<'a> {
    links: &'a [Option<(NodeIdx_, NodeIdx_)>],
    current: NodeIdx_,
    remaining: usize,
}

impl Iterator for NodeSetIter<'_> {
    type Item = NodeIdx_;

    fn next(&mut self) -> Option<Self::Item> {
        if self.remaining == 0 {
            return None;
        }
        let node_id = self.current;
        self.current = self.links[node_id.0].unwrap().1;
        self.remaining -= 1;
        Some(node_id)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.remaining, Some(self.remaining))
    }
}

impl ExactSizeIterator for NodeSetIter<'_> {}

#[cfg(test)]
#[path = "tests/node.rs"]
mod tests;
