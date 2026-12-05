use crate::cache_action::{
    BackupKV, FreeDeviceKV, RecoverSwaWithLockedFull, SwaRebuild, UpdatePendingBackupOnNodeSplit,
};
use std::sync::Mutex;

use tch::{Device, Tensor};

use super::*;
use crate::components::{ComponentSet, FULL, Family, MAMBA, SWA, native_family};
use crate::node::{NodeAccessError, ValueSlotIdx};
use crate::test_utils::{accumulate_step, action_kinds, expect_action, matched_device_indices};

fn core() -> UnifiedTreeCore<Vec<i64>> {
    UnifiedTreeCore::new(CacheInitParams::default(), vec![FULL])
}

#[test]
fn child_helpers_inherit_parent_cache_identity_and_request_metadata() {
    let mut tc = core();
    let root = tc.arena.root();
    let namespace = KeyNamespaceRef::new(Some("adapter-a"), Some("engine-a"))
        .with_request_cache_salt(Some("caller-a"));
    let parent = tc.add_new_node_in_namespace_(
        root,
        vec![1, 2],
        &Tensor::from_slice(&[1i64, 2]),
        0,
        namespace,
        None,
    );
    let child = tc.add_new_node_(parent, vec![3, 4], &Tensor::from_slice(&[3i64, 4]), 0, None);
    let detached = tc.new_node_(vec![5, 6], parent, 0, 0, None, None);
    for id in [child, detached] {
        assert_eq!(tc.arena.node(id).namespace, tc.arena.node(parent).namespace);
        assert_eq!(
            tc.arena.node(id).namespace.request_cache_salt().as_deref(),
            Some("caller-a")
        );
        assert!(Arc::ptr_eq(
            &tc.arena.node(id).namespace.cache_salt_arc().unwrap(),
            &tc.arena.node(parent).namespace.cache_salt_arc().unwrap(),
        ));
    }
    let matched = tc.match_prefix(&match_params_in_namespace(
        &vec![1, 2, 3, 4],
        Some("adapter-a"),
        Some("engine-a"),
    ));
    assert_eq!(matched.device_prefix_len, 4);
}

fn add_leaf<K: ChildKeyType>(core: &mut UnifiedTreeCore<K>, parent: NodeIdx_, key: K) -> NodeIdx_ {
    let values = Tensor::arange(key.atom_len() as i64, (Kind::Int64, Device::Cpu));
    core.add_new_node_(parent, key, &values, 0, None)
}

#[test]
fn component_size_adjustment_tracks_changed_backing_through_locks_and_eviction() {
    let mut core = core();
    let root = core.arena.root();
    let node = add_leaf(&mut core, root, vec![1, 2, 3, 4]);
    let id = core.arena.node(node).id;
    // Resize key and backing together, keeping the same child edge.
    let _ = core.arena.take_device_value(node, FULL);
    core.arena.node_mut(node).key = vec![1, 2, 3, 4, 5];
    core.arena
        .set_device_value(node, FULL, Tensor::from_slice(&[10i64, 11, 12, 13, 14]));
    core.adjust_component_size(id, FULL, 1).unwrap();
    assert_eq!(core.evictable_size_(FULL), 5);
    assert_eq!(core.protected_size_(FULL), 0);
    core.sanity_check(&[], &[]);

    let receipt = core.inc_lock_ref(id, ComponentSet::EMPTY).unwrap();
    assert_eq!(core.evictable_size_(FULL), 0);
    assert_eq!(core.protected_size_(FULL), 5);

    let _ = core.arena.take_device_value(node, FULL);
    core.arena.node_mut(node).key = vec![1, 2, 3, 4];
    core.arena
        .set_device_value(node, FULL, Tensor::from_slice(&[20i64, 21, 22, 23]));
    core.adjust_component_size(id, FULL, -1).unwrap();
    assert_eq!(core.protected_size_(FULL), 4);
    core.sanity_check(&[], &[]);

    core.dec_lock_ref(id, &receipt.to_dec_params(), false)
        .unwrap();
    assert_eq!(core.evictable_size_(FULL), 4);
    assert_eq!(core.protected_size_(FULL), 0);
    let (_, evicted) = core.evict_device_leaf(id, false).unwrap();
    assert_eq!(evicted.tracker[&FULL], 4);
    assert!(evicted.device_frees[&FULL][0].equal(&Tensor::from_slice(&[20i64, 21, 22, 23])));
    assert_eq!(core.evictable_size_(FULL), 0);
    core.sanity_check(&[], &[]);
}

#[test]
fn component_size_adjustment_errors_preserve_both_ledgers() {
    let mut core = core();
    let root = core.arena.root();
    let node = add_leaf(&mut core, root, vec![1, 2, 3, 4]);
    let id = core.arena.node(node).id;
    for protected in [false, true] {
        let receipt = protected.then(|| core.inc_lock_ref(id, ComponentSet::EMPTY).unwrap());
        let before = (core.evictable_size_(FULL), core.protected_size_(FULL));
        for delta in [-5, i64::MIN] {
            assert!(matches!(
                core.adjust_component_size(id, FULL, delta),
                Err(TreeCoreRuntimeError::InvalidComponentSizeDelta {
                    current: 4,
                    protected: actual,
                    ..
                }) if actual == protected
            ));
            assert_eq!(
                (core.evictable_size_(FULL), core.protected_size_(FULL)),
                before
            );
        }
        let state = core.component_state_mut(FULL);
        if protected {
            state.protected_size = usize::MAX;
        } else {
            state.evictable_size = usize::MAX;
        }
        assert!(matches!(
            core.adjust_component_size(id, FULL, 1),
            Err(TreeCoreRuntimeError::InvalidComponentSizeDelta { .. })
        ));
        assert_eq!(
            (core.evictable_size_(FULL), core.protected_size_(FULL)),
            if protected {
                (0, usize::MAX)
            } else {
                (usize::MAX, 0)
            }
        );
        let state = core.component_state_mut(FULL);
        state.evictable_size = before.0;
        state.protected_size = before.1;
        if let Some(receipt) = receipt {
            core.dec_lock_ref(id, &receipt.to_dec_params(), false)
                .unwrap();
        }
    }
    assert!(matches!(
        core.adjust_component_size(id, SWA, 0),
        Err(TreeCoreRuntimeError::ComponentNotEnabled {
            component_type: SWA
        })
    ));
    assert!(matches!(
        core.adjust_component_size(usize::MAX, FULL, 0),
        Err(TreeCoreRuntimeError::NodeAccess(_))
    ));
    assert_eq!(
        (core.evictable_size_(FULL), core.protected_size_(FULL)),
        (4, 0)
    );
    core.sanity_check(&[], &[]);

    core.evict_device_leaf(id, false).unwrap();
    assert!(matches!(
        core.adjust_component_size(id, FULL, 0),
        Err(TreeCoreRuntimeError::NodeAccess(_))
    ));
}

#[test]
fn component_size_adjustment_ignores_valid_roots_and_device_tombstones() {
    let mut core = core();
    core.set_hicache_enabled();
    let root = core.arena.root();
    let root_id = core.arena.node(root).id;
    let node = add_leaf(&mut core, root, vec![1, 2]);
    let id = core.arena.node(node).id;
    core.commit_backup(id, Tensor::from_slice(&[20i64, 21]), HashMap::new())
        .unwrap();
    core.demote(id).unwrap();
    for id in [root_id, id] {
        for delta in [i64::MIN, 0, i64::MAX] {
            core.adjust_component_size(id, FULL, delta).unwrap();
        }
        assert!(matches!(
            core.adjust_component_size(id, SWA, 0),
            Err(TreeCoreRuntimeError::ComponentNotEnabled { .. })
        ));
    }
    assert_eq!(
        (core.evictable_size_(FULL), core.protected_size_(FULL)),
        (0, 0)
    );
    core.sanity_check(&[], &[]);
}

fn assert_path_info<K: ChildKeyType>() {
    let mut core = UnifiedTreeCore::<K>::new(CacheInitParams::default(), vec![FULL]);
    core.set_hicache_enabled();
    let root = core.arena.root();
    let root_id = core.arena.node(root).id;
    let key = K::key_from(std::borrow::Cow::Owned(vec![1, 2, 3, 4, 5, 6, 7])).into_owned();
    let total = key.atom_len();
    let tail = add_leaf(&mut core, root, key);
    let (head, action) = core.split_node_(tail, 2);
    assert!(action.is_none());
    let other_key = K::key_from(std::borrow::Cow::Owned(vec![20, 21, 22])).into_owned();
    let other_len = other_key.atom_len();
    let other = add_leaf(&mut core, root, other_key);
    let head_id = core.arena.node(head).id;
    let tail_id = core.arena.node(tail).id;
    let other_id = core.arena.node(other).id;
    let full_path = vec![
        TreePathNodeInfo {
            node_id: head_id,
            parent_id: root_id,
            path_start: 0,
            path_end: 2,
            full_value_len: Some(2),
            num_children: 1,
        },
        TreePathNodeInfo {
            node_id: tail_id,
            parent_id: head_id,
            path_start: 2,
            path_end: total,
            full_value_len: Some(total - 2),
            num_children: 0,
        },
    ];
    let snapshot = core
        .collect_path_info(&[tail_id, root_id, other_id, tail_id])
        .unwrap();
    assert_eq!(
        snapshot,
        vec![
            full_path.clone(),
            vec![],
            vec![TreePathNodeInfo {
                node_id: other_id,
                parent_id: root_id,
                path_start: 0,
                path_end: other_len,
                full_value_len: Some(other_len),
                num_children: 0,
            }],
            full_path.clone(),
        ]
    );
    assert!(core.collect_path_info(&[]).unwrap().is_empty());

    let branch_key = K::key_from(std::borrow::Cow::Owned(vec![40, 41, 42])).into_owned();
    let branch = add_leaf(&mut core, head, branch_key);
    let branch_id = core.arena.node(branch).id;
    let branched = core.collect_path_info(&[tail_id, branch_id]).unwrap();
    for path in &branched {
        assert_eq!(path[0].num_children, 2);
        assert_eq!(path[1].num_children, 0);
    }
    assert_eq!(snapshot[0], full_path); // Child counts are snapshots too.
    core.evict_device_leaf(branch_id, false).unwrap();
    assert_eq!(core.collect_path_info(&[tail_id]).unwrap()[0], full_path);

    core.commit_backup(head_id, Tensor::from_slice(&[30i64, 31]), HashMap::new())
        .unwrap();
    core.commit_backup(
        tail_id,
        Tensor::arange((total - 2) as i64, (Kind::Int64, Device::Cpu)),
        HashMap::new(),
    )
    .unwrap();
    core.demote(tail_id).unwrap();
    core.demote(head_id).unwrap();
    let tombstone_path = core.collect_path_info(&[tail_id]).unwrap();
    assert_eq!(
        tombstone_path[0][0],
        TreePathNodeInfo {
            full_value_len: None,
            ..full_path[0]
        }
    );
    assert_eq!(
        tombstone_path[0][1],
        TreePathNodeInfo {
            full_value_len: None,
            ..full_path[1]
        }
    );
    assert_eq!(snapshot[0], full_path); // Earlier snapshot stays unchanged.
    assert!(matches!(
        core.collect_path_info(&[tail_id, usize::MAX, other_id]),
        Err(TreeCoreRuntimeError::NodeAccess(_))
    ));
    core.sanity_check(&[], &[]);

    core.reset();
    assert!(matches!(
        core.collect_path_info(&[tail_id]),
        Err(TreeCoreRuntimeError::NodeAccess(_))
    ));
    assert_eq!(snapshot[0], full_path);
}

#[test]
fn path_info_plain_keys() {
    assert_path_info::<Vec<i64>>();
}

#[test]
fn path_info_bigram_keys_use_normalized_atoms() {
    assert_path_info::<Vec<(i64, i64)>>();
}

// Records every refresh_lru dispatch; unrelated hooks stay unimplemented.
#[derive(Default)]
struct RecordingComponentForTest {
    refreshes: Mutex<Vec<(LRURefreshPhase, NodeIdx_)>>,
    host_eviction_calls: Mutex<Vec<(&'static str, usize)>>,
}

impl TreeComponent<Vec<i64>> for RecordingComponentForTest {
    fn component_type(&self) -> ComponentType {
        SWA
    }

    fn family(&self) -> Family {
        native_family(self.component_type())
    }

    fn refresh_lru(
        &self,
        _tree_core: &mut UnifiedTreeCore<Vec<i64>>,
        phase: LRURefreshPhase,
        node_id: NodeIdx_,
    ) {
        self.refreshes.lock().unwrap().push((phase, node_id));
    }

    fn create_match_validator(
        &self,
        _tree_core: &UnifiedTreeCore<Vec<i64>>,
        _match_device_only: bool,
    ) -> Box<dyn FnMut(&UnifiedTreeCore<Vec<i64>>, NodeIdx_) -> bool> {
        Box::new(|_, _| true)
    }

    fn redistribute_on_node_split(
        &self,
        _tree_core: &mut UnifiedTreeCore<Vec<i64>>,
        _new_parent_id: NodeIdx_,
        _child_id: NodeIdx_,
    ) {
    }

    fn evict_component(
        &self,
        _tree_core: &mut UnifiedTreeCore<Vec<i64>>,
        _node_id: NodeIdx_,
        _device_frees: &mut HashMap<ComponentType, Vec<Tensor>>,
        _host_frees: &mut HashMap<ComponentType, Vec<Tensor>>,
        _cache_actions: &mut CacheActions,
        _target: EvictLayer,
    ) -> (usize, usize) {
        unimplemented!()
    }

    fn evict_device_start(&self, _tree_core: &mut UnifiedTreeCore<Vec<i64>>, _request_cnt: usize) {
        unimplemented!()
    }

    fn evict_device_next_node(
        &self,
        _tree_core: &mut UnifiedTreeCore<Vec<i64>>,
        _tracker: &mut HashMap<ComponentType, usize>,
        _device_frees: &mut HashMap<ComponentType, Vec<Tensor>>,
        _host_frees: &mut HashMap<ComponentType, Vec<Tensor>>,
        _cache_actions: &mut CacheActions,
    ) -> Option<NodeIdx_> {
        unimplemented!()
    }

    fn evict_device_end(&self, _tree_core: &mut UnifiedTreeCore<Vec<i64>>) {
        unimplemented!()
    }

    fn acquire_component_lock(
        &self,
        _tree_core: &mut UnifiedTreeCore<Vec<i64>>,
        _node_id: NodeIdx_,
        _result: IncLockRefResult,
        _lock_host: bool,
    ) -> IncLockRefResult {
        unimplemented!()
    }

    fn release_component_lock(
        &self,
        _tree_core: &mut UnifiedTreeCore<Vec<i64>>,
        _node_id: NodeIdx_,
        _params: &DecLockRefParams,
        _lock_host: bool,
    ) {
        unimplemented!()
    }

    fn reclaim_coexisting_host_values(
        &self,
        _tree_core: &mut UnifiedTreeCore<Vec<i64>>,
        _num_tokens: usize,
        tracker: &mut HashMap<ComponentType, usize>,
        _device_frees: &mut HashMap<ComponentType, Vec<Tensor>>,
        _host_frees: &mut HashMap<ComponentType, Vec<Tensor>>,
        _cache_actions: &mut CacheActions,
    ) {
        let tracked = tracker[&SWA];
        self.host_eviction_calls
            .lock()
            .unwrap()
            .push(("reclaim", tracked));
        tracker.insert(SWA, tracked + 2);
    }

    fn drive_host_eviction(
        &self,
        _tree_core: &mut UnifiedTreeCore<Vec<i64>>,
        _num_tokens: usize,
        tracker: &mut HashMap<ComponentType, usize>,
        _device_frees: &mut HashMap<ComponentType, Vec<Tensor>>,
        _host_frees: &mut HashMap<ComponentType, Vec<Tensor>>,
        _cache_actions: &mut CacheActions,
    ) {
        let tracked = tracker[&SWA];
        self.host_eviction_calls
            .lock()
            .unwrap()
            .push(("drive", tracked));
        tracker.insert(SWA, tracked + 3);
    }
}

// Counts every match-validator invocation; unrelated hooks stay unimplemented.
#[derive(Default)]
struct CountingComponentForTest {
    validator_calls: Arc<Mutex<usize>>,
}

impl TreeComponent<Vec<i64>> for CountingComponentForTest {
    fn component_type(&self) -> ComponentType {
        SWA
    }

    fn family(&self) -> Family {
        native_family(self.component_type())
    }

    fn refresh_lru(
        &self,
        _tree_core: &mut UnifiedTreeCore<Vec<i64>>,
        _phase: LRURefreshPhase,
        _node_id: NodeIdx_,
    ) {
    }

    fn create_match_validator(
        &self,
        _tree_core: &UnifiedTreeCore<Vec<i64>>,
        _match_device_only: bool,
    ) -> Box<dyn FnMut(&UnifiedTreeCore<Vec<i64>>, NodeIdx_) -> bool> {
        let calls = Arc::clone(&self.validator_calls);
        Box::new(move |_, _| {
            *calls.lock().unwrap() += 1;
            true
        })
    }

    fn redistribute_on_node_split(
        &self,
        _tree_core: &mut UnifiedTreeCore<Vec<i64>>,
        _new_parent_id: NodeIdx_,
        _child_id: NodeIdx_,
    ) {
        unimplemented!()
    }

    fn evict_component(
        &self,
        _tree_core: &mut UnifiedTreeCore<Vec<i64>>,
        _node_id: NodeIdx_,
        _device_frees: &mut HashMap<ComponentType, Vec<Tensor>>,
        _host_frees: &mut HashMap<ComponentType, Vec<Tensor>>,
        _cache_actions: &mut CacheActions,
        _target: EvictLayer,
    ) -> (usize, usize) {
        unimplemented!()
    }

    fn evict_device_start(&self, _tree_core: &mut UnifiedTreeCore<Vec<i64>>, _request_cnt: usize) {
        unimplemented!()
    }

    fn evict_device_next_node(
        &self,
        _tree_core: &mut UnifiedTreeCore<Vec<i64>>,
        _tracker: &mut HashMap<ComponentType, usize>,
        _device_frees: &mut HashMap<ComponentType, Vec<Tensor>>,
        _host_frees: &mut HashMap<ComponentType, Vec<Tensor>>,
        _cache_actions: &mut CacheActions,
    ) -> Option<NodeIdx_> {
        unimplemented!()
    }

    fn evict_device_end(&self, _tree_core: &mut UnifiedTreeCore<Vec<i64>>) {
        unimplemented!()
    }

    fn acquire_component_lock(
        &self,
        _tree_core: &mut UnifiedTreeCore<Vec<i64>>,
        _node_id: NodeIdx_,
        _result: IncLockRefResult,
        _lock_host: bool,
    ) -> IncLockRefResult {
        unimplemented!()
    }

    fn release_component_lock(
        &self,
        _tree_core: &mut UnifiedTreeCore<Vec<i64>>,
        _node_id: NodeIdx_,
        _params: &DecLockRefParams,
        _lock_host: bool,
    ) {
        unimplemented!()
    }
}

// Swa-flavored stub driver: any dispatched call panics as unimplemented.
// A Mamba-slot double with internal priority 0; its release panics so a
// test can pin that dec_swa_lock_only dispatches lower-priority releases.
struct LowPriorityComponentForTest;

impl TreeComponent<Vec<i64>> for LowPriorityComponentForTest {
    fn component_type(&self) -> ComponentType {
        MAMBA
    }

    fn family(&self) -> Family {
        native_family(self.component_type())
    }

    fn eviction_priority(&self, _is_leaf: bool) -> i64 {
        0
    }

    fn create_match_validator(
        &self,
        _tree_core: &UnifiedTreeCore<Vec<i64>>,
        _match_device_only: bool,
    ) -> Box<dyn FnMut(&UnifiedTreeCore<Vec<i64>>, NodeIdx_) -> bool> {
        unimplemented!()
    }

    fn redistribute_on_node_split(
        &self,
        _tree_core: &mut UnifiedTreeCore<Vec<i64>>,
        _new_parent_id: NodeIdx_,
        _child_id: NodeIdx_,
    ) {
    }

    fn evict_component(
        &self,
        _tree_core: &mut UnifiedTreeCore<Vec<i64>>,
        _node_id: NodeIdx_,
        _device_frees: &mut HashMap<ComponentType, Vec<Tensor>>,
        _host_frees: &mut HashMap<ComponentType, Vec<Tensor>>,
        _cache_actions: &mut CacheActions,
        _target: EvictLayer,
    ) -> (usize, usize) {
        unimplemented!()
    }

    fn evict_device_start(&self, _tree_core: &mut UnifiedTreeCore<Vec<i64>>, _request_cnt: usize) {
        unimplemented!()
    }

    fn evict_device_next_node(
        &self,
        _tree_core: &mut UnifiedTreeCore<Vec<i64>>,
        _tracker: &mut HashMap<ComponentType, usize>,
        _device_frees: &mut HashMap<ComponentType, Vec<Tensor>>,
        _host_frees: &mut HashMap<ComponentType, Vec<Tensor>>,
        _cache_actions: &mut CacheActions,
    ) -> Option<NodeIdx_> {
        unimplemented!()
    }

    fn evict_device_end(&self, _tree_core: &mut UnifiedTreeCore<Vec<i64>>) {
        unimplemented!()
    }

    fn acquire_component_lock(
        &self,
        _tree_core: &mut UnifiedTreeCore<Vec<i64>>,
        _node_id: NodeIdx_,
        _result: IncLockRefResult,
        _lock_host: bool,
    ) -> IncLockRefResult {
        unimplemented!()
    }

    fn release_component_lock(
        &self,
        _tree_core: &mut UnifiedTreeCore<Vec<i64>>,
        _node_id: NodeIdx_,
        params: &DecLockRefParams,
        lock_host: bool,
    ) {
        assert!(!lock_host);
        assert!(params.component_lock_uuids[&(SWA.idx() as u8)].is_some());
        panic!("low-priority release dispatched");
    }
}

struct SwaComponentForTest;

impl TreeComponent<Vec<i64>> for SwaComponentForTest {
    fn component_type(&self) -> ComponentType {
        SWA
    }

    fn family(&self) -> Family {
        native_family(self.component_type())
    }

    fn create_match_validator(
        &self,
        _tree_core: &UnifiedTreeCore<Vec<i64>>,
        _match_device_only: bool,
    ) -> Box<dyn FnMut(&UnifiedTreeCore<Vec<i64>>, NodeIdx_) -> bool> {
        unimplemented!()
    }

    fn redistribute_on_node_split(
        &self,
        _tree_core: &mut UnifiedTreeCore<Vec<i64>>,
        _new_parent_id: NodeIdx_,
        _child_id: NodeIdx_,
    ) {
    }

    fn evict_component(
        &self,
        _tree_core: &mut UnifiedTreeCore<Vec<i64>>,
        _node_id: NodeIdx_,
        _device_frees: &mut HashMap<ComponentType, Vec<Tensor>>,
        _host_frees: &mut HashMap<ComponentType, Vec<Tensor>>,
        _cache_actions: &mut CacheActions,
        _target: EvictLayer,
    ) -> (usize, usize) {
        unimplemented!()
    }

    fn evict_device_start(&self, _tree_core: &mut UnifiedTreeCore<Vec<i64>>, _request_cnt: usize) {
        unimplemented!()
    }

    fn evict_device_next_node(
        &self,
        _tree_core: &mut UnifiedTreeCore<Vec<i64>>,
        _tracker: &mut HashMap<ComponentType, usize>,
        _device_frees: &mut HashMap<ComponentType, Vec<Tensor>>,
        _host_frees: &mut HashMap<ComponentType, Vec<Tensor>>,
        _cache_actions: &mut CacheActions,
    ) -> Option<NodeIdx_> {
        unimplemented!()
    }

    fn evict_device_end(&self, _tree_core: &mut UnifiedTreeCore<Vec<i64>>) {
        unimplemented!()
    }

    fn acquire_component_lock(
        &self,
        _tree_core: &mut UnifiedTreeCore<Vec<i64>>,
        _node_id: NodeIdx_,
        _result: IncLockRefResult,
        _lock_host: bool,
    ) -> IncLockRefResult {
        unimplemented!()
    }

    fn release_component_lock(
        &self,
        _tree_core: &mut UnifiedTreeCore<Vec<i64>>,
        _node_id: NodeIdx_,
        _params: &DecLockRefParams,
        _lock_host: bool,
    ) {
        unimplemented!()
    }
}

// Swa-flavored driver with working eviction hooks: evict_component frees the
// Swa slot and records the call; eviction priorities are configurable.
struct SwaEvictionComponentForTest {
    leaf_priority: i64,
    internal_priority: i64,
    evictions: Mutex<Vec<(NodeIdx_, EvictLayer)>>,
}

impl SwaEvictionComponentForTest {
    fn new(leaf_priority: i64, internal_priority: i64) -> Self {
        SwaEvictionComponentForTest {
            leaf_priority,
            internal_priority,
            evictions: Mutex::new(Vec::new()),
        }
    }
}

impl TreeComponent<Vec<i64>> for SwaEvictionComponentForTest {
    fn component_type(&self) -> ComponentType {
        SWA
    }

    fn family(&self) -> Family {
        native_family(self.component_type())
    }

    fn eviction_priority(&self, is_leaf: bool) -> i64 {
        if is_leaf {
            self.leaf_priority
        } else {
            self.internal_priority
        }
    }

    fn evict_component(
        &self,
        tree_core: &mut UnifiedTreeCore<Vec<i64>>,
        node_id: NodeIdx_,
        device_frees: &mut HashMap<ComponentType, Vec<Tensor>>,
        host_frees: &mut HashMap<ComponentType, Vec<Tensor>>,
        _cache_actions: &mut CacheActions,
        target: EvictLayer,
    ) -> (usize, usize) {
        self.evictions.lock().unwrap().push((node_id, target));
        let node = tree_core.arena.node_mut(node_id);
        let mut device_freed = 0;
        let mut host_freed = 0;
        if target.contains(EvictLayer::Device)
            && let Some(value) = node.values[SWA.idx()].value.take()
        {
            device_freed = value.size()[0] as usize;
            device_frees.entry(SWA).or_default().push(value);
        }
        if target.contains(EvictLayer::Host)
            && let Some(value) = node.state_mut_(ValueSlotIdx::host(SWA)).value.take()
        {
            host_freed = value.size()[0] as usize;
            host_frees.entry(SWA).or_default().push(value);
        }
        (device_freed, host_freed)
    }

    fn create_match_validator(
        &self,
        _tree_core: &UnifiedTreeCore<Vec<i64>>,
        _match_device_only: bool,
    ) -> Box<dyn FnMut(&UnifiedTreeCore<Vec<i64>>, NodeIdx_) -> bool> {
        unimplemented!()
    }

    fn redistribute_on_node_split(
        &self,
        _tree_core: &mut UnifiedTreeCore<Vec<i64>>,
        _new_parent_id: NodeIdx_,
        _child_id: NodeIdx_,
    ) {
    }

    fn evict_device_start(&self, _tree_core: &mut UnifiedTreeCore<Vec<i64>>, _request_cnt: usize) {
        unimplemented!()
    }

    fn evict_device_next_node(
        &self,
        _tree_core: &mut UnifiedTreeCore<Vec<i64>>,
        _tracker: &mut HashMap<ComponentType, usize>,
        _device_frees: &mut HashMap<ComponentType, Vec<Tensor>>,
        _host_frees: &mut HashMap<ComponentType, Vec<Tensor>>,
        _cache_actions: &mut CacheActions,
    ) -> Option<NodeIdx_> {
        unimplemented!()
    }

    fn evict_device_end(&self, _tree_core: &mut UnifiedTreeCore<Vec<i64>>) {
        unimplemented!()
    }

    fn acquire_component_lock(
        &self,
        _tree_core: &mut UnifiedTreeCore<Vec<i64>>,
        _node_id: NodeIdx_,
        _result: IncLockRefResult,
        _lock_host: bool,
    ) -> IncLockRefResult {
        unimplemented!()
    }

    fn release_component_lock(
        &self,
        _tree_core: &mut UnifiedTreeCore<Vec<i64>>,
        _node_id: NodeIdx_,
        _params: &DecLockRefParams,
        _lock_host: bool,
    ) {
        unimplemented!()
    }
}

// A locked non-root anchor; component dispatch bypasses roots entirely.
fn locked_anchor_for_dispatch(tc: &mut UnifiedTreeCore<Vec<i64>>) -> NodeIdx_ {
    let root = tc.arena.root();
    let n1 = tc
        .arena
        .alloc_child(
            root,
            /* key = */ vec![1, 11],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    tc.arena
        .set_device_value(n1, FULL, Tensor::from_slice(&[0i64, 1]));
    tc.component_state_mut(FULL).evictable_size = 2;
    tc.inc_lock_ref(tc.arena.node(n1).id, ComponentSet::EMPTY)
        .expect("live test node");
    n1
}

#[test]
fn dec_lock_ref_skip_swa_skips_the_swa_component() {
    let mut tc = core();
    let n1 = locked_anchor_for_dispatch(&mut tc);
    tc.register_component_(Arc::new(SwaComponentForTest));
    // The skipped Swa driver is never dispatched, so its stub cannot panic.
    tc.dec_lock_ref(
        tc.arena.node(n1).id,
        /* params = */
        &DecLockRefParams {
            node_id: Some(tc.arena.node(n1).id),
            skipped_lock_components: ComponentSet::EMPTY,
            ..Default::default()
        },
        /* skip_swa = */ true,
    )
    .expect("live test node");
    assert_eq!(tc.arena.device_lock_ref(n1, FULL), 0);
}

#[test]
#[should_panic(expected = "not implemented")]
fn inc_lock_ref_reaches_every_component() {
    let mut tc = core();
    tc.register_component_(Arc::new(SwaComponentForTest));
    let root = tc.arena.root();
    let n1 = tc
        .arena
        .alloc_child(
            root,
            /* key = */ vec![1, 11],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    tc.arena
        .set_device_value(n1, FULL, Tensor::from_slice(&[0i64, 1]));
    tc.component_state_mut(FULL).evictable_size = 2;
    let _ = tc.inc_lock_ref(tc.arena.node(n1).id, ComponentSet::EMPTY);
}

#[test]
#[should_panic(expected = "not implemented")]
fn dec_lock_ref_without_skip_swa_reaches_every_component() {
    let mut tc = core();
    let n1 = locked_anchor_for_dispatch(&mut tc);
    tc.register_component_(Arc::new(SwaComponentForTest));
    let _ = tc.dec_lock_ref(
        tc.arena.node(n1).id,
        /* params = */
        &DecLockRefParams {
            node_id: Some(tc.arena.node(n1).id),
            skipped_lock_components: ComponentSet::EMPTY,
            ..Default::default()
        },
        /* skip_swa = */ false,
    );
}

#[test]
fn set_component_device_value_sizes_by_the_value_length() {
    let mut tc = core();
    tc.register_component_(Arc::new(SwaComponentForTest));
    let root = tc.arena.root();
    let node = tc
        .arena
        .alloc_child(
            root,
            /* key = */ vec![1, 2, 3],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    tc.set_component_device_value(
        tc.arena.node(node).id,
        SWA,
        Tensor::from_slice(&[7i64, 8, 9]),
    )
    .expect("live test node");
    assert!(
        tc.arena
            .device_value(node, SWA)
            .equal(&Tensor::from_slice(&[7i64, 8, 9]))
    );
    assert_eq!(tc.evictable_size_(SWA), 3);
}

#[test]
#[should_panic(expected = "slot already set")]
fn set_component_device_value_rejects_an_occupied_slot() {
    let mut tc = core();
    tc.register_component_(Arc::new(SwaComponentForTest));
    let root = tc.arena.root();
    let node = tc
        .arena
        .alloc_child(
            root,
            /* key = */ vec![1],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    tc.set_component_device_value(tc.arena.node(node).id, SWA, Tensor::from_slice(&[7i64]))
        .expect("live test node");
    tc.device_lru_list_mut(SWA).remove_node(node);
    let _ = tc.set_component_device_value(tc.arena.node(node).id, SWA, Tensor::from_slice(&[8i64]));
}

#[test]
#[should_panic(expected = "Swa component is not enabled")]
fn set_component_device_value_rejects_a_disabled_component() {
    let mut tc = core();
    let root = tc.arena.root();
    let _ = tc.set_component_device_value(tc.arena.node(root).id, SWA, Tensor::from_slice(&[1i64]));
}

#[test]
#[should_panic(expected = "low-priority release dispatched")]
fn dec_swa_lock_only_dispatches_lower_priority_releases() {
    let mut tc: UnifiedTreeCore<Vec<i64>> = UnifiedTreeCore::new(
        CacheInitParams {
            swa_sliding_window_size: Some(4),
            ..Default::default()
        },
        vec![FULL, SWA],
    );
    tc.register_component_(Arc::new(LowPriorityComponentForTest));
    let root = tc.arena.root();
    let mut device_frees = HashMap::new();
    let mut host_frees = HashMap::new();
    let _ = tc.dec_swa_lock_only(
        tc.arena.node(root).id,
        &DecLockRefParams {
            node_id: Some(tc.arena.node(root).id),
            component_lock_uuids: HashMap::from([(SWA.idx() as u8, Some(7))]),
            skipped_lock_components: ComponentSet::EMPTY,
            ..Default::default()
        },
        &mut device_frees,
        &mut host_frees,
        &mut Vec::new(),
    );
}

#[test]
fn dec_swa_lock_only_returns_device_frees_in_the_device_dict() {
    let params = CacheInitParams {
        swa_sliding_window_size: Some(2),
        ..Default::default()
    };
    let mut tc: UnifiedTreeCore<Vec<i64>> = UnifiedTreeCore::new(params, vec![FULL, SWA]);
    let root = tc.arena.root();
    let a = tc
        .arena
        .alloc_child(
            root,
            /* key = */ vec![1],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    tc.arena
        .set_device_value(a, FULL, Tensor::from_slice(&[9i64]));
    tc.set_component_device_value(tc.arena.node(a).id, SWA, Tensor::from_slice(&[7i64]))
        .expect("live test node");
    let swa = SwaComponent::new(&CacheInitParams {
        swa_sliding_window_size: Some(2),
        ..Default::default()
    });
    let a_id = tc.arena.node(a).id;
    let result = swa.acquire_component_lock(
        &mut tc,
        a,
        IncLockRefResult {
            node_id: Some(a_id),
            ..Default::default()
        },
        /* lock_host = */ false,
    );
    let mut device_frees = HashMap::new();
    let mut host_frees = HashMap::new();
    tc.dec_swa_lock_only(
        tc.arena.node(a).id,
        &result.to_dec_params(),
        &mut device_frees,
        &mut host_frees,
        &mut Vec::new(),
    )
    .expect("live test node");
    // The fully unlocked D-leaf's SWA value is device-evicted on release;
    // the freed span is reported as the node's Full indices.
    assert!(!tc.arena.has_device_value(a, SWA));
    assert_eq!(device_frees[&SWA].len(), 1);
    assert!(device_frees[&SWA][0].equal(&Tensor::from_slice(&[9i64])));
    assert!(host_frees.is_empty());
}

#[test]
fn next_component_uuid_counts_up_independently() {
    let mut tc = core();
    assert_eq!(tc.next_component_uuid_(SWA), 100_000_000_000_001);
    assert_eq!(tc.next_component_uuid_(SWA), 100_000_000_000_002);
    assert_eq!(tc.next_component_uuid_(FULL), 200_000_000_000_001);
    assert_eq!(tc.next_component_uuid_(MAMBA), 300_000_000_000_001);
    assert_eq!(tc.next_component_uuid_(FULL), 200_000_000_000_002);
}

#[test]
fn inc_lock_ref_result_defaults_carry_no_uuids() {
    let result = IncLockRefResult::default();
    assert!(result.component_lock_uuids.is_empty());
    assert!(result.component_host_lock_uuids.is_empty());
}

// A tree with the Swa stub registered and a node carrying an SWA device value.
fn swa_valued_node(tc: &mut UnifiedTreeCore<Vec<i64>>) -> NodeIdx_ {
    tc.register_component_(Arc::new(SwaComponentForTest));
    let root = tc.arena.root();
    let a = tc
        .arena
        .alloc_child(
            root,
            /* key = */ vec![1],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    tc.arena.node_mut(a).values[SWA.idx()].value = Some(Tensor::from_slice(&[0i64]));
    a
}

#[test]
fn for_each_component_lru_visits_valued_aux_components_only() {
    let mut tc = core();
    let a = swa_valued_node(&mut tc);
    // A Full device value must not draw an LRU visit (Full uses leaf sets).
    tc.arena
        .set_device_value(a, FULL, Tensor::from_slice(&[0i64]));
    let mut visited = Vec::new();
    tc.for_each_component_lru_(
        a,
        &mut |lru, node_id| {
            lru.insert_mru(node_id);
            visited.push(node_id);
        },
        EvictLayer::Device,
        /* skip_existing = */ false,
    );
    assert_eq!(visited, vec![a]);
    assert!(tc.device_lru_list(SWA).in_list(Some(a)));
    assert!(!tc.device_lru_list(FULL).in_list(Some(a)));
}

#[test]
fn for_each_component_lru_skips_valueless_components() {
    let mut tc = core();
    tc.register_component_(Arc::new(SwaComponentForTest));
    let root = tc.arena.root();
    let a = tc
        .arena
        .alloc_child(
            root,
            /* key = */ vec![1],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    let mut visits = 0;
    tc.for_each_component_lru_(
        a,
        &mut |_, _| visits += 1,
        EvictLayer::Device,
        /* skip_existing = */ false,
    );
    assert_eq!(visits, 0);
}

#[test]
fn for_each_component_lru_targets_the_host_tier() {
    let mut tc = core();
    tc.register_component_(Arc::new(SwaComponentForTest));
    let root = tc.arena.root();
    let a = tc
        .arena
        .alloc_child(
            root,
            /* key = */ vec![1],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    tc.arena
        .node_mut(a)
        .state_mut_(ValueSlotIdx::host(SWA))
        .value = Some(Tensor::from_slice(&[0i64]));
    let mut visited = Vec::new();
    tc.for_each_component_lru_(
        a,
        &mut |lru, node_id| {
            lru.insert_mru(node_id);
            visited.push(node_id);
        },
        EvictLayer::Host,
        /* skip_existing = */ false,
    );
    assert_eq!(visited, vec![a]);
    assert!(tc.host_lru_list(SWA).in_list(Some(a)));
    // The device-tier walk sees no device value on the node.
    let mut device_visits = 0;
    tc.for_each_component_lru_(
        a,
        &mut |_, _| device_visits += 1,
        EvictLayer::Device,
        /* skip_existing = */ false,
    );
    assert_eq!(device_visits, 0);
}

#[test]
fn for_each_component_lru_skip_existing_spares_listed_nodes() {
    let mut tc = core();
    let a = swa_valued_node(&mut tc);
    tc.device_lru_list_mut(SWA).insert_mru(a);
    let mut visits = 0;
    tc.for_each_component_lru_(
        a,
        &mut |_, _| visits += 1,
        EvictLayer::Device,
        /* skip_existing = */ true,
    );
    assert_eq!(visits, 0);
    // Without the flag, the listed node is visited again.
    tc.for_each_component_lru_(
        a,
        &mut |_, _| visits += 1,
        EvictLayer::Device,
        /* skip_existing = */ false,
    );
    assert_eq!(visits, 1);
}

#[test]
fn new_node_allocates_a_half_linked_stamped_node() {
    let mut tc = core();
    let root = tc.arena.root();
    let before = tc.arena.node(root).last_access_counter;
    let a = tc.new_node_(
        /* key = */ vec![5],
        root,
        /* priority = */ 7,
        /* hit_count = */ 3,
        /* creation_counter = */ None,
        /* extra_key = */ None,
    );
    let node = tc.arena.node(a);
    assert_eq!(node.priority, 7);
    assert_eq!(node.hit_count, 3);
    assert_eq!(node.key, vec![5]);
    assert_eq!(node.parent(), root);
    assert!(node.children.is_empty());
    // Half-linked: the parent's child map does not know the node yet.
    assert!(tc.arena.root_child(None, &[5]).is_none());
    // Creation and access stamps share one fresh tick.
    assert_eq!(node.creation_counter, node.last_access_counter);
    assert!(node.last_access_counter > before);
}

#[test]
fn new_node_ids_are_distinct_live_slots() {
    let mut tc = core();
    let root = tc.arena.root();
    let a = tc.new_node_(
        /* key = */ vec![1],
        root,
        /* priority = */ 0,
        /* hit_count = */ 0,
        /* creation_counter = */ None,
        /* extra_key = */ None,
    );
    let b = tc.new_node_(
        /* key = */ vec![2],
        root,
        /* priority = */ 0,
        /* hit_count = */ 0,
        /* creation_counter = */ None,
        /* extra_key = */ None,
    );
    assert_ne!(a, b);
    assert_eq!(
        tc.arena
            .resolve(tc.arena.node(a).id)
            .expect("live test node"),
        a
    );
    assert_eq!(
        tc.arena
            .resolve(tc.arena.node(b).id)
            .expect("live test node"),
        b
    );
}

// Chain root -> c with a 3-atom key and FULL device value, seeded as a D-leaf.
fn split_setup(tc: &mut UnifiedTreeCore<Vec<i64>>) -> NodeIdx_ {
    let root = tc.arena.root();
    let c = tc
        .arena
        .alloc_child(
            root,
            /* key = */ vec![1, 2, 3],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    tc.arena
        .set_device_value(c, FULL, Tensor::from_slice(&[10i64, 11, 12]));
    tc.evictable_device_leaves.add(c);
    c
}

#[test]
fn split_wires_the_new_node_between_parent_and_child() {
    let mut tc = core();
    let root = tc.arena.root();
    let c = split_setup(&mut tc);
    let (new_node, action) = tc.split_node_(c, /* split_len = */ 2);
    assert!(action.is_none());
    assert_eq!(tc.arena.node(new_node).key, vec![1, 2]);
    assert_eq!(tc.arena.node(c).key, vec![3]);
    assert_eq!(tc.arena.root_child(None, &[1]).as_ref(), Some(&new_node));
    assert_eq!(
        tc.arena
            .node(new_node)
            .children
            .get(&(KeyNamespace::default(), vec![3])),
        Some(&c)
    );
    assert_eq!(tc.arena.node(new_node).parent(), root);
    assert_eq!(tc.arena.node(c).parent(), new_node);
}

#[test]
fn split_redistributes_the_device_value_and_locks() {
    let mut tc = core();
    let c = split_setup(&mut tc);
    tc.arena
        .node_mut(c)
        .set_lock_ref_(ValueSlotIdx::device(FULL), 2);
    let (new_node, _) = tc.split_node_(c, /* split_len = */ 2);
    assert_eq!(tc.arena.device_value_len(new_node, FULL), 2);
    assert_eq!(tc.arena.device_value_len(c, FULL), 1);
    assert_eq!(tc.arena.device_lock_ref(new_node, FULL), 2);
    assert_eq!(tc.arena.device_lock_ref(c, FULL), 2);
}

#[test]
fn split_copies_stats_and_restamps_the_child() {
    let mut tc = core();
    let c = split_setup(&mut tc);
    tc.arena.node_mut(c).hit_count = 5;
    let creation = tc.arena.node(c).creation_counter;
    let access_before = tc.arena.node(c).last_access_counter;
    let (new_node, _) = tc.split_node_(c, /* split_len = */ 2);
    // The prefix node inherits hits and creation; the child gets a fresh access tick.
    assert_eq!(tc.arena.node(new_node).hit_count, 5);
    assert_eq!(tc.arena.node(new_node).creation_counter, creation);
    assert!(tc.arena.node(c).last_access_counter > access_before);
}

#[test]
fn split_propagates_the_child_priority() {
    let mut tc = core();
    let c = split_setup(&mut tc);
    tc.arena.node_mut(c).priority = 7;
    let (new_node, _) = tc.split_node_(c, /* split_len = */ 2);
    assert_eq!(tc.arena.node(new_node).priority, 7);
    assert_eq!(tc.arena.node(c).priority, 7);
}

#[test]
fn split_updates_the_leaf_sets() {
    let mut tc = core();
    let c = split_setup(&mut tc);
    let (new_node, _) = tc.split_node_(c, /* split_len = */ 2);
    // The child stays the D-leaf; the prefix node has a valued child.
    assert!(tc.evictable_device_leaves.contains(c));
    assert!(!tc.evictable_device_leaves.contains(new_node));
}

#[test]
fn split_preserves_aux_lru_position() {
    let mut tc = core();
    tc.register_component_(Arc::new(SwaComponentForTest));
    let c = split_setup(&mut tc);
    tc.arena.node_mut(c).values[SWA.idx()].value = Some(Tensor::from_slice(&[0i64]));
    tc.device_lru_list_mut(SWA).insert_mru(c);
    // A newer node must stay ahead of the unmatched suffix after the split.
    let root = tc.arena.root();
    let s = tc
        .arena
        .alloc_child(
            root,
            /* key = */ vec![9],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    tc.device_lru_list_mut(SWA).insert_mru(s);
    let (new_node, _) = tc.split_node_(c, /* split_len = */ 2);
    // The child stays cold; the value-less prefix node does not enter the LRU.
    assert!(tc.device_lru_list(SWA).in_list(Some(c)));
    assert!(!tc.device_lru_list(SWA).in_list(Some(new_node)));
    assert_eq!(tc.device_lru_list(SWA).get_lru_where(|_| true), Some(c));
}

#[test]
#[should_panic(expected = "split_node_: the parent's page entry must map to the split child")]
fn split_panics_when_the_parent_entry_is_not_the_child() {
    let mut tc = core();
    let root = tc.arena.root();
    let c = split_setup(&mut tc);
    // A corrupted parent map (the page entry no longer points at c) must fail loudly.
    let imposter = tc
        .arena
        .alloc_child(
            root,
            /* key = */ vec![9],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    tc.arena.insert_child_edge(root, vec![1], imposter);
    tc.split_node_(c, /* split_len = */ 2);
}

#[test]
#[should_panic(expected = "split_at: split_idx 3 out of range (0, 3)")]
fn split_panics_on_a_boundary_split() {
    let mut tc = core();
    let c = split_setup(&mut tc);
    tc.split_node_(c, /* split_len = */ 3);
}

#[test]
#[should_panic(expected = "split_node_: split_len 0 must be a nonzero page multiple")]
fn split_panics_on_a_zero_split_len() {
    let mut tc = core();
    let c = split_setup(&mut tc);
    tc.split_node_(c, /* split_len = */ 0);
}

#[test]
fn add_new_node_creates_a_valued_child() {
    let mut tc = core();
    let root = tc.arena.root();
    let mut source = Tensor::from_slice(&[10i64, 11]);
    let a = tc.add_new_node_(
        root,
        /* key = */ vec![1, 2],
        &source,
        /* priority = */ 3,
        /* extra_key = */ None,
    );
    let node = tc.arena.node(a);
    assert_eq!(node.key, vec![1, 2]);
    assert_eq!(node.parent(), root);
    assert_eq!(node.priority, 3);
    assert_eq!(tc.arena.root_child(None, &[1]).as_ref(), Some(&a));
    assert_eq!(tc.evictable_size_(FULL), 2);
    assert!(tc.evictable_device_leaves.contains(a));
    assert!(!tc.evictable_device_leaves.contains(root));
    // The stored value is a deep copy of the insert slice.
    let _ = source.fill_(99);
    assert!(
        tc.arena
            .device_value(a, FULL)
            .equal(&Tensor::from_slice(&[10i64, 11]))
    );
}

#[test]
fn add_new_node_retires_the_parent_from_the_leaf_set() {
    let mut tc = core();
    let root = tc.arena.root();
    let p = tc
        .arena
        .alloc_child(
            root,
            /* key = */ vec![1],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    tc.arena
        .set_device_value(p, FULL, Tensor::from_slice(&[0i64]));
    tc.evictable_device_leaves.add(p);
    let value = Tensor::from_slice(&[10i64]);
    let a = tc.add_new_node_(
        p,
        /* key = */ vec![2],
        &value,
        /* priority = */ 0,
        /* extra_key = */ None,
    );
    // The new leaf takes over; the parent now has a valued child.
    assert!(tc.evictable_device_leaves.contains(a));
    assert!(!tc.evictable_device_leaves.contains(p));
}

#[test]
#[should_panic(expected = "already has a child on the new node's page")]
fn add_new_node_panics_when_the_page_is_taken() {
    let mut tc = core();
    let root = tc.arena.root();
    let value = Tensor::from_slice(&[10i64]);
    tc.add_new_node_(
        root,
        /* key = */ vec![1],
        &value,
        /* priority = */ 0,
        /* extra_key = */ None,
    );
    tc.add_new_node_(
        root,
        /* key = */ vec![1],
        &value,
        /* priority = */ 0,
        /* extra_key = */ None,
    );
}

#[test]
fn unevict_restores_the_value_and_the_leaf_sets() {
    // Chain root -> p (valued) -> c (evicted): p is the D-leaf until c revives.
    let mut tc = core();
    let root = tc.arena.root();
    let p = tc
        .arena
        .alloc_child(
            root,
            /* key = */ vec![1],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    let c = tc
        .arena
        .alloc_child(
            p,
            /* key = */ vec![2],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    tc.arena
        .set_device_value(p, FULL, Tensor::from_slice(&[0i64]));
    tc.evictable_device_leaves.add(p);
    let mut fresh = Tensor::from_slice(&[20i64]);
    tc.unevict_node_on_insert_(c, &fresh, /* session_id = */ None);
    assert_eq!(tc.evictable_size_(FULL), 1);
    assert!(tc.evictable_device_leaves.contains(c));
    assert!(!tc.evictable_device_leaves.contains(p));
    // The restored value is a deep copy of the fresh indices.
    let _ = fresh.fill_(99);
    assert!(
        tc.arena
            .device_value(c, FULL)
            .equal(&Tensor::from_slice(&[20i64]))
    );
}

#[test]
#[should_panic(expected = "slot already set")]
fn unevict_panics_on_a_node_that_still_has_its_value() {
    let mut tc = core();
    let root = tc.arena.root();
    let a = tc
        .arena
        .alloc_child(
            root,
            /* key = */ vec![1],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    tc.arena
        .set_device_value(a, FULL, Tensor::from_slice(&[0i64]));
    tc.unevict_node_on_insert_(
        a,
        &Tensor::from_slice(&[1i64]),
        /* session_id = */ None,
    );
}

fn match_params(key: &Vec<i64>) -> MatchPrefixParams<'_, Vec<i64>> {
    MatchPrefixParams {
        key,
        namespace: Default::default(),
    }
}

fn match_params_in_namespace<'a>(
    key: &'a Vec<i64>,
    extra_key: Option<&'a str>,
    cache_salt: Option<&'a str>,
) -> MatchPrefixParams<'a, Vec<i64>> {
    MatchPrefixParams {
        key,
        namespace: KeyNamespaceRef::new(extra_key, cache_salt),
    }
}

// root -> a (key [1,2], kv [10,11]) -> b (key [3], kv [12]).
fn matched_chain(tc: &mut UnifiedTreeCore<Vec<i64>>) -> (NodeIdx_, NodeIdx_) {
    let root = tc.arena.root();
    let a = tc.add_new_node_(
        root,
        /* key = */ vec![1, 2],
        &Tensor::from_slice(&[10i64, 11]),
        /* priority = */ 0,
        /* extra_key = */ None,
    );
    let b = tc.add_new_node_(
        a,
        /* key = */ vec![3],
        &Tensor::from_slice(&[12i64]),
        /* priority = */ 0,
        /* extra_key = */ None,
    );
    (a, b)
}

#[test]
fn match_prefix_returns_the_full_hit() {
    let mut tc = core();
    let (_a, b) = matched_chain(&mut tc);
    let result = tc.match_prefix(&match_params(&vec![1, 2, 3]));
    assert!(matched_device_indices(&tc, &result).equal(&Tensor::from_slice(&[10i64, 11, 12])));
    assert_eq!(result.last_device_node_id, tc.arena.node(b).id);
    assert_eq!(result.last_host_node_id, tc.arena.node(b).id);
    assert_eq!(result.best_match_node_id, tc.arena.node(b).id);
    assert_eq!(result.host_hit_length, 0);
    assert!(result.cache_actions.is_empty());
    assert_eq!(result.last_visited_node_id, Some(tc.arena.node(b).id));
}

#[test]
fn match_prefix_stops_at_the_matched_depth() {
    let mut tc = core();
    let (a, _b) = matched_chain(&mut tc);
    let result = tc.match_prefix(&match_params(&vec![1, 2, 9]));
    assert!(matched_device_indices(&tc, &result).equal(&Tensor::from_slice(&[10i64, 11])));
    assert_eq!(result.best_match_node_id, tc.arena.node(a).id);
    assert_eq!(result.last_visited_node_id, Some(tc.arena.node(a).id));
}

#[test]
fn match_prefix_miss_anchors_at_the_root() {
    let mut tc = core();
    matched_chain(&mut tc);
    let root = tc.arena.root();
    let result = tc.match_prefix(&match_params(&vec![9]));
    assert_eq!(result.device_prefix_len, 0);
    assert_eq!(result.best_match_node_id, tc.arena.node(root).id);
    assert_eq!(result.last_device_node_id, tc.arena.node(root).id);
    assert_eq!(result.last_visited_node_id, None);
}

#[test]
fn match_prefix_splits_on_a_partial_match() {
    let mut tc = core();
    let (a, _b) = matched_chain(&mut tc);
    let result = tc.match_prefix(&match_params(&vec![1, 9]));
    // The walk split a at 1: the new prefix node holds [10] and anchors the result.
    let prefix_node = result.best_match_node_id;
    assert_ne!(prefix_node, tc.arena.node(a).id);
    assert!(matched_device_indices(&tc, &result).equal(&Tensor::from_slice(&[10i64])));
    assert_eq!(
        tc.arena
            .node(tc.arena.resolve(prefix_node).expect("live test node"))
            .key,
        vec![1]
    );
    assert_eq!(tc.arena.node(a).key, vec![2]);
    assert_eq!(
        tc.arena.node(a).parent(),
        tc.arena.resolve(prefix_node).expect("live test node")
    );
    assert_eq!(result.last_visited_node_id, Some(prefix_node));
}

#[test]
fn match_full_device_prefix_is_read_only_and_accounts_the_pinned_node() {
    let mut tc = core();
    let (a, _b) = matched_chain(&mut tc);

    let (matched_len, node_id, pinned_len) =
        tc.match_full_device_prefix(&vec![1, 9], KeyNamespaceRef::new(None, None));

    assert_eq!(matched_len, 1);
    assert_eq!(node_id, tc.arena.node(a).id);
    assert_eq!(pinned_len, 2);
    assert_eq!(tc.arena.node(a).key, vec![1, 2]);

    tc.inc_full_pin(node_id).unwrap();
    assert_eq!(tc.arena.node(a).device_lock_ref(FULL), 1);
    tc.dec_full_pin(node_id).unwrap();
    assert_eq!(tc.arena.node(a).device_lock_ref(FULL), 0);
}

#[test]
fn match_prefix_stops_at_a_dead_node() {
    // An evicted, unbackuped child ends the traversal before it.
    let mut tc = core();
    let root = tc.arena.root();
    let a = tc
        .arena
        .alloc_child(
            root,
            /* key = */ vec![1, 2],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    let _ = a;
    let result = tc.match_prefix(&match_params(&vec![1, 2]));
    assert_eq!(result.device_prefix_len, 0);
    assert_eq!(result.best_match_node_id, tc.arena.node(root).id);
    assert_eq!(result.last_visited_node_id, None);
}

#[test]
fn match_prefix_page_aligns_the_query() {
    let params = CacheInitParams {
        page_size: 2,
        ..Default::default()
    };
    let mut tc: UnifiedTreeCore<Vec<i64>> = UnifiedTreeCore::new(params, vec![FULL]);
    let root = tc.arena.root();
    let a = tc.add_new_node_(
        root,
        /* key = */ vec![1, 2],
        &Tensor::from_slice(&[10i64, 11]),
        /* priority = */ 0,
        /* extra_key = */ None,
    );
    // The trailing partial page is dropped before the walk.
    let result = tc.match_prefix(&match_params(&vec![1, 2, 3]));
    assert!(matched_device_indices(&tc, &result).equal(&Tensor::from_slice(&[10i64, 11])));
    assert_eq!(result.best_match_node_id, tc.arena.node(a).id);
}

#[test]
fn match_prefix_restamps_the_matched_path_newest_first() {
    let mut tc = core();
    let (a, b) = matched_chain(&mut tc);
    let before = tc.arena.node(b).last_access_counter;
    tc.match_prefix(&match_params(&vec![1, 2, 3]));
    let root_id = tc.arena.root();
    let root_tick = tc.arena.node(root_id).last_access_counter;
    let a_tick = tc.arena.node(a).last_access_counter;
    let b_tick = tc.arena.node(b).last_access_counter;
    assert!(b_tick > before);
    assert!(b_tick > a_tick);
    assert!(a_tick > root_tick);
}

#[test]
fn insert_first_write_creates_the_namespace() {
    let mut tc = core();
    matched_chain(&mut tc);
    tc.insert(&InsertParams {
        rotation_base: None,
        namespace: KeyNamespaceRef::new(Some("lora-1"), None),
        ..insert_params(&vec![7, 8], &[40, 41])
    });
    // The namespace is isolated under its own root edges, created by the write.
    assert!(tc.arena.namespace_exists(Some("lora-1")));
    let result = tc.match_prefix(&MatchPrefixParams {
        key: &vec![1, 2],
        namespace: KeyNamespaceRef::new(Some("lora-1"), None),
    });
    assert_eq!(result.device_prefix_len, 0);
    assert_eq!(result.best_match_node_id, tc.root_node_handle(None));
}

#[test]
fn match_prefix_empty_query_anchors_at_the_root() {
    let mut tc = core();
    let root_handle = tc.root_node_handle(None);
    for extra_key in [Some("lora-1"), None] {
        let result = tc.match_prefix(&MatchPrefixParams {
            key: &vec![],
            namespace: KeyNamespaceRef::new(extra_key, None),
        });
        assert_eq!(result.last_visited_node_id, None);
        assert_eq!(result.full_device_match_len, None);
        assert_eq!(result.best_match_node_id, root_handle);
        assert_eq!(result.last_device_node_id, root_handle);
        assert_eq!(result.last_host_node_id, root_handle);
    }
    // A read never creates a namespace.
    assert!(!tc.arena.namespace_exists(Some("lora-1")));
}

#[test]
fn match_prefix_skips_host_only_nodes_without_hicache() {
    // Chain a(valued) -> b(evicted but backuped): the walk passes b but the
    // device-only validator keeps the boundary at a.
    let mut tc = core();
    let (a, b) = matched_chain(&mut tc);
    let taken = tc.arena.take_device_value(b, FULL);
    tc.arena.set_host_value(b, FULL, taken);
    let result = tc.match_prefix(&match_params(&vec![1, 2, 3]));
    assert!(matched_device_indices(&tc, &result).equal(&Tensor::from_slice(&[10i64, 11])));
    assert_eq!(result.best_match_node_id, tc.arena.node(a).id);
    assert_eq!(result.last_device_node_id, tc.arena.node(a).id);
    assert_eq!(result.last_visited_node_id, Some(tc.arena.node(b).id));
}

#[test]
fn match_prefix_with_hicache_advances_best_match_onto_host_nodes() {
    // Chain a(valued) -> b(evicted but backuped): the device anchor stays at
    // a while the hicache validators carry the best match onto b.
    let mut tc = core();
    tc.set_hicache_enabled();
    let (a, b) = matched_chain(&mut tc);
    let taken = tc.arena.take_device_value(b, FULL);
    tc.arena.set_host_value(b, FULL, taken);
    let result = tc.match_prefix(&match_params(&vec![1, 2, 3]));
    assert!(matched_device_indices(&tc, &result).equal(&Tensor::from_slice(&[10i64, 11])));
    assert_eq!(result.last_device_node_id, tc.arena.node(a).id);
    assert_eq!(result.best_match_node_id, tc.arena.node(b).id);
    assert_eq!(result.last_host_node_id, tc.arena.node(b).id);
    assert_eq!(result.host_hit_length, 1);
    assert!(result.cache_actions.is_empty());
    assert_eq!(result.last_visited_node_id, Some(tc.arena.node(b).id));
}

#[test]
fn match_prefix_with_hicache_restamps_the_host_best_match() {
    // Chain a(valued) -> b(host-only): the restamp walk anchors at the
    // consensus best match b, not the shallower device anchor a.
    let mut tc = core();
    tc.set_hicache_enabled();
    let (a, b) = matched_chain(&mut tc);
    let taken = tc.arena.take_device_value(b, FULL);
    tc.arena.set_host_value(b, FULL, taken);
    let before = tc.arena.node(b).last_access_counter;
    tc.match_prefix(&match_params(&vec![1, 2, 3]));
    let a_tick = tc.arena.node(a).last_access_counter;
    let b_tick = tc.arena.node(b).last_access_counter;
    assert!(b_tick > before);
    assert!(b_tick > a_tick);
}

#[test]
fn match_prefix_with_hicache_sums_the_host_span_length() {
    let mut tc = core();
    tc.set_hicache_enabled();
    let (a, b) = matched_chain(&mut tc);
    let c = tc.add_new_node_(
        b,
        /* key = */ vec![4, 5],
        &Tensor::from_slice(&[13i64, 14]),
        /* priority = */ 0,
        /* extra_key = */ None,
    );
    let taken = tc.arena.take_device_value(b, FULL);
    tc.arena.set_host_value(b, FULL, taken);
    let taken = tc.arena.take_device_value(c, FULL);
    tc.arena.set_host_value(c, FULL, taken);
    let result = tc.match_prefix(&match_params(&vec![1, 2, 3, 4, 5]));
    assert!(matched_device_indices(&tc, &result).equal(&Tensor::from_slice(&[10i64, 11])));
    assert_eq!(result.last_device_node_id, tc.arena.node(a).id);
    assert_eq!(result.best_match_node_id, tc.arena.node(c).id);
    assert_eq!(result.last_host_node_id, tc.arena.node(c).id);
    assert_eq!(result.host_hit_length, 3);
}

#[test]
fn match_walk_runs_every_validator_at_a_host_only_node() {
    // Chain a(valued) -> b(host-only): Full's device-only validator is
    // false at b, yet the aux validator must still observe b.
    let mut tc = core();
    let counter = Arc::new(CountingComponentForTest::default());
    tc.register_component_(counter.clone());
    let (_a, b) = matched_chain(&mut tc);
    let taken = tc.arena.take_device_value(b, FULL);
    tc.arena.set_host_value(b, FULL, taken);
    tc.match_prefix(&match_params(&vec![1, 2, 3]));
    assert_eq!(*counter.validator_calls.lock().unwrap(), 2);
}

#[test]
fn match_walk_runs_every_device_validator_under_hicache() {
    // Both hicache folds observe both nodes: Full's device validator is
    // false at the host-only b, yet the aux device validator still runs there.
    let mut tc = core();
    tc.set_hicache_enabled();
    let counter = Arc::new(CountingComponentForTest::default());
    tc.register_component_(counter.clone());
    let (_a, b) = matched_chain(&mut tc);
    let taken = tc.arena.take_device_value(b, FULL);
    tc.arena.set_host_value(b, FULL, taken);
    tc.match_prefix(&match_params(&vec![1, 2, 3]));
    assert_eq!(*counter.validator_calls.lock().unwrap(), 4);
}

#[test]
fn match_end_refresh_anchors_at_the_consensus_best_match() {
    // Chain a(valued) -> b(host-only): the device anchor stays at a while
    // the MatchEnd refresh dispatches on the consensus best match b.
    let mut tc = core();
    tc.set_hicache_enabled();
    let recorder = Arc::new(RecordingComponentForTest::default());
    tc.register_component_(recorder.clone());
    let (a, b) = matched_chain(&mut tc);
    let taken = tc.arena.take_device_value(b, FULL);
    tc.arena.set_host_value(b, FULL, taken);
    let result = tc.match_prefix(&match_params(&vec![1, 2, 3]));
    assert_eq!(result.last_device_node_id, tc.arena.node(a).id);
    assert_eq!(result.best_match_node_id, tc.arena.node(b).id);
    let refreshes = recorder.refreshes.lock().unwrap();
    assert!(
        refreshes
            .iter()
            .any(|&(phase, node)| phase == LRURefreshPhase::MatchEnd && node == b)
    );
}

// A [Full, Swa] core with the given sliding window (page size 1).
fn swa_match_core(window: usize) -> UnifiedTreeCore<Vec<i64>> {
    UnifiedTreeCore::new(
        CacheInitParams {
            swa_sliding_window_size: Some(window),
            ..Default::default()
        },
        vec![FULL, SWA],
    )
}

// Stamp a key-covering SWA device value on the node and list it in the SWA LRU.
fn set_swa_device_and_list(tc: &mut UnifiedTreeCore<Vec<i64>>, node: NodeIdx_) {
    let len = tc.arena.node(node).key.atom_len();
    tc.arena.node_mut(node).values[SWA.idx()].value = Some(Tensor::from_slice(&vec![0i64; len]));
    tc.device_lru_list_mut(SWA).insert_mru(node);
}

#[test]
fn match_walk_swa_state_resets_at_a_full_rejected_node() {
    // Chain a(SWA on) -> b(Full host-only, SWA tombstone) -> c(SWA on,
    // below the window): Full's validator rejects b, but the SWA validator
    // must still observe b so its window run restarts before c.
    let mut tc = swa_match_core(/* window = */ 2);
    let root = tc.arena.root();
    let a = tc.add_new_node_(
        root,
        /* key = */ vec![1, 2],
        &Tensor::from_slice(&[10i64, 11]),
        /* priority = */ 0,
        /* extra_key = */ None,
    );
    let b = tc.add_new_node_(
        a,
        /* key = */ vec![3],
        &Tensor::from_slice(&[12i64]),
        /* priority = */ 0,
        /* extra_key = */ None,
    );
    let c = tc.add_new_node_(
        b,
        /* key = */ vec![4],
        &Tensor::from_slice(&[13i64]),
        /* priority = */ 0,
        /* extra_key = */ None,
    );
    let taken = tc.arena.take_device_value(b, FULL);
    tc.arena.set_host_value(b, FULL, taken);
    set_swa_device_and_list(&mut tc, a);
    set_swa_device_and_list(&mut tc, c);
    let result = tc.match_prefix(&match_params(&vec![1, 2, 3, 4]));
    assert_eq!(result.best_match_node_id, tc.arena.node(a).id);
    assert_eq!(result.last_device_node_id, tc.arena.node(a).id);
    assert!(matched_device_indices(&tc, &result).equal(&Tensor::from_slice(&[10i64, 11])));
}

#[test]
fn match_prefix_swa_tombstone_holds_the_best_match_below_the_window() {
    // a(SWA on) -> t(Full on, SWA tombstone) -> c(SWA on, span 1 < window):
    // the best match stays at a even though Full accepts the deeper nodes.
    let mut tc = swa_match_core(/* window = */ 2);
    let root = tc.arena.root();
    let a = tc.add_new_node_(
        root,
        /* key = */ vec![1, 2],
        &Tensor::from_slice(&[10i64, 11]),
        /* priority = */ 0,
        /* extra_key = */ None,
    );
    let t = tc.add_new_node_(
        a,
        /* key = */ vec![3],
        &Tensor::from_slice(&[12i64]),
        /* priority = */ 0,
        /* extra_key = */ None,
    );
    let c = tc.add_new_node_(
        t,
        /* key = */ vec![4],
        &Tensor::from_slice(&[13i64]),
        /* priority = */ 0,
        /* extra_key = */ None,
    );
    set_swa_device_and_list(&mut tc, a);
    set_swa_device_and_list(&mut tc, c);
    let result = tc.match_prefix(&match_params(&vec![1, 2, 3, 4]));
    assert_eq!(result.best_match_node_id, tc.arena.node(a).id);
    assert!(matched_device_indices(&tc, &result).equal(&Tensor::from_slice(&[10i64, 11])));
    assert_eq!(result.last_visited_node_id, Some(tc.arena.node(c).id));
    assert_eq!(result.full_device_match_len, None);
}

#[test]
fn match_prefix_swa_best_match_advances_at_the_window() {
    // Same shape, but c spans the whole window: c revalidates and takes
    // the best match past the SWA tombstone.
    let mut tc = swa_match_core(/* window = */ 2);
    let root = tc.arena.root();
    let a = tc.add_new_node_(
        root,
        /* key = */ vec![1, 2],
        &Tensor::from_slice(&[10i64, 11]),
        /* priority = */ 0,
        /* extra_key = */ None,
    );
    let t = tc.add_new_node_(
        a,
        /* key = */ vec![3],
        &Tensor::from_slice(&[12i64]),
        /* priority = */ 0,
        /* extra_key = */ None,
    );
    let c = tc.add_new_node_(
        t,
        /* key = */ vec![4, 5],
        &Tensor::from_slice(&[13i64, 14]),
        /* priority = */ 0,
        /* extra_key = */ None,
    );
    set_swa_device_and_list(&mut tc, a);
    set_swa_device_and_list(&mut tc, c);
    let result = tc.match_prefix(&match_params(&vec![1, 2, 3, 4, 5]));
    assert_eq!(result.best_match_node_id, tc.arena.node(c).id);
    assert!(
        matched_device_indices(&tc, &result).equal(&Tensor::from_slice(&[10i64, 11, 12, 13, 14]))
    );
}

#[test]
fn match_end_refresh_moves_the_swa_window_run() {
    let mut tc = swa_match_core(/* window = */ 2);
    let root = tc.arena.root();
    let a = tc.add_new_node_(
        root,
        /* key = */ vec![1, 2],
        &Tensor::from_slice(&[10i64, 11]),
        /* priority = */ 0,
        /* extra_key = */ None,
    );
    let b = tc.add_new_node_(
        a,
        /* key = */ vec![3],
        &Tensor::from_slice(&[12i64]),
        /* priority = */ 0,
        /* extra_key = */ None,
    );
    let c = tc.add_new_node_(
        b,
        /* key = */ vec![4],
        &Tensor::from_slice(&[13i64]),
        /* priority = */ 0,
        /* extra_key = */ None,
    );
    let s = tc.add_new_node_(
        root,
        /* key = */ vec![9],
        &Tensor::from_slice(&[19i64]),
        /* priority = */ 0,
        /* extra_key = */ None,
    );
    for node in [c, b, a, s] {
        set_swa_device_and_list(&mut tc, node);
    }
    let result = tc.match_prefix(&match_params(&vec![1, 2, 3, 4]));
    assert_eq!(result.best_match_node_id, tc.arena.node(c).id);
    // The walk window is sliding_window_size + page_size = 3: c, b, and
    // the straddling a become the MRU run; the sentinel s stays behind.
    let order: Vec<NodeIdx_> = tc.device_lru_list(SWA).iter().collect();
    assert_eq!(order, vec![c, b, a, s]);
}

#[test]
fn match_prefix_with_hicache_reports_swa_host_hits() {
    // a(SWA device) -> b(Full host-only, SWA host-only): the best match
    // advances onto b and finalize reports b's SWA host span.
    let mut tc = swa_match_core(/* window = */ 4);
    tc.set_hicache_enabled();
    let root = tc.arena.root();
    let a = tc.add_new_node_(
        root,
        /* key = */ vec![1, 2],
        &Tensor::from_slice(&[10i64, 11]),
        /* priority = */ 0,
        /* extra_key = */ None,
    );
    let b = tc.add_new_node_(
        a,
        /* key = */ vec![3],
        &Tensor::from_slice(&[12i64]),
        /* priority = */ 0,
        /* extra_key = */ None,
    );
    let taken = tc.arena.take_device_value(b, FULL);
    tc.arena.set_host_value(b, FULL, taken);
    set_swa_device_and_list(&mut tc, a);
    tc.arena
        .node_mut(b)
        .state_mut_(ValueSlotIdx::host(SWA))
        .value = Some(Tensor::from_slice(&[0i64]));
    let result = tc.match_prefix(&match_params(&vec![1, 2, 3]));
    assert_eq!(result.best_match_node_id, tc.arena.node(b).id);
    assert_eq!(result.last_device_node_id, tc.arena.node(a).id);
    assert_eq!(result.host_hit_length, 1);
    assert_eq!(result.swa_host_hit_length, 1);
}

#[test]
fn touch_node_walkdown_keeps_the_swa_lru_order() {
    let mut tc = swa_match_core(/* window = */ 2);
    let root = tc.arena.root();
    let a = tc.add_new_node_(
        root,
        /* key = */ vec![1],
        &Tensor::from_slice(&[10i64]),
        /* priority = */ 0,
        /* extra_key = */ None,
    );
    let b = tc.add_new_node_(
        root,
        /* key = */ vec![2],
        &Tensor::from_slice(&[11i64]),
        /* priority = */ 0,
        /* extra_key = */ None,
    );
    set_swa_device_and_list(&mut tc, a);
    set_swa_device_and_list(&mut tc, b);
    // The SWA walk-down refresh is a no-op: touching the LRU-tail node
    // must not move it (window-bounded refresh runs at match/insert end).
    tc.touch_node_(a);
    let order: Vec<NodeIdx_> = tc.device_lru_list(SWA).iter().collect();
    assert_eq!(order, vec![b, a]);
}

#[test]
fn repeated_deep_swa_matches_keep_the_tree_sane() {
    let mut tc = swa_match_core(/* window = */ 2);
    let root = tc.arena.root();
    let a = tc.add_new_node_(
        root,
        /* key = */ vec![1, 2],
        &Tensor::from_slice(&[10i64, 11]),
        /* priority = */ 0,
        /* extra_key = */ None,
    );
    let b = tc.add_new_node_(
        a,
        /* key = */ vec![3],
        &Tensor::from_slice(&[12i64]),
        /* priority = */ 0,
        /* extra_key = */ None,
    );
    let c = tc.add_new_node_(
        b,
        /* key = */ vec![4],
        &Tensor::from_slice(&[13i64]),
        /* priority = */ 0,
        /* extra_key = */ None,
    );
    let s = tc.add_new_node_(
        root,
        /* key = */ vec![9],
        &Tensor::from_slice(&[19i64]),
        /* priority = */ 0,
        /* extra_key = */ None,
    );
    // The size-accounted store keeps the SWA bookkeeping sanity-checkable.
    for node in [c, b, a, s] {
        let len = tc.arena.node(node).key.atom_len();
        tc.set_component_device_value(
            tc.arena.node(node).id,
            SWA,
            Tensor::from_slice(&vec![0i64; len]),
        )
        .expect("live test node");
    }
    for _ in 0..3 {
        let result = tc.match_prefix(&match_params(&vec![1, 2, 3, 4]));
        assert!(
            matched_device_indices(&tc, &result).equal(&Tensor::from_slice(&[10i64, 11, 12, 13]))
        );
        tc.sanity_check(&[], &[]);
    }
}

#[test]
fn swa_host_backed_node_advances_best_match_but_keeps_the_device_anchor() {
    let mut tc = swa_match_core(/* window = */ 2);
    tc.set_hicache_enabled();
    // A wired host SWA pool makes host-only SWA gate the device match again.
    tc.set_has_swa_host_pool();
    let root = tc.arena.root();
    let a = tc.add_new_node_(
        root,
        /* key = */ vec![1, 2],
        &Tensor::from_slice(&[10i64, 11]),
        /* priority = */ 0,
        /* extra_key = */ None,
    );
    let b = tc.add_new_node_(
        a,
        /* key = */ vec![3],
        &Tensor::from_slice(&[12i64]),
        /* priority = */ 0,
        /* extra_key = */ None,
    );
    set_swa_device_and_list(&mut tc, a);
    tc.arena
        .node_mut(b)
        .state_mut_(ValueSlotIdx::host(SWA))
        .value = Some(Tensor::from_slice(&[0i64]));
    tc.host_lru_list_mut(SWA).insert_mru(b);
    let result = tc.match_prefix(&match_params(&vec![1, 2, 3]));
    assert!(matched_device_indices(&tc, &result).equal(&Tensor::from_slice(&[10i64, 11])));
    assert_eq!(result.last_device_node_id, tc.arena.node(a).id);
    assert_eq!(result.best_match_node_id, tc.arena.node(b).id);
    assert_eq!(result.host_hit_length, 0);
    assert_eq!(result.swa_host_hit_length, 1);
}

fn insert_params<'k>(key: &'k Vec<i64>, value: &[i64]) -> InsertParams<'k, Vec<i64>> {
    InsertParams {
        rotation_base: None,
        key,
        namespace: Default::default(),
        value: Tensor::from_slice(value),
        mamba_value: None,
        mamba_host_value: None,
        allow_missing_mamba: false,
        prev_prefix_len: 0,
        swa_evicted_seqlen: 0,
        swa_branching_seqlen: None,
        inserted_len: 0,
        priority: 0,
        session_id: None,
        track_adopted_ranges: false,
    }
}

#[test]
fn rotation_phase_counts_the_pages_above_the_node() {
    for page_size in [1, 4, 64] {
        for rotation_base in [0, 2] {
            let params = CacheInitParams {
                page_size,
                ..Default::default()
            };
            let mut tc: UnifiedTreeCore<Vec<i64>> = UnifiedTreeCore::new(params, vec![FULL]);
            let tokens: Vec<i64> = (0..4 * page_size as i64).collect();
            let mut sibling = tokens[..3 * page_size].to_vec();
            sibling.extend((1000..).take(page_size));
            let mut short_branch = tokens[..page_size].to_vec();
            short_branch.extend((2000..).take(page_size));
            for key in [&tokens, &sibling, &short_branch] {
                tc.insert(&InsertParams {
                    rotation_base: Some(rotation_base),
                    ..insert_params(key, key)
                });
            }
            for (key, prefix_pages) in [
                (tokens[..page_size].to_vec(), 0),
                (tokens[..3 * page_size].to_vec(), 1),
                (tokens.clone(), 3),
                (sibling.clone(), 3),
                (short_branch.clone(), 1),
            ] {
                let node = tc.match_prefix(&match_params(&key)).last_device_node_id;
                assert_eq!(
                    tc.rotation_phase_of(node).unwrap(),
                    Some(rotation_base + prefix_pages),
                    "page_size={page_size} rotation_base={rotation_base}"
                );
            }
            assert_eq!(
                tc.rotation_phase_of(tc.root_node_handle(None)).unwrap(),
                None
            );
        }
    }
}

#[test]
fn unsharded_node_has_no_rotation_phase() {
    let mut tc = core();
    let key = vec![1, 2, 3];
    tc.insert(&insert_params(&key, &[10, 11, 12]));
    let node = tc.match_prefix(&match_params(&key)).last_device_node_id;
    assert_eq!(tc.rotation_phase_of(node).unwrap(), None);
}

fn tracked_insert_params<'k>(key: &'k Vec<i64>, value: &[i64]) -> InsertParams<'k, Vec<i64>> {
    InsertParams {
        rotation_base: None,
        track_adopted_ranges: true,
        ..insert_params(key, value)
    }
}

fn tlru_core(tail_budget: usize) -> UnifiedTreeCore<Vec<i64>> {
    UnifiedTreeCore::new(
        CacheInitParams {
            eviction_policy: "tlru".to_string(),
            tlru_tail_budget: tail_budget,
            ..Default::default()
        },
        vec![FULL],
    )
}

fn tlru_lens(tc: &UnifiedTreeCore<Vec<i64>>, node_id: NodeId) -> (usize, usize) {
    let node = tc.arena.node(tc.arena.resolve(node_id).expect("live node"));
    (node.tlru_cached_prefix_len, node.tlru_history_len)
}

#[test]
fn tlru_device_splits_inherit_branch_history_without_changing_suffix_depth() {
    let mut tc = tlru_core(2);
    let a = tc
        .insert(&insert_params(
            &vec![1, 2, 3, 4, 5, 6],
            &[10, 11, 12, 13, 14, 15],
        ))
        .last_device_node_id
        .expect("inserted device node");
    let b = tc
        .insert(&insert_params(
            &vec![1, 2, 3, 4, 5, 6, 7, 8],
            &[10, 11, 12, 13, 14, 15, 16, 17],
        ))
        .last_device_node_id
        .expect("inserted device node");
    assert_eq!(tlru_lens(&tc, a), (6, 8));
    assert_eq!(tlru_lens(&tc, b), (8, 8));
    let sibling = tc
        .insert(&insert_params(&vec![1, 2, 9, 10], &[20, 21, 22, 23]))
        .last_device_node_id
        .expect("inserted device node");
    let prefix = tc.arena.node(tc.arena.resolve(a).unwrap()).parent();
    let prefix_id = tc.arena.node(prefix).id;
    assert_eq!(tlru_lens(&tc, prefix_id), (2, 8));
    assert_eq!(tlru_lens(&tc, a), (6, 8));
    assert_eq!(tlru_lens(&tc, b), (8, 8));
    assert_eq!(tlru_lens(&tc, sibling), (4, 4));

    // Tail removal must not turn the ancestor's historical depth into its
    // shorter current residency. Otherwise each subsequent pass over-trims.
    tc.evict_device_leaf(b, false).expect("unlocked leaf");
    assert!(tc.arena.resolve(b).is_err());
    assert_eq!(tlru_lens(&tc, a), (6, 8));
    assert_eq!(tlru_lens(&tc, prefix_id), (2, 8));

    // A longer extension raises only its own ancestry, not the other branch.
    let extended = tc
        .insert(&insert_params(
            &vec![1, 2, 9, 10, 11, 12, 13, 14, 15, 16],
            &[20, 21, 22, 23, 24, 25, 26, 27, 28, 29],
        ))
        .last_device_node_id
        .expect("inserted device node");
    assert_eq!(tlru_lens(&tc, extended), (10, 10));
    assert_eq!(tlru_lens(&tc, sibling), (4, 10));
    assert_eq!(tlru_lens(&tc, prefix_id), (2, 10));
    assert_eq!(tlru_lens(&tc, a), (6, 8));
    tc.sanity_check(&[], &[]);
}

#[test]
fn tlru_repeated_small_evictions_stop_trimming_at_the_historical_tail_budget() {
    let mut tc = tlru_core(2);
    let older = tc
        .insert(&insert_params(&vec![90, 91, 92, 93], &[90, 91, 92, 93]))
        .last_device_node_id
        .expect("inserted device node");
    let mut chain = Vec::new();
    for size in [2, 4, 6, 8] {
        let key: Vec<i64> = (1..=size).collect();
        let values: Vec<i64> = (10..10 + size).collect();
        chain.push(
            tc.insert(&insert_params(&key, &values))
                .last_device_node_id
                .expect("inserted device node"),
        );
    }
    // The newest two-token tail is safe; the old four-token branch is not.
    // After the tail is gone, history remains eight and ordinary recency
    // chooses the old branch rather than stripping another two tail tokens.
    for expected in [chain[3], older] {
        tc.evict_device_start(FULL, 1);
        let (candidate, step) = tc.evict_device_next_node(FULL, &HashMap::new());
        assert!(step.device_frees.is_empty());
        assert_eq!(candidate, Some(expected));
        let (_, freed) = tc
            .evict_device_leaf(expected, false)
            .expect("unlocked leaf");
        assert!(freed.tracker[&FULL] > 0);
        tc.evict_device_end(FULL);
        assert_eq!(tlru_lens(&tc, chain[2]), (6, 8));
        tc.sanity_check(&[], &[]);
    }
}

#[test]
fn tlru_host_insert_and_split_keep_history_after_host_tail_reclamation() {
    let mut tc = tlru_core(2);
    let root_id = tc.arena.node(tc.arena.root()).id;
    let a = tc
        .insert_host(
            root_id,
            None,
            vec![1, 2, 3, 4, 5, 6],
            Tensor::from_slice(&[100i64, 101, 102, 103, 104, 105]),
            (0..6).map(|i| format!("h{i}")).collect(),
        )
        .unwrap()
        .inserted_host_node
        .unwrap();
    let b = tc
        .insert_host(
            a,
            None,
            vec![7, 8],
            Tensor::from_slice(&[106i64, 107]),
            vec!["h6".to_string(), "h7".to_string()],
        )
        .unwrap()
        .inserted_host_node
        .unwrap();
    assert_eq!(tlru_lens(&tc, a), (6, 8));
    assert_eq!(tlru_lens(&tc, b), (8, 8));
    let reclaimed = tc.drive_host_eviction(FULL, 1);
    assert_eq!(reclaimed.tracker[&FULL], 2);
    assert!(tc.arena.resolve(b).is_err());
    assert_eq!(tlru_lens(&tc, a), (6, 8));
    let branch = tc
        .insert_host(
            root_id,
            None,
            vec![1, 2, 9, 10],
            Tensor::from_slice(&[200i64, 201, 202, 203]),
            (0..4).map(|i| format!("g{i}")).collect(),
        )
        .unwrap()
        .inserted_host_node
        .unwrap();
    let prefix = tc.arena.node(tc.arena.resolve(a).unwrap()).parent();
    assert_eq!(tlru_lens(&tc, tc.arena.node(prefix).id), (2, 8));
    assert_eq!(tlru_lens(&tc, a), (6, 8));
    assert_eq!(tlru_lens(&tc, branch), (4, 4));
    assert_eq!(tlru_lens(&tc, root_id), (0, 8));
    tc.sanity_check(&[], &[]);
}

#[test]
fn tlru_reused_node_slots_and_reset_do_not_inherit_old_branch_history() {
    let mut tc = tlru_core(2);
    let old = tc
        .insert(&insert_params(
            &vec![1, 2, 3, 4, 5, 6],
            &[10, 11, 12, 13, 14, 15],
        ))
        .last_device_node_id
        .expect("inserted device node");
    let old_slot = tc.arena.resolve(old).unwrap();
    tc.evict_device_leaf(old, false).expect("unlocked leaf");
    let fresh = tc
        .insert(&insert_params(&vec![9, 8], &[90, 80]))
        .last_device_node_id
        .expect("inserted device node");
    assert_eq!(tc.arena.resolve(fresh).unwrap(), old_slot);
    assert!(tc.arena.resolve(old).is_err());
    assert_eq!(tlru_lens(&tc, fresh), (2, 2));
    assert_eq!(tlru_lens(&tc, tc.arena.node(tc.arena.root()).id), (0, 6));
    tc.reset();
    assert!(tc.arena.resolve(fresh).is_err());
    assert_eq!(tlru_lens(&tc, tc.arena.node(tc.arena.root()).id), (0, 0));
    let after_reset = tc
        .insert(&insert_params(&vec![7], &[70]))
        .last_device_node_id
        .expect("inserted device node");
    assert_eq!(tlru_lens(&tc, after_reset), (1, 1));
    assert_eq!(tlru_lens(&tc, tc.arena.node(tc.arena.root()).id), (0, 1));
    tc.sanity_check(&[], &[]);
}

#[test]
fn non_tlru_policies_leave_history_bookkeeping_disabled_for_both_tiers() {
    for policy in ["lru", "slru", "priority"] {
        let mut tc = UnifiedTreeCore::new(
            CacheInitParams {
                eviction_policy: policy.to_string(),
                tlru_tail_budget: usize::MAX,
                ..Default::default()
            },
            vec![FULL],
        );
        tc.insert(&insert_params(&vec![1, 2, 3, 4], &[10, 11, 12, 13]));
        tc.insert(&insert_params(&vec![1, 2, 9], &[20, 21, 29]));
        tc.insert_host(
            tc.arena.node(tc.arena.root()).id,
            None,
            vec![8, 9],
            Tensor::from_slice(&[80i64, 90]),
            vec!["h0".to_string(), "h1".to_string()],
        )
        .unwrap();
        for node in tc.collect_all_nodes_() {
            let node = tc.arena.node(node);
            assert_eq!(node.tlru_cached_prefix_len, 0, "{policy}");
            assert_eq!(node.tlru_history_len, 0, "{policy}");
        }
        tc.sanity_check(&[], &[]);
    }
}

#[test]
fn adopted_ranges_are_opt_in_and_coalesce() {
    let mut untracked = InsertResult::default();
    untracked.record_adopted_range(FULL, 0, 2);
    assert_eq!(untracked.adopted_ranges, None);

    let mut tracked = InsertResult {
        adopted_ranges: Some(HashMap::new()),
        ..InsertResult::default()
    };
    tracked.record_adopted_range(FULL, 2, 4);
    tracked.record_adopted_range(FULL, 4, 6);
    tracked.record_adopted_range(FULL, 8, 10);
    tracked.record_adopted_range(FULL, 7, 9);
    tracked.record_adopted_range(SWA, 3, 3);
    assert_eq!(
        tracked.adopted_ranges.as_ref().unwrap()[&FULL],
        [(2, 6), (7, 10)]
    );
    assert!(!tracked.adopted_ranges.as_ref().unwrap().contains_key(&SWA));
}

#[test]
fn insert_reports_new_and_unevicted_full_ranges() {
    let mut tc = core();
    let first = tc.insert(&tracked_insert_params(&vec![1, 2, 3], &[10, 11, 12]));
    assert_eq!(first.adopted_ranges.as_ref().unwrap()[&FULL], [(0, 3)]);

    let leaf = tc
        .match_prefix(&match_params(&vec![1, 2, 3]))
        .best_match_node_id;
    let leaf = tc.arena.resolve(leaf).expect("live test node");
    let _ = tc.arena.take_device_value(leaf, FULL);
    tc.component_state_mut(FULL).evictable_size = 0;
    tc.evictable_device_leaves.discard(leaf);

    let restored = tc.insert(&tracked_insert_params(&vec![1, 2, 3, 4], &[20, 21, 22, 23]));
    assert_eq!(restored.adopted_ranges.as_ref().unwrap()[&FULL], [(0, 4)]);
}

fn insert_params_in_namespace<'a>(
    key: &'a Vec<i64>,
    value: &[i64],
    extra_key: Option<&'a str>,
    cache_salt: Option<&'a str>,
) -> InsertParams<'a, Vec<i64>> {
    InsertParams {
        rotation_base: None,
        namespace: KeyNamespaceRef::new(extra_key, cache_salt),
        ..insert_params(key, value)
    }
}

#[test]
fn insert_creates_a_leaf_and_matches_back() {
    let mut tc = core();
    let result = tc.insert(&insert_params(&vec![1, 2, 3], &[10, 11, 12]));
    assert_eq!(result.prefix_len, 0);
    assert!(!result.mamba_exist);
    assert!(result.cache_actions.is_empty());
    assert_eq!(tc.evictable_size_(FULL), 3);
    let matched = tc.match_prefix(&match_params(&vec![1, 2, 3]));
    assert_eq!(result.last_device_node_id, Some(matched.best_match_node_id));
    assert!(matched_device_indices(&tc, &matched).equal(&Tensor::from_slice(&[10i64, 11, 12])));
}

#[test]
fn insert_full_overlap_frees_the_duplicates() {
    let mut tc = core();
    tc.insert(&insert_params(&vec![1, 2, 3], &[10, 11, 12]));
    let result = tc.insert(&insert_params(&vec![1, 2, 3], &[20, 21, 22]));
    assert_eq!(result.prefix_len, 3);
    // Nothing was consumed by any component: the whole overlap is duplicate.
    let [action] = result.cache_actions.as_slice() else {
        panic!(
            "expected one FreeDeviceKV action, got {:?}",
            action_kinds(&result.cache_actions)
        );
    };
    let FreeDeviceKV { indices: freed } = expect_action::<FreeDeviceKV>(action.as_ref());
    assert_eq!(freed.len(), 1);
    assert!(freed[0].equal(&Tensor::from_slice(&[20i64, 21, 22])));
}

#[test]
fn insert_prev_prefix_len_narrows_the_dup_window() {
    let mut tc = core();
    tc.insert(&insert_params(&vec![1, 2, 3], &[10, 11, 12]));
    let result = tc.insert(&InsertParams {
        rotation_base: None,
        prev_prefix_len: 2,
        ..insert_params(&vec![1, 2, 3], &[20, 21, 22])
    });
    let [action] = result.cache_actions.as_slice() else {
        panic!(
            "expected one FreeDeviceKV action, got {:?}",
            action_kinds(&result.cache_actions)
        );
    };
    let FreeDeviceKV { indices: freed } = expect_action::<FreeDeviceKV>(action.as_ref());
    assert!(freed[0].equal(&Tensor::from_slice(&[22i64])));
}

#[test]
fn insert_extends_an_existing_prefix() {
    let mut tc = core();
    tc.insert(&insert_params(&vec![1, 2, 3], &[10, 11, 12]));
    let result = tc.insert(&insert_params(&vec![1, 2, 3, 4, 5], &[20, 21, 22, 13, 14]));
    assert_eq!(result.prefix_len, 3);
    // The existing node's overlap is duplicate; the new suffix is kept.
    let [action] = result.cache_actions.as_slice() else {
        panic!(
            "expected one FreeDeviceKV action, got {:?}",
            action_kinds(&result.cache_actions)
        );
    };
    let FreeDeviceKV { indices: freed } = expect_action::<FreeDeviceKV>(action.as_ref());
    assert_eq!(freed.len(), 1);
    assert!(freed[0].equal(&Tensor::from_slice(&[20i64, 21, 22])));
    let matched = tc.match_prefix(&match_params(&vec![1, 2, 3, 4, 5]));
    assert!(
        matched_device_indices(&tc, &matched).equal(&Tensor::from_slice(&[10i64, 11, 12, 13, 14]))
    );
}

#[test]
fn insert_prev_prefix_len_spans_a_multi_node_walk() {
    let mut tc = core();
    tc.insert(&insert_params(&vec![1, 2, 3], &[10, 11, 12]));
    tc.insert(&insert_params(&vec![1, 2, 3, 4, 5], &[20, 21, 22, 13, 14]));
    // The request already matched [1,2,3]: only the second node's overlap
    // is duplicate.
    let result = tc.insert(&InsertParams {
        rotation_base: None,
        prev_prefix_len: 3,
        ..insert_params(&vec![1, 2, 3, 4, 5], &[30, 31, 32, 33, 34])
    });
    assert_eq!(result.prefix_len, 5);
    let [action] = result.cache_actions.as_slice() else {
        panic!(
            "expected one FreeDeviceKV action, got {:?}",
            action_kinds(&result.cache_actions)
        );
    };
    let FreeDeviceKV { indices: freed } = expect_action::<FreeDeviceKV>(action.as_ref());
    assert_eq!(freed.len(), 1);
    assert!(freed[0].equal(&Tensor::from_slice(&[33i64, 34])));
}

#[test]
fn insert_prev_prefix_len_narrows_mid_node_on_a_multi_node_walk() {
    let mut tc = core();
    tc.insert(&insert_params(&vec![1, 2, 3], &[10, 11, 12]));
    tc.insert(&insert_params(&vec![1, 2, 3, 4, 5], &[20, 21, 22, 13, 14]));
    // prev_prefix_len 4 lands mid second node: only its last token is duplicate.
    let result = tc.insert(&InsertParams {
        rotation_base: None,
        prev_prefix_len: 4,
        ..insert_params(&vec![1, 2, 3, 4, 5], &[30, 31, 32, 33, 34])
    });
    assert_eq!(result.prefix_len, 5);
    let [action] = result.cache_actions.as_slice() else {
        panic!(
            "expected one FreeDeviceKV action, got {:?}",
            action_kinds(&result.cache_actions)
        );
    };
    let FreeDeviceKV { indices: freed } = expect_action::<FreeDeviceKV>(action.as_ref());
    assert_eq!(freed.len(), 1);
    assert!(freed[0].equal(&Tensor::from_slice(&[34i64])));
}

#[test]
fn insert_splits_on_a_partial_overlap() {
    let mut tc = core();
    tc.insert(&insert_params(&vec![1, 2, 3], &[10, 11, 12]));
    let result = tc.insert(&insert_params(&vec![1, 2, 9], &[20, 21, 29]));
    assert_eq!(result.prefix_len, 2);
    // Both suffixes live under the split prefix node.
    let matched = tc.match_prefix(&match_params(&vec![1, 2, 9]));
    assert!(matched_device_indices(&tc, &matched).equal(&Tensor::from_slice(&[10i64, 11, 29])));
    let matched = tc.match_prefix(&match_params(&vec![1, 2, 3]));
    assert!(matched_device_indices(&tc, &matched).equal(&Tensor::from_slice(&[10i64, 11, 12])));
}

#[test]
fn insert_unevicts_a_tombstoned_node() {
    let mut tc = core();
    tc.insert(&insert_params(&vec![1, 2], &[10, 11]));
    let a = tc
        .match_prefix(&match_params(&vec![1, 2]))
        .best_match_node_id;
    let _ = tc
        .arena
        .take_device_value(tc.arena.resolve(a).expect("live test node"), FULL);
    tc.component_state_mut(FULL).evictable_size = 0;
    tc.evictable_device_leaves
        .discard(tc.arena.resolve(a).expect("live test node"));
    let result = tc.insert(&insert_params(&vec![1, 2], &[20, 21]));
    assert_eq!(result.prefix_len, 2);
    // The fresh KV revives the node; nothing is duplicate.
    assert!(result.cache_actions.is_empty());
    assert!(
        tc.arena
            .device_value(tc.arena.resolve(a).expect("live test node"), FULL)
            .equal(&Tensor::from_slice(&[20i64, 21]))
    );
    assert_eq!(tc.evictable_size_(FULL), 2);
    assert!(
        tc.evictable_device_leaves
            .contains(tc.arena.resolve(a).expect("live test node"))
    );
}

#[test]
fn insert_priority_floor_applies_along_the_path() {
    let mut tc = core();
    tc.insert(&insert_params(&vec![1, 2], &[10, 11]));
    let a = tc
        .match_prefix(&match_params(&vec![1, 2]))
        .best_match_node_id;
    tc.insert(&InsertParams {
        rotation_base: None,
        priority: 5,
        ..insert_params(&vec![1, 2], &[20, 21])
    });
    assert_eq!(
        tc.arena
            .node(tc.arena.resolve(a).expect("live test node"))
            .priority,
        5
    );
}

#[test]
fn insert_below_the_hit_watermark_skips_the_hit_count() {
    let mut tc = core();
    tc.insert(&insert_params(&vec![1, 2], &[10, 11]));
    let a = tc
        .match_prefix(&match_params(&vec![1, 2]))
        .best_match_node_id;
    let hits_before = tc
        .arena
        .node(tc.arena.resolve(a).expect("live test node"))
        .hit_count;
    tc.insert(&InsertParams {
        rotation_base: None,
        inserted_len: 2,
        ..insert_params(&vec![1, 2], &[20, 21])
    });
    assert_eq!(
        tc.arena
            .node(tc.arena.resolve(a).expect("live test node"))
            .hit_count,
        hits_before
    );
}

#[test]
fn insert_extension_bumps_the_traversed_node_hit_count_once() {
    let mut tc = core();
    tc.insert(&insert_params(&vec![1, 2, 3], &[10, 11, 12]));
    let a = tc
        .match_prefix(&match_params(&vec![1, 2, 3]))
        .best_match_node_id;
    let hits_before = tc
        .arena
        .node(tc.arena.resolve(a).expect("live test node"))
        .hit_count;
    tc.insert(&insert_params(&vec![1, 2, 3, 4, 5], &[20, 21, 22, 13, 14]));
    assert_eq!(
        tc.arena
            .node(tc.arena.resolve(a).expect("live test node"))
            .hit_count,
        hits_before + 1
    );
}

#[test]
fn insert_full_overlap_bumps_the_hit_count_once() {
    let mut tc = core();
    tc.insert(&insert_params(&vec![1, 2, 3], &[10, 11, 12]));
    let a = tc
        .match_prefix(&match_params(&vec![1, 2, 3]))
        .best_match_node_id;
    let hits_before = tc
        .arena
        .node(tc.arena.resolve(a).expect("live test node"))
        .hit_count;
    // The walk already counted the full overlap; the target is no new leaf.
    tc.insert(&insert_params(&vec![1, 2, 3], &[20, 21, 22]));
    assert_eq!(
        tc.arena
            .node(tc.arena.resolve(a).expect("live test node"))
            .hit_count,
        hits_before + 1
    );
}

#[test]
fn insert_threshold_crossing_emits_the_backup_kv_action() {
    let params = CacheInitParams {
        write_through_threshold: 1,
        ..Default::default()
    };
    let mut tc: UnifiedTreeCore<Vec<i64>> = UnifiedTreeCore::new(params, vec![FULL]);
    tc.set_hicache_enabled();
    let result = tc.insert(&insert_params(&vec![1, 2, 3], &[10, 11, 12]));
    let leaf = tc
        .match_prefix(&match_params(&vec![1, 2, 3]))
        .best_match_node_id;
    let backups: Vec<_> = result
        .cache_actions
        .iter()
        .filter_map(|action| {
            action
                .as_any()
                .downcast_ref::<BackupKV>()
                .map(|backup| backup.node_ids.clone())
        })
        .collect();
    assert_eq!(backups, vec![vec![leaf]]);
}

#[test]
fn external_linker_hashes_new_nodes_and_triggers_offload_action() {
    let params = CacheInitParams {
        page_size: 2,
        write_through_threshold: 1,
        ..Default::default()
    };
    let mut tc: UnifiedTreeCore<Vec<i64>> = UnifiedTreeCore::new(params, vec![FULL]);
    tc.set_enable_external_cache_linker(true).unwrap();

    let result = tc.insert(&insert_params(&vec![1, 2], &[10, 11]));
    let leaf = result.last_device_node_id.unwrap();
    assert!(result.cache_actions.iter().any(|action| {
        matches!(action.as_any().downcast_ref::<BackupKV>(), Some(backup) if backup.node_ids == vec![leaf])
    }));

    let transfers = tc
        .build_external_linker_offload_transfers(leaf)
        .unwrap()
        .unwrap();
    assert_eq!(transfers.len(), 1);
    assert_eq!(transfers[0].name, PoolName::Kv);
    assert_eq!(transfers[0].hit_policy, PoolHitPolicy::AllPages);
    assert!(
        transfers[0]
            .device_indices
            .as_ref()
            .unwrap()
            .equal(&Tensor::from_slice(&[10i64, 11]))
    );
    assert_eq!(
        transfers[0].keys,
        tc.arena
            .node(tc.arena.resolve(leaf).expect("live test node"))
            .hash_value
            .clone()
    );
}

#[test]
fn external_linker_swa_offload_uses_complete_trailing_pages() {
    let params = CacheInitParams {
        page_size: 2,
        swa_sliding_window_size: Some(4),
        ..Default::default()
    };
    let mut tc: UnifiedTreeCore<Vec<i64>> = UnifiedTreeCore::new(params, vec![FULL, SWA]);
    tc.set_enable_external_cache_linker(true).unwrap();
    let root = tc.arena.root();
    let node = tc.add_new_node_(
        root,
        vec![1, 2, 3, 4, 5, 6],
        &Tensor::from_slice(&[10i64, 11, 12, 13, 14, 15]),
        0,
        None,
    );
    tc.arena.node_mut(node).values[SWA.idx()].value =
        Some(Tensor::from_slice(&[20i64, 21, 22, 23, 24]));

    let transfers = tc
        .build_external_linker_offload_transfers(tc.arena.node(node).id)
        .unwrap()
        .unwrap();
    assert_eq!(transfers.len(), 2);
    assert_eq!(transfers[0].name, PoolName::Kv);
    assert_eq!(transfers[1].name, PoolName::Swa);
    assert_eq!(transfers[1].hit_policy, PoolHitPolicy::TrailingPages);
    assert!(
        transfers[1]
            .device_indices
            .as_ref()
            .unwrap()
            .equal(&Tensor::from_slice(&[21i64, 22, 23, 24]))
    );
    assert_eq!(
        transfers[1].keys.as_ref().unwrap(),
        &tc.arena.node(node).hash_value.as_ref().unwrap()[1..]
    );
}

#[test]
fn external_linker_state_follows_load_offload_and_split_lifecycle() {
    let mut tc = core();
    tc.set_enable_external_cache_linker(true).unwrap();
    tc.insert(&insert_params(&vec![1, 2], &[10, 11]));
    tc.insert(&insert_params(&vec![1, 2, 3, 4], &[10, 11, 12, 13]));
    let anchor = tc
        .match_prefix(&match_params(&vec![1, 2]))
        .best_match_node_id;
    let leaf = tc
        .match_prefix(&match_params(&vec![1, 2, 3, 4]))
        .best_match_node_id;

    tc.mark_external_cache_stored_path(leaf, anchor).unwrap();
    assert!(
        tc.arena
            .node(tc.arena.resolve(leaf).expect("live test node"))
            .external_cache_stored
    );
    assert!(
        !tc.arena
            .node(tc.arena.resolve(anchor).expect("live test node"))
            .external_cache_stored
    );
    assert!(
        tc.build_external_linker_offload_transfers(leaf)
            .unwrap()
            .is_none()
    );
    assert!(matches!(
        tc.mark_external_linker_offload_pending(leaf),
        Err(TreeCoreRuntimeError::InvalidExternalCacheOffloadState {
            node_id,
            stored: true,
            pending_id: None,
        }) if node_id == leaf
    ));

    let leaf_idx = tc.arena.resolve(leaf).expect("live test node");
    tc.arena.node_mut(leaf_idx).external_cache_stored = false;
    tc.mark_external_linker_offload_pending(leaf).unwrap();
    assert!(
        tc.build_external_linker_offload_transfers(leaf)
            .unwrap()
            .is_none()
    );
    assert!(matches!(
        tc.mark_external_linker_offload_pending(leaf),
        Err(TreeCoreRuntimeError::InvalidExternalCacheOffloadState {
            node_id,
            stored: false,
            pending_id: Some(pending_id),
        }) if node_id == leaf && pending_id == leaf
    ));
    let (new_parent, action) = tc.split_node_(leaf_idx, 1);
    let new_parent_handle = tc.arena.node(new_parent).id;
    assert!(action.is_some());
    assert!(!tc.arena.node(new_parent).external_cache_stored);
    assert!(!tc.arena.node(leaf_idx).external_cache_stored);

    tc.insert(&insert_params(&vec![9], &[19]));
    let independent = tc.match_prefix(&match_params(&vec![9])).best_match_node_id;
    tc.mark_external_linker_offload_pending(independent)
        .unwrap();
    assert!(matches!(
        tc.finish_external_linker_offload(&[independent, new_parent_handle], independent, false),
        Err(TreeCoreRuntimeError::InvalidExternalCacheOffloadState {
            node_id,
            stored: false,
            pending_id: Some(pending_id),
        }) if node_id == new_parent_handle && pending_id == leaf
    ));
    assert_eq!(
        tc.arena
            .node(tc.arena.resolve(independent).expect("live test node"))
            .write_through_pending_id,
        Some(independent)
    );
    for node_id in [new_parent_handle, leaf] {
        let node = tc
            .arena
            .node(tc.arena.resolve(node_id).expect("live test node"));
        assert_eq!(node.write_through_pending_id, Some(leaf));
        assert!(!node.external_cache_stored);
    }

    tc.finish_external_linker_offload(&[independent], independent, false)
        .unwrap();
    tc.finish_external_linker_offload(&[new_parent_handle, leaf], leaf, false)
        .unwrap();
    for node_id in [new_parent_handle, leaf] {
        let node = tc
            .arena
            .node(tc.arena.resolve(node_id).expect("live test node"));
        assert_eq!(node.write_through_pending_id, None);
        assert!(!node.external_cache_stored);
    }
}

#[test]
fn failed_external_offload_preserves_independently_confirmed_state() {
    let mut tc = core();
    tc.set_enable_external_cache_linker(true).unwrap();
    tc.insert(&insert_params(&vec![1], &[10]));
    tc.insert(&insert_params(&vec![1, 2], &[10, 11]));
    let anchor = tc.match_prefix(&match_params(&vec![1])).best_match_node_id;
    let leaf = tc
        .match_prefix(&match_params(&vec![1, 2]))
        .best_match_node_id;

    tc.mark_external_linker_offload_pending(leaf).unwrap();
    tc.mark_external_cache_stored_path(leaf, anchor).unwrap();
    tc.finish_external_linker_offload(&[leaf], leaf, false)
        .unwrap();

    let leaf = tc
        .arena
        .node(tc.arena.resolve(leaf).expect("live test node"));
    assert_eq!(leaf.write_through_pending_id, None);
    assert!(leaf.external_cache_stored);
}

#[test]
fn external_linker_path_validation_is_atomic() {
    let mut tc = core();
    tc.insert(&insert_params(&vec![1], &[10]));
    tc.insert(&insert_params(&vec![2], &[20]));
    let left = tc.match_prefix(&match_params(&vec![1])).best_match_node_id;
    let right = tc.match_prefix(&match_params(&vec![2])).best_match_node_id;

    assert!(matches!(
        tc.mark_external_cache_stored_path(left, right),
        Err(TreeCoreRuntimeError::ExternalCachePathNotAncestor {
            from_node_id,
            until_node_id,
        }) if from_node_id == left && until_node_id == right
    ));
    assert!(
        !tc.arena
            .node(tc.arena.resolve(left).expect("live test node"))
            .external_cache_stored
    );
}

#[test]
fn mark_write_through_pending_stamps_the_supplied_ack() {
    let mut tc = core();
    tc.insert(&insert_params(&vec![1], &[10]));
    let leaf = tc.match_prefix(&match_params(&vec![1])).best_match_node_id;
    tc.mark_write_through_pending(vec![leaf], /* ack_id = */ leaf)
        .expect("live test node");
    assert_eq!(
        tc.arena
            .node(tc.arena.resolve(leaf).expect("live test node"))
            .write_through_pending_id,
        Some(leaf)
    );
}

#[test]
fn mark_write_through_pending_stamps_one_ack_on_every_published_node() {
    let mut tc = core();
    tc.insert(&insert_params(&vec![1], &[10]));
    tc.insert(&insert_params(&vec![1, 2], &[10, 11]));
    let parent = tc.match_prefix(&match_params(&vec![1])).best_match_node_id;
    let leaf = tc
        .match_prefix(&match_params(&vec![1, 2]))
        .best_match_node_id;

    let published = tc
        .mark_write_through_pending(vec![parent, leaf], /* ack_id = */ leaf)
        .expect("live test nodes");

    assert_eq!(published, vec![parent, leaf]);
    for node_id in [parent, leaf] {
        assert_eq!(
            tc.arena
                .node(tc.arena.resolve(node_id).expect("live test node"))
                .write_through_pending_id,
            Some(leaf)
        );
    }
    tc.finish_write_through(vec![parent, leaf], /* ack_id = */ leaf)
        .expect("live test nodes");
    for node_id in [parent, leaf] {
        assert_eq!(
            tc.arena
                .node(tc.arena.resolve(node_id).expect("live test node"))
                .write_through_pending_id,
            None
        );
    }
}

#[test]
fn mark_write_through_pending_returns_the_published_nodes_ancestors_first() {
    let mut tc = core();
    tc.insert(&insert_params(&vec![1], &[10]));
    tc.insert(&insert_params(&vec![1, 2], &[10, 11]));
    let parent = tc.match_prefix(&match_params(&vec![1])).best_match_node_id;
    let leaf = tc
        .match_prefix(&match_params(&vec![1, 2]))
        .best_match_node_id;

    // The caller merges per-component transfers, whose order is not tree order.
    let published = tc
        .mark_write_through_pending(vec![leaf, parent], /* ack_id = */ leaf)
        .expect("live test nodes");

    assert_eq!(published, vec![parent, leaf]);
}

#[test]
fn finish_write_through_clears_only_the_matching_ack() {
    let mut tc = core();
    tc.insert(&insert_params(&vec![1], &[10]));
    let leaf = tc.match_prefix(&match_params(&vec![1])).best_match_node_id;
    tc.mark_write_through_pending(vec![leaf], /* ack_id = */ leaf)
        .expect("live test node");
    tc.finish_write_through(vec![leaf], /* ack_id = */ 999_999)
        .expect("live test node");
    assert_eq!(
        tc.arena
            .node(tc.arena.resolve(leaf).expect("live test node"))
            .write_through_pending_id,
        Some(leaf)
    );
    tc.finish_write_through(vec![leaf], /* ack_id = */ leaf)
        .expect("live test node");
    assert_eq!(
        tc.arena
            .node(tc.arena.resolve(leaf).expect("live test node"))
            .write_through_pending_id,
        None
    );
}

#[test]
fn backup_kv_action_chains_unbacked_ancestors_first() {
    let mut tc = core();
    tc.insert(&insert_params(&vec![1], &[10]));
    tc.insert(&insert_params(&vec![1, 2], &[10, 11]));
    tc.insert(&insert_params(&vec![1, 2, 3], &[10, 11, 12]));
    let a = tc.match_prefix(&match_params(&vec![1])).best_match_node_id;
    let b = tc
        .match_prefix(&match_params(&vec![1, 2]))
        .best_match_node_id;
    let c = tc
        .match_prefix(&match_params(&vec![1, 2, 3]))
        .best_match_node_id;
    assert_eq!(
        tc.build_backup_kv_action(c).unwrap().node_ids,
        vec![a, b, c]
    );
    let root_id = tc.arena.node(tc.arena.root()).id;
    assert_eq!(
        tc.build_backup_kv_action(root_id).unwrap().node_ids,
        vec![root_id]
    );
    // a is backuped: the chain stops there and orders ancestors first.
    tc.arena.set_host_value(
        tc.arena.resolve(a).expect("live test node"),
        FULL,
        Tensor::from_slice(&[20i64]),
    );
    let action = tc.build_backup_kv_action(c).unwrap();
    assert_eq!(action.node_ids, vec![b, c]);
    let action = tc.build_backup_kv_action_(
        tc.arena.node(tc.arena.resolve(c).expect("live test node")),
        /* write_back = */ true,
    );
    assert_eq!(action.node_ids, vec![c]);
    tc.reset();
    assert!(tc.build_backup_kv_action(c).is_err());
}

#[test]
fn write_back_defers_swa_window_backup_until_eviction() {
    // c(Full unbacked) -> b(Full backed) -> t1(Full backed)
    //                  -> d(Full unbacked) -> t2(Full backed)
    // Every node holds a device-only SWA value inside the window.
    let mut tc = UnifiedTreeCore::new(
        CacheInitParams {
            is_write_back: true,
            enable_hicache: true,
            has_swa_host_pool: true,
            swa_sliding_window_size: Some(8),
            ..Default::default()
        },
        vec![FULL, SWA],
    );
    let (key_t1, key_t2) = (vec![1, 2, 3, 4], vec![1, 2, 5, 6]);
    tc.insert(&insert_params(&key_t1, &[10, 11, 12, 13]));
    tc.insert(&insert_params(&key_t2, &[10, 11, 14, 15]));
    tc.insert(&insert_params(&vec![1, 2, 3], &[10, 11, 12]));
    tc.insert(&insert_params(&vec![1, 2, 5], &[10, 11, 14]));
    let child = |parent, page: &[i64]| {
        tc.arena
            .child_on_page(parent, /* extra_key = */ None, page)
            .expect("child on page")
    };
    let c_idx = child(tc.arena.root(), &[1]);
    let b_idx = child(c_idx, &[3]);
    let t1_idx = child(b_idx, &[4]);
    let d_idx = child(c_idx, &[5]);
    let t2_idx = child(d_idx, &[6]);
    let [c, b, t1, d, t2] = [c_idx, b_idx, t1_idx, d_idx, t2_idx].map(|idx| tc.arena.node(idx).id);
    for idx in [c_idx, b_idx, t1_idx, d_idx, t2_idx] {
        let full = tc.arena.node(idx).device_value(FULL).copy();
        tc.set_component_device_value(tc.arena.node(idx).id, SWA, full.copy())
            .expect("live test node");
        if [b_idx, t1_idx, t2_idx].contains(&idx) {
            tc.arena.set_host_value(idx, FULL, full);
        }
    }

    // Two requests in one batch finish at t1 and t2; neither ack drains.
    for key in [&key_t1, &key_t2] {
        let result = tc.insert(&insert_params(key, &[20, 21, 22, 23]));
        let backups: Vec<&BackupKV> = result
            .cache_actions
            .iter()
            .filter_map(|action| action.as_any().downcast_ref::<BackupKV>())
            .collect();
        assert!(backups.is_empty());
    }

    let pending = |node_id| {
        tc.arena
            .node(tc.arena.resolve(node_id).expect("live test node"))
            .write_through_pending_id
    };
    for node_id in [c, b, t1, d, t2] {
        assert_eq!(pending(node_id), None);
    }
    for idx in [c_idx, b_idx, t1_idx, d_idx, t2_idx] {
        assert!(!tc.arena.node(idx).has_host_value(SWA));
    }
    // Write-back defers the unbacked Full prefix to eviction.
    assert!(
        !tc.arena
            .node(tc.arena.resolve(c).expect("live test node"))
            .backuped()
    );
    assert!(
        !tc.arena
            .node(tc.arena.resolve(d).expect("live test node"))
            .backuped()
    );
}

#[test]
fn buffer_only_insert_lists_each_unbacked_ancestor_once() {
    for (buffer_only, inserted_len) in [(false, 0), (true, 0), (false, 2), (true, 2)] {
        let mut tc = core();
        // One node per token, so the path holds four unbacked nodes.
        for n in 1..=4 {
            let key: Vec<i64> = (0..n).collect();
            tc.insert(&insert_params(&key, &key));
        }
        tc.set_hicache_enabled();
        if buffer_only {
            tc.set_host_memory_buffer_only();
        }
        tc.set_write_through_threshold(1);
        let key: Vec<i64> = (0..5).collect();
        let result = tc.insert(&InsertParams {
            inserted_len,
            ..insert_params(&key, &key)
        });
        let chains: Vec<Vec<NodeId>> = result
            .cache_actions
            .iter()
            .filter_map(|action| action.as_any().downcast_ref::<BackupKV>())
            .map(|backup| backup.node_ids.clone())
            .collect();
        let path: Vec<NodeId> = tc
            .collect_path_info(&[result.last_device_node_id.unwrap()])
            .unwrap()
            .remove(0)
            .iter()
            .map(|node| node.node_id)
            .collect();
        // Nodes the request already inserted are not counted, so the first backup carries them.
        let first = inserted_len + 1;
        let expected: Vec<Vec<NodeId>> = if buffer_only {
            // Later chains stop at the node the walk's previous backup ended on.
            std::iter::once(path[..first].to_vec())
                .chain(path[first..].iter().map(|&node| vec![node]))
                .collect()
        } else {
            (first..=path.len())
                .map(|len| path[..len].to_vec())
                .collect()
        };
        assert_eq!(
            chains, expected,
            "buffer_only={buffer_only} inserted_len={inserted_len}"
        );
    }
}

#[test]
fn backup_kv_action_stops_at_an_externally_stored_or_pending_ancestor() {
    let mut tc = core();
    tc.set_enable_external_cache_linker(true).unwrap();
    tc.insert(&insert_params(&vec![1], &[10]));
    tc.insert(&insert_params(&vec![1, 2], &[10, 11]));
    tc.insert(&insert_params(&vec![1, 2, 3], &[10, 11, 12]));
    let a = tc.match_prefix(&match_params(&vec![1])).best_match_node_id;
    let b = tc
        .match_prefix(&match_params(&vec![1, 2]))
        .best_match_node_id;
    let c = tc
        .match_prefix(&match_params(&vec![1, 2, 3]))
        .best_match_node_id;
    let a_idx = tc.arena.resolve(a).expect("live test node");
    tc.arena.node_mut(a_idx).external_cache_stored = true;

    let action = tc.build_backup_kv_action(c).unwrap();
    assert_eq!(action.node_ids, vec![b, c]);

    tc.arena.node_mut(a_idx).external_cache_stored = false;
    tc.mark_external_linker_offload_pending(a).unwrap();
    let action = tc.build_backup_kv_action(c).unwrap();
    assert_eq!(action.node_ids, vec![b, c]);
}

#[test]
fn split_updates_pending_backup_with_or_without_a_tree_ack() {
    for buffer_only in [false, true] {
        for pending in [false, true] {
            let mut tc = core();
            if buffer_only {
                tc.set_host_memory_buffer_only();
            }
            tc.insert(&insert_params(&vec![1, 2, 3], &[10, 11, 12]));
            let tail_id = tc
                .match_prefix(&match_params(&vec![1, 2, 3]))
                .best_match_node_id;
            if pending {
                tc.mark_write_through_pending(vec![tail_id], tail_id)
                    .unwrap();
            }
            let result = tc.match_prefix(&match_params(&vec![1]));
            let prefix_id = result.best_match_node_id;
            assert_ne!(prefix_id, tail_id);
            if pending || buffer_only {
                assert!(
                    matches!(result.cache_actions.as_slice(), [action] if matches!(action.as_any().downcast_ref::<UpdatePendingBackupOnNodeSplit>(), Some(UpdatePendingBackupOnNodeSplit {
                        ack_id,
                        old_node_id,
                        new_node_id,
                        new_child_node_id,
                    }) if *ack_id == pending.then_some(tail_id) && *old_node_id == tail_id
                        && *new_node_id == prefix_id && *new_child_node_id == tail_id))
                );
            } else {
                assert!(result.cache_actions.is_empty());
            }
            for node_id in [prefix_id, tail_id] {
                let node = tc.arena.node(tc.arena.resolve(node_id).unwrap());
                assert_eq!(node.write_through_pending_id, pending.then_some(tail_id));
            }
            if !pending {
                tc.sanity_check(&[], &[]);
            }
        }
    }
}

#[test]
fn insert_does_not_hash_without_storage() {
    let mut tc = UnifiedTreeCore::new(
        CacheInitParams {
            page_size: 2,
            ..CacheInitParams::default()
        },
        vec![FULL],
    );
    tc.insert(&insert_params(&vec![1, 2], &[10, 11]));
    let leaf = tc
        .match_prefix(&match_params(&vec![1, 2]))
        .best_match_node_id;
    assert_eq!(
        tc.arena
            .node(tc.arena.resolve(leaf).expect("live test node"))
            .hash_value,
        None
    );
}

#[test]
fn insert_hashes_pages_chained_from_the_parent_when_storage_is_on() {
    // Expected values are literals produced by the python native hash.
    let mut tc = UnifiedTreeCore::new(
        CacheInitParams {
            page_size: 2,
            ..CacheInitParams::default()
        },
        vec![FULL],
    );
    tc.set_enable_storage(true);
    tc.insert(&insert_params(&vec![1, 2], &[10, 11]));
    tc.insert(&insert_params(&vec![1, 2, 7, 8], &[10, 11, 12, 13]));
    let parent = tc
        .match_prefix(&match_params(&vec![1, 2]))
        .best_match_node_id;
    assert_eq!(
        tc.arena
            .node(tc.arena.resolve(parent).expect("live test node"))
            .hash_value,
        Some(vec![
            "34fb5c825de7ca4aea6e712f19d439c1da0c92c37b423936c5f618545ca4fa1f".to_string()
        ])
    );
    let child = tc
        .match_prefix(&match_params(&vec![1, 2, 7, 8]))
        .best_match_node_id;
    assert_eq!(
        tc.arena
            .node(tc.arena.resolve(child).expect("live test node"))
            .hash_value,
        Some(vec![
            "0bfa9b9c6fd727c7410b6d42b753439911022d34cc6ef99ac43ed7724aa48a75".to_string()
        ])
    );
    // The prefix walk concatenates the chain in root-to-node order.
    assert_eq!(
        tc.arena
            .prefix_hash_values(Some(tc.arena.resolve(child).expect("live test node"))),
        vec![
            "34fb5c825de7ca4aea6e712f19d439c1da0c92c37b423936c5f618545ca4fa1f".to_string(),
            "0bfa9b9c6fd727c7410b6d42b753439911022d34cc6ef99ac43ed7724aa48a75".to_string(),
        ]
    );
    assert_eq!(
        tc.arena
            .prefix_hash_values(Some(tc.arena.resolve(parent).expect("live test node"))),
        vec!["34fb5c825de7ca4aea6e712f19d439c1da0c92c37b423936c5f618545ca4fa1f".to_string()]
    );
}

fn events_core(page_size: usize) -> UnifiedTreeCore<Vec<i64>> {
    UnifiedTreeCore::new(
        CacheInitParams {
            page_size,
            enable_kv_cache_events: true,
            ..CacheInitParams::default()
        },
        vec![FULL],
    )
}

#[test]
fn store_events_mark_request_namespace_overrides_only_in_dynamo_format() {
    assert!(std::mem::size_of::<KvCacheEvent<i64>>() <= 104);
    for dynamo_format in [false, true] {
        for (cache_salt, request_salt) in [
            (None, None),
            (Some("tenant-a"), Some("tenant-a")),
            (Some("sglang-mm-v1:internal"), None),
            (Some("sglang-mm-v1:internal"), Some("tenant-a")),
        ] {
            let mut tc = events_core(2);
            tc.dynamo_kv_event_format = dynamo_format;
            let key = vec![1, 2, 3, 4];
            let mut params = insert_params_in_namespace(&key, &[10, 11, 12, 13], None, cache_salt);
            params.namespace = params.namespace.with_request_cache_salt(request_salt);
            tc.insert(&params);
            let events = tc.take_events();
            assert!(!events.is_empty());
            for event in events {
                let KvCacheEvent::BlockStored {
                    namespace,
                    has_request_cache_salt,
                    ..
                } = event
                else {
                    panic!("expected store event");
                };
                let expected_override = dynamo_format && cache_salt != request_salt;
                assert_eq!(namespace.cache_salt(), cache_salt);
                assert_eq!(has_request_cache_salt, expected_override);
                assert_eq!(
                    has_request_cache_salt.then(|| namespace.as_ref().request_cache_salt()),
                    expected_override.then_some(request_salt),
                );
            }
        }
    }
}

#[test]
fn request_cache_salt_survives_splits_and_late_host_stores() {
    for user_salt in [None, Some("tenant-a")] {
        let mut tc = events_core(2);
        tc.dynamo_kv_event_format = true;
        let key = vec![1, 2, 3, 4];
        let branch = vec![1, 2, 5, 6];
        for tokens in [&key, &branch] {
            let mut params = insert_params_in_namespace(
                tokens,
                &[10, 11, 12, 13],
                None,
                Some("sglang-mm-v1:internal"),
            );
            params.namespace = params.namespace.with_request_cache_salt(user_salt);
            tc.insert(&params);
        }
        let initial = tc.take_events();
        let leaf = tc
            .match_prefix(&match_params_in_namespace(
                &key,
                None,
                Some("sglang-mm-v1:internal"),
            ))
            .best_match_node_id;
        let leaf_idx = tc.arena.resolve(leaf).expect("live test node");
        tc.record_store_event_(leaf_idx, StorageMedium::Cpu, None);
        let delayed = tc.take_events();
        assert!(!initial.is_empty());
        assert!(!delayed.is_empty());
        for event in initial.into_iter().chain(delayed) {
            match event {
                KvCacheEvent::BlockStored {
                    namespace,
                    has_request_cache_salt,
                    ..
                } => {
                    assert_eq!(namespace.cache_salt(), Some("sglang-mm-v1:internal"));
                    assert_eq!(namespace.as_ref().request_cache_salt(), user_salt);
                    assert!(has_request_cache_salt);
                }
                _ => panic!("expected store event"),
            }
        }
    }
}

#[test]
fn take_events_is_empty_when_events_are_disabled() {
    let mut tc = core();
    tc.insert(&insert_params(&vec![1, 2], &[10, 11]));
    assert_eq!(tc.take_events(), Vec::new());
}

#[test]
fn insert_coalesces_parent_linked_block_stores() {
    let mut tc = events_core(2);
    tc.insert(&insert_params(&vec![1, 2, 7, 8], &[10, 11, 12, 13]));
    let hashes = crate::node::get_hash_str::<Vec<i64>>(&[1, 2, 7, 8], None, 2);
    assert_eq!(
        tc.take_events(),
        vec![KvCacheEvent::BlockStored {
            block_hashes: hashes
                .iter()
                .map(|hash| crate::node::hash_str_to_int64(hash))
                .collect(),
            parent_block_hash: None,
            token_ids: vec![1, 2, 7, 8],
            block_size: 2,
            medium: StorageMedium::Gpu,
            namespace: KeyNamespace::new(None, None),
            has_request_cache_salt: false,
            session_id: None,
        }]
    );
    // Events hash lazily even though the storage tier is off.
    let leaf = tc
        .match_prefix(&match_params(&vec![1, 2, 7, 8]))
        .best_match_node_id;
    assert_eq!(
        tc.arena
            .node(tc.arena.resolve(leaf).expect("live test node"))
            .hash_value,
        Some(hashes)
    );
    assert!(tc.namespaced_event_hashes.is_empty());
}

#[test]
fn storage_metadata_does_not_publish_a_framework_or_backend_store() {
    let mut tc = events_core(2);
    tc.insert(&insert_params(&vec![1, 2, 7, 8], &[10, 11, 12, 13]));
    let leaf = tc
        .match_prefix(&match_params(&vec![1, 2, 7, 8]))
        .best_match_node_id;
    let pending = tc.kv_event_queue.clone();
    tc.enable_kv_cache_events = false;
    let (keys, metadata) = tc.storage_event_metadata(leaf).unwrap();
    assert_eq!(keys.len(), 2);
    // One uncoalesced event per storage page, chained parent to child.
    let pages: Vec<_> = metadata
        .iter()
        .map(|event| match event {
            KvCacheEvent::BlockStored {
                block_hashes,
                parent_block_hash,
                token_ids,
                medium: StorageMedium::Cpu,
                ..
            } => (block_hashes.clone(), *parent_block_hash, token_ids.clone()),
            other => panic!("unexpected storage metadata event: {other:?}"),
        })
        .collect();
    assert_eq!(pages.len(), 2);
    assert_eq!((pages[0].1, pages[0].2.as_slice()), (None, &[1, 2][..]));
    assert_eq!(pages[1].1, Some(pages[0].0[0]));
    assert_eq!(pages[1].2, vec![7, 8]);
    assert_eq!(tc.take_events(), pending);
    assert!(!tc.enable_kv_cache_events);
    assert!(tc.take_events().is_empty());
}

#[test]
fn insert_attributes_stored_blocks_to_session_without_changing_hashes() {
    let mut tc = events_core(2);
    let key = vec![1, 2, 7, 8];
    let mut params = insert_params(&key, &[10, 11, 12, 13]);
    params.session_id = Some("session-a");
    tc.insert(&params);

    let hashes = crate::node::get_hash_str::<Vec<i64>>(&key, None, 2);
    assert_eq!(
        tc.take_events(),
        vec![KvCacheEvent::BlockStored {
            block_hashes: hashes
                .iter()
                .map(|hash| crate::node::hash_str_to_int64(hash))
                .collect(),
            parent_block_hash: None,
            token_ids: key,
            block_size: 2,
            medium: StorageMedium::Gpu,
            namespace: KeyNamespace::new(None, None),
            has_request_cache_salt: false,
            session_id: Some(Arc::from("session-a")),
        }]
    );
}

#[test]
fn namespaced_event_hashes_are_sparse_and_removed_with_the_node() {
    let mut tc = events_core(2);
    let key = vec![1, 2, 7, 8];
    tc.insert(&insert_params_in_namespace(
        &key,
        &[10, 11, 12, 13],
        None,
        Some("tenant-a"),
    ));
    tc.take_events();

    let leaf = tc
        .match_prefix(&match_params_in_namespace(&key, None, Some("tenant-a")))
        .best_match_node_id;
    let leaf_idx = tc.arena.resolve(leaf).expect("live test node");
    assert_eq!(tc.namespaced_event_hashes[&leaf].len(), 2);
    assert_ne!(
        tc.arena.node(leaf_idx).hash_value,
        Some(crate::node::get_hash_str::<Vec<i64>>(&key, None, 2))
    );

    let mut tracker = HashMap::from([(FULL, 0)]);
    let (mut device_frees, mut host_frees) = (HashMap::new(), HashMap::new());
    tc.evict_device_start(FULL, key.len());
    let (candidate, step) = tc.evict_device_next_node(FULL, &tracker);
    accumulate_step(step, &mut tracker, &mut device_frees, &mut host_frees);
    let (_, step) = tc
        .evict_device_leaf(candidate.unwrap(), false)
        .expect("live test node");
    accumulate_step(step, &mut tracker, &mut device_frees, &mut host_frees);
    tc.evict_device_end(FULL);
    tc.take_events();
    assert!(tc.namespaced_event_hashes.is_empty());

    tc.insert(&insert_params_in_namespace(
        &key,
        &[20, 21, 22, 23],
        None,
        Some("tenant-a"),
    ));
    assert!(!tc.namespaced_event_hashes.is_empty());
    tc.reset();
    assert!(tc.namespaced_event_hashes.is_empty());
}

#[test]
fn extra_key_nodes_publish_token_only_event_hashes() {
    // Event hashes omit extra_key; storage includes it. The event carries it
    // so Python can apply the LoRA namespace.
    let mut tc = events_core(2);
    let key = vec![1, 2, 7, 8];
    tc.insert(&insert_params_in_namespace(
        &key,
        &[10, 11, 12, 13],
        Some("lora-a"),
        None,
    ));
    let token_only = crate::node::get_hash_str::<Vec<i64>>(&key, None, 2);
    assert_eq!(
        tc.take_events(),
        vec![KvCacheEvent::BlockStored {
            block_hashes: token_only
                .iter()
                .map(|hash| crate::node::hash_str_to_int64(hash))
                .collect(),
            parent_block_hash: None,
            token_ids: key.clone(),
            block_size: 2,
            medium: StorageMedium::Gpu,
            namespace: KeyNamespace::new(Some("lora-a"), None),
            has_request_cache_salt: false,
            session_id: None,
        }]
    );

    let leaf = tc
        .match_prefix(&match_params_in_namespace(&key, Some("lora-a"), None))
        .best_match_node_id;
    let leaf_idx = tc.arena.resolve(leaf).expect("live test node");
    assert_eq!(tc.namespaced_event_hashes[&leaf].len(), 2);
    assert_ne!(tc.arena.node(leaf_idx).hash_value, Some(token_only));
}

#[test]
fn namespaced_event_hashes_survive_node_split() {
    let mut tc = events_core(2);
    let original = vec![1, 2, 3, 4];
    tc.insert(&insert_params_in_namespace(
        &original,
        &[10, 11, 12, 13],
        None,
        Some("tenant-a"),
    ));
    let original_leaf = tc
        .match_prefix(&match_params_in_namespace(
            &original,
            None,
            Some("tenant-a"),
        ))
        .best_match_node_id;
    let original_hashes = tc.namespaced_event_hashes[&original_leaf].clone();
    tc.take_events();

    let branch = vec![1, 2, 5, 6];
    tc.insert(&insert_params_in_namespace(
        &branch,
        &[20, 21, 22, 23],
        None,
        Some("tenant-a"),
    ));
    tc.take_events();

    let split_child = tc
        .match_prefix(&match_params_in_namespace(
            &original,
            None,
            Some("tenant-a"),
        ))
        .best_match_node_id;
    let split_parent_idx = tc
        .arena
        .node(tc.arena.resolve(split_child).expect("live test node"))
        .parent();
    let split_parent = tc.arena.node(split_parent_idx).id;
    assert_eq!(
        tc.namespaced_event_hashes[&split_parent],
        original_hashes[..1]
    );
    assert_eq!(
        tc.namespaced_event_hashes[&split_child],
        original_hashes[1..]
    );
}

#[test]
fn salted_event_hash_walk_is_iterative_and_on_demand() {
    let mut tc = events_core(1);
    let mut parent = tc.arena.root();
    for token in 1..=1100 {
        parent = tc
            .arena
            .alloc_child_in_namespace(
                parent,
                vec![token],
                0,
                KeyNamespaceRef::new(None, Some("tenant-a")),
            )
            .unwrap();
    }
    assert!(tc.namespaced_event_hashes.is_empty());
    tc.ensure_namespaced_event_hashes_(parent);
    assert_eq!(tc.namespaced_event_hashes.len(), 1100);
}

#[test]
fn event_coalescing_respects_request_cache_salt() {
    for (first, second, shared) in [
        ((false, Some("tenant-a")), (false, Some("tenant-b")), false),
        ((false, None), (true, None), false),
        ((true, None), (true, Some("tenant-a")), false),
        ((true, Some("tenant-a")), (true, Some("tenant-b")), false),
        ((true, Some("tenant-a")), (true, Some("tenant-a")), false),
        ((true, Some("tenant-a")), (true, Some("tenant-a")), true),
        ((false, None), (true, None), true),
    ] {
        let mut tc = events_core(2);
        let namespace =
            KeyNamespace::new(None, Some("sglang-mm-v1:internal")).with_request_cache_salt(first.1);
        let store = |index, (has_salt, salt)| KvCacheEvent::BlockStored {
            block_hashes: vec![index as i64 + 1],
            parent_block_hash: (index == 1).then_some(1),
            token_ids: vec![index as i64 * 2, index as i64 * 2 + 1],
            block_size: 2,
            medium: StorageMedium::Gpu,
            namespace: if shared {
                namespace.clone()
            } else {
                namespace.as_ref().with_request_cache_salt(salt).to_owned()
            },
            has_request_cache_salt: has_salt,
            session_id: None,
        };
        let same_metadata = first.0 == second.0 && (!first.0 || first.1 == second.1);
        assert_eq!(store(0, first) == store(0, second), same_metadata);
        for (index, metadata) in [first, second].into_iter().enumerate() {
            tc.enqueue_kv_event_(store(index, metadata));
        }
        assert_eq!(
            tc.take_events().len(),
            if same_metadata { 1 } else { 2 },
            "caller salts {first:?} and {second:?}, shared namespace: {shared}"
        );
    }
}

#[test]
fn event_coalescing_respects_store_remove_and_clear_boundaries() {
    let mut tc = events_core(2);
    tc.enqueue_kv_event_(KvCacheEvent::BlockStored {
        block_hashes: vec![1],
        parent_block_hash: None,
        token_ids: vec![10, 11],
        block_size: 2,
        medium: StorageMedium::Gpu,
        namespace: KeyNamespace::new(None, None),
        has_request_cache_salt: false,
        session_id: None,
    });
    assert_eq!(tc.kv_event_queue.len(), 1);
    // A different block size must not join the parent-linked store tail.
    tc.enqueue_kv_event_(KvCacheEvent::BlockStored {
        block_hashes: vec![2],
        parent_block_hash: Some(1),
        token_ids: vec![12],
        block_size: 1,
        medium: StorageMedium::Gpu,
        namespace: KeyNamespace::new(None, None),
        has_request_cache_salt: false,
        session_id: None,
    });
    assert_eq!(tc.kv_event_queue.len(), 2);
    // Matching size and parent are still separated across media.
    tc.enqueue_kv_event_(KvCacheEvent::BlockStored {
        block_hashes: vec![3],
        parent_block_hash: Some(2),
        token_ids: vec![13],
        block_size: 1,
        medium: StorageMedium::Cpu,
        namespace: KeyNamespace::new(None, None),
        has_request_cache_salt: false,
        session_id: None,
    });
    assert_eq!(tc.kv_event_queue.len(), 3);
    // Matching size and medium are still separated without the parent link.
    tc.enqueue_kv_event_(KvCacheEvent::BlockStored {
        block_hashes: vec![4],
        parent_block_hash: None,
        token_ids: vec![14],
        block_size: 1,
        medium: StorageMedium::Cpu,
        namespace: KeyNamespace::new(None, None),
        has_request_cache_salt: false,
        session_id: None,
    });
    assert_eq!(tc.kv_event_queue.len(), 4);
    tc.enqueue_kv_event_(KvCacheEvent::BlockRemoved {
        block_hashes: vec![1],
        medium: StorageMedium::Gpu,
        extra_key: None,
    });
    assert_eq!(tc.kv_event_queue.len(), 5);
    tc.enqueue_kv_event_(KvCacheEvent::BlockRemoved {
        block_hashes: vec![2, 3],
        medium: StorageMedium::Gpu,
        extra_key: None,
    });
    assert_eq!(tc.kv_event_queue.len(), 5);
    assert!(matches!(
        tc.kv_event_queue.last(),
        Some(KvCacheEvent::BlockRemoved { block_hashes, .. })
            if block_hashes.as_slice() == [1, 2, 3]
    ));
    tc.enqueue_kv_event_(KvCacheEvent::BlockRemoved {
        block_hashes: vec![4],
        medium: StorageMedium::Cpu,
        extra_key: None,
    });
    assert_eq!(tc.kv_event_queue.len(), 6);
    tc.record_all_cleared_event();
    assert_eq!(tc.kv_event_queue.len(), 7);
    tc.enqueue_kv_event_(KvCacheEvent::BlockRemoved {
        block_hashes: vec![5],
        medium: StorageMedium::Cpu,
        extra_key: None,
    });
    assert_eq!(tc.kv_event_queue.len(), 8);
    assert!(matches!(
        &tc.kv_event_queue[6],
        KvCacheEvent::AllBlocksCleared
    ));

    tc.kv_event_queue.clear();
    tc.enqueue_kv_event_(KvCacheEvent::BlockStored {
        block_hashes: vec![1],
        parent_block_hash: None,
        token_ids: vec![10, 11],
        block_size: 2,
        medium: StorageMedium::Gpu,
        namespace: KeyNamespace::new(None, Some("tenant-a")),
        has_request_cache_salt: false,
        session_id: None,
    });
    tc.enqueue_kv_event_(KvCacheEvent::BlockStored {
        block_hashes: vec![2],
        parent_block_hash: Some(1),
        token_ids: vec![12, 13],
        block_size: 2,
        medium: StorageMedium::Gpu,
        namespace: KeyNamespace::new(None, Some("tenant-b")),
        has_request_cache_salt: false,
        session_id: None,
    });
    assert_eq!(tc.kv_event_queue.len(), 2);

    // Different extra_keys map to different LoRA namespaces in Python.
    tc.kv_event_queue.clear();
    tc.enqueue_kv_event_(KvCacheEvent::BlockStored {
        block_hashes: vec![1],
        parent_block_hash: None,
        token_ids: vec![10, 11],
        block_size: 2,
        medium: StorageMedium::Gpu,
        namespace: KeyNamespace::new(None, None),
        has_request_cache_salt: false,
        session_id: None,
    });
    tc.enqueue_kv_event_(KvCacheEvent::BlockStored {
        block_hashes: vec![2],
        parent_block_hash: Some(1),
        token_ids: vec![12, 13],
        block_size: 2,
        medium: StorageMedium::Gpu,
        namespace: KeyNamespace::new(Some("lora-a"), None),
        has_request_cache_salt: false,
        session_id: None,
    });
    assert_eq!(tc.kv_event_queue.len(), 2);
    tc.enqueue_kv_event_(KvCacheEvent::BlockRemoved {
        block_hashes: vec![1],
        medium: StorageMedium::Gpu,
        extra_key: None,
    });
    tc.enqueue_kv_event_(KvCacheEvent::BlockRemoved {
        block_hashes: vec![2],
        medium: StorageMedium::Gpu,
        extra_key: Some(Arc::from("lora-a")),
    });
    assert_eq!(tc.kv_event_queue.len(), 4);
}

#[test]
fn eviction_emits_block_removed_with_all_page_hashes() {
    let mut tc = events_core(2);
    tc.insert(&insert_params(&vec![1, 2, 7, 8], &[10, 11, 12, 13]));
    let _ = tc.take_events();
    let mut tracker = HashMap::from([(FULL, 0)]);
    let (mut device_frees, mut host_frees) = (HashMap::new(), HashMap::new());
    tc.evict_device_start(FULL, 100);
    loop {
        let (node, step) = tc.evict_device_next_node(FULL, &tracker);
        accumulate_step(step, &mut tracker, &mut device_frees, &mut host_frees);
        let Some(node) = node else { break };
        let (_, step) = tc
            .evict_device_leaf(node, /* is_write_back = */ false)
            .expect("live test node");
        accumulate_step(step, &mut tracker, &mut device_frees, &mut host_frees);
    }
    tc.evict_device_end(FULL);
    let hashes = crate::node::get_hash_str::<Vec<i64>>(&[1, 2, 7, 8], None, 2);
    assert_eq!(
        tc.take_events(),
        vec![KvCacheEvent::BlockRemoved {
            block_hashes: hashes
                .iter()
                .map(|h| crate::node::hash_str_to_int64(h))
                .collect(),
            medium: StorageMedium::Gpu,
            extra_key: None,
        }]
    );
}

fn dynamo_events_core(page_size: usize) -> UnifiedTreeCore<Vec<i64>> {
    UnifiedTreeCore::new(
        CacheInitParams {
            page_size,
            enable_kv_cache_events: true,
            dynamo_kv_event_format: true,
            ..CacheInitParams::default()
        },
        vec![FULL],
    )
}

fn evict_all_device(tc: &mut UnifiedTreeCore<Vec<i64>>) {
    let mut tracker = HashMap::from([(FULL, 0)]);
    let (mut device_frees, mut host_frees) = (HashMap::new(), HashMap::new());
    tc.evict_device_start(FULL, 100);
    loop {
        let (node, step) = tc.evict_device_next_node(FULL, &tracker);
        accumulate_step(step, &mut tracker, &mut device_frees, &mut host_frees);
        let Some(node) = node else { break };
        let (_, step) = tc
            .evict_device_leaf(node, /* is_write_back = */ false)
            .expect("live test node");
        accumulate_step(step, &mut tracker, &mut device_frees, &mut host_frees);
    }
    tc.evict_device_end(FULL);
}

fn stored_block_hashes(events: &[KvCacheEvent<i64>]) -> Vec<Vec<i64>> {
    events
        .iter()
        .filter_map(|event| match event {
            KvCacheEvent::BlockStored { block_hashes, .. } => Some(block_hashes.clone()),
            _ => None,
        })
        .collect()
}

#[test]
fn dynamo_format_separates_namespaces_that_share_block_hashes() {
    // A router that keys blocks by hash uses these hashes to keep adapter
    // blocks and base blocks apart. This is also necessary for removals.
    let mut tc = dynamo_events_core(2);
    let key = vec![1, 2, 7, 8];
    tc.insert(&insert_params(&key, &[10, 11, 12, 13]));
    tc.insert(&insert_params_in_namespace(
        &key,
        &[20, 21, 22, 23],
        Some("lora-a"),
        None,
    ));
    let stored = stored_block_hashes(&tc.take_events());
    let [base, lora] = stored.as_slice() else {
        panic!("expected one store per namespace, got {stored:?}");
    };
    assert_ne!(lora, base);

    evict_all_device(&mut tc);
    let mut removed: Vec<i64> = tc
        .take_events()
        .into_iter()
        .flat_map(|event| match event {
            KvCacheEvent::BlockRemoved { block_hashes, .. } => block_hashes,
            other => panic!("unexpected event {other:?}"),
        })
        .collect();
    let mut expected: Vec<i64> = base.iter().chain(lora).copied().collect();
    removed.sort_unstable();
    expected.sort_unstable();
    assert_eq!(removed, expected);
}

#[test]
fn namespaced_block_hash_is_pinned() {
    // Python has its own copy of this function, and its test uses the same values.
    // Thus the two copies must give the same hashes, and the hashes must not change.
    let seed = kv_event_namespace_seed(&KeyNamespace::new(Some("lora-a"), None));
    assert_eq!(
        namespaced_block_hash(seed.as_ref(), 123),
        9220659119954863560
    );
    assert_eq!(
        namespaced_block_hash(seed.as_ref(), -5),
        -1810974732006142875
    );
}

#[test]
fn dynamo_format_parent_link_survives_node_split() {
    let mut tc = dynamo_events_core(2);
    tc.insert(&insert_params_in_namespace(
        &vec![1, 2, 7, 8],
        &[10, 11, 12, 13],
        Some("lora-a"),
        None,
    ));
    let first = stored_block_hashes(&tc.take_events());
    tc.insert(&insert_params_in_namespace(
        &vec![1, 2, 9, 10],
        &[10, 11, 14, 15],
        Some("lora-a"),
        None,
    ));
    let events = tc.take_events();
    let [
        KvCacheEvent::BlockStored {
            parent_block_hash, ..
        },
    ] = events.as_slice()
    else {
        panic!("expected one store for the new branch, got {events:?}");
    };
    assert_eq!(*parent_block_hash, Some(first[0][0]));
}

#[test]
fn bigram_insert_events_carry_pair_token_payloads() {
    let mut tc = UnifiedTreeCore::<Vec<(i64, i64)>>::new(
        CacheInitParams {
            enable_kv_cache_events: true,
            ..CacheInitParams::default()
        },
        vec![FULL],
    );
    let key: Vec<(i64, i64)> = vec![(1, 2), (2, 3)];
    tc.insert(&InsertParams {
        rotation_base: None,
        key: &key,
        namespace: Default::default(),
        value: Tensor::from_slice(&[10i64, 11]),
        mamba_value: None,
        mamba_host_value: None,
        allow_missing_mamba: false,
        prev_prefix_len: 0,
        swa_evicted_seqlen: 0,
        swa_branching_seqlen: None,
        inserted_len: 0,
        priority: 0,
        session_id: None,
        track_adopted_ranges: false,
    });
    let hashes = crate::node::get_hash_str::<Vec<(i64, i64)>>(&key, None, 1);
    assert_eq!(
        tc.take_events(),
        vec![KvCacheEvent::BlockStored {
            block_hashes: hashes
                .iter()
                .map(|hash| crate::node::hash_str_to_int64(hash))
                .collect(),
            parent_block_hash: None,
            token_ids: vec![(1, 2), (2, 3)],
            block_size: 1,
            medium: StorageMedium::Gpu,
            namespace: KeyNamespace::new(None, None),
            has_request_cache_salt: false,
            session_id: None,
        }]
    );
}

#[test]
fn finish_write_through_emits_cpu_stored_events() {
    let mut tc = events_core(1);
    tc.set_hicache_enabled();
    tc.insert(&insert_params(&vec![1], &[10]));
    let leaf = tc.match_prefix(&match_params(&vec![1])).best_match_node_id;
    tc.commit_backup(leaf, Tensor::from_slice(&[100i64]), HashMap::new())
        .expect("live test node");
    tc.mark_write_through_pending(vec![leaf], leaf)
        .expect("live test node");
    let _ = tc.take_events();
    tc.finish_write_through(vec![leaf], leaf)
        .expect("live test node");
    let hashes = crate::node::get_hash_str::<Vec<i64>>(&[1], None, 1);
    assert_eq!(
        tc.take_events(),
        vec![KvCacheEvent::BlockStored {
            block_hashes: vec![crate::node::hash_str_to_int64(&hashes[0])],
            parent_block_hash: None,
            token_ids: vec![1],
            block_size: 1,
            medium: StorageMedium::Cpu,
            namespace: KeyNamespace::new(None, None),
            has_request_cache_salt: false,
            session_id: None,
        }]
    );
}

// A demoted (host-only) single-token leaf with the event queue drained.
fn demoted_events_leaf(tc: &mut UnifiedTreeCore<Vec<i64>>) -> NodeIdx_ {
    tc.set_hicache_enabled();
    tc.insert(&insert_params(&vec![1], &[10]));
    let leaf = tc.match_prefix(&match_params(&vec![1])).best_match_node_id;
    tc.commit_backup(leaf, Tensor::from_slice(&[100i64]), HashMap::new())
        .expect("live test node");
    tc.demote(leaf).expect("valid demote");
    let _ = tc.take_events();
    tc.arena.resolve(leaf).expect("live test node")
}

#[test]
fn host_eviction_emits_a_cpu_block_removed() {
    let mut tc = events_core(1);
    demoted_events_leaf(&mut tc);
    tc.drive_host_eviction(FULL, 1);
    let hashes = crate::node::get_hash_str::<Vec<i64>>(&[1], None, 1);
    assert_eq!(
        tc.take_events(),
        vec![KvCacheEvent::BlockRemoved {
            block_hashes: vec![crate::node::hash_str_to_int64(&hashes[0])],
            medium: StorageMedium::Cpu,
            extra_key: None,
        }]
    );
}

#[test]
fn load_back_commit_emits_gpu_stored_events() {
    let mut tc = events_core(1);
    let leaf = demoted_events_leaf(&mut tc);
    let (kv_xfer, comp_xfers) = tc
        .build_load_back_spec(tc.arena.node(leaf).id, None)
        .expect("live test node");
    tc.commit_load_back(
        tc.arena.node(leaf).id,
        Tensor::from_slice(&[50i64]),
        kv_xfer,
        comp_xfers,
    )
    .expect("live test node");
    let hashes = crate::node::get_hash_str::<Vec<i64>>(&[1], None, 1);
    assert_eq!(
        tc.take_events(),
        vec![KvCacheEvent::BlockStored {
            block_hashes: vec![crate::node::hash_str_to_int64(&hashes[0])],
            parent_block_hash: None,
            token_ids: vec![1],
            block_size: 1,
            medium: StorageMedium::Gpu,
            namespace: KeyNamespace::new(None, None),
            has_request_cache_salt: false,
            session_id: None,
        }]
    );
}

#[test]
fn unevict_on_insert_emits_a_gpu_stored_event() {
    let mut tc = events_core(1);
    demoted_events_leaf(&mut tc);
    tc.insert(&insert_params(&vec![1], &[60]));
    let hashes = crate::node::get_hash_str::<Vec<i64>>(&[1], None, 1);
    assert_eq!(
        tc.take_events(),
        vec![KvCacheEvent::BlockStored {
            block_hashes: vec![crate::node::hash_str_to_int64(&hashes[0])],
            parent_block_hash: None,
            token_ids: vec![1],
            block_size: 1,
            medium: StorageMedium::Gpu,
            namespace: KeyNamespace::new(None, None),
            has_request_cache_salt: false,
            session_id: None,
        }]
    );
}

#[test]
fn drop_subtree_emits_removals_for_host_descendants_then_the_leaf() {
    let mut tc = UnifiedTreeCore::new(
        CacheInitParams {
            is_write_back: true,
            enable_hicache: true,
            enable_kv_cache_events: true,
            ..CacheInitParams::default()
        },
        vec![FULL],
    );
    tc.insert(&insert_params(&vec![1, 2], &[10, 11]));
    let leaf = tc
        .match_prefix(&match_params(&vec![1, 2]))
        .best_match_node_id;
    let child = tc
        .arena
        .alloc_child(
            tc.arena.resolve(leaf).expect("live test node"),
            /* key = */ vec![3, 4],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    tc.arena
        .set_host_value(child, FULL, Tensor::from_slice(&[20i64, 21]));
    tc.update_evictable_leaf_sets_(child);
    tc.update_evictable_leaf_sets_(tc.arena.resolve(leaf).expect("live test node"));
    let _ = tc.take_events();
    let (dropped, _step) = tc.drop_subtree_no_host(leaf).expect("live test node");
    assert!(dropped);
    // The leaf hashed lazily at its insert store event; the host-only
    // child hashes lazily at removal, chaining from the leaf.
    let leaf_hashes = crate::node::get_hash_str::<Vec<i64>>(&[1, 2], None, 1);
    let child_hashes =
        crate::node::get_hash_str::<Vec<i64>>(&[3, 4], leaf_hashes.last().map(String::as_str), 1);
    assert_eq!(
        tc.take_events(),
        vec![
            KvCacheEvent::BlockRemoved {
                block_hashes: child_hashes
                    .iter()
                    .map(|h| crate::node::hash_str_to_int64(h))
                    .collect(),
                medium: StorageMedium::Cpu,
                extra_key: None,
            },
            KvCacheEvent::BlockRemoved {
                block_hashes: leaf_hashes
                    .iter()
                    .map(|h| crate::node::hash_str_to_int64(h))
                    .collect(),
                medium: StorageMedium::Gpu,
                extra_key: None,
            },
        ]
    );
}

#[test]
fn all_cleared_event_queues_and_take_drains() {
    let mut tc = events_core(1);
    tc.record_all_cleared_event();
    assert_eq!(tc.take_events(), vec![KvCacheEvent::AllBlocksCleared]);
    assert_eq!(tc.take_events(), Vec::new());
}

#[test]
fn split_insert_stores_only_the_new_block_chained_to_the_split_parent() {
    let mut tc = events_core(2);
    tc.insert(&insert_params(&vec![1, 2, 3, 4], &[10, 11, 12, 13]));
    let _ = tc.take_events();
    tc.insert(&insert_params(&vec![1, 2, 5, 6], &[20, 21, 22, 23]));
    let base_hashes = crate::node::get_hash_str::<Vec<i64>>(&[1, 2, 3, 4], None, 2);
    let leaf_hashes =
        crate::node::get_hash_str::<Vec<i64>>(&[5, 6], Some(base_hashes[0].as_str()), 2);
    // Only the diverging suffix is stored; the matched prefix is not re-published.
    assert_eq!(
        tc.take_events(),
        vec![KvCacheEvent::BlockStored {
            block_hashes: vec![crate::node::hash_str_to_int64(&leaf_hashes[0])],
            parent_block_hash: Some(crate::node::hash_str_to_int64(&base_hashes[0])),
            token_ids: vec![5, 6],
            block_size: 2,
            medium: StorageMedium::Gpu,
            namespace: KeyNamespace::new(None, None),
            has_request_cache_salt: false,
            session_id: None,
        }]
    );
    // The split divided the page hashes between the two fragments.
    let parent = tc
        .match_prefix(&match_params(&vec![1, 2]))
        .best_match_node_id;
    assert_eq!(
        tc.arena
            .node(tc.arena.resolve(parent).expect("live test node"))
            .hash_value,
        Some(vec![base_hashes[0].clone()])
    );
    let child = tc
        .match_prefix(&match_params(&vec![1, 2, 3, 4]))
        .best_match_node_id;
    assert_eq!(
        tc.arena
            .node(tc.arena.resolve(child).expect("live test node"))
            .hash_value,
        Some(vec![base_hashes[1].clone()])
    );
}

#[test]
fn finish_write_through_after_a_split_publishes_both_fragments() {
    let mut tc = events_core(2);
    tc.set_hicache_enabled();
    tc.insert(&insert_params(&vec![1, 2, 3, 4], &[10, 11, 12, 13]));
    let leaf = tc
        .match_prefix(&match_params(&vec![1, 2, 3, 4]))
        .best_match_node_id;
    tc.mark_write_through_pending(vec![leaf], /* ack_id = */ leaf)
        .expect("live test node");
    let _ = tc.take_events();
    let result = tc.insert(&insert_params(&vec![1, 2, 5, 6], &[20, 21, 22, 23]));
    let new_node_id = result
        .cache_actions
        .iter()
        .find_map(|action| {
            match action
                .as_any()
                .downcast_ref::<UpdatePendingBackupOnNodeSplit>()
            {
                Some(UpdatePendingBackupOnNodeSplit {
                    ack_id,
                    new_node_id,
                    ..
                }) => {
                    assert_eq!(*ack_id, Some(leaf));
                    Some(*new_node_id)
                }
                _ => None,
            }
        })
        .expect("the split relocates the pending write-through");
    // Nothing reaches the host tier before the ack.
    assert!(tc.take_events().iter().all(|event| !matches!(
        event,
        KvCacheEvent::BlockStored {
            medium: StorageMedium::Cpu,
            ..
        }
    )));
    tc.commit_backup(
        new_node_id,
        Tensor::from_slice(&[100i64, 101]),
        HashMap::new(),
    )
    .expect("live test node");
    tc.commit_backup(leaf, Tensor::from_slice(&[102i64, 103]), HashMap::new())
        .expect("live test node");
    tc.finish_write_through(vec![new_node_id, leaf], /* ack_id = */ leaf)
        .expect("live test nodes");
    let hashes = crate::node::get_hash_str::<Vec<i64>>(&[1, 2, 3, 4], None, 2);
    assert_eq!(
        tc.take_events(),
        vec![KvCacheEvent::BlockStored {
            block_hashes: hashes
                .iter()
                .map(|hash| crate::node::hash_str_to_int64(hash))
                .collect(),
            parent_block_hash: None,
            token_ids: vec![1, 2, 3, 4],
            block_size: 2,
            medium: StorageMedium::Cpu,
            namespace: KeyNamespace::new(None, None),
            has_request_cache_salt: false,
            session_id: None,
        }]
    );
    // The matching ack cleared the pending mark on both fragments.
    assert_eq!(
        tc.arena
            .node(tc.arena.resolve(new_node_id).expect("live test node"))
            .write_through_pending_id,
        None
    );
    assert_eq!(
        tc.arena
            .node(tc.arena.resolve(leaf).expect("live test node"))
            .write_through_pending_id,
        None
    );
}

#[test]
fn prefetch_anchor_info_maps_the_namespace() {
    let mut tc = core();
    tc.insert(&insert_params(&vec![1, 2], &[10, 11]));
    tc.insert(&InsertParams {
        rotation_base: None,
        namespace: KeyNamespaceRef::new(Some("chat"), Some("tenant-a")),
        ..insert_params(&vec![7, 8], &[20, 21])
    });
    let plain = tc
        .match_prefix(&match_params(&vec![1, 2]))
        .best_match_node_id;
    assert_eq!(
        tc.prefetch_anchor_info(plain).expect("live test node"),
        (None, None)
    );
    let salted = tc
        .match_prefix(&MatchPrefixParams {
            key: &vec![7, 8],
            namespace: KeyNamespaceRef::new(Some("chat"), Some("tenant-a")),
        })
        .best_match_node_id;
    assert_eq!(
        tc.prefetch_anchor_info(salted).expect("live test node"),
        (Some("chat".to_string()), Some("tenant-a".to_string()))
    );
    // A root anchor carries no namespace: the single root serves them all.
    let root = tc.arena.root();
    assert_eq!(
        tc.prefetch_anchor_info(tc.arena.node(root).id)
            .expect("live test node"),
        (None, None)
    );
    // A node minted by a split inherits the namespace.
    tc.insert(&InsertParams {
        rotation_base: None,
        namespace: KeyNamespaceRef::new(Some("chat"), Some("tenant-a")),
        ..insert_params(&vec![7], &[30])
    });
    let split_mid = tc
        .match_prefix(&MatchPrefixParams {
            key: &vec![7],
            namespace: KeyNamespaceRef::new(Some("chat"), Some("tenant-a")),
        })
        .best_match_node_id;
    assert_ne!(split_mid, salted);
    assert_eq!(
        tc.prefetch_anchor_info(split_mid).expect("live test node"),
        (Some("chat".to_string()), Some("tenant-a".to_string()))
    );
}

#[test]
fn mamba_core_constructs_through_the_factory() {
    let tc = UnifiedTreeCore::<Vec<i64>>::new(
        CacheInitParams {
            mamba_cache_chunk_size: Some(256),
            ..CacheInitParams::default()
        },
        vec![FULL, MAMBA],
    );
    assert_eq!(tc.components.len(), 2);
}

#[test]
fn mamba_sizes_and_flatten_read_the_component_state() {
    let mut tc = UnifiedTreeCore::<Vec<i64>>::new(
        CacheInitParams {
            mamba_cache_chunk_size: Some(256),
            ..CacheInitParams::default()
        },
        vec![FULL, MAMBA],
    );
    assert_eq!(tc.mamba_evictable_size(), 0);
    assert_eq!(tc.mamba_protected_size(), 0);
    assert_eq!(tc.all_mamba_values_flatten().numel(), 0);
    let root = tc.arena.root();
    let a = tc
        .arena
        .alloc_child(
            root,
            /* key = */ vec![1],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    let b = tc
        .arena
        .alloc_child(
            a,
            /* key = */ vec![2],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    tc.arena
        .set_device_value(a, MAMBA, Tensor::from_slice(&[7i64]));
    tc.arena
        .set_device_value(b, MAMBA, Tensor::from_slice(&[9i64]));
    let mut slots = Vec::<i64>::try_from(tc.all_mamba_values_flatten()).unwrap();
    slots.sort_unstable();
    assert_eq!(slots, vec![7, 9]);
    // A Full-only tree reports empty mamba state.
    let full_only = core();
    assert_eq!(full_only.mamba_evictable_size(), 0);
    assert_eq!(full_only.all_mamba_values_flatten().numel(), 0);
}

#[test]
fn prefetch_node_accessors_cover_gate_and_hash_chain() {
    let mut tc = UnifiedTreeCore::new(
        CacheInitParams {
            page_size: 2,
            enable_hicache: true,
            ..CacheInitParams::default()
        },
        vec![FULL],
    );
    tc.set_enable_storage(true);
    tc.insert(&insert_params(&vec![1, 2], &[10, 11]));
    tc.insert(&insert_params(&vec![1, 2, 7, 8], &[10, 11, 12, 13]));
    let child = tc
        .match_prefix(&match_params(&vec![1, 2, 7, 8]))
        .best_match_node_id;

    assert!(!tc.node_backuped(child).expect("live test node"));
    assert!(!tc.is_root(child).expect("live test node"));
    assert_eq!(
        tc.get_last_hash_value(child)
            .expect("live test node")
            .as_deref(),
        Some("0bfa9b9c6fd727c7410b6d42b753439911022d34cc6ef99ac43ed7724aa48a75")
    );
    assert_eq!(
        tc.get_prefix_hash_values(child).expect("live test node"),
        vec!["34fb5c825de7ca4aea6e712f19d439c1da0c92c37b423936c5f618545ca4fa1f".to_string()]
    );

    tc.commit_backup(child, Tensor::from_slice(&[102i64, 103]), HashMap::new())
        .expect("live test node");
    assert!(tc.node_backuped(child).expect("live test node"));

    // Roots have no hashes of their own.
    let root = tc.arena.root();
    assert!(tc.is_root(tc.arena.node(root).id).expect("live test node"));
    assert_eq!(
        tc.get_last_hash_value(tc.arena.node(root).id)
            .expect("live test node"),
        None
    );
    assert_eq!(
        tc.get_prefix_hash_values(tc.arena.node(root).id)
            .expect("live test node"),
        Vec::<String>::new()
    );
}

#[test]
fn storage_backup_spec_is_none_for_an_unbackuped_node() {
    let mut tc = core();
    tc.insert(&insert_params(&vec![1, 2], &[10, 11]));
    let leaf = tc
        .match_prefix(&match_params(&vec![1, 2]))
        .best_match_node_id;
    assert!(
        tc.build_storage_backup_spec(
            tc.arena
                .node(tc.arena.resolve(leaf).expect("live test node"))
                .id,
            true
        )
        .expect("live test node")
        .is_none()
    );
}

#[test]
fn storage_backup_spec_gathers_the_chained_node() {
    let mut tc = UnifiedTreeCore::new(
        CacheInitParams {
            page_size: 2,
            enable_hicache: true,
            ..CacheInitParams::default()
        },
        vec![FULL],
    );
    tc.set_enable_storage(true);
    tc.insert(&insert_params(&vec![1, 2], &[10, 11]));
    tc.insert(&insert_params(&vec![1, 2, 7, 8], &[10, 11, 12, 13]));
    let parent = tc
        .match_prefix(&match_params(&vec![1, 2]))
        .best_match_node_id;
    let child = tc
        .match_prefix(&match_params(&vec![1, 2, 7, 8]))
        .best_match_node_id;
    tc.commit_backup(parent, Tensor::from_slice(&[100i64, 101]), HashMap::new())
        .expect("live test node");
    tc.commit_backup(child, Tensor::from_slice(&[102i64, 103]), HashMap::new())
        .expect("live test node");

    let spec = tc
        .build_storage_backup_spec(
            tc.arena
                .node(tc.arena.resolve(child).expect("live test node"))
                .id,
            true,
        )
        .expect("live test node")
        .expect("backuped node");
    assert!(spec.host_value.equal(&Tensor::from_slice(&[102i64, 103])));
    assert_eq!(spec.token_ids, vec![7, 8]);
    assert_eq!(
        spec.hash_value,
        Some(vec![
            "0bfa9b9c6fd727c7410b6d42b753439911022d34cc6ef99ac43ed7724aa48a75".to_string()
        ])
    );
    assert_eq!(
        spec.prefix_keys,
        Some(vec![
            "34fb5c825de7ca4aea6e712f19d439c1da0c92c37b423936c5f618545ca4fa1f".to_string()
        ])
    );
    assert!(spec.comp_xfers.is_empty());

    let spec = tc
        .build_storage_backup_spec(
            tc.arena
                .node(tc.arena.resolve(child).expect("live test node"))
                .id,
            false,
        )
        .expect("live test node")
        .expect("backuped node");
    assert_eq!(spec.prefix_keys, None);
}

#[test]
fn prefix_hash_walk_stops_below_an_unhashed_ancestor() {
    let mut tc = core();
    let (a, b) = matched_chain(&mut tc);
    tc.arena.node_mut(b).hash_value = Some(vec!["b0".to_string()]);
    assert_eq!(tc.arena.node(a).hash_value, None);
    assert_eq!(tc.arena.prefix_hash_values(Some(b)), vec!["b0".to_string()]);
    assert_eq!(tc.arena.prefix_hash_values(None), Vec::<String>::new());
}

#[test]
fn insert_host_attaches_a_host_only_leaf_under_the_root() {
    let mut tc = core();
    let root = tc.arena.root();
    let result = tc
        .insert_host(
            tc.arena.node(root).id,
            /* extra_key = */ None,
            vec![1, 2],
            Tensor::from_slice(&[100i64, 101]),
            vec!["h0".to_string(), "h1".to_string()],
        )
        .expect("live test node");
    assert_eq!(result.prefix_len, 0);
    assert_eq!(result.total_len, 2);
    assert!(!result.host_insert_dropped);
    let new_node = result.inserted_host_node.unwrap();
    let node = tc
        .arena
        .node(tc.arena.resolve(new_node).expect("live test node"));
    assert!(node.evicted() && node.backuped());
    assert!(
        node.host_value(FULL)
            .equal(&Tensor::from_slice(&[100i64, 101]))
    );
    assert_eq!(
        node.hash_value,
        Some(vec!["h0".to_string(), "h1".to_string()])
    );
    assert!(
        tc.evictable_host_leaves
            .contains(tc.arena.resolve(new_node).expect("live test node"))
    );
    tc.sanity_check(&[], &[]);
}

#[test]
fn insert_host_publishes_a_host_store_event() {
    // A storage-prefetch refill has no write-through ack to publish it.
    let mut tc = events_core(2);
    let root = tc.arena.root();
    let key = vec![1i64, 2, 7, 8];
    let hashes = crate::node::get_hash_str::<Vec<i64>>(&key, None, 2);
    let result = tc
        .insert_host(
            tc.arena.node(root).id,
            /* extra_key = */ None,
            key.clone(),
            Tensor::from_slice(&[100i64, 101, 102, 103]),
            hashes.clone(),
        )
        .expect("live test node");
    assert!(!result.host_insert_dropped);
    assert!(result.inserted_host_node.is_some());
    assert_eq!(
        tc.take_events(),
        vec![KvCacheEvent::BlockStored {
            block_hashes: hashes
                .iter()
                .map(|hash| crate::node::hash_str_to_int64(hash))
                .collect(),
            parent_block_hash: None,
            token_ids: key,
            block_size: 2,
            medium: StorageMedium::Cpu,
            namespace: KeyNamespace::new(None, None),
            has_request_cache_salt: false,
            session_id: None,
        }]
    );
}

#[test]
fn insert_host_allows_a_suffix_under_an_unbacked_write_back_parent() {
    let mut tc = core();
    tc.is_write_back = true;
    tc.insert(&insert_params(&vec![1, 2], &[10, 11]));
    let root = tc.arena.root();
    let result = tc
        .insert_host(
            tc.arena.node(root).id,
            /* extra_key = */ None,
            vec![1, 2, 3, 4],
            Tensor::from_slice(&[100i64, 101, 102, 103]),
            vec!["h0", "h1", "h2", "h3"]
                .into_iter()
                .map(String::from)
                .collect(),
        )
        .expect("live test node");
    assert_eq!(result.prefix_len, 2);
    assert_eq!(result.total_len, 4);
    assert!(!result.host_insert_dropped);
    let new_node = tc.arena.node(
        tc.arena
            .resolve(result.inserted_host_node.unwrap())
            .expect("live test node"),
    );
    assert!(
        new_node
            .host_value(FULL)
            .equal(&Tensor::from_slice(&[102i64, 103]))
    );
    assert_eq!(
        new_node.hash_value,
        Some(vec!["h2".to_string(), "h3".to_string()])
    );
}

#[test]
fn insert_host_drops_a_suffix_under_an_unbacked_write_through_parent() {
    let mut tc = core();
    tc.insert(&insert_params(&vec![1, 2], &[10, 11]));
    let anchor = tc
        .match_prefix(&match_params(&vec![1, 2]))
        .best_match_node_id;
    let nodes_before = tc.arena.len();
    let result = tc
        .insert_host(
            anchor,
            /* extra_key = */ None,
            vec![3, 4],
            Tensor::from_slice(&[102i64, 103]),
            vec!["h2", "h3"].into_iter().map(String::from).collect(),
        )
        .expect("live test node");

    assert_eq!(result.prefix_len, 0);
    assert_eq!(result.total_len, 2);
    assert_eq!(result.inserted_host_node, None);
    assert!(result.host_insert_dropped);
    assert!(result.cache_actions.is_empty());
    assert_eq!(tc.arena.len(), nodes_before);
}

#[test]
fn insert_host_refill_preserves_split_actions_and_lengths() {
    let mut tc = core();
    tc.insert(&insert_params(&vec![1, 2, 3], &[10, 11, 12]));
    let leaf = tc
        .match_prefix(&match_params(&vec![1, 2, 3]))
        .best_match_node_id;
    tc.mark_write_through_pending(vec![leaf], /* ack_id = */ leaf)
        .expect("live test node");
    let root = tc.arena.root();
    let result = tc
        .insert_host(
            tc.arena.node(root).id,
            /* extra_key = */ None,
            vec![1, 9],
            Tensor::from_slice(&[100i64, 101]),
            vec!["h0".to_string(), "h1".to_string()],
        )
        .expect("live test node");

    assert_eq!(result.prefix_len, 0);
    assert_eq!(result.total_len, 2);
    assert!(result.inserted_host_node.is_some());
    assert!(!result.host_insert_dropped);
    assert!(
        matches!(result.cache_actions.as_slice(), [action] if matches!(action.as_any().downcast_ref::<UpdatePendingBackupOnNodeSplit>(), Some(UpdatePendingBackupOnNodeSplit { ack_id, .. }) if *ack_id == Some(leaf)))
    );
}

#[test]
fn insert_host_splits_a_host_chain_and_divides_the_hash() {
    let mut tc = core();
    let root = tc.arena.root();
    tc.insert_host(
        tc.arena.node(root).id,
        /* extra_key = */ None,
        vec![1, 2, 3],
        Tensor::from_slice(&[100i64, 101, 102]),
        vec!["h0", "h1", "h2"]
            .into_iter()
            .map(String::from)
            .collect(),
    )
    .expect("live test node");
    let result = tc
        .insert_host(
            tc.arena.node(root).id,
            /* extra_key = */ None,
            vec![1, 9],
            Tensor::from_slice(&[200i64, 201]),
            vec!["g0".to_string(), "g1".to_string()],
        )
        .expect("live test node");
    assert_eq!(result.prefix_len, 1);
    let new_node = tc.arena.node(
        tc.arena
            .resolve(result.inserted_host_node.unwrap())
            .expect("live test node"),
    );
    assert!(
        new_node
            .host_value(FULL)
            .equal(&Tensor::from_slice(&[201i64]))
    );
    assert_eq!(new_node.hash_value, Some(vec!["g1".to_string()]));
    // The split divided the chain's host value and hash at the boundary.
    let split_parent = new_node.parent();
    let parent = tc.arena.node(split_parent);
    assert!(
        parent
            .host_value(FULL)
            .equal(&Tensor::from_slice(&[100i64]))
    );
    assert_eq!(parent.hash_value, Some(vec!["h0".to_string()]));
    tc.sanity_check(&[], &[]);
}

#[test]
fn insert_host_hash_slices_by_pages_not_atoms() {
    let params = CacheInitParams {
        page_size: 2,
        ..Default::default()
    };
    let mut tc: UnifiedTreeCore<Vec<i64>> = UnifiedTreeCore::new(params, vec![FULL]);
    let root = tc.arena.root();
    tc.insert_host(
        tc.arena.node(root).id,
        /* extra_key = */ None,
        vec![1, 2],
        Tensor::from_slice(&[100i64, 101]),
        vec!["h0".to_string()],
    )
    .expect("live test node");
    let result = tc
        .insert_host(
            tc.arena.node(root).id,
            /* extra_key = */ None,
            vec![1, 2, 3, 4],
            Tensor::from_slice(&[200i64, 201, 202, 203]),
            vec!["g0".to_string(), "g1".to_string()],
        )
        .expect("live test node");
    assert_eq!(result.prefix_len, 2);
    let new_node = tc.arena.node(
        tc.arena
            .resolve(result.inserted_host_node.unwrap())
            .expect("live test node"),
    );
    // Two matched atoms are ONE page: only g0 is consumed.
    assert_eq!(new_node.hash_value, Some(vec!["g1".to_string()]));
    assert!(
        new_node
            .host_value(FULL)
            .equal(&Tensor::from_slice(&[202i64, 203]))
    );
}

#[test]
fn insert_host_full_match_reports_only_a_backuped_node() {
    let mut tc = core();
    tc.insert(&insert_params(&vec![1, 2], &[10, 11]));
    let leaf = tc
        .match_prefix(&match_params(&vec![1, 2]))
        .best_match_node_id;
    let root = tc.arena.root();
    // The device-only match consumes the supplied host slots.
    let result = tc
        .insert_host(
            tc.arena.node(root).id,
            /* extra_key = */ None,
            vec![1, 2],
            Tensor::from_slice(&[100i64, 101]),
            vec!["h0".to_string(), "h1".to_string()],
        )
        .expect("live test node");
    assert_eq!(result.prefix_len, 0);
    assert_eq!(result.inserted_host_node, Some(leaf));
    assert!(!result.host_insert_dropped);
    // The refill owns these rows; a repeat reports only the duplicate prefix.
    assert!(
        tc.arena
            .node(tc.arena.resolve(leaf).expect("live test node"))
            .host_value(FULL)
            .equal(&Tensor::from_slice(&[100i64, 101]))
    );
    let result = tc
        .insert_host(
            tc.arena.node(root).id,
            /* extra_key = */ None,
            vec![1, 2],
            Tensor::from_slice(&[100i64, 101]),
            vec!["h0".to_string(), "h1".to_string()],
        )
        .expect("live test node");
    assert_eq!(result.inserted_host_node, Some(leaf));
    assert!(!result.host_insert_dropped);
}

#[test]
#[ignore]
#[should_panic(expected = "insert_host: parent")]
fn insert_host_panics_on_a_colliding_page() {
    // TODO: unconstructible today — the insert_host walk (like the python one)
    // follows any child on the suffix page instead of breaking at a dead node,
    // so the add path never sees an occupied page; the assert is defensive-only.
    let mut tc = core();
    tc.set_hicache_enabled();
    tc.insert(&insert_params(&vec![1, 2], &[10, 11]));
    let root = tc.arena.root();
    // A host suffix colliding with the device-valued child's first page.
    tc.insert_host(
        tc.arena.node(root).id,
        /* extra_key = */ None,
        vec![1, 9],
        Tensor::from_slice(&[100i64, 101]),
        vec!["h0".to_string(), "h1".to_string()],
    )
    .expect("live test node");
}

#[test]
fn insert_host_empty_key_is_a_noop() {
    let mut tc = core();
    let root = tc.arena.root();
    let result = tc
        .insert_host(
            tc.arena.node(root).id,
            /* extra_key = */ None,
            vec![],
            Tensor::from_slice(&[0i64; 0]),
            vec![],
        )
        .expect("live test node");
    assert_eq!(result.prefix_len, 0);
    assert!(result.mamba_exist);
    assert_eq!(result.inserted_host_node, None);
    assert!(!result.host_insert_dropped);
    assert_eq!(tc.arena.len(), 1);
}

#[test]
fn commit_backup_attaches_the_host_value() {
    let mut tc = core();
    tc.insert(&insert_params(&vec![1, 2], &[10, 11]));
    let leaf = tc
        .match_prefix(&match_params(&vec![1, 2]))
        .best_match_node_id;
    tc.commit_backup(leaf, Tensor::from_slice(&[100i64, 101]), HashMap::new())
        .expect("live test node");
    let node = tc
        .arena
        .node(tc.arena.resolve(leaf).expect("live test node"));
    assert!(node.backuped());
    assert!(
        node.host_value(FULL)
            .equal(&Tensor::from_slice(&[100i64, 101]))
    );
}

#[test]
fn build_backup_spec_reads_the_device_value() {
    let mut tc = core();
    tc.insert(&insert_params(&vec![1, 2], &[10, 11]));
    let leaf = tc
        .match_prefix(&match_params(&vec![1, 2]))
        .best_match_node_id;
    let (device_value, comp_xfers) = tc.build_backup_spec(leaf).expect("live test node");
    assert!(device_value.equal(&Tensor::from_slice(&[10i64, 11])));
    assert!(comp_xfers.is_empty());
}

#[test]
fn build_backup_spec_skips_full_kv_for_an_already_backuped_node() {
    let mut tc = core();
    tc.insert(&insert_params(&vec![1, 2], &[10, 11]));
    let leaf = tc
        .match_prefix(&match_params(&vec![1, 2]))
        .best_match_node_id;

    tc.commit_backup(leaf, Tensor::from_slice(&[100i64, 101]), HashMap::new())
        .expect("live test node");
    assert!(
        tc.arena
            .node(tc.arena.resolve(leaf).expect("live test node"))
            .backuped()
    );

    let (device_value, comp_xfers) = tc.build_backup_spec(leaf).expect("live test node");
    assert_eq!(device_value.numel(), 0);
    assert!(comp_xfers.is_empty());
}

#[test]
fn commit_backup_preserves_full_kv_when_host_indices_are_empty() {
    let mut tc = core();
    tc.insert(&insert_params(&vec![1, 2], &[10, 11]));
    let leaf = tc
        .match_prefix(&match_params(&vec![1, 2]))
        .best_match_node_id;

    tc.commit_backup(leaf, Tensor::from_slice(&[100i64, 101]), HashMap::new())
        .expect("live test node");
    tc.commit_backup(leaf, Tensor::from_slice(&[] as &[i64]), HashMap::new())
        .expect("live test node");

    let node = tc
        .arena
        .node(tc.arena.resolve(leaf).expect("live test node"));
    assert!(
        node.host_value(FULL)
            .equal(&Tensor::from_slice(&[100i64, 101]))
    );
}

// Two backuped device nodes [1,2] -> [3,4]; returns (parent, child) ids.
fn backuped_chain(tc: &mut UnifiedTreeCore<Vec<i64>>) -> (NodeIdx_, NodeIdx_) {
    tc.insert(&insert_params(&vec![1, 2], &[10, 11]));
    tc.insert(&insert_params(&vec![1, 2, 3, 4], &[10, 11, 12, 13]));
    let parent = tc
        .match_prefix(&match_params(&vec![1, 2]))
        .best_match_node_id;
    let child = tc
        .match_prefix(&match_params(&vec![1, 2, 3, 4]))
        .best_match_node_id;
    tc.commit_backup(parent, Tensor::from_slice(&[20i64, 21]), HashMap::new())
        .expect("live test node");
    tc.commit_backup(child, Tensor::from_slice(&[22i64, 23]), HashMap::new())
        .expect("live test node");
    for node_id in [parent, child] {
        tc.mark_write_through_pending(vec![node_id], node_id)
            .expect("live test node");
        tc.finish_write_through(vec![node_id], node_id)
            .expect("live test node");
    }
    (
        tc.arena.resolve(parent).expect("live test node"),
        tc.arena.resolve(child).expect("live test node"),
    )
}

// Demote `node_id` (device release of a backuped node), discarding the frees.
fn demote_node(tc: &mut UnifiedTreeCore<Vec<i64>>, node_id: NodeIdx_) {
    tc.demote(tc.arena.node(node_id).id)
        .expect("backuped live test node");
}

#[test]
fn demote_releases_the_device_value_and_keeps_the_host_copy() {
    let mut tc = core();
    let (_parent, child) = backuped_chain(&mut tc);
    demote_node(&mut tc, child);
    let node = tc.arena.node(child);
    assert!(node.evicted() && node.backuped());
    assert_eq!(tc.full_evictable_size(), 2);
    tc.sanity_check(&[], &[]);
}

#[test]
fn build_load_back_spec_collects_the_evicted_chain_ancestors_first() {
    let mut tc = core();
    let (parent, child) = backuped_chain(&mut tc);
    demote_node(&mut tc, child);
    demote_node(&mut tc, parent);
    let (kv_xfer, comp_xfers) = tc
        .build_load_back_spec(tc.arena.node(child).id, /* req = */ None)
        .expect("live test node");
    assert_eq!(kv_xfer.name, PoolName::Kv);
    assert!(
        kv_xfer
            .host_indices
            .unwrap()
            .equal(&Tensor::from_slice(&[20i64, 21, 22, 23]))
    );
    assert!(kv_xfer.device_indices.is_none());
    assert_eq!(
        kv_xfer.nodes_to_load,
        Some(vec![tc.arena.node(parent).id, tc.arena.node(child).id])
    );
    assert!(comp_xfers.is_empty());
}

#[test]
fn build_load_back_spec_returns_an_empty_transfer_for_a_device_backed_node() {
    let mut tc = core();
    let (_parent, child) = backuped_chain(&mut tc);
    let (kv_xfer, comp_xfers) = tc
        .build_load_back_spec(tc.arena.node(child).id, /* req = */ None)
        .expect("live test node");
    let host_indices = kv_xfer.host_indices.unwrap();
    assert_eq!(host_indices.numel(), 0);
    assert_eq!(host_indices.kind(), Kind::Int64);
    assert_eq!(kv_xfer.nodes_to_load, Some(vec![]));
    assert!(comp_xfers.is_empty());
}

#[test]
fn commit_load_back_reattaches_device_slices_and_restores_the_match() {
    let mut tc = core();
    let (parent, child) = backuped_chain(&mut tc);
    demote_node(&mut tc, child);
    demote_node(&mut tc, parent);
    // Coexistence tracking is intentionally lazy and may retain stale entries
    // after demotion. Remove them so this test observes the ack-time refresh.
    tc.full_coexisting_host_nodes.discard(parent);
    tc.full_coexisting_host_nodes.discard(child);
    let (kv_xfer, comp_xfers) = tc
        .build_load_back_spec(tc.arena.node(child).id, /* req = */ None)
        .expect("live test node");
    let actions = tc
        .commit_load_back(
            tc.arena.node(child).id,
            Tensor::from_slice(&[50i64, 51, 52, 53]),
            kv_xfer,
            comp_xfers,
        )
        .expect("live transfer nodes");
    assert!(actions.is_empty());
    assert!(
        tc.arena
            .device_value(parent, FULL)
            .equal(&Tensor::from_slice(&[50i64, 51]))
    );
    assert!(
        tc.arena
            .device_value(child, FULL)
            .equal(&Tensor::from_slice(&[52i64, 53]))
    );
    // Write-through does not need an in-flight Full host pin. Duplicate
    // tracking is refreshed only when the orchestrator acknowledges the load.
    assert!(!tc.arena.node(parent).is_load_back_pending());
    assert!(!tc.arena.node(child).is_load_back_pending());
    assert!(!tc.full_coexisting_host_nodes.contains(parent));
    assert!(!tc.full_coexisting_host_nodes.contains(child));
    assert_eq!(tc.full_evictable_size(), 4);
    // The orchestrator re-locks the loaded path right after commit; that lock walk
    // also re-evaluates the parent's transient D-leaf membership.
    tc.inc_lock_ref(tc.arena.node(child).id, ComponentSet::EMPTY)
        .expect("live test node");
    tc.dec_lock_ref(
        tc.arena.node(child).id,
        /* params = */
        &DecLockRefParams {
            node_id: Some(tc.arena.node(child).id),
            skipped_lock_components: ComponentSet::EMPTY,
            ..Default::default()
        },
        /* skip_swa = */ false,
    )
    .expect("live test node");
    tc.finish_load_back(tc.arena.node(child).id)
        .expect("live test node");
    assert!(tc.full_coexisting_host_nodes.contains(parent));
    assert!(tc.full_coexisting_host_nodes.contains(child));
    tc.sanity_check(&[], &[]);
    let result = tc.match_prefix(&match_params(&vec![1, 2, 3, 4]));
    assert!(matched_device_indices(&tc, &result).equal(&Tensor::from_slice(&[50i64, 51, 52, 53])));
}

#[test]
fn device_eviction_and_demote_skip_a_load_back_pinned_chain() {
    let mut tc = UnifiedTreeCore::new(
        CacheInitParams {
            is_write_back: true,
            ..CacheInitParams::default()
        },
        vec![FULL],
    );
    let (parent, child) = backuped_chain(&mut tc);
    demote_node(&mut tc, child);
    demote_node(&mut tc, parent);
    tc.full_coexisting_host_nodes.discard(parent);
    tc.full_coexisting_host_nodes.discard(child);
    let (kv_xfer, comp_xfers) = tc
        .build_load_back_spec(tc.arena.node(child).id, /* req = */ None)
        .expect("live test node");
    tc.commit_load_back(
        tc.arena.node(child).id,
        Tensor::from_slice(&[50i64, 51, 52, 53]),
        kv_xfer,
        comp_xfers,
    )
    .expect("live transfer nodes");
    let anchor_id = tc.arena.node(child).id;
    assert_eq!(tc.arena.node(parent).load_back_pending_id, Some(anchor_id));
    assert_eq!(tc.arena.node(child).load_back_pending_id, Some(anchor_id));
    assert!(!tc.full_coexisting_host_nodes.contains(parent));
    assert!(!tc.full_coexisting_host_nodes.contains(child));
    // The pin alone keeps the in-flight chain out of device eviction.
    tc.evict_device_start(FULL, 4);
    let (next, _) = tc.evict_device_next_node(FULL, &HashMap::new());
    assert_eq!(next, None);
    tc.evict_device_end(FULL);
    tc.demote(tc.arena.node(child).id).expect("live test node");
    assert!(tc.arena.has_device_value(child, FULL));
    tc.finish_load_back(tc.arena.node(child).id)
        .expect("live test node");
    assert!(!tc.arena.node(parent).is_load_back_pending());
    assert!(!tc.arena.node(child).is_load_back_pending());
    assert!(tc.full_coexisting_host_nodes.contains(parent));
    assert!(tc.full_coexisting_host_nodes.contains(child));
    // The ack re-arms leaf-set membership and demotion.
    tc.evict_device_start(FULL, 4);
    let (next, _) = tc.evict_device_next_node(FULL, &HashMap::new());
    assert_eq!(next, Some(tc.arena.node(child).id));
    tc.evict_device_end(FULL);
    tc.demote(tc.arena.node(child).id)
        .expect("backuped live test node");
    assert!(!tc.arena.has_device_value(child, FULL));
    tc.sanity_check(&[], &[]);
}

#[test]
fn component_has_host_value_only_tracks_the_demote_and_load_back_cycle() {
    let mut tc = core();
    tc.insert(&insert_params(&vec![1], &[10]));
    let leaf = tc.match_prefix(&match_params(&vec![1])).best_match_node_id;
    assert!(
        !tc.component_has_host_value_only(leaf, FULL)
            .expect("live test node")
    );
    tc.commit_backup(leaf, Tensor::from_slice(&[20i64]), HashMap::new())
        .expect("live test node");
    // Device value still present: backuped but not host-only.
    assert!(
        !tc.component_has_host_value_only(leaf, FULL)
            .expect("live test node")
    );
    let leaf_idx = tc.arena.resolve(leaf).expect("live test node");
    demote_node(&mut tc, leaf_idx);
    assert!(
        tc.component_has_host_value_only(leaf, FULL)
            .expect("live test node")
    );
    let (kv_xfer, comp_xfers) = tc
        .build_load_back_spec(leaf, /* req = */ None)
        .expect("live test node");
    tc.commit_load_back(leaf, Tensor::from_slice(&[30i64]), kv_xfer, comp_xfers)
        .expect("live transfer nodes");
    assert!(
        !tc.component_has_host_value_only(leaf, FULL)
            .expect("live test node")
    );
    tc.finish_load_back(leaf).expect("live test node");
    tc.sanity_check(&[], &[]);
}

#[test]
fn demote_rejects_unbackuped_and_evicted_nodes() {
    let mut tc = core();
    tc.insert(&insert_params(&vec![1], &[10]));
    let leaf = tc.match_prefix(&match_params(&vec![1])).best_match_node_id;

    assert!(matches!(
        tc.demote(leaf),
        Err(TreeCoreRuntimeError::InvalidDemoteState {
            node_id,
            evicted: false,
            backuped: false,
        }) if node_id == leaf
    ));

    tc.commit_backup(leaf, Tensor::from_slice(&[20i64]), HashMap::new())
        .expect("live test node");
    tc.demote(leaf).expect("backuped live test node");
    assert!(matches!(
        tc.demote(leaf),
        Err(TreeCoreRuntimeError::InvalidDemoteState {
            node_id,
            evicted: true,
            backuped: true,
        }) if node_id == leaf
    ));
}

// A write-back victim [1] whose D->H copy is queued but not acknowledged:
// its host value is committed and it stays an unlocked D-leaf.
fn leaf_with_write_in_flight(tc: &mut UnifiedTreeCore<Vec<i64>>) -> NodeId {
    tc.insert(&insert_params(&vec![1], &[10]));
    let leaf = tc.match_prefix(&match_params(&vec![1])).best_match_node_id;
    tc.commit_backup(leaf, Tensor::from_slice(&[20i64]), HashMap::new())
        .expect("live test node");
    tc.mark_write_through_pending(vec![leaf], leaf)
        .expect("live test node");
    assert!(tc.inspect_is_device_evictable_leaf(leaf));
    leaf
}

#[test]
#[should_panic(expected = "while write Some(")]
fn demote_panics_while_the_backup_still_reads_the_device_slots() {
    let mut tc = write_back_core();
    let leaf = leaf_with_write_in_flight(&mut tc);
    let _ = tc.demote(leaf);
}

#[test]
#[should_panic(expected = "in flight")]
fn evicting_a_device_leaf_panics_while_its_write_is_in_flight() {
    let mut tc = write_back_core();
    let leaf = leaf_with_write_in_flight(&mut tc);
    let _ = tc.evict_device_leaf(leaf, /* is_write_back = */ true);
}

#[test]
fn demote_after_the_ack_frees_the_device_slots() {
    let mut tc = write_back_core();
    let leaf = leaf_with_write_in_flight(&mut tc);
    tc.finish_write_through(vec![leaf], leaf)
        .expect("live test node");
    let step = tc.demote(leaf).expect("acked backup");
    assert_eq!(step.tracker[&FULL], 1);
    tc.sanity_check(&[], &[]);
}

#[test]
fn fallible_node_boundaries_reject_stale_handles() {
    let mut tc = core();
    let stale_root = tc.root_node_handle(/* extra_key = */ None);
    tc.reset();
    let live_root = tc.root_node_handle(/* extra_key = */ None);

    assert!(matches!(
        tc.validate_node_handles(&[live_root, stale_root]),
        Err(NodeAccessError { node_id }) if node_id == stale_root
    ));
    assert!(matches!(
        tc.insert_host_in_namespace(
            stale_root,
            KeyNamespaceRef::default(),
            vec![1],
            Tensor::from_slice(&[10i64]),
            vec!["hash".to_string()],
            None,
        ),
        Err(TreeCoreRuntimeError::NodeAccess(NodeAccessError { node_id }))
            if node_id == stale_root
    ));

    assert!(matches!(
        tc.demote(stale_root),
        Err(TreeCoreRuntimeError::NodeAccess(NodeAccessError { node_id }))
            if node_id == stale_root
    ));
    assert!(matches!(
        tc.build_hicache_transfers(
            FULL,
            stale_root,
            CacheTransferPhase::BackupStorage,
            /* host_indices = */ None,
            /* token_ids = */ None,
            /* prefetch_tokens = */ 0,
            /* staging_tokens = */ 0,
            /* last_hash = */ None,
        ),
        Err(TreeCoreRuntimeError::NodeAccess(NodeAccessError { node_id }))
            if node_id == stale_root
    ));
    assert!(matches!(
        tc.build_load_back_spec(stale_root, /* req = */ None),
        Err(TreeCoreRuntimeError::NodeAccess(NodeAccessError { node_id }))
            if node_id == stale_root
    ));
    assert!(matches!(
        tc.build_external_linker_offload_transfers(stale_root),
        Err(NodeAccessError { node_id }) if node_id == stale_root
    ));
    assert!(matches!(
        tc.mark_external_cache_stored_path(stale_root, live_root),
        Err(TreeCoreRuntimeError::NodeAccess(NodeAccessError { node_id }))
            if node_id == stale_root
    ));
    assert!(matches!(
        tc.mark_external_cache_stored_path(live_root, stale_root),
        Err(TreeCoreRuntimeError::NodeAccess(NodeAccessError { node_id }))
            if node_id == stale_root
    ));
    assert!(matches!(
        tc.mark_external_linker_offload_pending(stale_root),
        Err(TreeCoreRuntimeError::NodeAccess(NodeAccessError { node_id }))
            if node_id == stale_root
    ));
    assert!(matches!(
        tc.finish_external_linker_offload(&[live_root, stale_root], live_root, true),
        Err(TreeCoreRuntimeError::NodeAccess(NodeAccessError { node_id }))
            if node_id == stale_root
    ));
    assert!(
        !tc.arena
            .node(tc.arena.resolve(live_root).expect("live root"))
            .external_cache_stored
    );
    assert!(matches!(
        tc.get_hash_values(stale_root),
        Err(NodeAccessError { node_id }) if node_id == stale_root
    ));
    assert!(matches!(
        tc.dfs_weight_order(&[stale_root]),
        Err(NodeAccessError { node_id }) if node_id == stale_root
    ));

    assert!(tc.is_root(live_root).expect("live root"));
}

#[test]
fn match_prefix_with_hicache_splits_a_host_only_backuped_node() {
    let mut tc = core();
    tc.set_hicache_enabled();
    tc.insert(&insert_params(&vec![1, 2, 3, 4], &[10, 11, 12, 13]));
    let leaf = tc
        .match_prefix(&match_params(&vec![1, 2, 3, 4]))
        .best_match_node_id;
    tc.commit_backup(
        leaf,
        Tensor::from_slice(&[100i64, 101, 102, 103]),
        HashMap::new(),
    )
    .expect("live test node");
    tc.demote(leaf).expect("backuped live test node");
    // The partial match splits the host-only node; the host prefix stays usable.
    let result = tc.match_prefix(&match_params(&vec![1, 2, 9]));
    assert_eq!(result.device_prefix_len, 0);
    let root = tc.arena.root();
    assert_eq!(result.last_device_node_id, tc.arena.node(root).id);
    assert_eq!(result.host_hit_length, 2);
    assert_eq!(result.best_match_node_id, result.last_host_node_id);
    let parent = tc
        .arena
        .resolve(result.best_match_node_id)
        .expect("live test node");
    let child = tc.arena.node(parent).children[&(KeyNamespace::default(), vec![3])];
    {
        let parent_node = tc.arena.node(parent);
        assert_eq!(parent_node.key, vec![1, 2]);
        assert!(parent_node.evicted() && parent_node.backuped());
        assert!(
            parent_node
                .host_value(FULL)
                .equal(&Tensor::from_slice(&[100i64, 101]))
        );
    }
    let child_node = tc.arena.node(child);
    assert_eq!(child_node.key, vec![3, 4]);
    assert!(child_node.evicted() && child_node.backuped());
    assert!(
        child_node
            .host_value(FULL)
            .equal(&Tensor::from_slice(&[102i64, 103]))
    );
    tc.sanity_check(&[], &[]);
}

#[test]
fn mixed_backup_evict_insert_keeps_the_leaf_sets_disjoint() {
    let mut tc = core();
    tc.set_hicache_enabled();
    tc.insert(&insert_params(&vec![1, 2], &[10, 11]));
    tc.insert(&insert_params(&vec![101, 102], &[20, 21]));
    tc.insert(&insert_params(&vec![201, 202], &[30, 31]));
    tc.insert(&insert_params(&vec![301, 302], &[40, 41]));
    tc.insert(&insert_params(&vec![401, 402], &[50, 51]));
    // Backing up (and thereby re-stamping) the first three chains leaves the
    // two unbacked chains as the oldest eviction victims.
    let first = tc
        .match_prefix(&match_params(&vec![1, 2]))
        .best_match_node_id;
    tc.commit_backup(first, Tensor::from_slice(&[100i64, 101]), HashMap::new())
        .expect("live test node");
    let second = tc
        .match_prefix(&match_params(&vec![101, 102]))
        .best_match_node_id;
    tc.commit_backup(second, Tensor::from_slice(&[102i64, 103]), HashMap::new())
        .expect("live test node");
    let third = tc
        .match_prefix(&match_params(&vec![201, 202]))
        .best_match_node_id;
    tc.commit_backup(third, Tensor::from_slice(&[104i64, 105]), HashMap::new())
        .expect("live test node");
    for node_id in [first, second, third] {
        tc.mark_write_through_pending(vec![node_id], node_id)
            .expect("live test node");
        tc.finish_write_through(vec![node_id], node_id)
            .expect("live test node");
    }
    let mut tracker = HashMap::from([(FULL, 0)]);
    let (mut df, mut hf) = (HashMap::new(), HashMap::new());
    tc.evict_device_start(FULL, /* request_cnt = */ 4);
    loop {
        let (leaf, step) = tc.evict_device_next_node(FULL, &tracker);
        accumulate_step(step, &mut tracker, &mut df, &mut hf);
        let Some(leaf) = leaf else { break };
        let (_, step) = tc
            .evict_device_leaf(leaf, /* is_write_back = */ false)
            .expect("live test node");
        accumulate_step(step, &mut tracker, &mut df, &mut hf);
    }
    tc.evict_device_end(FULL);
    assert_eq!(tracker[&FULL], 4);
    // The unbacked chains died outright.
    assert_eq!(
        tc.match_prefix(&match_params(&vec![301, 302]))
            .device_prefix_len,
        0
    );
    assert_eq!(
        tc.match_prefix(&match_params(&vec![401, 402]))
            .device_prefix_len,
        0
    );
    tc.insert(&insert_params(&vec![501, 502], &[60, 61]));
    tc.insert(&insert_params(&vec![601, 602], &[70, 71]));
    tc.insert(&insert_params(&vec![701, 702], &[80, 81]));
    // D-leaf / H-leaf membership stays mutually exclusive after the mixed traffic.
    for node in tc.collect_all_nodes_() {
        assert!(
            !(tc.evictable_device_leaves.contains(node) && tc.evictable_host_leaves.contains(node))
        );
    }
    tc.sanity_check(&[], &[]);
}

fn write_back_core() -> UnifiedTreeCore<Vec<i64>> {
    UnifiedTreeCore::new(
        CacheInitParams {
            is_write_back: true,
            ..Default::default()
        },
        vec![FULL],
    )
}

// A device-on unbacked leaf [1,2] with a host-only child [3,4] under it.
fn unbacked_leaf_with_host_child(tc: &mut UnifiedTreeCore<Vec<i64>>) -> (NodeIdx_, NodeIdx_) {
    tc.insert(&insert_params(&vec![1, 2], &[10, 11]));
    let leaf = tc
        .match_prefix(&match_params(&vec![1, 2]))
        .best_match_node_id;
    let child = tc
        .arena
        .alloc_child(
            tc.arena.resolve(leaf).expect("live test node"),
            /* key = */ vec![3, 4],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    tc.arena
        .set_host_value(child, FULL, Tensor::from_slice(&[20i64, 21]));
    tc.update_evictable_leaf_sets_(child);
    tc.update_evictable_leaf_sets_(tc.arena.resolve(leaf).expect("live test node"));
    (tc.arena.resolve(leaf).expect("live test node"), child)
}

#[test]
fn drop_subtree_no_host_frees_the_leaf_and_its_host_descendants() {
    let mut tc = write_back_core();
    let (leaf, _child) = unbacked_leaf_with_host_child(&mut tc);
    let mut tracker = HashMap::from([(FULL, 0)]);
    let (mut df, mut hf) = (HashMap::new(), HashMap::new());
    let (dropped, step) = tc
        .drop_subtree_no_host(tc.arena.node(leaf).id)
        .expect("live test node");
    accumulate_step(step, &mut tracker, &mut df, &mut hf);
    assert!(dropped);
    // Under EvictLayer::All only device tokens enter the tracker; host
    // frees ride the host_frees tensors.
    assert_eq!(tracker[&FULL], 2);
    assert_eq!(df[&FULL].len(), 1);
    assert!(df[&FULL][0].equal(&Tensor::from_slice(&[10i64, 11])));
    assert_eq!(hf[&FULL].len(), 1);
    assert!(hf[&FULL][0].equal(&Tensor::from_slice(&[20i64, 21])));
    assert_eq!(tc.arena.len(), 1);
    let result = tc.match_prefix(&match_params(&vec![1, 2]));
    assert_eq!(result.device_prefix_len, 0);
    tc.sanity_check(&[], &[]);
}

#[test]
fn drop_subtree_no_host_removes_a_deeper_host_chain_child_first() {
    let mut tc = write_back_core();
    let (leaf, child) = unbacked_leaf_with_host_child(&mut tc);
    let grandchild = tc
        .arena
        .alloc_child(
            child,
            /* key = */ vec![5],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    tc.arena
        .set_host_value(grandchild, FULL, Tensor::from_slice(&[22i64]));
    tc.update_evictable_leaf_sets_(grandchild);
    tc.update_evictable_leaf_sets_(child);
    let mut tracker = HashMap::from([(FULL, 0)]);
    let (mut df, mut hf) = (HashMap::new(), HashMap::new());
    let (dropped, step) = tc
        .drop_subtree_no_host(tc.arena.node(leaf).id)
        .expect("live test node");
    accumulate_step(step, &mut tracker, &mut df, &mut hf);
    assert!(dropped);
    assert_eq!(tracker[&FULL], 2);
    assert_eq!(hf[&FULL].len(), 2);
    assert_eq!(tc.arena.len(), 1);
    tc.sanity_check(&[], &[]);
}

#[test]
fn drop_subtree_no_host_bails_on_a_locked_descendant() {
    let mut tc = write_back_core();
    let (leaf, child) = unbacked_leaf_with_host_child(&mut tc);
    tc.arena
        .node_mut(child)
        .set_lock_ref_(ValueSlotIdx::host(FULL), 1);
    let mut tracker = HashMap::from([(FULL, 0)]);
    let (mut df, mut hf) = (HashMap::new(), HashMap::new());
    let (dropped, step) = tc
        .drop_subtree_no_host(tc.arena.node(leaf).id)
        .expect("live test node");
    accumulate_step(step, &mut tracker, &mut df, &mut hf);
    assert!(!dropped);
    assert_eq!(tracker[&FULL], 0);
    assert!(df.is_empty() && hf.is_empty());
    assert_eq!(tc.arena.len(), 3);
}

#[test]
fn drop_subtree_no_host_bails_on_a_host_locked_root() {
    let mut tc = write_back_core();
    let (leaf, _child) = unbacked_leaf_with_host_child(&mut tc);
    tc.arena
        .node_mut(leaf)
        .set_lock_ref_(ValueSlotIdx::host(FULL), 1);
    let (dropped, _step) = tc
        .drop_subtree_no_host(tc.arena.node(leaf).id)
        .expect("live test node");
    assert!(!dropped);
    assert_eq!(tc.arena.len(), 3);
}

#[test]
#[should_panic(expected = "is not a D-leaf")]
fn drop_subtree_no_host_panics_on_a_non_device_leaf() {
    let mut tc = write_back_core();
    tc.insert(&insert_params(&vec![1, 2], &[10, 11]));
    tc.insert(&insert_params(&vec![1, 2, 3, 4], &[10, 11, 12, 13]));
    let parent = tc
        .match_prefix(&match_params(&vec![1, 2]))
        .best_match_node_id;
    let _ = tc.drop_subtree_no_host(parent);
}

#[test]
#[should_panic(expected = "assertion failed")]
fn drop_subtree_no_host_panics_on_a_backuped_leaf() {
    let mut tc = write_back_core();
    tc.insert(&insert_params(&vec![1, 2], &[10, 11]));
    let leaf = tc
        .match_prefix(&match_params(&vec![1, 2]))
        .best_match_node_id;
    tc.commit_backup(leaf, Tensor::from_slice(&[20i64, 21]), HashMap::new())
        .expect("live test node");
    let _ = tc.drop_subtree_no_host(leaf);
}

#[test]
fn write_back_eviction_frees_the_device_value_exactly_once() {
    // The backup pass must not free the device value the DMA still reads;
    // the post-ack pass demotes and frees it exactly once.
    let mut tc = write_back_core();
    tc.insert(&insert_params(&vec![1], &[10]));
    let leaf = tc.match_prefix(&match_params(&vec![1])).best_match_node_id;
    let mut tracker = HashMap::from([(FULL, 0)]);
    let (mut df, mut hf) = (HashMap::new(), HashMap::new());
    let (action, step) = tc.evict_device_leaf(leaf, true).expect("live test node");
    accumulate_step(step, &mut tracker, &mut df, &mut hf);
    assert_eq!(action.unwrap().node_ids, vec![leaf]);
    assert!(df.is_empty() && hf.is_empty());
    tc.commit_backup(leaf, Tensor::from_slice(&[20i64]), HashMap::new())
        .expect("live test node");
    let (action, step) = tc.evict_device_leaf(leaf, true).expect("live test node");
    accumulate_step(step, &mut tracker, &mut df, &mut hf);
    assert!(action.is_none());
    assert_eq!(tracker[&FULL], 1);
    assert_eq!(df[&FULL].len(), 1);
    assert!(df[&FULL][0].equal(&Tensor::from_slice(&[10i64])));
    assert!(
        tc.arena
            .node(tc.arena.resolve(leaf).expect("live test node"))
            .evicted()
            && tc
                .arena
                .node(tc.arena.resolve(leaf).expect("live test node"))
                .backuped()
    );
    tc.sanity_check(&[], &[]);
}

#[test]
fn insert_empty_key_is_a_noop_and_mints_no_namespace_root() {
    let mut tc = core();
    let result = tc.insert(&insert_params(&vec![], &[]));
    assert_eq!(result.prefix_len, 0);
    // Vacuously true: there is no sequence whose mamba state could be missing.
    assert!(result.mamba_exist);
    assert_eq!(tc.arena.len(), 1);
    // A namespaced empty insert never creates the namespace root.
    let result = tc.insert(&InsertParams {
        rotation_base: None,
        namespace: KeyNamespaceRef::new(Some("ghost"), None),
        ..insert_params(&vec![], &[])
    });
    assert!(result.mamba_exist);
    assert_eq!(tc.arena.len(), 1);
    assert!(!tc.arena.namespace_exists(Some("ghost")));
}

#[test]
fn root_node_handle_is_namespace_independent() {
    let mut tc = core();
    let root_handle = tc.arena.node(tc.arena.root()).id;
    assert_eq!(tc.root_node_handle(None), root_handle);
    // The single root serves every namespace, seen or not.
    assert_eq!(tc.root_node_handle(Some("ghost")), root_handle);
    assert!(!tc.arena.namespace_exists(Some("ghost")));
    tc.insert(&InsertParams {
        rotation_base: None,
        namespace: KeyNamespaceRef::new(Some("chat"), None),
        ..insert_params(&vec![1], &[10])
    });
    assert_eq!(tc.root_node_handle(Some("chat")), root_handle);
}

#[test]
fn dfs_weight_order_groups_the_heaviest_subtree_first() {
    let mut tc = core();
    tc.insert(&insert_params(&vec![1, 10], &[10, 11]));
    tc.insert(&insert_params(&vec![1, 11], &[10, 12]));
    tc.insert(&insert_params(&vec![2, 20], &[20, 21]));

    let branch_a = tc
        .match_prefix(&MatchPrefixParams {
            key: &vec![1, 99],
            namespace: KeyNamespaceRef::default(),
        })
        .last_device_node_id;
    let leaf_a1 = tc
        .match_prefix(&MatchPrefixParams {
            key: &vec![1, 10],
            namespace: KeyNamespaceRef::default(),
        })
        .last_device_node_id;
    let leaf_a2 = tc
        .match_prefix(&MatchPrefixParams {
            key: &vec![1, 11],
            namespace: KeyNamespaceRef::default(),
        })
        .last_device_node_id;
    let leaf_b = tc
        .match_prefix(&MatchPrefixParams {
            key: &vec![2, 20],
            namespace: KeyNamespaceRef::default(),
        })
        .last_device_node_id;

    assert_eq!(
        tc.dfs_weight_order(&[leaf_b, leaf_a2, leaf_a1, leaf_a1, branch_a])
            .expect("live test nodes"),
        vec![2, 3, 1, 4, 0]
    );
    assert_eq!(
        tc.dfs_weight_order(&[leaf_b, leaf_a2])
            .expect("live test nodes"),
        vec![1, 0]
    );
}

#[test]
fn get_hash_values_reads_the_nodes_own_hashes() {
    let mut tc = core();
    let (a, _b) = matched_chain(&mut tc);
    assert_eq!(
        tc.get_hash_values(tc.arena.node(a).id)
            .expect("live test node"),
        Vec::<String>::new()
    );
    tc.arena.node_mut(a).hash_value = Some(vec!["h0".to_string(), "h1".to_string()]);
    assert_eq!(
        tc.get_hash_values(tc.arena.node(a).id)
            .expect("live test node"),
        vec!["h0".to_string(), "h1".to_string()]
    );
}

#[test]
fn insert_empty_key_still_touches_the_existing_root() {
    let mut tc = core();
    tc.insert(&InsertParams {
        rotation_base: None,
        priority: 7,
        ..insert_params(&vec![], &[])
    });
    assert_eq!(tc.arena.node(tc.arena.root()).priority, 7);
    // A namespaced empty insert touches the same single root.
    tc.insert(&InsertParams {
        rotation_base: None,
        namespace: KeyNamespaceRef::new(Some("chat"), None),
        priority: 9,
        ..insert_params(&vec![], &[])
    });
    assert_eq!(tc.arena.node(tc.arena.root()).priority, 9);
}

#[test]
fn insert_into_a_named_namespace_is_isolated() {
    let mut tc = core();
    tc.insert(&InsertParams {
        rotation_base: None,
        namespace: KeyNamespaceRef::new(Some("lora-1"), None),
        ..insert_params(&vec![1, 2], &[10, 11])
    });
    // The default namespace stays empty; the named namespace hits.
    let miss = tc.match_prefix(&match_params(&vec![1, 2]));
    assert_eq!(miss.device_prefix_len, 0);
    let hit = tc.match_prefix(&MatchPrefixParams {
        key: &vec![1, 2],
        namespace: KeyNamespaceRef::new(Some("lora-1"), None),
    });
    assert!(matched_device_indices(&tc, &hit).equal(&Tensor::from_slice(&[10i64, 11])));
}

fn page2_core() -> UnifiedTreeCore<Vec<i64>> {
    UnifiedTreeCore::new(
        CacheInitParams {
            page_size: 2,
            ..Default::default()
        },
        vec![FULL],
    )
}

#[test]
fn insert_sub_page_key_is_a_noop_and_mints_no_namespace_root() {
    let mut tc = page2_core();
    let result = tc.insert(&insert_params(&vec![1], &[10]));
    assert_eq!(result.prefix_len, 0);
    assert!(result.mamba_exist);
    assert_eq!(tc.arena.len(), 1);
    let result = tc.insert(&InsertParams {
        rotation_base: None,
        namespace: KeyNamespaceRef::new(Some("ghost"), None),
        ..insert_params(&vec![1], &[10])
    });
    assert!(result.mamba_exist);
    assert_eq!(tc.arena.len(), 1);
    assert!(!tc.arena.namespace_exists(Some("ghost")));
}

#[test]
fn insert_page_size_two_drops_the_unaligned_tail() {
    let mut tc = page2_core();
    let result = tc.insert(&insert_params(&vec![1, 2, 3], &[10, 11, 12]));
    assert_eq!(result.prefix_len, 0);
    assert_eq!(tc.evictable_size_(FULL), 2);
    let leaf = tc
        .match_prefix(&match_params(&vec![1, 2]))
        .best_match_node_id;
    assert_eq!(
        tc.arena
            .node(tc.arena.resolve(leaf).expect("live test node"))
            .key,
        vec![1, 2]
    );
    assert!(
        tc.arena
            .device_value(tc.arena.resolve(leaf).expect("live test node"), FULL)
            .equal(&Tensor::from_slice(&[10i64, 11]))
    );
    tc.sanity_check(&[], &[]);
}

#[test]
fn insert_page_size_two_splits_mid_page_divergence_at_the_page_boundary() {
    let mut tc = page2_core();
    tc.insert(&insert_params(&vec![1, 2, 3, 4], &[10, 11, 12, 13]));
    // The keys share 3 atoms but pages quantize the overlap down to 2.
    let result = tc.insert(&insert_params(&vec![1, 2, 3, 9], &[20, 21, 22, 29]));
    assert_eq!(result.prefix_len, 2);
    let [action] = result.cache_actions.as_slice() else {
        panic!(
            "expected one FreeDeviceKV action, got {:?}",
            action_kinds(&result.cache_actions)
        );
    };
    let FreeDeviceKV { indices: freed } = expect_action::<FreeDeviceKV>(action.as_ref());
    assert_eq!(freed.len(), 1);
    assert!(freed[0].equal(&Tensor::from_slice(&[20i64, 21])));
    let prefix = tc
        .match_prefix(&match_params(&vec![1, 2]))
        .best_match_node_id;
    assert_eq!(
        tc.arena
            .node(tc.arena.resolve(prefix).expect("live test node"))
            .key,
        vec![1, 2]
    );
    let matched = tc.match_prefix(&match_params(&vec![1, 2, 3, 4]));
    assert!(matched_device_indices(&tc, &matched).equal(&Tensor::from_slice(&[10i64, 11, 12, 13])));
    let matched = tc.match_prefix(&match_params(&vec![1, 2, 3, 9]));
    assert!(matched_device_indices(&tc, &matched).equal(&Tensor::from_slice(&[10i64, 11, 22, 29])));
    tc.sanity_check(&[], &[]);
}

#[test]
fn match_prefix_page_size_two_splits_at_a_page_boundary() {
    let mut tc = page2_core();
    tc.insert(&insert_params(&vec![1, 2, 3, 4], &[10, 11, 12, 13]));
    // The query shares 3 atoms; pages quantize the split down to 2.
    let result = tc.match_prefix(&match_params(&vec![1, 2, 3, 9]));
    assert!(matched_device_indices(&tc, &result).equal(&Tensor::from_slice(&[10i64, 11])));
    assert_eq!(
        tc.arena
            .node(
                tc.arena
                    .resolve(result.best_match_node_id)
                    .expect("live test node")
            )
            .key,
        vec![1, 2]
    );
    // The split child stays reachable through its own page key.
    let matched = tc.match_prefix(&match_params(&vec![1, 2, 3, 4]));
    assert!(matched_device_indices(&tc, &matched).equal(&Tensor::from_slice(&[10i64, 11, 12, 13])));
    tc.sanity_check(&[], &[]);
}

#[test]
fn match_prefix_page_size_two_sub_page_query_is_an_empty_match() {
    let mut tc = page2_core();
    tc.insert(&insert_params(&vec![1, 2], &[10, 11]));
    let root = tc.arena.root();
    let result = tc.match_prefix(&match_params(&vec![1]));
    assert_eq!(result.device_prefix_len, 0);
    assert_eq!(result.best_match_node_id, tc.arena.node(root).id);
}

#[test]
fn evict_walk_page_size_two_empties_the_tree() {
    let mut tc = page2_core();
    tc.insert(&insert_params(&vec![1, 2, 3, 4], &[10, 11, 12, 13]));
    tc.insert(&insert_params(&vec![5, 6], &[14, 15]));
    let mut tracker = HashMap::from([(FULL, 0)]);
    let (mut df, mut hf) = (HashMap::new(), HashMap::new());
    tc.evict_device_start(FULL, /* request_cnt = */ 100);
    let mut evicted = 0;
    loop {
        let (leaf, step) = tc.evict_device_next_node(FULL, &tracker);
        accumulate_step(step, &mut tracker, &mut df, &mut hf);
        let Some(leaf) = leaf else { break };
        let (_, step) = tc
            .evict_device_leaf(leaf, /* is_write_back = */ false)
            .expect("live test node");
        accumulate_step(step, &mut tracker, &mut df, &mut hf);
        evicted += 1;
    }
    tc.evict_device_end(FULL);
    assert_eq!(evicted, 2);
    assert_eq!(tracker[&FULL], 6);
    assert_eq!(tc.arena.len(), 1);
    tc.sanity_check(&[], &[]);
}

#[test]
fn evict_and_detach_frees_the_device_value_and_tracks() {
    let mut tc = core();
    let root = tc.arena.root();
    let a = tc.add_new_node_(
        root,
        /* key = */ vec![1, 2],
        &Tensor::from_slice(&[10, 11]),
        /* priority = */ 0,
        /* extra_key = */ None,
    );
    // A mechanical LRU entry pins the detach branch (Full itself never lists).
    tc.device_lru_list_mut(FULL).insert_mru(a);
    let mut tracker = HashMap::from([(FULL, 0)]);
    let (mut df, mut hf) = (HashMap::new(), HashMap::new());
    let (device_freed, host_freed) = tc.evict_component_and_detach_lru_(
        a,
        FULL,
        &mut df,
        &mut hf,
        &mut Vec::new(),
        EvictLayer::Device,
        Some(&mut tracker),
    );
    assert_eq!((device_freed, host_freed), (2, 0));
    assert_eq!(tracker[&FULL], 2);
    assert_eq!(df[&FULL].len(), 1);
    assert!(!tc.device_lru_list(FULL).in_list(Some(a)));
}

#[test]
fn evict_and_detach_host_targets_the_host_tier() {
    let mut tc = core();
    let root = tc.arena.root();
    let a = tc
        .arena
        .alloc_child(
            root,
            /* key = */ vec![1, 2],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    tc.arena
        .set_host_value(a, FULL, Tensor::from_slice(&[20i64, 21]));
    let mut tracker = HashMap::from([(FULL, 0)]);
    let (mut df, mut hf) = (HashMap::new(), HashMap::new());
    let (device_freed, host_freed) = tc.evict_component_and_detach_lru_(
        a,
        FULL,
        &mut df,
        &mut hf,
        &mut Vec::new(),
        EvictLayer::Host,
        Some(&mut tracker),
    );
    assert_eq!((device_freed, host_freed), (0, 2));
    assert_eq!(tracker[&FULL], 2);
    assert!(df.is_empty());
    assert_eq!(hf[&FULL].len(), 1);
}

#[test]
fn remove_leaf_from_parent_unlinks_and_recycles() {
    let mut tc = core();
    let root = tc.arena.root();
    let a = tc
        .arena
        .alloc_child(
            root,
            /* key = */ vec![1, 2],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    tc.remove_leaf_from_parent_(a);
    assert!(tc.arena.node(root).children.is_empty());
    assert_eq!(tc.arena.len(), 1);
}

#[test]
#[should_panic(expected = "remove_leaf_from_parent_: a deletable leaf")]
fn remove_leaf_from_parent_panics_on_an_internal_node() {
    let mut tc = core();
    let root = tc.arena.root();
    let a = tc
        .arena
        .alloc_child(
            root,
            /* key = */ vec![1],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    tc.arena
        .alloc_child(
            a,
            /* key = */ vec![2],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    tc.remove_leaf_from_parent_(a);
}

// Chain root -> a -> b where a is a valueless tombstone; b's deletion
// hands the walk a's id.
fn tombstone_chain(tc: &mut UnifiedTreeCore<Vec<i64>>) -> NodeIdx_ {
    let root = tc.arena.root();
    let a = tc
        .arena
        .alloc_child(
            root,
            /* key = */ vec![1],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    let b = tc
        .arena
        .alloc_child(
            a,
            /* key = */ vec![2],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    tc.remove_leaf_from_parent_(b);
    a
}

fn delete_walk(tc: &mut UnifiedTreeCore<Vec<i64>>, from: NodeIdx_) {
    let mut tracker = HashMap::from([(FULL, 0)]);
    let (mut df, mut hf) = (HashMap::new(), HashMap::new());
    tc.iteratively_delete_tombstone_leaf_(from, &mut tracker, &mut df, &mut hf, &mut Vec::new());
}

#[test]
fn tombstone_walk_deletes_childless_valueless_ancestors() {
    let mut tc = core();
    let a = tombstone_chain(&mut tc);
    delete_walk(&mut tc, a);
    assert_eq!(tc.arena.len(), 1);
    let root = tc.arena.root();
    assert!(tc.arena.node(root).children.is_empty());
}

#[test]
fn tombstone_walk_keeps_a_device_valued_ancestor_as_a_leaf() {
    let mut tc = core();
    let a = tombstone_chain(&mut tc);
    tc.arena
        .set_device_value(a, FULL, Tensor::from_slice(&[10i64]));
    delete_walk(&mut tc, a);
    assert_eq!(tc.arena.len(), 2);
    assert!(tc.evictable_device_leaves.contains(a));
}

#[test]
fn tombstone_walk_keeps_a_host_backed_ancestor_as_an_h_leaf() {
    let mut tc = core();
    let a = tombstone_chain(&mut tc);
    tc.arena
        .set_host_value(a, FULL, Tensor::from_slice(&[10i64]));
    delete_walk(&mut tc, a);
    assert_eq!(tc.arena.len(), 2);
    assert!(tc.evictable_host_leaves.contains(a));
    assert!(!tc.evictable_device_leaves.contains(a));
}

#[test]
fn tombstone_walk_stops_at_a_locked_ancestor() {
    let mut tc = core();
    let a = tombstone_chain(&mut tc);
    tc.arena
        .node_mut(a)
        .set_lock_ref_(ValueSlotIdx::device(FULL), 1);
    delete_walk(&mut tc, a);
    assert_eq!(tc.arena.len(), 2);
}

#[test]
fn tombstone_walk_cascades_multiple_levels() {
    let mut tc = core();
    let root = tc.arena.root();
    let a = tc
        .arena
        .alloc_child(
            root,
            /* key = */ vec![1],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    let b = tc
        .arena
        .alloc_child(
            a,
            /* key = */ vec![2],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    let c = tc
        .arena
        .alloc_child(
            b,
            /* key = */ vec![3],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    tc.remove_leaf_from_parent_(c);
    delete_walk(&mut tc, b);
    assert_eq!(tc.arena.len(), 1);
}

#[test]
fn tombstone_walk_stops_at_a_host_locked_ancestor() {
    // A host lock (e.g. an in-flight write-back) pins a valueless ancestor.
    let mut tc = core();
    let a = tombstone_chain(&mut tc);
    tc.arena
        .node_mut(a)
        .set_lock_ref_(ValueSlotIdx::host(FULL), 1);
    delete_walk(&mut tc, a);
    assert_eq!(tc.arena.len(), 2);
}

#[test]
fn tombstone_walk_sweeps_orphaned_aux_device_data() {
    let mut tc = core();
    let recorder = Arc::new(SwaEvictionComponentForTest::new(
        /* leaf_priority = */ 0, /* internal_priority = */ 2,
    ));
    tc.register_component_(recorder.clone());
    let a = tombstone_chain(&mut tc);
    tc.arena.node_mut(a).values[SWA.idx()].value = Some(Tensor::from_slice(&[0i64, 1]));
    tc.device_lru_list_mut(SWA).insert_mru(a);
    let mut tracker = HashMap::new();
    let (mut df, mut hf) = (HashMap::new(), HashMap::new());
    tc.iteratively_delete_tombstone_leaf_(a, &mut tracker, &mut df, &mut hf, &mut Vec::new());
    // The orphaned Swa device data is evicted before the node is deleted.
    assert_eq!(tc.arena.len(), 1);
    assert_eq!(
        *recorder.evictions.lock().unwrap(),
        vec![(a, EvictLayer::Device)]
    );
    assert_eq!(tracker[&SWA], 2);
    assert_eq!(df[&SWA].len(), 1);
    assert!(df[&SWA][0].equal(&Tensor::from_slice(&[0i64, 1])));
    assert!(!tc.device_lru_list(SWA).in_list(Some(a)));
}

#[test]
fn tombstone_walk_sweeps_orphaned_aux_host_data() {
    let mut tc = core();
    let recorder = Arc::new(SwaEvictionComponentForTest::new(
        /* leaf_priority = */ 0, /* internal_priority = */ 2,
    ));
    tc.register_component_(recorder.clone());
    let a = tombstone_chain(&mut tc);
    tc.arena
        .node_mut(a)
        .state_mut_(ValueSlotIdx::host(SWA))
        .value = Some(Tensor::from_slice(&[5i64]));
    tc.host_lru_list_mut(SWA).insert_mru(a);
    let mut tracker = HashMap::new();
    let (mut df, mut hf) = (HashMap::new(), HashMap::new());
    tc.iteratively_delete_tombstone_leaf_(a, &mut tracker, &mut df, &mut hf, &mut Vec::new());
    // The orphaned Swa host data is evicted before the node is deleted.
    assert_eq!(tc.arena.len(), 1);
    assert_eq!(
        *recorder.evictions.lock().unwrap(),
        vec![(a, EvictLayer::Host)]
    );
    assert_eq!(tracker[&SWA], 1);
    assert_eq!(hf[&SWA].len(), 1);
    assert!(hf[&SWA][0].equal(&Tensor::from_slice(&[5i64])));
    assert!(!tc.host_lru_list(SWA).in_list(Some(a)));
}

#[test]
fn cascade_tombstones_full_after_the_component_sweep() {
    // Full's device value is cleared by the cascade, not by evict_component
    // (aux components read it while freeing); Full-only trees sweep nothing.
    let mut tc = core();
    let root = tc.arena.root();
    let a = tc.add_new_node_(
        root,
        /* key = */ vec![1],
        &Tensor::from_slice(&[10]),
        /* priority = */ 0,
        /* extra_key = */ None,
    );
    let mut tracker = HashMap::new();
    let (mut df, mut hf) = (HashMap::new(), HashMap::new());
    tc.cascade_evict_(
        a,
        BASE_COMPONENT_TYPE,
        &mut tracker,
        &mut df,
        &mut hf,
        &mut Vec::new(),
        EvictLayer::Device,
    );
    assert!(!tc.arena.has_device_value(a, FULL));
    // The trigger itself is excluded from the sweep: nothing freed here.
    assert!(df.is_empty());
    assert!(tracker.is_empty());
    assert!(!tc.evictable_device_leaves.contains(a));
}

#[test]
#[should_panic(expected = "cascade_evict_: EvictLayer::All is not a single layer")]
fn cascade_rejects_the_all_layer() {
    let mut tc = core();
    let root = tc.arena.root();
    let a = tc.add_new_node_(
        root,
        /* key = */ vec![1],
        &Tensor::from_slice(&[10]),
        /* priority = */ 0,
        /* extra_key = */ None,
    );
    let mut tracker = HashMap::new();
    let (mut df, mut hf) = (HashMap::new(), HashMap::new());
    tc.cascade_evict_(
        a,
        BASE_COMPONENT_TYPE,
        &mut tracker,
        &mut df,
        &mut hf,
        &mut Vec::new(),
        EvictLayer::All,
    );
}

#[test]
fn cascade_host_target_keeps_the_device_value() {
    let mut tc = core();
    let root = tc.arena.root();
    let a = tc.add_new_node_(
        root,
        /* key = */ vec![1],
        &Tensor::from_slice(&[10]),
        /* priority = */ 0,
        /* extra_key = */ None,
    );
    tc.arena
        .set_host_value(a, FULL, Tensor::from_slice(&[20i64]));
    let mut tracker = HashMap::new();
    let (mut df, mut hf) = (HashMap::new(), HashMap::new());
    tc.cascade_evict_(
        a,
        BASE_COMPONENT_TYPE,
        &mut tracker,
        &mut df,
        &mut hf,
        &mut Vec::new(),
        EvictLayer::Host,
    );
    // No tombstone on a host-target cascade; the D-leaf survives.
    assert!(tc.arena.has_device_value(a, FULL));
    assert!(tc.evictable_device_leaves.contains(a));
}

#[test]
fn cascade_moves_a_host_backed_node_into_the_h_leaf_set() {
    let mut tc = core();
    let root = tc.arena.root();
    let a = tc.add_new_node_(
        root,
        /* key = */ vec![1],
        &Tensor::from_slice(&[10]),
        /* priority = */ 0,
        /* extra_key = */ None,
    );
    tc.arena
        .set_host_value(a, FULL, Tensor::from_slice(&[20i64]));
    let mut tracker = HashMap::new();
    let (mut df, mut hf) = (HashMap::new(), HashMap::new());
    tc.cascade_evict_(
        a,
        BASE_COMPONENT_TYPE,
        &mut tracker,
        &mut df,
        &mut hf,
        &mut Vec::new(),
        EvictLayer::Device,
    );
    // Evicted but backuped: the node leaves the D-set and joins the H-set.
    assert!(!tc.evictable_device_leaves.contains(a));
    assert!(tc.evictable_host_leaves.contains(a));
}

// A D-leaf carrying both a Full device value and an Swa device value.
fn cascade_aux_setup(tc: &mut UnifiedTreeCore<Vec<i64>>) -> NodeIdx_ {
    let root = tc.arena.root();
    let a = tc.add_new_node_(
        root,
        /* key = */ vec![1],
        &Tensor::from_slice(&[10]),
        /* priority = */ 0,
        /* extra_key = */ None,
    );
    tc.arena.node_mut(a).values[SWA.idx()].value = Some(Tensor::from_slice(&[0i64]));
    a
}

#[test]
fn cascade_sweeps_an_equal_priority_aux_component() {
    // Swa leaf priority 0 equals Full's trigger priority: swept, not spared.
    let mut tc = core();
    let recorder = Arc::new(SwaEvictionComponentForTest::new(
        /* leaf_priority = */ 0, /* internal_priority = */ 2,
    ));
    tc.register_component_(recorder.clone());
    let a = cascade_aux_setup(&mut tc);
    let mut tracker = HashMap::new();
    let (mut df, mut hf) = (HashMap::new(), HashMap::new());
    tc.cascade_evict_(
        a,
        BASE_COMPONENT_TYPE,
        &mut tracker,
        &mut df,
        &mut hf,
        &mut Vec::new(),
        EvictLayer::Device,
    );
    assert_eq!(
        *recorder.evictions.lock().unwrap(),
        vec![(a, EvictLayer::Device)]
    );
    assert!(tc.arena.node(a).values[SWA.idx()].value.is_none());
    assert!(!tc.arena.has_device_value(a, FULL));
    assert_eq!(tracker[&SWA], 1);
    assert!(df[&SWA][0].equal(&Tensor::from_slice(&[0i64])));
}

#[test]
fn cascade_sweeps_a_lower_priority_aux_component() {
    let mut tc = core();
    let recorder = Arc::new(SwaEvictionComponentForTest::new(
        /* leaf_priority = */ -1, /* internal_priority = */ 2,
    ));
    tc.register_component_(recorder.clone());
    let a = cascade_aux_setup(&mut tc);
    let mut tracker = HashMap::new();
    let (mut df, mut hf) = (HashMap::new(), HashMap::new());
    tc.cascade_evict_(
        a,
        BASE_COMPONENT_TYPE,
        &mut tracker,
        &mut df,
        &mut hf,
        &mut Vec::new(),
        EvictLayer::Device,
    );
    assert_eq!(
        *recorder.evictions.lock().unwrap(),
        vec![(a, EvictLayer::Device)]
    );
    assert!(tc.arena.node(a).values[SWA.idx()].value.is_none());
}

#[test]
fn cascade_spares_a_higher_priority_aux_component() {
    // Swa leaf priority 1 outranks Full's trigger priority 0: kept intact.
    let mut tc = core();
    let recorder = Arc::new(SwaEvictionComponentForTest::new(
        /* leaf_priority = */ 1, /* internal_priority = */ 2,
    ));
    tc.register_component_(recorder.clone());
    let a = cascade_aux_setup(&mut tc);
    let mut tracker = HashMap::new();
    let (mut df, mut hf) = (HashMap::new(), HashMap::new());
    tc.cascade_evict_(
        a,
        BASE_COMPONENT_TYPE,
        &mut tracker,
        &mut df,
        &mut hf,
        &mut Vec::new(),
        EvictLayer::Device,
    );
    assert!(recorder.evictions.lock().unwrap().is_empty());
    assert!(tc.arena.node(a).values[SWA.idx()].value.is_some());
    // The trigger's deferred Full tombstone still lands.
    assert!(!tc.arena.has_device_value(a, FULL));
}

#[test]
fn cascade_spares_a_locked_component_of_equal_internal_priority() {
    // The Swa lock is a legit pin: leaf-collapse flattened priorities, but
    // its true internal priority matches the trigger's.
    let mut tc = core();
    let recorder = Arc::new(SwaEvictionComponentForTest::new(
        /* leaf_priority = */ 0, /* internal_priority = */ 2,
    ));
    tc.register_component_(recorder.clone());
    let a = cascade_aux_setup(&mut tc);
    tc.arena.node_mut(a).values[SWA.idx()].lock_ref = 1;
    let mut tracker = HashMap::new();
    let (mut df, mut hf) = (HashMap::new(), HashMap::new());
    tc.cascade_evict_(
        a,
        BASE_COMPONENT_TYPE,
        &mut tracker,
        &mut df,
        &mut hf,
        &mut Vec::new(),
        EvictLayer::Device,
    );
    assert!(recorder.evictions.lock().unwrap().is_empty());
    assert!(tc.arena.node(a).values[SWA.idx()].value.is_some());
    assert_eq!(tc.arena.node(a).values[SWA.idx()].lock_ref, 1);
}

#[test]
#[should_panic(expected = "a Swa device lock strands node")]
fn cascade_panics_on_a_locked_lower_internal_priority_component() {
    // A lock on a strictly-lower-priority tier is a real strand.
    let mut tc = core();
    tc.register_component_(Arc::new(SwaEvictionComponentForTest::new(
        /* leaf_priority = */ 0, /* internal_priority = */ 1,
    )));
    let a = cascade_aux_setup(&mut tc);
    tc.arena.node_mut(a).values[SWA.idx()].lock_ref = 1;
    let mut tracker = HashMap::new();
    let (mut df, mut hf) = (HashMap::new(), HashMap::new());
    tc.cascade_evict_(
        a,
        BASE_COMPONENT_TYPE,
        &mut tracker,
        &mut df,
        &mut hf,
        &mut Vec::new(),
        EvictLayer::Device,
    );
}

// An H-tier aux carrier: a raw child holding only an SWA host value.
fn cascade_host_aux_setup(tc: &mut UnifiedTreeCore<Vec<i64>>) -> NodeIdx_ {
    let root = tc.arena.root();
    let a = tc
        .arena
        .alloc_child(
            root,
            /* key = */ vec![1],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    tc.arena.set_host_value(a, SWA, Tensor::from_slice(&[0i64]));
    a
}

#[test]
fn cascade_host_spares_a_locked_component_of_equal_internal_priority() {
    // The Swa host lock is a legit pin: its true internal priority matches
    // the trigger's, so the host cascade skips it and keeps the host value.
    let mut tc = core();
    let recorder = Arc::new(SwaEvictionComponentForTest::new(
        /* leaf_priority = */ 0, /* internal_priority = */ 2,
    ));
    tc.register_component_(recorder.clone());
    let a = cascade_host_aux_setup(&mut tc);
    tc.arena
        .node_mut(a)
        .set_lock_ref_(ValueSlotIdx::host(SWA), 1);
    let mut tracker = HashMap::new();
    let (mut df, mut hf) = (HashMap::new(), HashMap::new());
    tc.cascade_evict_(
        a,
        BASE_COMPONENT_TYPE,
        &mut tracker,
        &mut df,
        &mut hf,
        &mut Vec::new(),
        EvictLayer::Host,
    );
    assert!(recorder.evictions.lock().unwrap().is_empty());
    assert!(tc.arena.has_host_value(a, SWA));
    assert_eq!(tc.arena.host_lock_ref(a, SWA), 1);
}

#[test]
#[should_panic(expected = "a Swa host lock strands node")]
fn cascade_host_panics_on_a_locked_lower_internal_priority_component() {
    // A host lock on a strictly-lower-priority tier is a real strand.
    let mut tc = core();
    tc.register_component_(Arc::new(SwaEvictionComponentForTest::new(
        /* leaf_priority = */ 0, /* internal_priority = */ 1,
    )));
    let a = cascade_host_aux_setup(&mut tc);
    tc.arena
        .node_mut(a)
        .set_lock_ref_(ValueSlotIdx::host(SWA), 1);
    let mut tracker = HashMap::new();
    let (mut df, mut hf) = (HashMap::new(), HashMap::new());
    tc.cascade_evict_(
        a,
        BASE_COMPONENT_TYPE,
        &mut tracker,
        &mut df,
        &mut hf,
        &mut Vec::new(),
        EvictLayer::Host,
    );
}

#[test]
fn evict_walk_and_driver_empty_the_tree_end_to_end() {
    // The full eviction loop: insert three leaves, walk them in LRU
    // order, evict each through the driver, and end with a bare root.
    let mut tc = core();
    tc.insert(&insert_params(&vec![1, 2], &[10, 11]));
    tc.insert(&insert_params(&vec![3], &[12]));
    tc.insert(&insert_params(&vec![4], &[13]));
    let mut tracker = HashMap::from([(FULL, 0)]);
    let (mut df, mut hf) = (HashMap::new(), HashMap::new());
    tc.evict_device_start(FULL, /* request_cnt = */ 100);
    let mut evicted = 0;
    loop {
        let (leaf, step) = tc.evict_device_next_node(FULL, &tracker);
        accumulate_step(step, &mut tracker, &mut df, &mut hf);
        let Some(leaf) = leaf else { break };
        let (backup, step) = tc
            .evict_device_leaf(leaf, /* is_write_back = */ false)
            .expect("live test node");
        accumulate_step(step, &mut tracker, &mut df, &mut hf);
        assert!(backup.is_none());
        evicted += 1;
    }
    tc.evict_device_end(FULL);
    assert_eq!(evicted, 3);
    assert_eq!(tracker[&FULL], 4);
    assert_eq!(df[&FULL].len(), 3);
    assert_eq!(tc.arena.len(), 1);
    assert_eq!(tc.evictable_device_leaves.len(), 0);
    assert_eq!(tc.evictable_size_(FULL), 0);
}

#[test]
fn evict_driver_readmits_the_parent_into_the_walk() {
    // A two-level chain evicts leaf-first: the child's eviction turns the
    // prefix node into the next walkable D-leaf.
    let mut tc = core();
    tc.insert(&insert_params(&vec![1, 2, 3], &[10, 11, 12]));
    tc.insert(&insert_params(&vec![1, 2, 9], &[10, 11, 29]));
    let mut tracker = HashMap::from([(FULL, 0)]);
    let (mut df, mut hf) = (HashMap::new(), HashMap::new());
    tc.evict_device_start(FULL, /* request_cnt = */ 100);
    let mut evicted = 0;
    loop {
        let (leaf, step) = tc.evict_device_next_node(FULL, &tracker);
        accumulate_step(step, &mut tracker, &mut df, &mut hf);
        let Some(leaf) = leaf else { break };
        let (_, step) = tc.evict_device_leaf(leaf, false).expect("live test node");
        accumulate_step(step, &mut tracker, &mut df, &mut hf);
        evicted += 1;
    }
    tc.evict_device_end(FULL);
    // Two suffix leaves plus the readmitted split-prefix node.
    assert_eq!(evicted, 3);
    assert_eq!(tracker[&FULL], 4);
    assert_eq!(tc.arena.len(), 1);
}

#[test]
fn release_all_component_layers_scrubs_a_host_leaf_from_both_leaf_sets() {
    // Host leaves only reach this helper via subtree drops; pin the discard.
    let mut tc = core();
    let (_a, b) = matched_chain(&mut tc);
    let taken = tc.arena.take_device_value(b, FULL);
    tc.arena.set_host_value(b, FULL, taken);
    tc.update_evictable_leaf_sets_(b);
    assert!(tc.evictable_host_leaves.contains(b));

    let mut tracker = HashMap::new();
    let (mut device_frees, mut host_frees) = (HashMap::new(), HashMap::new());
    tc.release_all_component_layers_(
        b,
        StorageMedium::Cpu,
        &mut tracker,
        &mut device_frees,
        &mut host_frees,
        &mut Vec::new(),
    );
    assert!(!tc.evictable_host_leaves.contains(b));
    assert!(!tc.evictable_device_leaves.contains(b));
    assert!(host_frees[&FULL][0].equal(&Tensor::from_slice(&[12i64])));
}

#[test]
fn evict_driver_deletes_through_a_tombstone_parent() {
    // A leaf under a valueless internal node cascades the delete upward.
    let mut tc = core();
    let root = tc.arena.root();
    let a = tc
        .arena
        .alloc_child(
            root,
            /* key = */ vec![1],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    let b = tc.add_new_node_(
        a,
        /* key = */ vec![2],
        &Tensor::from_slice(&[10]),
        /* priority = */ 0,
        /* extra_key = */ None,
    );
    tc.evict_device_leaf(tc.arena.node(b).id, false)
        .expect("live test node");
    assert_eq!(tc.arena.len(), 1);
}

#[test]
fn insert_after_eviction_reuses_the_slot_but_never_the_handle() {
    let mut tc = core();
    tc.insert(&insert_params(&vec![1, 2, 3], &[10, 11, 12]));
    tc.insert(&insert_params(&vec![4], &[13]));
    let leaf = tc.match_prefix(&match_params(&vec![4])).best_match_node_id;
    let leaf_idx = tc.arena.resolve(leaf).expect("live test node");
    tc.evict_device_leaf(leaf, /* is_write_back = */ false)
        .expect("live test node");
    assert_eq!(tc.arena.len(), 2);
    // The freed handle no longer resolves.
    assert!(tc.arena.resolve(leaf).is_err());
    // The splitting insert allocates its prefix node into the freed slot.
    tc.insert(&insert_params(&vec![1, 2, 9], &[20, 21, 29]));
    assert_eq!(tc.arena.len(), 4);
    let prefix = tc
        .match_prefix(&match_params(&vec![1, 2]))
        .best_match_node_id;
    // Slot recycled, but the stale handle can never alias the new node.
    assert_eq!(tc.arena.resolve(prefix).expect("live test node"), leaf_idx);
    assert_ne!(prefix, leaf);
}

#[test]
fn stale_handle_returns_err_after_its_node_is_freed() {
    let mut tc = core();
    tc.insert(&insert_params(&vec![4], &[13]));
    let leaf = tc.match_prefix(&match_params(&vec![4])).best_match_node_id;
    tc.evict_device_leaf(leaf, /* is_write_back = */ false)
        .expect("live test node");
    assert!(matches!(
        tc.inc_lock_ref(leaf, ComponentSet::EMPTY),
        Err(NodeAccessError { node_id }) if node_id == leaf
    ));
}

#[test]
fn pre_reset_handle_returns_err_after_reset() {
    let mut tc = core();
    tc.insert(&insert_params(&vec![4], &[13]));
    let leaf = tc.match_prefix(&match_params(&vec![4])).best_match_node_id;
    tc.reset();
    assert!(matches!(
        tc.arena.resolve(leaf),
        Err(NodeAccessError { node_id }) if node_id == leaf
    ));
}

#[test]
#[should_panic(expected = "is not a D-leaf")]
fn evict_driver_rejects_a_non_leaf() {
    let mut tc = core();
    tc.insert(&insert_params(&vec![1, 2, 3], &[10, 11, 12]));
    tc.insert(&insert_params(&vec![1, 2, 9], &[10, 11, 29]));
    // The split-prefix node has valued children: not a D-leaf.
    let prefix = tc
        .match_prefix(&match_params(&vec![1, 2]))
        .best_match_node_id;
    let _ = tc.evict_device_leaf(prefix, false);
}

#[test]
fn evict_driver_write_back_returns_the_backup_action_for_an_unbacked_leaf() {
    let mut tc = core();
    tc.insert(&insert_params(&vec![1], &[10]));
    let leaf = tc.match_prefix(&match_params(&vec![1])).best_match_node_id;
    let mut tracker = HashMap::from([(FULL, 0)]);
    let (mut df, mut hf) = (HashMap::new(), HashMap::new());
    let (action, step) = tc
        .evict_device_leaf(leaf, /* is_write_back = */ true)
        .expect("live test node");
    accumulate_step(step, &mut tracker, &mut df, &mut hf);
    // Write-back carries only the leaf itself; nothing is freed yet.
    assert_eq!(action.unwrap().node_ids, vec![leaf]);
    assert!(
        !tc.arena
            .node(tc.arena.resolve(leaf).expect("live test node"))
            .evicted()
    );
    assert_eq!(tracker[&FULL], 0);
    assert!(df.is_empty() && hf.is_empty());
}

#[test]
fn evict_driver_demotes_a_backuped_leaf_to_host_only() {
    let mut tc = core();
    tc.insert(&insert_params(&vec![1], &[10]));
    let leaf = tc.match_prefix(&match_params(&vec![1])).best_match_node_id;
    tc.arena.set_host_value(
        tc.arena.resolve(leaf).expect("live test node"),
        FULL,
        Tensor::from_slice(&[20i64]),
    );
    let mut tracker = HashMap::from([(FULL, 0)]);
    let (mut df, mut hf) = (HashMap::new(), HashMap::new());
    let (action, step) = tc.evict_device_leaf(leaf, false).expect("live test node");
    accumulate_step(step, &mut tracker, &mut df, &mut hf);
    assert!(action.is_none());
    // The node stays in the tree, now host-only.
    let node = tc
        .arena
        .node(tc.arena.resolve(leaf).expect("live test node"));
    assert!(node.evicted() && node.backuped());
    assert_eq!(tracker[&FULL], 1);
    assert_eq!(df[&FULL].len(), 1);
    assert!(hf.is_empty());
    assert!(
        !tc.evictable_device_leaves
            .contains(tc.arena.resolve(leaf).expect("live test node"))
    );
    assert!(
        tc.evictable_host_leaves
            .contains(tc.arena.resolve(leaf).expect("live test node"))
    );
    tc.sanity_check(&[], &[]);
}

#[test]
fn evict_device_leaf_step_counts_are_independent_of_prior_evictions() {
    let mut tc = core();
    tc.insert(&insert_params(&vec![1, 2, 3], &[10, 11, 12]));
    tc.insert(&insert_params(&vec![4], &[13]));
    let first = tc
        .match_prefix(&match_params(&vec![1, 2, 3]))
        .best_match_node_id;
    let second = tc.match_prefix(&match_params(&vec![4])).best_match_node_id;
    let (_, step) = tc
        .evict_device_leaf(first, /* is_write_back = */ false)
        .expect("live test node");
    assert_eq!(step.tracker[&FULL], 3);
    // The second step reports only its own leaf, not a running total.
    let (_, step) = tc
        .evict_device_leaf(second, /* is_write_back = */ false)
        .expect("live test node");
    assert_eq!(step.tracker[&FULL], 1);
    assert_eq!(step.device_frees[&FULL].len(), 1);
}

#[test]
fn empty_tree_device_evict_walk_returns_nothing_for_each_component() {
    let mut tc = core();
    tc.evict_device_start(FULL, /* request_cnt = */ 10);
    let (leaf, step) = tc.evict_device_next_node(FULL, &HashMap::from([(FULL, 0)]));
    assert_eq!(leaf, None);
    assert!(step.tracker.is_empty());
    assert!(step.device_frees.is_empty() && step.host_frees.is_empty());
    tc.evict_device_end(FULL);
    assert_eq!(tc.evictable_size_(FULL), 0);

    let mut tc = swa_match_core(/* window = */ 4);
    tc.evict_device_start(SWA, /* request_cnt = */ 10);
    let (leaf, step) = tc.evict_device_next_node(SWA, &HashMap::from([(FULL, 0), (SWA, 0)]));
    assert_eq!(leaf, None);
    assert!(step.tracker.is_empty());
    assert!(step.device_frees.is_empty() && step.host_frees.is_empty());
    tc.evict_device_end(SWA);
    assert_eq!(tc.evictable_size_(SWA), 0);

    let mut tc = UnifiedTreeCore::<Vec<i64>>::new(
        CacheInitParams {
            mamba_cache_chunk_size: Some(256),
            ..CacheInitParams::default()
        },
        vec![FULL, MAMBA],
    );
    tc.evict_device_start(MAMBA, /* request_cnt = */ 10);
    let (leaf, step) = tc.evict_device_next_node(MAMBA, &HashMap::from([(FULL, 0), (MAMBA, 0)]));
    assert_eq!(leaf, None);
    assert!(step.tracker.is_empty());
    assert!(step.device_frees.is_empty() && step.host_frees.is_empty());
    tc.evict_device_end(MAMBA);
    assert_eq!(tc.evictable_size_(MAMBA), 0);
}

#[test]
fn empty_match_result_anchors_all_boundaries_at_the_root() {
    let tc = core();
    let root = tc.arena.root();
    let result = tc.empty_match_result();
    assert_eq!(result.last_device_node_id, tc.arena.node(root).id);
    assert_eq!(result.last_host_node_id, tc.arena.node(root).id);
    assert_eq!(result.best_match_node_id, tc.arena.node(root).id);
    assert_eq!(result.host_hit_length, 0);
    assert_eq!(result.device_prefix_len, 0);
    assert_eq!(matched_device_indices(&tc, &result).kind(), Kind::Int64);
}

#[test]
fn touch_node_stamps_a_fresh_access_tick() {
    let mut tc = core();
    let root = tc.arena.root();
    let a = tc
        .arena
        .alloc_child(
            root,
            /* key = */ vec![1],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    let created_at = tc.arena.node(a).last_access_counter;
    tc.touch_node_(a);
    let first_touch = tc.arena.node(a).last_access_counter;
    assert!(first_touch > created_at);
    tc.touch_node_(a);
    assert!(tc.arena.node(a).last_access_counter > first_touch);
}

#[test]
#[should_panic(expected = "not implemented")]
fn touch_node_refreshes_aux_component_lrus() {
    let mut tc = core();
    tc.register_component_(Arc::new(SwaComponentForTest));
    let root = tc.arena.root();
    let a = tc
        .arena
        .alloc_child(
            root,
            /* key = */ vec![1],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    tc.touch_node_(a);
}

#[test]
fn touch_node_on_a_root_only_stamps_the_tick() {
    // Even with an aux component present, a root touch skips the refresh loop.
    let mut tc = core();
    tc.register_component_(Arc::new(SwaComponentForTest));
    let root = tc.arena.root();
    let before = tc.arena.node(root).last_access_counter;
    tc.touch_node_(root);
    assert!(tc.arena.node(root).last_access_counter > before);
}

#[test]
fn inc_hit_count_bumps_and_stays_quiet_without_hicache() {
    let mut tc = core();
    let root = tc.arena.root();
    let a = tc
        .arena
        .alloc_child(
            root,
            /* key = */ vec![1],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    tc.arena
        .set_device_value(a, FULL, Tensor::from_slice(&[0i64]));
    assert!(!tc.inc_hit_count_and_check_(a));
    assert_eq!(tc.arena.node(a).hit_count, 1);
    // The tree defaults keep the host tier off and the threshold at 256.
    assert!(!tc.enable_hicache);
    assert_eq!(tc.write_through_threshold, 256);
}

#[test]
fn inc_hit_count_skips_evicted_nodes() {
    let mut tc = core();
    let root = tc.arena.root();
    let evicted = tc
        .arena
        .alloc_child(
            root,
            /* key = */ vec![1],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    assert!(!tc.inc_hit_count_and_check_(evicted));
    assert_eq!(tc.arena.node(evicted).hit_count, 0);
}

#[test]
fn inc_hit_count_is_a_noop_in_write_back_mode() {
    let params = CacheInitParams {
        is_write_back: true,
        ..Default::default()
    };
    let mut tc: UnifiedTreeCore<Vec<i64>> = UnifiedTreeCore::new(params, vec![FULL]);
    let root = tc.arena.root();
    let a = tc
        .arena
        .alloc_child(
            root,
            /* key = */ vec![1],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    tc.arena
        .set_device_value(a, FULL, Tensor::from_slice(&[0i64]));
    assert!(!tc.inc_hit_count_and_check_(a));
    assert_eq!(tc.arena.node(a).hit_count, 0);
}

#[test]
fn inc_hit_count_fires_the_write_through_check() {
    let mut tc = core();
    tc.set_hicache_enabled();
    tc.write_through_threshold = 2;
    let root = tc.arena.root();
    let a = tc
        .arena
        .alloc_child(
            root,
            /* key = */ vec![1],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    tc.arena
        .set_device_value(a, FULL, Tensor::from_slice(&[0i64]));
    assert!(!tc.inc_hit_count_and_check_(a));
    assert!(tc.inc_hit_count_and_check_(a));
    // A backuped node never re-fires.
    tc.arena
        .set_host_value(a, FULL, Tensor::from_slice(&[0i64]));
    assert!(!tc.inc_hit_count_and_check_(a));
    assert_eq!(tc.arena.node(a).hit_count, 3);
}

#[test]
#[should_panic(expected = "Swa component is not enabled")]
fn dispatch_panics_for_a_disabled_component() {
    let mut tc = core();
    tc.evict_device_start(SWA, /* request_cnt = */ 1);
}

#[test]
fn registry_and_map_share_the_drivers() {
    let tc = core();
    let component = &tc.components[0];
    assert_eq!(component.component_type(), FULL);
    assert!(Arc::ptr_eq(
        component,
        tc.components_by_type[FULL.idx()].as_ref().unwrap()
    ));
}

#[test]
#[should_panic(expected = "at least one component type is required")]
fn new_rejects_an_empty_component_list() {
    UnifiedTreeCore::<Vec<i64>>::new(CacheInitParams::default(), vec![]);
}

#[test]
#[should_panic(expected = "duplicate component type Full")]
fn new_rejects_duplicate_component_types() {
    UnifiedTreeCore::<Vec<i64>>::new(CacheInitParams::default(), vec![FULL, FULL]);
}

#[test]
#[should_panic(expected = "the base (Full) component is required")]
fn new_requires_the_full_component() {
    UnifiedTreeCore::<Vec<i64>>::new(CacheInitParams::default(), vec![SWA]);
}

#[test]
fn new_resolves_the_eviction_policy() {
    let mut tc = UnifiedTreeCore::new(
        CacheInitParams {
            eviction_policy: "FIFO".to_string(),
            ..Default::default()
        },
        vec![FULL],
    );
    let root = tc.arena.root();
    let a = tc
        .arena
        .alloc_child(
            root,
            /* key = */ vec![1],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    tc.arena.node_mut(a).creation_counter = 7;
    assert_eq!(
        tc.eviction_strategy.get_priority(tc.arena.node(a)),
        crate::unified_lru_list::PriorityKey(7, 0)
    );
}

#[test]
fn new_builds_independent_lru_lists() {
    let mut tc = core();
    let root = tc.arena.root();
    let n1 = tc
        .arena
        .alloc_child(
            root,
            /* key = */ vec![1],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    tc.device_lru_list_mut(FULL).insert_mru(n1);
    // Every component/tier list exists as an independent container.
    assert!(tc.device_lru_list(FULL).in_list(Some(n1)));
    assert!(!tc.host_lru_list(FULL).in_list(Some(n1)));
    assert!(!tc.device_lru_list(SWA).in_list(Some(n1)));
}

#[test]
fn update_adds_an_unlocked_device_valued_leaf() {
    let mut tc = core();
    let root = tc.arena.root();
    let n1 = tc
        .arena
        .alloc_child(
            root,
            /* key = */ vec![1],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    tc.arena
        .set_device_value(n1, FULL, Tensor::from_slice(&[10i64]));
    tc.update_evictable_leaf_sets_(n1);
    assert!(tc.evictable_device_leaves.contains(n1));
    assert!(!tc.evictable_host_leaves.contains(n1));
}

#[test]
fn update_discards_a_node_that_stops_being_a_device_leaf() {
    let mut tc = core();
    let root = tc.arena.root();
    let n1 = tc
        .arena
        .alloc_child(
            root,
            /* key = */ vec![1],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    tc.arena
        .set_device_value(n1, FULL, Tensor::from_slice(&[10i64]));
    tc.update_evictable_leaf_sets_(n1);
    assert!(tc.evictable_device_leaves.contains(n1));
    let _ = tc.arena.take_device_value(n1, FULL);
    tc.update_evictable_leaf_sets_(n1);
    assert!(!tc.evictable_device_leaves.contains(n1));
}

#[test]
fn device_leaf_excludes_the_root() {
    let mut tc = core();
    let root = tc.arena.root();
    // Root keys are empty, so a key-aligned device value is the empty tensor.
    let empty: [i64; 0] = [];
    tc.arena
        .set_device_value(root, FULL, Tensor::from_slice(&empty));
    tc.update_evictable_leaf_sets_(root);
    assert!(!tc.evictable_device_leaves.contains(root));
    assert!(!tc.evictable_host_leaves.contains(root));
}

#[test]
fn device_leaf_excludes_locked_node_until_unlocked() {
    let mut tc = core();
    let root = tc.arena.root();
    let n1 = tc
        .arena
        .alloc_child(
            root,
            /* key = */ vec![1],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    tc.arena
        .set_device_value(n1, FULL, Tensor::from_slice(&[10i64]));
    tc.arena
        .node_mut(n1)
        .set_lock_ref_(ValueSlotIdx::device(FULL), 1);
    tc.update_evictable_leaf_sets_(n1);
    assert!(!tc.evictable_device_leaves.contains(n1));
    tc.arena
        .node_mut(n1)
        .set_lock_ref_(ValueSlotIdx::device(FULL), 0);
    tc.update_evictable_leaf_sets_(n1);
    assert!(tc.evictable_device_leaves.contains(n1));
}

#[test]
fn device_leaf_excludes_node_locked_by_another_component() {
    let mut tc = core();
    let root = tc.arena.root();
    let n1 = tc
        .arena
        .alloc_child(
            root,
            /* key = */ vec![1],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    tc.arena
        .set_device_value(n1, FULL, Tensor::from_slice(&[10i64]));
    // The lock check spans every component, not just Full.
    tc.arena.node_mut(n1).values[SWA.idx()].lock_ref = 1;
    tc.update_evictable_leaf_sets_(n1);
    assert!(!tc.evictable_device_leaves.contains(n1));
}

#[test]
fn device_leaf_excludes_parent_with_a_device_valued_child() {
    let mut tc = core();
    let root = tc.arena.root();
    let parent = tc
        .arena
        .alloc_child(
            root,
            /* key = */ vec![1, 2],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    let child = tc
        .arena
        .alloc_child(
            parent,
            /* key = */ vec![3],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    tc.arena
        .set_device_value(parent, FULL, Tensor::from_slice(&[10i64, 11]));
    tc.arena
        .set_device_value(child, FULL, Tensor::from_slice(&[30i64]));
    tc.update_evictable_leaf_sets_(parent);
    tc.update_evictable_leaf_sets_(child);
    assert!(!tc.evictable_device_leaves.contains(parent));
    assert!(tc.evictable_device_leaves.contains(child));
    // Once the child's device value is evicted, the parent becomes the D-leaf.
    let _ = tc.arena.take_device_value(child, FULL);
    tc.update_evictable_leaf_sets_(parent);
    tc.update_evictable_leaf_sets_(child);
    assert!(tc.evictable_device_leaves.contains(parent));
    assert!(!tc.evictable_device_leaves.contains(child));
}

#[test]
fn update_discards_a_node_that_stops_being_a_host_leaf() {
    let mut tc = core();
    let root = tc.arena.root();
    let n1 = tc
        .arena
        .alloc_child(
            root,
            /* key = */ vec![1],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    tc.arena
        .set_host_value(n1, FULL, Tensor::from_slice(&[10i64]));
    tc.update_evictable_leaf_sets_(n1);
    assert!(tc.evictable_host_leaves.contains(n1));
    // Loading the device value back means the node is no longer evicted.
    tc.arena
        .set_device_value(n1, FULL, Tensor::from_slice(&[20i64]));
    tc.update_evictable_leaf_sets_(n1);
    assert!(!tc.evictable_host_leaves.contains(n1));
}

#[test]
fn host_leaf_excludes_the_root() {
    let mut tc = core();
    let root = tc.arena.root();
    // Root keys are empty, so a key-aligned host value is the empty tensor.
    let empty: [i64; 0] = [];
    tc.arena
        .set_host_value(root, FULL, Tensor::from_slice(&empty));
    tc.update_evictable_leaf_sets_(root);
    assert!(!tc.evictable_host_leaves.contains(root));
}

#[test]
fn host_leaf_true_for_evicted_backuped_childless_node() {
    let mut tc = core();
    let root = tc.arena.root();
    let n1 = tc
        .arena
        .alloc_child(
            root,
            /* key = */ vec![1],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    tc.arena
        .set_host_value(n1, FULL, Tensor::from_slice(&[10i64]));
    tc.update_evictable_leaf_sets_(n1);
    assert!(tc.evictable_host_leaves.contains(n1));
    assert!(!tc.evictable_device_leaves.contains(n1));
}

#[test]
fn device_valued_node_is_not_a_host_leaf() {
    let mut tc = core();
    let root = tc.arena.root();
    let n1 = tc
        .arena
        .alloc_child(
            root,
            /* key = */ vec![1],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    tc.arena
        .set_device_value(n1, FULL, Tensor::from_slice(&[10i64]));
    tc.arena
        .set_host_value(n1, FULL, Tensor::from_slice(&[20i64]));
    tc.update_evictable_leaf_sets_(n1);
    assert!(tc.evictable_device_leaves.contains(n1));
    assert!(!tc.evictable_host_leaves.contains(n1));
}

#[test]
fn host_leaf_excludes_node_with_children() {
    let mut tc = core();
    let root = tc.arena.root();
    let parent = tc
        .arena
        .alloc_child(
            root,
            /* key = */ vec![1],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    let _child = tc
        .arena
        .alloc_child(
            parent,
            /* key = */ vec![2],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    tc.arena
        .set_host_value(parent, FULL, Tensor::from_slice(&[10i64]));
    tc.update_evictable_leaf_sets_(parent);
    assert!(!tc.evictable_host_leaves.contains(parent));
}

#[test]
fn host_leaf_excludes_host_locked_node_until_unlocked() {
    let mut tc = core();
    let root = tc.arena.root();
    let n1 = tc
        .arena
        .alloc_child(
            root,
            /* key = */ vec![1],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    tc.arena
        .set_host_value(n1, FULL, Tensor::from_slice(&[10i64]));
    tc.arena
        .node_mut(n1)
        .set_lock_ref_(ValueSlotIdx::host(FULL), 1);
    tc.update_evictable_leaf_sets_(n1);
    assert!(!tc.evictable_host_leaves.contains(n1));
    tc.arena
        .node_mut(n1)
        .set_lock_ref_(ValueSlotIdx::host(FULL), 0);
    tc.update_evictable_leaf_sets_(n1);
    assert!(tc.evictable_host_leaves.contains(n1));
}

#[test]
fn host_leaf_excludes_node_host_locked_by_another_component() {
    let mut tc = core();
    let root = tc.arena.root();
    let n1 = tc
        .arena
        .alloc_child(
            root,
            /* key = */ vec![1],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    tc.arena
        .set_host_value(n1, FULL, Tensor::from_slice(&[10i64]));
    // The host-lock check spans every component, not just Full.
    tc.arena
        .node_mut(n1)
        .state_mut_(ValueSlotIdx::host(SWA))
        .lock_ref = 1;
    tc.update_evictable_leaf_sets_(n1);
    assert!(!tc.evictable_host_leaves.contains(n1));
}

#[test]
fn tombstone_without_backup_is_in_neither_set() {
    let mut tc = core();
    let root = tc.arena.root();
    let n1 = tc
        .arena
        .alloc_child(
            root,
            /* key = */ vec![1],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    tc.update_evictable_leaf_sets_(n1);
    assert!(!tc.evictable_device_leaves.contains(n1));
    assert!(!tc.evictable_host_leaves.contains(n1));
}

#[test]
#[should_panic(expected = "out of bounds")]
fn update_panics_on_missing_node() {
    let mut tc = core();
    tc.update_evictable_leaf_sets_(NodeIdx_(999));
}

#[test]
fn evict_host_leaf_frees_host_values_and_credits_the_tracker() {
    let mut tc = core();
    let root = tc.arena.root();
    let n1 = tc
        .arena
        .alloc_child(
            root,
            /* key = */ vec![1, 2],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    tc.arena
        .set_host_value(n1, FULL, Tensor::from_slice(&[10i64, 11]));
    tc.evictable_host_leaves.add(n1);
    let mut tr = HashMap::from([(FULL, 0)]);
    let (mut df, mut hf) = (HashMap::new(), HashMap::new());
    tc.evict_host_leaf_(n1, &mut tr, &mut df, &mut hf, &mut Vec::new());
    assert_eq!(tr[&FULL], 2);
    assert_eq!(hf[&FULL].len(), 1);
    assert!(df.is_empty());
    assert!(tc.evictable_host_leaves.is_empty());
    assert_eq!(tc.arena.len(), 1);
    tc.sanity_check(&[], &[]);
}

#[test]
#[should_panic(expected = "is not an H-leaf")]
fn evict_host_leaf_panics_on_a_device_valued_node() {
    let mut tc = core();
    let root = tc.arena.root();
    let n1 = tc
        .arena
        .alloc_child(
            root,
            /* key = */ vec![1],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    tc.arena
        .set_device_value(n1, FULL, Tensor::from_slice(&[10i64]));
    let mut tr = HashMap::new();
    let (mut df, mut hf) = (HashMap::new(), HashMap::new());
    tc.evict_host_leaf_(n1, &mut tr, &mut df, &mut hf, &mut Vec::new());
}

#[test]
fn evict_host_leaf_cascades_tombstone_ancestors() {
    let mut tc = core();
    let root = tc.arena.root();
    let t = tc
        .arena
        .alloc_child(
            root,
            /* key = */ vec![1],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    let h = tc
        .arena
        .alloc_child(
            t,
            /* key = */ vec![2],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    tc.arena
        .set_host_value(h, FULL, Tensor::from_slice(&[20i64]));
    tc.evictable_host_leaves.add(h);
    let mut tr = HashMap::from([(FULL, 0)]);
    let (mut df, mut hf) = (HashMap::new(), HashMap::new());
    tc.evict_host_leaf_(h, &mut tr, &mut df, &mut hf, &mut Vec::new());
    // The valueless ancestor t is deleted by the tombstone walk.
    assert_eq!(tc.arena.len(), 1);
    assert_eq!(tr[&FULL], 1);
    tc.sanity_check(&[], &[]);
}

#[test]
fn drive_host_eviction_is_a_noop_for_an_absent_component() {
    let mut tc = core();
    let root = tc.arena.root();
    let n1 = tc
        .arena
        .alloc_child(
            root,
            /* key = */ vec![1],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    tc.arena
        .set_host_value(n1, FULL, Tensor::from_slice(&[10i64]));
    tc.evictable_host_leaves.add(n1);
    let mut tr = HashMap::from([(SWA, 0)]);
    let (mut df, mut hf) = (HashMap::new(), HashMap::new());
    accumulate_step(
        tc.drive_host_eviction(SWA, /* num_tokens = */ 100),
        &mut tr,
        &mut df,
        &mut hf,
    );
    assert_eq!(tr[&SWA], 0);
    assert!(hf.is_empty());
    assert!(tc.evictable_host_leaves.contains(n1));
}

#[test]
fn drive_host_eviction_keeps_zero_delta_tracker_entries() {
    let mut tc = core();
    let result = tc.drive_host_eviction(FULL, /* num_tokens = */ 10);
    assert_eq!(result.tracker, HashMap::from([(FULL, 0)]));
    assert!(result.device_frees.is_empty());
    assert!(result.host_frees.is_empty());
}

#[test]
fn drive_host_eviction_dispatches_reclaim_only_under_write_back() {
    let mut tc = UnifiedTreeCore::new(
        CacheInitParams {
            is_write_back: true,
            ..CacheInitParams::default()
        },
        vec![FULL],
    );
    let recorder = Arc::new(RecordingComponentForTest::default());
    tc.register_component_(recorder.clone());

    let result = tc.drive_host_eviction(SWA, /* num_tokens = */ 10);

    assert_eq!(
        *recorder.host_eviction_calls.lock().unwrap(),
        vec![("reclaim", 0), ("drive", 2)]
    );
    assert_eq!(result.tracker, HashMap::from([(SWA, 5)]));

    recorder.host_eviction_calls.lock().unwrap().clear();
    tc.is_write_back = false;
    let result = tc.drive_host_eviction(SWA, /* num_tokens = */ 10);

    assert_eq!(
        *recorder.host_eviction_calls.lock().unwrap(),
        vec![("drive", 0)]
    );
    assert_eq!(result.tracker, HashMap::from([(SWA, 3)]));
}

#[test]
fn drive_host_eviction_default_reclaim_hook_is_a_noop() {
    let mut tc = UnifiedTreeCore::new(
        CacheInitParams {
            is_write_back: true,
            ..CacheInitParams::default()
        },
        vec![FULL],
    );
    tc.register_component_(Arc::new(SwaComponentForTest));

    let result = tc.drive_host_eviction(SWA, /* num_tokens = */ 10);

    assert_eq!(result.tracker, HashMap::from([(SWA, 0)]));
    assert!(result.device_frees.is_empty());
    assert!(result.host_frees.is_empty());
}

#[test]
fn evict_layer_contains_matches_intflag_membership() {
    assert!(EvictLayer::Device.contains(EvictLayer::Device));
    assert!(!EvictLayer::Device.contains(EvictLayer::Host));
    assert!(EvictLayer::Host.contains(EvictLayer::Host));
    assert!(!EvictLayer::Host.contains(EvictLayer::Device));
    assert!(EvictLayer::All.contains(EvictLayer::Device));
    assert!(EvictLayer::All.contains(EvictLayer::Host));
    assert!(EvictLayer::All.contains(EvictLayer::All));
    assert!(!EvictLayer::Device.contains(EvictLayer::All));
    assert!(!EvictLayer::Host.contains(EvictLayer::All));
}

#[test]
fn reset_restores_a_fresh_tree() {
    let mut tc = core();
    tc.insert(&insert_params(&vec![1, 2, 3], &[10, 11, 12]));
    tc.insert(&InsertParams {
        rotation_base: None,
        namespace: KeyNamespaceRef::new(Some("chat"), None),
        ..insert_params(&vec![7, 8], &[20, 21])
    });
    let matched = tc.match_prefix(&match_params(&vec![1, 2, 3]));
    tc.inc_lock_ref(matched.best_match_node_id, ComponentSet::EMPTY)
        .expect("live match node");
    assert_eq!(tc.protected_size(), 3);
    // Seed aux LRU, host LRU, and host-leaf state so the reset must clear each.
    let root = tc.arena.root();
    let d = tc
        .arena
        .alloc_child(
            root,
            /* key = */ vec![9],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    let h = tc
        .arena
        .alloc_child(
            root,
            /* key = */ vec![12],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    tc.device_lru_list_mut(SWA).insert_mru(d);
    tc.host_lru_list_mut(SWA).insert_mru(h);
    tc.evictable_host_leaves.add(h);
    tc.reset();
    assert_eq!(tc.arena.len(), 1);
    assert_eq!(tc.evictable_size(), 0);
    assert_eq!(tc.protected_size(), 0);
    assert_eq!(tc.total_size(), (0, 0));
    assert!(tc.evictable_device_leaves.is_empty());
    assert!(tc.evictable_host_leaves.is_empty());
    assert_eq!(tc.device_lru_list(FULL).len(), 0);
    assert_eq!(tc.device_lru_list(SWA).len(), 0);
    assert_eq!(tc.host_lru_list(SWA).len(), 0);
    let matched = tc.match_prefix(&match_params(&vec![1, 2, 3]));
    assert_eq!(matched.device_prefix_len, 0);
    // The tree accepts fresh inserts after the reset.
    tc.insert(&insert_params(&vec![4, 5], &[30, 31]));
    assert_eq!(tc.evictable_size(), 2);
}

#[test]
fn size_accessors_mirror_the_full_component_state() {
    let mut tc = core();
    tc.insert(&insert_params(&vec![1, 2, 3], &[10, 11, 12]));
    assert_eq!(tc.evictable_size(), 3);
    assert_eq!(tc.full_evictable_size(), 3);
    assert_eq!(tc.protected_size(), 0);
    assert_eq!(tc.component_evictable_size(FULL), 3);
    let matched = tc.match_prefix(&match_params(&vec![1, 2, 3]));
    tc.inc_lock_ref(matched.best_match_node_id, ComponentSet::EMPTY)
        .expect("live match node");
    assert_eq!(tc.protected_size(), 3);
    assert_eq!(tc.full_protected_size(), 3);
    assert_eq!(tc.evictable_size(), 0);
}

#[test]
fn swa_size_accessors_mirror_the_swa_component_state() {
    let mut tc = core();
    // The accessors read the tree's window slot, so the tree needs one.
    tc.register_component_(Arc::new(SwaComponentForTest));
    tc.component_state_mut(SWA).evictable_size = 2;
    tc.component_state_mut(SWA).protected_size = 1;
    assert_eq!(tc.swa_evictable_size(), 2);
    assert_eq!(tc.swa_protected_size(), 1);
    // The Full accessors read their own slot, untouched by the SWA seed.
    assert_eq!(tc.full_evictable_size(), 0);
    assert_eq!(tc.full_protected_size(), 0);
}

#[test]
fn total_size_spans_namespaces_and_aux_values() {
    let mut tc = core();
    tc.insert(&insert_params(&vec![1, 2, 3], &[10, 11, 12]));
    tc.insert(&InsertParams {
        rotation_base: None,
        namespace: KeyNamespaceRef::new(Some("chat"), None),
        ..insert_params(&vec![7, 8], &[20, 21])
    });
    assert_eq!(tc.total_size(), (5, 0));
    // An SWA-valued node adds to the aux total only.
    tc.register_component_(Arc::new(SwaComponentForTest));
    let root = tc.arena.root();
    let a = tc
        .arena
        .alloc_child(
            root,
            /* key = */ vec![9, 10, 11],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    tc.arena.node_mut(a).values[SWA.idx()].value = Some(Tensor::from_slice(&[0i64, 1, 2]));
    assert_eq!(tc.total_size(), (5, 3));
}

// Zip a canary walk into sorted (slot, position, prev_slot) rows; emission order is not a contract.
fn sorted_canary_rows(walk: KvCanaryWalkResult) -> Vec<(i64, i64, i64)> {
    let mut rows: Vec<(i64, i64, i64)> = walk
        .slot_indices
        .into_iter()
        .zip(walk.positions)
        .zip(walk.prev_slot_indices)
        .map(|((slot, position), prev)| (slot, position, prev))
        .collect();
    rows.sort_unstable();
    rows
}

#[test]
fn walk_for_kv_canary_on_an_empty_tree_emits_nothing() {
    let tc = core();
    assert_eq!(
        sorted_canary_rows(tc.walk_for_kv_canary(false, false)),
        Vec::<(i64, i64, i64)>::new()
    );
}

#[test]
fn walk_for_kv_canary_chains_slots_across_namespaces() {
    let mut tc = core();
    tc.insert(&insert_params(&vec![1, 2, 3], &[10, 11, 12]));
    tc.insert(&InsertParams {
        rotation_base: None,
        namespace: KeyNamespaceRef::new(Some("chat"), None),
        ..insert_params(&vec![7, 8], &[20, 21])
    });
    assert_eq!(
        sorted_canary_rows(tc.walk_for_kv_canary(false, false)),
        vec![
            (10, 0, -1),
            (11, 1, 10),
            (12, 2, 11),
            (20, 0, -1),
            (21, 1, 20)
        ]
    );
}

#[test]
fn walk_for_kv_canary_unlocked_only_skips_locked_nodes_but_keeps_the_chain() {
    let mut tc = core();
    let (a, _b) = matched_chain(&mut tc);
    tc.inc_lock_ref(tc.arena.node(a).id, ComponentSet::EMPTY)
        .expect("live test node");
    assert_eq!(
        sorted_canary_rows(tc.walk_for_kv_canary(true, false)),
        vec![(12, 2, 11)]
    );
    assert_eq!(
        sorted_canary_rows(tc.walk_for_kv_canary(false, false)),
        vec![(10, 0, -1), (11, 1, 10), (12, 2, 11)]
    );
}

#[test]
fn walk_for_kv_canary_spans_device_evicted_nodes_without_emitting_them() {
    let mut tc = core();
    let (a, _b) = matched_chain(&mut tc);
    let _ = tc.arena.take_device_value(a, FULL);
    assert_eq!(
        sorted_canary_rows(tc.walk_for_kv_canary(false, false)),
        vec![(12, 2, -1)]
    );
}

#[test]
fn walk_for_kv_canary_swa_resident_only_skips_swa_tombstoned_nodes() {
    let mut tc = core();
    let (a, _b) = matched_chain(&mut tc);
    tc.register_component_(Arc::new(SwaComponentForTest));
    tc.arena
        .set_device_value(a, SWA, Tensor::from_slice(&[0i64, 1]));
    assert_eq!(
        sorted_canary_rows(tc.walk_for_kv_canary(false, true)),
        vec![(10, 0, -1), (11, 1, 10)]
    );
}

#[test]
fn walk_for_kv_canary_swa_filter_is_inert_without_the_swa_component() {
    let mut tc = core();
    let (_a, _b) = matched_chain(&mut tc);
    assert_eq!(
        sorted_canary_rows(tc.walk_for_kv_canary(false, true)),
        vec![(10, 0, -1), (11, 1, 10), (12, 2, 11)]
    );
}

#[test]
fn walk_for_kv_canary_unlocked_only_gates_on_the_swa_lock_under_the_swa_filter() {
    let mut tc = core();
    let (a, _b) = matched_chain(&mut tc);
    tc.register_component_(Arc::new(SwaComponentForTest));
    tc.arena
        .set_device_value(a, SWA, Tensor::from_slice(&[0i64, 1]));
    // A node can hold Full KV for a running request while its SWA slots are unused.
    tc.arena.node_mut(a).values[FULL.idx()].lock_ref = 1;
    assert_eq!(
        sorted_canary_rows(tc.walk_for_kv_canary(true, true)),
        vec![(10, 0, -1), (11, 1, 10)]
    );
    // A held SWA lock excludes the node even with Full unlocked.
    tc.arena.node_mut(a).values[FULL.idx()].lock_ref = 0;
    tc.arena.node_mut(a).values[SWA.idx()].lock_ref = 1;
    assert_eq!(
        sorted_canary_rows(tc.walk_for_kv_canary(true, true)),
        Vec::<(i64, i64, i64)>::new()
    );
}

#[test]
fn get_component_device_value_reads_the_full_value() {
    let mut tc = core();
    tc.insert(&insert_params(&vec![1, 2, 3], &[10, 11, 12]));
    let leaf = tc
        .match_prefix(&match_params(&vec![1, 2, 3]))
        .best_match_node_id;
    assert!(
        tc.get_component_device_value(leaf, FULL)
            .expect("live test node")
            .expect("device value")
            .equal(&Tensor::from_slice(&[10i64, 11, 12]))
    );
    let _ = tc
        .arena
        .take_device_value(tc.arena.resolve(leaf).expect("live test node"), FULL);
    assert!(
        tc.get_component_device_value(leaf, FULL)
            .expect("live test node")
            .is_none()
    );
}

#[test]
#[should_panic(expected = "Swa component is not enabled")]
fn get_component_device_value_panics_on_an_unregistered_component() {
    let tc = core();
    let root = tc.arena.root();
    let _ = tc.get_component_device_value(tc.arena.node(root).id, SWA);
}

#[test]
fn get_component_device_value_reads_the_registered_components_slot() {
    let mut tc = core();
    tc.register_component_(Arc::new(SwaComponentForTest));
    let (a, _b) = matched_chain(&mut tc);
    assert!(
        tc.get_component_device_value(tc.arena.node(a).id, SWA)
            .expect("live test node")
            .is_none()
    );
    tc.arena
        .set_device_value(a, SWA, Tensor::from_slice(&[5i64, 6]));
    assert_eq!(
        Vec::<i64>::try_from(
            tc.get_component_device_value(tc.arena.node(a).id, SWA)
                .expect("live test node")
                .expect("device value")
        )
        .unwrap(),
        vec![5, 6]
    );
}

#[test]
fn component_evictable_size_is_zero_for_an_absent_component() {
    assert_eq!(core().component_evictable_size(SWA), 0);
}

#[test]
fn component_evictable_size_reads_the_registered_components_state() {
    let mut tc = core();
    tc.register_component_(Arc::new(SwaComponentForTest));
    tc.component_state_mut(SWA).evictable_size = 7;
    assert_eq!(tc.component_evictable_size(SWA), 7);
}

#[test]
fn component_protected_size_is_zero_for_an_absent_component() {
    assert_eq!(core().component_protected_size(SWA), 0);
}

#[test]
fn component_protected_size_reads_the_registered_components_state() {
    let mut tc = core();
    tc.register_component_(Arc::new(SwaComponentForTest));
    tc.component_state_mut(SWA).protected_size = 7;
    assert_eq!(tc.component_protected_size(SWA), 7);
}

#[test]
fn is_full_device_evicted_flips_when_the_value_tombstones() {
    let mut tc = core();
    tc.insert(&insert_params(&vec![1, 2, 3], &[10, 11, 12]));
    let leaf = tc
        .match_prefix(&match_params(&vec![1, 2, 3]))
        .best_match_node_id;
    assert!(!tc.is_full_device_evicted(leaf).expect("live test node"));
    let _ = tc
        .arena
        .take_device_value(tc.arena.resolve(leaf).expect("live test node"), FULL);
    assert!(tc.is_full_device_evicted(leaf).expect("live test node"));
}

#[test]
fn set_component_device_value_stores_and_restamps_the_lru() {
    let mut tc = core();
    tc.register_component_(Arc::new(SwaComponentForTest));
    let root = tc.arena.root();
    let a = tc
        .arena
        .alloc_child(
            root,
            /* key = */ vec![1, 2],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    assert!(!tc.arena.has_device_value(a, SWA));
    tc.set_component_device_value(tc.arena.node(a).id, SWA, Tensor::from_slice(&[5i64, 6]))
        .expect("live test node");
    assert!(
        tc.arena
            .device_value(a, SWA)
            .equal(&Tensor::from_slice(&[5i64, 6]))
    );
    assert_eq!(tc.evictable_size_(SWA), 2);
    assert!(tc.device_lru_list(SWA).in_list(Some(a)));
    assert_eq!(tc.device_lru_list(SWA).len(), 1);
    assert!(!tc.host_lru_list(SWA).in_list(Some(a)));
}

#[test]
fn set_component_device_value_migrates_the_node_off_the_host_lru() {
    let mut tc = core();
    tc.register_component_(Arc::new(SwaComponentForTest));
    let root = tc.arena.root();
    let a = tc
        .arena
        .alloc_child(
            root,
            /* key = */ vec![1],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    tc.host_lru_list_mut(SWA).insert_mru(a);
    tc.set_component_device_value(tc.arena.node(a).id, SWA, Tensor::from_slice(&[5i64]))
        .expect("live test node");
    assert!(!tc.host_lru_list(SWA).in_list(Some(a)));
    assert_eq!(tc.host_lru_list(SWA).len(), 0);
    assert_eq!(tc.device_lru_list(SWA).len(), 1);
}

#[test]
#[should_panic(expected = "auxiliary components only")]
fn set_component_device_value_rejects_the_base_component() {
    let mut tc = core();
    let root = tc.arena.root();
    let _ = tc.set_component_device_value(
        tc.arena.node(root).id,
        BASE_COMPONENT_TYPE,
        Tensor::from_slice(&[1i64]),
    );
}

#[test]
fn collect_full_device_indices_concatenates_in_root_order() {
    let mut tc = core();
    tc.insert(&insert_params(&vec![1, 2, 3], &[10, 11, 12]));
    tc.insert(&insert_params(&vec![1, 2, 3, 4, 5], &[20, 21, 22, 13, 14]));
    let leaf = tc
        .match_prefix(&match_params(&vec![1, 2, 3, 4, 5]))
        .best_match_node_id;
    let parent = tc
        .arena
        .node(tc.arena.resolve(leaf).expect("live test node"))
        .parent();
    let root = tc.arena.root();
    assert!(
        tc.collect_full_device_indices(leaf, tc.arena.node(root).id)
            .expect("live test nodes")
            .equal(&Tensor::from_slice(&[10i64, 11, 12, 13, 14]))
    );
    assert!(
        tc.collect_full_device_indices(leaf, tc.arena.node(parent).id)
            .expect("live test nodes")
            .equal(&Tensor::from_slice(&[13i64, 14]))
    );
    assert_eq!(
        tc.collect_full_device_indices(tc.arena.node(root).id, tc.arena.node(root).id)
            .expect("live test nodes")
            .numel(),
        0
    );
}

#[test]
#[should_panic(expected = "value: Full/device slot has no value")]
fn collect_full_device_indices_panics_on_an_evicted_path() {
    let mut tc = core();
    tc.insert(&insert_params(&vec![1, 2, 3], &[10, 11, 12]));
    tc.insert(&insert_params(&vec![1, 2, 3, 4, 5], &[20, 21, 22, 13, 14]));
    let leaf = tc
        .match_prefix(&match_params(&vec![1, 2, 3, 4, 5]))
        .best_match_node_id;
    let parent = tc
        .arena
        .node(tc.arena.resolve(leaf).expect("live test node"))
        .parent();
    let _ = tc.arena.take_device_value(parent, FULL);
    let root = tc.arena.root();
    let _ = tc.collect_full_device_indices(leaf, tc.arena.node(root).id);
}

#[test]
fn all_values_flatten_spans_namespaces() {
    let mut tc = core();
    assert_eq!(tc.all_values_flatten().numel(), 0);
    tc.insert(&insert_params(&vec![1, 2, 3], &[10, 11, 12]));
    tc.insert(&insert_params(&vec![1, 2, 3, 4, 5], &[20, 21, 22, 13, 14]));
    tc.insert(&InsertParams {
        rotation_base: None,
        namespace: KeyNamespaceRef::new(Some("chat"), None),
        ..insert_params(&vec![7, 8], &[20, 21])
    });
    let (sorted, _) = tc.all_values_flatten().sort(0, /* descending = */ false);
    assert!(sorted.equal(&Tensor::from_slice(&[10i64, 11, 12, 13, 14, 20, 21])));
}

#[test]
fn collect_all_nodes_visits_every_root_subtree() {
    let mut tc = core();
    tc.insert(&insert_params(&vec![1, 2, 3], &[10, 11, 12]));
    tc.insert(&InsertParams {
        rotation_base: None,
        namespace: KeyNamespaceRef::new(Some("chat"), None),
        ..insert_params(&vec![7, 8], &[20, 21])
    });
    let mut nodes = tc.collect_all_nodes_();
    nodes.sort();
    assert_eq!(nodes.len(), tc.arena.len());
    assert_eq!(nodes, vec![NodeIdx_(0), NodeIdx_(1), NodeIdx_(2)]);
}

#[test]
fn pretty_format_renders_every_namespace_and_component() {
    let mut tc = core();
    tc.insert(&insert_params(&vec![1, 2, 3], &[10, 11, 12]));
    tc.insert(&insert_params(&vec![1, 2, 3, 4, 5], &[20, 21, 22, 13, 14]));
    tc.insert(&InsertParams {
        rotation_base: None,
        namespace: KeyNamespaceRef::new(Some("chat"), None),
        ..insert_params(&vec![7], &[30])
    });
    let leaf = tc
        .match_prefix(&match_params(&vec![1, 2, 3, 4, 5]))
        .best_match_node_id;
    let _ = tc
        .arena
        .take_device_value(tc.arena.resolve(leaf).expect("live test node"), FULL);
    tc.register_component_(Arc::new(SwaComponentForTest));
    tc.arena.node_mut(NodeIdx_(1)).values[SWA.idx()].value = Some(Tensor::from_slice(&[0i64]));
    // Sibling render order follows HashMap iteration, so pin the line set.
    let mut lines: Vec<String> = tc.pretty_format_().lines().map(str::to_string).collect();
    lines.sort();
    let mut expected: Vec<String> = [
        " [0] 0 full_lock=1 Full=no Swa=no",
        "   [3] 1 full_lock=0 Full=yes Swa=no",
        "   [1] 3 full_lock=0 Full=yes Swa=yes",
        "     [2] 2 full_lock=0 Full=no Swa=no",
    ]
    .map(str::to_string)
    .to_vec();
    expected.sort();
    assert_eq!(lines, expected);
}

// A healthy multi-namespace tree with a split for the sanity pins.
fn sane_tree() -> UnifiedTreeCore<Vec<i64>> {
    let mut tc = core();
    tc.insert(&insert_params(&vec![1, 2, 3], &[10, 11, 12]));
    tc.insert(&insert_params(&vec![1, 2, 3, 4, 5], &[20, 21, 22, 13, 14]));
    tc.insert(&insert_params(&vec![1, 2, 9], &[30, 31, 39]));
    tc.insert(&InsertParams {
        rotation_base: None,
        namespace: KeyNamespaceRef::new(Some("chat"), None),
        ..insert_params(&vec![7, 8], &[40, 41])
    });
    tc
}

#[test]
fn sanity_check_passes_on_a_healthy_tree() {
    let mut tc = sane_tree();
    tc.sanity_check(&[], &[]);
    let leaf = tc
        .match_prefix(&match_params(&vec![1, 2, 9]))
        .best_match_node_id;
    tc.inc_lock_ref(leaf, ComponentSet::EMPTY)
        .expect("live test node");
    tc.sanity_check(&[(1, leaf)], &[(2, leaf)]);
    tc.dec_lock_ref(
        tc.arena
            .node(tc.arena.resolve(leaf).expect("live test node"))
            .id,
        /* params = */
        &DecLockRefParams {
            node_id: Some(
                tc.arena
                    .node(tc.arena.resolve(leaf).expect("live test node"))
                    .id,
            ),
            skipped_lock_components: ComponentSet::EMPTY,
            ..Default::default()
        },
        /* skip_swa = */ false,
    )
    .expect("live test node");
    tc.sanity_check(&[], &[]);
}

#[test]
fn sanity_check_passes_after_the_eviction_walk() {
    let mut tc = sane_tree();
    let mut tracker = HashMap::from([(FULL, 0)]);
    let (mut df, mut hf) = (HashMap::new(), HashMap::new());
    tc.evict_device_start(FULL, /* request_cnt = */ 100);
    loop {
        let (leaf, step) = tc.evict_device_next_node(FULL, &tracker);
        accumulate_step(step, &mut tracker, &mut df, &mut hf);
        let Some(leaf) = leaf else { break };
        let (_, step) = tc
            .evict_device_leaf(leaf, /* is_write_back = */ false)
            .expect("live test node");
        accumulate_step(step, &mut tracker, &mut df, &mut hf);
    }
    tc.evict_device_end(FULL);
    tc.sanity_check(&[], &[]);
    // The emptied "chat" namespace leaves nothing behind; only the root survives.
    assert_eq!(tc.arena.len(), 1);
    assert!(!tc.arena.namespace_exists(Some("chat")));
}

#[test]
#[should_panic(expected = "D-leaf missing")]
fn sanity_check_detects_a_missing_device_leaf() {
    let mut tc = sane_tree();
    let leaf = tc
        .match_prefix(&match_params(&vec![1, 2, 9]))
        .best_match_node_id;
    tc.evictable_device_leaves
        .discard(tc.arena.resolve(leaf).expect("live test node"));
    tc.sanity_check(&[], &[]);
}

#[test]
#[should_panic(expected = "D-leaf extra")]
fn sanity_check_detects_an_extra_device_leaf() {
    let mut tc = sane_tree();
    let leaf = tc
        .match_prefix(&match_params(&vec![1, 2, 9]))
        .best_match_node_id;
    let parent = tc
        .arena
        .node(tc.arena.resolve(leaf).expect("live test node"))
        .parent();
    tc.evictable_device_leaves.add(parent);
    tc.sanity_check(&[], &[]);
}

#[test]
#[should_panic(expected = "[Size]")]
fn sanity_check_detects_size_drift() {
    let mut tc = sane_tree();
    tc.component_state_mut(FULL).evictable_size = 999;
    tc.sanity_check(&[], &[]);
}

#[test]
#[should_panic(expected = "dead: no Full device and no Full host")]
fn sanity_check_detects_a_dead_node() {
    let mut tc = sane_tree();
    let leaf = tc
        .match_prefix(&match_params(&vec![1, 2, 9]))
        .best_match_node_id;
    let _ = tc
        .arena
        .take_device_value(tc.arena.resolve(leaf).expect("live test node"), FULL);
    tc.sanity_check(&[], &[]);
}

#[test]
fn try_sanity_check_returns_a_dead_node_error() {
    let mut tc = sane_tree();
    let leaf = tc
        .match_prefix(&match_params(&vec![1, 2, 9]))
        .best_match_node_id;
    let leaf_idx = tc.arena.resolve(leaf).expect("live test node");
    let _ = tc.arena.take_device_value(leaf_idx, FULL);

    let error = tc.try_sanity_check(&[], &[]).unwrap_err();
    assert!(error.starts_with("Sanity check FAILED"));
    assert!(error.contains(&format!(
        "node {leaf_idx} dead: no Full device and no Full host"
    )));
}

#[test]
#[should_panic(expected = "device present but parent")]
fn sanity_check_detects_an_evicted_parent_prefix() {
    let mut tc = sane_tree();
    let leaf = tc
        .match_prefix(&match_params(&vec![1, 2, 9]))
        .best_match_node_id;
    let parent = tc
        .arena
        .node(tc.arena.resolve(leaf).expect("live test node"))
        .parent();
    let _ = tc.arena.take_device_value(parent, FULL);
    tc.sanity_check(&[], &[]);
}

#[test]
fn sanity_check_accepts_a_locked_tombstone() {
    // Segment locks count evicted nodes, so a device-locked tombstone is a
    // legal state the checker must not flag.
    let mut tc = sane_tree();
    // write_back spares the tombstone's ancestors the backup-chain rule.
    tc.is_write_back = true;
    let leaf = tc
        .match_prefix(&match_params(&vec![1, 2, 9]))
        .best_match_node_id;
    let leaf_idx = tc.arena.resolve(leaf).expect("live test node");
    // Tombstone the leaf consistently first (host copy, ledger, leaf sets),
    // then lock through it: the bottom segment counts the tombstone.
    tc.arena
        .set_host_value(leaf_idx, FULL, Tensor::from_slice(&[9i64]));
    let taken = tc.arena.take_device_value(leaf_idx, FULL);
    tc.dec_evictable_size(FULL, taken.size()[0] as usize);
    tc.update_evictable_leaf_sets_(leaf_idx);
    let parent_idx = tc.arena.node(leaf_idx).parent();
    tc.update_evictable_leaf_sets_(parent_idx);
    tc.inc_lock_ref(leaf, ComponentSet::EMPTY)
        .expect("live test node");
    assert_eq!(tc.arena.device_lock_ref(leaf_idx, FULL), 1);
    tc.sanity_check(&[], &[]);
}

#[test]
#[should_panic(expected = "Full device LRU not empty")]
fn sanity_check_detects_full_lru_pollution() {
    let mut tc = sane_tree();
    tc.device_lru_list_mut(FULL).insert_mru(NodeIdx_(0));
    tc.sanity_check(&[], &[]);
}

#[test]
#[should_panic(expected = "device LRU mismatch at node")]
fn sanity_check_detects_an_aux_lru_mismatch() {
    let mut tc = sane_tree();
    let leaf = tc
        .match_prefix(&match_params(&vec![1, 2, 9]))
        .best_match_node_id;
    tc.register_component_(Arc::new(SwaComponentForTest));
    tc.arena
        .node_mut(tc.arena.resolve(leaf).expect("live test node"))
        .values[SWA.idx()]
    .value = Some(Tensor::from_slice(&[0i64, 0, 0]));
    tc.sanity_check(&[], &[]);
}

#[test]
#[should_panic(expected = "write_through node 7 not in tree")]
fn sanity_check_detects_an_untracked_ongoing_node() {
    let tc = sane_tree();
    tc.sanity_check(&[(7, 999)], &[]);
}

#[test]
#[should_panic(expected = "load_back node 8 lock_ref=0")]
fn sanity_check_detects_an_unlocked_ongoing_node() {
    let mut tc = sane_tree();
    let leaf = tc
        .match_prefix(&match_params(&vec![1, 2, 9]))
        .best_match_node_id;
    tc.sanity_check(&[], &[(8, leaf)]);
}

#[test]
#[should_panic(expected = "[Root] root 0 holds a Full device value")]
fn sanity_check_detects_a_valued_root() {
    let mut tc = sane_tree();
    tc.arena.node_mut(NodeIdx_(0)).values[FULL.idx()].value = Some(Tensor::from_slice(&[0i64]));
    tc.sanity_check(&[], &[]);
}

#[test]
#[should_panic(expected = "[Root] root 0 Full lock_ref=0")]
fn sanity_check_detects_an_unlocked_root() {
    let mut tc = sane_tree();
    tc.arena.node_mut(NodeIdx_(0)).values[FULL.idx()].lock_ref = 0;
    tc.sanity_check(&[], &[]);
}

#[test]
#[should_panic(expected = "[Root] root 0 has a parent pointer")]
fn sanity_check_detects_a_parented_root() {
    let mut tc = sane_tree();
    tc.arena.node_mut(NodeIdx_(0)).parent = Some(NodeIdx_(1));
    tc.sanity_check(&[], &[]);
}

// A tree with the Swa stub registered and the root's Swa lock backfilled.
fn swa_locked_roots_tree() -> UnifiedTreeCore<Vec<i64>> {
    let mut tc = sane_tree();
    tc.register_component_(Arc::new(SwaComponentForTest));
    tc.arena.node_mut(tc.arena.root()).values[SWA.idx()].lock_ref = 1;
    tc
}

#[test]
#[should_panic(expected = "[Root] root 0 holds a Swa device value")]
fn sanity_check_detects_an_aux_device_valued_root() {
    let mut tc = swa_locked_roots_tree();
    tc.arena.node_mut(NodeIdx_(0)).values[SWA.idx()].value = Some(Tensor::from_slice(&[0i64]));
    tc.sanity_check(&[], &[]);
}

#[test]
#[should_panic(expected = "[Root] root 0 holds a Swa host value")]
fn sanity_check_detects_an_aux_host_valued_root() {
    let mut tc = swa_locked_roots_tree();
    tc.arena
        .node_mut(NodeIdx_(0))
        .state_mut_(ValueSlotIdx::host(SWA))
        .value = Some(Tensor::from_slice(&[0i64]));
    tc.sanity_check(&[], &[]);
}

#[test]
#[should_panic(expected = "[Root] root 0 Swa lock_ref=0")]
fn sanity_check_detects_an_unlocked_aux_root() {
    let mut tc = swa_locked_roots_tree();
    tc.arena.node_mut(NodeIdx_(0)).values[SWA.idx()].lock_ref = 0;
    tc.sanity_check(&[], &[]);
}

#[test]
#[should_panic(expected = "[Tree] child")]
fn sanity_check_detects_a_broken_parent_pointer() {
    let mut tc = sane_tree();
    let leaf = tc
        .match_prefix(&match_params(&vec![1, 2, 9]))
        .best_match_node_id;
    let leaf_idx = tc.arena.resolve(leaf).expect("live test node");
    tc.arena.node_mut(leaf_idx).parent = Some(NodeIdx_(0));
    tc.sanity_check(&[], &[]);
}

#[test]
#[should_panic(expected = "device present but Full.value=None")]
fn sanity_check_detects_aux_device_without_full() {
    let mut tc = sane_tree();
    let leaf = tc
        .match_prefix(&match_params(&vec![1, 2, 9]))
        .best_match_node_id;
    tc.register_component_(Arc::new(SwaComponentForTest));
    tc.arena
        .node_mut(tc.arena.resolve(leaf).expect("live test node"))
        .values[SWA.idx()]
    .value = Some(Tensor::from_slice(&[0i64]));
    let _ = tc
        .arena
        .take_device_value(tc.arena.resolve(leaf).expect("live test node"), FULL);
    tc.sanity_check(&[], &[]);
}

#[test]
#[should_panic(expected = "host present but Full.host_value=None")]
fn sanity_check_detects_aux_host_without_full_host() {
    let mut tc = sane_tree();
    let leaf = tc
        .match_prefix(&match_params(&vec![1, 2, 9]))
        .best_match_node_id;
    tc.register_component_(Arc::new(SwaComponentForTest));
    tc.arena
        .node_mut(tc.arena.resolve(leaf).expect("live test node"))
        .state_mut_(ValueSlotIdx::host(SWA))
        .value = Some(Tensor::from_slice(&[0i64]));
    tc.sanity_check(&[], &[]);
}

#[test]
#[should_panic(expected = "backed up but parent")]
fn sanity_check_detects_an_unbacked_parent_prefix() {
    let mut tc = sane_tree();
    let leaf = tc
        .match_prefix(&match_params(&vec![1, 2, 9]))
        .best_match_node_id;
    tc.arena
        .node_mut(tc.arena.resolve(leaf).expect("live test node"))
        .state_mut_(ValueSlotIdx::host(FULL))
        .value = Some(Tensor::from_slice(&[30i64]));
    tc.sanity_check(&[], &[]);
}

#[test]
fn sanity_check_accepts_a_write_back_child_backed_up_before_its_parent() {
    // Write-back backs up leaf-first, so an unbacked parent is legal.
    let params = CacheInitParams {
        is_write_back: true,
        ..Default::default()
    };
    let mut tc: UnifiedTreeCore<Vec<i64>> = UnifiedTreeCore::new(params, vec![FULL]);
    tc.insert(&insert_params(&vec![1, 2, 3], &[10, 11, 12]));
    tc.insert(&insert_params(&vec![1, 2, 3, 4, 5], &[20, 21, 22, 13, 14]));
    let leaf = tc
        .match_prefix(&match_params(&vec![1, 2, 3, 4, 5]))
        .best_match_node_id;
    tc.arena
        .node_mut(tc.arena.resolve(leaf).expect("live test node"))
        .state_mut_(ValueSlotIdx::host(FULL))
        .value = Some(Tensor::from_slice(&[13i64, 14]));
    // Register the host value set directly by the test.
    tc.update_full_coexisting_host_tracking_(tc.arena.resolve(leaf).expect("live test node"));
    tc.sanity_check(&[], &[]);
}

#[test]
#[should_panic(expected = "full_lock=0 < Swa_lock=5")]
fn sanity_check_detects_an_aux_lock_above_full() {
    let mut tc = sane_tree();
    let leaf = tc
        .match_prefix(&match_params(&vec![1, 2, 9]))
        .best_match_node_id;
    tc.register_component_(Arc::new(SwaComponentForTest));
    tc.arena
        .node_mut(tc.arena.resolve(leaf).expect("live test node"))
        .values[SWA.idx()]
    .lock_ref = 5;
    tc.sanity_check(&[], &[]);
}

#[test]
#[should_panic(expected = "H-leaf missing")]
fn sanity_check_detects_a_missing_host_leaf() {
    let mut tc = sane_tree();
    let leaf = tc
        .match_prefix(&match_params(&vec![1, 2, 9]))
        .best_match_node_id;
    let parent = tc
        .arena
        .node(tc.arena.resolve(leaf).expect("live test node"))
        .parent();
    let _ = tc
        .arena
        .take_device_value(tc.arena.resolve(leaf).expect("live test node"), FULL);
    tc.arena
        .node_mut(tc.arena.resolve(leaf).expect("live test node"))
        .state_mut_(ValueSlotIdx::host(FULL))
        .value = Some(Tensor::from_slice(&[30i64]));
    tc.arena
        .node_mut(parent)
        .state_mut_(ValueSlotIdx::host(FULL))
        .value = Some(Tensor::from_slice(&[10i64, 11]));
    tc.sanity_check(&[], &[]);
}

#[test]
#[should_panic(expected = "H-leaf extra")]
fn sanity_check_detects_an_extra_host_leaf() {
    let mut tc = sane_tree();
    let leaf = tc
        .match_prefix(&match_params(&vec![1, 2, 9]))
        .best_match_node_id;
    tc.evictable_host_leaves
        .add(tc.arena.resolve(leaf).expect("live test node"));
    tc.sanity_check(&[], &[]);
}

#[test]
#[should_panic(expected = "in both sets")]
fn sanity_check_detects_a_leaf_in_both_sets() {
    let mut tc = sane_tree();
    let leaf = tc
        .match_prefix(&match_params(&vec![1, 2, 9]))
        .best_match_node_id;
    tc.evictable_host_leaves
        .add(tc.arena.resolve(leaf).expect("live test node"));
    tc.sanity_check(&[], &[]);
}

#[test]
#[should_panic(expected = "stale nodes in device_leaves")]
fn sanity_check_detects_a_stale_device_leaf() {
    let mut tc = sane_tree();
    tc.evictable_device_leaves.add(NodeIdx_(999));
    tc.sanity_check(&[], &[]);
}

#[test]
#[should_panic(expected = "stale nodes in host_leaves")]
fn sanity_check_detects_a_stale_host_leaf() {
    let mut tc = sane_tree();
    tc.evictable_host_leaves.add(NodeIdx_(999));
    tc.sanity_check(&[], &[]);
}

#[test]
#[should_panic(expected = "Full host LRU not empty")]
fn sanity_check_detects_full_host_lru_pollution() {
    let mut tc = sane_tree();
    tc.host_lru_list_mut(FULL).insert_mru(NodeIdx_(0));
    tc.sanity_check(&[], &[]);
}

#[test]
#[should_panic(expected = "host LRU mismatch at node")]
fn sanity_check_detects_an_aux_host_lru_mismatch() {
    let mut tc = sane_tree();
    let leaf = tc
        .match_prefix(&match_params(&vec![1, 2, 9]))
        .best_match_node_id;
    tc.register_component_(Arc::new(SwaComponentForTest));
    let leaf_idx2 = tc.arena.resolve(leaf).expect("live test node");
    tc.host_lru_list_mut(SWA).insert_mru(leaf_idx2);
    tc.sanity_check(&[], &[]);
}

#[test]
#[should_panic(expected = "in both device and host LRU")]
fn sanity_check_detects_an_aux_node_in_both_lrus() {
    let mut tc = sane_tree();
    let leaf = tc
        .match_prefix(&match_params(&vec![1, 2, 9]))
        .best_match_node_id;
    tc.register_component_(Arc::new(SwaComponentForTest));
    tc.arena
        .node_mut(tc.arena.resolve(leaf).expect("live test node"))
        .values[SWA.idx()]
    .value = Some(Tensor::from_slice(&[0i64, 0, 0]));
    let leaf_idx = tc.arena.resolve(leaf).expect("live test node");
    tc.device_lru_list_mut(SWA).insert_mru(leaf_idx);
    tc.host_lru_list_mut(SWA).insert_mru(leaf_idx);
    tc.sanity_check(&[], &[]);
}

#[test]
#[should_panic(expected = "device LRU: tree=0 != lru=1")]
fn sanity_check_detects_device_lru_length_drift() {
    let mut tc = sane_tree();
    tc.register_component_(Arc::new(SwaComponentForTest));
    tc.device_lru_list_mut(SWA).insert_mru(NodeIdx_(999));
    tc.sanity_check(&[], &[]);
}

#[test]
#[should_panic(expected = "host LRU: tree=0 != lru=1")]
fn sanity_check_detects_host_lru_length_drift() {
    let mut tc = sane_tree();
    tc.register_component_(Arc::new(SwaComponentForTest));
    tc.host_lru_list_mut(SWA).insert_mru(NodeIdx_(999));
    tc.sanity_check(&[], &[]);
}

#[test]
#[should_panic(expected = "[device][Swa] list=0 != len=1")]
fn sanity_check_wires_the_device_list_integrity_walk() {
    let mut tc = sane_tree();
    tc.register_component_(Arc::new(SwaComponentForTest));
    tc.device_lru_list_mut(SWA).bump_len_for_test();
    tc.sanity_check(&[], &[]);
}

#[test]
#[should_panic(expected = "[host][Swa] list=0 != len=1")]
fn sanity_check_wires_the_host_list_integrity_walk() {
    let mut tc = sane_tree();
    tc.register_component_(Arc::new(SwaComponentForTest));
    tc.host_lru_list_mut(SWA).bump_len_for_test();
    tc.sanity_check(&[], &[]);
}

#[test]
#[should_panic(expected = "[device][Full] list=0 != len=1")]
fn sanity_check_wires_the_full_device_list_integrity_walk() {
    let mut tc = sane_tree();
    tc.device_lru_list_mut(FULL).bump_len_for_test();
    tc.sanity_check(&[], &[]);
}

#[test]
#[should_panic(expected = "protected=999")]
fn sanity_check_detects_protected_size_drift() {
    let mut tc = sane_tree();
    tc.component_state_mut(FULL).protected_size = 999;
    tc.sanity_check(&[], &[]);
}

#[test]
#[should_panic(expected = "write_through node 9 lock_ref=0")]
fn sanity_check_detects_an_unlocked_write_through() {
    let mut tc = sane_tree();
    let leaf = tc
        .match_prefix(&match_params(&vec![1, 2, 9]))
        .best_match_node_id;
    tc.sanity_check(&[(9, leaf)], &[]);
}

#[test]
#[should_panic(expected = "load_back node 10 not in tree")]
fn sanity_check_detects_an_untracked_load_back() {
    let tc = sane_tree();
    tc.sanity_check(&[], &[(10, 999)]);
}

#[test]
fn match_prefix_on_an_unknown_namespace_allocates_nothing() {
    let mut tc = core();
    tc.insert(&insert_params(&vec![1, 2, 3], &[10, 11, 12]));
    let arena_len = tc.arena.len();
    let result = tc.match_prefix(&MatchPrefixParams {
        key: &vec![1, 2, 3],
        namespace: KeyNamespaceRef::new(Some("ghost"), None),
    });
    assert_eq!(result.device_prefix_len, 0);
    assert_eq!(tc.arena.len(), arena_len);
    // The empty result anchors at the default root (the namespace has no root).
    let default_root = tc.arena.root();
    assert_eq!(result.best_match_node_id, tc.arena.node(default_root).id);
}

#[test]
fn refresh_dispatches_fire_per_walk_phase_in_a_namespace() {
    let mut tc = core();
    let recorder = Arc::new(RecordingComponentForTest::default());
    tc.register_component_(recorder.clone());
    tc.insert(&InsertParams {
        rotation_base: None,
        namespace: KeyNamespaceRef::new(Some("chat"), None),
        ..insert_params(&vec![7, 8], &[40, 41])
    });
    // The deeper insert walks down through the existing [7,8] node.
    tc.insert(&InsertParams {
        rotation_base: None,
        namespace: KeyNamespaceRef::new(Some("chat"), None),
        ..insert_params(&vec![7, 8, 9], &[40, 41, 42])
    });
    let leaf = tc
        .match_prefix(&MatchPrefixParams {
            key: &vec![7, 8],
            namespace: KeyNamespaceRef::new(Some("chat"), None),
        })
        .best_match_node_id;
    let refreshes = recorder.refreshes.lock().unwrap();
    assert!(!refreshes.is_empty());
    assert!(refreshes.iter().any(|&(phase, node)| {
        phase == LRURefreshPhase::Walkdown
            && node == tc.arena.resolve(leaf).expect("live test node")
    }));
    assert!(refreshes.iter().any(|&(phase, node)| {
        phase == LRURefreshPhase::InsertEnd
            && node == tc.arena.resolve(leaf).expect("live test node")
    }));
    assert!(refreshes.iter().any(|&(phase, node)| {
        phase == LRURefreshPhase::MatchEnd
            && node == tc.arena.resolve(leaf).expect("live test node")
    }));
}

#[test]
#[should_panic(expected = "orphaned live nodes")]
fn sanity_check_detects_an_orphaned_node() {
    let mut tc = sane_tree();
    let root = tc.arena.root();
    // A parented node missing from its parent's child map is unreachable.
    tc.new_node_(
        /* key = */ vec![99],
        root,
        /* priority = */ 0,
        /* hit_count = */ 0,
        /* creation_counter = */ None,
        /* extra_key = */ None,
    );
    tc.sanity_check(&[], &[]);
}

#[test]
#[should_panic(expected = "not mapped under its own child key")]
fn sanity_check_detects_a_reverse_map_mismatch() {
    let mut tc = sane_tree();
    let leaf = tc
        .match_prefix(&match_params(&vec![1, 2, 9]))
        .best_match_node_id;
    let leaf_idx3 = tc.arena.resolve(leaf).expect("live test node");
    let parent = tc.arena.node(leaf_idx3).parent();
    let key = tc.arena.node(leaf_idx3).key.child_key(1);
    let parent_node = tc.arena.node_mut(parent);
    parent_node.children.remove(&(KeyNamespace::default(), key));
    parent_node
        .children
        .insert((KeyNamespace::default(), vec![99]), leaf_idx3);
    tc.sanity_check(&[], &[]);
}

#[test]
#[should_panic(expected = "Full value length")]
fn sanity_check_detects_a_value_length_mismatch() {
    let mut tc = sane_tree();
    let leaf = tc
        .match_prefix(&match_params(&vec![1, 2, 9]))
        .best_match_node_id;
    tc.arena
        .node_mut(tc.arena.resolve(leaf).expect("live test node"))
        .values[FULL.idx()]
    .value = Some(Tensor::from_slice(&[7i64, 8, 9, 10]));
    tc.sanity_check(&[], &[]);
}

#[test]
#[should_panic(expected = "Full host value length")]
fn sanity_check_detects_a_host_value_length_mismatch() {
    let mut tc = sane_tree();
    let leaf = tc
        .match_prefix(&match_params(&vec![1, 2, 9]))
        .best_match_node_id;
    let parent = tc
        .arena
        .node(tc.arena.resolve(leaf).expect("live test node"))
        .parent();
    tc.arena
        .node_mut(parent)
        .state_mut_(ValueSlotIdx::host(FULL))
        .value = Some(Tensor::from_slice(&[10i64, 11]));
    tc.arena
        .node_mut(tc.arena.resolve(leaf).expect("live test node"))
        .state_mut_(ValueSlotIdx::host(FULL))
        .value = Some(Tensor::from_slice(&[7i64, 8, 9, 10]));
    tc.sanity_check(&[], &[]);
}

#[test]
#[should_panic(expected = "has an empty key")]
fn sanity_check_detects_an_empty_key() {
    let mut tc = sane_tree();
    let leaf = tc
        .match_prefix(&match_params(&vec![1, 2, 9]))
        .best_match_node_id;
    tc.arena
        .node_mut(tc.arena.resolve(leaf).expect("live test node"))
        .key = vec![];
    tc.sanity_check(&[], &[]);
}

#[test]
#[should_panic(expected = "key is not page-aligned")]
fn sanity_check_detects_an_unaligned_key() {
    let mut tc = page2_core();
    tc.insert(&insert_params(&vec![1, 2, 3, 4], &[10, 11, 12, 13]));
    let leaf = tc
        .match_prefix(&match_params(&vec![1, 2, 3, 4]))
        .best_match_node_id;
    tc.arena
        .node_mut(tc.arena.resolve(leaf).expect("live test node"))
        .key = vec![1];
    tc.sanity_check(&[], &[]);
}

// Corrupt the [1,2,9] leaf's child map to point back at its own parent.
fn cyclic_child_map_tree() -> UnifiedTreeCore<Vec<i64>> {
    let mut tc = sane_tree();
    let leaf = tc
        .match_prefix(&match_params(&vec![1, 2, 9]))
        .best_match_node_id;
    let parent = tc
        .arena
        .node(tc.arena.resolve(leaf).expect("live test node"))
        .parent();
    tc.arena
        .node_mut(tc.arena.resolve(leaf).expect("live test node"))
        .children
        .insert((KeyNamespace::default(), vec![50]), parent);
    tc
}

#[test]
fn collect_all_nodes_terminates_on_a_cyclic_child_map() {
    let tc = cyclic_child_map_tree();
    let nodes = tc.collect_all_nodes_();
    assert_eq!(nodes.len(), tc.arena.len());
}

#[test]
#[should_panic(expected = "[Tree] child")]
fn sanity_check_reports_a_cyclic_child_map_without_hanging() {
    let tc = cyclic_child_map_tree();
    tc.sanity_check(&[], &[]);
}

// A backed-up leaf whose unlocked Swa value is host-only (no device value).
fn host_only_aux_leaf(tc: &mut UnifiedTreeCore<Vec<i64>>) -> NodeIdx_ {
    let leaf = tc
        .match_prefix(&match_params(&vec![1, 2, 9]))
        .best_match_node_id;
    let parent = tc
        .arena
        .node(tc.arena.resolve(leaf).expect("live test node"))
        .parent();
    tc.register_component_(Arc::new(SwaComponentForTest));
    // The arena was built Full-only; give the root the stub's lock too.
    tc.arena.node_mut(tc.arena.root()).values[SWA.idx()].lock_ref = 1;
    tc.arena
        .node_mut(parent)
        .state_mut_(ValueSlotIdx::host(FULL))
        .value = Some(Tensor::from_slice(&[10i64, 11]));
    let leaf_node = tc
        .arena
        .node_mut(tc.arena.resolve(leaf).expect("live test node"));
    leaf_node.state_mut_(ValueSlotIdx::host(FULL)).value = Some(Tensor::from_slice(&[30i64]));
    leaf_node.state_mut_(ValueSlotIdx::host(SWA)).value = Some(Tensor::from_slice(&[30i64]));
    // Register the host values set directly by the test.
    tc.update_full_coexisting_host_tracking_(parent);
    tc.update_full_coexisting_host_tracking_(tc.arena.resolve(leaf).expect("live test node"));
    tc.arena.resolve(leaf).expect("live test node")
}

#[test]
fn sanity_check_accepts_an_unlocked_host_only_value_in_the_lru() {
    let mut tc = sane_tree();
    let leaf = host_only_aux_leaf(&mut tc);
    tc.host_lru_list_mut(SWA).insert_mru(leaf);
    tc.sanity_check(&[], &[]);
}

#[test]
#[should_panic(expected = "host LRU mismatch")]
fn sanity_check_detects_a_host_only_value_missing_from_the_lru() {
    let mut tc = sane_tree();
    host_only_aux_leaf(&mut tc);
    tc.sanity_check(&[], &[]);
}

// A host lock delists its node: missing from the LRU is the in-flight state.
#[test]
fn sanity_check_accepts_a_host_locked_value_missing_from_the_lru() {
    let mut tc = sane_tree();
    let leaf = host_only_aux_leaf(&mut tc);
    tc.arena
        .node_mut(leaf)
        .set_lock_ref_(ValueSlotIdx::host(SWA), 1);
    tc.sanity_check(&[], &[]);
}

#[test]
#[should_panic(expected = "EvictLayer::All is not a single layer")]
fn for_each_component_lru_rejects_the_all_layer() {
    let mut tc = core();
    let root = tc.arena.root();
    let a = tc
        .arena
        .alloc_child(
            root,
            /* key = */ vec![1],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    tc.register_component_(Arc::new(SwaComponentForTest));
    tc.for_each_component_lru_(
        a,
        &mut |_, _| {},
        EvictLayer::All,
        /* skip_existing = */ false,
    );
}

#[test]
fn insert_unevicts_a_tombstoned_deep_node() {
    let mut tc = core();
    tc.insert(&insert_params(&vec![1, 2, 3], &[10, 11, 12]));
    tc.insert(&insert_params(&vec![1, 2, 3, 4, 5], &[20, 21, 22, 13, 14]));
    let leaf = tc
        .match_prefix(&match_params(&vec![1, 2, 3, 4, 5]))
        .best_match_node_id;
    let _ = tc
        .arena
        .take_device_value(tc.arena.resolve(leaf).expect("live test node"), FULL);
    tc.component_state_mut(FULL).evictable_size = 3;
    tc.evictable_device_leaves
        .discard(tc.arena.resolve(leaf).expect("live test node"));
    let result = tc.insert(&insert_params(&vec![1, 2, 3, 4, 5], &[30, 31, 32, 33, 34]));
    assert_eq!(result.prefix_len, 5);
    // The revived leaf takes its own span of the fresh KV, not the key head.
    assert!(
        tc.arena
            .device_value(tc.arena.resolve(leaf).expect("live test node"), FULL)
            .equal(&Tensor::from_slice(&[33i64, 34]))
    );
    let [action] = result.cache_actions.as_slice() else {
        panic!(
            "expected one FreeDeviceKV action, got {:?}",
            action_kinds(&result.cache_actions)
        );
    };
    let FreeDeviceKV { indices: freed } = expect_action::<FreeDeviceKV>(action.as_ref());
    assert!(freed[0].equal(&Tensor::from_slice(&[30i64, 31, 32])));
}

#[test]
fn insert_ragged_key_onto_an_existing_prefix_page_size_two() {
    let mut tc = page2_core();
    tc.insert(&insert_params(&vec![1, 2], &[10, 11]));
    let result = tc.insert(&insert_params(&vec![1, 2, 3], &[20, 21, 22]));
    assert_eq!(result.prefix_len, 2);
    // The ragged tail never enters: no new leaf, the aligned span is duplicate.
    assert_eq!(tc.arena.len(), 2);
    let [action] = result.cache_actions.as_slice() else {
        panic!(
            "expected one FreeDeviceKV action, got {:?}",
            action_kinds(&result.cache_actions)
        );
    };
    let FreeDeviceKV { indices: freed } = expect_action::<FreeDeviceKV>(action.as_ref());
    assert!(freed[0].equal(&Tensor::from_slice(&[20i64, 21])));
}

#[test]
fn insert_ragged_key_traverses_a_node_before_the_tail_page_size_two() {
    let mut tc = page2_core();
    tc.insert(&insert_params(&vec![1, 2], &[10, 11]));
    tc.insert(&insert_params(&vec![1, 2, 3, 4], &[20, 21, 12, 13]));
    let result = tc.insert(&insert_params(&vec![1, 2, 3, 4, 5], &[30, 31, 32, 33, 34]));
    assert_eq!(result.prefix_len, 4);
    assert_eq!(tc.arena.len(), 3);
    let [action0, action1] = result.cache_actions.as_slice() else {
        panic!(
            "expected one FreeDeviceKV per walked node, got {:?}",
            action_kinds(&result.cache_actions)
        );
    };
    let FreeDeviceKV {
        indices: freed_head,
    } = expect_action::<FreeDeviceKV>(action0.as_ref());
    let FreeDeviceKV {
        indices: freed_tail,
    } = expect_action::<FreeDeviceKV>(action1.as_ref());
    assert!(freed_head[0].equal(&Tensor::from_slice(&[30i64, 31])));
    assert!(freed_tail[0].equal(&Tensor::from_slice(&[32i64, 33])));
}

#[test]
fn match_ragged_query_stops_at_the_aligned_window_page_size_two() {
    let mut tc = page2_core();
    tc.insert(&insert_params(&vec![1, 2, 3, 4], &[10, 11, 12, 13]));
    // The node key runs past the query's aligned window; the ragged atom matches too.
    let result = tc.match_prefix(&match_params(&vec![1, 2, 3]));
    assert!(matched_device_indices(&tc, &result).equal(&Tensor::from_slice(&[10i64, 11])));
}

#[test]
fn begin_insert_empty_key_completes_in_one_step() {
    let mut tc = core();
    let step = tc.begin_insert(&insert_params(&vec![], &[]));
    assert!(step.actions.is_empty());
    let result = step.result.expect("an empty insert completes immediately");
    assert_eq!(result.prefix_len, 0);
    assert!(result.mamba_exist);
    assert!(!tc.has_ongoing_insert());
}

fn check_insert_query_snapshot<K: ChildKeyType>(with_media: bool) {
    for raw_len in 0usize..=7 {
        let mut tc = UnifiedTreeCore::<K>::new(
            CacheInitParams {
                page_size: 2,
                ..Default::default()
            },
            vec![FULL],
        );
        let aligned_len = raw_len.saturating_sub(usize::from(K::IS_BIGRAM)) / 2 * 2;
        let walk = {
            let tokens: Vec<i64> = (0..raw_len as i64).collect();
            let boundaries = if with_media && raw_len > 2 {
                vec![(2, [7; 32])]
            } else {
                vec![]
            };
            let query = K::query_key(&tokens, &boundaries);
            tc.start_insert_walk_(&InsertParams {
                rotation_base: None,
                key: &query,
                namespace: Default::default(),
                session_id: None,
                value: Tensor::arange(raw_len as i64, (Kind::Int64, Device::Cpu)),
                prev_prefix_len: 0,
                swa_evicted_seqlen: 0,
                swa_branching_seqlen: None,
                mamba_value: None,
                mamba_host_value: None,
                allow_missing_mamba: false,
                inserted_len: 0,
                priority: 0,
                track_adopted_ranges: true,
            })
        };
        // the input query and its raw tokens/digests are gone before the walk resumes
        if let InsertWalkStart::Walk(walk) = walk {
            assert_eq!(walk.key.atom_len(), aligned_len);
            tc.ongoing_insert_walk_state = Some(walk);
            let step = tc.resume_insert();
            let result = step
                .result
                .expect("first insert completes without a barrier");
            assert_eq!(
                result.adopted_ranges.unwrap()[&FULL],
                vec![(0, aligned_len)]
            );
            assert!(step.actions.is_empty());
        } else {
            assert_eq!(aligned_len, 0);
        }
        let tokens: Vec<i64> = (0..raw_len as i64).collect();
        for different_media in [false, true] {
            let boundaries = if with_media && raw_len > 2 {
                let mut digest = [7; 32];
                if different_media {
                    digest[31] = 8;
                }
                vec![(2, digest)]
            } else {
                vec![]
            };
            let query = K::query_key(&tokens, &boundaries);
            let result = tc.match_prefix(&MatchPrefixParams {
                key: &query,
                namespace: Default::default(),
            });
            let expected = if with_media && different_media && raw_len > 2 {
                aligned_len.min((2 - usize::from(K::IS_BIGRAM)) / 2 * 2)
            } else {
                aligned_len
            };
            assert_eq!(result.device_prefix_len, expected);
        }
        assert_eq!(tc.evictable_size_(FULL), aligned_len);
        tc.sanity_check(&[], &[]);
    }
}

#[test]
fn insert_query_owns_aligned_keys_before_resuming() {
    check_insert_query_snapshot::<Vec<i64>>(false);
    check_insert_query_snapshot::<Vec<(i64, i64)>>(false);
    check_insert_query_snapshot::<Vec<crate::node::MediaToken>>(true);
    check_insert_query_snapshot::<Vec<(crate::node::MediaToken, crate::node::MediaToken)>>(true);
}

fn check_cold_insert_moves_key_allocation<K: ChildKeyType>(
    with_media: bool,
    component: ComponentType,
) {
    for page_size in [1, 2, 64] {
        let raw_len = 3 * page_size + 2;
        let aligned_len = (raw_len - usize::from(K::IS_BIGRAM)) / page_size * page_size;
        let mut tc = UnifiedTreeCore::<K>::new(
            CacheInitParams {
                page_size,
                swa_sliding_window_size: (component == SWA).then_some(raw_len),
                mamba_cache_chunk_size: (component == MAMBA).then_some(page_size),
                ..Default::default()
            },
            if component == FULL {
                vec![FULL]
            } else {
                vec![FULL, component]
            },
        );
        let walk = {
            let tokens: Vec<i64> = (0..raw_len as i64).collect();
            let boundaries = if with_media {
                vec![(page_size, [7; 32]), (2 * page_size, [9; 32])]
            } else {
                vec![]
            };
            let query = K::query_key(&tokens, &boundaries);
            tc.start_insert_walk_(&InsertParams {
                rotation_base: None,
                key: &query,
                namespace: Default::default(),
                session_id: None,
                value: Tensor::arange(raw_len as i64, (Kind::Int64, Device::Cpu)),
                prev_prefix_len: 0,
                swa_evicted_seqlen: 0,
                swa_branching_seqlen: (component == SWA).then_some(aligned_len),
                mamba_value: (component == MAMBA).then(|| Tensor::from_slice(&[97i64])),
                mamba_host_value: None,
                allow_missing_mamba: false,
                inserted_len: 0,
                priority: 0,
                track_adopted_ranges: true,
            })
        };
        let InsertWalkStart::Walk(walk) = walk else {
            panic!("a nonempty key must start an owned walk");
        };
        let walk_key_ptr = walk.key.as_ref().as_ptr();
        assert_eq!(walk.key.atom_len(), aligned_len);
        tc.ongoing_insert_walk_state = Some(walk);
        let mut step = tc.resume_insert();
        if component == SWA {
            // the commit publishes the moved key before the real rebuild barrier
            assert!(step.result.is_none());
            assert!(tc.has_ongoing_insert());
            assert_eq!(action_kinds(&step.actions), vec!["swa_rebuild"]);
            let rebuild = expect_action::<SwaRebuild>(step.actions[0].as_ref());
            let leaf = tc
                .arena
                .resolve(rebuild.node_id)
                .expect("live rebuild leaf");
            assert_eq!(tc.arena.node(leaf).key.as_ref().as_ptr(), walk_key_ptr);
            assert!(!tc.arena.has_device_value(leaf, SWA));
            assert_eq!(tc.evictable_size_(SWA), 0);
            assert!(rebuild.source_value.equal(&Tensor::arange(
                aligned_len as i64,
                (Kind::Int64, Device::Cpu),
            )));
            // substitute only the allocator's full-to-SWA index translation
            tc.set_component_device_value(rebuild.node_id, SWA, &rebuild.source_value + 1000)
                .expect("live rebuild leaf");
            step = tc.resume_insert();
        }
        let result = step
            .result
            .expect("the cold commit and its actions complete");
        assert!(step.actions.is_empty());
        assert!(!tc.has_ongoing_insert());
        assert!(tc.end_insert().is_empty());
        assert_eq!(result.prefix_len, 0);
        let adopted = result.adopted_ranges.expect("adopted ranges are tracked");
        assert_eq!(adopted[&FULL], vec![(0, aligned_len)]);
        let leaf = tc
            .arena
            .resolve(result.last_device_node_id.unwrap())
            .expect("the cold leaf remains live");
        assert_eq!(tc.arena.node(leaf).key.as_ref().as_ptr(), walk_key_ptr);
        assert!(tc.arena.device_value(leaf, FULL).equal(&Tensor::arange(
            aligned_len as i64,
            (Kind::Int64, Device::Cpu),
        )));
        if component == SWA {
            assert!(result.swa_branch_inserted);
            assert_eq!(adopted[&SWA], vec![(0, aligned_len)]);
            assert!(
                tc.arena.device_value(leaf, SWA).equal(
                    &(Tensor::arange(aligned_len as i64, (Kind::Int64, Device::Cpu)) + 1000)
                )
            );
        } else if component == MAMBA {
            assert!(!result.mamba_exist);
            assert!(
                tc.arena
                    .device_value(leaf, MAMBA)
                    .equal(&Tensor::from_slice(&[97i64]))
            );
        }
        if component != FULL {
            assert!(tc.device_lru_list(component).in_list(Some(leaf)));
        }

        let tokens: Vec<i64> = (0..raw_len as i64).collect();
        let boundaries = if with_media {
            vec![(page_size, [7; 32]), (2 * page_size, [9; 32])]
        } else {
            vec![]
        };
        let query = K::query_key(&tokens, &boundaries);
        assert_eq!(tc.arena.node(leaf).key, query.owned_prefix(aligned_len));
        assert_eq!(
            tc.match_prefix(&MatchPrefixParams {
                key: &query,
                namespace: Default::default(),
            })
            .device_prefix_len,
            aligned_len,
        );
        for boundary_idx in 0..boundaries.len() {
            let mut different = boundaries.clone();
            different[boundary_idx].1[31] ^= 1;
            let query = K::query_key(&tokens, &different);
            let matching_atoms = different[boundary_idx].0 - usize::from(K::IS_BIGRAM);
            let expected = matching_atoms / page_size * page_size;
            assert_eq!(
                tc.match_full_device_prefix(&query, Default::default()).0,
                expected
            );
            let result = tc.match_prefix(&MatchPrefixParams {
                key: &query,
                namespace: Default::default(),
            });
            assert_eq!(result.full_kv_hit_length, expected);
            assert_eq!(
                result.device_prefix_len,
                // a changed image cannot reuse the checkpoint on the original tail
                if component == MAMBA { 0 } else { expected },
            );
        }
        // partial media matches must preserve the original component backing
        assert_eq!(
            tc.match_prefix(&MatchPrefixParams {
                key: &query,
                namespace: Default::default(),
            })
            .device_prefix_len,
            aligned_len,
        );
        if component != FULL {
            assert_eq!(tc.protected_size_(component), 0);
            assert_eq!(
                tc.evictable_size_(component),
                if component == SWA { aligned_len } else { 1 }
            );
        }
        assert_eq!(tc.evictable_size_(FULL), aligned_len);
        assert_eq!(tc.protected_size_(FULL), 0);
        tc.sanity_check(&[], &[]);
    }
}

#[test]
fn cold_insert_transfers_owned_key_allocation_to_leaf() {
    for component in [FULL, SWA, MAMBA] {
        check_cold_insert_moves_key_allocation::<Vec<i64>>(false, component);
        check_cold_insert_moves_key_allocation::<Vec<(i64, i64)>>(false, component);
        check_cold_insert_moves_key_allocation::<Vec<crate::node::MediaToken>>(true, component);
        check_cold_insert_moves_key_allocation::<
            Vec<(crate::node::MediaToken, crate::node::MediaToken)>,
        >(true, component);
    }
}

#[test]
fn deferrable_dup_frees_ride_the_final_step_without_suspension() {
    let mut tc = core();
    tc.insert(&insert_params(&vec![1, 2, 3], &[10, 11, 12]));
    let step = tc.begin_insert(&insert_params(&vec![1, 2, 3, 4], &[20, 21, 22, 13]));
    assert_eq!(action_kinds(&step.actions), vec!["free_device_kv"]);
    let result = step
        .result
        .expect("a deferrable-only walk completes in one step");
    assert_eq!(result.prefix_len, 3);
    assert!(result.cache_actions.is_empty());
    assert!(!tc.has_ongoing_insert());
    assert!(tc.end_insert().is_empty());
}

fn suspended_walk_core() -> (UnifiedTreeCore<Vec<i64>>, NodeIdx_, InsertStepResult) {
    let mut tc: UnifiedTreeCore<Vec<i64>> = UnifiedTreeCore::new(
        CacheInitParams {
            write_through_threshold: 2,
            ..Default::default()
        },
        vec![FULL],
    );
    tc.set_hicache_enabled();
    tc.insert(&insert_params(&vec![1, 2, 3], &[10, 11, 12]));
    let a = tc
        .match_prefix(&match_params(&vec![1, 2, 3]))
        .best_match_node_id;
    let step = tc.begin_insert(&insert_params(&vec![1, 2, 3, 4, 5], &[20, 21, 22, 13, 14]));
    let a_idx = tc.arena.resolve(a).expect("live test node");
    (tc, a_idx, step)
}

#[test]
fn walk_backup_crossing_suspends_then_resume_completes() {
    let (mut tc, a, step) = suspended_walk_core();
    assert!(step.result.is_none());
    assert!(tc.has_ongoing_insert());
    assert_eq!(
        action_kinds(&step.actions),
        vec!["free_device_kv", "backup_kv"]
    );
    let backup = expect_action::<BackupKV>(step.actions[1].as_ref());
    assert_eq!(backup.node_ids, vec![tc.arena.node(a).id]);

    let done = tc.resume_insert();
    assert!(done.actions.is_empty());
    let result = done.result.expect("the resumed walk completes");
    assert_eq!(result.prefix_len, 3);
    assert!(!tc.has_ongoing_insert());
    assert!(tc.end_insert().is_empty());
    tc.sanity_check(&[], &[]);
}

#[test]
fn try_begin_insert_rejects_a_concurrent_walk() {
    let (mut tc, _, step) = suspended_walk_core();
    assert!(step.result.is_none());
    assert!(matches!(
        tc.try_begin_insert(&insert_params(&vec![9], &[90])),
        Err(TreeCoreRuntimeError::ConcurrentInsertWalk)
    ));
    assert!(matches!(
        tc.try_insert(&insert_params(&vec![9], &[90])),
        Err(TreeCoreRuntimeError::ConcurrentInsertWalk)
    ));
}

#[test]
fn try_resume_insert_rejects_a_missing_walk() {
    let mut tc = core();
    assert!(matches!(
        tc.try_resume_insert(),
        Err(TreeCoreRuntimeError::NoInFlightInsert)
    ));
}

#[test]
fn end_insert_aborts_the_suspended_walk() {
    let (mut tc, _, step) = suspended_walk_core();
    assert!(step.result.is_none());
    // The barrier flushed everything pending; the abort drain is empty.
    assert!(tc.end_insert().is_empty());
    assert!(!tc.has_ongoing_insert());
    assert!(tc.end_insert().is_empty());
    // The single-flight slot is clear: a fresh insert starts normally.
    let result = tc.insert(&insert_params(&vec![9], &[90]));
    assert_eq!(result.prefix_len, 0);
}

#[test]
fn resume_insert_completes_after_an_on_path_host_leaf_is_evicted() {
    let mut tc: UnifiedTreeCore<Vec<i64>> = UnifiedTreeCore::new(
        CacheInitParams {
            write_through_threshold: 2,
            ..Default::default()
        },
        vec![FULL],
    );
    tc.set_hicache_enabled();
    tc.insert(&insert_params(&vec![1, 2, 3, 4], &[10, 11, 12, 13]));
    let top = tc
        .match_prefix(&match_params(&vec![1, 2, 3, 4]))
        .best_match_node_id;
    tc.insert(&insert_params(
        &vec![1, 2, 3, 4, 5, 6, 7, 8],
        &[20, 21, 22, 23, 24, 25, 26, 27],
    ));
    let h_leaf = tc
        .match_prefix(&match_params(&vec![1, 2, 3, 4, 5, 6, 7, 8]))
        .best_match_node_id;
    let h_leaf_idx = tc.arena.resolve(h_leaf).expect("live test node");
    tc.commit_backup(
        h_leaf,
        Tensor::from_slice(&[104i64, 105, 106, 107]),
        HashMap::new(),
    )
    .expect("live test node");
    tc.mark_write_through_pending(vec![h_leaf], h_leaf)
        .expect("live test node");
    tc.finish_write_through(vec![h_leaf], h_leaf)
        .expect("live test node");
    demote_node(&mut tc, h_leaf_idx);
    let step = tc.begin_insert(&insert_params(
        &vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
        &[20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31],
    ));
    assert!(step.result.is_none());
    assert_eq!(
        action_kinds(&step.actions),
        vec!["free_device_kv", "backup_kv"]
    );
    // The barrier's backup host-evicts the on-path H-leaf before committing.
    let mut tracker = HashMap::from([(FULL, 0)]);
    let (mut df, mut hf) = (HashMap::new(), HashMap::new());
    tc.evict_host_leaf_(
        tc.arena.resolve(h_leaf).expect("live test node"),
        &mut tracker,
        &mut df,
        &mut hf,
        &mut Vec::new(),
    );
    assert_eq!(tracker[&FULL], 4);
    tc.commit_backup(
        top,
        Tensor::from_slice(&[100i64, 101, 102, 103]),
        HashMap::new(),
    )
    .expect("live test node");
    tc.mark_write_through_pending(vec![top], top)
        .expect("live test node");
    tc.finish_write_through(vec![top], top)
        .expect("live test node");
    let done = tc.resume_insert();
    let result = done.result.expect("the resumed walk completes");
    assert_eq!(result.prefix_len, 4);
    assert!(!tc.has_ongoing_insert());
    assert!(tc.arena.resolve(h_leaf).is_err());
    // The recreated suffix is top's single child, spanning the whole gap.
    let top_idx = tc.arena.resolve(top).expect("live test node");
    assert_eq!(tc.arena.node(top_idx).children.len(), 1);
    let suffix = *tc.arena.node(top_idx).children.values().next().unwrap();
    assert_eq!(tc.arena.node(suffix).key, vec![5, 6, 7, 8, 9, 10, 11, 12]);
    tc.sanity_check(&[], &[]);
}

#[test]
fn aborted_barrier_crossing_refires_on_the_next_insert() {
    let (mut tc, a, step) = suspended_walk_core();
    assert!(step.result.is_none());
    assert!(tc.end_insert().is_empty());
    assert!(!tc.has_ongoing_insert());
    // The abort never committed the backup, so the same crossing fires again.
    let step = tc.begin_insert(&insert_params(&vec![1, 2, 3, 4, 5], &[20, 21, 22, 13, 14]));
    assert!(step.result.is_none());
    let backups: Vec<_> = step
        .actions
        .iter()
        .filter_map(|action| {
            action
                .as_any()
                .downcast_ref::<BackupKV>()
                .map(|backup| backup.node_ids.clone())
        })
        .collect();
    assert_eq!(backups, vec![vec![tc.arena.node(a).id]]);
    tc.commit_backup(
        tc.arena.node(a).id,
        Tensor::from_slice(&[100i64, 101, 102]),
        HashMap::new(),
    )
    .expect("live test node");
    let node_id = tc.arena.node(a).id;
    tc.mark_write_through_pending(vec![node_id], node_id)
        .expect("live test node");
    tc.finish_write_through(vec![node_id], node_id)
        .expect("live test node");
    let done = tc.resume_insert();
    assert_eq!(
        done.result.expect("the resumed walk completes").prefix_len,
        3
    );
    tc.sanity_check(&[], &[]);
}

#[test]
fn one_insert_walk_fires_two_crossings_around_a_backuped_middle() {
    let mut tc = core();
    tc.set_hicache_enabled();
    tc.insert(&insert_params(&vec![1, 2, 3, 4], &[10, 11, 12, 13]));
    let top = tc
        .match_prefix(&match_params(&vec![1, 2, 3, 4]))
        .best_match_node_id;
    // Build a backed-up, device-evicted middle below the unbacked top. A
    // write-through host refill below an unbacked parent is now rejected.
    tc.insert(&insert_params(
        &vec![1, 2, 3, 4, 5, 6, 7, 8],
        &[20, 21, 22, 23, 24, 25, 26, 27],
    ));
    let middle = tc
        .match_prefix(&match_params(&vec![1, 2, 3, 4, 5, 6, 7, 8]))
        .best_match_node_id;
    let middle_idx = tc.arena.resolve(middle).expect("live test node");
    tc.commit_backup(
        middle,
        Tensor::from_slice(&[104i64, 105, 106, 107]),
        HashMap::new(),
    )
    .expect("live test node");
    demote_node(&mut tc, middle_idx);

    // The device insert restores the middle and adds the unbacked deep leaf.
    tc.insert(&insert_params(
        &vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
        &[20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31],
    ));
    let deep = tc
        .match_prefix(&match_params(&vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]))
        .best_match_node_id;
    tc.write_through_threshold = 2;
    let result = tc.insert(&insert_params(
        &vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16],
        &[
            40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55,
        ],
    ));
    // Both crossings fire in walk order; the backuped middle joins neither chain.
    let backups: Vec<_> = result
        .cache_actions
        .iter()
        .filter_map(|action| {
            action
                .as_any()
                .downcast_ref::<BackupKV>()
                .map(|backup| backup.node_ids.clone())
        })
        .collect();
    assert_eq!(backups, vec![vec![top], vec![deep]]);
    assert!(
        tc.arena
            .node(tc.arena.resolve(middle).expect("live test node"))
            .backuped()
    );
}

#[test]
fn full_kv_hit_length_counts_the_split_fragment() {
    let mut tc = core();
    tc.insert(&insert_params(&vec![1, 2, 3, 4], &[10, 11, 12, 13]));
    let result = tc.match_prefix(&match_params(&vec![1, 2, 99]));
    // The mid-node partial match splits the node; the fragment still counts.
    assert_eq!(result.full_kv_hit_length, 2);
    assert_eq!(result.device_prefix_len, 2);
}

#[test]
fn dec_evictable_size_updates_only_the_addressed_component() {
    let mut tc = core();
    tc.component_state_mut(FULL).evictable_size = 5;
    tc.component_state_mut(SWA).evictable_size = 7;
    tc.dec_evictable_size(FULL, 2);
    assert_eq!(tc.evictable_size_(FULL), 3);
    assert_eq!(tc.evictable_size_(SWA), 7);
}

#[test]
fn dec_evictable_size_to_exactly_zero() {
    let mut tc = core();
    tc.component_state_mut(FULL).evictable_size = 4;
    tc.dec_evictable_size(FULL, 4);
    assert_eq!(tc.evictable_size_(FULL), 0);
}

#[test]
#[should_panic(expected = "dec_evictable_size: Full evictable size underflow")]
fn dec_evictable_size_panics_on_underflow() {
    let mut tc = core();
    tc.component_state_mut(FULL).evictable_size = 1;
    tc.dec_evictable_size(FULL, 2);
}

#[test]
fn size_helpers_move_tokens_for_the_addressed_component() {
    let mut tc = core();
    tc.inc_evictable_size(FULL, 4);
    tc.inc_protected_size(FULL, 3);
    assert_eq!(tc.evictable_size_(FULL), 4);
    assert_eq!(tc.protected_size_(FULL), 3);
    assert_eq!(tc.evictable_size_(SWA), 0);
    assert_eq!(tc.protected_size_(SWA), 0);
    tc.dec_protected_size(FULL, 2);
    assert_eq!(tc.protected_size_(FULL), 1);
}

#[test]
#[should_panic(expected = "dec_protected_size: Full protected size underflow")]
fn dec_protected_size_panics_on_underflow() {
    let mut tc = core();
    tc.dec_protected_size(FULL, 1);
}

#[test]
fn component_state_accessors_address_the_given_component() {
    let mut tc = core();
    tc.component_state_mut(FULL).evictable_size = 5;
    assert_eq!(tc.component_state(FULL).evictable_size, 5);
    assert_eq!(tc.component_state(SWA).evictable_size, 0);
}

#[test]
fn evict_walk_lifecycle_tracks_the_bookkeeping() {
    let mut tc = core();
    tc.set_evict_device_start(FULL, /* request_cnt = */ 7);
    assert!(tc.component_state(FULL).is_evict_device_ongoing);
    assert_eq!(tc.component_state(FULL).evict_device_request_cnt, 7);
    assert_eq!(tc.component_state(FULL).evict_device_cursor, None);
    tc.set_evict_device_end(FULL);
    assert!(!tc.component_state(FULL).is_evict_device_ongoing);
}

#[test]
#[should_panic(expected = "Full device eviction already in progress")]
fn set_evict_device_start_panics_when_already_ongoing() {
    let mut tc = core();
    tc.set_evict_device_start(FULL, /* request_cnt = */ 1);
    tc.set_evict_device_start(FULL, /* request_cnt = */ 1);
}

#[test]
#[should_panic(expected = "Full device eviction not started")]
fn set_evict_device_end_panics_before_a_walk() {
    let mut tc = core();
    tc.set_evict_device_end(FULL);
}

#[test]
fn lru_list_accessors_address_the_given_component_lists() {
    let mut tc = core();
    let root = tc.arena.root();
    let a = tc
        .arena
        .alloc_child(
            root,
            /* key = */ vec![1],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    tc.device_lru_list_mut(FULL).insert_mru(a);
    assert!(tc.device_lru_list(FULL).in_list(Some(a)));
    assert!(!tc.host_lru_list(FULL).in_list(Some(a)));
    // A disabled component's list exists but stays empty and independent.
    assert!(!tc.device_lru_list(SWA).in_list(Some(a)));
    assert_eq!(tc.device_lru_list(SWA).len(), 0);
    // The mutable host accessor addresses the same per-component list.
    tc.host_lru_list_mut(SWA).insert_mru(a);
    assert!(tc.host_lru_list(SWA).in_list(Some(a)));
    assert!(!tc.host_lru_list(FULL).in_list(Some(a)));
}

#[test]
fn reset_invalidates_every_prior_handle() {
    let mut tc = core();
    tc.insert(&insert_params(&vec![1, 2], &[10, 11]));
    let old_root = tc.root_node_handle(/* extra_key = */ None);
    let old_leaf = tc
        .match_prefix(&match_params(&vec![1, 2]))
        .best_match_node_id;
    tc.reset();
    // Handles are never re-minted, so pre-reset ones miss instead of aliasing.
    assert!(tc.arena.resolve(old_root).is_err());
    assert!(tc.arena.resolve(old_leaf).is_err());
    let new_root = tc.root_node_handle(/* extra_key = */ None);
    assert_ne!(new_root, old_root);
    assert_eq!(
        tc.arena.resolve(new_root).expect("live test node"),
        tc.arena.root()
    );
    tc.insert(&insert_params(&vec![1, 2], &[10, 11]));
    assert_eq!(
        tc.match_prefix(&match_params(&vec![1, 2]))
            .device_prefix_len,
        2
    );
}

#[test]
fn inspection_rejects_stale_handles_without_panicking() {
    let mut tc = core();
    let stale_root = tc.root_node_handle(/* extra_key = */ None);
    tc.reset();
    let live_root = tc.root_node_handle(/* extra_key = */ None);
    let expected = NodeAccessError {
        node_id: stale_root,
    };

    assert_eq!(tc.inspect_get_parent_node_id(stale_root), Err(expected));
    assert_eq!(tc.inspect_get_child_node_ids(stale_root), Err(expected));
    assert_eq!(tc.inspect_get_node_key_length(stale_root), Err(expected));
    assert_eq!(
        tc.inspect_is_external_cache_stored(stale_root),
        Err(expected)
    );
    assert_eq!(
        tc.inspect_set_node_hash_values(stale_root, None),
        Err(expected)
    );
    assert_eq!(
        tc.inspect_build_backup_node_ids(stale_root, /* write_back = */ false),
        Err(expected)
    );
    assert!(matches!(
        tc.inspect_get_component_host_value(stale_root, SWA),
        Err(error) if error == expected
    ));
    assert_eq!(tc.inspect_is_node_in_device_lru(stale_root, SWA), Ok(false));
    assert_eq!(tc.inspect_is_node_in_host_lru(stale_root, SWA), Ok(false));
    assert!(matches!(
        tc.inspect_evict_component(stale_root, SWA, EvictLayer::Device),
        Err(error) if error == expected
    ));
    assert!(matches!(
        tc.inspect_validate_cascade_evict(stale_root, SWA, EvictLayer::Device),
        Err(TreeCoreRuntimeError::NodeAccess(error)) if error == expected
    ));

    // Presence-style probes intentionally treat stale handles as absent.
    assert!(!tc.inspect_contains_node(stale_root));
    assert!(!tc.inspect_is_device_evictable_leaf(stale_root));
    assert!(!tc.inspect_is_host_evictable_leaf(stale_root));

    assert_eq!(tc.inspect_get_parent_node_id(live_root), Ok(None));
    assert_eq!(tc.inspect_is_external_cache_stored(live_root), Ok(false));
}

#[test]
#[should_panic(expected = "is not enabled")]
fn component_has_host_value_only_panics_on_a_disabled_component() {
    let tc = core();
    let root = tc.root_node_handle(/* extra_key = */ None);
    let _ = tc.component_has_host_value_only(root, SWA);
}

#[test]
fn reset_clears_an_ongoing_evict_walk() {
    let mut tc = core();
    tc.insert(&insert_params(&vec![1], &[10]));
    tc.evict_device_start(FULL, /* request_cnt = */ 4);
    assert!(tc.component_state(FULL).is_evict_device_ongoing);
    tc.reset();
    // Reset drops the walk bookkeeping with the tree; a fresh walk starts clean.
    assert!(!tc.component_state(FULL).is_evict_device_ongoing);
    tc.insert(&insert_params(&vec![1], &[10]));
    tc.evict_device_start(FULL, /* request_cnt = */ 4);
    tc.evict_device_end(FULL);
}

// Deterministic xorshift so the sequence test needs no rand dependency.
fn xorshift64(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

// Fresh-KV insert params for the sequence test; donates a mamba slot when asked.
fn sequence_insert_params<'k>(
    key: &'k Vec<i64>,
    prev_prefix_len: usize,
    kv_next: &mut i64,
    mamba_next: &mut i64,
    mamba: bool,
) -> InsertParams<'k, Vec<i64>> {
    let depth = key.len();
    let kv: Vec<i64> = (0..depth).map(|i| *kv_next + i as i64).collect();
    *kv_next += depth as i64;
    let mamba_value = mamba.then(|| {
        *mamba_next += 1;
        Tensor::from_slice(&[*mamba_next])
    });
    InsertParams {
        rotation_base: None,
        key,
        namespace: Default::default(),
        value: Tensor::from_slice(&kv),
        mamba_value,
        mamba_host_value: None,
        allow_missing_mamba: false,
        prev_prefix_len,
        swa_evicted_seqlen: 0,
        swa_branching_seqlen: None,
        inserted_len: 0,
        priority: 0,
        session_id: None,
        track_adopted_ranges: false,
    }
}

// Randomized op sequence with a per-step sanity_check; `page` sizes the keys,
// `mamba` donates one state slot per insert.
fn run_random_op_sequence(mut tc: UnifiedTreeCore<Vec<i64>>, page: usize, mamba: bool) {
    let cts: Vec<ComponentType> = tc.components.iter().map(|c| c.component_type()).collect();
    let mut rng = 0x9E3779B97F4A7C15u64;
    let mut kv_next = 1000i64;
    let mut mamba_next = 1i64;
    for step in 0..400 {
        let depth = page * (1 + (xorshift64(&mut rng) % 3) as usize);
        let key: Vec<i64> = (0..depth)
            .map(|_| 1 + (xorshift64(&mut rng) % 5) as i64)
            .collect();
        match xorshift64(&mut rng) % 4 {
            0 => {
                tc.insert(&sequence_insert_params(
                    &key,
                    0,
                    &mut kv_next,
                    &mut mamba_next,
                    mamba,
                ));
            }
            1 => {
                // Consecutive matches of the same key agree (idempotency).
                let first = tc.match_prefix(&match_params(&key)).device_prefix_len;
                let second = tc.match_prefix(&match_params(&key)).device_prefix_len;
                assert_eq!(first, second);
            }
            2 => {
                // Balanced lock round trip on whatever the key matches.
                let anchor = tc.match_prefix(&match_params(&key)).best_match_node_id;
                let lock = tc
                    .inc_lock_ref(anchor, ComponentSet::EMPTY)
                    .expect("live match anchor");
                let params = lock.to_dec_params();
                tc.dec_lock_ref(anchor, &params, /* skip_swa = */ false)
                    .expect("live match anchor");
            }
            _ => {
                // Insert-while-locked churn, the cache_finished_req shape.
                let matched = tc.match_prefix(&match_params(&key));
                let anchor = matched.best_match_node_id;
                let matched_len = matched.device_prefix_len;
                let lock = tc
                    .inc_lock_ref(anchor, ComponentSet::EMPTY)
                    .expect("live match anchor");
                tc.insert(&sequence_insert_params(
                    &key,
                    matched_len,
                    &mut kv_next,
                    &mut mamba_next,
                    mamba,
                ));
                let params = lock.to_dec_params();
                tc.dec_lock_ref(anchor, &params, /* skip_swa = */ false)
                    .expect("live match anchor");
            }
        }
        if step % 8 == 7 {
            for &ct in &cts {
                let mut tracker: HashMap<ComponentType, usize> =
                    cts.iter().map(|&c| (c, 0)).collect();
                let mut device_frees = HashMap::new();
                let mut host_frees = HashMap::new();
                tc.evict_device_start(ct, /* request_cnt = */ 3);
                loop {
                    let (next, step_result) = tc.evict_device_next_node(ct, &tracker);
                    accumulate_step(
                        step_result,
                        &mut tracker,
                        &mut device_frees,
                        &mut host_frees,
                    );
                    let Some(leaf) = next else { break };
                    let (_, evict_result) = tc
                        .evict_device_leaf(leaf, /* is_write_back = */ false)
                        .expect("live eviction candidate");
                    accumulate_step(
                        evict_result,
                        &mut tracker,
                        &mut device_frees,
                        &mut host_frees,
                    );
                }
                tc.evict_device_end(ct);
            }
        }
        tc.sanity_check(&[], &[]);
    }
}

#[test]
fn random_op_sequence_holds_the_sanity_invariants() {
    run_random_op_sequence(
        swa_match_core(/* window = */ 4),
        1,
        /* mamba = */ false,
    );
}

#[test]
fn random_op_sequence_holds_on_a_mamba_core() {
    let tc = UnifiedTreeCore::<Vec<i64>>::new(
        CacheInitParams {
            page_size: 1,
            mamba_cache_chunk_size: Some(256),
            ..CacheInitParams::default()
        },
        vec![FULL, MAMBA],
    );
    run_random_op_sequence(tc, 1, /* mamba = */ true);
}

#[test]
fn random_op_sequence_holds_on_a_paged_swa_core() {
    let tc = UnifiedTreeCore::<Vec<i64>>::new(
        CacheInitParams {
            page_size: 2,
            swa_sliding_window_size: Some(8),
            ..CacheInitParams::default()
        },
        vec![FULL, SWA],
    );
    run_random_op_sequence(tc, 2, /* mamba = */ false);
}

// Drain every evictable FULL device leaf, as the orchestrator's evict loop does.
fn drain_full_device(tc: &mut UnifiedTreeCore<Vec<i64>>) {
    let mut tracker = HashMap::from([(FULL, 0)]);
    let (mut df, mut hf) = (HashMap::new(), HashMap::new());
    tc.evict_device_start(FULL, /* request_cnt = */ 1_000_000);
    loop {
        let (leaf, step) = tc.evict_device_next_node(FULL, &tracker);
        accumulate_step(step, &mut tracker, &mut df, &mut hf);
        let Some(leaf) = leaf else { break };
        let (_, step) = tc
            .evict_device_leaf(leaf, /* is_write_back = */ false)
            .expect("live test node");
        accumulate_step(step, &mut tracker, &mut df, &mut hf);
    }
    tc.evict_device_end(FULL);
}

#[test]
fn an_emptied_namespace_leaves_nothing_behind() {
    let mut tc = core();
    tc.insert(&InsertParams {
        rotation_base: None,
        namespace: KeyNamespaceRef::new(Some("salted"), None),
        ..insert_params(&vec![1, 2], &[10, 11])
    });
    let top = tc
        .match_prefix(&MatchPrefixParams {
            namespace: KeyNamespaceRef::new(Some("salted"), None),
            ..match_params(&vec![1, 2])
        })
        .best_match_node_id;
    drain_full_device(&mut tc);
    // The namespace's nodes evict like any others; its edge map drops with them.
    assert!(!tc.arena.namespace_exists(Some("salted")));
    assert!(tc.arena.resolve(top).is_err());
    assert_eq!(tc.arena.len(), 1);
    tc.sanity_check(&[], &[]);
    // A later insert respins the namespace from scratch.
    tc.insert(&InsertParams {
        rotation_base: None,
        namespace: KeyNamespaceRef::new(Some("salted"), None),
        ..insert_params(&vec![1, 2], &[10, 11])
    });
    assert!(tc.arena.namespace_exists(Some("salted")));
    tc.sanity_check(&[], &[]);
}

#[test]
fn namespaces_do_not_accumulate_across_salts() {
    let mut tc = core();
    for salt in 0..64 {
        let salt = format!("session-{salt}");
        tc.insert(&InsertParams {
            rotation_base: None,
            namespace: KeyNamespaceRef::new(Some(&salt), None),
            ..insert_params(&vec![1, 2], &[10, 11])
        });
        drain_full_device(&mut tc);
    }
    assert_eq!(tc.arena.len(), 1);
    assert!(!tc.arena.namespace_exists(Some("session-0")));
    tc.sanity_check(&[], &[]);
}

#[test]
fn a_zero_length_match_anchors_at_the_root() {
    let mut tc = core();
    tc.insert(&InsertParams {
        rotation_base: None,
        namespace: KeyNamespaceRef::new(Some("salted"), None),
        ..insert_params(&vec![1, 2], &[10, 11])
    });
    let anchor = tc
        .match_prefix(&MatchPrefixParams {
            namespace: KeyNamespaceRef::new(Some("salted"), None),
            ..match_params(&vec![9])
        })
        .best_match_node_id;
    assert_eq!(anchor, tc.root_node_handle(Some("salted")));
    // The root handle stays valid across a full namespace eviction.
    let lock = tc
        .inc_lock_ref(anchor, ComponentSet::EMPTY)
        .expect("live root");
    drain_full_device(&mut tc);
    tc.dec_lock_ref(
        anchor,
        /* params = */ &lock.to_dec_params(),
        /* skip_swa = */ false,
    )
    .expect("live root");
    assert!(tc.arena.resolve(anchor).is_ok());
    tc.sanity_check(&[], &[]);
}

#[test]
fn match_with_borrowed_validators_retains_walk_state_and_common_postprocessing() {
    for enable_hicache in [false, true] {
        let mut tc = UnifiedTreeCore::new(
            CacheInitParams {
                enable_hicache,
                ..Default::default()
            },
            vec![FULL],
        );
        let root = tc.arena.root();
        let head = add_leaf(&mut tc, root, vec![1, 2]);
        let tail = add_leaf(&mut tc, head, vec![3, 4]);
        let head_id = tc.arena.node(head).id;
        let tail_id = tc.arena.node(tail).id;
        let key = vec![1, 2, 3, 4];
        let mut visited = Vec::new();
        let result = {
            let (mut validators, mut device_validators) = tc.create_match_validators_();
            let validator: MatchValidator<'_, Vec<i64>> = Box::new(|tree, node_id| {
                visited.push(tree.arena.node(node_id).id);
                visited.len() == 1
            });
            if enable_hicache {
                device_validators[0] = validator;
            } else {
                validators[0] = validator;
            }
            tc.match_prefix_with_validators_(
                &match_params(&key),
                &mut validators,
                &mut device_validators,
            )
        };
        assert_eq!(visited, vec![head_id, tail_id]);
        assert_eq!(result.last_device_node_id, head_id);
        assert_eq!(
            result.best_match_node_id,
            if enable_hicache { tail_id } else { head_id }
        );
        assert_eq!(result.last_visited_node_id, Some(tail_id));
        assert_eq!(result.full_kv_hit_length, 4);
        assert_eq!(result.device_prefix_len, 2);
        assert!(result.full_device_match_len.is_none());
        tc.sanity_check(&[], &[]);
    }
}

#[test]
fn caller_owned_overlap_drains_split_and_backup_before_duplicate_frees() {
    let mut tc = core();
    tc.is_host_memory_buffer_only = true;
    let original = tc.insert(&insert_params(&vec![1, 2, 3, 4], &[10, 11, 12, 13]));
    let tail_id = original.last_device_node_id.unwrap();
    let key = vec![1, 2];
    let params = insert_params(&key, &[20, 21]);
    let InsertWalkStart::Walk(mut walk) = tc.start_insert_walk_(&params) else {
        panic!("nonempty insert needs a walk");
    };
    assert!(matches!(
        tc.advance_insert_walk_(&mut walk, true),
        InsertWalkProgress::Overlap
    ));
    assert_eq!(walk.total_prefix_length, 0);
    assert_eq!(walk.overlap_prefix_len, 2);
    let head = walk.overlap_node_id.unwrap();
    let node = tc.arena.node(head);
    assert!(
        node.device_value(FULL)
            .equal(&Tensor::from_slice(&[10i64, 11]))
    );
    assert_eq!(
        action_kinds(&walk.pending_actions),
        vec!["update_pending_backup_on_node_split"]
    );
    assert!(!walk.has_barrier_actions_since(0));
    walk.pending_actions.push(Box::new(BackupKV {
        node_ids: vec![node.id],
    }));
    assert!(walk.has_barrier_actions_since(0));
    let actions = std::mem::take(&mut walk.pending_actions);
    assert_eq!(
        action_kinds(&actions),
        vec!["update_pending_backup_on_node_split", "backup_kv"]
    );
    assert_eq!(tc.arena.node(head).parent(), tc.arena.root());
    assert_eq!(
        tc.arena.node(tc.arena.resolve(tail_id).unwrap()).parent(),
        head
    );
    // Advancing cannot claim the donor until the caller executes overlap.
    assert!(matches!(
        tc.advance_insert_walk_(&mut walk, true),
        InsertWalkProgress::Overlap
    ));
    assert_eq!(walk.total_prefix_length, 0);
    assert!(walk.pending_actions.is_empty());
    tc.insert_overlap_step_(&mut walk, InsertOverlapContext::default());
    assert!(!walk.has_barrier_actions_since(0));
    assert!(matches!(
        tc.advance_insert_walk_(&mut walk, true),
        InsertWalkProgress::Complete
    ));
    let step = walk.finish();
    assert_eq!(step.result.unwrap().prefix_len, 2);
    assert_eq!(action_kinds(&step.actions), vec!["free_device_kv"]);
    let FreeDeviceKV { indices: frees } = expect_action::<FreeDeviceKV>(step.actions[0].as_ref());
    assert!(frees[0].equal(&Tensor::from_slice(&[20i64, 21])));
    assert!(!tc.has_ongoing_insert());
    tc.sanity_check(&[], &[]);
}

#[test]
fn caller_owned_walk_can_abort_after_split_without_claiming_donor() {
    let mut tc = core();
    tc.is_host_memory_buffer_only = true;
    let original = tc.insert(&insert_params(&vec![1, 2, 3, 4], &[10, 11, 12, 13]));
    let key = vec![1, 2];
    let params = insert_params(&key, &[20, 21]);
    let InsertWalkStart::Walk(mut walk) = tc.start_insert_walk_(&params) else {
        panic!("nonempty insert needs a walk");
    };
    assert!(matches!(
        tc.advance_insert_walk_(&mut walk, true),
        InsertWalkProgress::Overlap
    ));
    let actions = std::mem::take(&mut walk.pending_actions);
    drop(walk);
    assert_eq!(
        action_kinds(&actions),
        vec!["update_pending_backup_on_node_split"]
    );
    assert!(!tc.has_ongoing_insert());
    assert!(tc.end_insert().is_empty());
    assert_eq!(tc.evictable_size_(FULL), 4);
    let matched = tc.match_prefix(&match_params(&vec![1, 2, 3, 4]));
    assert_eq!(
        Some(matched.last_device_node_id),
        original.last_device_node_id
    );
    assert!(matched_device_indices(&tc, &matched).equal(&Tensor::from_slice(&[10i64, 11, 12, 13])));
    let result = tc.insert(&params);
    assert_eq!(result.prefix_len, 2);
    assert_eq!(action_kinds(&result.cache_actions), vec!["free_device_kv"]);
    tc.sanity_check(&[], &[]);
}

#[test]
fn fixed_components_and_caller_owned_overlap_match_the_stock_insert() {
    let params = CacheInitParams::default();
    let mut custom = UnifiedTreeCore::new_with_components_(params, vec![Arc::new(FullComponent)]);
    let mut stock = core();
    for key in [vec![1, 2, 3, 4], vec![1, 2, 5, 6], vec![1, 2, 3, 4]] {
        let params = insert_params(&key, &[10, 11, 12, 13]);
        let expected = stock.insert(&params);
        let InsertWalkStart::Walk(mut walk) = custom.start_insert_walk_(&params) else {
            panic!("nonempty insert needs a walk");
        };
        let mut visited = 0;
        let mut actions = Vec::new();
        let final_step = loop {
            match custom.advance_insert_walk_(&mut walk, true) {
                InsertWalkProgress::Overlap => {
                    visited += 1;
                    let start = walk.pending_actions.len();
                    custom.insert_overlap_step_(&mut walk, InsertOverlapContext::default());
                    if walk.has_barrier_actions_since(start) {
                        actions.append(&mut walk.pending_actions);
                    }
                }
                InsertWalkProgress::Actions => actions.append(&mut walk.pending_actions),
                InsertWalkProgress::Complete => break walk.finish(),
            }
        };
        actions.extend(final_step.actions);
        let result = final_step.result.unwrap();
        assert_eq!(result.prefix_len, expected.prefix_len);
        assert_eq!(result.total_len, expected.total_len);
        assert_eq!(
            action_kinds(&actions),
            action_kinds(&expected.cache_actions)
        );
        assert_eq!(visited > 0, result.prefix_len > 0);
        let stock_match = stock.match_prefix(&match_params(&key));
        let custom_match = custom.match_prefix(&match_params(&key));
        assert_eq!(
            stock_match.device_prefix_len,
            custom_match.device_prefix_len
        );
        assert!(
            matched_device_indices(&stock, &stock_match)
                .equal(&matched_device_indices(&custom, &custom_match))
        );
        custom.sanity_check(&[], &[]);
    }
}

#[test]
fn overlap_context_reaches_swa_before_it_replaces_unlocked_full_ids() {
    let mut tc = UnifiedTreeCore::new(
        CacheInitParams {
            swa_sliding_window_size: Some(2),
            ..Default::default()
        },
        vec![FULL, SWA],
    );
    let root = tc.arena.root();
    let node = add_leaf(&mut tc, root, vec![1, 2]);
    let node_id = tc.arena.node(node).id;
    let kept = tc.arena.node(node).device_value(FULL).shallow_clone();
    let key = vec![1, 2];
    let InsertWalkStart::Walk(mut walk) = tc.start_insert_walk_(&insert_params(&key, &[20, 21]))
    else {
        panic!("nonempty insert needs a walk");
    };
    assert!(matches!(
        tc.advance_insert_walk_(&mut walk, true),
        InsertWalkProgress::Overlap
    ));
    let start = walk.pending_actions.len();
    tc.insert_overlap_step_(
        &mut walk,
        InsertOverlapContext {
            preserve_full_ids: true,
        },
    );
    assert!(walk.has_barrier_actions_since(start));
    let actions = std::mem::take(&mut walk.pending_actions);
    assert_eq!(action_kinds(&actions), vec!["recover_swa_with_locked_full"]);
    let RecoverSwaWithLockedFull {
        node_id: actual_node_id,
        kept_full,
        incoming_full,
    } = expect_action::<RecoverSwaWithLockedFull>(actions[0].as_ref());
    assert_eq!(*actual_node_id, node_id);
    assert!(kept_full.equal(&kept));
    assert!(incoming_full.equal(&Tensor::from_slice(&[20i64, 21])));
    assert!(tc.arena.node(node).device_value(FULL).equal(&kept));
    assert_eq!(tc.arena.node(node).device_lock_ref(FULL), 0);
    assert!(matches!(
        tc.advance_insert_walk_(&mut walk, true),
        InsertWalkProgress::Complete
    ));
    let step = walk.finish();
    assert_eq!(step.result.unwrap().prefix_len, 2);
    assert!(step.actions.is_empty());
    tc.sanity_check(&[], &[]);
}

// ---------------------------------------------------------------------------
// Bounded peel eviction (CacheInitParams::peel_xmax / peel_ymin / peel_lmin)
// ---------------------------------------------------------------------------

#[test]
fn parse_peel_env_value_accepts_clean_input_and_rejects_garbage() {
    use crate::unified_tree_core::parse_peel_env_value as parse;
    assert_eq!(parse("X", "0").unwrap(), 0);
    assert_eq!(parse("X", "65536").unwrap(), 65536);
    // Whitespace and empty mean unset.
    assert_eq!(parse("X", "").unwrap(), 0);
    assert_eq!(parse("X", "  ").unwrap(), 0);
    assert_eq!(parse("X", " 8192 ").unwrap(), 8192);
    // A typo must fail loudly, naming the variable and the bad value.
    for bad in ["-1", "16k", "1.5", "0x40", "junk"] {
        let err = parse("SGLANG_RADIX_PEEL_XMAX", bad).unwrap_err();
        assert!(err.contains("SGLANG_RADIX_PEEL_XMAX"), "{err}");
        assert!(err.contains(bad), "{err}");
    }
}

#[test]
fn parse_peel_env_switch_accepts_booleans_and_rejects_garbage() {
    use crate::unified_tree_core::parse_peel_env_switch as parse;
    // Empty means unset: the switch was not configured at all.
    assert_eq!(parse("S", "").unwrap(), None);
    assert_eq!(parse("S", "  ").unwrap(), None);
    for on in ["1", "true", "True", "ON", "yes", " Yes "] {
        assert_eq!(parse("S", on).unwrap(), Some(true), "{on:?}");
    }
    for off in ["0", "false", "False", "OFF", "no", " no "] {
        assert_eq!(parse("S", off).unwrap(), Some(false), "{off:?}");
    }
    for bad in ["2", "enabled", "y", "-1", "16k"] {
        let err = parse("SGLANG_RADIX_PEEL_ENABLED", bad).unwrap_err();
        assert!(err.contains("SGLANG_RADIX_PEEL_ENABLED"), "{err}");
        assert!(err.contains(bad), "{err}");
    }
}

fn peel_core(xmax: usize, ymin: usize, lmin: usize) -> UnifiedTreeCore<Vec<i64>> {
    UnifiedTreeCore::new(
        CacheInitParams {
            peel_xmax: xmax,
            peel_ymin: ymin,
            peel_lmin: lmin,
            ..Default::default()
        },
        vec![FULL],
    )
}

#[test]
fn peel_splits_head_tail_and_frees_only_tail() {
    let mut core = peel_core(
        /* xmax = */ 2, /* ymin = */ 2, /* lmin = */ 4,
    );
    let root = core.arena.root();
    let node = add_leaf(&mut core, root, vec![1, 2, 3, 4, 5, 6]);
    let id = core.arena.node(node).id;
    assert_eq!(core.evictable_size_(FULL), 6);

    let (backup, step) = core.evict_device_leaf(id, false).unwrap();
    assert!(backup.is_none());
    // Only the peeled suffix (2 tokens) was released, not the whole leaf.
    assert_eq!(step.tracker[&FULL], 2);
    assert!(step.device_frees[&FULL][0].equal(&Tensor::from_slice(&[4i64, 5])));
    assert_eq!(core.evictable_size_(FULL), 4);

    // The kept head still serves the first four tokens with the original KV:
    // the matched device indices are exactly the head's slice of the leaf.
    let result = core.match_prefix(&match_params(&vec![1, 2, 3, 4, 5]));
    assert_eq!(result.full_kv_hit_length, 4);
    assert!(matched_device_indices(&core, &result).equal(&Tensor::from_slice(&[0i64, 1, 2, 3])));
    core.sanity_check(&[], &[]);
}

#[test]
fn peel_small_node_whole_evicts() {
    let mut core = peel_core(2, 2, 4);
    let root = core.arena.root();
    let node = add_leaf(&mut core, root, vec![1, 2, 3]);
    let id = core.arena.node(node).id;

    let (_, step) = core.evict_device_leaf(id, false).unwrap();
    assert_eq!(step.tracker[&FULL], 3);
    assert_eq!(core.evictable_size_(FULL), 0);
    assert!(core.arena.resolve(id).is_err());
    core.sanity_check(&[], &[]);
}

#[test]
fn peel_fragment_rule_whole_evicts() {
    // keep = 6 - 2 = 4 < ymin = 5, so the leaf is whole-evicted instead of
    // leaving a uselessly small head.
    let mut core = peel_core(2, 5, 1);
    let root = core.arena.root();
    let node = add_leaf(&mut core, root, vec![1, 2, 3, 4, 5, 6]);
    let id = core.arena.node(node).id;

    let (_, step) = core.evict_device_leaf(id, false).unwrap();
    assert_eq!(step.tracker[&FULL], 6);
    assert_eq!(core.evictable_size_(FULL), 0);
    core.sanity_check(&[], &[]);
}

#[test]
fn peel_rounds_the_cut_to_whole_pages_and_skips_unaligned_leaves() {
    // Page size 2, xmax 3: the cut rounds down to 2 pages' worth (2 tokens).
    let mut core = UnifiedTreeCore::new(
        CacheInitParams {
            page_size: 2,
            peel_xmax: 3,
            peel_ymin: 2,
            peel_lmin: 2,
            ..Default::default()
        },
        vec![FULL],
    );
    let root = core.arena.root();
    let node = add_leaf(&mut core, root, vec![1, 2, 3, 4, 5, 6]);
    let id = core.arena.node(node).id;
    let (_, step) = core.evict_device_leaf(id, false).unwrap();
    assert_eq!(step.tracker[&FULL], 2);
    assert_eq!(core.evictable_size_(FULL), 4);
    core.sanity_check(&[], &[]);

    // A page-unaligned leaf is never peeled: whole eviction.
    let mut core = UnifiedTreeCore::new(
        CacheInitParams {
            page_size: 2,
            peel_xmax: 2,
            peel_ymin: 2,
            peel_lmin: 2,
            ..Default::default()
        },
        vec![FULL],
    );
    let root = core.arena.root();
    let node = add_leaf(&mut core, root, vec![1, 2, 3, 4, 5]);
    let id = core.arena.node(node).id;
    let (_, step) = core.evict_device_leaf(id, false).unwrap();
    assert_eq!(step.tracker[&FULL], 5);
    core.sanity_check(&[], &[]);
}

#[test]
fn peel_disabled_by_default_matches_full_eviction() {
    let mut core = core();
    let root = core.arena.root();
    let node = add_leaf(&mut core, root, vec![1, 2, 3, 4, 5, 6]);
    let id = core.arena.node(node).id;

    let (_, step) = core.evict_device_leaf(id, false).unwrap();
    assert_eq!(step.tracker[&FULL], 6);
    assert_eq!(core.evictable_size_(FULL), 0);
    core.sanity_check(&[], &[]);
}

#[test]
fn peel_head_re_admitted_within_the_same_walk() {
    let mut core = peel_core(2, 2, 4);
    let leaf = core
        .insert(&insert_params(
            &vec![1, 2, 3, 4, 5, 6],
            &[10, 11, 12, 13, 14, 15],
        ))
        .last_device_node_id
        .expect("inserted device node");

    // A budget far above the single cut: the walk cursor transfers to the
    // fresh head on peel, so once the tail's eviction runs the head is
    // re-admitted and popped again within the SAME walk. (The pre-fix
    // behavior -- head stranded out of the heap snapshot until the next
    // walk -- starved evict_for_alloc and OOMed the allocator.)
    core.evict_device_start(FULL, 10);
    let (candidate, step) = core.evict_device_next_node(FULL, &HashMap::new());
    assert!(step.device_frees.is_empty());
    assert_eq!(candidate, Some(leaf));
    let (_, freed) = core.evict_device_leaf(leaf, false).unwrap();
    assert_eq!(freed.tracker[&FULL], 2);

    let head = core
        .match_prefix(&match_params(&vec![1, 2, 3, 4]))
        .best_match_node_id;
    let (again, _) = core.evict_device_next_node(FULL, &HashMap::new());
    assert_eq!(
        again,
        Some(head),
        "the peeled head must be re-admitted mid-walk after the tail's eviction"
    );
    // len == lmin still peels (strict lower bound), keeping len - xmax = 2.
    let (_, freed2) = core.evict_device_leaf(again.unwrap(), false).unwrap();
    assert_eq!(freed2.tracker[&FULL], 2);
    core.evict_device_end(FULL);
    assert_eq!(core.evictable_size_(FULL), 2);
    core.sanity_check(&[], &[]);
}

#[test]
fn peel_head_reenters_the_next_walk() {
    let mut core = peel_core(2, 2, 4);
    let leaf = core
        .insert(&insert_params(
            &vec![1, 2, 3, 4, 5, 6],
            &[10, 11, 12, 13, 14, 15],
        ))
        .last_device_node_id
        .expect("inserted device node");

    // Walk one: peel the tail off.
    core.evict_device_start(FULL, 10);
    let (candidate, _) = core.evict_device_next_node(FULL, &HashMap::new());
    assert_eq!(candidate, Some(leaf));
    let (_, freed) = core.evict_device_leaf(leaf, false).unwrap();
    assert_eq!(freed.tracker[&FULL], 2);
    core.evict_device_end(FULL);

    // The surviving head re-enters the next walk and is chewed again:
    // len == lmin still peels (strict lower bound), keeping len - xmax = 2.
    let head = core
        .match_prefix(&match_params(&vec![1, 2, 3, 4]))
        .best_match_node_id;
    core.evict_device_start(FULL, 10);
    let (candidate, _) = core.evict_device_next_node(FULL, &HashMap::new());
    assert_eq!(candidate, Some(head));
    let (_, freed) = core.evict_device_leaf(head, false).unwrap();
    assert_eq!(freed.tracker[&FULL], 2);
    core.evict_device_end(FULL);

    // ...until the leftover head (len 2) falls under lmin and drops whole:
    // a 6-token leaf is fully evicted across three walks, 2 + 2 + 2.
    let head2 = core
        .match_prefix(&match_params(&vec![1, 2]))
        .best_match_node_id;
    core.evict_device_start(FULL, 10);
    let (candidate, _) = core.evict_device_next_node(FULL, &HashMap::new());
    assert_eq!(candidate, Some(head2));
    let (_, freed) = core.evict_device_leaf(head2, false).unwrap();
    assert_eq!(freed.tracker[&FULL], 2);
    core.evict_device_end(FULL);
    assert_eq!(core.evictable_size_(FULL), 0);
    core.sanity_check(&[], &[]);
}

#[test]
fn peel_backed_leaf_demotes_only_tail_and_keeps_head_backed() {
    let mut tc = peel_core(2, 2, 4);
    tc.insert(&insert_params(
        &vec![1, 2, 3, 4, 5, 6],
        &[10, 11, 12, 13, 14, 15],
    ));
    let leaf = tc
        .match_prefix(&match_params(&vec![1, 2, 3, 4, 5, 6]))
        .best_match_node_id;
    tc.commit_backup(
        leaf,
        Tensor::from_slice(&[100i64, 101, 102, 103, 104, 105]),
        HashMap::new(),
    )
    .expect("live test node");
    tc.mark_write_through_pending(vec![leaf], leaf)
        .expect("live test node");
    tc.finish_write_through(vec![leaf], leaf)
        .expect("live test node");

    let (backup, step) = tc.evict_device_leaf(leaf, false).unwrap();
    assert!(backup.is_none());
    assert_eq!(step.tracker[&FULL], 2);

    // The head keeps both its device value and its host backup...
    let head_id = tc
        .match_prefix(&match_params(&vec![1, 2, 3, 4]))
        .best_match_node_id;
    let head = tc.arena.resolve(head_id).expect("live test node");
    let head_node = tc.arena.node(head);
    assert!(head_node.has_device_value(FULL));
    assert!(head_node.backuped());
    assert!(
        head_node
            .host_value(FULL)
            .equal(&Tensor::from_slice(&[100i64, 101, 102, 103]))
    );
    assert_eq!(tc.evictable_size_(FULL), 4);

    // ...and the demoted tail keeps its host copy loadable: the split must
    // not lose or duplicate host coverage.
    let tail = *tc
        .arena
        .node(head)
        .children
        .values()
        .next()
        .expect("peeled tail survives as the head's child");
    let (kv_xfer, comp_xfers) = tc
        .build_load_back_spec(tc.arena.node(tail).id, /* req = */ None)
        .expect("live test node");
    assert!(comp_xfers.is_empty());
    assert!(
        kv_xfer
            .host_indices
            .unwrap()
            .equal(&Tensor::from_slice(&[104i64, 105]))
    );
    tc.sanity_check(&[], &[]);
}

#[test]
fn peel_skips_buffer_only_host_mode() {
    let mut core = peel_core(2, 2, 4);
    let root = core.arena.root();
    let node = add_leaf(&mut core, root, vec![1, 2, 3, 4, 5, 6]);
    let id = core.arena.node(node).id;

    core.is_host_memory_buffer_only = true;
    let (_, step) = core.evict_device_leaf(id, false).unwrap();
    assert_eq!(step.tracker[&FULL], 6);
    assert_eq!(core.evictable_size_(FULL), 0);
    core.sanity_check(&[], &[]);
}

#[test]
fn peel_randomized_prefix_and_ledger_invariants() {
    let mut tc = peel_core(3, 2, 3);
    let mut lcg: u64 = 0x2026_1125;
    let mut rand = move || {
        lcg = lcg
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (lcg >> 33) as usize
    };

    let mut keys: Vec<Vec<i64>> = Vec::new();
    for _ in 0..400 {
        if rand() % 10 < 6 {
            // Insert a key that shares prefixes with earlier ones.
            let len = 1 + rand() % 8;
            let key: Vec<i64> = (0..len).map(|i| ((rand() % 4) + i) as i64).collect();
            let value: Vec<i64> = key.iter().map(|k| k + 100).collect();
            tc.insert(&insert_params(&key, &value));
            keys.push(key);
        } else if tc.evictable_size_(FULL) > 0 {
            // Run a small eviction walk, peeling as it goes.
            let budget = 1 + rand() % 4;
            tc.evict_device_start(FULL, budget);
            let mut freed = 0;
            while freed < budget {
                let (candidate, _) = tc.evict_device_next_node(FULL, &HashMap::new());
                let Some(victim) = candidate else {
                    break;
                };
                let victim_len = tc
                    .arena
                    .node(tc.arena.resolve(victim).expect("live test node"))
                    .key
                    .atom_len();
                let (_, step) = tc.evict_device_leaf(victim, false).unwrap();
                let step_freed = step.tracker[&FULL];
                freed += step_freed;
                // Each step either peels (bounded by peel_xmax) or whole-drops
                // a leaf too small to peel (lmin / fragment-rule fallback),
                // freeing exactly the victim's length by design.
                assert!(step_freed == victim_len || step_freed <= 3);
            }
            tc.evict_device_end(FULL);
        }
        tc.sanity_check(&[], &[]);
    }

    // Every surviving prefix match stays internally consistent: the device
    // indices cover exactly the reported hit length.
    for key in keys.iter().step_by(7) {
        let result = tc.match_prefix(&match_params(key));
        let indices = matched_device_indices(&tc, &result);
        assert_eq!(indices.numel(), result.full_kv_hit_length);
    }
    tc.sanity_check(&[], &[]);
}

// ==== Peel × multi-component coverage (MLA/DSA rides FULL; SWA/Mamba hybrids) ====
//
// The peel unit tests above run [FULL]-only cores, and the SWA/Mamba
// randomized sequences run with peel disabled (default peel_xmax = 0). These
// tests close that gap: hybrid component sets with peel knobs active, driven
// through the same randomized op sequence with an unbounded eviction budget so
// every evictable leaf passes through evict_device_leaf (and thus peel)
// between sanity checks.

fn run_peel_random_op_sequence(mut tc: UnifiedTreeCore<Vec<i64>>, page: usize, mamba: bool) {
    let cts: Vec<ComponentType> = tc.components.iter().map(|c| c.component_type()).collect();
    let mut rng = 0x0DDBA11BAB1E5C0Du64;
    let mut kv_next = 1000i64;
    let mut mamba_next = 1i64;
    for step in 0..600 {
        let depth = page * (1 + (xorshift64(&mut rng) % 4) as usize);
        let key: Vec<i64> = (0..depth)
            .map(|_| 1 + (xorshift64(&mut rng) % 5) as i64)
            .collect();
        match xorshift64(&mut rng) % 4 {
            0 => {
                tc.insert(&sequence_insert_params(
                    &key,
                    0,
                    &mut kv_next,
                    &mut mamba_next,
                    mamba,
                ));
            }
            1 => {
                let first = tc.match_prefix(&match_params(&key)).device_prefix_len;
                let second = tc.match_prefix(&match_params(&key)).device_prefix_len;
                assert_eq!(first, second);
            }
            2 => {
                let anchor = tc.match_prefix(&match_params(&key)).best_match_node_id;
                let lock = tc
                    .inc_lock_ref(anchor, ComponentSet::EMPTY)
                    .expect("live match anchor");
                let params = lock.to_dec_params();
                tc.dec_lock_ref(anchor, &params, /* skip_swa = */ false)
                    .expect("live match anchor");
            }
            _ => {
                let matched = tc.match_prefix(&match_params(&key));
                let anchor = matched.best_match_node_id;
                let matched_len = matched.device_prefix_len;
                let lock = tc
                    .inc_lock_ref(anchor, ComponentSet::EMPTY)
                    .expect("live match anchor");
                tc.insert(&sequence_insert_params(
                    &key,
                    matched_len,
                    &mut kv_next,
                    &mut mamba_next,
                    mamba,
                ));
                let params = lock.to_dec_params();
                tc.dec_lock_ref(anchor, &params, /* skip_swa = */ false)
                    .expect("live match anchor");
            }
        }
        if step % 8 == 7 {
            for &ct in &cts {
                let mut tracker: HashMap<ComponentType, usize> =
                    cts.iter().map(|&c| (c, 0)).collect();
                let mut device_frees = HashMap::new();
                let mut host_frees = HashMap::new();
                tc.evict_device_start(ct, /* request_cnt = */ 1_000_000);
                loop {
                    let (next, step_result) = tc.evict_device_next_node(ct, &tracker);
                    accumulate_step(
                        step_result,
                        &mut tracker,
                        &mut device_frees,
                        &mut host_frees,
                    );
                    let Some(leaf) = next else { break };
                    let (_, evict_result) = tc
                        .evict_device_leaf(leaf, /* is_write_back = */ false)
                        .expect("live eviction candidate");
                    accumulate_step(
                        evict_result,
                        &mut tracker,
                        &mut device_frees,
                        &mut host_frees,
                    );
                }
                tc.evict_device_end(ct);
            }
        }
        tc.sanity_check(&[], &[]);
    }
}

#[test]
fn random_op_sequence_holds_on_a_peeled_paged_swa_core() {
    let tc = UnifiedTreeCore::<Vec<i64>>::new(
        CacheInitParams {
            page_size: 2,
            swa_sliding_window_size: Some(8),
            peel_xmax: 4,
            peel_ymin: 2,
            peel_lmin: 4,
            ..CacheInitParams::default()
        },
        vec![FULL, SWA],
    );
    run_peel_random_op_sequence(tc, 2, /* mamba = */ false);
}

#[test]
fn random_op_sequence_holds_on_a_peeled_mamba_core() {
    let tc = UnifiedTreeCore::<Vec<i64>>::new(
        CacheInitParams {
            page_size: 1,
            mamba_cache_chunk_size: Some(256),
            peel_xmax: 3,
            peel_ymin: 1,
            peel_lmin: 3,
            ..CacheInitParams::default()
        },
        vec![FULL, MAMBA],
    );
    run_peel_random_op_sequence(tc, 1, /* mamba = */ true);
}

#[test]
fn random_op_sequence_holds_on_a_peeled_swa_mamba_core() {
    let tc = UnifiedTreeCore::<Vec<i64>>::new(
        CacheInitParams {
            page_size: 1,
            swa_sliding_window_size: Some(8),
            mamba_cache_chunk_size: Some(256),
            peel_xmax: 3,
            peel_ymin: 1,
            peel_lmin: 3,
            ..CacheInitParams::default()
        },
        vec![FULL, SWA, MAMBA],
    );
    run_peel_random_op_sequence(tc, 1, /* mamba = */ true);
}

#[test]
fn peel_on_mamba_hybrid_keeps_head_full_kv_and_strips_head_mamba() {
    let mut tc = UnifiedTreeCore::<Vec<i64>>::new(
        CacheInitParams {
            page_size: 1,
            // Small chunk so the checkpoint grid (lcm(2, 1) = 2) divides the
            // kept head and the mamba branching point is visible.
            mamba_cache_chunk_size: Some(2),
            peel_xmax: 2,
            peel_ymin: 2,
            peel_lmin: 4,
            ..CacheInitParams::default()
        },
        vec![FULL, MAMBA],
    );
    let key: Vec<i64> = vec![1, 2, 3, 4, 5, 6];
    let mut kv_next = 100i64;
    let mut mamba_next = 1i64;
    tc.insert(&sequence_insert_params(
        &key,
        0,
        &mut kv_next,
        &mut mamba_next,
        true,
    ));
    let leaf = tc.match_prefix(&match_params(&key)).best_match_node_id;

    // The leaf holds both a FULL value and a MAMBA state before the peel.
    let (_, step) = tc.evict_device_leaf(leaf, false).unwrap();
    // Peel released only the tail's 2 FULL tokens.
    assert_eq!(step.tracker[&FULL], 2);
    assert_eq!(tc.evictable_size_(FULL), 4);

    // The all-component prefix breaks at the head: mamba is leaf-only and a
    // split cannot derive a mid-key recurrent state, so no mamba value
    // anchors the head and the hybrid match yields no all-device prefix.
    let result = tc.match_prefix(&match_params(&vec![1, 2, 3, 4]));
    assert_eq!(result.device_prefix_len, 0);
    // The FULL-KV hit still spans the kept head's KV...
    assert_eq!(result.full_kv_hit_length, 4);
    // ...and the mamba component reports a checkpoint-grid-aligned branching
    // point there: the request reuses the head's FULL KV while recomputing
    // the mamba state from its latest anchor.
    assert_eq!(result.mamba_branching_seqlen, Some(4));

    // ...and, per the leaf-only mamba contract, the internal head carries no
    // mamba device value (the split strips it; the tail's state was freed with
    // the tail).
    let head = tc
        .arena
        .resolve(result.last_device_node_id)
        .expect("live head node");
    assert!(!tc.arena.node(head).has_device_value(MAMBA));

    tc.sanity_check(&[], &[]);
}

// ==== Peel x joint Full/SWA eviction walk ====
//
// The joint walk re-admits a FULL victim's parent through last_full_parent.
// Peeling splits the victim, so the node that becomes the D-leaf once the
// tail is gone is the fresh head, not the pre-split parent; peel_split_
// must transfer the cursor or the joint heap dries up with the head still
// resident (the same stranding the per-component walk cursors guard
// against). The leaf also carries a live SWA window (insert alone never
// stores one), so the walk's SWA side runs for real: victims follow the
// canonical strip sequence (evict_device_next_node(SWA) request ->
// finish_swa_state_eviction), the peel splits redistribute the SWA window
// across head and tail, and the per-component SWA cursor re-admits the
// fragments. The walk must drain both sides completely.

#[test]
fn joint_walk_drains_peeled_leaves_and_re_admits_the_head() {
    let mut tc = UnifiedTreeCore::<Vec<i64>>::new(
        CacheInitParams {
            page_size: 1,
            swa_sliding_window_size: Some(8),
            joint_lru: true,
            peel_xmax: 2,
            peel_ymin: 2,
            peel_lmin: 4,
            ..CacheInitParams::default()
        },
        vec![FULL, SWA],
    );
    let key: Vec<i64> = vec![1, 2, 3, 4, 5, 6];
    let mut kv_next = 100i64;
    let mut mamba_next = 1i64;
    // One insert; the leaf comes from its return value — a match walk cannot
    // reach the leaf, because with no SWA value in the tree yet the SWA
    // validator stops every match at the root.
    let leaf = tc
        .insert(&sequence_insert_params(
            &key,
            0,
            &mut kv_next,
            &mut mamba_next,
            false,
        ))
        .last_device_node_id
        .expect("inserted device node");
    assert_eq!(tc.evictable_size_(FULL), 6);
    let idx = tc.arena.resolve(leaf).expect("live leaf node");
    // Give the leaf a live SWA device value (only set_component_device_value
    // stores one; insert never does).
    let len = tc.arena.node(idx).key.atom_len();
    tc.set_component_device_value(
        tc.arena.node(idx).id,
        SWA,
        Tensor::from_slice(&vec![0i64; len]),
    )
    .expect("live test node");

    tc.start_joint_eviction();
    let mut freed = 0usize;
    while let Some((component, victim)) = tc.next_joint_eviction_victim() {
        if component == FULL {
            let (_, step) = tc.evict_device_leaf(victim, false).unwrap();
            freed += step.tracker.get(&FULL).copied().unwrap_or(0);
        } else {
            // Canonical SWA strip: request the pending internal backup (this
            // advances the SWA walk and re-admits split fragments), then
            // finish whatever node it reports.
            let (_, step) = tc.evict_device_next_node(SWA, &HashMap::new());
            if let Some(pending) = step.swa_backup_node_id {
                tc.finish_swa_state_eviction(pending);
            }
        }
    }
    tc.end_joint_eviction();

    // Every FULL token left the device through the joint walk, heads
    // included: 6 = 2 (first cut's tail) + 2 (second cut's tail) + 2
    // (sub-lmin head, whole-evicted).
    assert_eq!(freed, 6);
    assert_eq!(tc.evictable_size_(FULL), 0);
    // The SWA side drained too: no device window entries survive.
    assert!(tc.device_lru_list(SWA).get_lru_no_lock(&tc.arena).is_none());
    tc.sanity_check(&[], &[]);
}
