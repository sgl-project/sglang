use super::*;
use crate::cache_action::{BackupKV, FreeComponentHostSlot, MambaEvictExcessPathStates};
use crate::components::{ComponentSet, FULL, MAMBA, SWA};
use crate::test_utils::{accumulate_step, action_kinds, expect_action};
use crate::unified_lru_list::UnifiedLRUList;
use crate::unified_tree_core::InsertParams;

fn mamba_core(page_size: usize) -> UnifiedTreeCore<Vec<i64>> {
    mamba_core_with_chunk(page_size, /* chunk = */ 256)
}

fn mamba_core_with_cap(cap: usize) -> UnifiedTreeCore<Vec<i64>> {
    UnifiedTreeCore::new(
        CacheInitParams {
            page_size: 1,
            mamba_cache_chunk_size: Some(256),
            mamba_max_states_per_path: Some(cap),
            ..CacheInitParams::default()
        },
        vec![FULL, MAMBA],
    )
}

fn mamba_core_with_chunk(page_size: usize, chunk: usize) -> UnifiedTreeCore<Vec<i64>> {
    UnifiedTreeCore::new(
        CacheInitParams {
            page_size,
            mamba_cache_chunk_size: Some(chunk),
            ..CacheInitParams::default()
        },
        vec![FULL, MAMBA],
    )
}

fn hybrid_lock_core() -> (UnifiedTreeCore<Vec<i64>>, NodeIdx_, NodeIdx_) {
    let mut tc = UnifiedTreeCore::new(
        CacheInitParams {
            page_size: 1,
            swa_sliding_window_size: Some(2),
            mamba_cache_chunk_size: Some(256),
            ..CacheInitParams::default()
        },
        vec![FULL, SWA, MAMBA],
    );
    let [parent, leaf] = chain::<2>(&mut tc);
    for (node, full_slot, swa_slot, mamba_slot) in [(parent, 10, 20, 30), (leaf, 11, 21, 31)] {
        tc.arena
            .set_device_value(node, FULL, Tensor::from_slice(&[full_slot]));
        tc.set_component_device_value(tc.arena.node(node).id, SWA, Tensor::from_slice(&[swa_slot]))
            .expect("live test node");
        set_mamba_device(&mut tc, node, mamba_slot);
        tc.update_evictable_leaf_sets_(node);
    }
    tc.component_state_mut(FULL).evictable_size = 2;
    (tc, parent, leaf)
}

fn insert_params_mamba<'k>(
    key: &'k Vec<i64>,
    value: &[i64],
    mamba_slot: Option<i64>,
) -> InsertParams<'k, Vec<i64>> {
    InsertParams {
        rotation_base: None,
        key,
        namespace: Default::default(),
        value: Tensor::from_slice(value),
        mamba_value: mamba_slot.map(|slot| Tensor::from_slice(&[slot])),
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

fn match_params(key: &Vec<i64>) -> MatchPrefixParams<'_, Vec<i64>> {
    MatchPrefixParams {
        key,
        namespace: Default::default(),
    }
}

// A two-node arena-built path: A[1,2] and B[3,4], both with FULL device
// values; mamba data is seeded by the caller.
fn two_node_path(tc: &mut UnifiedTreeCore<Vec<i64>>) -> (NodeIdx_, NodeIdx_) {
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
        .set_device_value(a, FULL, Tensor::from_slice(&[10i64, 11]));
    let b = tc
        .arena
        .alloc_child(
            a,
            /* key = */ vec![3, 4],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    tc.arena
        .set_device_value(b, FULL, Tensor::from_slice(&[12i64, 13]));
    (a, b)
}

fn mamba_component() -> MambaComponent {
    MambaComponent::new(&CacheInitParams {
        mamba_cache_chunk_size: Some(256),
        ..CacheInitParams::default()
    })
}

// A chain of single-atom children under the default root; returns the node ids.
fn chain<const N: usize>(tc: &mut UnifiedTreeCore<Vec<i64>>) -> [NodeIdx_; N] {
    let mut parent = tc.arena.root();
    let mut nodes = [NodeIdx_(0); N];
    for (i, node) in nodes.iter_mut().enumerate() {
        let id = tc
            .arena
            .alloc_child(
                parent,
                /* key = */ vec![i as i64 + 1],
                /* priority = */ 0,
                /* extra_key = */ None,
            )
            .unwrap();
        *node = id;
        parent = id;
    }
    nodes
}

// Seed a one-slot mamba device value with its LRU and size bookkeeping.
fn set_mamba_device(tc: &mut UnifiedTreeCore<Vec<i64>>, node: NodeIdx_, slot: i64) {
    tc.arena
        .set_device_value(node, MAMBA, Tensor::from_slice(&[slot]));
    tc.device_lru_list_mut(MAMBA).insert_mru(node);
    tc.inc_evictable_size(MAMBA, 1);
}

fn set_mamba_host(tc: &mut UnifiedTreeCore<Vec<i64>>, node: NodeIdx_, slot: i64) {
    tc.arena
        .set_host_value(node, MAMBA, Tensor::from_slice(&[slot]));
}

fn set_full_host(tc: &mut UnifiedTreeCore<Vec<i64>>, node: NodeIdx_, slot: i64) {
    tc.arena
        .set_host_value(node, FULL, Tensor::from_slice(&[slot]));
}

fn lru_order(lru: &UnifiedLRUList) -> Vec<NodeIdx_> {
    lru.iter().collect()
}

#[test]
#[should_panic(expected = "get_or_fill_uuid is unsupported for state slots")]
fn get_or_fill_uuid_rejects_mamba() {
    let mut tc = mamba_core(/* page_size = */ 1);
    let [node] = chain::<1>(&mut tc);
    mamba_component().get_or_fill_uuid(&mut tc, node, /* host = */ false);
}

#[test]
fn node_has_component_data_reads_each_layer() {
    let mut tc = mamba_core(/* page_size = */ 1);
    let [a] = chain::<1>(&mut tc);
    let mamba = mamba_component();
    assert!(!crate::components::node_has_component_data(
        &tc.arena,
        a,
        MAMBA,
        EvictLayer::Device
    ));
    assert!(!crate::components::node_has_component_data(
        &tc.arena,
        a,
        MAMBA,
        EvictLayer::Host
    ));
    set_mamba_device(&mut tc, a, 7);
    set_mamba_host(&mut tc, a, 8);
    assert!(crate::components::node_has_component_data(
        &tc.arena,
        a,
        MAMBA,
        EvictLayer::Device
    ));
    assert!(crate::components::node_has_component_data(
        &tc.arena,
        a,
        MAMBA,
        EvictLayer::Host
    ));
}

#[test]
fn refresh_lru_walkdown_is_a_no_op() {
    let mut tc = mamba_core(/* page_size = */ 1);
    let [a, b] = chain::<2>(&mut tc);
    set_mamba_device(&mut tc, a, 7);
    set_mamba_device(&mut tc, b, 8);
    let mamba = mamba_component();
    // The walk never reorders mamba states; commit and match own the stamps.
    mamba.refresh_lru(&mut tc, LRURefreshPhase::Walkdown, a);
    assert_eq!(lru_order(tc.device_lru_list(MAMBA)), vec![b, a]);
}

#[test]
fn refresh_lru_match_end_touches_only_the_matched_node() {
    let mut tc = mamba_core(/* page_size = */ 1);
    let [a, b, c] = chain::<3>(&mut tc);
    set_mamba_device(&mut tc, c, 9);
    set_mamba_device(&mut tc, b, 8);
    set_mamba_device(&mut tc, a, 7);
    let mamba = mamba_component();
    // Only the consumed state re-ranks; its valued ancestors stay put.
    mamba.refresh_lru(&mut tc, LRURefreshPhase::MatchEnd, c);
    assert_eq!(lru_order(tc.device_lru_list(MAMBA)), vec![c, a, b]);
}

#[test]
fn refresh_lru_insert_end_is_a_noop() {
    let mut tc = mamba_core(/* page_size = */ 1);
    let [a, b] = chain::<2>(&mut tc);
    set_mamba_device(&mut tc, a, 7);
    set_mamba_device(&mut tc, b, 8);
    mamba_component().refresh_lru(&mut tc, LRURefreshPhase::InsertEnd, a);
    assert_eq!(lru_order(tc.device_lru_list(MAMBA)), vec![b, a]);
}

#[test]
fn device_value_round_trips_through_the_component() {
    let mut tc = mamba_core(/* page_size = */ 1);
    let [a] = chain::<1>(&mut tc);
    let mamba = mamba_component();
    assert!(tc.arena.try_device_value(a, MAMBA).is_none());
    tc.set_component_device_value(tc.arena.node(a).id, MAMBA, Tensor::from_slice(&[42i64]))
        .expect("live test node");
    assert!(
        tc.arena
            .try_device_value(a, MAMBA)
            .unwrap()
            .equal(&Tensor::from_slice(&[42i64]))
    );
}

#[test]
fn match_validator_accepts_device_and_optionally_host() {
    let mut tc = mamba_core(/* page_size = */ 1);
    let [a, b, c] = chain::<3>(&mut tc);
    set_mamba_device(&mut tc, a, 7);
    set_mamba_host(&mut tc, b, 8);
    let mamba = mamba_component();
    let mut hicache = mamba.create_match_validator(&tc, /* match_device_only = */ false);
    assert!(hicache(&tc, a));
    assert!(hicache(&tc, b));
    assert!(!hicache(&tc, c));
    let mut device_only = mamba.create_match_validator(&tc, /* match_device_only = */ true);
    assert!(device_only(&tc, a));
    assert!(!device_only(&tc, b));
}

#[test]
fn split_keeps_mamba_data_on_the_leaf() {
    let mut tc = mamba_core(/* page_size = */ 1);
    let root = tc.arena.root();
    let leaf = tc
        .arena
        .alloc_child(
            root,
            /* key = */ vec![1, 2],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    tc.arena
        .set_device_value(leaf, FULL, Tensor::from_slice(&[10i64, 11]));
    tc.update_evictable_leaf_sets_(leaf);
    set_mamba_device(&mut tc, leaf, 7);
    let (new_parent, action) = tc.split_node_(leaf, /* split_len = */ 1);
    assert!(action.is_none());
    assert!(tc.arena.node(leaf).has_device_value(MAMBA));
    assert!(!tc.arena.node(new_parent).has_device_value(MAMBA));
    assert!(!tc.arena.node(new_parent).has_host_value(MAMBA));
}

#[test]
fn device_lock_moves_the_slot_between_evictable_and_protected_once() {
    let mut tc = mamba_core(/* page_size = */ 1);
    let [a] = chain::<1>(&mut tc);
    set_mamba_device(&mut tc, a, 7);
    let mamba = mamba_component();
    let result = mamba.acquire_component_lock(
        &mut tc,
        a,
        IncLockRefResult::default(),
        /* lock_host = */ false,
    );
    assert_eq!(tc.evictable_size_(MAMBA), 0);
    assert_eq!(tc.protected_size_(MAMBA), 1);
    mamba.acquire_component_lock(
        &mut tc,
        a,
        IncLockRefResult::default(),
        /* lock_host = */ false,
    );
    assert_eq!(tc.protected_size_(MAMBA), 1);
    assert_eq!(tc.arena.node(a).device_lock_ref(MAMBA), 2);
    mamba.release_component_lock(
        &mut tc,
        a,
        &DecLockRefParams::default(),
        /* lock_host = */ false,
    );
    assert_eq!(tc.protected_size_(MAMBA), 1);
    mamba.release_component_lock(
        &mut tc,
        a,
        &DecLockRefParams::default(),
        /* lock_host = */ false,
    );
    assert_eq!(tc.evictable_size_(MAMBA), 1);
    assert_eq!(tc.protected_size_(MAMBA), 0);
    assert_eq!(tc.arena.node(a).device_lock_ref(MAMBA), 0);
}

#[test]
fn lock_without_mamba_records_the_receipt_and_leaves_mamba_evictable() {
    let (mut tc, parent, leaf) = hybrid_lock_core();
    let leaf_handle = tc.arena.node(leaf).id;

    let result = tc
        .inc_lock_ref(leaf_handle, ComponentSet::of(MAMBA))
        .expect("live test node");

    assert!(result.skipped_lock_components.contains(MAMBA));
    assert_eq!(tc.arena.node(parent).device_lock_ref(MAMBA), 0);
    assert_eq!(tc.arena.node(leaf).device_lock_ref(MAMBA), 0);
    assert_eq!(tc.evictable_size_(MAMBA), 2);
    assert_eq!(tc.protected_size_(MAMBA), 0);
    assert_eq!(tc.arena.node(parent).device_lock_ref(FULL), 1);
    assert_eq!(tc.arena.node(leaf).device_lock_ref(FULL), 1);

    // The receipt replays exactly what was taken: FULL only.
    let params = result.to_dec_params();
    tc.dec_lock_ref(leaf_handle, &params, /* skip_swa = */ false)
        .expect("live test node");
    assert_eq!(tc.arena.node(parent).device_lock_ref(FULL), 0);
    assert_eq!(tc.arena.node(leaf).device_lock_ref(FULL), 0);
    assert_eq!(tc.evictable_size_(MAMBA), 2);
    assert_eq!(tc.protected_size_(MAMBA), 0);
}

#[test]
fn swa_only_release_spares_another_holders_mamba_lock() {
    let (mut tc, _parent, leaf) = hybrid_lock_core();
    let leaf_handle = tc.arena.node(leaf).id;
    let owner = tc
        .inc_lock_ref(leaf_handle, ComponentSet::EMPTY)
        .expect("live test node");
    let holder = tc
        .inc_lock_ref(leaf_handle, ComponentSet::of(MAMBA))
        .expect("live test node");
    assert!(!owner.skipped_lock_components.contains(MAMBA));
    assert!(holder.skipped_lock_components.contains(MAMBA));
    assert_eq!(tc.arena.node(leaf).device_lock_ref(MAMBA), 1);

    // The holder's early SWA release must not drop the owner's mamba lock.
    let holder_params = holder.to_dec_params();
    let mut device_frees = HashMap::new();
    let mut host_frees = HashMap::new();
    tc.dec_swa_lock_only(
        leaf_handle,
        &holder_params,
        &mut device_frees,
        &mut host_frees,
        &mut Vec::new(),
    )
    .expect("live test node");

    assert!(device_frees.is_empty());
    assert!(host_frees.is_empty());
    assert_eq!(tc.arena.node(leaf).device_lock_ref(MAMBA), 1);
    assert_eq!(tc.protected_size_(MAMBA), 1);

    tc.dec_lock_ref(leaf_handle, &holder_params, /* skip_swa = */ true)
        .expect("live test node");
    assert_eq!(tc.arena.node(leaf).device_lock_ref(MAMBA), 1);
    let owner_params = owner.to_dec_params();
    tc.dec_lock_ref(leaf_handle, &owner_params, /* skip_swa = */ false)
        .expect("live test node");
    assert_eq!(tc.arena.node(leaf).device_lock_ref(MAMBA), 0);
    assert_eq!(tc.protected_size_(MAMBA), 0);
}

#[test]
fn tombstone_lock_is_counted_with_no_ledger_move() {
    let mut tc = mamba_core(/* page_size = */ 1);
    let [a] = chain::<1>(&mut tc);
    let mamba = mamba_component();
    let result = mamba.acquire_component_lock(
        &mut tc,
        a,
        IncLockRefResult::default(),
        /* lock_host = */ false,
    );
    assert_eq!(tc.arena.node(a).device_lock_ref(MAMBA), 1);
    assert_eq!(tc.evictable_size_(MAMBA), 0);
    assert_eq!(tc.protected_size_(MAMBA), 0);
    // The paired release decrements the counted tombstone, ledger untouched.
    let params = DecLockRefParams {
        skipped_lock_components: result.skipped_lock_components,
        ..DecLockRefParams::default()
    };
    mamba.release_component_lock(&mut tc, a, &params, /* lock_host = */ false);
    assert_eq!(tc.arena.node(a).device_lock_ref(MAMBA), 0);
    assert_eq!(tc.evictable_size_(MAMBA), 0);
}

#[test]
fn root_locks_are_noops() {
    let mut tc = mamba_core(/* page_size = */ 1);
    let root = tc.arena.root();
    let mamba = mamba_component();
    let result = mamba.acquire_component_lock(
        &mut tc,
        root,
        IncLockRefResult::default(),
        /* lock_host = */ false,
    );
    mamba.release_component_lock(
        &mut tc,
        root,
        &DecLockRefParams::default(),
        /* lock_host = */ false,
    );
    assert_eq!(tc.evictable_size_(MAMBA), 0);
}

#[test]
fn host_lock_detaches_and_reattaches_the_host_lru() {
    let mut tc = mamba_core(/* page_size = */ 1);
    let [a] = chain::<1>(&mut tc);
    set_mamba_host(&mut tc, a, 8);
    tc.host_lru_list_mut(MAMBA).insert_mru(a);
    let mamba = mamba_component();
    mamba.acquire_component_lock(
        &mut tc,
        a,
        IncLockRefResult::default(),
        /* lock_host = */ true,
    );
    assert!(!tc.host_lru_list(MAMBA).in_list(Some(a)));
    assert_eq!(tc.arena.node(a).host_lock_ref(MAMBA), 1);
    mamba.release_component_lock(
        &mut tc,
        a,
        &DecLockRefParams::default(),
        /* lock_host = */ true,
    );
    assert!(tc.host_lru_list(MAMBA).in_list(Some(a)));
    assert_eq!(tc.arena.node(a).host_lock_ref(MAMBA), 0);
}

#[test]
fn host_unlock_skips_the_lru_for_device_backed_nodes() {
    let mut tc = mamba_core(/* page_size = */ 1);
    let [a] = chain::<1>(&mut tc);
    set_mamba_host(&mut tc, a, 8);
    set_mamba_device(&mut tc, a, 7);
    let mamba = mamba_component();
    mamba.acquire_component_lock(
        &mut tc,
        a,
        IncLockRefResult::default(),
        /* lock_host = */ true,
    );
    mamba.release_component_lock(
        &mut tc,
        a,
        &DecLockRefParams::default(),
        /* lock_host = */ true,
    );
    assert!(!tc.host_lru_list(MAMBA).in_list(Some(a)));
}

#[test]
fn eviction_priority_is_the_lowest_tier_everywhere() {
    let mamba = mamba_component();
    assert_eq!(
        TreeComponent::<Vec<i64>>::eviction_priority(&mamba, /* is_leaf = */ true),
        0
    );
    assert_eq!(
        TreeComponent::<Vec<i64>>::eviction_priority(&mamba, /* is_leaf = */ false),
        0
    );
}

#[test]
fn insert_attaches_the_donated_slot_to_the_new_leaf() {
    let mut tc = mamba_core(/* page_size = */ 1);
    let result = tc.insert(&insert_params_mamba(&vec![1, 2], &[10, 11], Some(7)));
    assert!(!result.mamba_exist);
    let leaf = tc
        .match_prefix(&match_params(&vec![1, 2]))
        .best_match_node_id;
    assert!(
        tc.arena
            .node(tc.arena.resolve(leaf).expect("live test node"))
            .try_device_value(MAMBA)
            .unwrap()
            .equal(&Tensor::from_slice(&[7i64]))
    );
    assert!(
        tc.device_lru_list(MAMBA)
            .in_list(Some(tc.arena.resolve(leaf).expect("live test node")))
    );
    assert_eq!(tc.evictable_size_(MAMBA), 1);
}

#[test]
fn reinsert_keeps_the_existing_slot_and_flags_the_caller() {
    let mut tc = mamba_core(/* page_size = */ 1);
    tc.insert(&insert_params_mamba(&vec![1, 2], &[10, 11], Some(7)));
    let result = tc.insert(&insert_params_mamba(&vec![1, 2], &[10, 11], Some(8)));
    assert!(result.mamba_exist);
    assert_eq!(tc.evictable_size_(MAMBA), 1);
    let leaf = tc
        .match_prefix(&match_params(&vec![1, 2]))
        .best_match_node_id;
    // The original slot stays; the caller frees the unused donated one.
    assert!(
        tc.arena
            .node(tc.arena.resolve(leaf).expect("live test node"))
            .try_device_value(MAMBA)
            .unwrap()
            .equal(&Tensor::from_slice(&[7i64]))
    );
}

#[test]
fn reinsert_full_backed_target_schedules_mamba_only_backup() {
    let mut tc = mamba_core(/* page_size = */ 1);
    tc.set_hicache_enabled();
    let key = vec![1, 2];
    tc.insert(&insert_params_mamba(&key, &[10, 11], Some(7)));
    let leaf = tc.match_prefix(&match_params(&key)).best_match_node_id;
    tc.commit_backup(leaf, Tensor::from_slice(&[100i64, 101]), HashMap::new())
        .expect("live test node");

    let result = tc.insert(&insert_params_mamba(&key, &[20, 21], Some(8)));
    let backups = result
        .cache_actions
        .iter()
        .filter_map(|action| action.as_any().downcast_ref::<BackupKV>())
        .collect::<Vec<_>>();
    assert_eq!(backups.len(), 1);
    assert_eq!(backups[0].node_ids, vec![leaf]);

    let (full_device_indices, comp_xfers) = tc.build_backup_spec(leaf).expect("live test node");
    assert_eq!(full_device_indices.numel(), 0);
    let mamba_xfers = &comp_xfers[&MAMBA];
    assert_eq!(mamba_xfers.len(), 1);
    assert!(
        mamba_xfers[0]
            .device_indices
            .as_ref()
            .unwrap()
            .equal(&Tensor::from_slice(&[7i64]))
    );

    tc.mark_write_through_pending(vec![leaf], /* ack_id = */ leaf)
        .expect("live test node");
    let pending = tc.insert(&insert_params_mamba(&key, &[30, 31], Some(9)));
    assert!(
        !pending
            .cache_actions
            .iter()
            .any(|action| action.as_any().is::<BackupKV>())
    );
}

#[test]
fn write_back_reinsert_defers_the_mamba_backup_to_eviction() {
    let mut tc = mamba_core(/* page_size = */ 1);
    tc.set_hicache_enabled();
    tc.is_write_back = true;
    let key = vec![1, 2];
    tc.insert(&insert_params_mamba(&key, &[10, 11], Some(7)));
    let leaf = tc.match_prefix(&match_params(&key)).best_match_node_id;
    tc.commit_backup(leaf, Tensor::from_slice(&[100i64, 101]), HashMap::new())
        .expect("live test node");

    let result = tc.insert(&insert_params_mamba(&key, &[20, 21], Some(8)));
    assert!(
        !result
            .cache_actions
            .iter()
            .any(|action| action.as_any().is::<BackupKV>())
    );
}

#[test]
fn tombstone_refill_moves_the_node_from_host_to_device_lru() {
    let mut tc = mamba_core(/* page_size = */ 1);
    let [a] = chain::<1>(&mut tc);
    set_mamba_host(&mut tc, a, 8);
    tc.host_lru_list_mut(MAMBA).insert_mru(a);
    let mut result = InsertResult::default();
    let mamba_value = Tensor::from_slice(&[9i64]);
    mamba_component().commit_insert_component_data(
        &mut tc,
        a,
        /* is_new_leaf = */ false,
        &InsertCommitParams {
            aligned_key_len: 1,
            swa_evicted_seqlen: 0,
            swa_branching_seqlen: None,
            mamba_value: Some(&mamba_value),
            mamba_host_value: None,
            allow_missing_mamba: false,
        },
        &mut result,
        &mut Vec::new(),
    );
    assert!(!result.mamba_exist);
    assert!(
        tc.arena
            .node(a)
            .try_device_value(MAMBA)
            .unwrap()
            .equal(&Tensor::from_slice(&[9i64]))
    );
    assert!(!tc.host_lru_list(MAMBA).in_list(Some(a)));
    assert!(tc.device_lru_list(MAMBA).in_list(Some(a)));
    assert_eq!(tc.evictable_size_(MAMBA), 1);
}

#[test]
#[should_panic(expected = "requires a donated mamba_value")]
fn insert_without_a_mamba_value_panics() {
    let mut tc = mamba_core(/* page_size = */ 1);
    tc.insert(&insert_params_mamba(&vec![1], &[10], None));
}

#[test]
fn missing_mamba_insert_keeps_the_existing_checkpoint_when_allowed() {
    let mut tc = mamba_core(/* page_size = */ 1);
    tc.set_hicache_enabled();
    let key = vec![1, 2];
    let mut params = insert_params_mamba(&key, &[10, 11], None);
    params.mamba_host_value = Some(Tensor::from_slice(&[42i64]));
    tc.insert(&params);

    let mut repeat = insert_params_mamba(&key, &[10, 11], None);
    repeat.allow_missing_mamba = true;
    let result = tc.insert(&repeat);
    assert!(result.mamba_exist);
    let leaf = tc
        .arena
        .resolve(result.last_device_node_id.expect("inserted leaf"))
        .expect("live leaf");
    assert!(
        tc.arena
            .node(leaf)
            .try_host_value(MAMBA)
            .expect("host checkpoint")
            .equal(&Tensor::from_slice(&[42i64]))
    );
}

#[test]
fn insert_host_only_checkpoint_keeps_no_gpu_slot() {
    let mut tc = mamba_core(/* page_size = */ 1);
    tc.set_hicache_enabled();
    let key = vec![1, 2];
    let mut params = insert_params_mamba(&key, &[10, 11], None);
    params.mamba_host_value = Some(Tensor::from_slice(&[42i64]));
    let result = tc.insert(&params);
    assert!(!result.mamba_exist);
    let leaf = tc
        .arena
        .resolve(result.last_device_node_id.expect("inserted leaf"))
        .expect("live leaf");
    assert!(tc.arena.node(leaf).try_device_value(MAMBA).is_none());
    assert!(
        tc.arena
            .node(leaf)
            .try_host_value(MAMBA)
            .expect("host checkpoint")
            .equal(&Tensor::from_slice(&[42i64]))
    );
    assert!(tc.host_lru_list(MAMBA).in_list(Some(leaf)));
    let matched = tc.match_prefix(&match_params(&key));
    assert_eq!(matched.best_match_node_id, tc.arena.node(leaf).id);
    assert_eq!(
        matched.last_device_node_id,
        tc.arena.node(tc.arena.root()).id
    );
    assert_eq!(matched.mamba_host_hit_length, 1);
}

#[test]
fn host_only_checkpoint_keeps_the_device_kv_prefix() {
    let mut tc = UnifiedTreeCore::new(
        CacheInitParams {
            page_size: 1,
            enable_hicache: true,
            mamba_cache_chunk_size: Some(1),
            mamba_host_only_checkpoint: true,
            ..CacheInitParams::default()
        },
        vec![FULL, MAMBA],
    );
    let key = vec![1, 2];
    let mut params = insert_params_mamba(&key, &[10, 11], None);
    params.mamba_host_value = Some(Tensor::from_slice(&[42i64]));
    tc.insert(&params);
    let matched = tc.match_prefix(&match_params(&key));
    let leaf = tc
        .arena
        .resolve(matched.last_device_node_id)
        .expect("device prefix leaf");
    assert_eq!(matched.best_match_node_id, tc.arena.node(leaf).id);
    assert_eq!(matched.device_prefix_len, key.len());
    assert!(tc.arena.node(leaf).try_device_value(MAMBA).is_none());
    assert!(tc.arena.node(leaf).has_host_value(MAMBA));
    assert!(matched.mamba_host_hit_length >= 1);
    tc.sanity_check(&[], &[]);
}

#[test]
fn host_only_checkpoint_counts_gpu_kv_in_front_and_host_kv_at_the_boundary() {
    // a is GPU Full with no mamba. b is the host checkpoint: Full was evicted
    // and backed up, mamba stays on host. The match stands on b, so a is a
    // device hit and b is a host hit. Nothing past b is included.
    let mut tc = UnifiedTreeCore::new(
        CacheInitParams {
            page_size: 1,
            enable_hicache: true,
            mamba_cache_chunk_size: Some(1),
            mamba_host_only_checkpoint: true,
            ..CacheInitParams::default()
        },
        vec![FULL, MAMBA],
    );
    let root = tc.arena.root();
    let a = tc
        .arena
        .alloc_child(root, vec![1, 2, 3], /* priority = */ 0, None)
        .unwrap();
    tc.arena
        .set_device_value(a, FULL, Tensor::from_slice(&[10i64, 11, 12]));
    let b = tc
        .arena
        .alloc_child(a, vec![4, 5], /* priority = */ 0, None)
        .unwrap();
    tc.arena
        .set_host_value(b, FULL, Tensor::from_slice(&[13i64, 14]));
    set_mamba_host(&mut tc, b, 8);
    tc.host_lru_list_mut(MAMBA).insert_mru(b);
    // Full KV past the checkpoint has no mamba state, so it stays outside the hit.
    let _c = tc
        .arena
        .alloc_child(b, vec![6, 7], /* priority = */ 0, None)
        .unwrap();
    tc.arena
        .set_host_value(_c, FULL, Tensor::from_slice(&[15i64, 16]));

    let matched = tc.match_prefix(&match_params(&vec![1, 2, 3, 4, 5, 6, 7]));
    assert_eq!(matched.best_match_node_id, tc.arena.node(b).id);
    assert_eq!(matched.last_device_node_id, tc.arena.node(a).id);
    assert_eq!(matched.device_prefix_len, 3);
    assert_eq!(matched.host_hit_length, 2);
    assert_eq!(matched.full_kv_hit_length, 7);
    assert!(tc.arena.node(b).try_device_value(MAMBA).is_none());
    assert!(tc.arena.node(a).try_device_value(MAMBA).is_none());
}

#[test]
fn match_reports_the_chunk_aligned_branching_seqlen() {
    let mut tc = mamba_core_with_chunk(/* page_size = */ 1, /* chunk = */ 3);
    let (a, _b) = two_node_path(&mut tc);
    set_mamba_device(&mut tc, a, 7);
    let result = tc.match_prefix(&match_params(&vec![1, 2, 3, 4]));
    // The walk covers 4 tokens past the mamba anchor; 4 aligns down to 3.
    assert_eq!(result.best_match_node_id, tc.arena.node(a).id);
    assert_eq!(result.mamba_branching_seqlen, Some(3));
    assert_eq!(result.mamba_host_hit_length, 0);
}

#[test]
fn branching_seqlen_uses_the_joint_chunk_and_tree_page_grid() {
    let mut tc = mamba_core_with_chunk(/* page_size = */ 3, /* chunk = */ 2);
    let root = tc.arena.root();
    let node = tc
        .arena
        .alloc_child(
            root,
            /* key = */ vec![1, 2, 3, 4, 5, 6, 7, 8, 9],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    tc.arena.set_device_value(
        node,
        FULL,
        Tensor::from_slice(&[10i64, 11, 12, 13, 14, 15, 16, 17, 18]),
    );

    let result = tc.match_prefix(&match_params(&vec![1, 2, 3, 4, 5, 6, 7, 8, 9]));

    assert_eq!(result.full_kv_hit_length, 9);
    // lcm(chunk=2, page=3) is 6; chunk-only alignment would incorrectly yield 8.
    assert_eq!(result.mamba_branching_seqlen, Some(6));
}

#[test]
fn short_walks_have_no_branching_seqlen() {
    let mut tc = mamba_core_with_chunk(/* page_size = */ 1, /* chunk = */ 8);
    let (a, _b) = two_node_path(&mut tc);
    set_mamba_device(&mut tc, a, 7);
    let result = tc.match_prefix(&match_params(&vec![1, 2, 3, 4]));
    // 4 walked tokens align down to zero at chunk 8.
    assert_eq!(result.mamba_branching_seqlen, None);
}

#[test]
fn matches_ending_on_the_mamba_anchor_have_no_branching_seqlen() {
    let mut tc = mamba_core_with_chunk(/* page_size = */ 1, /* chunk = */ 2);
    let (a, b) = two_node_path(&mut tc);
    set_mamba_device(&mut tc, a, 7);
    set_mamba_device(&mut tc, b, 9);
    let result = tc.match_prefix(&match_params(&vec![1, 2, 3, 4]));
    assert_eq!(result.best_match_node_id, tc.arena.node(b).id);
    assert_eq!(result.mamba_branching_seqlen, None);
}

#[test]
fn hicache_branching_seqlen_uses_the_full_kv_hit() {
    let mut tc = mamba_core_with_chunk(/* page_size = */ 1, /* chunk = */ 3);
    tc.set_hicache_enabled();
    let (a, _b) = two_node_path(&mut tc);
    set_mamba_device(&mut tc, a, 7);
    let result = tc.match_prefix(&match_params(&vec![1, 2, 3, 4]));
    // The full walk hit 4 tokens; chunk-3 alignment lands past the 2-token
    // mamba boundary, so the branch point fills even under HiCache.
    assert_eq!(result.full_kv_hit_length, 4);
    assert_eq!(result.mamba_branching_seqlen, Some(3));
}

#[test]
fn host_only_anchor_bumps_the_mamba_host_hit() {
    let mut tc = mamba_core(/* page_size = */ 1);
    tc.set_hicache_enabled();
    let (a, _b) = two_node_path(&mut tc);
    set_mamba_host(&mut tc, a, 8);
    let result = tc.match_prefix(&match_params(&vec![1, 2]));
    assert_eq!(result.best_match_node_id, tc.arena.node(a).id);
    assert_eq!(result.mamba_host_hit_length, 1);
}

#[test]
fn evict_component_device_frees_and_tombstones_the_slot() {
    let mut tc = mamba_core(/* page_size = */ 1);
    let [a] = chain::<1>(&mut tc);
    set_mamba_device(&mut tc, a, 7);
    let mut device_frees = HashMap::new();
    let mut host_frees = HashMap::new();
    let (freed, host_freed) = mamba_component().evict_component(
        &mut tc,
        a,
        &mut device_frees,
        &mut host_frees,
        &mut Vec::new(),
        EvictLayer::Device,
    );
    assert_eq!((freed, host_freed), (1, 0));
    assert!(!tc.arena.node(a).has_device_value(MAMBA));
    assert_eq!(tc.evictable_size_(MAMBA), 0);
    assert!(device_frees[&MAMBA][0].equal(&Tensor::from_slice(&[7i64])));
    assert!(host_frees.is_empty());
    // No host backup: the node does not enter the host LRU.
    assert!(!tc.host_lru_list(MAMBA).in_list(Some(a)));
}

#[test]
fn evict_component_device_moves_a_host_backed_node_into_the_host_lru() {
    let mut tc = mamba_core(/* page_size = */ 1);
    let [a] = chain::<1>(&mut tc);
    set_mamba_device(&mut tc, a, 7);
    set_mamba_host(&mut tc, a, 8);
    let mut device_frees = HashMap::new();
    let mut host_frees = HashMap::new();
    mamba_component().evict_component(
        &mut tc,
        a,
        &mut device_frees,
        &mut host_frees,
        &mut Vec::new(),
        EvictLayer::Device,
    );
    assert!(tc.arena.node(a).has_host_value(MAMBA));
    assert!(tc.host_lru_list(MAMBA).in_list(Some(a)));
}

#[test]
fn evict_component_host_frees_and_leaves_the_host_lru() {
    let mut tc = mamba_core(/* page_size = */ 1);
    let [a] = chain::<1>(&mut tc);
    set_mamba_host(&mut tc, a, 8);
    tc.host_lru_list_mut(MAMBA).insert_mru(a);
    let mut device_frees = HashMap::new();
    let mut host_frees = HashMap::new();
    let (freed, host_freed) = mamba_component().evict_component(
        &mut tc,
        a,
        &mut device_frees,
        &mut host_frees,
        &mut Vec::new(),
        EvictLayer::Host,
    );
    assert_eq!((freed, host_freed), (0, 1));
    assert!(!tc.arena.node(a).has_host_value(MAMBA));
    assert!(!tc.host_lru_list(MAMBA).in_list(Some(a)));
    assert!(host_frees[&MAMBA][0].equal(&Tensor::from_slice(&[8i64])));
}

#[test]
fn evict_component_all_frees_both_tiers_without_the_host_lru() {
    let mut tc = mamba_core(/* page_size = */ 1);
    let [a] = chain::<1>(&mut tc);
    set_mamba_device(&mut tc, a, 7);
    set_mamba_host(&mut tc, a, 8);
    let mut device_frees = HashMap::new();
    let mut host_frees = HashMap::new();
    let (freed, host_freed) = mamba_component().evict_component(
        &mut tc,
        a,
        &mut device_frees,
        &mut host_frees,
        &mut Vec::new(),
        EvictLayer::All,
    );
    assert_eq!((freed, host_freed), (1, 1));
    assert!(!tc.arena.node(a).has_device_value(MAMBA));
    assert!(!tc.arena.node(a).has_host_value(MAMBA));
    // ALL means the node dies: it must not re-enter the host LRU.
    assert!(!tc.host_lru_list(MAMBA).in_list(Some(a)));
}

fn state_cost_core() -> UnifiedTreeCore<Vec<i64>> {
    UnifiedTreeCore::new(
        CacheInitParams {
            page_size: 1,
            mamba_cache_chunk_size: Some(256),
            eviction_policy: "state_cost".to_string(),
            state_cost: Some((1.0, 0.0)),
            ..CacheInitParams::default()
        },
        vec![FULL, MAMBA],
    )
}

fn walk_state_cost(tc: &mut UnifiedTreeCore<Vec<i64>>, states: usize) {
    let mut tracker = HashMap::from([(MAMBA, 0)]);
    let (mut device_frees, mut host_frees) = (HashMap::new(), HashMap::new());
    tc.evict_device_start(MAMBA, states);
    while tracker[&MAMBA] < states {
        let (leaf, step) = tc.evict_device_next_node(MAMBA, &tracker);
        accumulate_step(step, &mut tracker, &mut device_frees, &mut host_frees);
        if let Some(leaf) = leaf {
            let (_, step) = tc.evict_device_leaf(leaf, false).unwrap();
            accumulate_step(step, &mut tracker, &mut device_frees, &mut host_frees);
        }
    }
    tc.evict_device_end(MAMBA);
}

fn resumes_at(tc: &mut UnifiedTreeCore<Vec<i64>>, key: &Vec<i64>) -> bool {
    tc.match_prefix(&match_params(key)).device_prefix_len == key.len()
}

// Each state's gain is the token gap to its nearest shallower state (d=1, e=0);
// the depths keep every gain distinct so no order rests on a tie.
#[test]
fn state_cost_evicts_the_cheapest_state_not_the_oldest() {
    let mut tc = state_cost_core();
    let deep = vec![100, 101, 102, 103, 104, 105, 106];
    tc.insert(&insert_params_mamba(&deep, &[1, 2, 3, 4, 5, 6, 7], Some(1)));
    tc.insert(&insert_params_mamba(&vec![1], &[10], Some(2)));
    tc.insert(&insert_params_mamba(&vec![1, 2, 3], &[10, 11, 12], Some(3)));

    walk_state_cost(&mut tc, /* states = */ 1);

    assert!(resumes_at(&mut tc, &deep));
    assert!(!resumes_at(&mut tc, &vec![1]));
}

#[test]
fn state_cost_counts_only_the_gap_to_the_nearest_shallower_state() {
    let mut tc = state_cost_core();
    let lone = vec![100, 101];
    tc.insert(&insert_params_mamba(&vec![1, 2, 3], &[10, 11, 12], Some(1)));
    tc.insert(&insert_params_mamba(
        &vec![1, 2, 3, 4],
        &[10, 11, 12, 13],
        Some(2),
    ));
    tc.insert(&insert_params_mamba(&lone, &[20, 21], Some(3)));

    walk_state_cost(&mut tc, /* states = */ 1);

    assert!(!resumes_at(&mut tc, &vec![1, 2, 3, 4]));
    assert!(resumes_at(&mut tc, &vec![1, 2, 3]));
    assert!(resumes_at(&mut tc, &lone));
}

#[test]
fn state_cost_rechecks_a_state_whose_ancestor_left_during_the_walk() {
    let mut tc = state_cost_core();
    let lone = vec![100, 101, 102, 103];
    let child = vec![1, 2, 3, 4, 5];
    tc.insert(&insert_params_mamba(&vec![1, 2], &[10, 11], Some(1)));
    tc.insert(&insert_params_mamba(&child, &[10, 11, 12, 13, 14], Some(2)));
    tc.insert(&insert_params_mamba(&lone, &[20, 21, 22, 23], Some(3)));

    walk_state_cost(&mut tc, /* states = */ 2);

    assert!(!resumes_at(&mut tc, &vec![1, 2]));
    assert!(!resumes_at(&mut tc, &lone));
    assert!(resumes_at(&mut tc, &child));
}

fn host_only_core(state_cost: Option<(f64, f64)>) -> UnifiedTreeCore<Vec<i64>> {
    let mut tc = UnifiedTreeCore::new(
        CacheInitParams {
            page_size: 1,
            mamba_cache_chunk_size: Some(256),
            mamba_host_only_checkpoint: true,
            eviction_policy: if state_cost.is_some() {
                "state_cost".to_string()
            } else {
                "lru".to_string()
            },
            state_cost,
            ..CacheInitParams::default()
        },
        vec![FULL, MAMBA],
    );
    tc.set_hicache_enabled();
    tc
}

fn insert_host_mamba(tc: &mut UnifiedTreeCore<Vec<i64>>, key: &Vec<i64>, slot: i64) -> NodeId {
    let kv: Vec<i64> = (1..=key.len() as i64).map(|i| slot * 1000 + i).collect();
    let mut params = insert_params_mamba(key, &kv, None);
    params.mamba_host_value = Some(Tensor::from_slice(&[slot]));
    tc.insert(&params)
        .last_device_node_id
        .expect("host-only mamba insert returns last_device_node_id")
}

fn resumes_host_at(tc: &mut UnifiedTreeCore<Vec<i64>>, key: &Vec<i64>) -> bool {
    let res = tc.match_prefix(&match_params(key));
    res.device_prefix_len + res.host_hit_length == key.len()
}

fn host_slot_present(tc: &UnifiedTreeCore<Vec<i64>>, node_id: NodeId) -> bool {
    tc.arena
        .resolve(node_id)
        .is_ok_and(|idx| tc.arena.has_host_value(idx, MAMBA))
}

#[test]
fn host_match_end_refreshes_host_lru_and_tolerates_host_locked_node() {
    let mut tc = host_only_core(None);
    let hot_key = vec![10, 11];
    let cold_key = vec![20, 21];
    let hot = insert_host_mamba(&mut tc, &hot_key, 1);
    let cold = insert_host_mamba(&mut tc, &cold_key, 2);

    // Cache hit refreshes host_lru so `hot` outlives `cold`.
    assert!(resumes_host_at(&mut tc, &hot_key));
    let step = tc.drive_host_eviction(MAMBA, 1);
    assert_eq!(step.tracker[&MAMBA], 1);
    assert!(host_slot_present(&tc, hot));
    assert!(!host_slot_present(&tc, cold));

    // A MATCH_END on a host-locked node (absent from host_lru) must not panic.
    let lock = tc.inc_host_lock_ref(hot).expect("live host node");
    assert!(resumes_host_at(&mut tc, &hot_key));
    tc.dec_host_lock_ref(hot, &lock.to_dec_params())
        .expect("release host lock");
    tc.sanity_check(&[], &[]);
}

#[test]
fn host_reinsert_refreshes_host_lru_and_state_cost_stamp() {
    let mut tc = host_only_core(None);
    let first_key = vec![10, 11];
    let second_key = vec![20, 21];
    let first = insert_host_mamba(&mut tc, &first_key, 1);
    let second = insert_host_mamba(&mut tc, &second_key, 2);

    // Re-inserting an existing host checkpoint must move it to MRU.
    let kv = vec![1001, 1002];
    let mut params = insert_params_mamba(&first_key, &kv, None);
    params.mamba_host_value = Some(Tensor::from_slice(&[99]));
    let res = tc.insert(&params);
    assert!(res.mamba_exist);

    let step = tc.drive_host_eviction(MAMBA, 1);
    assert_eq!(step.tracker[&MAMBA], 1);
    assert!(host_slot_present(&tc, first));
    assert!(!host_slot_present(&tc, second));
    tc.sanity_check(&[], &[]);
}

#[test]
fn host_state_cost_evicts_shallow_before_older_deep() {
    let mut tc = host_only_core(Some((1.0, 0.0)));
    let deep = insert_host_mamba(&mut tc, &vec![100, 101, 102, 103, 104, 105], 1);
    let shallow = insert_host_mamba(&mut tc, &vec![1, 2], 2);

    let step = tc.drive_host_eviction(MAMBA, 1);
    assert_eq!(step.tracker[&MAMBA], 1);
    assert!(!host_slot_present(&tc, shallow));
    assert!(host_slot_present(&tc, deep));
    tc.sanity_check(&[], &[]);
}

#[test]
fn host_state_cost_recomputes_gain_when_parent_evicted_mid_walk() {
    let mut tc = host_only_core(Some((1.0, 0.0)));
    let parent = insert_host_mamba(&mut tc, &vec![1, 2], 1);
    let child = insert_host_mamba(&mut tc, &vec![1, 2, 3, 4, 5], 2);
    let lone = insert_host_mamba(&mut tc, &vec![100, 101, 102, 103], 3);

    // Gains start as parent=2, child=3, lone=4. Evicting parent raises child to 5 > lone(4).
    let step = tc.drive_host_eviction(MAMBA, 2);
    assert_eq!(step.tracker[&MAMBA], 2);
    assert!(!host_slot_present(&tc, parent));
    assert!(!host_slot_present(&tc, lone));
    assert!(host_slot_present(&tc, child));
    tc.sanity_check(&[], &[]);
}

#[test]
fn host_state_cost_shallower_host_or_device_insert_lowers_descendant_gain() {
    for ancestor_is_device in [false, true] {
        let mut tc = host_only_core(Some((1.0, 0.0)));
        let parent_key = vec![1, 2, 3];
        let child_key = vec![1, 2, 3, 4];
        let lone_key = vec![100, 101];
        let victim_key = vec![200];

        let child = insert_host_mamba(&mut tc, &child_key, 1);
        let lone = insert_host_mamba(&mut tc, &lone_key, 2);
        let _victim = insert_host_mamba(&mut tc, &victim_key, 3);
        // Evict victim (gain=1) and trigger gain caching on child (gain=4) / lone (gain=2).
        assert_eq!(tc.drive_host_eviction(MAMBA, 1).tracker[&MAMBA], 1);

        // Now insert a shallower checkpoint at depth 3 above `child` (depth 4).
        // `child`'s rebuild gap drops from 4 to 1, below `lone` (2).
        if ancestor_is_device {
            tc.insert(&insert_params_mamba(
                &parent_key,
                &[301, 302, 303],
                Some(10),
            ));
        } else {
            insert_host_mamba(&mut tc, &parent_key, 10);
        }

        let step = tc.drive_host_eviction(MAMBA, 1);
        assert_eq!(step.tracker[&MAMBA], 1);
        assert!(
            !host_slot_present(&tc, child),
            "ancestor_is_device={ancestor_is_device}: child must evict once shallower checkpoint lowers its gain"
        );
        assert!(host_slot_present(&tc, lone));
        tc.sanity_check(&[], &[]);
    }
}

#[test]
fn host_state_cost_watermark_aging_and_match_release_restamp() {
    for mode in ["match", "release", "reinsert"] {
        let mut tc = host_only_core(Some((1.0, 0.0)));
        let unused_key = vec![100, 101, 102, 103, 104]; // gain=5
        let used_key = vec![200, 201, 202, 203]; // gain=4
        let victim_key = vec![300, 301, 302]; // gain=3 -> raises watermark to 3

        let unused = insert_host_mamba(&mut tc, &unused_key, 1);
        let used = insert_host_mamba(&mut tc, &used_key, 2);
        let _victim = insert_host_mamba(&mut tc, &victim_key, 3);
        assert_eq!(tc.drive_host_eviction(MAMBA, 1).tracker[&MAMBA], 1);

        match mode {
            "match" => {
                assert!(resumes_host_at(&mut tc, &used_key));
            }
            "release" => {
                let lock = tc.inc_host_lock_ref(used).expect("live host node");
                tc.dec_host_lock_ref(used, &lock.to_dec_params())
                    .expect("release host lock");
            }
            "reinsert" => {
                let mut params = insert_params_mamba(&used_key, &[9, 9, 9, 9], None);
                params.mamba_host_value = Some(Tensor::from_slice(&[99]));
                assert!(tc.insert(&params).mamba_exist);
            }
            _ => unreachable!(),
        }

        // `used` now has priority 3 + 4 = 7 > `unused` (0 + 5 = 5).
        let step = tc.drive_host_eviction(MAMBA, 1);
        assert_eq!(step.tracker[&MAMBA], 1);
        assert!(!host_slot_present(&tc, unused), "mode={mode}");
        assert!(host_slot_present(&tc, used), "mode={mode}");
        tc.sanity_check(&[], &[]);
    }
}

#[test]
fn host_state_cost_demotion_prefetch_host_leaf_and_reset() {
    let mut tc = UnifiedTreeCore::new(
        CacheInitParams {
            page_size: 1,
            mamba_cache_chunk_size: Some(256),
            eviction_policy: "state_cost".to_string(),
            state_cost: Some((1.0, 0.0)),
            ..CacheInitParams::default()
        },
        vec![FULL, MAMBA],
    );
    tc.set_hicache_enabled();

    // Insert deep device checkpoint, back up Full + Mamba to host, and demote to host leaf.
    let deep_key = vec![10, 11, 12, 13, 14];
    let deep = tc
        .insert(&insert_params_mamba(&deep_key, &[1, 2, 3, 4, 5], Some(1)))
        .last_device_node_id
        .expect("deep node");
    let deep_idx = tc.arena.resolve(deep).expect("live deep");
    tc.arena.set_host_value(
        deep_idx,
        FULL,
        Tensor::from_slice(&[101, 102, 103, 104, 105]),
    );
    let mut cache_actions = Vec::new();
    tc.commit_hicache_transfers(
        deep,
        CacheTransferPhase::BackupHost,
        HashMap::from([(
            MAMBA,
            vec![PoolTransfer {
                name: PoolName::Mamba,
                host_indices: Some(Tensor::from_slice(&[51])),
                ..Default::default()
            }],
        )]),
        &mut cache_actions,
        None,
        None,
    )
    .expect("backup host mamba");
    tc.demote(deep).expect("demote deep");

    // Prefetch a shallower host-only leaf from storage.
    let root = tc.arena.node(tc.arena.root()).id;
    let mut insert_res = tc
        .insert_host(
            root,
            /* extra_key = */ None,
            vec![20, 21],
            Tensor::from_slice(&[201, 202]),
            vec!["h0".to_string(), "h1".to_string()],
        )
        .expect("insert_host");
    let shallow = insert_res.inserted_host_node.expect("shallow host leaf");
    tc.commit_hicache_transfers(
        root,
        CacheTransferPhase::Prefetch,
        HashMap::from([(
            MAMBA,
            vec![PoolTransfer {
                name: PoolName::Mamba,
                host_indices: Some(Tensor::from_slice(&[52])),
                ..Default::default()
            }],
        )]),
        &mut cache_actions,
        Some(&mut insert_res),
        Some(&PoolTransferResult {
            kv_hit_pages: 2,
            extra_pool_hit_pages: HashMap::from([(PoolName::Mamba, 1)]),
        }),
    )
    .expect("commit prefetch");

    // Both are evictable host leaves; shallow (gain=2) must evict atomically before deep (gain=5).
    let step = tc.drive_host_eviction(MAMBA, 1);
    assert_eq!(step.tracker[&MAMBA], 1);
    assert!(tc.arena.resolve(shallow).is_err());
    assert!(host_slot_present(&tc, deep));
    let host_state = tc.mamba_host_cost.as_ref().unwrap();
    assert!(host_state.watermark >= 2.0);
    tc.sanity_check(&[], &[]);

    // Reset must clear host watermark, heap, and records.
    tc.reset();
    let host_state = tc.mamba_host_cost.as_ref().unwrap();
    assert_eq!(host_state.watermark, 0.0);
    assert!(host_state.heap.is_empty());
    assert!(host_state.records.is_empty());
}

#[test]
fn host_state_cost_persistent_heap_compacts_under_churn() {
    let mut tc = host_only_core(Some((1.0, 0.0)));
    // Create 100 host checkpoints of distinct depths 1..=100, lock/unlock each
    // repeatedly to generate stale heap entries, then evict the 10 shallowest.
    let mut nodes = Vec::new();
    for depth in 1..=100usize {
        let key: Vec<i64> = (0..depth as i64).map(|j| depth as i64 * 1000 + j).collect();
        let nid = insert_host_mamba(&mut tc, &key, depth as i64);
        let lock = tc.inc_host_lock_ref(nid).expect("lock");
        tc.dec_host_lock_ref(nid, &lock.to_dec_params())
            .expect("unlock");
        let lock2 = tc.inc_host_lock_ref(nid).expect("lock2");
        tc.dec_host_lock_ref(nid, &lock2.to_dec_params())
            .expect("unlock2");
        nodes.push((depth, nid));
    }
    // Compaction keeps heap bounded by 2 * len(host_lru) + 64.
    assert!(tc.mamba_host_cost.as_ref().unwrap().heap.len() <= 2 * 100 + 64);

    let step = tc.drive_host_eviction(MAMBA, 10);
    assert_eq!(step.tracker[&MAMBA], 10);
    for (depth, nid) in &nodes {
        if *depth <= 10 {
            assert!(
                !host_slot_present(&tc, *nid),
                "depth={depth} should be evicted"
            );
        } else {
            assert!(host_slot_present(&tc, *nid), "depth={depth} should survive");
        }
    }
    tc.sanity_check(&[], &[]);
}

#[test]
fn lru_tree_does_not_allocate_mamba_cost_state() {
    let tc = mamba_core(/* page_size = */ 1);
    assert!(tc.mamba_host_cost.is_none());
}

#[test]
fn state_cost_hicache_off_skips_host_cost_bookkeeping() {
    let mut tc = state_cost_core();
    let parent = vec![1, 2];
    let child = vec![1, 2, 3, 4];
    tc.insert(&insert_params_mamba(&parent, &[10, 11], Some(1)));
    tc.insert(&insert_params_mamba(&child, &[10, 11, 12, 13], Some(2)));
    // Evict the internal parent state (gain=2), then restore it with HiCache off.
    walk_state_cost(&mut tc, /* states = */ 1);
    tc.insert(&insert_params_mamba(&parent, &[10, 11], Some(3)));
    assert!(tc.mamba_host_cost.is_none());
}

#[test]
fn device_state_cost_reuses_heap_backing_capacity() {
    let mut tc = state_cost_core();
    for i in 0..8i64 {
        let key = vec![100 + i, 200 + i];
        tc.insert(&insert_params_mamba(
            &key,
            &[i * 10 + 1, i * 10 + 2],
            Some(i + 1),
        ));
    }
    walk_state_cost(&mut tc, /* states = */ 1);
    let cap_after_first = tc.mamba_cost_heap.capacity();
    assert!(cap_after_first >= 7);
    walk_state_cost(&mut tc, /* states = */ 1);
    let cap_after_second = tc.mamba_cost_heap.capacity();
    assert_eq!(cap_after_first, cap_after_second);
    assert!(tc.mamba_host_cost.is_none());
}

#[test]
fn host_state_cost_seeds_initial_gain_on_admission() {
    let mut tc = host_only_core(Some((1.0, 0.0)));
    // Insert 32 fresh equal-depth checkpoints; each must enter the host heap
    // with its true restore cost (depth=4) rather than tying at priority=0.
    for i in 0..32i64 {
        let key = vec![1000 + i, 2000 + i, 3000 + i, 4000 + i];
        insert_host_mamba(&mut tc, &key, i + 1);
    }
    let host_state = tc.mamba_host_cost.as_ref().unwrap();
    assert_eq!(host_state.heap.len(), 32);
    let top_priority = host_state.heap.peek().unwrap().0.0.0;
    assert_eq!(top_priority, 4.0);
    // Evicting 1 slot pops exactly the top entry without repushing the other 31.
    let step = tc.drive_host_eviction(MAMBA, 1);
    assert_eq!(step.tracker[&MAMBA], 1);
    assert_eq!(tc.mamba_host_cost.as_ref().unwrap().heap.len(), 31);
    tc.sanity_check(&[], &[]);
}

#[test]
fn host_state_cost_keeps_host_lru_on_window_gated_tree() {
    let mut tc = UnifiedTreeCore::new(
        CacheInitParams {
            page_size: 1,
            swa_sliding_window_size: Some(2),
            mamba_cache_chunk_size: Some(256),
            mamba_host_only_checkpoint: true,
            eviction_policy: "state_cost".to_string(),
            state_cost: Some((1.0, 0.0)),
            ..CacheInitParams::default()
        },
        vec![FULL, SWA, MAMBA],
    );
    tc.set_hicache_enabled();

    let insert_hybrid_host = |tc: &mut UnifiedTreeCore<Vec<i64>>, key: &Vec<i64>, slot: i64| {
        let kv: Vec<i64> = (1..=key.len() as i64).map(|i| slot * 1000 + i).collect();
        let mut params = insert_params_mamba(key, &kv, None);
        params.mamba_host_value = Some(Tensor::from_slice(&[slot]));
        tc.insert(&params)
            .last_device_node_id
            .expect("hybrid host insert returns last_device_node_id")
    };

    // Deep checkpoint inserted first (older in host LRU), shallow second (newer).
    let deep = insert_hybrid_host(&mut tc, &vec![1, 2, 3, 4, 5, 6], 1);
    let shallow = insert_hybrid_host(&mut tc, &vec![9, 10], 2);

    let step = tc.drive_host_eviction(MAMBA, 1);
    assert_eq!(step.tracker[&MAMBA], 1);
    // Window-gated trees keep host LRU, so the older deep checkpoint evicts first.
    assert!(!host_slot_present(&tc, deep));
    assert!(host_slot_present(&tc, shallow));
    assert!(tc.mamba_host_cost.is_none());
}

#[test]
fn device_walk_advances_one_allocator_mutation_per_call() {
    let mut tc = mamba_core(/* page_size = */ 1);
    tc.insert(&insert_params_mamba(&vec![1], &[10], Some(7)));
    tc.insert(&insert_params_mamba(&vec![1, 2], &[10, 11], Some(8)));
    let a = tc.match_prefix(&match_params(&vec![1])).best_match_node_id;
    let b = tc
        .match_prefix(&match_params(&vec![1, 2]))
        .best_match_node_id;
    let mut tracker = HashMap::from([(MAMBA, 0)]);
    let mut device_frees = HashMap::new();
    let mut host_frees = HashMap::new();
    tc.evict_device_start(MAMBA, /* request_cnt = */ 2);
    let (first, step) = tc.evict_device_next_node(MAMBA, &tracker);
    accumulate_step(step, &mut tracker, &mut device_frees, &mut host_frees);
    // The internal node is a complete step so its free can be reused before
    // the walk hands out another victim.
    assert_eq!(first, None);
    assert!(
        !tc.arena
            .node(tc.arena.resolve(a).expect("live test node"))
            .has_device_value(MAMBA)
    );
    assert!(
        tc.arena
            .node(tc.arena.resolve(b).expect("live test node"))
            .has_device_value(MAMBA)
    );
    assert!(
        tc.arena
            .has_device_value(tc.arena.resolve(a).expect("live test node"), FULL)
    );
    assert_eq!(tracker[&MAMBA], 1);
    assert!(
        !tc.device_lru_list(MAMBA)
            .in_list(Some(tc.arena.resolve(a).expect("live test node")))
    );

    let (second, step) = tc.evict_device_next_node(MAMBA, &tracker);
    accumulate_step(step, &mut tracker, &mut device_frees, &mut host_frees);
    assert_eq!(second, Some(b));
    assert_eq!(tracker[&MAMBA], 1);
    tc.evict_device_end(MAMBA);
}

#[test]
fn device_walk_skips_locked_nodes() {
    let mut tc = mamba_core(/* page_size = */ 1);
    tc.insert(&insert_params_mamba(&vec![1], &[10], Some(7)));
    tc.insert(&insert_params_mamba(&vec![1, 2], &[10, 11], Some(8)));
    let a = tc.match_prefix(&match_params(&vec![1])).best_match_node_id;
    let b = tc
        .match_prefix(&match_params(&vec![1, 2]))
        .best_match_node_id;
    let a_idx = tc.arena.resolve(a).expect("live test node");
    mamba_component().acquire_component_lock(
        &mut tc,
        a_idx,
        IncLockRefResult::default(),
        /* lock_host = */ false,
    );
    let mut tracker = HashMap::from([(MAMBA, 0)]);
    let mut device_frees = HashMap::new();
    let mut host_frees = HashMap::new();
    tc.evict_device_start(MAMBA, /* request_cnt = */ 2);
    let (next, step) = tc.evict_device_next_node(MAMBA, &tracker);
    accumulate_step(step, &mut tracker, &mut device_frees, &mut host_frees);
    // The locked internal node stays; the cursor starts on the leaf.
    assert_eq!(next, Some(b));
    assert!(
        tc.arena
            .node(tc.arena.resolve(a).expect("live test node"))
            .has_device_value(MAMBA)
    );
    assert_eq!(tracker[&MAMBA], 0);
    tc.evict_device_end(MAMBA);
}

fn internal_write_back_fixture() -> (UnifiedTreeCore<Vec<i64>>, NodeId, NodeId) {
    let mut tc = mamba_core(/* page_size = */ 1);
    tc.set_hicache_enabled();
    tc.is_write_back = true;
    tc.insert(&insert_params_mamba(&vec![1], &[10], Some(7)));
    tc.insert(&insert_params_mamba(&vec![1, 2], &[10, 11], Some(8)));
    let parent = tc.match_prefix(&match_params(&vec![1])).best_match_node_id;
    let leaf = tc
        .match_prefix(&match_params(&vec![1, 2]))
        .best_match_node_id;
    (tc, parent, leaf)
}

fn request_internal_mamba_backup(tc: &mut UnifiedTreeCore<Vec<i64>>, parent: NodeId) {
    tc.evict_device_start(MAMBA, 2);
    let (leaf, step) = tc.evict_device_next_node(MAMBA, &HashMap::new());
    assert_eq!(leaf, None);
    assert_eq!(step.mamba_backup_node_id, Some(parent));
    assert!(step.tracker.is_empty());
    assert!(step.device_frees.is_empty());
    assert!(step.host_frees.is_empty());
    assert_eq!(step.unbacked_tokens, 0);
    let node = tc.arena.node(tc.arena.resolve(parent).unwrap());
    assert!(node.device_value(FULL).equal(&Tensor::from_slice(&[10i64])));
    assert!(node.device_value(MAMBA).equal(&Tensor::from_slice(&[7i64])));
    assert_eq!(tc.mamba_evictable_size(), 2);
}

fn check_mamba_restored_during_expanded_swa_backup(pin_ancestor: bool) {
    let mut tc = UnifiedTreeCore::new(
        CacheInitParams {
            page_size: 1,
            swa_sliding_window_size: Some(2),
            mamba_cache_chunk_size: Some(256),
            enable_hicache: true,
            has_swa_host_pool: true,
            is_write_back: true,
            ..Default::default()
        },
        vec![FULL, SWA, MAMBA],
    );
    let [a, b, c] = chain::<3>(&mut tc);
    let [a_id, b_id, c_id] = [a, b, c].map(|idx| tc.arena.node(idx).id);
    // State after SWA eviction and repair: Full backups survived, SWA A/B
    // needs an expanded backup, and the old Mamba A was cascade-evicted.
    for (idx, full, swa) in [(a, 10i64, 20i64), (b, 11, 21), (c, 12, 22)] {
        let id = tc.arena.node(idx).id;
        tc.arena
            .set_device_value(idx, FULL, Tensor::from_slice(&[full]));
        tc.inc_evictable_size(FULL, 1);
        tc.set_component_device_value(id, SWA, Tensor::from_slice(&[swa]))
            .unwrap();
        set_full_host(&mut tc, idx, full + 1000);
        tc.mark_write_through_pending(vec![id], id).unwrap();
        tc.finish_write_through(vec![id], id).unwrap();
        tc.update_evictable_leaf_sets_(idx);
    }
    set_mamba_device(&mut tc, b, 202);
    set_mamba_device(&mut tc, c, 203);
    let (full, mut transfers) = tc.build_backup_spec(b_id).unwrap();
    assert_eq!(full.numel(), 0);
    assert_eq!(transfers[&SWA][0].nodes_to_load, Some(vec![a_id, b_id]));
    assert!(
        transfers[&MAMBA][0]
            .device_indices
            .as_ref()
            .unwrap()
            .equal(&Tensor::from_slice(&[202i64]))
    );
    for xfers in transfers.values_mut() {
        for transfer in xfers {
            transfer.host_indices = Some(transfer.device_indices.as_ref().unwrap() + 1000);
        }
    }
    tc.commit_backup(b_id, full, transfers).unwrap();
    let release_params = |receipt: IncLockRefResult| receipt.to_dec_params();
    let backup_lock = release_params(tc.inc_lock_ref(b_id, ComponentSet::EMPTY).unwrap());
    tc.mark_write_through_pending(vec![a_id, b_id], b_id)
        .unwrap();
    assert!(!tc.arena.has_device_value(a, MAMBA));

    // A separate request finishes A while B's transfer is pending. Its new
    // Mamba checkpoint is not in the already-submitted DMA source tensor.
    let inserted = tc.insert(&insert_params_mamba(&vec![1], &[90], Some(201)));
    assert!(
        !inserted
            .cache_actions
            .iter()
            .any(|action| action.as_any().is::<BackupKV>())
    );
    assert!(
        tc.arena
            .device_value(a, MAMBA)
            .equal(&Tensor::from_slice(&[201i64]))
    );
    assert_eq!(tc.arena.node(a).write_through_pending_id, Some(b_id));
    assert_eq!(tc.arena.device_lock_ref(a, MAMBA), 0);
    assert_eq!(tc.arena.device_lock_ref(b, MAMBA), 1);
    assert_eq!(tc.arena.device_lock_ref(a, SWA), 1);

    let child_lock = release_params(tc.inc_lock_ref(c_id, ComponentSet::EMPTY).unwrap());
    let ancestor_lock =
        pin_ancestor.then(|| release_params(tc.inc_lock_ref(a_id, ComponentSet::EMPTY).unwrap()));
    let mut active = vec![(b_id as i64, b_id), (c_id as i64, c_id)];
    if pin_ancestor {
        active.push((a_id as i64, a_id));
    }
    tc.sanity_check(&active, &[]);

    tc.evict_device_start(MAMBA, 1);
    let (next, step) = tc.evict_device_next_node(MAMBA, &HashMap::new());
    assert_eq!(next, None);
    assert!(step.tracker.is_empty());
    assert!(step.device_frees.is_empty());
    assert!(step.host_frees.is_empty());
    if pin_ancestor {
        assert_eq!(step.mamba_backup_node_id, None);
        tc.evict_device_end(MAMBA);
        tc.sanity_check(&active, &[]);
        tc.finish_write_through(vec![a_id, b_id], b_id).unwrap();
        tc.dec_lock_ref(b_id, &backup_lock, false).unwrap();
    } else {
        // A's new Mamba state has no host copy, so the walk asks for its backup.
        assert_eq!(step.mamba_backup_node_id, Some(a_id));
        tc.finish_write_through(vec![a_id, b_id], b_id).unwrap();
        tc.dec_lock_ref(b_id, &backup_lock, false).unwrap();
        let (full, mut transfers) = tc.build_backup_spec(a_id).unwrap();
        assert_eq!(full.numel(), 0);
        assert!(
            transfers[&MAMBA][0]
                .device_indices
                .as_ref()
                .unwrap()
                .equal(&Tensor::from_slice(&[201i64]))
        );
        transfers.retain(|ct, _| *ct == MAMBA);
        transfers.get_mut(&MAMBA).unwrap()[0].host_indices = Some(Tensor::from_slice(&[1201i64]));
        tc.commit_backup(a_id, full, transfers).unwrap();
        tc.mark_write_through_pending(vec![a_id], a_id).unwrap();
        tc.finish_write_through(vec![a_id], a_id).unwrap();
        let step = tc.finish_mamba_state_eviction(a_id);
        tc.evict_device_end(MAMBA);
        assert_eq!(step.tracker[&MAMBA], 1);
        assert_eq!(step.device_frees[&MAMBA].len(), 1);
        assert!(step.device_frees[&MAMBA][0].equal(&Tensor::from_slice(&[201i64])));
        assert!(
            tc.arena
                .host_value(a, MAMBA)
                .equal(&Tensor::from_slice(&[1201i64]))
        );
        active.retain(|&(_, id)| id != b_id);
        tc.sanity_check(&active, &[]);
    }
    assert!(
        tc.arena
            .device_value(b, MAMBA)
            .equal(&Tensor::from_slice(&[202i64]))
    );
    tc.evict_device_start(MAMBA, 1);
    let (next, step) = tc.evict_device_next_node(MAMBA, &HashMap::new());
    tc.evict_device_end(MAMBA);
    assert_eq!(next, None);
    assert_eq!(step.mamba_backup_node_id, None);
    assert_eq!(step.tracker[&MAMBA], 1);
    assert_eq!(step.device_frees.len(), 1);
    assert_eq!(step.device_frees[&MAMBA].len(), 1);
    assert!(step.device_frees[&MAMBA][0].equal(&Tensor::from_slice(&[202i64])));
    assert!(step.host_frees.is_empty());
    for (idx, full, swa) in [(a, 10i64, 20i64), (b, 11, 21), (c, 12, 22)] {
        assert!(
            tc.arena
                .device_value(idx, FULL)
                .equal(&Tensor::from_slice(&[full]))
        );
        assert!(
            tc.arena
                .device_value(idx, SWA)
                .equal(&Tensor::from_slice(&[swa]))
        );
    }
    tc.dec_lock_ref(c_id, &child_lock, false).unwrap();
    if let Some(params) = ancestor_lock {
        tc.dec_lock_ref(a_id, &params, false).unwrap();
    }
    tc.sanity_check(&[], &[]);
}

#[test]
fn mamba_device_eviction_reclaims_state_restored_during_swa_backup() {
    check_mamba_restored_during_expanded_swa_backup(false);
}

#[test]
fn mamba_device_eviction_preserves_pins_during_expanded_swa_backup() {
    check_mamba_restored_during_expanded_swa_backup(true);
}

fn commit_internal_mamba_backup(tc: &mut UnifiedTreeCore<Vec<i64>>, parent: NodeId) {
    let (full, mut transfers) = tc.build_backup_spec(parent).unwrap();
    assert!(full.equal(&Tensor::from_slice(&[10i64])));
    transfers.get_mut(&MAMBA).unwrap()[0].host_indices = Some(Tensor::from_slice(&[70i64]));
    tc.commit_backup(parent, Tensor::from_slice(&[100i64]), transfers)
        .unwrap();
    tc.mark_write_through_pending(vec![parent], parent).unwrap();
    tc.finish_write_through(vec![parent], parent).unwrap();
}

#[test]
fn internal_write_back_defers_mamba_free_until_backup_then_keeps_full_and_host_state() {
    let (mut tc, parent, leaf) = internal_write_back_fixture();
    request_internal_mamba_backup(&mut tc, parent);
    commit_internal_mamba_backup(&mut tc, parent);
    let step = tc.finish_mamba_state_eviction(parent);
    assert_eq!(step.tracker, HashMap::from([(MAMBA, 1)]));
    assert_eq!(step.device_frees.len(), 1);
    assert!(step.device_frees[&MAMBA][0].equal(&Tensor::from_slice(&[7i64])));
    assert!(step.host_frees.is_empty());
    assert_eq!(step.unbacked_tokens, 0);
    let node = tc.arena.node(tc.arena.resolve(parent).unwrap());
    assert!(node.device_value(FULL).equal(&Tensor::from_slice(&[10i64])));
    assert!(node.host_value(FULL).equal(&Tensor::from_slice(&[100i64])));
    assert!(node.host_value(MAMBA).equal(&Tensor::from_slice(&[70i64])));
    assert!(!node.has_device_value(MAMBA));
    let matched = tc.match_prefix(&match_params(&vec![1]));
    assert_eq!(matched.best_match_node_id, parent);
    assert_eq!(matched.mamba_host_hit_length, 1);
    let (next, step) = tc.evict_device_next_node(MAMBA, &HashMap::from([(MAMBA, 1)]));
    assert_eq!(next, Some(leaf));
    assert!(step.mamba_backup_node_id.is_none());
    tc.evict_device_end(MAMBA);
    tc.sanity_check(&[], &[]);
}

#[test]
fn internal_write_back_failed_backup_drops_only_mamba_and_advances() {
    let (mut tc, parent, leaf) = internal_write_back_fixture();
    request_internal_mamba_backup(&mut tc, parent);
    let step = tc.finish_mamba_state_eviction(parent);
    assert_eq!(step.tracker, HashMap::from([(MAMBA, 1)]));
    assert_eq!(step.device_frees.len(), 1);
    let node = tc.arena.node(tc.arena.resolve(parent).unwrap());
    assert!(node.has_device_value(FULL));
    assert!(!node.has_device_value(MAMBA));
    assert!(!node.has_host_value(MAMBA));
    let (next, _) = tc.evict_device_next_node(MAMBA, &HashMap::from([(MAMBA, 1)]));
    assert_eq!(next, Some(leaf));
    tc.evict_device_end(MAMBA);
    tc.sanity_check(&[], &[]);
}

#[test]
fn internal_mamba_backup_is_limited_to_unbacked_hicache_write_back() {
    for mode in ["write_through", "no_hicache", "already_backed"] {
        let (mut tc, parent, _) = internal_write_back_fixture();
        match mode {
            "write_through" => tc.is_write_back = false,
            "no_hicache" => tc.enable_hicache = false,
            "already_backed" => commit_internal_mamba_backup(&mut tc, parent),
            _ => unreachable!(),
        }
        tc.evict_device_start(MAMBA, 1);
        let (leaf, step) = tc.evict_device_next_node(MAMBA, &HashMap::new());
        assert_eq!(leaf, None);
        assert_eq!(step.mamba_backup_node_id, None);
        assert_eq!(step.tracker, HashMap::from([(MAMBA, 1)]));
        let node = tc.arena.node(tc.arena.resolve(parent).unwrap());
        assert!(node.has_device_value(FULL));
        assert!(!node.has_device_value(MAMBA));
        tc.evict_device_end(MAMBA);
    }
}

#[test]
fn internal_mamba_resume_preserves_a_new_lock_or_inflight_transfer() {
    for guard in ["lock", "load_back", "backup"] {
        let (mut tc, parent, leaf) = internal_write_back_fixture();
        request_internal_mamba_backup(&mut tc, parent);
        let idx = tc.arena.resolve(parent).unwrap();
        match guard {
            "lock" | "backup" => {
                mamba_component().acquire_component_lock(
                    &mut tc,
                    idx,
                    IncLockRefResult::default(),
                    false,
                );
                if guard == "backup" {
                    // Actual Mamba DMA sources carry their own component lock.
                    tc.arena.node_mut(idx).write_through_pending_id = Some(parent);
                }
            }
            "load_back" => tc.arena.node_mut(idx).load_back_pending_id = Some(parent),
            _ => unreachable!(),
        }
        let step = tc.finish_mamba_state_eviction(parent);
        assert!(step.tracker.is_empty());
        assert!(step.device_frees.is_empty());
        assert!(tc.arena.has_device_value(idx, MAMBA));
        assert!(tc.arena.has_device_value(idx, FULL));
        let (next, _) = tc.evict_device_next_node(MAMBA, &HashMap::new());
        assert_eq!(next, Some(leaf));
        tc.evict_device_end(MAMBA);
    }
}

#[test]
fn internal_mamba_resume_ignores_an_unrelated_backup_marker() {
    let (mut tc, parent, leaf) = internal_write_back_fixture();
    request_internal_mamba_backup(&mut tc, parent);
    let idx = tc.arena.resolve(parent).unwrap();
    tc.arena.node_mut(idx).write_through_pending_id = Some(leaf);
    let step = tc.finish_mamba_state_eviction(parent);
    assert_eq!(step.tracker, HashMap::from([(MAMBA, 1)]));
    assert!(step.device_frees[&MAMBA][0].equal(&Tensor::from_slice(&[7i64])));
    assert!(!tc.arena.has_device_value(idx, MAMBA));
    assert!(tc.arena.has_device_value(idx, FULL));
    assert_eq!(tc.arena.node(idx).write_through_pending_id, Some(leaf));
    tc.evict_device_end(MAMBA);
    tc.arena.node_mut(idx).write_through_pending_id = None;
    tc.sanity_check(&[], &[]);
}

#[test]
fn internal_mamba_abandonment_and_repeated_calls_never_free_twice() {
    use std::panic::{AssertUnwindSafe, catch_unwind};

    let (mut tc, parent, leaf) = internal_write_back_fixture();
    request_internal_mamba_backup(&mut tc, parent);
    assert!(
        catch_unwind(AssertUnwindSafe(|| {
            tc.evict_device_next_node(MAMBA, &HashMap::new());
        }))
        .is_err()
    );
    assert!(
        catch_unwind(AssertUnwindSafe(|| {
            tc.finish_mamba_state_eviction(leaf);
        }))
        .is_err()
    );
    tc.evict_device_end(MAMBA);
    assert!(
        tc.arena
            .has_device_value(tc.arena.resolve(parent).unwrap(), MAMBA)
    );
    request_internal_mamba_backup(&mut tc, parent);
    assert_eq!(tc.finish_mamba_state_eviction(parent).tracker[&MAMBA], 1);
    assert!(
        catch_unwind(AssertUnwindSafe(|| {
            tc.finish_mamba_state_eviction(parent);
        }))
        .is_err()
    );
    tc.evict_device_end(MAMBA);
    tc.sanity_check(&[], &[]);
}

#[test]
fn internal_mamba_resume_reselects_a_node_that_became_a_leaf() {
    let (mut tc, parent, leaf) = internal_write_back_fixture();
    request_internal_mamba_backup(&mut tc, parent);
    tc.evict_device_leaf(leaf, false).unwrap();
    let step = tc.finish_mamba_state_eviction(parent);
    assert!(step.tracker.is_empty());
    assert!(step.device_frees.is_empty());
    let (next, _) = tc.evict_device_next_node(MAMBA, &HashMap::new());
    assert_eq!(next, Some(parent));
    assert!(
        tc.arena
            .has_device_value(tc.arena.resolve(parent).unwrap(), FULL)
    );
    tc.evict_device_end(MAMBA);
    tc.sanity_check(&[], &[]);
}

#[test]
fn internal_mamba_resume_ignores_a_removed_node_and_repairs_the_cursor() {
    let (mut tc, parent, leaf) = internal_write_back_fixture();
    request_internal_mamba_backup(&mut tc, parent);
    tc.evict_device_leaf(leaf, false).unwrap();
    tc.evict_device_leaf(parent, false).unwrap();
    let step = tc.finish_mamba_state_eviction(parent);
    assert!(step.tracker.is_empty());
    assert!(step.device_frees.is_empty());
    let (next, step) = tc.evict_device_next_node(MAMBA, &HashMap::new());
    assert_eq!(next, None);
    assert!(step.tracker.is_empty());
    tc.evict_device_end(MAMBA);
    tc.sanity_check(&[], &[]);
}

#[test]
#[should_panic(expected = "Mamba device eviction not started")]
fn device_walk_requires_a_start() {
    let mut tc = mamba_core(/* page_size = */ 1);
    let tracker = HashMap::from([(MAMBA, 0)]);
    tc.evict_device_next_node(MAMBA, &tracker);
}

#[test]
#[should_panic(expected = "Mamba eviction cursor on a valueless node")]
fn device_walk_asserts_a_valued_cursor_node() {
    let mut tc = mamba_core(/* page_size = */ 1);
    let [a] = chain::<1>(&mut tc);
    set_mamba_device(&mut tc, a, 7);
    // a stays in the Mamba LRU but loses its device value out of band.
    let _ = tc.arena.node_mut(a).take_device_value(MAMBA);
    let tracker = HashMap::from([(MAMBA, 0)]);
    tc.evict_device_start(MAMBA, /* request_cnt = */ 100);
    tc.evict_device_next_node(MAMBA, &tracker);
}

#[test]
fn host_eviction_tombstones_internal_host_values() {
    let mut tc = mamba_core(/* page_size = */ 1);
    let [a, _b] = chain::<2>(&mut tc);
    set_mamba_host(&mut tc, a, 8);
    tc.host_lru_list_mut(MAMBA).insert_mru(a);
    let mut tracker = HashMap::from([(MAMBA, 0)]);
    let mut device_frees = HashMap::new();
    let mut host_frees = HashMap::new();
    mamba_component().drive_host_eviction(
        &mut tc,
        /* num_tokens = */ 1,
        &mut tracker,
        &mut device_frees,
        &mut host_frees,
        &mut Vec::new(),
    );
    assert!(!tc.arena.node(a).has_host_value(MAMBA));
    assert!(!tc.host_lru_list(MAMBA).in_list(Some(a)));
    assert_eq!(tracker[&MAMBA], 1);
    assert!(host_frees[&MAMBA][0].equal(&Tensor::from_slice(&[8i64])));
}

#[test]
fn host_eviction_takes_a_host_leaf_atomically() {
    let mut tc = mamba_core(/* page_size = */ 1);
    tc.set_hicache_enabled();
    let root = tc.arena.root();
    let leaf = tc
        .insert_host(
            tc.arena.node(root).id,
            /* extra_key = */ None,
            vec![1],
            Tensor::from_slice(&[100i64]),
            vec!["h0".to_string()],
        )
        .expect("live test node")
        .inserted_host_node
        .unwrap();
    let leaf_idx = tc.arena.resolve(leaf).expect("live test node");
    set_mamba_host(&mut tc, leaf_idx, 8);
    tc.host_lru_list_mut(MAMBA).insert_mru(leaf_idx);
    assert!(
        tc.evictable_host_leaves
            .contains(tc.arena.resolve(leaf).expect("live test node"))
    );
    let mut tracker = HashMap::from([(MAMBA, 0)]);
    let mut device_frees = HashMap::new();
    let mut host_frees = HashMap::new();
    mamba_component().drive_host_eviction(
        &mut tc,
        /* num_tokens = */ 1,
        &mut tracker,
        &mut device_frees,
        &mut host_frees,
        &mut Vec::new(),
    );
    // The atomic host-leaf eviction frees both components and the node.
    assert_eq!(tracker[&MAMBA], 1);
    assert!(host_frees[&MAMBA][0].equal(&Tensor::from_slice(&[8i64])));
    assert!(host_frees[&FULL][0].equal(&Tensor::from_slice(&[100i64])));
    assert!(tc.arena.resolve(leaf).is_err());
    assert!(!tc.host_lru_list(MAMBA).in_list(Some(leaf_idx)));
}

#[test]
#[should_panic(expected = "has no host value")]
fn host_drive_panics_on_an_lru_member_without_a_mamba_host_value() {
    let mut tc = mamba_core(/* page_size = */ 1);
    let [n] = chain::<1>(&mut tc);
    tc.arena
        .set_host_value(n, FULL, Tensor::from_slice(&[100i64]));
    tc.host_lru_list_mut(MAMBA).insert_mru(n);
    let mut tracker = HashMap::from([(MAMBA, 0)]);
    mamba_component().drive_host_eviction(
        &mut tc,
        /* num_tokens = */ 100,
        &mut tracker,
        &mut HashMap::new(),
        &mut HashMap::new(),
        &mut Vec::new(),
    );
}

#[test]
fn swa_triggered_cascade_takes_the_mamba_slot() {
    let mut tc = UnifiedTreeCore::<Vec<i64>>::new(
        CacheInitParams {
            page_size: 1,
            swa_sliding_window_size: Some(4),
            mamba_cache_chunk_size: Some(256),
            ..CacheInitParams::default()
        },
        vec![FULL, SWA, MAMBA],
    );
    let [a] = chain::<1>(&mut tc);
    set_mamba_device(&mut tc, a, 7);
    let mut tracker = HashMap::from([(SWA, 0)]);
    let mut device_frees = HashMap::new();
    let mut host_frees = HashMap::new();
    // The SWA internal tier (1) outranks mamba (0): the cascade takes it.
    tc.cascade_evict_(
        a,
        SWA,
        &mut tracker,
        &mut device_frees,
        &mut host_frees,
        &mut Vec::new(),
        EvictLayer::Device,
    );
    assert!(!tc.arena.node(a).has_device_value(MAMBA));
    assert_eq!(tracker[&MAMBA], 1);
}

#[test]
fn mamba_triggered_cascade_spares_the_higher_tiers() {
    let mut tc = UnifiedTreeCore::<Vec<i64>>::new(
        CacheInitParams {
            page_size: 1,
            swa_sliding_window_size: Some(4),
            mamba_cache_chunk_size: Some(256),
            ..CacheInitParams::default()
        },
        vec![FULL, SWA, MAMBA],
    );
    let [a] = chain::<1>(&mut tc);
    tc.arena
        .set_device_value(a, FULL, Tensor::from_slice(&[10i64]));
    tc.arena
        .set_device_value(a, SWA, Tensor::from_slice(&[20i64]));
    let mut tracker = HashMap::from([(MAMBA, 0)]);
    let mut device_frees = HashMap::new();
    let mut host_frees = HashMap::new();
    tc.cascade_evict_(
        a,
        MAMBA,
        &mut tracker,
        &mut device_frees,
        &mut host_frees,
        &mut Vec::new(),
        EvictLayer::Device,
    );
    // FULL (2) and SWA (1) both outrank the mamba trigger (0).
    assert!(tc.arena.has_device_value(a, FULL));
    assert!(tc.arena.has_device_value(a, SWA));
    assert!(device_frees.is_empty());
}

#[test]
fn backup_host_build_carries_the_device_slot() {
    let mut tc = mamba_core(/* page_size = */ 1);
    let [a] = chain::<1>(&mut tc);
    set_mamba_device(&mut tc, a, 7);
    let transfers = tc
        .build_hicache_transfers(
            MAMBA,
            tc.arena.node(a).id,
            CacheTransferPhase::BackupHost,
            /* host_indices = */ None,
            /* token_ids = */ None,
            /* prefetch_tokens = */ 0,
            /* staging_tokens = */ 0,
            /* last_hash = */ None,
        )
        .expect("live test node")
        .unwrap();
    assert_eq!(transfers.len(), 1);
    assert_eq!(transfers[0].name, PoolName::Mamba);
    assert!(
        transfers[0]
            .device_indices
            .as_ref()
            .unwrap()
            .equal(&Tensor::from_slice(&[7i64]))
    );
    // A tombstone has nothing to back up.
    let [b] = [tc
        .arena
        .alloc_child(
            a,
            /* key = */ vec![9],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap()];
    assert!(
        tc.build_hicache_transfers(
            MAMBA,
            tc.arena.node(b).id,
            CacheTransferPhase::BackupHost,
            /* host_indices = */ None,
            /* token_ids = */ None,
            /* prefetch_tokens = */ 0,
            /* staging_tokens = */ 0,
            /* last_hash = */ None,
        )
        .expect("live test node")
        .is_none()
    );
}

#[test]
fn load_back_build_restores_the_host_only_node() {
    let mut tc = mamba_core(/* page_size = */ 1);
    let [a] = chain::<1>(&mut tc);
    set_mamba_host(&mut tc, a, 8);
    let transfers = tc
        .build_hicache_transfers(
            MAMBA,
            tc.arena.node(a).id,
            CacheTransferPhase::LoadBack,
            /* host_indices = */ None,
            /* token_ids = */ None,
            /* prefetch_tokens = */ 0,
            /* staging_tokens = */ 0,
            /* last_hash = */ None,
        )
        .expect("live test node")
        .unwrap();
    assert_eq!(transfers.len(), 1);
    assert!(
        transfers[0]
            .host_indices
            .as_ref()
            .unwrap()
            .equal(&Tensor::from_slice(&[8i64]))
    );
    assert_eq!(transfers[0].nodes_to_load, Some(vec![tc.arena.node(a).id]));
}

#[test]
fn load_back_build_skips_device_backed_and_bare_nodes() {
    let mut tc = mamba_core(/* page_size = */ 1);
    let [a, b] = chain::<2>(&mut tc);
    set_mamba_device(&mut tc, a, 7);
    for node in [a, b] {
        assert!(
            tc.build_hicache_transfers(
                MAMBA,
                tc.arena.node(node).id,
                CacheTransferPhase::LoadBack,
                /* host_indices = */ None,
                /* token_ids = */ None,
                /* prefetch_tokens = */ 0,
                /* staging_tokens = */ 0,
                /* last_hash = */ None,
            )
            .expect("live test node")
            .is_none()
        );
    }
}

#[test]
fn load_back_build_adds_the_per_request_cow_transfer() {
    let mut tc = mamba_core(/* page_size = */ 1);
    let [a] = chain::<1>(&mut tc);
    set_mamba_host(&mut tc, a, 8);
    let transfers = mamba_component()
        .build_hicache_transfers(
            &tc,
            a,
            CacheTransferPhase::LoadBack,
            /* mamba_pool_idx = */ Some(Tensor::from_slice(&[3i64]).squeeze()),
            /* host_indices = */ None,
            /* token_ids = */ None,
            /* prefetch_tokens = */ 0,
            /* staging_tokens = */ 0,
            /* last_hash = */ None,
        )
        .unwrap()
        .unwrap();
    assert_eq!(transfers.len(), 2);
    // The CoW transfer copies the host slot into the request's device slot.
    assert!(
        transfers[1]
            .device_indices
            .as_ref()
            .unwrap()
            .equal(&Tensor::from_slice(&[3i64]))
    );
    assert!(transfers[1].nodes_to_load.is_none());
}

fn host_only_params() -> CacheInitParams {
    CacheInitParams {
        page_size: 1,
        enable_hicache: true,
        mamba_cache_chunk_size: Some(256),
        mamba_host_only_checkpoint: true,
        ..CacheInitParams::default()
    }
}

#[test]
fn host_only_load_back_build_copies_into_the_request_slot_only() {
    let mut tc = UnifiedTreeCore::new(host_only_params(), vec![FULL, MAMBA]);
    let [a] = chain::<1>(&mut tc);
    set_mamba_host(&mut tc, a, 8);
    let component = MambaComponent::new(&host_only_params());
    let transfers = component
        .build_hicache_transfers(
            &tc,
            a,
            CacheTransferPhase::LoadBack,
            /* mamba_pool_idx = */ Some(Tensor::from_slice(&[3i64]).squeeze()),
            /* host_indices = */ None,
            /* token_ids = */ None,
            /* prefetch_tokens = */ 0,
            /* staging_tokens = */ 0,
            /* last_hash = */ None,
        )
        .unwrap()
        .unwrap();
    assert_eq!(transfers.len(), 1);
    assert!(
        transfers[0]
            .device_indices
            .as_ref()
            .unwrap()
            .equal(&Tensor::from_slice(&[3i64]))
    );
    assert!(transfers[0].nodes_to_load.is_none());
    assert!(
        component
            .build_hicache_transfers(
                &tc,
                a,
                CacheTransferPhase::LoadBack,
                /* mamba_pool_idx = */ None,
                /* host_indices = */ None,
                /* token_ids = */ None,
                /* prefetch_tokens = */ 0,
                /* staging_tokens = */ 0,
                /* last_hash = */ None,
            )
            .unwrap()
            .is_none()
    );
}

#[test]
fn host_only_load_back_commit_keeps_the_node_off_the_device_tier() {
    let mut tc = UnifiedTreeCore::new(host_only_params(), vec![FULL, MAMBA]);
    let [a] = chain::<1>(&mut tc);
    set_mamba_host(&mut tc, a, 8);
    tc.host_lru_list_mut(MAMBA).insert_mru(a);
    let mut cache_actions = Vec::new();
    tc.commit_hicache_transfers(
        tc.arena.node(a).id,
        CacheTransferPhase::LoadBack,
        HashMap::from([(
            MAMBA,
            vec![PoolTransfer {
                name: PoolName::Mamba,
                host_indices: Some(Tensor::from_slice(&[8i64])),
                device_indices: Some(Tensor::from_slice(&[3i64])),
                ..Default::default()
            }],
        )]),
        &mut cache_actions,
        None,
        None,
    )
    .expect("live test node");
    assert!(tc.arena.node(a).try_device_value(MAMBA).is_none());
    assert!(tc.host_lru_list(MAMBA).in_list(Some(a)));
    assert!(!tc.device_lru_list(MAMBA).in_list(Some(a)));
    assert_eq!(tc.evictable_size_(MAMBA), 0);
    assert!(cache_actions.is_empty());
}

#[test]
fn backup_host_commit_stores_the_host_slot_once() {
    let mut tc = mamba_core(/* page_size = */ 1);
    let [a] = chain::<1>(&mut tc);
    let mut cache_actions = Vec::new();
    tc.commit_hicache_transfers(
        tc.arena.node(a).id,
        CacheTransferPhase::BackupHost,
        HashMap::from([(
            MAMBA,
            vec![PoolTransfer {
                name: PoolName::Mamba,
                host_indices: Some(Tensor::from_slice(&[30i64])),
                ..Default::default()
            }],
        )]),
        &mut cache_actions,
        None,
        None,
    )
    .expect("live test node");
    assert!(
        tc.arena
            .node(a)
            .try_host_value(MAMBA)
            .unwrap()
            .equal(&Tensor::from_slice(&[30i64]))
    );
    // A second backup keeps the existing host slot.
    tc.commit_hicache_transfers(
        tc.arena.node(a).id,
        CacheTransferPhase::BackupHost,
        HashMap::from([(
            MAMBA,
            vec![PoolTransfer {
                name: PoolName::Mamba,
                host_indices: Some(Tensor::from_slice(&[31i64])),
                ..Default::default()
            }],
        )]),
        &mut cache_actions,
        None,
        None,
    )
    .expect("live test node");
    assert!(
        tc.arena
            .node(a)
            .try_host_value(MAMBA)
            .unwrap()
            .equal(&Tensor::from_slice(&[30i64]))
    );
    assert!(cache_actions.is_empty());
}

#[test]
fn load_back_commit_moves_the_node_onto_the_device_tier() {
    let mut tc = mamba_core(/* page_size = */ 1);
    let [a] = chain::<1>(&mut tc);
    set_mamba_host(&mut tc, a, 8);
    tc.host_lru_list_mut(MAMBA).insert_mru(a);
    let mut cache_actions = Vec::new();
    tc.commit_hicache_transfers(
        tc.arena.node(a).id,
        CacheTransferPhase::LoadBack,
        HashMap::from([(
            MAMBA,
            vec![PoolTransfer {
                name: PoolName::Mamba,
                host_indices: Some(Tensor::from_slice(&[8i64])),
                device_indices: Some(Tensor::from_slice(&[40i64])),
                ..Default::default()
            }],
        )]),
        &mut cache_actions,
        None,
        None,
    )
    .expect("live test node");
    assert!(
        tc.arena
            .node(a)
            .try_device_value(MAMBA)
            .unwrap()
            .equal(&Tensor::from_slice(&[40i64]))
    );
    assert!(!tc.host_lru_list(MAMBA).in_list(Some(a)));
    assert!(tc.device_lru_list(MAMBA).in_list(Some(a)));
    assert_eq!(tc.evictable_size_(MAMBA), 1);
    assert!(cache_actions.is_empty());
}

#[test]
fn mamba_device_eviction_preserves_a_locked_load_back_destination() {
    let mut tc = mamba_core(/* page_size = */ 1);
    tc.is_write_back = true;
    let [n] = chain::<1>(&mut tc);
    set_full_host(&mut tc, n, 10);
    set_mamba_host(&mut tc, n, 20);
    let (kv_xfer, mut comp_xfers) = tc
        .build_load_back_spec(tc.arena.node(n).id, /* req = */ None)
        .expect("live test node");
    comp_xfers.get_mut(&MAMBA).unwrap()[0].device_indices = Some(Tensor::from_slice(&[40i64]));
    tc.commit_load_back(
        tc.arena.node(n).id,
        Tensor::from_slice(&[30i64]),
        kv_xfer,
        comp_xfers,
    )
    .expect("live test node");
    let receipt = tc
        .inc_lock_ref(tc.arena.node(n).id, ComponentSet::EMPTY)
        .expect("live test node");

    tc.evict_device_start(MAMBA, /* request_cnt = */ 1);
    let (next, _) = tc.evict_device_next_node(MAMBA, &HashMap::new());
    assert_eq!(next, None);
    tc.evict_device_end(MAMBA);
    assert!(tc.arena.has_device_value(n, MAMBA));

    tc.dec_lock_ref(tc.arena.node(n).id, &receipt.to_dec_params(), false)
        .expect("live test node");
    tc.finish_load_back(tc.arena.node(n).id)
        .expect("live test node");
    tc.evict_device_start(MAMBA, /* request_cnt = */ 1);
    let (next, _) = tc.evict_device_next_node(MAMBA, &HashMap::new());
    assert_eq!(next, Some(tc.arena.node(n).id));
    tc.evict_device_end(MAMBA);
}

fn check_mamba_device_restored_during_full_load_back(pin_ancestor: bool) {
    let mut tc = mamba_core(/* page_size = */ 1);
    tc.is_write_back = true;
    tc.enable_hicache = true;
    let [a, b] = chain::<2>(&mut tc);
    let [a_id, b_id] = [a, b].map(|idx| tc.arena.node(idx).id);
    for (idx, full, mamba) in [(a, 10, 20), (b, 11, 21)] {
        set_full_host(&mut tc, idx, full);
        set_mamba_host(&mut tc, idx, mamba);
        tc.host_lru_list_mut(MAMBA).insert_mru(idx);
        tc.update_evictable_leaf_sets_(idx);
    }
    let release_params = |receipt: IncLockRefResult| receipt.to_dec_params();
    let host_lock = release_params(tc.inc_host_lock_ref(b_id).unwrap());
    let temporary_lock = release_params(tc.inc_lock_ref(b_id, ComponentSet::EMPTY).unwrap());
    let (full, mut transfers) = tc.build_load_back_spec(b_id, None).unwrap();
    assert_eq!(full.nodes_to_load, Some(vec![a_id, b_id]));
    assert_eq!(transfers[&MAMBA][0].nodes_to_load, Some(vec![b_id]));
    transfers.get_mut(&MAMBA).unwrap()[0].device_indices = Some(Tensor::from_slice(&[40i64]));
    tc.dec_lock_ref(b_id, &temporary_lock, false).unwrap();
    tc.commit_load_back(b_id, Tensor::from_slice(&[30i64, 31]), full, transfers)
        .unwrap();
    let pending_lock = release_params(tc.inc_lock_ref(b_id, ComponentSet::EMPTY).unwrap());
    assert!(!tc.arena.has_device_value(a, MAMBA));

    // A separate request restores A after the transfer selected only B's
    // Mamba destination. A's Full row is still part of that pending load.
    tc.insert(&insert_params_mamba(&vec![1], &[90], Some(41)));
    assert!(
        tc.arena
            .device_value(a, MAMBA)
            .equal(&Tensor::from_slice(&[41i64]))
    );
    assert!(tc.arena.node(a).is_load_back_pending());
    assert_eq!(tc.arena.device_lock_ref(a, MAMBA), 0);
    assert_eq!(tc.arena.device_lock_ref(b, MAMBA), 1);
    let ancestor_lock =
        pin_ancestor.then(|| release_params(tc.inc_lock_ref(a_id, ComponentSet::EMPTY).unwrap()));
    let active: Vec<_> = ancestor_lock.iter().map(|_| (a_id as i64, a_id)).collect();
    tc.sanity_check(&active, &[(b_id as i64, b_id)]);

    tc.evict_device_start(MAMBA, 1);
    let (next, step) = tc.evict_device_next_node(MAMBA, &HashMap::new());
    tc.evict_device_end(MAMBA);
    assert_eq!(next, None);
    assert_eq!(step.mamba_backup_node_id, None);
    assert_eq!(
        step.tracker.get(&MAMBA).copied().unwrap_or(0),
        usize::from(!pin_ancestor)
    );
    assert!(step.host_frees.is_empty());
    if pin_ancestor {
        assert!(step.device_frees.is_empty());
    } else {
        assert_eq!(step.device_frees.len(), 1);
        assert_eq!(step.device_frees[&MAMBA].len(), 1);
        assert!(step.device_frees[&MAMBA][0].equal(&Tensor::from_slice(&[41i64])));
    }
    assert_eq!(tc.arena.has_device_value(a, MAMBA), pin_ancestor);
    assert!(
        tc.arena
            .device_value(b, MAMBA)
            .equal(&Tensor::from_slice(&[40i64]))
    );
    assert!(
        tc.arena
            .device_value(a, FULL)
            .equal(&Tensor::from_slice(&[30i64]))
    );
    assert!(
        tc.arena
            .device_value(b, FULL)
            .equal(&Tensor::from_slice(&[31i64]))
    );
    tc.sanity_check(&active, &[(b_id as i64, b_id)]);

    // The controller synchronizes the DMA before releasing this receipt.
    tc.dec_lock_ref(b_id, &pending_lock, false).unwrap();
    tc.dec_host_lock_ref(b_id, &host_lock).unwrap();
    tc.finish_load_back(b_id).unwrap();
    tc.evict_device_start(MAMBA, 1);
    let (next, _) = tc.evict_device_next_node(MAMBA, &HashMap::new());
    tc.evict_device_end(MAMBA);
    assert_eq!(next, Some(b_id));
    if let Some(params) = ancestor_lock {
        tc.dec_lock_ref(a_id, &params, false).unwrap();
    }
    tc.sanity_check(&[], &[]);
}

#[test]
fn mamba_device_eviction_reclaims_state_restored_during_full_load_back() {
    check_mamba_device_restored_during_full_load_back(false);
}

#[test]
fn mamba_device_eviction_preserves_pins_during_full_load_back() {
    check_mamba_device_restored_during_full_load_back(true);
}

fn check_mamba_host_eviction_during_full_load_back(lock_ancestor_host: bool) {
    let mut tc = mamba_core(/* page_size = */ 1);
    tc.is_write_back = true;
    tc.enable_hicache = true;
    let [a, b] = chain::<2>(&mut tc);
    let a_id = tc.arena.node(a).id;
    let b_id = tc.arena.node(b).id;
    set_full_host(&mut tc, a, 10);
    set_full_host(&mut tc, b, 11);
    set_mamba_host(&mut tc, a, 20);
    set_mamba_host(&mut tc, b, 21);
    tc.host_lru_list_mut(MAMBA).insert_mru(a);
    tc.host_lru_list_mut(MAMBA).insert_mru(b);
    tc.update_evictable_leaf_sets_(a);
    tc.update_evictable_leaf_sets_(b);
    let release_params = |receipt: IncLockRefResult| receipt.to_dec_params();
    let ancestor_host_lock = lock_ancestor_host
        .then(|| release_params(tc.inc_host_lock_ref(a_id).expect("live ancestor")));
    // Mirror the controller: protect host sources, build under a temporary
    // device lock, then replace that lock after committing the allocated rows.
    let host_lock = release_params(tc.inc_host_lock_ref(b_id).expect("live anchor"));
    let before_lock = release_params(
        tc.inc_lock_ref(b_id, ComponentSet::EMPTY)
            .expect("live anchor"),
    );
    let (kv_xfer, mut comp_xfers) = tc
        .build_load_back_spec(b_id, /* req = */ None)
        .expect("live anchor");
    assert_eq!(kv_xfer.nodes_to_load, Some(vec![a_id, b_id]));
    let mamba_xfer = &mut comp_xfers.get_mut(&MAMBA).unwrap()[0];
    assert_eq!(mamba_xfer.nodes_to_load, Some(vec![b_id]));
    assert!(
        mamba_xfer
            .host_indices
            .as_ref()
            .unwrap()
            .equal(&Tensor::from_slice(&[21i64]))
    );
    mamba_xfer.device_indices = Some(Tensor::from_slice(&[40i64]));
    tc.dec_lock_ref(b_id, &before_lock, false)
        .expect("live anchor");
    tc.commit_load_back(b_id, Tensor::from_slice(&[30i64, 31]), kv_xfer, comp_xfers)
        .expect("live anchor");
    let pending_lock = release_params(
        tc.inc_lock_ref(b_id, ComponentSet::EMPTY)
            .expect("live anchor"),
    );
    assert!(tc.arena.node(a).is_load_back_pending());
    assert!(tc.arena.node(b).is_load_back_pending());
    assert_eq!(
        tc.arena.host_lock_ref(a, MAMBA),
        u32::from(lock_ancestor_host)
    );
    assert_eq!(tc.arena.host_lock_ref(b, MAMBA), 1);
    tc.sanity_check(&[], &[(b_id as i64, b_id)]);

    let result = tc.drive_host_eviction(MAMBA, /* num_tokens = */ 1);
    assert_eq!(result.tracker[&MAMBA], usize::from(!lock_ancestor_host));
    assert!(result.device_frees.is_empty());
    if lock_ancestor_host {
        assert!(result.host_frees.is_empty());
    } else {
        assert_eq!(result.host_frees.len(), 1);
        assert!(result.host_frees[&MAMBA][0].equal(&Tensor::from_slice(&[20i64])));
    }
    assert_eq!(tc.arena.has_host_value(a, MAMBA), lock_ancestor_host);
    assert!(tc.arena.has_host_value(b, MAMBA));
    // The Full transfer still owns both sources even when A's unused Mamba
    // host slot can be reclaimed independently.
    let full_pressure = tc.drive_host_eviction(FULL, 2);
    assert_eq!(full_pressure.tracker[&FULL], 0);
    assert!(full_pressure.host_frees.is_empty());
    assert!(tc.arena.has_host_value(a, FULL));
    assert!(tc.arena.has_host_value(b, FULL));
    tc.sanity_check(&[], &[(b_id as i64, b_id)]);

    tc.dec_lock_ref(b_id, &pending_lock, false)
        .expect("live anchor");
    tc.dec_host_lock_ref(b_id, &host_lock).expect("live anchor");
    tc.finish_load_back(b_id).expect("live anchor");
    if let Some(params) = ancestor_host_lock {
        tc.dec_host_lock_ref(a_id, &params).expect("live ancestor");
    }
    let result = tc.drive_host_eviction(MAMBA, /* num_tokens = */ 1);
    assert_eq!(result.tracker[&MAMBA], usize::from(lock_ancestor_host));
    if lock_ancestor_host {
        assert_eq!(result.host_frees[&MAMBA].len(), 1);
        assert!(result.host_frees[&MAMBA][0].equal(&Tensor::from_slice(&[20i64])));
    } else {
        assert!(result.host_frees.is_empty());
    }
    assert!(!tc.arena.has_host_value(a, MAMBA));
    assert!(tc.arena.has_host_value(b, MAMBA));
    assert!(!tc.arena.node(a).is_load_back_pending());
    assert!(!tc.arena.node(b).is_load_back_pending());
    tc.sanity_check(&[], &[]);
}

#[test]
fn mamba_host_eviction_reclaims_unused_ancestor_during_full_load_back() {
    check_mamba_host_eviction_during_full_load_back(false);
}

#[test]
fn mamba_host_eviction_preserves_locked_ancestor_during_full_load_back() {
    check_mamba_host_eviction_during_full_load_back(true);
}

#[test]
fn backup_storage_commit_is_a_noop() {
    let mut tc = mamba_core(/* page_size = */ 1);
    let [a] = chain::<1>(&mut tc);
    set_mamba_host(&mut tc, a, 8);
    let mut cache_actions = Vec::new();
    tc.commit_hicache_transfers(
        tc.arena.node(a).id,
        CacheTransferPhase::BackupStorage,
        HashMap::from([(
            MAMBA,
            vec![PoolTransfer {
                name: PoolName::Mamba,
                host_indices: Some(Tensor::from_slice(&[8i64])),
                ..Default::default()
            }],
        )]),
        &mut cache_actions,
        None,
        None,
    )
    .expect("live test node");
    assert!(tc.arena.node(a).has_host_value(MAMBA));
    assert!(cache_actions.is_empty());
}

#[test]
fn backup_storage_build_keys_the_trailing_hash() {
    let mut tc = mamba_core(/* page_size = */ 1);
    let [a] = chain::<1>(&mut tc);
    // No host value yet: nothing to publish.
    assert!(
        tc.build_hicache_transfers(
            MAMBA,
            tc.arena.node(a).id,
            CacheTransferPhase::BackupStorage,
            /* host_indices = */ None,
            /* token_ids = */ None,
            /* prefetch_tokens = */ 0,
            /* staging_tokens = */ 0,
            /* last_hash = */ None,
        )
        .expect("live test node")
        .is_none()
    );
    set_mamba_host(&mut tc, a, 8);
    // Host value but no hash chain: still nothing.
    assert!(
        tc.build_hicache_transfers(
            MAMBA,
            tc.arena.node(a).id,
            CacheTransferPhase::BackupStorage,
            /* host_indices = */ None,
            /* token_ids = */ None,
            /* prefetch_tokens = */ 0,
            /* staging_tokens = */ 0,
            /* last_hash = */ None,
        )
        .expect("live test node")
        .is_none()
    );
    tc.arena.node_mut(a).hash_value = Some(vec!["h0".to_string(), "h1".to_string()]);
    let transfers = tc
        .build_hicache_transfers(
            MAMBA,
            tc.arena.node(a).id,
            CacheTransferPhase::BackupStorage,
            /* host_indices = */ None,
            /* token_ids = */ None,
            /* prefetch_tokens = */ 0,
            /* staging_tokens = */ 0,
            /* last_hash = */ None,
        )
        .expect("live test node")
        .unwrap();
    assert_eq!(transfers.len(), 1);
    assert_eq!(transfers[0].keys, Some(vec!["h1".to_string()]));
    assert_eq!(transfers[0].hit_policy, PoolHitPolicy::TrailingPages);
    assert!(
        transfers[0]
            .host_indices
            .as_ref()
            .unwrap()
            .equal(&Tensor::from_slice(&[8i64]))
    );
}

#[test]
fn prefetch_build_carries_a_placeholder_key_for_the_planned_slot() {
    let tc = mamba_core(/* page_size = */ 1);
    let root_id = tc.arena.node(tc.arena.root()).id;
    let build = |staging_tokens: usize| {
        tc.build_hicache_transfers(
            MAMBA,
            root_id,
            CacheTransferPhase::Prefetch,
            /* host_indices = */ None,
            /* token_ids = */ None,
            /* prefetch_tokens = */ 0,
            /* staging_tokens = */ staging_tokens,
            /* last_hash = */ None,
        )
        .expect("live test node")
    };
    let transfers = build(1).unwrap();
    assert_eq!(transfers.len(), 1);
    assert_eq!(transfers[0].keys, Some(vec!["__placeholder__".to_string()]));
    assert_eq!(transfers[0].hit_policy, PoolHitPolicy::TrailingPages);
    assert!(transfers[0].host_indices.is_none());
    assert!(build(0).is_none());
}

#[test]
fn prefetch_commit_attaches_the_loaded_slot_to_the_inserted_node() {
    let mut tc = mamba_core(/* page_size = */ 1);
    tc.set_hicache_enabled();
    let root = tc.arena.root();
    let target = tc
        .insert_host(
            tc.arena.node(root).id,
            /* extra_key = */ None,
            vec![1],
            Tensor::from_slice(&[100i64]),
            vec!["h0".to_string()],
        )
        .expect("live test node")
        .inserted_host_node
        .unwrap();
    let mut insert_result = InsertResult {
        total_len: 1,
        inserted_host_node: Some(target),
        ..InsertResult::default()
    };
    let mut cache_actions = Vec::new();
    tc.commit_hicache_transfers(
        tc.arena.node(root).id,
        CacheTransferPhase::Prefetch,
        HashMap::from([(
            MAMBA,
            vec![PoolTransfer {
                name: PoolName::Mamba,
                host_indices: Some(Tensor::from_slice(&[50i64])),
                ..Default::default()
            }],
        )]),
        &mut cache_actions,
        Some(&mut insert_result),
        Some(&PoolTransferResult {
            kv_hit_pages: 1,
            extra_pool_hit_pages: HashMap::from([(PoolName::Mamba, 1)]),
        }),
    )
    .expect("live test node");
    assert!(
        tc.arena
            .node(tc.arena.resolve(target).expect("live test node"))
            .try_host_value(MAMBA)
            .unwrap()
            .equal(&Tensor::from_slice(&[50i64]))
    );
    assert!(
        tc.host_lru_list(MAMBA)
            .in_list(Some(tc.arena.resolve(target).expect("live test node")))
    );
    assert!(!insert_result.mamba_exist);
    assert!(cache_actions.is_empty());
}

#[test]
fn prefetch_commit_frees_the_buffer_when_it_cannot_attach() {
    let mut tc = mamba_core(/* page_size = */ 1);
    tc.set_hicache_enabled();
    let root = tc.arena.root();
    let target = tc
        .insert_host(
            tc.arena.node(root).id,
            /* extra_key = */ None,
            vec![1],
            Tensor::from_slice(&[100i64]),
            vec!["h0".to_string()],
        )
        .expect("live test node")
        .inserted_host_node
        .unwrap();
    // Not loaded: the buffer frees and the caller keeps its slot flag.
    let mut insert_result = InsertResult {
        total_len: 1,
        inserted_host_node: Some(target),
        ..InsertResult::default()
    };
    let mut cache_actions = Vec::new();
    tc.commit_hicache_transfers(
        tc.arena.node(root).id,
        CacheTransferPhase::Prefetch,
        HashMap::from([(
            MAMBA,
            vec![PoolTransfer {
                name: PoolName::Mamba,
                host_indices: Some(Tensor::from_slice(&[50i64])),
                ..Default::default()
            }],
        )]),
        &mut cache_actions,
        Some(&mut insert_result),
        Some(&PoolTransferResult {
            kv_hit_pages: 1,
            extra_pool_hit_pages: HashMap::new(),
        }),
    )
    .expect("live test node");
    assert!(
        !tc.arena
            .node(tc.arena.resolve(target).expect("live test node"))
            .has_host_value(MAMBA)
    );
    assert!(insert_result.mamba_exist);
    let FreeComponentHostSlot {
        component_type,
        host_indices,
    } = expect_action::<FreeComponentHostSlot>(cache_actions[0].as_ref());
    assert_eq!(*component_type, MAMBA);
    assert!(host_indices[0].equal(&Tensor::from_slice(&[50i64])));

    // An already-hosted target frees the buffer too.
    let target_idx = tc.arena.resolve(target).expect("live test node");
    set_mamba_host(&mut tc, target_idx, 8);
    let mut insert_result = InsertResult {
        total_len: 1,
        inserted_host_node: Some(target),
        ..InsertResult::default()
    };
    let mut cache_actions = Vec::new();
    tc.commit_hicache_transfers(
        tc.arena.node(root).id,
        CacheTransferPhase::Prefetch,
        HashMap::from([(
            MAMBA,
            vec![PoolTransfer {
                name: PoolName::Mamba,
                host_indices: Some(Tensor::from_slice(&[51i64])),
                ..Default::default()
            }],
        )]),
        &mut cache_actions,
        Some(&mut insert_result),
        Some(&PoolTransferResult {
            kv_hit_pages: 1,
            extra_pool_hit_pages: HashMap::from([(PoolName::Mamba, 1)]),
        }),
    )
    .expect("live test node");
    assert!(insert_result.mamba_exist);
    assert_eq!(cache_actions.len(), 1);
    assert!(
        tc.arena
            .node(tc.arena.resolve(target).expect("live test node"))
            .try_host_value(MAMBA)
            .unwrap()
            .equal(&Tensor::from_slice(&[8i64]))
    );
}

#[test]
fn new_combines_the_chunk_and_tree_page_grids() {
    let component = MambaComponent::new(&CacheInitParams {
        page_size: 6,
        mamba_cache_chunk_size: Some(4),
        ..CacheInitParams::default()
    });
    assert_eq!(component.mamba_checkpoint_grid, 12);
}

#[test]
#[should_panic(expected = "requires mamba_cache_chunk_size")]
fn new_panics_without_a_chunk_size() {
    MambaComponent::new(&CacheInitParams::default());
}

#[test]
fn evict_excess_path_states_counts_host_only_checkpoints() {
    let mut tc = UnifiedTreeCore::new(
        CacheInitParams {
            page_size: 1,
            enable_hicache: true,
            mamba_cache_chunk_size: Some(256),
            mamba_max_states_per_path: Some(1),
            mamba_host_only_checkpoint: true,
            ..CacheInitParams::default()
        },
        vec![FULL, MAMBA],
    );
    let [a, b] = chain::<2>(&mut tc);
    set_mamba_host(&mut tc, a, 7);
    set_mamba_host(&mut tc, b, 8);
    tc.host_lru_list_mut(MAMBA).insert_mru(a);
    tc.host_lru_list_mut(MAMBA).insert_mru(b);
    let mut result = tc
        .evict_excess_path_states(tc.arena.node(b).id)
        .expect("live test node");
    let freed = result
        .host_frees
        .remove(&MAMBA)
        .expect("the excess host checkpoint frees its slot");
    assert_eq!(freed.len(), 1);
    assert!(freed[0].equal(&Tensor::from_slice(&[7i64])));
    assert!(tc.arena.node(a).try_host_value(MAMBA).is_none());
    assert!(tc.arena.node(b).try_host_value(MAMBA).is_some());
}

#[test]
fn evict_excess_path_states_removes_the_shallowest_states_beyond_the_cap() {
    let mut tc = mamba_core_with_cap(2);
    let [a, b, c] = chain::<3>(&mut tc);
    set_mamba_device(&mut tc, a, 7);
    set_mamba_device(&mut tc, b, 8);
    set_mamba_device(&mut tc, c, 9);
    let mut result = tc
        .evict_excess_path_states(tc.arena.node(c).id)
        .expect("live test node");
    let freed = result
        .device_frees
        .remove(&MAMBA)
        .expect("the excess state frees its slot");
    assert_eq!(freed.len(), 1);
    assert!(freed[0].equal(&Tensor::from_slice(&[7i64])));
    assert!(result.host_frees.is_empty());
    assert!(tc.arena.node(a).try_device_value(MAMBA).is_none());
    assert!(tc.arena.node(b).try_device_value(MAMBA).is_some());
    assert!(tc.arena.node(c).try_device_value(MAMBA).is_some());
}

#[test]
fn evict_excess_path_states_preserves_forks_locked_nodes_and_the_tail() {
    let mut tc = mamba_core_with_cap(1);
    let [a, b, c] = chain::<3>(&mut tc);
    set_mamba_device(&mut tc, a, 7);
    set_mamba_device(&mut tc, b, 8);
    set_mamba_device(&mut tc, c, 9);
    // a forks; b is locked: the cap is soft and neither state is removed.
    tc.arena
        .alloc_child(
            a,
            /* key = */ vec![9],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    tc.arena
        .node_mut(b)
        .set_lock_ref_(ValueSlotIdx::device(MAMBA), 1);
    let result = tc
        .evict_excess_path_states(tc.arena.node(c).id)
        .expect("live test node");
    assert!(result.device_frees.is_empty());
    assert!(result.host_frees.is_empty());
    assert!(tc.arena.node(a).try_device_value(MAMBA).is_some());
    assert!(tc.arena.node(b).try_device_value(MAMBA).is_some());
    assert!(tc.arena.node(c).try_device_value(MAMBA).is_some());
}

#[test]
fn evict_excess_path_states_preserves_nearest_checkpoint_above_unaligned_fork() {
    // h0 -> h1 -> stateless fork -> mid -> tail
    let mut tc = mamba_core_with_cap(1);
    let [h0, h1, fork, mid, tail] = chain::<5>(&mut tc);
    set_mamba_device(&mut tc, h0, 7);
    set_mamba_device(&mut tc, h1, 8);
    tc.arena
        .alloc_child(
            fork,
            /* key = */ vec![99],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    set_mamba_device(&mut tc, mid, 9);
    set_mamba_device(&mut tc, tail, 10);

    let mut result = tc
        .evict_excess_path_states(tc.arena.node(tail).id)
        .expect("live test node");
    let freed = result
        .device_frees
        .remove(&MAMBA)
        .expect("h0 and mid should be evicted");
    assert_eq!(freed.len(), 2);
    assert!(freed[0].equal(&Tensor::from_slice(&[7i64])));
    assert!(freed[1].equal(&Tensor::from_slice(&[9i64])));
    assert!(result.host_frees.is_empty());
    assert!(tc.arena.node(h0).try_device_value(MAMBA).is_none());
    assert!(tc.arena.node(h1).try_device_value(MAMBA).is_some());
    assert!(tc.arena.node(mid).try_device_value(MAMBA).is_none());
    assert!(tc.arena.node(tail).try_device_value(MAMBA).is_some());
}

#[test]
fn evict_excess_path_states_without_a_cap_is_a_no_op() {
    let mut tc = mamba_core(/* page_size = */ 1);
    let [a, b] = chain::<2>(&mut tc);
    set_mamba_device(&mut tc, a, 7);
    set_mamba_device(&mut tc, b, 8);
    let result = tc
        .evict_excess_path_states(tc.arena.node(b).id)
        .expect("live test node");
    assert!(result.device_frees.is_empty());
    assert!(result.host_frees.is_empty());
    assert!(tc.arena.node(a).try_device_value(MAMBA).is_some());
}

// a: host-only state (in the host LRU), b: device + host copy, c: the device tail.
fn capped_path_with_host_copies() -> (UnifiedTreeCore<Vec<i64>>, [NodeIdx_; 3]) {
    let mut tc = mamba_core_with_cap(1);
    tc.set_hicache_enabled();
    let [a, b, c] = chain::<3>(&mut tc);
    set_mamba_host(&mut tc, a, 70);
    tc.host_lru_list_mut(MAMBA).insert_mru(a);
    set_mamba_device(&mut tc, b, 8);
    set_mamba_host(&mut tc, b, 80);
    set_mamba_device(&mut tc, c, 9);
    (tc, [a, b, c])
}

#[test]
fn evict_excess_path_states_leaves_host_copies_without_host_counting() {
    let (mut tc, [a, b, c]) = capped_path_with_host_copies();
    let result = tc
        .evict_excess_path_states(tc.arena.node(c).id)
        .expect("live test node");
    assert_eq!(result.device_frees[&MAMBA].len(), 1);
    assert!(result.host_frees.is_empty());
    assert!(tc.arena.node(a).has_host_value(MAMBA));
    assert!(!tc.arena.node(b).has_device_value(MAMBA));
    assert!(tc.arena.node(b).has_host_value(MAMBA));
    // The capped state's host copy becomes the host LRU's most recent entry.
    assert_eq!(lru_order(tc.host_lru_list(MAMBA)), vec![b, a]);
}

#[test]
fn evict_excess_path_states_counts_and_frees_host_copies_when_counting_host() {
    let (mut tc, [a, b, c]) = capped_path_with_host_copies();
    tc.set_mamba_path_cap_counts_host(true);
    let mut result = tc
        .evict_excess_path_states(tc.arena.node(c).id)
        .expect("live test node");
    let device = result.device_frees.remove(&MAMBA).unwrap();
    assert_eq!(device.len(), 1);
    assert!(device[0].equal(&Tensor::from_slice(&[8i64])));
    let host = result.host_frees.remove(&MAMBA).unwrap();
    assert_eq!(host.len(), 2);
    assert!(host[0].equal(&Tensor::from_slice(&[70i64])));
    assert!(host[1].equal(&Tensor::from_slice(&[80i64])));
    for node in [a, b] {
        assert!(!tc.arena.node(node).has_device_value(MAMBA));
        assert!(!tc.arena.node(node).has_host_value(MAMBA));
    }
    assert!(tc.arena.node(c).has_device_value(MAMBA));
    assert!(lru_order(tc.host_lru_list(MAMBA)).is_empty());
}

#[test]
fn evict_excess_path_states_keeps_host_copies_that_are_locked_or_in_flight() {
    type Guard = fn(&mut UnifiedTreeCore<Vec<i64>>, NodeIdx_);
    let guards: [(&str, Guard); 3] = [
        ("host_lock", |tc, a| {
            tc.arena
                .node_mut(a)
                .set_lock_ref_(ValueSlotIdx::host(MAMBA), 1);
        }),
        ("backup", |tc, a| {
            tc.arena.node_mut(a).write_through_pending_id = Some(1);
        }),
        ("load_back", |tc, a| {
            tc.arena.node_mut(a).load_back_pending_id = Some(1);
        }),
    ];
    for (guard, set_guard) in guards {
        let (mut tc, [a, b, c]) = capped_path_with_host_copies();
        tc.set_mamba_path_cap_counts_host(true);
        set_guard(&mut tc, a);
        let result = tc
            .evict_excess_path_states(tc.arena.node(c).id)
            .expect("live test node");
        assert!(tc.arena.node(a).has_host_value(MAMBA), "{guard}");
        // b still goes: the guarded copy does not count as a removal.
        assert_eq!(result.host_frees[&MAMBA].len(), 1, "{guard}");
        assert!(!tc.arena.node(b).has_host_value(MAMBA), "{guard}");
        assert!(tc.arena.node(c).has_device_value(MAMBA), "{guard}");
    }
}

#[test]
fn insert_commit_emits_the_path_cap_action_only_when_capped() {
    let mut tc = mamba_core_with_cap(1);
    let result = tc.insert(&insert_params_mamba(&vec![1, 2], &[10, 11], Some(7)));
    let leaf = tc
        .match_prefix(&match_params(&vec![1, 2]))
        .best_match_node_id;
    let [action] = result.cache_actions.as_slice() else {
        panic!(
            "expected one MambaEvictExcessPathStates, got {:?}",
            action_kinds(&result.cache_actions)
        );
    };
    let MambaEvictExcessPathStates { tail_node_id } =
        expect_action::<MambaEvictExcessPathStates>(action.as_ref());
    assert_eq!(*tail_node_id, leaf);

    let mut uncapped = mamba_core(/* page_size = */ 1);
    let result = uncapped.insert(&insert_params_mamba(&vec![1, 2], &[10, 11], Some(7)));
    assert!(result.cache_actions.is_empty());
}

#[test]
fn swa_evict_on_a_full_locked_leaf_sweeps_mamba_and_spares_full() {
    let mut tc = UnifiedTreeCore::<Vec<i64>>::new(
        CacheInitParams {
            page_size: 1,
            swa_sliding_window_size: Some(4),
            mamba_cache_chunk_size: Some(256),
            ..CacheInitParams::default()
        },
        vec![FULL, SWA, MAMBA],
    );
    let [a] = chain::<1>(&mut tc);
    tc.arena
        .set_device_value(a, FULL, Tensor::from_slice(&[10i64]));
    tc.set_component_device_value(tc.arena.node(a).id, SWA, Tensor::from_slice(&[20i64]))
        .expect("live test node");
    set_mamba_device(&mut tc, a, 7);
    // The held Full lock keeps the leaf out of the D-leaf set.
    tc.arena
        .node_mut(a)
        .set_lock_ref_(ValueSlotIdx::device(FULL), 1);
    tc.update_evictable_leaf_sets_(a);
    assert!(!tc.evictable_device_leaves.contains(a));
    let mut tracker = HashMap::from([(FULL, 0), (SWA, 0), (MAMBA, 0)]);
    let mut device_frees = HashMap::new();
    let mut host_frees = HashMap::new();
    tc.evict_device_start(SWA, /* request_cnt = */ 10);
    let (next, step) = tc.evict_device_next_node(SWA, &tracker);
    accumulate_step(step, &mut tracker, &mut device_frees, &mut host_frees);
    assert_eq!(next, None);
    tc.evict_device_end(SWA);
    // The walk tombstoned SWA inline and cascaded the lower-tier mamba slot.
    assert!(!tc.arena.has_device_value(a, SWA));
    assert!(!tc.arena.node(a).has_device_value(MAMBA));
    assert_eq!(tracker[&SWA], 1);
    assert_eq!(tracker[&MAMBA], 1);
    assert!(device_frees[&SWA][0].equal(&Tensor::from_slice(&[10i64])));
    assert!(device_frees[&MAMBA][0].equal(&Tensor::from_slice(&[7i64])));
    // The higher-tier locked Full is spared and pins the node in the tree.
    assert!(
        tc.arena
            .device_value(a, FULL)
            .equal(&Tensor::from_slice(&[10i64]))
    );
    assert_eq!(tc.arena.device_lock_ref(a, FULL), 1);
    assert_eq!(tc.arena.len(), 2);
    assert!(!tc.device_lru_list(SWA).in_list(Some(a)));
    assert!(!tc.device_lru_list(MAMBA).in_list(Some(a)));
    assert!(!tc.evictable_device_leaves.contains(a));
    assert_eq!(tc.evictable_size_(SWA), 0);
    assert_eq!(tc.evictable_size_(MAMBA), 0);
}

#[test]
fn host_only_mamba_anchor_disables_branching_under_hicache() {
    // Without hicache, the mamba-less walk reports the chunk-aligned branch point.
    let mut plain = mamba_core_with_chunk(/* page_size = */ 1, /* chunk = */ 3);
    let root = plain.arena.root();
    let n = plain
        .arena
        .alloc_child(
            root,
            /* key = */ vec![1, 2, 3, 4],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    plain
        .arena
        .set_device_value(n, FULL, Tensor::from_slice(&[10i64, 11, 12, 13]));
    let result = plain.match_prefix(&match_params(&vec![1, 2, 3, 4]));
    assert_eq!(result.best_match_node_id, plain.arena.node(root).id);
    assert_eq!(result.last_device_node_id, plain.arena.node(root).id);
    assert_eq!(result.mamba_branching_seqlen, Some(3));

    // HiCache: the host-only anchor advances the best match; no branch point.
    let mut tc = mamba_core_with_chunk(/* page_size = */ 1, /* chunk = */ 3);
    tc.set_hicache_enabled();
    let root = tc.arena.root();
    let n = tc
        .arena
        .alloc_child(
            root,
            /* key = */ vec![1, 2, 3, 4],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    tc.arena
        .set_host_value(n, FULL, Tensor::from_slice(&[10i64, 11, 12, 13]));
    set_mamba_host(&mut tc, n, 8);
    tc.host_lru_list_mut(MAMBA).insert_mru(n);
    let result = tc.match_prefix(&match_params(&vec![1, 2, 3, 4]));
    assert_eq!(result.best_match_node_id, tc.arena.node(n).id);
    assert_eq!(result.last_device_node_id, tc.arena.node(root).id);
    assert_eq!(result.mamba_branching_seqlen, None);
    assert!(result.mamba_host_hit_length >= 1);
    assert_eq!(result.host_hit_length, 4);
}

#[test]
fn branching_from_a_host_full_hit_is_reusable_after_insert() {
    let mut tc = mamba_core_with_chunk(/* page_size = */ 1, /* chunk = */ 3);
    tc.set_hicache_enabled();
    tc.insert(&insert_params_mamba(&vec![1, 2, 3], &[10, 11, 12], Some(7)));
    tc.insert(&insert_params_mamba(
        &vec![1, 2, 3, 4, 5, 6, 7],
        &[10, 11, 12, 13, 14, 15, 16],
        Some(8),
    ));
    let a = tc
        .match_prefix(&match_params(&vec![1, 2, 3]))
        .best_match_node_id;
    let b = tc
        .match_prefix(&match_params(&vec![1, 2, 3, 4, 5, 6, 7]))
        .best_match_node_id;
    tc.commit_backup(
        b,
        Tensor::from_slice(&[100i64, 101, 102, 103]),
        HashMap::new(),
    )
    .expect("live test node");
    tc.demote(b).expect("valid demote state");
    // The demote's cascade swept b's mamba slot: b is Full-host-only, no mamba.
    assert!(
        !tc.arena
            .node(tc.arena.resolve(b).expect("live test node"))
            .has_device_value(MAMBA)
    );
    assert!(
        !tc.arena
            .node(tc.arena.resolve(b).expect("live test node"))
            .has_host_value(MAMBA)
    );
    let result = tc.match_prefix(&match_params(&vec![1, 2, 3, 4, 5, 6, 7]));
    assert_eq!(result.best_match_node_id, a);
    assert_eq!(result.last_device_node_id, a);
    assert_eq!(result.device_prefix_len, 3);
    assert_eq!(result.host_hit_length, 0);
    assert_eq!(result.full_kv_hit_length, 7);
    assert_eq!(result.mamba_branching_seqlen, Some(6));
    // Re-inserting up to the branch point makes the span device-reusable.
    let insert_result = tc.insert(&insert_params_mamba(
        &vec![1, 2, 3, 4, 5, 6],
        &[20, 21, 22, 23, 24, 25],
        Some(9),
    ));
    assert!(!insert_result.mamba_exist);
    let second = tc.match_prefix(&match_params(&vec![1, 2, 3, 4, 5, 6, 7]));
    assert_eq!(second.device_prefix_len, 6);
    assert_eq!(second.mamba_branching_seqlen, None);
}

#[test]
fn release_after_a_restore_and_relock_keeps_the_other_lock() {
    let mut tc = mamba_core(/* page_size = */ 1);
    let [a] = chain::<1>(&mut tc);
    let mamba = mamba_component();
    let first = mamba.acquire_component_lock(
        &mut tc,
        a,
        IncLockRefResult::default(),
        /* lock_host = */ false,
    );
    assert_eq!(tc.arena.node(a).device_lock_ref(MAMBA), 1);
    // The tombstone is restored under the held lock (credited to protected)
    // and a second request stacks its own lock on it.
    tc.set_component_device_value_(a, MAMBA, Tensor::from_slice(&[7i64]));
    let _ = mamba.acquire_component_lock(
        &mut tc,
        a,
        IncLockRefResult::default(),
        /* lock_host = */ false,
    );
    assert_eq!(tc.arena.node(a).device_lock_ref(MAMBA), 2);
    assert_eq!(tc.evictable_size_(MAMBA), 0);
    assert_eq!(tc.protected_size_(MAMBA), 1);
    let params = DecLockRefParams {
        skipped_lock_components: first.skipped_lock_components,
        ..DecLockRefParams::default()
    };
    mamba.release_component_lock(&mut tc, a, &params, /* lock_host = */ false);
    // The first release takes back exactly its own ref.
    assert_eq!(tc.arena.node(a).device_lock_ref(MAMBA), 1);
    assert_eq!(tc.protected_size_(MAMBA), 1);
    mamba.release_component_lock(
        &mut tc,
        a,
        &DecLockRefParams::default(),
        /* lock_host = */ false,
    );
    assert_eq!(tc.arena.node(a).device_lock_ref(MAMBA), 0);
    assert_eq!(tc.evictable_size_(MAMBA), 1);
    assert_eq!(tc.protected_size_(MAMBA), 0);
}
