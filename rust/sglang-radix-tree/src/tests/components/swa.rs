use super::*;
use crate::cache_action::{
    BackupKV, FreeComponentHostSlot, FreeDeviceKV, FreeDeviceKVFullOnly, RebuildFullToSwaMapping,
    RecoverSwaWithLockedFull, SwaRebuild, UpdatePendingBackupOnNodeSplit,
};
use crate::components::{ComponentSet, FULL, MAMBA, SWA};
use crate::node::KeyNamespaceRef;
use crate::test_utils::{accumulate_step, action_kinds, expect_action, matched_device_indices};
use crate::unified_tree_core::CacheInitParams;

#[test]
fn swa_window_ranges_coalesce_clip_and_stop_only_without_full() {
    let mut tc = swa_core(8, 1);
    let nodes: [_; 6] = chain(&mut tc);
    let key = vec![1, 2, 3, 4, 5, 6];
    for node in nodes {
        tc.arena
            .set_device_value(node, FULL, Tensor::from_slice(&[10i64]));
    }
    set_swa_device(&mut tc, nodes[2]);
    set_swa_device(&mut tc, nodes[5]);
    set_swa_host(&mut tc, nodes[1]);
    assert_eq!(
        tc.swa_tombstone_ranges(&key, Default::default(), 1, 6)
            .unwrap(),
        vec![(1, 2), (3, 5)]
    );
    let before = tc.arena.node(nodes[0]).last_access_counter;
    assert_eq!(
        tc.swa_tombstone_ranges(&key, Default::default(), 0, 5)
            .unwrap(),
        vec![(0, 2), (3, 5)]
    );
    assert_eq!(tc.arena.node(nodes[0]).last_access_counter, before);
    assert_eq!(tc.arena.len(), 7);
    let _ = tc.arena.take_device_value(nodes[4], FULL);
    assert_eq!(
        tc.swa_tombstone_ranges(&key, Default::default(), 0, 6)
            .unwrap(),
        vec![(0, 2), (3, 4)]
    );
    tc.arena
        .set_host_value(nodes[4], FULL, Tensor::from_slice(&[10i64]));
    assert_eq!(
        tc.swa_tombstone_ranges(&key, Default::default(), 0, 6)
            .unwrap(),
        vec![(0, 2), (3, 5)]
    );
    assert!(
        tc.swa_tombstone_ranges(&key, Default::default(), 2, 2)
            .unwrap()
            .is_empty()
    );
    assert!(
        tc.swa_tombstone_ranges(&vec![9], Default::default(), 0, 1)
            .unwrap()
            .is_empty()
    );
}

#[test]
fn swa_window_attach_splits_both_edges_preserving_full_and_pending_actions() {
    let mut tc = swa_core(8, 2);
    let key = vec![1, 2, 3, 4, 5, 6, 7, 8];
    tc.insert(&insert_params_swa(
        &key,
        &[10, 11, 12, 13, 14, 15, 16, 17],
        0,
        8,
    ));
    let leaf = child_of(&tc, tc.arena.root(), &[1, 2]);
    let leaf_id = tc.arena.node(leaf).id;
    tc.arena.node_mut(leaf).write_through_pending_id = Some(91);
    tc.arena.node_mut(leaf).load_back_pending_id = Some(92);
    tc.arena.node_mut(leaf).rotation_base = Some(7);
    tc.arena.node_mut(leaf).external_cache_stored = true;
    let mut values = Tensor::from_slice(&[50i64, 51, 52, 53]);
    let actions = tc
        .attach_swa_window(&key, Default::default(), 2, 6, &values)
        .unwrap();
    assert_eq!(actions.len(), 2);
    for action in &actions {
        assert!(
            matches!(action.as_any().downcast_ref::<UpdatePendingBackupOnNodeSplit>(), Some(UpdatePendingBackupOnNodeSplit { ack_id: Some(91), old_node_id, new_child_node_id, .. }) if *old_node_id == leaf_id && *new_child_node_id == leaf_id)
        );
    }
    let head = child_of(&tc, tc.arena.root(), &[1, 2]);
    let middle = child_of(&tc, head, &[3, 4]);
    assert_eq!(child_of(&tc, middle, &[7, 8]), leaf);
    for node in [head, middle, leaf] {
        assert_eq!(tc.arena.node(node).rotation_base, Some(7));
        assert_eq!(tc.arena.node(node).load_back_pending_id, Some(92));
        assert_eq!(tc.arena.node(node).write_through_pending_id, Some(91));
        assert!(tc.arena.node(node).external_cache_stored);
    }
    let full = Tensor::cat(
        &[
            tc.arena.device_value(head, FULL),
            tc.arena.device_value(middle, FULL),
            tc.arena.device_value(leaf, FULL),
        ],
        0,
    );
    assert!(full.equal(&Tensor::from_slice(&[10i64, 11, 12, 13, 14, 15, 16, 17])));
    let _ = values.fill_(99);
    assert!(
        tc.arena
            .device_value(middle, SWA)
            .equal(&Tensor::from_slice(&[50i64, 51, 52, 53]))
    );
    assert_eq!(tc.swa_evictable_size(), 4);
    assert_eq!(tc.swa_protected_size(), 0);
    assert_eq!(
        tc.swa_tombstone_ranges(&key, Default::default(), 0, 8)
            .unwrap(),
        vec![(0, 2), (6, 8)]
    );
}

#[test]
fn swa_window_attach_under_lock_restamps_lru_and_releases_accounting() {
    let mut tc = swa_core(8, 1);
    let key = vec![1, 2, 3, 4];
    tc.insert(&insert_params_swa(&key, &[10, 11, 12, 13], 0, 4));
    let leaf = child_of(&tc, tc.arena.root(), &[1]);
    let leaf_id = tc.arena.node(leaf).id;
    tc.arena
        .set_host_value(leaf, SWA, Tensor::from_slice(&[20i64, 21, 22, 23]));
    tc.host_lru_list_mut(SWA).insert_mru(leaf);
    let receipt = tc.inc_lock_ref(leaf_id, ComponentSet::EMPTY).unwrap();
    tc.attach_swa_window(
        &key,
        Default::default(),
        1,
        3,
        &Tensor::from_slice(&[51i64, 52]),
    )
    .unwrap();
    let head = child_of(&tc, tc.arena.root(), &[1]);
    let middle = child_of(&tc, head, &[2]);
    assert_eq!(tc.swa_protected_size(), 2);
    assert_eq!(tc.swa_evictable_size(), 0);
    assert!(tc.device_lru_list(SWA).in_list(Some(middle)));
    assert!(!tc.host_lru_list(SWA).in_list(Some(middle)));
    assert!(tc.host_lru_list(SWA).in_list(Some(head)));
    assert!(tc.host_lru_list(SWA).in_list(Some(leaf)));
    tc.dec_lock_ref(leaf_id, &receipt.to_dec_params(), false)
        .unwrap();
    assert_eq!(tc.swa_protected_size(), 0);
    assert_eq!(tc.swa_evictable_size(), 2);
    for node in [head, middle, leaf] {
        assert_eq!(tc.arena.device_lock_ref(node, SWA), 0);
        assert_eq!(tc.arena.device_lock_ref(node, FULL), 0);
    }
}

#[test]
fn swa_window_attach_rejects_incomplete_or_live_spans_before_mutation() {
    let mut tc = swa_core(8, 1);
    let key = vec![1, 2, 3, 4];
    tc.insert(&insert_params_swa(&key, &[10, 11, 12, 13], 0, 4));
    let leaf = child_of(&tc, tc.arena.root(), &[1]);
    let (head, _) = tc.split_node_(leaf, 2);
    tc.set_component_device_value_(leaf, SWA, Tensor::from_slice(&[52i64, 53]));
    let count = tc.arena.len();
    let error = tc
        .attach_swa_window(
            &key,
            Default::default(),
            1,
            4,
            &Tensor::from_slice(&[51i64, 52, 53]),
        )
        .err()
        .unwrap();
    assert!(error.contains("over live SWA"));
    assert_eq!(tc.arena.len(), count);
    assert!(!tc.arena.has_device_value(head, SWA));
    assert_eq!(tc.swa_evictable_size(), 2);
    let error = tc
        .attach_swa_window(
            &vec![1, 2, 9, 10],
            Default::default(),
            1,
            4,
            &Tensor::from_slice(&[51i64, 52, 53]),
        )
        .err()
        .unwrap();
    assert!(error.contains("covered 2"));
    assert_eq!(tc.arena.len(), count);
    assert!(!tc.arena.has_device_value(head, SWA));
}

#[test]
fn swa_window_attach_validates_tensor_and_page_bounds_before_mutation() {
    let mut tc = swa_core(8, 2);
    let key = vec![1, 2, 3, 4];
    tc.insert(&insert_params_swa(&key, &[10, 11, 12, 13], 0, 4));
    for (start, end, values) in [
        (1, 3, Tensor::from_slice(&[51i64, 52])),
        (0, 4, Tensor::from_slice(&[51i64, 52])),
        (
            0,
            4,
            Tensor::from_slice(&[51i64, 52, 53, 54]).reshape([2, 2]),
        ),
        (0, 4, Tensor::from_slice(&[51f32, 52., 53., 54.])),
        (4, 2, Tensor::from_slice(&[51i64, 52])),
        (2, 6, Tensor::from_slice(&[51i64, 52, 53, 54])),
    ] {
        assert!(
            tc.attach_swa_window(&key, Default::default(), start, end, &values)
                .is_err()
        );
        assert_eq!(tc.arena.len(), 2);
        assert_eq!(tc.swa_evictable_size(), 0);
    }
    assert!(
        tc.attach_swa_window(
            &key,
            Default::default(),
            0,
            0,
            &Tensor::from_slice::<i64>(&[])
        )
        .unwrap()
        .is_empty()
    );
    let mut full_only: UnifiedTreeCore<Vec<i64>> =
        UnifiedTreeCore::new(CacheInitParams::default(), vec![FULL]);
    assert!(
        full_only
            .swa_tombstone_ranges(&key, Default::default(), 0, 4)
            .is_err()
    );
    assert!(
        full_only
            .attach_swa_window(
                &key,
                Default::default(),
                0,
                4,
                &Tensor::from_slice(&[51i64, 52, 53, 54])
            )
            .is_err()
    );
}

#[test]
fn swa_window_bigram_namespaces_preserve_atom_positions() {
    let mut tc: UnifiedTreeCore<Vec<(i64, i64)>> = UnifiedTreeCore::new(
        CacheInitParams {
            page_size: 2,
            ..swa_params_with_window(8)
        },
        vec![FULL, SWA],
    );
    let key = vec![(1, 2), (2, 3), (3, 4), (4, 5)];
    let namespace = crate::node::KeyNamespaceRef::new(Some("adapter"), Some("tenant"));
    let leaf = tc
        .arena
        .alloc_child_in_namespace(tc.arena.root(), key.clone(), 0, namespace)
        .unwrap();
    tc.arena
        .set_device_value(leaf, FULL, Tensor::from_slice(&[10i64, 11, 12, 13]));
    assert!(
        tc.swa_tombstone_ranges(&key, Default::default(), 0, 4)
            .unwrap()
            .is_empty()
    );
    assert_eq!(
        tc.swa_tombstone_ranges(&key, namespace, 1, 3).unwrap(),
        vec![(1, 3)]
    );
    tc.attach_swa_window(&key, namespace, 2, 4, &Tensor::from_slice(&[52i64, 53]))
        .unwrap();
    assert_eq!(
        tc.swa_tombstone_ranges(&key, namespace, 0, 4).unwrap(),
        vec![(0, 2)]
    );
    assert!(
        tc.arena
            .device_value(leaf, SWA)
            .equal(&Tensor::from_slice(&[52i64, 53]))
    );
    assert_eq!(tc.arena.node(leaf).key, vec![(3, 4), (4, 5)]);
}

#[test]
fn component_type_is_swa() {
    let swa = SwaComponent::new(&swa_params());
    assert_eq!(
        <SwaComponent as TreeComponent<Vec<i64>>>::component_type(&swa),
        SWA
    );
}

fn swa_params() -> CacheInitParams {
    CacheInitParams {
        swa_sliding_window_size: Some(4096),
        ..Default::default()
    }
}

#[test]
#[should_panic(expected = "requires swa_sliding_window_size")]
fn new_panics_without_a_sliding_window_size() {
    SwaComponent::new(&CacheInitParams::default());
}

#[test]
fn new_stores_the_sliding_window_size() {
    let params = CacheInitParams {
        swa_sliding_window_size: Some(4096),
        ..Default::default()
    };
    assert_eq!(SwaComponent::new(&params).sliding_window_size, 4096);
}

#[test]
fn construction_with_full_and_swa_locks_both_roots() {
    let tc: UnifiedTreeCore<Vec<i64>> = UnifiedTreeCore::new(swa_params(), vec![FULL, SWA]);
    let root = tc.arena.root();
    let root_node = tc.arena.node(root);
    assert_eq!(root_node.values[FULL.idx()].lock_ref, 1);
    assert_eq!(root_node.values[SWA.idx()].lock_ref, 1);
    assert_eq!(root_node.values[MAMBA.idx()].lock_ref, 0);
}

#[test]
fn swa_sizes_read_zero_on_a_fresh_tree() {
    let tc: UnifiedTreeCore<Vec<i64>> = UnifiedTreeCore::new(swa_params(), vec![FULL, SWA]);
    assert_eq!(tc.swa_evictable_size(), 0);
    assert_eq!(tc.swa_protected_size(), 0);
}

#[test]
fn node_has_component_data_tracks_each_slot() {
    let mut tc: UnifiedTreeCore<Vec<i64>> = UnifiedTreeCore::new(swa_params(), vec![FULL, SWA]);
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
    let swa = SwaComponent::new(&swa_params());
    assert!(!crate::components::node_has_component_data(
        &tc.arena,
        node,
        SWA,
        EvictLayer::Device
    ));
    assert!(!crate::components::node_has_component_data(
        &tc.arena,
        node,
        SWA,
        EvictLayer::Host
    ));

    tc.arena
        .set_device_value(node, SWA, Tensor::from_slice(&[10i64]));
    assert!(crate::components::node_has_component_data(
        &tc.arena,
        node,
        SWA,
        EvictLayer::Device
    ));
    assert!(!crate::components::node_has_component_data(
        &tc.arena,
        node,
        SWA,
        EvictLayer::Host
    ));

    tc.arena
        .set_host_value(node, SWA, Tensor::from_slice(&[20i64]));
    assert!(crate::components::node_has_component_data(
        &tc.arena,
        node,
        SWA,
        EvictLayer::Host
    ));
}

// A [Full, Swa] core with the given sliding window and page size.
fn swa_core(window: usize, page_size: usize) -> UnifiedTreeCore<Vec<i64>> {
    UnifiedTreeCore::new(
        CacheInitParams {
            page_size,
            ..swa_params_with_window(window)
        },
        vec![FULL, SWA],
    )
}

fn swa_params_with_window(window: usize) -> CacheInitParams {
    CacheInitParams {
        swa_sliding_window_size: Some(window),
        ..Default::default()
    }
}

fn swa_component(window: usize) -> SwaComponent {
    SwaComponent::new(&swa_params_with_window(window))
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

fn set_swa_device(tc: &mut UnifiedTreeCore<Vec<i64>>, node: NodeIdx_) {
    let len = tc.arena.node(node).key.atom_len();
    tc.arena
        .set_device_value(node, SWA, Tensor::from_slice(&vec![0i64; len]));
}

fn set_swa_host(tc: &mut UnifiedTreeCore<Vec<i64>>, node: NodeIdx_) {
    let len = tc.arena.node(node).key.atom_len();
    tc.arena
        .set_host_value(node, SWA, Tensor::from_slice(&vec![0i64; len]));
}

fn node_swa_uuid(tc: &UnifiedTreeCore<Vec<i64>>, node: NodeIdx_) -> Option<i64> {
    tc.arena.node(node).swa_uuid
}

fn node_swa_host_uuid(tc: &UnifiedTreeCore<Vec<i64>>, node: NodeIdx_) -> Option<i64> {
    tc.arena.node(node).swa_host_uuid
}

// Give `node` an SWA device value via the auxiliary store (sizes + LRU stamped).
fn store_swa_device(tc: &mut UnifiedTreeCore<Vec<i64>>, node: NodeIdx_) {
    let len = tc.arena.node(node).key.atom_len();
    tc.set_component_device_value(
        tc.arena.node(node).id,
        SWA,
        Tensor::from_slice(&vec![0i64; len]),
    )
    .expect("live test node");
}

#[test]
fn match_validator_accepts_valued_nodes_before_any_gap() {
    let mut tc = swa_core(/* window = */ 4, /* page_size = */ 1);
    let [a, b] = chain(&mut tc);
    set_swa_device(&mut tc, a);
    set_swa_device(&mut tc, b);
    // The window starts unbounded: a 2-atom valued span validates under a
    // window of 4 because no gap has been seen yet.
    let mut validator =
        swa_component(4).create_match_validator(&tc, /* match_device_only = */ true);
    assert!(validator(&tc, a));
    assert!(validator(&tc, b));
}

#[test]
fn match_validator_gap_resets_until_the_window_is_reached() {
    let mut tc = swa_core(/* window = */ 2, /* page_size = */ 1);
    let [a, t, c, d, e] = chain(&mut tc);
    set_swa_device(&mut tc, a);
    set_swa_device(&mut tc, c);
    set_swa_device(&mut tc, d);
    set_swa_device(&mut tc, e);
    let mut validator =
        swa_component(2).create_match_validator(&tc, /* match_device_only = */ true);
    assert!(validator(&tc, a));
    // The tombstone resets the run; below the window stays invalid, the
    // exact window boundary revalidates, and beyond it stays valid.
    assert!(!validator(&tc, t));
    assert!(!validator(&tc, c));
    assert!(validator(&tc, d));
    assert!(validator(&tc, e));
}

#[test]
fn match_validator_window_larger_than_the_remaining_span_never_revalidates() {
    let mut tc = swa_core(/* window = */ 3, /* page_size = */ 1);
    let [_a, t, c, d] = chain(&mut tc);
    set_swa_device(&mut tc, c);
    set_swa_device(&mut tc, d);
    let mut validator =
        swa_component(3).create_match_validator(&tc, /* match_device_only = */ true);
    assert!(!validator(&tc, t));
    assert!(!validator(&tc, c));
    assert!(!validator(&tc, d));
}

#[test]
fn match_validator_device_only_treats_host_only_swa_as_a_gap() {
    let mut tc = swa_core(/* window = */ 2, /* page_size = */ 1);
    let [a, h, c] = chain(&mut tc);
    set_swa_device(&mut tc, a);
    set_swa_host(&mut tc, h);
    set_swa_device(&mut tc, c);
    let mut validator =
        swa_component(2).create_match_validator(&tc, /* match_device_only = */ true);
    assert!(validator(&tc, a));
    assert!(!validator(&tc, h));
    assert!(!validator(&tc, c));
}

#[test]
fn match_validator_host_backed_nodes_extend_the_window() {
    let mut tc = swa_core(/* window = */ 2, /* page_size = */ 1);
    let [t, h, c] = chain(&mut tc);
    set_swa_host(&mut tc, h);
    set_swa_device(&mut tc, c);
    // Without match_device_only, a host-backed node is not a gap: it
    // counts toward the window like a device-backed one.
    let mut validator =
        swa_component(2).create_match_validator(&tc, /* match_device_only = */ false);
    assert!(!validator(&tc, t));
    assert!(!validator(&tc, h));
    assert!(validator(&tc, c));
}

#[test]
fn match_validator_request_ring_accepts_live_or_backuped_tombstones_without_a_tier_condition() {
    for enable_hicache in [false, true] {
        let params = CacheInitParams {
            swa_req_ring: true,
            enable_hicache,
            ..swa_params_with_window(2)
        };
        let swa = SwaComponent::new(&params);
        let mut tc = UnifiedTreeCore::new(params, vec![FULL, SWA]);
        let [live, backuped, dead] = chain(&mut tc);
        tc.arena
            .set_device_value(live, FULL, Tensor::from_slice(&[0i64]));
        tc.arena
            .set_host_value(backuped, FULL, Tensor::from_slice(&[0i64]));
        for device_only in [false, true] {
            let mut validator = swa.create_match_validator(&tc, device_only);
            assert!(validator(&tc, live));
            assert!(validator(&tc, backuped));
            assert!(!validator(&tc, dead));
        }
    }
}

#[test]
fn match_validator_without_hicache_rejects_every_swa_tombstone() {
    let mut tc = swa_core(/* window = */ 2, /* page_size = */ 1);
    let [live, backuped, dead] = chain(&mut tc);
    tc.arena
        .set_device_value(live, FULL, Tensor::from_slice(&[0i64]));
    tc.arena
        .set_host_value(backuped, FULL, Tensor::from_slice(&[0i64]));
    let mut validator =
        swa_component(2).create_match_validator(&tc, /* match_device_only = */ true);
    assert!(!validator(&tc, live));
    assert!(!validator(&tc, backuped));
    assert!(!validator(&tc, dead));
}

#[test]
fn match_validator_hicache_with_a_host_pool_rejects_swa_tombstones() {
    let mut tc = swa_core(/* window = */ 2, /* page_size = */ 1);
    tc.set_hicache_enabled();
    let [live] = chain(&mut tc);
    tc.arena
        .set_device_value(live, FULL, Tensor::from_slice(&[0i64]));
    // A host pool cannot supply an SWA window whose nodes hold no host values.
    tc.set_has_swa_host_pool();
    let swa = swa_component(2);
    let mut validator = <SwaComponent as TreeComponent<Vec<i64>>>::create_match_validator(
        &swa, &tc, /* match_device_only = */ true,
    );
    assert!(!validator(&tc, live));
}

#[test]
fn match_validator_request_ring_tombstone_acceptance_still_resets_the_window() {
    let mut tc = swa_core(/* window = */ 2, /* page_size = */ 1);
    tc.set_hicache_enabled();
    let [live, c] = chain(&mut tc);
    tc.arena
        .set_device_value(live, FULL, Tensor::from_slice(&[0i64]));
    set_swa_device(&mut tc, c);
    let swa = SwaComponent::new(&CacheInitParams {
        swa_req_ring: true,
        ..swa_params_with_window(2)
    });
    let mut validator = swa.create_match_validator(&tc, /* match_device_only = */ true);
    // The accepted tombstone still zeroes the run: the next valued node
    // sits below the window.
    assert!(validator(&tc, live));
    assert!(!validator(&tc, c));
}

#[test]
fn match_prefix_uses_request_ring_layout_instead_of_hicache_pool_presence() {
    let key: Vec<i64> = (0..12).collect();
    let values: Vec<i64> = (10..22).collect();
    let prefix = key[..8].to_vec();
    for (swa_req_ring, enable_hicache, has_swa_host_pool) in [
        (false, false, false),
        (true, false, false),
        (false, true, false),
        (false, true, true),
        (true, true, false),
    ] {
        let mut tc = UnifiedTreeCore::new(
            CacheInitParams {
                swa_req_ring,
                enable_hicache,
                has_swa_host_pool,
                ..swa_params_with_window(8)
            },
            vec![FULL, SWA],
        );
        tc.insert(&insert_params_swa(&key, &values, 0, 8));
        let result = tc.match_prefix(&match_params(&prefix));
        assert_eq!(result.full_kv_hit_length, 8);
        let expected = if swa_req_ring { &values[..8] } else { &[] };
        assert!(
            matched_device_indices(&tc, &result).equal(&Tensor::from_slice(expected)),
            "ring={swa_req_ring}, hicache={enable_hicache}, swa_host={has_swa_host_pool}"
        );
    }
}

// The SWA LRU order, MRU to LRU.
fn swa_lru_order(tc: &UnifiedTreeCore<Vec<i64>>) -> Vec<NodeIdx_> {
    tc.device_lru_list(SWA).iter().collect()
}

#[test]
fn refresh_lru_walkdown_is_a_noop() {
    let mut tc = swa_core(/* window = */ 2, /* page_size = */ 1);
    let root = tc.arena.root();
    let [a, b] = chain(&mut tc);
    set_swa_device(&mut tc, a);
    set_swa_device(&mut tc, b);
    tc.device_lru_list_mut(SWA).insert_mru(a);
    tc.device_lru_list_mut(SWA).insert_mru(b);
    swa_component(2).refresh_lru(&mut tc, LRURefreshPhase::Walkdown, a);
    assert_eq!(swa_lru_order(&tc), vec![b, a]);
}

#[test]
fn refresh_lru_match_end_reranks_the_window_run_deepest_first() {
    let mut tc = swa_core(/* window = */ 2, /* page_size = */ 1);
    let root = tc.arena.root();
    let [a, b, c, d] = chain(&mut tc);
    for node in [d, c, b, a] {
        set_swa_device(&mut tc, node);
        tc.device_lru_list_mut(SWA).insert_mru(node);
    }
    // The walk window is sliding_window_size + page_size = 3: d, c, b are
    // re-ranked deepest first; a stays beyond the window.
    swa_component(2).refresh_lru(&mut tc, LRURefreshPhase::MatchEnd, d);
    assert_eq!(swa_lru_order(&tc), vec![d, c, b, a]);
}

#[test]
fn refresh_lru_insert_end_matches_the_match_end_walk() {
    let mut tc = swa_core(/* window = */ 2, /* page_size = */ 1);
    let root = tc.arena.root();
    let [a, b, c, d] = chain(&mut tc);
    for node in [d, c, b, a] {
        set_swa_device(&mut tc, node);
        tc.device_lru_list_mut(SWA).insert_mru(node);
    }
    swa_component(2).refresh_lru(&mut tc, LRURefreshPhase::InsertEnd, d);
    assert_eq!(swa_lru_order(&tc), vec![d, c, b, a]);
}

#[test]
fn refresh_lru_window_walk_skips_tombstones_but_counts_their_span() {
    let mut tc = swa_core(/* window = */ 1, /* page_size = */ 1);
    let root = tc.arena.root();
    let [a, _t, c] = chain(&mut tc);
    let s = tc
        .arena
        .alloc_child(
            root,
            /* key = */ vec![9],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    for node in [c, a, s] {
        set_swa_device(&mut tc, node);
        tc.device_lru_list_mut(SWA).insert_mru(node);
    }
    // The walk window is 2: the unlisted tombstone t is skipped but its
    // atom consumes the window, so a is never re-ranked.
    swa_component(1).refresh_lru(&mut tc, LRURefreshPhase::MatchEnd, c);
    assert_eq!(swa_lru_order(&tc), vec![c, s, a]);
}

// Finalize `best` against an otherwise-empty match result carrying a prior
// SWA host hit.
fn finalize(
    tc: &UnifiedTreeCore<Vec<i64>>,
    swa: &SwaComponent,
    best: NodeIdx_,
    prior_swa_host_hit: usize,
) -> MatchResult {
    let last_device_node_idx = tc.arena.root();
    swa.finalize_match_result_in_tree_core(
        tc,
        MatchResult {
            best_match_node_id: tc.arena.node(best).id,
            swa_host_hit_length: prior_swa_host_hit,
            ..tc.empty_match_result()
        },
        last_device_node_idx,
        best,
        &MatchPrefixParams {
            key: &Vec::new(),
            namespace: Default::default(),
        },
        &[],
        0,
    )
}

#[test]
fn finalize_without_host_chunks_leaves_the_result_unchanged() {
    let mut tc = swa_core(/* window = */ 4, /* page_size = */ 1);
    let [a, b] = chain(&mut tc);
    set_swa_device(&mut tc, a);
    set_swa_device(&mut tc, b);
    let out = finalize(&tc, &swa_component(4), b, /* prior = */ 0);
    assert_eq!(out.swa_host_hit_length, 0);
    assert_eq!(out.best_match_node_id, tc.arena.node(b).id);
}

#[test]
fn finalize_sums_swa_host_chunks_within_the_window() {
    let mut tc = swa_core(/* window = */ 5, /* page_size = */ 1);
    let [a, h, b, c] = chain(&mut tc);
    set_swa_host(&mut tc, a);
    set_swa_host(&mut tc, h);
    set_swa_device(&mut tc, b);
    set_swa_device(&mut tc, c);
    // From c up: device 1 + 1, then host 1 + 1 — all inside the window of 5.
    let out = finalize(&tc, &swa_component(5), c, /* prior = */ 0);
    assert_eq!(out.swa_host_hit_length, 2);
}

#[test]
fn finalize_stops_at_the_window_before_higher_host_chunks() {
    let mut tc = swa_core(/* window = */ 2, /* page_size = */ 1);
    let [h, b, c] = chain(&mut tc);
    set_swa_host(&mut tc, h);
    set_swa_device(&mut tc, b);
    set_swa_device(&mut tc, c);
    // The device span alone covers the window of 2: the host chunk above
    // the boundary is never counted.
    let out = finalize(&tc, &swa_component(2), c, /* prior = */ 0);
    assert_eq!(out.swa_host_hit_length, 0);
}

#[test]
fn finalize_counts_the_straddling_host_chunk_in_full() {
    let mut tc = swa_core(/* window = */ 3, /* page_size = */ 1);
    let root = tc.arena.root();
    let h = tc
        .arena
        .alloc_child(
            root,
            /* key = */ vec![1, 2, 3, 4],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    let c = tc
        .arena
        .alloc_child(
            h,
            /* key = */ vec![5, 6],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    set_swa_host(&mut tc, h);
    set_swa_device(&mut tc, c);
    // The host chunk straddles the window boundary (2 of its 4 tokens are
    // in-window) and is counted in full, uncapped.
    let out = finalize(&tc, &swa_component(3), c, /* prior = */ 0);
    assert_eq!(out.swa_host_hit_length, 4);
}

#[test]
fn finalize_breaks_at_an_swa_gap() {
    let mut tc = swa_core(/* window = */ 5, /* page_size = */ 1);
    let [h, _t, c] = chain(&mut tc);
    set_swa_host(&mut tc, h);
    set_swa_device(&mut tc, c);
    // The tombstone between c and h ends the walk: the host chunk above
    // the gap is unreachable.
    let out = finalize(&tc, &swa_component(5), c, /* prior = */ 0);
    assert_eq!(out.swa_host_hit_length, 0);
}

#[test]
fn finalize_keeps_a_larger_existing_swa_host_hit() {
    let mut tc = swa_core(/* window = */ 5, /* page_size = */ 1);
    let [h, c] = chain(&mut tc);
    set_swa_host(&mut tc, h);
    set_swa_device(&mut tc, c);
    let out = finalize(&tc, &swa_component(5), c, /* prior = */ 100);
    assert_eq!(out.swa_host_hit_length, 100);
}

#[test]
fn finalize_overrides_a_smaller_existing_swa_host_hit() {
    let mut tc = swa_core(/* window = */ 5, /* page_size = */ 1);
    let [h, hh, c] = chain(&mut tc);
    set_swa_host(&mut tc, h);
    set_swa_host(&mut tc, hh);
    set_swa_device(&mut tc, c);
    let out = finalize(&tc, &swa_component(5), c, /* prior = */ 1);
    assert_eq!(out.swa_host_hit_length, 2);
}

#[test]
fn finalize_walk_stops_at_the_root() {
    let mut tc = swa_core(/* window = */ 5, /* page_size = */ 1);
    let lora = tc.arena.root();
    let c = tc
        .arena
        .alloc_child(
            lora,
            /* key = */ vec![1],
            /* priority = */ 0,
            Some("lora-1"),
        )
        .unwrap();
    set_swa_device(&mut tc, c);
    // A host value on the root itself is never counted: the walk ends there.
    tc.arena
        .node_mut(lora)
        .state_mut_(ValueSlotIdx::host(SWA))
        .value = Some(Tensor::from_slice(&[0i64]));
    let out = finalize(&tc, &swa_component(5), c, /* prior = */ 0);
    assert_eq!(out.swa_host_hit_length, 0);
}

fn insert_params_swa<'k>(
    key: &'k Vec<i64>,
    value: &[i64],
    prev_prefix_len: usize,
    swa_evicted_seqlen: usize,
) -> InsertParams<'k, Vec<i64>> {
    InsertParams {
        rotation_base: None,
        key,
        namespace: Default::default(),
        value: Tensor::from_slice(value),
        mamba_value: None,
        mamba_host_value: None,
        allow_missing_mamba: false,
        prev_prefix_len,
        swa_evicted_seqlen,
        swa_branching_seqlen: None,
        swa_prompt_end: false,
        inserted_len: 0,
        priority: 0,
        session_id: None,
        track_adopted_ranges: false,
    }
}

// The child of `node` along the edge keyed by `page` (default namespace).
fn child_of(tc: &UnifiedTreeCore<Vec<i64>>, node: NodeIdx_, page: &[i64]) -> NodeIdx_ {
    tc.arena
        .child_on_page(node, /* extra_key = */ None, page)
        .expect("child on page")
}

// Tombstone a leaf's FULL device value the way eviction leaves it.
fn evict_full(tc: &mut UnifiedTreeCore<Vec<i64>>, leaf: NodeIdx_, remaining_size: usize) {
    let _ = tc.arena.take_device_value(leaf, FULL);
    tc.component_state_mut(FULL).evictable_size = remaining_size;
    tc.evictable_device_leaves.discard(leaf);
}

#[test]
fn insert_new_leaf_in_window_emits_one_leaf_rebuild() {
    let mut tc = swa_core(/* window = */ 8, /* page_size = */ 1);
    let result = tc.insert(&insert_params_swa(
        &vec![1, 2, 3],
        &[10, 11, 12],
        /* prev_prefix_len = */ 0,
        /* swa_evicted_seqlen = */ 0,
    ));
    assert_eq!(result.prefix_len, 0);
    let root = tc.arena.root();
    let leaf = child_of(&tc, root, &[1]);
    let [action] = result.cache_actions.as_slice() else {
        panic!("expected one SwaRebuild action");
    };
    let SwaRebuild {
        node_id,
        source_value,
    } = expect_action::<SwaRebuild>(action.as_ref());
    assert_eq!(*node_id, tc.arena.node(leaf).id);
    assert!(source_value.equal(&Tensor::from_slice(&[10i64, 11, 12])));
    // The rebuild is deferred to apply time: the leaf is still an SWA tombstone.
    assert!(!tc.arena.has_device_value(leaf, SWA));
}

#[test]
fn insert_new_leaf_straddling_the_boundary_splits_and_rebuilds_the_tail() {
    let mut tc = swa_core(/* window = */ 8, /* page_size = */ 1);
    let result = tc.insert(&insert_params_swa(
        &vec![1, 2, 3, 4],
        &[10, 11, 12, 13],
        /* prev_prefix_len = */ 0,
        /* swa_evicted_seqlen = */ 2,
    ));
    let root = tc.arena.root();
    let parent = child_of(&tc, root, &[1]);
    let child = child_of(&tc, parent, &[3]);
    assert_eq!(tc.arena.node(parent).key, vec![1, 2]);
    assert_eq!(tc.arena.node(child).key, vec![3, 4]);
    // The out-of-window parent is an SWA tombstone holding its own Full span.
    assert!(!tc.arena.has_device_value(parent, SWA));
    assert!(
        tc.arena
            .device_value(parent, FULL)
            .equal(&Tensor::from_slice(&[10i64, 11]))
    );
    let [action] = result.cache_actions.as_slice() else {
        panic!("expected one SwaRebuild action");
    };
    let SwaRebuild {
        node_id,
        source_value,
    } = expect_action::<SwaRebuild>(action.as_ref());
    assert_eq!(*node_id, tc.arena.node(child).id);
    assert!(source_value.equal(&Tensor::from_slice(&[12i64, 13])));
}

#[test]
fn insert_new_leaf_outside_the_window_stays_a_tombstone() {
    let mut tc = swa_core(/* window = */ 8, /* page_size = */ 1);
    // The boundary equals the leaf end: no split, no rebuild.
    let result = tc.insert(&insert_params_swa(
        &vec![1, 2, 3],
        &[10, 11, 12],
        /* prev_prefix_len = */ 0,
        /* swa_evicted_seqlen = */ 3,
    ));
    assert!(result.cache_actions.is_empty());
    let root = tc.arena.root();
    let leaf = child_of(&tc, root, &[1]);
    assert_eq!(tc.arena.node(leaf).key, vec![1, 2, 3]);
    assert!(!tc.arena.has_device_value(leaf, SWA));
}

#[test]
fn insert_long_leaf_caps_the_window_and_rebuilds_the_older_prefix_first() {
    let mut tc = swa_core(/* window = */ 2, /* page_size = */ 1);
    let result = tc.insert(&insert_params_swa(
        &vec![1, 2, 3, 4, 5, 6],
        &[10, 11, 12, 13, 14, 15],
        /* prev_prefix_len = */ 0,
        /* swa_evicted_seqlen = */ 0,
    ));
    let root = tc.arena.root();
    let capped = child_of(&tc, root, &[1]);
    let tail = child_of(&tc, capped, &[5]);
    assert_eq!(tc.arena.node(capped).key, vec![1, 2, 3, 4]);
    assert_eq!(tc.arena.node(tail).key, vec![5, 6]);
    let [action0, action1] = result.cache_actions.as_slice() else {
        panic!("expected two SwaRebuild actions");
    };
    let SwaRebuild {
        node_id: first_id,
        source_value: first_value,
    } = expect_action::<SwaRebuild>(action0.as_ref());
    let SwaRebuild {
        node_id: second_id,
        source_value: second_value,
    } = expect_action::<SwaRebuild>(action1.as_ref());
    assert_eq!(*first_id, tc.arena.node(capped).id);
    assert!(first_value.equal(&Tensor::from_slice(&[10i64, 11, 12, 13])));
    assert_eq!(*second_id, tc.arena.node(tail).id);
    assert!(second_value.equal(&Tensor::from_slice(&[14i64, 15])));
}

#[test]
fn cap_split_uses_the_page_rounded_window() {
    let mut tc = swa_core(/* window = */ 3, /* page_size = */ 2);
    tc.insert(&insert_params_swa(
        &vec![1, 2, 3, 4, 5, 6],
        &[10, 11, 12, 13, 14, 15],
        /* prev_prefix_len = */ 0,
        /* swa_evicted_seqlen = */ 0,
    ));
    let root = tc.arena.root();
    let capped = child_of(&tc, root, &[1, 2]);
    // tail_size rounds the window of 3 up to 2 pages: the tail keeps 4
    // atoms, the parent 2.
    assert_eq!(tc.arena.node(capped).key, vec![1, 2]);
    let tail = child_of(&tc, capped, &[3, 4]);
    assert_eq!(tc.arena.node(tail).key, vec![3, 4, 5, 6]);
}

#[test]
fn insert_overlap_with_live_swa_frees_the_whole_duplicate() {
    let mut tc = swa_core(/* window = */ 8, /* page_size = */ 1);
    tc.insert(&insert_params_swa(&vec![1, 2, 3], &[10, 11, 12], 0, 0));
    let root = tc.arena.root();
    let leaf = child_of(&tc, root, &[1]);
    tc.set_component_device_value(
        tc.arena.node(leaf).id,
        SWA,
        Tensor::from_slice(&[50i64, 51, 52]),
    )
    .expect("live test node");
    let result = tc.insert(&insert_params_swa(&vec![1, 2, 3], &[20, 21, 22], 0, 0));
    assert_eq!(result.prefix_len, 3);
    let [action] = result.cache_actions.as_slice() else {
        panic!("expected one FreeDeviceKV action");
    };
    let FreeDeviceKV { indices: freed } = expect_action::<FreeDeviceKV>(action.as_ref());
    assert_eq!(freed.len(), 1);
    assert!(freed[0].equal(&Tensor::from_slice(&[20i64, 21, 22])));
    // The node keeps its original Full and SWA values.
    assert!(
        tc.arena
            .device_value(leaf, FULL)
            .equal(&Tensor::from_slice(&[10i64, 11, 12]))
    );
    assert!(
        tc.arena
            .device_value(leaf, SWA)
            .equal(&Tensor::from_slice(&[50i64, 51, 52]))
    );
}

#[test]
fn insert_overlap_recovers_a_tombstone_inside_the_window() {
    let mut tc = swa_core(/* window = */ 8, /* page_size = */ 1);
    tc.insert(&insert_params_swa(&vec![1, 2, 3], &[10, 11, 12], 0, 0));
    let root = tc.arena.root();
    let leaf = child_of(&tc, root, &[1]);
    let result = tc.insert(&InsertParams {
        rotation_base: None,
        track_adopted_ranges: true,
        ..insert_params_swa(&vec![1, 2, 3], &[20, 21, 22], 0, 0)
    });
    // SWA consumed the whole slice: the node adopts the fresh Full KV and
    // the old Full is freed instead of the duplicates.
    assert!(
        tc.arena
            .device_value(leaf, FULL)
            .equal(&Tensor::from_slice(&[20i64, 21, 22]))
    );
    let [action0, action1] = result.cache_actions.as_slice() else {
        panic!("expected FreeDeviceKVFullOnly then SwaRebuild");
    };
    let FreeDeviceKVFullOnly {
        indices: freed,
        tree_owned,
    } = expect_action::<FreeDeviceKVFullOnly>(action0.as_ref());
    assert!(*tree_owned);
    let SwaRebuild {
        node_id,
        source_value,
    } = expect_action::<SwaRebuild>(action1.as_ref());
    assert!(freed[0].equal(&Tensor::from_slice(&[10i64, 11, 12])));
    assert_eq!(*node_id, tc.arena.node(leaf).id);
    assert!(source_value.equal(&Tensor::from_slice(&[20i64, 21, 22])));
    let adopted = result.adopted_ranges.as_ref().unwrap();
    assert_eq!(adopted[&FULL], [(0, 3)]);
    assert_eq!(adopted[&SWA], [(0, 3)]);
}

#[test]
fn insert_overlap_recovers_a_locked_swa_tombstone() {
    let mut tc = swa_core(/* window = */ 8, /* page_size = */ 1);
    tc.insert(&insert_params_swa(&vec![1, 2, 3], &[10, 11, 12], 0, 0));
    let root = tc.arena.root();
    let leaf = child_of(&tc, root, &[1]);
    // A segment lock may hold an SWA tombstone; the co-held FULL lock (the
    // full >= swa protocol invariant) forces the Recover branch, so the
    // locked full stays on the node.
    tc.arena
        .node_mut(leaf)
        .set_lock_ref_(ValueSlotIdx::device(SWA), 1);
    tc.arena
        .node_mut(leaf)
        .set_lock_ref_(ValueSlotIdx::device(FULL), 1);
    let result = tc.insert(&insert_params_swa(&vec![1, 2, 3], &[20, 21, 22], 0, 0));
    assert!(
        tc.arena
            .device_value(leaf, FULL)
            .equal(&Tensor::from_slice(&[10i64, 11, 12]))
    );
    assert!(result.cache_actions.iter().any(|action| matches!(
        action.as_any().downcast_ref::<RecoverSwaWithLockedFull>(),
        Some(RecoverSwaWithLockedFull { .. })
    )));
}

#[test]
fn insert_overlap_can_preserve_unlocked_full_ids() {
    for window_start in [0, 2] {
        let mut tc = swa_core(/* window = */ 8, /* page_size = */ 1);
        let key = vec![1, 2, 3, 4];
        tc.insert(&insert_params_swa(&key, &[10, 11, 12, 13], 0, 0));
        let root = tc.arena.root();
        let leaf = child_of(&tc, root, &[1]);
        let original_id = tc.arena.node(leaf).id;
        let params = insert_params_swa(&key, &[20, 21, 22, 23], 0, window_start);
        let mut result = InsertResult {
            adopted_ranges: Some(HashMap::new()),
            ..Default::default()
        };
        let mut actions = Vec::new();
        let consumed_from = swa_component(8)
            .preserving_full_ids()
            .update_component_on_insert_overlap(
                &mut tc,
                leaf,
                4,
                0,
                params.value.shallow_clone(),
                &params,
                &mut result,
                &mut actions,
            );
        assert_eq!(consumed_from, window_start);
        assert_eq!(tc.arena.node(leaf).id, original_id);
        assert_eq!(tc.arena.node(leaf).device_lock_ref(FULL), 0);
        let [action] = actions.as_slice() else {
            panic!("expected recovery with canonical FULL IDs");
        };
        let RecoverSwaWithLockedFull {
            node_id,
            kept_full,
            incoming_full,
        } = expect_action::<RecoverSwaWithLockedFull>(action.as_ref());
        assert_eq!(*node_id, original_id);
        assert!(kept_full.equal(&Tensor::from_slice(&[10i64, 11, 12, 13][window_start..])));
        assert!(incoming_full.equal(&Tensor::from_slice(&[20i64, 21, 22, 23][window_start..])));
        assert!(tc.arena.device_value(leaf, FULL).equal(kept_full));
        let adopted = result.adopted_ranges.unwrap();
        assert_eq!(adopted[&SWA], [(window_start, 4)]);
        assert!(!adopted.contains_key(&FULL));
    }
}

#[test]
fn insert_overlap_with_a_locked_full_emits_the_recover_action() {
    let mut tc = swa_core(/* window = */ 8, /* page_size = */ 1);
    tc.insert(&insert_params_swa(&vec![1, 2, 3], &[10, 11, 12], 0, 0));
    let root = tc.arena.root();
    let leaf = child_of(&tc, root, &[1]);
    tc.arena
        .node_mut(leaf)
        .set_lock_ref_(ValueSlotIdx::device(FULL), 1);
    let result = tc.insert(&InsertParams {
        rotation_base: None,
        track_adopted_ranges: true,
        ..insert_params_swa(&vec![1, 2, 3], &[20, 21, 22], 0, 0)
    });
    // The locked Full stays on the node; the cache resolves the recover action.
    assert!(
        tc.arena
            .device_value(leaf, FULL)
            .equal(&Tensor::from_slice(&[10i64, 11, 12]))
    );
    let [action] = result.cache_actions.as_slice() else {
        panic!("expected one RecoverSwaWithLockedFull action");
    };
    let RecoverSwaWithLockedFull {
        node_id,
        kept_full,
        incoming_full,
    } = expect_action::<RecoverSwaWithLockedFull>(action.as_ref());
    assert_eq!(*node_id, tc.arena.node(leaf).id);
    assert!(kept_full.equal(&Tensor::from_slice(&[10i64, 11, 12])));
    assert!(incoming_full.equal(&Tensor::from_slice(&[20i64, 21, 22])));
    let adopted = result.adopted_ranges.as_ref().unwrap();
    assert!(!adopted.contains_key(&FULL));
    assert_eq!(adopted[&SWA], [(0, 3)]);
}

#[test]
fn insert_overlap_straddling_the_boundary_splits_and_recovers_the_tail() {
    let mut tc = swa_core(/* window = */ 8, /* page_size = */ 1);
    tc.insert(&insert_params_swa(
        &vec![1, 2, 3, 4],
        &[10, 11, 12, 13],
        0,
        0,
    ));
    let root = tc.arena.root();
    let node = child_of(&tc, root, &[1]);
    let result = tc.insert(&insert_params_swa(
        &vec![1, 2, 3, 4],
        &[20, 21, 22, 23],
        /* prev_prefix_len = */ 0,
        /* swa_evicted_seqlen = */ 2,
    ));
    assert_eq!(result.prefix_len, 4);
    // The node split at the boundary: the parent keeps the old
    // out-of-window Full span, the tail adopts the fresh KV.
    let parent = child_of(&tc, root, &[1]);
    assert_eq!(tc.arena.node(parent).key, vec![1, 2]);
    assert_eq!(tc.arena.node(node).key, vec![3, 4]);
    assert!(
        tc.arena
            .device_value(parent, FULL)
            .equal(&Tensor::from_slice(&[10i64, 11]))
    );
    assert!(
        tc.arena
            .device_value(node, FULL)
            .equal(&Tensor::from_slice(&[22i64, 23]))
    );
    let [action0, action1, action2] = result.cache_actions.as_slice() else {
        panic!(
            "expected FreeDeviceKVFullOnly, SwaRebuild, FreeDeviceKVFullOnly, got {:?}",
            action_kinds(&result.cache_actions)
        );
    };
    let FreeDeviceKVFullOnly {
        indices: old_tail,
        tree_owned,
    } = expect_action::<FreeDeviceKVFullOnly>(action0.as_ref());
    assert!(*tree_owned);
    let SwaRebuild {
        node_id,
        source_value,
    } = expect_action::<SwaRebuild>(action1.as_ref());
    let FreeDeviceKVFullOnly {
        indices: duplicates,
        tree_owned,
    } = expect_action::<FreeDeviceKVFullOnly>(action2.as_ref());
    assert!(!*tree_owned);
    assert!(old_tail[0].equal(&Tensor::from_slice(&[12i64, 13])));
    assert_eq!(*node_id, tc.arena.node(node).id);
    assert!(source_value.equal(&Tensor::from_slice(&[22i64, 23])));
    // Only the out-of-window head is duplicate; the consumed tail is not re-freed.
    assert!(duplicates[0].equal(&Tensor::from_slice(&[20i64, 21])));
}

#[test]
fn insert_overlap_straddling_with_a_locked_full_defers_the_tail() {
    let mut tc = swa_core(/* window = */ 8, /* page_size = */ 1);
    tc.insert(&insert_params_swa(
        &vec![1, 2, 3, 4],
        &[10, 11, 12, 13],
        0,
        0,
    ));
    let root = tc.arena.root();
    let node = child_of(&tc, root, &[1]);
    tc.arena
        .node_mut(node)
        .set_lock_ref_(ValueSlotIdx::device(FULL), 1);
    let result = tc.insert(&insert_params_swa(
        &vec![1, 2, 3, 4],
        &[20, 21, 22, 23],
        /* prev_prefix_len = */ 0,
        /* swa_evicted_seqlen = */ 2,
    ));
    // The locked tail keeps its Full value; only the recover action crosses.
    assert!(
        tc.arena
            .device_value(node, FULL)
            .equal(&Tensor::from_slice(&[12i64, 13]))
    );
    let [action0, action1] = result.cache_actions.as_slice() else {
        panic!("expected RecoverSwaWithLockedFull then FreeDeviceKVFullOnly");
    };
    let RecoverSwaWithLockedFull {
        node_id,
        kept_full,
        incoming_full,
    } = expect_action::<RecoverSwaWithLockedFull>(action0.as_ref());
    let FreeDeviceKVFullOnly {
        indices: duplicates,
        tree_owned,
    } = expect_action::<FreeDeviceKVFullOnly>(action1.as_ref());
    assert!(!*tree_owned);
    assert_eq!(*node_id, tc.arena.node(node).id);
    assert!(kept_full.equal(&Tensor::from_slice(&[12i64, 13])));
    assert!(incoming_full.equal(&Tensor::from_slice(&[22i64, 23])));
    assert!(duplicates[0].equal(&Tensor::from_slice(&[20i64, 21])));
}

#[test]
fn insert_overlap_entirely_outside_the_window_is_all_duplicate() {
    let mut tc = swa_core(/* window = */ 8, /* page_size = */ 1);
    tc.insert(&insert_params_swa(&vec![1, 2, 3], &[10, 11, 12], 0, 0));
    // The boundary sits at the node end: nothing consumed, no recovery.
    let result = tc.insert(&insert_params_swa(
        &vec![1, 2, 3],
        &[20, 21, 22],
        /* prev_prefix_len = */ 0,
        /* swa_evicted_seqlen = */ 3,
    ));
    let [action] = result.cache_actions.as_slice() else {
        panic!("expected one FreeDeviceKVFullOnly action");
    };
    let FreeDeviceKVFullOnly {
        indices: freed,
        tree_owned,
    } = expect_action::<FreeDeviceKVFullOnly>(action.as_ref());
    assert!(!*tree_owned);
    assert!(freed[0].equal(&Tensor::from_slice(&[20i64, 21, 22])));
}

#[test]
fn insert_overlap_already_cached_prefix_skips_the_tombstone_recovery() {
    let mut tc = swa_core(/* window = */ 8, /* page_size = */ 1);
    tc.insert(&insert_params_swa(&vec![1, 2, 3], &[10, 11, 12], 0, 0));
    // prev_prefix_len covers the node: no recovery and no duplicate free.
    let result = tc.insert(&insert_params_swa(
        &vec![1, 2, 3],
        &[20, 21, 22],
        /* prev_prefix_len = */ 3,
        /* swa_evicted_seqlen = */ 0,
    ));
    assert!(result.cache_actions.is_empty());
}

#[test]
fn insert_overlap_boundary_at_the_node_start_recovers_the_whole_node() {
    let mut tc = swa_core(/* window = */ 8, /* page_size = */ 1);
    tc.insert(&insert_params_swa(&vec![1, 2, 3], &[10, 11, 12], 0, 0));
    tc.insert(&insert_params_swa(
        &vec![1, 2, 3, 4, 5],
        &[30, 31, 32, 13, 14],
        0,
        0,
    ));
    let root = tc.arena.root();
    let a = child_of(&tc, root, &[1]);
    let b = child_of(&tc, a, &[4]);
    tc.set_component_device_value(
        tc.arena.node(a).id,
        SWA,
        Tensor::from_slice(&[50i64, 51, 52]),
    )
    .expect("live test node");
    // The boundary lands exactly on b's start: full recovery, no split.
    let result = tc.insert(&insert_params_swa(
        &vec![1, 2, 3, 4, 5],
        &[20, 21, 22, 23, 24],
        /* prev_prefix_len = */ 0,
        /* swa_evicted_seqlen = */ 3,
    ));
    assert_eq!(tc.arena.node(b).key, vec![4, 5]);
    assert!(
        tc.arena
            .device_value(b, FULL)
            .equal(&Tensor::from_slice(&[23i64, 24]))
    );
    let [action0, action1, action2] = result.cache_actions.as_slice() else {
        panic!(
            "expected FreeDeviceKVFullOnly, FreeDeviceKVFullOnly, SwaRebuild, got {:?}",
            action_kinds(&result.cache_actions)
        );
    };
    let FreeDeviceKVFullOnly {
        indices: duplicates,
        tree_owned,
    } = expect_action::<FreeDeviceKVFullOnly>(action0.as_ref());
    assert!(!*tree_owned);
    let FreeDeviceKVFullOnly {
        indices: old_full,
        tree_owned,
    } = expect_action::<FreeDeviceKVFullOnly>(action1.as_ref());
    assert!(*tree_owned);
    let SwaRebuild {
        node_id,
        source_value,
    } = expect_action::<SwaRebuild>(action2.as_ref());
    assert!(duplicates[0].equal(&Tensor::from_slice(&[20i64, 21, 22])));
    assert!(old_full[0].equal(&Tensor::from_slice(&[13i64, 14])));
    assert_eq!(*node_id, tc.arena.node(b).id);
    assert!(source_value.equal(&Tensor::from_slice(&[23i64, 24])));
}

#[test]
fn insert_overlap_straddling_a_second_level_node_recovers_the_tail() {
    let mut tc = swa_core(/* window = */ 8, /* page_size = */ 1);
    tc.insert(&insert_params_swa(&vec![1, 2, 3], &[10, 11, 12], 0, 0));
    tc.insert(&insert_params_swa(
        &vec![1, 2, 3, 4, 5],
        &[10, 11, 12, 13, 14],
        0,
        0,
    ));
    let root = tc.arena.root();
    let a = child_of(&tc, root, &[1]);
    let b = child_of(&tc, a, &[4]);
    let result = tc.insert(&insert_params_swa(
        &vec![1, 2, 3, 4, 5],
        &[20, 21, 22, 23, 24],
        /* prev_prefix_len = */ 0,
        /* swa_evicted_seqlen = */ 4,
    ));
    assert_eq!(result.prefix_len, 5);
    // The boundary lands one atom into b (total_prefix_len 3): b splits at
    // its node-relative offset 1, not at the absolute seqlen.
    let p = child_of(&tc, a, &[4]);
    assert_eq!(tc.arena.node(p).key, vec![4]);
    assert_eq!(tc.arena.node(b).key, vec![5]);
    assert!(
        tc.arena
            .device_value(p, FULL)
            .equal(&Tensor::from_slice(&[13i64]))
    );
    assert!(
        tc.arena
            .device_value(b, FULL)
            .equal(&Tensor::from_slice(&[24i64]))
    );
    let [action0, action1, action2, action3] = result.cache_actions.as_slice() else {
        panic!(
            "expected FreeDeviceKVFullOnly, FreeDeviceKVFullOnly, SwaRebuild, FreeDeviceKVFullOnly, got {:?}",
            action_kinds(&result.cache_actions)
        );
    };
    let FreeDeviceKVFullOnly {
        indices: duplicates_head,
        tree_owned,
    } = expect_action::<FreeDeviceKVFullOnly>(action0.as_ref());
    assert!(!*tree_owned);
    let FreeDeviceKVFullOnly {
        indices: old_tail,
        tree_owned,
    } = expect_action::<FreeDeviceKVFullOnly>(action1.as_ref());
    assert!(*tree_owned);
    let SwaRebuild {
        node_id,
        source_value,
    } = expect_action::<SwaRebuild>(action2.as_ref());
    let FreeDeviceKVFullOnly {
        indices: duplicates_tail,
        tree_owned,
    } = expect_action::<FreeDeviceKVFullOnly>(action3.as_ref());
    assert!(!*tree_owned);
    assert!(duplicates_head[0].equal(&Tensor::from_slice(&[20i64, 21, 22])));
    assert!(old_tail[0].equal(&Tensor::from_slice(&[14i64])));
    assert_eq!(*node_id, tc.arena.node(b).id);
    assert!(source_value.equal(&Tensor::from_slice(&[24i64])));
    assert!(duplicates_tail[0].equal(&Tensor::from_slice(&[23i64])));
}

#[test]
fn insert_overlap_straddling_a_second_level_locked_node_defers_the_tail() {
    let mut tc = swa_core(/* window = */ 8, /* page_size = */ 1);
    tc.insert(&insert_params_swa(&vec![1, 2, 3], &[10, 11, 12], 0, 0));
    tc.insert(&insert_params_swa(
        &vec![1, 2, 3, 4, 5],
        &[10, 11, 12, 13, 14],
        0,
        0,
    ));
    let root = tc.arena.root();
    let a = child_of(&tc, root, &[1]);
    let b = child_of(&tc, a, &[4]);
    tc.arena
        .node_mut(b)
        .set_lock_ref_(ValueSlotIdx::device(FULL), 1);
    let result = tc.insert(&insert_params_swa(
        &vec![1, 2, 3, 4, 5],
        &[20, 21, 22, 23, 24],
        /* prev_prefix_len = */ 0,
        /* swa_evicted_seqlen = */ 4,
    ));
    // The locked tail keeps its old Full value; recovery is deferred.
    let p = child_of(&tc, a, &[4]);
    assert_eq!(tc.arena.node(p).key, vec![4]);
    assert_eq!(tc.arena.node(b).key, vec![5]);
    assert!(
        tc.arena
            .device_value(b, FULL)
            .equal(&Tensor::from_slice(&[14i64]))
    );
    let [action0, action1, action2] = result.cache_actions.as_slice() else {
        panic!(
            "expected FreeDeviceKVFullOnly, RecoverSwaWithLockedFull, FreeDeviceKVFullOnly, got {:?}",
            action_kinds(&result.cache_actions)
        );
    };
    let FreeDeviceKVFullOnly {
        indices: duplicates_head,
        tree_owned,
    } = expect_action::<FreeDeviceKVFullOnly>(action0.as_ref());
    assert!(!*tree_owned);
    let RecoverSwaWithLockedFull {
        node_id,
        kept_full,
        incoming_full,
    } = expect_action::<RecoverSwaWithLockedFull>(action1.as_ref());
    let FreeDeviceKVFullOnly {
        indices: duplicates_tail,
        tree_owned,
    } = expect_action::<FreeDeviceKVFullOnly>(action2.as_ref());
    assert!(!*tree_owned);
    assert!(duplicates_head[0].equal(&Tensor::from_slice(&[20i64, 21, 22])));
    assert_eq!(*node_id, tc.arena.node(b).id);
    assert!(kept_full.equal(&Tensor::from_slice(&[14i64])));
    assert!(incoming_full.equal(&Tensor::from_slice(&[24i64])));
    assert!(duplicates_tail[0].equal(&Tensor::from_slice(&[23i64])));
}

#[test]
fn insert_overlap_prev_prefix_strictly_inside_the_node_recovers_only_beyond_it() {
    let mut tc = swa_core(/* window = */ 8, /* page_size = */ 1);
    tc.insert(&insert_params_swa(
        &vec![1, 2, 3, 4],
        &[10, 11, 12, 13],
        0,
        0,
    ));
    let root = tc.arena.root();
    let node = child_of(&tc, root, &[1]);
    // The request's row for its protected prefix [1,2] is the node's own
    // canonical ids; only [3,4] carries fresh KV.
    let result = tc.insert(&insert_params_swa(
        &vec![1, 2, 3, 4],
        &[10, 11, 22, 23],
        /* prev_prefix_len = */ 2,
        /* swa_evicted_seqlen = */ 0,
    ));
    // The recovery is clamped to the protected prefix: the node splits there,
    // the head keeps its canonical ids and only the tail adopts the fresh KV.
    let head = child_of(&tc, root, &[1]);
    assert_eq!(tc.arena.node(head).key, vec![1, 2]);
    assert_eq!(tc.arena.node(node).key, vec![3, 4]);
    assert!(
        tc.arena
            .device_value(head, FULL)
            .equal(&Tensor::from_slice(&[10i64, 11]))
    );
    assert!(
        tc.arena
            .device_value(node, FULL)
            .equal(&Tensor::from_slice(&[22i64, 23]))
    );
    let [action0, action1] = result.cache_actions.as_slice() else {
        panic!(
            "expected FreeDeviceKVFullOnly then SwaRebuild, got {:?}",
            action_kinds(&result.cache_actions)
        );
    };
    let FreeDeviceKVFullOnly {
        indices: old_tail,
        tree_owned,
    } = expect_action::<FreeDeviceKVFullOnly>(action0.as_ref());
    assert!(*tree_owned);
    let SwaRebuild {
        node_id,
        source_value,
    } = expect_action::<SwaRebuild>(action1.as_ref());
    assert!(old_tail[0].equal(&Tensor::from_slice(&[12i64, 13])));
    assert_eq!(*node_id, tc.arena.node(node).id);
    assert!(source_value.equal(&Tensor::from_slice(&[22i64, 23])));
}

// ---- Aliased-head regression: a request whose
// protected prefix ends inside an SWA-tombstoned node re-inserts that node's
// tokens with its own row, which holds the node's canonical ids up to the
// protected length. The recovery must never free those ids.

/// FULL-pool ids the controller frees for `actions`: dedup frees, the swap
/// branch's old_full, and RecoverSwaWithLockedFull's incoming_full.
fn freed_full_ids(actions: &CacheActions) -> Vec<i64> {
    let mut freed = Vec::new();
    for action in actions {
        let any = action.as_any();
        let tensors: Vec<&Tensor> = if let Some(a) = any.downcast_ref::<FreeDeviceKV>() {
            a.indices.iter().map(|free| &free.value).collect()
        } else if let Some(a) = any.downcast_ref::<FreeDeviceKVFullOnly>() {
            a.indices.iter().collect()
        } else if let Some(a) = any.downcast_ref::<RecoverSwaWithLockedFull>() {
            vec![&a.incoming_full]
        } else {
            Vec::new()
        };
        for tensor in tensors {
            freed.extend(Vec::<i64>::try_from(tensor).unwrap());
        }
    }
    freed
}

/// Apply the SWA publications the controller would run (SwaRebuild and
/// RecoverSwaWithLockedFull both end in set_component_device_value).
fn publish_swa(tc: &mut UnifiedTreeCore<Vec<i64>>, actions: &CacheActions) {
    for action in actions {
        let any = action.as_any();
        if let Some(a) = any.downcast_ref::<SwaRebuild>() {
            tc.set_component_device_value(a.node_id, SWA, a.source_value.copy())
                .unwrap();
        } else if let Some(a) = any.downcast_ref::<RecoverSwaWithLockedFull>() {
            tc.set_component_device_value(a.node_id, SWA, a.kept_full.copy())
                .unwrap();
        }
    }
}

fn mapped_full_ids(tc: &UnifiedTreeCore<Vec<i64>>) -> Vec<i64> {
    tc.arena
        .live_ids()
        .filter_map(|idx| tc.arena.node(idx).try_device_value(FULL))
        .flat_map(|tensor| Vec::<i64>::try_from(tensor).unwrap())
        .collect()
}

/// Ownership post-condition: nothing freed is still mapped by a node, and the
/// request's protected prefix stays mapped.
fn assert_ownership(tc: &UnifiedTreeCore<Vec<i64>>, freed: &[i64], protected: &[i64]) {
    let mapped: std::collections::HashSet<i64> = mapped_full_ids(tc).into_iter().collect();
    let double_owned: Vec<i64> = freed
        .iter()
        .copied()
        .filter(|id| mapped.contains(id))
        .collect();
    assert!(
        double_owned.is_empty(),
        "freed FULL ids still mapped by a node: {double_owned:?}"
    );
    let lost: Vec<i64> = protected
        .iter()
        .copied()
        .filter(|id| !mapped.contains(id))
        .collect();
    assert!(
        lost.is_empty(),
        "protected prefix ids no longer mapped: {lost:?}"
    );
    tc.sanity_check(&[], &[]);
}

/// The anchor a request locks after a read-only prefix match (no split), so
/// its protected length can end inside that node.
fn read_only_prefix_anchor(
    tc: &UnifiedTreeCore<Vec<i64>>,
    key: &[i64],
    protected: usize,
) -> NodeId {
    let prefix: Vec<i64> = key[..protected].to_vec();
    let (matched, anchor, _) = tc.match_full_device_prefix(&prefix, KeyNamespaceRef::default());
    assert_eq!(matched, protected);
    anchor
}

#[test]
fn insert_overlap_keeps_the_protected_head_when_swa_evicted_seqlen_is_below_it() {
    // N[0,24) is FULL-only; the request's protected prefix (16) ends inside
    // it and its swa_evicted_seqlen (8) is below it (no SWA freed yet).
    for locked in [false, true] {
        let mut tc = swa_core(8, 4);
        let key: Vec<i64> = (1..=24).collect();
        let canonical: Vec<i64> = (100..124).collect();
        tc.insert(&insert_params_swa(&key, &canonical, 0, 24));
        let anchor = read_only_prefix_anchor(&tc, &key, 16);
        let receipt = locked.then(|| {
            tc.inc_lock_ref(anchor, ComponentSet::EMPTY)
                .unwrap()
                .to_dec_params()
        });
        let mut value = canonical[..16].to_vec();
        value.extend(500..508);
        let result = tc.insert(&InsertParams {
            track_adopted_ranges: true,
            ..insert_params_swa(&key, &value, 16, 8)
        });
        let freed = freed_full_ids(&result.cache_actions);
        publish_swa(&mut tc, &result.cache_actions);
        assert_ownership(&tc, &freed, &canonical[..16]);
        // Only [16,24) is recovered: the locked node hands back the fresh
        // ids, the unlocked node swaps and frees its old tail.
        assert_eq!(result.adopted_ranges.as_ref().unwrap()[&SWA], [(16, 24)]);
        let expected: Vec<i64> = if locked {
            (500..508).collect()
        } else {
            canonical[16..24].to_vec()
        };
        assert_eq!(freed, expected);
        if let Some(receipt) = receipt {
            tc.dec_lock_ref(anchor, &receipt, false).unwrap();
        }
        tc.sanity_check(&[], &[]);
    }
}

#[test]
#[should_panic(expected = "swa_evicted_seqlen must be page-aligned")]
fn insert_overlap_rejects_a_page_misaligned_boundary() {
    let mut tc = swa_core(/* window = */ 4, /* page_size = */ 2);
    tc.insert(&insert_params_swa(&vec![1, 2], &[10, 11], 0, 0));
    tc.insert(&insert_params_swa(
        &vec![1, 2],
        &[20, 21],
        /* prev_prefix_len = */ 0,
        /* swa_evicted_seqlen = */ 1,
    ));
}

#[test]
fn reinsert_after_full_eviction_rebuilds_swa_from_the_fresh_kv() {
    let mut tc = swa_core(/* window = */ 8, /* page_size = */ 1);
    tc.insert(&insert_params_swa(&vec![1, 2, 3], &[10, 11, 12], 0, 0));
    let root = tc.arena.root();
    let leaf = child_of(&tc, root, &[1]);
    evict_full(&mut tc, leaf, /* remaining_size = */ 0);
    let result = tc.insert(&insert_params_swa(&vec![1, 2, 3], &[20, 21, 22], 0, 0));
    assert_eq!(result.prefix_len, 3);
    assert!(
        tc.arena
            .device_value(leaf, FULL)
            .equal(&Tensor::from_slice(&[20i64, 21, 22]))
    );
    let [action] = result.cache_actions.as_slice() else {
        panic!("expected one SwaRebuild action");
    };
    let SwaRebuild {
        node_id,
        source_value,
    } = expect_action::<SwaRebuild>(action.as_ref());
    assert_eq!(*node_id, tc.arena.node(leaf).id);
    assert!(source_value.equal(&Tensor::from_slice(&[20i64, 21, 22])));
}

#[test]
fn reinsert_straddling_the_boundary_splits_before_the_rebuild() {
    let mut tc = swa_core(/* window = */ 8, /* page_size = */ 1);
    tc.insert(&insert_params_swa(
        &vec![1, 2, 3, 4],
        &[10, 11, 12, 13],
        0,
        0,
    ));
    let root = tc.arena.root();
    let node = child_of(&tc, root, &[1]);
    evict_full(&mut tc, node, /* remaining_size = */ 0);
    let result = tc.insert(&insert_params_swa(
        &vec![1, 2, 3, 4],
        &[20, 21, 22, 23],
        /* prev_prefix_len = */ 0,
        /* swa_evicted_seqlen = */ 2,
    ));
    // The out-of-window head stays an SWA tombstone on the split-off parent.
    let parent = child_of(&tc, root, &[1]);
    assert_eq!(tc.arena.node(parent).key, vec![1, 2]);
    assert_eq!(tc.arena.node(node).key, vec![3, 4]);
    assert!(
        tc.arena
            .device_value(parent, FULL)
            .equal(&Tensor::from_slice(&[20i64, 21]))
    );
    assert!(!tc.arena.has_device_value(parent, SWA));
    let [action] = result.cache_actions.as_slice() else {
        panic!("expected one SwaRebuild action");
    };
    let SwaRebuild {
        node_id,
        source_value,
    } = expect_action::<SwaRebuild>(action.as_ref());
    assert_eq!(*node_id, tc.arena.node(node).id);
    assert!(source_value.equal(&Tensor::from_slice(&[22i64, 23])));
}

#[test]
fn reinsert_straddling_the_boundary_at_a_second_level_node_splits_before_the_rebuild() {
    let mut tc = swa_core(/* window = */ 8, /* page_size = */ 1);
    tc.insert(&insert_params_swa(&vec![1, 2, 3], &[10, 11, 12], 0, 0));
    tc.insert(&insert_params_swa(
        &vec![1, 2, 3, 4, 5],
        &[10, 11, 12, 13, 14],
        0,
        0,
    ));
    let root = tc.arena.root();
    let a = child_of(&tc, root, &[1]);
    let b = child_of(&tc, a, &[4]);
    evict_full(&mut tc, b, /* remaining_size = */ 0);
    let result = tc.insert(&insert_params_swa(
        &vec![1, 2, 3, 4, 5],
        &[20, 21, 22, 23, 24],
        /* prev_prefix_len = */ 0,
        /* swa_evicted_seqlen = */ 4,
    ));
    // The unevicted b splits at its node-relative offset 1; only the
    // in-window tail is rebuilt.
    let p = child_of(&tc, a, &[4]);
    assert_eq!(tc.arena.node(p).key, vec![4]);
    assert_eq!(tc.arena.node(b).key, vec![5]);
    assert!(
        tc.arena
            .device_value(p, FULL)
            .equal(&Tensor::from_slice(&[23i64]))
    );
    assert!(
        tc.arena
            .device_value(b, FULL)
            .equal(&Tensor::from_slice(&[24i64]))
    );
    assert!(!tc.arena.has_device_value(p, SWA));
    assert!(result.cache_actions.iter().any(|action| matches!(action.as_any().downcast_ref::<SwaRebuild>(), Some(SwaRebuild { node_id, source_value })
            if *node_id == tc.arena.node(b).id && source_value.equal(&Tensor::from_slice(&[24i64])))));
    assert!(!result.cache_actions.iter().any(|action| matches!(action.as_any().downcast_ref::<SwaRebuild>(), Some(SwaRebuild { node_id, .. }) if *node_id == tc.arena.node(p).id)));
}

#[test]
fn reinsert_entirely_outside_the_window_skips_the_rebuild() {
    let mut tc = swa_core(/* window = */ 8, /* page_size = */ 1);
    tc.insert(&insert_params_swa(&vec![1, 2, 3], &[10, 11, 12], 0, 0));
    let root = tc.arena.root();
    let leaf = child_of(&tc, root, &[1]);
    evict_full(&mut tc, leaf, /* remaining_size = */ 0);
    let result = tc.insert(&insert_params_swa(
        &vec![1, 2, 3],
        &[20, 21, 22],
        /* prev_prefix_len = */ 0,
        /* swa_evicted_seqlen = */ 3,
    ));
    assert!(result.cache_actions.is_empty());
    assert!(!tc.arena.has_device_value(leaf, SWA));
}

#[test]
fn reinsert_with_live_swa_skips_recovery() {
    let mut tc = swa_core(/* window = */ 8, /* page_size = */ 1);
    tc.insert(&insert_params_swa(&vec![1, 2, 3], &[10, 11, 12], 0, 0));
    let root = tc.arena.root();
    let leaf = child_of(&tc, root, &[1]);
    tc.set_component_device_value(
        tc.arena.node(leaf).id,
        SWA,
        Tensor::from_slice(&[50i64, 51, 52]),
    )
    .expect("live test node");
    evict_full(&mut tc, leaf, /* remaining_size = */ 0);
    let result = tc.insert(&insert_params_swa(&vec![1, 2, 3], &[20, 21, 22], 0, 0));
    // The SWA value is already live: no rebuild is emitted.
    assert!(result.cache_actions.is_empty());
    assert!(
        tc.arena
            .device_value(leaf, SWA)
            .equal(&Tensor::from_slice(&[50i64, 51, 52]))
    );
}

#[test]
fn reinsert_boundary_at_the_node_start_rebuilds_the_whole_node() {
    let mut tc = swa_core(/* window = */ 8, /* page_size = */ 1);
    tc.insert(&insert_params_swa(&vec![1, 2, 3], &[10, 11, 12], 0, 0));
    tc.insert(&insert_params_swa(
        &vec![1, 2, 3, 4, 5],
        &[30, 31, 32, 13, 14],
        0,
        0,
    ));
    let root = tc.arena.root();
    let a = child_of(&tc, root, &[1]);
    let b = child_of(&tc, a, &[4]);
    evict_full(&mut tc, b, /* remaining_size = */ 3);
    // a is an out-of-window tombstone (all duplicate); b unevicts and
    // rebuilds in full, no split.
    let result = tc.insert(&insert_params_swa(
        &vec![1, 2, 3, 4, 5],
        &[20, 21, 22, 23, 24],
        /* prev_prefix_len = */ 0,
        /* swa_evicted_seqlen = */ 3,
    ));
    assert_eq!(tc.arena.node(b).key, vec![4, 5]);
    let [action0, action1] = result.cache_actions.as_slice() else {
        panic!(
            "expected FreeDeviceKVFullOnly then SwaRebuild, got {:?}",
            action_kinds(&result.cache_actions)
        );
    };
    let FreeDeviceKVFullOnly {
        indices: duplicates,
        tree_owned,
    } = expect_action::<FreeDeviceKVFullOnly>(action0.as_ref());
    assert!(!*tree_owned);
    let SwaRebuild {
        node_id,
        source_value,
    } = expect_action::<SwaRebuild>(action1.as_ref());
    assert!(duplicates[0].equal(&Tensor::from_slice(&[20i64, 21, 22])));
    assert_eq!(*node_id, tc.arena.node(b).id);
    assert!(source_value.equal(&Tensor::from_slice(&[23i64, 24])));
}

#[test]
fn walk_split_redistributes_the_live_swa_value() {
    let mut tc = swa_core(/* window = */ 4, /* page_size = */ 1);
    tc.insert(&insert_params_swa(
        &vec![1, 2, 3, 4],
        &[10, 11, 12, 13],
        0,
        0,
    ));
    let root = tc.arena.root();
    let node = child_of(&tc, root, &[1]);
    tc.set_component_device_value(
        tc.arena.node(node).id,
        SWA,
        Tensor::from_slice(&[50i64, 51, 52, 53]),
    )
    .expect("live test node");
    let result = tc.insert(&insert_params_swa(&vec![1, 2, 9], &[20, 21, 29], 0, 0));
    assert_eq!(result.prefix_len, 2);
    let parent = child_of(&tc, root, &[1]);
    let leaf = child_of(&tc, parent, &[9]);
    // The split slices the SWA value alongside the Full value; both sides
    // stay in the SWA device LRU.
    assert!(
        tc.arena
            .device_value(parent, SWA)
            .equal(&Tensor::from_slice(&[50i64, 51]))
    );
    assert!(
        tc.arena
            .device_value(node, SWA)
            .equal(&Tensor::from_slice(&[52i64, 53]))
    );
    assert!(tc.device_lru_list(SWA).in_list(Some(parent)));
    assert!(tc.device_lru_list(SWA).in_list(Some(node)));
    let [action0, action1] = result.cache_actions.as_slice() else {
        panic!("expected FreeDeviceKV then SwaRebuild");
    };
    let FreeDeviceKV {
        indices: duplicates,
    } = expect_action::<FreeDeviceKV>(action0.as_ref());
    let SwaRebuild {
        node_id,
        source_value,
    } = expect_action::<SwaRebuild>(action1.as_ref());
    assert!(duplicates[0].equal(&Tensor::from_slice(&[20i64, 21])));
    assert_eq!(*node_id, tc.arena.node(leaf).id);
    assert!(source_value.equal(&Tensor::from_slice(&[29i64])));
}

#[test]
fn redistribute_on_node_split_slices_host_values_and_parks_tombstones() {
    let mut tc = swa_core(/* window = */ 4, /* page_size = */ 1);
    tc.insert(&insert_params_swa(&vec![1, 2], &[10, 11], 0, 0));
    let root = tc.arena.root();
    let node = child_of(&tc, root, &[1]);
    tc.arena
        .set_host_value(node, SWA, Tensor::from_slice(&[70i64, 71]));
    tc.host_lru_list_mut(SWA).insert_mru(node);
    let (parent, action) = tc.split_node_(node, /* split_len = */ 1);
    assert!(action.is_none());
    assert!(
        tc.arena
            .host_value(parent, SWA)
            .equal(&Tensor::from_slice(&[70i64]))
    );
    assert!(
        tc.arena
            .host_value(node, SWA)
            .equal(&Tensor::from_slice(&[71i64]))
    );
    // Both sides are device tombstones: the parent joins the host LRU, the
    // child stays listed.
    assert!(tc.host_lru_list(SWA).in_list(Some(parent)));
    assert!(tc.host_lru_list(SWA).in_list(Some(node)));
}

#[test]
fn redistribute_on_node_split_keeps_device_valued_sides_off_the_host_lru() {
    let mut tc = swa_core(/* window = */ 4, /* page_size = */ 1);
    tc.insert(&insert_params_swa(&vec![1, 2], &[10, 11], 0, 0));
    let root = tc.arena.root();
    let node = child_of(&tc, root, &[1]);
    tc.set_component_device_value(
        tc.arena.node(node).id,
        SWA,
        Tensor::from_slice(&[50i64, 51]),
    )
    .expect("live test node");
    tc.arena
        .set_host_value(node, SWA, Tensor::from_slice(&[70i64, 71]));
    tc.arena
        .node_mut(node)
        .set_lock_ref_(ValueSlotIdx::device(SWA), 2);
    let (parent, _) = tc.split_node_(node, /* split_len = */ 1);
    // Device-valued sides slice both tiers and inherit the SWA lock_ref;
    // neither enters the host LRU.
    assert!(
        tc.arena
            .device_value(parent, SWA)
            .equal(&Tensor::from_slice(&[50i64]))
    );
    assert!(
        tc.arena
            .host_value(parent, SWA)
            .equal(&Tensor::from_slice(&[70i64]))
    );
    assert_eq!(tc.arena.device_lock_ref(parent, SWA), 2);
    assert_eq!(tc.arena.device_lock_ref(node, SWA), 2);
    assert_eq!(tc.host_lru_list(SWA).len(), 0);
}

#[test]
fn redistribute_on_node_split_lists_an_unlisted_tombstone_child() {
    let mut tc = swa_core(/* window = */ 4, /* page_size = */ 1);
    tc.insert(&insert_params_swa(&vec![1, 2], &[10, 11], 0, 0));
    let root = tc.arena.root();
    let node = child_of(&tc, root, &[1]);
    tc.arena
        .set_host_value(node, SWA, Tensor::from_slice(&[70i64, 71]));
    let (parent, _) = tc.split_node_(node, /* split_len = */ 1);
    // Neither side was in the host LRU; both device tombstones join it.
    assert!(tc.host_lru_list(SWA).in_list(Some(parent)));
    assert!(tc.host_lru_list(SWA).in_list(Some(node)));
}

#[test]
fn acquire_lock_walks_until_the_window_fills_and_stamps_the_crossing_node() {
    let mut tc = swa_core(/* window = */ 2, /* page_size = */ 1);
    let [a, b, c] = chain(&mut tc);
    store_swa_device(&mut tc, a);
    store_swa_device(&mut tc, b);
    store_swa_device(&mut tc, c);
    let result = swa_component(2).acquire_component_lock(
        &mut tc,
        c,
        IncLockRefResult::default(),
        /* lock_host = */ false,
    );
    assert_eq!(tc.arena.device_lock_ref(c, SWA), 1);
    assert_eq!(tc.arena.device_lock_ref(b, SWA), 1);
    assert_eq!(tc.arena.device_lock_ref(a, SWA), 0);
    // The walk fills the 2-atom window at b; b carries the first minted uuid.
    assert_eq!(
        result.component_lock_uuids[&(SWA.idx() as u8)],
        Some(100_000_000_000_001)
    );
    assert!(result.component_host_lock_uuids.is_empty());
    assert_eq!(node_swa_uuid(&tc, b), Some(100_000_000_000_001));
    assert_eq!(node_swa_uuid(&tc, c), None);
    assert_eq!(tc.swa_evictable_size(), 1);
    assert_eq!(tc.swa_protected_size(), 2);
}

#[test]
fn acquire_lock_overshooting_the_window_stops_at_the_crossing_node() {
    let mut tc = swa_core(/* window = */ 3, /* page_size = */ 1);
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
    let b = tc
        .arena
        .alloc_child(
            a,
            /* key = */ vec![3, 4],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    let c = tc
        .arena
        .alloc_child(
            b,
            /* key = */ vec![5, 6],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    store_swa_device(&mut tc, a);
    store_swa_device(&mut tc, b);
    store_swa_device(&mut tc, c);
    let result = swa_component(3).acquire_component_lock(
        &mut tc,
        c,
        IncLockRefResult::default(),
        /* lock_host = */ false,
    );
    // The 2-atom nodes overshoot the 3-atom window at b (2 -> 4): the walk
    // stops there, stamps b, and leaves a untouched.
    assert_eq!(tc.arena.device_lock_ref(c, SWA), 1);
    assert_eq!(tc.arena.device_lock_ref(b, SWA), 1);
    assert_eq!(tc.arena.device_lock_ref(a, SWA), 0);
    assert_eq!(
        result.component_lock_uuids[&(SWA.idx() as u8)],
        Some(100_000_000_000_001)
    );
    assert_eq!(node_swa_uuid(&tc, b), Some(100_000_000_000_001));
    assert_eq!(node_swa_uuid(&tc, a), None);
    assert_eq!(tc.swa_evictable_size(), 2);
    assert_eq!(tc.swa_protected_size(), 4);
}

#[test]
fn acquire_lock_reuses_the_stamped_uuid_and_shifts_sizes_once() {
    let mut tc = swa_core(/* window = */ 2, /* page_size = */ 1);
    let [a, b, c] = chain(&mut tc);
    store_swa_device(&mut tc, a);
    store_swa_device(&mut tc, b);
    store_swa_device(&mut tc, c);
    let swa = swa_component(2);
    let first = swa.acquire_component_lock(
        &mut tc,
        c,
        IncLockRefResult::default(),
        /* lock_host = */ false,
    );
    let second = swa.acquire_component_lock(
        &mut tc,
        c,
        IncLockRefResult::default(),
        /* lock_host = */ false,
    );
    assert_eq!(
        second.component_lock_uuids[&(SWA.idx() as u8)],
        first.component_lock_uuids[&(SWA.idx() as u8)]
    );
    assert_eq!(tc.arena.device_lock_ref(c, SWA), 2);
    assert_eq!(tc.arena.device_lock_ref(b, SWA), 2);
    assert_eq!(tc.swa_evictable_size(), 1);
    assert_eq!(tc.swa_protected_size(), 2);
}

#[test]
fn acquire_lock_counts_tombstones_toward_the_window() {
    let mut tc = swa_core(/* window = */ 2, /* page_size = */ 1);
    let [a, b, c] = chain(&mut tc);
    store_swa_device(&mut tc, a);
    store_swa_device(&mut tc, c);
    let result = swa_component(2).acquire_component_lock(
        &mut tc,
        c,
        IncLockRefResult::default(),
        /* lock_host = */ false,
    );
    // The valueless b is counted too (no ledger move); position-based
    // coverage fills the window at b, so a stays outside the segment.
    assert_eq!(tc.arena.device_lock_ref(c, SWA), 1);
    assert_eq!(tc.arena.device_lock_ref(b, SWA), 1);
    assert_eq!(tc.arena.device_lock_ref(a, SWA), 0);
    assert!(result.component_lock_uuids[&(SWA.idx() as u8)].is_some());
    assert_eq!(
        node_swa_uuid(&tc, b),
        result.component_lock_uuids[&(SWA.idx() as u8)]
    );
}

#[test]
fn acquire_lock_under_the_window_reaches_the_root_without_a_uuid() {
    let mut tc = swa_core(/* window = */ 100, /* page_size = */ 1);
    let [a, b] = chain(&mut tc);
    store_swa_device(&mut tc, a);
    store_swa_device(&mut tc, b);
    let result = swa_component(100).acquire_component_lock(
        &mut tc,
        b,
        IncLockRefResult::default(),
        /* lock_host = */ false,
    );
    assert_eq!(result.component_lock_uuids[&(SWA.idx() as u8)], None);
    assert_eq!(tc.arena.device_lock_ref(a, SWA), 1);
    assert_eq!(tc.arena.device_lock_ref(b, SWA), 1);
    assert_eq!(tc.swa_evictable_size(), 0);
    assert_eq!(tc.swa_protected_size(), 2);
}

#[test]
fn inc_lock_ref_runs_full_and_swa_walks_together() {
    let mut tc = swa_core(/* window = */ 2, /* page_size = */ 1);
    let [a, b, c] = chain(&mut tc);
    store_swa_device(&mut tc, a);
    store_swa_device(&mut tc, b);
    store_swa_device(&mut tc, c);
    let result = tc
        .inc_lock_ref(tc.arena.node(c).id, ComponentSet::EMPTY)
        .expect("live test node");
    // FULL counts its valueless bottom segment (no ledger move); SWA locks
    // its window.
    assert_eq!(result.delta, Some(0));
    assert_eq!(tc.arena.device_lock_ref(c, FULL), 1);
    assert_eq!(tc.arena.device_lock_ref(b, FULL), 1);
    assert_eq!(tc.arena.device_lock_ref(a, FULL), 1);
    assert!(result.component_lock_uuids[&(SWA.idx() as u8)].is_some());
    assert_eq!(tc.arena.device_lock_ref(c, SWA), 1);
    assert_eq!(tc.arena.device_lock_ref(b, SWA), 1);
    assert_eq!(tc.arena.device_lock_ref(a, SWA), 0);
}

#[test]
fn inc_host_lock_ref_runs_full_and_swa_host_arms_together() {
    let mut tc = swa_core(/* window = */ 2, /* page_size = */ 1);
    let [a, b, c] = chain(&mut tc);
    for node in [a, b, c] {
        set_swa_host(&mut tc, node);
    }
    tc.arena
        .set_host_value(c, FULL, Tensor::from_slice(&[0i64]));
    let result = tc
        .inc_host_lock_ref(tc.arena.node(c).id)
        .expect("live test node");
    // FULL pins only the anchor; SWA walks its host window up to b.
    assert_eq!(tc.arena.host_lock_ref(c, FULL), 1);
    assert_eq!(tc.arena.host_lock_ref(b, FULL), 0);
    assert_eq!(tc.arena.host_lock_ref(c, SWA), 1);
    assert_eq!(tc.arena.host_lock_ref(b, SWA), 1);
    assert_eq!(tc.arena.host_lock_ref(a, SWA), 0);
    assert!(result.component_host_lock_uuids[&(SWA.idx() as u8)].is_some());
    // The release replays the acquire's uuid and unwinds both arms.
    let params = result.to_dec_params();
    tc.dec_host_lock_ref(tc.arena.node(c).id, &params)
        .expect("live test node");
    assert_eq!(tc.arena.host_lock_ref(c, FULL), 0);
    assert_eq!(tc.arena.host_lock_ref(c, SWA), 0);
    assert_eq!(tc.arena.host_lock_ref(b, SWA), 0);
    // Only the dispatcher's final leaf-set pass sees the fully-unlocked anchor.
    assert!(tc.evictable_host_leaves.contains(c));
}

#[test]
fn unanchored_receipts_are_rejected_before_any_release() {
    use std::panic::{AssertUnwindSafe, catch_unwind};

    let mut tc = swa_core(/* window = */ 2, /* page_size = */ 1);
    let [a, b, c] = chain(&mut tc);
    for node in [a, b, c] {
        store_swa_device(&mut tc, node);
        set_swa_host(&mut tc, node);
    }
    tc.arena
        .set_host_value(c, FULL, Tensor::from_slice(&[0i64]));
    let leaf = tc.arena.node(c).id;
    let device_lock = tc
        .inc_lock_ref(leaf, ComponentSet::EMPTY)
        .expect("live test node");
    let host_lock = tc.inc_host_lock_ref(leaf).expect("live test node");
    let unanchored = |lock: &IncLockRefResult| DecLockRefParams {
        node_id: None,
        ..lock.to_dec_params()
    };
    let lock_state = |tc: &UnifiedTreeCore<Vec<i64>>| {
        let refs: Vec<_> = [a, b, c]
            .into_iter()
            .flat_map(|n| [FULL, SWA].map(|ct| (n, ct)))
            .map(|(n, ct)| {
                (
                    tc.arena.device_lock_ref(n, ct),
                    tc.arena.host_lock_ref(n, ct),
                )
            })
            .collect();
        let sizes = (
            tc.protected_size(),
            tc.swa_protected_size(),
            tc.swa_evictable_size(),
        );
        (refs, sizes)
    };
    let before = lock_state(&tc);
    let mut device_frees = HashMap::new();
    let mut host_frees = HashMap::new();
    let mut cache_actions = Vec::new();

    assert!(
        catch_unwind(AssertUnwindSafe(|| {
            tc.dec_lock_ref(leaf, &unanchored(&device_lock), /* skip_swa = */ false)
        }))
        .is_err()
    );
    assert!(
        catch_unwind(AssertUnwindSafe(|| {
            tc.dec_host_lock_ref(leaf, &unanchored(&host_lock))
        }))
        .is_err()
    );
    assert!(
        catch_unwind(AssertUnwindSafe(|| {
            tc.dec_swa_lock_only(
                leaf,
                &unanchored(&device_lock),
                &mut device_frees,
                &mut host_frees,
                &mut cache_actions,
            )
        }))
        .is_err()
    );
    assert!(
        catch_unwind(AssertUnwindSafe(|| {
            tc.dec_window_lock_only(
                leaf,
                SWA,
                &unanchored(&device_lock),
                &mut device_frees,
                &mut host_frees,
                &mut cache_actions,
            )
        }))
        .is_err()
    );
    assert_eq!(lock_state(&tc), before);
    assert!(device_frees.is_empty() && host_frees.is_empty());
    assert!(cache_actions.is_empty());

    // The anchored receipts still release exactly what was acquired.
    tc.dec_lock_ref(
        leaf,
        &device_lock.to_dec_params(),
        /* skip_swa = */ false,
    )
    .expect("live test node");
    tc.dec_host_lock_ref(leaf, &host_lock.to_dec_params())
        .expect("live test node");
    for node in [a, b, c] {
        for ct in [FULL, SWA] {
            assert_eq!(tc.arena.device_lock_ref(node, ct), 0);
            assert_eq!(tc.arena.host_lock_ref(node, ct), 0);
        }
    }
}

#[test]
fn dec_host_lock_ref_with_the_inner_uuid_leaves_an_outer_window_pinned() {
    let mut tc = swa_core(/* window = */ 2, /* page_size = */ 1);
    let [a, b, c] = chain(&mut tc);
    for node in [a, b, c] {
        set_swa_host(&mut tc, node);
    }
    // Overlapping host windows: {c, b} stamps its uuid at b, {b, a} at a.
    let inner = tc
        .inc_host_lock_ref(tc.arena.node(c).id)
        .expect("live test node");
    tc.inc_host_lock_ref(tc.arena.node(b).id)
        .expect("live test node");
    assert!(inner.component_host_lock_uuids[&(SWA.idx() as u8)].is_some());
    assert_eq!(tc.arena.host_lock_ref(c, SWA), 1);
    assert_eq!(tc.arena.host_lock_ref(b, SWA), 2);
    assert_eq!(tc.arena.host_lock_ref(a, SWA), 1);
    // Releasing the inner window with its own uuid stops at b; the outer
    // window's lock above the boundary survives.
    let params = inner.to_dec_params();
    tc.dec_host_lock_ref(tc.arena.node(c).id, &params)
        .expect("live test node");
    assert_eq!(tc.arena.host_lock_ref(c, SWA), 0);
    assert_eq!(tc.arena.host_lock_ref(b, SWA), 1);
    assert_eq!(tc.arena.host_lock_ref(a, SWA), 1);
}

#[test]
fn acquire_host_lock_walks_until_the_window_fills_and_stamps_the_host_uuid() {
    let mut tc = swa_core(/* window = */ 2, /* page_size = */ 1);
    let [a, b, c] = chain(&mut tc);
    for node in [a, b, c] {
        set_swa_host(&mut tc, node);
        tc.host_lru_list_mut(SWA).insert_mru(node);
    }
    let result = swa_component(2).acquire_component_lock(
        &mut tc,
        c,
        IncLockRefResult::default(),
        /* lock_host = */ true,
    );
    assert_eq!(tc.arena.host_lock_ref(c, SWA), 1);
    assert_eq!(tc.arena.host_lock_ref(b, SWA), 1);
    assert_eq!(tc.arena.host_lock_ref(a, SWA), 0);
    // The window fills at b; b carries the host uuid and leaves the host LRU.
    assert_eq!(
        result.component_host_lock_uuids[&(SWA.idx() as u8)],
        Some(100_000_000_000_001)
    );
    assert!(result.component_lock_uuids.is_empty());
    assert_eq!(node_swa_host_uuid(&tc, b), Some(100_000_000_000_001));
    assert_eq!(node_swa_host_uuid(&tc, c), None);
    assert!(!tc.host_lru_list(SWA).in_list(Some(c)));
    assert!(!tc.host_lru_list(SWA).in_list(Some(b)));
    assert!(tc.host_lru_list(SWA).in_list(Some(a)));
    // Host locks never touch the device tier or its sizes.
    assert_eq!(tc.arena.device_lock_ref(c, SWA), 0);
    assert_eq!(tc.swa_evictable_size(), 0);
    assert_eq!(tc.swa_protected_size(), 0);
}

#[test]
fn acquire_host_lock_reuses_the_stamped_uuid_and_skips_unlisted_nodes() {
    let mut tc = swa_core(/* window = */ 2, /* page_size = */ 1);
    let [a, b, c] = chain(&mut tc);
    for node in [a, b, c] {
        set_swa_host(&mut tc, node);
    }
    let swa = swa_component(2);
    let first = swa.acquire_component_lock(
        &mut tc,
        c,
        IncLockRefResult::default(),
        /* lock_host = */ true,
    );
    let second = swa.acquire_component_lock(
        &mut tc,
        c,
        IncLockRefResult::default(),
        /* lock_host = */ true,
    );
    assert_eq!(
        second.component_host_lock_uuids[&(SWA.idx() as u8)],
        first.component_host_lock_uuids[&(SWA.idx() as u8)]
    );
    assert_eq!(tc.arena.host_lock_ref(c, SWA), 2);
    assert_eq!(tc.arena.host_lock_ref(b, SWA), 2);
    assert_eq!(tc.arena.host_lock_ref(a, SWA), 0);
}

#[test]
fn acquire_host_lock_counts_host_tombstones_toward_the_window() {
    let mut tc = swa_core(/* window = */ 2, /* page_size = */ 1);
    let [a, b, c] = chain(&mut tc);
    set_swa_host(&mut tc, a);
    set_swa_host(&mut tc, c);
    let result = swa_component(2).acquire_component_lock(
        &mut tc,
        c,
        IncLockRefResult::default(),
        /* lock_host = */ true,
    );
    // The host-valueless b is counted too; position-based coverage fills
    // the window at b, so a stays outside the segment.
    assert_eq!(tc.arena.host_lock_ref(c, SWA), 1);
    assert_eq!(tc.arena.host_lock_ref(b, SWA), 1);
    assert_eq!(tc.arena.host_lock_ref(a, SWA), 0);
    assert_eq!(
        node_swa_host_uuid(&tc, b),
        result.component_host_lock_uuids[&(SWA.idx() as u8)]
    );
    assert!(result.component_host_lock_uuids[&(SWA.idx() as u8)].is_some());
}

#[test]
fn acquire_host_lock_under_the_window_reaches_the_root_without_a_uuid() {
    let mut tc = swa_core(/* window = */ 100, /* page_size = */ 1);
    let [a, b] = chain(&mut tc);
    set_swa_host(&mut tc, a);
    set_swa_host(&mut tc, b);
    let result = swa_component(100).acquire_component_lock(
        &mut tc,
        b,
        IncLockRefResult::default(),
        /* lock_host = */ true,
    );
    assert_eq!(result.component_host_lock_uuids[&(SWA.idx() as u8)], None);
    assert_eq!(tc.arena.host_lock_ref(a, SWA), 1);
    assert_eq!(tc.arena.host_lock_ref(b, SWA), 1);
}

#[test]
fn acquire_host_lock_delists_only_on_the_host_ref_transition() {
    let mut tc = swa_core(/* window = */ 2, /* page_size = */ 1);
    let [a, b, c] = chain(&mut tc);
    for node in [a, b, c] {
        store_swa_device(&mut tc, node);
        set_swa_host(&mut tc, node);
        tc.host_lru_list_mut(SWA).insert_mru(node);
    }
    let swa = swa_component(2);
    // A held device lock must not stand in for the host ref transition.
    let _ = swa.acquire_component_lock(
        &mut tc,
        c,
        IncLockRefResult::default(),
        /* lock_host = */ false,
    );
    let _ = swa.acquire_component_lock(
        &mut tc,
        c,
        IncLockRefResult::default(),
        /* lock_host = */ true,
    );
    assert!(!tc.host_lru_list(SWA).in_list(Some(c)));
    assert!(!tc.host_lru_list(SWA).in_list(Some(b)));
    assert!(tc.host_lru_list(SWA).in_list(Some(a)));
    // A re-listed node with a live host lock stays listed on re-acquire.
    tc.host_lru_list_mut(SWA).insert_mru(b);
    let _ = swa.acquire_component_lock(
        &mut tc,
        c,
        IncLockRefResult::default(),
        /* lock_host = */ true,
    );
    assert!(tc.host_lru_list(SWA).in_list(Some(b)));
    assert_eq!(tc.arena.host_lock_ref(c, SWA), 2);
    assert_eq!(tc.arena.host_lock_ref(b, SWA), 2);
}

#[test]
fn acquire_host_lock_stamps_the_host_tier_uuid_field_only() {
    let mut tc = swa_core(/* window = */ 2, /* page_size = */ 1);
    let [a, b, c] = chain(&mut tc);
    for node in [a, b, c] {
        set_swa_host(&mut tc, node);
    }
    let result = swa_component(2).acquire_component_lock(
        &mut tc,
        c,
        IncLockRefResult::default(),
        /* lock_host = */ true,
    );
    // The boundary uuid lands on the host-tier field; the device field stays clear.
    assert_eq!(
        result.component_host_lock_uuids[&(SWA.idx() as u8)],
        Some(100_000_000_000_001)
    );
    assert_eq!(node_swa_host_uuid(&tc, b), Some(100_000_000_000_001));
    assert_eq!(node_swa_uuid(&tc, b), None);
    assert_eq!(node_swa_host_uuid(&tc, c), None);
    assert_eq!(node_swa_uuid(&tc, c), None);
    let _ = a;
}

#[test]
fn device_and_host_lock_walks_mint_independent_uuids() {
    let mut tc = swa_core(/* window = */ 2, /* page_size = */ 1);
    let [a, b, c] = chain(&mut tc);
    for node in [a, b, c] {
        store_swa_device(&mut tc, node);
        set_swa_host(&mut tc, node);
    }
    let swa = swa_component(2);
    let device = swa.acquire_component_lock(
        &mut tc,
        c,
        IncLockRefResult::default(),
        /* lock_host = */ false,
    );
    let host = swa.acquire_component_lock(
        &mut tc,
        c,
        IncLockRefResult::default(),
        /* lock_host = */ true,
    );
    assert_eq!(
        device.component_lock_uuids[&(SWA.idx() as u8)],
        Some(100_000_000_000_001)
    );
    assert_eq!(
        host.component_host_lock_uuids[&(SWA.idx() as u8)],
        Some(100_000_000_000_002)
    );
    assert_eq!(node_swa_uuid(&tc, b), Some(100_000_000_000_001));
    assert_eq!(node_swa_host_uuid(&tc, b), Some(100_000_000_000_002));
}

#[test]
fn eviction_priority_is_zero_for_leaf_one_for_internal() {
    let swa = swa_component(4);
    assert_eq!(
        <SwaComponent as TreeComponent<Vec<i64>>>::eviction_priority(&swa, true),
        0
    );
    assert_eq!(
        <SwaComponent as TreeComponent<Vec<i64>>>::eviction_priority(&swa, false),
        1
    );
}

#[test]
fn evict_component_device_frees_the_full_indices_and_tombstones_swa() {
    let mut tc = swa_core(/* window = */ 4, /* page_size = */ 1);
    tc.insert(&insert_params_swa(&vec![1, 2], &[10, 11], 0, 0));
    let root = tc.arena.root();
    let node = child_of(&tc, root, &[1]);
    tc.set_component_device_value(
        tc.arena.node(node).id,
        SWA,
        Tensor::from_slice(&[50i64, 51]),
    )
    .expect("live test node");
    let mut device_frees = HashMap::new();
    let mut host_frees = HashMap::new();
    let (freed, host_freed) = swa_component(4).evict_component(
        &mut tc,
        node,
        &mut device_frees,
        &mut host_frees,
        &mut Vec::new(),
        EvictLayer::Device,
    );
    assert_eq!((freed, host_freed), (2, 0));
    // The freed indices are the FULL slice (SWA slots pair through it);
    // the FULL value itself stays on the node.
    assert!(device_frees[&SWA][0].equal(&Tensor::from_slice(&[10i64, 11])));
    assert!(!tc.arena.has_device_value(node, SWA));
    assert!(
        tc.arena
            .device_value(node, FULL)
            .equal(&Tensor::from_slice(&[10i64, 11]))
    );
    assert_eq!(tc.swa_evictable_size(), 0);
}

#[test]
fn evict_component_device_parks_a_remaining_host_value() {
    let mut tc = swa_core(/* window = */ 4, /* page_size = */ 1);
    tc.insert(&insert_params_swa(&vec![1, 2], &[10, 11], 0, 0));
    let root = tc.arena.root();
    let node = child_of(&tc, root, &[1]);
    tc.set_component_device_value(
        tc.arena.node(node).id,
        SWA,
        Tensor::from_slice(&[50i64, 51]),
    )
    .expect("live test node");
    set_swa_host(&mut tc, node);
    let mut device_frees = HashMap::new();
    let mut host_frees = HashMap::new();
    swa_component(4).evict_component(
        &mut tc,
        node,
        &mut device_frees,
        &mut host_frees,
        &mut Vec::new(),
        EvictLayer::Device,
    );
    assert!(tc.arena.has_host_value(node, SWA));
    assert!(tc.host_lru_list(SWA).in_list(Some(node)));
    assert!(host_frees.is_empty());
}

#[test]
fn evict_component_host_frees_and_delists_the_host_value() {
    let mut tc = swa_core(/* window = */ 4, /* page_size = */ 1);
    tc.insert(&insert_params_swa(&vec![1, 2], &[10, 11], 0, 0));
    let root = tc.arena.root();
    let node = child_of(&tc, root, &[1]);
    set_swa_host(&mut tc, node);
    tc.host_lru_list_mut(SWA).insert_mru(node);
    let mut device_frees = HashMap::new();
    let mut host_frees = HashMap::new();
    let (freed, host_freed) = swa_component(4).evict_component(
        &mut tc,
        node,
        &mut device_frees,
        &mut host_frees,
        &mut Vec::new(),
        EvictLayer::Host,
    );
    assert_eq!((freed, host_freed), (0, 2));
    assert!(host_frees[&SWA][0].equal(&Tensor::from_slice(&[0i64, 0])));
    assert!(!tc.arena.has_host_value(node, SWA));
    assert!(!tc.host_lru_list(SWA).in_list(Some(node)));
    assert!(device_frees.is_empty());
}

#[test]
fn release_lock_returns_the_window_to_evictable() {
    let mut tc = swa_core(/* window = */ 2, /* page_size = */ 1);
    let [a, b, c] = chain(&mut tc);
    store_swa_device(&mut tc, a);
    store_swa_device(&mut tc, b);
    store_swa_device(&mut tc, c);
    let swa = swa_component(2);
    let result = swa.acquire_component_lock(
        &mut tc,
        c,
        IncLockRefResult::default(),
        /* lock_host = */ false,
    );
    let params = result.to_dec_params();
    swa.release_component_lock(&mut tc, c, &params, /* lock_host = */ false);
    assert_eq!(tc.arena.device_lock_ref(c, SWA), 0);
    assert_eq!(tc.arena.device_lock_ref(b, SWA), 0);
    assert_eq!(tc.arena.device_lock_ref(a, SWA), 0);
    assert_eq!(tc.swa_evictable_size(), 3);
    assert_eq!(tc.swa_protected_size(), 0);
}

#[test]
fn release_lock_keeps_sizes_while_other_locks_remain() {
    let mut tc = swa_core(/* window = */ 2, /* page_size = */ 1);
    let [a, b, c] = chain(&mut tc);
    store_swa_device(&mut tc, a);
    store_swa_device(&mut tc, b);
    store_swa_device(&mut tc, c);
    let swa = swa_component(2);
    let first = swa.acquire_component_lock(
        &mut tc,
        c,
        IncLockRefResult::default(),
        /* lock_host = */ false,
    );
    let _ = swa.acquire_component_lock(
        &mut tc,
        c,
        IncLockRefResult::default(),
        /* lock_host = */ false,
    );
    let params = first.to_dec_params();
    swa.release_component_lock(&mut tc, c, &params, /* lock_host = */ false);
    assert_eq!(tc.arena.device_lock_ref(c, SWA), 1);
    assert_eq!(tc.arena.device_lock_ref(b, SWA), 1);
    assert_eq!(tc.swa_evictable_size(), 1);
    assert_eq!(tc.swa_protected_size(), 2);
}

#[test]
fn release_lock_replays_the_tombstone_skips() {
    let mut tc = swa_core(/* window = */ 2, /* page_size = */ 1);
    let [a, b, c] = chain(&mut tc);
    store_swa_device(&mut tc, a);
    store_swa_device(&mut tc, c);
    let swa = swa_component(2);
    let result = swa.acquire_component_lock(
        &mut tc,
        c,
        IncLockRefResult::default(),
        /* lock_host = */ false,
    );
    // b gained a device value AFTER the acquire recorded it as a tombstone.
    store_swa_device(&mut tc, b);
    let params = result.to_dec_params();
    swa.release_component_lock(&mut tc, c, &params, /* lock_host = */ false);
    assert_eq!(tc.arena.device_lock_ref(c, SWA), 0);
    assert_eq!(tc.arena.device_lock_ref(b, SWA), 0);
    assert_eq!(tc.arena.device_lock_ref(a, SWA), 0);
    assert_eq!(tc.swa_evictable_size(), 3);
    assert_eq!(tc.swa_protected_size(), 0);
}

#[test]
fn release_lock_stops_at_the_window_uuid() {
    let mut tc = swa_core(/* window = */ 2, /* page_size = */ 1);
    let [a, b, c] = chain(&mut tc);
    store_swa_device(&mut tc, a);
    store_swa_device(&mut tc, b);
    store_swa_device(&mut tc, c);
    let swa = swa_component(2);
    let result = swa.acquire_component_lock(
        &mut tc,
        c,
        IncLockRefResult::default(),
        /* lock_host = */ false,
    );
    // A manually locked ancestor above the window must stay untouched.
    tc.arena
        .node_mut(a)
        .set_lock_ref_(ValueSlotIdx::device(SWA), 1);
    let params = result.to_dec_params();
    swa.release_component_lock(&mut tc, c, &params, /* lock_host = */ false);
    assert_eq!(tc.arena.device_lock_ref(c, SWA), 0);
    assert_eq!(tc.arena.device_lock_ref(b, SWA), 0);
    assert_eq!(tc.arena.device_lock_ref(a, SWA), 1);
}

#[test]
fn release_host_lock_stops_at_the_host_uuid_boundary() {
    let mut tc = swa_core(/* window = */ 2, /* page_size = */ 1);
    let [a, b, c] = chain(&mut tc);
    for node in [a, b, c] {
        set_swa_host(&mut tc, node);
        tc.host_lru_list_mut(SWA).insert_mru(node);
    }
    let swa = swa_component(2);
    let result = swa.acquire_component_lock(
        &mut tc,
        c,
        IncLockRefResult::default(),
        /* lock_host = */ true,
    );
    // A second request holds its own host lock on a, above the boundary b.
    let _ = swa.acquire_component_lock(
        &mut tc,
        a,
        IncLockRefResult::default(),
        /* lock_host = */ true,
    );
    let params = result.to_dec_params();
    swa.release_component_lock(&mut tc, c, &params, /* lock_host = */ true);
    assert_eq!(tc.arena.host_lock_ref(c, SWA), 0);
    assert_eq!(tc.arena.host_lock_ref(b, SWA), 0);
    assert_eq!(tc.arena.host_lock_ref(a, SWA), 1);
    assert!(!tc.host_lru_list(SWA).in_list(Some(a)));
}

#[test]
#[should_panic(expected = "SWA segment release hit lock_ref=0")]
fn release_lock_without_the_boundary_uuid_dies_at_the_segment_edge() {
    let mut tc = swa_core(/* window = */ 1, /* page_size = */ 1);
    let [_a, _b, c] = chain(&mut tc);
    store_swa_device(&mut tc, c);
    let swa = swa_component(1);
    // The 1-atom window locks only the acquired node c.
    let _ = swa.acquire_component_lock(
        &mut tc,
        c,
        IncLockRefResult::default(),
        /* lock_host = */ false,
    );
    // An incorrect root boundary overshoots into unlocked territory
    // and dies there instead of silently stealing whatever it crosses.
    swa.release_component_lock(
        &mut tc,
        c,
        &DecLockRefParams {
            component_lock_uuids: HashMap::from([(SWA.idx() as u8, None)]),
            ..Default::default()
        },
        /* lock_host = */ false,
    );
}

#[test]
fn release_host_lock_reparks_tombstoned_host_nodes() {
    let mut tc = swa_core(/* window = */ 2, /* page_size = */ 1);
    let [a, b, c] = chain(&mut tc);
    for node in [a, b, c] {
        set_swa_host(&mut tc, node);
        tc.host_lru_list_mut(SWA).insert_mru(node);
    }
    let swa = swa_component(2);
    let result = swa.acquire_component_lock(
        &mut tc,
        c,
        IncLockRefResult::default(),
        /* lock_host = */ true,
    );
    let params = result.to_dec_params();
    swa.release_component_lock(&mut tc, c, &params, /* lock_host = */ true);
    assert_eq!(tc.arena.host_lock_ref(c, SWA), 0);
    assert_eq!(tc.arena.host_lock_ref(b, SWA), 0);
    assert!(tc.host_lru_list(SWA).in_list(Some(c)));
    assert!(tc.host_lru_list(SWA).in_list(Some(b)));
    assert!(tc.host_lru_list(SWA).in_list(Some(a)));
}

#[test]
fn inc_then_dec_lock_ref_roundtrips_with_dec_params() {
    let mut tc = swa_core(/* window = */ 2, /* page_size = */ 1);
    let [a, b, c] = chain(&mut tc);
    store_swa_device(&mut tc, a);
    store_swa_device(&mut tc, b);
    store_swa_device(&mut tc, c);
    let result = tc
        .inc_lock_ref(tc.arena.node(c).id, ComponentSet::EMPTY)
        .expect("live test node");
    let params = result.to_dec_params();
    tc.dec_lock_ref(tc.arena.node(c).id, &params, /* skip_swa = */ false)
        .expect("live test node");
    assert_eq!(tc.arena.device_lock_ref(c, SWA), 0);
    assert_eq!(tc.arena.device_lock_ref(b, SWA), 0);
    assert_eq!(tc.swa_evictable_size(), 3);
    assert_eq!(tc.swa_protected_size(), 0);
}

#[test]
fn dec_window_lock_only_preserves_full_and_mamba_locks() {
    let (mut tc, [_, _, leaf]) = internal_swa_write_back_fixture(2, 1, true);
    let receipt = tc.inc_lock_ref(leaf, ComponentSet::EMPTY).unwrap();
    let idx = tc.arena.resolve(leaf).unwrap();
    let mut params = receipt.to_dec_params();
    let mut device_frees = HashMap::new();
    let mut host_frees = HashMap::new();
    assert_eq!(tc.component_protected_size(SWA), 2);
    tc.dec_window_lock_only(
        leaf,
        SWA,
        &params,
        &mut device_frees,
        &mut host_frees,
        &mut Vec::new(),
    )
    .unwrap();
    assert_eq!(tc.arena.device_lock_ref(idx, SWA), 0);
    assert_eq!(tc.arena.device_lock_ref(idx, FULL), 1);
    assert_eq!(tc.arena.device_lock_ref(idx, MAMBA), 1);
    assert_eq!(tc.component_protected_size(SWA), 0);
    assert_eq!(tc.component_protected_size(FULL), 3);
    assert_eq!(tc.component_protected_size(MAMBA), 1);
    assert!(device_frees.is_empty());
    assert!(host_frees.is_empty());

    // The later receipt skips only the window already released; Mamba must
    // still be released together with Full.
    params.skipped_lock_components.insert(SWA);
    tc.dec_lock_ref(leaf, &params, false).unwrap();
    assert_eq!(tc.component_protected_size(FULL), 0);
    assert_eq!(tc.component_protected_size(MAMBA), 0);
    tc.sanity_check(&[], &[]);
}

#[test]
fn dec_window_lock_only_ignores_root_and_skipped_window() {
    let (mut tc, [_, _, leaf]) = internal_swa_write_back_fixture(2, 1, true);
    let mut device_frees = HashMap::new();
    let mut host_frees = HashMap::new();
    tc.dec_window_lock_only(
        tc.arena.node(tc.arena.root()).id,
        SWA,
        &DecLockRefParams {
            node_id: Some(tc.arena.node(tc.arena.root()).id),
            ..Default::default()
        },
        &mut device_frees,
        &mut host_frees,
        &mut Vec::new(),
    )
    .unwrap();
    let receipt = tc.inc_lock_ref(leaf, ComponentSet::of(SWA)).unwrap();
    let params = receipt.to_dec_params();
    assert!(!params.component_lock_uuids.contains_key(&(SWA.idx() as u8)));
    tc.dec_window_lock_only(
        leaf,
        SWA,
        &params,
        &mut device_frees,
        &mut host_frees,
        &mut Vec::new(),
    )
    .unwrap();
    assert_eq!(tc.component_protected_size(FULL), 3);
    assert_eq!(tc.component_protected_size(MAMBA), 1);
    assert_eq!(tc.component_protected_size(SWA), 0);
    assert!(device_frees.is_empty());
    assert!(host_frees.is_empty());
    tc.dec_lock_ref(leaf, &params, false).unwrap();
    tc.sanity_check(&[], &[]);
}

#[test]
#[should_panic(expected = "lock receipt anchored on node")]
fn dec_window_lock_only_checks_receipt_anchor_before_skipping() {
    let (mut tc, [other, _, leaf]) = internal_swa_write_back_fixture(2, 1, true);
    let receipt = tc.inc_lock_ref(leaf, ComponentSet::of(SWA)).unwrap();
    tc.dec_window_lock_only(
        other,
        SWA,
        &receipt.to_dec_params(),
        &mut HashMap::new(),
        &mut HashMap::new(),
        &mut Vec::new(),
    )
    .unwrap();
}

#[test]
fn dec_swa_lock_only_releases_swa_while_full_stays_locked() {
    let mut tc = swa_core(/* window = */ 2, /* page_size = */ 1);
    let [a, b, c] = chain(&mut tc);
    for node in [a, b, c] {
        store_swa_device(&mut tc, node);
        let len = tc.arena.node(node).key.atom_len();
        tc.arena
            .set_device_value(node, FULL, Tensor::from_slice(&vec![9i64; len]));
    }
    // Fund FULL's evictable counter for its lock walk (raw slot sets skip it).
    tc.component_state_mut(FULL).evictable_size = 3;
    let result = tc
        .inc_lock_ref(tc.arena.node(c).id, ComponentSet::EMPTY)
        .expect("live test node");
    let mut device_frees = HashMap::new();
    let mut host_frees = HashMap::new();
    tc.dec_swa_lock_only(
        tc.arena.node(c).id,
        &result.to_dec_params(),
        &mut device_frees,
        &mut host_frees,
        &mut Vec::new(),
    )
    .expect("live test node");
    // SWA is early-released; the FULL locks on the path stay.
    assert_eq!(tc.arena.device_lock_ref(c, SWA), 0);
    assert_eq!(tc.arena.device_lock_ref(b, SWA), 0);
    assert_eq!(tc.arena.device_lock_ref(c, FULL), 1);
    assert_eq!(tc.arena.device_lock_ref(b, FULL), 1);
    // Full still locks the nodes, so nothing is device-leaf evictable.
    assert!(device_frees.is_empty());
    assert_eq!(tc.swa_evictable_size(), 3);
    assert_eq!(tc.swa_protected_size(), 0);
}

#[test]
fn dec_swa_lock_only_evicts_a_fully_unlocked_device_leaf() {
    let mut tc = swa_core(/* window = */ 2, /* page_size = */ 1);
    let [a, b, c] = chain(&mut tc);
    for node in [a, b, c] {
        store_swa_device(&mut tc, node);
        let len = tc.arena.node(node).key.atom_len();
        tc.arena
            .set_device_value(node, FULL, Tensor::from_slice(&vec![9i64; len]));
    }
    let swa = swa_component(2);
    let c_id = tc.arena.node(c).id;
    let result = swa.acquire_component_lock(
        &mut tc,
        c,
        IncLockRefResult {
            node_id: Some(c_id),
            ..Default::default()
        },
        /* lock_host = */ false,
    );
    let mut device_frees = HashMap::new();
    let mut host_frees = HashMap::new();
    tc.dec_swa_lock_only(
        tc.arena.node(c).id,
        &result.to_dec_params(),
        &mut device_frees,
        &mut host_frees,
        &mut Vec::new(),
    )
    .expect("live test node");
    // The fully unlocked leaf c is device-evicted on release; b keeps its
    // SWA value because its child still holds FULL KV.
    assert!(!tc.arena.has_device_value(c, SWA));
    assert!(device_frees[&SWA][0].equal(&Tensor::from_slice(&[9i64])));
    assert!(tc.arena.has_device_value(b, SWA));
    assert_eq!(tc.swa_evictable_size(), 2);
    assert_eq!(tc.swa_protected_size(), 0);
}

#[test]
fn dec_swa_lock_only_is_a_noop_without_the_swa_component() {
    let mut tc: UnifiedTreeCore<Vec<i64>> =
        UnifiedTreeCore::new(CacheInitParams::default(), vec![FULL]);
    let root = tc.arena.root();
    let mut device_frees = HashMap::new();
    let mut host_frees = HashMap::new();
    tc.dec_swa_lock_only(
        tc.arena.node(root).id,
        &DecLockRefParams {
            node_id: Some(tc.arena.node(root).id),
            skipped_lock_components: ComponentSet::EMPTY,
            ..Default::default()
        },
        &mut device_frees,
        &mut host_frees,
        &mut Vec::new(),
    )
    .expect("live test node");
    assert!(device_frees.is_empty());
}

#[test]
fn release_window_lock_breaks_on_a_tombstone_carrying_the_uuid() {
    let mut tc = swa_core(/* window = */ 100, /* page_size = */ 1);
    let [a, b, c] = chain(&mut tc);
    store_swa_device(&mut tc, a);
    store_swa_device(&mut tc, c);
    let swa = swa_component(100);
    let _ = swa.acquire_component_lock(
        &mut tc,
        c,
        IncLockRefResult::default(),
        /* lock_host = */ false,
    );
    // A stale uuid on the tombstone b ends the walk before a.
    tc.arena.node_mut(b).swa_uuid = Some(99);
    let mut device_frees = HashMap::new();
    let mut host_frees = HashMap::new();
    <SwaComponent as TreeComponent<Vec<i64>>>::release_window_lock(
        &swa,
        &mut tc,
        c,
        &DecLockRefParams {
            component_lock_uuids: HashMap::from([(SWA.idx() as u8, Some(99))]),
            ..Default::default()
        },
        &mut device_frees,
        &mut host_frees,
        &mut Vec::new(),
    );
    assert_eq!(tc.arena.device_lock_ref(c, SWA), 0);
    assert_eq!(tc.arena.device_lock_ref(a, SWA), 1);
}

#[test]
#[should_panic(expected = "release_window_lock is SWA-only")]
fn release_window_lock_panics_on_a_non_swa_component() {
    use crate::components::full::FullComponent;
    let mut tc = swa_core(/* window = */ 2, /* page_size = */ 1);
    let root = tc.arena.root();
    let mut device_frees = HashMap::new();
    let mut host_frees = HashMap::new();
    <FullComponent as TreeComponent<Vec<i64>>>::release_window_lock(
        &FullComponent,
        &mut tc,
        root,
        &DecLockRefParams::default(),
        &mut device_frees,
        &mut host_frees,
        &mut Vec::new(),
    );
}

#[test]
fn release_lock_skip_set_leaves_a_relocked_tombstone_credited() {
    let mut tc = swa_core(/* window = */ 2, /* page_size = */ 1);
    let [a, b, c] = chain(&mut tc);
    store_swa_device(&mut tc, a);
    store_swa_device(&mut tc, c);
    let swa = swa_component(2);
    let first = swa.acquire_component_lock(
        &mut tc,
        c,
        IncLockRefResult::default(),
        /* lock_host = */ false,
    );
    // b regains a value and a second request locks it before the first
    // release replays its tombstone skip set.
    store_swa_device(&mut tc, b);
    let _ = swa.acquire_component_lock(
        &mut tc,
        c,
        IncLockRefResult::default(),
        /* lock_host = */ false,
    );
    let params = first.to_dec_params();
    swa.release_component_lock(&mut tc, c, &params, /* lock_host = */ false);
    assert_eq!(tc.arena.device_lock_ref(c, SWA), 1);
    assert_eq!(tc.arena.device_lock_ref(b, SWA), 1);
    assert_eq!(tc.arena.device_lock_ref(a, SWA), 0);
    assert_eq!(tc.swa_evictable_size(), 1);
    assert_eq!(tc.swa_protected_size(), 2);
}

#[test]
#[should_panic(expected = "SWA segment release hit lock_ref=0")]
fn double_release_with_one_receipt_dies_loud() {
    let mut tc = swa_core(/* window = */ 2, /* page_size = */ 1);
    let [a, b, c] = chain(&mut tc);
    store_swa_device(&mut tc, a);
    store_swa_device(&mut tc, b);
    store_swa_device(&mut tc, c);
    let swa = swa_component(2);
    let result = swa.acquire_component_lock(
        &mut tc,
        c,
        IncLockRefResult::default(),
        /* lock_host = */ false,
    );
    let params = result.to_dec_params();
    swa.release_component_lock(&mut tc, c, &params, /* lock_host = */ false);
    // Consuming the same receipt twice dies at the first unlocked node.
    swa.release_component_lock(&mut tc, c, &params, /* lock_host = */ false);
}

#[test]
fn dec_swa_lock_only_releases_the_window_exactly_once() {
    let mut tc = swa_core(/* window = */ 2, /* page_size = */ 1);
    let [a, b, c] = chain(&mut tc);
    store_swa_device(&mut tc, a);
    store_swa_device(&mut tc, b);
    store_swa_device(&mut tc, c);
    let swa = swa_component(2);
    let c_id = tc.arena.node(c).id;
    let first = swa.acquire_component_lock(
        &mut tc,
        c,
        IncLockRefResult {
            node_id: Some(c_id),
            ..Default::default()
        },
        /* lock_host = */ false,
    );
    let _ = swa.acquire_component_lock(
        &mut tc,
        c,
        IncLockRefResult {
            node_id: Some(c_id),
            ..Default::default()
        },
        /* lock_host = */ false,
    );
    let mut device_frees = HashMap::new();
    let mut host_frees = HashMap::new();
    tc.dec_swa_lock_only(
        tc.arena.node(c).id,
        &first.to_dec_params(),
        &mut device_frees,
        &mut host_frees,
        &mut Vec::new(),
    )
    .expect("live test node");
    // The second window still holds the lock: refs drop to 1, sizes stay.
    assert_eq!(tc.arena.device_lock_ref(c, SWA), 1);
    assert_eq!(tc.arena.device_lock_ref(b, SWA), 1);
    assert_eq!(tc.swa_evictable_size(), 1);
    assert_eq!(tc.swa_protected_size(), 2);
    tc.dec_swa_lock_only(
        tc.arena.node(c).id,
        &first.to_dec_params(),
        &mut device_frees,
        &mut host_frees,
        &mut Vec::new(),
    )
    .expect("live test node");
    assert_eq!(tc.arena.device_lock_ref(c, SWA), 0);
    assert_eq!(tc.arena.device_lock_ref(b, SWA), 0);
    assert_eq!(tc.swa_evictable_size(), 3);
    assert_eq!(tc.swa_protected_size(), 0);
    let _ = a;
}

#[test]
fn dec_swa_lock_only_leaves_out_of_window_swa_locks_alone() {
    let mut tc = swa_core(/* window = */ 2, /* page_size = */ 1);
    let [a, b, c] = chain(&mut tc);
    store_swa_device(&mut tc, a);
    store_swa_device(&mut tc, b);
    store_swa_device(&mut tc, c);
    let swa = swa_component(2);
    let c_id = tc.arena.node(c).id;
    let result = swa.acquire_component_lock(
        &mut tc,
        c,
        IncLockRefResult {
            node_id: Some(c_id),
            ..Default::default()
        },
        /* lock_host = */ false,
    );
    // A holds a lock beyond the window (e.g. another request's window).
    tc.arena
        .node_mut(a)
        .set_lock_ref_(ValueSlotIdx::device(SWA), 1);
    tc.dec_evictable_size(SWA, 1);
    tc.inc_protected_size(SWA, 1);
    let mut device_frees = HashMap::new();
    let mut host_frees = HashMap::new();
    tc.dec_swa_lock_only(
        tc.arena.node(c).id,
        &result.to_dec_params(),
        &mut device_frees,
        &mut host_frees,
        &mut Vec::new(),
    )
    .expect("live test node");
    // Only the SWA window is released; a's out-of-window lock survives.
    assert_eq!(tc.arena.device_lock_ref(a, SWA), 1);
    assert_eq!(tc.arena.device_lock_ref(b, SWA), 0);
    assert_eq!(tc.arena.device_lock_ref(c, SWA), 0);
    assert_eq!(tc.swa_protected_size(), 1);
}

#[test]
#[should_panic(expected = "SWA window release hit lock_ref=0")]
fn release_window_lock_without_the_uuid_dies_past_the_boundary() {
    let mut tc = swa_core(/* window = */ 2, /* page_size = */ 1);
    let [a, b, c] = chain(&mut tc);
    store_swa_device(&mut tc, a);
    store_swa_device(&mut tc, b);
    store_swa_device(&mut tc, c);
    let swa = swa_component(2);
    let _ = swa.acquire_component_lock(
        &mut tc,
        c,
        IncLockRefResult::default(),
        /* lock_host = */ false,
    );
    let mut device_frees = HashMap::new();
    let mut host_frees = HashMap::new();
    // Without the boundary uuid the walk crosses the segment edge into the
    // unlocked a and dies there instead of stealing.
    swa.release_window_lock(
        &mut tc,
        c,
        &DecLockRefParams {
            component_lock_uuids: HashMap::from([(SWA.idx() as u8, None)]),
            ..Default::default()
        },
        &mut device_frees,
        &mut host_frees,
        &mut Vec::new(),
    );
}

#[test]
fn release_window_lock_passes_over_a_mid_chain_tombstone_without_a_uuid() {
    let mut tc = swa_core(/* window = */ 100, /* page_size = */ 1);
    let [a, b, c] = chain(&mut tc);
    store_swa_device(&mut tc, a);
    store_swa_device(&mut tc, c);
    let swa = swa_component(100);
    let receipt = swa.acquire_component_lock(
        &mut tc,
        c,
        IncLockRefResult::default(),
        /* lock_host = */ false,
    );
    let mut device_frees = HashMap::new();
    let mut host_frees = HashMap::new();
    // Walked-to-root acquire (window > chain): the uuid-less release counts
    // back through the mid-chain tombstone b and releases a.
    swa.release_window_lock(
        &mut tc,
        c,
        &receipt.to_dec_params(),
        &mut device_frees,
        &mut host_frees,
        &mut Vec::new(),
    );
    assert_eq!(tc.arena.device_lock_ref(c, SWA), 0);
    assert_eq!(tc.arena.device_lock_ref(b, SWA), 0);
    assert_eq!(tc.arena.device_lock_ref(a, SWA), 0);
    assert_eq!(tc.swa_protected_size(), 0);
}

#[test]
fn release_host_lock_does_not_repark_a_node_whose_host_value_was_taken() {
    let mut tc = swa_core(/* window = */ 2, /* page_size = */ 1);
    let [a] = chain(&mut tc);
    set_swa_host(&mut tc, a);
    tc.host_lru_list_mut(SWA).insert_mru(a);
    let swa = swa_component(2);
    let result = swa.acquire_component_lock(
        &mut tc,
        a,
        IncLockRefResult::default(),
        /* lock_host = */ true,
    );
    // The host value moved out while the lock was held; the node has no
    // device value either, so the release has nothing to park.
    let _ = tc.arena.take_host_value(a, SWA);
    let params = result.to_dec_params();
    swa.release_component_lock(&mut tc, a, &params, /* lock_host = */ true);
    assert_eq!(tc.arena.host_lock_ref(a, SWA), 0);
    assert!(!tc.host_lru_list(SWA).in_list(Some(a)));
}

#[test]
fn release_host_lock_skips_reparking_device_valued_nodes() {
    let mut tc = swa_core(/* window = */ 2, /* page_size = */ 1);
    let [a, b, c] = chain(&mut tc);
    for node in [a, b, c] {
        store_swa_device(&mut tc, node);
        set_swa_host(&mut tc, node);
        tc.host_lru_list_mut(SWA).insert_mru(node);
    }
    let swa = swa_component(2);
    let result = swa.acquire_component_lock(
        &mut tc,
        c,
        IncLockRefResult::default(),
        /* lock_host = */ true,
    );
    let params = result.to_dec_params();
    swa.release_component_lock(&mut tc, c, &params, /* lock_host = */ true);
    // Device-valued nodes never re-park in the host LRU on host release.
    assert!(!tc.host_lru_list(SWA).in_list(Some(c)));
    assert!(!tc.host_lru_list(SWA).in_list(Some(b)));
}

#[test]
fn release_host_lock_leaves_an_already_listed_node_listed() {
    let mut tc = swa_core(/* window = */ 2, /* page_size = */ 1);
    let [a, b, c] = chain(&mut tc);
    for node in [a, b, c] {
        set_swa_host(&mut tc, node);
        tc.host_lru_list_mut(SWA).insert_mru(node);
    }
    let swa = swa_component(2);
    let result = swa.acquire_component_lock(
        &mut tc,
        c,
        IncLockRefResult::default(),
        /* lock_host = */ true,
    );
    // Something re-listed b while the lock was held (e.g. a split re-park).
    tc.host_lru_list_mut(SWA).insert_mru(b);
    let params = result.to_dec_params();
    swa.release_component_lock(&mut tc, c, &params, /* lock_host = */ true);
    assert!(tc.host_lru_list(SWA).in_list(Some(b)));
    assert!(tc.host_lru_list(SWA).in_list(Some(c)));
    let _ = a;
}

// A three-node chain built through insert (leaf sets maintained), with
// SWA device values stored on every node.
fn swa_evict_chain(tc: &mut UnifiedTreeCore<Vec<i64>>) -> [NodeIdx_; 3] {
    tc.insert(&insert_params_swa(&vec![1], &[10], 0, 0));
    tc.insert(&insert_params_swa(&vec![1, 2], &[10, 11], 0, 0));
    tc.insert(&insert_params_swa(&vec![1, 2, 3], &[10, 11, 12], 0, 0));
    let root = tc.arena.root();
    let a = child_of(tc, root, &[1]);
    let b = child_of(tc, a, &[2]);
    let c = child_of(tc, b, &[3]);
    for node in [a, b, c] {
        store_swa_device(tc, node);
    }
    [a, b, c]
}

fn swa_tracker() -> HashMap<ComponentType, usize> {
    HashMap::from([(FULL, 0), (SWA, 0)])
}

// Extend `prefix` by `suffix` through insert; returns the new node, SWA still unset.
fn swa_extend(
    tc: &mut UnifiedTreeCore<Vec<i64>>,
    prefix: &mut Vec<i64>,
    suffix: &[i64],
) -> NodeIdx_ {
    prefix.extend_from_slice(suffix);
    let values: Vec<i64> = prefix.iter().map(|token| token + 100).collect();
    let node = tc.insert(&insert_params_swa(prefix, &values, 0, 0));
    tc.arena.resolve(node.last_device_node_id.unwrap()).unwrap()
}

// Run internal tombstone steps until the walk selects a leaf or stops.
fn swa_tombstone_steps(tc: &mut UnifiedTreeCore<Vec<i64>>) -> Option<NodeId> {
    let mut tracker = swa_tracker();
    loop {
        let (leaf, step) = tc.evict_device_next_node(SWA, &tracker);
        if leaf.is_some() || step.tracker.is_empty() {
            return leaf;
        }
        tracker.insert(SWA, tracker[&SWA] + step.tracker[&SWA]);
    }
}

#[test]
fn device_walk_tombstones_stale_windows_before_an_older_branch_tail() {
    let mut tc = swa_core(/* window = */ 2, /* page_size = */ 1);
    let (mut idle, mut busy) = (vec![], vec![]);
    let idle_head = swa_extend(&mut tc, &mut idle, &[1, 2]);
    let idle_tail = swa_extend(&mut tc, &mut idle, &[3, 4]);
    let busy_head = swa_extend(&mut tc, &mut busy, &[5, 6]);
    let busy_tail = swa_extend(&mut tc, &mut busy, &[7, 8]);
    for node in [idle_head, idle_tail, busy_head, busy_tail] {
        store_swa_device(&mut tc, node);
    }
    let idle_tail_id = tc.arena.node(idle_tail).id;

    tc.evict_device_start(SWA, 8);
    // Both heads go first; the walk then falls back to the tails in LRU order.
    assert_eq!(swa_tombstone_steps(&mut tc), Some(idle_tail_id));
    assert!(!tc.arena.has_device_value(idle_head, SWA));
    assert!(!tc.arena.has_device_value(busy_head, SWA));
    assert!(tc.arena.has_device_value(busy_tail, SWA));
    tc.evict_device_end(SWA);
    let matched = tc.match_prefix(&match_params(&idle));
    assert_eq!(matched.best_match_node_id, idle_tail_id);
    tc.sanity_check(&[], &[]);
}

#[test]
fn device_walk_spares_the_window_above_a_fork() {
    let mut tc = swa_core(/* window = */ 2, /* page_size = */ 1);
    let mut shared = vec![];
    let fork = swa_extend(&mut tc, &mut shared, &[1, 2]);
    let (mut left, mut right) = (shared.clone(), shared.clone());
    let left_head = swa_extend(&mut tc, &mut left, &[3, 4]);
    let left_tail = swa_extend(&mut tc, &mut left, &[5, 6]);
    let right_head = swa_extend(&mut tc, &mut right, &[7, 8]);
    let right_tail = swa_extend(&mut tc, &mut right, &[9, 10]);
    for node in [fork, left_head, left_tail, right_head, right_tail] {
        store_swa_device(&mut tc, node);
    }

    tc.evict_device_start(SWA, 4);
    assert_eq!(swa_tombstone_steps(&mut tc), None);
    tc.evict_device_end(SWA);
    assert!(tc.arena.has_device_value(fork, SWA));
    assert!(!tc.arena.has_device_value(left_head, SWA));
    assert!(!tc.arena.has_device_value(right_head, SWA));
    tc.sanity_check(&[], &[]);
}

#[test]
fn device_walk_treats_a_window_above_a_tombstone_as_stale() {
    let mut tc = swa_core(/* window = */ 4, /* page_size = */ 1);
    let (mut idle, mut busy) = (vec![], vec![]);
    let idle_tail = swa_extend(&mut tc, &mut idle, &[1, 2, 3, 4]);
    let chunk_window = swa_extend(&mut tc, &mut busy, &[10, 11, 12, 13]);
    // The freed node and the leaf below it together span less than one window.
    swa_extend(&mut tc, &mut busy, &[14]);
    let busy_tail = swa_extend(&mut tc, &mut busy, &[15]);
    for node in [idle_tail, chunk_window, busy_tail] {
        store_swa_device(&mut tc, node);
    }

    tc.evict_device_start(SWA, 4);
    assert_eq!(swa_tombstone_steps(&mut tc), None);
    tc.evict_device_end(SWA);
    assert!(!tc.arena.has_device_value(chunk_window, SWA));
    assert!(tc.arena.has_device_value(idle_tail, SWA));
    tc.sanity_check(&[], &[]);
}

#[test]
fn device_walk_spares_the_window_behind_a_prompt_end() {
    let mut tc = swa_core(/* window = */ 4, /* page_size = */ 1);
    let (mut older, mut conv) = (vec![], vec![]);
    let older_tail = swa_extend(&mut tc, &mut older, &[1, 2, 3, 4]);
    let prompt_head = swa_extend(&mut tc, &mut conv, &[10, 11]);
    conv.extend_from_slice(&[12, 13]);
    let values: Vec<i64> = conv.iter().map(|token| token + 100).collect();
    let mut params = insert_params_swa(&conv, &values, 0, 0);
    params.swa_prompt_end = true;
    let prompt_end = tc.insert(&params).last_device_node_id.unwrap();
    let prompt_end = tc.arena.resolve(prompt_end).unwrap();
    let reply = swa_extend(&mut tc, &mut conv, &[20, 21, 22, 23]);
    for node in [older_tail, prompt_head, prompt_end, reply] {
        store_swa_device(&mut tc, node);
    }

    tc.evict_device_start(SWA, 4);
    // The reply puts a window below both prompt nodes, yet they outlive the older tail.
    assert_eq!(
        swa_tombstone_steps(&mut tc),
        Some(tc.arena.node(older_tail).id)
    );
    assert!(tc.arena.has_device_value(prompt_head, SWA));
    assert!(tc.arena.has_device_value(prompt_end, SWA));
    tc.evict_device_end(SWA);
    tc.sanity_check(&[], &[]);
}

#[test]
fn device_walk_leaves_the_tails_it_spared_behind_the_marker() {
    let mut tc = swa_core(/* window = */ 2, /* page_size = */ 1);
    let (mut idle, mut busy) = (vec![], vec![]);
    let idle_tail = swa_extend(&mut tc, &mut idle, &[1, 2]);
    let busy_head = swa_extend(&mut tc, &mut busy, &[5, 6]);
    let busy_tail = swa_extend(&mut tc, &mut busy, &[7, 8]);
    for node in [idle_tail, busy_head, busy_tail] {
        store_swa_device(&mut tc, node);
    }

    tc.evict_device_start(SWA, 2);
    assert_eq!(swa_tombstone_steps(&mut tc), None);
    tc.evict_device_end(SWA);
    assert!(!tc.arena.has_device_value(busy_head, SWA));
    let lru = tc.device_lru_list(SWA);
    assert!(lru.is_spared(idle_tail));
    assert_eq!(lru.first_unspared(), Some(busy_tail));
    assert_eq!(lru.get_lru_no_lock(&tc.arena), Some(idle_tail));
    tc.sanity_check(&[], &[]);
}

#[test]
fn device_walk_rechecks_a_short_leaf_below_a_freed_window() {
    let mut tc = swa_core(/* window = */ 4, /* page_size = */ 1);
    let (mut conv, mut idle) = (vec![], vec![]);
    let window = swa_extend(&mut tc, &mut conv, &[1, 2, 3, 4]);
    let short = swa_extend(&mut tc, &mut conv, &[5]);
    let idle_tail = swa_extend(&mut tc, &mut idle, &[10, 11, 12, 13]);
    for node in [window, short, idle_tail] {
        store_swa_device(&mut tc, node);
    }
    // Window, idle tail, short leaf from least to most recent.
    for node in [window, idle_tail, short] {
        tc.device_lru_list_mut(SWA).reset_node_mru(node);
    }

    // Every window is a tail, so the walk reclaims the oldest: the window.
    tc.evict_device_start(SWA, 4);
    assert_eq!(swa_tombstone_steps(&mut tc), None);
    tc.evict_device_end(SWA);
    assert!(!tc.arena.has_device_value(window, SWA));
    // The short leaf has no full window left, so it goes before the idle tail.
    tc.evict_device_start(SWA, 1);
    assert_eq!(swa_tombstone_steps(&mut tc), Some(tc.arena.node(short).id));
    tc.evict_device_end(SWA);
    assert!(tc.arena.has_device_value(idle_tail, SWA));
    tc.sanity_check(&[], &[]);
}

// Run one SWA walk until it frees `tokens`, evicting the leaves it selects.
fn swa_walk(tc: &mut UnifiedTreeCore<Vec<i64>>, tokens: usize) {
    tc.evict_device_start(SWA, tokens);
    let mut tracker = swa_tracker();
    loop {
        let (leaf, step) = tc.evict_device_next_node(SWA, &tracker);
        let step = match leaf {
            Some(leaf) => tc.evict_device_leaf(leaf, /* is_write_back = */ false).unwrap().1,
            None if step.tracker.is_empty() => break,
            None => step,
        };
        let freed = step.tracker.get(&SWA).copied().unwrap_or(0);
        tracker.insert(SWA, tracker[&SWA] + freed);
    }
    tc.evict_device_end(SWA);
}

#[test]
fn device_walk_rechecks_the_window_above_a_freed_window() {
    let mut tc = swa_core(/* window = */ 4, /* page_size = */ 1);
    let (mut conv, mut idle) = (vec![], vec![]);
    let top = swa_extend(&mut tc, &mut conv, &[1, 2, 3, 4]);
    let mid = swa_extend(&mut tc, &mut conv, &[5, 6]);
    let leaf = swa_extend(&mut tc, &mut conv, &[7]);
    let idle_tail = swa_extend(&mut tc, &mut idle, &[10, 11, 12, 13]);
    for node in [top, mid, leaf, idle_tail] {
        store_swa_device(&mut tc, node);
    }
    // Mid, idle tail, top, leaf from least to most recent.
    for node in [mid, idle_tail, top, leaf] {
        tc.device_lru_list_mut(SWA).reset_node_mru(node);
    }

    // Every window is a tail, so the walk reclaims the oldest: mid.
    swa_walk(&mut tc, 2);
    assert!(!tc.arena.has_device_value(mid, SWA));
    // Top and the leaf now end no usable branch, so they go before the idle tail.
    swa_walk(&mut tc, 5);
    assert!(!tc.arena.has_device_value(top, SWA));
    assert!(tc.arena.has_device_value(idle_tail, SWA));
    tc.sanity_check(&[], &[]);
}

#[test]
fn device_walk_moves_past_a_leaf_the_caller_could_not_free() {
    let mut tc = swa_core(/* window = */ 4, /* page_size = */ 1);
    let (mut idle, mut busy) = (vec![], vec![]);
    let idle_tail = swa_extend(&mut tc, &mut idle, &[1, 2, 3, 4]);
    let chunk_window = swa_extend(&mut tc, &mut busy, &[10, 11, 12, 13]);
    swa_extend(&mut tc, &mut busy, &[14]);
    let short = swa_extend(&mut tc, &mut busy, &[15]);
    for node in [idle_tail, chunk_window, short] {
        store_swa_device(&mut tc, node);
    }

    tc.evict_device_start(SWA, 100);
    let tracker = swa_tracker();
    // Chunk's stale window is tombstoned, then the short leaf is offered.
    assert_eq!(tc.evict_device_next_node(SWA, &tracker).0, None);
    let short_id = tc.arena.node(short).id;
    assert_eq!(tc.evict_device_next_node(SWA, &tracker).0, Some(short_id));
    // Left in place, as after a failed backup, it is not offered again,
    // not even once the walk falls back to the LRU end.
    let idle_id = tc.arena.node(idle_tail).id;
    assert_eq!(tc.evict_device_next_node(SWA, &tracker).0, Some(idle_id));
    assert_eq!(tc.evict_device_next_node(SWA, &tracker).0, None);
    tc.evict_device_end(SWA);
    tc.sanity_check(&[], &[]);
}

fn internal_swa_write_back_fixture(
    window: usize,
    page_size: usize,
    with_mamba: bool,
) -> (UnifiedTreeCore<Vec<i64>>, [NodeId; 3]) {
    let mut tc = UnifiedTreeCore::new(
        CacheInitParams {
            page_size,
            swa_sliding_window_size: Some(window),
            mamba_cache_chunk_size: with_mamba.then_some(256),
            enable_hicache: true,
            has_swa_host_pool: true,
            is_write_back: true,
            ..Default::default()
        },
        if with_mamba {
            vec![FULL, SWA, MAMBA]
        } else {
            vec![FULL, SWA]
        },
    );
    let mut ids = [0; 3];
    for (i, id) in ids.iter_mut().enumerate() {
        let len = (i + 1) * page_size;
        let key: Vec<_> = (1..=len as i64).collect();
        let values: Vec<_> = (10..10 + len as i64).collect();
        let mut params = insert_params_swa(&key, &values, 0, 0);
        params.mamba_value = with_mamba.then(|| Tensor::from_slice(&[70 + i as i64]));
        *id = tc.insert(&params).last_device_node_id.unwrap();
        let idx = tc.arena.resolve(*id).unwrap();
        store_swa_device(&mut tc, idx);
    }
    (tc, ids)
}

fn commit_internal_swa_backup(tc: &mut UnifiedTreeCore<Vec<i64>>, node_id: NodeId) {
    let (full, mut transfers) = tc.build_backup_spec(node_id).unwrap();
    let nodes = transfers[&SWA][0].nodes_to_load.clone().unwrap();
    for transfer in transfers.values_mut().flatten() {
        transfer.host_indices = Some(transfer.device_indices.as_ref().unwrap() + 1000);
    }
    tc.commit_backup(node_id, full + 1000, transfers).unwrap();
    let nodes = tc.mark_write_through_pending(nodes, node_id).unwrap();
    tc.finish_write_through(nodes, node_id).unwrap();
}

fn request_internal_swa_backup(tc: &mut UnifiedTreeCore<Vec<i64>>, node: NodeId, needed: usize) {
    let (leaf, step) = tc.evict_device_next_node(SWA, &HashMap::new());
    assert_eq!(leaf, None);
    assert_eq!(step.swa_backup_node_id, Some(node));
    assert_eq!(step.swa_backup_num_tokens, needed);
    assert_eq!(step.mamba_backup_node_id, None);
    assert!(step.tracker.is_empty());
    assert!(step.device_frees.is_empty());
    assert!(step.host_frees.is_empty());
    assert_eq!(step.unbacked_tokens, 0);
    assert!(
        tc.arena
            .has_device_value(tc.arena.resolve(node).unwrap(), SWA)
    );
}

#[test]
fn internal_swa_write_back_keeps_full_and_host_window_after_backup() {
    let (mut tc, [a, b, c]) = internal_swa_write_back_fixture(2, 1, false);
    tc.evict_device_start(SWA, 3);
    request_internal_swa_backup(&mut tc, a, 1);
    commit_internal_swa_backup(&mut tc, a);
    let step = tc.finish_swa_state_eviction(a);
    assert_eq!(step.tracker, HashMap::from([(SWA, 1)]));
    assert!(step.device_frees[&SWA][0].equal(&Tensor::from_slice(&[10i64])));
    assert_eq!(step.device_frees.len(), 1);
    assert!(step.host_frees.is_empty());
    assert_eq!(step.unbacked_tokens, 0);
    let idx = tc.arena.resolve(a).unwrap();
    let node = tc.arena.node(idx);
    assert!(node.device_value(FULL).equal(&Tensor::from_slice(&[10i64])));
    assert!(node.host_value(FULL).equal(&Tensor::from_slice(&[1010i64])));
    assert!(node.host_value(SWA).equal(&Tensor::from_slice(&[1000i64])));
    assert!(!node.has_device_value(SWA));
    assert!(tc.host_lru_list(SWA).in_list(Some(idx)));
    let matched = tc.match_prefix(&match_params(&vec![1]));
    assert_eq!(matched.best_match_node_id, a);
    assert_eq!(matched.swa_host_hit_length, 1);

    // The next backup counts only B: A's SWA copy is already on host.
    request_internal_swa_backup(&mut tc, b, 1);
    tc.finish_swa_state_eviction(b);
    let (leaf, step) = tc.evict_device_next_node(SWA, &HashMap::from([(SWA, 2)]));
    assert_eq!(leaf, Some(c));
    assert_eq!(step.swa_backup_node_id, None);
    assert_eq!(step.swa_backup_num_tokens, 0);
    tc.evict_device_end(SWA);
    tc.sanity_check(&[], &[]);
}

#[test]
fn internal_swa_failed_backup_still_frees_and_obeys_the_budget() {
    let (mut tc, [a, b, _]) = internal_swa_write_back_fixture(2, 1, false);
    tc.evict_device_start(SWA, 1);
    request_internal_swa_backup(&mut tc, a, 1);
    let step = tc.finish_swa_state_eviction(a);
    assert_eq!(step.tracker, HashMap::from([(SWA, 1)]));
    let node = tc.arena.node(tc.arena.resolve(a).unwrap());
    assert!(node.has_device_value(FULL));
    assert!(!node.has_device_value(SWA));
    assert!(!node.has_host_value(SWA));
    let (next, exhausted) = tc.evict_device_next_node(SWA, &step.tracker);
    assert_eq!(next, None);
    assert!(exhausted.tracker.is_empty());
    assert_eq!(exhausted.swa_backup_node_id, None);
    assert_eq!(exhausted.swa_backup_num_tokens, 0);
    assert!(tc.arena.has_device_value(tc.arena.resolve(b).unwrap(), SWA));
    tc.evict_device_end(SWA);
    tc.sanity_check(&[], &[]);
}

#[test]
fn internal_swa_backup_counts_the_collected_window_including_page_overshoot() {
    for buffer_only in [false, true] {
        // Two 2-token nodes cover a 3-token window. Buffer mode stages B alone.
        let (mut tc, [a, b, c]) = internal_swa_write_back_fixture(3, 2, false);
        tc.is_host_memory_buffer_only = buffer_only;
        let a_idx = tc.arena.resolve(a).unwrap();
        // A fork under A makes every node a branch tail, so LRU order picks B.
        tc.insert(&insert_params_swa(
            &vec![1, 2, 7, 8],
            &[20, 21, 22, 23],
            0,
            0,
        ));
        tc.device_lru_list_mut(SWA).reset_node_mru(a_idx);
        tc.evict_device_start(SWA, 6);
        let needed = if buffer_only { 2 } else { 4 };
        request_internal_swa_backup(&mut tc, b, needed);
        let (_, transfers) = tc.build_backup_spec(b).unwrap();
        assert_eq!(
            transfers[&SWA][0].device_indices.as_ref().unwrap().numel(),
            needed
        );
        commit_internal_swa_backup(&mut tc, b);
        assert_eq!(
            tc.finish_swa_state_eviction(b).tracker,
            HashMap::from([(SWA, 2)])
        );
        let a_node = tc.arena.node(a_idx);
        assert!(a_node.has_device_value(SWA));
        assert_eq!(a_node.has_host_value(SWA), !buffer_only);
        let (next, _) = tc.evict_device_next_node(SWA, &HashMap::from([(SWA, 2)]));
        assert_eq!(next, Some(c));
        tc.evict_device_end(SWA);
        tc.sanity_check(&[], &[]);
    }
}

#[test]
fn a_backup_window_reads_past_nodes_a_queued_eviction_copy_covers() {
    // a -> b -> {c1 -> c2, d}, one token each, window 3. A queued write-back
    // copy of c2 covers c2, c1 and b; d's window then reaches a through b, as
    // it does once that copy's ack has landed.
    let mut tc = UnifiedTreeCore::new(
        CacheInitParams {
            page_size: 1,
            swa_sliding_window_size: Some(3),
            enable_hicache: true,
            has_swa_host_pool: true,
            is_write_back: true,
            ..Default::default()
        },
        vec![FULL, SWA],
    );
    let keys = [
        vec![1],
        vec![1, 2],
        vec![1, 2, 3],
        vec![1, 2, 3, 4],
        vec![1, 2, 5],
    ];
    let mut ids = Vec::new();
    for key in &keys {
        let values: Vec<i64> = key.iter().map(|t| t + 10).collect();
        let id = tc
            .insert(&insert_params_swa(key, &values, 0, 0))
            .last_device_node_id
            .unwrap();
        let idx = tc.arena.resolve(id).unwrap();
        store_swa_device(&mut tc, idx);
        ids.push(id);
    }
    let (a, b, c1, c2, d) = (ids[0], ids[1], ids[2], ids[3], ids[4]);
    let (full, mut transfers) = tc.build_backup_spec(c2).unwrap();
    let mut covered = transfers[&SWA][0].nodes_to_load.clone().unwrap();
    covered.sort_unstable();
    assert_eq!(covered, vec![b, c1, c2]);
    for transfer in transfers.values_mut().flatten() {
        transfer.host_indices = Some(transfer.device_indices.as_ref().unwrap() + 1000);
    }
    tc.commit_backup(c2, full + 1000, transfers).unwrap();
    let covered = tc.mark_write_through_pending(covered, c2).unwrap();
    tc.mark_write_back_queued(c2, covered).unwrap();

    let (_, transfers) = tc.build_backup_spec(d).unwrap();
    let mut window = transfers[&SWA][0].nodes_to_load.clone().unwrap();
    window.sort_unstable();
    assert_eq!(window, vec![a, d]);
}

#[test]
fn internal_swa_backup_guards_keep_the_existing_inline_tombstone() {
    for guard in [
        "no_hicache",
        "write_through",
        "no_swa_pool",
        "full_host",
        "swa_host",
        "pending",
    ] {
        let (mut tc, [a, _, _]) = internal_swa_write_back_fixture(2, 1, false);
        let idx = tc.arena.resolve(a).unwrap();
        match guard {
            "no_hicache" => tc.enable_hicache = false,
            "write_through" => tc.is_write_back = false,
            "no_swa_pool" => tc.has_swa_host_pool = false,
            "full_host" => {
                tc.commit_backup(a, Tensor::from_slice(&[100i64]), HashMap::new())
                    .unwrap();
                tc.mark_write_through_pending(vec![a], a).unwrap();
                tc.finish_write_through(vec![a], a).unwrap();
            }
            "swa_host" => {
                let (_, mut transfers) = tc.build_backup_spec(a).unwrap();
                transfers.get_mut(&SWA).unwrap()[0].host_indices =
                    Some(Tensor::from_slice(&[100i64]));
                tc.commit_backup(a, Tensor::from_slice(&[] as &[i64]), transfers)
                    .unwrap();
            }
            "pending" => tc.arena.node_mut(idx).write_through_pending_id = Some(a),
            _ => unreachable!(),
        }
        tc.evict_device_start(SWA, 1);
        let (next, step) = tc.evict_device_next_node(SWA, &HashMap::new());
        assert_eq!(next, None, "{guard}");
        assert_eq!(step.swa_backup_node_id, None, "{guard}");
        assert_eq!(step.swa_backup_num_tokens, 0, "{guard}");
        assert_eq!(step.tracker, HashMap::from([(SWA, 1)]), "{guard}");
        assert!(tc.arena.has_device_value(idx, FULL));
        assert!(!tc.arena.has_device_value(idx, SWA));
        tc.arena.node_mut(idx).write_through_pending_id = None;
        tc.evict_device_end(SWA);
        tc.sanity_check(&[], &[]);
    }
}

#[test]
fn internal_swa_resume_preserves_new_request_and_dma_locks() {
    for pending_backup in [false, true] {
        let (mut tc, [a, _, _]) = internal_swa_write_back_fixture(2, 1, false);
        tc.evict_device_start(SWA, 3);
        request_internal_swa_backup(&mut tc, a, 1);
        let idx = tc.arena.resolve(a).unwrap();
        let swa = swa_component(2);
        let lock = swa.acquire_component_lock(&mut tc, idx, IncLockRefResult::default(), false);
        if pending_backup {
            tc.arena.node_mut(idx).write_through_pending_id = Some(a);
        }
        let step = tc.finish_swa_state_eviction(a);
        assert!(step.tracker.is_empty());
        assert!(step.device_frees.is_empty());
        assert!(tc.arena.has_device_value(idx, SWA));
        tc.arena.node_mut(idx).write_through_pending_id = None;
        swa.release_component_lock(&mut tc, idx, &lock.to_dec_params(), false);
        // The first pass never passed the rescued A, so it offers A again once released.
        request_internal_swa_backup(&mut tc, a, 1);
        tc.evict_device_end(SWA);
        tc.sanity_check(&[], &[]);
    }
}

#[test]
fn internal_swa_resume_ignores_other_components_pending_markers() {
    for load_back in [false, true] {
        let (mut tc, [a, _, c]) = internal_swa_write_back_fixture(2, 1, false);
        tc.evict_device_start(SWA, 1);
        request_internal_swa_backup(&mut tc, a, 1);
        let idx = tc.arena.resolve(a).unwrap();
        if load_back {
            tc.arena.node_mut(idx).load_back_pending_id = Some(c);
        } else {
            tc.arena.node_mut(idx).write_through_pending_id = Some(c);
        }
        let step = tc.finish_swa_state_eviction(a);
        assert_eq!(step.tracker, HashMap::from([(SWA, 1)]));
        assert!(tc.arena.has_device_value(idx, FULL));
        assert!(!tc.arena.has_device_value(idx, SWA));
        let node = tc.arena.node_mut(idx);
        assert_eq!(
            if load_back {
                node.load_back_pending_id
            } else {
                node.write_through_pending_id
            },
            Some(c)
        );
        node.load_back_pending_id = None;
        node.write_through_pending_id = None;
        tc.evict_device_end(SWA);
        tc.sanity_check(&[], &[]);
    }
}

#[test]
fn internal_swa_resume_reselects_only_an_atomically_evictable_leaf() {
    use crate::components::full::FullComponent;
    for full_locked in [false, true] {
        let (mut tc, [a, b, c]) = internal_swa_write_back_fixture(2, 1, false);
        tc.evict_device_start(SWA, 1);
        request_internal_swa_backup(&mut tc, a, 1);
        tc.evict_device_leaf(c, false).unwrap();
        tc.evict_device_leaf(b, false).unwrap();
        let idx = tc.arena.resolve(a).unwrap();
        if full_locked {
            FullComponent.acquire_component_lock(&mut tc, idx, IncLockRefResult::default(), false);
        }
        let step = tc.finish_swa_state_eviction(a);
        let (next, exhausted) = tc.evict_device_next_node(SWA, &step.tracker);
        if full_locked {
            // Full alone is pinned; SWA finishes rather than endlessly requeueing.
            assert_eq!(step.tracker, HashMap::from([(SWA, 1)]));
            assert_eq!(next, None);
            assert!(!tc.arena.has_device_value(idx, SWA));
            FullComponent.release_component_lock(&mut tc, idx, &DecLockRefParams::default(), false);
        } else {
            assert!(step.tracker.is_empty());
            assert!(step.device_frees.is_empty());
            assert_eq!(next, Some(a));
            assert!(tc.arena.has_device_value(idx, SWA));
        }
        assert_eq!(exhausted.swa_backup_node_id, None);
        assert!(tc.arena.has_device_value(idx, FULL));
        tc.evict_device_end(SWA);
        tc.sanity_check(&[], &[]);
    }
}

#[test]
fn internal_swa_resume_does_not_touch_a_recycled_node() {
    let (mut tc, [a, b, c]) = internal_swa_write_back_fixture(2, 1, false);
    tc.evict_device_start(SWA, 1);
    request_internal_swa_backup(&mut tc, a, 1);
    for id in [c, b, a] {
        tc.evict_device_leaf(id, false).unwrap();
    }
    let replacement = tc
        .insert(&insert_params_swa(&vec![9], &[90], 0, 0))
        .last_device_node_id
        .unwrap();
    let idx = tc.arena.resolve(replacement).unwrap();
    store_swa_device(&mut tc, idx);
    assert!(tc.arena.resolve(a).is_err());
    let step = tc.finish_swa_state_eviction(a);
    assert!(step.tracker.is_empty());
    assert!(step.device_frees.is_empty());
    let (next, _) = tc.evict_device_next_node(SWA, &HashMap::new());
    assert_eq!(next, Some(replacement));
    assert!(tc.arena.has_device_value(idx, SWA));
    tc.evict_device_end(SWA);
    tc.sanity_check(&[], &[]);
}

#[test]
fn internal_swa_pending_protocol_prevents_double_free_and_allows_abandonment() {
    use std::panic::{AssertUnwindSafe, catch_unwind};
    let (mut tc, [a, b, _]) = internal_swa_write_back_fixture(2, 1, false);
    tc.evict_device_start(SWA, 1);
    request_internal_swa_backup(&mut tc, a, 1);
    assert!(
        catch_unwind(AssertUnwindSafe(
            || tc.evict_device_next_node(SWA, &HashMap::new())
        ))
        .is_err()
    );
    assert!(catch_unwind(AssertUnwindSafe(|| tc.finish_swa_state_eviction(b))).is_err());
    tc.evict_device_end(SWA);
    assert!(tc.arena.has_device_value(tc.arena.resolve(a).unwrap(), SWA));
    tc.evict_device_start(SWA, 1);
    request_internal_swa_backup(&mut tc, a, 1);
    assert_eq!(tc.finish_swa_state_eviction(a).tracker[&SWA], 1);
    assert!(catch_unwind(AssertUnwindSafe(|| tc.finish_swa_state_eviction(a))).is_err());
    tc.evict_device_end(SWA);
    tc.sanity_check(&[], &[]);
}

#[test]
fn internal_swa_write_back_preserves_host_mamba_before_device_cascade() {
    for backup_succeeds in [false, true] {
        let (mut tc, [a, _, _]) = internal_swa_write_back_fixture(2, 1, true);
        tc.evict_device_start(SWA, 1);
        request_internal_swa_backup(&mut tc, a, 1);
        if backup_succeeds {
            commit_internal_swa_backup(&mut tc, a);
        }
        let step = tc.finish_swa_state_eviction(a);
        assert_eq!(step.tracker, HashMap::from([(SWA, 1), (MAMBA, 1)]));
        assert!(step.device_frees[&MAMBA][0].equal(&Tensor::from_slice(&[70i64])));
        assert!(!step.device_frees.contains_key(&FULL));
        let node = tc.arena.node(tc.arena.resolve(a).unwrap());
        assert!(node.has_device_value(FULL));
        for ct in [SWA, MAMBA] {
            assert!(!node.has_device_value(ct));
            assert_eq!(node.has_host_value(ct), backup_succeeds);
        }
        tc.evict_device_end(SWA);
        tc.sanity_check(&[], &[]);
    }
}

#[test]
fn evict_walk_advances_one_allocator_mutation_per_call() {
    let mut tc = swa_core(/* window = */ 2, /* page_size = */ 1);
    let [a, b, c] = swa_evict_chain(&mut tc);
    let mut tracker = swa_tracker();
    let mut device_frees = HashMap::new();
    let mut host_frees = HashMap::new();
    tc.evict_device_start(SWA, /* request_cnt = */ 100);
    let (first, step) = tc.evict_device_next_node(SWA, &tracker);
    accumulate_step(step, &mut tracker, &mut device_frees, &mut host_frees);
    // Each internal tombstone is its own step so the allocator can observe
    // and reuse the freed slice before the walk mutates another node.
    assert_eq!(first, None);
    assert!(!tc.arena.has_device_value(a, SWA));
    assert!(tc.arena.has_device_value(b, SWA));
    assert!(tc.arena.has_device_value(c, SWA));
    assert_eq!(tracker[&SWA], 1);
    assert_eq!(device_frees[&SWA].len(), 1);
    assert!(device_frees[&SWA][0].equal(&Tensor::from_slice(&[10i64])));

    let (second, step) = tc.evict_device_next_node(SWA, &tracker);
    accumulate_step(step, &mut tracker, &mut device_frees, &mut host_frees);
    assert_eq!(second, None);
    assert!(!tc.arena.has_device_value(b, SWA));
    assert!(tc.arena.has_device_value(c, SWA));
    assert!(tc.arena.has_device_value(a, FULL));
    assert!(tc.arena.has_device_value(b, FULL));
    assert_eq!(tracker[&SWA], 2);
    assert_eq!(device_frees[&SWA].len(), 2);
    assert!(device_frees[&SWA][1].equal(&Tensor::from_slice(&[11i64])));

    let (third, step) = tc.evict_device_next_node(SWA, &tracker);
    accumulate_step(step, &mut tracker, &mut device_frees, &mut host_frees);
    assert_eq!(third, Some(tc.arena.node(c).id));
    assert_eq!(tracker[&SWA], 2);
    tc.evict_device_end(SWA);
}

#[test]
fn evict_walk_stops_at_the_token_budget() {
    let mut tc = swa_core(/* window = */ 2, /* page_size = */ 1);
    let [a, b, c] = swa_evict_chain(&mut tc);
    let mut tracker = swa_tracker();
    let mut device_frees = HashMap::new();
    let mut host_frees = HashMap::new();
    tc.evict_device_start(SWA, /* request_cnt = */ 1);
    let (next, step) = tc.evict_device_next_node(SWA, &tracker);
    accumulate_step(step, &mut tracker, &mut device_frees, &mut host_frees);
    // The first inline tombstone (a) fills the budget; b and c survive.
    assert_eq!(next, None);
    assert!(!tc.arena.has_device_value(a, SWA));
    assert!(tc.arena.has_device_value(b, SWA));
    assert!(tc.arena.has_device_value(c, SWA));
    assert_eq!(tracker[&SWA], 1);
    tc.evict_device_end(SWA);
}

#[test]
fn evict_walk_step_tracker_carries_only_the_deltas_over_the_baseline() {
    let mut tc = swa_core(/* window = */ 2, /* page_size = */ 1);
    let [_a, _b, _c] = swa_evict_chain(&mut tc);
    // A non-zero baseline stands in for prior steps' evictions.
    let baseline = HashMap::from([(FULL, 0), (SWA, 3)]);
    tc.evict_device_start(SWA, /* request_cnt = */ 100);
    let (next, step) = tc.evict_device_next_node(SWA, &baseline);
    assert_eq!(next, None);
    // One internal node tombstones: the step reports 1, not the running total.
    assert_eq!(step.tracker[&SWA], 1);
    tc.evict_device_end(SWA);
}

#[test]
fn evict_walk_skips_locked_nodes() {
    let mut tc = swa_core(/* window = */ 2, /* page_size = */ 1);
    let [a, b, c] = swa_evict_chain(&mut tc);
    tc.arena
        .node_mut(c)
        .set_lock_ref_(ValueSlotIdx::device(SWA), 1);
    let mut tracker = swa_tracker();
    let mut device_frees = HashMap::new();
    let mut host_frees = HashMap::new();
    tc.evict_device_start(SWA, /* request_cnt = */ 100);
    let (first, step) = tc.evict_device_next_node(SWA, &tracker);
    accumulate_step(step, &mut tracker, &mut device_frees, &mut host_frees);
    assert_eq!(first, None);
    assert_eq!(tracker[&SWA], 1);
    let (second, step) = tc.evict_device_next_node(SWA, &tracker);
    accumulate_step(step, &mut tracker, &mut device_frees, &mut host_frees);
    // a and b tombstone in separate steps; the locked c is invisible.
    assert_eq!(second, None);
    assert!(tc.arena.has_device_value(c, SWA));
    assert_eq!(tracker[&SWA], 2);
    let _ = (a, b);
    tc.evict_device_end(SWA);
}

#[test]
fn evict_walk_revalidates_a_delisted_cursor() {
    let mut tc = swa_core(/* window = */ 2, /* page_size = */ 1);
    let [a, b, c] = swa_evict_chain(&mut tc);
    tc.evict_device_start(SWA, /* request_cnt = */ 100);
    // The cursor (LRU-most a) is delisted before the walk resumes.
    tc.device_lru_list_mut(SWA).remove_node(a);
    let mut tracker = swa_tracker();
    let mut device_frees = HashMap::new();
    let mut host_frees = HashMap::new();
    let (next, step) = tc.evict_device_next_node(SWA, &tracker);
    accumulate_step(step, &mut tracker, &mut device_frees, &mut host_frees);
    // The walk resets to the list's LRU end (b) and performs one tombstone.
    assert_eq!(next, None);
    assert!(tc.arena.has_device_value(a, SWA));
    assert!(!tc.arena.has_device_value(b, SWA));
    tc.evict_device_end(SWA);
}

#[test]
fn evict_walk_second_call_resumes_past_the_returned_leaf() {
    let mut tc = swa_core(/* window = */ 2, /* page_size = */ 1);
    let [a, b, c] = swa_evict_chain(&mut tc);
    let mut tracker = swa_tracker();
    let mut device_frees = HashMap::new();
    let mut host_frees = HashMap::new();
    tc.evict_device_start(SWA, /* request_cnt = */ 100);
    let (first, step) = tc.evict_device_next_node(SWA, &tracker);
    accumulate_step(step, &mut tracker, &mut device_frees, &mut host_frees);
    assert_eq!(first, None);
    let (second, step) = tc.evict_device_next_node(SWA, &tracker);
    accumulate_step(step, &mut tracker, &mut device_frees, &mut host_frees);
    assert_eq!(second, None);
    let (third, step) = tc.evict_device_next_node(SWA, &tracker);
    accumulate_step(step, &mut tracker, &mut device_frees, &mut host_frees);
    assert_eq!(third, Some(tc.arena.node(c).id));
    // The driver has not delisted c yet: the pre-advanced cursor must not
    // hand the same leaf out again.
    let (fourth, step) = tc.evict_device_next_node(SWA, &tracker);
    accumulate_step(step, &mut tracker, &mut device_frees, &mut host_frees);
    assert_eq!(fourth, None);
    tc.evict_device_end(SWA);
    let _ = (a, b);
}

#[test]
fn evict_walk_start_skips_a_locked_lru_end() {
    let mut tc = swa_core(/* window = */ 2, /* page_size = */ 1);
    let [a, b, c] = swa_evict_chain(&mut tc);
    tc.arena
        .node_mut(a)
        .set_lock_ref_(ValueSlotIdx::device(SWA), 1);
    let mut tracker = swa_tracker();
    let mut device_frees = HashMap::new();
    let mut host_frees = HashMap::new();
    tc.evict_device_start(SWA, /* request_cnt = */ 100);
    let (first, step) = tc.evict_device_next_node(SWA, &tracker);
    accumulate_step(step, &mut tracker, &mut device_frees, &mut host_frees);
    // The locked LRU-end a is invisible; the walk starts at b.
    assert_eq!(first, None);
    assert!(tc.arena.has_device_value(a, SWA));
    assert!(!tc.arena.has_device_value(b, SWA));
    assert_eq!(tracker[&SWA], 1);
    let (second, step) = tc.evict_device_next_node(SWA, &tracker);
    accumulate_step(step, &mut tracker, &mut device_frees, &mut host_frees);
    assert_eq!(second, Some(tc.arena.node(c).id));
    tc.evict_device_end(SWA);
}

#[test]
fn evict_walk_revalidation_skips_a_locked_lru_end() {
    let mut tc = swa_core(/* window = */ 2, /* page_size = */ 1);
    let [a, b, c] = swa_evict_chain(&mut tc);
    tc.evict_device_start(SWA, /* request_cnt = */ 100);
    // The cursor's node leaves the list and the new LRU end gets locked
    // before the walk resumes.
    tc.device_lru_list_mut(SWA).remove_node(a);
    tc.arena
        .node_mut(b)
        .set_lock_ref_(ValueSlotIdx::device(SWA), 1);
    let mut tracker = swa_tracker();
    let mut device_frees = HashMap::new();
    let mut host_frees = HashMap::new();
    let (next, step) = tc.evict_device_next_node(SWA, &tracker);
    accumulate_step(step, &mut tracker, &mut device_frees, &mut host_frees);
    assert_eq!(next, Some(tc.arena.node(c).id));
    assert!(tc.arena.has_device_value(b, SWA));
    assert_eq!(tracker[&SWA], 0);
    tc.evict_device_end(SWA);
}

#[test]
fn evict_device_end_clears_the_walk_state() {
    let mut tc = swa_core(/* window = */ 2, /* page_size = */ 1);
    tc.evict_device_start(SWA, /* request_cnt = */ 1);
    tc.evict_device_end(SWA);
    // A second walk only starts cleanly when the end cleared the state.
    tc.evict_device_start(SWA, /* request_cnt = */ 1);
    tc.evict_device_end(SWA);
}

#[test]
#[should_panic(expected = "valueless node")]
fn evict_walk_asserts_a_valued_cursor_node() {
    let mut tc = swa_core(/* window = */ 2, /* page_size = */ 1);
    let [a, _b, _c] = swa_evict_chain(&mut tc);
    // a stays in the SWA LRU but loses its device value out of band.
    let _ = tc.arena.take_device_value(a, SWA);
    let tracker = swa_tracker();
    tc.evict_device_start(SWA, /* request_cnt = */ 100);
    tc.evict_device_next_node(SWA, &tracker);
}

#[test]
#[should_panic(expected = "Swa device eviction not started")]
fn evict_walk_requires_a_start() {
    let mut tc = swa_core(/* window = */ 2, /* page_size = */ 1);
    let tracker = swa_tracker();
    tc.evict_device_next_node(SWA, &tracker);
}

#[test]
fn try_device_value_and_evictable_size_read_the_swa_slots() {
    let mut tc = swa_core(/* window = */ 2, /* page_size = */ 1);
    let [a, b] = chain(&mut tc);
    store_swa_device(&mut tc, a);
    assert!(
        tc.get_component_device_value(tc.arena.node(a).id, SWA)
            .expect("live test node")
            .unwrap()
            .equal(&Tensor::from_slice(&[0i64]))
    );
    assert!(
        tc.get_component_device_value(tc.arena.node(b).id, SWA)
            .expect("live test node")
            .is_none()
    );
    assert_eq!(tc.evictable_size_(SWA), 1);
}

#[test]
fn redistribute_on_node_split_moves_the_swa_uuid_to_the_parent() {
    let mut tc = swa_core(/* window = */ 4, /* page_size = */ 1);
    tc.insert(&insert_params_swa(&vec![1, 2], &[10, 11], 0, 0));
    let root = tc.arena.root();
    let node = child_of(&tc, root, &[1]);
    tc.arena.node_mut(node).swa_uuid = Some(7);
    let (parent, _) = tc.split_node_(node, /* split_len = */ 1);
    assert_eq!(node_swa_uuid(&tc, parent), Some(7));
    assert_eq!(node_swa_uuid(&tc, node), None);
}

#[test]
fn redistribute_on_node_split_preserves_host_lock_state() {
    let mut tc = swa_core(/* window = */ 4, /* page_size = */ 1);
    tc.insert(&insert_params_swa(&vec![1, 2], &[10, 11], 0, 0));
    let root = tc.arena.root();
    let node = child_of(&tc, root, &[1]);
    // A host-locked tombstone mid-IO: both halves must stay pinned and out
    // of the host LRU, and the host boundary uuid moves to the parent.
    tc.arena
        .set_host_value(node, SWA, Tensor::from_slice(&[70i64, 71]));
    tc.arena
        .node_mut(node)
        .set_lock_ref_(ValueSlotIdx::host(SWA), 1);
    tc.arena.node_mut(node).swa_host_uuid = Some(9);
    let (parent, _) = tc.split_node_(node, /* split_len = */ 1);
    assert_eq!(tc.arena.host_lock_ref(parent, SWA), 1);
    assert_eq!(tc.arena.host_lock_ref(node, SWA), 1);
    assert_eq!(node_swa_host_uuid(&tc, parent), Some(9));
    assert_eq!(node_swa_host_uuid(&tc, node), None);
    assert!(!tc.host_lru_list(SWA).in_list(Some(parent)));
    assert!(!tc.host_lru_list(SWA).in_list(Some(node)));
}

#[test]
fn host_lock_receipt_releases_every_split_fragment() {
    let mut tc = swa_core(/* window = */ 4, /* page_size = */ 1);
    tc.insert(&insert_params_swa(
        &vec![1, 2, 3, 4],
        &[10, 11, 12, 13],
        0,
        0,
    ));
    let root = tc.arena.root();
    let node = child_of(&tc, root, &[1]);
    set_swa_host(&mut tc, node);

    let node_handle = tc.arena.node(node).id;
    let lock = tc.inc_host_lock_ref(node_handle).expect("live test node");
    assert!(
        lock.component_host_lock_uuids
            .contains_key(&(SWA.idx() as u8))
    );

    let (parent, _) = tc.split_node_(node, /* split_len = */ 2);
    assert_eq!(tc.arena.host_lock_ref(parent, SWA), 1);
    assert_eq!(tc.arena.host_lock_ref(node, SWA), 1);

    tc.dec_host_lock_ref(node_handle, &lock.to_dec_params())
        .expect("live test node");
    assert_eq!(tc.arena.host_lock_ref(parent, SWA), 0);
    assert_eq!(tc.arena.host_lock_ref(node, SWA), 0);
    assert!(tc.host_lru_list(SWA).in_list(Some(parent)));
    assert!(tc.host_lru_list(SWA).in_list(Some(node)));
}

#[test]
fn finalize_window_arithmetic_at_page_boundaries() {
    let mut tc = swa_core(/* window = */ 4, /* page_size = */ 2);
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
    let h = tc
        .arena
        .alloc_child(
            a,
            /* key = */ vec![3, 4],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    let c = tc
        .arena
        .alloc_child(
            h,
            /* key = */ vec![5, 6],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    set_swa_host(&mut tc, a);
    set_swa_host(&mut tc, h);
    set_swa_device(&mut tc, c);
    // The window of 4 lands exactly on the c/h page boundary sum: h is
    // counted, the page above it is not.
    let out = finalize(&tc, &swa_component(4), c, /* prior = */ 0);
    assert_eq!(out.swa_host_hit_length, 2);
}

#[test]
fn new_leaf_after_a_cached_prefix_splits_at_the_leaf_relative_boundary() {
    let mut tc = swa_core(/* window = */ 8, /* page_size = */ 1);
    tc.insert(&insert_params_swa(&vec![1, 2, 3], &[10, 11, 12], 0, 0));
    let root = tc.arena.root();
    let a = child_of(&tc, root, &[1]);
    let result = tc.insert(&insert_params_swa(
        &vec![1, 2, 3, 4, 5, 6],
        &[20, 21, 22, 23, 24, 25],
        /* prev_prefix_len = */ 3,
        /* swa_evicted_seqlen = */ 4,
    ));
    assert_eq!(result.prefix_len, 3);
    // The leaf starts at prefix 3, so the boundary at seqlen 4 is
    // leaf-relative offset 1: parent [4] tombstone, tail [5, 6] rebuilt.
    let p = child_of(&tc, a, &[4]);
    let leaf = child_of(&tc, p, &[5]);
    assert_eq!(tc.arena.node(p).key, vec![4]);
    assert_eq!(tc.arena.node(leaf).key, vec![5, 6]);
    assert!(
        tc.arena
            .device_value(p, FULL)
            .equal(&Tensor::from_slice(&[23i64]))
    );
    assert!(
        tc.arena
            .device_value(leaf, FULL)
            .equal(&Tensor::from_slice(&[24i64, 25]))
    );
    assert!(result.cache_actions.iter().any(|action| matches!(action.as_any().downcast_ref::<SwaRebuild>(), Some(SwaRebuild { node_id, source_value })
            if *node_id == tc.arena.node(leaf).id && source_value.equal(&Tensor::from_slice(&[24i64, 25])))));
    assert!(!result.cache_actions.iter().any(|action| matches!(action.as_any().downcast_ref::<SwaRebuild>(), Some(SwaRebuild { node_id, .. }) if *node_id == tc.arena.node(p).id)));
}

#[test]
fn new_leaf_boundary_split_and_window_cap_compose_in_one_commit() {
    for buffer_only in [false, true] {
        let mut tc = swa_core(/* window = */ 2, /* page_size = */ 1);
        if buffer_only {
            tc.set_host_memory_buffer_only();
        }
        tc.insert(&insert_params_swa(&vec![1, 2], &[10, 11], 0, 0));
        let root = tc.arena.root();
        let a = child_of(&tc, root, &[1]);
        let result = tc.insert(&insert_params_swa(
            &vec![1, 2, 3, 4, 5, 6, 7],
            &[20, 21, 22, 23, 24, 25, 26],
            /* prev_prefix_len = */ 2,
            /* swa_evicted_seqlen = */ 3,
        ));
        // Boundary split first ([3] tombstone), then the window cap splits the
        // in-window run into [4, 5] + [6, 7], rebuilt older-prefix-first.
        let p = child_of(&tc, a, &[3]);
        let capped = child_of(&tc, p, &[4]);
        let leaf = child_of(&tc, capped, &[6]);
        assert_eq!(tc.arena.node(p).key, vec![3]);
        assert_eq!(tc.arena.node(capped).key, vec![4, 5]);
        assert_eq!(tc.arena.node(leaf).key, vec![6, 7]);
        let rebuilds: Vec<NodeId> = result
            .cache_actions
            .iter()
            .filter_map(
                |action| match action.as_any().downcast_ref::<SwaRebuild>() {
                    Some(SwaRebuild { node_id, .. }) => Some(*node_id),
                    _ => None,
                },
            )
            .collect();
        assert_eq!(
            rebuilds,
            vec![tc.arena.node(capped).id, tc.arena.node(leaf).id]
        );
        assert!(result.cache_actions.iter().any(|action| matches!(action.as_any().downcast_ref::<SwaRebuild>(), Some(SwaRebuild { node_id, source_value })
                if *node_id == tc.arena.node(capped).id && source_value.equal(&Tensor::from_slice(&[23i64, 24])))));
        assert!(result.cache_actions.iter().any(|action| matches!(action.as_any().downcast_ref::<SwaRebuild>(), Some(SwaRebuild { node_id, source_value })
                if *node_id == tc.arena.node(leaf).id && source_value.equal(&Tensor::from_slice(&[25i64, 26])))));
        let split_ids: Vec<NodeId> = result
            .cache_actions
            .iter()
            .filter_map(|action| {
                match action
                    .as_any()
                    .downcast_ref::<UpdatePendingBackupOnNodeSplit>()
                {
                    Some(UpdatePendingBackupOnNodeSplit {
                        ack_id,
                        old_node_id,
                        new_node_id,
                        new_child_node_id,
                    }) => {
                        assert_eq!(*ack_id, None);
                        assert_eq!(*old_node_id, tc.arena.node(leaf).id);
                        assert_eq!(*new_child_node_id, tc.arena.node(leaf).id);
                        Some(*new_node_id)
                    }
                    _ => None,
                }
            })
            .collect();
        if buffer_only {
            assert_eq!(
                split_ids,
                vec![tc.arena.node(p).id, tc.arena.node(capped).id]
            );
            let first_rebuild = result
                .cache_actions
                .iter()
                .position(|action| {
                    matches!(
                        action.as_any().downcast_ref::<SwaRebuild>(),
                        Some(SwaRebuild { .. })
                    )
                })
                .unwrap();
            assert_eq!(
                result.cache_actions[..first_rebuild]
                    .iter()
                    .filter(|action| {
                        matches!(
                            action
                                .as_any()
                                .downcast_ref::<UpdatePendingBackupOnNodeSplit>(),
                            Some(UpdatePendingBackupOnNodeSplit { .. })
                        )
                    })
                    .count(),
                2,
            );
        } else {
            assert!(split_ids.is_empty());
        }
        for node in [p, capped, leaf] {
            assert_eq!(tc.arena.node(node).write_through_pending_id, None);
        }
    }
}

#[test]
fn finalize_counts_a_dual_tier_node_as_a_device_hit() {
    let mut tc = swa_core(/* window = */ 2, /* page_size = */ 1);
    let [a, b] = chain(&mut tc);
    set_swa_device(&mut tc, a);
    set_swa_host(&mut tc, a);
    set_swa_device(&mut tc, b);
    set_swa_host(&mut tc, b);
    let out = finalize(&tc, &swa_component(2), b, /* prior = */ 0);
    assert_eq!(out.swa_host_hit_length, 0);
}

#[test]
fn finalize_at_the_root_leaves_the_host_hit_untouched() {
    let tc = swa_core(/* window = */ 2, /* page_size = */ 1);
    let root = tc.arena.root();
    let out = finalize(&tc, &swa_component(2), root, /* prior = */ 0);
    assert_eq!(out.swa_host_hit_length, 0);
}

#[test]
fn match_prefix_with_an_empty_key_on_a_swa_core_is_a_clean_miss() {
    let mut tc = swa_core(/* window = */ 2, /* page_size = */ 1);
    tc.insert(&insert_params_swa(&vec![1, 2], &[10, 11], 0, 0));
    let result = tc.match_prefix(&MatchPrefixParams {
        key: &Vec::new(),
        namespace: Default::default(),
    });
    assert_eq!(result.device_prefix_len, 0);
    assert_eq!(result.swa_host_hit_length, 0);
    let root = tc.arena.root();
    assert_eq!(result.best_match_node_id, tc.arena.node(root).id);
}

#[test]
fn refresh_window_extends_by_a_full_page_beyond_the_sliding_window() {
    let mut tc = swa_core(/* window = */ 2, /* page_size = */ 4);
    let root = tc.arena.root();
    let a = tc
        .arena
        .alloc_child(
            root,
            /* key = */ vec![1, 2, 3, 4],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    let b = tc
        .arena
        .alloc_child(
            a,
            /* key = */ vec![5, 6, 7, 8],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    let c = tc
        .arena
        .alloc_child(
            b,
            /* key = */ vec![9, 10, 11, 12],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    for node in [c, b, a] {
        set_swa_device(&mut tc, node);
        tc.device_lru_list_mut(SWA).insert_mru(node);
    }
    // The walk window is sliding_window_size + page_size = 6: c and b
    // re-rank deepest first; a stays put.
    swa_component(2).refresh_lru(&mut tc, LRURefreshPhase::MatchEnd, c);
    assert_eq!(swa_lru_order(&tc), vec![c, b, a]);
}

#[test]
fn window_cap_skips_a_page_misaligned_leaf() {
    let mut tc = swa_core(/* window = */ 2, /* page_size = */ 2);
    let root = tc.arena.root();
    let leaf = tc
        .arena
        .alloc_child(
            root,
            /* key = */ vec![1, 2, 3, 4, 5],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    // split_at = 5 - 2 = 3 is not page-aligned: the cap is skipped.
    let mut actions = Vec::new();
    let capped = swa_component(2).maybe_split_leaf_for_swa_lock_(&mut tc, leaf, &mut actions);
    assert!(actions.is_empty());
    assert_eq!(capped, None);
    assert_eq!(tc.arena.node(leaf).key, vec![1, 2, 3, 4, 5]);
    assert_eq!(tc.arena.node(leaf).parent(), root);
}

#[test]
#[should_panic(expected = "fresh SWA leaf cannot be write-through-pending")]
fn window_cap_rejects_a_write_through_ack() {
    let mut tc = swa_core(/* window = */ 2, /* page_size = */ 1);
    tc.set_host_memory_buffer_only();
    let root = tc.arena.root();
    let leaf = tc
        .arena
        .alloc_child(root, vec![1, 2, 3, 4], 0, None)
        .unwrap();
    tc.arena.node_mut(leaf).write_through_pending_id = Some(91);
    swa_component(2).maybe_split_leaf_for_swa_lock_(&mut tc, leaf, &mut Vec::new());
}

#[test]
fn new_leaf_with_the_boundary_above_its_start_skips_the_split() {
    let mut tc = swa_core(/* window = */ 8, /* page_size = */ 1);
    tc.insert(&insert_params_swa(&vec![1, 2, 3], &[10, 11, 12], 0, 0));
    let root = tc.arena.root();
    let a = child_of(&tc, root, &[1]);
    let result = tc.insert(&insert_params_swa(
        &vec![1, 2, 3, 4, 5],
        &[20, 21, 22, 23, 24],
        /* prev_prefix_len = */ 3,
        /* swa_evicted_seqlen = */ 2,
    ));
    assert_eq!(result.prefix_len, 3);
    // The boundary (2) sits above the leaf start (3): the whole leaf is
    // in-window and stays unsplit.
    let leaf = child_of(&tc, a, &[4]);
    assert_eq!(tc.arena.node(leaf).key, vec![4, 5]);
    assert!(result.cache_actions.iter().any(|action| matches!(action.as_any().downcast_ref::<SwaRebuild>(), Some(SwaRebuild { node_id, source_value })
            if *node_id == tc.arena.node(leaf).id && source_value.equal(&Tensor::from_slice(&[23i64, 24])))));
}

#[test]
fn insert_overlap_straddling_with_a_partial_prev_prefix_recovers_the_tail() {
    let mut tc = swa_core(/* window = */ 8, /* page_size = */ 1);
    tc.insert(&insert_params_swa(
        &vec![1, 2, 3, 4],
        &[10, 11, 12, 13],
        0,
        0,
    ));
    let root = tc.arena.root();
    let node = child_of(&tc, root, &[1]);
    let result = tc.insert(&insert_params_swa(
        &vec![1, 2, 3, 4],
        &[20, 21, 22, 23],
        /* prev_prefix_len = */ 1,
        /* swa_evicted_seqlen = */ 2,
    ));
    // prev covers only one atom, so the straddle recovery still runs.
    let parent = child_of(&tc, root, &[1]);
    assert_eq!(tc.arena.node(parent).key, vec![1, 2]);
    assert_eq!(tc.arena.node(node).key, vec![3, 4]);
    assert!(
        tc.arena
            .device_value(parent, FULL)
            .equal(&Tensor::from_slice(&[10i64, 11]))
    );
    assert!(
        tc.arena
            .device_value(node, FULL)
            .equal(&Tensor::from_slice(&[22i64, 23]))
    );
    let [action0, action1, action2] = result.cache_actions.as_slice() else {
        panic!(
            "expected FreeDeviceKVFullOnly, SwaRebuild, FreeDeviceKVFullOnly, got {:?}",
            action_kinds(&result.cache_actions)
        );
    };
    let FreeDeviceKVFullOnly {
        indices: old_tail,
        tree_owned,
    } = expect_action::<FreeDeviceKVFullOnly>(action0.as_ref());
    assert!(*tree_owned);
    let SwaRebuild {
        node_id,
        source_value,
    } = expect_action::<SwaRebuild>(action1.as_ref());
    let FreeDeviceKVFullOnly {
        indices: duplicates,
        tree_owned,
    } = expect_action::<FreeDeviceKVFullOnly>(action2.as_ref());
    assert!(!*tree_owned);
    assert!(old_tail[0].equal(&Tensor::from_slice(&[12i64, 13])));
    assert_eq!(*node_id, tc.arena.node(node).id);
    assert!(source_value.equal(&Tensor::from_slice(&[22i64, 23])));
    // The request already owns the first prev_prefix_len token; only the
    // stretch between prev and the boundary is duplicate.
    assert!(duplicates[0].equal(&Tensor::from_slice(&[21i64])));
}

#[test]
fn insert_overlap_straddling_recovers_across_page_two() {
    let mut tc = swa_core(/* window = */ 8, /* page_size = */ 2);
    tc.insert(&insert_params_swa(
        &vec![1, 2, 3, 4],
        &[10, 11, 12, 13],
        0,
        0,
    ));
    let root = tc.arena.root();
    let node = child_of(&tc, root, &[1, 2]);
    let result = tc.insert(&insert_params_swa(
        &vec![1, 2, 3, 4],
        &[20, 21, 22, 23],
        /* prev_prefix_len = */ 0,
        /* swa_evicted_seqlen = */ 2,
    ));
    let parent = child_of(&tc, root, &[1, 2]);
    assert_eq!(tc.arena.node(parent).key, vec![1, 2]);
    assert_eq!(tc.arena.node(node).key, vec![3, 4]);
    assert!(
        tc.arena
            .device_value(node, FULL)
            .equal(&Tensor::from_slice(&[22i64, 23]))
    );
    assert!(result.cache_actions.iter().any(|action| matches!(action.as_any().downcast_ref::<SwaRebuild>(), Some(SwaRebuild { node_id, source_value })
            if *node_id == tc.arena.node(node).id && source_value.equal(&Tensor::from_slice(&[22i64, 23])))));
}

#[test]
fn reinsert_straddling_recovers_across_page_two() {
    let mut tc = swa_core(/* window = */ 8, /* page_size = */ 2);
    tc.insert(&insert_params_swa(
        &vec![1, 2, 3, 4],
        &[10, 11, 12, 13],
        0,
        0,
    ));
    let root = tc.arena.root();
    let node = child_of(&tc, root, &[1, 2]);
    evict_full(&mut tc, node, /* remaining_size = */ 0);
    let result = tc.insert(&insert_params_swa(
        &vec![1, 2, 3, 4],
        &[20, 21, 22, 23],
        /* prev_prefix_len = */ 0,
        /* swa_evicted_seqlen = */ 2,
    ));
    let parent = child_of(&tc, root, &[1, 2]);
    assert_eq!(tc.arena.node(parent).key, vec![1, 2]);
    assert_eq!(tc.arena.node(node).key, vec![3, 4]);
    assert!(
        tc.arena
            .device_value(parent, FULL)
            .equal(&Tensor::from_slice(&[20i64, 21]))
    );
    assert!(
        tc.arena
            .device_value(node, FULL)
            .equal(&Tensor::from_slice(&[22i64, 23]))
    );
    assert!(result.cache_actions.iter().any(|action| matches!(action.as_any().downcast_ref::<SwaRebuild>(), Some(SwaRebuild { node_id, source_value })
            if *node_id == tc.arena.node(node).id && source_value.equal(&Tensor::from_slice(&[22i64, 23])))));
    assert!(!result.cache_actions.iter().any(|action| matches!(action.as_any().downcast_ref::<SwaRebuild>(), Some(SwaRebuild { node_id, .. }) if *node_id == tc.arena.node(parent).id)));
}

#[test]
#[should_panic(expected = "swa_evicted_seqlen must be page-aligned")]
fn reinsert_rejects_a_page_misaligned_boundary() {
    let mut tc = swa_core(/* window = */ 8, /* page_size = */ 2);
    tc.insert(&insert_params_swa(&vec![1, 2], &[10, 11], 0, 0));
    let root = tc.arena.root();
    let node = child_of(&tc, root, &[1, 2]);
    evict_full(&mut tc, node, /* remaining_size = */ 0);
    tc.insert(&insert_params_swa(
        &vec![1, 2],
        &[20, 21],
        /* prev_prefix_len = */ 0,
        /* swa_evicted_seqlen = */ 1,
    ));
}

#[test]
fn reinsert_rebuilds_a_locked_tombstone() {
    let mut tc = swa_core(/* window = */ 8, /* page_size = */ 1);
    tc.insert(&insert_params_swa(&vec![1, 2], &[10, 11], 0, 0));
    let root = tc.arena.root();
    let node = child_of(&tc, root, &[1]);
    evict_full(&mut tc, node, /* remaining_size = */ 0);
    // Segment locks count evicted nodes, so a locked tombstone is legal and
    // the re-insert rebuilds its SWA from the fresh KV.
    tc.arena
        .node_mut(node)
        .set_lock_ref_(ValueSlotIdx::device(SWA), 1);
    let result = tc.insert(&insert_params_swa(&vec![1, 2], &[20, 21], 0, 0));
    assert!(result.cache_actions.iter().any(|action| matches!(
        action.as_any().downcast_ref::<SwaRebuild>(),
        Some(SwaRebuild { .. })
    )));
}

fn set_full_host(tc: &mut UnifiedTreeCore<Vec<i64>>, node: NodeIdx_) {
    let len = tc.arena.node(node).key.atom_len();
    tc.arena
        .set_host_value(node, FULL, Tensor::from_slice(&vec![0i64; len]));
}

fn host_drive_state() -> (
    HashMap<ComponentType, usize>,
    DeviceFrees,
    HashMap<ComponentType, Vec<Tensor>>,
) {
    (
        HashMap::from([(FULL, 0), (SWA, 0)]),
        HashMap::new(),
        HashMap::new(),
    )
}

#[test]
fn host_drive_tombstones_internal_nodes_and_evicts_host_leaves() {
    let mut tc = swa_core(/* window = */ 4, /* page_size = */ 1);
    let [p, c] = chain(&mut tc);
    set_full_host(&mut tc, p);
    set_swa_host(&mut tc, p);
    set_full_host(&mut tc, c);
    set_swa_host(&mut tc, c);
    // p enters the LRU first so the walk reaches it before c.
    tc.host_lru_list_mut(SWA).insert_mru(p);
    tc.host_lru_list_mut(SWA).insert_mru(c);
    tc.evictable_host_leaves.add(c);
    let (mut tr, mut df, mut hf) = host_drive_state();
    accumulate_step(
        tc.drive_host_eviction(SWA, /* num_tokens = */ 100),
        &mut tr,
        &mut df,
        &mut hf,
    );
    // p: private tombstone (SWA host only); c: atomic H-leaf teardown.
    assert_eq!(tr[&SWA], 2);
    assert_eq!(tr[&FULL], 1);
    assert_eq!(hf[&SWA].len(), 2);
    assert_eq!(hf[&FULL].len(), 1);
    assert!(tc.arena.has_host_value(p, FULL));
    assert!(!tc.arena.has_host_value(p, SWA));
    assert_eq!(tc.arena.len(), 2);
    assert!(tc.evictable_host_leaves.contains(p));
    assert_eq!(tc.host_lru_list(SWA).len(), 0);
    tc.sanity_check(&[], &[]);
}

#[test]
fn host_drive_skips_host_locked_nodes() {
    let mut tc = swa_core(/* window = */ 4, /* page_size = */ 1);
    let root = tc.arena.root();
    let locked = tc
        .arena
        .alloc_child(
            root,
            /* key = */ vec![1],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    let victim = tc
        .arena
        .alloc_child(
            root,
            /* key = */ vec![2],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    for node in [locked, victim] {
        set_full_host(&mut tc, node);
        set_swa_host(&mut tc, node);
        tc.host_lru_list_mut(SWA).insert_mru(node);
    }
    tc.arena
        .node_mut(locked)
        .set_lock_ref_(ValueSlotIdx::host(SWA), 1);
    tc.evictable_host_leaves.add(victim);
    let (mut tr, mut df, mut hf) = host_drive_state();
    accumulate_step(
        tc.drive_host_eviction(SWA, /* num_tokens = */ 100),
        &mut tr,
        &mut df,
        &mut hf,
    );
    // The locked LRU-most node is passed over; the unlocked one is evicted.
    assert!(tc.arena.has_host_value(locked, SWA));
    assert!(tc.host_lru_list(SWA).in_list(Some(locked)));
    assert_eq!(tr[&SWA], 1);
    assert_eq!(tr[&FULL], 1);
    assert_eq!(tc.arena.len(), 2);
    tc.sanity_check(&[], &[]);
}

#[test]
fn host_drive_stops_at_the_token_budget_consuming_lru_first() {
    let mut tc = swa_core(/* window = */ 4, /* page_size = */ 1);
    let root = tc.arena.root();
    let h1 = tc
        .arena
        .alloc_child(
            root,
            /* key = */ vec![1],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    let h2 = tc
        .arena
        .alloc_child(
            root,
            /* key = */ vec![2],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    for node in [h1, h2] {
        set_full_host(&mut tc, node);
        set_swa_host(&mut tc, node);
        tc.host_lru_list_mut(SWA).insert_mru(node);
        tc.evictable_host_leaves.add(node);
    }
    let (mut tr, mut df, mut hf) = host_drive_state();
    accumulate_step(
        tc.drive_host_eviction(SWA, /* num_tokens = */ 1),
        &mut tr,
        &mut df,
        &mut hf,
    );
    // The LRU-most h1 fills the budget; h2 survives untouched.
    assert_eq!(tr[&SWA], 1);
    assert!(tc.evictable_host_leaves.contains(h2));
    assert!(tc.host_lru_list(SWA).in_list(Some(h2)));
    assert_eq!(tc.arena.len(), 2);
    tc.sanity_check(&[], &[]);
}

#[test]
fn host_drive_ends_when_the_next_candidate_left_the_lru() {
    let mut tc = swa_core(/* window = */ 4, /* page_size = */ 1);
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
    let s = tc
        .arena
        .alloc_child(
            root,
            /* key = */ vec![9],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    // p holds only a transient SWA host chunk: c's teardown tombstone-walks
    // p away, so the captured next candidate leaves the list mid-drive.
    set_swa_host(&mut tc, p);
    set_full_host(&mut tc, c);
    set_swa_host(&mut tc, c);
    set_full_host(&mut tc, s);
    set_swa_host(&mut tc, s);
    tc.host_lru_list_mut(SWA).insert_mru(c);
    tc.host_lru_list_mut(SWA).insert_mru(p);
    tc.host_lru_list_mut(SWA).insert_mru(s);
    tc.evictable_host_leaves.add(c);
    tc.evictable_host_leaves.add(s);
    let (mut tr, mut df, mut hf) = host_drive_state();
    accumulate_step(
        tc.drive_host_eviction(SWA, /* num_tokens = */ 100),
        &mut tr,
        &mut df,
        &mut hf,
    );
    // The walk stops at the vanished p; the more-recent s is never reached.
    assert!(tc.arena.has_host_value(s, SWA));
    assert!(tc.host_lru_list(SWA).in_list(Some(s)));
    assert_eq!(tr[&SWA], 2);
    assert_eq!(tr[&FULL], 1);
    assert_eq!(tc.arena.len(), 2);
    tc.sanity_check(&[], &[]);
}

#[test]
#[should_panic(expected = "has no host value")]
fn host_drive_panics_on_an_lru_member_without_a_swa_host_value() {
    let mut tc = swa_core(/* window = */ 4, /* page_size = */ 1);
    let root = tc.arena.root();
    let n = tc
        .arena
        .alloc_child(
            root,
            /* key = */ vec![1],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    set_full_host(&mut tc, n);
    tc.host_lru_list_mut(SWA).insert_mru(n);
    tc.drive_host_eviction(SWA, /* num_tokens = */ 100);
}

#[test]
fn backup_storage_transfers_carry_trailing_page_keys() {
    let mut tc = swa_core(/* window = */ 4, /* page_size = */ 1);
    let [a] = chain::<1>(&mut tc);
    tc.arena
        .set_host_value(a, SWA, Tensor::from_slice(&[21i64]));
    tc.arena.node_mut(a).hash_value = Some(vec!["h0".to_string()]);
    let transfers = swa_component(4)
        .build_hicache_transfers(
            &tc,
            a,
            CacheTransferPhase::BackupStorage,
            /* mamba_pool_idx = */ None,
            /* host_indices = */ None,
            /* token_ids = */ None,
            /* prefetch_tokens = */ 0,
            /* staging_tokens = */ 0,
            /* last_hash = */ None,
        )
        .unwrap()
        .unwrap();
    assert_eq!(transfers.len(), 1);
    assert_eq!(transfers[0].name, PoolName::Swa);
    assert!(
        transfers[0]
            .host_indices
            .as_ref()
            .unwrap()
            .equal(&Tensor::from_slice(&[21i64]))
    );
    assert_eq!(transfers[0].keys, Some(vec!["h0".to_string()]));
    assert_eq!(transfers[0].hit_policy, PoolHitPolicy::TrailingPages);
}

#[test]
fn backup_storage_is_none_without_host_value_or_hashes() {
    let mut tc = swa_core(/* window = */ 4, /* page_size = */ 1);
    let [a] = chain::<1>(&mut tc);
    let build = |tc: &UnifiedTreeCore<Vec<i64>>| {
        swa_component(4).build_hicache_transfers(
            tc,
            a,
            CacheTransferPhase::BackupStorage,
            /* mamba_pool_idx = */ None,
            /* host_indices = */ None,
            /* token_ids = */ None,
            /* prefetch_tokens = */ 0,
            /* staging_tokens = */ 0,
            /* last_hash = */ None,
        )
    };
    assert!(build(&tc).unwrap().is_none());
    tc.arena
        .set_host_value(a, SWA, Tensor::from_slice(&[21i64]));
    tc.arena.node_mut(a).hash_value = None;
    assert!(build(&tc).unwrap().is_none());
}

#[test]
fn build_transfers_are_gated_off_until_the_swa_host_pool_is_wired() {
    let mut tc = swa_core(/* window = */ 4, /* page_size = */ 1);
    tc.set_hicache_enabled();
    let [a] = chain::<1>(&mut tc);
    set_swa_device(&mut tc, a);
    for phase in [CacheTransferPhase::BackupHost, CacheTransferPhase::LoadBack] {
        let transfers = swa_component(4)
            .build_hicache_transfers(
                &tc, a, phase, /* mamba_pool_idx = */ None, /* host_indices = */ None,
                /* token_ids = */ None, /* prefetch_tokens = */ 0,
                /* staging_tokens = */ 0, /* last_hash = */ None,
            )
            .unwrap();
        assert!(transfers.is_none());
    }
    // Wiring the pool opens the gate.
    tc.set_has_swa_host_pool();
    let transfers = swa_component(4)
        .build_hicache_transfers(
            &tc,
            a,
            CacheTransferPhase::BackupHost,
            /* mamba_pool_idx = */ None,
            /* host_indices = */ None,
            /* token_ids = */ None,
            /* prefetch_tokens = */ 0,
            /* staging_tokens = */ 0,
            /* last_hash = */ None,
        )
        .unwrap();
    assert!(transfers.is_some());
}

#[test]
fn backup_host_build_wraps_the_device_value_as_int64() {
    let mut tc = swa_core(/* window = */ 4, /* page_size = */ 1);
    tc.set_has_swa_host_pool();
    let [a] = chain::<1>(&mut tc);
    tc.arena
        .set_device_value(a, SWA, Tensor::from_slice(&[5i32]));
    let transfers = swa_component(4)
        .build_hicache_transfers(
            &tc,
            a,
            CacheTransferPhase::BackupHost,
            /* mamba_pool_idx = */ None,
            /* host_indices = */ None,
            /* token_ids = */ None,
            /* prefetch_tokens = */ 0,
            /* staging_tokens = */ 0,
            /* last_hash = */ None,
        )
        .unwrap()
        .unwrap();
    assert_eq!(transfers.len(), 1);
    let xfer = &transfers[0];
    assert_eq!(xfer.name, PoolName::Swa);
    let device_indices = xfer.device_indices.as_ref().unwrap();
    assert_eq!(device_indices.kind(), Kind::Int64);
    assert!(device_indices.equal(&Tensor::from_slice(&[5i64])));
    assert!(xfer.host_indices.is_none());
    assert_eq!(
        xfer.nodes_to_load.as_deref(),
        Some(&[tc.arena.node(a).id][..])
    );
}

#[test]
fn backup_host_build_returns_none_for_a_tombstone() {
    let mut tc = swa_core(/* window = */ 4, /* page_size = */ 1);
    tc.set_has_swa_host_pool();
    let [a] = chain::<1>(&mut tc);
    let transfers = swa_component(4)
        .build_hicache_transfers(
            &tc,
            a,
            CacheTransferPhase::BackupHost,
            /* mamba_pool_idx = */ None,
            /* host_indices = */ None,
            /* token_ids = */ None,
            /* prefetch_tokens = */ 0,
            /* staging_tokens = */ 0,
            /* last_hash = */ None,
        )
        .unwrap();
    assert!(transfers.is_none());
}

#[test]
fn backup_spec_reads_the_swa_value_recovered_by_an_earlier_action() {
    let mut tc = swa_core(/* window = */ 4, /* page_size = */ 1);
    tc.set_has_swa_host_pool();
    let [a] = chain::<1>(&mut tc);
    tc.arena
        .set_device_value(a, FULL, Tensor::from_slice(&[9i64]));
    let a_id = tc.arena.node(a).id;
    // The tombstone carries no SWA transfer into the backup spec.
    let (_, xfers) = tc.build_backup_spec(a_id).expect("live test node");
    assert!(xfers.is_empty());
    // The cache resolves the recover/rebuild action, then rebuilds the spec:
    // the deferred read now captures the freshly stored SWA value.
    tc.set_component_device_value(a_id, SWA, Tensor::from_slice(&[50i64]))
        .expect("live test node");
    let (_, xfers) = tc.build_backup_spec(a_id).expect("live test node");
    let swa_xfer = &xfers[&SWA][0];
    assert!(
        swa_xfer
            .device_indices
            .as_ref()
            .unwrap()
            .equal(&Tensor::from_slice(&[50i64]))
    );
}

#[test]
fn load_back_build_collects_host_only_nodes_within_the_window() {
    let mut tc = swa_core(/* window = */ 4, /* page_size = */ 1);
    let [a, b, c] = chain::<3>(&mut tc);
    set_swa_device(&mut tc, a);
    tc.arena
        .set_host_value(b, SWA, Tensor::from_slice(&[21i64]));
    tc.arena
        .set_host_value(c, SWA, Tensor::from_slice(&[22i64]));
    let transfers = swa_component(4)
        .build_hicache_transfers(
            &tc,
            c,
            CacheTransferPhase::LoadBack,
            /* mamba_pool_idx = */ None,
            /* host_indices = */ None,
            /* token_ids = */ None,
            /* prefetch_tokens = */ 0,
            /* staging_tokens = */ 0,
            /* last_hash = */ None,
        )
        .unwrap()
        .unwrap();
    assert_eq!(transfers.len(), 1);
    let xfer = &transfers[0];
    assert_eq!(xfer.name, PoolName::Swa);
    // Ancestor-first; a's device value is skipped, not collected.
    assert!(
        xfer.host_indices
            .as_ref()
            .unwrap()
            .equal(&Tensor::from_slice(&[21i64, 22]))
    );
    assert!(xfer.device_indices.is_none());
    assert_eq!(
        xfer.nodes_to_load,
        Some(vec![tc.arena.node(b).id, tc.arena.node(c).id])
    );
}

#[test]
fn load_back_build_stops_at_the_window_boundary() {
    let mut tc = swa_core(/* window = */ 2, /* page_size = */ 1);
    let [a, b, c] = chain::<3>(&mut tc);
    tc.arena
        .set_host_value(a, SWA, Tensor::from_slice(&[20i64]));
    tc.arena
        .set_host_value(b, SWA, Tensor::from_slice(&[21i64]));
    tc.arena
        .set_host_value(c, SWA, Tensor::from_slice(&[22i64]));
    let transfers = swa_component(2)
        .build_hicache_transfers(
            &tc,
            c,
            CacheTransferPhase::LoadBack,
            /* mamba_pool_idx = */ None,
            /* host_indices = */ None,
            /* token_ids = */ None,
            /* prefetch_tokens = */ 0,
            /* staging_tokens = */ 0,
            /* last_hash = */ None,
        )
        .unwrap()
        .unwrap();
    // The two-token window covers c and b; a stays out of the transfer.
    let xfer = &transfers[0];
    assert!(
        xfer.host_indices
            .as_ref()
            .unwrap()
            .equal(&Tensor::from_slice(&[21i64, 22]))
    );
    assert_eq!(
        xfer.nodes_to_load,
        Some(vec![tc.arena.node(b).id, tc.arena.node(c).id])
    );
}

#[test]
fn load_back_build_returns_none_when_the_window_is_on_device() {
    let mut tc = swa_core(/* window = */ 4, /* page_size = */ 1);
    let [a, b] = chain::<2>(&mut tc);
    set_swa_device(&mut tc, a);
    set_swa_device(&mut tc, b);
    let transfers = swa_component(4)
        .build_hicache_transfers(
            &tc,
            b,
            CacheTransferPhase::LoadBack,
            /* mamba_pool_idx = */ None,
            /* host_indices = */ None,
            /* token_ids = */ None,
            /* prefetch_tokens = */ 0,
            /* staging_tokens = */ 0,
            /* last_hash = */ None,
        )
        .unwrap();
    assert!(transfers.is_none());
}

#[test]
fn load_back_build_rejects_a_bare_window_node() {
    let mut tc = swa_core(/* window = */ 4, /* page_size = */ 1);
    let [a] = chain::<1>(&mut tc);
    assert!(matches!(
        swa_component(4).build_hicache_transfers(
            &tc,
            a,
            CacheTransferPhase::LoadBack,
            /* mamba_pool_idx = */ None,
            /* host_indices = */ None,
            /* token_ids = */ None,
            /* prefetch_tokens = */ 0,
            /* staging_tokens = */ 0,
            /* last_hash = */ None,
        ),
        Err(TreeCoreRuntimeError::SwaLoadBackMissingValue { node_id })
            if node_id == tc.arena.node(a).id
    ));
}

#[test]
fn fallible_load_back_boundaries_reject_a_bare_window_node() {
    let mut tc = swa_core(/* window = */ 4, /* page_size = */ 1);
    let [a] = chain::<1>(&mut tc);
    tc.arena
        .set_device_value(a, FULL, Tensor::from_slice(&[10i64]));
    let node_id = tc.arena.node(a).id;

    assert!(matches!(
        tc.build_hicache_transfers(
            SWA,
            node_id,
            CacheTransferPhase::LoadBack,
            /* host_indices = */ None,
            /* token_ids = */ None,
            /* prefetch_tokens = */ 0,
            /* staging_tokens = */ 0,
            /* last_hash = */ None,
        ),
        Err(TreeCoreRuntimeError::SwaLoadBackMissingValue { node_id: missing })
            if missing == node_id
    ));
    assert!(matches!(
        tc.build_load_back_spec(node_id, /* req = */ None),
        Err(TreeCoreRuntimeError::SwaLoadBackMissingValue { node_id: missing })
            if missing == node_id
    ));
}

#[test]
fn load_back_commit_attaches_chunks_and_emits_the_rebuild_action() {
    let mut tc = swa_core(/* window = */ 4, /* page_size = */ 1);
    let [a, b] = chain::<2>(&mut tc);
    tc.arena
        .set_device_value(a, FULL, Tensor::from_slice(&[40i64]));
    tc.arena
        .set_device_value(b, FULL, Tensor::from_slice(&[41i64]));
    tc.arena
        .set_host_value(a, SWA, Tensor::from_slice(&[21i64]));
    tc.arena
        .set_host_value(b, SWA, Tensor::from_slice(&[22i64]));
    let mut cache_actions = Vec::new();
    let transfer = PoolTransfer {
        name: PoolName::Swa,
        host_indices: Some(Tensor::from_slice(&[21i64, 22])),
        device_indices: Some(Tensor::from_slice(&[50i64, 51])),
        nodes_to_load: Some(vec![tc.arena.node(a).id, tc.arena.node(b).id]),
        ..Default::default()
    };
    swa_component(4).commit_hicache_transfer(
        &mut tc,
        b,
        CacheTransferPhase::LoadBack,
        vec![transfer],
        &mut cache_actions,
        /* insert_result = */ None,
        /* pool_storage_result = */ None,
    );
    assert!(
        tc.arena
            .device_value(a, SWA)
            .equal(&Tensor::from_slice(&[50i64]))
    );
    assert!(
        tc.arena
            .device_value(b, SWA)
            .equal(&Tensor::from_slice(&[51i64]))
    );
    // The attach path restamps the SWA device LRU and evictable size.
    assert!(tc.device_lru_list(SWA).in_list(Some(a)));
    assert!(tc.device_lru_list(SWA).in_list(Some(b)));
    assert_eq!(tc.swa_evictable_size(), 2);
    assert_eq!(cache_actions.len(), 1);
    let RebuildFullToSwaMapping {
        full_indices,
        swa_indices,
    } = expect_action::<RebuildFullToSwaMapping>(cache_actions[0].as_ref());
    assert_eq!(full_indices.len(), 2);
    assert!(full_indices[0].equal(&Tensor::from_slice(&[40i64])));
    assert!(full_indices[1].equal(&Tensor::from_slice(&[41i64])));
    assert_eq!(swa_indices.len(), 2);
    assert!(swa_indices[0].equal(&Tensor::from_slice(&[50i64])));
    assert!(swa_indices[1].equal(&Tensor::from_slice(&[51i64])));
}

#[test]
#[should_panic(expected = "SWA LOAD_BACK commit requires device indices")]
fn load_back_commit_panics_without_device_indices() {
    let mut tc = swa_core(/* window = */ 4, /* page_size = */ 1);
    let [a] = chain::<1>(&mut tc);
    let transfer = PoolTransfer {
        name: PoolName::Swa,
        host_indices: Some(Tensor::from_slice(&[21i64])),
        nodes_to_load: Some(vec![tc.arena.node(a).id]),
        ..Default::default()
    };
    swa_component(4).commit_hicache_transfer(
        &mut tc,
        a,
        CacheTransferPhase::LoadBack,
        vec![transfer],
        &mut Vec::new(),
        /* insert_result = */ None,
        /* pool_storage_result = */ None,
    );
}

#[test]
#[should_panic(expected = "left == right")]
fn load_back_commit_asserts_the_loaded_length_matches_the_host_indices() {
    let mut tc = swa_core(/* window = */ 4, /* page_size = */ 1);
    let [a] = chain::<1>(&mut tc);
    tc.arena
        .set_device_value(a, FULL, Tensor::from_slice(&[40i64]));
    tc.arena
        .set_host_value(a, SWA, Tensor::from_slice(&[21i64]));
    // Two host indices but only one loaded token: the commit must fail loudly.
    let transfer = PoolTransfer {
        name: PoolName::Swa,
        host_indices: Some(Tensor::from_slice(&[21i64, 22])),
        device_indices: Some(Tensor::from_slice(&[50i64, 51])),
        nodes_to_load: Some(vec![tc.arena.node(a).id]),
        ..Default::default()
    };
    swa_component(4).commit_hicache_transfer(
        &mut tc,
        a,
        CacheTransferPhase::LoadBack,
        vec![transfer],
        &mut Vec::new(),
        /* insert_result = */ None,
        /* pool_storage_result = */ None,
    );
}

#[test]
fn backup_host_commit_sets_the_host_value() {
    let mut tc = swa_core(/* window = */ 4, /* page_size = */ 1);
    let [a] = chain::<1>(&mut tc);
    set_swa_device(&mut tc, a);
    commit_backup(&mut tc, a, &[30i64], /* nodes_to_load = */ None);
    assert!(
        tc.arena
            .host_value(a, SWA)
            .equal(&Tensor::from_slice(&[30i64]))
    );
}

#[test]
#[should_panic(expected = "is not device-only")]
fn backup_host_commit_rejects_a_target_that_is_already_backed_up() {
    let mut tc = swa_core(/* window = */ 4, /* page_size = */ 1);
    let [a] = chain::<1>(&mut tc);
    set_swa_device(&mut tc, a);
    set_swa_host(&mut tc, a);
    let a_id = tc.arena.node(a).id;
    commit_backup(&mut tc, a, &[30i64], Some(vec![a_id]));
}

#[test]
#[should_panic(expected = "is not device-only")]
fn backup_host_commit_rejects_a_target_without_a_device_value() {
    let mut tc = swa_core(/* window = */ 4, /* page_size = */ 1);
    let [a] = chain::<1>(&mut tc);
    let a_id = tc.arena.node(a).id;
    commit_backup(&mut tc, a, &[30i64], Some(vec![a_id]));
}

#[test]
fn backup_host_commit_without_offsets_attaches_the_whole_span_once() {
    let mut tc = swa_core(/* window = */ 4, /* page_size = */ 1);
    let [a] = chain::<1>(&mut tc);
    // A hand-built transfer carries no offsets to scatter by, so the whole
    // span attaches to this node and a repeat commit is a no-op.
    for host in [30i64, 31] {
        commit_backup(&mut tc, a, &[host], /* nodes_to_load = */ None);
    }
    assert!(
        tc.arena
            .host_value(a, SWA)
            .equal(&Tensor::from_slice(&[30i64]))
    );
}

#[test]
fn backup_host_commit_ignores_transfers_without_host_indices() {
    let mut tc = swa_core(/* window = */ 4, /* page_size = */ 1);
    let [a] = chain::<1>(&mut tc);
    for transfers in [vec![], vec![PoolTransfer::default()]] {
        swa_component(4).commit_hicache_transfer(
            &mut tc,
            a,
            CacheTransferPhase::BackupHost,
            transfers,
            &mut Vec::new(),
            /* insert_result = */ None,
            /* pool_storage_result = */ None,
        );
    }
    assert!(!tc.arena.has_host_value(a, SWA));
}

#[test]
fn backup_storage_commit_is_a_noop() {
    let mut tc = swa_core(/* window = */ 4, /* page_size = */ 1);
    let [a] = chain::<1>(&mut tc);
    let mut cache_actions = Vec::new();
    swa_component(4).commit_hicache_transfer(
        &mut tc,
        a,
        CacheTransferPhase::BackupStorage,
        vec![],
        &mut cache_actions,
        /* insert_result = */ None,
        /* pool_storage_result = */ None,
    );
    assert!(cache_actions.is_empty());
}

#[test]
fn commit_hicache_transfers_routes_to_the_component() {
    // Underloaded prefetch through the core dispatcher releases the buffer.
    let mut tc = swa_core(/* window = */ 4, /* page_size = */ 1);
    let [_a] = chain::<1>(&mut tc);
    let mut cache_actions = Vec::new();
    let root = tc.arena.root();
    tc.commit_hicache_transfers(
        tc.arena.node(root).id,
        CacheTransferPhase::Prefetch,
        HashMap::from([(
            SWA,
            vec![PoolTransfer {
                name: PoolName::Swa,
                host_indices: Some(Tensor::from_slice(&[30i64])),
                ..Default::default()
            }],
        )]),
        &mut cache_actions,
        /* insert_result = */ None,
        /* pool_storage_result = */ None,
    )
    .expect("live test node");
    assert_eq!(cache_actions.len(), 1);
}

#[test]
fn prefetch_build_sizes_the_placeholder_keys_from_the_staging_tokens() {
    let tc = swa_core(/* window = */ 4, /* page_size = */ 1);
    let build = |staging_tokens: usize| {
        swa_component(4)
            .build_hicache_transfers(
                &tc,
                tc.arena.root(),
                CacheTransferPhase::Prefetch,
                /* mamba_pool_idx = */ None,
                /* host_indices = */ None,
                /* token_ids = */ None,
                /* prefetch_tokens = */ 0,
                staging_tokens,
                /* last_hash = */ None,
            )
            .unwrap()
    };
    // Staging is allocated once the hit is known: the build carries only the
    // planned page count, never a host buffer.
    let transfers = build(2).unwrap();
    assert_eq!(transfers.len(), 1);
    assert_eq!(
        transfers[0].keys,
        Some(vec![
            "__placeholder__".to_string(),
            "__placeholder__".to_string()
        ])
    );
    assert_eq!(transfers[0].hit_policy, PoolHitPolicy::TrailingPages);
    assert!(transfers[0].host_indices.is_none());
    assert!(build(0).is_none());
}

#[test]
fn prefetch_commit_drops_the_whole_window_when_underloaded() {
    // loaded_pages (1) < window_require_pages (2): all-or-nothing releases
    // the full buffer and attaches nothing.
    let mut tc = swa_core(/* window = */ 4, /* page_size = */ 1);
    let [a] = chain::<1>(&mut tc);
    let mut cache_actions = Vec::new();
    let mut insert_result = InsertResult {
        total_len: 2,
        inserted_host_node: Some(tc.arena.node(a).id),
        ..InsertResult::default()
    };
    let storage_result = PoolTransferResult {
        kv_hit_pages: 2,
        extra_pool_hit_pages: HashMap::from([(PoolName::Swa, 1)]),
    };
    let root = tc.arena.root();
    swa_component(4).commit_hicache_transfer(
        &mut tc,
        root,
        CacheTransferPhase::Prefetch,
        vec![PoolTransfer {
            name: PoolName::Swa,
            host_indices: Some(Tensor::from_slice(&[30i64, 31])),
            ..Default::default()
        }],
        &mut cache_actions,
        Some(&mut insert_result),
        Some(&storage_result),
    );
    assert!(!tc.arena.node(a).has_host_value(SWA));
    assert_eq!(cache_actions.len(), 1);
    let FreeComponentHostSlot { host_indices, .. } =
        expect_action::<FreeComponentHostSlot>(cache_actions[0].as_ref());
    assert!(host_indices[0].equal(&Tensor::from_slice(&[30i64, 31])));
}

#[test]
fn prefetch_commit_without_a_target_releases_the_whole_buffer() {
    let mut tc = swa_core(/* window = */ 4, /* page_size = */ 1);
    let [a] = chain::<1>(&mut tc);
    let storage_result = PoolTransferResult {
        kv_hit_pages: 2,
        extra_pool_hit_pages: HashMap::from([(PoolName::Swa, 2)]),
    };
    let root = tc.arena.root();
    // No insert result at all: the buffer has no anchor and fully releases.
    let mut cache_actions = Vec::new();
    swa_component(4).commit_hicache_transfer(
        &mut tc,
        root,
        CacheTransferPhase::Prefetch,
        vec![PoolTransfer {
            name: PoolName::Swa,
            host_indices: Some(Tensor::from_slice(&[30i64, 31])),
            ..Default::default()
        }],
        &mut cache_actions,
        /* insert_result = */ None,
        Some(&storage_result),
    );
    assert_eq!(cache_actions.len(), 1);
    let FreeComponentHostSlot { host_indices, .. } =
        expect_action::<FreeComponentHostSlot>(cache_actions[0].as_ref());
    assert!(host_indices[0].equal(&Tensor::from_slice(&[30i64, 31])));

    // An insert result without an inserted host node releases the same way.
    let mut insert_result = InsertResult {
        total_len: 2,
        inserted_host_node: None,
        ..InsertResult::default()
    };
    let mut cache_actions = Vec::new();
    swa_component(4).commit_hicache_transfer(
        &mut tc,
        root,
        CacheTransferPhase::Prefetch,
        vec![PoolTransfer {
            name: PoolName::Swa,
            host_indices: Some(Tensor::from_slice(&[30i64, 31])),
            ..Default::default()
        }],
        &mut cache_actions,
        Some(&mut insert_result),
        Some(&storage_result),
    );
    assert_eq!(cache_actions.len(), 1);
    let FreeComponentHostSlot { host_indices, .. } =
        expect_action::<FreeComponentHostSlot>(cache_actions[0].as_ref());
    assert!(host_indices[0].equal(&Tensor::from_slice(&[30i64, 31])));
    assert!(!tc.arena.node(a).has_host_value(SWA));
}

#[test]
fn prefetch_commit_attaches_a_sub_window_hit_under_a_non_root_anchor() {
    // root -> a -> b -> c, one token each; anchor b, target c.
    let mut tc = swa_core(/* window = */ 4, /* page_size = */ 1);
    let [a, b, c] = chain::<3>(&mut tc);
    let mut cache_actions = Vec::new();
    let mut insert_result = InsertResult {
        total_len: 3,
        inserted_host_node: Some(tc.arena.node(c).id),
        ..InsertResult::default()
    };
    let storage_result = PoolTransferResult {
        kv_hit_pages: 1,
        extra_pool_hit_pages: HashMap::from([(PoolName::Swa, 1)]),
    };
    swa_component(4).commit_hicache_transfer(
        &mut tc,
        b,
        CacheTransferPhase::Prefetch,
        vec![PoolTransfer {
            name: PoolName::Swa,
            host_indices: Some(Tensor::from_slice(&[31i64])),
            ..Default::default()
        }],
        &mut cache_actions,
        Some(&mut insert_result),
        Some(&storage_result),
    );
    assert!(
        tc.arena
            .node(c)
            .host_value(SWA)
            .equal(&Tensor::from_slice(&[31i64]))
    );
    assert!(tc.host_lru_list(SWA).in_list(Some(c)));
    assert!(!tc.arena.node(b).has_host_value(SWA));
    assert!(!tc.arena.node(a).has_host_value(SWA));
    assert!(cache_actions.is_empty());
}

#[test]
fn prefetch_commit_fills_tombstoned_nodes_and_releases_covered_ones() {
    // Chain root -> a -> b (one token each); b holds SWA host already, a is
    // a tombstone: b's slice releases, a's fills.
    let mut tc = swa_core(/* window = */ 4, /* page_size = */ 1);
    let [a, b] = chain::<2>(&mut tc);
    tc.arena
        .set_host_value(b, SWA, Tensor::from_slice(&[40i64]));
    let mut cache_actions = Vec::new();
    let mut insert_result = InsertResult {
        total_len: 2,
        inserted_host_node: Some(tc.arena.node(b).id),
        ..InsertResult::default()
    };
    let storage_result = PoolTransferResult {
        kv_hit_pages: 2,
        extra_pool_hit_pages: HashMap::from([(PoolName::Swa, 2)]),
    };
    let root = tc.arena.root();
    swa_component(4).commit_hicache_transfer(
        &mut tc,
        root,
        CacheTransferPhase::Prefetch,
        vec![PoolTransfer {
            name: PoolName::Swa,
            host_indices: Some(Tensor::from_slice(&[30i64, 31])),
            ..Default::default()
        }],
        &mut cache_actions,
        Some(&mut insert_result),
        Some(&storage_result),
    );
    // b (already hosted) released its slice [31]; a filled with [30].
    assert!(
        tc.arena
            .node(a)
            .host_value(SWA)
            .equal(&Tensor::from_slice(&[30i64]))
    );
    assert!(
        tc.arena
            .node(b)
            .host_value(SWA)
            .equal(&Tensor::from_slice(&[40i64]))
    );
    assert_eq!(cache_actions.len(), 1);
    let FreeComponentHostSlot { host_indices, .. } =
        expect_action::<FreeComponentHostSlot>(cache_actions[0].as_ref());
    assert!(host_indices[0].equal(&Tensor::from_slice(&[31i64])));
}

#[test]
fn prefetch_commit_splits_a_partially_covered_tombstone() {
    // One two-token tombstone node; the buffer covers only its tail token,
    // so the node splits and the tail attaches.
    let mut tc = swa_core(/* window = */ 4, /* page_size = */ 1);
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
    tc.update_evictable_leaf_sets_(a);
    let mut cache_actions = Vec::new();
    let mut insert_result = InsertResult {
        total_len: 2,
        inserted_host_node: Some(tc.arena.node(a).id),
        ..InsertResult::default()
    };
    let storage_result = PoolTransferResult {
        kv_hit_pages: 1,
        extra_pool_hit_pages: HashMap::from([(PoolName::Swa, 1)]),
    };
    swa_component(4).commit_hicache_transfer(
        &mut tc,
        root,
        CacheTransferPhase::Prefetch,
        vec![PoolTransfer {
            name: PoolName::Swa,
            host_indices: Some(Tensor::from_slice(&[31i64])),
            ..Default::default()
        }],
        &mut cache_actions,
        Some(&mut insert_result),
        Some(&storage_result),
    );
    // The node split at token 1; its tail (still node a) got the slice.
    let node = tc.arena.node(a);
    assert_eq!(node.key.atom_len(), 1);
    assert!(node.host_value(SWA).equal(&Tensor::from_slice(&[31i64])));
    assert!(cache_actions.is_empty());
}

#[test]
fn release_swa_host_queues_a_free_action_for_non_empty_indices() {
    let mut cache_actions = Vec::new();
    swa_component(4).release_swa_host_(Tensor::from_slice(&[7i64]), &mut cache_actions);
    assert_eq!(cache_actions.len(), 1);
    let FreeComponentHostSlot {
        component_type,
        host_indices,
    } = expect_action::<FreeComponentHostSlot>(cache_actions[0].as_ref());
    assert_eq!(*component_type, SWA);
    assert_eq!(host_indices.len(), 1);
    assert!(host_indices[0].equal(&Tensor::from_slice(&[7i64])));
    // Empty indices queue nothing.
    let empty: [i64; 0] = [];
    swa_component(4).release_swa_host_(Tensor::from_slice(&empty), &mut cache_actions);
    assert_eq!(cache_actions.len(), 1);
}

#[test]
fn attach_swa_host_value_inserts_tombstones_into_the_host_lru() {
    let mut tc = swa_core(/* window = */ 4, /* page_size = */ 1);
    let [a, b] = chain::<2>(&mut tc);
    set_swa_device(&mut tc, a);
    let swa = swa_component(4);
    // A tombstone lands in the host LRU; a device-backed node does not.
    swa.attach_swa_host_value_(&mut tc, b, Tensor::from_slice(&[9i64]));
    assert!(
        tc.arena
            .host_value(b, SWA)
            .equal(&Tensor::from_slice(&[9i64]))
    );
    assert!(tc.host_lru_list(SWA).in_list(Some(b)));
    swa.attach_swa_host_value_(&mut tc, a, Tensor::from_slice(&[8i64]));
    assert!(tc.arena.has_host_value(a, SWA));
    assert!(!tc.host_lru_list(SWA).in_list(Some(a)));
}

#[test]
fn attach_swa_host_value_skips_reinsertion_when_already_listed() {
    let mut tc = swa_core(/* window = */ 4, /* page_size = */ 1);
    let [a] = chain::<1>(&mut tc);
    tc.host_lru_list_mut(SWA).insert_mru(a);
    swa_component(4).attach_swa_host_value_(&mut tc, a, Tensor::from_slice(&[9i64]));
    assert!(tc.host_lru_list(SWA).in_list(Some(a)));
}

#[test]
fn build_load_back_spec_includes_the_swa_transfers() {
    let mut tc: UnifiedTreeCore<Vec<i64>> = UnifiedTreeCore::new(
        CacheInitParams {
            enable_hicache: true,
            has_swa_host_pool: true,
            ..swa_params_with_window(4)
        },
        vec![FULL, SWA],
    );
    let [n] = chain::<1>(&mut tc);
    set_full_host(&mut tc, n);
    tc.arena
        .set_host_value(n, SWA, Tensor::from_slice(&[30i64]));
    let (kv_xfer, mut comp_xfers) = tc
        .build_load_back_spec(tc.arena.node(n).id, /* req = */ None)
        .expect("live test node");
    assert_eq!(kv_xfer.nodes_to_load, Some(vec![tc.arena.node(n).id]));
    let swa_xfers = comp_xfers.get_mut(&SWA).unwrap();
    assert_eq!(swa_xfers.len(), 1);
    assert!(
        swa_xfers[0]
            .host_indices
            .as_ref()
            .unwrap()
            .equal(&Tensor::from_slice(&[30i64]))
    );
    assert_eq!(swa_xfers[0].nodes_to_load, Some(vec![tc.arena.node(n).id]));
    // The orchestrator fills each transfer's device side from the pool load.
    swa_xfers[0].device_indices = Some(Tensor::from_slice(&[60i64]));
    let actions = tc
        .commit_load_back(
            tc.arena.node(n).id,
            Tensor::from_slice(&[50i64]),
            kv_xfer,
            comp_xfers,
        )
        .expect("live test node");
    assert!(
        tc.arena
            .device_value(n, FULL)
            .equal(&Tensor::from_slice(&[50i64]))
    );
    assert!(
        tc.arena
            .device_value(n, SWA)
            .equal(&Tensor::from_slice(&[60i64]))
    );
    assert_eq!(actions.len(), 1);
    assert!(matches!(
        (actions[0])
            .as_any()
            .downcast_ref::<RebuildFullToSwaMapping>(),
        Some(RebuildFullToSwaMapping { .. })
    ));
}

#[test]
fn auxiliary_load_does_not_reuse_a_full_pending_pin() {
    let mut tc: UnifiedTreeCore<Vec<i64>> = UnifiedTreeCore::new(
        CacheInitParams {
            is_write_back: true,
            enable_hicache: true,
            has_swa_host_pool: true,
            ..swa_params_with_window(4)
        },
        vec![FULL, SWA],
    );
    let [shared, anchor_b] = chain::<2>(&mut tc);
    set_full_host(&mut tc, shared);
    set_full_host(&mut tc, anchor_b);
    set_swa_host(&mut tc, shared);

    let shared_id = tc.arena.node(shared).id;
    let anchor_b_id = tc.arena.node(anchor_b).id;
    tc.commit_load_back(
        shared_id,
        Tensor::from_slice(&[10i64]),
        PoolTransfer {
            name: PoolName::Kv,
            host_indices: Some(Tensor::from_slice(&[1i64])),
            nodes_to_load: Some(vec![shared_id]),
            ..Default::default()
        },
        HashMap::new(),
    )
    .expect("live test node");
    assert_eq!(tc.arena.node(shared).load_back_pending_id, Some(shared_id));

    let swa_xfer = PoolTransfer {
        name: PoolName::Swa,
        host_indices: Some(Tensor::from_slice(&[2i64])),
        device_indices: Some(Tensor::from_slice(&[20i64])),
        nodes_to_load: Some(vec![shared_id]),
        ..Default::default()
    };
    tc.commit_load_back(
        anchor_b_id,
        Tensor::from_slice(&[30i64]),
        PoolTransfer {
            name: PoolName::Kv,
            host_indices: Some(Tensor::from_slice(&[3i64])),
            nodes_to_load: Some(vec![anchor_b_id]),
            ..Default::default()
        },
        HashMap::from([(SWA, vec![swa_xfer])]),
    )
    .expect("live test node");

    assert_eq!(tc.arena.node(shared).load_back_pending_id, Some(shared_id));
    assert_eq!(
        tc.arena.node(anchor_b).load_back_pending_id,
        Some(anchor_b_id)
    );
}

#[test]
fn swa_device_eviction_preserves_a_locked_load_back_destination() {
    let mut tc: UnifiedTreeCore<Vec<i64>> = UnifiedTreeCore::new(
        CacheInitParams {
            is_write_back: true,
            enable_hicache: true,
            has_swa_host_pool: true,
            ..swa_params_with_window(4)
        },
        vec![FULL, SWA],
    );
    let [n] = chain::<1>(&mut tc);
    set_full_host(&mut tc, n);
    set_swa_host(&mut tc, n);
    let (kv_xfer, mut comp_xfers) = tc
        .build_load_back_spec(tc.arena.node(n).id, /* req = */ None)
        .expect("live test node");
    comp_xfers.get_mut(&SWA).unwrap()[0].device_indices = Some(Tensor::from_slice(&[60i64]));
    tc.commit_load_back(
        tc.arena.node(n).id,
        Tensor::from_slice(&[50i64]),
        kv_xfer,
        comp_xfers,
    )
    .expect("live test node");
    let receipt = tc
        .inc_lock_ref(tc.arena.node(n).id, ComponentSet::EMPTY)
        .expect("live test node");
    // The selected SWA destination is protected by its component lock.
    tc.evict_device_start(SWA, 4);
    let (next, _) = tc.evict_device_next_node(SWA, &HashMap::new());
    assert_eq!(next, None);
    tc.evict_device_end(SWA);
    assert!(tc.arena.has_device_value(n, SWA));
    tc.dec_lock_ref(tc.arena.node(n).id, &receipt.to_dec_params(), false)
        .expect("live test node");
    tc.finish_load_back(tc.arena.node(n).id)
        .expect("live test node");
    tc.evict_device_start(SWA, 4);
    let (next, _) = tc.evict_device_next_node(SWA, &HashMap::new());
    assert_eq!(next, Some(tc.arena.node(n).id));
    tc.evict_device_end(SWA);
}

fn check_swa_device_restored_during_full_load_back(pin_ancestor: bool) {
    let mut tc: UnifiedTreeCore<Vec<i64>> = UnifiedTreeCore::new(
        CacheInitParams {
            is_write_back: true,
            enable_hicache: true,
            has_swa_host_pool: true,
            ..swa_params_with_window(1)
        },
        vec![FULL, SWA],
    );
    let [a, b] = chain::<2>(&mut tc);
    let [a_id, b_id] = [a, b].map(|idx| tc.arena.node(idx).id);
    for (idx, swa) in [(a, 20i64), (b, 21)] {
        set_full_host(&mut tc, idx);
        tc.arena
            .set_host_value(idx, SWA, Tensor::from_slice(&[swa]));
        tc.host_lru_list_mut(SWA).insert_mru(idx);
        tc.update_evictable_leaf_sets_(idx);
    }
    let release_params = |receipt: IncLockRefResult| receipt.to_dec_params();
    let host_lock = release_params(tc.inc_host_lock_ref(b_id).unwrap());
    let temporary_lock = release_params(tc.inc_lock_ref(b_id, ComponentSet::EMPTY).unwrap());
    let (full, mut transfers) = tc.build_load_back_spec(b_id, None).unwrap();
    assert_eq!(full.nodes_to_load, Some(vec![a_id, b_id]));
    assert_eq!(transfers[&SWA][0].nodes_to_load, Some(vec![b_id]));
    transfers.get_mut(&SWA).unwrap()[0].device_indices = Some(Tensor::from_slice(&[60i64]));
    tc.dec_lock_ref(b_id, &temporary_lock, false).unwrap();
    tc.commit_load_back(b_id, Tensor::from_slice(&[50i64, 51]), full, transfers)
        .unwrap();
    let pending_lock = release_params(tc.inc_lock_ref(b_id, ComponentSet::EMPTY).unwrap());
    assert!(!tc.arena.has_device_value(a, SWA));

    // A is outside the loaded SWA window. A new request emits the normal
    // locked-Full repair action; resolve only its allocator/mapping boundary.
    let inserted = tc.insert(&insert_params_swa(&vec![1], &[90], 0, 0));
    let [action] = inserted.cache_actions.as_slice() else {
        panic!("expected one RecoverSwaWithLockedFull action");
    };
    let RecoverSwaWithLockedFull {
        node_id,
        kept_full,
        incoming_full,
    } = expect_action::<RecoverSwaWithLockedFull>(action.as_ref());
    assert_eq!(*node_id, a_id);
    assert!(kept_full.equal(&Tensor::from_slice(&[50i64])));
    assert!(incoming_full.equal(&Tensor::from_slice(&[90i64])));
    tc.set_component_device_value(a_id, SWA, Tensor::from_slice(&[70i64]))
        .unwrap();
    assert!(tc.arena.node(a).is_load_back_pending());
    assert_eq!(tc.arena.device_lock_ref(a, SWA), 0);
    assert_eq!(tc.arena.device_lock_ref(b, SWA), 1);
    let ancestor_lock =
        pin_ancestor.then(|| release_params(tc.inc_lock_ref(a_id, ComponentSet::EMPTY).unwrap()));
    let active: Vec<_> = ancestor_lock.iter().map(|_| (a_id as i64, a_id)).collect();
    tc.sanity_check(&active, &[(b_id as i64, b_id)]);

    tc.evict_device_start(SWA, 1);
    let (next, step) = tc.evict_device_next_node(SWA, &HashMap::new());
    tc.evict_device_end(SWA);
    assert_eq!(next, None);
    assert_eq!(
        step.tracker.get(&SWA).copied().unwrap_or(0),
        usize::from(!pin_ancestor)
    );
    assert!(step.host_frees.is_empty());
    if pin_ancestor {
        assert!(step.device_frees.is_empty());
    } else {
        assert_eq!(step.device_frees.len(), 1);
        assert_eq!(step.device_frees[&SWA].len(), 1);
        // free_swa resolves physical rows through the retained Full indices.
        assert!(step.device_frees[&SWA][0].equal(&Tensor::from_slice(&[50i64])));
    }
    assert_eq!(tc.arena.has_device_value(a, SWA), pin_ancestor);
    assert!(
        tc.arena
            .device_value(b, SWA)
            .equal(&Tensor::from_slice(&[60i64]))
    );
    assert!(
        tc.arena
            .device_value(a, FULL)
            .equal(&Tensor::from_slice(&[50i64]))
    );
    assert!(
        tc.arena
            .device_value(b, FULL)
            .equal(&Tensor::from_slice(&[51i64]))
    );
    tc.sanity_check(&active, &[(b_id as i64, b_id)]);

    tc.dec_lock_ref(b_id, &pending_lock, false).unwrap();
    tc.dec_host_lock_ref(b_id, &host_lock).unwrap();
    tc.finish_load_back(b_id).unwrap();
    tc.evict_device_start(SWA, 1);
    let (next, _) = tc.evict_device_next_node(SWA, &HashMap::new());
    tc.evict_device_end(SWA);
    assert_eq!(next, Some(b_id));
    if let Some(params) = ancestor_lock {
        tc.dec_lock_ref(a_id, &params, false).unwrap();
    }
    tc.sanity_check(&[], &[]);
}

#[test]
fn swa_device_eviction_reclaims_state_restored_during_full_load_back() {
    check_swa_device_restored_during_full_load_back(false);
}

#[test]
fn swa_device_eviction_preserves_pins_during_full_load_back() {
    check_swa_device_restored_during_full_load_back(true);
}

fn check_swa_host_eviction_during_full_load_back(lock_ancestor_host: bool) {
    let mut tc: UnifiedTreeCore<Vec<i64>> = UnifiedTreeCore::new(
        CacheInitParams {
            is_write_back: true,
            enable_hicache: true,
            has_swa_host_pool: true,
            ..swa_params_with_window(1)
        },
        vec![FULL, SWA],
    );
    let [a, b] = chain::<2>(&mut tc);
    let a_id = tc.arena.node(a).id;
    let b_id = tc.arena.node(b).id;
    set_full_host(&mut tc, a);
    set_full_host(&mut tc, b);
    tc.arena
        .set_host_value(a, SWA, Tensor::from_slice(&[20i64]));
    tc.arena
        .set_host_value(b, SWA, Tensor::from_slice(&[21i64]));
    tc.host_lru_list_mut(SWA).insert_mru(a);
    tc.host_lru_list_mut(SWA).insert_mru(b);
    tc.update_evictable_leaf_sets_(a);
    tc.update_evictable_leaf_sets_(b);
    let release_params = |receipt: IncLockRefResult| receipt.to_dec_params();
    let ancestor_host_lock = lock_ancestor_host
        .then(|| release_params(tc.inc_host_lock_ref(a_id).expect("live ancestor")));
    let host_lock = release_params(tc.inc_host_lock_ref(b_id).expect("live anchor"));
    let before_lock = release_params(
        tc.inc_lock_ref(b_id, ComponentSet::EMPTY)
            .expect("live anchor"),
    );
    let (kv_xfer, mut comp_xfers) = tc
        .build_load_back_spec(b_id, /* req = */ None)
        .expect("live anchor");
    assert_eq!(kv_xfer.nodes_to_load, Some(vec![a_id, b_id]));
    let swa_xfer = &mut comp_xfers.get_mut(&SWA).unwrap()[0];
    // A contributes Full rows but lies outside B's trailing SWA window.
    assert_eq!(swa_xfer.nodes_to_load, Some(vec![b_id]));
    assert!(
        swa_xfer
            .host_indices
            .as_ref()
            .unwrap()
            .equal(&Tensor::from_slice(&[21i64]))
    );
    swa_xfer.device_indices = Some(Tensor::from_slice(&[60i64]));
    tc.dec_lock_ref(b_id, &before_lock, false)
        .expect("live anchor");
    tc.commit_load_back(b_id, Tensor::from_slice(&[50i64, 51]), kv_xfer, comp_xfers)
        .expect("live anchor");
    let pending_lock = release_params(
        tc.inc_lock_ref(b_id, ComponentSet::EMPTY)
            .expect("live anchor"),
    );
    assert!(tc.arena.node(a).is_load_back_pending());
    assert!(tc.arena.node(b).is_load_back_pending());
    assert_eq!(
        tc.arena.host_lock_ref(a, SWA),
        u32::from(lock_ancestor_host)
    );
    assert_eq!(tc.arena.host_lock_ref(b, SWA), 1);
    tc.sanity_check(&[], &[(b_id as i64, b_id)]);

    let result = tc.drive_host_eviction(SWA, /* num_tokens = */ 1);
    assert_eq!(result.tracker[&SWA], usize::from(!lock_ancestor_host));
    assert!(result.device_frees.is_empty());
    if lock_ancestor_host {
        assert!(result.host_frees.is_empty());
    } else {
        assert_eq!(result.host_frees.len(), 1);
        assert!(result.host_frees[&SWA][0].equal(&Tensor::from_slice(&[20i64])));
    }
    assert_eq!(tc.arena.has_host_value(a, SWA), lock_ancestor_host);
    assert!(tc.arena.has_host_value(b, SWA));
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
    let result = tc.drive_host_eviction(SWA, /* num_tokens = */ 1);
    assert_eq!(result.tracker[&SWA], usize::from(lock_ancestor_host));
    if lock_ancestor_host {
        assert_eq!(result.host_frees[&SWA].len(), 1);
        assert!(result.host_frees[&SWA][0].equal(&Tensor::from_slice(&[20i64])));
    } else {
        assert!(result.host_frees.is_empty());
    }
    assert!(!tc.arena.has_host_value(a, SWA));
    assert!(tc.arena.has_host_value(b, SWA));
    assert!(!tc.arena.node(a).is_load_back_pending());
    assert!(!tc.arena.node(b).is_load_back_pending());
    tc.sanity_check(&[], &[]);
}

#[test]
fn swa_host_eviction_reclaims_outside_window_during_full_load_back() {
    check_swa_host_eviction_during_full_load_back(false);
}

#[test]
fn swa_host_eviction_preserves_locked_ancestor_during_full_load_back() {
    check_swa_host_eviction_during_full_load_back(true);
}

#[test]
fn build_load_back_spec_degrades_to_empty_on_a_foreign_pin() {
    let mut tc: UnifiedTreeCore<Vec<i64>> = UnifiedTreeCore::new(
        CacheInitParams {
            is_write_back: true,
            enable_hicache: true,
            has_swa_host_pool: true,
            ..swa_params_with_window(4)
        },
        vec![FULL, SWA],
    );
    let [a, b] = chain::<2>(&mut tc);
    set_full_host(&mut tc, a);
    set_swa_host(&mut tc, a);
    set_full_host(&mut tc, b);
    set_swa_host(&mut tc, b);
    // Anchor `a` models a Full-only load whose SWA slice remains host-only.
    let (kv_xfer, _comp_xfers) = tc
        .build_load_back_spec(tc.arena.node(a).id, /* req = */ None)
        .expect("live test node");
    tc.commit_load_back(
        tc.arena.node(a).id,
        Tensor::from_slice(&[50i64]),
        kv_xfer,
        HashMap::new(),
    )
    .expect("live test node");
    // Anchor `b` must reject its SWA window because `a` has a foreign pin.
    let (kv_xfer, comp_xfers) = tc
        .build_load_back_spec(tc.arena.node(b).id, /* req = */ None)
        .expect("live test node");
    assert_eq!(kv_xfer.host_indices.unwrap().numel(), 0);
    assert_eq!(kv_xfer.nodes_to_load, Some(vec![]));
    assert!(comp_xfers.is_empty());
    tc.finish_load_back(tc.arena.node(a).id)
        .expect("live test node");
    let (kv_xfer, comp_xfers) = tc
        .build_load_back_spec(tc.arena.node(b).id, /* req = */ None)
        .expect("live test node");
    assert_eq!(kv_xfer.nodes_to_load, Some(vec![tc.arena.node(b).id]));
    assert_eq!(
        comp_xfers.get(&SWA).unwrap()[0].nodes_to_load,
        Some(vec![tc.arena.node(a).id, tc.arena.node(b).id])
    );
}

#[test]
fn host_drive_preserves_swa_coexisting_host_values_when_the_host_lru_is_empty() {
    let mut tc: UnifiedTreeCore<Vec<i64>> = UnifiedTreeCore::new(
        CacheInitParams {
            is_write_back: true,
            enable_hicache: true,
            has_swa_host_pool: true,
            ..swa_params_with_window(4)
        },
        vec![FULL, SWA],
    );
    tc.insert(&insert_params_swa(&vec![1, 2], &[10, 11], 0, 0));
    tc.insert(&insert_params_swa(&vec![1, 2, 3], &[10, 11, 12], 0, 0));
    let root = tc.arena.root();
    let parent_idx = child_of(&tc, root, &[1]);
    let leaf_idx = child_of(&tc, parent_idx, &[3]);
    let (parent, leaf) = (tc.arena.node(parent_idx).id, tc.arena.node(leaf_idx).id);
    for (handle, slots) in [(parent, vec![30i64, 31]), (leaf, vec![32i64])] {
        tc.set_component_device_value(handle, SWA, Tensor::from_slice(&slots))
            .expect("live test node");
    }
    for (handle, host) in [(parent, vec![20i64, 21]), (leaf, vec![22i64])] {
        let swa_xfer = PoolTransfer {
            name: PoolName::Swa,
            host_indices: Some(Tensor::from_slice(&host)),
            ..Default::default()
        };
        tc.commit_backup(
            handle,
            Tensor::from_slice(&host),
            HashMap::from([(SWA, vec![swa_xfer])]),
        )
        .expect("live test node");
        tc.mark_write_through_pending(vec![handle], handle).unwrap();
        tc.finish_write_through(vec![handle], handle).unwrap();
    }
    assert_eq!(tc.host_lru_list(SWA).len(), 0);

    let mut tracker = swa_tracker();
    let (mut df, mut hf) = (HashMap::new(), HashMap::new());
    accumulate_step(
        tc.drive_host_eviction(SWA, /* num_tokens = */ 2),
        &mut tracker,
        &mut df,
        &mut hf,
    );
    assert_eq!(tracker[&SWA], 0);
    assert!(hf.is_empty());
    assert!(df.is_empty());
    assert!(tc.arena.node(parent_idx).has_host_value(SWA));
    assert!(tc.arena.node(parent_idx).has_device_value(SWA));
    assert!(tc.arena.node(parent_idx).has_host_value(FULL));
    assert!(tc.arena.node(leaf_idx).has_host_value(SWA));
    tc.sanity_check(&[], &[]);
}

fn match_params(key: &Vec<i64>) -> MatchPrefixParams<'_, Vec<i64>> {
    MatchPrefixParams {
        key,
        namespace: Default::default(),
    }
}

#[test]
fn swa_evict_on_a_full_locked_leaf_tombstones_only_the_swa_slot() {
    let mut tc = swa_core(/* window = */ 4, /* page_size = */ 1);
    let [a] = chain(&mut tc);
    tc.arena
        .set_device_value(a, FULL, Tensor::from_slice(&[9i64]));
    store_swa_device(&mut tc, a);
    // The held Full lock keeps the leaf out of the D-leaf set.
    tc.arena
        .node_mut(a)
        .set_lock_ref_(ValueSlotIdx::device(FULL), 1);
    tc.update_evictable_leaf_sets_(a);
    assert!(!tc.evictable_device_leaves.contains(a));
    let mut tracker = swa_tracker();
    let mut device_frees = HashMap::new();
    let mut host_frees = HashMap::new();
    tc.evict_device_start(SWA, /* request_cnt = */ 10);
    let (next, step) = tc.evict_device_next_node(SWA, &tracker);
    accumulate_step(step, &mut tracker, &mut device_frees, &mut host_frees);
    assert_eq!(next, None);
    tc.evict_device_end(SWA);
    // The SWA slot tombstoned inline; its frees report the node's Full indices.
    assert!(!tc.arena.has_device_value(a, SWA));
    assert!(device_frees[&SWA][0].equal(&Tensor::from_slice(&[9i64])));
    assert_eq!(tracker[&SWA], 1);
    assert_eq!(tc.swa_evictable_size(), 0);
    assert!(host_frees.is_empty());
    // The higher-tier locked Full is spared and pins the node in the tree.
    assert!(
        tc.arena
            .device_value(a, FULL)
            .equal(&Tensor::from_slice(&[9i64]))
    );
    assert_eq!(tc.arena.device_lock_ref(a, FULL), 1);
    assert_eq!(tc.arena.len(), 2);
    assert!(!tc.device_lru_list(SWA).in_list(Some(a)));
    assert!(!tc.evictable_device_leaves.contains(a));
}

#[test]
fn write_through_offloads_a_boundary_split_leaf() {
    let mut tc: UnifiedTreeCore<Vec<i64>> = UnifiedTreeCore::new(
        CacheInitParams {
            write_through_threshold: 1,
            enable_hicache: true,
            ..swa_params_with_window(8)
        },
        vec![FULL, SWA],
    );
    let result = tc.insert(&insert_params_swa(
        &vec![1, 2, 3, 4],
        &[10, 11, 12, 13],
        /* prev_prefix_len = */ 0,
        /* swa_evicted_seqlen = */ 2,
    ));
    let root = tc.arena.root();
    let parent = child_of(&tc, root, &[1]);
    let leaf = child_of(&tc, parent, &[3]);
    assert_eq!(tc.arena.node(parent).key, vec![1, 2]);
    assert_eq!(tc.arena.node(leaf).key, vec![3, 4]);
    // The threshold crossing backs up both split fragments ancestors-first.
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
    assert_eq!(
        backups,
        vec![vec![tc.arena.node(parent).id, tc.arena.node(leaf).id]]
    );
    tc.commit_backup(
        tc.arena.node(parent).id,
        Tensor::from_slice(&[100i64, 101]),
        HashMap::new(),
    )
    .expect("live test node");
    tc.commit_backup(
        tc.arena.node(leaf).id,
        Tensor::from_slice(&[102i64, 103]),
        HashMap::new(),
    )
    .expect("live test node");
    let mut tracker = swa_tracker();
    let (mut df, mut hf) = (HashMap::new(), HashMap::new());
    tc.evict_device_start(FULL, /* request_cnt = */ 100);
    loop {
        let (next, step) = tc.evict_device_next_node(FULL, &tracker);
        accumulate_step(step, &mut tracker, &mut df, &mut hf);
        let Some(next) = next else { break };
        let (backup, step) = tc
            .evict_device_leaf(next, /* is_write_back = */ false)
            .expect("live test node");
        assert!(backup.is_none());
        accumulate_step(step, &mut tracker, &mut df, &mut hf);
    }
    tc.evict_device_end(FULL);
    // The split leaf demoted like any backuped leaf and awaits host eviction.
    let leaf_node = tc.arena.node(leaf);
    assert!(leaf_node.evicted() && leaf_node.backuped());
    assert!(tc.evictable_host_leaves.contains(leaf));
    tc.sanity_check(&[], &[]);
}

#[test]
fn deep_request_ring_tree_survives_full_backup_evict_and_load_back_rounds() {
    let mut tc: UnifiedTreeCore<Vec<i64>> = UnifiedTreeCore::new(
        CacheInitParams {
            enable_hicache: true,
            // Only Full is backed up; the request rebuilds its SWA ring.
            swa_req_ring: true,
            ..swa_params_with_window(4)
        },
        vec![FULL, SWA],
    );
    // Varied topology: capped long leaf, decode-evicted chain, depth
    // extension, and two branches off the shared prefix.
    let inserts: [(Vec<i64>, Vec<i64>, usize); 5] = [
        (vec![1, 2, 3, 4, 5, 6], vec![10, 11, 12, 13, 14, 15], 0),
        (
            vec![21, 22, 23, 24, 25, 26],
            vec![30, 31, 32, 33, 34, 35],
            1,
        ),
        (
            vec![1, 2, 3, 4, 5, 6, 7, 8],
            vec![10, 11, 12, 13, 14, 15, 16, 17],
            0,
        ),
        (vec![1, 2, 41, 42, 43], vec![10, 11, 50, 51, 52], 0),
        (vec![1, 2, 61, 62, 63], vec![10, 11, 70, 71, 72], 0),
    ];
    for (key, kv, swa_evicted_seqlen) in inserts {
        let result = tc.insert(&insert_params_swa(&key, &kv, 0, swa_evicted_seqlen));
        // Apply the emitted rebuilds the way the cache would.
        for action in &result.cache_actions {
            if let Some(SwaRebuild {
                node_id,
                source_value,
            }) = action.as_any().downcast_ref::<SwaRebuild>()
            {
                tc.set_component_device_value(*node_id, SWA, source_value.copy())
                    .expect("live test node");
            }
        }
        tc.sanity_check(&[], &[]);
    }
    let nodes = tc.collect_all_nodes_();
    assert!(nodes.len() >= 6);
    // Back up every non-root node so device eviction demotes instead of deleting.
    for node in nodes {
        if tc.arena.node(node).is_root() {
            continue;
        }
        let len = tc.arena.node(node).key.atom_len();
        tc.commit_backup(
            tc.arena.node(node).id,
            Tensor::from_slice(&vec![0i64; len]),
            HashMap::new(),
        )
        .expect("live test node");
        let handle = tc.arena.node(node).id;
        tc.mark_write_through_pending(vec![handle], handle).unwrap();
        tc.finish_write_through(vec![handle], handle).unwrap();
    }
    tc.sanity_check(&[], &[]);
    // Stepwise eviction rounds: half the Full budget, then the whole SWA budget.
    for _ in 0..4 {
        let full_budget = (tc.full_evictable_size() / 2).max(1);
        let mut tracker = swa_tracker();
        let (mut df, mut hf) = (HashMap::new(), HashMap::new());
        tc.evict_device_start(FULL, full_budget);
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
        let swa_budget = tc.swa_evictable_size();
        if swa_budget > 0 {
            let mut tracker = swa_tracker();
            let (mut df, mut hf) = (HashMap::new(), HashMap::new());
            tc.evict_device_start(SWA, swa_budget);
            loop {
                let (leaf, step) = tc.evict_device_next_node(SWA, &tracker);
                accumulate_step(step, &mut tracker, &mut df, &mut hf);
                let Some(leaf) = leaf else { break };
                let (_, step) = tc
                    .evict_device_leaf(leaf, /* is_write_back = */ false)
                    .expect("live test node");
                accumulate_step(step, &mut tracker, &mut df, &mut hf);
            }
            tc.evict_device_end(SWA);
        }
        tc.sanity_check(&[], &[]);
    }
    // Load evicted prefixes back from host, mirroring the orchestrator's
    // commit-then-lock sequence.
    for key in [vec![1i64, 2, 3, 4, 5, 6], vec![1i64, 2]] {
        let anchor = tc.match_prefix(&match_params(&key)).best_match_node_id;
        if !tc.is_root(anchor).expect("live test node")
            && tc.is_full_device_evicted(anchor).expect("live test node")
        {
            let (kv_xfer, comp_xfers) = tc
                .build_load_back_spec(anchor, /* req = */ None)
                .expect("live test node");
            let loaded = kv_xfer.host_indices.as_ref().unwrap().numel();
            let actions = tc
                .commit_load_back(
                    anchor,
                    Tensor::from_slice(&vec![0i64; loaded]),
                    kv_xfer,
                    comp_xfers,
                )
                .expect("live test node");
            assert!(actions.is_empty());
            let lock = tc
                .inc_lock_ref(anchor, ComponentSet::EMPTY)
                .expect("live test node");
            let params = lock.to_dec_params();
            tc.dec_lock_ref(anchor, &params, /* skip_swa = */ false)
                .expect("live test node");
            tc.finish_load_back(anchor).expect("live test node");
        }
        tc.sanity_check(&[], &[]);
    }
    let matched = tc.match_prefix(&match_params(&vec![1, 2, 3, 4, 5, 6]));
    assert_eq!(matched.device_prefix_len, 6);
    tc.sanity_check(&[], &[]);
}

#[test]
fn recovered_swa_span_evicts_before_the_window_leaf() {
    let mut tc = swa_core(/* window = */ 8, /* page_size = */ 1);
    let key: Vec<i64> = vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];
    let result = tc.insert(&insert_params_swa(
        &key,
        &[
            100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115,
        ],
        /* prev_prefix_len = */ 0,
        /* swa_evicted_seqlen = */ 8,
    ));
    let root = tc.arena.root();
    let prefix = child_of(&tc, root, &[1]);
    let leaf = child_of(&tc, prefix, &[9]);
    assert_eq!(tc.arena.node(prefix).key, vec![1, 2, 3, 4, 5, 6, 7, 8]);
    let [action] = result.cache_actions.as_slice() else {
        panic!(
            "expected one SwaRebuild action, got {:?}",
            action_kinds(&result.cache_actions)
        );
    };
    let SwaRebuild {
        node_id,
        source_value,
    } = expect_action::<SwaRebuild>(action.as_ref());
    assert_eq!(*node_id, tc.arena.node(leaf).id);
    tc.set_component_device_value(*node_id, SWA, source_value.copy())
        .expect("live test node");
    assert!(!tc.arena.has_device_value(prefix, SWA));

    // The fully-in-window re-insert recovers the prefix at its walk barrier.
    let step = tc.begin_insert(&insert_params_swa(
        &key,
        &[
            200, 201, 202, 203, 204, 205, 206, 207, 208, 209, 210, 211, 212, 213, 214, 215,
        ],
        /* prev_prefix_len = */ 0,
        /* swa_evicted_seqlen = */ 0,
    ));
    assert!(step.result.is_none());
    let [action0, action1] = step.actions.as_slice() else {
        panic!(
            "expected FreeDeviceKVFullOnly then SwaRebuild, got {:?}",
            action_kinds(&step.actions)
        );
    };
    let FreeDeviceKVFullOnly {
        indices: old_full,
        tree_owned,
    } = expect_action::<FreeDeviceKVFullOnly>(action0.as_ref());
    assert!(*tree_owned);
    let SwaRebuild {
        node_id,
        source_value,
    } = expect_action::<SwaRebuild>(action1.as_ref());
    assert!(old_full[0].equal(&Tensor::from_slice(&[
        100i64, 101, 102, 103, 104, 105, 106, 107
    ])));
    assert_eq!(*node_id, tc.arena.node(prefix).id);
    tc.set_component_device_value(*node_id, SWA, source_value.copy())
        .expect("live test node");
    let done = tc.resume_insert();
    assert_eq!(
        done.result.expect("the resumed walk completes").prefix_len,
        16
    );
    // The insert-end window refresh parks the recovered prefix below the leaf.
    assert_eq!(swa_lru_order(&tc), vec![leaf, prefix]);

    let mut tracker = swa_tracker();
    let (mut device_frees, mut host_frees) = (HashMap::new(), HashMap::new());
    tc.evict_device_start(SWA, /* request_cnt = */ 8);
    let (next, step) = tc.evict_device_next_node(SWA, &tracker);
    accumulate_step(step, &mut tracker, &mut device_frees, &mut host_frees);
    assert_eq!(next, None);
    tc.evict_device_end(SWA);
    // The recovered span is retaken first; the window leaf survives whole.
    assert!(!tc.arena.has_device_value(prefix, SWA));
    assert!(device_frees[&SWA][0].equal(&Tensor::from_slice(&[
        200i64, 201, 202, 203, 204, 205, 206, 207
    ])));
    assert_eq!(tracker[&SWA], 8);
    assert!(tc.arena.has_device_value(leaf, SWA));
    assert!(tc.arena.has_device_value(leaf, FULL));
    tc.sanity_check(&[], &[]);
}

#[test]
fn aux_release_refreshes_the_leaf_set_whatever_the_release_order() {
    let mut tc = swa_core(/* window = */ 1, /* page_size = */ 1);
    tc.insert(&insert_params_swa(&vec![1], &[10], 0, 0));
    let leaf = child_of(&tc, tc.arena.root(), &[1]);
    store_swa_device(&mut tc, leaf);
    assert!(tc.evictable_device_leaves.contains(leaf));
    let result = tc
        .inc_lock_ref(tc.arena.node(leaf).id, ComponentSet::EMPTY)
        .expect("live test node");
    assert!(!tc.evictable_device_leaves.contains(leaf));
    let params = result.to_dec_params();
    // Full first: its walk still sees the SWA lock, so the leaf stays out.
    crate::components::FullComponent
        .release_component_lock(&mut tc, leaf, &params, /* lock_host = */ false);
    assert!(!tc.evictable_device_leaves.contains(leaf));
    // The SWA release drops the last lock and must readmit the leaf itself.
    swa_component(1).release_component_lock(&mut tc, leaf, &params, /* lock_host = */ false);
    assert!(tc.evictable_device_leaves.contains(leaf));
}

#[test]
#[should_panic(expected = "lock receipt anchored on node")]
fn dec_lock_ref_rejects_a_receipt_from_another_node() {
    let mut tc = swa_core(/* window = */ 2, /* page_size = */ 1);
    let [a, _b, c] = chain(&mut tc);
    store_swa_device(&mut tc, c);
    let result = tc
        .inc_lock_ref(tc.arena.node(c).id, ComponentSet::EMPTY)
        .expect("live test node");
    let params = result.to_dec_params();
    // Same receipt, wrong anchor: the walk would otherwise release a's
    // segment, which this holder never locked.
    tc.dec_lock_ref(tc.arena.node(a).id, &params, /* skip_swa = */ false)
        .expect("live test node");
}

#[test]
#[should_panic(expected = "lock receipt anchored on node")]
fn dec_host_lock_ref_rejects_a_receipt_from_another_node() {
    let mut tc = swa_core(/* window = */ 2, /* page_size = */ 1);
    let [a, _b, c] = chain(&mut tc);
    set_swa_host(&mut tc, c);
    tc.host_lru_list_mut(SWA).insert_mru(c);
    let result = tc
        .inc_host_lock_ref(tc.arena.node(c).id)
        .expect("live test node");
    let params = result.to_dec_params();
    tc.dec_host_lock_ref(tc.arena.node(a).id, &params)
        .expect("live test node");
}

#[test]
fn receipt_anchor_follows_the_locked_node_through_a_split() {
    let mut tc = swa_core(/* window = */ 1, /* page_size = */ 1);
    tc.insert(&insert_params_swa(&vec![1, 2], &[10, 11], 0, 0));
    let leaf = child_of(&tc, tc.arena.root(), &[1]);
    store_swa_device(&mut tc, leaf);
    let leaf_id = tc.arena.node(leaf).id;
    let result = tc
        .inc_lock_ref(leaf_id, ComponentSet::EMPTY)
        .expect("live test node");
    assert_eq!(result.node_id, Some(leaf_id));
    // Diverge inside the node: the split keeps the id on the deeper half.
    tc.insert(&insert_params_swa(&vec![1, 3], &[12, 13], 0, 0));
    let params = result.to_dec_params();
    tc.dec_lock_ref(leaf_id, &params, /* skip_swa = */ false)
        .expect("live test node");
    assert_eq!(
        tc.arena
            .device_lock_ref(tc.arena.resolve(leaf_id).expect("live test node"), SWA),
        0
    );
}

#[test]
#[should_panic(expected = "swa_sliding_window_size must be positive")]
fn new_panics_on_a_zero_sliding_window_size() {
    SwaComponent::new(&swa_params_with_window(0));
}

// ==== SWA branching-point caching ====

// A [Full, Swa] core with both the host tier and the SWA host pool wired.
fn swa_hicache_core(window: usize, page_size: usize) -> UnifiedTreeCore<Vec<i64>> {
    let mut tc = swa_core(window, page_size);
    tc.set_hicache_enabled();
    tc.set_has_swa_host_pool();
    tc
}

fn set_swa_device_value(tc: &mut UnifiedTreeCore<Vec<i64>>, node: NodeIdx_, value: i64) {
    tc.arena
        .set_device_value(node, SWA, Tensor::from_slice(&[value]));
}

fn backup_transfers(
    tc: &UnifiedTreeCore<Vec<i64>>,
    window: usize,
    node: NodeIdx_,
) -> Option<Vec<PoolTransfer>> {
    swa_component(window)
        .build_hicache_transfers(
            tc,
            node,
            CacheTransferPhase::BackupHost,
            /* mamba_pool_idx = */ None,
            /* host_indices = */ None,
            /* token_ids = */ None,
            /* prefetch_tokens = */ 0,
            /* staging_tokens = */ 0,
            /* last_hash = */ None,
        )
        .unwrap()
}

// The node ids one backup transfer covers, and the device indices it moves.
fn backup_plan(
    tc: &UnifiedTreeCore<Vec<i64>>,
    window: usize,
    node: NodeIdx_,
) -> (Vec<NodeId>, Vec<i64>) {
    let transfers = backup_transfers(tc, window, node).expect("a backup transfer");
    assert_eq!(transfers.len(), 1);
    let xfer = &transfers[0];
    assert_eq!(xfer.name, PoolName::Swa);
    let device_indices = xfer.device_indices.as_ref().expect("device indices");
    assert_eq!(device_indices.kind(), Kind::Int64);
    (
        xfer.nodes_to_load.clone().expect("nodes_to_load"),
        Vec::<i64>::try_from(device_indices).unwrap(),
    )
}

fn commit_backup(
    tc: &mut UnifiedTreeCore<Vec<i64>>,
    node: NodeIdx_,
    host_indices: &[i64],
    nodes_to_load: Option<Vec<NodeId>>,
) {
    swa_component(4).commit_hicache_transfer(
        tc,
        node,
        CacheTransferPhase::BackupHost,
        vec![PoolTransfer {
            name: PoolName::Swa,
            host_indices: Some(Tensor::from_slice(host_indices)),
            nodes_to_load,
            ..Default::default()
        }],
        &mut Vec::new(),
        /* insert_result = */ None,
        /* pool_storage_result = */ None,
    );
}

#[test]
fn backup_host_build_covers_every_device_only_node_in_the_window() {
    let mut tc = swa_hicache_core(/* window = */ 4, /* page_size = */ 1);
    let [a, b, c] = chain::<3>(&mut tc);
    for (node, value) in [(a, 10i64), (b, 11), (c, 12)] {
        set_swa_device_value(&mut tc, node, value);
    }
    let (nodes, device_indices) = backup_plan(&tc, /* window = */ 4, c);
    // Ancestors first, so the publish side links each store event to its parent.
    let expected = [a, b, c].map(|node| tc.arena.node(node).id);
    assert_eq!(nodes, expected.to_vec());
    assert_eq!(device_indices, vec![10, 11, 12]);
}

#[test]
fn backup_host_build_stops_at_a_node_another_ack_owns() {
    let mut tc = swa_hicache_core(/* window = */ 4, /* page_size = */ 1);
    let [a, b, c] = chain::<3>(&mut tc);
    for (node, value) in [(a, 10i64), (b, 11), (c, 12)] {
        set_swa_device_value(&mut tc, node, value);
    }
    let b_id = tc.arena.node(b).id;
    tc.mark_write_through_pending(vec![b_id], /* ack_id = */ b_id)
        .expect("live test node");

    // `b`'s ack already owns `b` and everything above it, so this backup takes
    // only what is left below it: two acks never claim the same node.
    let (nodes, device_indices) = backup_plan(&tc, /* window = */ 4, c);
    assert_eq!(nodes, vec![tc.arena.node(c).id]);
    assert_eq!(device_indices, vec![12]);
}

#[test]
fn backup_host_build_stops_at_the_sliding_window_edge() {
    let mut tc = swa_hicache_core(/* window = */ 2, /* page_size = */ 1);
    let [a, b, c] = chain::<3>(&mut tc);
    for (node, value) in [(a, 10i64), (b, 11), (c, 12)] {
        set_swa_device_value(&mut tc, node, value);
    }
    let (nodes, device_indices) = backup_plan(&tc, /* window = */ 2, c);
    assert_eq!(nodes, vec![tc.arena.node(b).id, tc.arena.node(c).id]);
    assert_eq!(device_indices, vec![11, 12]);
}

#[test]
fn backup_host_build_walks_past_a_node_that_is_already_backed_up() {
    let mut tc = swa_hicache_core(/* window = */ 4, /* page_size = */ 1);
    let [a, b, c] = chain::<3>(&mut tc);
    for (node, value) in [(a, 10i64), (b, 11), (c, 12)] {
        set_swa_device_value(&mut tc, node, value);
    }
    set_swa_host(&mut tc, b);

    // `b` is backed up already: it consumes window budget but is not re-sent,
    // and the walk continues to the unbacked ancestor above it.
    let (nodes, device_indices) = backup_plan(&tc, /* window = */ 4, c);
    assert_eq!(nodes, vec![tc.arena.node(a).id, tc.arena.node(c).id]);
    assert_eq!(device_indices, vec![10, 12]);
}

#[test]
fn backup_host_build_is_none_without_an_swa_host_pool() {
    let mut tc = swa_core(/* window = */ 4, /* page_size = */ 1);
    let [a] = chain::<1>(&mut tc);
    set_swa_device_value(&mut tc, a, 10);
    assert!(backup_transfers(&tc, /* window = */ 4, a).is_none());
}

#[test]
fn backup_host_commit_scatters_the_host_span_across_the_covered_nodes() {
    let mut tc = swa_hicache_core(/* window = */ 4, /* page_size = */ 1);
    // Spans 1 / 2 / 1: the scatter has to advance by each node's own length.
    let mut parent = tc.arena.root();
    let mut nodes = Vec::new();
    for key in [vec![1i64], vec![2, 3], vec![4]] {
        parent = tc
            .arena
            .alloc_child(
                parent, key, /* priority = */ 0, /* extra_key = */ None,
            )
            .unwrap();
        nodes.push(parent);
    }
    let [a, b, c] = [nodes[0], nodes[1], nodes[2]];
    for (node, value) in [(a, vec![10i64]), (b, vec![11, 12]), (c, vec![13])] {
        tc.arena
            .set_device_value(node, SWA, Tensor::from_slice(&value));
    }
    let (ids, device_indices) = backup_plan(&tc, /* window = */ 4, c);
    assert_eq!(device_indices, vec![10, 11, 12, 13]);
    commit_backup(&mut tc, c, &[100i64, 101, 102, 103], Some(ids));

    for (node, host) in [(a, vec![100i64]), (b, vec![101, 102]), (c, vec![103])] {
        assert!(
            tc.arena
                .host_value(node, SWA)
                .equal(&Tensor::from_slice(&host))
        );
    }
}

#[test]
fn needs_incremental_backup_tracks_the_unbacked_window() {
    let mut tc = swa_hicache_core(/* window = */ 4, /* page_size = */ 1);
    let [a, b] = chain::<2>(&mut tc);
    let swa = swa_component(4);
    assert!(!TreeComponent::<Vec<i64>>::needs_incremental_backup(
        &swa, &tc, b
    ));

    // A device-only ancestor is enough, even when the target itself is clean.
    set_swa_device_value(&mut tc, a, 10);
    set_swa_device_value(&mut tc, b, 11);
    set_swa_host(&mut tc, b);
    assert!(TreeComponent::<Vec<i64>>::needs_incremental_backup(
        &swa, &tc, b
    ));

    set_swa_host(&mut tc, a);
    assert!(!TreeComponent::<Vec<i64>>::needs_incremental_backup(
        &swa, &tc, b
    ));
}

#[test]
fn buffer_mode_backup_window_is_the_target_alone_at_both_call_sites() {
    // Cache mode walks the window: a host-only target still reaches the
    // device-only ancestor above it. Buffer mode stages the target alone.
    let mut tc = swa_hicache_core(/* window = */ 4, /* page_size = */ 1);
    let [a, b] = chain::<2>(&mut tc);
    set_swa_device_value(&mut tc, a, 10);
    set_swa_host(&mut tc, b);
    let swa = swa_component(4);
    let a_id = tc.arena.node(a).id;
    let b_id = tc.arena.node(b).id;

    assert!(TreeComponent::<Vec<i64>>::needs_incremental_backup(
        &swa, &tc, b
    ));
    assert_eq!(
        backup_transfers(&tc, 4, b).unwrap()[0].nodes_to_load,
        Some(vec![a_id])
    );

    tc.set_host_memory_buffer_only();
    assert!(!TreeComponent::<Vec<i64>>::needs_incremental_backup(
        &swa, &tc, b
    ));
    assert!(backup_transfers(&tc, 4, b).is_none());

    // A device-resident target is staged by itself, whatever its ancestors hold.
    set_swa_host(&mut tc, a);
    set_swa_device_value(&mut tc, b, 11);
    assert!(TreeComponent::<Vec<i64>>::needs_incremental_backup(
        &swa, &tc, b
    ));
    assert_eq!(
        backup_transfers(&tc, 4, b).unwrap()[0].nodes_to_load,
        Some(vec![b_id])
    );
}

#[test]
fn write_back_reinsert_defers_swa_backup_while_write_through_publishes() {
    let mut tc: UnifiedTreeCore<Vec<i64>> = UnifiedTreeCore::new(
        CacheInitParams {
            is_write_back: true,
            enable_hicache: true,
            has_swa_host_pool: true,
            ..swa_params_with_window(4)
        },
        vec![FULL, SWA],
    );
    let key = vec![1, 2];
    tc.insert(&insert_params_swa(&key, &[10, 11], 0, 0));
    let leaf_idx = child_of(&tc, tc.arena.root(), &[1]);
    let leaf = tc.arena.node(leaf_idx).id;
    // The cache applied the SwaRebuild; Full is on host, SWA is still device-only.
    store_swa_device(&mut tc, leaf_idx);
    tc.commit_backup(leaf, Tensor::from_slice(&[100i64, 101]), HashMap::new())
        .expect("live test node");

    let result = tc.insert(&insert_params_swa(&key, &[20, 21], 0, 0));
    assert!(
        !result
            .cache_actions
            .iter()
            .any(|action| action.as_any().is::<BackupKV>())
    );

    tc.is_write_back = false;
    let result = tc.insert(&insert_params_swa(&key, &[20, 21], 0, 0));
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

    let (full_device_indices, comp_xfers) = tc.build_backup_spec(leaf).expect("live test node");
    assert_eq!(full_device_indices.numel(), 0);
    assert_eq!(comp_xfers[&SWA][0].nodes_to_load, Some(vec![leaf]));
}

// Finalize an otherwise-empty match carrying the given Full-KV reach.
fn finalize_branching(
    tc: &UnifiedTreeCore<Vec<i64>>,
    device_len: usize,
    host_hit_length: usize,
    full_kv_hit_length: usize,
) -> Option<usize> {
    swa_component(4)
        .finalize_match_result_in_tree_core(
            tc,
            MatchResult {
                device_prefix_len: device_len,
                host_hit_length,
                full_kv_hit_length,
                ..tc.empty_match_result()
            },
            /* last_device_node_idx = */ tc.arena.root(),
            /* best_match_node_idx = */ tc.arena.root(),
            &MatchPrefixParams {
                key: &Vec::new(),
                namespace: Default::default(),
            },
            &[],
            0,
        )
        .swa_branching_seqlen
}

#[test]
fn match_reports_the_page_aligned_swa_branching_seqlen() {
    let tc = swa_hicache_core(/* window = */ 4, /* page_size = */ 4);
    // Full KV reaches 11 tokens, the SWA boundary only 2; 11 aligns down to 8.
    assert_eq!(
        finalize_branching(&tc, /* device = */ 2, /* host_hit = */ 0, 11),
        Some(8)
    );
    // Host-loaded Full KV counts toward the boundary the branch must beat.
    assert_eq!(
        finalize_branching(&tc, /* device = */ 2, /* host_hit = */ 6, 11),
        None
    );
}

#[test]
fn swa_branching_seqlen_is_none_when_no_aligned_page_lies_beyond_the_window() {
    let tc = swa_hicache_core(/* window = */ 4, /* page_size = */ 4);
    // Full KV reaches 3 tokens, which aligns down to 0: nothing to branch at.
    assert_eq!(
        finalize_branching(&tc, /* device = */ 0, /* host_hit = */ 0, 3),
        None
    );
    // The aligned position must lie strictly beyond the boundary.
    assert_eq!(
        finalize_branching(&tc, /* device = */ 8, /* host_hit = */ 0, 11),
        None
    );
}

#[test]
fn insert_reports_whether_it_reached_the_branch_boundary() {
    for (branching_seqlen, expected) in [(Some(3), true), (Some(4), false), (None, false)] {
        let mut tc = swa_hicache_core(/* window = */ 4, /* page_size = */ 1);
        let result = tc.insert(&InsertParams {
            rotation_base: None,
            swa_branching_seqlen: branching_seqlen,
            ..insert_params_swa(&vec![1, 2, 3], &[10, 11, 12], 0, 0)
        });
        assert_eq!(
            result.swa_branch_inserted, expected,
            "swa_branching_seqlen={branching_seqlen:?}"
        );
    }
}

// joint_lru keeps device SWA ticks by arena slot: a node that loses only its SWA
// keeps no tick, and a node allocated into a freed slot starts without one.
#[test]
fn joint_lru_swa_ticks_leave_with_the_device_swa_and_the_freed_slot() {
    let mut tc: UnifiedTreeCore<Vec<i64>> = UnifiedTreeCore::new(
        CacheInitParams {
            joint_lru: true,
            ..swa_params_with_window(4)
        },
        vec![FULL, SWA],
    );
    for (key, value) in [
        (vec![1, 2], vec![10, 11]),
        (vec![1, 2, 3, 4], vec![10, 11, 12, 13]),
        (vec![1, 2, 5, 6], vec![10, 11, 14, 15]),
    ] {
        tc.insert(&insert_params_swa(
            &key, &value, /* prev_prefix_len = */ 0, /* swa_evicted_seqlen = */ 0,
        ));
    }
    let parent = child_of(&tc, tc.arena.root(), &[1]);
    let leaf = child_of(&tc, parent, &[3]);
    let sibling = child_of(&tc, parent, &[5]);
    for node in [parent, leaf, sibling] {
        store_swa_device(&mut tc, node);
    }
    let tick = |tc: &UnifiedTreeCore<Vec<i64>>, node| tc.joint_lru.as_ref().unwrap().swa_tick(node);
    assert!(tick(&tc, parent).is_some());
    assert!(tick(&tc, leaf).is_some());

    // An SWA-only eviction keeps the node and its Full.
    let (mut df, mut hf) = (HashMap::new(), HashMap::new());
    tc.evict_component_and_detach_lru_(
        parent,
        SWA,
        &mut df,
        &mut hf,
        &mut Vec::new(),
        EvictLayer::Device,
        /* tracker = */ None,
    );
    assert!(tc.arena.has_device_value(parent, FULL));
    assert!(!tc.arena.has_device_value(parent, SWA));
    assert_eq!(tick(&tc, parent), None);

    // Deleting the leaf frees its slot for the next node.
    tc.evict_device_leaf(tc.arena.node(leaf).id, /* is_write_back = */ false)
        .unwrap();
    let reused = tc
        .arena
        .alloc_child(
            parent,
            /* key = */ vec![7],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    assert_eq!(reused, leaf);
    assert_eq!(tick(&tc, reused), None);
}

// A match that splits a node does not access the suffix: under joint_lru the
// suffix keeps its Full access counter, while other policies stamp it.
#[test]
fn joint_lru_prefix_match_keeps_the_split_suffix_full_access() {
    for joint_lru in [true, false] {
        let mut tc: UnifiedTreeCore<Vec<i64>> = UnifiedTreeCore::new(
            CacheInitParams {
                joint_lru,
                ..swa_params_with_window(4)
            },
            vec![FULL, SWA],
        );
        tc.insert(&insert_params_swa(
            &vec![1, 2, 3, 4],
            &[10, 11, 12, 13],
            /* prev_prefix_len = */ 0,
            /* swa_evicted_seqlen = */ 0,
        ));
        let node = child_of(&tc, tc.arena.root(), &[1]);
        let before = tc.arena.node(node).last_access_counter;
        tc.match_prefix(&match_params(&vec![1, 2]));
        // The split keeps the original slot for the suffix.
        assert_eq!(tc.arena.node(node).key, vec![3, 4]);
        let after = tc.arena.node(node).last_access_counter;
        if joint_lru {
            assert_eq!(after, before);
        } else {
            assert!(after > before);
        }
    }
}

// An insert that splits a node does not access the suffix: under joint_lru the
// suffix keeps its Full access counter, while other policies stamp it.
#[test]
fn joint_lru_prefix_insert_keeps_the_split_suffix_full_access() {
    for joint_lru in [true, false] {
        for host in [false, true] {
            let mut tc: UnifiedTreeCore<Vec<i64>> = UnifiedTreeCore::new(
                CacheInitParams {
                    joint_lru,
                    ..swa_params_with_window(4)
                },
                vec![FULL, SWA],
            );
            tc.insert(&insert_params_swa(
                &vec![1, 2, 3, 4],
                &[10, 11, 12, 13],
                /* prev_prefix_len = */ 0,
                /* swa_evicted_seqlen = */ 0,
            ));
            let node = child_of(&tc, tc.arena.root(), &[1]);
            let before = tc.arena.node(node).last_access_counter;
            if host {
                let root_id = tc.arena.node(tc.arena.root()).id;
                tc.insert_host(
                    root_id,
                    /* extra_key = */ None,
                    vec![1, 2, 9],
                    Tensor::from_slice(&[100i64, 101, 102]),
                    (0..3).map(|i| format!("h{i}")).collect(),
                )
                .unwrap();
            } else {
                tc.insert(&insert_params_swa(
                    &vec![1, 2, 9],
                    &[20, 21, 22],
                    /* prev_prefix_len = */ 0,
                    /* swa_evicted_seqlen = */ 0,
                ));
            }
            // The split keeps the original slot for the suffix.
            assert_eq!(tc.arena.node(node).key, vec![3, 4]);
            let after = tc.arena.node(node).last_access_counter;
            if joint_lru {
                assert_eq!(after, before, "host={host}");
            } else {
                assert!(after > before, "host={host}");
            }
        }
    }
}

// A joint walk that finishes a pending SWA backup on a Full leaf strips only its
// SWA value, whether or not the backup completed.
#[test]
fn joint_lru_pending_swa_backup_on_a_full_leaf_strips_only_swa() {
    for acked in [false, true] {
        let mut tc: UnifiedTreeCore<Vec<i64>> = UnifiedTreeCore::new(
            CacheInitParams {
                eviction_policy: "joint_lru".to_owned(),
                joint_lru: true,
                swa_sliding_window_size: Some(2),
                page_size: 1,
                enable_hicache: true,
                has_swa_host_pool: true,
                is_write_back: true,
                ..Default::default()
            },
            vec![FULL, SWA],
        );
        let key = vec![1];
        let node_id = tc
            .insert(&insert_params_swa(
                &key,
                &[10],
                /* prev_prefix_len = */ 0,
                /* swa_evicted_seqlen = */ 0,
            ))
            .last_device_node_id
            .unwrap();
        let idx = tc.arena.resolve(node_id).unwrap();
        store_swa_device(&mut tc, idx);
        tc.match_prefix(&match_params(&key));
        assert!(tc.evictable_device_leaves.contains(idx));
        assert!(
            tc.joint_lru.as_ref().unwrap().swa_tick(idx).unwrap()
                < tc.arena.node(idx).last_access_counter
        );

        tc.start_joint_eviction();
        assert!(tc.component_state(SWA).evict_device_strip_only);
        assert_eq!(tc.next_joint_eviction_victim(), Some((SWA, node_id)));
        request_internal_swa_backup(&mut tc, node_id, /* needed = */ 1);
        if acked {
            commit_internal_swa_backup(&mut tc, node_id);
        }
        let step = tc.finish_swa_state_eviction(node_id);
        assert_eq!(step.tracker, HashMap::from([(SWA, 1)]), "acked={acked}");
        assert_eq!(step.device_frees.len(), 1, "acked={acked}");
        assert!(step.device_frees[&SWA][0].equal(&Tensor::from_slice(&[10i64])));
        assert!(step.host_frees.is_empty());
        assert!(
            tc.arena
                .node(idx)
                .device_value(FULL)
                .equal(&Tensor::from_slice(&[10i64]))
        );
        assert!(!tc.arena.has_device_value(idx, SWA));
        assert!(!tc.device_lru_list(SWA).in_list(Some(idx)));
        assert_eq!(tc.joint_lru.as_ref().unwrap().swa_tick(idx), None);
        assert_eq!(tc.arena.node(idx).has_host_value(FULL), acked);
        assert_eq!(tc.arena.node(idx).has_host_value(SWA), acked);
        assert_eq!(tc.component_state(SWA).evict_device_pending_node, None);
        assert_eq!(tc.component_state(SWA).evict_device_pending_num_tokens, 0);
        // The Full leaf stays for the walk's Full side.
        assert_eq!(tc.next_joint_eviction_victim(), Some((FULL, node_id)));
        assert_eq!(tc.next_joint_eviction_victim(), None);
        tc.end_joint_eviction();
        assert!(!tc.component_state(SWA).evict_device_strip_only);
        assert!(!tc.component_state(SWA).is_evict_device_ongoing);
        tc.sanity_check(&[], &[]);
    }
}

// A joint walk evicts the SWA victim it picked,
// even a branch tail the SWA walk alone would pass over.
#[test]
fn joint_lru_evicts_the_picked_branch_tail() {
    let mut tc: UnifiedTreeCore<Vec<i64>> = UnifiedTreeCore::new(
        CacheInitParams {
            eviction_policy: "joint_lru".to_owned(),
            joint_lru: true,
            swa_sliding_window_size: Some(2),
            page_size: 1,
            ..Default::default()
        },
        vec![FULL, SWA],
    );
    let (mut idle, mut busy) = (vec![], vec![]);
    let idle_tail = swa_extend(&mut tc, &mut idle, &[1, 2]);
    let busy_head = swa_extend(&mut tc, &mut busy, &[5, 6]);
    let busy_tail = swa_extend(&mut tc, &mut busy, &[7, 8]);
    for node in [idle_tail, busy_head, busy_tail] {
        store_swa_device(&mut tc, node);
    }
    tc.match_prefix(&match_params(&idle));
    tc.match_prefix(&match_params(&busy));
    let idle_tail_id = tc.arena.node(idle_tail).id;

    tc.start_joint_eviction();
    assert_eq!(tc.next_joint_eviction_victim(), Some((SWA, idle_tail_id)));
    let (leaf, _) = tc.evict_device_next_node(SWA, &swa_tracker());
    assert_eq!(leaf, None);
    assert!(!tc.arena.has_device_value(idle_tail, SWA));
    assert!(tc.arena.has_device_value(busy_head, SWA));
    tc.end_joint_eviction();
    tc.sanity_check(&[], &[]);
}

fn swa_write_back_core(window: usize, page_size: usize) -> UnifiedTreeCore<Vec<i64>> {
    UnifiedTreeCore::new(
        CacheInitParams {
            page_size,
            enable_hicache: true,
            is_write_back: true,
            has_swa_host_pool: true,
            ..swa_params_with_window(window)
        },
        vec![FULL, SWA],
    )
}

// A one-token leaf whose Full KV is on host and whose SWA row is device-only.
fn host_backed_leaf_with_device_only_row(
    tc: &mut UnifiedTreeCore<Vec<i64>>,
    token: i64,
) -> (NodeIdx_, NodeId) {
    tc.insert(&insert_params_swa(&vec![token], &[10 * token], 0, 0));
    let leaf = child_of(tc, tc.arena.root(), &[token]);
    store_swa_device(tc, leaf);
    let id = tc.arena.node(leaf).id;
    tc.commit_backup(id, Tensor::from_slice(&[1000 + 10 * token]), HashMap::new())
        .unwrap();
    tc.mark_write_through_pending(vec![id], id).unwrap();
    tc.finish_write_through(vec![id], id).unwrap();
    assert!(tc.needs_incremental_component_backup(id).unwrap());
    (leaf, id)
}

// Commit the leaf's copy from a spec built before its host allocation.
fn commit_leaf_copy(
    tc: &mut UnifiedTreeCore<Vec<i64>>,
    id: NodeId,
    spec: (Tensor, HashMap<ComponentType, Vec<PoolTransfer>>),
    queued: bool,
) -> Vec<NodeId> {
    let (full, mut transfers) = spec;
    for transfer in transfers.values_mut().flatten() {
        transfer.host_indices = Some(transfer.device_indices.as_ref().unwrap() + 1000);
    }
    tc.commit_backup(id, full + 2000, transfers).unwrap();
    let published = tc.mark_write_through_pending(vec![id], id).unwrap();
    if queued {
        tc.mark_write_back_queued(id, published.clone()).unwrap();
    }
    published
}

#[test]
fn incremental_backup_keeps_its_leafs_host_kv_under_reclaim() {
    // The SWA row copy asks host eviction for room before it is queued.
    let mut tc = swa_write_back_core(/* window = */ 1, /* page_size = */ 1);
    let (leaf, id) = host_backed_leaf_with_device_only_row(&mut tc, 1);
    tc.evict_device_start(FULL, 1);
    let (backup, _) = tc
        .evict_device_leaf(id, /* is_write_back = */ true)
        .unwrap();
    assert!(backup.is_some());
    let spec = tc.build_backup_spec(id).unwrap();
    assert_eq!(spec.0.numel(), 0);
    let reclaimed = tc.drive_host_eviction(FULL, 1);
    let published = commit_leaf_copy(&mut tc, id, spec, /* queued = */ false);
    tc.finish_write_through(published, id).unwrap();
    tc.demote(id).unwrap();
    tc.evict_device_end(FULL);
    assert_eq!(reclaimed.tracker[&FULL], 0);
    assert!(reclaimed.host_frees.is_empty());
    assert!(tc.arena.node(leaf).backuped());

    // The next request for the token finds its KV and SWA row on host.
    let matched = tc.match_prefix(&match_params(&vec![1]));
    assert_eq!(matched.host_hit_length, 1);
    assert_eq!(matched.swa_host_hit_length, 1);
    tc.sanity_check(&[], &[]);
}

#[test]
fn batched_incremental_backup_spares_only_its_own_leaf() {
    let mut tc = swa_write_back_core(/* window = */ 1, /* page_size = */ 1);
    let leaves = [1i64, 2].map(|token| host_backed_leaf_with_device_only_row(&mut tc, token));
    tc.evict_device_start(FULL, 2);
    let mut queued = Vec::new();
    for (i, &(_, id)) in leaves.iter().enumerate() {
        let (backup, _) = tc
            .evict_device_leaf(id, /* is_write_back = */ true)
            .unwrap();
        assert!(backup.is_some());
        let spec = tc.build_backup_spec(id).unwrap();
        let reclaimed = tc.drive_host_eviction(FULL, 1);
        if i == 0 {
            // The first copy's room comes from the other leaf's host KV, not its own.
            assert_eq!(reclaimed.tracker[&FULL], 1);
            assert_eq!(
                leaves.map(|(leaf, _)| tc.arena.node(leaf).backuped()),
                [true, false]
            );
        }
        queued.push((id, commit_leaf_copy(&mut tc, id, spec, /* queued = */ true)));
    }
    for (id, published) in queued {
        tc.finish_write_through(published, id).unwrap();
    }
    for (_, id) in leaves {
        tc.demote(id).unwrap();
    }
    tc.evict_device_end(FULL);
    for token in [1, 2] {
        let matched = tc.match_prefix(&match_params(&vec![token]));
        assert_eq!(
            (matched.host_hit_length, matched.swa_host_hit_length),
            (1, 1)
        );
    }
    tc.sanity_check(&[], &[]);
}

#[test]
fn a_walk_that_ends_before_the_demote_stops_sparing_the_leaf() {
    let mut tc = swa_write_back_core(/* window = */ 1, /* page_size = */ 1);
    let (leaf, id) = host_backed_leaf_with_device_only_row(&mut tc, 1);
    tc.evict_device_start(FULL, 1);
    let (backup, _) = tc
        .evict_device_leaf(id, /* is_write_back = */ true)
        .unwrap();
    assert!(backup.is_some());
    tc.evict_device_end(FULL);

    let reclaimed = tc.drive_host_eviction(FULL, 1);
    assert_eq!(reclaimed.tracker[&FULL], 1);
    assert!(!tc.arena.node(leaf).backuped());
    tc.sanity_check(&[], &[]);
}

#[test]
fn reset_during_ongoing_backup_does_not_spare_reused_slot() {
    let mut tc = swa_write_back_core(/* window = */ 1, /* page_size = */ 1);
    let (old_slot, old) = host_backed_leaf_with_device_only_row(&mut tc, 1);
    tc.evict_device_start(FULL, 1);
    let (backup, _) = tc
        .evict_device_leaf(old, /* is_write_back = */ true)
        .unwrap();
    assert!(backup.is_some());
    tc.reset();

    // A new leaf in the same arena slot stays reclaimable.
    let (new_slot, new) = host_backed_leaf_with_device_only_row(&mut tc, 2);
    assert_eq!(new_slot, old_slot);
    assert_ne!(new, old);
    let reclaimed = tc.drive_host_eviction(FULL, 1);
    assert_eq!(reclaimed.tracker[&FULL], 1);
    assert!(!tc.node_backuped(new).unwrap());
}
