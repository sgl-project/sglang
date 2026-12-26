use super::*;
use crate::cache_action::UpdatePendingBackupOnNodeSplit;
use crate::components::{ComponentSet, FULL};
use crate::node::NodeAccessError;
use crate::test_utils::accumulate_step;
use crate::unified_tree_core::{CacheInitParams, KvCacheEvent, StorageMedium};

fn core() -> UnifiedTreeCore<Vec<i64>> {
    UnifiedTreeCore::new(CacheInitParams::default(), vec![FULL])
}

fn dec_params(lock: IncLockRefResult) -> DecLockRefParams {
    lock.to_dec_params()
}

// Raw seeding for states set_value rejects: mid-split (key trimmed before the value
// splits) and present-but-empty semantics pins.
fn set_value_no_check<K: ChildKeyType>(
    tc: &mut UnifiedTreeCore<K>,
    node: NodeIdx_,
    slot: ValueSlotIdx,
    value: Tensor,
) {
    tc.arena.node_mut(node).state_mut_(slot).value = Some(value);
}

#[test]
fn eviction_priority_is_lower_for_leaf_than_internal() {
    let full = FullComponent;
    assert_eq!(
        <FullComponent as TreeComponent<Vec<i64>>>::eviction_priority(&full, true),
        0
    );
    assert_eq!(
        <FullComponent as TreeComponent<Vec<i64>>>::eviction_priority(&full, false),
        2
    );
}

// Three value-bearing root children in the D-leaf set; ticks anti-correlated
// with allocation order so priority order differs from NodeIdx_ order.
fn evict_walk_setup(tc: &mut UnifiedTreeCore<Vec<i64>>) -> (NodeIdx_, NodeIdx_, NodeIdx_) {
    let root = tc.arena.root();
    let ticks = [30i64, 10, 20];
    let mut nodes = [NodeIdx_(0); 3];
    for (i, node) in nodes.iter_mut().enumerate() {
        let id = tc
            .arena
            .alloc_child(
                root,
                /* key = */ vec![i as i64],
                /* priority = */ 0,
                /* extra_key = */ None,
            )
            .unwrap();
        tc.arena
            .set_device_value(id, FULL, Tensor::from_slice(&[i as i64]));
        tc.arena.node_mut(id).last_access_counter = ticks[i];
        tc.add_evictable_device_leaf_(id);
        *node = id;
    }
    (nodes[0], nodes[1], nodes[2])
}

fn match_params(key: &Vec<i64>) -> MatchPrefixParams<'_, Vec<i64>> {
    MatchPrefixParams {
        key,
        namespace: Default::default(),
    }
}

fn insert(tc: &mut UnifiedTreeCore<Vec<i64>>, key: &Vec<i64>, value: &[i64]) {
    insert_with_priority(tc, key, value, 0);
}

fn insert_with_priority(
    tc: &mut UnifiedTreeCore<Vec<i64>>,
    key: &Vec<i64>,
    value: &[i64],
    priority: i64,
) {
    tc.insert(&crate::unified_tree_core::InsertParams {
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
        priority,
        session_id: None,
        track_adopted_ranges: false,
    });
}

fn tracker() -> HashMap<ComponentType, usize> {
    HashMap::from([(FULL, 0)])
}

fn frees<T>() -> HashMap<ComponentType, Vec<T>> {
    HashMap::new()
}

#[test]
fn evict_walk_pops_leaves_lowest_priority_first() {
    let mut tc = core();
    let (a, b, c) = evict_walk_setup(&mut tc);
    let (mut tr, mut df, mut hf) = (tracker(), frees(), frees());
    tc.evict_device_start(FULL, /* request_cnt = */ 100);
    let (node, step) = tc.evict_device_next_node(FULL, &tr);
    accumulate_step(step, &mut tr, &mut df, &mut hf);
    assert_eq!(node, Some(tc.arena.node(b).id));
    // The driver evicts each returned leaf before asking for the next.
    tc.evictable_device_leaves.discard(b);
    let (node, step) = tc.evict_device_next_node(FULL, &tr);
    accumulate_step(step, &mut tr, &mut df, &mut hf);
    assert_eq!(node, Some(tc.arena.node(c).id));
    tc.evictable_device_leaves.discard(c);
    let (node, step) = tc.evict_device_next_node(FULL, &tr);
    accumulate_step(step, &mut tr, &mut df, &mut hf);
    assert_eq!(node, Some(tc.arena.node(a).id));
    tc.evictable_device_leaves.discard(a);
    let (node, step) = tc.evict_device_next_node(FULL, &tr);
    accumulate_step(step, &mut tr, &mut df, &mut hf);
    assert_eq!(node, None);
    tc.evict_device_end(FULL);
}

#[test]
fn evict_walk_stops_at_the_token_budget() {
    let mut tc = core();
    let (_a, b, _c) = evict_walk_setup(&mut tc);
    let (mut tr, mut df, mut hf) = (tracker(), frees(), frees());
    tc.evict_device_start(FULL, /* request_cnt = */ 5);
    let (node, step) = tc.evict_device_next_node(FULL, &tr);
    accumulate_step(step, &mut tr, &mut df, &mut hf);
    assert_eq!(node, Some(tc.arena.node(b).id));
    // The driver's tracker reaching the budget ends the walk.
    *tr.get_mut(&FULL).unwrap() = 5;
    let (node, step) = tc.evict_device_next_node(FULL, &tr);
    accumulate_step(step, &mut tr, &mut df, &mut hf);
    assert_eq!(node, None);
    // The budget-None return still resets the cursor.
    assert_eq!(tc.component_state(FULL).evict_device_cursor, None);
    tc.evict_device_end(FULL);
}

#[test]
fn evict_walk_stops_when_the_tracker_overshoots_the_budget() {
    let mut tc = core();
    let (_a, b, _c) = evict_walk_setup(&mut tc);
    let (mut tr, mut df, mut hf) = (tracker(), frees(), frees());
    tc.evict_device_start(FULL, /* request_cnt = */ 5);
    let (node, step) = tc.evict_device_next_node(FULL, &tr);
    accumulate_step(step, &mut tr, &mut df, &mut hf);
    assert_eq!(node, Some(tc.arena.node(b).id));
    // Multi-token evictions jump past the budget; the gate must still fire.
    *tr.get_mut(&FULL).unwrap() = 7;
    let (node, step) = tc.evict_device_next_node(FULL, &tr);
    accumulate_step(step, &mut tr, &mut df, &mut hf);
    assert_eq!(node, None);
    assert_eq!(tc.component_state(FULL).evict_device_cursor, None);
    tc.evict_device_end(FULL);
}

#[test]
fn evict_walk_reports_done_when_the_baseline_already_meets_the_budget() {
    let mut tc = core();
    let (_a, _b, _c) = evict_walk_setup(&mut tc);
    tc.evict_device_start(FULL, /* request_cnt = */ 5);
    // Prior steps' evictions reach the gate through the baseline.
    let baseline = HashMap::from([(FULL, 5)]);
    let (node, _step) = tc.evict_device_next_node(FULL, &baseline);
    assert_eq!(node, None);
    tc.evict_device_end(FULL);
}

#[test]
fn evict_walk_step_tracker_stays_empty_when_nothing_was_evicted() {
    let mut tc = core();
    let (_a, b, _c) = evict_walk_setup(&mut tc);
    tc.evict_device_start(FULL, /* request_cnt = */ 100);
    let (node, step) = tc.evict_device_next_node(FULL, &tracker());
    assert_eq!(node, Some(tc.arena.node(b).id));
    // The FULL walk frees nothing itself: no zero-delta entries leak out.
    assert!(step.tracker.is_empty());
    tc.evict_device_end(FULL);
}

#[test]
fn evict_walk_skips_nodes_that_left_the_leaf_set() {
    let mut tc = core();
    let (_a, b, c) = evict_walk_setup(&mut tc);
    let (mut tr, mut df, mut hf) = (tracker(), frees(), frees());
    tc.evict_device_start(FULL, /* request_cnt = */ 100);
    // The lowest-priority b stops being a D-leaf after the heap was built
    // (e.g. locked): the walk skips it for the next candidate.
    tc.evictable_device_leaves.discard(b);
    let (node, step) = tc.evict_device_next_node(FULL, &tr);
    accumulate_step(step, &mut tr, &mut df, &mut hf);
    assert_eq!(node, Some(tc.arena.node(c).id));
    tc.evict_device_end(FULL);
}

#[test]
fn evict_walk_readmits_the_freed_leafs_parent() {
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
    // Two live sibling leaves whose ticks straddle the parent's tick, so
    // the readmitted parent must compete on its own priority.
    let s1 = tc
        .arena
        .alloc_child(
            root,
            /* key = */ vec![3],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    let s2 = tc
        .arena
        .alloc_child(
            root,
            /* key = */ vec![4],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    for (id, tick) in [(c, 5i64), (s1, 10), (p, 20), (s2, 30)] {
        tc.arena
            .set_device_value(id, FULL, Tensor::from_slice(&[tick]));
        tc.arena.node_mut(id).last_access_counter = tick;
    }
    tc.add_evictable_device_leaf_(c);
    tc.add_evictable_device_leaf_(s1);
    tc.add_evictable_device_leaf_(s2);
    let (mut tr, mut df, mut hf) = (tracker(), frees(), frees());
    tc.evict_device_start(FULL, /* request_cnt = */ 100);
    let (node, step) = tc.evict_device_next_node(FULL, &tr);
    accumulate_step(step, &mut tr, &mut df, &mut hf);
    assert_eq!(node, Some(tc.arena.node(c).id));
    // The driver deletes the write-through leaf outright and its parent
    // becomes the new D-leaf; the walk must still find it via the parent
    // captured before the free, ordered between the surviving siblings.
    tc.evictable_device_leaves.discard(c);
    let _ = tc.arena.take_device_value(c, FULL);
    tc.arena.free_leaf(c).unwrap();
    tc.add_evictable_device_leaf_(p);
    let (node, step) = tc.evict_device_next_node(FULL, &tr);
    accumulate_step(step, &mut tr, &mut df, &mut hf);
    assert_eq!(node, Some(tc.arena.node(s1).id));
    tc.evictable_device_leaves.discard(s1);
    let (node, step) = tc.evict_device_next_node(FULL, &tr);
    accumulate_step(step, &mut tr, &mut df, &mut hf);
    assert_eq!(node, Some(tc.arena.node(p).id));
    tc.evictable_device_leaves.discard(p);
    let (node, step) = tc.evict_device_next_node(FULL, &tr);
    accumulate_step(step, &mut tr, &mut df, &mut hf);
    assert_eq!(node, Some(tc.arena.node(s2).id));
    tc.evict_device_end(FULL);
}

// Queue a write-back victim's D->H copy: its host value is committed under
// its own ack while it keeps its device slots until the walk demotes it.
fn queue_write_back(tc: &mut UnifiedTreeCore<Vec<i64>>, node: NodeIdx_, host_slot: i64) {
    let handle = tc.arena.node(node).id;
    let len = tc.arena.node(node).device_value_len(FULL) as i64;
    let host: Vec<i64> = (host_slot..host_slot + len).collect();
    tc.commit_backup(handle, Tensor::from_slice(&host), HashMap::new())
        .expect("live test node");
    tc.mark_write_through_pending(vec![handle], handle)
        .expect("live test node");
    tc.mark_write_back_queued(handle, vec![handle])
        .expect("live test node");
}

// The round's one wait lands every queued copy; then its victims demote.
fn land_and_demote(tc: &mut UnifiedTreeCore<Vec<i64>>, victims: &[NodeIdx_]) {
    for &node in victims {
        let handle = tc.arena.node(node).id;
        let ack = tc
            .arena
            .node(node)
            .write_through_pending_id
            .unwrap_or(handle);
        tc.finish_write_through(vec![handle], ack)
            .expect("live test node");
    }
    for &node in victims {
        tc.demote(tc.arena.node(node).id).expect("a backed victim");
    }
}

// Under write_back: a parent [1] with device leaves [1,2] and [1,3], and an
// unrelated leaf [9]. The leaves are the least recently used, then the
// parent, then [9].
fn queued_walk_setup(
    tc: &mut UnifiedTreeCore<Vec<i64>>,
) -> (NodeIdx_, NodeIdx_, NodeIdx_, NodeIdx_) {
    let keys = [vec![1], vec![1, 2], vec![1, 3], vec![9]];
    for key in &keys {
        let value: Vec<i64> = key.iter().map(|t| t + 10).collect();
        insert(tc, key, &value);
    }
    let nodes: Vec<NodeIdx_> = keys
        .iter()
        .map(|key| {
            let handle = tc.match_prefix(&match_params(key)).best_match_node_id;
            tc.arena.resolve(handle).expect("live test node")
        })
        .collect();
    // Matching refreshes the whole path, so stamp the ticks after it.
    for (&node, tick) in nodes.iter().zip([3i64, 1, 2, 10]) {
        tc.arena.node_mut(node).last_access_counter = tick;
        tc.refresh_full_eviction_priority_(node);
    }
    (nodes[0], nodes[1], nodes[2], nodes[3])
}

#[test]
fn evict_walk_takes_a_parent_once_its_device_children_are_queued() {
    let mut tc = write_back_core();
    let (parent, a, b, other) = queued_walk_setup(&mut tc);
    tc.evict_device_start(FULL, /* request_cnt = */ 100);
    let mut yielded = Vec::new();
    while let (Some(handle), _) = tc.evict_device_next_node(FULL, &tracker()) {
        let node = tc.arena.resolve(handle).expect("live test node");
        yielded.push(node);
        // The driver queues each copy and demotes the victims after one wait.
        queue_write_back(&mut tc, node, 100 * yielded.len() as i64);
    }
    land_and_demote(&mut tc, &yielded);
    tc.evict_device_end(FULL);
    // Demoting each victim before the walk advances exposes the parent right
    // after its last leaf, ahead of the younger [9].
    assert_eq!(yielded, vec![a, b, parent, other]);
}

#[test]
fn a_parent_of_queued_victims_is_a_d_leaf_for_the_walk_only() {
    let mut tc = write_back_core();
    let (parent, a, b, _other) = queued_walk_setup(&mut tc);
    let parent_handle = tc.arena.node(parent).id;
    queue_write_back(&mut tc, a, 100);
    // [1,3] is still on device: [1] waits for it.
    assert!(!tc.is_device_walk_candidate_(parent));
    // A component backup of [1,2] that also covers [1,3] marks it with
    // [1,2]'s ack; that copy does not demote [1,3].
    let a_handle = tc.arena.node(a).id;
    tc.mark_write_through_pending(vec![tc.arena.node(b).id], a_handle)
        .expect("live test node");
    assert!(!tc.is_device_walk_candidate_(parent));
    tc.finish_write_through(vec![tc.arena.node(b).id], a_handle)
        .expect("live test node");
    queue_write_back(&mut tc, b, 200);
    assert!(tc.is_device_walk_candidate_(parent));
    // A queued victim stays in the D-leaf set but is never taken again.
    assert!(tc.evictable_device_leaves.contains(a));
    assert!(!tc.is_device_walk_candidate_(a));
    // The walk may evict the parent; the D-leaf set keeps tree shape only.
    assert!(!tc.evictable_device_leaves.contains(parent));
    let (backup, _) = tc
        .evict_device_leaf(parent_handle, /* is_write_back = */ true)
        .expect("live test node");
    assert_eq!(
        backup.expect("an unbacked parent").node_ids,
        vec![parent_handle]
    );
}

#[test]
fn a_parent_a_queued_copy_covers_joins_the_round() {
    let mut tc = write_back_core();
    let (parent, a, b, _other) = queued_walk_setup(&mut tc);
    let parent_handle = tc.arena.node(parent).id;
    let a_handle = tc.arena.node(a).id;
    // [1,2]'s copy also covers its parent, as an SWA window backup does.
    queue_write_back(&mut tc, a, 100);
    tc.mark_write_through_pending(vec![parent_handle], a_handle)
        .expect("live test node");
    queue_write_back(&mut tc, b, 200);
    assert!(tc.is_device_walk_candidate_(parent));
    let (backup, _) = tc
        .evict_device_leaf(parent_handle, /* is_write_back = */ true)
        .expect("live test node");
    assert_eq!(
        backup.expect("an unbacked parent").node_ids,
        vec![parent_handle]
    );
    // Its own copy joins the round; the earlier ack keeps the mark, and the
    // round's one wait lands both.
    queue_write_back(&mut tc, parent, 300);
    assert_eq!(
        tc.arena.node(parent).write_through_pending_id,
        Some(a_handle)
    );
    land_and_demote(&mut tc, &[a, b, parent]);
    assert!(tc.arena.node(parent).evicted());
    tc.evict_device_start(FULL, 1);
    tc.evict_device_end(FULL);
    tc.sanity_check(&[], &[]);
}

#[test]
#[should_panic(expected = "in flight")]
fn demoting_a_backed_parent_under_a_queued_copy_panics() {
    let mut tc = write_back_core();
    let (parent, a, b, _other) = queued_walk_setup(&mut tc);
    let parent_handle = tc.arena.node(parent).id;
    tc.commit_backup(parent_handle, Tensor::from_slice(&[50i64]), HashMap::new())
        .expect("live test node");
    tc.mark_write_through_pending(vec![parent_handle], parent_handle)
        .expect("live test node");
    tc.finish_write_through(vec![parent_handle], parent_handle)
        .expect("live test node");
    queue_write_back(&mut tc, a, 100);
    tc.mark_write_through_pending(vec![parent_handle], tc.arena.node(a).id)
        .expect("live test node");
    queue_write_back(&mut tc, b, 200);
    // The copy of [1,2] still reads [1]'s slots: its demote must wait.
    let _ = tc.evict_device_leaf(parent_handle, /* is_write_back = */ true);
}

#[test]
fn a_queued_copy_leaves_the_full_copies_it_covers_reclaimable() {
    // [1] keeps a settled host copy. A queued copy of [1,2] also covers [1]
    // (an SWA window) but writes none of its Full slots, so [1]'s copy is
    // reclaimable as it is once that copy lands.
    let mut tc = write_back_core();
    tc.enable_kv_cache_events = true;
    let (parent, a, _b, _other) = queued_walk_setup(&mut tc);
    let parent_handle = tc.arena.node(parent).id;
    tc.commit_backup(parent_handle, Tensor::from_slice(&[50i64]), HashMap::new())
        .expect("live test node");
    tc.mark_write_through_pending(vec![parent_handle], parent_handle)
        .expect("live test node");
    tc.finish_write_through(vec![parent_handle], parent_handle)
        .expect("live test node");
    tc.evict_device_start(FULL, 1);
    queue_write_back(&mut tc, a, 100);
    tc.mark_write_through_pending(vec![parent_handle], tc.arena.node(a).id)
        .expect("live test node");

    tc.take_events();
    let step = tc.drive_host_eviction(FULL, /* num_tokens = */ 1);
    assert_eq!(step.host_frees[&FULL][0].int64_value(&[0]), 50);
    assert!(!tc.arena.node(parent).has_host_value(FULL));
    assert!(matches!(
        tc.take_events().as_slice(),
        [KvCacheEvent::BlockRemoved {
            medium: StorageMedium::Cpu,
            ..
        }]
    ));
    let a_handle = tc.arena.node(a).id;
    tc.finish_write_through(vec![parent_handle, a_handle], a_handle)
        .expect("live test nodes");
    // The SWA ack must not restore the reclaimed parent's Full residency.
    let events = tc.take_events();
    assert_eq!(events.len(), 1);
    match &events[0] {
        KvCacheEvent::BlockStored {
            token_ids, medium, ..
        } => {
            assert_eq!(token_ids, &vec![2]);
            assert_eq!(*medium, StorageMedium::Cpu);
        }
        other => panic!("expected the leaf's CPU store, got {other:?}"),
    }
    assert!(tc.arena.node(parent).write_through_pending_id.is_none());
    tc.demote(a_handle).expect("a backed victim");
    tc.evict_device_end(FULL);
}

#[test]
fn a_backed_victim_queued_for_its_demote_is_no_duplicate_to_reclaim() {
    // [1,2] keeps a settled host copy; queued behind the round's copies for
    // its demote, it counts as demoted: neither a walk candidate nor a host
    // copy to reclaim. Its demote clears the mark.
    let mut tc = write_back_core();
    let (_parent, a, _b, _other) = queued_walk_setup(&mut tc);
    let a_handle = tc.arena.node(a).id;
    tc.commit_backup(a_handle, Tensor::from_slice(&[60i64]), HashMap::new())
        .expect("live test node");
    tc.mark_write_through_pending(vec![a_handle], a_handle)
        .expect("live test node");
    tc.finish_write_through(vec![a_handle], a_handle)
        .expect("live test node");
    assert_eq!(tc.mark_write_back_queued(a_handle, Vec::new()).unwrap(), 1);
    assert!(!tc.is_device_walk_candidate_(a));
    let step = tc.drive_host_eviction(FULL, /* num_tokens = */ 1);
    assert!(step.host_frees.is_empty());
    tc.demote(a_handle).expect("a backed victim");
    assert!(!tc.arena.node(a).write_back_queued);
    tc.evict_device_start(FULL, 1);
    tc.evict_device_end(FULL);
}

#[test]
#[should_panic(expected = "queued write-back victims not demoted")]
fn a_walk_cannot_end_with_a_queued_victim() {
    let mut tc = write_back_core();
    let (_parent, a, _b, _other) = queued_walk_setup(&mut tc);
    tc.evict_device_start(FULL, 100);
    queue_write_back(&mut tc, a, 100);
    tc.evict_device_end(FULL);
}

#[test]
fn a_queued_copy_registers_as_its_ack_would_and_reads_as_demoted() {
    // [1] keeps a settled host copy and a device child that is not queued.
    // Queueing [1,2]'s copy registers [1,2] behind [1], where its ack would;
    // a reclaim pass that stops at [1] leaves that entry, one that runs past it
    // sweeps it as a demoted victim's stale entry, and the wait's ack leaves
    // the registry alone.
    let mut tc = write_back_core();
    let (parent, a, _b, _other) = queued_walk_setup(&mut tc);
    let parent_handle = tc.arena.node(parent).id;
    tc.commit_backup(parent_handle, Tensor::from_slice(&[50i64]), HashMap::new())
        .expect("live test node");
    tc.mark_write_through_pending(vec![parent_handle], parent_handle)
        .expect("live test node");
    tc.finish_write_through(vec![parent_handle], parent_handle)
        .expect("live test node");
    queue_write_back(&mut tc, a, 100);
    let registry =
        |tc: &UnifiedTreeCore<Vec<i64>>| tc.full_coexisting_host_nodes.iter().collect::<Vec<_>>();
    assert_eq!(registry(&tc), vec![parent, a]);

    let _ = tc.drive_host_eviction(FULL, /* num_tokens = */ 1);
    assert_eq!(registry(&tc), vec![a]);
    let _ = tc.drive_host_eviction(FULL, /* num_tokens = */ 100);
    assert!(registry(&tc).is_empty());
    land_and_demote(&mut tc, &[a]);
    assert!(registry(&tc).is_empty());
}

#[test]
fn host_reclaim_spares_a_parent_of_queued_victims() {
    // [1] and [5] keep settled host copies; [1] goes first in the reclaim
    // order. [5] keeps a device child, while [1]'s only device child is
    // queued, so the walk demotes [1] for free next: reclaim [5]'s copy.
    let mut tc = write_back_core();
    let mut handles = Vec::new();
    for (key, value) in [(vec![1], vec![10]), (vec![5], vec![50])] {
        insert(&mut tc, &key, &value);
        let handle = tc.match_prefix(&match_params(&key)).best_match_node_id;
        tc.commit_backup(
            handle,
            Tensor::from_slice(&[value[0] + 1000]),
            HashMap::new(),
        )
        .expect("live test node");
        tc.mark_write_through_pending(vec![handle], handle)
            .expect("live test node");
        tc.finish_write_through(vec![handle], handle)
            .expect("live test node");
        handles.push(handle);
    }
    insert(&mut tc, &vec![1, 2], &[10, 11]);
    insert(&mut tc, &vec![5, 6], &[50, 51]);
    let leaf = tc
        .match_prefix(&match_params(&vec![1, 2]))
        .best_match_node_id;
    let leaf = tc.arena.resolve(leaf).expect("live test node");
    queue_write_back(&mut tc, leaf, 2000);

    let step = tc.drive_host_eviction(FULL, /* num_tokens = */ 1);
    assert_eq!(step.host_frees[&FULL][0].int64_value(&[0]), 1050);
    let first = tc.arena.resolve(handles[0]).expect("live test node");
    assert!(tc.arena.node(first).has_host_value(FULL));
}

#[test]
fn evict_end_clears_the_walk_and_allows_a_restart() {
    let mut tc = core();
    let (_a, b, _c) = evict_walk_setup(&mut tc);
    let (mut tr, mut df, mut hf) = (tracker(), frees(), frees());
    tc.evict_device_start(FULL, /* request_cnt = */ 100);
    tc.evict_device_end(FULL);
    // A fresh walk rebuilds the heap from the leaf set.
    tc.evict_device_start(FULL, /* request_cnt = */ 100);
    let (node, step) = tc.evict_device_next_node(FULL, &tr);
    accumulate_step(step, &mut tr, &mut df, &mut hf);
    assert_eq!(node, Some(tc.arena.node(b).id));
    tc.evict_device_end(FULL);
}

#[test]
#[should_panic(expected = "Full device eviction already in progress")]
fn evict_start_panics_when_already_ongoing() {
    let mut tc = core();
    tc.evict_device_start(FULL, /* request_cnt = */ 1);
    tc.evict_device_start(FULL, /* request_cnt = */ 1);
}

#[test]
#[should_panic(expected = "Full device eviction not started")]
fn evict_next_panics_before_start() {
    let mut tc = core();
    let tr = tracker();
    tc.evict_device_next_node(FULL, &tr);
}

// Three host-backed root children in the H-leaf set; ticks anti-correlated
// with allocation order so priority order differs from NodeIdx_ order.
fn host_walk_setup(tc: &mut UnifiedTreeCore<Vec<i64>>) -> (NodeIdx_, NodeIdx_, NodeIdx_) {
    let root = tc.arena.root();
    let ticks = [30i64, 10, 20];
    let mut nodes = [NodeIdx_(0); 3];
    for (i, node) in nodes.iter_mut().enumerate() {
        let id = tc
            .arena
            .alloc_child(
                root,
                /* key = */ vec![i as i64],
                /* priority = */ 0,
                /* extra_key = */ None,
            )
            .unwrap();
        tc.arena
            .set_host_value(id, FULL, Tensor::from_slice(&[i as i64]));
        tc.arena.node_mut(id).last_access_counter = ticks[i];
        tc.add_evictable_host_leaf_(id);
        *node = id;
    }
    (nodes[0], nodes[1], nodes[2])
}

#[test]
fn host_drive_evicts_leaves_lowest_priority_first_until_the_budget() {
    let mut tc = core();
    let (a, b, c) = host_walk_setup(&mut tc);
    let (mut tr, mut df, mut hf) = (tracker(), frees(), frees());
    accumulate_step(
        tc.drive_host_eviction(FULL, /* num_tokens = */ 2),
        &mut tr,
        &mut df,
        &mut hf,
    );
    // b (tick 10) and c (tick 20) go; a (tick 30) survives.
    assert_eq!(tr[&FULL], 2);
    assert!(!tc.evictable_host_leaves.contains(b));
    assert!(!tc.evictable_host_leaves.contains(c));
    assert!(tc.evictable_host_leaves.contains(a));
    assert_eq!(hf[&FULL].len(), 2);
    assert!(df.is_empty());
    assert_eq!(tc.arena.len(), 2);
    tc.sanity_check(&[], &[]);
}

#[test]
fn host_drive_stops_when_a_leaf_overshoots_the_budget() {
    let mut tc = core();
    let root = tc.arena.root();
    let big = tc
        .arena
        .alloc_child(
            root,
            /* key = */ vec![1, 2, 3],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    let small = tc
        .arena
        .alloc_child(
            root,
            /* key = */ vec![9],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    tc.arena
        .set_host_value(big, FULL, Tensor::from_slice(&[10i64, 11, 12]));
    tc.arena
        .set_host_value(small, FULL, Tensor::from_slice(&[20i64]));
    tc.arena.node_mut(big).last_access_counter = 1;
    tc.arena.node_mut(small).last_access_counter = 2;
    tc.add_evictable_host_leaf_(big);
    tc.add_evictable_host_leaf_(small);
    let (mut tr, mut df, mut hf) = (tracker(), frees(), frees());
    accumulate_step(
        tc.drive_host_eviction(FULL, /* num_tokens = */ 2),
        &mut tr,
        &mut df,
        &mut hf,
    );
    // The 3-token leaf jumps past the 2-token budget; the walk still stops.
    assert_eq!(tr[&FULL], 3);
    assert!(tc.evictable_host_leaves.contains(small));
    assert_eq!(hf[&FULL].len(), 1);
    tc.sanity_check(&[], &[]);
}

#[test]
fn host_drive_reclaims_coexisting_host_values_while_sparing_the_device_leaf() {
    let mut tc = write_back_core();
    insert(&mut tc, &vec![1, 2], &[10, 11]);
    insert(&mut tc, &vec![1, 2, 3], &[10, 11, 12]);
    let leaf_handle = tc
        .match_prefix(&match_params(&vec![1, 2, 3]))
        .best_match_node_id;
    let leaf = tc.arena.resolve(leaf_handle).expect("live test node");
    let parent = tc.arena.node(leaf).parent();
    tc.commit_backup(
        tc.arena.node(parent).id,
        Tensor::from_slice(&[20i64, 21]),
        HashMap::new(),
    )
    .expect("live test node");
    tc.commit_backup(leaf_handle, Tensor::from_slice(&[22i64]), HashMap::new())
        .expect("live test node");
    for handle in [tc.arena.node(parent).id, leaf_handle] {
        tc.mark_write_through_pending(vec![handle], handle).unwrap();
        tc.finish_write_through(vec![handle], handle).unwrap();
    }
    assert!(tc.evictable_host_leaves.is_empty());

    let (mut tr, mut df, mut hf) = (tracker(), frees(), frees());
    accumulate_step(
        tc.drive_host_eviction(FULL, /* num_tokens = */ 2),
        &mut tr,
        &mut df,
        &mut hf,
    );
    assert_eq!(tr[&FULL], 2);
    assert!(!tc.arena.node(parent).has_host_value(FULL));
    assert!(tc.arena.node(parent).has_device_value(FULL));
    assert!(tc.arena.node(leaf).has_host_value(FULL));
    assert_ne!(tc.write_back_coexist_reclaim_digest, 0);
    tc.sanity_check(&[], &[]);
}

#[test]
fn host_reclaim_keeps_insertion_order_across_calls_and_rebackup() {
    let mut tc = write_back_core();
    let mut handles = Vec::new();
    for token in 1..=3i64 {
        let key = vec![token];
        insert(&mut tc, &key, &[token + 100]);
        let handle = tc.match_prefix(&match_params(&key)).best_match_node_id;
        tc.commit_backup(handle, Tensor::from_slice(&[token + 1000]), HashMap::new())
            .expect("live test node");
        tc.mark_write_through_pending(vec![handle], handle).unwrap();
        tc.finish_write_through(vec![handle], handle).unwrap();
        handles.push(handle);
    }

    for expected_host_slot in [1001, 1002, 1003, 2001] {
        let step = tc.drive_host_eviction(FULL, 1);
        assert_eq!(step.tracker[&FULL], 1);
        assert!(step.device_frees.is_empty());
        assert_eq!(step.host_frees[&FULL].len(), 1);
        assert_eq!(
            step.host_frees[&FULL][0].int64_value(&[0]),
            expected_host_slot
        );
        if expected_host_slot == 1001 {
            // A new host copy of the reclaimed slot joins behind the surviving
            // duplicates. Refreshing another settled member must not move it.
            tc.commit_backup(handles[0], Tensor::from_slice(&[2001i64]), HashMap::new())
                .unwrap();
            tc.mark_write_through_pending(vec![handles[0]], handles[0])
                .unwrap();
            tc.finish_write_through(vec![handles[0]], handles[0])
                .unwrap();
            tc.mark_write_through_pending(vec![handles[1]], handles[1])
                .unwrap();
            tc.finish_write_through(vec![handles[1]], handles[1])
                .unwrap();
        }
        tc.sanity_check(&[], &[]);
    }
    assert!(tc.full_coexisting_host_nodes.iter().next().is_none());
}

#[test]
fn host_reclaim_orders_pending_internal_split_fragments_by_ack() {
    let mut tc = write_back_core();
    insert(&mut tc, &vec![1, 2, 3, 4], &[10, 11, 12, 13]);
    insert(&mut tc, &vec![1, 2, 3, 4, 5], &[10, 11, 12, 13, 14]);
    insert(&mut tc, &vec![7, 8], &[17, 18]);
    let a = tc
        .match_prefix(&match_params(&vec![1, 2, 3, 4]))
        .best_match_node_id;
    let b = tc
        .match_prefix(&match_params(&vec![7, 8]))
        .best_match_node_id;
    for (handle, slots) in [(a, vec![20i64, 21, 22, 23]), (b, vec![27, 28])] {
        tc.commit_backup(handle, Tensor::from_slice(&slots), HashMap::new())
            .unwrap();
        tc.inc_lock_ref(handle, ComponentSet::EMPTY).unwrap();
        tc.mark_write_through_pending(vec![handle], handle).unwrap();
    }
    // Incremental SWA backup can submit an unbacked Full ancestor
    // asynchronously under write_back; matching can split it before the ack.
    let (prefix_idx, action) = tc.split_node_(tc.arena.resolve(a).unwrap(), 2);
    let published_a = match action {
        Some(UpdatePendingBackupOnNodeSplit {
            ack_id,
            old_node_id,
            new_node_id,
            new_child_node_id,
        }) => {
            assert_eq!((ack_id, old_node_id, new_child_node_id), (Some(a), a, a));
            assert_eq!(new_node_id, tc.arena.node(prefix_idx).id);
            vec![new_node_id, new_child_node_id]
        }
        _ => panic!("expected pending-backup split publication"),
    };
    tc.sanity_check(&[(a as i64, a), (b as i64, b)], &[]);

    // The controller publishes each FIFO ack's fragments ancestors first,
    // then releases the original node's lock (which also covers its prefix).
    for (ack, published) in [(a, published_a), (b, vec![b])] {
        tc.finish_write_through(published, ack).unwrap();
        tc.dec_lock_ref(
            ack,
            &DecLockRefParams {
                node_id: Some(ack),
                ..Default::default()
            },
            false,
        )
        .unwrap();
    }
    assert!(!tc.evictable_device_leaves.contains(prefix_idx));
    assert!(
        !tc.arena
            .node(tc.arena.resolve(a).unwrap())
            .children
            .is_empty()
    );
    for expected in [[20i64, 21], [22, 23], [27, 28]] {
        let step = tc.drive_host_eviction(FULL, 1);
        assert_eq!(step.tracker[&FULL], 2);
        assert!(step.device_frees.is_empty());
        assert_eq!(step.host_frees[&FULL].len(), 1);
        let slots = &step.host_frees[&FULL][0];
        assert_eq!([slots.int64_value(&[0]), slots.int64_value(&[1])], expected);
        tc.sanity_check(&[], &[]);
    }
    assert!(tc.full_coexisting_host_nodes.iter().next().is_none());
}

#[test]
fn host_drive_spares_coexisting_host_values_under_an_in_flight_transfer() {
    let mut tc = write_back_core();
    insert(&mut tc, &vec![1, 2], &[10, 11]);
    let handle = tc
        .match_prefix(&match_params(&vec![1, 2]))
        .best_match_node_id;
    tc.commit_backup(handle, Tensor::from_slice(&[20i64, 21]), HashMap::new())
        .expect("live test node");
    // commit_backup precedes the controller's pending marker; membership is
    // born only when the transfer is acknowledged, not in this short gap.
    assert!(tc.full_coexisting_host_nodes.iter().next().is_none());
    tc.mark_write_through_pending(vec![handle], /* ack_id = */ handle)
        .expect("live test node");
    assert!(tc.full_coexisting_host_nodes.iter().next().is_none());

    let (mut tr, mut df, mut hf) = (tracker(), frees(), frees());
    accumulate_step(
        tc.drive_host_eviction(FULL, /* num_tokens = */ 2),
        &mut tr,
        &mut df,
        &mut hf,
    );
    assert_eq!(tr[&FULL], 0);
    assert!(
        tc.arena
            .node(tc.arena.resolve(handle).expect("live test node"))
            .has_host_value(FULL)
    );

    tc.finish_write_through(vec![handle], handle)
        .expect("live test node");
    assert!(
        tc.full_coexisting_host_nodes
            .contains(tc.arena.resolve(handle).unwrap())
    );
    accumulate_step(
        tc.drive_host_eviction(FULL, /* num_tokens = */ 2),
        &mut tr,
        &mut df,
        &mut hf,
    );
    assert_eq!(tr[&FULL], 2);
    assert!(
        !tc.arena
            .node(tc.arena.resolve(handle).expect("live test node"))
            .has_host_value(FULL)
    );
    tc.sanity_check(&[], &[]);
}

#[test]
fn host_drive_is_a_noop_without_host_leaves() {
    let mut tc = core();
    tc.insert(&crate::unified_tree_core::InsertParams {
        rotation_base: None,
        key: &vec![1, 2],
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
    let (mut tr, mut df, mut hf) = (tracker(), frees(), frees());
    accumulate_step(
        tc.drive_host_eviction(FULL, /* num_tokens = */ 5),
        &mut tr,
        &mut df,
        &mut hf,
    );
    assert_eq!(tr[&FULL], 0);
    assert!(hf.is_empty());
    assert_eq!(tc.arena.len(), 2);
    tc.sanity_check(&[], &[]);
}

#[test]
fn host_drive_readmits_the_freed_leafs_parent() {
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
    let c1 = tc
        .arena
        .alloc_child(
            p,
            /* key = */ vec![2],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    let c2 = tc
        .arena
        .alloc_child(
            p,
            /* key = */ vec![3],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    for (id, tick) in [(p, 30i64), (c1, 10), (c2, 20)] {
        tc.arena
            .set_host_value(id, FULL, Tensor::from_slice(&[tick]));
        tc.arena.node_mut(id).last_access_counter = tick;
    }
    tc.add_evictable_host_leaf_(c1);
    tc.add_evictable_host_leaf_(c2);
    let (mut tr, mut df, mut hf) = (tracker(), frees(), frees());
    // p only becomes an H-leaf once both children are gone; the readmission
    // after c2 lets one drive drain the whole chain.
    accumulate_step(
        tc.drive_host_eviction(FULL, /* num_tokens = */ 100),
        &mut tr,
        &mut df,
        &mut hf,
    );
    assert_eq!(tr[&FULL], 3);
    assert_eq!(hf[&FULL].len(), 3);
    assert_eq!(tc.arena.len(), 1);
    assert!(tc.evictable_host_leaves.is_empty());
    tc.sanity_check(&[], &[]);
}

#[test]
fn host_drive_skips_a_stale_heap_entry_for_an_already_freed_leaf() {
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
        .set_host_value(p, FULL, Tensor::from_slice(&[10i64]));
    tc.arena
        .set_host_value(c, FULL, Tensor::from_slice(&[20i64]));
    tc.arena.node_mut(p).last_access_counter = 2;
    tc.arena.node_mut(c).last_access_counter = 1;
    // A duplicate entry for c survives its eviction and must be skipped.
    // Its parent is admitted normally when c is freed.
    tc.add_evictable_host_leaf_(c);
    tc.push_evictable_host_leaf_(c);
    let (mut tr, mut df, mut hf) = (tracker(), frees(), frees());
    accumulate_step(
        tc.drive_host_eviction(FULL, /* num_tokens = */ 100),
        &mut tr,
        &mut df,
        &mut hf,
    );
    // The duplicate c entry is skipped instead of double-freeing.
    assert_eq!(tr[&FULL], 2);
    assert_eq!(hf[&FULL].len(), 2);
    assert_eq!(tc.arena.len(), 1);
    tc.sanity_check(&[], &[]);
}

// Chain root -> n1 (len 2) -> n2 (len 3) with FULL device values; evictable seeded to 5.
fn lock_chain(tc: &mut UnifiedTreeCore<Vec<i64>>) -> (NodeIdx_, NodeIdx_) {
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
    let n2 = tc
        .arena
        .alloc_child(
            n1,
            /* key = */ vec![2, 22, 222],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    tc.arena
        .set_device_value(n1, FULL, Tensor::from_slice(&[0i64, 1]));
    tc.arena
        .set_device_value(n2, FULL, Tensor::from_slice(&[0i64, 1, 2]));
    tc.component_state_mut(FULL).evictable_size = 5;
    tc.add_evictable_device_leaf_(n2);
    (n1, n2)
}

#[test]
fn inc_lock_ref_locks_the_device_path() {
    let mut tc = core();
    let (n1, n2) = lock_chain(&mut tc);
    let result = tc
        .inc_lock_ref(tc.arena.node(n2).id, ComponentSet::EMPTY)
        .expect("live test node");
    assert_eq!(result.delta, Some(5));
    assert_eq!(tc.arena.device_lock_ref(n1, FULL), 1);
    assert_eq!(tc.arena.device_lock_ref(n2, FULL), 1);
    let state = tc.component_state(FULL);
    assert_eq!(state.evictable_size, 0);
    assert_eq!(state.protected_size, 5);
    assert!(!tc.evictable_device_leaves.contains(n2));
}

#[test]
fn inc_lock_ref_again_only_bumps_the_refs() {
    let mut tc = core();
    let (n1, n2) = lock_chain(&mut tc);
    tc.inc_lock_ref(tc.arena.node(n2).id, ComponentSet::EMPTY)
        .expect("live test node");
    let result = tc
        .inc_lock_ref(tc.arena.node(n2).id, ComponentSet::EMPTY)
        .expect("live test node");
    assert_eq!(result.delta, Some(0));
    assert_eq!(tc.arena.device_lock_ref(n1, FULL), 2);
    assert_eq!(tc.arena.device_lock_ref(n2, FULL), 2);
    let state = tc.component_state(FULL);
    assert_eq!(state.evictable_size, 0);
    assert_eq!(state.protected_size, 5);
}

#[test]
fn inc_lock_ref_counts_only_newly_locked_nodes() {
    // n1 is already locked via its own path; locking n2 moves only n2's tokens.
    let mut tc = core();
    let (n1, n2) = lock_chain(&mut tc);
    tc.inc_lock_ref(tc.arena.node(n1).id, ComponentSet::EMPTY)
        .expect("live test node");
    let result = tc
        .inc_lock_ref(tc.arena.node(n2).id, ComponentSet::EMPTY)
        .expect("live test node");
    assert_eq!(result.delta, Some(3));
    assert_eq!(tc.arena.device_lock_ref(n1, FULL), 2);
    assert_eq!(tc.arena.device_lock_ref(n2, FULL), 1);
    let state = tc.component_state(FULL);
    assert_eq!(state.evictable_size, 0);
    assert_eq!(state.protected_size, 5);
}

#[test]
fn inc_lock_ref_counts_the_evicted_bottom_segment() {
    // n2 and n3 are evicted (no device value): counted in the segment with no
    // ledger move; only n1's tokens turn protected.
    let mut tc = core();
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
    let n2 = tc
        .arena
        .alloc_child(
            n1,
            /* key = */ vec![2],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    let n3 = tc
        .arena
        .alloc_child(
            n2,
            /* key = */ vec![3],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    tc.arena
        .set_device_value(n1, FULL, Tensor::from_slice(&[0i64, 1]));
    tc.component_state_mut(FULL).evictable_size = 2;
    tc.add_evictable_device_leaf_(n1);
    let result = tc
        .inc_lock_ref(tc.arena.node(n3).id, ComponentSet::EMPTY)
        .expect("live test node");
    assert_eq!(result.delta, Some(2));
    assert_eq!(tc.arena.device_lock_ref(n1, FULL), 1);
    assert_eq!(tc.arena.device_lock_ref(n2, FULL), 1);
    assert_eq!(tc.arena.device_lock_ref(n3, FULL), 1);
    // The locked ancestor leaves the D-leaf set.
    assert!(!tc.evictable_device_leaves.contains(n1));
}

#[test]
fn lock_round_trips_on_a_root_anchor_are_noops() {
    let mut tc = core();
    let root = tc.arena.root();
    let result = tc
        .inc_lock_ref(tc.arena.node(root).id, ComponentSet::EMPTY)
        .expect("live test node");
    assert_eq!(result.delta, Some(0));
    // The protected root keeps its construction-time lock through the pair.
    assert_eq!(tc.arena.device_lock_ref(root, FULL), 1);
    tc.dec_lock_ref(
        tc.arena.node(root).id,
        /* params = */ &result.to_dec_params(),
        /* skip_swa = */ false,
    )
    .expect("live test node");
    assert_eq!(tc.arena.device_lock_ref(root, FULL), 1);
}

#[test]
fn lock_walks_stop_at_the_root_of_a_salted_chain() {
    let mut tc = core();
    let lora = tc.arena.root();
    let n1 = tc
        .arena
        .alloc_child(
            lora,
            /* key = */ vec![1, 11],
            /* priority = */ 0,
            Some("lora-1"),
        )
        .unwrap();
    tc.arena
        .set_device_value(n1, FULL, Tensor::from_slice(&[0i64, 1]));
    tc.component_state_mut(FULL).evictable_size = 2;
    let result = tc
        .inc_lock_ref(tc.arena.node(n1).id, ComponentSet::EMPTY)
        .expect("live test node");
    assert_eq!(result.delta, Some(2));
    assert_eq!(tc.arena.device_lock_ref(n1, FULL), 1);
    // The root keeps its construction-time lock untouched.
    assert_eq!(tc.arena.device_lock_ref(lora, FULL), 1);
    // The release walk stops at the same boundary.
    tc.dec_lock_ref(
        tc.arena.node(n1).id,
        /* params = */
        &DecLockRefParams {
            node_id: Some(tc.arena.node(n1).id),
            skipped_lock_components: ComponentSet::EMPTY,
            ..Default::default()
        },
        /* skip_swa = */ false,
    )
    .expect("live test node");
    assert_eq!(tc.arena.device_lock_ref(n1, FULL), 0);
    assert_eq!(tc.arena.device_lock_ref(lora, FULL), 1);
}

#[test]
fn lock_walks_treat_a_present_but_empty_value_as_device_on() {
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
    let empty: [i64; 0] = [];
    set_value_no_check(
        &mut tc,
        n1,
        ValueSlotIdx::device(FULL),
        Tensor::from_slice(&empty),
    );
    let result = tc
        .inc_lock_ref(tc.arena.node(n1).id, ComponentSet::EMPTY)
        .expect("live test node");
    // A present-but-empty value is device-on (Python `value is not None`):
    // locked, zero tokens moved.
    assert_eq!(result.delta, Some(0));
    assert_eq!(tc.arena.device_lock_ref(n1, FULL), 1);
    // The release side moves the same zero tokens back.
    tc.dec_lock_ref(
        tc.arena.node(n1).id,
        /* params = */
        &DecLockRefParams {
            node_id: Some(tc.arena.node(n1).id),
            skipped_lock_components: ComponentSet::EMPTY,
            ..Default::default()
        },
        /* skip_swa = */ false,
    )
    .expect("live test node");
    assert_eq!(tc.arena.device_lock_ref(n1, FULL), 0);
    let state = tc.component_state(FULL);
    assert_eq!(state.evictable_size, 0);
    assert_eq!(state.protected_size, 0);
}

#[test]
fn dec_lock_ref_unlocks_and_restores_sizes() {
    let mut tc = core();
    let (n1, n2) = lock_chain(&mut tc);
    tc.inc_lock_ref(tc.arena.node(n2).id, ComponentSet::EMPTY)
        .expect("live test node");
    tc.dec_lock_ref(
        tc.arena.node(n2).id,
        /* params = */
        &DecLockRefParams {
            node_id: Some(tc.arena.node(n2).id),
            skipped_lock_components: ComponentSet::EMPTY,
            ..Default::default()
        },
        /* skip_swa = */ false,
    )
    .expect("live test node");
    assert_eq!(tc.arena.device_lock_ref(n1, FULL), 0);
    assert_eq!(tc.arena.device_lock_ref(n2, FULL), 0);
    let state = tc.component_state(FULL);
    assert_eq!(state.evictable_size, 5);
    assert_eq!(state.protected_size, 0);
    // The unlocked leaf re-enters the D-leaf set; its valued-child parent does not.
    assert!(tc.evictable_device_leaves.contains(n2));
    assert!(!tc.evictable_device_leaves.contains(n1));
}

#[test]
fn dec_lock_ref_replays_the_skip_set() {
    let mut tc = core();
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
    let n2 = tc
        .arena
        .alloc_child(
            n1,
            /* key = */ vec![2],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    let n3 = tc
        .arena
        .alloc_child(
            n2,
            /* key = */ vec![3],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    tc.arena
        .set_device_value(n1, FULL, Tensor::from_slice(&[0i64, 1]));
    tc.component_state_mut(FULL).evictable_size = 2;
    let result = tc
        .inc_lock_ref(tc.arena.node(n3).id, ComponentSet::EMPTY)
        .expect("live test node");
    let params = DecLockRefParams {
        node_id: Some(tc.arena.node(n3).id),
        skipped_lock_components: result.skipped_lock_components,
        ..Default::default()
    };
    // The still-evicted n2 and n3 are skipped instead of tripping the lock asserts.
    tc.dec_lock_ref(tc.arena.node(n3).id, &params, /* skip_swa = */ false)
        .expect("live test node");
    assert_eq!(tc.arena.device_lock_ref(n1, FULL), 0);
    assert_eq!(tc.arena.device_lock_ref(n2, FULL), 0);
    assert_eq!(tc.arena.device_lock_ref(n3, FULL), 0);
    assert_eq!(tc.evictable_size_(FULL), 2);
    // The unlocked ancestor (whose child is valueless) re-enters the D-leaf set.
    assert!(tc.evictable_device_leaves.contains(n1));
}

#[test]
fn temp_lock_counts_the_evicted_anchor_and_mirrors_on_release() {
    // Chain root -> a -> y -> anchor with FULL device values; the anchor is evicted.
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
    let y = tc
        .arena
        .alloc_child(
            a,
            /* key = */ vec![2],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    let anchor = tc
        .arena
        .alloc_child(
            y,
            /* key = */ vec![3],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    tc.arena
        .set_device_value(a, FULL, Tensor::from_slice(&[0i64]));
    tc.arena
        .set_device_value(y, FULL, Tensor::from_slice(&[0i64]));
    tc.component_state_mut(FULL).evictable_size = 3;
    // The temp lock counts the evicted anchor too (no ledger move).
    let temp_lock = tc
        .inc_lock_ref(tc.arena.node(anchor).id, ComponentSet::EMPTY)
        .expect("live test node");
    assert_eq!(tc.arena.device_lock_ref(anchor, FULL), 1);
    assert_eq!(tc.arena.device_lock_ref(y, FULL), 1);
    assert_eq!(tc.arena.device_lock_ref(a, FULL), 1);
    // A load-back restores the anchor under the held lock: credited to
    // protected, as the production commit does. The second acquire stacks.
    tc.arena
        .set_device_value(anchor, FULL, Tensor::from_slice(&[0i64]));
    tc.inc_protected_size(FULL, 1);
    let second_lock = tc
        .inc_lock_ref(tc.arena.node(anchor).id, ComponentSet::EMPTY)
        .expect("live test node");
    assert_eq!(tc.arena.device_lock_ref(anchor, FULL), 2);
    assert_eq!(tc.arena.device_lock_ref(y, FULL), 2);
    assert_eq!(tc.arena.device_lock_ref(a, FULL), 2);
    // Each release takes back exactly its own refs.
    let temp_params = DecLockRefParams {
        node_id: Some(tc.arena.node(anchor).id),
        skipped_lock_components: temp_lock.skipped_lock_components,
        ..Default::default()
    };
    tc.dec_lock_ref(
        tc.arena.node(anchor).id,
        &temp_params,
        /* skip_swa = */ false,
    )
    .expect("live test node");
    assert_eq!(tc.arena.device_lock_ref(anchor, FULL), 1);
    assert_eq!(tc.arena.device_lock_ref(y, FULL), 1);
    assert_eq!(tc.arena.device_lock_ref(a, FULL), 1);
    let second_params = DecLockRefParams {
        node_id: Some(tc.arena.node(anchor).id),
        skipped_lock_components: second_lock.skipped_lock_components,
        ..Default::default()
    };
    tc.dec_lock_ref(
        tc.arena.node(anchor).id,
        &second_params,
        /* skip_swa = */ false,
    )
    .expect("live test node");
    assert_eq!(tc.arena.device_lock_ref(anchor, FULL), 0);
    assert_eq!(tc.arena.device_lock_ref(y, FULL), 0);
    assert_eq!(tc.arena.device_lock_ref(a, FULL), 0);
}

#[test]
#[should_panic(expected = "FULL segment release hit lock_ref=0")]
fn dec_lock_ref_panics_on_double_release() {
    // The second, unpaired release hits the already-unlocked segment.
    let mut tc = core();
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
    let n2 = tc
        .arena
        .alloc_child(
            n1,
            /* key = */ vec![2],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    tc.arena
        .set_device_value(n1, FULL, Tensor::from_slice(&[0i64, 1]));
    tc.component_state_mut(FULL).evictable_size = 2;
    tc.inc_lock_ref(tc.arena.node(n2).id, ComponentSet::EMPTY)
        .expect("live test node");
    tc.dec_lock_ref(
        tc.arena.node(n2).id,
        /* params = */
        &DecLockRefParams {
            node_id: Some(tc.arena.node(n2).id),
            skipped_lock_components: ComponentSet::EMPTY,
            ..Default::default()
        },
        /* skip_swa = */ false,
    )
    .expect("live test node");
    tc.dec_lock_ref(
        tc.arena.node(n2).id,
        /* params = */
        &DecLockRefParams {
            node_id: Some(tc.arena.node(n2).id),
            skipped_lock_components: ComponentSet::EMPTY,
            ..Default::default()
        },
        /* skip_swa = */ false,
    )
    .expect("live test node");
}

#[test]
fn dec_lock_ref_with_skip_swa_still_releases_full() {
    let mut tc = core();
    let (_n1, n2) = lock_chain(&mut tc);
    tc.inc_lock_ref(tc.arena.node(n2).id, ComponentSet::EMPTY)
        .expect("live test node");
    tc.dec_lock_ref(
        tc.arena.node(n2).id,
        /* params = */
        &DecLockRefParams {
            node_id: Some(tc.arena.node(n2).id),
            skipped_lock_components: ComponentSet::EMPTY,
            ..Default::default()
        },
        /* skip_swa = */ true,
    )
    .expect("live test node");
    assert_eq!(tc.arena.device_lock_ref(n2, FULL), 0);
}

#[test]
fn nested_locks_release_pairwise() {
    // Two acquires then two releases: sizes move only on the outermost pair.
    let mut tc = core();
    let (_n1, n2) = lock_chain(&mut tc);
    tc.inc_lock_ref(tc.arena.node(n2).id, ComponentSet::EMPTY)
        .expect("live test node");
    tc.inc_lock_ref(tc.arena.node(n2).id, ComponentSet::EMPTY)
        .expect("live test node");
    tc.dec_lock_ref(
        tc.arena.node(n2).id,
        /* params = */
        &DecLockRefParams {
            node_id: Some(tc.arena.node(n2).id),
            skipped_lock_components: ComponentSet::EMPTY,
            ..Default::default()
        },
        /* skip_swa = */ false,
    )
    .expect("live test node");
    let state = tc.component_state(FULL);
    assert_eq!(state.evictable_size, 0);
    assert_eq!(state.protected_size, 5);
    assert!(!tc.evictable_device_leaves.contains(n2));
    tc.dec_lock_ref(
        tc.arena.node(n2).id,
        /* params = */
        &DecLockRefParams {
            node_id: Some(tc.arena.node(n2).id),
            skipped_lock_components: ComponentSet::EMPTY,
            ..Default::default()
        },
        /* skip_swa = */ false,
    )
    .expect("live test node");
    let state = tc.component_state(FULL);
    assert_eq!(state.evictable_size, 5);
    assert_eq!(state.protected_size, 0);
    assert!(tc.evictable_device_leaves.contains(n2));
}

#[test]
#[should_panic(expected = "FULL segment release hit lock_ref=0")]
fn dec_lock_ref_panics_on_an_unlocked_node() {
    let mut tc = core();
    let (_n1, n2) = lock_chain(&mut tc);
    tc.dec_lock_ref(
        tc.arena.node(n2).id,
        /* params = */
        &DecLockRefParams {
            node_id: Some(tc.arena.node(n2).id),
            skipped_lock_components: ComponentSet::EMPTY,
            ..Default::default()
        },
        /* skip_swa = */ false,
    )
    .expect("live test node");
}

#[test]
#[should_panic(expected = "FULL invariant broken: evicted ancestor")]
fn inc_lock_ref_panics_on_an_evicted_ancestor() {
    // A value-less n1 below a valued n2 breaks the FULL bottom-up invariant.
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
    let n2 = tc
        .arena
        .alloc_child(
            n1,
            /* key = */ vec![2, 22, 222],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    tc.arena
        .set_device_value(n2, FULL, Tensor::from_slice(&[0i64, 1, 2]));
    tc.component_state_mut(FULL).evictable_size = 3;
    tc.inc_lock_ref(tc.arena.node(n2).id, ComponentSet::EMPTY)
        .expect("live test node");
}

#[test]
#[should_panic(expected = "evictable size underflow")]
fn inc_lock_ref_panics_when_evictable_size_is_unaccounted() {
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
        .set_device_value(n1, FULL, Tensor::from_slice(&[0i64]));
    tc.inc_lock_ref(tc.arena.node(n1).id, ComponentSet::EMPTY)
        .expect("live test node");
}

#[test]
#[should_panic(expected = "protected size underflow")]
fn dec_lock_ref_panics_on_protected_underflow() {
    // A lock ref not accounted through acquire trips the checked release.
    let mut tc = core();
    let (_n1, n2) = lock_chain(&mut tc);
    tc.arena
        .node_mut(n2)
        .set_lock_ref_(ValueSlotIdx::device(FULL), 1);
    tc.dec_lock_ref(
        tc.arena.node(n2).id,
        /* params = */
        &DecLockRefParams {
            node_id: Some(tc.arena.node(n2).id),
            skipped_lock_components: ComponentSet::EMPTY,
            ..Default::default()
        },
        /* skip_swa = */ false,
    )
    .expect("live test node");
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

// A backuped anchor: host value only, seeded into the H-leaf set.
fn host_lock_anchor(tc: &mut UnifiedTreeCore<Vec<i64>>) -> NodeIdx_ {
    let root = tc.arena.root();
    let node = tc
        .arena
        .alloc_child(
            root,
            /* key = */ vec![1, 2],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    tc.arena
        .set_host_value(node, FULL, Tensor::from_slice(&[10i64, 11]));
    tc.add_evictable_host_leaf_(node);
    node
}

#[test]
fn inc_host_lock_ref_pins_the_backuped_anchor() {
    let mut tc = core();
    let node = host_lock_anchor(&mut tc);
    tc.component_state_mut(FULL).evictable_size = 7;
    let result = tc
        .inc_host_lock_ref(tc.arena.node(node).id)
        .expect("live test node");
    assert_eq!(result.delta, None);
    assert!(
        result
            .component_host_lock_uuids
            .contains_key(&(FULL.idx() as u8))
    );
    assert_eq!(tc.arena.host_lock_ref(node, FULL), 1);
    // The pinned anchor leaves the H-leaf set; the device tier is untouched.
    assert!(!tc.evictable_host_leaves.contains(node));
    assert_eq!(tc.arena.device_lock_ref(node, FULL), 0);
    let state = tc.component_state(FULL);
    assert_eq!(state.evictable_size, 7);
    assert_eq!(state.protected_size, 0);
}

#[test]
fn inc_host_lock_ref_again_only_bumps_the_counter() {
    let mut tc = core();
    let node = host_lock_anchor(&mut tc);
    tc.inc_host_lock_ref(tc.arena.node(node).id)
        .expect("live test node");
    tc.inc_host_lock_ref(tc.arena.node(node).id)
        .expect("live test node");
    assert_eq!(tc.arena.host_lock_ref(node, FULL), 2);
    assert!(!tc.evictable_host_leaves.contains(node));
}

#[test]
fn inc_host_lock_ref_pins_only_the_anchor_not_its_ancestors() {
    // Both chain nodes are backuped; only the anchor's host counter moves.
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
    let n2 = tc
        .arena
        .alloc_child(
            n1,
            /* key = */ vec![2],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    tc.arena
        .set_host_value(n1, FULL, Tensor::from_slice(&[0i64]));
    tc.arena
        .set_host_value(n2, FULL, Tensor::from_slice(&[0i64]));
    tc.inc_host_lock_ref(tc.arena.node(n2).id)
        .expect("live test node");
    assert_eq!(tc.arena.host_lock_ref(n2, FULL), 1);
    assert_eq!(tc.arena.host_lock_ref(n1, FULL), 0);
}

#[test]
fn inc_host_lock_ref_skips_an_anchor_without_a_host_value() {
    let mut tc = core();
    let (_n1, n2) = lock_chain(&mut tc);
    tc.inc_host_lock_ref(tc.arena.node(n2).id)
        .expect("live test node");
    assert_eq!(tc.arena.host_lock_ref(n2, FULL), 0);
}

#[test]
fn host_lock_round_trips_on_a_root_anchor_are_noops() {
    let mut tc = core();
    let root = tc.arena.root();
    let result = tc
        .inc_host_lock_ref(tc.arena.node(root).id)
        .expect("live test node");
    assert_eq!(result.delta, None);
    assert_eq!(tc.arena.host_lock_ref(root, FULL), 0);
    tc.dec_host_lock_ref(tc.arena.node(root).id, &dec_params(result))
        .expect("live test node");
    assert_eq!(tc.arena.host_lock_ref(root, FULL), 0);
}

#[test]
fn write_back_root_host_lock_round_trips_without_a_parent_boundary() {
    let mut tc = write_back_core();
    let root = tc.arena.root();
    let baseline = tc.arena.host_lock_ref(root, FULL);
    let root_handle = tc.arena.node(root).id;
    let lock = tc.inc_host_lock_ref(root_handle).expect("live root node");
    let params = dec_params(lock);
    assert_eq!(tc.arena.host_lock_ref(root, FULL), baseline + 1);
    tc.dec_host_lock_ref(root_handle, &params)
        .expect("live root node");
    assert_eq!(tc.arena.host_lock_ref(root, FULL), baseline);
}

#[test]
fn inc_host_lock_ref_under_write_back_pins_a_device_only_anchor() {
    let mut tc = write_back_core();
    let (_n1, n2) = lock_chain(&mut tc);
    tc.inc_host_lock_ref(tc.arena.node(n2).id)
        .expect("live test node");
    assert_eq!(tc.arena.host_lock_ref(n2, FULL), 1);
    // The write-back host lock is a pure counter: no size shifts.
    let state = tc.component_state(FULL);
    assert_eq!(state.evictable_size, 5);
    assert_eq!(state.protected_size, 0);
}

#[test]
fn dec_host_lock_ref_unpins_and_restores_the_h_leaf_set() {
    let mut tc = core();
    let node = host_lock_anchor(&mut tc);
    tc.component_state_mut(FULL).evictable_size = 7;
    let params = dec_params(
        tc.inc_host_lock_ref(tc.arena.node(node).id)
            .expect("live test node"),
    );
    tc.dec_host_lock_ref(tc.arena.node(node).id, &params)
        .expect("live test node");
    assert_eq!(tc.arena.host_lock_ref(node, FULL), 0);
    assert!(tc.evictable_host_leaves.contains(node));
    let state = tc.component_state(FULL);
    assert_eq!(state.evictable_size, 7);
    assert_eq!(state.protected_size, 0);
}

#[test]
fn dec_host_lock_ref_on_an_unlocked_anchor_is_a_noop() {
    let mut tc = core();
    let node = host_lock_anchor(&mut tc);
    tc.dec_host_lock_ref(
        tc.arena.node(node).id,
        &DecLockRefParams {
            node_id: Some(tc.arena.node(node).id),
            ..Default::default()
        },
    )
    .expect("live test node");
    assert_eq!(tc.arena.host_lock_ref(node, FULL), 0);
}

#[test]
fn dec_host_lock_ref_keeps_the_counter_when_the_host_value_is_gone() {
    // A host-evicted anchor keeps its pin count under write-through.
    let mut tc = core();
    let node = host_lock_anchor(&mut tc);
    let params = dec_params(
        tc.inc_host_lock_ref(tc.arena.node(node).id)
            .expect("live test node"),
    );
    let _ = tc.arena.take_host_value(node, FULL);
    tc.dec_host_lock_ref(tc.arena.node(node).id, &params)
        .expect("live test node");
    assert_eq!(tc.arena.host_lock_ref(node, FULL), 1);
}

#[test]
fn host_lock_round_trip_under_write_back_is_a_pure_counter() {
    let mut tc = write_back_core();
    let (_n1, n2) = lock_chain(&mut tc);
    let params = dec_params(
        tc.inc_host_lock_ref(tc.arena.node(n2).id)
            .expect("live test node"),
    );
    tc.dec_host_lock_ref(tc.arena.node(n2).id, &params)
        .expect("live test node");
    assert_eq!(tc.arena.host_lock_ref(n2, FULL), 0);
    let state = tc.component_state(FULL);
    assert_eq!(state.evictable_size, 5);
    assert_eq!(state.protected_size, 0);
}

#[test]
fn acquire_host_arm_updates_the_h_leaf_set_without_the_dispatcher() {
    let mut tc = core();
    let node = host_lock_anchor(&mut tc);
    FullComponent.acquire_component_lock(
        &mut tc,
        node,
        IncLockRefResult::default(),
        /* lock_host = */ true,
    );
    assert!(!tc.evictable_host_leaves.contains(node));
}

#[test]
fn release_host_arm_updates_the_h_leaf_set_without_the_dispatcher() {
    let mut tc = core();
    let node = host_lock_anchor(&mut tc);
    let params = dec_params(
        tc.inc_host_lock_ref(tc.arena.node(node).id)
            .expect("live test node"),
    );
    FullComponent.release_component_lock(&mut tc, node, &params, /* lock_host = */ true);
    assert!(tc.evictable_host_leaves.contains(node));
}

#[test]
fn nested_host_locks_release_pairwise() {
    let mut tc = core();
    let node = host_lock_anchor(&mut tc);
    let first_params = dec_params(
        tc.inc_host_lock_ref(tc.arena.node(node).id)
            .expect("live test node"),
    );
    let second_params = dec_params(
        tc.inc_host_lock_ref(tc.arena.node(node).id)
            .expect("live test node"),
    );
    tc.dec_host_lock_ref(tc.arena.node(node).id, &second_params)
        .expect("live test node");
    assert_eq!(tc.arena.host_lock_ref(node, FULL), 1);
    assert!(!tc.evictable_host_leaves.contains(node));
    tc.dec_host_lock_ref(tc.arena.node(node).id, &first_params)
        .expect("live test node");
    assert_eq!(tc.arena.host_lock_ref(node, FULL), 0);
    assert!(tc.evictable_host_leaves.contains(node));
}

#[test]
fn node_has_component_data_tracks_each_slot() {
    let mut tc = core();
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
    assert!(!crate::components::node_has_component_data(
        &tc.arena,
        node,
        FULL,
        EvictLayer::Device
    ));
    assert!(!crate::components::node_has_component_data(
        &tc.arena,
        node,
        FULL,
        EvictLayer::Host
    ));

    tc.arena
        .set_device_value(node, FULL, Tensor::from_slice(&[10i64]));
    assert!(crate::components::node_has_component_data(
        &tc.arena,
        node,
        FULL,
        EvictLayer::Device
    ));
    assert!(!crate::components::node_has_component_data(
        &tc.arena,
        node,
        FULL,
        EvictLayer::Host
    ));

    tc.arena
        .set_host_value(node, FULL, Tensor::from_slice(&[20i64]));
    assert!(crate::components::node_has_component_data(
        &tc.arena,
        node,
        FULL,
        EvictLayer::Host
    ));
}

#[test]
fn match_validator_device_only_accepts_device_backed_only() {
    let mut tc = core();
    let root = tc.arena.root();
    let dev = tc
        .arena
        .alloc_child(
            root,
            /* key = */ vec![1],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    let host = tc
        .arena
        .alloc_child(
            root,
            /* key = */ vec![2],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    let empty = tc
        .arena
        .alloc_child(
            root,
            /* key = */ vec![3],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    tc.arena
        .set_device_value(dev, FULL, Tensor::from_slice(&[0i64]));
    tc.arena
        .set_host_value(host, FULL, Tensor::from_slice(&[0i64]));
    let mut validator = <FullComponent as TreeComponent<Vec<i64>>>::create_match_validator(
        &FullComponent,
        &tc,
        true,
    );
    assert!(validator(&tc, dev));
    assert!(!validator(&tc, host));
    assert!(!validator(&tc, empty));
}

#[test]
fn match_validator_hicache_accepts_device_or_host_backed() {
    let mut tc = core();
    let root = tc.arena.root();
    let dev = tc
        .arena
        .alloc_child(
            root,
            /* key = */ vec![1],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    let host = tc
        .arena
        .alloc_child(
            root,
            /* key = */ vec![2],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    let empty = tc
        .arena
        .alloc_child(
            root,
            /* key = */ vec![3],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    tc.arena
        .set_device_value(dev, FULL, Tensor::from_slice(&[0i64]));
    tc.arena
        .set_host_value(host, FULL, Tensor::from_slice(&[0i64]));
    let mut validator = <FullComponent as TreeComponent<Vec<i64>>>::create_match_validator(
        &FullComponent,
        &tc,
        false,
    );
    assert!(validator(&tc, dev));
    assert!(validator(&tc, host));
    assert!(!validator(&tc, empty));
}

#[test]
fn match_validator_accepts_node_with_both_device_and_host() {
    let mut tc = core();
    let root = tc.arena.root();
    let both = tc
        .arena
        .alloc_child(
            root,
            /* key = */ vec![1],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    tc.arena
        .set_device_value(both, FULL, Tensor::from_slice(&[0i64]));
    tc.arena
        .set_host_value(both, FULL, Tensor::from_slice(&[0i64]));
    let mut device_only = <FullComponent as TreeComponent<Vec<i64>>>::create_match_validator(
        &FullComponent,
        &tc,
        true,
    );
    let mut hicache = <FullComponent as TreeComponent<Vec<i64>>>::create_match_validator(
        &FullComponent,
        &tc,
        false,
    );
    assert!(device_only(&tc, both));
    assert!(hicache(&tc, both));
}

#[test]
fn match_validator_verdict_is_per_node_not_stateful() {
    let mut tc = core();
    let root = tc.arena.root();
    let dev = tc
        .arena
        .alloc_child(
            root,
            /* key = */ vec![1],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    let empty = tc
        .arena
        .alloc_child(
            root,
            /* key = */ vec![2],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    tc.arena
        .set_device_value(dev, FULL, Tensor::from_slice(&[0i64]));
    // One validator reused across nodes returns each node's own verdict (FULL is stateless).
    let mut validator = <FullComponent as TreeComponent<Vec<i64>>>::create_match_validator(
        &FullComponent,
        &tc,
        true,
    );
    assert!(validator(&tc, dev));
    assert!(!validator(&tc, empty));
    assert!(validator(&tc, dev));
    assert!(!validator(&tc, empty));
}

#[test]
fn match_validator_accepts_present_but_empty_device_value() {
    let mut tc = core();
    let root = tc.arena.root();
    let empty_dev = tc
        .arena
        .alloc_child(
            root,
            /* key = */ vec![1],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    let no_value = tc
        .arena
        .alloc_child(
            root,
            /* key = */ vec![2],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    let empty: [i64; 0] = [];
    set_value_no_check(
        &mut tc,
        empty_dev,
        ValueSlotIdx::device(FULL),
        Tensor::from_slice(&empty),
    );
    // A present-but-empty device value is a boundary (Python `value is not None`); a
    // truly value-less node is not.
    let mut device_only = <FullComponent as TreeComponent<Vec<i64>>>::create_match_validator(
        &FullComponent,
        &tc,
        true,
    );
    assert!(device_only(&tc, empty_dev));
    assert!(!device_only(&tc, no_value));
}

// Chain root -> n1 -> n2 -> n3 with FULL host values on n2 (len 2) and n3 (len 3).
fn host_hit_chain() -> (UnifiedTreeCore<Vec<i64>>, NodeIdx_, NodeIdx_) {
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
    let n2 = tc
        .arena
        .alloc_child(
            n1,
            /* key = */ vec![2, 22],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    let n3 = tc
        .arena
        .alloc_child(
            n2,
            /* key = */ vec![3, 33, 333],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    tc.arena
        .set_host_value(n2, FULL, Tensor::from_slice(&[0i64, 1]));
    tc.arena
        .set_host_value(n3, FULL, Tensor::from_slice(&[0i64, 1, 2]));
    (tc, n1, n3)
}

fn finalize(tc: &UnifiedTreeCore<Vec<i64>>, result: MatchResult) -> MatchResult {
    let last_device_node_idx = tc
        .arena
        .resolve(result.last_device_node_id)
        .expect("live test device node");
    let best_match_node_idx = tc
        .arena
        .resolve(result.best_match_node_id)
        .expect("live test best-match node");
    FullComponent.finalize_match_result_in_tree_core(
        tc,
        result,
        last_device_node_idx,
        best_match_node_idx,
        &MatchPrefixParams {
            key: &Vec::new(),
            namespace: Default::default(),
        },
        &[],
        0,
    )
}

#[test]
fn finalize_sums_full_host_hits_between_best_and_last_device() {
    let (tc, n1, n3) = host_hit_chain();
    let out = finalize(
        &tc,
        MatchResult {
            last_device_node_id: tc.arena.node(n1).id,
            best_match_node_id: tc.arena.node(n3).id,
            host_hit_length: 0,
            ..tc.empty_match_result()
        },
    );
    assert_eq!(out.host_hit_length, 5);
    // Other MatchResult fields pass through unchanged (Python returns via _replace).
    assert_eq!(out.last_device_node_id, tc.arena.node(n1).id);
    assert_eq!(out.best_match_node_id, tc.arena.node(n3).id);
}

#[test]
fn finalize_keeps_larger_existing_host_hit_length() {
    let (tc, n1, n3) = host_hit_chain();
    let out = finalize(
        &tc,
        MatchResult {
            last_device_node_id: tc.arena.node(n1).id,
            best_match_node_id: tc.arena.node(n3).id,
            host_hit_length: 100,
            ..tc.empty_match_result()
        },
    );
    assert_eq!(out.host_hit_length, 100);
}

#[test]
fn finalize_overrides_smaller_existing_host_hit_length() {
    let (tc, n1, n3) = host_hit_chain();
    let out = finalize(
        &tc,
        MatchResult {
            last_device_node_id: tc.arena.node(n1).id,
            best_match_node_id: tc.arena.node(n3).id,
            host_hit_length: 2,
            ..tc.empty_match_result()
        },
    );
    assert_eq!(out.host_hit_length, 5);
}

#[test]
fn finalize_is_noop_without_full_host_values() {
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
    let n2 = tc
        .arena
        .alloc_child(
            n1,
            /* key = */ vec![2],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    let out = finalize(
        &tc,
        MatchResult {
            last_device_node_id: tc.arena.node(root).id,
            best_match_node_id: tc.arena.node(n2).id,
            host_hit_length: 4,
            ..tc.empty_match_result()
        },
    );
    assert_eq!(out.host_hit_length, 4);
}

#[test]
fn finalize_walks_a_salted_chain_up_to_the_root() {
    let mut tc = core();
    let lora = tc.arena.root();
    let a = tc
        .arena
        .alloc_child(
            lora,
            /* key = */ vec![1, 11],
            /* priority = */ 0,
            Some("lora-1"),
        )
        .unwrap();
    let b = tc
        .arena
        .alloc_child(
            a,
            /* key = */ vec![2, 22, 222],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    tc.arena
        .set_host_value(a, FULL, Tensor::from_slice(&[0i64, 1]));
    tc.arena
        .set_host_value(b, FULL, Tensor::from_slice(&[0i64, 1, 2]));
    // The root is last_device_node_id; its own host value is never counted.
    set_value_no_check(
        &mut tc,
        lora,
        ValueSlotIdx::host(FULL),
        Tensor::from_slice(&[0i64, 1, 2, 3]),
    );
    let out = finalize(
        &tc,
        MatchResult {
            last_device_node_id: tc.arena.node(lora).id,
            best_match_node_id: tc.arena.node(b).id,
            host_hit_length: 0,
            ..tc.empty_match_result()
        },
    );
    assert_eq!(out.host_hit_length, 5);
}

#[test]
#[should_panic(expected = "hit root")]
fn finalize_panics_when_walk_hits_root_before_last_device() {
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
    // last_device_node_id is not an ancestor of best_match_node_id -> corrupt result.
    finalize(
        &tc,
        MatchResult {
            last_device_node_id: tc.arena.node(n1).id,
            best_match_node_id: tc.arena.node(root).id,
            host_hit_length: 0,
            ..tc.empty_match_result()
        },
    );
}

#[test]
fn match_validator_hicache_accepts_present_but_empty_host_value() {
    let mut tc = core();
    let root = tc.arena.root();
    let host = tc
        .arena
        .alloc_child(
            root,
            /* key = */ vec![1],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    let empty: [i64; 0] = [];
    set_value_no_check(
        &mut tc,
        host,
        ValueSlotIdx::host(FULL),
        Tensor::from_slice(&empty),
    );
    // A present-but-empty host value is backuped (Python `host_value is not None`).
    let mut hicache = <FullComponent as TreeComponent<Vec<i64>>>::create_match_validator(
        &FullComponent,
        &tc,
        false,
    );
    let mut device_only = <FullComponent as TreeComponent<Vec<i64>>>::create_match_validator(
        &FullComponent,
        &tc,
        true,
    );
    assert!(hicache(&tc, host));
    assert!(!device_only(&tc, host));
}

#[test]
#[should_panic(expected = "out of bounds")]
fn match_validator_panics_on_missing_node() {
    let tc = core();
    let mut validator = <FullComponent as TreeComponent<Vec<i64>>>::create_match_validator(
        &FullComponent,
        &tc,
        true,
    );
    validator(&tc, NodeIdx_(999));
}

#[test]
fn inspect_finalize_rejects_missing_match_nodes() {
    let tc = core();
    let root = tc.arena.root();
    let root_id = tc.arena.node(root).id;
    let params = MatchPrefixParams {
        key: &Vec::new(),
        namespace: Default::default(),
    };
    let result = tc.inspect_finalize_component_match_result(
        FULL,
        MatchResult {
            last_device_node_id: root_id,
            last_host_node_id: root_id,
            best_match_node_id: 999,
            host_hit_length: 0,
            ..tc.empty_match_result()
        },
        &params,
        &[],
        0,
    );
    assert!(matches!(result, Err(NodeAccessError { node_id: 999 })));

    let result = tc.inspect_finalize_component_match_result(
        FULL,
        MatchResult {
            last_device_node_id: 998,
            last_host_node_id: root_id,
            best_match_node_id: root_id,
            host_hit_length: 0,
            ..tc.empty_match_result()
        },
        &params,
        &[],
        0,
    );
    assert!(matches!(result, Err(NodeAccessError { node_id: 998 })));

    let result = tc.inspect_finalize_component_match_result(
        FULL,
        MatchResult {
            last_device_node_id: root_id,
            last_host_node_id: 997,
            best_match_node_id: root_id,
            host_hit_length: 0,
            ..tc.empty_match_result()
        },
        &params,
        &[],
        0,
    );
    assert!(matches!(result, Err(NodeAccessError { node_id: 997 })));

    assert!(
        tc.inspect_finalize_component_match_result(FULL, tc.empty_match_result(), &params, &[], 0,)
            .is_ok()
    );
}

#[test]
fn finalize_empty_walk_when_best_equals_last_device() {
    let (tc, _n1, n3) = host_hit_chain();
    // best_match_node_id == last_device_node_id -> no hops -> unchanged.
    let out = finalize(
        &tc,
        MatchResult {
            last_device_node_id: tc.arena.node(n3).id,
            best_match_node_id: tc.arena.node(n3).id,
            host_hit_length: 2,
            ..tc.empty_match_result()
        },
    );
    assert_eq!(out.host_hit_length, 2);
}

#[test]
fn finalize_excludes_last_device_nodes_own_host_value() {
    // root -> n1 -> n2 -> n3, host on all three; last_device=n2 counts only n3.
    let mut tc = core();
    let root = tc.arena.root();
    let n1 = tc
        .arena
        .alloc_child(
            root,
            /* key = */ vec![1, 11, 111, 1111],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    let n2 = tc
        .arena
        .alloc_child(
            n1,
            /* key = */ vec![2, 22],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    let n3 = tc
        .arena
        .alloc_child(
            n2,
            /* key = */ vec![3, 33, 333],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    tc.arena
        .set_host_value(n1, FULL, Tensor::from_slice(&[0i64, 1, 2, 3]));
    tc.arena
        .set_host_value(n2, FULL, Tensor::from_slice(&[0i64, 1]));
    tc.arena
        .set_host_value(n3, FULL, Tensor::from_slice(&[0i64, 1, 2]));
    let out = finalize(
        &tc,
        MatchResult {
            last_device_node_id: tc.arena.node(n2).id,
            best_match_node_id: tc.arena.node(n3).id,
            host_hit_length: 0,
            ..tc.empty_match_result()
        },
    );
    assert_eq!(out.host_hit_length, 3);
}

#[test]
fn finalize_skips_nodes_without_host_value() {
    // root -> n1 -> n2 -> n3, host only on n1 and n3; a value-less n2 contributes 0.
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
    let n2 = tc
        .arena
        .alloc_child(
            n1,
            /* key = */ vec![2],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    let n3 = tc
        .arena
        .alloc_child(
            n2,
            /* key = */ vec![3, 33, 333],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    tc.arena
        .set_host_value(n1, FULL, Tensor::from_slice(&[0i64]));
    tc.arena
        .set_host_value(n3, FULL, Tensor::from_slice(&[0i64, 1, 2]));
    let out = finalize(
        &tc,
        MatchResult {
            last_device_node_id: tc.arena.node(root).id,
            best_match_node_id: tc.arena.node(n3).id,
            host_hit_length: 0,
            ..tc.empty_match_result()
        },
    );
    assert_eq!(out.host_hit_length, 4);
}

// Test-only split setup: root -> parent (key len 2) -> child, as _split_node leaves them.
fn nodes(tc: &mut UnifiedTreeCore<Vec<i64>>) -> (NodeIdx_, NodeIdx_) {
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
    (parent, child)
}

#[test]
fn redistribute_copies_device_lock_ref_to_new_parent() {
    let mut tc = core();
    let (parent, child) = nodes(&mut tc);
    tc.arena
        .node_mut(child)
        .set_lock_ref_(ValueSlotIdx::device(FULL), 3);
    FullComponent.redistribute_on_node_split(&mut tc, parent, child);
    assert_eq!(tc.arena.device_lock_ref(parent, FULL), 3);
    assert_eq!(tc.arena.device_lock_ref(child, FULL), 3);
}

#[test]
fn redistribute_splits_device_value() {
    let mut tc = core();
    let (parent, child) = nodes(&mut tc);
    let original = Tensor::from_slice(&[10i64, 11, 12]);
    // Mid-split state: the child's key is already trimmed, its value not yet split.
    set_value_no_check(&mut tc, child, ValueSlotIdx::device(FULL), original.copy());
    FullComponent.redistribute_on_node_split(&mut tc, parent, child);
    let parent_node = tc.arena.node(parent);
    assert!(
        parent_node
            .device_value(FULL)
            .equal(&original.narrow(0, 0, 2))
    );
    let child_node = tc.arena.node(child);
    assert!(
        child_node
            .device_value(FULL)
            .equal(&original.narrow(0, 2, 1))
    );
}

#[test]
fn redistribute_splits_host_value() {
    let mut tc = core();
    let (parent, child) = nodes(&mut tc);
    let original = Tensor::from_slice(&[20i64, 21, 22]);
    set_value_no_check(&mut tc, child, ValueSlotIdx::host(FULL), original.copy());
    FullComponent.redistribute_on_node_split(&mut tc, parent, child);
    let parent_node = tc.arena.node(parent);
    assert!(
        parent_node
            .host_value(FULL)
            .equal(&original.narrow(0, 0, 2))
    );
    let child_node = tc.arena.node(child);
    assert!(child_node.host_value(FULL).equal(&original.narrow(0, 2, 1)));
}

#[test]
fn redistribute_splits_device_value_with_bigram_key() {
    let mut tc: UnifiedTreeCore<Vec<(i64, i64)>> =
        UnifiedTreeCore::new(CacheInitParams::default(), vec![FULL]);
    let root = tc.arena.root();
    let parent = tc
        .arena
        .alloc_child(
            root,
            /* key = */ vec![(1, 2), (3, 4)],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    let child = tc
        .arena
        .alloc_child(
            parent,
            /* key = */ vec![(5, 6)],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    // One value row per atom: a 2-atom bigram parent key takes 2 rows.
    let original = Tensor::from_slice(&[10i64, 11, 12]);
    // Mid-split state: the child's key is already trimmed, its value not yet split.
    set_value_no_check(&mut tc, child, ValueSlotIdx::device(FULL), original.copy());
    FullComponent.redistribute_on_node_split(&mut tc, parent, child);
    let parent_node = tc.arena.node(parent);
    assert!(
        parent_node
            .device_value(FULL)
            .equal(&original.narrow(0, 0, 2))
    );
    let child_node = tc.arena.node(child);
    assert!(
        child_node
            .device_value(FULL)
            .equal(&original.narrow(0, 2, 1))
    );
}

#[test]
fn redistribute_leaves_tombstoned_child_values_none() {
    let mut tc = core();
    let (parent, child) = nodes(&mut tc);
    FullComponent.redistribute_on_node_split(&mut tc, parent, child);
    let parent_node = tc.arena.node(parent);
    assert!(!parent_node.has_device_value(FULL));
    assert!(!parent_node.has_host_value(FULL));
    assert_eq!(parent_node.device_lock_ref(FULL), 0);
    let child_node = tc.arena.node(child);
    assert!(!child_node.has_device_value(FULL));
    assert!(!child_node.has_host_value(FULL));
}

#[test]
fn redistribute_device_only_child_leaves_host_none() {
    let mut tc = core();
    let (parent, child) = nodes(&mut tc);
    set_value_no_check(
        &mut tc,
        child,
        ValueSlotIdx::device(FULL),
        Tensor::from_slice(&[10i64, 11, 12]),
    );
    FullComponent.redistribute_on_node_split(&mut tc, parent, child);
    let parent_node = tc.arena.node(parent);
    assert!(parent_node.has_device_value(FULL));
    assert!(!parent_node.has_host_value(FULL));
    let child_node = tc.arena.node(child);
    assert!(!child_node.has_host_value(FULL));
}

#[test]
fn redistribute_halves_do_not_alias_source() {
    let mut tc = core();
    let (parent, child) = nodes(&mut tc);
    let mut source = Tensor::from_slice(&[10i64, 11, 12]);
    let expected = source.copy();
    set_value_no_check(
        &mut tc,
        child,
        ValueSlotIdx::device(FULL),
        source.shallow_clone(),
    );
    FullComponent.redistribute_on_node_split(&mut tc, parent, child);
    // Writing through the source storage must not leak into either half.
    let _ = source.fill_(99);
    let parent_node = tc.arena.node(parent);
    assert!(
        parent_node
            .device_value(FULL)
            .equal(&expected.narrow(0, 0, 2))
    );
    let child_node = tc.arena.node(child);
    assert!(
        child_node
            .device_value(FULL)
            .equal(&expected.narrow(0, 2, 1))
    );
}

#[test]
fn redistribute_preserves_preexisting_parent_slot_value() {
    let mut tc = core();
    let (parent, child) = nodes(&mut tc);
    let sentinel = Tensor::from_slice(&[7i64, 8]);
    tc.arena.set_device_value(parent, FULL, sentinel.copy());
    // Child has no device value: the parent's existing slot must be left untouched.
    FullComponent.redistribute_on_node_split(&mut tc, parent, child);
    let parent_node = tc.arena.node(parent);
    assert!(parent_node.device_value(FULL).equal(&sentinel));
}

#[test]
fn redistribute_copies_host_lock_ref() {
    let mut tc = core();
    let (parent, child) = nodes(&mut tc);
    tc.arena
        .node_mut(child)
        .set_lock_ref_(ValueSlotIdx::host(FULL), 5);
    FullComponent.redistribute_on_node_split(&mut tc, parent, child);
    assert_eq!(tc.arena.host_lock_ref(parent, FULL), 5);
}

#[test]
#[should_panic(expected = "out of bounds")]
fn redistribute_panics_on_missing_new_parent() {
    let mut tc = core();
    let (_parent, child) = nodes(&mut tc);
    FullComponent.redistribute_on_node_split(&mut tc, NodeIdx_(999), child);
}

#[test]
fn evict_device_pushes_value_and_decrements_size() {
    let mut tc = core();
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
    let original = Tensor::from_slice(&[10i64, 11, 12]);
    tc.arena.set_device_value(node, FULL, original.copy());
    tc.component_state_mut(FULL).evictable_size = 5;
    let mut device_frees = HashMap::new();
    let mut host_frees = HashMap::new();
    let (freed, host_freed) = FullComponent.evict_component(
        &mut tc,
        node,
        &mut device_frees,
        &mut host_frees,
        &mut Vec::new(),
        EvictLayer::Device,
    );
    assert_eq!(freed, 3);
    assert_eq!(host_freed, 0);
    assert_eq!(tc.evictable_size_(FULL), 2);
    let pushed = &device_frees[&FULL];
    assert_eq!(pushed.len(), 1);
    assert!(pushed[0].equal(&original));
    // The device value is NOT tombstoned here (deferred to the cascade).
    assert!(tc.arena.has_device_value(node, FULL));
}

#[test]
fn evict_device_on_valueless_node_is_noop() {
    let mut tc = core();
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
    tc.component_state_mut(FULL).evictable_size = 5;
    let mut device_frees = HashMap::new();
    let mut host_frees = HashMap::new();
    let (freed, host_freed) = FullComponent.evict_component(
        &mut tc,
        node,
        &mut device_frees,
        &mut host_frees,
        &mut Vec::new(),
        EvictLayer::Device,
    );
    assert_eq!(freed, 0);
    assert_eq!(host_freed, 0);
    assert_eq!(tc.evictable_size_(FULL), 5);
    assert!(!device_frees.contains_key(&FULL));
}

#[test]
fn evict_device_pushes_a_present_but_empty_value() {
    let mut tc = core();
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
    let empty: [i64; 0] = [];
    set_value_no_check(
        &mut tc,
        node,
        ValueSlotIdx::device(FULL),
        Tensor::from_slice(&empty),
    );
    let mut device_frees = HashMap::new();
    let mut host_frees = HashMap::new();
    let (freed, _) = FullComponent.evict_component(
        &mut tc,
        node,
        &mut device_frees,
        &mut host_frees,
        &mut Vec::new(),
        EvictLayer::Device,
    );
    assert_eq!(freed, 0);
    assert_eq!(device_frees[&FULL].len(), 1);
}

#[test]
fn evict_host_pushes_host_value_and_tombstones() {
    let mut tc = core();
    let root = tc.arena.root();
    let node = tc
        .arena
        .alloc_child(
            root,
            /* key = */ vec![1, 2],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    let host_original = Tensor::from_slice(&[20i64, 21]);
    tc.arena
        .set_device_value(node, FULL, Tensor::from_slice(&[10i64, 11]));
    tc.arena.set_host_value(node, FULL, host_original.copy());
    tc.component_state_mut(FULL).evictable_size = 5;
    let mut device_frees = HashMap::new();
    let mut host_frees = HashMap::new();
    let (freed, host_freed) = FullComponent.evict_component(
        &mut tc,
        node,
        &mut device_frees,
        &mut host_frees,
        &mut Vec::new(),
        EvictLayer::Host,
    );
    assert_eq!(freed, 0);
    assert_eq!(host_freed, 2);
    let pushed = &host_frees[&FULL];
    assert_eq!(pushed.len(), 1);
    assert!(pushed[0].equal(&host_original));
    // Host is tombstoned; device data and the evictable counter are untouched.
    let node_ref = tc.arena.node(node);
    assert!(!node_ref.has_host_value(FULL));
    assert!(node_ref.has_device_value(FULL));
    assert!(device_frees.is_empty());
    assert_eq!(tc.evictable_size_(FULL), 5);
}

#[test]
fn evict_host_on_node_without_host_value_is_noop() {
    let mut tc = core();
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
    let mut device_frees = HashMap::new();
    let mut host_frees = HashMap::new();
    let (freed, host_freed) = FullComponent.evict_component(
        &mut tc,
        node,
        &mut device_frees,
        &mut host_frees,
        &mut Vec::new(),
        EvictLayer::Host,
    );
    assert_eq!(freed, 0);
    assert_eq!(host_freed, 0);
    assert!(host_frees.is_empty());
}

#[test]
fn evict_host_pushes_a_present_but_empty_host_value() {
    let mut tc = core();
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
    let empty: [i64; 0] = [];
    set_value_no_check(
        &mut tc,
        node,
        ValueSlotIdx::host(FULL),
        Tensor::from_slice(&empty),
    );
    let mut device_frees = HashMap::new();
    let mut host_frees = HashMap::new();
    let (_, host_freed) = FullComponent.evict_component(
        &mut tc,
        node,
        &mut device_frees,
        &mut host_frees,
        &mut Vec::new(),
        EvictLayer::Host,
    );
    assert_eq!(host_freed, 0);
    assert_eq!(host_frees[&FULL].len(), 1);
    assert!(!tc.arena.has_host_value(node, FULL));
}

#[test]
fn evict_host_accumulates_into_shared_host_frees() {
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
    let b = tc
        .arena
        .alloc_child(
            root,
            /* key = */ vec![2],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    let host_a = Tensor::from_slice(&[20i64, 21]);
    let host_b = Tensor::from_slice(&[30i64]);
    tc.arena.set_host_value(a, FULL, host_a.copy());
    tc.arena.set_host_value(b, FULL, host_b.copy());
    let mut device_frees = HashMap::new();
    let mut host_frees = HashMap::new();
    let freed_a = FullComponent.evict_component(
        &mut tc,
        a,
        &mut device_frees,
        &mut host_frees,
        &mut Vec::new(),
        EvictLayer::Host,
    );
    let freed_b = FullComponent.evict_component(
        &mut tc,
        b,
        &mut device_frees,
        &mut host_frees,
        &mut Vec::new(),
        EvictLayer::Host,
    );
    assert_eq!(freed_a, (0, 2));
    assert_eq!(freed_b, (0, 1));
    let pushed = &host_frees[&FULL];
    assert_eq!(pushed.len(), 2);
    assert!(pushed[0].equal(&host_a));
    assert!(pushed[1].equal(&host_b));
}

#[test]
fn evict_device_leaves_host_value_untouched() {
    let mut tc = core();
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
    tc.arena
        .set_device_value(node, FULL, Tensor::from_slice(&[10i64]));
    tc.arena
        .set_host_value(node, FULL, Tensor::from_slice(&[20i64]));
    tc.component_state_mut(FULL).evictable_size = 1;
    let mut device_frees = HashMap::new();
    let mut host_frees = HashMap::new();
    let (freed, host_freed) = FullComponent.evict_component(
        &mut tc,
        node,
        &mut device_frees,
        &mut host_frees,
        &mut Vec::new(),
        EvictLayer::Device,
    );
    assert_eq!(freed, 1);
    assert_eq!(host_freed, 0);
    assert!(host_frees.is_empty());
    assert!(tc.arena.has_host_value(node, FULL));
}

#[test]
fn evict_all_frees_both_layers() {
    let mut tc = core();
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
    let device_original = Tensor::from_slice(&[10i64, 11, 12]);
    let host_original = Tensor::from_slice(&[20i64, 21, 22]);
    tc.arena
        .set_device_value(node, FULL, device_original.copy());
    tc.arena.set_host_value(node, FULL, host_original.copy());
    tc.component_state_mut(FULL).evictable_size = 3;
    let mut device_frees = HashMap::new();
    let mut host_frees = HashMap::new();
    let (freed, host_freed) = FullComponent.evict_component(
        &mut tc,
        node,
        &mut device_frees,
        &mut host_frees,
        &mut Vec::new(),
        EvictLayer::All,
    );
    assert_eq!(freed, 3);
    assert_eq!(host_freed, 3);
    assert!(device_frees[&FULL][0].equal(&device_original));
    assert!(host_frees[&FULL][0].equal(&host_original));
    // Device stays for the cascade to tombstone; host is tombstoned inline.
    let node_ref = tc.arena.node(node);
    assert!(node_ref.has_device_value(FULL));
    assert!(!node_ref.has_host_value(FULL));
    assert_eq!(tc.evictable_size_(FULL), 0);
}

#[test]
fn evict_device_accumulates_into_shared_device_frees() {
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
    let b = tc
        .arena
        .alloc_child(
            root,
            /* key = */ vec![2],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    let value_a = Tensor::from_slice(&[10i64, 11]);
    let value_b = Tensor::from_slice(&[20i64]);
    tc.arena.set_device_value(a, FULL, value_a.copy());
    tc.arena.set_device_value(b, FULL, value_b.copy());
    tc.component_state_mut(FULL).evictable_size = 3;
    let mut device_frees = HashMap::new();
    let mut host_frees = HashMap::new();
    FullComponent.evict_component(
        &mut tc,
        a,
        &mut device_frees,
        &mut host_frees,
        &mut Vec::new(),
        EvictLayer::Device,
    );
    FullComponent.evict_component(
        &mut tc,
        b,
        &mut device_frees,
        &mut host_frees,
        &mut Vec::new(),
        EvictLayer::Device,
    );
    let pushed = &device_frees[&FULL];
    assert_eq!(pushed.len(), 2);
    assert!(pushed[0].equal(&value_a));
    assert!(pushed[1].equal(&value_b));
    assert_eq!(tc.evictable_size_(FULL), 0);
}

#[test]
fn evict_device_pushed_entry_aliases_the_node_value() {
    let mut tc = core();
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
    tc.arena
        .set_device_value(node, FULL, Tensor::from_slice(&[10i64, 11, 12]));
    tc.component_state_mut(FULL).evictable_size = 3;
    let mut device_frees = HashMap::new();
    let mut host_frees = HashMap::new();
    FullComponent.evict_component(
        &mut tc,
        node,
        &mut device_frees,
        &mut host_frees,
        &mut Vec::new(),
        EvictLayer::Device,
    );
    // The pushed entry shares storage with the node's value (Python appends cd.value).
    let _ = device_frees.get_mut(&FULL).unwrap()[0].fill_(99);
    assert!(
        tc.arena
            .device_value(node, FULL)
            .equal(&Tensor::from_slice(&[99i64, 99, 99]))
    );
}

#[test]
#[should_panic(expected = "out of bounds")]
fn evict_panics_on_missing_node() {
    let mut tc = core();
    let mut device_frees = HashMap::new();
    let mut host_frees = HashMap::new();
    FullComponent.evict_component(
        &mut tc,
        NodeIdx_(999),
        &mut device_frees,
        &mut host_frees,
        &mut Vec::new(),
        EvictLayer::Device,
    );
}

#[test]
#[should_panic(expected = "evictable size underflow")]
fn evict_panics_when_size_would_underflow() {
    let mut tc = core();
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
    tc.arena
        .set_device_value(node, FULL, Tensor::from_slice(&[10i64, 11, 12]));
    // Counter still 0: evicting 3 tokens must fail loudly, not wrap.
    let mut device_frees = HashMap::new();
    let mut host_frees = HashMap::new();
    FullComponent.evict_component(
        &mut tc,
        node,
        &mut device_frees,
        &mut host_frees,
        &mut Vec::new(),
        EvictLayer::Device,
    );
}

#[test]
#[should_panic(expected = "EvictLayer::All")]
fn node_has_component_data_panics_on_all_layer() {
    let mut tc = core();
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
    crate::components::node_has_component_data(&tc.arena, node, FULL, EvictLayer::All);
}

#[test]
#[should_panic(expected = "out of bounds")]
fn node_has_component_data_panics_on_missing_node() {
    let tc = core();
    crate::components::node_has_component_data(&tc.arena, NodeIdx_(999), FULL, EvictLayer::Device);
}

// Chain root -> a (device-on, backuped) -> b (host-only) -> c (host-only).
fn load_back_chain(tc: &mut UnifiedTreeCore<Vec<i64>>) -> (NodeIdx_, NodeIdx_, NodeIdx_) {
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
        .set_device_value(a, FULL, Tensor::from_slice(&[10i64]));
    tc.arena
        .set_host_value(a, FULL, Tensor::from_slice(&[20i64]));
    let b = tc
        .arena
        .alloc_child(
            a,
            /* key = */ vec![2, 3],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    tc.arena
        .set_host_value(b, FULL, Tensor::from_slice(&[21i64, 22]));
    let c = tc
        .arena
        .alloc_child(
            b,
            /* key = */ vec![4],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    tc.arena
        .set_host_value(c, FULL, Tensor::from_slice(&[23i64]));
    (a, b, c)
}

#[test]
fn build_hicache_transfers_returns_none_for_non_load_back_phases() {
    let mut tc = core();
    let (a, _b, _c) = load_back_chain(&mut tc);
    for phase in [
        CacheTransferPhase::BackupHost,
        CacheTransferPhase::BackupStorage,
        CacheTransferPhase::Prefetch,
    ] {
        let transfers = FullComponent
            .build_hicache_transfers(
                &tc, a, phase, /* mamba_pool_idx = */ None, /* host_indices = */ None,
                /* token_ids = */ None, /* prefetch_tokens = */ 0,
                /* staging_tokens = */ 0, /* last_hash = */ None,
            )
            .unwrap();
        assert!(transfers.is_none());
    }
}

#[test]
fn load_back_build_collects_the_evicted_suffix_ancestors_first() {
    let mut tc = core();
    let (_a, b, c) = load_back_chain(&mut tc);
    let transfers = FullComponent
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
    assert_eq!(xfer.name, PoolName::Kv);
    // The walk stops at a's device value; b's host pages precede c's.
    assert!(
        xfer.host_indices
            .as_ref()
            .unwrap()
            .equal(&Tensor::from_slice(&[21i64, 22, 23]))
    );
    assert!(xfer.device_indices.is_none());
    assert_eq!(
        xfer.nodes_to_load,
        Some(vec![tc.arena.node(b).id, tc.arena.node(c).id])
    );
}

#[test]
fn load_back_build_returns_an_empty_cpu_transfer_for_a_device_backed_node() {
    let mut tc = core();
    let (a, _b, _c) = load_back_chain(&mut tc);
    let transfers = FullComponent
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
        .unwrap();
    let host_indices = transfers[0].host_indices.as_ref().unwrap();
    assert_eq!(host_indices.numel(), 0);
    assert_eq!(host_indices.kind(), Kind::Int64);
    assert_eq!(host_indices.device(), tch::Device::Cpu);
    assert_eq!(transfers[0].nodes_to_load, Some(vec![]));
}

#[test]
#[should_panic(expected = "value: Full/host slot has no value")]
fn load_back_build_panics_on_an_evicted_unbacked_node() {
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
    let _ = FullComponent.build_hicache_transfers(
        &tc,
        a,
        CacheTransferPhase::LoadBack,
        /* mamba_pool_idx = */ None,
        /* host_indices = */ None,
        /* token_ids = */ None,
        /* prefetch_tokens = */ 0,
        /* staging_tokens = */ 0,
        /* last_hash = */ None,
    );
}

#[test]
fn load_back_commit_attaches_device_slices_in_chain_order() {
    let mut tc = core();
    let (_a, b, c) = load_back_chain(&mut tc);
    let mut cache_actions = Vec::new();
    let transfer = PoolTransfer {
        name: PoolName::Kv,
        host_indices: Some(Tensor::from_slice(&[21i64, 22, 23])),
        device_indices: Some(Tensor::from_slice(&[50i64, 51, 52])),
        nodes_to_load: Some(vec![tc.arena.node(b).id, tc.arena.node(c).id]),
        ..Default::default()
    };
    FullComponent.commit_hicache_transfer(
        &mut tc,
        c,
        CacheTransferPhase::LoadBack,
        vec![transfer],
        &mut cache_actions,
        /* insert_result = */ None,
        /* pool_storage_result = */ None,
    );
    assert!(
        tc.arena
            .device_value(b, FULL)
            .equal(&Tensor::from_slice(&[50i64, 51]))
    );
    assert!(
        tc.arena
            .device_value(c, FULL)
            .equal(&Tensor::from_slice(&[52i64]))
    );
    assert_eq!(tc.full_evictable_size(), 3);
    assert!(cache_actions.is_empty());
    assert!(tc.evictable_device_leaves.contains(c));
    // b entered the D-leaf set while c was still evicted and the per-node update
    // never revisits it; the orchestrator's post-commit path re-lock corrects it.
    assert!(tc.evictable_device_leaves.contains(b));
}

/// Commit a load-back of `device_indices` onto the b->c chain (3 host tokens),
/// or onto no node at all.
fn commit_chain_load_back(device_indices: &[i64], load_chain: bool) {
    let mut tc = core();
    let (_a, b, c) = load_back_chain(&mut tc);
    let mut cache_actions = Vec::new();
    let transfer = PoolTransfer {
        name: PoolName::Kv,
        host_indices: Some(Tensor::from_slice(&[21i64, 22, 23])),
        device_indices: Some(Tensor::from_slice(device_indices)),
        nodes_to_load: Some(if load_chain {
            vec![tc.arena.node(b).id, tc.arena.node(c).id]
        } else {
            Vec::new()
        }),
        ..Default::default()
    };
    FullComponent.commit_hicache_transfer(
        &mut tc,
        c,
        CacheTransferPhase::LoadBack,
        vec![transfer],
        &mut cache_actions,
        /* insert_result = */ None,
        /* pool_storage_result = */ None,
    );
}

#[test]
#[should_panic(expected = "load-back filled 4 device slots for a chain of 3 host tokens")]
fn load_back_commit_rejects_device_indices_longer_than_the_chain() {
    commit_chain_load_back(&[50, 51, 52, 53], true);
}

#[test]
#[should_panic(expected = "load-back filled 2 device slots for a chain of 3 host tokens")]
fn load_back_commit_rejects_device_indices_shorter_than_the_chain() {
    commit_chain_load_back(&[50, 51], true);
}

#[test]
#[should_panic(expected = "load-back filled 1 device slots for a chain of 0 host tokens")]
fn load_back_commit_rejects_device_indices_without_a_chain() {
    commit_chain_load_back(&[50], false);
}

#[test]
fn load_back_commit_without_transfers_leaves_the_node_evicted() {
    let mut tc = core();
    let (_a, _b, c) = load_back_chain(&mut tc);
    let mut cache_actions = Vec::new();
    FullComponent.commit_hicache_transfer(
        &mut tc,
        c,
        CacheTransferPhase::LoadBack,
        vec![],
        &mut cache_actions,
        /* insert_result = */ None,
        /* pool_storage_result = */ None,
    );
    assert!(tc.arena.node(c).evicted());
    assert!(cache_actions.is_empty());
}

#[test]
fn load_back_commit_without_device_indices_leaves_the_node_evicted() {
    let mut tc = core();
    let (_a, b, c) = load_back_chain(&mut tc);
    let mut cache_actions = Vec::new();
    let transfer = PoolTransfer {
        name: PoolName::Kv,
        host_indices: Some(Tensor::from_slice(&[21i64, 22, 23])),
        nodes_to_load: Some(vec![tc.arena.node(b).id, tc.arena.node(c).id]),
        ..Default::default()
    };
    FullComponent.commit_hicache_transfer(
        &mut tc,
        c,
        CacheTransferPhase::LoadBack,
        vec![transfer],
        &mut cache_actions,
        /* insert_result = */ None,
        /* pool_storage_result = */ None,
    );
    assert!(tc.arena.node(b).evicted());
    assert!(tc.arena.node(c).evicted());
    assert_eq!(tc.full_evictable_size(), 0);
}

// Reference the current leaf-set contents and priority keys independently of
// the persistent heaps, including the original slot-index tie break.
fn scan_full_leaf(tc: &UnifiedTreeCore<Vec<i64>>, host: bool) -> Option<NodeIdx_> {
    let leaves = if host {
        &tc.evictable_host_leaves
    } else {
        &tc.evictable_device_leaves
    };
    leaves
        .iter()
        .min_by_key(|&idx| (tc.eviction_strategy.get_priority(tc.arena.node(idx)), idx))
}

fn policy_core(policy: &str) -> UnifiedTreeCore<Vec<i64>> {
    UnifiedTreeCore::new(
        CacheInitParams {
            eviction_policy: policy.to_owned(),
            enable_hicache: true,
            tlru_tail_budget: 2,
            ..Default::default()
        },
        vec![FULL],
    )
}

fn insert_host_path(tc: &mut UnifiedTreeCore<Vec<i64>>, key: &[i64]) -> NodeId {
    let root = tc.arena.node(tc.arena.root()).id;
    tc.insert_host(
        root,
        None,
        key.to_vec(),
        Tensor::from_slice(key),
        key.iter().map(|token| format!("h{token}")).collect(),
    )
    .unwrap()
    .inserted_host_node
    .unwrap()
}

// In write-through mode, a backed leaf must have backed ancestors before it
// can demote. Acknowledge the path's newly committed copies in root order.
fn back_up_path(tc: &mut UnifiedTreeCore<Vec<i64>>, mut idx: NodeIdx_) {
    let mut path = Vec::new();
    while let Some(parent) = tc.arena.node(idx).try_parent() {
        if !tc.arena.node(idx).backuped() {
            path.push(idx);
        }
        idx = parent;
    }
    for idx in path.into_iter().rev() {
        let node = tc.arena.node(idx);
        let handle = node.id;
        let host = node.device_value(FULL).copy();
        tc.commit_backup(handle, host, HashMap::new()).unwrap();
        tc.mark_write_through_pending(vec![handle], handle).unwrap();
        tc.finish_write_through(vec![handle], handle).unwrap();
    }
}

fn assert_next_device_leaf(tc: &mut UnifiedTreeCore<Vec<i64>>) -> Option<NodeId> {
    let expected = scan_full_leaf(tc, false).map(|idx| tc.arena.node(idx).id);
    let (actual, _) = tc.evict_device_next_node(FULL, &tracker());
    assert_eq!(actual, expected);
    actual
}

fn evict_one_host_leaf_by_scan(tc: &mut UnifiedTreeCore<Vec<i64>>) {
    let expected = scan_full_leaf(tc, true);
    let victim = expected.map(|idx| {
        let node = tc.arena.node(idx);
        (node.id, node.host_value_len(FULL))
    });
    let step = tc.drive_host_eviction(FULL, 1);
    if let Some((id, len)) = victim {
        assert_eq!(step.tracker[&FULL], len);
        assert!(tc.arena.resolve(id).is_err(), "expected host victim {id}");
    } else {
        assert_eq!(step.tracker[&FULL], 0);
    }
}

#[test]
fn persistent_full_heaps_match_fresh_leaf_scans_for_all_policies() {
    for policy in [
        "lru", "lfu", "fifo", "mru", "filo", "priority", "slru", "tlru",
    ] {
        let mut tc = policy_core(policy);
        for branch in 1..=8 {
            let key = vec![branch, 10, 11, 12];
            insert_with_priority(&mut tc, &key, &key, branch % 3);
            insert_host_path(&mut tc, &[100 + branch, 10, 11, 12]);
        }

        // Deterministic pseudo-random choices without adding dependencies.
        let mut state = 0x1234_5678_9abc_def0u64;
        for turn in 0..480 {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            let branch = 1 + ((state >> 32) % 8) as i64;
            let variant = ((state >> 40) % 3) as i64;
            let len = 1 + ((state >> 48) % 4) as usize;
            let mut key = vec![branch, 10 + variant, 11, 12];
            key.truncate(len);
            match (state >> 56) % 9 {
                0 | 1 => insert_with_priority(&mut tc, &key, &key, variant),
                2 => {
                    key[0] += 100;
                    insert_host_path(&mut tc, &key);
                }
                3 => {
                    if state & 1 != 0 {
                        key[0] += 100;
                    }
                    tc.match_prefix(&match_params(&key));
                }
                4 => {
                    if let Some(idx) = scan_full_leaf(&tc, false) {
                        let handle = tc.arena.node(idx).id;
                        let receipt = tc.inc_lock_ref(handle, ComponentSet::EMPTY).unwrap();
                        tc.evict_device_start(FULL, 1);
                        let _ = assert_next_device_leaf(&mut tc);
                        tc.evict_device_end(FULL);
                        tc.dec_lock_ref(handle, &dec_params(receipt), false).unwrap();
                    }
                }
                5 => {
                    if let Some(idx) = scan_full_leaf(&tc, true) {
                        let handle = tc.arena.node(idx).id;
                        let receipt = tc.inc_host_lock_ref(handle).unwrap();
                        evict_one_host_leaf_by_scan(&mut tc);
                        tc.dec_host_lock_ref(handle, &dec_params(receipt)).unwrap();
                    }
                }
                6 | 7 => {
                    // Exercise readmission of parents within a walk as well
                    // as heap reuse on the next walk.
                    tc.evict_device_start(FULL, 100);
                    for _ in 0..2 {
                        let Some(handle) = assert_next_device_leaf(&mut tc) else {
                            break;
                        };
                        if state & 2 != 0 {
                            let idx = tc.arena.resolve(handle).unwrap();
                            back_up_path(&mut tc, idx);
                        }
                        let (backup, step) = tc.evict_device_leaf(handle, false).unwrap();
                        assert!(backup.is_none() && step.tracker[&FULL] > 0);
                    }
                    tc.evict_device_end(FULL);
                }
                _ => evict_one_host_leaf_by_scan(&mut tc),
            }
            if let Err(error) = tc.try_sanity_check(&[], &[]) {
                panic!("{policy}, turn {turn}: {error}");
            }
        }

        // Drain both tiers to catch any candidate that disappeared from its
        // heap without leaving the corresponding leaf set.
        tc.evict_device_start(FULL, usize::MAX);
        while let Some(handle) = assert_next_device_leaf(&mut tc) {
            tc.evict_device_leaf(handle, false).unwrap();
        }
        tc.evict_device_end(FULL);
        while !tc.evictable_host_leaves.is_empty() {
            evict_one_host_leaf_by_scan(&mut tc);
        }
        assert_eq!(tc.arena.len(), 1, "{policy}");
    }
}

#[test]
fn full_match_refresh_only_pushes_for_mru() {
    for policy in [
        "lru", "lfu", "fifo", "mru", "filo", "priority", "slru", "tlru",
    ] {
        let mut tc = policy_core(policy);
        insert(&mut tc, &vec![1, 2], &[1, 2]);
        insert(&mut tc, &vec![3, 4], &[3, 4]);
        insert_host_path(&mut tc, &[5, 6]);
        insert_host_path(&mut tc, &[7, 8]);
        let before_device = tc.full_evict_device_heap.len();
        let before_host = tc.full_evict_host_heap.len();
        tc.match_prefix(&match_params(&vec![1, 2]));
        tc.match_prefix(&match_params(&vec![5, 6]));
        let added = (policy == "mru") as usize;
        assert_eq!(
            tc.full_evict_device_heap.len(),
            before_device + added,
            "{policy}"
        );
        assert_eq!(
            tc.full_evict_host_heap.len(),
            before_host + added,
            "{policy}"
        );
        tc.evict_device_start(FULL, 1);
        let _ = assert_next_device_leaf(&mut tc);
        tc.evict_device_end(FULL);
        evict_one_host_leaf_by_scan(&mut tc);
    }
}

#[test]
fn tlru_split_refreshes_a_leaf_that_becomes_tail_safe_in_either_tier() {
    for host in [false, true] {
        let mut tc = policy_core("tlru");
        // Both candidates are initially unsafe. Splitting the newer one
        // makes its two-token suffix safe and therefore the first victim.
        let key = vec![1, 2, 3, 4];
        let sibling = vec![5, 6, 7, 8];
        let suffix = if host {
            insert_host_path(&mut tc, &sibling);
            insert_host_path(&mut tc, &key)
        } else {
            insert(&mut tc, &sibling, &sibling);
            insert(&mut tc, &key, &key);
            tc.match_prefix(&match_params(&key)).best_match_node_id
        };
        let idx = tc.arena.resolve(suffix).unwrap();
        assert_eq!(
            tc.eviction_strategy.get_priority(tc.arena.node(idx)).0,
            0
        );
        tc.match_prefix(&match_params(&vec![1, 2]));
        assert_eq!(
            tc.eviction_strategy.get_priority(tc.arena.node(idx)).0,
            -1
        );
        assert_eq!(scan_full_leaf(&tc, host), Some(idx));
        if host {
            evict_one_host_leaf_by_scan(&mut tc);
            assert!(tc.arena.resolve(suffix).is_err());
        } else {
            tc.evict_device_start(FULL, 1);
            assert_eq!(assert_next_device_leaf(&mut tc), Some(suffix));
            tc.evict_device_end(FULL);
        }
    }
}

#[test]
fn full_device_walk_restores_an_unconsumed_candidate() {
    let mut tc = core();
    let (_, b, _) = evict_walk_setup(&mut tc);
    let expected = Some(tc.arena.node(b).id);
    tc.evict_device_start(FULL, 1);
    assert_eq!(tc.evict_device_next_node(FULL, &tracker()).0, expected);
    // Advancing without consuming the returned candidate must also restore it.
    assert_eq!(tc.evict_device_next_node(FULL, &tracker()).0, expected);
    tc.evict_device_end(FULL);
    assert_eq!(tc.full_evict_device_heap.len(), 3);
    insert_host_path(&mut tc, &[100]);
    tc.evict_device_start(FULL, 1);
    assert_eq!(tc.evict_device_next_node(FULL, &tracker()).0, expected);
    assert!(tc.evict_device_last_returned.is_some());
    assert!(!tc.full_evict_host_heap.is_empty());
    tc.reset();
    assert!(tc.full_evict_device_heap.is_empty());
    assert!(tc.full_evict_host_heap.is_empty());
    assert!(tc.evict_device_last_returned.is_none());
}

#[test]
fn full_eviction_heaps_discard_stale_entries_for_recycled_slots() {
    for host in [false, true] {
        let mut tc = core();
        let root = tc.arena.root();
        let seed = |tc: &mut UnifiedTreeCore<Vec<i64>>, token: i64| {
            if host {
                let id = insert_host_path(tc, &[token]);
                tc.arena.resolve(id).unwrap()
            } else {
                tc.add_new_node_(
                    root,
                    vec![token],
                    &Tensor::from_slice(&[token]),
                    0,
                    None,
                )
            }
        };
        let oldest = seed(&mut tc, 1);
        let old = seed(&mut tc, 2);
        let middle = seed(&mut tc, 3);
        let old_id = tc.arena.node(old).id;
        // Delete old out of heap order, leaving its entry behind the oldest.
        if host {
            tc.evict_host_leaf_(
                old,
                &mut tracker(),
                &mut frees(),
                &mut frees(),
                &mut Vec::new(),
            );
        } else {
            tc.evict_device_leaf(old_id, false).unwrap();
        }
        let fresh = seed(&mut tc, 4);
        let fresh_id = tc.arena.node(fresh).id;
        assert_eq!(fresh, old);
        assert_ne!(fresh_id, old_id);
        let heap = if host {
            &tc.full_evict_host_heap
        } else {
            &tc.full_evict_device_heap
        };
        assert!(
            heap.iter()
                .any(|&Reverse((_, idx, id))| idx == old && id == old_id)
        );
        // The recycled slot's stale entry must be skipped rather than
        // re-keyed into an extra entry for the new identity.
        for victim in [oldest, middle] {
            let id = tc.arena.node(victim).id;
            if host {
                evict_one_host_leaf_by_scan(&mut tc);
                assert!(tc.arena.resolve(id).is_err());
            } else {
                tc.evict_device_start(FULL, 1);
                assert_eq!(assert_next_device_leaf(&mut tc), Some(id));
                tc.evict_device_leaf(id, false).unwrap();
                tc.evict_device_end(FULL);
            }
        }
        let heap = if host {
            &tc.full_evict_host_heap
        } else {
            &tc.full_evict_device_heap
        };
        assert_eq!(heap.len(), 1);
        let &Reverse((_, idx, id)) = heap.peek().unwrap();
        assert_eq!((idx, id), (fresh, fresh_id));
        if host {
            evict_one_host_leaf_by_scan(&mut tc);
        } else {
            tc.evict_device_start(FULL, 1);
            assert_eq!(assert_next_device_leaf(&mut tc), Some(fresh_id));
            tc.evict_device_leaf(fresh_id, false).unwrap();
            tc.evict_device_end(FULL);
        }
        assert_eq!(tc.arena.len(), 1);
    }
}

#[test]
fn full_heap_compaction_bounds_stale_entries_at_eviction_boundaries() {
    let mut tc = policy_core("lru");
    insert(&mut tc, &vec![1], &[1]);
    insert_host_path(&mut tc, &[2]);
    for round in 0..3 {
        let device_key = vec![10 + round];
        let host_key = vec![20 + round];
        insert(&mut tc, &device_key, &device_key);
        let host = insert_host_path(&mut tc, &host_key);
        let device = tc.match_prefix(&match_params(&device_key)).best_match_node_id;

        // The older member of each tier keeps later duplicates buried.
        for _ in 0..400 {
            let receipt = tc.inc_lock_ref(device, ComponentSet::EMPTY).unwrap();
            tc.match_prefix(&match_params(&device_key));
            tc.dec_lock_ref(device, &dec_params(receipt), false).unwrap();
            let receipt = tc.inc_host_lock_ref(host).unwrap();
            tc.match_prefix(&match_params(&host_key));
            tc.dec_host_lock_ref(host, &dec_params(receipt)).unwrap();
        }
        assert!(tc.full_evict_device_heap.len() > 256);
        assert!(tc.full_evict_host_heap.len() > 256);
        tc.evict_device_start(FULL, 1);
        assert_eq!(
            tc.full_evict_device_heap.len(),
            tc.evictable_device_leaves.len()
        );
        let victim = assert_next_device_leaf(&mut tc).unwrap();
        tc.evict_device_leaf(victim, false).unwrap();
        tc.evict_device_end(FULL);
        evict_one_host_leaf_by_scan(&mut tc);
        assert_eq!(tc.full_evict_device_heap.len(), 1);
        assert_eq!(tc.full_evict_host_heap.len(), 1);
        tc.sanity_check(&[], &[]);
    }
}

#[test]
fn full_heap_admission_prunes_at_most_eight_dead_entries() {
    let mut tc = core();
    insert(&mut tc, &vec![1], &[1]);
    let device = tc.match_prefix(&match_params(&vec![1])).best_match_node_id;
    let host = insert_host_path(&mut tc, &[2]);

    // Re-admission produces duplicate entries while the leaf stays allocated.
    for _ in 0..16 {
        let receipt = tc.inc_lock_ref(device, ComponentSet::EMPTY).unwrap();
        tc.dec_lock_ref(device, &dec_params(receipt), false).unwrap();
        let receipt = tc.inc_host_lock_ref(host).unwrap();
        tc.dec_host_lock_ref(host, &dec_params(receipt)).unwrap();
    }
    let device_count = tc.full_evict_device_heap.len();
    let host_count = tc.full_evict_host_heap.len();
    assert!(device_count > 8 && host_count > 8);

    // Direct eviction leaves every heap entry stale. The next admission
    // recycles the arena slot and can remove only eight old entries.
    tc.evict_device_leaf(device, false).unwrap();
    let idx = tc.arena.resolve(host).unwrap();
    tc.evict_host_leaf_(
        idx,
        &mut tracker(),
        &mut frees(),
        &mut frees(),
        &mut Vec::new(),
    );
    insert(&mut tc, &vec![3], &[3]);
    insert_host_path(&mut tc, &[4]);
    assert_eq!(tc.full_evict_device_heap.len(), device_count - 8 + 1);
    assert_eq!(tc.full_evict_host_heap.len(), host_count - 8 + 1);

    tc.evict_device_start(FULL, 1);
    let candidate = assert_next_device_leaf(&mut tc).unwrap();
    tc.evict_device_leaf(candidate, false).unwrap();
    tc.evict_device_end(FULL);
    evict_one_host_leaf_by_scan(&mut tc);
    assert_eq!(tc.arena.len(), 1);
}
