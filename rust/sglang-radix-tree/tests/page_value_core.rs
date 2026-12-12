use std::collections::HashMap;

use sglang_radix_tree::{
    BackupKV, CacheInitParams, ComponentSet, DecLockRefParams, FULL, IncLockRefResult,
    InsertParams, InsertResult, KeyNamespaceRef, MAMBA, MatchPrefixParams, PageValue, RadixValue,
    SWA, TreeCoreRuntimeError, UnifiedTreeCore,
};

type TestCore = UnifiedTreeCore<Vec<i64>, PageValue<u32>>;

fn core(eviction_policy: &str) -> TestCore {
    TestCore::new(
        CacheInitParams {
            eviction_policy: eviction_policy.to_string(),
            ..Default::default()
        },
        vec![FULL],
    )
}

fn insert(core: &mut TestCore, key: &[i64], values: &[u32]) -> InsertResult {
    core.insert(&InsertParams {
        rotation_base: None,
        key: &key.to_vec(),
        namespace: KeyNamespaceRef::default(),
        session_id: None,
        swa_branching_seqlen: None,
        value: PageValue::from_vec(values.to_vec()),
        prev_prefix_len: 0,
        swa_evicted_seqlen: 0,
        mamba_value: None,
        mamba_host_value: None,
        allow_missing_mamba: false,
        inserted_len: 0,
        priority: 0,
        track_adopted_ranges: false,
    })
}

/// Replay an acquire's receipt on release, as the cache controller does.
fn release_params(receipt: &IncLockRefResult) -> DecLockRefParams {
    receipt.to_dec_params()
}

#[test]
fn page_value_core_supports_read_only_match_and_continuation_insert() {
    let mut tree = core("lru");
    insert(&mut tree, &[10, 20, 30, 40], &[1, 2, 3, 4]);

    let partial_key = vec![10, 20, 50, 60];
    assert_eq!(
        tree.full_kv_prefix_len(&partial_key, KeyNamespaceRef::default()),
        2
    );
    // On a FULL-only tree the read-only length is the admitted prefix.
    let admitted = tree.match_prefix(&MatchPrefixParams {
        key: &partial_key,
        namespace: KeyNamespaceRef::default(),
    });
    assert_eq!(admitted.device_prefix_len, 2);

    let prefix_key = vec![10, 20];
    let prefix = tree.match_prefix(&MatchPrefixParams {
        key: &prefix_key,
        namespace: KeyNamespaceRef::default(),
    });
    assert_eq!(
        tree.collect_full_device_indices(prefix.last_device_node_id, tree.root_node_handle(None))
            .unwrap()
            .as_slice(),
        &[1, 2]
    );
    let prefix_lock = tree
        .inc_lock_ref(prefix.last_device_node_id, ComponentSet::EMPTY)
        .expect("live node");
    assert_eq!(tree.protected_size(), 2);

    let result = tree.insert_suffix_from_node(
        prefix.last_device_node_id,
        2,
        &InsertParams {
            rotation_base: None,
            key: &partial_key,
            namespace: KeyNamespaceRef::default(),
            session_id: None,
            swa_branching_seqlen: None,
            value: PageValue::from_vec(vec![5, 6]),
            prev_prefix_len: 2,
            swa_evicted_seqlen: 0,
            mamba_value: None,
            mamba_host_value: None,
            allow_missing_mamba: false,
            inserted_len: 0,
            priority: 0,
            track_adopted_ranges: false,
        },
    );
    assert_eq!(result.prefix_len, 2);
    assert_eq!(result.total_len, 4);
    assert!(result.cache_actions.is_empty());

    let canonical_suffix = tree
        .collect_full_device_indices(
            result.last_device_node_id.expect("inserted node"),
            prefix.last_device_node_id,
        )
        .expect("live nodes");
    assert_eq!(canonical_suffix.as_slice(), &[5, 6]);

    let inserted_node = result.last_device_node_id.expect("inserted node");
    let inserted_lock = tree
        .inc_lock_ref(inserted_node, ComponentSet::EMPTY)
        .expect("live node");
    tree.dec_lock_ref(
        prefix.last_device_node_id,
        &release_params(&prefix_lock),
        false,
    )
    .expect("live node");
    assert_eq!(tree.protected_size(), 4);
    tree.dec_lock_ref(inserted_node, &release_params(&inserted_lock), false)
        .expect("live node");
    assert_eq!(tree.protected_size(), 0);
    // The original [30, 40] branch plus the new branch remain cacheable.
    assert_eq!(tree.evictable_size(), 6);

    let matched = tree.match_prefix(&MatchPrefixParams {
        key: &partial_key,
        namespace: KeyNamespaceRef::default(),
    });
    assert_eq!(
        tree.collect_full_device_indices(matched.last_device_node_id, tree.root_node_handle(None))
            .unwrap()
            .as_slice(),
        &[1, 2, 5, 6]
    );
}

#[test]
fn continuation_insert_rejects_a_host_only_anchor() {
    let mut tree = TestCore::new(
        CacheInitParams {
            enable_hicache: true,
            ..Default::default()
        },
        vec![FULL],
    );
    insert(&mut tree, &[10, 20, 30, 40], &[1, 2, 3, 4]);
    let anchor = tree
        .match_prefix(&MatchPrefixParams {
            key: &vec![10, 20],
            namespace: KeyNamespaceRef::default(),
        })
        .last_device_node_id;
    let leaf = tree
        .match_prefix(&MatchPrefixParams {
            key: &vec![10, 20, 30, 40],
            namespace: KeyNamespaceRef::default(),
        })
        .last_device_node_id;
    // Back both nodes up and drop their device copies: the anchor is now a
    // host-only tombstone.
    tree.commit_backup(anchor, PageValue::from_vec(vec![101, 102]), HashMap::new())
        .expect("live node");
    tree.commit_backup(leaf, PageValue::from_vec(vec![103, 104]), HashMap::new())
        .expect("live node");
    tree.demote(leaf).expect("backed-up node");
    tree.demote(anchor).expect("backed-up node");

    let key = vec![10, 20, 50, 60];
    let error = tree
        .try_insert_suffix_from_node(
            anchor,
            2,
            &InsertParams {
                rotation_base: None,
                key: &key,
                namespace: KeyNamespaceRef::default(),
                session_id: None,
                swa_branching_seqlen: None,
                value: PageValue::from_vec(vec![5, 6]),
                prev_prefix_len: 2,
                swa_evicted_seqlen: 0,
                mamba_value: None,
                mamba_host_value: None,
                allow_missing_mamba: false,
                inserted_len: 0,
                priority: 0,
                track_adopted_ranges: false,
            },
        )
        .err()
        .expect("a host-only anchor must be rejected");
    assert!(matches!(
        error,
        TreeCoreRuntimeError::InsertAnchorNotDeviceResident { .. }
    ));
    tree.try_sanity_check(&[], &[])
        .expect("the rejected insert leaves the tree consistent");
}

#[test]
fn full_kv_prefix_len_is_the_full_hit_not_the_admitted_prefix_on_mamba_trees() {
    let mut tree = TestCore::new(
        CacheInitParams {
            mamba_cache_chunk_size: Some(1),
            ..Default::default()
        },
        vec![FULL, MAMBA],
    );
    let key = vec![10, 20, 30, 40];
    tree.insert(&InsertParams {
        rotation_base: None,
        key: &key,
        namespace: KeyNamespaceRef::default(),
        session_id: None,
        swa_branching_seqlen: None,
        value: PageValue::from_vec(vec![1, 2, 3, 4]),
        prev_prefix_len: 0,
        swa_evicted_seqlen: 0,
        mamba_value: Some(PageValue::from_vec(vec![7])),
        mamba_host_value: None,
        allow_missing_mamba: false,
        inserted_len: 0,
        priority: 0,
        track_adopted_ranges: false,
    });

    // A partial hit splits the node, and the split parent holds no Mamba state,
    // so the Mamba validator admits nothing even though Full KV matches two atoms.
    let partial_key = vec![10, 20, 50, 60];
    let read_only = tree.full_kv_prefix_len(&partial_key, KeyNamespaceRef::default());
    let admitted = tree.match_prefix(&MatchPrefixParams {
        key: &partial_key,
        namespace: KeyNamespaceRef::default(),
    });
    assert_eq!(read_only, 2);
    assert_eq!(admitted.full_kv_hit_length, read_only);
    assert_eq!(admitted.device_prefix_len, 0);
}

fn continuation(
    tree: &mut TestCore,
    anchor: sglang_radix_tree::NodeId,
    key: &[i64],
    values: &[u32],
    inserted_len: usize,
) -> InsertResult {
    tree.insert_suffix_from_node(
        anchor,
        2,
        &InsertParams {
            rotation_base: None,
            key: &key.to_vec(),
            namespace: KeyNamespaceRef::default(),
            session_id: None,
            swa_branching_seqlen: None,
            value: PageValue::from_vec(values.to_vec()),
            prev_prefix_len: 2,
            swa_evicted_seqlen: 0,
            mamba_value: None,
            mamba_host_value: None,
            allow_missing_mamba: false,
            inserted_len,
            priority: 0,
            track_adopted_ranges: false,
        },
    )
}

fn backups(result: &InsertResult) -> Vec<&BackupKV> {
    result
        .cache_actions
        .iter()
        .filter_map(|action| action.as_any().downcast_ref::<BackupKV>())
        .collect()
}

#[test]
fn continuation_inserts_count_each_request_once_per_node() {
    let mut tree = TestCore::new(
        CacheInitParams {
            enable_hicache: true,
            write_through_threshold: 2,
            ..Default::default()
        },
        vec![FULL],
    );
    insert(&mut tree, &[10, 20, 30, 40], &[1, 2, 3, 4]);
    let anchor = tree
        .match_prefix(&MatchPrefixParams {
            key: &vec![10, 20],
            namespace: KeyNamespaceRef::default(),
        })
        .last_device_node_id;

    // This request already counted the prefix; only its new suffix counts a hit.
    let grown = continuation(&mut tree, anchor, &[10, 20, 50, 60], &[5, 6], 2);
    assert!(backups(&grown).is_empty());

    // Finishing a second request through the prefix is its second hit, which a
    // root walk turns into a write-through backup of the anchor.
    let finished = continuation(&mut tree, anchor, &[10, 20, 70, 80], &[7, 8], 0);
    let triggered = backups(&finished);
    assert_eq!(triggered.len(), 1);
    assert_eq!(triggered[0].node_ids, vec![anchor]);
}

#[test]
fn continuation_hit_watermarks_match_root_inserts_across_retained_nodes() {
    let build_tree = || {
        let mut tree = TestCore::new(
            CacheInitParams {
                enable_hicache: true,
                write_through_threshold: 3,
                ..Default::default()
            },
            vec![FULL],
        );
        insert(&mut tree, &[10, 20, 30, 40], &[1, 2, 3, 4]);
        for prefix in [vec![10], vec![10, 20]] {
            tree.match_prefix(&MatchPrefixParams {
                key: &prefix,
                namespace: KeyNamespaceRef::default(),
            });
        }
        let anchor = tree
            .match_prefix(&MatchPrefixParams {
                key: &vec![10, 20],
                namespace: KeyNamespaceRef::default(),
            })
            .last_device_node_id;
        (tree, anchor)
    };
    for (inserted_len, probe_len) in (0..=4).flat_map(|len| [1, 2, 4].map(|probe| (len, probe))) {
        // Build both trees identically so their node handles can be compared.
        let (mut tree, anchor) = build_tree();
        let (mut root_tree, _) = build_tree();
        let key = vec![10, 20, 30, 40];
        let root_result = root_tree.insert(&InsertParams {
            key: &key,
            namespace: KeyNamespaceRef::default(),
            session_id: None,
            rotation_base: None,
            value: PageValue::from_vec(vec![1, 2, 3, 4]),
            prev_prefix_len: 0,
            swa_evicted_seqlen: 0,
            swa_branching_seqlen: None,
            mamba_value: None,
            mamba_host_value: None,
            allow_missing_mamba: false,
            inserted_len,
            priority: 0,
            track_adopted_ranges: false,
        });
        let suffix_result = continuation(&mut tree, anchor, &key, &[3, 4], inserted_len);
        let backed_nodes = |result: &InsertResult| {
            backups(result)
                .into_iter()
                .flat_map(|backup| backup.node_ids.iter().copied())
                .collect::<std::collections::HashSet<_>>()
        };
        assert_eq!(backed_nodes(&suffix_result), backed_nodes(&root_result));
        // Probe each node separately: a deep backup can include ancestors that
        // never crossed the threshold, hiding an incorrect prefix hit count.
        let root_probe = insert(
            &mut root_tree,
            &key[..probe_len],
            &[1, 2, 3, 4][..probe_len],
        );
        let suffix_probe = insert(&mut tree, &key[..probe_len], &[1, 2, 3, 4][..probe_len]);
        assert_eq!(
            backed_nodes(&suffix_probe),
            backed_nodes(&root_probe),
            "watermark {inserted_len}, probe length {probe_len}"
        );
    }
}

#[test]
fn continuation_backup_chains_match_root_inserts_in_buffer_mode() {
    // Buffer-only host memory never marks a node backed up, so each chain ends
    // where the walk's previous one did; the replayed prefix counts as one.
    let build_tree = || {
        let mut tree = TestCore::new(
            CacheInitParams {
                enable_hicache: true,
                write_through_threshold: 1,
                ..Default::default()
            },
            vec![FULL],
        );
        tree.set_host_memory_buffer_only();
        let anchor = insert(&mut tree, &[10, 20], &[1, 2])
            .last_device_node_id
            .unwrap();
        (tree, anchor)
    };
    let (mut root_tree, _) = build_tree();
    let (mut tree, anchor) = build_tree();
    let key = [10, 20, 30, 40];
    let root_result = insert(&mut root_tree, &key, &[1, 2, 3, 4]);
    let suffix_result = continuation(&mut tree, anchor, &key, &[3, 4], 0);
    let chains = |result: &InsertResult| {
        backups(result)
            .into_iter()
            .map(|backup| backup.node_ids.clone())
            .collect::<Vec<_>>()
    };
    let leaf = suffix_result.last_device_node_id.unwrap();
    assert_eq!(chains(&suffix_result), vec![vec![anchor], vec![leaf]]);
    assert_eq!(chains(&suffix_result), chains(&root_result));
}

#[test]
fn empty_suffix_continuation_reports_the_replayed_backup() {
    let mut tree = TestCore::new(
        CacheInitParams {
            enable_hicache: true,
            write_through_threshold: 2,
            ..Default::default()
        },
        vec![FULL],
    );
    let anchor = insert(&mut tree, &[10, 20], &[1, 2])
        .last_device_node_id
        .unwrap();
    // Nothing is inserted, but the retained prefix still counts its second hit.
    let result = continuation(&mut tree, anchor, &[10, 20], &[], 0);
    assert_eq!((result.prefix_len, result.total_len), (2, 2));
    assert_eq!(result.last_device_node_id, Some(anchor));
    assert_eq!(backups(&result)[0].node_ids, vec![anchor]);
}

#[test]
fn continuation_insert_rejects_a_key_off_the_anchor_path() {
    let mut tree = core("lru");
    let anchor = insert(&mut tree, &[10, 20], &[1, 2])
        .last_device_node_id
        .unwrap();
    // The handle alone does not bind the anchor to the key: [30, 40] is not its path.
    let key = vec![30, 40, 50];
    let error = tree
        .try_insert_suffix_from_node(
            anchor,
            2,
            &InsertParams {
                rotation_base: None,
                key: &key,
                namespace: KeyNamespaceRef::default(),
                session_id: None,
                swa_branching_seqlen: None,
                value: PageValue::from_vec(vec![3]),
                prev_prefix_len: 2,
                swa_evicted_seqlen: 0,
                mamba_value: None,
                mamba_host_value: None,
                allow_missing_mamba: false,
                inserted_len: 0,
                priority: 0,
                track_adopted_ranges: false,
            },
        )
        .err()
        .expect("a key off the anchor's path must be rejected");
    assert!(matches!(
        error,
        TreeCoreRuntimeError::InsertAnchorKeyMismatch { node_id } if node_id == anchor
    ));
    assert_eq!(tree.evictable_size(), 2);
    assert_eq!(tree.full_kv_prefix_len(&key, Default::default()), 0);
    tree.try_sanity_check(&[], &[]).unwrap();
}

/// A continuation whose key ends exactly at the retained anchor.
fn empty_continuation(
    tree: &mut TestCore,
    anchor: sglang_radix_tree::NodeId,
    key: &Vec<i64>,
    mamba_value: Option<u32>,
    swa_branching_seqlen: Option<usize>,
) -> InsertResult {
    tree.insert_suffix_from_node(
        anchor,
        key.len(),
        &InsertParams {
            rotation_base: None,
            key,
            namespace: KeyNamespaceRef::default(),
            session_id: None,
            swa_branching_seqlen,
            value: PageValue::from_vec(vec![]),
            prev_prefix_len: key.len(),
            swa_evicted_seqlen: key.len(),
            mamba_value: mamba_value.map(|slot| PageValue::from_vec(vec![slot])),
            mamba_host_value: None,
            allow_missing_mamba: false,
            inserted_len: key.len(),
            priority: 0,
            track_adopted_ranges: false,
        },
    )
}

/// A Full/Mamba tree holding `[10, 20]` without a checkpoint, as a root
/// insert with `allow_missing_mamba` leaves it.
fn mamba_tree_without_checkpoint(enable_hicache: bool) -> (TestCore, sglang_radix_tree::NodeId) {
    let mut tree = TestCore::new(
        CacheInitParams {
            enable_hicache,
            mamba_cache_chunk_size: Some(1),
            ..Default::default()
        },
        vec![FULL, MAMBA],
    );
    let anchor = tree
        .insert(&InsertParams {
            rotation_base: None,
            key: &vec![10, 20],
            namespace: KeyNamespaceRef::default(),
            session_id: None,
            swa_branching_seqlen: None,
            value: PageValue::from_vec(vec![1, 2]),
            prev_prefix_len: 0,
            swa_evicted_seqlen: 0,
            mamba_value: None,
            mamba_host_value: None,
            allow_missing_mamba: true,
            inserted_len: 0,
            priority: 0,
            track_adopted_ranges: false,
        })
        .last_device_node_id
        .unwrap();
    (tree, anchor)
}

#[test]
fn empty_suffix_continuation_adopts_a_donated_mamba_checkpoint_once() {
    let (mut tree, anchor) = mamba_tree_without_checkpoint(false);
    let key = vec![10, 20];
    // The anchor has no checkpoint, so the tree keeps the donated slot ...
    let adopted = empty_continuation(&mut tree, anchor, &key, Some(7), None);
    assert!(!adopted.mamba_exist);
    assert_eq!(tree.all_mamba_values_flatten().as_slice(), &[7]);
    // ... and a second donation stays with the caller.
    let kept = empty_continuation(&mut tree, anchor, &key, Some(8), None);
    assert!(kept.mamba_exist);
    assert_eq!(tree.all_mamba_values_flatten().as_slice(), &[7]);
    tree.try_sanity_check(&[], &[]).unwrap();
}

#[test]
fn empty_suffix_continuation_backs_up_a_newly_adopted_checkpoint() {
    let (mut tree, anchor) = mamba_tree_without_checkpoint(true);
    tree.commit_backup(anchor, PageValue::from_vec(vec![101, 102]), HashMap::new())
        .unwrap();
    // The anchor's Full KV is on host; the adopted checkpoint is not yet.
    let result = empty_continuation(&mut tree, anchor, &vec![10, 20], Some(7), None);
    assert_eq!(
        backups(&result)
            .iter()
            .map(|backup| backup.node_ids.clone())
            .collect::<Vec<_>>(),
        vec![vec![anchor]]
    );
}

#[test]
fn empty_suffix_continuation_reports_the_swa_branch() {
    let mut tree = TestCore::new(
        CacheInitParams {
            swa_sliding_window_size: Some(4),
            ..Default::default()
        },
        vec![FULL, SWA],
    );
    let key = vec![10, 20];
    let anchor = tree
        .insert(&InsertParams {
            rotation_base: None,
            key: &key,
            namespace: KeyNamespaceRef::default(),
            session_id: None,
            swa_branching_seqlen: None,
            value: PageValue::from_vec(vec![1, 2]),
            prev_prefix_len: 0,
            swa_evicted_seqlen: 2,
            mamba_value: None,
            mamba_host_value: None,
            allow_missing_mamba: false,
            inserted_len: 0,
            priority: 0,
            track_adopted_ranges: false,
        })
        .last_device_node_id
        .unwrap();
    assert!(empty_continuation(&mut tree, anchor, &key, None, Some(2)).swa_branch_inserted);
    assert!(!empty_continuation(&mut tree, anchor, &key, None, Some(4)).swa_branch_inserted);
}

#[test]
fn empty_insert_leaves_the_donated_mamba_slot_with_the_caller() {
    let mut tree = TestCore::new(
        CacheInitParams {
            page_size: 2,
            mamba_cache_chunk_size: Some(2),
            ..Default::default()
        },
        vec![FULL, MAMBA],
    );
    // One token under page_size 2 aligns to an empty key: nothing is inserted,
    // so the caller must free its donated slot (mamba_exist == true).
    let key = vec![10];
    let result = tree.insert(&InsertParams {
        rotation_base: None,
        key: &key,
        namespace: KeyNamespaceRef::default(),
        session_id: None,
        swa_branching_seqlen: None,
        value: PageValue::from_vec(vec![1]),
        prev_prefix_len: 0,
        swa_evicted_seqlen: 0,
        mamba_value: Some(PageValue::from_vec(vec![7])),
        mamba_host_value: None,
        allow_missing_mamba: false,
        inserted_len: 0,
        priority: 0,
        track_adopted_ranges: false,
    });
    assert_eq!(result.total_len, 0);
    assert!(result.mamba_exist);
}

#[test]
fn every_eviction_policy_operates_without_torch() {
    for policy in [
        "lru",
        "lfu",
        "fifo",
        "mru",
        "filo",
        "priority",
        "slru",
        "tlru",
        "joint_lru",
        "state_cost",
    ] {
        let mut tree = core(policy);
        insert(&mut tree, &[10, 20], &[1, 2]);
        assert_eq!(tree.evictable_size(), 2, "{policy}");

        tree.evict_device_start(FULL, 1);
        let (node_id, step) = tree.evict_device_next_node(FULL, &HashMap::new());
        assert!(step.tracker.is_empty(), "{policy}");
        let (_, result) = tree
            .evict_device_leaf(node_id.expect("eviction candidate"), false)
            .expect("live leaf");
        tree.evict_device_end(FULL);

        assert_eq!(result.tracker.get(&FULL), Some(&2), "{policy}");
        assert_eq!(
            result.device_frees[&FULL][0].as_slice(),
            &[1, 2],
            "{policy}"
        );
    }
}

#[test]
fn inserted_values_do_not_retain_the_caller_buffer() {
    let mut tree = core("lru");
    let initial_key = vec![10, 20];
    insert(&mut tree, &initial_key, &[1, 2]);
    let prefix = tree.match_prefix(&MatchPrefixParams {
        key: &initial_key,
        namespace: KeyNamespaceRef::default(),
    });

    let extended_key = vec![10, 20, 30, 40];
    let extended_value = PageValue::from_vec(vec![3, 4]);
    let extended_ptr = extended_value.as_slice().as_ptr();
    let result = tree.insert_suffix_from_node(
        prefix.last_device_node_id,
        2,
        &InsertParams {
            rotation_base: None,
            key: &extended_key,
            namespace: KeyNamespaceRef::default(),
            session_id: None,
            swa_branching_seqlen: None,
            value: extended_value,
            prev_prefix_len: 2,
            swa_evicted_seqlen: 0,
            mamba_value: None,
            mamba_host_value: None,
            allow_missing_mamba: false,
            inserted_len: 0,
            priority: 0,
            track_adopted_ranges: false,
        },
    );

    // The tree holds its own compact copy, so dropping or reusing the caller's
    // buffer releases it even while these pages stay cached.
    let stored = tree
        .collect_full_device_indices(
            result.last_device_node_id.expect("inserted node"),
            prefix.last_device_node_id,
        )
        .expect("live nodes");
    assert_eq!(stored.as_slice(), &[3, 4]);
    assert_ne!(stored.as_slice().as_ptr(), extended_ptr);
    assert_eq!(stored.to_i64_vec(), vec![3, 4]);
}

#[test]
fn continuation_insert_preserves_rotation_checks_before_prefix_side_effects() {
    let mut tree = TestCore::new(
        CacheInitParams {
            enable_hicache: true,
            write_through_threshold: 2,
            ..Default::default()
        },
        vec![FULL],
    );
    let prefix = vec![10, 20];
    let mut params = InsertParams {
        rotation_base: Some(7),
        key: &prefix,
        namespace: KeyNamespaceRef::default(),
        session_id: None,
        value: PageValue::from_vec(vec![1, 2]),
        prev_prefix_len: 0,
        swa_evicted_seqlen: 0,
        swa_branching_seqlen: None,
        mamba_value: None,
        mamba_host_value: None,
        allow_missing_mamba: false,
        inserted_len: 0,
        priority: 0,
        track_adopted_ranges: true,
    };
    let anchor = tree.insert(&params).last_device_node_id.unwrap();
    let key = vec![10, 20, 30, 40];
    params.key = &key;
    params.value = PageValue::from_vec(vec![3, 4]);
    params.prev_prefix_len = 2;
    params.rotation_base = Some(8);
    for inserted_len in [2, 0] {
        params.inserted_len = inserted_len;
        let rejected = tree.insert_suffix_from_node(anchor, 2, &params);
        assert!(rejected.rotation_tail_declined);
        assert_eq!(rejected.prefix_len, 2);
        assert!(rejected.cache_actions.is_empty());
        assert!(rejected.adopted_ranges.unwrap().is_empty());
        assert_eq!(tree.evictable_size(), 2);
    }
    params.rotation_base = Some(7);
    let accepted = tree.insert_suffix_from_node(anchor, 2, &params);
    assert!(!accepted.rotation_tail_declined);
    assert_eq!(accepted.total_len, 4);
    assert_eq!(backups(&accepted)[0].node_ids, vec![anchor]);
    assert_eq!(tree.evictable_size(), 4);

    // The new suffix keeps the same rotation for subsequent root inserts.
    params.value = PageValue::from_vec(vec![1, 2, 3, 4]);
    params.prev_prefix_len = 4;
    assert!(!tree.insert(&params).rotation_tail_declined);
    tree.try_sanity_check(&[], &[]).unwrap();
}

#[test]
fn page_value_swa_window_validates_and_attaches_loaded_indices() {
    let mut tree = TestCore::new(
        CacheInitParams {
            swa_sliding_window_size: Some(4),
            ..Default::default()
        },
        vec![FULL, SWA],
    );
    // The request has already freed its SWA slots, but still has Full KV.
    let key = vec![10, 20, 30, 40];
    let anchor = tree
        .insert(&InsertParams {
            rotation_base: None,
            key: &key,
            namespace: KeyNamespaceRef::default(),
            session_id: None,
            value: PageValue::from_vec(vec![1, 2, 3, 4]),
            prev_prefix_len: 0,
            swa_evicted_seqlen: 4,
            swa_branching_seqlen: None,
            mamba_value: None,
            mamba_host_value: None,
            allow_missing_mamba: false,
            inserted_len: 0,
            priority: 0,
            track_adopted_ranges: false,
        })
        .last_device_node_id
        .unwrap();
    assert_eq!(
        tree.swa_tombstone_ranges(&key, Default::default(), 0, 4)
            .unwrap(),
        vec![(0, 4)]
    );
    assert!(
        tree.attach_swa_window(
            &key,
            Default::default(),
            1,
            3,
            &PageValue::from_vec(vec![5])
        )
        .is_err()
    );
    assert_eq!(tree.swa_evictable_size(), 0);
    tree.attach_swa_window(
        &key,
        Default::default(),
        1,
        3,
        &PageValue::from_vec(vec![5, 6]),
    )
    .unwrap();
    assert_eq!(
        tree.swa_tombstone_ranges(&key, Default::default(), 0, 4)
            .unwrap(),
        vec![(0, 1), (3, 4)]
    );
    assert_eq!(tree.swa_evictable_size(), 2);
    assert_eq!(tree.evictable_size(), 4);
    assert_eq!(
        tree.collect_full_device_indices(anchor, tree.root_node_handle(None))
            .unwrap()
            .as_slice(),
        &[1, 2, 3, 4]
    );
    tree.try_sanity_check(&[], &[]).unwrap();
}

#[test]
fn native_snapshot_isolates_splits_locks_values_and_eviction() {
    let mut tree = core("lru");
    let key = vec![10, 20, 30, 40];
    insert(&mut tree, &key, &[1, 2, 3, 4]);
    let prefix = tree.match_prefix(&MatchPrefixParams {
        key: &vec![10, 20],
        namespace: KeyNamespaceRef::default(),
    });
    let lock = tree
        .inc_lock_ref(prefix.last_device_node_id, ComponentSet::EMPTY)
        .unwrap();
    let mut saved = tree.snapshot_full_device();
    let candidate = tree
        .full_device_eviction_candidates()
        .next()
        .unwrap()
        .node_id;
    let (parent, evicted) = tree.evict_full_device_suffix(candidate, 1).unwrap();
    assert_eq!(evicted.device_frees[&FULL][0].as_slice(), &[4]);
    assert_eq!(
        tree.full_device_eviction_candidate(parent.unwrap())
            .unwrap()
            .value
            .as_slice(),
        &[3]
    );
    assert_eq!(tree.full_kv_prefix_len(&key, Default::default()), 3);
    assert_eq!(saved.full_kv_prefix_len(&key, Default::default()), 4);
    assert_eq!(saved.protected_size(), 2);
    tree.dec_lock_ref(prefix.last_device_node_id, &lock.to_dec_params(), false)
        .unwrap();
    assert_eq!(tree.protected_size(), 0);
    assert_eq!(saved.protected_size(), 2);
    saved
        .dec_lock_ref(prefix.last_device_node_id, &lock.to_dec_params(), false)
        .unwrap();
    assert_eq!(saved.all_values_flatten().as_slice(), &[1, 2, 3, 4]);
    tree.try_sanity_check(&[], &[]).unwrap();
    saved.try_sanity_check(&[], &[]).unwrap();
}

#[test]
fn native_suffix_eviction_rejects_locked_or_unaligned_pages_before_mutation() {
    let mut tree = TestCore::new(
        CacheInitParams {
            page_size: 2,
            ..Default::default()
        },
        vec![FULL],
    );
    let leaf = insert(&mut tree, &[10, 20, 30, 40], &[1, 2, 3, 4])
        .last_device_node_id
        .unwrap();
    let receipt = tree.inc_lock_ref(leaf, ComponentSet::EMPTY).unwrap();
    assert!(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(
            || tree.evict_full_device_suffix(leaf, 2)
        ))
        .is_err()
    );
    assert_eq!(tree.protected_size(), 4);
    tree.dec_lock_ref(leaf, &receipt.to_dec_params(), false)
        .unwrap();
    assert!(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(
            || tree.evict_full_device_suffix(leaf, 1)
        ))
        .is_err()
    );
    assert_eq!(tree.evictable_size(), 4);
    let (_, evicted) = tree.evict_full_device_suffix(leaf, 2).unwrap();
    assert_eq!(evicted.device_frees[&FULL][0].as_slice(), &[3, 4]);
    assert_eq!(tree.evictable_size(), 2);
    tree.try_sanity_check(&[], &[]).unwrap();
}

#[test]
fn native_snapshot_rejects_an_active_eviction_walk() {
    let mut tree = core("lru");
    insert(&mut tree, &[10, 20], &[1, 2]);
    tree.evict_device_start(FULL, 1);
    assert!(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| tree.snapshot_full_device()))
            .is_err()
    );
    tree.evict_device_end(FULL);
    assert_eq!(
        tree.snapshot_full_device().all_values_flatten().as_slice(),
        &[1, 2]
    );
}
