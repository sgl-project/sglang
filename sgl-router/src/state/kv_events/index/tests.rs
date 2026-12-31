//! Tests of the `KvEventIndex` facade and its pump.

use super::test_support::*;
use super::*;
use crate::state::kv_events::wire::{BlockRemoved, BlockStored};
use crate::state::load_monitor::engine_reported_load::LoadStat;

/// Bootstrap buffers LoRA tokens until ingestion can translate opaque IDs.
#[tokio::test]
async fn pump_keeps_lora_tokens_while_bootstrap_holds_batches() {
    let id = worker_id("http://w1", 0);
    let tracker = pending_tracker(std::slice::from_ref(&id));
    let h = spawn_pump_with_bootstrap(std::slice::from_ref(&id), tracker.clone());
    h.tx.send(WorkerEvent::Batch {
        worker: id.clone(),
        seq: 6,
        batch: batch(vec![KvCacheEvent::BlockStored(BlockStored {
            block_hashes: vec![100],
            parent_block_hash: None,
            token_ids: vec![1, 2],
            block_size: 2,
            lora_id: None,
            lora_name: Some("adapter-a".into()),
            cache_salt: None,
            is_bigram: false,
            medium: Some("GPU".into()),
        })]),
    })
    .await
    .unwrap();
    tokio::time::sleep(Duration::from_millis(50)).await;
    assert_eq!(h.tree.node_count(), 0);
    h.ctrl_tx
        .send(PumpControl::AbandonBootstrap {
            obligations: obligations(&tracker, std::slice::from_ref(&id)),
        })
        .await
        .unwrap();
    drop(h.tx);
    drop(h.ctrl_tx);
    h.pump.await.unwrap();
    assert_eq!(
        h.tree.prefix_depths(None, &[1132550695741458728]),
        HashMap::from([(id, 1)])
    );
    assert!(
        h.tree.prefix_depths(None, &[100]).is_empty(),
        "opaque IDs must not receive prompt credit"
    );
}

/// The manager re-runs `add_worker` for a worker it already knows (its
/// reconcile loop does so for a worker that advertises no model name), so a
/// rank the tracker already holds must not buy another sweep: a `Pending`
/// rank has one in flight, and a resolved one has nothing left to fetch.
/// Only a rank `remove_worker` forgot registers afresh.
#[tokio::test]
async fn register_for_bootstrap_skips_ranks_the_tracker_already_holds() {
    let index = KvEventIndex::new_with_bootstrap(
        reqwest::Client::new(),
        BlockSizeOracle::new(),
        Arc::new(BootstrapTracker::new(Duration::from_secs(3600))),
    );
    let id = worker_id("http://w1:30000", 0);
    let ranks = std::slice::from_ref(&id);

    let first = index.register_for_bootstrap(ranks);
    assert_eq!(first.len(), 1, "an untracked rank is registered");
    assert!(
        index.register_for_bootstrap(ranks).is_empty(),
        "a Pending rank already has a sweep",
    );
    index.bootstrap.set(&id, BootstrapState::Failed);
    assert!(
        index.register_for_bootstrap(ranks).is_empty(),
        "a resolved rank has nothing left to fetch",
    );
    assert_eq!(index.bootstrap.state_of(&id), Some(BootstrapState::Failed));

    index.bootstrap.forget(ranks);
    let again = index.register_for_bootstrap(ranks);
    assert_eq!(again.len(), 1, "a forgotten rank registers afresh");
    assert_ne!(again[0].1, first[0].1, "as a new incarnation");

    assert!(
        KvEventIndex::new().register_for_bootstrap(ranks).is_empty(),
        "a disabled tracker registers nothing",
    );
}

/// A restarted publisher renumbers from 0, so its cursor MUST be cleared.
///
/// Without this, every post-restart batch has `seq < last_applied` and is
/// dropped as out-of-order: the rank's tree freezes at pre-restart state
/// forever while every metric reports healthy.
#[tokio::test]
async fn pump_publisher_reset_clears_cursor_so_restarted_stream_applies() {
    let id = worker_id("http://w1", 0);
    // Settled tracker: this is the steady-state path, not bootstrap.
    let h = spawn_pump(std::slice::from_ref(&id));

    h.tx.send(WorkerEvent::Batch {
        worker: id.clone(),
        seq: 9,
        batch: batch(vec![stored(None, vec![11])]),
    })
    .await
    .unwrap();
    h.tx.send(WorkerEvent::PublisherReset { worker: id.clone() })
        .await
        .unwrap();
    // A fresh publisher's first batch.
    h.tx.send(WorkerEvent::Batch {
        worker: id.clone(),
        seq: 1,
        batch: batch(vec![stored(None, vec![22])]),
    })
    .await
    .unwrap();
    drop(h.tx);
    drop(h.ctrl_tx);
    h.pump.await.unwrap();

    assert!(
        h.tree.match_prefix(None, &[22]).workers().contains(&id),
        "a restarted publisher's stream must apply, not be filtered as stale",
    );
    assert_eq!(h.cursors.lock().get(&id).copied(), Some(1));
    // The reset also clears pre-restart state, on this bootstrap-disabled
    // path too: the restarted engine holds none of those blocks.
    assert!(
        !h.tree.match_prefix(None, &[11]).workers().contains(&id),
        "pre-reset blocks must not survive as false cache hits",
    );
}

/// The same restart without the `END_SEQ` that raises `PublisherReset` — the
/// engine killed and restarted in place. Its batch 0 lands behind the old
/// stream's cursor; skipping it as out-of-order would filter the whole new
/// stream until it overtook the old numbering, serving the dead cache's blocks
/// meanwhile.
#[tokio::test]
async fn pump_batch_zero_behind_a_cursor_restarts_the_rank_without_bootstrap() {
    let id = worker_id("http://w1", 0);
    let h = spawn_pump(std::slice::from_ref(&id));

    for (seq, hash) in [(9, 11), (0, 22), (1, 33)] {
        h.tx.send(WorkerEvent::Batch {
            worker: id.clone(),
            seq,
            batch: batch(vec![stored(None, vec![hash])]),
        })
        .await
        .unwrap();
    }
    drop(h.tx);
    drop(h.ctrl_tx);
    h.pump.await.unwrap();

    assert!(
        !h.tree.match_prefix(None, &[11]).workers().contains(&id),
        "the dead stream's blocks must not survive as false cache hits",
    );
    for live in [22, 33] {
        assert!(
            h.tree.match_prefix(None, &[live]).workers().contains(&id),
            "new-stream block {live} must be applied, not filtered",
        );
    }
    assert_eq!(h.cursors.lock().get(&id).copied(), Some(1));
}

/// A backwards step that does not land on batch 0 is still filtered: past the
/// origin, a cursor may be a graft watermark ahead of anything received, so a
/// lower seq means "already reflected", not "restarted".
#[tokio::test]
async fn pump_regression_past_the_origin_is_still_filtered_without_bootstrap() {
    let id = worker_id("http://w1", 0);
    let h = spawn_pump(std::slice::from_ref(&id));

    for (seq, hash) in [(9, 11), (3, 22)] {
        h.tx.send(WorkerEvent::Batch {
            worker: id.clone(),
            seq,
            batch: batch(vec![stored(None, vec![hash])]),
        })
        .await
        .unwrap();
    }
    drop(h.tx);
    drop(h.ctrl_tx);
    h.pump.await.unwrap();

    assert!(h.tree.match_prefix(None, &[11]).workers().contains(&id));
    assert!(!h.tree.match_prefix(None, &[22]).workers().contains(&id));
    assert_eq!(h.cursors.lock().get(&id).copied(), Some(9));
}

/// `ForgetRanks` must drop the pump-local queue and splice proof, or a
/// re-added worker inherits the dead incarnation's high sequence numbers and
/// its fresh stream reads as a permanent gap.
#[tokio::test]
async fn pump_forget_ranks_drops_held_state_and_tree() {
    let id = worker_id("http://w1", 0);
    let tracker = pending_tracker(std::slice::from_ref(&id));
    let h = spawn_pump_with_bootstrap(std::slice::from_ref(&id), tracker.clone());

    // Grafted tree state and a deferred splice proof to be torn down.
    h.ctrl_tx
        .send(PumpControl::ApplySnapshot {
            obligations: obligations(&tracker, std::slice::from_ref(&id)),
            vetted: Box::new(vetted_for(&id, 5)),
        })
        .await
        .unwrap();
    h.ctrl_tx
        .send(PumpControl::ForgetRanks {
            ranks: vec![id.clone()],
            done: None,
        })
        .await
        .unwrap();
    drop(h.tx);
    drop(h.ctrl_tx);
    h.pump.await.unwrap();

    assert!(
        !h.tree
            .match_prefix(None, &[100, 200])
            .workers()
            .contains(&id),
        "ForgetRanks must clear the worker's carriers on the pump",
    );
    assert!(
        h.cursors.lock().get(&id).is_none(),
        "a stale cursor would filter the re-added worker's fresh stream",
    );
}

/// `ForgetRanks` drops `held` itself.
///
/// A leaked queue is only observable through its EFFECT on the next
/// incarnation — the dead incarnation's high sequence numbers sit at the front
/// of the queue, so the fresh publisher's low watermark reads as a permanent
/// gap and the re-added worker can never bootstrap.
#[tokio::test]
async fn pump_forget_ranks_drops_held_queue_so_readd_can_bootstrap() {
    let id = worker_id("http://w1", 0);
    let tracker = pending_tracker(std::slice::from_ref(&id));
    let h = spawn_pump_with_bootstrap(std::slice::from_ref(&id), tracker.clone());

    // Old incarnation holds a high-sequence batch.
    h.tx.send(WorkerEvent::Batch {
        worker: id.clone(),
        seq: 900,
        batch: batch(vec![stored(None, vec![77])]),
    })
    .await
    .unwrap();
    tokio::time::sleep(Duration::from_millis(50)).await;

    // Worker removed, then re-added: fresh incarnation, publisher renumbered.
    // `remove_worker` forgets the tracker state before it sends `ForgetRanks`.
    tracker.forget(std::slice::from_ref(&id));
    h.ctrl_tx
        .send(PumpControl::ForgetRanks {
            ranks: vec![id.clone()],
            done: None,
        })
        .await
        .unwrap();
    tokio::time::sleep(Duration::from_millis(50)).await;
    let fresh = tracker.register(std::slice::from_ref(&id));

    h.tx.send(WorkerEvent::Batch {
        worker: id.clone(),
        seq: 1,
        batch: batch(vec![stored(Some(200), vec![300])]),
    })
    .await
    .unwrap();
    tokio::time::sleep(Duration::from_millis(50)).await;
    h.ctrl_tx
        .send(PumpControl::ApplySnapshot {
            obligations: fresh,
            vetted: Box::new(vetted_for(&id, 0)),
        })
        .await
        .unwrap();
    drop(h.tx);
    drop(h.ctrl_tx);
    h.pump.await.unwrap();

    // With a leaked queue, front() is seq 900 against watermark 0 -> spurious
    // gap -> Failed and the graft discarded.
    assert_eq!(
        tracker.state_of(&id),
        Some(BootstrapState::Recovered),
        "a leaked held queue makes the re-added worker read as gapped forever",
    );
    assert!(h
        .tree
        .match_prefix(None, &[100, 200])
        .workers()
        .contains(&id));
}

/// A publisher reset means the engine came back with an empty cache, so
/// the grafted blocks are now false cache hits that nothing will ever
/// evict — the `BlockRemoved` for them was the old publisher's to send.
/// And the dropped splice proof has to be tallied, or the rank's verdict
/// never lands and `bootstrap_rank_total` stops summing to the ranks that
/// finished.
#[tokio::test]
async fn pump_publisher_reset_after_a_graft_clears_the_tree_and_tallies() {
    let id = worker_id("http://w1", 0);
    let tracker = pending_tracker(std::slice::from_ref(&id));
    let h = spawn_pump_with_bootstrap(std::slice::from_ref(&id), Arc::clone(&tracker));

    // Graft with no held batch, so the splice proof is deferred.
    h.ctrl_tx
        .send(PumpControl::ApplySnapshot {
            obligations: obligations(&tracker, std::slice::from_ref(&id)),
            vetted: Box::new(vetted_for(&id, 7)),
        })
        .await
        .unwrap();
    h.tx.send(WorkerEvent::PublisherReset { worker: id.clone() })
        .await
        .unwrap();
    drop(h.tx);
    drop(h.ctrl_tx);
    h.pump.await.unwrap();

    assert!(
        !h.tree
            .match_prefix(None, &[100, 200])
            .workers()
            .contains(&id),
        "a restarted engine holds none of the grafted blocks",
    );
    assert_eq!(
        rank_count(&tracker, RankOutcome::PublisherReset.as_label()),
        1,
        "the discarded proof must land a verdict",
    );
    assert_eq!(tracker.state_of(&id), Some(BootstrapState::Failed));
}

/// Direct test of the pump loop's tree application — no sockets.
#[tokio::test]
async fn pump_applies_block_stored_to_tree() {
    let id = worker_id("http://w1", 0);
    let h = spawn_pump(std::slice::from_ref(&id));
    let (tree, tx, pump) = (h.tree, h.tx, h.pump);

    tx.send(WorkerEvent::Batch {
        worker: id.clone(),
        seq: 1,
        batch: batch(vec![KvCacheEvent::BlockStored(BlockStored {
            lora_name: None,
            cache_salt: None,
            is_bigram: false,

            parent_block_hash: None,
            block_hashes: vec![10, 20, 30],
            token_ids: vec![],
            block_size: 64,
            lora_id: None,
            medium: None,
        })]),
    })
    .await
    .unwrap();
    drop(tx);
    // Don't cancel — let rx.recv() return None naturally so any
    // queued events drain first. (The pump's `biased` select would
    // otherwise preempt unprocessed events on cancel.)
    pump.await.unwrap();

    let m = tree.match_prefix(None, &[10, 20, 30]);
    assert_eq!(m.matched_blocks, 3);
    assert!(m.holds(&id), "tree must hold the worker");
}

/// Regression: hybrid-SSM (Mamba/KDA) workers under EAGLE/MTP report an
/// EAGLE-family `speculative_algorithm` but publish unigram blocks. Queries
/// must hash in the published mode, or no request ever matches the rank that
/// holds its prefix and cache-aware routing degrades to least-load.
#[tokio::test]
async fn pump_learns_unigram_hashing_from_events_despite_eagle_guess() {
    use crate::state::kv_events::{CacheNamespace, RadixTreePrefixProvider};

    let id = worker_id("http://w1", 3);
    let h = spawn_pump(std::slice::from_ref(&id));
    let (tree, tx, pump, oracle) = (h.tree, h.tx, h.pump, h.block_size_oracle);
    // What discovery sets for a worker whose /server_info says EAGLE.
    oracle.try_set(4).unwrap();
    oracle.set_bigram(true);

    let tokens: Vec<u32> = (100..112).collect();
    let stored = CacheNamespace::NONE.block_hashes(&tokens, 4, false);
    assert_ne!(CacheNamespace::NONE.block_hashes(&tokens, 4, true), stored);
    tx.send(WorkerEvent::Batch {
        worker: id.clone(),
        seq: 1,
        batch: batch(vec![KvCacheEvent::BlockStored(BlockStored {
            parent_block_hash: None,
            block_hashes: stored,
            token_ids: tokens.clone(),
            block_size: 4,
            lora_id: None,
            lora_name: None,
            cache_salt: None,
            is_bigram: false,
            medium: None,
        })]),
    })
    .await
    .unwrap();
    drop(tx);
    pump.await.unwrap();

    assert!(!oracle.is_bigram(), "the published unigram mode must win");
    let provider = RadixTreePrefixProvider::new(tree, oracle);
    assert_eq!(
        provider.rank_depths(&tokens, CacheNamespace::NONE, "http://w1"),
        crate::state::kv_events::prefix_provider::RankDepths {
            depths: vec![(3, 3)],
            preferred: None,
            media_winners: vec![],
            query_blocks: 3,
        }
    );
}

/// The pump must carry each event's `medium` into the tree. The engine's
/// write-back sequence for a backed-up block is a host-tagged store
/// followed by a device-tagged removal; applied tier-blind, the removal
/// erased the worker and every repeat of that prefix routed cold for the
/// whole host retention horizon.
#[tokio::test]
async fn pump_keeps_host_backed_block_owned_across_device_eviction() {
    let id = worker_id("http://w1", 0);
    let h = spawn_pump(std::slice::from_ref(&id));
    let (tree, tx, pump) = (h.tree, h.tx, h.pump);

    let stored = |medium: Option<&str>| {
        KvCacheEvent::BlockStored(BlockStored {
            lora_name: None,
            cache_salt: None,
            is_bigram: false,

            parent_block_hash: None,
            block_hashes: vec![10, 20],
            token_ids: vec![],
            block_size: 64,
            lora_id: None,
            medium: medium.map(str::to_owned),
        })
    };
    let removed = |medium: Option<&str>| {
        KvCacheEvent::BlockRemoved(BlockRemoved {
            block_hashes: vec![20],
            medium: medium.map(str::to_owned),
        })
    };
    tx.send(WorkerEvent::Batch {
        worker: id.clone(),
        seq: 1,
        batch: batch(vec![
            stored(Some("GPU")),
            stored(Some("CPU_PINNED")),
            removed(Some("GPU")),
        ]),
    })
    .await
    .unwrap();
    drop(tx);
    pump.await.unwrap();

    let m = tree.match_prefix(None, &[10, 20]);
    assert_eq!(m.matched_blocks, 2, "host copy keeps the block routable");
    assert!(m.holds(&id));
    assert!(!m.device_workers().contains(&id), "device copy is gone");
}

/// The metadata-only gate. Its whole justification is that a structural
/// zero would be read as "the tier stream is not reaching the router" — a
/// different fault with a different fix — so the gate itself needs pinning:
/// inverting it leaves every test green while `/metrics` starts lying.
#[tokio::test]
async fn metrics_source_is_none_only_without_a_local_tree() {
    let http = reqwest::Client::builder().build().unwrap();
    let with_tree = KvEventIndex::new_with_http_and_oracle(http.clone(), BlockSizeOracle::new());
    assert!(
        with_tree.metrics_source().is_some(),
        "a router maintaining its own tree must publish the tier series",
    );
    let metadata_only =
        KvEventIndex::new_metadata_only_with_http_and_oracle(http, BlockSizeOracle::new());
    assert!(
        metadata_only.metrics_source().is_none(),
        "an external-Indexer router must emit nothing rather than a structural zero",
    );
}

/// Every applied event is tallied by kind and medium, blocks included, so
/// the scrape can show the tier stream the tree is consuming. An
/// out-of-order batch is filtered before the tally and must not count.
#[tokio::test]
async fn pump_tallies_applied_events_by_medium() {
    let id = worker_id("http://w1", 0);
    let h = spawn_pump(std::slice::from_ref(&id));
    let (tally, tx, pump) = (h.tally, h.tx, h.pump);

    let stored = |medium: Option<&str>, hashes: Vec<i64>| {
        KvCacheEvent::BlockStored(BlockStored {
            lora_name: None,
            cache_salt: None,
            is_bigram: false,

            parent_block_hash: None,
            block_hashes: hashes,
            token_ids: vec![],
            block_size: 64,
            lora_id: None,
            medium: medium.map(str::to_owned),
        })
    };
    tx.send(WorkerEvent::Batch {
        worker: id.clone(),
        seq: 2,
        batch: batch(vec![
            stored(Some("GPU"), vec![10, 20, 30]),
            stored(Some("CPU_PINNED"), vec![10, 20, 30]),
            KvCacheEvent::BlockRemoved(BlockRemoved {
                block_hashes: vec![30],
                medium: Some("GPU".into()),
            }),
        ]),
    })
    .await
    .unwrap();
    // Out of order: filtered, must not be tallied.
    tx.send(WorkerEvent::Batch {
        worker: id.clone(),
        seq: 1,
        batch: batch(vec![stored(None, vec![99])]),
    })
    .await
    .unwrap();
    // A gap: seq 3 and 4 were dropped in transit. Counted, because a
    // tagged removal now clears only its own tier, so a lost batch can
    // strand a tier the tree will never clear on its own.
    tx.send(WorkerEvent::Batch {
        worker: id.clone(),
        seq: 5,
        batch: batch(vec![KvCacheEvent::AllBlocksCleared]),
    })
    .await
    .unwrap();
    drop(tx);
    pump.await.unwrap();

    assert_eq!(tally.batches_lost(), 2, "seq 3 and 4 never arrived");
    let rows = tally.snapshot();
    let cell = |event: &str, medium: &str| {
        rows.iter()
            .find(|r| r.event == event && r.medium == medium)
            .cloned()
            .expect("cell rendered")
    };
    assert_eq!(cell("block_stored", "GPU").blocks, 3);
    assert_eq!(cell("block_stored", "CPU_PINNED").blocks, 3);
    assert_eq!(cell("block_removed", "GPU").events, 1);
    assert_eq!(
        cell("block_stored", "untagged").events,
        0,
        "the out-of-order batch was filtered before the tally",
    );
    assert_eq!(
        cell("all_blocks_cleared", "untagged").events,
        1,
        "a clear carries no medium and lands on the untagged row",
    );
}

/// A `WorkerEvent::Load` lands in the engine-load table (gauge, no
/// cursor) keyed by the worker URL, and does not touch the tree.
#[tokio::test]
async fn pump_applies_load_to_engine_load_table() {
    let id = worker_id("http://w1", 0);
    let h = spawn_pump(std::slice::from_ref(&id));
    let (tree, engine_reported_load, tx, pump) = (h.tree, h.engine_reported_load, h.tx, h.pump);

    tx.send(WorkerEvent::Load {
        worker: id.clone(),
        load: LoadStat {
            num_running_reqs: 8,
            num_waiting_reqs: 4,
            num_tokens: 0,
            max_total_num_tokens: 0,
            native_cache: None,
            telemetry: None,
        },
    })
    .await
    .unwrap();
    drop(tx);
    pump.await.unwrap();

    let snapshot = engine_reported_load.capture_snapshot(Instant::now());
    let load = snapshot.fresh_load_for_url("http://w1").unwrap();
    assert_eq!(load.num_running_reqs + load.num_waiting_reqs, 12);
    // Load events must not pollute the cache tree.
    assert_eq!(tree.node_count(), 0);
}

/// Out-of-order seq is filtered: a batch with seq <= last_applied is
/// dropped silently and does not mutate the tree.
#[tokio::test]
async fn pump_filters_out_of_order_seq() {
    let id = worker_id("http://w1", 0);
    let h = spawn_pump(std::slice::from_ref(&id));
    let (tree, cursors, tx, pump) = (h.tree, h.cursors, h.tx, h.pump);

    // Apply seq=5 with block 10.
    tx.send(WorkerEvent::Batch {
        worker: id.clone(),
        seq: 5,
        batch: batch(vec![KvCacheEvent::BlockStored(BlockStored {
            lora_name: None,
            cache_salt: None,
            is_bigram: false,

            parent_block_hash: None,
            block_hashes: vec![10],
            token_ids: vec![],
            block_size: 64,
            lora_id: None,
            medium: None,
        })]),
    })
    .await
    .unwrap();
    // Then a duplicate-style seq=3 that tries to remove block 10. Must
    // be dropped.
    tx.send(WorkerEvent::Batch {
        worker: id.clone(),
        seq: 3,
        batch: batch(vec![KvCacheEvent::BlockRemoved(BlockRemoved {
            block_hashes: vec![10],
            medium: None,
        })]),
    })
    .await
    .unwrap();
    drop(tx);
    // Don't cancel — let rx.recv() return None naturally so any
    // queued events drain first. (The pump's `biased` select would
    // otherwise preempt unprocessed events on cancel.)
    pump.await.unwrap();

    let m = tree.match_prefix(None, &[10]);
    assert_eq!(
        m.matched_blocks, 1,
        "out-of-order remove must not undo the prior insert",
    );
    assert_eq!(cursors.lock().get(&id).copied(), Some(5));
}

/// AllBlocksCleared wipes the worker's tree state entirely.
#[tokio::test]
async fn pump_handles_all_blocks_cleared() {
    let id = worker_id("http://w1", 0);
    let h = spawn_pump(std::slice::from_ref(&id));
    let (tree, tx, pump) = (h.tree, h.tx, h.pump);

    tx.send(WorkerEvent::Batch {
        worker: id.clone(),
        seq: 1,
        batch: batch(vec![KvCacheEvent::BlockStored(BlockStored {
            lora_name: None,
            cache_salt: None,
            is_bigram: false,

            parent_block_hash: None,
            block_hashes: vec![1, 2],
            token_ids: vec![],
            block_size: 64,
            lora_id: None,
            medium: None,
        })]),
    })
    .await
    .unwrap();
    tx.send(WorkerEvent::Batch {
        worker: id.clone(),
        seq: 2,
        batch: batch(vec![KvCacheEvent::AllBlocksCleared]),
    })
    .await
    .unwrap();
    drop(tx);
    // Don't cancel — let rx.recv() return None naturally so any
    // queued events drain first. (The pump's `biased` select would
    // otherwise preempt unprocessed events on cancel.)
    pump.await.unwrap();

    let m = tree.match_prefix(None, &[1, 2]);
    assert_eq!(
        m.matched_blocks, 0,
        "AllBlocksCleared must purge the worker"
    );
}

/// The pump drops events whose worker is not in `live_workers`. This
/// is the safety net against the remove-then-pump race: an event
/// queued before `remove_worker` clears the live set must not mutate
/// the tree.
#[tokio::test]
async fn pump_drops_events_from_detached_workers() {
    let live_id = worker_id("http://live", 0);
    let dead_id = worker_id("http://dead", 0);
    let h = spawn_pump(std::slice::from_ref(&live_id));
    let (tree, tx, pump) = (h.tree, h.tx, h.pump);

    // Event from a worker that was never added (or was already
    // removed). Must be dropped.
    tx.send(WorkerEvent::Batch {
        worker: dead_id.clone(),
        seq: 1,
        batch: batch(vec![KvCacheEvent::BlockStored(BlockStored {
            lora_name: None,
            cache_salt: None,
            is_bigram: false,

            parent_block_hash: None,
            block_hashes: vec![42],
            token_ids: vec![],
            block_size: 64,
            lora_id: None,
            medium: None,
        })]),
    })
    .await
    .unwrap();
    // Sanity: a live event still applies.
    tx.send(WorkerEvent::Batch {
        worker: live_id.clone(),
        seq: 1,
        batch: batch(vec![KvCacheEvent::BlockStored(BlockStored {
            lora_name: None,
            cache_salt: None,
            is_bigram: false,

            parent_block_hash: None,
            block_hashes: vec![99],
            token_ids: vec![],
            block_size: 64,
            lora_id: None,
            medium: None,
        })]),
    })
    .await
    .unwrap();
    drop(tx);
    // Don't cancel — let rx.recv() return None naturally so any
    // queued events drain first. (The pump's `biased` select would
    // otherwise preempt unprocessed events on cancel.)
    pump.await.unwrap();

    assert_eq!(tree.match_prefix(None, &[42]).matched_blocks, 0);
    assert_eq!(tree.match_prefix(None, &[99]).matched_blocks, 1);
}

/// `add_worker` must reject a worker whose `EventConfig.block_size`
/// disagrees with the previously-established oracle value. The
/// router cannot hash prompts simultaneously at two block sizes;
/// silently accepting the mismatched worker would destroy
/// cache-aware routing quality for every request.
#[tokio::test]
async fn add_worker_rejects_block_size_mismatch() {
    let index = KvEventIndex::new();
    // First worker establishes block_size=64 via the oracle.
    index.block_size_oracle().try_set(64).unwrap();

    let bad_cfg = EventConfig {
        host: "127.0.0.1".into(),
        port_base: 30100,
        topic: String::new(),
        load_port_base: None,
        load_topic: None,
        replay_port_base: None,
        snapshot_port_base: None,
        block_size: 128,
        dp_size: 1,
        is_bigram: false,
        rank_endpoints: None,
        dp_rank_hosts: Vec::new(),
    };
    index
        .add_worker("http://127.0.0.1:30100", Some(bad_cfg))
        .await;
    assert_eq!(
        index.known_worker_count(),
        0,
        "mismatched worker must not be registered"
    );
    index.shutdown().await;
}

#[tokio::test]
async fn add_worker_seeds_oracle_with_first_block_size() {
    // Without any prior priming, the first worker through `add_worker`
    // should publish its `EventConfig.block_size` into the oracle so
    // subsequent matching workers reconcile and mismatched ones fail.
    let index = KvEventIndex::new();
    assert_eq!(index.block_size_oracle().get(), None);

    // A dp_size=0 cfg short-circuits before the subscriber spawn but
    // still runs through the block-size validation.
    let cfg = EventConfig {
        host: "127.0.0.1".into(),
        port_base: 30200,
        topic: String::new(),
        load_port_base: None,
        load_topic: None,
        replay_port_base: None,
        snapshot_port_base: None,
        block_size: 64,
        dp_size: 0,
        is_bigram: false,
        rank_endpoints: None,
        dp_rank_hosts: Vec::new(),
    };
    index.add_worker("http://127.0.0.1:30200", Some(cfg)).await;
    assert_eq!(index.block_size_oracle().get(), Some(64));
    index.shutdown().await;
}

#[tokio::test]
async fn add_worker_seeds_bigram_flag_from_event_config() {
    // The discovery->routing seam: add_worker must publish
    // EventConfig.is_bigram into the oracle (alongside block_size) so
    // select() picks the bigram hasher for EAGLE workers.
    let index = KvEventIndex::new();
    assert!(!index.block_size_oracle().is_bigram());
    // dp_size=0 short-circuits the subscriber spawn but still runs the seed.
    let cfg = EventConfig {
        host: "127.0.0.1".into(),
        port_base: 30300,
        topic: String::new(),
        load_port_base: None,
        load_topic: None,
        replay_port_base: None,
        snapshot_port_base: None,
        block_size: 64,
        dp_size: 0,
        is_bigram: true,
        rank_endpoints: None,
        dp_rank_hosts: Vec::new(),
    };
    index.add_worker("http://127.0.0.1:30300", Some(cfg)).await;
    assert!(
        index.block_size_oracle().is_bigram(),
        "add_worker must seed the bigram flag from EventConfig"
    );
    index.shutdown().await;
}

#[tokio::test]
async fn metadata_only_mode_keeps_the_load_subscriber() {
    let oracle = BlockSizeOracle::new();
    let index = KvEventIndex::new_metadata_only_with_http_and_oracle(
        reqwest::Client::new(),
        Arc::clone(&oracle),
    );
    let cfg = EventConfig {
        host: "127.0.0.1".into(),
        port_base: 30400,
        topic: "kv-events".into(),
        load_port_base: Some(30410),
        load_topic: Some("load".into()),
        replay_port_base: None,
        snapshot_port_base: None,
        block_size: 64,
        dp_size: 2,
        is_bigram: true,
        rank_endpoints: None,
        dp_rank_hosts: Vec::new(),
    };

    index.add_worker("http://127.0.0.1:30400", Some(cfg)).await;

    assert_eq!(oracle.get(), Some(64));
    assert!(oracle.is_bigram());
    assert_eq!(index.known_worker_count(), 1);
    assert_eq!(index.engine_reported_load().expected_count(), 1);
    index.shutdown().await;
}

/// `remove_worker` clears the worker's engine load and its expected mark,
/// so a re-added worker does not inherit stale load. The worker advertises
/// a load port (no publisher there; the subscriber just retries in the
/// background and is cancelled on remove).
#[tokio::test]
async fn remove_worker_clears_engine_load() {
    let index = KvEventIndex::new();
    let url = "http://127.0.0.1:59123";
    let cfg = EventConfig {
        host: "127.0.0.1".into(),
        port_base: 59123,
        topic: String::new(),
        load_port_base: Some(59223),
        load_topic: Some("load".into()),
        replay_port_base: None,
        snapshot_port_base: None,
        block_size: 64,
        dp_size: 1,
        is_bigram: false,
        rank_endpoints: None,
        dp_rank_hosts: Vec::new(),
    };
    index.add_worker(url, Some(cfg)).await;
    assert_eq!(index.engine_reported_load().expected_count(), 1);

    let now = Instant::now();
    index.engine_reported_load().set(
        url,
        0,
        LoadStat {
            num_running_reqs: 3,
            num_waiting_reqs: 1,
            num_tokens: 0,
            max_total_num_tokens: 0,
            native_cache: None,
            telemetry: None,
        },
        now,
    );
    assert!(index
        .engine_reported_load()
        .capture_snapshot(now)
        .fresh_load_for_url(url)
        .is_some());

    index.remove_worker(url).await;
    assert!(
        index
            .engine_reported_load()
            .capture_snapshot(Instant::now())
            .fresh_load_for_url(url)
            .is_none(),
        "remove_worker must clear engine load"
    );
    assert_eq!(index.engine_reported_load().expected_count(), 0);
    index.shutdown().await;
}

/// `remove_worker` returns only after every rank's tree state is cleared
/// (the pump runs the teardown and signals `done`).
#[tokio::test]
async fn remove_worker_clears_every_rank_before_returning() {
    let index = KvEventIndex::new();
    let url = "http://127.0.0.1:59124";
    let cfg = EventConfig {
        host: "127.0.0.1".into(),
        port_base: 59124,
        topic: String::new(),
        load_port_base: None,
        load_topic: None,
        replay_port_base: None,
        snapshot_port_base: None,
        block_size: 64,
        dp_size: 2,
        is_bigram: false,
        rank_endpoints: None,
        dp_rank_hosts: Vec::new(),
    };
    index.add_worker(url, Some(cfg)).await;

    // Stand in for events the pump already applied for both ranks.
    let tree = index.tree();
    let (r0, r1) = (worker_id(url, 0), worker_id(url, 1));
    tree.insert(&r0, None, &[10, 20]);
    tree.insert(&r1, None, &[30, 40]);
    assert!(tree.match_prefix(None, &[10, 20]).holds(&r0));
    assert!(tree.match_prefix(None, &[30, 40]).holds(&r1));

    // The pump is live, so the teardown below runs on it rather than on
    // the inline fallback.
    assert!(
        index.pump.lock().as_ref().is_some_and(|h| !h.is_finished()),
        "pump task must still be live, or the inline fallback does the teardown",
    );

    index.remove_worker(url).await;

    assert_eq!(
        tree.match_prefix(None, &[10, 20]).matched_blocks,
        0,
        "remove_worker must clear the removed worker's tree state",
    );
    assert_eq!(
        tree.match_prefix(None, &[30, 40]).matched_blocks,
        0,
        "every dp rank of the removed worker must be cleared",
    );
    assert_eq!(tree.node_count(), 0, "cleared chains must prune");
    index.shutdown().await;
}

/// The snapshot client must not follow redirects: a sibling router never
/// redirects this route, so a 3xx is a misconfigured or hostile peer steering
/// the fetch — and its multi-gigabyte buffering budget — at an arbitrary
/// in-cluster URL. The 3xx must land as `FetchAnswer::NoBody` (peer is not a
/// source) with the redirect target never contacted.
///
/// Asserted against the index's OWN client, not a test-local one: reqwest's
/// default policy follows up to ten redirects, so a copy built in the test
/// would prove nothing about the client the sweep and the probe actually use.
#[tokio::test]
async fn snapshot_client_refuses_to_follow_a_redirecting_peer() {
    use crate::state::kv_events::bootstrap::{fetch_snapshot, FetchAnswer, SNAPSHOT_PATH};

    let followed = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let poisoned = Arc::clone(&followed);
    let app = axum::Router::new()
        .route(
            SNAPSHOT_PATH,
            axum::routing::get(|| async {
                (
                    axum::http::StatusCode::FOUND,
                    [(axum::http::header::LOCATION, "/poison")],
                )
            }),
        )
        .route(
            "/poison",
            axum::routing::get(move || {
                let poisoned = Arc::clone(&poisoned);
                async move {
                    poisoned.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                    "gotcha"
                }
            }),
        );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });

    let index = KvEventIndex::new();
    let got = fetch_snapshot(&index.snapshot_http, &base, None)
        .await
        .expect("a refused redirect is an answer, not a transport error");
    assert!(
        matches!(got, FetchAnswer::NoBody(status) if status.is_redirection()),
        "a redirecting peer must read as 'no snapshot here'",
    );
    assert_eq!(
        followed.load(std::sync::atomic::Ordering::SeqCst),
        0,
        "the redirect target must never be contacted",
    );
    index.shutdown().await;
}

/// With multi-node `rank_endpoints` and an active load stream, every rank in
/// `0..dp_size` is expected in `EngineReportedLoadTable`, so a worker whose
/// advertisement covers only some ranks has its engine-load aggregate
/// suppressed (selection falls back to the router-local counter) rather than
/// summed over the discovered subset, which would read misleadingly idle.
#[tokio::test]
async fn partial_multinode_rank_endpoints_suppress_engine_load_aggregate() {
    use crate::state::kv_events::RankEndpoints;
    use std::collections::BTreeMap;

    let index = KvEventIndex::new();
    let url = "http://10.0.1.10:30000";
    let cfg = EventConfig {
        host: "10.0.1.10".into(),
        port_base: 59700,
        topic: String::new(),
        load_port_base: Some(59720),
        load_topic: Some("load".into()),
        replay_port_base: None,
        snapshot_port_base: None,
        block_size: 64,
        dp_size: 2,
        is_bigram: false,
        rank_endpoints: Some(BTreeMap::from([(
            0,
            RankEndpoints {
                endpoint: Some("tcp://10.0.1.10:59700".into()),
                replay_endpoint: None,
                load_endpoint: Some("tcp://10.0.1.10:59720".into()),
            },
        )])),
        dp_rank_hosts: Vec::new(),
    };
    index.add_worker(url, Some(cfg)).await;

    let now = Instant::now();
    index.engine_reported_load().set(
        url,
        0,
        LoadStat {
            num_running_reqs: 3,
            num_waiting_reqs: 1,
            num_tokens: 0,
            max_total_num_tokens: 0,
            native_cache: None,
            telemetry: None,
        },
        now,
    );
    assert!(
        index
            .engine_reported_load()
            .capture_snapshot(now)
            .fresh_load_for_url(url)
            .is_none(),
        "a fresh reading on the only advertised rank must not produce a \
         worker aggregate while ranks 0..dp_size are not all reporting"
    );
    index.shutdown().await;
}

/// A PD decode worker (registered with `subscribe_kv = false`) must neither
/// seed [`BlockSizeOracle`] nor open KV subscriptions — only its engine-load
/// stream — so a decode worker that registers first cannot latch a hash
/// config the prefill fleet never publishes under.
#[tokio::test]
async fn decode_worker_skips_oracle_and_kv_but_keeps_load_stream() {
    let index = KvEventIndex::new();
    let decode_cfg = EventConfig {
        host: "127.0.0.1".into(),
        port_base: 30500,
        topic: String::new(),
        load_port_base: Some(30510),
        load_topic: Some("load".into()),
        replay_port_base: None,
        snapshot_port_base: None,
        block_size: 128,
        dp_size: 1,
        is_bigram: true,
        rank_endpoints: None,
        dp_rank_hosts: Vec::new(),
    };
    index
        .add_worker_with_kv("http://127.0.0.1:30500", Some(decode_cfg), false)
        .await;
    assert_eq!(
        index.block_size_oracle().hash_config(),
        None,
        "a decode worker must not seed the oracle"
    );
    assert_eq!(index.known_worker_count(), 1);
    assert_eq!(
        index.engine_reported_load().expected_count(),
        1,
        "the decode worker's load stream is kept"
    );

    // A decode worker advertising no load stream has nothing to subscribe.
    let bare_decode = EventConfig {
        host: "127.0.0.1".into(),
        port_base: 30520,
        topic: String::new(),
        load_port_base: None,
        load_topic: None,
        replay_port_base: None,
        snapshot_port_base: None,
        block_size: 128,
        dp_size: 1,
        is_bigram: true,
        rank_endpoints: None,
        dp_rank_hosts: Vec::new(),
    };
    index
        .add_worker_with_kv("http://127.0.0.1:30520", Some(bare_decode), false)
        .await;
    assert_eq!(index.known_worker_count(), 1);

    // The real prefill worker still establishes the cluster hash config.
    let prefill_cfg = EventConfig {
        host: "127.0.0.1".into(),
        port_base: 30530,
        topic: String::new(),
        load_port_base: None,
        load_topic: None,
        replay_port_base: None,
        snapshot_port_base: None,
        block_size: 64,
        dp_size: 1,
        is_bigram: false,
        rank_endpoints: None,
        dp_rank_hosts: Vec::new(),
    };
    index
        .add_worker("http://127.0.0.1:30530", Some(prefill_cfg))
        .await;
    assert_eq!(index.block_size_oracle().hash_config(), Some((64, false)));
    assert_eq!(index.known_worker_count(), 2);
    index.shutdown().await;
}

/// Live batches go on while the engine is asked, so its first batch can settle a rank;
/// readiness then still needs the coordinator to hear of the rank.
#[tokio::test]
async fn pump_reports_a_rank_settled_before_its_engine_answered() {
    let id = worker_id("http://w1", 0);
    let tracker = pending_tracker(std::slice::from_ref(&id));
    let mut h = spawn_pump_with_bootstrap(std::slice::from_ref(&id), tracker.clone());
    let live = WorkerEvent::Batch {
        worker: id.clone(),
        seq: 0,
        batch: KvEventBatch {
            ts: 0.0,
            events: vec![],
            attn_dp_rank: None,
        },
    };
    h.tx.send(live).await.unwrap();
    let (worker, state) = (id.clone(), SnapshotStep::None);
    h.tx.send(WorkerEvent::EngineSnapshot { worker, state })
        .await
        .unwrap();
    drop(h.tx);
    drop(h.ctrl_tx);
    h.pump.await.unwrap();
    assert_eq!(tracker.state_of(&id), Some(BootstrapState::Recovered));
    let reported = h.bootstrap_rx.try_recv().expect("reported");
    assert_eq!(reported.obligations[0].0, id);
}

mod late_start {
    use std::sync::atomic::{AtomicI64, Ordering};

    use axum::{routing::get, Json, Router};
    use bytes::Bytes;
    use serde_json::{json, Value};
    use tokio::net::TcpStream;
    use zeromq::{Endpoint, PubSocket, RouterSocket, Socket, SocketRecv, SocketSend, ZmqMessage};

    use super::*;
    use crate::state::kv_events::tree::SnapshotNode;

    /// An engine that cached blocks 11 and 22 before the router started,
    /// and a sibling router whose tree has only block 99 for it.
    struct LateStart {
        url: String,
        peer: String,
        peer_queries: Arc<std::sync::Mutex<Vec<Option<String>>>>,
        publisher: PubSocket,
        /// The engine's own last batch, whether or not it reached the router.
        last_seq: Arc<AtomicI64>,
        /// Makes the live connection silent without closing it; a later one works.
        stall: CancellationToken,
        tasks: [JoinHandle<()>; 3],
    }

    impl LateStart {
        /// `fields` as one msgpack array, with the publisher id inserted at `id_at`.
        fn pack(fields: &[Value], id_at: usize) -> Bytes {
            let mut buf = Vec::new();
            rmp::encode::write_array_len(&mut buf, fields.len() as u32 + 1).unwrap();
            for i in 0..=fields.len() {
                if i == id_at {
                    rmp::encode::write_bin(&mut buf, &[7; 16]).unwrap();
                }
                if let Some(field) = fields.get(i) {
                    rmp_serde::encode::write(&mut buf, field).unwrap();
                }
            }
            buf.into()
        }

        fn store(hash: i64, parent: Option<i64>) -> Value {
            json!({
                "type": "BlockStored", "block_hashes": [hash], "parent_block_hash": parent,
                "token_ids": [1, 2], "block_size": 2, "lora_id": null,
            })
        }

        fn batch_of(event: Value) -> Bytes {
            Self::pack(&[json!(0.0), json!([event]), json!(0)], 3)
        }

        /// Relays connections to `port`, the first one until `stall`.
        async fn relay(port: u16, stall: CancellationToken) -> (u16, JoinHandle<()>) {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let relay_port = listener.local_addr().unwrap().port();
            let relay = tokio::spawn(async move {
                let mut stall = Some(stall);
                loop {
                    let (mut router, _) = listener.accept().await.unwrap();
                    let mut engine = TcpStream::connect(("127.0.0.1", port)).await.unwrap();
                    let stall = stall.take();
                    tokio::spawn(async move {
                        let copy = tokio::io::copy_bidirectional(&mut router, &mut engine);
                        match stall {
                            Some(stall) => {
                                if stall.run_until_cancelled(copy).await.is_none() {
                                    std::future::pending::<()>().await;
                                }
                            }
                            None => drop(copy.await),
                        }
                    });
                }
            });
            (relay_port, relay)
        }

        /// Each of `replies` answers one snapshot request: the engine's `SnapshotStatus`,
        /// the cursor, and a chain of two blocks.
        async fn new(replies: Vec<(u32, i64, [i64; 2])>) -> Self {
            let mut publisher = PubSocket::new();
            let Endpoint::Tcp(_, port) = publisher.bind("tcp://127.0.0.1:0").await.unwrap() else {
                panic!("tcp endpoint");
            };
            let mut snapshots = RouterSocket::new();
            let Endpoint::Tcp(_, snapshot_port) =
                snapshots.bind("tcp://127.0.0.1:0").await.unwrap()
            else {
                panic!("tcp endpoint");
            };
            let last_seq = Arc::new(AtomicI64::new(7));
            let published = Arc::clone(&last_seq);
            let engine = tokio::spawn(async move {
                let mut replies = replies.into_iter();
                loop {
                    let request = snapshots.recv().await.unwrap();
                    let reply_with = |header: [i64; 5]| {
                        let header = header.map(|n| json!(n));
                        let mut reply = ZmqMessage::from(request.get(0).unwrap().clone());
                        reply.push_back(Bytes::new());
                        reply.push_back(Self::pack(&[&header[..], &[json!("")]].concat(), 5));
                        reply
                    };
                    if request.get(2).unwrap().as_ref() == b"cursor" {
                        let cursor = published.load(Ordering::SeqCst);
                        let reply = reply_with([1, 0, cursor, 0, 0]);
                        snapshots.send(reply).await.unwrap();
                        continue;
                    }
                    assert_eq!(request.get(2).unwrap().as_ref(), b"snapshot");
                    let Some((status, cursor, [first, second])) = replies.next() else {
                        continue;
                    };
                    for (index, hash, parent) in [(0, first, None), (1, second, Some(first))] {
                        let mut reply = reply_with([1, status.into(), cursor, index, 2]);
                        reply.push_back(Self::batch_of(Self::store(hash, parent)));
                        snapshots.send(reply).await.unwrap();
                    }
                }
            });

            let stall = CancellationToken::new();
            let (port, relay) = Self::relay(port, stall.clone()).await;
            let info = json!({"kv_events": {
                "publisher": "zmq", "endpoint_host": "127.0.0.1", "endpoint_port_base": port,
                "snapshot_endpoint_port_base": snapshot_port, "topic": "", "block_size": 2,
                "dp_size": 1,
            }});
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let url = format!("http://{}", listener.local_addr().unwrap());
            let app = Router::new().route("/server_info", get(move || async move { Json(info) }));
            let http = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });

            let mut sibling = witness_snapshot(&[(&url, 0, 7)]);
            (sibling.block_size, sibling.producer_ready) = (2, true);
            sibling.nodes = vec![SnapshotNode {
                parent: None,
                block_hash: 99,
                workers: vec![0],
                tiers: vec![],
            }];
            let (peer, peer_queries) = serve_snapshot_sequence(vec![sibling]).await;
            Self {
                url,
                peer,
                peer_queries,
                publisher,
                last_seq,
                stall,
                tasks: [engine, http, relay],
            }
        }

        /// Adds the engine to `index`, publishes batches 7 and 8,
        /// and returns how deep `[11, 22]`, `[33]` and `[99]` then match on it.
        async fn join(&mut self, index: &KvEventIndex) -> [usize; 3] {
            index.add_worker(&self.url, None).await;
            // The PUB socket drops what it sends before the subscription reaches it.
            tokio::time::sleep(Duration::from_millis(500)).await;
            // Both snapshots have cursor 7, so they include the first of these.
            let removed = json!({"type": "BlockRemoved", "block_hashes": [55]});
            self.publish(7, removed).await;
            self.publish(8, Self::store(33, None)).await;
            self.wait_for_depth(index, &[33], 1).await;
            [&[11, 22][..], &[33], &[99]].map(|chain| self.depth(index, chain))
        }

        async fn publish(&mut self, seq: i64, event: Value) {
            let mut live = ZmqMessage::from(Bytes::new());
            live.push_back(Bytes::copy_from_slice(&seq.to_be_bytes()));
            live.push_back(Self::batch_of(event));
            self.publisher.send(live).await.unwrap();
            self.last_seq.store(seq, Ordering::SeqCst);
        }

        /// Skips one interval between cursor requests; the sockets then get real time to answer.
        async fn stay_silent(&self) {
            tokio::time::pause();
            tokio::time::advance(Duration::from_secs(6)).await;
            tokio::time::resume();
            tokio::time::sleep(Duration::from_millis(300)).await;
        }

        /// How deep `chain` matches on the engine.
        fn depth(&self, index: &KvEventIndex, chain: &[i64]) -> usize {
            let depths = index.tree().prefix_depths(None, chain);
            depths.get(&worker_id(&self.url, 0)).copied().unwrap_or(0)
        }

        /// Gives up after 2.5 s; the caller's assertion then shows what is there.
        async fn wait_for_depth(&self, index: &KvEventIndex, chain: &[i64], depth: usize) {
            for _ in 0..50 {
                if self.depth(index, chain) == depth {
                    return;
                }
                tokio::time::sleep(Duration::from_millis(50)).await;
            }
        }
    }

    impl Drop for LateStart {
        fn drop(&mut self) {
            self.tasks.iter().for_each(JoinHandle::abort);
        }
    }

    fn index_with_bootstrap() -> (Arc<BootstrapTracker>, Arc<KvEventIndex>) {
        let tracker = Arc::new(BootstrapTracker::new_with_opts(
            Duration::from_secs(3600),
            Duration::from_secs(60),
            true,
        ));
        let index = KvEventIndex::new_with_bootstrap(
            reqwest::Client::new(),
            BlockSizeOracle::new(),
            Arc::clone(&tracker),
        );
        (tracker, index)
    }

    /// A router that starts after the engine cached blocks takes them from the engine's snapshot,
    /// then follows the live stream from the batch after its cursor.
    #[tokio::test]
    async fn engine_snapshot_seeds_a_router_that_starts_late() {
        let index = KvEventIndex::new();
        let mut late = LateStart::new(vec![(0, 7, [11, 22])]).await;
        assert_eq!(late.join(&index).await, [2, 1, 0]);
        index.shutdown().await;
    }

    /// Live batches reach the tree while the engine leaves a snapshot request unanswered.
    #[tokio::test]
    async fn live_batches_do_not_wait_for_the_engine_snapshot() {
        let index = KvEventIndex::new();
        let mut late = LateStart::new(vec![]).await;
        assert_eq!(late.join(&index).await, [0, 1, 0]);
        index.shutdown().await;
    }

    /// With peer bootstrap on, a rank takes its engine's snapshot and asks no sibling;
    /// siblings, whose trees can have holes, are for an engine with no snapshot to give.
    #[tokio::test]
    async fn engine_snapshot_comes_before_peers() {
        for (status, blocks, asks_peer) in [(0, [2, 1, 0], false), (1, [0, 1, 1], true)] {
            let (tracker, index) = index_with_bootstrap();
            let mut late = LateStart::new(vec![(status, 7, [11, 22])]).await;
            index.peers().replace(vec![late.peer.clone()]);
            assert_eq!(late.join(&index).await, blocks, "engine status {status}");
            let asked = !late.peer_queries.lock().unwrap().is_empty();
            assert_eq!(asked, asks_peer, "engine status {status}");
            // The tracker has `seed_required` on, so this also needs a sweep verdict.
            assert!(tracker.admit_ready(), "engine status {status}");
            index.shutdown().await;
        }
    }

    /// A lost removal leaves a block the engine no longer holds;
    /// the next snapshot clears it, and starts no peer sweep.
    #[tokio::test]
    async fn engine_snapshot_repairs_a_gap_without_replay() {
        let (tracker, index) = index_with_bootstrap();
        let mut late = LateStart::new(vec![(0, 7, [11, 22]), (0, 10, [11, 44])]).await;
        assert_eq!(late.join(&index).await, [2, 1, 0]);
        let sweeps = tracker.sweep_result_counts();

        // Batch 9, which removed 22 and 33, is lost.
        late.publish(10, LateStart::store(44, Some(11))).await;
        late.wait_for_depth(&index, &[33], 0).await;
        late.publish(11, LateStart::store(55, None)).await;
        late.wait_for_depth(&index, &[55], 1).await;
        let chains = [&[11, 22][..], &[33], &[11, 44], &[55]];
        assert_eq!(chains.map(|chain| late.depth(&index, chain)), [1, 0, 2, 1]);
        assert_eq!(tracker.sweep_result_counts(), sweeps);
        index.shutdown().await;
    }

    /// A removal lost right before the engine goes idle, which no later batch reveals,
    /// is found by asking for the engine's cursor, and the next snapshot clears the block.
    #[tokio::test]
    async fn cursor_reveals_a_batch_lost_at_the_end_of_the_stream() {
        let index = KvEventIndex::new();
        let mut late = LateStart::new(vec![(0, 7, [11, 22]), (0, 9, [11, 44])]).await;
        assert_eq!(late.join(&index).await, [2, 1, 0]);

        // Batch 9, which removed 22 and 33 and stored 44, is lost.
        late.last_seq.store(9, Ordering::SeqCst);
        late.stay_silent().await;
        late.stay_silent().await;
        late.wait_for_depth(&index, &[33], 0).await;
        let chains = [&[11, 22][..], &[33], &[11, 44]];
        assert_eq!(chains.map(|chain| late.depth(&index, chain)), [1, 0, 2]);

        // The live stream continues after the snapshot's cursor.
        late.publish(10, LateStart::store(55, None)).await;
        late.wait_for_depth(&index, &[55], 1).await;
        assert_eq!(late.depth(&index, &[55]), 1);
        index.shutdown().await;
    }

    /// A live connection that stays open but delivers nothing is replaced,
    /// and the batches published meanwhile and afterwards reach the tree.
    #[tokio::test]
    async fn moving_cursor_replaces_a_silent_connection() {
        let index = KvEventIndex::new();
        let mut late = LateStart::new(vec![(0, 7, [11, 22]), (0, 10, [11, 44])]).await;
        assert_eq!(late.join(&index).await, [2, 1, 0]);

        late.stall.cancel();
        late.publish(9, LateStart::store(44, Some(11))).await;
        late.stay_silent().await;
        late.publish(
            10,
            json!({"type": "BlockRemoved", "block_hashes": [22, 33]}),
        )
        .await;
        late.stay_silent().await;
        late.stay_silent().await;
        late.wait_for_depth(&index, &[33], 0).await;

        late.publish(11, LateStart::store(55, None)).await;
        late.wait_for_depth(&index, &[55], 1).await;
        let chains = [&[11, 22][..], &[33], &[11, 44], &[55]];
        assert_eq!(chains.map(|chain| late.depth(&index, chain)), [1, 0, 2, 1]);
        index.shutdown().await;
    }
}
