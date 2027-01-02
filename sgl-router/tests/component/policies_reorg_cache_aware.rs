// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use sgl_kv_indexer::{PrefixIndex, PrefixIndexError, PrefixMatch, PrefixOutcome};
use sgl_router::buckets_reorg::{Bucket, BucketGroups, BucketResolver, EngineGroup};
use sgl_router::config::{AffinityConfig, AffinityMode, BalancedBy};
use sgl_router::discovery::{ModelId, WorkerId, WorkerSpec};
use sgl_router::policies_reorg::admission::{Decision, EngineAdmission, EngineMetrics};
use sgl_router::policies_reorg::cache_aware::{CacheAwarePolicy, CacheSource, PrefixMemo};
use sgl_router::policies_reorg::power_of_two::PowerOfTwoPolicy;
use sgl_router::policies_reorg::{PickError, PickRequest, Policy, Stage};
use sgl_router::state::kv_events::{
    compute_block_hashes, compute_block_hashes_bigram, BlockSizeOracle, HashTree, KvWorkerId,
    PeerRegistry, RadixTreePrefixProvider,
};
use sgl_router::state::load_monitor::engine_reported_load::{
    EngineReportedLoadTable, LoadStat, NativeCacheRankLoad,
};
use sgl_router::workers::{EngineProfile, WireProtocol, Worker};

const TOKENS: [u32; 8] = [1, 2, 3, 4, 5, 6, 7, 8];

fn engine(id: &str, active: usize) -> Arc<Worker> {
    let engine = Arc::new(Worker::new(WorkerSpec {
        id: WorkerId(id.into()),
        url: format!("http://{id}"),
        mode: Stage::Plain,
        model_ids: vec![ModelId("m".into())],
        ..Default::default()
    }));
    engine.active_requests.store(active, Ordering::Relaxed);
    engine
}

fn config() -> AffinityConfig {
    AffinityConfig {
        mode: AffinityMode::Prefer,
        cache_affinity_min_matched_tokens: Some(1),
        cache_switch_margin_tokens: 0,
        ..Default::default()
    }
}

fn oracle() -> Arc<BlockSizeOracle> {
    let oracle = BlockSizeOracle::new();
    oracle.try_set(1).unwrap();
    oracle
}

fn local(entries: &[(&Arc<Worker>, usize)]) -> Arc<CacheSource> {
    let tree = Arc::new(HashTree::new());
    let hashes = compute_block_hashes(&TOKENS, 1);
    for (worker, depth) in entries {
        tree.insert(
            &KvWorkerId::new(worker.url.clone(), 0),
            None,
            &hashes[..*depth],
        );
    }
    Arc::new(CacheSource::Local(RadixTreePrefixProvider::new(
        tree,
        oracle(),
    )))
}

fn request(model: &ModelId) -> PickRequest<'_> {
    PickRequest {
        token_ids: Some(&TOKENS),
        ..PickRequest::new(model, Stage::Plain, 8)
    }
}

fn report(
    table: &EngineReportedLoadTable,
    engine: &Worker,
    waiting: u64,
    pending: u64,
    at: Instant,
) {
    table.set(&engine.url, 0, sample(waiting, pending), at);
}

fn sample(waiting: u64, pending: u64) -> LoadStat {
    LoadStat {
        num_running_reqs: 1,
        num_waiting_reqs: waiting,
        num_tokens: 10,
        max_total_num_tokens: 100,
        native_cache: Some(NativeCacheRankLoad {
            num_waiting_uncached_tokens: pending,
            num_total_tokens: 10,
            max_running_requests: 100,
            total_prefill_uncached_tokens: 0,
            total_prefill_busy_us: 0,
        }),
        telemetry: None,
    }
}

#[derive(Debug)]
struct Reject {
    id: &'static str,
    calls: Mutex<Vec<(String, Option<u64>)>>,
}

impl Reject {
    fn new(id: &'static str) -> Arc<Self> {
        Arc::new(Self {
            id,
            calls: Mutex::new(Vec::new()),
        })
    }
}

impl EngineAdmission for Reject {
    fn check(&self, engine: &Worker, metrics: &EngineMetrics) -> Result<Decision, PickError> {
        self.calls
            .lock()
            .unwrap()
            .push((engine.id.0.clone(), metrics.waiting_requests));
        Ok(if engine.id.0 == self.id {
            Decision::Reject("full".into())
        } else {
            Decision::Allow
        })
    }
}

struct Index {
    result: Result<PrefixOutcome, PrefixIndexError>,
    calls: AtomicUsize,
    hashes: Mutex<Vec<Vec<i64>>>,
}

#[tonic::async_trait]
impl PrefixIndex for Index {
    async fn match_prefix(&self, hashes: Vec<i64>) -> Result<PrefixOutcome, PrefixIndexError> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        self.hashes.lock().unwrap().push(hashes);
        tokio::task::yield_now().await;
        self.result.clone()
    }
}

fn remote(
    result: Result<PrefixOutcome, PrefixIndexError>,
    oracle: Arc<BlockSizeOracle>,
) -> (Arc<CacheSource>, Arc<Index>) {
    let index = Arc::new(Index {
        result,
        calls: AtomicUsize::new(0),
        hashes: Mutex::new(Vec::new()),
    });
    (
        Arc::new(CacheSource::Remote {
            index: index.clone(),
            block_size: oracle,
        }),
        index,
    )
}

fn matches(entries: &[(&str, u32)]) -> PrefixOutcome {
    PrefixOutcome::Matched {
        matches: entries
            .iter()
            .map(|(url, depth)| PrefixMatch {
                address: (*url).into(),
                worker_id: "not-a-routing-identity".into(),
                matched_prefix_blocks: *depth,
            })
            .collect(),
        best_prefix_blocks: entries.iter().map(|(_, depth)| *depth).max().unwrap_or(0),
    }
}

fn prefill_engines(pods: usize) -> Vec<Arc<Worker>> {
    (0..pods)
        .map(|i| {
            Arc::new(Worker::with_cb_config(
                WorkerSpec {
                    id: WorkerId(format!("p{i}")),
                    url: format!("http://p{i}"),
                    mode: Stage::Prefill,
                    ..Default::default()
                },
                None,
                EngineProfile {
                    dp_ranks: 4,
                    ..EngineProfile::from(WireProtocol::default())
                },
            ))
        })
        .collect()
}

fn static_peers(count: usize) -> Vec<Arc<PeerRegistry>> {
    (0..count)
        .map(|r| {
            let registry = Arc::new(PeerRegistry::new());
            let urls = (0..count)
                .filter(|&i| i != r)
                .map(|i| format!("http://127.0.0.1:{}", 9000 + i))
                .collect();
            registry.seed_static_at(urls, "127.0.0.1", (9000 + r) as u16);
            registry
        })
        .collect()
}

/// Priority order: explicit `--replica-index/--replica-count` overrides
/// `PeerRegistry`; `PeerRegistry` fallback works when CLI flags are unset
/// (including Pod-only striping without DP); unset + unpositioned keeps the
/// sampled fallback (`no_cache_candidate`) byte-for-byte.
#[tokio::test]
async fn cold_prefill_coordinate_priority_and_unpositioned_fallback() {
    let model = ModelId("m".into());
    let engines = ["a", "b", "c", "d", "e", "f"].map(|id| engine(id, 0));
    let peers = static_peers(3);

    // 1) Explicit CLI coordinates override PeerRegistry (peers[2] would start
    //    at index 2 -> engine "e", while explicit index 0 starts at "a").
    let mut override_policy = CacheAwarePolicy::new(
        local(&[]),
        EngineReportedLoadTable::new(),
        AffinityConfig {
            replica_index: Some(0),
            replica_count: Some(3),
            ..config()
        },
    )
    .unwrap();
    override_policy.peers = Some(peers[2].clone());
    let req = PickRequest {
        stage: Stage::Prefill,
        ..request(&model)
    };
    let pick = override_policy.pick(&engines, &req).await.unwrap();
    assert_eq!(pick.reason, "cold_indexed_striping");
    assert_eq!(pick.engine.id.0, "a");

    // 2) PeerRegistry fallback works when CLI flags are unset (even without DP).
    let mut peer_policy =
        CacheAwarePolicy::new(local(&[]), EngineReportedLoadTable::new(), config()).unwrap();
    peer_policy.peers = Some(peers[2].clone());
    let pick = peer_policy.pick(&engines, &req).await.unwrap();
    assert_eq!(pick.reason, "cold_indexed_striping");
    assert_eq!(pick.engine.id.0, "e");

    // 3) Neither CLI coordinates nor positioned peers -> sampled fallback.
    let mut unpositioned =
        CacheAwarePolicy::new(local(&[]), EngineReportedLoadTable::new(), config()).unwrap();
    unpositioned.peers = Some(Arc::new(PeerRegistry::new()));
    let pick = unpositioned.pick(&engines, &req).await.unwrap();
    assert_eq!(pick.reason, "no_cache_candidate");
}

/// Three replicas stripe cold prefills across `(pod, rank)` deterministically
/// regardless of pool ordering, hitting exact 1.000x balance across all 24 DPs
/// (6 pods x 4 DP) and all 12 DPs (3 pods x 4 DP) via both explicit CLI flags
/// and `PeerRegistry` fallback. Warm hits and keyed misses never emit a cold
/// DP rank or advance the striping cursor.
#[tokio::test]
async fn cold_prefill_stripes_pods_and_ranks_deterministically_across_replicas() {
    let model = ModelId("m".into());
    let peers = static_peers(3);
    for use_cli in [true, false] {
        for (pods, calls) in [(6, 96), (3, 48)] {
            let engines = prefill_engines(pods);
            let routers: Vec<_> = (0..3)
                .map(|r| {
                    let cfg = if use_cli {
                        AffinityConfig {
                            replica_index: Some(r),
                            replica_count: Some(3),
                            ..config()
                        }
                    } else {
                        config()
                    };
                    let mut p = CacheAwarePolicy::new(
                        local(&[(&engines[0], 8)]),
                        EngineReportedLoadTable::new(),
                        cfg,
                    )
                    .unwrap();
                    if !use_cli {
                        p.peers = Some(peers[r].clone());
                    }
                    p
                })
                .collect();
            let mut counts = vec![[0usize; 4]; pods];
            for i in 0..calls {
                let r = i % 3;
                let mut pool = engines.clone();
                pool.rotate_left(r + 1);
                // Warm hits must not emit a cold DP rank or burn a cold turn.
                for tokens in [&TOKENS, &[9; 8]] {
                    let mut memo = PrefixMemo::default();
                    memo.allow_cold_dp_striping = true;
                    memo.reserve_cold_guards = true;
                    let req = PickRequest {
                        prefix: Some(&memo),
                        token_ids: Some(tokens),
                        stage: Stage::Prefill,
                        ..request(&model)
                    };
                    let pick = routers[r].pick(&pool, &req).await.unwrap();
                    let rank = memo
                        .take_cold_reservation()
                        .and_then(|r| r.dp_rank())
                        .map(|r| r as usize);
                    if tokens == &TOKENS {
                        assert_eq!(pick.reason, "cache_candidate");
                        assert_eq!(rank, None);
                        continue;
                    }
                    assert_eq!(pick.reason, "cold_indexed_striping");
                    let pod = engines.iter().position(|e| e.id == pick.engine.id).unwrap();
                    counts[pod][rank.unwrap()] += 1;
                }
            }
            let expected = calls / (pods * 4);
            assert!(
                counts.iter().all(|c| *c == [expected; 4]),
                "use_cli={use_cli} pods={pods} counts={counts:?}"
            );
            // Keyed cold misses still stripe across pods, but never emit a DP rank.
            let mut memo = PrefixMemo::default();
            memo.allow_cold_dp_striping = true;
            memo.reserve_cold_guards = true;
            let keyed = PickRequest {
                prefix: Some(&memo),
                token_ids: Some(&[9; 8]),
                session_key: Some("session-1"),
                stage: Stage::Prefill,
                ..request(&model)
            };
            let pick = routers[0].pick(&engines, &keyed).await.unwrap();
            assert_eq!(pick.reason, "cold_indexed_striping");
            assert!(memo
                .take_cold_reservation()
                .is_some_and(|r| r.dp_rank().is_none()));
        }
    }
}

/// When `dp_size` is a multiple of `replica_count` (e.g. `R=2` or `R=4` surge
/// on 6 pods x 4 DP), `pod_shift` decorrelates starting pods (`R/R` distinct
/// first pods) while preserving an exact `P x D` bijection (`1.000x` balance).
#[tokio::test]
async fn cold_prefill_pod_shift_decorrelates_divisible_replica_counts() {
    let model = ModelId("m".into());
    let engines = prefill_engines(6);
    for replicas in [2usize, 4usize] {
        let routers: Vec<_> = (0..replicas)
            .map(|r| {
                CacheAwarePolicy::new(
                    local(&[]),
                    EngineReportedLoadTable::new(),
                    AffinityConfig {
                        replica_index: Some(r),
                        replica_count: Some(replicas),
                        ..config()
                    },
                )
                .unwrap()
            })
            .collect();
        let mut first_pods = std::collections::HashSet::new();
        let mut counts = vec![[0usize; 4]; 6];
        for i in 0..96 {
            let r = i % replicas;
            let mut memo = PrefixMemo::default();
            memo.allow_cold_dp_striping = true;
            memo.reserve_cold_guards = true;
            let req = PickRequest {
                prefix: Some(&memo),
                stage: Stage::Prefill,
                ..request(&model)
            };
            let pick = routers[r].pick(&engines, &req).await.unwrap();
            assert_eq!(pick.reason, "cold_indexed_striping");
            let pod = engines.iter().position(|e| e.id == pick.engine.id).unwrap();
            let rank = memo
                .take_cold_reservation()
                .and_then(|r| r.dp_rank())
                .unwrap() as usize;
            if i < replicas {
                first_pods.insert(pod);
            }
            counts[pod][rank] += 1;
        }
        assert_eq!(
            first_pods.len(),
            replicas,
            "replicas={replicas} first_pods={first_pods:?}"
        );
        assert!(
            counts.iter().all(|c| *c == [4; 4]),
            "replicas={replicas} counts={counts:?}"
        );
    }
}

/// Cold striping reads only synchronous Router-local in-flight load (pod load
/// primary, DP rank load tie-breaker), skips locally busy pods/ranks without
/// remapping slots, and never consults `EngineReportedLoadSnapshot` -- even when
/// the table is empty or carries adversarial/stale snapshots.
#[tokio::test]
async fn cold_striping_uses_router_local_load_only_and_ignores_engine_snapshots() {
    let model = ModelId("m".into());
    let engines = prefill_engines(4);
    let table = EngineReportedLoadTable::new();
    // Adversarial ZMQ snapshots: claim p0/p2/p3 are heavily queued while p1 is idle.
    let now = Instant::now();
    for (i, e) in engines.iter().enumerate() {
        let mut load = sample(if i == 1 { 0 } else { 50 }, if i == 1 { 0 } else { 50_000 });
        load.num_running_reqs = if i == 1 { 0 } else { 32 };
        for r in 0..4 {
            table.set(&e.url, r, load.clone(), now);
        }
    }
    // Locally, p1 carries 5 in-flight requests and p0 rank 0 carries 1.
    let _busy_p1: Vec<_> = (0..5).map(|_| engines[1].load_guard()).collect();
    let _busy_p0_r0 = engines[0].dp_rank_guard(0);
    let policy = CacheAwarePolicy::new(
        local(&[]),
        table,
        AffinityConfig {
            replica_index: Some(0),
            replica_count: Some(1),
            ..config()
        },
    )
    .unwrap();
    let mut guards = Vec::new();
    let mut counts = vec![[0usize; 4]; 4];
    for _ in 0..6 {
        let mut memo = PrefixMemo::default();
        memo.allow_cold_dp_striping = true;
        memo.reserve_cold_guards = true;
        let req = PickRequest {
            prefix: Some(&memo),
            stage: Stage::Prefill,
            ..request(&model)
        };
        let pick = policy.pick(&engines, &req).await.unwrap();
        assert_eq!(pick.reason, "cold_indexed_striping");
        let pod = engines.iter().position(|e| e.id == pick.engine.id).unwrap();
        let reservation = memo.take_cold_reservation().unwrap();
        let rank = reservation.dp_rank().unwrap() as usize;
        counts[pod][rank] += 1;
        // The reservation holds the pod and rank in-flight guards.
        guards.push(reservation);
    }
    // p1 was locally loaded and skipped despite looking "idle" in ZMQ snapshots.
    assert_eq!(counts[1], [0; 4], "{counts:?}");
    // p0 rank 0 already held a local in-flight request, so p0 picked idle ranks.
    assert_eq!(counts[0][0], 0, "{counts:?}");
    // The 3 idle pods (p0, p2, p3) each received exactly 2 picks.
    assert_eq!(counts[0].iter().sum::<usize>(), 2, "{counts:?}");
    assert_eq!(counts[2].iter().sum::<usize>(), 2, "{counts:?}");
    assert_eq!(counts[3].iter().sum::<usize>(), 2, "{counts:?}");
}

/// `reserve_cold_guards` claims the picked slot's load guards inside the
/// pick, so a second cold pick before any dispatch already sees the first
/// pick's occupancy (the pick-to-dispatch race the reservation closes).
/// Re-picking on the same memo releases the replaced reservation's guards --
/// the state a bucket's version-group retry leaves behind -- and taking then
/// dropping the reservation releases the rest.
#[tokio::test]
async fn cold_reservation_counts_at_pick_time_and_releases_on_replace_and_drop() {
    let model = ModelId("m".into());
    let engines = prefill_engines(3);
    let policy = CacheAwarePolicy::new(
        local(&[]),
        EngineReportedLoadTable::new(),
        AffinityConfig {
            replica_index: Some(0),
            replica_count: Some(1),
            ..config()
        },
    )
    .unwrap();
    // With p0 busy, both picks' minimum is decided by load, not the cursor:
    // without the reservation the second pick would also see p1 idle.
    let _busy = engines[0].load_guard();
    let mut memo = PrefixMemo::default();
    memo.reserve_cold_guards = true;
    memo.allow_cold_dp_striping = true;
    let req = PickRequest {
        prefix: Some(&memo),
        stage: Stage::Prefill,
        ..request(&model)
    };
    let first = policy.pick(&engines, &req).await.unwrap();
    assert_eq!(first.reason, "cold_indexed_striping");
    assert_eq!(first.engine.id.0, "p1");
    assert_eq!(engines[1].router_inflight_load(), 1);
    // The reservation stays on the memo, so read the chosen rank off the guard.
    let rank = (0..4)
        .find(|&r| engines[1].dp_rank_inflight(r) == 1)
        .expect("first cold pick holds a rank guard");

    let second = policy.pick(&engines, &req).await.unwrap();
    assert_eq!(second.engine.id.0, "p2");
    let second_rank = (0..4)
        .find(|&r| engines[2].dp_rank_inflight(r) == 1)
        .expect("second cold pick holds a rank guard");
    // Replacing the reservation released the first pick's guards.
    assert_eq!(engines[1].router_inflight_load(), 0);
    assert_eq!(engines[1].dp_rank_inflight(rank), 0);
    assert_eq!(engines[2].router_inflight_load(), 1);

    let reservation = memo.take_cold_reservation().expect("second pick reserved");
    assert_eq!(reservation.dp_rank(), Some(second_rank));
    assert!(
        memo.take_cold_reservation().is_none(),
        "take empties the memo"
    );
    assert_eq!(
        engines[2].router_inflight_load(),
        1,
        "take hands the guards off"
    );
    drop(reservation);
    assert_eq!(engines[2].router_inflight_load(), 0);
    assert_eq!(engines[2].dp_rank_inflight(second_rank), 0);

    // With reservations off, picks leave no occupancy behind.
    let memo = PrefixMemo::default();
    let req = PickRequest {
        prefix: Some(&memo),
        stage: Stage::Prefill,
        ..request(&model)
    };
    let third = policy.pick(&engines, &req).await.unwrap();
    assert_eq!(third.reason, "cold_indexed_striping");
    assert!(memo.take_cold_reservation().is_none());
    assert!(engines
        .iter()
        .skip(1)
        .all(|e| e.router_inflight_load() == 0));
}

#[tokio::test]
async fn queue_spill_needs_fresh_estimates_and_waits_for_the_next_report() {
    let engines = ["owner", "idle", "warm", "busy", "full"].map(|id| engine(id, 0));
    let table = EngineReportedLoadTable::new();
    let mut policy = CacheAwarePolicy::new(
        local(&[(&engines[0], 8), (&engines[2], 4)]),
        table.clone(),
        AffinityConfig {
            mode: AffinityMode::Balanced,
            balanced_by: BalancedBy::QueueMs,
            ..config()
        },
    )
    .unwrap();
    policy.admission = Reject::new("full");
    let model = ModelId("m".into());
    let req = PickRequest {
        stage: Stage::Prefill,
        ..request(&model)
    };
    let pick = || async {
        let choice = policy.pick(&engines, &req).await.unwrap();
        choice.engine.id.0.clone()
    };
    let update = |i: usize, ms, at| {
        let e = &engines[i];
        report(&table, e, 0, 0, at);
        // One token per millisecond, so pending tokens equal queue time.
        let mut next = sample(0, ms);
        let rank = next.native_cache.as_mut().unwrap();
        rank.total_prefill_uncached_tokens = 1000;
        rank.total_prefill_busy_us = 1_000_000;
        table.set(&e.url, 0, next, at);
    };
    let now = Instant::now;
    update(0, 5000, now());
    update(1, 0, now() - Duration::from_secs(60));
    report(&table, &engines[2], 0, 0, now());
    update(3, 2500, now());
    update(4, 0, now());
    assert_eq!(pick().await, "owner"); // stale, unknown, factor equality, rejected
    update(1, 0, now());
    update(2, 0, now());
    update(0, 1500, now());
    assert_eq!(pick().await, "owner"); // gap equality
    update(0, 5000, now());
    assert_eq!(pick().await, "warm"); // deeper confirmed prefix breaks the tie
    assert_eq!(pick().await, "idle");
    assert_eq!(pick().await, "owner");
    update(1, 0, now());
    assert_eq!(pick().await, "idle");
}

#[tokio::test]
async fn local_prefix_wins_within_group_and_threshold_misses_use_load() {
    let engines = [
        engine("deep", 9),
        engine("shallow", 0),
        engine("outside", 0),
    ];
    let source = local(&[(&engines[0], 7), (&engines[1], 4), (&engines[2], 8)]);
    let model = ModelId("m".into());
    for (minimum, ratio, expected) in [(Some(1), None, 0), (Some(8), None, 1), (None, Some(0.9), 1)]
    {
        let policy = CacheAwarePolicy::new(
            source.clone(),
            EngineReportedLoadTable::new(),
            AffinityConfig {
                cache_affinity_min_matched_tokens: minimum,
                cache_affinity_min_match_ratio: ratio,
                ..config()
            },
        )
        .unwrap();
        for stage in [Stage::Plain, Stage::Prefill] {
            let request = PickRequest {
                stage,
                ..request(&model)
            };
            let pick = policy.pick(&engines[..2], &request).await.unwrap();
            assert!(Arc::ptr_eq(&pick.engine, &engines[expected]));
        }
    }
}

#[tokio::test]
async fn shared_partial_prefix_allows_a_cold_worker_to_warm_up() {
    let engines = [engine("a", 8), engine("b", 9), engine("cold", 0)];
    let model = ModelId("m".into());
    for (left, right, ratio, expected) in [
        (4, 4, None, "cold"),
        (4, 3, None, "a"),
        (7, 4, None, "a"),
        (5, 5, None, "a"),
        (4, 4, Some(0.2), "a"),
    ] {
        let policy = CacheAwarePolicy::new(
            local(&[(&engines[0], left), (&engines[1], right)]),
            EngineReportedLoadTable::new(),
            AffinityConfig {
                cache_affinity_min_match_ratio: ratio,
                ..config()
            },
        )
        .unwrap();
        for stage in [Stage::Plain, Stage::Prefill] {
            let req = PickRequest {
                stage,
                ..request(&model)
            };
            let pick = policy.pick(&engines, &req).await.unwrap();
            assert_eq!(
                pick.engine.id.0, expected,
                "{stage:?} {left} {right} {ratio:?}"
            );
            if expected == "cold" {
                assert_eq!(pick.reason, "affinity_load");
            }
        }
    }
}

#[tokio::test]
async fn shared_prefix_keeps_owner_when_cold_engine_ties_or_fails_admission() {
    let engines = [engine("a", 2), engine("b", 2), engine("cold", 2)];
    let model = ModelId("m".into());
    let mut policy = CacheAwarePolicy::new(
        local(&[(&engines[0], 4), (&engines[1], 4)]),
        EngineReportedLoadTable::new(),
        config(),
    )
    .unwrap();
    let pick = policy.pick(&engines, &request(&model)).await.unwrap();
    assert_eq!(pick.engine.id.0, "a");
    engines[1].active_requests.store(3, Ordering::Relaxed);
    let pick = policy.pick(&engines, &request(&model)).await.unwrap();
    assert_eq!(pick.engine.id.0, "cold");
    engines[2].active_requests.store(0, Ordering::Relaxed);
    policy.admission = Reject::new("cold");
    let pick = policy.pick(&engines, &request(&model)).await.unwrap();
    assert_eq!(pick.engine.id.0, "a");
}

#[tokio::test]
async fn cold_engine_without_reports_competes_on_local_load_with_every_owner() {
    let engines = [
        engine("a", 8),
        engine("b", 0),
        engine("c", 9),
        engine("cold", 1),
    ];
    let table = EngineReportedLoadTable::new();
    let now = Instant::now();
    for (i, engine) in engines[..3].iter().enumerate() {
        report(&table, engine, i as u64, 0, now);
    }
    let policy = CacheAwarePolicy::new(
        local(&[(&engines[0], 4), (&engines[1], 4), (&engines[2], 4)]),
        table,
        config(),
    )
    .unwrap();
    let model = ModelId("m".into());
    // Reports rank a first, but b has less local work than the unreported engine.
    let pick = policy.pick(&engines, &request(&model)).await.unwrap();
    assert_eq!(pick.engine.id.0, "a");
}

#[tokio::test]
async fn remote_urls_are_exact_duplicate_depths_merge_and_block_counts_are_capped() {
    let engines = [engine("a", 9), engine("b", 0)];
    let (source, _) = remote(
        Ok(matches(&[
            ("http://a", 1),
            ("http://a", u32::MAX),
            ("http://b/", u32::MAX),
        ])),
        oracle(),
    );
    let policy = CacheAwarePolicy::new(
        source,
        EngineReportedLoadTable::new(),
        AffinityConfig {
            cache_affinity_min_match_ratio: Some(1.0),
            ..config()
        },
    )
    .unwrap();
    let model = ModelId("m".into());
    assert_eq!(
        policy
            .pick(&engines, &request(&model))
            .await
            .unwrap()
            .engine
            .id
            .0,
        "a"
    );
}

#[tokio::test]
async fn memo_reuses_io_but_reruns_admission_and_group_selection() {
    let engines = [engine("a", 0), engine("b", 0)];
    let (source, index) = remote(Ok(matches(&[("http://a", 8), ("http://b", 7)])), oracle());
    let mut policy =
        CacheAwarePolicy::new(source.clone(), EngineReportedLoadTable::new(), config()).unwrap();
    let admission = Reject::new("a");
    policy.admission = admission.clone();
    let memo = PrefixMemo::default();
    let model = ModelId("m".into());
    let request = PickRequest {
        prefix: Some(&memo),
        ..request(&model)
    };
    assert!(matches!(
        policy.pick(&engines[..1], &request).await,
        Err(PickError::NoAdmissibleEngine(_))
    ));
    assert_eq!(
        policy
            .pick(&engines[1..], &request)
            .await
            .unwrap()
            .engine
            .id
            .0,
        "b"
    );
    assert_eq!(
        policy.pick(&engines, &request).await.unwrap().engine.id.0,
        "b"
    );
    assert_eq!(index.calls.load(Ordering::Relaxed), 1);
    assert_eq!(admission.calls.lock().unwrap().len(), 4);
    // A second namespace in the same request must query its own backend.
    let (other, other_index) = remote(Ok(matches(&[("http://a", 8)])), oracle());
    let policy = CacheAwarePolicy::new(other, EngineReportedLoadTable::new(), config()).unwrap();
    assert_eq!(
        policy.pick(&engines, &request).await.unwrap().engine.id.0,
        "a"
    );
    assert_eq!(other_index.calls.load(Ordering::Relaxed), 1);
}

#[tokio::test]
async fn concurrent_picks_share_one_query_and_new_requests_query_again() {
    let engines = [engine("a", 0)];
    let (source, index) = remote(Ok(PrefixOutcome::Empty), oracle());
    let policy = CacheAwarePolicy::new(source, EngineReportedLoadTable::new(), config()).unwrap();
    let model = ModelId("m".into());
    let memo = PrefixMemo::default();
    let request = PickRequest {
        prefix: Some(&memo),
        ..request(&model)
    };
    let (left, right) = tokio::join!(
        policy.pick(&engines, &request),
        policy.pick(&engines, &request)
    );
    assert!(left.is_ok() && right.is_ok());
    assert_eq!(index.calls.load(Ordering::Relaxed), 1);
    let next = PrefixMemo::default();
    policy
        .pick(
            &engines,
            &PickRequest {
                prefix: Some(&next),
                ..request
            },
        )
        .await
        .unwrap();
    assert_eq!(index.calls.load(Ordering::Relaxed), 2);
}

#[tokio::test]
async fn unavailable_index_falls_back_but_rejected_queries_fail() {
    let engines = [engine("a", 9), engine("b", 0)];
    let model = ModelId("m".into());
    for error in [
        PrefixIndexError::Timeout,
        PrefixIndexError::Unreachable,
        PrefixIndexError::Overloaded,
        PrefixIndexError::QueryTooLarge,
        PrefixIndexError::Rejected(sgl_kv_indexer::RpcCode::InvalidArgument),
    ] {
        let rejected = matches!(error, PrefixIndexError::Rejected(_));
        let (source, index) = remote(Err(error), oracle());
        let policy =
            CacheAwarePolicy::new(source, EngineReportedLoadTable::new(), config()).unwrap();
        let memo = PrefixMemo::default();
        let request = PickRequest {
            prefix: Some(&memo),
            ..request(&model)
        };
        let result = policy.pick(&engines, &request).await;
        if rejected {
            assert!(matches!(result, Err(PickError::InvalidSignal(_))));
        } else {
            assert_eq!(result.unwrap().engine.id.0, "b");
            policy.pick(&engines, &request).await.unwrap();
        }
        assert_eq!(index.calls.load(Ordering::Relaxed), 1);
    }
}

#[tokio::test]
async fn missing_tokens_or_block_size_skip_io_and_bigram_hashes_match_workers() {
    let engines = [engine("a", 0)];
    let model = ModelId("m".into());
    let (source, index) = remote(Ok(PrefixOutcome::Empty), BlockSizeOracle::new());
    let policy = CacheAwarePolicy::new(source, EngineReportedLoadTable::new(), config()).unwrap();
    policy.pick(&engines, &request(&model)).await.unwrap();
    assert_eq!(index.calls.load(Ordering::Relaxed), 0);
    let oracle = oracle();
    oracle.set_bigram(true);
    let (source, index) = remote(Ok(PrefixOutcome::Empty), oracle);
    let policy = CacheAwarePolicy::new(source, EngineReportedLoadTable::new(), config()).unwrap();
    policy
        .pick(&engines, &PickRequest::new(&model, Stage::Plain, 8))
        .await
        .unwrap();
    assert_eq!(index.calls.load(Ordering::Relaxed), 0);
    policy.pick(&engines, &request(&model)).await.unwrap();
    assert_eq!(
        index.hashes.lock().unwrap()[0],
        compute_block_hashes_bigram(&TOKENS, 1)
    );
}

#[tokio::test]
async fn balanced_affinity_requires_both_thresholds_and_fresh_load() {
    let engines = [engine("owner", 0), engine("cold", 9)];
    let model = ModelId("m".into());
    for (mode, a, b, stale, expected) in [
        (AffinityMode::Prefer, 100, 1, false, "owner"),
        (AffinityMode::Balanced, 100, 50, false, "owner"),
        (AffinityMode::Balanced, 10, 0, false, "owner"),
        (AffinityMode::Balanced, 100, 40, false, "cold"),
        // The cold engine would also prefill the owner's 8 cached tokens:
        // 100 vs 45 + 8 misses the factor, and 20 vs 5 + 8 misses the gap.
        (AffinityMode::Balanced, 100, 45, false, "owner"),
        (AffinityMode::Balanced, 20, 5, false, "owner"),
        (AffinityMode::Balanced, 100, 40, true, "owner"),
    ] {
        let table = EngineReportedLoadTable::new();
        report(&table, &engines[0], 5, a, Instant::now());
        report(
            &table,
            &engines[1],
            1,
            b,
            Instant::now()
                - if stale {
                    Duration::from_secs(3600)
                } else {
                    Duration::ZERO
                },
        );
        let policy = CacheAwarePolicy::new(
            local(&[(&engines[0], 8)]),
            table,
            AffinityConfig {
                mode,
                load_factor: 2.0,
                load_gap: Some(10),
                ..config()
            },
        )
        .unwrap();
        assert_eq!(
            policy
                .pick(&engines, &request(&model))
                .await
                .unwrap()
                .engine
                .id
                .0,
            expected
        );
    }
}

#[tokio::test]
async fn balanced_charges_capped_out_prefix_holders_only_their_uncached_tokens() {
    // The candidate cap keeps only the owner, but the alternative holds 7 of 8
    // tokens: 20 vs 5 + 1 switches, where charging the whole prompt would not.
    // Pins load_factor so the assertion is about what each side is charged.
    let engines = [engine("owner", 0), engine("warm", 9)];
    let model = ModelId("m".into());
    let table = EngineReportedLoadTable::new();
    report(&table, &engines[0], 0, 20, Instant::now());
    report(&table, &engines[1], 0, 5, Instant::now());
    let policy = CacheAwarePolicy::new(
        local(&[(&engines[0], 8), (&engines[1], 7)]),
        table,
        AffinityConfig {
            mode: AffinityMode::Balanced,
            load_factor: 2.0,
            load_gap: Some(10),
            cache_candidate_min_workers: 1,
            ..config()
        },
    )
    .unwrap();
    assert_eq!(
        policy
            .pick(&engines, &request(&model))
            .await
            .unwrap()
            .engine
            .id
            .0,
        "warm"
    );
}

#[tokio::test]
async fn balanced_credits_the_prefix_once_per_batch() {
    // A 16-token batch whose longest prompt the owner fully caches: 30 + 8 vs
    // 0 + 16 switches, where crediting the whole batch (30 vs 16) would not.
    // Pins load_factor so the assertion is about what each side is charged.
    let engines = [engine("owner", 0), engine("cold", 9)];
    let model = ModelId("m".into());
    let table = EngineReportedLoadTable::new();
    report(&table, &engines[0], 0, 30, Instant::now());
    report(&table, &engines[1], 0, 0, Instant::now());
    let policy = CacheAwarePolicy::new(
        local(&[(&engines[0], 8)]),
        table,
        AffinityConfig {
            mode: AffinityMode::Balanced,
            load_factor: 2.0,
            load_gap: Some(10),
            ..config()
        },
    )
    .unwrap();
    let request = PickRequest {
        total_input_tokens: 16,
        ..request(&model)
    };
    assert_eq!(
        policy.pick(&engines, &request).await.unwrap().engine.id.0,
        "cold"
    );
}

#[tokio::test]
async fn balanced_by_running_requests_uses_basic_load_and_default_gap() {
    let engines = [engine("owner", 0), engine("cold", 9)];
    let model = ModelId("m".into());
    // Default gap is 4 requests; no native load is reported, and the owner's
    // cached prefix does not count.
    for (owner, cold, expected) in [
        (10, Some(2), "cold"),
        (10, Some(6), "owner"),
        (4, Some(0), "owner"),
        (10, None, "owner"),
    ] {
        let table = EngineReportedLoadTable::new();
        for (engine, running) in [(&engines[0], Some(owner)), (&engines[1], cold)] {
            let Some(running) = running else { continue };
            table.set(
                &engine.url,
                0,
                LoadStat {
                    num_running_reqs: running,
                    num_waiting_reqs: 0,
                    num_tokens: 10,
                    max_total_num_tokens: 100,
                    native_cache: None,
                    telemetry: None,
                },
                Instant::now(),
            );
        }
        let policy = CacheAwarePolicy::new(
            local(&[(&engines[0], 8)]),
            table,
            AffinityConfig {
                mode: AffinityMode::Balanced,
                balanced_by: BalancedBy::RunningRequests,
                ..config()
            },
        )
        .unwrap();
        assert_eq!(
            policy
                .pick(&engines, &request(&model))
                .await
                .unwrap()
                .engine
                .id
                .0,
            expected
        );
    }
}

#[tokio::test]
async fn rejected_owner_falls_back_but_rejected_alternative_preserves_affinity() {
    let engines = [engine("owner", 0), engine("cold", 9)];
    let model = ModelId("m".into());
    for (reject, expected) in [("owner", "cold"), ("cold", "owner")] {
        let table = EngineReportedLoadTable::new();
        report(&table, &engines[0], 5, 100, Instant::now());
        report(&table, &engines[1], 0, 0, Instant::now());
        let mut policy = CacheAwarePolicy::new(
            local(&[(&engines[0], 8)]),
            table,
            AffinityConfig {
                mode: AffinityMode::Balanced,
                load_gap: Some(10),
                ..config()
            },
        )
        .unwrap();
        policy.admission = Reject::new(reject);
        assert_eq!(
            policy
                .pick(&engines, &request(&model))
                .await
                .unwrap()
                .engine
                .id
                .0,
            expected
        );
    }
}

#[tokio::test]
async fn candidate_cap_is_applied_before_admission() {
    let engines = [engine("deep", 9), engine("shallow", 0)];
    let model = ModelId("m".into());
    let mut policy = CacheAwarePolicy::new(
        local(&[(&engines[0], 8), (&engines[1], 7)]),
        EngineReportedLoadTable::new(),
        AffinityConfig {
            cache_candidate_min_workers: 1,
            cache_candidate_max_workers: 1,
            ..config()
        },
    )
    .unwrap();
    let admission = Reject::new("deep");
    policy.admission = admission.clone();
    assert_eq!(
        policy
            .pick(&engines, &request(&model))
            .await
            .unwrap()
            .engine
            .id
            .0,
        "shallow"
    );
    assert_eq!(admission.calls.lock().unwrap().len(), 2);
}

#[tokio::test]
async fn decode_group_and_invalid_configuration_are_rejected() {
    let source = local(&[]);
    for invalid in [
        AffinityConfig {
            cache_candidate_min_workers: 0,
            ..config()
        },
        AffinityConfig {
            cache_candidate_ratio: f64::NAN,
            ..config()
        },
        AffinityConfig {
            saturation_queue_floor: Some(1),
            ..config()
        },
    ] {
        assert!(matches!(
            CacheAwarePolicy::new(source.clone(), EngineReportedLoadTable::new(), invalid),
            Err(PickError::InvalidConfiguration(_))
        ));
    }
    let policy =
        Arc::new(CacheAwarePolicy::new(source, EngineReportedLoadTable::new(), config()).unwrap());
    let model = ModelId("m".into());
    assert!(matches!(
        policy
            .pick(
                &[engine("a", 0)],
                &PickRequest::new(&model, Stage::Decode, 8)
            )
            .await,
        Err(PickError::InvalidConfiguration(_))
    ));
    let pd = |prefill: Arc<dyn Policy>, decode: Arc<dyn Policy>| {
        Bucket::new(
            "pd",
            BucketGroups::Pd {
                prefill: EngineGroup::new(prefill),
                decode: EngineGroup::new(decode),
            },
        )
    };
    let load = Arc::new(PowerOfTwoPolicy::new(EngineReportedLoadTable::new()));
    assert!(matches!(
        BucketResolver::new(vec![pd(load.clone(), policy.clone())]),
        Err(PickError::InvalidConfiguration(_))
    ));
    assert!(BucketResolver::new(vec![pd(policy, load)]).is_ok());
}

#[tokio::test]
async fn remembered_media_placement_is_a_hit_below_the_token_floor() {
    const IMAGE: u32 = 9_999;
    let prompt: Vec<u32> = vec![
        1,
        2,
        3,
        IMAGE,
        sgl_router::tokenizer::MEDIA_TAG_MARK,
        50,
        51,
        60,
        61,
        62,
    ];
    // The owner is busier, so load alone would pick the other engine.
    let owner = engine("owner", 5);
    let other = engine("other", 0);
    let provider = |remember: bool| {
        let tree = Arc::new(HashTree::new());
        tree.media().enable(Duration::from_secs(1_800));
        tree.media_ranks().enable(Duration::from_secs(1_800));
        tree.set_media_tokens(vec![IMAGE]);
        let hashes = compute_block_hashes(&prompt, 1);
        for (worker, depth) in [(&owner, 3), (&other, 2)] {
            tree.insert(
                &KvWorkerId::new(worker.url.clone(), 0),
                None,
                &hashes[..depth],
            );
        }
        let provider = RadixTreePrefixProvider::new(tree, oracle());
        if remember {
            // Turn 1 went to the owner.
            let first = provider
                .match_request_tokens(&prompt, &Default::default())
                .expect("lookup");
            provider.record_route(&first, &owner.url);
        }
        Arc::new(CacheSource::Local(provider))
    };
    let model = ModelId("m".into());
    let engines = [Arc::clone(&owner), Arc::clone(&other)];
    let request = PickRequest {
        token_ids: Some(&prompt),
        ..PickRequest::new(&model, Stage::Plain, 300)
    };
    let policy = |source| {
        CacheAwarePolicy::new(
            source,
            EngineReportedLoadTable::new(),
            AffinityConfig {
                cache_affinity_min_matched_tokens: Some(1_024),
                ..config()
            },
        )
        .unwrap()
    };

    let pick = policy(provider(true))
        .pick(&engines, &request)
        .await
        .unwrap();
    assert!(Arc::ptr_eq(&pick.engine, &owner), "{}", pick.engine.id.0);
    // No placement remembered: the shared text alone is under the floor.
    let pick = policy(provider(false))
        .pick(&engines, &request)
        .await
        .unwrap();
    assert!(Arc::ptr_eq(&pick.engine, &other), "{}", pick.engine.id.0);
}

/// Replica coordinates near `usize::MAX` pass `index < count` yet would
/// overflow `index * len` in `usize`; the widened stripe math must keep
/// picking engines instead of panicking in debug builds.
#[tokio::test]
async fn cold_striping_survives_extreme_replica_coordinates() {
    let engines: Vec<Arc<Worker>> = ["a", "b", "c", "d", "e", "f"]
        .iter()
        .map(|id| engine(id, 0))
        .collect();
    let model = ModelId("m".into());
    let policy = CacheAwarePolicy::new(
        local(&[]),
        EngineReportedLoadTable::new(),
        AffinityConfig {
            replica_index: Some(usize::MAX - 1),
            replica_count: Some(usize::MAX),
            ..config()
        },
    )
    .unwrap();
    for _ in 0..6 {
        let request = PickRequest {
            stage: Stage::Prefill,
            ..request(&model)
        };
        let pick = policy.pick(&engines, &request).await.unwrap();
        assert_eq!(pick.reason, "cold_indexed_striping");
    }
}

/// The policy constructor is the last line of defense for coordinates built
/// without the CLI's checks: an index at or past the count, or a lone half of
/// the pair, must be refused rather than stripe from a bogus offset.
#[tokio::test]
async fn replica_coordinates_are_validated_by_the_constructor() {
    for (index, count) in [
        (Some(3), Some(3)),
        (Some(4), Some(3)),
        (Some(0), None),
        (None, Some(3)),
    ] {
        let result = CacheAwarePolicy::new(
            local(&[]),
            EngineReportedLoadTable::new(),
            AffinityConfig {
                replica_index: index,
                replica_count: count,
                ..config()
            },
        );
        assert!(result.is_err(), "accepted index {index:?} count {count:?}");
    }
}

/// Three replicas with `--replica-index 0/1/2 --replica-count 3` stripe a cold
/// burst deterministically: after each replica places six cold prefills on an
/// idle six-engine pool, every engine holds exactly three, whatever order the
/// pool was presented in.
#[tokio::test]
async fn cold_prefill_stripes_deterministically_across_replicas() {
    let engines: Vec<Arc<Worker>> = ["a", "b", "c", "d", "e", "f"]
        .iter()
        .map(|id| engine(id, 0))
        .collect();
    let source = local(&[]);
    let model = ModelId("m".into());
    let mut counts = std::collections::HashMap::new();
    for index in 0..3 {
        let policy = CacheAwarePolicy::new(
            source.clone(),
            EngineReportedLoadTable::new(),
            AffinityConfig {
                replica_index: Some(index),
                replica_count: Some(3),
                ..config()
            },
        )
        .unwrap();
        // Each replica sees the pool in a different order; the URL sort
        // inside the policy makes the stripe identical regardless.
        let mut pool = engines.clone();
        pool.rotate_left(index + 1);
        for _ in 0..6 {
            let request = PickRequest {
                stage: Stage::Prefill,
                ..request(&model)
            };
            let pick = policy.pick(&pool, &request).await.unwrap();
            assert_eq!(pick.reason, "cold_indexed_striping");
            *counts.entry(pick.engine.id.0.clone()).or_insert(0) += 1;
        }
    }
    assert_eq!(counts.len(), 6, "{counts:?}");
    assert!(counts.values().all(|&n| n == 3), "{counts:?}");
}

/// A partial stripe pins the cross-replica decorrelation itself, which the
/// saturating six-pick test above cannot: with fewer picks per replica than
/// engines, 3 replicas x 2 cold picks over 6 engines land on every engine
/// exactly once only if each replica applies its own offset over the same
/// URL-sorted order.
#[tokio::test]
async fn partial_cold_stripe_tiles_exactly_across_replicas() {
    let engines: Vec<Arc<Worker>> = ["a", "b", "c", "d", "e", "f"]
        .iter()
        .map(|id| engine(id, 0))
        .collect();
    let source = local(&[]);
    let model = ModelId("m".into());
    let mut counts = std::collections::HashMap::new();
    for index in 0..3 {
        let policy = CacheAwarePolicy::new(
            source.clone(),
            EngineReportedLoadTable::new(),
            AffinityConfig {
                replica_index: Some(index),
                replica_count: Some(3),
                ..config()
            },
        )
        .unwrap();
        let mut pool = engines.clone();
        pool.rotate_left(index + 1);
        for _ in 0..2 {
            let request = PickRequest {
                stage: Stage::Prefill,
                ..request(&model)
            };
            let pick = policy.pick(&pool, &request).await.unwrap();
            assert_eq!(pick.reason, "cold_indexed_striping");
            *counts.entry(pick.engine.id.0.clone()).or_insert(0) += 1;
        }
    }
    assert_eq!(counts.len(), 6, "{counts:?}");
    assert!(counts.values().all(|&n| n == 1), "{counts:?}");
}

/// The stripe reads Router-local in-flight load: an engine already carrying
/// requests is skipped until the idle engines catch up, and no engine
/// snapshot is consulted.
#[tokio::test]
async fn cold_striping_skips_locally_loaded_engines() {
    let engines = [
        engine("a", 0),
        engine("b", 5),
        engine("c", 0),
        engine("d", 0),
    ];
    let source = local(&[]);
    let model = ModelId("m".into());
    let policy = CacheAwarePolicy::new(
        source.clone(),
        EngineReportedLoadTable::new(),
        AffinityConfig {
            replica_index: Some(0),
            replica_count: Some(1),
            ..config()
        },
    )
    .unwrap();
    let mut counts = std::collections::HashMap::new();
    for _ in 0..6 {
        let request = PickRequest {
            stage: Stage::Prefill,
            ..request(&model)
        };
        let pick = policy.pick(&engines, &request).await.unwrap();
        // The dispatch the pick stands for raises the local count.
        pick.engine.active_requests.fetch_add(1, Ordering::Relaxed);
        *counts.entry(pick.engine.id.0.clone()).or_insert(0) += 1;
    }
    assert_eq!(counts.get("b"), None, "{counts:?}");
    assert!(
        ["a", "c", "d"].iter().all(|id| counts[*id] == 2),
        "{counts:?}"
    );
}

/// Without replica coordinates the cold path keeps the sampled fallback.
#[tokio::test]
async fn cold_prefill_without_replica_coordinates_keeps_the_fallback() {
    let engines = [engine("a", 0), engine("b", 0)];
    let source = local(&[]);
    let model = ModelId("m".into());
    let policy = CacheAwarePolicy::new(source, EngineReportedLoadTable::new(), config()).unwrap();
    let request = PickRequest {
        stage: Stage::Prefill,
        ..request(&model)
    };
    let pick = policy.pick(&engines, &request).await.unwrap();
    assert_eq!(pick.reason, "no_cache_candidate");
}

/// An admission-rejected warm owner must keep the load-aware fallback rather
/// than stripe blindly on local counts while the fleet is under pressure.
#[tokio::test]
async fn rejected_warm_owner_keeps_load_aware_fallback_instead_of_cold_striping() {
    let engines = [engine("owner", 0), engine("heavy", 0), engine("light", 0)];
    let table = EngineReportedLoadTable::new();
    let now = Instant::now();
    report(&table, &engines[1], 50, 50_000, now);
    report(&table, &engines[2], 0, 0, now);
    let mut policy = CacheAwarePolicy::new(
        local(&[(&engines[0], 8)]),
        table,
        AffinityConfig {
            replica_index: Some(0),
            replica_count: Some(3),
            ..config()
        },
    )
    .unwrap();
    policy.admission = Reject::new("owner");
    let model = ModelId("m".into());
    let req = PickRequest {
        stage: Stage::Prefill,
        ..request(&model)
    };
    let pick = policy.pick(&engines, &req).await.unwrap();
    assert_eq!(pick.reason, "no_cache_candidate");
    assert_eq!(pick.engine.id.0, "light");
}

/// Balanced prefill only full-scans alternatives under `queue_ms`; `prefill_tokens`
/// keeps the configured fallback policy so independent replicas do not herd on one
/// global minimum.
#[tokio::test]
async fn balanced_prefill_tokens_uses_fallback_policy_instead_of_full_scan() {
    let engines = [engine("owner", 0), engine("alt1", 0), engine("alt2", 0)];
    let table = EngineReportedLoadTable::new();
    let now = Instant::now();
    report(&table, &engines[0], 20, 20_000, now);
    report(&table, &engines[1], 0, 100, now);
    report(&table, &engines[2], 0, 0, now);
    let mut policy = CacheAwarePolicy::new(
        local(&[(&engines[0], 8)]),
        table,
        AffinityConfig {
            mode: AffinityMode::Balanced,
            balanced_by: BalancedBy::PrefillTokens,
            ..config()
        },
    )
    .unwrap();
    #[derive(Debug)]
    struct PickId(&'static str);
    impl Policy for PickId {
        fn supports(&self, _: Stage) -> bool {
            true
        }
        fn pick<'a>(
            &'a self,
            engines: &'a [Arc<Worker>],
            _: &'a PickRequest<'a>,
        ) -> futures::future::BoxFuture<'a, Result<sgl_router::policies_reorg::Pick, PickError>>
        {
            Box::pin(async move {
                let engine = engines
                    .iter()
                    .find(|e| e.id.0 == self.0)
                    .cloned()
                    .ok_or(PickError::NoCandidates)?;
                Ok(sgl_router::policies_reorg::Pick {
                    engine,
                    reason: "fixed",
                })
            })
        }
    }
    policy.fallback = Arc::new(PickId("alt1"));
    let model = ModelId("m".into());
    let req = PickRequest {
        stage: Stage::Prefill,
        ..request(&model)
    };
    let pick = policy.pick(&engines, &req).await.unwrap();
    assert_eq!(pick.reason, "affinity_load");
    assert_eq!(pick.engine.id.0, "alt1");
}
