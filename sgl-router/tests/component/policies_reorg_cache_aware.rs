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
    RadixTreePrefixProvider,
};
use sgl_router::state::load_monitor::engine_reported_load::{
    EngineReportedLoadTable, LoadStat, NativeCacheRankLoad,
};
use sgl_router::workers::Worker;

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
    table.set(
        &engine.url,
        0,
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
        },
        at,
    );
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

/// Reports a fleet where only some engines have a prefill queue estimate: an
/// engine's estimate needs a throughput delta between two reports, so one
/// that prefilled nothing in the last interval has none.
fn report_mixed_estimates(table: &EngineReportedLoadTable, engines: &[Arc<Worker>]) {
    let stat = |waiting: u64, prefilled: u64, busy_us: u64| LoadStat {
        num_running_reqs: 1,
        num_waiting_reqs: 0,
        num_tokens: 10,
        max_total_num_tokens: 10_000,
        native_cache: Some(NativeCacheRankLoad {
            num_waiting_uncached_tokens: waiting,
            num_total_tokens: 10,
            max_running_requests: 64,
            total_prefill_uncached_tokens: prefilled,
            total_prefill_busy_us: busy_us,
        }),
    };
    let now = Instant::now();
    for (index, engine) in engines.iter().enumerate() {
        let waiting = (index as u64 * 7) % 13;
        table.set(&engine.url, 0, stat(waiting, 0, 0), now);
        if index % 3 != 0 {
            // Estimate = 13 - waiting ms: the deeper queue drains sooner.
            table.set(
                &engine.url,
                0,
                stat(waiting, waiting, (13 - waiting) * 1_000),
                now,
            );
        }
    }
}

/// Two engines that both publish a queue estimate are ranked on it, any other
/// pair on waiting tokens, so the candidate ranking was not a total order and
/// `sort_by` panicked ("user-provided comparison function does not correctly
/// implement a total order") once enough prefix holders tied on cached depth.
#[tokio::test]
async fn ranking_many_tied_holders_with_mixed_queue_estimates_never_panics() {
    let model = ModelId("m".into());
    for fleet in [21, 32, 48, 64] {
        let engines: Vec<Arc<Worker>> = (0..fleet).map(|i| engine(&format!("w{i}"), 0)).collect();
        let holders: Vec<(&Arc<Worker>, usize)> = engines.iter().map(|e| (e, 8)).collect();
        let table = EngineReportedLoadTable::new();
        report_mixed_estimates(&table, &engines);
        // Default candidate bounds: every holder is ranked before the cut.
        let policy = CacheAwarePolicy::new(local(&holders), table, config()).unwrap();
        let pick = policy
            .pick(&engines, &request(&model))
            .await
            .unwrap_or_else(|e| panic!("fleet of {fleet}: {e:?}"));
        assert!(engines.iter().any(|e| Arc::ptr_eq(e, &pick.engine)));
    }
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
