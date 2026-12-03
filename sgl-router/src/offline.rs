//! Offline policy entry for simulation: reuses the online selection chain
//! without starting services or subscriptions.

use std::collections::{HashMap, HashSet};
use std::sync::{atomic::Ordering, Arc};
use std::time::{Duration, Instant};

use anyhow::{anyhow, ensure, Result};
use clap::Parser;
use serde::Deserialize;
use sgl_kv_indexer::{PrefixMatch, PrefixOutcome};

use crate::config::{Cli, ModelConfig, PolicyKind, ScoreTermKind};
use crate::discovery::{ModelId, WorkerId, WorkerMode, WorkerSpec};
use crate::policies::buckets::BucketSelector;
use crate::policies::factory::build_offline_policy;
use crate::policies::selection::{
    select_decode_peer, select_prefill_worker, DecodeSelectionInputs, PrefillSelectionInputs,
};
use crate::policies::Policy;
use crate::server::metrics::MetricsRegistry;
use crate::state::kv_events::{BlockSizeOracle, CacheNamespace, HashTree, PrefixLookupResult};
use crate::state::load_monitor::engine_reported_load::{
    EngineReportedLoadSnapshot, EngineReportedSchedulingLoad,
};
use crate::state::load_monitor::router_inflight_load::{Clock, MockClock};
use crate::workers::Worker;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct EngineLoad {
    num_running_reqs: u64,
    num_waiting_reqs: u64,
    num_waiting_uncached_tokens: u64,
    num_used_tokens: u64,
    num_total_tokens: u64,
    max_total_num_tokens: u64,
    max_running_requests: u64,
    prefill_throughput_tokens_per_s: Option<f64>,
    estimated_prefill_queue_ms: Option<f64>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PrefixInput {
    query_blocks: usize,
    matches: HashMap<String, u32>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RequestInput {
    created_time: f64,
    input_length: u64,
    output_length: u64,
    #[serde(default)]
    tokens: Option<Vec<u32>>,
    #[serde(default)]
    headers: HashMap<String, String>,
    #[serde(default)]
    engine_loads: Option<HashMap<String, EngineLoad>>,
    #[serde(default)]
    prefix: Option<PrefixInput>,
}

/// One offline router replays one workload from empty state.
pub struct OfflineRouter {
    model: ModelConfig,
    policy: Arc<dyn Policy>,
    sweep: Box<dyn Fn() + Send + Sync>,
    sweep_interval: Option<u64>,
    buckets: BucketSelector,
    metrics: MetricsRegistry,
    clock: Arc<MockClock>,
    elapsed: f64,
    workers: HashMap<String, Arc<Worker>>,
}

impl OfflineRouter {
    pub fn new(prefill_policy: &str, decode_policy: &str, policy_args: &[String]) -> Result<Self> {
        // Accept policy flags only, so offline use cannot load files, start
        // services or change model identity.
        for arg in policy_args.iter().filter(|arg| arg.starts_with("--")) {
            let key = arg.split('=').next().unwrap_or(arg);
            ensure!(
                matches!(
                    key,
                    "--fuse"
                        | "--filter"
                        | "--max-inflight-requests"
                        | "--max-in-flight"
                        | "--session-id-header"
                        | "--session-idle-secs"
                        | "--session-eviction-interval-secs"
                        | "--stable-pair"
                        | "--affinity-mode"
                        | "--session-affinity-mode"
                        | "--routing-key-header"
                        | "--sticky-fallback-policy"
                        | "--sticky-idle-secs"
                        | "--sticky-eviction-interval-secs"
                        | "--disable-pressure-guard"
                        | "--pressure-abs-threshold-tokens"
                        | "--pressure-abs-threshold-ms"
                        | "--pressure-rel-threshold"
                        | "--cache-affinity-min-matched-tokens"
                        | "--cache-affinity-min-match-ratio"
                        | "--cache-candidate-min-workers"
                        | "--cache-candidate-max-workers"
                        | "--cache-candidate-ratio"
                        | "--cache-switch-margin-tokens"
                        | "--worker-queue-limit"
                        | "--saturation-queue-floor"
                        | "--min-load-choices"
                ),
                "unsupported offline policy argument: {key}"
            );
        }
        let args = [
            "sgl-router",
            "--model-id",
            "simulator",
            "--worker-urls",
            "http://offline.invalid",
            "--policy",
            prefill_policy,
            "--decode-policy",
            decode_policy,
        ];
        let config = Cli::try_parse_from(
            args.iter()
                .map(|s| s.to_string())
                .chain(policy_args.iter().cloned()),
        )?
        .into_config()?;
        let model = config.model;
        // The prefix_cache score term reads the full HashTree; one prefix lookup
        // cannot stand in for the KV event stream.
        ensure!(model.fused.as_ref().is_none_or(|terms| terms.iter().all(|term| term.kind != ScoreTermKind::PrefixCache)),
            "offline fused/score_policy requires explicit --fuse without prefix_cache; full KV-event replay is not supplied");
        let clock = Arc::new(MockClock::new(Instant::now()));
        let policy = build_offline_policy(
            &model,
            Arc::new(HashTree::new()),
            BlockSizeOracle::new(),
            clock.clone(),
        )?;
        Ok(Self {
            model,
            policy: policy.policy,
            sweep: policy.sweep,
            sweep_interval: policy.sweep_interval,
            buckets: BucketSelector::new(None),
            metrics: MetricsRegistry::default(),
            clock,
            elapsed: 0.0,
            workers: HashMap::new(),
        })
    }

    pub fn route_json(
        &mut self,
        prefill: &[(String, usize)],
        decode: &[(String, usize)],
        request_json: &str,
    ) -> Result<(usize, usize)> {
        let request: RequestInput = serde_json::from_str(request_json)?;
        ensure!(
            request.created_time.is_finite() && request.created_time >= self.elapsed,
            "created_time must be finite, non-negative and non-decreasing"
        );
        let delta = Duration::try_from_secs_f64(request.created_time - self.elapsed)?;
        ensure!(
            self.clock.now().checked_add(delta).is_some(),
            "created_time exceeds the clock range"
        );
        ensure!(
            !prefill.is_empty() && !decode.is_empty(),
            "both PD pools must be non-empty"
        );
        let mut urls = HashSet::new();
        for (url, _) in prefill.iter().chain(decode) {
            let parsed = url::Url::parse(url)?;
            ensure!(
                matches!(parsed.scheme(), "http" | "https") && parsed.host_str().is_some(),
                "worker URL must be an HTTP identity, including for gRPC workers: {url}"
            );
            ensure!(
                urls.insert(url.clone()),
                "duplicate worker URL across PD pools: {url}"
            );
        }
        if self.model.policy == PolicyKind::CacheAware {
            ensure!(request.tokens.is_some() && request.prefix.is_some(),
                "cache_aware requires token IDs and an explicit prefix snapshot (empty matches means a known cold cache)");
        }
        if let Some(tokens) = &request.tokens {
            ensure!(
                tokens.len() as u64 == request.input_length,
                "token count does not match input_length"
            );
        }
        let p_workers = self.resolve(prefill, WorkerMode::Prefill)?;
        let d_workers = self.resolve(decode, WorkerMode::Decode)?;
        let now = self.clock.now() + delta;
        let snapshot = snapshot(request.engine_loads, &urls, now)?;
        let prefix = prefix_result(request.prefix, prefill)?;
        if let Some(interval) = self.sweep_interval {
            ensure!(interval > 0, "eviction interval must be positive");
            let tick = (request.created_time / interval as f64).floor() * interval as f64;
            if tick > self.elapsed {
                self.clock
                    .advance(Duration::try_from_secs_f64(tick - self.elapsed)?);
                (self.sweep)();
            }
        }
        self.clock.advance(now.duration_since(self.clock.now()));
        self.elapsed = request.created_time;
        let model_id = ModelId(self.model.id.clone());
        let affinity = self.model.affinity.clone().unwrap_or_default();
        let sticky = self.model.sticky.clone().unwrap_or_default();
        let header = |name: &str| {
            request
                .headers
                .iter()
                .find(|(key, _)| key.eq_ignore_ascii_case(name))
                .map(|(_, value)| value.as_str())
        };
        let selected_p = select_prefill_worker(&PrefillSelectionInputs {
            policy: self.policy.as_ref(),
            policy_kind: self.model.policy,
            bucket_selector: &self.buckets,
            metrics: &self.metrics,
            model_id: &model_id,
            body: None,
            routing_key: header(&sticky.header_name),
            session_id: header(&affinity.session_id_header),
            request_input_tokens: request.input_length,
            request_sequence_tokens: request.input_length,
            request_tokens: request.tokens.as_deref(),
            cache_namespace: CacheNamespace::NONE,
            external_prefix: prefix.as_ref(),
            load_snapshot: Some(&snapshot),
            workers: &p_workers,
            ttft_slo_ms: None,
            tps_slo: None,
            session_affinity_mode: affinity.session_affinity_mode,
            worker_queue_limit: affinity.worker_queue_limit,
            saturation_queue_floor: affinity.saturation_queue_floor,
            min_load_choices: affinity.min_load_choices,
            route_by_uncached_tokens: false,
        })
        .map_err(|reason| anyhow!("prefill selection failed: {reason:?}"))?;
        let selected_d = select_decode_peer(&DecodeSelectionInputs {
            decode_policy_kind: self.model.decode_policy,
            allow_capacity_fallback: true,
            bucket_selector: &self.buckets,
            model_id: &model_id,
            prefill_url: &selected_p.url,
            decode_workers: &d_workers,
            request_input_tokens: request.input_length,
            request_sequence_tokens: request.input_length,
            requested_max_output_tokens: Some(request.output_length),
            expected_peak_sequence_tokens: Some(
                request.input_length.saturating_add(request.output_length),
            ),
            ttft_slo_ms: None,
            tps_slo: None,
            load_snapshot: Some(&snapshot),
        })
        .ok_or_else(|| anyhow!("decode selection failed"))?;
        let p = p_workers
            .iter()
            .position(|worker| worker.id == selected_p.id)
            .ok_or_else(|| anyhow!("prefill selection escaped its pool"))?;
        let d = d_workers
            .iter()
            .position(|worker| worker.id == selected_d.id)
            .ok_or_else(|| anyhow!("decode selection escaped its pool"))?;
        Ok((p, d))
    }

    fn resolve(
        &mut self,
        entries: &[(String, usize)],
        mode: WorkerMode,
    ) -> Result<Vec<Arc<Worker>>> {
        entries
            .iter()
            .map(|(url, load)| {
                let worker = self.workers.entry(url.clone()).or_insert_with(|| {
                    Arc::new(Worker::new(WorkerSpec {
                        id: WorkerId(url.clone()),
                        url: url.clone(),
                        mode,
                        model_ids: vec![ModelId(self.model.id.clone())],
                        ..Default::default()
                    }))
                });
                ensure!(
                    worker.mode() == mode,
                    "worker role changed during replay: {url}"
                );
                worker.active_requests.store(*load, Ordering::Relaxed);
                Ok(Arc::clone(worker))
            })
            .collect()
    }
}

fn snapshot(
    loads: Option<HashMap<String, EngineLoad>>,
    urls: &HashSet<String>,
    at: Instant,
) -> Result<EngineReportedLoadSnapshot> {
    let Some(loads) = loads else {
        // As online without KV event subscriptions, policies read router-local in-flight counts.
        return Ok(EngineReportedLoadSnapshot::default());
    };
    ensure!(
        loads.len() == urls.len() && loads.keys().all(|url| urls.contains(url)),
        "engine_loads must describe every worker in the PD pools"
    );
    let mut workers = HashMap::new();
    for (url, load) in loads {
        ensure!(
            load.max_total_num_tokens > 0 && load.max_running_requests > 0,
            "engine load capacities must be positive: {url}"
        );
        ensure!(
            load.prefill_throughput_tokens_per_s
                .is_none_or(|x| x.is_finite() && x > 0.0)
                && load
                    .estimated_prefill_queue_ms
                    .is_none_or(|x| x.is_finite() && x >= 0.0),
            "invalid engine prefill estimate: {url}"
        );
        workers.insert(
            url,
            EngineReportedSchedulingLoad {
                num_running_reqs: load.num_running_reqs,
                num_waiting_reqs: load.num_waiting_reqs,
                num_waiting_uncached_tokens: load.num_waiting_uncached_tokens,
                num_used_tokens: load.num_used_tokens,
                num_total_tokens: load.num_total_tokens,
                max_total_num_tokens: load.max_total_num_tokens,
                max_running_requests: load.max_running_requests,
                prefill_throughput_tokens_per_s: load.prefill_throughput_tokens_per_s,
                estimated_prefill_queue_ms: load.estimated_prefill_queue_ms,
                captured_at: at,
            },
        );
    }
    Ok(EngineReportedLoadSnapshot::from_native_cache_workers(
        0, workers,
    ))
}

fn prefix_result(
    input: Option<PrefixInput>,
    prefill: &[(String, usize)],
) -> Result<Option<PrefixLookupResult>> {
    let Some(input) = input else { return Ok(None) };
    let mut matches = Vec::new();
    for (address, depth) in input.matches {
        ensure!(
            prefill.iter().any(|(url, _)| url == &address),
            "prefix snapshot references a non-prefill worker: {address}"
        );
        ensure!(
            depth as usize <= input.query_blocks,
            "prefix depth exceeds query_blocks"
        );
        if depth > 0 {
            matches.push(PrefixMatch {
                worker_id: address.clone(),
                address,
                matched_prefix_blocks: depth,
            });
        }
    }
    matches.sort_by(|a, b| {
        b.matched_prefix_blocks
            .cmp(&a.matched_prefix_blocks)
            .then(a.address.cmp(&b.address))
    });
    let outcome = match matches.first() {
        Some(best) => PrefixOutcome::Matched {
            best_prefix_blocks: best.matched_prefix_blocks,
            matches,
        },
        None => PrefixOutcome::Empty,
    };
    Ok(Some(PrefixLookupResult {
        outcome,
        query_blocks: input.query_blocks,
        pending_winners: Vec::new(),
        block_hashes: None,
        media_hashes: None,
        media_winners: Vec::new(),
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::policies::{factory::build_policy, SelectionContext};
    use serde_json::json;

    type WorkerPool = Vec<(String, usize)>;

    fn pools() -> (WorkerPool, WorkerPool) {
        (
            (0..2)
                .map(|i| (format!("http://node-{i}:30000"), 0))
                .collect(),
            (0..2)
                .map(|i| (format!("http://node-{i}:30001"), 0))
                .collect(),
        )
    }

    fn request(time: f64) -> serde_json::Value {
        json!({"created_time": time, "input_length": 4, "output_length": 2, "tokens": [1, 2, 3, 4]})
    }

    #[test]
    fn round_robin_matches_direct_policy_and_decode_affinity() {
        let mut router = OfflineRouter::new("round_robin", "legacy_host_affinity", &[]).unwrap();
        let (prefill, decode) = pools();
        let direct = build_policy(
            &router.model,
            Arc::new(HashTree::new()),
            BlockSizeOracle::new(),
        )
        .unwrap();
        let workers = router.resolve(&prefill, WorkerMode::Prefill).unwrap();
        let model = ModelId("simulator".into());
        for i in 0..6 {
            let selected = direct
                .select(&workers, &SelectionContext::new(&model, None))
                .unwrap();
            let expected = workers.iter().position(|w| w.id == selected.id).unwrap();
            assert_eq!(
                router
                    .route_json(&prefill, &decode, &request(i as f64).to_string())
                    .unwrap(),
                (expected, expected)
            );
        }
    }

    #[test]
    fn load_updates_change_both_selections() {
        let mut router = OfflineRouter::new("load_based", "power_of_two", &[]).unwrap();
        let (mut p, mut d) = pools();
        p[0].1 = 8;
        d[0].1 = 8;
        assert_eq!(
            router
                .route_json(&p, &d, &request(0.0).to_string())
                .unwrap(),
            (1, 1)
        );
        p[0].1 = 0;
        d[0].1 = 0;
        p[1].1 = 8;
        d[1].1 = 8;
        assert_eq!(
            router
                .route_json(&p, &d, &request(1.0).to_string())
                .unwrap(),
            (0, 0)
        );
    }

    #[test]
    fn sticky_expiration_uses_simulated_time() {
        let args = vec![
            "--sticky-idle-secs".into(),
            "2".into(),
            "--sticky-eviction-interval-secs".into(),
            "1".into(),
        ];
        let mut router = OfflineRouter::new("sticky", "legacy_host_affinity", &args).unwrap();
        let (p, d) = pools();
        let mut req = request(0.0);
        req["headers"] = json!({"X-Sgl-Routing-Key": "session"});
        assert_eq!(router.route_json(&p, &d, &req.to_string()).unwrap().0, 0);
        req["created_time"] = json!(1.0);
        assert_eq!(router.route_json(&p, &d, &req.to_string()).unwrap().0, 0);
        req["created_time"] = json!(4.0);
        assert_eq!(router.route_json(&p, &d, &req.to_string()).unwrap().0, 1);
    }

    #[test]
    fn rejects_old_options_and_missing_cache_signal() {
        assert!(OfflineRouter::new("manual", "power_of_two", &[]).is_err());
        assert!(OfflineRouter::new("round_robin", "round_robin", &[]).is_err());
        assert!(OfflineRouter::new(
            "round_robin",
            "power_of_two",
            &["--cache-threshold=0.3".into()]
        )
        .is_err());
        let mut router = OfflineRouter::new("cache_aware", "power_of_two", &[]).unwrap();
        let (p, d) = pools();
        assert!(router
            .route_json(&p, &d, &request(0.0).to_string())
            .is_err());
        let mut req = request(0.0);
        req["prefix"] = json!({"query_blocks": 1, "matches": {}});
        assert!(router.route_json(&p, &d, &req.to_string()).is_ok());
    }

    #[test]
    fn rejects_duplicate_pools_partial_load_and_backwards_time() {
        let mut router = OfflineRouter::new("round_robin", "power_of_two", &[]).unwrap();
        let (p, d) = pools();
        assert!(router
            .route_json(&p, &p, &request(0.0).to_string())
            .is_err());
        let mut req = request(0.0);
        req["engine_loads"] = json!({});
        assert!(router.route_json(&p, &d, &req.to_string()).is_err());
        router
            .route_json(&p, &d, &request(2.0).to_string())
            .unwrap();
        assert!(router
            .route_json(&p, &d, &request(1.0).to_string())
            .is_err());
    }
}
