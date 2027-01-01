// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! Full-pool TTFT-aware scheduling for plain and prefill engines.
//!
//! Selection flow per request:
//!
//! 1. **Admission & fallback**: filter candidates via [`partition_admitted`],
//!    rotate the tie-break start offset, and fall back to [`CandidateLoads`]
//!    when any admitted engine lacks a fresh native load snapshot.
//! 2. **Token residency split**: query [`CacheSource`] for per-worker L1 prefix
//!    hits. On L3-enabled fleets, combine cluster-wide L1 hits with
//!    [`L3ShadowCache`] so each candidate splits `input_tokens` into L1 hit,
//!    L3 restore (`req_l3`), and GPU recompute (`req_compute`).
//! 3. **Online telemetry update & inflight tracking**: feed fresh monotonic
//!    counters into per-worker 30s [`WorkerWindow`] models and overlay recent
//!    router dispatches (`PendingDispatch`, 50ms ingress grace) not yet visible
//!    in the engine snapshot.
//! 4. **Zero-constant TTFT scoring**: evaluate each candidate using fleet-stabilized
//!    online fits (`PrefillFit`, `PrefetchFit`, `decode_step_ms`) and dimensionless
//!    policy weights, picking the lowest score (tie-broken by `router_inflight_load`):
//!
//!    ```text
//!    score = max(compute_queue, 1.5 * l3_queue + 0.25 * l3_self)
//!          + req_compute_ms
//!          + active_reqs * 6.0 * decode_step_ms
//!          + slot_wait_ms + kv_penalty_ms
//!    ```
//!
//!    An unscaled physical estimate (`pred_ttft_ms`) is logged under target
//!    `sgl_router::ttft_pred` for 1-to-1 calibration against engine finish logs.

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use futures::future::BoxFuture;
use sgl_kv_indexer::PrefixOutcome;

use crate::state::kv_events::{CacheNamespace, PrefixLookupResult};
use crate::state::load_monitor::engine_ranking::CandidateLoads;
use crate::state::load_monitor::engine_reported_load::EngineReportedLoadTable;
use crate::workers::Worker;

use super::admission::{partition_admitted, AdmissionLimits, EngineAdmission};
use super::cache_aware::CacheSource;
use super::load_based_model::{
    fleet_median, stabilized, L3ShadowCache, WorkerEstimates, WorkerWindow,
};
use super::{Pick, PickError, PickRequest, Policy, Stage};

const COLD_START_PREFILL_TPS: f64 = 30_000.0;
const COLD_START_PREFETCH_TPS: f64 = 120_000.0;

/// Dimensionless policy weights; all millisecond scales come from online telemetry.
const L3_QUEUE_WEIGHT: f64 = 1.5;
const L3_SELF_WEIGHT: f64 = 0.25;
const ACTIVE_DECODE_STEPS_WEIGHT: f64 = 6.0;
const SATURATED_SLOT_STEPS: f64 = 4.0;
const KV_HIGH_WATERMARK: f64 = 0.85;
const KV_OVER_PENALTY_STEPS: f64 = 10.0;

const DISPATCH_TTL: Duration = Duration::from_secs(3);
const DISPATCH_INGRESS_GRACE: Duration = Duration::from_millis(50);

#[derive(Debug, Clone, Copy)]
struct PendingDispatch {
    at: Instant,
    compute_tokens: u64,
    l3_tokens: u64,
}

struct CandidateScore {
    worker: Arc<Worker>,
    score_ms: f64,
    local_inflight: usize,
    req_compute: u64,
    req_l3: u64,
    compute_queue_ms: f64,
    l3_wait_ms: f64,
    req_compute_ms: f64,
    pred_ttft_ms: f64,
}

/// Selects the admitted plain/prefill engine with the lowest estimated TTFT
/// across the full pool using online-fitted compute, L3 prefetch, and decode scales.
#[derive(Debug)]
pub struct LoadBasedPolicy {
    /// Shared application state; snapshots are captured once per pick.
    engine_load: Arc<EngineReportedLoadTable>,
    cache_source: Option<Arc<CacheSource>>,
    tie_cursor: AtomicUsize,
    dispatches: Mutex<HashMap<String, VecDeque<PendingDispatch>>>,
    models: Mutex<HashMap<String, WorkerWindow>>,
    l3_shadow: Mutex<L3ShadowCache>,
    pub admission: Arc<dyn EngineAdmission>,
}

impl LoadBasedPolicy {
    pub fn new(
        engine_load: Arc<EngineReportedLoadTable>,
        cache_source: Option<Arc<CacheSource>>,
    ) -> Self {
        Self {
            engine_load,
            cache_source,
            tie_cursor: AtomicUsize::new(0),
            dispatches: Mutex::new(HashMap::new()),
            models: Mutex::new(HashMap::new()),
            l3_shadow: Mutex::new(L3ShadowCache::default()),
            admission: Arc::new(AdmissionLimits::default()),
        }
    }

    fn update_models(&self, admitted: &[Arc<Worker>], now: Instant) -> Vec<WorkerEstimates> {
        let raw = self.engine_load.fresh_worker_telemetry(now);
        let mut models = self.models.lock().unwrap_or_else(|e| e.into_inner());
        admitted
            .iter()
            .map(|worker| match raw.get(&worker.url) {
                Some(&tel) => models
                    .entry(worker.url.clone())
                    .or_default()
                    .record(tel.captured_at, tel),
                None => WorkerEstimates::default(),
            })
            .collect()
    }

    fn inflight_since(&self, url: &str, captured_at: Instant, now: Instant) -> (u64, u64, u64) {
        let mut map = self.dispatches.lock().unwrap_or_else(|e| e.into_inner());
        let Some(queue) = map.get_mut(url) else {
            return (0, 0, 0);
        };
        while queue.front().is_some_and(|front| {
            front.at + DISPATCH_INGRESS_GRACE <= captured_at
                || now.saturating_duration_since(front.at) > DISPATCH_TTL
        }) {
            queue.pop_front();
        }
        queue.iter().fold((0, 0, 0), |(reqs, compute, l3), item| {
            (
                reqs + 1,
                compute.saturating_add(item.compute_tokens),
                l3.saturating_add(item.l3_tokens),
            )
        })
    }

    fn record_dispatch(&self, url: &str, at: Instant, compute_tokens: u64, l3_tokens: u64) {
        let mut map = self.dispatches.lock().unwrap_or_else(|e| e.into_inner());
        let queue = map.entry(url.to_string()).or_default();
        queue.push_back(PendingDispatch {
            at,
            compute_tokens,
            l3_tokens,
        });
        while queue.len() > 256 {
            queue.pop_front();
        }
    }
}

/// A provisional estimate borrows the policy, without cloning request tokens.
pub struct DeferredPrefill<'p> {
    policy: &'p LoadBasedPolicy,
    compute_tokens: u64,
    l3_tokens: u64,
    has_l3: bool,
}

impl DeferredPrefill<'_> {
    pub(crate) fn commit(self, url: &str, ids: Option<&[u32]>, namespace: &CacheNamespace) {
        let now = Instant::now();
        self.policy
            .record_dispatch(url, now, self.compute_tokens, self.l3_tokens);
        if self.has_l3 {
            if let Some(ids) = ids {
                self.policy
                    .l3_shadow
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .record(ids, namespace, now);
            }
        }
    }
}

impl Policy for LoadBasedPolicy {
    fn supports(&self, stage: Stage) -> bool {
        matches!(stage, Stage::Plain | Stage::Prefill)
    }

    fn needs_request_tokens(&self) -> bool {
        self.cache_source.is_some()
    }

    fn pick<'a>(
        &'a self,
        engines: &'a [Arc<Worker>],
        request: &'a PickRequest<'a>,
    ) -> BoxFuture<'a, Result<Pick, PickError>> {
        self.select(engines, request, None)
    }

    fn pick_for_pair<'p: 'a, 'a>(
        &'p self,
        engines: &'a [Arc<Worker>],
        request: &'a PickRequest<'a>,
        pending: &'a mut Option<DeferredPrefill<'p>>,
    ) -> BoxFuture<'a, Result<Pick, PickError>> {
        self.select(engines, request, Some(pending))
    }
}

impl LoadBasedPolicy {
    fn select<'p: 'a, 'a>(
        &'p self,
        engines: &'a [Arc<Worker>],
        request: &'a PickRequest<'a>,
        pending: Option<&'a mut Option<DeferredPrefill<'p>>>,
    ) -> BoxFuture<'a, Result<Pick, PickError>> {
        Box::pin(async move {
            if !self.supports(request.stage) {
                return Err(PickError::InvalidConfiguration(
                    "load_based supports plain/prefill workers only".into(),
                ));
            }
            if engines.is_empty() {
                return Err(PickError::NoCandidates);
            }
            let now = Instant::now();
            // Selection and admission use the same load observation.
            let load = self.engine_load.capture_snapshot(now);
            let (mut admitted, rejections) =
                partition_admitted(self.admission.as_ref(), engines, &load)?;
            if admitted.is_empty() {
                return Err(PickError::NoAdmissibleEngine(rejections));
            }
            let offset = self.tie_cursor.fetch_add(1, Ordering::Relaxed) % admitted.len();
            admitted.rotate_left(offset);

            if !admitted
                .iter()
                .all(|worker| load.fresh_native_cache_load_for_url(&worker.url).is_some())
            {
                let loads = CandidateLoads::new(Some(&load), admitted.iter());
                let engine = loads
                    .select_min_by_load_key(admitted, CandidateLoads::compare_prefill_load_keys)
                    .ok_or(PickError::NoCandidates)?;
                return Ok(Pick {
                    engine,
                    reason: "load_based_fallback",
                });
            }

            let (l1_by_url, max_any_l1) = match &self.cache_source {
                Some(source) => {
                    let signal = source
                        .lookup(request.token_ids, request.cache_namespace)
                        .await?;
                    prefix_hits_by_url(signal.as_deref(), request.input_tokens)
                }
                None => (HashMap::new(), 0),
            };
            let ests = self.update_models(&admitted, now);
            let has_l3 = ests.iter().any(|est| {
                est.prefetch_tps.is_some()
                    || est.waiting_prefetch_tokens > 0
                    || est.total_prefetch_tokens > 0
            });
            let shadow_l3_hit = if has_l3 {
                request.token_ids.map_or(0, |ids| {
                    self.l3_shadow
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .lookup(ids, request.cache_namespace, now)
                })
            } else {
                0
            };

            let paired: Vec<_> = admitted.into_iter().zip(ests.iter().copied()).collect();
            let fleet_pf_tps = fleet_median(&paired, None, |(worker, est)| {
                est.prefill_tps.or_else(|| {
                    load.fresh_native_cache_load_for_url(&worker.url)
                        .and_then(|native| native.prefill_throughput_tokens_per_s)
                })
            })
            .unwrap_or(COLD_START_PREFILL_TPS);
            let fleet_l3_tps = fleet_median(&ests, None, |est| est.prefetch_tps)
                .unwrap_or(COLD_START_PREFETCH_TPS);
            let fleet_avg_step = fleet_median(&ests, None, |est| {
                est.prefill_fit.map(|fit| fit.avg_step_ms)
            });
            let fleet_pf_floor = fleet_median(&ests, Some(0.0), |est| {
                est.prefill_fit.map(|fit| fit.step_floor_ms)
            });
            let fleet_dec_step = fleet_median(&ests, None, |est| est.decode_step_ms);

            let input_tokens = request.input_tokens;
            let mut best: Option<CandidateScore> = None;
            for (worker, est) in paired {
                let native = load
                    .fresh_native_cache_load_for_url(&worker.url)
                    .expect("verified all admitted workers have fresh native load");
                let (inflight_reqs, inflight_compute, inflight_l3) =
                    self.inflight_since(&worker.url, native.captured_at, now);
                let l1_hit = l1_by_url
                    .get(worker.url.as_str())
                    .copied()
                    .unwrap_or(0)
                    .min(input_tokens);
                let (req_l3, req_compute) = if has_l3 {
                    let global = max_any_l1.max(l1_hit).max(shadow_l3_hit).min(input_tokens);
                    (
                        global.saturating_sub(l1_hit),
                        input_tokens.saturating_sub(global),
                    )
                } else {
                    (0, input_tokens.saturating_sub(l1_hit))
                };

                let prefill_tps = stabilized(
                    est.prefill_tps.or(native.prefill_throughput_tokens_per_s),
                    fleet_pf_tps,
                    1.0,
                );
                let prefetch_tps = stabilized(est.prefetch_tps, fleet_l3_tps, 1.0);
                let (l3_queue_ms, l3_self_ms) = if req_l3 > 0 {
                    let queue_ms = 1_000.0
                        * est.waiting_prefetch_tokens.saturating_add(inflight_l3) as f64
                        / prefetch_tps;
                    let self_ms = fleet_median(&ests, Some(0.0), |e| {
                        e.prefetch_fit.and_then(|fit| fit.eval(req_l3))
                    })
                    .map(|fleet_ms| {
                        stabilized(
                            est.prefetch_fit.and_then(|fit| fit.eval(req_l3)),
                            fleet_ms,
                            0.0,
                        )
                    })
                    .unwrap_or_else(|| 1_000.0 * req_l3 as f64 / prefetch_tps);
                    (queue_ms, self_ms)
                } else {
                    (0.0, 0.0)
                };
                let l3_wait_ms = l3_queue_ms + l3_self_ms;
                let pf_floor_ms = fleet_pf_floor
                    .map(|fleet_ms| {
                        stabilized(est.prefill_fit.map(|fit| fit.step_floor_ms), fleet_ms, 0.0)
                    })
                    .unwrap_or(0.0);
                let req_compute_ms = fleet_median(&ests, Some(0.0), |e| {
                    e.prefill_fit.and_then(|fit| fit.eval(req_compute))
                })
                .map(|fleet_ms| {
                    stabilized(
                        est.prefill_fit.and_then(|fit| fit.eval(req_compute)),
                        fleet_ms,
                        0.0,
                    )
                })
                .unwrap_or_else(|| 1_000.0 * req_compute as f64 / prefill_tps);
                let queued = native
                    .num_waiting_uncached_tokens
                    .saturating_add(inflight_compute);
                let compute_queue_ms = if queued > 0 {
                    pf_floor_ms + 1_000.0 * queued as f64 / prefill_tps
                } else {
                    0.0
                };

                let ref_step = fleet_avg_step.unwrap_or_else(|| {
                    (1_000.0 * input_tokens.max(1) as f64 / prefill_tps).max(1.0)
                });
                let active = native
                    .num_running_reqs
                    .saturating_add(native.num_waiting_reqs)
                    .saturating_add(inflight_reqs);
                let slot_wait_ms =
                    if native.max_running_requests > 0 && active >= native.max_running_requests {
                        (active - native.max_running_requests + 1) as f64
                            * SATURATED_SLOT_STEPS
                            * ref_step
                    } else {
                        0.0
                    };
                let kv_ratio = if native.max_total_num_tokens > 0 {
                    native.num_total_tokens as f64 / native.max_total_num_tokens as f64
                } else {
                    0.0
                };
                let kv_penalty_ms = if kv_ratio > KV_HIGH_WATERMARK {
                    (kv_ratio - KV_HIGH_WATERMARK) * KV_OVER_PENALTY_STEPS * ref_step
                } else {
                    0.0
                };

                let pred_ttft_ms = compute_queue_ms.max(l3_wait_ms) + req_compute_ms + slot_wait_ms;
                let l3_score = if req_l3 > 0 {
                    L3_QUEUE_WEIGHT * l3_queue_ms + L3_SELF_WEIGHT * l3_self_ms
                } else {
                    0.0
                };
                let decode_step_ms = fleet_dec_step
                    .map(|fleet_ms| stabilized(est.decode_step_ms, fleet_ms, 0.0))
                    .unwrap_or(0.0);
                let score_ms = compute_queue_ms.max(l3_score)
                    + req_compute_ms
                    + active as f64 * ACTIVE_DECODE_STEPS_WEIGHT * decode_step_ms
                    + slot_wait_ms
                    + kv_penalty_ms;
                let local_inflight = worker.router_inflight_load();
                let is_better = best.as_ref().is_none_or(|cur| {
                    score_ms
                        .total_cmp(&cur.score_ms)
                        .then_with(|| local_inflight.cmp(&cur.local_inflight))
                        .is_lt()
                });
                if is_better {
                    best = Some(CandidateScore {
                        worker,
                        score_ms,
                        local_inflight,
                        req_compute,
                        req_l3,
                        compute_queue_ms,
                        l3_wait_ms,
                        req_compute_ms,
                        pred_ttft_ms,
                    });
                }
            }

            let chosen = best.ok_or(PickError::NoCandidates)?;
            let plan = DeferredPrefill {
                policy: self,
                compute_tokens: chosen.req_compute,
                l3_tokens: chosen.req_l3,
                has_l3,
            };
            if let Some(slot) = pending {
                *slot = Some(plan);
            } else {
                plan.commit(
                    &chosen.worker.url,
                    request.token_ids,
                    request.cache_namespace,
                );
            }
            tracing::debug!(
                target: "sgl_router::ttft_pred",
                worker = %chosen.worker.url,
                input_tokens,
                req_l3 = chosen.req_l3,
                req_compute = chosen.req_compute,
                compute_queue_ms = chosen.compute_queue_ms,
                l3_wait_ms = chosen.l3_wait_ms,
                req_compute_ms = chosen.req_compute_ms,
                pred_ttft_ms = chosen.pred_ttft_ms,
                "ttft_pred"
            );
            Ok(Pick {
                engine: chosen.worker,
                reason: "load_based_ttft",
            })
        })
    }
}

fn prefix_hits_by_url(
    signal: Option<&PrefixLookupResult>,
    input_tokens: u64,
) -> (HashMap<String, u64>, u64) {
    let Some(PrefixLookupResult {
        outcome: PrefixOutcome::Matched { matches, .. },
        query_blocks,
        ..
    }) = signal.filter(|s| s.query_blocks > 0)
    else {
        return (HashMap::new(), 0);
    };
    let query_blocks = *query_blocks as u64;
    let mut by_url = HashMap::with_capacity(matches.len());
    let mut max_hit = 0u64;
    for matched in matches {
        let blocks = u64::from(matched.matched_prefix_blocks).min(query_blocks);
        let tokens = input_tokens.saturating_mul(blocks) / query_blocks;
        max_hit = max_hit.max(tokens);
        let entry = by_url.entry(matched.address.clone()).or_insert(0);
        *entry = (*entry).max(tokens);
    }
    (by_url, max_hit)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::discovery::{ModelId, WorkerId, WorkerMode, WorkerSpec};
    use crate::state::load_monitor::engine_reported_load::{LoadStat, NativeCacheRankLoad};

    fn make_worker(id: &str) -> Arc<Worker> {
        Arc::new(Worker::new(WorkerSpec {
            id: WorkerId(id.into()),
            url: format!("http://{id}:30000"),
            mode: WorkerMode::Plain,
            model_ids: vec![ModelId("model".into())],
            ..Default::default()
        }))
    }

    fn make_load(waiting_uncached: u64, prefill_tok: u64, prefill_us: u64) -> LoadStat {
        LoadStat {
            num_running_reqs: 0,
            num_waiting_reqs: u64::from(waiting_uncached > 0),
            num_tokens: 1_000,
            max_total_num_tokens: 1_000_000,
            native_cache: Some(NativeCacheRankLoad {
                num_waiting_uncached_tokens: waiting_uncached,
                num_total_tokens: 1_000,
                max_running_requests: 16,
                total_prefill_uncached_tokens: prefill_tok,
                total_prefill_busy_us: prefill_us,
            }),
            telemetry: None,
        }
    }

    #[tokio::test]
    async fn only_paired_prefills_update_dispatches_and_l3() {
        use crate::buckets_reorg::{Bucket, BucketGroups, BucketRequest, EngineGroup};
        use crate::policies_reorg::power_of_two::PowerOfTwoPolicy;
        use crate::state::kv_events::CacheNamespace;
        use crate::state::load_monitor::engine_reported_load::RankTelemetry;
        use crate::workers::WorkerRegistry;

        let workers = WorkerRegistry::default();
        let model = ModelId("model".into());
        for (id, mode, version) in [
            ("p0", Stage::Prefill, "v0"),
            ("d0", Stage::Decode, "v0"),
            ("p1", Stage::Prefill, "v1"),
            ("d1", Stage::Decode, "v1"),
        ] {
            workers
                .add(WorkerSpec {
                    id: WorkerId(id.into()),
                    url: format!("http://{id}:30000"),
                    mode,
                    model_ids: vec![model.clone()],
                    bootstrap_port: Some(8998),
                    version_group: Some(version.into()),
                    ..Default::default()
                })
                .unwrap();
        }
        let table = EngineReportedLoadTable::new();
        let policy = Arc::new(LoadBasedPolicy::new(table.clone(), None));
        let mut decode = PowerOfTwoPolicy::new(table.clone());
        decode.admission = Arc::new(AdmissionLimits {
            max_waiting_requests: Some(1),
            ..Default::default()
        });
        let bucket = Bucket::new(
            "pd",
            BucketGroups::Pd {
                prefill: EngineGroup::new(policy.clone()),
                decode: EngineGroup::new(Arc::new(decode)),
            },
        );
        let ids = [7; 512];
        let request = BucketRequest {
            model: &model,
            input_tokens: 512,
            total_input_tokens: 512,
            expected_peak_tokens: None,
            prefix: None,
            token_ids: Some(&ids),
            cache_namespace: CacheNamespace::NONE,
            session_key: None,
            routing_key: None,
            excluded: &[],
        };
        let now = Instant::now();
        let mut load = make_load(0, 10_000, 500_000);
        load.telemetry = Some(RankTelemetry {
            total_prefetch_tokens: 1,
            ..Default::default()
        });
        // p0 always scores best, but its matching decode is full.
        table.set("http://p0:30000", 0, load.clone(), now);
        load.native_cache
            .as_mut()
            .unwrap()
            .num_waiting_uncached_tokens = 128;
        table.set("http://p1:30000", 0, load, now);
        table.set("http://d0:30000", 0, make_load(1, 0, 0), now);
        for (waiting, expected) in [(1, 0), (0, 1)] {
            table.set(
                "http://d1:30000",
                0,
                make_load(waiting, 0, 0),
                Instant::now(),
            );
            let pick = bucket.pick_engines(&workers, &request).await;
            if expected == 0 {
                assert!(matches!(
                    pick,
                    Err((Stage::Decode, PickError::NoAdmissibleEngine(_)))
                ));
            } else {
                assert_eq!(pick.unwrap().prefill.engine.id.0, "p1");
            }
            let pending = |url| policy.inflight_since(url, now, Instant::now());
            let ready = Instant::now() + Duration::from_secs(3);
            let hit = policy
                .l3_shadow
                .lock()
                .unwrap()
                .lookup(&ids, CacheNamespace::NONE, ready);
            assert_eq!(
                (pending("http://p0:30000"), pending("http://p1:30000"), hit),
                ((0, 0, 0), (expected, 512 * expected, 0), expected * 512)
            );
        }
    }

    #[tokio::test]
    async fn avoids_compute_queue_and_tracks_inflight_dispatches() {
        let table = EngineReportedLoadTable::new();
        let now = Instant::now();
        let t0 = now - Duration::from_secs(1);
        for url in ["http://w0:30000", "http://w1:30000"] {
            table.set(url, 0, make_load(0, 10_000, 500_000), t0);
        }
        table.set(
            "http://w0:30000",
            0,
            make_load(40_000, 30_000, 1_500_000),
            now,
        );
        table.set("http://w1:30000", 0, make_load(0, 30_000, 1_500_000), now);

        let policy = LoadBasedPolicy::new(table, None);
        let engines = vec![make_worker("w0"), make_worker("w1")];
        let model = ModelId("model".into());
        let req = PickRequest::new(&model, Stage::Plain, 50_000);
        let first = policy.pick(&engines, &req).await.unwrap();
        assert_eq!(first.engine.url, "http://w1:30000");
        let second = policy.pick(&engines, &req).await.unwrap();
        assert_eq!(second.engine.url, "http://w0:30000");
    }
}
