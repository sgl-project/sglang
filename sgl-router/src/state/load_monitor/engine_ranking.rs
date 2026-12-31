// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! Stage-specific engine ranking over one captured load snapshot.

use super::engine_reported_load::{
    EngineReportedLoadSnapshot, EngineReportedSchedulingLoad, EngineReportedWorkerLoad,
};
use crate::workers::Worker;
use std::cmp::Ordering;
use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

// Covers HTTP/TokenizerManager IPC transit before the decode scheduler's ZMQ feed sees a burst.
const DECODE_DISPATCH_TRANSIT_GRACE: Duration = Duration::from_millis(500);

fn cmp_per_dp(left: u64, left_dp: u32, right: u64, right_dp: u32) -> Ordering {
    u128::from(left)
        .saturating_mul(u128::from(right_dp.max(1)))
        .cmp(&u128::from(right).saturating_mul(u128::from(left_dp.max(1))))
}

fn effective_decode_active(
    load: &EngineReportedSchedulingLoad,
    rank_loads: Option<&[(u32, u64, Instant)]>,
    worker: &Worker,
) -> u64 {
    if let Some(ranks) = rank_loads.filter(|ranks| !ranks.is_empty()) {
        return worker.reconcile_decode_slots(ranks, DECODE_DISPATCH_TRANSIT_GRACE);
    }
    let (sent, in_grace) =
        worker.slots_dispatched_around(load.captured_at, DECODE_DISPATCH_TRANSIT_GRACE);
    load.num_waiting_reqs
        .saturating_add(load.num_running_reqs)
        .max(in_grace)
        .saturating_add(sent)
}

/// Ranks prefill engines by queue time when available, then by the V3 load tuple.
pub(crate) fn compare_prefill_engines(
    left: &Arc<Worker>,
    right: &Arc<Worker>,
    snapshot: Option<&EngineReportedLoadSnapshot>,
) -> Ordering {
    match snapshot.and_then(|snapshot| {
        Some((
            snapshot.fresh_native_cache_load_for_url(&left.url)?,
            snapshot.fresh_native_cache_load_for_url(&right.url)?,
        ))
    }) {
        Some((left_load, right_load)) => {
            compare_prefill_load(left_load, right_load).then_with(|| {
                left.router_inflight_load()
                    .cmp(&right.router_inflight_load())
            })
        }
        None => left
            .router_inflight_load()
            .cmp(&right.router_inflight_load()),
    }
}

fn prefill_load_key(load: &EngineReportedSchedulingLoad) -> (u64, u64, u64) {
    (
        load.num_waiting_uncached_tokens,
        load.num_waiting_reqs,
        load.num_running_reqs,
    )
}

/// Queue time to rank by. With no estimate, nothing waiting is a zero queue
/// and waiting work is unknown, ranked after every engine the Router can model.
fn prefill_queue_ms(load: &EngineReportedSchedulingLoad) -> f64 {
    match load.estimated_prefill_queue_ms {
        Some(ms) => ms,
        None if load.num_waiting_uncached_tokens == 0 => 0.0,
        None => f64::INFINITY,
    }
}

/// Lower queue time first, then the V3 load tuple.
/// Must stay a total order: `slice::sort_by` panics on a comparator that is not.
fn compare_prefill_load(
    left: &EngineReportedSchedulingLoad,
    right: &EngineReportedSchedulingLoad,
) -> Ordering {
    prefill_queue_ms(left)
        .total_cmp(&prefill_queue_ms(right))
        .then_with(|| prefill_load_key(left).cmp(&prefill_load_key(right)))
}

/// Ranks decode engines by per-DP-rank active occupancy; an engine that does
/// not report KV capacity ranks behind one that does.
pub(crate) fn compare_decode_engines(
    left: &Arc<Worker>,
    right: &Arc<Worker>,
    snapshot: Option<&EngineReportedLoadSnapshot>,
) -> Ordering {
    let left_dp = left.dp_ranks();
    let right_dp = right.dp_ranks();
    let left_local = u64::try_from(left.router_inflight_load()).unwrap_or(u64::MAX);
    let right_local = u64::try_from(right.router_inflight_load()).unwrap_or(u64::MAX);
    match snapshot.and_then(|snapshot| {
        Some((
            snapshot,
            snapshot.fresh_native_cache_load_for_url(&left.url)?,
            snapshot.fresh_native_cache_load_for_url(&right.url)?,
        ))
    }) {
        Some((snapshot, left_load, right_load)) => compare_decode_load(
            left_load,
            effective_decode_active(
                left_load,
                snapshot.fresh_native_rank_loads_for_url(&left.url),
                left,
            ),
            left_dp,
            right_load,
            effective_decode_active(
                right_load,
                snapshot.fresh_native_rank_loads_for_url(&right.url),
                right,
            ),
            right_dp,
        )
        .then_with(|| cmp_per_dp(left_local, left_dp, right_local, right_dp)),
        None => cmp_per_dp(left_local, left_dp, right_local, right_dp),
    }
}

fn compare_decode_load(
    left: &EngineReportedSchedulingLoad,
    left_active: u64,
    left_dp: u32,
    right: &EngineReportedSchedulingLoad,
    right_active: u64,
    right_dp: u32,
) -> Ordering {
    let kv_usage = match (left.max_total_num_tokens, right.max_total_num_tokens) {
        (left_cap, right_cap) if left_cap > 0 && right_cap > 0 => u128::from(left.num_used_tokens)
            .saturating_mul(u128::from(right_cap))
            .cmp(&u128::from(right.num_used_tokens).saturating_mul(u128::from(left_cap))),
        (left_cap, right_cap) => (left_cap == 0).cmp(&(right_cap == 0)),
    };
    cmp_per_dp(left_active, left_dp, right_active, right_dp)
        .then_with(|| {
            cmp_per_dp(
                left.num_waiting_reqs,
                left_dp,
                right.num_waiting_reqs,
                right_dp,
            )
        })
        .then(kv_usage)
        .then_with(|| left.num_used_tokens.cmp(&right.num_used_tokens))
}

/// Constant-time request view over one captured load snapshot.
///
/// External values are compared only when every candidate is present. Mixed
/// candidate sets use Router-local active load to preserve ordering.
///
/// The key-level helpers (`comparable_get`, `compare_*_keys`,
/// `select_min_by_load_key`) are `pub(crate)` only for legacy admission.
pub(crate) struct CandidateLoads<'a> {
    by_worker_id: HashMap<String, &'a EngineReportedSchedulingLoad>,
    decode_active_by_worker_id: HashMap<String, u64>,
    basic_by_worker_id: HashMap<String, &'a EngineReportedWorkerLoad>,
    local_active_by_worker_id: HashMap<String, usize>,
    dp_ranks_by_worker_id: HashMap<String, u32>,
    compare_engine: bool,
    compare_prefill_queue_ms: bool,
    compare_basic_engine: bool,
}

impl<'a> CandidateLoads<'a> {
    pub(crate) fn new<'w>(
        snapshot: Option<&'a EngineReportedLoadSnapshot>,
        workers: impl IntoIterator<Item = &'w Arc<Worker>>,
    ) -> Self {
        let workers: Vec<&Arc<Worker>> = workers.into_iter().collect();
        let local_active_by_worker_id: HashMap<String, usize> = workers
            .iter()
            .map(|worker| (worker.id.0.clone(), worker.router_inflight_load()))
            .collect();
        let dp_ranks_by_worker_id: HashMap<String, u32> = workers
            .iter()
            .map(|worker| (worker.id.0.clone(), worker.dp_ranks()))
            .collect();
        let by_worker_id = snapshot
            .into_iter()
            .flat_map(|snapshot| {
                workers.iter().filter_map(move |worker| {
                    snapshot
                        .fresh_native_cache_load_for_url(&worker.url)
                        .map(|load| (worker.id.0.clone(), load))
                })
            })
            .collect::<HashMap<_, _>>();
        let decode_active_by_worker_id = workers
            .iter()
            .filter_map(|worker| {
                by_worker_id.get(worker.id.0.as_str()).map(|load| {
                    let rank_loads =
                        snapshot.and_then(|s| s.fresh_native_rank_loads_for_url(&worker.url));
                    (
                        worker.id.0.clone(),
                        effective_decode_active(load, rank_loads, worker),
                    )
                })
            })
            .collect::<HashMap<_, _>>();
        let basic_by_worker_id = snapshot
            .into_iter()
            .flat_map(|snapshot| {
                workers.iter().filter_map(move |worker| {
                    snapshot
                        .fresh_load_for_url(&worker.url)
                        .map(|load| (worker.id.0.clone(), load))
                })
            })
            .collect::<HashMap<_, _>>();
        let compare_engine = !local_active_by_worker_id.is_empty()
            && by_worker_id.len() == local_active_by_worker_id.len();
        let compare_prefill_queue_ms = compare_engine
            && by_worker_id
                .values()
                .all(|load| prefill_queue_ms(load).is_finite());
        let compare_basic_engine = !local_active_by_worker_id.is_empty()
            && basic_by_worker_id.len() == local_active_by_worker_id.len();
        Self {
            by_worker_id,
            decode_active_by_worker_id,
            basic_by_worker_id,
            local_active_by_worker_id,
            dp_ranks_by_worker_id,
            compare_engine,
            compare_prefill_queue_ms,
            compare_basic_engine,
        }
    }

    pub(crate) fn get(
        &self,
        worker_id: &crate::discovery::WorkerId,
    ) -> Option<&'a EngineReportedSchedulingLoad> {
        self.by_worker_id.get(worker_id.0.as_str()).copied()
    }

    pub(crate) fn comparable_get(
        &self,
        worker_id: &crate::discovery::WorkerId,
    ) -> Option<&'a EngineReportedSchedulingLoad> {
        self.compare_engine.then(|| self.get(worker_id)).flatten()
    }

    fn load_key(&self, worker: &Arc<Worker>) -> LoadKey<'a> {
        LoadKey {
            load: self.comparable_get(&worker.id),
            decode_active: self
                .decode_active_by_worker_id
                .get(worker.id.0.as_str())
                .copied()
                .unwrap_or(u64::MAX),
            local_active: self
                .local_active_by_worker_id
                .get(worker.id.0.as_str())
                .copied()
                .unwrap_or(usize::MAX),
            dp_ranks: self
                .dp_ranks_by_worker_id
                .get(worker.id.0.as_str())
                .copied()
                .unwrap_or_else(|| worker.dp_ranks()),
        }
    }

    pub(crate) fn compare_prefill_load_keys(
        &self,
        left: &LoadKey<'a>,
        right: &LoadKey<'a>,
    ) -> Ordering {
        match (left.load, right.load) {
            (Some(left_load), Some(right_load)) => {
                let ord = if self.compare_prefill_queue_ms {
                    compare_prefill_load(left_load, right_load)
                } else {
                    prefill_load_key(left_load).cmp(&prefill_load_key(right_load))
                };
                ord.then_with(|| left.local_active.cmp(&right.local_active))
            }
            _ => left.local_active.cmp(&right.local_active),
        }
    }

    pub(crate) fn compare_decode_load_keys(
        &self,
        left: &LoadKey<'a>,
        right: &LoadKey<'a>,
    ) -> Ordering {
        let left_local = u64::try_from(left.local_active).unwrap_or(u64::MAX);
        let right_local = u64::try_from(right.local_active).unwrap_or(u64::MAX);
        match (left.load, right.load) {
            (Some(left_load), Some(right_load)) => compare_decode_load(
                left_load,
                left.decode_active,
                left.dp_ranks,
                right_load,
                right.decode_active,
                right.dp_ranks,
            )
            .then_with(|| cmp_per_dp(left_local, left.dp_ranks, right_local, right.dp_ranks)),
            _ => cmp_per_dp(left_local, left.dp_ranks, right_local, right.dp_ranks),
        }
    }

    pub(crate) fn compare_prefill_engines(
        &self,
        left: &Arc<Worker>,
        right: &Arc<Worker>,
    ) -> Ordering {
        self.compare_prefill_load_keys(&self.load_key(left), &self.load_key(right))
    }

    pub(crate) fn compare_decode_engines(
        &self,
        left: &Arc<Worker>,
        right: &Arc<Worker>,
    ) -> Ordering {
        self.compare_decode_load_keys(&self.load_key(left), &self.load_key(right))
    }

    pub(crate) fn prefill_pressure_source(&self) -> &'static str {
        // Queue time when every candidate has one and an estimate set any of
        // them; a set without a single estimate ties at zero and ranks on tokens.
        if self.compare_prefill_queue_ms
            && self
                .by_worker_id
                .values()
                .any(|load| load.estimated_prefill_queue_ms.is_some())
        {
            "estimated_prefill_queue_ms"
        } else if self.compare_engine {
            "native_queue_tokens"
        } else {
            "router_local"
        }
    }

    /// Returns a queue depth consistent with admission for this request.
    ///
    /// A fully covered candidate set uses `waiting + running`; otherwise the
    /// whole set uses Router-local active load. Dispatches after the snapshot
    /// are added to the reported value.
    pub(crate) fn score_load(&self, worker: &Arc<Worker>) -> usize {
        self.compare_basic_engine
            .then(|| self.basic_by_worker_id.get(worker.id.0.as_str()).copied())
            .flatten()
            .map(|load| {
                let recent_dispatches = worker
                    .slots_acquired_since(load.captured_at)
                    .try_into()
                    .unwrap_or(u64::MAX);
                load.num_waiting_reqs
                    .saturating_add(load.num_running_reqs)
                    .saturating_add(recent_dispatches)
                    .try_into()
                    .unwrap_or(usize::MAX)
            })
            .unwrap_or_else(|| {
                self.local_active_by_worker_id
                    .get(worker.id.0.as_str())
                    .copied()
                    .unwrap_or(usize::MAX)
            })
    }
    pub(crate) fn select_min_by_load_key(
        &self,
        candidates: Vec<Arc<Worker>>,
        compare: impl Fn(&Self, &LoadKey<'a>, &LoadKey<'a>) -> Ordering,
    ) -> Option<Arc<Worker>> {
        let mut candidates = candidates.into_iter();
        let mut best = candidates.next()?;
        let mut best_key = self.load_key(&best);
        for candidate in candidates {
            let key = self.load_key(&candidate);
            if compare(self, &key, &best_key).is_lt() {
                best = candidate;
                best_key = key;
            }
        }
        Some(best)
    }
}

pub(crate) struct LoadKey<'a> {
    load: Option<&'a EngineReportedSchedulingLoad>,
    decode_active: u64,
    local_active: usize,
    dp_ranks: u32,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::discovery::{ModelId, WorkerId, WorkerMode, WorkerSpec};
    use std::time::Instant;

    fn worker(id: &str) -> Arc<Worker> {
        Arc::new(Worker::new(WorkerSpec {
            id: WorkerId(id.into()),
            url: format!("http://{id}:30000"),
            mode: WorkerMode::Plain,
            model_ids: vec![ModelId("model".into())],
            ..Default::default()
        }))
    }

    /// `(worker, running, waiting)`; waiting doubles as uncached tokens.
    fn snapshot(entries: &[(&Arc<Worker>, u64, u64)]) -> EngineReportedLoadSnapshot {
        EngineReportedLoadSnapshot::from_native_cache_workers(
            7,
            entries
                .iter()
                .map(|(worker, running, waiting)| {
                    (
                        worker.url.clone(),
                        EngineReportedSchedulingLoad {
                            num_running_reqs: *running,
                            num_waiting_reqs: *waiting,
                            num_waiting_uncached_tokens: *waiting,
                            num_used_tokens: 0,
                            num_total_tokens: 0,
                            max_total_num_tokens: 100,
                            max_running_requests: 64,
                            prefill_throughput_tokens_per_s: None,
                            estimated_prefill_queue_ms: None,
                            captured_at: Instant::now(),
                        },
                    )
                })
                .collect(),
        )
    }

    #[test]
    fn prefill_ranking_uses_waiting_then_running_requests() {
        let busy = worker("busy");
        let idle = worker("idle");
        let loads = snapshot(&[(&busy, 1, 8), (&idle, 9, 2)]);
        assert!(compare_prefill_engines(&busy, &idle, Some(&loads)).is_gt());
    }

    #[test]
    fn missing_snapshot_uses_local_active_load() {
        let left = worker("left");
        let right = worker("right");
        let _guard = left.load_guard();
        assert!(compare_prefill_engines(&left, &right, None).is_gt());
    }

    #[test]
    fn decode_ranking_tie_is_not_broken_by_worker_id() {
        let (a, z) = (worker("a"), worker("z"));
        assert_eq!(compare_decode_engines(&a, &z, None), Ordering::Equal);
    }

    /// `waiting` doubles as uncached tokens; `queue_ms` is the estimate, if any.
    fn queue_load(waiting: u64, queue_ms: Option<f64>) -> EngineReportedSchedulingLoad {
        EngineReportedSchedulingLoad {
            num_running_reqs: 0,
            num_waiting_reqs: waiting,
            num_waiting_uncached_tokens: waiting,
            num_used_tokens: 0,
            num_total_tokens: 0,
            max_total_num_tokens: 100,
            max_running_requests: 64,
            prefill_throughput_tokens_per_s: queue_ms.map(|_| 1.0),
            estimated_prefill_queue_ms: queue_ms,
            captured_at: Instant::now(),
        }
    }

    /// `slice::sort_by` panics on a set of 21 or more unless the comparator is
    /// a total order, so the set mixes engines with and without an estimate.
    #[test]
    fn mixed_queue_time_presence_is_a_total_order() {
        let loads: Vec<_> = [
            queue_load(0, None),
            queue_load(5, None),
            queue_load(10, None),
            queue_load(0, Some(100.0)),
            queue_load(10, Some(10.0)),
            queue_load(5, Some(50.0)),
            queue_load(1, Some(f64::NAN)),
        ]
        .into_iter()
        .cycle()
        .take(40)
        .collect();
        for a in &loads {
            assert_eq!(compare_prefill_load(a, a), Ordering::Equal);
            for b in &loads {
                assert_eq!(
                    compare_prefill_load(a, b),
                    compare_prefill_load(b, a).reverse()
                );
                for c in &loads {
                    if compare_prefill_load(a, b).is_le() && compare_prefill_load(b, c).is_le() {
                        assert!(compare_prefill_load(a, c).is_le());
                    }
                }
            }
        }
        let mut sorted = loads.clone();
        sorted.sort_by(compare_prefill_load);
        // `total_cmp` puts the NaN estimate after +inf, so unknown engines are
        // only asserted to follow every finite queue time.
        let rank: Vec<f64> = sorted.iter().map(prefill_queue_ms).collect();
        assert!(rank.windows(2).all(|w| w[0].total_cmp(&w[1]).is_le()));
        assert_eq!(rank[0], 0.0);
        assert!(sorted[0].estimated_prefill_queue_ms.is_none());
        let last_finite = rank.iter().rposition(|r| r.is_finite()).unwrap();
        let first_unknown = rank.iter().position(|r| *r == f64::INFINITY).unwrap();
        assert!(last_finite < first_unknown);
        assert!(sorted[first_unknown].estimated_prefill_queue_ms.is_none());
    }

    #[test]
    fn pressure_source_is_queue_time_when_every_candidate_has_one() {
        let (busy, idle, unknown) = (worker("busy"), worker("idle"), worker("unknown"));
        let snapshot = EngineReportedLoadSnapshot::from_native_cache_workers(
            1,
            HashMap::from([
                (busy.url.clone(), queue_load(5, Some(50.0))),
                (idle.url.clone(), queue_load(0, None)),
                (unknown.url.clone(), queue_load(5, None)),
            ]),
        );
        let source = |workers: &[&Arc<Worker>]| {
            CandidateLoads::new(Some(&snapshot), workers.iter().copied()).prefill_pressure_source()
        };
        assert_eq!(source(&[&busy, &idle]), "estimated_prefill_queue_ms");
        assert_eq!(source(&[&idle]), "native_queue_tokens");
        assert_eq!(source(&[&busy, &idle, &unknown]), "native_queue_tokens");
    }

    #[test]
    fn one_stale_candidate_makes_the_set_compare_by_local_load() {
        let idle = worker("idle");
        let busy = worker("busy");
        let stale = worker("stale");
        let _idle_guards: Vec<_> = (0..5).map(|_| idle.load_guard()).collect();
        let _busy_guard = busy.load_guard();
        let snapshot = snapshot(&[(&idle, 0, 0), (&busy, 0, 1_000)]);

        let loads = CandidateLoads::new(Some(&snapshot), [&idle, &busy, &stale]);
        assert!(loads.get(&idle.id).is_some());
        assert!(loads.get(&stale.id).is_none());
        assert!(loads.compare_prefill_engines(&idle, &busy).is_gt());
    }

    fn dp_worker(id: &str, dp_ranks: u32) -> Arc<Worker> {
        use crate::workers::{EngineProfile, WireProtocol};
        Arc::new(Worker::with_cb_config(
            WorkerSpec {
                id: WorkerId(id.into()),
                url: format!("http://{id}:30000"),
                mode: WorkerMode::Decode,
                model_ids: vec![ModelId("model".into())],
                ..Default::default()
            },
            None,
            EngineProfile {
                protocol: WireProtocol::default(),
                dp_ranks,
                openai: None,
                grpc_port: None,
                supports_inline_system: false,
                prefill_answers_alone: false,
                media_url_policy: None,
                modality_support: Default::default(),
                decode_local_prefill: false,
                server_info_missing: false,
            },
        ))
    }

    fn decode_sched_load(
        running: u64,
        waiting: u64,
        used_tokens: u64,
        max_tokens: u64,
        captured_at: Instant,
    ) -> EngineReportedSchedulingLoad {
        EngineReportedSchedulingLoad {
            num_running_reqs: running,
            num_waiting_reqs: waiting,
            num_waiting_uncached_tokens: 0,
            num_used_tokens: used_tokens,
            num_total_tokens: used_tokens,
            max_total_num_tokens: max_tokens,
            max_running_requests: 256,
            prefill_throughput_tokens_per_s: None,
            estimated_prefill_queue_ms: None,
            captured_at,
        }
    }

    #[test]
    fn decode_burst_dispatches_break_frozen_cache_ties_and_ignore_old_draining_slots() {
        let cold_cache = dp_worker("cold_cache", 2);
        let warm_cache = dp_worker("warm_cache", 2);
        let base = Instant::now();
        let old_stream_at = base;
        let snapshot_at = base + Duration::from_secs(2);
        let dispatch_at = snapshot_at + Duration::from_millis(5);

        let snap = EngineReportedLoadSnapshot::from_native_cache_workers(
            1,
            HashMap::from([
                (
                    cold_cache.url.clone(),
                    decode_sched_load(0, 0, 0, 800_000, snapshot_at),
                ),
                (
                    warm_cache.url.clone(),
                    decode_sched_load(0, 0, 128_000, 800_000, snapshot_at),
                ),
            ]),
        );

        assert!(compare_decode_engines(&cold_cache, &warm_cache, Some(&snap)).is_lt());

        let _dispatched = cold_cache.timestamped_load_guard_at(dispatch_at);
        assert!(compare_decode_engines(&cold_cache, &warm_cache, Some(&snap)).is_gt());
        let candidates = CandidateLoads::new(Some(&snap), [&cold_cache, &warm_cache]);
        assert!(candidates
            .compare_decode_engines(&cold_cache, &warm_cache)
            .is_gt());

        // Partial heartbeat arriving 20ms after 3 burst dispatches (reporting only 1 queued)
        // retains the 2 unreported in-transit dispatches instead of collapsing load to 1.
        let _d2 = cold_cache.timestamped_load_guard_at(dispatch_at);
        let _d3 = cold_cache.timestamped_load_guard_at(dispatch_at);
        let partial_at = dispatch_at + Duration::from_millis(20);
        let partial_snap = EngineReportedLoadSnapshot::from_native_cache_workers(
            2,
            HashMap::from([
                (
                    cold_cache.url.clone(),
                    decode_sched_load(0, 1, 0, 800_000, partial_at),
                ),
                (
                    warm_cache.url.clone(),
                    decode_sched_load(2, 0, 128_000, 800_000, partial_at),
                ),
            ]),
        );
        assert!(compare_decode_engines(&cold_cache, &warm_cache, Some(&partial_snap)).is_gt());

        drop((_dispatched, _d2, _d3));

        let _draining = warm_cache.timestamped_load_guard_at(old_stream_at);
        let _fresh = cold_cache.timestamped_load_guard_at(dispatch_at);
        assert!(compare_decode_engines(&cold_cache, &warm_cache, Some(&snap)).is_gt());
    }

    #[test]
    fn heterogeneous_decode_pools_normalize_by_dp_ranks_and_keep_total_order() {
        let dep2 = dp_worker("dep2", 2);
        let dep4 = dp_worker("dep4", 4);
        let at = Instant::now();

        let snap = EngineReportedLoadSnapshot::from_native_cache_workers(
            1,
            HashMap::from([
                (
                    dep2.url.clone(),
                    decode_sched_load(10, 0, 40_000, 800_000, at),
                ),
                (
                    dep4.url.clone(),
                    decode_sched_load(16, 0, 80_000, 8_000_000, at),
                ),
            ]),
        );
        assert!(compare_decode_engines(&dep2, &dep4, Some(&snap)).is_gt());
        let loads = CandidateLoads::new(Some(&snap), [&dep2, &dep4]);
        assert!(loads.compare_decode_engines(&dep2, &dep4).is_gt());

        let _g2: Vec<_> = (0..2).map(|_| dep2.timestamped_load_guard_at(at)).collect();
        let _g4: Vec<_> = (0..3).map(|_| dep4.timestamped_load_guard_at(at)).collect();
        assert!(compare_decode_engines(&dep2, &dep4, None).is_gt());

        let raw_loads = [
            decode_sched_load(0, 0, 10, 100, at),
            decode_sched_load(0, 0, 15, 0, at),
            decode_sched_load(0, 0, 20, 1_000, at),
            decode_sched_load(4, 2, 50, 500, at),
            decode_sched_load(8, 1, 50, 500, at),
        ];
        let mut keys: Vec<_> = raw_loads
            .iter()
            .enumerate()
            .flat_map(|(i, l)| {
                [1u32, 2, 4].into_iter().map(move |dp| LoadKey {
                    load: Some(l),
                    decode_active: l.num_running_reqs + l.num_waiting_reqs + (i as u64 % 3),
                    local_active: i % 4,
                    dp_ranks: dp,
                })
            })
            .cycle()
            .take(45)
            .collect();
        let view = CandidateLoads::new(None, std::iter::empty());
        for a in &keys {
            assert_eq!(view.compare_decode_load_keys(a, a), Ordering::Equal);
            for b in &keys {
                assert_eq!(
                    view.compare_decode_load_keys(a, b),
                    view.compare_decode_load_keys(b, a).reverse()
                );
                for c in &keys {
                    if view.compare_decode_load_keys(a, b).is_le()
                        && view.compare_decode_load_keys(b, c).is_le()
                    {
                        assert!(view.compare_decode_load_keys(a, c).is_le());
                    }
                }
            }
        }
        keys.sort_by(|a, b| view.compare_decode_load_keys(a, b));
    }

    #[test]
    fn skewed_dp_rank_reports_do_not_double_count_dispatches() {
        use super::super::engine_reported_load::{
            EngineReportedLoadTable, LoadStat, NativeCacheRankLoad,
        };

        let skewed = dp_worker("skewed", 2);
        let steady = dp_worker("steady", 2);
        let t0 = Instant::now();
        let t_dispatch = t0 + Duration::from_millis(10);
        let t_rank1 = t0 + Duration::from_millis(30);
        let t_now = t0 + Duration::from_millis(35);

        let stat = |running: u64| LoadStat {
            num_running_reqs: running,
            num_waiting_reqs: 0,
            num_tokens: running * 1_000,
            max_total_num_tokens: 800_000,
            native_cache: Some(NativeCacheRankLoad {
                num_waiting_uncached_tokens: 0,
                num_total_tokens: running * 1_000,
                max_running_requests: 128,
                total_prefill_uncached_tokens: 0,
                total_prefill_busy_us: 0,
            }),
            telemetry: None,
        };

        let table = EngineReportedLoadTable::new();
        for rank in 0..2 {
            table.mark_expected_rank(&skewed.url, rank);
            table.mark_expected_rank(&steady.url, rank);
        }
        table.set(&skewed.url, 0, stat(0), t0);
        table.set(&skewed.url, 1, stat(2), t_rank1);
        table.set(&steady.url, 0, stat(1), t0);
        table.set(&steady.url, 1, stat(2), t_rank1);
        let snap = table.capture_snapshot(t_now);

        let r1 = skewed.decode_dispatch_guard_at(Some(1), t_dispatch);
        let r2 = skewed.decode_dispatch_guard_at(Some(1), t_dispatch);
        assert!(compare_decode_engines(&skewed, &steady, Some(&snap)).is_lt());
        let candidates = CandidateLoads::new(Some(&snap), [&skewed, &steady]);
        assert!(candidates.compare_decode_engines(&skewed, &steady).is_lt());
        drop((r1, r2));

        let u1 = skewed.timestamped_load_guard_at(t_dispatch);
        let u2 = skewed.timestamped_load_guard_at(t_dispatch);
        assert!(compare_decode_engines(&skewed, &steady, Some(&snap)).is_lt());
        drop((u1, u2));

        let s0a = skewed.decode_dispatch_guard_at(Some(0), t_dispatch);
        let s0b = skewed.decode_dispatch_guard_at(Some(0), t_dispatch);
        assert!(compare_decode_engines(&skewed, &steady, Some(&snap)).is_gt());
        drop((s0a, s0b));

        table.set(&skewed.url, 0, stat(2), t0);
        table.set(&skewed.url, 1, stat(0), t_rank1);
        let inverse_snap = table.capture_snapshot(t_now);
        let inv_u1 = skewed.timestamped_load_guard_at(t_dispatch);
        let inv_u2 = skewed.timestamped_load_guard_at(t_dispatch);
        assert!(compare_decode_engines(&skewed, &steady, Some(&inverse_snap)).is_gt());
        let inverse_candidates = CandidateLoads::new(Some(&inverse_snap), [&skewed, &steady]);
        assert!(inverse_candidates
            .compare_decode_engines(&skewed, &steady)
            .is_gt());
        drop((inv_u1, inv_u2));
    }
}
