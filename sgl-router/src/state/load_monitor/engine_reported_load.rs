// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! Engine-reported runtime load, fed by the load subscriber.
//!
//! Workers publish a [`LoadStat`] gauge on their dedicated load socket (see
//! `python/sglang/srt/managers/scheduler_components/load_publisher.py`). The
//! load subscriber routes those into this table, keyed per
//! `(worker_url, dp_rank)`. Request handling captures the freshest complete
//! aggregate and falls back to Router-local load when it is unavailable.
//!
//! Load is a *gauge*, not a delta: last value wins, no sequence/replay
//! semantics. Entries older than [`EngineReportedLoadTable::freshness`] are ignored.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use dashmap::DashMap;
use serde::de::{self, Deserializer, IgnoredAny, SeqAccess, Visitor};
use serde::Deserialize;

/// Per-rank load fields consumed by native Cache-Aware.
///
/// Short frames cannot drive admission or pressure guards, so native
/// `cache_aware` falls back to Router-local load.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NativeCacheRankLoad {
    pub num_waiting_uncached_tokens: u64,
    pub num_total_tokens: u64,
    pub max_running_requests: u64,
    pub total_prefill_uncached_tokens: u64,
    pub total_prefill_busy_us: u64,
}

/// Optional per-rank L3 prefetch and adaptive step counters (wire fields 11..17).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RankTelemetry {
    pub num_waiting_prefetch_tokens: u64,
    pub total_prefetch_tokens: u64,
    pub total_prefetch_busy_us: u64,
    pub total_prefill_steps: u64,
    pub total_decode_steps: u64,
    pub total_decode_busy_us: u64,
    pub total_prefetch_reqs: u64,
}

/// Aggregated per-worker monotonic counters read on demand by adaptive policies.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WorkerTelemetry {
    pub rank_count: u32,
    pub captured_at: Instant,
    pub total_prefill_uncached_tokens: u64,
    pub total_prefill_busy_us: u64,
    pub telemetry: RankTelemetry,
}

/// Per-scheduler runtime load snapshot. Mirrors the Python `LoadStat` in
/// `managers/scheduler_components/load_publisher.py`, published on the
/// worker's dedicated load socket (separate from KV-cache events).
///
/// The stable prefix remains `["LoadStat", running, waiting, used_tokens,
/// max_tokens, attn_dp_rank]`; V4 appends the V3 native Cache-Aware fields.
/// Older publishers therefore decode successfully with `native_cache=None`,
/// which deliberately excludes them from monitor-backed admission/guard.
#[derive(Debug, Clone, PartialEq)]
pub struct LoadStat {
    /// Requests currently running on the engine.
    pub num_running_reqs: u64,
    /// Requests queued waiting to run.
    pub num_waiting_reqs: u64,
    /// KV tokens currently in use.
    pub num_tokens: u64,
    /// KV-cache token capacity; 0 when unknown.
    pub max_total_num_tokens: u64,
    /// V3 native Cache-Aware semantics. `None` means the publisher is an old
    /// four-field #34608 producer or sent a truncated extension.
    pub native_cache: Option<NativeCacheRankLoad>,
    /// Optional trailing L3 prefetch and adaptive step counters (wire fields 11..17).
    pub telemetry: Option<RankTelemetry>,
}

/// Engine-reported request and KV counters for one worker, summed across DP ranks.
///
/// The four #34608 fields are summed across DP ranks. `captured_at` retains
/// the oldest rank timestamp so later local dispatches can be added.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EngineReportedWorkerLoad {
    pub num_running_reqs: u64,
    pub num_waiting_reqs: u64,
    pub num_tokens: u64,
    pub max_total_num_tokens: u64,
    pub captured_at: Instant,
}

/// One DP rank's fresh engine reading, for `--dp-rank-policy least_tokens`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RankLoad {
    pub rank: u32,
    /// KV tokens the rank has committed: in use, plus the prompt tokens of
    /// requests it holds but has not allocated for yet (the V4 feed's
    /// `num_total_tokens`); KV tokens in use alone from an older publisher.
    pub num_tokens: u64,
    /// Requests running or waiting on the rank.
    pub num_reqs: u64,
    /// When the router received the reading.
    pub at: Instant,
}

#[derive(Debug, Clone, Copy)]
pub(crate) enum RankLoadError {
    SingleRank,
    NoLoad,
    IncompleteRanks,
    StaleTtl,
}

/// Engine-reported per-worker scheduling load: capacity, queue pressure, and prefill estimates.
///
/// Shared by cache-aware, power-of-two, session-aware, and decode selection and admission.
///
/// Prefill throughput and queue time require two monotonic samples from every
/// DP rank. Initial samples and counter resets leave both values unavailable.
#[derive(Debug, Clone, PartialEq)]
pub struct EngineReportedSchedulingLoad {
    pub num_running_reqs: u64,
    pub num_waiting_reqs: u64,
    pub num_waiting_uncached_tokens: u64,
    pub num_used_tokens: u64,
    pub num_total_tokens: u64,
    pub max_total_num_tokens: u64,
    pub max_running_requests: u64,
    pub prefill_throughput_tokens_per_s: Option<f64>,
    pub estimated_prefill_queue_ms: Option<f64>,
    pub captured_at: Instant,
}

/// Immutable fleet-wide view of engine-reported load, captured once at request ingress.
///
/// Keys are worker URLs used for dispatch. Missing, stale, or rank-incomplete
/// workers are omitted and must use Router-local active load.
#[derive(Debug, Clone, Default)]
pub struct EngineReportedLoadSnapshot {
    pub version: u64,
    workers: HashMap<String, EngineReportedWorkerLoad>,
    /// Least pending prefill work on any one DP rank, for the workers in `workers`.
    min_rank_pending: HashMap<String, u64>,
    native_cache_workers: HashMap<String, EngineReportedSchedulingLoad>,
    native_rank_loads: HashMap<String, Vec<(u32, u64, Instant)>>,
}

impl EngineReportedLoadSnapshot {
    pub fn fresh_load_for_url(&self, worker_url: &str) -> Option<&EngineReportedWorkerLoad> {
        self.workers.get(worker_url)
    }

    /// Least pending prefill work on any one DP rank of the worker: queued
    /// requests plus uncached tokens still to prefill, including a chunked
    /// prefill's remainder. Zero means that rank is idle. A snapshot built from
    /// aggregates treats the worker as one rank.
    pub fn fresh_min_rank_pending_for_url(&self, worker_url: &str) -> Option<u64> {
        self.min_rank_pending.get(worker_url).copied().or_else(|| {
            self.fresh_load_for_url(worker_url)
                .map(|load| load.num_waiting_reqs)
        })
    }

    /// True when some worker in `fleet_urls` has a fresh queue reading
    /// strictly below `floor` — a destination where a diverted request would
    /// provably wait behind fewer than `floor` others. Workers with no fresh
    /// sample do not count: the saturation pin asks whether a provably better
    /// destination exists, and an unknown queue is not proof. This is the
    /// opposite polarity from the queue gate's fail-open, and the two
    /// compose: both leave the request with its prefix owner when the signal
    /// is missing.
    ///
    /// The caller passes the routable fleet rather than letting this scan the
    /// whole table: the table is router-wide, so it also holds decode peers,
    /// other models' workers, and workers no longer healthy enough to receive
    /// this request. None of those is a destination a diversion could reach,
    /// and a decode peer idling at zero waiting would otherwise veto the pin
    /// on every PD deployment.
    pub fn any_fresh_queue_below<'u>(
        &self,
        fleet_urls: impl IntoIterator<Item = &'u str>,
        floor: u64,
    ) -> bool {
        fleet_urls.into_iter().any(|url| {
            self.workers
                .get(url)
                .is_some_and(|load| load.num_waiting_reqs < floor)
        })
    }

    /// Returns only complete, fresh native Cache-Aware monitor data.
    pub fn fresh_native_cache_load_for_url(
        &self,
        worker_url: &str,
    ) -> Option<&EngineReportedSchedulingLoad> {
        self.native_cache_workers.get(worker_url)
    }

    pub(crate) fn fresh_native_rank_loads_for_url(
        &self,
        worker_url: &str,
    ) -> Option<&[(u32, u64, Instant)]> {
        self.native_rank_loads.get(worker_url).map(Vec::as_slice)
    }

    /// Builds a view from worker data that already passed freshness and rank checks.
    /// Production requests should use [`EngineReportedLoadTable::capture_snapshot`].
    pub fn from_workers(version: u64, workers: HashMap<String, EngineReportedWorkerLoad>) -> Self {
        Self {
            version,
            workers,
            min_rank_pending: HashMap::new(),
            native_cache_workers: HashMap::new(),
            native_rank_loads: HashMap::new(),
        }
    }

    /// Builds a test snapshot from complete native monitor data.
    /// Production requests must use [`EngineReportedLoadTable::capture_snapshot`].
    pub fn from_native_cache_workers(
        version: u64,
        workers: HashMap<String, EngineReportedSchedulingLoad>,
    ) -> Self {
        let basic = workers
            .iter()
            .map(|(url, load)| {
                (
                    url.clone(),
                    EngineReportedWorkerLoad {
                        num_running_reqs: load.num_running_reqs,
                        num_waiting_reqs: load.num_waiting_reqs,
                        num_tokens: load.num_used_tokens,
                        max_total_num_tokens: load.max_total_num_tokens,
                        captured_at: load.captured_at,
                    },
                )
            })
            .collect();
        Self {
            version,
            workers: basic,
            min_rank_pending: HashMap::new(),
            native_cache_workers: workers,
            native_rank_loads: HashMap::new(),
        }
    }
}

impl<'de> Deserialize<'de> for LoadStat {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct LoadStatVisitor;

        impl<'de> Visitor<'de> for LoadStatVisitor {
            type Value = LoadStat;

            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("a tagged msgpack array [\"LoadStat\", ...fields]")
            }

            fn visit_seq<A>(self, mut seq: A) -> Result<LoadStat, A::Error>
            where
                A: SeqAccess<'de>,
            {
                let tag: String = seq
                    .next_element()?
                    .ok_or_else(|| de::Error::missing_field("event tag"))?;
                if tag != "LoadStat" {
                    return Err(de::Error::custom(format!(
                        "expected \"LoadStat\" tag, got {tag:?}"
                    )));
                }
                // The Python publisher always emits all four counts. Treat a
                // shortened frame as malformed rather than inventing zeros:
                // a partial gauge must fall back to router-local load, never
                // make a worker appear artificially idle.
                let num_running_reqs: u64 = seq
                    .next_element()?
                    .ok_or_else(|| de::Error::missing_field("num_running_reqs"))?;
                let num_waiting_reqs: u64 = seq
                    .next_element()?
                    .ok_or_else(|| de::Error::missing_field("num_waiting_reqs"))?;
                let num_tokens: u64 = seq
                    .next_element()?
                    .ok_or_else(|| de::Error::missing_field("num_tokens"))?;
                let max_total_num_tokens: u64 = seq
                    .next_element()?
                    .ok_or_else(|| de::Error::missing_field("max_total_num_tokens"))?;
                // `attn_dp_rank` is informational: the subscriber's socket
                // rank is authoritative for aggregation. Keep accepting null
                // and integer values from both old and new publishers.
                let _attn_dp_rank: Option<IgnoredAny> = seq.next_element()?;

                // The extension is deliberately all-or-nothing. A four-field
                // #34608 message remains valid for lightweight queue routing,
                // but a partial semantic tail is not valid monitor data.
                let native_cache = match seq.next_element::<u64>()? {
                    None => None,
                    Some(num_waiting_uncached_tokens) => {
                        let num_total_tokens = seq
                            .next_element()?
                            .ok_or_else(|| de::Error::missing_field("num_total_tokens"))?;
                        let max_running_requests = seq
                            .next_element()?
                            .ok_or_else(|| de::Error::missing_field("max_running_requests"))?;
                        let total_prefill_uncached_tokens =
                            seq.next_element()?.ok_or_else(|| {
                                de::Error::missing_field("total_prefill_uncached_tokens")
                            })?;
                        let total_prefill_busy_us = seq
                            .next_element()?
                            .ok_or_else(|| de::Error::missing_field("total_prefill_busy_us"))?;
                        Some(NativeCacheRankLoad {
                            num_waiting_uncached_tokens,
                            num_total_tokens,
                            max_running_requests,
                            total_prefill_uncached_tokens,
                            total_prefill_busy_us,
                        })
                    }
                };
                let telemetry = match (native_cache.as_ref(), seq.next_element::<u64>()?) {
                    (Some(_), Some(num_waiting_prefetch_tokens)) => Some(RankTelemetry {
                        num_waiting_prefetch_tokens,
                        total_prefetch_tokens: seq.next_element()?.unwrap_or(0),
                        total_prefetch_busy_us: seq.next_element()?.unwrap_or(0),
                        total_prefill_steps: seq.next_element()?.unwrap_or(0),
                        total_decode_steps: seq.next_element()?.unwrap_or(0),
                        total_decode_busy_us: seq.next_element()?.unwrap_or(0),
                        total_prefetch_reqs: seq.next_element()?.unwrap_or(0),
                    }),
                    _ => None,
                };
                while seq.next_element::<IgnoredAny>()?.is_some() {}
                Ok(LoadStat {
                    num_running_reqs,
                    num_waiting_reqs,
                    num_tokens,
                    max_total_num_tokens,
                    native_cache,
                    telemetry,
                })
            }
        }

        deserializer.deserialize_seq(LoadStatVisitor)
    }
}

/// Decode a single load frame's msgpack payload into a [`LoadStat`].
pub fn decode_load_stat(payload: &[u8]) -> Result<LoadStat, rmp_serde::decode::Error> {
    rmp_serde::from_slice(payload)
}

/// A per-rank load snapshot older than this is treated as stale, so a silent
/// or slow publisher degrades to the router-side load signal rather than
/// pinning a worker at its last reported value.
const DEFAULT_FRESHNESS: Duration = Duration::from_secs(5);

#[derive(Debug, Clone)]
struct LoadEntry {
    load: LoadStat,
    /// Uncached prefill tokens per busy second, from the last two samples that
    /// showed prefill progress; an idle rank keeps the rate it last measured.
    prefill_tokens_per_s: Option<f64>,
    at: Instant,
}

/// `None` until the rank has shown prefill progress, and again after its
/// cumulative counters go backwards (an engine restart).
fn prefill_tokens_per_s(previous: Option<&LoadEntry>, load: &LoadStat) -> Option<f64> {
    let native = load.native_cache.as_ref()?;
    let previous = previous?;
    let before = previous.load.native_cache.as_ref()?;
    if native.total_prefill_uncached_tokens < before.total_prefill_uncached_tokens
        || native.total_prefill_busy_us < before.total_prefill_busy_us
    {
        return None;
    }
    let tokens = native.total_prefill_uncached_tokens - before.total_prefill_uncached_tokens;
    let busy_us = native.total_prefill_busy_us - before.total_prefill_busy_us;
    if tokens == 0 || busy_us == 0 {
        return previous.prefill_tokens_per_s;
    }
    Some(1_000_000.0 * tokens as f64 / busy_us as f64)
}

type NativeRankObservation = (LoadStat, Option<f64>, bool, Instant);
type NativeWorkerObservations = HashMap<u32, NativeRankObservation>;

/// Per-`(worker_url, dp_rank)` engine-reported load, written by the load
/// subscriber pump and captured once at request ingress.
#[derive(Debug)]
pub struct EngineReportedLoadTable {
    /// Keyed by worker so the per-request decode path ([`Self::rank_loads`])
    /// reads one worker's ranks instead of scanning the cluster.
    by_rank: DashMap<String, BTreeMap<u32, LoadEntry>>,
    /// Per-rank publishers the worker advertised. A worker is usable only
    /// when every advertised rank has a fresh value; accepting a partial
    /// aggregate would make a silent rank look idle and attract traffic.
    expected: DashMap<String, BTreeSet<u32>>,
    freshness: Duration,
    version: AtomicU64,
}

impl EngineReportedLoadTable {
    pub fn new() -> Arc<Self> {
        Arc::new(Self {
            by_rank: DashMap::new(),
            expected: DashMap::new(),
            freshness: DEFAULT_FRESHNESS,
            version: AtomicU64::new(0),
        })
    }

    #[cfg(test)]
    pub fn with_freshness(freshness: Duration) -> Arc<Self> {
        Arc::new(Self {
            by_rank: DashMap::new(),
            expected: DashMap::new(),
            freshness,
            version: AtomicU64::new(0),
        })
    }

    /// Record the latest load for one `(worker_url, dp_rank)`.
    pub fn set(&self, url: &str, dp_rank: u32, load: LoadStat, at: Instant) {
        let mut ranks = self.by_rank.entry(url.to_string()).or_default();
        let prefill_tokens_per_s = prefill_tokens_per_s(ranks.get(&dp_rank), &load);
        ranks.insert(
            dp_rank,
            LoadEntry {
                load,
                prefill_tokens_per_s,
                at,
            },
        );
        drop(ranks);
        self.version.fetch_add(1, Ordering::Relaxed);
    }

    /// Mark one advertised scheduler rank as expected to publish load.
    pub fn mark_expected_rank(&self, url: &str, dp_rank: u32) {
        if self
            .expected
            .entry(url.to_string())
            .or_default()
            .insert(dp_rank)
        {
            self.version.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Number of workers expected to publish load.
    pub fn expected_count(&self) -> usize {
        self.expected.len()
    }

    /// Shared accumulation pass behind [`Self::capture_snapshot`]. It sums
    /// fields across ranks and keeps the oldest snapshot timestamp, but only for workers whose
    /// every advertised rank is present and fresh**. A missing or stale rank is
    /// omitted, so the caller falls back to its own load signal. (Summing
    /// only the fresh ranks would make a worker whose other ranks went silent
    /// look misleadingly idle and draw *more* traffic.) Callers that never
    /// registered expected ranks retain the all-known-ranks rule. The oldest
    /// timestamp represents the freshness of the complete aggregate.
    /// Also records each such worker's least pending prefill work on any one rank.
    fn fresh_worker_loads(
        &self,
        now: Instant,
        min_rank_pending: &mut HashMap<String, u64>,
    ) -> HashMap<String, EngineReportedWorkerLoad> {
        // url -> rank -> (reported load, fresh, timestamp).
        let mut observed: HashMap<String, HashMap<u32, (LoadStat, bool, Instant)>> = HashMap::new();
        for entry in self.by_rank.iter() {
            let ranks = observed.entry(entry.key().clone()).or_default();
            for (&rank, le) in entry.value() {
                let fresh = now.saturating_duration_since(le.at) <= self.freshness;
                ranks.insert(rank, (le.load.clone(), fresh, le.at));
            }
        }
        let mut expected: HashMap<String, HashSet<u32>> = HashMap::new();
        for entry in self.expected.iter() {
            expected
                .entry(entry.key().clone())
                .or_default()
                .extend(entry.value().iter().copied());
        }

        let workers: HashSet<String> = observed.keys().chain(expected.keys()).cloned().collect();
        workers
            .into_iter()
            .filter_map(|url| {
                let ranks = observed.get(&url)?;
                let required: Vec<u32> = match expected.get(&url) {
                    Some(expected_ranks) => expected_ranks.iter().copied().collect(),
                    None => ranks.keys().copied().collect(),
                };
                let mut num_running_reqs = 0u64;
                let mut num_waiting_reqs = 0u64;
                let mut num_tokens = 0u64;
                let mut max_total_num_tokens = 0u64;
                let mut min_pending = u64::MAX;
                let mut oldest_at = None;
                for rank in required {
                    let (load, fresh, at) = ranks.get(&rank)?;
                    if !fresh {
                        return None;
                    }
                    num_running_reqs = num_running_reqs.saturating_add(load.num_running_reqs);
                    num_waiting_reqs = num_waiting_reqs.saturating_add(load.num_waiting_reqs);
                    num_tokens = num_tokens.saturating_add(load.num_tokens);
                    max_total_num_tokens =
                        max_total_num_tokens.saturating_add(load.max_total_num_tokens);
                    let uncached = load.native_cache.as_ref();
                    let uncached = uncached.map_or(0, |n| n.num_waiting_uncached_tokens);
                    min_pending = min_pending.min(load.num_waiting_reqs.saturating_add(uncached));
                    oldest_at = Some(oldest_at.map_or(*at, |oldest: Instant| oldest.min(*at)));
                }
                oldest_at.map(|captured_at| {
                    min_rank_pending.insert(url.clone(), min_pending);
                    (
                        url,
                        EngineReportedWorkerLoad {
                            num_running_reqs,
                            num_waiting_reqs,
                            num_tokens,
                            max_total_num_tokens,
                            captured_at,
                        },
                    )
                })
            })
            .collect()
    }

    /// Aggregates complete native Cache-Aware monitor data.
    ///
    /// Every rank must be fresh, capacity-valid, and include the #34608
    /// extension. Otherwise the worker is omitted from monitor-backed guards.
    fn fresh_native_cache_worker_loads(
        &self,
        now: Instant,
        native_rank_loads: &mut HashMap<String, Vec<(u32, u64, Instant)>>,
    ) -> HashMap<String, EngineReportedSchedulingLoad> {
        let mut observed: HashMap<String, NativeWorkerObservations> = HashMap::new();
        for entry in self.by_rank.iter() {
            let ranks = observed.entry(entry.key().clone()).or_default();
            for (&rank, le) in entry.value() {
                let fresh = now.saturating_duration_since(le.at) <= self.freshness;
                ranks.insert(
                    rank,
                    (le.load.clone(), le.prefill_tokens_per_s, fresh, le.at),
                );
            }
        }
        let mut expected: HashMap<String, HashSet<u32>> = HashMap::new();
        for entry in self.expected.iter() {
            expected
                .entry(entry.key().clone())
                .or_default()
                .extend(entry.value().iter().copied());
        }
        let workers: HashSet<String> = observed.keys().chain(expected.keys()).cloned().collect();
        workers
            .into_iter()
            .filter_map(|url| {
                let ranks = observed.get(&url)?;
                let required: Vec<u32> = match expected.get(&url) {
                    Some(expected_ranks) => expected_ranks.iter().copied().collect(),
                    None => ranks.keys().copied().collect(),
                };
                let mut num_running_reqs = 0u64;
                let mut num_waiting_reqs = 0u64;
                let mut num_waiting_uncached_tokens = 0u64;
                let mut num_used_tokens = 0u64;
                let mut num_total_tokens = 0u64;
                let mut max_total_num_tokens = 0u64;
                let mut max_running_requests = 0u64;
                let mut oldest_at = None;
                let mut prefill_throughput_tokens_per_s = 0.0f64;
                let mut complete_prefill_sample = !required.is_empty();
                let mut rank_loads = Vec::with_capacity(required.len());

                for rank in required {
                    let (load, rank_tokens_per_s, fresh, at) = ranks.get(&rank)?;
                    let native = load.native_cache.as_ref()?;
                    if !fresh || load.max_total_num_tokens == 0 || native.max_running_requests == 0
                    {
                        return None;
                    }
                    num_running_reqs = num_running_reqs.saturating_add(load.num_running_reqs);
                    num_waiting_reqs = num_waiting_reqs.saturating_add(load.num_waiting_reqs);
                    num_waiting_uncached_tokens = num_waiting_uncached_tokens
                        .saturating_add(native.num_waiting_uncached_tokens);
                    num_used_tokens = num_used_tokens.saturating_add(load.num_tokens);
                    num_total_tokens = num_total_tokens.saturating_add(native.num_total_tokens);
                    max_total_num_tokens =
                        max_total_num_tokens.saturating_add(load.max_total_num_tokens);
                    max_running_requests =
                        max_running_requests.saturating_add(native.max_running_requests);
                    oldest_at = Some(oldest_at.map_or(*at, |oldest: Instant| oldest.min(*at)));
                    rank_loads.push((
                        rank,
                        load.num_running_reqs.saturating_add(load.num_waiting_reqs),
                        *at,
                    ));

                    match rank_tokens_per_s {
                        Some(rate) => prefill_throughput_tokens_per_s += rate,
                        None => complete_prefill_sample = false,
                    }
                }
                let prefill_throughput_tokens_per_s =
                    complete_prefill_sample.then_some(prefill_throughput_tokens_per_s);
                let estimated_prefill_queue_ms = prefill_throughput_tokens_per_s
                    .map(|rate| 1_000.0 * num_waiting_uncached_tokens as f64 / rate);
                oldest_at.map(|captured_at| {
                    native_rank_loads.insert(url.clone(), rank_loads);
                    (
                        url,
                        EngineReportedSchedulingLoad {
                            num_running_reqs,
                            num_waiting_reqs,
                            num_waiting_uncached_tokens,
                            num_used_tokens,
                            num_total_tokens,
                            max_total_num_tokens,
                            max_running_requests,
                            prefill_throughput_tokens_per_s,
                            estimated_prefill_queue_ms,
                            captured_at,
                        },
                    )
                })
            })
            .collect()
    }

    /// One fresh reading per DP rank of one worker, in rank order, for
    /// `--dp-rank-policy least_tokens`. `None` unless every rank the worker
    /// advertised (or, with no advertisement, every rank observed) is fresh,
    /// by the same rule as [`Self::capture_snapshot`]: a silent rank must not
    /// look idle and draw traffic. Read at selection time rather than from
    /// the request's ingress snapshot because in PD mode the decode rank is
    /// chosen after the admission wait.
    pub fn fresh_rank_loads(&self, worker_url: &str, now: Instant) -> Option<Vec<RankLoad>> {
        self.rank_loads(worker_url, now, None).ok()
    }

    /// Whether this worker has any reported or expected rank load entries.
    pub(crate) fn has_worker(&self, worker_url: &str) -> bool {
        self.by_rank.contains_key(worker_url) || self.expected.contains_key(worker_url)
    }

    /// Live decode additionally requires dense ranks and a shorter TTL.
    pub(crate) fn rank_loads(
        &self,
        worker_url: &str,
        now: Instant,
        decode: Option<(usize, Duration)>,
    ) -> Result<Vec<RankLoad>, RankLoadError> {
        if matches!(decode, Some((0..=1, _))) {
            return Err(RankLoadError::SingleRank);
        }
        let Some(observed) = self.by_rank.get(worker_url) else {
            return Err(RankLoadError::NoLoad);
        };
        if observed.is_empty() {
            return Err(RankLoadError::NoLoad);
        }
        let to_rank_load = |rank: u32, entry: &LoadEntry| RankLoad {
            rank,
            // Queued requests hold no KV yet, so in-use tokens alone make
            // a rank with a deep queue look lightest.
            num_tokens: entry
                .load
                .native_cache
                .as_ref()
                .map_or(entry.load.num_tokens, |native| native.num_total_tokens),
            num_reqs: entry
                .load
                .num_running_reqs
                .saturating_add(entry.load.num_waiting_reqs),
            at: entry.at,
        };
        let expected = self.expected.get(worker_url);
        let req_len = expected.as_ref().map_or(observed.len(), |r| r.len());
        let mut ttl = self.freshness;
        if let Some((n, max_age)) = decode {
            if req_len != n {
                return Err(RankLoadError::IncompleteRanks);
            }
            ttl = ttl.min(max_age);
        }
        // A missing rank takes precedence even if another reading has expired.
        let mut rows = Vec::with_capacity(req_len);
        let mut stale = false;
        if let Some(expected_ranks) = expected.as_deref() {
            for (i, &rank) in expected_ranks.iter().enumerate() {
                if decode.is_some() && rank as usize != i {
                    return Err(RankLoadError::IncompleteRanks);
                }
                let entry = observed.get(&rank).ok_or(RankLoadError::IncompleteRanks)?;
                stale |= now.saturating_duration_since(entry.at) > ttl;
                rows.push(to_rank_load(rank, entry));
            }
        } else {
            for (i, (&rank, entry)) in observed.iter().enumerate() {
                if decode.is_some() && rank as usize != i {
                    return Err(RankLoadError::IncompleteRanks);
                }
                stale |= now.saturating_duration_since(entry.at) > ttl;
                rows.push(to_rank_load(rank, entry));
            }
        }
        if stale {
            return Err(RankLoadError::StaleTtl);
        }
        Ok(rows)
    }

    /// Captures one immutable view for all routing decisions in a request.
    pub fn capture_snapshot(&self, now: Instant) -> EngineReportedLoadSnapshot {
        let mut min_rank_pending = HashMap::new();
        let mut native_rank_loads = HashMap::new();
        let native_cache_workers =
            self.fresh_native_cache_worker_loads(now, &mut native_rank_loads);
        EngineReportedLoadSnapshot {
            version: self.version.load(Ordering::Acquire),
            workers: self.fresh_worker_loads(now, &mut min_rank_pending),
            min_rank_pending,
            native_cache_workers,
            native_rank_loads,
        }
    }

    /// Aggregates fresh monotonic counters per worker on demand (not called on
    /// the default `capture_snapshot` path so non-adaptive policies pay zero cost).
    pub fn fresh_worker_telemetry(&self, now: Instant) -> HashMap<String, WorkerTelemetry> {
        #[derive(Clone, Copy)]
        struct RankSample {
            prefill_tokens: u64,
            prefill_busy_us: u64,
            telemetry: RankTelemetry,
            at: Instant,
        }

        let mut by_url: HashMap<String, HashMap<u32, RankSample>> = HashMap::new();
        for entry in self.by_rank.iter() {
            let samples = by_url.entry(entry.key().clone()).or_default();
            for (&rank, le) in entry.value() {
                if now.saturating_duration_since(le.at) > self.freshness {
                    continue;
                }
                if let Some(native) = le.load.native_cache.as_ref() {
                    samples.insert(
                        rank,
                        RankSample {
                            prefill_tokens: native.total_prefill_uncached_tokens,
                            prefill_busy_us: native.total_prefill_busy_us,
                            telemetry: le.load.telemetry.unwrap_or_default(),
                            at: le.at,
                        },
                    );
                }
            }
        }
        let mut expected: HashMap<String, Vec<u32>> = HashMap::new();
        for entry in self.expected.iter() {
            expected
                .entry(entry.key().clone())
                .or_default()
                .extend(entry.value().iter().copied());
        }
        by_url
            .into_iter()
            .filter_map(|(url, ranks)| {
                let required: Vec<u32> = expected
                    .remove(&url)
                    .unwrap_or_else(|| ranks.keys().copied().collect());
                let mut acc = RankTelemetry::default();
                let (mut pf_tokens, mut pf_us, mut oldest) = (0u64, 0u64, None::<Instant>);
                for rank in &required {
                    let sample = *ranks.get(rank)?;
                    let tel = sample.telemetry;
                    pf_tokens = pf_tokens.saturating_add(sample.prefill_tokens);
                    pf_us = pf_us.saturating_add(sample.prefill_busy_us);
                    acc.num_waiting_prefetch_tokens = acc
                        .num_waiting_prefetch_tokens
                        .saturating_add(tel.num_waiting_prefetch_tokens);
                    acc.total_prefetch_tokens = acc
                        .total_prefetch_tokens
                        .saturating_add(tel.total_prefetch_tokens);
                    acc.total_prefetch_busy_us = acc
                        .total_prefetch_busy_us
                        .saturating_add(tel.total_prefetch_busy_us);
                    acc.total_prefill_steps = acc
                        .total_prefill_steps
                        .saturating_add(tel.total_prefill_steps);
                    acc.total_decode_steps = acc
                        .total_decode_steps
                        .saturating_add(tel.total_decode_steps);
                    acc.total_decode_busy_us = acc
                        .total_decode_busy_us
                        .saturating_add(tel.total_decode_busy_us);
                    acc.total_prefetch_reqs = acc
                        .total_prefetch_reqs
                        .saturating_add(tel.total_prefetch_reqs);
                    oldest = Some(oldest.map_or(sample.at, |o| o.min(sample.at)));
                }
                Some((
                    url,
                    WorkerTelemetry {
                        rank_count: required.len() as u32,
                        captured_at: oldest?,
                        total_prefill_uncached_tokens: pf_tokens,
                        total_prefill_busy_us: pf_us,
                        telemetry: acc,
                    },
                ))
            })
            .collect()
    }

    /// Drop every rank entry (and the expected mark) for a worker. Called on
    /// worker removal so a re-added worker does not leave stale load behind.
    pub fn forget_worker(&self, url: &str) {
        self.by_rank.remove(url);
        self.expected.remove(url);
        self.version.fetch_add(1, Ordering::Relaxed);
    }

    #[cfg(test)]
    pub fn entry_count(&self) -> usize {
        self.by_rank.iter().map(|e| e.value().len()).sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn load(running: u64, waiting: u64) -> LoadStat {
        LoadStat {
            num_running_reqs: running,
            num_waiting_reqs: waiting,
            num_tokens: 0,
            max_total_num_tokens: 0,
            native_cache: None,
            telemetry: None,
        }
    }

    #[test]
    fn load_wire_rejects_wrong_tag_and_missing_counts() {
        let mut wrong_tag = Vec::new();
        rmp::encode::write_array_len(&mut wrong_tag, 5).unwrap();
        rmp::encode::write_str(&mut wrong_tag, "OtherStat").unwrap();
        for value in [1, 2, 3, 4] {
            rmp::encode::write_u64(&mut wrong_tag, value).unwrap();
        }
        assert!(decode_load_stat(&wrong_tag).is_err());

        let mut missing_count = Vec::new();
        rmp::encode::write_array_len(&mut missing_count, 4).unwrap();
        rmp::encode::write_str(&mut missing_count, "LoadStat").unwrap();
        for value in [1, 2, 3] {
            rmp::encode::write_u64(&mut missing_count, value).unwrap();
        }
        assert!(decode_load_stat(&missing_count).is_err());
    }

    #[test]
    fn load_wire_preserves_the_v3_native_cache_extension_and_accepts_old_short_frames() {
        let mut full = Vec::new();
        rmp::encode::write_array_len(&mut full, 11).unwrap();
        rmp::encode::write_str(&mut full, "LoadStat").unwrap();
        for value in [2, 3, 4, 100] {
            rmp::encode::write_u64(&mut full, value).unwrap();
        }
        rmp::encode::write_nil(&mut full).unwrap();
        for value in [500, 600, 32, 1_000, 2_000] {
            rmp::encode::write_u64(&mut full, value).unwrap();
        }
        let decoded = decode_load_stat(&full).expect("complete extended LoadStat decodes");
        assert_eq!(decoded.num_running_reqs, 2);
        assert_eq!(
            decoded
                .native_cache
                .expect("extension must be retained")
                .num_waiting_uncached_tokens,
            500
        );

        let mut old = Vec::new();
        rmp::encode::write_array_len(&mut old, 6).unwrap();
        rmp::encode::write_str(&mut old, "LoadStat").unwrap();
        for value in [2, 3, 4, 100] {
            rmp::encode::write_u64(&mut old, value).unwrap();
        }
        rmp::encode::write_nil(&mut old).unwrap();
        assert!(
            decode_load_stat(&old)
                .expect("old #34608 four-field frame remains decodable")
                .native_cache
                .is_none(),
            "short frames must never be promoted to complete native monitor data"
        );
    }

    #[test]
    fn load_wire_matches_python_golden_bytes() {
        // Exact hex pinned in test/registered/unit/managers/test_loadstat_wire.py
        // (`test_loadstat_golden_bytes`) so Python and Rust agree on the 18-slot wire format.
        const GOLDEN_HEX: &str =
            "dc0012a84c6f6164537461740703cd0400cd200002000000000000000000000000";
        let bytes: Vec<u8> = (0..GOLDEN_HEX.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&GOLDEN_HEX[i..i + 2], 16).unwrap())
            .collect();
        let decoded = decode_load_stat(&bytes).expect("Python golden LoadStat frame must decode");
        assert_eq!(decoded.num_running_reqs, 7);
        assert_eq!(decoded.num_waiting_reqs, 3);
        assert_eq!(decoded.num_tokens, 1024);
        assert_eq!(decoded.max_total_num_tokens, 8192);
        assert_eq!(
            decoded.native_cache,
            Some(NativeCacheRankLoad {
                num_waiting_uncached_tokens: 0,
                num_total_tokens: 0,
                max_running_requests: 0,
                total_prefill_uncached_tokens: 0,
                total_prefill_busy_us: 0,
            })
        );
        assert_eq!(decoded.telemetry, Some(RankTelemetry::default()));
    }

    fn with_tokens(num_tokens: u64) -> LoadStat {
        LoadStat {
            num_tokens,
            ..load(0, 0)
        }
    }

    #[test]
    fn rank_loads_need_every_advertised_rank_fresh() {
        let t = EngineReportedLoadTable::with_freshness(Duration::from_millis(10));
        let now = Instant::now();
        let tokens = |at: Instant| {
            t.fresh_rank_loads("http://w:30000", at).map(|loads| {
                loads
                    .iter()
                    .map(|l| (l.rank, l.num_tokens))
                    .collect::<Vec<_>>()
            })
        };
        assert_eq!(tokens(now), None);
        t.set("http://w:30000", 1, with_tokens(300), now);
        t.set("http://w:30000", 0, with_tokens(700), now);
        t.set("http://other:30000", 0, with_tokens(1), now);
        // Nothing advertised: every observed rank counts, in rank order.
        assert_eq!(tokens(now), Some(vec![(0, 700), (1, 300)]));
        // An advertised rank that never published hides the whole worker.
        for rank in 0..3 {
            t.mark_expected_rank("http://w:30000", rank);
        }
        assert_eq!(tokens(now), None);
        t.set("http://w:30000", 2, with_tokens(0), now);
        assert_eq!(tokens(now), Some(vec![(0, 700), (1, 300), (2, 0)]));
        // So does one whose reading went stale.
        let later = now + Duration::from_secs(1);
        t.set("http://w:30000", 0, with_tokens(700), later);
        t.set("http://w:30000", 1, with_tokens(300), later);
        assert_eq!(tokens(later), None);
        // Each reading keeps its own timestamp and request count.
        t.set("http://w:30000", 2, load(3, 2), later);
        let rank_2 = t.fresh_rank_loads("http://w:30000", later).unwrap()[2];
        assert_eq!((rank_2.num_reqs, rank_2.at), (5, later));
        // A V4 publisher's total (in use plus queued prompts) replaces in use.
        let native = NativeCacheRankLoad {
            num_waiting_uncached_tokens: 0,
            num_total_tokens: 900,
            max_running_requests: 8,
            total_prefill_uncached_tokens: 0,
            total_prefill_busy_us: 0,
        };
        let total = LoadStat {
            native_cache: Some(native),
            ..with_tokens(700)
        };
        t.set("http://w:30000", 0, total, later);
        assert_eq!(tokens(later).unwrap()[0], (0, 900));
    }

    #[test]
    fn sums_queue_depth_across_ranks() {
        let t = EngineReportedLoadTable::new();
        let now = Instant::now();
        t.set("http://w:30000", 0, load(5, 1), now);
        t.set("http://w:30000", 1, load(3, 2), now);
        let fresh = t.capture_snapshot(now);
        // (5+1) + (3+2) = 11
        let load = fresh.fresh_load_for_url("http://w:30000").unwrap();
        assert_eq!(load.num_running_reqs + load.num_waiting_reqs, 11);
    }

    #[test]
    fn stale_entries_are_dropped_from_snapshot() {
        let t = EngineReportedLoadTable::with_freshness(Duration::from_millis(10));
        let old = Instant::now();
        t.set("http://w:30000", 0, load(9, 9), old);
        // A read far in the future sees the entry as stale -> worker absent.
        let later = old + Duration::from_secs(60);
        assert!(t
            .capture_snapshot(later)
            .fresh_load_for_url("http://w:30000")
            .is_none());
    }

    #[test]
    fn forget_worker_clears_all_ranks() {
        let t = EngineReportedLoadTable::new();
        let now = Instant::now();
        t.set("http://w:30000", 0, load(1, 0), now);
        t.set("http://w:30000", 1, load(1, 0), now);
        t.set("http://other:30000", 0, load(1, 0), now);
        t.forget_worker("http://w:30000");
        assert_eq!(t.entry_count(), 1);
        let snapshot = t.capture_snapshot(now);
        assert!(snapshot.fresh_load_for_url("http://w:30000").is_none());
        assert!(snapshot.fresh_load_for_url("http://other:30000").is_some());
    }

    /// A worker with any stale rank is omitted entirely (not summed over only
    /// its fresh ranks), so a partially-silent worker falls back to the
    /// router-side counter instead of looking misleadingly idle.
    #[test]
    fn partial_freshness_excludes_worker() {
        let t = EngineReportedLoadTable::with_freshness(Duration::from_secs(5));
        let now = Instant::now();
        let stale = now - Duration::from_secs(3600);
        t.set("http://w:30000", 0, load(5, 1), now); // fresh
        t.set("http://w:30000", 1, load(9, 9), stale); // stale
        assert!(
            t.capture_snapshot(now)
                .fresh_load_for_url("http://w:30000")
                .is_none(),
            "any stale rank must drop the whole worker from the snapshot"
        );
    }

    #[test]
    fn missing_expected_rank_excludes_worker() {
        let t = EngineReportedLoadTable::new();
        let now = Instant::now();
        t.mark_expected_rank("http://w:30000", 0);
        t.mark_expected_rank("http://w:30000", 1);
        t.set("http://w:30000", 0, load(5, 1), now);
        assert!(
            t.capture_snapshot(now)
                .fresh_load_for_url("http://w:30000")
                .is_none(),
            "an advertised rank without a reading must not produce a partial aggregate"
        );

        t.set("http://w:30000", 1, load(3, 2), now);
        let snapshot = t.capture_snapshot(now);
        let load = snapshot.fresh_load_for_url("http://w:30000").unwrap();
        assert_eq!(load.num_running_reqs + load.num_waiting_reqs, 11);
    }

    #[test]
    fn capture_snapshot_uses_the_earliest_rank_timestamp() {
        let t = EngineReportedLoadTable::new();
        let earlier = Instant::now() - Duration::from_secs(2);
        let later = earlier + Duration::from_secs(1);
        t.set("http://w:30000", 0, load(5, 1), later);
        t.set("http://w:30000", 1, load(3, 2), earlier);
        let now = later + Duration::from_millis(1);
        let snapshot = t.capture_snapshot(now);
        let load = snapshot.fresh_load_for_url("http://w:30000").unwrap();
        assert_eq!(load.num_running_reqs + load.num_waiting_reqs, 11);
        assert_eq!(load.captured_at, earlier);
    }

    #[test]
    fn expected_count_tracks_marked_workers_and_forget() {
        let t = EngineReportedLoadTable::new();
        assert_eq!(t.expected_count(), 0);
        t.mark_expected_rank("http://w:30000", 0);
        t.mark_expected_rank("http://w:30000", 1); // same worker
        t.mark_expected_rank("http://other:30000", 0);
        assert_eq!(t.expected_count(), 2);
        t.forget_worker("http://w:30000");
        assert_eq!(t.expected_count(), 1);
    }

    #[test]
    fn complete_v3_semantic_samples_derive_prefill_queue_time() {
        let t = EngineReportedLoadTable::new();
        let first = Instant::now();
        let second = first + Duration::from_secs(2);
        let mut old = load(2, 3);
        old.num_tokens = 16_000;
        old.max_total_num_tokens = 32_000;
        old.native_cache = Some(NativeCacheRankLoad {
            num_waiting_uncached_tokens: 1_000,
            num_total_tokens: 20_000,
            max_running_requests: 64,
            total_prefill_uncached_tokens: 10_000,
            total_prefill_busy_us: 2_000_000,
        });
        let mut new = old.clone();
        new.num_tokens = 20_000;
        let native = new
            .native_cache
            .as_mut()
            .expect("test sample has native-cache extension");
        native.num_waiting_uncached_tokens = 4_000;
        native.num_total_tokens = 24_000;
        native.total_prefill_uncached_tokens = 22_000;
        native.total_prefill_busy_us = 4_000_000;

        t.mark_expected_rank("http://w:30000", 0);
        t.set("http://w:30000", 0, old, first);
        t.set("http://w:30000", 0, new, second);

        let snapshot = t.capture_snapshot(second);
        let worker = snapshot
            .fresh_native_cache_load_for_url("http://w:30000")
            .expect("complete fresh rank must be usable");
        assert_eq!(worker.num_waiting_uncached_tokens, 4_000);
        assert_eq!(worker.num_total_tokens, 24_000);
        assert_eq!(worker.max_running_requests, 64);
        assert_eq!(worker.prefill_throughput_tokens_per_s, Some(6_000.0));
        assert_eq!(
            worker.estimated_prefill_queue_ms,
            Some(666.666_666_666_666_6)
        );
    }

    #[test]
    fn an_idle_rank_keeps_its_last_prefill_rate_until_its_counters_reset() {
        let t = EngineReportedLoadTable::new();
        let now = Instant::now();
        let worker = "http://w:30000";
        let sample = |waiting: u64, tokens: u64, busy_us: u64| {
            let mut load = load(1, 0);
            load.max_total_num_tokens = 32_000;
            load.native_cache = Some(NativeCacheRankLoad {
                num_waiting_uncached_tokens: waiting,
                num_total_tokens: 12_000,
                max_running_requests: 64,
                total_prefill_uncached_tokens: tokens,
                total_prefill_busy_us: busy_us,
            });
            load.telemetry = None;
            load
        };
        let estimate = |t: &EngineReportedLoadTable| {
            t.capture_snapshot(now)
                .fresh_native_cache_load_for_url(worker)
                .expect("complete fresh rank must be usable")
                .estimated_prefill_queue_ms
        };
        t.mark_expected_rank(worker, 0);

        t.set(worker, 0, sample(0, 10_000, 2_000_000), now);
        assert_eq!(estimate(&t), None);
        t.set(worker, 0, sample(0, 22_000, 4_000_000), now);
        assert_eq!(estimate(&t), Some(0.0));
        // No prefill between these two samples, work waiting in the second.
        t.set(worker, 0, sample(3_000, 22_000, 4_000_000), now);
        assert_eq!(estimate(&t), Some(500.0));
        t.set(worker, 0, sample(3_000, 100, 50_000), now);
        assert_eq!(estimate(&t), None);
    }
}
