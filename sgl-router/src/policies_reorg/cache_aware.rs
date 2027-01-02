// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! Prefer admitted prefix owners, optionally balancing affinity against load.

use std::cmp::Ordering;
use std::collections::HashMap;
use std::fmt;
use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use futures::future::BoxFuture;
use sgl_kv_indexer::{PrefixIndex, PrefixIndexError, PrefixOutcome};
use tokio::sync::OnceCell;
use tracing::Instrument;

use crate::config::{AffinityConfig, AffinityMode, BalancedBy};
use crate::discovery::WorkerId;
use crate::state::kv_events::{
    BlockSizeOracle, CacheNamespace, PeerRegistry, PrefixLookupResult, RadixTreePrefixProvider,
};
use crate::state::load_monitor::engine_ranking::CandidateLoads;
use crate::state::load_monitor::engine_reported_load::{
    EngineReportedLoadSnapshot, EngineReportedLoadTable,
};
use crate::workers::{DpRankGuard, LoadGuard, Worker};

use super::admission::{
    partition_admitted, AdmissionLimits, Decision, EngineAdmission, EngineMetrics,
};
use super::affinity;
use super::power_of_two::PowerOfTwoPolicy;
use super::{Pick, PickError, PickRequest, Policy, Rejection, Stage};

type Signal = Option<Arc<PrefixLookupResult>>;
type Lookup = Arc<OnceCell<Signal>>;

/// Local radix tree or remote indexer. Groups sharing an index namespace share
/// one `Arc<CacheSource>`.
pub enum CacheSource {
    Local(RadixTreePrefixProvider),
    Remote {
        index: Arc<dyn PrefixIndex>,
        block_size: Arc<BlockSizeOracle>,
    },
}

impl fmt::Debug for CacheSource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Local(_) => "CacheSource::Local",
            Self::Remote { .. } => "CacheSource::Remote",
        })
    }
}

impl CacheSource {
    pub(crate) async fn lookup(
        &self,
        tokens: Option<&[u32]>,
        namespace: &CacheNamespace,
    ) -> Result<Signal, PickError> {
        let Some(tokens) = tokens else {
            return Ok(None);
        };
        let (index, oracle) = match self {
            Self::Local(provider) => {
                let span = crate::server::spans::prefix_lookup_span("internal", None);
                let lookup = provider.match_request_tokens(tokens, namespace);
                if let Some(lookup) = &lookup {
                    crate::server::spans::set_prefix_lookup(
                        &span,
                        "internal",
                        lookup.query_blocks,
                        Ok(&lookup.outcome),
                    );
                }
                return Ok(lookup.map(Arc::new));
            }
            Self::Remote { index, block_size } => (index, block_size),
        };
        let Some(hashes) = oracle.block_hashes(tokens, namespace) else {
            return Ok(None);
        };
        let query_blocks = hashes.len();
        if query_blocks == 0 {
            return Ok(None);
        }
        let span = crate::server::spans::prefix_lookup_span("client", index.endpoint());
        let matched = index.match_prefix(hashes).instrument(span.clone()).await;
        crate::server::spans::set_prefix_lookup(&span, "client", query_blocks, matched.as_ref());
        match matched {
            Ok(outcome) => Ok(Some(Arc::new(PrefixLookupResult {
                outcome,
                query_blocks,
                pending_winners: Vec::new(),
                block_hashes: None,
                media_hashes: None,
                media_winners: Vec::new(),
            }))),
            Err(PrefixIndexError::Rejected(code)) => Err(PickError::InvalidSignal(format!(
                "KV Indexer rejected the query: {code}"
            ))),
            Err(error) => {
                tracing::warn!(%error, "KV Indexer unavailable; using cache policy fallback");
                Ok(None)
            }
        }
    }
}

/// RAII load guards claimed atomically during `cold_striped` so concurrent
/// cold picks on the same router immediately observe the chosen pod and DP
/// rank before `dispatch_once` begins, without double-counting or leaks.
pub struct ColdReservation {
    pub(crate) worker_id: WorkerId,
    pub(crate) load: LoadGuard,
    pub(crate) rank: Option<(u32, DpRankGuard)>,
}

impl ColdReservation {
    /// The DP rank whose guard is held, when the pick striped ranks.
    pub fn dp_rank(&self) -> Option<u32> {
        self.rank.as_ref().map(|(rank, _)| *rank)
    }
}

/// One per prepared request. Keyed by source identity so distinct index
/// namespaces never share an answer.
#[derive(Default)]
pub struct PrefixMemo {
    /// Only unpinned, single-prompt DP round robin can coordinate pod and rank.
    pub allow_cold_dp_striping: bool,
    /// Enabled by `reorg::select_workers` so `cold_striped` atomically reserves
    /// the worker/rank load guards at pick time and hands them to `dispatch_once`.
    pub reserve_cold_guards: bool,
    cold_reservation: Mutex<Option<ColdReservation>>,
    cells: Mutex<Vec<(Arc<CacheSource>, Lookup)>>,
}

impl fmt::Debug for PrefixMemo {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("PrefixMemo")
    }
}

impl PrefixMemo {
    /// The local tree's answer, once a policy has looked it up.
    pub fn local_signal(&self) -> Option<Arc<PrefixLookupResult>> {
        let cells = self.cells.lock().unwrap_or_else(|e| e.into_inner());
        cells
            .iter()
            .filter(|(source, _)| matches!(**source, CacheSource::Local(_)))
            .find_map(|(_, cell)| cell.get().cloned().flatten())
    }

    /// Take any RAII load reservation claimed by `cold_striped` for this request.
    pub fn take_cold_reservation(&self) -> Option<ColdReservation> {
        self.cold_reservation
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
    }

    fn set_cold_reservation(&self, reservation: ColdReservation) {
        *self
            .cold_reservation
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = Some(reservation);
    }

    fn cell(&self, source: &Arc<CacheSource>) -> Lookup {
        let mut cells = self.cells.lock().unwrap_or_else(|e| e.into_inner());
        match cells.iter().find(|(s, _)| Arc::ptr_eq(s, source)) {
            Some((_, cell)) => Arc::clone(cell),
            None => {
                let cell = Arc::default();
                cells.push((Arc::clone(source), Arc::clone(&cell)));
                cell
            }
        }
    }
}

#[derive(Clone, Copy)]
struct Candidate<'a> {
    engine: &'a Arc<Worker>,
    uncached_tokens: u64,
}

/// Less uncached work first, then fewer requests counting dispatches since the
/// snapshot, then lower prefill pressure, then worker id. Without the dispatch
/// count, holders tied on uncached work all go to the reported minimum until
/// the next report.
fn rank(loads: &CandidateLoads<'_>, left: &Candidate<'_>, right: &Candidate<'_>) -> Ordering {
    left.uncached_tokens
        .cmp(&right.uncached_tokens)
        .then_with(|| {
            loads
                .score_load(left.engine)
                .cmp(&loads.score_load(right.engine))
        })
        .then_with(|| loads.compare_prefill_engines(left.engine, right.engine))
        .then_with(|| left.engine.id.0.cmp(&right.engine.id.0))
}

/// Each prefix holder's uncached share of `input`, by URL, before hit thresholds.
fn uncached_by_url(signal: Option<&PrefixLookupResult>, input: u64) -> HashMap<&str, u64> {
    let Some(PrefixLookupResult {
        outcome: PrefixOutcome::Matched { matches, .. },
        query_blocks,
        ..
    }) = signal.filter(|signal| signal.query_blocks > 0)
    else {
        return HashMap::new();
    };
    let query_blocks = *query_blocks as u64;
    let mut depths = HashMap::<&str, u64>::new();
    for entry in matches {
        let depth = depths.entry(entry.address.as_str()).or_default();
        *depth = (*depth).max(u64::from(entry.matched_prefix_blocks));
    }
    depths
        .into_iter()
        .map(|(url, blocks)| {
            (
                url,
                input - input.saturating_mul(blocks.min(query_blocks)) / query_blocks,
            )
        })
        .collect()
}

#[derive(Debug)]
pub struct CacheAwarePolicy {
    source: Arc<CacheSource>,
    engine_load: Arc<EngineReportedLoadTable>,
    config: AffinityConfig,
    turn: AtomicUsize,
    /// Cold-prefill striping cursor; locking serializes the synchronous load
    /// read, slot selection, and pick-time guard reservation on this router.
    cold_turn: parking_lot::Mutex<usize>,
    /// Optional peer registry used to derive replica coordinates when
    /// `--replica-index`/`--replica-count` are not explicitly configured.
    pub peers: Option<Arc<PeerRegistry>>,
    pub admission: Arc<dyn EngineAdmission>,
    /// Picks among the engines this policy's admission accepts.
    pub fallback: Arc<dyn Policy>,
}

impl CacheAwarePolicy {
    pub fn new(
        source: Arc<CacheSource>,
        engine_load: Arc<EngineReportedLoadTable>,
        config: AffinityConfig,
    ) -> Result<Self, PickError> {
        let unit = |ratio: f64| ratio.is_finite() && (0.0..=1.0).contains(&ratio);
        let valid = (1..=config.cache_candidate_max_workers)
            .contains(&config.cache_candidate_min_workers)
            && unit(config.cache_candidate_ratio)
            && config.cache_affinity_min_match_ratio.is_none_or(unit)
            && config.load_factor.is_finite()
            && config.load_factor >= 1.0
            && config.min_load_choices > 0
            && config.worker_queue_limit.is_none()
            && config.saturation_queue_floor.is_none()
            && config.replica_index.is_some() == config.replica_count.is_some()
            && config
                .replica_index
                .zip(config.replica_count)
                .is_none_or(|(index, count)| index < count);
        if !valid {
            return Err(PickError::InvalidConfiguration(
                "invalid cache candidate bounds or affinity settings".into(),
            ));
        }
        Ok(Self {
            source,
            fallback: Arc::new(
                PowerOfTwoPolicy::new(Arc::clone(&engine_load))
                    .with_choices(config.min_load_choices),
            ),
            engine_load,
            config,
            turn: AtomicUsize::new(rand::random()),
            cold_turn: parking_lot::Mutex::new(0),
            peers: None,
            admission: Arc::new(AdmissionLimits::default()),
        })
    }

    /// Resolve this replica's `(index, count)` coordinates: explicit
    /// `--replica-index`/`--replica-count` always win; otherwise fall back to
    /// peer-discovered coordinates (`--kv-peer-selector`).
    /// Unpositioned replicas return `None` and keep the sampled fallback.
    fn replica_coordinates(&self) -> Option<(usize, usize)> {
        if let Some((index, count)) = self.config.replica_index.zip(self.config.replica_count) {
            return (index < count).then_some((index, count));
        }
        self.peers
            .as_deref()
            .and_then(PeerRegistry::position)
            .filter(|p| p.ordinal < p.count)
            .map(|p| (p.ordinal, p.count))
    }

    /// The striped cold-prefill pick: the `(pod, rank)` slot with the least
    /// Router-local in-flight load, scanning a fixed URL-sorted full pool from
    /// this replica's offset plus a per-pick cursor. Cold placement
    /// deliberately reads no engine snapshot: Router-local counts are
    /// synchronously fresh, and a shared snapshot would hand every replica the
    /// same minimum to herd on, while replica-indexed offsets make independent
    /// replicas stripe a cold burst deterministically instead of colliding.
    ///
    /// When `allow_dp_striping` is true and every engine in `pool` has uniform
    /// `dp_ranks() > 1`, stripes across the unified `P x D` `(pod, rank)`
    /// bijection; otherwise `d = 1` reduces bit-for-bit to Pod-level striping.
    fn cold_striped(
        &self,
        pool: &[Arc<Worker>],
        allow_dp_striping: bool,
        memo: Option<&PrefixMemo>,
    ) -> Option<(Arc<Worker>, Option<usize>)> {
        let (index, count) = self.replica_coordinates()?;
        let mut order: Vec<&Arc<Worker>> = pool.iter().collect();
        order.sort_by(|left, right| left.url.cmp(&right.url));
        let p = order.len();
        let first_ranks = order[0].dp_ranks();
        let emit_dp_rank = allow_dp_striping
            && first_ranks > 1
            && order.iter().all(|e| e.dp_ranks() == first_ranks);
        let d = if emit_dp_rank {
            first_ranks as usize
        } else {
            1
        };
        let n = p * d;
        // When D is a multiple of replica_count (e.g. R=2 or R=4 rolling-update
        // surge on D=4), shift each replica's starting pod so replicas do not
        // collide on Pod 0 while preserving an exact P x D bijection.
        let pod_shift = if d > 1 && d.is_multiple_of(count) {
            index * p / count
        } else {
            0
        };
        let slot_coords = |slot: usize| -> (usize, usize) {
            let pod_idx = ((slot % p) + pod_shift) % p;
            let rank = slot / p;
            (pod_idx, rank)
        };
        // Serialize read -> min -> reserve so concurrent picks on this router
        // immediately observe each other's in-flight pod & DP-rank counts.
        let mut turn = self.cold_turn.lock();
        let pod_loads: Vec<usize> = order.iter().map(|e| e.router_inflight_load()).collect();
        let rank_loads: Vec<usize> = if emit_dp_rank {
            let mut loads = Vec::with_capacity(n);
            for e in &order {
                for r in 0..first_ranks {
                    loads.push(e.dp_rank_inflight(r));
                }
            }
            loads
        } else {
            Vec::new()
        };
        let slot_load = |slot: usize| -> (usize, usize) {
            let (pod_idx, rank) = slot_coords(slot);
            let rank_load = if emit_dp_rank {
                rank_loads[pod_idx * d + rank]
            } else {
                0
            };
            (pod_loads[pod_idx], rank_load)
        };
        let min = (0..n).map(&slot_load).min()?;
        let current_turn = *turn;
        *turn = current_turn.wrapping_add(1);
        // Widen the stripe product: a replica index near usize::MAX passes
        // index < count yet overflows in usize (debug panic, release wrap).
        let offset = ((index as u128 * n as u128) / count.max(1) as u128) as usize;
        let start = offset.wrapping_add(current_turn) % n;
        let slot = (0..n)
            .map(|k| (start + k) % n)
            .find(|&slot| slot_load(slot) == min)?;
        let (pod_idx, rank) = slot_coords(slot);
        let engine = Arc::clone(order[pod_idx]);
        let rank_opt = emit_dp_rank.then_some(rank);
        if let Some(memo) = memo.filter(|m| m.reserve_cold_guards) {
            memo.set_cold_reservation(ColdReservation {
                worker_id: engine.id.clone(),
                load: engine.load_guard(),
                rank: rank_opt.map(|r| (r as u32, engine.dp_rank_guard(r as u32))),
            });
        }
        Some((engine, rank_opt))
    }

    fn pick_balanced_prefill(
        &self,
        mut pool: Vec<Arc<Worker>>,
        owner: Pick,
        load: &EngineReportedLoadSnapshot,
        uncached: impl Fn(&Worker) -> u64,
        confirmed: impl Fn(&Worker) -> u64,
    ) -> Result<Pick, PickError> {
        // EngineGroup supplies stable worker-id order.
        let turn = |len: usize| self.turn.fetch_add(1, AtomicOrdering::Relaxed) % len;
        // Unknown metrics never qualify, even when pressure ranking
        // would otherwise treat an empty queue as zero.
        pool.retain(|e| {
            affinity::prefer_alternative(&self.config, &owner.engine, e, load, &uncached)
        });
        let loads = CandidateLoads::new(Some(load), &pool);
        let by = self.config.balanced_by;
        let cost = |e: &Worker| affinity::count_load(by, e, load, &uncached);
        let compare = |a: &Arc<Worker>, b: &Arc<Worker>| {
            cost(a)
                .cmp(&cost(b))
                .then_with(|| loads.compare_prefill_engines(a, b))
                .then_with(|| confirmed(b).cmp(&confirmed(a)))
        };
        pool.sort_by(compare);
        for ties in pool.chunk_by(|a, b| compare(a, b).is_eq()) {
            let start = if ties.len() > 1 { turn(ties.len()) } else { 0 };
            for engine in ties[start..].iter().chain(&ties[..start]) {
                if by == BalancedBy::QueueMs
                    && !loads
                        .get(&engine.id)
                        .is_some_and(|l| engine.try_prefill_spill(l.captured_at))
                {
                    continue;
                }
                return Ok(Pick {
                    engine: Arc::clone(engine),
                    reason: "affinity_load",
                });
            }
        }
        Ok(owner)
    }

    /// Prefix holders in `engines` (matched by exact URL) that pass the hit
    /// thresholds, ranked and bounded to the configured candidate count.
    fn candidates<'e>(
        &self,
        engines: &'e [Arc<Worker>],
        request: &PickRequest<'_>,
        uncached: &HashMap<&str, u64>,
        media_winners: &[String],
        load: &EngineReportedLoadSnapshot,
    ) -> Vec<Candidate<'e>> {
        let config = &self.config;
        let input = request.input_tokens;
        let mut candidates: Vec<_> = engines
            .iter()
            .filter_map(|engine| {
                let uncached_tokens = *uncached.get(engine.url.as_str())?;
                let matched = input.saturating_sub(uncached_tokens);
                config
                    .is_cache_hit(input, matched, media_winners.contains(&engine.url))
                    .then_some(Candidate {
                        engine,
                        uncached_tokens,
                    })
            })
            .collect();
        let proportional = (config.cache_candidate_ratio * engines.len() as f64).ceil() as usize;
        let limit = engines
            .len()
            .min(config.cache_candidate_max_workers)
            .min(config.cache_candidate_min_workers.max(proportional));
        let loads = CandidateLoads::new(Some(load), candidates.iter().map(|c| c.engine));
        candidates.sort_by(|left, right| rank(&loads, left, right));
        candidates.truncate(limit);
        candidates
    }

    /// `None` when admitted.
    fn check(
        &self,
        engine: &Worker,
        load: &EngineReportedLoadSnapshot,
    ) -> Result<Option<Rejection>, PickError> {
        let metrics = EngineMetrics::observe(engine, load);
        Ok(match self.admission.check(engine, &metrics)? {
            Decision::Allow => None,
            Decision::Reject(reason) => Some(Rejection {
                engine: engine.id.clone(),
                reason,
            }),
        })
    }

    fn admit<'e>(
        &self,
        candidates: &[Candidate<'e>],
        load: &EngineReportedLoadSnapshot,
        rejections: &mut Vec<Rejection>,
    ) -> Result<Vec<Candidate<'e>>, PickError> {
        let mut admitted = Vec::new();
        for &candidate in candidates {
            match self.check(candidate.engine, load)? {
                None => admitted.push(candidate),
                Some(rejection) => rejections.push(rejection),
            }
        }
        Ok(admitted)
    }
}

impl Policy for CacheAwarePolicy {
    fn supports(&self, stage: Stage) -> bool {
        stage != Stage::Decode
    }

    fn needs_request_tokens(&self) -> bool {
        true
    }

    fn pick<'a>(
        &'a self,
        engines: &'a [Arc<Worker>],
        request: &'a PickRequest<'a>,
    ) -> BoxFuture<'a, Result<Pick, PickError>> {
        Box::pin(async move {
            if engines.is_empty() {
                return Err(PickError::NoCandidates);
            }
            if request.stage == Stage::Decode {
                return Err(PickError::InvalidConfiguration(
                    "cache-aware selection requires a plain or prefill group".into(),
                ));
            }
            let lookup = || {
                self.source
                    .lookup(request.token_ids, request.cache_namespace)
            };
            let signal = match request.prefix {
                Some(memo) => memo
                    .cell(&self.source)
                    .get_or_try_init(lookup)
                    .await?
                    .clone(),
                None => lookup().await?,
            };
            // Capture load after remote I/O; selection and admission share it.
            let load = self.engine_load.capture_snapshot(Instant::now());
            let uncached = uncached_by_url(signal.as_deref(), request.input_tokens);
            let media_winners = signal
                .as_ref()
                .map_or(&[][..], |s| s.media_winners.as_slice());
            let candidates = self.candidates(engines, request, &uncached, media_winners, &load);
            let mut rejections = Vec::new();
            let admitted = self.admit(&candidates, &load, &mut rejections)?;
            // The winner decides: any engine holding a usable prefix is a hit,
            // including an owner the candidate cap left out.
            let owns_prefix = |url: &str| {
                uncached.get(url).is_some_and(|&tokens| {
                    let matched = request.input_tokens.saturating_sub(tokens);
                    self.config.is_cache_hit(
                        request.input_tokens,
                        matched,
                        media_winners.iter().any(|w| w == url),
                    )
                })
            };
            let affinity = admitted.first().map(|c| Pick {
                engine: Arc::clone(c.engine),
                reason: "cache_candidate",
            });
            if self.config.mode != AffinityMode::Balanced {
                if let Some(pick) = affinity {
                    return Ok(pick);
                }
            }
            let pool: Vec<_> = engines
                .iter()
                .filter(|e| {
                    !rejections.iter().any(|r| r.engine == e.id)
                        && affinity.as_ref().is_none_or(|p| p.engine.id != e.id)
                })
                .cloned()
                .collect();
            // The fallback samples only engines that pass admission.
            let (pool, pool_rejections) =
                partition_admitted(self.admission.as_ref(), &pool, &load)?;
            rejections.extend(pool_rejections);
            if pool.is_empty() && affinity.is_none() && !rejections.is_empty() {
                return Err(PickError::NoAdmissibleEngine(rejections));
            }
            // The prefix hit covers the longest prompt; the rest of the batch is uncached.
            let uncached_tokens = |engine: &Worker| {
                let cached = (uncached.get(engine.url.as_str()))
                    .map_or(0, |&tokens| request.input_tokens - tokens);
                request.total_input_tokens.saturating_sub(cached)
            };
            // A true cold miss (no prefix owner anywhere) with known replica
            // coordinates stripes deterministically on Router-local load alone.
            // Rejected warm owners and silent remote indexes keep the
            // load-aware fallback so admission pressure or an index outage
            // still sees fresh engine load.
            if matches!(request.stage, Stage::Prefill | Stage::Plain)
                && affinity.is_none()
                && candidates.is_empty()
                && pool.len() > 1
                && (matches!(*self.source, CacheSource::Local(_)) || signal.is_some())
            {
                let allow_dp_striping = request.stage == Stage::Prefill
                    && matches!(*self.source, CacheSource::Local(_))
                    && request.prefix.is_some_and(|m| m.allow_cold_dp_striping)
                    && request.session_key.is_none()
                    && request.routing_key.is_none()
                    && signal
                        .as_ref()
                        .is_some_and(|s| s.query_blocks > 0 && s.media_winners.is_empty())
                    && !pool.iter().any(|e| owns_prefix(&e.url));
                if let Some((engine, _rank)) =
                    self.cold_striped(&pool, allow_dp_striping, request.prefix)
                {
                    // The chosen DP rank travels in the memo's ColdReservation.
                    return Ok(Pick {
                        engine,
                        reason: "cold_indexed_striping",
                    });
                }
            }
            if request.stage == Stage::Prefill && self.config.balanced_by == BalancedBy::QueueMs {
                if let Some(owner) = affinity {
                    let confirmed = |e: &Worker| {
                        if media_winners.iter().any(|w| w == &e.url)
                            || signal
                                .as_ref()
                                .is_some_and(|s| s.pending_winners.contains(&e.id.0))
                        {
                            return 0;
                        }
                        request
                            .total_input_tokens
                            .saturating_sub(uncached_tokens(e))
                    };
                    return self.pick_balanced_prefill(
                        pool,
                        owner,
                        &load,
                        uncached_tokens,
                        confirmed,
                    );
                }
            }
            let fallback = async {
                let mut pick = self.pick_fallback(&pool, request).await?;
                if !pool.iter().any(|e| Arc::ptr_eq(e, &pick.engine)) {
                    return Err(PickError::OutsideCandidates(pick.engine.id.clone()));
                }
                pick.reason = if affinity.is_some() {
                    "affinity_load"
                } else {
                    "no_cache_candidate"
                };
                Ok(pick)
            }
            .await;
            affinity::choose(&self.config, affinity, fallback, &load, uncached_tokens)
        })
    }

    fn fallback(&self) -> Option<&dyn Policy> {
        Some(self.fallback.as_ref())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::discovery::{ModelId, WorkerMode, WorkerSpec};
    use crate::state::kv_events::{compute_block_hashes, HashTree, KvWorkerId};
    use crate::state::load_monitor::engine_reported_load::{LoadStat, NativeCacheRankLoad};

    const TOKENS: [u32; 8] = [1, 2, 3, 4, 5, 6, 7, 8];

    fn engine(id: &str) -> Arc<Worker> {
        Arc::new(Worker::new(WorkerSpec {
            id: WorkerId(id.into()),
            url: format!("http://{id}"),
            mode: WorkerMode::Plain,
            model_ids: vec![ModelId("m".into())],
            ..Default::default()
        }))
    }

    fn stat(pending: u64) -> LoadStat {
        LoadStat {
            num_running_reqs: 1,
            num_waiting_reqs: 0,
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

    #[tokio::test]
    async fn tied_prefix_holders_count_dispatches_since_the_snapshot() {
        let engines = [engine("a"), engine("b")];
        let tree = Arc::new(HashTree::new());
        let hashes = compute_block_hashes(&TOKENS, 1);
        for e in &engines {
            tree.insert(&KvWorkerId::new(e.url.clone(), 0), None, &hashes);
        }
        let oracle = BlockSizeOracle::new();
        oracle.try_set(1).unwrap();
        let source = Arc::new(CacheSource::Local(RadixTreePrefixProvider::new(
            tree, oracle,
        )));
        // One report, near-equal: b has one more pending token.
        let table = EngineReportedLoadTable::new();
        let at = Instant::now();
        table.set(&engines[0].url, 0, stat(0), at);
        table.set(&engines[1].url, 0, stat(1), at);
        let policy = CacheAwarePolicy::new(
            source,
            table,
            AffinityConfig {
                mode: AffinityMode::Prefer,
                cache_affinity_min_matched_tokens: Some(1),
                cache_switch_margin_tokens: 0,
                ..Default::default()
            },
        )
        .unwrap();
        let model = ModelId("m".into());
        let request = PickRequest {
            token_ids: Some(&TOKENS),
            ..PickRequest::new(&model, Stage::Plain, 8)
        };
        let mut held = Vec::new();
        let mut picks = Vec::new();
        for _ in 0..4 {
            let pick = policy.pick(&engines, &request).await.unwrap();
            held.push(pick.engine.timestamped_load_guard());
            picks.push(pick.engine.id.0.clone());
        }
        assert_eq!(picks, ["a", "b", "a", "b"]);
    }
}
