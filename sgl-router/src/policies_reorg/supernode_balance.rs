// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! Same-domain NVLink/supernode cost adjustment for [`super::cache_aware::CacheAwarePolicy`].
//!
//! Engines advertise their active peer-sharing group via `/server_info`'s
//! `supernode_domain`. When a prefix holder in the same domain is congested (or
//! rejected by admission), this module evaluates same-domain peers that have
//! open execution slots and HBM headroom using their NVLink restore cost
//! (`transfer_cost_ratio`) under the policy's native `load_gap` and
//! `load_factor` hysteresis. Workers without a `supernode_domain`, cold misses,
//! saturated-to-saturated pairs, and cross-domain fallbacks pass straight
//! through to the base `CacheAwarePolicy`.

use std::cmp::Ordering;
use std::collections::HashMap;
use std::sync::Arc;

use crate::config::AffinityConfig;
use crate::discovery::WorkerId;
use crate::state::load_monitor::engine_reported_load::{
    EngineReportedLoadSnapshot, EngineReportedSchedulingLoad,
};
use crate::workers::Worker;

use super::{Pick, PickError, PickRequest};

pub(super) const SUPERNODE_PREFETCH_PICK: &str = "supernode_balance";

/// Per-request supernode dispatch metadata passed from `CacheAwarePolicy` to
/// `forward::dispatch`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SupernodePrefillPlan {
    pub(crate) peer_hint: Option<String>,
    pub(crate) prefill_work: u64,
}

pub(super) struct SupernodeDecision {
    pub(super) pick: Pick,
    pub(super) plan: SupernodePrefillPlan,
}

#[derive(Clone, Copy)]
struct PeerPlan<'e> {
    score: u64,
    ahead: u64,
    total_tokens: u64,
    engine: &'e Arc<Worker>,
    work: u64,
    source_url: &'e str,
}

impl PeerPlan<'_> {
    fn cmp_rank(&self, other: &Self) -> Ordering {
        (
            self.score,
            self.ahead,
            self.total_tokens,
            &self.engine.id.0,
        )
            .cmp(&(
                other.score,
                other.ahead,
                other.total_tokens,
                &other.engine.id.0,
            ))
    }
}

#[derive(Clone, Copy)]
struct EngineObservation {
    pending_prefill: u64,
    ahead: u64,
    waiting_reqs: u64,
    max_running_requests: u64,
    total_tokens: u64,
    evictable_headroom: u64,
}

impl EngineObservation {
    fn observe(engine: &Worker, load: &EngineReportedLoadSnapshot) -> Option<Self> {
        let stats: &EngineReportedSchedulingLoad = load.fresh_native_cache_load_for_url(&engine.url)?;
        let pending_tokens = engine.prefill_work_since(stats.captured_at);
        let unreported_reqs = engine.slots_acquired_since(stats.captured_at) as u64;
        let ahead = stats
            .num_running_reqs
            .saturating_add(stats.num_waiting_reqs)
            .saturating_add(unreported_reqs);
        let evictable_headroom = if stats.max_total_num_tokens > 0 {
            stats
                .max_total_num_tokens
                .saturating_sub(stats.num_used_tokens)
        } else {
            u64::MAX
        };
        Some(Self {
            pending_prefill: stats
                .num_waiting_uncached_tokens
                .saturating_add(pending_tokens),
            ahead,
            waiting_reqs: stats.num_waiting_reqs,
            max_running_requests: stats.max_running_requests,
            total_tokens: stats.num_total_tokens,
            evictable_headroom,
        })
    }

    fn slot_full(&self) -> bool {
        self.max_running_requests > 0 && self.ahead >= self.max_running_requests
    }

    fn has_open_slot(&self) -> bool {
        self.waiting_reqs == 0 && !self.slot_full()
    }
}

/// Evaluates same-domain NVLink restore vs local recompute in equivalent
/// prefill tokens, reusing the router's native `load_gap` and `load_factor`.
#[derive(Debug)]
pub(super) struct SupernodeBalance {
    transfer_cost_ratio: f64,
}

impl SupernodeBalance {
    /// Combined NVLink transfer + L1 duplication cost as a fraction of remote
    /// tokens restored from a same-domain peer.
    const DEFAULT_TRANSFER_COST_RATIO: f64 = 0.20;
    /// Ignore tiny remote deltas whose RPC/setup overhead outweighs recompute.
    const MIN_REMOTE_TOKENS: u64 = 4_096;
    /// Number of leading tokens hashed to assign a deterministic cold-miss home GPU.
    const PREFIX_HOME_TOKENS: usize = 256;
    /// Maximum extra in-flight/queued requests tolerated before a cold-miss escapes home.
    const HOME_AHEAD_SLACK: u64 = 4;

    fn prefix_home_key(request: &PickRequest<'_>) -> Option<u64> {
        let tokens = request.token_ids.filter(|t| !t.is_empty())?;
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mix = |h: &mut u64, bytes: &[u8]| {
            for &b in bytes {
                *h ^= u64::from(b);
                *h = h.wrapping_mul(0x0000_0100_0000_01b3);
            }
            *h ^= 0xff;
            *h = h.wrapping_mul(0x0000_0100_0000_01b3);
        };
        mix(
            &mut h,
            request
                .cache_namespace
                .cache_salt
                .as_deref()
                .unwrap_or("")
                .as_bytes(),
        );
        mix(
            &mut h,
            request
                .cache_namespace
                .lora_name
                .as_deref()
                .unwrap_or("")
                .as_bytes(),
        );
        for &tok in tokens.iter().take(Self::PREFIX_HOME_TOKENS) {
            mix(&mut h, &tok.to_le_bytes());
        }
        Some(h)
    }

    fn rendezvous_weight(prefix_key: u64, url: &str) -> u64 {
        let mut h = prefix_key;
        for &b in url.as_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        // SplitMix64 finalizer for uniform worker distribution.
        h ^= h >> 30;
        h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9);
        h ^= h >> 27;
        h = h.wrapping_mul(0x94d0_49bb_1331_11eb);
        h ^ (h >> 31)
    }

    pub(super) fn from_env() -> Result<Self, PickError> {
        let invalid =
            || PickError::InvalidConfiguration("invalid SGL_ROUTER_SUPERNODE_COST_RATIO".into());
        let ratio: f64 = match std::env::var("SGL_ROUTER_SUPERNODE_COST_RATIO") {
            Ok(raw) => raw.parse().map_err(|_| invalid())?,
            Err(std::env::VarError::NotPresent) => Self::DEFAULT_TRANSFER_COST_RATIO,
            Err(_) => return Err(invalid()),
        };
        if !(0.0..1.0).contains(&ratio) {
            return Err(invalid());
        }
        Ok(Self {
            transfer_cost_ratio: ratio,
        })
    }

    fn cached_tokens(uncached: &HashMap<&str, u64>, engine: &Worker, input: u64) -> u64 {
        input.saturating_sub(uncached.get(engine.url.as_str()).copied().unwrap_or(input))
    }

    /// Deepest prefix holder per `supernode_domain` among `engines`.
    fn best_source_by_domain<'e>(
        engines: &'e [Arc<Worker>],
        uncached: &HashMap<&str, u64>,
        input: u64,
    ) -> HashMap<&'e str, (u64, &'e Arc<Worker>)> {
        let mut by_domain: HashMap<&'e str, (u64, &'e Arc<Worker>)> = HashMap::new();
        for engine in engines {
            let Some(domain) = engine.supernode_domain() else {
                continue;
            };
            let held = Self::cached_tokens(uncached, engine, input);
            if held < Self::MIN_REMOTE_TOKENS {
                continue;
            }
            by_domain
                .entry(domain)
                .and_modify(|best| {
                    if held > best.0 || (held == best.0 && engine.id.0 < best.1.id.0) {
                        *best = (held, engine);
                    }
                })
                .or_insert((held, engine));
        }
        by_domain
    }

    /// Deepest same-domain peer holding at least `MIN_REMOTE_TOKENS` beyond
    /// `target`'s own cached prefix. Never returns a cross-domain worker.
    fn peer_hint_for(
        all_engines: &[Arc<Worker>],
        target: &Worker,
        uncached: &HashMap<&str, u64>,
        input: u64,
    ) -> Option<String> {
        let target_domain = target.supernode_domain()?;
        let local = Self::cached_tokens(uncached, target, input);
        all_engines
            .iter()
            .filter_map(|engine| {
                if engine.url == target.url || engine.supernode_domain() != Some(target_domain) {
                    return None;
                }
                let held = Self::cached_tokens(uncached, engine, input);
                (held.saturating_sub(local) >= Self::MIN_REMOTE_TOKENS).then_some((held, engine))
            })
            .max_by(|(left_held, left), (right_held, right)| {
                left_held
                    .cmp(right_held)
                    .then_with(|| right.id.0.cmp(&left.id.0))
            })
            .map(|(_, engine)| engine.url.clone())
    }

    /// Deterministic prefix-home placement for cold/evicted misses
    /// (`affinity.is_none()`) among supernode workers, consolidating related
    /// turns on one home GPU unless it is slot-full or noticeably busier than
    /// the lightest peer.
    fn pick_cold_home(
        all_engines: &[Arc<Worker>],
        candidates: &[Arc<Worker>],
        uncached: &HashMap<&str, u64>,
        request: &PickRequest<'_>,
        load: &EngineReportedLoadSnapshot,
    ) -> Option<SupernodeDecision> {
        if !candidates.iter().any(|w| w.supernode_domain().is_some()) {
            return None;
        }
        let prefix_key = Self::prefix_home_key(request)?;
        let input = request.input_tokens;
        let mut observed = Vec::with_capacity(candidates.len());
        for engine in candidates {
            let obs = EngineObservation::observe(engine, load)?;
            let work = request
                .total_input_tokens
                .saturating_sub(Self::cached_tokens(uncached, engine, input));
            observed.push((engine, obs, work));
        }
        let &(best_engine, best_obs, best_work) = observed.iter().min_by(|(le, lo, lw), (re, ro, rw)| {
            (
                !lo.has_open_slot(),
                lo.pending_prefill.saturating_add(*lw),
                lo.ahead,
                lo.total_tokens,
                &le.id.0,
            )
                .cmp(&(
                    !ro.has_open_slot(),
                    ro.pending_prefill.saturating_add(*rw),
                    ro.ahead,
                    ro.total_tokens,
                    &re.id.0,
                ))
        })?;
        let &(home_engine, home_obs, home_work) = observed.iter().max_by(|(le, _, _), (re, _, _)| {
            Self::rendezvous_weight(prefix_key, &le.url)
                .cmp(&Self::rendezvous_weight(prefix_key, &re.url))
                .then_with(|| re.id.0.cmp(&le.id.0))
        })?;
        let stay_home = (home_obs.has_open_slot() || !best_obs.has_open_slot())
            && home_obs.ahead <= best_obs.ahead.saturating_add(Self::HOME_AHEAD_SLACK);
        let (chosen, prefill_work, escaped_home) = if stay_home {
            (home_engine, home_work, None)
        } else {
            (best_engine, best_work, Some(home_engine))
        };
        let peer_hint = Self::peer_hint_for(all_engines, chosen, uncached, input).or_else(|| {
            let home = escaped_home?;
            let same_domain = chosen.supernode_domain().is_some()
                && chosen.supernode_domain() == home.supernode_domain();
            (same_domain && home.id != chosen.id).then(|| home.url.clone())
        });
        Some(SupernodeDecision {
            pick: Pick {
                engine: Arc::clone(chosen),
                reason: "no_cache_candidate",
            },
            plan: SupernodePrefillPlan {
                peer_hint,
                prefill_work,
            },
        })
    }

    pub(super) fn pick(
        &self,
        config: &AffinityConfig,
        all_engines: &[Arc<Worker>],
        affinity: Option<&Pick>,
        candidates: &[Arc<Worker>],
        uncached: &HashMap<&str, u64>,
        request: &PickRequest<'_>,
        load: &EngineReportedLoadSnapshot,
    ) -> Option<SupernodeDecision> {
        let input = request.input_tokens;
        let sources_by_domain = Self::best_source_by_domain(all_engines, uncached, input);
        if sources_by_domain.is_empty() {
            return if affinity.is_none() {
                Self::pick_cold_home(all_engines, candidates, uncached, request, load)
            } else {
                None
            };
        }

        let owner_state = match affinity {
            Some(pick) => {
                let obs = EngineObservation::observe(&pick.engine, load)?;
                let work = request
                    .total_input_tokens
                    .saturating_sub(Self::cached_tokens(uncached, &pick.engine, input));
                Some((obs, obs.pending_prefill.saturating_add(work)))
            }
            None => None,
        };

        let mut peer_plans = Vec::new();
        let mut best_non_peer_score: Option<u64> = None;
        for engine in candidates {
            let obs = EngineObservation::observe(engine, load)?;
            let local = Self::cached_tokens(uncached, engine, input);
            let local_work = request.total_input_tokens.saturating_sub(local);
            let same_domain_source = engine
                .supernode_domain()
                .and_then(|domain| sources_by_domain.get(domain))
                .copied()
                .filter(|&(shared, source)| {
                    source.url != engine.url
                        && shared.saturating_sub(local) >= Self::MIN_REMOTE_TOKENS
                });

            // Never spill onto a peer that is already queuing/slot-full or lacks
            // HBM headroom: saturated-to-saturated copying only duplicates L1 KV
            // without avoiding slot wait.
            let peer_ready =
                (affinity.is_none() || obs.has_open_slot()) && obs.evictable_headroom >= local_work;
            if let Some((shared, source)) = same_domain_source {
                if peer_ready {
                    let peer_pull = shared.saturating_sub(local);
                    let restore = (peer_pull as f64 * self.transfer_cost_ratio).ceil() as u64;
                    let work = local_work.saturating_sub(peer_pull).saturating_add(restore);
                    peer_plans.push(PeerPlan {
                        score: obs.pending_prefill.saturating_add(work),
                        ahead: obs.ahead,
                        total_tokens: obs.total_tokens,
                        engine,
                        work,
                        source_url: source.url.as_str(),
                    });
                }
            } else if obs.has_open_slot() {
                let score = obs.pending_prefill.saturating_add(local_work);
                best_non_peer_score = Some(best_non_peer_score.map_or(score, |cur| cur.min(score)));
            }
        }

        let Some(best_peer) = peer_plans.into_iter().min_by(|a, b| a.cmp_rank(b)) else {
            return if affinity.is_none() {
                Self::pick_cold_home(all_engines, candidates, uncached, request, load)
            } else {
                None
            };
        };
        // If an open cross-domain/non-peer candidate already beats the best
        // same-domain peer even without NVLink pull, defer to ordinary
        // affinity/fallback so the request can spill across domains cleanly.
        if best_non_peer_score.is_some_and(|non_peer| non_peer < best_peer.score) {
            return None;
        }

        if let Some((owner_obs, owner_score)) = owner_state {
            // Spill when the owner is actively queuing behind full running slots
            // (so this request cannot be admitted immediately on owner, whereas
            // `best_peer` has an open slot), OR when owner's prefill queue beats
            // `best_peer` under the router's native `load_gap` + `load_factor`.
            let owner_queuing_full = owner_obs.slot_full() && owner_obs.waiting_reqs > 0;
            let prefill_beats_owner = owner_score.saturating_sub(best_peer.score)
                > config.load_gap()
                && owner_score as f64 > best_peer.score as f64 * config.load_factor;
            if !owner_queuing_full && !prefill_beats_owner {
                return None;
            }
        }

        Some(SupernodeDecision {
            pick: Pick {
                engine: Arc::clone(best_peer.engine),
                reason: SUPERNODE_PREFETCH_PICK,
            },
            plan: SupernodePrefillPlan {
                peer_hint: Some(best_peer.source_url.to_owned()),
                prefill_work: best_peer.work,
            },
        })
    }

    /// Build a `(worker_id, plan)` after falling back to ordinary
    /// `affinity::choose`. Returns `None` for non-supernode workers so their
    /// load guard and headers remain completely unchanged.
    pub(super) fn fallback_plan(
        &self,
        all_engines: &[Arc<Worker>],
        picked: &Worker,
        uncached: &HashMap<&str, u64>,
        input_tokens: u64,
        prefill_work: u64,
    ) -> Option<(WorkerId, SupernodePrefillPlan)> {
        picked.supernode_domain()?;
        let peer_hint = Self::peer_hint_for(all_engines, picked, uncached, input_tokens);
        Some((
            picked.id.clone(),
            SupernodePrefillPlan {
                peer_hint,
                prefill_work,
            },
        ))
    }
}

#[cfg(test)]
mod tests {
    use std::time::Instant;

    use super::*;
    use crate::config::{AffinityMode, BalancedBy};
    use crate::discovery::{ModelId, WorkerSpec};
    use crate::policies_reorg::Stage;
    use crate::workers::{EngineProfile, WireProtocol};

    fn worker(id: &str, domain: Option<&str>) -> Arc<Worker> {
        let spec = WorkerSpec {
            id: WorkerId(id.into()),
            url: format!("http://{id}:30000"),
            mode: Stage::Plain,
            model_ids: vec![ModelId("m".into())],
            ..Default::default()
        };
        let profile = EngineProfile {
            supernode_domain: domain.map(str::to_owned),
            ..WireProtocol::default().into()
        };
        Arc::new(Worker::with_cb_config(spec, None, profile))
    }

    fn load_entry(
        running: u64,
        waiting: u64,
        waiting_uncached: u64,
        used: u64,
        total: u64,
        max_tokens: u64,
        max_running: u64,
    ) -> EngineReportedSchedulingLoad {
        EngineReportedSchedulingLoad {
            num_running_reqs: running,
            num_waiting_reqs: waiting,
            num_waiting_uncached_tokens: waiting_uncached,
            num_used_tokens: used,
            num_total_tokens: total,
            max_total_num_tokens: max_tokens,
            max_running_requests: max_running,
            prefill_throughput_tokens_per_s: None,
            estimated_prefill_queue_ms: None,
            captured_at: Instant::now(),
        }
    }

    fn cfg() -> AffinityConfig {
        AffinityConfig {
            mode: AffinityMode::Balanced,
            balanced_by: BalancedBy::PrefillTokens,
            load_gap: Some(2_048),
            load_factor: 1.5,
            ..Default::default()
        }
    }

    fn balance() -> SupernodeBalance {
        SupernodeBalance {
            transfer_cost_ratio: SupernodeBalance::DEFAULT_TRANSFER_COST_RATIO,
        }
    }

    #[test]
    fn stays_on_uncongested_owner_and_spills_to_open_cooler_same_domain_peer() {
        let owner = worker("g0", Some("node0"));
        let warm_peer = worker("g1", Some("node0"));
        let cool_peer = worker("g2", Some("node0"));
        let all = vec![
            Arc::clone(&owner),
            Arc::clone(&warm_peer),
            Arc::clone(&cool_peer),
        ];
        let pool = vec![Arc::clone(&warm_peer), Arc::clone(&cool_peer)];
        let model = ModelId("m".into());
        let req = PickRequest::new(&model, Stage::Plain, 100_000);
        let uncached = HashMap::from([(owner.url.as_str(), 4_000)]);
        let affinity = Pick {
            engine: Arc::clone(&owner),
            reason: "cache_candidate",
        };
        let sb = balance();

        // Owner has open slots and light queue -> stay on owner (no copy).
        let light = EngineReportedLoadSnapshot::from_native_cache_workers(
            1,
            HashMap::from([
                (owner.url.clone(), load_entry(4, 0, 10_000, 1_000_000, 1_000_000, 5_000_000, 16)),
                (warm_peer.url.clone(), load_entry(2, 0, 0, 1_000_000, 4_000_000, 5_000_000, 16)),
                (cool_peer.url.clone(), load_entry(2, 0, 0, 400_000, 400_000, 5_000_000, 16)),
            ]),
        );
        assert!(sb
            .pick(&cfg(), &all, Some(&affinity), &pool, &uncached, &req, &light)
            .is_none());

        // Owner is slot-full with waiting reqs (even with tiny waiting_uncached) while
        // peers have open slots -> spill to cooler open peer g2.
        let slot_full = EngineReportedLoadSnapshot::from_native_cache_workers(
            2,
            HashMap::from([
                (owner.url.clone(), load_entry(16, 1, 4_000, 2_000_000, 2_200_000, 5_000_000, 16)),
                (warm_peer.url.clone(), load_entry(2, 0, 0, 1_000_000, 4_000_000, 5_000_000, 16)),
                (cool_peer.url.clone(), load_entry(2, 0, 0, 400_000, 400_000, 5_000_000, 16)),
            ]),
        );
        let decision = sb
            .pick(&cfg(), &all, Some(&affinity), &pool, &uncached, &req, &slot_full)
            .unwrap();
        assert_eq!(decision.pick.engine.id.0, "g2");
        assert_eq!(decision.pick.reason, SUPERNODE_PREFETCH_PICK);
        assert_eq!(decision.plan.peer_hint.as_deref(), Some(owner.url.as_str()));

        // Owner rejected by admission (`affinity = None`) -> still discovers owner via all_engines.
        let decision = sb
            .pick(&cfg(), &all, None, &pool, &uncached, &req, &slot_full)
            .unwrap();
        assert_eq!(decision.pick.engine.id.0, "g2");
        assert_eq!(decision.plan.peer_hint.as_deref(), Some(owner.url.as_str()));

        // All peers are also slot-full / queuing -> suppress saturated-to-saturated ping-pong.
        let all_sat = EngineReportedLoadSnapshot::from_native_cache_workers(
            3,
            HashMap::from([
                (owner.url.clone(), load_entry(16, 4, 80_000, 2_000_000, 2_200_000, 5_000_000, 16)),
                (warm_peer.url.clone(), load_entry(16, 2, 10_000, 2_000_000, 2_200_000, 5_000_000, 16)),
                (cool_peer.url.clone(), load_entry(16, 1, 0, 2_000_000, 2_200_000, 5_000_000, 16)),
            ]),
        );
        assert!(sb
            .pick(&cfg(), &all, Some(&affinity), &pool, &uncached, &req, &all_sat)
            .is_none());

        // Peer lacking HBM headroom is skipped in favor of peer with headroom.
        let tight_hbm = EngineReportedLoadSnapshot::from_native_cache_workers(
            4,
            HashMap::from([
                (owner.url.clone(), load_entry(16, 2, 60_000, 2_000_000, 2_200_000, 5_000_000, 16)),
                (warm_peer.url.clone(), load_entry(2, 0, 0, 2_000_000, 3_000_000, 5_000_000, 16)),
                (cool_peer.url.clone(), load_entry(1, 0, 0, 4_950_000, 4_950_000, 5_000_000, 16)),
            ]),
        );
        let decision = sb
            .pick(&cfg(), &all, Some(&affinity), &pool, &uncached, &req, &tight_hbm)
            .unwrap();
        assert_eq!(decision.pick.engine.id.0, "g1");
    }

    #[test]
    fn multi_domain_prefers_same_domain_peer_and_defers_cross_domain_when_domain_is_busy() {
        let n0_a = worker("n0-g0", Some("node0"));
        let n0_b = worker("n0-g1", Some("node0"));
        let n1_a = worker("n1-g0", Some("node1"));
        let n1_b = worker("n1-g1", Some("node1"));
        let all = vec![
            Arc::clone(&n0_a),
            Arc::clone(&n0_b),
            Arc::clone(&n1_a),
            Arc::clone(&n1_b),
        ];
        let pool = vec![Arc::clone(&n0_b), Arc::clone(&n1_a), Arc::clone(&n1_b)];
        let model = ModelId("m".into());
        let req = PickRequest::new(&model, Stage::Plain, 100_000);
        let affinity = Pick {
            engine: Arc::clone(&n0_a),
            reason: "cache_candidate",
        };
        let sb = balance();

        // Both node0 GPUs are full, node1 has its own 80k source on n1_a and open n1_b ->
        // spill to n1_b with same-domain peer_hint n1_a (never cross-domain n0_a).
        let uncached_both = HashMap::from([(n0_a.url.as_str(), 4_000), (n1_a.url.as_str(), 20_000)]);
        let snap = EngineReportedLoadSnapshot::from_native_cache_workers(
            1,
            HashMap::from([
                (n0_a.url.clone(), load_entry(16, 3, 150_000, 2_000_000, 2_200_000, 5_000_000, 16)),
                (n0_b.url.clone(), load_entry(16, 2, 120_000, 2_000_000, 2_200_000, 5_000_000, 16)),
                (n1_a.url.clone(), load_entry(16, 3, 150_000, 2_000_000, 2_200_000, 5_000_000, 16)),
                (n1_b.url.clone(), load_entry(1, 0, 0, 400_000, 400_000, 5_000_000, 16)),
            ]),
        );
        let decision = sb
            .pick(&cfg(), &all, Some(&affinity), &pool, &uncached_both, &req, &snap)
            .unwrap();
        assert_eq!(decision.pick.engine.id.0, "n1-g1");
        assert_eq!(decision.plan.peer_hint.as_deref(), Some(n1_a.url.as_str()));

        // Only node0 has cache and BOTH node0 GPUs are full, while node1's n1_b is open ->
        // return None so ordinary affinity::choose can spill cross-domain without peer_hint.
        let uncached_n0_only = HashMap::from([(n0_a.url.as_str(), 4_000)]);
        assert!(sb
            .pick(&cfg(), &all, Some(&affinity), &pool, &uncached_n0_only, &req, &snap)
            .is_none());
        assert_eq!(
            sb.fallback_plan(&all, &n1_b, &uncached_n0_only, req.input_tokens, 100_000),
            Some((
                n1_b.id.clone(),
                SupernodePrefillPlan {
                    peer_hint: None,
                    prefill_work: 100_000,
                }
            ))
        );
    }

    #[test]
    fn non_supernode_workers_and_cold_misses_pass_through_untouched() {
        let plain_a = worker("p0", None);
        let plain_b = worker("p1", None);
        let all = vec![Arc::clone(&plain_a), Arc::clone(&plain_b)];
        let model = ModelId("m".into());
        let req = PickRequest::new(&model, Stage::Plain, 100_000);
        let uncached = HashMap::from([(plain_a.url.as_str(), 4_000)]);
        let snap = EngineReportedLoadSnapshot::from_native_cache_workers(
            1,
            HashMap::from([
                (plain_a.url.clone(), load_entry(16, 2, 80_000, 1_000_000, 1_000_000, 5_000_000, 16)),
                (plain_b.url.clone(), load_entry(0, 0, 0, 100_000, 100_000, 5_000_000, 16)),
            ]),
        );
        let sb = balance();
        assert!(sb.pick(&cfg(), &all, None, &all, &uncached, &req, &snap).is_none());
        assert!(sb
            .fallback_plan(&all, &plain_b, &uncached, req.input_tokens, 100_000)
            .is_none());

        // Supernode workers on a cold miss without token_ids defer to PowerOfTwo,
        // while with token_ids they consolidate on a deterministic prefix-home GPU
        // and escape with same-domain home peer_hint when home is overloaded.
        let s0 = worker("s0", Some("node0"));
        let s1 = worker("s1", Some("node0"));
        let s2 = worker("s2", Some("node0"));
        let super_all = vec![Arc::clone(&s0), Arc::clone(&s1), Arc::clone(&s2)];
        let empty = HashMap::new();
        let super_snap = EngineReportedLoadSnapshot::from_native_cache_workers(
            2,
            HashMap::from([
                (s0.url.clone(), load_entry(4, 0, 0, 100_000, 100_000, 5_000_000, 16)),
                (s1.url.clone(), load_entry(4, 0, 0, 100_000, 100_000, 5_000_000, 16)),
                (s2.url.clone(), load_entry(4, 0, 0, 100_000, 100_000, 5_000_000, 16)),
            ]),
        );
        assert!(sb
            .pick(&cfg(), &super_all, None, &super_all, &empty, &req, &super_snap)
            .is_none());

        let tokens: Vec<u32> = (100..400).collect();
        let mut cold_req = PickRequest::new(&model, Stage::Plain, 100_000);
        cold_req.token_ids = Some(&tokens);
        let home_pick = sb
            .pick(&cfg(), &super_all, None, &super_all, &empty, &cold_req, &super_snap)
            .unwrap();
        assert_eq!(home_pick.pick.reason, "no_cache_candidate");
        let home_url = home_pick.pick.engine.url.clone();

        // Mild extra load (+2 <= HOME_AHEAD_SLACK) still stays on home.
        let mild_snap = EngineReportedLoadSnapshot::from_native_cache_workers(
            3,
            super_all
                .iter()
                .map(|w| {
                    let running = if w.url == home_url { 6 } else { 4 };
                    (w.url.clone(), load_entry(running, 0, 0, 100_000, 100_000, 5_000_000, 16))
                })
                .collect(),
        );
        let stay_pick = sb
            .pick(&cfg(), &super_all, None, &super_all, &empty, &cold_req, &mild_snap)
            .unwrap();
        assert_eq!(stay_pick.pick.engine.url, home_url);

        // Slot-full home escapes to an open peer and carries home as peer_hint.
        let hot_snap = EngineReportedLoadSnapshot::from_native_cache_workers(
            4,
            super_all
                .iter()
                .map(|w| {
                    let entry = if w.url == home_url {
                        load_entry(16, 2, 10_000, 100_000, 100_000, 5_000_000, 16)
                    } else {
                        load_entry(4, 0, 0, 100_000, 100_000, 5_000_000, 16)
                    };
                    (w.url.clone(), entry)
                })
                .collect(),
        );
        let escape_pick = sb
            .pick(&cfg(), &super_all, None, &super_all, &empty, &cold_req, &hot_snap)
            .unwrap();
        assert_ne!(escape_pick.pick.engine.url, home_url);
        assert_eq!(escape_pick.plan.peer_hint.as_deref(), Some(home_url.as_str()));
    }
}
