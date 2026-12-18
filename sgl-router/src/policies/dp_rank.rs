// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! DP-rank selection inside an already selected worker (`--dp-aware`).
//!
//! Under `least_prefill`, sticky keys still hash to a rank, but a session's
//! first prompt picks by pending work and subsequent prompts reuse that rank.
//! Otherwise, a sticky/session key hashes to a fixed rank, so router
//! replicas agree without shared state; else the rank with the deepest cached
//! prefix; else [`DpRankPolicy`] picks: the fewest router in-flight requests,
//! the fewest KV tokens the rank is expected to hold by the engine's load
//! feed, or the worker's ranks in turn.

use crate::config::DpRankPolicy;
use crate::state::load_monitor::engine_reported_load::RankLoad;
use crate::workers::{DpRankGuard, Worker};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::Arc;
use std::time::{Duration, Instant};

type Session = [u8; 32];

#[derive(Default)]
pub(crate) struct PrefillBalance {
    state: Arc<parking_lot::Mutex<PrefillState>>,
}

#[derive(Default)]
struct PrefillState {
    ranks: Vec<RankWork>,
    sessions: HashMap<Session, Binding>,
    idle: BTreeSet<(Instant, Session)>,
}

/// Track each dispatch until the engine prefills it or the prompt guard drops.
/// Dispatch IDs preserve FIFO order even when multiple sends share a clock tick.
#[derive(Default)]
struct RankWork {
    total: u64,
    unreported: u64,
    next_id: u64,
    recent: BTreeMap<u64, (Instant, u64)>,
    queued: BTreeMap<u64, u64>,
    snapshot: Option<RankLoad>,
}

impl RankWork {
    fn dispatch(&mut self, at: Instant, tokens: u64) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        self.total += tokens;
        self.unreported += tokens;
        self.recent.insert(id, (at, tokens));
        id
    }

    fn observe(&mut self, load: RankLoad) {
        // Concurrent selectors may arrive with an older reading.
        if self.snapshot.is_some_and(|last| last.at >= load.at) {
            return;
        }
        let Some(previous) = self.snapshot.replace(load) else {
            return;
        };
        let previous_waiting = previous.waiting_uncached.unwrap();
        let prefilled = load
            .total_prefill_uncached_tokens
            .saturating_sub(previous.total_prefill_uncached_tokens);
        // Account for work that drained while new prompts arrived. Charge
        // completions to the existing non-local backlog before local prompts.
        let other = previous_waiting.saturating_sub(self.total - self.unreported);
        let mut completed = prefilled.saturating_sub(other);
        let mut arrivals = load
            .waiting_uncached
            .unwrap()
            .saturating_add(prefilled)
            .saturating_sub(previous_waiting);
        // A report can only cover dispatches older than its receipt time.
        while let Some(mut entry) = self.recent.first_entry() {
            let (at, tokens) = *entry.get();
            if at >= load.at || arrivals == 0 {
                break;
            }
            let seen = arrivals.min(tokens);
            arrivals -= seen;
            self.unreported -= seen;
            *self.queued.entry(*entry.key()).or_default() += seen;
            if seen < tokens {
                entry.get_mut().1 -= seen;
                break;
            }
            entry.remove();
        }
        while let Some(mut entry) = self.queued.first_entry() {
            if completed == 0 {
                break;
            }
            let done = completed.min(*entry.get());
            completed -= done;
            self.total -= done;
            *entry.get_mut() -= done;
            if *entry.get() == 0 {
                entry.remove();
            }
        }
    }

    fn pending(&self, complete: bool) -> u64 {
        let Some(load) = self.snapshot.filter(|_| complete) else {
            return self.total;
        };
        // Queue growth can come from other routers. Keep a floor only for
        // local work without corresponding prefill progress.
        load.waiting_uncached
            .unwrap()
            .saturating_add(self.unreported)
            .max(self.total)
    }
}

struct Binding {
    rank: u32,
    active: usize,
    last: Instant,
}

pub(crate) struct Reservation {
    state: Arc<parking_lot::Mutex<PrefillState>>,
    session: Option<Session>,
    pub(crate) prompt: Option<PromptGuard>,
}

pub(crate) struct PromptGuard {
    state: Arc<parking_lot::Mutex<PrefillState>>,
    rank: usize,
    id: u64,
}

impl Drop for PromptGuard {
    fn drop(&mut self) {
        let mut state = self.state.lock();
        let work = &mut state.ranks[self.rank];
        if let Some((_, tokens)) = work.recent.remove(&self.id) {
            work.unreported -= tokens;
            work.total -= tokens;
        }
        if let Some(tokens) = work.queued.remove(&self.id) {
            work.total -= tokens;
        }
    }
}

impl Drop for Reservation {
    fn drop(&mut self) {
        if let Some(key) = self.session {
            let mut state = self.state.lock();
            let binding = state.sessions.get_mut(&key).unwrap();
            binding.active -= 1;
            if binding.active == 0 {
                let now = Instant::now();
                binding.last = now;
                state.idle.insert((now, key));
            }
        }
    }
}

pub(crate) enum PrefillKey<'a> {
    Sticky(&'a str),
    Session(&'a str),
}

impl PrefillBalance {
    /// Without a complete native feed, compare local work on every rank.
    pub(crate) fn reserve(
        &self,
        worker: &Worker,
        key: Option<PrefillKey<'_>>,
        idle_timeout: Duration,
        loads: &[RankLoad],
        uncached: &[u64],
        preferred: Option<u32>,
    ) -> (u32, DpRankGuard) {
        let ranks = worker.dp_ranks();
        let (pinned, key) = match key {
            Some(PrefillKey::Sticky(s)) => (Some(hashed_rank(s, ranks)), None),
            Some(PrefillKey::Session(s)) => {
                (None, Some(Session::from(Sha256::digest(s.as_bytes()))))
            }
            None => (None, None),
        };
        let mut state = self.state.lock();
        state.ranks.resize_with(ranks as usize, RankWork::default);
        let now = Instant::now();
        // Bound cleanup after a quiet period. Always expire the requested key.
        for _ in 0..8 {
            let Some(&(last, id)) = state.idle.first() else {
                break;
            };
            if now.duration_since(last) < idle_timeout {
                break;
            }
            state.idle.pop_first();
            state.sessions.remove(&id);
        }
        let bound = key
            .and_then(|id| state.sessions.get(&id))
            .filter(|b| b.active > 0 || now.duration_since(b.last) < idle_timeout)
            .map(|b| b.rank);
        // Even a pinned dispatch needs a baseline for the next report.
        let complete = loads.len() == ranks as usize
            && loads
                .iter()
                .enumerate()
                .all(|(i, load)| load.rank as usize == i && load.waiting_uncached.is_some());
        if complete {
            for (work, load) in state.ranks.iter_mut().zip(loads) {
                work.observe(*load);
            }
        }
        let rank = pinned.or(bound).unwrap_or_else(|| {
            let start = key.map_or_else(
                || worker.next_dp_rank_turn() % ranks as usize,
                |id| (u64::from_be_bytes(id[..8].try_into().unwrap()) % u64::from(ranks)) as usize,
            );
            (0..ranks)
                .min_by_key(|&r| {
                    let i = r as usize;
                    let pending = state.ranks[i].pending(complete);
                    (
                        pending.saturating_add(uncached[i]),
                        worker.dp_rank_inflight(r),
                        preferred != Some(r),
                        (i + ranks as usize - start) % ranks as usize,
                    )
                })
                .unwrap()
        });
        if let Some(id) = key {
            let binding = state.sessions.entry(id).or_insert(Binding {
                rank,
                active: 0,
                last: now,
            });
            binding.rank = rank;
            binding.active += 1;
            let last = binding.last;
            state.idle.remove(&(last, id));
        }
        let tokens = uncached[rank as usize];
        let id = state.ranks[rank as usize].dispatch(now, tokens);
        let mut guard = worker.dp_rank_guard(rank);
        guard.prefill = Some(Box::new(Reservation {
            state: self.state.clone(),
            session: key,
            prompt: Some(PromptGuard {
                state: self.state.clone(),
                rank: rank as usize,
                id,
            }),
        }));
        (rank, guard)
    }
}

fn hashed_rank(key: &str, ranks: u32) -> u32 {
    let digest = Sha256::digest(key.as_bytes());
    let hash = u64::from_be_bytes(digest[..8].try_into().unwrap());
    (hash % u64::from(ranks)) as u32
}

/// `rank_tokens` for [`select_dp_rank`]: the KV each rank is expected to
/// hold, its committed tokens plus every request it holds, and every stamped
/// request this router sent it since the reading, at a typical request's KV.
/// KV in use lags: a rank whose requests are all young holds
/// little now and the most later, so ranking by it herds. Charging each
/// request its expected size ranks by where the rank is heading instead, and
/// a request dispatched between two reports counts before the engine has seen
/// it.
///
/// A typical request is the median request's KV: the ranks' mean KV per
/// request, each counted once per request it holds, at the lower median. Not
/// the worker-wide mean, and not the median rank: a few long-context requests,
/// even spread over most ranks, would otherwise inflate what every short
/// request is charged, and a rank near its KV cap would outrank one that is
/// nearly empty. Ranks whose requests hold no KV yet (queued on an older
/// publisher, which reports KV in use only) do not vote, or a two-rank worker
/// would charge nothing and send every request to that rank until its KV
/// shows up.
pub fn expected_rank_tokens(worker: &Worker, loads: &[RankLoad]) -> Vec<(u32, u64)> {
    let mut means: Vec<(u64, u64)> = loads
        .iter()
        .filter(|load| load.num_reqs > 0)
        .map(|load| (load.num_tokens / load.num_reqs, load.num_reqs))
        .filter(|&(mean, _)| mean > 0)
        .collect();
    means.sort_unstable();
    let requests: u64 = means.iter().map(|&(_, reqs)| reqs).sum();
    let median = requests.saturating_sub(1) / 2;
    let mut counted = 0;
    let per_req = means
        .iter()
        .find(|&&(_, reqs)| {
            counted += reqs;
            counted > median
        })
        .map_or(0, |&(mean, _)| mean);
    loads
        .iter()
        .map(|load| {
            let sent = worker.dp_rank_dispatched_since(load.rank, load.at) as u64;
            let held = load.num_reqs.saturating_add(sent);
            (
                load.rank,
                load.num_tokens.saturating_add(held.saturating_mul(per_req)),
            )
        })
        .collect()
}

/// `None` for a single-rank worker. `prefix_depths` is `(rank, cached blocks)`;
/// `preferred` breaks a load tie among the deepest ranks (media affinity's
/// rendezvous rank, so replicas agree) and never outranks load or depth;
/// `rank_tokens` is `(rank, expected KV tokens)` from the engine's load feed, read
/// only under `least_tokens`, and ignored unless it covers every candidate so a
/// rank with no reading never looks idle.
pub fn select_dp_rank(
    worker: &Worker,
    affinity_key: Option<&str>,
    prefix_depths: &[(u32, usize)],
    preferred: Option<u32>,
    rank_tokens: &[(u32, u64)],
    policy: DpRankPolicy,
) -> Option<u32> {
    let ranks = worker.dp_ranks();
    if ranks <= 1 {
        return None;
    }
    if let Some(key) = affinity_key {
        return Some(hashed_rank(key, ranks));
    }
    let cached: Vec<_> = prefix_depths
        .iter()
        .filter(|&&(rank, depth)| rank < ranks && depth > 0)
        .collect();
    let candidates: Vec<u32> = match cached.iter().map(|&&(_, depth)| depth).max() {
        Some(deepest) => cached
            .iter()
            .filter(|&&&(_, depth)| depth == deepest)
            .map(|&&(rank, _)| rank)
            .collect(),
        None => (0..ranks).collect(),
    };
    if policy == DpRankPolicy::RoundRobin {
        return Some(candidates[worker.next_dp_rank_turn() % candidates.len()]);
    }
    let tokens_of = |rank: u32| {
        rank_tokens
            .iter()
            .find(|&&(reported, _)| reported == rank)
            .map(|&(_, tokens)| tokens)
    };
    let by_tokens = policy == DpRankPolicy::LeastTokens
        && candidates.iter().all(|&rank| tokens_of(rank).is_some());
    let key = |rank: u32| {
        let tokens = if by_tokens {
            tokens_of(rank).unwrap_or(0)
        } else {
            0
        };
        (
            tokens,
            worker.dp_rank_inflight(rank),
            preferred != Some(rank),
        )
    };
    // Random start so equally loaded ranks share traffic.
    let start = rand::random::<usize>() % candidates.len();
    candidates[start..]
        .iter()
        .chain(&candidates[..start])
        .copied()
        .min_by_key(|&rank| key(rank))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::discovery::{ModelId, WorkerId, WorkerMode, WorkerSpec};
    use crate::workers::{EngineProfile, WireProtocol};
    use std::time::{Duration, Instant};

    fn worker(dp_ranks: u32) -> Worker {
        let spec = WorkerSpec {
            id: WorkerId("w".into()),
            url: "http://w".into(),
            mode: WorkerMode::Plain,
            model_ids: vec![ModelId("m".into())],
            bootstrap_port: None,
            version_group: None,
            services: Default::default(),
        };
        let profile = EngineProfile {
            protocol: WireProtocol::default(),
            dp_ranks,
            openai: None,
            grpc_port: None,
            supports_inline_system: false,
            prefill_answers_alone: false,
            media_url_policy: None,
            server_info_missing: false,
        };
        Worker::with_cb_config(spec, None, profile)
    }

    const LEAST: DpRankPolicy = DpRankPolicy::LeastInFlight;
    const TOKENS: DpRankPolicy = DpRankPolicy::LeastTokens;

    #[test]
    fn prefill_balances_tokens_keeps_sessions_and_releases_work() {
        let w = worker(2);
        let pick = |key: Option<&str>, tokens| {
            w.prefill_balance.reserve(
                &w,
                key.map(PrefillKey::Session),
                Duration::from_secs(60),
                &[],
                &[tokens; 2],
                None,
            )
        };
        let (long, a) = pick(Some("a"), 32000);
        let (short, b) = pick(Some("b"), 1000);
        assert_ne!(long, short);
        assert_eq!(pick(None, 500).0, short);
        assert_eq!(pick(Some("a"), 500).0, long);
        drop(a);
        assert_eq!(pick(None, 500).0, long);
        drop(b);
        assert_eq!(pick(Some("b"), 500).0, short);
        assert!(w
            .prefill_balance
            .state
            .lock()
            .ranks
            .iter()
            .all(|r| r.total == 0
                && r.unreported == 0
                && r.recent.is_empty()
                && r.queued.is_empty()));
        assert_eq!(w.dp_rank_inflight(long), 0);
    }

    fn prefill_load(rank: u32, waiting_uncached: Option<u64>, prefilled: u64) -> RankLoad {
        RankLoad {
            rank,
            waiting_uncached,
            total_prefill_uncached_tokens: prefilled,
            includes_bootstrap: true,
            num_tokens: 0,
            num_reqs: 0,
            at: Instant::now(),
        }
    }

    #[test]
    fn prefill_reconciles_queue_snapshots_and_prefix_cost() {
        let w = worker(2);
        let pick = |loads: &[RankLoad], cost: &[u64]| {
            w.prefill_balance
                .reserve(&w, None, Duration::ZERO, loads, cost, None)
        };
        let reading = |rank, waiting| prefill_load(rank, waiting, 0);
        let (rank, mut long) = pick(&[], &[9000, 10000]);
        assert_eq!(rank, 0);
        let loads = [reading(0, Some(0)), reading(1, Some(500))];
        // A late idle report can miss the dispatch. Only first byte releases it here.
        assert_eq!(pick(&loads, &[100, 100]).0, 1);
        drop(long.prefill.as_mut().unwrap().prompt.take());
        assert_eq!(pick(&loads, &[100, 100]).0, 0);
        assert_eq!(pick(&loads, &[1000, 100]).0, 1);
        let (_, _new) = pick(&loads, &[2000, 2000]);
        assert_eq!(pick(&loads, &[100, 100]).0, 1);
        let partial = [reading(0, None), reading(1, Some(50000))];
        assert_eq!(pick(&partial, &[100, 100]).0, 1);
    }

    fn pick_prefill(
        w: &Worker,
        waiting: u64,
        prefilled: u64,
        other: u64,
        cost: u64,
    ) -> (u32, DpRankGuard) {
        let loads = [
            prefill_load(0, Some(waiting), prefilled),
            prefill_load(1, Some(other), 0),
        ];
        w.prefill_balance
            .reserve(w, None, Duration::ZERO, &loads, &[cost; 2], None)
    }

    #[test]
    fn prefill_accounts_for_work_drained_between_reports() {
        let w = worker(2);
        let (rank, _long) = pick_prefill(&w, 1_000, 5_000, 40_000, 32_000);
        assert_eq!(rank, 0);
        // The entire old queue drained as the new prompt arrived.
        assert_eq!(pick_prefill(&w, 32_000, 6_000, 40_000, 100).0, 0);
    }

    #[test]
    fn prefill_retires_completed_work_during_decode() {
        let w = worker(2);
        let (rank, _long) = pick_prefill(&w, 0, 0, 1_000, 32_000);
        assert_eq!(rank, 0);
        assert_eq!(pick_prefill(&w, 32_000, 0, 1_000, 100).0, 1);
        assert_eq!(pick_prefill(&w, 8_000, 24_000, 9_000, 100).0, 0);
        assert_eq!(pick_prefill(&w, 0, 32_000, 1_000, 100).0, 0);
        assert_eq!(w.dp_rank_inflight(rank), 1);
    }

    #[test]
    fn prefill_releases_only_the_remaining_tokens_of_a_pinned_prompt() {
        let w = worker(2);
        let pick = |waiting, prefilled, cost| {
            let loads = [0, 1].map(|r| prefill_load(r, Some(waiting), prefilled));
            w.prefill_balance.reserve(
                &w,
                Some(PrefillKey::Sticky("s")),
                Duration::ZERO,
                &loads,
                &[cost; 2],
                None,
            )
        };
        let (rank, first) = pick(0, 1000, 100);
        // Of the first 100 tokens, 40 completed, 30 queued and 30 are in transit.
        let (_, second) = pick(30, 1040, 50);
        let pending = || w.prefill_balance.state.lock().ranks[rank as usize].pending(false);
        assert_eq!(pending(), 110);
        drop(first);
        assert_eq!(pending(), 50);
        // A counter reset provides no evidence of prefill progress.
        drop(pick(0, 0, 10));
        assert_eq!(pending(), 50);
        drop(second);
        assert_eq!(pending(), 0);
    }

    #[test]
    fn prefill_keeps_dispatch_until_queue_growth_covers_it() {
        let w = worker(2);
        let pick = |waiting, other| pick_prefill(&w, waiting, 0, other, 200);
        let (rank, _prompt) = pick(1000, 1100);
        assert_eq!(rank, 0);
        assert_eq!(pick(1000, 1100).0, 1);
        // Once the queue grows by 200, charging the prompt twice would pick rank 1.
        assert_eq!(pick(1200, 1300).0, 0);
        // The queue may drain while the local prompt is still in transit.
        assert_eq!(pick(0, 100).0, 1);
    }

    #[test]
    fn prefill_keeps_active_binding_until_idle() {
        let w = worker(2);
        let pick = |cost: &[u64]| {
            w.prefill_balance.reserve(
                &w,
                Some(PrefillKey::Session("s")),
                Duration::ZERO,
                &[],
                cost,
                None,
            )
        };
        let (_, a) = pick(&[10, 100]);
        let (r, b) = pick(&[100, 10]);
        assert_eq!(r, 0);
        drop(a);
        assert_eq!(pick(&[100, 10]).0, 0);
        drop(b);
        assert_eq!(pick(&[100, 10]).0, 1);
    }

    #[test]
    fn affinity_then_prefix_then_load() {
        let w = worker(4);
        assert_eq!(
            select_dp_rank(&worker(1), Some("k"), &[], None, &[], LEAST),
            None
        );
        // Pinned: replicas and releases must agree on the mapping.
        assert_eq!(
            select_dp_rank(&w, Some("session-42"), &[(0, 9)], None, &[], LEAST),
            Some(1)
        );
        assert_eq!(
            select_dp_rank(&w, None, &[(1, 2), (3, 5), (9, 9)], None, &[], LEAST),
            Some(3)
        );
        let _busy = [0, 1, 3].map(|rank| w.dp_rank_guard(rank));
        assert_eq!(select_dp_rank(&w, None, &[], None, &[], LEAST), Some(2));
    }

    #[test]
    fn least_tokens_reads_engine_load_and_falls_back_to_in_flight() {
        let w = worker(4);
        let tokens = [(0, 50), (1, 10), (2, 10), (3, 90)];
        let _busy_1 = w.dp_rank_guard(1);
        // Fewest tokens; the router's in-flight count breaks the tie.
        assert_eq!(
            select_dp_rank(&w, None, &[], None, &tokens, TOKENS),
            Some(2)
        );
        // A cached prefix still outranks load.
        assert_eq!(
            select_dp_rank(&w, None, &[(3, 4)], None, &tokens, TOKENS),
            Some(3)
        );
        // Tokens outrank in-flight: rank 0 is idle but holds more KV.
        let _busy_2 = [2, 2].map(|rank| w.dp_rank_guard(rank));
        assert_eq!(
            select_dp_rank(&w, None, &[], None, &tokens, TOKENS),
            Some(1)
        );
        // No reading, or one that misses a candidate: least in flight (0 or 3).
        for partial in [&[][..], &[(1, 0)][..]] {
            let picked = select_dp_rank(&w, None, &[], None, partial, TOKENS).unwrap();
            assert!(picked == 0 || picked == 3, "{picked}");
        }
        // least_in_flight never reads the tokens.
        let picked = select_dp_rank(&w, None, &[], None, &tokens, LEAST).unwrap();
        assert!(picked == 0 || picked == 3, "{picked}");
    }

    #[test]
    fn preferred_rank_breaks_only_a_load_tie() {
        let w = worker(4);
        let tied = [(1, 5), (2, 5)];
        assert_eq!(
            select_dp_rank(&w, None, &tied, Some(2), &[], LEAST),
            Some(2)
        );
        assert_eq!(
            select_dp_rank(&w, None, &tied, Some(1), &[], LEAST),
            Some(1)
        );
        // Never over a deeper rank.
        assert_eq!(
            select_dp_rank(&w, None, &[(1, 5), (2, 4)], Some(2), &[], LEAST),
            Some(1)
        );
        // Load decides first: the preferred rank is busier.
        let _busy = w.dp_rank_guard(2);
        assert_eq!(
            select_dp_rank(&w, None, &tied, Some(2), &[], LEAST),
            Some(1)
        );
        let tokens = [(1, 50), (2, 10)];
        assert_eq!(
            select_dp_rank(&w, None, &tied, Some(1), &tokens, TOKENS),
            Some(2)
        );
    }

    #[test]
    fn expected_tokens_charge_every_request_at_the_median_request() {
        let w = worker(2);
        let reading = |rank, num_tokens, num_reqs, at| RankLoad {
            waiting_uncached: None,
            total_prefill_uncached_tokens: 0,
            includes_bootstrap: false,
            rank,
            num_tokens,
            num_reqs,
            at,
        };
        let at = Instant::now();
        // Both ranks average 100 KV per request. Rank 1 holds more now; rank
        // 0's one request is charged the same.
        let loads = [reading(0, 100, 1, at), reading(1, 400, 4, at)];
        assert_eq!(expected_rank_tokens(&w, &loads), [(0, 200), (1, 800)]);
        // Stamped dispatches since the reading count as requests it will hold.
        let _sent = [0, 0, 0, 0].map(|rank| w.dp_rank_timestamped_guard(rank));
        let _plain = w.dp_rank_guard(0);
        assert_eq!(expected_rank_tokens(&w, &loads), [(0, 600), (1, 800)]);
        // A newer reading already covers them.
        let newer = Instant::now() + Duration::from_secs(1);
        let loads = [reading(0, 100, 1, newer), reading(1, 400, 4, newer)];
        assert_eq!(expected_rank_tokens(&w, &loads), [(0, 200), (1, 800)]);
        // No request on the worker: nothing to scale by.
        let loads = [reading(0, 0, 0, at), reading(1, 0, 0, at)];
        assert_eq!(expected_rank_tokens(&w, &loads), [(0, 0), (1, 0)]);
        // Mixed sizes: one long-context request on rank 0 must not inflate
        // what rank 1's eight short ones are charged, or the rank near its
        // cap would look lighter than the nearly empty one.
        let loads = [reading(0, 30_000, 1, newer), reading(1, 4_000, 8, newer)];
        assert_eq!(expected_rank_tokens(&w, &loads), [(0, 30_500), (1, 8_000)]);
        // Nor when long-context ranks are the majority: the median request is
        // still a short one, since requests vote, not ranks.
        let w3 = worker(3);
        let loads = [
            reading(0, 30_000, 1, newer),
            reading(1, 30_000, 1, newer),
            reading(2, 4_000, 8, newer),
        ];
        assert_eq!(
            expected_rank_tokens(&w3, &loads),
            [(0, 30_500), (1, 30_500), (2, 8_000)]
        );
        // A rank whose requests hold no KV yet does not set the charge to 0:
        // its three queued requests count at the other rank's 1000 each.
        let loads = [reading(0, 0, 3, newer), reading(1, 5_000, 5, newer)];
        assert_eq!(expected_rank_tokens(&w, &loads), [(0, 3_000), (1, 10_000)]);
    }
}
