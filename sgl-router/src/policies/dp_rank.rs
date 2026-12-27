// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! DP-rank selection inside an already selected worker (`--dp-aware`).
//!
//! First match wins: a sticky/session key hashes to a fixed rank, so router
//! replicas agree without shared state; else the rank with the deepest cached
//! prefix; else [`DpRankPolicy`] picks: the fewest router in-flight requests,
//! the fewest KV tokens the rank is expected to hold by the engine's load
//! feed, or the worker's ranks in turn.

use crate::config::{AffinityConfig, DpRankPolicy};
use crate::state::load_monitor::engine_reported_load::RankLoad;
use crate::workers::{DpRankGuard, Worker};
use sha2::{Digest, Sha256};
use std::time::Duration;

/// Grace window before a `LoadStat` receive timestamp for dispatches that may
/// still be in HTTP/TokenizerManager/ZMQ transit to the scheduler; short enough
/// to exclude slow-draining streams the engine already finished.
const DISPATCH_TRANSIT_GRACE: Duration = Duration::from_millis(50);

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
            let (sent, mut grace) = worker.dp_rank_dispatched_charges(
                load.rank,
                load.at,
                DISPATCH_TRANSIT_GRACE,
                per_req,
            );
            let grace_sum: u64 = grace.iter().copied().fold(0u64, u64::saturating_add);
            let unreported = grace.len().saturating_sub(load.num_reqs as usize);
            let unreported_grace = if unreported == 0 {
                0
            } else {
                grace.sort_unstable();
                grace[..unreported]
                    .iter()
                    .copied()
                    .fold(0u64, u64::saturating_add)
            };
            let reported = load
                .num_tokens
                .saturating_add(load.num_reqs.saturating_mul(per_req));
            let total = reported
                .saturating_add(sent)
                .saturating_add(unreported_grace)
                .max(sent.saturating_add(grace_sum));
            (load.rank, total)
        })
        .collect()
}

/// Drops ranks whose cached prefix falls below `affinity`'s hit thresholds,
/// using the same block-ratio token estimate as worker-level cache affinity.
/// Ranks in `remembered` (media-memory placements) stay exempt from the
/// absolute token floor while still respecting `min_match_ratio`.
pub fn filter_prefix_depths(
    depths: &[(u32, usize)],
    remembered: &[u32],
    query_blocks: usize,
    input_tokens: u64,
    affinity: &AffinityConfig,
) -> Vec<(u32, usize)> {
    if query_blocks == 0 {
        return Vec::new();
    }
    let query_blocks = query_blocks as u64;
    depths
        .iter()
        .copied()
        .filter(|&(rank, depth)| {
            let matched =
                input_tokens.saturating_mul((depth as u64).min(query_blocks)) / query_blocks;
            affinity.is_cache_hit(input_tokens, matched, remembered.contains(&rank))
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
        let digest = Sha256::digest(key.as_bytes());
        let hash = u64::from_be_bytes(digest[..8].try_into().unwrap());
        return Some((hash % u64::from(ranks)) as u32);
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
    // Break load ties in turn so simultaneous cold bursts spread evenly across
    // equally loaded ranks instead of colliding under independent random draws.
    let mut best_key = None;
    let mut tied = Vec::with_capacity(candidates.len());
    for &rank in &candidates {
        let rank_key = key(rank);
        match best_key {
            None => {
                best_key = Some(rank_key);
                tied.push(rank);
            }
            Some(current) if rank_key < current => {
                best_key = Some(rank_key);
                tied.clear();
                tied.push(rank);
            }
            Some(current) if rank_key == current => {
                tied.push(rank);
            }
            Some(_) => {}
        }
    }
    match tied.as_slice() {
        [] => None,
        [only] => Some(*only),
        many => Some(many[worker.next_dp_rank_tie_turn() % many.len()]),
    }
}

/// Atomically scans DP-rank load/prefix state and reserves the chosen rank's
/// [`DpRankGuard`] under `worker`'s selection lock so concurrent burst arrivals
/// never reserve the same tied rank from a stale scan.
pub fn select_and_guard_dp_rank(
    worker: &Worker,
    affinity_key: Option<&str>,
    prefix_depths: &[(u32, usize)],
    preferred: Option<u32>,
    rank_loads: Option<&[RankLoad]>,
    policy: DpRankPolicy,
    prompt_tokens: u64,
) -> Option<(u32, DpRankGuard)> {
    if worker.dp_ranks() <= 1 {
        return None;
    }
    let _lock = worker.lock_dp_rank_selection();
    let rank_tokens = match (policy, rank_loads) {
        (DpRankPolicy::LeastTokens, Some(loads)) => expected_rank_tokens(worker, loads),
        _ => Vec::new(),
    };
    let rank = select_dp_rank(
        worker,
        affinity_key,
        prefix_depths,
        preferred,
        &rank_tokens,
        policy,
    )?;
    let guard = if policy == DpRankPolicy::LeastTokens {
        worker.dp_rank_timestamped_guard_with_tokens(rank, prompt_tokens)
    } else {
        worker.dp_rank_guard(rank)
    };
    Some((rank, guard))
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

    #[test]
    fn cold_burst_spreads_evenly_across_ranks_and_preserves_prefix_affinity() {
        // Simultaneous cold burst with tied loads: least_in_flight breaks ties
        // in turn across all 8 ranks (1.0x skew from a randomly seeded offset).
        let w = worker(8);
        let mut cold: Vec<u32> = (0..8)
            .map(|_| select_dp_rank(&w, None, &[], None, &[], LEAST).unwrap())
            .collect();
        cold.sort_unstable();
        assert_eq!(cold, [0, 1, 2, 3, 4, 5, 6, 7]);
        // Warm prefix match still routes to the deepest-prefix rank.
        for _ in 0..4 {
            assert_eq!(
                select_dp_rank(&w, None, &[(2, 4), (5, 12)], None, &[], LEAST),
                Some(5)
            );
        }

        // Concurrent atomic selection + reservation across 8 threads must claim
        // every rank once without double-booking from a stale scan.
        let shared = std::sync::Arc::new(worker(8));
        let barrier = std::sync::Arc::new(std::sync::Barrier::new(8));
        let handles: Vec<_> = (0..8)
            .map(|_| {
                let shared = std::sync::Arc::clone(&shared);
                let barrier = std::sync::Arc::clone(&barrier);
                std::thread::spawn(move || {
                    barrier.wait();
                    select_and_guard_dp_rank(&shared, None, &[], None, None, LEAST, 0).unwrap()
                })
            })
            .collect();
        let results: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();
        let mut concurrent_ranks: Vec<u32> = results.iter().map(|&(r, _)| r).collect();
        concurrent_ranks.sort_unstable();
        assert_eq!(concurrent_ranks, [0, 1, 2, 3, 4, 5, 6, 7]);
        drop(results);

        // Cold burst under least_tokens with deterministic timestamps:
        // dispatched prompt tokens charge the rank even when idle (per_req == 0).
        let w_tok = worker(4);
        let t0 = Instant::now();
        let t_dispatch = t0 + Duration::from_millis(5);
        let idle = [
            RankLoad {
                rank: 0,
                num_tokens: 0,
                num_reqs: 0,
                at: t0,
            },
            RankLoad {
                rank: 1,
                num_tokens: 100,
                num_reqs: 0,
                at: t0,
            },
            RankLoad {
                rank: 2,
                num_tokens: 100,
                num_reqs: 0,
                at: t0,
            },
            RankLoad {
                rank: 3,
                num_tokens: 100,
                num_reqs: 0,
                at: t0,
            },
        ];
        let mut guards = Vec::new();
        let mut picked = Vec::new();
        for _ in 0..4 {
            let tokens = expected_rank_tokens(&w_tok, &idle);
            let rank = select_dp_rank(&w_tok, None, &[], None, &tokens, TOKENS).unwrap();
            guards.push(w_tok.dp_rank_timestamped_guard_at(rank, 32_768, t_dispatch));
            picked.push(rank);
        }
        picked.sort_unstable();
        assert_eq!(picked, [0, 1, 2, 3]);

        // An idle heartbeat arriving 10ms after dispatch (within grace) retains
        // the in-transit 32K request on rank 0.
        let heartbeat = t_dispatch + Duration::from_millis(10);
        let staggered = [
            RankLoad {
                rank: 0,
                num_tokens: 0,
                num_reqs: 0,
                at: heartbeat,
            },
            RankLoad {
                rank: 1,
                num_tokens: 32_768,
                num_reqs: 1,
                at: heartbeat,
            },
        ];
        let expected = expected_rank_tokens(&w_tok, &staggered);
        assert_eq!(expected[0], (0, 32_768));
        assert_eq!(expected[1], (1, 65_536));
        drop(guards);

        // Two recent 32K slots in flight on rank 0 within the grace window when
        // LoadStat reports only 1 of them (num_reqs=1, num_tokens=32K): the
        // unreported grace slot must be retained (64K + 32K = 96K) so a 72K
        // peer on rank 1 wins.
        let w2 = worker(2);
        let _g0a = w2.dp_rank_timestamped_guard_at(0, 32_768, t_dispatch);
        let _g0b = w2.dp_rank_timestamped_guard_at(0, 32_768, t_dispatch);
        let partial = [
            RankLoad {
                rank: 0,
                num_tokens: 32_768,
                num_reqs: 1,
                at: heartbeat,
            },
            RankLoad {
                rank: 1,
                num_tokens: 40_960,
                num_reqs: 1,
                at: heartbeat,
            },
        ];
        // Lower median per_req = 32_768: rank 0 = 32K + 32K + 32K (unreported) = 96K;
        // rank 1 = 40K + 32K = 72K -> rank 1 wins.
        let expected = expected_rank_tokens(&w2, &partial);
        assert_eq!(expected, [(0, 98_304), (1, 73_728)]);
        assert_eq!(
            select_dp_rank(&w2, None, &[], None, &expected, TOKENS),
            Some(1)
        );
        drop((_g0a, _g0b));

        // Mixed-size grace slots (32K then 1K) where the 32K slot is already
        // reported: only the smallest excess charge (1K -> per_req=4K) is added
        // so rank 0 scores 40K and beats a 48K peer (24K across 6 reqs).
        let w_mix = worker(2);
        let _gm_big = w_mix.dp_rank_timestamped_guard_at(0, 32_768, t_dispatch);
        let _gm_small = w_mix.dp_rank_timestamped_guard_at(0, 1_024, t_dispatch);
        let mixed = [
            RankLoad {
                rank: 0,
                num_tokens: 32_768,
                num_reqs: 1,
                at: heartbeat,
            },
            RankLoad {
                rank: 1,
                num_tokens: 24_576,
                num_reqs: 6,
                at: heartbeat,
            },
        ];
        // Median per_req = 4_096: rank 0 = 32K + 4K + 4K = 40K <= rank 1 = 24K + 24K = 48K.
        let expected = expected_rank_tokens(&w_mix, &mixed);
        assert_eq!(expected, [(0, 40_960), (1, 49_152)]);
        assert_eq!(
            select_dp_rank(&w_mix, None, &[], None, &expected, TOKENS),
            Some(0)
        );
    }
    #[test]
    fn short_shared_preamble_does_not_pin_rank_while_deep_continuation_does() {
        let w = worker(4);
        let affinity = AffinityConfig::default(); // min_matched_tokens = Some(1024)
        let _busy = [0, 1, 3].map(|rank| w.dp_rank_guard(rank));

        // 2/32 blocks of 2048 tokens = 128 tokens (< 1024): filtered out, so the
        // busy rank holding the shared preamble does not magnetize new sessions.
        let shallow = filter_prefix_depths(&[(0, 2)], &[], 32, 2_048, &affinity);
        assert!(shallow.is_empty());
        assert_eq!(
            select_dp_rank(&w, None, &shallow, None, &[], LEAST),
            Some(2)
        );

        // 32/40 blocks of 2560 tokens = 2048 tokens (>= 1024): multi-turn
        // continuation still pins to its owning rank.
        let deep = filter_prefix_depths(&[(0, 32)], &[], 40, 2_560, &affinity);
        assert_eq!(deep, [(0, 32)]);
        assert_eq!(select_dp_rank(&w, None, &deep, None, &[], LEAST), Some(0));

        // With min_matched_tokens = 0, even a single-block hit still pins.
        let zero_floor = AffinityConfig {
            cache_affinity_min_matched_tokens: Some(0),
            ..AffinityConfig::default()
        };
        assert_eq!(
            filter_prefix_depths(&[(0, 1)], &[], 32, 2_048, &zero_floor),
            [(0, 1)]
        );
    }

    #[test]
    fn filter_prefix_depths_matches_worker_thresholds_and_media_exemption() {
        let default = AffinityConfig::default();

        // Partial tail-block parity with worker-level cache affinity: 1026 tokens
        // across 17 blocks (block_size = 64) estimates 16/17 -> 965 (< 1024), while
        // 17/17 -> 1026 (>= 1024).
        assert!(filter_prefix_depths(&[(0, 16)], &[], 17, 1_026, &default).is_empty());
        assert_eq!(
            filter_prefix_depths(&[(0, 17)], &[], 17, 1_026, &default),
            [(0, 17)]
        );

        // Ratio floor drops matches above the token floor but below the ratio.
        let with_ratio = AffinityConfig {
            cache_affinity_min_match_ratio: Some(0.5),
            ..default.clone()
        };
        assert!(filter_prefix_depths(&[(0, 20)], &[], 156, 10_000, &with_ratio).is_empty());
        assert_eq!(
            filter_prefix_depths(&[(0, 90)], &[], 94, 6_000, &with_ratio),
            [(0, 90)]
        );

        // Remembered media placements bypass the 1024-token floor (4/5 of 160 = 128)
        // while still respecting min_match_ratio (128 / 160 = 0.8 < 0.9).
        let depths = [(0, 1), (1, 4)];
        assert_eq!(
            filter_prefix_depths(&depths, &[1], 5, 160, &default),
            [(1, 4)]
        );
        let strict_ratio = AffinityConfig {
            cache_affinity_min_match_ratio: Some(0.9),
            ..default
        };
        assert!(filter_prefix_depths(&depths, &[1], 5, 160, &strict_ratio).is_empty());
    }
}
