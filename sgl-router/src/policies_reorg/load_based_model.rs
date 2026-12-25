// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! Online latency modeling and L3 shadow prefix tracking for [`super::load_based`].
//!
//! All millisecond scales are derived from engine telemetry rather than hardcoded
//! model or hardware constants:
//!
//! 1. **Per-worker 30s counter window (`WorkerWindow`)**: tracks monotonic prefill,
//!    L3 prefetch, and decode counters to compute smoothed throughput
//!    (`prefill_tps`, `prefetch_tps`) and `decode_step_ms` (`None` on pure-prefill
//!    PD workers where `total_decode_steps == 0`).
//! 2. **Shared 2-parameter ridge fit (`fit_linear_2d`)**: regresses consecutive
//!    window deltas `busy_ms ≈ floor_ms * d_units + ms_per_tok * d_tokens` with
//!    `1e-4` diagonal regularization for both:
//!    - Prefill (`PrefillFit`): per-step floor + compute slope + average step time.
//!    - L3 prefetch (`PrefetchFit`): per-request setup/RPC floor + transfer slope.
//! 3. **Bounded L3 shadow prefix cache (`L3ShadowCache`)**: tracks 256-token
//!    rolling FNV-1a prefix blocks (namespace-isolated, 2s ready delay, 10m
//!    sliding TTL) so prompts evicted from every GPU's L1 are still priced as
//!    L3 restores while rejected or L3-evicted prefixes expire automatically.
//! 4. **Fleet stabilization (`fleet_median`, `stabilized`)**: blends each worker's
//!    reading as `0.85 * fleet_median + 0.15 * clamp(worker, 0.8x..1.25x)` to
//!    prevent transient single-worker spikes from causing starvation loops.

use std::collections::hash_map::Entry;
use std::collections::{HashMap, VecDeque};
use std::time::{Duration, Instant};

use crate::state::kv_events::CacheNamespace;
use crate::state::load_monitor::engine_reported_load::WorkerTelemetry;

const WINDOW_HORIZON: Duration = Duration::from_secs(30);
const WINDOW_MAX_SAMPLES: usize = 128;

const L3_SHADOW_STRIDE: usize = 256;
const L3_SHADOW_CAPACITY: usize = 262_144;
const L3_SHADOW_READY_DELAY: Duration = Duration::from_secs(2);
const L3_SHADOW_TTL: Duration = Duration::from_secs(600);

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(crate) struct PrefillFit {
    pub step_floor_ms: f64,
    pub ms_per_token: f64,
    pub avg_step_ms: f64,
}

impl PrefillFit {
    pub(crate) fn eval(&self, req_compute: u64) -> Option<f64> {
        let ms = self.step_floor_ms + self.ms_per_token * req_compute as f64;
        (ms.is_finite() && ms >= 0.0).then_some(ms)
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(crate) struct PrefetchFit {
    pub setup_ms: f64,
    pub ms_per_token: f64,
}

impl PrefetchFit {
    pub(crate) fn eval(&self, req_l3: u64) -> Option<f64> {
        let ms = self.setup_ms + self.ms_per_token * req_l3 as f64;
        (ms.is_finite() && ms >= 0.0).then_some(ms)
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct WorkerEstimates {
    pub waiting_prefetch_tokens: u64,
    pub total_prefetch_tokens: u64,
    pub prefill_tps: Option<f64>,
    pub prefetch_tps: Option<f64>,
    pub prefill_fit: Option<PrefillFit>,
    pub prefetch_fit: Option<PrefetchFit>,
    pub decode_step_ms: Option<f64>,
}

fn monotonic_counters(worker: &WorkerTelemetry) -> [u64; 8] {
    let tel = worker.telemetry;
    [
        worker.total_prefill_uncached_tokens,
        worker.total_prefill_busy_us,
        tel.total_prefill_steps,
        tel.total_prefetch_tokens,
        tel.total_prefetch_busy_us,
        tel.total_prefetch_reqs,
        tel.total_decode_steps,
        tel.total_decode_busy_us,
    ]
}

fn solve_2x2(mut a: [[f64; 2]; 2], b: [f64; 2]) -> Option<[f64; 2]> {
    a[0][0] += 1e-4;
    a[1][1] += 1e-4;
    let det = a[0][0] * a[1][1] - a[0][1] * a[1][0];
    if !det.is_finite() || det.abs() < 1e-12 {
        return None;
    }
    let x0 = (b[0] * a[1][1] - a[0][1] * b[1]) / det;
    let x1 = (a[0][0] * b[1] - b[0] * a[1][0]) / det;
    (x0.is_finite() && x1.is_finite()).then_some([x0, x1])
}

fn delta_rate(old_n: u64, cur_n: u64, old_us: u64, cur_us: u64, scale: f64) -> Option<f64> {
    if cur_n <= old_n || cur_us <= old_us {
        return None;
    }
    let rate = scale * (cur_n - old_n) as f64 / (cur_us - old_us) as f64;
    (rate.is_finite() && rate > 0.0).then_some(rate)
}

/// Per-worker 30-second sliding window of monotonic telemetry counters.
#[derive(Debug, Clone, Default)]
pub(crate) struct WorkerWindow {
    samples: VecDeque<(Instant, WorkerTelemetry)>,
    last: WorkerEstimates,
}

impl WorkerWindow {
    pub(crate) fn record(&mut self, at: Instant, cur: WorkerTelemetry) -> WorkerEstimates {
        self.last.waiting_prefetch_tokens = cur.telemetry.num_waiting_prefetch_tokens;
        self.last.total_prefetch_tokens = cur.telemetry.total_prefetch_tokens;
        if cur.telemetry.total_decode_steps == 0 {
            self.last.decode_step_ms = None;
        }
        let cur_counters = monotonic_counters(&cur);
        if let Some(&(_, prev)) = self.samples.back() {
            let prev_counters = monotonic_counters(&prev);
            if cur_counters.iter().zip(prev_counters).any(|(&c, p)| c < p) {
                self.samples.clear();
                self.last = WorkerEstimates {
                    waiting_prefetch_tokens: cur.telemetry.num_waiting_prefetch_tokens,
                    total_prefetch_tokens: cur.telemetry.total_prefetch_tokens,
                    ..Default::default()
                };
                self.samples.push_back((at, cur));
                return self.last;
            }
            if cur_counters == prev_counters {
                return self.last;
            }
        }
        self.samples.push_back((at, cur));
        while self.samples.len() > 2
            && (self.samples.len() > WINDOW_MAX_SAMPLES
                || self
                    .samples
                    .front()
                    .is_some_and(|&(t, _)| at.saturating_duration_since(t) > WINDOW_HORIZON))
        {
            self.samples.pop_front();
        }
        let old = self.samples.front().expect("window is non-empty").1;
        let (old_tel, cur_tel) = (old.telemetry, cur.telemetry);
        let ranks = cur.rank_count.max(1) as f64;
        if let Some(rate) = delta_rate(
            old.total_prefill_uncached_tokens,
            cur.total_prefill_uncached_tokens,
            old.total_prefill_busy_us,
            cur.total_prefill_busy_us,
            ranks * 1e6,
        ) {
            self.last.prefill_tps = Some(rate);
        }
        if let Some(rate) = delta_rate(
            old_tel.total_prefetch_tokens,
            cur_tel.total_prefetch_tokens,
            old_tel.total_prefetch_busy_us,
            cur_tel.total_prefetch_busy_us,
            ranks * 1e6,
        ) {
            self.last.prefetch_tps = Some(rate);
        }
        if let Some(steps_per_s) = delta_rate(
            old_tel.total_decode_steps,
            cur_tel.total_decode_steps,
            old_tel.total_decode_busy_us,
            cur_tel.total_decode_busy_us,
            1e6,
        ) {
            self.last.decode_step_ms = Some(1_000.0 / steps_per_s);
        }
        if let Some((step_floor_ms, ms_per_token, avg_step_ms)) = self.fit_linear_2d(
            |w| {
                (
                    w.telemetry.total_prefill_steps,
                    w.total_prefill_uncached_tokens,
                    w.total_prefill_busy_us,
                )
            },
            4,
            0.85,
            0.35,
        ) {
            self.last.prefill_fit = Some(PrefillFit {
                step_floor_ms,
                ms_per_token,
                avg_step_ms,
            });
        }
        if let Some((setup_ms, ms_per_token, _)) = self.fit_linear_2d(
            |w| {
                (
                    w.telemetry.total_prefetch_reqs,
                    w.telemetry.total_prefetch_tokens,
                    w.telemetry.total_prefetch_busy_us,
                )
            },
            3,
            0.80,
            0.0,
        ) {
            self.last.prefetch_fit = Some(PrefetchFit {
                setup_ms,
                ms_per_token,
            });
        }
        self.last
    }

    /// Fits `busy_ms ≈ floor_ms * d_units + ms_per_tok * d_tokens` across consecutive
    /// window deltas, returning `(floor_ms, ms_per_tok, avg_unit_ms)`.
    fn fit_linear_2d(
        &self,
        extract: impl Fn(&WorkerTelemetry) -> (u64, u64, u64),
        min_deltas: usize,
        max_floor_ratio: f64,
        fallback_floor_ratio: f64,
    ) -> Option<(f64, f64, f64)> {
        let (old_u, old_t, old_us) = extract(&self.samples.front()?.1);
        let (cur_u, cur_t, cur_us) = extract(&self.samples.back()?.1);
        if cur_u <= old_u || cur_t <= old_t || cur_us <= old_us {
            return None;
        }
        let d_units = (cur_u - old_u) as f64;
        let d_tokens = (cur_t - old_t) as f64;
        let d_busy_ms = (cur_us - old_us) as f64 / 1e3;
        let avg_unit_ms = d_busy_ms / d_units;
        let mut a = [[0.0; 2]; 2];
        let mut b = [0.0; 2];
        let mut num_deltas = 0usize;
        for (&(_, p0), &(_, p1)) in self.samples.iter().zip(self.samples.iter().skip(1)) {
            let ((u0, t0, us0), (u1, t1, us1)) = (extract(&p0), extract(&p1));
            if u1 <= u0 || t1 <= t0 || us1 <= us0 {
                continue;
            }
            let x0 = (u1 - u0) as f64;
            let x1 = (t1 - t0) as f64 / 1e3;
            let y = (us1 - us0) as f64 / 1e3;
            a[0][0] += x0 * x0;
            a[0][1] += x0 * x1;
            a[1][0] += x1 * x0;
            a[1][1] += x1 * x1;
            b[0] += x0 * y;
            b[1] += x1 * y;
            num_deltas += 1;
        }
        let (floor_ms, ms_per_tok) = (num_deltas >= min_deltas)
            .then(|| solve_2x2(a, b))
            .flatten()
            .filter(|[w0, w1]| *w0 >= 0.0 && *w1 > 0.0 && *w0 <= max_floor_ratio * avg_unit_ms)
            .map(|[w0, w1]| (w0, w1 / 1e3))
            .unwrap_or_else(|| {
                let floor = fallback_floor_ratio * avg_unit_ms;
                let rem = (d_busy_ms - floor * d_units).max(0.1 * d_busy_ms);
                (floor, rem / d_tokens)
            });
        Some((floor_ms, ms_per_tok, avg_unit_ms))
    }
}

#[derive(Debug, Clone, Copy)]
struct ShadowEntry {
    ready: Instant,
    expires: Instant,
}

/// Bounded rolling-hash cache tracking prefixes dispatched to an L3-enabled fleet.
/// Entries become eligible after `L3_SHADOW_READY_DELAY` and expire after
/// `L3_SHADOW_TTL` (refreshed on lookup/re-record) so rejected requests and
/// L3-evicted blocks do not persist indefinitely.
#[derive(Debug, Default)]
pub(crate) struct L3ShadowCache {
    entries: HashMap<u64, ShadowEntry>,
    order: VecDeque<u64>,
}

impl L3ShadowCache {
    fn mix(mut h: u64, vals: impl IntoIterator<Item = u64>) -> u64 {
        for v in vals {
            h = (h ^ v).wrapping_mul(0x0000_0100_0000_01b3);
        }
        h
    }

    fn seed(ns: &CacheNamespace) -> Option<u64> {
        if ns.ambiguous {
            return None;
        }
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for (tag, s) in [
            (1u64, ns.cache_salt.as_deref()),
            (2, ns.lora_name.as_deref()),
        ] {
            if let Some(s) = s {
                h = Self::mix(h, std::iter::once(tag).chain(s.bytes().map(u64::from)));
            }
        }
        Some(h)
    }

    fn prune_expired(&mut self, now: Instant) {
        while let Some(&oldest) = self.order.front() {
            if self.entries.get(&oldest).is_some_and(|e| now > e.expires) {
                self.order.pop_front();
                self.entries.remove(&oldest);
            } else {
                break;
            }
        }
    }

    pub(crate) fn lookup(&mut self, token_ids: &[u32], ns: &CacheNamespace, now: Instant) -> u64 {
        let Some(mut h) = Self::seed(ns) else {
            return 0;
        };
        let mut matched = 0u64;
        for chunk in token_ids.chunks_exact(L3_SHADOW_STRIDE) {
            h = Self::mix(h, chunk.iter().map(|&t| u64::from(t)));
            if let Some(entry) = self.entries.get_mut(&h) {
                if now >= entry.ready && now <= entry.expires {
                    entry.expires = now + L3_SHADOW_TTL;
                    matched += L3_SHADOW_STRIDE as u64;
                    continue;
                }
            }
            break;
        }
        matched
    }

    pub(crate) fn record(&mut self, token_ids: &[u32], ns: &CacheNamespace, now: Instant) {
        let Some(mut h) = Self::seed(ns) else {
            return;
        };
        self.prune_expired(now);
        let ready = now + L3_SHADOW_READY_DELAY;
        let expires = now + L3_SHADOW_TTL;
        for chunk in token_ids.chunks_exact(L3_SHADOW_STRIDE) {
            h = Self::mix(h, chunk.iter().map(|&t| u64::from(t)));
            match self.entries.entry(h) {
                Entry::Occupied(mut entry) => {
                    let cur = entry.get_mut();
                    if now > cur.expires {
                        cur.ready = ready;
                    }
                    cur.expires = expires;
                }
                Entry::Vacant(entry) => {
                    entry.insert(ShadowEntry { ready, expires });
                    self.order.push_back(h);
                    while self.entries.len() > L3_SHADOW_CAPACITY {
                        if let Some(oldest) = self.order.pop_front() {
                            self.entries.remove(&oldest);
                        } else {
                            break;
                        }
                    }
                }
            }
        }
    }
}

pub(crate) fn stabilized(worker_val: Option<f64>, fleet_median: f64, floor: f64) -> f64 {
    let fleet = fleet_median.max(floor);
    if fleet <= 0.0 {
        return 0.0;
    }
    match worker_val {
        Some(v) if v.is_finite() && v >= floor => {
            0.85 * fleet + 0.15 * v.clamp(0.80 * fleet, 1.25 * fleet)
        }
        _ => fleet,
    }
}

pub(crate) fn fleet_median<T>(
    items: &[T],
    min: Option<f64>,
    extract: impl Fn(&T) -> Option<f64>,
) -> Option<f64> {
    let mut vals: Vec<f64> = items
        .iter()
        .filter_map(extract)
        .filter(|v| v.is_finite() && min.map_or(*v > 0.0, |m| *v >= m))
        .collect();
    (!vals.is_empty()).then(|| {
        vals.sort_by(f64::total_cmp);
        vals[vals.len() / 2]
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::load_monitor::engine_reported_load::{decode_load_stat, RankTelemetry};

    fn run_series(
        rows: &[(u64, u64)],
        floor: f64,
        ms_tok: f64,
        dec: Option<f64>,
    ) -> WorkerEstimates {
        let t0 = Instant::now() - Duration::from_secs(15);
        let mut win = WorkerWindow::default();
        win.record(
            t0,
            WorkerTelemetry {
                rank_count: 1,
                captured_at: t0,
                total_prefill_uncached_tokens: 0,
                total_prefill_busy_us: 0,
                telemetry: RankTelemetry::default(),
            },
        );
        let (mut steps, mut toks, mut pf_us) = (0u64, 0u64, 0u64);
        let (mut dec_steps, mut dec_us) = (0u64, 0u64);
        let (mut l3_reqs, mut l3_toks, mut l3_us) = (0u64, 0u64, 0u64);
        let mut est = WorkerEstimates::default();
        for (i, &(step, dt)) in rows.iter().enumerate() {
            steps += step;
            toks += dt;
            pf_us += ((floor * step as f64 + ms_tok * dt as f64) * 1e3).round() as u64;
            if let Some(d) = dec {
                dec_steps += 10;
                dec_us += (10_000.0 * d) as u64;
            }
            l3_reqs += 1;
            l3_toks += (i as u64 + 1) * 10_000;
            l3_us += 5_000 + (i as u64 + 1) * 2_000;
            let at = t0 + Duration::from_secs(i as u64 + 1);
            est = win.record(
                at,
                WorkerTelemetry {
                    rank_count: 1,
                    captured_at: at,
                    total_prefill_uncached_tokens: toks,
                    total_prefill_busy_us: pf_us,
                    telemetry: RankTelemetry {
                        total_prefill_steps: steps,
                        total_decode_steps: dec_steps,
                        total_decode_busy_us: dec_us,
                        total_prefetch_reqs: l3_reqs,
                        total_prefetch_tokens: l3_toks,
                        total_prefetch_busy_us: l3_us,
                        ..Default::default()
                    },
                },
            );
        }
        est
    }

    #[test]
    fn wire_decode_adaptive_fits_and_shadow_cache() {
        let mut buf = Vec::new();
        rmp::encode::write_array_len(&mut buf, 18).unwrap();
        rmp::encode::write_str(&mut buf, "LoadStat").unwrap();
        for v in [2, 1, 100, 10_000] {
            rmp::encode::write_u64(&mut buf, v).unwrap();
        }
        rmp::encode::write_nil(&mut buf).unwrap();
        for v in [
            500, 600, 16, 20_000, 1_000_000, 4096, 100_000, 800_000, 50, 400, 4_800_000, 12,
        ] {
            rmp::encode::write_u64(&mut buf, v).unwrap();
        }
        let tel = decode_load_stat(&buf).unwrap().telemetry.unwrap();
        assert_eq!(
            (
                tel.num_waiting_prefetch_tokens,
                tel.total_prefill_steps,
                tel.total_prefetch_reqs,
            ),
            (4096, 50, 12)
        );

        let unified = run_series(
            &[
                (1, 2_000),
                (2, 6_000),
                (1, 1_000),
                (3, 12_000),
                (2, 8_000),
                (1, 4_000),
            ],
            25.0,
            0.04,
            Some(8.0),
        );
        let pf = unified.prefill_fit.unwrap();
        assert!((pf.step_floor_ms - 25.0).abs() < 1.0);
        assert!((pf.ms_per_token - 0.04).abs() < 0.002);
        assert!((unified.decode_step_ms.unwrap() - 8.0).abs() < 0.1);
        assert!((unified.prefetch_fit.unwrap().setup_ms - 5.0).abs() < 1.0);

        let pd = run_series(
            &[
                (1, 1_000),
                (2, 4_000),
                (1, 8_000),
                (2, 3_000),
                (1, 6_000),
                (3, 12_000),
            ],
            90.0,
            0.045,
            None,
        );
        assert_eq!(pd.decode_step_ms, None);
        assert!((pd.prefill_fit.unwrap().eval(20_000).unwrap() - 990.0).abs() < 10.0);

        let mut shadow = L3ShadowCache::default();
        let toks: Vec<u32> = (0..1024).collect();
        let t0 = Instant::now();
        shadow.record(&toks, CacheNamespace::NONE, t0);
        assert_eq!(shadow.lookup(&toks, CacheNamespace::NONE, t0), 0);
        let t1 = t0 + L3_SHADOW_READY_DELAY + Duration::from_millis(10);
        assert_eq!(shadow.lookup(&toks, CacheNamespace::NONE, t1), 1024);
        let other = CacheNamespace {
            cache_salt: Some("b".into()),
            lora_name: None,
            ambiguous: false,
        };
        assert_eq!(shadow.lookup(&toks, &other, t1), 0);
        // Active lookup refreshes sliding TTL; idle past L3_SHADOW_TTL expires.
        let t2 = t1 + L3_SHADOW_TTL - Duration::from_secs(1);
        assert_eq!(shadow.lookup(&toks, CacheNamespace::NONE, t2), 1024);
        let t3 = t2 + L3_SHADOW_TTL + Duration::from_secs(1);
        assert_eq!(shadow.lookup(&toks, CacheNamespace::NONE, t3), 0);
        // Expired entries are pruned on subsequent record calls.
        let fresh_toks: Vec<u32> = (2000..2512).collect();
        shadow.record(&fresh_toks, CacheNamespace::NONE, t3);
        assert_eq!(shadow.entries.len(), 2);
        assert_eq!(shadow.order.len(), 2);
        assert!((19_000.0..=20_000.0).contains(&stabilized(Some(4_000.0), 20_000.0, 1.0)));
    }
}
