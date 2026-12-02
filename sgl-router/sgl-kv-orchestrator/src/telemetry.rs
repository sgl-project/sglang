//! Tool wait-time quantile tracking and worker transfer-rate estimation.
use crate::{client::CapacitySnapshot, config::PolicyConfig};
use std::collections::{BTreeMap, VecDeque};

const MAX_TOOLS: usize = 64;
const MAX_SAMPLES: usize = 64;
const LOW_PRESSURE_RHO: f64 = 0.5;
const HIGH_PRESSURE_RHO: f64 = 2.0;
const LOW_QUANTILE_SCALE: f64 = 0.3;
const HIGH_QUANTILE_DELTA: f64 = 0.15;

struct ToolBucket {
    samples_ms: VecDeque<u64>,
    last_touch: u64,
}

pub(crate) struct ToolDurationTracker {
    default_wait_ms: u64,
    quantile: f64,
    seq: u64,
    tools: BTreeMap<String, ToolBucket>,
    global: VecDeque<u64>,
}

impl ToolDurationTracker {
    pub fn new(config: &PolicyConfig) -> Self {
        Self {
            default_wait_ms: config.default_wait_ms,
            quantile: config.wait_quantile,
            seq: 0,
            tools: BTreeMap::new(),
            global: VecDeque::with_capacity(MAX_SAMPLES),
        }
    }

    pub fn record(&mut self, tool_name: Option<&str>, duration_ms: u64) {
        if duration_ms == 0 {
            return;
        }
        Self::push(&mut self.global, duration_ms);
        let Some(name) = tool_name.filter(|s| !s.is_empty()) else {
            return;
        };
        self.seq += 1;
        if !self.tools.contains_key(name) && self.tools.len() >= MAX_TOOLS {
            if let Some(oldest) = self
                .tools
                .iter()
                .min_by_key(|(_, b)| b.last_touch)
                .map(|(k, _)| k.clone())
            {
                self.tools.remove(&oldest);
            }
        }
        let bucket = self.tools.entry(name.into()).or_insert_with(|| ToolBucket {
            samples_ms: VecDeque::with_capacity(MAX_SAMPLES),
            last_touch: self.seq,
        });
        bucket.last_touch = self.seq;
        Self::push(&mut bucket.samples_ms, duration_ms);
    }

    /// Maps L2 pressure ratio (working-set demand / host capacity) to an
    /// effective quantile reflecting asymmetric early-hold vs. late-stall costs:
    /// low pressure prefetches early; heavy pressure tightens toward JIT.
    pub fn effective_quantile(&self, pressure: Option<f64>) -> f64 {
        let base = self.quantile.clamp(0.05, 0.95);
        let Some(rho) = pressure.filter(|r| r.is_finite() && *r >= 0.0) else {
            return base;
        };
        let low = (base * LOW_QUANTILE_SCALE).clamp(0.10, base);
        let high = (base + HIGH_QUANTILE_DELTA).clamp(base, 0.70);
        if rho <= LOW_PRESSURE_RHO {
            low
        } else if rho <= 1.0 {
            low + (base - low) * ((rho - LOW_PRESSURE_RHO) / (1.0 - LOW_PRESSURE_RHO))
        } else if rho <= HIGH_PRESSURE_RHO {
            base + (high - base) * ((rho - 1.0) / (HIGH_PRESSURE_RHO - 1.0))
        } else {
            high
        }
    }

    pub fn predict_remaining_ms(
        &self,
        tool_name: Option<&str>,
        explicit_wait_ms: Option<u64>,
        elapsed_ms: u64,
        pressure: Option<f64>,
    ) -> u64 {
        if let Some(expected) = explicit_wait_ms {
            return expected.saturating_sub(elapsed_ms);
        }
        let q = self.effective_quantile(pressure);
        if let Some(name) = tool_name.filter(|s| !s.is_empty()) {
            if let Some(bucket) = self.tools.get(name) {
                if let Some(rem) = Self::conditional_quantile(&bucket.samples_ms, elapsed_ms, q) {
                    return rem;
                }
                // Known tool exceeded all historical samples: stay imminent rather
                // than jumping back up to `default_wait_ms`.
                return (elapsed_ms / 4).clamp(50, 250);
            }
            // Unseen named tool: avoid falling back to survivorship-biased `global`
            // (fast tools finish first and would cause slow tools to prefetch too early).
            return if elapsed_ms < self.default_wait_ms {
                self.default_wait_ms - elapsed_ms
            } else {
                (elapsed_ms / 2).max(100)
            };
        }
        if let Some(rem) = Self::conditional_quantile(&self.global, elapsed_ms, q) {
            return rem;
        }
        if elapsed_ms < self.default_wait_ms {
            self.default_wait_ms - elapsed_ms
        } else {
            (elapsed_ms / 2).max(100)
        }
    }

    fn conditional_quantile(samples: &VecDeque<u64>, elapsed_ms: u64, q: f64) -> Option<u64> {
        let mut residuals: Vec<u64> = samples
            .iter()
            .copied()
            .filter(|&d| d > elapsed_ms)
            .map(|d| d - elapsed_ms)
            .collect();
        if residuals.is_empty() {
            return None;
        }
        residuals.sort_unstable();
        let idx = ((residuals.len() - 1) as f64 * q).round() as usize;
        Some(residuals[idx.min(residuals.len() - 1)])
    }

    fn push(buf: &mut VecDeque<u64>, value: u64) {
        if buf.len() >= MAX_SAMPLES {
            buf.pop_front();
        }
        buf.push_back(value);
    }
}

struct WorkerPerf {
    epoch: String,
    ewma_prefetch_tok_per_s: f64,
    ewma_queue_ms: f64,
    last_loaded_tokens: Option<u64>,
    last_restore_seconds: Option<f64>,
    last_queue_seconds: Option<f64>,
    last_jobs_started: Option<u64>,
    latest_capacity: Option<CapacitySnapshot>,
}

pub(crate) struct WorkerRateTracker {
    initial_prefetch_tok_per_s: f64,
    l2_loadback_tok_per_s: f64,
    prefetch_overhead_ms: u64,
    demote_overhead_ms: u64,
    use_hold_floor_ms: u64,
    workers: BTreeMap<String, WorkerPerf>,
}

impl WorkerRateTracker {
    pub fn new(config: &PolicyConfig) -> Self {
        Self {
            initial_prefetch_tok_per_s: config.initial_prefetch_tokens_per_sec as f64,
            l2_loadback_tok_per_s: config.l2_loadback_tokens_per_sec as f64,
            prefetch_overhead_ms: config.prefetch_overhead_ms,
            demote_overhead_ms: config.demote_overhead_ms,
            use_hold_floor_ms: config.use_hold_floor_ms,
            workers: BTreeMap::new(),
        }
    }

    fn entry_mut(&mut self, worker: &str, epoch: &str) -> &mut WorkerPerf {
        let init = self.initial_prefetch_tok_per_s;
        let entry = self
            .workers
            .entry(worker.into())
            .or_insert_with(|| WorkerPerf {
                epoch: epoch.into(),
                ewma_prefetch_tok_per_s: init,
                ewma_queue_ms: 0.0,
                last_loaded_tokens: None,
                last_restore_seconds: None,
                last_queue_seconds: None,
                last_jobs_started: None,
                latest_capacity: None,
            });
        if entry.epoch != epoch {
            entry.epoch = epoch.into();
            entry.last_loaded_tokens = None;
            entry.last_restore_seconds = None;
            entry.last_queue_seconds = None;
            entry.last_jobs_started = None;
            entry.latest_capacity = None;
        }
        entry
    }

    pub fn observe_capacity(&mut self, worker: &str, epoch: &str, snapshot: CapacitySnapshot) {
        let perf = self.entry_mut(worker, epoch);
        if let (Some(cur_tok), Some(cur_sec)) = (
            snapshot.cumulative_loaded_tokens,
            snapshot.cumulative_restore_seconds,
        ) {
            if let (Some(prev_tok), Some(prev_sec)) =
                (perf.last_loaded_tokens, perf.last_restore_seconds)
            {
                let d_tok = cur_tok.saturating_sub(prev_tok);
                let d_sec = cur_sec - prev_sec;
                if d_tok > 0 && d_sec > 1e-4 {
                    let rate = d_tok as f64 / d_sec;
                    perf.ewma_prefetch_tok_per_s = 0.7 * perf.ewma_prefetch_tok_per_s + 0.3 * rate;
                }
            }
            perf.last_loaded_tokens = Some(cur_tok);
            perf.last_restore_seconds = Some(cur_sec);
        }
        let d_starts = match (snapshot.cumulative_jobs_started, perf.last_jobs_started) {
            (Some(cur), Some(prev)) => cur.saturating_sub(prev).max(1),
            _ => 1,
        };
        if let Some(cur_starts) = snapshot.cumulative_jobs_started {
            perf.last_jobs_started = Some(cur_starts);
        }
        if let Some(cur_q) = snapshot.cumulative_queue_seconds {
            if let Some(prev_q) = perf.last_queue_seconds {
                let dq_ms = (cur_q - prev_q).max(0.0) * 1000.0 / d_starts as f64;
                if dq_ms > 0.0 {
                    perf.ewma_queue_ms = 0.7 * perf.ewma_queue_ms + 0.3 * dq_ms;
                }
            }
            perf.last_queue_seconds = Some(cur_q);
        }
        perf.latest_capacity = Some(snapshot);
    }

    pub fn observe_job_load(
        &mut self,
        worker: &str,
        epoch: &str,
        missing_tokens: u64,
        elapsed_ms: u64,
    ) {
        let overhead_ms = self.prefetch_overhead_ms;
        let perf = self.entry_mut(worker, epoch);
        if perf.last_loaded_tokens.is_some() || missing_tokens == 0 || elapsed_ms == 0 {
            return;
        }
        let net_ms = elapsed_ms.saturating_sub(overhead_ms / 2).max(1);
        let rate = missing_tokens as f64 * 1000.0 / net_ms as f64;
        perf.ewma_prefetch_tok_per_s = 0.7 * perf.ewma_prefetch_tok_per_s + 0.3 * rate;
    }

    pub fn latest_capacity(&self, worker: &str, epoch: &str) -> Option<&CapacitySnapshot> {
        self.workers
            .get(worker)
            .filter(|w| w.epoch == epoch)
            .and_then(|w| w.latest_capacity.as_ref())
    }

    pub fn prefetch_rate(&self, worker: &str) -> f64 {
        self.workers
            .get(worker)
            .map_or(self.initial_prefetch_tok_per_s, |w| {
                w.ewma_prefetch_tok_per_s
            })
    }

    pub fn estimate_prefetch_ms(&self, worker: &str, missing_tokens: u64) -> u64 {
        if missing_tokens == 0 {
            return 0;
        }
        let (rate, queue_ms) = self
            .workers
            .get(worker)
            .map_or((self.initial_prefetch_tok_per_s, 0.0), |w| {
                (w.ewma_prefetch_tok_per_s, w.ewma_queue_ms)
            });
        let io_ms = (missing_tokens as f64 * 1000.0 / rate).ceil() as u64;
        self.prefetch_overhead_ms + queue_ms.round() as u64 + io_ms.max(1)
    }

    pub fn estimate_use_ms(&self, total_tokens: u64) -> u64 {
        if total_tokens == 0 {
            return self.use_hold_floor_ms;
        }
        self.use_hold_floor_ms
            + (total_tokens as f64 * 1000.0 / self.l2_loadback_tok_per_s).ceil() as u64
    }

    pub fn estimate_demote_ms(&self, worker: &str, reclaim_tokens: u64, preserved: bool) -> u64 {
        if reclaim_tokens == 0 {
            return 0;
        }
        if preserved {
            return self.demote_overhead_ms;
        }
        self.demote_overhead_ms
            + (reclaim_tokens as f64 * 1000.0 / self.prefetch_rate(worker)).ceil() as u64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_policy() -> PolicyConfig {
        PolicyConfig {
            default_wait_ms: 4_000,
            initial_prefetch_tokens_per_sec: 10_000,
            l2_loadback_tokens_per_sec: 100_000,
            prefetch_overhead_ms: 10,
            demote_overhead_ms: 20,
            use_hold_floor_ms: 15,
            ..Default::default()
        }
    }

    #[test]
    fn conditional_quantile_shifts_upward_on_bimodal_tool_waits() {
        let mut tracker = ToolDurationTracker::new(&test_policy());
        for _ in 0..5 {
            tracker.record(Some("cargo_test"), 400);
        }
        for _ in 0..5 {
            tracker.record(Some("cargo_test"), 10_000);
        }
        assert!(tracker.predict_remaining_ms(Some("cargo_test"), None, 0, None) <= 10_000);
        assert_eq!(
            tracker.predict_remaining_ms(Some("cargo_test"), None, 1_000, None),
            9_000
        );
    }

    #[test]
    fn pressure_adaptive_quantile_and_unseen_tool_isolation() {
        let mut tracker = ToolDurationTracker::new(&test_policy());
        for d in [2_000, 4_000, 6_000, 8_000, 10_000] {
            tracker.record(Some("variable_tool"), d);
        }
        let low_p = tracker.predict_remaining_ms(Some("variable_tool"), None, 0, Some(0.2));
        let nom_p = tracker.predict_remaining_ms(Some("variable_tool"), None, 0, Some(1.0));
        let high_p = tracker.predict_remaining_ms(Some("variable_tool"), None, 0, Some(2.5));
        assert!(
            low_p < nom_p && nom_p < high_p,
            "{low_p} < {nom_p} < {high_p}"
        );

        // Overdue known tool stays imminent instead of jumping up to default_wait_ms.
        let mut fast = ToolDurationTracker::new(&test_policy());
        fast.record(Some("fast"), 300);
        assert!(fast.predict_remaining_ms(Some("fast"), None, 400, Some(1.0)) <= 250);
        // Unseen named tool uses default_wait_ms rather than survivorship-biased `fast` global.
        assert_eq!(
            fast.predict_remaining_ms(Some("slow_unseen"), None, 0, Some(1.0)),
            4_000
        );
    }

    #[test]
    fn capacity_deltas_ignore_zero_load_prefix_hits() {
        let mut rates = WorkerRateTracker::new(&test_policy());
        rates.observe_capacity(
            "http://w1",
            "ep1",
            CapacitySnapshot {
                cumulative_loaded_tokens: Some(1_000),
                cumulative_restore_seconds: Some(0.1),
                ..Default::default()
            },
        );
        assert_eq!(rates.prefetch_rate("http://w1"), 10_000.0);

        rates.observe_capacity(
            "http://w1",
            "ep1",
            CapacitySnapshot {
                cumulative_loaded_tokens: Some(21_000),
                cumulative_restore_seconds: Some(1.1),
                ..Default::default()
            },
        );
        let updated = rates.prefetch_rate("http://w1");
        assert!((updated - 13_000.0).abs() < 1e-6);

        rates.observe_capacity(
            "http://w1",
            "ep1",
            CapacitySnapshot {
                cumulative_loaded_tokens: Some(21_000),
                cumulative_restore_seconds: Some(1.1),
                ..Default::default()
            },
        );
        assert!((rates.prefetch_rate("http://w1") - updated).abs() < 1e-6);
    }
}
