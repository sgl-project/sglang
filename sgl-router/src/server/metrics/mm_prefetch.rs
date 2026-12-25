// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

use super::{escape_label, render_histogram, Histogram, MetricsRegistry};
use parking_lot::Mutex;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};

const DURATION_BUCKETS: &[f64] = &[
    0.001, 0.005, 0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 20.0, 40.0, 80.0,
];

const ATTEMPT_BUCKETS: &[f64] = &[
    0.01, 0.025, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0, 20.0, 40.0,
];

#[derive(Debug, Clone, Copy)]
pub enum MmPrefetchOutcome {
    Ok,
    CacheHit,
    Failed,
    Blocked,
}

impl MmPrefetchOutcome {
    fn as_str(self) -> &'static str {
        match self {
            Self::Ok => "ok",
            Self::CacheHit => "cache_hit",
            Self::Failed => "failed",
            Self::Blocked => "blocked",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MmPrefetchAttempt {
    First,
    Retry,
}

impl MmPrefetchAttempt {
    fn as_str(self) -> &'static str {
        match self {
            Self::First => "first",
            Self::Retry => "retry",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MmPrefetchAttemptResult {
    Ok,
    Retryable,
    Fatal,
}

impl MmPrefetchAttemptResult {
    fn as_str(self) -> &'static str {
        match self {
            Self::Ok => "ok",
            Self::Retryable => "retryable",
            Self::Fatal => "fatal",
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MmPrefetchCacheStats {
    pub bytes: u64,
    pub entries: u64,
    pub evicted_capacity: u64,
    pub evicted_expired: u64,
}

#[derive(Debug, Default)]
pub(super) struct MmPrefetchMetrics {
    outcomes: Mutex<HashMap<&'static str, u64>>,
    bytes: AtomicU64,
    duration: Mutex<HashMap<String, Histogram>>,
    attempts: Mutex<HashMap<(MmPrefetchAttempt, MmPrefetchAttemptResult), Histogram>>,
    dials: Mutex<HashMap<&'static str, u64>>,
    cache: Mutex<MmPrefetchCacheStats>,
}

impl MetricsRegistry {
    pub fn record_mm_prefetch(&self, outcome: MmPrefetchOutcome) {
        *self
            .mm_prefetch
            .outcomes
            .lock()
            .entry(outcome.as_str())
            .or_default() += 1;
    }

    pub fn add_mm_prefetch_bytes(&self, bytes: u64) {
        self.mm_prefetch.bytes.fetch_add(bytes, Ordering::Relaxed);
    }

    pub fn observe_mm_prefetch_duration(&self, model_id: &str, seconds: f64) {
        if !seconds.is_finite() {
            return;
        }
        self.mm_prefetch
            .duration
            .lock()
            .entry(model_id.to_owned())
            .or_insert_with(|| Histogram::new(DURATION_BUCKETS))
            .observe(seconds);
    }

    pub fn observe_mm_prefetch_attempt(
        &self,
        attempt: MmPrefetchAttempt,
        result: MmPrefetchAttemptResult,
        seconds: f64,
    ) {
        if !seconds.is_finite() {
            return;
        }
        self.mm_prefetch
            .attempts
            .lock()
            .entry((attempt, result))
            .or_insert_with(|| Histogram::new(ATTEMPT_BUCKETS))
            .observe(seconds);
    }

    pub fn record_mm_prefetch_dial(&self, client: &'static str) {
        *self.mm_prefetch.dials.lock().entry(client).or_default() += 1;
    }

    pub fn set_mm_prefetch_cache(&self, stats: MmPrefetchCacheStats) {
        *self.mm_prefetch.cache.lock() = stats;
    }
}

impl MmPrefetchMetrics {
    pub(super) fn render(&self, out: &mut String) {
        out.push_str(
            "# HELP sgl_router_mm_prefetch_total Router image prefetch outcomes, one per http(s) image (ok, cache_hit, failed, blocked; failed and blocked answer the request 400).\n",
        );
        out.push_str("# TYPE sgl_router_mm_prefetch_total counter\n");
        render_counters(
            out,
            "sgl_router_mm_prefetch_total",
            "outcome",
            &self.outcomes,
        );

        out.push_str(
            "# HELP sgl_router_mm_prefetch_bytes_total Raw image bytes the router image prefetch downloaded (cache hits excluded).\n",
        );
        out.push_str("# TYPE sgl_router_mm_prefetch_bytes_total counter\n");
        out.push_str(&format!(
            "sgl_router_mm_prefetch_bytes_total {}\n",
            self.bytes.load(Ordering::Relaxed)
        ));

        out.push_str(
            "# HELP sgl_router_mm_prefetch_duration_seconds Per-request router image prefetch phase in seconds (cache lookups, downloads, retries); adds to TTFT.\n",
        );
        out.push_str("# TYPE sgl_router_mm_prefetch_duration_seconds histogram\n");
        let guard = self.duration.lock();
        let mut models: Vec<&String> = guard.keys().collect();
        models.sort();
        for model_id in models {
            let labels = format!("model_id=\"{}\"", escape_label(model_id));
            render_histogram(
                out,
                "sgl_router_mm_prefetch_duration_seconds",
                &labels,
                &guard[model_id],
            );
        }
        drop(guard);

        out.push_str(
            "# HELP sgl_router_mm_prefetch_attempt_duration_seconds One download attempt of one image in seconds; attempt=first may reuse a pooled connection, attempt=retry always dials a new one.\n",
        );
        out.push_str("# TYPE sgl_router_mm_prefetch_attempt_duration_seconds histogram\n");
        let guard = self.attempts.lock();
        let mut keys: Vec<_> = guard.keys().copied().collect();
        keys.sort_by_key(|(attempt, result)| (attempt.as_str(), result.as_str()));
        for key in keys {
            let labels = format!(
                "attempt=\"{}\",result=\"{}\"",
                key.0.as_str(),
                key.1.as_str()
            );
            render_histogram(
                out,
                "sgl_router_mm_prefetch_attempt_duration_seconds",
                &labels,
                &guard[&key],
            );
        }
        drop(guard);

        out.push_str(
            "# HELP sgl_router_mm_prefetch_dials_total New connections the router image prefetch dialed (client=pooled for first attempts, client=fresh for retries).\n",
        );
        out.push_str("# TYPE sgl_router_mm_prefetch_dials_total counter\n");
        render_counters(
            out,
            "sgl_router_mm_prefetch_dials_total",
            "client",
            &self.dials,
        );

        let cache = *self.cache.lock();
        out.push_str(
            "# HELP sgl_router_mm_prefetch_cache_bytes Bytes held by the router image prefetch cache, charged against --mm-prefetch-cache-bytes.\n",
        );
        out.push_str("# TYPE sgl_router_mm_prefetch_cache_bytes gauge\n");
        out.push_str(&format!(
            "sgl_router_mm_prefetch_cache_bytes {}\n",
            cache.bytes
        ));
        out.push_str(
            "# HELP sgl_router_mm_prefetch_cache_entries Images held by the router image prefetch cache.\n",
        );
        out.push_str("# TYPE sgl_router_mm_prefetch_cache_entries gauge\n");
        out.push_str(&format!(
            "sgl_router_mm_prefetch_cache_entries {}\n",
            cache.entries
        ));
        out.push_str(
            "# HELP sgl_router_mm_prefetch_cache_evictions_total Entries removed from the router image prefetch cache (reason=capacity or expired).\n",
        );
        out.push_str("# TYPE sgl_router_mm_prefetch_cache_evictions_total counter\n");
        out.push_str(&format!(
            "sgl_router_mm_prefetch_cache_evictions_total{{reason=\"capacity\"}} {}\n",
            cache.evicted_capacity
        ));
        out.push_str(&format!(
            "sgl_router_mm_prefetch_cache_evictions_total{{reason=\"expired\"}} {}\n",
            cache.evicted_expired
        ));
    }
}

fn render_counters(
    out: &mut String,
    name: &str,
    label: &str,
    map: &Mutex<HashMap<&'static str, u64>>,
) {
    let mut entries: Vec<(&str, u64)> = map.lock().iter().map(|(k, v)| (*k, *v)).collect();
    entries.sort_unstable();
    for (value_label, value) in entries {
        out.push_str(&format!("{name}{{{label}=\"{value_label}\"}} {value}\n"));
    }
}
