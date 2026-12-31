//! The frontend's request metrics: the families Python's `TokenizerManager`
//! records through `TokenizerMetricsCollector`, under the same names, help,
//! labels and default buckets (`testdata/tokenizer_metrics.json`, generated
//! from Python, pins them). Each request observes them through its
//! [`RequestMetrics`] as `TokenizerManager.collect_metrics` does; values are
//! atomics, so the per-output cost is a few atomic adds.
//!
//! [`FrontendMetrics::flush`] writes them as this process's prometheus_client
//! multiprocess files, so every reader of the directory merges them like any
//! other process's samples: this listener's `/metrics`, another DP rank's
//! listener (which sums every rank's requests, as Python's single
//! `TokenizerManager` counts them), and Python's own collector.
//!
//! A few families have no Python counterpart: golden signals for parts only
//! this frontend has (its stage queues and media fetch slots). They carry the
//! same labels, plus one of their own where noted:
//!
//! * `sglang:frontend_queue_depth` (gauge, `stage`): requests waiting in each
//!   stage queue, read at each flush: `intake` (the request loop's inbox),
//!   `tokenizer` and `mm` (the worker pools'), `scheduler` (the scheduler's
//!   request ring);
//! * `sglang:frontend_queue_full_total` (counter, `stage`): generations failed
//!   as overloaded (503 by default; 429 for `mm` with `SGLANG_MM_QUEUE_FULL_SHED`) because a
//!   stage queue was full: `tokenizer`, `mm` or `scheduler` (intake waits for
//!   room instead); and, as `mm_family`, those MM family admission turned
//!   away above the MM queue's high-water mark (429, or a 429 error item);
//! * `sglang:frontend_media_fetch_slot_wait_seconds` (histogram): how long a
//!   media fetch waited for one of the process's fetch slots.
//!
//! The gauge is written as a prometheus_client `livesum` gauge, summed over
//! processes like the counters.

use std::collections::{BTreeMap, HashMap};
use std::io;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, PoisonError, RwLock, Weak};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use crate::message::config::{DisaggregationMode, MetricsConfig};
use crate::message::finish_reason::FinishReason;
use crate::message::request::GenerateRequest;
use crate::message::response::{CachedTokensSplit, ChunkEvent, ResponseItem};
use crate::utils::error::{Error, QueueStage};
use crate::utils::prometheus::{self, Entry};

/// How often the frontend's files are rewritten for other readers of the
/// directory. A scrape of this listener writes them first, so this bounds only
/// how stale another listener's view of this one can be.
pub(crate) const FLUSH_INTERVAL: Duration = Duration::from_secs(1);

/// The least time between two logged flush failures.
const FLUSH_WARNING_INTERVAL: Duration = Duration::from_secs(60);

const LATENCY_BUCKETS: &[f64] = &[
    0.1, 0.2, 0.4, 0.6, 0.8, 1.0, 2.0, 4.0, 6.0, 8.0, 10.0, 20.0, 40.0, 60.0, 80.0, 100.0, 200.0,
    400.0,
];
const E2E_LATENCY_BUCKETS: &[f64] = &[
    0.1, 0.2, 0.4, 0.6, 0.8, 1.0, 2.0, 4.0, 6.0, 8.0, 10.0, 20.0, 40.0, 60.0, 80.0, 100.0, 200.0,
    400.0, 600.0, 1200.0, 1800.0, 2400.0,
];
const INTER_TOKEN_LATENCY_BUCKETS: &[f64] = &[
    0.002, 0.004, 0.006, 0.008, 0.010, 0.015, 0.020, 0.025, 0.030, 0.035, 0.040, 0.060, 0.080,
    0.100, 0.200, 0.400, 0.600, 0.800, 1.000, 2.000, 4.000, 6.000, 8.000,
];
const TOKEN_COUNT_BUCKETS: &[f64] = &[
    100.0, 300.0, 500.0, 700.0, 1000.0, 1500.0, 2000.0, 3000.0, 4000.0, 5000.0, 6000.0, 7000.0,
    8000.0, 9000.0, 10000.0, 12500.0, 15000.0, 17500.0, 20000.0, 22500.0, 25000.0, 27500.0,
    30000.0, 35000.0, 40000.0, 60000.0, 80000.0, 100000.0, 200000.0, 300000.0, 400000.0, 600000.0,
    800000.0, 1000000.0, 1100000.0,
];
const GET_LOADS_BUCKETS: &[f64] = &[0.0001, 0.0005, 0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0];
const FETCH_SLOT_WAIT_BUCKETS: &[f64] = &[
    0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0, 120.0,
];
/// The `cache_source` label of `sglang:cached_tokens_total`, by cache tier.
const CACHE_SOURCES: [&str; 3] = ["device", "host", "storage"];

type Labels = Vec<(String, String)>;
/// One family's series: each label set observed so far and its values.
type Series<T> = RwLock<Vec<(Labels, Arc<T>)>>;
/// What tells one request's label set from another's: the priority (when it
/// is a label) and whether it streams.
type LabelSetKey = (Option<i64>, bool);

/// A prometheus_client counter series. Every increment here is a whole count.
#[derive(Default)]
struct Counter(AtomicU64);

impl Counter {
    fn inc(&self, amount: u64) {
        self.0.fetch_add(amount, Ordering::Relaxed);
    }
}

/// A prometheus_client histogram series: per-bucket (not cumulative) counts,
/// the last bucket `+Inf`, and the sum as `f64` bits.
struct Histogram {
    bounds: Arc<[f64]>,
    buckets: Box<[AtomicU64]>,
    sum: AtomicU64,
}

impl Histogram {
    fn new(bounds: Arc<[f64]>) -> Self {
        Self {
            buckets: bounds.iter().map(|_| AtomicU64::new(0)).collect(),
            bounds,
            sum: AtomicU64::new(0f64.to_bits()),
        }
    }

    fn observe(&self, value: f64) {
        self.observe_many(value, value, 1);
    }

    /// `count` observations of `value` that add `total` to the sum: Python's
    /// fast path in `observe_inter_token_latency`.
    fn observe_many(&self, total: f64, value: f64, count: u64) {
        let _ = self
            .sum
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |bits| {
                Some((f64::from_bits(bits) + total).to_bits())
            });
        if let Some(i) = self.bounds.iter().position(|&bound| value <= bound) {
            self.buckets[i].fetch_add(count, Ordering::Relaxed);
        }
    }
}

/// One counter family and the label sets observed so far.
struct CounterFamily {
    name: &'static str,
    help: &'static str,
    series: Series<Counter>,
}

/// One histogram family, its bucket bounds and the label sets observed so far.
struct HistogramFamily {
    name: &'static str,
    help: &'static str,
    bounds: Arc<[f64]>,
    series: Series<Histogram>,
}

impl CounterFamily {
    fn new(name: &'static str, help: &'static str) -> Self {
        Self {
            name,
            help,
            series: RwLock::default(),
        }
    }

    fn series(&self, labels: &Labels) -> Arc<Counter> {
        series_or_insert(
            &self.series,
            |l| l == labels,
            || labels.clone(),
            Counter::default,
        )
    }

    /// [`Self::series`] for an extension's labels, in any order.
    fn extension_series(&self, labels: &[(&str, &str)]) -> Arc<Counter> {
        series_or_insert(
            &self.series,
            |l| same_labels(l, labels),
            || owned_labels(labels),
            Counter::default,
        )
    }

    /// prometheus_client's entries: the family name loses its `_total`, the
    /// sample keeps it.
    fn entries(&self, out: &mut Vec<Entry>) {
        let metric_name = self.name.strip_suffix("_total").unwrap_or(self.name);
        for (labels, counter) in self
            .series
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .iter()
        {
            out.push(Entry {
                key: prometheus::mmap_key(metric_name, self.name, labels, self.help),
                value: counter.0.load(Ordering::Relaxed) as f64,
                timestamp: 0.0,
            });
        }
    }
}

/// Every [`ExtensionCounter`] registered in this process.
static EXTENSION_COUNTERS: RwLock<Vec<&'static ExtensionCounter>> = RwLock::new(Vec::new());

/// Every [`ExtensionHistogram`] registered in this process.
static EXTENSION_HISTOGRAMS: RwLock<Vec<&'static ExtensionHistogram>> = RwLock::new(Vec::new());

/// A counter family recorded by code built on this frontend, such as an
/// external multimodal processor. With metrics enabled, it is written with
/// the frontend's own counters, so `/metrics` exports it summed over processes.
pub struct ExtensionCounter(CounterFamily);

impl ExtensionCounter {
    /// Register a family; prometheus_client names counters `*_total`. A name
    /// registered again returns the first registration (and its help). The
    /// family lives for the rest of the process.
    pub fn register(name: &'static str, help: &'static str) -> &'static Self {
        let find = |counters: &[&'static Self]| {
            counters
                .iter()
                .find(|counter| counter.0.name == name)
                .copied()
        };
        if let Some(counter) = find(
            &EXTENSION_COUNTERS
                .read()
                .unwrap_or_else(PoisonError::into_inner),
        ) {
            return counter;
        }
        let mut counters = EXTENSION_COUNTERS
            .write()
            .unwrap_or_else(PoisonError::into_inner);
        if let Some(counter) = find(&counters) {
            return counter;
        }
        let counter: &'static Self = Box::leak(Box::new(Self(CounterFamily::new(name, help))));
        counters.push(counter);
        counter
    }

    /// Add one to the series with these labels.
    pub fn inc(&self, labels: &[(&str, &str)]) {
        self.inc_by(labels, 1);
    }

    /// Add `amount` to the series with these labels.
    pub(crate) fn inc_by(&self, labels: &[(&str, &str)], amount: u64) {
        self.0.extension_series(labels).inc(amount);
    }

    /// Create the series with these labels at zero, as prometheus_client's
    /// `labels()` does: a rate over it then starts from a zero series, not a
    /// missing one.
    pub fn init_series(&self, labels: &[(&str, &str)]) {
        self.0.extension_series(labels);
    }

    /// The count of the series with these labels; `None` when there is no
    /// such series. Reading creates none.
    pub fn value(&self, labels: &[(&str, &str)]) -> Option<u64> {
        existing_series(&self.0.series, labels).map(|counter| counter.0.load(Ordering::Relaxed))
    }
}

/// A histogram family recorded by code built on this frontend, written with
/// the frontend's own histograms (see [`ExtensionCounter`]).
pub struct ExtensionHistogram(HistogramFamily);

impl ExtensionHistogram {
    /// Register a family with `buckets` as prometheus_client's `Histogram`
    /// takes them (see [`HistogramFamily::new`]). A name registered again
    /// returns the first registration (and its help and buckets). The family
    /// lives for the rest of the process.
    pub fn register(
        name: &'static str,
        help: &'static str,
        buckets: &[f64],
    ) -> Result<&'static Self, String> {
        let find = |histograms: &[&'static Self]| {
            histograms
                .iter()
                .find(|histogram| histogram.0.name == name)
                .copied()
        };
        if let Some(histogram) = find(
            &EXTENSION_HISTOGRAMS
                .read()
                .unwrap_or_else(PoisonError::into_inner),
        ) {
            return Ok(histogram);
        }
        let mut histograms = EXTENSION_HISTOGRAMS
            .write()
            .unwrap_or_else(PoisonError::into_inner);
        if let Some(histogram) = find(&histograms) {
            return Ok(histogram);
        }
        let histogram: &'static Self =
            Box::leak(Box::new(Self(HistogramFamily::new(name, help, buckets)?)));
        histograms.push(histogram);
        Ok(histogram)
    }

    /// Observe `value` in the series with these labels.
    pub fn observe(&self, labels: &[(&str, &str)], value: f64) {
        self.0.extension_series(labels).observe(value);
    }

    /// The number of observations in the series with these labels; `None`
    /// when there is no such series. Reading creates none.
    pub fn count(&self, labels: &[(&str, &str)]) -> Option<u64> {
        existing_series(&self.0.series, labels).map(|histogram| {
            histogram
                .buckets
                .iter()
                .map(|bucket| bucket.load(Ordering::Relaxed))
                .sum()
        })
    }

    /// The sum of the observations in the series with these labels; `None`
    /// when there is no such series. Reading creates none.
    pub fn sum(&self, labels: &[(&str, &str)]) -> Option<f64> {
        existing_series(&self.0.series, labels)
            .map(|histogram| f64::from_bits(histogram.sum.load(Ordering::Relaxed)))
    }
}

/// Every [`ExtensionGauge`] registered in this process.
static EXTENSION_GAUGES: RwLock<Vec<&'static ExtensionGauge>> = RwLock::new(Vec::new());

/// A gauge family set by code that holds no [`FrontendMetrics`], written
/// with the frontend's own families (see [`ExtensionCounter`]) as a
/// prometheus_client `livemin` gauge: `/metrics` shows each series' least
/// value over processes, as suits a deadline such as a certificate's expiry.
pub(crate) struct ExtensionGauge {
    name: &'static str,
    help: &'static str,
    /// Each series' value, as `f64` bits.
    series: Series<AtomicU64>,
}

impl ExtensionGauge {
    /// Register a family. A name registered again returns the first
    /// registration (and its help). The family lives for the rest of the
    /// process.
    pub(crate) fn register(name: &'static str, help: &'static str) -> &'static Self {
        let find =
            |gauges: &[&'static Self]| gauges.iter().find(|gauge| gauge.name == name).copied();
        if let Some(gauge) = find(
            &EXTENSION_GAUGES
                .read()
                .unwrap_or_else(PoisonError::into_inner),
        ) {
            return gauge;
        }
        let mut gauges = EXTENSION_GAUGES
            .write()
            .unwrap_or_else(PoisonError::into_inner);
        if let Some(gauge) = find(&gauges) {
            return gauge;
        }
        let gauge: &'static Self = Box::leak(Box::new(Self {
            name,
            help,
            series: RwLock::default(),
        }));
        gauges.push(gauge);
        gauge
    }

    /// Set the series with these labels to `value`.
    pub(crate) fn set(&self, labels: &[(&str, &str)], value: f64) {
        series_or_insert(
            &self.series,
            |l| same_labels(l, labels),
            || owned_labels(labels),
            AtomicU64::default,
        )
        .store(value.to_bits(), Ordering::Relaxed);
    }

    /// The value of the series with these labels; `None` when there is no
    /// such series.
    #[cfg(test)]
    pub(crate) fn value(&self, labels: &[(&str, &str)]) -> Option<f64> {
        existing_series(&self.series, labels)
            .map(|value| f64::from_bits(value.load(Ordering::Relaxed)))
    }

    fn entries(&self, out: &mut Vec<Entry>) {
        for (labels, value) in self
            .series
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .iter()
        {
            out.push(Entry {
                key: prometheus::mmap_key(self.name, self.name, labels, self.help),
                value: f64::from_bits(value.load(Ordering::Relaxed)),
                timestamp: 0.0,
            });
        }
    }
}

/// An extension's labels as a series key: sorted by name, as the written key
/// sorts them, so one label set in any order is one series.
fn owned_labels(labels: &[(&str, &str)]) -> Labels {
    let mut labels: Labels = labels
        .iter()
        .map(|&(name, value)| (name.to_owned(), value.to_owned()))
        .collect();
    labels.sort();
    labels
}

/// Whether `stored` (sorted, as [`owned_labels`] makes it) is `labels` in any
/// order: the same pairs, each as often. Compares in place, so looking up an
/// existing series allocates nothing.
fn same_labels(stored: &Labels, labels: &[(&str, &str)]) -> bool {
    stored.len() == labels.len()
        && labels.iter().all(|&pair| {
            let in_stored = stored
                .iter()
                .filter(|(name, value)| (name.as_str(), value.as_str()) == pair)
                .count();
            in_stored == labels.iter().filter(|&&other| other == pair).count()
        })
}

/// The series with these labels, if there is one.
fn existing_series<T>(series: &Series<T>, labels: &[(&str, &str)]) -> Option<Arc<T>> {
    series
        .read()
        .unwrap_or_else(PoisonError::into_inner)
        .iter()
        .find(|(l, _)| same_labels(l, labels))
        .map(|(_, series)| series.clone())
}

/// The series whose labels `matches`, created with `labels()` and `new()` if
/// there is none. An existing series is found under the read lock, so
/// observations never wait on each other or on a flush; only a new label set
/// takes the write lock.
fn series_or_insert<T>(
    series: &Series<T>,
    matches: impl Fn(&Labels) -> bool,
    labels: impl FnOnce() -> Labels,
    new: impl FnOnce() -> T,
) -> Arc<T> {
    if let Some((_, found)) = series
        .read()
        .unwrap_or_else(PoisonError::into_inner)
        .iter()
        .find(|(l, _)| matches(l))
    {
        return found.clone();
    }
    let mut series = series.write().unwrap_or_else(PoisonError::into_inner);
    // Another thread may have created it between the two locks.
    if let Some((_, found)) = series.iter().find(|(l, _)| matches(l)) {
        return found.clone();
    }
    let created = Arc::new(new());
    series.push((labels(), created.clone()));
    created
}

impl HistogramFamily {
    /// `buckets` as prometheus_client's `Histogram` takes them: sorted, and
    /// `+Inf` appended unless already last.
    fn new(name: &'static str, help: &'static str, buckets: &[f64]) -> Result<Self, String> {
        if buckets.windows(2).any(|pair| pair[0] > pair[1]) {
            return Err(format!("{name}: buckets not in sorted order: {buckets:?}"));
        }
        let mut bounds = buckets.to_vec();
        if bounds.last() != Some(&f64::INFINITY) {
            bounds.push(f64::INFINITY);
        }
        if bounds.len() < 2 {
            return Err(format!("{name}: must have at least two buckets"));
        }
        Ok(Self {
            name,
            help,
            bounds: bounds.into(),
            series: RwLock::default(),
        })
    }

    fn series(&self, labels: &Labels) -> Arc<Histogram> {
        series_or_insert(
            &self.series,
            |l| l == labels,
            || labels.clone(),
            || Histogram::new(self.bounds.clone()),
        )
    }

    /// [`Self::series`] for an extension's labels, in any order.
    fn extension_series(&self, labels: &[(&str, &str)]) -> Arc<Histogram> {
        series_or_insert(
            &self.series,
            |l| same_labels(l, labels),
            || owned_labels(labels),
            || Histogram::new(self.bounds.clone()),
        )
    }

    /// prometheus_client's entries, in its creation order: `_sum`, then one
    /// `_bucket` per bound.
    fn entries(&self, out: &mut Vec<Entry>) {
        for (labels, histogram) in self
            .series
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .iter()
        {
            let sum = f64::from_bits(histogram.sum.load(Ordering::Relaxed));
            out.push(Entry {
                key: prometheus::mmap_key(
                    self.name,
                    &format!("{}_sum", self.name),
                    labels,
                    self.help,
                ),
                value: sum,
                timestamp: 0.0,
            });
            let bucket_name = format!("{}_bucket", self.name);
            for (bound, count) in histogram.bounds.iter().zip(histogram.buckets.iter()) {
                let mut labels = labels.clone();
                labels.push(("le".into(), prometheus::float_to_go_string(*bound)));
                out.push(Entry {
                    key: prometheus::mmap_key(self.name, &bucket_name, &labels, self.help),
                    value: count.load(Ordering::Relaxed) as f64,
                    timestamp: 0.0,
                });
            }
        }
    }
}

/// The series one request observes, resolved once per label set. A latency
/// this request cannot record has no series, so it stays absent rather than
/// reading as zero.
struct RequestSeries {
    num_requests: Arc<Counter>,
    prompt_tokens: Arc<Counter>,
    generation_tokens: Arc<Counter>,
    num_so_requests: Arc<Counter>,
    /// Cached tokens by [`CACHE_SOURCES`], each series registered at its
    /// source's first hit, as Python labels a source only once it counts one.
    cached_tokens: [OnceLock<Arc<Counter>>; 3],
    /// Registered at the first request that ran a verify step, as Python
    /// labels it only once it counts one.
    spec_verify_calls: OnceLock<Arc<Counter>>,
    prompt_tokens_histogram: Arc<Histogram>,
    uncached_prompt_tokens_histogram: Arc<Histogram>,
    generation_tokens_histogram: Arc<Histogram>,
    e2e_request_latency: Arc<Histogram>,
    /// Registered on the first request that can decode (never while in PD
    /// prefill mode).
    time_to_first_token: OnceLock<Arc<Histogram>>,
    time_per_output_token: OnceLock<Arc<Histogram>>,
    inter_token_latency: OnceLock<Arc<Histogram>>,
    /// The label set, which `cached_tokens` extends with its `cache_source`.
    labels: Labels,
    /// `labels` plus `is_streaming`, for TTFT and TPOT series.
    stream_labels: Labels,
}

impl RequestSeries {
    fn ensure_decode_latencies(&self, metrics: &FrontendMetrics) {
        self.time_to_first_token
            .get_or_init(|| metrics.time_to_first_token.series(&self.stream_labels));
        self.time_per_output_token
            .get_or_init(|| metrics.time_per_output_token.series(&self.stream_labels));
        self.inter_token_latency
            .get_or_init(|| metrics.inter_token_latency.series(&self.labels));
    }
}

/// The frontend's metric families and where they are written.
pub(crate) struct FrontendMetrics {
    /// `tokenizer_metric_labels()`: the labels on every family.
    labels: Labels,
    /// `--enable-priority-scheduling`: the `priority` label takes each
    /// request's priority.
    priority_label: bool,
    /// A PD prefill server never observes TTFT, inter-token latency or TPOT.
    prefill: AtomicBool,
    num_requests: CounterFamily,
    prompt_tokens: CounterFamily,
    generation_tokens: CounterFamily,
    num_so_requests: CounterFamily,
    num_aborted_requests: CounterFamily,
    cached_tokens: CounterFamily,
    spec_verify_calls: CounterFamily,
    prompt_tokens_histogram: HistogramFamily,
    uncached_prompt_tokens_histogram: HistogramFamily,
    generation_tokens_histogram: HistogramFamily,
    time_to_first_token: HistogramFamily,
    inter_token_latency: HistogramFamily,
    time_per_output_token: HistogramFamily,
    e2e_request_latency: HistogramFamily,
    get_loads_duration: HistogramFamily,
    queue_full: CounterFamily,
    fetch_slot_wait: HistogramFamily,
    /// The stage queues `sglang:frontend_queue_depth` reads at each flush,
    /// once the runtime installs them (see [`Self::watch_queues`]).
    queues: OnceLock<Vec<(&'static str, QueueLen)>>,
    by_label_set: RwLock<HashMap<LabelSetKey, Arc<RequestSeries>>>,
    dir: PathBuf,
    /// This process's files, named apart from the ones prometheus_client
    /// writes for the scheduler running in the same process.
    counter_file: String,
    histogram_file: String,
    gauge_file: String,
    /// The [`ExtensionGauge`]s' file.
    min_gauge_file: String,
    /// The bytes last written per file; an unchanged file is not rewritten.
    written: Mutex<BTreeMap<String, Vec<u8>>>,
    /// When [`Self::flush_or_warn`] last logged a failure.
    last_flush_warning: Mutex<Option<Instant>>,
}

impl FrontendMetrics {
    pub(crate) fn new(
        config: &MetricsConfig,
        disaggregation_mode: DisaggregationMode,
    ) -> Result<Self, String> {
        let buckets = |configured: &Option<Vec<f64>>, default: &[f64]| {
            configured.clone().unwrap_or_else(|| default.to_vec())
        };
        let pid = std::process::id();
        let metrics = Self {
            labels: config
                .labels
                .iter()
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect(),
            priority_label: config.priority_label,
            prefill: AtomicBool::new(disaggregation_mode == DisaggregationMode::Prefill),
            num_requests: CounterFamily::new(
                "sglang:num_requests_total",
                "Number of requests processed.",
            ),
            prompt_tokens: CounterFamily::new(
                "sglang:prompt_tokens_total",
                "Number of prefill tokens processed.",
            ),
            generation_tokens: CounterFamily::new(
                "sglang:generation_tokens_total",
                "Number of generation tokens processed.",
            ),
            num_so_requests: CounterFamily::new(
                "sglang:num_so_requests_total",
                "Number of structured output requests processed.",
            ),
            num_aborted_requests: CounterFamily::new(
                "sglang:num_aborted_requests_total",
                "Number of requests aborted.",
            ),
            cached_tokens: CounterFamily::new(
                "sglang:cached_tokens_total",
                "Number of cached prompt tokens by source (device/host/storage).",
            ),
            spec_verify_calls: CounterFamily::new(
                "sglang:spec_verify_calls_total",
                "Number of speculative decoding verification calls.",
            ),
            prompt_tokens_histogram: HistogramFamily::new(
                "sglang:prompt_tokens_histogram",
                "Histogram of prompt token length.",
                &buckets(&config.bucket_prompt_tokens, TOKEN_COUNT_BUCKETS),
            )?,
            uncached_prompt_tokens_histogram: HistogramFamily::new(
                "sglang:uncached_prompt_tokens_histogram",
                "Histogram of uncached (compute) prompt token length.",
                &buckets(&config.bucket_prompt_tokens, TOKEN_COUNT_BUCKETS),
            )?,
            generation_tokens_histogram: HistogramFamily::new(
                "sglang:generation_tokens_histogram",
                "Histogram of generation token length.",
                &buckets(&config.bucket_generation_tokens, TOKEN_COUNT_BUCKETS),
            )?,
            time_to_first_token: HistogramFamily::new(
                "sglang:time_to_first_token_seconds",
                "Histogram of time to first token in seconds.",
                &buckets(&config.bucket_time_to_first_token, LATENCY_BUCKETS),
            )?,
            inter_token_latency: HistogramFamily::new(
                "sglang:inter_token_latency_seconds",
                "Histogram of inter-token latency in seconds.",
                &buckets(
                    &config.bucket_inter_token_latency,
                    INTER_TOKEN_LATENCY_BUCKETS,
                ),
            )?,
            time_per_output_token: HistogramFamily::new(
                "sglang:request_time_per_output_token_seconds",
                "Per-request TPOT in seconds: (finished_time - first_token_time) / (completion_tokens - 1).",
                &buckets(
                    &config.bucket_inter_token_latency,
                    INTER_TOKEN_LATENCY_BUCKETS,
                ),
            )?,
            e2e_request_latency: HistogramFamily::new(
                "sglang:e2e_request_latency_seconds",
                "Histogram of End-to-end request latency in seconds",
                &buckets(&config.bucket_e2e_request_latency, E2E_LATENCY_BUCKETS),
            )?,
            get_loads_duration: HistogramFamily::new(
                "sglang:get_loads_duration_seconds",
                "Time spent serving /v1/loads requests (seconds).",
                GET_LOADS_BUCKETS,
            )?,
            queue_full: CounterFamily::new(
                "sglang:frontend_queue_full_total",
                "Generations the frontend failed as overloaded because a stage queue was full \
                 (stage mm_family: turned away above the MM queue's high-water mark).",
            ),
            fetch_slot_wait: HistogramFamily::new(
                "sglang:frontend_media_fetch_slot_wait_seconds",
                "Time a media fetch waited for a frontend fetch slot in seconds.",
                FETCH_SLOT_WAIT_BUCKETS,
            )?,
            queues: OnceLock::new(),
            by_label_set: RwLock::new(HashMap::new()),
            dir: PathBuf::from(&config.multiproc_dir),
            counter_file: format!("counter_rust-{pid}.db"),
            histogram_file: format!("histogram_rust-{pid}.db"),
            gauge_file: format!("gauge_livesum_rust-{pid}.db"),
            min_gauge_file: format!("gauge_livemin_rust-{pid}.db"),
            written: Mutex::new(BTreeMap::new()),
            last_flush_warning: Mutex::new(None),
        };
        // Rates over these start from a zero series, not a missing one.
        for stage in QueueStage::ALL {
            metrics.queue_full(stage);
        }
        FETCH_SLOT_WAITS
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(Arc::downgrade(
                &metrics.fetch_slot_wait.series(&metrics.labels),
            ));
        Ok(metrics)
    }

    /// Start observing one generation request, created at `created_at`.
    pub(crate) fn start_request(
        self: &Arc<Self>,
        request: &GenerateRequest,
        created_at: Instant,
    ) -> RequestMetrics {
        // Never negative: a prefill clock ahead of this one must not make the
        // time to first token shorter than this server's own.
        let since_prefill_received = request.prefill_received_ts.map_or(0.0, |received| {
            let now = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default();
            (now.as_secs_f64() - created_at.elapsed().as_secs_f64() - received).max(0.0)
        });
        let sampling = &request.sampling_params;
        let has_grammar = [
            &sampling.json_schema,
            &sampling.regex,
            &sampling.ebnf,
            &sampling.structural_tag,
        ]
        .into_iter()
        .any(|grammar| grammar.as_deref().is_some_and(|g| !g.is_empty()));
        RequestMetrics {
            metrics: self.clone(),
            series: self.request_series(request.priority, request.stream),
            stream: request.stream,
            has_grammar,
            created_at,
            since_prefill_received,
            first_output_at: None,
            last_at: created_at,
            ttft_observed: false,
            ttft_pending: false,
            completion_tokens: 0,
            last_completion_tokens: 0,
            prompt_tokens: 0,
            cached_tokens: 0,
            cached_tokens_split: CachedTokensSplit::default(),
            spec_verify_ct: 0,
            terminal: false,
        }
    }

    /// Update whether this server is currently in PD prefill mode.
    pub(crate) fn set_prefill(&self, prefill: bool) {
        self.prefill.store(prefill, Ordering::Release);
    }

    fn is_prefill(&self) -> bool {
        self.prefill.load(Ordering::Acquire)
    }

    /// `/v1/loads` time spent reading the snapshots.
    pub(crate) fn observe_get_loads(&self, elapsed: Duration) {
        self.get_loads_duration
            .series(&self.labels)
            .observe(elapsed.as_secs_f64());
    }

    fn request_series(&self, priority: Option<i64>, stream: bool) -> Arc<RequestSeries> {
        let priority = priority.filter(|_| self.priority_label);
        if let Some(series) = self
            .by_label_set
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .get(&(priority, stream))
        {
            let series = series.clone();
            if !self.is_prefill() {
                series.ensure_decode_latencies(self);
            }
            return series;
        }
        // Python's `collect_metrics` labels, `is_streaming` added where the
        // family takes it.
        let mut labels = self.labels.clone();
        if let Some(priority) = priority
            && let Some((_, value)) = labels.iter_mut().find(|(k, _)| k == "priority")
        {
            *value = priority.to_string();
        }
        let mut stream_labels = labels.clone();
        stream_labels.push(("is_streaming".into(), stream.to_string()));
        let series = Arc::new(RequestSeries {
            num_requests: self.num_requests.series(&stream_labels),
            prompt_tokens: self.prompt_tokens.series(&stream_labels),
            generation_tokens: self.generation_tokens.series(&stream_labels),
            num_so_requests: self.num_so_requests.series(&labels),
            cached_tokens: Default::default(),
            spec_verify_calls: OnceLock::new(),
            prompt_tokens_histogram: self.prompt_tokens_histogram.series(&labels),
            uncached_prompt_tokens_histogram: self.uncached_prompt_tokens_histogram.series(&labels),
            generation_tokens_histogram: self.generation_tokens_histogram.series(&labels),
            e2e_request_latency: self.e2e_request_latency.series(&stream_labels),
            time_to_first_token: OnceLock::new(),
            time_per_output_token: OnceLock::new(),
            inter_token_latency: OnceLock::new(),
            labels,
            stream_labels,
        });
        let series = self
            .by_label_set
            .write()
            .unwrap_or_else(PoisonError::into_inner)
            .entry((priority, stream))
            .or_insert(series)
            .clone();
        if !self.is_prefill() {
            series.ensure_decode_latencies(self);
        }
        series
    }

    fn counters(&self) -> [&CounterFamily; 7] {
        [
            &self.num_requests,
            &self.prompt_tokens,
            &self.generation_tokens,
            &self.num_so_requests,
            &self.num_aborted_requests,
            &self.cached_tokens,
            &self.spec_verify_calls,
        ]
    }

    fn histograms(&self) -> [&HistogramFamily; 8] {
        [
            &self.prompt_tokens_histogram,
            &self.uncached_prompt_tokens_histogram,
            &self.generation_tokens_histogram,
            &self.time_to_first_token,
            &self.inter_token_latency,
            &self.time_per_output_token,
            &self.e2e_request_latency,
            &self.get_loads_duration,
        ]
    }

    /// Write the current values as this process's multiprocess files, each
    /// only if it changed since the last write.
    pub(crate) fn flush(&self) -> io::Result<()> {
        // Held from the snapshot through the write, so a scrape-triggered
        // flush racing the periodic one cannot write an older snapshot over
        // a newer one.
        let mut written = self.written.lock().unwrap_or_else(PoisonError::into_inner);
        let mut counters = Vec::new();
        for family in self.counters() {
            family.entries(&mut counters);
        }
        for counter in EXTENSION_COUNTERS
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .iter()
        {
            counter.0.entries(&mut counters);
        }
        let mut histograms = Vec::new();
        for family in self.histograms() {
            family.entries(&mut histograms);
        }
        for histogram in EXTENSION_HISTOGRAMS
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .iter()
        {
            histogram.0.entries(&mut histograms);
        }

        self.queue_full.entries(&mut counters);
        self.fetch_slot_wait.entries(&mut histograms);
        let gauges = self.gauge_entries();
        let mut min_gauges = Vec::new();
        for gauge in EXTENSION_GAUGES
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .iter()
        {
            gauge.entries(&mut min_gauges);
        }
        for (file, entries) in [
            (&self.counter_file, counters),
            (&self.histogram_file, histograms),
            (&self.gauge_file, gauges),
            (&self.min_gauge_file, min_gauges),
        ] {
            if entries.is_empty() {
                continue;
            }
            let data = prometheus::encode_entries(&entries);
            if written.get(file) != Some(&data) {
                prometheus::write_file(&self.dir, file, &data)?;
                written.insert(file.clone(), data);
            }
        }
        Ok(())
    }

    /// [`Self::flush`], best effort: a full or read-only directory must not
    /// fail a scrape of what is already on disk, nor log every second.
    pub(crate) fn flush_or_warn(&self) {
        let Err(error) = self.flush() else {
            return;
        };
        let mut last = self
            .last_flush_warning
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if last.is_none_or(|at| at.elapsed() >= FLUSH_WARNING_INTERVAL) {
            *last = Some(Instant::now());
            tracing::warn!(%error, dir = %self.dir.display(), "writing frontend metrics failed");
        }
    }
}

/// One request's progress through `TokenizerManager.collect_metrics`.
pub(crate) struct RequestMetrics {
    metrics: Arc<FrontendMetrics>,
    series: Arc<RequestSeries>,
    stream: bool,
    has_grammar: bool,
    created_at: Instant,
    /// From the P/D prefill's receipt of the request to `created_at`, which
    /// the time to first token adds (see [`GenerateRequest::prefill_received_ts`]).
    since_prefill_received: f64,
    first_output_at: Option<Instant>,
    /// The inter-token latency baseline.
    last_at: Instant,
    ttft_observed: bool,
    /// A non-streaming request passed the first-token checks; its first-token
    /// time comes with its terminal row (see [`Self::observe_output`]).
    ttft_pending: bool,
    completion_tokens: u64,
    last_completion_tokens: u64,
    prompt_tokens: u32,
    cached_tokens: u32,
    /// `cached_tokens` by cache tier.
    cached_tokens_split: CachedTokensSplit,
    /// The latest output's speculative verify steps, which count with the
    /// completion tokens seen up to it.
    spec_verify_ct: u32,
    /// A terminal item (or the end of the stream) was seen; dropping the call
    /// before that aborts the request (see [`Self::call_dropped`]).
    terminal: bool,
}

impl RequestMetrics {
    /// Observe one runtime item; `None` is the stream ending.
    pub(crate) fn observe(&mut self, item: Option<&ResponseItem>) {
        match item {
            Some(ResponseItem::Frame(chunk)) => self.observe_output(chunk, false),
            Some(ResponseItem::Done(chunk)) => self.observe_output(chunk, true),
            Some(ResponseItem::PrefillStarted) => {}
            Some(ResponseItem::Error(Error::QueueFull(stage))) => {
                self.terminal = true;
                self.metrics.queue_full(*stage).inc(1);
            }
            Some(ResponseItem::Error(Error::MmOffloadFull)) => {
                self.terminal = true;
                self.metrics.queue_full(QueueStage::Mm).inc(1);
            }
            Some(ResponseItem::Error(Error::MmFamilyShed)) => {
                self.terminal = true;
                self.metrics.queue_full(QueueStage::MmFamily).inc(1);
            }
            Some(_) | None => self.terminal = true,
        }
    }

    fn observe_output(&mut self, chunk: &ChunkEvent, finished: bool) {
        let extras = chunk.extras.as_deref();
        if extras.is_some_and(|extras| extras.abort_output) {
            // Ended outside the output stream: Python's `_handle_abort_req`
            // records nothing for it.
            self.terminal = true;
            return;
        }
        let now = Instant::now();
        self.completion_tokens += chunk.completion_tokens;
        self.prompt_tokens = chunk.prompt_tokens;
        self.cached_tokens = chunk.cached_tokens;
        self.spec_verify_ct = chunk.spec_verify_ct;
        self.cached_tokens_split = extras
            .and_then(|extras| extras.cached_tokens_details.as_ref())
            .map_or(
                CachedTokensSplit {
                    device: chunk.cached_tokens,
                    ..Default::default()
                },
                |details| CachedTokensSplit {
                    device: details.device,
                    host: details.host,
                    storage: details.storage.unwrap_or(0),
                },
            );
        let first_output_at = *self.first_output_at.get_or_insert(now);
        let finish_type = chunk
            .finish_reason
            .as_ref()
            .and_then(FinishReason::kind_name);
        if !self.ttft_observed {
            if finish_type != Some("abort") && !self.metrics.is_prefill() {
                self.ttft_observed = true;
                self.last_at = now;
                self.last_completion_tokens = self.completion_tokens;
                if self.stream {
                    self.observe_first_token(first_output_at);
                } else {
                    // Python times a non-streaming request's first token by
                    // the scheduler's prefill stamp; this frontend learns it
                    // from the terminal row's decode latency.
                    self.ttft_pending = true;
                }
            }
        } else if self.completion_tokens > self.last_completion_tokens {
            let new_tokens = self.completion_tokens - self.last_completion_tokens;
            let interval = (now - self.last_at).as_secs_f64();
            if !self.metrics.is_prefill() {
                self.series
                    .inter_token_latency
                    .get_or_init(|| self.metrics.inter_token_latency.series(&self.series.labels))
                    .observe_many(interval, interval / new_tokens as f64, new_tokens);
            }
            self.last_at = now;
            self.last_completion_tokens = self.completion_tokens;
        }
        if finished {
            self.terminal = true;
            // The terminal output less the scheduler's decode latency is the
            // prefill stamp. Without one (a streaming request, or no stamp),
            // Python falls back to the first output, as here.
            let first_token_at = extras
                .and_then(|extras| extras.decode_latency)
                .filter(|_| !self.stream)
                .and_then(|seconds| Duration::try_from_secs_f64(seconds).ok())
                .and_then(|latency| now.checked_sub(latency))
                .unwrap_or(first_output_at);
            if std::mem::take(&mut self.ttft_pending) {
                self.observe_first_token(first_token_at);
            }
            self.observe_finished(finish_type, first_token_at, now);
        }
    }

    fn observe_first_token(&self, first_token_at: Instant) {
        if !self.metrics.is_prefill() {
            let latency = first_token_at.saturating_duration_since(self.created_at);
            self.series
                .time_to_first_token
                .get_or_init(|| {
                    self.metrics
                        .time_to_first_token
                        .series(&self.series.stream_labels)
                })
                .observe(self.since_prefill_received + latency.as_secs_f64());
        }
    }

    /// `observe_one_finished_request`.
    fn observe_finished(&self, finish_type: Option<&str>, first_token_at: Instant, now: Instant) {
        let series = &self.series;
        series.prompt_tokens.inc(u64::from(self.prompt_tokens));
        series.generation_tokens.inc(self.completion_tokens);
        if self.spec_verify_ct > 0 {
            series
                .spec_verify_calls
                .get_or_init(|| self.metrics.spec_verify_calls.series(&series.labels))
                .inc(u64::from(self.spec_verify_ct));
        }
        if self.cached_tokens > 0 {
            let CachedTokensSplit {
                device,
                host,
                storage,
            } = self.cached_tokens_split;
            for ((counter, source), count) in series
                .cached_tokens
                .iter()
                .zip(CACHE_SOURCES)
                .zip([device, host, storage])
            {
                if count > 0 {
                    counter
                        .get_or_init(|| {
                            let mut labels = series.labels.clone();
                            labels.push(("cache_source".into(), source.into()));
                            self.metrics.cached_tokens.series(&labels)
                        })
                        .inc(u64::from(count));
                }
            }
        }
        series.num_requests.inc(1);
        if self.has_grammar {
            series.num_so_requests.inc(1);
        }
        series
            .e2e_request_latency
            .observe((now - self.created_at).as_secs_f64());
        if !self.metrics.is_prefill()
            && matches!(finish_type, Some("stop" | "length"))
            && self.completion_tokens > 1
        {
            let decode = now.saturating_duration_since(first_token_at).as_secs_f64();
            if decode > 0.0 {
                series
                    .time_per_output_token
                    .get_or_init(|| {
                        self.metrics
                            .time_per_output_token
                            .series(&series.stream_labels)
                    })
                    .observe(decode / (self.completion_tokens - 1) as f64);
            }
        }
        series
            .prompt_tokens_histogram
            .observe(f64::from(self.prompt_tokens));
        series
            .uncached_prompt_tokens_histogram
            .observe(f64::from(self.prompt_tokens) - f64::from(self.cached_tokens));
        series
            .generation_tokens_histogram
            .observe(self.completion_tokens as f64);
    }

    /// The request's call is being dropped. Before its terminal item, that
    /// aborts the request (the client went away): Python counts the abort with
    /// the base labels, then records the request as finished when the
    /// scheduler's abort output arrives. Here the finish has the tokens and
    /// verify steps seen so far, and needs one output: before it, the request
    /// may still have been queued, which Python's scheduler ends outside the
    /// stream, unrecorded.
    pub(crate) fn call_dropped(&self) {
        if self.terminal {
            return;
        }
        let metrics = &self.metrics;
        metrics.num_aborted_requests.series(&metrics.labels).inc(1);
        if let Some(first_output_at) = self.first_output_at {
            self.observe_finished(Some("abort"), first_output_at, Instant::now());
        }
    }
}

/// Each server's `sglang:frontend_media_fetch_slot_wait_seconds` series. The
/// fetch slots are the process's (see `prefetch`), so each wait is observed in
/// every live server's series.
static FETCH_SLOT_WAITS: Mutex<Vec<Weak<Histogram>>> = Mutex::new(Vec::new());

/// A media fetch waited `wait` for a fetch slot.
pub(crate) fn observe_fetch_slot_wait(wait: Duration) {
    FETCH_SLOT_WAITS
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .retain(|series| {
            series
                .upgrade()
                .map(|histogram| histogram.observe(wait.as_secs_f64()))
                .is_some()
        });
}

/// Reads how many items one stage queue holds.
pub(crate) type QueueLen = Box<dyn Fn() -> usize + Send + Sync>;

/// A [`QueueLen`] for the flume queue `sender` feeds. Held weakly, so the
/// metrics never keep a queue open; a closed queue reads empty.
pub(crate) fn queue_len<T: Send + 'static>(sender: flume::WeakSender<T>) -> QueueLen {
    Box::new(move || sender.upgrade().map_or(0, |sender| sender.len()))
}

/// The Rust-native families (see the module docs).
impl FrontendMetrics {
    /// Read these stage queues into `sglang:frontend_queue_depth`, by `stage`
    /// label, at each flush. The first installation stands.
    pub(crate) fn watch_queues(&self, queues: Vec<(&'static str, QueueLen)>) {
        let _ = self.queues.set(queues);
    }

    /// The `sglang:frontend_queue_full_total` series for `stage`.
    fn queue_full(&self, stage: QueueStage) -> Arc<Counter> {
        self.queue_full.series(&self.with_stage(stage.label()))
    }

    /// The base labels plus `stage`.
    fn with_stage(&self, stage: &str) -> Labels {
        let mut labels = self.labels.clone();
        labels.push(("stage".into(), stage.into()));
        labels
    }

    /// The gauge entries: each stage queue's depth, read now.
    fn gauge_entries(&self) -> Vec<Entry> {
        const NAME: &str = "sglang:frontend_queue_depth";
        const HELP: &str = "Requests waiting in a frontend stage queue, by stage.";
        let queues = self.queues.get().into_iter().flatten();
        queues
            .map(|(stage, len)| Entry {
                key: prometheus::mmap_key(NAME, NAME, &self.with_stage(stage), HELP),
                value: len() as f64,
                timestamp: 0.0,
            })
            .collect()
    }

    /// The value `/metrics` renders for the first sample line starting with
    /// `prefix` (the name, then the labels), after a flush.
    #[cfg(test)]
    pub(crate) fn exported(&self, prefix: &str) -> Option<f64> {
        sample(&rendered(self, &self.dir), prefix)
    }
}

/// What `/metrics` renders from `dir` after `metrics` flushes.
#[cfg(test)]
fn rendered(metrics: &FrontendMetrics, dir: &std::path::Path) -> String {
    metrics.flush().unwrap();
    let files = prometheus::read_dir_files(dir).unwrap();
    prometheus::render(&prometheus::merge(
        files
            .iter()
            .map(|(name, data)| (name.as_str(), data.as_slice())),
    ))
}

/// The value of the first sample line in `text` starting with `prefix`.
#[cfg(test)]
fn sample(text: &str, prefix: &str) -> Option<f64> {
    text.lines()
        .find(|line| line.starts_with(prefix))
        .map(|line| line.rsplit(' ').next().unwrap().parse().unwrap())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::message::finish_reason::{AbortReason, FinishKind};
    use crate::message::ids::Rid;
    use crate::message::response::ChunkExtras;

    /// A thread that panicked while holding a family's lock poisons it, but
    /// later writes and reads of the family go on.
    #[test]
    fn a_poisoned_counter_family_still_counts() {
        let counter = ExtensionCounter::register("sglang:test_poisoned_events_total", "");
        let labels = [("case", "poisoned")];
        counter.inc(&labels);
        let poisoned = std::thread::spawn(move || {
            let _held = counter.0.series.write().unwrap();
            panic!("injected panic under the series lock");
        })
        .join();
        assert!(poisoned.is_err());
        assert!(counter.0.series.is_poisoned());
        counter.inc(&labels);
        counter.inc(&[("case", "new series")]);
        assert_eq!(counter.value(&labels), Some(2));
        assert_eq!(counter.value(&[("case", "new series")]), Some(1));
        let mut entries = Vec::new();
        counter.0.entries(&mut entries);
        assert_eq!(entries.len(), 2, "both series are written");
    }

    /// One family as Python's `TokenizerMetricsCollector` registers it.
    #[derive(serde::Deserialize, Debug, PartialEq)]
    struct Spec {
        name: String,
        kind: String,
        documentation: String,
        labelnames: Vec<String>,
        buckets: Option<Vec<f64>>,
    }

    #[derive(serde::Deserialize)]
    struct Fixture {
        labels: BTreeMap<String, String>,
        families: Vec<Spec>,
    }

    /// Families Python registers that this frontend does not record yet, each
    /// for want of data the scheduler does not send it.
    const NOT_RECORDED: &[&str] = &[
        // Startup phases are reported to the main process, not the frontend.
        "sglang:startup_time_seconds",
        "sglang:startup_cuda_graph_time_seconds",
    ];

    fn fixture() -> Fixture {
        serde_json::from_str(include_str!("../../../testdata/tokenizer_metrics.json")).unwrap()
    }

    fn config(dir: &std::path::Path, labels: BTreeMap<String, String>) -> MetricsConfig {
        MetricsConfig {
            labels,
            ..MetricsConfig::for_dir(dir)
        }
    }

    fn temp_dir(name: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("frontend-metrics-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// Every family carries Python's name, type, help, label names and default
    /// buckets; every other family Python registers is listed as not recorded.
    #[test]
    fn families_match_python() {
        let fixture = fixture();
        let metrics = FrontendMetrics::new(
            &config(&temp_dir("spec"), fixture.labels.clone()),
            DisaggregationMode::Null,
        )
        .unwrap();
        let base: Vec<String> = fixture.labels.keys().cloned().collect();
        let label_names = |name: &str| {
            let extra = match name {
                "sglang:num_requests_total"
                | "sglang:prompt_tokens_total"
                | "sglang:generation_tokens_total"
                | "sglang:time_to_first_token_seconds"
                | "sglang:request_time_per_output_token_seconds"
                | "sglang:e2e_request_latency_seconds" => Some("is_streaming"),
                "sglang:cached_tokens_total" => Some("cache_source"),
                _ => None,
            };
            let mut names = base.clone();
            names.extend(extra.map(String::from));
            names
        };
        let mut ours: Vec<Spec> = metrics
            .counters()
            .into_iter()
            .map(|family| Spec {
                name: family.name.into(),
                kind: "counter".into(),
                documentation: family.help.into(),
                labelnames: label_names(family.name),
                buckets: None,
            })
            .chain(metrics.histograms().into_iter().map(|family| Spec {
                name: family.name.into(),
                kind: "histogram".into(),
                documentation: family.help.into(),
                labelnames: label_names(family.name),
                buckets: Some(family.bounds[..family.bounds.len() - 1].to_vec()),
            }))
            .collect();
        ours.sort_by(|a, b| a.name.cmp(&b.name));
        let (mut python, not_recorded): (Vec<Spec>, Vec<Spec>) = fixture
            .families
            .into_iter()
            .partition(|spec| !NOT_RECORDED.contains(&spec.name.as_str()));
        python.sort_by(|a, b| a.name.cmp(&b.name));
        for spec in &mut python {
            spec.labelnames.sort();
        }
        for spec in &mut ours {
            spec.labelnames.sort();
        }
        assert_eq!(ours, python);
        assert_eq!(not_recorded.len(), NOT_RECORDED.len());
    }

    fn request(stream: bool, priority: Option<i64>) -> GenerateRequest {
        GenerateRequest {
            rid: Rid::new(),
            stream,
            priority,
            ..Default::default()
        }
    }

    fn chunk(tokens: u64, finish_reason: Option<FinishReason>) -> ChunkEvent {
        ChunkEvent {
            prompt_tokens: 7,
            completion_tokens: tokens,
            finish_reason,
            ..Default::default()
        }
    }

    fn stop() -> Option<FinishReason> {
        Some(FinishReason::Known(FinishKind::stop(None)))
    }

    /// A terminal chunk with the given extras metadata.
    fn terminal(
        tokens: u64,
        finish_reason: Option<FinishReason>,
        extras: ChunkExtras,
    ) -> ChunkEvent {
        ChunkEvent {
            extras: Some(Box::new(extras)),
            ..chunk(tokens, finish_reason)
        }
    }

    /// The `collect_metrics` sequence: streaming TTFT on the first output,
    /// inter-token latency per new token after it, and the finished-request
    /// families at the end; a non-streaming request's first token is the
    /// terminal output less the scheduler's decode latency; cached tokens count
    /// as device hits; verify calls count from the latest output, and a
    /// label set with none has no series; a dropped call counts an abort, and
    /// a finished request once it had an output.
    #[test]
    fn records_request_lifecycles() {
        let dir = temp_dir("lifecycle");
        let labels = BTreeMap::from([
            ("engine_type".to_string(), "unified".to_string()),
            ("model_name".to_string(), "m".to_string()),
            ("priority".to_string(), String::new()),
        ]);
        let mut config = config(&dir, labels);
        config.priority_label = true;
        let metrics = Arc::new(FrontendMetrics::new(&config, DisaggregationMode::Null).unwrap());
        let created = Instant::now() - Duration::from_millis(50);

        let mut streamed = metrics.start_request(&request(true, Some(3)), created);
        streamed.observe(Some(&ResponseItem::Frame(chunk(1, None))));
        streamed.observe(Some(&ResponseItem::Frame(chunk(2, None))));
        streamed.observe(Some(&ResponseItem::Done(chunk(1, stop()))));
        streamed.call_dropped();

        let mut unary = metrics.start_request(&request(false, None), created);
        let decoded = ChunkExtras {
            decode_latency: Some(0.02),
            ..Default::default()
        };
        unary.observe(Some(&ResponseItem::Done(ChunkEvent {
            cached_tokens: 3,
            spec_verify_ct: 4,
            ..terminal(5, stop(), decoded)
        })));
        unary.call_dropped();

        let mut gone = metrics.start_request(&request(true, None), created);
        gone.observe(Some(&ResponseItem::Frame(chunk(1, None))));
        gone.call_dropped();
        let queued = metrics.start_request(&request(true, None), created);
        queued.call_dropped();

        let text = rendered(&metrics, &dir);
        std::fs::remove_dir_all(&dir).unwrap();
        // Requests and tokens by label set (labels render sorted).
        assert_eq!(
            sample(
                &text,
                r#"sglang:num_requests_total{engine_type="unified",is_streaming="true",model_name="m",priority="3"}"#
            ),
            Some(1.0)
        );
        assert_eq!(
            sample(
                &text,
                r#"sglang:generation_tokens_total{engine_type="unified",is_streaming="true",model_name="m",priority="3"}"#
            ),
            Some(4.0)
        );
        assert_eq!(
            sample(
                &text,
                r#"sglang:prompt_tokens_total{engine_type="unified",is_streaming="false",model_name="m",priority=""}"#
            ),
            Some(7.0)
        );
        assert_eq!(
            sample(
                &text,
                r#"sglang:num_aborted_requests_total{engine_type="unified",model_name="m",priority=""}"#
            ),
            Some(2.0)
        );
        // The disconnect after one output finishes as an abort with what it
        // got (no TPOT); the one before any output only counts the abort.
        let gone_labels =
            r#"{engine_type="unified",is_streaming="true",model_name="m",priority=""}"#;
        for (family, expected) in [
            ("sglang:num_requests_total", 1.0),
            ("sglang:generation_tokens_total", 1.0),
            ("sglang:e2e_request_latency_seconds_count", 1.0),
            ("sglang:request_time_per_output_token_seconds_count", 0.0),
        ] {
            assert_eq!(
                sample(&text, &format!("{family}{gone_labels}")),
                Some(expected),
                "{family}"
            );
        }
        assert_eq!(
            sample(
                &text,
                r#"sglang:cached_tokens_total{cache_source="device",engine_type="unified",model_name="m",priority=""}"#
            ),
            Some(3.0)
        );
        assert_eq!(
            sample(
                &text,
                r#"sglang:spec_verify_calls_total{engine_type="unified",model_name="m",priority=""}"#
            ),
            Some(4.0)
        );
        assert_eq!(
            text.lines()
                .filter(|line| line.starts_with("sglang:spec_verify_calls_total{"))
                .count(),
            1,
            "{text}"
        );
        // The unary request's 7 - 3, and the dropped one's 7.
        assert_eq!(
            sample(
                &text,
                r#"sglang:uncached_prompt_tokens_histogram_sum{engine_type="unified",model_name="m",priority=""}"#
            ),
            Some(11.0)
        );
        // One TTFT per label set. The unary one ends the scheduler's 20 ms
        // decode before its terminal output, its TPOT spreads them over 4 tokens.
        for labels in [
            r#"is_streaming="true",model_name="m",priority="3""#,
            r#"is_streaming="true",model_name="m",priority="""#,
            r#"is_streaming="false",model_name="m",priority="""#,
        ] {
            let prefix = format!(
                r#"sglang:time_to_first_token_seconds_count{{engine_type="unified",{labels}}}"#
            );
            assert_eq!(sample(&text, &prefix), Some(1.0), "{labels}");
        }
        let unary_labels =
            r#"{engine_type="unified",is_streaming="false",model_name="m",priority=""}"#;
        let ttft = sample(
            &text,
            &format!("sglang:time_to_first_token_seconds_sum{unary_labels}"),
        )
        .unwrap();
        let e2e = sample(
            &text,
            &format!("sglang:e2e_request_latency_seconds_sum{unary_labels}"),
        )
        .unwrap();
        assert!((e2e - ttft - 0.02).abs() < 1e-3, "ttft {ttft} e2e {e2e}");
        let tpot = sample(
            &text,
            &format!("sglang:request_time_per_output_token_seconds_sum{unary_labels}"),
        )
        .unwrap();
        assert!((tpot - 0.005).abs() < 1e-6, "{tpot}");
        // Three new tokens after the first: two frames, three observations.
        assert_eq!(
            sample(
                &text,
                r#"sglang:inter_token_latency_seconds_count{engine_type="unified",model_name="m",priority="3"}"#
            ),
            Some(3.0)
        );
        assert_eq!(
            sample(
                &text,
                r#"sglang:e2e_request_latency_seconds_count{engine_type="unified",is_streaming="false",model_name="m",priority=""}"#
            ),
            Some(1.0)
        );
        assert_eq!(
            sample(
                &text,
                r#"sglang:request_time_per_output_token_seconds_count{engine_type="unified",is_streaming="true",model_name="m",priority="3"}"#
            ),
            Some(1.0)
        );
        assert_eq!(
            sample(
                &text,
                r#"sglang:generation_tokens_histogram_bucket{engine_type="unified",le="100.0",model_name="m",priority=""}"#
            ),
            Some(2.0)
        );
    }

    /// Each request of the fixture's cache-tier frames
    /// (`testdata/frame_metadata.json`) adds its cached tokens under the
    /// `cache_source` labels Python's collector increments for it, and only
    /// those: a source is labelled once it has a hit.
    #[test]
    fn cached_tokens_split_by_source_matches_python() {
        use crate::message::response::{for_each_chunk, frame_decode_batch_cols};

        let fixture: serde_json::Value =
            serde_json::from_str(include_str!("../../../testdata/frame_metadata.json")).unwrap();
        let bytes = |hex: &serde_json::Value| -> Vec<u8> {
            let hex = hex.as_str().unwrap();
            (0..hex.len())
                .step_by(2)
                .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap())
                .collect()
        };
        for name in ["host_tier", "storage_tier"] {
            let batch = &fixture[name];
            let framed =
                frame_decode_batch_cols(&bytes(&batch["header"]), &[&bytes(&batch["data"])]);
            let mut events = Vec::new();
            assert!(for_each_chunk(&framed.slice(1..), |event| events.push(event)).ok);
            for event in events {
                let rid = event.rid.as_str().to_owned();
                // Never flushed, so the directory is not written.
                let config = config(&std::env::temp_dir(), BTreeMap::new());
                let metrics =
                    Arc::new(FrontendMetrics::new(&config, DisaggregationMode::Null).unwrap());
                let mut observed = metrics.start_request(&request(false, None), Instant::now());
                observed.observe(Some(&ResponseItem::Done(event)));
                let counted: serde_json::Map<String, serde_json::Value> = metrics
                    .cached_tokens
                    .series
                    .read()
                    .unwrap()
                    .iter()
                    .map(|(labels, counter)| {
                        let (_, source) = labels.iter().find(|(k, _)| k == "cache_source").unwrap();
                        (source.clone(), counter.0.load(Ordering::Relaxed).into())
                    })
                    .collect();
                assert_eq!(
                    serde_json::Value::Object(counted),
                    batch["cached_tokens_total"][&rid],
                    "{name} {rid}"
                );
            }
        }
    }

    /// An abort finish counts the request but no first-token time; a request
    /// the scheduler ended outside the output stream counts nothing, as
    /// Python's `_handle_abort_req`; a PD prefill server never records
    /// first-token or inter-token latency.
    #[test]
    fn aborts_and_prefill_skip_latencies() {
        let dir = temp_dir("prefill");
        let labels = BTreeMap::from([("model_name".to_string(), "m".to_string())]);
        let metrics = Arc::new(
            FrontendMetrics::new(&config(&dir, labels.clone()), DisaggregationMode::Null).unwrap(),
        );
        let abort = Some(FinishReason::Known(FinishKind::Abort(Box::new(
            AbortReason {
                message: None,
                status_code: None,
                err_type: None,
                error_frame: None,
                extra: Default::default(),
            },
        ))));
        let mut aborted = metrics.start_request(&request(true, None), Instant::now());
        aborted.observe(Some(&ResponseItem::Done(chunk(0, abort.clone()))));
        aborted.call_dropped();
        let mut rejected = metrics.start_request(&request(false, None), Instant::now());
        let outside_stream = ChunkExtras {
            abort_output: true,
            ..Default::default()
        };
        rejected.observe(Some(&ResponseItem::Done(terminal(
            0,
            abort,
            outside_stream,
        ))));
        rejected.call_dropped();
        let text = rendered(&metrics, &dir);
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!(sample(&text, "sglang:num_requests_total{"), Some(1.0));
        assert_eq!(
            sample(&text, "sglang:time_to_first_token_seconds_count{"),
            Some(0.0)
        );
        assert_eq!(sample(&text, "sglang:num_aborted_requests_total"), None);
        for family in [
            "sglang:num_requests_total",
            "sglang:e2e_request_latency_seconds_count",
            "sglang:time_to_first_token_seconds_count",
        ] {
            let prefix = format!(r#"{family}{{is_streaming="false""#);
            assert_eq!(sample(&text, &prefix), Some(0.0), "{text}");
        }

        let dir = temp_dir("prefill2");
        let metrics = Arc::new(
            FrontendMetrics::new(&config(&dir, labels), DisaggregationMode::Prefill).unwrap(),
        );
        let mut prefill = metrics.start_request(&request(true, None), Instant::now());
        prefill.observe(Some(&ResponseItem::Frame(chunk(1, None))));
        prefill.observe(Some(&ResponseItem::Done(chunk(1, stop()))));
        prefill.call_dropped();
        let text = rendered(&metrics, &dir);
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!(sample(&text, "sglang:num_requests_total{"), Some(1.0));
        for family in [
            "sglang:time_to_first_token_seconds",
            "sglang:inter_token_latency_seconds",
            "sglang:request_time_per_output_token_seconds",
        ] {
            assert!(!text.contains(family), "{text}");
        }
    }

    /// A PD decode's time to first token counts from its prefill's receipt
    /// when the router names it, and never less than from its own receipt (a
    /// prefill clock ahead of this one).
    #[test]
    fn decode_counts_time_to_first_token_from_the_prefill_receipt() {
        let dir = temp_dir("decode");
        let metrics = Arc::new(
            FrontendMetrics::new(&config(&dir, BTreeMap::new()), DisaggregationMode::Decode)
                .unwrap(),
        );
        let start = Instant::now();
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_secs_f64();
        let created = Instant::now() - Duration::from_millis(50);
        // Received 200 ms before this server (plus the time from `now` to
        // `created`), none named, a clock 10 s ahead: each adds that to its own
        // latency, between 50 ms and the time elapsed since `created`.
        for prefill_received_ts in [Some(now - 0.25), None, Some(now + 10.0)] {
            let request = GenerateRequest {
                prefill_received_ts,
                ..request(true, None)
            };
            let mut call = metrics.start_request(&request, created);
            call.observe(Some(&ResponseItem::Done(chunk(1, stop()))));
        }
        let (elapsed, sampled) = (created.elapsed(), start.elapsed());
        let text = rendered(&metrics, &dir);
        std::fs::remove_dir_all(&dir).unwrap();
        let get = |name| sample(&text, &format!(r#"sglang:{name}{{is_streaming="true"}}"#));
        assert_eq!(get("time_to_first_token_seconds_count"), Some(3.0));
        let ttft = get("time_to_first_token_seconds_sum").unwrap();
        let most = 0.2 + sampled.as_secs_f64() + 3.0 * elapsed.as_secs_f64();
        assert!((0.35 - 1e-3..=most + 1e-3).contains(&ttft), "{ttft} {most}");
    }

    /// Configured buckets replace the defaults; unsorted ones fail at startup,
    /// as prometheus_client's `Histogram` does.
    #[test]
    fn configured_buckets() {
        let dir = temp_dir("buckets");
        let mut config = config(&dir, BTreeMap::new());
        config.bucket_inter_token_latency = Some(vec![0.001, 0.5]);
        let metrics = FrontendMetrics::new(&config, DisaggregationMode::Null).unwrap();
        assert_eq!(
            &metrics.inter_token_latency.bounds[..],
            [0.001, 0.5, f64::INFINITY]
        );
        assert_eq!(
            &metrics.time_per_output_token.bounds[..],
            [0.001, 0.5, f64::INFINITY]
        );
        config.bucket_time_to_first_token = Some(vec![2.0, 1.0]);
        assert!(FrontendMetrics::new(&config, DisaggregationMode::Null).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Registered extension families are written with the frontend's own: a
    /// counter series created before its first increment reads zero, a
    /// histogram keeps its own buckets, and a gauge shows its last value with
    /// no `pid` label (merged by its least value over processes).
    #[test]
    fn extension_families_are_exported() {
        let dir = temp_dir("extension");
        let metrics =
            FrontendMetrics::new(&config(&dir, BTreeMap::new()), DisaggregationMode::Null).unwrap();
        let counter = ExtensionCounter::register(
            "sglang:test_extension_events_total",
            "Events counted by a test extension.",
        );
        counter.inc(&[("reason", "a"), ("kind", "x")]);
        // The same label set in another order is the same series.
        counter.inc(&[("kind", "x"), ("reason", "a")]);
        counter.init_series(&[("reason", "b"), ("kind", "x")]);
        assert_eq!(counter.value(&[("reason", "a"), ("kind", "x")]), Some(2));
        assert_eq!(counter.value(&[("kind", "x"), ("reason", "b")]), Some(0));
        // A read creates no series.
        assert_eq!(counter.value(&[("kind", "x"), ("reason", "c")]), None);
        let again = ExtensionCounter::register("sglang:test_extension_events_total", "Other help.");
        assert!(std::ptr::eq(again, counter));

        let histogram = ExtensionHistogram::register(
            "sglang:test_extension_seconds",
            "Durations observed by a test extension.",
            &[0.1, 1.0],
        )
        .unwrap();
        histogram.observe(&[("phase", "load")], 0.0625);
        histogram.observe(&[("phase", "load")], 0.5);
        histogram.observe(&[("phase", "load")], 4.0);
        assert_eq!(histogram.count(&[("phase", "load")]), Some(3));
        assert_eq!(histogram.sum(&[("phase", "load")]), Some(4.5625));
        assert_eq!(histogram.count(&[("phase", "never")]), None);
        assert_eq!(histogram.sum(&[("phase", "never")]), None);
        let again =
            ExtensionHistogram::register("sglang:test_extension_seconds", "Other help.", &[2.0])
                .unwrap();
        assert!(std::ptr::eq(again, histogram));
        assert!(
            ExtensionHistogram::register("sglang:test_unsorted_seconds", "Unsorted.", &[2.0, 1.0])
                .is_err()
        );
        let gauge = ExtensionGauge::register(
            "sglang:test_extension_deadline_seconds",
            "A deadline set by a test extension.",
        );
        gauge.set(&[("what", "a")], 2.5);
        gauge.set(&[("what", "a")], 4.0);
        assert_eq!(gauge.value(&[("what", "a")]), Some(4.0));
        assert_eq!(gauge.value(&[("what", "b")]), None);
        let again = ExtensionGauge::register("sglang:test_extension_deadline_seconds", "Other.");
        assert!(std::ptr::eq(again, gauge));

        let text = rendered(&metrics, &dir);
        std::fs::remove_dir_all(&dir).unwrap();
        assert!(
            text.contains("# TYPE sglang:test_extension_events_total counter"),
            "{text}"
        );
        assert_eq!(
            sample(
                &text,
                r#"sglang:test_extension_events_total{kind="x",reason="a"}"#
            ),
            Some(2.0)
        );
        assert_eq!(
            sample(
                &text,
                r#"sglang:test_extension_events_total{kind="x",reason="b"}"#
            ),
            Some(0.0)
        );
        let events = text
            .lines()
            .filter(|line| line.starts_with("sglang:test_extension_events_total{"))
            .count();
        assert_eq!(events, 2, "{text}");
        assert!(
            text.contains("# TYPE sglang:test_extension_seconds histogram"),
            "{text}"
        );
        for (le, count) in [("0.1", 1.0), ("1.0", 2.0), ("+Inf", 3.0)] {
            let bucket =
                format!(r#"sglang:test_extension_seconds_bucket{{le="{le}",phase="load"}}"#);
            assert_eq!(sample(&text, &bucket), Some(count), "{bucket}: {text}");
        }
        assert_eq!(
            sample(
                &text,
                r#"sglang:test_extension_seconds_count{phase="load"}"#
            ),
            Some(3.0)
        );
        assert!(
            text.contains("# TYPE sglang:test_extension_deadline_seconds gauge"),
            "{text}"
        );
        assert_eq!(
            sample(
                &text,
                r#"sglang:test_extension_deadline_seconds{what="a"} "#
            ),
            Some(4.0),
            "{text}"
        );
    }

    /// A stage queue's depth is read at each flush, without keeping the queue
    /// open, and a generation refused on a full queue counts under its stage,
    /// every stage from zero.
    #[test]
    fn queue_depth_and_full_queue_refusals() {
        let dir = temp_dir("queues");
        let metrics = Arc::new(
            FrontendMetrics::new(&config(&dir, BTreeMap::new()), DisaggregationMode::Null).unwrap(),
        );
        let (tx, rx) = flume::bounded::<u8>(4);
        metrics.watch_queues(vec![("intake", queue_len(tx.downgrade()))]);
        let depth = r#"sglang:frontend_queue_depth{stage="intake"}"#;
        assert_eq!(metrics.exported(depth), Some(0.0));
        tx.send(1).unwrap();
        tx.send(2).unwrap();
        assert_eq!(metrics.exported(depth), Some(2.0));
        rx.recv().unwrap();
        assert_eq!(metrics.exported(depth), Some(1.0));
        drop(tx);
        assert!(rx.is_disconnected());

        let refused = || {
            QueueStage::ALL.map(|stage| {
                metrics.exported(&format!(
                    r#"sglang:frontend_queue_full_total{{stage="{}"}}"#,
                    stage.label()
                ))
            })
        };
        assert_eq!(refused(), [Some(0.0); 4]);
        let mut call = metrics.start_request(&request(false, None), Instant::now());
        call.observe(Some(&ResponseItem::Error(Error::Disconnected)));
        assert_eq!(refused(), [Some(0.0); 4]);
        let mut call = metrics.start_request(&request(true, None), Instant::now());
        call.observe(Some(&ResponseItem::Error(Error::QueueFull(QueueStage::Mm))));
        assert_eq!(refused(), [Some(0.0), Some(1.0), Some(0.0), Some(0.0)]);
        let mut call = metrics.start_request(&request(true, None), Instant::now());
        call.observe(Some(&ResponseItem::Error(Error::MmFamilyShed)));
        assert_eq!(refused(), [Some(0.0), Some(1.0), Some(0.0), Some(1.0)]);
        let mut call = metrics.start_request(&request(true, None), Instant::now());
        call.observe(Some(&ResponseItem::Error(Error::MmOffloadFull)));
        assert_eq!(refused(), [Some(0.0), Some(2.0), Some(0.0), Some(1.0)]);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
