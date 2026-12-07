//! Thread-group machinery: the frontend's CPU set and the pinned-thread
//! spawners (for [`Runnable`] stages) used by `runtime::start`.
//!
//! Adding a new thread group (encoder, weight loader, KV-cache offloader, …) is
//! two small steps and no spawn boilerplate:
//!   1. a struct implementing [`Runnable`];
//!   2. one [`spawn_pool`] call (N workers, or 1 for a singleton stage).

use std::any::Any;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, LazyLock};
use std::thread::JoinHandle;
use std::time::Duration;

use rustix::thread::{CpuSet, sched_setaffinity};

use super::runtime::Runnable;
use crate::api_server::core::ExtensionCounter;
use crate::message::config::{MetricsConfig, RuntimeConfig};

/// Panics in the threads [`spawn_pool`] started, by pool and by kind
/// ([`PanicKind`]).
static THREAD_PANICS: LazyLock<&'static ExtensionCounter> = LazyLock::new(|| {
    ExtensionCounter::register(
        "sglang:frontend_thread_panics_total",
        "Number of panics in frontend runtime threads.",
    )
});

/// What a counted panic did: the counter's `kind` label.
#[derive(Clone, Copy)]
enum PanicKind {
    /// It ended a stage thread.
    ThreadDeath,
    /// A pool worker caught it around one request and kept serving.
    Request,
}

impl PanicKind {
    const ALL: [Self; 2] = [Self::ThreadDeath, Self::Request];

    fn label(self) -> &'static str {
        match self {
            Self::ThreadDeath => "thread_death",
            Self::Request => "request",
        }
    }
}

/// The panics of the threads [`spawn_pool`] started.
///
/// A stage that dies of a panic is not restarted (every request routed to a
/// dead detokenizer shard fails, say), so health answers 503 from then on,
/// for the orchestrator to take the server out of rotation and replace it.
/// A stage the server cannot serve without ([`Runnable::FATAL_ON_PANIC`]) is
/// also reported as a fatal failure, for the launching process to take the
/// server down at once. A panic a pool worker catches around one request
/// fails only that request: the worker keeps serving, and health is not
/// affected.
#[derive(Default)]
pub(crate) struct ThreadPanics {
    /// The frontend metric labels (`tokenizer_metric_labels()`) on the
    /// counter's series.
    labels: Vec<(String, String)>,
    thread_died: AtomicBool,
    /// Where a fatal panic is reported (see `Runtime::wait_fatal_failure`).
    fatal_failure: Option<flume::Sender<String>>,
}

impl ThreadPanics {
    pub(crate) fn new(
        metrics: Option<&MetricsConfig>,
        fatal_failure: Option<flume::Sender<String>>,
    ) -> Self {
        let labels = metrics.map(|config| config.labels.clone().into_iter().collect());
        Self {
            labels: labels.unwrap_or_default(),
            thread_died: AtomicBool::new(false),
            fatal_failure,
        }
    }

    /// Whether a stage thread died of a panic.
    pub(crate) fn thread_died(&self) -> bool {
        self.thread_died.load(Ordering::SeqCst)
    }

    fn series_labels<'a>(&'a self, pool: &'a str, kind: PanicKind) -> Vec<(&'a str, &'a str)> {
        self.labels
            .iter()
            .map(|(name, value)| (name.as_str(), value.as_str()))
            .chain([("thread_pool", pool), ("kind", kind.label())])
            .collect()
    }

    /// A stage thread of pool `pool` died of a panic with `payload`. Nothing
    /// restarts it, so health fails from here on.
    pub(crate) fn record_thread_death(&self, pool: &str, payload: &(dyn Any + Send)) {
        // Latched first: once the panic is counted, health already fails.
        self.thread_died.store(true, Ordering::SeqCst);
        tracing::error!(
            thread = current_thread_name(),
            panic = panic_message(payload),
            "frontend thread died of a panic; health now answers 503"
        );
        THREAD_PANICS.inc(&self.series_labels(pool, PanicKind::ThreadDeath));
    }

    /// A stage the server cannot serve without died of a panic: recorded as
    /// by [`Self::record_thread_death`], and reported as a fatal failure.
    pub(crate) fn record_fatal_thread_death(&self, pool: &str, payload: &(dyn Any + Send)) {
        self.record_thread_death(pool, payload);
        if let Some(failure) = &self.fatal_failure {
            let thread = current_thread_name();
            let message = panic_message(payload);
            // Never blocks: a failure already reported takes the server down.
            let _ = failure.try_send(format!("frontend thread {thread} panicked: {message}"));
        }
    }

    /// A worker of pool `pool` caught a panic with `payload` around one
    /// request, which fails; the worker keeps serving, and health is not
    /// affected.
    pub(crate) fn record_request_panic(&self, pool: &str, payload: &(dyn Any + Send)) {
        tracing::error!(
            thread = current_thread_name(),
            panic = panic_message(payload),
            "frontend thread panicked on a request; the request failed and the thread goes on"
        );
        THREAD_PANICS.inc(&self.series_labels(pool, PanicKind::Request));
    }
}

fn current_thread_name() -> String {
    std::thread::current()
        .name()
        .unwrap_or("unnamed")
        .to_owned()
}

fn panic_message(payload: &(dyn Any + Send)) -> &str {
    payload
        .downcast_ref::<&str>()
        .copied()
        .or_else(|| payload.downcast_ref::<String>().map(String::as_str))
        .unwrap_or("non-string panic payload")
}

/// The CPU set every frontend thread runs on, from `cores` (`None`/empty →
/// run unpinned). The caller (Python `_partition_cores`) passes this rank's
/// NUMA-local cores minus the scheduler's reserved launch cores, so the set
/// keeps the frontend off the scheduler.
///
/// All thread groups share the set instead of owning one core each. A thread
/// pinned to a single core can't migrate: when anything else runs there (the
/// MM workers' decoder threads, which float over this set, or another
/// process), it waits in that core's run queue while the rest of the set
/// idles, and every stream it serves stalls with it. On a shared set the
/// kernel wakes it on any idle core.
pub(super) fn frontend_cpu_set(cfg: &RuntimeConfig) -> Option<CpuSet> {
    let cores = cfg.rust_server_args.cores.as_deref().unwrap_or_default();
    let mut set = CpuSet::new();
    for &core in cores {
        if core < CpuSet::MAX_CPU {
            set.set(core);
        } else {
            tracing::warn!(core, "frontend core id out of range; ignored");
        }
    }
    (set.count() > 0).then_some(set)
}

/// Pin the calling thread to `cpus` if a set was given (no-op otherwise).
pub(super) fn pin_current(cpus: Option<&CpuSet>) {
    if let Some(set) = cpus
        && let Err(error) = sched_setaffinity(None, set)
    {
        tracing::warn!(%error, "could not pin a frontend thread to the frontend cores");
    }
}

/// Spawn a single [`Runnable`] stage of pool `pool` on thread `thread`,
/// optionally pinned; a panic ending it is recorded in `panics`. Used by
/// [`spawn_pool`]; every group goes through the pool spawner now.
fn spawn_stage<R: Runnable>(
    pool: &str,
    thread: String,
    cpus: Option<CpuSet>,
    stage: R,
    panics: Arc<ThreadPanics>,
    threads: &mut Vec<JoinHandle<()>>,
) {
    let pool = pool.to_string();
    let handle = std::thread::Builder::new()
        .name(thread)
        .spawn(move || {
            pin_current(cpus.as_ref());
            // Nothing observes the stage after a panic, so the state it
            // leaves half-updated is never read.
            if let Err(payload) = catch_unwind(AssertUnwindSafe(move || stage.run())) {
                if R::FATAL_ON_PANIC {
                    panics.record_fatal_thread_death(&pool, &*payload);
                } else {
                    panics.record_thread_death(&pool, &*payload);
                }
            }
        })
        .expect("spawn stage");
    threads.push(handle);
}

/// Spawn a pool of `count` [`Runnable`] workers, each pinned to `cpus` (when
/// given) and named `{name}-{i}`, their panics recorded in `panics`.
/// `build(i)` constructs worker `i` — cloning shared handles, or moving a
/// per-worker resource out of a captured iterator.
pub(super) fn spawn_pool<R, F>(
    name: &str,
    cpus: Option<CpuSet>,
    count: usize,
    panics: &Arc<ThreadPanics>,
    threads: &mut Vec<JoinHandle<()>>,
    mut build: F,
) where
    R: Runnable,
    F: FnMut(usize) -> R,
{
    // A rate over the counter starts from a zero series, not a missing one.
    for kind in PanicKind::ALL {
        THREAD_PANICS.init_series(&panics.series_labels(name, kind));
    }
    for i in 0..count {
        let thread = format!("{name}-{i}");
        spawn_stage(name, thread, cpus, build(i), panics.clone(), threads);
    }
}

/// Join every handle, giving up after `timeout`.
pub(super) fn join_all_with_timeout(handles: Vec<JoinHandle<()>>, timeout: Duration) -> bool {
    if handles.is_empty() {
        return true;
    }
    let (done_tx, done_rx) = std::sync::mpsc::channel::<()>();
    std::thread::spawn(move || {
        for h in handles {
            let _ = h.join();
        }
        let _ = done_tx.send(());
    });
    done_rx.recv_timeout(timeout).is_ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A stage that dies of a panic fails health and counts once, in its
    /// pool's `thread_death` series; its `request` series starts at zero.
    #[test]
    fn a_stage_dying_of_a_panic_is_recorded() {
        struct Dies;
        impl Runnable for Dies {
            fn run(self) {
                panic!("injected stage panic")
            }
        }
        let pool = "test-dying-stage";
        let panics = Arc::new(ThreadPanics::default());
        let mut threads = Vec::new();
        spawn_pool(pool, None, 1, &panics, &mut threads, |_| Dies);
        for thread in threads {
            thread.join().expect("the panic is caught");
        }
        assert!(panics.thread_died(), "health fails");
        let series = |kind| THREAD_PANICS.value(&panics.series_labels(pool, kind));
        assert_eq!(series(PanicKind::ThreadDeath), Some(1));
        assert_eq!(series(PanicKind::Request), Some(0));
    }

    /// A panic caught around a request counts in the `request` series and
    /// leaves health alone.
    #[test]
    fn a_request_panic_counts_without_failing_health() {
        let pool = "test-request-panic";
        let panics = ThreadPanics::default();
        panics.record_request_panic(pool, &"injected request panic");
        assert!(!panics.thread_died(), "health is not affected");
        let series = |kind| THREAD_PANICS.value(&panics.series_labels(pool, kind));
        assert_eq!(series(PanicKind::Request), Some(1));
        assert_eq!(series(PanicKind::ThreadDeath), None);
    }
}
