//! Runtime bootstrap: wires channels, pins the frontend threads, starts the
//! tokio API server, and returns a handle the Python boundary uses for
//! `recv_requests` and `push_decode_result_batch`.
//!
//! Thread layout (every pinned thread shares one CPU set, see
//! [`frontend_cpu_set`]):
//!   * API transports — one tokio multi-thread runtime (I/O bound), pinned
//!   * Tokenizer      — N pinned OS threads (CPU bound)
//!   * Detokenizer    — M pinned OS threads (CPU bound)
//!   * To_scheduler   — 1 pinned thread driving the FSM
//!   * From_scheduler — 1 pinned thread draining the scheduler → detok shards
//!   * MM workers     — K unpinned OS threads, spawned late via
//!     [`Runtime::start_mm_workers`] (multimodal models only)
//!
//! Keeping CPU-bound tokenize/detokenize off the async executor avoids stalling
//! the HTTP/gRPC worker threads.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

use crate::HttpLayer;
use crate::message::config::RuntimeConfig;
use crate::message::detok::DetokMsg;

use super::threads::{
    ThreadPanics, frontend_cpu_set, join_all_with_timeout, pin_current, spawn_pool,
};
use crate::tokenizer_manager::channel::{
    FromSchedulerRx, FromSchedulerTx, ToSchedulerRx, ToSchedulerTx, from_scheduler, to_scheduler,
};
use crate::tokenizer_manager::wiring::{Senders, TmEvent};
use crate::utils::sock::bind_tcp_listener;
use crate::{
    api_server, tokenizer_manager, tokenizer_manager::detokenizer, tokenizer_manager::tokenizer,
};

/// A pipeline stage that owns its channel handles + config and runs a blocking
/// loop until its inbox closes.
pub trait Runnable: Send + 'static {
    /// Whether a panic ending this stage leaves the server unable to serve
    /// any request, so that it is reported as a fatal failure (see
    /// [`Runtime::wait_fatal_failure`]) rather than only failing health.
    const FATAL_ON_PANIC: bool = false;

    fn run(self);
}

#[cfg(feature = "test-support")]
pub mod test_support;

/// Live runtime. Held by the pyo3 bridge; the Python boundary reads the `to_scheduler_rx` channel,
/// and write to `from_scheduler_tx` channel. `request_shutdown` (also run on `Drop`) stops every stage.
pub struct Runtime {
    pub to_scheduler_rx: ToSchedulerRx,
    pub from_scheduler_tx: FromSchedulerTx,
    /// Wiring for the late-spawned MM pool ([`Runtime::start_mm_workers`]).
    mm_wiring: crate::multi_modality::worker::MmWiring,
    /// The shared core, which runs the MM pool processor's media hooks.
    core: crate::api_server::handlers::CoreHandle,
    /// Intake's generation push count (see [`crate::Server::pushed_counters`]).
    pub(crate) pushed: Arc<crate::tokenizer_manager::channel::PushedCounters>,
    /// Worker join handles, joined by `request_shutdown` / `Drop`.
    threads: Mutex<Vec<JoinHandle<()>>>,
    /// Where the workers' panics are recorded, for health to read.
    thread_panics: Arc<ThreadPanics>,
    /// The single shutdown sender.
    shutdown_tx: Mutex<Option<flume::Sender<()>>>,
    /// Disconnects with `shutdown_tx`, ending a [`Runtime::wait_fatal_failure`].
    shutdown_rx: flume::Receiver<()>,
    /// A fatal failure (see [`Runtime::wait_fatal_failure`]); the first one
    /// is kept.
    fatal_failure_rx: flume::Receiver<String>,
    /// Set once the API listeners have closed and the drain's end is no
    /// longer held (see [`Runtime::hold_drain_end`]).
    listeners_closed: Arc<AtomicBool>,
    /// Set once the API listeners have stopped serving and closed, held or not.
    own_listeners_closed: Arc<AtomicBool>,
    drain_end_gate: Arc<DrainEndGate>,
    /// Where to report a drain's listeners closing (see
    /// [`Runtime::drain_signal_fd`]).
    drain_notify: Arc<std::sync::OnceLock<String>>,
}

/// [`Runtime::drain_state`] bit: a drain has begun.
pub const DRAIN_DRAINING: u8 = 1;
/// [`Runtime::drain_state`] bit: the drain was begun forced
/// (`SGLANG_FORCE_SHUTDOWN`); a failed health probe does not set it.
pub const DRAIN_FORCE_REQUESTED: u8 = 2;
/// [`Runtime::drain_state`] bit: this runtime's own listeners have closed,
/// whether or not the drain's end is held.
pub const DRAIN_CLOSED: u8 = 4;

/// Holds a drain's end past the listeners' close until released (see
/// [`Runtime::hold_drain_end`]).
#[derive(Default)]
struct DrainEndGate {
    held: AtomicBool,
    released: AtomicBool,
    changed: tokio::sync::Notify,
}

impl DrainEndGate {
    fn release(&self) {
        self.released.store(true, Ordering::SeqCst);
        self.changed.notify_waiters();
    }

    async fn released(&self) {
        loop {
            // Register before checking, so a release between the check and
            // the await still wakes this waiter.
            let notified = self.changed.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            if self.released.load(Ordering::SeqCst) {
                return;
            }
            notified.await;
        }
    }
}

/// Deadline for joining worker threads on shutdown. Past it we abandon the join
/// so process teardown can't deadlock on a worker that somehow failed to exit.
const SHUTDOWN_JOIN_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(5);

impl Runtime {
    /// The crash dump's requests (`None` without `--crash-dump-folder`).
    pub fn crash_dump_snapshot(&self) -> Option<Vec<u8>> {
        self.core.crash_dump_snapshot()
    }

    /// Block until a request dump is due, or until the runtime shuts down and
    /// none is left to write (`None`).
    pub(crate) fn wait_request_dump(&self) -> Option<crate::api_server::core::RequestDump> {
        let waiting = self.core.waiting_request_dumps()?;
        if let Ok(dump) = waiting.try_recv() {
            return Some(dump);
        }
        flume::Selector::new()
            .recv(waiting, |dump| dump.ok())
            .recv(&self.shutdown_rx, |_| None)
            .wait()
    }

    /// Build the family context from `spec` and spawn `workers`
    /// `mm-worker-{i}` threads into the shutdown join set — late, once Python
    /// has built the mm spec (`Server.start_mm_workers`).
    ///
    /// Deliberately unpinned: the threads inherit the launch thread's affinity,
    /// already narrowed by `RustServer.launch` to the server cores, so bursty
    /// MM preprocessing floats over that whole set (rather than owning cores
    /// that idle between bursts) and never preempts the scheduler's reserved
    /// cores.
    pub fn start_mm_workers(
        &self,
        spec: crate::message::config::MmSpec,
        workers: usize,
    ) -> Result<(), String> {
        let ctx = Arc::new(
            crate::multi_modality::worker::MmContext::new(spec, self.mm_wiring.tokenizer.clone())?
                .with_limits(self.mm_wiring.limits.clone()),
        );
        self.spawn_mm_pool(workers, ctx);
        Ok(())
    }

    /// Start the shared worker pool with a processor supplied by an external
    /// model package. `feature_shm` is that package's `_use_feature_shm`
    /// answer: place feature tensors in POSIX shm for the TP broadcast.
    pub fn start_mm_workers_with_processor(
        &self,
        processor: Arc<dyn crate::multi_modality::worker::MmProcessor>,
        workers: usize,
        feature_shm: bool,
    ) {
        let ctx = Arc::new(
            crate::multi_modality::worker::MmContext::with_processor(processor, feature_shm)
                .with_limits(self.mm_wiring.limits.clone()),
        );
        self.spawn_mm_pool(workers, ctx);
    }

    /// The workers, and the processor's feature publishers
    /// (`mm-publisher-{i}`, see `MmProcessor::feature_publishers`), likewise
    /// unpinned.
    fn spawn_mm_pool(&self, workers: usize, ctx: Arc<crate::multi_modality::worker::MmContext>) {
        use crate::multi_modality::worker::{
            MM_PUBLISHER_POOL, MM_WORKER_POOL, MmPublisher, MmWorker, OffloadLane,
        };
        if !self.core.set_mm_processor(ctx.processor.clone()) {
            tracing::warn!("MM workers started again; keeping the first pool");
            return;
        }
        let workers = workers.max(1);
        // The installed processor's limit, which admission also reads.
        let offload = self.core.mm_offload_limit().map(|limit| {
            OffloadLane::new(
                self.mm_wiring.runtime.clone(),
                limit.min(self.mm_wiring.stage_channel_cap).max(1),
            )
        });
        let mut threads = self.threads.lock().unwrap();
        let publishers = ctx.processor.feature_publishers();
        let publish_tx = (publishers > 0).then(|| {
            // A worker hands a request on without waiting unless each
            // worker's last one still waits for a publisher.
            let (publish_tx, publish_rx) = flume::bounded(workers);
            spawn_pool(
                MM_PUBLISHER_POOL,
                None,
                publishers,
                &self.thread_panics,
                &mut threads,
                |_| {
                    MmPublisher::new(
                        publish_rx.clone(),
                        self.mm_wiring.tm_tx.clone(),
                        ctx.clone(),
                        self.thread_panics.clone(),
                    )
                },
            );
            publish_tx
        });
        spawn_pool(
            MM_WORKER_POOL,
            None,
            workers,
            &self.thread_panics,
            &mut threads,
            |_| {
                let worker = MmWorker::new(
                    self.mm_wiring.mm_rx.clone(),
                    self.mm_wiring.tm_tx.clone(),
                    ctx.clone(),
                    self.thread_panics.clone(),
                );
                let worker = match &publish_tx {
                    Some(publish_tx) => worker.publishing_to(publish_tx.clone()),
                    None => worker,
                };
                match &offload {
                    Some(lane) => worker.offloading(lane.clone()),
                    None => worker,
                }
            },
        );
    }

    /// Block until the server fails fatally, returning the error, or until
    /// the runtime shuts down (`None`). A failure is a failed startup warmup,
    /// or the panic of a stage the server cannot serve without (see
    /// [`Runnable::FATAL_ON_PANIC`]). The launching process takes the server
    /// down on a failure, as Python's server does after a failed warmup or a
    /// crashed scheduler.
    pub fn wait_fatal_failure(&self) -> Option<String> {
        flume::Selector::new()
            .recv(&self.fatal_failure_rx, |failure| failure.ok())
            .recv(&self.shutdown_rx, |_| None)
            .wait()
    }

    /// Begin the graceful drain (see `CoreHandle::begin_drain`): health
    /// answers 503, requests are still admitted, and the listeners close once
    /// none is left in flight. `force` closes them without waiting.
    pub fn begin_drain(&self, force: bool) {
        self.core.begin_drain(force);
    }

    /// Prefill/Decode scheduler quiescence (see
    /// [`CoreHandle::report_scheduler_idle`]).
    pub fn report_scheduler_idle(&self, idle: bool) {
        self.core.report_scheduler_idle(idle);
    }

    /// Start a scheduler intake poll before releasing any pipeline guards.
    /// Python may report idle again only after an empty, fully-idle poll.
    pub fn recv_requests(
        &self,
        max: usize,
    ) -> (Vec<crate::message::request::SchedulerRequest>, Option<bool>) {
        let mut requests = self.to_scheduler_rx.drain(max);
        let previous_idle = self.core.finish_scheduler_poll(
            requests
                .iter_mut()
                .filter_map(|request| request.pipeline_guard.take()),
        );
        (requests, previous_idle)
    }

    /// Python's `--warmups` finished (see [`CoreHandle::finish_custom_warmups`]).
    pub fn finish_custom_warmups(&self) {
        self.core.finish_custom_warmups();
    }

    /// Whether a drain has begun and every listener has since closed, its
    /// end released if held: the scheduler may stop. The other stages keep
    /// running until [`Runtime::request_shutdown`].
    pub fn drain_complete(&self) -> bool {
        self.core.is_draining() && self.listeners_closed.load(Ordering::SeqCst)
    }

    /// The drain's progress as `DRAIN_*` bits, for the caller to share with
    /// the runtimes of the other attention-DP ranks.
    pub fn drain_state(&self) -> u8 {
        let mut state = 0;
        if self.core.is_draining() {
            state |= DRAIN_DRAINING;
        }
        if self.core.is_drain_forced() {
            state |= DRAIN_FORCE_REQUESTED;
        }
        if self.own_listeners_closed.load(Ordering::SeqCst) {
            state |= DRAIN_CLOSED;
        }
        state
    }

    /// Hold the end of every later graceful drain until
    /// [`Runtime::release_drain_end`]: the listeners still close once their
    /// requests drained, but [`Runtime::drain_complete`], the scheduler
    /// wake-up and the drain-ended datagram wait for the release. For DP rank
    /// 0, whose drain end stops the schedulers of every DP rank, so that the
    /// other DP ranks' listeners finish their requests first. A forced drain
    /// (or a failed health probe), even one forced mid-hold, does not wait,
    /// as Python's does not. While held, connections left open past the
    /// graceful-close timeout stay open until the release. Must be called
    /// before any drain begins.
    pub fn hold_drain_end(&self) -> Result<(), String> {
        if self.core.is_draining() {
            return Err("a drain has already begun".into());
        }
        self.drain_end_gate.held.store(true, Ordering::SeqCst);
        Ok(())
    }

    /// Release a held drain end (see [`Runtime::hold_drain_end`]); latched,
    /// so a release before the listeners closed ends the drain as they close.
    /// Ignored, returning `false`, unless a drain has begun, so it can never
    /// pre-release a later drain.
    pub fn release_drain_end(&self) -> bool {
        if !self.core.is_draining() {
            return false;
        }
        self.drain_end_gate.release();
        true
    }

    /// A pipe whose write end the caller installs as its signal wakeup fd
    /// (Python's `signal.set_wakeup_fd`, which writes each caught signal's
    /// number as one byte): `signum` begins the drain from a thread of this
    /// runtime, so a scheduler thread blocked in a GPU call or collective
    /// cannot delay it. Returns the write end, which stays open for the life
    /// of the process; the watcher thread is detached, since it may block
    /// until then.
    ///
    /// When the drain's listeners have closed, a datagram goes to the
    /// abstract Unix socket `notify`, if given: the launching process's
    /// positive signal that the drain ended, even while the scheduler thread
    /// is wedged.
    pub fn drain_signal_fd(
        &self,
        signum: u8,
        force: bool,
        notify: Option<String>,
    ) -> std::io::Result<std::os::fd::OwnedFd> {
        use std::io::Read;

        let (read, write) = rustix::pipe::pipe_with(rustix::pipe::PipeFlags::CLOEXEC)?;
        // Python requires a non-blocking wakeup fd.
        rustix::fs::fcntl_setfl(&write, rustix::fs::OFlags::NONBLOCK)?;
        let core = self.core.clone();
        std::thread::Builder::new()
            .name("drain-signal".into())
            .spawn(move || {
                let mut read = std::fs::File::from(read);
                let mut buf = [0u8; 64];
                loop {
                    match read.read(&mut buf) {
                        Ok(0) => return, // every write end closed
                        Ok(n) if buf[..n].contains(&signum) => core.begin_drain(force),
                        Ok(_) => {}
                        // Python's signal handlers are installed without
                        // SA_RESTART, so any caught signal can interrupt this.
                        Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
                        Err(e) => {
                            tracing::error!(error = %e, "drain signal watcher stopped");
                            return;
                        }
                    }
                }
            })?;
        if let Some(name) = notify {
            let _ = self.drain_notify.set(name.clone());
            self.core
                .install_shutdown_owner(force, move || notify_launcher(&name, b"rpc-started"));
        }
        Ok(write)
    }

    /// Stop the runtime and join every worker thread (with a bounded wait).
    pub fn request_shutdown(&self) {
        drop(self.shutdown_tx.lock().unwrap().take());
        // Idempotent: a `Drop` after an explicit shutdown finds nothing to join.
        let handles = std::mem::take(&mut *self.threads.lock().unwrap());
        if !join_all_with_timeout(handles, SHUTDOWN_JOIN_TIMEOUT) {
            tracing::warn!(
                "shutdown: workers did not exit within {SHUTDOWN_JOIN_TIMEOUT:?}; abandoning join"
            );
        }
        crate::api_server::core::flush_request_log();
    }
}

impl Drop for Runtime {
    fn drop(&mut self) {
        self.request_shutdown();
    }
}

/// A successful send queues the datagram on the launcher's bound socket.
fn notify_launcher(name: &str, payload: &[u8]) -> std::io::Result<()> {
    use std::os::linux::net::SocketAddrExt;
    use std::os::unix::net::{SocketAddr, UnixDatagram};

    let addr = SocketAddr::from_abstract_name(name)?;
    let socket = UnixDatagram::unbound()?;
    socket.set_nonblocking(true)?;
    socket.send_to_addr(payload, &addr)?;
    Ok(())
}

/// Boot the whole frontend, `http_layer` wrapping the HTTP app (see
/// [`HttpLayer`]). Returns once threads are spawned (non-blocking).
/// `Err` on a startup misconfiguration (e.g. no tokenizer for a non-skip server).
pub fn start(cfg: RuntimeConfig, http_layer: Option<HttpLayer>) -> Result<Runtime, String> {
    crate::message::info::InternalState::check_registered_keys(&cfg.server_info_state_keys)?;
    let (shutdown_tx, shutdown_rx) = flume::unbounded::<()>();
    let (fatal_failure_tx, fatal_failure_rx) = flume::bounded::<String>(1);
    let mut threads = Vec::new();
    let panics = Arc::new(ThreadPanics::new(
        cfg.server_args.metrics.as_ref(),
        Some(fatal_failure_tx.clone()),
    ));
    let cpus = frontend_cpu_set(&cfg);
    // Validated before anything is spawned, so a bad bucket list fails startup
    // cleanly.
    let metrics = match &cfg.server_args.metrics {
        Some(config) => Some(Arc::new(crate::api_server::core::FrontendMetrics::new(
            config,
            cfg.server_args.disaggregation_mode,
        )?)),
        None => None,
    };

    // --- rings (Rust ↔ Python) ---
    let (to_scheduler_tx, to_scheduler_rx): (ToSchedulerTx, ToSchedulerRx) =
        to_scheduler(cfg.rust_server_args.to_scheduler_cap);
    // Intake's generation push count, which `/v1/loads` reports against the
    // scheduler's snapshot.
    let pushed = to_scheduler_tx.pushed();
    let (from_scheduler_tx, from_scheduler_rx): (FromSchedulerTx, FromSchedulerRx) =
        from_scheduler(cfg.rust_server_args.from_scheduler_cap);

    // --- inter-stage channels ---
    let (tok_manager_tx, tok_manager_rx) =
        flume::bounded::<TmEvent>(cfg.rust_server_args.stage_channel_cap);
    let (tokenizer_tx, tokenizer_rx) =
        flume::bounded::<crate::message::request::Request>(cfg.rust_server_args.stage_channel_cap);
    // Encoding → MM worker pool. Bounded like the other stage edges so a slow
    // pool back-pressures instead of buffering unboundedly; its own bound
    // when `SGLANG_MM_QUEUE_CAPACITY` sets one.
    let (mm_worker_tx, mm_worker_rx) = flume::bounded::<crate::message::request::Request>(
        cfg.server_args
            .mm_queue_capacity_or(cfg.rust_server_args.stage_channel_cap),
    );
    let detokenizer_worker_num = cfg.server_args.detokenizer_worker_num;
    let mut detokenizer_tx = Vec::with_capacity(detokenizer_worker_num);
    let mut detokenizer_rx = Vec::with_capacity(detokenizer_worker_num);
    for _ in 0..detokenizer_worker_num {
        let (tx, rx) = flume::bounded::<DetokMsg>(cfg.rust_server_args.stage_channel_cap);
        detokenizer_tx.push(tx);
        detokenizer_rx.push(rx);
    }

    if let Some(metrics) = &metrics {
        use crate::api_server::core::queue_len;
        metrics.watch_queues(vec![
            ("intake", queue_len(tok_manager_tx.downgrade())),
            ("tokenizer", queue_len(tokenizer_tx.downgrade())),
            ("mm", queue_len(mm_worker_tx.downgrade())),
            ("scheduler", queue_len(to_scheduler_tx.downgrade())),
        ]);
    }

    // Aborts get their own UNBOUNDED lane: on the bounded inbox they are dropped
    // exactly under the overload that makes them necessary (see `Senders::abort`).
    let (abort_tx, abort_rx) = flume::unbounded::<crate::tokenizer_manager::wiring::AbortSource>();
    let senders = Senders {
        tok_manager_tx: tok_manager_tx.clone(),
        abort_tx: abort_tx.clone(),
        tokenizer_tx,
        detokenizer_tx,
    };

    // `skip_tokenizer_init`: clients send token ids and receive token ids — no
    // tokenizer is loaded, and the server emits raw `output_ids` (no decode).
    let skip_tokenizer_init = cfg.server_args.skip_tokenizer_init;

    // The same instance is shared by the tokenizer pool (encode), the OpenAI chat
    // layer and the detok shards (decode); `None` only under `skip_tokenizer_init`.
    let tokenizer = tokenizer::load_tokenizer(
        // Empty only in standalone (test) configs (the Python handoff always
        // resolves it); empty → no tokenizer, allowed only under
        // `skip_tokenizer_init`.
        (!cfg.server_args.tokenizer_path.is_empty()).then_some(&*cfg.server_args.tokenizer_path),
        cfg.server_args.revision.as_deref(),
        &cfg.server_args.tokenizer_backend,
        skip_tokenizer_init,
    )?
    .map(Arc::new);
    let dyn_tokenizer = tokenizer.as_ref().map(|t| t.tokenizer().clone());
    // Default: a real tokenizer decodes to text, with byte tables when they pass
    // their startup check, which is slow too, so it also runs before the ports
    // are bound. `None` (→ `Skip`, raw `output_ids`) only happens under
    // `skip_tokenizer_init` — `load_tokenizer` rejects a non-skip server with no
    // tokenizer.
    let detokenizer_backend = match &dyn_tokenizer {
        Some(t) => detokenizer::DetokenizerBackend::for_tokenizer(
            t.clone(),
            &cfg.server_args.tokenizer_path,
            cfg.server_args.revision.as_deref(),
            crate::tokenizer_manager::byte_tables::enabled(),
        ),
        None => detokenizer::DetokenizerBackend::Skip,
    };
    let mm_tokenizer = tokenizer.clone();

    // The potentially slow/fallible tokenizer load above happens before the
    // ports become visible. Own both sockets before starting any worker or
    // transport thread, though, so startup remains all-or-nothing: if either
    // configured port is unavailable, both local listeners are dropped and no
    // partial runtime needs cleanup.
    let http_addr = cfg.rust_server_args.http_addr;
    let http_listener = bind_tcp_listener(http_addr)
        .map_err(|e| format!("binding HTTP listener on {http_addr} failed: {e}"))?;
    let grpc_listener = match cfg.rust_server_args.grpc_addr {
        Some(addr) => Some(
            bind_tcp_listener(addr)
                .map_err(|e| format!("binding gRPC listener on {addr} failed: {e}"))?,
        ),
        None => None,
    };
    let tls_listener = match (cfg.rust_server_args.tls_addr, &cfg.server_args.tls) {
        (Some(addr), Some(tls)) => {
            let extractor = cfg
                .client_identity_extractor
                .clone()
                .unwrap_or_else(|| Arc::new(api_server::http::tls::UriSanIdentities));
            let config = api_server::http::tls::server_config(
                tls,
                cfg.server_args.http2.is_some(),
                extractor,
            )?;
            let listener = bind_tcp_listener(addr)
                .map_err(|e| format!("binding TLS listener on {addr} failed: {e}"))?;
            Some((listener, config))
        }
        (None, None) => None,
        (addr, _) => {
            return Err(format!(
                "the TLS listener address ({addr:?}) and server_args.tls disagree"
            ));
        }
    };

    // --- Detokenizer shards (pinned, CPU bound) ---
    {
        let backend = detokenizer_backend;
        // Each shard owns its receiver outright (one consumer per shard), so the
        // owned `detok_rx` Vec is moved out element-by-element via the iterator.
        let count = detokenizer_rx.len();
        let mut detokenizer_rxs = detokenizer_rx.into_iter();
        spawn_pool("detokenizer", cpus, count, &panics, &mut threads, |i| {
            detokenizer::DetokenizerWorker::new(
                i,
                detokenizer_rxs.next().unwrap(),
                backend.clone(),
                abort_tx.clone(),
            )
        });
    }

    // --- Tokenizer pool (pinned, CPU bound) ---
    // Only spawned when a real tokenizer is loaded; under `skip_tokenizer_init`
    // there is none and request never routes to the pool, so we skip it.
    if let Some(tokenizer) = &tokenizer {
        // Reuse the single loaded tokenizer (shared with the detok shards).
        let tokenizer = tokenizer.clone();
        // Workers share the MPMC inbox (`tok_rx`) and the read-only backend, so
        // each gets a cheap clone of both.
        spawn_pool(
            tokenizer::TOKENIZER_POOL,
            cpus,
            cfg.server_args.tokenizer_worker_num,
            &panics,
            &mut threads,
            |_i| {
                tokenizer::TokenizerWorker::new(
                    tokenizer_rx.clone(),
                    tok_manager_tx.clone(),
                    tokenizer.clone(),
                    panics.clone(),
                )
            },
        );
    }

    // Response heartbeat: bumped per drained frame, watched by `/health_generate`.
    let response_activity: tokenizer_manager::from_scheduler::ActivityCounter =
        Arc::new(std::sync::atomic::AtomicU64::new(0));

    // --- Response dispatcher: drains from_scheduler channel → routes chunks to shards ---
    {
        // The hotter router (every output token). One worker today via
        // `spawn_pool`, so sharding by `Rid::shard` later is just a larger
        // count + per-shard receivers.
        let mut from_scheduler_rx = Some(from_scheduler_rx); // moved into the single worker
        let activity = response_activity.clone();
        let shutdown_rx = shutdown_rx.clone();
        spawn_pool("from-scheduler", cpus, 1, &panics, &mut threads, |_| {
            tokenizer_manager::from_scheduler::Dispatcher::new(
                from_scheduler_rx.take().unwrap(),
                senders.clone(),
                activity.clone(),
                shutdown_rx.clone(),
            )
        });
    }

    let local_mm =
        cfg.server_args.model_is_multimodal() && !cfg.server_args.external_encoder_handoff;

    // --- TokenizerManager to_scheduler loop ---
    {
        // TODO(tm-scaling): this thread and `from-scheduler` are single-consumer
        // serialization points, each with its own ceiling. to-scheduler runs
        // validate + `normalize_sampling_params` for *every* request before
        // fanning out to the (pooled) tokenizer workers, so a high
        // request-arrival / short-request workload is bounded by this one
        // thread's per-request cost (kept O(fields), see
        // `sampling::normalize_sampling_params`). Sharding it by rid — like the
        // tokenizer/detok pools — lifts that ceiling.
        let limits = tokenizer_manager::to_scheduler::Limits::from(&*cfg.server_args);
        let mm = tokenizer_manager::to_scheduler::MmDispatch {
            enabled: local_mm,
            tx: mm_worker_tx,
        };
        let family_high_water = cfg.server_args.mm_family_admission_high_water;
        let mut parts = Some((tok_manager_rx, to_scheduler_tx)); // moved into the single worker
        let shutdown_rx = shutdown_rx.clone();
        spawn_pool("to-scheduler", cpus, 1, &panics, &mut threads, |_| {
            let (tok_manager_rx, to_scheduler_tx) = parts.take().unwrap();
            tokenizer_manager::to_scheduler::Intake::new(
                tok_manager_rx,
                abort_rx.clone(),
                senders.clone(),
                to_scheduler_tx,
                limits.clone(),
                mm.clone(),
                shutdown_rx.clone(),
            )
            .with_family_admission(family_high_water)
        });
    }

    // One transport-neutral entrance to the runtime. Each configured listener
    // receives a clone; no listener owns or reconstructs scheduler wiring.
    let core = crate::api_server::handlers::CoreHandle::new(
        senders.tok_manager_tx.clone(),
        senders.abort_tx.clone(),
        crate::api_server::handlers::CoreConfig {
            response_capacity: cfg.rust_server_args.stage_channel_cap,
            response_activity: response_activity.clone(),
            thread_panics: panics.clone(),
            startup_ready: cfg.server_args.skip_server_warmup,
            is_disaggregation: cfg.server_args.is_disaggregation(),
            mm_limits: cfg.server_args.limit_mm_data_per_request.clone(),
            multimodal: local_mm,
            peer_endpoints: crate::api_server::core::peer_endpoints(
                &cfg.server_args.deployment_info,
                cfg.server_args.deployment_info.dp_rank.unwrap_or(0),
                &cfg.server_args.api_keys,
            )?,
            metadata: crate::api_server::handlers::CoreMetadata::from(cfg.server_args.as_ref())
                .with_server_info_state_keys(cfg.server_info_state_keys.clone()),
            metrics,
            request_log: Some(
                crate::api_server::core::RequestLogControl::from_server_args(&cfg.server_args)?,
            ),
            generate_validator: cfg.generate_validator.clone(),
            abort_hook: cfg.abort_hook.clone(),
        },
    );
    core.set_graceful_close_timeout(cfg.rust_server_args.graceful_close_timeout);
    core.set_pushed_counters(pushed.clone());
    if cfg.server_args.custom_warmups_pending {
        core.hold_for_custom_warmups();
    }

    // --- HTTP + optional gRPC adapters (one tokio runtime, I/O bound) ---
    // Built here, so the MM pool can run offload futures on it; its worker
    // and blocking threads pin on start.
    let api_runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(cfg.rust_server_args.http_api_worker_num)
        .enable_all()
        .on_thread_start(move || pin_current(cpus.as_ref()))
        .build()
        .expect("build api runtime");
    let api_handle = api_runtime.handle().clone();
    let listeners_closed = Arc::new(AtomicBool::new(false));
    let own_listeners_closed = Arc::new(AtomicBool::new(false));
    let drain_end_gate = Arc::new(DrainEndGate::default());
    let drain_notify = Arc::new(std::sync::OnceLock::<String>::new());
    {
        let cfg = cfg.clone();
        let shutdown_rx = shutdown_rx.clone();
        let shutdown_for_gate = shutdown_rx.clone();
        let core = core.clone();
        let listeners_closed = listeners_closed.clone();
        let own_listeners_closed = own_listeners_closed.clone();
        let drain_end_gate = drain_end_gate.clone();
        let drain_notify = drain_notify.clone();
        let waker = to_scheduler_rx.waker();
        let core_for_close = core.clone();
        let hicache_manager = Arc::new(api_server::handlers::HiCacheManager::new(
            core.clone(),
            &cfg.server_args,
        ));
        let grpc_server = grpc_listener.map(|listener| {
            let service = api_server::grpc::service::GrpcService::new(
                core.clone(),
                cfg.server_args.clone(),
                hicache_manager.clone(),
            );
            let node_peer_ranks = listener.local_addr().ok().and_then(|addr| {
                api_server::grpc::health::node_peer_ranks(
                    &cfg.server_args.deployment_info,
                    addr.port(),
                )
            });
            (listener, service, node_peer_ranks)
        });
        let handle = std::thread::Builder::new()
            .name("api-runtime".into())
            .spawn(move || {
                // This thread runs `block_on` (the listeners' accept loops).
                pin_current(cpus.as_ref());
                let rt = api_runtime;
                rt.block_on(async move {
                    let http = api_server::http::app::serve(
                        http_listener,
                        tls_listener,
                        core.clone(),
                        cfg.server_args.clone(),
                        cfg.rust_server_args.metrics_listener,
                        http_layer,
                        cfg.generate_hook.clone(),
                        cfg.generate_body_hook.clone(),
                        cfg.keep_received_body,
                        shutdown_rx.clone(),
                        fatal_failure_tx,
                        hicache_manager,
                        tokenizer.clone(),
                    );
                    if let Some((listener, service, node_peer_ranks)) = grpc_server {
                        let kv_event_relay = cfg
                            .server_args
                            .deployment_info
                            .kv_event_relay
                            .as_ref()
                            .map(|relay| {
                                api_server::grpc::kv_events::KvEventRelay::start(&relay.endpoint)
                            });
                        tokio::join!(
                            http,
                            api_server::grpc::app::serve(
                                listener,
                                service,
                                node_peer_ranks,
                                kv_event_relay,
                                core,
                                shutdown_rx
                            )
                        );
                    } else {
                        http.await;
                    }
                });
                own_listeners_closed.store(true, Ordering::SeqCst);
                if drain_end_gate.held.load(Ordering::SeqCst)
                    && core_for_close.is_draining()
                    && core_for_close.drain_force_reason().is_none()
                {
                    tracing::info!(
                        "drain: listeners closed; holding the drain's end until released"
                    );
                    rt.block_on(async {
                        tokio::select! {
                            () = drain_end_gate.released() => {}
                            () = core_for_close.drain_forced() => {}
                            _ = shutdown_for_gate.recv_async() => {}
                        }
                    });
                }
                // Every listener is closed: report it before dropping the
                // runtime, whose drop waits for blocking tasks (media fetches)
                // and ends the connections still open.
                if core_for_close.is_draining()
                    && let Some(name) = drain_notify.get()
                    && let Err(error) =
                        notify_launcher(name, core_for_close.shutdown_notification())
                {
                    tracing::warn!(%error, name, "could not report the drain's end");
                }
                // Publish the outcome before letting the scheduler exit.
                listeners_closed.store(true, Ordering::SeqCst);
                if core_for_close.is_draining() {
                    waker.wake();
                }
                drop(rt);
            })
            .expect("spawn api runtime");
        threads.push(handle);
    }

    Ok(Runtime {
        to_scheduler_rx,
        from_scheduler_tx,
        mm_wiring: crate::multi_modality::worker::MmWiring {
            mm_rx: mm_worker_rx,
            tm_tx: tok_manager_tx,
            limits: tokenizer_manager::to_scheduler::Limits::from(&*cfg.server_args),
            tokenizer: mm_tokenizer,
            runtime: api_handle,
            stage_channel_cap: cfg.rust_server_args.stage_channel_cap,
        },
        core,
        pushed,
        threads: Mutex::new(threads),
        thread_panics: panics,
        shutdown_tx: Mutex::new(Some(shutdown_tx)),
        shutdown_rx,
        fatal_failure_rx,
        listeners_closed,
        own_listeners_closed,
        drain_end_gate,
        drain_notify,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::message::buffers::BufferStore;
    use crate::message::config::{RuntimeConfig, RustServerServerArgs, ServerArgs};
    use crate::message::response::{BatchHeader, frame_decode_batch_cols};
    use sglang_api_types::api::v1 as proto;
    use sglang_api_types::api::v1::sglang_service_client::SglangServiceClient;

    fn free_loopback_addrs() -> (std::net::SocketAddr, std::net::SocketAddr) {
        // Hold both probes at once so the OS cannot return the same ephemeral
        // port twice. Release them together immediately before runtime startup.
        let first = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let second = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addrs = (first.local_addr().unwrap(), second.local_addr().unwrap());
        drop((first, second));
        addrs
    }

    fn test_config(
        http_addr: std::net::SocketAddr,
        grpc_addr: Option<std::net::SocketAddr>,
    ) -> RuntimeConfig {
        RuntimeConfig {
            rust_server_args: RustServerServerArgs {
                http_addr,
                grpc_addr,
                http_api_worker_num: 1,
                ..Default::default()
            },
            server_args: Arc::new(test_server_args()),
            generate_hook: None,
            generate_body_hook: None,
            generate_validator: None,
            abort_hook: None,
            server_info_state_keys: Vec::new(),
            keep_received_body: false,
            client_identity_extractor: None,
        }
    }

    /// A registered `/server_info` state key that names a field it already
    /// reports, or one registered twice, fails startup before anything runs.
    #[test]
    fn start_rejects_colliding_server_info_state_keys() {
        for (keys, problem) in [
            (
                ["package_state", "memory_usage"],
                r#""memory_usage" names a field /server_info already reports"#,
            ),
            (
                ["package_state", "package_state"],
                r#""package_state" is registered twice"#,
            ),
        ] {
            let (http_addr, _) = free_loopback_addrs();
            let cfg = RuntimeConfig {
                server_info_state_keys: keys.map(String::from).to_vec(),
                ..test_config(http_addr, None)
            };
            let error = start(cfg, None).err().expect("startup must fail");
            assert!(error.contains(problem), "{error}");
        }
    }

    async fn connect_grpc(
        addr: std::net::SocketAddr,
    ) -> SglangServiceClient<tonic::transport::Channel> {
        let endpoint = tonic::transport::Endpoint::from_shared(format!("http://{addr}"))
            .unwrap()
            .connect_timeout(std::time::Duration::from_secs(2));
        SglangServiceClient::new(endpoint.connect().await.expect("connect gRPC client"))
    }

    fn grpc_ids_request(ids: &[i64], rid: &str) -> proto::GenerateRequest {
        proto::GenerateRequest {
            input_ids: Some(proto::TokenIdsOrList {
                value: Some(proto::token_ids_or_list::Value::One(proto::TokenIds {
                    ids: ids.to_vec(),
                })),
            }),
            rid: Some(proto::StringOrList {
                value: Some(proto::string_or_list::Value::One(rid.into())),
            }),
            stream: Some(true),
            ..Default::default()
        }
    }

    fn scheduler_rid(header: &[u8]) -> String {
        let value = rmpv::decode::read_value(&mut std::io::Cursor::new(header)).unwrap();
        value
            .as_array()
            .and_then(|fields| fields.get(1))
            .and_then(rmpv::Value::as_str)
            .expect("TokenizedGenerateReqInput rid")
            .to_owned()
    }

    fn terminal_token_frame(rid: String, output_ids: &[i64]) -> bytes::Bytes {
        token_frame(rid, output_ids, true)
    }

    /// One scheduler output frame for `rid`, final when `finished`.
    fn token_frame(rid: String, output_ids: &[i64], finished: bool) -> bytes::Bytes {
        let header = BatchHeader {
            rids: vec![rid],
            finish_reasons: vec![
                finished
                    .then(|| serde_json::from_value(serde_json::json!({"type": "stop"})).unwrap()),
            ],
            prompt_tokens: vec![3],
            tok_lens: vec![output_ids.len() as u32],
            cached_tokens: vec![0],
            reasoning_tokens: vec![0],
            ..Default::default()
        };
        let header = rmp_serde::to_vec(&header).unwrap();
        let data = output_ids
            .iter()
            .flat_map(|token| token.to_le_bytes())
            .collect::<Vec<_>>();
        frame_decode_batch_cols(&header, &[&data])
    }

    /// Take the post-startup `FreezeGCReq`, the first message on the scheduler
    /// ring when the startup warmup is skipped, so a test sees its own
    /// requests next.
    fn take_startup_freeze_gc(rt: &Runtime) {
        assert!(
            rt.to_scheduler_rx.wait(std::time::Duration::from_secs(5)),
            "no FreezeGCReq after startup"
        );
        let first = rt.to_scheduler_rx.drain(1);
        let header = rmpv::decode::read_value(&mut &first[0].header[..]).unwrap();
        assert_eq!(header[0].as_str(), Some("FreezeGCReq"));
    }

    /// Minimal boot config: no tokenizer load, complete `model_config` (from
    /// `Default`), unified role.
    fn test_server_args() -> ServerArgs {
        ServerArgs {
            skip_tokenizer_init: true,
            // No scheduler answers here, so a startup warmup would only
            // occupy the scheduler ring that the tests inspect.
            skip_server_warmup: true,
            ..Default::default()
        }
    }

    /// Write an HTTP/1.1 request on a fresh connection (closed after the
    /// response), for the caller to read the response from.
    fn send_http(
        addr: std::net::SocketAddr,
        method: &str,
        path: &str,
        body: &str,
    ) -> std::net::TcpStream {
        use std::io::Write;
        let mut conn = std::net::TcpStream::connect(addr).expect("connect");
        conn.set_read_timeout(Some(std::time::Duration::from_secs(10)))
            .unwrap();
        write!(
            conn,
            "{method} {path} HTTP/1.1\r\nHost: t\r\nContent-Type: application/json\r\n\
             Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        )
        .unwrap();
        conn
    }

    fn read_response(mut conn: std::net::TcpStream) -> String {
        use std::io::Read;
        let mut response = String::new();
        conn.read_to_string(&mut response).expect("read response");
        response
    }

    /// Wait for the next request on the scheduler ring and return its rid.
    fn next_scheduler_rid(rt: &Runtime) -> String {
        assert!(
            rt.to_scheduler_rx.wait(std::time::Duration::from_secs(5)),
            "no request reached the scheduler ring"
        );
        let requests = rt.to_scheduler_rx.drain(1);
        assert_eq!(requests.len(), 1);
        scheduler_rid(&requests[0].header)
    }

    fn wait_drain_complete(rt: &Runtime) {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while !rt.drain_complete() {
            assert!(
                std::time::Instant::now() < deadline,
                "drain did not complete"
            );
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
    }

    /// A reader may leave while its request is still on the Rust intake
    /// ring. Draining that ring must invalidate the old idle report before
    /// releasing the pipeline guard; otherwise the listener could close
    /// before Python installs the request in its scheduler lists.
    #[test]
    fn pd_orphan_ring_work_needs_a_fresh_idle_after_scheduler_handoff() {
        use crate::api_server::core::ReceivedAs;
        use crate::message::config::DisaggregationMode;
        use crate::message::request::GenerateRequest;

        let (addr, _) = free_loopback_addrs();
        let mut cfg = test_config(addr, None);
        let args = Arc::make_mut(&mut cfg.server_args);
        args.disaggregation_mode = DisaggregationMode::Prefill;
        args.deployment_info.pd_shutdown_supported = true;
        let rt = start(cfg, None).expect("start prefill runtime");
        take_startup_freeze_gc(&rt);
        let client = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let call = client
            .block_on(rt.core.generate(
                GenerateRequest {
                    input_ids: Some(vec![1, 2, 3]),
                    ..Default::default()
                },
                ReceivedAs::without_headers(),
            ))
            .unwrap();
        assert!(rt.to_scheduler_rx.wait(std::time::Duration::from_secs(5)));
        drop(call);
        rt.begin_drain(false);
        rt.report_scheduler_idle(true);
        assert!(client.block_on(async {
            tokio::time::timeout(std::time::Duration::from_millis(100), rt.core.drain_ended())
                .await
                .is_err()
        }));

        let (pending, previous_idle) = rt.recv_requests(256);
        assert!(!pending.is_empty());
        assert!(
            pending
                .iter()
                .all(|request| request.pipeline_guard.is_none())
        );
        assert_eq!(previous_idle, Some(false));
        // Reproduce Python processing the nonempty poll: no fresh idle ack.
        assert!(client.block_on(async {
            tokio::time::timeout(std::time::Duration::from_millis(100), rt.core.drain_ended())
                .await
                .is_err()
        }));
        assert!(!rt.drain_complete());
        let route = read_response(send_http(
            addr,
            "GET",
            "/route?prefill_dp_rank=-1&prefill_cp_rank=-1&target_tp_rank=-1&target_pp_rank=-1",
            "",
        ));
        assert!(route.starts_with("HTTP/1.1 503"), "{route}");
        assert_eq!(rt.recv_requests(256).1, Some(false));
        rt.report_scheduler_idle(true);
        wait_drain_complete(&rt);
    }

    /// The graceful drain, as Python's SIGTERM handling: health answers 503
    /// at once without probing the scheduler, an in-flight stream runs to its
    /// `[DONE]`, a request arriving during the drain is still admitted and
    /// served, and the listener closes only once both finished.
    #[test]
    fn drain_answers_503_and_serves_in_flight_requests_before_closing() {
        let (addr, _) = free_loopback_addrs();
        let rt = start(test_config(addr, None), None).expect("start runtime");
        take_startup_freeze_gc(&rt);

        let streaming = send_http(
            addr,
            "POST",
            "/generate",
            r#"{"input_ids":[1,2,3],"stream":true,"sampling_params":{"max_new_tokens":8}}"#,
        );
        let streaming_rid = next_scheduler_rid(&rt);
        assert!(
            rt.from_scheduler_tx
                .push(token_frame(streaming_rid.clone(), &[7], false))
        );

        // A router's idle keep-alive connection: answered, left open.
        let mut keep_alive = std::net::TcpStream::connect(addr).expect("connect");
        keep_alive
            .set_read_timeout(Some(std::time::Duration::from_secs(10)))
            .unwrap();
        std::io::Write::write_all(
            &mut keep_alive,
            b"GET /model_info HTTP/1.1\r\nHost: t\r\n\r\n",
        )
        .unwrap();

        rt.begin_drain(false);
        for path in ["/health", "/health_generate"] {
            let response = read_response(send_http(addr, "GET", path, ""));
            assert!(response.starts_with("HTTP/1.1 503"), "{path}: {response}");
        }
        assert!(
            !rt.to_scheduler_rx
                .wait(std::time::Duration::from_millis(200)),
            "a draining server must not send a health probe"
        );

        // Admitted during the drain, as Python admits it.
        let late = send_http(
            addr,
            "POST",
            "/generate",
            r#"{"input_ids":[4,5],"sampling_params":{"max_new_tokens":8}}"#,
        );
        let late_rid = next_scheduler_rid(&rt);

        assert!(
            rt.from_scheduler_tx
                .push(terminal_token_frame(streaming_rid, &[8]))
        );
        let stream = read_response(streaming);
        assert!(stream.starts_with("HTTP/1.1 200"), "{stream}");
        assert!(stream.contains("data: [DONE]"), "stream cut: {stream}");

        // The late request still holds the drain open.
        std::thread::sleep(std::time::Duration::from_millis(200));
        assert!(!rt.drain_complete());
        assert!(std::net::TcpStream::connect(addr).is_ok());

        assert!(
            rt.from_scheduler_tx
                .push(terminal_token_frame(late_rid, &[9]))
        );
        let response = read_response(late);
        assert!(response.starts_with("HTTP/1.1 200"), "{response}");
        assert!(response.contains("[9]"), "{response}");

        wait_drain_complete(&rt);
        assert!(
            std::net::TcpStream::connect(addr).is_err(),
            "listener still open after the drain completed"
        );
        // The idle keep-alive connection did not hold the close open.
        let keep_alive = read_response(keep_alive);
        assert!(keep_alive.starts_with("HTTP/1.1 200"), "{keep_alive}");
        rt.request_shutdown();
    }

    /// A forced drain (`SGLANG_FORCE_SHUTDOWN`, or a failed last health probe)
    /// does not wait: the listener closes with a request still in flight, and
    /// that request is cut.
    #[test]
    fn forced_drain_closes_without_waiting() {
        let (addr, _) = free_loopback_addrs();
        let rt = start(test_config(addr, None), None).expect("start runtime");
        take_startup_freeze_gc(&rt);
        let in_flight = send_http(
            addr,
            "POST",
            "/generate",
            r#"{"input_ids":[1,2,3],"stream":true,"sampling_params":{"max_new_tokens":8}}"#,
        );
        next_scheduler_rid(&rt);

        rt.begin_drain(true);
        wait_drain_complete(&rt);
        assert!(std::net::TcpStream::connect(addr).is_err());
        assert!(!read_response(in_flight).contains("[DONE]"));
        rt.request_shutdown();
    }

    /// The signal wakeup fd begins the drain from a runtime thread: only the
    /// drain signal's byte counts, as a wakeup fd carries every caught signal.
    /// Once the listeners have closed, the scheduler's parked wait ends and
    /// the launching process gets its datagram.
    #[test]
    fn drain_signal_fd_begins_the_drain_and_reports_its_end() {
        use std::io::Write;
        use std::os::linux::net::SocketAddrExt;
        use std::os::unix::net::{SocketAddr, UnixDatagram};

        let name = format!("sglang-drain-test-{}", std::process::id());
        let launcher =
            UnixDatagram::bind_addr(&SocketAddr::from_abstract_name(&name).unwrap()).unwrap();
        launcher
            .set_read_timeout(Some(std::time::Duration::from_secs(5)))
            .unwrap();
        let (addr, _) = free_loopback_addrs();
        let rt = start(test_config(addr, None), None).expect("start runtime");
        take_startup_freeze_gc(&rt);
        let mut wakeup = std::fs::File::from(rt.drain_signal_fd(15, false, Some(name)).unwrap());
        wakeup.write_all(&[2]).unwrap();
        std::thread::sleep(std::time::Duration::from_millis(200));
        assert!(!rt.core.is_draining(), "another signal began the drain");

        let parked = std::time::Instant::now();
        wakeup.write_all(&[15]).unwrap();
        assert!(rt.to_scheduler_rx.wait(std::time::Duration::from_secs(5)));
        assert!(
            parked.elapsed() < std::time::Duration::from_secs(4),
            "the scheduler's wait was not woken"
        );
        assert!(rt.drain_complete());
        let mut buf = [0u8; 16];
        let n = launcher.recv(&mut buf).expect("no drain-ended datagram");
        assert_eq!(&buf[..n], b"drained");
        rt.request_shutdown();
    }

    fn wait_drain_state(rt: &Runtime, state: u8) {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while rt.drain_state() != state {
            assert!(
                std::time::Instant::now() < deadline,
                "drain state {} never became {state}",
                rt.drain_state()
            );
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
    }

    /// A held drain end: the listener closes once its requests drained, but
    /// the drain completes, and the launching process hears of it, only on
    /// the release. A release before any drain began is ignored, and the
    /// hold cannot be taken once a drain began.
    #[test]
    fn held_drain_end_waits_for_the_release() {
        use std::os::linux::net::SocketAddrExt;
        use std::os::unix::net::{SocketAddr, UnixDatagram};

        let name = format!("sglang-drain-hold-test-{}", std::process::id());
        let launcher =
            UnixDatagram::bind_addr(&SocketAddr::from_abstract_name(&name).unwrap()).unwrap();
        launcher.set_nonblocking(true).unwrap();
        let (addr, _) = free_loopback_addrs();
        let rt = start(test_config(addr, None), None).expect("start runtime");
        drop(rt.drain_signal_fd(15, false, Some(name)).unwrap());
        rt.hold_drain_end().unwrap();
        assert!(!rt.release_drain_end(), "released with no drain under way");
        assert_eq!(rt.drain_state(), 0);

        rt.begin_drain(false);
        wait_drain_state(&rt, DRAIN_DRAINING | DRAIN_CLOSED);
        std::thread::sleep(std::time::Duration::from_millis(300));
        assert!(std::net::TcpStream::connect(addr).is_err());
        assert!(!rt.drain_complete(), "the early release was latched");
        let mut buf = [0u8; 16];
        assert!(launcher.recv(&mut buf).is_err(), "drain end reported early");
        assert!(rt.hold_drain_end().is_err());

        assert!(rt.release_drain_end());
        wait_drain_complete(&rt);
        launcher.set_nonblocking(false).unwrap();
        launcher
            .set_read_timeout(Some(std::time::Duration::from_secs(5)))
            .unwrap();
        let n = launcher.recv(&mut buf).expect("no drain-ended datagram");
        assert_eq!(&buf[..n], b"drained");
        rt.request_shutdown();
    }

    /// A release that arrives while the listener is still finishing a
    /// request is latched: the drain completes as the listener closes.
    #[test]
    fn drain_end_release_is_latched() {
        let (addr, _) = free_loopback_addrs();
        let rt = start(test_config(addr, None), None).expect("start runtime");
        take_startup_freeze_gc(&rt);
        rt.hold_drain_end().unwrap();
        let streaming = send_http(
            addr,
            "POST",
            "/generate",
            r#"{"input_ids":[1,2,3],"stream":true,"sampling_params":{"max_new_tokens":8}}"#,
        );
        let rid = next_scheduler_rid(&rt);
        rt.begin_drain(false);
        assert!(rt.release_drain_end());
        std::thread::sleep(std::time::Duration::from_millis(200));
        assert_eq!(rt.drain_state(), DRAIN_DRAINING);
        assert!(rt.from_scheduler_tx.push(terminal_token_frame(rid, &[8])));
        assert!(read_response(streaming).contains("data: [DONE]"));
        wait_drain_complete(&rt);
        rt.request_shutdown();
    }

    #[test]
    fn rpc_queues_started_and_clean_terminal_before_reporting_complete() {
        use std::os::linux::net::SocketAddrExt;
        use std::os::unix::net::{SocketAddr, UnixDatagram};
        let name = format!("sglang-rpc-result-{}", std::process::id());
        let addr = SocketAddr::from_abstract_name(&name).unwrap();
        let launcher = UnixDatagram::bind_addr(&addr).unwrap();
        launcher
            .set_read_timeout(Some(std::time::Duration::from_secs(5)))
            .unwrap();
        let (tcp, _) = free_loopback_addrs();
        let rt = start(test_config(tcp, None), None).expect("start runtime");
        let _wakeup = rt.drain_signal_fd(15, false, Some(name)).unwrap();
        assert!(
            rt.core
                .request_shutdown(rt.core.owning_instance_id())
                .unwrap()
        );
        wait_drain_complete(&rt);
        let mut buf = [0; 32];
        for expected in [b"rpc-started".as_slice(), b"rpc-drained"] {
            let size = launcher.recv(&mut buf).unwrap();
            assert_eq!(&buf[..size], expected);
        }
        rt.request_shutdown();
    }

    /// A forced drain does not wait for the release, whether forced from the
    /// start or mid-hold, and a shutdown mid-hold still stops the runtime.
    #[test]
    fn forced_drain_or_shutdown_ends_a_held_drain() {
        use std::time::{Duration, Instant};

        for case in ["forced", "forced mid-hold", "shutdown mid-hold"] {
            let (addr, _) = free_loopback_addrs();
            let rt = start(test_config(addr, None), None).expect("start runtime");
            rt.hold_drain_end().unwrap();
            if case == "forced" {
                rt.begin_drain(true);
                wait_drain_complete(&rt);
                assert_eq!(
                    rt.drain_state(),
                    DRAIN_DRAINING | DRAIN_FORCE_REQUESTED | DRAIN_CLOSED
                );
                rt.request_shutdown();
                continue;
            }
            rt.begin_drain(false);
            wait_drain_state(&rt, DRAIN_DRAINING | DRAIN_CLOSED);
            if case == "forced mid-hold" {
                rt.begin_drain(true);
                wait_drain_complete(&rt);
                rt.request_shutdown();
            } else {
                let started = Instant::now();
                rt.request_shutdown();
                assert!(
                    started.elapsed() < Duration::from_secs(3),
                    "the held drain kept the runtime from stopping"
                );
            }
        }
    }

    /// A response that never finishes (here a control request no scheduler
    /// answers, which the drain does not count) holds the graceful close
    /// only for the graceful-close timeout, so the scheduler's shutdown still
    /// goes out.
    #[test]
    fn graceful_close_is_bounded() {
        use std::time::{Duration, Instant};

        let timeout = Duration::from_millis(500);
        let (addr, _) = free_loopback_addrs();
        let mut cfg = test_config(addr, None);
        cfg.rust_server_args.graceful_close_timeout = timeout;
        let rt = start(cfg, None).expect("start runtime");
        take_startup_freeze_gc(&rt);
        let stuck = send_http(addr, "GET", "/server_info", "");
        assert!(rt.to_scheduler_rx.wait(Duration::from_secs(5)));

        let begun = Instant::now();
        rt.begin_drain(false);
        std::thread::sleep(Duration::from_millis(200));
        assert!(
            !rt.drain_complete(),
            "the open connection was not waited for"
        );
        while !rt.drain_complete() {
            assert!(
                begun.elapsed() < timeout + Duration::from_secs(3),
                "the graceful close was not bounded"
            );
            std::thread::sleep(Duration::from_millis(20));
        }
        rt.request_shutdown();
        drop(stuck);
    }

    /// gRPC drains with HTTP: `HealthCheck` is UNAVAILABLE, an in-flight
    /// `Generate` stream completes, and both listeners close afterwards.
    #[test]
    fn grpc_drains_with_http() {
        use std::time::Duration;

        let (http_addr, grpc_addr) = free_loopback_addrs();
        let rt = start(test_config(http_addr, Some(grpc_addr)), None).expect("start runtime");
        take_startup_freeze_gc(&rt);
        let client_runtime = // Multi-threaded, so the client's connection task keeps answering
        // the server's HTTP/2 shutdown handshake between `block_on`s.
        tokio::runtime::Builder::new_multi_thread()
            .worker_threads(1)
            .enable_all()
            .build()
            .unwrap();
        let (mut client, mut stream) = client_runtime.block_on(async {
            let mut client = connect_grpc(grpc_addr).await;
            let stream = client
                .generate(grpc_ids_request(&[1, 2, 3], "draining"))
                .await
                .expect("Generate RPC")
                .into_inner();
            (client, stream)
        });
        let rid = next_scheduler_rid(&rt);

        rt.begin_drain(false);
        let health = client_runtime
            .block_on(client.health_check(proto::HealthCheckRequest {}))
            .expect_err("a draining server must not report healthy");
        assert_eq!(health.code(), tonic::Code::Unavailable);
        assert!(!rt.drain_complete());

        assert!(
            rt.from_scheduler_tx
                .push(terminal_token_frame(rid, &[9, 10]))
        );
        let item = client_runtime
            .block_on(async {
                tokio::time::timeout(Duration::from_secs(5), stream.message()).await
            })
            .expect("timed out waiting for the gRPC response")
            .expect("gRPC stream error")
            .expect("gRPC stream ended without a response");
        assert!(matches!(
            item.item,
            Some(proto::generate_stream_item::Item::Frame(_))
        ));
        // The client keeps its connection open: the graceful close must not
        // wait for an idle HTTP/2 connection.
        wait_drain_complete(&rt);
        assert!(std::net::TcpStream::connect(http_addr).is_err());
        assert!(std::net::TcpStream::connect(grpc_addr).is_err());
        drop((client, stream));
        rt.request_shutdown();
    }

    /// A graceful drain ends the open `SubscribeKvEvents` streams, which never
    /// end by themselves, instead of waiting out the graceful-close timeout.
    #[test]
    fn grpc_drain_ends_kv_event_streams() {
        use sglang_api_types::api::v1::kv_events_client::KvEventsClient;
        use std::time::Duration;

        use crate::message::config::{DeploymentInfo, KvEventRelaySource};

        let (http_addr, grpc_addr) = free_loopback_addrs();
        let mut cfg = test_config(http_addr, Some(grpc_addr));
        cfg.server_args = Arc::new(ServerArgs {
            deployment_info: DeploymentInfo {
                // No publisher binds it: the stream stays open and idle.
                kv_event_relay: Some(KvEventRelaySource {
                    endpoint: format!("ipc:///tmp/sglang-test-{}", uuid::Uuid::new_v4()),
                    block_size: 1,
                }),
                ..Default::default()
            },
            ..test_server_args()
        });
        let rt = start(cfg, None).expect("start runtime");
        take_startup_freeze_gc(&rt);
        // Multi-threaded, as in `grpc_drains_with_http`.
        let client_runtime = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(1)
            .enable_all()
            .build()
            .unwrap();
        let mut stream = client_runtime.block_on(async {
            let channel = tonic::transport::Endpoint::from_shared(format!("http://{grpc_addr}"))
                .unwrap()
                .connect()
                .await
                .expect("connect gRPC client");
            KvEventsClient::new(channel)
                .subscribe_kv_events(proto::SubscribeKvEventsRequest {})
                .await
                .expect("SubscribeKvEvents RPC")
                .into_inner()
        });

        rt.begin_drain(false);
        let status = client_runtime
            .block_on(async {
                tokio::time::timeout(Duration::from_secs(2), stream.message()).await
            })
            .expect("the drain left the KV event stream open")
            .expect_err("the stream must end with a status");
        assert_eq!(status.code(), tonic::Code::Unavailable, "{status}");
        wait_drain_complete(&rt);
        drop(stream);
        rt.request_shutdown();
    }

    /// Regression: `request_shutdown` must actually stop the API server — it joins
    /// the api thread once the listener closes, so the port stops accepting.
    /// (Previously it set an unread flag and the port kept accepting.)
    #[test]
    fn request_shutdown_closes_listener() {
        // Pick a free port: bind :0, read the assigned addr, release it.
        let probe = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = probe.local_addr().unwrap();
        drop(probe);

        // `skip_tokenizer_init` → no tokenizer/detok model load; minimal boot.
        let server_args = test_server_args();
        let cfg = RuntimeConfig {
            rust_server_args: RustServerServerArgs {
                http_addr: addr,
                http_api_worker_num: 1,
                ..Default::default()
            },
            server_args: Arc::new(server_args),
            generate_hook: None,
            generate_body_hook: None,
            generate_validator: None,
            abort_hook: None,
            server_info_state_keys: Vec::new(),
            keep_received_body: false,
            client_identity_extractor: None,
        };
        // Bind is synchronous in `start`, so the port is already accepting.
        let rt = start(cfg, None).expect("start runtime");
        assert!(
            std::net::TcpStream::connect(addr).is_ok(),
            "server not listening on {addr} after start returned",
        );

        // Joins the api thread; the listener is closed by the time it returns.
        rt.request_shutdown();

        assert!(
            std::net::TcpStream::connect(addr).is_err(),
            "port still accepting connections after shutdown",
        );
    }

    /// A multimodal model admits no generation until its MM pool's processor
    /// is installed, because admission runs the processor's media hooks; a
    /// request sent earlier waits and is admitted once the pool starts. The
    /// control routes serve from the start: `/health` answers 503, and the PD
    /// bootstrap registry accepts a rank's registration, so other ranks can
    /// register while the processor is still being built. A text model admits
    /// at once, and a runtime shut down with a request still waiting exits.
    #[test]
    fn multimodal_admission_waits_for_the_mm_pool() {
        use crate::message::config::DisaggregationMode;
        use std::io::{Read, Write};
        use std::time::{Duration, Instant};

        struct NoMedia;
        impl crate::multi_modality::worker::MmProcessor for NoMedia {
            fn process(
                &self,
                _input_ids: crate::message::types::TokenIds,
                _mm: crate::message::request::MmData,
            ) -> Result<
                crate::multi_modality::worker::MmProcessOutput,
                crate::multi_modality::worker::MediaError,
            > {
                unreachable!("no request carries media")
            }
        }
        let start_prefill = |is_multimodal: bool| {
            let (addr, _) = free_loopback_addrs();
            let mut cfg = test_config(addr, None);
            cfg.server_args = Arc::new(ServerArgs {
                disaggregation_mode: DisaggregationMode::Prefill,
                model_config: crate::message::config::ModelConfig {
                    is_multimodal,
                    ..Default::default()
                },
                ..test_server_args()
            });
            let rt = start(cfg, None).expect("start runtime");
            take_startup_freeze_gc(&rt);
            (rt, addr)
        };
        let send = |addr, method: &str, path: &str, body: &str| {
            let mut conn = std::net::TcpStream::connect(addr).expect("connect");
            write!(
                conn,
                "{method} {path} HTTP/1.1\r\nHost: t\r\nContent-Type: application/json\r\n\
                 Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            )
            .unwrap();
            conn
        };
        let response = |mut conn: std::net::TcpStream| {
            conn.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
            let mut response = String::new();
            conn.read_to_string(&mut response).unwrap();
            response
        };
        let generate = r#"{"input_ids":[1,2,3],"sampling_params":{"max_new_tokens":8}}"#;
        let registration = serde_json::json!({
            "attn_tp_size": 2, "attn_tp_rank": 1,
            "attn_cp_size": 1, "attn_cp_rank": 0,
            "attn_dp_size": 1, "attn_dp_rank": 0,
            "pp_size": 1, "pp_rank": 0,
            "system_dp_size": 1, "system_dp_rank": 0,
            "rank_ip": "10.0.0.1", "rank_port": 17000, "page_size": 64,
        })
        .to_string();

        let (rt, addr) = start_prefill(false);
        let _waiting = send(addr, "POST", "/generate", generate);
        assert!(
            rt.to_scheduler_rx.wait(Duration::from_secs(2)),
            "a text model did not admit the request",
        );
        rt.request_shutdown();

        let (rt, addr) = start_prefill(true);
        let waiting = send(addr, "POST", "/generate", generate);
        let registered = response(send(addr, "PUT", "/route", &registration));
        assert!(registered.starts_with("HTTP/1.1 200"), "{registered}");
        let health = response(send(addr, "GET", "/health", ""));
        assert!(health.starts_with("HTTP/1.1 503"), "{health}");
        assert!(
            !rt.to_scheduler_rx.wait(Duration::from_millis(300)),
            "admitted before the MM pool ran",
        );
        rt.start_mm_workers_with_processor(Arc::new(NoMedia), 1, false);
        assert!(
            rt.to_scheduler_rx.wait(Duration::from_secs(2)),
            "not admitted once the MM pool ran",
        );
        rt.request_shutdown();
        drop(waiting);

        let (rt, addr) = start_prefill(true);
        let _waiting = send(addr, "POST", "/generate", generate);
        std::thread::sleep(Duration::from_millis(300));
        let started = Instant::now();
        rt.request_shutdown();
        assert!(
            started.elapsed() < Duration::from_secs(3),
            "shutdown took {:?} with a request waiting for the MM pool",
            started.elapsed(),
        );
        assert!(
            std::net::TcpStream::connect(addr).is_err(),
            "port still accepting connections after shutdown",
        );
    }

    /// Regression: shutdown must return promptly even with an in-flight
    /// `/generate`.
    #[test]
    fn shutdown_returns_with_in_flight_request() {
        use std::io::Write;
        use std::time::{Duration, Instant};

        let probe = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = probe.local_addr().unwrap();
        drop(probe);

        let server_args = test_server_args();
        let cfg = RuntimeConfig {
            rust_server_args: RustServerServerArgs {
                http_addr: addr,
                http_api_worker_num: 1,
                ..Default::default()
            },
            server_args: Arc::new(server_args),
            generate_hook: None,
            generate_body_hook: None,
            generate_validator: None,
            abort_hook: None,
            server_info_state_keys: Vec::new(),
            keep_received_body: false,
            client_identity_extractor: None,
        };
        let rt = start(cfg, None).expect("start runtime");

        // Fire a request that will block (already-tokenized → valid → pushed to the
        // ring, then the handler awaits decode frames that never arrive).
        let mut conn = std::net::TcpStream::connect(addr).expect("connect");
        let body = r#"{"input_ids":[1,2,3],"stream":false,"sampling_params":{"max_new_tokens":8}}"#;
        let req = format!(
            "POST /generate HTTP/1.1\r\nHost: t\r\nContent-Type: application/json\r\n\
             Content-Length: {}\r\nConnection: close\r\n\r\n{}",
            body.len(),
            body
        );
        conn.write_all(req.as_bytes()).unwrap();
        conn.flush().unwrap();
        std::thread::sleep(Duration::from_millis(300)); // reach the blocked state

        let t = Instant::now();
        rt.request_shutdown();
        let elapsed = t.elapsed();
        assert!(
            elapsed < Duration::from_secs(3),
            "shutdown took {elapsed:?} with an in-flight request (deadlock?)",
        );
        drop(conn);
    }

    /// Only the base listener serves the node's `/metrics`; a DP rank's
    /// offset listener answers 404, as it would without metrics.
    #[test]
    fn only_the_metrics_listener_serves_metrics() {
        use std::io::{Read, Write};

        let dir = std::env::temp_dir().join(format!("runtime-metrics-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for (metrics_listener, expected) in [(true, "200"), (false, "404")] {
            let (addr, _) = free_loopback_addrs();
            let mut cfg = test_config(addr, None);
            cfg.rust_server_args.metrics_listener = metrics_listener;
            cfg.server_args = Arc::new(ServerArgs {
                metrics: Some(crate::message::config::MetricsConfig::for_dir(&dir)),
                ..test_server_args()
            });
            let rt = start(cfg, None).expect("start runtime");
            let mut conn = std::net::TcpStream::connect(addr).expect("connect");
            conn.write_all(b"GET /metrics HTTP/1.1\r\nHost: t\r\nConnection: close\r\n\r\n")
                .unwrap();
            let mut response = String::new();
            conn.read_to_string(&mut response).unwrap();
            rt.request_shutdown();
            let status = response.split(' ').nth(1).unwrap_or_default();
            assert_eq!(status, expected, "metrics_listener={metrics_listener}");
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// When `--metrics-server-port` runs the Python parent metrics listener,
    /// `MetricsConfig::mount_metrics_route` is `false`: the offset-0 Rust
    /// listener stops mounting `/metrics` (404) while still flushing frontend
    /// samples into `PROMETHEUS_MULTIPROC_DIR`.
    #[test]
    fn mount_metrics_route_toggle_gates_base_listener_and_keeps_flushing() {
        use std::io::{Read, Write};

        use crate::message::config::{MetricsConfig, should_mount_metrics_listener};

        // Exercise the exact `lib.rs` listener-gating helper directly.
        let probe_dir = std::env::temp_dir();
        let default_cfg = MetricsConfig::for_dir(&probe_dir);
        assert!(default_cfg.mount_metrics_route);
        let disabled_cfg = MetricsConfig {
            mount_metrics_route: false,
            ..MetricsConfig::for_dir(&probe_dir)
        };
        assert!(should_mount_metrics_listener(None, Some(&default_cfg)));
        assert!(should_mount_metrics_listener(Some(0), Some(&default_cfg)));
        assert!(!should_mount_metrics_listener(Some(1), Some(&default_cfg)));
        assert!(!should_mount_metrics_listener(None, Some(&disabled_cfg)));
        assert!(!should_mount_metrics_listener(Some(0), Some(&disabled_cfg)));
        assert!(!should_mount_metrics_listener(Some(1), Some(&disabled_cfg)));
        assert!(should_mount_metrics_listener(None, None));
        assert!(!should_mount_metrics_listener(Some(1), None));

        for (mount_metrics_route, expected) in [(true, "200"), (false, "404")] {
            // Exclusively create a brand-new multiproc_dir per leg (never
            // pre-clean an existing path) so each leg owns an empty directory.
            let base = std::env::temp_dir();
            let pid = std::process::id();
            let dir = (0u64..1000)
                .find_map(|attempt| {
                    let candidate = base.join(format!(
                        "runtime-mount-metrics-route-{pid}-{mount_metrics_route}-{attempt}"
                    ));
                    match std::fs::create_dir(&candidate) {
                        Ok(()) => Some(candidate),
                        Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => None,
                        Err(err) => panic!(
                            "failed to create isolated multiproc dir {}: {err}",
                            candidate.display()
                        ),
                    }
                })
                .expect("exhausted unique multiproc dir attempts");

            let (addr, _) = free_loopback_addrs();
            let mut cfg = test_config(addr, None);
            let metrics_cfg = MetricsConfig {
                mount_metrics_route,
                ..MetricsConfig::for_dir(&dir)
            };
            cfg.rust_server_args.metrics_listener =
                should_mount_metrics_listener(None, Some(&metrics_cfg));
            cfg.server_args = Arc::new(ServerArgs {
                metrics: Some(metrics_cfg),
                ..test_server_args()
            });
            let rt = start(cfg, None).expect("start runtime");
            let mut conn = std::net::TcpStream::connect(addr).expect("connect");
            conn.write_all(b"GET /metrics HTTP/1.1\r\nHost: t\r\nConnection: close\r\n\r\n")
                .unwrap();
            let mut response = String::new();
            conn.read_to_string(&mut response).unwrap();
            if !mount_metrics_route {
                // Verify the periodic frontend flush task writes fresh `.db` files
                // into this leg's empty `multiproc_dir` even without `/metrics`.
                let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
                let mut wrote_nonempty_db = false;
                while std::time::Instant::now() < deadline {
                    if std::fs::read_dir(&dir)
                        .unwrap()
                        .filter_map(Result::ok)
                        .any(|e| {
                            e.path().extension().and_then(|s| s.to_str()) == Some("db")
                                && e.metadata().map(|m| m.len() > 0).unwrap_or(false)
                        })
                    {
                        wrote_nonempty_db = true;
                        break;
                    }
                    std::thread::sleep(std::time::Duration::from_millis(50));
                }
                assert!(
                    wrote_nonempty_db,
                    "expected periodic frontend flush to write non-empty .db file under {}",
                    dir.display()
                );
            }
            rt.request_shutdown();
            let status = response.split(' ').nth(1).unwrap_or_default();
            assert_eq!(
                status, expected,
                "mount_metrics_route={mount_metrics_route}"
            );
            for entry in std::fs::read_dir(&dir).unwrap().filter_map(Result::ok) {
                let _ = std::fs::remove_file(entry.path());
            }
            let _ = std::fs::remove_dir(&dir);
        }
    }

    /// Regression: a >2MB body must reach the JSON layer and fail on its
    /// *content* (unknown field → 4xx), never on size (413).
    #[test]
    fn accepts_multi_megabyte_generate_body() {
        use std::io::{Read, Write};

        let probe = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = probe.local_addr().unwrap();
        drop(probe);

        let server_args = test_server_args();
        let cfg = RuntimeConfig {
            rust_server_args: RustServerServerArgs {
                http_addr: addr,
                http_api_worker_num: 1,
                ..Default::default()
            },
            server_args: Arc::new(server_args),
            generate_hook: None,
            generate_body_hook: None,
            generate_validator: None,
            abort_hook: None,
            server_info_state_keys: Vec::new(),
            keep_received_body: false,
            client_identity_extractor: None,
        };
        let rt = start(cfg, None).expect("start runtime");

        // ~3MB of input_ids plus a `text`, which is mutually exclusive with them:
        // the body parses in full and is then rejected by `into_requests` with a
        // 400, proving it got past any size limit (a 413 would fire before
        // parsing). The rejection must come from OUR validation, not from serde —
        // an unknown field used to serve here, but unknown fields are now ignored
        // to match Python, so such a body would be accepted, dispatched to a ring
        // nobody drains in this test, and hang the connection.
        let ids = "1,".repeat(1_500_000);
        let body = format!(
            r#"{{"input_ids":[{}1],"text":"x","sampling_params":{{"max_new_tokens":1}}}}"#,
            ids
        );
        assert!(body.len() > 2 * 1024 * 1024, "test body must exceed 2MB");

        let mut conn = std::net::TcpStream::connect(addr).expect("connect");
        let req = format!(
            "POST /generate HTTP/1.1\r\nHost: t\r\nContent-Type: application/json\r\n\
             Content-Length: {}\r\nConnection: close\r\n\r\n{}",
            body.len(),
            body
        );
        conn.write_all(req.as_bytes()).unwrap();
        conn.flush().unwrap();

        let mut response = String::new();
        conn.read_to_string(&mut response).unwrap();
        let status_line = response.lines().next().unwrap_or("");
        let code: u16 = status_line
            .split_whitespace()
            .nth(1)
            .and_then(|c| c.parse().ok())
            .unwrap_or(0);
        // A 400 from the mutually-exclusive-inputs check proves the body was read
        // and parsed in full; 413 would mean it was rejected on size beforehand.
        assert!(
            (400..500).contains(&code) && code != 413,
            "expected a JSON-layer 4xx (not 413), got: {status_line}"
        );

        rt.request_shutdown();
    }

    /// Media the processor refuses fails `/generate` as the client's error with
    /// the processor's message, as Python answers its processor's `ValueError`:
    /// a 400, or for a stream an error event with code 400. The processor's own
    /// failure (Python's `RuntimeError`, e.g. an allocation failure) stays a 500.
    #[test]
    fn refused_media_is_a_bad_request() {
        use crate::multi_modality::worker::{MediaError, MmProcessOutput, MmProcessor};
        use std::io::{Read, Write};

        struct FailingProcessor(MediaError);
        impl MmProcessor for FailingProcessor {
            fn process(
                &self,
                _input_ids: crate::message::types::TokenIds,
                _mm: crate::message::request::MmData,
            ) -> Result<MmProcessOutput, MediaError> {
                Err(self.0.clone())
            }
        }

        for (error, status) in [
            (
                MediaError::Client("image decode failed: CRC error".into()),
                400,
            ),
            (
                MediaError::Server("audio decode: Cannot allocate memory".into()),
                500,
            ),
        ] {
            let message = error.to_string();
            let (addr, _) = free_loopback_addrs();
            let mut cfg = test_config(addr, None);
            let mut server_args = test_server_args();
            server_args.model_config.is_multimodal = true;
            cfg.server_args = Arc::new(server_args);
            let rt = start(cfg, None).expect("start runtime");
            rt.start_mm_workers_with_processor(Arc::new(FailingProcessor(error)), 1, false);
            for stream in [false, true] {
                let body = format!(
                    r#"{{"input_ids":[1,2,3],"image_data":"data:image/png;base64,AAAA","stream":{stream}}}"#
                );
                let mut conn = std::net::TcpStream::connect(addr).expect("connect");
                conn.write_all(
                    format!(
                        "POST /generate HTTP/1.1\r\nHost: t\r\nContent-Type: application/json\r\n\
                         Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
                        body.len()
                    )
                    .as_bytes(),
                )
                .unwrap();
                let mut response = String::new();
                conn.read_to_string(&mut response).unwrap();
                let http_status = response.split(' ').nth(1).unwrap_or_default();
                let expected = if stream { "200" } else { &status.to_string() };
                assert_eq!(http_status, expected, "{response}");
                assert!(
                    response.contains(&format!(r#""message":"{message}""#))
                        && response.contains(&format!(r#""code":{status}"#)),
                    "{response}"
                );
            }
            rt.request_shutdown();
        }
    }

    /// Hold the sole worker or the sole offload permit while exercising the
    /// actual native HTTP error path. Only the former fills the MM FIFO.
    #[test]
    fn mm_capacity_refusals_name_the_resource_on_http_and_in_process() {
        use crate::{
            GenerateRequest, MediaError, MmData, MmItem, MmProcessOutput, MmProcessor,
            OffloadFuture, OffloadRequest, TokenIds,
        };
        use std::time::{Duration, Instant};

        const WAIT: Duration = Duration::from_secs(10);
        struct Gated {
            offload: bool,
            started: flume::Sender<()>,
            release: flume::Receiver<()>,
        }
        impl MmProcessor for Gated {
            fn process(&self, _: TokenIds, _: MmData) -> Result<MmProcessOutput, MediaError> {
                self.started.send(()).unwrap();
                self.release.recv_timeout(WAIT).unwrap();
                Err(MediaError::Client("gate released".into()))
            }

            fn offload_limit(&self) -> Option<usize> {
                self.offload.then_some(1)
            }

            fn offload(&self, _: OffloadRequest<'_>) -> Result<Option<OffloadFuture>, MediaError> {
                let started = self.started.clone();
                let release = self.release.clone();
                Ok(Some(Box::pin(async move {
                    // Reaching the future proves the worker took its permit.
                    started.send(()).unwrap();
                    let _ = tokio::time::timeout(WAIT, release.recv_async()).await;
                    Err(MediaError::Client("gate released".into()))
                })))
            }
        }

        for (offload, shed, code, message) in [
            (false, false, 503, "to_scheduler channel full"),
            (false, true, 429, "mm queue full"),
            (true, true, 429, "mm offload permits exhausted"),
            (true, false, 503, "to_scheduler channel full"),
        ] {
            let (addr, _) = free_loopback_addrs();
            let mut cfg = test_config(addr, None);
            let args = Arc::make_mut(&mut cfg.server_args);
            args.model_config.is_multimodal = true;
            args.mm_queue_capacity = 1;
            args.mm_queue_full_shed = shed;
            let rt = start(cfg, None).expect("start runtime");
            let (started, busy) = flume::unbounded();
            let (unblock, release) = flume::unbounded();
            rt.start_mm_workers_with_processor(
                Arc::new(Gated {
                    offload,
                    started,
                    release,
                }),
                1,
                false,
            );
            let post = |stream: bool| {
                send_http(
                    addr,
                    "POST",
                    "/generate",
                    &format!(
                        r#"{{"input_ids":[1,2,3],"image_data":"data:image/png;base64,AAAA","stream":{stream}}}"#
                    ),
                )
            };
            let active = post(false);
            busy.recv_timeout(WAIT)
                .expect("first request holds capacity");
            let queued = (!offload).then(|| {
                let queued = post(false);
                let deadline = Instant::now() + WAIT;
                while !rt.mm_wiring.mm_rx.is_full() {
                    assert!(Instant::now() < deadline, "MM queue never filled");
                    std::thread::yield_now();
                }
                queued
            });
            for stream in [false, true] {
                let response = read_response(post(stream));
                let status = if stream { 200 } else { code };
                assert!(
                    response.starts_with(&format!("HTTP/1.1 {status} ")),
                    "{response}"
                );
                if stream {
                    assert!(
                        response.contains("data:") && response.contains("[DONE]"),
                        "{response}"
                    );
                }
                assert!(
                    response.contains(&format!(r#""code":{code}"#)),
                    "{response}"
                );
                assert!(
                    response.contains(&format!(r#""message":"{message}""#)),
                    "{response}"
                );
            }
            if !offload {
                let request = GenerateRequest {
                    input_ids: Some(vec![1, 2, 3]),
                    mm: Some(Box::new(MmData {
                        image_data: vec![MmItem::Source("data:image/png;base64,AAAA".into())],
                        ..Default::default()
                    })),
                    ..Default::default()
                };
                let error = rt
                    .mm_wiring
                    .runtime
                    .block_on(async {
                        tokio::time::timeout(WAIT, rt.core.process_multimodal(request))
                            .await
                            .unwrap()
                    })
                    .err()
                    .expect("in-process MM also sees the full queue");
                assert_eq!(error.http_status().as_u16(), code);
                assert_eq!(error.to_string(), message);
            }
            for conn in std::iter::once(active).chain(queued) {
                unblock.send(()).unwrap();
                assert!(read_response(conn).contains("gate released"));
            }
            rt.request_shutdown();
        }
    }

    /// A panic the only MM worker catches around one request fails only that
    /// request: it is answered with a 500 at once, counted in the pool's
    /// `request` series, and health stays 200. The worker goes on, so the
    /// next request through it reaches the scheduler and completes, and a
    /// drain is not held open.
    #[test]
    fn mm_request_panic_fails_only_that_request() {
        use crate::multi_modality::encoded::MmEncodedEntry;
        use crate::multi_modality::worker::{MediaError, MmProcessOutput, MmProcessor};
        use std::sync::atomic::AtomicBool;
        use std::time::{Duration, Instant};

        /// Panics on its first request; an empty result after that.
        #[derive(Default)]
        struct PanicsOnce(AtomicBool);
        impl MmProcessor for PanicsOnce {
            fn process(
                &self,
                input_ids: crate::message::types::TokenIds,
                _mm: crate::message::request::MmData,
            ) -> Result<MmProcessOutput, MediaError> {
                if !self.0.swap(true, Ordering::SeqCst) {
                    panic!("injected MM worker panic");
                }
                Ok(MmProcessOutput {
                    input_ids,
                    result: MmEncodedEntry {
                        items: Vec::new(),
                        token_ids: None,
                        mrope: None,
                    },
                    extension: None,
                })
            }
        }
        let panics = crate::api_server::core::ExtensionCounter::register(
            "sglang:frontend_thread_panics_total",
            "",
        );
        let series = |kind| [("thread_pool", "mm-worker"), ("kind", kind)];

        let (addr, _) = free_loopback_addrs();
        let mut cfg = test_config(addr, None);
        let mut server_args = test_server_args();
        server_args.model_config.is_multimodal = true;
        cfg.server_args = Arc::new(server_args);
        let rt = start(cfg, None).expect("start runtime");
        rt.start_mm_workers_with_processor(Arc::new(PanicsOnce::default()), 1, false);
        let before = panics
            .value(&series("request"))
            .expect("series created at zero");
        let deaths_before = panics.value(&series("thread_death"));
        let stop = &AtomicBool::new(false);
        let ring = &rt.from_scheduler_tx;
        std::thread::scope(|scope| {
            // Scheduler output keeps moving, so the deep probe passes unless
            // health is failed. Bounded, so a failed assertion cannot hang.
            let deadline = Instant::now() + Duration::from_secs(30);
            scope.spawn(move || {
                while !stop.load(Ordering::SeqCst) && Instant::now() < deadline {
                    ring.push(crate::message::response::frame_health_ack());
                    std::thread::sleep(Duration::from_millis(10));
                }
            });
            let health = read_response(send_http(addr, "GET", "/health", ""));
            assert!(health.starts_with("HTTP/1.1 200"), "{health}");

            let generate = |rid: &str| {
                format!(
                    r#"{{"rid":"{rid}","input_ids":[1,2,3],"image_data":"data:image/png;base64,AAAA"}}"#
                )
            };
            let started = Instant::now();
            let response = read_response(send_http(addr, "POST", "/generate", &generate("bad")));
            assert!(response.starts_with("HTTP/1.1 500"), "{response}");
            assert!(response.contains("panicked"), "{response}");
            assert!(started.elapsed() < Duration::from_secs(5));
            // Recorded before the 500 is sent.
            assert_eq!(panics.value(&series("request")), Some(before + 1));
            assert_eq!(panics.value(&series("thread_death")), deaths_before);

            // The same worker serves the next request: it reaches the
            // scheduler ring (behind the startup GC freeze and the probe).
            let good = send_http(addr, "POST", "/generate", &generate("good"));
            let rid = loop {
                assert!(
                    rt.to_scheduler_rx.wait(Duration::from_secs(5)),
                    "the request after the panic never reached the scheduler"
                );
                let found = rt
                    .to_scheduler_rx
                    .drain(16)
                    .into_iter()
                    .find_map(|request| {
                        let header = rmpv::decode::read_value(&mut &request.header[..]).ok()?;
                        let rid = header.as_array()?.get(1)?.as_str()?;
                        rid.starts_with("good").then(|| rid.to_owned())
                    });
                if let Some(rid) = found {
                    break rid;
                }
            };
            assert!(rt.from_scheduler_tx.push(terminal_token_frame(rid, &[7])));
            let response = read_response(good);
            assert!(response.starts_with("HTTP/1.1 200"), "{response}");

            assert!(
                rt.fatal_failure_rx.is_empty(),
                "a request panic is not fatal"
            );
            for path in ["/health", "/health_generate"] {
                let response = read_response(send_http(addr, "GET", path, ""));
                assert!(response.starts_with("HTTP/1.1 200"), "{path}: {response}");
            }
            stop.store(true, Ordering::SeqCst);
        });

        rt.begin_drain(false);
        wait_drain_complete(&rt);
        assert_eq!(
            rt.core.drain_force_reason(),
            None,
            "the drain was not forced"
        );
        rt.request_shutdown();
    }

    /// A panic in a stage the server cannot serve without (intake, or the
    /// scheduler-output dispatcher) is also a fatal failure naming the thread,
    /// for the launching process to take the server down at once.
    #[test]
    fn singleton_stage_panic_is_a_fatal_failure() {
        use crate::tokenizer_manager::from_scheduler::DISPATCH_TAG_TEST_PANIC;
        use crate::tokenizer_manager::to_scheduler::TEST_PANIC_RID;
        use std::time::{Duration, Instant};

        let panics = crate::api_server::core::ExtensionCounter::register(
            "sglang:frontend_thread_panics_total",
            "",
        );
        for stage in ["to-scheduler", "from-scheduler"] {
            let (addr, _) = free_loopback_addrs();
            let rt = start(test_config(addr, None), None).expect("start runtime");
            let series = [("thread_pool", stage), ("kind", "thread_death")];
            let before = panics.value(&series).expect("series created at zero");
            let _request = if stage == "to-scheduler" {
                let body = format!(r#"{{"rid":"{TEST_PANIC_RID}","input_ids":[1]}}"#);
                Some(send_http(addr, "POST", "/generate", &body))
            } else {
                let frame = bytes::Bytes::from_static(&[DISPATCH_TAG_TEST_PANIC]);
                assert!(rt.from_scheduler_tx.push(frame));
                None
            };
            let failure = std::thread::scope(|scope| {
                let waiter = scope.spawn(|| rt.wait_fatal_failure());
                let deadline = Instant::now() + Duration::from_secs(5);
                while !waiter.is_finished() && Instant::now() < deadline {
                    std::thread::sleep(Duration::from_millis(10));
                }
                if !waiter.is_finished() {
                    // Unblocks the wait: nothing was reported.
                    rt.request_shutdown();
                }
                waiter.join().unwrap()
            });
            let failure = failure.unwrap_or_else(|| panic!("{stage}: no fatal failure"));
            assert!(
                failure.starts_with(&format!("frontend thread {stage}-0 panicked: injected")),
                "{failure}"
            );
            assert_eq!(panics.value(&series), Some(before + 1), "{stage}");
            let health = read_response(send_http(addr, "GET", "/health_generate", ""));
            assert!(health.starts_with("HTTP/1.1 503"), "{stage}: {health}");
            rt.request_shutdown();
        }
    }

    /// An embedding package's `http_layer` wraps the served app: its own route
    /// serves, and its middleware sees the built-in routes' responses. With an
    /// API key, its route needs the key as the built-in ones do, and so does
    /// an unknown path; the PD bootstrap registry of a prefill server stays
    /// open, as Python serves it on its own server.
    #[test]
    fn http_layer_wraps_the_served_app() {
        use std::io::{Read, Write};

        let probe = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = probe.local_addr().unwrap();
        drop(probe);
        let layer: HttpLayer = Arc::new(|app: axum::Router| {
            app.route("/embedder", axum::routing::get(|| async { "embedded" }))
                .layer(axum::middleware::map_response(
                    |mut response: axum::response::Response| async move {
                        response
                            .headers_mut()
                            .insert("x-embedder", axum::http::HeaderValue::from_static("1"));
                        response
                    },
                ))
        });
        let mut cfg = test_config(addr, None);
        cfg.server_args = Arc::new(ServerArgs {
            api_keys: crate::message::config::ApiKeys::new(Some("sk-test".into()), None),
            disaggregation_mode: crate::message::config::DisaggregationMode::Prefill,
            ..test_server_args()
        });
        let rt = start(cfg, Some(layer)).expect("start runtime");
        let get = |path: &str, key: Option<&str>| {
            let mut conn = std::net::TcpStream::connect(addr).expect("connect");
            let authorization = key.map_or(String::new(), |key| {
                format!("Authorization: Bearer {key}\r\n")
            });
            write!(
                conn,
                "GET {path} HTTP/1.1\r\nHost: t\r\n{authorization}Connection: close\r\n\r\n"
            )
            .unwrap();
            let mut response = String::new();
            conn.read_to_string(&mut response).unwrap();
            response
        };
        let key = Some("sk-test");
        let model_info = get("/model_info", key);
        assert!(model_info.starts_with("HTTP/1.1 200"), "{model_info}");
        assert!(model_info.contains("x-embedder: 1"), "{model_info}");
        let embedded = get("/embedder", key);
        assert!(embedded.starts_with("HTTP/1.1 200"), "{embedded}");
        assert!(embedded.ends_with("\r\n\r\nembedded"), "{embedded}");

        for path in ["/model_info", "/embedder", "/no_such_route"] {
            let response = get(path, None);
            assert!(response.starts_with("HTTP/1.1 401"), "{path}: {response}");
        }
        let unknown = get("/no_such_route", key);
        assert!(unknown.starts_with("HTTP/1.1 404"), "{unknown}");
        let bootstrap = get("/route", None);
        assert!(!bootstrap.starts_with("HTTP/1.1 401"), "{bootstrap}");

        rt.request_shutdown();
    }

    /// `SGLANG_ENABLE_REQUEST_DECOMPRESSION` answers as Python's middleware
    /// does. A body tagged `x-body-compressed: zstd` reaches an embedding
    /// package's layer and every route decompressed, with the header dropped
    /// and the content length fixed, and without a size cap; multiple frames
    /// decode as one body, and an empty body stays empty. An unknown method, a corrupt payload or a frame
    /// needing a window over libzstd's 128 MiB default is a plain-text 400
    /// that reaches neither the layer nor the scheduler. Turned off, the
    /// header is ignored.
    #[test]
    fn compressed_request_bodies_match_python_decompression() {
        use std::io::{Read, Write};
        use std::sync::Mutex;
        use std::time::Duration;

        fn http_request(
            addr: std::net::SocketAddr,
            path: &str,
            compression: Option<&str>,
            body: &[u8],
        ) -> String {
            let mut conn = std::net::TcpStream::connect(addr).expect("connect");
            conn.set_read_timeout(Some(Duration::from_secs(10)))
                .unwrap();
            let compression = compression
                .map(|method| format!("x-body-compressed: {method}\r\n"))
                .unwrap_or_default();
            write!(
                conn,
                "POST {path} HTTP/1.1\r\nHost: t\r\nContent-Type: application/json\r\n\
                 {compression}Content-Length: {}\r\nConnection: close\r\n\r\n",
                body.len()
            )
            .unwrap();
            conn.write_all(body).unwrap();
            let mut response = String::new();
            conn.read_to_string(&mut response).unwrap();
            response
        }
        // The status line and body: the `date` header can differ between two
        // otherwise identical responses.
        fn status_and_body(response: &str) -> (&str, &str) {
            let (head, body) = response.split_once("\r\n\r\n").expect("response head");
            (head.lines().next().unwrap_or_default(), body)
        }
        fn zstd_frames(body: &[u8], frames: usize, window_log: u32) -> Vec<u8> {
            body.chunks(body.len().div_ceil(frames))
                .flat_map(|chunk| {
                    let mut encoder = zstd::stream::write::Encoder::new(Vec::new(), 3).unwrap();
                    encoder
                        .set_parameter(zstd::zstd_safe::CParameter::WindowLog(window_log))
                        .unwrap();
                    encoder.write_all(chunk).unwrap();
                    encoder.finish().unwrap()
                })
                .collect()
        }
        let zstd = |body: &[u8]| zstd_frames(body, 1, 20);

        // What the embedding package's layer read: path, whether the
        // compression header was still set, content length, body.
        type Seen = (String, bool, Option<String>, Vec<u8>);
        let seen = Arc::new(Mutex::new(Vec::<Seen>::new()));
        let recorder = seen.clone();
        let layer: HttpLayer = Arc::new(move |app: axum::Router| {
            let recorder = recorder.clone();
            app.layer(axum::middleware::from_fn(
                move |request: axum::extract::Request, next: axum::middleware::Next| {
                    let recorder = recorder.clone();
                    async move {
                        let (parts, body) = request.into_parts();
                        let body = axum::body::to_bytes(body, usize::MAX).await.unwrap();
                        recorder.lock().unwrap().push((
                            parts.uri.path().to_owned(),
                            parts.headers.contains_key("x-body-compressed"),
                            parts
                                .headers
                                .get("content-length")
                                .map(|value| value.to_str().unwrap().to_owned()),
                            body.to_vec(),
                        ));
                        let request =
                            axum::extract::Request::from_parts(parts, axum::body::Body::from(body));
                        next.run(request).await
                    }
                },
            ))
        });
        let (addr, _) = free_loopback_addrs();
        let mut cfg = test_config(addr, None);
        cfg.server_args = Arc::new(ServerArgs {
            enable_request_decompression: true,
            ..test_server_args()
        });
        let rt = start(cfg, Some(layer)).expect("start runtime");
        take_startup_freeze_gc(&rt);

        let generate =
            br#"{"input_ids":[1,2,3],"stream":false,"sampling_params":{"max_new_tokens":8}}"#;
        let compressed = zstd(generate);
        let request =
            std::thread::spawn(move || http_request(addr, "/generate", Some("zstd"), &compressed));
        assert!(
            rt.to_scheduler_rx.wait(Duration::from_secs(5)),
            "the compressed request did not reach the scheduler ring"
        );
        let requests = rt.to_scheduler_rx.drain(1);
        let input = requests[0]
            .buffers
            .iter()
            .find(|buffer| buffer.name == "input_ids")
            .expect("input token buffer");
        assert_eq!(input.shape, vec![3]);
        let rid = scheduler_rid(&requests[0].header);
        assert!(
            rt.from_scheduler_tx
                .push(terminal_token_frame(rid, &[9, 10]))
        );
        let response = request.join().unwrap();
        let (status, body) = status_and_body(&response);
        assert_eq!(status, "HTTP/1.1 200 OK", "{response}");
        assert!(body.contains(r#""output_ids":[9,10]"#), "{response}");
        assert_eq!(
            seen.lock().unwrap().pop(),
            Some((
                "/generate".to_owned(),
                false,
                Some(generate.len().to_string()),
                generate.to_vec()
            ))
        );

        // Each route answers a compressed body as it answers the plain one;
        // the padded body inflates ~16 MiB from a few KiB.
        let padded = format!(r#"{{"input_ids":[1],"text":"x"{}}}"#, " ".repeat(16 << 20));
        for (path, plain) in [
            ("/generate", br#"{"input_ids":[1],"text":"x"}"#.to_vec()),
            ("/generate", padded.into_bytes()),
            ("/v1/completions", b"{}".to_vec()),
            ("/v1/chat/completions", b"{}".to_vec()),
        ] {
            let expected = http_request(addr, path, None, &plain);
            assert!(
                status_and_body(&expected).0.starts_with("HTTP/1.1 400"),
                "{expected}"
            );
            for compressed in [zstd(&plain), zstd_frames(&plain, 2, 20)] {
                let response = http_request(addr, path, Some("zstd"), &compressed);
                assert_eq!(status_and_body(&response), status_and_body(&expected));
                let (seen_path, still_compressed, _, seen_body) =
                    seen.lock().unwrap().pop().unwrap();
                assert_eq!(seen_path, path);
                assert!(!still_compressed);
                assert!(seen_body == plain, "{path}: the layer saw another body");
            }
        }
        let empty = http_request(addr, "/generate", None, b"");
        assert!(
            status_and_body(&empty).0.starts_with("HTTP/1.1 400"),
            "{empty}"
        );
        let tagged_empty = http_request(addr, "/generate", Some("zstd"), b"");
        assert_eq!(status_and_body(&tagged_empty), status_and_body(&empty));

        seen.lock().unwrap().clear();
        let unsupported =
            |method: &str| format!("unsupported x-body-compressed '{method}'; supported: ['zstd']");
        for (method, body, message) in [
            ("gzip", zstd(generate), unsupported("gzip")),
            ("ZSTD", zstd(generate), unsupported("ZSTD")),
            (
                "zstd",
                b"not-zstd-data".to_vec(),
                "decompress failed".to_owned(),
            ),
            (
                "zstd",
                [zstd(generate), b"garbage".to_vec()].concat(),
                "decompress failed".to_owned(),
            ),
            (
                "zstd",
                zstd_frames(generate, 1, 28),
                "decompress failed".to_owned(),
            ),
        ] {
            let response = http_request(addr, "/generate", Some(method), &body);
            let (head, body) = response.split_once("\r\n\r\n").unwrap();
            assert!(head.starts_with("HTTP/1.1 400"), "{response}");
            assert!(
                !head.to_ascii_lowercase().contains("content-type"),
                "{response}"
            );
            assert_eq!(body, message);
        }
        assert!(seen.lock().unwrap().is_empty());
        assert!(!rt.to_scheduler_rx.wait(Duration::from_millis(200)));
        rt.request_shutdown();

        let (addr, _) = free_loopback_addrs();
        let rt = start(test_config(addr, None), None).expect("start runtime");
        take_startup_freeze_gc(&rt);
        let compressed = zstd(generate);
        let tagged = http_request(addr, "/generate", Some("zstd"), &compressed);
        let untagged = http_request(addr, "/generate", None, &compressed);
        assert!(
            status_and_body(&untagged).0.starts_with("HTTP/1.1 400"),
            "{untagged}"
        );
        assert_eq!(status_and_body(&tagged), status_and_body(&untagged));
        assert!(!rt.to_scheduler_rx.wait(Duration::from_millis(200)));
        rt.request_shutdown();
    }

    /// Regression: a port conflict must fail `start` (so the scheduler doesn't
    /// advertise ready), not return an `Ok` runtime whose listener never binds.
    #[test]
    fn start_fails_on_port_conflict() {
        // Hold the port so the runtime's bind conflicts (EADDRINUSE).
        let hog = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = hog.local_addr().unwrap();

        let server_args = test_server_args();
        let cfg = RuntimeConfig {
            rust_server_args: RustServerServerArgs {
                http_addr: addr,
                http_api_worker_num: 1,
                ..Default::default()
            },
            server_args: Arc::new(server_args),
            generate_hook: None,
            generate_body_hook: None,
            generate_validator: None,
            abort_hook: None,
            server_info_state_keys: Vec::new(),
            keep_received_body: false,
            client_identity_extractor: None,
        };
        let err = match start(cfg, None) {
            Ok(_) => panic!("bind conflict must fail startup, got Ok"),
            Err(e) => e,
        };
        assert!(err.contains("bind"), "error should mention bind: {err}");
    }

    /// A configured gRPC bind is part of startup, not a best-effort side task:
    /// failure returns synchronously and releases the HTTP listener acquired
    /// immediately before it.
    #[test]
    fn grpc_port_conflict_fails_startup_without_leaking_http_listener() {
        let grpc_hog = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let grpc_addr = grpc_hog.local_addr().unwrap();
        // Choose HTTP while the gRPC port remains occupied, guaranteeing that
        // the two addresses differ.
        let http_probe = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let http_addr = http_probe.local_addr().unwrap();
        drop(http_probe);

        let error = match start(test_config(http_addr, Some(grpc_addr)), None) {
            Ok(_) => panic!("gRPC bind conflict must fail startup"),
            Err(error) => error,
        };
        assert!(error.contains("gRPC listener"), "unexpected error: {error}");
        assert!(error.contains(&grpc_addr.to_string()));

        let rebound = std::net::TcpListener::bind(http_addr)
            .expect("failed startup must release its pre-bound HTTP listener");
        drop(rebound);
    }

    /// Answer the startup warmup request with a scheduler error.
    fn fail_warmup(rt: &Runtime) {
        assert!(
            rt.to_scheduler_rx.wait(std::time::Duration::from_secs(5)),
            "the startup warmup did not reach the scheduler ring"
        );
        let requests = rt.to_scheduler_rx.drain(1);
        let rid = scheduler_rid(&requests[0].header);
        assert!(
            rt.from_scheduler_tx
                .push(crate::message::response::frame_error(&rid, "warmup boom"))
        );
    }

    /// A startup warmup the scheduler fails reaches `wait_fatal_failure`,
    /// which the launching process turns into Python's teardown; the health
    /// endpoint never reports the server ready.
    #[test]
    fn failed_startup_warmup_is_reported() {
        let (http_addr, _) = free_loopback_addrs();
        let mut cfg = test_config(http_addr, None);
        cfg.server_args = Arc::new(ServerArgs {
            skip_server_warmup: false,
            ..test_server_args()
        });
        let rt = start(cfg, None).expect("start runtime");
        fail_warmup(&rt);
        let failure = std::thread::scope(|scope| {
            let waiter = scope.spawn(|| rt.wait_fatal_failure());
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
            while !waiter.is_finished() && std::time::Instant::now() < deadline {
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
            // Unblocks the wait if nothing was reported.
            rt.request_shutdown();
            waiter.join().unwrap()
        });
        let failure = failure.expect("a reported failure");
        assert!(failure.contains("warmup boom"), "{failure}");
        assert!(!rt.core.is_ready());
    }

    /// In PD mode a warmup the scheduler answers with an error leaves the
    /// server up for the health probe to judge, as Python's does for a
    /// non-200 warmup; nothing is reported, and shutdown ends the wait.
    #[test]
    fn failed_pd_startup_warmup_leaves_health_to_the_probe() {
        let (http_addr, _) = free_loopback_addrs();
        let mut cfg = test_config(http_addr, None);
        cfg.server_args = Arc::new(ServerArgs {
            skip_server_warmup: false,
            disaggregation_mode: crate::message::config::DisaggregationMode::Decode,
            ..test_server_args()
        });
        let rt = start(cfg, None).expect("start runtime");
        fail_warmup(&rt);
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while !rt.core.is_ready() {
            assert!(std::time::Instant::now() < deadline, "warmup never settled");
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        rt.request_shutdown();
        assert_eq!(rt.wait_fatal_failure(), None);
    }

    /// With `custom_warmups_pending`, the server is not serving and freezes no
    /// garbage collector until Python reports its `--warmups` finished, as
    /// Python freezes only after them, with or without a startup warmup.
    #[test]
    fn custom_warmups_hold_health_and_the_gc_freeze() {
        let (http_addr, _) = free_loopback_addrs();
        let mut cfg = test_config(http_addr, None);
        cfg.server_args = Arc::new(ServerArgs {
            custom_warmups_pending: true,
            ..test_server_args()
        });
        let rt = start(cfg, None).expect("start runtime");
        assert!(rt.core.is_ready(), "the startup warmup is skipped");
        assert!(!rt.core.is_serving());
        assert!(
            !rt.to_scheduler_rx
                .wait(std::time::Duration::from_millis(200)),
            "froze GC before the custom warmups finished"
        );
        rt.finish_custom_warmups();
        assert!(rt.core.is_serving());
        take_startup_freeze_gc(&rt);
        rt.request_shutdown();
    }

    /// End to end over the configured socket: the generated api.v1 client
    /// reaches the existing scheduler ring, and an existing scheduler frame is
    /// translated back into a protobuf frame. Shutdown then closes both
    /// transport listeners.
    #[test]
    fn configured_grpc_serves_generation_and_closes_with_http() {
        use std::time::Duration;

        let (http_addr, grpc_addr) = free_loopback_addrs();
        let rt = start(test_config(http_addr, Some(grpc_addr)), None).expect("start runtime");
        take_startup_freeze_gc(&rt);
        assert!(std::net::TcpStream::connect(http_addr).is_ok());

        let client_runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let mut stream = client_runtime.block_on(async {
            let mut client = connect_grpc(grpc_addr).await;
            tokio::time::timeout(
                Duration::from_secs(5),
                client.generate(grpc_ids_request(&[1, 2, 3], "network-generation")),
            )
            .await
            .expect("timed out starting Generate RPC")
            .expect("Generate RPC")
            .into_inner()
        });

        assert!(
            rt.to_scheduler_rx.wait(Duration::from_secs(2)),
            "gRPC request did not reach the scheduler ring"
        );
        let requests = rt.to_scheduler_rx.drain(1);
        assert_eq!(requests.len(), 1);
        let input = requests[0]
            .buffers
            .iter()
            .find(|buffer| buffer.name == "input_ids")
            .expect("input token buffer");
        assert_eq!(input.shape, vec![3]);
        let rid = scheduler_rid(&requests[0].header);
        assert!(
            rt.from_scheduler_tx
                .push(terminal_token_frame(rid, &[9, 10]))
        );

        let item = client_runtime
            .block_on(async {
                tokio::time::timeout(Duration::from_secs(2), stream.message()).await
            })
            .expect("timed out waiting for gRPC response")
            .expect("gRPC stream error")
            .expect("gRPC stream ended without a response");
        let Some(proto::generate_stream_item::Item::Frame(response)) = item.item else {
            panic!("expected a frame, got {item:?}");
        };
        assert_eq!(response.output_ids.map(|ids| ids.ids), Some(vec![9, 10]));
        let meta_info = response.meta_info.expect("frame meta_info");
        assert_eq!(meta_info.id, "network-generation");
        assert!(meta_info.finish_reason.is_some());

        rt.request_shutdown();
        assert!(std::net::TcpStream::connect(http_addr).is_err());
        assert!(std::net::TcpStream::connect(grpc_addr).is_err());
    }

    /// The other gRPC tests send token ids; text goes through the tokenizer pool first.
    #[test]
    fn grpc_text_is_tokenized_by_the_worker_pool() {
        let dir = std::env::temp_dir().join(format!("runtime-grpc-text-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("tokenizer.json");
        let tokenizer = serde_json::json!({
            "pre_tokenizer": {"type": "Whitespace"},
            "model": {"type": "WordLevel", "unk_token": "[UNK]", "vocab": {"[UNK]": 0, "hi": 1, "there": 2}},
        });
        std::fs::write(&file, tokenizer.to_string()).unwrap();

        let (http_addr, grpc_addr) = free_loopback_addrs();
        let mut cfg = test_config(http_addr, Some(grpc_addr));
        cfg.server_args = Arc::new(ServerArgs {
            skip_tokenizer_init: false,
            tokenizer_path: file.to_str().unwrap().into(),
            tokenizer_worker_num: 4,
            ..test_server_args()
        });
        let rt = start(cfg, None).expect("start runtime with four tokenizer workers");
        std::fs::remove_dir_all(&dir).unwrap();
        take_startup_freeze_gc(&rt);

        let client_runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let _stream = client_runtime.block_on(async {
            let request = proto::GenerateRequest {
                text: Some(proto::StringOrList {
                    value: Some(proto::string_or_list::Value::One("there hi".into())),
                }),
                input_ids: None,
                ..grpc_ids_request(&[], "text")
            };
            let mut client = connect_grpc(grpc_addr).await;
            client.generate(request).await.expect("Generate RPC")
        });

        assert!(
            rt.to_scheduler_rx.wait(std::time::Duration::from_secs(5)),
            "gRPC text did not reach the scheduler ring"
        );
        let requests = rt.to_scheduler_rx.drain(1);
        let input = requests[0]
            .buffers
            .iter()
            .find(|buffer| buffer.name == "input_ids")
            .expect("input token buffer");
        let BufferStore::Inline(ids) = &input.store else {
            panic!("expected inline ids, got {input:?}");
        };
        assert_eq!(ids.as_bytes(), bytemuck::cast_slice::<i64, u8>(&[2, 1]));
        rt.request_shutdown();
    }

    /// An HTTP attach reaches the scheduler ring; after a successful reply,
    /// gRPC returns the updated HiCache configuration, verifying that both
    /// transports share the same state.
    #[test]
    fn hicache_state_is_shared_between_http_and_grpc() {
        use std::io::{Read, Write};
        use std::time::Duration;

        let (http_addr, grpc_addr) = free_loopback_addrs();
        // Attach needs a configured admin key.
        let mut cfg = test_config(http_addr, Some(grpc_addr));
        cfg.server_args = Arc::new(ServerArgs {
            api_keys: crate::message::config::ApiKeys::new(None, Some("sk-admin".into())),
            ..test_server_args()
        });
        let rt = start(cfg, None).expect("start runtime");
        take_startup_freeze_gc(&rt);
        let request = std::thread::spawn(move || {
            let mut conn = std::net::TcpStream::connect(http_addr).unwrap();
            conn.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
            let body =
                r#"{"hicache_storage_backend":"file","hicache_write_policy":"write_through"}"#;
            write!(conn,
                "PUT /hicache/storage-backend HTTP/1.1\r\nHost: t\r\nAuthorization: Bearer sk-admin\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len()
            ).unwrap();
            let mut response = String::new();
            conn.read_to_string(&mut response).unwrap();
            response
        });
        assert!(rt.to_scheduler_rx.wait(Duration::from_secs(5)));
        let requests = rt.to_scheduler_rx.drain(1);
        assert_eq!(requests.len(), 1);
        let rid = scheduler_rid(&requests[0].header);
        let payload = rmp_serde::to_vec_named(&serde_json::json!({
            "success": true, "message": "attached",
        }))
        .unwrap();
        assert!(
            rt.from_scheduler_tx
                .push(crate::message::response::frame_control_result(
                    &rid, &payload
                ))
        );
        let response = request.join().unwrap();
        assert!(response.starts_with("HTTP/1.1 200"), "{response}");
        let (_, body) = response.split_once("\r\n\r\n").unwrap();
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(body).unwrap(),
            serde_json::json!({"success": true, "message": "attached"})
        );

        let client_runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let status = client_runtime.block_on(async {
            let mut client = connect_grpc(grpc_addr).await;
            tokio::time::timeout(
                Duration::from_secs(5),
                client.get_hi_cache_storage(proto::GetHiCacheStorageRequest {}),
            )
            .await
            .unwrap()
            .unwrap()
            .into_inner()
        });
        assert_eq!(
            status,
            proto::HiCacheStatus {
                hicache_storage_backend: Some("file".into()),
                hicache_write_policy: Some("write_through".into()),
                ..Default::default()
            }
        );
        rt.request_shutdown();
    }

    /// The Python-backed gRPC listener accepts bodies above Tonic's 4 MiB
    /// default. Keep that transport policy on the Rust frontend; reaching
    /// adapter validation proves the body decoded.
    #[test]
    fn grpc_listener_preserves_existing_large_message_limit() {
        use tonic::Code;

        let (http_addr, grpc_addr) = free_loopback_addrs();
        let rt = start(test_config(http_addr, Some(grpc_addr)), None).expect("start runtime");
        let client_runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let error = client_runtime.block_on(async {
            let client = connect_grpc(grpc_addr).await;
            let mut client = client.max_encoding_message_size(64 * 1024 * 1024);
            tokio::time::timeout(
                std::time::Duration::from_secs(10),
                client.generate(proto::GenerateRequest {
                    // `text` and `input_ids` together is a normalization
                    // error: an INVALID_ARGUMENT status proves the >4 MiB
                    // protobuf reached the adapter instead of Tonic rejecting
                    // it on size.
                    text: Some(proto::StringOrList {
                        value: Some(proto::string_or_list::Value::One(
                            "x".repeat(5 * 1024 * 1024),
                        )),
                    }),
                    ..grpc_ids_request(&[1], "large")
                }),
            )
            .await
            .expect("timed out sending large Generate RPC")
            .expect_err("text and input_ids together must fail")
        });
        assert_eq!(error.code(), Code::InvalidArgument);

        rt.request_shutdown();
        assert!(std::net::TcpStream::connect(grpc_addr).is_err());
    }

    /// Tonic's unbounded graceful-drain API waits for open HTTP/2 connections.
    /// Keep a generated response stream live to ensure the frontend's shared
    /// shutdown remains bounded and cancels it instead.
    #[test]
    fn grpc_shutdown_returns_promptly_with_in_flight_generation() {
        use std::time::{Duration, Instant};

        let (http_addr, grpc_addr) = free_loopback_addrs();
        let rt = start(test_config(http_addr, Some(grpc_addr)), None).expect("start runtime");
        take_startup_freeze_gc(&rt);
        let client_runtime = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(1)
            .enable_all()
            .build()
            .unwrap();
        let (_client, _stream) = client_runtime.block_on(async {
            let mut client = connect_grpc(grpc_addr).await;
            let stream = tokio::time::timeout(
                Duration::from_secs(5),
                client.generate(grpc_ids_request(&[1, 2, 3], "in-flight")),
            )
            .await
            .expect("timed out starting Generate RPC")
            .expect("Generate RPC")
            .into_inner();
            (client, stream)
        });
        assert!(rt.to_scheduler_rx.wait(Duration::from_secs(2)));

        let started = Instant::now();
        rt.request_shutdown();
        assert!(
            started.elapsed() < Duration::from_secs(3),
            "shutdown waited for an open gRPC stream: {:?}",
            started.elapsed()
        );
        assert!(std::net::TcpStream::connect(http_addr).is_err());
        assert!(std::net::TcpStream::connect(grpc_addr).is_err());
    }

    /// With metrics on, the runtime exports each stage queue's depth from the
    /// start.
    #[test]
    fn runtime_exports_its_queue_depths() {
        use std::time::{Duration, Instant};

        let dir = std::env::temp_dir().join(format!("runtime-queues-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (addr, _) = free_loopback_addrs();
        let mut cfg = test_config(addr, None);
        cfg.server_args = Arc::new(ServerArgs {
            metrics: Some(crate::message::config::MetricsConfig::for_dir(&dir)),
            ..test_server_args()
        });
        let rt = start(cfg, None).expect("start runtime");
        take_startup_freeze_gc(&rt);
        let metrics = Arc::clone(rt.core.metrics().unwrap());
        let depths = || {
            ["intake", "tokenizer", "mm", "scheduler"].map(|stage| {
                metrics.exported(&format!(
                    r#"sglang:frontend_queue_depth{{stage="{stage}"}}"#
                ))
            })
        };
        assert_eq!(depths(), [Some(0.0); 4]);
        // No scheduler drains the ring here, so the request stays queued.
        let _waiting = send_http(addr, "POST", "/generate", r#"{"input_ids":[1,2,3]}"#);
        let deadline = Instant::now() + Duration::from_secs(5);
        while depths()[3] != Some(1.0) && Instant::now() < deadline {
            std::thread::yield_now();
        }
        assert_eq!(depths(), [Some(0.0), Some(0.0), Some(0.0), Some(1.0)]);
        rt.request_shutdown();
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Every abort by rid reaches the package's abort hook, from each entry:
    /// `/abort_request`, an abort another DP rank's listener relays
    /// (`/internal/peer`), and the gRPC `Abort`. An `abort_all` or an empty
    /// rid names no request, and does not.
    #[test]
    fn every_abort_by_rid_reaches_the_abort_hook() {
        use crate::message::ids::Rid;
        use crate::message::io_struct::{AbortReq, ControlRequest};
        use std::io::Write;

        #[derive(Debug, Default)]
        struct Named(Mutex<Vec<String>>);
        impl crate::AbortHook for Named {
            fn named_abort(&self, rid: &str) {
                self.0.lock().unwrap().push(rid.to_owned());
            }
        }

        let (http_addr, grpc_addr) = free_loopback_addrs();
        let named = Arc::new(Named::default());
        let mut server_args = test_server_args();
        // The listener table names this listener, so its relay route serves
        // the requests that present its token.
        server_args.deployment_info.rust_server_endpoints =
            vec![crate::message::config::RustServerEndpoint {
                dp_rank: 0,
                endpoint: format!("http://{http_addr}"),
                tls_endpoint: None,
                peer_token: Some("own-token".into()),
            }];
        let cfg = RuntimeConfig {
            abort_hook: Some(named.clone()),
            server_args: Arc::new(server_args),
            ..test_config(http_addr, Some(grpc_addr))
        };
        let rt = start(cfg, None).expect("start runtime");
        for body in [
            r#"{"rid":"http"}"#,
            r#"{"rid":""}"#,
            r#"{"rid":"all","abort_all":true}"#,
        ] {
            let response = read_response(send_http(http_addr, "POST", "/abort_request", body));
            assert!(response.starts_with("HTTP/1.1 200"), "{body}: {response}");
        }
        for abort in [
            AbortReq::new("relayed".into(), false),
            AbortReq::new(Rid::new().to_string(), true),
        ] {
            let body = ControlRequest::AbortReq(abort).encode().unwrap();
            let mut conn = std::net::TcpStream::connect(http_addr).unwrap();
            write!(
                conn,
                "POST /internal/peer HTTP/1.1\r\nHost: t\r\nContent-Length: {}\r\n\
                 x-sglang-peer-token: own-token\r\nConnection: close\r\n\r\n",
                body.len()
            )
            .unwrap();
            conn.write_all(&body).unwrap();
            // The reply body is msgpack.
            let mut response = Vec::new();
            std::io::Read::read_to_end(&mut conn, &mut response).unwrap();
            assert!(response.starts_with(b"HTTP/1.1 200"));
        }
        let client_runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        client_runtime.block_on(async {
            let mut client = connect_grpc(grpc_addr).await;
            for (rid, abort_all) in [("grpc", false), ("", true)] {
                let request = proto::AbortRequest {
                    rid: rid.into(),
                    abort_all,
                };
                client.abort(request).await.expect("Abort RPC");
            }
        });
        assert_eq!(*named.0.lock().unwrap(), ["http", "relayed", "grpc"]);
        rt.request_shutdown();
    }

    /// The connection window `h2c_config` sets: not hyper's default (1 MiB),
    /// and under the server's 1 MiB stream window, so a client sees it.
    const H2C_CONNECTION_WINDOW: usize = 512 * 1024;

    /// The test runtime config with `--enable-http2`, a stream limit of 7 and
    /// a connection window of `H2C_CONNECTION_WINDOW`, and with
    /// `--incremental-streaming-output`, so a stream sends every scheduler
    /// output as its own event rather than merging a backlog into one.
    fn h2c_config(http_addr: std::net::SocketAddr) -> RuntimeConfig {
        RuntimeConfig {
            server_args: Arc::new(ServerArgs {
                http2: Some(crate::message::config::Http2Config {
                    max_concurrent_streams: 7,
                    initial_connection_window_size: H2C_CONNECTION_WINDOW as u32,
                }),
                incremental_streaming_output: true,
                ..test_server_args()
            }),
            ..test_config(http_addr, None)
        }
    }

    /// An h2c (prior knowledge) client on a fresh connection, driven by
    /// `client_rt`. Its send buffer is past the server's windows, so the
    /// capacity it sees is what the server granted.
    fn h2c_client(
        client_rt: &tokio::runtime::Runtime,
        addr: std::net::SocketAddr,
    ) -> h2::client::SendRequest<bytes::Bytes> {
        client_rt.block_on(async move {
            let tcp = tokio::net::TcpStream::connect(addr).await.expect("connect");
            let (client, connection) = h2::client::Builder::new()
                .max_send_buffer_size(4 * 1024 * 1024)
                .handshake(tcp)
                .await
                .expect("h2 handshake");
            tokio::spawn(async move {
                let _ = connection.await;
            });
            client.ready().await.expect("h2 client ready")
        })
    }

    /// POST `body` to `/generate` on a new stream: the response and the
    /// request's send half, whose reset cancels the stream.
    fn h2c_generate(
        client: &mut h2::client::SendRequest<bytes::Bytes>,
        body: &str,
    ) -> (h2::client::ResponseFuture, h2::SendStream<bytes::Bytes>) {
        let request = http::Request::post("http://t/generate")
            .header("content-type", "application/json")
            .body(())
            .unwrap();
        let (response, mut stream) = client.send_request(request, false).expect("send request");
        stream
            .send_data(bytes::Bytes::copy_from_slice(body.as_bytes()), true)
            .expect("send body");
        (response, stream)
    }

    /// A response's status and whole body.
    async fn h2c_read(response: h2::client::ResponseFuture) -> (u16, String) {
        let response = response.await.expect("h2 response");
        let status = response.status().as_u16();
        let mut body = response.into_body();
        let mut text = Vec::new();
        while let Some(chunk) = body.data().await {
            let chunk = chunk.expect("h2 body");
            let _ = body.flow_control().release_capacity(chunk.len());
            text.extend_from_slice(&chunk);
        }
        (status, String::from_utf8(text).unwrap())
    }

    /// With `--enable-http2` the listener serves h2c beside HTTP/1.1 on the
    /// same port, as Python's Granian server does: it advertises the
    /// configured stream limit and connection window, and a unary generation
    /// and a stream of many small events (one DATA frame each) complete over
    /// HTTP/2.
    #[test]
    fn h2c_serves_generation_beside_http1() {
        let (addr, _) = free_loopback_addrs();
        let rt = start(h2c_config(addr), None).expect("start runtime");
        take_startup_freeze_gc(&rt);
        let client_rt = tokio::runtime::Runtime::new().unwrap();
        let mut client = h2c_client(&client_rt, addr);

        let (response, _stream) = h2c_generate(
            &mut client,
            r#"{"input_ids":[1,2,3],"sampling_params":{"max_new_tokens":8}}"#,
        );
        let response = client_rt.spawn(h2c_read(response));
        let rid = next_scheduler_rid(&rt);
        assert!(rt.from_scheduler_tx.push(terminal_token_frame(rid, &[9])));
        let (status, body) = client_rt.block_on(response).unwrap();
        assert_eq!(status, 200, "{body}");
        assert!(body.contains("[9]"), "{body}");
        assert_eq!(client.current_max_send_streams(), 7);

        let (response, _stream) = h2c_generate(
            &mut client,
            r#"{"input_ids":[1,2,3],"stream":true,"sampling_params":{"max_new_tokens":512}}"#,
        );
        let response = client_rt.spawn(h2c_read(response));
        let rid = next_scheduler_rid(&rt);
        for token in 0..300 {
            assert!(
                rt.from_scheduler_tx
                    .push(token_frame(rid.clone(), &[token], false))
            );
        }
        assert!(rt.from_scheduler_tx.push(terminal_token_frame(rid, &[300])));
        let (status, body) = client_rt
            .block_on(async {
                tokio::time::timeout(std::time::Duration::from_secs(10), response).await
            })
            .expect("the stream never ended")
            .unwrap();
        assert_eq!(status, 200, "{body}");
        let events = body
            .strip_suffix("data: [DONE]\n\n")
            .unwrap_or_else(|| panic!("stream cut: {body}"))
            .split_terminator("\n\n")
            .map(|event| {
                let data = event.strip_prefix("data: ").expect("a data event");
                serde_json::from_str::<serde_json::Value>(data).unwrap()["output_ids"].clone()
            })
            .collect::<Vec<_>>();
        // One event per output, each with its one token.
        let expected = (0..=300).map(|token| serde_json::json!([token]));
        assert!(events.into_iter().eq(expected), "{body}");

        // A request body may take the whole connection window, no more. A
        // fresh connection, so no earlier body holds part of it.
        let mut client = h2c_client(&client_rt, addr);
        let request = http::Request::post("http://t/generate")
            .header("content-type", "application/json")
            .body(())
            .unwrap();
        let (_response, mut stream) = client.send_request(request, false).unwrap();
        stream.reserve_capacity(2 * H2C_CONNECTION_WINDOW);
        client_rt.block_on(async {
            let granted = async {
                while stream.capacity() < H2C_CONNECTION_WINDOW {
                    std::future::poll_fn(|cx| stream.poll_capacity(cx))
                        .await
                        .expect("capacity")
                        .expect("h2 capacity");
                }
            };
            tokio::time::timeout(std::time::Duration::from_secs(5), granted)
                .await
                .expect("the connection window was never granted");
            // Anything past the window would have come with it.
            tokio::time::sleep(std::time::Duration::from_millis(100)).await;
        });
        assert_eq!(stream.capacity(), H2C_CONNECTION_WINDOW);
        stream.send_reset(h2::Reason::CANCEL);

        let response = read_response(send_http(addr, "GET", "/model_info", ""));
        assert!(response.starts_with("HTTP/1.1 200"), "{response}");
        rt.request_shutdown();
    }

    /// A client's RST_STREAM aborts its request, as a hang-up does over
    /// HTTP/1.1: mid-stream, and before a unary request has its response.
    #[test]
    fn h2c_stream_reset_aborts_the_request() {
        let (addr, _) = free_loopback_addrs();
        let rt = start(h2c_config(addr), None).expect("start runtime");
        take_startup_freeze_gc(&rt);
        let client_rt = tokio::runtime::Runtime::new().unwrap();
        let mut client = h2c_client(&client_rt, addr);
        for streaming in [true, false] {
            let (response, mut stream) = h2c_generate(
                &mut client,
                &format!(
                    r#"{{"input_ids":[1,2,3],"stream":{streaming},"sampling_params":{{"max_new_tokens":8}}}}"#
                ),
            );
            let rid = next_scheduler_rid(&rt);
            // Held until the reset, so the stream stays open.
            let _body = streaming.then(|| {
                assert!(
                    rt.from_scheduler_tx
                        .push(token_frame(rid.clone(), &[7], false))
                );
                client_rt.block_on(async {
                    let response = response.await.expect("h2 response");
                    assert_eq!(response.status().as_u16(), 200);
                    let mut body = response.into_body();
                    body.data().await.expect("first event").expect("h2 body");
                    body
                })
            });
            stream.send_reset(h2::Reason::CANCEL);
            assert!(
                rt.to_scheduler_rx.wait(std::time::Duration::from_secs(5)),
                "streaming={streaming}: no abort after the stream reset"
            );
            let abort = rt.to_scheduler_rx.drain(1);
            let header = rmpv::decode::read_value(&mut &abort[0].header[..]).unwrap();
            assert_eq!(
                header[0].as_str(),
                Some("AbortReq"),
                "streaming={streaming}"
            );
            assert_eq!(
                header[1].as_str(),
                Some(rid.as_str()),
                "streaming={streaming}"
            );
        }
        rt.request_shutdown();
    }

    /// Without `--enable-http2` the listener speaks HTTP/1.1 only, as
    /// Python's uvicorn server does: an h2c client gets no response.
    #[test]
    fn http2_is_refused_without_the_flag() {
        let (addr, _) = free_loopback_addrs();
        let rt = start(test_config(addr, None), None).expect("start runtime");
        let client_rt = tokio::runtime::Runtime::new().unwrap();
        // The server may close the connection at any step past the preface.
        let response = client_rt.block_on(async move {
            let tcp = tokio::net::TcpStream::connect(addr).await.expect("connect");
            let (client, connection) = h2::client::handshake(tcp).await?;
            tokio::spawn(async move {
                let _ = connection.await;
            });
            let mut client = client.ready().await?;
            let request = http::Request::get("http://t/model_info").body(()).unwrap();
            let (response, _stream) = client.send_request(request, true)?;
            response.await
        });
        assert!(response.is_err(), "{response:?}");
        rt.request_shutdown();
    }
}
