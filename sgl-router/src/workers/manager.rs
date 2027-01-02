// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

use crate::config::Config;
use crate::discovery::{DiscoveryEvent, ModelId, WorkerId, WorkerMode, WorkerSpec};
use crate::health::circuit_breaker::CircuitBreakerConfig;
use crate::state::kv_events::KvEventIndex;
use crate::state::load_monitor::router_inflight_load::RouterInflightLoadRegistry;
use crate::workers::control::{
    worker_urls_equal, WorkerControlAction, WorkerControlCommand, WorkerControlService,
};
use crate::workers::introspect::{
    worker_client, DisaggregationRole, WorkerIntrospector, SERVER_INFO_TIMEOUT,
};
use crate::workers::registry::AddWorkerError;
use crate::workers::{EngineProfile, WireProtocol, Worker, WorkerRegistry};
use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::mpsc;
use tokio::task::JoinHandle;

/// Production reconcile cadence. Workers that register without resolving
/// their model IDs (an introspection that failed at `Added` time — e.g. the
/// EndpointSlice flipped `ready=true` before the engine's HTTP server could
/// answer) are re-introspected on this interval until they join their model
/// pool. The worst-case "registered but invisible" window is about one
/// interval plus the introspection round-trip; steady state costs one cheap
/// registry scan per interval. See `reconcile_unresolved_workers` for the
/// (benign) case of a worker that answers but never advertises a model name.
/// Prefills whose bootstrap port is unknown are revisited on this interval too.
const RECONCILE_INTERVAL: Duration = Duration::from_secs(30);

/// Faster cadence for prefills held unroutable by the bootstrap-port grace, so
/// they get several retries before it expires.
const BOOTSTRAP_PORT_RETRY_INTERVAL: Duration = Duration::from_secs(3);

struct PendingRegistration {
    url: String,
    handle: JoinHandle<()>,
}

/// Resolve the circuit-breaker config for all model IDs carried by a spec.
///
/// The router serves a single configured model; apply its circuit-breaker
/// config when this worker advertises that model id, and the default config
/// otherwise. Under `--disable-circuit-breaker` there is none, so the worker's
/// breaker never opens.
fn cb_config_for_spec(spec: &WorkerSpec, cfg: &Config) -> Option<CircuitBreakerConfig> {
    let model = &cfg.model;
    let cbc = model.circuit_breaker.as_ref()?;
    if spec.model_ids.iter().any(|id| id.0 == model.id) {
        return Some(CircuitBreakerConfig {
            threshold: cbc.threshold,
            cool_down: Duration::from_secs(cbc.cool_down_secs),
        });
    }
    Some(CircuitBreakerConfig::default())
}

/// Whether `worker_url` is one the router will dial in cleartext.
///
/// The scheme test cannot be `Url::parse(worker_url)?.scheme() == "http"`: a
/// schemeless `worker-0.engines.svc:8000` parses with `worker-0.engines.svc`
/// as the *scheme*, so that test answers "not cleartext" for a shape that is
/// nothing of the sort. Normalize the way `parse_bootstrap_host` does — retry
/// under an explicit `http://` — and read the scheme off that.
///
/// A schemeless URL therefore reads as cleartext here. That answer never
/// reaches the wire: `proxy::parse_worker_url` is a bare `Url::parse`, which
/// *accepts* `worker-0.engines.svc:8000` (scheme `worker-0.engines.svc`,
/// opaque path `8000`), and the request then dies at `worker_url.join(path)`
/// with `RelativeUrlWithCannotBeABaseBase` before any client is used. So
/// `Some(true)` costs nothing today and stays correct if that path ever grows
/// the same normalization; answering `None` would only mislabel the reason in
/// the log.
fn dials_cleartext(worker_url: &str) -> Option<bool> {
    if worker_url.contains("://") {
        return url::Url::parse(worker_url)
            .ok()
            .map(|u| u.scheme() == "http");
    }
    url::Url::parse(&format!("http://{worker_url}"))
        .ok()
        .map(|_| true)
}

/// Resolve the wire protocol for a worker from its `/server_info`
/// (`enable_http2`) and whether the router dials it in cleartext
/// (`dials_cleartext`, `None` when the URL did not parse).
///
/// Both inputs are fixed for the worker's lifetime, so this runs once per
/// worker, before it is registered.
///
/// Upgrades to [`WireProtocol::H2c`] only when the engine self-reports
/// `--enable-http2` **and** the worker URL is cleartext. h2c is HTTP/2 with
/// prior knowledge — no negotiation — so sending it anywhere that is not
/// known to serve it fails every request; the cleartext gate is what bounds
/// that risk.
///
/// [`WireProtocol::Http1`] is the fallback for everything else, and it does
/// not mean "HTTP/1.1 on the wire". It selects the negotiating client, which
/// advertises ALPN `h2, http/1.1`, so an `https://` worker running
/// `--enable-http2` reaches HTTP/2 over TLS on its own — the correct outcome,
/// arrived at by negotiation rather than by assumption. Only cleartext workers
/// need prior-knowledge h2c. See [`WireProtocol`].
fn resolve_protocol(enable_http2: Option<bool>, cleartext: Option<bool>) -> WireProtocol {
    match (enable_http2, cleartext) {
        (Some(true), Some(true)) => WireProtocol::H2c,
        _ => WireProtocol::Http1,
    }
}

pub async fn run(rx: mpsc::Receiver<DiscoveryEvent>, registry: Arc<WorkerRegistry>) {
    run_with_config(rx, registry, None, None, None).await;
}

/// Run the worker manager, optionally honoring per-model circuit-breaker
/// configuration from `cfg`, an optional KV-event index that is notified
/// on every worker add / remove, and an optional active-load registry
/// that is asked to forget per-worker counters on `Removed`.
///
/// The forwarding wire protocol (HTTP/1.1 vs cleartext h2c) is resolved per
/// worker from its `/server_info` and carried into the registered
/// [`crate::workers::Worker`] at construction (see `register_one`), so the
/// manager does not need a handle to the proxy.
///
/// When `kv_index` is `None`, KV-event and load-subscriber state is disabled; when
/// `router_inflight_load` is `None` the active-load bookkeeping is not pruned
/// on worker removal (leaks one `WorkerCounters` slot per departed
/// worker — fine for tests, but production passes `Some(...)`); when
/// `cfg` is `None` no worker's circuit breaker ever opens.
///
/// Introspects workers with a 2-second timeout, sending `--worker-api-key`
/// when set.  Tests that want a tighter timeout call
/// [`run_with_introspector`] directly.
pub async fn run_with_config(
    rx: mpsc::Receiver<DiscoveryEvent>,
    registry: Arc<WorkerRegistry>,
    cfg: Option<Arc<Config>>,
    kv_index: Option<Arc<KvEventIndex>>,
    router_inflight_load: Option<Arc<RouterInflightLoadRegistry>>,
) {
    let auth = cfg.as_ref().and_then(|c| c.server.worker_auth.clone());
    let introspector = WorkerIntrospector::with_client(worker_client(SERVER_INFO_TIMEOUT, auth));
    run_with_introspector(
        rx,
        registry,
        cfg,
        kv_index,
        router_inflight_load,
        Arc::new(introspector),
    )
    .await
}

pub async fn run_with_config_and_control(
    rx: mpsc::Receiver<DiscoveryEvent>,
    control_rx: mpsc::Receiver<WorkerControlCommand>,
    control: Arc<WorkerControlService>,
    cfg: Option<Arc<Config>>,
    kv_index: Option<Arc<KvEventIndex>>,
    router_inflight_load: Option<Arc<RouterInflightLoadRegistry>>,
    metrics: Option<Arc<crate::server::metrics::MetricsRegistry>>,
) {
    let registry = control.registry();
    let auth = cfg.as_ref().and_then(|c| c.server.worker_auth.clone());
    let introspector = WorkerIntrospector::with_client(worker_client(SERVER_INFO_TIMEOUT, auth));
    run_manager(
        rx,
        Some(control_rx),
        Some(control),
        metrics,
        registry,
        cfg,
        kv_index,
        router_inflight_load,
        Arc::new(introspector),
        RECONCILE_INTERVAL,
    )
    .await
}

/// Internal entry point used by tests so they can supply a custom
/// [`WorkerIntrospector`] (e.g. shorter timeout, fake transport).
/// The production binary uses [`run_with_config_and_control`]. This entry point
/// reconciles unresolved workers on [`RECONCILE_INTERVAL`]; tests that need a
/// tighter cadence call [`run_with_introspector_and_reconcile`] directly.
pub async fn run_with_introspector(
    rx: mpsc::Receiver<DiscoveryEvent>,
    registry: Arc<WorkerRegistry>,
    cfg: Option<Arc<Config>>,
    kv_index: Option<Arc<KvEventIndex>>,
    router_inflight_load: Option<Arc<RouterInflightLoadRegistry>>,
    introspector: Arc<WorkerIntrospector>,
) {
    run_with_introspector_and_reconcile(
        rx,
        registry,
        cfg,
        kv_index,
        router_inflight_load,
        introspector,
        RECONCILE_INTERVAL,
    )
    .await
}

/// As [`run_with_introspector`], but with a caller-chosen reconcile
/// cadence (tests use a short interval to converge quickly).
///
/// # Concurrency model
///
/// - **Added(spec):** spawned onto a `tokio::task` so multiple workers
///   can fetch `/server_info` and register concurrently.  Without this,
///   a burst of N workers would serialize N × `SERVER_INFO_TIMEOUT`
///   worth of registration latency on the event loop.
/// - **Removed / ModeChanged:** processed sequentially on the event
///   loop, but first **await** any in-flight `Added` task for the same
///   id so the mutation observes the post-Added registry state.
///   Without this await, a `Removed` queued while `Added` is still
///   fetching would no-op (registry empty), then the deferred Added
///   write would leak the worker indefinitely.
/// - **Control commands:** share the event loop and the same per-id `pending`
///   tasks, so replace and remove observe the preceding registration result.
/// - **Reconcile tick:** every `reconcile_interval`, re-introspects any
///   registered worker whose `model_ids` are still empty or that is a
///   prefill without a bootstrap port (see [`reconcile_unresolved_workers`]).
///   Runs on the same loop and shares `pending` with the discovery events so
///   re-registrations stay serialized per id against concurrent `Added` /
///   `Removed`.
pub async fn run_with_introspector_and_reconcile(
    rx: mpsc::Receiver<DiscoveryEvent>,
    registry: Arc<WorkerRegistry>,
    cfg: Option<Arc<Config>>,
    kv_index: Option<Arc<KvEventIndex>>,
    router_inflight_load: Option<Arc<RouterInflightLoadRegistry>>,
    introspector: Arc<WorkerIntrospector>,
    reconcile_interval: Duration,
) {
    run_manager(
        rx,
        None,
        None,
        None,
        registry,
        cfg,
        kv_index,
        router_inflight_load,
        introspector,
        reconcile_interval,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
async fn run_manager(
    rx: mpsc::Receiver<DiscoveryEvent>,
    control_rx: Option<mpsc::Receiver<WorkerControlCommand>>,
    control: Option<Arc<WorkerControlService>>,
    metrics: Option<Arc<crate::server::metrics::MetricsRegistry>>,
    registry: Arc<WorkerRegistry>,
    cfg: Option<Arc<Config>>,
    kv_index: Option<Arc<KvEventIndex>>,
    router_inflight_load: Option<Arc<RouterInflightLoadRegistry>>,
    introspector: Arc<WorkerIntrospector>,
    reconcile_interval: Duration,
) {
    let mut discovery_rx = Some(rx);
    let mut control_rx = control_rx;
    // In-flight registrations, keyed by worker id. Subsequent
    // `Removed` / `ModeChanged` events (and reconcile passes) for the
    // same id `await` the handle so they observe the registry write the
    // spawned task is about to perform. The spawned task does NOT remove
    // its own slot; slots are reaped by the `retain(!is_finished())`
    // sweeps below, or drained by a `Removed` / `Added` / reconcile for
    // the same id.
    let mut pending: HashMap<WorkerId, PendingRegistration> = HashMap::new();
    let mut suppressed_discovery: HashMap<WorkerId, WorkerSpec> = HashMap::new();
    let (restore_tx, mut restore_rx) = mpsc::channel(128);

    // Periodic reconcile. `interval_at` delays the first tick by one
    // interval (no point scanning an empty registry at t=0); `Skip` means
    // a reconcile pass that runs long never builds a backlog of catch-up
    // ticks.
    let ticker = |period| {
        let mut ticker = tokio::time::interval_at(tokio::time::Instant::now() + period, period);
        ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        ticker
    };
    let mut reconcile = ticker(reconcile_interval);
    let mut port_retry = ticker(reconcile_interval.min(BOOTSTRAP_PORT_RETRY_INTERVAL));

    while discovery_rx.is_some() || control_rx.is_some() {
        tokio::select! {
            maybe_event = receive_optional(&mut discovery_rx) => {
                let Some(event) = maybe_event else {
                    discovery_rx = None;
                    continue;
                };
                // Opportunistically reap handles whose tasks have already
                // completed so the map doesn't grow without bound under
                // steady-state churn. O(map.len()) per event, but the map
                // only holds in-flight registrations (typically << total
                // workers).
                pending.retain(|_, registration| !registration.handle.is_finished());
                handle_discovery_event(
                    event,
                    &control,
                    &registry,
                    &cfg,
                    &kv_index,
                    &router_inflight_load,
                    &introspector,
                    &mut pending,
                    &mut suppressed_discovery,
                )
                .await;
            }
            maybe_command = receive_optional(&mut control_rx) => {
                let Some(command) = maybe_command else {
                    control_rx = None;
                    continue;
                };
                pending.retain(|_, registration| !registration.handle.is_finished());
                handle_control_command(
                    command,
                    control.as_ref().expect("control receiver requires service"),
                    &metrics,
                    &registry,
                    &cfg,
                    &kv_index,
                    &router_inflight_load,
                    &introspector,
                    &mut pending,
                    &mut suppressed_discovery,
                    &restore_tx,
                )
                .await;
            }
            Some(url) = restore_rx.recv() => {
                restore_suppressed_url(
                    &url,
                    control.as_deref(),
                    &mut suppressed_discovery,
                    &registry,
                    &cfg,
                    &kv_index,
                    &introspector,
                    &mut pending,
                ).await;
            }
            _ = reconcile.tick() => {
                pending.retain(|_, registration| !registration.handle.is_finished());
                reconcile_unresolved_workers(
                    &registry,
                    &cfg,
                    &kv_index,
                    &router_inflight_load,
                    &introspector,
                    &mut pending,
                    |w| {
                        w.model_ids.is_empty()
                            || w.lacks_bootstrap_port()
                            || w.server_info_missing()
                    },
                );
            }
            _ = port_retry.tick() => {
                pending.retain(|_, registration| !registration.handle.is_finished());
                reconcile_unresolved_workers(
                    &registry,
                    &cfg,
                    &kv_index,
                    &router_inflight_load,
                    &introspector,
                    &mut pending,
                    Worker::awaiting_bootstrap_port,
                );
            }
        }
    }

    // Drain any still-running registration tasks so callers `await`ing
    // the manager handle (tests, shutdown paths) see all registry
    // mutations land before the future resolves.
    for (_, registration) in pending.drain() {
        let _ = registration.handle.await;
    }
}

async fn receive_optional<T>(rx: &mut Option<mpsc::Receiver<T>>) -> Option<T> {
    match rx {
        Some(rx) => rx.recv().await,
        None => std::future::pending().await,
    }
}

#[allow(clippy::too_many_arguments)]
async fn handle_control_command(
    command: WorkerControlCommand,
    control: &Arc<WorkerControlService>,
    metrics: &Option<Arc<crate::server::metrics::MetricsRegistry>>,
    registry: &Arc<WorkerRegistry>,
    cfg: &Option<Arc<Config>>,
    kv_index: &Option<Arc<KvEventIndex>>,
    router_inflight_load: &Option<Arc<RouterInflightLoadRegistry>>,
    introspector: &Arc<WorkerIntrospector>,
    pending: &mut HashMap<WorkerId, PendingRegistration>,
    suppressed_discovery: &mut HashMap<WorkerId, WorkerSpec>,
    restore_tx: &mpsc::Sender<String>,
) {
    let worker_id = command.worker_id();
    let kind = command.action.kind();
    let submitted_at = command.submitted_at;
    if let Some(previous) = pending.remove(&worker_id) {
        let _ = previous.handle.await;
    }
    control.mark_processing(&command.operation_id);

    match command.action {
        WorkerControlAction::Create(spec) | WorkerControlAction::Replace { spec } => {
            let conflicting: Vec<_> = pending
                .iter()
                .filter(|(_, registration)| worker_urls_equal(&registration.url, &spec.url))
                .map(|(id, _)| id.clone())
                .collect();
            for id in conflicting {
                if let Some(registration) = pending.remove(&id) {
                    let _ = registration.handle.await;
                }
            }
            if registry
                .all()
                .iter()
                .any(|worker| worker.id != spec.id && worker_urls_equal(&worker.url, &spec.url))
            {
                control.mark_failed(
                    &command.operation_id,
                    format!("worker URL {} is already registered", spec.url),
                );
                record_control_metric(metrics, kind, false, submitted_at);
                return;
            }
            let registry = Arc::clone(registry);
            let cfg = cfg.clone();
            let kv_index = kv_index.clone();
            let introspector = Arc::clone(introspector);
            let control = Arc::clone(control);
            let metrics = metrics.clone();
            let operation_id = command.operation_id;
            let pending_url = spec.url.clone();
            let failed_url = pending_url.clone();
            let failed_registry = Arc::clone(&registry);
            let restore_tx = restore_tx.clone();
            let task = tokio::spawn(async move {
                match register_one(spec, registry, cfg, kv_index, introspector).await {
                    Ok(()) => {
                        control.mark_succeeded(&operation_id);
                        record_control_metric(&metrics, kind, true, submitted_at);
                    }
                    Err(error) => {
                        control.mark_failed(&operation_id, error.to_string());
                        record_control_metric(&metrics, kind, false, submitted_at);
                        if !failed_registry
                            .all()
                            .iter()
                            .any(|worker| worker_urls_equal(&worker.url, &failed_url))
                        {
                            let _ = restore_tx.send(failed_url).await;
                        }
                    }
                }
            });
            pending.insert(
                worker_id,
                PendingRegistration {
                    url: pending_url,
                    handle: task,
                },
            );
        }
        WorkerControlAction::Remove { .. } => {
            let removed_url = control.get(&worker_id).map(|worker| worker.url);
            remove_worker(
                &worker_id,
                registry,
                kv_index,
                router_inflight_load,
                "control",
            )
            .await;
            control.mark_succeeded(&command.operation_id);
            record_control_metric(metrics, kind, true, submitted_at);
            if let Some(url) = removed_url {
                restore_suppressed_url(
                    &url,
                    Some(control),
                    suppressed_discovery,
                    registry,
                    cfg,
                    kv_index,
                    introspector,
                    pending,
                )
                .await;
            }
        }
    }
}

/// Re-register discovery specs suppressed for `url` once no API worker owns
/// it. The restore queued by a failed create can be dequeued after the
/// operator's retry for the same URL was accepted or spawned; registering the
/// discovery spec then puts one URL under two ids. Await in-flight
/// registrations for the URL, and keep the spec suppressed while an API record
/// owns it: a failed retry queues another restore, a live one restores on delete.
#[allow(clippy::too_many_arguments)]
async fn restore_suppressed_url(
    url: &str,
    control: Option<&WorkerControlService>,
    suppressed: &mut HashMap<WorkerId, WorkerSpec>,
    registry: &Arc<WorkerRegistry>,
    cfg: &Option<Arc<Config>>,
    kv_index: &Option<Arc<KvEventIndex>>,
    introspector: &Arc<WorkerIntrospector>,
    pending: &mut HashMap<WorkerId, PendingRegistration>,
) {
    let in_flight: Vec<_> = pending
        .iter()
        .filter(|(_, registration)| worker_urls_equal(&registration.url, url))
        .map(|(id, _)| id.clone())
        .collect();
    for id in in_flight {
        if let Some(registration) = pending.remove(&id) {
            let _ = registration.handle.await;
        }
    }
    if control.is_some_and(|control| control.has_managed_url(url)) {
        tracing::debug!(
            worker_url = %url,
            "discovery restore deferred: an API worker still owns this URL",
        );
        return;
    }
    let ids: Vec<_> = suppressed
        .iter()
        .filter(|(_, spec)| worker_urls_equal(&spec.url, url))
        .map(|(id, _)| id.clone())
        .collect();
    for id in ids {
        let Some(spec) = suppressed.remove(&id) else {
            continue;
        };
        let pending_url = spec.url.clone();
        let registry = Arc::clone(registry);
        let cfg = cfg.clone();
        let kv_index = kv_index.clone();
        let introspector = Arc::clone(introspector);
        let handle = tokio::spawn(async move {
            let _ = register_one(spec, registry, cfg, kv_index, introspector).await;
        });
        pending.insert(
            id,
            PendingRegistration {
                url: pending_url,
                handle,
            },
        );
    }
}

fn record_control_metric(
    metrics: &Option<Arc<crate::server::metrics::MetricsRegistry>>,
    kind: crate::workers::control::WorkerControlKind,
    succeeded: bool,
    submitted_at: std::time::Instant,
) {
    if let Some(metrics) = metrics {
        metrics.record_worker_control(kind, succeeded, submitted_at.elapsed());
    }
}

/// Apply a single discovery event to the registry (and the optional
/// KV-event index / active-load registry). Extracted from the manager
/// loop so the loop can also service reconcile ticks via
/// `tokio::select!`. See the concurrency-model doc on
/// [`run_with_introspector_and_reconcile`] for the per-id ordering
/// contract `pending` enforces.
#[allow(clippy::too_many_arguments)]
async fn handle_discovery_event(
    event: DiscoveryEvent,
    control: &Option<Arc<WorkerControlService>>,
    registry: &Arc<WorkerRegistry>,
    cfg: &Option<Arc<Config>>,
    kv_index: &Option<Arc<KvEventIndex>>,
    router_inflight_load: &Option<Arc<RouterInflightLoadRegistry>>,
    introspector: &Arc<WorkerIntrospector>,
    pending: &mut HashMap<WorkerId, PendingRegistration>,
    suppressed_discovery: &mut HashMap<WorkerId, WorkerSpec>,
) {
    match event {
        DiscoveryEvent::Added(spec) => {
            tracing::info!("discovery: +worker {} ({:?})", spec.id, spec.mode);
            let id = spec.id.clone();
            // If a previous Added for the same id is still in-flight,
            // drain it first so the upsert observes a consistent
            // pre-state (and so the new spawn doesn't race with the
            // old).
            if let Some(prev) = pending.remove(&id) {
                let _ = prev.handle.await;
            }
            if control
                .as_ref()
                .is_some_and(|control| control.has_managed_url(&spec.url))
            {
                tracing::warn!(
                    worker_id = %spec.id,
                    worker_url = %spec.url,
                    "discovery ignored an API-managed worker URL",
                );
                suppressed_discovery.insert(id, spec);
                return;
            }
            let registry_t = registry.clone();
            let cfg_t = cfg.clone();
            let kv_index_t = kv_index.clone();
            let introspector_t = introspector.clone();
            let pending_url = spec.url.clone();
            let handle = tokio::spawn(async move {
                let _ = register_one(spec, registry_t, cfg_t, kv_index_t, introspector_t).await;
            });
            pending.insert(
                id,
                PendingRegistration {
                    url: pending_url,
                    handle,
                },
            );
        }
        DiscoveryEvent::Removed { id } => {
            tracing::info!("discovery: -worker {id}");
            suppressed_discovery.remove(&id);
            if let Some(prev) = pending.remove(&id) {
                // Wait for the matching Added (or in-flight reconcile) to
                // finish its registry write so the Removed observes (and
                // clears) it — this is what prevents a mid-reconcile
                // worker from being resurrected after it genuinely left.
                let _ = prev.handle.await;
            }
            remove_worker(&id, registry, kv_index, router_inflight_load, "discovery").await;
        }
        DiscoveryEvent::ServicesChanged { id, services } => {
            if let Some(spec) = suppressed_discovery.get_mut(&id) {
                spec.services = services;
                return;
            }
            if let Some(prev) = pending.remove(&id) {
                let _ = prev.handle.await;
            }
            if let Some(worker) = registry.get(&id) {
                worker.set_services(services);
            }
        }
        DiscoveryEvent::ModeChanged { id, mode } => {
            if let Some(spec) = suppressed_discovery.get_mut(&id) {
                spec.mode = mode;
                return;
            }
            if let Some(prev) = pending.remove(&id) {
                // Same rationale as Removed: wait for the registry
                // write so the mode flip lands on the new entry.
                let _ = prev.handle.await;
            }
            // Mutate mode in place — preserves active_requests counter
            // (in-flight LoadGuards stay valid) and CircuitBreaker state
            // (open/half-open survives PD role flips).
            //
            // workers_for_mode filters at query time via w.mode(), so no
            // secondary index needs updating.
            match registry.get(&id) {
                Some(w) => {
                    let prev_mode = w.mode();
                    tracing::info!("discovery: ~worker {id} mode→{mode:?}");
                    w.set_mode(mode);
                    // A flip across the Decode boundary changes what the
                    // KV-event index may consume from this worker; rebuild
                    // its subscriptions off the event loop, tracked in
                    // `pending` so later events for this id order after it.
                    if (prev_mode == WorkerMode::Decode) != (mode == WorkerMode::Decode) {
                        if let Some(idx) = kv_index {
                            let idx = Arc::clone(idx);
                            let url = w.url.clone();
                            let subscribe_kv = mode != WorkerMode::Decode;
                            let handle = tokio::spawn(async move {
                                idx.set_subscribe_kv(&url, subscribe_kv).await;
                            });
                            pending.insert(
                                id,
                                PendingRegistration {
                                    url: w.url.clone(),
                                    handle,
                                },
                            );
                        }
                    }
                }
                None => {
                    tracing::warn!(
                        id = %id,
                        mode = ?mode,
                        "discovery: ModeChanged for unknown worker — out-of-order event from backend",
                    );
                }
            }
        }
    }
}

/// Re-introspect the workers matching `unresolved`: those that registered
/// without resolving their model IDs, or prefills without a bootstrap port.
///
/// A worker lands in the registry with empty `model_ids` when its
/// introspection failed at `Added` time (e.g. the EndpointSlice flips
/// `ready=true` before the engine's HTTP server can answer, and the
/// introspector's bounded retry budget is exhausted). Such a worker is
/// present in `by_id` but absent from every `by_model` pool, so it gets zero
/// traffic — and it never recovers on its own: discovery re-lists carry the
/// same empty `model_ids` the backend always emits, so they produce no new
/// `Added` event.
///
/// This pass re-runs `register_one` (an idempotent registry upsert +
/// idempotent kv-events subscribe) for each such worker until the
/// introspection succeeds and the worker joins its model pool. A portless
/// prefill is likewise revisited, keeping its model, until the port is
/// reported (see [`crate::workers::worker::BOOTSTRAP_PORT_GRACE`]). A worker
/// already being (re-)registered is skipped via `pending`, so a slow
/// `/server_info` never stacks duplicate tasks for one id; and because
/// `pending` is shared with the event loop, a `Removed` that arrives
/// mid-reconcile awaits the in-flight handle before clearing the
/// registry, so a worker that genuinely left is not resurrected.
///
/// A worker that answers but never advertises a `served_model_name` (or,
/// for a prefill, its bootstrap port) also stays in this set and is
/// re-introspected every interval — a benign, bounded poll, not a leak.
/// It is never escalated, so the per-attempt logging stays at `debug!`;
/// the introspector emits the `warn!` that surfaces a persistently failing
/// worker.
fn reconcile_unresolved_workers(
    registry: &Arc<WorkerRegistry>,
    cfg: &Option<Arc<Config>>,
    kv_index: &Option<Arc<KvEventIndex>>,
    router_inflight_load: &Option<Arc<RouterInflightLoadRegistry>>,
    introspector: &Arc<WorkerIntrospector>,
    pending: &mut HashMap<WorkerId, PendingRegistration>,
    unresolved: impl Fn(&Worker) -> bool,
) {
    for worker in registry.all() {
        if !unresolved(&worker) {
            continue;
        }
        let id = worker.id.clone();
        if pending.contains_key(&id) {
            // A registration for this id is already in flight; let it
            // finish rather than racing a second introspection.
            continue;
        }
        let registry_t = registry.clone();
        let introspector_t = introspector.clone();
        let worker_url = worker.url.clone();
        // Keep any resolved model so retrying a missing prefill port cannot drop
        // the worker from its pool when `/server_info` fails.
        let spec = WorkerSpec {
            id: id.clone(),
            url: worker_url.clone(),
            mode: worker.mode(),
            model_ids: worker.model_ids.clone(),
            bootstrap_port: worker.bootstrap_port(),
            version_group: worker.version_group().map(str::to_owned),
            services: worker.services(),
        };
        // `debug!` not `info!`: this fires every interval for each
        // still-unresolved worker, so info-level would spam for one that is
        // permanently model-less or portless. The introspector logs the
        // underlying failure at `warn!` on each attempt, which is the
        // operator-facing signal.
        tracing::debug!(
            worker_id = %id,
            worker_url = %worker_url,
            "reconcile: re-introspecting worker with unresolved model or prefill bootstrap port",
        );
        let cfg_t = cfg.clone();
        let kv_index_t = kv_index.clone();
        let router_inflight_load_t = router_inflight_load.clone();
        // The upsert keeps the live load and breaker state of a routable worker.
        let handle = tokio::spawn(async move {
            if let Err(RegisterWorkerError::Registry(
                AddWorkerError::IncompatiblePdTransferBackend(conflict),
            )) = register_one(
                spec,
                registry_t.clone(),
                cfg_t,
                kv_index_t.clone(),
                introspector_t,
            )
            .await
            {
                // A worker that joined a model pool while `/server_info` was
                // missing (e.g. via `/model_info` + discovery role) must not
                // stay routable once reconcile confirms its PD transfer backend
                // conflicts with that pool. Model-less placeholders are not in
                // any pool and stay untouched.
                if registry_t
                    .get(&conflict.worker)
                    .is_some_and(|w| w.model_ids.contains(&conflict.model))
                {
                    tracing::error!(
                        worker_id = %conflict.worker,
                        model = %conflict.model,
                        error = %conflict,
                        "reconcile: evicting worker from pool after confirming incompatible PD transfer backend",
                    );
                    remove_worker(
                        &conflict.worker,
                        &registry_t,
                        &kv_index_t,
                        &router_inflight_load_t,
                        "reconcile",
                    )
                    .await;
                }
            }
        });
        pending.insert(
            id,
            PendingRegistration {
                url: worker_url,
                handle,
            },
        );
    }
}

/// Explain a resolved protocol at the level an operator needs: the h2c upgrade
/// is a behaviour change worth an `info!`, an engine that asked for HTTP/2 and
/// did not get it should say why, and a worker whose flag was never read should
/// not look the same as one that reported `false`.
///
/// Takes the same `cleartext` that `resolve_protocol` was given, so the log and
/// the decision cannot disagree about what the router would dial.
fn log_protocol_resolution(worker_url: &str, enable_http2: Option<bool>, cleartext: Option<bool>) {
    match (enable_http2, cleartext) {
        (Some(true), Some(true)) => tracing::info!(
            worker_url = %worker_url,
            "/server_info reports --enable-http2 on a cleartext worker; forwarding over h2c",
        ),
        // A TLS worker. h2c is unsendable there, but the negotiating client
        // advertises ALPN h2, so a TLS engine still reaches HTTP/2 on its own.
        (Some(true), Some(false)) => tracing::info!(
            worker_url = %worker_url,
            "/server_info reports --enable-http2 on a TLS worker; using the \
             negotiating client, which reaches HTTP/2 over TLS via ALPN",
        ),
        // `dials_cleartext` could not parse the URL. Reaching this at all means
        // `/server_info` answered over a URL the scheme check then rejected, so
        // the worker is misconfigured rather than merely un-upgradable — every
        // forward to it will fail in `proxy::parse_worker_url` or at
        // `worker_url.join(path)`. Warn rather than inform.
        (Some(true), None) => tracing::warn!(
            worker_url = %worker_url,
            "/server_info reports --enable-http2 but the worker URL did not \
             parse; cannot classify the endpoint, and forwards to it are \
             expected to fail",
        ),
        // Never read: `/server_info` did not answer, or the engine predates the
        // flag. Distinct from an explicit `false`, and worth saying out loud —
        // `reconcile_unresolved_workers` never revisits a fully resolved
        // worker, so this reading may be the only one it gets.
        (None, _) => tracing::info!(
            worker_url = %worker_url,
            "no --enable-http2 reading from /server_info; using the negotiating \
             client (HTTP/1.1 in cleartext)",
        ),
        // The engine explicitly disabled it. Nothing to explain.
        (Some(false), _) => {}
    }
}

/// Onboard a single worker: introspect once, then dispatch the result
/// to the registry and (if enabled) the KV-event index. Failure of any
/// step is logged inside the call chain; we still register the worker
/// with empty `model_ids` so the rest of the proxy plane treats it as
/// reachable.
#[derive(Debug, thiserror::Error)]
enum RegisterWorkerError {
    #[error("prefill worker is incompatible with --decode-dispatch-limit")]
    DecodeDispatchIncompatible,
    #[error(transparent)]
    Registry(#[from] AddWorkerError),
}

async fn register_one(
    mut spec: WorkerSpec,
    registry: Arc<WorkerRegistry>,
    cfg: Option<Arc<Config>>,
    kv_index: Option<Arc<KvEventIndex>>,
    introspector: Arc<WorkerIntrospector>,
) -> Result<(), RegisterWorkerError> {
    let worker_url = spec.url.clone();
    let info = introspector.fetch(&worker_url).await;
    if let Some(name) = info.served_model_name {
        spec.model_ids = vec![ModelId(name)];
    }
    // Trust `/server_info` over the discovery backend when the worker
    // self-disclosed its PD role: the server's own ServerArgs is the
    // authoritative source for `disaggregation_mode` and
    // `disaggregation_bootstrap_port`. The backend's mode (from K8s
    // labels, static-urls seed, etc.) was a best-guess seed; if the
    // server says it's actually a prefill peer on port 8998, that wins.
    // `None` here means the worker didn't tell us — keep the backend's
    // classification (older SGLang without the field, partial response,
    // unknown mode value, etc.).
    if let Some(role) = info.disaggregation_role {
        let (new_mode, new_port) = match role {
            DisaggregationRole::Plain => (WorkerMode::Plain, None),
            DisaggregationRole::Prefill { bootstrap_port } => {
                (WorkerMode::Prefill, Some(bootstrap_port))
            }
            DisaggregationRole::Decode => (WorkerMode::Decode, None),
        };
        if (new_mode, new_port) != (spec.mode, spec.bootstrap_port) {
            tracing::info!(
                worker_url = %worker_url,
                backend_mode = ?spec.mode,
                resolved_mode = ?new_mode,
                backend_bootstrap_port = ?spec.bootstrap_port,
                resolved_bootstrap_port = ?new_port,
                "/server_info overrode discovery-backend classification",
            );
            spec.mode = new_mode;
            spec.bootstrap_port = new_port;
        }
    }
    // `--decode-dispatch-limit` sends a request to decode only once earlier
    // KV has arrived, and a default prefill engine computes only once decode
    // has bootstrapped, so the two would wait on each other: at most N
    // requests per rank ever run and the rest die at the bootstrap timeout.
    // Refuse such a prefill rather than register a worker that cannot serve.
    if spec.mode == WorkerMode::Prefill
        && cfg
            .as_ref()
            .is_some_and(|c| c.proxy.decode_dispatch_limit.is_some())
    {
        match info.prefill_before_bootstrap {
            Some(true) => {}
            Some(false) => {
                tracing::error!(
                    worker_url = %worker_url,
                    "worker manager: refused to register prefill worker: --decode-dispatch-limit \
                     needs prefill engines with --optimistic-prefill-attempts above 0 or \
                     --disaggregation-decode-allocation-policy set to prefill_complete, \
                     prefill_start or just_in_time",
                );
                return Err(RegisterWorkerError::DecodeDispatchIncompatible);
            }
            None => tracing::warn!(
                worker_url = %worker_url,
                "worker manager: /server_info does not report optimistic_prefill_attempts; \
                 --decode-dispatch-limit needs prefill engines that compute before decode connects",
            ),
        }
    }
    let cleartext = dials_cleartext(&worker_url);
    let protocol = resolve_protocol(info.enable_http2, cleartext);
    // Captured before the insert: `reconcile_unresolved_workers` re-runs this
    // function every interval for a worker missing a model name or prefill port,
    // so logging unconditionally would repeat the same line for the life of the
    // process. Logging only a new or changed resolution keeps the reconcile
    // path quiet, matching why its own progress message stays at `debug!`.
    let previous = registry.get(&spec.id);
    let previous_protocol = previous.as_ref().map(|w| w.protocol());
    let previous_inline_system = previous.as_ref().map(|w| w.supports_inline_system());
    // When `/server_info` transiently fails while re-introspecting the same
    // worker URL (e.g. a bootstrap-port retry), preserve any previously known
    // transfer backend so a temporary outage cannot erase it to `None` and let
    // an incompatible peer slip into the pool.
    let disaggregation_transfer_backend = if info.server_info_missing {
        previous
            .as_ref()
            .filter(|w| worker_urls_equal(&w.url, &worker_url))
            .and_then(|w| w.disaggregation_transfer_backend().map(str::to_owned))
    } else {
        info.disaggregation_transfer_backend
    };
    let cb = cfg.as_ref().and_then(|c| cb_config_for_spec(&spec, c));
    // The profile rides beside the spec rather than on it: `WorkerSpec` is the
    // serde wire type for `DiscoveryEvent`, and no discovery backend can know it.
    let profile = EngineProfile {
        protocol,
        dp_ranks: info.dp_ranks,
        openai: info.openai.map(Arc::new),
        grpc_port: info.grpc_port,
        supports_inline_system: info.supports_inline_system,
        prefill_answers_alone: info.prefill_answers_alone,
        disaggregation_transfer_backend,
        media_url_policy: info.media_url_policy,
        modality_support: info.modality_support,
        server_info_missing: info.server_info_missing,
    };
    let subscribe_kv = spec.mode != WorkerMode::Decode;
    if let Err(e) = registry.add_with_cb(spec, cb, profile) {
        // Pool-compatibility violations (mixed PD + plain, or mismatched PD
        // transfer backends) are rejected at registration time. Log loudly so
        // the operator notices the conflicting worker, and skip the kv_index
        // hook so a rejected worker never drives cache-aware tree state.
        let reason = match &e {
            AddWorkerError::MixedPdAndPlain { .. } => "mixed PD/plain configuration",
            AddWorkerError::IncompatiblePdTransferBackend(_) => "incompatible PD transfer backend",
        };
        tracing::error!(
            worker_url = %worker_url,
            error = %e,
            "worker manager: refused to register worker due to {reason}",
        );
        return Err(e.into());
    }
    // After the insert, so the log describes a worker that is actually taking
    // traffic — a spec refused above never reaches the wire at all.
    if previous_inline_system != Some(info.supports_inline_system) {
        tracing::info!(
            worker_url = %worker_url,
            supports_inline_system = info.supports_inline_system,
            "/v1/messages keeps inline system turns in place only while every \
             worker of the model reports supports_inline_system",
        );
    }
    if previous_protocol != Some(protocol) {
        log_protocol_resolution(&worker_url, info.enable_http2, cleartext);
        if info.grpc_port.is_none() && cfg.is_some_and(|c| c.server.grpc_port.is_some()) {
            tracing::warn!(
                worker_url = %worker_url,
                "worker reports no --grpc-port; gRPC requests routed to it fail",
            );
        }
    }
    if let Some(idx) = kv_index {
        // Pass the pre-resolved EventConfig so the KvEventIndex does
        // not issue a second `/server_info` round-trip.
        idx.add_worker_with_kv(&worker_url, info.event_config, subscribe_kv)
            .await;
    }
    Ok(())
}

async fn remove_worker(
    id: &WorkerId,
    registry: &Arc<WorkerRegistry>,
    kv_index: &Option<Arc<KvEventIndex>>,
    router_inflight_load: &Option<Arc<RouterInflightLoadRegistry>>,
    source: &'static str,
) {
    let worker_url = registry.get(id).map(|worker| worker.url.clone());
    registry.remove(id);
    match (kv_index, worker_url) {
        (Some(index), Some(url)) => index.remove_worker(&url).await,
        (Some(_), None) => tracing::warn!(
            %source,
            %id,
            "worker removal had no known URL; KV-event state could not be cleared",
        ),
        (None, _) => {}
    }
    if let Some(load) = router_inflight_load {
        load.forget_worker(id);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{
        CircuitBreakerConfig as RawCbConfig, DiscoveryBackend, InflightLoadConfig, ModelConfig,
        PolicyKind, ProxyConfig, ServerConfig, StaticUrlsDiscoveryConfig,
    };
    use crate::discovery::{WorkerId, WorkerMode};
    use axum::{routing::get, Json, Router};
    use serde_json::{json, Value};
    use std::num::NonZeroU32;
    use tokio::net::TcpListener;
    use tokio::sync::oneshot;

    fn cfg_with_model_cb(id: &str, threshold: u32, cool_down_secs: u64) -> Config {
        Config {
            server: ServerConfig {
                host: "0".into(),
                port: 0,
                ..Default::default()
            },
            observability: Default::default(),
            model: ModelConfig {
                aliases: Vec::new(),
                id: id.into(),
                tokenizer_path: Some("/tmp/x".into()),
                disable_input_ids_forwarding: false,
                tokenizer: Default::default(),
                policy: PolicyKind::RoundRobin,
                decode_policy: Default::default(),
                dp_aware: false,
                dp_rank_policy: Default::default(),
                decode_dp_rank_policy: None,
                bucket_config: None,
                reorg_buckets: None,
                reorg_admission: Default::default(),
                circuit_breaker: Some(RawCbConfig {
                    threshold: NonZeroU32::new(threshold).unwrap(),
                    cool_down_secs,
                }),
                cache_aware: None,
                sticky: None,
                affinity: None,
                fused: None,
                eligibility: None,
                sampling_overrides: Default::default(),
                default_chat_template_kwargs: Default::default(),
            },
            discovery: DiscoveryBackend::StaticUrls(StaticUrlsDiscoveryConfig {
                urls: vec!["http://test:30000".into()],
            }),
            proxy: ProxyConfig::default(),
            router_inflight_load: InflightLoadConfig::default(),
        }
    }

    #[test]
    fn cb_config_for_spec_carries_threshold_and_cool_down() {
        let cfg = cfg_with_model_cb("m", 5, 60);
        let spec = WorkerSpec {
            id: WorkerId("w".into()),
            url: "http://x".into(),
            mode: WorkerMode::Plain,
            model_ids: vec![ModelId("m".into())],
            ..Default::default()
        };
        let cb = cb_config_for_spec(&spec, &cfg).expect("model has cb config");
        assert_eq!(cb.threshold.get(), 5);
        assert_eq!(cb.cool_down, Duration::from_secs(60));
    }

    #[test]
    fn cb_config_for_spec_is_none_only_when_disabled() {
        let mut cfg = cfg_with_model_cb("m", 5, 60);
        let spec = WorkerSpec {
            id: WorkerId("w".into()),
            url: "http://x".into(),
            mode: WorkerMode::Plain,
            model_ids: vec![ModelId("other".into())],
            ..Default::default()
        };
        let cb = cb_config_for_spec(&spec, &cfg).expect("default breaker for another model");
        assert_eq!(cb.threshold.get(), 3);
        cfg.model.circuit_breaker = None;
        assert!(cb_config_for_spec(&spec, &cfg).is_none());
    }

    #[test]
    fn resolve_protocol_upgrades_to_h2c_only_for_cleartext_http2_engine() {
        // The one case that gets h2c: engine self-reports --enable-http2 and
        // we dial cleartext http://.
        assert_eq!(
            resolve_protocol(Some(true), dials_cleartext("http://10.0.0.1:30000")),
            WireProtocol::H2c,
        );
    }

    #[test]
    fn resolve_protocol_stays_http1_for_https_even_with_http2() {
        // A TLS engine with --enable-http2 serves h2-over-TLS, not cleartext
        // h2c; the router dials cleartext, so it must stay on HTTP/1.1
        // (which negotiates fine over TLS) rather than break every request.
        assert_eq!(
            resolve_protocol(Some(true), dials_cleartext("https://10.0.0.1:30000")),
            WireProtocol::Http1,
        );
    }

    #[test]
    fn resolve_protocol_stays_http1_when_http2_disabled_or_unknown() {
        // Explicit false (HTTP/1.1-only Uvicorn) and absent field (older
        // SGLang) both keep the safe default.
        assert_eq!(
            resolve_protocol(Some(false), dials_cleartext("http://10.0.0.1:30000")),
            WireProtocol::Http1,
        );
        assert_eq!(
            resolve_protocol(None, dials_cleartext("http://10.0.0.1:30000")),
            WireProtocol::Http1,
        );
    }

    #[test]
    fn resolve_protocol_stays_http1_for_unparsable_url() {
        assert_eq!(
            resolve_protocol(Some(true), dials_cleartext("not a url")),
            WireProtocol::Http1,
        );
    }

    /// Serve `app` on an ephemeral port. Returns its base URL + a shutdown
    /// channel; every fake worker in this module is a `Router` plus this.
    async fn serve(app: Router) -> (String, oneshot::Sender<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let (tx, rx) = oneshot::channel::<()>();
        tokio::spawn(async move {
            let _ = axum::serve(listener, app)
                .with_graceful_shutdown(async move {
                    let _ = rx.await;
                })
                .await;
        });
        (format!("http://127.0.0.1:{port}"), tx)
    }

    /// Answers the supplied JSON body on `GET /server_info` only.
    async fn spawn_fake_server_info_worker(body: Value) -> (String, oneshot::Sender<()>) {
        let body = Arc::new(body);
        serve(Router::new().route(
            "/server_info",
            get(move || {
                let body = body.clone();
                async move { Json((*body).clone()) }
            }),
        ))
        .await
    }

    /// Reserve a TCP port and immediately drop the listener so subsequent
    /// connection attempts during the test fail fast with
    /// ConnectionRefused.
    fn unused_port() -> u16 {
        use std::net::TcpListener;
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        listener.local_addr().unwrap().port()
    }

    fn fast_introspector() -> Arc<WorkerIntrospector> {
        Arc::new(WorkerIntrospector::new(Duration::from_millis(500)))
    }

    /// `/server_info` returns `served_model_name` => the registry entry
    /// carries that as a single `ModelId`.
    #[tokio::test]
    async fn manager_resolves_model_id_from_server_info() {
        let (worker_url, _shutdown) =
            spawn_fake_server_info_worker(json!({"served_model_name": "Qwen3-0.6B"})).await;

        let registry = Arc::new(WorkerRegistry::default());
        let (tx, rx) = mpsc::channel::<DiscoveryEvent>(8);
        let manager_handle = tokio::spawn(run_with_introspector(
            rx,
            registry.clone(),
            None,
            None,
            None,
            fast_introspector(),
        ));

        let spec = WorkerSpec {
            id: WorkerId("w-1".into()),
            url: worker_url,
            mode: WorkerMode::Plain,
            model_ids: Vec::new(),
            ..Default::default()
        };
        tx.send(DiscoveryEvent::Added(spec.clone())).await.unwrap();

        let registered = tokio::time::timeout(Duration::from_secs(2), async {
            loop {
                if let Some(w) = registry.get(&spec.id) {
                    if w.model_ids.iter().any(|m| m.0 == "Qwen3-0.6B") {
                        return true;
                    }
                }
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        })
        .await;
        assert!(registered.is_ok(), "manager did not resolve model id");

        drop(tx);
        let _ = manager_handle.await;
    }

    /// Worker unreachable (connection refused) => registry still has the
    /// worker, with `model_ids` empty. No panic; manager continues running.
    #[tokio::test]
    async fn manager_registers_with_empty_model_ids_when_server_info_unreachable() {
        let port = unused_port();
        let worker_url = format!("http://127.0.0.1:{port}");

        let registry = Arc::new(WorkerRegistry::default());
        let (tx, rx) = mpsc::channel::<DiscoveryEvent>(8);
        let manager_handle = tokio::spawn(run_with_introspector(
            rx,
            registry.clone(),
            None,
            None,
            None,
            fast_introspector(),
        ));

        let spec = WorkerSpec {
            id: WorkerId("w-2".into()),
            url: worker_url,
            mode: WorkerMode::Plain,
            model_ids: Vec::new(),
            ..Default::default()
        };
        tx.send(DiscoveryEvent::Added(spec.clone())).await.unwrap();

        let registered = tokio::time::timeout(Duration::from_secs(2), async {
            loop {
                if let Some(w) = registry.get(&spec.id) {
                    return w.model_ids.is_empty();
                }
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        })
        .await;
        assert!(
            matches!(registered, Ok(true)),
            "manager must register worker with empty model_ids when /server_info fails: {registered:?}"
        );

        drop(tx);
        let _ = manager_handle.await;
    }

    /// `/server_info` returns a JSON object without `served_model_name`
    /// (or with the empty string): manager logs a warn and registers the
    /// worker with empty `model_ids`.
    #[tokio::test]
    async fn manager_registers_with_empty_model_ids_when_served_model_name_missing() {
        let (no_field_url, _no_field_shutdown) =
            spawn_fake_server_info_worker(json!({"other_field": "value"})).await;
        let (empty_url, _empty_shutdown) =
            spawn_fake_server_info_worker(json!({"served_model_name": ""})).await;

        let registry = Arc::new(WorkerRegistry::default());
        let (tx, rx) = mpsc::channel::<DiscoveryEvent>(8);
        let manager_handle = tokio::spawn(run_with_introspector(
            rx,
            registry.clone(),
            None,
            None,
            None,
            fast_introspector(),
        ));

        for (id, url) in [("w-no-field", no_field_url), ("w-empty", empty_url)] {
            let spec = WorkerSpec {
                id: WorkerId(id.into()),
                url,
                mode: WorkerMode::Plain,
                model_ids: Vec::new(),
                ..Default::default()
            };
            tx.send(DiscoveryEvent::Added(spec.clone())).await.unwrap();
            let registered = tokio::time::timeout(Duration::from_secs(2), async {
                loop {
                    if let Some(w) = registry.get(&spec.id) {
                        return w.model_ids.is_empty();
                    }
                    tokio::time::sleep(Duration::from_millis(20)).await;
                }
            })
            .await;
            assert!(
                matches!(registered, Ok(true)),
                "manager must register worker {id} with empty model_ids when served_model_name is missing/empty: {registered:?}"
            );
        }

        drop(tx);
        let _ = manager_handle.await;
    }

    /// End-to-end wiring check: spin up a fake worker, run the
    /// manager with a real `KvEventIndex` against that worker URL, and
    /// verify both `Added` and `Removed` propagate through to the
    /// index's internal worker map.
    ///
    /// The fake worker advertises a `kv_events` block in `/server_info`,
    /// so the manager → KvEventIndex → discovery → registry path is
    /// exercised end-to-end. The ZMQ connect itself targets an unused
    /// port and fails (port is closed), but the *index-level* state still
    /// records the worker — which is exactly the invariant under test:
    /// `add_worker` registers the worker URL in `KvEventIndex.workers`
    /// even when the per-rank SUB connect fails.
    #[tokio::test]
    async fn manager_drives_kv_index_lifecycle() {
        use tokio::time::timeout;

        // The fake worker advertises both `kv_events` for KvEventIndex AND
        // `served_model_name` so the worker-manager HTTP introspection
        // also resolves a model id.
        let body = json!({
            "served_model_name": "m",
            "kv_events": {
                "publisher": "zmq",
                "endpoint_host": "127.0.0.1",
                "endpoint_port_base": 60000,
                "topic": "",
                "block_size": 64,
                "dp_size": 1,
            }
        });
        let (worker_url, _shutdown) = spawn_fake_server_info_worker(body).await;

        let registry = Arc::new(WorkerRegistry::default());
        let kv_index = KvEventIndex::new();
        let (tx, rx) = mpsc::channel::<DiscoveryEvent>(8);
        let manager_handle = tokio::spawn(run_with_config(
            rx,
            registry.clone(),
            None,
            Some(kv_index.clone()),
            None,
        ));

        let spec = WorkerSpec {
            id: WorkerId("w-1".into()),
            url: worker_url.clone(),
            mode: WorkerMode::Plain,
            model_ids: Vec::new(),
            ..Default::default()
        };
        tx.send(DiscoveryEvent::Added(spec.clone())).await.unwrap();
        // Wait until the manager has both registered the worker AND
        // resolved /server_info — bound the wait so a hang surfaces.
        let added = timeout(Duration::from_secs(2), async {
            loop {
                if registry.get(&spec.id).is_some() && kv_index.known_worker_count() == 1 {
                    return true;
                }
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        })
        .await;
        assert!(added.is_ok(), "manager failed to propagate Added");

        tx.send(DiscoveryEvent::Removed {
            id: spec.id.clone(),
        })
        .await
        .unwrap();
        let removed = timeout(Duration::from_secs(2), async {
            loop {
                if registry.get(&spec.id).is_none() && kv_index.known_worker_count() == 0 {
                    return true;
                }
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        })
        .await;
        assert!(removed.is_ok(), "manager failed to propagate Removed");

        drop(tx);
        let _ = manager_handle.await;
        kv_index.shutdown().await;
    }

    /// `Removed` for an unknown id with kv-events enabled must not panic.
    /// The kv_index has no entry for that id either, so it must remain
    /// empty after the no-op.
    #[tokio::test]
    async fn manager_removed_unknown_id_is_noop() {
        use tokio::time::sleep;

        let registry = Arc::new(WorkerRegistry::default());
        let kv_index = KvEventIndex::new();
        let (tx, rx) = mpsc::channel::<DiscoveryEvent>(8);
        let manager_handle = tokio::spawn(run_with_config(
            rx,
            registry.clone(),
            None,
            Some(kv_index.clone()),
            None,
        ));

        tx.send(DiscoveryEvent::Removed {
            id: WorkerId("never-added".into()),
        })
        .await
        .unwrap();
        // Let the manager process the event.
        sleep(Duration::from_millis(50)).await;

        assert_eq!(kv_index.known_worker_count(), 0);
        drop(tx);
        let _ = manager_handle.await;
        kv_index.shutdown().await;
    }

    /// Task B: `DiscoveryEvent::Removed` calls
    /// `RouterInflightLoadRegistry::forget_worker` so the per-worker counters
    /// slot is reaped. Without this, a long-lived cluster with worker
    /// churn would leak one `WorkerCounters` entry per departed worker.
    #[tokio::test]
    async fn manager_calls_active_load_forget_on_removed() {
        use tokio::time::timeout;

        // Fake worker is needed so the introspection step succeeds and
        // the Removed path observes a known URL — same shape as the
        // existing `manager_drives_kv_index_lifecycle` test.
        let (worker_url, _shutdown) =
            spawn_fake_server_info_worker(json!({"served_model_name": "m"})).await;

        let registry = Arc::new(WorkerRegistry::default());
        let router_inflight_load = RouterInflightLoadRegistry::with_defaults();
        let (tx, rx) = mpsc::channel::<DiscoveryEvent>(8);
        let manager_handle = tokio::spawn(run_with_introspector(
            rx,
            registry.clone(),
            None,
            None,
            Some(Arc::clone(&router_inflight_load)),
            fast_introspector(),
        ));

        let id = WorkerId("w-1".into());
        let spec = WorkerSpec {
            id: id.clone(),
            url: worker_url,
            mode: WorkerMode::Plain,
            model_ids: Vec::new(),
            ..Default::default()
        };
        tx.send(DiscoveryEvent::Added(spec.clone())).await.unwrap();
        // Wait for the manager to land the registry write so the
        // subsequent register/forget round trip exercises a live slot.
        let added = timeout(Duration::from_secs(2), async {
            loop {
                if registry.get(&id).is_some() {
                    return true;
                }
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        })
        .await;
        assert!(added.is_ok(), "manager failed to register worker");

        // Mint a guard to force the active-load registry to create a
        // per-worker counters slot for this id.
        let _g = router_inflight_load.register(id.clone(), "test://", 10, 1);
        assert!(router_inflight_load.is_known(&id));

        // Now drive the Removed event and assert the counters slot is
        // gone.  We tear down the guard last so the request entry is
        // exercised on the post-forget path.
        tx.send(DiscoveryEvent::Removed { id: id.clone() })
            .await
            .unwrap();
        let removed = timeout(Duration::from_secs(2), async {
            loop {
                if !router_inflight_load.is_known(&id) && registry.get(&id).is_none() {
                    return true;
                }
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        })
        .await;
        assert!(
            removed.is_ok(),
            "manager must call router_inflight_load.forget_worker on Removed",
        );

        drop(tx);
        let _ = manager_handle.await;
    }

    /// Discovery backend emits a `Plain` worker with no bootstrap port,
    /// but `/server_info` says `disaggregation_mode="prefill"` with
    /// `disaggregation_bootstrap_port=8998`. The manager must trust
    /// `/server_info` and register the worker as Prefill with the
    /// disclosed port — this is the load-bearing assertion for
    /// PD-on-K8s, where the K8s backend always emits Plain + None for
    /// `bootstrap_port` and the manager has to recover the role from
    /// the worker's self-disclosure.
    #[tokio::test]
    async fn manager_overrides_backend_classification_from_server_info() {
        let (worker_url, _shutdown) = spawn_fake_server_info_worker(json!({
            "served_model_name": "m",
            "disaggregation_mode": "prefill",
            "disaggregation_bootstrap_port": 8998,
        }))
        .await;

        let registry = Arc::new(WorkerRegistry::default());
        let (tx, rx) = mpsc::channel::<DiscoveryEvent>(8);
        let manager_handle = tokio::spawn(run_with_introspector(
            rx,
            registry.clone(),
            None,
            None,
            None,
            fast_introspector(),
        ));

        // Backend says Plain + None — the shape the K8s backend always
        // emits today.
        let spec = WorkerSpec {
            id: WorkerId("w-prefill".into()),
            url: worker_url,
            mode: WorkerMode::Plain,
            model_ids: Vec::new(),
            ..Default::default()
        };
        tx.send(DiscoveryEvent::Added(spec.clone())).await.unwrap();

        let resolved = tokio::time::timeout(Duration::from_secs(2), async {
            loop {
                if let Some(w) = registry.get(&spec.id) {
                    if w.mode() == WorkerMode::Prefill && w.bootstrap_port() == Some(8998) {
                        return true;
                    }
                }
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        })
        .await;
        assert!(
            resolved.is_ok(),
            "manager must apply /server_info disaggregation_role override; \
             expected mode=Prefill bootstrap_port=Some(8998), got {:?}",
            registry
                .get(&spec.id)
                .map(|w| (w.mode(), w.bootstrap_port())),
        );

        drop(tx);
        let _ = manager_handle.await;
    }

    /// Under `--decode-dispatch-limit`, a prefill that computes only after
    /// decode bootstraps could never start a gated request, so it is refused;
    /// one with optimistic prefill registers as usual.
    #[tokio::test]
    async fn manager_refuses_prefill_that_cannot_compute_before_bootstrap() {
        let mut cfg = cfg_with_model_cb("m", 5, 60);
        cfg.proxy.decode_dispatch_limit = NonZeroU32::new(1);
        let cfg = Some(Arc::new(cfg));
        for (attempts, registered) in [(0, false), (2, true)] {
            let (worker_url, _shutdown) = spawn_fake_server_info_worker(json!({
                "served_model_name": "m",
                "disaggregation_mode": "prefill",
                "disaggregation_bootstrap_port": 8998,
                "optimistic_prefill_attempts": attempts,
            }))
            .await;
            let registry = Arc::new(WorkerRegistry::default());
            let (tx, rx) = mpsc::channel::<DiscoveryEvent>(8);
            let manager_handle = tokio::spawn(run_with_introspector(
                rx,
                registry.clone(),
                cfg.clone(),
                None,
                None,
                fast_introspector(),
            ));
            let spec = WorkerSpec {
                id: WorkerId("w-prefill".into()),
                url: worker_url,
                mode: WorkerMode::Prefill,
                model_ids: Vec::new(),
                ..Default::default()
            };
            tx.send(DiscoveryEvent::Added(spec.clone())).await.unwrap();
            // Shutdown joins the in-flight registration.
            drop(tx);
            let _ = manager_handle.await;
            assert_eq!(
                registry.get(&spec.id).is_some(),
                registered,
                "optimistic_prefill_attempts={attempts}"
            );
        }
    }

    /// Fake worker whose readiness is switchable at runtime. While `ready` is
    /// false both introspection endpoints answer `503` (mimicking an engine
    /// whose EndpointSlice flipped `ready=true` before its HTTP server could
    /// answer anything); flip `ready` to true and both serve `body`.
    async fn spawn_switchable_worker(
        body: Value,
        ready: Arc<std::sync::atomic::AtomicBool>,
    ) -> (String, oneshot::Sender<()>) {
        use axum::http::StatusCode;
        use axum::response::IntoResponse;
        let body = Arc::new(body);
        let when_ready = move || {
            let body = body.clone();
            let ready = ready.clone();
            async move {
                if ready.load(std::sync::atomic::Ordering::SeqCst) {
                    Json((*body).clone()).into_response()
                } else {
                    StatusCode::SERVICE_UNAVAILABLE.into_response()
                }
            }
        };
        serve(
            Router::new()
                .route("/model_info", get(when_ready.clone()))
                .route("/server_info", get(when_ready)),
        )
        .await
    }

    /// Fake worker that resolves a model name but 503s `/server_info`: the
    /// warming-engine shape, where the scheduler round-trip behind
    /// `/server_info` is not answerable yet.
    async fn spawn_worker_without_server_info(
        model_info_body: Value,
    ) -> (String, oneshot::Sender<()>) {
        use axum::http::StatusCode;

        let body = Arc::new(model_info_body);
        serve(
            Router::new()
                .route(
                    "/model_info",
                    get(move || {
                        let body = body.clone();
                        async move { Json((*body).clone()) }
                    }),
                )
                .route(
                    "/server_info",
                    get(|| async { (StatusCode::SERVICE_UNAVAILABLE, "warming up") }),
                ),
        )
        .await
    }

    /// A worker whose `/server_info` never answers joins its model pool on
    /// the HTTP/1.1 default.
    ///
    /// `enable_http2` comes from `/server_info`, so a worker that cannot
    /// serve it has no readable protocol. It still resolves a model name and
    /// becomes routable, and `reconcile_unresolved_workers` keys on empty
    /// `model_ids`, so it is never revisited — the worker forwards over
    /// HTTP/1.1 for its lifetime. A throughput cost, never a correctness one.
    ///
    /// The reconcile interval here is far longer than the timeout, so the
    /// result cannot be the repair loop arriving late either way.
    #[tokio::test]
    async fn warming_worker_without_server_info_registers_on_http1() {
        let (worker_url, _shutdown) =
            spawn_worker_without_server_info(json!({"served_model_name": "m"})).await;

        let registry = Arc::new(WorkerRegistry::default());
        let (tx, rx) = mpsc::channel::<DiscoveryEvent>(8);
        let manager_handle = tokio::spawn(run_with_introspector_and_reconcile(
            rx,
            registry.clone(),
            None,
            None,
            None,
            fast_introspector(),
            Duration::from_secs(600),
        ));

        let id = WorkerId("w-warming".into());
        tx.send(DiscoveryEvent::Added(WorkerSpec {
            id: id.clone(),
            url: worker_url,
            mode: WorkerMode::Plain,
            model_ids: Vec::new(),
            ..Default::default()
        }))
        .await
        .unwrap();

        let resolved = tokio::time::timeout(Duration::from_secs(3), async {
            loop {
                if let Some(w) = registry.get(&id) {
                    if !w.model_ids.is_empty() {
                        return w.protocol();
                    }
                }
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        })
        .await;
        assert_eq!(
            resolved.expect("worker must join its model pool"),
            WireProtocol::Http1,
            "a worker whose /server_info never answered has no readable \
             protocol, so it must take traffic on the HTTP/1.1 default rather \
             than on a guess",
        );

        drop(tx);
        let _ = manager_handle.await;
    }

    #[tokio::test]
    async fn reconcile_repairs_portless_prefill_with_known_model() {
        use std::sync::atomic::{AtomicBool, Ordering};
        use tokio::time::timeout;

        let ready = Arc::new(AtomicBool::new(false));
        let (url, _shutdown) = spawn_switchable_worker(
            json!({"served_model_name": "m", "disaggregation_mode": "prefill",
                   "disaggregation_bootstrap_port": 8997}),
            ready.clone(),
        )
        .await;
        let registry = Arc::new(WorkerRegistry::default());
        let model = ModelId("m".into());
        let id = WorkerId("warming-prefill".into());
        let (tx, rx) = mpsc::channel(8);
        let manager = tokio::spawn(run_with_introspector_and_reconcile(
            rx,
            registry.clone(),
            None,
            None,
            None,
            fast_introspector(),
            Duration::from_millis(50),
        ));
        tx.send(DiscoveryEvent::Added(WorkerSpec {
            id: id.clone(),
            url,
            mode: WorkerMode::Prefill,
            model_ids: vec![model.clone()],
            bootstrap_port: None,
            version_group: Some("v1".into()),
            services: ["ns/prefill".into()].into(),
        }))
        .await
        .unwrap();
        timeout(Duration::from_secs(3), async {
            while registry.get(&id).is_none() {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .unwrap();
        assert_eq!(registry.workers_for(&model).len(), 1);
        assert!(registry.healthy_workers_for(&model).is_empty());
        ready.store(true, Ordering::SeqCst);
        timeout(Duration::from_secs(3), async {
            while registry.get(&id).unwrap().bootstrap_port() != Some(8997) {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .unwrap();
        assert_eq!(registry.healthy_workers_for(&model).len(), 1);
        assert_eq!(registry.get(&id).unwrap().version_group(), Some("v1"));
        assert_eq!(
            registry.get(&id).unwrap().services(),
            ["ns/prefill".into()].into()
        );
        drop(tx);
        manager.await.unwrap();
    }

    /// A worker that registers with empty `model_ids` because
    /// `/server_info` was failing at `Added` time must be re-introspected
    /// by the periodic reconcile loop and join its model pool once
    /// `/server_info` recovers — with NO new discovery event. This is the
    /// regression guard for the "EndpointSlice flips ready before the
    /// engine can answer /server_info → worker invisible forever" bug.
    #[tokio::test]
    async fn reconcile_re_introspects_worker_that_failed_initial_server_info() {
        use std::sync::atomic::{AtomicBool, Ordering};
        use tokio::time::timeout;

        let ready = Arc::new(AtomicBool::new(false));
        let (worker_url, _shutdown) =
            spawn_switchable_worker(json!({"served_model_name": "m"}), ready.clone()).await;

        let registry = Arc::new(WorkerRegistry::default());
        let (tx, rx) = mpsc::channel::<DiscoveryEvent>(8);
        // Short reconcile cadence so the test converges quickly.
        let manager_handle = tokio::spawn(run_with_introspector_and_reconcile(
            rx,
            registry.clone(),
            None,
            None,
            None,
            fast_introspector(),
            Duration::from_millis(150),
        ));

        let id = WorkerId("w-slow".into());
        let model = ModelId("m".into());
        let spec = WorkerSpec {
            id: id.clone(),
            url: worker_url,
            mode: WorkerMode::Plain,
            model_ids: Vec::new(),
            ..Default::default()
        };
        tx.send(DiscoveryEvent::Added(spec)).await.unwrap();

        // Phase 1: the worker registers (present in `by_id`) but stays out
        // of the model pool while `/server_info` keeps failing.
        let stuck = timeout(Duration::from_secs(2), async {
            loop {
                if let Some(w) = registry.get(&id) {
                    if w.model_ids.is_empty() && registry.workers_for(&model).is_empty() {
                        return true;
                    }
                }
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        })
        .await;
        assert!(
            stuck.is_ok(),
            "worker should register with empty model_ids (invisible to routing) while /server_info fails",
        );

        // The engine finishes coming up: `/server_info` now answers.
        ready.store(true, Ordering::SeqCst);

        // Phase 2: the reconcile loop must re-introspect and move the
        // worker into the model pool with no new discovery event.
        let recovered = timeout(Duration::from_secs(3), async {
            loop {
                if !registry.workers_for(&model).is_empty() {
                    return true;
                }
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        })
        .await;
        assert!(
            recovered.is_ok(),
            "reconcile loop must re-introspect the worker and add it to the model pool once /server_info recovers",
        );
        assert_eq!(
            registry.get(&id).unwrap().model_ids,
            vec![ModelId("m".into())],
            "recovered worker must carry the resolved model id",
        );

        drop(tx);
        let _ = manager_handle.await;
    }

    /// A worker whose introspection failed entirely (so it registered with no
    /// model IDs and the HTTP/1.1 default) must come back as h2c once the
    /// engine is ready and reports `enable_http2: true`. The repair is the
    /// re-registration `reconcile_unresolved_workers` already performs for a
    /// model-less worker: the fresh `Worker` it builds carries the protocol
    /// resolved by that same fetch, so a transient startup failure does not
    /// strand an h2c-capable engine on HTTP/1.1 forever.
    #[tokio::test]
    async fn reconcile_upgrades_worker_to_h2c_after_transient_failure() {
        use std::sync::atomic::{AtomicBool, Ordering};
        use tokio::time::timeout;

        // While not-ready the worker answers 503 (introspection fails → Http1,
        // empty model_ids); once ready it reports a model AND enable_http2.
        let ready = Arc::new(AtomicBool::new(false));
        let (worker_url, _shutdown) = spawn_switchable_worker(
            json!({"served_model_name": "m", "enable_http2": true}),
            ready.clone(),
        )
        .await;

        let registry = Arc::new(WorkerRegistry::default());
        let (tx, rx) = mpsc::channel::<DiscoveryEvent>(8);
        let manager_handle = tokio::spawn(run_with_introspector_and_reconcile(
            rx,
            registry.clone(),
            None,
            None,
            None,
            fast_introspector(),
            Duration::from_millis(150),
        ));

        let id = WorkerId("w-warming".into());
        tx.send(DiscoveryEvent::Added(WorkerSpec {
            id: id.clone(),
            url: worker_url,
            mode: WorkerMode::Plain,
            model_ids: Vec::new(),
            ..Default::default()
        }))
        .await
        .unwrap();

        // Phase 1: the warming worker is registered on the safe HTTP/1.1
        // default (introspection failed → empty model_ids, no h2c).
        let stuck = timeout(Duration::from_secs(2), async {
            loop {
                if let Some(w) = registry.get(&id) {
                    if w.model_ids.is_empty() && w.protocol() == WireProtocol::Http1 {
                        return true;
                    }
                }
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        })
        .await;
        assert!(
            stuck.is_ok(),
            "a worker that failed initial introspection must register on the HTTP/1.1 default",
        );

        // The engine finishes coming up.
        ready.store(true, Ordering::SeqCst);

        // Phase 2: reconcile re-introspects and upgrades the worker to h2c.
        let upgraded = timeout(Duration::from_secs(3), async {
            loop {
                if registry
                    .get(&id)
                    .is_some_and(|w| w.protocol() == WireProtocol::H2c)
                {
                    return true;
                }
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        })
        .await;
        assert!(
            upgraded.is_ok(),
            "reconcile must upgrade the worker to h2c once /server_info reports enable_http2; got {:?}",
            registry.get(&id).map(|w| w.protocol()),
        );

        drop(tx);
        let _ = manager_handle.await;
    }

    /// Resurrection safety: a `Removed` that arrives while a reconcile
    /// re-introspection for the same id is in-flight must NOT resurrect
    /// the worker. The `Removed` handler awaits the in-flight handle (which
    /// re-adds the worker), then clears it — so the worker ends up gone and
    /// stays gone. Guards the per-id ordering contract that `pending`
    /// enforces for the reconcile path specifically (distinct from the
    /// Added path's `removed_awaits_in_flight_added`).
    #[tokio::test]
    async fn reconcile_does_not_resurrect_worker_removed_mid_reintrospection() {
        use std::sync::atomic::{AtomicBool, Ordering};
        use tokio::sync::Notify;
        use tokio::time::timeout;

        // While unarmed, /server_info returns 200 with no model name (the
        // worker registers unresolved). Once armed, the next call signals
        // `entered` and blocks on `release` — parking the reconcile
        // re-introspection's register_one task in `pending` — then returns
        // a valid body so the late re-add is real.
        let arm = Arc::new(AtomicBool::new(false));
        let entered = Arc::new(Notify::new());
        let release = Arc::new(Notify::new());
        let arm_h = arm.clone();
        let entered_h = entered.clone();
        let release_h = release.clone();
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let app = Router::new().route(
            "/server_info",
            get(move || {
                let arm = arm_h.clone();
                let entered = entered_h.clone();
                let release = release_h.clone();
                async move {
                    if arm.load(Ordering::SeqCst) {
                        entered.notify_one();
                        release.notified().await;
                        Json(json!({"served_model_name": "m"}))
                    } else {
                        Json(json!({}))
                    }
                }
            }),
        );
        let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();
        tokio::spawn(async move {
            let _ = axum::serve(listener, app)
                .with_graceful_shutdown(async move {
                    let _ = shutdown_rx.await;
                })
                .await;
        });
        let url = format!("http://127.0.0.1:{port}");

        let registry = Arc::new(WorkerRegistry::default());
        let (tx, rx) = mpsc::channel::<DiscoveryEvent>(8);
        // Timeout well above the release latency so the parked fetch
        // completes on release, not by timing out.
        let introspector = Arc::new(WorkerIntrospector::new(Duration::from_secs(5)));
        let manager_handle = tokio::spawn(run_with_introspector_and_reconcile(
            rx,
            registry.clone(),
            None,
            None,
            None,
            introspector,
            Duration::from_millis(80),
        ));

        let id = WorkerId("w-race".into());
        let model = ModelId("m".into());
        tx.send(DiscoveryEvent::Added(WorkerSpec {
            id: id.clone(),
            url,
            mode: WorkerMode::Plain,
            model_ids: Vec::new(),
            ..Default::default()
        }))
        .await
        .unwrap();

        // Phase 1: registered but unresolved.
        let stuck = timeout(Duration::from_secs(2), async {
            loop {
                if let Some(w) = registry.get(&id) {
                    if w.model_ids.is_empty() && registry.workers_for(&model).is_empty() {
                        return true;
                    }
                }
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        })
        .await;
        assert!(stuck.is_ok(), "worker should register unresolved");

        // Arm so the next reconcile re-introspection parks in-flight, and
        // wait until it provably reaches the handler.
        arm.store(true, Ordering::SeqCst);
        timeout(Duration::from_secs(2), entered.notified())
            .await
            .expect("a reconcile re-introspection should reach the handler within a few ticks");

        // The worker genuinely leaves while its re-introspection is parked.
        tx.send(DiscoveryEvent::Removed { id: id.clone() })
            .await
            .unwrap();
        // Let the manager dequeue the Removed and reach the
        // `pending.remove(&id).await` join point before we release.
        tokio::time::sleep(Duration::from_millis(50)).await;
        release.notify_one();

        // The late re-add must lose to the Removed: worker absent and stays
        // absent (reconcile never re-sees it — it's gone from the registry).
        let gone = timeout(Duration::from_secs(2), async {
            loop {
                if registry.get(&id).is_none() && registry.workers_for(&model).is_empty() {
                    return true;
                }
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        })
        .await;
        assert!(
            gone.is_ok(),
            "Removed must win over the in-flight reconcile re-add (no resurrection)",
        );
        tokio::time::sleep(Duration::from_millis(300)).await;
        assert!(
            registry.get(&id).is_none(),
            "worker must not reappear after removal",
        );
        assert!(
            registry.workers_for(&model).is_empty(),
            "removed worker must not re-enter the model pool",
        );

        drop(tx);
        let _ = timeout(Duration::from_secs(2), manager_handle).await;
        let _ = shutdown_tx.send(());
    }

    /// Single-flight: while one re-introspection for a worker is in-flight,
    /// subsequent reconcile ticks must NOT spawn a second `/server_info`
    /// fetch for the same id (the `pending` guard). A slow, never-resolving
    /// worker is hammered by ticks faster than the fetch completes; the max
    /// observed concurrency must stay at 1.
    #[tokio::test]
    async fn reconcile_does_not_stack_concurrent_introspections_per_worker() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let in_flight = Arc::new(AtomicUsize::new(0));
        let max_in_flight = Arc::new(AtomicUsize::new(0));
        let in_flight_h = in_flight.clone();
        let max_h = max_in_flight.clone();
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let app = Router::new().route(
            "/server_info",
            get(move || {
                let in_flight = in_flight_h.clone();
                let max = max_h.clone();
                async move {
                    let cur = in_flight.fetch_add(1, Ordering::SeqCst) + 1;
                    max.fetch_max(cur, Ordering::SeqCst);
                    tokio::time::sleep(Duration::from_millis(200)).await;
                    in_flight.fetch_sub(1, Ordering::SeqCst);
                    // No served_model_name => worker stays unresolved, so
                    // reconcile keeps trying every interval.
                    Json(json!({}))
                }
            }),
        );
        let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();
        tokio::spawn(async move {
            let _ = axum::serve(listener, app)
                .with_graceful_shutdown(async move {
                    let _ = shutdown_rx.await;
                })
                .await;
        });
        let url = format!("http://127.0.0.1:{port}");

        let registry = Arc::new(WorkerRegistry::default());
        let (tx, rx) = mpsc::channel::<DiscoveryEvent>(8);
        // Timeout above the 200ms handler so each fetch completes.
        let introspector = Arc::new(WorkerIntrospector::new(Duration::from_secs(2)));
        // Reconcile faster than the handler so ticks pile up against one
        // in-flight fetch.
        let manager_handle = tokio::spawn(run_with_introspector_and_reconcile(
            rx,
            registry.clone(),
            None,
            None,
            None,
            introspector,
            Duration::from_millis(60),
        ));

        tx.send(DiscoveryEvent::Added(WorkerSpec {
            id: WorkerId("w-stuck".into()),
            url,
            mode: WorkerMode::Plain,
            model_ids: Vec::new(),
            ..Default::default()
        }))
        .await
        .unwrap();

        // Several reconcile intervals elapse while the handler is slow.
        tokio::time::sleep(Duration::from_millis(900)).await;

        assert_eq!(
            max_in_flight.load(Ordering::SeqCst),
            1,
            "reconcile must keep re-introspection single-flight per worker; \
             the `pending` guard should prevent stacking concurrent /server_info calls",
        );

        drop(tx);
        let _ = tokio::time::timeout(Duration::from_secs(2), manager_handle).await;
        let _ = shutdown_tx.send(());
    }

    /// A worker that resolved on its initial `Added` must NOT be
    /// re-introspected by later reconcile ticks — the `model_ids.is_empty()`
    /// skip is the steady-state cost guarantee. Asserts the `/server_info`
    /// hit count stays at the single onboarding fetch across many ticks.
    #[tokio::test]
    async fn reconcile_skips_workers_that_already_resolved() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use tokio::time::timeout;

        let hits = Arc::new(AtomicUsize::new(0));
        let hits_h = hits.clone();
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let app = Router::new().route(
            "/server_info",
            get(move || {
                let hits = hits_h.clone();
                async move {
                    hits.fetch_add(1, Ordering::SeqCst);
                    Json(json!({"served_model_name": "m"}))
                }
            }),
        );
        let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();
        tokio::spawn(async move {
            let _ = axum::serve(listener, app)
                .with_graceful_shutdown(async move {
                    let _ = shutdown_rx.await;
                })
                .await;
        });
        let url = format!("http://127.0.0.1:{port}");

        let registry = Arc::new(WorkerRegistry::default());
        let (tx, rx) = mpsc::channel::<DiscoveryEvent>(8);
        let manager_handle = tokio::spawn(run_with_introspector_and_reconcile(
            rx,
            registry.clone(),
            None,
            None,
            None,
            fast_introspector(),
            Duration::from_millis(80),
        ));

        let id = WorkerId("w-resolved".into());
        tx.send(DiscoveryEvent::Added(WorkerSpec {
            id: id.clone(),
            url,
            mode: WorkerMode::Plain,
            model_ids: Vec::new(),
            ..Default::default()
        }))
        .await
        .unwrap();

        // Wait until it resolves into the model pool.
        let resolved = timeout(Duration::from_secs(2), async {
            loop {
                if !registry.workers_for(&ModelId("m".into())).is_empty() {
                    return true;
                }
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        })
        .await;
        assert!(
            resolved.is_ok(),
            "worker should resolve on the initial Added"
        );

        // Let many reconcile intervals (80ms) pass.
        tokio::time::sleep(Duration::from_millis(500)).await;

        assert_eq!(
            hits.load(Ordering::SeqCst),
            1,
            "a resolved worker must not be re-introspected by reconcile; only the \
             initial Added fetch should hit /server_info",
        );

        drop(tx);
        let _ = manager_handle.await;
        let _ = shutdown_tx.send(());
    }

    /// PD decode workers must not seed the KV-event index's hash config nor
    /// open KV subscriptions, whatever order the fleet registers in; a PD
    /// role flip into `Decode` demotes the worker's index entry.
    #[tokio::test]
    async fn decode_before_prefill_protects_oracle_and_skips_kv_subscription() {
        let dec = json!({"served_model_name": "m", "disaggregation_mode": "decode",
            "speculative_algorithm": "EAGLE", "uses_mamba_radix_cache": false,
            "kv_events": {"publisher": "zmq", "endpoint_host": "127.0.0.1", "endpoint_port_base": 60700,
                "topic": "", "block_size": 128, "dp_size": 1, "load_endpoint_port_base": 60750, "load_topic": "load"}});
        let pre = json!({"served_model_name": "m", "disaggregation_mode": "prefill",
            "disaggregation_bootstrap_port": 8998, "speculative_algorithm": "EAGLE", "uses_mamba_radix_cache": true,
            "kv_events": {"publisher": "zmq", "endpoint_host": "127.0.0.1", "endpoint_port_base": 60800,
                "topic": "", "block_size": 64, "dp_size": 1}});
        let ((d_url, _sd), (p_url, _sp)) = (
            spawn_fake_server_info_worker(dec).await,
            spawn_fake_server_info_worker(pre).await,
        );
        let (reg, kv) = (Arc::new(WorkerRegistry::default()), KvEventIndex::new());
        let (tx, rx) = mpsc::channel::<DiscoveryEvent>(8);
        let mgr = tokio::spawn(run_with_config(
            rx,
            reg.clone(),
            None,
            Some(kv.clone()),
            None,
        ));
        let (d_id, p_id) = (WorkerId("d-1".into()), WorkerId("p-1".into()));
        let add = |id: &WorkerId, url, mode| {
            DiscoveryEvent::Added(WorkerSpec {
                id: id.clone(),
                url,
                mode,
                ..Default::default()
            })
        };
        async fn wait(pred: impl Fn() -> bool) {
            tokio::time::timeout(Duration::from_secs(2), async {
                while !pred() {
                    tokio::time::sleep(Duration::from_millis(20)).await;
                }
            })
            .await
            .unwrap();
        }
        tx.send(add(&d_id, d_url, WorkerMode::Decode))
            .await
            .unwrap();
        wait(|| reg.get(&d_id).is_some() && kv.known_worker_count() == 1).await;
        assert_eq!(
            kv.block_size_oracle().hash_config(),
            None,
            "a decode worker registering first must not latch the hash config"
        );
        tx.send(add(&p_id, p_url, WorkerMode::Prefill))
            .await
            .unwrap();
        wait(|| kv.block_size_oracle().hash_config() == Some((64, false))).await;
        let demote = DiscoveryEvent::ModeChanged {
            id: p_id,
            mode: WorkerMode::Decode,
        };
        tx.send(demote).await.unwrap();
        wait(|| kv.known_worker_count() == 1).await;
        drop(tx);
        let _ = mgr.await;
        kv.shutdown().await;
    }

    /// Prefill (nixl) registered first, then an incompatible Decode (mooncake)
    /// arrives: the manager rejects the decode before it enters the registry or
    /// `KvEventIndex`, leaving the existing prefill untouched.
    #[tokio::test]
    async fn manager_rejects_incompatible_decode_after_prefill() {
        let (prefill_url, _p_shutdown) = spawn_fake_server_info_worker(json!({
            "served_model_name": "m",
            "disaggregation_mode": "prefill",
            "disaggregation_bootstrap_port": 8998,
            "disaggregation_transfer_backend": "nixl",
            "kv_events": {
                "publisher": "zmq",
                "endpoint_host": "127.0.0.1",
                "endpoint_port_base": 60100,
                "topic": "",
                "block_size": 64,
                "dp_size": 1,
            }
        }))
        .await;
        let (decode_url, _d_shutdown) = spawn_fake_server_info_worker(json!({
            "served_model_name": "m",
            "disaggregation_mode": "decode",
            "disaggregation_transfer_backend": "mooncake",
            "kv_events": {
                "publisher": "zmq",
                "endpoint_host": "127.0.0.1",
                "endpoint_port_base": 60110,
                "topic": "",
                "block_size": 64,
                "dp_size": 1,
            }
        }))
        .await;

        let registry = Arc::new(WorkerRegistry::default());
        let kv_index = KvEventIndex::new();
        let (tx, rx) = mpsc::channel::<DiscoveryEvent>(8);
        let manager_handle = tokio::spawn(run_with_introspector(
            rx,
            registry.clone(),
            None,
            Some(kv_index.clone()),
            None,
            fast_introspector(),
        ));

        let prefill_id = WorkerId("p-nixl".into());
        let decode_id = WorkerId("d-mooncake".into());
        tx.send(DiscoveryEvent::Added(WorkerSpec {
            id: prefill_id.clone(),
            url: prefill_url,
            mode: WorkerMode::Plain,
            model_ids: Vec::new(),
            ..Default::default()
        }))
        .await
        .unwrap();
        tokio::time::timeout(Duration::from_secs(2), async {
            while registry.get(&prefill_id).is_none() || kv_index.known_worker_count() != 1 {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("prefill should register first");

        tx.send(DiscoveryEvent::Added(WorkerSpec {
            id: decode_id.clone(),
            url: decode_url,
            mode: WorkerMode::Plain,
            model_ids: Vec::new(),
            ..Default::default()
        }))
        .await
        .unwrap();
        drop(tx);
        manager_handle.await.unwrap();

        let model = ModelId("m".into());
        assert!(registry.get(&prefill_id).is_some());
        assert!(registry.get(&decode_id).is_none());
        assert_eq!(
            registry.workers_for_mode(&model, WorkerMode::Prefill).len(),
            1
        );
        assert!(registry
            .workers_for_mode(&model, WorkerMode::Decode)
            .is_empty());
        assert_eq!(
            kv_index.known_worker_count(),
            1,
            "rejected decode must not register in KvEventIndex"
        );
        kv_index.shutdown().await;
    }

    /// Decode (mooncake) registered first, then an incompatible Prefill (nixl)
    /// arrives: the manager rejects the prefill and leaves only the decode.
    #[tokio::test]
    async fn manager_rejects_incompatible_prefill_after_decode() {
        let (decode_url, _d_shutdown) = spawn_fake_server_info_worker(json!({
            "served_model_name": "m",
            "disaggregation_mode": "decode",
            "disaggregation_transfer_backend": "mooncake",
        }))
        .await;
        let (prefill_url, _p_shutdown) = spawn_fake_server_info_worker(json!({
            "served_model_name": "m",
            "disaggregation_mode": "prefill",
            "disaggregation_bootstrap_port": 8998,
            "disaggregation_transfer_backend": "nixl",
        }))
        .await;

        let registry = Arc::new(WorkerRegistry::default());
        let (tx, rx) = mpsc::channel::<DiscoveryEvent>(8);
        let manager_handle = tokio::spawn(run_with_introspector(
            rx,
            registry.clone(),
            None,
            None,
            None,
            fast_introspector(),
        ));

        let decode_id = WorkerId("d-mooncake".into());
        let prefill_id = WorkerId("p-nixl".into());
        tx.send(DiscoveryEvent::Added(WorkerSpec {
            id: decode_id.clone(),
            url: decode_url,
            mode: WorkerMode::Plain,
            model_ids: Vec::new(),
            ..Default::default()
        }))
        .await
        .unwrap();
        tokio::time::timeout(Duration::from_secs(2), async {
            while registry.get(&decode_id).is_none() {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("decode should register first");

        tx.send(DiscoveryEvent::Added(WorkerSpec {
            id: prefill_id.clone(),
            url: prefill_url,
            mode: WorkerMode::Plain,
            model_ids: Vec::new(),
            ..Default::default()
        }))
        .await
        .unwrap();
        drop(tx);
        manager_handle.await.unwrap();

        let model = ModelId("m".into());
        assert!(registry.get(&decode_id).is_some());
        assert!(registry.get(&prefill_id).is_none());
        assert_eq!(
            registry.workers_for_mode(&model, WorkerMode::Decode).len(),
            1
        );
        assert!(registry
            .workers_for_mode(&model, WorkerMode::Prefill)
            .is_empty());
    }

    /// Same-role PD workers with conflicting transfer backends are also
    /// rejected so a pool cannot enter a poisoned state where no peer of the
    /// opposite role can ever pair with every worker.
    #[tokio::test]
    async fn manager_rejects_incompatible_same_role_pd_workers() {
        for (mode, bootstrap_port) in [("prefill", Some(8998u16)), ("decode", None)] {
            let mut body_a = json!({
                "served_model_name": "m",
                "disaggregation_mode": mode,
                "disaggregation_transfer_backend": "nixl",
            });
            let mut body_b = json!({
                "served_model_name": "m",
                "disaggregation_mode": mode,
                "disaggregation_transfer_backend": "mooncake",
            });
            if let Some(port) = bootstrap_port {
                body_a["disaggregation_bootstrap_port"] = json!(port);
                body_b["disaggregation_bootstrap_port"] = json!(port);
            }
            let (url_a, _sa) = spawn_fake_server_info_worker(body_a).await;
            let (url_b, _sb) = spawn_fake_server_info_worker(body_b).await;

            let registry = Arc::new(WorkerRegistry::default());
            let (tx, rx) = mpsc::channel::<DiscoveryEvent>(8);
            let manager_handle = tokio::spawn(run_with_introspector(
                rx,
                registry.clone(),
                None,
                None,
                None,
                fast_introspector(),
            ));

            let id_a = WorkerId(format!("{mode}-a"));
            let id_b = WorkerId(format!("{mode}-b"));
            tx.send(DiscoveryEvent::Added(WorkerSpec {
                id: id_a.clone(),
                url: url_a,
                mode: WorkerMode::Plain,
                model_ids: Vec::new(),
                ..Default::default()
            }))
            .await
            .unwrap();
            tokio::time::timeout(Duration::from_secs(2), async {
                while registry.get(&id_a).is_none() {
                    tokio::time::sleep(Duration::from_millis(10)).await;
                }
            })
            .await
            .expect("first worker should register");

            tx.send(DiscoveryEvent::Added(WorkerSpec {
                id: id_b.clone(),
                url: url_b,
                mode: WorkerMode::Plain,
                model_ids: Vec::new(),
                ..Default::default()
            }))
            .await
            .unwrap();
            drop(tx);
            manager_handle.await.unwrap();

            assert!(registry.get(&id_a).is_some(), "mode={mode}");
            assert!(
                registry.get(&id_b).is_none(),
                "mode={mode}: conflicting same-role worker must be rejected"
            );
            assert_eq!(registry.workers_for(&ModelId("m".into())).len(), 1);
        }
    }

    /// A worker that fails initial `/server_info` (landing unresolved with
    /// empty `model_ids`) and later recovers during reconcile with an
    /// incompatible PD transfer backend must be refused from joining the
    /// model pool.
    #[tokio::test]
    async fn manager_rejects_incompatible_pd_backend_discovered_on_reconcile() {
        use axum::http::StatusCode;
        use axum::response::IntoResponse;
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

        let (prefill_url, _p_shutdown) = spawn_fake_server_info_worker(json!({
            "served_model_name": "m",
            "disaggregation_mode": "prefill",
            "disaggregation_bootstrap_port": 8998,
            "disaggregation_transfer_backend": "nixl",
        }))
        .await;

        let ready = Arc::new(AtomicBool::new(false));
        let ready_hits = Arc::new(AtomicUsize::new(0));
        let ready_h = ready.clone();
        let ready_hits_h = ready_hits.clone();
        let (decode_url, _d_shutdown) = serve(Router::new().route(
            "/server_info",
            get(move || {
                let ready = ready_h.clone();
                let ready_hits = ready_hits_h.clone();
                async move {
                    if ready.load(Ordering::SeqCst) {
                        ready_hits.fetch_add(1, Ordering::SeqCst);
                        Json(json!({
                            "served_model_name": "m",
                            "disaggregation_mode": "decode",
                            "disaggregation_transfer_backend": "mooncake",
                        }))
                        .into_response()
                    } else {
                        StatusCode::SERVICE_UNAVAILABLE.into_response()
                    }
                }
            }),
        ))
        .await;

        let registry = Arc::new(WorkerRegistry::default());
        let (tx, rx) = mpsc::channel::<DiscoveryEvent>(8);
        let manager_handle = tokio::spawn(run_with_introspector_and_reconcile(
            rx,
            registry.clone(),
            None,
            None,
            None,
            fast_introspector(),
            Duration::from_millis(80),
        ));

        let prefill_id = WorkerId("p-nixl".into());
        let decode_id = WorkerId("d-warming-mooncake".into());
        tx.send(DiscoveryEvent::Added(WorkerSpec {
            id: prefill_id.clone(),
            url: prefill_url,
            mode: WorkerMode::Plain,
            model_ids: Vec::new(),
            ..Default::default()
        }))
        .await
        .unwrap();
        tokio::time::timeout(Duration::from_secs(2), async {
            while registry.get(&prefill_id).is_none() {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("prefill should register");

        // Second worker fails initial introspection and sits unresolved.
        tx.send(DiscoveryEvent::Added(WorkerSpec {
            id: decode_id.clone(),
            url: decode_url,
            mode: WorkerMode::Plain,
            model_ids: Vec::new(),
            ..Default::default()
        }))
        .await
        .unwrap();
        tokio::time::timeout(Duration::from_secs(2), async {
            while registry
                .get(&decode_id)
                .is_none_or(|w| !w.model_ids.is_empty())
            {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("warming worker should register unresolved");

        // Now /server_info answers with an incompatible mooncake decode role.
        ready.store(true, Ordering::SeqCst);
        tokio::time::timeout(Duration::from_secs(2), async {
            while ready_hits.load(Ordering::SeqCst) < 1 {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("reconcile should re-introspect the warming worker");

        // Dropping tx lets the manager loop exit and drain the in-flight
        // reconcile registration deterministically before we inspect the pool.
        drop(tx);
        manager_handle.await.unwrap();

        let model = ModelId("m".into());
        assert_eq!(registry.workers_for(&model).len(), 1);
        assert_eq!(
            registry.workers_for_mode(&model, WorkerMode::Prefill).len(),
            1
        );
        assert!(
            registry
                .workers_for_mode(&model, WorkerMode::Decode)
                .is_empty(),
            "incompatible decode discovered on reconcile must never join the model pool"
        );
    }

    /// Concurrent discovery of incompatible Prefill (`nixl`) and Decode
    /// (`mooncake`) workers must never leave both backends in the same model
    /// pool.
    #[tokio::test]
    async fn manager_concurrent_incompatible_pd_registrations_keep_single_backend() {
        let mut specs = Vec::new();
        let mut _shutdowns = Vec::new();
        for i in 0..8 {
            let (p_url, p_sd) = spawn_fake_server_info_worker(json!({
                "served_model_name": "m",
                "disaggregation_mode": "prefill",
                "disaggregation_bootstrap_port": 8998,
                "disaggregation_transfer_backend": "nixl",
            }))
            .await;
            let (d_url, d_sd) = spawn_fake_server_info_worker(json!({
                "served_model_name": "m",
                "disaggregation_mode": "decode",
                "disaggregation_transfer_backend": "mooncake",
            }))
            .await;
            _shutdowns.push(p_sd);
            _shutdowns.push(d_sd);
            specs.push(WorkerSpec {
                id: WorkerId(format!("p-{i}")),
                url: p_url,
                mode: WorkerMode::Plain,
                model_ids: Vec::new(),
                ..Default::default()
            });
            specs.push(WorkerSpec {
                id: WorkerId(format!("d-{i}")),
                url: d_url,
                mode: WorkerMode::Plain,
                model_ids: Vec::new(),
                ..Default::default()
            });
        }

        let registry = Arc::new(WorkerRegistry::default());
        let (tx, rx) = mpsc::channel::<DiscoveryEvent>(32);
        let manager_handle = tokio::spawn(run_with_introspector(
            rx,
            registry.clone(),
            None,
            None,
            None,
            fast_introspector(),
        ));
        for spec in specs {
            tx.send(DiscoveryEvent::Added(spec)).await.unwrap();
        }
        drop(tx);
        manager_handle.await.unwrap();

        let model = ModelId("m".into());
        let prefills = registry.workers_for_mode(&model, WorkerMode::Prefill).len();
        let decodes = registry.workers_for_mode(&model, WorkerMode::Decode).len();
        assert!(
            prefills == 0 || decodes == 0,
            "concurrent incompatible PD registrations must not mix backends: prefills={prefills}, decodes={decodes}"
        );
        assert!(
            prefills + decodes >= 1,
            "at least one worker must succeed when racing from an empty pool"
        );
    }

    /// Matching PD transfer backends (including surrounding whitespace) are
    /// admitted in both roles.
    #[tokio::test]
    async fn manager_admits_matching_pd_transfer_backends_with_whitespace_trimming() {
        let (p1_url, _s1) = spawn_fake_server_info_worker(json!({
            "served_model_name": "m",
            "disaggregation_mode": "prefill",
            "disaggregation_bootstrap_port": 8998,
            "disaggregation_transfer_backend": "nixl",
        }))
        .await;
        let (d1_url, _s2) = spawn_fake_server_info_worker(json!({
            "served_model_name": "m",
            "disaggregation_mode": "decode",
            "disaggregation_transfer_backend": "  nixl  ",
        }))
        .await;
        let (p2_url, _s3) = spawn_fake_server_info_worker(json!({
            "served_model_name": "m",
            "disaggregation_mode": "prefill",
            "disaggregation_bootstrap_port": 8999,
            "disaggregation_transfer_backend": "nixl",
        }))
        .await;

        let registry = Arc::new(WorkerRegistry::default());
        let (tx, rx) = mpsc::channel::<DiscoveryEvent>(8);
        let manager_handle = tokio::spawn(run_with_introspector(
            rx,
            registry.clone(),
            None,
            None,
            None,
            fast_introspector(),
        ));
        for (id, url) in [("p1", p1_url), ("d1", d1_url), ("p2", p2_url)] {
            tx.send(DiscoveryEvent::Added(WorkerSpec {
                id: WorkerId(id.into()),
                url,
                mode: WorkerMode::Plain,
                model_ids: Vec::new(),
                ..Default::default()
            }))
            .await
            .unwrap();
        }
        drop(tx);
        manager_handle.await.unwrap();

        let model = ModelId("m".into());
        assert_eq!(
            registry.workers_for_mode(&model, WorkerMode::Prefill).len(),
            2
        );
        assert_eq!(
            registry.workers_for_mode(&model, WorkerMode::Decode).len(),
            1
        );
    }

    /// Backward compatibility: missing, `null`, empty, or whitespace-only
    /// `disaggregation_transfer_backend` is treated as unknown and never
    /// rejected against either explicit or unknown peers.
    #[tokio::test]
    async fn manager_admits_pd_workers_when_transfer_backend_missing_null_or_empty() {
        let cases = [
            (
                json!({"served_model_name": "m", "disaggregation_mode": "prefill", "disaggregation_bootstrap_port": 8998, "disaggregation_transfer_backend": "nixl"}),
                json!({"served_model_name": "m", "disaggregation_mode": "decode"}),
            ),
            (
                json!({"served_model_name": "m", "disaggregation_mode": "prefill", "disaggregation_bootstrap_port": 8998, "disaggregation_transfer_backend": null}),
                json!({"served_model_name": "m", "disaggregation_mode": "decode", "disaggregation_transfer_backend": "mooncake"}),
            ),
            (
                json!({"served_model_name": "m", "disaggregation_mode": "prefill", "disaggregation_bootstrap_port": 8998, "disaggregation_transfer_backend": ""}),
                json!({"served_model_name": "m", "disaggregation_mode": "decode", "disaggregation_transfer_backend": "   "}),
            ),
            (
                json!({"served_model_name": "m", "disaggregation_mode": "prefill", "disaggregation_bootstrap_port": 8998}),
                json!({"served_model_name": "m", "disaggregation_mode": "decode"}),
            ),
        ];

        for (idx, (p_body, d_body)) in cases.into_iter().enumerate() {
            let (p_url, _sp) = spawn_fake_server_info_worker(p_body).await;
            let (d_url, _sd) = spawn_fake_server_info_worker(d_body).await;

            let registry = Arc::new(WorkerRegistry::default());
            let (tx, rx) = mpsc::channel::<DiscoveryEvent>(8);
            let manager_handle = tokio::spawn(run_with_introspector(
                rx,
                registry.clone(),
                None,
                None,
                None,
                fast_introspector(),
            ));
            for (id, url) in [("p", p_url), ("d", d_url)] {
                tx.send(DiscoveryEvent::Added(WorkerSpec {
                    id: WorkerId(id.into()),
                    url,
                    mode: WorkerMode::Plain,
                    model_ids: Vec::new(),
                    ..Default::default()
                }))
                .await
                .unwrap();
            }
            drop(tx);
            manager_handle.await.unwrap();

            let model = ModelId("m".into());
            assert_eq!(
                registry.workers_for_mode(&model, WorkerMode::Prefill).len(),
                1,
                "case {idx}: prefill must be admitted"
            );
            assert_eq!(
                registry.workers_for_mode(&model, WorkerMode::Decode).len(),
                1,
                "case {idx}: decode must be admitted"
            );
        }
    }

    /// Plain (non-PD) workers report `ServerArgs.disaggregation_transfer_backend`
    /// in `/server_info` too; differing values must never block plain pools.
    #[tokio::test]
    async fn manager_does_not_reject_plain_workers_with_different_transfer_backends() {
        let (w1_url, _s1) = spawn_fake_server_info_worker(json!({
            "served_model_name": "m",
            "disaggregation_mode": "null",
            "disaggregation_transfer_backend": "nixl",
        }))
        .await;
        let (w2_url, _s2) = spawn_fake_server_info_worker(json!({
            "served_model_name": "m",
            "disaggregation_mode": "null",
            "disaggregation_transfer_backend": "mooncake",
        }))
        .await;

        let registry = Arc::new(WorkerRegistry::default());
        let (tx, rx) = mpsc::channel::<DiscoveryEvent>(8);
        let manager_handle = tokio::spawn(run_with_introspector(
            rx,
            registry.clone(),
            None,
            None,
            None,
            fast_introspector(),
        ));
        for (id, url) in [("w1", w1_url), ("w2", w2_url)] {
            tx.send(DiscoveryEvent::Added(WorkerSpec {
                id: WorkerId(id.into()),
                url,
                mode: WorkerMode::Plain,
                model_ids: Vec::new(),
                ..Default::default()
            }))
            .await
            .unwrap();
        }
        drop(tx);
        manager_handle.await.unwrap();

        assert_eq!(
            registry
                .workers_for_mode(&ModelId("m".into()), WorkerMode::Plain)
                .len(),
            2
        );
    }

    /// Distinct PD `version_group`s never exchange KV with each other, so a
    /// rollout migrating backends across groups is allowed.
    #[tokio::test]
    async fn manager_allows_different_pd_transfer_backends_in_distinct_version_groups() {
        let (p_v1_url, _s1) = spawn_fake_server_info_worker(json!({
            "served_model_name": "m",
            "disaggregation_mode": "prefill",
            "disaggregation_bootstrap_port": 8998,
            "disaggregation_transfer_backend": "mooncake",
        }))
        .await;
        let (d_v1_url, _s2) = spawn_fake_server_info_worker(json!({
            "served_model_name": "m",
            "disaggregation_mode": "decode",
            "disaggregation_transfer_backend": "mooncake",
        }))
        .await;
        let (p_v2_url, _s3) = spawn_fake_server_info_worker(json!({
            "served_model_name": "m",
            "disaggregation_mode": "prefill",
            "disaggregation_bootstrap_port": 8998,
            "disaggregation_transfer_backend": "nixl",
        }))
        .await;
        let (d_v2_url, _s4) = spawn_fake_server_info_worker(json!({
            "served_model_name": "m",
            "disaggregation_mode": "decode",
            "disaggregation_transfer_backend": "nixl",
        }))
        .await;

        let registry = Arc::new(WorkerRegistry::default());
        let (tx, rx) = mpsc::channel::<DiscoveryEvent>(8);
        let manager_handle = tokio::spawn(run_with_introspector(
            rx,
            registry.clone(),
            None,
            None,
            None,
            fast_introspector(),
        ));
        for (id, url, group) in [
            ("p-v1", p_v1_url, "v1"),
            ("d-v1", d_v1_url, "v1"),
            ("p-v2", p_v2_url, "v2"),
            ("d-v2", d_v2_url, "v2"),
        ] {
            tx.send(DiscoveryEvent::Added(WorkerSpec {
                id: WorkerId(id.into()),
                url,
                mode: WorkerMode::Plain,
                model_ids: Vec::new(),
                version_group: Some(group.into()),
                ..Default::default()
            }))
            .await
            .unwrap();
        }
        drop(tx);
        manager_handle.await.unwrap();

        let model = ModelId("m".into());
        assert_eq!(
            registry.workers_for_mode(&model, WorkerMode::Prefill).len(),
            2
        );
        assert_eq!(
            registry.workers_for_mode(&model, WorkerMode::Decode).len(),
            2
        );
    }

    /// A decode worker whose `/model_info` succeeded on initial registration
    /// while `/server_info` failed joins the pool with an unknown backend
    /// (`server_info_missing = true`). When reconcile later fetches
    /// `/server_info` and confirms an incompatible backend, the manager must
    /// evict the worker from the registry and sidecars so it does not remain
    /// routable.
    #[tokio::test]
    async fn manager_evicts_pooled_incompatible_decode_when_server_info_recovers_on_reconcile() {
        use axum::http::StatusCode;
        use axum::response::IntoResponse;
        use std::sync::atomic::{AtomicBool, Ordering};

        let (prefill_url, _p_shutdown) = spawn_fake_server_info_worker(json!({
            "served_model_name": "m",
            "disaggregation_mode": "prefill",
            "disaggregation_bootstrap_port": 8998,
            "disaggregation_transfer_backend": "nixl",
            "kv_events": {
                "publisher": "zmq",
                "endpoint_host": "127.0.0.1",
                "endpoint_port_base": 60200,
                "topic": "",
                "block_size": 64,
                "dp_size": 1,
            }
        }))
        .await;

        let ready = Arc::new(AtomicBool::new(false));
        let ready_h = ready.clone();
        let (decode_url, _d_shutdown) = serve(
            Router::new()
                .route(
                    "/model_info",
                    get(|| async { Json(json!({"served_model_name": "m"})) }),
                )
                .route(
                    "/server_info",
                    get(move || {
                        let ready = ready_h.clone();
                        async move {
                            if ready.load(Ordering::SeqCst) {
                                Json(json!({
                                    "served_model_name": "m",
                                    "disaggregation_mode": "decode",
                                    "disaggregation_transfer_backend": "mooncake",
                                }))
                                .into_response()
                            } else {
                                StatusCode::SERVICE_UNAVAILABLE.into_response()
                            }
                        }
                    }),
                ),
        )
        .await;

        let registry = Arc::new(WorkerRegistry::default());
        let kv_index = KvEventIndex::new();
        let router_inflight_load = RouterInflightLoadRegistry::with_defaults();
        let (tx, rx) = mpsc::channel::<DiscoveryEvent>(8);
        let manager_handle = tokio::spawn(run_with_introspector_and_reconcile(
            rx,
            registry.clone(),
            None,
            Some(kv_index.clone()),
            Some(Arc::clone(&router_inflight_load)),
            fast_introspector(),
            Duration::from_millis(80),
        ));

        let prefill_id = WorkerId("p-nixl".into());
        let decode_id = WorkerId("d-model-first-mooncake".into());
        tx.send(DiscoveryEvent::Added(WorkerSpec {
            id: prefill_id.clone(),
            url: prefill_url,
            mode: WorkerMode::Prefill,
            model_ids: Vec::new(),
            ..Default::default()
        }))
        .await
        .unwrap();
        tokio::time::timeout(Duration::from_secs(3), async {
            while registry.get(&prefill_id).is_none() || kv_index.known_worker_count() != 1 {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("prefill should register");

        // Decode gets model from /model_info while /server_info returns 503.
        tx.send(DiscoveryEvent::Added(WorkerSpec {
            id: decode_id.clone(),
            url: decode_url,
            mode: WorkerMode::Decode,
            model_ids: Vec::new(),
            ..Default::default()
        }))
        .await
        .unwrap();
        let model = ModelId("m".into());
        tokio::time::timeout(Duration::from_secs(3), async {
            while registry.workers_for_mode(&model, WorkerMode::Decode).len() != 1 {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("decode should initially join pool with missing /server_info");
        assert!(registry.get(&decode_id).unwrap().server_info_missing());
        let _inflight_guard = router_inflight_load.register(decode_id.clone(), "test://", 10, 1);
        assert!(router_inflight_load.is_known(&decode_id));

        // /server_info recovers and reveals incompatible mooncake backend -> reconcile evicts it.
        ready.store(true, Ordering::SeqCst);
        tokio::time::timeout(Duration::from_secs(3), async {
            while registry.get(&decode_id).is_some() || router_inflight_load.is_known(&decode_id) {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("reconcile should evict pooled decode once incompatible backend is confirmed");

        drop(tx);
        manager_handle.await.unwrap();

        assert!(registry.get(&prefill_id).is_some());
        assert!(registry.get(&decode_id).is_none());
        assert!(!router_inflight_load.is_known(&decode_id));
        assert_eq!(
            registry.workers_for_mode(&model, WorkerMode::Prefill).len(),
            1
        );
        assert!(registry
            .workers_for_mode(&model, WorkerMode::Decode)
            .is_empty());
        assert_eq!(kv_index.known_worker_count(), 1);
        kv_index.shutdown().await;
    }

    /// A discovery-classified prefill without a bootstrap port that already
    /// reported its transfer backend (`nixl`) must retain that backend across a
    /// transiently failed port-retry `/server_info` fetch so an incompatible
    /// decode cannot sneak into the pool during the outage.
    #[tokio::test]
    async fn manager_preserves_known_transfer_backend_across_failed_port_retry() {
        use axum::http::StatusCode;
        use axum::response::IntoResponse;
        use std::sync::atomic::{AtomicBool, Ordering};

        let fail_server_info = Arc::new(AtomicBool::new(false));
        let fail_h = fail_server_info.clone();
        let (prefill_url, _p_shutdown) = serve(
            Router::new()
                .route(
                    "/model_info",
                    get(|| async { Json(json!({"served_model_name": "m"})) }),
                )
                .route(
                    "/server_info",
                    get(move || {
                        let fail = fail_h.clone();
                        async move {
                            if fail.load(Ordering::SeqCst) {
                                StatusCode::SERVICE_UNAVAILABLE.into_response()
                            } else {
                                Json(json!({
                                    "served_model_name": "m",
                                    "disaggregation_mode": "prefill",
                                    "disaggregation_transfer_backend": "nixl",
                                }))
                                .into_response()
                            }
                        }
                    }),
                ),
        )
        .await;
        let (decode_url, _d_shutdown) = spawn_fake_server_info_worker(json!({
            "served_model_name": "m",
            "disaggregation_mode": "decode",
            "disaggregation_transfer_backend": "mooncake",
        }))
        .await;

        let registry = Arc::new(WorkerRegistry::default());
        let (tx, rx) = mpsc::channel::<DiscoveryEvent>(8);
        let manager_handle = tokio::spawn(run_with_introspector_and_reconcile(
            rx,
            registry.clone(),
            None,
            None,
            None,
            fast_introspector(),
            Duration::from_millis(80),
        ));

        let prefill_id = WorkerId("p-portless-nixl".into());
        let decode_id = WorkerId("d-mooncake".into());
        tx.send(DiscoveryEvent::Added(WorkerSpec {
            id: prefill_id.clone(),
            url: prefill_url,
            mode: WorkerMode::Prefill,
            model_ids: Vec::new(),
            ..Default::default()
        }))
        .await
        .unwrap();
        tokio::time::timeout(Duration::from_secs(3), async {
            while !registry.get(&prefill_id).is_some_and(|w| {
                w.disaggregation_transfer_backend() == Some("nixl")
                    && w.bootstrap_port().is_none()
                    && !w.server_info_missing()
            }) {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("portless prefill should register with nixl backend");

        // Trigger a failed port retry and wait for its upsert to land.
        fail_server_info.store(true, Ordering::SeqCst);
        tokio::time::timeout(Duration::from_secs(3), async {
            while !registry
                .get(&prefill_id)
                .is_some_and(|w| w.server_info_missing())
            {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("failed port retry should update prefill with server_info_missing=true");
        assert_eq!(
            registry
                .get(&prefill_id)
                .unwrap()
                .disaggregation_transfer_backend(),
            Some("nixl"),
            "failed port retry must not erase the previously known transfer backend"
        );

        // An incompatible mooncake decode arriving during the outage must still be rejected.
        tx.send(DiscoveryEvent::Added(WorkerSpec {
            id: decode_id.clone(),
            url: decode_url,
            mode: WorkerMode::Decode,
            model_ids: Vec::new(),
            ..Default::default()
        }))
        .await
        .unwrap();
        drop(tx);
        manager_handle.await.unwrap();

        let model = ModelId("m".into());
        assert_eq!(
            registry
                .get(&prefill_id)
                .unwrap()
                .disaggregation_transfer_backend(),
            Some("nixl")
        );
        assert!(registry.get(&decode_id).is_none());
        assert_eq!(
            registry.workers_for_mode(&model, WorkerMode::Prefill).len(),
            1
        );
        assert!(registry
            .workers_for_mode(&model, WorkerMode::Decode)
            .is_empty());
    }
}
