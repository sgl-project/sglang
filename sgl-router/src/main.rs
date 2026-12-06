// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

use anyhow::{ensure, Context, Result};
use axum_server::tls_rustls::RustlsConfig;
use sgl_kv_indexer::{GrpcPrefixIndex, PrefixIndex, PrefixIndexConfig};
use sgl_router::{
    config::{
        CachePrefixProvider, ChatRoutingKind, Cli, Config, DiscoveryBackend,
        KvIndexerEndpointConfig, LogFormat, PolicyKind,
    },
    discovery::{spawn_discovery, ModelId},
    policies::{factory::build_registry as build_policy_registry, PolicyRegistry},
    policies_reorg::factory::build_resolver as build_reorg_resolver,
    proxy::Proxy,
    server::{
        app::build_router,
        app_context::{AppContext, ChatRouting},
        shutdown::drain_for_termination,
    },
    state::{
        kv_events::{BlockSizeOracle, BootstrapTracker, KvEventIndex, RadixTreePrefixProvider},
        load_monitor::router_inflight_load::{
            spawn_janitor, JanitorHandle, RouterInflightLoadRegistry, SystemTimeClock,
        },
    },
    tokenizer::TokenizerRegistry,
    workers::{
        control::{ExternalWorkerSource, WorkerControlService},
        introspect::worker_client_with_tls,
        manager, WorkerRegistry,
    },
};
use std::{
    sync::Arc,
    time::{Duration, Instant},
};
use tokio::{
    net::TcpListener,
    signal::unix::{signal, Signal, SignalKind},
    sync::{oneshot, watch},
};
use tokio_util::sync::CancellationToken;

const DRAIN_HEARTBEAT_INTERVAL: Duration = Duration::from_secs(5);
/// Heartbeat escalates INFO -> WARN here: earlier is a routine rollout draining
/// a long response; later the pod risks SIGKILL with work still open.
const DRAIN_WARN_AFTER: Duration = Duration::from_secs(30);

// Main components started by this binary:
// - Engine monitor (`KvEventIndex`): receives load statistics over ZMQ and, without a
//   remote KV indexer, KV events to maintain a local radix tree. Remote prefix lookups
//   use `GrpcPrefixIndex` over gRPC.
// - Engine discovery (`spawn_discovery`): watches Kubernetes pods or loads static URLs,
//   sending `DiscoveryEvent`s to `manager::run_with_config` to update `WorkerRegistry`.
// - HTTP server (`axum::serve`): serves OpenAI APIs, health/readiness, and metrics
//   through routes built by `build_router`, sharing state via `AppContext`.
#[tokio::main]
async fn main() -> Result<()> {
    // Resolve CLI configuration and set up startup logging.
    let cli = Cli::try_parse_rejecting_gateway_flags(std::env::args_os())
        .unwrap_or_else(|error| error.exit());
    let routing = cli.routing.chat_routing;
    init_tracing(&cli.server.log_level, cli.server.log_format)?;
    #[cfg(feature = "fips")]
    install_fips_crypto_provider()?;
    let config = cli
        .into_config()
        .context("resolve configuration from CLI flags")?;

    // Load certificate material before discovery or readiness can expose a
    // listener that is configured for HTTPS but cannot serve it.
    let inbound_tls = match &config.server.inbound_tls {
        Some(tls) => Some(
            RustlsConfig::from_pem_file(&tls.cert_path, &tls.key_path)
                .await
                .context("load router HTTPS certificate and key")?,
        ),
        None => None,
    };
    let worker_http_client = worker_client_with_tls(
        Duration::from_secs(2),
        config.server.worker_auth.clone(),
        &config.server.worker_tls,
    )
    .context("build worker HTTP client")?;

    // Buffer termination signals before tokenizer loading or discovery can block startup.
    let (sigterm, sigint) = install_signal_handlers()?;
    log_startup(&config);

    // Load tokenizers used to prepare requests for routing.
    let tokenizers =
        Arc::new(TokenizerRegistry::load_from_config(&config).context("load tokenizers")?);

    // (Optional) Create a gRPC client only when routing uses an external KV indexer.
    let external_kv_indexer_client = create_external_kv_indexer_client(&config)?;

    // Monitor engine-reported KV-cache events and load statistics for routing.
    let engine_state = start_engine_state_monitor(
        &config,
        external_kv_indexer_client.is_some(),
        worker_http_client.clone(),
    );

    // Build the policies that choose which workers receive each request.
    let (routing_policies, chat_routing, reorg_cleanup) = match routing {
        ChatRoutingKind::Legacy => {
            tracing::warn!(
                "--chat-routing legacy keeps the pre-bucket routing path, which a later \
                 release removes; omit the flag to use the default routing"
            );
            (
                Arc::new(
                    build_policy_registry(
                        &config,
                        engine_state.tree(),
                        engine_state.block_size_oracle(),
                    )
                    .context("build policy registry")?,
                ),
                ChatRouting::Legacy,
                None,
            )
        }
        ChatRoutingKind::Reorg => {
            let (resolver, cleanup) = build_reorg_resolver(
                &config.model,
                &engine_state,
                external_kv_indexer_client.clone(),
            )
            .context("build reorg policies")?;
            (
                Arc::new(PolicyRegistry::default()),
                ChatRouting::Reorg([(ModelId(config.model.id.clone()), resolver)].into()),
                cleanup,
            )
        }
    };

    // Ask the built policies, so any term or filter that reads the prompt is covered.
    ensure!(
        config.model.tokenizer_path.is_some()
            || !chat_routing.needs_request_tokens(&routing_policies),
        "--no-tokenizer is incompatible with cache-aware routing and prefix-cache terms or filters"
    );

    // Track this router's local view of in-flight requests.
    let (local_inflight_requests, inflight_cleanup) = start_local_inflight_tracker(&config);

    // Started before worker discovery so the peer set is populated early. The
    // registry's `synced` flag separates "not delivered yet" from "no siblings".
    start_peer_watch(&config, &engine_state).await;

    // Discovery feeds worker changes to the manager, which maintains this routing catalog.
    let worker_registry = Arc::new(WorkerRegistry::default());
    let (worker_events, discovery_handle) =
        spawn_discovery(&config).await.context("spawn discovery")?;
    let external_source = match &config.discovery {
        DiscoveryBackend::K8s(_) => ExternalWorkerSource::Kubernetes,
        DiscoveryBackend::StaticUrls(_) => ExternalWorkerSource::Static,
    };
    let (worker_control, control_rx) =
        WorkerControlService::new(Arc::clone(&worker_registry), external_source);

    // Share routing dependencies with HTTP handlers and mark startup complete.
    let mut app_context = build_app_context(
        &config,
        tokenizers,
        Arc::clone(&worker_registry),
        routing_policies,
        Arc::clone(&local_inflight_requests),
        &engine_state,
        external_kv_indexer_client,
    )?;
    app_context.chat_routing = chat_routing;
    app_context.worker_control = Some(Arc::clone(&worker_control));
    let worker_manager_handle = tokio::spawn(manager::run_with_config_and_control_with_client(
        worker_events,
        control_rx,
        worker_control,
        Some(Arc::new(config.clone())),
        Some(Arc::clone(&engine_state)),
        Some(local_inflight_requests),
        Some(Arc::clone(&app_context.metrics)),
        worker_http_client,
    ));
    let app_context = Arc::new(app_context);
    app_context.mark_ready();

    // Serve HTTP requests until shutdown, allowing in-flight requests to finish.
    let listen_addr = format!("{}:{}", config.server.host, config.server.port);
    let listener = TcpListener::bind(&listen_addr)
        .await
        .with_context(|| format!("bind {listen_addr}"))?;
    let scheme = if inbound_tls.is_some() {
        "https"
    } else {
        "http"
    };
    tracing::info!(scheme, "listening on {listen_addr}");
    let grpc_listener = match config.server.grpc_port {
        Some(port) => {
            let grpc_addr = format!("{}:{port}", config.server.host);
            let listener = TcpListener::bind(&grpc_addr)
                .await
                .with_context(|| format!("bind {grpc_addr}"))?;
            tracing::info!("serving native gRPC on {grpc_addr}");
            Some(listener)
        }
        None => None,
    };
    let outcome = serve(
        listener,
        grpc_listener,
        inbound_tls,
        app_context,
        sigterm,
        sigint,
    )
    .await;

    // Stop background tasks once the HTTP server has finished draining.
    discovery_handle.abort();
    worker_manager_handle.abort();
    inflight_cleanup.shutdown().await;
    if let Some(cleanup) = reorg_cleanup {
        cleanup.shutdown().await;
    }
    log_shutdown(&outcome.result, outcome.inflight_drain_secs);
    outcome.result
}

// Respect RUST_LOG and tolerate an already-installed subscriber.
fn init_tracing(default_level: &str, format: LogFormat) -> Result<()> {
    let filter = tracing_subscriber::EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new(default_level));
    let install_result = match format {
        LogFormat::Json => tracing_subscriber::fmt()
            .with_env_filter(filter)
            .with_target(true)
            .json()
            .try_init(),
        LogFormat::Text => tracing_subscriber::fmt()
            .with_env_filter(filter)
            .with_target(true)
            .try_init(),
    };
    if let Err(e) = install_result {
        tracing::debug!(
            default_level = %default_level,
            ?format,
            error = %e,
            "tracing subscriber already installed; continuing"
        );
    }
    Ok(())
}

/// Make aws-lc-rs's FIPS module the process-wide rustls provider before any TLS
/// client is built (reqwest and kube take the installed default), and refuse to
/// start unless the module runs in FIPS mode.
#[cfg(feature = "fips")]
fn install_fips_crypto_provider() -> Result<()> {
    rustls::crypto::default_fips_provider()
        .install_default()
        .map_err(|_| {
            anyhow::anyhow!("a rustls crypto provider was installed before the FIPS one")
        })?;
    aws_lc_rs::try_fips_mode()
        .map_err(|e| anyhow::anyhow!("aws-lc-rs is not in FIPS mode: {e}"))?;
    ensure!(
        rustls::crypto::CryptoProvider::get_default().is_some_and(|provider| provider.fips()),
        "the installed rustls crypto provider is not FIPS-approved"
    );
    tracing::info!("FIPS mode: aws-lc-rs FIPS module is the rustls crypto provider");
    Ok(())
}

fn install_signal_handlers() -> Result<(Signal, Signal)> {
    let sigterm = signal(SignalKind::terminate()).context("install SIGTERM handler")?;
    let sigint = signal(SignalKind::interrupt()).context("install SIGINT handler")?;
    Ok((sigterm, sigint))
}

fn log_startup(config: &Config) {
    // Resolve (and log, or warn about) SGLANG_ROUTER_MAX_BODY_BYTES with the
    // rest of the startup configuration, not when the router is first built.
    sgl_router::server::routes::chat::max_chat_body_bytes();
    if let Some(advisory) = sgl_router::config::shutdown_drain_advisory(
        config.server.shutdown_drain_secs,
        config.server.termination_grace_secs,
    ) {
        tracing::warn!(
            shutdown_drain_secs = advisory.shutdown_drain_secs,
            termination_grace_secs = advisory.termination_grace_secs,
            grace_declared = advisory.grace_declared,
            "shutdown drain leaves no room under terminationGracePeriodSeconds for the \
             in-flight drain that follows it; raise the grace period to at least the drain \
             plus in-flight request time, or lower the drain. If the grace period is already \
             higher, declare it with --termination-grace-secs",
        );
    }

    tracing::info!(
        configured_decode_policy = ?config.model.decode_policy,
        "sgl-router {} starting on {}:{}",
        env!("CARGO_PKG_VERSION"),
        config.server.host,
        config.server.port
    );
}

fn create_external_kv_indexer_client(config: &Config) -> Result<Option<Arc<dyn PrefixIndex>>> {
    let endpoint = config
        .model
        .cache_aware
        .as_ref()
        .filter(|cache| {
            config.model.policy == PolicyKind::CacheAware
                && cache.prefix_provider == CachePrefixProvider::Indexer
        })
        .and_then(|cache| cache.kv_indexer_endpoint.as_ref());
    endpoint
        .map(|endpoint| {
            GrpcPrefixIndex::new(prefix_index_config(endpoint))
                .map(|index| Arc::new(index) as Arc<dyn PrefixIndex>)
                .context("configure KV Indexer client")
        })
        .transpose()
}

fn prefix_index_config(indexer: &KvIndexerEndpointConfig) -> PrefixIndexConfig {
    PrefixIndexConfig {
        endpoint: indexer.url.clone(),
        query_deadline: Duration::from_millis(indexer.query_timeout_ms),
        max_inflight: indexer.query_max_inflight,
    }
}

fn start_engine_state_monitor(
    config: &Config,
    use_external_indexer: bool,
    http: reqwest::Client,
) -> Arc<KvEventIndex> {
    if use_external_indexer {
        // External indexing still needs worker hash metadata and engine load, but no local KV tree.
        return KvEventIndex::new_metadata_only_with_http_and_oracle(http, BlockSizeOracle::new());
    }
    // Only a peer selector enables bootstrap; without one the tracker is
    // pre-settled and `/readyz` never waits on it.
    let bootstrap = Arc::new(
        match (&config.model.cache_aware, config.discovery.peer_selector()) {
            (Some(cache), Some(_)) => BootstrapTracker::new_with_opts(
                Duration::from_millis(cache.bootstrap_timeout_ms),
                Duration::from_millis(cache.bootstrap_fetch_timeout_cap_ms),
                cache.bootstrap_seed_required,
            ),
            _ => BootstrapTracker::disabled(),
        },
    );
    KvEventIndex::new_with_bootstrap(http, BlockSizeOracle::new(), bootstrap)
}

fn start_local_inflight_tracker(
    config: &Config,
) -> (Arc<RouterInflightLoadRegistry>, JanitorHandle) {
    let timeout_secs = config.router_inflight_load.stale_request_timeout_secs;
    let local_inflight_requests = RouterInflightLoadRegistry::new(
        Arc::new(SystemTimeClock),
        Duration::from_secs(timeout_secs),
    );
    // Reap stale requests at one tenth of their timeout, bounded to 1–60 seconds.
    let sweep_interval = Duration::from_secs((timeout_secs / 10).clamp(1, 60));
    let inflight_cleanup = spawn_janitor(Arc::clone(&local_inflight_requests), sweep_interval);
    (local_inflight_requests, inflight_cleanup)
}

/// Watch the EndpointSlices of this router's own Service to keep the peer
/// registry current.
///
/// A no-op unless a peer selector is set and this router maintains its own tree
/// (no external Indexer). The CLI already rejects that combination; this keeps
/// the invariant local.
async fn start_peer_watch(config: &Config, engine_state: &Arc<KvEventIndex>) {
    let DiscoveryBackend::K8s(k8s) = &config.discovery else {
        return;
    };
    let Some(selector) = k8s.peer_selector.as_ref() else {
        return;
    };
    if engine_state.snapshot_source().is_none() {
        return;
    }
    let family = sgl_router::discovery::k8s::peer_address_family(&config.server.host);
    // Non-fatal: routing does not depend on peer discovery.
    if let Err(e) = sgl_router::discovery::k8s::spawn_peer_watch(
        k8s.namespace.clone(),
        selector.clone(),
        engine_state.peers(),
        family,
        i32::from(config.server.port),
    )
    .await
    {
        // Only client construction fails here; RBAC is not checked until the
        // watch's first LIST, and a denial there is logged by the watch itself.
        tracing::error!(
            error = %e,
            "kv-bootstrap: peer watch failed to start (no usable Kubernetes client \
             config); the peer set stays unsynced",
        );
    }
}

fn build_app_context(
    config: &Config,
    tokenizers: Arc<TokenizerRegistry>,
    worker_registry: Arc<WorkerRegistry>,
    routing_policies: Arc<PolicyRegistry>,
    local_inflight_requests: Arc<RouterInflightLoadRegistry>,
    engine_state: &Arc<KvEventIndex>,
    external_kv_indexer_client: Option<Arc<dyn PrefixIndex>>,
) -> Result<AppContext> {
    let block_size_oracle = engine_state.block_size_oracle();
    let proxy = Arc::new(
        Proxy::new_with_worker_tls(
            Duration::from_secs(config.proxy.request_timeout_secs),
            &config.server.worker_tls,
        )
        .context("build proxy client")?
        .with_stream_idle_timeout(Duration::from_secs(config.proxy.stream_idle_timeout_secs)),
    );

    let mut app_context = AppContext::with_router_inflight_load(
        config.clone(),
        tokenizers,
        proxy,
        worker_registry,
        routing_policies,
        local_inflight_requests,
    );
    // An external indexer leaves the local tree empty.
    app_context.dp_rank_prefix_provider = (config.model.dp_aware
        && external_kv_indexer_client.is_none())
    .then(|| RadixTreePrefixProvider::new(engine_state.tree(), Arc::clone(&block_size_oracle)));
    app_context.prefix_index = external_kv_indexer_client;
    app_context.radix_tree_prefix_provider = (config.model.policy == PolicyKind::CacheAware
        && config
            .model
            .cache_aware
            .as_ref()
            .is_some_and(|cache| cache.prefix_provider == CachePrefixProvider::RadixTree))
    .then(|| {
        let provider =
            RadixTreePrefixProvider::new(engine_state.tree(), Arc::clone(&block_size_oracle));
        match config
            .model
            .cache_aware
            .as_ref()
            .and_then(|cache| cache.pending_prefix_consult_below)
        {
            Some(below) => provider.with_pending_consult_below(below),
            None => provider,
        }
    });
    if let Some(cache) = config.model.cache_aware.as_ref() {
        let ttl = Duration::from_millis(cache.pending_prefix_ttl_ms);
        engine_state.tree().pending().enable(ttl);
        engine_state
            .tree()
            .pending()
            .set_max_followers(cache.pending_prefix_max_followers);
        if cache.media_affinity_ttl_ms > 0 {
            let ttl = Duration::from_millis(cache.media_affinity_ttl_ms);
            let tree = engine_state.tree();
            tree.media().enable(ttl);
            tree.media_ranks().enable(ttl);
            let ids = app_context
                .preprocessor
                .tokenizers()
                .media_token_ids()
                .to_vec();
            if ids.is_empty() {
                tracing::warn!(
                    "--cache-media-affinity-ttl-ms is set but the tokenizer declares no image \
                     placeholder token; media affinity stays inactive"
                );
            }
            tree.set_media_tokens(ids);
        }
    }
    app_context.block_size_oracle = block_size_oracle;
    app_context.engine_reported_load = engine_state.engine_reported_load();
    app_context.kv_metrics = engine_state.metrics_source();
    app_context.kv_index = engine_state.snapshot_source();
    Ok(app_context)
}

/// How serving ended; `inflight_drain_secs` is `None` when the server stopped
/// without ever reaching the in-flight drain.
struct ServeOutcome {
    result: Result<()>,
    inflight_drain_secs: Option<u64>,
}

/// Serve HTTP either in cleartext (retaining Axum's current h2c behavior) or
/// with TLS. The TLS branch uses an indefinite graceful drain, matching Axum's
/// existing drain semantics for long-lived inference streams.
async fn serve_http<S>(
    listener: TcpListener,
    app: axum::Router,
    tls: Option<RustlsConfig>,
    shutdown: S,
) -> Result<()>
where
    S: std::future::Future<Output = ()> + Send + 'static,
{
    match tls {
        Some(tls) => {
            let listener = listener
                .into_std()
                .context("convert router TCP listener for HTTPS")?;
            let handle = axum_server::Handle::new();
            let server = axum_server::from_tcp_rustls(listener, tls)
                .context("configure router HTTPS listener")?
                .handle(handle.clone());
            let shutdown_handle = handle.clone();
            let shutdown_task = tokio::spawn(async move {
                shutdown.await;
                shutdown_handle.graceful_shutdown(None);
            });
            let result = server
                .serve(app.into_make_service())
                .await
                .context("axum TLS serve");
            shutdown_task.abort();
            result
        }
        None => axum::serve(listener, app)
            .with_graceful_shutdown(shutdown)
            .await
            .context("axum serve"),
    }
}

async fn serve(
    listener: TcpListener,
    grpc_listener: Option<TcpListener>,
    inbound_tls: Option<RustlsConfig>,
    app_context: Arc<AppContext>,
    sigterm: Signal,
    sigint: Signal,
) -> ServeOutcome {
    let app = build_router(Arc::clone(&app_context));
    let drain = app_context.config.server.shutdown_drain();
    let (drain_tx, drain_rx) = watch::channel(None);
    let heartbeat = tokio::spawn(report_drain_progress(
        Arc::clone(&app_context),
        drain_rx.clone(),
    ));
    // gRPC stops accepting with HTTP, or when HTTP serving fails.
    let grpc_stop = CancellationToken::new();
    let grpc = grpc_listener.map(|listener| {
        let stop = grpc_stop.clone();
        let app_context = Arc::clone(&app_context);
        tokio::spawn(async move {
            let shutdown = async move { stop.cancelled().await };
            let result = sgl_router::server::grpc::serve(listener, app_context, shutdown).await;
            if let Err(error) = &result {
                tracing::error!(%error, "native gRPC server stopped");
            }
            result
        })
    });
    let stop = grpc_stop.clone();
    let mut result = serve_http(listener, app, inbound_tls, async move {
        shutdown_signal(sigterm, sigint, app_context, drain).await;
        let _ = drain_tx.send(Some(Instant::now()));
        stop.cancel();
    })
    .await;
    grpc_stop.cancel();
    if let Some(grpc) = grpc {
        let grpc_result = grpc
            .await
            .context("gRPC server task")
            .and_then(|r| r.context("gRPC serve"));
        result = result.and(grpc_result);
    }
    heartbeat.abort();
    let inflight_drain_secs = drain_rx.borrow().map(|at| at.elapsed().as_secs());
    ServeOutcome {
        result,
        inflight_drain_secs,
    }
}

async fn report_drain_progress(
    app_context: Arc<AppContext>,
    mut drain_rx: watch::Receiver<Option<Instant>>,
) {
    // Start reporting only after the readiness pause, when axum begins draining requests.
    let Ok(started) = drain_rx
        .wait_for(Option::is_some)
        .await
        .map(|at| at.expect("wait_for only resolves once the instant is published"))
    else {
        return;
    };
    let mut ticker = tokio::time::interval(DRAIN_HEARTBEAT_INTERVAL);
    ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    ticker.tick().await; // the first tick completes immediately

    macro_rules! heartbeat {
        ($level:ident, $elapsed:expr) => {
            tracing::$level!(
                elapsed_secs = $elapsed,
                inflight_http = app_context.inflight_http.count(),
                inflight_proxied = app_context.router_inflight_load.inflight_count(),
                "still draining in-flight requests; this phase is unbounded and ends at \
                 SIGKILL when terminationGracePeriodSeconds expires",
            )
        };
    }
    loop {
        ticker.tick().await;
        let elapsed = started.elapsed();
        if elapsed < DRAIN_WARN_AFTER {
            heartbeat!(info, elapsed.as_secs());
        } else {
            heartbeat!(warn, elapsed.as_secs());
        }
    }
}

fn log_shutdown(result: &Result<()>, inflight_drain_secs: Option<u64>) {
    match (result, inflight_drain_secs) {
        (Ok(()), Some(inflight_drain_secs)) => {
            tracing::info!(inflight_drain_secs, "shutdown complete")
        }
        (Ok(()), None) => {
            tracing::info!("shutdown complete; the server stopped without a termination signal")
        }
        (Err(e), Some(inflight_drain_secs)) => tracing::error!(
            error = %e,
            inflight_drain_secs,
            "shutdown complete, but the server exited with an error",
        ),
        (Err(e), None) => tracing::error!(
            error = %e,
            "the server exited with an error before any termination signal",
        ),
    }
}

// SIGTERM pauses for readiness propagation; SIGINT goes straight to the in-flight drain.
async fn shutdown_signal(
    mut sigterm: Signal,
    mut sigint: Signal,
    app_context: Arc<AppContext>,
    drain: Duration,
) {
    let sigterm_first = tokio::select! {
        _ = sigterm.recv() => {
            tracing::info!("got SIGTERM, shutting down");
            true
        }
        _ = sigint.recv() => {
            tracing::info!("got SIGINT, shutting down without the readiness drain");
            false
        }
    };

    let (expedite_tx, expedite_rx) = oneshot::channel::<()>();
    let mut expedite_tx = sigterm_first.then_some(expedite_tx);
    // Keep consuming signals during the in-flight drain; tokio never restores default handlers.
    tokio::spawn(async move {
        loop {
            let delivered = tokio::select! {
                delivered = sigterm.recv() => delivered,
                delivered = sigint.recv() => delivered,
            };
            if delivered.is_none() {
                return;
            }
            handle_further_signal(&mut expedite_tx, sigterm_first);
        }
    });

    if sigterm_first {
        let expedite = async move {
            let _ = expedite_rx.await;
        };
        drain_for_termination(&app_context, drain, expedite).await;
    }
}

#[derive(Debug, PartialEq, Eq)]
enum FurtherSignal {
    Expedited,
    Ignored,
}

fn handle_further_signal(
    expedite_tx: &mut Option<oneshot::Sender<()>>,
    sigterm_first: bool,
) -> FurtherSignal {
    // A failed `send` means the pause already elapsed; it must fall through to
    // the notice below. Discarding the `Err` once swallowed the first
    // post-pause signal (see the regression test).
    if let Some(tx) = expedite_tx.take() {
        if tx.send(()).is_ok() {
            return FurtherSignal::Expedited;
        }
    }
    if sigterm_first {
        tracing::warn!(
            "further termination signal ignored: the readiness pause is over and the \
             in-flight drain cannot be cut short; send SIGKILL to force an immediate exit",
        );
    } else {
        tracing::warn!(
            "further termination signal ignored: SIGINT skips the readiness pause and the \
             in-flight drain cannot be cut short; send SIGKILL to force an immediate exit",
        );
    }
    FurtherSignal::Ignored
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{extract::State, routing::get, Router};
    use clap::Parser;
    use std::path::PathBuf;

    #[derive(Clone)]
    struct StreamGate {
        started: Arc<tokio::sync::Mutex<Option<oneshot::Sender<()>>>>,
        release: Arc<tokio::sync::Mutex<Option<oneshot::Receiver<()>>>>,
    }

    async fn gated_stream(State(gate): State<StreamGate>) -> axum::body::Body {
        let started = gate
            .started
            .lock()
            .await
            .take()
            .expect("single test request");
        let release = gate
            .release
            .lock()
            .await
            .take()
            .expect("single test request");
        axum::body::Body::from_stream(futures::stream::once(async move {
            let _ = started.send(());
            let _ = release.await;
            Ok::<_, std::io::Error>(bytes::Bytes::from_static(b"complete"))
        }))
    }

    fn tls_fixture(name: &str) -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/tls")
            .join(name)
    }

    #[tokio::test]
    async fn https_listener_verifies_trust_and_drains_an_active_stream() {
        let tls = RustlsConfig::from_pem_file(
            tls_fixture("server-cert.pem"),
            tls_fixture("server-key.pem"),
        )
        .await
        .unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let (shutdown_tx, shutdown_rx) = oneshot::channel();
        let (started_tx, started_rx) = oneshot::channel();
        let (release_tx, release_rx) = oneshot::channel();
        let gate = StreamGate {
            started: Arc::new(tokio::sync::Mutex::new(Some(started_tx))),
            release: Arc::new(tokio::sync::Mutex::new(Some(release_rx))),
        };
        let app = Router::new()
            .route("/stream", get(gated_stream))
            .with_state(gate);
        let server = tokio::spawn(serve_http(listener, app, Some(tls), async move {
            let _ = shutdown_rx.await;
        }));

        let url = format!("https://localhost:{}/stream", address.port());
        let untrusted = reqwest::Client::new();
        assert!(
            tokio::time::timeout(Duration::from_secs(2), untrusted.get(&url).send())
                .await
                .expect("untrusted TLS handshake must fail promptly")
                .is_err(),
            "a private test CA must not be trusted implicitly"
        );

        let ca =
            reqwest::Certificate::from_pem(&std::fs::read(tls_fixture("ca.pem")).unwrap()).unwrap();
        let trusted = reqwest::Client::builder()
            .add_root_certificate(ca)
            .build()
            .unwrap();
        let response = tokio::time::timeout(Duration::from_secs(2), trusted.get(&url).send())
            .await
            .expect("trusted HTTPS request should connect")
            .unwrap();
        assert_eq!(response.status(), reqwest::StatusCode::OK);
        assert_eq!(response.version(), axum::http::Version::HTTP_2);
        tokio::time::timeout(Duration::from_secs(2), started_rx)
            .await
            .unwrap()
            .unwrap();

        let _ = shutdown_tx.send(());
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert!(
            !server.is_finished(),
            "shutdown must wait for the open response stream"
        );
        let _ = release_tx.send(());
        let body = tokio::time::timeout(Duration::from_secs(2), response.bytes())
            .await
            .expect("active HTTPS stream should finish after release")
            .unwrap();
        assert_eq!(body.as_ref(), b"complete");
        drop(trusted);
        drop(untrusted);
        tokio::time::timeout(Duration::from_secs(2), server)
            .await
            .expect("graceful HTTPS drain should finish after the stream closes")
            .unwrap()
            .unwrap();
    }

    #[tokio::test]
    async fn plaintext_listener_path_remains_available_without_tls() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let (shutdown_tx, shutdown_rx) = oneshot::channel();
        let app = Router::new().route("/ready", get(|| async { "ready" }));
        let server = tokio::spawn(serve_http(listener, app, None, async move {
            let _ = shutdown_rx.await;
        }));
        let response = tokio::time::timeout(
            Duration::from_secs(2),
            reqwest::get(format!("http://{address}/ready")),
        )
        .await
        .expect("plaintext listener should accept HTTP/1.1")
        .unwrap();
        assert_eq!(response.status(), reqwest::StatusCode::OK);
        assert_eq!(response.text().await.unwrap(), "ready");

        let h2c_client = reqwest::Client::builder()
            .http2_prior_knowledge()
            .build()
            .unwrap();
        let h2c_response = h2c_client.get(format!("http://{address}/ready")).send();
        let h2c_response = tokio::time::timeout(Duration::from_secs(2), h2c_response)
            .await
            .expect("plaintext listener should accept h2c prior knowledge")
            .unwrap();
        assert_eq!(h2c_response.status(), reqwest::StatusCode::OK);
        assert_eq!(h2c_response.version(), axum::http::Version::HTTP_2);

        let _ = shutdown_tx.send(());
        tokio::time::timeout(Duration::from_secs(2), server)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
    }

    #[test]
    fn prefix_index_config_preserves_router_limits() {
        let config = prefix_index_config(&KvIndexerEndpointConfig {
            url: "http://127.0.0.1:50051".to_string(),
            query_timeout_ms: 25,
            query_max_inflight: 17,
        });
        assert_eq!(config.endpoint, "http://127.0.0.1:50051");
        assert_eq!(config.query_deadline, Duration::from_millis(25));
        assert_eq!(config.max_inflight, 17);
    }

    #[tokio::test]
    async fn dp_aware_gets_the_local_tree_under_any_policy() {
        let config = Cli::try_parse_from([
            "sgl-router",
            "--model-id=tiny",
            "--tokenizer-path=tests/fixtures/tiny_tokenizer.json",
            "--worker-urls=http://127.0.0.1:1",
            "--policy=power_of_two",
            "--dp-aware",
        ])
        .unwrap()
        .into_config()
        .unwrap();
        let ctx = build_app_context(
            &config,
            Arc::new(TokenizerRegistry::load_from_config(&config).unwrap()),
            Default::default(),
            Default::default(),
            start_local_inflight_tracker(&config).0,
            &start_engine_state_monitor(
                &config,
                false,
                worker_client_with_tls(
                    Duration::from_secs(2),
                    config.server.worker_auth.clone(),
                    &config.server.worker_tls,
                )
                .unwrap(),
            ),
            None,
        )
        .unwrap();
        assert!(ctx.dp_rank_prefix_provider.is_some());
    }

    #[tokio::test]
    async fn install_signal_handlers_returns_both() {
        assert!(install_signal_handlers().is_ok());
    }

    #[test]
    fn a_further_signal_expedites_a_running_pause() {
        let (tx, mut rx) = oneshot::channel::<()>();
        let mut expedite_tx = Some(tx);
        assert_eq!(
            handle_further_signal(&mut expedite_tx, true),
            FurtherSignal::Expedited,
        );
        assert!(
            expedite_tx.is_none(),
            "the sender is spent once the pause has been expedited",
        );
        assert!(
            rx.try_recv().is_ok(),
            "the running pause must actually be notified",
        );
    }

    #[test]
    fn the_first_signal_after_the_pause_ends_is_reported_not_swallowed() {
        let (tx, rx) = oneshot::channel::<()>();
        drop(rx); // the pause elapsed and dropped its receiver
        let mut expedite_tx = Some(tx);
        assert_eq!(
            handle_further_signal(&mut expedite_tx, true),
            FurtherSignal::Ignored,
            "a send into a dropped receiver expedites nothing and must say so",
        );
        assert_eq!(
            handle_further_signal(&mut expedite_tx, true),
            FurtherSignal::Ignored,
        );
    }

    #[test]
    fn a_further_signal_on_the_sigint_path_is_always_ignored() {
        let mut expedite_tx = None;
        assert_eq!(
            handle_further_signal(&mut expedite_tx, false),
            FurtherSignal::Ignored,
        );
    }

    #[test]
    fn init_tracing_is_idempotent() {
        let _ = init_tracing("info", LogFormat::Text);
        let _ = init_tracing("info", LogFormat::Text);
    }

    #[test]
    fn init_tracing_accepts_json_format() {
        assert!(init_tracing("info", LogFormat::Json).is_ok());
    }
}
